// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Code-blocks to band coefficients.
//!
//! [`decode_tile_blocks`] decodes every block of a tile into whole bands, on
//! as many threads as the tile may use. [`LazyBand`] decodes a band a row of
//! blocks at a time, as the wavelet level over it asks for rows.

x86_v3_items! {
use petunia_kernels::pool::{self, Block, BlockMut};

use crate::dwt;
use crate::ebcot::{self, Subband};
use crate::error::{DecodeError, Result};
use crate::geometry::{Orientation, ResolutionBox};
use crate::image::t1_threads;
use crate::packet_walk::{BandState, ComponentState, ResolutionState};
use crate::precinct;
use crate::synthesis::level_shape;

// -------- Tier-1 ---------------------------------------------------

/// One band to decode, by its place in the tile, with its bit-plane count and
/// ROI shift.
pub(crate) struct BandPlan {
    pub(crate) c_idx: usize,
    pub(crate) r: usize,
    pub(crate) b: usize,
    pub(crate) sb_mb: u32,
    pub(crate) roishift: u32,
    /// The component's transform is the reversible 5-3, so its coefficients
    /// stay in whole quantiser steps.
    pub(crate) reversible: bool,
}

/// Whether `plan` names every band of every component once.
pub(crate) fn plan_is_every_band_once(per_component: &[ComponentState], plan: &[BandPlan]) -> bool {
    let bands: usize = per_component.iter().flat_map(|c| &c.resolutions).map(|r| r.bands.len()).sum();
    let mut named: Vec<(usize, usize, usize)> = plan.iter().map(|p| (p.c_idx, p.r, p.b)).collect();
    named.sort_unstable();
    named.dedup();
    plan.len() == bands && named.len() == bands
}

/// A component's 5-3 levels over bands decoded a row of code-blocks at a
/// time; `None` when a level's shape is not one [`dwt::LevelRows53`] takes.
pub(crate) fn lazy_levels<'b>(
    comp: ComponentState,
    c_idx: usize,
    plan: &[BandPlan],
    body: &'b [u8],
) -> Option<dwt::LevelRows53<'b>> {
    let ComponentState { ctb, resolutions, nl, .. } = comp;
    // Each resolution's bands, by orientation, as lazy bands.
    let mut by_res: Vec<Vec<(Orientation, dwt::Band<'b>)>> = Vec::with_capacity(resolutions.len());
    for (r, res) in resolutions.into_iter().enumerate() {
        let ResolutionState { bands, cblk_x_exp, cblk_y_exp, cblksty, .. } = res;
        let mut lazy = Vec::with_capacity(bands.len());
        for (b, state) in bands.into_iter().enumerate() {
            let p = plan.iter().find(|p| (p.c_idx, p.r, p.b) == (c_idx, r, b))?;
            let orientation = state.orientation;
            let band = LazyBand {
                narrow: p.sb_mb <= 15,
                subband: ebcot_subband(orientation),
                state,
                cbw_exp: cblk_x_exp,
                cbh_exp: cblk_y_exp,
                sb_mb: p.sb_mb,
                roishift: p.roishift,
                reversible: p.reversible,
                cblksty,
                body,
            };
            lazy.push((orientation, dwt::Band::Lazy(band)));
        }
        by_res.push(lazy);
    }
    let mut take = |r: usize, o: Orientation| -> Option<dwt::Band<'b>> {
        let at = by_res.get(r)?.iter().position(|(bo, _)| *bo == o)?;
        Some(by_res[r].swap_remove(at).1)
    };
    let mut ll0 = Some(take(0, Orientation::Ll)?);
    let mut level: Option<dwt::LevelRows53<'b>> = None;
    for r in 1..=nl {
        let (w, h, px, py) = level_shape(ctb, nl, r)?;
        let ru = r as usize;
        let [hl, lh, hh] = [take(ru, Orientation::Hl)?, take(ru, Orientation::Lh)?, take(ru, Orientation::Hh)?];
        // The coarsest levels of a thin tile can be empty, and every level
        // below an empty one is: the first level with samples starts from an
        // empty LL.
        if w == 0 || h == 0 {
            if level.is_some() {
                return None;
            }
            continue;
        }
        level = Some(match level {
            None => dwt::LevelRows53::new([ll0.take()?, hl, lh, hh], w, h, px, py).ok()?,
            Some(below) => dwt::LevelRows53::above(below, [hl, lh, hh], w, h, px, py).ok()?,
        });
    }
    level
}

/// A band decoded a row of code-blocks at a time, as a level's cursor reaches
/// its rows: the blocks of each row decoded as the single-thread path of
/// [`decode_tile_blocks`] decodes them into a whole band.
pub(crate) struct LazyBand<'b> {
    /// Whether every coefficient of a valid stream fits 16 bits: the band's
    /// magnitude bit-planes number at most 15.
    narrow: bool,
    state: BandState,
    cbw_exp: u32,
    cbh_exp: u32,
    sb_mb: u32,
    roishift: u32,
    reversible: bool,
    subband: Subband,
    cblksty: u32,
    body: &'b [u8],
}

impl LazyBand<'_> {
    /// Whether the band's stripes are 16-bit.
    pub(crate) fn is_narrow(&self) -> bool {
        self.narrow
    }

    /// The stripe a reader of this band keeps.
    pub(crate) fn stripe(&self) -> Stripe {
        if self.narrow { Stripe::Narrow(Vec::new()) } else { Stripe::Wide(Vec::new()) }
    }

    /// Decode the row of code-blocks that holds band row `y` into `stripe`,
    /// the band's width a row: returns the first band row it holds and how
    /// many. A 16-bit stripe takes each block through a 32-bit block of its
    /// own; a coefficient that does not fit is an error, which only a broken
    /// stream can make.
    pub(crate) fn rows_at(&self, y: usize, stripe: &mut Stripe) -> Result<(usize, usize)> {
        let Some(row) = self.block_row(y, stripe) else { return Ok((0, usize::MAX)) };
        let mut merge = Vec::new();
        let mut scratch = ebcot::TileScratch::take_pooled();
        let decoded = self.decode_jobs(&row.jobs, row.by, row.top, row.band_w, stripe, &mut merge, &mut scratch);
        scratch.return_pooled();
        decoded.map(|()| (row.top, row.h))
    }

    /// [`Self::rows_at`] for two bands of one level whose rows of code-blocks
    /// come together, as LH and HH do: their blocks are decoded in pairs
    /// across the two bands, so that a band of one block a row still has its
    /// quad scan run beside another's.
    pub(crate) fn rows_at_two(
        a: &LazyBand,
        stripe_a: &mut Stripe,
        b: &LazyBand,
        stripe_b: &mut Stripe,
        y: usize,
    ) -> Result<[(usize, usize); 2]> {
        let (Some(ra), Some(rb)) = (a.block_row(y, stripe_a), b.block_row(y, stripe_b)) else {
            return Ok([a.rows_at(y, stripe_a)?, b.rows_at(y, stripe_b)?]);
        };
        let mut merge = Vec::new();
        let mut scratch = ebcot::TileScratch::take_pooled();
        let mut decode = || -> Result<()> {
            for k in 0..ra.jobs.len().max(rb.jobs.len()) {
                let (ja, jb) = (ra.jobs.get(k).copied(), rb.jobs.get(k).copied());
                let pa = ja.and_then(|j| a.pair_of(j, ra.by, ra.top));
                let pb = jb.and_then(|j| b.pair_of(j, rb.by, rb.top));
                if let (Some(pa), Some(pb)) = (&pa, &pb) {
                    crate::ht::decode_ht_pair_two(pa, &mut stripe_a.out(), ra.band_w, pb, &mut stripe_b.out(), rb.band_w)?;
                    continue;
                }
                if let Some(j) = ja {
                    a.decode_jobs(&[j], ra.by, ra.top, ra.band_w, stripe_a, &mut merge, &mut scratch)?;
                }
                if let Some(j) = jb {
                    b.decode_jobs(&[j], rb.by, rb.top, rb.band_w, stripe_b, &mut merge, &mut scratch)?;
                }
            }
            Ok(())
        };
        let decoded = decode();
        scratch.return_pooled();
        decoded.map(|()| [(ra.top, ra.h), (rb.top, rb.h)])
    }

    /// The row of code-blocks holding band row `y`, `stripe` sized for it and
    /// its blocks no layer included zeroed: the blocks left to decode. `None`
    /// for a band with no samples, as a thin tile's coarse levels have, whose
    /// rows are all empty: it has no code-blocks to place them in.
    fn block_row(&self, y: usize, stripe: &mut Stripe) -> Option<BlockRow> {
        let (sb, cbw_exp, cbh_exp) = (self.state.sb_box, self.cbw_exp, self.cbh_exp);
        if sb.width() == 0 || sb.height() == 0 {
            stripe.size(0, false);
            return None;
        }
        // The row of code-blocks holding band row `y`: the partition starts
        // on a multiple of the code-block height, at or above the band.
        let by = ((sb.try0 as usize % (1 << cbh_exp) + y) >> cbh_exp) as u32;
        let (_, top) = precinct::codeblock_origin_in_band(sb, cbw_exp, cbh_exp, 0, by);
        let (_, h) = precinct::codeblock_size_in_band(sb, cbw_exp, cbh_exp, 0, by);
        let (top, h, band_w) = (top as usize, h as usize, sb.width() as usize);
        // An HT band's blocks write every sample, and a block no layer
        // included is zeroed below; other bands start from zeros.
        let written = written_by_blocks(self.cblksty);
        stripe.size(h * band_w, !written);
        let nbx = self.state.nbx_total;
        let mut jobs: smallvec::SmallVec<[(usize, u32); 16]> = smallvec::SmallVec::new();
        for bx in 0..nbx {
            let bidx = (by * nbx + bx) as usize;
            let included = self.state.blocks[bidx].state.first_layer_included.is_some();
            let (bw, bh) = precinct::codeblock_size_in_band(sb, cbw_exp, cbh_exp, bx, by);
            if !included && written {
                stripe.zero_block(band_w, top, sb, cbw_exp, cbh_exp, bx, by);
            }
            if included && bw > 0 && bh > 0 {
                jobs.push((bidx, bx));
            }
        }
        Some(BlockRow { by, top, h, band_w, jobs })
    }

    /// Block `(bidx, bx)` of row `by`, whose stripe starts at band row `top`,
    /// as [`ht_pair_block`] takes it.
    fn pair_of(&self, (bidx, bx): (usize, u32), by: u32, top: usize) -> Option<crate::ht_cleanup::PairBlock<'_>> {
        let s = self;
        ht_pair_block(&s.state, bidx, bx, by, s.cbw_exp, s.cbh_exp, s.sb_mb, s.roishift, s.cblksty, s.body, top)
    }

    /// The blocks `jobs` of row `by` into `stripe`, which starts at band row
    /// `top`, two cleanup-only HT blocks of one size at a time where they come
    /// together, as [`decode_tile_blocks`] takes them.
    #[allow(clippy::too_many_arguments)]
    fn decode_jobs(
        &self,
        jobs: &[(usize, u32)],
        by: u32,
        top: usize,
        band_w: usize,
        stripe: &mut Stripe,
        merge: &mut Vec<u8>,
        scratch: &mut ebcot::TileScratch,
    ) -> Result<()> {
        let s = self;
        let pair_block =
            |i, x| ht_pair_block(&s.state, i, x, by, s.cbw_exp, s.cbh_exp, s.sb_mb, s.roishift, s.cblksty, s.body, top);
        let written = written_by_blocks(s.cblksty);
        let mut next = 0;
        while next < jobs.len() {
            let (bidx, bx) = jobs[next];
            if let Some(pa) = pair_block(bidx, bx) {
                match jobs.get(next + 1).and_then(|&(bidx2, bx2)| pair_block(bidx2, bx2)) {
                    Some(pb) => {
                        crate::ht::decode_ht_pair_into_band(&pa, &pb, &mut stripe.out(), band_w)?;
                        next += 2;
                    }
                    None => {
                        crate::ht::decode_ht_one_into_band(&pa, &mut stripe.out(), band_w)?;
                        next += 1;
                    }
                }
                continue;
            }
            next += 1;
            let one = |out: &mut [i32], out_w, at, merge: &mut Vec<u8>, scratch: &mut ebcot::TileScratch| {
                decode_one_block_into_band(
                    &s.state, bidx, bx, by, s.cbw_exp, s.cbh_exp, s.sb_mb, s.roishift, s.reversible, s.subband,
                    s.cblksty, s.body, merge, scratch, out, out_w, at,
                )
            };
            match stripe {
                Stripe::Wide(rows) => one(rows, band_w, (0, top), merge, scratch)?,
                Stripe::Narrow(rows) => {
                    let (x0, y0) = precinct::codeblock_origin_in_band(s.state.sb_box, s.cbw_exp, s.cbh_exp, bx, by);
                    let (bw, bh) = precinct::codeblock_size_in_band(s.state.sb_box, s.cbw_exp, s.cbh_exp, bx, by);
                    let (x0, y0, bw, bh) = (x0 as usize, y0 as usize, bw as usize, bh as usize);
                    let mut block =
                        if written { crate::recycle::overwritten(bw * bh) } else { crate::recycle::zeroed(bw * bh) };
                    let decoded = one(&mut block, bw, (x0, y0), merge, scratch);
                    let fits = decoded.is_ok()
                        && crate::ht_cleanup::narrow_into(rows, band_w, (x0, y0 - top), &block, bw, (bw, bh));
                    crate::recycle::give(block);
                    decoded?;
                    if !fits {
                        return Err(DecodeError::OutOfRange(
                            "a coefficient wider than its band's magnitude bit-planes".into(),
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

/// A lazy band's row of code-blocks as [`LazyBand::rows_at`] sets it up: its
/// index, the first band row it holds and how many, the band's width, and the
/// blocks to decode as `(block index, bx)`.
struct BlockRow {
    by: u32,
    top: usize,
    h: usize,
    band_w: usize,
    jobs: smallvec::SmallVec<[(usize, u32); 16]>,
}

/// A lazy band's current row of code-blocks, the band's width a row: 32-bit
/// coefficients, or 16-bit ones, each block decoded through a 32-bit block of
/// [`crate::recycle`]'s.
pub(crate) enum Stripe {
    Wide(Vec<i32>),
    Narrow(Vec<i16>),
}

impl Stripe {
    /// Where HT blocks write into this stripe.
    fn out(&mut self) -> crate::ht_cleanup::Out<'_> {
        match self {
            Stripe::Wide(rows) => crate::ht_cleanup::Out::Wide(rows),
            Stripe::Narrow(rows) => crate::ht_cleanup::Out::Narrow(rows),
        }
    }

    /// Make room for at least `n` coefficients, the first `n` zeroed with
    /// `zero`, else as they were: the stripe only grows, so a stripe whose
    /// blocks write every sample is not filled again for each row of blocks.
    fn size(&mut self, n: usize, zero: bool) {
        fn sized<T: Copy + Default>(rows: &mut Vec<T>, n: usize, zero: bool, _mark: T) {
            if rows.len() < n {
                rows.resize(n, T::default());
            }
            if zero {
                rows[..n].fill(T::default());
            } else {
                // With debug assertions or `--cfg petunia_poison_reuse` a kept
                // stripe is filled with a mark first, as kept buffers are, so a
                // sample its blocks fail to write shows as one.
                #[cfg(any(debug_assertions, petunia_poison_reuse))]
                rows[..n].fill(_mark);
            }
        }
        match self {
            Stripe::Wide(rows) => sized(rows, n, zero, 0x5A5A_5A5A),
            Stripe::Narrow(rows) => sized(rows, n, zero, 0x5A5A),
        }
    }

    /// Zero the rectangle of block `(bx, by)` in a stripe starting at band row
    /// `top`.
    #[allow(clippy::too_many_arguments)]
    fn zero_block(
        &mut self,
        band_w: usize,
        top: usize,
        sb: ResolutionBox,
        cbw_exp: u32,
        cbh_exp: u32,
        bx: u32,
        by: u32,
    ) {
        match self {
            Stripe::Wide(rows) => zero_block(rows, band_w, (0, top), sb, cbw_exp, cbh_exp, bx, by),
            Stripe::Narrow(rows) => {
                let (bw, bh) = precinct::codeblock_size_in_band(sb, cbw_exp, cbh_exp, bx, by);
                let (x0, y0) = precinct::codeblock_origin_in_band(sb, cbw_exp, cbh_exp, bx, by);
                for y in 0..bh as usize {
                    let at = (y0 as usize - top + y) * band_w + x0 as usize;
                    rows[at..at + bw as usize].fill(0);
                }
            }
        }
    }

    /// Row `k` of a 16-bit stripe whose rows are `w` samples.
    pub(crate) fn row16(&self, k: usize, w: usize) -> &[i16] {
        match self {
            Stripe::Narrow(rows) => &rows[k * w..(k + 1) * w],
            Stripe::Wide(_) => unreachable!("a 16-bit cursor reads 16-bit stripes"),
        }
    }

    /// Row `k` of the stripe into `out`, which holds the band's width.
    pub(crate) fn read(&self, k: usize, out: &mut [i32]) {
        let w = out.len();
        match self {
            Stripe::Wide(rows) => out.copy_from_slice(&rows[k * w..(k + 1) * w]),
            Stripe::Narrow(rows) => {
                for (o, &v) in out.iter_mut().zip(&rows[k * w..(k + 1) * w]) {
                    *o = i32::from(v);
                }
            }
        }
    }
}

/// The transmitted code-blocks of `band`, as `(block index, bx, by)`.
fn band_blocks(band: &BandState, cbw_exp: u32, cbh_exp: u32) -> Vec<(usize, u32, u32)> {
    let mut blocks = Vec::new();
    for by in 0..band.nby_total {
        for bx in 0..band.nbx_total {
            let bidx = (by * band.nbx_total + bx) as usize;
            if band.blocks[bidx].state.first_layer_included.is_none() {
                continue;
            }
            let (bw, bh) = precinct::codeblock_size_in_band(band.sb_box, cbw_exp, cbh_exp, bx, by);
            if bw == 0 || bh == 0 {
                continue;
            }
            blocks.push((bidx, bx, by));
        }
    }
    blocks
}

fn ebcot_subband(o: Orientation) -> Subband {
    match o {
        Orientation::Ll => Subband::LL,
        Orientation::Lh => Subband::LH,
        Orientation::Hl => Subband::HL,
        Orientation::Hh => Subband::HH,
    }
}

/// Decode every code-block of the planned bands and return each band's
/// coefficients, in plan order.
///
/// On one thread the bands decode in order and the first failing block's
/// error is returned. On more, every block of the tile goes on one job list
/// that a single set of workers drains, so no thread waits at the end of a
/// band; the error returned is then the first failing block in that same
/// order, and the coefficients do not depend on the thread count.
pub(crate) fn decode_tile_blocks(
    per_component: &[ComponentState],
    plan: &[BandPlan],
    body: &[u8],
    scratch: &mut ebcot::TileScratch,
    merge_scratch: &mut Vec<u8>,
    mut outs: Vec<Vec<i32>>,
) -> Result<Vec<Vec<i32>>> {
    struct Band<'a> {
        state: &'a BandState,
        cbw_exp: u32,
        cbh_exp: u32,
        sb_mb: u32,
        roishift: u32,
        reversible: bool,
        subband: Subband,
        /// The component's code-block style, which a COC may set apart from
        /// the tile's COD.
        cblksty: u32,
    }
    let bands: Vec<Band> = plan
        .iter()
        .map(|p| {
            let res = &per_component[p.c_idx].resolutions[p.r];
            let state = &res.bands[p.b];
            Band {
                state,
                cbw_exp: res.cblk_x_exp,
                cbh_exp: res.cblk_y_exp,
                sb_mb: p.sb_mb,
                roishift: p.roishift,
                reversible: p.reversible,
                subband: ebcot_subband(state.orientation),
                cblksty: res.cblksty,
            }
        })
        .collect();
    // `outs` holds each band's coefficients as the tile's state made them, a
    // buffer of the band's size from [`band_buffer`]; a band planned twice or
    // not at all gets zeros. An HT band's buffer is left as it was, since its
    // blocks write every sample: `unwritten[k]` says which bands those are.
    outs.resize_with(bands.len(), Vec::new);
    let mut unwritten = vec![false; bands.len()];
    for ((out, b), unwritten) in outs.iter_mut().zip(&bands).zip(unwritten.iter_mut()) {
        let n = (b.state.sb_box.width() * b.state.sb_box.height()) as usize;
        if out.len() != n {
            *out = crate::recycle::zeroed(n);
        } else {
            *unwritten = written_by_blocks(b.cblksty);
        }
    }
    // Every block, as `(band, block index, bx, by)`, in band order.
    let jobs: Vec<(usize, usize, u32, u32)> = bands
        .iter()
        .enumerate()
        .flat_map(|(k, b)| {
            band_blocks(b.state, b.cbw_exp, b.cbh_exp).into_iter().map(move |(i, x, y)| (k, i, x, y))
        })
        .collect();
    let decode = |&(k, bidx, bx, by): &(usize, usize, u32, u32),
                  merge: &mut Vec<u8>,
                  scratch: &mut ebcot::TileScratch| {
        let b = &bands[k];
        decode_one_block(
            b.state, bidx, bx, by, b.cbw_exp, b.cbh_exp, b.sb_mb, b.roishift, b.reversible, b.subband,
            b.cblksty, body, merge, scratch,
        )
    };

    // A block no layer included writes nothing, so in a band its blocks
    // fill, its rectangle is zeroed here.
    for (k, b) in bands.iter().enumerate().filter(|(k, _)| unwritten[*k]) {
        let band_w = b.state.sb_box.width() as usize;
        for by in 0..b.state.nby_total {
            for bx in 0..b.state.nbx_total {
                let bidx = (by * b.state.nbx_total + bx) as usize;
                if b.state.blocks[bidx].state.first_layer_included.is_none() {
                    zero_block(&mut outs[k], band_w, (0, 0), b.state.sb_box, b.cbw_exp, b.cbh_exp, bx, by);
                }
            }
        }
    }
    let threads = t1_threads().min(jobs.len());
    if threads <= 1 {
        let mut next = 0;
        while next < jobs.len() {
            let (k, bidx, bx, by) = jobs[next];
            let b = &bands[k];
            let band_w = b.state.sb_box.width() as usize;
            // Two cleanup-only HT blocks next to each other in a band go
            // together: their quad scans run side by side.
            if let Some(&(_, bidx2, bx2, by2)) = jobs.get(next + 1).filter(|j| j.0 == k) {
                let pair = [(bidx, bx, by), (bidx2, bx2, by2)].map(|(i, x, y)| {
                    ht_pair_block(b.state, i, x, y, b.cbw_exp, b.cbh_exp, b.sb_mb, b.roishift, b.cblksty, body, 0)
                });
                if let [Some(pa), Some(pb)] = pair {
                    let out = &mut crate::ht_cleanup::Out::Wide(&mut outs[k]);
                    crate::ht::decode_ht_pair_into_band(&pa, &pb, out, band_w)?;
                    next += 2;
                    continue;
                }
            }
            next += 1;
            decode_one_block_into_band(
                b.state,
                bidx,
                bx,
                by,
                b.cbw_exp,
                b.cbh_exp,
                b.sb_mb,
                b.roishift,
                b.reversible,
                b.subband,
                b.cblksty,
                body,
                merge_scratch,
                scratch,
                &mut outs[k],
                band_w,
                (0, 0),
            )?;
        }
        return Ok(outs);
    }

    // The code-blocks are the pool's units. Each thread at the call keeps a
    // scratch and a merge buffer of its own between blocks, and copies a block
    // into its band as soon as it is decoded. The first error stops new
    // blocks, and the earliest failing block is reported.
    use std::sync::atomic::{AtomicBool, Ordering};
    let failed = AtomicBool::new(false);
    let first_err: std::sync::Mutex<Option<(usize, DecodeError)>> = std::sync::Mutex::new(None);
    let own = || (ebcot::TileScratch::new(), Vec::new());
    // A unit is two jobs: two cleanup-only HT blocks of one size in one band
    // are decoded together, their quad scans side by side, into one buffer
    // that holds the first above the second.
    let pair = |i: usize| -> Option<[crate::ht_cleanup::PairBlock; 2]> {
        let (&(k, ia, xa, ya), &(kb, ib, xb, yb)) = (jobs.get(i)?, jobs.get(i + 1)?);
        // Two blocks of one band: the second job's index is into its own band.
        if k != kb {
            return None;
        }
        let b = &bands[k];
        let at = |i, x, y| {
            ht_pair_block(b.state, i, x, y, b.cbw_exp, b.cbh_exp, b.sb_mb, b.roishift, b.cblksty, body, 0)
        };
        match (at(ia, xa, ya)?, at(ib, xb, yb)?) {
            (pa, pb) if (pa.w, pa.h) == (pb.w, pb.h) => Some([pa, pb]),
            _ => None,
        }
    };
    let fail = |i: usize, e: DecodeError| {
        failed.store(true, Ordering::Relaxed);
        let mut slot = first_err.lock().unwrap();
        if slot.as_ref().is_none_or(|(j, _)| i < *j) {
            *slot = Some((i, e));
        }
    };
    let mut lent: Vec<(&mut [i32], usize)> =
        outs.iter_mut().zip(&bands).map(|(out, b)| (out.as_mut_slice(), b.state.sb_box.width() as usize)).collect();
    let areas: Vec<(usize, Block)> = jobs
        .iter()
        .map(|&(k, _, bx, by)| {
            let (b, stride) = (&bands[k], lent[k].1);
            let (w, h) = precinct::codeblock_size_in_band(b.state.sb_box, b.cbw_exp, b.cbh_exp, bx, by);
            let (x, y) = precinct::codeblock_origin_in_band(b.state.sb_box, b.cbw_exp, b.cbh_exp, bx, by);
            (k, Block { at: y as usize * stride + x as usize, run: w as usize, rows: h as usize })
        })
        .collect();
    let done = pool::for_units_into_areas(&mut lent, &areas, 2, threads, own, |(scratch, merge), u, into| {
        if failed.load(Ordering::Relaxed) {
            return;
        }
        let i = 2 * u;
        if let Some([pa, pb]) = pair(i) {
            let (w, h) = (pa.w, pa.h);
            let mut both = vec![0i32; 2 * w * h];
            let first = crate::ht_cleanup::PairBlock { bx0: 0, by0: 0, ..pa };
            let second = crate::ht_cleanup::PairBlock { bx0: 0, by0: h, ..pb };
            let out = &mut crate::ht_cleanup::Out::Wide(&mut both);
            match crate::ht::decode_ht_pair_into_band(&first, &second, out, w) {
                Ok(()) => {
                    let (first, second) = both.split_at(w * h);
                    write_block(into.block(0), first);
                    write_block(into.block(1), second);
                }
                // Each block alone, which reports the first of them that fails.
                Err(_) => {
                    for j in [i, i + 1] {
                        if let Err(e) = decode(&jobs[j], merge, scratch) {
                            fail(j, e);
                            return;
                        }
                    }
                }
            }
            return;
        }
        for j in (i..i + 2).filter(|&j| j < jobs.len()) {
            match decode(&jobs[j], merge, scratch) {
                Ok(d) => write_block(into.block(j - i), &d),
                Err(e) => {
                    fail(j, e);
                    return;
                }
            }
        }
    });
    if let Some((_, e)) = first_err.into_inner().unwrap() {
        return Err(e);
    }
    if done.is_none() {
        return Err(DecodeError::OutOfRange("code-blocks that overlap in their band".into()));
    }
    Ok(outs)
}

/// Whether a band of code-block style `cblksty` gets every sample from its
/// blocks: an HT-only band, whose decoder writes each block's whole rectangle.
pub(crate) fn written_by_blocks(cblksty: u32) -> bool {
    cblksty & 0xC0 == 0x40
}

/// A band's coefficient buffer of `n` samples: zeroed, unless its blocks
/// write every sample ([`written_by_blocks`]).
pub(crate) fn band_buffer(cblksty: u32, n: usize) -> Vec<i32> {
    if written_by_blocks(cblksty) { crate::recycle::overwritten(n) } else { crate::recycle::zeroed(n) }
}

/// Zero the rectangle of code-block `(bx, by)` in a band of row stride
/// `band_w`.
#[allow(clippy::too_many_arguments)]
fn zero_block(
    out: &mut [i32],
    band_w: usize,
    (left, top): (usize, usize),
    sb_box: ResolutionBox,
    cbw_exp: u32,
    cbh_exp: u32,
    bx: u32,
    by: u32,
) {
    let (bw, bh) = precinct::codeblock_size_in_band(sb_box, cbw_exp, cbh_exp, bx, by);
    let (x0, y0) = precinct::codeblock_origin_in_band(sb_box, cbw_exp, cbh_exp, bx, by);
    for y in 0..bh as usize {
        let at = (y0 as usize - top + y) * band_w + x0 as usize - left;
        out[at..at + bw as usize].fill(0);
    }
}

/// Copy the samples of a decoded block into its rectangle of the band.
fn write_block(mut into: BlockMut<'_, i32>, samples: &[i32]) {
    let w = samples.len().checked_div(into.len()).unwrap_or(0).max(1);
    for (row, src) in into.rows_mut().zip(samples.chunks_exact(w)) {
        row.copy_from_slice(src);
    }
}

/// Decode a single code-block `(bx, by)` of `band` directly into the zeroed
/// subband buffer `band_out` (row stride `band_w`), avoiding a per-block
/// `Vec<i32>` allocation and [`write_block`]'s copy on the single-threaded path.
#[allow(clippy::too_many_arguments)]
fn decode_one_block_into_band(
    band: &BandState,
    bidx: usize,
    bx: u32,
    by: u32,
    cbw_exp: u32,
    cbh_exp: u32,
    subband_mb: u32,
    roishift: u32,
    reversible: bool,
    subband_for_ebcot: Subband,
    cblksty: u32,
    body: &[u8],
    merge_scratch: &mut Vec<u8>,
    scratch: &mut ebcot::TileScratch,
    band_out: &mut [i32],
    band_w: usize,
    (left, top): (usize, usize),
) -> Result<()> {
    if (cblksty & 0xC0) == 0xC0 {
        return Err(DecodeError::Unsupported(
            "HTJ2K HT-mixed code-blocks (COD/COC style bit 7) are not supported".into(),
        ));
    }

    let state = &band.blocks[bidx].state;
    let (block_w, block_h) =
        precinct::codeblock_size_in_band(band.sb_box, cbw_exp, cbh_exp, bx, by);
    let block_mb = subband_mb.saturating_sub(state.zero_bit_planes);
    let seg_list = &band.blocks[bidx].segs;

    merge_scratch.clear();
    let mut merge_ranges: smallvec::SmallVec<[(usize, usize); 4]> = smallvec::SmallVec::new();
    for info in seg_list {
        if info.parts.len() > 1 {
            let start = merge_scratch.len();
            for &(s, e) in info.parts.iter() {
                merge_scratch.extend_from_slice(&body[s as usize..e as usize]);
            }
            merge_ranges.push((start, merge_scratch.len()));
        } else {
            merge_ranges.push((0, 0));
        }
    }
    let mut segs: smallvec::SmallVec<[ebcot::SegmentIn; 4]> =
        smallvec::SmallVec::with_capacity(seg_list.len());
    for (seg_idx, info) in seg_list.iter().enumerate() {
        let bytes: &[u8] = match info.parts.as_slice() {
            [] => &[],
            [(s, e)] => &body[*s as usize..*e as usize],
            _ => {
                let (ms, me) = merge_ranges[seg_idx];
                &merge_scratch[ms..me]
            }
        };
        segs.push(ebcot::SegmentIn {
            bytes,
            passes: info.passes,
            is_raw: info.is_raw,
        });
    }
    let (bx0, by0) =
        precinct::codeblock_origin_in_band(band.sb_box, cbw_exp, cbh_exp, bx, by);
    // `band_out` starts at band column `left` of band row `top`.
    let (bx0, by0) = (bx0 - left as u32, by0 - top as u32);
    if (cblksty & 0xC0) == 0x40 {
        let z_blk: u32 = segs.iter().map(|s| s.passes).sum();
        let cleanup: &[u8] = segs.first().map(|s| s.bytes).unwrap_or(&[]);
        if cleanup.len() < 2 {
            zero_block(band_out, band_w, (left, top), band.sb_box, cbw_exp, cbh_exp, bx, by);
            return Ok(());
        }
        let refine: Option<&[u8]> = segs.get(1).map(|s| s.bytes);
        let p_shift = block_mb.saturating_sub(1);
        let vsc = (cblksty & ebcot::CBLKSTY_VSC) != 0;
        return crate::ht::decode_ht_into_band(
            cleanup,
            refine,
            block_w as usize,
            block_h as usize,
            p_shift,
            z_blk,
            vsc,
            roishift,
            band_out,
            band_w,
            bx0 as usize,
            by0 as usize,
        );
    }
    ebcot::decode_codeblock_into_band(
        &segs,
        block_w as usize,
        block_h as usize,
        subband_for_ebcot,
        block_mb,
        cblksty,
        roishift,
        !reversible,
        scratch,
        band_out,
        band_w,
        bx0 as usize,
        by0 as usize,
    )
}

/// A block that [`crate::ht::decode_ht_pair_into_band`] can take: an HT block
/// of the cleanup pass alone, without an ROI shift, whose segments lie whole
/// in `body`. Its cleanup segment, `p_shift` and place in the band, and its
/// size.
#[allow(clippy::too_many_arguments)]
fn ht_pair_block<'a>(
    band: &BandState,
    bidx: usize,
    bx: u32,
    by: u32,
    cbw_exp: u32,
    cbh_exp: u32,
    subband_mb: u32,
    roishift: u32,
    cblksty: u32,
    body: &'a [u8],
    top: usize,
) -> Option<crate::ht_cleanup::PairBlock<'a>> {
    let segs = &band.blocks[bidx].segs;
    let passes: u32 = segs.iter().map(|s| s.passes).sum();
    if cblksty & 0xC0 != 0x40 || roishift != 0 || passes >= 2 || segs.iter().any(|s| s.parts.len() > 1) {
        return None;
    }
    let &[(s, e)] = segs.first()?.parts.as_slice() else { return None };
    let dcup = body.get(s as usize..e as usize)?;
    if dcup.len() < 2 || !crate::recycle::two_scan_cleanup() {
        return None;
    }
    let (w, h) = precinct::codeblock_size_in_band(band.sb_box, cbw_exp, cbh_exp, bx, by);
    let (bx0, by0) = precinct::codeblock_origin_in_band(band.sb_box, cbw_exp, cbh_exp, bx, by);
    let p_shift = subband_mb.saturating_sub(band.blocks[bidx].state.zero_bit_planes).saturating_sub(1);
    let (bx0, by0, w, h) = (bx0 as usize, by0 as usize - top, w as usize, h as usize);
    Some(crate::ht_cleanup::PairBlock { dcup, p_shift, bx0, by0, w, h })
}

/// Decode a single code-block `(bx, by)` of `band` to its samples, row by row.
///
/// Pure with respect to `band` and `body` (immutable reads); the two scratch
/// buffers are the only mutable state and belong to the calling worker.
#[allow(clippy::too_many_arguments)]
fn decode_one_block(
    band: &BandState,
    bidx: usize,
    bx: u32,
    by: u32,
    cbw_exp: u32,
    cbh_exp: u32,
    subband_mb: u32,
    roishift: u32,
    reversible: bool,
    subband_for_ebcot: Subband,
    cblksty: u32,
    body: &[u8],
    merge_scratch: &mut Vec<u8>,
    scratch: &mut ebcot::TileScratch,
) -> Result<Vec<i32>> {
    let state = &band.blocks[bidx].state;
    let (block_w, block_h) =
        precinct::codeblock_size_in_band(band.sb_box, cbw_exp, cbh_exp, bx, by);
    let block_mb = subband_mb.saturating_sub(state.zero_bit_planes);
    let seg_list = &band.blocks[bidx].segs;

    // Build segment slices over `body`. Single-part segments (the common case)
    // reference the body bytes directly with zero copy. Multi-part segments -
    // a LAZY / TERMALL segment continued across packets - are flattened into
    // `merge_scratch`, one contiguous range per multi-part segment.
    merge_scratch.clear();
    let mut merge_ranges: smallvec::SmallVec<[(usize, usize); 4]> = smallvec::SmallVec::new();
    for info in seg_list {
        if info.parts.len() > 1 {
            let start = merge_scratch.len();
            for &(s, e) in info.parts.iter() {
                merge_scratch.extend_from_slice(&body[s as usize..e as usize]);
            }
            merge_ranges.push((start, merge_scratch.len()));
        } else {
            merge_ranges.push((0, 0));
        }
    }
    let mut segs: smallvec::SmallVec<[ebcot::SegmentIn; 4]> =
        smallvec::SmallVec::with_capacity(seg_list.len());
    for (seg_idx, info) in seg_list.iter().enumerate() {
        let bytes: &[u8] = match info.parts.as_slice() {
            [] => &[],
            [(s, e)] => &body[*s as usize..*e as usize],
            _ => {
                let (ms, me) = merge_ranges[seg_idx];
                &merge_scratch[ms..me]
            }
        };
        segs.push(ebcot::SegmentIn {
            bytes,
            passes: info.passes,
            is_raw: info.is_raw,
        });
    }
    // HT-mixed tile-component (code-block-style bits 6 and 7 both set): each
    // code-block is independently HT or MQ, determined from its HT-set
    // structure. Not supported yet -- error cleanly rather than MQ-decode HT
    // bytes into garbage.
    if (cblksty & 0xC0) == 0xC0 {
        return Err(DecodeError::Unsupported(
            "HTJ2K HT-mixed code-blocks (COD/COC style bit 7) are not supported".into(),
        ));
    }

    // HTONLY tile-component (code-block-style bit 6 set, bit 7 clear): the
    // code-blocks are HT-coded, so route through the HT cleanup decoder rather
    // than the MQ Tier-1 path.
    if (cblksty & 0xC0) == 0x40 {
        // HT code-block. `packet::seg_maxpasses` splits the passes into codeword
        // segments so that seg 0 is the HT cleanup segment and seg 1 (when
        // present) is the HT refinement segment (SigProp + optional MagRef).
        // `z_blk` (total passes) selects which refinement passes ran; `p_shift`
        // aligns the cleanup magnitude onto the block's bit-plane-0 frame.
        let z_blk: u32 = segs.iter().map(|s| s.passes).sum();
        let cleanup: &[u8] = segs.first().map(|s| s.bytes).unwrap_or(&[]);
        let refine: Option<&[u8]> = segs.get(1).map(|s| s.bytes);
        let p_shift = block_mb.saturating_sub(1);
        let vsc = (cblksty & ebcot::CBLKSTY_VSC) != 0;
        let mut coeffs = if cleanup.len() >= 2 {
            crate::ht::decode_ht(
                cleanup,
                refine,
                block_w as usize,
                block_h as usize,
                p_shift,
                z_blk,
                vsc,
            )?
        } else {
            vec![0i32; block_w as usize * block_h as usize]
        };
        if roishift > 0 {
            for v in coeffs.iter_mut() {
                *v = crate::ht::unshift_roi(*v, roishift);
            }
        }
        return Ok(coeffs);
    }

    ebcot::decode_codeblock_reconstructed(
        &segs,
        block_w as usize,
        block_h as usize,
        subband_for_ebcot,
        block_mb,
        cblksty,
        roishift,
        !reversible,
        scratch,
    )
}
}
