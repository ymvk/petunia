// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The interleaved 8 and 16-bit tiles, written from what a decode leaves.
//!
//! A decode can leave a component's last 5-3 level, the inverse RCT, the
//! rounding of a 9-7 plane and the DC level shift to its caller. The functions
//! here fold those steps into the one pass that writes the pixels, a strip of
//! rows to a thread, or a tile at a time for a codestream of several tiles.
//! [`tile_u8`] and [`tile_u16`] write any other image from finished samples,
//! repeating the samples of a subsampled component over the image grid.

x86_v3_items! {
use crate::color;
use crate::decode::{Deferred, Placed, decode_with};
use crate::dwt;
use crate::error::{DecodeError, Result};
use crate::image::{Image, ImageComponent, TileU16, TileU8};
use crate::synthesis::round_all;

/// A component's DC level shift and clamp (ISO/IEC 15444-1 G.1.2) as one
/// step, `clamp(sample + offset, lo, hi)`: for an unsigned component the shift
/// by `2^(depth-1)` and the clamp to `[0, 2^depth - 1]`, for a signed one the
/// clamp to `[-2^(depth-1), 2^(depth-1) - 1]` alone. Depths 1 to 31.
#[derive(Clone, Copy)]
pub(crate) struct Level {
    offset: i32,
    lo: i32,
    hi: i32,
}

impl Level {
    pub(crate) fn of(c: &ImageComponent) -> Level {
        let bd = u32::from(c.bit_depth);
        let half = 1i32 << (bd - 1);
        if c.is_signed {
            Level { offset: 0, lo: -half, hi: half - 1 }
        } else {
            Level { offset: half, lo: 0, hi: if bd >= 31 { i32::MAX } else { (1i32 << bd) - 1 } }
        }
    }

    #[inline(always)]
    pub(crate) fn apply(self, s: i32) -> i32 {
        // The clamp before the shift, so that the sum cannot overflow.
        s.clamp(self.lo - self.offset, self.hi - self.offset) + self.offset
    }

    /// The level step followed by the clamp to a byte, as one clamp: both
    /// ranges hold 0, so they meet.
    fn to_byte(self) -> Level {
        Level { offset: self.offset, lo: self.lo.max(0), hi: self.hi.min(255) }
    }
}

/// Where a fused output reads a component's rows: its samples, or a cursor
/// over its last transform level. (A cursor is large, but a decode makes one
/// source a component a strip.)
#[allow(clippy::large_enum_variant)]
enum RowSource<'a> {
    Plane(&'a [i32]),
    Level(dwt::LevelCursor<'a>),
}

impl RowSource<'_> {
    /// Row `y` of `w` samples; a cursor hands its rows out in order.
    fn row(&mut self, y: usize, w: usize) -> Result<&[i32]> {
        match self {
            RowSource::Plane(p) => Ok(&p[y * w..(y + 1) * w]),
            RowSource::Level(l) => l.next_row(),
        }
    }
}

/// Whether every component of `img` is `w x h`, with its samples there or,
/// when `last` holds levels, a `w x h` last level for each.
fn rows_fit(img: &Image, last: &[dwt::LevelRows53<'_>], w: usize, h: usize) -> bool {
    img.components.iter().all(|c| c.width as usize == w && c.height as usize == h)
        && if last.is_empty() {
            img.components.iter().all(|c| c.samples.len() >= w * h)
        } else {
            last.len() == img.components.len() && last.iter().all(|l| l.w == w && l.h == h)
        }
}

/// The components' row sources, from row `from`, over what [`rows_fit`]
/// found.
fn row_sources<'a>(
    img: &'a Image,
    last: &'a [dwt::LevelRows53<'a>],
    w: usize,
    h: usize,
    from: usize,
) -> Vec<RowSource<'a>> {
    if last.is_empty() {
        img.components.iter().map(|c| RowSource::Plane(&c.samples[..w * h])).collect()
    } else {
        last.iter().map(|l| RowSource::Level(l.rows(from))).collect()
    }
}

/// Make a fused tile's `out` (`w * ncomp * bytes` a row) a strip of rows at a
/// time, the strips on as many threads as decode the tile's blocks: `put`
/// writes rows from `from` into its strip from the sources that start there.
/// A row of a cursor needs the two above it, so a strip of at least 16 rows
/// repeats at most an eighth of its work.
fn by_strips(
    out: &mut [u8],
    row_bytes: usize,
    h: usize,
    put: impl Fn(usize, &mut [u8]) -> Result<()> + Sync,
) -> Result<()> {
    let strips = crate::image::t1_threads().min(h.div_ceil(16)).max(1);
    let per = h.div_ceil(strips);
    let chunks: Vec<_> = out.chunks_mut(per * row_bytes).map(std::sync::Mutex::new).collect();
    let failed = std::sync::Mutex::new(None);
    petunia_kernels::pool::for_units(chunks.len(), strips, |i| {
        let mut chunk = chunks[i].lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Err(e) = put(i * per, &mut chunk) {
            failed.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get_or_insert(e);
        }
    });
    failed.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner).map_or(Ok(()), Err)
}

/// The magnitude below which a 16-bit output row takes the inverse RCT, the
/// level shift and the clamp in 16 bits: every sum on the way stays below
/// `2^15`.
const NARROW_OUTPUT: u32 = 1 << 13;

/// [`fused_u8`]'s rows from `from` on, for components of at most 14 bits
/// whose levels are all 16-bit stripes: their 16-bit cursors' rows into
/// `rows`, of `w` pixels each, through the inverse RCT, level shift and clamp
/// in 16-bit lanes. A row too wide for that stops it with
/// [`dwt::Halt::TooWide`].
fn narrow_rows_u8<'o>(
    last: &[dwt::LevelRows53<'_>],
    level: &[Level],
    rct: bool,
    w: usize,
    from: usize,
    rows: impl Iterator<Item = &'o mut [u8]>,
) -> std::result::Result<(), dwt::Halt> {
    let mut cursors: Vec<dwt::LevelCursor16> = last.iter().map(|l| l.rows16(from)).collect();
    // A level step's offset and bounds, all within 16 bits for a byte.
    let narrow = |k: Level| (k.offset as i16, k.lo as i16, k.hi as i16);
    if let [c0] = cursors.as_mut_slice() {
        let (off, lo, hi) = narrow(level[0]);
        for out in rows {
            let (r, b) = c0.next_row()?;
            #[cfg(test)]
            crate::recycle::NARROW_PEAK.fetch_max(b, std::sync::atomic::Ordering::Relaxed);
            if b >= NARROW_OUTPUT {
                return Err(dwt::Halt::TooWide);
            }
            for (px, &v) in out.iter_mut().zip(r) {
                *px = v.wrapping_add(off).clamp(lo, hi) as u8;
            }
        }
    } else if let [c0, c1, c2] = cursors.as_mut_slice() {
        let [k0, k1, k2] = [narrow(level[0]), narrow(level[1]), narrow(level[2])];
        let mut planes = vec![0u8; 3 * w];
        let (p0, rest) = planes.split_at_mut(w);
        let (p1, p2) = rest.split_at_mut(w);
        for out in rows {
            let ((r0, b0), (r1, b1), (r2, b2)) = (c0.next_row()?, c1.next_row()?, c2.next_row()?);
            #[cfg(test)]
            crate::recycle::NARROW_PEAK.fetch_max(b0.max(b1).max(b2), std::sync::atomic::Ordering::Relaxed);
            if b0.max(b1).max(b2) >= NARROW_OUTPUT {
                return Err(dwt::Halt::TooWide);
            }
            let px = p0.iter_mut().zip(p1.iter_mut()).zip(p2.iter_mut()).zip(r0.iter().zip(r1).zip(r2));
            let byte = |v: i16, (off, lo, hi): (i16, i16, i16)| v.wrapping_add(off).clamp(lo, hi) as u8;
            if rct {
                for (((r, g), b), ((&y, &cb), &cr)) in px {
                    let gg = y.wrapping_sub(cb.wrapping_add(cr) >> 2);
                    (*r, *g, *b) = (byte(cr.wrapping_add(gg), k0), byte(gg, k1), byte(cb.wrapping_add(gg), k2));
                }
            } else {
                for (((r, g), b), ((&a, &bb), &c)) in px {
                    (*r, *g, *b) = (byte(a, k0), byte(bb, k1), byte(c, k2));
                }
            }
            petunia_kernels::planar::interleave_u8_3(p0, p1, p2, out);
        }
    }
    Ok(())
}

/// [`tile_u8`] with what [`decode_with`] deferred folded into the same pass,
/// for one or three components on the full grid; `None` otherwise.
pub(crate) fn fused_u8(img: &Image, deferred: &mut Deferred) -> Option<Result<TileU8>> {
    let w = img.width as usize;
    let h = img.height as usize;
    let ncomp = img.components.len();
    if w == 0 || h == 0 || !(ncomp == 1 || ncomp == 3) || !deferred.level || !rows_fit(img, &deferred.last, w, h) {
        return None;
    }
    let level: Vec<Level> = img.components.iter().map(|c| Level::of(c).to_byte()).collect();
    let (rct, last) = (deferred.rct, std::mem::take(&mut deferred.last));
    let mut data = vec![0u8; w * h * ncomp];
    // Components of at most 14 bits whose levels are all 16-bit stripes take
    // the 16-bit transform; rows too wide for it are made in 32 bits below,
    // over the same levels.
    let shallow = img.components.iter().all(|c| c.bit_depth <= 14);
    if shallow && !last.is_empty() && last.iter().all(|l| l.is_narrow()) {
        let wide = std::sync::atomic::AtomicBool::new(false);
        let made = by_strips(&mut data, w * ncomp, h, |from, out| {
            match narrow_rows_u8(&last, &level, rct, w, from, out.chunks_exact_mut(w * ncomp)) {
                Ok(()) => Ok(()),
                Err(dwt::Halt::Broken(e)) => Err(e),
                Err(dwt::Halt::TooWide) => {
                    wide.store(true, std::sync::atomic::Ordering::Relaxed);
                    Ok(())
                }
            }
        });
        #[cfg(test)]
        if wide.load(std::sync::atomic::Ordering::Relaxed) {
            crate::recycle::NARROW_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if !wide.load(std::sync::atomic::Ordering::Relaxed) {
            for l in last {
                l.recycle();
            }
            let (width, height, components, mct_applied) = (img.width, img.height, ncomp as u8, img.mct_applied);
            return Some(made.map(|()| TileU8 { width, height, components, data, mct_applied }));
        }
    }
    let made = by_strips(&mut data, w * ncomp, h, |from, out| {
        let mut sources = row_sources(img, &last, w, h, from);
        wide_rows_u8(&mut sources, &level, rct, w, from, out.chunks_exact_mut(w * ncomp))
    });
    for l in last {
        l.recycle();
    }
    let (width, height, components, mct_applied) = (img.width, img.height, ncomp as u8, img.mct_applied);
    let tile = TileU8 { width, height, components, data, mct_applied };
    Some(made.map(|()| tile))
}

/// [`tile_u8`] from the unrounded samples [`decode_with`] left, rounding,
/// level shifting, clamping, upsampling and interleaving a row at a time, for
/// one or three components; `None` otherwise.
pub(crate) fn planes_u8(img: &Image, deferred: &mut Deferred, ycc: bool) -> Option<Result<TileU8>> {
    let w = img.width as usize;
    let h = img.height as usize;
    let ncomp = img.components.len();
    let fits = deferred.planes.len() == ncomp
        && img.components.iter().zip(&deferred.planes).all(|(c, p)| {
            c.width != 0 && c.height != 0 && p.len() == c.width as usize * c.height as usize
        });
    if w == 0 || h == 0 || !(ncomp == 1 || ncomp == 3) || !deferred.level || deferred.rct || !fits {
        return None;
    }
    let maps: Vec<Nearest> = img.components.iter().map(|c| Nearest::new(c.width, c.height, w, h)).collect();
    let level: Vec<Level> = img.components.iter().map(|c| Level::of(c).to_byte()).collect();
    let planes = std::mem::take(&mut deferred.planes);
    let mut data = vec![0u8; w * h * ncomp];
    let made = by_strips(&mut data, w * ncomp, h, |from, out| {
        plane_rows_u8(&planes, &maps, &level, w, from, ycc && ncomp == 3, out.chunks_exact_mut(w * ncomp));
        Ok(())
    });
    for p in planes {
        crate::recycle::give(p);
    }
    let (width, height, components, mct_applied) = (img.width, img.height, ncomp as u8, img.mct_applied);
    Some(made.map(|()| TileU8 { width, height, components, data, mct_applied }))
}

/// [`planes_u8`]'s rows from `from` on: each component's source row rounded
/// into 32 bits, level shifted and clamped into bytes, those widened to `w`
/// through its map, a half-width row by doubling each byte, and the three
/// interleaved.
fn plane_rows_u8<'o>(
    planes: &[Vec<f32>],
    maps: &[Nearest],
    level: &[Level],
    w: usize,
    from: usize,
    ycc: bool,
    rows: impl Iterator<Item = &'o mut [u8]>,
) {
    let widest = maps.iter().map(|m| m.cw).max().unwrap_or(0);
    let mut whole = vec![0i32; widest];
    let mut narrow = vec![0u8; widest];
    let mut wide = vec![0u8; 3 * w];
    let halves: Vec<bool> = maps.iter().map(|m| m.cols.iter().enumerate().all(|(x, &s)| s == x / 2)).collect();
    let fused = ycc
        && maps[0].cw == w
        && halves[1]
        && halves[2]
        && maps[1].cw == w.div_ceil(2)
        && maps[2].cw == w.div_ceil(2)
        && level.iter().all(|k| (k.offset, k.lo, k.hi) == (128, 0, 255));
    for (y, out) in (from..).zip(rows) {
        if fused {
            let at = |c: usize| {
                let (m, p) = (&maps[c], &planes[c]);
                m.rows.get(y).map(|&sy| &p[sy * m.cw..(sy + 1) * m.cw])
            };
            if let (Some(a), Some(b), Some(c)) = (at(0), at(1), at(2))
                && petunia_kernels::ycc::halves_to_rgb8(a, b, c, out)
            {
                continue;
            }
        }
        for (c, (map, plane)) in maps.iter().zip(planes).enumerate() {
            let Some(&sy) = map.rows.get(y) else { continue };
            let src = &plane[sy * map.cw..(sy + 1) * map.cw];
            let row = &mut whole[..map.cw];
            round_all(src, row);
            let k = level[c];
            let dst = if planes.len() == 1 { &mut *out } else { &mut wide[c * w..(c + 1) * w] };
            if map.cw == w {
                for (d, &s) in dst.iter_mut().zip(row.iter()) {
                    *d = k.apply(s) as u8;
                }
            } else {
                let bytes = &mut narrow[..map.cw];
                for (d, &s) in bytes.iter_mut().zip(row.iter()) {
                    *d = k.apply(s) as u8;
                }
                if halves[c] {
                    let (pairs, odd) = dst.as_chunks_mut::<2>();
                    for (d, &b) in pairs.iter_mut().zip(bytes.iter()) {
                        *d = [b, b];
                    }
                    if let [last] = odd {
                        *last = bytes[w / 2];
                    }
                } else {
                    for (d, &x) in dst.iter_mut().zip(&map.cols) {
                        *d = bytes[x];
                    }
                }
            }
        }
        if planes.len() == 3 {
            let (p0, rest) = wide.split_at(w);
            let (p1, p2) = rest.split_at(w);
            petunia_kernels::planar::interleave_u8_3(p0, p1, p2, out);
            if ycc {
                color::ict_inverse_rgb8_inplace(out);
            }
        }
    }
}

/// [`fused_u8`]'s rows from `from` on in 32 bits: `sources`' rows into
/// `rows`, of `w` pixels each, through the inverse RCT, level shift and clamp.
fn wide_rows_u8<'o>(
    sources: &mut [RowSource<'_>],
    level: &[Level],
    rct: bool,
    w: usize,
    from: usize,
    rows: impl Iterator<Item = &'o mut [u8]>,
) -> Result<()> {
    if let [c0] = sources {
        let k = level[0];
        for (y, out) in (from..).zip(rows) {
            for (px, &s) in out.iter_mut().zip(c0.row(y, w)?) {
                *px = k.apply(s) as u8;
            }
        }
    } else if let [c0, c1, c2] = sources {
        // A row at a time: the three bytes of each pixel into three
        // planes, which vectorises, then interleaved by the kernel.
        let [k0, k1, k2] = [level[0], level[1], level[2]];
        let mut planes = vec![0u8; 3 * w];
        let (p0, rest) = planes.split_at_mut(w);
        let (p1, p2) = rest.split_at_mut(w);
        for (y, out) in (from..).zip(rows) {
            let (r0, r1, r2) = (c0.row(y, w)?, c1.row(y, w)?, c2.row(y, w)?);
            let px = p0.iter_mut().zip(p1.iter_mut()).zip(p2.iter_mut()).zip(r0.iter().zip(r1).zip(r2));
            if rct {
                for (((r, g), b), ((&y, &cb), &cr)) in px {
                    let (vr, vg, vb) = color::rct_inverse(y, cb, cr);
                    (*r, *g, *b) = (k0.apply(vr) as u8, k1.apply(vg) as u8, k2.apply(vb) as u8);
                }
            } else {
                for (((r, g), b), ((&a, &bb), &c)) in px {
                    (*r, *g, *b) = (k0.apply(a) as u8, k1.apply(bb) as u8, k2.apply(c) as u8);
                }
            }
            petunia_kernels::planar::interleave_u8_3(p0, p1, p2, out);
        }
    }
    Ok(())
}

/// The output rows of a tile at `t` in an image whose rows are `stride`
/// bytes of `n` components a pixel: `t.h` rows of `t.w` pixels each.
fn tile_rows<'o>(data: &'o mut [u8], stride: usize, n: usize, t: &Placed) -> impl Iterator<Item = &'o mut [u8]> {
    let (x0, x1) = (t.x * n, (t.x + t.w) * n);
    data[t.y * stride..].chunks_exact_mut(stride).take(t.h).map(move |r| &mut r[x0..x1])
}

/// Whether a tile at `t` lies in a `w x h` image, each of its `n` levels the
/// tile's size.
fn tile_fits(t: &Placed, w: usize, h: usize, n: usize) -> bool {
    t.x + t.w <= w
        && t.y + t.h <= h
        && t.w > 0
        && n > 0
        && (t.last.is_empty() || (t.last.len() == n && t.last.iter().all(|l| l.w == t.w && l.h == t.h)))
}

/// [`decode_tile_u8`] of the codestream `cs` of several tiles, one thread
/// decoding: each tile's levels go into its place in the output as the tile is
/// decoded, so neither a component nor a band is ever held whole. `None` for a
/// codestream [`decode_with`]'s sink doesn't take.
pub(crate) fn tiles_u8(cs: &[u8]) -> Option<Result<TileU8>> {
    // The output, the image's size, each component's level step and clamp,
    // and whether every component is shallow enough for 16-bit rows, made
    // when the first tile arrives.
    type Made = (Vec<u8>, (usize, usize), Vec<Level>, bool);
    let mut made: Option<Made> = None;
    let mut sink = |comps: &[ImageComponent], t: Placed| -> Result<bool> {
        let (data, (w, h), level, shallow) = made.get_or_insert_with(|| {
            let (w, h) = (comps[0].width as usize, comps[0].height as usize);
            let level = comps.iter().map(|c| Level::of(c).to_byte()).collect();
            let shallow = comps.iter().all(|c| c.bit_depth <= 14);
            (vec![0u8; w * h * comps.len()], (w, h), level, shallow)
        });
        let n = level.len();
        if !tile_fits(&t, *w, *h, n) {
            return Ok(false);
        }
        let stride = *w * n;
        if t.last.is_empty() {
            // Zero, through the level step.
            let px: Vec<u8> = level.iter().map(|k| k.apply(0) as u8).collect();
            for row in tile_rows(data, stride, n, &t) {
                for out in row.chunks_exact_mut(n) {
                    out.copy_from_slice(&px);
                }
            }
            return Ok(true);
        }
        if *shallow && t.last.iter().all(|l| l.is_narrow()) {
            match narrow_rows_u8(&t.last, level, t.rct, t.w, 0, tile_rows(data, stride, n, &t)) {
                Ok(()) => {
                    for l in t.last {
                        l.recycle();
                    }
                    return Ok(true);
                }
                Err(dwt::Halt::Broken(e)) => return Err(e),
                Err(dwt::Halt::TooWide) => {
                    #[cfg(test)]
                    crate::recycle::NARROW_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        let mut sources: Vec<RowSource> = t.last.iter().map(|l| RowSource::Level(l.rows(0))).collect();
        wide_rows_u8(&mut sources, level, t.rct, t.w, 0, tile_rows(data, stride, n, &t))?;
        drop(sources);
        for l in t.last {
            l.recycle();
        }
        Ok(true)
    };
    let (img, deferred) = match decode_with(cs, true, true, false, Some(&mut sink)) {
        Ok(d) => d,
        Err(e) => return Some(Err(e)),
    };
    if deferred.refused {
        return None;
    }
    let (data, ..) = made?;
    let (width, height, components, mct_applied) = (img.width, img.height, img.components.len() as u8, img.mct_applied);
    Some(Ok(TileU8 { width, height, components, data, mct_applied }))
}

/// The body of [`decode_tile_u8`].
pub(crate) fn tile_u8(img: &Image) -> Result<TileU8> {
    let ncomp = img.components.len();
    if ncomp == 0 || (ncomp != 1 && ncomp != 3) {
        return Err(DecodeError::Unsupported(format!(
            "jpeg2000 tile with {ncomp} components - only 1 (gray) or 3 (RGB) are handled here"
        )));
    }
    let w = img.width as usize;
    let h = img.height as usize;

    // Fast path: every component already covers the full image grid
    // (the common case for OME-TIFF / Xenium morphology / brightfield
    // codestreams that don't sub-sample chroma). Skip the per-pixel
    // `(x * cw / w).min(cw - 1)` division entirely and walk the
    // planar component buffers in lockstep. The compiler vectorises
    // the tight `clamp(0, 255) as u8` inner loop on aarch64 / x86-64
    // without explicit SIMD; profiling on test_006.ome.tiff showed
    // the division-removal alone cut decode_tile_u8 by ~30%.
    let no_subsample = img
        .components
        .iter()
        .all(|c| c.width as usize == w && c.height as usize == h);
    let pixels = w * h;
    let mut data = Vec::with_capacity(pixels * ncomp);
    if no_subsample {
        let byte = |s: i32| s.clamp(0, 255) as u8;
        if ncomp == 1 {
            let c0 = &img.components[0].samples;
            data.extend(c0.iter().map(|&s| byte(s)));
        } else {
            let c0 = &img.components[0].samples[..pixels];
            let c1 = &img.components[1].samples[..pixels];
            let c2 = &img.components[2].samples[..pixels];
            data.resize(pixels * 3, 0);
            for (px, ((&a, &b), &c)) in data.as_chunks_mut::<3>().0.iter_mut().zip(c0.iter().zip(c1).zip(c2)) {
                *px = [byte(a), byte(b), byte(c)];
            }
        }
        return Ok(TileU8 {
            width: img.width,
            height: img.height,
            components: ncomp as u8,
            data,
            mct_applied: img.mct_applied,
        });
    }

    // Subsampled fallback: nearest-neighbour upsample, each component's
    // column and row mapping tabled once rather than divided out per pixel.
    let maps: Vec<Nearest> = img.components.iter().map(|c| Nearest::new(c.width, c.height, w, h)).collect();
    data.resize(pixels * ncomp, 0);
    upsample_rows(&img.components, &maps, w, h, &mut data, |c, s, px| px[c] = s.clamp(0, 255) as u8);
    Ok(TileU8 {
        width: img.width,
        height: img.height,
        components: ncomp as u8,
        data,
        mct_applied: img.mct_applied,
    })
}

/// [`tile_u16`] with what [`decode_with`] deferred folded into the same pass,
/// for one or three components of at most 16 bits on the full grid; `None`
/// otherwise.
pub(crate) fn fused_u16(img: &Image, deferred: &mut Deferred) -> Option<Result<TileU16>> {
    let w = img.width as usize;
    let h = img.height as usize;
    let ncomp = img.components.len();
    if w == 0 || h == 0 || !(ncomp == 1 || ncomp == 3) || !deferred.level || !rows_fit(img, &deferred.last, w, h) {
        return None;
    }
    let level = Level16::of(&img.components)?;
    let (rct, last) = (deferred.rct, std::mem::take(&mut deferred.last));
    let mut data = vec![0u8; w * h * ncomp * 2];
    let made = by_strips(&mut data, 2 * w * ncomp, h, |from, out| {
        let mut sources = row_sources(img, &last, w, h, from);
        wide_rows_u16(&mut sources, &level, rct, w, from, out.chunks_exact_mut(2 * w * ncomp))
    });
    for l in last {
        l.recycle();
    }
    let (width, height, components, mct_applied) = (img.width, img.height, ncomp as u8, img.mct_applied);
    let tile = TileU16 { width, height, components, data, mct_applied };
    Some(made.map(|()| tile))
}

/// The step from samples as the transforms leave them, centred on zero, to
/// their stored values in 16 bits.
enum Level16 {
    /// Unsigned 16-bit components, whose step is [`centred16`].
    Full,
    /// Any others: each component's own.
    Own(Vec<Level>),
}

impl Level16 {
    /// `None` when a component has more than 16 bits.
    fn of(comps: &[ImageComponent]) -> Option<Level16> {
        if comps.iter().all(|c| c.bit_depth == 16 && !c.is_signed) {
            return Some(Level16::Full);
        }
        // A closure, not `Level::of` itself: in the x86-64-v3 copy that carries
        // the target features, and such a function is no `Fn`.
        #[allow(clippy::redundant_closure)]
        comps.iter().all(|c| c.bit_depth <= 16).then(|| Level16::Own(comps.iter().map(|c| Level::of(c)).collect()))
    }
}

/// [`fused_u16`]'s rows from `from` on: `sources`' rows into `rows`, of `w`
/// pixels each, through the inverse RCT and `level`.
fn wide_rows_u16<'o>(
    sources: &mut [RowSource<'_>],
    level: &Level16,
    rct: bool,
    w: usize,
    from: usize,
    rows: impl Iterator<Item = &'o mut [u8]>,
) -> Result<()> {
    match level {
        Level16::Full => put_rows_u16(sources, |_| centred16, rct, w, from, rows),
        Level16::Own(own) => put_rows_u16(sources, |c| { let k = own[c]; move |s| k.apply(s) as u16 }, rct, w, from, rows),
    }
}

/// [`wide_rows_u16`] with component `c`'s step `step(c)`.
fn put_rows_u16<'o, F: Fn(i32) -> u16>(
    sources: &mut [RowSource<'_>],
    step: impl Fn(usize) -> F,
    rct: bool,
    w: usize,
    from: usize,
    rows: impl Iterator<Item = &'o mut [u8]>,
) -> Result<()> {
    if let [c0] = sources {
        let k0 = step(0);
        for (y, out) in (from..).zip(rows) {
            for (px, &s) in out.as_chunks_mut::<2>().0.iter_mut().zip(c0.row(y, w)?) {
                *px = k0(s).to_le_bytes();
            }
        }
    } else if let [c0, c1, c2] = sources {
        let (k0, k1, k2) = (step(0), step(1), step(2));
        for (y, out) in (from..).zip(rows) {
            let (r0, r1, r2) = (c0.row(y, w)?, c1.row(y, w)?, c2.row(y, w)?);
            for (px, ((&a, &b), &c)) in out.as_chunks_mut::<6>().0.iter_mut().zip(r0.iter().zip(r1).zip(r2)) {
                let (a, b, c) = if rct { color::rct_inverse(a, b, c) } else { (a, b, c) };
                let [a0, a1] = k0(a).to_le_bytes();
                let [b0, b1] = k1(b).to_le_bytes();
                let [c0, c1] = k2(c).to_le_bytes();
                *px = [a0, a1, b0, b1, c0, c1];
            }
        }
    }
    Ok(())
}

/// A sample of an unsigned 16-bit component as the transforms leave it, centred
/// on zero, as its value. The level step adds 2^15, which after a clamp to the
/// 16 signed bits is a flip of the top one.
#[inline(always)]
fn centred16(s: i32) -> u16 {
    s.clamp(-0x8000, 0x7FFF) as i16 as u16 ^ 0x8000
}

/// [`decode_tile_u16`] of the codestream `cs` of several tiles of components
/// of at most 16 bits, as [`tiles_u8`] makes 8-bit ones.
pub(crate) fn tiles_u16(cs: &[u8]) -> Option<Result<TileU16>> {
    // The output, the image's size and its components' steps, made when the
    // first tile arrives; none when a component has more than 16 bits.
    type Made = (Vec<u8>, (usize, usize), Level16);
    let mut made: Option<Option<Made>> = None;
    let mut sink = |comps: &[ImageComponent], t: Placed| -> Result<bool> {
        let made = made.get_or_insert_with(|| {
            let (w, h) = (comps[0].width as usize, comps[0].height as usize);
            Level16::of(comps).map(|level| (vec![0u8; w * h * comps.len() * 2], (w, h), level))
        });
        let Some((data, (w, h), level)) = made else {
            return Ok(false);
        };
        let n = comps.len();
        if !tile_fits(&t, *w, *h, n) {
            return Ok(false);
        }
        let stride = *w * n * 2;
        if t.last.is_empty() {
            let grey: Vec<[u8; 2]> = comps.iter().map(|c| (Level::of(c).apply(0) as u16).to_le_bytes()).collect();
            for row in tile_rows(data, stride, 2 * n, &t) {
                for px in row.chunks_exact_mut(2 * n) {
                    px.copy_from_slice(grey.as_flattened());
                }
            }
            return Ok(true);
        }
        let mut sources: Vec<RowSource> = t.last.iter().map(|l| RowSource::Level(l.rows(0))).collect();
        wide_rows_u16(&mut sources, level, t.rct, t.w, 0, tile_rows(data, stride, 2 * n, &t))?;
        drop(sources);
        for l in t.last {
            l.recycle();
        }
        Ok(true)
    };
    let (img, deferred) = match decode_with(cs, true, true, false, Some(&mut sink)) {
        Ok(d) => d,
        Err(e) => return Some(Err(e)),
    };
    if deferred.refused {
        return None;
    }
    let (data, ..) = made??;
    let (width, height, components, mct_applied) = (img.width, img.height, img.components.len() as u8, img.mct_applied);
    Some(Ok(TileU16 { width, height, components, data, mct_applied }))
}

/// The body of [`decode_tile_u16`]: `img`'s samples, which their level step
/// has left at their stored values, in 16 bits.
pub(crate) fn tile_u16(img: &Image) -> Result<TileU16> {
    let ncomp = img.components.len();
    if ncomp == 0 || (ncomp != 1 && ncomp != 3) {
        return Err(DecodeError::Unsupported(format!(
            "jpeg2000 tile with {ncomp} components - only 1 (gray) or 3 (RGB) are handled here"
        )));
    }
    if let Some(c) = img.components.iter().find(|c| c.bit_depth > 16) {
        return Err(DecodeError::Unsupported(format!("jpeg2000 samples of {} bits as 16-bit ones", c.bit_depth)));
    }
    let w = img.width as usize;
    let h = img.height as usize;
    let pixels = w * h;
    let mut data = vec![0u8; pixels * ncomp * 2];
    let on_grid = img.components.iter().all(|c| c.width as usize == w && c.height as usize == h);
    match img.components.as_slice() {
        [c0] if on_grid => {
            for (px, &s) in data.as_chunks_mut::<2>().0.iter_mut().zip(&c0.samples[..pixels]) {
                *px = (s as u16).to_le_bytes();
            }
        }
        [c0, c1, c2] if on_grid => {
            let (c0, c1, c2) = (&c0.samples[..pixels], &c1.samples[..pixels], &c2.samples[..pixels]);
            for (px, ((&a, &b), &c)) in data.as_chunks_mut::<6>().0.iter_mut().zip(c0.iter().zip(c1).zip(c2)) {
                let [a0, a1] = (a as u16).to_le_bytes();
                let [b0, b1] = (b as u16).to_le_bytes();
                let [c0, c1] = (c as u16).to_le_bytes();
                *px = [a0, a1, b0, b1, c0, c1];
            }
        }
        comps => {
            // Nearest-neighbour upsample, each component's column and row
            // mapping tabled once rather than divided out per pixel.
            let maps: Vec<Nearest> = comps.iter().map(|c| Nearest::new(c.width, c.height, w, h)).collect();
            upsample_rows(comps, &maps, w, h, &mut data, |c, s, px| {
                px[2 * c..2 * c + 2].copy_from_slice(&(s as u16).to_le_bytes())
            });
        }
    }
    Ok(TileU16 {
        width: img.width,
        height: img.height,
        components: ncomp as u8,
        data,
        mct_applied: img.mct_applied,
    })
}

/// Nearest-neighbour addressing of a `cw x ch` component on the `w x h` image
/// grid, sample `(x * cw / w, y * ch / h)`, the columns and rows tabled.
struct Nearest {
    cw: usize,
    cols: Vec<usize>,
    rows: Vec<usize>,
}

impl Nearest {
    fn new(cw: u32, ch: u32, w: usize, h: usize) -> Self {
        let (cw, ch) = (cw as usize, ch as usize);
        let axis = |n: usize, full: usize| -> Vec<usize> {
            if n == 0 { Vec::new() } else { (0..full).map(|i| (i * n / full).min(n - 1)).collect() }
        };
        Nearest { cw, cols: axis(cw, w), rows: axis(ch, h) }
    }

    /// The source row of image row `y`, or `None` for an empty component.
    fn row<'s>(&self, samples: &'s [i32], y: usize) -> Option<&'s [i32]> {
        let start = self.rows.get(y)? * self.cw;
        samples.get(start..start + self.cw)
    }
}

/// Write each pixel of a `w x h` image, upsampled from `comps` through
/// `maps`, into `data`, where `put(c, sample, pixel)` places component `c`'s
/// sample in its pixel's bytes. A pixel of an empty component keeps its bytes.
fn upsample_rows(
    comps: &[ImageComponent],
    maps: &[Nearest],
    w: usize,
    h: usize,
    data: &mut [u8],
    put: impl Fn(usize, i32, &mut [u8]),
) {
    if w == 0 || h == 0 {
        return;
    }
    let pixel = data.len() / (w * h);
    for (y, out_row) in data.chunks_exact_mut(w * pixel).enumerate() {
        for (c, (comp, map)) in comps.iter().zip(maps).enumerate() {
            let Some(src) = map.row(&comp.samples, y) else { continue };
            for (px, &x) in out_row.chunks_exact_mut(pixel).zip(&map.cols) {
                put(c, src[x], px);
            }
        }
    }
}

#[cfg(test)]
mod tests;
}
