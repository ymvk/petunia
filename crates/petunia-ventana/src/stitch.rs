// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Un-overlapping the camera frames of an unstitched BIF.
//!
//! # The layout
//!
//! Frame positions were established by locating each frame inside a reference
//! stitch, and the result is simpler than the `<TileJointInfo>` block suggests.
//!
//! - `y` is constant across a row and `x` is constant down a column. The
//!   per-joint perpendicular values are registration residuals the stitcher
//!   already resolved, not per-frame offsets; applying them cumulatively drifts
//!   thousands of pixels across a slide.
//! - The advance is uniform but fractional. Frame `c` starts at
//!   `round(c * advance)`, so consecutive steps alternate between two integers,
//!   which no single integer overlap can produce.
//! - The advance comes from the mean of the non-zero overlaps in that
//!   direction. Joints with `FlagJoined="0"` carry a zero overlap and are ones
//!   the scanner's registration declined, so they are excluded rather than
//!   counted as no overlap. When every joined frame measured zero, the frames
//!   abut and the advance is the frame size.
//!
//! # Levels
//!
//! Coarser IFDs store the same frames butt-joined at half size and re-tiled, so
//! the un-overlapping applies at every level and each level's frame is the
//! proportional slice `[c * stored_w / cols, (c + 1) * stored_w / cols)` of
//! that level's raster. Output level sizes follow by repeated round-half-up
//! halving.
//!
//! # Crop, never scale, and never clamp the slot
//!
//! A frame's slot is the distance to the next frame's origin, which at level 0
//! is smaller than the frame. The source is cropped to the slot and the tail
//! dropped; scaling the frame into the smaller slot instead would compress
//! every frame by the overlap fraction and band the whole slide.
//!
//! The slot itself is never clamped to its frame's size. At the coarsest levels
//! a frame and a slot are two or three pixels each, and rounding makes some row
//! slots one pixel taller than their source, so a clamp leaves those rows
//! unwritten and renders white lines across the slide. The slot stays whole and
//! the source read is clamped to the raster instead, which is safe because the
//! stored raster is butt-joined. Reading past a frame's own rows returns its
//! neighbour's rows, which is the correct adjacent content, so every output
//! pixel maps to a stored pixel at every level.

use std::collections::HashSet;

use petunia_core::schedule::{self, copy_rect, Canvas, Job, Paste};
use petunia_core::{Array, ChannelStorage, Error, LevelInfo, LevelRect, Result};
use petunia_tiff::InnerLevel;


/// Ceiling on the source bounding box a region read materialises in one decode.
///
/// 64 MiB covers every coarse level whole and a generous region at level 0.
/// Past it the per-frame path takes over, so a large read cannot become a large
/// allocation.
const CACHE_BYTES: usize = 64 * 1024 * 1024;

/// Output size from which the slots copy out of the decoded source box on
/// several threads.
///
/// A copy is bound by memory and not by the processor, so more threads copy
/// little faster, and on a server processor every core that wakes lowers the
/// clock of the ones already working. A 6.4 MB level copied on eight threads
/// read 1.1 to 1.4 times slower than copied on one on two such machines, the
/// decode before the copy paying for the cores the copy woke, and a 25 MB
/// level read in 0.6 to 0.9 of the time.
const PARALLEL_COPY_BYTES: usize = 8 * 1024 * 1024;

/// Whether the pixels of `rect`, each of `bpp` bytes, are few enough to decode
/// as one box.
fn holds(rect: LevelRect, bpp: usize) -> bool {
    let pixels = u64::from(rect.width()) * u64::from(rect.height());
    pixels.checked_mul(bpp as u64).is_some_and(|bytes| bytes <= CACHE_BYTES as u64)
}

/// The bytes of the pixels of `rect`, each of `bpp`.
///
/// # Errors
///
/// [`Error::InvalidOperation`] when they are more than a buffer holds.
fn region_bytes(rect: LevelRect, bpp: usize) -> Result<usize> {
    (rect.width() as usize)
        .checked_mul(rect.height() as usize)
        .and_then(|pixels| pixels.checked_mul(bpp))
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or_else(|| Error::InvalidOperation {
            operation: "read",
            reason: format!("a region of {} x {} pixels of {bpp} bytes is more than a buffer holds", rect.width(), rect.height()),
        })
}

/// Frame-grid geometry shared by every level of one area of interest.
#[derive(Debug, Clone, Copy)]
pub struct Grid {
    pub cols: u32,
    pub rows: u32,
    /// Level-0 advance in pixels, i.e. frame size minus mean overlap.
    pub advance_x: f64,
    pub advance_y: f64,
}

impl Grid {
    /// Level-0 output size, being the last frame's origin plus a whole frame.
    pub fn base_size(&self, frame_w: u32, frame_h: u32) -> (u32, u32) {
        let span = |n: u32, adv: f64, size: u32| {
            let last = ((f64::from(n.saturating_sub(1)) * adv).round()).max(0.0) as u32;
            last.saturating_add(size)
        };
        (
            span(self.cols, self.advance_x, frame_w),
            span(self.rows, self.advance_y, frame_h),
        )
    }
}

/// Round-half-up halving, the rule the stored level sizes follow.
pub fn half(n: u32) -> u32 {
    n.div_ceil(2).max(1)
}

/// One level of an unstitched BIF, holding the stored raster and each frame's
/// destination.
pub struct StitchLevel {
    inner: InnerLevel,
    info: LevelInfo,
    cols: u32,
    rows: u32,
    /// Output origin of each column / row.
    dx: Vec<u32>,
    dy: Vec<u32>,
    /// Source split of the stored raster, `cols + 1` / `rows + 1` edges.
    sx: Vec<u32>,
    sy: Vec<u32>,
    /// Whether every frame lands where the raster stores it (frames without
    /// overlap), so the stitched level is the raster itself.
    identity: bool,
}

impl StitchLevel {
    /// Build a level from its stored raster and the output size it must fill.
    ///
    /// A grid of no columns or no rows is read as one of them, the raster as
    /// one frame.
    pub fn new(inner: InnerLevel, grid: Grid, out_w: u32, out_h: u32) -> Self {
        let grid = Grid { cols: grid.cols.max(1), rows: grid.rows.max(1), ..grid };
        let (sw, sh) = (inner.info.width, inner.info.height);
        // Proportional partition of the stored raster into frames. Integer math
        // in u64 so a 128000-wide level times 125 cannot overflow, and so the
        // edges are exactly contiguous with no gap or double-count.
        let split = |total: u32, n: u32| -> Vec<u32> {
            (0..=n)
                .map(|i| ((u64::from(total) * u64::from(i)) / u64::from(n.max(1))) as u32)
                .collect()
        };
        let sx = split(sw, grid.cols);
        let sy = split(sh, grid.rows);

        // Output origins. Derived from *this level's* size rather than by
        // scaling the level-0 advance, so the last frame lands exactly on the
        // level's far edge by construction instead of a rounding away from it.
        let origins = |n: u32, out: u32, frame: u32| -> Vec<u32> {
            if n <= 1 {
                return vec![0];
            }
            let adv = f64::from(out.saturating_sub(frame)) / f64::from(n - 1);
            (0..n).map(|i| (f64::from(i) * adv).round() as u32).collect()
        };
        let dx = origins(grid.cols, out_w, sx[1] - sx[0]);
        let dy = origins(grid.rows, out_h, sy[1] - sy[0]);

        let mut info = inner.info.clone();
        info.width = out_w;
        info.height = out_h;
        // The tile the iterators should ask for is a frame's *slot*, not the
        // stored TIFF tile: that is the unit this level can serve without
        // touching two frames.
        info.tile_width = (dx.get(1).copied().unwrap_or(out_w)).min(out_w).max(1);
        info.tile_height = (dy.get(1).copied().unwrap_or(out_h)).min(out_h).max(1);
        let identity = (out_w, out_h) == (sw, sh)
            && dx[..] == sx[..grid.cols.max(1) as usize]
            && dy[..] == sy[..grid.rows.max(1) as usize];
        StitchLevel { inner, info, cols: grid.cols, rows: grid.rows, dx, dy, sx, sy, identity }
    }

    pub fn info_mut(&mut self) -> &mut LevelInfo {
        &mut self.info
    }

    /// The slot column `c` owns, running from its origin to the next frame's
    /// origin.
    ///
    /// The slot is not clamped to the frame's own width. It is normally
    /// narrower than the frame, but at the coarsest levels the two are a couple
    /// of pixels each and rounding can make a slot one pixel *wider*, as it
    /// does for 11 of 74 row slots at level 9 on the corpus slide. A clamp
    /// leaves those pixels unwritten, which renders as a white lattice across
    /// the whole slide.
    ///
    /// Leaving the slot whole is safe because the stored raster is butt-joined.
    /// Reading past a frame's own rows returns its neighbour's rows, which is
    /// the adjacent content anyway. [`Self::read_region`] therefore clamps the
    /// *source* to the raster and never the destination, so every output pixel
    /// maps to a stored pixel.
    fn slot_x(&self, c: usize) -> (u32, u32) {
        let next = if c + 1 < self.cols as usize {
            self.dx[c + 1]
        } else {
            self.info.width
        };
        (self.dx[c], next.min(self.info.width))
    }

    fn slot_y(&self, r: usize) -> (u32, u32) {
        let next = if r + 1 < self.rows as usize {
            self.dy[r + 1]
        } else {
            self.info.height
        };
        (self.dy[r], next.min(self.info.height))
    }

    /// One job per frame slot under `rect`, whose `src` is the slot's window
    /// of the stored raster and whose `dst` is the slot's part of the canvas.
    ///
    /// The window is clamped to the raster rather than to the frame. See
    /// [`Self::slot_x`].
    fn slot_jobs(&self, rect: LevelRect) -> Vec<Job<()>> {
        let (rw, rh) = (self.inner.info.width, self.inner.info.height);
        let LevelRect { x0, y0, x1, y1 } = rect;
        let mut jobs = Vec::new();
        for r in 0..self.rows as usize {
            let (sy0, sy1) = self.slot_y(r);
            let (iy0, iy1) = (y0.max(sy0), y1.min(sy1));
            if iy1 <= iy0 {
                continue;
            }
            for c in 0..self.cols as usize {
                let (sx0, sx1) = self.slot_x(c);
                let (ix0, ix1) = (x0.max(sx0), x1.min(sx1));
                if ix1 <= ix0 {
                    continue;
                }
                let (want_w, want_h) = (ix1 - ix0, iy1 - iy0);
                let src_x = (self.sx[c] + (ix0 - sx0)).min(rw.saturating_sub(want_w));
                let src_y = (self.sy[r] + (iy0 - sy0)).min(rh.saturating_sub(want_h));
                jobs.push(Job {
                    unit: (),
                    src: LevelRect::new(src_x, src_y, src_x + want_w, src_y + want_h),
                    dst: LevelRect::new(ix0 - x0, iy0 - y0, ix1 - x0, iy1 - y0),
                });
            }
        }
        jobs
    }

    /// Paint every frame intersecting the region into an HWC buffer.
    fn read_region(&self, y0: u32, y1: u32, x0: u32, x1: u32) -> Result<Array> {
        self.check(y0, y1, x0, x1)?;
        let st = self.info.sample_type;
        let nch = self.info.axes.c.size.max(1);
        let bpp = st.bytes() * nch as usize;
        let rect = LevelRect::new(x0, y0, x1, y1);
        let mut out = petunia_core::array::zeroed_for(region_bytes(rect, bpp)?, self.info.tiles_under(rect));
        self.paste_region(rect, &mut out)?;
        Array::from_raw(out, [1, 1, y1 - y0, x1 - x0, nch], ChannelStorage::Interleaved, st)
    }

    fn check(&self, y0: u32, y1: u32, x0: u32, x1: u32) -> Result<()> {
        self.info.check_region((y0, y1), (x0, x1))
    }

    /// Paint every frame intersecting `rect` into `out`, which holds exactly
    /// its interleaved pixels, whatever `out` held before. A pixel no slot
    /// covers reads as zero.
    fn paste_region(&self, rect: LevelRect, out: &mut [u8]) -> Result<()> {
        // Every slot's window is its own rectangle of the raster, so the
        // raster's reader fills the region directly, decoding each stored tile
        // into place, rather than into a box the slots are then copied from.
        if self.identity {
            let n = self.info.axes.c.size.max(1);
            return self.inner.read_region_into(rect, (0, n), ChannelStorage::Interleaved, out);
        }
        let bpp = self.info.sample_type.bytes() * self.info.axes.c.size.max(1) as usize;
        let (ow, oh) = (rect.width(), rect.height());
        let whole = out.len();
        let jobs = self.slot_jobs(rect);
        let filled: u64 = jobs.iter().map(|job| job.dst.width() as u64 * job.dst.height() as u64).sum();
        if filled < ow as u64 * oh as u64 {
            petunia_core::array::fill_for(out, &[0], jobs.len());
        }
        // Decode the source bounding box once when it is small enough to hold.
        //
        // Without this, a whole-level read at a coarse level calls
        // `decode_region` once per frame - 8700 times on the corpus slide - and
        // every one of those decodes the *same* stored JPEG tile, because at
        // that level the entire raster is one tile. Rendering a thumbnail took
        // minutes. The bound keeps the level-0 path unchanged, where the box
        // would be the whole slide.
        let bbox = jobs.iter().map(|job| job.src).reduce(|a, b| {
            LevelRect::new(a.x0.min(b.x0), a.y0.min(b.y0), a.x1.max(b.x1), a.y1.max(b.y1))
        });
        let cached = match bbox {
            Some(b) if holds(b, bpp) => {
                self.inner.decode_region(b.y0, b.y1, b.x0, b.x1).ok().map(|img| (img, b.x0, b.y0))
            }
            _ => None,
        };
        match &cached {
            // The box is decoded, so the slots only copy their windows out of
            // it. Each band of the output's rows copies its part of every
            // slot it crosses, so a level of a few thousand small slots is a
            // few bands and not a job a slot. A large output's rows are
            // shared out across the thread budget, and a small one is one
            // band on this thread.
            Some((img, bx0, by0)) => {
                let (unit, in_stride) = (img.as_slice(), img.width() as usize * bpp);
                let least = if whole >= PARALLEL_COPY_BYTES { 1 } else { oh };
                schedule::run_bands(Canvas::new(out, ow, oh, bpp)?, 0, 1, least, |rows, dst| {
                    let (r0, r1) = (rows.start, rows.end);
                    let part = dst.as_mut_slices();
                    // The jobs run slot row by slot row down the output, so
                    // those under the band are one run of the list.
                    let first = jobs.partition_point(|job| job.dst.y1 <= r0);
                    for job in jobs[first..].iter().take_while(|job| job.dst.y0 < r1) {
                        let n = job.dst.width() as usize * bpp;
                        let src_x = (job.src.x0 - bx0) as usize * bpp;
                        for y in job.dst.y0.max(r0)..job.dst.y1.min(r1) {
                            let from = (job.src.y0 - by0 + (y - job.dst.y0)) as usize * in_stride + src_x;
                            let to = job.dst.x0 as usize * bpp;
                            part[(y - r0) as usize][to..to + n].copy_from_slice(&unit[from..from + n]);
                        }
                    }
                    Ok(())
                })?;
            }
            // Each slot job decodes its own window of the raster.
            None => schedule::run(
                Canvas::new(out, ow, oh, bpp)?,
                &jobs,
                Paste::Disjoint,
                |job| self.inner.decode_region(job.src.y0, job.src.y1, job.src.x0, job.src.x1),
                |job, img, dst| {
                    let src = LevelRect::new(0, 0, job.src.width(), job.src.height());
                    copy_rect(img.as_slice(), img.width() as usize * bpp, src, bpp, dst);
                },
            )?,
        }
        Ok(())
    }
}

/// Native `LevelBackend`.
///
/// `decode` *is* this reader's decode, and it carries no axis checks. Core runs
/// those once against `LevelInfo::axes` above the trait.
impl petunia_core::LevelBackend for StitchLevel {
    fn info(&self) -> &petunia_core::LevelInfo {
        self.level_info()
    }

    fn decode(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
    ) -> petunia_core::Result<petunia_core::Array> {
        let c = sel.c;
        let (y, x) = ((rect.y0, rect.y1), (rect.x0, rect.x1));
        Ok(self.read_region(y.0, y.1, x.0, x.1)?.select_channels(c.0, c.1)?.to_layout(layout))
    }

    fn decode_into(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
        out: &mut [u8],
    ) -> petunia_core::Result<()> {
        let n = self.info.axes.c.size;
        if sel.c == (0, n) && (layout == ChannelStorage::Interleaved || n == 1) && !rect.is_empty() {
            self.check(rect.y0, rect.y1, rect.x0, rect.x1)?;
            return self.paste_region(rect, out);
        }
        petunia_core::backend::fill_from(out, self.decode(rect, sel, layout)?.as_slice())
    }

    fn prefetch(&self, tiles: &[(u32, u32)], _sel: petunia_core::Selection) {
        // Finding the frames under a tile is work, and for a local file there
        // is nothing to do with them.
        if self.inner.is_local() {
            return;
        }
        // A tile here is a frame's slot, whose pixels are in the stored tiles
        // under its window of the raster. Neighbours share some.
        let stored = (self.inner.info.tile_width, self.inner.info.tile_height);
        let mut seen = HashSet::new();
        let under: Vec<(u32, u32)> = tiles
            .iter()
            .flat_map(|&(col, row)| self.slot_jobs(petunia_core::tile_rect(&self.info, col, row)))
            .flat_map(|job| schedule::grid_jobs(job.src, stored).map(|job| job.unit))
            .filter(|&tile| seen.insert(tile))
            .collect();
        self.inner.prefetch_tiles(&under);
    }
}

impl StitchLevel {
    pub(crate) fn level_info(&self) -> &LevelInfo {
        &self.info
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// The corpus slide has 116 x 75 frames of 1024 x 1360, with mean non-zero
    /// overlaps of 112.7997 and 108.7957.
    ///
    /// The reference stitch is 105813 x 93951.
    #[test]
    fn base_size_matches_the_reference_stitch() {
        let g = Grid { cols: 116, rows: 75, advance_x: 1024.0 - 112.7997, advance_y: 1360.0 - 108.7957 };
        let (w, h) = g.base_size(1024, 1360);
        // Within a pixel: the advance is a mean of integers, so the last
        // frame's origin can round either way. Exactness here would be a
        // coincidence, not a correctness property.
        assert!((i64::from(w) - 105813).abs() <= 2, "width {w}");
        assert!((i64::from(h) - 93951).abs() <= 2, "height {h}");
    }

    /// Repeated round-half-up halving reproduces every reference level size.
    #[test]
    fn halving_reproduces_the_reference_levels() {
        let want = [
            (105813u32, 93951u32), (52907, 46976), (26454, 23488), (13227, 11744),
            (6614, 5872), (3307, 2936), (1654, 1468), (827, 734), (414, 367), (207, 184),
        ];
        let (mut w, mut h) = want[0];
        for &(ew, eh) in &want {
            assert_eq!((w, h), (ew, eh));
            w = half(w);
            h = half(h);
        }
    }

    /// The fractional advance has to produce alternating integer steps, which a
    /// constant integer overlap cannot, and that is what makes 115 boundaries
    /// remove a non-multiple of 115.
    #[test]
    fn origins_step_fractionally() {
        let out = 105813u32;
        let adv = f64::from(out - 1024) / 115.0;
        let xs: Vec<u32> = (0..116).map(|i| (f64::from(i) * adv).round() as u32).collect();
        let steps: std::collections::BTreeSet<u32> =
            (1..xs.len()).map(|i| xs[i] - xs[i - 1]).collect();
        assert_eq!(steps.into_iter().collect::<Vec<_>>(), vec![911, 912]);
        // Last frame lands exactly on the far edge.
        assert_eq!(xs[115] + 1024, out);
    }

    /// The lattice regression.
    ///
    /// Slots tile the level with no gap *at every level*, not just level 0.
    ///
    /// Clamping each slot to its own frame's width is right at level 0, where
    /// the advance is comfortably smaller than the frame, and wrong at the
    /// coarsest levels, where frame and slot are both a couple of pixels and
    /// rounding makes 11 of 74 row slots one pixel *taller* than their source.
    /// Those pixels would go unwritten and render as a white lattice across the
    /// whole slide, and a check confined to level 0 would not see it.
    #[test]
    fn slots_tile_every_level_without_gaps() {
        let (mut ow, mut oh) = (105813u32, 93951u32);
        let (cols, rows) = (116u32, 75u32);
        let stored = [
            (118784u32, 102000u32), (59392, 51000), (29696, 25504), (14848, 12752),
            (7424, 6376), (3712, 3192), (1856, 1600), (928, 800), (464, 400), (232, 200),
        ];
        for (level, &(sw, sh)) in stored.iter().enumerate() {
            if level > 0 {
                ow = half(ow);
                oh = half(oh);
            }
            for (n, total, out) in [(cols, sw, ow), (rows, sh, oh)] {
                let split: Vec<u32> = (0..=n)
                    .map(|i| ((u64::from(total) * u64::from(i)) / u64::from(n)) as u32)
                    .collect();
                let adv = f64::from(out - (split[1] - split[0])) / f64::from(n - 1);
                let d: Vec<u32> = (0..n).map(|i| (f64::from(i) * adv).round() as u32).collect();
                // Contiguous, starting at 0 and ending at the level edge.
                assert_eq!(d[0], 0, "level {level}");
                for i in 1..n as usize {
                    assert!(d[i] > d[i-1], "level {level}: slot {i} does not advance");
                }
                assert!(
                    *d.last().unwrap() < out,
                    "level {level}: last frame origin {} is past the edge {out}",
                    d.last().unwrap()
                );
            }
        }
    }

    /// The source read is clamped to the stored raster, so a slot wider than
    /// its frame still resolves to real pixels rather than a hole.
    ///
    /// This is the arithmetic `read_region` performs.
    #[test]
    fn an_oversized_slot_still_maps_into_the_raster() {
        let (raster_h, want_h) = (200u32, 3u32);
        // The last frame's own rows end at 198, but a 3-px slot starting there
        // must still read 3 rows - it slides back into the raster.
        let src_y = 198u32.min(raster_h.saturating_sub(want_h));
        assert_eq!(src_y, 197);
        assert!(src_y + want_h <= raster_h);
    }

    /// A source that is not local, and keeps the ranges it is told of.
    struct Far {
        bytes: Vec<u8>,
        told: std::sync::Mutex<Vec<std::ops::Range<u64>>>,
    }

    impl petunia_core::Source for Far {
        fn len(&self) -> u64 {
            self.bytes.len() as u64
        }

        fn range(&self, offset: u64, len: usize) -> Result<std::borrow::Cow<'_, [u8]>> {
            Ok(self.bytes[offset as usize..][..len].into())
        }

        fn is_local(&self) -> bool {
            false
        }

        fn prefetch(&self, ranges: &[std::ops::Range<u64>]) {
            self.told.lock().unwrap().extend_from_slice(ranges);
        }
    }

    /// `n` pages of 8 x 8 grey pixels in four tiles, those of page `p` from
    /// [`tile`]`(p, 0)` on.
    fn pages(n: u32) -> (Arc<Far>, Vec<InnerLevel>) {
        let mut bytes = b"II*\0\x08\0\0\0".to_vec();
        for p in 0..n {
            let at = 8 + 512 * p;
            let entries = [(256, 1, 8), (257, 1, 8), (258, 1, 8), (262, 1, 1), (322, 1, 4), (323, 1, 4), (324, 4, at + 128), (325, 4, at + 144)];
            bytes.extend(8u16.to_le_bytes());
            for (tag, count, value) in entries {
                bytes.extend([u16::to_le_bytes(tag), 4u16.to_le_bytes()].concat());
                bytes.extend([u32::to_le_bytes(count), value.to_le_bytes()].concat());
            }
            bytes.extend(if p + 1 < n { at + 512 } else { 0 }.to_le_bytes());
            bytes.resize(at as usize + 128, 0);
            bytes.extend((0..4).flat_map(|i| (tile(p, i).start as u32).to_le_bytes()));
            bytes.extend([16u32; 4].iter().flat_map(|v| v.to_le_bytes()));
            bytes.resize(at as usize + 512, 0);
        }
        let far = Arc::new(Far { bytes, told: Default::default() });
        let source: Arc<dyn petunia_core::Source> = Arc::clone(&far) as _;
        let (reader, ifds) = petunia_tiff::TiffReader::from_source(Arc::clone(&source)).unwrap();
        let levels = ifds.iter().map(|ifd| InnerLevel::from_ifd(Arc::clone(&source), &reader, ifd).unwrap()).collect();
        (far, levels)
    }

    /// Where tile `i` of page `p` is.
    fn tile(p: u32, i: u32) -> std::ops::Range<u64> {
        let at = u64::from(8 + 512 * p + 192 + 16 * i);
        at..at + 16
    }

    /// A walk over a slide that is far away says which stored tiles hold the
    /// frames it will read, each once.
    #[test]
    fn a_walk_says_which_stored_tiles_come_next() {
        use petunia_core::LevelBackend;
        // Four frames of 4 x 4, one stored tile each, that overlap by a pixel.
        let (far, mut stored) = pages(1);
        let grid = Grid { cols: 2, rows: 2, advance_x: 3.0, advance_y: 3.0 };
        let level = StitchLevel::new(stored.remove(0), grid, 7, 7);
        assert_eq!((level.info.tile_width, level.info.tile_height), (3, 3));
        for (tiles, on) in [(vec![(0, 0)], vec![0]), (vec![(1, 0), (2, 0), (0, 1)], vec![1, 2]), (vec![(2, 2)], vec![3])] {
            level.prefetch(&tiles, petunia_core::Selection::all(1));
            let want: Vec<_> = on.iter().map(|&i| tile(0, i)).collect();
            assert_eq!(std::mem::take(&mut *far.told.lock().unwrap()), want, "{tiles:?}");
        }
    }

    /// A grid of no frames is the raster as one frame, and a level of no
    /// size still has tiles of a size.
    #[test]
    fn a_grid_of_no_frames_is_one_frame() {
        for (cols, rows) in [(0, 0), (0, 2), (2, 0)] {
            let (_, mut levels) = pages(1);
            let grid = Grid { cols, rows, advance_x: 4.0, advance_y: 4.0 };
            let level = StitchLevel::new(levels.remove(0), grid, 8, 8);
            let got = level.read_region(0, 8, 0, 8).unwrap();
            assert_eq!((got.width(), got.height(), got.as_slice().len()), (8, 8, 64), "{cols} x {rows}");
        }
        let (_, mut levels) = pages(1);
        let level = StitchLevel::new(levels.remove(0), Grid { cols: 2, rows: 2, advance_x: 4.0, advance_y: 4.0 }, 0, 0);
        assert!(level.info.tile_width > 0 && level.info.tile_height > 0);
    }

    /// Sizes that no count holds do not wrap around. A grid whose frames
    /// reach past the largest size ends there, and a box of more bytes than
    /// can be counted is not one to decode whole.
    #[test]
    fn sizes_past_what_can_be_counted_do_not_wrap() {
        let grid = Grid { cols: 3, rows: 3, advance_x: 2e9, advance_y: f64::MAX };
        assert_eq!(grid.base_size(u32::MAX, 1024), (u32::MAX, u32::MAX));
        assert!(holds(LevelRect::new(0, 0, 4096, 4096), 3));
        assert!(!holds(LevelRect::new(0, 0, 8192, 4096), 3));
        assert!(!holds(LevelRect::new(0, 0, u32::MAX, u32::MAX), 3));
        assert!(!holds(LevelRect::new(0, 0, 1 << 31, 1 << 31), 4));
        assert!(region_bytes(LevelRect::new(0, 0, 1 << 31, 1 << 31), 4).is_err());
        assert_eq!(region_bytes(LevelRect::new(2, 1, 9, 5), 3).unwrap(), 84);
    }
}
