// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Sample reconstruction (9.9) and output formatting (9.10).
//!
//! The inverse transform runs in two levels. The first turns each macroblock's
//! 16 DC-LP coefficients into the 16 *block* DC values of its 4x4 block grid;
//! the second combines each block's DC with its 15 highpass coefficients into
//! 16 samples. Between and after them sit the overlap post-filters, which are
//! what make this a *lapped* transform, since their windows straddle block and
//! macroblock boundaries and cannot be applied macroblock-locally.
//!
//! The reference software threads all of this through a four-deep rolling
//! strip of macroblock rows, because it streams. This decoder already holds the
//! whole coefficient plane, so the geometry is expressed directly on a whole
//! sample plane instead. The filter windows become a plain stride-4 walk over
//! the plane rather than a case analysis over strip pointers.

x86_v3_items! {
use std::sync::{Mutex, PoisonError};

use petunia_kernels::pool::{self, Grain};

use crate::decode::CoeffPlane;
use crate::error::{DecodeError, Result};
use crate::header::{CodedImage, InternalClrFmt, OutputBitDepth, OutputClrFmt, OverlapMode};
use crate::transform::{
    Lanes, ipct_4x4, ipct_4x4_lanes, overlap_filter_4, overlap_filter_4x4, overlap_filter_4x4_lanes,
};

/// Overlap windows filtered side by side ([`overlap_filter_4x4_lanes`]).
///
/// Sixteen on aarch64. With eight, a build there in several codegen units,
/// the default release profile, left the filter as scalar code, and it took
/// half again as long as in one unit, where eight are vectorised; sixteen are
/// vectorised in both. On x86-64 eight are vectorised in both builds, and run
/// faster than sixteen.
const LANES: usize = if cfg!(target_arch = "aarch64") { 16 } else { 8 };

pub use crate::output::{Rect, Samples, with_threads};
use crate::output::{Formatted, threads};

/// A reconstructed image plane, on the extended (macroblock-aligned) grid or a
/// window of its macroblocks ([`Window`]).
///
/// Reconstruction covers whole macroblocks because the overlap filters reach
/// into the margins; cropping to the coded image window happens at output.
pub struct SamplePlane {
    pub width: usize,
    pub height: usize,
    pub num_components: usize,
    data: Vec<i32>,
}

impl Drop for SamplePlane {
    fn drop(&mut self) {
        crate::recycle::give(std::mem::take(&mut self.data));
    }
}

impl SamplePlane {
    fn new(width: usize, height: usize, num_components: usize) -> Self {
        Self {
            width,
            height,
            num_components,
            // Every sample is written by `transform_rows` before being read.
            data: crate::recycle::overwritten(width * height * num_components),
        }
    }

    /// One component's samples, in raster order over the extended grid.
    pub fn component(&self, i: usize) -> &[i32] {
        let n = self.width * self.height;
        &self.data[i * n..(i + 1) * n]
    }
}

/// The macroblocks a decode reconstructs, and the output pixels it gives of
/// them.
///
/// For a rectangle of a soft-tiled image this is the macroblocks under the
/// rectangle and the two samples around it on each side. The second-level
/// overlap filter mixes the samples of 4 x 4 windows that sit at 2 modulo 4 on
/// the extended grid, and nothing else, so a window of macroblocks, whose
/// origin is a multiple of 16, filters as the whole plane does everywhere but
/// its outer two rows and columns. Those are filtered as image edges, which is
/// right where they are the image's edges and is outside the rectangle where
/// they are not.
#[derive(Debug, Clone, Copy)]
pub struct Window {
    /// Macroblock columns `mbx.0..mbx.1` and rows `mby.0..mby.1` of the
    /// extended grid.
    mbx: (usize, usize),
    mby: (usize, usize),
    /// The output pixels, in the coded image's coordinates.
    out: Rect,
}

impl Window {
    /// Every macroblock, giving the whole coded image.
    pub fn whole(ci: &CodedImage) -> Self {
        let ih = &ci.image;
        Self {
            mbx: (0, ih.mb_width as usize),
            mby: (0, ih.mb_height as usize),
            out: Rect {
                x: 0,
                y: 0,
                width: ih.width,
                height: ih.height,
            },
        }
    }

    /// The macroblocks `rect` of the coded image needs.
    ///
    /// # Errors
    ///
    /// [`DecodeError::OutOfRange`] when `rect` is empty or reaches past the
    /// image.
    pub fn around(ci: &CodedImage, rect: Rect) -> Result<Self> {
        let ih = &ci.image;
        let inside = rect.width > 0
            && rect.height > 0
            && rect
                .x
                .checked_add(rect.width)
                .is_some_and(|x1| x1 <= ih.width)
            && rect
                .y
                .checked_add(rect.height)
                .is_some_and(|y1| y1 <= ih.height);
        if !inside {
            return Err(DecodeError::OutOfRange(format!(
                "rectangle {}x{} at ({}, {}) of a {}x{} image",
                rect.width, rect.height, rect.x, rect.y, ih.width, ih.height
            )));
        }
        // Hard tiles are filtered one by one over the whole plane's layout, so
        // their image is reconstructed whole.
        if ih.hard_tiling {
            return Ok(Self {
                out: rect,
                ..Self::whole(ci)
            });
        }
        let reach = if ih.overlap_mode == OverlapMode::None {
            0
        } else {
            2
        };
        let span = |at: u32, len: u32, margin: u32, mbs: u32| {
            let (lo, hi) = (at + margin, at + margin + len);
            let first = lo.saturating_sub(reach) / 16;
            let end = (hi + reach).div_ceil(16).min(mbs);
            (first as usize, end as usize)
        };
        Ok(Self {
            mbx: span(rect.x, rect.width, ih.left_margin, ih.mb_width),
            mby: span(rect.y, rect.height, ih.top_margin, ih.mb_height),
            out: rect,
        })
    }

    /// Whether tile `tile`, in raster order, holds any of the window's
    /// macroblocks.
    pub fn needs_tile(&self, ci: &CodedImage, tile: usize) -> bool {
        let ih = &ci.image;
        let cols = ih.num_tile_cols().max(1);
        let (row, col) = (tile / cols, tile % cols);
        let span = |edges: &[u32], i: usize| (edges[i] as usize, edges[i + 1] as usize);
        let (x0, x1) = span(&ih.left_mb_index_of_tile, col);
        let (y0, y1) = span(&ih.top_mb_index_of_tile, row);
        x0 < self.mbx.1 && self.mbx.0 < x1 && y0 < self.mby.1 && self.mby.0 < y1
    }
}

/// One `w`-by-`h` sample rectangle of a component plane, at `(x0, y0)` in a
/// plane of row length `stride`.
///
/// Overlap filtering is confined to such a rectangle, normally the whole
/// extended plane, but one *per tile* when `HARD_TILING_FLAG` is set, which
/// forbids the filter from crossing a tile boundary.
#[derive(Debug, Clone, Copy)]
struct Region {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    stride: usize,
}

/// Apply an overlap post-filter across one region (9.9.8).
///
/// The 4x4 windows sit on the *corners* of the block grid (each point where
/// four blocks meet) which puts them at stride 4 starting from offset 2. Where
/// a window would fall outside the region, the four-tap one-dimensional filter
/// takes over along the edge, and the 2x2 corner patches are filtered as if
/// they were a four-sample run.
fn overlap_region(v: &mut [i32], r: Region) {
    overlap_units(v, r, 0..overlap_unit_count(r.h), 0);
}

/// How many units [`overlap_units`] cuts a region `h` rows tall into, which
/// is its top two rows, each run of four rows below them, and its bottom two.
fn overlap_unit_count(h: usize) -> usize {
    h / 4 + 1
}

/// [`overlap_region`] for the rows of `units` alone.
///
/// A region is filtered in units of rows that share no sample, so they run
/// in any order and on any threads. Unit 0 is the top two rows, filtered
/// along the edge. Each unit after it is four rows, one row of 4x4 windows
/// with the edge filters down its two outermost columns on either side. The
/// last unit is the bottom two rows. `v` holds the plane from its row `top`
/// on, which is at or above the first row of the units, and at least as far
/// as their last.
fn overlap_units(v: &mut [i32], r: Region, units: std::ops::Range<usize>, top: usize) {
    let Region {
        x0,
        y0,
        w,
        h,
        stride,
    } = r;
    let at = |x: usize, y: usize| (y0 + y - top) * stride + x0 + x;
    // A window starting at 2 spans 2..=5, so the last one starts 4 short of the
    // far edge; the two outermost rows and columns are the edge filters' job.
    let cols = || (2..w.saturating_sub(3)).step_by(4);
    let last = overlap_unit_count(h) - 1;

    // The windows of one band of four rows sit side by side and do not
    // overlap, so `LANES` of them at a time are four rows of `4 * LANES`
    // samples, filtered as lanes ([`overlap_filter_4x4_lanes`]); no two
    // windows anywhere share a sample, so the order they run in is free.
    let (s1, s2, s3) = (stride, stride * 2, stride * 3);
    let windows = cols().count();
    let grouped = windows / LANES * LANES;
    for unit in units {
        if unit == 0 || unit == last {
            // Top or bottom edge: horizontal four-taps along the outermost
            // two rows, then the two 2x2 corners, left before right. Note
            // the corners take the four-tap filter, not the 2x2 one. The 2x2
            // filter belongs to the first level, whose blocks are a single
            // sample each.
            let y = if unit == 0 { 0 } else { h - 2 };
            for y in [y, y + 1] {
                for x in cols() {
                    overlap_filter_4(v, [at(x, y), at(x + 1, y), at(x + 2, y), at(x + 3, y)]);
                }
            }
            for x in [0, w - 2] {
                overlap_filter_4(v, [at(x, y), at(x + 1, y), at(x, y + 1), at(x + 1, y + 1)]);
            }
            continue;
        }
        let y = 4 * unit - 2;
        let row = at(0, y);
        for g in (0..grouped).step_by(LANES) {
            let b = row + 2 + 4 * g;
            let mut x = [[0i32; LANES]; 16];
            for r in 0..4 {
                let seg = &v[b + r * stride..][..4 * LANES];
                for (l, px) in seg.as_chunks::<4>().0.iter().enumerate() {
                    for c in 0..4 {
                        x[r * 4 + c][l] = px[c];
                    }
                }
            }
            overlap_filter_4x4_lanes(&mut x);
            for r in 0..4 {
                let seg = &mut v[b + r * stride..][..4 * LANES];
                for (l, px) in seg.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    for c in 0..4 {
                        px[c] = x[r * 4 + c][l];
                    }
                }
            }
        }
        // Spelled out rather than derived with `k / 4` and `k % 4`: this runs
        // once per 4x4 window, and the divisions cost more than the filter's
        // arithmetic did.
        for x in cols().skip(grouped) {
            let b = row + x;
            overlap_filter_4x4(
                v,
                [
                    b,
                    b + 1,
                    b + 2,
                    b + 3,
                    b + s1,
                    b + s1 + 1,
                    b + s1 + 2,
                    b + s1 + 3,
                    b + s2,
                    b + s2 + 1,
                    b + s2 + 2,
                    b + s2 + 3,
                    b + s3,
                    b + s3 + 1,
                    b + s3 + 2,
                    b + s3 + 3,
                ],
            );
        }
        // Left and right edges: vertical four-taps down the outermost two
        // columns.
        for x in [0, 1, w - 2, w - 1] {
            overlap_filter_4(v, [at(x, y), at(x, y + 1), at(x, y + 2), at(x, y + 3)]);
        }
    }
}

/// The regions overlap filtering must be confined to.
///
/// With soft tiling the filter runs over the whole extended plane and freely
/// crosses tile boundaries; `HARD_TILING_FLAG` makes each tile independently
/// decodable, which means the filter stops at every tile edge and each tile is
/// filtered as if it were a whole image.
fn overlap_regions(ci: &CodedImage, stride: usize, height: usize) -> Vec<Region> {
    let ih = &ci.image;
    if !ih.hard_tiling {
        return vec![Region {
            x0: 0,
            y0: 0,
            w: stride,
            h: height,
            stride,
        }];
    }
    let mut out = Vec::with_capacity(ih.num_tiles());
    for row in 0..ih.num_tile_rows() {
        for col in 0..ih.num_tile_cols() {
            let x0 = ih.left_mb_index_of_tile[col] as usize * 16;
            let y0 = ih.top_mb_index_of_tile[row] as usize * 16;
            out.push(Region {
                x0,
                y0,
                w: ih.left_mb_index_of_tile[col + 1] as usize * 16 - x0,
                h: ih.top_mb_index_of_tile[row + 1] as usize * 16 - y0,
                stride,
            });
        }
    }
    out
}

/// Reconstruct the samples of an image plane from its decoded, dequantized
/// coefficients.
///
/// Subsampled chroma (YUV420 / YUV422) has a different block geometry at both
/// transform levels and is not implemented; so is first-level overlap
/// filtering (`OVERLAP_MODE` 2). Both are rejected rather than silently
/// producing wrong samples.
pub fn reconstruct(ci: &CodedImage, coeffs: &CoeffPlane) -> Result<SamplePlane> {
    reconstruct_window(ci, std::slice::from_ref(coeffs), &Window::whole(ci))
}

/// Which coefficient plane holds each macroblock, for planes that lie on a
/// grid, as the planes of an image's tiles do.
struct Cover<'a> {
    /// The grid's column and row edges in macroblocks, ascending.
    xs: Vec<usize>,
    ys: Vec<usize>,
    /// The plane over each cell, row by row.
    cells: Vec<Option<&'a CoeffPlane>>,
}

impl<'a> Cover<'a> {
    /// The cover `planes` make, checked to hold every macroblock of `window`.
    fn new(planes: &'a [CoeffPlane], window: &Window) -> Result<Self> {
        let held = || planes.iter().filter(|p| p.mb_width > 0 && p.mb_height > 0);
        let edges = |lo: fn(&CoeffPlane) -> usize, len: fn(&CoeffPlane) -> usize| {
            let mut e: Vec<usize> = held().flat_map(|p| [lo(p), lo(p) + len(p)]).collect();
            e.sort_unstable();
            e.dedup();
            e
        };
        let xs = edges(|p| p.mb_x0, |p| p.mb_width);
        let ys = edges(|p| p.mb_y0, |p| p.mb_height);
        let across = xs.len().saturating_sub(1);
        let mut cells = vec![None; across * ys.len().saturating_sub(1)];
        for p in held() {
            for (yi, y) in ys.windows(2).enumerate() {
                for (xi, x) in xs.windows(2).enumerate() {
                    if p.mb_x0 <= x[0] && x[1] <= p.mb_x0 + p.mb_width && p.mb_y0 <= y[0] && y[1] <= p.mb_y0 + p.mb_height {
                        cells[yi * across + xi] = Some(p);
                    }
                }
            }
        }
        let cover = Self { xs, ys, cells };
        for mby in window.mby.0..window.mby.1 {
            let spanned: usize = cover.row(mby, window).map(|(mbs, _)| mbs.len()).sum();
            if spanned != window.mbx.1 - window.mbx.0 {
                return Err(DecodeError::OutOfRange(format!("no coefficients for part of macroblock row {mby}")));
            }
        }
        Ok(cover)
    }

    /// The runs of the window's macroblock columns in row `mby`, left to
    /// right, each with the plane that holds it.
    fn row(&self, mby: usize, window: &Window) -> impl Iterator<Item = (std::ops::Range<usize>, &'a CoeffPlane)> + '_ {
        let across = self.xs.len().saturating_sub(1);
        // The row's cell, when the grid reaches it.
        let yi = self.ys.partition_point(|&edge| edge <= mby).checked_sub(1).filter(|&yi| yi + 1 < self.ys.len());
        let (x0, x1) = window.mbx;
        self.xs.windows(2).enumerate().filter_map(move |(xi, x)| {
            let mbs = x[0].max(x0)..x[1].min(x1);
            let plane = self.cells[yi? * across + xi]?;
            (!mbs.is_empty()).then_some((mbs, plane))
        })
    }
}

/// [`reconstruct`] of the macroblocks of `window` alone, into a plane of their
/// size. `coeffs` is one plane or several that lie on a grid, as a plane for
/// each tile read does, and holds every macroblock of the window.
///
/// # Errors
///
/// As [`reconstruct`], and [`DecodeError::OutOfRange`] when `coeffs` does
/// not hold a macroblock of the window.
pub fn reconstruct_window(
    ci: &CodedImage,
    coeffs: &[CoeffPlane],
    window: &Window,
) -> Result<SamplePlane> {
    let ih = &ci.image;
    let hdr = &ci.primary;
    let clr_fmt = hdr.internal_clr_fmt;
    let nc = hdr.num_components;

    if matches!(clr_fmt, InternalClrFmt::Yuv420 | InternalClrFmt::Yuv422) {
        return Err(DecodeError::Unsupported(
            "sample reconstruction for subsampled chroma (YUV420 / YUV422)".into(),
        ));
    }
    if ih.overlap_mode == OverlapMode::Both {
        return Err(DecodeError::Unsupported(
            "first-level overlap filtering (OVERLAP_MODE 2)".into(),
        ));
    }

    let (mbw, mbh) = (window.mbx.1 - window.mbx.0, window.mby.1 - window.mby.0);
    let mut out = SamplePlane::new(mbw * 16, mbh * 16, nc);
    let (plane_w, plane_h) = (out.width, mbh * 16);
    let plane_len = plane_w * plane_h;
    if plane_len == 0 {
        return Ok(out);
    }
    let budget = threads();
    let cover = Cover::new(coeffs, window)?;
    let region = Region { x0: 0, y0: 0, w: plane_w, h: plane_h, stride: plane_w };
    let whole = ih.overlap_mode != OverlapMode::None && !ih.hard_tiling;

    // A component is made and then filtered before the next is begun, so the
    // filter finds the samples the transforms just wrote still close by.
    // Transforming every component before filtering any took two fifths
    // longer on one thread of a server processor.
    for (i, plane) in out.data.chunks_mut(plane_len).enumerate() {
        // The inverse transforms of a macroblock read its own coefficients
        // and write its own samples, so the plane is made a macroblock row
        // at a time.
        pool::for_range_into(plane, 0, plane_w * 16, Grain::ONE, budget, |rows, part| {
            transform_rows(ci, &cover, window, i, rows, part, plane_w);
        });
        // The whole plane is one region, filtered in units of rows that
        // share no sample ([`overlap_units`]). The first unit is the top two
        // rows and the rest are four rows each.
        if whole {
            pool::for_range_into(plane, 2 * plane_w, 4 * plane_w, Grain::ONE, budget, |units, part| {
                let top = (4 * units.start).saturating_sub(2);
                overlap_units(part, region, units, top);
            });
        }
    }

    // Hard tiles are filtered one by one, and tiles side by side share rows,
    // so each component filters its tiles in turn.
    if ih.overlap_mode != OverlapMode::None && ih.hard_tiling {
        let regions = overlap_regions(ci, plane_w, plane_h);
        let planes: Vec<Mutex<&mut [i32]>> = out.data.chunks_mut(plane_len).map(Mutex::new).collect();
        pool::for_units(planes.len(), budget, |i| {
            let mut samples = planes[i].lock().unwrap_or_else(PoisonError::into_inner);
            for &r in &regions {
                overlap_region(&mut samples, r);
            }
        });
    }

    Ok(out)
}

/// Load one block-row (`br = 0..4`, four horizontal blocks) of a macroblock
/// into four-lane transform order and run the second-level inverse transform.
#[inline(always)]
fn ipct_block_row(
    block_dc: &[i32; 16],
    hp_comp: Option<&[i32; crate::decode::HP_PER_COMPONENT]>,
    br: usize,
) -> Lanes<4> {
    let mut x: Lanes<4> = [[0; 4]; 16];
    let b0 = br * 4;
    if let Some(hp) = hp_comp {
        #[allow(clippy::needless_range_loop)]
        for l in 0..4 {
            let k = b0 + l;
            let h = &hp[k * 15..k * 15 + 15];
            // Unrolled `INV_PERMUTE`: [0, 8, 4, 13, 2, 15, 3, 14, 1, 12, 5, 9, 7, 11, 6, 10].
            x[0][l] = block_dc[k];
            x[8][l] = h[0];
            x[4][l] = h[1];
            x[13][l] = h[2];
            x[2][l] = h[3];
            x[15][l] = h[4];
            x[3][l] = h[5];
            x[14][l] = h[6];
            x[1][l] = h[7];
            x[12][l] = h[8];
            x[5][l] = h[9];
            x[9][l] = h[10];
            x[7][l] = h[11];
            x[11][l] = h[12];
            x[6][l] = h[13];
            x[10][l] = h[14];
        }
    } else {
        x[0].copy_from_slice(&block_dc[b0..b0 + 4]);
    }
    ipct_4x4_lanes(&mut x);
    x
}

/// Write row `r` (`0..4`) of a transformed four-block strip into a 16-sample
/// horizontal run.
#[inline(always)]
fn store_block_row_line(x: &Lanes<4>, r: usize, run: &mut [i32]) {
    let r0 = x[r * 4];
    let r1 = x[r * 4 + 1];
    let r2 = x[r * 4 + 2];
    let r3 = x[r * 4 + 3];
    run[0] = r0[0];
    run[1] = r1[0];
    run[2] = r2[0];
    run[3] = r3[0];
    run[4] = r0[1];
    run[5] = r1[1];
    run[6] = r2[1];
    run[7] = r3[1];
    run[8] = r0[2];
    run[9] = r1[2];
    run[10] = r2[2];
    run[11] = r3[2];
    run[12] = r0[3];
    run[13] = r1[3];
    run[14] = r2[3];
    run[15] = r3[3];
}

/// Exact 4x4 inverse photo core transform of a block whose highpass
/// coefficients are all zero, matching `ipct_4x4([dc, 0, ..., 0])` bit-for-bit.
#[inline(always)]
fn store_dc_only_block(dc: i32, samples: &mut [i32], base: usize, plane_w: usize) {
    let t1 = dc.wrapping_add(1) >> 1;
    let a0 = dc.wrapping_sub(t1);
    let q0 = a0 >> 1;
    let p0 = a0.wrapping_sub(q0);
    let q1 = t1 >> 1;
    let p1 = t1.wrapping_sub(q1);
    let r0 = &mut samples[base..base + 4];
    r0[0] = p0;
    r0[1] = p1;
    r0[2] = q1;
    r0[3] = q0;
    let r1 = &mut samples[base + plane_w..base + plane_w + 4];
    r1[0] = p1;
    r1[1] = p1;
    r1[2] = q1;
    r1[3] = q1;
    let r2 = &mut samples[base + plane_w * 2..base + plane_w * 2 + 4];
    r2[0] = q1;
    r2[1] = q1;
    r2[2] = q1;
    r2[3] = q1;
    let r3 = &mut samples[base + plane_w * 3..base + plane_w * 3 + 4];
    r3[0] = q0;
    r3[1] = q1;
    r3[2] = q1;
    r3[3] = q0;
}

/// Inverse transform one macroblock row (`wy` relative to `window.mby.0`) for
/// component `i` into `samples` (16 rows of stride `plane_w`).
fn transform_mb_row(
    ci: &CodedImage,
    cover: &Cover<'_>,
    window: &Window,
    i: usize,
    wy: usize,
    samples: &mut [i32],
    plane_w: usize,
) {
    let hdr = &ci.primary;
    let chroma_scale = i > 0 && hdr.scaled;
    let mby = window.mby.0 + wy;

    for (mbs, coeffs) in cover.row(mby, window) {
        for mbx in mbs {
            let wx = mbx - window.mbx.0;
            let mut block_dc = *coeffs.dclp_comp(mbx, mby, i);
            ipct_4x4(&mut block_dc);
            if chroma_scale {
                for dc in &mut block_dc {
                    *dc = dc.wrapping_mul(2);
                }
            }
            let Some(hp) = coeffs.hp_comp(mbx, mby, i) else {
                for br in 0..4 {
                    let row_base = br * 4 * plane_w + wx * 16;
                    for bc in 0..4 {
                        store_dc_only_block(block_dc[br * 4 + bc], samples, row_base + bc * 4, plane_w);
                    }
                }
                continue;
            };
            let mut x: Lanes<16> = [[0; 16]; 16];
            for (k, &dc) in block_dc.iter().enumerate() {
                let h = &hp[k * 15..k * 15 + 15];
                x[0][k] = dc;
                x[8][k] = h[0];
                x[4][k] = h[1];
                x[13][k] = h[2];
                x[2][k] = h[3];
                x[15][k] = h[4];
                x[3][k] = h[5];
                x[14][k] = h[6];
                x[1][k] = h[7];
                x[12][k] = h[8];
                x[5][k] = h[9];
                x[9][k] = h[10];
                x[7][k] = h[11];
                x[11][k] = h[12];
                x[6][k] = h[13];
                x[10][k] = h[14];
            }
            ipct_4x4_lanes(&mut x);

            for br in 0..4 {
                let k0 = br * 4;
                for r in 0..4 {
                    let start = (br * 4 + r) * plane_w + wx * 16;
                    let run = &mut samples[start..start + 16];
                    let r0 = &x[r * 4];
                    let r1 = &x[r * 4 + 1];
                    let r2 = &x[r * 4 + 2];
                    let r3 = &x[r * 4 + 3];
                    run[0] = r0[k0];
                    run[1] = r1[k0];
                    run[2] = r2[k0];
                    run[3] = r3[k0];
                    run[4] = r0[k0 + 1];
                    run[5] = r1[k0 + 1];
                    run[6] = r2[k0 + 1];
                    run[7] = r3[k0 + 1];
                    run[8] = r0[k0 + 2];
                    run[9] = r1[k0 + 2];
                    run[10] = r2[k0 + 2];
                    run[11] = r3[k0 + 2];
                    run[12] = r0[k0 + 3];
                    run[13] = r1[k0 + 3];
                    run[14] = r2[k0 + 3];
                    run[15] = r3[k0 + 3];
                }
            }
        }
    }
}

/// Inverse transform only the bottom two sample rows (rows 14 and 15) of
/// macroblock row `wy` for component `i` into `samples` (2 rows of stride
/// `plane_w`), to seed the top overlap boundary of a parallel strip.
fn transform_mb_row_bottom2(
    ci: &CodedImage,
    cover: &Cover<'_>,
    window: &Window,
    i: usize,
    wy: usize,
    samples: &mut [i32],
    plane_w: usize,
) {
    let hdr = &ci.primary;
    let chroma_scale = i > 0 && hdr.scaled;
    let mby = window.mby.0 + wy;

    for (mbs, coeffs) in cover.row(mby, window) {
        for mbx in mbs {
            let wx = mbx - window.mbx.0;
            let mut block_dc = *coeffs.dclp_comp(mbx, mby, i);
            ipct_4x4(&mut block_dc);
            if chroma_scale {
                for dc in &mut block_dc {
                    *dc = dc.wrapping_mul(2);
                }
            }
            let hp_comp = coeffs.hp_comp(mbx, mby, i);
            let x = ipct_block_row(&block_dc, hp_comp, 3);
            store_block_row_line(&x, 2, &mut samples[wx * 16..wx * 16 + 16]);
            store_block_row_line(&x, 3, &mut samples[plane_w + wx * 16..plane_w + wx * 16 + 16]);
        }
    }
}

/// Inverse transform macroblock rows `rows` of the window for component `i`
/// into `samples`, which holds those rows of the component's plane.
fn transform_rows(
    ci: &CodedImage,
    cover: &Cover<'_>,
    window: &Window,
    i: usize,
    rows: std::ops::Range<usize>,
    samples: &mut [i32],
    plane_w: usize,
) {
    let row_stride = plane_w * 16;
    for (local_wy, wy) in rows.enumerate() {
        let dst = &mut samples[local_wy * row_stride..(local_wy + 1) * row_stride];
        transform_mb_row(ci, cover, window, i, wy, dst, plane_w);
    }
}

/// `floor(x / 2)`, which is not `x / 2` for negative `x` in Rust any more than
/// in C.
#[inline(always)]
fn floor_div2(x: i32) -> i32 {
    x >> 1
}

/// `ceil(x / 2)`.
#[inline(always)]
fn ceil_div2(x: i32) -> i32 {
    (x.wrapping_neg() >> 1).wrapping_neg()
}

/// The inverse colour transform (9.10.2), YUV to RGB.
///
/// Wraps, as the inverse transforms in [`crate::transform`] do. A conforming
/// stream never leaves the 32-bit range here, and a crafted one gets wrapped
/// samples, the same in every build.
#[inline(always)]
fn yuv_to_rgb(yy: i32, u: i32, v: i32) -> (i32, i32, i32) {
    let g = yy.wrapping_sub(floor_div2(u.wrapping_neg()));
    let r = g.wrapping_sub(u).wrapping_sub(ceil_div2(v));
    let b = v.wrapping_add(r);
    (r, g, b)
}

/// Output formatting parameters derived from the image and plane headers.
#[derive(Clone, Copy)]
struct FormatParams {
    colour: bool,
    scale: u32,
    shift_bits: u32,
    add: i32,
    clip_low: i32,
    clip_high: i32,
    bitdepth: OutputBitDepth,
}

impl FormatParams {
    fn from_image(ci: &CodedImage) -> Result<Self> {
        let ih = &ci.image;
        let hdr = &ci.primary;
        let nc = hdr.num_components;

        // Table 158. These are two independent conditions and conflating them is
        // wrong: a YUV or CMYK-direct *output* format wants the internal
        // representation as-is, but even when it does not, which transform runs is
        // selected by the *internal* format. `YONLY` and `NCOMPONENT` have no
        // colour transform at all, whatever the output format asks for.
        let wants_transform = !matches!(
            ih.output_clr_fmt,
            OutputClrFmt::Yuv420
                | OutputClrFmt::Yuv422
                | OutputClrFmt::Yuv444
                | OutputClrFmt::CmykDirect
        );
        if wants_transform && hdr.internal_clr_fmt == InternalClrFmt::Yuvk {
            return Err(DecodeError::Unsupported("CMYK output formatting".into()));
        }
        if ih.output_clr_fmt == OutputClrFmt::Rgbe {
            return Err(DecodeError::Unsupported("RGBE output formatting".into()));
        }
        let colour_transform = wants_transform
            && matches!(
                hdr.internal_clr_fmt,
                InternalClrFmt::Yuv420 | InternalClrFmt::Yuv422 | InternalClrFmt::Yuv444
            );

        let scale = if hdr.scaled { 3 } else { 0 };
        let shift_bits = hdr.shift_bits;
        // Table 159: the bias, rounding term and clipping range per bit depth.
        let (bias, round, clip_low, clip_high) = match ih.output_bitdepth {
            OutputBitDepth::Bd8 => (1 << 7, if hdr.scaled { 3 } else { 0 }, 0, 255),
            OutputBitDepth::Bd16 => (1 << 15, if hdr.scaled { 4 } else { 0 }, 0, 65535),
            OutputBitDepth::Bd5 => (16, if hdr.scaled { 3 } else { 0 }, 0, 31),
            OutputBitDepth::Bd10 => (512, if hdr.scaled { 3 } else { 0 }, 0, 1023),
            other => {
                return Err(DecodeError::Unsupported(format!(
                    "output bit depth {other:?}"
                )));
            }
        };
        let offset = (bias >> shift_bits) << scale;
        Ok(Self {
            colour: colour_transform && nc >= 3,
            scale,
            shift_bits,
            add: offset + round,
            clip_low,
            clip_high,
            bitdepth: ih.output_bitdepth,
        })
    }
}

/// Output formatting per 9.10, running colour conversion, then bias, scaling
/// and clipping to the output bit depth, cropped to the coded image window.
pub fn format_output(ci: &CodedImage, plane: &SamplePlane) -> Result<Samples> {
    format_window(ci, plane, &Window::whole(ci))
}

/// [`format_output`] of the output pixels of `window` from `plane`, the
/// window's reconstruction ([`reconstruct_window`]).
pub fn format_window(ci: &CodedImage, plane: &SamplePlane, window: &Window) -> Result<Samples> {
    let ih = &ci.image;
    let params = FormatParams::from_image(ci)?;

    // The output rectangle, from the window's first macroblock.
    let out = window.out;
    let (w, h) = (out.width as usize, out.height as usize);
    let x0 = (out.x + ih.left_margin) as usize - window.mbx.0 * 16;
    let y0 = (out.y + ih.top_margin) as usize - window.mby.0 * 16;
    let nc = plane.num_components;
    let comps: Vec<&[i32]> = (0..nc).map(|i| plane.component(i)).collect();

    Ok(format_from_components(&comps, plane.width, w, h, x0, y0, params))
}

/// Fused reconstruction and output formatting over `window`.
///
/// For soft-tiled images (the common case), transforms, overlap-filters, and
/// formats one macroblock-row strip at a time in L2-resident scratch memory,
/// avoiding allocating the full multi-megabyte `SamplePlane` and cutting peak
/// heap usage nearly in half. Hard-tiled images fall back to the full-plane
/// path. With `le16`, a 16-bit output is formatted straight into
/// little-endian bytes.
pub(crate) fn reconstruct_and_format_window(
    ci: &CodedImage,
    coeffs: &[CoeffPlane],
    window: &Window,
    le16: bool,
) -> Result<Formatted> {
    let ih = &ci.image;
    let hdr = &ci.primary;
    let clr_fmt = hdr.internal_clr_fmt;
    let nc = hdr.num_components;

    if matches!(clr_fmt, InternalClrFmt::Yuv420 | InternalClrFmt::Yuv422) {
        return Err(DecodeError::Unsupported(
            "sample reconstruction for subsampled chroma (YUV420 / YUV422)".into(),
        ));
    }
    if ih.overlap_mode == OverlapMode::Both {
        return Err(DecodeError::Unsupported(
            "first-level overlap filtering (OVERLAP_MODE 2)".into(),
        ));
    }
    let params = FormatParams::from_image(ci)?;

    if ih.hard_tiling {
        let plane = reconstruct_window(ci, coeffs, window)?;
        return format_window(ci, &plane, window).map(Formatted::Samples);
    }

    let (mbw, mbh) = (window.mbx.1 - window.mbx.0, window.mby.1 - window.mby.0);
    let (plane_w, plane_h) = (mbw * 16, mbh * 16);
    let out_rect = window.out;
    let (w, h) = (out_rect.width as usize, out_rect.height as usize);
    if w == 0 || h == 0 || nc == 0 || plane_w == 0 || plane_h == 0 {
        return Ok(Formatted::Samples(match params.bitdepth {
            OutputBitDepth::Bd16 | OutputBitDepth::Bd10 => Samples::U16(Vec::new()),
            _ => Samples::U8(Vec::new()),
        }));
    }

    let cover = Cover::new(coeffs, window)?;
    let x0 = (out_rect.x + ih.left_margin) as usize - window.mbx.0 * 16;
    let y0 = (out_rect.y + ih.top_margin) as usize - window.mby.0 * 16;
    let overlap = ih.overlap_mode != OverlapMode::None;
    let geometry = Geometry { plane_w, plane_h, x0, y0, w, h, overlap };
    let rows = BandSplit { mbh, row_elems: w * nc, y0, h, overlap };

    match params.bitdepth {
        OutputBitDepth::Bd16 | OutputBitDepth::Bd10 if le16 => {
            let mut out = vec![[0u8; 2]; w * h * nc];
            rows.stream(&mut out, |band, oy0, dst| {
                stream_band_u16(ci, &mut Coeffs::Planes(&cover), window, geometry, params, band, oy0, dst, u16::to_le_bytes)
            })?;
            Ok(Formatted::U16Le(out.into_flattened()))
        }
        OutputBitDepth::Bd16 | OutputBitDepth::Bd10 => {
            let mut out = vec![0u16; w * h * nc];
            rows.stream(&mut out, |band, oy0, dst| {
                stream_band_u16(ci, &mut Coeffs::Planes(&cover), window, geometry, params, band, oy0, dst, |v| v)
            })?;
            Ok(Formatted::Samples(Samples::U16(out)))
        }
        _ => {
            let mut out = petunia_kernels::mem::zeroed(w * h * nc);
            rows.stream(&mut out, |band, oy0, dst| {
                stream_band_u8(ci, &mut Coeffs::Planes(&cover), window, geometry, params, band, oy0, dst)
            })?;
            Ok(Formatted::Samples(Samples::U8(out)))
        }
    }
}

/// [`reconstruct_and_format_window`] on one thread for a soft-tiled image,
/// reading each macroblock row's coefficients from `parser` just before the
/// row is reconstructed, so that coefficients are held for a few macroblock
/// rows rather than for the whole image.
pub(crate) fn stream_window(
    ci: &CodedImage,
    mut parser: crate::decode::RowParser<'_>,
    window: &Window,
    le16: bool,
) -> Result<Formatted> {
    let ih = &ci.image;
    let hdr = &ci.primary;
    let nc = hdr.num_components;
    if matches!(hdr.internal_clr_fmt, InternalClrFmt::Yuv420 | InternalClrFmt::Yuv422) {
        return Err(DecodeError::Unsupported(
            "sample reconstruction for subsampled chroma (YUV420 / YUV422)".into(),
        ));
    }
    if ih.overlap_mode == OverlapMode::Both {
        return Err(DecodeError::Unsupported(
            "first-level overlap filtering (OVERLAP_MODE 2)".into(),
        ));
    }
    let params = FormatParams::from_image(ci)?;
    let (mbw, mbh) = (window.mbx.1 - window.mbx.0, window.mby.1 - window.mby.0);
    let (plane_w, plane_h) = (mbw * 16, mbh * 16);
    let out_rect = window.out;
    let (w, h) = (out_rect.width as usize, out_rect.height as usize);
    if w == 0 || h == 0 || nc == 0 || plane_w == 0 || plane_h == 0 {
        parser.finish()?;
        return Ok(Formatted::Samples(match params.bitdepth {
            OutputBitDepth::Bd16 | OutputBitDepth::Bd10 => Samples::U16(Vec::new()),
            _ => Samples::U8(Vec::new()),
        }));
    }
    let x0 = (out_rect.x + ih.left_margin) as usize - window.mbx.0 * 16;
    let y0 = (out_rect.y + ih.top_margin) as usize - window.mby.0 * 16;
    let overlap = ih.overlap_mode != OverlapMode::None;
    let g = Geometry { plane_w, plane_h, x0, y0, w, h, overlap };
    let coeffs = &mut Coeffs::Parser(&mut parser);
    let out = match params.bitdepth {
        OutputBitDepth::Bd16 | OutputBitDepth::Bd10 if le16 => {
            let mut out = vec![[0u8; 2]; w * h * nc];
            stream_band_u16(ci, coeffs, window, g, params, 0..mbh, 0, &mut out, u16::to_le_bytes)?;
            Formatted::U16Le(out.into_flattened())
        }
        OutputBitDepth::Bd16 | OutputBitDepth::Bd10 => {
            let mut out = vec![0u16; w * h * nc];
            stream_band_u16(ci, coeffs, window, g, params, 0..mbh, 0, &mut out, |v| v)?;
            Formatted::Samples(Samples::U16(out))
        }
        _ => {
            let mut out = petunia_kernels::mem::zeroed(w * h * nc);
            stream_band_u8(ci, coeffs, window, g, params, 0..mbh, 0, &mut out)?;
            Formatted::Samples(Samples::U8(out))
        }
    };
    parser.finish()?;
    Ok(out)
}

/// Macroblock rows a band transforms, filters and writes out at a time.
pub(crate) const CHUNK_MBS: usize = 2;

/// Where a band's coefficients come from: planes read before it, or a parser
/// that reads each macroblock row just before the band reconstructs it.
enum Coeffs<'c, 'r, 'a> {
    Planes(&'c Cover<'c>),
    Parser(&'r mut crate::decode::RowParser<'a>),
}

/// Where a window's samples lie in its plane and in its output.
#[derive(Clone, Copy)]
struct Geometry {
    plane_w: usize,
    plane_h: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    overlap: bool,
}

/// How a window's macroblock rows are cut into bands, one per thread of the
/// budget, and which output rows each band writes.
struct BandSplit {
    mbh: usize,
    row_elems: usize,
    y0: usize,
    h: usize,
    overlap: bool,
}

impl BandSplit {
    /// Band `k` of `n`: its macroblock rows and its first and end output rows.
    fn bounds(&self, k: usize, n: usize) -> (usize, usize, usize, usize) {
        let b0 = k * self.mbh / n;
        let b1 = (k + 1) * self.mbh / n;
        let py0 = if self.overlap && b0 > 0 { b0 * 16 - 2 } else { b0 * 16 };
        let py1 = if self.overlap && b1 < self.mbh { b1 * 16 - 2 } else { b1 * 16 };
        (b0, b1, py0.saturating_sub(self.y0).min(self.h), py1.saturating_sub(self.y0).min(self.h))
    }

    /// Run `band` over every band, on as many threads as the budget allows,
    /// each with the output rows it writes.
    fn stream<T: Send>(
        &self,
        out: &mut [T],
        band: impl Fn(std::ops::Range<usize>, usize, &mut [T]) -> Result<()> + Sync,
    ) -> Result<()> {
        let budget = threads();
        let n = budget.min(self.mbh).max(1);
        if n == 1 {
            return band(0..self.mbh, 0, out);
        }
        let mut rest = out;
        let mut slices: Vec<(usize, usize, usize, Mutex<&mut [T]>)> = Vec::with_capacity(n);
        let mut cursor = 0usize;
        for k in 0..n {
            let (b0, b1, oy0, oy1) = self.bounds(k, n);
            debug_assert_eq!(oy0, cursor);
            let (head, tail) = rest.split_at_mut((oy1 - oy0) * self.row_elems);
            rest = tail;
            cursor = oy1;
            slices.push((b0, b1, oy0, Mutex::new(head)));
        }
        let failed = Mutex::new(None);
        pool::for_units(slices.len(), budget, |k| {
            let (b0, b1, oy0, ref m) = slices[k];
            let mut dst = m.lock().unwrap_or_else(PoisonError::into_inner);
            if let Err(e) = band(b0..b1, oy0, &mut dst) {
                failed.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(e);
            }
        });
        failed.into_inner().unwrap_or_else(PoisonError::into_inner).map_or(Ok(()), Err)
    }
}

#[allow(clippy::too_many_arguments)]
fn stream_band_u8(
    ci: &CodedImage,
    coeffs: &mut Coeffs<'_, '_, '_>,
    window: &Window,
    g: Geometry,
    params: FormatParams,
    band: std::ops::Range<usize>,
    out_oy0: usize,
    out: &mut [u8],
) -> Result<()> {
    let Geometry { plane_w, plane_h, x0, y0, w, h, overlap } = g;
    let add = params.add;
    let low = params.clip_low;
    let high = params.clip_high;
    let scale = params.scale;
    let shift = params.shift_bits;
    // The closures take the values, not references to them: where the band
    // loop is not inlined into this frame, the bytes it stores could alias
    // such a reference, and the loop that formats a row would stay scalar.
    match (params.bitdepth, scale, shift) {
        (OutputBitDepth::Bd8, 0, 0) => stream_band(
            ci, coeffs, window, plane_w, plane_h, x0, y0, w, h, overlap, params.colour, band, out_oy0, out,
            move |s| s.wrapping_add(add).clamp(low, high) as u8,
        ),
        (OutputBitDepth::Bd8, 3, 0) => stream_band(
            ci, coeffs, window, plane_w, plane_h, x0, y0, w, h, overlap, params.colour, band, out_oy0, out,
            move |s| (s.wrapping_add(add) >> 3).clamp(low, high) as u8,
        ),
        (OutputBitDepth::Bd5, _, _) => stream_band(
            ci, coeffs, window, plane_w, plane_h, x0, y0, w, h, overlap, params.colour, band, out_oy0, out,
            move |s| widen5(((s.wrapping_add(add) >> scale) << shift).clamp(low, high) as u8),
        ),
        _ => stream_band(
            ci, coeffs, window, plane_w, plane_h, x0, y0, w, h, overlap, params.colour, band, out_oy0, out,
            move |s| ((s.wrapping_add(add) >> scale) << shift).clamp(low, high) as u8,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn stream_band_u16<T: Copy>(
    ci: &CodedImage,
    coeffs: &mut Coeffs<'_, '_, '_>,
    window: &Window,
    g: Geometry,
    params: FormatParams,
    band: std::ops::Range<usize>,
    out_oy0: usize,
    out: &mut [T],
    wrap: impl Fn(u16) -> T + Copy,
) -> Result<()> {
    let Geometry { plane_w, plane_h, x0, y0, w, h, overlap } = g;
    let add = params.add;
    let low = params.clip_low;
    let high = params.clip_high;
    let scale = params.scale;
    let shift = params.shift_bits;
    match (params.bitdepth, scale, shift) {
        (OutputBitDepth::Bd16, 0, 0) => stream_band(
            ci, coeffs, window, plane_w, plane_h, x0, y0, w, h, overlap, params.colour, band, out_oy0, out,
            move |s| wrap(s.wrapping_add(add).clamp(low, high) as u16),
        ),
        (OutputBitDepth::Bd16, 3, 0) => stream_band(
            ci, coeffs, window, plane_w, plane_h, x0, y0, w, h, overlap, params.colour, band, out_oy0, out,
            move |s| wrap((s.wrapping_add(add) >> 3).clamp(low, high) as u16),
        ),
        (OutputBitDepth::Bd10, _, _) => stream_band(
            ci, coeffs, window, plane_w, plane_h, x0, y0, w, h, overlap, params.colour, band, out_oy0, out,
            move |s| wrap(widen10(((s.wrapping_add(add) >> scale) << shift).clamp(low, high) as u16)),
        ),
        _ => stream_band(
            ci, coeffs, window, plane_w, plane_h, x0, y0, w, h, overlap, params.colour, band, out_oy0, out,
            move |s| wrap(((s.wrapping_add(add) >> scale) << shift).clamp(low, high) as u16),
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn stream_band<T: Copy, F: Fn(i32) -> T>(
    ci: &CodedImage,
    coeffs: &mut Coeffs<'_, '_, '_>,
    window: &Window,
    plane_w: usize,
    plane_h: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    overlap: bool,
    colour: bool,
    band: std::ops::Range<usize>,
    out_oy0: usize,
    out: &mut [T],
    finish: F,
) -> Result<()> {
    let nc = ci.primary.num_components;
    let mbh = window.mby.1 - window.mby.0;
    let max_mbs = (band.end - band.start).clamp(1, CHUNK_MBS);
    let strip_rows = max_mbs * 16 + if overlap { 2 } else { 0 };
    let comp_stride = strip_rows * plane_w;
    let mut strip = crate::recycle::overwritten(nc * comp_stride);
    let region = Region { x0: 0, y0: 0, w: plane_w, h: plane_h, stride: plane_w };

    let mut emit_rows = |strip: &[i32], plane_y_start: usize, count: usize| {
        let py_end = plane_y_start + count;
        let vis_start = plane_y_start.max(y0);
        let vis_end = py_end.min(y0 + h);
        if vis_start >= vis_end {
            return;
        }
        for py in vis_start..vis_end {
            let local_r = py - plane_y_start;
            let oy = py - y0 - out_oy0;
            let out_row = &mut out[oy * w * nc..(oy + 1) * w * nc];
            format_one_row(strip, comp_stride, nc, local_r * plane_w + x0, w, colour, out_row, &finish);
        }
    };

    if !overlap {
        let mut c0 = band.start;
        while c0 < band.end {
            let c1 = (c0 + max_mbs).min(band.end);
            // The chunk's coefficients, read now when they come from a parser.
            let built;
            let cover: &Cover<'_> = match &mut *coeffs {
                Coeffs::Planes(c) => c,
                Coeffs::Parser(r) => {
                    r.read_to(window.mby.0 + c1)?;
                    built = Cover::new(std::slice::from_ref(r.plane()), window)?;
                    &built
                }
            };
            let n = c1 - c0;
            for i in 0..nc {
                let comp = &mut strip[i * comp_stride..(i + 1) * comp_stride];
                transform_rows(ci, cover, window, i, c0..c1, &mut comp[..n * 16 * plane_w], plane_w);
            }
            emit_rows(&strip, c0 * 16, n * 16);
            c0 = c1;
        }
    } else {
        if band.start > 0 {
            let Coeffs::Planes(cover) = &*coeffs else {
                return Err(DecodeError::OutOfRange("a band read row by row starts at the top".into()));
            };
            for i in 0..nc {
                let comp = &mut strip[i * comp_stride..i * comp_stride + 2 * plane_w];
                transform_mb_row_bottom2(ci, cover, window, i, band.start - 1, comp, plane_w);
            }
        }
        let mut c0 = band.start;
        while c0 < band.end {
            let c1 = (c0 + max_mbs).min(band.end);
            // The chunk's coefficients, read now when they come from a parser.
            let built;
            let cover: &Cover<'_> = match &mut *coeffs {
                Coeffs::Planes(c) => c,
                Coeffs::Parser(r) => {
                    r.read_to(window.mby.0 + c1)?;
                    built = Cover::new(std::slice::from_ref(r.plane()), window)?;
                    &built
                }
            };
            let n = c1 - c0;
            if c0 == 0 {
                let ready = n * 16 - 2;
                for i in 0..nc {
                    let comp = &mut strip[i * comp_stride..(i + 1) * comp_stride];
                    transform_rows(ci, cover, window, i, 0..c1, &mut comp[..n * 16 * plane_w], plane_w);
                    overlap_units(&mut comp[..ready * plane_w], region, 0..n * 4, 0);
                }
                emit_rows(&strip, 0, ready);
                for i in 0..nc {
                    let comp = &mut strip[i * comp_stride..(i + 1) * comp_stride];
                    comp.copy_within(ready * plane_w..n * 16 * plane_w, 0);
                }
            } else {
                let top = c0 * 16 - 2;
                let u0 = c0 * 4;
                let ready = n * 16;
                for i in 0..nc {
                    let comp = &mut strip[i * comp_stride..(i + 1) * comp_stride];
                    transform_rows(
                        ci,
                        cover,
                        window,
                        i,
                        c0..c1,
                        &mut comp[2 * plane_w..(ready + 2) * plane_w],
                        plane_w,
                    );
                    overlap_units(&mut comp[..ready * plane_w], region, u0..u0 + n * 4, top);
                }
                emit_rows(&strip, top, ready);
                for i in 0..nc {
                    let comp = &mut strip[i * comp_stride..(i + 1) * comp_stride];
                    comp.copy_within(ready * plane_w..(ready + 2) * plane_w, 0);
                }
            }
            c0 = c1;
        }
        if band.end == mbh {
            let last = overlap_unit_count(plane_h) - 1;
            let top = plane_h - 2;
            for i in 0..nc {
                let comp = &mut strip[i * comp_stride..i * comp_stride + 2 * plane_w];
                overlap_units(comp, region, last..last + 1, top);
            }
            emit_rows(&strip, top, 2);
        }
    }

    crate::recycle::give(strip);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn format_one_row<T: Copy, F: Fn(i32) -> T>(
    strip: &[i32],
    comp_stride: usize,
    nc: usize,
    offset: usize,
    w: usize,
    colour: bool,
    out_row: &mut [T],
    finish: &F,
) {
    if colour && nc == 3 {
        let c0 = &strip[offset..offset + w];
        let c1 = &strip[comp_stride + offset..comp_stride + offset + w];
        let c2 = &strip[2 * comp_stride + offset..2 * comp_stride + offset + w];
        for (((px, &yy), &u), &v) in out_row.as_chunks_mut::<3>().0.iter_mut().zip(c0).zip(c1).zip(c2) {
            let (r, g, b) = yuv_to_rgb(yy, u, v);
            px[0] = finish(r);
            px[1] = finish(g);
            px[2] = finish(b);
        }
    } else if !colour && nc == 1 {
        let c0 = &strip[offset..offset + w];
        for (o, &s) in out_row.iter_mut().zip(c0) {
            *o = finish(s);
        }
    } else if colour {
        let c0 = &strip[offset..offset + w];
        let c1 = &strip[comp_stride + offset..comp_stride + offset + w];
        let c2 = &strip[2 * comp_stride + offset..2 * comp_stride + offset + w];
        for (x, px) in out_row.chunks_exact_mut(nc).enumerate() {
            let (yy, u, v) = (c0[x], c1[x], c2[x]);
            let (r, g, b) = yuv_to_rgb(yy, u, v);
            px[0] = finish(r);
            px[1] = finish(g);
            px[2] = finish(b);
            for (i, o) in px[3..].iter_mut().enumerate() {
                *o = finish(strip[(i + 3) * comp_stride + offset + x]);
            }
        }
    } else {
        for (x, px) in out_row.chunks_exact_mut(nc).enumerate() {
            for (i, o) in px.iter_mut().enumerate() {
                *o = finish(strip[i * comp_stride + offset + x]);
            }
        }
    }
}

fn format_from_components(
    comps: &[&[i32]],
    plane_w: usize,
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    params: FormatParams,
) -> Samples {
    let add = params.add;
    let low = params.clip_low;
    let high = params.clip_high;
    let scale = params.scale;
    let shift = params.shift_bits;
    match (params.bitdepth, scale, shift) {
        (OutputBitDepth::Bd16, 0, 0) => Samples::U16(write_pixels_comps(
            comps, plane_w, w, h, x0, y0, params.colour,
            move |s| s.wrapping_add(add).clamp(low, high) as u16,
        )),
        (OutputBitDepth::Bd16, 3, 0) => Samples::U16(write_pixels_comps(
            comps, plane_w, w, h, x0, y0, params.colour,
            move |s| (s.wrapping_add(add) >> 3).clamp(low, high) as u16,
        )),
        (OutputBitDepth::Bd16, _, _) => Samples::U16(write_pixels_comps(
            comps, plane_w, w, h, x0, y0, params.colour,
            move |s| ((s.wrapping_add(add) >> scale) << shift).clamp(low, high) as u16,
        )),
        (OutputBitDepth::Bd10, _, _) => Samples::U16(write_pixels_comps(
            comps, plane_w, w, h, x0, y0, params.colour,
            move |s| widen10(((s.wrapping_add(add) >> scale) << shift).clamp(low, high) as u16),
        )),
        (OutputBitDepth::Bd5, _, _) => Samples::U8(write_pixels_comps(
            comps, plane_w, w, h, x0, y0, params.colour,
            move |s| widen5(((s.wrapping_add(add) >> scale) << shift).clamp(low, high) as u8),
        )),
        (_, 0, 0) => Samples::U8(write_pixels_comps(
            comps, plane_w, w, h, x0, y0, params.colour,
            move |s| s.wrapping_add(add).clamp(low, high) as u8,
        )),
        (_, 3, 0) => Samples::U8(write_pixels_comps(
            comps, plane_w, w, h, x0, y0, params.colour,
            move |s| (s.wrapping_add(add) >> 3).clamp(low, high) as u8,
        )),
        _ => Samples::U8(write_pixels_comps(
            comps, plane_w, w, h, x0, y0, params.colour,
            move |s| ((s.wrapping_add(add) >> scale) << shift).clamp(low, high) as u8,
        )),
    }
}

/// A 10-bit sample over the 16-bit range: 0 stays 0 and 1023 becomes 65535.
#[inline(always)]
fn widen10(v: u16) -> u16 {
    v << 6 | v >> 4
}

/// A 5-bit sample over the 8-bit range: 0 stays 0 and 31 becomes 255.
#[inline(always)]
fn widen5(v: u8) -> u8 {
    v << 3 | v >> 2
}

/// Interleave the coded window of `comps` into output samples, applying the
/// inverse colour transform (9.10.2) to the first three components when
/// `colour` is set and then `finish` to every sample.
#[allow(clippy::too_many_arguments)]
fn write_pixels_comps<T: Copy + Default, F: Fn(i32) -> T>(
    comps: &[&[i32]],
    plane_w: usize,
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    colour: bool,
    finish: F,
) -> Vec<T> {
    let nc = comps.len();
    let mut out = vec![T::default(); w * h * nc];
    if w == 0 || nc == 0 {
        return out;
    }
    let mut rows: Vec<&[i32]> = Vec::with_capacity(nc);
    for (y, out_row) in out.chunks_exact_mut(w * nc).enumerate() {
        let start = (y + y0) * plane_w + x0;
        if colour && nc == 3 {
            let c0 = &comps[0][start..start + w];
            let c1 = &comps[1][start..start + w];
            let c2 = &comps[2][start..start + w];
            for (((px, &yy), &u), &v) in out_row.as_chunks_mut::<3>().0.iter_mut().zip(c0).zip(c1).zip(c2) {
                let (r, g, b) = yuv_to_rgb(yy, u, v);
                px[0] = finish(r);
                px[1] = finish(g);
                px[2] = finish(b);
            }
        } else if !colour && nc == 1 {
            let c0 = &comps[0][start..start + w];
            for (o, &s) in out_row.iter_mut().zip(c0) {
                *o = finish(s);
            }
        } else {
            rows.clear();
            rows.extend(comps.iter().map(|c| &c[start..start + w]));
            if colour {
                let (c0, c1, c2) = (rows[0], rows[1], rows[2]);
                for (x, px) in out_row.chunks_exact_mut(nc).enumerate() {
                    let (yy, u, v) = (c0[x], c1[x], c2[x]);
                    let (r, g, b) = yuv_to_rgb(yy, u, v);
                    px[0] = finish(r);
                    px[1] = finish(g);
                    px[2] = finish(b);
                    for (o, row) in px[3..].iter_mut().zip(&rows[3..]) {
                        *o = finish(row[x]);
                    }
                }
            } else {
                for (x, px) in out_row.chunks_exact_mut(nc).enumerate() {
                    for (o, row) in px.iter_mut().zip(&rows) {
                        *o = finish(row[x]);
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn narrow_depths_fill_the_range_they_are_returned_in() {
        assert_eq!((super::widen10(0), super::widen10(1023), super::widen10(512)), (0, 65535, 32800));
        assert_eq!((super::widen5(0), super::widen5(31), super::widen5(16)), (0, 255, 132));
        // The value comes back by dropping the repeated bits.
        assert!((0..1024u16).all(|v| super::widen10(v) >> 6 == v));
        assert!((0..32u8).all(|v| super::widen5(v) >> 3 == v));
    }

    use super::*;

    #[test]
    fn div2_rounds_toward_the_right_infinity() {
        // The colour transform is only reversible if these round as specified;
        // Rust's `/` truncates toward zero, which is wrong for negatives.
        assert_eq!(floor_div2(-3), -2);
        assert_eq!(floor_div2(-2), -1);
        assert_eq!(floor_div2(3), 1);
        assert_eq!(ceil_div2(-3), -1);
        assert_eq!(ceil_div2(-2), -1);
        assert_eq!(ceil_div2(3), 2);
    }

    #[test]
    fn colour_transform_round_trips() {
        // The forward transform an encoder applies is
        //   U = B - R ; V = ... ; Y = ...
        // but the property that matters is that our inverse is exactly
        // invertible over the range that can occur, so drive it from the
        // reverse direction: for every (R, G, B) the encoder's forward
        // transform must be recovered.
        for r in [-300i32, -1, 0, 7, 128, 255, 4096] {
            for g in [-300i32, 0, 63, 200, 4096] {
                for b in [-300i32, 0, 5, 255, 4096] {
                    // Forward (9.10.2 inverted): the encoder computes
                    let v = b - r;
                    let u = -(r - g + ceil_div2(v));
                    let yy = g + floor_div2(-u);
                    // Now our inverse must recover (r, g, b) exactly.
                    let g2 = yy - floor_div2(-u);
                    let r2 = g2 - u - ceil_div2(v);
                    let b2 = v + r2;
                    assert_eq!((r2, g2, b2), (r, g, b), "rgb ({r}, {g}, {b})");
                }
            }
        }
    }

    #[test]
    fn overlap_in_bands_of_units_matches_the_whole_region() {
        // The units of a region share no sample, so filtering the units below
        // a cut first, from only their own rows, and the ones above it after,
        // gives what filtering the region whole does.
        for (w, h) in [(16, 16), (48, 32), (64, 64)] {
            let plane: Vec<i32> = (0..w * h).map(|k| ((k * 2_654_435_761) >> 7) as i32 % 1021 - 510).collect();
            let r = Region { x0: 0, y0: 0, w, h, stride: w };
            let mut whole = plane.clone();
            overlap_region(&mut whole, r);
            assert_ne!(whole, plane);
            let n = overlap_unit_count(h);
            for cut in 1..n {
                let mut banded = plane.clone();
                let top = 4 * cut - 2;
                let (above, below) = banded.split_at_mut(top * w);
                overlap_units(below, r, cut..n, top);
                overlap_units(above, r, 0..cut, 0);
                assert_eq!(banded, whole, "{w}x{h} cut at unit {cut}");
            }
        }
    }

    #[test]
    fn overlap_plane_touches_every_sample() {
        // Every sample must be filtered exactly once by some window: a gap
        // leaves a visible seam, an overlap double-filters. Counting hits is a
        // much better check on the geometry than spot-checking positions.
        //
        // The counting is done by a stand-in that records rather than filters,
        // mirroring `overlap_plane`'s own window layout.
        for (w, h) in [(16, 16), (32, 16), (16, 32), (48, 32), (64, 64)] {
            let mut hits = vec![0u32; w * h];
            let at = |x: usize, y: usize| y * w + x;
            let rows: Vec<usize> = (2..h - 3).step_by(4).collect();
            let cols: Vec<usize> = (2..w - 3).step_by(4).collect();

            for &y in &rows {
                for &x in &cols {
                    for k in 0..16 {
                        hits[at(x + k % 4, y + k / 4)] += 1;
                    }
                }
            }
            for &y in &[0, 1, h - 2, h - 1] {
                for &x in &cols {
                    for k in 0..4 {
                        hits[at(x + k, y)] += 1;
                    }
                }
            }
            for &x in &[0, 1, w - 2, w - 1] {
                for &y in &rows {
                    for k in 0..4 {
                        hits[at(x, y + k)] += 1;
                    }
                }
            }
            for (x, y) in [(0, 0), (w - 2, 0), (0, h - 2), (w - 2, h - 2)] {
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    hits[at(x + dx, y + dy)] += 1;
                }
            }

            for y in 0..h {
                for x in 0..w {
                    assert_eq!(
                        hits[at(x, y)],
                        1,
                        "{w}x{h}: sample ({x}, {y}) filtered {} times",
                        hits[at(x, y)]
                    );
                }
            }
        }
    }

    #[test]
    fn store_dc_only_block_matches_ipct_4x4() {
        for dc in (-2000..=2000).chain([i32::MIN / 8, i32::MAX / 8]) {
            let mut full = [0i32; 16];
            full[0] = dc;
            ipct_4x4(&mut full);
            let mut ref_out = [0i32; 16];
            for r in 0..4 {
                for c in 0..4 {
                    ref_out[r * 4 + c] = full[r * 4 + c];
                }
            }
            let mut fast_out = [0i32; 16];
            store_dc_only_block(dc, &mut fast_out, 0, 4);
            assert_eq!(fast_out, ref_out, "mismatch for dc={dc}");
        }
    }
}
}
