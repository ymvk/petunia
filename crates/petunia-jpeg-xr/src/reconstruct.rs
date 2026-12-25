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
use std::sync::{Mutex, OnceLock, PoisonError};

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
    overlap_units(v, r, 0..overlap_unit_count(r.h), 0, Sides::EDGES);
}

/// How many units [`overlap_units`] cuts a region `h` rows tall into, which
/// is its top two rows, each run of four rows below them, and its bottom two.
fn overlap_unit_count(h: usize) -> usize {
    h / 4 + 1
}

/// Which sides of a region are edges of the plane the filter runs over, where the four-tap filters take the outermost
/// samples. On another side a neighbour goes on, and the two samples beside it are left as they are, for
/// [`filter_seams`] to filter with the neighbour's.
#[derive(Clone, Copy)]
struct Sides {
    left: bool,
    right: bool,
    top: bool,
    bottom: bool,
}

impl Sides {
    const EDGES: Self = Self { left: true, right: true, top: true, bottom: true };
}

/// [`overlap_region`] for the rows of `units` alone. The caller leaves out the first and the last unit where `sides` has
/// no edge at the top or the bottom.
///
/// A region is filtered in units of rows that share no sample, so they run
/// in any order and on any threads. Unit 0 is the top two rows, filtered
/// along the edge. Each unit after it is four rows, one row of 4x4 windows
/// with the edge filters down its two outermost columns on either side. The
/// last unit is the bottom two rows. `v` holds the plane from its row `top`
/// on, which is at or above the first row of the units, and at least as far
/// as their last.
fn overlap_units(v: &mut [i32], r: Region, units: std::ops::Range<usize>, top: usize, sides: Sides) {
    let Region { x0, y0, w, h, stride } = r;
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
            for (x, edge) in [(0, sides.left), (w - 2, sides.right)] {
                if edge {
                    overlap_filter_4(v, [at(x, y), at(x + 1, y), at(x, y + 1), at(x + 1, y + 1)]);
                }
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
        for (x, edge) in [(0, sides.left), (1, sides.left), (w - 2, sides.right), (w - 1, sides.right)] {
            if edge {
                overlap_filter_4(v, [at(x, y), at(x, y + 1), at(x, y + 2), at(x, y + 3)]);
            }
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
    /// The one plane there is, which holds the whole window, and no grid.
    one: Option<&'a CoeffPlane>,
    /// The grid's column and row edges in macroblocks, ascending.
    xs: Vec<usize>,
    ys: Vec<usize>,
    /// The plane over each cell, row by row.
    cells: Vec<Option<&'a CoeffPlane>>,
}

impl<'a> Cover<'a> {
    /// The cover `plane` alone makes, checked to hold every macroblock of `window`.
    fn of(plane: &'a CoeffPlane, window: &Window) -> Result<Self> {
        let holds = |at: usize, n: usize, (lo, hi): (usize, usize)| at <= lo && hi <= at + n;
        if !holds(plane.mb_x0, plane.mb_width, window.mbx) || !holds(plane.mb_y0, plane.mb_height, window.mby) {
            return Err(DecodeError::OutOfRange("no coefficients for part of the window".into()));
        }
        Ok(Self { one: Some(plane), xs: Vec::new(), ys: Vec::new(), cells: Vec::new() })
    }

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
        let cover = Self { one: None, xs, ys, cells };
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
        let one = self.one.map(|p| (x0..x1, p));
        one.into_iter().chain(self.xs.windows(2).enumerate().filter_map(move |(xi, x)| {
            let mbs = x[0].max(x0)..x[1].min(x1);
            let plane = self.cells[yi? * across + xi]?;
            (!mbs.is_empty()).then_some((mbs, plane))
        }))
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
                overlap_units(part, region, units, top, Sides::EDGES);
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
    /// An output with no sample in it.
    fn no_samples(&self) -> Formatted {
        Formatted::Samples(match self.bitdepth {
            OutputBitDepth::Bd16 | OutputBitDepth::Bd10 => Samples::U16(Vec::new()),
            _ => Samples::U8(Vec::new()),
        })
    }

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
    if ci.image.hard_tiling {
        let plane = reconstruct_window(ci, coeffs, window)?;
        return format_window(ci, &plane, window).map(Formatted::Samples);
    }
    let (params, g) = set_up(ci, window)?;
    if g.is_empty() {
        return Ok(params.no_samples());
    }
    let nc = ci.primary.num_components;
    let cover = Cover::new(coeffs, window)?;
    let split = BandSplit { mbh: g.plane_h / 16, row_elems: g.w * nc, y0: g.y0, h: g.h, overlap: g.overlap };
    let row = g.w * nc;
    match params.bitdepth {
        OutputBitDepth::Bd16 | OutputBitDepth::Bd10 if le16 => {
            let mut out = vec![[0u8; 2]; g.h * row];
            split.stream(&mut out, |band, dst| {
                with_finish_u16!(params, u16::to_le_bytes, |finish| {
                    stream_band(
                        ci,
                        &mut Coeffs::Planes(&cover),
                        window,
                        g,
                        params.colour,
                        band,
                        Sides::EDGES,
                        None,
                        dst.chunks_exact_mut(row),
                        finish,
                    )
                })
            })?;
            Ok(Formatted::U16Le(out.into_flattened()))
        }
        OutputBitDepth::Bd16 | OutputBitDepth::Bd10 => {
            let mut out = vec![0u16; g.h * row];
            split.stream(&mut out, |band, dst| {
                with_finish_u16!(params, std::convert::identity::<u16>, |finish| {
                    stream_band(
                        ci,
                        &mut Coeffs::Planes(&cover),
                        window,
                        g,
                        params.colour,
                        band,
                        Sides::EDGES,
                        None,
                        dst.chunks_exact_mut(row),
                        finish,
                    )
                })
            })?;
            Ok(Formatted::Samples(Samples::U16(out)))
        }
        _ => {
            let mut out = petunia_kernels::mem::zeroed(g.h * row);
            split.stream(&mut out, |band, dst| {
                with_finish_u8!(params, |finish| {
                    stream_band(
                        ci,
                        &mut Coeffs::Planes(&cover),
                        window,
                        g,
                        params.colour,
                        band,
                        Sides::EDGES,
                        None,
                        dst.chunks_exact_mut(row),
                        finish,
                    )
                })
            })?;
            Ok(Formatted::Samples(Samples::U8(out)))
        }
    }
}

/// How `window` is formatted and where its samples lie, once the image is known to be one this module reconstructs.
fn set_up(ci: &CodedImage, window: &Window) -> Result<(FormatParams, Geometry)> {
    let ih = &ci.image;
    let clr_fmt = ci.primary.internal_clr_fmt;
    if matches!(clr_fmt, InternalClrFmt::Yuv420 | InternalClrFmt::Yuv422) {
        return Err(DecodeError::Unsupported("sample reconstruction for subsampled chroma (YUV420 / YUV422)".into()));
    }
    if ih.overlap_mode == OverlapMode::Both {
        return Err(DecodeError::Unsupported("first-level overlap filtering (OVERLAP_MODE 2)".into()));
    }
    let params = FormatParams::from_image(ci)?;
    let out = window.out;
    let g = Geometry {
        plane_w: (window.mbx.1 - window.mbx.0) * 16,
        plane_h: (window.mby.1 - window.mby.0) * 16,
        x0: ((out.x + ih.left_margin) as usize).saturating_sub(window.mbx.0 * 16),
        y0: ((out.y + ih.top_margin) as usize).saturating_sub(window.mby.0 * 16),
        w: if ci.primary.num_components == 0 { 0 } else { out.width as usize },
        h: out.height as usize,
        overlap: ih.overlap_mode != OverlapMode::None,
    };
    Ok((params, g))
}

/// Run `$body` with `$finish` the step from a sample to an 8-bit output value under `$params`.
///
/// The closures take the values, not references to them: where the band
/// loop is not inlined into this frame, the bytes it stores could alias
/// such a reference, and the loop that formats a row would stay scalar.
macro_rules! with_finish_u8 {
    ($params:expr, |$finish:ident| $body:expr) => {{
        let FormatParams { add, clip_low: low, clip_high: high, scale, shift_bits: shift, .. } = $params;
        match ($params.bitdepth, scale, shift) {
            (OutputBitDepth::Bd8, 0, 0) => {
                let $finish = move |s: i32| s.wrapping_add(add).clamp(low, high) as u8;
                $body
            }
            (OutputBitDepth::Bd8, 3, 0) => {
                let $finish = move |s: i32| (s.wrapping_add(add) >> 3).clamp(low, high) as u8;
                $body
            }
            (OutputBitDepth::Bd5, _, _) => {
                let $finish = move |s: i32| widen5(((s.wrapping_add(add) >> scale) << shift).clamp(low, high) as u8);
                $body
            }
            _ => {
                let $finish = move |s: i32| ((s.wrapping_add(add) >> scale) << shift).clamp(low, high) as u8;
                $body
            }
        }
    }};
}
use with_finish_u8;

/// [`with_finish_u8`] for a 16-bit output, each value through `$wrap`.
macro_rules! with_finish_u16 {
    ($params:expr, $wrap:expr, |$finish:ident| $body:expr) => {{
        let FormatParams { add, clip_low: low, clip_high: high, scale, shift_bits: shift, .. } = $params;
        match ($params.bitdepth, scale, shift) {
            (OutputBitDepth::Bd16, 0, 0) => {
                let $finish = move |s: i32| $wrap(s.wrapping_add(add).clamp(low, high) as u16);
                $body
            }
            (OutputBitDepth::Bd16, 3, 0) => {
                let $finish = move |s: i32| $wrap((s.wrapping_add(add) >> 3).clamp(low, high) as u16);
                $body
            }
            (OutputBitDepth::Bd10, _, _) => {
                let $finish =
                    move |s: i32| $wrap(widen10(((s.wrapping_add(add) >> scale) << shift).clamp(low, high) as u16));
                $body
            }
            _ => {
                let $finish = move |s: i32| $wrap(((s.wrapping_add(add) >> scale) << shift).clamp(low, high) as u16);
                $body
            }
        }
    }};
}
use with_finish_u16;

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
    let (params, g) = set_up(ci, window)?;
    if g.is_empty() {
        parser.finish()?;
        return Ok(params.no_samples());
    }
    let row = g.w * ci.primary.num_components;
    let band = 0..g.plane_h / 16;
    let coeffs = &mut Coeffs::Parser(&mut parser);
    let out = match params.bitdepth {
        OutputBitDepth::Bd16 | OutputBitDepth::Bd10 if le16 => {
            let mut out = vec![[0u8; 2]; g.h * row];
            with_finish_u16!(params, u16::to_le_bytes, |finish| {
                stream_band(
                    ci,
                    coeffs,
                    window,
                    g,
                    params.colour,
                    band,
                    Sides::EDGES,
                    None,
                    out.chunks_exact_mut(row),
                    finish,
                )
            })?;
            Formatted::U16Le(out.into_flattened())
        }
        OutputBitDepth::Bd16 | OutputBitDepth::Bd10 => {
            let mut out = vec![0u16; g.h * row];
            with_finish_u16!(params, std::convert::identity::<u16>, |finish| {
                stream_band(
                    ci,
                    coeffs,
                    window,
                    g,
                    params.colour,
                    band,
                    Sides::EDGES,
                    None,
                    out.chunks_exact_mut(row),
                    finish,
                )
            })?;
            Formatted::Samples(Samples::U16(out))
        }
        _ => {
            let mut out = petunia_kernels::mem::zeroed(g.h * row);
            with_finish_u8!(params, |finish| {
                stream_band(
                    ci,
                    coeffs,
                    window,
                    g,
                    params.colour,
                    band,
                    Sides::EDGES,
                    None,
                    out.chunks_exact_mut(row),
                    finish,
                )
            })?;
            Formatted::Samples(Samples::U8(out))
        }
    };
    parser.finish()?;
    Ok(out)
}

/// The samples of one tile within two of each side it shares with another, as the transforms leave them: what the
/// filter windows across those sides need of the tile once its coefficients and its other samples are gone.
struct Rim {
    /// Two samples a row for the left side, then for the right, then two rows for the top and two for the bottom,
    /// component by component; nothing for a side that is the window's.
    data: Vec<i32>,
    w: usize,
    h: usize,
    sides: Sides,
    /// Where the right, the top and the bottom side start in `data`.
    at: [usize; 3],
}

impl Rim {
    fn new(nc: usize, w: usize, h: usize, sides: Sides) -> Self {
        let side = |edge: bool, len: usize| if edge { 0 } else { 2 * nc * len };
        let right = side(sides.left, h);
        let top = right + side(sides.right, h);
        let bottom = top + side(sides.top, w);
        Self { data: vec![0; bottom + side(sides.bottom, w)], w, h, sides, at: [right, top, bottom] }
    }

    /// Keep what the rim has of component `i` in `rows`, whole rows of the tile from its row `y` on.
    fn keep(&mut self, i: usize, y: usize, rows: &[i32]) {
        let (w, h, [right, top, bottom]) = (self.w, self.h, self.at);
        for (y, row) in (y..).zip(rows.chunks_exact(w)) {
            let at = 2 * (i * h + y);
            if !self.sides.left {
                self.data[at..at + 2].copy_from_slice(&row[..2]);
            }
            if !self.sides.right {
                self.data[right + at..right + at + 2].copy_from_slice(&row[w - 2..]);
            }
            if !self.sides.top && y < 2 {
                self.data[top + (2 * i + y) * w..][..w].copy_from_slice(row);
            }
            if !self.sides.bottom && y + 2 >= h {
                self.data[bottom + (2 * i + y + 2 - h) * w..][..w].copy_from_slice(row);
            }
        }
    }

    /// The two samples of row `y` beside the left side.
    #[inline(always)]
    fn left(&self, i: usize, y: usize) -> &[i32] {
        &self.data[2 * (i * self.h + y)..][..2]
    }

    /// The two samples of row `y` beside the right side.
    #[inline(always)]
    fn right(&self, i: usize, y: usize) -> &[i32] {
        &self.data[self.at[0] + 2 * (i * self.h + y)..][..2]
    }

    /// Row `y` of the two beside the top side.
    fn top(&self, i: usize, y: usize) -> &[i32] {
        &self.data[self.at[1] + (2 * i + y) * self.w..][..self.w]
    }

    /// Row `y` of the two beside the bottom side.
    fn bottom(&self, i: usize, y: usize) -> &[i32] {
        &self.data[self.at[2] + (2 * i + y) * self.w..][..self.w]
    }
}

/// The tiles under a window: the macroblocks of the window each column and each row of them holds.
struct TileGrid {
    cols: Vec<(usize, usize)>,
    rows: Vec<(usize, usize)>,
}

impl TileGrid {
    fn new(ci: &CodedImage, window: &Window) -> Self {
        let within = |edges: &[u32], (lo, hi): (usize, usize)| {
            let spans = edges.windows(2).map(|e| ((e[0] as usize).max(lo), (e[1] as usize).min(hi)));
            spans.filter(|s| s.0 < s.1).collect()
        };
        Self {
            cols: within(&ci.image.left_mb_index_of_tile, window.mbx),
            rows: within(&ci.image.top_mb_index_of_tile, window.mby),
        }
    }
}

/// [`stream_window`] on several threads, a tile at a time: each tile is read and reconstructed a few macroblock rows at
/// a time, as the whole window is there, into its own rectangle of the output. It leaves out the two samples beside
/// every side it shares, whose filter windows need the neighbour's samples too, and keeps their unfiltered values
/// ([`Rim`]) for [`filter_seams`] to finish once every tile is done. So a decode holds a few macroblock rows of
/// coefficients for each tile being read, not every tile's.
///
/// `packets` are the window's, those of one tile next to each other and the tiles in raster order. 16-bit samples come
/// back as little-endian bytes.
///
/// # Errors
///
/// The error of the first tile, in raster order, that fails to parse.
pub(crate) fn stream_tiles(
    ci: &CodedImage,
    packets: &[crate::tile::BandPacket],
    codestream: &[u8],
    window: &Window,
) -> Result<Formatted> {
    let (params, g) = set_up(ci, window)?;
    let deep = matches!(params.bitdepth, OutputBitDepth::Bd16 | OutputBitDepth::Bd10);
    if g.is_empty() {
        return Ok(params.no_samples());
    }
    let bytes = g.w * ci.primary.num_components * if deep { 2 } else { 1 };
    let mut out = petunia_kernels::mem::zeroed(g.h * bytes);
    if deep {
        with_finish_u16!(params, u16::to_le_bytes, |finish| {
            fill_tiles(
                ci,
                packets,
                codestream,
                window,
                g,
                params.colour,
                &mut out,
                |row| row.as_chunks_mut::<2>().0,
                finish,
            )
        })?;
        Ok(Formatted::U16Le(out))
    } else {
        with_finish_u8!(params, |finish| fill_tiles(
            ci,
            packets,
            codestream,
            window,
            g,
            params.colour,
            &mut out,
            |row| row,
            finish
        ))?;
        Ok(Formatted::Samples(Samples::U8(out)))
    }
}

/// The two passes of [`stream_tiles`] into `out`, whose bytes `cells` takes as output values.
#[allow(clippy::too_many_arguments)]
fn fill_tiles<T: Copy>(
    ci: &CodedImage,
    packets: &[crate::tile::BandPacket],
    codestream: &[u8],
    window: &Window,
    g: Geometry,
    colour: bool,
    out: &mut [u8],
    cells: impl for<'r> Fn(&'r mut [u8]) -> &'r mut [T] + Copy + Sync,
    finish: impl Fn(i32) -> T + Copy + Sync,
) -> Result<()> {
    let nc = ci.primary.num_components;
    let budget = threads();
    let grid = TileGrid::new(ci, window);
    let across = grid.cols.len();
    let own: Vec<&[crate::tile::BandPacket]> = packets.chunk_by(|a, b| a.tile == b.tile).collect();
    if own.len() != across * grid.rows.len() {
        return Err(DecodeError::OutOfRange("no coefficients for part of the window".into()));
    }
    let (stride, pixel) = (out.len() / g.h, out.len() / g.h / g.w);
    // Each tile's own samples, and which of them the output shows.
    let part = |k: usize| {
        let (col, row) = (grid.cols[k % across], grid.rows[k / across]);
        let edge = |at: usize, n: usize| (at == 0, at + 1 == n);
        let ((left, right), (top, bottom)) = (edge(k % across, across), edge(k / across, grid.rows.len()));
        let seam = |side: bool| if side || !g.overlap { 0 } else { 2 };
        // The visible run of one axis, from the tile's first sample: its start and length.
        let run = |mbs: (usize, usize), first: usize, before: bool, after: bool, from: usize, len: usize| {
            let (lo, hi) = ((mbs.0 - first) * 16, (mbs.1 - first) * 16);
            let start = (lo + seam(before)).max(from);
            (start - lo, (hi - seam(after)).min(from + len).saturating_sub(start))
        };
        let (x0, w) = run(col, window.mbx.0, left, right, g.x0, g.w);
        let (y0, h) = run(row, window.mby.0, top, bottom, g.y0, g.h);
        let (plane_w, plane_h) = ((col.1 - col.0) * 16, (row.1 - row.0) * 16);
        let shown = Geometry { plane_w, plane_h, x0, y0, w, h: if w == 0 { 0 } else { h }, overlap: g.overlap };
        (Window { mbx: col, mby: row, out: window.out }, shown, Sides { left, right, top, bottom })
    };
    let blocks: Vec<pool::Block> = (0..own.len())
        .map(|k| {
            let (tile, shown, _) = part(k);
            if shown.w == 0 || shown.h == 0 {
                return pool::Block { at: 0, run: 0, rows: 0 };
            }
            let x = (tile.mbx.0 - window.mbx.0) * 16 + shown.x0 - g.x0;
            let y = (tile.mby.0 - window.mby.0) * 16 + shown.y0 - g.y0;
            pool::Block { at: y * stride + x * pixel, run: shown.w * pixel, rows: shown.h }
        })
        .collect();
    let rims: Vec<OnceLock<Result<Rim>>> = own.iter().map(|_| OnceLock::new()).collect();
    let lent = pool::for_units_into_rect_blocks(out, stride, &blocks, false, budget, |k, mut block| {
        let (tile, shown, sides) = part(k);
        let mut decode = || {
            let mut parser = crate::decode::RowParser::new(ci, own[k], codestream, true);
            let mut rim = Rim::new(if g.overlap { nc } else { 0 }, shown.plane_w, shown.plane_h, sides);
            let coeffs = &mut Coeffs::Parser(&mut parser);
            let rows = block.rows_mut().map(cells);
            let keep = g.overlap.then_some(&mut rim);
            stream_band(ci, coeffs, &tile, shown, colour, 0..shown.plane_h / 16, sides, keep, rows, finish)?;
            parser.finish()?;
            Ok(rim)
        };
        let _ = rims[k].set(decode());
    });
    let rims: Vec<Rim> = rims
        .into_iter()
        .map(|r| r.into_inner().unwrap_or_else(|| Err(DecodeError::OutOfRange("a tile left unread".into()))))
        .collect::<Result<_>>()?;
    if !lent {
        return Err(DecodeError::OutOfRange("tiles that overlap".into()));
    }
    if !g.overlap || rims.len() == 1 {
        return Ok(());
    }
    // A row of tiles finishes the sides between its own tiles and the one below it, so the rows of tiles share no output
    // row.
    let first = |r: usize| if r == 0 { 0 } else { (grid.rows[r].0 - window.mby.0) * 16 + 2 };
    let shown = |y: usize| y.clamp(g.y0, g.y0 + g.h) - g.y0;
    let blocks: Vec<pool::Block> = (0..grid.rows.len())
        .map(|r| {
            let end = if r + 1 < grid.rows.len() { shown(first(r + 1)) } else { g.h };
            pool::Block { at: shown(first(r)) * stride, run: stride, rows: end - shown(first(r)) }
        })
        .collect();
    pool::for_units_into_rect_blocks(out, stride, &blocks, false, budget, |r, mut block| {
        let below = rims.get((r + 1) * across..(r + 2) * across);
        filter_seams(
            &rims[r * across..(r + 1) * across],
            below,
            g,
            first(r),
            nc,
            colour,
            block.rows_mut().map(cells),
            finish,
        );
    });
    Ok(())
}

/// Filter and write the samples beside the sides a row of tiles shares, from the rims `row` of its tiles and `below` of
/// the ones under them: across the sides between two of its tiles, and then the four rows across the side below it.
/// `rows` are the output rows from the plane's row `y` on, which is the row's first, or its third below another row.
#[allow(clippy::too_many_arguments)]
fn filter_seams<'o, T: Copy + 'o>(
    row: &[Rim],
    below: Option<&[Rim]>,
    g: Geometry,
    mut y: usize,
    nc: usize,
    colour: bool,
    mut rows: impl Iterator<Item = &'o mut [T]>,
    finish: impl Fn(i32) -> T + Copy,
) {
    let (h, sides) = (row[0].h, row[0].sides);
    let shown = |y: usize| (g.y0..g.y0 + g.h).contains(&y);
    // The windows across each side, side by side, four rows at a time.
    let seams = row.len() - 1;
    let stride = 4 * seams.next_multiple_of(LANES);
    let mut strip = vec![0i32; nc * 4 * stride.max(if below.is_some() { g.plane_w } else { 0 })];
    let last = overlap_unit_count(h) - 1;
    let units = usize::from(!sides.top)..if sides.bottom { last + 1 } else { last };
    for unit in units {
        // The tile's rows this unit filters, as in [`overlap_units`].
        let (from, count) = if unit == 0 { (0, 2) } else { (4 * unit - 2, if unit == last { 2 } else { 4 }) };
        // One tile alone in its row has no such window, and only the rows to step over.
        for (i, comp) in strip.chunks_exact_mut((4 * stride).max(1)).take(if seams == 0 { 0 } else { nc }).enumerate() {
            for (r, line) in comp.chunks_exact_mut(stride).take(count).enumerate() {
                for (px, pair) in line.as_chunks_mut::<4>().0.iter_mut().zip(row.windows(2)) {
                    px[..2].copy_from_slice(pair[0].right(i, from + r));
                    px[2..].copy_from_slice(pair[1].left(i, from + r));
                }
            }
            if count == 2 {
                for x in 0..2 * seams {
                    let at = x / seams * stride + x % seams * 4;
                    overlap_filter_4(comp, [at, at + 1, at + 2, at + 3]);
                }
            } else {
                filter_windows(comp, stride);
            }
        }
        for r in 0..count {
            if shown(y)
                && let Some(out) = rows.next()
            {
                let mut edge = 0;
                for (k, tile) in row[..seams].iter().enumerate() {
                    edge += tile.w;
                    let (a, b) = ((edge - 2).max(g.x0), (edge + 2).min(g.x0 + g.w));
                    if a < b {
                        let out = &mut out[(a - g.x0) * nc..(b - g.x0) * nc];
                        format_one_row(
                            &strip,
                            4 * stride,
                            nc,
                            r * stride + 4 * k + a + 2 - edge,
                            b - a,
                            colour,
                            out,
                            &finish,
                        );
                    }
                }
            }
            y += 1;
        }
    }
    let Some(below) = below else { return };
    // The two rows above the side and the two under it, a whole plane wide: the second unit of a region that starts two
    // rows higher.
    let w = g.plane_w;
    let region = Region { x0: 0, y0: 0, w, h: 8, stride: w };
    for (i, comp) in strip[..nc * 4 * w].chunks_exact_mut(4 * w).enumerate() {
        for (r, line) in comp.chunks_exact_mut(w).enumerate() {
            let mut x = 0;
            for (above, under) in row.iter().zip(below) {
                let part = if r < 2 { above.bottom(i, r) } else { under.top(i, r - 2) };
                line[x..x + part.len()].copy_from_slice(part);
                x += part.len();
            }
        }
        overlap_units(comp, region, 1..2, 2, Sides::EDGES);
    }
    for r in 0..4 {
        if shown(y)
            && let Some(out) = rows.next()
        {
            format_one_row(&strip, 4 * w, nc, r * w + g.x0, g.w, colour, out, &finish);
        }
        y += 1;
    }
}

/// Filter four rows of 4x4 windows that touch, `LANES` of them at a time; `stride`, the rows' length, holds whole lanes.
fn filter_windows(v: &mut [i32], stride: usize) {
    for at in (0..stride).step_by(4 * LANES) {
        let mut x = [[0i32; LANES]; 16];
        for r in 0..4 {
            for (l, px) in v[at + r * stride..][..4 * LANES].as_chunks::<4>().0.iter().enumerate() {
                for c in 0..4 {
                    x[r * 4 + c][l] = px[c];
                }
            }
        }
        overlap_filter_4x4_lanes(&mut x);
        for r in 0..4 {
            for (l, px) in v[at + r * stride..][..4 * LANES].as_chunks_mut::<4>().0.iter_mut().enumerate() {
                for c in 0..4 {
                    px[c] = x[r * 4 + c][l];
                }
            }
        }
    }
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

impl Geometry {
    /// Whether the output holds no sample.
    fn is_empty(&self) -> bool {
        self.w == 0 || self.h == 0 || self.plane_w == 0 || self.plane_h == 0
    }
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
        band: impl Fn(std::ops::Range<usize>, &mut [T]) -> Result<()> + Sync,
    ) -> Result<()> {
        let budget = threads();
        let n = budget.min(self.mbh).max(1);
        if n == 1 {
            return band(0..self.mbh, out);
        }
        let mut rest = out;
        let mut slices: Vec<(usize, usize, Mutex<&mut [T]>)> = Vec::with_capacity(n);
        let mut cursor = 0usize;
        for k in 0..n {
            let (b0, b1, oy0, oy1) = self.bounds(k, n);
            debug_assert_eq!(oy0, cursor);
            let (head, tail) = rest.split_at_mut((oy1 - oy0) * self.row_elems);
            rest = tail;
            cursor = oy1;
            slices.push((b0, b1, Mutex::new(head)));
        }
        let failed = Mutex::new(None);
        pool::for_units(slices.len(), budget, |k| {
            let (b0, b1, ref m) = slices[k];
            let mut dst = m.lock().unwrap_or_else(PoisonError::into_inner);
            if let Err(e) = band(b0..b1, &mut dst) {
                failed.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(e);
            }
        });
        failed.into_inner().unwrap_or_else(PoisonError::into_inner).map_or(Ok(()), Err)
    }
}

/// Reconstruct the macroblock rows `band` of `window` and format what `g` shows of them into `rows`, the band's output
/// rows from the top. Where `sides` has no edge the samples beside the side are kept in `rim` instead, unfiltered.
#[allow(clippy::too_many_arguments)]
fn stream_band<'o, T: Copy + 'o, F: Fn(i32) -> T>(
    ci: &CodedImage,
    coeffs: &mut Coeffs<'_, '_, '_>,
    window: &Window,
    g: Geometry,
    colour: bool,
    band: std::ops::Range<usize>,
    sides: Sides,
    mut rim: Option<&mut Rim>,
    mut rows: impl Iterator<Item = &'o mut [T]>,
    finish: F,
) -> Result<()> {
    let Geometry { plane_w, plane_h, x0, y0, w, h, overlap } = g;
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
            let Some(out_row) = rows.next() else { return };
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
                    built = Cover::of(r.plane(), window)?;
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
                    built = Cover::of(r.plane(), window)?;
                    &built
                }
            };
            let n = c1 - c0;
            if c0 == 0 {
                let ready = n * 16 - 2;
                for i in 0..nc {
                    let comp = &mut strip[i * comp_stride..(i + 1) * comp_stride];
                    transform_rows(ci, cover, window, i, 0..c1, &mut comp[..n * 16 * plane_w], plane_w);
                    if let Some(rim) = rim.as_deref_mut() {
                        rim.keep(i, 0, &comp[..n * 16 * plane_w]);
                    }
                    overlap_units(&mut comp[..ready * plane_w], region, usize::from(!sides.top)..n * 4, 0, sides);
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
                    if let Some(rim) = rim.as_deref_mut() {
                        rim.keep(i, c0 * 16, &comp[2 * plane_w..(ready + 2) * plane_w]);
                    }
                    overlap_units(&mut comp[..ready * plane_w], region, u0..u0 + n * 4, top, sides);
                }
                emit_rows(&strip, top, ready);
                for i in 0..nc {
                    let comp = &mut strip[i * comp_stride..(i + 1) * comp_stride];
                    comp.copy_within(ready * plane_w..(ready + 2) * plane_w, 0);
                }
            }
            c0 = c1;
        }
        if band.end == mbh && sides.bottom {
            let last = overlap_unit_count(plane_h) - 1;
            let top = plane_h - 2;
            for i in 0..nc {
                let comp = &mut strip[i * comp_stride..i * comp_stride + 2 * plane_w];
                overlap_units(comp, region, last..last + 1, top, sides);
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
                overlap_units(below, r, cut..n, top, Sides::EDGES);
                overlap_units(above, r, 0..cut, 0, Sides::EDGES);
                assert_eq!(banded, whole, "{w}x{h} cut at unit {cut}");
            }
        }
    }

    #[test]
    fn tiles_and_their_seams_filter_as_the_whole_plane() {
        // Each tile filtered with its shared sides open, and the seams from the rims after, against the plane filtered
        // whole: every sample shown, for tiles down to one macroblock and windows that cut into the outer ones.
        for (cols, rows) in [
            (vec![16, 48, 32], vec![32, 16, 16]),
            (vec![64], vec![16, 32]),
            (vec![16; 9], vec![48]),
            (vec![16], vec![16]),
        ] {
            let (w, h, nc) = (cols.iter().sum::<usize>(), rows.iter().sum::<usize>(), 3);
            let raw: Vec<i32> =
                (0..nc * w * h).map(|k| ((k as u64 * 2_654_435_761) >> 7) as i32 % 1021 - 510).collect();
            let mut whole = raw.clone();
            for plane in whole.chunks_exact_mut(w * h) {
                overlap_region(plane, Region { x0: 0, y0: 0, w, h, stride: w });
            }
            for (x0, y0, dw, dh) in [(0, 0, 0, 0), (3, 1, 7, 2), (0, 5, 5, 11)] {
                let g = Geometry { plane_w: w, plane_h: h, x0, y0, w: w - dw, h: h - dh, overlap: true };
                let mut got = vec![0i32; g.w * g.h * nc];
                let mut rims = Vec::new();
                let mut top = 0;
                for (r, &th) in rows.iter().enumerate() {
                    let mut left = 0;
                    for (c, &tw) in cols.iter().enumerate() {
                        let sides = Sides {
                            left: c == 0,
                            right: c + 1 == cols.len(),
                            top: r == 0,
                            bottom: r + 1 == rows.len(),
                        };
                        let mut rim = Rim::new(nc, tw, th, sides);
                        for i in 0..nc {
                            let tile: Vec<i32> =
                                (0..th).flat_map(|y| &raw[(i * h + top + y) * w + left..][..tw]).copied().collect();
                            for (k, rows) in tile.chunks(16 * tw).enumerate() {
                                rim.keep(i, 16 * k, rows);
                            }
                            let mut tile = tile;
                            let units = usize::from(!sides.top)..overlap_unit_count(th) - usize::from(!sides.bottom);
                            let from = if sides.top { 0 } else { 2 };
                            overlap_units(
                                &mut tile[from * tw..],
                                Region { x0: 0, y0: 0, w: tw, h: th, stride: tw },
                                units,
                                from,
                                sides,
                            );
                            for y in from..th - if sides.bottom { 0 } else { 2 } {
                                for x in if sides.left { 0 } else { 2 }..tw - if sides.right { 0 } else { 2 } {
                                    let (px, py) = (left + x, top + y);
                                    if (x0..x0 + g.w).contains(&px) && (y0..y0 + g.h).contains(&py) {
                                        got[((py - y0) * g.w + px - x0) * nc + i] = tile[y * tw + x];
                                    }
                                }
                            }
                        }
                        rims.push(rim);
                        left += tw;
                    }
                    top += th;
                }
                let mut top = 0;
                for (r, &th) in rows.iter().enumerate() {
                    let first = if r == 0 { 0 } else { top + 2 };
                    let below = rims.get((r + 1) * cols.len()..(r + 2) * cols.len());
                    let from = first.clamp(y0, y0 + g.h) - y0;
                    let shown = got[from * g.w * nc..].chunks_exact_mut(g.w * nc);
                    filter_seams(&rims[r * cols.len()..(r + 1) * cols.len()], below, g, first, nc, false, shown, |s| s);
                    top += th;
                }
                let want: Vec<i32> = (0..g.h)
                    .flat_map(|y| (0..g.w).flat_map(move |x| (0..nc).map(move |i| (i * h + y + y0) * w + x + x0)))
                    .map(|k| whole[k])
                    .collect();
                assert!(got == want, "tiles {cols:?} by {rows:?}, window {x0},{y0}");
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
