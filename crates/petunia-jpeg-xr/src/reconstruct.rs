// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Sample reconstruction (9.9), the inverse transform and the overlap filters
//! over a plane of samples. `pixel_format` turns the samples into output values
//! (9.10), and `stream` runs both a few macroblock rows at a time.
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
use crate::header::{CodedImage, InternalClrFmt, OverlapMode};
use crate::output::threads;
use crate::transform::{
    Lanes, ipct_4x4, ipct_4x4_lanes, overlap_filter_4, overlap_filter_4x4, overlap_filter_4x4_lanes,
};

pub use crate::pixel_format::{format_output, format_window};
pub(crate) use crate::stream::{CHUNK_MBS, reconstruct_and_format_window, stream_tiles, stream_window};

/// Overlap windows filtered side by side ([`overlap_filter_4x4_lanes`]).
///
/// Sixteen on aarch64. With eight, a build there in several codegen units,
/// the default release profile, left the filter as scalar code, and it took
/// half again as long as in one unit, where eight are vectorised; sixteen are
/// vectorised in both. On x86-64 eight are vectorised in both builds, and run
/// faster than sixteen.
pub(crate) const LANES: usize = if cfg!(target_arch = "aarch64") { 16 } else { 8 };

pub use crate::output::{Rect, Samples, with_threads};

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
    pub(crate) mbx: (usize, usize),
    pub(crate) mby: (usize, usize),
    /// The output pixels, in the coded image's coordinates.
    pub(crate) out: Rect,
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
pub(crate) struct Region {
    pub(crate) x0: usize,
    pub(crate) y0: usize,
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) stride: usize,
}

/// Apply an overlap post-filter across one region (9.9.8).
///
/// The 4x4 windows sit on the *corners* of the block grid (each point where
/// four blocks meet) which puts them at stride 4 starting from offset 2. Where
/// a window would fall outside the region, the four-tap one-dimensional filter
/// takes over along the edge, and the 2x2 corner patches are filtered as if
/// they were a four-sample run.
pub(crate) fn overlap_region(v: &mut [i32], r: Region) {
    overlap_units(v, r, 0..overlap_unit_count(r.h), 0, Sides::EDGES);
}

/// How many units [`overlap_units`] cuts a region `h` rows tall into, which
/// is its top two rows, each run of four rows below them, and its bottom two.
pub(crate) fn overlap_unit_count(h: usize) -> usize {
    h / 4 + 1
}

/// Which sides of a region are edges of the plane the filter runs over, where the four-tap filters take the outermost
/// samples. On another side a neighbour goes on, and the two samples beside it are left as they are, for
/// [`filter_seams`] to filter with the neighbour's.
#[derive(Clone, Copy)]
pub(crate) struct Sides {
    pub(crate) left: bool,
    pub(crate) right: bool,
    pub(crate) top: bool,
    pub(crate) bottom: bool,
}

impl Sides {
    pub(crate) const EDGES: Self = Self { left: true, right: true, top: true, bottom: true };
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
pub(crate) fn overlap_units(v: &mut [i32], r: Region, units: std::ops::Range<usize>, top: usize, sides: Sides) {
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
pub(crate) struct Cover<'a> {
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
    pub(crate) fn of(plane: &'a CoeffPlane, window: &Window) -> Result<Self> {
        let holds = |at: usize, n: usize, (lo, hi): (usize, usize)| at <= lo && hi <= at + n;
        if !holds(plane.mb_x0, plane.mb_width, window.mbx) || !holds(plane.mb_y0, plane.mb_height, window.mby) {
            return Err(DecodeError::OutOfRange("no coefficients for part of the window".into()));
        }
        Ok(Self { one: Some(plane), xs: Vec::new(), ys: Vec::new(), cells: Vec::new() })
    }

    /// The cover `planes` make, checked to hold every macroblock of `window`.
    pub(crate) fn new(planes: &'a [CoeffPlane], window: &Window) -> Result<Self> {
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
pub(crate) fn transform_mb_row_bottom2(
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
pub(crate) fn transform_rows(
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

#[cfg(test)]
mod tests;
}
