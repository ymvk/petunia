// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Reconstruction and formatting together, a few macroblock rows at a time.
//!
//! [`stream_window`] and [`reconstruct_and_format_window`] cut a window into
//! bands of macroblock rows, and [`stream_tiles`] into its tiles, whose seams
//! it filters once the tiles on both sides are there. Each band is transformed,
//! filtered and written out before the next, so its samples are still in cache.

x86_v3_items! {
use std::sync::{Mutex, OnceLock, PoisonError};

use petunia_kernels::pool;

use crate::decode::CoeffPlane;
use crate::error::{DecodeError, Result};
use crate::header::{CodedImage, InternalClrFmt, OutputBitDepth, OverlapMode};
use crate::output::{Formatted, Samples, threads};
use crate::pixel_format::{FormatParams, format_one_row, format_window, widen5, widen10, with_finish_u8, with_finish_u16};
use crate::reconstruct::{
    Cover, LANES, Region, Sides, Window, overlap_unit_count, overlap_units, reconstruct_window, transform_mb_row_bottom2,
    transform_rows,
};
use crate::transform::{overlap_filter_4, overlap_filter_4x4_lanes};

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

#[cfg(test)]
mod tests;
}
