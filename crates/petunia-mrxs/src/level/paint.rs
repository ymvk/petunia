// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Painting one placement, its samples cut from a decoded source image, into
//! the rows of a read.

use petunia_core::Array;

use super::Placement;

/// Paint placement `p`, cropped to its slot and to the read `rect`, from its
/// decoded source image `src` into `canvas_rows`, the canvas rows of a job
/// whose top-left is `origin` on the canvas. It samples only its own cut,
/// except across or down where `crosses` lets it sample the rest of `src`.
pub(super) fn paint(
    p: &Placement,
    src: &Array,
    rect: (i64, i64, i64, i64),
    origin: (i64, i64),
    crosses: (bool, bool),
    canvas_rows: &mut [&mut [u8]],
    scratch: &mut Scratch,
) {
    let (region_x0, region_y0, region_x1, region_y1) = rect;
    let (src_x, src_y) = (u32::from(p.src_x), u32::from(p.src_y));
    let (src_width, src_height) = (u32::from(p.src_width), u32::from(p.src_height));
    // The source columns and rows the placement may sample, from the first to
    // past the last.
    let (lo_x, hi_x) = if crosses.0 { (0, src.width()) } else { (src_x, src_x + src_width) };
    let (lo_y, hi_y) = if crosses.1 { (0, src.height()) } else { (src_y, src_y + src_height) };
    let tile_x0 = i64::from(p.pos_x);
    let tile_y0 = i64::from(p.pos_y);
    let tile_x1 = tile_x0 + i64::from(p.dst_width);
    let tile_y1 = tile_y0 + i64::from(p.dst_height);
    let ix0 = region_x0.max(tile_x0);
    let iy0 = region_y0.max(tile_y0);
    let ix1 = region_x1.min(tile_x1);
    let iy1 = region_y1.min(tile_y1);
    if ix1 <= ix0 || iy1 <= iy0 {
        return;
    }
    let src_stride = src.width() as usize * 3;
    let dst_top = (iy0 - region_y0 - origin.1) as usize;
    let dst_left = (ix0 - region_x0 - origin.0) as usize;
    let copy_w = (ix1 - ix0) as usize;
    let copy_h = (iy1 - iy0) as usize;

    // Paste the source sub-tile at native 1:1 scale. MIRAX camera
    // frames OVERLAP by OVERLAP_X/OVERLAP_Y px, so a boundary
    // sub-tile's `dst_width`/`dst_height` (the camera-to-camera
    // spacing it owns in level space) is *smaller* than its decoded
    // `src_width`/`src_height` by that overlap. We CROP - keep the
    // source's leading dst-many pixels and drop the redundant
    // overlap tail, which the next camera's tile covers, so the
    // later right/lower tile wins the shared pixels.
    //
    // Do NOT scale the full source into the smaller slot instead:
    // that compresses every boundary tile by the overlap fraction
    // and produces periodic squished bands across the slide.
    //
    // Where a slot is *wider* or *taller* than its source, the tail
    // repeats the source's edge pixel rather than keeping the
    // background.
    //
    // This is not the rare case the code used to assume. `dst_width`
    // is `round(next_camera_pos) - round(this_camera_pos)` while
    // `src_width` is a round-formula partition of the decoded frame:
    // two correct roundings of different quantities, which may
    // disagree by a pixel. At level 0 a pixel out of 338 is nothing
    // and the two never diverge - measured 0% of placements down to a
    // 21 px tile. But MIRAX pyramids shrink the *tile* rather than the
    // grid, so the coarsest levels have a 3x2 px tile, where one pixel
    // is a third of it: 12.5-18.5% of placements at that size, which
    // painted a white lattice across every coarse-level read. It was
    // invisible in the viewer, which never asks for those levels, and
    // plain in the fixture thumbnails, which are built from exactly
    // the level it ruins.
    //
    // Clamp-to-edge rather than scaling: the shortfall is a pixel, and
    // repeating an edge sample cannot invent structure the way
    // resampling a 3 px tile into a 4 px slot would. Where the placement
    // may sample past its cut, the trailing pixels come from the image
    // beyond it, and only the image's own edge repeats.
    let dst_within_x_start = (ix0 - tile_x0) as u32;
    let dst_within_y_start = (iy0 - tile_y0) as u32;
    // A placement with no source at all has nothing to clamp to.
    if src_width == 0 || src_height == 0 {
        return;
    }
    // Below the base level the true position falls between pixels, so the
    // source is sampled there: each pixel weighs the two source pixels
    // nearest it on each shifted axis by distance, which lands the tile where
    // the camera put it rather than up to a pixel off. Its slot keeps
    // the bounds above, and the source's edge repeats past what it may
    // sample, as the copy below repeats it. The base level's positions are
    // whole pixels.
    if p.shift_x != 0 || p.shift_y != 0 {
        let cut = Cut {
            at: (i64::from(src_x) + (ix0 - tile_x0), i64::from(src_y) + (iy0 - tile_y0)),
            size: (copy_w, copy_h),
            dst: (dst_left, dst_top),
            within: (i64::from(lo_x), i64::from(lo_y), i64::from(hi_x), i64::from(hi_y)),
        };
        match (p.shift_x, p.shift_y) {
            (0, y) => paint_shifted(src, cut, STILL, linear(y), canvas_rows, scratch),
            (x, 0) => paint_shifted(src, cut, linear(x), STILL, canvas_rows, scratch),
            (x, y) => paint_shifted(src, cut, linear(x), linear(y), canvas_rows, scratch),
        }
        return;
    }
    // Clamp the *start* into the source, not just the extent.
    //
    // This is what makes a sub-region read agree with a whole-level
    // read. The slot a placement owns can be wider or taller than its
    // decoded source by a pixel (see the rounding note above), and
    // those trailing pixels are painted by repeating the source's edge.
    // Computing availability as `src_width - dst_within_x_start` and
    // bailing when it hits zero made that repeat conditional on *where
    // the read started*: a whole-level read reaches the trailing column
    // with `dst_within_x_start = 0` and repeats correctly, while a
    // sub-rect whose left edge lands exactly on that column arrives
    // with `dst_within_x_start == src_width`, took the `continue`, and
    // left the background fill showing through.
    //
    // So the same pixel came back as tissue or as white depending on
    // the rectangle it was requested in - a seam that only appears once
    // something reads the level in pieces. `tiles_scaled` does, which
    // is why `scaled_tiles_are_seam_free` caught it on the coarse
    // levels where slot and source actually diverge.
    let (reach_w, reach_h) = (hi_x - src_x, hi_y - src_y);
    let src_col_start = dst_within_x_start.min(reach_w - 1);
    let src_row_start = dst_within_y_start.min(reach_h - 1);
    let avail_w = (reach_w - src_col_start) as usize;
    let avail_h = (reach_h - src_row_start) as usize;
    // Both are >= 1 by construction now, and `copy_w` / `copy_h` are
    // >= 1 from the intersection test above, so the `min`s cannot be 0.
    let cols = copy_w.min(avail_w);
    let rows = copy_h.min(avail_h);
    for row in 0..copy_h {
        // Rows past the source repeat its last row.
        let src_row = src_y + src_row_start + row.min(rows - 1) as u32;
        let out = &mut *canvas_rows[dst_top + row];
        let src_off =
            src_row as usize * src_stride + (src_x + src_col_start) as usize * 3;
        let dst_off = dst_left * 3;
        out[dst_off..dst_off + cols * 3]
            .copy_from_slice(&src.as_slice()[src_off..src_off + cols * 3]);
        // Columns past the source repeat its last column.
        if copy_w > cols {
            let s = src.as_slice();
            let base = src_off + (cols - 1) * 3;
            let last = [s[base], s[base + 1], s[base + 2]];
            for k in cols..copy_w {
                out[dst_off + k * 3..dst_off + k * 3 + 3].copy_from_slice(&last);
            }
        }
    }
}

/// Buffers [`paint_shifted`] reuses from one placement to the next.
#[derive(Default)]
pub(super) struct Scratch {
    /// One source row's span, its columns clamped to the source's cut.
    span: Vec<u8>,
    /// The last few source rows filtered across, one per vertical tap.
    rows: Vec<u16>,
    /// One output row, before its padding is dropped.
    out: Vec<u8>,
}

/// The part of a source a placement paints. It paints `size` pixels whose
/// unshifted samples start at source column and row `at` onto the canvas at
/// `dst`, sampling only the source's cut `within` (`x0`, `y0`, `x1`, `y1`).
#[derive(Clone, Copy)]
struct Cut {
    at: (i64, i64),
    size: (usize, usize),
    dst: (usize, usize),
    within: (i64, i64, i64, i64),
}

/// The taps that sample a source a fraction of a pixel off each pixel. They
/// hold the first tap's offset from that pixel and weights summing to 128.
#[derive(Clone, Copy)]
pub(super) struct Taps<const N: usize> {
    pub(super) first: i64,
    pub(super) w: [u8; N],
}

/// One tap, for an axis the source already sits whole pixels on.
const STILL: Taps<1> = Taps { first: 0, w: [128] };

/// The two taps that sample a source `shift` 128ths of a pixel before each
/// pixel, `shift` within a pixel either way. They are the source pixels either
/// side of the sampled point, weighed by how near it they are.
pub(super) fn linear(shift: i8) -> Taps<2> {
    let s = -i16::from(shift);
    let first = if s < 0 { -1 } else { 0 };
    let t = s - first * 128;
    Taps { first: i64::from(first), w: [(128 - t) as u8, t as u8] }
}

/// Paint `cut` of `src` sampled through taps `x` across and `y` down.
fn paint_shifted<const X: usize, const Y: usize>(
    src: &Array,
    cut: Cut,
    x: Taps<X>,
    y: Taps<Y>,
    canvas_rows: &mut [&mut [u8]],
    scratch: &mut Scratch,
) {
    let pixels = src.as_slice();
    let stride = src.width() as usize * 3;
    let (x0, y0, x1, y1) = cut.within;
    let (cols, rows) = cut.size;
    let line = cols * 3;
    // Rows are filtered whole vectors at a time, so a slot a few pixels wide
    // runs no scalar remainder. The padding's samples are dropped, so they may
    // come from anywhere in the row; the samples kept come from the cut.
    let padded = line.next_multiple_of(16);
    let span = padded.div_ceil(3) + X - 1;
    let (first_col, first_row) = (cut.at.0 + x.first, cut.at.1 + y.first);
    let inside_cut = first_col >= x0 && first_col + (cols + X - 1) as i64 <= x1;
    let inside_row = first_col + span as i64 <= i64::from(src.width());
    let Scratch { span: buf, rows: ring, out } = scratch;
    ring.clear();
    ring.resize(Y * padded, 0);
    out.clear();
    out.resize(padded, 0);
    for r in 0..rows + Y - 1 {
        let v = (first_row + r as i64).clamp(y0, y1 - 1) as usize;
        let row = &pixels[v * stride..(v + 1) * stride];
        let lane: &[u8] = if inside_cut && inside_row {
            &row[first_col as usize * 3..(first_col as usize + span) * 3]
        } else {
            // Columns before the cut repeat its first, columns past it its
            // last, and the ones between are copied in one piece.
            let before = (x0 - first_col).clamp(0, span as i64) as usize;
            let past = (first_col + span as i64 - x1).clamp(0, (span - before) as i64) as usize;
            let from = first_col.clamp(x0, x1) as usize * 3;
            buf.clear();
            for _ in 0..before {
                buf.extend_from_slice(&row[x0 as usize * 3..x0 as usize * 3 + 3]);
            }
            buf.extend_from_slice(&row[from..from + (span - before - past) * 3]);
            for _ in 0..past {
                buf.extend_from_slice(&row[x1 as usize * 3 - 3..x1 as usize * 3]);
            }
            buf
        };
        across(lane, x, &mut ring[(r % Y) * padded..(r % Y + 1) * padded]);
        if let Some(out_row) = (r + 1).checked_sub(Y) {
            let taps: [&[u16]; Y] = std::array::from_fn(|k| {
                let slot = (out_row + k) % Y;
                &ring[slot * padded..(slot + 1) * padded]
            });
            let at = cut.dst.0 * 3;
            let dst = &mut canvas_rows[cut.dst.1 + out_row][at..at + line];
            if line >= 16 {
                down(&taps, y, dst);
            } else {
                down(&taps, y, out);
                dst.copy_from_slice(&out[..line]);
            }
        }
    }
}

/// Filter one row across. Each of `out`'s samples is the weighted sum of `N`
/// samples of `lane` a pixel apart, starting at its own. The weights sum to
/// 128, so the sum fits 16 bits.
fn across<const N: usize>(lane: &[u8], taps: Taps<N>, out: &mut [u16]) {
    let line = out.len();
    let lanes: [&[u8]; N] = std::array::from_fn(|k| &lane[k * 3..k * 3 + line]);
    for (i, o) in out.iter_mut().enumerate() {
        let mut sum = 0;
        for (lane, &w) in lanes.iter().zip(&taps.w) {
            sum += u16::from(lane[i]) * u16::from(w);
        }
        *o = sum;
    }
}

/// Filter `N` rows filtered [`across`] down into `out`, at least 16 samples,
/// rounding off both passes' scale of 128.
///
/// Runs 16 samples at a time, the last 16 ending at `out`'s end, so a row of
/// any width is written whole vectors at a time without a scalar remainder.
fn down<const N: usize>(rows: &[&[u16]; N], taps: Taps<N>, out: &mut [u8]) {
    let n = out.len();
    let mut at = 0;
    loop {
        let at_ = at.min(n - 16);
        let rows: [&[u16; 16]; N] = std::array::from_fn(|k| rows[k][at_..at_ + 16].try_into().unwrap());
        let block: &mut [u8; 16] = (&mut out[at_..at_ + 16]).try_into().unwrap();
        for (i, o) in block.iter_mut().enumerate() {
            let mut sum = 1 << 13;
            for (row, &w) in rows.iter().zip(&taps.w) {
                sum += u32::from(w) * u32::from(row[i]);
            }
            // At most 255 * 128 * 128 plus the rounding, under 256 << 14.
            *o = (sum >> 14) as u8;
        }
        if at_ + 16 == n {
            break;
        }
        at += 16;
    }
}
