// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Where the placements of a level lie, from its index entries and the camera
//! positions of the slide.

use super::*;

/// What cuts one level's stored images into placements, from the level's
/// geometry and the slide's camera positions.
pub(super) struct Placer<'a> {
    pub(super) pyramid: &'a Pyramid,
    level: &'a PyramidLevel,
    positions: Option<&'a PositionBuffer>,
    image_w0: u32,
    image_h0: u32,
    /// Where each placement's cut starts across and down its stored image,
    /// and one more for the end. The round formula makes adjacent cuts within
    /// one image butt-edge and cover it without gap or overlap.
    x_breaks: Vec<u32>,
    y_breaks: Vec<u32>,
    /// Step in level-0 sub-tile coords (xx) between adjacent placements,
    /// `image_concat / tiles_per_image`, since a stored image starts at every
    /// `image_concat`-th sub-tile and is cut into `tiles_per_image` placements
    /// across. It comes to one of two values.
    ///   - `divisions` where an image spans several camera frames and is cut
    ///     per frame (`image_concat > divisions` on the sub-tile path);
    ///   - `image_concat` where an image is placed whole, which is every
    ///     level of a regular grid and the levels below `divisions` otherwise.
    xx_step: u32,
}

impl<'a> Placer<'a> {
    pub(super) fn new(
        pyramid: &'a Pyramid,
        level: &'a PyramidLevel,
        image_w0: u32,
        image_h0: u32,
        positions: Option<&'a PositionBuffer>,
    ) -> Placer<'a> {
        let tiles_per_image = level.tiles_per_image.max(1);
        let breaks = |size: f64, bound: u32| {
            (0..=tiles_per_image).map(|i| ((i as f64) * size).round() as u32).map(|p| p.min(bound)).collect()
        };
        Placer {
            pyramid,
            level,
            positions,
            image_w0,
            image_h0,
            x_breaks: breaks(level.tile_w, level.image_width),
            y_breaks: breaks(level.tile_h, level.image_height),
            xx_step: (level.image_concat.max(1) / tiles_per_image).max(1),
        }
    }

    /// Hand `emit` each placement `entry`'s stored image paints, with its row
    /// and column in the image's cut, row by row.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] as [`Placement::new`].
    pub(super) fn place(&self, entry: &HierEntry, mut emit: impl FnMut(u32, u32, Placement)) -> Result<()> {
        let (pyramid, level, positions) = (self.pyramid, self.level, self.positions);
        let (image_w0, image_h0) = (self.image_w0, self.image_h0);
        let (x_breaks, y_breaks, xx_step) = (&self.x_breaks, &self.y_breaks, self.xx_step);
        let images_x = pyramid.images_across;
        let images_y = pyramid.images_down;
        let divisions = pyramid.image_divisions;
        let cameras_x = images_x / divisions.max(1);
        let cameras_y = images_y / divisions.max(1);
        let image_concat_f = (level.image_concat.max(1)) as f64;
        let tiles_per_image = level.tiles_per_image.max(1);
        let image_w0_f = image_w0 as f64;
        let image_h0_f = image_h0 as f64;

        if images_x == 0 {
            return Ok(());
        }
        let x = entry.image % images_x;
        let y = entry.image / images_x;
        if y >= images_y {
            return Ok(());
        }
        // At a concat level, only every `image_concat`-th camera frame
        // starts a tile. Non-multiples are malformed; skip them.
        if level.image_concat > 1 && (!x.is_multiple_of(level.image_concat) || !y.is_multiple_of(level.image_concat)) {
            return Ok(());
        }
        for yi in 0..tiles_per_image {
            let yy = y + yi * divisions;
            if yy >= images_y {
                break;
            }
            let src_y = y_breaks[yi as usize];
            let src_h = y_breaks[yi as usize + 1].saturating_sub(src_y);
            if src_h == 0 {
                continue;
            }
            for xi in 0..tiles_per_image {
                let xx = x + xi * divisions;
                if xx >= images_x {
                    break;
                }
                let src_x = x_breaks[xi as usize];
                let src_w = x_breaks[xi as usize + 1].saturating_sub(src_x);
                if src_w == 0 {
                    continue;
                }
                let xp = xx / divisions;
                let yp = yy / divisions;
                let cp = (yp as usize) * (cameras_x as usize) + xp as usize;

                let (cam_x, cam_y) = match camera_position(
                    positions, cp, xp, yp, image_w0, image_h0, divisions, cameras_x,
                ) {
                    Some(p) => p,
                    None => continue,
                };

                let sub_col = xx - xp * divisions;
                let sub_row = yy - yp * divisions;
                let this_pos_x_f = (cam_x + image_w0_f * sub_col as f64) / image_concat_f;
                let this_pos_y_f = (cam_y + image_h0_f * sub_row as f64) / image_concat_f;

                // Camera-aligned dst width: distance to the next
                // placement's level-pixel position. For Option B,
                // each tile owns the level-pixel slot from this
                // camera's position to the next camera's position;
                // any source pixels past that boundary belong to
                // the next camera's tile and get clipped here.
                let next_pos_x_f = next_x_position(
                    positions, xx, xx_step, divisions, cameras_x, yp, image_w0_f,
                    image_h0, image_concat_f, this_pos_x_f, src_w,
                );
                let next_pos_y_f = next_y_position(
                    positions, yy, xx_step, divisions, cameras_x, cameras_y, xp,
                    image_w0, image_h0_f, image_concat_f, this_pos_y_f, src_h,
                );

                let pos_x = this_pos_x_f.round() as i64;
                let pos_y = this_pos_y_f.round() as i64;
                let dst_w_i = (next_pos_x_f.round() as i64 - pos_x).max(1);
                let dst_h_i = (next_pos_y_f.round() as i64 - pos_y).max(1);
                let dst_w = dst_w_i as u32;
                let dst_h = dst_h_i as u32;
                // The true position's distance past the rounded one, less the
                // true cut's distance past its rounded start. A cut a fraction
                // of a pixel wide starts between source pixels, so a slot that
                // starts at its rounded start would show the source up to half
                // a pixel off. Each rounding stays within half a pixel, so the
                // two stay within one. A level that divides no positions has
                // neither.
                let shift = |at: f64, rounded: i64, cut: f64, start: u32| {
                    (((at - rounded as f64) - (cut - f64::from(start))) * 128.0).round().clamp(-128.0, 127.0) as i8
                };
                let shift = if level.image_concat > 1 {
                    (
                        shift(this_pos_x_f, pos_x, f64::from(xi) * level.tile_w, src_x),
                        shift(this_pos_y_f, pos_y, f64::from(yi) * level.tile_h, src_y),
                    )
                } else {
                    (0, 0)
                };

                emit(yi, xi, Placement::new(entry, (pos_x, pos_y), shift, (src_x, src_y, src_w, src_h), (dst_w, dst_h))?);
            }
        }
        Ok(())
    }

    /// The level rows the slots of each of the first `bands` bands lie
    /// within, from the first to past the last, or an empty span for a band
    /// with no camera, and whether a placement may sample past its cut,
    /// across and down. One pass over the camera rows finds both.
    ///
    /// Band `b` holds the entries whose image starts in camera row `b`. Its
    /// placements sit in camera rows `b` to `b + tiles_per_image - 1`, at a
    /// camera's position down to a frame below it, and each slot ends where
    /// the next placement down starts, at most a few camera rows further, or
    /// a cut's height on. Each camera row's highest and lowest camera bound
    /// all of that, rounded outwards.
    ///
    /// A placement samples past its cut on an axis where the level cuts its
    /// images per camera frame and the frames overlap by under a pixel at its
    /// scale. A cut's neighbour in its image is the next frame, which the
    /// camera put the frames' overlap further on. Past the cut's edge, that
    /// neighbour is then nearer what belongs there than a repeat of the edge a
    /// pixel back, as long as the overlap stays under a pixel, which it does a
    /// few levels below the frame's own. Higher up, the edge repeats. The
    /// overlap is the frame's size less the mean step between recorded
    /// cameras. Each camera row's first and last recorded camera lie as many
    /// steps apart as their columns, whichever cameras between took nothing,
    /// and likewise down each column. A slide without positions lays its
    /// frames edge to edge.
    pub(super) fn survey(&self, bands: u32) -> (Vec<(i64, i64)>, (bool, bool)) {
        let pyramid = self.pyramid;
        let divisions = pyramid.image_divisions.max(1);
        let cameras_x = pyramid.images_across / divisions;
        let tiles = self.level.tiles_per_image.max(1);
        let beyond = tiles - 1 + self.xx_step.div_ceil(divisions);
        let rows = bands + beyond;
        let cols = cameras_x.max(pyramid.images_across.div_ceil(divisions));
        // Each camera row's highest and lowest camera, in level-0 pixels.
        let mut extent = vec![(f64::INFINITY, f64::NEG_INFINITY); rows as usize];
        // How far apart the first and last recorded camera of each row lie,
        // and how many steps, summed over the rows; and down each column, the
        // row and position of its first recorded camera and its last so far.
        // The first and last recorded camera of a run, each as its index
        // along the run and its position.
        type Ends = ((u32, i32), (u32, i32));
        let (mut across, mut down) = ((0i64, 0i64), (0i64, 0i64));
        let mut columns: Vec<Option<Ends>> = vec![None; cameras_x as usize];
        for (yp, (top, bottom)) in extent.iter_mut().enumerate() {
            let yp = yp as u32;
            // The cameras the position records hold, read as they are: a
            // (0, 0) away from the origin is a camera that took nothing. The
            // rest as `camera_position` places them.
            let row = yp as usize * cameras_x as usize;
            let held = self.positions.and_then(|buf| buf.positions.get(row..)).map_or(&[][..], |rest| {
                &rest[..rest.len().min(cols as usize)]
            });
            let (mut lo, mut hi) = (i32::MAX, i32::MIN);
            let mut ends: Option<Ends> = None;
            for (xp, p) in held.iter().enumerate() {
                if p.x != 0 || p.y != 0 || (xp == 0 && yp == 0) {
                    lo = lo.min(p.y);
                    hi = hi.max(p.y);
                    // A camera past the grid's last column is the next row's
                    // first, so it spans neither this row nor a column.
                    if let Some(column) = columns.get_mut(xp) {
                        let here = (xp as u32, p.x);
                        ends = Some((ends.map_or(here, |e| e.0), here));
                        let here = (yp, p.y);
                        *column = Some((column.map_or(here, |e| e.0), here));
                    }
                }
            }
            if lo <= hi {
                *top = top.min(f64::from(lo));
                *bottom = bottom.max(f64::from(hi));
            }
            if let Some(((a, xa), (b, xb))) = ends {
                across.0 += i64::from(xb) - i64::from(xa);
                across.1 += i64::from(b - a);
            }
            for xp in held.len() as u32..cols {
                let cp = (yp as usize) * (cameras_x as usize) + xp as usize;
                let at = camera_position(
                    self.positions, cp, xp, yp, self.image_w0, self.image_h0, pyramid.image_divisions, cameras_x,
                );
                if let Some((_, y)) = at {
                    *top = top.min(y);
                    *bottom = bottom.max(y);
                }
            }
        }
        for ((a, ya), (b, yb)) in columns.into_iter().flatten() {
            down.0 += i64::from(yb) - i64::from(ya);
            down.1 += i64::from(b - a);
        }
        let concat = f64::from(self.level.image_concat.max(1));
        let frame = (f64::from(self.image_w0) * f64::from(divisions), f64::from(self.image_h0) * f64::from(divisions));
        let reach = (0..bands as usize)
            .map(|b| {
                let top = extent[b..b + tiles as usize].iter().map(|e| e.0).fold(f64::INFINITY, f64::min);
                let bottom = extent[b..=b + beyond as usize].iter().map(|e| e.1).fold(f64::NEG_INFINITY, f64::max);
                if top.is_finite() {
                    let first = (top / concat).floor() as i64 - 2;
                    let past = ((bottom + frame.1) / concat).ceil() as i64 + i64::from(self.level.image_height) + 2;
                    (first, past)
                } else {
                    (0, 0)
                }
            })
            .collect();
        // Where the images are placed whole, their cut is all there is.
        let cut = tiles > 1;
        let crosses = |(span, steps): (i64, i64), frame: f64| {
            let overlap = if steps == 0 { 0.0 } else { frame - span as f64 / steps as f64 };
            cut && (overlap / concat).abs() < 1.0
        };
        (reach, (crosses(across, frame.0), crosses(down, frame.1)))
    }
}

/// Look up a camera's position record.
///
/// A (0, 0) coordinate recorded for any camera other than the one at the origin
/// marks an inactive ("ghost") camera, and yields `None`. When the position
/// buffer is absent, synthesizes a grid position from the level-0 camera-frame
/// size.
#[allow(clippy::too_many_arguments)]
fn camera_position(
    positions: Option<&PositionBuffer>,
    cp: usize,
    xp: u32,
    yp: u32,
    image_w0: u32,
    image_h0: u32,
    divisions: u32,
    cameras_x: u32,
) -> Option<(f64, f64)> {
    match positions {
        Some(buf) if cp < buf.positions.len() => {
            let p = &buf.positions[cp];
            if p.x == 0 && p.y == 0 && (xp != 0 || yp != 0) {
                return None;
            }
            Some((p.x as f64, p.y as f64))
        }
        _ => {
            // No position buffer: fall back to a regular, non-overlapping
            // grid of camera frames. Slides without recorded positions were
            // captured on such a grid, so this reconstructs it exactly.
            let positions_x = cameras_x as f64;
            let frame_w = (image_w0 as f64) * divisions as f64;
            let frame_h = (image_h0 as f64) * divisions as f64;
            let cp_f = cp as f64;
            Some((
                (cp_f % positions_x.max(1.0)) * frame_w,
                (cp_f / positions_x.max(1.0)).floor() * frame_h,
            ))
        }
    }
}

/// Compute the level-pixel x-coordinate of the placement immediately to the
/// right of this one, used for camera-aligned dst widths.
///
/// Falls back to `this_pos + src_w` when no real next camera exists (right edge
/// of slide, or next camera is a ghost).
#[allow(clippy::too_many_arguments)]
fn next_x_position(
    positions: Option<&PositionBuffer>,
    xx: u32,
    xx_step: u32,
    divisions: u32,
    cameras_x: u32,
    yp: u32,
    image_w0_f: f64,
    image_h0: u32,
    image_concat_f: f64,
    this_pos_x_f: f64,
    src_w: u32,
) -> f64 {
    let next_xx = xx + xx_step;
    let next_xp = next_xx / divisions;
    let next_sub_col = next_xx - next_xp * divisions;
    if next_xp >= cameras_x {
        return this_pos_x_f + src_w as f64;
    }
    let cp_next = (yp as usize) * (cameras_x as usize) + next_xp as usize;
    match camera_position(
        positions, cp_next, next_xp, yp, image_w0_f as u32, image_h0,
        divisions, cameras_x,
    ) {
        Some((nx, _ny)) => (nx + image_w0_f * next_sub_col as f64) / image_concat_f,
        None => this_pos_x_f + src_w as f64,
    }
}

/// Compute the level-pixel y-coordinate of the placement immediately below this
/// one.
///
/// Same fallback rule as `next_x_position`.
#[allow(clippy::too_many_arguments)]
fn next_y_position(
    positions: Option<&PositionBuffer>,
    yy: u32,
    yy_step: u32,
    divisions: u32,
    cameras_x: u32,
    cameras_y: u32,
    xp: u32,
    image_w0: u32,
    image_h0_f: f64,
    image_concat_f: f64,
    this_pos_y_f: f64,
    src_h: u32,
) -> f64 {
    let next_yy = yy + yy_step;
    let next_yp = next_yy / divisions;
    let next_sub_row = next_yy - next_yp * divisions;
    if next_yp >= cameras_y {
        return this_pos_y_f + src_h as f64;
    }
    let cp_next = (next_yp as usize) * (cameras_x as usize) + xp as usize;
    match camera_position(
        positions, cp_next, xp, next_yp, image_w0, image_h0_f as u32,
        divisions, cameras_x,
    ) {
        Some((_nx, ny)) => (ny + image_h0_f * next_sub_row as f64) / image_concat_f,
        None => this_pos_y_f + src_h as f64,
    }
}
