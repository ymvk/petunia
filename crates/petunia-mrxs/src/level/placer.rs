// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Where the placements of a level lie, from its index entries and the camera
//! positions of the slide.

use std::collections::VecDeque;
use std::ops::Range;

use super::*;

/// What cuts one level's stored images into placements, from the level's
/// geometry and the slide's camera positions.
pub(super) struct Placer<'a> {
    pub(super) pyramid: &'a Pyramid,
    level: &'a PyramidLevel,
    positions: Option<&'a PositionBuffer>,
    image_w0: u32,
    image_h0: u32,
    /// `CameraImageDivisionsPerSide`, and how many whole cameras the grid
    /// holds across and down, which is how the position records number them.
    divisions: u32,
    cameras_x: u32,
    cameras_y: u32,
    /// Where each placement's cut starts across and down its stored image,
    /// and one more for the end, as [`cut`] gives them. Both are empty for a
    /// level that states more cuts a side than [`CUTS_KEPT`], whose cuts are
    /// worked out as they are placed.
    x_cuts: Vec<u32>,
    y_cuts: Vec<u32>,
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
        let divisions = pyramid.image_divisions.max(1);
        let cuts = |size: f64, bound: u32| {
            if tiles_per_image <= CUTS_KEPT { (0..=tiles_per_image).map(|i| cut(i, size, bound)).collect() } else { Vec::new() }
        };
        Placer {
            pyramid,
            level,
            positions,
            image_w0,
            image_h0,
            divisions,
            cameras_x: pyramid.images_across / divisions,
            cameras_y: pyramid.images_down / divisions,
            x_cuts: cuts(level.tile_w, level.image_width),
            y_cuts: cuts(level.tile_h, level.image_height),
            xx_step: (level.image_concat.max(1) / tiles_per_image).max(1),
        }
    }

    /// The column and row of the sub-tile `entry`'s stored image starts at, or
    /// `None` for an entry that places nothing.
    fn start(&self, entry: &HierEntry) -> Option<(u32, u32)> {
        let (images_x, images_y) = (self.pyramid.images_across, self.pyramid.images_down);
        if images_x == 0 {
            return None;
        }
        let x = entry.image % images_x;
        let y = entry.image / images_x;
        if y >= images_y {
            return None;
        }
        // At a concat level, only every `image_concat`-th camera frame
        // starts a tile. Non-multiples are malformed; skip them.
        let concat = self.level.image_concat;
        if concat > 1 && (!x.is_multiple_of(concat) || !y.is_multiple_of(concat)) {
            return None;
        }
        Some((x, y))
    }

    /// The cuts across a stored image that starts at sub-tile column `x`, as
    /// far as the grid goes.
    fn across(&self, x: u32) -> Cuts<'_> {
        self.cuts(self.pyramid.images_across - x, &self.x_cuts, self.level.tile_w, self.level.image_width)
    }

    /// The cuts down a stored image that starts at sub-tile row `y`. See
    /// [`Self::across`].
    fn down(&self, y: u32) -> Cuts<'_> {
        self.cuts(self.pyramid.images_down - y, &self.y_cuts, self.level.tile_h, self.level.image_height)
    }

    /// The cuts `size` pixels long along a side of `bound` pixels, of an image
    /// with `images` sub-tiles from its first to the end of the grid.
    fn cuts<'c>(&self, images: u32, table: &'c [u32], size: f64, bound: u32) -> Cuts<'c> {
        let count = images.div_ceil(self.divisions).min(self.level.tiles_per_image.max(1));
        Cuts { table, size, bound, next: 0, count, start: 0 }
    }

    /// The placement of the piece of `entry`'s image that `across` and `down`
    /// cut, whose sub-tile is the one in column `xx` and row `yy`, or `None`
    /// where its camera took nothing.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] as [`Placement::new`].
    #[inline(always)]
    fn piece(&self, entry: &HierEntry, (xx, yy): (u32, u32), across: Cut, down: Cut) -> Result<Option<Placement>> {
        let (level, positions) = (self.level, self.positions);
        let (image_w0, image_h0) = (self.image_w0, self.image_h0);
        let (image_w0_f, image_h0_f) = (f64::from(image_w0), f64::from(image_h0));
        let (xx_step, divisions) = (self.xx_step, self.divisions);
        let (cameras_x, cameras_y) = (self.cameras_x, self.cameras_y);
        let image_concat_f = (level.image_concat.max(1)) as f64;
        let (src_x, src_w) = (across.start, across.len);
        let (src_y, src_h) = (down.start, down.len);

        let xp = xx / divisions;
        let yp = yy / divisions;
        let cp = camera_number(xp, yp, cameras_x);

        let Some((cam_x, cam_y)) = camera_position(positions, cp, xp, yp, image_w0, image_h0, divisions, cameras_x)
        else {
            return Ok(None);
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
        // A slot longer than a `u32` counts is longer than a placement holds
        // as well, and is refused as such.
        let slot = |next: f64, at: i64| (next.round() as i64 - at).clamp(1, i64::from(u32::MAX)) as u32;
        let (dst_w, dst_h) = (slot(next_pos_x_f, pos_x), slot(next_pos_y_f, pos_y));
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
                shift(this_pos_x_f, pos_x, f64::from(across.number) * level.tile_w, src_x),
                shift(this_pos_y_f, pos_y, f64::from(down.number) * level.tile_h, src_y),
            )
        } else {
            (0, 0)
        };
        Placement::new(entry, (pos_x, pos_y), shift, (src_x, src_y, src_w, src_h), (dst_w, dst_h)).map(Some)
    }

    /// Hand `emit` each placement `entry`'s stored image paints, row by row of
    /// the image's cut, until it returns `false`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] as [`Placement::new`].
    pub(super) fn place(&self, entry: &HierEntry, mut emit: impl FnMut(Placement) -> bool) -> Result<()> {
        let Some((x, y)) = self.start(entry) else { return Ok(()) };
        let divisions = self.divisions;
        for down in self.down(y) {
            for across in self.across(x) {
                let at = (x + across.number * divisions, y + down.number * divisions);
                if let Some(p) = self.piece(entry, at, across, down)?
                    && !emit(p)
                {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// Hand `emit` the placements of `entry`'s stored image that show in `rect`
    /// (`x0`, `y0`, `x1`, `y1`), in the order [`Self::place`] places them. One
    /// that a later one of the image paints over whole may be left out.
    ///
    /// # What it costs
    ///
    /// An image may be cut into as many pieces as it has pixels, far more than
    /// the slide has cameras, so they are not walked. The pieces whose cameras
    /// have a position record are. The rest lie on the grid, where a column's
    /// pieces all lie as far across and a row's as far down. The columns and
    /// the rows that show are then each found on their own, a step for each
    /// pixel along a side of the image at most, and the pieces that show are
    /// where they cross. Pieces narrower than a pixel share it, and the last
    /// of them is the one that shows, so the pieces handed over grow with the
    /// pixels of `rect` and not with those of the image.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] as [`Placement::new`].
    pub(super) fn place_within(
        &self,
        entry: &HierEntry,
        rect: (i64, i64, i64, i64),
        mut emit: impl FnMut(Placement),
    ) -> Result<()> {
        let Some((x, y)) = self.start(entry) else { return Ok(()) };
        let (divisions, records) = (self.divisions, self.recorded() as u64);
        let (across, down) = (self.across(x), self.down(y));
        let piece = |column: Cut, row: Cut| {
            self.piece(entry, (x + column.number * divisions, y + row.number * divisions), column, row)
        };
        let mut show = |p: Placement| {
            if p.meets(rect) {
                emit(p);
            }
        };
        // Cameras are numbered along the rows of the grid. A grid that is no
        // whole number of frames wide has one more column past the ones it
        // numbers, whose cameras take the numbers of the next row's first.
        let columns = across.count.min(self.cameras_x.saturating_sub(x / divisions));
        // The records from the camera of a row's first cut on.
        let left = |row: Cut| {
            let first = u64::from(y / divisions + row.number) * u64::from(self.cameras_x) + u64::from(x / divisions);
            records.saturating_sub(first)
        };
        // The columns of the grid that show, from cut `from` on, as `row` has
        // them, and where the grid puts a row.
        let grid_columns = |from: u32, row: Cut| {
            let longest = self.longest(self.image_w0, self.level.tile_w);
            shown(across.part(from, columns), rect.0..rect.2, longest, |column| piece(column, row), |p| (p.pos_x, p.dst_width))
        };
        let grid_row = |row: Cut| piece(Cut { number: columns - 1, start: 0, len: 0 }, row);

        // The rows with a record, of which few have cuts without one.
        let mut rows = down;
        let mut grid = None;
        while let Some(row) = rows.clone().next() {
            let left = left(row);
            if left == 0 {
                break;
            }
            rows.next();
            // How many of the row's cuts, from its first, have a record.
            let held = left.min(u64::from(columns)) as u32;
            for column in across.part(0, held) {
                piece(column, row)?.map(&mut show);
            }
            if held < columns {
                if grid.as_ref().is_none_or(|&(from, _)| from != held) {
                    grid = Some((held, grid_columns(held, row)?));
                }
                if let (Some((_, columns)), Some(row)) = (&grid, grid_row(row)?) {
                    columns.iter().map(|(_, column)| crossing(column, &row)).for_each(&mut show);
                }
            }
            for column in across.part(columns, across.count) {
                piece(column, row)?.map(&mut show);
            }
        }
        // The rest lie on the grid whole. The column past the ones it numbers
        // does too, a row further down, and each of its pieces paints after
        // the row it belongs to.
        let Some(first) = rows.clone().next() else { return Ok(()) };
        let longest = self.longest(self.image_h0, self.level.tile_h);
        let down = |p: &Placement| (p.pos_y, p.dst_height);
        let mut past = match across.part(columns, across.count).next() {
            Some(column) => shown(rows.clone(), rect.1..rect.3, longest, |row| piece(column, row), down)?,
            None => Vec::new(),
        }
        .into_iter()
        .peekable();
        let columns = grid_columns(0, first)?;
        if !columns.is_empty() {
            for (number, row) in shown(rows, rect.1..rect.3, longest, grid_row, down)? {
                while let Some((_, p)) = past.next_if(|&(before, _)| before < number) {
                    show(p);
                }
                columns.iter().map(|(_, column)| crossing(column, &row)).for_each(&mut show);
            }
        }
        past.for_each(|(_, p)| show(p));
        Ok(())
    }

    /// The most pixels a slot on the grid takes up along an axis where a
    /// level-0 image has `image0` pixels and the level's cuts have `size`. It
    /// ends where the next piece starts, or at the end of its cut.
    fn longest(&self, image0: u32, size: f64) -> i64 {
        let step = f64::from(self.xx_step) * f64::from(image0) / f64::from(self.level.image_concat.max(1));
        step.max(size).ceil() as i64 + 1
    }

    /// How many cameras have a position record.
    pub(super) fn recorded(&self) -> usize {
        self.positions.map_or(0, |buf| buf.positions.len())
    }

    /// How many pieces `entry`'s stored image is cut into that hold a pixel
    /// and lie on the grid, those of cameras that took nothing among them.
    pub(super) fn pieces(&self, entry: &HierEntry) -> u64 {
        self.start(entry).map_or(0, |(x, y)| self.across(x).filled() * self.down(y).filled())
    }

    /// The most [`Self::pieces`] of any entry.
    pub(super) fn most_pieces(&self) -> u64 {
        self.across(0).filled() * self.down(0).filled()
    }

    /// The level rows the slots of each of `bands` lie within, from the first
    /// to past the last, or an empty span for a band with no camera, and
    /// whether a placement may sample past its cut, across and down. `bands`
    /// ascend. One pass over the position records finds both.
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
    ///
    /// # What the survey costs
    ///
    /// A manifest may state billions of camera rows and columns that no byte
    /// of the slide stands for, so nothing here is as long as the grid. The
    /// rows the position buffer has records for are walked once, and what is
    /// kept is as long as the buffer or as `bands`. The rows past the buffer
    /// lie on the grid, where a camera further on is never higher up, so the
    /// first and last camera of a run of them bound the run.
    pub(super) fn survey(&self, bands: &[u32]) -> (Vec<(i64, i64)>, (bool, bool)) {
        let (divisions, cameras_x) = (self.divisions, self.cameras_x);
        let tiles = self.level.tiles_per_image.max(1);
        let beyond = tiles - 1 + self.xx_step.div_ceil(divisions);
        let (tiles, beyond) = (u64::from(tiles), u64::from(beyond));
        // The camera rows the bands' slots can reach, and how many of them
        // the position buffer has a record for.
        let rows = bands.last().map_or(0, |&last| u64::from(last) + 1) + beyond;
        let records = self.positions.map_or(0, |buf| buf.positions.len());
        let recorded = rows.min(records.div_ceil(cameras_x.max(1) as usize) as u64) as usize;
        // How far apart the first and last recorded camera of each row lie,
        // and how many steps, summed over the rows; and down each column, the
        // row and position of its first recorded camera and its last so far.
        // A column past the buffer's last record has none.
        let mut tally = Tally { across: (0, 0), columns: vec![None; records.min(cameras_x as usize)] };
        // Each recorded camera row's highest and lowest camera, in level-0
        // pixels.
        let extent: Vec<(f64, f64)> = (0..recorded as u64).map(|yp| self.row_extent(yp, Some(&mut tally))).collect();
        let mut down = (0i64, 0i64);
        for ((a, ya), (b, yb)) in tally.columns.into_iter().flatten() {
            down.0 += i64::from(yb) - i64::from(ya);
            down.1 += i64::from(b - a);
        }
        let across = tally.across;
        let concat = f64::from(self.level.image_concat.max(1));
        let frame = (f64::from(self.image_w0) * f64::from(divisions), f64::from(self.image_h0) * f64::from(divisions));
        // The highest camera of each band's first `tiles` rows and the lowest
        // of its rows down to `beyond` further, among the recorded rows.
        let starts = || bands.iter().map(|&b| b as usize);
        let tops = best_of_windows(&extent, starts(), tiles, f64::INFINITY, |e| e.0, |a, b| a <= b);
        let bottoms = best_of_windows(&extent, starts(), beyond + 1, f64::NEG_INFINITY, |e| e.1, |a, b| a >= b);
        let reach = bands
            .iter()
            .zip(tops.into_iter().zip(bottoms))
            .map(|(&b, (top, bottom))| {
                // The rows past the recorded ones, bounded by their two ends.
                let b = u64::from(b);
                let past = b.max(recorded as u64);
                let top = if past < b + tiles { top.min(self.row_extent(past, None).0) } else { top };
                let bottom = if past <= b + beyond { bottom.max(self.row_extent(b + beyond, None).1) } else { bottom };
                if top.is_finite() {
                    let first = (top / concat).floor() as i64 - 2;
                    // A frame may be stated larger than any count of pixels.
                    let past = ((bottom + frame.1) / concat).ceil() as i64;
                    let past = past.saturating_add(i64::from(self.level.image_height) + 2);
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

    /// The highest and lowest camera of camera row `yp`, in level-0 pixels,
    /// or infinities the wrong way round for a row with no camera. Where a
    /// `tally` is given, the row's recorded cameras are added to it.
    ///
    /// The cameras the position records hold are read as they are, and a
    /// (0, 0) away from the origin is a camera that took nothing. The rest of
    /// the row is placed as [`camera_position`] places it, on the grid, where
    /// the first and the last of them are the highest and the lowest.
    fn row_extent(&self, yp: u64, mut tally: Option<&mut Tally>) -> (f64, f64) {
        let (divisions, cameras_x) = (self.divisions, self.cameras_x);
        let cols = cameras_x.max(self.pyramid.images_across.div_ceil(divisions));
        // The number of the row's first camera, and where its record is. One
        // too far on for a `usize` to count lies past every record.
        let first = yp.saturating_mul(u64::from(cameras_x));
        let row = usize::try_from(first).unwrap_or(usize::MAX);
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
                if let Some(column) = tally.as_deref_mut().and_then(|t| t.columns.get_mut(xp)) {
                    let here = (xp as u32, p.x);
                    ends = Some((ends.map_or(here, |e| e.0), here));
                    let here = (yp as u32, p.y);
                    *column = Some((column.map_or(here, |e| e.0), here));
                }
            }
        }
        let (mut top, mut bottom) = (f64::INFINITY, f64::NEG_INFINITY);
        if lo <= hi {
            top = f64::from(lo);
            bottom = f64::from(hi);
        }
        if let (Some(tally), Some(((a, xa), (b, xb)))) = (tally, ends) {
            tally.across.0 += i64::from(xb) - i64::from(xa);
            tally.across.1 += i64::from(b - a);
        }
        if held.len() < cols as usize {
            let on_grid = |xp: usize| {
                camera_position(
                    self.positions, first.saturating_add(xp as u64), xp as u32, yp as u32, self.image_w0, self.image_h0,
                    divisions, cameras_x,
                )
            };
            if let (Some((_, first)), Some((_, last))) = (on_grid(held.len()), on_grid(cols as usize - 1)) {
                top = top.min(first);
                bottom = bottom.max(last);
            }
        }
        (top, bottom)
    }
}

/// The first and last recorded camera of a run, each as its index along the
/// run and its position.
type Ends = ((u32, i32), (u32, i32));

/// What [`Placer::survey`] adds up over the recorded cameras.
struct Tally {
    /// How far apart the first and last recorded camera of each row lie, and
    /// how many steps, summed over the rows.
    across: (i64, i64),
    /// The first recorded camera of each column and its last so far, by row.
    columns: Vec<Option<Ends>>,
}

/// For each of `starts`, which ascend, the best of `key` over
/// `values[start..start + len]` as far as `values` go, or `worst` for a
/// window that holds none. `better` says that its first value is as good as
/// its second.
///
/// Each value enters the queue once and leaves it once, so the windows cost
/// the values and the starts together, however far they overlap.
fn best_of_windows<T>(
    values: &[T],
    starts: impl Iterator<Item = usize>,
    len: u64,
    worst: f64,
    key: impl Fn(&T) -> f64,
    better: impl Fn(f64, f64) -> bool,
) -> Vec<f64> {
    // The values of the window that no later value of it is as good as, so
    // the first is its best.
    let mut queue: VecDeque<(usize, f64)> = VecDeque::new();
    let mut next = 0;
    starts
        .map(|start| {
            let end = values.len().min(usize::try_from(len).map_or(usize::MAX, |len| start.saturating_add(len)));
            next = next.max(start);
            while next < end {
                let value = key(&values[next]);
                while queue.back().is_some_and(|&(_, last)| better(value, last)) {
                    queue.pop_back();
                }
                queue.push_back((next, value));
                next += 1;
            }
            while queue.front().is_some_and(|&(at, _)| at < start) {
                queue.pop_front();
            }
            queue.front().map_or(worst, |&(_, best)| best)
        })
        .collect()
}

/// Where cut `i` of a stored image starts along one axis, which is where cut
/// `i - 1` ends, for cuts `size` pixels long in an image of `bound` pixels.
///
/// The round formula makes adjacent cuts within one image butt-edge and cover
/// it without gap or overlap.
pub(super) fn cut(i: u32, size: f64, bound: u32) -> u32 {
    ((f64::from(i) * size).round() as u32).min(bound)
}

/// The most cuts a side whose starts a [`Placer`] keeps in a table, where
/// placing a piece looks them up. A placement numbers its source's pixels in
/// 16 bits, so no image has more cuts a side that hold a pixel.
///
/// A level may state more cuts than that, so past this many each is worked
/// out as it is placed, and what is kept stays bounded whatever the manifest
/// states.
const CUTS_KEPT: u32 = 1 << 16;

/// One cut of a stored image along one axis, as its number and the pixels it
/// holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Cut {
    pub(super) number: u32,
    pub(super) start: u32,
    pub(super) len: u32,
}

/// The cuts of a stored image along one axis that hold a pixel, in order.
///
/// A level may cut an image into more pieces than it has pixels, as many as
/// the manifest likes, and most are then empty. Each run of empty ones is
/// stepped over at once, so a walk costs the cuts that hold a pixel.
#[derive(Clone)]
pub(super) struct Cuts<'a> {
    /// Where each cut starts, or nothing where each is worked out.
    table: &'a [u32],
    size: f64,
    bound: u32,
    /// The next cut, how many there are, and where the next starts.
    next: u32,
    count: u32,
    start: u32,
}

impl Cuts<'_> {
    /// Where cut `i` starts, from the table where one is kept.
    #[inline]
    fn at(&self, i: u32) -> u32 {
        match self.table.get(i as usize) {
            Some(&at) => at,
            None => cut(i, self.size, self.bound),
        }
    }

    /// The cuts numbered `from` up to `to`.
    fn part(&self, from: u32, to: u32) -> Self {
        Cuts { next: from, count: to, start: self.at(from), ..self.clone() }
    }

    /// How many cuts from the first on hold a pixel. A cut a pixel long or
    /// longer always does, and shorter ones hold one each until the pixels
    /// they span run out.
    fn filled(&self) -> u64 {
        u64::from(self.count.min(self.at(self.count)))
    }
}

impl Iterator for Cuts<'_> {
    type Item = Cut;

    #[inline]
    fn next(&mut self) -> Option<Cut> {
        while self.next < self.count {
            let (number, start) = (self.next, self.start);
            self.start = self.at(number + 1);
            if self.start > start {
                self.next += 1;
                return Some(Cut { number, start, len: self.start - start });
            }
            self.next = next_cut(number, self.count, self.size, self.bound);
        }
        None
    }
}

/// The first cut after the empty cut `i` that is not empty, or `count` where
/// the rest of the `count` cuts are. See [`cut`].
///
/// A cut never starts before the one ahead of it, so the cuts that start
/// where cut `i` does are a run, and a search finds its end.
#[cold]
pub(super) fn next_cut(i: u32, count: u32, size: f64, bound: u32) -> u32 {
    let at = cut(i, size, bound);
    first_of(i + 1, count, |next| cut(next + 1, size, bound) > at)
}

/// The first of `from` up to `to` that `holds`, which every one after it does
/// too, or `to` where none does.
fn first_of(mut from: u32, mut to: u32, holds: impl Fn(u32) -> bool) -> u32 {
    while from < to {
        let middle = from + (to - from) / 2;
        if holds(middle) {
            to = middle;
        } else {
            from = middle + 1;
        }
    }
    from
}

/// The pieces of `cuts`, along one axis of the grid, that show in `within`,
/// each with the number of its cut, less those that the next one paints over
/// whole. `place` places a cut's
/// piece and `slot` tells where its slot starts along the axis and how long
/// it is, which is at most `longest`.
///
/// # Errors
///
/// As `place`.
fn shown(
    cuts: Cuts,
    within: Range<i64>,
    longest: i64,
    place: impl Fn(Cut) -> Result<Option<Placement>>,
    slot: impl Fn(&Placement) -> (i32, u16),
) -> Result<Vec<(u32, Placement)>> {
    let slot = |p: &Placement| {
        let (at, len) = slot(p);
        (i64::from(at), i64::from(len))
    };
    // No piece starts before the one ahead of it, so a search finds the first
    // that can reach `within`. One too far on to be placed is past it.
    let first = first_of(cuts.next, cuts.count, |number| {
        let piece = place(Cut { number, start: 0, len: 0 });
        piece.ok().flatten().is_none_or(|p| slot(&p).0 + longest > within.start)
    });
    let mut out: Vec<(u32, Placement)> = Vec::new();
    for cut in cuts.part(first, cuts.count) {
        let Some(p) = place(cut)? else { continue };
        let (at, len) = slot(&p);
        if at >= within.end {
            break;
        }
        if at + len > within.start {
            if out.last().is_some_and(|(_, last)| slot(last).0 == at && slot(last).1 <= len) {
                out.pop();
            }
            out.push((cut.number, p));
        }
    }
    Ok(out)
}

/// The piece on the grid where the column of `column` crosses the row of
/// `row`.
fn crossing(column: &Placement, row: &Placement) -> Placement {
    Placement {
        pos_x: column.pos_x,
        src_x: column.src_x,
        src_width: column.src_width,
        dst_width: column.dst_width,
        shift_x: column.shift_x,
        ..*row
    }
}

/// The number of the camera in column `xp` and row `yp` of a grid `cameras_x`
/// wide, which is where the position buffer has its record.
///
/// A manifest may state more cameras than a 32-bit `usize` counts. Cut to one,
/// the number of a camera without a record would be that of one with.
#[inline(always)]
fn camera_number(xp: u32, yp: u32, cameras_x: u32) -> u64 {
    u64::from(yp) * u64::from(cameras_x) + u64::from(xp)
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
    cp: u64,
    xp: u32,
    yp: u32,
    image_w0: u32,
    image_h0: u32,
    divisions: u32,
    cameras_x: u32,
) -> Option<(f64, f64)> {
    match positions {
        Some(buf) if cp < buf.positions.len() as u64 => {
            let p = &buf.positions[cp as usize];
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
    // The largest number there is lies past every camera.
    let next_xx = xx.saturating_add(xx_step);
    let next_xp = next_xx / divisions;
    let next_sub_col = next_xx - next_xp * divisions;
    if next_xp >= cameras_x {
        return this_pos_x_f + src_w as f64;
    }
    let cp_next = camera_number(next_xp, yp, cameras_x);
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
    let next_yy = yy.saturating_add(yy_step);
    let next_yp = next_yy / divisions;
    let next_sub_row = next_yy - next_yp * divisions;
    if next_yp >= cameras_y {
        return this_pos_y_f + src_h as f64;
    }
    let cp_next = camera_number(xp, next_yp, cameras_x);
    match camera_position(
        positions, cp_next, xp, next_yp, image_w0, image_h0_f as u32,
        divisions, cameras_x,
    ) {
        Some((_nx, ny)) => (ny + image_h0_f * next_sub_row as f64) / image_concat_f,
        None => this_pos_y_f + src_h as f64,
    }
}
