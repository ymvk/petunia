// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The tiles a view of the slide needs, and where on the screen each goes.

use super::*;

pub(super) struct TileRange {
    pub(super) tx0: u32,
    pub(super) tx1: u32,
    pub(super) ty0: u32,
    pub(super) ty1: u32,
}

/// The camera's centre in one level's tile-grid coordinates (fractional).
///
/// Used only for ordering, so it stays in tile units rather than pixels. The
/// comparison is between tiles of the same level, and integer tile distance is
/// what "how far from the middle of the screen" means here.
pub(super) fn tile_space_centre(cam: &Camera, slide: &ViewSlide, level: usize) -> (f64, f64) {
    let (lw, lh) = slide.level_dimensions(level).unwrap_or((0, 0));
    let (cx, cy) = slide.to_level(level, cam.centre_slide);
    (
        cx.clamp(0.0, lw as f64) / TILE_SIZE as f64,
        cy.clamp(0.0, lh as f64) / TILE_SIZE as f64,
    )
}

/// Chebyshev distance from a tile to the viewport centre, in whole tiles.
///
/// Chebyshev rather than Euclidean, because tiles form rings around the centre
/// under it, so a whole ring is decoded before the next one starts, which is
/// what "fill outwards from where I am looking" should mean. Squaring and
/// taking a root would only re-order tiles within a ring, at a cost.
pub(super) fn tile_distance(tile: (u32, u32), centre: (f64, f64)) -> u32 {
    let dx = (tile.0 as f64 + 0.5 - centre.0).abs();
    let dy = (tile.1 as f64 + 0.5 - centre.1).abs();
    dx.max(dy) as u32
}

/// Tile-index range (inclusive) covering the viewport at one level.
pub(super) fn visible_tile_range(cam: &Camera, vp: ViewportRect, slide: &ViewSlide, level: usize) -> TileRange {
    let (lw, lh) = slide.level_dimensions(level).unwrap_or((0, 0));
    let vps = vp.size();
    // Viewport corners, slide-0 -> level-L pixels.
    let tl = slide.to_level(level, cam.screen_to_slide((0.0, 0.0), vps));
    let br = slide.to_level(level, cam.screen_to_slide((vp.w as f64, vp.h as f64), vps));
    let x0 = tl.0.min(br.0).max(0.0);
    let x1 = tl.0.max(br.0).max(0.0);
    let y0 = tl.1.min(br.1).max(0.0);
    let y1 = tl.1.max(br.1).max(0.0);
    let max_tx = lw.div_ceil(TILE_SIZE).saturating_sub(1);
    let max_ty = lh.div_ceil(TILE_SIZE).saturating_sub(1);
    TileRange {
        tx0: ((x0 as u32) / TILE_SIZE).min(max_tx),
        tx1: ((x1 as u32) / TILE_SIZE).min(max_tx),
        ty0: ((y0 as u32) / TILE_SIZE).min(max_ty),
        ty1: ((y1 as u32) / TILE_SIZE).min(max_ty),
    }
}

/// Hint the codec-native tiles covering the level-pixel rect
/// `[from, to)` to the reader, so a remote source can start fetching them.
///
/// The conversion is what this function is for. The viewer walks a fixed
/// `TILE_SIZE` grid while `prefetch_tiles` addresses the codec's own chunks,
/// and the two grids only coincide by accident. Going through level pixels
/// keeps this correct for a 256-px SVS tile, a 1024-px chunk, and a one-row
/// TIFF strip alike.
pub(super) fn hint_native_tiles(
    slide: &ViewSlide,
    level: usize,
    plane: Plane,
    c: (u32, u32),
    from: (u32, u32),
    to: (u32, u32),
) {
    let Some(info) = slide.level_info(level) else { return };
    let (tw, th) = (info.tile_width, info.tile_height);
    if tw == 0 || th == 0 || to.0 <= from.0 || to.1 <= from.1 {
        return;
    }
    let (cols, rows) = info.tile_grid();
    let col0 = from.0 / tw;
    let col1 = ((to.0 - 1) / tw).min(cols.saturating_sub(1));
    let row0 = from.1 / th;
    let row1 = ((to.1 - 1) / th).min(rows.saturating_sub(1));
    if col0 > col1 || row0 > row1 {
        return;
    }
    let tiles: Vec<(u32, u32)> = (row0..=row1)
        .flat_map(|row| (col0..=col1).map(move |col| (col, row)))
        .collect();
    slide.image().prefetch(level, &tiles, petunia::Selection::new(plane, c));
}

/// Build the NDC instance for one tile, or `None` if degenerate.
pub(super) fn tile_instance(
    cam: &Camera,
    vp: ViewportRect,
    surface: (u32, u32),
    slide: &ViewSlide,
    level: usize,
    tx: u32,
    ty: u32,
) -> Option<TileInstance> {
    let (lw, lh) = slide.level_dimensions(level)?;
    let x0 = tx * TILE_SIZE;
    let y0 = ty * TILE_SIZE;
    if x0 >= lw || y0 >= lh {
        return None;
    }
    let x1 = (x0 + TILE_SIZE).min(lw);
    let y1 = (y0 + TILE_SIZE).min(lh);
    let rw = x1 - x0;
    let rh = y1 - y0;

    // The tile's slide-0 rect: the exact slide pixels its decode read, so the
    // texture lands where its content came from.
    let (sx0, sy0, sx1, sy1) = slide.slide_bounds(level, (x0, x1), (y0, y1));

    let (sw, sh) = surface;
    let tl = slide_to_ndc((sx0 as f64, sy0 as f64), cam, vp, (sw, sh));
    let br = slide_to_ndc((sx1 as f64, sy1 as f64), cam, vp, (sw, sh));
    let origin = [tl.0 as f32, tl.1 as f32];
    let size = [(br.0 - tl.0) as f32, (br.1 - tl.1) as f32];
    if size[0] == 0.0 || size[1] == 0.0 {
        return None;
    }
    Some(TileInstance {
        origin,
        size,
        uv_origin: [0.0, 0.0],
        uv_size: [rw as f32 / TILE_SIZE as f32, rh as f32 / TILE_SIZE as f32],
    })
}

/// A half-open rectangle in level-0 pixels, `(x0, y0, x1, y1)`.
pub(super) type SlideBox = (u32, u32, u32, u32);

/// The level-0 pixels the viewer tile `(tx, ty)` of `level` shows, as
/// [`tile_instance`] places it.
pub(super) fn tile_box(slide: &ViewSlide, level: usize, tx: u32, ty: u32) -> Option<SlideBox> {
    let (lw, lh) = slide.level_dimensions(level)?;
    let (x0, y0) = (tx * TILE_SIZE, ty * TILE_SIZE);
    if x0 >= lw || y0 >= lh {
        return None;
    }
    Some(slide.slide_bounds(level, (x0, (x0 + TILE_SIZE).min(lw)), (y0, (y0 + TILE_SIZE).min(lh))))
}

/// What is left of `rect` outside `cut`, as up to four disjoint boxes
/// appended to `out`: the bands above and below, then the sides between.
fn subtract(rect: SlideBox, cut: SlideBox, out: &mut Vec<SlideBox>) {
    let (x0, y0, x1, y1) = (rect.0.max(cut.0), rect.1.max(cut.1), rect.2.min(cut.2), rect.3.min(cut.3));
    if x0 >= x1 || y0 >= y1 {
        out.push(rect);
        return;
    }
    if rect.1 < y0 {
        out.push((rect.0, rect.1, rect.2, y0));
    }
    if y1 < rect.3 {
        out.push((rect.0, y1, rect.2, rect.3));
    }
    if rect.0 < x0 {
        out.push((rect.0, y0, x0, y1));
    }
    if x1 < rect.2 {
        out.push((x1, y0, rect.2, y1));
    }
}

/// Cut tiles of several pyramid levels down so that no place is drawn twice,
/// each place going to the finest level that has a tile there.
///
/// `tiles` holds each tile's level (0 the finest) and its box, the tiles of
/// one level not overlapping. Returns `(index into tiles, piece)`, the pieces
/// disjoint and together covering exactly what the tiles cover. A tile no
/// finer one touches comes back whole, as one piece.
pub(super) fn finest_cover(tiles: &[(u8, SlideBox)]) -> Vec<(usize, SlideBox)> {
    let mut order: Vec<usize> = (0..tiles.len()).collect();
    order.sort_by_key(|&i| tiles[i].0);
    let mut out = Vec::with_capacity(tiles.len());
    // The boxes of every level finer than the one being cut.
    let mut finer: Vec<SlideBox> = Vec::new();
    let (mut left, mut next) = (Vec::new(), Vec::new());
    let mut at = 0;
    while at < order.len() {
        let level = tiles[order[at]].0;
        let first = at;
        while at < order.len() && tiles[order[at]].0 == level {
            let i = order[at];
            left.clear();
            left.push(tiles[i].1);
            for &cut in &finer {
                next.clear();
                for &rect in &left {
                    subtract(rect, cut, &mut next);
                }
                std::mem::swap(&mut left, &mut next);
                if left.is_empty() {
                    break;
                }
            }
            out.extend(left.iter().map(|&piece| (i, piece)));
            at += 1;
        }
        finer.extend(order[first..at].iter().map(|&i| tiles[i].1));
    }
    out
}

/// The draw of `piece`, a part of the tile whose box is `tile` and whose
/// whole draw is `whole`: the piece's own corners on screen, and the share of
/// the tile's texture that lies over it.
pub(super) fn piece_instance(
    cam: &Camera,
    vp: ViewportRect,
    surface: (u32, u32),
    tile: SlideBox,
    whole: &TileInstance,
    piece: SlideBox,
) -> Option<TileInstance> {
    if piece == tile {
        return Some(*whole);
    }
    let tl = slide_to_ndc((piece.0 as f64, piece.1 as f64), cam, vp, surface);
    let br = slide_to_ndc((piece.2 as f64, piece.3 as f64), cam, vp, surface);
    let size = [(br.0 - tl.0) as f32, (br.1 - tl.1) as f32];
    if size[0] == 0.0 || size[1] == 0.0 {
        return None;
    }
    // Where along the tile a slide coordinate falls, 0 to 1.
    let along = |at: u32, from: u32, to: u32| (at - from) as f32 / (to - from).max(1) as f32;
    let (u0, u1) = (along(piece.0, tile.0, tile.2), along(piece.2, tile.0, tile.2));
    let (v0, v1) = (along(piece.1, tile.1, tile.3), along(piece.3, tile.1, tile.3));
    Some(TileInstance {
        origin: [tl.0 as f32, tl.1 as f32],
        size,
        uv_origin: [whole.uv_origin[0] + whole.uv_size[0] * u0, whole.uv_origin[1] + whole.uv_size[1] * v0],
        uv_size: [whole.uv_size[0] * (u1 - u0), whole.uv_size[1] * (v1 - v0)],
    })
}

/// slide-0 point -> normalized device coords over the whole surface.
fn slide_to_ndc(
    s: (f64, f64),
    cam: &Camera,
    vp: ViewportRect,
    surface: (u32, u32),
) -> (f64, f64) {
    // slide -> viewport-relative screen px.
    let scr_x = vp.w as f64 / 2.0 + (s.0 - cam.centre_slide.0) * cam.scale;
    let scr_y = vp.h as f64 / 2.0 + (s.1 - cam.centre_slide.1) * cam.scale;
    // -> window px.
    let win_x = vp.x as f64 + scr_x;
    let win_y = vp.y as f64 + scr_y;
    // -> NDC (y flipped).
    let (sw, sh) = surface;
    let ndc_x = win_x / sw as f64 * 2.0 - 1.0;
    let ndc_y = 1.0 - win_y / sh as f64 * 2.0;
    (ndc_x, ndc_y)
}
