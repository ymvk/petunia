// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Backend-agnostic whole-slide operations.
//!
//! Each operation works against a [`Scan`] and its
//! [`Image`](petunia_core::Image) handles, with no knowledge of which reader
//! produced the slide.

use petunia_core::{Array, Error, Filter, ImageRole, Region, Result, Scan, resize};

/// A thumbnail and where its pixels came from.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Thumbnail {
    pub pixels: Array,
    /// The image read, as [`Scan::image`] indexes it.
    pub image: usize,
    /// How many level-0 pixels of that image one thumbnail pixel spans, along
    /// x and y, when it came from the main pyramid; `None` for a stored
    /// thumbnail image, whose scale the file does not relate to the slide's.
    pub downsample: Option<(f64, f64)>,
}

/// Read a thumbnail no larger than `max_edge` on either side, preserving
/// aspect ratio.
///
/// Its longer edge is `max_edge` unless the slide itself is smaller.
/// [`thumbnail_of`] says where the pixels came from as well.
///
/// # Errors
///
/// As [`thumbnail_of`].
pub fn thumbnail(scan: &Scan, max_edge: u32) -> Result<Array> {
    Ok(thumbnail_of(scan, max_edge)?.pixels)
}

/// [`thumbnail`], with the image it read and the scale it read at.
///
/// Two sources are tried in order.
///
/// 1. A stored image tagged as the slide's thumbnail, whose longest edge is at
///    least `max_edge`, which has fewer pixels than the chosen pyramid level,
///    and whose shape is level 0's to within a pixel and 1%. It decodes far
///    faster than walking the pyramid, and the area downscale fits a larger
///    one to `max_edge`. A smaller one is passed over so the thumbnail comes
///    out the size asked for. A label or macro image is never used, nor a
///    thumbnail of another shape, since those show the glass rather than the
///    scanned area.
/// 2. The coarsest pyramid level still at least `max_edge` across, so scaling
///    it down loses nothing; the base level when every level is smaller. A
///    level at least twice the budget is read through
///    [`Image::read_reduced`](petunia_core::Image::read_reduced) where its
///    codec allows, which decodes it reduced by a power of two still at least
///    `max_edge` across; the area downscale finishes from there.
///
/// The level is chosen by resolution rather than by position, because formats
/// stop their pyramids at different points. One that keeps halving to a literal
/// 1x1 would otherwise yield a single pixel, and would reject its own baked
/// thumbnail as too big along the way.
///
/// # Errors
///
/// [`Error::InvalidFormat`] when the scan has no main pyramid or it has no
/// levels, plus whatever the read returns.
pub fn thumbnail_of(scan: &Scan, max_edge: u32) -> Result<Thumbnail> {
    let main = scan
        .default_image()
        .ok_or_else(|| Error::InvalidFormat("scan has no default image".into()))?;
    let n = main.level_count();
    if n == 0 {
        return Err(Error::InvalidFormat("main image has no pyramid levels".into()));
    }

    // The coarsest level that is still at least `max_edge` across, so the
    // downscale below never has to invent detail. Levels shrink with index, so
    // this is the last one that qualifies; if none does, every level is already
    // under budget and the base is the biggest thing available.
    let chosen_idx = (0..n)
        .rev()
        .find(|&i| {
            main.level_dimensions(i).map(|(w, h)| w.max(h) >= max_edge).unwrap_or(false)
        })
        .unwrap_or(0);
    let (cw, ch) = main
        .level_dimensions(chosen_idx)
        .ok_or_else(|| Error::InvalidFormat(format!("level {chosen_idx} is out of bounds")))?;
    let coarsest_pixels = cw as u64 * ch as u64;

    // Accept a stored thumbnail only when it is at least the budget across, it
    // has fewer pixels than the chosen pyramid level, and it has level 0's
    // shape, so it shows the scanned area rather than the whole glass.
    let (w0, h0) = main.dimensions();
    for img in scan.images() {
        if img.index() == main.index() || img.role() != ImageRole::Thumbnail {
            continue;
        }
        let (w, h) = img.dimensions();
        let pixels = w as u64 * h as u64;
        if w.max(h) < max_edge || pixels >= coarsest_pixels {
            continue;
        }
        let expected_h = f64::from(w) * f64::from(h0) / f64::from(w0.max(1));
        if (f64::from(h) - expected_h).abs() > 1.0 + 0.01 * expected_h {
            continue;
        }
        let pixels = img.read(Region::all().level(0).interleaved())?;
        let pixels = fit(pixels, fitted((w, h), max_edge))?;
        return Ok(Thumbnail { pixels, image: img.index(), downsample: None });
    }

    // No stored thumbnail is large enough, so fall back to the chosen pyramid
    // level, scaled down with the alias-free area filter if it still exceeds
    // the budget.
    let (bw, bh) = main.dimensions();
    let of = |pixels: Array| {
        let downsample = (f64::from(bw) / f64::from(pixels.width()), f64::from(bh) / f64::from(pixels.height()));
        Thumbnail { pixels, image: main.index(), downsample: Some(downsample) }
    };
    // The plane a caller means by the image: the middle of a focal stack,
    // where its first plane is the one furthest out of focus.
    let plane = main.default_plane();
    let whole = || Region::all().level(chosen_idx).plane(plane).interleaved();
    let edge = cw.max(ch);
    if edge <= max_edge {
        return Ok(of(main.read(whole())?));
    }
    // A level several times the budget is read reduced where its codec can,
    // by the largest power of two that keeps it at least `max_edge` across,
    // so the decode skips most of the pixels the downscale would average away.
    // A reduced read is of the first plane, so it serves only where that is
    // the default one.
    let reduced = match (1..=3u32).rev().find(|&s| edge.div_ceil(1 << s) >= max_edge) {
        Some(shift) if plane == petunia_core::Plane::ZERO => main.read_reduced(chosen_idx, shift)?,
        _ => None,
    };
    let img = match reduced {
        Some(img) => img,
        None => main.read(whole())?,
    };
    Ok(of(fit(img, fitted((cw, ch), max_edge))?))
}

/// `(w, h)` scaled so its longer edge is `max_edge`, rounded, at least 1x1.
fn fitted((w, h): (u32, u32), max_edge: u32) -> (u32, u32) {
    let scale = f64::from(max_edge) / f64::from(w.max(h).max(1));
    let side = |n: u32| ((f64::from(n) * scale).round() as u32).max(1);
    (side(w), side(h))
}

/// `img` area-downscaled to `size`, or as it is when it is that size already.
fn fit(img: Array, size: (u32, u32)) -> Result<Array> {
    if (img.width(), img.height()) == size {
        return Ok(img);
    }
    resize(&img, size, Filter::Box)
}

#[cfg(test)]
mod tests {
    // Backend-dependent tests live in the top-level integration suite
    // where one of the reader features is guaranteed enabled.
}
