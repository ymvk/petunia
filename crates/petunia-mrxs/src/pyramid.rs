// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Pyramid construction for MIRAX.
//!
//! `HIER_0` ("Slide zoom level") declares one VAL per pyramid level.
//! Each VAL points at a `[LAYER_0_LEVEL_i_SECTION]` block that gives
//! the codec, the decoded tile dimensions
//! (`DIGITIZER_WIDTH`/`DIGITIZER_HEIGHT`), the per-camera-frame
//! overlap (`OVERLAP_X`/`OVERLAP_Y`, in pixels), and the
//! `IMAGE_CONCAT_FACTOR` exponent.
//!
//! Level-0 pixel dims come from a sub-tile sum that subtracts
//! `OVERLAP_X` once per camera-frame boundary in X, and
//! `OVERLAP_Y` once per camera-frame boundary in Y. Higher levels
//! divide the level-0 base extent by the cumulative
//! `image_concat = 2 ^ Σ IMAGE_CONCAT_FACTOR`.
//!
//! A slide re-saved at a reduced resolution has a non-zero factor at
//! level 0, so its level 0 is already a downsample of the camera images.
//! It records its overlap in its own pixels, which are scaled up by its
//! `image_concat` before the sum.
//!
//! `OVERLAP_X` and `OVERLAP_Y` are NOT the same as
//! `IMAGE_OVERLAP_MICROMETERS_X`/`_Y` in `[GENERAL]`; the
//! pyramid-relevant overlap is in pixels and per-level.

use crate::error::{Error, Result};
use crate::manifest::Manifest;

const SLIDE_ZOOM_LEVEL: &str = "Slide zoom level";

/// Geometry for a single MIRAX zoom level.
#[derive(Debug, Clone)]
pub struct PyramidLevel {
    /// Level index (0 = full resolution).
    pub level: u32,
    /// Level pixel width.
    pub width: u64,
    /// Level pixel height.
    pub height: u64,
    /// `2 ^ Σ IMAGE_CONCAT_FACTOR[0..=level]`, how many level-0
    /// camera frames concatenate into one tile here, per axis.
    pub image_concat: u32,
    /// Downsample relative to level 0
    /// (`image_concat / image_concat[0]`).
    pub downsample: f64,
    /// Decoded tile width (= `DIGITIZER_WIDTH`).
    pub image_width: u32,
    /// Decoded tile height (= `DIGITIZER_HEIGHT`).
    pub image_height: u32,
    /// The number of sub-tiles each decoded image splits into per axis.
    ///
    /// `1` in the simple case, rising to `image_concat / divisions` once a
    /// single decoded image spans more than one camera frame.
    pub tiles_per_image: u32,
    /// Sub-tile width in level pixels (= `image_width / tiles_per_image`,
    /// kept as `f64` because the ratio isn't always integer at the
    /// smallest pyramid levels).
    pub tile_w: f64,
    /// Sub-tile height in level pixels.
    pub tile_h: f64,
    /// Codec name from the manifest, one of `"JPEG"`, `"PNG"` or `"BMP24"`.
    pub image_format: String,
    /// `IMAGE_FILL_COLOR_BGR` byte-swapped to packed RGB (8 bits per channel, R
    /// in the high byte).
    ///
    /// Used to fill empty grid cells.
    pub fill_rgb: u32,
    /// Microns per pixel (X axis).
    pub mpp_x: Option<f64>,
    /// Microns per pixel (Y axis).
    pub mpp_y: Option<f64>,
    /// Per-level overlap in pixels (X axis), inherited from the
    /// LAYER_0_LEVEL_i_SECTION block.
    pub overlap_x: f64,
    /// Per-level overlap in pixels (Y axis).
    pub overlap_y: f64,
}

/// Decoded MIRAX pyramid.
#[derive(Debug, Clone)]
pub struct Pyramid {
    /// One entry per HIER_0 zoom level, in level-index order.
    pub levels: Vec<PyramidLevel>,
    /// Level-0 `image_concat`.
    ///
    /// `1` on an original scan, and larger on a slide re-saved at a reduced
    /// resolution, which records its level-0 overlap and camera positions in
    /// its own pixels. Those are scaled by this to camera-image pixels.
    pub level_0_image_concat: u32,
    /// `CameraImageDivisionsPerSide`. Each camera frame is stored as this many
    /// images across and down.
    pub image_divisions: u32,
    /// `IMAGENUMBER_X`, the sub-tile count across.
    pub images_across: u32,
    /// `IMAGENUMBER_Y`, the sub-tile count down.
    pub images_down: u32,
    /// Whether sub-tile-by-sub-tile rendering is required (true if a
    /// position buffer exists or any level has non-zero overlap).
    pub has_subtile_path: bool,
}

impl Pyramid {
    /// Build the pyramid from the parsed manifest.
    pub fn from_manifest(manifest: &Manifest) -> Result<Self> {
        let images_x = manifest.general.image_number_x;
        let images_y = manifest.general.image_number_y;
        let divisions = manifest.general.camera_image_divisions_per_side;

        if images_x == 0 || images_y == 0 || divisions == 0 {
            return Err(Error::InvalidFormat(format!(
                "MIRAX dims have zero component: \
                 IMAGENUMBER_X={images_x}, IMAGENUMBER_Y={images_y}, \
                 CameraImageDivisionsPerSide={divisions}"
            )));
        }

        let zoom = manifest
            .hierarchical
            .hier_layers
            .iter()
            .find(|h| h.name == SLIDE_ZOOM_LEVEL)
            .ok_or_else(|| {
                Error::InvalidFormat(
                    "MIRAX manifest has no \"Slide zoom level\" hierarchy".into(),
                )
            })?;
        if zoom.values.is_empty() {
            return Err(Error::InvalidFormat(
                "MIRAX HIER_0 (Slide zoom level) has no VAL entries".into(),
            ));
        }

        let zoom_layer_idx = manifest
            .hierarchical
            .hier_layers
            .iter()
            .position(|h| h.name == SLIDE_ZOOM_LEVEL)
            .map(|i| i as u32)
            .expect("just located above");
        if zoom_layer_idx != 0 {
            return Err(Error::UnsupportedFormat(format!(
                "MIRAX \"Slide zoom level\" hierarchy must be HIER_0 (got HIER_{zoom_layer_idx})",
            )));
        }

        let sections = collect_level_sections(manifest, zoom_layer_idx, zoom.values.len() as u32)?;
        let s0 = sections[0];
        let image_w0 = require_u32(s0.digitizer_width, &s0.section, "DIGITIZER_WIDTH")?;
        let image_h0 = require_u32(s0.digitizer_height, &s0.section, "DIGITIZER_HEIGHT")?;
        // A slide re-saved at a reduced resolution starts at a downsample:
        // its level 0 already concatenates camera images, and records its
        // overlap in its own pixels. The extent is summed in camera-image
        // pixels, so that overlap is scaled up to them first.
        let exp0 = s0.concat_factor.unwrap_or(0);
        if exp0 >= 30 {
            return Err(Error::InvalidFormat(format!(
                "MIRAX [{}] IMAGE_CONCAT_FACTOR too large: {exp0}",
                s0.section
            )));
        }
        let level_0_image_concat: u32 = 1u32 << exp0;
        let overlap_x0 = s0.overlap_x.unwrap_or(0.0) * f64::from(level_0_image_concat);
        let overlap_y0 = s0.overlap_y.unwrap_or(0.0) * f64::from(level_0_image_concat);
        // An overlap that is no number compares as neither too large nor too
        // small, so the estimate below would let it by.
        for (key, overlap) in [("OVERLAP_X", overlap_x0), ("OVERLAP_Y", overlap_y0)] {
            if !overlap.is_finite() {
                return Err(Error::InvalidFormat(format!("MIRAX [{}] {key} is not a finite number", s0.section)));
            }
        }

        // Frames overlap by a part of themselves, so that they can be put
        // together, and the camera moves on by the rest. At less than a
        // hundredth of a frame a time it would take each point of the slide
        // over a hundred times, which no scanner does. The sum below would
        // rise and fall by nearly a frame for every such step, across the
        // same powers of two again and again, with no way to skip ahead.
        for (key, images, image, overlap) in
            [("OVERLAP_X", images_x, image_w0, overlap_x0), ("OVERLAP_Y", images_y, image_h0, overlap_y0)]
        {
            let frame = f64::from(image) * f64::from(divisions);
            if images > divisions && frame - overlap < frame / 100.0 {
                return Err(Error::InvalidFormat(format!(
                    "MIRAX [{}] {key} is {overlap} camera pixels, which leaves no more than a hundredth of a frame of {frame} to move on by",
                    s0.section
                )));
            }
        }

        // A file may state billions of images, and the extent below adds them
        // up one by one, so a size past what a level can have is refused from
        // an estimate first.
        for (key, images, image, overlap) in
            [("IMAGENUMBER_X", images_x, image_w0, overlap_x0), ("IMAGENUMBER_Y", images_y, image_h0, overlap_y0)]
        {
            let overlaps = f64::from((images - 1) / divisions);
            let size = (f64::from(images) * f64::from(image) - overlaps * overlap) / f64::from(level_0_image_concat);
            if size > f64::from(u32::MAX) + 1.0 {
                return Err(too_large(key, images, size));
            }
        }

        let base_w = base_extent(images_x, divisions, image_w0 as f64, overlap_x0);
        let base_h = base_extent(images_y, divisions, image_h0 as f64, overlap_y0);
        if base_w <= 0 || base_h <= 0 {
            return Err(Error::InvalidFormat(format!(
                "MIRAX computed non-positive base dims: {base_w} x {base_h}"
            )));
        }

        let has_position_buffer = manifest
            .hierarchical
            .nonhier_layers
            .iter()
            .any(|n| n.name == "VIMSLIDE_POSITION_BUFFER" || n.name == "StitchingIntensityLayer");
        let has_overlap = overlap_x0 != 0.0 || overlap_y0 != 0.0;
        let has_subtile_path = has_position_buffer || has_overlap;

        let mut total_exp: u32 = 0;
        let mut levels: Vec<PyramidLevel> = Vec::with_capacity(sections.len());
        for (i, s) in sections.iter().enumerate() {
            let exp = s.concat_factor.unwrap_or(0);
            if i > 0 && exp == 0 {
                return Err(Error::InvalidFormat(format!(
                    "MIRAX [{}] IMAGE_CONCAT_FACTOR=0 \
                     (only level 0 may have a 0 exponent)",
                    s.section
                )));
            }
            total_exp = total_exp.checked_add(exp).ok_or_else(|| {
                Error::InvalidFormat(format!(
                    "MIRAX cumulative IMAGE_CONCAT_FACTOR exponent overflowed at [{}]",
                    s.section
                ))
            })?;
            if total_exp >= 30 {
                return Err(Error::InvalidFormat(format!(
                    "MIRAX cumulative IMAGE_CONCAT_FACTOR exponent too large: {total_exp}"
                )));
            }
            let image_concat: u32 = 1u32 << total_exp;

            let image_w = require_u32(s.digitizer_width, &s.section, "DIGITIZER_WIDTH")?;
            let image_h = require_u32(s.digitizer_height, &s.section, "DIGITIZER_HEIGHT")?;
            let overlap_x = s.overlap_x.unwrap_or(0.0);
            let overlap_y = s.overlap_y.unwrap_or(0.0);
            let format = s
                .image_format
                .clone()
                .ok_or_else(|| missing(&s.section, "IMAGE_FORMAT"))?;
            let fill_rgb = bgr_to_rgb(s.fill_color_bgr.unwrap_or(0));

            let positions_per_image = (image_concat / divisions).max(1);

            let tiles_per_image = if has_subtile_path {
                positions_per_image
            } else {
                1
            };

            let tile_w = image_w as f64 / tiles_per_image as f64;
            let tile_h = image_h as f64 / tiles_per_image as f64;

            let width = base_w as u64 / image_concat as u64;
            let height = base_h as u64 / image_concat as u64;
            for (key, images, size) in [("IMAGENUMBER_X", images_x, width), ("IMAGENUMBER_Y", images_y, height)] {
                if u32::try_from(size).is_err() {
                    return Err(too_large(key, images, size as f64));
                }
            }
            let downsample = image_concat as f64 / level_0_image_concat as f64;

            levels.push(PyramidLevel {
                level: i as u32,
                width,
                height,
                image_concat,
                downsample,
                image_width: image_w,
                image_height: image_h,
                tiles_per_image,
                tile_w,
                tile_h,
                image_format: format,
                fill_rgb,
                mpp_x: s.mpp_x,
                mpp_y: s.mpp_y,
                overlap_x,
                overlap_y,
            });
        }

        Ok(Self {
            levels,
            level_0_image_concat,
            image_divisions: divisions,
            images_across: images_x,
            images_down: images_y,
            has_subtile_path,
        })
    }

    /// Convenience accessor for the level-0 entry.
    pub fn level0(&self) -> &PyramidLevel {
        &self.levels[0]
    }
}

fn collect_level_sections(
    manifest: &Manifest,
    zoom_layer_idx: u32,
    expected_levels: u32,
) -> Result<Vec<&crate::manifest::LayerLevel>> {
    let mut out = Vec::with_capacity((expected_levels as usize).min(manifest.layer_levels.len()));
    for level_idx in 0..expected_levels {
        let key = (zoom_layer_idx, level_idx);
        let section = manifest.layer_levels.get(&key).ok_or_else(|| {
            Error::InvalidFormat(format!(
                "MIRAX manifest missing [LAYER_{zoom_layer_idx}_LEVEL_{level_idx}_SECTION]"
            ))
        })?;
        out.push(section);
    }
    Ok(out)
}

fn require_u32(v: Option<u32>, section: &str, key: &str) -> Result<u32> {
    let v = v.ok_or_else(|| missing(section, key))?;
    if v == 0 {
        return Err(Error::InvalidFormat(format!(
            "MIRAX [{section}] {key}=0"
        )));
    }
    Ok(v)
}

fn too_large(key: &str, images: u32, size: f64) -> Error {
    Error::InvalidFormat(format!(
        "MIRAX [GENERAL] {key}={images} makes the slide {size:.0} pixels long, and a level has at most {}",
        u32::MAX
    ))
}

fn missing(section: &str, key: &str) -> Error {
    Error::InvalidFormat(format!("MIRAX [{section}] missing {key}"))
}

/// `0xBB_GG_RR` -> `0xRR_GG_BB`.
fn bgr_to_rgb(bgr: u32) -> u32 {
    ((bgr & 0x00FF_0000) >> 16) | (bgr & 0x0000_FF00) | ((bgr & 0x0000_00FF) << 16)
}

/// Sum of per-sub-tile widths (or heights) along one axis.
///
/// Each sub-tile contributes `image_w` pixels except those sitting on
/// an interior camera-frame boundary, which lose `overlap` pixels of
/// extent. The very last sub-tile keeps its full width (no neighbour
/// to overlap with).
///
/// For `images = 352, divisions = 4, image_w = 340, overlap = 120`
/// this yields `109_240`, the level-0 width of the CMU-1 test slide.
///
/// The sum is the one that adding the sub-tiles up from the first to the
/// last comes to, each addition rounded as a 64-bit float rounds it, since an
/// overlap may be a fraction that no float holds. A manifest may state
/// billions of sub-tiles, so they are not added one at a time. See
/// [`exact_sum`] and [`accumulate`].
fn base_extent(images: u32, divisions: u32, image_w: f64, overlap: f64) -> i64 {
    if divisions == 0 || images == 0 {
        return 0;
    }
    // Every frame but the last ends in a sub-tile that loses the overlap,
    // after `divisions - 1` whole ones. The sub-tiles after the last of
    // those are whole.
    let frames = (images - 1) / divisions;
    let rest = images - frames * divisions;
    let narrow = image_w - overlap;
    let whole = frames * (divisions - 1) + rest;
    let total = exact_sum(image_w, whole, narrow, frames).unwrap_or_else(|| {
        let total = accumulate(0.0, image_w, divisions - 1, narrow, u64::from(frames));
        accumulate(total, 0.0, 0, image_w, u64::from(rest))
    });
    total as i64
}

/// What adding `a` up `a_count` times and `b` up `b_count` times comes to,
/// one at a time and in any order, where no addition on the way rounds, or
/// `None` where one may.
///
/// Where both are whole multiples of one power of two, so is every sum on the
/// way. A 64-bit float holds each such multiple up to 2^53 of them, so the
/// additions are exact while the largest sum stays within that, and the
/// products are the same number. An overlap of whole pixels at the base
/// level, or of halves of them down the levels, is such a multiple.
fn exact_sum(a: f64, a_count: u32, b: f64, b_count: u32) -> Option<f64> {
    let scale = (0..=52).map(|bits| (1u64 << bits) as f64).find(|scale| (a * scale).fract() == 0.0 && (b * scale).fract() == 0.0)?;
    let (a_count, b_count) = (f64::from(a_count), f64::from(b_count));
    // Half of what a float holds, which leaves room for this estimate's own
    // rounding.
    let largest = (a_count * a.abs() + b_count * b.abs()) * scale;
    (largest <= (1u64 << 52) as f64).then_some(a_count * a + b_count * b)
}

/// `total` after `rounds` rounds of adding `step` to it `run` times and then
/// `last` once, each addition rounded as it is when made alone.
///
/// # How rounds are skipped
///
/// The floats between one power of two and the next are evenly spaced. While
/// a sum stays among them, an addition moves it a whole number of spaces, the
/// nearest to what is added. That number is the same every time, except that
/// an addend that ends exactly half a space on moves to the even neighbour.
/// The sum is even from then on, so the next round moves as that one did.
///
/// So once two rounds in a row have stayed between the same two powers of
/// two, the second one tells what every later round adds, at its peak and at
/// its end, for as long as both stay there, and [`skip`] takes those rounds
/// in one step.
///
/// A round that crosses a power of two is added up as written. An overlap that
/// moves a round on by less than a hundredth of its frame is refused before it
/// gets here, so no more than about a hundred rounds cross the same one.
fn accumulate(mut total: f64, step: f64, run: u32, last: f64, mut rounds: u64) -> f64 {
    // Whether the round before stayed between two powers of two.
    let mut steady = false;
    while rounds > 0 {
        let start = total;
        let peak = match run {
            0 => start,
            // Finding how many rounds to skip takes a search of up to
            // `PROBES` probes, so a run no longer than that is added up.
            1..=PROBES => (0..run).fold(start, |sum, _| sum + step),
            _ => accumulate(start, 0.0, 0, step, u64::from(run)),
        };
        total = peak + last;
        rounds -= 1;
        let (from, top, to) = (start.to_bits(), peak.to_bits(), total.to_bits());
        // A round that changes nothing changes nothing the next time.
        if to == from {
            break;
        }
        // Three floats lie between the same two powers of two where their
        // sign and exponent are the same, and the run rises or falls all
        // the way, so its ends bound it.
        let within = ((from ^ top) | (top ^ to)) >> MANTISSA_BITS == 0;
        if within && steady && rounds > 0 && start.is_normal() {
            let skipped;
            (total, skipped) = skip(from, top, to, rounds);
            rounds -= skipped;
        }
        steady = within;
    }
    total
}

/// The bits of a float that count its spaces above the power of two below
/// it, and the mask of them.
const MANTISSA_BITS: u32 = 52;
const MANTISSA: u64 = (1 << MANTISSA_BITS) - 1;

/// The most probes the search in [`skip`] makes, one for each bit of a count
/// of rounds.
const PROBES: u32 = u64::BITS;

/// The sum after as many of the next `rounds` rounds as stay between the
/// powers of two the last one did, and how many those are. The last round
/// went from the bits `from` up or down to `top` and ended at `to`, all three
/// between the same two powers, as the round before it did.
///
/// It is kept out of the loop of [`accumulate`] and hands a float back, so
/// that the loop's sum stays in a float register from one round to the next.
#[cold]
#[inline(never)]
fn skip(from: u64, top: u64, to: u64, rounds: u64) -> (f64, u64) {
    // How many spaces each lies from zero, how far a round rises or falls on
    // its way, and how far on it ends.
    let spaces = |bits: u64| i128::from(bits & MANTISSA | 1 << MANTISSA_BITS);
    let (rise, net, end) = (spaces(top) - spaces(from), spaces(to) - spaces(from), spaces(to));
    // A sum that lands on the power of two itself may have come from below
    // it, where the floats lie closer, so it is not foretold.
    let inside = |at: i128| (1 << MANTISSA_BITS) < at && at < (2 << MANTISSA_BITS);
    // Whether the next `n` rounds stay inside, which the first and the last
    // of them tell, since each moves as far as the others.
    let stays = |n: u64| {
        let far = end + i128::from(n - 1) * net;
        [end + rise, end + net, far + rise, far + net].into_iter().all(inside)
    };
    let (mut most, mut past) = (0, rounds);
    while most < past {
        let n = most + (past - most).div_ceil(2);
        if stays(n) {
            most = n;
        } else {
            past = n - 1;
        }
    }
    (f64::from_bits(to & !MANTISSA | (end + i128::from(most) * net) as u64 & MANTISSA), most)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_extent_cmu1_x() {
        // images_x = 352, divisions = 4, image_w = 340, overlap_x = 120
        // -> 88 boundary sub-tiles, last one keeps full width, 87 reduced.
        // 352*340 - 87*120 = 119680 - 10440 = 109240.
        assert_eq!(base_extent(352, 4, 340.0, 120.0), 109_240);
    }

    #[test]
    fn base_extent_cmu1_y() {
        // images_y = 976, divisions = 4, image_h = 256, overlap_y = 120
        // -> 244 boundary sub-tiles, last one keeps full height, 243 reduced.
        // 976*256 - 243*120 = 249856 - 29160 = 220696.
        assert_eq!(base_extent(976, 4, 256.0, 120.0), 220_696);
    }

    /// CMU-1 re-saved at 1/16 records its 120 px overlap as 7.5 of its own
    /// pixels, so its level 0 has the size of the original's 1/16 level.
    #[test]
    fn a_resaved_level_0_scales_its_overlap() {
        let ini = "[GENERAL]\nIMAGENUMBER_X = 352\nIMAGENUMBER_Y = 976\n\
                   CameraImageDivisionsPerSide = 4\n\n\
                   [HIERARCHICAL]\nINDEXFILE = Index.dat\nPAGEELEMENTCOUNT = 128\nPAGELENGTH = 2048\n\
                   HIER_COUNT = 1\nNONHIER_COUNT = 0\nHIER_0_NAME = Slide zoom level\n\
                   HIER_0_COUNT = 2\nHIER_0_SECTION = LAYER_0_SECTION\n\
                   HIER_0_VAL_0_SECTION = LAYER_0_LEVEL_0_SECTION\n\
                   HIER_0_VAL_1_SECTION = LAYER_0_LEVEL_1_SECTION\n\n\
                   [DATAFILE]\nFILE_COUNT = 1\nFILE_0 = Data0000.dat\n\n\
                   [LAYER_0_LEVEL_0_SECTION]\nDIGITIZER_WIDTH = 340\nDIGITIZER_HEIGHT = 256\n\
                   OVERLAP_X = 7.5\nOVERLAP_Y = 7.5\nIMAGE_FORMAT = JPEG\nIMAGE_CONCAT_FACTOR = 4\n\n\
                   [LAYER_0_LEVEL_1_SECTION]\nDIGITIZER_WIDTH = 340\nDIGITIZER_HEIGHT = 256\n\
                   OVERLAP_X = 3.75\nOVERLAP_Y = 3.75\nIMAGE_FORMAT = JPEG\nIMAGE_CONCAT_FACTOR = 1\n";
        let p = Pyramid::from_manifest(&crate::manifest::parse(ini).expect("parse")).expect("pyramid");
        assert_eq!(p.level_0_image_concat, 16);
        // The camera-image extent of `base_extent_cmu1_x` and `_y`.
        assert_eq!((p.levels[0].width, p.levels[0].height), (109_240 / 16, 220_696 / 16));
        assert_eq!(p.levels[0].downsample, 1.0);
        assert_eq!((p.levels[1].width, p.levels[1].height), (109_240 / 32, 220_696 / 32));
        assert_eq!(p.levels[1].downsample, 2.0);
    }

    /// A level's size is a `u32`, so a slide that states more is refused rather
    /// than opened at what is left of the number, and before its images are
    /// added up.
    #[test]
    fn a_slide_past_the_largest_size_is_refused() {
        let pyramid = |down: u32, height: u32, concat: u32| {
            let ini = format!(
                "[GENERAL]\nIMAGENUMBER_X = 4\nIMAGENUMBER_Y = {down}\nCameraImageDivisionsPerSide = 4\n\
                 [HIERARCHICAL]\nINDEXFILE = Index.dat\nPAGEELEMENTCOUNT = 128\nHIER_COUNT = 1\n\
                 NONHIER_COUNT = 0\nHIER_0_NAME = Slide zoom level\nHIER_0_COUNT = 1\n\
                 HIER_0_SECTION = LAYER_0_SECTION\nHIER_0_VAL_0_SECTION = LAYER_0_LEVEL_0_SECTION\n\
                 [DATAFILE]\nFILE_COUNT = 1\nFILE_0 = Data0000.dat\n\
                 [LAYER_0_LEVEL_0_SECTION]\nDIGITIZER_WIDTH = 256\nDIGITIZER_HEIGHT = {height}\n\
                 IMAGE_FORMAT = JPEG\nIMAGE_CONCAT_FACTOR = {concat}\n"
            );
            Pyramid::from_manifest(&crate::manifest::parse(&ini).expect("parse"))
        };
        // 65,537 x 65,535 is the largest `u32`.
        assert_eq!(pyramid(65_535, 65_537, 0).unwrap().levels[0].height, u64::from(u32::MAX));
        assert_eq!(pyramid(65_536, 65_536, 1).unwrap().levels[0].height, 1 << 31);
        for (down, height) in [(65_536, 65_536), (1 << 30, 256), (u32::MAX, 65_536)] {
            let why = pyramid(down, height, 0).unwrap_err().to_string();
            assert!(why.contains(&format!("IMAGENUMBER_Y={down}")), "{why}");
        }
    }

    /// An overlap that is no number is refused by name, whatever the number of
    /// images. One camera frame has no overlap to sum, and opened with it.
    #[test]
    fn an_overlap_that_is_no_number_is_refused() {
        let pyramid = |across: u32, overlap: &str| {
            let ini = format!(
                "[GENERAL]\nIMAGENUMBER_X = {across}\nIMAGENUMBER_Y = 4\nCameraImageDivisionsPerSide = 4\n\
                 [HIERARCHICAL]\nINDEXFILE = Index.dat\nPAGEELEMENTCOUNT = 128\nHIER_COUNT = 1\n\
                 NONHIER_COUNT = 0\nHIER_0_NAME = Slide zoom level\nHIER_0_COUNT = 1\n\
                 HIER_0_SECTION = LAYER_0_SECTION\nHIER_0_VAL_0_SECTION = LAYER_0_LEVEL_0_SECTION\n\
                 [DATAFILE]\nFILE_COUNT = 1\nFILE_0 = Data0000.dat\n\
                 [LAYER_0_LEVEL_0_SECTION]\nDIGITIZER_WIDTH = 256\nDIGITIZER_HEIGHT = 256\n\
                 OVERLAP_X = {overlap}\nIMAGE_FORMAT = JPEG\nIMAGE_CONCAT_FACTOR = 0\n"
            );
            Pyramid::from_manifest(&crate::manifest::parse(&ini).expect("parse"))
        };
        assert_eq!(pyramid(8, "16").unwrap().levels[0].width, 8 * 256 - 16);
        for across in [4, 8] {
            for overlap in ["NaN", "inf", "-inf"] {
                let why = pyramid(across, overlap).unwrap_err().to_string();
                assert!(why.contains("OVERLAP_X"), "{across} images, {overlap}: {why}");
            }
        }
    }

    /// Frames that hardly move on, or move back, are refused by name. A slide
    /// one frame long has no step from one to the next, and opens with any
    /// overlap.
    #[test]
    fn frames_that_hardly_move_on_are_refused() {
        let pyramid = |across: u32, down: u32, (x, y): (f64, f64), concat: u32| {
            let ini = format!(
                "[GENERAL]\nIMAGENUMBER_X = {across}\nIMAGENUMBER_Y = {down}\nCameraImageDivisionsPerSide = 4\n\
                 [HIERARCHICAL]\nINDEXFILE = Index.dat\nPAGEELEMENTCOUNT = 128\nHIER_COUNT = 1\n\
                 NONHIER_COUNT = 0\nHIER_0_NAME = Slide zoom level\nHIER_0_COUNT = 1\n\
                 HIER_0_SECTION = LAYER_0_SECTION\nHIER_0_VAL_0_SECTION = LAYER_0_LEVEL_0_SECTION\n\
                 [DATAFILE]\nFILE_COUNT = 1\nFILE_0 = Data0000.dat\n\
                 [LAYER_0_LEVEL_0_SECTION]\nDIGITIZER_WIDTH = 250\nDIGITIZER_HEIGHT = 200\n\
                 OVERLAP_X = {x:?}\nOVERLAP_Y = {y:?}\nIMAGE_FORMAT = JPEG\nIMAGE_CONCAT_FACTOR = {concat}\n"
            );
            Pyramid::from_manifest(&crate::manifest::parse(&ini).expect("parse"))
        };
        // Frames of 1000 x 800 pixels.
        for overlap in [-500.0, 0.0, 120.0, 500.0, 990.0] {
            let slide = pyramid(400, 4, (overlap, 0.0), 0).expect("a slide");
            assert_eq!(slide.levels[0].width, (1000.0 + 99.0 * (1000.0 - overlap)) as u64);
        }
        for overlap in [990.5, 1000.0 - 1e-9, 1000.0, 1000.5, 1e300] {
            let why = pyramid(5, 4, (overlap, 0.0), 0).unwrap_err().to_string();
            assert!(why.contains("OVERLAP_X"), "{overlap}: {why}");
        }
        for overlap in [792.5, 800.0, 900.0] {
            let why = pyramid(4, 8, (0.0, overlap), 0).unwrap_err().to_string();
            assert!(why.contains("OVERLAP_Y"), "{overlap}: {why}");
        }
        // A re-saved slide states the overlap in its own pixels.
        assert!(pyramid(400, 4, (990.0 / 8.0, 0.0), 3).is_ok());
        assert!(pyramid(400, 4, (990.5 / 8.0, 0.0), 3).unwrap_err().to_string().contains("OVERLAP_X"));
        assert_eq!(pyramid(4, 4, (1000.0, 900.0), 0).expect("one frame").levels[0].width, 1000);
    }

    /// What the sub-tiles of an axis come to when added up one at a time,
    /// which is what [`base_extent`] stands for.
    fn one_by_one(images: u32, divisions: u32, image_w: f64, overlap: f64) -> f64 {
        let mut total = 0.0;
        for i in 0..images {
            let on_boundary = (i % divisions) == divisions - 1;
            total += if !on_boundary || i + 1 == images { image_w } else { image_w - overlap };
        }
        total
    }

    /// `total` after `rounds` rounds of `run` additions of `step` and one of
    /// `last`, each made alone.
    fn round_by_round(mut total: f64, step: f64, run: u32, last: f64, rounds: u64) -> f64 {
        for _ in 0..rounds {
            for _ in 0..run {
                total += step;
            }
            total += last;
        }
        total
    }

    /// Numbers that look drawn by chance and are the same on every run.
    struct Dice(u64);

    impl Dice {
        fn roll(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// A number below `n`.
        fn below(&mut self, n: u64) -> u64 {
            self.roll() % n
        }

        /// A fraction from 0 up to 1.
        fn fraction(&mut self) -> f64 {
            (self.roll() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// An extent is what its sub-tiles add up to one at a time, to the last
    /// bit, whether the overlap is whole pixels, a binary fraction, a decimal
    /// one that no float holds, negative, more than a sub-tile, or within a
    /// hair of the whole frame, where the sum rises and falls across the
    /// same powers of two round after round.
    #[test]
    fn an_extent_is_what_adding_its_sub_tiles_up_comes_to() {
        let mut dice = Dice(0x9E37_79B9_7F4A_7C15);
        for case in 0..6000 {
            let divisions = 1 + dice.below(12) as u32;
            let images = 1 + dice.below(if case % 50 == 0 { 200_000 } else { 3000 }) as u32;
            let image = 1 + dice.below(700) as u32;
            let (image_w, frame) = (f64::from(image), f64::from(image * divisions));
            let hair = [1e-3, 1e-7, 1e-10, 1.0 / (1u64 << 40) as f64, frame * f64::EPSILON][dice.below(5) as usize];
            let overlap = match case % 8 {
                0 => dice.below(2 * u64::from(image * divisions) + 1) as f64,
                1 => dice.below(4096) as f64 / (1u64 << dice.below(11)) as f64,
                2 => dice.below(3000) as f64 / [10.0, 100.0, 1000.0][dice.below(3) as usize],
                3 => (3.0 * dice.fraction() - 1.0) * frame,
                4 => frame - hair,
                5 => frame + hair,
                6 => image_w - hair,
                _ => -dice.fraction() * image_w,
            };
            let want = one_by_one(images, divisions, image_w, overlap);
            let what = format!("{images} images of {image_w} px, {divisions} to a frame, overlap {overlap:?}");
            assert_eq!(base_extent(images, divisions, image_w, overlap), want as i64, "{what}");
            // Both ways of summing agree with it, where the exact one
            // answers at all.
            let (frames, narrow) = ((images - 1) / divisions, image_w - overlap);
            let rest = images - frames * divisions;
            let skipped = accumulate(accumulate(0.0, image_w, divisions - 1, narrow, u64::from(frames)), 0.0, 0, image_w, u64::from(rest));
            assert_eq!(skipped.to_bits(), want.to_bits(), "{what}: {skipped:?} for {want:?}");
            if let Some(exact) = exact_sum(image_w, frames * (divisions - 1) + rest, narrow, frames) {
                assert_eq!(exact.to_bits(), want.to_bits(), "{what}: {exact:?} for {want:?}");
            }
        }
    }

    /// Whole-pixel overlaps and their halves down the levels, which are what
    /// scanners write, are summed exactly, with no addition made.
    #[test]
    fn overlaps_of_binary_fractions_are_summed_exactly() {
        for (image, overlap) in [(340.0, 120.0), (338.0, 140.0), (347.0, 96.0), (340.0, 7.5 * 16.0), (256.0, 0.0), (254.0, 0.2734375)] {
            for images in [1, 4, 352, 976, 100_000] {
                let frames = (images - 1) / 4;
                assert!(exact_sum(image, images - frames, image - overlap, frames).is_some(), "{images} of {image}, overlap {overlap}");
            }
        }
        // A sum past what a float counts exactly is not, and nor is a
        // fraction that no float holds.
        assert_eq!(exact_sum(3.0, 1 << 31, 1.0, 1 << 31), Some((1u64 << 33) as f64));
        assert_eq!(exact_sum((1u64 << 40) as f64, 1 << 20, 1.0, 1), None);
        assert_eq!(exact_sum(340.0, 3, 340.0 - 0.1, 1), None);
    }

    /// Rounds are skipped to the same bits that adding them up comes to,
    /// for steps of any size and sign, for sums that fall through zero, and
    /// for steps that end exactly half a space between two floats, where an
    /// addition rounds to the even one.
    #[test]
    fn skipped_rounds_come_to_what_adding_them_up_does() {
        let mut dice = Dice(0x2545_F491_4F6C_DD1D);
        for case in 0..900 {
            let signed = |x: f64, dice: &mut Dice| if dice.below(3) == 0 { -x } else { x };
            // A power of two for the sum to start near, and steps of whole
            // or half spaces of the floats there, or of any size.
            let power = dice.below(60) as i32 - 20;
            let space = 2f64.powi(power - 52);
            let step_of = |dice: &mut Dice| match dice.below(4) {
                0 => (2 * dice.below(1 << 20) + 1) as f64 * space / 2.0,
                1 => dice.below(1 << 12) as f64 * space,
                2 => dice.fraction() * 2f64.powi(power - dice.below(30) as i32),
                _ => dice.fraction() * 2f64.powi(power - 45 + dice.below(8) as i32),
            };
            let (step, last) = (signed(step_of(&mut dice), &mut dice), signed(step_of(&mut dice), &mut dice));
            let start = signed((0.25 + 3.0 * dice.fraction()) * 2f64.powi(power), &mut dice);
            let start = if case % 7 == 0 { 0.0 } else { start };
            let run = [0, 0, 1, 2, 3, 7, 64, 65, 200][dice.below(9) as usize];
            let rounds = 1 + dice.below(400_000 / (u64::from(run) + 1));
            let want = round_by_round(start, step, run, last, rounds);
            let got = accumulate(start, step, run, last, rounds);
            assert_eq!(got.to_bits(), want.to_bits(), "from {start:?}, {rounds} rounds of {run} x {step:?} and {last:?}: {got:?} for {want:?}");
        }
        // A sum that falls onto a power of two itself comes from a little
        // below it, where the floats lie half as far apart, so it lands on
        // one of those, and one that rises onto the next power lands there.
        let space = f64::EPSILON;
        for (start, last) in [
            (1.0 + 3000.0 * space, -3.4 * space),
            (1.0 + 3000.0 * space, -3.25 * space),
            (1.0 + 3000.0 * space, -3.5 * space),
            (1.0 + 3000.0 * space, -3.0 * space),
            (-1.0 - 3000.0 * space, 3.4 * space),
            (2.0 - 3000.0 * space, 3.4 * space),
            (2.0 - 3000.0 * space, 3.0 * space),
        ] {
            for rounds in 997..=1003 {
                let (want, got) = (round_by_round(start, 0.0, 0, last, rounds), accumulate(start, 0.0, 0, last, rounds));
                assert_eq!(got.to_bits(), want.to_bits(), "from {start:?}, {rounds} rounds of {last:?}: {got:?} for {want:?}");
            }
        }
    }

    /// A manifest may state billions of sub-tiles, and their extent is still
    /// what adding them up one at a time comes to, which for an overlap that
    /// no float holds is not what multiplying comes to. The sums were added
    /// up once, and are not again here, where they would take minutes.
    #[test]
    fn billions_of_sub_tiles_are_not_added_one_at_a_time() {
        let (done, wait) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for (images, divisions, image_w, overlap, want) in [
                (4_000_000_000u32, 2, 1.0, 0.1, 3_800_000_127i64),
                (u32::MAX, 1, 1.0, 0.0, 4_294_967_295),
                (4_000_000_000, 3, 1.0, 0.3, 3_599_999_924),
                (1_000_000_000, 7, 4.0, 2.9999999, 3_571_428_578),
                (3_000_000_000, 1, 1.0, 0.0000001, 2_999_999_878),
                (2_000_000_000, 2, 2.0, 0.7, 3_300_000_045),
                (4_000_000_000, 4, 1.0, 3.3, 700_000_007),
                (4_000_000_000, 2, 1.0, 1.999, 2_000_001),
                (4_000_000_000, 1_000_000, 1.0, 0.1, 3_999_999_600),
                (4_000_000_000, 2, 1.0, 2.5, -999_999_997),
                (4_000_000_000, 4_000_000_000, 1.0, 0.5, 4_000_000_000),
                (3_000_000_000, 2, 1.0, -0.1, 3_149_999_914),
                (4_000_000_000, 2, 1.0, 0.5, 3_000_000_000),
                (123_456_789, 4, 34.0, 12.3, 3_817_901_200),
            ] {
                assert_eq!(base_extent(images, divisions, image_w, overlap), want, "{images} images, overlap {overlap}");
            }
            done.send(()).expect("the test waits");
        });
        wait.recv_timeout(std::time::Duration::from_secs(60)).expect("the extents were added up one sub-tile at a time, or one was wrong");
    }

    #[test]
    fn base_extent_no_overlap_is_just_product() {
        assert_eq!(base_extent(8, 4, 100.0, 0.0), 800);
    }

    #[test]
    fn base_extent_short_images() {
        assert_eq!(base_extent(0, 4, 100.0, 10.0), 0);
        assert_eq!(base_extent(1, 4, 100.0, 10.0), 100);
    }

    #[test]
    fn bgr_to_rgb_swap() {
        // BGR 0x00_80_FF_00 (red=0, green=255, blue=128) -> RGB 0x00_00_FF_80.
        // Pure red BGR=0x0000FF -> RGB=0xFF0000.
        assert_eq!(bgr_to_rgb(0x00_00_00_FF), 0x00_FF_00_00);
        assert_eq!(bgr_to_rgb(0x00_FF_00_00), 0x00_00_00_FF);
        assert_eq!(bgr_to_rgb(0x00_80_80_80), 0x00_80_80_80);
        // Real-world fluorescence fill (gray 0x80_80_80) round-trips.
    }
}
