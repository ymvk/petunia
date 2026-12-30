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
fn base_extent(images: u32, divisions: u32, image_w: f64, overlap: f64) -> i64 {
    if divisions == 0 || images == 0 {
        return 0;
    }
    let last = images - 1;
    let mut total: f64 = 0.0;
    for i in 0..images {
        let on_boundary = (i % divisions) == divisions - 1;
        if !on_boundary || i == last {
            total += image_w;
        } else {
            total += image_w - overlap;
        }
    }
    total as i64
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
