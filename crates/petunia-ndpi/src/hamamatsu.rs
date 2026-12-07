// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Hamamatsu-specific metadata aggregation.
//!
//! NDPI does not pack slide metadata into one description blob; each field
//! lives in its own private TIFF tag. Those tags are parsed into [`ParsedIfd`],
//! and this module lifts them into a flat [`Metadata`] bag under both the
//! standardised `petunia.*` keys and the raw `hamamatsu.*` ones.
//!
//! # Standardised keys populated
//!
//! - [`metadata::VENDOR`] is always `"hamamatsu"`.
//! - [`metadata::OBJECTIVE_POWER`] comes from `SourceLens` on the base IFD.
//! - [`metadata::MPP_X`] and [`metadata::MPP_Y`] come from the base IFD's
//!   resolution tags interpreted under `ResolutionUnit`, so a caller reading
//!   the pixel size gets the base-resolution scan scale.
//! - [`metadata::COMMENT`] comes from a non-empty `ImageDescription` on the
//!   base IFD.
//!
//! # Raw keys
//!
//! Every non-empty private string tag is copied verbatim under
//! `hamamatsu.<field>`, and per-IFD stage offsets appear as
//! `hamamatsu.ifd<i>.x_offset_nm` and its siblings, so callers can inspect
//! focal-plane geometry without reaching into the TIFF layer.

use petunia_core::{Metadata, metadata};

use crate::tiff::{ParsedIfd, tags};

/// Convert an NDPI `XResolution` / `YResolution` + `ResolutionUnit` into
/// microns-per-pixel.
///
/// Returns `None` when the tag set is incomplete or the unit isn't a physical
/// length (`ResolutionUnit = 1`, "no unit").
///
/// NDPI writes resolution as pixels-per-unit. The centimetre unit
/// (`ResolutionUnit = 3`) gives `mpp = 10 000 / pixels_per_cm`, and the inch
/// unit (`2`) gives `mpp = 25 400 / pixels_per_in`.
pub fn resolution_to_mpp(res_pixels_per_unit: f64, unit: Option<u16>) -> Option<f64> {
    if res_pixels_per_unit <= 0.0 {
        return None;
    }
    match unit {
        Some(tags::UNIT_CM) => Some(10_000.0 / res_pixels_per_unit),
        Some(tags::UNIT_INCH) => Some(25_400.0 / res_pixels_per_unit),
        _ => None,
    }
}

/// Build a [`Metadata`] bag from the parsed IFDs of an open NDPI slide.
///
/// The base pyramid IFD, the one with the largest width and `SourceLens > 0`,
/// supplies the standard keys. Raw NDPI strings are lifted
/// from whichever IFD carries each tag; duplicates across IFDs collapse
/// because tag values are globally-unique on NDPI files.
pub fn build_properties(parsed: &[ParsedIfd]) -> Metadata {
    let mut p = Metadata::new();
    p.insert(metadata::VENDOR, "hamamatsu");

    if let Some(base) = base_pyramid(parsed) {
        if let Some(lens) = base.source_lens {
            p.insert(metadata::OBJECTIVE_POWER, format_number(lens));
        }
        if let Some(mpp) = base
            .x_resolution
            .and_then(|r| resolution_to_mpp(r, base.resolution_unit))
        {
            p.insert(metadata::MPP_X, format_number(mpp));
        }
        if let Some(mpp) = base
            .y_resolution
            .and_then(|r| resolution_to_mpp(r, base.resolution_unit))
        {
            p.insert(metadata::MPP_Y, format_number(mpp));
        }
        if let Some(desc) = base.image_description.as_deref().filter(|s| !s.is_empty()) {
            p.insert(metadata::COMMENT, desc);
        }
    }

    let mut insert_if_some = |key: &str, value: Option<&str>| {
        if let Some(v) = value.filter(|s| !s.is_empty()) {
            p.insert(key, v);
        }
    };

    for ifd in parsed {
        insert_if_some("hamamatsu.version", ifd.ndpi_version.as_deref());
        insert_if_some("hamamatsu.reference", ifd.ndpi_reference.as_deref());
        insert_if_some("hamamatsu.auth_code", ifd.ndpi_auth_code.as_deref());
        insert_if_some(
            "hamamatsu.scanner_serial",
            ifd.ndpi_scanner_serial.as_deref(),
        );
        insert_if_some("hamamatsu.slide_label", ifd.ndpi_slide_label.as_deref());
    }

    for (i, ifd) in parsed.iter().enumerate() {
        if let Some(v) = ifd.ndpi_x_offset_nm {
            p.insert(format!("hamamatsu.ifd{i}.x_offset_nm"), v.to_string());
        }
        if let Some(v) = ifd.ndpi_y_offset_nm {
            p.insert(format!("hamamatsu.ifd{i}.y_offset_nm"), v.to_string());
        }
        if let Some(v) = ifd.ndpi_z_offset_nm {
            p.insert(format!("hamamatsu.ifd{i}.z_offset_nm"), v.to_string());
        }
        if let Some(v) = ifd.source_lens {
            p.insert(format!("hamamatsu.ifd{i}.source_lens"), format_number(v));
        }
    }

    p
}

fn base_pyramid(parsed: &[ParsedIfd]) -> Option<&ParsedIfd> {
    parsed
        .iter()
        .filter(|p| p.is_pyramid_level())
        .max_by_key(|p| p.width as u64 * p.height as u64)
}

fn format_number(v: f64) -> String {
    // Trim trailing zeros so `20.0` prints as `"20"` but `0.4563` is
    // preserved. The shared `Metadata` API expects string values and
    // callers parse back with `f64::from_str`, so readable output is
    // the preference here.
    let s = format!("{v}");
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mpp_from_cm_resolution() {
        // 21910 pixels/cm ~ 0.4564 µm/pixel.
        let mpp = resolution_to_mpp(21910.0, Some(tags::UNIT_CM)).unwrap();
        assert!((mpp - 0.4564).abs() < 1e-3);
    }

    #[test]
    fn mpp_from_inch_resolution() {
        // 40 000 pixels/inch ~ 0.635 µm/pixel.
        let mpp = resolution_to_mpp(40_000.0, Some(tags::UNIT_INCH)).unwrap();
        assert!((mpp - 0.635).abs() < 1e-3);
    }

    #[test]
    fn mpp_rejects_no_unit() {
        assert!(resolution_to_mpp(1.0, Some(tags::UNIT_NONE)).is_none());
        assert!(resolution_to_mpp(1.0, None).is_none());
    }

    #[test]
    fn format_number_trims_trailing_zeros() {
        assert_eq!(format_number(20.0), "20");
        assert_eq!(format_number(0.3125), "0.3125");
        assert_eq!(format_number(1.25), "1.25");
    }
}
