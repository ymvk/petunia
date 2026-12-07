// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! TIFF metadata -> petunia pixel model.
//!
//! Generic TIFF is the "arbitrary" tier. `(SampleFormat, BitsPerSample)`
//! selects the dtype across the full u8/u16/u32/i8/i16/i32/f32/f64 matrix,
//! `SamplesPerPixel` is the channel count, and `PhotometricInterpretation`
//! picks the colour meaning. One IFD is one interleaved decode unit, so the
//! channel axis is chunky and Z / T are always absent (see the crate docs).

use petunia_core::{Error, Photometric, Result, SampleType};

use crate::tiff::tags;

/// Map `(SampleFormat, BitsPerSample)` to a [`SampleType`] and validate the
/// channel count.
///
/// Absent `SampleFormat` (value 0) is treated as unsigned int per the TIFF
/// default.
pub(crate) fn sample_layout(sample_format: u16, bits: u8, samples: u8) -> Result<(SampleType, u32)> {
    let st = match (sample_format, bits) {
        (tags::SAMPLE_FMT_UINT, 8) | (0, 8) => SampleType::U8,
        (tags::SAMPLE_FMT_UINT, 16) | (0, 16) => SampleType::U16,
        (tags::SAMPLE_FMT_UINT, 32) | (0, 32) => SampleType::U32,
        (tags::SAMPLE_FMT_INT, 8) => SampleType::I8,
        (tags::SAMPLE_FMT_INT, 16) => SampleType::I16,
        (tags::SAMPLE_FMT_INT, 32) => SampleType::I32,
        (tags::SAMPLE_FMT_IEEE_FLOAT, 32) => SampleType::F32,
        (tags::SAMPLE_FMT_IEEE_FLOAT, 64) => SampleType::F64,
        (sf, b) => {
            return Err(Error::UnsupportedFormat(format!(
                "TIFF SampleFormat={sf} BitsPerSample={b} not supported"
            )));
        }
    };
    if samples == 0 {
        return Err(Error::UnsupportedFormat("TIFF SamplesPerPixel = 0".into()));
    }
    Ok((st, samples as u32))
}

/// Map the TIFF `PhotometricInterpretation` tag to a [`Photometric`] and a
/// flag for whether decoded samples need MINISWHITE inversion.
///
/// - `MINISBLACK` / `RGB` / unknown fall back to `Photometric::from_samples`
///   (1 -> Grayscale, 3 -> Rgb, 4 -> Rgba, else Multichannel), which also picks
///   up RGBA (spp 4 + ExtraSamples) and N-channel rasters.
/// - `MINISWHITE` is grayscale with an inversion flag.
/// - `YCbCr` only appears JPEG-coded here; the codec emits RGB.
/// - `PALETTE` is a deferred follow-up (it would expand 1 channel to 3).
pub(crate) fn derive_photometric(photometric: u16, samples: u32) -> Result<(Photometric, bool)> {
    match photometric {
        tags::PHOTO_MINISWHITE => Ok((Photometric::Grayscale, true)),
        tags::PHOTO_MINISBLACK => Ok((Photometric::from_samples(samples), false)),
        tags::PHOTO_RGB => Ok((Photometric::from_samples(samples), false)),
        tags::PHOTO_YCBCR => Ok((Photometric::Rgb, false)),
        tags::PHOTO_PALETTE => Err(Error::UnsupportedFormat(
            "TIFF PALETTE (photometric 3) not yet supported".into(),
        )),
        // CMYK, CIELab, and friends: fall back to a structural read rather
        // than a hard error, so an N-channel raster still decodes.
        _ => Ok((Photometric::from_samples(samples), false)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtype_matrix() {
        assert_eq!(sample_layout(0, 8, 3).unwrap(), (SampleType::U8, 3));
        assert_eq!(sample_layout(1, 16, 1).unwrap(), (SampleType::U16, 1));
        assert_eq!(sample_layout(2, 16, 1).unwrap(), (SampleType::I16, 1));
        assert_eq!(sample_layout(3, 32, 1).unwrap(), (SampleType::F32, 1));
        assert_eq!(sample_layout(3, 64, 2).unwrap(), (SampleType::F64, 2));
        assert!(sample_layout(2, 64, 1).is_err()); // no i64
        assert!(sample_layout(1, 8, 0).is_err()); // spp 0
    }

    #[test]
    fn photometric_mapping() {
        assert_eq!(derive_photometric(1, 1).unwrap(), (Photometric::Grayscale, false));
        assert_eq!(derive_photometric(0, 1).unwrap(), (Photometric::Grayscale, true));
        assert_eq!(derive_photometric(2, 3).unwrap(), (Photometric::Rgb, false));
        assert_eq!(derive_photometric(2, 4).unwrap(), (Photometric::Rgba, false));
        assert_eq!(derive_photometric(6, 3).unwrap(), (Photometric::Rgb, false));
        assert_eq!(derive_photometric(1, 5).unwrap(), (Photometric::Multichannel, false));
        assert!(derive_photometric(3, 1).is_err()); // palette deferred
    }

    #[test]
    fn c_axis() {
        assert!(petunia_core::AxisExtent::of(1).is_absent());
        assert_eq!(petunia_core::AxisExtent::of(3).size, 3);
    }
}
