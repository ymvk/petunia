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
/// `RGB` is colour, with a fourth sample as alpha, and so is `YCbCr` when the
/// image codec that stores it (`rgb_codec`) converts it. Every other meaning
/// is read as the samples the file stores, one as grey and several as
/// channels. The inks of `CMYK`, the axes of `CIELab`, or `MINISBLACK` with
/// extra samples are not the red, green and blue that a colour label promises.
///
/// A `PALETTE` page never comes here, as it is expanded to RGB, or its indices
/// are read as `MINISBLACK` samples.
pub(crate) fn derive_photometric(photometric: u16, samples: u32, rgb_codec: bool) -> (Photometric, bool) {
    let stored = if samples == 1 { Photometric::Grayscale } else { Photometric::Multichannel };
    match photometric {
        tags::PHOTO_RGB => (Photometric::from_samples(samples), false),
        tags::PHOTO_YCBCR if rgb_codec => (Photometric::from_samples(samples), false),
        tags::PHOTO_MINISWHITE => (stored, true),
        _ => (stored, false),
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
        let stored = |photometric, samples| derive_photometric(photometric, samples, false);
        assert_eq!(stored(tags::PHOTO_MINISBLACK, 1), (Photometric::Grayscale, false));
        assert_eq!(stored(tags::PHOTO_MINISWHITE, 1), (Photometric::Grayscale, true));
        assert_eq!(stored(tags::PHOTO_RGB, 3), (Photometric::Rgb, false));
        assert_eq!(stored(tags::PHOTO_RGB, 4), (Photometric::Rgba, false));
        assert_eq!(stored(tags::PHOTO_RGB, 5), (Photometric::Multichannel, false));
        assert_eq!(derive_photometric(tags::PHOTO_YCBCR, 3, true), (Photometric::Rgb, false));
        assert_eq!(derive_photometric(tags::PHOTO_YCBCR, 1, true), (Photometric::Grayscale, false));
        // Samples that are not red, green and blue are channels.
        for (photometric, samples) in [(tags::PHOTO_MINISBLACK, 3), (tags::PHOTO_MINISBLACK, 4), (tags::PHOTO_CMYK, 4), (tags::PHOTO_YCBCR, 3), (8, 3)] {
            assert_eq!(stored(photometric, samples), (Photometric::Multichannel, false), "{photometric}, {samples}");
        }
    }

    #[test]
    fn c_axis() {
        assert!(petunia_core::AxisExtent::of(1).is_absent());
        assert_eq!(petunia_core::AxisExtent::of(3).size, 3);
    }
}
