// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The pixel vocabulary every buffer and every level is described in.
//!
//! Three orthogonal facts describe a level's samples, and this module owns
//! none of them.
//!
//! - [`SampleType`] names which scalar each sample is, and how wide.
//! - [`ChannelStorage`] says whether a pixel's channels sit together in memory
//!   or in separate planes. It is a cost fact and never changes which channels
//!   a `c`-range selects, only how cheaply the request is served.
//! - [`Photometric`] says what the channels mean for display. Chunky
//!   brightfield is `Interleaved` plus `Rgb`; fluorescence is `Planar` plus
//!   `Multichannel`.
//!
//! [`Array`](crate::Array) carries a `ChannelStorage` as a value rather than
//! in its type, so one buffer type covers both layouts.

/// Underlying scalar type of every channel sample.
///
/// The set covers the dtypes the OME-TIFF and OME-Zarr specs accept that also
/// fit a tile or region buffer. It omits the bool, complex and bytes-string
/// dtypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SampleType {
    U8,
    U16,
    U32,
    I8,
    I16,
    I32,
    F32,
    F64,
}

impl SampleType {
    pub fn bytes(self) -> usize {
        match self {
            Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    pub fn is_signed(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32)
    }

    pub fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    pub fn is_integer(self) -> bool {
        !self.is_float()
    }

    /// Short dtype name, spelled as OME-XML and NGFF spell it.
    pub fn name(self) -> &'static str {
        match self {
            Self::U8 => "uint8",
            Self::U16 => "uint16",
            Self::U32 => "uint32",
            Self::I8 => "int8",
            Self::I16 => "int16",
            Self::I32 => "int32",
            Self::F32 => "float32",
            Self::F64 => "float64",
        }
    }
}

/// The storage layout a level's channels decode from.
///
/// A cost hint only; it never affects which channels a `c`-range selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChannelStorage {
    /// All channels decode together as one unit, as in a chunky RGB JPEG tile.
    ///
    /// Selecting a subset is a post-decode gather; the full group is zero-copy.
    Interleaved,
    /// Each channel decodes independently, one per IFD or per array.
    ///
    /// Selecting a subset reads only those channels' bytes.
    Planar,
}

/// The display interpretation of a level's channels.
///
/// Orthogonal to [`ChannelStorage`]; a backend declares both.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Photometric {
    /// One channel, grayscale.
    Grayscale,
    /// Three channels forming a colour triple.
    ///
    /// These are raw device RGB as the scanner recorded it, with no ICC
    /// transform applied. Any embedded profile is available from
    /// [`crate::Image::icc_profile`], and the `icc` feature converts to sRGB.
    Rgb,
    /// Four channels holding device RGB plus alpha. See [`Photometric::Rgb`].
    Rgba,
    /// Independent channels such as fluorescence or masks, with no implicit
    /// colour.
    Multichannel,
}

impl ChannelStorage {
    /// The layout's name, as every text surface spells it.
    pub fn name(self) -> &'static str {
        match self {
            ChannelStorage::Interleaved => "interleaved",
            ChannelStorage::Planar => "planar",
        }
    }
}

impl std::fmt::Display for ChannelStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::fmt::Display for Photometric {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::fmt::Display for SampleType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl Photometric {
    /// The interpretation's name, as every text surface spells it.
    pub fn name(self) -> &'static str {
        match self {
            Photometric::Grayscale => "grayscale",
            Photometric::Rgb => "rgb",
            Photometric::Rgba => "rgba",
            Photometric::Multichannel => "multichannel",
        }
    }

    /// Interpretation implied by an interleaved sample count.
    ///
    /// One channel is grayscale, three RGB, four RGBA, anything else
    /// multichannel. Backends use this to turn a TIFF-style `SamplesPerPixel`
    /// into a display interpretation.
    pub fn from_samples(samples: u32) -> Self {
        match samples {
            1 => Photometric::Grayscale,
            3 => Photometric::Rgb,
            4 => Photometric::Rgba,
            _ => Photometric::Multichannel,
        }
    }

    /// True when the channels encode an RGB or RGBA colour image.
    pub fn is_color(self) -> bool {
        matches!(self, Photometric::Rgb | Photometric::Rgba)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A name is what `Display` prints, so text output and a format string
    /// cannot spell one value two ways.
    #[test]
    fn a_value_prints_as_its_name() {
        assert_eq!(SampleType::U16.to_string(), "uint16");
        assert_eq!(Photometric::Rgb.to_string(), "rgb");
        assert_eq!(format!("{}", ChannelStorage::Planar), "planar");
        assert_eq!(crate::DimensionOrder::XYCZT.to_string(), "XYCZT");
        assert_eq!(crate::ImageRole::Macro.to_string(), "macro");
    }

    #[test]
    fn sample_type_bytes_matches_native_widths() {
        assert_eq!(SampleType::U8.bytes(), 1);
        assert_eq!(SampleType::U16.bytes(), 2);
        assert_eq!(SampleType::U32.bytes(), 4);
        assert_eq!(SampleType::I8.bytes(), 1);
        assert_eq!(SampleType::I16.bytes(), 2);
        assert_eq!(SampleType::I32.bytes(), 4);
        assert_eq!(SampleType::F32.bytes(), 4);
        assert_eq!(SampleType::F64.bytes(), 8);
    }




    #[test]
    fn photometric_from_samples() {
        assert_eq!(Photometric::from_samples(1), Photometric::Grayscale);
        assert_eq!(Photometric::from_samples(3), Photometric::Rgb);
        assert_eq!(Photometric::from_samples(4), Photometric::Rgba);
        assert_eq!(Photometric::from_samples(5), Photometric::Multichannel);
        assert!(Photometric::Rgb.is_color());
        assert!(!Photometric::Multichannel.is_color());
    }
}
