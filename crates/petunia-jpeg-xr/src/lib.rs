// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A pure-Rust JPEG XR decoder for the whole-slide-histology subset of
//! ITU-T T.832 | ISO/IEC 29199-2.
//!
//! This is the codec behind the compression-4 subblocks `petunia-czi` reads.
//! Its source contains no `unsafe`, and it needs no native dependency.
//!
//! # Structure
//!
//! [`decode_tile_u8`] and [`decode_tile_u16`] are the front door and give the
//! interleaved samples every reader in this workspace wants.
//! [`decode_region_u8`] and [`decode_region_u16`] give those of a rectangle of
//! the image, decoding only the tiles it needs. Four layers sit underneath.
//!
//! 1. [`decode_headers`] dispatches on the leading bytes. An Annex A tag-based
//!    file (`II 0x01BC ...`) flows through [`container`] to locate the embedded
//!    codestream, a bare codestream (`WMPHOTO\0 ...`) is parsed directly, and
//!    `header` parses `CODED_IMAGE()` down to the tile index table.
//! 2. `tile` frames the frequency-mode band packets and their headers.
//! 3. `decode` walks the DC, lowpass, highpass and flexbits bands through
//!    `mb` (macroblock syntax), `vlc` (adaptive code tables) and `model`
//!    (context models), then predicts and dequantizes.
//! 4. `reconstruct` runs the two-level inverse transform and overlap filters
//!    from `transform`, then formats the output.
//!
//! [`with_threads`] sets how many threads one decode may use, which is one
//! unless a caller says so.
//!
//! # Coverage
//!
//! Frequency-mode codestreams with an index table, in `YONLY`, `YUV444`,
//! `YUVK` or `NCOMPONENT` internal colour format, at `BD8`, `BD16`, `BD5` or
//! `BD10` output depth, with overlap mode 0 or 1. Four things are not
//! implemented, being spatial mode, subsampled chroma (`YUV420` and `YUV422`)
//! reconstruction, first-level overlap filtering (overlap mode 2), and the wide
//! and floating-point output depths.
//! Each is a clean [`DecodeError::Unsupported`] rather than wrong pixels.
//!
//! # x86-64-v3
//!
//! On x86_64 the modules that parse and decode a codestream, `header` and
//! steps 2 to 4, are compiled twice, once for the x86-64 baseline and once for
//! x86-64-v3 (AVX2, BMI2, LZCNT and the rest), and each codestream decodes on
//! the second where the CPU has those features.

// The compiler inlines a private function into its only caller, however large
// both are. The `inline(never)` attributes that name the crate root keep the hot
// functions of that kind where they stood when the speed of the decoder was
// measured, which is out of line, but for those the x86-64 copy had inlined.

// The modules `x86_v3_copy!` compiles a second time wrap their items in
// this. Here it passes them through; inside the copy it stamps them.
macro_rules! x86_v3_items {
    ($($items:tt)*) => { $($items)* };
}

// `tile`, `decode` and `reconstruct` are public for the tools that take a
// codestream apart band by band, and are no part of the interface.
#[doc(hidden)]
pub mod decode;
#[doc(hidden)]
pub mod reconstruct;
#[doc(hidden)]
pub mod tile;

pub mod container;
pub mod error;

mod bits;
mod codestream;
mod header;
mod mb;
mod model;
mod output;
mod pixel_format;
mod recycle;
mod stream;
#[cfg(test)]
mod tests;
mod transform;
mod vlc;

petunia_macros::x86_v3_copy! {
    mod v3 = [
        bits, codestream, decode, header, mb, model, pixel_format, reconstruct, stream, tile, transform, vlc,
    ];
    /// Run one codestream through the whole coefficient and reconstruction
    /// pipeline, returning its samples and component count.
    fn decode_codestream = codestream::decode_codestream;
}

pub use error::{DecodeError, Result};
pub use header::{
    BandsPresent, CodedImage, ImageHeader, ImagePlaneHeader, InternalClrFmt, OutputBitDepth, OutputClrFmt, OverlapMode,
    QpSet,
};
pub use output::{Rect, Samples, with_threads};

/// Locate the codestream in `data` (stripping an Annex A container if one is
/// present) and parse its image-layer headers.
pub fn decode_headers(data: &[u8]) -> Result<(CodedImage, &[u8])> {
    let codestream = if container::is_container(data) {
        let ifd = container::parse(data)?;
        container::codestream(data, &ifd)?
    } else {
        data
    };
    Ok((CodedImage::parse(codestream)?, codestream))
}

/// An 8-bit interleaved tile, shaped the way the readers in this workspace
/// consume codec output.
///
/// Mirrors `petunia_jpeg2000::TileU8`.
#[derive(Debug, Clone)]
pub struct TileU8 {
    pub width: u32,
    pub height: u32,
    pub components: u8,
    /// `width * height * components` samples in raster order.
    pub data: Vec<u8>,
}

/// 16-bit variant of [`TileU8`], for the `BD16` codestreams CZI uses for
/// fluorescence.
///
/// `data` is little-endian so consumers can reinterpret it as `&[u16]` without
/// a byte swap on x86 / ARM.
#[derive(Debug, Clone)]
pub struct TileU16 {
    pub width: u32,
    pub height: u32,
    pub components: u8,
    /// `width * height * components * 2` little-endian bytes.
    pub data: Vec<u8>,
}

/// Decode a whole codestream to interleaved samples, in the codestream's own
/// channel order, without committing to an output width.
///
/// [`decode_tile_u8`] and [`decode_tile_u16`] are the usual entry points, and
/// they also fix the output width. All three keep the codestream's channel
/// order, which for colour is red, green, blue whatever pixel format the
/// container names (see [`container::FileDirectory::pixel_format`]).
pub fn decode(data: &[u8]) -> Result<(ImageHeader, usize, Samples)> {
    let (ih, components, f) = decode_window(data, None, false)?;
    Ok((ih, components, f.into_samples()))
}

/// [`decode()`] of only `rect` of the image, whose samples come out as
/// [`decode()`] gives them for the same pixels.
///
/// Only the tiles holding the macroblocks under `rect` are decoded, with the
/// two samples around it the overlap filter reads, so a small rectangle of a
/// large tiled image costs about its share of the tiles. An image whose tiles
/// are filtered apart (`HARD_TILING_FLAG`) is decoded whole and cut.
///
/// # Errors
///
/// [`DecodeError::OutOfRange`] when `rect` is empty or reaches past the image,
/// and whatever [`decode()`] returns.
pub fn decode_region(
    data: &[u8],
    rect: Rect,
) -> Result<(ImageHeader, usize, Samples)> {
    let (ih, components, f) = decode_window(data, Some(rect), false)?;
    Ok((ih, components, f.into_samples()))
}

/// [`decode()`], or [`decode_region`] when `rect` is given; with `le16`, 16-bit
/// samples may come back as little-endian bytes.
fn decode_window(
    data: &[u8],
    rect: Option<Rect>,
    le16: bool,
) -> Result<(ImageHeader, usize, output::Formatted)> {
    let (codestream, alpha_slice) = if container::is_container(data) {
        let ifd = container::parse(data)?;
        (
            container::codestream(data, &ifd)?,
            container::alpha_codestream(data, &ifd)?,
        )
    } else {
        (data, None)
    };
    let ci = CodedImage::parse(codestream)?;
    if alpha_slice.is_none() {
        let (f, components) = decode_codestream(codestream, rect, le16)?;
        return Ok((ci.image, components, f));
    }
    let (samples, components) = decode_codestream(codestream, rect, false)?;
    let samples = samples.into_samples();

    // A separately-stored alpha codestream is a whole second image; decode it
    // the same way and append it as a trailing channel, which is where every
    // interleaved RGBA layout expects it.
    let alpha = alpha_slice
        .map(|alpha| decode_codestream(alpha, rect, false).map(|(f, c)| (f.into_samples(), c)))
        .transpose()?;

    match alpha {
        None => Ok((ci.image, components, output::Formatted::Samples(samples))),
        Some((alpha_samples, alpha_components)) => {
            if alpha_components != 1 {
                return Err(DecodeError::Unsupported(format!(
                    "alpha codestream with {alpha_components} components"
                )));
            }
            let merged = append_channel(samples, alpha_samples, components)?;
            Ok((ci.image, components + 1, output::Formatted::Samples(merged)))
        }
    }
}

/// Interleave a single-channel plane into `base` as a trailing channel.
fn append_channel(
    base: Samples,
    extra: Samples,
    components: usize,
) -> Result<Samples> {
    fn weave<T: Copy + Default>(base: &[T], extra: &[T], components: usize) -> Vec<T> {
        let mut out = Vec::with_capacity(base.len() + extra.len());
        for (px, a) in base.chunks_exact(components).zip(extra) {
            out.extend_from_slice(px);
            out.push(*a);
        }
        out
    }

    match (base, extra) {
        (Samples::U8(b), Samples::U8(a)) => {
            if b.len() != a.len() * components {
                return Err(DecodeError::OutOfRange(
                    "alpha codestream size does not match the primary image".into(),
                ));
            }
            Ok(Samples::U8(weave(&b, &a, components)))
        }
        (Samples::U16(b), Samples::U16(a)) => {
            if b.len() != a.len() * components {
                return Err(DecodeError::OutOfRange(
                    "alpha codestream size does not match the primary image".into(),
                ));
            }
            Ok(Samples::U16(weave(&b, &a, components)))
        }
        // The two codestreams carry independent output bit depths; a mismatch
        // would need a conversion policy we have no fixture to pin down.
        _ => Err(DecodeError::Unsupported(
            "alpha codestream with a different bit depth from the primary".into(),
        )),
    }
}

/// Decode a codestream and materialise an 8-bit interleaved RGB tile.
///
/// A 16-bit codestream is reduced by taking the high byte of each sample, which
/// keeps the visual range rather than wrapping; callers that need the full
/// dynamic range should use [`decode_tile_u16`].
pub fn decode_tile_u8(data: &[u8]) -> Result<TileU8> {
    let (ih, components, samples) = decode(data)?;
    Ok(tile_u8(ih.width, ih.height, components, samples))
}

/// [`decode_tile_u8`] of only `rect` of the image, as [`decode_region`]
/// decodes it.
///
/// # Errors
///
/// As [`decode_region`].
pub fn decode_region_u8(data: &[u8], rect: Rect) -> Result<TileU8> {
    let (_, components, samples) = decode_region(data, rect)?;
    Ok(tile_u8(rect.width, rect.height, components, samples))
}

fn tile_u8(width: u32, height: u32, components: usize, samples: Samples) -> TileU8 {
    let data = match samples {
        Samples::U8(v) => v,
        Samples::U16(v) => v.iter().map(|&s| (s >> 8) as u8).collect(),
    };
    TileU8 {
        width,
        height,
        components: components as u8,
        data,
    }
}

/// Decode a codestream and materialise a 16-bit interleaved RGB tile.
///
/// An 8-bit codestream is widened by replicating each byte into both halves, so
/// that full-scale stays full-scale.
pub fn decode_tile_u16(data: &[u8]) -> Result<TileU16> {
    let (ih, components, f) = decode_window(data, None, true)?;
    Ok(tile_u16(ih.width, ih.height, components, f))
}

/// [`decode_tile_u16`] of only `rect` of the image, as [`decode_region`]
/// decodes it.
///
/// # Errors
///
/// As [`decode_region`].
pub fn decode_region_u16(data: &[u8], rect: Rect) -> Result<TileU16> {
    let (_, components, f) = decode_window(data, Some(rect), true)?;
    Ok(tile_u16(rect.width, rect.height, components, f))
}

fn tile_u16(width: u32, height: u32, components: usize, f: output::Formatted) -> TileU16 {
    let samples = match f {
        output::Formatted::U16Le(data) => {
            return TileU16 { width, height, components: components as u8, data };
        }
        output::Formatted::Samples(s) => s,
    };
    let data = match samples {
        Samples::U16(v) => {
            let mut out = Vec::with_capacity(v.len() * 2);
            for s in v {
                out.extend_from_slice(&s.to_le_bytes());
            }
            out
        }
        Samples::U8(v) => {
            let mut out = Vec::with_capacity(v.len() * 2);
            for s in v {
                out.push(s);
                out.push(s);
            }
            out
        }
    };
    TileU16 {
        width,
        height,
        components: components as u8,
        data,
    }
}
