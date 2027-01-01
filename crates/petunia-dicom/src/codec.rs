// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Frame codec dispatch for DICOM WSI.
//!
//! Each VOLUME / associated-image SOP encapsulates frames in one
//! transfer syntax, and dispatch is on the syntax UID.
//!
//! - `1.2.840.10008.1.2.4.50` JPEG Baseline (Process 1) -> `petunia-codec`
//! - `1.2.840.10008.1.2.4.51` JPEG Extended -> `petunia-codec`
//! - `1.2.840.10008.1.2.4.90` JPEG 2000 Lossless -> `petunia-jpeg2000`
//! - `1.2.840.10008.1.2.4.91` JPEG 2000 (lossy) -> `petunia-jpeg2000`
//! - `1.2.840.10008.1.2.4.201` and `.202` HTJ2K Lossless -> `petunia-jpeg2000`
//! - `1.2.840.10008.1.2.4.203` HTJ2K -> `petunia-jpeg2000`
//!
//! Each codec returns the decoded RGB / grayscale buffer with the
//! tile's `(width, height, sample_type, n_channels)` already
//! resolved against the SOP's `PhotometricInterpretation`. The
//! caller pastes the buffer into the level read-region accumulator.

use petunia_core::schedule::DstRows;
use petunia_core::{Array, ChannelStorage, LevelRect, SampleType};

use crate::error::{Error, Result};

/// Tile dimensions declared by the source SOP.
///
/// A decoded frame must match these dimensions exactly. A mismatch usually
/// means the SOP is malformed, or more often that the codestream came from a
/// different SOP.
#[derive(Debug, Clone, Copy)]
pub struct TileDims {
    pub width: u32,
    pub height: u32,
}

/// Pixel-layout descriptor pulled from a SopProbe; the codec
/// dispatcher needs all of it to land on the right per-codec path.
#[derive(Debug, Clone)]
pub struct CodecHints<'a> {
    pub transfer_syntax: &'a str,
    pub photometric: &'a str,
    pub samples_per_pixel: u16,
    pub bits_allocated: u16,
    pub planar_configuration: u16,
    pub sample_type: SampleType,
    /// PALETTE COLOR lookup table, resolved to 8-bit RGB from the SOP's Palette
    /// Color LUT descriptors / data.
    ///
    /// `None` for non-palette SOPs.
    pub palette: Option<&'a PaletteLut>,
}

impl CodecHints<'_> {
    fn n_channels(&self) -> u32 {
        self.samples_per_pixel as u32
    }
}

/// Whether this DICOM `PhotometricInterpretation` names the PALETTE COLOR
/// model, which is single-sample indices into an RGB lookup table per PS3.3
/// C.7.6.3.1.1.
pub fn is_palette_color(photometric: &str) -> bool {
    photometric.trim().eq_ignore_ascii_case("PALETTE COLOR")
}

/// A DICOM PALETTE COLOR lookup table reduced to 8-bit RGB.
///
/// Built from the Red / Green / Blue Palette Color Lookup Table Descriptors
/// (`0028,1101`-`1103`) and Data (`0028,1201`-`1203`), per PS3.3 C.7.6.3.1.5-6.
/// Each descriptor is three little-endian `u16`s, being the entry count where
/// `0` means 65536, the first stored pixel value mapped, and bits per entry of
/// 8 or 16.
/// `rgb[i]` is the colour for palette index `first_mapped + i`; an index below
/// `first_mapped` clamps to the first entry, one at/above the end to the last.
///
/// Only the non-segmented LUT form is handled; the segmented data variant
/// (`0028,1221`-`1223`) is not (near-zero in WSI).
#[derive(Debug, Clone)]
pub struct PaletteLut {
    first_mapped: u32,
    rgb: Vec<[u8; 3]>,
}

impl PaletteLut {
    /// Build from the three `(descriptor, data)` byte pairs for R, G, B. The
    /// three channels must agree on entry count and first-mapped value (PS3.3
    /// requires the descriptors be identical).
    pub fn from_rgb_tables(
        red: (&[u8], &[u8]),
        green: (&[u8], &[u8]),
        blue: (&[u8], &[u8]),
    ) -> Result<Self> {
        let (r_first, r) = decode_channel_lut(red.0, red.1, "red")?;
        let (g_first, g) = decode_channel_lut(green.0, green.1, "green")?;
        let (b_first, b) = decode_channel_lut(blue.0, blue.1, "blue")?;
        if r_first != g_first || g_first != b_first {
            return Err(Error::InvalidFormat(format!(
                "DICOM PALETTE COLOR descriptors disagree on first-mapped value \
                 (R={r_first} G={g_first} B={b_first})"
            )));
        }
        if r.len() != g.len() || g.len() != b.len() {
            return Err(Error::InvalidFormat(format!(
                "DICOM PALETTE COLOR LUTs differ in length (R={} G={} B={})",
                r.len(),
                g.len(),
                b.len()
            )));
        }
        let rgb = r
            .iter()
            .zip(&g)
            .zip(&b)
            .map(|((&rr, &gg), &bb)| [rr, gg, bb])
            .collect();
        Ok(Self { first_mapped: r_first, rgb })
    }

    /// RGB triple for a raw palette index, with the DICOM clamp semantics.
    fn rgb_at(&self, index: u32) -> [u8; 3] {
        // `rgb` is guaranteed non-empty by `decode_channel_lut`.
        let i = index.saturating_sub(self.first_mapped) as usize;
        self.rgb[i.min(self.rgb.len() - 1)]
    }
}

/// Decode one channel's Palette Color LUT to a `Vec` of 8-bit entries plus its
/// first-mapped input value. 16-bit entries are reduced to their most-
/// significant byte (or the low byte when every entry already fits in 8 bits,
/// which some encoders emit); 8-bit entries are one byte each.
fn decode_channel_lut(
    descriptor: &[u8],
    data: &[u8],
    name: &str,
) -> Result<(u32, Vec<u8>)> {
    if descriptor.len() < 6 {
        return Err(Error::InvalidFormat(format!(
            "DICOM PALETTE COLOR {name} descriptor is {} bytes; expected 6 (3x u16)",
            descriptor.len()
        )));
    }
    let raw_count = u16::from_le_bytes([descriptor[0], descriptor[1]]);
    let first_mapped = u16::from_le_bytes([descriptor[2], descriptor[3]]) as u32;
    let bits = u16::from_le_bytes([descriptor[4], descriptor[5]]);
    let n = if raw_count == 0 { 65536usize } else { raw_count as usize };
    let entries = match bits {
        8 => {
            if data.len() < n {
                return Err(Error::InvalidFormat(format!(
                    "DICOM PALETTE COLOR {name} 8-bit LUT has {} bytes; expected >= {n}",
                    data.len()
                )));
            }
            data[..n].to_vec()
        }
        16 => {
            if data.len() < n * 2 {
                return Err(Error::InvalidFormat(format!(
                    "DICOM PALETTE COLOR {name} 16-bit LUT has {} bytes; expected >= {}",
                    data.len(),
                    n * 2
                )));
            }
            let any_high = (0..n).any(|i| data[2 * i + 1] != 0);
            (0..n)
                .map(|i| if any_high { data[2 * i + 1] } else { data[2 * i] })
                .collect()
        }
        other => {
            return Err(Error::InvalidFormat(format!(
                "DICOM PALETTE COLOR {name} descriptor bits-per-entry {other}; \
                 expected 8 or 16"
            )));
        }
    };
    Ok((first_mapped, entries))
}

/// Decode one frame to an [`Array`] of the SOP's declared sample type and
/// channel count.
///
/// Routes encapsulated frames through JPEG / JPEG 2000; native (uncompressed)
/// frames are pasted straight through, converted as their photometric says.
pub fn decode_frame(
    bytes: &[u8],
    dims: TileDims,
    hints: &CodecHints<'_>,
) -> Result<Array> {
    match hints.transfer_syntax {
        "1.2.840.10008.1.2.4.50" | "1.2.840.10008.1.2.4.51" => {
            decode_jpeg_baseline(bytes, dims, hints, Vec::new())
        }
        // The codestream says which block coder it uses, so HTJ2K takes the
        // same path.
        "1.2.840.10008.1.2.4.90"
        | "1.2.840.10008.1.2.4.91"
        | "1.2.840.10008.1.2.4.201"
        | "1.2.840.10008.1.2.4.202"
        | "1.2.840.10008.1.2.4.203" => decode_jpeg2000(bytes, dims, hints),
        // Implicit / Explicit VR LE - native PixelData; bytes are
        // the raw pixel buffer.
        "1.2.840.10008.1.2" | "1.2.840.10008.1.2.1" => {
            native_passthrough(bytes, dims, hints)
        }
        // RLE Lossless: PackBits byte-plane segments -> native pixel data.
        "1.2.840.10008.1.2.5" => decode_rle(bytes, dims, hints),
        other => Err(Error::UnsupportedFormat(format!(
            "DICOM transfer syntax {other:?} -- frame codec not implemented \
             (WSI scope is JPEG Baseline / JPEG 2000 + native uncompressed)"
        ))),
    }
}

/// [`decode_frame`] into `buf`, reusing its allocation where the codec decodes
/// into a buffer it is handed, which JPEG Baseline does. Other codecs drop it.
///
/// # Errors
///
/// As [`decode_frame`].
pub fn decode_frame_reusing(bytes: &[u8], dims: TileDims, hints: &CodecHints<'_>, buf: Vec<u8>) -> Result<Array> {
    match hints.transfer_syntax {
        "1.2.840.10008.1.2.4.50" | "1.2.840.10008.1.2.4.51" => decode_jpeg_baseline(bytes, dims, hints, buf),
        _ => decode_frame(bytes, dims, hints),
    }
}

/// Native, uncompressed pixel data, where the bytes are the image.
///
/// The buffer length is validated and converted into an `Array` of the declared
/// sample type.
///
/// Four photometrics are handled. `MONOCHROME1` and `MONOCHROME2` pass through,
/// `RGB` passes through, `YBR_FULL` is converted to RGB, and `PALETTE COLOR`
/// has its single-sample indices expanded to RGB through `hints.palette`.
///
/// `PlanarConfiguration` (PS3.3 C.7.6.3.1.3) selects between colour-by-pixel
/// at `0`, the HWC layout the interleaved `Array` wants, and colour-by-plane at
/// `1`, where each channel is a contiguous plane. Encapsulated transfer
/// syntaxes must use `0`, but native data may use either, so a `1` here is
/// de-planarised rather than reinterpreted as interleaved, which would
/// scramble the channels.
fn native_passthrough(
    bytes: &[u8],
    dims: TileDims,
    hints: &CodecHints<'_>,
) -> Result<Array> {
    let n_ch = hints.n_channels();
    let bps = hints.sample_type.bytes();
    let expected = dims.width as usize * dims.height as usize * n_ch as usize * bps;
    if bytes.len() < expected {
        return Err(Error::InvalidFormat(format!(
            "DICOM native frame {} bytes < expected {} ({}x{} x {} ch x {} bytes)",
            bytes.len(),
            expected,
            dims.width,
            dims.height,
            n_ch,
            bps,
        )));
    }
    if hints.planar_configuration > 1 {
        return Err(Error::InvalidFormat(format!(
            "DICOM PlanarConfiguration {} is not 0 or 1",
            hints.planar_configuration
        )));
    }
    let photo = hints.photometric.to_ascii_uppercase();
    match photo.as_str() {
        "MONOCHROME2" | "MONOCHROME1" | "RGB" => {
            let mut data = deplanarise(bytes, expected, n_ch, dims, hints)?;
            petunia_kernels::swap::little_endian(&mut data, bps);
            frame(data, dims, n_ch, hints.sample_type)
        }
        "YBR_FULL" => {
            if n_ch != 3 || hints.sample_type != SampleType::U8 {
                return Err(Error::UnsupportedFormat(format!(
                    "DICOM native YBR_FULL expects 8-bit 3-channel, got {} ch / {}",
                    n_ch,
                    hints.sample_type.name()
                )));
            }
            let mut data = deplanarise(bytes, expected, n_ch, dims, hints)?;
            ybr_full_to_rgb_inplace(&mut data);
            frame(data, dims, 3, SampleType::U8)
        }
        "PALETTE COLOR" => {
            let lut = hints.palette.ok_or_else(|| {
                Error::InvalidFormat(
                    "DICOM PALETTE COLOR frame is missing its RGB lookup table \
                     (0028,1101-1103 descriptors / 0028,1201-1203 data)"
                        .into(),
                )
            })?;
            if n_ch != 1 {
                return Err(Error::UnsupportedFormat(format!(
                    "DICOM PALETTE COLOR expects 1 sample per pixel, got {n_ch}"
                )));
            }
            apply_palette(bytes, dims, hints, lut)
        }
        other => Err(Error::UnsupportedFormat(format!(
            "DICOM native PixelData PhotometricInterpretation {other:?} not \
             supported (MONOCHROME1/2, RGB, YBR_FULL, PALETTE COLOR)"
        ))),
    }
}

/// Finish an already-interleaved owned native pixel buffer (used by RLE to
/// avoid a redundant full-frame copy).
fn native_finish_owned(
    mut data: Vec<u8>,
    dims: TileDims,
    hints: &CodecHints<'_>,
) -> Result<Array> {
    let n_ch = hints.n_channels();
    let photo = hints.photometric.to_ascii_uppercase();
    match photo.as_str() {
        "MONOCHROME2" | "MONOCHROME1" | "RGB" => {
            petunia_kernels::swap::little_endian(&mut data, hints.sample_type.bytes());
            frame(data, dims, n_ch, hints.sample_type)
        }
        "YBR_FULL" => {
            if n_ch != 3 || hints.sample_type != SampleType::U8 {
                return Err(Error::UnsupportedFormat(format!(
                    "DICOM native YBR_FULL expects 8-bit 3-channel, got {} ch / {}",
                    n_ch,
                    hints.sample_type.name()
                )));
            }
            ybr_full_to_rgb_inplace(&mut data);
            frame(data, dims, 3, SampleType::U8)
        }
        "PALETTE COLOR" => {
            let lut = hints.palette.ok_or_else(|| {
                Error::InvalidFormat(
                    "DICOM PALETTE COLOR frame is missing its RGB lookup table \
                     (0028,1101-1103 descriptors / 0028,1201-1203 data)"
                        .into(),
                )
            })?;
            if n_ch != 1 {
                return Err(Error::UnsupportedFormat(format!(
                    "DICOM PALETTE COLOR expects 1 sample per pixel, got {n_ch}"
                )));
            }
            apply_palette(&data, dims, hints, lut)
        }
        other => Err(Error::UnsupportedFormat(format!(
            "DICOM native PixelData PhotometricInterpretation {other:?} not \
             supported (MONOCHROME1/2, RGB, YBR_FULL, PALETTE COLOR)"
        ))),
    }
}

/// Expand a native `PALETTE COLOR` index frame to interleaved 8-bit RGB via
/// `lut`.
///
/// The frame is one sample per pixel, either `U8` for an 8-bit index or `U16`
/// for a 16-bit index in little-endian order.
///
/// `native_passthrough` has already validated the buffer is long enough for
/// `width*height` indices.
fn apply_palette(
    bytes: &[u8],
    dims: TileDims,
    hints: &CodecHints<'_>,
    lut: &PaletteLut,
) -> Result<Array> {
    let px = dims.width as usize * dims.height as usize;
    let mut out = vec![0u8; px * 3];
    match hints.sample_type {
        SampleType::U8 => {
            for (o, &idx) in out.as_chunks_mut::<3>().0.iter_mut().zip(bytes.iter()) {
                o.copy_from_slice(&lut.rgb_at(idx as u32));
            }
        }
        SampleType::U16 => {
            for (o, chunk) in out.as_chunks_mut::<3>().0.iter_mut().zip(bytes.as_chunks::<2>().0) {
                let idx = u16::from_le_bytes([chunk[0], chunk[1]]) as u32;
                o.copy_from_slice(&lut.rgb_at(idx));
            }
        }
        other => {
            return Err(Error::UnsupportedFormat(format!(
                "DICOM PALETTE COLOR index sample type {} not supported \
                 (expected 8- or 16-bit)",
                other.name()
            )));
        }
    }
    frame(out, dims, 3, SampleType::U8)
}

/// One decoded frame as an interleaved 2-D [`Array`].
///
/// The length check that [`Array::from_raw`] runs is the one every arm here
/// wants, because a frame whose buffer disagrees with its declared shape
/// otherwise mis-strides silently.
fn frame(
    data: Vec<u8>,
    dims: TileDims,
    n_channels: u32,
    sample_type: SampleType,
) -> Result<Array> {
    Array::from_raw(
        data,
        [1, 1, dims.height, dims.width, n_channels],
        ChannelStorage::Interleaved,
        sample_type,
    )
}

/// De-planarise a native frame. `PlanarConfiguration = 1` is colour-by-plane
/// and is transposed to the interleaved HWC layout the rest of the path wants,
/// while `0` is already interleaved and is copied through.
fn deplanarise(
    bytes: &[u8],
    expected: usize,
    n_ch: u32,
    dims: TileDims,
    hints: &CodecHints<'_>,
) -> Result<Vec<u8>> {
    let src = &bytes[..expected];
    if n_ch > 1 && hints.planar_configuration == 1 {
        let px = dims.width as usize * dims.height as usize;
        let bps = hints.sample_type.bytes();
        let plane = px * bps;
        let mut out = vec![0u8; expected];
        if bps == 1 {
            match n_ch {
                2 => {
                    petunia_kernels::planar::interleave_u8_2(&src[..plane], &src[plane..2 * plane], &mut out);
                    return Ok(out);
                }
                3 => {
                    petunia_kernels::planar::interleave_u8_3(
                        &src[..plane],
                        &src[plane..2 * plane],
                        &src[2 * plane..3 * plane],
                        &mut out,
                    );
                    return Ok(out);
                }
                4 => {
                    petunia_kernels::planar::interleave_u8_4(
                        &src[..plane],
                        &src[plane..2 * plane],
                        &src[2 * plane..3 * plane],
                        &src[3 * plane..4 * plane],
                        &mut out,
                    );
                    return Ok(out);
                }
                _ => {}
            }
        }
        let ch = n_ch as usize;
        for c in 0..ch {
            let p = &src[c * plane..(c + 1) * plane];
            for i in 0..px {
                let s = i * bps;
                let d = (i * ch + c) * bps;
                out[d..d + bps].copy_from_slice(&p[s..s + bps]);
            }
        }
        Ok(out)
    } else {
        Ok(src.to_vec())
    }
}

/// In-place DICOM `YBR_FULL` -> RGB for an interleaved u8 3-channel buffer
/// (PS3.3 C.7.6.3.1.2, the full-range JFIF conversion).
fn ybr_full_to_rgb_inplace(data: &mut [u8]) {
    for px in data.as_chunks_mut::<3>().0 {
        let y = px[0] as f32;
        let cb = px[1] as f32 - 128.0;
        let cr = px[2] as f32 - 128.0;
        let r = y + 1.402 * cr;
        let g = y - 0.344_136 * cb - 0.714_136 * cr;
        let b = y + 1.772 * cb;
        px[0] = r.round().clamp(0.0, 255.0) as u8;
        px[1] = g.round().clamp(0.0, 255.0) as u8;
        px[2] = b.round().clamp(0.0, 255.0) as u8;
    }
}

/// RLE Lossless (`1.2.840.10008.1.2.5`).
///
/// Each frame opens with a 64-byte header of 16 little-endian `u32`, being a
/// segment count then up to 15 byte offsets. That many PackBits-compressed
/// byte-plane segments follow.
///
/// For an `S`-sample, `B`-byte-per-sample image there are `S*B` segments in
/// sample-major, MSB-first order, and each is PackBits-decoded to a full
/// `rows*cols`
/// plane, then re-interleave into little-endian pixel bytes and hand off
/// to the photometric-aware native path (so MONOCHROME / RGB / YBR_FULL all
/// compose).
fn decode_rle(bytes: &[u8], dims: TileDims, hints: &CodecHints<'_>) -> Result<Array> {
    const HEADER_LEN: usize = 64;
    if bytes.len() < HEADER_LEN {
        return Err(Error::InvalidFormat(format!(
            "DICOM RLE frame {} bytes < 64-byte header",
            bytes.len()
        )));
    }
    let u32_le = |k: usize| {
        u32::from_le_bytes([
            bytes[k * 4],
            bytes[k * 4 + 1],
            bytes[k * 4 + 2],
            bytes[k * 4 + 3],
        ])
    };
    let n_ch = hints.n_channels() as usize;
    let bps = hints.sample_type.bytes();
    let expected_segments = n_ch * bps;
    let n_segments = u32_le(0) as usize;
    if n_segments == 0 || n_segments > 15 || n_segments != expected_segments {
        return Err(Error::InvalidFormat(format!(
            "DICOM RLE header declares {n_segments} segments; expected \
             {expected_segments} ({n_ch} samples x {bps} bytes)"
        )));
    }
    let px = dims.width as usize * dims.height as usize;
    // Segment k spans [offsets[k] .. offsets[k+1]) (or end for the last).
    let mut planes: Vec<Vec<u8>> = Vec::with_capacity(n_segments);
    for k in 0..n_segments {
        let start = u32_le(1 + k) as usize;
        let end = if k + 1 < n_segments {
            u32_le(2 + k) as usize
        } else {
            bytes.len()
        };
        if start < HEADER_LEN || end > bytes.len() || start > end {
            return Err(Error::InvalidFormat(format!(
                "DICOM RLE segment {k} range [{start}..{end}) invalid in {}-byte frame",
                bytes.len()
            )));
        }
        planes.push(petunia_codec::packbits::decode(&bytes[start..end], px)?);
    }
    // Re-interleave. RLE planes are MSB-first per sample, native pixel data is
    // little-endian, so native byte `b_le` of sample `s` comes from plane
    // `s*B + (B-1-b_le)`.
    let mut raw = vec![0u8; px * n_ch * bps];
    if bps == 1 && n_ch == 3 {
        petunia_kernels::planar::interleave_u8_3(&planes[0], &planes[1], &planes[2], &mut raw);
    } else if bps == 1 && n_ch == 1 {
        raw = planes.into_iter().next().unwrap_or_default();
    } else if bps == 2 && n_ch == 1 {
        petunia_kernels::planar::interleave_u8_2(&planes[1], &planes[0], &mut raw);
    } else {
        for i in 0..px {
            for s in 0..n_ch {
                for b_le in 0..bps {
                    let plane = s * bps + (bps - 1 - b_le);
                    raw[(i * n_ch + s) * bps + b_le] = planes[plane][i];
                }
            }
        }
    }
    // The buffer is now interleaved (colour-by-pixel); hand off owned without copying.
    native_finish_owned(raw, dims, hints)
}

/// JPEG Baseline / Extended decoder.
///
/// Three photometrics are handled.
///
/// - `YBR_FULL`, `YBR_FULL_422` and `YBR_PARTIAL_420` store YCbCr samples in
///   the JPEG bitstream. The decoder converts them to RGB, so the bytes pass
///   through and the result is labelled RGB.
/// - `RGB` is usually paired with a JFIF Adobe APP14 marker that tells the
///   decoder to skip the YCbCr transform, which it handles internally.
/// - `MONOCHROME2` is 1-channel grayscale, which the decoder outputs as
///   `Luma`.
fn decode_jpeg_baseline(
    bytes: &[u8],
    dims: TileDims,
    hints: &CodecHints<'_>,
    buf: Vec<u8>,
) -> Result<Array> {
    if hints.bits_allocated != 8 {
        return Err(Error::UnsupportedFormat(format!(
            "DICOM JPEG Baseline expects BitsAllocated=8, got {}",
            hints.bits_allocated
        )));
    }
    let n_ch = hints.n_channels();
    if n_ch != 1 && n_ch != 3 {
        return Err(Error::UnsupportedFormat(format!(
            "DICOM JPEG Baseline expects 1 or 3 samples per pixel, got {}",
            n_ch
        )));
    }

    // DICOM stores YCbCr sub-sampled JPEG by convention, so the decoder's RGB
    // output is already correct; grayscale -> Luma so we don't get a
    // triplicated buffer. The primitive validates the decoded buffer shape.
    let channels = if n_ch == 1 {
        petunia_codec::jpeg::Channels::Luma
    } else {
        petunia_codec::jpeg::Channels::Rgb
    };
    let img = petunia_codec::jpeg::Jpeg::new(bytes, channels, dims.width.max(dims.height) as usize).decode_reusing(buf)?;
    if img.width() != dims.width || img.height() != dims.height {
        return Err(Error::InvalidFormat(format!(
            "DICOM JPEG frame {}x{} doesn't match declared {}x{}",
            img.width(),
            img.height(),
            dims.width,
            dims.height
        )));
    }
    Ok(img)
}

/// Whether a frame of this SOP decodes straight into rows of `bpp` bytes per
/// pixel, as [`decode_jpeg_into`] does. That takes JPEG Baseline of one or
/// three 8-bit samples.
pub fn decodes_into(hints: &CodecHints<'_>, bpp: usize) -> bool {
    matches!(hints.transfer_syntax, "1.2.840.10008.1.2.4.50" | "1.2.840.10008.1.2.4.51")
        && hints.bits_allocated == 8
        && hints.sample_type == SampleType::U8
        && matches!(hints.n_channels(), 1 | 3)
        && bpp == hints.n_channels() as usize
}

/// Decode `src` of a JPEG Baseline frame straight into `dst`, as
/// [`decode_frame`] and a paste would, for a SOP that [`decodes_into`]
/// accepts.
pub fn decode_jpeg_into(bytes: &[u8], dims: TileDims, hints: &CodecHints<'_>, src: LevelRect, dst: &mut DstRows) -> Result<()> {
    let channels = if hints.n_channels() == 1 {
        petunia_codec::jpeg::Channels::Luma
    } else {
        petunia_codec::jpeg::Channels::Rgb
    };
    let (w, h) = petunia_codec::jpeg::Jpeg::new(bytes, channels, dims.width.max(dims.height) as usize).decode_rect(src, dst)?;
    if (w, h) != (dims.width, dims.height) {
        return Err(Error::InvalidFormat(format!(
            "DICOM JPEG frame {w}x{h} doesn't match declared {}x{}",
            dims.width, dims.height
        )));
    }
    Ok(())
}

/// JPEG 2000 decoder, through the tile adapter the readers share.
///
/// Whether the codec's inverse colour transform (ICT / RCT) ran depends on the
/// codestream's COD `mct` bit, which the adapter reports back as
/// `Tile::mct_applied`. For DICOM, the photometric tag declares the colour
/// space the receiver should produce.
///
/// - `YBR_ICT` and `YBR_RCT` mean the receiver expects RGB. A codestream that
///   already ran the transform (`mct=1`) passes through, and one that did not
///   (`mct=0`) has the inverse transform applied externally, matching how
///   petunia-svs handles Aperio J2K YCbCr at compression code 33003.
/// - `RGB`, `MONOCHROME*` and anything else pass through.
fn decode_jpeg2000(
    bytes: &[u8],
    dims: TileDims,
    hints: &CodecHints<'_>,
) -> Result<Array> {
    let n_ch = hints.n_channels();
    // 9 to 16 bits decode wide, and the samples are reinterpreted as signed
    // where `PixelRepresentation` is 1. The buffer is in the host's order.
    let wide = hints.bits_allocated > 8;
    let sample_type = if wide { hints.sample_type } else { SampleType::U8 };
    let mut tile = petunia_codec::jpeg2000::decode_tile(bytes, wide, dims.width, dims.height)?;
    // The decoder returns interleaved samples for several channels and a
    // flat buffer for one, and both line up with an interleaved `Array`.
    let expected = dims.width as usize * dims.height as usize * n_ch as usize * sample_type.bytes();
    if tile.data.len() != expected {
        return Err(Error::InvalidFormat(format!(
            "DICOM J2K frame buffer {} bytes; expected {expected} ({}x{}x{n_ch} x {} bytes)",
            tile.data.len(),
            dims.width,
            dims.height,
            sample_type.bytes(),
        )));
    }
    if !wide && needs_external_color_transform(hints, tile.mct_applied, n_ch) {
        apply_external_color_transform(hints.photometric, &mut tile.data)?;
    }
    frame(tile.data, dims, n_ch, sample_type)
}

/// Decide whether the codec's J2K output needs an external inverse colour
/// transform, which it does exactly when the photometric tag declares the
/// receiver should produce RGB-from-YBR but the codestream's MCT bit was 0, so
/// the codec returned the raw YBR or decorrelated components untransformed.
///
/// Pass-through for `RGB` / `MONOCHROME*` / unrecognised photometrics.
fn needs_external_color_transform(
    hints: &CodecHints<'_>,
    mct_applied: bool,
    n_ch: u32,
) -> bool {
    if mct_applied || n_ch != 3 {
        return false;
    }
    let p = hints.photometric.to_ascii_uppercase();
    matches!(p.as_str(), "YBR_ICT" | "YBR_RCT")
}

/// Apply the inverse ICT (irreversible 9-7) or RCT (reversible 5-3) in place
/// over an interleaved 3-channel u8 buffer.
fn apply_external_color_transform(photometric: &str, data: &mut [u8]) -> Result<()> {
    if !data.len().is_multiple_of(3) {
        return Err(Error::InvalidFormat(format!(
            "DICOM J2K external colour transform: buffer of {} bytes \
             not a multiple of 3",
            data.len()
        )));
    }
    if photometric.eq_ignore_ascii_case("YBR_ICT") {
        petunia_codec::jpeg2000::color::ict_inverse_rgb8_inplace(data);
        return Ok(());
    }
    if photometric.eq_ignore_ascii_case("YBR_RCT") {
        apply_rct_inverse_rgb8_inplace(data);
        return Ok(());
    }
    Err(Error::UnsupportedFormat(format!(
        "DICOM J2K external colour transform: unsupported photometric {photometric:?}"
    )))
}

/// In-place inverse RCT for an interleaved RGB8 buffer.
///
/// Per Annex G of JPEG 2000, `G = Y - floor((Cb + Cr) / 4)`, `R = Cr + G` and
/// `B = Cb + G`.
fn apply_rct_inverse_rgb8_inplace(rgb: &mut [u8]) {
    for px in rgb.as_chunks_mut::<3>().0 {
        let y = px[0] as i32;
        let cb = px[1] as i32;
        let cr = px[2] as i32;
        let g = y - ((cb + cr) >> 2);
        let r = cr + g;
        let b = cb + g;
        px[0] = r.clamp(0, 255) as u8;
        px[1] = g.clamp(0, 255) as u8;
        px[2] = b.clamp(0, 255) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Native RGB, implicit VR little endian, 2x2 pixels.
    fn native_rgb_hints(planar_configuration: u16) -> CodecHints<'static> {
        CodecHints {
            transfer_syntax: "1.2.840.10008.1.2.1",
            photometric: "RGB",
            samples_per_pixel: 3,
            bits_allocated: 8,
            planar_configuration,
            sample_type: SampleType::U8,
            palette: None,
        }
    }

    #[test]
    fn native_rgb_colour_by_pixel_passes_through() {
        // Already HWC: R0 G0 B0 R1 G1 B1 ...
        let interleaved: Vec<u8> = (1..=12).collect();
        let img = decode_frame(
            &interleaved,
            TileDims { width: 2, height: 2 },
            &native_rgb_hints(0),
        )
        .expect("native RGB, colour-by-pixel");
        assert_eq!(img.channels(), 3);
        assert_eq!(img.as_slice(), interleaved);
    }

    #[test]
    fn native_rgb_colour_by_plane_is_deplanarised() {
        // PlanarConfiguration=1: [R R R R][G G G G][B B B B] for 4 pixels.
        let planar: Vec<u8> = vec![
            1, 4, 7, 10, // R plane
            2, 5, 8, 11, // G plane
            3, 6, 9, 12, // B plane
        ];
        let img = decode_frame(
            &planar,
            TileDims { width: 2, height: 2 },
            &native_rgb_hints(1),
        )
        .expect("native RGB, colour-by-plane");
        assert_eq!(img.channels(), 3);
        // Must come back interleaved, pixel by pixel.
        assert_eq!(img.as_slice(), (1..=12).collect::<Vec<u8>>());
    }

    #[test]
    fn native_rejects_out_of_range_planar_configuration() {
        let interleaved: Vec<u8> = (1..=12).collect();
        let r = decode_frame(
            &interleaved,
            TileDims { width: 2, height: 2 },
            &native_rgb_hints(2),
        );
        assert!(matches!(r, Err(Error::InvalidFormat(_))));
    }

    #[test]
    fn unknown_transfer_syntax_errors() {
        // JPEG-LS -- a real DICOM transfer syntax UID we don't implement;
        // should round-trip as UnsupportedFormat rather than InvalidFormat.
        let hints = CodecHints {
            transfer_syntax: "1.2.840.10008.1.2.4.80",
            photometric: "MONOCHROME2",
            samples_per_pixel: 1,
            bits_allocated: 8,
            planar_configuration: 0,
            sample_type: SampleType::U8,
            palette: None,
        };
        let r = decode_frame(
            &[0u8; 16],
            TileDims { width: 2, height: 2 },
            &hints,
        );
        assert!(matches!(r, Err(Error::UnsupportedFormat(_))));
    }

    #[test]
    fn htj2k_frames_decode_under_each_of_their_syntaxes() {
        // 8x8 RGB, reversible with the colour transform, whose pixel at (x, y)
        // is (30x, 30y, 15x + 15y).
        #[rustfmt::skip]
        let stream = [
            0xFF, 0x4F, 0xFF, 0x51, 0x00, 0x2F, 0x40, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x03, 0x07, 0x01, 0x01, 0x07, 0x01, 0x01, 0x07, 0x01, 0x01, 0xFF, 0x50, 0x00, 0x08, 0x00, 0x02, 0x00, 0x00, 0x00,
            0x02, 0xFF, 0x52, 0x00, 0x0C, 0x00, 0x02, 0x00, 0x01, 0x01, 0x01, 0x04, 0x04, 0x40, 0x01, 0xFF, 0x5C, 0x00, 0x07, 0x20,
            0x50, 0x50, 0x50, 0x50, 0xFF, 0x90, 0x00, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00, 0x9A, 0x00, 0x01, 0xFF, 0x93, 0xC0, 0x16,
            0xA0, 0xFD, 0xDA, 0xE9, 0x43, 0x69, 0x3B, 0x3F, 0xA5, 0x2B, 0x3D, 0xCB, 0x43, 0x08, 0xB2, 0x0D, 0x00, 0x00, 0x01, 0xB6,
            0x00, 0xC0, 0x16, 0x90, 0xBB, 0x6E, 0xD7, 0xE9, 0xFC, 0xF7, 0xDD, 0xEE, 0x3F, 0x14, 0xFE, 0x33, 0xBC, 0x20, 0x08, 0x2D,
            0x77, 0x00, 0xC0, 0x16, 0xA0, 0x77, 0xBB, 0xBB, 0x9D, 0x9D, 0xFF, 0x7B, 0xBA, 0xBB, 0xFE, 0x82, 0x21, 0xC0, 0x32, 0xDC,
            0x21, 0x88, 0x2D, 0x77, 0x00, 0xC0, 0x15, 0x10, 0x05, 0x54, 0x01, 0x38, 0x80, 0x28, 0xD1, 0x42, 0x9F, 0x39, 0x65, 0x00,
            0x00, 0x93, 0x34, 0xE4, 0x00, 0x00, 0x7B, 0xCC, 0x66, 0x00, 0x00, 0xFC, 0x0D, 0x67, 0x99, 0xD5, 0x00, 0xC0, 0x13, 0xC0,
            0x13, 0x80, 0xCC, 0xCC, 0xA0, 0xA7, 0xC2, 0x75, 0x00, 0xBD, 0xBB, 0xC1, 0xC9, 0xEC, 0xB5, 0x00, 0xC0, 0x15, 0x10, 0x05,
            0x48, 0x5A, 0x6B, 0xFD, 0xAA, 0x70, 0x02, 0x75, 0x00, 0xFB, 0xDE, 0xFB, 0xC0, 0x00, 0x01, 0xEC, 0xB6, 0x00, 0xFF, 0xD9,
        ];
        let expected: Vec<u8> = (0..64u8).flat_map(|i| [i % 8 * 30, i / 8 * 30, (i % 8 + i / 8) * 15]).collect();
        for transfer_syntax in ["1.2.840.10008.1.2.4.201", "1.2.840.10008.1.2.4.202", "1.2.840.10008.1.2.4.203"] {
            let hints = CodecHints { transfer_syntax, photometric: "YBR_RCT", ..native_rgb_hints(0) };
            let dims = TileDims { width: 8, height: 8 };
            let img = decode_frame(&stream, dims, &hints).expect(transfer_syntax);
            assert_eq!(img.as_slice(), expected, "{transfer_syntax}");
            let img = decode_frame_reusing(&stream, dims, &hints, Vec::new()).expect(transfer_syntax);
            assert_eq!(img.as_slice(), expected, "{transfer_syntax}");
            assert!(decode_frame(&stream, TileDims { width: 16, height: 8 }, &hints).is_err(), "{transfer_syntax}");
        }
    }

    /// A JPEG 2000 frame whose codestream applies no colour transform holds
    /// the components its photometric names (PS3.5 8.2.4), and for `YBR_RCT`
    /// those are `Y = floor((R + 2G + B) / 4)`, `CB = B - G` and `CR = R - G`
    /// (PS3.3 C.7.6.3.1.2). No colour has `CB` and `CR` of zero, so nothing is
    /// taken from them before the inverse.
    #[test]
    fn ybr_rct_components_without_the_codestream_transform_become_rgb() {
        // 8x8, three unsigned 8-bit components, reversible, no transform. The
        // pixel at (x, y) is the RGB (g + 12x, g, g + 9y) with g = 10 + 5(x + y),
        // stored as its Y, CB and CR, so the pixel at (0, 0) is the grey
        // (10, 10, 10), stored as (10, 0, 0).
        #[rustfmt::skip]
        let stream = [
            0xFF, 0x4F, 0xFF, 0x51, 0x00, 0x2F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x03, 0x07, 0x01, 0x01, 0x07, 0x01, 0x01, 0x07, 0x01, 0x01, 0xFF, 0x52, 0x00, 0x0C, 0x00, 0x00, 0x00, 0x01, 0x00,
            0x02, 0x04, 0x04, 0x00, 0x01, 0xFF, 0x5C, 0x00, 0x0A, 0x40, 0x40, 0x48, 0x48, 0x50, 0x48, 0x48, 0x50, 0xFF, 0x90, 0x00,
            0x0A, 0x00, 0x00, 0x00, 0x00, 0x00, 0x5D, 0x00, 0x01, 0xFF, 0x93, 0xCF, 0xB4, 0x14, 0x08, 0x96, 0x89, 0xAE, 0x37, 0xDF,
            0x80, 0x28, 0x06, 0x47, 0xF6, 0x96, 0xE5, 0xDF, 0x80, 0x28, 0x08, 0xF8, 0x02, 0x25, 0x9B, 0xC1, 0xF3, 0x84, 0x83, 0xE7,
            0x06, 0x0D, 0x01, 0xFF, 0x7F, 0x0B, 0x3E, 0x7F, 0xA0, 0xF9, 0xC1, 0x80, 0x0B, 0x3C, 0x62, 0xC1, 0xF3, 0x83, 0x00, 0x0C,
            0xFA, 0x17, 0xC0, 0xF9, 0x01, 0xC0, 0x7C, 0x21, 0x80, 0x22, 0x1A, 0x0F, 0x03, 0x7E, 0x5F, 0xA0, 0x7C, 0x81, 0x00, 0x03,
            0x7F, 0xDD, 0x5F, 0xC0, 0xF9, 0x01, 0x80, 0x22, 0x18, 0xB7, 0xFF, 0xD9,
        ];
        let expected: Vec<u8> = (0..64u8)
            .flat_map(|i| {
                let (x, y) = (i % 8, i / 8);
                let g = 10 + 5 * (x + y);
                [g + 12 * x, g, g + 9 * y]
            })
            .collect();
        let hints = CodecHints { transfer_syntax: "1.2.840.10008.1.2.4.90", photometric: "YBR_RCT", ..native_rgb_hints(0) };
        let img = decode_frame(&stream, TileDims { width: 8, height: 8 }, &hints).expect("decode");
        assert_eq!(img.as_slice(), expected);
        // Under RGB the same frame is its components as stored.
        let hints = CodecHints { photometric: "RGB", ..hints };
        let img = decode_frame(&stream, TileDims { width: 8, height: 8 }, &hints).expect("decode");
        assert_eq!(&img.as_slice()[..6], [10, 0, 0, 18, 0, 12]);
    }

    /// A frame of 16-bit samples comes back as numbers of the machine, from
    /// the little-endian words of a native frame, by pixel or by plane, and
    /// from the byte planes of a run-length one.
    #[test]
    fn wide_samples_are_in_the_order_of_the_machine() {
        let samples: [u16; 12] = std::array::from_fn(|i| 0x0102 + 0x1011 * i as u16);
        let dims = TileDims { width: 2, height: 2 };
        let hints = |transfer_syntax, channels: u16, planar_configuration| CodecHints {
            transfer_syntax,
            photometric: if channels == 3 { "RGB" } else { "MONOCHROME2" },
            samples_per_pixel: channels,
            bits_allocated: 16,
            planar_configuration,
            sample_type: SampleType::U16,
            palette: None,
        };
        let read = |bytes: &[u8], hints: &CodecHints| -> Vec<u16> {
            let img = decode_frame(bytes, dims, hints).expect("a frame");
            img.as_slice().as_chunks::<2>().0.iter().map(|s| u16::from_ne_bytes(*s)).collect()
        };
        let words = |samples: &[u16]| -> Vec<u8> { samples.iter().flat_map(|s| s.to_le_bytes()).collect() };
        const NATIVE: &str = "1.2.840.10008.1.2.1";
        assert_eq!(read(&words(&samples[..4]), &hints(NATIVE, 1, 0)), samples[..4]);
        assert_eq!(read(&words(&samples), &hints(NATIVE, 3, 0)), samples);
        let by_plane: Vec<u16> = (0..12).map(|i| samples[(i % 4) * 3 + i / 4]).collect();
        assert_eq!(read(&words(&by_plane), &hints(NATIVE, 3, 1)), samples);

        // Two planes, the high bytes first, each one run of four literals.
        let mut frame = vec![0u8; 64];
        for (at, v) in [(0, 2u32), (4, 64), (8, 69)] {
            frame[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        frame.push(3);
        frame.extend(samples[..4].iter().map(|s| (s >> 8) as u8));
        frame.push(3);
        frame.extend(samples[..4].iter().map(|s| *s as u8));
        assert_eq!(read(&frame, &hints("1.2.840.10008.1.2.5", 1, 0)), samples[..4]);
    }

    #[test]
    fn rle_rgb_deinterleaves_planes() {
        // 2x2 RGB, one PackBits literal-run segment per colour plane.
        fn seg(plane: &[u8]) -> Vec<u8> {
            let mut v = vec![(plane.len() - 1) as u8]; // literal run of len
            v.extend_from_slice(plane);
            v
        }
        let (r, g, b) = ([10u8, 20, 30, 40], [50u8, 60, 70, 80], [90u8, 100, 110, 120]);
        let (sr, sg, sb) = (seg(&r), seg(&g), seg(&b));
        let mut frame = vec![0u8; 64];
        frame[0..4].copy_from_slice(&3u32.to_le_bytes()); // 3 segments
        frame[4..8].copy_from_slice(&64u32.to_le_bytes()); // seg0 @ 64
        frame[8..12].copy_from_slice(&(64u32 + sr.len() as u32).to_le_bytes());
        frame[12..16]
            .copy_from_slice(&(64u32 + sr.len() as u32 + sg.len() as u32).to_le_bytes());
        frame.extend_from_slice(&sr);
        frame.extend_from_slice(&sg);
        frame.extend_from_slice(&sb);

        let hints = CodecHints {
            transfer_syntax: "1.2.840.10008.1.2.5",
            photometric: "RGB",
            samples_per_pixel: 3,
            bits_allocated: 8,
            planar_configuration: 0,
            sample_type: SampleType::U8,
            palette: None,
        };
        let img = decode_frame(&frame, TileDims { width: 2, height: 2 }, &hints)
            .expect("RLE RGB");
        // Interleaved colour-by-pixel: (R0,G0,B0),(R1,G1,B1),...
        assert_eq!(
            img.as_slice(),
            vec![10, 50, 90, 20, 60, 100, 30, 70, 110, 40, 80, 120]
        );
    }

    #[test]
    fn jpeg_with_wrong_bits_allocated_errors() {
        let hints = CodecHints {
            transfer_syntax: "1.2.840.10008.1.2.4.50",
            photometric: "YBR_FULL_422",
            samples_per_pixel: 3,
            bits_allocated: 16, // illegal for JPEG Baseline
            planar_configuration: 0,
            sample_type: SampleType::U8,
            palette: None,
        };
        let r = decode_frame(&[0u8; 64], TileDims { width: 8, height: 8 }, &hints);
        assert!(matches!(r, Err(Error::UnsupportedFormat(_))));
    }

    #[test]
    fn native_ybr_full_converts_to_rgb() {
        // RGB (200,100,50) encodes to YBR_FULL (124,86,182); the inverse
        // should recover the original within rounding.
        let hints = CodecHints {
            transfer_syntax: "1.2.840.10008.1.2.1",
            photometric: "YBR_FULL",
            samples_per_pixel: 3,
            bits_allocated: 8,
            planar_configuration: 0,
            sample_type: SampleType::U8,
            palette: None,
        };
        let img = decode_frame(&[124u8, 86, 182], TileDims { width: 1, height: 1 }, &hints)
            .expect("native YBR_FULL");
        assert_eq!(img.channels(), 3);
        let (r, g, b) = (img.as_slice()[0] as i32, img.as_slice()[1] as i32, img.as_slice()[2] as i32);
        assert!((r - 200).abs() <= 2, "r={r}");
        assert!((g - 100).abs() <= 2, "g={g}");
        assert!((b - 50).abs() <= 2, "b={b}");
    }

    /// 8-bit descriptor of `[count, first_mapped, bits]`, little-endian.
    fn desc8(count: u16, first: u16) -> Vec<u8> {
        let mut d = Vec::new();
        d.extend_from_slice(&count.to_le_bytes());
        d.extend_from_slice(&first.to_le_bytes());
        d.extend_from_slice(&8u16.to_le_bytes());
        d
    }

    #[test]
    fn palette_8bit_expands_indices_to_rgb() {
        // 4-entry palette, first-mapped 0.
        let (rd, gd, bd) = (
            [0u8, 10, 20, 30],
            [0u8, 40, 50, 60],
            [0u8, 70, 80, 90],
        );
        let d = desc8(4, 0);
        let lut = PaletteLut::from_rgb_tables((&d, &rd), (&d, &gd), (&d, &bd))
            .expect("build palette");
        let hints = CodecHints {
            transfer_syntax: "1.2.840.10008.1.2.1",
            photometric: "PALETTE COLOR",
            samples_per_pixel: 1,
            bits_allocated: 8,
            planar_configuration: 0,
            sample_type: SampleType::U8,
            palette: Some(&lut),
        };
        // 2x2 index frame; index 3 exercises the top of the table.
        let img = decode_frame(&[0u8, 1, 2, 3], TileDims { width: 2, height: 2 }, &hints)
            .expect("palette decode");
        assert_eq!(img.channels(), 3);
        assert_eq!(img.sample_type(), SampleType::U8);
        assert_eq!(
            img.as_slice(),
            vec![0, 0, 0, 10, 40, 70, 20, 50, 80, 30, 60, 90]
        );
    }

    #[test]
    fn palette_clamps_indices_out_of_range() {
        // first-mapped 2 over a 3-entry table: index 0/1 clamp low, 5 clamps high.
        let (rd, gd, bd) = ([11u8, 22, 33], [1u8, 2, 3], [4u8, 5, 6]);
        let d = desc8(3, 2);
        let lut = PaletteLut::from_rgb_tables((&d, &rd), (&d, &gd), (&d, &bd)).unwrap();
        assert_eq!(lut.rgb_at(0), [11, 1, 4]); // below first_mapped -> entry 0
        assert_eq!(lut.rgb_at(2), [11, 1, 4]); // == first_mapped -> entry 0
        assert_eq!(lut.rgb_at(3), [22, 2, 5]); // entry 1
        assert_eq!(lut.rgb_at(4), [33, 3, 6]); // entry 2 (last)
        assert_eq!(lut.rgb_at(5), [33, 3, 6]); // above range -> last entry
    }

    #[test]
    fn palette_16bit_reduces_to_msb() {
        // 16-bit entries spanning the full range: MSB reduction (>>8).
        // count=2, first=0, bits=16.
        let mut d = Vec::new();
        d.extend_from_slice(&2u16.to_le_bytes());
        d.extend_from_slice(&0u16.to_le_bytes());
        d.extend_from_slice(&16u16.to_le_bytes());
        // entry0=0x0000, entry1=0xABCD -> MSB 0x00, 0xAB
        let data: Vec<u8> = vec![0x00, 0x00, 0xCD, 0xAB];
        let (first, entries) = decode_channel_lut(&d, &data, "red").unwrap();
        assert_eq!(first, 0);
        assert_eq!(entries, vec![0x00, 0xAB]);
    }

    #[test]
    fn palette_16bit_falls_back_to_low_byte_when_high_all_zero() {
        // 16-bit descriptor but every entry fits in 8 bits (high byte 0):
        // reduce to the low byte instead of a table of zeros.
        let mut d = Vec::new();
        d.extend_from_slice(&2u16.to_le_bytes());
        d.extend_from_slice(&0u16.to_le_bytes());
        d.extend_from_slice(&16u16.to_le_bytes());
        let data: Vec<u8> = vec![0x11, 0x00, 0x22, 0x00];
        let (_, entries) = decode_channel_lut(&d, &data, "red").unwrap();
        assert_eq!(entries, vec![0x11, 0x22]);
    }

    #[test]
    fn palette_missing_lut_errors() {
        let hints = CodecHints {
            transfer_syntax: "1.2.840.10008.1.2.1",
            photometric: "PALETTE COLOR",
            samples_per_pixel: 1,
            bits_allocated: 8,
            planar_configuration: 0,
            sample_type: SampleType::U8,
            palette: None,
        };
        let r = decode_frame(&[0u8; 4], TileDims { width: 2, height: 2 }, &hints);
        assert!(matches!(r, Err(Error::InvalidFormat(_))));
    }
}
