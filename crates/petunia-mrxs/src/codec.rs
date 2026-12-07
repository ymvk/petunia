// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Tile codec dispatch.
//!
//! MIRAX stores each pyramid tile as one of three encodings inside the
//! Data files.
//!
//! - `JPEG` is a standard 8-bit YCbCr-encoded JPEG, decoded to RGB through
//!   `petunia-codec`.
//! - `PNG` is 8-bit RGB or RGBA, expanded from a palette where the file uses
//!   one, decoded via `zune-png`. Alpha is dropped, because MIRAX tiles
//!   composite onto an opaque background and no fixture carries a meaningful
//!   alpha channel.
//! - `BMP24` is an uncompressed Windows BMP at 24 bits per pixel, hand-rolled
//!   over BITMAPFILEHEADER and BITMAPINFOHEADER with a BGR to RGB swap and an
//!   optional bottom-up row reversal. About 70 lines is cheaper than another
//!   dependency.
//!
//! Every decoder emits `(SampleType::U8, n_channels = 3)`. Output buffers
//! are tightly packed (no row padding).

use petunia_core::{Array, ChannelStorage, SampleType};
use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_png::PngDecoder;

use crate::error::{Error, Result};

/// Codec discriminant matching the `IMAGE_FORMAT` value in
/// `[LAYER_X_LEVEL_Y_SECTION]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileCodec {
    Jpeg,
    Png,
    Bmp24,
}

impl TileCodec {
    /// Parse the manifest's `IMAGE_FORMAT` string.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "JPEG" => Ok(Self::Jpeg),
            "PNG" => Ok(Self::Png),
            "BMP24" => Ok(Self::Bmp24),
            other => Err(Error::UnsupportedFormat(format!(
                "MIRAX tile codec: {other}"
            ))),
        }
    }
}

/// Decode one tile blob from a Data file into a 3-channel u8 image.
pub fn decode_tile(bytes: &[u8], codec: TileCodec) -> Result<Array> {
    match codec {
        TileCodec::Jpeg => decode_jpeg(bytes),
        TileCodec::Png => decode_png(bytes),
        TileCodec::Bmp24 => decode_bmp24(bytes),
    }
}

fn decode_jpeg(bytes: &[u8]) -> Result<Array> {
    // MIRAX JPEG tiles are 3-channel RGB camera frames.
    petunia_codec::jpeg::Jpeg::new(bytes, petunia_codec::jpeg::Channels::Rgb, 1 << 20).decode()
}

/// Extract the embedded ICC color profile from a JPEG tile's APP2 `ICC_PROFILE`
/// segments, if present.
///
/// MIRAX has no container-level ICC tag, so any profile lives here. This is a
/// header-only parse (no pixel decode, so it's cheap) and returns `None` on any
/// decode error or when the tile carries no profile.
pub fn jpeg_icc_profile(bytes: &[u8]) -> Option<Vec<u8>> {
    petunia_codec::jpeg::icc_profile(bytes)
}

fn decode_png(bytes: &[u8]) -> Result<Array> {
    // A scanner's tile is a plain 8-bit PNG, which the codec crate decodes on
    // its own inflate; anything else goes to the general decoder below.
    let plain = petunia_codec::png::decode(bytes).map_err(|e| Error::InvalidFormat(format!("MIRAX PNG decode: {e}")))?;
    if let Some(png) = plain {
        let pixels = png.width as usize * png.height as usize;
        let rgb = match png.channels {
            3 => png.pixels,
            4 => drop_alpha(&png.pixels, pixels),
            1 => replicate_luma(&png.pixels, pixels),
            _ => replicate_luma_alpha(&png.pixels, pixels),
        };
        return Array::from_raw(rgb, [1, 1, png.height, png.width, 3], ChannelStorage::Interleaved, SampleType::U8);
    }
    let mut decoder = PngDecoder::new(ZCursor::new(bytes));
    decoder
        .decode_headers()
        .map_err(|e| Error::InvalidFormat(format!("MIRAX PNG header decode: {e:?}")))?;
    let (w, h) = decoder
        .dimensions()
        .ok_or_else(|| Error::InvalidFormat("MIRAX PNG missing dimensions".into()))?;
    let cs = decoder
        .colorspace()
        .ok_or_else(|| Error::InvalidFormat("MIRAX PNG missing colorspace".into()))?;
    let result = decoder
        .decode()
        .map_err(|e| Error::InvalidFormat(format!("MIRAX PNG decode: {e:?}")))?;
    let raw = result
        .u8()
        .ok_or_else(|| Error::UnsupportedFormat("MIRAX PNG must be 8-bit".into()))?;
    let w = w as u32;
    let h = h as u32;
    let pixels = (w as usize) * (h as usize);
    let rgb = match cs {
        ColorSpace::RGB => {
            if raw.len() != pixels * 3 {
                return Err(Error::InvalidFormat(format!(
                    "MIRAX PNG RGB decoded {} bytes, expected {}",
                    raw.len(),
                    pixels * 3
                )));
            }
            raw
        }
        ColorSpace::RGBA => {
            if raw.len() != pixels * 4 {
                return Err(Error::InvalidFormat(format!(
                    "MIRAX PNG RGBA decoded {} bytes, expected {}",
                    raw.len(),
                    pixels * 4
                )));
            }
            drop_alpha(&raw, pixels)
        }
        ColorSpace::Luma => {
            if raw.len() != pixels {
                return Err(Error::InvalidFormat(format!(
                    "MIRAX PNG Luma decoded {} bytes, expected {pixels}",
                    raw.len()
                )));
            }
            replicate_luma(&raw, pixels)
        }
        ColorSpace::LumaA => {
            if raw.len() != pixels * 2 {
                return Err(Error::InvalidFormat(format!(
                    "MIRAX PNG LumaA decoded {} bytes, expected {}",
                    raw.len(),
                    pixels * 2
                )));
            }
            replicate_luma_alpha(&raw, pixels)
        }
        other => {
            return Err(Error::UnsupportedFormat(format!(
                "MIRAX PNG colorspace {other:?}"
            )));
        }
    };
    Array::from_raw(rgb, [1, 1, h, w, 3], ChannelStorage::Interleaved, SampleType::U8)
}

fn drop_alpha(rgba: &[u8], pixels: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels * 3);
    for px in rgba.as_chunks::<4>().0 {
        out.extend_from_slice(&px[..3]);
    }
    out
}

fn replicate_luma(luma: &[u8], pixels: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels * 3);
    for &v in luma {
        out.extend_from_slice(&[v, v, v]);
    }
    out
}

fn replicate_luma_alpha(la: &[u8], pixels: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels * 3);
    for px in la.as_chunks::<2>().0 {
        let v = px[0];
        out.extend_from_slice(&[v, v, v]);
    }
    out
}

/// Decode an uncompressed 24-bpp Windows BMP into a tightly packed RGB buffer.
///
/// Handles bottom-up (positive `bi_height`) and top-down (negative `bi_height`)
/// layouts; expects `bi_planes == 1` and `bi_compression == BI_RGB (0)`.
fn decode_bmp24(bytes: &[u8]) -> Result<Array> {
    if bytes.len() < 14 + 40 {
        return Err(Error::InvalidFormat("MIRAX BMP24 truncated header".into()));
    }
    if &bytes[0..2] != b"BM" {
        return Err(Error::InvalidFormat("MIRAX BMP24 missing 'BM' magic".into()));
    }
    let data_offset = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    let dib_size = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]) as usize;
    if dib_size < 40 {
        return Err(Error::UnsupportedFormat(format!(
            "MIRAX BMP24 DIB header is {dib_size} bytes (need V3+, >=40)"
        )));
    }
    if bytes.len() < 14 + dib_size {
        return Err(Error::InvalidFormat("MIRAX BMP24 truncated DIB header".into()));
    }
    let width = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
    let height_raw = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
    let planes = u16::from_le_bytes([bytes[26], bytes[27]]);
    let bit_count = u16::from_le_bytes([bytes[28], bytes[29]]);
    let compression = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);
    if planes != 1 {
        return Err(Error::InvalidFormat(format!(
            "MIRAX BMP24 planes={planes} (must be 1)"
        )));
    }
    if bit_count != 24 {
        return Err(Error::UnsupportedFormat(format!(
            "MIRAX BMP24 bit_count={bit_count} (only 24 supported)"
        )));
    }
    if compression != 0 {
        return Err(Error::UnsupportedFormat(format!(
            "MIRAX BMP24 compression={compression} (only BI_RGB / 0 supported)"
        )));
    }
    if width <= 0 {
        return Err(Error::InvalidFormat(format!(
            "MIRAX BMP24 width={width} (must be positive)"
        )));
    }
    let bottom_up = height_raw > 0;
    let height = height_raw.unsigned_abs();
    let width_u = width as u32;
    if height == 0 {
        return Err(Error::InvalidFormat("MIRAX BMP24 height=0".into()));
    }

    // Each row is `width * 3` bytes, then zero-padded to a 4-byte
    // boundary.
    let row_bytes = (width_u as usize) * 3;
    let row_stride = (row_bytes + 3) & !3usize;
    let total = row_stride * height as usize;
    if data_offset > bytes.len() || bytes.len() - data_offset < total {
        return Err(Error::InvalidFormat(format!(
            "MIRAX BMP24 pixel data short: need {total} bytes at offset {data_offset}, have {}",
            bytes.len().saturating_sub(data_offset)
        )));
    }
    let raw = &bytes[data_offset..data_offset + total];

    let mut out = vec![0u8; (width_u as usize) * (height as usize) * 3];
    for dst_row in 0..height as usize {
        // BMP rows: bottom-up means file row `height - 1 - dst_row`
        // corresponds to image row `dst_row`.
        let src_row = if bottom_up {
            (height as usize - 1) - dst_row
        } else {
            dst_row
        };
        let src = &raw[src_row * row_stride..src_row * row_stride + row_bytes];
        let dst = &mut out[dst_row * row_bytes..dst_row * row_bytes + row_bytes];
        // BGR -> RGB via platform kernel.
        dst.copy_from_slice(src);
        petunia_kernels::swap::swap_rb(dst, 3, 1);
    }
    Array::from_raw(out, [1, 1, height, width_u, 3], ChannelStorage::Interleaved, SampleType::U8)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_bmp24(width: u32, height: i32, rgb_rows_top_down: &[Vec<[u8; 3]>]) -> Vec<u8> {
        // Compose the BMP file: file header + DIB v3 + raw BGR rows
        // padded to 4 bytes. `height > 0` means bottom-up, so we reverse
        // the input rows in that case.
        assert_eq!(rgb_rows_top_down.len() as u32, height.unsigned_abs());
        let row_bytes = (width as usize) * 3;
        let row_stride = (row_bytes + 3) & !3usize;
        let pixel_total = row_stride * height.unsigned_abs() as usize;
        let data_offset: u32 = 14 + 40;
        let file_size = data_offset + pixel_total as u32;

        let mut buf = Vec::with_capacity(file_size as usize);
        buf.extend_from_slice(b"BM");
        buf.extend_from_slice(&file_size.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // reserved
        buf.extend_from_slice(&data_offset.to_le_bytes());
        // DIB v3
        buf.extend_from_slice(&40u32.to_le_bytes());
        buf.extend_from_slice(&(width as i32).to_le_bytes());
        buf.extend_from_slice(&height.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // planes
        buf.extend_from_slice(&24u16.to_le_bytes()); // bit_count
        buf.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
        buf.extend_from_slice(&(pixel_total as u32).to_le_bytes());
        buf.extend_from_slice(&[0u8; 16]); // remaining DIB v3 fields
        // Pixel data.
        let bottom_up = height > 0;
        let mut rows: Vec<&Vec<[u8; 3]>> = rgb_rows_top_down.iter().collect();
        if bottom_up {
            rows.reverse();
        }
        for row in rows {
            for px in row {
                buf.extend_from_slice(&[px[2], px[1], px[0]]); // RGB -> BGR
            }
            // Pad to row_stride.
            if row_stride > row_bytes {
                buf.resize(buf.len() + (row_stride - row_bytes), 0);
            }
        }
        buf
    }

    #[test]
    fn decodes_bmp24_bottom_up() {
        let rows = vec![
            vec![[0xFF, 0x00, 0x00]; 3],
            vec![[0x00, 0xFF, 0x00]; 3],
        ];
        let bytes = make_bmp24(3, 2, &rows);
        let img = decode_bmp24(&bytes).unwrap();
        assert_eq!(img.width(), 3);
        assert_eq!(img.height(), 2);
        assert_eq!(img.channels(), 3);
        // Top row should be red.
        assert_eq!(&img.as_slice()[..9], &[0xFF, 0, 0, 0xFF, 0, 0, 0xFF, 0, 0]);
        // Bottom row should be green.
        assert_eq!(
            &img.as_slice()[9..],
            &[0, 0xFF, 0, 0, 0xFF, 0, 0, 0xFF, 0]
        );
    }

    #[test]
    fn decodes_bmp24_top_down() {
        let rows = vec![
            vec![[0x00, 0x00, 0xFF]; 1],
            vec![[0xFF, 0xFF, 0xFF]; 1],
        ];
        let bytes = make_bmp24(1, -2, &rows);
        let img = decode_bmp24(&bytes).unwrap();
        assert_eq!(img.width(), 1);
        assert_eq!(img.height(), 2);
        // Top row is blue, bottom row is white. Top-down so no reversal.
        assert_eq!(&img.as_slice()[..3], &[0, 0, 0xFF]);
        assert_eq!(&img.as_slice()[3..], &[0xFF, 0xFF, 0xFF]);
    }

    #[test]
    fn rejects_bmp_non_bm_magic() {
        let mut bytes = vec![0u8; 60];
        bytes[0] = b'X';
        assert!(decode_bmp24(&bytes).is_err());
    }

    #[test]
    fn rejects_bmp_non_24_bpp() {
        // Hand-craft a header that says 32 bpp.
        let mut bytes = make_bmp24(1, 1, &[vec![[0, 0, 0]]]);
        // Patch bit_count at byte 28.
        bytes[28] = 32;
        bytes[29] = 0;
        assert!(decode_bmp24(&bytes).is_err());
    }

    #[test]
    fn parses_codec_names() {
        assert_eq!(TileCodec::parse("JPEG").unwrap(), TileCodec::Jpeg);
        assert_eq!(TileCodec::parse("PNG").unwrap(), TileCodec::Png);
        assert_eq!(TileCodec::parse("BMP24").unwrap(), TileCodec::Bmp24);
        assert!(TileCodec::parse("WEBP").is_err());
    }
}
