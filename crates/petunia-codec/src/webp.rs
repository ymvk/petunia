// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! WebP decode.
//!
//! For TIFF WebP tiles (compression `50001`) in tiled-TIFF exports. Such tiles
//! are small, so a whole-buffer decode is enough and there is no cropped path.

use std::io::Cursor;

use petunia_core::{Array, ChannelStorage, Error, Result, SampleType};

type Decoder<'a> = image_webp::WebPDecoder<Cursor<&'a [u8]>>;

/// The alpha flag's bit, in the flags byte of an extended header and in the
/// top byte of a lossless header word.
const ALPHA_FLAG: u8 = 0x10;

/// Decode a complete WebP image, lossy VP8 or lossless VP8L, into an 8-bit
/// RGB or RGBA [`Array`].
///
/// The channel count follows the image's alpha flag, so an image that declares
/// no alpha decodes to RGB. [`decode_rgba`] always returns four channels.
///
/// # Errors
///
/// [`Error::Decode`] when the bitstream is malformed, and
/// [`Error::InvalidFormat`] when its dimensions and buffer size disagree.
pub fn decode(bytes: &[u8]) -> Result<Array> {
    read(open(bytes)?)
}

/// Decode a complete WebP image into an 8-bit RGBA [`Array`] of four channels,
/// whether or not the image declares alpha.
///
/// An encoder clears the alpha flag of an image whose pixels are all opaque,
/// even one cut from an RGBA source. A four-sample TIFF of WebP tiles therefore
/// holds tiles that [`decode`] returns as RGB. Here a lossless image keeps the
/// alpha stored in its pixels, because its header flag is only a hint to the
/// reader. A lossy image with no alpha data is opaque, and its alpha is 255.
///
/// # Errors
///
/// As [`decode`].
pub fn decode_rgba(bytes: &[u8]) -> Result<Array> {
    let mut decoder = open(bytes)?;
    if decoder.has_alpha() || decoder.is_animated() {
        return read(decoder);
    }
    if !decoder.is_lossy()
        && let Some(at) = alpha_flag_offset(bytes)
    {
        let mut flagged = bytes.to_vec();
        flagged[at] |= ALPHA_FLAG;
        return read(open(&flagged)?);
    }
    let (w, h) = decoder.dimensions();
    let px = w as usize * h as usize;
    let mut data = vec![u8::MAX; px * 4];
    decoder.read_image(&mut data[..px * 3]).map_err(decode_error)?;
    // Spread the RGB pixels to four bytes each, from the last pixel back, so a
    // pixel's bytes move before a later pixel's write reaches them.
    for i in (0..px).rev() {
        data.copy_within(i * 3..i * 3 + 3, i * 4);
        data[i * 4 + 3] = u8::MAX;
    }
    Array::from_raw(data, [1, 1, h, w, 4], ChannelStorage::Interleaved, SampleType::U8)
}

/// Where a lossless image's alpha flag sits. After the 12-byte file header come
/// the first chunk's code and 4-byte size. The flag is then bit 4 of the flags
/// byte of an extended (`VP8X`) header, or of the top byte of the word after a
/// simple lossless (`VP8L`) chunk's signature byte.
fn alpha_flag_offset(bytes: &[u8]) -> Option<usize> {
    let at = match bytes.get(12..16)? {
        b"VP8X" => 20,
        b"VP8L" => 24,
        _ => return None,
    };
    (at < bytes.len()).then_some(at)
}

fn decode_error(e: image_webp::DecodingError) -> Error {
    Error::Decode(format!("webp: {e}").into())
}

fn open(bytes: &[u8]) -> Result<Decoder<'_>> {
    image_webp::WebPDecoder::new(Cursor::new(bytes)).map_err(decode_error)
}

/// Decode into a buffer of the size and channel count the image declares.
fn read(mut decoder: Decoder<'_>) -> Result<Array> {
    let (w, h) = decoder.dimensions();
    // Size the buffer from the decoder and derive the channel count from it, so
    // the `Array::from_raw` length check can never disagree with `has_alpha`'s
    // RGB-vs-RGBA choice.
    let size = decoder
        .output_buffer_size()
        .ok_or_else(|| Error::InvalidFormat("webp: output buffer size overflow".into()))?;
    let px = w as usize * h as usize;
    if px == 0 || size % px != 0 {
        return Err(Error::InvalidFormat(format!(
            "webp: {size}-byte output not a whole number of channels for {w}x{h}"
        )));
    }
    let n_channels = (size / px) as u32;
    let mut data = petunia_kernels::mem::zeroed(size);
    decoder.read_image(&mut data).map_err(decode_error)?;
    Array::from_raw(data, [1, 1, h, w, n_channels], ChannelStorage::Interleaved, SampleType::U8)
}

#[cfg(test)]
mod tests {
    use super::*;

    use image_webp::{ColorType, WebPEncoder};

    #[test]
    fn rejects_non_webp() {
        assert!(decode(b"not a webp file at all").is_err());
        assert!(decode_rgba(b"not a webp file at all").is_err());
    }

    /// A 16x16 lossy image with no alpha data, a simple `VP8 ` file.
    const LOSSY_RGB: [u8; 78] = [
        0x52, 0x49, 0x46, 0x46, 0x46, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
        0x3a, 0x00, 0x00, 0x00, 0xf0, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x10, 0x00, 0x10, 0x00, 0x02, 0x80,
        0x42, 0x25, 0xb0, 0x02, 0xb0, 0x01, 0x0f, 0x0b, 0xfb, 0xcc, 0x08, 0x80, 0x00, 0xfe, 0xfb, 0x19,
        0x06, 0x8c, 0xaf, 0x13, 0x6e, 0x55, 0x77, 0x15, 0x66, 0x23, 0xb1, 0x87, 0x8f, 0x56, 0x44, 0x1f,
        0xc6, 0x2a, 0xff, 0x93, 0x5e, 0xea, 0x7f, 0xaa, 0xe3, 0xf4, 0xbf, 0x17, 0x20, 0x00,
    ];

    const W: u32 = 13;
    const H: u32 = 7;

    /// RGBA pixels of a `W` x `H` image, with alpha 255 when `opaque`.
    fn pixels(opaque: bool) -> Vec<u8> {
        let mut px = Vec::new();
        for i in 0..W * H {
            let alpha = if opaque { 255 } else { (i * 37 % 256) as u8 };
            px.extend_from_slice(&[(i * 7) as u8, (i * 11 + 3) as u8, (i * 5 + 9) as u8, alpha]);
        }
        px
    }

    fn rgb_of(rgba: &[u8]) -> Vec<u8> {
        rgba.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect()
    }

    /// A lossless file, extended (with a metadata chunk) when `extended`.
    fn lossless(px: &[u8], color: ColorType, extended: bool) -> Vec<u8> {
        let mut out = Vec::new();
        let mut encoder = WebPEncoder::new(&mut out);
        if extended {
            encoder.set_xmp_metadata(b"<x/>".to_vec());
        }
        encoder.encode(px, W, H, color).unwrap();
        out
    }

    #[test]
    fn opaque_lossless_rgb_gains_an_opaque_alpha() {
        let px = pixels(true);
        let file = lossless(&rgb_of(&px), ColorType::Rgb8, false);
        assert_eq!(&file[12..16], b"VP8L");
        let rgb = decode(&file).unwrap();
        assert_eq!(rgb.channels(), 3);
        let rgba = decode_rgba(&file).unwrap();
        assert_eq!((rgba.width(), rgba.height(), rgba.channels()), (W, H, 4));
        assert_eq!(rgba.into_vec(), px);
    }

    #[test]
    fn lossless_alpha_survives_a_cleared_hint() {
        let px = pixels(false);
        let mut file = lossless(&px, ColorType::Rgba8, false);
        assert_eq!(decode_rgba(&file).unwrap().into_vec(), px);
        // Clear the header's alpha hint. The stored alpha must come back unchanged.
        assert_ne!(file[24] & ALPHA_FLAG, 0);
        file[24] &= !ALPHA_FLAG;
        assert_eq!(decode(&file).unwrap().channels(), 3);
        assert_eq!(decode_rgba(&file).unwrap().into_vec(), px);
    }

    #[test]
    fn extended_lossless_alpha_survives_a_cleared_flag() {
        let px = pixels(false);
        let mut file = lossless(&px, ColorType::Rgba8, true);
        assert_eq!(&file[12..16], b"VP8X");
        assert_ne!(file[20] & ALPHA_FLAG, 0);
        file[20] &= !ALPHA_FLAG;
        assert_eq!(decode(&file).unwrap().channels(), 3);
        assert_eq!(decode_rgba(&file).unwrap().into_vec(), px);
    }

    #[test]
    fn lossy_without_alpha_data_is_opaque() {
        let rgb = decode(&LOSSY_RGB).unwrap();
        assert_eq!((rgb.width(), rgb.height(), rgb.channels()), (16, 16, 3));
        let rgba = decode_rgba(&LOSSY_RGB).unwrap();
        assert_eq!(rgba.channels(), 4);
        let rgba = rgba.into_vec();
        assert!(rgba.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
        assert_eq!(rgb_of(&rgba), rgb.into_vec());
    }

    #[test]
    fn alpha_flag_offsets() {
        assert_eq!(alpha_flag_offset(b"RIFF\0\0\0\0WEBPVP8X\0\0\0\0\0"), Some(20));
        assert_eq!(alpha_flag_offset(b"RIFF\0\0\0\0WEBPVP8L\0\0\0\0\x2f\0\0\0\0"), Some(24));
        assert_eq!(alpha_flag_offset(b"RIFF\0\0\0\0WEBPVP8L\0\0\0\0\x2f"), None);
        assert_eq!(alpha_flag_offset(&LOSSY_RGB), None);
        assert_eq!(alpha_flag_offset(b"RIFF"), None);
    }
}
