// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The `/Thumbnail` stream, a 24-byte OLE prefix wrapping a Windows BMP.
//!
//! This is the acquisition software's saved display bitmap rather than a
//! downsample of the image. For a single-field file it does show the whole
//! image, but for a mosaic it shows whatever region the operator had on screen
//! when they saved, which is a zoomed-in crop rather than an overview. It is
//! therefore exposed as [`petunia_core::ImageRole::Thumbnail`], which is what
//! the format calls it, and should not be treated as a macro or a level.
//!
//! The BMP is the simplest form the spec allows, at 24 bits per pixel,
//! uncompressed, bottom-up, with 4-byte-aligned rows. That is the only variant
//! decoded, and anything else is a typed error.

use petunia_core::{Array, ChannelStorage, Error, Result, SampleType};

/// CLSID (16 bytes) + two `u32`s, the second being the BMP's length.
const OLE_PREFIX: usize = 24;
const BMP_FILE_HEADER: usize = 14;

fn bad(msg: impl Into<String>) -> Error {
    Error::InvalidFormat(format!("ZVI thumbnail: {}", msg.into()))
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn i32_at(b: &[u8], o: usize) -> i32 {
    i32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

/// Decode the `/Thumbnail` stream into an RGB [`Array`].
pub fn decode(stream: &[u8]) -> Result<Array> {
    if stream.len() < OLE_PREFIX + BMP_FILE_HEADER + 40 {
        return Err(bad(format!("stream is only {} bytes", stream.len())));
    }
    let bmp = &stream[OLE_PREFIX..];
    if &bmp[..2] != b"BM" {
        return Err(bad("no BM signature after the OLE prefix"));
    }
    let data_offset = u32_at(bmp, 10) as usize;
    let header_size = u32_at(bmp, 14) as usize;
    if header_size < 40 {
        return Err(bad(format!("unsupported DIB header size {header_size}")));
    }
    let width = i32_at(bmp, 18);
    let height = i32_at(bmp, 22);
    let bits = u16_at(bmp, 28);
    let compression = u32_at(bmp, 30);
    if bits != 24 || compression != 0 {
        return Err(Error::UnsupportedFormat(format!(
            "ZVI thumbnail is {bits}-bit with compression {compression}; \
             only uncompressed 24-bit is implemented"
        )));
    }
    if width <= 0 || height == 0 {
        return Err(bad(format!("implausible size {width}x{height}")));
    }
    // A negative height means the rows are already top-down. Zeiss writes
    // bottom-up (positive), but the flag costs one line to honour.
    let top_down = height < 0;
    let h = height.unsigned_abs();
    let w = width as u32;

    // Summed as `u64`, which holds any size the header can state. The rows
    // are in memory once they fit the stream, so nothing after this can wrap.
    let row_bytes = (u64::from(w) * 3).next_multiple_of(4);
    let need = data_offset as u64 + row_bytes * u64::from(h);
    if need > bmp.len() as u64 {
        return Err(bad(format!(
            "needs {need} bytes for {w}x{h} but the BMP is {}",
            bmp.len()
        )));
    }
    let row_bytes = row_bytes as usize;

    let mut out = vec![0u8; w as usize * h as usize * 3];
    for y in 0..h as usize {
        // Bottom-up: source row 0 is the *last* output row.
        let src_row = if top_down { y } else { h as usize - 1 - y };
        let src = data_offset + src_row * row_bytes;
        let dst = y * w as usize * 3;
        for x in 0..w as usize {
            // BMP stores BGR; petunia hands back RGB.
            let s = src + x * 3;
            let d = dst + x * 3;
            out[d] = bmp[s + 2];
            out[d + 1] = bmp[s + 1];
            out[d + 2] = bmp[s];
        }
    }
    Array::from_raw(out, [1, 1, h, w, 3], ChannelStorage::Interleaved, SampleType::U8)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 2x2 bottom-up 24-bit BMP wrapped in the OLE prefix.
    fn sample(top_down: bool) -> Vec<u8> {
        let w = 2i32;
        let h = if top_down { -2i32 } else { 2i32 };
        let row = 8usize; // 2 px * 3 B = 6, padded to 8
        let mut bmp = vec![0u8; 54 + row * 2];
        bmp[..2].copy_from_slice(b"BM");
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&w.to_le_bytes());
        bmp[22..26].copy_from_slice(&h.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        // first stored row = BGR red, green ; second = blue, white
        bmp[54..60].copy_from_slice(&[0, 0, 255, 0, 255, 0]);
        bmp[54 + row..54 + row + 6].copy_from_slice(&[255, 0, 0, 255, 255, 255]);
        let mut out = vec![0u8; OLE_PREFIX];
        out.extend_from_slice(&bmp);
        out
    }

    #[test]
    fn decodes_bgr_to_rgb_bottom_up() {
        let img = decode(&sample(false)).unwrap();
        assert_eq!((img.width(), img.height(), img.channels()), (2, 2, 3));
        // Bottom-up: the stored first row lands at the bottom of the output.
        assert_eq!(&img.as_slice()[0..6], &[0, 0, 255, 255, 255, 255]); // blue, white
        assert_eq!(&img.as_slice()[6..12], &[255, 0, 0, 0, 255, 0]); // red, green
    }

    #[test]
    fn honours_a_top_down_height() {
        let img = decode(&sample(true)).unwrap();
        assert_eq!(&img.as_slice()[0..6], &[255, 0, 0, 0, 255, 0]);
    }

    /// The header may state any size. A row or a bitmap of more bytes than a
    /// count holds is an error, where the product cut to a count's bits would
    /// pass for a bitmap that fits the stream.
    #[test]
    fn rejects_a_size_past_any_count() {
        // Rows of 2^32 + 8 bytes; 2^16 + 1 rows of 65536 bytes; the largest.
        for (w, h) in [(1_431_655_768i32, 1i32), (21_845, 65_537), (i32::MAX, i32::MIN), (i32::MAX, i32::MAX)] {
            let mut s = sample(false);
            s[OLE_PREFIX + 18..OLE_PREFIX + 22].copy_from_slice(&w.to_le_bytes());
            s[OLE_PREFIX + 22..OLE_PREFIX + 26].copy_from_slice(&h.to_le_bytes());
            assert!(matches!(decode(&s), Err(Error::InvalidFormat(_))), "{w} x {h}");
        }
    }

    #[test]
    fn rejects_compressed_or_paletted_bitmaps() {
        let mut s = sample(false);
        s[OLE_PREFIX + 28..OLE_PREFIX + 30].copy_from_slice(&8u16.to_le_bytes());
        assert!(matches!(decode(&s), Err(Error::UnsupportedFormat(_))));
    }

    #[test]
    fn rejects_a_truncated_stream() {
        assert!(decode(&[0u8; 10]).is_err());
        let mut s = sample(false);
        s.truncate(OLE_PREFIX + 54 + 4);
        assert!(matches!(decode(&s), Err(Error::InvalidFormat(_))));
    }
}
