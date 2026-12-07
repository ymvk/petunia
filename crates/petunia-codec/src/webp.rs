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

/// Decode a complete WebP image, lossy VP8 or lossless VP8L, into an 8-bit
/// RGB or RGBA [`Array`].
///
/// # Errors
///
/// [`Error::Decode`] when the bitstream is malformed, and
/// [`Error::InvalidFormat`] when its dimensions and buffer size disagree.
pub fn decode(bytes: &[u8]) -> Result<Array> {
    let mut decoder = image_webp::WebPDecoder::new(Cursor::new(bytes))
        .map_err(|e| Error::Decode(format!("webp: {e}").into()))?;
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
    let mut data = vec![0u8; size];
    decoder
        .read_image(&mut data)
        .map_err(|e| Error::Decode(format!("webp: {e}").into()))?;
    Array::from_raw(data, [1, 1, h, w, n_channels], ChannelStorage::Interleaved, SampleType::U8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_non_webp() {
        assert!(decode(b"not a webp file at all").is_err());
    }
}
