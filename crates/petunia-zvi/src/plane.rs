// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The image header of one `Item(n)/Contents` stream, and where its pixels
//! start.
//!
//! The stream opens with a [`crate::variant`] preamble, the same
//! self-describing sequence the metadata streams use, here listing the plane's
//! child storages. A fixed 28-byte header of seven `i32`s follows, then the raw
//! pixel bytes to the end of the stream. Nothing is compressed.
//!
//! The preamble is variable-length, since it names the plane's children, so the
//! header's offset is not a constant. It is found by parsing the preamble and
//! then confirmed by [`PlaneHeader::parse`]'s size identity.
//!
//! ```text
//! stream_size - (preamble_end + 28) == width * height * bytes_per_pixel
//! ```
//!
//! A misplaced cursor would have to produce a plausible width, height and
//! bytes-per-pixel that also multiply out to the exact remaining length, so the
//! check is what establishes that the header really is where it was found.

use petunia_core::{Error, Result, SampleType};

use crate::variant::Cursor;

/// Length of the fixed header that immediately precedes the pixel bytes.
const HEADER_BYTES: usize = 28;

/// ZVI pixel format codes.
///
/// Only [`PixelFormat::Gray16`] is implemented, because it is the only one the
/// corpus contains and no file exists to check the rest against. The
/// multi-channel codes are the reason. Their sample order is
/// byte-order-sensitive, since Zeiss stores BGR but *which* codes are BGR and
/// at what depth is the sort of thing a guess gets wrong half the time, and a
/// channel-swapped slide is worse than one that refuses to open, because
/// nothing downstream can tell.
///
/// [`PixelFormat::classify`] therefore names the code it saw and stops. When a
/// fixture arrives, the new arm is a few lines and a test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// Code 4, being 16-bit unsigned grayscale, one channel, little-endian.
    Gray16,
}

impl PixelFormat {
    pub fn code(self) -> i32 {
        match self {
            PixelFormat::Gray16 => 4,
        }
    }

    pub fn sample_type(self) -> SampleType {
        match self {
            PixelFormat::Gray16 => SampleType::U16,
        }
    }

    /// Samples per pixel.
    pub fn channels(self) -> u32 {
        match self {
            PixelFormat::Gray16 => 1,
        }
    }

    /// Bytes per pixel, which the file states independently in its header;
    /// [`PlaneHeader::parse`] checks the two agree.
    pub fn bytes_per_pixel(self) -> u32 {
        self.sample_type().bytes() as u32 * self.channels()
    }

    /// Map a ZVI pixel-format code, or name the code and refuse it.
    pub fn classify(code: i32, bytes_per_pixel: i32) -> Result<PixelFormat> {
        match code {
            4 => Ok(PixelFormat::Gray16),
            other => Err(Error::UnsupportedFormat(format!(
                "ZVI pixel format {other} ({bytes_per_pixel} bytes/pixel) is not implemented. \
                 Only format 4 (16-bit grayscale) is: it is the only one the project has a \
                 file for, and the multi-channel formats store samples in an order that \
                 cannot be confirmed without one - guessing it would silently swap the \
                 colour channels of every slide. Please open an issue with a sample file."
            ))),
        }
    }
}

/// The parsed header of one plane stream.
#[derive(Debug, Clone, Copy)]
pub struct PlaneHeader {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    /// Byte offset of the first pixel within the stream.
    pub data_offset: u64,
}

impl PlaneHeader {
    pub fn bytes_per_pixel(&self) -> u32 {
        self.format.bytes_per_pixel()
    }

    /// Bytes in one row of pixels.
    pub fn row_bytes(&self) -> usize {
        self.width as usize * self.bytes_per_pixel() as usize
    }

    /// Where in the stream pixel `x` of row `y` is.
    ///
    /// Summed as `u64`, because a plane can hold more bytes than a `usize`
    /// counts where that is 32 bits.
    pub(crate) fn offset_of(&self, y: usize, x: usize) -> u64 {
        let pixel = y as u64 * u64::from(self.width) + x as u64;
        self.data_offset + pixel * u64::from(self.bytes_per_pixel())
    }

    /// Parse the preamble + header of a plane stream.
    ///
    /// `head` must hold at least the preamble and header; `stream_size` is the
    /// full length of the stream, which is what makes the size identity
    /// checkable from a partial read.
    pub fn parse(head: &[u8], stream_size: u64) -> Result<PlaneHeader> {
        let mut cur = Cursor::new(head);
        // Walk the preamble. It ends where the fixed header begins; the loop
        // stops on the first thing that is not a well-formed VARIANT, which
        // for these streams is the header's own leading i32.
        let mut end = 0usize;
        while cur.remaining() > HEADER_BYTES {
            let at = cur.position();
            if cur.variant().is_err() {
                break;
            }
            end = cur.position();
            // A VARIANT that consumed nothing would spin forever.
            if end == at {
                break;
            }
        }
        if end + HEADER_BYTES > head.len() {
            return Err(Error::InvalidFormat(format!(
                "ZVI plane: preamble ran to {end} with no room for a {HEADER_BYTES}-byte header"
            )));
        }

        let i32_at = |o: usize| {
            let b = &head[end + o..end + o + 4];
            i32::from_le_bytes([b[0], b[1], b[2], b[3]])
        };
        // version, width, height, depth, bytes-per-pixel, format, valid-bits
        let width = i32_at(4);
        let height = i32_at(8);
        let depth = i32_at(12);
        let bpp = i32_at(16);
        let code = i32_at(20);

        if width <= 0 || height <= 0 || !(1..=8).contains(&bpp) {
            return Err(Error::InvalidFormat(format!(
                "ZVI plane header at {end} is implausible: {width}x{height}, {bpp} bytes/pixel"
            )));
        }
        // ZVI's own `depth` is the plane count *inside one stream*, and every
        // file in the corpus stores exactly one. A stream claiming more would
        // mean the pixels below are not the single plane we are about to
        // return, so it stops here rather than silently reading the first one.
        if depth != 1 {
            return Err(Error::UnsupportedFormat(format!(
                "ZVI plane stream holds {depth} sub-planes; only 1 is supported"
            )));
        }

        let data_offset = (end + HEADER_BYTES) as u64;
        let pixels = stream_size.checked_sub(data_offset).ok_or_else(|| {
            Error::InvalidFormat("ZVI plane: header extends past end of stream".into())
        })?;
        let expected = u128::from(width.unsigned_abs()) * u128::from(height.unsigned_abs()) * u128::from(bpp.unsigned_abs());
        if u128::from(pixels) != expected {
            return Err(Error::InvalidFormat(format!(
                "ZVI plane: {pixels} pixel bytes after the header but {width}x{height} at \
                 {bpp} bytes/pixel needs {expected}. The header was located at offset {end}; \
                 a mismatch here means the preamble was mis-parsed."
            )));
        }

        let format = PixelFormat::classify(code, bpp)?;
        if format.bytes_per_pixel() as i32 != bpp {
            return Err(Error::InvalidFormat(format!(
                "ZVI pixel format {code} implies {} bytes/pixel but the header says {bpp}",
                format.bytes_per_pixel()
            )));
        }
        Ok(PlaneHeader {
            width: width as u32,
            height: height as u32,
            format,
            data_offset,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a plane stream of `n` VT_I4 preamble entries, the 28-byte header,
    /// then `w*h*bpp` pixel bytes.
    fn stream(preamble: usize, w: i32, h: i32, depth: i32, bpp: i32, code: i32) -> Vec<u8> {
        let mut b = Vec::new();
        for i in 0..preamble {
            b.extend([0x03, 0x00]);
            b.extend((i as i32).to_le_bytes());
        }
        for v in [0x1000_2000i32, w, h, depth, bpp, code, 16] {
            b.extend(v.to_le_bytes());
        }
        b.resize(b.len() + (w * h * bpp) as usize, 0);
        b
    }

    #[test]
    fn parses_a_gray16_plane() {
        let b = stream(3, 8, 4, 1, 2, 4);
        let h = PlaneHeader::parse(&b, b.len() as u64).unwrap();
        assert_eq!((h.width, h.height), (8, 4));
        assert_eq!(h.format, PixelFormat::Gray16);
        assert_eq!(h.format.sample_type(), SampleType::U16);
        assert_eq!(h.row_bytes(), 16);
        // 3 preamble entries of 6 bytes + 28 header bytes.
        assert_eq!(h.data_offset, 3 * 6 + 28);
    }

    /// The preamble is variable-length, so the header offset must follow it
    /// rather than being a constant.
    #[test]
    fn header_offset_follows_the_preamble_length() {
        for n in [0, 1, 7, 40] {
            let b = stream(n, 6, 5, 1, 2, 4);
            let h = PlaneHeader::parse(&b, b.len() as u64).unwrap();
            assert_eq!(h.data_offset, (n * 6 + 28) as u64);
        }
    }

    /// The size identity is the proof the header was found.
    ///
    /// Break it and the parse must refuse rather than return plausible-looking
    /// geometry.
    #[test]
    fn size_identity_must_hold() {
        let mut b = stream(3, 8, 4, 1, 2, 4);
        b.truncate(b.len() - 2);
        let n = b.len() as u64;
        assert!(matches!(PlaneHeader::parse(&b, n), Err(Error::InvalidFormat(_))));
    }

    /// The header may state any size, and one of more bytes than a count
    /// holds is an error rather than a size that the count wraps to.
    #[test]
    fn a_size_past_any_count_is_an_error() {
        // 2^30 by 2^31 - 1 pixels of 8 bytes are 2^64 - 2^33 bytes, and twice
        // the width is past what 64 bits hold.
        for (w, h) in [(1 << 30, i32::MAX), (i32::MAX, i32::MAX)] {
            let mut b = stream(0, 0, 0, 1, 8, 4);
            b[4..8].copy_from_slice(&w.to_le_bytes());
            b[8..12].copy_from_slice(&h.to_le_bytes());
            for size in [28, 28 + (w as u64).wrapping_mul(h as u64).wrapping_mul(8) % 4096] {
                assert!(matches!(PlaneHeader::parse(&b, size), Err(Error::InvalidFormat(_))), "{w} x {h}");
            }
        }
    }

    /// A row past 4 GiB of a plane is where its pixels are, whatever a
    /// `usize` counts.
    #[test]
    fn a_row_past_four_gib_is_found() {
        let h = PlaneHeader { width: 70_000, height: 70_000, format: PixelFormat::Gray16, data_offset: 296 };
        assert_eq!(h.offset_of(0, 3), 296 + 6);
        assert_eq!(h.offset_of(40_000, 5), 296 + 40_000 * 140_000 + 10);
    }

    #[test]
    fn unsupported_pixel_format_names_the_code() {
        let b = stream(2, 4, 4, 1, 3, 1);
        let err = PlaneHeader::parse(&b, b.len() as u64).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("format 1"), "{msg}");
        assert!(matches!(err, Error::UnsupportedFormat(_)));
    }

    #[test]
    fn multi_subplane_streams_are_refused() {
        let b = stream(2, 4, 4, 3, 2, 4);
        // depth=3 means w*h*bpp*3 bytes would be needed; the size identity
        // catches it first, which is the stronger check. Give it the right
        // length so the depth guard is what fires.
        let mut b2 = b.clone();
        b2.resize(b2.len() + (4 * 4 * 2 * 2), 0);
        let n = b2.len() as u64;
        let err = PlaneHeader::parse(&b2, n).unwrap_err();
        assert!(err.to_string().contains("sub-planes"), "{err}");
    }

    #[test]
    fn implausible_geometry_is_rejected() {
        let b = stream(2, 0, 4, 1, 2, 4);
        assert!(PlaneHeader::parse(&b, b.len() as u64).is_err());
    }
}
