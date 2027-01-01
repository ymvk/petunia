// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Frame and skippable-frame headers (RFC 8878 sections 3.1.1.1 and 3.1.2).

use crate::Error;

/// The zstd frame magic, little-endian.
pub(crate) const MAGIC: u32 = 0xFD2F_B528;

/// Skippable frames use any magic from `0x184D2A50` to `0x184D2A5F`.
const SKIPPABLE: u32 = 0x184D_2A50;

/// The largest block, decompressed or compressed, any frame may hold.
pub(crate) const MAX_BLOCK: usize = 128 * 1024;

/// A parsed zstd frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct FrameHeader {
    /// `Frame_Content_Size`, when the header declares it.
    pub content_size: Option<u64>,
    /// The window the frame needs, being the content size for a
    /// single-segment frame.
    pub window_size: u64,
    /// Whether the frame must be regenerated in one contiguous segment.
    pub single_segment: bool,
    /// Whether a 32-bit content checksum follows the last block.
    pub has_checksum: bool,
    /// A non-zero `Dictionary_ID`.
    pub dictionary_id: Option<u32>,
    /// Header bytes, magic number included.
    pub len: usize,
}

impl FrameHeader {
    /// `min(window size, 128 KiB)`, the most any block of the frame holds.
    pub(crate) fn block_max(&self) -> usize {
        self.window_size.min(MAX_BLOCK as u64) as usize
    }
}

/// What starts an input, being a zstd frame or a skippable frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Header {
    /// A zstd frame.
    Frame(FrameHeader),
    /// A skippable frame of `len` bytes, its 8-byte header included.
    Skippable {
        /// The whole frame's length.
        len: u64,
    },
}

/// Parse the frame header at the start of `input`.
///
/// # Errors
///
/// [`Error::Truncated`] when the input ends inside the header,
/// [`Error::BadMagic`] for an unknown magic number and [`Error::Corrupt`] when
/// the reserved descriptor bit is set.
pub fn header(input: &[u8]) -> Result<Header, Error> {
    let magic = le32(input, 0).ok_or(Error::Truncated("frame magic"))?;
    if magic & 0xFFFF_FFF0 == SKIPPABLE {
        let size = le32(input, 4).ok_or(Error::Truncated("skippable frame header"))?;
        return Ok(Header::Skippable { len: 8 + u64::from(size) });
    }
    if magic != MAGIC {
        return Err(Error::BadMagic(magic));
    }
    let &descriptor = input.get(4).ok_or(Error::Truncated("frame header"))?;
    if descriptor & 0x08 != 0 {
        return Err(Error::Corrupt("reserved frame header bit set"));
    }
    let single_segment = descriptor & 0x20 != 0;
    let has_checksum = descriptor & 0x04 != 0;
    let mut pos = 5;
    let mut window_size = 0;
    if !single_segment {
        let &wd = input.get(pos).ok_or(Error::Truncated("frame header"))?;
        pos += 1;
        let base = 1u64 << (10 + (wd >> 3));
        window_size = base + (base >> 3) * u64::from(wd & 7);
    }
    let did_len = [0, 1, 2, 4][usize::from(descriptor & 3)];
    let did = le_n(input, pos, did_len).ok_or(Error::Truncated("frame header"))?;
    pos += did_len;
    let fcs_len = match descriptor >> 6 {
        0 if single_segment => 1,
        0 => 0,
        1 => 2,
        2 => 4,
        _ => 8,
    };
    let mut content_size = None;
    if fcs_len > 0 {
        let v = le_n(input, pos, fcs_len).ok_or(Error::Truncated("frame header"))?;
        content_size = Some(if fcs_len == 2 { v + 256 } else { v });
    }
    pos += fcs_len;
    if single_segment {
        window_size = content_size.unwrap_or(0);
    }
    Ok(Header::Frame(FrameHeader {
        content_size,
        window_size,
        single_segment,
        has_checksum,
        // Identifier 0 names no particular dictionary.
        dictionary_id: (did != 0).then_some(did as u32),
        len: pos,
    }))
}

fn le32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

/// The `n`-byte little-endian value at `at`, `n` at most 8.
fn le_n(b: &[u8], at: usize, n: usize) -> Option<u64> {
    let bytes = b.get(at..at + n)?;
    Some(bytes.iter().rev().fold(0u64, |v, &x| (v << 8) | u64::from(x)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_every_content_size_width() {
        // Single segment, 1-byte size.
        let h = header(&[0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x07]).unwrap();
        let Header::Frame(f) = h else { panic!() };
        assert_eq!((f.content_size, f.window_size, f.len), (Some(7), 7, 6));
        // 2-byte size carries the 256 offset; window descriptor 0 is 1 KiB.
        let h = header(&[0x28, 0xB5, 0x2F, 0xFD, 0x40, 0x00, 0x01, 0x00]).unwrap();
        let Header::Frame(f) = h else { panic!() };
        assert_eq!((f.content_size, f.window_size, f.len), (Some(257), 1024, 8));
        // Mantissa adds eighths of the base.
        let h = header(&[0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x13]).unwrap();
        let Header::Frame(f) = h else { panic!() };
        assert_eq!(f.window_size, 4096 + 3 * 512);
        assert_eq!(f.content_size, None);
    }

    #[test]
    fn skippable_and_errors() {
        assert_eq!(header(&[0x5A, 0x2A, 0x4D, 0x18, 3, 0, 0, 0]).unwrap(), Header::Skippable { len: 11 });
        assert_eq!(header(&[1, 2, 3, 4]), Err(Error::BadMagic(0x0403_0201)));
        assert!(matches!(header(&[0x28, 0xB5, 0x2F, 0xFD, 0x08]), Err(Error::Corrupt(_))));
        assert!(matches!(header(&[0x28, 0xB5]), Err(Error::Truncated(_))));
        // Dictionary flag 1 with identifier 9.
        let Header::Frame(f) = header(&[0x28, 0xB5, 0x2F, 0xFD, 0x21, 9, 5]).unwrap() else { panic!() };
        assert_eq!(f.dictionary_id, Some(9));
    }
}
