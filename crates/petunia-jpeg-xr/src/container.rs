// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The Annex A tag-based file format, covering `FILE_HEADER()`,
//! `IMAGE_FILE_DIRECTORY()` and the `IFD_ENTRY()` fields that locate the
//! codestream.
//!
//! The layout is TIFF-shaped (a 2-byte endianness mark, a magic, a first-IFD
//! offset, then a count-prefixed run of 12-byte entries) but it is a distinct
//! format with its own `0x01BC` magic and its own tag numbering, so this
//! parser is self-contained rather than layered on `petunia-tiff`.
//!
//! What the decoder needs from here is `IMAGE_OFFSET` and
//! `IMAGE_BYTE_COUNT`, which delimit the embedded codestream. The remaining
//! tags are surfaced for cross-checking against the codestream's own header.

use crate::error::{DecodeError, Result};

/// `FIXED_FILE_HEADER_0XBC_BYTE` (A.5.3) paired with the `II` mark.
const MAGIC: u16 = 0x01BC;

// A.7.2 FIELD_TAG values used by this decoder.
const TAG_PIXEL_FORMAT: u16 = 0xBC01;
const TAG_SPATIAL_XFRM_PRIMARY: u16 = 0xBC02;
const TAG_IMAGE_TYPE: u16 = 0xBC04;
const TAG_IMAGE_WIDTH: u16 = 0xBC80;
const TAG_IMAGE_HEIGHT: u16 = 0xBC81;
const TAG_IMAGE_OFFSET: u16 = 0xBCC0;
const TAG_IMAGE_BYTE_COUNT: u16 = 0xBCC1;
const TAG_ALPHA_OFFSET: u16 = 0xBCC2;
const TAG_ALPHA_BYTE_COUNT: u16 = 0xBCC3;

/// One parsed IFD, restricted to the fields this decoder consumes.
#[derive(Debug, Clone, Default)]
pub struct FileDirectory {
    /// 16-byte `PIXEL_FORMAT` GUID (A.7.18), when present.
    ///
    /// It names the memory layout a decoder hands its caller, `24bppBGR` or
    /// `24bppRGB` say, and does not change which decoded component is red. The
    /// reference decoder returns the same samples for one image stored under
    /// either, so this decoder reads it but never reorders by it.
    pub pixel_format: Option<[u8; 16]>,
    /// The container-level orientation request, `SPATIAL_XFRM_PRIMARY` in
    /// A.7.19, using the same enumeration as `SPATIAL_XFRM_SUBORDINATE` in
    /// Table 21.
    pub spatial_xfrm: Option<u32>,
    pub image_type: Option<u32>,
    pub image_width: Option<u32>,
    pub image_height: Option<u32>,
    /// Byte range of the primary codestream within the file.
    pub image_offset: u32,
    pub image_byte_count: u32,
    /// Byte range of a separately-stored alpha codestream, when present.
    pub alpha_offset: Option<u32>,
    pub alpha_byte_count: Option<u32>,
}

/// True when `data` opens with the Annex A file header rather than a bare
/// codestream.
///
/// Callers use this to decide whether to strip a container.
pub fn is_container(data: &[u8]) -> bool {
    data.len() >= 4
        && (data[0], data[1]) == (b'I', b'I')
        && u16::from_le_bytes([data[2], data[3]]) == MAGIC
}

fn u16_at(d: &[u8], off: usize, at: &'static str) -> Result<u16> {
    d.get(off..off.saturating_add(2))
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .ok_or(DecodeError::Truncated { at, pos: off })
}

fn u32_at(d: &[u8], off: usize, at: &'static str) -> Result<u32> {
    d.get(off..off.saturating_add(4))
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .ok_or(DecodeError::Truncated { at, pos: off })
}

/// Size in bytes of one element of the given `ELEMENT_TYPE` (A.7.3).
///
/// The enumeration follows TIFF 6.0; unknown types yield `None` so the entry
/// can be skipped rather than aborting the parse.
fn element_size(element_type: u16) -> Option<usize> {
    Some(match element_type {
        1 | 2 | 6 | 7 => 1, // BYTE, UTF8, SBYTE, UNDEFINED
        3 | 8 => 2,         // USHORT, SSHORT
        4 | 9 | 11 => 4,    // ULONG, SLONG, FLOAT
        5 | 10 | 12 => 8,   // URATIONAL, SRATIONAL, DOUBLE
        _ => return None,
    })
}

/// Parse the file header and first IFD.
///
/// Only the little-endian (`II`) byte order is defined by Annex A, so a
/// big-endian mark is rejected rather than byte-swapped.
pub fn parse(data: &[u8]) -> Result<FileDirectory> {
    if data.len() < 8 {
        return Err(DecodeError::Truncated {
            at: "FILE_HEADER",
            pos: 0,
        });
    }
    if (data[0], data[1]) != (b'I', b'I') {
        return Err(DecodeError::Unsupported(format!(
            "file header byte order {:?} (only little-endian `II` is defined)",
            &data[0..2]
        )));
    }
    let magic = u16_at(data, 2, "FIXED_FILE_HEADER_0XBC_BYTE")?;
    if magic != MAGIC {
        return Err(DecodeError::BadValue {
            element: "FIXED_FILE_HEADER_0XBC_BYTE",
            expected: MAGIC as u64,
            got: magic as u64,
        });
    }

    let ifd_off = u32_at(data, 4, "FIRST_IFD_OFFSET")? as usize;
    let num_entries = u16_at(data, ifd_off, "NUM_ENTRIES")? as usize;

    let mut out = FileDirectory::default();
    let mut seen_offset = false;
    let mut seen_count = false;

    for i in 0..num_entries {
        let e = ifd_off.saturating_add(2 + i * 12);
        let tag = u16_at(data, e, "FIELD_TAG")?;
        let element_type = u16_at(data, e + 2, "ELEMENT_TYPE")?;
        let num_elements = u32_at(data, e + 4, "NUM_ELEMENTS")? as usize;

        let Some(esize) = element_size(element_type) else {
            continue;
        };
        let total = esize.saturating_mul(num_elements);

        // A.7.5: values of four bytes or fewer sit in the field itself;
        // anything larger is addressed by an offset stored there.
        let payload_at = if total <= 4 {
            e + 8
        } else {
            u32_at(data, e + 8, "VALUES_OR_OFFSET")? as usize
        };
        let payload = data
            .get(payload_at..payload_at.saturating_add(total))
            .ok_or(DecodeError::Truncated {
                at: "IFD_ENTRY value",
                pos: payload_at,
            })?;

        // Scalar tags below are all ULONG; read them width-agnostically so a
        // USHORT-encoded variant still parses.
        let scalar = || -> Option<u32> {
            match payload.len() {
                1 => Some(payload[0] as u32),
                2 => Some(u16::from_le_bytes([payload[0], payload[1]]) as u32),
                4 => Some(u32::from_le_bytes([
                    payload[0], payload[1], payload[2], payload[3],
                ])),
                _ => None,
            }
        };

        match tag {
            TAG_PIXEL_FORMAT if payload.len() == 16 => {
                let mut guid = [0u8; 16];
                guid.copy_from_slice(payload);
                out.pixel_format = Some(guid);
            }
            TAG_SPATIAL_XFRM_PRIMARY => out.spatial_xfrm = scalar(),
            TAG_IMAGE_TYPE => out.image_type = scalar(),
            TAG_IMAGE_WIDTH => out.image_width = scalar(),
            TAG_IMAGE_HEIGHT => out.image_height = scalar(),
            TAG_IMAGE_OFFSET => {
                if let Some(v) = scalar() {
                    out.image_offset = v;
                    seen_offset = true;
                }
            }
            TAG_IMAGE_BYTE_COUNT => {
                if let Some(v) = scalar() {
                    out.image_byte_count = v;
                    seen_count = true;
                }
            }
            TAG_ALPHA_OFFSET => out.alpha_offset = scalar(),
            TAG_ALPHA_BYTE_COUNT => out.alpha_byte_count = scalar(),
            _ => {}
        }
    }

    if !seen_offset || !seen_count {
        return Err(DecodeError::OutOfRange(
            "IFD lacks IMAGE_OFFSET / IMAGE_BYTE_COUNT".into(),
        ));
    }
    Ok(out)
}

/// Byte range of the primary codestream, validated against the buffer.
///
/// Two allowances are made, and the T.834 conformance suite exercises both.
///
/// * `IMAGE_BYTE_COUNT` equal to 0 means the codestream runs to the end of
///   the file (A.7.28), not that it is empty.
/// * A declared count that overruns the buffer is clamped rather than
///   rejected. The codestream ends on a byte boundary with alignment padding,
///   so a slightly over-long count addresses bytes the decoder never reads.
///   Missing data still surfaces as a truncation error from whichever syntax
///   structure runs off the end.
pub fn codestream<'a>(data: &'a [u8], ifd: &FileDirectory) -> Result<&'a [u8]> {
    let start = ifd.image_offset as usize;
    if start > data.len() {
        return Err(DecodeError::Truncated {
            at: "coded image data",
            pos: start,
        });
    }
    let end = if ifd.image_byte_count == 0 {
        data.len()
    } else {
        start.saturating_add(ifd.image_byte_count as usize).min(data.len())
    };
    data.get(start..end).ok_or(DecodeError::Truncated {
        at: "coded image data",
        pos: start,
    })
}

/// The separately-stored alpha codestream (A.7.30, A.7.31), when present.
///
/// This is a *complete, independent* JPEG XR codestream holding a one-component
/// image the same size as the primary, not a plane inside it. (The other way to
/// carry alpha is `ALPHACHANNEL_FLAG`, an extra image plane within the primary
/// codestream; the two are distinct and a file uses one or the other.)
pub fn alpha_codestream<'a>(data: &'a [u8], ifd: &FileDirectory) -> Result<Option<&'a [u8]>> {
    let (Some(offset), Some(count)) = (ifd.alpha_offset, ifd.alpha_byte_count) else {
        return Ok(None);
    };
    let start = offset as usize;
    let end = if count == 0 {
        data.len()
    } else {
        start.saturating_add(count as usize).min(data.len())
    };
    data.get(start..end)
        .map(Some)
        .ok_or(DecodeError::Truncated {
            at: "coded alpha data",
            pos: start,
        })
}
