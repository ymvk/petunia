// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! JP2 box parser (ISO/IEC 15444-1 Annex I).
//!
//! A JP2 file is a boxed container whose payload is a raw codestream
//! inside a `jp2c` box. This parser reads the boxes carrying metadata the
//! decoder must respect (`jp2h` > `ihdr` and `colr`) and locates the
//! codestream payload. Every other box is walked over by length.

use crate::error::{DecodeError, Result};

/// JP2 "box type", the four-character tag marking each box.
pub type BoxType = [u8; 4];

pub const SIGNATURE: BoxType = *b"jP  ";
pub const FTYP: BoxType = *b"ftyp";
pub const JP2H: BoxType = *b"jp2h";
pub const IHDR: BoxType = *b"ihdr";
pub const COLR: BoxType = *b"colr";
pub const CDEF: BoxType = *b"cdef";
pub const JP2C: BoxType = *b"jp2c";

/// One parsed JP2 box.
#[derive(Debug, Clone)]
pub struct Box_ {
    pub ty: BoxType,
    /// Byte offset of the box *payload* (not including the box
    /// header) within the original byte slice.
    pub payload_offset: usize,
    /// Payload length in bytes.
    ///
    /// Zero for the "box extends to EOF" sentinel handled internally.
    pub payload_len: usize,
}

/// Container-detection result.
#[derive(Debug, Clone)]
pub enum ContainerKind {
    /// Bare codestream, with magic bytes `FF 4F FF 51 ...` at the start.
    RawCodestream,
    /// JP2 boxed container, which starts with a signature box.
    Jp2,
}

/// Sniff whether `bytes` is a raw codestream or a JP2 container.
pub fn sniff(bytes: &[u8]) -> Result<ContainerKind> {
    if bytes.len() >= 4 && bytes[0] == 0xFF && bytes[1] == 0x4F {
        return Ok(ContainerKind::RawCodestream);
    }
    if bytes.len() >= 12 && bytes[4..8] == SIGNATURE {
        return Ok(ContainerKind::Jp2);
    }
    Err(DecodeError::BadMarker {
        expected: "SOC (FF4F) or JP2 signature box",
        got: if bytes.len() >= 2 {
            u16::from_be_bytes([bytes[0], bytes[1]])
        } else {
            0
        },
        pos: 0,
    })
}

/// Walk a JP2 container and return every box, in order.
///
/// The codestream itself lives inside the `jp2c` box, so a caller filters for
/// it and hands the payload bytes to `codestream::parse_main_header`.
pub fn iter_boxes(bytes: &[u8]) -> Result<Vec<Box_>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= bytes.len() {
        let lbox = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap());
        let tbox: BoxType = bytes[pos + 4..pos + 8].try_into().unwrap();
        let (header_len, payload_len) = match lbox {
            0 => {
                // Box extends to end of file.
                (8usize, bytes.len() - pos - 8)
            }
            1 => {
                // Extended length - 64-bit XLBox follows.
                if pos + 16 > bytes.len() {
                    return Err(DecodeError::Truncated {
                        at: "jp2 XLBox",
                        pos,
                    });
                }
                let xlbox = u64::from_be_bytes(bytes[pos + 8..pos + 16].try_into().unwrap());
                if xlbox < 16 {
                    return Err(DecodeError::OutOfRange(format!(
                        "XLBox length {xlbox} < 16"
                    )));
                }
                let total = usize::try_from(xlbox)
                    .map_err(|_| DecodeError::OutOfRange(format!("XLBox length {xlbox} exceeds this platform's memory")))?;
                (16usize, total - 16)
            }
            n if (n as usize) < 8 => {
                return Err(DecodeError::OutOfRange(format!(
                    "LBox {n} < 8 at pos {pos}"
                )));
            }
            n => {
                let total = n as usize;
                (8usize, total - 8)
            }
        };
        let payload_offset = pos + header_len;
        if payload_offset.checked_add(payload_len).is_none_or(|end| end > bytes.len()) {
            return Err(DecodeError::Truncated { at: "jp2 box body", pos });
        }
        out.push(Box_ {
            ty: tbox,
            payload_offset,
            payload_len,
        });
        pos = payload_offset + payload_len;
    }
    if pos != bytes.len() {
        // Trailing slack - some writers pad. Tolerated.
    }
    Ok(out)
}

/// Find and return the byte range of the codestream payload inside
/// a JP2 container.
pub fn find_codestream(bytes: &[u8]) -> Result<&[u8]> {
    let boxes = iter_boxes(bytes)?;
    for b in &boxes {
        if b.ty == JP2C {
            return Ok(&bytes[b.payload_offset..b.payload_offset + b.payload_len]);
        }
    }
    Err(DecodeError::OutOfRange(
        "no jp2c (codestream) box found".into(),
    ))
}

/// JP2 channel->color-slot association from the optional `cdef` box (Annex
/// I.5.3.6).
///
/// Defines which codestream component corresponds to which output channel (R /
/// G / B / opacity). Absent when the file uses the natural (default) ordering.
#[derive(Debug, Clone)]
pub struct ChannelDef {
    /// (Cn, Typ, Asoc) tuples in the order they appeared in `cdef`.
    ///
    /// Cn is the codestream component index; Typ is 0 (color), 1 (opacity), 2
    /// (premul opacity), or 0xFFFF (unused); Asoc is the color-slot association
    /// - 1 = R, 2 = G, 3 = B for sRGB.
    pub entries: Vec<(u16, u16, u16)>,
}

impl ChannelDef {
    /// For a 3-component sRGB image, return `[R_src, G_src, B_src]`, which is
    /// the codestream-component index feeding each of the three output
    /// channels, in R, G, B order.
    ///
    /// Returns `None` if the channel definition doesn't describe exactly one
    /// colour-typed entry per sRGB slot.
    pub fn srgb_permutation(&self) -> Option<[usize; 3]> {
        let mut r: Option<usize> = None;
        let mut g: Option<usize> = None;
        let mut b: Option<usize> = None;
        for &(cn, typ, asoc) in &self.entries {
            if typ != 0 {
                continue;
            }
            match asoc {
                1 => r = Some(cn as usize),
                2 => g = Some(cn as usize),
                3 => b = Some(cn as usize),
                _ => {}
            }
        }
        Some([r?, g?, b?])
    }
}

/// Scan `bytes` (a JP2 container) for the optional `cdef` box, normally nested
/// inside `jp2h`.
///
/// Returns `None` when the file has no `cdef`, which a caller reads as the
/// identity mapping.
pub fn find_channel_def(bytes: &[u8]) -> Result<Option<ChannelDef>> {
    let boxes = iter_boxes(bytes)?;
    // `cdef` lives inside `jp2h`, which is itself one of the top-level
    // boxes. Walk jp2h's payload as a second-level box list and look
    // for the cdef tag.
    for b in &boxes {
        if b.ty != JP2H {
            continue;
        }
        let inner = &bytes[b.payload_offset..b.payload_offset + b.payload_len];
        let sub_boxes = iter_boxes(inner)?;
        for sb in &sub_boxes {
            if sb.ty != CDEF {
                continue;
            }
            let payload = &inner[sb.payload_offset..sb.payload_offset + sb.payload_len];
            if payload.len() < 2 {
                continue;
            }
            let n = u16::from_be_bytes([payload[0], payload[1]]) as usize;
            let mut entries = Vec::with_capacity(n);
            let mut off = 2usize;
            for _ in 0..n {
                if off + 6 > payload.len() {
                    break;
                }
                let cn = u16::from_be_bytes([payload[off], payload[off + 1]]);
                let typ = u16::from_be_bytes([payload[off + 2], payload[off + 3]]);
                let asoc = u16::from_be_bytes([payload[off + 4], payload[off + 5]]);
                entries.push((cn, typ, asoc));
                off += 6;
            }
            return Ok(Some(ChannelDef { entries }));
        }
    }
    Ok(None)
}
