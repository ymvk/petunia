// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Tile-part walker (Annex A.4).
//!
//! Once the main header is parsed, the codestream is a sequence of
//! tile-parts. Each tile-part begins with a `SOT` marker, carries
//! optional tile-part-scoped segments (COD, COC, QCD, QCC, POC, PLT,
//! PPT, COM), ends its header with `SOD`, and then serves a block
//! of packet bodies until the next `SOT` or the terminating `EOC`.
//!
//! This module produces a `Vec<TilePart>` listing each tile-part's
//! tile index, tile-part index, total tile-part count (if known),
//! and a byte range into the codestream holding the packet bodies.
//! No entropy decoding happens here.

use crate::codestream::CodestreamHeader;
use crate::error::{DecodeError, Result};
use crate::markers;

/// One tile-part in the codestream.
#[derive(Debug, Clone)]
pub struct TilePart {
    /// `Isot`, the 0-based tile index.
    pub tile_index: u16,
    /// `TPsot`, the tile-part index for this tile.
    pub tile_part_index: u8,
    /// `TNsot`, the total tile-parts for this tile (0 means unknown).
    pub tile_parts_total: u8,
    /// `Psot`, the tile-part length in bytes, including SOT marker and length
    /// field.
    ///
    /// May be zero for the last tile-part of the last tile (spec-legal sentinel
    /// meaning "until end of codestream").
    pub psot: u32,
    /// Byte offset of the SOT marker within the codestream.
    pub sot_offset: usize,
    /// Byte offset of the first packet body byte (just past SOD).
    pub body_offset: usize,
    /// Byte offset one past the last packet body byte.
    pub body_end: usize,
}

/// Walk every tile-part in the codestream, starting immediately after the main
/// header.
///
/// Handles the `Psot = 0` sentinel by scanning for the next marker.
pub fn walk_tile_parts(
    codestream: &[u8],
    header: &CodestreamHeader,
) -> Result<Vec<TilePart>> {
    let mut out = Vec::new();
    let mut cursor = header.after_main_header;
    while cursor + 2 <= codestream.len() {
        let marker = u16::from_be_bytes([codestream[cursor], codestream[cursor + 1]]);
        if marker == markers::EOC {
            break;
        }
        if marker != markers::SOT {
            return Err(DecodeError::BadMarker {
                expected: "SOT or EOC",
                got: marker,
                pos: cursor,
            });
        }
        let sot_off = cursor;
        // SOT segment: Lsot (2), Isot (2), Psot (4), TPsot (1), TNsot (1).
        if sot_off + 12 > codestream.len() {
            return Err(DecodeError::Truncated {
                at: "SOT segment",
                pos: sot_off,
            });
        }
        let lsot =
            u16::from_be_bytes([codestream[sot_off + 2], codestream[sot_off + 3]]) as usize;
        if lsot != 10 {
            return Err(DecodeError::OutOfRange(format!(
                "SOT length must be 10, got {lsot}"
            )));
        }
        let isot =
            u16::from_be_bytes([codestream[sot_off + 4], codestream[sot_off + 5]]);
        let psot = u32::from_be_bytes([
            codestream[sot_off + 6],
            codestream[sot_off + 7],
            codestream[sot_off + 8],
            codestream[sot_off + 9],
        ]);
        let tpsot = codestream[sot_off + 10];
        let tnsot = codestream[sot_off + 11];

        // Advance past the SOT segment itself; remaining tile-part
        // header segments are length-prefixed as usual.
        let mut hdr_cur = sot_off + 2 + lsot;
        let sod_off = loop {
            if hdr_cur + 2 > codestream.len() {
                return Err(DecodeError::Truncated {
                    at: "tile-part header",
                    pos: hdr_cur,
                });
            }
            let m = u16::from_be_bytes([codestream[hdr_cur], codestream[hdr_cur + 1]]);
            if m == markers::SOD {
                break hdr_cur + 2;
            }
            if !markers::is_segment_marker(m) {
                return Err(DecodeError::BadMarker {
                    expected: "segment or SOD",
                    got: m,
                    pos: hdr_cur,
                });
            }
            if hdr_cur + 4 > codestream.len() {
                return Err(DecodeError::Truncated {
                    at: "tile-part header segment",
                    pos: hdr_cur,
                });
            }
            let seg_len = u16::from_be_bytes([
                codestream[hdr_cur + 2],
                codestream[hdr_cur + 3],
            ]) as usize;
            hdr_cur = hdr_cur + 2 + seg_len;
        };

        let body_end = if psot == 0 {
            // Sentinel - last tile-part, body runs to EOC or end.
            let mut end = sod_off;
            while end + 2 <= codestream.len() {
                let m = u16::from_be_bytes([codestream[end], codestream[end + 1]]);
                if m == markers::EOC || m == markers::SOT {
                    break;
                }
                end += 1;
            }
            end
        } else {
            sot_off.saturating_add(psot as usize)
        };
        // Psot is the file's own word for where the tile-part ends. One that
        // ends before its data starts, or past the codestream (a file cut
        // short), has no body to hand on.
        if body_end < sod_off || body_end > codestream.len() {
            return Err(DecodeError::Truncated {
                at: "tile-part body",
                pos: sod_off,
            });
        }
        out.push(TilePart {
            tile_index: isot,
            tile_part_index: tpsot,
            tile_parts_total: tnsot,
            psot,
            sot_offset: sot_off,
            body_offset: sod_off,
            body_end,
        });
        cursor = body_end;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codestream::parse_main_header;

    fn synth_minimal_codestream() -> Vec<u8> {
        // SOC + SIZ (1 component, 16x16 image, 16x16 tile) + SOT + SOD + 0 bytes body + EOC.
        let mut v = Vec::new();
        // SOC
        v.extend_from_slice(&[0xFF, 0x4F]);
        // SIZ marker
        v.extend_from_slice(&[0xFF, 0x51]);
        // Lsiz = 41 (38 + 3 * 1 component entries is 41 - 2 = 39 wait;
        // SIZ fixed part: Lsiz(2) Rsiz(2) Xsiz(4) Ysiz(4) XOsiz(4) YOsiz(4)
        // XTsiz(4) YTsiz(4) XTOsiz(4) YTOsiz(4) Csiz(2) + Csiz * 3
        // = 2 + 2 + 4*8 + 2 + 3 = 41 bytes for 1 component.
        v.extend_from_slice(&41u16.to_be_bytes()); // Lsiz
        v.extend_from_slice(&0u16.to_be_bytes()); // Rsiz
        v.extend_from_slice(&16u32.to_be_bytes()); // Xsiz
        v.extend_from_slice(&16u32.to_be_bytes()); // Ysiz
        v.extend_from_slice(&0u32.to_be_bytes()); // XOsiz
        v.extend_from_slice(&0u32.to_be_bytes()); // YOsiz
        v.extend_from_slice(&16u32.to_be_bytes()); // XTsiz
        v.extend_from_slice(&16u32.to_be_bytes()); // YTsiz
        v.extend_from_slice(&0u32.to_be_bytes()); // XTOsiz
        v.extend_from_slice(&0u32.to_be_bytes()); // YTOsiz
        v.extend_from_slice(&1u16.to_be_bytes()); // Csiz
        v.push(7); // Ssiz: 8-bit unsigned.
        v.push(1); // XRsiz
        v.push(1); // YRsiz
        // SOT
        v.extend_from_slice(&[0xFF, 0x90]);
        v.extend_from_slice(&10u16.to_be_bytes()); // Lsot
        v.extend_from_slice(&0u16.to_be_bytes()); // Isot
        v.extend_from_slice(&0u32.to_be_bytes()); // Psot = 0 sentinel
        v.push(0); // TPsot
        v.push(1); // TNsot
        // SOD
        v.extend_from_slice(&[0xFF, 0x93]);
        // EOC
        v.extend_from_slice(&[0xFF, 0xD9]);
        v
    }

    #[test]
    fn walk_finds_single_tile_part() {
        let bytes = synth_minimal_codestream();
        let header = parse_main_header(&bytes).unwrap();
        let parts = walk_tile_parts(&bytes, &header).unwrap();
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].tile_index, 0);
        assert_eq!(parts[0].tile_part_index, 0);
        assert_eq!(parts[0].tile_parts_total, 1);
        assert_eq!(parts[0].psot, 0);
        assert!(parts[0].body_offset <= parts[0].body_end);
    }
}
