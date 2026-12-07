// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! JPEG 2000 marker codes (Annex A of ISO/IEC 15444-1).
//!
//! Only the markers this decoder handles at parse time are named.
//! Unknown markers are walked over by their length field (if any)
//! in `codestream::parse_main_header` / `parse_tile_part`.

pub const SOC: u16 = 0xFF4F; // Start of codestream
pub const SOT: u16 = 0xFF90; // Start of tile-part
pub const SOD: u16 = 0xFF93; // Start of data (end of tile-part header)
pub const EOC: u16 = 0xFFD9; // End of codestream

pub const SIZ: u16 = 0xFF51; // Image and tile sizes
pub const CAP: u16 = 0xFF50; // Extended capabilities (e.g. Part 15 / HTJ2K)
pub const COD: u16 = 0xFF52; // Coding style default
pub const COC: u16 = 0xFF53; // Coding style component
pub const RGN: u16 = 0xFF5E; // Region of interest
pub const QCD: u16 = 0xFF5C; // Quantization default
pub const QCC: u16 = 0xFF5D; // Quantization component
pub const POC: u16 = 0xFF5F; // Progression order change
pub const TLM: u16 = 0xFF55; // Tile-part lengths
pub const PLM: u16 = 0xFF57; // Packet length, main header
pub const PLT: u16 = 0xFF58; // Packet length, tile-part header
pub const PPM: u16 = 0xFF60; // Packed packet headers, main
pub const PPT: u16 = 0xFF61; // Packed packet headers, tile-part
pub const SOP: u16 = 0xFF91; // Start of packet
pub const EPH: u16 = 0xFF92; // End of packet header
pub const CRG: u16 = 0xFF63; // Component registration
pub const COM: u16 = 0xFF64; // Comment

/// Classify a marker as "has a length-prefixed segment body".
///
/// Everything listed here is followed by a `u16` big-endian length field
/// (including the 2 length bytes themselves); the non-delimited markers (SOC,
/// SOD, EOC, SOP, EPH, RSTm) have no body to skip.
pub fn is_segment_marker(m: u16) -> bool {
    matches!(
        m,
        SIZ | COD | COC | RGN | QCD | QCC | POC | TLM | PLM | PLT | PPM | PPT | CRG | COM | SOT
    )
}
