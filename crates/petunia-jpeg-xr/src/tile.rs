// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Tile-layer codestream parsing per 8.7, covering the frequency-mode band
//! packets `TILE_DC()`, `TILE_LOWPASS()`, `TILE_HIGHPASS()` and
//! `TILE_FLEXBITS()`, their headers (8.7.4, 8.7.6, 8.7.8), and
//! `DECODE_QP_INDEX()` (8.7.10.10).
//!
//! Only frequency mode is implemented, because every CZI codestream measured
//! so far sets `FREQUENCY_MODE_CODESTREAM_FLAG`, so `TILE_SPATIAL()` waits for
//! a fixture that needs it.

x86_v3_items! {
use crate::bits::BitReader;
use crate::error::{DecodeError, Result};
use crate::header::{BandsPresent, CodedImage, QpSet};

/// `TILE_STARTCODE` (8.7.10.1).
const TILE_STARTCODE: u64 = 0x000001;

/// The four frequency-mode band packets, in the order they are indexed by
/// `IndexOffsetTile[]` in 8.5.3, being DC, lowpass, highpass and flexbits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Band {
    Dc,
    Lowpass,
    Highpass,
    Flexbits,
}

impl Band {
    /// The `iBand` value the macroblock-layer syntax structures `MB_DC()` and
    /// `MB_LP()` use, where 0 is DC, 1 is LP and 2 is HP.
    pub fn i_band(self) -> usize {
        match self {
            Self::Dc => 0,
            Self::Lowpass => 1,
            Self::Highpass | Self::Flexbits => 2,
        }
    }

    fn from_index(i: usize) -> Self {
        match i {
            0 => Self::Dc,
            1 => Self::Lowpass,
            2 => Self::Highpass,
            _ => Self::Flexbits,
        }
    }
}

/// Quantization state established by a tile's band headers, carrying the
/// per-macroblock QP-index sizes the band body needs.
#[derive(Debug, Clone, Default)]
pub struct TileQuant {
    /// The tile's DC QP set, from `TILE_HEADER_DC()` when the image plane is
    /// not uniform, otherwise inherited from the image plane header.
    pub dc: Option<QpSet>,
    /// LP QP sets.
    ///
    /// `NumLPQPs` is `lp.len()`.
    pub lp: Vec<QpSet>,
    /// HP QP sets.
    ///
    /// `NumHPQPs` is `hp.len()`.
    pub hp: Vec<QpSet>,
    /// `USE_DC_QP_FLAG` (8.7.10.4), where LP reuses the DC QP set.
    pub use_dc_qp: bool,
    /// `USE_LP_QP_FLAG` (8.7.10.6), where HP reuses the LP QP sets.
    pub use_lp_qp: bool,
}

impl TileQuant {
    /// Whether `LP_QP_INDEX[n]` is coded per macroblock (Table 42).
    pub fn lp_qp_index_present(&self) -> bool {
        self.lp.len() > 1 && !self.use_dc_qp
    }

    /// Whether `HP_QP_INDEX[n]` is coded per macroblock (Table 44).
    pub fn hp_qp_index_present(&self) -> bool {
        self.hp.len() > 1 && !self.use_lp_qp
    }
}

/// `DECODE_QP_INDEX()` (Table 47).
///
/// `I_BITS_QP_INDEX`, indexed by `iNumQP` from 1 to 16; note the
/// `iNumQP == 2` entry spends one bit on a `QPINDEX_REF` that 8.7.10.12
/// constrains to the single value 0.
const I_BITS_QP_INDEX: [u32; 17] = [0, 0, 1, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4];

pub(crate) fn decode_qp_index(r: &mut crate::bits::BandReader, num_qp: usize) -> Result<u32> {
    let i_bits = *I_BITS_QP_INDEX
        .get(num_qp)
        .ok_or_else(|| DecodeError::OutOfRange(format!("DECODE_QP_INDEX iNumQP {num_qp}")))?;
    if !r.flag("IS_QPINDEX_NONZERO_FLAG")? {
        return Ok(0);
    }
    if i_bits == 0 {
        return Ok(1);
    }
    Ok(r.u32(i_bits, "QPINDEX_REF")? + 1)
}

/// One band packet located within the codestream.
#[derive(Debug, Clone)]
pub struct BandPacket {
    pub tile: usize,
    pub band: Band,
    /// Byte offset of the packet's `TILE_STARTCODE` within the codestream.
    pub start: usize,
    /// *Bit* offset of the first macroblock's data, i.e. just past the tile
    /// header. The tile header is not byte-aligned at its end (alignment
    /// happens only once, after the last macroblock) so this is tracked in
    /// bits rather than bytes.
    pub body_start_bit: usize,
    pub quant: TileQuant,
    /// `TRIM_FLEXBITS` (8.7.10.3), only meaningful for the flexbits packet.
    pub trim_flexbits: u32,
}

/// Walk the index table and parse the header of every frequency-mode band
/// packet, without decoding macroblock data.
///
/// Offsets in `IndexOffsetTile[]` are relative to the start of
/// `CODED_TILES()`; the ordering is tile-major, band-minor (8.5.3).
pub fn parse_band_packets(ci: &CodedImage, codestream: &[u8]) -> Result<Vec<BandPacket>> {
    if !ci.image.frequency_mode {
        return Err(DecodeError::Unsupported(
            "spatial-mode codestream (TILE_SPATIAL)".into(),
        ));
    }
    if !ci.image.index_table_present {
        return Err(DecodeError::Unsupported(
            "frequency-mode codestream without an index table".into(),
        ));
    }
    if ci.alpha.is_some() {
        return Err(DecodeError::Unsupported("alpha image plane".into()));
    }

    let num_bands = ci.num_bands_of_primary();
    let num_tiles = ci.image.num_tiles();
    let expected = num_tiles * num_bands;
    if ci.index_offset_tile.len() != expected {
        return Err(DecodeError::OutOfRange(format!(
            "index table has {} entries, expected {expected}",
            ci.index_offset_tile.len()
        )));
    }

    // Not made to the table's length, whose entries may name no packet.
    let mut out = Vec::new();
    for tile in 0..num_tiles {
        for b in 0..num_bands {
            let band = Band::from_index(b);
            // An escape-coded index entry carries no offset: the packet is
            // absent. 8.7.10.1 directs a decoder that cannot locate a
            // flexbits tile-packet to infer zero for all of its flexbits,
            // which is what dropping the packet here amounts to.
            let Some(off) = ci.index_offset_tile[tile * num_bands + b] else {
                continue;
            };
            // An offset past the end, however large, is a seek the next read
            // reports as truncated.
            let start = ci.coded_tiles_start.saturating_add(usize::try_from(off).unwrap_or(usize::MAX));
            let mut r = BitReader::new(codestream);
            r.seek_byte(start);
            let (quant, trim_flexbits) = parse_band_header(&mut r, ci, band)?;
            out.push(BandPacket {
                tile,
                band,
                start,
                body_start_bit: r.bit_pos(),
                quant,
                trim_flexbits,
            });
        }
    }
    Ok(out)
}

/// Parse one band packet's start code and tile header, leaving `r` positioned
/// at the first macroblock.
fn parse_band_header(r: &mut BitReader, ci: &CodedImage, band: Band) -> Result<(TileQuant, u32)> {
    r.expect(24, TILE_STARTCODE, "TILE_STARTCODE")?;
    let _arbitrary = r.u32(8, "ARBITRARY_BYTE")?; // 8.7.10.2: ignored

    let plane = &ci.primary;
    let bands = plane.bands_present;
    let nc = plane.num_components;
    let mut quant = TileQuant::default();
    let mut trim_flexbits = 0;

    match band {
        Band::Dc => {
            // Table 41: TILE_HEADER_DC().
            quant.dc = match &plane.dc_qp {
                Some(qp) => Some(qp.clone()),
                None => Some(QpSet::parse(r, nc)?),
            };
        }
        Band::Lowpass => {
            // Table 43: TILE_HEADER_LOWPASS(), present only when the LP band
            // exists at all.
            if bands != BandsPresent::DcOnly {
                match &plane.lp_qp {
                    Some(qps) => quant.lp = qps.clone(),
                    None => {
                        quant.use_dc_qp = r.flag("USE_DC_QP_FLAG")?;
                        if quant.use_dc_qp {
                            // NumLPQPs = 1, values taken from the DC set.
                            quant.lp = Vec::new();
                        } else {
                            let n = r.u32(4, "NUM_LP_QPS_MINUS1")? as usize + 1;
                            quant.lp = QpSet::parse_many(r, nc, n)?;
                        }
                    }
                }
            }
        }
        Band::Highpass => {
            // Table 45: TILE_HEADER_HIGHPASS().
            if bands.has_highpass() {
                match &plane.hp_qp {
                    Some(qps) => quant.hp = qps.clone(),
                    None => {
                        quant.use_lp_qp = r.flag("USE_LP_QP_FLAG")?;
                        if quant.use_lp_qp {
                            // NumHPQPs = NumLPQPs; values taken from the LP sets.
                            quant.hp = Vec::new();
                        } else {
                            let n = r.u32(4, "NUM_HP_QPS_MINUS1")? as usize + 1;
                            quant.hp = QpSet::parse_many(r, nc, n)?;
                        }
                    }
                }
            }
        }
        Band::Flexbits => {
            // Table 46: TRIM_FLEXBITS is inferred 0 when not coded (8.7.10.3).
            if ci.image.trim_flexbits {
                trim_flexbits = r.u32(4, "TRIM_FLEXBITS")?;
            }
        }
    }

    Ok((quant, trim_flexbits))
}
}
