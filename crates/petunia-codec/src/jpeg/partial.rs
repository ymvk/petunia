// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Minimal JPEG bitstream walker for the restart-marker partial decoders.
//!
//! This decodes no entropy-coded data; [`crate::jpeg::Jpeg::decode_rect`] does
//! that. It locates the marker segments describing the frame (`SOF0`, `SOF2`),
//! the quantisation tables (`DQT`), Huffman tables (`DHT`), the optional
//! restart interval (`DRI`) and the start of scan (`SOS`), so a caller can
//! find a strip's restart intervals and lay them on its MCU grid.
//!
//! The parser is strict only where it must be. Unknown application markers,
//! comments and other auxiliary segments are walked over by segment length.
//! Baseline, progressive and extended sequential SOF markers are all accepted,
//! though only baseline occurs in practice.

use petunia_core::{Error, Result};

/// A component descriptor from the SOF segment.
#[derive(Debug, Clone)]
pub struct Component {
    pub id: u8,
    pub h_sampling: u8,
    pub v_sampling: u8,
    pub quant_table: u8,
}

/// Parsed view of a JPEG frame, enough to lay its restart intervals on its MCU
/// grid.
///
/// Byte ranges are relative to the start of the slice handed to [`parse`],
/// typically a whole strip starting at the SOI marker.
#[derive(Debug, Clone)]
pub struct JpegInfo {
    /// Frame precision in bits per component (typically `8`).
    pub precision: u8,
    /// Frame height in pixels.
    pub height: u16,
    /// Frame width in pixels.
    pub width: u16,
    /// Per-component sampling and quantisation-table IDs.
    pub components: Vec<Component>,
    /// Maximum horizontal sampling factor across components.
    pub max_h: u8,
    /// Maximum vertical sampling factor across components.
    pub max_v: u8,
    /// MCU width in pixels (`max_h * 8`).
    pub mcu_w: u32,
    /// MCU height in pixels (`max_v * 8`).
    pub mcu_h: u32,
    /// `Define Restart Interval` value, in MCUs per restart chunk.
    ///
    /// `0` means no restart markers are present in the stream.
    pub restart_interval: u16,
    /// Byte offset of the SOF marker (inclusive of the 0xFF lead byte).
    pub sof_offset: usize,
    /// Byte offset of the SOS marker (inclusive of the 0xFF lead byte).
    pub sos_offset: usize,
    /// Byte offset of the first entropy byte (= end of the SOS segment).
    pub entropy_offset: usize,
}

impl JpegInfo {
    /// Number of MCU columns in the original frame.
    pub fn mcu_cols(&self) -> u32 {
        (self.width as u32).div_ceil(self.mcu_w)
    }

    /// Number of MCU rows in the original frame.
    pub fn mcu_rows(&self) -> u32 {
        (self.height as u32).div_ceil(self.mcu_h)
    }

    /// The number of restart chunks each MCU row spans, given the DRI.
    ///
    /// `None` when the stream has no restart interval, or when a row does not
    /// divide evenly into intervals; partial decode is impossible either way.
    pub fn restarts_per_row(&self) -> Option<u32> {
        if self.restart_interval == 0 {
            return None;
        }
        let cols = self.mcu_cols();
        let ri = self.restart_interval as u32;
        // Refuse an uneven division rather than silently rounding.
        if !cols.is_multiple_of(ri) {
            return None;
        }
        Some(cols / ri)
    }

    /// The MCU rows a decode of a band of rows reads beyond the band, above
    /// it and below it alike, with the frame reduced `2^shift` times.
    ///
    /// A component stored at half the frame's height is smoothed up to it,
    /// and smoothing a band's first and last rows reads the rows next to
    /// them, so the decode takes one more MCU row on each side. A frame whose
    /// components are all full height reads none, nor does a reduction that
    /// brings every component to the output's height by itself.
    pub fn band_context(&self, shift: u32) -> u32 {
        let samples = 8usize >> shift.min(3);
        // What a block makes of a component, as the decoder sizes it, and
        // the upsampling that is left over.
        let left = |ratio: u8| {
            let n = samples * usize::from(ratio);
            n >> n.trailing_zeros().min(3)
        };
        let smoothed = self.components.iter().any(|c| {
            let across = left(self.max_h / c.h_sampling.max(1));
            let down = left(self.max_v / c.v_sampling.max(1));
            down == 2 && across <= 2
        });
        u32::from(smoothed)
    }

    /// The least MCU rows a band of a decode cut across threads holds, with
    /// the frame reduced `2^shift` times.
    ///
    /// A band is at least twice what its decode reads beyond it
    /// ([`JpegInfo::band_context`] rows above and as many below), so those
    /// rows are never more than half again of its work. A decode that reads
    /// none can be cut at every MCU row.
    pub fn band_least(&self, shift: u32) -> u32 {
        (4 * self.band_context(shift)).max(1)
    }
}

/// Walk a JPEG byte stream and collect what the partial decoder needs.
///
/// # Errors
///
/// [`Error::InvalidFormat`] when the stream does not open with SOI or fails
/// marker arithmetic, and [`Error::UnsupportedFormat`] when the SOF cannot be
/// expressed in [`JpegInfo`], such as a zero sampling factor.
pub fn parse(bytes: &[u8]) -> Result<JpegInfo> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return Err(Error::InvalidFormat("jpeg: missing SOI".into()));
    }
    let mut pos = 2;
    let mut sof_offset = None;
    let mut sos_offset = None;
    let mut entropy_offset = None;
    let mut precision: u8 = 0;
    let mut height: u16 = 0;
    let mut width: u16 = 0;
    let mut components: Vec<Component> = Vec::new();
    let mut restart_interval: u16 = 0;

    while pos + 1 < bytes.len() {
        if bytes[pos] != 0xFF {
            return Err(Error::InvalidFormat(format!(
                "jpeg: expected marker at {pos}, got {:#x}",
                bytes[pos]
            )));
        }
        // Skip fill 0xFFs.
        let mut marker_pos = pos + 1;
        while marker_pos < bytes.len() && bytes[marker_pos] == 0xFF {
            marker_pos += 1;
        }
        if marker_pos >= bytes.len() {
            return Err(Error::InvalidFormat("jpeg: truncated marker".into()));
        }
        let marker = bytes[marker_pos];
        let marker_start = marker_pos - 1;
        pos = marker_pos + 1;

        match marker {
            // Standalone markers - no length field.
            0x00 => {
                return Err(Error::InvalidFormat(
                    "jpeg: unescaped 0xFF in header".into(),
                ));
            }
            0x01 | 0xD0..=0xD7 | 0xD8 => {
                // TEM, RSTn, SOI: no payload.
                continue;
            }
            0xD9 => {
                // EOI before SOS - malformed.
                return Err(Error::InvalidFormat("jpeg: EOI before SOS".into()));
            }
            // SOF (any baseline/extended/progressive except DHT/DAC).
            0xC0 | 0xC1 | 0xC2 | 0xC3 | 0xC5 | 0xC6 | 0xC7 | 0xC9 | 0xCA | 0xCB | 0xCD
            | 0xCE | 0xCF => {
                if pos + 2 > bytes.len() {
                    return Err(Error::InvalidFormat("jpeg: truncated SOF length".into()));
                }
                let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
                if pos + seg_len > bytes.len() || seg_len < 8 {
                    return Err(Error::InvalidFormat("jpeg: SOF length out of range".into()));
                }
                precision = bytes[pos + 2];
                height = u16::from_be_bytes([bytes[pos + 3], bytes[pos + 4]]);
                width = u16::from_be_bytes([bytes[pos + 5], bytes[pos + 6]]);
                let nf = bytes[pos + 7] as usize;
                if 8 + nf * 3 != seg_len {
                    return Err(Error::InvalidFormat(format!(
                        "jpeg: SOF length {seg_len} inconsistent with {nf} components"
                    )));
                }
                components.clear();
                for i in 0..nf {
                    let base = pos + 8 + i * 3;
                    let id = bytes[base];
                    let samp = bytes[base + 1];
                    let h = samp >> 4;
                    let v = samp & 0x0F;
                    if h == 0 || v == 0 {
                        return Err(Error::UnsupportedFormat(format!(
                            "jpeg: component {id} zero sampling factor"
                        )));
                    }
                    components.push(Component {
                        id,
                        h_sampling: h,
                        v_sampling: v,
                        quant_table: bytes[base + 2],
                    });
                }
                sof_offset = Some(marker_start);
                pos += seg_len;
            }
            0xDD => {
                // DRI - 4-byte fixed length (including its own length field).
                if pos + 4 > bytes.len() {
                    return Err(Error::InvalidFormat("jpeg: truncated DRI".into()));
                }
                let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
                if seg_len != 4 {
                    return Err(Error::InvalidFormat(format!(
                        "jpeg: unexpected DRI length {seg_len}"
                    )));
                }
                restart_interval = u16::from_be_bytes([bytes[pos + 2], bytes[pos + 3]]);
                pos += seg_len;
            }
            0xDA => {
                // SOS: entropy data follows. Record the first entropy byte so
                // callers can slice the trailing scan.
                if pos + 2 > bytes.len() {
                    return Err(Error::InvalidFormat("jpeg: truncated SOS length".into()));
                }
                let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
                if pos + seg_len > bytes.len() {
                    return Err(Error::InvalidFormat("jpeg: SOS length past EOF".into()));
                }
                sos_offset = Some(marker_start);
                entropy_offset = Some(pos + seg_len);
                break;
            }
            // DQT, DHT, APPn, COM, DAC, and anything else: skip by length.
            _ => {
                if pos + 2 > bytes.len() {
                    return Err(Error::InvalidFormat(format!(
                        "jpeg: marker {marker:#x} truncated length"
                    )));
                }
                let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
                if pos + seg_len > bytes.len() {
                    return Err(Error::InvalidFormat(format!(
                        "jpeg: marker {marker:#x} length {seg_len} past EOF"
                    )));
                }
                pos += seg_len;
            }
        }
    }

    let sof_offset = sof_offset.ok_or_else(|| Error::InvalidFormat("jpeg: no SOF".into()))?;
    let sos_offset = sos_offset.ok_or_else(|| Error::InvalidFormat("jpeg: no SOS".into()))?;
    let entropy_offset = entropy_offset.expect("set alongside sos_offset");

    let max_h = components
        .iter()
        .map(|c| c.h_sampling)
        .max()
        .unwrap_or(1)
        .max(1);
    let max_v = components
        .iter()
        .map(|c| c.v_sampling)
        .max()
        .unwrap_or(1)
        .max(1);
    let mcu_w = max_h as u32 * 8;
    let mcu_h = max_v as u32 * 8;

    Ok(JpegInfo {
        precision,
        height,
        width,
        components,
        max_h,
        max_v,
        mcu_w,
        mcu_h,
        restart_interval,
        sof_offset,
        sos_offset,
        entropy_offset,
    })
}

/// Return the byte index just after the last entropy byte, which is the
/// position of the trailing `FF D9` EOI, or the end of the slice when the EOI
/// is missing.
pub fn entropy_end(bytes: &[u8]) -> usize {
    // Walk backwards from EOI (FF D9). A well-formed JPEG ends with that pair;
    // treat anything trailing as garbage and stop at the EOI.
    let mut i = bytes.len();
    while i >= 2 {
        if bytes[i - 2] == 0xFF && bytes[i - 1] == 0xD9 {
            return i - 2;
        }
        i -= 1;
    }
    bytes.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The parsed tiny frame with its components replaced by ones of these
    /// sampling factors.
    fn sampled(factors: &[(u8, u8)]) -> JpegInfo {
        let mut info = parse(&tiny_jpeg()).unwrap();
        info.components = factors.iter().map(|&(h, v)| Component { id: 0, h_sampling: h, v_sampling: v, quant_table: 0 }).collect();
        info.max_h = factors.iter().map(|f| f.0).max().unwrap();
        info.max_v = factors.iter().map(|f| f.1).max().unwrap();
        info
    }

    #[test]
    fn a_band_reads_beyond_itself_where_chroma_is_smoothed_down_the_frame() {
        // Chroma at half height, at full or half width.
        assert_eq!(sampled(&[(2, 2), (1, 1), (1, 1)]).band_context(0), 1);
        assert_eq!(sampled(&[(1, 2), (1, 1), (1, 1)]).band_context(0), 1);
        // Full height, whatever the width.
        assert_eq!(sampled(&[(1, 1), (1, 1), (1, 1)]).band_context(0), 0);
        assert_eq!(sampled(&[(2, 1), (1, 1), (1, 1)]).band_context(0), 0);
        assert_eq!(sampled(&[(1, 1)]).band_context(0), 0);
        // Half height at a quarter of the width is not smoothed.
        assert_eq!(sampled(&[(4, 2), (1, 1), (1, 1)]).band_context(0), 0);
        // A reduction brings half-height chroma to the output's height.
        for shift in 1..=3 {
            assert_eq!(sampled(&[(2, 2), (1, 1), (1, 1)]).band_context(shift), 0, "shift {shift}");
            assert_eq!(sampled(&[(2, 2), (1, 1), (1, 1)]).band_least(shift), 1, "shift {shift}");
        }
        // A band is twice the two rows it reads beyond itself, or one row.
        assert_eq!(sampled(&[(2, 2), (1, 1), (1, 1)]).band_least(0), 4);
        assert_eq!(sampled(&[(2, 1), (1, 1), (1, 1)]).band_least(0), 1);
    }

    /// The smallest synthetic JPEG, being `SOI + DQT + DHT + SOF0 + SOS + EOI`.
    ///
    /// It exercises the parser without a real encoder.
    fn tiny_jpeg() -> Vec<u8> {
        // This is obviously not decodable, but it has valid marker
        // structure so `parse` can walk it.
        let mut j = vec![0xFF, 0xD8]; // SOI
        // DQT (marker 0xDB, length 3 = [00 03])
        j.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x03, 0x00]);
        // SOF0 (marker 0xC0, length 11 bytes incl length itself,
        // 1 component 8-bit 1x1 quant-0 for a 16x16 frame).
        j.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x0B, // marker, length=11
            0x08, // precision
            0x00, 0x10, // height = 16
            0x00, 0x10, // width  = 16
            0x01, // num components = 1
            0x01, 0x11, 0x00, // id=1, sampling=1x1, quant=0
        ]);
        // DRI (length 4, interval = 2)
        j.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04, 0x00, 0x02]);
        // SOS - length 8 for 1-component scan, then spectral params.
        j.extend_from_slice(&[
            0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00,
        ]);
        // Pretend-entropy byte + EOI.
        j.extend_from_slice(&[0xAA, 0xFF, 0xD9]);
        j
    }

    #[test]
    fn parse_finds_segments() {
        let j = tiny_jpeg();
        let info = parse(&j).unwrap();
        assert_eq!(info.width, 16);
        assert_eq!(info.height, 16);
        assert_eq!(info.components.len(), 1);
        assert_eq!(info.max_h, 1);
        assert_eq!(info.max_v, 1);
        assert_eq!(info.mcu_w, 8);
        assert_eq!(info.mcu_h, 8);
        assert_eq!(info.restart_interval, 2);
        assert!(info.entropy_offset > info.sos_offset);
    }

    #[test]
    fn parse_rejects_non_jpeg() {
        let bad = [0xAA, 0xBB, 0xCC, 0xDD];
        assert!(parse(&bad).is_err());
    }
}
