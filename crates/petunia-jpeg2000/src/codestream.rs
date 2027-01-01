// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! JPEG 2000 codestream parser (Annex A).
//!
//! Parses every main-header marker segment downstream passes need, which are
//! `SIZ` (reference grid and per-component geometry), `COD` and any
//! `COC` overrides (coding style, progression order, DWT choice,
//! code-block dimensions, precinct partition, style bits), `QCD` and
//! any `QCC` overrides (quantization step sizes), `RGN` (region-of-
//! interest MAXSHIFT), `POC` (progression-order change), `PPM` (packed
//! packet headers hoisted out of the tile body), plus `TLM` / `PLM` /
//! `PLT`, `CRG` and `COM`, which are recognised and skipped because their
//! content is either optional or redundant with what the parser already has.
//!
//! Output is a [`CodestreamHeader`] carrying the parsed segments, and the
//! tile-part walk and entropy decode live in sibling modules.

use crate::error::{DecodeError, Result};
use crate::markers;

/// Fully-parsed main header of a JPEG 2000 codestream.
#[derive(Debug, Clone)]
pub struct CodestreamHeader {
    pub siz: SizSegment,
    pub cod: Option<CodSegment>,
    pub qcd: Option<QcdSegment>,
    /// Per-component QCC overrides (Annex A.6.5).
    ///
    /// A component's quantization comes from its QCC entry if present,
    /// otherwise from `qcd`. Key is the component index.
    pub qcc: std::collections::HashMap<u16, QcdSegment>,
    /// Per-component ROI maxshift values from RGN (Annex A.6.3 + Annex H).
    ///
    /// Key is component index; value is SPrgn (shift bits). Absent means
    /// roishift=0 for that component.
    pub rgn: std::collections::HashMap<u16, u8>,
    /// Per-component COC overrides (Annex A.6.2).
    ///
    /// Currently only the fields that affect packet iteration / code-block
    /// geometry are captured. Key is component index.
    pub coc: std::collections::HashMap<u16, CocOverride>,
    /// Packed packet headers (PPM, Annex A.7.4).
    ///
    /// One buffer per tile, indexed by tile number. The buffer holds the packet
    /// header bytes for that tile. When a tile appears here, its body bytes
    /// contain only code-block segment data with no packet headers, and the
    /// decoder reads packet headers from this buffer instead.
    pub ppm: Vec<Vec<u8>>,
    /// Optional POC marker contents, being zero or more progression-order
    /// changes that override `COD.progression_order` for specific
    /// (resno, compno, layno) ranges.
    ///
    /// Applied in order during packet iteration.
    pub poc: Vec<PocEntry>,
    pub comments: Vec<Vec<u8>>,
    /// Byte offset of the first `SOT`, or of `EOC`, which is the start of
    /// tile-part data.
    ///
    /// Consumers wanting to walk tile-parts pick up from here.
    pub after_main_header: usize,
}

/// Per-component COC overrides.
///
/// Matches the subset of CodSegment that is allowed to differ from the main COD
/// for one component.
#[derive(Debug, Clone)]
pub struct CocOverride {
    pub num_decomposition_levels: u8,
    pub code_block_width_exp: u8,
    pub code_block_height_exp: u8,
    pub code_block_style: u8,
    pub transform: u8,
    pub precinct_sizes: Option<Vec<u8>>,
}

/// One entry of a POC (progression order change) marker, being a range of
/// (resno, compno, layno) to walk with a specific progression order.
#[derive(Debug, Clone, Copy)]
pub struct PocEntry {
    /// The first resolution.
    pub rs: u8,
    /// The first component. One past the image's last has no packets.
    pub cs: u16,
    /// The layer after the last one.
    pub lye: u16,
    /// The resolution after the last one.
    pub re: u8,
    /// The component after the last one, which may lie past the image's. A
    /// segment that writes it as 0 means 256, and 256 is what stands here.
    pub ce: u16,
    /// The order of the packets, as the coding style numbers them.
    pub ppoc: u8,
}

/// SIZ, holding image, tile and component geometry.
#[derive(Debug, Clone)]
pub struct SizSegment {
    pub rsiz: u16,
    /// Reference grid width (X coordinate range).
    pub xsiz: u32,
    pub ysiz: u32,
    pub xosiz: u32,
    pub yosiz: u32,
    pub xtsiz: u32,
    pub ytsiz: u32,
    pub xtosiz: u32,
    pub ytosiz: u32,
    pub components: Vec<SizComponent>,
}

impl SizSegment {
    /// Image width in pixels (after grid origin offsets).
    pub fn width(&self) -> u32 {
        self.xsiz - self.xosiz
    }
    /// Image height in pixels.
    pub fn height(&self) -> u32 {
        self.ysiz - self.yosiz
    }
}

#[derive(Debug, Clone)]
pub struct SizComponent {
    /// `Ssiz` byte, whose low 7 bits are precision minus 1 (0..37) and whose
    /// bit 7 marks a signed component.
    pub ssiz: u8,
    /// Horizontal separation (subsampling factor).
    pub xrsiz: u8,
    pub yrsiz: u8,
}

impl SizComponent {
    pub fn bit_depth(&self) -> u8 {
        (self.ssiz & 0x7F) + 1
    }
    pub fn is_signed(&self) -> bool {
        (self.ssiz & 0x80) != 0
    }
}

/// COD, the default coding style for all components.
#[derive(Debug, Clone)]
pub struct CodSegment {
    pub scod: u8,
    pub progression_order: u8,
    pub num_layers: u16,
    pub mct: u8,
    pub num_decomposition_levels: u8,
    pub code_block_width_exp: u8,
    pub code_block_height_exp: u8,
    pub code_block_style: u8,
    pub transform: u8,
    pub precinct_sizes: Option<Vec<u8>>,
}

impl CodSegment {
    /// `true` if the coding style uses the 5-3 reversible wavelet.
    pub fn reversible(&self) -> bool {
        self.transform == 1
    }
}

/// QCD, the default quantization.
#[derive(Debug, Clone)]
pub struct QcdSegment {
    pub sqcd: u8,
    pub step_sizes: Vec<u16>,
}

impl QcdSegment {
    pub fn quant_style(&self) -> QuantStyle {
        match self.sqcd & 0x1F {
            0 => QuantStyle::None,
            1 => QuantStyle::ScalarDerived,
            2 => QuantStyle::ScalarExpounded,
            n => QuantStyle::Reserved(n),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantStyle {
    None,
    ScalarDerived,
    ScalarExpounded,
    Reserved(u8),
}

/// Parse the main header of a codestream.
///
/// Expects `bytes` to start at the SOC marker. Returns the parsed header plus
/// the offset of the first SOT / EOC marker.
pub fn parse_main_header(bytes: &[u8]) -> Result<CodestreamHeader> {
    let mut cur = Cursor::new(bytes);
    let first = cur.read_u16()?;
    if first != markers::SOC {
        return Err(DecodeError::BadMarker {
            expected: "SOC",
            got: first,
            pos: 0,
        });
    }

    let mut siz: Option<SizSegment> = None;
    let mut cod: Option<CodSegment> = None;
    let mut qcd: Option<QcdSegment> = None;
    let mut qcc: std::collections::HashMap<u16, QcdSegment> = std::collections::HashMap::new();
    let mut rgn: std::collections::HashMap<u16, u8> = std::collections::HashMap::new();
    let mut coc: std::collections::HashMap<u16, CocOverride> = std::collections::HashMap::new();
    // Accumulated PPM data in Zppm order (multiple PPM segments may
    // follow each other and together form the full tile-header stream).
    let mut ppm_chunks: Vec<(u8, Vec<u8>)> = Vec::new();
    let mut poc: Vec<PocEntry> = Vec::new();
    let mut comments: Vec<Vec<u8>> = Vec::new();

    loop {
        let at = cur.pos();
        let m = cur.read_u16()?;
        match m {
            markers::SIZ => {
                let seg = read_segment(&mut cur, "SIZ")?;
                siz = Some(parse_siz(seg, cur.pos() - seg.len())?);
            }
            markers::CAP => {
                // Extended-capabilities marker. Part 15 (High-Throughput JPEG
                // 2000) means some tile-components carry HT-coded code-blocks
                // (MEL / VLC / MagSgn instead of the MQ arithmetic coder). The
                // HT block decoder (`crate::ht`) handles them; routing is done
                // per-tile-component on the COD/COC code-block-style HT bit in
                // `blocks::decode_one_block`, so we only consume the marker
                // here. Capabilities for other parts are ignored (Part 1).
                let _ = read_segment(&mut cur, "CAP")?;
            }
            markers::COD => {
                let seg = read_segment(&mut cur, "COD")?;
                cod = Some(parse_cod(seg, cur.pos() - seg.len())?);
            }
            markers::COC => {
                let seg = read_segment(&mut cur, "COC")?;
                // Layout (Annex A.6.2):
                //   Ccoc (1 or 2) - component index
                //   Scoc (1) - coding style (only bit 0 = precincts)
                //   SPcoc - NL(1), cbw(1), cbh(1), cblk_style(1),
                //     xform(1), precinct_sizes (NL+1 bytes if Scoc&1)
                let ncomp = siz.as_ref().map(|s| s.components.len()).unwrap_or(0);
                let (ccoc, rest) = if ncomp < 257 {
                    if seg.is_empty() { continue; }
                    (seg[0] as u16, &seg[1..])
                } else {
                    if seg.len() < 2 { continue; }
                    (u16::from_be_bytes([seg[0], seg[1]]), &seg[2..])
                };
                coc.insert(ccoc, parse_coc(rest, cur.pos() - rest.len())?);
            }
            markers::QCD => {
                let seg = read_segment(&mut cur, "QCD")?;
                qcd = Some(parse_qcd(seg, cur.pos() - seg.len())?);
            }
            markers::QCC => {
                let seg = read_segment(&mut cur, "QCC")?;
                // Annex A.6.5: Cqcc is 1 byte when ncomp < 257 else 2.
                let ncomp = siz.as_ref().map(|s| s.components.len()).unwrap_or(0);
                let (cqcc, rest) = if ncomp < 257 {
                    if seg.is_empty() {
                        continue;
                    }
                    (seg[0] as u16, &seg[1..])
                } else {
                    if seg.len() < 2 {
                        continue;
                    }
                    (u16::from_be_bytes([seg[0], seg[1]]), &seg[2..])
                };
                qcc.insert(cqcc, parse_qcd(rest, cur.pos() - rest.len())?);
            }
            markers::RGN => {
                let seg = read_segment(&mut cur, "RGN")?;
                // Annex A.6.3: Crgn (1 or 2 bytes), Srgn (1), SPrgn (1).
                let ncomp = siz.as_ref().map(|s| s.components.len()).unwrap_or(0);
                if ncomp < 257 && seg.len() >= 3 {
                    let crgn = seg[0] as u16;
                    // seg[1] = Srgn (ROI style, 0 = implicit maxshift).
                    let sprgn = seg[2];
                    rgn.insert(crgn, sprgn);
                } else if ncomp >= 257 && seg.len() >= 4 {
                    let crgn = u16::from_be_bytes([seg[0], seg[1]]);
                    let sprgn = seg[3];
                    rgn.insert(crgn, sprgn);
                }
            }
            markers::POC => {
                let seg = read_segment(&mut cur, "POC")?;
                // Each progression entry is 7 bytes when ncomp < 257
                // (CSpoc/CEpoc are 1 byte each) or 9 bytes otherwise.
                // We resolve this using the current `siz` if parsed.
                let ncomp = siz.as_ref().map(|s| s.components.len()).unwrap_or(0);
                let entry_len: usize = if ncomp < 257 { 7 } else { 9 };
                let mut off = 0usize;
                while off + entry_len <= seg.len() {
                    let e = parse_poc_entry(&seg[off..off + entry_len], ncomp >= 257);
                    poc.push(e);
                    off += entry_len;
                }
            }
            markers::PPM => {
                let seg = read_segment(&mut cur, "PPM")?;
                // Zppm (1 byte) + Ippm payload.
                if !seg.is_empty() {
                    let zppm = seg[0];
                    ppm_chunks.push((zppm, seg[1..].to_vec()));
                }
            }
            markers::TLM => {
                let _ = read_segment(&mut cur, "TLM")?;
            }
            markers::PLM => {
                let _ = read_segment(&mut cur, "PLM")?;
            }
            markers::CRG => {
                let _ = read_segment(&mut cur, "CRG")?;
            }
            markers::COM => {
                let seg = read_segment(&mut cur, "COM")?;
                comments.push(seg.to_vec());
            }
            markers::SOT | markers::EOC => {
                // End of main header.
                cur.seek(at);
                break;
            }
            // 0xFF30..=0xFF3F are "delimiting marker segments" with
            // no body (Annex A.2). Skip them.
            0xFF30..=0xFF3F => {}
            other => {
                if markers::is_segment_marker(other) {
                    let _ = read_segment(&mut cur, "unknown segment")?;
                } else {
                    return Err(DecodeError::BadMarker {
                        expected: "codestream header marker",
                        got: other,
                        pos: at,
                    });
                }
            }
        }
    }

    let siz = siz.ok_or_else(|| DecodeError::OutOfRange("missing SIZ".into()))?;
    // Assemble PPM chunks into per-tile packet-header buffers.
    // Concatenate by Zppm order; then split into per-tile buffers
    // using the Nppm (4-byte big-endian) tile-length prefix that
    // heads each tile's section in the packed stream.
    ppm_chunks.sort_by_key(|(z, _)| *z);
    let mut ppm_stream: Vec<u8> = Vec::new();
    for (_, bytes) in &ppm_chunks {
        ppm_stream.extend_from_slice(bytes);
    }
    let mut ppm: Vec<Vec<u8>> = Vec::new();
    let mut off = 0usize;
    while off + 4 <= ppm_stream.len() {
        let nppm = u32::from_be_bytes([
            ppm_stream[off],
            ppm_stream[off + 1],
            ppm_stream[off + 2],
            ppm_stream[off + 3],
        ]) as usize;
        off += 4;
        if nppm > ppm_stream.len() - off {
            break;
        }
        ppm.push(ppm_stream[off..off + nppm].to_vec());
        off += nppm;
    }
    Ok(CodestreamHeader {
        siz,
        cod,
        qcd,
        qcc,
        rgn,
        coc,
        ppm,
        poc,
        comments,
        after_main_header: cur.pos(),
    })
}

// -- Per-segment parsers ----------------------------------------------------

/// Whether a `CAP` marker segment advertises Part 15 (HTJ2K).
///
/// The `CAP` body is `Pcap` (4 bytes) followed by one `Ccap^i` (2 bytes) per
/// set bit of `Pcap`. `Pcap` bit `32 - N` flags Part `N`, so Part 15 is bit 17,
/// mask `0x0002_0000`. The `Ccap^15` value, HT-only against mixed, matters only
/// to an HT block decoder.
///
/// HT routing is per-tile-component via the COD and COC code-block-style HT bit
/// in `blocks::decode_one_block`. This helper carries the `CAP` layout for its
/// unit tests.
#[cfg_attr(not(test), allow(dead_code))]
fn cap_signals_htj2k(seg: &[u8]) -> bool {
    if seg.len() < 4 {
        return false;
    }
    let pcap = u32::from_be_bytes([seg[0], seg[1], seg[2], seg[3]]);
    pcap & 0x0002_0000 != 0
}

#[cfg(test)]
mod htj2k_tests {
    use super::*;

    #[test]
    fn cap_part15_detected() {
        // Pcap with the Part-15 bit (0x0002_0000) set + one Ccap^15 value.
        let seg = [0x00, 0x02, 0x00, 0x00, 0x00, 0x00];
        assert!(cap_signals_htj2k(&seg));
    }

    #[test]
    fn cap_without_part15_ignored() {
        assert!(!cap_signals_htj2k(&[0x00, 0x00, 0x00, 0x00]));
        assert!(!cap_signals_htj2k(&[0x00])); // too short
    }
}

/// The image size a raw codestream declares, read from the SIZ segment that
/// must follow SOC, without parsing anything else. `None` when `bytes` do not
/// start a codestream that way (a JP2 file does not).
///
/// For a reader that knows the size of the tile it stored: it can refuse a
/// codestream that claims another before the decoder makes buffers for it.
pub fn peek_size(bytes: &[u8]) -> Option<(u32, u32)> {
    // SOC (2), SIZ marker (2), Lsiz (2), Rsiz (2), then Xsiz, Ysiz, XOsiz, YOsiz.
    if bytes.len() < 24 || bytes[..4] != [0xFF, 0x4F, 0xFF, 0x51] {
        return None;
    }
    let word = |at: usize| u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
    Some((word(8).checked_sub(word(16))?, word(12).checked_sub(word(20))?))
}

/// How many components the SIZ segment right after SOC states, read without
/// parsing the header. `None` when the bytes don't start so.
pub(crate) fn peek_components(bytes: &[u8]) -> Option<u16> {
    // SOC (2), SIZ marker (2), Lsiz (2), Rsiz (2) and eight sizes of 4.
    let count = bytes.strip_prefix(&[0xFF, 0x4F, 0xFF, 0x51])?.get(36..38)?;
    Some(u16::from_be_bytes([count[0], count[1]]))
}

/// How many tiles the SIZ segment right after SOC lays over the image, read
/// without parsing the header: `None` when the bytes don't start so or the
/// sizes make no tiles.
pub(crate) fn peek_tiles(bytes: &[u8]) -> Option<u64> {
    // SOC (2), SIZ marker (2), Lsiz (2), Rsiz (2), then Xsiz, Ysiz, XOsiz,
    // YOsiz, XTsiz, YTsiz, XTOsiz, YTOsiz.
    if bytes.len() < 40 || bytes[..4] != [0xFF, 0x4F, 0xFF, 0x51] {
        return None;
    }
    let word = |at: usize| u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
    let (xsiz, ysiz, xtsiz, ytsiz, xtosiz, ytosiz) = (word(8), word(12), word(24), word(28), word(32), word(36));
    if xtsiz == 0 || ytsiz == 0 {
        return None;
    }
    let across = xsiz.checked_sub(xtosiz)?.div_ceil(xtsiz);
    let down = ysiz.checked_sub(ytosiz)?.div_ceil(ytsiz);
    Some(u64::from(across) * u64::from(down))
}

/// The SIZ segment `seg`, which starts at byte `pos` of the codestream, as an
/// error gives it.
pub(crate) fn parse_siz(seg: &[u8], pos: usize) -> Result<SizSegment> {
    if seg.len() < 36 {
        return Err(DecodeError::Truncated { at: "SIZ", pos });
    }
    let rsiz = u16::from_be_bytes([seg[0], seg[1]]);
    let xsiz = u32::from_be_bytes(seg[2..6].try_into().unwrap());
    let ysiz = u32::from_be_bytes(seg[6..10].try_into().unwrap());
    let xosiz = u32::from_be_bytes(seg[10..14].try_into().unwrap());
    let yosiz = u32::from_be_bytes(seg[14..18].try_into().unwrap());
    let xtsiz = u32::from_be_bytes(seg[18..22].try_into().unwrap());
    let ytsiz = u32::from_be_bytes(seg[22..26].try_into().unwrap());
    let xtosiz = u32::from_be_bytes(seg[26..30].try_into().unwrap());
    let ytosiz = u32::from_be_bytes(seg[30..34].try_into().unwrap());
    let csiz = u16::from_be_bytes([seg[34], seg[35]]) as usize;
    let expected = 36 + csiz * 3;
    if seg.len() < expected {
        return Err(DecodeError::LengthMismatch {
            marker: "SIZ",
            declared: expected,
            actual: seg.len(),
        });
    }
    if csiz == 0 {
        return Err(DecodeError::OutOfRange("SIZ of no components".into()));
    }
    // A.5.1 constrains these, and the rest of the decoder relies on it: the
    // origins bound the extents, and the tile size is a divisor in the tile
    // grid computation. Without these checks a corrupt header reaches
    // `xsiz - xosiz` (underflow) or `div_ceil(xtsiz)` (divide by zero).
    if xosiz >= xsiz || yosiz >= ysiz {
        return Err(DecodeError::OutOfRange(format!(
            "SIZ image origin ({xosiz}, {yosiz}) is not inside extent ({xsiz}, {ysiz})"
        )));
    }
    if xtsiz == 0 || ytsiz == 0 {
        return Err(DecodeError::OutOfRange(format!(
            "SIZ tile size ({xtsiz}, {ytsiz}) must be non-zero"
        )));
    }
    if xtosiz > xosiz || ytosiz > yosiz {
        return Err(DecodeError::OutOfRange(format!(
            "SIZ tile origin ({xtosiz}, {ytosiz}) must not exceed image origin ({xosiz}, {yosiz})"
        )));
    }
    // The first tile holds the image's origin (A.5.1), so no tile lies
    // wholly before the image.
    if u64::from(xtosiz) + u64::from(xtsiz) <= u64::from(xosiz) || u64::from(ytosiz) + u64::from(ytsiz) <= u64::from(yosiz) {
        return Err(DecodeError::OutOfRange(format!(
            "SIZ first tile ({xtosiz}, {ytosiz}) of ({xtsiz}, {ytsiz}) ends before the image origin ({xosiz}, {yosiz})"
        )));
    }

    // A tile's index is 16 bits, and 65,535 of them the most (A.4.2, B.3).
    let tiles = u64::from((xsiz - xtosiz).div_ceil(xtsiz)) * u64::from((ysiz - ytosiz).div_ceil(ytsiz));
    if tiles > 65_535 {
        return Err(DecodeError::OutOfRange(format!("SIZ grid of {tiles} tiles")));
    }

    let mut components = Vec::with_capacity(csiz);
    for i in 0..csiz {
        let base = 36 + i * 3;
        let (ssiz, xrsiz, yrsiz) = (seg[base], seg[base + 1], seg[base + 2]);
        // Subsampling factors divide the reference grid, so zero is a
        // divide-by-zero in every component-geometry computation.
        if xrsiz == 0 || yrsiz == 0 {
            return Err(DecodeError::OutOfRange(format!(
                "SIZ component {i} subsampling ({xrsiz}, {yrsiz}) must be non-zero"
            )));
        }
        // Ssiz encodes precision - 1 in its low 7 bits. Anything wider than
        // 32 bits cannot be held in the i32 coefficient buffers, and a bit
        // depth near 32 makes `1 << (bit_depth - 1)` overflow.
        let bit_depth = (ssiz & 0x7F) as u32 + 1;
        if bit_depth > 32 {
            return Err(DecodeError::OutOfRange(format!(
                "SIZ component {i} bit depth {bit_depth} exceeds 32"
            )));
        }
        // An unsigned sample of 32 bits does not fit an i32 once its level is
        // shifted.
        if bit_depth == 32 && ssiz & 0x80 == 0 {
            return Err(DecodeError::Unsupported(format!("SIZ component {i} of 32 unsigned bits")));
        }
        components.push(SizComponent { ssiz, xrsiz, yrsiz });
    }
    Ok(SizSegment {
        rsiz,
        xsiz,
        ysiz,
        xosiz,
        yosiz,
        xtsiz,
        ytsiz,
        xtosiz,
        ytosiz,
        components,
    })
}

/// One progression of a `POC` segment (Annex A.6.6). It has `RSpoc` in a byte,
/// `CSpoc` in one or, with `wide_comp`, two, `LYEpoc` in two, `REpoc` in one,
/// `CEpoc` in as many as `CSpoc` and `Ppoc` in one.
pub(crate) fn parse_poc_entry(bytes: &[u8], wide_comp: bool) -> PocEntry {
    let (rs, cs, lye, re, ce, ppoc) = if wide_comp {
        (
            bytes[0],
            u16::from_be_bytes([bytes[1], bytes[2]]),
            u16::from_be_bytes([bytes[3], bytes[4]]),
            bytes[5],
            u16::from_be_bytes([bytes[6], bytes[7]]),
            bytes[8],
        )
    } else {
        (
            bytes[0],
            u16::from(bytes[1]),
            u16::from_be_bytes([bytes[2], bytes[3]]),
            bytes[4],
            u16::from(bytes[5]),
            bytes[6],
        )
    };
    // Table A.32 gives an end of 0 the meaning 256 in both widths. In one byte
    // it is the only way to write the end of an image of 256 components.
    let ce = if ce == 0 { 256 } else { ce };
    PocEntry { rs, cs, lye, re, ce, ppoc }
}

/// Refuse coding parameters outside their range. That is more decomposition
/// levels than a 32-bit grid divides by, code-blocks past the 1,024 samples a
/// side and 4,096 in all of T.800 Table A.18 (`cblk` holds the two exponents,
/// each two less than the power), and a precinct of exponent 0 above the
/// lowest resolution, whose code-block grid is the precinct's halved (T.800
/// A.6.1).
fn check_coding(levels: u8, cblk: (u8, u8), precincts: Option<&[u8]>) -> Result<()> {
    if levels > 31 {
        return Err(DecodeError::OutOfRange(format!("{levels} decomposition levels")));
    }
    if cblk.0 > 8 || cblk.1 > 8 || cblk.0 + cblk.1 > 8 {
        return Err(DecodeError::OutOfRange(format!("code-block exponents ({}, {})", cblk.0, cblk.1)));
    }
    if let Some(sizes) = precincts {
        for (r, &b) in sizes.iter().enumerate().skip(1) {
            if b & 0x0F == 0 || b >> 4 == 0 {
                return Err(DecodeError::OutOfRange(format!(
                    "precinct exponents ({}, {}) at resolution {r}",
                    b & 0x0F,
                    b >> 4
                )));
            }
        }
    }
    Ok(())
}

/// The COD segment `seg`, which starts at byte `pos` of the codestream.
pub(crate) fn parse_cod(seg: &[u8], pos: usize) -> Result<CodSegment> {
    if seg.len() < 10 {
        return Err(DecodeError::Truncated { at: "COD", pos });
    }
    let scod = seg[0];
    let progression_order = seg[1];
    let num_layers = u16::from_be_bytes([seg[2], seg[3]]);
    // A tile has from 1 to 65,535 layers (T.800 Table A.14). With none it
    // would have no packets, and so nothing to hold against its size.
    if num_layers == 0 {
        return Err(DecodeError::OutOfRange("a COD of no layers".into()));
    }
    let mct = seg[4];
    let num_decomposition_levels = seg[5];
    let code_block_width_exp = seg[6];
    let code_block_height_exp = seg[7];
    let code_block_style = seg[8];
    let transform = seg[9];
    let precinct_sizes = if scod & 0x01 != 0 {
        Some(seg[10..].to_vec())
    } else {
        None
    };
    check_coding(num_decomposition_levels, (code_block_width_exp, code_block_height_exp), precinct_sizes.as_deref())?;
    Ok(CodSegment {
        scod,
        progression_order,
        num_layers,
        mct,
        num_decomposition_levels,
        code_block_width_exp,
        code_block_height_exp,
        code_block_style,
        transform,
        precinct_sizes,
    })
}

/// The coding style of one component from a COC segment, past its component
/// index (Annex A.6.2). It holds Scoc, the decomposition levels, the
/// code-block exponents and style, the transform, and the precinct sizes when
/// bit 0 of Scoc is set. `rest` starts at byte `pos` of the codestream.
pub(crate) fn parse_coc(rest: &[u8], pos: usize) -> Result<CocOverride> {
    let [scoc, levels, width, height, style, transform, sizes @ ..] = rest else {
        return Err(DecodeError::Truncated { at: "COC", pos });
    };
    let precinct_sizes =
        (scoc & 0x01 != 0).then(|| sizes[..sizes.len().min(usize::from(*levels) + 1)].to_vec());
    check_coding(*levels, (*width, *height), precinct_sizes.as_deref())?;
    Ok(CocOverride {
        num_decomposition_levels: *levels,
        code_block_width_exp: *width,
        code_block_height_exp: *height,
        code_block_style: *style,
        transform: *transform,
        precinct_sizes,
    })
}

/// The quantization of a QCD segment, or of a QCC segment past its component
/// index. `seg` starts at byte `pos` of the codestream.
pub(crate) fn parse_qcd(seg: &[u8], pos: usize) -> Result<QcdSegment> {
    if seg.is_empty() {
        return Err(DecodeError::Truncated { at: "QCD", pos });
    }
    let sqcd = seg[0];
    // Step sizes depend on style: for reversible, each is a single
    // byte (exponent in top 5 bits); for scalar expounded, each is
    // u16. We store u16s uniformly and let the callers interpret.
    let rest = &seg[1..];
    let mut step_sizes = Vec::new();
    match sqcd & 0x1F {
        0 => {
            // No quantization (reversible) - one byte per subband with
            // ε in the top 5 bits. We normalise to the 16-bit (ε, μ)
            // layout used by StepParams by left-shifting into bits
            // 11-15; μ is irrelevant on the reversible path.
            for &b in rest {
                let eps = (b >> 3) & 0x1F;
                step_sizes.push((eps as u16) << 11);
            }
        }
        1 | 2 => {
            for c in rest.as_chunks::<2>().0 {
                step_sizes.push(u16::from_be_bytes(*c));
            }
        }
        _ => {
            // Reserved values - store raw bytes as u8 tokens.
            for &b in rest {
                step_sizes.push(b as u16);
            }
        }
    }
    if step_sizes.is_empty() {
        return Err(DecodeError::Truncated { at: "QCD step sizes", pos });
    }
    Ok(QcdSegment { sqcd, step_sizes })
}

// -- Cursor helper ----------------------------------------------------------

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn seek(&mut self, to: usize) {
        self.pos = to;
    }

    fn read_u16(&mut self) -> Result<u16> {
        if self.pos + 2 > self.bytes.len() {
            return Err(DecodeError::Truncated {
                at: "u16 read",
                pos: self.pos,
            });
        }
        let v = u16::from_be_bytes([self.bytes[self.pos], self.bytes[self.pos + 1]]);
        self.pos += 2;
        Ok(v)
    }
}

fn read_segment<'a>(cur: &mut Cursor<'a>, marker: &'static str) -> Result<&'a [u8]> {
    let len = cur.read_u16()? as usize;
    if len < 2 {
        return Err(DecodeError::OutOfRange(format!(
            "{marker} length {len} < 2"
        )));
    }
    let body_len = len - 2;
    if cur.pos + body_len > cur.bytes.len() {
        return Err(DecodeError::Truncated {
            at: marker,
            pos: cur.pos,
        });
    }
    let body = &cur.bytes[cur.pos..cur.pos + body_len];
    cur.pos += body_len;
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peek_size_reads_the_size_of_a_raw_codestream() {
        // SOC, SIZ, Lsiz, Rsiz, Xsiz 300, Ysiz 220, XOsiz 44, YOsiz 20.
        let mut b = vec![0xFF, 0x4F, 0xFF, 0x51, 0, 41, 0, 0];
        for v in [300u32, 220, 44, 20] {
            b.extend_from_slice(&v.to_be_bytes());
        }
        assert_eq!(peek_size(&b), Some((256, 200)));
        assert_eq!(peek_size(&b[..20]), None, "too short");
        assert_eq!(peek_size(b"\x00\x00\x00\x0cjP  \r\n\x87\n............"), None, "a JP2 file");
        // An offset past the size is no size.
        b[16..20].copy_from_slice(&400u32.to_be_bytes());
        assert_eq!(peek_size(&b), None);
    }

    /// By Table A.32 the end component is 256 when its field is 0, in one byte and
    /// in two, and every other field is what it says.
    #[test]
    fn an_end_component_of_zero_is_256() {
        let fields = |e: PocEntry| (e.rs, e.cs, e.lye, e.re, e.ce, e.ppoc);
        for (ce, want) in [(0, 256), (4, 4), (255, 255)] {
            assert_eq!(fields(parse_poc_entry(&[1, 3, 2, 5, 33, ce, 4], false)), (1, 3, 0x205, 33, want, 4));
        }
        for (ce, want) in [(0u16, 256), (256, 256), (300, 300), (16_384, 16_384)] {
            let [high, low] = ce.to_be_bytes();
            assert_eq!(fields(parse_poc_entry(&[0, 1, 3, 0, 1, 2, high, low, 3], true)), (0, 0x103, 1, 2, want, 3));
        }
    }

    /// A minimal well-formed SIZ body, being a 256x256 image with one 8-bit
    /// component, one tile and no subsampling.
    fn valid_siz() -> Vec<u8> {
        let mut s = Vec::new();
        s.extend_from_slice(&0u16.to_be_bytes()); // Rsiz
        s.extend_from_slice(&256u32.to_be_bytes()); // Xsiz
        s.extend_from_slice(&256u32.to_be_bytes()); // Ysiz
        s.extend_from_slice(&0u32.to_be_bytes()); // XOsiz
        s.extend_from_slice(&0u32.to_be_bytes()); // YOsiz
        s.extend_from_slice(&256u32.to_be_bytes()); // XTsiz
        s.extend_from_slice(&256u32.to_be_bytes()); // YTsiz
        s.extend_from_slice(&0u32.to_be_bytes()); // XTOsiz
        s.extend_from_slice(&0u32.to_be_bytes()); // YTOsiz
        s.extend_from_slice(&1u16.to_be_bytes()); // Csiz
        s.extend_from_slice(&[7, 1, 1]); // Ssiz=8bit unsigned, Xrsiz, Yrsiz
        s
    }

    fn put_u32(s: &mut [u8], at: usize, v: u32) {
        s[at..at + 4].copy_from_slice(&v.to_be_bytes());
    }

    #[test]
    fn parse_siz_accepts_a_well_formed_header() {
        let siz = parse_siz(&valid_siz(), 0).expect("valid SIZ");
        assert_eq!(siz.width(), 256);
        assert_eq!(siz.height(), 256);
        assert_eq!(siz.components.len(), 1);
        assert_eq!(siz.components[0].bit_depth(), 8);
    }

    #[test]
    fn parse_siz_rejects_zero_tile_size() {
        let mut s = valid_siz();
        put_u32(&mut s, 18, 0); // XTsiz = 0 -> div_ceil would divide by zero
        assert!(parse_siz(&s, 0).is_err());
        let mut s = valid_siz();
        put_u32(&mut s, 22, 0); // YTsiz = 0
        assert!(parse_siz(&s, 0).is_err());
    }

    #[test]
    fn parse_siz_rejects_origin_outside_extent() {
        let mut s = valid_siz();
        put_u32(&mut s, 10, 512); // XOsiz > Xsiz -> `xsiz - xosiz` underflows
        assert!(parse_siz(&s, 0).is_err());
        let mut s = valid_siz();
        put_u32(&mut s, 14, 512); // YOsiz > Ysiz
        assert!(parse_siz(&s, 0).is_err());
    }

    #[test]
    fn parse_siz_rejects_zero_subsampling() {
        let mut s = valid_siz();
        s[37] = 0; // Xrsiz = 0 -> divide by zero in component geometry
        assert!(parse_siz(&s, 0).is_err());
        let mut s = valid_siz();
        s[38] = 0; // Yrsiz = 0
        assert!(parse_siz(&s, 0).is_err());
    }

    #[test]
    fn parse_siz_rejects_bit_depth_over_32() {
        let mut s = valid_siz();
        s[36] = 0x7F; // Ssiz -> bit depth 128
        assert!(parse_siz(&s, 0).is_err());
    }

    #[test]
    fn parse_siz_rejects_tile_origin_past_image_origin() {
        let mut s = valid_siz();
        put_u32(&mut s, 10, 8); // XOsiz = 8
        put_u32(&mut s, 26, 16); // XTOsiz = 16 > XOsiz
        assert!(parse_siz(&s, 0).is_err());
    }
}
