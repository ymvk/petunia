// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! What the markers of a tile's own tile-parts change, and the main headers
//! the decoder refuses.

x86_v3_items! {
use crate::codestream::{self, CocOverride, CodSegment, CodestreamHeader, PocEntry, QcdSegment};
use crate::error::{DecodeError, Result};

/// Per-tile override state accumulated from tile-part headers.
///
/// Populated by `scan_tilepart_overrides` across every tile-part of a tile, in
/// tile-part-index order. Fields here take precedence over the main-header
/// equivalents during decode of this tile.
#[derive(Clone, Default, Debug)]
pub(crate) struct TileOverrides {
    pub(crate) cod: Option<CodSegment>,
    pub(crate) qcd: Option<QcdSegment>,
    /// Per-component COC overrides.
    ///
    /// Looked up by component index.
    pub(crate) coc: std::collections::HashMap<u16, CocOverride>,
    /// Per-component QCC overrides.
    pub(crate) qcc: std::collections::HashMap<u16, QcdSegment>,
    /// Per-component RGN maxshift values.
    pub(crate) rgn: std::collections::HashMap<u16, u8>,
    /// POC progression-order-change entries (see Annex A.6.4).
    pub(crate) poc: Vec<PocEntry>,
    /// PPT, the per-tile-part packed packet headers of Annex A.7.5.
    ///
    /// Each entry is `(Zppt, payload)`. When one or more PPT segments appear
    /// for a tile, packet headers come from the concatenation of all of them in
    /// Zppt order and the tile body contains only raw code-block bytes, so the
    /// same routing as main-header PPM but scoped per tile-part. Spec forbids
    /// mixing PPM and PPT for the same tile, and PPT wins here when present.
    ppt_chunks: Vec<(u8, Vec<u8>)>,
}

impl TileOverrides {
    /// Assemble the per-tile PPT buffer from accumulated chunks.
    ///
    /// Chunks are sorted by Zppt and concatenated. Returns `None` when no PPT
    /// has been seen for this tile.
    pub(crate) fn assemble_ppt(&self) -> Option<Vec<u8>> {
        if self.ppt_chunks.is_empty() {
            return None;
        }
        let mut sorted: Vec<&(u8, Vec<u8>)> = self.ppt_chunks.iter().collect();
        sorted.sort_by_key(|(z, _)| *z);
        let mut out = Vec::new();
        for (_, bytes) in sorted {
            out.extend_from_slice(bytes);
        }
        Some(out)
    }
}

/// Walk every marker segment in a tile-part header and fold any override
/// markers into `out`.
///
/// Segments this walk does not use are skipped by their declared length.
///
/// The `hdr` slice must span exactly the bytes strictly between the
/// SOT segment and the SOD marker, excluding the SOT and the SOD themselves.
/// It starts at byte `hdr_start` of the codestream.
pub(crate) fn scan_tilepart_overrides(hdr: &[u8], hdr_start: usize, ncomp: usize, out: &mut TileOverrides) -> Result<()> {
    let wide_comp = ncomp >= 257;
    let mut i = 0usize;
    while i + 4 <= hdr.len() {
        let marker = u16::from_be_bytes([hdr[i], hdr[i + 1]]);
        let lmar = u16::from_be_bytes([hdr[i + 2], hdr[i + 3]]) as usize;
        if lmar < 2 || i + 2 + lmar > hdr.len() {
            break;
        }
        let content = &hdr[i + 4..i + 2 + lmar];
        // Where the last bytes of the segment start in the codestream.
        let pos_of = |rest: &[u8]| hdr_start + i + 2 + lmar - rest.len();
        match marker {
            crate::markers::COD => {
                out.cod = Some(codestream::parse_cod(content, pos_of(content))?);
            }
            crate::markers::COC => {
                // Annex A.6.2: Ccoc is 1 or 2 bytes depending on ncomp.
                let (ccoc, rest) = if !wide_comp {
                    if content.is_empty() {
                        i += 2 + lmar;
                        continue;
                    }
                    (content[0] as u16, &content[1..])
                } else {
                    if content.len() < 2 {
                        i += 2 + lmar;
                        continue;
                    }
                    (u16::from_be_bytes([content[0], content[1]]), &content[2..])
                };
                out.coc.insert(ccoc, codestream::parse_coc(rest, pos_of(rest))?);
            }
            crate::markers::QCD => {
                out.qcd = Some(codestream::parse_qcd(content, pos_of(content))?);
            }
            crate::markers::QCC => {
                // Annex A.6.5: Cqcc is 1 or 2 bytes depending on ncomp.
                let (cqcc, rest) = if !wide_comp {
                    if content.is_empty() {
                        i += 2 + lmar;
                        continue;
                    }
                    (content[0] as u16, &content[1..])
                } else {
                    if content.len() < 2 {
                        i += 2 + lmar;
                        continue;
                    }
                    (u16::from_be_bytes([content[0], content[1]]), &content[2..])
                };
                out.qcc.insert(cqcc, codestream::parse_qcd(rest, pos_of(rest))?);
            }
            crate::markers::RGN => {
                if !wide_comp && content.len() >= 3 {
                    let crgn = content[0] as u16;
                    let sprgn = content[2];
                    out.rgn.insert(crgn, sprgn);
                } else if wide_comp && content.len() >= 4 {
                    let crgn = u16::from_be_bytes([content[0], content[1]]);
                    let sprgn = content[3];
                    out.rgn.insert(crgn, sprgn);
                }
            }
            crate::markers::POC => {
                let entry_len: usize = if !wide_comp { 7 } else { 9 };
                let mut off = 0usize;
                while off + entry_len <= content.len() {
                    let e = codestream::parse_poc_entry(&content[off..off + entry_len], wide_comp);
                    out.poc.push(e);
                    off += entry_len;
                }
            }
            crate::markers::PPT if !content.is_empty() => {
                // Annex A.7.5: Zppt (1 byte) + Ippt payload.
                // Ippt is the concatenated packet-header byte stream
                // for this tile-part's portion of the tile's packets.
                let zppt = content[0];
                out.ppt_chunks.push((zppt, content[1..].to_vec()));
            }
            _ => {
                // PLT / COM / etc. - ignored here.
            }
        }
        i += 2 + lmar;
    }
    Ok(())
}

pub(crate) fn check_supported(header: &CodestreamHeader) -> Result<()> {
    let cod = header
        .cod
        .as_ref()
        .ok_or_else(|| DecodeError::Unsupported("missing COD segment".into()))?;
    if cod.progression_order > 4 {
        return Err(DecodeError::Unsupported(format!(
            "progression order {} (0=LRCP, 1=RLCP, 2=RPCL, 3=PCRL, 4=CPRL supported)",
            cod.progression_order
        )));
    }
    // All Part-1 code-block style bits are now supported:
    //   VSC (0x08), RESET (0x02), SEGSYM (0x20),
    //   LAZY (0x01), TERMALL (0x04), PTERM (0x10).
    // LAZY / TERMALL split the byte stream into per-pass segments;
    // the packet parser yields one `SegmentPart` per segment per
    // packet, and ebcot::decode_codeblock_segmented reinits the MQ
    // (or switches to RAW bit reads) at each boundary. PTERM is
    // advisory at decode time - the decoder silently accepts the
    // predictable-termination fill bits.
    let _ = cod.code_block_style;
    Ok(())
}
}
