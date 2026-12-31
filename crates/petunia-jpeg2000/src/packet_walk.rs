// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The state of a tile's components, bands, precincts and code-blocks, and the
//! walk over its packets that fills it.
//!
//! The walk takes the packets in the order the progression gives (Annex
//! B.12). Each packet header adds to its code-blocks the byte ranges of the
//! tile's body that hold their segments, and no coefficient is decoded yet.

x86_v3_items! {
use crate::bit_reader::BitReader;
use crate::codestream::{self, PocEntry};
use crate::error::{DecodeError, Result};
use crate::geometry::{ComponentTileBox, Orientation, ResolutionBox};
use crate::packet::{self, CodeblockLayerState};
use crate::tag_tree::TagTree;

// -------- Per-tile state -------------------------------------------

pub(crate) struct ComponentState {
    pub(crate) ctb: ComponentTileBox,
    pub(crate) resolutions: Vec<ResolutionState>,
    /// Number of decomposition levels for this component.
    ///
    /// Usually equals the tile's COD `num_decomposition_levels`, but a COC
    /// override (main-header or tile-part) can reduce it per-component.
    /// `resolutions.len() == nl + 1` always.
    pub(crate) nl: u32,
    /// `true` if this component uses the 5-3 reversible wavelet, `false` for
    /// 9-7 irreversible.
    ///
    /// Default from tile COD; overridable per-component via COC (seen on p0_05
    /// where component 3 uses 5-3 while the tile default is 9-7).
    pub(crate) reversible: bool,
}

pub(crate) struct ResolutionState {
    pub(crate) bands: Vec<BandState>,
    pub(crate) precincts: Vec<PrecinctState>,
    pub(crate) pw: u32,
    pub(crate) ph: u32,
    pub(crate) cblk_x_exp: u32,
    pub(crate) cblk_y_exp: u32,
    /// Code-block style bits in effect for this (component, resolution).
    ///
    /// Normally inherited from COD; may be overridden per-component via COC.
    /// Governs LAZY / TERMALL / PTERM segment handling during packet parsing +
    /// Tier-1 decode.
    pub(crate) cblksty: u32,
    /// Precinct exponents (`PPx`, `PPy`) in effect at this resolution.
    ///
    /// Needed by the PCRL / RPCL / CPRL walkers to compute each precinct's
    /// reference-grid top-left for the spatial sort.
    pub(crate) ppx: u32,
    pub(crate) ppy: u32,
    /// Top-left of the precinct grid in resolution-r coordinates (Annex B.6).
    pub(crate) tl_prc_x: i64,
    pub(crate) tl_prc_y: i64,
}

pub(crate) struct BandState {
    pub(crate) orientation: Orientation,
    pub(crate) sb_box: ResolutionBox,
    /// Total code-block grid width / height for the whole band.
    pub(crate) nbx_total: u32,
    pub(crate) nby_total: u32,
    /// Flat per-block state keyed by (by_total * nbx_total + bx_total), or
    /// nothing until a packet with data reaches the band.
    pub(crate) blocks: Vec<BlockEntry>,
    pub(crate) coeffs: Vec<i32>,
}

impl BandState {
    /// Whether a layer included block `bidx`. A band that no packet with
    /// data has reached holds no state, and none of its blocks is included.
    pub(crate) fn included(&self, bidx: usize) -> bool {
        self.blocks.get(bidx).is_some_and(|b| b.state.first_layer_included.is_some())
    }
}

/// One code-block's packet-header state and its segments, kept together so
/// that a band makes one allocation for its blocks.
#[derive(Clone, Default)]
pub(crate) struct BlockEntry {
    pub(crate) state: CodeblockLayerState,
    /// The block's segment entries.
    ///
    /// Each segment references its raw bytes directly by body offset ranges (no
    /// copy); see `SegInfo::parts`. For default-style blocks (no LAZY /
    /// TERMALL) this is always length 1, one segment covering all accumulated
    /// passes. For LAZY / TERMALL, each entry covers one MQ / RAW segment with
    /// its own byte length and pass count.
    pub(crate) segs: smallvec::SmallVec<[SegInfo; 1]>,
}

#[derive(Clone, Default, Debug)]
pub(crate) struct SegInfo {
    /// Non-overlapping half-open byte ranges into the current tile body that
    /// together form this segment.
    ///
    /// The common case is one part. Multi-part occurs when a LAZY or TERMALL
/// segment
    /// is continued across packets, since those contributions are at different
/// body
    /// offsets but belong to the same MQ / RAW segment.
    pub(crate) parts: smallvec::SmallVec<[(u32, u32); 2]>,
    /// Total bytes in this segment, summed across every `parts` entry.
    byte_len: u32,
    /// Total passes in this segment.
    pub(crate) passes: u32,
    /// `true` when this segment is raw-coded (LAZY bypass).
    pub(crate) is_raw: bool,
}

pub(crate) struct PrecinctState {
    /// One entry per band at this resolution.
    ///
    /// For `r == 0` length is 1 (LL), and for `r > 0` length is 3 (HL, LH,
    /// HH), matching the subband order the packet header expects. Held in
    /// place, as there are at most three.
    pub(crate) bands: smallvec::SmallVec<[PrecinctBandState; 3]>,
}

pub(crate) struct PrecinctBandState {
    /// Origin of the precinct's code-block sub-grid inside the band's
    /// flat code-block array.
    pub(crate) cblk_bx_start: u32,
    pub(crate) cblk_by_start: u32,
    /// Size of that sub-grid.
    pub(crate) cw: u32,
    pub(crate) ch: u32,
    /// Tag trees are scoped to THIS precinct's code-block sub-grid.
    pub(crate) inclusion_tree: TagTree,
    pub(crate) zerobp_tree: TagTree,
}

// -------- Packet decode ---------------------------------------------

/// Drive the progression-order loop.
///
/// The packet order in the codestream must match the loop order below exactly,
/// because any mismatch desyncs the bit reader. One entry is one packet's
/// emission point for the spatial progression orders (RPCL / PCRL / CPRL).
/// `offset_x` and `offset_y` are the precinct's top-left offset from the tile
/// origin in reference-grid units.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PackProgEntry {
    offset_x: u64,
    offset_y: u64,
    c_idx: usize,
    r: usize,
    precno: usize,
}

#[allow(clippy::too_many_arguments)]
/// One sub-progression to walk.
///
/// For codestreams without POC markers, this is a synthetic entry covering the
/// entire (L, R, C) space with the COD progression order. With POC, one entry
/// per POC line, each carrying its own (RS, RE, CS, CE, LS, LE) bounds and
/// Ppoc.
///
/// Semantics across multiple entries hold that each (layer, res, comp, precno)
/// packet is decoded EXACTLY ONCE. Later entries whose iteration
/// covers an already-emitted tuple silently skip it. The bit reader
/// advances only on actual decode, so the sequence matches encoder
/// output where each tile-part's body contains only its share.
#[derive(Clone, Debug)]
pub(crate) struct SubProg {
    rs: usize,
    re: usize,
    cs: usize,
    ce: usize,
    ls: usize,
    le: usize,
    prog: u8,
}

impl SubProg {
    /// Whether this walk reads packets of resolution `r` of component `c_idx`.
    pub(crate) fn reads(&self, c_idx: usize, r: usize) -> bool {
        self.ls < self.le && (self.cs..self.ce).contains(&c_idx) && (self.rs..self.re).contains(&r)
    }
}

/// The sub-progressions of a tile, one per POC entry, or without any the
/// whole tile in `default_progression` order.
pub(crate) fn sub_progressions(
    poc_entries: &[PocEntry],
    default_progression: u8,
    num_layers: usize,
    num_res: usize,
    ncomp: usize,
) -> Vec<SubProg> {
    if poc_entries.is_empty() {
        vec![SubProg {
            rs: 0,
            re: num_res,
            cs: 0,
            ce: ncomp,
            ls: 0,
            le: num_layers,
            prog: default_progression,
        }]
    } else {
        poc_entries
            .iter()
            .map(|p| SubProg {
                rs: p.rs as usize,
                re: (p.re as usize).min(num_res),
                cs: p.cs as usize,
                ce: (p.ce as usize).min(ncomp),
                ls: 0,
                le: (p.lye as usize).min(num_layers),
                prog: p.ppoc,
            })
            .collect()
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_all_packets(
    br: &mut BitReader<'_>,
    body: &[u8],
    mut ppm_br: Option<&mut BitReader<'_>>,
    ppm_bytes: &[u8],
    subs: &[SubProg],
    per_component: &mut [ComponentState],
    use_sop: bool,
    use_eph: bool,
    siz: &codestream::SizSegment,
    tile_x: u32,
    tile_y: u32,
    walker_scratch: &mut Vec<PackProgEntry>,
) -> Result<()> {
    // Only allocate the packet dedup set when multiple POC sub-progressions
    // can overlap; single-progression tiles visit every packet once by
    // construction.
    let mut decoded_storage: Option<std::collections::HashSet<(u32, u32, u32, u32)>> =
        (subs.len() > 1).then(std::collections::HashSet::new);
    let mut part_scratch: Vec<(usize, usize, packet::SegmentPart)> = Vec::new();

    for sub in subs {
        walk_sub(
            br,
            body,
            ppm_br.as_deref_mut(),
            ppm_bytes,
            sub,
            per_component,
            use_sop,
            use_eph,
            siz,
            decoded_storage.as_mut(),
            tile_x,
            tile_y,
            walker_scratch,
            &mut part_scratch,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn walk_sub(
    br: &mut BitReader<'_>,
    body: &[u8],
    mut ppm_br: Option<&mut BitReader<'_>>,
    ppm_bytes: &[u8],
    sub: &SubProg,
    per_component: &mut [ComponentState],
    use_sop: bool,
    use_eph: bool,
    siz: &codestream::SizSegment,
    mut decoded: Option<&mut std::collections::HashSet<(u32, u32, u32, u32)>>,
    tile_x: u32,
    tile_y: u32,
    entries: &mut Vec<PackProgEntry>,
    part_scratch: &mut Vec<(usize, usize, packet::SegmentPart)>,
) -> Result<()> {
    match sub.prog {
        0 => {
            // LRCP. Per-component resolution count (comp.resolutions.len())
            // may be smaller than sub.re when a COC shrinks a component's
            // NL - skip out-of-range r for that component only.
            for layer in sub.ls..sub.le {
                for r in sub.rs..sub.re {
                    for c_idx in sub.cs..sub.ce {
                        if r >= per_component[c_idx].resolutions.len() {
                            continue;
                        }
                        walk_precincts(
                            br,
                            body,
                            ppm_br.as_deref_mut(),
                            ppm_bytes,
                            layer,
                            c_idx,
                            r,
                            per_component,
                            use_sop,
                            use_eph,
                            decoded.as_deref_mut(),
                            part_scratch,
                        )?;
                    }
                }
            }
        }
        1 => {
            // RLCP
            for r in sub.rs..sub.re {
                for layer in sub.ls..sub.le {
                    for c_idx in sub.cs..sub.ce {
                        if r >= per_component[c_idx].resolutions.len() {
                            continue;
                        }
                        walk_precincts(
                            br,
                            body,
                            ppm_br.as_deref_mut(),
                            ppm_bytes,
                            layer,
                            c_idx,
                            r,
                            per_component,
                            use_sop,
                            use_eph,
                            decoded.as_deref_mut(),
                            part_scratch,
                        )?;
                    }
                }
            }
        }
        2..=4 => {
            // RPCL / PCRL / CPRL - sort-based spatial walker. Use
            // per-component NL (may differ from `nl` via COC override)
            // for the levelno that scales precincts onto the reference
            // grid.
            // Reference-grid top-left of this tile. Used to clip the
            // first precinct's emit position back to the tile origin
            // when the precinct grid falls before `tx0_ref` (the Annex
            // B.12.1 tile-start special case).
            // Must match `tile_component_box`'s clipping against the
            // image origin (xosiz / yosiz) - tiles whose nominal
            // XTOsiz+k*XTsiz falls before the image box use the image
            // origin as their effective tile origin.
            let tx0_ref =
                ((siz.xtosiz as u64) + (tile_x as u64) * (siz.xtsiz as u64)).max(siz.xosiz as u64);
            let ty0_ref =
                ((siz.ytosiz as u64) + (tile_y as u64) * (siz.ytsiz as u64)).max(siz.yosiz as u64);

            entries.clear();
            for c_idx in sub.cs..sub.ce {
                let comp = &per_component[c_idx];
                let xrsiz = siz.components[c_idx].xrsiz as u64;
                let yrsiz = siz.components[c_idx].yrsiz as u64;
                let comp_nl = comp.nl;
                for r in sub.rs..sub.re {
                    if r >= comp.resolutions.len() {
                        continue;
                    }
                    let res = &comp.resolutions[r];
                    if res.pw == 0 || res.ph == 0 {
                        continue;
                    }
                    let levelno = comp_nl - r as u32;
                    // Reference-grid position of precinct (px, py) of
                    // this (c, r). For px=0 (first precinct), clip to
                    // `tx0_ref` because the precinct grid may start
                    // BEFORE the tile origin (tile not aligned to the
                    // precinct grid). Likewise py=0 vs `ty0_ref`.
                    // Annex B.12.1 emits the first precinct at the tile
                    // origin even when it is not grid-aligned, so the sort
                    // order must apply the same clipping.
                    let step_x_ref = xrsiz * (1u64 << (res.ppx + levelno));
                    let step_y_ref = yrsiz * (1u64 << (res.ppy + levelno));
                    let grid_tl_x_ref = (res.tl_prc_x as u64) * xrsiz * (1u64 << levelno);
                    let grid_tl_y_ref = (res.tl_prc_y as u64) * yrsiz * (1u64 << levelno);
                    for py in 0..res.ph {
                        for px in 0..res.pw {
                            let precno = (py * res.pw + px) as usize;
                            let grid_x = grid_tl_x_ref + (px as u64) * step_x_ref;
                            let grid_y = grid_tl_y_ref + (py as u64) * step_y_ref;
                            let offset_x = if px == 0 { grid_x.max(tx0_ref) } else { grid_x };
                            let offset_y = if py == 0 { grid_y.max(ty0_ref) } else { grid_y };
                            entries.push(PackProgEntry {
                                offset_x,
                                offset_y,
                                c_idx,
                                r,
                                precno,
                            });
                        }
                    }
                }
            }
            match sub.prog {
                2 => entries.sort_by_key(|e| (e.r, e.offset_y, e.offset_x, e.c_idx)),
                3 => entries.sort_by_key(|e| (e.offset_y, e.offset_x, e.c_idx, e.r)),
                4 => entries.sort_by_key(|e| (e.c_idx, e.offset_y, e.offset_x, e.r)),
                _ => unreachable!(),
            }
            for entry in entries.iter().copied() {
                for layer in sub.ls..sub.le {
                    if let Some(ref mut set) = decoded {
                        let key = (
                            layer as u32,
                            entry.r as u32,
                            entry.c_idx as u32,
                            entry.precno as u32,
                        );
                        if !set.insert(key) {
                            continue;
                        }
                    }
                    let res = &mut per_component[entry.c_idx].resolutions[entry.r];
                    decode_one_packet(
                        br,
                        body,
                        ppm_br.as_deref_mut(),
                        ppm_bytes,
                        layer,
                        entry.precno,
                        res,
                        use_sop,
                        use_eph,
                        part_scratch,
                    )?;
                }
            }
        }
        _ => {
            return Err(DecodeError::Unsupported(format!(
                "progression order {} not handled",
                sub.prog
            )));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn walk_precincts(
    br: &mut BitReader<'_>,
    body: &[u8],
    mut ppm_br: Option<&mut BitReader<'_>>,
    ppm_bytes: &[u8],
    layer: usize,
    c_idx: usize,
    r: usize,
    per_component: &mut [ComponentState],
    use_sop: bool,
    use_eph: bool,
    mut decoded: Option<&mut std::collections::HashSet<(u32, u32, u32, u32)>>,
    part_scratch: &mut Vec<(usize, usize, packet::SegmentPart)>,
) -> Result<()> {
    let total = {
        let res = &per_component[c_idx].resolutions[r];
        (res.pw * res.ph) as usize
    };
    for p_idx in 0..total {
        if let Some(ref mut set) = decoded {
            let key = (layer as u32, r as u32, c_idx as u32, p_idx as u32);
            if !set.insert(key) {
                continue;
            }
        }
        let res = &mut per_component[c_idx].resolutions[r];
        decode_one_packet(
            br,
            body,
            ppm_br.as_deref_mut(),
            ppm_bytes,
            layer,
            p_idx,
            res,
            use_sop,
            use_eph,
            part_scratch,
        )?;
    }
    Ok(())
}

/// Skip over an optional SOP marker at the current byte position.
///
/// Per spec B.10.5, SOP is `0xFF91` plus `Lsop` (4, 2 bytes) plus `Nsop`
/// (2 bytes), total 6
/// bytes. Always emitted by encoder when scod bit 1 is set.
fn maybe_skip_sop(br: &mut BitReader<'_>, body: &[u8]) {
    let pos = br.byte_pos();
    if pos + 2 <= body.len() && body[pos] == 0xFF && body[pos + 1] == 0x91 {
        // Skip the full 6 bytes of SOP segment.
        let _ = br.advance_bytes(6);
    }
}

/// Skip over an optional EPH marker at the current byte position.
///
/// Per spec B.10.5, EPH is `0xFF92` with no length. It is emitted after each
/// packet header when
/// scod bit 2 is set.
fn maybe_skip_eph(br: &mut BitReader<'_>, body: &[u8]) {
    let pos = br.byte_pos();
    if pos + 2 <= body.len() && body[pos] == 0xFF && body[pos + 1] == 0x92 {
        let _ = br.advance_bytes(2);
    }
}

#[allow(clippy::too_many_arguments)]
fn read_packet_header_in_place(
    hdr_br: &mut BitReader<'_>,
    layer: usize,
    precinct_idx: usize,
    res: &mut ResolutionState,
    part_scratch: &mut Vec<(usize, usize, packet::SegmentPart)>,
) -> Result<bool> {
    let empty_flag = hdr_br.read_bit()?;
    if empty_flag == 0 {
        hdr_br.align_to_byte();
        return Ok(true);
    }
    let cblksty = res.cblksty;
    let precinct = &mut res.precincts[precinct_idx];
    for (band_idx, (band, pb)) in
        res.bands.iter_mut().zip(precinct.bands.iter_mut()).enumerate()
    {
        let nbx = band.nbx_total;
        let bx0 = pb.cblk_bx_start;
        let by0 = pb.cblk_by_start;
        let cw = pb.cw;
        let ch = pb.ch;
        if cw == 0 || ch == 0 {
            continue;
        }
        // The first packet with data to reach a precinct makes its tag
        // trees, and the first to reach a band the state of its blocks. A
        // tile whose packets are empty, which is every tile of a blank
        // image, needs neither.
        if pb.inclusion_tree.is_unbuilt() {
            pb.inclusion_tree = TagTree::new(cw, ch);
            pb.zerobp_tree = TagTree::new(cw, ch);
        }
        if band.blocks.is_empty() {
            band.blocks = vec![BlockEntry::default(); (band.nbx_total * band.nby_total) as usize];
        }
        for by in 0..ch {
            let row_base = (by0 + by) * nbx + bx0;
            for bx in 0..cw {
                let g_idx = (row_base + bx) as usize;
                packet::decode_block_header_in_place(
                    hdr_br,
                    &mut band.blocks[g_idx].state,
                    &mut pb.inclusion_tree,
                    &mut pb.zerobp_tree,
                    bx,
                    by,
                    layer,
                    cblksty,
                    |part| part_scratch.push((band_idx, g_idx, part)),
                )?;
            }
        }
    }
    hdr_br.align_to_byte();
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
fn decode_one_packet(
    br: &mut BitReader<'_>,
    body: &[u8],
    mut ppm_br: Option<&mut BitReader<'_>>,
    ppm_bytes: &[u8],
    layer: usize,
    precinct_idx: usize,
    res: &mut ResolutionState,
    use_sop: bool,
    use_eph: bool,
    part_scratch: &mut Vec<(usize, usize, packet::SegmentPart)>,
) -> Result<()> {
    // SOP always lives in the tile body between packet data units,
    // regardless of whether headers are inline or routed through
    // PPM / PPT (Annex A.7.4 - SOP is a codestream marker, PPM/PPT
    // only carry packet headers).
    if use_sop {
        maybe_skip_sop(br, body);
    }

    part_scratch.clear();
    let empty = match ppm_br.as_deref_mut() {
        Some(b) => read_packet_header_in_place(b, layer, precinct_idx, res, part_scratch)?,
        None => read_packet_header_in_place(br, layer, precinct_idx, res, part_scratch)?,
    };

    // EPH marker (if enabled) sits between the packet header and its
    // body. Skip it in whichever stream carried the header.
    if use_eph {
        match ppm_br {
            Some(b) => maybe_skip_eph(b, ppm_bytes),
            None => maybe_skip_eph(br, body),
        }
    }

    if empty {
        return Ok(());
    }

    // Peel raw bytes off the packet body for each decoded segment part and
    // append to the corresponding code-block segment.
    for &(band_idx, g_idx, ref part) in part_scratch.iter() {
        // Checked against the body before it is added to anything: a length
        // is up to 32 bits of the packet's header, and two overflow a sum.
        let start = br.byte_pos();
        let len = part.byte_length as usize;
        if len > body.len() - start {
            return Err(DecodeError::Truncated {
                at: "code-block segment body",
                pos: start,
            });
        }
        let band = &mut res.bands[band_idx];
        let seg_list = &mut band.blocks[g_idx].segs;
        if part.starts_segment || seg_list.is_empty() {
            seg_list.push(SegInfo {
                parts: smallvec::SmallVec::new(),
                byte_len: part.byte_length,
                passes: part.passes,
                is_raw: part.is_raw,
            });
        } else {
            let last = seg_list.last_mut().unwrap();
            last.byte_len += part.byte_length;
            last.passes += part.passes;
        }
        if len == 0 {
            continue;
        }
        seg_list
            .last_mut()
            .unwrap()
            .parts
            .push((start as u32, (start + len) as u32));
        br.advance_bytes(len)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A resolution of one band of three by two code-blocks in one precinct,
    /// as a tile holds it before its packets are read.
    fn resolution() -> ResolutionState {
        let band = BandState {
            orientation: Orientation::Ll,
            sb_box: ResolutionBox { trx0: 0, try0: 0, trx1: 48, try1: 32 },
            nbx_total: 3,
            nby_total: 2,
            blocks: Vec::new(),
            coeffs: Vec::new(),
        };
        let in_precinct = PrecinctBandState {
            cblk_bx_start: 0,
            cblk_by_start: 0,
            cw: 3,
            ch: 2,
            inclusion_tree: TagTree::default(),
            zerobp_tree: TagTree::default(),
        };
        ResolutionState {
            bands: vec![band],
            precincts: vec![PrecinctState { bands: smallvec::smallvec![in_precinct] }],
            pw: 1,
            ph: 1,
            cblk_x_exp: 4,
            cblk_y_exp: 4,
            cblksty: 0,
            ppx: 15,
            ppy: 15,
            tl_prc_x: 0,
            tl_prc_y: 0,
        }
    }

    /// Empty packets make no state for the blocks of their precinct, whose
    /// number is the header's word. The first packet with data makes it, and
    /// the packets after it find it.
    #[test]
    fn the_first_packet_with_data_makes_the_state_of_its_blocks() {
        let mut res = resolution();
        let mut parts = Vec::new();
        let built = |res: &ResolutionState| {
            let trees = &res.precincts[0].bands[0];
            assert_eq!(trees.inclusion_tree.is_unbuilt(), trees.zerobp_tree.is_unbuilt());
            (res.bands[0].blocks.len(), !trees.inclusion_tree.is_unbuilt())
        };
        // Two empty packets. Then one with data and no block: its first tag
        // says that no block is in the first three layers. Then one whose
        // first block has one pass in one byte, with no bit-plane of zeros,
        // and whose other blocks are not in it.
        let body = [0x00, 0x00, 0b1000_0000, 0b1111_1110, 0b0001_0000, 0xAB];
        let mut br = BitReader::new(&body);
        let mut packet = |layer, res: &mut ResolutionState| {
            decode_one_packet(&mut br, &body, None, &[], layer, 0, res, false, false, &mut parts).unwrap();
        };
        packet(0, &mut res);
        packet(1, &mut res);
        assert_eq!(built(&res), (0, false));
        assert!((0..6).all(|bidx| !res.bands[0].included(bidx)));
        packet(2, &mut res);
        assert_eq!(built(&res), (6, true));
        assert!((0..6).all(|bidx| !res.bands[0].included(bidx)));
        packet(3, &mut res);
        assert_eq!(built(&res), (6, true));
        assert_eq!((0..6).filter(|&bidx| res.bands[0].included(bidx)).collect::<Vec<_>>(), [0]);
        let block = &res.bands[0].blocks[0];
        assert_eq!(block.state.first_layer_included, Some(3));
        assert_eq!(block.segs.len(), 1);
        assert_eq!((block.segs[0].parts.as_slice(), block.segs[0].passes), (&[(5, 6)][..], 1));
    }
}
}
