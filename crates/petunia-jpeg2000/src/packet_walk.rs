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
//!
//! How many code-blocks and precincts a tile has is its header's word, and a
//! header of a hundred bytes can count millions. State is therefore kept for
//! what the packets name. A precinct has none until a packet with data reaches
//! it, and a code-block none until a packet includes it, which takes at least
//! seven bits of that packet's header. The table that finds a band's blocks
//! and the nodes of the tag trees are [`Sparse`], in memory where they are
//! written.

x86_v3_items! {
use crate::bit_reader::BitReader;
use crate::codestream::{self, PocEntry};
use crate::error::{DecodeError, Result};
use crate::geometry::{ComponentTileBox, Orientation, ResolutionBox};
use crate::packet::{self, CodeblockLayerState};
use crate::precinct::{self, ResolutionPrecincts};
use crate::sparse::Sparse;
use crate::tag_tree::{Levels, TagTree};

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
    /// The precinct grid, and the code-block exponents that follow from it.
    pub(crate) prec: ResolutionPrecincts,
    /// Per-precinct state, `prec.pw * prec.ph` entries, row-major.
    pub(crate) precincts: Vec<PrecinctState>,
    /// The layers whose packets were read. It is the same for every precinct, as
    /// a progression reads its layers from the first on, in all of them.
    pub(crate) layers_read: usize,
    /// Code-block style bits in effect for this (component, resolution).
    ///
    /// Normally inherited from COD; may be overridden per-component via COC.
    /// Governs LAZY / TERMALL / PTERM segment handling during packet parsing +
    /// Tier-1 decode.
    pub(crate) cblksty: u32,
}

pub(crate) struct BandState {
    pub(crate) orientation: Orientation,
    pub(crate) sb_box: ResolutionBox,
    /// Total code-block grid width / height for the whole band.
    pub(crate) nbx_total: u32,
    pub(crate) nby_total: u32,
    /// For each code-block, keyed by (by_total * nbx_total + bx_total), one
    /// more than its place in `blocks`, or zero while no packet has included
    /// it. Of no blocks until a packet with data reaches the band.
    slots: Sparse,
    /// The code-blocks the packets have included, in that order.
    blocks: Vec<BlockEntry>,
    pub(crate) coeffs: Vec<i32>,
}

impl BandState {
    /// The band `sb_box` of `nbx_total` by `nby_total` code-blocks, before its
    /// packets are read.
    pub(crate) fn new(orientation: Orientation, sb_box: ResolutionBox, (nbx_total, nby_total): (u32, u32)) -> Self {
        Self {
            orientation,
            sb_box,
            nbx_total,
            nby_total,
            slots: Sparse::new(0),
            blocks: Vec::new(),
            // Made for the blocks to be written into when the tile's blocks
            // are decoded together; a band decoded a row of blocks at a time
            // never has one.
            coeffs: Vec::new(),
        }
    }

    /// Whether no packet included a block of the band.
    pub(crate) fn is_blank(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Whether a packet included block `bidx`.
    pub(crate) fn included(&self, bidx: usize) -> bool {
        self.slots.get(bidx) != 0
    }

    /// Block `bidx`, which a packet included.
    pub(crate) fn block(&self, bidx: usize) -> &BlockEntry {
        &self.blocks[self.slots.get(bidx) as usize - 1]
    }
}

/// One code-block's packet-header state and its segments, kept together so
/// that a band keeps its blocks in one buffer.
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
}

/// A precinct's part of each band at its resolution, or nothing until a packet
/// with data reaches it.
///
/// For `r == 0` there is one (LL), and for `r > 0` three (HL, LH, HH), matching
/// the subband order the packet header expects.
pub(crate) type PrecinctState = Box<[PrecinctBandState]>;

pub(crate) struct PrecinctBandState {
    /// Origin of the precinct's code-block sub-grid inside the band's
    /// flat code-block array.
    cblk_bx_start: u32,
    cblk_by_start: u32,
    /// Size of that sub-grid.
    cw: u32,
    ch: u32,
    /// Tag trees are scoped to THIS precinct's code-block sub-grid.
    inclusion_tree: TagTree,
    zerobp_tree: TagTree,
}

impl PrecinctBandState {
    /// The part of the band `sb_box` in precinct `(px, py)` of `prec`.
    fn new(prec: ResolutionPrecincts, px: u32, py: u32, sb_box: ResolutionBox) -> Self {
        let ext = precinct::precinct_band_extent(prec, px, py, sb_box);
        let (cw, ch) = (ext.cw, ext.ch);
        let levels = Levels::of(cw, ch);
        Self {
            cblk_bx_start: ext.cblk_bx_start,
            cblk_by_start: ext.cblk_by_start,
            cw,
            ch,
            inclusion_tree: TagTree::with_levels(&levels, cw, ch),
            zerobp_tree: TagTree::with_levels(&levels, cw, ch),
        }
    }
}

// -------- Packet decode ---------------------------------------------

/// One packet's emission point for the spatial progression orders (RPCL /
/// PCRL / CPRL).
///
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
/// output where each tile-part's body contains only its share. An entry
/// starts at the first layer, so the layers read of a resolution are always
/// its first ones, and [`ResolutionState::layers_read`] counts them.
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
    let mut part_scratch: Vec<(usize, u32, packet::SegmentPart)> = Vec::new();
    let with_packets = resolutions_with_packets(per_component);
    for sub in subs {
        walk_sub(sub, &with_packets, per_component, siz, (tile_x, tile_y), walker_scratch, |res, at| {
            decode_one_packet(
                br,
                body,
                ppm_br.as_deref_mut(),
                ppm_bytes,
                at.layer,
                at.precno,
                res,
                use_sop,
                use_eph,
                &mut part_scratch,
            )
        })?;
    }
    Ok(())
}

/// The place of a packet in its tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PacketAt {
    layer: usize,
    c_idx: usize,
    r: usize,
    precno: usize,
}

/// Hand `read` every packet of `sub` that no walk before it has read, with its
/// resolution, in the progression's order. `with_packets` is what
/// [`resolutions_with_packets`] found.
///
/// The packet order in the codestream must match the loop order below exactly,
/// because any mismatch desyncs the bit reader. The loops pass over
/// resolutions without packets to read, so that their turns are counted by the
/// packets, each of at least one byte. The layers, the components and their
/// resolutions are the header's word.
fn walk_sub(
    sub: &SubProg,
    with_packets: &[(usize, usize)],
    per_component: &mut [ComponentState],
    siz: &codestream::SizSegment,
    (tile_x, tile_y): (u32, u32),
    entries: &mut Vec<PackProgEntry>,
    mut read: impl FnMut(&mut ResolutionState, PacketAt) -> Result<()>,
) -> Result<()> {
    if sub.prog > 4 {
        return Err(DecodeError::Unsupported(format!("progression order {} not handled", sub.prog)));
    }
    let to_read = |&(r, c_idx): &(usize, usize)| {
        (sub.rs..sub.re).contains(&r)
            && (sub.cs..sub.ce).contains(&c_idx)
            && per_component[c_idx].resolutions[r].layers_read < sub.le
    };
    let walked: Vec<(usize, usize)> = with_packets.iter().copied().filter(to_read).collect();
    // The first layer any of them has left.
    let first = walked.iter().map(|&(r, c_idx)| per_component[c_idx].resolutions[r].layers_read).min().unwrap_or(sub.le);
    match sub.prog {
        0 | 1 => {
            let mut layer_of = |group: &[(usize, usize)], layer: usize| -> Result<()> {
                for &(r, c_idx) in group {
                    let res = &mut per_component[c_idx].resolutions[r];
                    if layer < res.layers_read {
                        continue;
                    }
                    for precno in 0..res.precincts.len() {
                        read(res, PacketAt { layer, c_idx, r, precno })?;
                    }
                }
                Ok(())
            };
            if sub.prog == 0 {
                // LRCP
                for layer in first..sub.le {
                    layer_of(&walked, layer)?;
                }
            } else {
                // RLCP
                for group in walked.chunk_by(|a, b| a.0 == b.0) {
                    for layer in first..sub.le {
                        layer_of(group, layer)?;
                    }
                }
            }
        }
        _ => {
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
            for &(r, c_idx) in &walked {
                let comp = &per_component[c_idx];
                let xrsiz = siz.components[c_idx].xrsiz as u64;
                let yrsiz = siz.components[c_idx].yrsiz as u64;
                let prec = comp.resolutions[r].prec;
                let levelno = comp.nl - r as u32;
                // Reference-grid position of precinct (px, py) of
                // this (c, r). For px=0 (first precinct), clip to
                // `tx0_ref` because the precinct grid may start
                // BEFORE the tile origin (tile not aligned to the
                // precinct grid). Likewise py=0 vs `ty0_ref`.
                // Annex B.12.1 emits the first precinct at the tile
                // origin even when it is not grid-aligned, so the sort
                // order must apply the same clipping.
                let step_x_ref = xrsiz * (1u64 << (u32::from(prec.exp.ppx) + levelno));
                let step_y_ref = yrsiz * (1u64 << (u32::from(prec.exp.ppy) + levelno));
                let grid_tl_x_ref = (prec.tl_prc_x as u64) * xrsiz * (1u64 << levelno);
                let grid_tl_y_ref = (prec.tl_prc_y as u64) * yrsiz * (1u64 << levelno);
                for py in 0..prec.ph {
                    for px in 0..prec.pw {
                        let precno = (py * prec.pw + px) as usize;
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
            match sub.prog {
                2 => entries.sort_by_key(|e| (e.r, e.offset_y, e.offset_x, e.c_idx)),
                3 => entries.sort_by_key(|e| (e.offset_y, e.offset_x, e.c_idx, e.r)),
                _ => entries.sort_by_key(|e| (e.c_idx, e.offset_y, e.offset_x, e.r)),
            }
            for &PackProgEntry { c_idx, r, precno, .. } in entries.iter() {
                let res = &mut per_component[c_idx].resolutions[r];
                for layer in res.layers_read..sub.le {
                    read(res, PacketAt { layer, c_idx, r, precno })?;
                }
            }
        }
    }
    for (r, c_idx) in walked {
        per_component[c_idx].resolutions[r].layers_read = sub.le;
    }
    Ok(())
}

/// The resolutions that have packets, as `(r, component)` in that order.
///
/// One without precincts has none, and a COC can give a component fewer
/// resolutions than the others have.
fn resolutions_with_packets(per_component: &[ComponentState]) -> Vec<(usize, usize)> {
    let most = per_component.iter().map(|c| c.resolutions.len()).max().unwrap_or(0);
    let mut found = Vec::new();
    for r in 0..most {
        for (c_idx, comp) in per_component.iter().enumerate() {
            if comp.resolutions.get(r).is_some_and(|res| !res.precincts.is_empty()) {
                found.push((r, c_idx));
            }
        }
    }
    found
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

/// Read the header of the packet of `layer` for precinct `precinct_idx` of
/// `res`. Returns whether the packet is empty, and puts the bytes it holds of
/// each block into `part_scratch`, as `(band, place in the band's blocks, part)`.
fn read_packet_header_in_place(
    hdr_br: &mut BitReader<'_>,
    layer: usize,
    precinct_idx: usize,
    res: &mut ResolutionState,
    part_scratch: &mut Vec<(usize, u32, packet::SegmentPart)>,
) -> Result<bool> {
    let empty_flag = hdr_br.read_bit()?;
    if empty_flag == 0 {
        hdr_br.align_to_byte();
        return Ok(true);
    }
    let cblksty = res.cblksty;
    let precinct = &mut res.precincts[precinct_idx];
    if precinct.is_empty() {
        let (px, py) = (precinct_idx as u32 % res.prec.pw, precinct_idx as u32 / res.prec.pw);
        *precinct = res.bands.iter().map(|b| PrecinctBandState::new(res.prec, px, py, b.sb_box)).collect();
    }
    for (band_idx, (band, pb)) in
        res.bands.iter_mut().zip(precinct.iter_mut()).enumerate()
    {
        let (cw, ch) = (pb.cw, pb.ch);
        if cw == 0 || ch == 0 {
            continue;
        }
        if band.slots.len() == 0 {
            band.slots = Sparse::new(band.nbx_total as usize * band.nby_total as usize);
        }
        let levels = Levels::of(cw, ch);
        let mut by = 0;
        while by < ch {
            let row_base = (pb.cblk_by_start + by) * band.nbx_total + pb.cblk_bx_start;
            // The next row with a block that this row does not answer for.
            let mut next_row = ch;
            let mut bx = 0;
            while bx < cw {
                let bidx = (row_base + bx) as usize;
                let mut slot = band.slots.get(bidx);
                if slot == 0 {
                    // A block no packet has included yet: the inclusion tree
                    // says whether this one does. A node that says no answers
                    // for all the blocks under it, which are passed over: a
                    // header of a byte would otherwise walk every block of the
                    // precinct, once in each layer.
                    if let Some(up) = pb.inclusion_tree.ruled_out(&levels, hdr_br, bx, by, (layer + 1) as u32)? {
                        next_row = next_row.min(((by >> up) + 1) << up);
                        bx = ((bx >> up) + 1) << up;
                        continue;
                    }
                    let zero_bit_planes = pb.zerobp_tree.value_in(&levels, hdr_br, bx, by)?;
                    let state = CodeblockLayerState { zero_bit_planes, ..CodeblockLayerState::default() };
                    band.blocks.push(BlockEntry { state, segs: smallvec::SmallVec::new() });
                    slot = band.blocks.len() as u32;
                    *band.slots.entry(bidx) = slot;
                    next_row = by + 1;
                } else {
                    next_row = by + 1;
                    if hdr_br.read_bit()? == 0 {
                        bx += 1;
                        continue;
                    }
                }
                packet::read_contribution(hdr_br, &mut band.blocks[slot as usize - 1].state, cblksty, |part| {
                    part_scratch.push((band_idx, slot - 1, part))
                })?;
                bx += 1;
            }
            by = next_row;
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
    part_scratch: &mut Vec<(usize, u32, packet::SegmentPart)>,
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
    for &(band_idx, at, ref part) in part_scratch.iter() {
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
        let seg_list = &mut band.blocks[at as usize].segs;
        if part.starts_segment || seg_list.is_empty() {
            seg_list.push(SegInfo {
                parts: smallvec::SmallVec::new(),
                byte_len: part.byte_length,
                passes: part.passes,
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
    use crate::precinct::PrecinctExp;

    fn sized(x0: u32, y0: u32, w: u32, h: u32) -> ResolutionBox {
        ResolutionBox { trx0: x0, try0: y0, trx1: x0 + w, try1: y0 + h }
    }

    /// Resolution `r`, `at` in its own coordinates, in precincts of the
    /// exponents `exp` and code-blocks of four by four samples, as a tile
    /// holds it before its packets are read.
    fn resolution(r: u32, at: ResolutionBox, exp: (u8, u8), cblksty: u32) -> ResolutionState {
        let ctb = ComponentTileBox { tcx0: at.trx0, tcy0: at.try0, tcx1: at.trx1, tcy1: at.try1 };
        let prec = precinct::resolution_precincts(at, r, PrecinctExp { ppx: exp.0, ppy: exp.1 }, 2, 2);
        let orientations: &[Orientation] =
            if r == 0 { &[Orientation::Ll] } else { &[Orientation::Hl, Orientation::Lh, Orientation::Hh] };
        let bands = orientations
            .iter()
            .map(|&o| {
                let sb_box = crate::geometry::subband_box(ctb, r, r, o);
                BandState::new(o, sb_box, precinct::band_codeblock_grid(sb_box, prec.cblk_x_exp, prec.cblk_y_exp))
            })
            .collect();
        let mut precincts = Vec::new();
        precincts.resize_with((prec.pw * prec.ph) as usize, PrecinctState::default);
        ResolutionState { bands, prec, precincts, layers_read: 0, cblksty }
    }

    /// The random bits of `seed`, by xorshift.
    fn drawn(seed: u64) -> impl FnMut() -> u64 {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state >> 11
        }
    }

    /// Blocks and precincts get their state from the packets that name them,
    /// for how many there are is the header's word.
    #[test]
    fn only_what_packets_name_has_state() {
        // Three by two code-blocks in one precinct.
        let mut res = resolution(0, sized(0, 0, 12, 8), (15, 15), 0);
        let mut parts = Vec::new();
        // Two empty packets. Then one with data and no block: its first tag
        // says that no block is in the first three layers. Then one whose
        // first block has one pass in one byte, with no bit-plane of zeros,
        // and whose other blocks are not in it.
        let body = [0x00, 0x00, 0b1000_0000, 0b1111_1110, 0b0001_0000, 0xAB];
        let mut br = BitReader::new(&body);
        let mut packet = |layer, res: &mut ResolutionState| {
            decode_one_packet(&mut br, &body, None, &[], layer, 0, res, false, false, &mut parts).unwrap();
        };
        let included = |res: &ResolutionState| (0..6).filter(|&bidx| res.bands[0].included(bidx)).collect::<Vec<_>>();
        packet(0, &mut res);
        packet(1, &mut res);
        assert!(res.precincts[0].is_empty() && res.bands[0].slots.len() == 0);
        assert_eq!(included(&res), [0; 0]);
        packet(2, &mut res);
        assert_eq!((res.precincts[0].len(), res.bands[0].slots.len()), (1, 6));
        assert!(res.bands[0].is_blank());
        assert_eq!(included(&res), [0; 0]);
        packet(3, &mut res);
        assert_eq!((res.bands[0].blocks.len(), included(&res)), (1, vec![0]));
        let block = res.bands[0].block(0);
        assert_eq!((block.state.zero_bit_planes, block.state.total_passes), (0, 1));
        assert_eq!(block.segs.len(), 1);
        assert_eq!((block.segs[0].parts.as_slice(), block.segs[0].passes), (&[(5, 6)][..], 1));

        // A million blocks in four precincts, and a packet for the third that
        // includes the first block there: a one at each of the ten levels of
        // both trees, one pass, a length of one, and a zero for each of the
        // three other nodes under every node above.
        let mut res = resolution(0, sized(0, 0, 4096, 4096), (11, 11), 0);
        let bits = format!("1{}{}00001{}", "1".repeat(10), "1".repeat(10), "0".repeat(27));
        let body = packed(&bits);
        let mut br = BitReader::new(&body);
        let mut parts = Vec::new();
        assert!(!read_packet_header_in_place(&mut br, 0, 2, &mut res, &mut parts).unwrap());
        assert_eq!(parts.len(), 1);
        assert_eq!(res.precincts.iter().map(|p| p.len()).collect::<Vec<_>>(), [0, 0, 1, 0]);
        let band = &res.bands[0];
        assert_eq!((band.slots.len(), band.slots.made(), band.blocks.len()), (1 << 20, 1, 1));
        assert!(band.included(512 * 1024));
    }

    /// The bytes that hold `bits`, a zero stuffed after each byte of ones.
    fn packed(bits: &str) -> Vec<u8> {
        let (mut out, mut left) = (vec![0u8], 8);
        for bit in bits.bytes() {
            if left == 0 {
                left = if out.last() == Some(&0xFF) { 7 } else { 8 };
                out.push(0);
            }
            left -= 1;
            *out.last_mut().unwrap() |= (bit - b'0') << left;
        }
        out
    }

    /// A packet's header of a byte says that no block of a precinct is in it.
    /// It is asked for once, not once for each block.
    #[test]
    fn a_node_answers_for_all_the_blocks_under_it() {
        let asked = || crate::recycle::ASKED.replace(0);
        let mut res = resolution(0, sized(0, 0, 4096, 4096), (15, 15), 0);
        let mut parts = Vec::new();
        asked();
        for layer in 0..100 {
            let mut br = BitReader::new(&[0x80]);
            assert!(!read_packet_header_in_place(&mut br, layer, 0, &mut res, &mut parts).unwrap());
        }
        assert!(parts.is_empty());
        assert_eq!(asked(), 100);
        // The root says yes, its first child says yes, and the seven nodes
        // under those two say no, each with one bit.
        let mut res = resolution(0, sized(0, 0, 4096, 4096), (15, 15), 0);
        let body = packed("1110000000");
        assert!(!read_packet_header_in_place(&mut BitReader::new(&body), 0, 0, &mut res, &mut parts).unwrap());
        assert!(parts.is_empty());
        // Three questions in row 0 and three in row 256, two for quarters of
        // the first child and one for the child beside it. Two in row 512, for
        // the two children below.
        assert_eq!(asked(), 3 + 3 + 2);
    }

    /// A packet header read as the standard words it, block by block, gives
    /// the same blocks, passes and lengths from the same bits, over random
    /// headers for random grids, layers and code-block styles.
    #[test]
    fn headers_read_as_block_by_block() {
        let (mut included, mut refused, mut whole) = (0, 0, 0);
        for seed in 0..if cfg!(miri) { 4 } else { 3000 } {
            let mut next = drawn(seed);
            let r = (next() % 2) as u32;
            let side = [1, 5, 40, 130][(next() % 4) as usize];
            let mut below = |n: u64| (next() % n) as u32;
            let at = sized(below(50), below(50), 1 + below(side), 1 + below(side));
            let style = [0, 0x01, 0x04, 0x40][below(4) as usize];
            let mut res = resolution(r, at, (15, 15), style);
            // The twin's blocks and trees, one precinct over all of each band.
            let grid: Vec<(u32, u32)> = res.bands.iter().map(|b| (b.nbx_total, b.nby_total)).collect();
            let trees = || grid.iter().map(|&(w, h)| TagTree::new(w, h)).collect::<Vec<_>>();
            let (mut inclusion, mut planes) = (trees(), trees());
            let mut state: Vec<Vec<Option<CodeblockLayerState>>> = grid.iter().map(|&(w, h)| vec![None; (w * h) as usize]).collect();
            // Mostly ones or mostly zeros, so that some trees open far and
            // some hardly.
            let ones = 1 + below(7);
            let bits: String = (0..4000).map(|_| if below(8) < ones { '1' } else { '0' }).collect();
            let body = packed(&bits);
            let (mut br, mut twin) = (BitReader::new(&body), BitReader::new(&body));
            for layer in 0..1 + below(6) as usize {
                let mut parts = Vec::new();
                let got = read_packet_header_in_place(&mut br, layer, 0, &mut res, &mut parts);
                let want = packet::by_block::decode_packet_header(&mut twin, &mut state, &mut inclusion, &mut planes, layer, &grid, style);
                let (got, want) = match (got, want) {
                    (Ok(got), Ok(want)) => (got, want),
                    (got, want) => {
                        assert_eq!(got.unwrap_err().to_string(), want.unwrap_err().to_string(), "seed {seed}");
                        refused += 1;
                        break;
                    }
                };
                assert_eq!((got, br.byte_pos()), (want.empty, twin.byte_pos()), "seed {seed}, layer {layer}");
                // Where each block of the band stands, from its place in `blocks`.
                let place = |band: usize, at: u32| (0..).find(|&bidx| res.bands[band].slots.get(bidx) == at + 1).unwrap();
                let got: Vec<_> = parts
                    .iter()
                    .map(|(band, at, p)| (*band, place(*band, *at), p.passes, p.byte_length, p.starts_segment))
                    .collect();
                let want: Vec<_> = want
                    .subbands
                    .iter()
                    .enumerate()
                    .flat_map(|(band, blocks)| blocks.iter().flat_map(move |b| b.parts.iter().map(move |p| (band, b.block_index, p))))
                    .map(|(band, at, p)| (band, at, p.passes, p.byte_length, p.starts_segment))
                    .collect();
                assert_eq!(got, want, "seed {seed}, layer {layer}");
                included += got.len();
                whole += 1;
            }
            for (band, state) in res.bands.iter().zip(&state) {
                for (bidx, want) in state.iter().enumerate() {
                    let got = band.included(bidx).then(|| &band.block(bidx).state);
                    assert_eq!(format!("{got:?}"), format!("{:?}", want.as_ref()), "seed {seed}, block {bidx}");
                }
            }
        }
        if !cfg!(miri) {
            assert!(included > 10_000 && refused > 100 && whole > 1000, "{included} {refused} {whole}");
        }
    }

    /// Every progression reads each packet once and in the standard's order,
    /// over random progression changes, components whose resolutions differ
    /// in number and in precincts, and tiles off the grid.
    #[test]
    fn progressions_read_each_packet_once_in_order() {
        let mut most = 0;
        for seed in 0..if cfg!(miri) { 4 } else { 2000 } {
            let mut next = drawn(seed ^ 0xA5A5);
            let mut below = |n: u64| (next() % n) as u32;
            let (x0, y0) = (below(3) * 7, below(3) * 5);
            let comps: Vec<codestream::SizComponent> = (0..1 + below(4))
                .map(|_| codestream::SizComponent { ssiz: 7, xrsiz: [1, 1, 2, 9][below(4) as usize], yrsiz: [1, 2, 30][below(3) as usize] })
                .collect();
            let siz = codestream::SizSegment {
                rsiz: 0,
                xsiz: x0 + 1 + below(40),
                ysiz: y0 + 1 + below(40),
                xosiz: x0,
                yosiz: y0,
                xtsiz: 100,
                ytsiz: 100,
                xtosiz: 0,
                ytosiz: 0,
                components: comps,
            };
            let layers = 1 + below(4) as usize;
            let mut per_component: Vec<ComponentState> = (0..siz.components.len())
                .map(|c| {
                    let ctb = crate::geometry::tile_component_box(&siz, c, 0, 0);
                    let nl = below(4);
                    let resolutions = (0..=nl)
                        .map(|r| {
                            let exp = (1 + below(4) as u8, 1 + below(4) as u8);
                            resolution(r, crate::geometry::resolution_box(ctb, nl, r), exp, 0)
                        })
                        .collect();
                    ComponentState { ctb, resolutions, nl, reversible: true }
                })
                .collect();
            let most_res = per_component.iter().map(|c| c.resolutions.len()).max().unwrap();
            let pocs: Vec<PocEntry> = (0..below(5))
                .map(|_| PocEntry {
                    rs: below(4) as u8,
                    re: 1 + below(5) as u8,
                    cs: below(3) as u16,
                    ce: 1 + below(5) as u16,
                    lye: below(6) as u16,
                    ppoc: below(5) as u8,
                })
                .collect();
            let subs = sub_progressions(&pocs, below(5) as u8, layers, most_res, siz.components.len());
            let mut want = Vec::new();
            let mut seen = std::collections::HashSet::new();
            for sub in &subs {
                for at in packets_in_order(sub, &per_component, &siz) {
                    if seen.insert(at) {
                        want.push(at);
                    }
                }
            }
            let (mut got, mut entries) = (Vec::new(), Vec::new());
            let with_packets = resolutions_with_packets(&per_component);
            for sub in &subs {
                walk_sub(sub, &with_packets, &mut per_component, &siz, (0, 0), &mut entries, |res, at| {
                    assert!(at.precno < res.precincts.len());
                    got.push(at);
                    Ok(())
                })
                .unwrap();
            }
            assert_eq!(got, want, "seed {seed}: {subs:?}");
            most = most.max(got.len());
        }
        assert!(cfg!(miri) || most > 500, "{most}");
    }

    /// The packets of `sub`, those an earlier walk read among them, by the
    /// loops of B.12.1. They run over every layer, resolution and component, or
    /// over every place of the reference grid where a precinct starts.
    fn packets_in_order(sub: &SubProg, per_component: &[ComponentState], siz: &codestream::SizSegment) -> Vec<PacketAt> {
        let precincts = |c_idx: usize, r: usize| per_component[c_idx].resolutions.get(r).map_or(0, |res| res.precincts.len());
        let mut out = Vec::new();
        if sub.prog < 2 {
            for (layer, c_idx, r) in (sub.ls..sub.le).flat_map(|l| (sub.cs..sub.ce).flat_map(move |c| (sub.rs..sub.re).map(move |r| (l, c, r)))) {
                out.extend((0..precincts(c_idx, r)).map(|precno| PacketAt { layer, c_idx, r, precno }));
            }
            let key = |p: &PacketAt| if sub.prog == 0 { (p.layer, p.r) } else { (p.r, p.layer) };
            out.sort_by_key(|p| (key(p), p.c_idx, p.precno));
            return out;
        }
        for y in siz.yosiz..siz.ysiz {
            for x in siz.xosiz..siz.xsiz {
                for (c_idx, r) in (sub.cs..sub.ce).flat_map(|c| (sub.rs..sub.re).map(move |r| (c, r))) {
                    if precincts(c_idx, r) == 0 {
                        continue;
                    }
                    let (comp, of) = (&per_component[c_idx], &siz.components[c_idx]);
                    let prec = comp.resolutions[r].prec;
                    let level = comp.nl - r as u32;
                    // Whether a precinct starts at `v`, and its number.
                    let starts = |v: u32, first: u32, sub: u8, exp: u8, grid: i64| {
                        let step = u32::from(sub) << level;
                        let on = v.is_multiple_of(step << exp) || (v == first && !v.div_ceil(step).is_multiple_of(1 << exp));
                        on.then(|| (v.div_ceil(step) - grid as u32) >> exp)
                    };
                    let px = starts(x, siz.xosiz, of.xrsiz, prec.exp.ppx, prec.tl_prc_x);
                    let py = starts(y, siz.yosiz, of.yrsiz, prec.exp.ppy, prec.tl_prc_y);
                    let (Some(px), Some(py)) = (px, py) else { continue };
                    if px >= prec.pw || py >= prec.ph {
                        continue;
                    }
                    let precno = (py * prec.pw + px) as usize;
                    out.extend((sub.ls..sub.le).map(|layer| PacketAt { layer, c_idx, r, precno }));
                }
            }
        }
        match sub.prog {
            2 => out.sort_by_key(|p| p.r),
            3 => {}
            _ => out.sort_by_key(|p| p.c_idx),
        }
        out
    }

    /// The layers, components and resolutions are the header's word, so the
    /// walks turn by the packets there are.
    #[test]
    fn walks_pass_over_resolutions_without_packets() {
        let hollow = |nl: u32| {
            let at = ResolutionBox { trx0: 1, try0: 1, trx1: 1, try1: 2 };
            let resolutions = (0..=nl).map(|r| resolution(r, at, (15, 15), 0)).collect();
            ComponentState { ctb: ComponentTileBox { tcx0: 1, tcy0: 1, tcx1: 1, tcy1: 2 }, resolutions, nl, reversible: true }
        };
        let mut comps = vec![hollow(31), hollow(2), hollow(31)];
        assert_eq!(resolutions_with_packets(&comps), []);
        comps[1].resolutions[2] = resolution(2, sized(0, 0, 8, 8), (15, 15), 0);
        comps[2].resolutions[0] = resolution(0, sized(0, 0, 8, 8), (15, 15), 0);
        let with_packets = resolutions_with_packets(&comps);
        assert_eq!(with_packets, [(0, 2), (2, 1)]);
        // Two layers and then three, in every order: five packets in all.
        let siz = codestream::SizSegment {
            rsiz: 0,
            xsiz: 8,
            ysiz: 8,
            xosiz: 0,
            yosiz: 0,
            xtsiz: 8,
            ytsiz: 8,
            xtosiz: 0,
            ytosiz: 0,
            components: vec![codestream::SizComponent { ssiz: 7, xrsiz: 1, yrsiz: 1 }; 3],
        };
        for prog in 0..=4 {
            comps.iter_mut().flat_map(|c| &mut c.resolutions).for_each(|r| r.layers_read = 0);
            let mut walk = |cs, le| {
                let mut read = Vec::new();
                let sub = SubProg { rs: 0, re: 32, cs, ce: 3, ls: 0, le, prog };
                walk_sub(&sub, &with_packets, &mut comps, &siz, (0, 0), &mut Vec::new(), |_, at| {
                    read.push((at.c_idx, at.layer));
                    Ok(())
                })
                .unwrap();
                read.sort();
                read
            };
            assert_eq!(walk(2, 2), [(2, 0), (2, 1)], "order {prog}");
            assert_eq!(walk(2, 2), [], "order {prog}");
            assert_eq!(walk(0, 3), [(1, 0), (1, 1), (1, 2), (2, 2)], "order {prog}");
            assert_eq!(walk(0, 1), [], "order {prog}");
        }
    }
}
}
