// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Packet header parser (Annex B.10).
//!
//! A packet in a JPEG 2000 codestream carries a portion of one
//! precinct's coefficient data for one layer. Its header (bit-level,
//! 0xFF-stuffed) describes which code-blocks are included and how
//! much entropy-coded data each contributes; its body (byte-
//! aligned) is the concatenated MQ-coded byte streams.
//!
//! This module decodes packet headers into a structured
//! [`PacketHeader`] and tracks the cumulative state each precinct's
//! code-blocks carry across layers (inclusion tag tree, zero-bit-
//! plane tag tree, per-block Lblock and coding-pass count).

x86_v3_items! {
use crate::bit_reader::BitReader;
use crate::error::Result;
use crate::tag_tree::TagTree;

/// Per-code-block state that persists between layers within one precinct.
///
/// Tag-tree state is carried implicitly by the trees themselves; this struct
/// tracks the sample values the trees emit once a block is first included.
#[derive(Clone, Debug)]
pub struct CodeblockLayerState {
    /// `Some(n)` once the block has been included in a packet; the value is the
    /// zero-bit-plane count extracted from the tag tree.
    ///
    /// `None` means "not yet included".
    pub first_layer_included: Option<usize>,
    /// Number of zero bit-planes (from the second tag tree).
    ///
    /// Only valid when `first_layer_included.is_some()`.
    pub zero_bit_planes: u32,
    /// Per-block Lblock variable (Annex B.10.7), which starts at 3 and grows
    /// monotonically).
    pub lblock: u32,
    /// Cumulative count of coding passes decoded across all
    /// previous layers for this block.
    pub total_passes: u32,
    /// Index of the current segment being filled.
    ///
    /// Used with the LAZY / TERMALL code-block styles where the block's byte
    /// stream is split into multiple MQ / RAW segments with deterministic
    /// `maxpasses` limits.
    pub cur_seg: u32,
    /// Passes already filled in `cur_seg`.
    ///
    /// When this reaches the segment's `maxpasses`, the next pass starts a new
    /// segment.
    pub cur_seg_passes: u32,
}

impl Default for CodeblockLayerState {
    fn default() -> Self {
        Self {
            first_layer_included: None,
            zero_bit_planes: 0,
            lblock: 3,
            total_passes: 0,
            cur_seg: 0,
            cur_seg_passes: 0,
        }
    }
}

/// One segment-worth of contribution from a single packet for one code-block.
///
/// Most fixtures (no LAZY / TERMALL) emit exactly one of these per codeblock
/// per packet; styles that demand per-pass or MQ<->RAW segment boundaries emit
/// several.
#[derive(Clone, Debug)]
pub struct SegmentPart {
    /// How many new coding passes this part contributes (into a
    /// segment whose MQ / RAW identity is determined by
    /// `seg_index`).
    pub passes: u32,
    /// Length in bytes of this part's contribution within the
    /// packet body.
    pub byte_length: u32,
    /// Segment index within the codeblock (0 is the first segment).
    pub seg_index: u32,
    /// Does this part begin a NEW segment (first chunk of that
    /// segment's bytes, so Tier-1 must re-init the MQ or RAW coder
    /// here)? `false` means it continues a segment started by a
    /// previous packet (more bytes appended, still one MQ stream).
    pub starts_segment: bool,
    /// `true` if this part is coded with raw byte-aligned bits
    /// (LAZY bypass), `false` for MQ.
    pub is_raw: bool,
}

/// One packet header's contribution for a single code-block.
#[derive(Clone, Debug)]
pub struct CodeblockContribution {
    /// Index of the code-block within its subband (row-major in the
    /// subband's precinct partition).
    pub block_index: usize,
    /// Zero-bit-plane count, carried on the state struct but
    /// repeated here for callers that want a flat view.
    pub zero_bit_planes: u32,
    /// Per-segment byte and pass breakdown, always length 1 for the
    /// default code-block style, longer only when LAZY / TERMALL
    /// split passes across multiple MQ / RAW segments.
    pub parts: Vec<SegmentPart>,
}

impl CodeblockContribution {
    /// Total new passes contributed by this packet across all
    /// segments.
    pub fn total_new_passes(&self) -> u32 {
        self.parts.iter().map(|p| p.passes).sum()
    }

    /// Total byte length contributed by this packet across all
    /// segments.
    pub fn total_byte_length(&self) -> u32 {
        self.parts.iter().map(|p| p.byte_length).sum()
    }
}

/// One decoded packet header.
#[derive(Debug, Default)]
pub struct PacketHeader {
    /// Empty packets carry no code-block contributions.
    ///
    /// Spec encodes a leading 0-bit to indicate this.
    pub empty: bool,
    /// Per-subband (HL, LH, HH for res > 0; LL for res = 0) lists
    /// of contributions.
    pub subbands: Vec<Vec<CodeblockContribution>>,
}

/// Return the `maxpasses` limit for segment index `seg_idx` of a codeblock with
/// the given `cblksty`.
///
/// Per Annex D.5.
///
/// - TERMALL (0x04): every segment holds exactly one pass.
/// - LAZY (0x01): seg 0 holds 10 MQ passes (cleanup of MSB + 3
///   SP/MR/CU cycles); subsequent segments alternate 2 RAW passes
///   (sig-prop + mag-ref) with 1 MQ pass (cleanup).
/// - Neither: one segment holds all passes.
fn seg_maxpasses(seg_idx: u32, cblksty: u32) -> u32 {
    const TERMALL: u32 = 0x04;
    const LAZY: u32 = 0x01;
    const HT: u32 = 0x40;
    // HT code-blocks (Annex B.3): the cleanup pass terminates the first codeword
    // segment; the HT SigProp + MagRef passes form the refinement segment. This
    // covers the single-HT-set case with no placeholder passes (the common
    // shape); HT never combines with LAZY / TERMALL (Annex A.4).
    if cblksty & HT != 0 {
        return if seg_idx == 0 { 1 } else { 2 };
    }
    if cblksty & TERMALL != 0 {
        1
    } else if cblksty & LAZY != 0 {
        if seg_idx == 0 {
            10
        } else if seg_idx & 1 == 1 {
            2
        } else {
            1
        }
    } else {
        u32::MAX
    }
}

/// `true` when segment `seg_idx` is RAW-coded under the given `cblksty`.
///
/// Only LAZY bypass produces RAW segments; TERMALL / default styles are always
/// MQ.
fn seg_is_raw(seg_idx: u32, cblksty: u32) -> bool {
    const LAZY: u32 = 0x01;
    if cblksty & LAZY == 0 {
        return false;
    }
    // In LAZY mode, odd-indexed segments past seg 0 are RAW
    // (sigprop + magref). Seg 0 is always MQ.
    seg_idx > 0 && seg_idx & 1 == 1
}

/// Decode one included code-block's header contribution directly, updating
/// `cb` in place and invoking `emit_part` for each decoded [`SegmentPart`].
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn decode_block_header_in_place(
    br: &mut BitReader,
    cb: &mut CodeblockLayerState,
    inclusion_tree: &mut TagTree,
    zero_bp_tree: &mut TagTree,
    bx: u32,
    by: u32,
    layer: usize,
    cblksty: u32,
    mut emit_part: impl FnMut(SegmentPart),
) -> Result<()> {
    let was_included = cb.first_layer_included.is_some();
    let included = if was_included {
        br.read_bit()? == 1
    } else {
        inclusion_tree.decode(br, bx, by, (layer + 1) as u32)?
    };
    if !included {
        return Ok(());
    }
    if !was_included {
        let mut z: u32 = 0;
        loop {
            if zero_bp_tree.decode(br, bx, by, z + 1)? {
                break;
            }
            z += 1;
        }
        cb.zero_bit_planes = z;
        cb.first_layer_included = Some(layer);
    }
    let mut remaining_new = read_pass_count(br)?;
    cb.total_passes += remaining_new;
    if remaining_new == 0 {
        return Ok(());
    }
    while br.read_bit()? == 1 {
        cb.lblock += 1;
    }
    while remaining_new > 0 {
        let mut maxp = seg_maxpasses(cb.cur_seg, cblksty);
        if cb.cur_seg_passes >= maxp {
            cb.cur_seg += 1;
            cb.cur_seg_passes = 0;
            maxp = seg_maxpasses(cb.cur_seg, cblksty);
        }
        let can_fit = maxp.saturating_sub(cb.cur_seg_passes);
        let taken = remaining_new.min(can_fit);
        let nbits = cb.lblock + floor_log2(taken);
        if nbits > 32 {
            return Err(crate::error::DecodeError::OutOfRange(format!(
                "a code-block length field of {nbits} bits"
            )));
        }
        let byte_length = br.read_bits(nbits as u8)?;
        let starts_segment = cb.cur_seg_passes == 0;
        emit_part(SegmentPart {
            passes: taken,
            byte_length,
            seg_index: cb.cur_seg,
            starts_segment,
            is_raw: seg_is_raw(cb.cur_seg, cblksty),
        });
        cb.cur_seg_passes += taken;
        remaining_new -= taken;
    }
    Ok(())
}

/// Decode a packet header starting at the current bit position in `br`.
///
/// `subband_blocks` gives the number of code-blocks in each subband (indexed
/// 0..=2 for HL/LH/HH at res > 0, 0..=0 for LL).
///
/// `state[subband][block]` is the persistent per-block state, updated
/// in-place. `cblksty` comes from COD (or a COC override) and governs LAZY /
/// TERMALL per-segment byte splitting.
pub fn decode_packet_header(
    br: &mut BitReader,
    state: &mut [Vec<CodeblockLayerState>],
    inclusion_trees: &mut [TagTree],
    zero_bp_trees: &mut [TagTree],
    layer: usize,
    subband_grid: &[(u32, u32)],
    cblksty: u32,
) -> Result<PacketHeader> {
    let empty_flag = br.read_bit()?;
    if empty_flag == 0 {
        br.align_to_byte();
        return Ok(PacketHeader {
            empty: true,
            subbands: Vec::new(),
        });
    }

    let mut out = PacketHeader::default();
    for (sb, &(nx, ny)) in subband_grid.iter().enumerate() {
        let mut contribs: Vec<CodeblockContribution> = Vec::new();
        for by in 0..ny {
            for bx in 0..nx {
                let bidx = (by * nx + bx) as usize;
                let cb = &mut state[sb][bidx];
                let was_included = cb.first_layer_included.is_some();

                let included = if was_included {
                    // Single bit: is this block included in this
                    // packet?
                    br.read_bit()? == 1
                } else {
                    inclusion_trees[sb].decode(br, bx, by, (layer + 1) as u32)?
                };

                if !included {
                    continue;
                }

                // Newly-included: decode the zero-bit-plane tag
                // tree. We interrogate with increasing thresholds
                // until the tree reports "<= threshold".
                if !was_included {
                    let mut z: u32 = 0;
                    loop {
                        let got = zero_bp_trees[sb].decode(br, bx, by, z + 1)?;
                        if got {
                            break;
                        }
                        z += 1;
                    }
                    cb.zero_bit_planes = z;
                    cb.first_layer_included = Some(layer);
                }

                // Decode coding-pass count for this block within the
                // current packet (Annex B.10.6). Total across all
                // segments this packet contributes.
                let mut remaining_new = read_pass_count(br)?;
                cb.total_passes += remaining_new;

                // Decode segment byte lengths (Annex B.10.7). For
                // default style, one (passes, bytes) pair; for LAZY
                // / TERMALL, we may split across the codeblock's
                // segments based on per-segment maxpasses.
                let mut parts: Vec<SegmentPart> = Vec::new();
                if remaining_new == 0 {
                    // Pass count of zero - no length to read,
                    // nothing to append.
                } else {
                    // Lblock update precedes the first length-bits
                    // read of this contribution (Annex B.10.7).
                    while br.read_bit()? == 1 {
                        cb.lblock += 1;
                    }
                    while remaining_new > 0 {
                        let mut maxp = seg_maxpasses(cb.cur_seg, cblksty);
                        // Advance to the next segment if the current
                        // one was already filled by a previous packet
                        // (can happen when the prior packet ended
                        // exactly at the maxpasses boundary).
                        if cb.cur_seg_passes >= maxp {
                            cb.cur_seg += 1;
                            cb.cur_seg_passes = 0;
                            maxp = seg_maxpasses(cb.cur_seg, cblksty);
                        }
                        let can_fit = maxp.saturating_sub(cb.cur_seg_passes);
                        let taken = remaining_new.min(can_fit);
                        let nbits = cb.lblock + floor_log2(taken);
                        // A length of more than 32 bits is no segment of a
                        // code-block: the header has lost its place.
                        if nbits > 32 {
                            return Err(crate::error::DecodeError::OutOfRange(format!("a code-block length field of {nbits} bits")));
                        }
                        let byte_length = br.read_bits(nbits as u8)?;
                        let starts_segment = cb.cur_seg_passes == 0;
                        parts.push(SegmentPart {
                            passes: taken,
                            byte_length,
                            seg_index: cb.cur_seg,
                            starts_segment,
                            is_raw: seg_is_raw(cb.cur_seg, cblksty),
                        });
                        cb.cur_seg_passes += taken;
                        remaining_new -= taken;
                    }
                }

                contribs.push(CodeblockContribution {
                    block_index: bidx,
                    zero_bit_planes: cb.zero_bit_planes,
                    parts,
                });
            }
        }
        out.subbands.push(contribs);
    }
    br.align_to_byte();
    Ok(out)
}

/// Read the coding-pass count for an included block (Annex B.10.6).
///
/// The prefix layout runs as follows.
///   0                     -> 1 pass
///   10                    -> 2 passes
///   1100                  -> 3 passes
///   1101                  -> 4 passes
///   1110                  -> 5 passes
///   1111 xxxxx  (5 bits)  -> 6..36 passes  (6 + n, n != 31)
///   1111 11111 xxxxxxx    -> 37..164 passes (37 + n)
fn read_pass_count(br: &mut BitReader) -> Result<u32> {
    if br.read_bit()? == 0 {
        return Ok(1);
    }
    if br.read_bit()? == 0 {
        return Ok(2);
    }
    let two = br.read_bits(2)?;
    if two != 3 {
        return Ok(3 + two);
    }
    let five = br.read_bits(5)?;
    if five != 31 {
        return Ok(6 + five);
    }
    Ok(37 + br.read_bits(7)?)
}

fn floor_log2(v: u32) -> u32 {
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_count_prefixes() {
        // "0" -> 1 pass.
        {
            let b = [0b0_1111111];
            let mut br = BitReader::new(&b);
            assert_eq!(read_pass_count(&mut br).unwrap(), 1);
        }
        // "10" -> 2.
        {
            let b = [0b10_000000];
            let mut br = BitReader::new(&b);
            assert_eq!(read_pass_count(&mut br).unwrap(), 2);
        }
        // "1100" -> 3.
        {
            let b = [0b1100_0000];
            let mut br = BitReader::new(&b);
            assert_eq!(read_pass_count(&mut br).unwrap(), 3);
        }
        // "1101" -> 4.
        {
            let b = [0b1101_0000];
            let mut br = BitReader::new(&b);
            assert_eq!(read_pass_count(&mut br).unwrap(), 4);
        }
        // "1110" -> 5.
        {
            let b = [0b1110_0000];
            let mut br = BitReader::new(&b);
            assert_eq!(read_pass_count(&mut br).unwrap(), 5);
        }
        // "1111 00000" -> 6.
        {
            let b = [0b1111_0000, 0b0_0000000];
            let mut br = BitReader::new(&b);
            assert_eq!(read_pass_count(&mut br).unwrap(), 6);
        }
        // "1111 11110" -> 36 (n=30 -> 6+30=36).
        // Avoid 0xFF in the input since BitReader honours 0xFF
        // stuffing; use 0xFE + padding.
        {
            let b = [0b1111_1111, 0b0_0000000];
            let mut br = BitReader::new(&b);
            // With stuffing on 0xFF, bit 8 becomes 0 regardless of
            // the second byte's MSB, so five = "11110" = 30 -> 36.
            assert_eq!(read_pass_count(&mut br).unwrap(), 36);
        }
    }
}
}
