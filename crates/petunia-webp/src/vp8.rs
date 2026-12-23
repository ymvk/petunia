// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The lossy (VP8 key frame) decoder, after RFC 6386.
//!
//! A macroblock row's modes come from the first partition and its tokens
//! from the partition the row's number picks. Each macroblock is predicted in
//! three small planes from the pixels around it, all of which no filter has
//! touched yet: the bottom rows saved from the macroblock row above, and the
//! column of its left neighbour, still unfiltered in the row band it is
//! then copied into. Once the row is reconstructed the loop filter runs over
//! the band, which also holds the last rows of the row above (the filter
//! reaches up to three pixels into it); output rows whose pixels are final
//! are then upsampled and converted straight into the output. The decode
//! holds a few rows of the frame at a time, never the whole of it.
//!
//! Where the bitstream is damaged the decoder fails as the format's
//! reference decoder does: when a partition is read past its end, judged at
//! the end of the frame.

x86_v3_items! {
use crate::Target;
use crate::error::{Error, Result};
use crate::vp8_bool::BoolReader;
use crate::vp8_dsp as dsp;
use petunia_kernels::vp8::Edge;
use crate::vp8_tables::{AC_STEP, DC_STEP, KEY_FRAME_TOKEN_PROBS, SUBBLOCK_MODE_PROBS, TOKEN_UPDATE_ODDS};
use crate::vp8_yuv;

/// The band of each coefficient position, which picks its probabilities.
const BANDS: [usize; 16] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7];
/// Raster position of each coefficient in coding order.
const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
/// Coefficient tokens, numbered as RFC 6386 (section 13.2) numbers them:
/// magnitudes 0 to 4, then six categories of larger magnitudes, then the end
/// of the block.
const DCT_0: u8 = 0;
const DCT_1: u8 = 1;
const DCT_CAT1: u8 = 5;
const DCT_EOB: u8 = 11;

/// Token probabilities of one block type by coefficient position (its band's)
/// and context.
type PositionProbs = [[[u8; 11]; 3]; 16];

/// Block types, as the token probabilities are indexed.
const TYPE_Y_AFTER_Y2: usize = 0;
const TYPE_Y2: usize = 1;
const TYPE_CHROMA: usize = 2;
const TYPE_Y_WITH_DC: usize = 3;

/// A segment's dequantisation factors, DC then AC.
#[derive(Clone, Copy, Default)]
struct Quant {
    y: [i32; 2],
    y2: [i32; 2],
    uv: [i32; 2],
}

/// Which loop filter a frame uses.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LoopFilter {
    Off,
    Simple,
    Normal,
}

/// A macroblock's loop filter thresholds (RFC 6386, section 15.2): the edge
/// limits on macroblock edges and on the edges between subblocks, the
/// interior limit and the high-variance threshold.
#[derive(Clone, Copy)]
struct Strength {
    mb_edge: u8,
    sub_edge: u8,
    interior: u8,
    hev: u8,
}

/// How a macroblock's luma is predicted: as one 16x16 block, or as 16
/// subblocks of 4x4, each with its own mode, in raster order.
#[derive(Clone, Copy)]
enum Luma {
    Whole(u8),
    Split([u8; 16]),
}

/// A macroblock's modes, as the first partition gives them.
#[derive(Clone, Copy)]
struct Modes {
    segment: u8,
    skip: bool,
    luma: Luma,
    chroma: u8,
}

impl Default for Modes {
    fn default() -> Self {
        Modes { segment: 0, skip: false, luma: Luma::Whole(dsp::DC_PRED), chroma: dsp::DC_PRED }
    }
}

/// What sets a macroblock's loop filter strength: its segment's level, the
/// frame's delta for intra prediction and its further delta for subblock
/// prediction (both zero without deltas), and the sharpness.
#[derive(Clone, Copy)]
struct FilterLevels {
    segment: [i32; 4],
    intra: i32,
    split: i32,
    sharpness: i32,
}

impl FilterLevels {
    /// The thresholds for a macroblock of `segment`, split into subblocks or
    /// not; none where its level comes to zero.
    fn thresholds(&self, segment: u8, split: bool) -> Option<Strength> {
        let level = (self.segment[usize::from(segment)] + self.intra + if split { self.split } else { 0 }).clamp(0, 63);
        if level == 0 {
            return None;
        }
        let interior = match self.sharpness {
            0 => level,
            s => (level >> if s > 4 { 2 } else { 1 }).min(9 - s),
        }
        .max(1);
        Some(Strength {
            mb_edge: (2 * (level + 2) + interior) as u8,
            sub_edge: (2 * level + interior) as u8,
            interior: interior as u8,
            hev: match level {
                40.. => 2,
                15.. => 1,
                _ => 0,
            },
        })
    }
}

/// What the frame header sets for the whole frame.
struct Frame {
    /// By block type.
    probs: [PositionProbs; 4],
    quant: [Quant; 4],
    filter_levels: FilterLevels,
    filter: LoopFilter,
    segment_map: bool,
    segment_probs: [u8; 3],
    skip_prob: Option<u8>,
}

/// Decode a `VP8 ` frame of `width` by `height` into `out`.
pub(crate) fn decode(data: &[u8], width: usize, height: usize, out: Target<'_>) -> Result<()> {
    let tag = u32::from(data[0]) | u32::from(data[1]) << 8 | u32::from(data[2]) << 16;
    let first_size = (tag >> 5) as usize;
    let body = &data[10..];
    if first_size > body.len() {
        return Err(Error::Invalid("VP8 first partition size"));
    }
    let (first, rest) = body.split_at(first_size);
    let mut br = BoolReader::new(first);
    let (frame, parts) = header(&mut br, rest)?;
    let mut decoder = Decoder::new(width, height, frame);
    match out.channels {
        3 => decoder.run::<3>(&mut br, &parts, out.bytes, false)?,
        _ => decoder.run::<4>(&mut br, &parts, out.bytes, out.opaque)?,
    }
    if br.exhausted() {
        return Err(Error::Truncated("VP8 first partition"));
    }
    Ok(())
}

/// Read the frame header from the first partition, and split the token
/// partitions off `rest`.
fn header<'a>(br: &mut BoolReader<'_>, rest: &'a [u8]) -> Result<(Frame, Vec<&'a [u8]>)> {
    // Colour space and clamping type: the decoder clamps whatever they say.
    br.bit(128);
    br.bit(128);

    // Segments. Without fresh data a segment's values are absolute zeros.
    let mut absolute = true;
    let mut seg_quant = [0i32; 4];
    let mut seg_filter = [0i32; 4];
    let mut segment_map = false;
    let mut segment_probs = [255u8; 3];
    let segments = br.bit(128);
    if segments {
        segment_map = br.bit(128);
        if br.bit(128) {
            absolute = br.bit(128);
            for q in &mut seg_quant {
                *q = br.flagged_signed(7);
            }
            for f in &mut seg_filter {
                *f = br.flagged_signed(6);
            }
        }
        if segment_map {
            for p in &mut segment_probs {
                *p = if br.bit(128) { br.literal(8) as u8 } else { 255 };
            }
        }
    }

    // Loop filter.
    let simple = br.bit(128);
    let level = br.literal(6) as i32;
    let sharpness = br.literal(3) as i32;
    let mut intra_delta = 0;
    let mut split_delta = 0;
    let deltas = br.bit(128);
    if deltas && br.bit(128) {
        for i in 0..4 {
            if br.bit(128) {
                let d = br.signed_literal(6);
                if i == 0 {
                    intra_delta = d;
                }
            }
        }
        for i in 0..4 {
            if br.bit(128) {
                let d = br.signed_literal(6);
                if i == 0 {
                    split_delta = d;
                }
            }
        }
    }
    let filter = match (level, simple) {
        (0, _) => LoopFilter::Off,
        (_, true) => LoopFilter::Simple,
        _ => LoopFilter::Normal,
    };
    // A key frame is intra-coded, so the first reference delta applies to
    // every macroblock, and the first mode delta to subblock prediction.
    let filter_levels = FilterLevels {
        segment: std::array::from_fn(|s| if segments { seg_filter[s] + if absolute { 0 } else { level } } else { level }),
        intra: if deltas { intra_delta } else { 0 },
        split: if deltas { split_delta } else { 0 },
        sharpness,
    };

    let parts = partitions(br, rest)?;

    // Quantisers.
    let base = br.literal(7) as i32;
    let y_dc = br.flagged_signed(4);
    let y2_dc = br.flagged_signed(4);
    let y2_ac = br.flagged_signed(4);
    let uv_dc = br.flagged_signed(4);
    let uv_ac = br.flagged_signed(4);
    let mut quant = [Quant::default(); 4];
    for (s, q) in quant.iter_mut().enumerate() {
        let index = if segments { seg_quant[s] + if absolute { 0 } else { base } } else { base };
        let at = |delta: i32| (index + delta).clamp(0, 127) as usize;
        let dc = |delta: i32| i32::from(DC_STEP[at(delta)]);
        let ac = |delta: i32| i32::from(AC_STEP[at(delta)]);
        // The second-order and chroma factors adjusted as the format
        // requires.
        *q = Quant {
            y: [dc(y_dc), ac(0)],
            y2: [dc(y2_dc) * 2, (ac(y2_ac) * 155 / 100).max(8)],
            uv: [dc(uv_dc).min(132), ac(uv_ac)],
        };
    }

    // Whether the probabilities persist: one frame, so it does not matter.
    br.bit(128);
    let mut probs = KEY_FRAME_TOKEN_PROBS;
    for (t, per_type) in probs.iter_mut().enumerate() {
        for (b, per_band) in per_type.iter_mut().enumerate() {
            for (c, per_ctx) in per_band.iter_mut().enumerate() {
                for (p, prob) in per_ctx.iter_mut().enumerate() {
                    if br.bit(TOKEN_UPDATE_ODDS[t][b][c][p]) {
                        *prob = br.literal(8) as u8;
                    }
                }
            }
        }
    }
    let skip_prob = br.bit(128).then(|| br.literal(8) as u8);
    if br.exhausted() {
        return Err(Error::Truncated("VP8 frame header"));
    }
    // One copy of a band's probabilities for each position in the band: the
    // token loop indexes by position and never looks the band up.
    let mut by_position = [[[[0u8; 11]; 3]; 16]; 4];
    for (t, per_type) in by_position.iter_mut().enumerate() {
        for (n, at) in per_type.iter_mut().enumerate() {
            *at = probs[t][BANDS[n]];
        }
    }
    let frame = Frame { probs: by_position, quant, filter_levels, filter, segment_map, segment_probs, skip_prob };
    Ok((frame, parts))
}

/// Split the token partitions off `rest`, after reading their count.
fn partitions<'a>(br: &mut BoolReader<'_>, rest: &'a [u8]) -> Result<Vec<&'a [u8]>> {
    let count = 1usize << br.literal(2);
    let sizes = 3 * (count - 1);
    if rest.len() < sizes {
        return Err(Error::Truncated("VP8 partition sizes"));
    }
    let (table, mut data) = rest.split_at(sizes);
    let mut parts = Vec::with_capacity(count);
    for size in table.as_chunks::<3>().0 {
        let n = (usize::from(size[0]) | usize::from(size[1]) << 8 | usize::from(size[2]) << 16).min(data.len());
        let (part, tail) = data.split_at(n);
        parts.push(part);
        data = tail;
    }
    if data.is_empty() {
        return Err(Error::Truncated("VP8 last partition"));
    }
    parts.push(data);
    Ok(parts)
}

/// Read one token down the coefficient tree with the probabilities `p`.
/// After a zero token, which cannot end a block, the tree's end-of-block
/// branch is left out: `MAY_END` is false.
#[inline(always)]
fn read_token<const MAY_END: bool>(br: &mut BoolReader<'_>, p: &[u8; 11]) -> u8 {
    if MAY_END && !br.bit(p[0]) {
        return DCT_EOB;
    }
    if !br.bit(p[1]) {
        return DCT_0;
    }
    if !br.bit(p[2]) {
        return DCT_1;
    }
    if !br.bit(p[3]) {
        // 2, 3 or 4: the second decision only after a one.
        let more = br.value_bit(p[4]);
        return 2 + (more + br.value_bit_if(more != 0, p[5])) as u8;
    }
    // The categories, in pairs down the rest of the tree.
    if !br.bit(p[6]) {
        return DCT_CAT1 + u8::from(br.bit(p[7]));
    }
    if !br.bit(p[8]) {
        return DCT_CAT1 + 2 + u8::from(br.bit(p[9]));
    }
    DCT_CAT1 + 4 + u8::from(br.bit(p[10]))
}

/// A category's extra bits, the most significant first, with their
/// probabilities.
#[inline(always)]
fn extra_bits<const N: usize>(br: &mut BoolReader<'_>, probs: [u8; N]) -> i32 {
    probs.iter().fold(0, |v, &prob| 2 * v + br.value_bit(prob) as i32)
}

/// The magnitude a token stands for (RFC 6386, section 13.2): its own number
/// up to four, else its category's smallest magnitude plus the category's
/// extra bits.
#[inline(always)]
fn magnitude(br: &mut BoolReader<'_>, token: u8) -> i32 {
    if token < DCT_CAT1 {
        return i32::from(token);
    }
    match token {
        5 => 5 + extra_bits(br, [159]),
        6 => 7 + extra_bits(br, [165, 145]),
        7 => 11 + extra_bits(br, [173, 148, 140]),
        8 => 19 + extra_bits(br, [176, 155, 140, 135]),
        9 => 35 + extra_bits(br, [180, 157, 141, 134, 130]),
        _ => 67 + extra_bits(br, [254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129]),
    }
}

/// Decode a block's tokens into `coeffs` in raster order, each scaled by
/// `steps` (the DC's, then the rest's), from position `start` with neighbour
/// context `ctx`. Returns where the tokens stopped: the position of the
/// end-of-block token, or 16 when the block runs to its end.
#[inline(always)]
fn block_tokens(
    br: &mut BoolReader<'_>,
    coeffs: &mut [i16; 16],
    probs: &PositionProbs,
    steps: [i32; 2],
    start: usize,
    ctx: usize,
) -> usize {
    let mut n = start;
    let mut token = read_token::<true>(br, &probs[n][ctx]);
    loop {
        let next_ctx = match token {
            DCT_EOB => return n,
            DCT_0 => 0,
            _ => {
                let size = magnitude(br, token);
                // The sign goes into the dequantisation factor.
                let step = steps[usize::from(n > 0)];
                let factor = if br.negative() { -step } else { step };
                coeffs[ZIGZAG[n]] = (size * factor) as i16;
                // A one leaves context 1 for the next position, more leaves 2.
                if token == DCT_1 { 1 } else { 2 }
            }
        };
        n += 1;
        if n == 16 {
            return 16;
        }
        token = if token == DCT_0 {
            read_token::<false>(br, &probs[n][0])
        } else {
            read_token::<true>(br, &probs[n][next_ctx])
        };
    }
}

/// Where block `b` of a macroblock (16 luma, 4 U, 4 V, each in raster order)
/// keeps its non-zero flag among the eight along the top and the eight down
/// the left: luma columns and rows at 0-3, U at 4-5, V at 6-7.
const fn flag_slots(b: usize) -> (usize, usize) {
    if b < 16 {
        (b % 4, b / 4)
    } else {
        let (plane, k) = ((b - 16) / 4, (b - 16) % 4);
        (4 + 2 * plane + k % 2, 4 + 2 * plane + k / 2)
    }
}

/// What a macroblock's tokens hold.
#[derive(Clone, Copy, PartialEq)]
enum Tokens {
    /// None: the macroblock is skipped. `second_order` says whether it has a
    /// second-order block all the same, so that block's flag clears too.
    Skipped { second_order: bool },
    /// The 24 blocks, each luma block with its own DC (subblock prediction).
    OwnDc,
    /// A second-order block, whose transform gives the luma DCs, then the 24
    /// blocks.
    SecondOrder,
}

/// The bit of a side's flags that holds the second-order block's flag; the
/// bits below it hold the 24 blocks' flags where [`flag_slots`] puts them.
const SECOND_ORDER_BIT: usize = 8;

/// `flags` with bit `bit` set to `on`.
#[inline(always)]
fn with_bit(flags: u16, bit: usize, on: bool) -> u16 {
    flags & !(1 << bit) | u16::from(on) << bit
}

/// Decode a macroblock's tokens into `coeffs`, with the reader in locals
/// throughout, and set each block's kind and
/// flag. `above` and `left` hold the flags of the blocks beside the
/// macroblock, which give each block's context. A second-order block comes
/// first: its inverse transform lays the luma DCs out, and the luma blocks
/// start at their second position. Returns whether any block has
/// coefficients.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn residual_blocks(
    reader: &mut BoolReader<'_>,
    probs: &[PositionProbs; 4],
    quant: Quant,
    tokens: Tokens,
    coeffs: &mut [i16; 384],
    kinds: &mut [u8; 24],
    above: &mut u16,
    left: &mut u16,
) -> bool {
    if let Tokens::Skipped { second_order } = tokens {
        // Every flag the macroblock owns goes to zero.
        let owned = 0xff | u16::from(second_order) << SECOND_ORDER_BIT;
        *above &= !owned;
        *left &= !owned;
        *kinds = [RESIDUAL_NONE; 24];
        return false;
    }
    let (mut top, mut side) = (*above, *left);
    let (luma_start, luma_probs) = if tokens == Tokens::SecondOrder {
        let ctx = usize::from((top >> SECOND_ORDER_BIT) & 1) + usize::from((side >> SECOND_ORDER_BIT) & 1);
        let coded = second_order_block(reader, &probs[TYPE_Y2], quant.y2, ctx, coeffs);
        top = with_bit(top, SECOND_ORDER_BIT, coded);
        side = with_bit(side, SECOND_ORDER_BIT, coded);
        (1, &probs[TYPE_Y_AFTER_Y2])
    } else {
        (0, &probs[TYPE_Y_WITH_DC])
    };
    let mut r = *reader;
    let mut any = false;
    for b in 0..24 {
        let (from, block_probs, steps) =
            if b < 16 { (luma_start, luma_probs, quant.y) } else { (0, &probs[TYPE_CHROMA], quant.uv) };
        let (t, l) = flag_slots(b);
        let ctx = usize::from((top >> t) & 1) + usize::from((side >> l) & 1);
        let block: &mut [i16; 16] = (&mut coeffs[16 * b..16 * b + 16]).try_into().unwrap();
        let end = block_tokens(&mut r, block, block_probs, steps, from, ctx);
        top = with_bit(top, t, end > from);
        side = with_bit(side, l, end > from);
        let k = kind(end, block[0]);
        kinds[b] = k;
        any |= k != 0;
    }
    *above = top;
    *left = side;
    *reader = r;
    any
}

/// Decode a second-order block with the reader in locals, and lay its
/// inverse transform out as the luma blocks' DCs. Returns whether it holds
/// coefficients. Out of line, so the macroblock's token decoding inlines
/// the token loop once, for its 24 blocks.
#[inline(never)]
fn second_order_block(reader: &mut BoolReader<'_>, probs: &PositionProbs, steps: [i32; 2], ctx: usize, coeffs: &mut [i16; 384]) -> bool {
    let mut r = *reader;
    let mut dcs = [0i16; 16];
    let coded = block_tokens(&mut r, &mut dcs, probs, steps, 0, ctx) > 0;
    *reader = r;
    dsp::inverse_wht(&dcs, coeffs);
    coded
}

/// What a block's coefficients ask of reconstruction: nothing, a flat
/// offset from the DC alone, or the whole inverse transform.
const RESIDUAL_NONE: u8 = 0;
const RESIDUAL_DC: u8 = 1;
const RESIDUAL_FULL: u8 = 2;

#[inline(always)]
fn kind(end: usize, dc: i16) -> u8 {
    match (end > 1, dc != 0) {
        (true, _) => RESIDUAL_FULL,
        (false, true) => RESIDUAL_DC,
        (false, false) => RESIDUAL_NONE,
    }
}

/// The pixels around a macroblock that its prediction reads: for luma the
/// corner, the 16 above with the 4 above-right after them, and the 16 to the
/// left; for each chroma plane the corner, the 8 above and the 8 to the left.
struct Around {
    luma_corner: u8,
    luma_above: [u8; 20],
    luma_left: [u8; 16],
    chroma_corner: [u8; 2],
    chroma_above: [[u8; 8]; 2],
    chroma_left: [[u8; 8]; 2],
}

struct Decoder {
    width: usize,
    height: usize,
    mbw: usize,
    mbh: usize,
    frame: Frame,
    /// Luma rows at the bottom of a macroblock row that output holds back
    /// because filtering the next row still rewrites them, beyond the one row
    /// it holds back anyway to wait for the chroma row below: the normal
    /// filter rewrites three rows above an edge in every plane, and three
    /// chroma rows feed six luma rows; the simple filter rewrites one luma
    /// row, the one already waiting.
    held: usize,
    /// Luma rows the band keeps above a macroblock row: the held rows, the
    /// waiting row and the row above it, which shares its chroma row. That
    /// also covers the rows the next row's filter reads.
    band_above: usize,
    /// The next frame row to output.
    emitted: usize,
    /// The macroblock being reconstructed: 16x16 luma, then 8x8 U and V.
    luma: [u8; 256],
    chroma: [[u8; 64]; 2],
    /// The last pixels of the previous macroblock's row above (luma, U, V):
    /// the next macroblock's corner, kept before that row is overwritten.
    corners: [u8; 3],
    /// One macroblock's coefficients: 16 luma, 4 U and 4 V blocks.
    coeffs: [i16; 384],
    /// What each block's coefficients need (see [`kind`]).
    block_kinds: [u8; 24],
    /// The macroblock row's modes, parsed ahead of its tokens.
    modes: Vec<Modes>,
    /// Subblock modes along the bottom of the row above, four a macroblock.
    above_subblock_modes: Vec<u8>,
    /// Non-zero flags along the bottom of the row above, a macroblock's in
    /// one `u16`: its blocks' at the bits [`flag_slots`] gives and its
    /// second-order block's at [`SECOND_ORDER_BIT`].
    above_flags: Vec<u16>,
    /// The bottom row of each plane of the macroblock row above, unfiltered,
    /// for the row below to predict from.
    bottom_y: Vec<u8>,
    bottom_u: Vec<u8>,
    bottom_v: Vec<u8>,
    /// Each macroblock's filter thresholds for the current row, and whether
    /// its inner edges are filtered; none where nothing is.
    filters: Vec<Option<(Strength, bool)>>,
    /// The band: `band_above` rows (half as many for chroma), then a
    /// macroblock row.
    band_y: Vec<u8>,
    band_u: Vec<u8>,
    band_v: Vec<u8>,
    /// An output row's chroma, upsampled to full width, and the chroma
    /// columns blended down on the way.
    full_u: Vec<u8>,
    full_v: Vec<u8>,
    columns: Vec<u16>,
}

impl Decoder {
    fn new(width: usize, height: usize, frame: Frame) -> Self {
        let mbw = width.div_ceil(16);
        let mbh = height.div_ceil(16);
        // Rows the normal filter rewrites on each side of a macroblock edge.
        const NORMAL_REWRITES: usize = 3;
        let held = match frame.filter {
            LoopFilter::Normal => 2 * NORMAL_REWRITES,
            LoopFilter::Simple | LoopFilter::Off => 0,
        };
        let band_above = held + 2;
        Decoder {
            width,
            height,
            mbw,
            mbh,
            frame,
            held,
            band_above,
            emitted: 0,
            luma: [0; 256],
            chroma: [[0; 64]; 2],
            corners: [0; 3],
            coeffs: [0; 384],
            block_kinds: [0; 24],
            modes: vec![Modes::default(); mbw],
            above_subblock_modes: vec![dsp::B_DC_PRED; 4 * mbw],
            above_flags: vec![0; mbw],
            bottom_y: vec![0; 16 * mbw],
            bottom_u: vec![0; 8 * mbw],
            bottom_v: vec![0; 8 * mbw],
            filters: vec![None; mbw],
            band_y: vec![0; (band_above + 16) * 16 * mbw],
            band_u: vec![0; (band_above / 2 + 8) * 8 * mbw],
            band_v: vec![0; (band_above / 2 + 8) * 8 * mbw],
            full_u: vec![0; width],
            full_v: vec![0; width],
            columns: vec![0; width.div_ceil(2)],
        }
    }

    fn run<const N: usize>(
        &mut self,
        br: &mut BoolReader<'_>,
        parts: &[&[u8]],
        out: &mut [u8],
        opaque: bool,
    ) -> Result<()> {
        let mut readers: Vec<BoolReader<'_>> = parts.iter().map(|p| BoolReader::new(p)).collect();
        let mask = readers.len() - 1;
        let filtered = self.frame.filter != LoopFilter::Off;
        for mby in 0..self.mbh {
            self.parse_modes(br);
            let tokens = &mut readers[mby & mask];
            let mut left = 0u16;
            for mbx in 0..self.mbw {
                let nonzero = self.parse_tokens(tokens, mbx, &mut left);
                self.reconstruct(mbx, mby);
                if filtered {
                    let m = self.modes[mbx];
                    let split = matches!(m.luma, Luma::Split(_));
                    // Inner edges are filtered after subblock prediction or
                    // any coefficient.
                    self.filters[mbx] = self.frame.filter_levels.thresholds(m.segment, split).map(|st| (st, split || nonzero));
                }
            }
            if filtered {
                self.filter_row(mby);
            }
            self.emit::<N>(mby, out, opaque);
        }
        // Only the partitions some macroblock row read from count: row `y`
        // reads partition `y & mask`.
        if readers.iter().take(self.mbh.min(readers.len())).any(|r| r.exhausted()) {
            return Err(Error::Truncated("VP8 token partition"));
        }
        Ok(())
    }

    /// Read one macroblock row's modes from the first partition. A subblock's
    /// mode is read with probabilities its neighbours' modes select: inside
    /// the macroblock, the modes just read; along its top and left, the
    /// subblock modes kept from the macroblock above and the one to the left,
    /// which a whole-block mode fills with its subblock counterpart.
    fn parse_modes(&mut self, reader: &mut BoolReader<'_>) {
        // A copy of the reader in locals, written back once.
        let mut copy = *reader;
        let br = &mut copy;
        let mut left_edge = [dsp::B_DC_PRED; 4];
        for (mbx, m) in self.modes.iter_mut().enumerate() {
            m.segment = if self.frame.segment_map { read_tree(br, &SEGMENT_TREE, &self.frame.segment_probs) } else { 0 };
            m.skip = self.frame.skip_prob.is_some_and(|p| br.bit(p));
            let top_edge = &mut self.above_subblock_modes[4 * mbx..4 * mbx + 4];
            let mode = read_tree(br, &LUMA_MODE_TREE, &LUMA_MODE_PROBS);
            let sub = if mode == B_PRED {
                let mut sub = [dsp::B_DC_PRED; 16];
                for n in 0..16 {
                    let (r, c) = (n / 4, n % 4);
                    let above = if r == 0 { top_edge[c] } else { sub[n - 4] };
                    let left = if c == 0 { left_edge[r] } else { sub[n - 1] };
                    sub[n] = subblock_mode(br, &SUBBLOCK_MODE_PROBS[usize::from(above)][usize::from(left)]);
                }
                m.luma = Luma::Split(sub);
                sub
            } else {
                m.luma = Luma::Whole(mode);
                [dsp::AS_SUBBLOCK[usize::from(mode)]; 16]
            };
            top_edge.copy_from_slice(&sub[12..16]);
            left_edge = [sub[3], sub[7], sub[11], sub[15]];
            m.chroma = read_tree(br, &CHROMA_MODE_TREE, &CHROMA_MODE_PROBS);
        }
        *reader = copy;
    }

    /// Decode a macroblock's tokens into `coeffs`, keeping the non-zero
    /// contexts (`left` holds the flags down the left and the second-order
    /// flag), and return whether any block has coefficients.
    fn parse_tokens(&mut self, br: &mut BoolReader<'_>, mbx: usize, left: &mut u16) -> bool {
        let m = self.modes[mbx];
        let second_order = !matches!(m.luma, Luma::Split(_));
        self.coeffs = [0; 384];
        let tokens = match (m.skip, second_order) {
            (true, _) => Tokens::Skipped { second_order },
            (false, true) => Tokens::SecondOrder,
            (false, false) => Tokens::OwnDc,
        };
        let quant = self.frame.quant[usize::from(m.segment)];
        let above = &mut self.above_flags[mbx];
        residual_blocks(br, &self.frame.probs, quant, tokens, &mut self.coeffs, &mut self.block_kinds, above, left)
    }

    /// The pixels around macroblock `mbx`. Above the frame they are 127 and
    /// left of it 129, the corner taking 127 on the first row and 129 down
    /// the first column. Elsewhere the row above comes from the unfiltered
    /// bottom rows kept from the macroblock row above, with the next
    /// macroblock's first four pixels above-right (the last pixel four times
    /// at the right edge), and the column to the left from this row's
    /// previous macroblock, still unfiltered in the macroblock buffers.
    fn around(&self, mbx: usize, mby: usize) -> Around {
        const ABOVE_FRAME: u8 = 127;
        const LEFT_OF_FRAME: u8 = 129;
        let corner = |k: usize| match (mby, mbx) {
            (0, _) => ABOVE_FRAME,
            (_, 0) => LEFT_OF_FRAME,
            _ => self.corners[k],
        };
        let mut luma_above = [ABOVE_FRAME; 20];
        let mut chroma_above = [[ABOVE_FRAME; 8]; 2];
        if mby > 0 {
            let row = &self.bottom_y[16 * mbx..];
            luma_above[..16].copy_from_slice(&row[..16]);
            luma_above[16..].copy_from_slice(&if mbx + 1 < self.mbw { [row[16], row[17], row[18], row[19]] } else { [row[15]; 4] });
            chroma_above[0].copy_from_slice(&self.bottom_u[8 * mbx..8 * mbx + 8]);
            chroma_above[1].copy_from_slice(&self.bottom_v[8 * mbx..8 * mbx + 8]);
        }
        // The column to the left is the previous macroblock's last, still
        // unfiltered in the macroblock's own buffers.
        let (luma_left, chroma_left) = if mbx == 0 {
            ([LEFT_OF_FRAME; 16], [[LEFT_OF_FRAME; 8]; 2])
        } else {
            (
                std::array::from_fn(|r| self.luma[16 * r + 15]),
                std::array::from_fn(|k| std::array::from_fn(|r| self.chroma[k][8 * r + 7])),
            )
        };
        Around { luma_corner: corner(0), luma_above, luma_left, chroma_corner: [corner(1), corner(2)], chroma_above, chroma_left }
    }

    /// Predict and reconstruct macroblock `mbx`, keep its bottom rows for
    /// the row below and copy it into the band.
    fn reconstruct(&mut self, mbx: usize, mby: usize) {
        let around = self.around(mbx, mby);
        let m = self.modes[mbx];
        let (top, left) = (mby > 0, mbx > 0);
        let y = &mut self.luma;
        match m.luma {
            Luma::Split(modes) => {
                // The pixels above the subblock row being predicted: the
                // corner, sixteen across, then the macroblock's own four
                // above-right, which every row's last subblock reads.
                let mut line = [0u8; 21];
                line[0] = around.luma_corner;
                line[1..].copy_from_slice(&around.luma_above);
                for r in 0..4 {
                    for c in 0..4 {
                        let n = 4 * r + c;
                        let at = 64 * r + 4 * c;
                        let side = |k: usize| if c == 0 { around.luma_left[4 * r + k] } else { y[at + 16 * k - 1] };
                        let mut edge = [0u8; 14];
                        edge[..4].copy_from_slice(&[side(3), side(2), side(1), side(0)]);
                        edge[4..13].copy_from_slice(&line[4 * c..4 * c + 9]);
                        edge[13] = edge[12];
                        dsp::predict_subblock(&edge, y, at, 16, modes[n]);
                        add_residual(self.block_kinds[n], &self.coeffs[16 * n..16 * n + 16], y, at, 16);
                    }
                    // The next row reads this one's bottom pixels, its corner
                    // from the column to the left.
                    line[0] = around.luma_left[4 * r + 3];
                    line[1..17].copy_from_slice(&y[64 * r + 48..64 * r + 64]);
                }
            }
            Luma::Whole(mode) => {
                let above: &[u8; 16] = around.luma_above[..16].try_into().unwrap();
                dsp::predict_luma(y, above, &around.luma_left, around.luma_corner, mode, top, left);
                for n in 0..16 {
                    let at = 64 * (n / 4) + 4 * (n % 4);
                    add_residual(self.block_kinds[n], &self.coeffs[16 * n..16 * n + 16], y, at, 16);
                }
            }
        }
        for (k, plane) in self.chroma.iter_mut().enumerate() {
            dsp::predict_chroma(plane, &around.chroma_above[k], &around.chroma_left[k], around.chroma_corner[k], m.chroma, top, left);
            for b in 0..4 {
                let n = 16 + 4 * k + b;
                add_residual(self.block_kinds[n], &self.coeffs[16 * n..16 * n + 16], plane, 32 * (b / 2) + 4 * (b % 2), 8);
            }
        }
        // The next macroblock's corners come from this one's row above.
        self.corners = [self.bottom_y[16 * mbx + 15], self.bottom_u[8 * mbx + 7], self.bottom_v[8 * mbx + 7]];
        self.bottom_y[16 * mbx..16 * mbx + 16].copy_from_slice(&self.luma[240..256]);
        self.bottom_u[8 * mbx..8 * mbx + 8].copy_from_slice(&self.chroma[0][56..64]);
        self.bottom_v[8 * mbx..8 * mbx + 8].copy_from_slice(&self.chroma[1][56..64]);
        let (ys, uvs) = (16 * self.mbw, 8 * self.mbw);
        for r in 0..16 {
            self.band_y[(self.band_above + r) * ys + 16 * mbx..][..16].copy_from_slice(&self.luma[16 * r..16 * r + 16]);
        }
        let half = self.band_above / 2;
        for r in 0..8 {
            let at = (half + r) * uvs + 8 * mbx;
            self.band_u[at..at + 8].copy_from_slice(&self.chroma[0][8 * r..8 * r + 8]);
            self.band_v[at..at + 8].copy_from_slice(&self.chroma[1][8 * r..8 * r + 8]);
        }
    }

    /// Run the loop filter over the macroblock row in the band.
    #[inline(never)]
    fn filter_row(&mut self, mby: usize) {
        use petunia_kernels::vp8::{Limits, filter_horizontal, filter_horizontal_pair, filter_vertical, filter_vertical_pair};
        let ys = 16 * self.mbw;
        let uvs = 8 * self.mbw;
        let simple = self.frame.filter == LoopFilter::Simple;
        let (mb_edge, sub_edge) = if simple { (Edge::Simple, Edge::Simple) } else { (Edge::Macroblock, Edge::Subblock) };
        let (yc, uc, vc) = (&mut self.band_y, &mut self.band_u, &mut self.band_v);
        for mbx in 0..self.mbw {
            let Some((st, inner)) = self.filters[mbx] else {
                continue;
            };
            let y = self.band_above * ys + 16 * mbx;
            let uv = self.band_above / 2 * uvs + 8 * mbx;
            // Edge 0 is the macroblock's own; 4, 8 and 12 lie between subblocks.
            let limits = |k: usize| Limits {
                edge: if k == 0 { st.mb_edge } else { st.sub_edge },
                interior: st.interior,
                hev: st.hev,
            };
            // Vertical edges, left to right.
            for (k, edge) in [(0usize, mb_edge), (4, sub_edge), (8, sub_edge), (12, sub_edge)] {
                if (k == 0 && mbx == 0) || (k > 0 && !inner) {
                    continue;
                }
                filter_vertical(yc, y + k, ys, edge, limits(k));
                if !simple && k < 8 {
                    filter_vertical_pair(uc, vc, uv + k, uvs, edge, limits(k));
                }
            }
            // Horizontal edges, top to bottom.
            for (k, edge) in [(0usize, mb_edge), (4, sub_edge), (8, sub_edge), (12, sub_edge)] {
                if (k == 0 && mby == 0) || (k > 0 && !inner) {
                    continue;
                }
                filter_horizontal(yc, y + k * ys, ys, edge, limits(k));
                if !simple && k < 8 {
                    filter_horizontal_pair(uc, vc, uv + k * uvs, uvs, edge, limits(k));
                }
            }
        }
    }

    /// Convert the frame rows whose pixels are final into `out`, then move
    /// the rows the next macroblock row still needs to the top of the band.
    ///
    /// A row is final once the loop filter is done with it: every row after
    /// the last macroblock row, else those above the rows the next
    /// row's filtering still changes. Each output row blends the chroma row
    /// nearest it with the next nearest, below it for an odd row and above it
    /// for an even one, clamped to the image; so the last final row, which is
    /// odd, waits for the next batch, when the chroma row below is final too.
    fn emit<const N: usize>(&mut self, mby: usize, out: &mut [u8], opaque: bool) {
        let last = mby + 1 == self.mbh;
        let first = self.emitted;
        let stop = if last { self.height } else { 16 * (mby + 1) - self.held - 1 };
        self.emitted = stop;
        let (w, uvw) = (self.width, self.width.div_ceil(2));
        let (ys, uvs) = (16 * self.mbw, 8 * self.mbw);
        let chroma_rows = self.height.div_ceil(2);
        // Frame row r sits in band row r + kept - 16 mby, chroma row c in
        // band row c + kept / 2 - 8 mby: the first macroblock row's band
        // starts above the frame.
        fn line(band: &[u8], row: usize, stride: usize, len: usize) -> &[u8] {
            &band[row * stride..][..len]
        }
        let (kept, half) = (self.band_above, self.band_above / 2);
        let (yc, uc, vc) = (&self.band_y, &self.band_u, &self.band_v);
        let (full_u, full_v, columns) = (&mut self.full_u, &mut self.full_v, &mut self.columns);
        let stride = w * N;
        for r in first..stop {
            let near = r / 2;
            let far = if r % 2 == 1 { (near + 1).min(chroma_rows - 1) } else { near.saturating_sub(1) };
            let (near, far) = (near + half - 8 * mby, far + half - 8 * mby);
            vp8_yuv::upsample(line(uc, near, uvs, uvw), line(uc, far, uvs, uvw), columns, full_u);
            vp8_yuv::upsample(line(vc, near, uvs, uvw), line(vc, far, uvs, uvw), columns, full_v);
            let y = line(yc, r + kept - 16 * mby, ys, w);
            let line = &mut out[r * stride..][..stride];
            if N == 3 {
                petunia_kernels::vp8::yuv_to_rgb(y, full_u, full_v, line);
            } else {
                petunia_kernels::vp8::yuv_to_rgba(y, full_u, full_v, line, opaque);
            }
        }
        if !last {
            // The rows still to be filtered or emitted move to the top.
            self.band_y.copy_within(16 * ys..(16 + kept) * ys, 0);
            self.band_u.copy_within(8 * uvs..(8 + half) * uvs, 0);
            self.band_v.copy_within(8 * uvs..(8 + half) * uvs, 0);
        }
    }
}

/// Add a block's residual as its kind needs.
#[inline]
fn add_residual(kind: u8, coeffs: &[i16], out: &mut [u8], at: usize, stride: usize) {
    match kind {
        RESIDUAL_FULL => petunia_kernels::vp8::idct_add(coeffs.try_into().unwrap(), out, at, stride),
        RESIDUAL_DC => dsp::dc_add(coeffs[0], out, at, stride),
        _ => {}
    }
}

/// Read a value coded with a tree laid out as RFC 6386 (section 8.1) lays
/// trees out: pairs of entries, the first taken on a zero, each either the
/// index of the next pair or, as a leaf, the negated value; `probs` holds
/// one probability a pair.
#[inline(always)]
fn read_tree(br: &mut BoolReader<'_>, tree: &[i8], probs: &[u8]) -> u8 {
    let mut at = 0usize;
    loop {
        match tree[at + usize::from(br.bit(probs[at / 2]))] {
            leaf if leaf <= 0 => return (-leaf) as u8,
            next => at = next as usize,
        }
    }
}

/// Subblock prediction, as the key-frame luma mode tree's fifth leaf.
const B_PRED: u8 = 4;
/// The key-frame trees and fixed probabilities of the luma mode, chroma mode
/// and segment (RFC 6386, sections 11.2 and 9.3).
const LUMA_MODE_TREE: [i8; 8] = [-(B_PRED as i8), 2, 4, 6, -(dsp::DC_PRED as i8), -(dsp::V_PRED as i8), -(dsp::H_PRED as i8), -(dsp::TM_PRED as i8)];
const LUMA_MODE_PROBS: [u8; 4] = [145, 156, 163, 128];
const CHROMA_MODE_TREE: [i8; 6] = [-(dsp::DC_PRED as i8), 2, -(dsp::V_PRED as i8), 4, -(dsp::H_PRED as i8), -(dsp::TM_PRED as i8)];
const CHROMA_MODE_PROBS: [u8; 3] = [142, 114, 183];
const SEGMENT_TREE: [i8; 6] = [2, 4, 0, -1, -2, -3];

/// Read a subblock mode with the probabilities its neighbours select.
#[inline]
fn subblock_mode(br: &mut BoolReader<'_>, p: &[u8; 9]) -> u8 {
    if !br.bit(p[0]) {
        return dsp::B_DC_PRED;
    }
    if !br.bit(p[1]) {
        return dsp::B_TM_PRED;
    }
    if !br.bit(p[2]) {
        return dsp::B_VE_PRED;
    }
    if !br.bit(p[3]) {
        if !br.bit(p[4]) {
            return dsp::B_HE_PRED;
        }
        return if !br.bit(p[5]) { dsp::B_RD_PRED } else { dsp::B_VR_PRED };
    }
    if !br.bit(p[6]) {
        return dsp::B_LD_PRED;
    }
    if !br.bit(p[7]) {
        return dsp::B_VL_PRED;
    }
    if !br.bit(p[8]) { dsp::B_HD_PRED } else { dsp::B_HU_PRED }
}
}
