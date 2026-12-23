// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! EBCOT Tier-1 entropy decoder (Annex D).
//!
//! A code-block's entropy-coded byte stream is fed to the MQ
//! arithmetic decoder which emits binary symbols conditioned on
//! contexts. Each bit-plane of the code-block is traversed in three
//! coding passes.
//!
//! 1. Significance propagation (SP). Samples not yet significant
//!    whose 8-neighbourhood contains a significant sample are coded
//!    using a Zero-Coding (ZC) context; a 1-bit triggers sign coding.
//! 2. Magnitude refinement (MR). Samples already significant
//!    from a previous bit-plane emit one refinement bit using one of
//!    three MR contexts.
//! 3. Cleanup (CU). All remaining not-yet-coded samples in the
//!    bit-plane. Four-sample vertical columns with no significant
//!    neighbours use run-length coding; everything else falls back to
//!    ZC + SC.
//!
//! The number of coding passes transmitted for a block comes from the packet
//! header (`new_passes` accumulated
//! across layers). The very first pass is always Cleanup of the
//! top-most non-zero bit-plane. From there the cycle is SP -> MR ->
//! CU repeated per successive bit-plane.
//!
//! Output is a grid of signed i32 magnitudes in sign-magnitude form. The
//! absolute value sits in the low bits, and negativity is carried by negating
//! the magnitude on emit.

x86_v3_items! {
use crate::error::Result;
use crate::mq::MqDecoder;

/// Subband orientation, which selects the ZC context table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Subband {
    /// LL (residual), also used for LH (vertically high-pass).
    LL,
    /// LH uses the same ZC table as LL.
    LH,
    /// HL, whose ZC table is row/column swapped relative to LL and LH.
    HL,
    /// HH, which weights the diagonal neighbours.
    HH,
}

impl Subband {
    /// Map the subband to the orientation class used by the ZC
    /// lookup, where 0 is LL and LH, 1 is HL, and 2 is HH.
    fn zc_class(self) -> usize {
        match self {
            Subband::LL | Subband::LH => 0,
            Subband::HL => 1,
            Subband::HH => 2,
        }
    }
}

// MQ context indices - matches `MqDecoder::init_contexts_default`.
// ZC occupies 0..9, SC 9..14, MR 14..17, RL = 17, UNI = 18.
const CX_ZC_BASE: usize = 0;
const CX_SC_BASE: usize = 9;
const CX_MR_BASE: usize = 14;
const CX_RL: usize = 17;
const CX_UNI: usize = 18;

const fn clamp11(v: i32) -> i32 {
    if v < -1 { -1 } else if v > 1 { 1 } else { v }
}

const fn sc_ctx(hs: i32, vs: i32) -> (u8, u8) {
    // Table D-4 transcription.
    match (hs, vs) {
        (1, 1) => (4, 0),
        (1, 0) => (3, 0),
        (1, -1) => (2, 0),
        (0, 1) => (1, 0),
        (0, 0) => (0, 0),
        (0, -1) => (1, 1),
        (-1, 1) => (2, 1),
        (-1, 0) => (3, 1),
        (-1, -1) => (4, 1),
        _ => (0, 0),
    }
}

const fn zc_ctx(class: usize, h: u32, v: u32, d: u32) -> u8 {
    match class {
        // LL / LH: horizontal-dominated.
        0 => {
            if h >= 2 { 8 }
            else if h == 1 && v >= 1 { 7 }
            else if h == 1 && d >= 1 { 6 }
            else if h == 1 { 5 }
            else if v >= 2 { 4 }
            else if v == 1 { 3 }
            else if d >= 2 { 2 }
            else if d == 1 { 1 }
            else { 0 }
        }
        // HL: vertical-dominated (h<->v swapped).
        1 => {
            if v >= 2 { 8 }
            else if v == 1 && h >= 1 { 7 }
            else if v == 1 && d >= 1 { 6 }
            else if v == 1 { 5 }
            else if h >= 2 { 4 }
            else if h == 1 { 3 }
            else if d >= 2 { 2 }
            else if d == 1 { 1 }
            else { 0 }
        }
        // HH: diagonal-weighted (hv = h + v).
        _ => {
            let hv = h + v;
            if d >= 3 { 8 }
            else if d == 2 && hv >= 1 { 7 }
            else if d == 2 { 6 }
            else if d == 1 && hv >= 2 { 5 }
            else if d == 1 && hv == 1 { 4 }
            else if d == 1 { 3 }
            else if hv >= 2 { 2 }
            else if hv == 1 { 1 }
            else { 0 }
        }
    }
}

/// Output of the Tier-1 decoder for one code-block.
#[derive(Debug, Clone)]
pub struct CodeblockOutput {
    /// Row-major sample grid, length `width * height`.
    pub coeffs: Vec<i32>,
    pub width: usize,
    pub height: usize,
    /// The bit-plane and type of the last coding pass run (0 significance
    /// propagation, 1 refinement, 2 cleanup), or `None` when no pass ran.
    /// [`reconstruct`] needs it to know how far each magnitude was decoded.
    pub last_pass: Option<(u32, u32)>,
}

/// Place each decoded coefficient of a block at the middle of the interval
/// its decoded bit-planes leave open (ISO/IEC 15444-1 E.1.1.2), after undoing
/// a MAXSHIFT region-of-interest scale (Annex H).
///
/// A block whose last pass ran on bit-plane `p` knows each nonzero magnitude
/// `m` down to `p`, so the true magnitude lies in `[m, m + 2^p)`, whose middle
/// is `m + 2^(p-1)`. When that last pass was significance propagation, the
/// magnitudes already significant before plane `p` were not refined on it and
/// are known only down to `p + 1`. A magnitude of at least `2^roishift` was
/// boosted for the region of interest, so it is shifted down first, and so are
/// its known planes.
///
/// With `half_steps` the result is counted in half quantiser steps, `2m +
/// 2^p`, so even a magnitude decoded to its last plane (`p = 0`) sits at its
/// middle, as the irreversible path wants. Otherwise it stays in whole steps,
/// `m + 2^(p-1)`, and a magnitude decoded to its last plane is exact, as a
/// reversible transform needs. `coeffs` carry the sign, and zeros stay zero.
pub fn reconstruct(coeffs: &mut [i32], last_pass: Option<(u32, u32)>, roishift: u32, half_steps: bool) {
    let Some((plane, passtype)) = last_pass else {
        return;
    };
    let refined = passtype != 0;
    if roishift > 0 {
        for v in coeffs.iter_mut() {
            if *v == 0 {
                continue;
            }
            let mut m = v.unsigned_abs();
            let mut p = if refined || m < (2u32 << plane) { plane } else { plane + 1 };
            if m >= 1u32 << roishift {
                m >>= roishift;
                p = p.saturating_sub(roishift);
            }
            let out = if half_steps { (m << 1) + (1u32 << p) } else { m + ((1u32 << p) >> 1) };
            *v = if *v < 0 { -(out as i32) } else { out as i32 };
        }
        return;
    }
    let mid = Middle::new(plane, passtype);
    if half_steps {
        for v in coeffs.iter_mut() {
            let sign = *v >> 31;
            *v = (mid.half_steps(v.unsigned_abs()) as i32 ^ sign) - sign;
        }
    } else if !mid.exact() {
        for v in coeffs.iter_mut() {
            let sign = *v >> 31;
            *v = (mid.whole_steps(v.unsigned_abs()) as i32 ^ sign) - sign;
        }
    }
}

/// The open interval each magnitude of a block is left with, for a block whose
/// last pass ran on `plane` (see [`reconstruct`]), worked out without a branch
/// so the loops that use it vectorise.
#[derive(Clone, Copy)]
struct Middle {
    plane: u32,
    /// A magnitude at least this large was significant before the last plane
    /// and, when that plane's last pass was significance propagation, was not
    /// refined on it.
    wide: u32,
}

impl Middle {
    fn new(plane: u32, passtype: u32) -> Self {
        Middle { plane, wide: if passtype != 0 { u32::MAX } else { 2u32 << plane } }
    }

    /// The width of `m`'s open interval, or 0 for a zero magnitude.
    fn width(self, m: u32) -> u32 {
        (u32::from(m != 0) << self.plane) << u32::from(m >= self.wide)
    }

    fn half_steps(self, m: u32) -> u32 {
        (m << 1) + self.width(m)
    }

    fn whole_steps(self, m: u32) -> u32 {
        m + (self.width(m) >> 1)
    }

    /// Every magnitude is known to plane 0, so whole steps leave it unchanged.
    /// That is the lossless case.
    fn exact(self) -> bool {
        self.plane == 0 && self.wide == u32::MAX
    }
}

/// [`decode_codeblock_segmented_with_scratch`], with the coefficients at the
/// middle of their decoded intervals as [`reconstruct`] places them, written
/// in the same pass that emits them.
#[allow(clippy::too_many_arguments)]
#[multiversion::multiversion(targets("x86_64+avx2+bmi1+bmi2+lzcnt+popcnt"))]
pub fn decode_codeblock_reconstructed(
    segments: &[SegmentIn],
    width: usize,
    height: usize,
    subband: Subband,
    max_bit_planes: u32,
    cblksty: u32,
    roishift: u32,
    half_steps: bool,
    scratch: &mut TileScratch,
) -> Result<Vec<i32>> {
    let mut dec = StripeDecoder::new_from_scratch(&[], width, height, subband, cblksty, scratch);
    let last_pass = dec.run_segments(segments, max_bit_planes)?;
    let mid = match last_pass {
        Some((plane, passtype)) if roishift == 0 => Middle::new(plane, passtype),
        _ => {
            let mut coeffs = dec.emit_returning_scratch(scratch);
            reconstruct(&mut coeffs, last_pass, roishift, half_steps);
            return Ok(coeffs);
        }
    };
    Ok(if half_steps {
        dec.emit_with(scratch, |m| mid.half_steps(m))
    } else if mid.exact() {
        dec.emit_returning_scratch(scratch)
    } else {
        dec.emit_with(scratch, |m| mid.whole_steps(m))
    })
}

/// [`decode_codeblock_reconstructed`], emitting nonzero samples directly into
/// the zeroed subband buffer `band_out` at `(bx0, by0)` (row stride `band_w`)
/// without allocating a per-code-block `Vec<i32>` or copying zero samples.
#[allow(clippy::too_many_arguments)]
#[multiversion::multiversion(targets("x86_64+avx2+bmi1+bmi2+lzcnt+popcnt"))]
pub(crate) fn decode_codeblock_into_band(
    segments: &[SegmentIn],
    width: usize,
    height: usize,
    subband: Subband,
    max_bit_planes: u32,
    cblksty: u32,
    roishift: u32,
    half_steps: bool,
    scratch: &mut TileScratch,
    band_out: &mut [i32],
    band_w: usize,
    bx0: usize,
    by0: usize,
) -> Result<()> {
    let mut dec = StripeDecoder::new_from_scratch(&[], width, height, subband, cblksty, scratch);
    let last_pass = dec.run_segments(segments, max_bit_planes)?;
    let Some((plane, passtype)) = last_pass else {
        dec.return_scratch(scratch);
        return Ok(());
    };
    if roishift > 0 {
        let refined = passtype != 0;
        let roi_thresh = 1u32 << roishift;
        dec.emit_into_band(scratch, band_out, band_w, bx0, by0, |mut m| {
            if m == 0 {
                return 0;
            }
            let mut p = if refined || m < (2u32 << plane) { plane } else { plane + 1 };
            if m >= roi_thresh {
                m >>= roishift;
                p = p.saturating_sub(roishift);
            }
            if half_steps {
                (m << 1) + (1u32 << p)
            } else {
                m + ((1u32 << p) >> 1)
            }
        });
        return Ok(());
    }
    let mid = Middle::new(plane, passtype);
    if half_steps {
        dec.emit_into_band(scratch, band_out, band_w, bx0, by0, |m| mid.half_steps(m));
    } else if mid.exact() {
        dec.emit_into_band(scratch, band_out, band_w, bx0, by0, |m| m);
    } else {
        dec.emit_into_band(scratch, band_out, band_w, bx0, by0, |m| mid.whole_steps(m));
    }
    Ok(())
}

/// Code-block style bits from `COD.code_block_style`.
pub const CBLKSTY_LAZY: u32 = 0x01;     // arithmetic bypass
pub const CBLKSTY_RESET: u32 = 0x02;    // reset MQ contexts between passes
pub const CBLKSTY_TERMALL: u32 = 0x04;  // new segment per pass
pub const CBLKSTY_VSC: u32 = 0x08;      // vertical-causal context
pub const CBLKSTY_PTERM: u32 = 0x10;    // predictable termination
pub const CBLKSTY_SEGSYM: u32 = 0x20;   // segmentation symbols after each CU

/// Decode one code-block.
///
/// - `data` is the MQ-coded byte stream for the block, the concatenation of
///   all coding passes included in the packets that contributed to
///   this block).
/// - `width` and `height` are dimensions in samples, at most 64 x 64.
/// - `subband` is the orientation class for ZC context selection.
/// - `total_passes` is the number of coding passes transmitted.
/// - `max_bit_planes` - `Mb - 1 - zero_bit_planes` where `Mb` is
///   the number of guard + magnitude bits for this subband (see
///   Annex A.6.1). Callers typically supply `Mb - 1` minus the zero
///   bit-planes derived from packet headers.
pub fn decode_codeblock(
    data: &[u8],
    width: usize,
    height: usize,
    subband: Subband,
    total_passes: u32,
    max_bit_planes: u32,
) -> Result<CodeblockOutput> {
    decode_codeblock_with_style(data, width, height, subband, total_passes, max_bit_planes, 0)
}

pub fn decode_codeblock_with_style(
    data: &[u8],
    width: usize,
    height: usize,
    subband: Subband,
    total_passes: u32,
    max_bit_planes: u32,
    cblksty: u32,
) -> Result<CodeblockOutput> {
    let mut scratch = TileScratch::new();
    let mut dec = StripeDecoder::new_from_scratch(
        data, width, height, subband, cblksty, &mut scratch,
    );
    let last_pass = dec.run(total_passes, max_bit_planes)?;
    Ok(CodeblockOutput {
        coeffs: dec.emit_returning_scratch(&mut scratch),
        width,
        height,
        last_pass,
    })
}

/// One input segment for `decode_codeblock_segmented`.
///
/// The decoder reinitialises its MQ or RAW state machine at each segment
/// boundary; sample state and magnitudes carry across segments.
pub struct SegmentIn<'a> {
    pub bytes: &'a [u8],
    pub passes: u32,
    pub is_raw: bool,
}

/// Decode a codeblock whose byte stream has been pre-split into segments
/// (needed for LAZY / TERMALL / PTERM code-block styles where each segment uses
/// its own terminated MQ / RAW stream).
///
/// For default style, callers can instead call the simpler
/// `decode_codeblock_with_style`. It allocates its own scratch, so a
/// performance-sensitive caller should use
/// `decode_codeblock_segmented_with_scratch` to reuse buffers across blocks.
pub fn decode_codeblock_segmented(
    segments: &[SegmentIn],
    width: usize,
    height: usize,
    subband: Subband,
    max_bit_planes: u32,
    cblksty: u32,
) -> Result<CodeblockOutput> {
    let mut scratch = TileScratch::new();
    decode_codeblock_segmented_with_scratch(
        segments, width, height, subband, max_bit_planes, cblksty, &mut scratch,
    )
}

/// Decode a codeblock using caller-provided scratch buffers.
///
/// The `TileScratch` should be carried across every codeblock of a tile (or the
/// whole decode) so its allocations are reused, and each
/// codeblock then pays only a `clear()` + `resize()` rather than a fresh
/// allocation + zero-init.
pub fn decode_codeblock_segmented_with_scratch(
    segments: &[SegmentIn],
    width: usize,
    height: usize,
    subband: Subband,
    max_bit_planes: u32,
    cblksty: u32,
    scratch: &mut TileScratch,
) -> Result<CodeblockOutput> {
    let mut dec = StripeDecoder::new_from_scratch(
        &[], width, height, subband, cblksty, scratch,
    );
    let last_pass = dec.run_segments(segments, max_bit_planes)?;
    let coeffs = dec.emit_returning_scratch(scratch);
    Ok(CodeblockOutput {
        coeffs,
        width,
        height,
        last_pass,
    })
}

/// Reusable per-tile scratch buffers for the Tier-1 decoder.
///
/// Holds the stripe-column words and magnitudes a code-block decodes into.
/// When the decoder finishes it returns the vectors (now carrying this block's
/// data) to the scratch, and the next block reuses the allocation after a
/// `clear()` + `resize()`.
///
/// Construct once per decode call (or per tile) and pass down to
/// `decode_codeblock_segmented_with_scratch`. Default-constructed
/// scratch has zero-capacity vectors; the first block's `resize()`
/// grows them, and subsequent blocks reuse that capacity
/// unless they're larger.
pub struct TileScratch {
    cols: Vec<u64>,
    mag: Vec<u32>,
}

impl TileScratch {
    pub const fn new() -> Self {
        Self {
            cols: Vec::new(),
            mag: Vec::new(),
        }
    }

    pub(crate) fn take_pooled() -> Self {
        let (cols, mag) = crate::recycle::take_t1();
        Self { cols, mag }
    }

    pub(crate) fn return_pooled(self) {
        crate::recycle::give_t1(self.cols, self.mag);
    }
}

impl Default for TileScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// The state of one stripe column, packed into a `u64`.
///
/// The coding passes walk a code-block in stripes four rows tall, column by
/// column (Annex D.1), and each column of a stripe keeps one word holding
/// everything the passes ask about its four samples.
///
/// - Bits 0..18 hold the significance of a window three columns wide and six
///   rows tall, being this column and the columns either side over the
///   stripe's four rows plus the row above and the row below. Window row `k` (0 above
///   the stripe, 1 to 4 the stripe's rows, 5 below) and column `c` (0 west, 1
///   this column, 2 east) is bit `3k + c`.
/// - Bits 32..50 hold the signs of the same window (1 is negative), each
///   [`SIGN`](col::SIGN) bits above its significance.
/// - Each row `r` of the stripe has three flags three bits apart, so that they
///   line up under the same shift as the window. Bit `20 + 3r` is set when
///   this bit-plane's significance propagation pass coded the sample,
///   `21 + 3r` once the sample has been refined, and `22 + 3r` when the row
///   lies below the code-block (a short last stripe).
///
/// Shifting a word right by `3r` puts sample `r`'s 3 x 3 neighbourhood in bits
/// 0..9 with the sample itself at bit 4, its flags at 20, 21 and 22 and its
/// neighbours' signs from bit 32, which is what the per-row constants below
/// describe. Every context is then a shift and a mask into a table, and a
/// column whose window holds nothing significant is passed over whole. A
/// sample that becomes significant ORs its bit into the words around it
/// ([`StripeDecoder::spread`]); the word array has a padding column either side
/// and a padding stripe above and below, so that needs no edge tests.
mod col {
    /// How far a sign sits above its significance bit.
    pub const SIGN: u32 = 32;
    /// Bits a word moves by from one row to the next.
    pub const ROW: usize = 3;
    /// Bits a sample moves by between its own stripe's window and the window
    /// of the stripe above or below.
    pub const STRIPE: u32 = 12;

    // A word shifted right by `ROW * r`, describing row `r`.
    /// The sample itself is significant.
    pub const SIG: u64 = 1 << 4;
    /// Its eight neighbours.
    pub const NEIGHBOURS: u64 = 0x1EF;
    /// Its 3 x 3 neighbourhood, the zero-coding table's index.
    pub const NEIGHBOURHOOD: u64 = 0x1FF;
    /// Coded by this bit-plane's significance propagation pass.
    pub const CODED: u64 = 1 << 20;
    /// Refined at least once.
    pub const REFINED: u64 = 1 << 21;
    /// Below the code-block, so never coded.
    pub const ABSENT: u64 = 1 << 22;

    // A whole word.
    /// The significance window.
    pub const WINDOW: u64 = 0x3_FFFF;
    /// A per-row flag repeated for the four rows, the shape of the row masks
    /// below.
    pub const ROWS: u64 = 1 | 1 << 3 | 1 << 6 | 1 << 9;
    /// The four samples' own significance.
    pub const COLUMN: u64 = SIG * ROWS;
    /// The four rows' [`CODED`] flags.
    pub const CODED_ROWS: u64 = CODED * ROWS;

    /// Rows the significance propagation pass codes, whose samples are
    /// insignificant, inside the block and next to a significant sample. The
    /// mask has one bit per row `r`, at `ROW * r`.
    #[inline(always)]
    pub fn candidates(word: u64) -> u64 {
        let t = word & WINDOW;
        // Bit `3k`: window row `k` holds a significant sample.
        let any = t | t >> 1 | t >> 2;
        // Bit `3r`: the rows above and below row `r`, and its west and east.
        let near = any | any >> 6 | t >> 3 | t >> 5;
        near & !(word >> 4) & !(word >> 22) & ROWS
    }

    /// Rows the refinement pass codes, whose samples were significant before
    /// this bit-plane.
    #[inline(always)]
    pub fn refinable(word: u64) -> u64 {
        word >> 4 & !(word >> 20) & ROWS
    }

    /// Rows the cleanup pass codes, whose samples are insignificant, inside the
    /// block and not yet coded this bit-plane.
    #[inline(always)]
    pub fn uncoded(word: u64) -> u64 {
        !(word >> 4 | word >> 20 | word >> 22) & ROWS
    }

    /// The sign-coding table's index for a word shifted to row `r`. Bit 0 is
    /// the north neighbour's significance and bit 1 its sign, then come west
    /// in bits 2 and 3, east in 4 and 5 and south in 6 and 7.
    #[inline(always)]
    pub fn sign_index(v: u64) -> usize {
        (((v >> 1) & 0x55) | ((v >> SIGN) & 0xAA)) as usize
    }
}

/// Zero-coding context (Annex D.3.1) of a 3 x 3 neighbourhood laid out as in
/// [`col`], one table per orientation class. The sample's own bit (4) is always
/// clear where the table is read.
static ZC_WINDOW: [[u8; 512]; 3] = {
    let mut out = [[0u8; 512]; 3];
    let mut class = 0;
    while class < 3 {
        let mut i = 0usize;
        while i < 512 {
            let h = window_bit(i, 3) + window_bit(i, 5);
            let v = window_bit(i, 1) + window_bit(i, 7);
            let d = window_bit(i, 0) + window_bit(i, 2) + window_bit(i, 6) + window_bit(i, 8);
            out[class][i] = zc_ctx(class, h, v, d);
            i += 1;
        }
        class += 1;
    }
    out
};

const fn window_bit(i: usize, k: usize) -> u32 {
    ((i >> k) & 1) as u32
}

/// A neighbour's share of a sign-coding sum, +1 when significant and positive
/// and -1 when significant and negative. Its significance is bit `k` of `i` and
/// its sign bit `k + 1`.
const fn sign_part(i: usize, k: usize) -> i32 {
    let sig = ((i >> k) & 1) as i32;
    let neg = ((i >> (k + 1)) & 1) as i32;
    sig * (1 - 2 * neg)
}

/// Sign-coding context and prediction (Annex D.3.2) indexed by
/// [`col::sign_index`], packed as `(context << 1) | xor`.
static SC_WINDOW: [u8; 256] = {
    let mut out = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let hs = clamp11(sign_part(i, 2) + sign_part(i, 4));
        let vs = clamp11(sign_part(i, 0) + sign_part(i, 6));
        let (cx, xor) = sc_ctx(hs, vs);
        out[i] = (cx << 1) | xor;
        i += 1;
    }
    out
};

/// Tier-1 decoder of one code-block on packed stripe-column words ([`col`]).
struct StripeDecoder<'a> {
    mq: MqDecoder<'a>,
    w: usize,
    h: usize,
    stripes: usize,
    /// Words per stripe, being the block's width and a padding column either
    /// side.
    stride: usize,
    zc: &'static [u8; 512],
    cblksty: u32,
    vsc: bool,
    /// One word per stripe column, padding included.
    cols: Vec<u64>,
    /// Per-sample magnitude, row-major.
    mag: Vec<u32>,
    /// The current pass reads raw bits (a LAZY bypass segment).
    is_raw: bool,
}

impl<'a> StripeDecoder<'a> {
    /// Take the word and magnitude buffers from `scratch`, sized and cleared
    /// for a `w` x `h` block.
    fn new_from_scratch(
        data: &'a [u8],
        w: usize,
        h: usize,
        subband: Subband,
        cblksty: u32,
        scratch: &mut TileScratch,
    ) -> Self {
        let stripes = h.div_ceil(4);
        let stride = w + 2;
        let mut cols = std::mem::take(&mut scratch.cols);
        cols.clear();
        cols.resize((stripes + 2) * stride, 0);
        let tail = h % 4;
        if tail != 0 {
            let absent = (tail..4).fold(0, |m, r| m | col::ABSENT << (col::ROW * r));
            let first = stripes * stride + 1;
            cols[first..first + w].fill(absent);
        }
        let mut mag = std::mem::take(&mut scratch.mag);
        mag.clear();
        mag.resize(stripes * 4 * w, 0);
        Self {
            mq: MqDecoder::new(data),
            w,
            h,
            stripes,
            stride,
            zc: &ZC_WINDOW[subband.zc_class()],
            cblksty,
            vsc: cblksty & CBLKSTY_VSC != 0,
            cols,
            mag,
            is_raw: false,
        }
    }

    /// Record row `r` of the column at word `i` as significant in the words of
    /// its neighbours, and return the bits to OR into its own word.
    ///
    /// Under VSC the stripe above never learns of it, since a sample's south
    /// neighbours in the next stripe count as insignificant.
    ///
    /// # Safety
    ///
    /// `i` is the word of a sample inside the grid: `i = (s + 1) * stride + 1
    /// + x` for a stripe `s` below the grid's stripe count and a column `x`
    /// below its width, in a `cols` that [`Self::assert_grid`] accepts. Its
    /// neighbours' words, `i - stride - 1` to `i + stride + 1`, are then inside
    /// `cols`.
    #[inline(always)]
    #[allow(unsafe_code)]
    unsafe fn spread(cols: &mut [u64], i: usize, stride: usize, r: usize, negative: bool, vsc: bool) -> u64 {
        let sig = col::SIG << (col::ROW * r);
        let bits = if negative { sig | sig << col::SIGN } else { sig };
        debug_assert!(i > stride && i + stride + 1 < cols.len());
        // SAFETY (every access below): the words `i - stride - 1 ..= i + stride
        // + 1` are inside `cols`, by the caller's contract.
        unsafe {
            // This sample is the east neighbour of the column to its west, and
            // the west neighbour of the column to its east.
            *cols.get_unchecked_mut(i - 1) |= bits << 1;
            *cols.get_unchecked_mut(i + 1) |= bits >> 1;
            if r == 0 && !vsc {
                let up = bits << col::STRIPE;
                *cols.get_unchecked_mut(i - stride - 1) |= up << 1;
                *cols.get_unchecked_mut(i - stride) |= up;
                *cols.get_unchecked_mut(i - stride + 1) |= up >> 1;
            }
            if r == 3 {
                let down = bits >> col::STRIPE;
                *cols.get_unchecked_mut(i + stride - 1) |= down << 1;
                *cols.get_unchecked_mut(i + stride) |= down;
                *cols.get_unchecked_mut(i + stride + 1) |= down >> 1;
            }
        }
        bits
    }

    /// Check the invariant the passes' unchecked grid accesses rest on: a
    /// border column on each side, a border stripe above and below, so every
    /// sample's word and its eight neighbours' are inside `cols`, and every
    /// row-major stripe sample is inside `mag`.
    #[inline(always)]
    fn assert_grid(&self) {
        assert!(
            self.stride >= self.w + 2
                && self.cols.len() >= (self.stripes + 2) * self.stride
                && self.mag.len() >= self.stripes * 4 * self.w
        );
    }

    /// Significance propagation (Annex D.3.1), coding each insignificant sample
    /// that has a significant neighbour.
    #[allow(unsafe_code)]
    fn sig_prop_pass<const RAW: bool>(&mut self, plane: u32) {
        self.assert_grid();
        let one = 1u32 << plane;
        let (w, stride, vsc, zc) = (self.w, self.stride, self.vsc, self.zc);
        let bytes = self.mq.bytes;
        let (mut a, mut c, mut ct, mut bp) = (self.mq.a, self.mq.c, self.mq.ct, self.mq.bp);
        let contexts = &mut self.mq.contexts;
        let cols = &mut self.cols[..];
        let mag = &mut self.mag[..];
        for s in 0..self.stripes {
            let first = (s + 1) * stride + 1;
            for x in 0..w {
                let i = first + x;
                // SAFETY: `i` is a sample's word (s < stripes, x < w), inside
                // `cols` by `assert_grid`.
                let mut word = unsafe { *cols.get_unchecked(i) };
                // Nothing significant around the column, or nothing left in it
                // to become significant.
                if word & col::WINDOW == 0 || word & col::COLUMN == col::COLUMN {
                    continue;
                }
                let mut todo = col::candidates(word);
                while todo != 0 {
                    let at = todo.trailing_zeros() as usize;
                    let r = at / col::ROW;
                    todo &= todo - 1;
                    let v = word >> at;
                    let bit = if RAW {
                        crate::mq::raw_read_bit_local(bytes, &mut bp, &mut c, &mut ct)
                    } else {
                        let cx = CX_ZC_BASE + zc[(v & col::NEIGHBOURHOOD) as usize] as usize;
                        crate::mq::decode_flat_local(bytes, &mut bp, &mut a, &mut c, &mut ct, contexts, cx)
                    };
                    word |= col::CODED << at;
                    if bit != 0 {
                        let negative = if RAW {
                            crate::mq::raw_read_bit_local(bytes, &mut bp, &mut c, &mut ct) != 0
                        } else {
                            let sc = SC_WINDOW[col::sign_index(v)];
                            let cx = CX_SC_BASE + (sc >> 1) as usize;
                            crate::mq::decode_flat_local(bytes, &mut bp, &mut a, &mut c, &mut ct, contexts, cx)
                                ^ (sc & 1)
                                != 0
                        };
                        // SAFETY: `i` is a sample's word, `s < stripes`, `r < 4`, `x < w`,
                        // and `assert_grid` held.
                        word |= unsafe { Self::spread(cols, i, stride, r, negative, vsc) };
                        unsafe { *mag.get_unchecked_mut((4 * s + r) * w + x) = one };
                        // The row below may now have a significant neighbour.
                        todo = col::candidates(word) & !((2 << at) - 1);
                    }
                }
                // SAFETY: as the read above.
                unsafe { *cols.get_unchecked_mut(i) = word };
            }
        }
        self.mq.a = a;
        self.mq.c = c;
        self.mq.ct = ct;
        self.mq.bp = bp;
    }

    /// Magnitude refinement (Annex D.3.3), one more bit for each sample that
    /// was significant before this bit-plane.
    #[allow(unsafe_code)]
    fn mag_ref_pass<const RAW: bool>(&mut self, plane: u32) {
        self.assert_grid();
        let (w, stride) = (self.w, self.stride);
        let bytes = self.mq.bytes;
        let (mut a, mut c, mut ct, mut bp) = (self.mq.a, self.mq.c, self.mq.ct, self.mq.bp);
        let contexts = &mut self.mq.contexts;
        // Most refinements are of samples refined before, all in one
        // context, which stays in a register for the pass.
        let mut again = contexts[CX_MR_BASE + 2];
        let cols = &mut self.cols[..];
        let mag = &mut self.mag[..];
        for s in 0..self.stripes {
            let first = (s + 1) * stride + 1;
            for x in 0..w {
                let i = first + x;
                // SAFETY: `i` is a sample's word (s < stripes, x < w), inside
                // `cols` by `assert_grid`.
                let mut word = unsafe { *cols.get_unchecked(i) };
                let mut todo = col::refinable(word);
                while todo != 0 {
                    let at = todo.trailing_zeros() as usize;
                    todo &= todo - 1;
                    let v = word >> at;
                    let bit = if RAW {
                        crate::mq::raw_read_bit_local(bytes, &mut bp, &mut c, &mut ct)
                    } else if v & col::REFINED != 0 {
                        crate::mq::decode_flat(bytes, &mut bp, &mut a, &mut c, &mut ct, &mut again)
                    } else {
                        let cx = CX_MR_BASE + (v & col::NEIGHBOURS != 0) as usize;
                        crate::mq::decode_flat_local(bytes, &mut bp, &mut a, &mut c, &mut ct, contexts, cx)
                    };
                    word |= col::REFINED << at;
                    // A refinement bit is close to a coin toss, so no branch.
                    // SAFETY: `s < stripes`, `at / col::ROW < 4`, `x < w`, and `assert_grid` held.
                    unsafe { *mag.get_unchecked_mut((4 * s + at / col::ROW) * w + x) |= (bit as u32) << plane };
                }
                // SAFETY: as the read above.
                unsafe { *cols.get_unchecked_mut(i) = word };
            }
        }
        contexts[CX_MR_BASE + 2] = again;
        self.mq.a = a;
        self.mq.c = c;
        self.mq.ct = ct;
        self.mq.bp = bp;
    }

    /// Cleanup (Annex D.3.4), coding every sample the other two passes left,
    /// with the run-length mode for a full column whose window is all
    /// insignificant. Clears the columns' [`col::CODED`] flags for the next
    /// bit-plane.
    #[allow(unsafe_code)]
    fn cleanup_pass(&mut self, plane: u32) {
        self.assert_grid();
        let one = 1u32 << plane;
        let (w, stride, vsc, zc) = (self.w, self.stride, self.vsc, self.zc);
        let bytes = self.mq.bytes;
        let (mut a, mut c, mut ct, mut bp) = (self.mq.a, self.mq.c, self.mq.ct, self.mq.bp);
        let contexts = &mut self.mq.contexts;
        let cols = &mut self.cols[..];
        let mag = &mut self.mag[..];
        for s in 0..self.stripes {
            let first = (s + 1) * stride + 1;
            for x in 0..w {
                let i = first + x;
                // SAFETY: `i` is a sample's word (s < stripes, x < w), inside
                // `cols` by `assert_grid`.
                let mut word = unsafe { *cols.get_unchecked(i) };
                let mut todo = col::uncoded(word);
                if todo == col::ROWS && word & col::WINDOW == 0 {
                    // A run is all but always empty: this one decode keeps its
                    // branch, which the processor then predicts.
                    let run = crate::mq::decode_local(
                        bytes, &mut bp, &mut a, &mut c, &mut ct, contexts, CX_RL,
                    );
                    if run == 0 {
                        continue;
                    }
                    // The first significant row, two bits MSB first.
                    let hi = crate::mq::decode_flat_local(
                        bytes, &mut bp, &mut a, &mut c, &mut ct, contexts, CX_UNI,
                    );
                    let lo = crate::mq::decode_flat_local(
                        bytes, &mut bp, &mut a, &mut c, &mut ct, contexts, CX_UNI,
                    );
                    let r = ((hi as usize) << 1) | lo as usize;
                    let sc = SC_WINDOW[col::sign_index(word >> (col::ROW * r))];
                    let negative = crate::mq::decode_flat_local(
                        bytes, &mut bp, &mut a, &mut c, &mut ct, contexts,
                        CX_SC_BASE + (sc >> 1) as usize,
                    ) ^ (sc & 1)
                        != 0;
                    // SAFETY: `i` is a sample's word, `s < stripes`, `r < 4`, `x < w`,
                    // and `assert_grid` held.
                    word |= unsafe { Self::spread(cols, i, stride, r, negative, vsc) };
                    unsafe { *mag.get_unchecked_mut((4 * s + r) * w + x) = one };
                    todo &= !((2 << (col::ROW * r)) - 1);
                }
                while todo != 0 {
                    let at = todo.trailing_zeros() as usize;
                    let r = at / col::ROW;
                    todo &= todo - 1;
                    let v = word >> at;
                    let cx = CX_ZC_BASE + zc[(v & col::NEIGHBOURHOOD) as usize] as usize;
                    let bit = crate::mq::decode_flat_local(
                        bytes, &mut bp, &mut a, &mut c, &mut ct, contexts, cx,
                    );
                    if bit != 0 {
                        let sc = SC_WINDOW[col::sign_index(v)];
                        let negative = crate::mq::decode_flat_local(
                            bytes, &mut bp, &mut a, &mut c, &mut ct, contexts,
                            CX_SC_BASE + (sc >> 1) as usize,
                        ) ^ (sc & 1)
                            != 0;
                        // SAFETY: `i` is a sample's word, `s < stripes`, `r < 4`, `x < w`,
                        // and `assert_grid` held.
                        word |= unsafe { Self::spread(cols, i, stride, r, negative, vsc) };
                        unsafe { *mag.get_unchecked_mut((4 * s + r) * w + x) = one };
                    }
                }
                // SAFETY: as the read above.
                unsafe { *cols.get_unchecked_mut(i) = word & !col::CODED_ROWS };
            }
        }
        // Segmentation symbol (Annex D.5): four UNI bits, 0xA in a sound
        // stream. A mismatch is not treated as an error.
        if self.cblksty & CBLKSTY_SEGSYM != 0 {
            for _ in 0..4 {
                crate::mq::decode_flat_local(bytes, &mut bp, &mut a, &mut c, &mut ct, contexts, CX_UNI);
            }
        }
        self.mq.a = a;
        self.mq.c = c;
        self.mq.ct = ct;
        self.mq.bp = bp;
    }

    /// Run one pass, where `passtype` 0 is significance propagation, 1
    /// refinement and 2 cleanup.
    fn pass(&mut self, passtype: u32, plane: u32) {
        match (passtype, self.is_raw) {
            (0, false) => self.sig_prop_pass::<false>(plane),
            (0, true) => self.sig_prop_pass::<true>(plane),
            (1, false) => self.mag_ref_pass::<false>(plane),
            (1, true) => self.mag_ref_pass::<true>(plane),
            _ => self.cleanup_pass(plane),
        }
    }

    /// Segmented run, iterating a list of pre-sliced segments and
    /// reinitialising the MQ or RAW state machine at each boundary.
    ///
    /// Sample state and magnitudes carry across segments. Returns the plane
    /// and type of the last pass run.
    fn run_segments(&mut self, segments: &[SegmentIn<'a>], max_bit_planes: u32) -> Result<Option<(u32, u32)>> {
        let reset = (self.cblksty & CBLKSTY_RESET) != 0;
        let lazy = (self.cblksty & CBLKSTY_LAZY) != 0;

        // Pass-type cursor across the whole codeblock: 2 = cleanup,
        // 0 = sigprop, 1 = magref. Starts at cleanup of the MSB
        // plane. bp decrements after every completed cu pass.
        let mut passtype: u32 = 2;
        let mut bp = max_bit_planes.saturating_sub(1) as i32;
        let mut last = None;

        for seg in segments {
            // RAW / MQ mode for this segment is determined by the
            // CURRENT pass position, not a per-segment flag in the
            // packet header. Under LAZY, sig-prop and mag-ref
            // passes switch to RAW once bpno_plus_one <= numbps - 4;
            // cleanup passes are always MQ. This is the natural
            // invariant - the encoder only terminates MQ at
            // boundaries that happen to coincide with these
            // mode-change points (for both LAZY and LAZY+TERMALL),
            // so per-segment is_raw resolves the same way whether
            // we ask the packet parser or compute here.
            let first_pass_raw = lazy
                && passtype < 2
                && ((bp + 1) as u32) <= max_bit_planes.saturating_sub(4);
            self.mq.reinit(seg.bytes, first_pass_raw);
            self.is_raw = first_pass_raw;

            for _ in 0..seg.passes {
                if bp < 0 {
                    break;
                }
                // Recompute is_raw for THIS pass - a segment with
                // `maxpasses > 1` under LAZY always has uniform mode,
                // but under TERMALL each pass is its own segment so
                // this is redundant; under LAZY it's an invariant
                // check.
                self.is_raw = lazy
                    && passtype < 2
                    && ((bp + 1) as u32) <= max_bit_planes.saturating_sub(4);
                self.pass(passtype, bp as u32);
                last = Some((bp as u32, passtype));
                // RESET bit (Annex D.5): reset MQ contexts to their
                // defaults after each coding pass.
                if reset {
                    self.mq.reset_contexts();
                }
                passtype = (passtype + 1) % 3;
                if passtype == 0 {
                    // just finished cleanup - move to next bit-plane.
                    bp -= 1;
                }
            }
        }

        Ok(last)
    }

    /// Run the transmitted coding passes, starting with the cleanup
    /// pass of the top-most coded bit-plane and cycling SP -> MR ->
    /// CU per successive lower plane. Returns the plane and type of the last
    /// pass run.
    fn run(&mut self, total_passes: u32, max_bit_planes: u32) -> Result<Option<(u32, u32)>> {
        if total_passes == 0 {
            return Ok(None);
        }
        let reset = (self.cblksty & CBLKSTY_RESET) != 0;
        let mut passes_left = total_passes;
        let mut bp = max_bit_planes.saturating_sub(1) as i32;

        // First pass is Cleanup on the MSB plane.
        self.cleanup_pass(bp as u32);
        let mut last = Some((bp as u32, 2));
        passes_left -= 1;
        if reset {
            self.mq.reset_contexts();
        }
        bp -= 1;

        while passes_left > 0 && bp >= 0 {
            for passtype in 0..3 {
                if passes_left == 0 {
                    break;
                }
                self.pass(passtype, bp as u32);
                last = Some((bp as u32, passtype));
                passes_left -= 1;
                if reset {
                    self.mq.reset_contexts();
                }
            }
            bp -= 1;
        }
        Ok(last)
    }

    fn return_scratch(self, scratch: &mut TileScratch) {
        scratch.cols = self.cols;
        scratch.mag = self.mag;
    }

    /// Emit signed coefficients, a magnitude negated where its sign is set,
    /// and hand the buffers back to `scratch` for the next code-block.
    fn emit_returning_scratch(self, scratch: &mut TileScratch) -> Vec<i32> {
        self.emit_with(scratch, |m| m)
    }

    /// [`Self::emit_returning_scratch`], each magnitude passed through `f`
    /// on its way out.
    fn emit_with(self, scratch: &mut TileScratch, f: impl Fn(u32) -> u32) -> Vec<i32> {
        let StripeDecoder { w, h, stride, cols, mag, .. } = self;
        let mut coeffs = Vec::with_capacity(w * h);
        for y in 0..h {
            let first = (y / 4 + 1) * stride + 1;
            let sign = col::SIGN as usize + 4 + col::ROW * (y % 4);
            let words = &cols[first..first + w];
            let row = &mag[y * w..(y + 1) * w];
            coeffs.extend(words.iter().zip(row).map(|(&word, &m)| {
                let v = f(m) as i32;
                if (word >> sign) & 1 != 0 { -v } else { v }
            }));
        }
        scratch.cols = cols;
        scratch.mag = mag;
        coeffs
    }

    /// Emit signed coefficients directly into the subband buffer `band_out`
    /// at `(bx0, by0)` with row stride `band_w`.
    fn emit_into_band(
        self,
        scratch: &mut TileScratch,
        band_out: &mut [i32],
        band_w: usize,
        bx0: usize,
        by0: usize,
        f: impl Fn(u32) -> u32,
    ) {
        let StripeDecoder { w, h, stride, cols, mag, .. } = self;
        for y in 0..h {
            let first = (y / 4 + 1) * stride + 1;
            let sign = col::SIGN as usize + 4 + col::ROW * (y % 4);
            let words = &cols[first..first + w];
            let row = &mag[y * w..(y + 1) * w];
            let dst = &mut band_out[(by0 + y) * band_w + bx0..(by0 + y) * band_w + bx0 + w];
            for ((d, &word), &m) in dst.iter_mut().zip(words).zip(row) {
                let v = f(m) as i32;
                *d = if (word >> sign) & 1 != 0 { -v } else { v };
            }
        }
        scratch.cols = cols;
        scratch.mag = mag;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Decoding stopped after a cleanup pass on plane 3, so a magnitude of 8
    /// is known only to lie in [8, 16), whose middle is 12, or 24 half steps.
    /// One decoded to plane 0 keeps its whole value, or gains half a step.
    #[test]
    fn a_truncated_magnitude_sits_at_the_middle_of_what_is_left() {
        let mut whole = vec![8, -8, 0];
        reconstruct(&mut whole, Some((3, 2)), 0, false);
        assert_eq!(whole, [12, -12, 0]);
        let mut half = vec![8, -8, 0];
        reconstruct(&mut half, Some((3, 2)), 0, true);
        assert_eq!(half, [24, -24, 0]);
        let mut full = vec![5, -5];
        reconstruct(&mut full, Some((0, 2)), 0, false);
        assert_eq!(full, [5, -5], "a reversible magnitude decoded to the last plane is exact");
        reconstruct(&mut full, Some((0, 2)), 0, true);
        assert_eq!(full, [11, -11], "an irreversible one is half a step up");
    }

    /// After a significance pass on plane 2, a magnitude that became
    /// significant there (4) is known to plane 2, but one significant before
    /// it (24) was not refined there and is known only to plane 3.
    #[test]
    fn a_magnitude_the_last_plane_did_not_refine_keeps_the_wider_interval() {
        let mut v = vec![4, 24];
        reconstruct(&mut v, Some((2, 0)), 0, false);
        assert_eq!(v, [4 + 2, 24 + 4]);
        let mut v = vec![4, 24];
        reconstruct(&mut v, Some((2, 1)), 0, false);
        assert_eq!(v, [4 + 2, 24 + 2], "after refinement both are known to plane 2");
    }

    /// A region-of-interest magnitude (at least `2^roishift`) is shifted down
    /// with its known planes; one below the threshold is left as it is.
    #[test]
    fn a_boosted_magnitude_is_shifted_down_before_its_middle_is_taken() {
        let mut v = vec![5 << 4, 3];
        reconstruct(&mut v, Some((0, 2)), 4, true);
        assert_eq!(v, [2 * 5 + 1, 2 * 3 + 1]);
        let mut v = vec![5 << 6];
        reconstruct(&mut v, Some((6, 2)), 4, false);
        assert_eq!(v, [(5 << 2) + 2], "known to plane 6, so to plane 2 once shifted by 4");
    }

    /// A block with no pass decoded stays all zero.
    #[test]
    fn a_block_with_no_pass_is_left_alone() {
        let mut v = vec![0, 0];
        reconstruct(&mut v, None, 0, true);
        assert_eq!(v, [0, 0]);
    }

    /// A block decoder over no data, for probing contexts.
    fn probe(w: usize, h: usize, subband: Subband, cblksty: u32) -> StripeDecoder<'static> {
        StripeDecoder::new_from_scratch(&[], w, h, subband, cblksty, &mut TileScratch::new())
    }

    impl StripeDecoder<'_> {
        /// The word index and stripe row of sample `(x, y)`.
        fn at(&self, x: usize, y: usize) -> (usize, usize) {
            ((y / 4 + 1) * self.stride + x + 1, y % 4)
        }

        /// Make `(x, y)` significant as a pass does.
        fn mark(&mut self, x: usize, y: usize, negative: bool) {
            assert!(x < self.w && y < self.h);
            self.assert_grid();
            let (i, r) = self.at(x, y);
            // SAFETY: (x, y) is inside the code-block, and the grid holds it.
            #[allow(unsafe_code)]
            let bits = unsafe { Self::spread(&mut self.cols, i, self.stride, r, negative, self.vsc) };
            self.cols[i] |= bits;
        }

        /// The word of `(x, y)` shifted to its row.
        fn view(&self, x: usize, y: usize) -> u64 {
            let (i, r) = self.at(x, y);
            self.cols[i] >> (col::ROW * r)
        }

        fn zc_context(&self, x: usize, y: usize) -> u8 {
            self.zc[(self.view(x, y) & col::NEIGHBOURHOOD) as usize]
        }

        /// `(context offset, xor)` of the sign of `(x, y)`.
        fn sc_context(&self, x: usize, y: usize) -> (u8, u8) {
            let sc = SC_WINDOW[col::sign_index(self.view(x, y))];
            (sc >> 1, sc & 1)
        }
    }

    #[test]
    fn zc_context_ll_lh_matches_table_d1() {
        let mut dec = probe(3, 3, Subband::LL, 0);
        dec.mark(0, 1, false);
        // h=1, v=0, d=0 -> context 5.
        assert_eq!(dec.zc_context(1, 1), 5);
        dec.mark(1, 0, false);
        // h=1, v=1, d=0 -> 7.
        assert_eq!(dec.zc_context(1, 1), 7);
    }

    #[test]
    fn zc_context_hh_matches_table_d3() {
        let mut dec = probe(3, 3, Subband::HH, 0);
        dec.mark(0, 0, false);
        dec.mark(2, 0, false);
        // d=2, hv=0 -> context 6.
        assert_eq!(dec.zc_context(1, 1), 6);
    }

    #[test]
    fn sc_context_symmetric() {
        let mut dec = probe(3, 3, Subband::LL, 0);
        // Left neighbour significant + positive: hs=+1, vs=0 -> (3, 0)
        dec.mark(0, 1, false);
        assert_eq!(dec.sc_context(1, 1), (3, 0));
        // Right neighbour significant + negative: the pair cancels.
        dec.mark(2, 1, true);
        // hs = (+1) + (-1) = 0 -> (0, 0).
        assert_eq!(dec.sc_context(1, 1), (0, 0));
    }

    #[test]
    fn neighbours_reach_across_stripes_and_columns() {
        // A sample on a stripe's first row is the south neighbour of the last
        // row of the stripe above, and its sign counts there too.
        let mut dec = probe(5, 8, Subband::LL, 0);
        dec.mark(2, 4, true);
        for (x, y) in [(1, 3), (2, 3), (3, 3), (1, 4), (3, 4), (1, 5), (2, 5), (3, 5)] {
            assert_ne!(dec.view(x, y) & col::NEIGHBOURS, 0, "({x}, {y})");
        }
        assert_eq!(dec.view(0, 3) & col::NEIGHBOURS, 0);
        assert_eq!(dec.view(2, 2) & col::NEIGHBOURS, 0);
        // vs = -1 alone -> (1, 1).
        assert_eq!(dec.sc_context(2, 3), (1, 1));
        assert_eq!(dec.sc_context(2, 5), (1, 1));
    }

    #[test]
    fn vertically_causal_rows_ignore_the_stripe_below() {
        let mut dec = probe(3, 8, Subband::LL, CBLKSTY_VSC);
        dec.mark(1, 4, false);
        assert_eq!(dec.view(1, 3) & col::NEIGHBOURS, 0);
        assert_eq!(dec.view(0, 3) & col::NEIGHBOURS, 0);
        // The stripe below still sees the one above.
        dec.mark(1, 3, false);
        assert_ne!(dec.view(1, 4) & col::NEIGHBOURS, 0);
    }

    #[test]
    fn short_last_stripe_rows_are_absent() {
        let dec = probe(2, 6, Subband::LL, 0);
        assert_eq!(dec.view(0, 5) & col::ABSENT, 0);
        let (i, _) = dec.at(0, 4);
        assert_eq!(col::uncoded(dec.cols[i]), 1 | 1 << col::ROW);
    }

    #[test]
    fn decode_zero_passes_yields_empty_coeffs() {
        let out = decode_codeblock(&[], 4, 4, Subband::LL, 0, 4).unwrap();
        assert!(out.coeffs.iter().all(|&v| v == 0));
    }

    /// SplitMix64, enough to draw block shapes, styles and byte streams.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// FNV-1a over coefficients.
    fn fold(digest: u64, coeffs: &[i32]) -> u64 {
        coeffs.iter().fold(digest, |h, &v| (h ^ v as u32 as u64).wrapping_mul(0x100_0000_01B3))
    }

    #[test]
    fn random_streams_decode_bit_exact() {
        let (digest, nonzero, negative) = random_streams();
        // The streams reach significance often enough for the digest to pin
        // every pass.
        assert!(nonzero > 4_000_000 && negative > 2_000_000);
        assert_eq!(digest, 0x335E_79B3_B32D_8161);
    }

    /// Decode 6,000 random byte streams, every code-block style, odd block
    /// shapes and the 1024 x 4 and 4 x 1024 extremes, both segmented and as
    /// one stream, and return a digest of every coefficient with the counts
    /// of nonzero and negative ones.
    fn random_streams() -> (u64, usize, usize) {
        let mut rng = Rng(0x5EED);
        let shapes = [(1024, 4), (4, 1024), (64, 64), (1, 1), (3, 5), (7, 1), (1, 9), (256, 16)];
        let subbands = [Subband::LL, Subband::LH, Subband::HL, Subband::HH];
        let (mut digest, mut nonzero, mut negative) = (0xCBF2_9CE4_8422_2325u64, 0, 0);
        let mut scratch = TileScratch::new();
        for case in 0..6000 {
            let (w, h) = if case < shapes.len() {
                shapes[case]
            } else {
                (1 + rng.below(64) as usize, 1 + rng.below(64) as usize)
            };
            let subband = subbands[rng.below(4) as usize];
            let cblksty = rng.below(64) as u32;
            let mb = 1 + rng.below(18) as u32;
            let total = 1 + rng.below(3 * mb as u64) as u32;
            let mut bytes = Vec::new();
            let mut cuts = Vec::new();
            let mut left = total;
            while left > 0 {
                let passes = 1 + rng.below(left as u64) as u32;
                let start = bytes.len();
                for _ in 0..rng.below(400) {
                    // Some 0xFF runs, to reach the marker and stuffing paths.
                    bytes.push(if rng.below(16) == 0 { 0xFF } else { rng.next() as u8 });
                }
                cuts.push((start, bytes.len(), passes));
                left -= passes;
            }
            let segments: Vec<SegmentIn> = cuts
                .iter()
                .map(|&(a, b, passes)| SegmentIn { bytes: &bytes[a..b], passes, is_raw: false })
                .collect();
            let segmented = decode_codeblock_segmented_with_scratch(
                &segments, w, h, subband, mb, cblksty, &mut scratch,
            )
            .unwrap()
            .coeffs;
            let one = &bytes[..cuts[0].1];
            let whole = decode_codeblock_with_style(one, w, h, subband, total, mb, cblksty).unwrap();
            nonzero += segmented.iter().filter(|&&v| v != 0).count();
            negative += segmented.iter().filter(|&&v| v < 0).count();
            digest = fold(fold(digest, &segmented), &whole.coeffs);
        }
        (digest, nonzero, negative)
    }

    /// Running the three passes on a 4x4 block with an arbitrary byte stream
    /// must not panic and must produce a coefficient grid of the expected
    /// shape.
    ///
    /// The numerical output is not checked, which belongs to the Annex J
    /// reference test, which lands alongside D8 assembly.
    #[test]
    fn run_full_cycle_without_panic() {
        let data = [
            0xC0, 0x04, 0x23, 0xAA, 0x55, 0xFF, 0x7F, 0x00, 0x12, 0x34,
        ];
        let out = decode_codeblock(&data, 4, 4, Subband::HL, 3, 4).unwrap();
        assert_eq!(out.coeffs.len(), 16);
        assert_eq!(out.width, 4);
        assert_eq!(out.height, 4);
    }
}
}
