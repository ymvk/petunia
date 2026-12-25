// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Lossy WebP (VP8) reconstruction kernels: the inverse transform of 4x4
//! blocks, the prediction of 4x4 luma subblocks, the loop filter across an
//! edge, and the conversion of the decoded planes to RGB.
//!
//! # Inverse transform
//!
//! The transform multiplies by `sqrt(2) cos(pi/8)` and `sqrt(2) sin(pi/8)`;
//! `scale(x, k)` takes `x` times `1 + k / 2^16` with the two constants below.
//! The arithmetic runs in 16-bit lanes that wrap. For the coefficients a valid
//! stream holds this is exactly the format's 32-bit transform; for a damaged
//! one every path here still gives the same pixels. The columns are
//! transformed first, then the rows, with a transpose between; the rounding is
//! folded into the first coefficient. Four blocks go at once, and their
//! residuals come out as two byte arrays, what they add to a pixel and what
//! they take off, so that adding them is two saturating operations.
//!
//! # Subblock prediction
//!
//! [`predict_subblocks`] predicts a macroblock's 16 luma subblocks one after
//! the other, each from the reconstructed pixels of those before it. Every
//! directional mode picks its pixels from the same few averages along the
//! subblock's edge, so a mode is a set of table lookups (`source` says which)
//! and there is no branch on it.
//!
//! # Colour
//!
//! [`halves_to_rgb`] and [`halves_to_rgba`] convert a row of luma, and chroma
//! at half its size, to packed red, green and blue. Each output row takes its
//! chroma from the two nearest chroma rows, the nearer weighted three times
//! the farther, and across the row from the two nearest chroma columns
//! likewise: weights 9, 3, 3 and 1 in sixteenths. That is what the format's
//! reference decoder does by default, so the output matches it byte for byte.
//! The matrix is BT.601's for studio-range luma; its weights are integers over
//! 2^14, and each sample times weight is cut to 8 fractional bits before the
//! sums, which is the rounding the output must match. The vector forms keep
//! those products in 16-bit lanes, exactly: x86 multiplies the sample, moved
//! up a byte, and keeps the upper 16 bits; NEON splits each weight into its
//! two bytes.
//!
//! # Loop filter
//!
//! The filter works on 16 positions along an edge at once, as eight rows of
//! lanes: the pixels `p3 p2 p1 p0` before the edge and `q0 q1 q2 q3` after
//! it. [`filter_horizontal`] and [`filter_vertical`] filter an edge of a
//! plane in place, loading rows as lanes or transposing 16 rows of eight
//! bytes into lanes and back; the `_pair` forms take eight positions from
//! each of two planes; [`filter_lanes`] filters lanes already gathered. The
//! arithmetic is the format's: pixels as signed bytes (less 128), every
//! clamp a saturating byte operation, and 16-bit products only for the
//! macroblock filter's taps. Each lane applies its own tests and keeps the
//! variant they pick, so there are no branches.

#![allow(unsafe_code)]

/// `round((sqrt(2) cos(pi/8) - 1) * 2^16)`.
const COS_LESS_ONE: i16 = 20091;
/// `round(sqrt(2) sin(pi/8) * 2^16) - 2^16`.
const SIN_LESS_ONE: i16 = -30068;
/// Added to the first coefficient so the final `>> 3` rounds: it reaches
/// every one of the 16 sums once.
const ROUNDING: i16 = 4;

/// The residuals four 4x4 blocks of coefficients stand for, each block and its residuals in raster order: what they add to
/// a pixel in `more` and what they take off in `less`, cut to a byte, which leaves the sum with any pixel as it was once
/// that is cut to a byte too.
pub fn residuals_of_blocks(blocks: &[i16; 64], more: &mut [u8; 64], less: &mut [u8; 64]) {
    residuals::<false>(blocks, more, less);
}

/// As [`residuals_of_blocks`] with the residuals of all four in the raster order of the eight-pixel square they make.
pub fn residuals_of_square(blocks: &[i16; 64], more: &mut [u8; 64], less: &mut [u8; 64]) {
    residuals::<true>(blocks, more, less);
}

fn residuals<const SQUARE: bool>(blocks: &[i16; 64], more: &mut [u8; 64], less: &mut [u8; 64]) {
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above.
        unsafe { residuals_avx2::<SQUARE>(blocks, more, less) };
    } else {
        // SAFETY: SSE2 is part of the x86_64 baseline.
        unsafe { residuals_sse2::<SQUARE>(blocks, more, less) };
    }
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    // SAFETY: NEON is part of the aarch64 baseline.
    unsafe {
        residuals_neon::<SQUARE>(blocks, more, less)
    };
    #[cfg(any(not(any(target_arch = "x86_64", target_arch = "aarch64")), petunia_force_scalar))]
    residuals_scalar::<SQUARE>(blocks, more, less);
}

/// `x` times `1 + less_one / 2^16`.
#[cfg(any(test, not(any(target_arch = "x86_64", target_arch = "aarch64")), petunia_force_scalar))]
#[inline(always)]
fn scale(x: i16, less_one: i16) -> i16 {
    x.wrapping_add(((i32::from(x) * i32::from(less_one)) >> 16) as i16)
}

/// The scalar form, also the reference the vector forms are checked against.
#[cfg(any(test, not(any(target_arch = "x86_64", target_arch = "aarch64")), petunia_force_scalar))]
fn residuals_scalar<const SQUARE: bool>(blocks: &[i16; 64], more: &mut [u8; 64], less: &mut [u8; 64]) {
    // One dimension over the four rows of a block, transposed on the way out, so that twice is the whole transform.
    let pass = |m: [i16; 16]| -> [i16; 16] {
        let mut out = [0; 16];
        for c in 0..4 {
            let [x0, x1, x2, x3] = [m[c], m[4 + c], m[8 + c], m[12 + c]];
            let (sum, diff) = (x0.wrapping_add(x2), x0.wrapping_sub(x2));
            let near = scale(x1, SIN_LESS_ONE).wrapping_sub(scale(x3, COS_LESS_ONE));
            let far = scale(x1, COS_LESS_ONE).wrapping_add(scale(x3, SIN_LESS_ONE));
            out[4 * c..4 * c + 4].copy_from_slice(&[
                sum.wrapping_add(far),
                diff.wrapping_add(near),
                diff.wrapping_sub(near),
                sum.wrapping_sub(far),
            ]);
        }
        out
    };
    for (b, &block) in blocks.as_chunks::<16>().0.iter().enumerate() {
        let mut block = block;
        block[0] = block[0].saturating_add(ROUNDING);
        for (i, v) in pass(pass(block)).into_iter().enumerate() {
            let at = if SQUARE { 32 * (b / 2) + 4 * (b % 2) + 8 * (i / 4) + i % 4 } else { 16 * b + i };
            (more[at], less[at]) = ((v >> 3).clamp(0, 255) as u8, -(v >> 3).clamp(-255, 0) as u8);
        }
    }
}

/// The transform on x86_64 for any register width. Each 16-byte lane works on two blocks of its own, `a` and `b`, held as
/// two rows a register: `[a01, a23, b01, b23]`. The bytes to add come back in the first two registers, those to take off in
/// the last two: `a` then `b`, or the top four rows of the square they make and the low four.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
macro_rules! transform_lanes {
    ($name:ident, $feature:literal, $reg:ident, $first:expr, $set:ident, $add:ident, $adds:ident, $sub:ident, $mulhi:ident, $sra:ident, $packus:ident, $zero:ident,
     [$lo16:ident, $hi16:ident, $lo32:ident, $hi32:ident, $lo64:ident, $hi64:ident]) => {
        #[target_feature(enable = $feature)]
        #[inline]
        fn $name<const SQUARE: bool>(
            [a01, a23, b01, b23]: [std::arch::x86_64::$reg; 4],
        ) -> [std::arch::x86_64::$reg; 4] {
            use std::arch::x86_64::*;
            let (cos, sin) = ($set(COS_LESS_ONE), $set(SIN_LESS_ONE));
            let scale = |x, less_one| $add(x, $mulhi(x, less_one));
            // One dimension over the blocks' rows, transposed on the way out into the layout it takes.
            let pass = |[a01, a23, b01, b23]: [$reg; 4]| {
                let (x0, x1, x2, x3) = ($lo64(a01, b01), $hi64(a01, b01), $lo64(a23, b23), $hi64(a23, b23));
                let (sum, diff) = ($add(x0, x2), $sub(x0, x2));
                let near = $sub(scale(x1, sin), scale(x3, cos));
                let far = $add(scale(x1, cos), scale(x3, sin));
                let (y0, y1, y2, y3) = ($add(sum, far), $add(diff, near), $sub(diff, near), $sub(sum, far));
                let (a_top, a_low) = ($lo16(y0, y1), $lo16(y2, y3));
                let (b_top, b_low) = ($hi16(y0, y1), $hi16(y2, y3));
                [$lo32(a_top, a_low), $hi32(a_top, a_low), $lo32(b_top, b_low), $hi32(b_top, b_low)]
            };
            // The rounding goes into each block's first coefficient only.
            let [a01, a23, b01, b23] =
                pass(pass([$adds(a01, $first), a23, $adds(b01, $first), b23])).map(|v| $sra::<3>(v));
            let minus = |v| $sub($zero(), v);
            let (more_a, more_b) = ($packus(a01, a23), $packus(b01, b23));
            let (less_a, less_b) = ($packus(minus(a01), minus(a23)), $packus(minus(b01), minus(b23)));
            if SQUARE {
                [$lo32(more_a, more_b), $hi32(more_a, more_b), $lo32(less_a, less_b), $hi32(less_a, less_b)]
            } else {
                [more_a, more_b, less_a, less_b]
            }
        }
    };
}
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
transform_lanes!(
    two_blocks,
    "sse2",
    __m128i,
    _mm_set_epi64x(0, ROUNDING as i64),
    _mm_set1_epi16,
    _mm_add_epi16,
    _mm_adds_epi16,
    _mm_sub_epi16,
    _mm_mulhi_epi16,
    _mm_srai_epi16,
    _mm_packus_epi16,
    _mm_setzero_si128,
    [
        _mm_unpacklo_epi16,
        _mm_unpackhi_epi16,
        _mm_unpacklo_epi32,
        _mm_unpackhi_epi32,
        _mm_unpacklo_epi64,
        _mm_unpackhi_epi64
    ]
);
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
transform_lanes!(
    four_blocks,
    "avx2",
    __m256i,
    _mm256_set_epi64x(0, ROUNDING as i64, 0, ROUNDING as i64),
    _mm256_set1_epi16,
    _mm256_add_epi16,
    _mm256_adds_epi16,
    _mm256_sub_epi16,
    _mm256_mulhi_epi16,
    _mm256_srai_epi16,
    _mm256_packus_epi16,
    _mm256_setzero_si256,
    [
        _mm256_unpacklo_epi16,
        _mm256_unpackhi_epi16,
        _mm256_unpacklo_epi32,
        _mm256_unpackhi_epi32,
        _mm256_unpacklo_epi64,
        _mm256_unpackhi_epi64
    ]
);

/// # Safety
///
/// The CPU must support SSE2.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "sse2")]
unsafe fn residuals_sse2<const SQUARE: bool>(blocks: &[i16; 64], more: &mut [u8; 64], less: &mut [u8; 64]) {
    use std::arch::x86_64::*;
    for (half, pair) in blocks.as_chunks::<32>().0.iter().enumerate() {
        // SAFETY: two blocks are four registers, their residuals two of each kind, from byte 32 of `more` and of `less` on
        // for the second two.
        unsafe {
            let p = pair.as_ptr().cast::<__m128i>();
            let out = two_blocks::<SQUARE>(std::array::from_fn(|k| _mm_loadu_si128(p.add(k))));
            for (k, &v) in out.iter().enumerate() {
                let to = if k < 2 { more.as_mut_ptr() } else { less.as_mut_ptr() };
                _mm_storeu_si128(to.cast::<__m128i>().add(2 * half + k % 2), v);
            }
        }
    }
}

/// # Safety
///
/// The CPU must support AVX2.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "avx2")]
unsafe fn residuals_avx2<const SQUARE: bool>(blocks: &[i16; 64], more: &mut [u8; 64], less: &mut [u8; 64]) {
    use std::arch::x86_64::*;
    let p = blocks.as_ptr().cast::<__m128i>();
    // SAFETY: the four blocks are eight 16-byte halves, the first two blocks loaded into the low lanes and the last two into
    // the high ones; `more` and `less` are two registers each.
    unsafe {
        let [a, b, c, d] = four_blocks::<SQUARE>(std::array::from_fn(|k| {
            _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_loadu_si128(p.add(k))),
                _mm_loadu_si128(p.add(k + 4)),
            )
        }));
        for (to, a, b) in [(more, a, b), (less, c, d)] {
            let to = to.as_mut_ptr().cast::<__m256i>();
            _mm256_storeu_si256(to, _mm256_permute2x128_si256::<0x20>(a, b));
            _mm256_storeu_si256(to.add(1), _mm256_permute2x128_si256::<0x31>(a, b));
        }
    }
}

/// # Safety
///
/// The CPU must support NEON.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
#[target_feature(enable = "neon")]
unsafe fn residuals_neon<const SQUARE: bool>(blocks: &[i16; 64], more: &mut [u8; 64], less: &mut [u8; 64]) {
    use std::arch::aarch64::*;
    // `x` plus the high half of its product with `less_one`, which is half of twice the product's.
    let scale = |x: int16x8_t, less_one: i16| vsraq_n_s16::<1>(x, vqdmulhq_n_s16(x, less_one));
    let (lo64, hi64) = (
        |a, b| vreinterpretq_s16_s64(vzip1q_s64(vreinterpretq_s64_s16(a), vreinterpretq_s64_s16(b))),
        |a, b| vreinterpretq_s16_s64(vzip2q_s64(vreinterpretq_s64_s16(a), vreinterpretq_s64_s16(b))),
    );
    let (lo32, hi32) = (
        |a, b| vreinterpretq_s16_s32(vzip1q_s32(vreinterpretq_s32_s16(a), vreinterpretq_s32_s16(b))),
        |a, b| vreinterpretq_s16_s32(vzip2q_s32(vreinterpretq_s32_s16(a), vreinterpretq_s32_s16(b))),
    );
    // One dimension over the rows of two blocks held as `[a01, a23, b01, b23]`, two rows a register, transposed on the way
    // out into the layout it takes.
    let pass = |[a01, a23, b01, b23]: [int16x8_t; 4]| {
        let (x0, x1, x2, x3) = (lo64(a01, b01), hi64(a01, b01), lo64(a23, b23), hi64(a23, b23));
        let (sum, diff) = (vaddq_s16(x0, x2), vsubq_s16(x0, x2));
        let near = vsubq_s16(scale(x1, SIN_LESS_ONE), scale(x3, COS_LESS_ONE));
        let far = vaddq_s16(scale(x1, COS_LESS_ONE), scale(x3, SIN_LESS_ONE));
        let (y0, y1, y2, y3) = (vaddq_s16(sum, far), vaddq_s16(diff, near), vsubq_s16(diff, near), vsubq_s16(sum, far));
        let (a_top, a_low) = (vzip1q_s16(y0, y1), vzip1q_s16(y2, y3));
        let (b_top, b_low) = (vzip2q_s16(y0, y1), vzip2q_s16(y2, y3));
        [lo32(a_top, a_low), hi32(a_top, a_low), lo32(b_top, b_low), hi32(b_top, b_low)]
    };
    // The rounding goes into each block's first coefficient only.
    let first = vsetq_lane_s16::<0>(ROUNDING, vdupq_n_s16(0));
    let halves = more.as_chunks_mut::<32>().0.iter_mut().zip(less.as_chunks_mut::<32>().0);
    for (pair, (more, less)) in blocks.as_chunks::<32>().0.iter().zip(halves) {
        // SAFETY: two blocks are four registers, their residuals two of each kind.
        unsafe {
            let [a01, a23, b01, b23]: [int16x8_t; 4] = std::array::from_fn(|k| vld1q_s16(pair.as_ptr().add(8 * k)));
            let out =
                pass(pass([vqaddq_s16(a01, first), a23, vqaddq_s16(b01, first), b23])).map(|v| vshrq_n_s16::<3>(v));
            for (to, [a01, a23, b01, b23]) in [(more, out), (less, out.map(|v| vnegq_s16(v)))] {
                let (a, b) = (vqmovun_high_s16(vqmovun_s16(a01), a23), vqmovun_high_s16(vqmovun_s16(b01), b23));
                let (wide_a, wide_b) = (vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b));
                let square = (
                    vreinterpretq_u8_u32(vzip1q_u32(wide_a, wide_b)),
                    vreinterpretq_u8_u32(vzip2q_u32(wide_a, wide_b)),
                );
                let (a, b) = if SQUARE { square } else { (a, b) };
                vst1q_u8(to.as_mut_ptr(), a);
                vst1q_u8(to.as_mut_ptr().add(16), b);
            }
        }
    }
}

/// The ten ways to predict a 4x4 luma subblock, in the order RFC 6386 (section 12.3) numbers them.
const MODES: usize = 10;

/// Where a predicted pixel comes from: a mode's pixels are picked from averages along the edge. The edge runs from the
/// bottom of the column to the left (0 to 3) through the corner (4) to the eight pixels above and above-right (5 to 12),
/// and its two ends repeat.
#[derive(Clone, Copy)]
enum Source {
    /// The mean of three edge pixels around this one, the middle one counted twice.
    Three(usize),
    /// The mean of this edge pixel and the next.
    Two(usize),
    /// This edge pixel.
    Edge(usize),
    /// The mean of the four pixels to the left and the four above.
    Mean,
}

/// Where mode `mode` takes the pixel at row `r`, column `c` from. "True motion" (1) takes the pixel to the left of the row,
/// to which it then adds the difference between the pixel above the column and the corner.
const fn source(mode: usize, r: usize, c: usize) -> Source {
    use Source::*;
    match mode {
        0 => Mean,
        1 => Edge(3 - r),
        2 => Three(5 + c),
        3 => Three(3 - r),
        4 => Three(6 + r + c),
        5 => Three(4 + c - r),
        // Half a step down a row for each column: the averages of two and of three take turns, and past the corner the
        // pixels follow the column to the left.
        6 if 2 * c < r => Three(5 + 2 * c - r),
        6 if r.is_multiple_of(2) => Two(4 + c - r / 2),
        6 => Three(4 + c - r / 2),
        // The same down to the left, but for two pixels at the far end.
        7 if c == 3 && r >= 2 => Three(8 + r),
        7 if r.is_multiple_of(2) => Two(5 + c + r / 2),
        7 => Three(6 + c + r / 2),
        // Mode 6 with rows and columns swapped, along the column to the left.
        8 if 2 * r < c => Three(3 + c - 2 * r),
        8 if c.is_multiple_of(2) => Two(3 + c / 2 - r),
        8 => Three(4 + c / 2 - r),
        // Up the column to the left, ending on its last pixel.
        _ if 2 * r + c >= 6 => Edge(0),
        _ if c.is_multiple_of(2) => Two(2 - r - c / 2),
        _ => Three(2 - r - c / 2),
    }
}

/// The lookups that make a mode's 16 pixels: for each source, where a pixel comes from in it, or [`NONE`]. The pixels are
/// the lookups' sum, and then "true motion" adds `above` and takes off `corner`, both edge pixels.
#[repr(align(32))]
struct Picks {
    three: [u8; 16],
    two: [u8; 16],
    edge: [u8; 16],
    mean: [u8; 16],
    above: [u8; 16],
    corner: [u8; 16],
}

/// An index past every source, for which a lookup gives zero.
const NONE: u8 = 0x80;

static PICKS: [Picks; MODES] = {
    const EMPTY: Picks = Picks {
        three: [NONE; 16],
        two: [NONE; 16],
        edge: [NONE; 16],
        mean: [NONE; 16],
        above: [NONE; 16],
        corner: [NONE; 16],
    };
    let (mut all, mut mode) = ([EMPTY; MODES], 0);
    while mode < MODES {
        let mut i = 0;
        while i < 16 {
            let to = &mut all[mode];
            match source(mode, i / 4, i % 4) {
                Source::Three(q) => to.three[i] = q as u8,
                Source::Two(q) => to.two[i] = q as u8,
                Source::Edge(q) => to.edge[i] = q as u8,
                Source::Mean => to.mean[i] = 0,
            }
            if mode == 1 {
                (to.above[i], to.corner[i]) = (5 + (i % 4) as u8, 4);
            }
            i += 1;
        }
        mode += 1;
    }
    all
};

/// What a macroblock's residuals add to its pixels and what they take off, each cut to a byte, a row of four blocks at a
/// time.
pub struct Residuals<'a> {
    pub more: &'a [[u8; 64]; 4],
    pub less: &'a [[u8; 64]; 4],
}

/// Predict the 16 luma subblocks of a macroblock and add their residuals. `modes` and the residuals come in raster order;
/// `corner` and `above` are the pixels over the macroblock, with the four above-right that the last subblock of every row
/// reads. `left` is the column to its left, and becomes its own last column.
///
/// # Panics
///
/// When a mode is not below ten.
pub fn predict_subblocks(
    corner: u8,
    above: &[u8; 20],
    left: &mut [u8; 16],
    modes: &[u8; 16],
    residuals: Residuals,
    out: &mut [u8; 256],
) {
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above.
        unsafe { subblocks_avx2(corner, above, left, modes, residuals, out) };
    } else {
        subblocks_scalar(corner, above, left, modes, residuals, out);
    }
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    // SAFETY: NEON is part of the aarch64 baseline.
    unsafe {
        subblocks_neon(corner, above, left, modes, residuals, out)
    };
    #[cfg(any(not(any(target_arch = "x86_64", target_arch = "aarch64")), petunia_force_scalar))]
    subblocks_scalar(corner, above, left, modes, residuals, out);
}

/// The scalar form, also the reference the vector forms are checked against.
#[cfg_attr(all(target_arch = "aarch64", not(test), not(petunia_force_scalar)), allow(dead_code))]
fn subblocks_scalar(
    corner: u8,
    above: &[u8; 20],
    left: &mut [u8; 16],
    modes: &[u8; 16],
    residuals: Residuals,
    out: &mut [u8; 256],
) {
    // The row above the subblocks, from its corner to the four pixels above-right.
    let mut line = [0; 21];
    line[0] = corner;
    line[1..].copy_from_slice(above);
    for (n, &mode) in modes.iter().enumerate() {
        let (r, c, p) = (n / 4, n % 4, &PICKS[usize::from(mode)]);
        let at = 64 * r + 4 * c;
        let mut edge = [0; 16];
        for (k, e) in edge[..4].iter_mut().enumerate() {
            *e = if c == 0 { left[4 * r + 3 - k] } else { out[at + 16 * (3 - k) - 1] };
        }
        edge[4..13].copy_from_slice(&line[4 * c..4 * c + 9]);
        let e = |q: usize| u16::from(edge[q.min(12)]);
        let three: [u8; 16] = std::array::from_fn(|q| ((e(q.saturating_sub(1)) + 2 * e(q) + e(q + 1) + 2) >> 2) as u8);
        let two: [u8; 16] = std::array::from_fn(|q| ((e(q) + e(q + 1) + 1) >> 1) as u8);
        let mean = [((e(0) + e(1) + e(2) + e(3) + e(5) + e(6) + e(7) + e(8) + 4) >> 3) as u8];
        for i in 0..16 {
            let pick = |from: &[u8], index: &[u8; 16]| from.get(usize::from(index[i])).copied().unwrap_or(0);
            let flat = pick(&three, &p.three) + pick(&two, &p.two) + pick(&edge, &p.edge) + pick(&mean, &p.mean);
            let (above, corner) = (pick(&edge, &p.above), pick(&edge, &p.corner));
            let pixel = flat.saturating_add(above.saturating_sub(corner)).saturating_sub(corner.saturating_sub(above));
            out[at + 16 * (i / 4) + i % 4] =
                pixel.saturating_add(residuals.more[r][16 * c + i]).saturating_sub(residuals.less[r][16 * c + i]);
        }
        if c == 3 {
            // The next row reads this one's bottom pixels, its corner from the column to the left.
            line[0] = left[4 * r + 3];
            line[1..17].copy_from_slice(&out[64 * r + 48..64 * r + 64]);
        }
    }
    for (r, l) in left.iter_mut().enumerate() {
        *l = out[16 * r + 15];
    }
}

/// Lookups that gather an edge's bytes. Row `r` of `UP` takes the four pixels to the left of subblock row `r`, lowest first,
/// and row `r` of `CORNER` the one over them into the last byte.
static UP: [[u8; 16]; 4] = {
    let (mut all, mut r) = ([[NONE; 16]; 4], 0);
    while r < 4 {
        let mut k = 0;
        while k < 4 {
            all[r][k] = (4 * r + 3 - k) as u8;
            k += 1;
        }
        r += 1;
    }
    all
};
static CORNER: [[u8; 16]; 4] = [[0; 16], [3; 16], [7; 16], [11; 16]];
/// A subblock's last column, lowest first, and highest first.
static LAST_UP: [u8; 16] = [15, 11, 7, 3, NONE, NONE, NONE, NONE, NONE, NONE, NONE, NONE, NONE, NONE, NONE, NONE];
static LAST_DOWN: [u8; 16] = [3, 7, 11, 15, 3, 7, 11, 15, 3, 7, 11, 15, 3, 7, 11, 15];
/// Each edge pixel's neighbours, the ends' own values standing in past them.
static BEFORE: [u8; 16] = [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 12];
static AFTER: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 12, 12, 12];

/// # Safety
///
/// The CPU must support AVX2.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "avx2")]
unsafe fn subblocks_avx2(
    corner: u8,
    above: &[u8; 20],
    left: &mut [u8; 16],
    modes: &[u8; 16],
    residuals: Residuals,
    out: &mut [u8; 256],
) {
    use std::arch::x86_64::*;
    // SAFETY: the load reads one 16-byte array.
    let load = |a: &[u8; 16]| unsafe { _mm_loadu_si128(a.as_ptr().cast()) };
    let look = |v: __m128i, index: &[u8; 16]| _mm_shuffle_epi8(v, load(index));
    let ones = _mm_set1_epi8(1);
    let (mut row, far) = (load(above[..16].try_into().unwrap()), load(above[4..].try_into().unwrap()));
    let far = _mm_srli_si128::<12>(far);
    let column = load(left);
    let mut last = _mm_setzero_si128();
    for r in 0..4 {
        let over = if r == 0 { _mm_set1_epi8(corner as i8) } else { look(column, &CORNER[r]) };
        let mut side = look(column, &UP[r]);
        // The edge of each subblock from its corner on, in place after four bytes for the column to its left.
        let edges = [
            _mm_alignr_epi8::<11>(row, over),
            _mm_slli_si128::<1>(row),
            _mm_srli_si128::<3>(row),
            _mm_alignr_epi8::<7>(far, row),
        ];
        let mut px = [_mm_setzero_si128(); 4];
        let (more, less) = (residuals.more[r].as_chunks::<16>().0, residuals.less[r].as_chunks::<16>().0);
        for c in 0..4 {
            let edge = _mm_blend_epi32::<1>(edges[c], side);
            let (before, after) = (look(edge, &BEFORE), look(edge, &AFTER));
            // The mean of the outer two rounded down, then that with the middle one rounded up.
            let outer = _mm_sub_epi8(_mm_avg_epu8(before, after), _mm_and_si128(_mm_xor_si128(before, after), ones));
            let (three, two) = (_mm_avg_epu8(edge, outer), _mm_avg_epu8(edge, after));
            // The low eight bytes: the four to the left, and the four above moved next to them.
            let sum = _mm_sad_epu8(_mm_blend_epi32::<1>(after, edge), _mm_setzero_si128());
            let mean = _mm_srli_epi16::<3>(_mm_add_epi16(sum, _mm_set1_epi16(4)));
            let p = &PICKS[usize::from(modes[4 * r + c])];
            let flat = _mm_or_si128(
                _mm_or_si128(look(three, &p.three), look(two, &p.two)),
                _mm_or_si128(look(edge, &p.edge), look(mean, &p.mean)),
            );
            let (a, b) = (look(edge, &p.above), look(edge, &p.corner));
            let pixels = _mm_subs_epu8(_mm_adds_epu8(flat, _mm_subs_epu8(a, b)), _mm_subs_epu8(b, a));
            px[c] = _mm_subs_epu8(_mm_adds_epu8(pixels, load(&more[c])), load(&less[c]));
            side = look(px[c], &LAST_UP);
        }
        last = _mm_alignr_epi8::<4>(look(px[3], &LAST_DOWN), last);
        let (a, b) = (_mm_unpacklo_epi32(px[0], px[1]), _mm_unpackhi_epi32(px[0], px[1]));
        let (c, d) = (_mm_unpacklo_epi32(px[2], px[3]), _mm_unpackhi_epi32(px[2], px[3]));
        let lines =
            [_mm_unpacklo_epi64(a, c), _mm_unpackhi_epi64(a, c), _mm_unpacklo_epi64(b, d), _mm_unpackhi_epi64(b, d)];
        for (to, &line) in out[64 * r..64 * r + 64].as_chunks_mut::<16>().0.iter_mut().zip(&lines) {
            // SAFETY: the store writes one 16-byte array.
            unsafe { _mm_storeu_si128(to.as_mut_ptr().cast(), line) };
        }
        row = lines[3];
    }
    // SAFETY: the store writes one 16-byte array.
    unsafe { _mm_storeu_si128(left.as_mut_ptr().cast(), last) };
}

/// # Safety
///
/// The CPU must support NEON.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
#[target_feature(enable = "neon")]
unsafe fn subblocks_neon(
    corner: u8,
    above: &[u8; 20],
    left: &mut [u8; 16],
    modes: &[u8; 16],
    residuals: Residuals,
    out: &mut [u8; 256],
) {
    use std::arch::aarch64::*;
    // SAFETY: the load reads one 16-byte array.
    let load = |a: &[u8; 16]| unsafe { vld1q_u8(a.as_ptr()) };
    let look = |v: uint8x16_t, index: &[u8; 16]| vqtbl1q_u8(v, load(index));
    let left_four = |edge: uint8x16_t, side: uint8x16_t| {
        vreinterpretq_u8_u32(vcopyq_laneq_u32::<0, 0>(vreinterpretq_u32_u8(edge), vreinterpretq_u32_u8(side)))
    };
    let (mut row, far) = (load(above[..16].try_into().unwrap()), load(above[4..].try_into().unwrap()));
    let zero = vdupq_n_u8(0);
    let far = vextq_u8::<12>(far, zero);
    let column = load(left);
    let mut last = zero;
    for r in 0..4 {
        let over = if r == 0 { vdupq_n_u8(corner) } else { look(column, &CORNER[r]) };
        let mut side = look(column, &UP[r]);
        // The edge of each subblock from its corner on, in place after four bytes for the column to its left.
        let edges =
            [vextq_u8::<11>(over, row), vextq_u8::<15>(zero, row), vextq_u8::<3>(row, zero), vextq_u8::<7>(row, far)];
        let mut px = [zero; 4];
        let (more, less) = (residuals.more[r].as_chunks::<16>().0, residuals.less[r].as_chunks::<16>().0);
        for c in 0..4 {
            let edge = left_four(edges[c], side);
            let (before, after) = (look(edge, &BEFORE), look(edge, &AFTER));
            // The mean of the outer two rounded down, then that with the middle one rounded up.
            let (three, two) = (vrhaddq_u8(edge, vhaddq_u8(before, after)), vrhaddq_u8(edge, after));
            // The low eight bytes: the four to the left, and the four above moved next to them.
            let sum = vaddlv_u8(vget_low_u8(left_four(after, edge)));
            let mean = vreinterpretq_u8_u16(vrshrq_n_u16::<3>(vdupq_n_u16(sum)));
            let p = &PICKS[usize::from(modes[4 * r + c])];
            let flat = vorrq_u8(
                vorrq_u8(look(three, &p.three), look(two, &p.two)),
                vorrq_u8(look(edge, &p.edge), look(mean, &p.mean)),
            );
            let (a, b) = (look(edge, &p.above), look(edge, &p.corner));
            let pixels = vqsubq_u8(vqaddq_u8(flat, vqsubq_u8(a, b)), vqsubq_u8(b, a));
            px[c] = vqsubq_u8(vqaddq_u8(pixels, load(&more[c])), load(&less[c]));
            side = look(px[c], &LAST_UP);
        }
        last = vextq_u8::<4>(last, look(px[3], &LAST_DOWN));
        let px = px.map(|v| vreinterpretq_u32_u8(v));
        let (a, b) = (vzip1q_u32(px[0], px[1]), vzip2q_u32(px[0], px[1]));
        let (c, d) = (vzip1q_u32(px[2], px[3]), vzip2q_u32(px[2], px[3]));
        let pair = |a: uint32x4_t, c: uint32x4_t| (vreinterpretq_u64_u32(a), vreinterpretq_u64_u32(c));
        let ((a, c), (b, d)) = (pair(a, c), pair(b, d));
        let lines =
            [vzip1q_u64(a, c), vzip2q_u64(a, c), vzip1q_u64(b, d), vzip2q_u64(b, d)].map(|v| vreinterpretq_u8_u64(v));
        for (to, &line) in out[64 * r..64 * r + 64].as_chunks_mut::<16>().0.iter_mut().zip(&lines) {
            // SAFETY: the store writes one 16-byte array.
            unsafe { vst1q_u8(to.as_mut_ptr(), line) };
        }
        row = lines[3];
    }
    // SAFETY: the store writes one 16-byte array.
    unsafe { vst1q_u8(left.as_mut_ptr(), last) };
}

/// Convert a row of luma `y` to packed red, green, blue in `out`, with chroma at half its width and height. `u` and `v`
/// each hold the plane's row nearer the output row, then the next nearest.
///
/// # Panics
///
/// When a chroma row holds less than one sample for two of `y`, or `out` is shorter than `3 * y.len()`.
pub fn halves_to_rgb(y: &[u8], u: [&[u8]; 2], v: [&[u8]; 2], out: &mut [u8]) {
    halves::<3>(y, u, v, out, false);
}

/// As [`halves_to_rgb`] into four-byte pixels: alpha is set to 255 when `opaque`, and otherwise left as it is.
///
/// # Panics
///
/// When a chroma row holds less than one sample for two of `y`, or `out` is shorter than `4 * y.len()`.
pub fn halves_to_rgba(y: &[u8], u: [&[u8]; 2], v: [&[u8]; 2], out: &mut [u8], opaque: bool) {
    halves::<4>(y, u, v, out, opaque);
}

fn halves<const N: usize>(y: &[u8], u: [&[u8]; 2], v: [&[u8]; 2], out: &mut [u8], opaque: bool) {
    let n = y.len().div_ceil(2);
    let (u, v, out) = (u.map(|c| &c[..n]), v.map(|c| &c[..n]), &mut out[..N * y.len()]);
    // The pixels between two chroma columns, in pairs; the vector forms do all of them or none.
    let pairs = y.len().saturating_sub(1) / 2;
    let done = pairs >= STEP && pairs_vector::<N>(pairs, y, u, v, out, opaque);
    halves_scalar::<N>(y, u, v, out, opaque, if done { pairs } else { 0 });
}

/// Pairs of pixels the vector forms take at a time.
const STEP: usize = 16;

/// The scalar form, also the reference the vector forms are checked against, without the first `done` pairs.
fn halves_scalar<const N: usize>(y: &[u8], u: [&[u8]; 2], v: [&[u8]; 2], out: &mut [u8], opaque: bool, done: usize) {
    let times = |v: i32, c: i32| (v * c) >> 8;
    let c = |v: i32| (v >> 6).clamp(0, 255) as u8;
    let mut put = |x: usize, u: i32, v: i32| {
        let (px, luma) = (&mut out[N * x..N * x + N], times(i32::from(y[x]), 19077));
        px[0] = c(luma + times(v, 26149) - 14234);
        px[1] = c(luma - times(u, 6419) - times(v, 13320) + 8708);
        px[2] = c(luma + times(u, 33050) - 17685);
        if N == 4 && opaque {
            px[3] = 255;
        }
    };
    // A chroma column blended down, three parts of the nearer row to one of the other; then two columns blended across for
    // a pixel, three parts of the nearer to one of the other. A pixel at either end has one column only.
    let down = |c: [&[u8]; 2], i: usize| 3 * i32::from(c[0][i]) + i32::from(c[1][i]);
    let across = |c: [&[u8]; 2], near: usize, far: usize| (3 * down(c, near) + down(c, far) + 8) >> 4;
    let alone = |c: [&[u8]; 2], i: usize| (down(c, i) + 2) >> 2;
    if let Some(last) = y.len().checked_sub(1) {
        put(0, alone(u, 0), alone(v, 0));
        for i in done..last / 2 {
            put(2 * i + 1, across(u, i, i + 1), across(v, i, i + 1));
            put(2 * i + 2, across(u, i + 1, i), across(v, i + 1, i));
        }
        if last % 2 == 1 {
            put(last, alone(u, last / 2), alone(v, last / 2));
        }
    }
}

/// Convert `pairs` pairs of pixels, at least [`STEP`], from the second pixel on, where the CPU can; returns whether it
/// did. The last step may overlap the one before.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
fn pairs_vector<const N: usize>(
    pairs: usize,
    y: &[u8],
    u: [&[u8]; 2],
    v: [&[u8]; 2],
    out: &mut [u8],
    opaque: bool,
) -> bool {
    let avx2 = std::is_x86_feature_detected!("avx2");
    if avx2 {
        // SAFETY: AVX2 checked, and [`halves`] cut every slice to the row's length.
        unsafe { pairs_avx2::<N>(pairs, y, u, v, out, opaque) };
    }
    avx2
}

/// Channel `c` of a lane's 16 pixels, the even ones first, in the order its three outputs take them. Pixel `i` goes to byte
/// `3 i + c`, and 3 has an inverse modulo 16, so one order serves all three.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
const fn order(c: usize) -> [u8; 16] {
    let (mut m, mut i) = ([0; 16], 0);
    while i < 16 {
        m[(3 * i + c) % 16] = (i / 2 + 8 * (i % 2)) as u8;
        i += 1;
    }
    m
}
/// For output `k` of a lane's three, 0xFF at the bytes that come from channel `c`: byte `j` is byte `16 k + j` of the
/// lane's 48.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
const fn from(k: usize, c: usize) -> [u8; 16] {
    let (mut m, mut j) = ([0; 16], 0);
    while j < 16 {
        m[j] = if (16 * k + j) % 3 == c { 0xFF } else { 0 };
        j += 1;
    }
    m
}
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
static ORDER: [[u8; 16]; 3] = [order(0), order(1), order(2)];
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
static FROM: [[[u8; 16]; 2]; 3] = [[from(0, 1), from(0, 2)], [from(1, 1), from(1, 2)], [from(2, 1), from(2, 2)]];

/// # Safety
///
/// The CPU must support AVX2. `pairs` is at least [`STEP`]; `y` holds a pixel and `pairs` pairs, each chroma row one sample
/// more than `pairs`, and `out` `N` bytes for each of `y`.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "avx2")]
unsafe fn pairs_avx2<const N: usize>(
    pairs: usize,
    y: &[u8],
    u: [&[u8]; 2],
    v: [&[u8]; 2],
    out: &mut [u8],
    opaque: bool,
) {
    use std::arch::x86_64::*;
    let k = |c: u16| _mm256_set1_epi16(c as i16);
    // SAFETY: a step at `i`, at most `pairs - 16`, reads 32 of `y` from `1 + 2 i` and 16 of each chroma row from `i` and from
    // `i + 1`, and reads and writes `32 N` bytes of `out` from pixel `1 + 2 i`.
    unsafe {
        let both = |m: &[u8; 16]| _mm256_broadcastsi128_si256(_mm_loadu_si128(m.as_ptr().cast()));
        let order = [both(&ORDER[0]), both(&ORDER[1]), both(&ORDER[2])];
        let from = [0, 1, 2].map(|k: usize| [both(&FROM[k][0]), both(&FROM[k][1])]);
        let upper = k(0xFF00);
        let down = |c: [&[u8]; 2], i: usize| {
            let [near, far] = c.map(|row| _mm256_cvtepu8_epi16(_mm_loadu_si128(row.as_ptr().add(i).cast())));
            _mm256_add_epi16(_mm256_add_epi16(near, far), _mm256_add_epi16(near, near))
        };
        // The chroma of the pairs' first pixels, then of their second ones, each in the upper byte of its 16 bits.
        let across = |c: [&[u8]; 2], i: usize| {
            let (a, b) = (down(c, i), down(c, i + 1));
            let sum = _mm256_add_epi16(_mm256_add_epi16(a, b), k(8));
            [a, b]
                .map(|x| _mm256_and_si256(_mm256_slli_epi16::<4>(_mm256_add_epi16(sum, _mm256_add_epi16(x, x))), upper))
        };
        let mut i = 0;
        while i < pairs {
            let luma = _mm256_loadu_si256(y.as_ptr().add(1 + 2 * i).cast());
            let luma = [_mm256_slli_epi16::<8>(luma), _mm256_and_si256(luma, upper)];
            let (u, v) = (across(u, i), across(v, i));
            let colours = |p: usize| {
                let (y, u, v) = (_mm256_mulhi_epu16(luma[p], k(19077)), u[p], v[p]);
                let red = _mm256_sub_epi16(_mm256_add_epi16(y, _mm256_mulhi_epu16(v, k(26149))), k(14234));
                let green = _mm256_add_epi16(_mm256_mulhi_epu16(u, k(6419)), _mm256_mulhi_epu16(v, k(13320)));
                let green = _mm256_sub_epi16(_mm256_add_epi16(y, k(8708)), green);
                // Blue's sum needs all 16 bits; its offset saturates at zero.
                let blue = _mm256_subs_epu16(_mm256_add_epi16(y, _mm256_mulhi_epu16(u, k(33050))), k(17685));
                [_mm256_srai_epi16::<6>(red), _mm256_srai_epi16::<6>(green), _mm256_srli_epi16::<6>(blue)]
            };
            let ([r0, g0, b0], [r1, g1, b1]) = (colours(0), colours(1));
            // Sixteen pixels a lane, the pairs' first ones in its low half.
            let (r, g, b) = (_mm256_packus_epi16(r0, r1), _mm256_packus_epi16(g0, g1), _mm256_packus_epi16(b0, b1));
            let to = out.as_mut_ptr().add(N * (1 + 2 * i)).cast::<__m256i>();
            if N == 3 {
                let (r, g, b) = (
                    _mm256_shuffle_epi8(r, order[0]),
                    _mm256_shuffle_epi8(g, order[1]),
                    _mm256_shuffle_epi8(b, order[2]),
                );
                let part = |k: usize| _mm256_blendv_epi8(_mm256_blendv_epi8(r, g, from[k][0]), b, from[k][1]);
                let (p, q, s) = (part(0), part(1), part(2));
                _mm256_storeu_si256(to, _mm256_permute2x128_si256::<0x20>(p, q));
                _mm256_storeu_si256(to.add(1), _mm256_permute2x128_si256::<0x30>(s, p));
                _mm256_storeu_si256(to.add(2), _mm256_permute2x128_si256::<0x31>(q, s));
            } else {
                // Red with green and blue with alpha, for the pairs' first pixels and for their second ones.
                let alpha = _mm256_set1_epi8(-1);
                let (rg0, rg1) = (_mm256_unpacklo_epi8(r, g), _mm256_unpackhi_epi8(r, g));
                let (ba0, ba1) = (_mm256_unpacklo_epi8(b, alpha), _mm256_unpackhi_epi8(b, alpha));
                // Whole pixels, four a lane: the first ones of pairs 0 to 3, then of 4 to 7, and the second ones likewise.
                let (p0, p4) = (_mm256_unpacklo_epi16(rg0, ba0), _mm256_unpackhi_epi16(rg0, ba0));
                let (q0, q4) = (_mm256_unpacklo_epi16(rg1, ba1), _mm256_unpackhi_epi16(rg1, ba1));
                let (a, b) = (_mm256_unpacklo_epi32(p0, q0), _mm256_unpackhi_epi32(p0, q0));
                let (c, d) = (_mm256_unpacklo_epi32(p4, q4), _mm256_unpackhi_epi32(p4, q4));
                let parts = [
                    _mm256_permute2x128_si256::<0x20>(a, b),
                    _mm256_permute2x128_si256::<0x20>(c, d),
                    _mm256_permute2x128_si256::<0x31>(a, b),
                    _mm256_permute2x128_si256::<0x31>(c, d),
                ];
                for (n, &new) in parts.iter().enumerate() {
                    let kept = _mm256_loadu_si256(to.add(n));
                    let whole = if opaque {
                        new
                    } else {
                        _mm256_blendv_epi8(new, kept, _mm256_set1_epi32(0xFF00_0000u32 as i32))
                    };
                    _mm256_storeu_si256(to.add(n), whole);
                }
            }
            i = if i + STEP == pairs { pairs } else { (i + STEP).min(pairs - STEP) };
        }
    }
}

/// Convert `pairs` pairs of pixels, at least [`STEP`], from the second pixel on; returns that it did. The last step may
/// overlap the one before.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
fn pairs_vector<const N: usize>(
    pairs: usize,
    y: &[u8],
    u: [&[u8]; 2],
    v: [&[u8]; 2],
    out: &mut [u8],
    opaque: bool,
) -> bool {
    // SAFETY: NEON is part of the aarch64 baseline, and [`halves`] cut every slice to the row's length.
    unsafe { pairs_neon::<N>(pairs, y, u, v, out, opaque) };
    true
}

/// # Safety
///
/// The CPU must support NEON. `pairs` is at least [`STEP`]; `y` holds a pixel and `pairs` pairs, each chroma row one sample
/// more than `pairs`, and `out` `N` bytes for each of `y`.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
#[target_feature(enable = "neon")]
unsafe fn pairs_neon<const N: usize>(
    pairs: usize,
    y: &[u8],
    u: [&[u8]; 2],
    v: [&[u8]; 2],
    out: &mut [u8],
    opaque: bool,
) {
    use std::arch::aarch64::*;
    let mut i = 0;
    while i < pairs {
        // SAFETY: `i` is at most `pairs - 16`: this reads 16 of a chroma row from `i` and from `i + 1`.
        let across = |c: [&[u8]; 2]| unsafe {
            let down = |i: usize| {
                let (near, far, three) =
                    (vld1q_u8(c[0].as_ptr().add(i)), vld1q_u8(c[1].as_ptr().add(i)), vdupq_n_u8(3));
                (
                    vaddw_u8(vmull_u8(vget_low_u8(near), vget_low_u8(three)), vget_low_u8(far)),
                    vaddw_high_u8(vmull_high_u8(near, three), far),
                )
            };
            let (a, b) = (down(i), down(i + 1));
            let nearer = |a: (uint16x8_t, uint16x8_t), b: (uint16x8_t, uint16x8_t)| {
                vrshrn_high_n_u16::<4>(vrshrn_n_u16::<4>(vmlaq_n_u16(b.0, a.0, 3)), vmlaq_n_u16(b.1, a.1, 3))
            };
            let (first, second) = (nearer(a, b), nearer(b, a));
            [vzip1q_u8(first, second), vzip2q_u8(first, second)]
        };
        let (u, v) = (across(u), across(v));
        for half in 0..2 {
            let x = 1 + 2 * i + 16 * half;
            // SAFETY: the step's 32 pixels from `1 + 2 i` lie in `y` and in `out`.
            unsafe {
                sixteen_neon::<N>(vld1q_u8(y.as_ptr().add(x)), u[half], v[half], out.as_mut_ptr().add(N * x), opaque)
            };
        }
        i = if i + STEP == pairs { pairs } else { (i + STEP).min(pairs - STEP) };
    }
}

/// Sixteen pixels into the `16 * N` bytes at `px`.
///
/// # Safety
///
/// The CPU must support NEON, and `px` must be valid for `16 * N` bytes.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn sixteen_neon<const N: usize>(
    y: std::arch::aarch64::uint8x16_t,
    u: std::arch::aarch64::uint8x16_t,
    v: std::arch::aarch64::uint8x16_t,
    px: *mut u8,
    opaque: bool,
) {
    use std::arch::aarch64::*;
    // `x * c >> 8` as `x * (c >> 8) + (x * (c & 255) >> 8)`, both products
    // within 16 bits.
    let product = |x: uint8x16_t, c: u16| {
        let (high, low) = (vdup_n_u8((c >> 8) as u8), vdup_n_u8(c as u8));
        let (wide_high, wide_low) = (vdupq_n_u8((c >> 8) as u8), vdupq_n_u8(c as u8));
        (
            vsraq_n_u16::<8>(vmull_u8(vget_low_u8(x), high), vmull_u8(vget_low_u8(x), low)),
            vsraq_n_u16::<8>(vmull_high_u8(x, wide_high), vmull_high_u8(x, wide_low)),
        )
    };
    let k = vdupq_n_u16;
    let (luma, mv_r, mu_g, mv_g, mu_b) =
        (product(y, 19077), product(v, 26149), product(u, 6419), product(v, 13320), product(u, 33050));
    // Red and green end in the signed 16-bit range, so they wrap on the way;
    // a saturating narrowing shift clamps them to a byte.
    let signed = |x: uint16x8_t| vqshrun_n_s16::<6>(vreinterpretq_s16_u16(x));
    let red = |l: uint16x8_t, m: uint16x8_t| signed(vsubq_u16(vaddq_u16(l, m), k(14234)));
    let green = |l: uint16x8_t, a: uint16x8_t, b: uint16x8_t| signed(vaddq_u16(vsubq_u16(vsubq_u16(l, a), b), k(8708)));
    // Blue's sum needs all 16 bits; its offset saturates at zero.
    let blue = |l: uint16x8_t, m: uint16x8_t| vqshrn_n_u16::<6>(vqsubq_u16(vaddq_u16(l, m), k(17685)));
    let (r, g, b) = (
        vcombine_u8(red(luma.0, mv_r.0), red(luma.1, mv_r.1)),
        vcombine_u8(green(luma.0, mu_g.0, mv_g.0), green(luma.1, mu_g.1, mv_g.1)),
        vcombine_u8(blue(luma.0, mu_b.0), blue(luma.1, mu_b.1)),
    );
    if N == 3 {
        // SAFETY: the store writes the 48 bytes of `px`.
        unsafe { vst3q_u8(px, uint8x16x3_t(r, g, b)) };
    } else {
        // SAFETY: the load reads, and the store writes, the 64 bytes of `px`.
        let a = if opaque { vdupq_n_u8(255) } else { unsafe { vld4q_u8(px).3 } };
        unsafe { vst4q_u8(px, uint8x16x4_t(r, g, b, a)) };
    }
}

/// No vector form: the scalar form does every pixel.
#[cfg(any(not(any(target_arch = "x86_64", target_arch = "aarch64")), petunia_force_scalar))]
fn pairs_vector<const N: usize>(_: usize, _: &[u8], _: [&[u8]; 2], _: [&[u8]; 2], _: &mut [u8], _: bool) -> bool {
    false
}

/// The pixels across an edge: eight rows of 16 lanes, `p3 p2 p1 p0 q0 q1 q2
/// q3`.
pub type Lanes = [[u8; 16]; 8];

/// Which filter an edge takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    /// The simple filter: two pixels, luma only.
    Simple,
    /// The normal filter on a macroblock edge: six pixels.
    Macroblock,
    /// The normal filter on an edge inside a macroblock: four pixels.
    Subblock,
}

/// An edge's thresholds: `edge` bounds `2 |p0 - q0| + |p1 - q1| / 2`,
/// `interior` the steps beside the edge, and `hev` marks high variance. The
/// simple filter reads `edge` only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub edge: u8,
    pub interior: u8,
    pub hev: u8,
}

/// The rows of lanes the filter reads, and those it may change.
fn spans(kind: Edge) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
    if kind == Edge::Simple { (2..6, 3..5) } else { (0..8, 1..7) }
}

/// Filter the lanes `px` in place.
pub fn filter_lanes(px: &mut Lanes, kind: Edge, limits: Limits) {
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is part of the x86_64 baseline; each load and store
        // covers one 16-byte row of `px`.
        unsafe {
            let mut r: [__m128i; 8] = std::array::from_fn(|k| _mm_loadu_si128(px[k].as_ptr().cast()));
            filter_core_sse2(&mut r, kind, limits);
            for k in 1..7 {
                _mm_storeu_si128(px[k].as_mut_ptr().cast(), r[k]);
            }
        }
    }
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON is part of the aarch64 baseline; each load and store
        // covers one 16-byte row of `px`.
        unsafe {
            let mut r: [uint8x16_t; 8] = std::array::from_fn(|k| vld1q_u8(px[k].as_ptr()));
            filter_core_neon(&mut r, kind, limits);
            for k in 1..7 {
                vst1q_u8(px[k].as_mut_ptr(), r[k]);
            }
        }
    }
    #[cfg(any(not(any(target_arch = "x86_64", target_arch = "aarch64")), petunia_force_scalar))]
    filter_lanes_scalar(px, kind, limits);
}

/// Filter across a horizontal edge of a plane whose rows lie `stride` bytes
/// apart: the 16 pixels from `at` are the first row below the edge.
///
/// # Panics
///
/// When a row the filter reads is not wholly in `p`.
pub fn filter_horizontal(p: &mut [u8], at: usize, stride: usize, kind: Edge, limits: Limits) {
    filter_edge(&mut [p], at, stride, false, kind, limits);
}

/// As [`filter_horizontal`] for the eight pixels from `at` in each of two
/// planes with the same layout, such as the two chroma planes.
///
/// # Panics
///
/// When a row the filter reads is not wholly in `u` and `v`.
pub fn filter_horizontal_pair(u: &mut [u8], v: &mut [u8], at: usize, stride: usize, kind: Edge, limits: Limits) {
    filter_edge(&mut [u, v], at, stride, false, kind, limits);
}

/// Filter across a vertical edge of a plane whose rows lie `stride` bytes
/// apart: the pixel at `at` and the same pixel of the 15 rows below are the
/// first right of the edge.
///
/// # Panics
///
/// When the four pixels either side of the edge are not in `p` for every row.
pub fn filter_vertical(p: &mut [u8], at: usize, stride: usize, kind: Edge, limits: Limits) {
    filter_edge(&mut [p], at, stride, true, kind, limits);
}

/// As [`filter_vertical`] for eight rows in each of two planes with the same
/// layout.
///
/// # Panics
///
/// When the four pixels either side of the edge are not in `u` and `v` for
/// every row.
pub fn filter_vertical_pair(u: &mut [u8], v: &mut [u8], at: usize, stride: usize, kind: Edge, limits: Limits) {
    filter_edge(&mut [u, v], at, stride, true, kind, limits);
}

/// Where position `k` (0 = p3 .. 7 = q3) of lane `lane` lies when the 16
/// lanes are spread over `NP` planes: which plane, and which byte of it.
#[inline(always)]
fn spot<const NP: usize>(vertical: bool, at: usize, stride: usize, lane: usize, k: usize) -> (usize, usize) {
    let width = 16 / NP;
    let (plane, along) = (lane / width, lane % width);
    let index = match (vertical, k >= 4) {
        (true, _) => at - 4 + along * stride + k,
        (false, true) => at + along + (k - 4) * stride,
        (false, false) => at + along - (4 - k) * stride,
    };
    (plane, index)
}

fn filter_edge<const NP: usize>(
    planes: &mut [&mut [u8]; NP],
    at: usize,
    stride: usize,
    vertical: bool,
    kind: Edge,
    limits: Limits,
) {
    let width = 16 / NP;
    let (read, _) = spans(kind);
    // The first and one past the last byte the edge touches, in checked
    // arithmetic so no stride wraps them into range.
    let (first, end) = if vertical {
        (at.checked_sub(4), stride.checked_mul(width - 1).and_then(|s| s.checked_add(at)).and_then(|s| s.checked_add(4)))
    } else {
        let above = stride.checked_mul(4 - read.start).and_then(|s| at.checked_sub(s));
        (above, stride.checked_mul(read.end - 5).and_then(|s| s.checked_add(at)).and_then(|s| s.checked_add(width)))
    };
    for p in planes.iter() {
        assert!(first.is_some() && end.is_some_and(|end| end <= p.len()), "edge outside the plane");
    }
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    // SAFETY: SSE2 is part of the x86_64 baseline, and every byte the edge
    // reads or writes was checked to lie in its plane.
    unsafe {
        edge_sse2(planes, at, stride, vertical, kind, limits)
    };
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    // SAFETY: NEON is part of the aarch64 baseline, and every byte the edge
    // reads or writes was checked to lie in its plane.
    unsafe {
        edge_neon(planes, at, stride, vertical, kind, limits)
    };
    #[cfg(any(not(any(target_arch = "x86_64", target_arch = "aarch64")), petunia_force_scalar))]
    edge_scalar(planes, at, stride, vertical, kind, limits);
}

/// The scalar form of an edge: gather the lanes, filter, scatter.
#[cfg(any(test, not(any(target_arch = "x86_64", target_arch = "aarch64")), petunia_force_scalar))]
fn edge_scalar<const NP: usize>(
    planes: &mut [&mut [u8]; NP],
    at: usize,
    stride: usize,
    vertical: bool,
    kind: Edge,
    limits: Limits,
) {
    let (read, write) = spans(kind);
    let mut px: Lanes = [[0; 16]; 8];
    for k in read {
        for (lane, b) in px[k].iter_mut().enumerate() {
            let (p, i) = spot::<NP>(vertical, at, stride, lane, k);
            *b = planes[p][i];
        }
    }
    filter_lanes_scalar(&mut px, kind, limits);
    for k in write {
        for (lane, &b) in px[k].iter().enumerate() {
            let (p, i) = spot::<NP>(vertical, at, stride, lane, k);
            planes[p][i] = b;
        }
    }
}

/// `x >> k` for a signed byte, as an unsigned shift of `x + 128` less the
/// shifted bias.
#[inline(always)]
fn sra(x: i8, k: u32) -> i8 {
    ((((x as u8) ^ 0x80) >> k) as i8).wrapping_sub((128u32 >> k) as i8)
}

/// The scalar form, also the reference the vector forms are checked against.
pub fn filter_lanes_scalar(px: &mut Lanes, kind: Edge, limits: Limits) {
    let Limits { edge, interior, hev } = limits;
    let [p3, p2, p1, p0, q0, q1, q2, q3] = *px;
    let to_signed = |v: u8| (v ^ 0x80) as i8;
    let to_pixel = |v: i8| (v as u8) ^ 0x80;
    for i in 0..16 {
        let across = p0[i].abs_diff(q0[i]);
        let mut apply = across.saturating_add(across).saturating_add(p1[i].abs_diff(q1[i]) >> 1) <= edge;
        // The larger step beside the edge decides high variance too.
        let steep = p1[i].abs_diff(p0[i]).max(q1[i].abs_diff(q0[i]));
        if kind != Edge::Simple {
            let before = p3[i].abs_diff(p2[i]).max(p2[i].abs_diff(p1[i]));
            let after = q3[i].abs_diff(q2[i]).max(q2[i].abs_diff(q1[i]));
            apply &= steep.max(before).max(after) <= interior;
        }
        if !apply {
            continue;
        }
        // Each side's pixels by distance from the edge, as signed bytes.
        let p = [to_signed(p0[i]), to_signed(p1[i]), to_signed(p2[i])];
        let q = [to_signed(q0[i]), to_signed(q1[i]), to_signed(q2[i])];
        let step = q[0].saturating_sub(p[0]);
        let outer = p[1].saturating_sub(q[1]).saturating_add(step).saturating_add(step).saturating_add(step);
        // Row 4 + d is `q[d]`, row 3 - d is `p[d]`.
        let mut put = |d: usize, q_new: i8, p_new: i8| {
            px[4 + d][i] = to_pixel(q_new);
            px[3 - d][i] = to_pixel(p_new);
        };
        if kind == Edge::Simple || steep > hev {
            put(0, q[0].saturating_sub(sra(outer.saturating_add(4), 3)), p[0].saturating_add(sra(outer.saturating_add(3), 3)));
        } else if kind == Edge::Macroblock {
            let pull = |k: i16| ((k * i16::from(outer) + 63) >> 7) as i8;
            for (d, k) in [(0, 27), (1, 18), (2, 9)] {
                let t = pull(k);
                put(d, q[d].saturating_sub(t), p[d].saturating_add(t));
            }
        } else {
            let inner = step.saturating_add(step).saturating_add(step);
            let to_q0 = sra(inner.saturating_add(4), 3);
            let to_p0 = sra(inner.saturating_add(3), 3);
            let side = sra(to_q0 + 1, 1);
            put(0, q[0].saturating_sub(to_q0), p[0].saturating_add(to_p0));
            put(1, q[1].saturating_sub(side), p[1].saturating_add(side));
        }
    }
}

/// An edge in place: rows straight into lanes, or 16 rows of eight bytes
/// transposed into lanes and back.
///
/// # Safety
///
/// The CPU must support SSE2, and every byte [`spot`] names for positions
/// `0..8` (vertical) or the read span (horizontal) must lie in its plane.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "sse2")]
unsafe fn edge_sse2<const NP: usize>(
    planes: &mut [&mut [u8]; NP],
    at: usize,
    stride: usize,
    vertical: bool,
    kind: Edge,
    limits: Limits,
) {
    use std::arch::x86_64::*;
    let base: [*mut u8; NP] = std::array::from_fn(|p| planes[p].as_mut_ptr());
    let (read, write) = spans(kind);
    if vertical {
        // Line `i`'s eight bytes around the edge.
        let line = |i: usize| {
            let (p, from) = spot::<NP>(true, at, stride, i, 0);
            // SAFETY: the caller vouches for the line's bytes.
            unsafe { base[p].add(from) }
        };
        // SAFETY: each load reads one line's eight bytes.
        let rows: [__m128i; 16] = std::array::from_fn(|i| unsafe { _mm_loadl_epi64(line(i).cast()) });
        let mut lanes = transpose_rows_sse2(&rows);
        // SAFETY: SSE2, as for this function.
        unsafe { filter_core_sse2(&mut lanes, kind, limits) };
        let back = transpose_lanes_sse2(&lanes);
        for (j, &pair) in back.iter().enumerate() {
            // SAFETY: each store writes one line's eight bytes.
            unsafe {
                _mm_storel_epi64(line(2 * j).cast(), pair);
                _mm_storel_epi64(line(2 * j + 1).cast(), _mm_unpackhi_epi64(pair, pair));
            }
        }
    } else {
        let row = |p: usize, k: usize| {
            let (_, off) = spot::<1>(false, at, stride, 0, k);
            // SAFETY: the caller vouches for the rows of the read span.
            unsafe { base[p].add(off) }
        };
        let mut lanes = [_mm_setzero_si128(); 8];
        for k in read {
            // SAFETY: each load reads one row's 16 (or two planes' eight)
            // bytes.
            lanes[k] = unsafe {
                if NP == 1 {
                    _mm_loadu_si128(row(0, k).cast())
                } else {
                    _mm_unpacklo_epi64(_mm_loadl_epi64(row(0, k).cast()), _mm_loadl_epi64(row(NP - 1, k).cast()))
                }
            };
        }
        // SAFETY: SSE2, as for this function.
        unsafe { filter_core_sse2(&mut lanes, kind, limits) };
        for k in write {
            // SAFETY: each store writes back bytes the loads read.
            unsafe {
                if NP == 1 {
                    _mm_storeu_si128(row(0, k).cast(), lanes[k]);
                } else {
                    _mm_storel_epi64(row(0, k).cast(), lanes[k]);
                    _mm_storel_epi64(row(NP - 1, k).cast(), _mm_unpackhi_epi64(lanes[k], lanes[k]));
                }
            }
        }
    }
}

/// Sixteen rows of eight bytes (the low half of each register) to eight
/// lanes of 16: lane `k` holds byte `k` of every row.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "sse2")]
fn transpose_rows_sse2(
    r: &[std::arch::x86_64::__m128i; 16],
) -> [std::arch::x86_64::__m128i; 8] {
    use std::arch::x86_64::*;
    // Byte pairs from row pairs, then 4-byte groups from four rows, then
    // eight rows; then the two halves of the rows joined.
    let a: [__m128i; 8] = std::array::from_fn(|k| _mm_unpacklo_epi8(r[2 * k], r[2 * k + 1]));
    let b_lo: [__m128i; 4] = std::array::from_fn(|m| _mm_unpacklo_epi16(a[2 * m], a[2 * m + 1]));
    let b_hi: [__m128i; 4] = std::array::from_fn(|m| _mm_unpackhi_epi16(a[2 * m], a[2 * m + 1]));
    let c = |h: usize| {
        [
            _mm_unpacklo_epi32(b_lo[h], b_lo[h + 1]),
            _mm_unpackhi_epi32(b_lo[h], b_lo[h + 1]),
            _mm_unpacklo_epi32(b_hi[h], b_hi[h + 1]),
            _mm_unpackhi_epi32(b_hi[h], b_hi[h + 1]),
        ]
    };
    let (top, bottom) = (c(0), c(2));
    std::array::from_fn(|k| {
        if k % 2 == 0 { _mm_unpacklo_epi64(top[k / 2], bottom[k / 2]) } else { _mm_unpackhi_epi64(top[k / 2], bottom[k / 2]) }
    })
}

/// The inverse of [`transpose_rows_sse2`]: register `j` holds row `2 j` in
/// its low half and row `2 j + 1` in its high half.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "sse2")]
fn transpose_lanes_sse2(
    l: &[std::arch::x86_64::__m128i; 8],
) -> [std::arch::x86_64::__m128i; 8] {
    use std::arch::x86_64::*;
    let e_lo: [__m128i; 4] = std::array::from_fn(|k| _mm_unpacklo_epi8(l[2 * k], l[2 * k + 1]));
    let e_hi: [__m128i; 4] = std::array::from_fn(|k| _mm_unpackhi_epi8(l[2 * k], l[2 * k + 1]));
    let rows = |e: &[__m128i; 4]| {
        let f = [
            _mm_unpacklo_epi16(e[0], e[1]),
            _mm_unpackhi_epi16(e[0], e[1]),
            _mm_unpacklo_epi16(e[2], e[3]),
            _mm_unpackhi_epi16(e[2], e[3]),
        ];
        [
            _mm_unpacklo_epi32(f[0], f[2]),
            _mm_unpackhi_epi32(f[0], f[2]),
            _mm_unpacklo_epi32(f[1], f[3]),
            _mm_unpackhi_epi32(f[1], f[3]),
        ]
    };
    let (top, bottom) = (rows(&e_lo), rows(&e_hi));
    std::array::from_fn(|j| if j < 4 { top[j] } else { bottom[j - 4] })
}

/// The filter on eight registers of lanes, `p3..q3`; changes `r[1..7]`.
///
/// # Safety
///
/// The CPU must support SSE2.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "sse2")]
#[inline]
unsafe fn filter_core_sse2(r: &mut [std::arch::x86_64::__m128i; 8], kind: Edge, limits: Limits) {
    use std::arch::x86_64::*;
    let [p3, p2, p1, p0, q0, q1, q2, q3] = *r;
    let zero = _mm_setzero_si128();
    let diff = |a: __m128i, b: __m128i| _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a));
    // All ones where `v <= t`, unsigned.
    let at_most = |v: __m128i, t: u8| _mm_cmpeq_epi8(_mm_subs_epu8(v, _mm_set1_epi8(t as i8)), zero);
    let half = |v: __m128i| _mm_and_si128(_mm_srli_epi16(v, 1), _mm_set1_epi8(0x7f));
    let across = diff(p0, q0);
    let mut apply = at_most(_mm_adds_epu8(_mm_adds_epu8(across, across), half(diff(p1, q1))), limits.edge);
    // The larger step beside the edge decides high variance too.
    let steep = _mm_max_epu8(diff(p1, p0), diff(q1, q0));
    if kind != Edge::Simple {
        let before = _mm_max_epu8(diff(p3, p2), diff(p2, p1));
        let after = _mm_max_epu8(diff(q3, q2), diff(q2, q1));
        apply = _mm_and_si128(apply, at_most(_mm_max_epu8(steep, _mm_max_epu8(before, after)), limits.interior));
    }
    let ones = _mm_set1_epi8(-1);
    let high = if kind == Edge::Simple { ones } else { _mm_xor_si128(at_most(steep, limits.hev), ones) };
    let bias = _mm_set1_epi8(-128);
    let signed = |v: __m128i| _mm_xor_si128(v, bias);
    // Each side's pixels by distance from the edge, as signed bytes.
    let p = [signed(p0), signed(p1), signed(p2)];
    let q = [signed(q0), signed(q1), signed(q2)];
    let step = _mm_subs_epi8(q[0], p[0]);
    let outer = _mm_adds_epi8(_mm_adds_epi8(_mm_adds_epi8(_mm_subs_epi8(p[1], q[1]), step), step), step);
    // Signed byte shifts by 3 and 1: unsigned shifts of the biased value.
    let sra3 = |x: __m128i| {
        _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(_mm_xor_si128(x, bias), 3), _mm_set1_epi8(0x1f)), _mm_set1_epi8(16))
    };
    let sra1 = |x: __m128i| {
        _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(_mm_xor_si128(x, bias), 1), _mm_set1_epi8(0x7f)), _mm_set1_epi8(64))
    };
    let pick = |m: __m128i, a: __m128i, b: __m128i| _mm_or_si128(_mm_and_si128(m, a), _mm_andnot_si128(m, b));
    // The narrow form moves q0 and p0 only.
    let narrow_q0 = _mm_subs_epi8(q[0], sra3(_mm_adds_epi8(outer, _mm_set1_epi8(4))));
    let narrow_p0 = _mm_adds_epi8(p[0], sra3(_mm_adds_epi8(outer, _mm_set1_epi8(3))));
    // The wide form: new values for both sides at distances 0 to 2.
    let (wide_q, wide_p): ([__m128i; 3], [__m128i; 3]) = if kind == Edge::Macroblock {
        // (k * outer + 63) >> 7 in 16-bit lanes, both halves.
        let lo = _mm_srai_epi16(_mm_unpacklo_epi8(zero, outer), 8);
        let hi = _mm_srai_epi16(_mm_unpackhi_epi8(zero, outer), 8);
        let pull = |k: i16| {
            let (k, r) = (_mm_set1_epi16(k), _mm_set1_epi16(63));
            let l = _mm_srai_epi16(_mm_add_epi16(_mm_mullo_epi16(lo, k), r), 7);
            let h = _mm_srai_epi16(_mm_add_epi16(_mm_mullo_epi16(hi, k), r), 7);
            _mm_packs_epi16(l, h)
        };
        let t = [pull(27), pull(18), pull(9)];
        (std::array::from_fn(|d| _mm_subs_epi8(q[d], t[d])), std::array::from_fn(|d| _mm_adds_epi8(p[d], t[d])))
    } else {
        let inner = _mm_adds_epi8(_mm_adds_epi8(step, step), step);
        let to_q0 = sra3(_mm_adds_epi8(inner, _mm_set1_epi8(4)));
        let to_p0 = sra3(_mm_adds_epi8(inner, _mm_set1_epi8(3)));
        let side = sra1(_mm_add_epi8(to_q0, _mm_set1_epi8(1)));
        (
            [_mm_subs_epi8(q[0], to_q0), _mm_subs_epi8(q[1], side), q[2]],
            [_mm_adds_epi8(p[0], to_p0), _mm_adds_epi8(p[1], side), p[2]],
        )
    };
    // The two forms' lanes never overlap. Row 4 + d is `q[d]`, row 3 - d is `p[d]`.
    let (wide, narrow) = (_mm_andnot_si128(high, apply), _mm_and_si128(high, apply));
    for d in 0..3 {
        let (mut q_new, mut p_new) = (pick(wide, wide_q[d], q[d]), pick(wide, wide_p[d], p[d]));
        if d == 0 {
            (q_new, p_new) = (pick(narrow, narrow_q0, q_new), pick(narrow, narrow_p0, p_new));
        }
        r[4 + d] = _mm_xor_si128(q_new, bias);
        r[3 - d] = _mm_xor_si128(p_new, bias);
    }
}

/// An edge in place: rows straight into lanes, or 16 rows of eight bytes
/// transposed into lanes and back.
///
/// # Safety
///
/// The CPU must support NEON, and every byte [`spot`] names for positions
/// `0..8` (vertical) or the read span (horizontal) must lie in its plane.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
#[target_feature(enable = "neon")]
unsafe fn edge_neon<const NP: usize>(
    planes: &mut [&mut [u8]; NP],
    at: usize,
    stride: usize,
    vertical: bool,
    kind: Edge,
    limits: Limits,
) {
    use std::arch::aarch64::*;
    let base: [*mut u8; NP] = std::array::from_fn(|p| planes[p].as_mut_ptr());
    let (read, write) = spans(kind);
    if vertical {
        let line = |i: usize| {
            let (p, from) = spot::<NP>(true, at, stride, i, 0);
            // SAFETY: the caller vouches for the line's bytes.
            unsafe { base[p].add(from) }
        };
        // Lines 0-7 go in the low halves and lines 8-15 in the high halves,
        // so a single pass turns all 16 into lanes.
        // SAFETY: each load reads one line's eight bytes.
        let rows: [uint8x16_t; 8] =
            std::array::from_fn(|i| unsafe { vcombine_u8(vld1_u8(line(i)), vld1_u8(line(i + 8))) });
        let mut lanes = transpose_neon(rows);
        // SAFETY: NEON, as for this function.
        unsafe { filter_core_neon(&mut lanes, kind, limits) };
        let back = transpose_neon(lanes);
        for (i, &pair) in back.iter().enumerate() {
            // SAFETY: each store writes one line's eight bytes.
            unsafe {
                vst1_u8(line(i), vget_low_u8(pair));
                vst1_u8(line(i + 8), vget_high_u8(pair));
            }
        }
    } else {
        let row = |p: usize, k: usize| {
            let (_, off) = spot::<1>(false, at, stride, 0, k);
            // SAFETY: the caller vouches for the rows of the read span.
            unsafe { base[p].add(off) }
        };
        let mut lanes = [vdupq_n_u8(0); 8];
        for k in read {
            // SAFETY: each load reads one row's 16 (or two planes' eight)
            // bytes.
            lanes[k] = unsafe {
                if NP == 1 { vld1q_u8(row(0, k)) } else { vcombine_u8(vld1_u8(row(0, k)), vld1_u8(row(NP - 1, k))) }
            };
        }
        // SAFETY: NEON, as for this function.
        unsafe { filter_core_neon(&mut lanes, kind, limits) };
        for k in write {
            // SAFETY: each store writes back bytes the loads read.
            unsafe {
                if NP == 1 {
                    vst1q_u8(row(0, k), lanes[k]);
                } else {
                    vst1_u8(row(0, k), vget_low_u8(lanes[k]));
                    vst1_u8(row(NP - 1, k), vget_high_u8(lanes[k]));
                }
            }
        }
    }
}

/// Swap rows and columns of the 8x8 byte square in the low halves of `r`,
/// and of the one in the high halves at the same time. Doing it twice gives
/// back the input, so the same function stores the lanes back.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
#[target_feature(enable = "neon")]
fn transpose_neon(r: [std::arch::aarch64::uint8x16_t; 8]) -> [std::arch::aarch64::uint8x16_t; 8] {
    use std::arch::aarch64::*;
    // Swap bytes between row pairs, then 2-byte units between pairs of
    // pairs, then 4-byte units between the two groups of four.
    let a: [uint8x16_t; 8] =
        std::array::from_fn(|k| if k % 2 == 0 { vtrn1q_u8(r[k], r[k + 1]) } else { vtrn2q_u8(r[k - 1], r[k]) });
    let h = |x: uint8x16_t| vreinterpretq_u16_u8(x);
    let b: [uint16x8_t; 8] = std::array::from_fn(|k| {
        let (g, i) = (k / 4 * 4, k % 4);
        match i {
            0 => vtrn1q_u16(h(a[g]), h(a[g + 2])),
            1 => vtrn1q_u16(h(a[g + 1]), h(a[g + 3])),
            2 => vtrn2q_u16(h(a[g]), h(a[g + 2])),
            _ => vtrn2q_u16(h(a[g + 1]), h(a[g + 3])),
        }
    });
    let w = |x: uint16x8_t| vreinterpretq_u32_u16(x);
    std::array::from_fn(|k| {
        let c = if k < 4 { vtrn1q_u32(w(b[k]), w(b[k + 4])) } else { vtrn2q_u32(w(b[k - 4]), w(b[k])) };
        vreinterpretq_u8_u32(c)
    })
}

/// The filter on eight registers of lanes, `p3..q3`; changes `r[1..7]`.
///
/// # Safety
///
/// The CPU must support NEON.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn filter_core_neon(r: &mut [std::arch::aarch64::uint8x16_t; 8], kind: Edge, limits: Limits) {
    use std::arch::aarch64::*;
    let [p3, p2, p1, p0, q0, q1, q2, q3] = *r;
    let across = vabdq_u8(p0, q0);
    let mut apply =
        vcleq_u8(vqaddq_u8(vqaddq_u8(across, across), vshrq_n_u8::<1>(vabdq_u8(p1, q1))), vdupq_n_u8(limits.edge));
    // The larger step beside the edge decides high variance too.
    let steep = vmaxq_u8(vabdq_u8(p1, p0), vabdq_u8(q1, q0));
    if kind != Edge::Simple {
        let before = vmaxq_u8(vabdq_u8(p3, p2), vabdq_u8(p2, p1));
        let after = vmaxq_u8(vabdq_u8(q3, q2), vabdq_u8(q2, q1));
        apply = vandq_u8(apply, vcleq_u8(vmaxq_u8(steep, vmaxq_u8(before, after)), vdupq_n_u8(limits.interior)));
    }
    let high = if kind == Edge::Simple { vdupq_n_u8(0xff) } else { vcgtq_u8(steep, vdupq_n_u8(limits.hev)) };
    let bias = vdupq_n_u8(0x80);
    let signed = |v: uint8x16_t| vreinterpretq_s8_u8(veorq_u8(v, bias));
    // Each side's pixels by distance from the edge, as signed bytes.
    let p = [signed(p0), signed(p1), signed(p2)];
    let q = [signed(q0), signed(q1), signed(q2)];
    let step = vqsubq_s8(q[0], p[0]);
    let outer = vqaddq_s8(vqaddq_s8(vqaddq_s8(vqsubq_s8(p[1], q[1]), step), step), step);
    // The narrow form moves q0 and p0 only.
    let narrow_q0 = vqsubq_s8(q[0], vshrq_n_s8::<3>(vqaddq_s8(outer, vdupq_n_s8(4))));
    let narrow_p0 = vqaddq_s8(p[0], vshrq_n_s8::<3>(vqaddq_s8(outer, vdupq_n_s8(3))));
    // The wide form: new values for both sides at distances 0 to 2.
    let (wide_q, wide_p): ([int8x16_t; 3], [int8x16_t; 3]) = if kind == Edge::Macroblock {
        let (lo, hi) = (vmovl_s8(vget_low_s8(outer)), vmovl_s8(vget_high_s8(outer)));
        let pull = |k: i16| {
            let r = vdupq_n_s16(63);
            let l = vshrq_n_s16::<7>(vmlaq_n_s16(r, lo, k));
            let h = vshrq_n_s16::<7>(vmlaq_n_s16(r, hi, k));
            vcombine_s8(vqmovn_s16(l), vqmovn_s16(h))
        };
        let t = [pull(27), pull(18), pull(9)];
        (std::array::from_fn(|d| vqsubq_s8(q[d], t[d])), std::array::from_fn(|d| vqaddq_s8(p[d], t[d])))
    } else {
        let inner = vqaddq_s8(vqaddq_s8(step, step), step);
        let to_q0 = vshrq_n_s8::<3>(vqaddq_s8(inner, vdupq_n_s8(4)));
        let to_p0 = vshrq_n_s8::<3>(vqaddq_s8(inner, vdupq_n_s8(3)));
        let side = vshrq_n_s8::<1>(vaddq_s8(to_q0, vdupq_n_s8(1)));
        ([vqsubq_s8(q[0], to_q0), vqsubq_s8(q[1], side), q[2]], [vqaddq_s8(p[0], to_p0), vqaddq_s8(p[1], side), p[2]])
    };
    // The two forms' lanes never overlap. Row 4 + d is `q[d]`, row 3 - d is `p[d]`.
    let (wide, narrow) = (vbicq_u8(apply, high), vandq_u8(apply, high));
    for d in 0..3 {
        let (mut q_new, mut p_new) = (vbslq_s8(wide, wide_q[d], q[d]), vbslq_s8(wide, wide_p[d], p[d]));
        if d == 0 {
            (q_new, p_new) = (vbslq_s8(narrow, narrow_q0, q_new), vbslq_s8(narrow, narrow_p0, p_new));
        }
        r[4 + d] = veorq_u8(vreinterpretq_u8_s8(q_new), bias);
        r[3 - d] = veorq_u8(vreinterpretq_u8_s8(p_new), bias);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    /// The format's transform of one block in 32-bit arithmetic: one dimension at a time, columns then rows, rounded at the
    /// end.
    fn reference(coeffs: &[i16]) -> [i32; 16] {
        // `x` times sqrt(2) cos(pi/8) and sqrt(2) sin(pi/8), as the format rounds them.
        let by_cos = |x: i32| x + ((x * 20091) >> 16);
        let by_sin = |x: i32| (x * 35468) >> 16;
        let line = |[x0, x1, x2, x3]: [i32; 4]| {
            let (sum, diff) = (x0 + x2, x0 - x2);
            let (near, far) = (by_sin(x1) - by_cos(x3), by_cos(x1) + by_sin(x3));
            [sum + far, diff + near, diff - near, sum - far]
        };
        let input = |r: usize, c: usize| i32::from(coeffs[4 * r + c]);
        let columns: [[i32; 4]; 4] =
            std::array::from_fn(|c| line([input(0, c), input(1, c), input(2, c), input(3, c)]));
        let rows: [[i32; 4]; 4] =
            std::array::from_fn(|r| line([columns[0][r], columns[1][r], columns[2][r], columns[3][r]]));
        std::array::from_fn(|i| (rows[i / 4][i % 4] + 4) >> 3)
    }

    /// The residuals of `blocks` as numbers, block by block, from each layout.
    fn joined(blocks: &[i16; 64], form: impl Fn(&[i16; 64], &mut [u8; 64], &mut [u8; 64]), square: bool) -> [i32; 64] {
        let (mut more, mut less) = ([1; 64], [1; 64]);
        form(blocks, &mut more, &mut less);
        std::array::from_fn(|i| {
            let (b, r, c) = (i / 16, i / 4 % 4, i % 4);
            let at = if square { 8 * (4 * (b / 2) + r) + 4 * (b % 2) + c } else { i };
            assert!(more[at] == 0 || less[at] == 0);
            i32::from(more[at]) - i32::from(less[at])
        })
    }

    #[test]
    fn matches_the_32_bit_transform_on_valid_coefficients() {
        let mut next = rng(1);
        for n in 0..if cfg!(miri) { 100 } else { 20_000 } {
            // Whole blocks, blocks of a DC alone and blocks of zeros, mixed.
            let full: [u64; 4] = std::array::from_fn(|_| if n % 2 == 0 { 2 } else { next() % 3 });
            let blocks: [i16; 64] = std::array::from_fn(|i| {
                if full[i / 16] == 2 || (full[i / 16] == 1 && i % 16 == 0) { (next() % 4096) as i16 - 2048 } else { 0 }
            });
            let want: Vec<i32> = blocks.chunks(16).flat_map(reference).map(|v| v.clamp(-255, 255)).collect();
            assert_eq!(joined(&blocks, residuals_of_blocks, false)[..], want, "{blocks:?}");
            assert_eq!(joined(&blocks, residuals_of_square, true)[..], want, "{blocks:?}");
        }
    }

    #[test]
    fn vector_and_scalar_residuals_agree_on_any_coefficients() {
        let mut next = rng(2);
        for n in 0..if cfg!(miri) { 100 } else { 50_000 } {
            let blocks: [i16; 64] = std::array::from_fn(|_| {
                if n % 4 == 0 { [i16::MIN, i16::MAX, 0, -1][next() as usize % 4] } else { next() as i16 }
            });
            let want = joined(&blocks, residuals_scalar::<false>, false);
            assert_eq!(joined(&blocks, residuals_scalar::<true>, true), want, "{blocks:?}");
            assert_eq!(joined(&blocks, residuals_of_blocks, false), want, "{blocks:?}");
            assert_eq!(joined(&blocks, residuals_of_square, true), want, "{blocks:?}");
            #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
            {
                // SAFETY: SSE2 is part of the x86_64 baseline.
                assert_eq!(
                    joined(&blocks, |b, m, l| unsafe { residuals_sse2::<false>(b, m, l) }, false),
                    want,
                    "two at a time, {blocks:?}"
                );
                // SAFETY: as above.
                assert_eq!(
                    joined(&blocks, |b, m, l| unsafe { residuals_sse2::<true>(b, m, l) }, true),
                    want,
                    "two at a time, {blocks:?}"
                );
            }
        }
    }

    #[test]
    fn subblocks_are_predicted_as_the_scalar_form_predicts_them() {
        let mut next = rng(7);
        for n in 0..if cfg!(miri) { 60 } else { 40_000 } {
            // One mode for all, then a mix; flat, gentle and wild pixels and residuals.
            let spread = [1u64, 9, 256][n / 11 % 3];
            let mut byte = || (next() % spread) as u8;
            let (corner, above, left) = (byte(), std::array::from_fn(|_| byte()), std::array::from_fn(|_| byte()));
            let more: [[u8; 64]; 4] = std::array::from_fn(|_| std::array::from_fn(|_| byte()));
            let less: [[u8; 64]; 4] = std::array::from_fn(|_| std::array::from_fn(|_| byte()));
            let modes: [u8; 16] =
                std::array::from_fn(|_| if n % 11 < 10 { (n % 11) as u8 } else { (next() % 10) as u8 });
            let (mut left_want, mut left_got) = (left, left);
            let (mut want, mut got) = ([0; 256], [0; 256]);
            subblocks_scalar(corner, &above, &mut left_want, &modes, Residuals { more: &more, less: &less }, &mut want);
            predict_subblocks(corner, &above, &mut left_got, &modes, Residuals { more: &more, less: &less }, &mut got);
            assert_eq!(got, want, "{modes:?}");
            assert_eq!(left_got, left_want);
            assert_eq!(left_got, std::array::from_fn(|r| got[16 * r + 15]));
        }
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn a_mode_past_the_last_is_refused() {
        let none = [[0; 64]; 4];
        predict_subblocks(0, &[0; 20], &mut [0; 16], &[10; 16], Residuals { more: &none, less: &none }, &mut [0; 256]);
    }

    #[test]
    fn colour_matches_the_scalar_form_on_every_input() {
        // Flat chroma reaches the conversion as it is, so every pair of chroma values meets every luma.
        let step = if cfg!(miri) { 85 } else { 1 };
        for u in (0..=255u8).step_by(step) {
            for v in (0..=255u8).step_by(step) {
                let y: [u8; 257] = std::array::from_fn(|x| (x as u8).wrapping_add(u));
                let (us, vs) = ([u; 129], [v; 129]);
                let (mut want, mut got) = ([0u8; 771], [0u8; 771]);
                halves_scalar::<3>(&y, [&us, &us], [&vs, &vs], &mut want, false, 0);
                halves_to_rgb(&y, [&us, &us], [&vs, &vs], &mut got);
                assert!(got == want, "chroma {u} {v}");
            }
        }
    }

    #[test]
    fn chroma_is_blended_as_the_scalar_form_blends_it_at_every_width() {
        let mut next = rng(11);
        for n in 0..if cfg!(miri) { 80 } else { 600usize } {
            let mut row = |len: usize| (0..len).map(|_| next() as u8).collect::<Vec<u8>>();
            let half = n.div_ceil(2);
            let (y, u0, u1, v0, v1) = (row(n), row(half), row(half), row(half), row(half));
            let (u, v) = ([&u0[..], &u1[..]], [&v0[..], &v1[..]]);
            let start = row(3 * n + 5);
            let (mut want, mut got) = (start.clone(), start);
            halves_scalar::<3>(&y, u, v, &mut want, false, 0);
            halves_to_rgb(&y, u, v, &mut got);
            assert_eq!(got, want, "width {n}");
            for opaque in [false, true] {
                // Alpha starts as noise: kept unless opaque.
                let start = row(4 * n + 5);
                let (mut want, mut got) = (start.clone(), start);
                halves_scalar::<4>(&y, u, v, &mut want, opaque, 0);
                halves_to_rgba(&y, u, v, &mut got, opaque);
                assert_eq!(got, want, "width {n}, opaque {opaque}");
            }
        }
    }

    /// The format's filters pixel by pixel, in plain integers.
    fn spec(px: &mut Lanes, kind: Edge, edge: u8, interior: u8, hev: u8) {
        let c = |v: i32| v.clamp(-128, 127);
        for i in 0..16 {
            let g = |k: usize| i32::from(px[k][i]) - 128;
            let (p3, p2, p1, p0, q0, q1, q2, q3) = (g(0), g(1), g(2), g(3), g(4), g(5), g(6), g(7));
            let mut apply = (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) <= i32::from(edge);
            if kind != Edge::Simple {
                let i_ = i32::from(interior);
                apply &= [(p3, p2), (p2, p1), (p1, p0), (q3, q2), (q2, q1), (q1, q0)].iter().all(|&(a, b)| (a - b).abs() <= i_);
            }
            if !apply {
                continue;
            }
            let high = kind == Edge::Simple || (p1 - p0).abs() > i32::from(hev) || (q1 - q0).abs() > i32::from(hev);
            let set = |px: &mut Lanes, k: usize, v: i32| px[k][i] = (c(v) + 128) as u8;
            if high {
                let a = c(c(p1 - q1) + 3 * (q0 - p0));
                set(px, 4, q0 - (c(a + 4) >> 3));
                set(px, 3, p0 + (c(a + 3) >> 3));
            } else if kind == Edge::Macroblock {
                let w = c(c(p1 - q1) + 3 * (q0 - p0));
                for (k, (pk, qk), (pi, qi)) in [(27, (p0, q0), (3, 4)), (18, (p1, q1), (2, 5)), (9, (p2, q2), (1, 6))] {
                    let a = c((k * w + 63) >> 7);
                    set(px, qi, qk - a);
                    set(px, pi, pk + a);
                }
            } else {
                let inner = c(3 * (q0 - p0));
                let (to_q0, to_p0) = (c(inner + 4) >> 3, c(inner + 3) >> 3);
                let side = (to_q0 + 1) >> 1;
                set(px, 4, q0 - to_q0);
                set(px, 3, p0 + to_p0);
                set(px, 5, q1 - side);
                set(px, 2, p1 + side);
            }
        }
    }

    fn lanes_from(next: &mut impl FnMut() -> u64, spread: u8) -> Lanes {
        let base = next() as u8;
        std::array::from_fn(|_| std::array::from_fn(|_| base.wrapping_add((next() as u8) % spread.max(1))))
    }

    #[test]
    fn the_filter_matches_the_format_and_every_form_agrees() {
        let mut next = rng(3);
        let kinds = [Edge::Simple, Edge::Macroblock, Edge::Subblock];
        for n in 0..if cfg!(miri) { 300 } else { 60_000 } {
            // Small spreads make most lanes pass the tests; large ones fail them.
            let spread = [4u8, 12, 40, 255][n % 4];
            let px = lanes_from(&mut next, spread);
            let kind = kinds[n % 3];
            let (edge, interior, hev) = ((next() % 200) as u8, (next() % 64) as u8, (next() % 3) as u8);
            let mut want = px;
            spec(&mut want, kind, edge, interior, hev);
            let limits = Limits { edge, interior, hev };
            let mut scalar = px;
            filter_lanes_scalar(&mut scalar, kind, limits);
            assert_eq!(scalar, want, "scalar {kind:?} {edge} {interior} {hev}");
            let mut vector = px;
            filter_lanes(&mut vector, kind, limits);
            assert_eq!(vector, want, "vector {kind:?} {edge} {interior} {hev}");
        }
    }

    #[test]
    fn edges_in_place_match_the_gathered_form() {
        let mut next = rng(5);
        let kinds = [Edge::Simple, Edge::Macroblock, Edge::Subblock];
        let stride = 40;
        for n in 0..if cfg!(miri) { 120 } else { 20_000 } {
            let kind = kinds[n % 3];
            let limits = Limits { edge: (next() % 200) as u8, interior: (next() % 64) as u8, hev: (next() % 3) as u8 };
            let spread = [4u8, 12, 40, 255][n / 3 % 4];
            let base = next() as u8;
            let mut plane = || -> Vec<u8> { (0..stride * 24).map(|_| base.wrapping_add((next() as u8) % spread)).collect() };
            let (p, q) = (plane(), plane());
            // Anywhere the edge fits, including against the plane's ends.
            let vertical = n % 2 == 0;
            let at = if vertical { 4 + (next() as usize) % (stride - 8) } else { 4 * stride + (next() as usize) % (stride - 16) };
            let at = if n % 7 == 0 && vertical { 4 } else { at };
            let (mut want, mut got) = (p.clone(), p.clone());
            edge_scalar(&mut [&mut want[..]], at, stride, vertical, kind, limits);
            if vertical {
                filter_vertical(&mut got, at, stride, kind, limits);
            } else {
                filter_horizontal(&mut got, at, stride, kind, limits);
            }
            assert_eq!(got, want, "single {kind:?} vertical {vertical} at {at}");
            let (mut wu, mut wv, mut gu, mut gv) = (p.clone(), q.clone(), p.clone(), q.clone());
            edge_scalar(&mut [&mut wu[..], &mut wv[..]], at, stride, vertical, kind, limits);
            if vertical {
                filter_vertical_pair(&mut gu, &mut gv, at, stride, kind, limits);
            } else {
                filter_horizontal_pair(&mut gu, &mut gv, at, stride, kind, limits);
            }
            assert_eq!((gu, gv), (wu, wv), "pair {kind:?} vertical {vertical} at {at}");
        }
    }

    #[test]
    #[should_panic(expected = "edge outside the plane")]
    fn a_stride_that_wraps_a_vertical_edge_bound_is_refused() {
        // 15 * stride wraps to 14.
        filter_vertical(&mut [0u8; 32], 4, usize::MAX / 15 + 1, Edge::Subblock, Limits { edge: 9, interior: 9, hev: 1 });
    }

    #[test]
    #[should_panic(expected = "edge outside the plane")]
    fn a_stride_that_wraps_a_pair_edge_bound_is_refused() {
        // 7 * stride wraps to 5.
        let (mut u, mut v) = ([0u8; 32], [0u8; 32]);
        filter_vertical_pair(&mut u, &mut v, 4, usize::MAX / 7 + 1, Edge::Subblock, Limits { edge: 9, interior: 9, hev: 1 });
    }

    #[test]
    #[should_panic(expected = "edge outside the plane")]
    fn a_huge_stride_across_a_horizontal_edge_is_refused() {
        filter_horizontal(&mut [0u8; 64], 8, usize::MAX / 3 + 1, Edge::Macroblock, Limits { edge: 9, interior: 9, hev: 1 });
    }

    #[test]
    #[should_panic(expected = "edge outside the plane")]
    fn an_edge_too_near_the_start_is_refused() {
        filter_horizontal(&mut [0u8; 256], 3 * 16, 16, Edge::Macroblock, Limits { edge: 9, interior: 9, hev: 1 });
    }

    #[test]
    fn the_simple_filter_reads_two_rows_either_side() {
        // A plane holding exactly the rows the simple filter reads.
        let stride = 16;
        let mut p: Vec<u8> = (0..4 * stride).map(|i| (i * 7) as u8).collect();
        let mut want = p.clone();
        let limits = Limits { edge: 255, interior: 0, hev: 0 };
        edge_scalar(&mut [&mut want[..]], 2 * stride, stride, false, Edge::Simple, limits);
        filter_horizontal(&mut p, 2 * stride, stride, Edge::Simple, limits);
        assert_eq!(p, want);
    }
}
