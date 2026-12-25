// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The sample stage of the HTJ2K cleanup pass (ITU-T T.814 §7.3.7-7.3.8).
//!
//! Once the cleanup pass has read a line-pair's quads from its VLC and MEL
//! streams, every quad knows which of its four samples are significant, which
//! have their exponent at the bound, which have an implicit top bit, and how
//! far its bound exceeds the predictor from the row above. What is left is
//! the predictor itself, each sample's bit count, and cutting those runs of
//! bits out of the MagSgn stream, one sample after another, into coefficients:
//! [`line_pair`] does all three.
//!
//! On x86_64 with AVX2 (checked at run time) it works in two passes over up to
//! 64 quads at a time. The first takes eight quads a vector: predictors,
//! bounds, the four counts of each quad as bytes, and from their sums every
//! quad's first bit. The second takes two quads a vector and only cuts bits:
//! each sample gathers four bytes from a sixteen-byte window at its quad's
//! first byte. On aarch64 it takes a quad per NEON vector, with the same
//! window gathered by a table lookup. A quad with a count above 24, or whose
//! window would pass the end of the stream, and every quad on other targets,
//! goes through the plain Rust definition, which the tests hold every kernel
//! to.

#![allow(unsafe_code)]

/// The widest sample count the stage reads: a count, its coefficient and the
/// `2t + 1` it passes on all stay within 32 bits.
pub const WIDEST: u32 = 31;

/// A coefficient type the stage writes: 32 bits, or 16 bits, each value cut to
/// its low 16 bits, for a band whose coefficients fit them.
pub trait Sample: Copy + private::Sealed {
    /// Whether the type is `i32` (else it is `i16`).
    #[doc(hidden)]
    const WIDE: bool;
    /// The value cut to the type.
    #[doc(hidden)]
    fn of(v: i32) -> Self;
}

mod private {
    pub trait Sealed {}
    impl Sealed for i32 {}
    impl Sealed for i16 {}
}

impl Sample for i32 {
    const WIDE: bool = true;
    #[inline(always)]
    fn of(v: i32) -> Self {
        v
    }
}

impl Sample for i16 {
    const WIDE: bool = false;
    #[inline(always)]
    fn of(v: i32) -> Self {
        v as i16
    }
}

/// Decode the samples of one HT line-pair.
///
/// `quads` holds the line-pair's quads as the quad scan read them, one entry
/// each: `rho` in bits 0-3 (which samples are significant), `e_k` in bits 5-8
/// (which have their exponent at the bound), `e_1` in bits 9-12 (which have
/// their top bit implicit) and the residual `u` in bits 16-23. `above` holds,
/// for each column of the row above the line-pair, the `2t + 1` that
/// [`line_pair`] gave as `below` for it, with a zero column at each end
/// (`2 * quads.len() + 2` entries), and `first` says there is no such row.
///
/// Quad `q`'s exponent bound is `kappa + u`. The predictor `kappa` is 1 on the
/// first line-pair or for a quad with at most one significant sample, and
/// otherwise one less than the bit length of `above[2q] | above[2q + 1] |
/// above[2q + 2] | above[2q + 3]`, but at least 1. A significant sample `j`
/// takes `m = bound - k_j` bits (the bound held to [`WIDEST`]), others none, in
/// sample order from bit `at` of `bits` (first bit lowest, ones past its end).
/// Its `m` bits read as `v` give `nu = v | i_j << m`, and its coefficient is 0
/// when `m` is 0, and otherwise `(t << shift) + one` with `t = nu >> 1`,
/// negated when `nu` is odd, in wrapping 32-bit arithmetic. Samples 0 and 2 of
/// quad `q` go to `top[2q]` and `top[2q + 1]`, samples 1 and 3 to `bottom[2q]`
/// and `bottom[2q + 1]`, and `2t + 1` of samples 1 and 3, 0 where `m` is 0, to
/// `below[2q]` and `below[2q + 1]`.
///
/// Returns the bit after the last quad's, and the widest bound: past
/// [`WIDEST`], the coefficients are not to be used.
///
/// # Panics
///
/// When `above` does not hold `2 * quads.len() + 2` entries, `top`, `bottom`
/// or `below` holds fewer than `2 * quads.len()`, or `shift` exceeds 31.
#[allow(clippy::too_many_arguments)]
pub fn line_pair(
    bits: &[u8],
    at: u64,
    quads: &[u32],
    above: &[u32],
    first: bool,
    shift: u32,
    one: u32,
    top: &mut [i32],
    bottom: &mut [i32],
    below: &mut [u32],
) -> (u64, u32) {
    let n = quads.len();
    assert_eq!(above.len(), 2 * n + 2);
    assert!(top.len() >= 2 * n && bottom.len() >= 2 * n && below.len() >= 2 * n);
    assert!(shift <= 31);
    let (done, at, widest) = dispatch::line_pair(bits, at, quads, above, first, shift, one, top, bottom, below);
    let (at, rest) = scalar_from(done, bits, at, quads, above, first, shift, one, top, bottom, below);
    (at, widest.max(rest))
}

/// [`pair_scalar`] over the quads from `done` on.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn scalar_from<S: Sample>(
    done: usize,
    bits: &[u8],
    at: u64,
    quads: &[u32],
    above: &[u32],
    first: bool,
    shift: u32,
    one: u32,
    top: &mut [S],
    bottom: &mut [S],
    below: &mut [u32],
) -> (u64, u32) {
    let (top, bottom, below) = (&mut top[2 * done..], &mut bottom[2 * done..], &mut below[2 * done..]);
    pair_scalar(bits, at, &quads[done..], &above[2 * done..], first, shift, one, top, bottom, below)
}

/// The entries past `4 * qw + 4` that let [`block`] and [`block_i16`] read a
/// line's last quads in place: each line-pair's row of what passes on, half of
/// `exps`, then runs sixteen columns past its last.
pub const EXPS_ROOM: usize = 32;

/// Decode the samples of a whole HT code-block, one line-pair after another,
/// each as [`line_pair`] does: the block's `qw x qh` quads, line-pair `qy`'s
/// at `quads[qy * stride + 1..][..qw]`, from bit 0 of `bits`. Line-pair `qy`
/// writes rows `2 * qy` and `2 * qy + 1` of `out`, whose rows are `out_stride`
/// apart, `2 * qw` samples each. `exps` (at least `4 * qw + 4` entries) is
/// room for the `2t + 1` each line-pair passes to the next; with [`EXPS_ROOM`]
/// more, a line's last quads take no copies.
///
/// Returns the bit after the last quad's, and the widest bound, as
/// [`line_pair`] does.
///
/// # Panics
///
/// When `quads`, `out` or `exps` is too short for that, `out_stride` is below
/// `2 * qw`, `stride` below `qw + 1`, or `shift` exceeds 31.
#[allow(clippy::too_many_arguments)]
pub fn block(
    bits: &[u8],
    quads: &[u32],
    stride: usize,
    qw: usize,
    qh: usize,
    shift: u32,
    one: u32,
    out: &mut [i32],
    out_stride: usize,
    exps: &mut [u32],
) -> (u64, u32) {
    block_of(bits, quads, stride, qw, qh, shift, one, out, out_stride, exps)
}

/// [`block`] into 16-bit samples, each value cut to its low 16 bits: they are
/// [`block`]'s when the widest bound plus `shift` is at most 14, since every
/// magnitude is then below `2^15`.
///
/// # Panics
///
/// As [`block`].
#[allow(clippy::too_many_arguments)]
pub fn block_i16(
    bits: &[u8],
    quads: &[u32],
    stride: usize,
    qw: usize,
    qh: usize,
    shift: u32,
    one: u32,
    out: &mut [i16],
    out_stride: usize,
    exps: &mut [u32],
) -> (u64, u32) {
    block_of(bits, quads, stride, qw, qh, shift, one, out, out_stride, exps)
}

#[allow(clippy::too_many_arguments)]
fn block_of<S: Sample>(
    bits: &[u8],
    quads: &[u32],
    stride: usize,
    qw: usize,
    qh: usize,
    shift: u32,
    one: u32,
    out: &mut [S],
    out_stride: usize,
    exps: &mut [u32],
) -> (u64, u32) {
    assert!(shift <= 31);
    if qw == 0 || qh == 0 {
        return (0, 0);
    }
    assert!(stride > qw && quads.len() > (qh - 1) * stride + qw);
    assert!(out_stride >= 2 * qw && out.len() >= (2 * qh - 1) * out_stride + 2 * qw);
    assert!(exps.len() >= 4 * qw + 4);
    dispatch::block(bits, quads, stride, qw, qh, shift, one, out, out_stride, exps)
}

/// [`block`] a line-pair at a time through `line`, a [`line_pair`] for the
/// block's `shift` and `one`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn by_lines<S: Sample>(
    bits: &[u8],
    quads: &[u32],
    stride: usize,
    qw: usize,
    qh: usize,
    out: &mut [S],
    out_stride: usize,
    exps: &mut [u32],
    mut line: impl FnMut(&[u8], u64, &[u32], &[u32], bool, &mut [S], &mut [S], &mut [u32]) -> (u64, u32),
) -> (u64, u32) {
    // Each row is half of `exps`, which may run past its `2 * qw + 2` columns:
    // the vector kernels read past a line's last quads when there is room.
    let half = exps.len() / 2;
    let (a, b) = exps.split_at_mut(half);
    let (mut above, mut below) = (a, &mut b[..half]);
    // The zero column at each end of the row above.
    for row in [&mut *above, &mut *below] {
        row[0] = 0;
        row[2 * qw + 1] = 0;
    }
    let (mut at, mut widest) = (0, 0);
    for qy in 0..qh {
        let quads = &quads[qy * stride + 1..qy * stride + 1 + qw];
        let (top, rest) = out[2 * qy * out_stride..].split_at_mut(out_stride);
        let (top, bottom) = (&mut top[..2 * qw], &mut rest[..2 * qw]);
        let wide;
        (at, wide) = line(bits, at, quads, above, qy == 0, top, bottom, &mut below[1..2 * qw + 1]);
        widest = widest.max(wide);
        std::mem::swap(&mut above, &mut below);
    }
    (at, widest)
}

/// Quad `q`'s bit counts, one per byte, its implicit bits, one per byte, and
/// its bound, as [`line_pair`] defines them, `peak` being the bit length of
/// the four values above it.
#[inline(always)]
fn counts_of(q: u32, peak: u32, first: bool) -> (u32, u32, u32) {
    let rho = q & 15;
    let kappa = if first || rho & rho.wrapping_sub(1) == 0 { 1 } else { peak.saturating_sub(1).max(1) };
    let bound = kappa + ((q >> 16) & 0xFF);
    let counts = (bound.min(WIDEST) * 0x0101_0101 - spread((q >> 5) & 15)) & (spread(rho) * 0xFF);
    (counts, spread((q >> 9) & 15), bound)
}

/// Bit `j` of a four-bit `x` moved to bit 0 of byte `j`: the four shifted
/// copies of `x` that the product adds fall on disjoint bits, so nothing
/// carries.
#[inline(always)]
fn spread(x: u32) -> u32 {
    x.wrapping_mul(0x0020_4081) & 0x0101_0101
}

/// Eight bytes of `buf` from `at`, first byte lowest, ones past its end.
#[inline(always)]
fn load8(buf: &[u8], at: usize) -> u64 {
    match buf.get(at..at.saturating_add(8)) {
        Some(b) => u64::from_le_bytes(b.try_into().unwrap()),
        None => {
            let mut word = [0xFF; 8];
            if let Some(rest) = buf.get(at..) {
                word[..rest.len()].copy_from_slice(rest);
            }
            u64::from_le_bytes(word)
        }
    }
}

/// [`line_pair`] by its definition, one sample at a time. Returns the bit
/// after the last quad's and the widest bound.
#[allow(clippy::too_many_arguments)]
fn pair_scalar<S: Sample>(
    bits: &[u8],
    mut at: u64,
    quads: &[u32],
    above: &[u32],
    first: bool,
    shift: u32,
    one: u32,
    top: &mut [S],
    bottom: &mut [S],
    below: &mut [u32],
) -> (u64, u32) {
    let mut widest = 0;
    for (q, &entry) in quads.iter().enumerate() {
        let e = &above[2 * q..2 * q + 4];
        let peak = 32 - (e[0] | e[1] | e[2] | e[3]).leading_zeros();
        let (c, imp, bound) = counts_of(entry, peak, first);
        widest = widest.max(bound);
        let mut out = [0i32; 4];
        for j in 0..4 {
            let m = (c >> (8 * j)) & 0xFF;
            let word = load8(bits, (at >> 3) as usize) >> (at & 7);
            let v = word as u32 & 1u32.wrapping_shl(m).wrapping_sub(1);
            let nu = v | ((imp >> (8 * j)) & 1).wrapping_shl(m);
            let value = if m == 0 { 0 } else { (nu >> 1).wrapping_shl(shift).wrapping_add(one) as i32 };
            out[j] = if nu & 1 == 1 { value.wrapping_neg() } else { value };
            if j & 1 == 1 {
                below[2 * q + (j >> 1)] = if m == 0 { 0 } else { nu | 1 };
            }
            at = at.wrapping_add(u64::from(m));
        }
        top[2 * q] = S::of(out[0]);
        bottom[2 * q] = S::of(out[1]);
        top[2 * q + 1] = S::of(out[2]);
        bottom[2 * q + 1] = S::of(out[3]);
    }
    (at, widest)
}

/// The sixteen bytes from the one holding bit `at`, if `bits` has them.
#[inline(always)]
#[cfg_attr(not(all(target_arch = "aarch64", not(petunia_force_scalar))), allow(dead_code))]
fn window(bits: &[u8], at: u64) -> Option<&[u8; 16]> {
    let first = usize::try_from(at >> 3).ok()?;
    bits.get(first..first.checked_add(16)?)?.try_into().ok()
}

#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
use neon as dispatch;
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
use x86 as dispatch;
#[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar))))]
mod dispatch {
    use super::Sample;

    #[allow(clippy::too_many_arguments)]
    pub(super) fn line_pair<S: Sample>(
        _: &[u8],
        at: u64,
        _: &[u32],
        _: &[u32],
        _: bool,
        _: u32,
        _: u32,
        _: &mut [S],
        _: &mut [S],
        _: &mut [u32],
    ) -> (usize, u64, u32) {
        (0, at, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn block<S: Sample>(
        bits: &[u8],
        quads: &[u32],
        stride: usize,
        qw: usize,
        qh: usize,
        shift: u32,
        one: u32,
        out: &mut [S],
        out_stride: usize,
        exps: &mut [u32],
    ) -> (u64, u32) {
        super::by_lines(bits, quads, stride, qw, qh, out, out_stride, exps, |b, at, q, a, f, t, d, l| {
            super::pair_scalar(b, at, q, a, f, shift, one, t, d, l)
        })
    }
}

#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
mod neon {
    use super::{window, Sample, WIDEST};
    use std::arch::aarch64::*;
    use std::mem::MaybeUninit;

    /// One quad: its coefficients in sample order, their `2t + 1` (0 where the
    /// count is 0), its bound, and its total count, or `None` when a count
    /// exceeds 24 or its window passes the end of `bits`.
    #[inline(always)]
    fn quad(
        bits: &[u8],
        at: u64,
        q: u32,
        peak: u32,
        first: bool,
        shift: int32x4_t,
        one: uint32x4_t,
    ) -> Option<(uint32x4_t, uint32x4_t, u32, u32)> {
        let rho = q & 15;
        let kappa = if first || rho & rho.wrapping_sub(1) == 0 { 1 } else { peak.saturating_sub(1).max(1) };
        let bound = kappa + ((q >> 16) & 0xFF);
        // SAFETY: NEON is part of every aarch64 target, and the one load reads
        // the sixteen bytes `w` borrows.
        unsafe {
            let ones = vdupq_n_u32(1);
            let lane = vld1q_s32([0, -1, -2, -3].as_ptr());
            let qv = vdupq_n_u32(q);
            let sig = vandq_u32(vshlq_u32(qv, lane), ones);
            let k = vandq_u32(vshlq_u32(vshrq_n_u32::<5>(qv), lane), ones);
            let imp = vandq_u32(vshlq_u32(vshrq_n_u32::<9>(qv), lane), ones);
            let signif = vreinterpretq_u32_s32(vnegq_s32(vreinterpretq_s32_u32(sig)));
            let m = vandq_u32(vsubq_u32(vdupq_n_u32(bound.min(WIDEST)), k), signif);
            if vmaxvq_u32(m) > 24 {
                return None;
            }
            let w = window(bits, at)?;
            // Where each sample starts after the quad's first bit: the sum of
            // the counts before it.
            let zero = vdupq_n_u32(0);
            let incl = vaddq_u32(m, vextq_u32::<3>(zero, m));
            let incl = vaddq_u32(incl, vextq_u32::<2>(zero, incl));
            let total = vgetq_lane_u32::<3>(incl);
            let rel = vaddq_u32(vsubq_u32(incl, m), vdupq_n_u32((at & 7) as u32));
            // Each lane gathers the four bytes from its first one.
            let idx = vmlaq_n_u32(vdupq_n_u32(0x0302_0100), vshrq_n_u32::<3>(rel), 0x0101_0101);
            let got = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(w.as_ptr()), vreinterpretq_u8_u32(idx)));
            let sj = vreinterpretq_s32_u32(vandq_u32(rel, vdupq_n_u32(7)));
            let v = vshlq_u32(got, vnegq_s32(sj));
            let ms = vreinterpretq_s32_u32(m);
            let field = vandq_u32(v, vsubq_u32(vshlq_u32(ones, ms), ones));
            let nu = vorrq_u32(field, vshlq_u32(imp, ms));
            let t = vshrq_n_u32::<1>(nu);
            let s = vandq_u32(nu, ones);
            let keep = vtstq_u32(m, m);
            let mag = vaddq_u32(vshlq_u32(t, shift), vandq_u32(one, keep));
            let neg = vreinterpretq_u32_s32(vnegq_s32(vreinterpretq_s32_u32(s)));
            let out = vaddq_u32(veorq_u32(mag, neg), s);
            Some((out, vandq_u32(vorrq_u32(nu, ones), keep), bound, total))
        }
    }

    /// The bound of quad `q`, as [`super::counts_of`] gives it.
    #[inline(always)]
    fn bound_of(q: u32, peak: u32, first: bool) -> u32 {
        let rho = q & 15;
        let kappa = if first || rho & rho.wrapping_sub(1) == 0 { 1 } else { peak.saturating_sub(1).max(1) };
        kappa + ((q >> 16) & 0xFF)
    }

    /// Two quads for a 16-bit output, side by side in 16-bit lanes: their
    /// coefficients cut to 16 bits, rows 0 and 1 apart as `top` and `bottom`
    /// take them, the `2t + 1` of their lower row, their bounds, and their total
    /// count. `None` when a count exceeds 9, past which the two bytes a lane
    /// gathers no longer hold its bits, or a window passes the end of `bits`.
    /// The cut is exact: every step is the 32-bit one, wrapping, on the low 16
    /// bits.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn pair16(
        bits: &[u8],
        at: u64,
        qa: u32,
        qb: u32,
        peaks: (u32, u32),
        first: bool,
        shift: int16x8_t,
        one: uint16x8_t,
    ) -> Option<(int16x4_t, int16x4_t, uint32x4_t, u32, u32, u32)> {
        let (ba, bb) = (bound_of(qa, peaks.0, first), bound_of(qb, peaks.1, first));
        // SAFETY: NEON is part of every aarch64 target; the loads read the
        // eight lanes and the sixteen bytes of each window their arrays hold.
        unsafe {
            let ones = vdupq_n_u16(1);
            let lane = vld1q_s16([0, -1, -2, -3, 0, -1, -2, -3].as_ptr());
            let qv = vcombine_u16(vdup_n_u16(qa as u16), vdup_n_u16(qb as u16));
            let sig = vandq_u16(vshlq_u16(qv, lane), ones);
            let k = vandq_u16(vshlq_u16(vshrq_n_u16::<5>(qv), lane), ones);
            let imp = vandq_u16(vshlq_u16(vshrq_n_u16::<9>(qv), lane), ones);
            let bound = vcombine_u16(vdup_n_u16(ba.min(WIDEST) as u16), vdup_n_u16(bb.min(WIDEST) as u16));
            let m = vandq_u16(vsubq_u16(bound, k), vsubq_u16(vdupq_n_u16(0), sig));
            if vmaxvq_u16(m) > 9 {
                return None;
            }
            // Each quad's running sum of counts within its four lanes, the two
            // quads apart in their 64-bit halves.
            let x = vreinterpretq_u64_u16(m);
            let x = vaddq_u64(x, vshlq_n_u64::<16>(x));
            let incl = vreinterpretq_u16_u64(vaddq_u64(x, vshlq_n_u64::<32>(x)));
            let (ta, tb) = (u32::from(vgetq_lane_u16::<3>(incl)), u32::from(vgetq_lane_u16::<7>(incl)));
            let at_b = at + u64::from(ta);
            let (wa, wb) = (window(bits, at)?, window(bits, at_b)?);
            let skip = vcombine_u16(vdup_n_u16((at & 7) as u16), vdup_n_u16((at_b & 7) as u16));
            let rel = vaddq_u16(vsubq_u16(incl, m), skip);
            // Each lane gathers the two bytes from its first one, the second
            // quad's from the second window.
            let from = vcombine_u16(vdup_n_u16(0x0100), vdup_n_u16(0x1110));
            let idx = vmlaq_n_u16(from, vshrq_n_u16::<3>(rel), 0x0101);
            let table = uint8x16x2_t(vld1q_u8(wa.as_ptr()), vld1q_u8(wb.as_ptr()));
            let got = vreinterpretq_u16_u8(vqtbl2q_u8(table, vreinterpretq_u8_u16(idx)));
            let v = vshlq_u16(got, vnegq_s16(vreinterpretq_s16_u16(vandq_u16(rel, vdupq_n_u16(7)))));
            let ms = vreinterpretq_s16_u16(m);
            let field = vandq_u16(v, vsubq_u16(vshlq_u16(ones, ms), ones));
            let nu = vorrq_u16(field, vshlq_u16(imp, ms));
            let t = vshrq_n_u16::<1>(nu);
            let s = vandq_u16(nu, ones);
            let keep = vtstq_u16(m, m);
            let mag = vaddq_u16(vshlq_u16(t, shift), vandq_u16(one, keep));
            let out = vaddq_u16(veorq_u16(mag, vsubq_u16(vdupq_n_u16(0), s)), s);
            let passed = vandq_u16(vorrq_u16(nu, ones), keep);
            Some((
                vreinterpret_s16_u16(vget_low_u16(vuzp1q_u16(out, out))),
                vreinterpret_s16_u16(vget_low_u16(vuzp2q_u16(out, out))),
                vmovl_u16(vget_low_u16(vuzp2q_u16(passed, passed))),
                ba,
                bb,
                ta + tb,
            ))
        }
    }

    /// The line-pair a quad pair at a time, each quad's place found from the
    /// one before it: for the quads [`two_pass`] leaves.
    #[allow(clippy::too_many_arguments)]
    fn one_pass<S: Sample>(
        bits: &[u8],
        mut at: u64,
        quads: &[u32],
        above: &[u32],
        first: bool,
        shift: u32,
        one: u32,
        top: &mut [S],
        bottom: &mut [S],
        below: &mut [u32],
    ) -> (usize, u64, u32) {
        // SAFETY: NEON is part of every aarch64 target.
        let (shiftv, onev) = unsafe { (vdupq_n_s32(shift as i32), vdupq_n_u32(one)) };
        // The same in 16-bit lanes: a shift past 15 leaves nothing, as the cut
        // of the 32-bit product does.
        // SAFETY: as above.
        let (shift16, one16) = unsafe { (vdupq_n_s16(shift.min(16) as i16), vdupq_n_u16(one as u16)) };
        let mut widest = 0;
        let mut done = 0;
        let pairs = quads.as_chunks::<2>().0.iter().zip(above.windows(6).step_by(4));
        let rows = (top.as_chunks_mut::<4>().0.iter_mut().zip(bottom.as_chunks_mut::<4>().0.iter_mut()))
            .zip(below.as_chunks_mut::<4>().0.iter_mut());
        for ((q, e), ((t, b), l)) in pairs.zip(rows) {
            let peak_a = 32 - (e[0] | e[1] | e[2] | e[3]).leading_zeros();
            let peak_b = 32 - (e[2] | e[3] | e[4] | e[5]).leading_zeros();
            // A 16-bit output takes both quads in one vector while their counts
            // are small; otherwise, and for a 32-bit output, a quad at a time.
            if !S::WIDE
                && let Some((tv, bv, lv, ba, bb, total)) =
                    pair16(bits, at, q[0], q[1], (peak_a, peak_b), first, shift16, one16)
            {
                // SAFETY: NEON is part of every aarch64 target; each store
                // writes the four elements its chunk holds.
                unsafe {
                    vst1_s16(t.as_mut_ptr().cast(), tv);
                    vst1_s16(b.as_mut_ptr().cast(), bv);
                    vst1q_u32(l.as_mut_ptr(), lv);
                }
                widest = widest.max(ba).max(bb);
                at += u64::from(total);
                done += 2;
                continue;
            }
            let Some((oa, ea, ba, ta)) = quad(bits, at, q[0], peak_a, first, shiftv, onev) else { break };
            let Some((ob, eb, bb, tb)) = quad(bits, at + u64::from(ta), q[1], peak_b, first, shiftv, onev) else {
                break;
            };
            // SAFETY: NEON is part of every aarch64 target; each store writes
            // the four elements its chunk holds.
            unsafe {
                let upper = vreinterpretq_s32_u32(vuzp1q_u32(oa, ob));
                let lower = vreinterpretq_s32_u32(vuzp2q_u32(oa, ob));
                // `S` is `i32` when wide and `i16` otherwise.
                if S::WIDE {
                    vst1q_s32(t.as_mut_ptr().cast(), upper);
                    vst1q_s32(b.as_mut_ptr().cast(), lower);
                } else {
                    vst1_s16(t.as_mut_ptr().cast(), vmovn_s32(upper));
                    vst1_s16(b.as_mut_ptr().cast(), vmovn_s32(lower));
                }
                vst1q_u32(l.as_mut_ptr(), vuzp2q_u32(ea, eb));
            }
            widest = widest.max(ba).max(bb);
            at += u64::from(ta) + u64::from(tb);
            done += 2;
        }
        (done, at, widest)
    }

    /// The most quads one round of the two passes takes: the first pass's
    /// results for them sit on the stack.
    const CHUNK: usize = 64;

    /// The first pass's results for one chunk of quads, a quad's four bytes in
    /// a word: each sample's first bit counted from the quad's first byte, its
    /// count, its implicit bit, and the quad's first byte, counted from bit
    /// `at`'s byte.
    struct Prepared {
        rel: Words,
        counts: Words,
        implicit: Words,
        byte: Words,
    }

    /// A word a quad, written by the first pass before the second reads it: clearing them for every block costs more than a
    /// narrow block's samples.
    type Words = [MaybeUninit<u32>; CHUNK];

    impl Prepared {
        fn new() -> Self {
            let words = [const { MaybeUninit::uninit() }; CHUNK];
            Prepared { rel: words, counts: words, implicit: words, byte: words }
        }
    }

    /// Bit `j` of each lane's low four bits moved to bit 0 of its byte `j`, as
    /// [`super::spread`] does.
    #[inline(always)]
    fn spread4(x: uint32x4_t) -> uint32x4_t {
        // SAFETY: NEON is part of every aarch64 target.
        unsafe { vandq_u32(vmulq_u32(x, vdupq_n_u32(0x0020_4081)), vdupq_n_u32(0x0101_0101)) }
    }

    /// The first pass over quads `from..from + size` (`size` a multiple of
    /// four), four quads a vector, into `out`. Returns the bit after the last
    /// quad's, counted from `at`'s byte, the widest bound among the quads it
    /// saw, and whether it took them all: at a bound above 24 it stops, `size`
    /// cut to the quads of the fours before.
    ///
    /// # Safety
    ///
    /// `from + size` quads exist, and past the first line-pair `above` holds
    /// `2 * (from + size) + 2` columns; `size` is at most [`CHUNK`].
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn counts_pass(
        quads: &[u32],
        above: &[u32],
        first: bool,
        from: usize,
        size: &mut usize,
        at: u64,
        out: &mut Prepared,
    ) -> (u32, u32, bool) {
        // SAFETY: NEON is part of every aarch64 target; the caller keeps the
        // loads within `quads` and `above`, and `g + 4` within the chunk.
        unsafe {
            let ones = vdupq_n_u32(1);
            let zero = vdupq_n_u32(0);
            let bytes = vdupq_n_u32(0x0101_0101);
            let mut carry = vdupq_n_u32((at & 7) as u32);
            let mut widest = zero;
            let mut g = 0;
            while g < *size {
                let qi = from + g;
                let e = vld1q_u32(quads.as_ptr().add(qi));
                let rho = vandq_u32(e, vdupq_n_u32(15));
                let kappa = if first {
                    ones
                } else {
                    // Each quad's four values above, ORed: columns `2q` to
                    // `2q + 3`, as even and odd halves of two loads.
                    let a = vld2q_u32(above.as_ptr().add(2 * qi));
                    let b = vld2q_u32(above.as_ptr().add(2 * qi + 2));
                    let or = vorrq_u32(vorrq_u32(a.0, a.1), vorrq_u32(b.0, b.1));
                    let peak = vsubq_u32(vdupq_n_u32(32), vclzq_u32(or));
                    let single = vceqq_u32(vandq_u32(rho, vsubq_u32(rho, ones)), zero);
                    vbslq_u32(single, ones, vmaxq_u32(vqsubq_u32(peak, ones), ones))
                };
                let bound = vaddq_u32(kappa, vandq_u32(vshrq_n_u32::<16>(e), vdupq_n_u32(0xFF)));
                widest = vmaxq_u32(widest, bound);
                if vmaxvq_u32(bound) > 24 {
                    *size = g;
                    return (vgetq_lane_u32::<0>(carry), vmaxvq_u32(widest), false);
                }
                // Byte `j` of a lane: the count of sample `j`, `bound - k_j`
                // where significant; its implicit bit.
                let sig = vmulq_u32(spread4(rho), vdupq_n_u32(0xFF));
                let k = spread4(vandq_u32(vshrq_n_u32::<5>(e), vdupq_n_u32(15)));
                let implicit = spread4(vandq_u32(vshrq_n_u32::<9>(e), vdupq_n_u32(15)));
                let counts = vandq_u32(vsubq_u32(vmulq_u32(bound, bytes), k), sig);
                // Within a quad, each sample starts after the counts before it;
                // across quads, after the running sum of the totals.
                let total = vshrq_n_u32::<24>(vmulq_u32(counts, bytes));
                let within = vmulq_u32(counts, vdupq_n_u32(0x0101_0100));
                let s = vaddq_u32(total, vextq_u32::<3>(zero, total));
                let s = vaddq_u32(s, vextq_u32::<2>(zero, s));
                let start = vaddq_u32(vsubq_u32(s, total), carry);
                carry = vaddq_u32(carry, vdupq_laneq_u32::<3>(s));
                let rel = vaddq_u32(within, vmulq_u32(vandq_u32(start, vdupq_n_u32(7)), bytes));
                vst1q_u32(out.rel.as_mut_ptr().add(g).cast(), rel);
                vst1q_u32(out.counts.as_mut_ptr().add(g).cast(), counts);
                vst1q_u32(out.implicit.as_mut_ptr().add(g).cast(), implicit);
                vst1q_u32(out.byte.as_mut_ptr().add(g).cast(), vshrq_n_u32::<3>(start));
                g += 4;
            }
            (vgetq_lane_u32::<0>(carry), vmaxvq_u32(widest), true)
        }
    }

    /// One quad's coefficients and the `2t + 1` of its samples from its window
    /// `w`, given each sample's first bit in the window `rel`, its count `m`
    /// and its implicit bit `imp`.
    #[inline(always)]
    fn values(
        w: &[u8; 16],
        rel: uint32x4_t,
        m: uint32x4_t,
        imp: uint32x4_t,
        shift: int32x4_t,
        one: uint32x4_t,
    ) -> (uint32x4_t, uint32x4_t) {
        // SAFETY: NEON is part of every aarch64 target, and the one load reads
        // the sixteen bytes `w` borrows.
        unsafe {
            let ones = vdupq_n_u32(1);
            let idx = vmlaq_n_u32(vdupq_n_u32(0x0302_0100), vshrq_n_u32::<3>(rel), 0x0101_0101);
            let got = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(w.as_ptr()), vreinterpretq_u8_u32(idx)));
            let sj = vreinterpretq_s32_u32(vandq_u32(rel, vdupq_n_u32(7)));
            let v = vshlq_u32(got, vnegq_s32(sj));
            let ms = vreinterpretq_s32_u32(m);
            let field = vandq_u32(v, vsubq_u32(vshlq_u32(ones, ms), ones));
            let nu = vorrq_u32(field, vshlq_u32(imp, ms));
            let t = vshrq_n_u32::<1>(nu);
            let s = vandq_u32(nu, ones);
            let keep = vtstq_u32(m, m);
            let mag = vaddq_u32(vshlq_u32(t, shift), vandq_u32(one, keep));
            let neg = vreinterpretq_u32_s32(vnegq_s32(vreinterpretq_s32_u32(s)));
            (vaddq_u32(veorq_u32(mag, neg), s), vandq_u32(vorrq_u32(nu, ones), keep))
        }
    }

    /// [`values`] for two quads at once in 16-bit lanes, for a 16-bit output,
    /// each from its own window, every count at most 9: the coefficients cut to
    /// 16 bits, exactly, as [`pair16`] makes them.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn values16(
        wa: &[u8; 16],
        wb: &[u8; 16],
        rel: uint16x8_t,
        m: uint16x8_t,
        imp: uint16x8_t,
        shift: int16x8_t,
        one: uint16x8_t,
    ) -> (uint16x8_t, uint16x8_t) {
        // SAFETY: NEON is part of every aarch64 target, and the loads read the
        // sixteen bytes each window borrows.
        unsafe {
            let ones = vdupq_n_u16(1);
            let from = vcombine_u16(vdup_n_u16(0x0100), vdup_n_u16(0x1110));
            let idx = vmlaq_n_u16(from, vshrq_n_u16::<3>(rel), 0x0101);
            let table = uint8x16x2_t(vld1q_u8(wa.as_ptr()), vld1q_u8(wb.as_ptr()));
            let got = vreinterpretq_u16_u8(vqtbl2q_u8(table, vreinterpretq_u8_u16(idx)));
            let v = vshlq_u16(got, vnegq_s16(vreinterpretq_s16_u16(vandq_u16(rel, vdupq_n_u16(7)))));
            let ms = vreinterpretq_s16_u16(m);
            let field = vandq_u16(v, vsubq_u16(vshlq_u16(ones, ms), ones));
            let nu = vorrq_u16(field, vshlq_u16(imp, ms));
            let t = vshrq_n_u16::<1>(nu);
            let s = vandq_u16(nu, ones);
            let keep = vtstq_u16(m, m);
            let mag = vaddq_u16(vshlq_u16(t, shift), vandq_u16(one, keep));
            (vaddq_u16(veorq_u16(mag, vsubq_u16(vdupq_n_u16(0), s)), s), vandq_u16(vorrq_u16(nu, ones), keep))
        }
    }

    /// The line-pair in two passes a chunk at a time: the first finds every
    /// quad's counts and places at once ([`counts_pass`]), so the second's
    /// quads wait on nothing before them. The quads past the last whole four,
    /// or past a bound above 24 or a window past the end of `bits`, go to
    /// [`one_pass`].
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn two_pass<S: Sample>(
        bits: &[u8],
        mut at: u64,
        quads: &[u32],
        above: &[u32],
        first: bool,
        shift: u32,
        one: u32,
        top: &mut [S],
        bottom: &mut [S],
        below: &mut [u32],
        prepared: &mut Prepared,
    ) -> (usize, u64, u32) {
        // SAFETY: NEON is part of every aarch64 target.
        let (shiftv, onev) = unsafe { (vdupq_n_s32(shift as i32), vdupq_n_u32(one)) };
        // SAFETY: as above.
        let (shift16, one16) = unsafe { (vdupq_n_s16(shift.min(16) as i16), vdupq_n_u16(one as u16)) };
        let n = quads.len();
        let (mut done, mut widest) = (0, 0);
        while n - done >= 4 {
            let mut size = ((n - done) & !3).min(CHUNK);
            // SAFETY: `done + size` quads exist, `above` holds `2n + 2` columns,
            // and `size` is at most a chunk.
            let (end, wide, whole) = unsafe { counts_pass(quads, above, first, done, &mut size, at, prepared) };
            widest = widest.max(wide);
            // Pairs whose two windows lie within `bits`: the windows' starts
            // rise from quad to quad.
            let base = usize::try_from(at >> 3).unwrap_or(usize::MAX);
            // SAFETY: the first pass wrote every word of the first `size` quads, and all the reads below are of those.
            let word = |a: &Words, q: usize| unsafe { a[..size][q].assume_init() };
            let fits =
                |q: usize| base.checked_add(word(&prepared.byte, q) as usize + 16).is_some_and(|e| e <= bits.len());
            let mut pairs = size / 2;
            while pairs > 0 && !fits(2 * pairs - 1) {
                pairs -= 1;
            }
            let window = |q: usize| -> &[u8; 16] {
                let from = base + word(&prepared.byte, q) as usize;
                bits[from..from + 16].try_into().unwrap()
            };
            for p in 0..pairs {
                let (q, col) = (2 * p, 2 * (done + 2 * p));
                let pick = |a: &Words| (u64::from(word(a, q + 1)) << 32) | u64::from(word(a, q));
                // SAFETY: NEON is part of every aarch64 target; each store
                // writes four elements at `col`, within the line's `2n`.
                unsafe {
                    let rel = vmovl_u8(vcreate_u8(pick(&prepared.rel)));
                    let m = vmovl_u8(vcreate_u8(pick(&prepared.counts)));
                    let imp = vmovl_u8(vcreate_u8(pick(&prepared.implicit)));
                    if !S::WIDE && vmaxvq_u16(m) <= 9 {
                        let (out, passed) = values16(window(q), window(q + 1), rel, m, imp, shift16, one16);
                        vst1_s16(top.as_mut_ptr().add(col).cast(), vreinterpret_s16_u16(vget_low_u16(vuzp1q_u16(out, out))));
                        vst1_s16(bottom.as_mut_ptr().add(col).cast(), vreinterpret_s16_u16(vget_low_u16(vuzp2q_u16(out, out))));
                        vst1q_u32(below.as_mut_ptr().add(col), vmovl_u16(vget_low_u16(vuzp2q_u16(passed, passed))));
                        continue;
                    }
                    let wide = |x: uint16x4_t| vmovl_u16(x);
                    let (oa, ea) = values(window(q), wide(vget_low_u16(rel)), wide(vget_low_u16(m)), wide(vget_low_u16(imp)), shiftv, onev);
                    let (ob, eb) = values(window(q + 1), wide(vget_high_u16(rel)), wide(vget_high_u16(m)), wide(vget_high_u16(imp)), shiftv, onev);
                    let upper = vreinterpretq_s32_u32(vuzp1q_u32(oa, ob));
                    let lower = vreinterpretq_s32_u32(vuzp2q_u32(oa, ob));
                    if S::WIDE {
                        vst1q_s32(top.as_mut_ptr().add(col).cast(), upper);
                        vst1q_s32(bottom.as_mut_ptr().add(col).cast(), lower);
                    } else {
                        vst1_s16(top.as_mut_ptr().add(col).cast(), vmovn_s32(upper));
                        vst1_s16(bottom.as_mut_ptr().add(col).cast(), vmovn_s32(lower));
                    }
                    vst1q_u32(below.as_mut_ptr().add(col), vuzp2q_u32(ea, eb));
                }
            }
            let taken = 2 * pairs;
            if taken < size {
                // The next quad's first bit, from its byte and its first
                // sample's place in it.
                let q = taken;
                at = (at & !7) + 8 * u64::from(word(&prepared.byte, q)) + u64::from(word(&prepared.rel, q) & 0xFF);
                done += taken;
                break;
            }
            at = (at & !7) + u64::from(end);
            done += size;
            if !whole {
                break;
            }
        }
        let rest = (&mut top[2 * done..], &mut bottom[2 * done..], &mut below[2 * done..]);
        let (more, at, wide) = one_pass(bits, at, &quads[done..], &above[2 * done..], first, shift, one, rest.0, rest.1, rest.2);
        (done + more, at, widest.max(wide))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn line_pair<S: Sample>(
        bits: &[u8],
        at: u64,
        quads: &[u32],
        above: &[u32],
        first: bool,
        shift: u32,
        one: u32,
        top: &mut [S],
        bottom: &mut [S],
        below: &mut [u32],
    ) -> (usize, u64, u32) {
        two_pass(bits, at, quads, above, first, shift, one, top, bottom, below, &mut Prepared::new())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn block<S: Sample>(
        bits: &[u8],
        quads: &[u32],
        stride: usize,
        qw: usize,
        qh: usize,
        shift: u32,
        one: u32,
        out: &mut [S],
        out_stride: usize,
        exps: &mut [u32],
    ) -> (u64, u32) {
        let mut prepared = Prepared::new();
        super::by_lines(bits, quads, stride, qw, qh, out, out_stride, exps, |b, at, q, a, f, t, d, l| {
            let (done, at, widest) = two_pass(b, at, q, a, f, shift, one, t, d, l, &mut prepared);
            let (at, rest) = super::scalar_from(done, b, at, q, a, f, shift, one, t, d, l);
            (at, widest.max(rest))
        })
    }
}

#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
mod x86 {
    use super::Sample;
    use std::arch::x86_64::*;

    #[allow(clippy::too_many_arguments)]
    pub(super) fn line_pair<S: Sample>(
        bits: &[u8],
        at: u64,
        quads: &[u32],
        above: &[u32],
        first: bool,
        shift: u32,
        one: u32,
        top: &mut [S],
        bottom: &mut [S],
        below: &mut [u32],
    ) -> (usize, u64, u32) {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above.
            unsafe {
                let mut prepared = Prepared::new();
                let (done, at, widest) =
                    line_pair_avx2(bits, at, quads, above, first, shift, one, top, bottom, below, &mut prepared);
                (done, at, widest_of(widest))
            }
        } else {
            (0, at, 0)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn block<S: Sample>(
        bits: &[u8],
        quads: &[u32],
        stride: usize,
        qw: usize,
        qh: usize,
        shift: u32,
        one: u32,
        out: &mut [S],
        out_stride: usize,
        exps: &mut [u32],
    ) -> (u64, u32) {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above.
            unsafe { block_avx2(bits, quads, stride, qw, qh, shift, one, out, out_stride, exps) }
        } else {
            super::by_lines(bits, quads, stride, qw, qh, out, out_stride, exps, |b, at, q, a, f, t, d, l| {
                super::pair_scalar(b, at, q, a, f, shift, one, t, d, l)
            })
        }
    }

    /// [`block`] with every line-pair through [`line_pair_avx2`], its
    /// constants and the first pass's room set up once for the block.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    unsafe fn block_avx2<S: Sample>(
        bits: &[u8],
        quads: &[u32],
        stride: usize,
        qw: usize,
        qh: usize,
        shift: u32,
        one: u32,
        out: &mut [S],
        out_stride: usize,
        exps: &mut [u32],
    ) -> (u64, u32) {
        let mut prepared = Prepared::new();
        let mut widest = _mm256_setzero_si256();
        let (at, rest) = super::by_lines(bits, quads, stride, qw, qh, out, out_stride, exps, |b, at, q, a, f, t, d, l| {
            // SAFETY: AVX2 is this function's.
            let (done, at, wide) = unsafe { line_pair_avx2(b, at, q, a, f, shift, one, t, d, l, &mut prepared) };
            widest = _mm256_max_epu32(widest, wide);
            super::scalar_from(done, b, at, q, a, f, shift, one, t, d, l)
        });
        (at, widest_of(widest).max(rest))
    }

    /// The largest of the eight lanes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn widest_of(widest: __m256i) -> u32 {
        let w = _mm_max_epu32(_mm256_castsi256_si128(widest), _mm256_extracti128_si256::<1>(widest));
        let w = _mm_max_epu32(w, _mm_shuffle_epi32::<0b01_00_11_10>(w));
        let w = _mm_max_epu32(w, _mm_shuffle_epi32::<0b10_11_00_01>(w));
        _mm_cvtsi128_si32(w) as u32
    }

    /// The most quads one round of the two passes takes: the first pass's
    /// results for them sit on the stack.
    const CHUNK: usize = 64;

    /// The four bytes of each lane, every one set to the lane's first byte.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn first_byte_spread() -> __m256i {
        _mm256_setr_epi8(
            0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12, 0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12,
        )
    }

    /// Every lane below `k` set, the rest clear: the mask of a masked load or
    /// store of the first `k` of eight 32-bit lanes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn lanes_below(k: usize) -> __m256i {
        _mm256_cmpgt_epi32(_mm256_set1_epi32(k.min(8) as i32), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7))
    }

    /// The first pass over quads `from..from + size` (`size` a multiple of
    /// eight): for each, its four counts and its four implicit-bit masks as
    /// bytes, each sample's first bit counted from its quad's first byte, and
    /// that byte, counted from bit `at`'s byte. Returns the bit after the last
    /// quad's, counted from `at`'s byte, and the widest bound, or `None` when
    /// a bound passes 24: then `size` is cut to the quads before that eight.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    unsafe fn counts_pass(
        quads: &[u32],
        above: &[u32],
        first: bool,
        from: usize,
        size: &mut usize,
        at: u64,
        out: &mut Prepared,
    ) -> (u32, __m256i, bool) {
        let ones = _mm256_set1_epi32(1);
        let zero = _mm256_setzero_si256();
        let spread = first_byte_spread();
        let bit = _mm256_set1_epi32(0x0804_0201);
        let mut carry = _mm256_set1_epi32((at & 7) as i32);
        let mut widest = zero;
        let mut g = 0;
        while g < *size {
            let qi = from + g;
            // SAFETY: the caller keeps `qi + 8` within `quads` and, past the
            // first line-pair, `2 * qi + 18` within `above`.
            let e = unsafe { _mm256_loadu_si256(quads.as_ptr().add(qi).cast()) };
            let kappa = if first {
                ones
            } else {
                // Each quad's four values above, ORed: `p` ORs columns two
                // apart, so a quad's are its two neighbouring lanes of `p`.
                // SAFETY: as for `e`.
                let (p0, p1) = unsafe {
                    let a = above.as_ptr().add(2 * qi);
                    (
                        _mm256_or_si256(_mm256_loadu_si256(a.cast()), _mm256_loadu_si256(a.add(2).cast())),
                        _mm256_or_si256(_mm256_loadu_si256(a.add(8).cast()), _mm256_loadu_si256(a.add(10).cast())),
                    )
                };
                let q0 = _mm256_or_si256(p0, _mm256_srli_epi64::<32>(p0));
                let q1 = _mm256_or_si256(p1, _mm256_srli_epi64::<32>(p1));
                let even = _mm256_shuffle_ps::<0b10_00_10_00>(_mm256_castsi256_ps(q0), _mm256_castsi256_ps(q1));
                let x = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_castps_si256(even));
                // The bit length of `x` is two more than the exponent of its
                // `t = x >> 1`; a float holds `t` exactly below 2^24, and
                // `t >> 8` always.
                let t = _mm256_srli_epi32::<1>(x);
                let low = _mm256_srli_epi32::<23>(_mm256_castps_si256(_mm256_cvtepi32_ps(t)));
                let th = _mm256_srli_epi32::<8>(t);
                let high = _mm256_add_epi32(
                    _mm256_srli_epi32::<23>(_mm256_castps_si256(_mm256_cvtepi32_ps(th))),
                    _mm256_set1_epi32(8),
                );
                let biased = _mm256_blendv_epi8(low, high, _mm256_cmpgt_epi32(th, zero));
                let kappa = _mm256_max_epi32(_mm256_sub_epi32(biased, _mm256_set1_epi32(126)), ones);
                let rho = _mm256_and_si256(e, _mm256_set1_epi32(15));
                let single = _mm256_cmpeq_epi32(_mm256_and_si256(rho, _mm256_sub_epi32(rho, ones)), zero);
                _mm256_max_epi32(_mm256_andnot_si256(single, kappa), ones)
            };
            let bound = _mm256_add_epi32(kappa, _mm256_and_si256(_mm256_srli_epi32::<16>(e), _mm256_set1_epi32(0xFF)));
            widest = _mm256_max_epu32(widest, bound);
            if _mm256_movemask_epi8(_mm256_cmpgt_epi32(bound, _mm256_set1_epi32(24))) != 0 {
                *size = g;
                return (_mm256_extract_epi32::<0>(carry) as u32, widest, false);
            }
            // Byte `j` of a lane: the bound, and masks of bit `j` of `rho`,
            // `e_k` and `e_1`.
            let sig = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(e, spread), bit), bit);
            let k = _mm256_shuffle_epi8(_mm256_srli_epi32::<5>(e), spread);
            let at_bound = _mm256_cmpeq_epi8(_mm256_and_si256(k, bit), bit);
            let i = _mm256_shuffle_epi8(_mm256_srli_epi32::<9>(e), spread);
            let implicit = _mm256_cmpeq_epi8(_mm256_and_si256(i, bit), bit);
            // `bound - k_j` where significant: the mask is -1 where `k_j` is 1.
            let counts = _mm256_and_si256(_mm256_add_epi8(_mm256_shuffle_epi8(bound, spread), at_bound), sig);
            let total = _mm256_madd_epi16(
                _mm256_maddubs_epi16(counts, _mm256_set1_epi8(1)),
                _mm256_set1_epi16(1),
            );
            // Within a quad, each sample's first bit is the sum of the counts
            // before it.
            let a = _mm256_slli_epi32::<8>(counts);
            let within = _mm256_add_epi8(_mm256_add_epi8(a, _mm256_slli_epi32::<8>(a)), _mm256_slli_epi32::<16>(a));
            // Across quads, the running sum of the totals.
            let s = _mm256_add_epi32(total, _mm256_slli_si256::<4>(total));
            let s = _mm256_add_epi32(s, _mm256_slli_si256::<8>(s));
            let last = _mm256_shuffle_epi32::<0xFF>(s);
            let s = _mm256_add_epi32(s, _mm256_permute2x128_si256::<0x08>(last, last));
            let start = _mm256_add_epi32(_mm256_sub_epi32(s, total), carry);
            carry = _mm256_add_epi32(carry, _mm256_permutevar8x32_epi32(s, _mm256_set1_epi32(7)));
            let rel = _mm256_add_epi8(
                within,
                _mm256_shuffle_epi8(_mm256_and_si256(start, _mm256_set1_epi32(7)), spread),
            );
            // SAFETY: `g + 8` is within the chunk, which `Prepared` holds.
            unsafe {
                _mm256_storeu_si256(out.rel.as_mut_ptr().add(g).cast(), rel);
                _mm256_storeu_si256(out.counts.as_mut_ptr().add(g).cast(), counts);
                _mm256_storeu_si256(out.implicit.as_mut_ptr().add(g).cast(), implicit);
                _mm256_storeu_si256(out.byte.as_mut_ptr().add(g).cast(), _mm256_srli_epi32::<3>(start));
            }
            g += 8;
        }
        (_mm256_extract_epi32::<0>(carry) as u32, widest, true)
    }

    /// The first pass's results for one chunk of quads.
    struct Prepared {
        rel: [u32; CHUNK],
        counts: [u32; CHUNK],
        implicit: [u32; CHUNK],
        byte: [u32; CHUNK],
    }

    impl Prepared {
        fn new() -> Self {
            Prepared { rel: [0; CHUNK], counts: [0; CHUNK], implicit: [0; CHUNK], byte: [0; CHUNK] }
        }
    }

    /// The second pass's values for the quad pair at `$q` of a chunk the
    /// first pass prepared: its samples and the `2t + 1` each passes on, in
    /// eight lanes, the first quad's four samples first.
    macro_rules! pair_core {
        ($bits:expr, $base:expr, $prepared:expr, $q:expr,
         $ones:expr, $zero:expr, $onev:expr, $shiftv:expr, $spread:expr, $byte_in_lane:expr) => {{
            let (q, prepared, bits, base) = ($q, &*$prepared, $bits, $base);
            let r = _mm256_cvtepu8_epi32(_mm_loadl_epi64(prepared.rel.as_ptr().add(q).cast()));
            // Counts are at most 24 (the first pass stops past that); masked to
            // five bits, a shift by them needs no guard for counts past 31.
            let m = _mm256_and_si256(
                _mm256_cvtepu8_epi32(_mm_loadl_epi64(prepared.counts.as_ptr().add(q).cast())),
                _mm256_set1_epi32(31),
            );
            let imp = _mm256_cvtepi8_epi32(_mm_loadl_epi64(prepared.implicit.as_ptr().add(q).cast()));
            let wa = _mm_loadu_si128(bits.as_ptr().add(base + prepared.byte[q] as usize).cast());
            let wb = _mm_loadu_si128(bits.as_ptr().add(base + prepared.byte[q + 1] as usize).cast());
            let w = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(wa), wb);
            // Each lane gathers the four bytes from its first one.
            let idx = _mm256_add_epi32(_mm256_shuffle_epi8(_mm256_srli_epi32::<3>(r), $spread), $byte_in_lane);
            let v = _mm256_srlv_epi32(_mm256_shuffle_epi8(w, idx), _mm256_and_si256(r, _mm256_set1_epi32(7)));
            let top_bit = _mm256_sllv_epi32($ones, m);
            let nu =
                _mm256_or_si256(_mm256_and_si256(v, _mm256_sub_epi32(top_bit, $ones)), _mm256_and_si256(top_bit, imp));
            let neg = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<31>(nu));
            // A sample with a count keeps its value: its top bit is past bit 0.
            // (Asked of the bit, not the byte count, so that it stays in 32-bit
            // lanes rather than becoming a byte compare and a widening.)
            let keep = _mm256_cmpgt_epi32(top_bit, $ones);
            // A shift by a vector of counts: a shift by a register's count
            // takes the shuffle port as well on these cores.
            let mag =
                _mm256_add_epi32(_mm256_sllv_epi32(_mm256_srli_epi32::<1>(nu), $shiftv), _mm256_and_si256($onev, keep));
            (_mm256_sub_epi32(_mm256_xor_si256(mag, neg), neg), _mm256_and_si256(_mm256_or_si256(nu, $ones), keep))
        }};
    }

    /// The second pass for the quad pair at `$q` of a chunk the first pass
    /// prepared: its samples into `$top` and `$bottom` from column `$col`, and
    /// the `2t + 1` of its lower row into `$below` from there.
    macro_rules! pair_out {
        ($bits:expr, $base:expr, $prepared:expr, $q:expr, $top:expr, $bottom:expr, $below:expr, $col:expr,
         $ones:expr, $zero:expr, $onev:expr, $shiftv:expr, $spread:expr, $byte_in_lane:expr, $split:expr) => {{
            let (out, passed) =
                pair_core!($bits, $base, $prepared, $q, $ones, $zero, $onev, $shiftv, $spread, $byte_in_lane);
            let out = _mm256_permutevar8x32_epi32(out, $split);
            let passed = _mm256_permutevar8x32_epi32(passed, $split);
            let col = $col;
            // `S` is `i32` when wide and `i16` otherwise, whose samples are
            // the low halves of the lanes.
            if S::WIDE {
                _mm_storeu_si128($top.as_mut_ptr().add(col).cast(), _mm256_castsi256_si128(out));
                _mm_storeu_si128($bottom.as_mut_ptr().add(col).cast(), _mm256_extracti128_si256::<1>(out));
            } else {
                let low = _mm256_and_si256(out, _mm256_set1_epi32(0xFFFF));
                let packed = _mm256_packus_epi32(low, low);
                _mm_storel_epi64($top.as_mut_ptr().add(col).cast(), _mm256_castsi256_si128(packed));
                _mm_storel_epi64($bottom.as_mut_ptr().add(col).cast(), _mm256_extracti128_si256::<1>(packed));
            }
            _mm_storeu_si128($below.as_mut_ptr().add(col).cast(), _mm256_extracti128_si256::<1>(passed));
        }};
    }

    /// [`pair_out`] for the pairs at `$q` and `$q + 2` of a 16-bit line: both
    /// pairs' samples packed together and put in row order by one shuffle in
    /// each lane and one across them, and what their lower rows pass on in
    /// column order by two, where the pairs one at a time take eight.
    macro_rules! quads_out16 {
        ($bits:expr, $base:expr, $prepared:expr, $q:expr, $top:expr, $bottom:expr, $below:expr, $col:expr,
         $ones:expr, $zero:expr, $onev:expr, $shiftv:expr, $spread:expr, $byte_in_lane:expr,
         $group:expr, $group_hi:expr, $rows:expr) => {{
            let q = $q;
            let (out_a, pass_a) =
                pair_core!($bits, $base, $prepared, q, $ones, $zero, $onev, $shiftv, $spread, $byte_in_lane);
            let (out_b, pass_b) =
                pair_core!($bits, $base, $prepared, q + 2, $ones, $zero, $onev, $shiftv, $spread, $byte_in_lane);
            // Each sample's low half (16-bit samples are the low halves of the
            // lanes), samples 0 and 2 of a quad then 1 and 3: the first pair's
            // in the low eight bytes of each lane, the second pair's in the
            // high eight, so that lane 0 holds quads `q` and `q + 2` and lane 1
            // `q + 1` and `q + 3`. Then the 32-bit words in column order, top
            // row then bottom.
            let halves = _mm256_or_si256(_mm256_shuffle_epi8(out_a, $group), _mm256_shuffle_epi8(out_b, $group_hi));
            let rows = _mm256_permutevar8x32_epi32(halves, $rows);
            let col = $col;
            _mm_storeu_si128($top.as_mut_ptr().add(col).cast(), _mm256_castsi256_si128(rows));
            _mm_storeu_si128($bottom.as_mut_ptr().add(col).cast(), _mm256_extracti128_si256::<1>(rows));
            // What the lower rows pass on: samples 1 and 3 of each quad, in
            // lane 0 quads `q` and `q + 2`, in lane 1 the others, then in
            // column order as 64-bit pairs.
            let odd = _mm256_shuffle_ps::<0b11_01_11_01>(_mm256_castsi256_ps(pass_a), _mm256_castsi256_ps(pass_b));
            let below = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_castps_si256(odd));
            _mm256_storeu_si256($below.as_mut_ptr().add(col).cast(), below);
        }};
    }

    /// The quads of one line-pair that the two passes take, from the first:
    /// how many, the bit after them, and the widest bound among the quads the
    /// first pass saw, in eight lanes. The last quads, fewer than eight, go
    /// through the passes as eight, the rest zero quads, whose samples are
    /// left out.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn line_pair_avx2<S: Sample>(
        bits: &[u8],
        mut at: u64,
        quads: &[u32],
        above: &[u32],
        first: bool,
        shift: u32,
        one: u32,
        top: &mut [S],
        bottom: &mut [S],
        below: &mut [u32],
        prepared: &mut Prepared,
    ) -> (usize, u64, __m256i) {
        let ones = _mm256_set1_epi32(1);
        let zero = _mm256_setzero_si256();
        let onev = _mm256_set1_epi32(one as i32);
        let shiftv = _mm256_set1_epi32(shift as i32);
        let spread = first_byte_spread();
        let byte_in_lane = _mm256_set1_epi32(0x0302_0100);
        let split = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
        // For two pairs of a 16-bit line: in each lane, the low halves of
        // samples 0, 2, 1 and 3, into the lane's low eight bytes for the first
        // pair and its high eight for the second (-1 clears a byte); then the
        // words of the top row and of the bottom row.
        let group = _mm256_setr_epi8(
            0, 1, 8, 9, 4, 5, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 8, 9, 4, 5, 12, 13, -1, -1, -1, -1, -1, -1,
            -1, -1,
        );
        let group_hi = _mm256_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 8, 9, 4, 5, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 8, 9, 4, 5,
            12, 13,
        );
        // Read through a volatile load, which the compiler cannot see into:
        // with the order in view it merges the shuffles around this permute
        // into twice as many on the shuffle port.
        static ROWS: [i32; 8] = [0, 4, 2, 6, 1, 5, 3, 7];
        let rows = core::ptr::addr_of!(ROWS);
        // SAFETY: `ROWS` is a static of eight `i32`, aligned for them, and
        // read as such; an unaligned load takes any address.
        let rows = unsafe { _mm256_loadu_si256(core::ptr::read_volatile(&rows).cast()) };
        let mut widest = zero;
        let n = quads.len();
        let mut done = 0;
        // Whether every chunk so far was taken whole.
        let mut clean = true;
        while n - done >= 8 {
            let mut size = ((n - done) & !7).min(CHUNK);
            // SAFETY: `done + size` quads exist, and `above` holds two columns
            // a quad and two more.
            let (end, wide, whole) =
                unsafe { counts_pass(quads, above, first, done, &mut size, at, prepared) };
            widest = _mm256_max_epu32(widest, wide);
            // Pairs whose two windows lie within `bits`: the windows' starts
            // rise from quad to quad.
            let base = usize::try_from(at >> 3).unwrap_or(usize::MAX);
            let fits = |q: usize| {
                base.checked_add(prepared.byte[q] as usize + 16).is_some_and(|end| end <= bits.len())
            };
            let mut pairs = size / 2;
            while pairs > 0 && !fits(2 * pairs - 1) {
                pairs -= 1;
            }
            let mut p = 0;
            while p < pairs {
                // SAFETY: `2 * p + 1` (with two pairs, `2 * p + 3`) is within
                // the chunk; the windows were found within `bits` above; the
                // quads are within `quads`, so the stores stay within `top`,
                // `bottom` and `below`, which hold two columns a quad.
                unsafe {
                    if !S::WIDE && p + 1 < pairs {
                        quads_out16!(
                            bits, base, prepared, 2 * p, top, bottom, below, 2 * (done + 2 * p),
                            ones, zero, onev, shiftv, spread, byte_in_lane, group, group_hi, rows
                        );
                        p += 2;
                    } else {
                        pair_out!(
                            bits, base, prepared, 2 * p, top, bottom, below, 2 * (done + 2 * p),
                            ones, zero, onev, shiftv, spread, byte_in_lane, split
                        );
                        p += 1;
                    }
                }
            }
            let taken = 2 * pairs;
            if taken < size {
                // The next quad's first bit, from its byte and its first
                // sample's place in it.
                let q = taken;
                at = (at & !7) + 8 * u64::from(prepared.byte[q]) + u64::from(prepared.rel[q] & 0xFF);
                done += taken;
                clean = false;
                break;
            }
            at = (at & !7) + u64::from(end);
            done += size;
            if !whole {
                clean = false;
                break;
            }
        }
        let rest = n - done;
        if clean && rest > 0 {
            // The last quads as a chunk of eight, padded with zero quads, which
            // take no bits, pass nothing on and are never stored. Everything
            // stays in registers or in stores read back whole: a load across
            // smaller stores is not forwarded and waits for them.
            let mut eight = [0u32; 8];
            let mut over = [0u32; 18];
            // SAFETY: the mask takes quads `done..n` of `quads`, within it;
            // masked loads fault only on the lanes they read.
            unsafe {
                let q = _mm256_maskload_epi32(quads.as_ptr().add(done).cast(), lanes_below(rest));
                _mm256_storeu_si256(eight.as_mut_ptr().cast(), q);
            }
            // The first pass reads eighteen columns of the row above from the
            // chunk's first: in place when the row has room past its last quad
            // (the padded quads' bounds are 1 whatever is above them), else
            // from a copy.
            let src = &above[2 * done..];
            let above8: &[u32] = if src.len() >= 18 {
                src
            } else {
                over[..src.len()].copy_from_slice(src);
                &over
            };
            let mut size = 8;
            // SAFETY: the chunk is eight quads, and `above8` the eighteen
            // columns the first pass reads above them.
            let (end, wide, whole) = unsafe { counts_pass(&eight, above8, first, 0, &mut size, at, prepared) };
            let base = usize::try_from(at >> 3).unwrap_or(usize::MAX);
            let last = rest - 1 + rest % 2;
            let fits = base.checked_add(prepared.byte[last] as usize + 16).is_some_and(|end| end <= bits.len());
            if whole && fits {
                widest = _mm256_max_epu32(widest, wide);
                assert!(top.len() >= 2 * n && bottom.len() >= 2 * n && below.len() >= 2 * n);
                for p in 0..rest.div_ceil(2) {
                    // The pair's real quads, one or two, and its first column.
                    let (real, col) = ((rest - 2 * p).min(2), 2 * (done + 2 * p));
                    // SAFETY: `2 * p + 1` is within the chunk of eight; both
                    // windows lie within `bits`, as the last pair's does and
                    // the windows rise. Each masked store writes the real
                    // quads' samples, two a row each, within the line's `2n`.
                    unsafe {
                        let (out, passed) =
                            pair_core!(bits, base, prepared, 2 * p, ones, zero, onev, shiftv, spread, byte_in_lane);
                        let (out, passed) =
                            (_mm256_permutevar8x32_epi32(out, split), _mm256_permutevar8x32_epi32(passed, split));
                        // Rows as 32-bit lanes: two samples a quad when wide,
                        // one pair of 16-bit samples a quad otherwise.
                        let (rows, k) = if S::WIDE {
                            (out, 2 * real)
                        } else {
                            let low = _mm256_and_si256(out, _mm256_set1_epi32(0xFFFF));
                            (_mm256_packus_epi32(low, low), real)
                        };
                        let mask = _mm256_castsi256_si128(lanes_below(k));
                        _mm_maskstore_epi32(top.as_mut_ptr().add(col).cast(), mask, _mm256_castsi256_si128(rows));
                        _mm_maskstore_epi32(bottom.as_mut_ptr().add(col).cast(), mask, _mm256_extracti128_si256::<1>(rows));
                        let mask = _mm256_castsi256_si128(lanes_below(2 * real));
                        _mm_maskstore_epi32(below.as_mut_ptr().add(col).cast(), mask, _mm256_extracti128_si256::<1>(passed));
                    }
                }
                at = (at & !7) + u64::from(end);
                done = n;
            }
        }
        (done, at, widest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic generator, so the tests need no dependency.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn both(bits: &[u8], at: u64, quads: &[u32], above: &[u32], first: bool, shift: u32, one: u32) {
        let n = quads.len();
        let (mut t1, mut b1, mut e1) = (vec![7; 2 * n], vec![7; 2 * n], vec![7; 2 * n]);
        let (mut t2, mut b2, mut e2) = (vec![9; 2 * n], vec![9; 2 * n], vec![9; 2 * n]);
        let r1 = line_pair(bits, at, quads, above, first, shift, one, &mut t1, &mut b1, &mut e1);
        let r2 = pair_scalar(bits, at, quads, above, first, shift, one, &mut t2, &mut b2, &mut e2);
        assert_eq!((r1, &t1, &b1, &e1), (r2, &t2, &b2, &e2), "quads {quads:x?} above {above:?} at {at} first {first}");
        // The 16-bit line is the definition cut to 16 bits.
        let (mut t3, mut b3, mut e3) = (vec![7i16; 2 * n], vec![7i16; 2 * n], vec![7u32; 2 * n]);
        let (done, at3, w3) =
            dispatch::line_pair::<i16>(bits, at, quads, above, first, shift, one, &mut t3, &mut b3, &mut e3);
        let (at3, rest) = scalar_from(done, bits, at3, quads, above, first, shift, one, &mut t3, &mut b3, &mut e3);
        let cut = |v: &[i32]| v.iter().map(|&x| x as i16).collect::<Vec<_>>();
        assert_eq!(
            ((at3, w3.max(rest)), t3, b3, e3),
            (r2, cut(&t2), cut(&b2), e2),
            "16 bits: quads {quads:x?} above {above:?} at {at} first {first}"
        );
    }

    #[test]
    fn kernels_match_the_definition() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        // Miri interprets every operation, so it takes a small sample.
        for round in 0..if cfg!(miri) { 30 } else { 20_000 } {
            // Some lines run past one chunk of the two-pass kernels.
            let long = round % 10 == 9;
            let len = 1 + (rng.next() % if long { 1500 } else { 300 }) as usize;
            let bits: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
            let n = (rng.next() % if long { 200 } else { 40 }) as usize;
            // Residuals and exponents that mostly keep counts narrow enough for
            // the vector paths, with wide ones mixed in.
            let (u_max, e_max) = [(3, 8), (6, 14), (12, 20), (30, 30), (98, 32)][round % 5];
            let quads: Vec<u32> = (0..n)
                .map(|_| {
                    let rho = (rng.next() & 15) as u32;
                    let e_k = (rng.next() & 15) as u32 & rho;
                    let e_1 = (rng.next() & 15) as u32 & e_k;
                    rho | e_k << 5 | e_1 << 9 | ((rng.next() % (u_max + 1)) as u32) << 16
                })
                .collect();
            // Values of every bit length up to `e_max`, zeros among them.
            let mut above: Vec<u32> = (0..2 * n + 2)
                .map(|_| {
                    let len = rng.next() % (e_max + 1);
                    if len == 0 { 0 } else { (rng.next() as u32 >> (32 - len)) | 1 << (len - 1) | 1 }
                })
                .collect();
            above[0] = 0;
            above[2 * n + 1] = 0;
            let at = rng.next() % (8 * len as u64 + 16);
            let shift = (rng.next() % 32) as u32;
            let one = (rng.next() as u32) | 1;
            both(&bits, at, &quads, &above, round % 7 == 0, shift, one);
            both(&bits, at, &quads, &above, false, 0, 1);
        }
    }

    /// A block decoded whole is its line-pairs decoded one after another.
    #[test]
    fn a_block_is_its_line_pairs() {
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        for round in 0..if cfg!(miri) { 4 } else { 2000 } {
            let (qw, qh) = (1 + (rng.next() % 40) as usize, 1 + (rng.next() % 9) as usize);
            let stride = qw + 1 + (rng.next() % 3) as usize;
            let len = 1 + (rng.next() % 2000) as usize;
            let bits: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
            let u_max = [3, 6, 12, 30][round % 4];
            let quads: Vec<u32> = (0..qh * stride + 1)
                .map(|_| {
                    let rho = (rng.next() & 15) as u32;
                    let e_k = (rng.next() & 15) as u32 & rho;
                    let e_1 = (rng.next() & 15) as u32 & e_k;
                    rho | e_k << 5 | e_1 << 9 | ((rng.next() % (u_max + 1)) as u32) << 16
                })
                .collect();
            let shift = (rng.next() % 32) as u32;
            let one = (rng.next() as u32) | 1;
            let out_stride = 2 * qw + (rng.next() % 3) as usize;
            let mut got = vec![7i32; 2 * qh * out_stride];
            // Every other round with the room past each row, holding values
            // that must not matter.
            let mut exps = vec![9u32; 4 * qw + 4 + if round % 2 == 0 { EXPS_ROOM } else { 0 }];
            let r1 = block(&bits, &quads, stride, qw, qh, shift, one, &mut got, out_stride, &mut exps);
            let mut want = vec![7i32; 2 * qh * out_stride];
            let (mut above, mut below) = (vec![0u32; 2 * qw + 2], vec![0u32; 2 * qw + 2]);
            let (mut at, mut widest) = (0, 0);
            for qy in 0..qh {
                let (top, rest) = want[2 * qy * out_stride..].split_at_mut(out_stride);
                let w;
                (at, w) = pair_scalar(
                    &bits,
                    at,
                    &quads[qy * stride + 1..qy * stride + 1 + qw],
                    &above,
                    qy == 0,
                    shift,
                    one,
                    &mut top[..2 * qw],
                    &mut rest[..2 * qw],
                    &mut below[1..2 * qw + 1],
                );
                widest = widest.max(w);
                std::mem::swap(&mut above, &mut below);
            }
            assert_eq!((r1, &got), ((at, widest), &want), "{qw} x {qh} round {round}");
            // The 16-bit block is the 32-bit one cut to 16 bits.
            let mut narrow = vec![7i16; 2 * qh * out_stride];
            let r2 = block_i16(&bits, &quads, stride, qw, qh, shift, one, &mut narrow, out_stride, &mut exps);
            let cut: Vec<i16> = want.iter().map(|&v| v as i16).collect();
            assert_eq!((r2, &narrow), (r1, &cut), "{qw} x {qh} round {round}, 16 bits");
        }
    }

    #[test]
    fn a_quad_reads_its_own_bits() {
        // One quad on the first line-pair, all four samples significant, the
        // second at its bound and the third with its top bit implicit,
        // residual 2: bound 3, so counts 3, 2, 3, 3, from bit 2. First bit
        // lowest, the samples read 1 0 1 | 0 1 | 1 0 1 | 1 0 0.
        let q = 0b1111 | 0b0010 << 5 | 0b0100 << 9 | 2 << 16;
        let bits = [0b1101_0100u8, 0b0000_0110, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let (mut t, mut b, mut l) = ([0i32; 2], [0i32; 2], [0u32; 2]);
        let r = line_pair(&bits, 2, &[q], &[0; 4], true, 0, 1, &mut t, &mut b, &mut l);
        assert_eq!(r, (13, 3));
        // Sample 0 reads 5: t = 2, odd, -3. Sample 1 reads 2: t = 1, even, 2,
        // passing on 2t + 1 = 3. Sample 2 reads 5 with bit 3 set, 13: t = 6,
        // odd, -7. Sample 3 reads 1: t = 0, odd, -1, passing on 1.
        assert_eq!((t, b, l), ([-3, -7], [2, -1], [3, 1]));
    }
}
