// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// The arithmetic of this file follows an MIT / Apache-2.0 / Zlib licensed
// decoder; see NOTICE at the crate root.

//! NEON kernels, each the bit-exact vector form of its scalar twin in
//! [`crate::idct`] or [`crate::color`].
//!
//! NEON is part of the aarch64 baseline, so these are called without a
//! runtime check. Every intrinsic here is a register operation except the
//! loads and stores, whose bounds each function checks or asserts first.

#![allow(unsafe_code)]

use std::arch::aarch64::*;
use std::mem::MaybeUninit;

/// The lane arithmetic of an IDCT pass, on [`V8`] for a whole block and on
/// [`V4`] for half of one.
trait Lanes: Copy {
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    /// The multiply wraps, as the scalar twin's does.
    fn mul(self, k: i32) -> Self;
    fn shl12(self) -> Self;
    fn splat(k: i32) -> Self;
}

/// Eight `i32` lanes as two registers.
#[derive(Clone, Copy)]
struct V8(int32x4_t, int32x4_t);

/// Four `i32` lanes.
#[derive(Clone, Copy)]
struct V4(int32x4_t);

// SAFETY (every method of both impls): register-only NEON arithmetic,
// available on every aarch64.
impl Lanes for V8 {
    #[inline(always)]
    fn add(self, o: V8) -> V8 {
        unsafe { V8(vaddq_s32(self.0, o.0), vaddq_s32(self.1, o.1)) }
    }
    #[inline(always)]
    fn sub(self, o: V8) -> V8 {
        unsafe { V8(vsubq_s32(self.0, o.0), vsubq_s32(self.1, o.1)) }
    }
    #[inline(always)]
    fn mul(self, k: i32) -> V8 {
        unsafe { V8(vmulq_n_s32(self.0, k), vmulq_n_s32(self.1, k)) }
    }
    #[inline(always)]
    fn shl12(self) -> V8 {
        unsafe { V8(vshlq_n_s32::<12>(self.0), vshlq_n_s32::<12>(self.1)) }
    }
    #[inline(always)]
    fn splat(k: i32) -> V8 {
        unsafe { V8(vdupq_n_s32(k), vdupq_n_s32(k)) }
    }
}

impl Lanes for V4 {
    #[inline(always)]
    fn add(self, o: V4) -> V4 {
        unsafe { V4(vaddq_s32(self.0, o.0)) }
    }
    #[inline(always)]
    fn sub(self, o: V4) -> V4 {
        unsafe { V4(vsubq_s32(self.0, o.0)) }
    }
    #[inline(always)]
    fn mul(self, k: i32) -> V4 {
        unsafe { V4(vmulq_n_s32(self.0, k)) }
    }
    #[inline(always)]
    fn shl12(self) -> V4 {
        unsafe { V4(vshlq_n_s32::<12>(self.0)) }
    }
    #[inline(always)]
    fn splat(k: i32) -> V4 {
        unsafe { V4(vdupq_n_s32(k)) }
    }
}

/// The 8-point pass of [`crate::idct::idct`] on every lane at once, before
/// the final shift.
#[inline(always)]
fn pass<L: Lanes>(x: [L; 8], bias: i32) -> [L; 8] {
    let p1 = x[2].add(x[6]).mul(2217);
    let t2 = p1.add(x[6].mul(-7567));
    let t3 = p1.add(x[2].mul(3135));
    let t0 = x[0].add(x[4]).shl12();
    let t1 = x[0].sub(x[4]).shl12();
    let b = L::splat(bias);
    let x0 = t0.add(t3).add(b);
    let x3 = t0.sub(t3).add(b);
    let x1 = t1.add(t2).add(b);
    let x2 = t1.sub(t2).add(b);
    let (o0, o1, o2, o3) = (x[7], x[5], x[3], x[1]);
    let q3 = o0.add(o2);
    let q4 = o1.add(o3);
    let q1 = o0.add(o3);
    let q2 = o1.add(o2);
    let q5 = q3.add(q4).mul(4816);
    let q1 = q5.add(q1.mul(-3685));
    let q2 = q5.add(q2.mul(-10497));
    let q3 = q3.mul(-8034);
    let q4 = q4.mul(-1597);
    let o3 = o3.mul(6149).add(q1.add(q4));
    let o2 = o2.mul(12586).add(q2.add(q3));
    let o1 = o1.mul(8410).add(q2.add(q4));
    let o0 = o0.mul(1223).add(q1.add(q3));
    [x0.add(o3), x1.add(o2), x2.add(o1), x3.add(o0), x3.sub(o0), x2.sub(o1), x1.sub(o2), x0.sub(o3)]
}

/// [`pass`] with inputs 4 to 7 zero. It gives the same values, as the terms it
/// leaves out are additions of zero and products of it.
#[inline(always)]
fn pass4<L: Lanes>(x: [L; 4], bias: i32) -> [L; 8] {
    let p1 = x[2].mul(2217);
    let t3 = p1.add(x[2].mul(3135));
    let t0 = x[0].shl12();
    let b = L::splat(bias);
    let x0 = t0.add(t3).add(b);
    let x3 = t0.sub(t3).add(b);
    let x1 = t0.add(p1).add(b);
    let x2 = t0.sub(p1).add(b);
    let (o2, o3) = (x[3], x[1]);
    let q5 = o2.add(o3).mul(4816);
    let q1 = q5.add(o3.mul(-3685));
    let q2 = q5.add(o2.mul(-10497));
    let q3 = o2.mul(-8034);
    let q4 = o3.mul(-1597);
    let o3 = o3.mul(6149).add(q1.add(q4));
    let o2 = o2.mul(12586).add(q2.add(q3));
    let o1 = q2.add(q4);
    let o0 = q1.add(q3);
    [x0.add(o3), x1.add(o2), x2.add(o1), x3.add(o0), x3.sub(o0), x2.sub(o1), x1.sub(o2), x0.sub(o3)]
}

/// [`crate::idct::idct`], from coefficients in natural order to 8 rows of 8
/// samples, `stride` apart in `out`. Always done, so always `true`.
pub(crate) fn idct(c: &[i32; 64], out: &mut [u8], stride: usize) -> bool {
    assert!(out.len() >= 7 * stride + 8);
    // SAFETY: the loads read `c[8 * k..8 * k + 8]` inside the 64-entry array;
    // the stores write `out[r * stride..r * stride + 8]` for r < 8, inside
    // `out` by the assert above.
    unsafe {
        let mut x = [V8::splat(0); 8];
        for (k, v) in x.iter_mut().enumerate() {
            *v = V8(vld1q_s32(c.as_ptr().add(8 * k)), vld1q_s32(c.as_ptr().add(8 * k + 4)));
        }
        // Columns: each lane is a column, each register pair a row.
        let mut y: [V8; 8] = pass(x, 512);
        for v in &mut y {
            *v = V8(vshrq_n_s32::<10>(v.0), vshrq_n_s32::<10>(v.1));
        }
        rows_of(y, out, stride);
    }
    true
}

/// The bias of the row pass, which rounds and adds the level shift of 128
/// ahead of the final `>> 17`.
const ROW_BIAS: i32 = 512 + 65536 + (128 << 17);

/// Per input column of the row pass, its multiplied-out factor on each of
/// samples 0 to 3, from [`crate::idct::SHARED_FACTORS`] for an even column and
/// [`crate::idct::FLIPPED_FACTORS`] for an odd one. Sample `7 - i` takes the
/// even columns' factors of sample `i` as they are and the odd columns'
/// negated.
const ROW_FACTORS: [[i32; 4]; 8] = {
    let (s, f) = (crate::idct::SHARED_FACTORS, crate::idct::FLIPPED_FACTORS);
    let mut w = [[0i32; 4]; 8];
    let mut i = 0;
    while i < 4 {
        w[0][i] = s[i][0].0 as i32;
        w[4][i] = s[i][0].1 as i32;
        w[2][i] = s[i][1].0 as i32;
        w[6][i] = s[i][1].1 as i32;
        w[1][i] = f[i][0].0 as i32;
        w[7][i] = f[i][0].1 as i32;
        w[3][i] = f[i][1].0 as i32;
        w[5][i] = f[i][1].1 as i32;
        i += 1;
    }
    w
};

/// The row pass over the column pass's rows `y`, lane `u` of a row holding its
/// column `u`, stored as 8 rows of 8 samples `stride` apart. A row's samples
/// are its columns times their [`ROW_FACTORS`], one lane at a time, so the
/// rows need no transpose either way. Every sum is the pass's own sum
/// multiplied out, which wrapping 32-bit arithmetic keeps exact.
///
/// # Safety
///
/// `out` must hold `7 * stride + 8` bytes.
#[inline(always)]
unsafe fn rows_of(y: [V8; 8], out: &mut [u8], stride: usize) {
    // SAFETY: register-only NEON arithmetic and loads of `ROW_FACTORS`, then
    // `put_row` at `out[r * stride..]` for r < 8, inside `out` by the
    // caller's contract.
    unsafe {
        let w = ROW_FACTORS.map(|f| vld1q_s32(f.as_ptr()));
        let bias = vdupq_n_s32(ROW_BIAS);
        for (r, v) in y.into_iter().enumerate() {
            let even = vmlaq_laneq_s32::<0>(bias, w[0], v.0);
            let even = vmlaq_laneq_s32::<2>(even, w[2], v.0);
            let even = vmlaq_laneq_s32::<0>(even, w[4], v.1);
            let even = vmlaq_laneq_s32::<2>(even, w[6], v.1);
            let odd = vmulq_laneq_s32::<1>(w[1], v.0);
            let odd = vmlaq_laneq_s32::<3>(odd, w[3], v.0);
            let odd = vmlaq_laneq_s32::<1>(odd, w[5], v.1);
            let odd = vmlaq_laneq_s32::<3>(odd, w[7], v.1);
            put_row(even, odd, out.as_mut_ptr().add(r * stride));
        }
    }
}

/// [`rows_of`] for rows whose columns 4 to 7 are zero, given columns 0 to 3.
///
/// # Safety
///
/// `out` must hold `7 * stride + 8` bytes.
#[inline(always)]
unsafe fn rows_of_left(y: [int32x4_t; 8], out: &mut [u8], stride: usize) {
    // SAFETY: as `rows_of`.
    unsafe {
        let w = ROW_FACTORS.map(|f| vld1q_s32(f.as_ptr()));
        let bias = vdupq_n_s32(ROW_BIAS);
        for (r, v) in y.into_iter().enumerate() {
            let even = vmlaq_laneq_s32::<0>(bias, w[0], v);
            let even = vmlaq_laneq_s32::<2>(even, w[2], v);
            let odd = vmulq_laneq_s32::<1>(w[1], v);
            let odd = vmlaq_laneq_s32::<3>(odd, w[3], v);
            put_row(even, odd, out.as_mut_ptr().add(r * stride));
        }
    }
}

/// Shift, clamp and store a row whose samples 0 to 3 are `even + odd` and
/// whose samples 7 to 4, in that order, are `even - odd`. The shift by 17 is one by 16,
/// whose result always fits 16 bits, then one by 1 that clamps to a byte.
///
/// # Safety
///
/// `at` must be valid for writes of 8 bytes.
#[inline(always)]
unsafe fn put_row(even: int32x4_t, odd: int32x4_t, at: *mut u8) {
    // SAFETY: register-only NEON arithmetic, then a store of 8 bytes at `at`,
    // valid by the caller's contract.
    unsafe {
        let first = vshrn_n_s32::<16>(vaddq_s32(even, odd));
        let last = vrev64_s16(vshrn_n_s32::<16>(vsubq_s32(even, odd)));
        vst1_u8(at, vqshrun_n_s16::<1>(vcombine_s16(first, last)));
    }
}

/// [`idct`] of a block whose AC coefficients come as coded, each row
/// dequantised by `q` as it is loaded (the NEON form of
/// [`crate::simd::idct_masked`]), taking cheaper
/// passes using the caller's bitmask `used` of coded coefficient indices
/// (`(used & 32) == 0` means rows 4..7 are all zero, and `(used & 4) == 0`
/// means columns 4..7 are all zero). Always `true`.
pub(crate) fn idct_masked(c: &[i32; 64], used: usize, q: &super::Quantiser, out: &mut [u8], stride: usize) -> bool {
    assert!(out.len() >= 7 * stride + 8);
    let bottom = (used & 32) != 0;
    let right = (used & 4) != 0;
    // SAFETY: the loads read inside the 64-entry arrays `c` and `q.ac`, and
    // `out` holds `7 * stride + 8` bytes as the row stores require.
    unsafe {
        let (p, m) = (c.as_ptr(), q.ac.as_ptr());
        // Four coefficients from `o` on, dequantised: a 32-bit product that
        // wraps, as a scalar `wrapping_mul` does.
        let ld = |o: usize| vmulq_s32(vld1q_s32(p.add(o)), vld1q_s32(m.add(o)));
        if !right {
            let left: [V4; 8] = if bottom {
                let x: [V4; 8] = std::array::from_fn(|k| V4(ld(8 * k)));
                pass(x, 512)
            } else {
                let x = [
                    V4(ld(0)),
                    V4(ld(8)),
                    V4(ld(16)),
                    V4(ld(24)),
                ];
                pass4(x, 512)
            };
            rows_of_left(left.map(|v| vshrq_n_s32::<10>(v.0)), out, stride);
            return true;
        }
        let shift = |v: V8| V8(vshrq_n_s32::<10>(v.0), vshrq_n_s32::<10>(v.1));
        let y: [V8; 8] = if bottom {
            let x: [V8; 8] = std::array::from_fn(|k| V8(ld(8 * k), ld(8 * k + 4)));
            pass(x, 512).map(shift)
        } else {
            let x = [
                V8(ld(0), ld(4)),
                V8(ld(8), ld(12)),
                V8(ld(16), ld(20)),
                V8(ld(24), ld(28)),
            ];
            pass4(x, 512).map(shift)
        };
        rows_of(y, out, stride);
    }
    true
}

/// [`idct`] of a block from its 16-bit store, its coefficient rows 0 to
/// `ROWS - 1` (4 or 8) and, when `WIDE`, columns 0 to 7, else 0 to 3, the
/// rest zero. Each row is dequantised as it is loaded by a widening multiply by
/// its row of `q`, whose entries fit 16 bits, so the 32-bit products are the
/// scalar's exactly.
#[inline(always)]
fn coded<const ROWS: usize, const WIDE: bool>(c: &[i16; 64], q: &[int16x8_t; 8], out: &mut [u8], stride: usize) {
    assert!(out.len() >= 7 * stride + 8);
    // SAFETY: the loads read rows 0 to `ROWS - 1` of `c`, inside its 64
    // entries, and `out` holds `7 * stride + 8` bytes as the row stores
    // require.
    unsafe {
        let p = c.as_ptr();
        if WIDE {
            let row = |k: usize| {
                let v = vld1q_s16(p.add(8 * k));
                V8(vmull_s16(vget_low_s16(v), vget_low_s16(q[k])), vmull_high_s16(v, q[k]))
            };
            let y: [V8; 8] = if ROWS == 8 { pass(std::array::from_fn(row), 512) } else { pass4(std::array::from_fn(row), 512) };
            rows_of(y.map(|v| V8(vshrq_n_s32::<10>(v.0), vshrq_n_s32::<10>(v.1))), out, stride);
        } else {
            let row = |k: usize| V4(vmull_s16(vld1_s16(p.add(8 * k)), vget_low_s16(q[k])));
            let y: [V4; 8] = if ROWS == 8 { pass(std::array::from_fn(row), 512) } else { pass4(std::array::from_fn(row), 512) };
            rows_of_left(y.map(|v| vshrq_n_s32::<10>(v.0)), out, stride);
        }
    }
}

/// A quantisation table's rows as [`coded`] takes them.
pub(crate) struct Coded([int16x8_t; 8]);

impl Coded {
    /// `None` for a table with an entry past 16 bits.
    pub(crate) fn new(q: &super::Quantiser) -> Option<Coded> {
        let q = &q.ac;
        if q.iter().any(|&m| !(0..=i32::from(i16::MAX)).contains(&m)) {
            return None;
        }
        // SAFETY: each load reads eight `i32` of a row of `q`.
        Some(Coded(std::array::from_fn(|k| unsafe {
            vcombine_s16(vmovn_s32(vld1q_s32(q.as_ptr().add(8 * k))), vmovn_s32(vld1q_s32(q.as_ptr().add(8 * k + 4))))
        })))
    }
}

/// [`idct`] of block `c`, all its coefficients as coded, dequantised by `q`,
/// through the [`coded`] kernel its own shape allows.
#[inline(always)]
pub(crate) fn idct_coded(c: &[i16; 64], q: &Coded, out: &mut [u8], stride: usize) {
    // SAFETY: the loads read the eight rows of `c`; the rest are register
    // operations.
    let (lower, right) = unsafe {
        let r: [uint16x8_t; 8] = std::array::from_fn(|k| vreinterpretq_u16_s16(vld1q_s16(c.as_ptr().add(8 * k))));
        let or = |a: usize| vorrq_u16(vorrq_u16(r[a], r[a + 1]), vorrq_u16(r[a + 2], r[a + 3]));
        let (top, low) = (or(0), or(4));
        let low = vreinterpretq_u64_u16(low);
        let all = vorrq_u64(low, vreinterpretq_u64_u16(top));
        (vgetq_lane_u64::<0>(low) | vgetq_lane_u64::<1>(low), vgetq_lane_u64::<1>(all))
    };
    match (lower != 0, right != 0) {
        (false, false) => coded::<4, false>(c, &q.0, out, stride),
        (false, true) => coded::<4, true>(c, &q.0, out, stride),
        (true, false) => coded::<8, false>(c, &q.0, out, stride),
        (true, true) => coded::<8, true>(c, &q.0, out, stride),
    }
}

/// [`super::idct_row_coded`], per block a flat fill or the [`coded`] kernel
/// its fill's shape allows (rows 4 to 7 and columns 4 to 7 each in or out),
/// the full one for a block that is not `sparse`. `false`, leaving the row to
/// the scalar path, for a table with an entry past 16 bits.
pub(crate) fn idct_row_coded(blocks: &[[i16; 64]], fills: &[u64], q: &super::Quantiser, sparse: bool, out: &mut [u8], stride: usize) -> bool {
    let Some(Coded(q16)) = Coded::new(q) else { return false };
    let q = &q.ac;
    assert!(fills.len() == blocks.len(), "a fill per block");
    assert!(blocks.is_empty() || out.len() >= 7 * stride + 8 * blocks.len(), "a block past its plane");
    for (k, (c, &fill)) in blocks.iter().zip(fills).enumerate() {
        let at = &mut out[8 * k..];
        if fill == 0 {
            crate::idct::dc_only(i32::from(c[0]).wrapping_mul(q[0]), at, stride);
        } else if !sparse {
            coded::<8, true>(c, &q16, at, stride);
        } else {
            // The shape from the fill rather than from the coefficients: a
            // coded zero stays zero once dequantised, so it covers them.
            match (fill & super::LOWER_ROWS != 0, fill & super::RIGHT_COLUMNS != 0) {
                (false, false) => coded::<4, false>(c, &q16, at, stride),
                (false, true) => coded::<4, true>(c, &q16, at, stride),
                (true, false) => coded::<8, false>(c, &q16, at, stride),
                (true, true) => coded::<8, true>(c, &q16, at, stride),
            }
        }
    }
    true
}

/// [`idct`] taking cheaper passes where the bottom half of the block's rows
/// (coefficient rows 4 to 7) or the right half of its columns is zero, which
/// is the common shape of a chroma block. Always done, so always `true`.
///
/// The result is [`idct`]'s exactly. A zero right half gives column passes of
/// `(0 + 512) >> 10 = 0` there, so the row pass sees zero inputs 4 to 7; and
/// [`pass4`] is [`pass`] on zero inputs 4 to 7.
pub(crate) fn idct_sparse(c: &[i32; 64], out: &mut [u8], stride: usize) -> bool {
    // SAFETY: reads 64 i32s from `c`.
    let used = unsafe {
        let p = c.as_ptr();
        let mut x = [V8::splat(0); 8];
        for (k, v) in x.iter_mut().enumerate() {
            *v = V8(vld1q_s32(p.add(8 * k)), vld1q_s32(p.add(8 * k + 4)));
        }
        let any = |a: int32x4_t, b: int32x4_t, c: int32x4_t, d: int32x4_t| {
            vmaxvq_u32(vreinterpretq_u32_s32(vorrq_s32(vorrq_s32(a, b), vorrq_s32(c, d)))) != 0
        };
        let bottom = any(vorrq_s32(x[4].0, x[4].1), vorrq_s32(x[5].0, x[5].1), vorrq_s32(x[6].0, x[6].1), vorrq_s32(x[7].0, x[7].1));
        let right = any(vorrq_s32(x[0].1, x[1].1), vorrq_s32(x[2].1, x[3].1), vorrq_s32(x[4].1, x[5].1), vorrq_s32(x[6].1, x[7].1));
        (usize::from(bottom) << 5) | (usize::from(right) << 2)
    };
    idct_masked(c, used, &super::UNIT, out, stride)
}

/// [`crate::color::ycc_to_rgb`], 16 pixels at a time; returns the pixels done,
/// leaving the rest to the scalar twin.
///
/// Red and blue take 16-bit lanes. With `c` the chroma difference and the
/// scalar's constants `K = 22970` (red) and `29032` (blue), the scalar value is
/// `(Y * 16384 + 8191 + c * K) >> 14`, which is `Y + c + ((8191 + c * k) >> 14)`
/// for `k = K - 16384` (6586, 12648). `vqrdmulh(c, 2k)` is
/// `(c * k + 8192) >> 14`, which differs from that last term only where
/// `c * k + 8192` is a multiple of 16384, a rounding tie. For red that needs
/// `c * 3293` to be 4096 mod 8192, so `c` to be 4096 mod 8192 (3293 is odd);
/// for blue `c * 1581` 1024 mod 2048, so `c` 1024 mod 2048. No `c` in
/// `[-128, 127]` is either, so the two agree on every input, and the sums stay
/// far inside 16 bits. Green keeps the 32-bit sum of both products.
pub(crate) fn ycc_to_rgb(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [MaybeUninit<u8>]) -> usize {
    let n = y.len().min(cb.len()).min(cr.len()).min(out.len() / 3) / 16 * 16;
    // SAFETY: each step reads 16 bytes at `i < n` from inputs at least `n`
    // long and writes 48 bytes at `3 * i` into an output at least `3 * n`.
    unsafe {
        let bias = vdupq_n_s16(128);
        let round = vdupq_n_s32((1 << 13) - 1);
        let mut i = 0;
        while i < n {
            let yv = vld1q_u8(y.as_ptr().add(i));
            let cbv = vld1q_u8(cb.as_ptr().add(i));
            let crv = vld1q_u8(cr.as_ptr().add(i));
            let mut rgb = [[vdup_n_u8(0); 2]; 3];
            for (h, (y8, cb8, cr8)) in [
                (vget_low_u8(yv), vget_low_u8(cbv), vget_low_u8(crv)),
                (vget_high_u8(yv), vget_high_u8(cbv), vget_high_u8(crv)),
            ]
            .into_iter()
            .enumerate()
            {
                let y16 = vreinterpretq_s16_u16(vmovl_u8(y8));
                let cb16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(cb8)), bias);
                let cr16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(cr8)), bias);
                let r = vaddq_s16(vaddq_s16(y16, cr16), vqrdmulhq_n_s16(cr16, 13172));
                let b = vaddq_s16(vaddq_s16(y16, cb16), vqrdmulhq_n_s16(cb16, 25296));
                let glo = vmlal_n_s16(vmlal_n_s16(round, vget_low_s16(cr16), -11700), vget_low_s16(cb16), -5638);
                let ghi = vmlal_n_s16(vmlal_n_s16(round, vget_high_s16(cr16), -11700), vget_high_s16(cb16), -5638);
                let g = vaddq_s16(y16, vcombine_s16(vshrn_n_s32::<14>(glo), vshrn_n_s32::<14>(ghi)));
                rgb[0][h] = vqmovun_s16(r);
                rgb[1][h] = vqmovun_s16(g);
                rgb[2][h] = vqmovun_s16(b);
            }
            let v = uint8x16x3_t(
                vcombine_u8(rgb[0][0], rgb[0][1]),
                vcombine_u8(rgb[1][0], rgb[1][1]),
                vcombine_u8(rgb[2][0], rgb[2][1]),
            );
            vst3q_u8(out.as_mut_ptr().cast::<u8>().add(3 * i), v);
            i += 16;
        }
    }
    n
}

/// [`crate::color::interleave3`], 16 pixels at a time; returns the pixels done.
pub(crate) fn interleave3(a: &[u8], b: &[u8], c: &[u8], out: &mut [MaybeUninit<u8>]) -> usize {
    let n = a.len().min(b.len()).min(c.len()).min(out.len() / 3) / 16 * 16;
    // SAFETY: as in `ycc_to_rgb`.
    unsafe {
        let mut i = 0;
        while i < n {
            let v = uint8x16x3_t(vld1q_u8(a.as_ptr().add(i)), vld1q_u8(b.as_ptr().add(i)), vld1q_u8(c.as_ptr().add(i)));
            vst3q_u8(out.as_mut_ptr().cast::<u8>().add(3 * i), v);
            i += 16;
        }
    }
    n
}

/// [`crate::color::gray_to_rgb`], 16 pixels at a time; returns the pixels done.
pub(crate) fn gray_to_rgb(y: &[u8], out: &mut [MaybeUninit<u8>]) -> usize {
    let n = y.len().min(out.len() / 3) / 16 * 16;
    // SAFETY: as in `ycc_to_rgb`.
    unsafe {
        let mut i = 0;
        while i < n {
            let v = vld1q_u8(y.as_ptr().add(i));
            vst3q_u8(out.as_mut_ptr().cast::<u8>().add(3 * i), uint8x16x3_t(v, v, v));
            i += 16;
        }
    }
    n
}

/// Bit-exact 8-bit vertical triangle filter `((3 * cur + near + 2) >> 2)` =
/// `vrhadd(cur, vhadd(cur, near))`, 16 bytes at a time; returns bytes done.
pub(crate) fn upsample_v2(cur: &[u8], near: &[u8], out: &mut [u8]) -> usize {
    let n = cur.len().min(near.len()).min(out.len());
    if n < 16 {
        return 0;
    }
    // SAFETY: NEON is baseline on aarch64; each load/store touches 16 bytes
    // at `at + 16 <= n`, inside `cur`, `near`, and `out`.
    unsafe {
        let mut i = 0;
        loop {
            // The last pass overlaps the one before it rather than leave a tail.
            let at = i.min(n - 16);
            let c = vld1q_u8(cur.as_ptr().add(at));
            let nr = vld1q_u8(near.as_ptr().add(at));
            let res = vrhaddq_u8(c, vhaddq_u8(c, nr));
            vst1q_u8(out.as_mut_ptr().add(at), res);
            if at == n - 16 {
                break;
            }
            i += 16;
        }
    }
    n
}

/// Bit-exact 8-bit horizontal triangle filter on interior samples
/// `input[i0..i1]` into `out`, 16 input samples (32 output bytes) at a time;
/// returns the number of input samples handled.
pub(crate) fn upsample_h2_pairs(input: &[u8], i0: usize, i1: usize, out: &mut [u8]) -> usize {
    if i0 < 1 || i1 >= input.len() || i1 <= i0 {
        return 0;
    }
    let count = (i1 - i0).min(out.len() / 2);
    if count < 16 {
        return 0;
    }
    // SAFETY: for each pass `k <= count - 16`, `i0 + k - 1 >= 0`,
    // `i0 + k + 1 + 15 <= i0 + count <= i1 < input.len()`, and
    // `2 * k + 32 <= 2 * count <= out.len()`.
    unsafe {
        let mut done = 0;
        let ip = input.as_ptr().add(i0);
        let op = out.as_mut_ptr();
        loop {
            // The last pass overlaps the one before it rather than leave a tail.
            let k = done.min(count - 16);
            let prev = vld1q_u8(ip.add(k).sub(1));
            let cur = vld1q_u8(ip.add(k));
            let next = vld1q_u8(ip.add(k).add(1));
            let even = vrhaddq_u8(cur, vhaddq_u8(cur, prev));
            let odd = vrhaddq_u8(cur, vhaddq_u8(cur, next));
            vst2q_u8(op.add(2 * k), uint8x16x2_t(even, odd));
            if k == count - 16 {
                break;
            }
            done += 16;
        }
    }
    count
}

/// [`super::settle`], 16 coefficients at a time. Each one's rank among the
/// prior positions comes from byte lookups and a byte popcount, its
/// correction bit from the bits by that rank, and the raise of the 1 bits is
/// done across the 16-bit lanes. Always done, so always `true`.
pub(crate) fn settle(blk: &mut [i16; 64], c: &super::Corrections) -> bool {
    // Miri has no NEON table lookup, so under it the scalar loop does the work.
    if cfg!(miri) {
        return false;
    }
    let t = &super::RANK_TABLES;
    // SAFETY: register-only NEON arithmetic and lookups, the table loads read
    // 16 bytes of the 64-byte tables, and the block loads and stores read and
    // write 8 of its 64 coefficients.
    unsafe {
        let prior = vreinterpretq_u8_u64(vdupq_n_u64(c.prior));
        let before = vreinterpretq_u8_u64(vdupq_n_u64(c.before));
        let bits = vreinterpretq_u8_u64(vdupq_n_u64(c.bits));
        let bit_of = vcombine_u8(vcreate_u8(0x0102_0408_1020_4080), vdup_n_u8(0));
        let (low3, step) = (vdupq_n_u8(7), vdupq_n_s16(c.bit));
        for sixteenth in 0..c.sixteenths() {
            let at = 16 * sixteenth;
            let byte = vld1q_u8(t.byte.as_ptr().add(at));
            let k = vqtbl1q_u8(prior, byte);
            let rank = vaddq_u8(vcntq_u8(vandq_u8(k, vld1q_u8(t.below.as_ptr().add(at)))), vqtbl1q_u8(before, byte));
            let held = vqtbl1q_u8(bits, vshrq_n_u8::<3>(rank));
            let which = vqtbl1q_u8(bit_of, vandq_u8(rank, low3));
            let lift = vandq_u8(vtstq_u8(held, which), vtstq_u8(k, vld1q_u8(t.own.as_ptr().add(at))));
            let lift = vreinterpretq_s8_u8(lift);
            for (eighth, lanes) in [vmovl_s8(vget_low_s8(lift)), vmovl_high_s8(lift)].into_iter().enumerate() {
                let p = blk.as_mut_ptr().add(at + 8 * eighth);
                let v = vld1q_s16(p);
                // The step where the lane takes it and its bit is clear, then
                // negated for a negative coefficient.
                let up = vandq_s16(vbicq_s16(step, v), lanes);
                let away = vbslq_s16(vcltzq_s16(v), vnegq_s16(up), up);
                vst1q_s16(p, vaddq_s16(v, away));
            }
        }
    }
    true
}

