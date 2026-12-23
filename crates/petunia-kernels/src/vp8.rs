// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Lossy WebP (VP8) reconstruction kernels: the inverse transform of a 4x4
//! block added to its prediction, the loop filter across an edge, and the
//! conversion of the decoded planes to RGB.
//!
//! # Inverse transform
//!
//! The transform multiplies by `sqrt(2) cos(pi/8)` and `sqrt(2) sin(pi/8)`;
//! `scale(x, k)` takes `x` times `1 + k / 2^16` with the two constants below.
//! The arithmetic runs in 16-bit lanes that wrap. For the coefficients a valid stream holds this is exactly the
//! format's 32-bit transform; for a damaged one every path here still gives
//! the same pixels. The columns are transformed first, then the rows, with a
//! transpose between; the rounding is folded into the first coefficient, and
//! each sum is added to its pixel and clamped to a byte. SSE2 (always present
//! on x86_64) and NEON do a block in a few dozen instructions; elsewhere the
//! scalar form does it.
//!
//! # Colour
//!
//! [`yuv_to_rgb`] and [`yuv_to_rgba`] convert a row of luma and full-width
//! chroma to packed red, green and blue. The matrix is BT.601's for
//! studio-range luma; its weights are integers over 2^14, and each sample
//! times weight is cut to 8 fractional bits before the sums, which is the
//! rounding the output must match byte for byte. The vector forms keep those
//! products in 16-bit lanes, exactly: x86 multiplies the sample, moved up a
//! byte, and keeps the upper 16 bits; NEON splits each weight into its two
//! bytes.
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

/// Add the inverse transform of `coeffs` (raster order) to the 4x4 pixels at
/// `dst[at..]`, rows `stride` apart.
///
/// # Panics
///
/// When the block reaches past the end of `dst`.
pub fn idct_add(coeffs: &[i16; 16], dst: &mut [u8], at: usize, stride: usize) {
    // Checked, so no stride wraps the bound into range.
    let last = stride.checked_mul(3).and_then(|s| s.checked_add(at)).and_then(|s| s.checked_add(4));
    assert!(last.is_some_and(|last| last <= dst.len()), "block reaches past the output");
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    {
        // SAFETY: SSE2 is part of the x86_64 baseline, and the four rows of four
        // bytes lie inside `dst`, checked above.
        unsafe { idct_add_sse2(coeffs, dst.as_mut_ptr().add(at), stride) };
    }
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    {
        // SAFETY: NEON is part of the aarch64 baseline, and the four rows of
        // four bytes lie inside `dst`, checked above.
        unsafe { idct_add_neon(coeffs, dst.as_mut_ptr().add(at), stride) };
    }
    #[cfg(any(not(any(target_arch = "x86_64", target_arch = "aarch64")), petunia_force_scalar))]
    idct_add_scalar(coeffs, dst, at, stride);
}

/// The high half of a 16-bit product.
#[inline(always)]
fn mul_hi(x: i16, k: i16) -> i16 {
    ((i32::from(x) * i32::from(k)) >> 16) as i16
}

/// `x` times `1 + less_one / 2^16`.
#[inline(always)]
fn scale(x: i16, less_one: i16) -> i16 {
    x.wrapping_add(mul_hi(x, less_one))
}

/// One pass over four lanes: `x0..x3` are the inputs in order.
#[inline(always)]
fn pass(x0: [i16; 4], x1: [i16; 4], x2: [i16; 4], x3: [i16; 4]) -> [[i16; 4]; 4] {
    let mut out = [[0i16; 4]; 4];
    for i in 0..4 {
        let (sum, diff) = (x0[i].wrapping_add(x2[i]), x0[i].wrapping_sub(x2[i]));
        let near = scale(x1[i], SIN_LESS_ONE).wrapping_sub(scale(x3[i], COS_LESS_ONE));
        let far = scale(x1[i], COS_LESS_ONE).wrapping_add(scale(x3[i], SIN_LESS_ONE));
        out[0][i] = sum.wrapping_add(far);
        out[1][i] = diff.wrapping_add(near);
        out[2][i] = diff.wrapping_sub(near);
        out[3][i] = sum.wrapping_sub(far);
    }
    out
}

#[inline(always)]
fn transpose(m: [[i16; 4]; 4]) -> [[i16; 4]; 4] {
    let mut t = [[0i16; 4]; 4];
    for (r, row) in m.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            t[c][r] = v;
        }
    }
    t
}

/// The scalar form, also the reference the vector forms are checked against.
pub fn idct_add_scalar(coeffs: &[i16; 16], dst: &mut [u8], at: usize, stride: usize) {
    let row = |k: usize| [coeffs[4 * k], coeffs[4 * k + 1], coeffs[4 * k + 2], coeffs[4 * k + 3]];
    let mut first = row(0);
    first[0] = first[0].wrapping_add(ROUNDING);
    let [c0, c1, c2, c3] = transpose(pass(first, row(1), row(2), row(3)));
    let out = transpose(pass(c0, c1, c2, c3));
    for (r, o) in out.iter().enumerate() {
        let px = &mut dst[at + r * stride..at + r * stride + 4];
        for (p, &v) in px.iter_mut().zip(o) {
            *p = i16::from(*p).wrapping_add(v >> 3).clamp(0, 255) as u8;
        }
    }
}

/// # Safety
///
/// `dst` must be valid for four rows of four bytes, `stride` apart.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "sse2")]
unsafe fn idct_add_sse2(coeffs: &[i16; 16], dst: *mut u8, stride: usize) {
    use std::arch::x86_64::*;
    let (cos, sin) = (_mm_set1_epi16(COS_LESS_ONE), _mm_set1_epi16(SIN_LESS_ONE));
    let scale = |x: __m128i, less_one: __m128i| _mm_add_epi16(x, _mm_mulhi_epi16(x, less_one));
    // One pass on four lanes held in the low halves.
    let pass = |x0: __m128i, x1: __m128i, x2: __m128i, x3: __m128i| {
        let (sum, diff) = (_mm_add_epi16(x0, x2), _mm_sub_epi16(x0, x2));
        let near = _mm_sub_epi16(scale(x1, sin), scale(x3, cos));
        let far = _mm_add_epi16(scale(x1, cos), scale(x3, sin));
        [_mm_add_epi16(sum, far), _mm_add_epi16(diff, near), _mm_sub_epi16(diff, near), _mm_sub_epi16(sum, far)]
    };
    // Rows of a 4x4 block in the low halves become its columns.
    let transpose = |m: [__m128i; 4]| {
        let t01 = _mm_unpacklo_epi16(m[0], m[1]);
        let t23 = _mm_unpacklo_epi16(m[2], m[3]);
        let lo = _mm_unpacklo_epi32(t01, t23);
        let hi = _mm_unpackhi_epi32(t01, t23);
        [lo, _mm_srli_si128(lo, 8), hi, _mm_srli_si128(hi, 8)]
    };
    let p = coeffs.as_ptr();
    // SAFETY: each load reads four of the 16 coefficients.
    let rows = unsafe {
        [
            _mm_loadl_epi64(p.cast()),
            _mm_loadl_epi64(p.add(4).cast()),
            _mm_loadl_epi64(p.add(8).cast()),
            _mm_loadl_epi64(p.add(12).cast()),
        ]
    };
    let zero = _mm_setzero_si128();
    // The rounding goes into the first coefficient only.
    let first = _mm_add_epi16(rows[0], _mm_setr_epi16(ROUNDING, 0, 0, 0, 0, 0, 0, 0));
    let [c0, c1, c2, c3] = transpose(pass(first, rows[1], rows[2], rows[3]));
    let out = transpose(pass(c0, c1, c2, c3));
    for (r, &o) in out.iter().enumerate() {
        // SAFETY: row `r` of the block is four bytes inside the caller's buffer.
        unsafe {
            let at = dst.add(r * stride);
            let px = _mm_unpacklo_epi8(_mm_cvtsi32_si128(at.cast::<i32>().read_unaligned()), zero);
            let sum = _mm_packus_epi16(_mm_add_epi16(px, _mm_srai_epi16(o, 3)), zero);
            at.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(sum));
        }
    }
}

/// # Safety
///
/// `dst` must be valid for four rows of four bytes, `stride` apart.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
#[target_feature(enable = "neon")]
unsafe fn idct_add_neon(coeffs: &[i16; 16], dst: *mut u8, stride: usize) {
    use std::arch::aarch64::*;
    // `x` plus the high half of its 16-bit product with `less_one`.
    let scale = |x: int16x4_t, less_one: i16| vadd_s16(x, vshrn_n_s32::<16>(vmull_n_s16(x, less_one)));
    let pass = |x0: int16x4_t, x1: int16x4_t, x2: int16x4_t, x3: int16x4_t| {
        let (sum, diff) = (vadd_s16(x0, x2), vsub_s16(x0, x2));
        let near = vsub_s16(scale(x1, SIN_LESS_ONE), scale(x3, COS_LESS_ONE));
        let far = vadd_s16(scale(x1, COS_LESS_ONE), scale(x3, SIN_LESS_ONE));
        [vadd_s16(sum, far), vadd_s16(diff, near), vsub_s16(diff, near), vsub_s16(sum, far)]
    };
    let transpose = |m: [int16x4_t; 4]| {
        let t01 = vtrn_s16(m[0], m[1]);
        let t23 = vtrn_s16(m[2], m[3]);
        let lo = vtrn_s32(vreinterpret_s32_s16(t01.0), vreinterpret_s32_s16(t23.0));
        let hi = vtrn_s32(vreinterpret_s32_s16(t01.1), vreinterpret_s32_s16(t23.1));
        [
            vreinterpret_s16_s32(lo.0),
            vreinterpret_s16_s32(hi.0),
            vreinterpret_s16_s32(lo.1),
            vreinterpret_s16_s32(hi.1),
        ]
    };
    let p = coeffs.as_ptr();
    // SAFETY: each load reads four of the 16 coefficients.
    let rows = unsafe { [vld1_s16(p), vld1_s16(p.add(4)), vld1_s16(p.add(8)), vld1_s16(p.add(12))] };
    // The rounding goes into the first coefficient only.
    let first = vadd_s16(rows[0], vcreate_s16(ROUNDING as u64));
    let [c0, c1, c2, c3] = transpose(pass(first, rows[1], rows[2], rows[3]));
    let out = transpose(pass(c0, c1, c2, c3));
    for (r, &o) in out.iter().enumerate() {
        // SAFETY: row `r` of the block is four bytes inside the caller's buffer.
        unsafe {
            let at = dst.add(r * stride);
            let px = vreinterpret_u8_u32(vdup_n_u32(at.cast::<u32>().read_unaligned()));
            let wide = vreinterpretq_s16_u16(vmovl_u8(px));
            let sum = vqmovun_s16(vaddq_s16(wide, vcombine_s16(vshr_n_s16::<3>(o), vdup_n_s16(0))));
            at.cast::<u32>().write_unaligned(vget_lane_u32::<0>(vreinterpret_u32_u8(sum)));
        }
    }
}

/// Convert a row of luma `y` and full-width chroma `u`, `v` to packed red,
/// green, blue in `out`.
///
/// # Panics
///
/// When `u` or `v` is shorter than `y`, or `out` shorter than `3 * y.len()`.
pub fn yuv_to_rgb(y: &[u8], u: &[u8], v: &[u8], out: &mut [u8]) {
    convert::<3>(y, u, v, out, false);
}

/// As [`yuv_to_rgb`] into four-byte pixels: alpha is set to 255 when
/// `opaque`, and otherwise left as it is.
///
/// # Panics
///
/// When `u` or `v` is shorter than `y`, or `out` shorter than `4 * y.len()`.
pub fn yuv_to_rgba(y: &[u8], u: &[u8], v: &[u8], out: &mut [u8], opaque: bool) {
    convert::<4>(y, u, v, out, opaque);
}

fn convert<const N: usize>(y: &[u8], u: &[u8], v: &[u8], out: &mut [u8], opaque: bool) {
    let n = y.len();
    let (u, v, out) = (&u[..n], &v[..n], &mut out[..N * n]);
    let done = yuv_vector::<N>(y, u, v, out, opaque);
    yuv_scalar::<N>(&y[done..], &u[done..], &v[done..], &mut out[N * done..], opaque);
}

/// The scalar form, also the reference the vector forms are checked against.
pub fn yuv_to_rgb_scalar(y: &[u8], u: &[u8], v: &[u8], out: &mut [u8]) {
    yuv_scalar::<3>(y, u, v, out, false);
}

/// The scalar form of [`yuv_to_rgba`].
pub fn yuv_to_rgba_scalar(y: &[u8], u: &[u8], v: &[u8], out: &mut [u8], opaque: bool) {
    yuv_scalar::<4>(y, u, v, out, opaque);
}

fn yuv_scalar<const N: usize>(y: &[u8], u: &[u8], v: &[u8], out: &mut [u8], opaque: bool) {
    let m = |v: u8, c: i32| (i32::from(v) * c) >> 8;
    let c = |v: i32| (v >> 6).clamp(0, 255) as u8;
    for (((px, &y), &u), &v) in out.as_chunks_mut::<N>().0.iter_mut().zip(y).zip(u).zip(v) {
        let luma = m(y, 19077);
        px[0] = c(luma + m(v, 26149) - 14234);
        px[1] = c(luma - m(u, 6419) - m(v, 13320) + 8708);
        px[2] = c(luma + m(u, 33050) - 17685);
        if N == 4 && opaque {
            px[3] = 255;
        }
    }
}

/// Convert whole groups of 16 pixels; returns how many pixels were done.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
fn yuv_vector<const N: usize>(y: &[u8], u: &[u8], v: &[u8], out: &mut [u8], opaque: bool) -> usize {
    const BLOCK: usize = 64;
    let n = y.len() / 16 * 16;
    let [mut r, mut g, mut b, mut a] = [[0u8; BLOCK]; 4];
    if opaque {
        a = [255; BLOCK];
    }
    let mut at = 0;
    while at < n {
        let len = BLOCK.min(n - at);
        let (ys, us, vs) = (&y[at..at + len], &u[at..at + len], &v[at..at + len]);
        for k in (0..len).step_by(16) {
            let (yk, uk, vk) = (ys[k..k + 16].try_into().unwrap(), us[k..k + 16].try_into().unwrap(), vs[k..k + 16].try_into().unwrap());
            // SAFETY: SSE2 is part of the x86_64 baseline.
            let [rk, gk, bk] = unsafe { yuv16_sse2(yk, uk, vk) };
            r[k..k + 16].copy_from_slice(&rk);
            g[k..k + 16].copy_from_slice(&gk);
            b[k..k + 16].copy_from_slice(&bk);
        }
        let dst = &mut out[N * at..N * (at + len)];
        if N == 3 {
            crate::planar::interleave_u8_3(&r[..len], &g[..len], &b[..len], dst);
        } else {
            if !opaque {
                // Keep the alpha already there; the colour planes are
                // overwritten, so they serve as scratch.
                let mut scratch = [[0u8; BLOCK]; 3];
                let [s0, s1, s2] = &mut scratch;
                crate::planar::deinterleave_u8_4(dst, &mut s0[..len], &mut s1[..len], &mut s2[..len], &mut a[..len]);
            }
            crate::planar::interleave_u8_4(&r[..len], &g[..len], &b[..len], &a[..len], dst);
        }
        at += len;
    }
    n
}

/// Sixteen pixels' red, green and blue planes.
///
/// # Safety
///
/// The CPU must support SSE2.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "sse2")]
#[inline]
unsafe fn yuv16_sse2(y: &[u8; 16], u: &[u8; 16], v: &[u8; 16]) -> [[u8; 16]; 3] {
    use std::arch::x86_64::*;
    // SAFETY: each load reads one 16-byte array.
    let load = |a: &[u8; 16]| unsafe { _mm_loadu_si128(a.as_ptr().cast()) };
    let (y, u, v) = (load(y), load(u), load(v));
    let zero = _mm_setzero_si128();
    let k = |c: u16| _mm_set1_epi16(c as i16);
    // `x << 8` in 16-bit lanes, low and high halves.
    let half = |x: __m128i, high: bool| if high { _mm_unpackhi_epi8(zero, x) } else { _mm_unpacklo_epi8(zero, x) };
    let lanes = |high: bool| {
        let (y, u, v) = (half(y, high), half(u, high), half(v, high));
        let luma = _mm_mulhi_epu16(y, k(19077));
        let red = _mm_srai_epi16(_mm_sub_epi16(_mm_add_epi16(luma, _mm_mulhi_epu16(v, k(26149))), k(14234)), 6);
        let green = _mm_sub_epi16(_mm_sub_epi16(luma, _mm_mulhi_epu16(u, k(6419))), _mm_mulhi_epu16(v, k(13320)));
        let green = _mm_srai_epi16(_mm_add_epi16(green, k(8708)), 6);
        // Blue's sum would leave the signed range, so it takes 8192 more off,
        // 128 once shifted, and gets the 128 back after the shift.
        let blue = _mm_add_epi16(
            _mm_srai_epi16(_mm_sub_epi16(_mm_add_epi16(luma, _mm_mulhi_epu16(u, k(33050))), k(17685 + 8192)), 6),
            k(128),
        );
        [red, green, blue]
    };
    let (lo, hi) = (lanes(false), lanes(true));
    let mut out = [[0u8; 16]; 3];
    for (o, (l, h)) in out.iter_mut().zip(lo.into_iter().zip(hi)) {
        // SAFETY: each store writes one 16-byte array.
        unsafe { _mm_storeu_si128(o.as_mut_ptr().cast(), _mm_packus_epi16(l, h)) };
    }
    out
}

/// Convert whole groups of 16 pixels; returns how many pixels were done.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
fn yuv_vector<const N: usize>(y: &[u8], u: &[u8], v: &[u8], out: &mut [u8], opaque: bool) -> usize {
    let n = y.len() / 16 * 16;
    for at in (0..n).step_by(16) {
        let (yk, uk, vk) = (y[at..at + 16].try_into().unwrap(), u[at..at + 16].try_into().unwrap(), v[at..at + 16].try_into().unwrap());
        let px = &mut out[N * at..N * at + 16 * N];
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe { yuv16_neon::<N>(yk, uk, vk, px, opaque) };
    }
    n
}

/// Sixteen pixels into `px`, `16 * N` bytes.
///
/// # Safety
///
/// The CPU must support NEON, and `px` must hold `16 * N` bytes.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn yuv16_neon<const N: usize>(y: &[u8; 16], u: &[u8; 16], v: &[u8; 16], px: &mut [u8], opaque: bool) {
    use std::arch::aarch64::*;
    debug_assert_eq!(px.len(), 16 * N);
    // SAFETY: each load reads one 16-byte array.
    let (y, u, v) = unsafe { (vld1q_u8(y.as_ptr()), vld1q_u8(u.as_ptr()), vld1q_u8(v.as_ptr())) };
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
        unsafe { vst3q_u8(px.as_mut_ptr(), uint8x16x3_t(r, g, b)) };
    } else {
        // SAFETY: the load reads, and the store writes, the 64 bytes of `px`.
        let a = if opaque { vdupq_n_u8(255) } else { unsafe { vld4q_u8(px.as_ptr()).3 } };
        unsafe { vst4q_u8(px.as_mut_ptr(), uint8x16x4_t(r, g, b, a)) };
    }
}

/// No vector form: the scalar form does every pixel.
#[cfg(any(not(any(target_arch = "x86_64", target_arch = "aarch64")), petunia_force_scalar))]
fn yuv_vector<const N: usize>(_: &[u8], _: &[u8], _: &[u8], _: &mut [u8], _: bool) -> usize {
    0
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

    /// The format's transform in 32-bit arithmetic: one dimension at a
    /// time, columns then rows, rounded at the end.
    fn reference(coeffs: &[i16; 16], dst: &mut [u8; 64], at: usize) {
        // `x` times sqrt(2) cos(pi/8) and sqrt(2) sin(pi/8), as the format
        // rounds them.
        let by_cos = |x: i32| x + ((x * 20091) >> 16);
        let by_sin = |x: i32| (x * 35468) >> 16;
        let line = |[x0, x1, x2, x3]: [i32; 4]| {
            let (sum, diff) = (x0 + x2, x0 - x2);
            let (near, far) = (by_sin(x1) - by_cos(x3), by_cos(x1) + by_sin(x3));
            [sum + far, diff + near, diff - near, sum - far]
        };
        let input = |r: usize, c: usize| i32::from(coeffs[4 * r + c]);
        let columns: [[i32; 4]; 4] = std::array::from_fn(|c| line([input(0, c), input(1, c), input(2, c), input(3, c)]));
        for r in 0..4 {
            let row = line([columns[0][r], columns[1][r], columns[2][r], columns[3][r]]);
            for (c, v) in row.into_iter().enumerate() {
                let px = &mut dst[at + 16 * r + c];
                *px = (i32::from(*px) + ((v + 4) >> 3)).clamp(0, 255) as u8;
            }
        }
    }

    #[test]
    fn matches_the_32_bit_transform_on_valid_coefficients() {
        let mut next = rng(1);
        for _ in 0..if cfg!(miri) { 200 } else { 20_000 } {
            let coeffs: [i16; 16] = std::array::from_fn(|_| (next() % 4096) as i16 - 2048);
            let start: [u8; 64] = std::array::from_fn(|_| next() as u8);
            let (mut want, mut got) = (start, start);
            reference(&coeffs, &mut want, 5);
            idct_add(&coeffs, &mut got, 5, 16);
            assert_eq!(got, want, "{coeffs:?}");
        }
    }

    #[test]
    fn vector_and_scalar_forms_agree_on_any_coefficients() {
        let mut next = rng(2);
        for _ in 0..if cfg!(miri) { 200 } else { 50_000 } {
            let coeffs: [i16; 16] = std::array::from_fn(|_| next() as i16);
            let start: [u8; 64] = std::array::from_fn(|_| next() as u8);
            let (mut want, mut got) = (start, start);
            idct_add_scalar(&coeffs, &mut want, 7, 16);
            idct_add(&coeffs, &mut got, 7, 16);
            assert_eq!(got, want, "{coeffs:?}");
        }
    }
    #[test]
    fn colour_matches_the_reference_on_every_input() {
        // Every chroma pair for each luma value, in rows of odd length so the
        // scalar tail runs too.
        let lumas: Vec<u8> = if cfg!(miri) { vec![0, 77, 255] } else { (0..=255).collect() };
        let len = 65_536 + 7;
        let (mut u, mut v) = (vec![0u8; len], vec![0u8; len]);
        for i in 0..len {
            (u[i], v[i]) = ((i & 255) as u8, ((i >> 8) & 255) as u8);
        }
        let len = if cfg!(miri) { 300 } else { len };
        let (mut want, mut got) = (vec![0u8; 3 * len], vec![0u8; 3 * len]);
        for y in lumas {
            let ys = vec![y; len];
            yuv_to_rgb_scalar(&ys, &u[..len], &v[..len], &mut want);
            yuv_to_rgb(&ys, &u[..len], &v[..len], &mut got);
            assert_eq!(got, want, "luma {y}");
            let (mut want4, mut got4) = (vec![9u8; 4 * len], vec![9u8; 4 * len]);
            yuv_to_rgba_scalar(&ys, &u[..len], &v[..len], &mut want4, false);
            yuv_to_rgba(&ys, &u[..len], &v[..len], &mut got4, false);
            assert_eq!(got4, want4, "luma {y}, four bytes");
        }
    }

    #[test]
    fn colour_handles_every_short_length() {
        let mut next = rng(11);
        for n in 0..100 {
            let row = |next: &mut dyn FnMut() -> u64| (0..n).map(|_| next() as u8).collect::<Vec<u8>>();
            let (y, u, v) = (row(&mut next), row(&mut next), row(&mut next));
            let (mut want, mut got) = (vec![1u8; 3 * n + 5], vec![1u8; 3 * n + 5]);
            yuv_to_rgb_scalar(&y, &u, &v, &mut want);
            yuv_to_rgb(&y, &u, &v, &mut got);
            assert_eq!(got, want, "length {n}");
            for opaque in [false, true] {
                // Alpha starts as noise: kept unless opaque.
                let start: Vec<u8> = (0..4 * n + 5).map(|_| next() as u8).collect();
                let (mut want, mut got) = (start.clone(), start);
                yuv_to_rgba_scalar(&y, &u, &v, &mut want, opaque);
                yuv_to_rgba(&y, &u, &v, &mut got, opaque);
                assert_eq!(got, want, "length {n}, opaque {opaque}");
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
    #[should_panic(expected = "block reaches past the output")]
    fn a_stride_that_wraps_the_block_bound_is_refused() {
        // 3 * stride wraps to 2, so an unchecked bound would pass.
        idct_add(&[0; 16], &mut [0u8; 8], 0, usize::MAX / 3 + 1);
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
