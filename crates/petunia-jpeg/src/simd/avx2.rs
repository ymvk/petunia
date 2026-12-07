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

//! AVX2 kernels, each the bit-exact vector form of its scalar twin in
//! [`crate::idct`] or [`crate::color`].
//!
//! Each entry point checks for AVX2 at run time and, without it, declines
//! (`false` or no samples done) so the scalar twin does the work. The kernels
//! are safe functions compiled for AVX2; the `unsafe` blocks are the calls
//! into them, which need the check, and the loads and stores, whose bounds
//! each entry point asserts or computes first.

#![allow(unsafe_code)]

use std::arch::x86_64::*;

/// Whether the CPU has AVX2. The standard library caches the answer.
#[inline]
fn available() -> bool {
    std::is_x86_feature_detected!("avx2")
}

/// [`crate::idct::idct`], from coefficients in natural order to 8 rows of 8
/// samples, `stride` apart in `out`.
pub(crate) fn idct(c: &[i32; 64], out: &mut [u8], stride: usize) -> bool {
    if !available() {
        return false;
    }
    // SAFETY: AVX2 is present, checked above.
    let rows = unsafe { idct_rows(c) };
    for (r, row) in rows.as_chunks::<8>().0.iter().enumerate() {
        out[r * stride..r * stride + 8].copy_from_slice(row);
    }
    true
}

/// [`idct`] taking a cheaper pass where the bottom half of the block's rows
/// (coefficient rows 4 to 7) or the right half of its columns is zero, the
/// usual shape of a chroma block.
///
/// The result is [`idct`]'s exactly. Zero bottom rows make the column pass
/// [`pass4`]. Zero right columns give column passes of `(0 + 512) >> 10 = 0`
/// there, so the row pass sees zero inputs 4 to 7 and is [`pass4`] too.
pub(crate) fn idct_sparse(c: &[i32; 64], out: &mut [u8], stride: usize) -> bool {
    if !available() {
        return false;
    }
    // SAFETY: AVX2 is present, checked above.
    let rows = unsafe { idct_rows_sparse(c) };
    for (r, row) in rows.as_chunks::<8>().0.iter().enumerate() {
        out[r * stride..r * stride + 8].copy_from_slice(row);
    }
    true
}

#[target_feature(enable = "avx2")]
#[inline]
fn add(a: __m256i, b: __m256i) -> __m256i {
    _mm256_add_epi32(a, b)
}

#[target_feature(enable = "avx2")]
#[inline]
fn sub(a: __m256i, b: __m256i) -> __m256i {
    _mm256_sub_epi32(a, b)
}

#[target_feature(enable = "avx2")]
#[inline]
fn mul(a: __m256i, k: i32) -> __m256i {
    _mm256_mullo_epi32(a, _mm256_set1_epi32(k))
}

/// The 8-point pass of [`crate::idct::idct`] on eight lanes at once, before
/// the final shift.
#[target_feature(enable = "avx2")]
#[inline]
fn pass(x: [__m256i; 8], bias: i32) -> [__m256i; 8] {
    let p1 = mul(add(x[2], x[6]), 2217);
    let t2 = add(p1, mul(x[6], -7567));
    let t3 = add(p1, mul(x[2], 3135));
    let t0 = _mm256_slli_epi32::<12>(add(x[0], x[4]));
    let t1 = _mm256_slli_epi32::<12>(sub(x[0], x[4]));
    let b = _mm256_set1_epi32(bias);
    let x0 = add(add(t0, t3), b);
    let x3 = add(sub(t0, t3), b);
    let x1 = add(add(t1, t2), b);
    let x2 = add(sub(t1, t2), b);
    let (o0, o1, o2, o3) = (x[7], x[5], x[3], x[1]);
    let q3 = add(o0, o2);
    let q4 = add(o1, o3);
    let q1 = add(o0, o3);
    let q2 = add(o1, o2);
    let q5 = mul(add(q3, q4), 4816);
    let q1 = add(q5, mul(q1, -3685));
    let q2 = add(q5, mul(q2, -10497));
    let q3 = mul(q3, -8034);
    let q4 = mul(q4, -1597);
    let o3 = add(mul(o3, 6149), add(q1, q4));
    let o2 = add(mul(o2, 12586), add(q2, q3));
    let o1 = add(mul(o1, 8410), add(q2, q4));
    let o0 = add(mul(o0, 1223), add(q1, q3));
    [add(x0, o3), add(x1, o2), add(x2, o1), add(x3, o0), sub(x3, o0), sub(x2, o1), sub(x1, o2), sub(x0, o3)]
}

/// [`pass`] with inputs 4 to 7 zero. It gives the same values, as the terms it
/// leaves out are additions of zero and products of it.
#[target_feature(enable = "avx2")]
#[inline]
fn pass4(x: [__m256i; 4], bias: i32) -> [__m256i; 8] {
    let p1 = mul(x[2], 2217);
    let t3 = add(p1, mul(x[2], 3135));
    let t0 = _mm256_slli_epi32::<12>(x[0]);
    let b = _mm256_set1_epi32(bias);
    let x0 = add(add(t0, t3), b);
    let x3 = add(sub(t0, t3), b);
    let x1 = add(add(t0, p1), b);
    let x2 = add(sub(t0, p1), b);
    let (o2, o3) = (x[3], x[1]);
    let q5 = mul(add(o2, o3), 4816);
    let q1 = add(q5, mul(o3, -3685));
    let q2 = add(q5, mul(o2, -10497));
    let q3 = mul(o2, -8034);
    let q4 = mul(o3, -1597);
    let o3 = add(mul(o3, 6149), add(q1, q4));
    let o2 = add(mul(o2, 12586), add(q2, q3));
    let o1 = add(q2, q4);
    let o0 = add(q1, q3);
    [add(x0, o3), add(x1, o2), add(x2, o1), add(x3, o0), sub(x3, o0), sub(x2, o1), sub(x1, o2), sub(x0, o3)]
}

/// Transpose an 8x8 matrix of rows.
#[target_feature(enable = "avx2")]
#[inline]
fn transpose(r: [__m256i; 8]) -> [__m256i; 8] {
    let t0 = _mm256_unpacklo_epi32(r[0], r[1]);
    let t1 = _mm256_unpackhi_epi32(r[0], r[1]);
    let t2 = _mm256_unpacklo_epi32(r[2], r[3]);
    let t3 = _mm256_unpackhi_epi32(r[2], r[3]);
    let t4 = _mm256_unpacklo_epi32(r[4], r[5]);
    let t5 = _mm256_unpackhi_epi32(r[4], r[5]);
    let t6 = _mm256_unpacklo_epi32(r[6], r[7]);
    let t7 = _mm256_unpackhi_epi32(r[6], r[7]);
    let u0 = _mm256_unpacklo_epi64(t0, t2);
    let u1 = _mm256_unpackhi_epi64(t0, t2);
    let u2 = _mm256_unpacklo_epi64(t1, t3);
    let u3 = _mm256_unpackhi_epi64(t1, t3);
    let u4 = _mm256_unpacklo_epi64(t4, t6);
    let u5 = _mm256_unpackhi_epi64(t4, t6);
    let u6 = _mm256_unpacklo_epi64(t5, t7);
    let u7 = _mm256_unpackhi_epi64(t5, t7);
    [
        _mm256_permute2x128_si256::<0x20>(u0, u4),
        _mm256_permute2x128_si256::<0x20>(u1, u5),
        _mm256_permute2x128_si256::<0x20>(u2, u6),
        _mm256_permute2x128_si256::<0x20>(u3, u7),
        _mm256_permute2x128_si256::<0x31>(u0, u4),
        _mm256_permute2x128_si256::<0x31>(u1, u5),
        _mm256_permute2x128_si256::<0x31>(u2, u6),
        _mm256_permute2x128_si256::<0x31>(u3, u7),
    ]
}

/// Four rows of eight 32-bit samples, clamped to bytes, as 32 bytes in order.
#[target_feature(enable = "avx2")]
#[inline]
fn pack_rows(w: &[__m256i]) -> __m256i {
    // Each 128-bit half holds the first (then last) four samples of each row.
    let b = _mm256_packus_epi16(_mm256_packs_epi32(w[0], w[1]), _mm256_packs_epi32(w[2], w[3]));
    _mm256_permutevar8x32_epi32(b, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7))
}

/// The 64 output samples of a block, row by row.
#[target_feature(enable = "avx2")]
fn idct_rows(c: &[i32; 64]) -> [u8; 64] {
    let mut x = [_mm256_setzero_si256(); 8];
    for (v, row) in x.iter_mut().zip(c.as_chunks::<8>().0) {
        // SAFETY: reads the eight `i32` of `row`.
        *v = unsafe { _mm256_loadu_si256(row.as_ptr().cast()) };
    }
    // Columns: each lane is a column, each register a row.
    let mut y = pass(x, 512);
    for v in &mut y {
        *v = _mm256_srai_epi32::<10>(*v);
    }
    // Rows: transpose so each lane is a row, then back for the stores.
    let mut z = pass(transpose(y), 512 + 65536 + (128 << 17));
    for v in &mut z {
        *v = _mm256_srai_epi32::<17>(*v);
    }
    let w = transpose(z);
    let mut out = [0u8; 64];
    // SAFETY: two 32-byte stores into the 64-byte array.
    unsafe {
        _mm256_storeu_si256(out.as_mut_ptr().cast(), pack_rows(&w[..4]));
        _mm256_storeu_si256(out.as_mut_ptr().add(32).cast(), pack_rows(&w[4..]));
    }
    out
}

/// [`idct`] with caller-supplied non-zero coefficient mask `used`.
pub(crate) fn idct_masked(c: &[i32; 64], used: usize, out: &mut [u8], stride: usize) -> bool {
    if !available() {
        return false;
    }
    // SAFETY: AVX2 is present, checked above.
    let block = if (used & 36) == 36 {
        unsafe { idct_rows(c) }
    } else {
        unsafe { idct_rows_masked(c, (used & 32) != 0, (used & 4) != 0) }
    };
    for (r, row) in block.as_chunks::<8>().0.iter().enumerate() {
        out[r * stride..r * stride + 8].copy_from_slice(row);
    }
    true
}

/// [`idct_rows`] through [`pass4`] using caller-supplied `bottom` and `right` flags.
#[target_feature(enable = "avx2")]
fn idct_rows_masked(c: &[i32; 64], bottom: bool, right: bool) -> [u8; 64] {
    let rows = c.as_chunks::<8>().0;
    let mut y = if !bottom {
        // SAFETY: reads rows 0..4 (8 i32 each) from `c`.
        let top = unsafe {
            [
                _mm256_loadu_si256(rows[0].as_ptr().cast()),
                _mm256_loadu_si256(rows[1].as_ptr().cast()),
                _mm256_loadu_si256(rows[2].as_ptr().cast()),
                _mm256_loadu_si256(rows[3].as_ptr().cast()),
            ]
        };
        pass4(top, 512)
    } else {
        // SAFETY: reads rows 0..8 (8 i32 each) from `c`.
        let all = unsafe {
            [
                _mm256_loadu_si256(rows[0].as_ptr().cast()),
                _mm256_loadu_si256(rows[1].as_ptr().cast()),
                _mm256_loadu_si256(rows[2].as_ptr().cast()),
                _mm256_loadu_si256(rows[3].as_ptr().cast()),
                _mm256_loadu_si256(rows[4].as_ptr().cast()),
                _mm256_loadu_si256(rows[5].as_ptr().cast()),
                _mm256_loadu_si256(rows[6].as_ptr().cast()),
                _mm256_loadu_si256(rows[7].as_ptr().cast()),
            ]
        };
        pass(all, 512)
    };
    for v in &mut y {
        *v = _mm256_srai_epi32::<10>(*v);
    }
    let t = transpose(y);
    let bias = 512 + 65536 + (128 << 17);
    let mut z = if !right { pass4([t[0], t[1], t[2], t[3]], bias) } else { pass(t, bias) };
    for v in &mut z {
        *v = _mm256_srai_epi32::<17>(*v);
    }
    let w = transpose(z);
    let mut out = [0u8; 64];
    // SAFETY: two 32-byte stores into the 64-byte array.
    unsafe {
        _mm256_storeu_si256(out.as_mut_ptr().cast(), pack_rows(&w[..4]));
        _mm256_storeu_si256(out.as_mut_ptr().add(32).cast(), pack_rows(&w[4..]));
    }
    out
}

/// [`idct_rows`] through [`pass4`] where the block's bottom rows or right
/// columns are zero; see [`idct_sparse`].
#[target_feature(enable = "avx2")]
fn idct_rows_sparse(c: &[i32; 64]) -> [u8; 64] {
    let mut x = [_mm256_setzero_si256(); 8];
    for (v, row) in x.iter_mut().zip(c.as_chunks::<8>().0) {
        // SAFETY: reads the eight `i32` of `row`.
        *v = unsafe { _mm256_loadu_si256(row.as_ptr().cast()) };
    }
    let bottom = _mm256_or_si256(_mm256_or_si256(x[4], x[5]), _mm256_or_si256(x[6], x[7]));
    let all = _mm256_or_si256(bottom, _mm256_or_si256(_mm256_or_si256(x[0], x[1]), _mm256_or_si256(x[2], x[3])));
    let bottom_zero = _mm256_testz_si256(bottom, bottom) != 0;
    // Lanes 4 to 7 of every row are the right half of the block's columns.
    let right = _mm256_extracti128_si256::<1>(all);
    let right_zero = _mm_testz_si128(right, right) != 0;
    // Columns: each lane is a column, each register a row.
    let mut y = if bottom_zero { pass4([x[0], x[1], x[2], x[3]], 512) } else { pass(x, 512) };
    for v in &mut y {
        *v = _mm256_srai_epi32::<10>(*v);
    }
    // Rows: transpose so each lane is a row, then back for the stores.
    let t = transpose(y);
    let bias = 512 + 65536 + (128 << 17);
    let mut z = if right_zero { pass4([t[0], t[1], t[2], t[3]], bias) } else { pass(t, bias) };
    for v in &mut z {
        *v = _mm256_srai_epi32::<17>(*v);
    }
    let w = transpose(z);
    let mut out = [0u8; 64];
    // SAFETY: two 32-byte stores into the 64-byte array.
    unsafe {
        _mm256_storeu_si256(out.as_mut_ptr().cast(), pack_rows(&w[..4]));
        _mm256_storeu_si256(out.as_mut_ptr().add(32).cast(), pack_rows(&w[4..]));
    }
    out
}

/// Shuffle masks interleaving three 16-byte planes into 48 bytes. Output
/// chunk `k` takes from plane `p` through `MASKS[k][p]`.
const MASKS: [[[i8; 16]; 3]; 3] = {
    let mut m = [[[-128i8; 16]; 3]; 3];
    let mut j = 0;
    while j < 48 {
        m[j / 16][j % 3][j % 16] = (j / 3) as i8;
        j += 1;
    }
    m
};

/// Sixteen pixels of three planes, interleaved and stored at `out`.
///
/// # Safety
///
/// `out` must be valid for 48 bytes of writes.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store3(a: __m128i, b: __m128i, c: __m128i, out: *mut u8) {
    for (k, m) in MASKS.iter().enumerate() {
        // SAFETY: the masks are 16-byte constants.
        let (ma, mb, mc) = unsafe {
            (
                _mm_loadu_si128(m[0].as_ptr().cast()),
                _mm_loadu_si128(m[1].as_ptr().cast()),
                _mm_loadu_si128(m[2].as_ptr().cast()),
            )
        };
        let v = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(a, ma), _mm_shuffle_epi8(b, mb)), _mm_shuffle_epi8(c, mc));
        // SAFETY: bytes `16k..16k + 16` of the 48 the caller vouches for.
        unsafe { _mm_storeu_si128(out.add(16 * k).cast(), v) };
    }
}

/// A pair of `i16` multipliers for `_mm256_madd_epi16` over (Cb, Cr) pairs.
#[target_feature(enable = "avx2")]
#[inline]
fn pair(cb: i16, cr: i16) -> __m256i {
    _mm256_set1_epi32((u32::from(cr as u16) << 16 | u32::from(cb as u16)) as i32)
}

/// [`crate::color::ycc_to_rgb`], 16 pixels at a time; returns the pixels done,
/// leaving the rest to the scalar twin.
pub(crate) fn ycc_to_rgb(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8]) -> usize {
    if !available() {
        return 0;
    }
    let n = y.len().min(cb.len()).min(cr.len()).min(out.len() / 3) / 16 * 16;
    // SAFETY: AVX2 is present, and the inputs hold `n` pixels and `out` holds
    // `3 * n` bytes.
    unsafe { ycc_avx2(y, cb, cr, out, n) };
    n
}

/// Red and blue are `Y + c + mulhrs(c, 2k)` in 16-bit lanes, which rounds as
/// the NEON form's `vqrdmulh` does; the NEON `ycc_to_rgb` says why that is
/// the scalar value on every input. Green keeps the 32-bit sum.
///
/// # Safety
///
/// The three inputs must hold `n` bytes, `out` `3 * n`; `n` is a multiple of 16.
#[target_feature(enable = "avx2")]
unsafe fn ycc_avx2(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8], n: usize) {
    let bias = _mm256_set1_epi16(128);
    let round = _mm256_set1_epi32((1 << 13) - 1);
    let kg = pair(-5638, -11700);
    let (kr, kb) = (_mm256_set1_epi16(13172), _mm256_set1_epi16(25296));
    let mut i = 0;
    while i < n {
        // SAFETY: 16 bytes at `i < n` of inputs `n` long.
        let (yv, cbv, crv) = unsafe {
            (
                _mm256_cvtepu8_epi16(_mm_loadu_si128(y.as_ptr().add(i).cast())),
                _mm256_cvtepu8_epi16(_mm_loadu_si128(cb.as_ptr().add(i).cast())),
                _mm256_cvtepu8_epi16(_mm_loadu_si128(cr.as_ptr().add(i).cast())),
            )
        };
        let cbv = _mm256_sub_epi16(cbv, bias);
        let crv = _mm256_sub_epi16(crv, bias);
        let r = _mm256_add_epi16(_mm256_add_epi16(yv, crv), _mm256_mulhrs_epi16(crv, kr));
        let b = _mm256_add_epi16(_mm256_add_epi16(yv, cbv), _mm256_mulhrs_epi16(cbv, kb));
        // The unpacks take pixels 0-3 and 8-11 (lo), 4-7 and 12-15 (hi); the
        // signed pack puts them back in order.
        let glo = _mm256_srai_epi32::<14>(_mm256_add_epi32(round, _mm256_madd_epi16(_mm256_unpacklo_epi16(cbv, crv), kg)));
        let ghi = _mm256_srai_epi32::<14>(_mm256_add_epi32(round, _mm256_madd_epi16(_mm256_unpackhi_epi16(cbv, crv), kg)));
        let g = _mm256_add_epi16(yv, _mm256_packs_epi32(glo, ghi));
        let bytes = |v: __m256i| _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let (r, g, b) = (bytes(r), bytes(g), bytes(b));
        // SAFETY: 48 bytes at `3 * i`, inside `out`'s `3 * n`.
        unsafe { store3(r, g, b, out.as_mut_ptr().add(3 * i)) };
        i += 16;
    }
}

/// [`crate::color::interleave3`], 16 pixels at a time; returns the pixels done.
pub(crate) fn interleave3(a: &[u8], b: &[u8], c: &[u8], out: &mut [u8]) -> usize {
    if !available() {
        return 0;
    }
    let n = a.len().min(b.len()).min(c.len()).min(out.len() / 3) / 16 * 16;
    // SAFETY: AVX2 is present, checked above.
    unsafe { interleave3_avx2(a, b, c, out, n) };
    n
}

#[target_feature(enable = "avx2")]
fn interleave3_avx2(a: &[u8], b: &[u8], c: &[u8], out: &mut [u8], n: usize) {
    let mut i = 0;
    while i < n {
        // SAFETY: reads 16 bytes at `i < n` and writes 48 at `3 * i`.
        unsafe {
            let (va, vb, vc) = (
                _mm_loadu_si128(a.as_ptr().add(i).cast()),
                _mm_loadu_si128(b.as_ptr().add(i).cast()),
                _mm_loadu_si128(c.as_ptr().add(i).cast()),
            );
            store3(va, vb, vc, out.as_mut_ptr().add(3 * i));
        }
        i += 16;
    }
}

/// [`crate::color::gray_to_rgb`], 16 pixels at a time; returns the pixels done.
pub(crate) fn gray_to_rgb(y: &[u8], out: &mut [u8]) -> usize {
    if !available() {
        return 0;
    }
    let n = y.len().min(out.len() / 3) / 16 * 16;
    // SAFETY: AVX2 is present, checked above.
    unsafe { gray_to_rgb_avx2(y, out, n) };
    n
}

#[target_feature(enable = "avx2")]
fn gray_to_rgb_avx2(y: &[u8], out: &mut [u8], n: usize) {
    const M0: [i8; 16] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5];
    const M1: [i8; 16] = [5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10];
    const M2: [i8; 16] = [10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15];
    // SAFETY: loads constant 16-byte masks.
    let (m0, m1, m2) = unsafe {
        (
            _mm_loadu_si128(M0.as_ptr().cast()),
            _mm_loadu_si128(M1.as_ptr().cast()),
            _mm_loadu_si128(M2.as_ptr().cast()),
        )
    };
    let mut i = 0;
    while i < n {
        // SAFETY: reads 16 bytes at `i < n` and writes 48 at `3 * i`.
        unsafe {
            let v = _mm_loadu_si128(y.as_ptr().add(i).cast());
            let o = out.as_mut_ptr().add(3 * i);
            _mm_storeu_si128(o.cast(), _mm_shuffle_epi8(v, m0));
            _mm_storeu_si128(o.add(16).cast(), _mm_shuffle_epi8(v, m1));
            _mm_storeu_si128(o.add(32).cast(), _mm_shuffle_epi8(v, m2));
        }
        i += 16;
    }
}

/// Bit-exact `(3 * near + far + 2) >> 2` on 32 unsigned bytes via AVX2.
///
/// Since `avg_epu8(a, b) = (a + b + 1) >> 1`, subtracting `(a ^ b) & 1` gives
/// exact `floor((a + b) / 2)`, and a second `avg_epu8(near, floor)` gives
/// `(2 * near + 2 * floor((near + far) / 2) + 2) >> 2 == (3 * near + far + 2) >> 2`.
#[target_feature(enable = "avx2")]
#[inline]
fn tri_avx2(near: __m256i, far: __m256i, ones: __m256i) -> __m256i {
    let avg_nf = _mm256_avg_epu8(near, far);
    let odd = _mm256_and_si256(_mm256_xor_si256(near, far), ones);
    let hadd_nf = _mm256_sub_epi8(avg_nf, odd);
    _mm256_avg_epu8(near, hadd_nf)
}

pub(crate) fn upsample_v2(cur: &[u8], near: &[u8], out: &mut [u8]) -> usize {
    if !available() {
        return 0;
    }
    let n = cur.len().min(near.len()).min(out.len()) & !31;
    if n == 0 {
        return 0;
    }
    // SAFETY: AVX2 is present, checked above; `n` is a multiple of 32 and within all slices.
    unsafe { upsample_v2_avx2(cur, near, out, n) };
    n
}

#[target_feature(enable = "avx2")]
fn upsample_v2_avx2(cur: &[u8], near: &[u8], out: &mut [u8], n: usize) {
    let ones = _mm256_set1_epi8(1);
    let mut i = 0;
    while i < n {
        // SAFETY: `i + 32 <= n <= cur.len(), near.len(), out.len()`.
        unsafe {
            let c = _mm256_loadu_si256(cur.as_ptr().add(i).cast());
            let r = _mm256_loadu_si256(near.as_ptr().add(i).cast());
            _mm256_storeu_si256(out.as_mut_ptr().add(i).cast(), tri_avx2(c, r, ones));
        }
        i += 32;
    }
}

pub(crate) fn upsample_h2_pairs(input: &[u8], i0: usize, i1: usize, out: &mut [u8]) -> usize {
    if !available() || i0 == 0 || i1 <= i0 || i1 >= input.len() {
        return 0;
    }
    let n = (i1 - i0).min(out.len() / 2) & !31;
    if n == 0 {
        return 0;
    }
    // SAFETY: AVX2 is present; `i0 >= 1` and `i0 + n + 1 <= i1 + 1 <= input.len()`,
    // and `2 * n <= out.len()`.
    unsafe { upsample_h2_pairs_avx2(input, i0, out, n) };
    n
}

#[target_feature(enable = "avx2")]
fn upsample_h2_pairs_avx2(input: &[u8], i0: usize, out: &mut [u8], n: usize) {
    let ones = _mm256_set1_epi8(1);
    let mut k = 0;
    while k < n {
        let idx = i0 + k;
        // SAFETY: `idx >= 1`, `idx + 33 <= input.len()`, `2 * k + 64 <= out.len()`.
        unsafe {
            let left = _mm256_loadu_si256(input.as_ptr().add(idx - 1).cast());
            let cur = _mm256_loadu_si256(input.as_ptr().add(idx).cast());
            let right = _mm256_loadu_si256(input.as_ptr().add(idx + 1).cast());
            let ev = tri_avx2(cur, left, ones);
            let od = tri_avx2(cur, right, ones);
            let u0 = _mm256_unpacklo_epi8(ev, od);
            let u1 = _mm256_unpackhi_epi8(ev, od);
            let o0 = _mm256_permute2x128_si256::<0x20>(u0, u1);
            let o1 = _mm256_permute2x128_si256::<0x31>(u0, u1);
            let op = out.as_mut_ptr().add(2 * k);
            _mm256_storeu_si256(op.cast(), o0);
            _mm256_storeu_si256(op.add(32).cast(), o1);
        }
        k += 32;
    }
}
