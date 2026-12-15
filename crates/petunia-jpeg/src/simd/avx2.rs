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
use std::mem::MaybeUninit;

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
    assert!(out.len() >= 7 * stride + 8, "a block past its plane");
    // SAFETY: AVX2 is present, checked above, and `out` holds the eight rows.
    unsafe { idct_into(c, out, stride) };
    true
}

/// [`idct_rows`] and [`store_block`] in one body compiled for AVX2, so the
/// block stays in registers between them.
///
/// # Safety
///
/// `out` must be valid for writes of `7 * stride + 8` bytes.
#[target_feature(enable = "avx2")]
unsafe fn idct_into(c: &[i32; 64], out: &mut [u8], stride: usize) {
    let z = idct_rows_narrow(c).unwrap_or_else(|| idct_rows(c));
    // SAFETY: as the caller vouches.
    unsafe { store_block(&z, out, stride) }
}

/// [`super::idct_row_coded`], each block as [`idct_coded_into`] does it or a
/// flat fill, in one body.
pub(crate) fn idct_row_coded(blocks: &[[i16; 64]], fills: &[u64], q: &super::Quantiser, sparse: bool, out: &mut [u8], stride: usize) -> bool {
    if !available() {
        return false;
    }
    assert!(fills.len() == blocks.len(), "a fill per block");
    assert!(blocks.is_empty() || out.len() >= 7 * stride + 8 * blocks.len(), "a block past its plane");
    // SAFETY: AVX2 is present, checked above, and `out` holds the row's
    // blocks.
    unsafe { idct_row_coded_into(blocks, fills, q, sparse, out, stride) };
    true
}

/// Each block from its 16-bit store through [`idct_rows_corner_coded`] or
/// [`idct_rows_quant_coded`], the shape its fill gives, or [`idct_coded_into`]
/// where a product could pass [`crate::idct::NARROW`].
///
/// # Safety
///
/// `out` must be valid for writes of `7 * stride + 8 * blocks.len()` bytes.
#[target_feature(enable = "avx2")]
unsafe fn idct_row_coded_into(blocks: &[[i16; 64]], fills: &[u64], q: &super::Quantiser, sparse: bool, out: &mut [u8], stride: usize) {
    for (k, (c, &fill)) in blocks.iter().zip(fills).enumerate() {
        let at = &mut out[8 * k..];
        if fill == 0 {
            crate::idct::dc_only(i32::from(c[0]).wrapping_mul(q.ac[0]), at, stride);
            continue;
        }
        // The shape from the fill rather than from the coefficients: a coded
        // zero stays zero once dequantised, so it covers them.
        let (bottom, right) = (fill & super::LOWER_ROWS != 0, fill & super::RIGHT_COLUMNS != 0);
        // SAFETY: `at` holds this block's eight rows, as the caller vouches.
        unsafe {
            if !bottom && !right {
                match idct_rows_corner_coded(c, q) {
                    Some(z) => store_rows(&z, &CORNER_ROWS_BY_LANE, at, stride),
                    None => idct_coded_into(c, &q.ac, sparse, at, stride),
                }
            } else {
                match idct_rows_quant_coded(c, q, bottom, right) {
                    Some(z) => store_block(&z, at, stride),
                    None => idct_coded_into(c, &q.ac, sparse, at, stride),
                }
            }
        }
    }
}

/// A block of coded coefficients `c` dequantised by `q` with a wrapping 32-bit
/// multiply, then [`idct_into`]'s passes, or [`idct_sparse_into`]'s when
/// `sparse`, and the store, in one body, so the dequantised block never goes
/// through memory.
///
/// # Safety
///
/// `out` must be valid for writes of `7 * stride + 8` bytes.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn idct_coded_into(c: &[i16; 64], q: &[i32; 64], sparse: bool, out: &mut [u8], stride: usize) {
    let mut d = [0i32; 64];
    for ((to, from), m) in d.as_chunks_mut::<8>().0.iter_mut().zip(c.as_chunks::<8>().0).zip(q.as_chunks::<8>().0) {
        // SAFETY: reads the eight `i16` of `from` and `i32` of `m`, and writes
        // the eight `i32` of `to`.
        unsafe {
            let v = _mm256_cvtepi16_epi32(_mm_loadu_si128(from.as_ptr().cast()));
            _mm256_storeu_si256(to.as_mut_ptr().cast(), _mm256_mullo_epi32(v, _mm256_loadu_si256(m.as_ptr().cast())));
        }
    }
    let z = idct_rows_narrow(&d).unwrap_or_else(|| if sparse { idct_rows_sparse(&d) } else { idct_rows(&d) });
    // SAFETY: as the caller vouches.
    unsafe { store_block(&z, out, stride) }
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
    assert!(out.len() >= 7 * stride + 8, "a block past its plane");
    // SAFETY: AVX2 is present, checked above, and `out` holds the eight rows.
    unsafe { idct_sparse_into(c, out, stride) };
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

/// [`idct_rows_sparse`] and [`store_block`] in one body compiled for AVX2.
///
/// # Safety
///
/// `out` must be valid for writes of `7 * stride + 8` bytes.
#[target_feature(enable = "avx2")]
unsafe fn idct_sparse_into(c: &[i32; 64], out: &mut [u8], stride: usize) {
    let z = idct_rows_narrow(c).unwrap_or_else(|| idct_rows_sparse(c));
    // SAFETY: as the caller vouches.
    unsafe { store_block(&z, out, stride) }
}

/// The row pass's output of a block, before the clamp to bytes. Register `k`
/// holds output column `k`, its lanes the rows.
#[target_feature(enable = "avx2")]
#[inline]
fn idct_rows(c: &[i32; 64]) -> [__m256i; 8] {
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
    // Rows: transpose so each lane is a row.
    let mut z = pass(transpose(y), 512 + 65536 + (128 << 17));
    for v in &mut z {
        *v = _mm256_srai_epi32::<17>(*v);
    }
    z
}

/// The 8-point pass on 16-bit inputs in eight lanes at once, through
/// `_mm256_madd_epi16`. In each lane, `in04` holds inputs 0 and 4 as a word
/// pair, `in26` inputs 2 and 6, `in17` 1 and 7, and `in35` 3 and 5. Returns the
/// eight outputs with `bias` added, before their shift, the values [`pass`]
/// gives for the same inputs (see [`crate::idct::SHARED_FACTORS`]).
#[target_feature(enable = "avx2")]
#[inline]
fn pass_narrow(in04: __m256i, in26: __m256i, in17: __m256i, in35: __m256i, bias: i32) -> [__m256i; 8] {
    use crate::idct::{FLIPPED_FACTORS, SHARED_FACTORS};
    let b = _mm256_set1_epi32(bias);
    let mut out = [_mm256_setzero_si256(); 8];
    for i in 0..4 {
        let [s04, s26] = SHARED_FACTORS[i];
        let [f17, f35] = FLIPPED_FACTORS[i];
        let s = add(add(_mm256_madd_epi16(in04, pair(s04.0, s04.1)), _mm256_madd_epi16(in26, pair(s26.0, s26.1))), b);
        let f = add(_mm256_madd_epi16(in17, pair(f17.0, f17.1)), _mm256_madd_epi16(in35, pair(f35.0, f35.1)));
        out[i] = add(s, f);
        out[7 - i] = sub(s, f);
    }
    out
}

/// [`pass_narrow`] with inputs 4 to 7 zero. In each lane `in02` holds inputs 0
/// and 2 as a word pair, and `in13` inputs 1 and 3. The terms it leaves out are
/// products of zero, so the sums are [`pass_narrow`]'s.
#[target_feature(enable = "avx2")]
#[inline]
fn pass_narrow4(in02: __m256i, in13: __m256i, bias: i32) -> [__m256i; 8] {
    use crate::idct::{FLIPPED_FACTORS, SHARED_FACTORS};
    let b = _mm256_set1_epi32(bias);
    let mut out = [_mm256_setzero_si256(); 8];
    for i in 0..4 {
        let [(s0, _), (s2, _)] = SHARED_FACTORS[i];
        let [(f1, _), (f3, _)] = FLIPPED_FACTORS[i];
        let s = add(_mm256_madd_epi16(in02, pair(s0, s2)), b);
        let f = _mm256_madd_epi16(in13, pair(f1, f3));
        out[i] = add(s, f);
        out[7 - i] = sub(s, f);
    }
    out
}

/// Rows `a` and `b` of eight 32-bit values as eight word pairs, one per
/// column. Lane `k` holds `a[k]` then `b[k]`, each saturated to 16 bits.
#[target_feature(enable = "avx2")]
#[inline]
fn interleave_rows(a: __m256i, b: __m256i) -> __m256i {
    // The pack gives a's columns 0 to 3 then b's in the low half, 4 to 7 in
    // the high one.
    let m = _mm256_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15, 0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15);
    _mm256_shuffle_epi8(_mm256_packs_epi32(a, b), m)
}

/// [`interleave_rows`] with the columns across the lanes in
/// [`super::COLUMN_ORDER`]. Each 128-bit lane holds the word pairs of its even
/// columns, then those of its odd ones.
#[target_feature(enable = "avx2")]
#[inline]
fn interleave_rows_ordered(a: __m256i, b: __m256i) -> __m256i {
    let m = _mm256_setr_epi8(0, 1, 8, 9, 4, 5, 12, 13, 2, 3, 10, 11, 6, 7, 14, 15, 0, 1, 8, 9, 4, 5, 12, 13, 2, 3, 10, 11, 6, 7, 14, 15);
    _mm256_shuffle_epi8(_mm256_packs_epi32(a, b), m)
}

/// Four 32-bit values in each 128-bit lane, two from `a` and then two from
/// `b`, which `M` selects as `_mm256_shuffle_ps` does.
#[target_feature(enable = "avx2")]
#[inline]
fn pick_dwords<const M: i32>(a: __m256i, b: __m256i) -> __m256i {
    _mm256_castps_si256(_mm256_shuffle_ps::<M>(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b)))
}

/// [`pass_narrow`] on inputs paired among 0 to 3 and among 4 to 7. In each lane
/// `cols02` holds inputs 0 and 2 as a word pair, `cols46` inputs 4 and 6,
/// `cols13` 1 and 3, and `cols57` 5 and 7. Its factors are [`pass_narrow`]'s grouped by
/// these pairs, so the sums are the same.
#[target_feature(enable = "avx2")]
#[inline]
fn pass_narrow_paired(cols02: __m256i, cols46: __m256i, cols13: __m256i, cols57: __m256i, bias: i32) -> [__m256i; 8] {
    use crate::idct::{FLIPPED_FACTORS, SHARED_FACTORS};
    let b = _mm256_set1_epi32(bias);
    let mut out = [_mm256_setzero_si256(); 8];
    for i in 0..4 {
        let [(s0, s4), (s2, s6)] = SHARED_FACTORS[i];
        let [(f1, f7), (f3, f5)] = FLIPPED_FACTORS[i];
        let s = add(add(_mm256_madd_epi16(cols02, pair(s0, s2)), _mm256_madd_epi16(cols46, pair(s4, s6))), b);
        let f = add(_mm256_madd_epi16(cols13, pair(f1, f3)), _mm256_madd_epi16(cols57, pair(f5, f7)));
        out[i] = add(s, f);
        out[7 - i] = sub(s, f);
    }
    out
}

/// [`idct_rows`] in 16-bit lanes, or `None` when a coefficient lies outside
/// `±NARROW` ([`crate::idct::NARROW`]), past which 16 bits would not hold the
/// column pass's output. Within it the passes make [`idct_rows`]'s values.
#[target_feature(enable = "avx2")]
#[inline]
fn idct_rows_narrow(c: &[i32; 64]) -> Option<[__m256i; 8]> {
    let mut x = [_mm256_setzero_si256(); 8];
    for (v, row) in x.iter_mut().zip(c.as_chunks::<8>().0) {
        // SAFETY: reads the eight `i32` of `row`.
        *v = unsafe { _mm256_loadu_si256(row.as_ptr().cast()) };
    }
    let (rows04, rows26, rows17, rows35) = (interleave_rows(x[0], x[4]), interleave_rows(x[2], x[6]), interleave_rows(x[1], x[7]), interleave_rows(x[3], x[5]));
    // The largest magnitude, unsigned so that a saturated -32768 counts; any
    // word past the bound leaves something after the subtraction.
    let m = _mm256_max_epu16(
        _mm256_max_epu16(_mm256_abs_epi16(rows04), _mm256_abs_epi16(rows26)),
        _mm256_max_epu16(_mm256_abs_epi16(rows17), _mm256_abs_epi16(rows35)),
    );
    let over = _mm256_subs_epu16(m, _mm256_set1_epi16(crate::idct::NARROW));
    if _mm256_testz_si256(over, over) == 0 {
        return None;
    }
    // Columns: lane `k` is column `k`, output `i` row `i`.
    let mut y = pass_narrow(rows04, rows26, rows17, rows35, 512);
    for v in &mut y {
        *v = _mm256_srai_epi32::<10>(*v);
    }
    // Rows: each row's words reordered to pairs (0, 4), (2, 6), (1, 7) and
    // (3, 5), rows `j` and `j + 4` in the two halves, then the four pairs
    // gathered across rows so that lane `r` is row `r`.
    let m = _mm256_setr_epi8(0, 1, 8, 9, 4, 5, 12, 13, 2, 3, 14, 15, 6, 7, 10, 11, 0, 1, 8, 9, 4, 5, 12, 13, 2, 3, 14, 15, 6, 7, 10, 11);
    let mut r = [_mm256_setzero_si256(); 4];
    for (j, v) in r.iter_mut().enumerate() {
        let rows = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(y[j], y[j + 4]));
        *v = _mm256_shuffle_epi8(rows, m);
    }
    let (t0, t1) = (_mm256_unpacklo_epi32(r[0], r[1]), _mm256_unpackhi_epi32(r[0], r[1]));
    let (t2, t3) = (_mm256_unpacklo_epi32(r[2], r[3]), _mm256_unpackhi_epi32(r[2], r[3]));
    let (cols04, cols26) = (_mm256_unpacklo_epi64(t0, t2), _mm256_unpackhi_epi64(t0, t2));
    let (cols17, cols35) = (_mm256_unpacklo_epi64(t1, t3), _mm256_unpackhi_epi64(t1, t3));
    let mut z = pass_narrow(cols04, cols26, cols17, cols35, 512 + 65536 + (128 << 17));
    for v in &mut z {
        *v = _mm256_srai_epi32::<17>(*v);
    }
    Some(z)
}

/// The passes of [`idct_rows_quant`] and [`idct_rows_quant_coded`] from their
/// rows as word pairs, rows (0, 4), (2, 6), (1, 7) and (3, 5) when `bottom`,
/// else (0, 2) and (1, 3), each pair made on its own branch. A macro, so that
/// each kernel holds the passes in line. It returns `None` from the kernel for
/// a product that could pass [`crate::idct::NARROW`].
macro_rules! quant_passes {
    ($q:expr, $bottom:expr, $right:expr, [$p04:expr, $p26:expr, $p17:expr, $p35:expr], [$p02:expr, $p13:expr]) => {{
        // Columns, from the coded words: each against its position's bound,
        // then its product, which the bound keeps within 16 bits.
        let (w, b) = (&$q.vector_table, &$q.vector_bounds);
        let mut y = if $bottom {
            let p = [$p04, $p26, $p17, $p35];
            let over = _mm256_or_si256(
                _mm256_or_si256(beyond(p[0], &b[0]), beyond(p[1], &b[1])),
                _mm256_or_si256(beyond(p[2], &b[2]), beyond(p[3], &b[3])),
            );
            if _mm256_testz_si256(over, over) == 0 {
                return None;
            }
            pass_narrow(
                _mm256_mullo_epi16(p[0], as_vector(&w[0])),
                _mm256_mullo_epi16(p[1], as_vector(&w[1])),
                _mm256_mullo_epi16(p[2], as_vector(&w[2])),
                _mm256_mullo_epi16(p[3], as_vector(&w[3])),
                512,
            )
        } else {
            let (rows02, rows13) = ($p02, $p13);
            let over = _mm256_or_si256(beyond(rows02, &b[4]), beyond(rows13, &b[5]));
            if _mm256_testz_si256(over, over) == 0 {
                return None;
            }
            pass_narrow4(_mm256_mullo_epi16(rows02, as_vector(&w[4])), _mm256_mullo_epi16(rows13, as_vector(&w[5])), 512)
        };
        for v in &mut y {
            *v = _mm256_srai_epi32::<10>(*v);
        }
        // Rows. Packing two of the column pass's outputs pairs each row's
        // columns 0 and 2, then 1 and 3, in the low lanes, and 4 and 6, then 5
        // and 7, in the high ones. Lanes swapped, rows 0 and 1 share registers
        // with rows 4 and 5, and rows 2 and 3 with 6 and 7, so one pick of
        // 32-bit values per pair gathers it for all eight rows, lane `r`
        // holding row `r`.
        let bias = 512 + 65536 + (128 << 17);
        let p = [_mm256_packs_epi32(y[0], y[1]), _mm256_packs_epi32(y[2], y[3]), _mm256_packs_epi32(y[4], y[5]), _mm256_packs_epi32(y[6], y[7])];
        let low01 = _mm256_permute2x128_si256::<0x20>(p[0], p[2]);
        let low23 = _mm256_permute2x128_si256::<0x20>(p[1], p[3]);
        let mut z = if $right {
            let high01 = _mm256_permute2x128_si256::<0x31>(p[0], p[2]);
            let high23 = _mm256_permute2x128_si256::<0x31>(p[1], p[3]);
            pass_narrow_paired(
                pick_dwords::<0x88>(low01, low23),
                pick_dwords::<0x88>(high01, high23),
                pick_dwords::<0xDD>(low01, low23),
                pick_dwords::<0xDD>(high01, high23),
                bias,
            )
        } else {
            pass_narrow4(pick_dwords::<0x88>(low01, low23), pick_dwords::<0xDD>(low01, low23), bias)
        };
        for v in &mut z {
            *v = _mm256_srai_epi32::<17>(*v);
        }
        Some(z)
    }};
}

/// [`idct_rows_narrow`] for a block whose AC coefficients come as coded and
/// are dequantised here by `q` in 16-bit lanes, or `None` when a product could
/// pass [`crate::idct::NARROW`]. Its bottom rows (coefficient rows 4 to 7) are
/// zero unless `bottom`, and its right columns (4 to 7) unless `right`;
/// [`pass_narrow4`] takes a pass whose inputs 4 to 7 are zero. Zero right
/// columns make the column pass's outputs there `(0 + 512) >> 10 = 0`, so the
/// row pass sees zero inputs 4 to 7 too.
#[target_feature(enable = "avx2")]
#[inline]
fn idct_rows_quant(c: &[i32; 64], q: &super::Quantiser, bottom: bool, right: bool) -> Option<[__m256i; 8]> {
    let mut x = [_mm256_setzero_si256(); 8];
    for (v, row) in x.iter_mut().zip(c.as_chunks::<8>().0) {
        // SAFETY: reads the eight `i32` of `row`.
        *v = unsafe { _mm256_loadu_si256(row.as_ptr().cast()) };
    }
    quant_passes!(
        q,
        bottom,
        right,
        [interleave_rows_ordered(x[0], x[4]), interleave_rows_ordered(x[2], x[6]), interleave_rows_ordered(x[1], x[7]), interleave_rows_ordered(x[3], x[5])],
        [interleave_rows_ordered(x[0], x[2]), interleave_rows_ordered(x[1], x[3])]
    )
}

/// [`idct_rows_quant`] of a block from its 16-bit store, whose DC coefficient
/// comes as coded too.
#[target_feature(enable = "avx2")]
#[inline]
fn idct_rows_quant_coded(c: &[i16; 64], q: &super::Quantiser, bottom: bool, right: bool) -> Option<[__m256i; 8]> {
    quant_passes!(
        q,
        bottom,
        right,
        [coded_pairs(c, 0, 4), coded_pairs(c, 2, 6), coded_pairs(c, 1, 7), coded_pairs(c, 3, 5)],
        [coded_pairs(c, 0, 2), coded_pairs(c, 1, 3)]
    )
}

/// Rows `a` and `b` of a block of words, paired as [`interleave_rows_ordered`]
/// pairs the same rows of 32-bit values. Their columns 0 to 3 go side by side
/// in the low 128-bit lane and 4 to 7 in the high one, as a pack lays them,
/// then through the same shuffle.
#[target_feature(enable = "avx2")]
#[inline]
fn coded_pairs(c: &[i16; 64], a: usize, b: usize) -> __m256i {
    let rows = c.as_chunks::<8>().0;
    // SAFETY: reads the eight words of rows `a` and `b`.
    let (ra, rb) = unsafe { (_mm_loadu_si128(rows[a].as_ptr().cast()), _mm_loadu_si128(rows[b].as_ptr().cast())) };
    let both = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(ra), rb));
    let m = _mm256_setr_epi8(0, 1, 8, 9, 4, 5, 12, 13, 2, 3, 10, 11, 6, 7, 14, 15, 0, 1, 8, 9, 4, 5, 12, 13, 2, 3, 10, 11, 6, 7, 14, 15);
    _mm256_shuffle_epi8(both, m)
}

/// The passes of [`idct_rows_corner`] and [`idct_rows_corner_coded`] from the
/// word pairs of rows 0 and 2, and of rows 1 and 3, a macro as
/// [`quant_passes!`] is.
macro_rules! corner_passes {
    ($rows02:expr, $rows13:expr, $q:expr) => {{
        use crate::idct::{FLIPPED_FACTORS, SHARED_FACTORS};
        let (rows02, rows13) = ($rows02, $rows13);
        let (w, b) = (&$q.vector_table, &$q.vector_bounds);
        let over = _mm256_or_si256(beyond(rows02, &b[6]), beyond(rows13, &b[7]));
        if _mm256_testz_si256(over, over) == 0 {
            return None;
        }
        let (in02, in13) = (_mm256_mullo_epi16(rows02, as_vector(&w[6])), _mm256_mullo_epi16(rows13, as_vector(&w[7])));
        // The factors of output row `i` in the low 128-bit lane and of row `i +
        // 2` in the high one.
        let per_lane = |lo: __m256i, hi: __m256i| _mm256_permute2x128_si256::<0x30>(lo, hi);
        let bias = _mm256_set1_epi32(512);
        let mut y = [_mm256_setzero_si256(); 4];
        for i in 0..2 {
            let [(s0, _), (s2, _)] = SHARED_FACTORS[i];
            let [(t0, _), (t2, _)] = SHARED_FACTORS[i + 2];
            let [(f1, _), (f3, _)] = FLIPPED_FACTORS[i];
            let [(g1, _), (g3, _)] = FLIPPED_FACTORS[i + 2];
            let s = add(_mm256_madd_epi16(in02, per_lane(pair(s0, s2), pair(t0, t2))), bias);
            let f = _mm256_madd_epi16(in13, per_lane(pair(f1, f3), pair(g1, g3)));
            // Rows `i` and `i + 2`, then rows `7 - i` and `5 - i`, one per
            // 128-bit lane.
            y[i] = _mm256_srai_epi32::<10>(add(s, f));
            y[2 + i] = _mm256_srai_epi32::<10>(sub(s, f));
        }
        // In each 128-bit lane, packing two rows pairs each row's columns 0 and
        // 2, then 1 and 3. Picking the first pair of each row and then the
        // second gathers them for all eight rows: rows 0 and 1, and 6 and 7, in
        // the low lanes, rows 2 and 3, and 4 and 5, in the high ones.
        let (low, high) = (_mm256_packs_epi32(y[0], y[1]), _mm256_packs_epi32(y[3], y[2]));
        let mut z = pass_narrow4(pick_dwords::<0x88>(low, high), pick_dwords::<0xDD>(low, high), 512 + 65536 + (128 << 17));
        for v in &mut z {
            *v = _mm256_srai_epi32::<17>(*v);
        }
        Some(z)
    }};
}

/// [`idct_rows_quant`] for a block whose coded coefficients all lie in rows 0
/// to 3 and columns 0 to 3, where columns 4 to 7 would leave four of the
/// eight 32-bit lanes idle. Each 128-bit lane of an input carries columns 0
/// to 3 of its rows instead, so one product gives two output rows of the
/// column pass, one per 128-bit lane (rows 0 and 2, 7 and 5, 1 and 3, then 6
/// and 4). The row pass then holds rows 0, 1, 6, 7, 2, 3, 4 and 5 in lane
/// order, which [`CORNER_ROWS_BY_LANE`] tells the store. `None` as for
/// [`idct_rows_quant`].
#[target_feature(enable = "avx2")]
#[inline]
fn idct_rows_corner(c: &[i32; 64], q: &super::Quantiser) -> Option<[__m256i; 8]> {
    let rows = c.as_chunks::<8>().0;
    // Columns 0 to 3 of row `r` in both 128-bit lanes.
    // SAFETY: reads the first four `i32` of the row, 16 bytes.
    let cols03 = |r: usize| _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(rows[r].as_ptr().cast()) });
    corner_passes!(interleave_rows_ordered(cols03(0), cols03(2)), interleave_rows_ordered(cols03(1), cols03(3)), q)
}

/// [`idct_rows_corner`] of a block from its 16-bit store.
#[target_feature(enable = "avx2")]
#[inline]
fn idct_rows_corner_coded(c: &[i16; 64], q: &super::Quantiser) -> Option<[__m256i; 8]> {
    let rows = c.as_chunks::<8>().0;
    // Columns 0 to 3 of rows `r` and `s` side by side in both 128-bit lanes,
    // as a pack of their 32-bit forms lays them, then the same shuffle as
    // `interleave_rows_ordered`.
    let m = _mm256_setr_epi8(0, 1, 8, 9, 4, 5, 12, 13, 2, 3, 10, 11, 6, 7, 14, 15, 0, 1, 8, 9, 4, 5, 12, 13, 2, 3, 10, 11, 6, 7, 14, 15);
    let two = |r: usize, s: usize| {
        // SAFETY: reads the first four words of rows `r` and `s`, 8 bytes each.
        let (a, b) = unsafe { (_mm_loadl_epi64(rows[r].as_ptr().cast()), _mm_loadl_epi64(rows[s].as_ptr().cast())) };
        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_unpacklo_epi64(a, b)), m)
    };
    corner_passes!(two(0, 2), two(1, 3), q)
}

/// The first of the two rows [`store_rows`] writes from lanes 0 and 1, 2 and
/// 3, 4 and 5, then 6 and 7, after [`idct_rows_corner`].
const CORNER_ROWS_BY_LANE: [usize; 4] = [0, 6, 2, 4];

/// [`CORNER_ROWS_BY_LANE`] for [`idct_rows`] and its kin, whose lanes hold the
/// rows in order.
const ROWS_BY_LANE: [usize; 4] = [0, 2, 4, 6];

/// Clamp the row pass's output `z` (register `k` holding output column `k`,
/// lanes the rows) to bytes and store the block's eight rows, `stride` apart
/// from `out`. Each value saturates to 16 bits, then to an unsigned byte, the
/// clamp of the scalar twin, and a byte shuffle then puts the block in rows.
///
/// # Safety
///
/// `out` must be valid for writes of `7 * stride + 8` bytes.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_block(z: &[__m256i; 8], out: &mut [u8], stride: usize) {
    // SAFETY: as the caller vouches.
    unsafe { store_rows(z, &ROWS_BY_LANE, out, stride) }
}

/// [`store_block`] for a row pass whose lanes hold the rows in another order.
/// Lanes 0 and 1 write rows `first[0]` and `first[0] + 1`, lanes 2 and 3 rows
/// `first[1]` and `first[1] + 1`, and so on.
///
/// # Safety
///
/// As [`store_block`], and each `first[k]` is 0, 2, 4 or 6.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_rows(z: &[__m256i; 8], first: &[usize; 4], out: &mut [u8], stride: usize) {
    // Each 128-bit lane: columns 0 to 3 (then 4 to 7) of rows 0 to 3 (or 4
    // to 7), column by column.
    let left = _mm256_packus_epi16(_mm256_packs_epi32(z[0], z[1]), _mm256_packs_epi32(z[2], z[3]));
    let right = _mm256_packus_epi16(_mm256_packs_epi32(z[4], z[5]), _mm256_packs_epi32(z[6], z[7]));
    // Row by row within each lane: byte `4r + c` from byte `4c + r`.
    let m = _mm256_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    let (left, right) = (_mm256_shuffle_epi8(left, m), _mm256_shuffle_epi8(right, m));
    // Rows 0 and 1 (then 4 and 5) whole, and rows 2 and 3 (then 6 and 7).
    let lo = _mm256_unpacklo_epi32(left, right);
    let hi = _mm256_unpackhi_epi32(left, right);
    let row_pairs = [
        _mm256_castsi256_si128(lo),
        _mm256_castsi256_si128(hi),
        _mm256_extracti128_si256::<1>(lo),
        _mm256_extracti128_si256::<1>(hi),
    ];
    let p = out.as_mut_ptr();
    for (k, h) in row_pairs.into_iter().enumerate() {
        // SAFETY: rows `first[k]` and `first[k] + 1`, at most row 7, 8 bytes
        // each, within the `7 * stride + 8` bytes the caller vouches for. Both
        // writes are unaligned, since a row may start at any byte.
        unsafe {
            _mm_storel_epi64(p.add(first[k] * stride).cast(), h);
            let high = _mm_cvtsd_f64(_mm_unpackhi_pd(_mm_castsi128_pd(h), _mm_castsi128_pd(h)));
            p.add((first[k] + 1) * stride).cast::<f64>().write_unaligned(high);
        }
    }
}

/// [`idct`] of a block whose AC coefficients come as coded, dequantised here
/// by `q`, guided by the mask `used`, the AVX2 form of
/// [`crate::simd::idct_masked`].
pub(crate) fn idct_masked(c: &[i32; 64], used: usize, q: &super::Quantiser, out: &mut [u8], stride: usize) -> bool {
    if !available() {
        return false;
    }
    assert!(out.len() >= 7 * stride + 8, "a block past its plane");
    // SAFETY: AVX2 is present, checked above, and `out` holds the eight rows.
    // A block coded only in rows 0 to 3 and columns 0 to 3 takes a body of its
    // own, which leaves the other shapes' body as small as it was.
    unsafe {
        if used & (32 | 4) == 0 {
            idct_corner_into(c, used, q, out, stride);
        } else {
            idct_masked_into(c, used, q, out, stride);
        }
    }
    true
}

/// [`idct_rows_corner`] and its store in one body compiled for AVX2, or
/// [`idct_masked_into`] for a block the 16-bit form cannot prove exact.
///
/// # Safety
///
/// As [`idct_masked_into`].
#[target_feature(enable = "avx2")]
unsafe fn idct_corner_into(c: &[i32; 64], used: usize, q: &super::Quantiser, out: &mut [u8], stride: usize) {
    match idct_rows_corner(c, q) {
        // SAFETY: as the caller vouches.
        Some(z) => unsafe { store_rows(&z, &CORNER_ROWS_BY_LANE, out, stride) },
        // SAFETY: as the caller vouches.
        None => unsafe { idct_masked_into(c, used, q, out, stride) },
    }
}

/// The transform [`idct_masked`] picks and [`store_block`], in one body
/// compiled for AVX2 so the block stays in registers. A block whose products
/// the 16-bit form cannot prove exact is dequantised in 32 bits and takes the
/// 32-bit passes.
///
/// # Safety
///
/// `out` must be valid for writes of `7 * stride + 8` bytes.
#[target_feature(enable = "avx2")]
unsafe fn idct_masked_into(c: &[i32; 64], used: usize, q: &super::Quantiser, out: &mut [u8], stride: usize) {
    let (bottom, right) = ((used & 32) != 0, (used & 4) != 0);
    let z = match idct_rows_quant(c, q, bottom, right) {
        Some(z) => z,
        None => {
            let mut d = *c;
            super::dequantise(&mut d, q);
            if bottom && right { idct_rows(&d) } else { idct_rows_masked(&d, bottom, right) }
        }
    };
    // SAFETY: as the caller vouches.
    unsafe { store_block(&z, out, stride) }
}

/// Sixteen words from `a`.
#[target_feature(enable = "avx2")]
#[inline]
fn as_vector(a: &[i16; 16]) -> __m256i {
    // SAFETY: reads the 32 bytes of `a`.
    unsafe { _mm256_loadu_si256(a.as_ptr().cast()) }
}

/// Non-zero in each word of `p` whose magnitude passes its bound in `bound`. A
/// word saturated to -32768 has the magnitude 32768, past every bound but
/// 65535, which only a quantiser of 0 has.
#[target_feature(enable = "avx2")]
#[inline]
fn beyond(p: __m256i, bound: &[u16; 16]) -> __m256i {
    // SAFETY: reads the 32 bytes of `bound`.
    let b = unsafe { _mm256_loadu_si256(bound.as_ptr().cast()) };
    _mm256_subs_epu16(_mm256_abs_epi16(p), b)
}

/// [`idct_rows`] through [`pass4`] using caller-supplied `bottom` and `right` flags.
#[target_feature(enable = "avx2")]
#[inline]
fn idct_rows_masked(c: &[i32; 64], bottom: bool, right: bool) -> [__m256i; 8] {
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
    z
}

/// [`idct_rows`] through [`pass4`] where the block's bottom rows or right
/// columns are zero; see [`idct_sparse`].
#[target_feature(enable = "avx2")]
#[inline]
fn idct_rows_sparse(c: &[i32; 64]) -> [__m256i; 8] {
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
    z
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

/// Thirty-two pixels of three planes, interleaved and stored at `out`. Each
/// 128-bit lane interleaves its sixteen pixels into three 16-byte chunks;
/// lane 0's chunks are the first 48 bytes and lane 1's the last 48.
///
/// # Safety
///
/// `out` must be valid for 96 bytes of writes.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store3(a: __m256i, b: __m256i, c: __m256i, out: *mut u8) {
    for (k, m) in MASKS.iter().enumerate() {
        // SAFETY: the masks are 16-byte constants.
        let (ma, mb, mc) = unsafe {
            (
                _mm256_broadcastsi128_si256(_mm_loadu_si128(m[0].as_ptr().cast())),
                _mm256_broadcastsi128_si256(_mm_loadu_si128(m[1].as_ptr().cast())),
                _mm256_broadcastsi128_si256(_mm_loadu_si128(m[2].as_ptr().cast())),
            )
        };
        let v = _mm256_or_si256(_mm256_or_si256(_mm256_shuffle_epi8(a, ma), _mm256_shuffle_epi8(b, mb)), _mm256_shuffle_epi8(c, mc));
        // SAFETY: bytes `16k..16k + 16` and `48 + 16k..64 + 16k` of the 96 the
        // caller vouches for.
        unsafe {
            _mm_storeu_si128(out.add(16 * k).cast(), _mm256_castsi256_si128(v));
            _mm_storeu_si128(out.add(48 + 16 * k).cast(), _mm256_extracti128_si256::<1>(v));
        }
    }
}

/// A pair of `i16` multipliers for `_mm256_madd_epi16` over (Cb, Cr) pairs.
#[target_feature(enable = "avx2")]
#[inline]
fn pair(cb: i16, cr: i16) -> __m256i {
    _mm256_set1_epi32((u32::from(cr as u16) << 16 | u32::from(cb as u16)) as i32)
}

/// [`crate::color::ycc_to_rgb`], 32 pixels at a time, the last 32 again
/// where the row is not a multiple of 32; returns the pixels done, none on a
/// row shorter than 32.
pub(crate) fn ycc_to_rgb(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [MaybeUninit<u8>]) -> usize {
    let n = y.len().min(cb.len()).min(cr.len()).min(out.len() / 3);
    if !available() || n < 32 {
        return 0;
    }
    // SAFETY: AVX2 is present, and the inputs hold `n >= 32` pixels and `out`
    // holds `3 * n` bytes.
    unsafe { ycc_avx2(y, cb, cr, out, n) };
    n
}

/// Red and blue are `Y + c + mulhrs(c, 2k)` in 16-bit lanes, which rounds as
/// the NEON form's `vqrdmulh` does; the NEON `ycc_to_rgb` says why that is
/// the scalar value on every input. Green keeps the 32-bit sum. The bytes
/// widen within each 128-bit lane and the unsigned pack puts them back.
///
/// # Safety
///
/// The three inputs must hold `n >= 32` bytes, `out` `3 * n`.
#[target_feature(enable = "avx2")]
unsafe fn ycc_avx2(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [MaybeUninit<u8>], n: usize) {
    let zero = _mm256_setzero_si256();
    let bias = _mm256_set1_epi16(128);
    let round = _mm256_set1_epi32((1 << 13) - 1);
    let kg = pair(-5638, -11700);
    let (kr, kb) = (_mm256_set1_epi16(13172), _mm256_set1_epi16(25296));
    let rgb = |yv: __m256i, cbv: __m256i, crv: __m256i| {
        let cbv = _mm256_sub_epi16(cbv, bias);
        let crv = _mm256_sub_epi16(crv, bias);
        let r = _mm256_add_epi16(_mm256_add_epi16(yv, crv), _mm256_mulhrs_epi16(crv, kr));
        let b = _mm256_add_epi16(_mm256_add_epi16(yv, cbv), _mm256_mulhrs_epi16(cbv, kb));
        // The unpacks take words 0-3 of each lane (lo) and 4-7 (hi); the
        // signed pack puts them back in order.
        let glo = _mm256_srai_epi32::<14>(_mm256_add_epi32(round, _mm256_madd_epi16(_mm256_unpacklo_epi16(cbv, crv), kg)));
        let ghi = _mm256_srai_epi32::<14>(_mm256_add_epi32(round, _mm256_madd_epi16(_mm256_unpackhi_epi16(cbv, crv), kg)));
        (r, _mm256_add_epi16(yv, _mm256_packs_epi32(glo, ghi)), b)
    };
    let mut chunk = |i: usize| {
        // SAFETY: 32 bytes at `i <= n - 32` of inputs `n` long.
        let (yv, cbv, crv) = unsafe {
            (
                _mm256_loadu_si256(y.as_ptr().add(i).cast()),
                _mm256_loadu_si256(cb.as_ptr().add(i).cast()),
                _mm256_loadu_si256(cr.as_ptr().add(i).cast()),
            )
        };
        let (r0, g0, b0) = rgb(_mm256_unpacklo_epi8(yv, zero), _mm256_unpacklo_epi8(cbv, zero), _mm256_unpacklo_epi8(crv, zero));
        let (r1, g1, b1) = rgb(_mm256_unpackhi_epi8(yv, zero), _mm256_unpackhi_epi8(cbv, zero), _mm256_unpackhi_epi8(crv, zero));
        let (r, g, b) = (_mm256_packus_epi16(r0, r1), _mm256_packus_epi16(g0, g1), _mm256_packus_epi16(b0, b1));
        // SAFETY: 96 bytes at `3 * i`, inside `out`'s `3 * n`.
        unsafe { store3(r, g, b, out.as_mut_ptr().cast::<u8>().add(3 * i)) };
    };
    let mut i = 0;
    while i + 32 <= n {
        chunk(i);
        i += 32;
    }
    if i < n {
        chunk(n - 32);
    }
}

/// [`crate::color::interleave3`], 32 pixels at a time as [`ycc_to_rgb`];
/// returns the pixels done.
pub(crate) fn interleave3(a: &[u8], b: &[u8], c: &[u8], out: &mut [MaybeUninit<u8>]) -> usize {
    let n = a.len().min(b.len()).min(c.len()).min(out.len() / 3);
    if !available() || n < 32 {
        return 0;
    }
    // SAFETY: AVX2 is present, checked above, and `n >= 32`.
    unsafe { interleave3_avx2(a, b, c, out, n) };
    n
}

#[target_feature(enable = "avx2")]
fn interleave3_avx2(a: &[u8], b: &[u8], c: &[u8], out: &mut [MaybeUninit<u8>], n: usize) {
    let mut chunk = |i: usize| {
        // SAFETY: reads 32 bytes at `i <= n - 32` and writes 96 at `3 * i`.
        unsafe {
            let (va, vb, vc) = (
                _mm256_loadu_si256(a.as_ptr().add(i).cast()),
                _mm256_loadu_si256(b.as_ptr().add(i).cast()),
                _mm256_loadu_si256(c.as_ptr().add(i).cast()),
            );
            store3(va, vb, vc, out.as_mut_ptr().cast::<u8>().add(3 * i));
        }
    };
    let mut i = 0;
    while i + 32 <= n {
        chunk(i);
        i += 32;
    }
    if i < n {
        chunk(n - 32);
    }
}

/// [`crate::color::gray_to_rgb`], 16 pixels at a time; returns the pixels done.
pub(crate) fn gray_to_rgb(y: &[u8], out: &mut [MaybeUninit<u8>]) -> usize {
    if !available() {
        return 0;
    }
    let n = y.len().min(out.len() / 3) / 16 * 16;
    // SAFETY: AVX2 is present, checked above.
    unsafe { gray_to_rgb_avx2(y, out, n) };
    n
}

#[target_feature(enable = "avx2")]
fn gray_to_rgb_avx2(y: &[u8], out: &mut [MaybeUninit<u8>], n: usize) {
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
            let o = out.as_mut_ptr().cast::<u8>().add(3 * i);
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
    let n = cur.len().min(near.len()).min(out.len());
    if n < 32 {
        return 0;
    }
    // SAFETY: AVX2 is present, checked above; `32 <= n` and `n` is within all slices.
    unsafe { upsample_v2_avx2(cur, near, out, n) };
    n
}

/// All `n` (at least 32) samples, 32 at a time. The last pass overlaps the one
/// before it rather than leave a tail, writing again the values it had.
#[target_feature(enable = "avx2")]
fn upsample_v2_avx2(cur: &[u8], near: &[u8], out: &mut [u8], n: usize) {
    let ones = _mm256_set1_epi8(1);
    let mut i = 0;
    loop {
        let at = i.min(n - 32);
        // SAFETY: `at + 32 <= n <= cur.len(), near.len(), out.len()`.
        unsafe {
            let c = _mm256_loadu_si256(cur.as_ptr().add(at).cast());
            let r = _mm256_loadu_si256(near.as_ptr().add(at).cast());
            _mm256_storeu_si256(out.as_mut_ptr().add(at).cast(), tri_avx2(c, r, ones));
        }
        if at == n - 32 {
            break;
        }
        i += 32;
    }
}

pub(crate) fn upsample_h2_pairs(input: &[u8], i0: usize, i1: usize, out: &mut [u8]) -> usize {
    if !available() || i0 == 0 || i1 <= i0 || i1 >= input.len() {
        return 0;
    }
    let n = (i1 - i0).min(out.len() / 2);
    if n < 32 {
        return 0;
    }
    // SAFETY: AVX2 is present; `i0 >= 1` and `i0 + n + 1 <= i1 + 1 <= input.len()`,
    // and `2 * n <= out.len()`.
    unsafe { upsample_h2_pairs_avx2(input, i0, out, n) };
    n
}

/// All `n` (at least 32) samples, 32 at a time. The last pass overlaps the one
/// before it rather than leave a tail, writing again the values it had.
#[target_feature(enable = "avx2")]
fn upsample_h2_pairs_avx2(input: &[u8], i0: usize, out: &mut [u8], n: usize) {
    let ones = _mm256_set1_epi8(1);
    let mut done = 0;
    loop {
        let k = done.min(n - 32);
        let idx = i0 + k;
        // SAFETY: `idx >= 1`, `idx + 33 <= i0 + n + 1 <= input.len()`, and
        // `2 * k + 64 <= 2 * n <= out.len()`.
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
        if k == n - 32 {
            break;
        }
        done += 32;
    }
}

/// [`super::settle`], 32 coefficients at a time. Each one's rank among the
/// prior positions comes from byte lookups and a nibble popcount, its
/// correction bit from the bits by that rank, and the raise of the 1 bits is
/// done across the 16-bit lanes.
pub(crate) fn settle(blk: &mut [i16; 64], c: &super::Corrections) -> bool {
    if !available() {
        return false;
    }
    // SAFETY: AVX2 is present, checked above.
    unsafe { settle_into(blk, c) };
    true
}

#[target_feature(enable = "avx2")]
fn settle_into(blk: &mut [i16; 64], c: &super::Corrections) {
    let t = &super::RANK_TABLES;
    let prior = _mm256_set1_epi64x(c.prior as i64);
    let before = _mm256_set1_epi64x(c.before as i64);
    let bits = _mm256_set1_epi64x(c.bits as i64);
    let nibble_counts = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    let bit_of = _mm256_setr_epi8(
        -128, 64, 32, 16, 8, 4, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, -128, 64, 32, 16, 8, 4, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0,
    );
    let (low4, low3) = (_mm256_set1_epi8(15), _mm256_set1_epi8(7));
    let step = _mm256_set1_epi16(c.bit);
    for half in 0..2 {
        // SAFETY: the loads read 32 bytes of the 64-byte tables.
        let (byte, below, own) = unsafe {
            (
                _mm256_loadu_si256(t.byte.as_ptr().add(32 * half).cast()),
                _mm256_loadu_si256(t.below.as_ptr().add(32 * half).cast()),
                _mm256_loadu_si256(t.own.as_ptr().add(32 * half).cast()),
            )
        };
        let k = _mm256_shuffle_epi8(prior, byte);
        let lower = _mm256_and_si256(k, below);
        let count = _mm256_add_epi8(
            _mm256_shuffle_epi8(nibble_counts, _mm256_and_si256(lower, low4)),
            _mm256_shuffle_epi8(nibble_counts, _mm256_and_si256(_mm256_srli_epi16::<4>(lower), low4)),
        );
        let rank = _mm256_add_epi8(count, _mm256_shuffle_epi8(before, byte));
        let is_prior = _mm256_cmpeq_epi8(_mm256_and_si256(k, own), own);
        let held = _mm256_shuffle_epi8(bits, _mm256_and_si256(_mm256_srli_epi16::<3>(rank), low3));
        let which = _mm256_shuffle_epi8(bit_of, _mm256_and_si256(rank, low3));
        let set = _mm256_cmpeq_epi8(_mm256_and_si256(held, which), which);
        let lift = _mm256_and_si256(set, is_prior);
        for (quarter, lanes) in [_mm256_castsi256_si128(lift), _mm256_extracti128_si256::<1>(lift)].into_iter().enumerate() {
            let at = 32 * half + 16 * quarter;
            // SAFETY: reads and writes 16 of the block's 64 coefficients.
            unsafe {
                let p = blk.as_mut_ptr().add(at).cast::<__m256i>();
                let v = _mm256_loadu_si256(p);
                // The step where the lane takes it and its bit is clear, given
                // the coefficient's sign, which is never 0 at a prior position.
                let up = _mm256_and_si256(_mm256_andnot_si256(v, step), _mm256_cvtepi8_epi16(lanes));
                _mm256_storeu_si256(p, _mm256_add_epi16(v, _mm256_sign_epi16(up, v)));
            }
        }
    }
}

