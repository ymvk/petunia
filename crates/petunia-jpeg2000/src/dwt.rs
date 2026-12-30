// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Inverse discrete wavelet transform (Annex F).
//!
//! Two wavelet kernels are specified.
//!
//! - The reversible, lossless 5-3 is integer lifting, with one update step and
//!   one predict step, rounding to integers at each stage. Part 1 codestreams
//!   whose `COD.transform == 1` use it.
//! - The irreversible, lossy 9-7 is float lifting, with four lifting steps plus
//!   two scaling constants. `COD.transform == 0` selects it, which is the
//!   common path for lossy wavelet compression.
//!
//! The 1-D inverse transform takes an interleaved ("extended")
//! signal where even samples are the low-pass output `L_k` and
//! odd samples are the high-pass output `H_k`, and rebuilds the
//! original signal in place. The 2-D transform runs the 1-D pass
//! first on rows, then on columns.
//!
//! Reconstruction runs per resolution. The caller combines the LL
//! subband from the previous level with the LH, HL and HH subbands
//! of the current level to form the next-level LL (through one
//! 2-D inverse DWT step). Looped from the coarsest resolution
//! upward, this rebuilds the full-resolution sample grid.
//!
//! The transforms here make whole levels. `dwt_rows` makes 5-3 levels a row
//! at a time.

x86_v3_items! {
pub(crate) use crate::dwt_rows::{Band, Halt, LevelCursor, LevelCursor16, LevelRows53};

/// Mirror-extend index `i` into `[0, n)` with symmetric (whole-point)
/// reflection, for boundary handling inside the 1-D lift.
fn mirror(i: isize, n: isize) -> usize {
    let p = 2 * (n - 1);
    if p == 0 {
        return 0;
    }
    let mut j = i.rem_euclid(p);
    if j >= n {
        j = p - j;
    }
    j as usize
}

/// In-place 1-D inverse 5-3 reversible DWT (ISO/IEC 15444-1 F.3.8,
/// `1D_FILTR_5-3R`).
///
/// `cas` is the parity of the subband's origin.
///
/// The interleaved buffer `buf` has either LL at even / HL at odd
/// (when `cas == 0`) or HL at even / LL at odd (when `cas == 1`).
/// `sn` is the count of LL samples, `dn` the count of HL samples;
/// `sn + dn == buf.len()`.
///
/// With `cas == 0`, the common path, even indices carry LL and odd carry HL,
/// so the lift undoes the spec's update on LL then its predict on HL.
///
/// With `cas == 1`, at a multi-tile edge or an odd tile origin, even indices
/// carry HL and odd carry LL, so the same pair of steps runs on the opposite
/// parity, with boundary clamps that honour the swapped counts.
pub fn inverse_1d_53_cas(buf: &mut [i32], cas: u32) {
    let n = buf.len();
    if n < 2 {
        // Single-sample subband (F.3.8: the `i0 == i1 - 1` case). An
        // odd-origin lone sample is a high-pass coefficient and halves;
        // an even-origin one is already the reconstructed value.
        if cas != 0 && n == 1 {
            buf[0] /= 2;
        }
        return;
    }
    // `sn` = number of LL samples = ceil(n / 2) when cas=0,
    //                               floor(n / 2) when cas=1.
    // `dn` = number of HL samples = n - sn.
    let sn: isize;
    let dn: isize;
    if cas == 0 {
        sn = n.div_ceil(2) as isize;
        dn = (n / 2) as isize;
    } else {
        sn = (n / 2) as isize;
        dn = n.div_ceil(2) as isize;
    }

    let s = |a: &[i32], i: isize| a[(i * 2) as usize];
    let d = |a: &[i32], i: isize| a[(1 + i * 2) as usize];
    let clamp_s = |i: isize, limit: isize| -> isize {
        if i < 0 {
            0
        } else if i >= limit {
            limit - 1
        } else {
            i
        }
    };

    if cas == 0 {
        // Undo update on S (=LL). For each LL sample i in [0, sn):
        //   S(i) -= (D_(i-1) + D_(i) + 2) >> 2
        // with D_(i) clamped to [0, dn).
        for i in 0..sn {
            let i_minus_one = clamp_s(i - 1, dn);
            let i_idx = clamp_s(i, dn);
            let dm = d(buf, i_minus_one);
            let dp = d(buf, i_idx);
            let v = &mut buf[(i * 2) as usize];
            *v = low_step_32(*v, dm, dp);
        }
        // Undo predict on D (=HL):
        //   D(i) += (S_(i) + S_(i+1)) >> 1
        for i in 0..dn {
            let i_idx = clamp_s(i, sn);
            let i_plus_one = clamp_s(i + 1, sn);
            let sm = s(buf, i_idx);
            let sp = s(buf, i_plus_one);
            let v = &mut buf[(1 + i * 2) as usize];
            *v = high_step_32(*v, sm, sp);
        }
    } else {
        // cas == 1: S holds HL, D holds LL.
        // Undo update on D (=LL). For each LL sample i in [0, sn):
        //   D(i) -= (SS_(i) + SS_(i+1) + 2) >> 2
        // where SS_ clamps i to [0, dn).
        for i in 0..sn {
            let i_idx = clamp_s(i, dn);
            let i_plus_one = clamp_s(i + 1, dn);
            let sm = s(buf, i_idx);
            let sp = s(buf, i_plus_one);
            let v = &mut buf[(1 + i * 2) as usize];
            *v = low_step_32(*v, sm, sp);
        }
        // Undo predict on S (=HL). For each HL sample i in [0, dn):
        //   S(i) += (DD_(i) + DD_(i-1)) >> 1
        // where DD_ clamps i to [0, sn).
        for i in 0..dn {
            let i_idx = clamp_s(i, sn);
            let i_minus_one = clamp_s(i - 1, sn);
            let dm = d(buf, i_idx);
            let dp = d(buf, i_minus_one);
            let v = &mut buf[(i * 2) as usize];
            *v = high_step_32(*v, dm, dp);
        }
    }
}

/// Back-compat wrapper assuming `cas = 0`.
pub fn inverse_1d_53(buf: &mut [i32]) {
    inverse_1d_53_cas(buf, 0);
}

/// 9-7 irreversible lifting constants (ISO/IEC 15444-1 Table F.4), written
/// as f32 literals so the rounding of every sample is reproducible.
///
/// `TWO_INV_K` is `2/K` rather than the `1/K` the standard's step 1 applies to
/// the high-pass samples. The surplus factor of 2 per high-pass axis is exactly
/// `2^gain` for that subband's Table E-1 gain, 1 for HL and LH and 2 for HH,
/// and the other side cancels it. `synthesis.rs` feeds a subband gain of 0 into
/// dequantization for every detail band instead of the Table E-1 value.
///
/// The two deviations are only correct together. Restoring the Table E-1 gain
/// in the dequantizer requires changing `TWO_INV_K` to `1/K` in the same edit,
/// or every detail band comes out `2^gain` too large. That is why
/// `quant::subband_gain` computes the Table E-1 values and nothing on this
/// path calls it.
const ALPHA: f32 = -1.586_134_3;
const BETA: f32 = -0.052_980_118;
const GAMMA: f32 = 0.882_911_1;
const DELTA: f32 = 0.443_506_87;
const K_GAIN: f32 = 1.230_174_1;
const TWO_INV_K: f32 = 1.625_732_4;

/// In-place 1-D inverse 9-7 irreversible DWT.
///
/// `cas` is the parity offset from Annex B.5, where `cas = 0` means even
/// indices carry L samples and `cas = 1` means odd indices carry L samples.
/// Callers that pre-interleave assuming `cas = 0` can use [`inverse_1d_97`].
pub fn inverse_1d_97_cas(buf: &mut [f32], cas: u32) {
    let n = buf.len() as isize;
    if n < 2 {
        return;
    }
    // When cas == 0 even indices are L, odd are H.
    // When cas == 1 odd indices are L, even are H.
    let (l_start, h_start) = if cas == 0 { (0isize, 1isize) } else { (1isize, 0isize) };

    // Step 1 (F.3.8.2): scale L by K, H by TWO_INV_K. See TWO_INV_K's
    // docs - the surplus factor of 2 is cancelled in dequantization.
    let mut k = l_start;
    while k < n {
        buf[k as usize] *= K_GAIN;
        k += 2;
    }
    let mut k = h_start;
    while k < n {
        buf[k as usize] *= TWO_INV_K;
        k += 2;
    }
    // Step 2: inverse delta lift on L (reads H neighbours).
    let mut k = l_start;
    while k < n {
        let hm = buf[mirror(k - 1, n)];
        let hp = buf[mirror(k + 1, n)];
        buf[k as usize] -= DELTA * (hm + hp);
        k += 2;
    }
    // Step 3: inverse gamma lift on H (reads L neighbours).
    let mut k = h_start;
    while k < n {
        let lm = buf[mirror(k - 1, n)];
        let lp = buf[mirror(k + 1, n)];
        buf[k as usize] -= GAMMA * (lm + lp);
        k += 2;
    }
    // Step 4: inverse beta lift on L.
    let mut k = l_start;
    while k < n {
        let hm = buf[mirror(k - 1, n)];
        let hp = buf[mirror(k + 1, n)];
        buf[k as usize] -= BETA * (hm + hp);
        k += 2;
    }
    // Step 5: inverse alpha lift on H.
    let mut k = h_start;
    while k < n {
        let lm = buf[mirror(k - 1, n)];
        let lp = buf[mirror(k + 1, n)];
        buf[k as usize] -= ALPHA * (lm + lp);
        k += 2;
    }
}

/// Back-compat wrapper assuming `cas = 0`.
pub fn inverse_1d_97(buf: &mut [f32]) {
    inverse_1d_97_cas(buf, 0);
}

/// Interleave two half-length subbands (low-pass `lo` of even indices +
/// high-pass `hi` of odd indices) into one full-length buffer.
///
/// `parity_even_first = true` means the leftmost sample is an L sample, the
/// typical Part-1 default.
pub fn interleave_i32(lo: &[i32], hi: &[i32], parity_even_first: bool) -> Vec<i32> {
    let total = lo.len() + hi.len();
    let mut out = vec![0i32; total];
    if parity_even_first {
        for (i, &v) in lo.iter().enumerate() {
            if 2 * i < total {
                out[2 * i] = v;
            }
        }
        for (i, &v) in hi.iter().enumerate() {
            if 2 * i + 1 < total {
                out[2 * i + 1] = v;
            }
        }
    } else {
        for (i, &v) in hi.iter().enumerate() {
            if 2 * i < total {
                out[2 * i] = v;
            }
        }
        for (i, &v) in lo.iter().enumerate() {
            if 2 * i + 1 < total {
                out[2 * i + 1] = v;
            }
        }
    }
    out
}

pub fn interleave_f32(lo: &[f32], hi: &[f32], parity_even_first: bool) -> Vec<f32> {
    let total = lo.len() + hi.len();
    let mut out = vec![0.0f32; total];
    if parity_even_first {
        for (i, &v) in lo.iter().enumerate() {
            if 2 * i < total {
                out[2 * i] = v;
            }
        }
        for (i, &v) in hi.iter().enumerate() {
            if 2 * i + 1 < total {
                out[2 * i + 1] = v;
            }
        }
    } else {
        for (i, &v) in hi.iter().enumerate() {
            if 2 * i < total {
                out[2 * i] = v;
            }
        }
        for (i, &v) in lo.iter().enumerate() {
            if 2 * i + 1 < total {
                out[2 * i + 1] = v;
            }
        }
    }
    out
}

/// Run the 1-D inverse 5-3 across every row, then every column.
///
/// `data` is a row-major `h x w` grid of interleaved samples. `cas_x`, `cas_y`
/// carry the parity offsets from Annex B.5 so the decoder handles tiles whose
/// reference-grid origin is odd.
pub fn inverse_2d_53(data: &mut [i32], w: usize, h: usize, cas_x: u32, cas_y: u32) {
    // Row pass: contiguous memory, scalar is fine (compiler auto-vec).
    let mut row = vec![0i32; w];
    for y in 0..h {
        row.copy_from_slice(&data[y * w..y * w + w]);
        inverse_1d_53_cas(&mut row, cas_x);
        data[y * w..y * w + w].copy_from_slice(&row);
    }
    // Column pass: 8 adjacent columns per stripe via i32x8 when the
    // stripe is tall enough; scalar for the tail (w % 8) and for
    // single-row grids where inverse_1d_53_cas has its own n==1
    // divide-by-2 case.
    let stripe_count = if h >= 2 { w / 8 } else { 0 };
    for s in 0..stripe_count {
        inverse_col_stripe_53(data, w, h, s * 8, cas_y);
    }
    let tail_start = stripe_count * 8;
    if tail_start < w {
        let mut col = vec![0i32; h];
        for x in tail_start..w {
            for y in 0..h {
                col[y] = data[y * w + x];
            }
            inverse_1d_53_cas(&mut col, cas_y);
            for y in 0..h {
                data[y * w + x] = col[y];
            }
        }
    }
}

/// 8-column-wide 1-D inverse 5-3 along the `y` axis.
///
/// Mirrors the logic of `inverse_1d_53_cas` but broadcasts across 8 columns of
/// the 2-D grid. Boundary handling uses the same `clamp` rule as the scalar
/// path, being the Annex F.3.5 whole-sample clamp rather than mirror
/// reflection, since 5-3 clamps and 9-7 mirrors.
#[multiversion::multiversion(targets(
    "x86_64+avx2",
    "x86_64+sse2",
    "aarch64+neon"
))]
fn inverse_col_stripe_53(data: &mut [i32], w: usize, h: usize, x_base: usize, cas: u32) {
    use wide::i32x8;

    let n = h;
    if n < 2 {
        if cas != 0 && n == 1 {
            // Divide the single row by 2 across the stripe.
            let p = x_base;
            let v = load8_i32(data, p) >> 1;
            store8_i32(data, p, v);
        }
        return;
    }
    let (sn, dn) = if cas == 0 {
        (n.div_ceil(2), n / 2)
    } else {
        (n / 2, n.div_ceil(2))
    };

    let clamp_u = |i: isize, limit: usize| -> usize {
        if i < 0 {
            0
        } else if (i as usize) >= limit {
            limit - 1
        } else {
            i as usize
        }
    };
    let two_v = i32x8::splat(2);
    let row_base = |y: usize| y * w + x_base;

    if cas == 0 {
        // Undo update on S (even rows): S[i] -= (D[i-1] + D[i] + 2) >> 2
        for i in 0..sn {
            let i_m = clamp_u(i as isize - 1, dn);
            let i_p = clamp_u(i as isize, dn);
            let dm = load8_i32(data, row_base(1 + 2 * i_m));
            let dp = load8_i32(data, row_base(1 + 2 * i_p));
            let s_row = 2 * i;
            let s = load8_i32(data, row_base(s_row));
            store8_i32(data, row_base(s_row), s - ((dm + dp + two_v) >> 2));
        }
        // Undo predict on D (odd rows): D[i] += (S[i] + S[i+1]) >> 1
        for i in 0..dn {
            let i_p = clamp_u(i as isize, sn);
            let i_pp1 = clamp_u((i + 1) as isize, sn);
            let sm = load8_i32(data, row_base(2 * i_p));
            let sp = load8_i32(data, row_base(2 * i_pp1));
            let d_row = 1 + 2 * i;
            let d = load8_i32(data, row_base(d_row));
            store8_i32(data, row_base(d_row), d + ((sm + sp) >> 1));
        }
    } else {
        // cas == 1: S holds HL (even), D holds LL (odd).
        for i in 0..sn {
            let i_p = clamp_u(i as isize, dn);
            let i_pp1 = clamp_u((i + 1) as isize, dn);
            let sm = load8_i32(data, row_base(2 * i_p));
            let sp = load8_i32(data, row_base(2 * i_pp1));
            let d_row = 1 + 2 * i;
            let d = load8_i32(data, row_base(d_row));
            store8_i32(data, row_base(d_row), d - ((sm + sp + two_v) >> 2));
        }
        for i in 0..dn {
            let i_p = clamp_u(i as isize, sn);
            let i_m = clamp_u(i as isize - 1, sn);
            let dm = load8_i32(data, row_base(1 + 2 * i_p));
            let dp = load8_i32(data, row_base(1 + 2 * i_m));
            let s_row = 2 * i;
            let s = load8_i32(data, row_base(s_row));
            store8_i32(data, row_base(s_row), s + ((dm + dp) >> 1));
        }
    }
}

#[inline]
fn load8_i32(data: &[i32], pos: usize) -> wide::i32x8 {
    let mut a = [0i32; 8];
    a.copy_from_slice(&data[pos..pos + 8]);
    wide::i32x8::new(a)
}

#[inline]
fn store8_i32(data: &mut [i32], pos: usize, v: wide::i32x8) {
    let a = v.to_array();
    data[pos..pos + 8].copy_from_slice(&a);
}

pub fn inverse_2d_97(data: &mut [f32], w: usize, h: usize, cas_x: u32, cas_y: u32) {
    // Row pass: each row is contiguous so scalar is fine.
    let mut row = vec![0.0f32; w];
    for y in 0..h {
        row.copy_from_slice(&data[y * w..y * w + w]);
        inverse_1d_97_cas(&mut row, cas_x);
        data[y * w..y * w + w].copy_from_slice(&row);
    }
    // Column pass: scalar columns are strided by `w`, which makes the
    // lifting bandwidth-starved. Process 8 adjacent columns per pass
    // using f32x8 so each load brings in a contiguous 32-byte chunk
    // that holds one sample from each of 8 parallel 1-D transforms.
    if h >= 2 {
        let stripe_count = w / 8;
        for s in 0..stripe_count {
            inverse_col_stripe_97(data, w, h, s * 8, cas_y);
        }
        // Tail columns go through the scalar 1-D path.
        let tail_start = stripe_count * 8;
        if tail_start < w {
            let mut col = vec![0.0f32; h];
            for x in tail_start..w {
                for y in 0..h {
                    col[y] = data[y * w + x];
                }
                inverse_1d_97_cas(&mut col, cas_y);
                for y in 0..h {
                    data[y * w + x] = col[y];
                }
            }
        }
    } else {
        // h < 2 is a no-op for the column pass.
    }
}

/// Apply the inverse 9-7 DWT along the `y` axis for 8 adjacent columns at once.
///
/// Processes the sub-region `data[:, x_base..x_base+8]` of a row-major `h x w`
/// grid. `cas` is the column parity from Annex B.5.
///
/// Compiled via `multiversion` into one specialization per target-
/// feature set in `targets(...)`; the runtime dispatcher picks the best
/// match on first call and caches the function pointer. A `wide::f32x8` lowers
/// four ways.
///
/// - One `vmulps`/`vsubps` per op on x86_64 with AVX.
/// - Two `mulps`/`subps` on x86_64 baseline (SSE2), still a 2x win over scalar
///   because latencies pipeline.
/// - Two NEON `fmul`/`fsub` quads on aarch64.
/// - A scalar loop elsewhere.
#[multiversion::multiversion(targets(
    "x86_64+avx2+fma",
    "x86_64+avx",
    "x86_64+sse2",
    "aarch64+neon"
))]
fn inverse_col_stripe_97(data: &mut [f32], w: usize, h: usize, x_base: usize, cas: u32) {
    use wide::f32x8;

    let n = h as isize;
    if n < 2 {
        return;
    }
    let (l_start, h_start) = if cas == 0 {
        (0isize, 1isize)
    } else {
        (1isize, 0isize)
    };

    let k_gain = f32x8::splat(K_GAIN);
    let two_inv_k = f32x8::splat(TWO_INV_K);
    let alpha = f32x8::splat(ALPHA);
    let beta = f32x8::splat(BETA);
    let gamma = f32x8::splat(GAMMA);
    let delta = f32x8::splat(DELTA);

    let row_base = |y: isize| y as usize * w + x_base;

    // Step 1 (F.3.8.2): scale L by K, H by TWO_INV_K. See TWO_INV_K's
    // docs - the surplus factor of 2 is cancelled in dequantization.
    let mut k = l_start;
    while k < n {
        let p = row_base(k);
        let v = load8(data, p) * k_gain;
        store8(data, p, v);
        k += 2;
    }
    let mut k = h_start;
    while k < n {
        let p = row_base(k);
        let v = load8(data, p) * two_inv_k;
        store8(data, p, v);
        k += 2;
    }
    // Step 2: inverse delta on L, reads H neighbours at k-1, k+1.
    let mut k = l_start;
    while k < n {
        let hm = load8(data, row_base(mirror(k - 1, n) as isize));
        let hp = load8(data, row_base(mirror(k + 1, n) as isize));
        let p = row_base(k);
        let v = load8(data, p) - delta * (hm + hp);
        store8(data, p, v);
        k += 2;
    }
    // Step 3: inverse gamma on H, reads L neighbours.
    let mut k = h_start;
    while k < n {
        let lm = load8(data, row_base(mirror(k - 1, n) as isize));
        let lp = load8(data, row_base(mirror(k + 1, n) as isize));
        let p = row_base(k);
        let v = load8(data, p) - gamma * (lm + lp);
        store8(data, p, v);
        k += 2;
    }
    // Step 4: inverse beta on L.
    let mut k = l_start;
    while k < n {
        let hm = load8(data, row_base(mirror(k - 1, n) as isize));
        let hp = load8(data, row_base(mirror(k + 1, n) as isize));
        let p = row_base(k);
        let v = load8(data, p) - beta * (hm + hp);
        store8(data, p, v);
        k += 2;
    }
    // Step 5: inverse alpha on H.
    let mut k = h_start;
    while k < n {
        let lm = load8(data, row_base(mirror(k - 1, n) as isize));
        let lp = load8(data, row_base(mirror(k + 1, n) as isize));
        let p = row_base(k);
        let v = load8(data, p) - alpha * (lm + lp);
        store8(data, p, v);
        k += 2;
    }
}

#[inline]
fn load8(data: &[f32], pos: usize) -> wide::f32x8 {
    let mut a = [0.0f32; 8];
    a.copy_from_slice(&data[pos..pos + 8]);
    wide::f32x8::new(a)
}

#[inline]
fn store8(data: &mut [f32], pos: usize, v: wide::f32x8) {
    let a = v.to_array();
    data[pos..pos + 8].copy_from_slice(&a);
}

/// Number of low-pass samples along an axis of `n` samples whose origin has
/// parity `parity` (Annex B.5).
pub fn low_count(n: usize, parity: usize) -> usize {
    if parity == 0 { n.div_ceil(2) } else { n / 2 }
}

/// The four subbands of one decomposition level, each row-major.
///
/// For a `w x h` level with origin parities `px` and `py`, `LL` is
/// `lw x lh`, `HL` is `(w - lw) x lh`, `LH` is `lw x (h - lh)` and `HH` is
/// `(w - lw) x (h - lh)`, where `lw = low_count(w, px)` and
/// `lh = low_count(h, py)`.
pub struct Subbands<'a, T> {
    pub ll: &'a [T],
    pub hl: &'a [T],
    pub lh: &'a [T],
    pub hh: &'a [T],
}

impl<T> Subbands<'_, T> {
    /// Whether the four subbands have the sizes a `w x h` level with origin
    /// parities `px` and `py` gives them.
    fn fit(&self, w: usize, h: usize, px: usize, py: usize) -> bool {
        let (lw, lh) = (low_count(w, px), low_count(h, py));
        let (hw, hh) = (w - lw, h - lh);
        self.ll.len() == lw * lh
            && self.hl.len() == hw * lh
            && self.lh.len() == lw * hh
            && self.hh.len() == hw * hh
    }

    /// Copy row `y` of the level's low-pass and high-pass halves into `lo`
    /// and `hi`.
    fn row_halves(&self, y: usize, py: usize, lo: &mut [T], hi: &mut [T])
    where
        T: Copy,
    {
        // Row `y` is a low-pass row when its parity matches the origin's.
        let (i, lw, hw) = (y / 2, lo.len(), hi.len());
        let (l, r) = if y & 1 == py { (self.ll, self.hl) } else { (self.lh, self.hh) };
        lo.copy_from_slice(&l[i * lw..(i + 1) * lw]);
        hi.copy_from_slice(&r[i * hw..(i + 1) * hw]);
    }
}

/// The subbands of a 9-7 level.
pub type Subbands97<'a> = Subbands<'a, f32>;

/// One level of the inverse 9-7 transform, built from its four subbands.
///
/// Rows are lifted on their low-pass and high-pass halves as the subbands
/// hold them, and the column pass trails the row pass by one row per lifting
/// step, so the level is one sweep over a few rows at a time. Every sample
/// goes through the same operations, in the same order, as [`inverse_2d_97`]
/// over the interleaved grid, so the two agree bit for bit. `None` when the
/// subbands do not have the sizes [`Subbands97`] gives.
#[multiversion::multiversion(targets("x86_64+avx2"))]
pub fn inverse_level_97(bands: &Subbands97, w: usize, h: usize, px: usize, py: usize) -> Option<Vec<f32>> {
    if !bands.fit(w, h, px, py) {
        return None;
    }
    // Every row is written whole before the vertical steps read it.
    let mut out = crate::recycle::overwritten(w * h);
    if out.is_empty() {
        return Some(out);
    }
    let lw = low_count(w, px);
    let (mut lo, mut hi) = (vec![0.0f32; lw], vec![0.0f32; w - lw]);
    for t in 0..h + 4 {
        if t < h {
            bands.row_halves(t, py, &mut lo, &mut hi);
            let v_gain = if h >= 2 {
                Some(if t & 1 == py { K_GAIN } else { TWO_INV_K })
            } else {
                None
            };
            row_97(&mut lo, &mut hi, px, &mut out[t * w..(t + 1) * w], v_gain);
        }
        if h >= 2 {
            vertical_steps_97(&mut out, w, h, t, py);
        }
    }
    Some(out)
}

/// [`inverse_level_97`] taking raw `i32` detail subbands (`hl`, `lh`, `hh`)
/// and their quantisation scales `[s_hl, s_lh, s_hh]`, fusing dequantisation
/// into the row-half loads without allocating intermediate `Vec<f32>` detail
/// buffers. Every floating-point operation executes in the same order as
/// dequantising first, so output is bit-for-bit identical.
#[allow(clippy::too_many_arguments)]
#[multiversion::multiversion(targets("x86_64+avx2"))]
pub(crate) fn inverse_level_97_dequant(
    ll: &[f32],
    hl: &[i32],
    lh: &[i32],
    hh: &[i32],
    scales: [f32; 3],
    w: usize,
    h: usize,
    px: usize,
    py: usize,
) -> Option<Vec<f32>> {
    let (lw, lh_rows) = (low_count(w, px), low_count(h, py));
    let (hw, hh_rows) = (w - lw, h - lh_rows);
    if ll.len() != lw * lh_rows
        || hl.len() != hw * lh_rows
        || lh.len() != lw * hh_rows
        || hh.len() != hw * hh_rows
    {
        return None;
    }
    let mut out = crate::recycle::overwritten(w * h);
    if out.is_empty() {
        return Some(out);
    }
    let [s_hl, s_lh, s_hh] = scales;
    let (mut lo, mut hi) = (vec![0.0f32; lw], vec![0.0f32; hw]);
    // A row of two samples or more takes its high-pass gain as it is filled,
    // the same product the row's own pass would make.
    let lifts = w >= 2;
    let hi_gain = if lifts { TWO_INV_K } else { 1.0 };
    for t in 0..h + 4 {
        if t < h {
            let i = t / 2;
            if t & 1 == py {
                lo.copy_from_slice(&ll[i * lw..(i + 1) * lw]);
                for (d, &c) in hi.iter_mut().zip(&hl[i * hw..(i + 1) * hw]) {
                    *d = c as f32 * s_hl * hi_gain;
                }
            } else {
                for (d, &c) in lo.iter_mut().zip(&lh[i * lw..(i + 1) * lw]) {
                    *d = c as f32 * s_lh;
                }
                for (d, &c) in hi.iter_mut().zip(&hh[i * hw..(i + 1) * hw]) {
                    *d = c as f32 * s_hh * hi_gain;
                }
            }
            let v_gain = if h >= 2 {
                Some(if t & 1 == py { K_GAIN } else { TWO_INV_K })
            } else {
                None
            };
            let row = &mut out[t * w..(t + 1) * w];
            if lifts {
                lift_row_97(&mut lo, &mut hi, px, row, v_gain);
            } else {
                row_97(&mut lo, &mut hi, px, row, v_gain);
            }
        }
        if h >= 2 {
            vertical_steps_97(&mut out, w, h, t, py);
        }
    }
    Some(out)
}

/// One level of the inverse 5-3 transform, built from its four subbands the
/// way [`inverse_level_97`] builds a 9-7 level, and equal to
/// [`inverse_2d_53`] over the interleaved grid. `None` when the subbands do
/// not fit the level.
pub fn inverse_level_53(bands: &Subbands<i32>, w: usize, h: usize, px: usize, py: usize) -> Option<Vec<i32>> {
    if !bands.fit(w, h, px, py) {
        return None;
    }
    // Every row is written whole before the vertical steps read it.
    let mut out = crate::recycle::overwritten(w * h);
    let fits = inverse_level_53_into([bands.ll, bands.hl, bands.lh, bands.hh], w, h, px, py, &mut out);
    debug_assert!(fits);
    Some(out)
}

/// [`inverse_level_53`] from the subbands `[ll, hl, lh, hh]` into `out`, which
/// holds the `w x h` level row-major. Every sample of `out` is written, so its
/// contents on entry do not matter. `false`, with `out` untouched, when the
/// subbands do not have the sizes [`Subbands`] gives or `out` is not `w * h`
/// long.
pub fn inverse_level_53_into(
    bands: [&[i32]; 4],
    w: usize,
    h: usize,
    px: usize,
    py: usize,
    out: &mut [i32],
) -> bool {
    let [ll, hl, lh, hh] = bands;
    let bands = Subbands { ll, hl, lh, hh };
    if !bands.fit(w, h, px, py) || out.len() != w * h {
        return false;
    }
    level_53(w, h, px, py, out, |y, lo, hi| bands.row_halves(y, py, lo, hi));
    true
}

/// One level of the inverse 5-3 transform into `out`, the `w x h` level
/// row-major, with the subbands handed over a row at a time.
///
/// `halves(y, lo, hi)` fills the low-pass and high-pass halves of row `y`,
/// which [`Subbands`] would take from row `y / 2` of `LL` and `HL` when `y`
/// has the parity `py` of the level's origin, and of `LH` and `HH` otherwise.
/// `lo` holds [`low_count`]`(w, px)` samples and `hi` the rest. Each row is
/// asked for once, in order, so the caller needs no plane per subband. Every
/// sample of `out` is written. `false`, with `out` untouched, when `out` is
/// not `w * h` long.
pub fn inverse_level_53_rows(
    w: usize,
    h: usize,
    px: usize,
    py: usize,
    out: &mut [i32],
    halves: &mut crate::RowHalves<'_>,
) -> bool {
    if out.len() != w * h {
        return false;
    }
    level_53(w, h, px, py, out, halves);
    true
}

fn level_53(w: usize, h: usize, px: usize, py: usize, out: &mut [i32], mut halves: impl FnMut(usize, &mut [i32], &mut [i32])) {
    if out.is_empty() {
        return;
    }
    let lw = low_count(w, px);
    let (mut lo, mut hi) = (vec![0i32; lw], vec![0i32; w - lw]);
    for t in 0..h + 2 {
        if t < h {
            halves(t, &mut lo, &mut hi);
            row_53(&mut lo, &mut hi, px, &mut out[t * w..(t + 1) * w]);
        }
        if h >= 2 {
            vertical_steps_53(out, w, h, t, py);
        } else if t == 0 && py != 0 {
            // A single row with an odd origin is high-pass and halves, as a
            // one-sample column does in the 1-D transform.
            out[..w].iter_mut().for_each(|v| *v /= 2);
        }
    }
}

/// The low-pass lifting step of the 5-3 transform. A damaged stream may hold any samples, so it wraps, as the vector
/// steps do.
#[inline(always)]
pub(crate) fn low_step_32(v: i32, p: i32, q: i32) -> i32 {
    v.wrapping_sub(p.wrapping_add(q).wrapping_add(2) >> 2)
}

/// The high-pass lifting step of the 5-3 transform, wrapping as [`low_step_32`] does.
#[inline(always)]
pub(crate) fn high_step_32(v: i32, p: i32, q: i32) -> i32 {
    v.wrapping_add(p.wrapping_add(q) >> 1)
}

/// Borrow row `k` mutably together with its mirrored neighbours `up` and
/// `down` (`k - 1` and `k + 1` mirrored into `0..n`, with `n >= 2`).
#[inline(always)]
fn split_row_and_neighbours<T>(
    out: &mut [T],
    w: usize,
    n: usize,
    k: usize,
) -> (&mut [T], &[T], &[T]) {
    if k == 0 {
        let (row0, rest) = out.split_at_mut(w);
        let r1 = &rest[..w];
        (row0, r1, r1)
    } else if k + 1 == n {
        let (head, row_last) = out.split_at_mut(k * w);
        let prev = &head[(k - 1) * w..k * w];
        (row_last, prev, prev)
    } else {
        let (head, tail) = out.split_at_mut(k * w);
        let (row_k, rest) = tail.split_at_mut(w);
        (&mut row_k[..w], &head[(k - 1) * w..k * w], &rest[..w])
    }
}

/// The column-pass steps of the 5-3 transform that row `t` makes ready, being
/// the update of low-pass row `t - 1` and then the predict of high-pass row
/// `t - 2`.
fn vertical_steps_53(out: &mut [i32], w: usize, n: usize, t: usize, py: usize) {
    let low = |k: usize| k & 1 == py;
    for s in [1, 2] {
        let Some(k) = t.checked_sub(s).filter(|&k| k < n) else { continue };
        if low(k) != (s == 1) {
            continue;
        }
        let (row, ra, rb) = split_row_and_neighbours(out, w, n, k);
        // Wrapping, as the column pass over 8-lane vectors always was.
        if s == 1 {
            for ((v, &p), &q) in row.iter_mut().zip(ra).zip(rb) {
                *v = v.wrapping_sub(p.wrapping_add(q).wrapping_add(2) >> 2);
            }
        } else {
            for ((v, &p), &q) in row.iter_mut().zip(ra).zip(rb) {
                *v = v.wrapping_add(p.wrapping_add(q) >> 1);
            }
        }
    }
}

/// The inverse 5-3 lifting of one row from its halves, written interleaved
/// into `out`; `cas` is the row origin's parity, as in [`row_97`].
pub(crate) fn row_53(lo: &mut [i32], hi: &mut [i32], cas: usize, out: &mut [i32]) {
    if lo.len() + hi.len() < 2 {
        // A lone high-pass sample halves; a lone low-pass one is the value.
        if let Some(&v) = lo.first() {
            out[0] = v;
        } else if let Some(&v) = hi.first() {
            out[0] = v / 2;
        }
        return;
    }
    let low_back = cas == 0;
    pair_halves(lo, hi, low_back, |v, p, q| *v = low_step_32(*v, p, q));
    pair_halves(hi, lo, !low_back, |v, p, q| *v = high_step_32(*v, p, q));
    let (even, odd) = if cas == 0 { (&*lo, &*hi) } else { (&*hi, &*lo) };
    let (pairs, rest) = out.as_chunks_mut::<2>();
    for (pair, (&e, &o)) in pairs.iter_mut().zip(even.iter().zip(odd)) {
        *pair = [e, o];
    }
    if let [last] = rest {
        *last = even[even.len() - 1];
    }
}

/// `step(x[i], y[j], y[j + 1])` for every `i`, with `j` as in [`lift_half`].
fn pair_halves(x: &mut [i32], y: &[i32], back: bool, step: impl Fn(&mut i32, i32, i32)) {
    let (nx, ny) = (x.len(), y.len());
    if nx == 0 || ny == 0 {
        return;
    }
    let shift = back as usize;
    let inner = (ny - 1 + shift).min(nx);
    if back {
        step(&mut x[0], y[0], y[0]);
    }
    let span = inner.saturating_sub(shift);
    for ((v, &p), &q) in x[shift..shift + span].iter_mut().zip(&y[..span]).zip(&y[1..span + 1]) {
        step(v, p, q);
    }
    for i in inner.max(shift)..nx {
        let j = (i - shift).min(ny - 1);
        let k = (i - shift + 1).min(ny - 1);
        step(&mut x[i], y[j], y[k]);
    }
}

/// The column-pass steps that row `t` of the row pass makes ready, being
/// lifting step `s` (2 to 5) on row `t - s + 1`. Step 1 (vertical gain) was
/// already fused into [`row_97`].
fn vertical_steps_97(out: &mut [f32], w: usize, n: usize, t: usize, py: usize) {
    let low = |k: usize| k & 1 == py;
    for (s, c) in [(2, DELTA), (3, GAMMA), (4, BETA), (5, ALPHA)] {
        let Some(k) = t.checked_sub(s - 1).filter(|&k| k < n) else { continue };
        // Steps 2 and 4 lift low-pass rows, steps 3 and 5 high-pass rows.
        if low(k) == (s % 2 == 0) {
            let (row, ra, rb) = split_row_and_neighbours(out, w, n, k);
            for ((v, &p), &q) in row.iter_mut().zip(ra).zip(rb) {
                *v -= c * (p + q);
            }
        }
    }
}

/// The inverse 9-7 lifting of one row from its low-pass and high-pass halves,
/// written interleaved into `out` (optionally scaled by `v_gain` for the
/// vertical step-1 gain); `cas` is the row origin's parity.
///
/// [`inverse_1d_97_cas`] on the interleaved row reads a neighbour at `k - 1`
/// and `k + 1`; on the halves that is index `i - 1` and `i` or `i` and
/// `i + 1` of the other half, depending on the parity, and the whole-sample
/// mirror at either end becomes the half's own end sample.
fn row_97(lo: &mut [f32], hi: &mut [f32], cas: usize, out: &mut [f32], v_gain: Option<f32>) {
    if lo.len() + hi.len() < 2 {
        // A single sample passes through unscaled horizontally, then takes any
        // vertical gain.
        if let Some(&v) = lo.first().or(hi.first()) {
            out[0] = match v_gain {
                Some(g) => v * g,
                None => v,
            };
        }
        return;
    }
    lo.iter_mut().for_each(|v| *v *= K_GAIN);
    hi.iter_mut().for_each(|v| *v *= TWO_INV_K);
    // With `cas == 0` a low-pass sample sits between high-pass samples
    // `i - 1` and `i`, and a high-pass sample between low-pass `i` and
    // `i + 1`; `cas == 1` swaps the two.
    let low_back = cas == 0;
    lift_half(lo, hi, DELTA, low_back);
    lift_half(hi, lo, GAMMA, !low_back);
    lift_half(lo, hi, BETA, low_back);
    lift_half(hi, lo, ALPHA, !low_back);
    let (even, odd) = if cas == 0 { (&*lo, &*hi) } else { (&*hi, &*lo) };
    let (pairs, rest) = out.as_chunks_mut::<2>();
    if let Some(g) = v_gain {
        for (pair, (&e, &o)) in pairs.iter_mut().zip(even.iter().zip(odd)) {
            *pair = [e * g, o * g];
        }
        if let [last] = rest {
            *last = even[even.len() - 1] * g;
        }
    } else {
        for (pair, (&e, &o)) in pairs.iter_mut().zip(even.iter().zip(odd)) {
            *pair = [e, o];
        }
        if let [last] = rest {
            *last = even[even.len() - 1];
        }
    }
}

/// [`row_97`] for a row of two samples or more whose high-pass half has its
/// gain already: the low-pass gain is taken in the first lifting step and the
/// last step writes the interleaved row, each sample through the same
/// operations as [`row_97`] gives it.
fn lift_row_97(lo: &mut [f32], hi: &mut [f32], cas: usize, out: &mut [f32], v_gain: Option<f32>) {
    let low_back = cas == 0;
    lift_half_scaled(lo, hi, DELTA, low_back, K_GAIN);
    lift_half(hi, lo, GAMMA, !low_back);
    lift_half(lo, hi, BETA, low_back);
    lift_half_out(hi, lo, ALPHA, !low_back, cas == 1, out, v_gain.unwrap_or(1.0), v_gain.is_some());
}

/// [`lift_half`] on `x` scaled by `g` first: `x[i] = x[i] * g - c * (y[j] +
/// y[j + 1])`.
fn lift_half_scaled(x: &mut [f32], y: &[f32], c: f32, back: bool, g: f32) {
    let (nx, ny) = (x.len(), y.len());
    if nx == 0 || ny == 0 {
        x.iter_mut().for_each(|v| *v *= g);
        return;
    }
    let shift = back as usize;
    let inner = (ny - 1 + shift).min(nx);
    if back {
        x[0] = x[0] * g - c * (y[0] + y[0]);
    }
    let span = inner.saturating_sub(shift);
    for ((v, &p), &q) in x[shift..shift + span].iter_mut().zip(&y[..span]).zip(&y[1..span + 1]) {
        *v = *v * g - c * (p + q);
    }
    for i in inner.max(shift)..nx {
        let j = (i - shift).min(ny - 1);
        let k = (i - shift + 1).min(ny - 1);
        x[i] = x[i] * g - c * (y[j] + y[k]);
    }
}

/// The last lifting step, [`lift_half`] on `x` from `y`, written with `y`
/// interleaved into `out` instead of back into `x`: `x` at the even places when
/// `x_even`, else the odd, every sample times `g` when `scale`.
#[allow(clippy::too_many_arguments)]
fn lift_half_out(x: &[f32], y: &[f32], c: f32, back: bool, x_even: bool, out: &mut [f32], g: f32, scale: bool) {
    let (nx, ny) = (x.len(), y.len());
    let sc = |v: f32| if scale { v * g } else { v };
    // Place of `x[i]` and of `y[i]` in pair `i` of the row.
    let (xo, yo) = if x_even { (0, 1) } else { (1, 0) };
    let shift = back as usize;
    // Samples `shift..inner` of `x` have both neighbours inside `y`.
    let inner = if ny == 0 { 0 } else { (ny - 1 + shift).min(nx) };
    let span = inner.saturating_sub(shift);
    let (pairs, _) = out.as_chunks_mut::<2>();
    let body = pairs[shift..shift + span]
        .iter_mut()
        .zip(x[shift..shift + span].iter().zip(&y[shift..shift + span]))
        .zip(y[..span].iter().zip(&y[1..span + 1]));
    // A loop for each fixed layout, so that each vectorises.
    match (x_even, scale) {
        (true, true) => body.for_each(|((pair, (&v, &own)), (&p, &q))| *pair = [(v - c * (p + q)) * g, own * g]),
        (true, false) => body.for_each(|((pair, (&v, &own)), (&p, &q))| *pair = [v - c * (p + q), own]),
        (false, true) => body.for_each(|((pair, (&v, &own)), (&p, &q))| *pair = [own * g, (v - c * (p + q)) * g]),
        (false, false) => body.for_each(|((pair, (&v, &own)), (&p, &q))| *pair = [own, v - c * (p + q)]),
    }
    let lifted = |i: usize| {
        if ny == 0 {
            x[i]
        } else if back && i == 0 {
            x[0] - c * (y[0] + y[0])
        } else {
            let j = (i - shift).min(ny - 1);
            let k = (i - shift + 1).min(ny - 1);
            x[i] - c * (y[j] + y[k])
        }
    };
    for i in (0..shift.min(nx.max(ny))).chain(shift + span..nx.max(ny)) {
        if i < nx {
            out[2 * i + xo] = sc(lifted(i));
        }
        if i < ny {
            out[2 * i + yo] = sc(y[i]);
        }
    }
}

/// `x[i] -= c * (y[j] + y[j + 1])` for every `i`, with `j = i - 1` when `back`
/// and `j = i` otherwise, and an index past either end of `y` taken as the
/// end sample.
fn lift_half(x: &mut [f32], y: &[f32], c: f32, back: bool) {
    let (nx, ny) = (x.len(), y.len());
    if nx == 0 || ny == 0 {
        return;
    }
    let shift = back as usize;
    // Samples `shift..inner` have both neighbours inside `y`.
    let inner = (ny - 1 + shift).min(nx);
    if back {
        x[0] -= c * (y[0] + y[0]);
    }
    let span = inner.saturating_sub(shift);
    for ((v, &p), &q) in x[shift..shift + span].iter_mut().zip(&y[..span]).zip(&y[1..span + 1]) {
        *v -= c * (p + q);
    }
    for i in inner.max(shift)..nx {
        let j = (i - shift).min(ny - 1);
        let k = (i - shift + 1).min(ny - 1);
        x[i] -= c * (y[j] + y[k]);
    }
}

#[cfg(test)]
mod tests;
}
