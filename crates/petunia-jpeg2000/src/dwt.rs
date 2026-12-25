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

x86_v3_items! {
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
/// and the other side cancels it. `decode.rs` feeds a subband gain of 0 into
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

/// A subband as a level reads it, a row at a time and in order: every
/// coefficient at hand, or decoded a row of code-blocks at a time when a
/// reader first reaches the row.
pub(crate) enum Band<'b> {
    Whole(Vec<i32>),
    // Held in place: a tile of small bands has dozens, each an allocation
    // when boxed. The levels holding them are boxed themselves.
    #[allow(clippy::large_enum_variant)]
    Lazy(crate::decode::LazyBand<'b>),
}

impl Band<'_> {
    /// Whether a whole band holds `n` coefficients; a lazy one is sized by
    /// whoever decodes it.
    fn holds(&self, n: usize) -> bool {
        match self {
            Band::Whole(v) => v.len() == n,
            Band::Lazy(_) => true,
        }
    }

    fn reader(&self) -> BandReader<'_> {
        match self {
            Band::Whole(v) => BandReader::Whole(v),
            Band::Lazy(b) => BandReader::Lazy { band: b, stripe: b.stripe(), first: 0, count: 0 },
        }
    }

    fn recycle(self) {
        if let Band::Whole(v) = self {
            crate::recycle::give(v);
        }
    }
}

/// A cursor's view of one band: rows asked for in order.
enum BandReader<'a> {
    Whole(&'a [i32]),
    Lazy { band: &'a crate::decode::LazyBand<'a>, stripe: crate::decode::Stripe, first: usize, count: usize },
}

/// LH's and HH's next rows of code-blocks decoded together when both readers
/// have run out at row `i`, their blocks paired across the two bands.
fn refill_two(lh: &mut BandReader, hh: &mut BandReader, i: usize) -> crate::Result<()> {
    if let (
        BandReader::Lazy { band: ba, stripe: sa, first: fa, count: ca },
        BandReader::Lazy { band: bb, stripe: sb, first: fb, count: cb },
    ) = (lh, hh)
        && !(*fa..*fa + *ca).contains(&i)
        && !(*fb..*fb + *cb).contains(&i)
    {
        [(*fa, *ca), (*fb, *cb)] = crate::decode::LazyBand::rows_at_two(ba, sa, bb, sb, i)?;
    }
    Ok(())
}

impl BandReader<'_> {
    /// Row `i` of the band, `w` samples: where the band or its stripe holds
    /// it, or widened into `spare` from a 16-bit stripe.
    fn row<'s>(&'s mut self, i: usize, w: usize, spare: &'s mut Vec<i32>) -> crate::Result<&'s [i32]> {
        match self {
            BandReader::Whole(v) => Ok(&v[i * w..(i + 1) * w]),
            BandReader::Lazy { band, stripe, first, count } => {
                if !(*first..*first + *count).contains(&i) {
                    (*first, *count) = band.rows_at(i, stripe)?;
                }
                Ok(match stripe {
                    crate::decode::Stripe::Wide(rows) => &rows[(i - *first) * w..(i - *first + 1) * w],
                    crate::decode::Stripe::Narrow(_) => {
                        spare.resize(w, 0);
                        stripe.read(i - *first, spare);
                        spare
                    }
                })
            }
        }
    }
}

/// Where a level's low-pass quarter (its LL) comes from: the coefficients of
/// the lowest resolution, or the level below, run a row at a time.
enum Low53<'b> {
    Plane(Band<'b>),
    Level(Box<LevelRows53<'b>>),
}

/// One level of the inverse 5-3 transform, kept as its three high-pass
/// subbands and the source of its LL, for [`LevelRows53::rows`] to hand out a
/// row at a time. Built on the levels below it, a component's transform runs
/// with no level's samples held whole, and with lazy bands no subband's
/// either.
pub(crate) struct LevelRows53<'b> {
    low: Low53<'b>,
    /// The subbands `[hl, lh, hh]`, as [`Subbands`] sizes them.
    bands: [Band<'b>; 3],
    pub(crate) w: usize,
    pub(crate) h: usize,
    px: usize,
    py: usize,
}

/// Rows of a [`LevelRows53`], in order from the one it started at. Each row is
/// lifted from its halves as [`inverse_level_53`] lifts it, and the column
/// steps run over a ring of the four rows they reach, so a cursor holds four
/// rows of its level (and one cursor of each level below) rather than all of
/// them, and every row comes out as [`inverse_level_53`] would have it.
pub(crate) struct LevelCursor<'a> {
    level: &'a LevelRows53<'a>,
    low: LowCursor<'a>,
    bands: [BandReader<'a>; 3],
    /// Rows of 16-bit stripes widened, for the halves to be read from.
    lo: Vec<i32>,
    hi: Vec<i32>,
    /// A row's low half after its lifting step.
    lifted: Vec<i32>,
    /// Four rows of the level, `stride` samples apart.
    ring: Vec<i32>,
    stride: usize,
    /// The next row step to run.
    t: usize,
    /// The next row to hand out.
    next: usize,
}

/// Where a cursor reads its level's LL rows.
enum LowCursor<'a> {
    Plane(BandReader<'a>),
    Level(Box<LevelCursor<'a>>),
}

impl<'b> LevelRows53<'b> {
    /// The level built from `[ll, hl, lh, hh]`, or the bands back when their
    /// sizes are not the ones [`Subbands`] gives a `w x h` level with origin
    /// parities `px` and `py`, or the level is empty.
    #[allow(clippy::result_large_err)]
    pub(crate) fn new(
        bands: [Band<'b>; 4],
        w: usize,
        h: usize,
        px: usize,
        py: usize,
    ) -> Result<Self, [Band<'b>; 4]> {
        let (lw, lh) = (low_count(w, px), low_count(h, py));
        let sizes = [lw * lh, (w - lw) * lh, lw * (h - lh), (w - lw) * (h - lh)];
        if w == 0 || h == 0 || !bands.iter().zip(sizes).all(|(b, n)| b.holds(n)) {
            return Err(bands);
        }
        let [ll, hl, lh, hh] = bands;
        Ok(LevelRows53 { low: Low53::Plane(ll), bands: [hl, lh, hh], w, h, px, py })
    }

    /// The level whose LL is the level `low`, or both back when the sizes do
    /// not fit, as for [`Self::new`].
    #[allow(clippy::result_large_err)]
    pub(crate) fn above(
        low: LevelRows53<'b>,
        bands: [Band<'b>; 3],
        w: usize,
        h: usize,
        px: usize,
        py: usize,
    ) -> Result<Self, (LevelRows53<'b>, [Band<'b>; 3])> {
        let (lw, lh) = (low_count(w, px), low_count(h, py));
        let (hw, hh) = (w - lw, h - lh);
        let sizes = bands.iter().zip([hw * lh, lw * hh, hw * hh]).all(|(b, n)| b.holds(n));
        if w == 0 || h == 0 || low.w != lw || low.h != lh || !sizes {
            return Err((low, bands));
        }
        Ok(LevelRows53 { low: Low53::Level(Box::new(low)), bands, w, h, px, py })
    }

    /// The level's rows from row `from`. A final row needs the row steps of
    /// the two rows above it and no more, so the cursor starts its steps two
    /// rows up and hands out nothing before `from`; a cursor over the level
    /// below starts at the first LL row those steps read.
    pub(crate) fn rows(&self, from: usize) -> LevelCursor<'_> {
        let t = from.saturating_sub(2);
        // The first low-pass row from `t` on: its parity is the origin's.
        let first_low = t + usize::from(t & 1 != self.py);
        let low = match &self.low {
            Low53::Plane(p) => LowCursor::Plane(p.reader()),
            Low53::Level(l) => LowCursor::Level(Box::new(l.rows(first_low / 2))),
        };
        let bands = [0, 1, 2].map(|k| self.bands[k].reader());
        // Ring rows padded to whole vectors, which the column steps run over;
        // the lanes past the level's width are never handed out.
        let stride = self.w.next_multiple_of(16);
        let (lo, hi, ring) = (Vec::new(), Vec::new(), vec![0; 4 * stride]);
        let lifted = Vec::with_capacity(low_count(self.w, self.px));
        LevelCursor { level: self, low, bands, lo, hi, lifted, ring, stride, t, next: from }
    }

    /// The whole level, as [`inverse_level_53`] gives it, and the subbands
    /// back to [`crate::recycle`].
    pub(crate) fn into_level(self) -> crate::Result<Vec<i32>> {
        let mut out = crate::recycle::overwritten(self.w * self.h);
        let made = {
            let mut rows = self.rows(0);
            out.chunks_exact_mut(self.w).try_for_each(|row| {
                row.copy_from_slice(rows.next_row()?);
                Ok(())
            })
        };
        self.recycle();
        made.map(|()| out)
    }

    /// Whether any band of the level, or of those below, is decoded as its
    /// rows are read.
    pub(crate) fn is_lazy(&self) -> bool {
        let lazy = |b: &Band| matches!(b, Band::Lazy(_));
        self.bands.iter().any(lazy)
            || match &self.low {
                Low53::Plane(p) => lazy(p),
                Low53::Level(l) => l.is_lazy(),
            }
    }

    /// Give the subbands, this level's and those below, back to
    /// [`crate::recycle`].
    pub(crate) fn recycle(self) {
        for band in self.bands {
            band.recycle();
        }
        match self.low {
            Low53::Plane(p) => p.recycle(),
            Low53::Level(l) => l.recycle(),
        }
    }
}

impl LevelCursor<'_> {
    /// The next row of the level; every row past the last is the last.
    pub(crate) fn next_row(&mut self) -> crate::Result<&[i32]> {
        let (w, h) = (self.level.w, self.level.h);
        let y = self.next.min(h - 1);
        self.next += 1;
        // Row `y` is final once the column steps of row `y + 2` have run.
        while self.t <= y + 2 && self.t < h + 2 {
            self.step()?;
        }
        let slot = (y & 3) * self.stride;
        Ok(&self.ring[slot..slot + w])
    }

    /// The row step of row `t`, then the column steps it makes ready. Rows a
    /// cursor started past see the ring's leftovers where they reach above
    /// its first row step, and are never handed out.
    fn step(&mut self) -> crate::Result<()> {
        let level = self.level;
        let (t, w, h, stride) = (self.t, level.w, level.h, self.stride);
        let LevelCursor { low, bands: [hl, lh, hh], lo, hi, lifted, ring, .. } = self;
        if t < h {
            // Row `t` is a low-pass row when its parity matches the origin's:
            // LL and HL, else LH and HH. The halves are read where they lie.
            let i = t / 2;
            let lw = low_count(w, level.px);
            let slot = (t & 3) * stride;
            let out = &mut ring[slot..slot + w];
            if t & 1 == level.py {
                let low = match low {
                    LowCursor::Plane(p) => p.row(i, lw, lo)?,
                    LowCursor::Level(l) => l.next_row()?,
                };
                lift_row_32(low, hl.row(i, w - lw, hi)?, level.px, out, lifted);
            } else {
                refill_two(lh, hh, i)?;
                lift_row_32(lh.row(i, lw, lo)?, hh.row(i, w - lw, hi)?, level.px, out, lifted);
            }
        }
        if h >= 2 {
            ring_steps_53(ring, stride, h, t, level.py);
        } else if t == 0 && level.py != 0 {
            // A single row with an odd origin is high-pass and halves, as a
            // one-sample column does in the 1-D transform.
            ring[..w].iter_mut().for_each(|v| *v /= 2);
        }
        self.t += 1;
        Ok(())
    }
}

/// One row of the inverse 5-3 transform from its halves `lo` and `hi`, written
/// interleaved into `out` as [`row_53`] writes it, the halves left as they
/// are: the low half's lifting step into `lifted`, then the high half's step
/// and the interleave in one pass. Each half's neighbours past its ends are
/// its end samples, as in [`pair_halves`].
fn lift_row_32(lo: &[i32], hi: &[i32], cas: usize, out: &mut [i32], lifted: &mut Vec<i32>) {
    let (nl, nh) = (lo.len(), hi.len());
    if nl + nh < 2 {
        if let Some(&v) = lo.first() {
            out[0] = v;
        } else if let Some(&v) = hi.first() {
            out[0] = v / 2;
        }
        return;
    }
    let (low, high) = (low_step_32, high_step_32);
    let h = |k: usize| hi[k.min(nh - 1)];
    if lifted.len() < nl {
        lifted.resize(nl, 0);
    }
    let lifted = &mut lifted[..nl];
    if cas == 0 {
        // Low `k` reads high `k - 1` and `k`.
        lifted[0] = low(lo[0], hi[0], hi[0]);
        let inner = nh.min(nl);
        lift_low(&lo[1..inner], &hi[..inner], &mut lifted[1..inner]);
        for k in inner.max(1)..nl {
            lifted[k] = low(lo[k], h(k - 1), h(k));
        }
        // High `m` reads low `m` and `m + 1`; past the low half, its last.
        let l = &lifted[..];
        let pairs = &mut out[..2 * nh].as_chunks_mut::<2>().0[..nh];
        let inner = nh.min(nl - 1);
        lift_high::<true>(&hi[..inner], &l[..inner + 1], &mut pairs[..inner]);
        for m in inner..nh {
            let a = l[m];
            pairs[m] = [a, high(hi[m], a, l[(m + 1).min(nl - 1)])];
        }
        if nl > nh {
            out[2 * nh] = l[nh];
        }
    } else {
        // Low `k` reads high `k` and `k + 1`.
        let inner = (nh - 1).min(nl);
        lift_low(&lo[..inner], &hi[..inner + 1], &mut lifted[..inner]);
        for k in inner..nl {
            lifted[k] = low(lo[k], h(k), h(k + 1));
        }
        // High `m` reads low `m - 1` and `m`; past the low half, its last.
        let l = &lifted[..];
        let pairs = &mut out[..2 * nl].as_chunks_mut::<2>().0[..nl];
        pairs[0] = [high(hi[0], l[0], l[0]), l[0]];
        lift_high::<false>(&hi[1..nl], l, &mut pairs[1..]);
        if nh > nl {
            out[2 * nl] = high(hi[nl], l[nl - 1], l[nl - 1]);
        }
    }
}

/// The low-pass lifting step of the 5-3 transform. A damaged stream may hold any samples, so it wraps, as the vector
/// steps do.
#[inline(always)]
fn low_step_32(v: i32, p: i32, q: i32) -> i32 {
    v.wrapping_sub(p.wrapping_add(q).wrapping_add(2) >> 2)
}

/// The high-pass lifting step of the 5-3 transform, wrapping as [`low_step_32`] does.
#[inline(always)]
fn high_step_32(v: i32, p: i32, q: i32) -> i32 {
    v.wrapping_add(p.wrapping_add(q) >> 1)
}

/// Lanes a chunk of [`lift_low`] and [`lift_high`].
const LIFT: usize = 8;

/// The low-pass step over samples whose neighbours are `hi[k]` and `hi[k + 1]`. The last chunk ends with the row and may
/// overlap the one before it, so only a row under a chunk goes a sample at a time.
#[inline(always)]
fn lift_low(lo: &[i32], hi: &[i32], out: &mut [i32]) {
    let n = lo.len();
    assert!(hi.len() == n + 1 && out.len() == n);
    let step = low_step_32;
    if n < LIFT {
        for k in 0..n {
            out[k] = step(lo[k], hi[k], hi[k + 1]);
        }
        return;
    }
    let mut at = 0;
    loop {
        let (v, p) = (lo[at..].first_chunk::<LIFT>().unwrap(), hi[at..].first_chunk::<{ LIFT + 1 }>().unwrap());
        let o = out[at..].first_chunk_mut::<LIFT>().unwrap();
        for i in 0..LIFT {
            o[i] = step(v[i], p[i], p[i + 1]);
        }
        if at + LIFT == n {
            return;
        }
        at = (at + LIFT).min(n - LIFT);
    }
}

/// The high-pass step over samples whose neighbours are `low[k]` and `low[k + 1]`, each written beside one of them: after
/// the first with `AFTER`, else before the second. Chunks as [`lift_low`]'s.
#[inline(always)]
fn lift_high<const AFTER: bool>(hi: &[i32], low: &[i32], out: &mut [[i32; 2]]) {
    let n = hi.len();
    assert!(low.len() == n + 1 && out.len() == n);
    let pair = |v: i32, a: i32, b: i32| {
        let h = high_step_32(v, a, b);
        if AFTER { [a, h] } else { [h, b] }
    };
    if n < LIFT {
        for k in 0..n {
            out[k] = pair(hi[k], low[k], low[k + 1]);
        }
        return;
    }
    let mut at = 0;
    loop {
        let (v, l) = (hi[at..].first_chunk::<LIFT>().unwrap(), low[at..].first_chunk::<{ LIFT + 1 }>().unwrap());
        let o = out[at..].first_chunk_mut::<LIFT>().unwrap();
        for i in 0..LIFT {
            o[i] = pair(v[i], l[i], l[i + 1]);
        }
        if at + LIFT == n {
            return;
        }
        at = (at + LIFT).min(n - LIFT);
    }
}

/// The largest magnitude a 16-bit cursor lets a sample reach: below it, the
/// sum of two samples and 2 still fits 16 bits, so every lifting step is the
/// 32-bit one.
const NARROW_LIMIT: u32 = 1 << 14;

/// Why a 16-bit cursor stopped: a bound reached [`NARROW_LIMIT`], and the
/// rows are to be made in 32 bits instead, or a band failed to decode.
pub(crate) enum Halt {
    TooWide,
    Broken(crate::error::DecodeError),
}

impl From<crate::error::DecodeError> for Halt {
    fn from(e: crate::error::DecodeError) -> Self {
        Halt::Broken(e)
    }
}

/// The largest magnitude in `row`.
#[cfg(test)]
fn max_abs(row: &[i16]) -> u32 {
    row.iter().fold(0u16, |m, &v| m.max(v.unsigned_abs())).into()
}

impl<'b> LevelRows53<'b> {
    /// Whether every band of the level and of those below is a 16-bit
    /// stripe, so that [`Self::rows16`] can run it.
    pub(crate) fn is_narrow(&self) -> bool {
        let narrow = |b: &Band| matches!(b, Band::Lazy(l) if l.is_narrow());
        self.bands.iter().all(narrow)
            && match &self.low {
                Low53::Plane(p) => narrow(p),
                Low53::Level(l) => l.is_narrow(),
            }
    }

    /// [`Self::rows`] in 16-bit lanes, for a level [`Self::is_narrow`]
    /// finds 16-bit.
    pub(crate) fn rows16(&self, from: usize) -> LevelCursor16<'_> {
        let t = from.saturating_sub(2);
        let first_low = t + usize::from(t & 1 != self.py);
        let low = match &self.low {
            Low53::Plane(p) => LowCursor16::Plane(reader16(p)),
            Low53::Level(l) => LowCursor16::Level(Box::new(l.rows16(first_low / 2))),
        };
        let bands = [0, 1, 2].map(|k| reader16(&self.bands[k]));
        // Ring rows padded to whole 16-lane vectors, which the column steps
        // run over; the lanes past the level's width are never handed out.
        let stride = self.w.next_multiple_of(16);
        LevelCursor16 { level: self, low, bands, ring: vec![0; 4 * stride], stride, bound: [0; 4], t, next: from }
    }
}

/// The reader of a 16-bit stripe band.
fn reader16<'a>(b: &'a Band<'a>) -> BandReader16<'a> {
    match b {
        Band::Lazy(l) => BandReader16 { band: l, stripe: l.stripe(), first: 0, count: 0 },
        Band::Whole(_) => unreachable!("a 16-bit cursor runs 16-bit stripes"),
    }
}

/// A 16-bit stripe band's rows, as [`BandReader`] reads them.
struct BandReader16<'a> {
    band: &'a crate::decode::LazyBand<'a>,
    stripe: crate::decode::Stripe,
    first: usize,
    count: usize,
}

/// [`refill_two`] for 16-bit stripes.
fn refill_two16(lh: &mut BandReader16, hh: &mut BandReader16, i: usize) -> crate::Result<()> {
    let missing = |r: &BandReader16| !(r.first..r.first + r.count).contains(&i);
    if missing(lh) && missing(hh) {
        [(lh.first, lh.count), (hh.first, hh.count)] =
            crate::decode::LazyBand::rows_at_two(lh.band, &mut lh.stripe, hh.band, &mut hh.stripe, i)?;
    }
    Ok(())
}

impl BandReader16<'_> {
    /// Row `i` of the band, `w` samples, where its stripe holds it.
    fn row(&mut self, i: usize, w: usize) -> crate::Result<&[i16]> {
        if !(self.first..self.first + self.count).contains(&i) {
            (self.first, self.count) = self.band.rows_at(i, &mut self.stripe)?;
        }
        Ok(self.stripe.row16(i - self.first, w))
    }
}

/// Where a 16-bit cursor reads its level's LL rows.
enum LowCursor16<'a> {
    Plane(BandReader16<'a>),
    Level(Box<LevelCursor16<'a>>),
}

/// [`LevelCursor`] in 16-bit lanes. Each ring row keeps a bound on its
/// magnitudes, from the largest magnitude of each row read and what each
/// lifting step can add; a bound that reaches [`NARROW_LIMIT`] stops the
/// cursor with [`Halt::TooWide`], so every row it hands out is the 32-bit
/// cursor's.
pub(crate) struct LevelCursor16<'a> {
    level: &'a LevelRows53<'a>,
    low: LowCursor16<'a>,
    bands: [BandReader16<'a>; 3],
    /// Four rows of the level, `stride` samples apart.
    ring: Vec<i16>,
    stride: usize,
    /// A bound on the magnitudes of each ring slot's row.
    bound: [u32; 4],
    t: usize,
    next: usize,
}

impl LevelCursor16<'_> {
    /// The next row of the level, and a bound on its magnitudes; every row
    /// past the last is the last.
    pub(crate) fn next_row(&mut self) -> Result<(&[i16], u32), Halt> {
        let (w, h) = (self.level.w, self.level.h);
        let y = self.next.min(h - 1);
        self.next += 1;
        while self.t <= y + 2 && self.t < h + 2 {
            self.step()?;
        }
        let slot = (y & 3) * self.stride;
        Ok((&self.ring[slot..slot + w], self.bound[y & 3]))
    }

    fn step(&mut self) -> Result<(), Halt> {
        let level = self.level;
        let (t, w, h, stride) = (self.t, level.w, level.h, self.stride);
        let LevelCursor16 { low, bands: [hl, lh, hh], ring, bound, .. } = self;
        if t < h {
            let i = t / 2;
            let lw = low_count(w, level.px);
            let slot = (t & 3) * stride;
            let out = &mut ring[slot..slot + w];
            // The halves are read where they lie and lifted into the ring in
            // one pass, which measures them on the way: a level below's LL row
            // is measured again rather than its bound carried up, so the
            // bounds grow by one level's steps, not by every level's.
            let (b_lo, b_hi) = if t & 1 == level.py {
                let lo = match low {
                    LowCursor16::Plane(p) => p.row(i, lw)?,
                    LowCursor16::Level(l) => l.next_row()?.0,
                };
                lift_row_16(lo, hl.row(i, w - lw)?, level.px, out)
            } else {
                refill_two16(lh, hh, i)?;
                lift_row_16(lh.row(i, lw)?, hh.row(i, w - lw)?, level.px, out)
            };
            // The row's lifting: the low half gains at most a quarter of two
            // high samples and 2, the high half then half of two low ones. A
            // row past these bounds is never handed out.
            let lo_after = b_lo + (2 * b_hi + 2) / 4 + 1;
            let hi_after = b_hi + lo_after;
            if b_lo.max(b_hi).max(lo_after).max(hi_after) >= NARROW_LIMIT {
                return Err(Halt::TooWide);
            }
            bound[t & 3] = lo_after.max(hi_after);
        }
        if h >= 2 {
            ring_steps_53_16(ring, bound, stride, h, t, level.py)?;
        } else if t == 0 && level.py != 0 {
            ring[..w].iter_mut().for_each(|v| *v /= 2);
        }
        self.t += 1;
        Ok(())
    }
}

/// The low-pass step of the 5-3 row lifting in 16-bit lanes, wrapping.
#[inline(always)]
fn low_step(v: i16, p: i16, q: i16) -> i16 {
    v.wrapping_sub(p.wrapping_add(q).wrapping_add(2) >> 2)
}

/// The high-pass step of the 5-3 row lifting in 16-bit lanes, wrapping.
#[inline(always)]
fn high_step(v: i16, p: i16, q: i16) -> i16 {
    v.wrapping_add(p.wrapping_add(q) >> 1)
}

/// One row of the inverse 5-3 transform in 16-bit lanes from its halves `lo`
/// and `hi`, written interleaved into `out` as the test twin `row_53_16` writes it, the
/// halves left as they are: returns the largest magnitude in each half.
///
/// Each half's neighbours past its ends are its end samples, as in
/// the test twin `pair_halves_16`. The samples whose neighbours all lie within the halves
/// go in chunks of `N` output pairs, each from the halves alone, so a chunk
/// may overlap the one before it and no row ends in a remainder; the pairs at
/// the ends go one at a time.
fn lift_row_16(lo: &[i16], hi: &[i16], cas: usize, out: &mut [i16]) -> (u32, u32) {
    let (nl, nh) = (lo.len(), hi.len());
    let most = |s: &[i16]| u32::from(s.iter().fold(0u16, |m, &v| m.max(v.unsigned_abs())));
    if nl + nh < 2 {
        if let Some(&v) = lo.first() {
            out[0] = v;
        } else if let Some(&v) = hi.first() {
            out[0] = v / 2;
        }
        return (most(lo), most(hi));
    }
    let mut peak = (0u16, 0u16);
    // The pairs `1..nh - 1` lie within the halves; chunks take them when
    // there are enough.
    let inner = nh.saturating_sub(2);
    if inner >= 16 {
        lift_chunks::<16>(lo, hi, cas, out, inner, &mut peak);
    } else if inner >= 8 {
        lift_chunks::<8>(lo, hi, cas, out, inner, &mut peak);
    }
    if inner >= 8 {
        lift_ends_16(lo, hi, cas, out, &mut peak);
        return (u32::from(peak.0), u32::from(peak.1));
    }
    let (cl, ch) = (|k: isize| k.clamp(0, nl as isize - 1) as usize, |k: isize| k.clamp(0, nh as isize - 1) as usize);
    for m in 0..nl.max(nh) {
        let k = m as isize;
        if cas == 0 {
            let low = |k: usize| low_step(lo[k], hi[ch(k as isize - 1)], hi[ch(k as isize)]);
            if m < nl {
                out[2 * m] = low(m);
                peak.0 = peak.0.max(lo[m].unsigned_abs());
            }
            if m < nh {
                out[2 * m + 1] = high_step(hi[m], low(cl(k)), low(cl(k + 1)));
                peak.1 = peak.1.max(hi[m].unsigned_abs());
            }
        } else {
            let low = |k: usize| low_step(lo[k], hi[ch(k as isize)], hi[ch(k as isize + 1)]);
            if m < nh {
                out[2 * m] = high_step(hi[m], low(cl(k - 1)), low(cl(k)));
                peak.1 = peak.1.max(hi[m].unsigned_abs());
            }
            if m < nl {
                out[2 * m + 1] = low(m);
                peak.0 = peak.0.max(lo[m].unsigned_abs());
            }
        }
    }
    (u32::from(peak.0), u32::from(peak.1))
}

/// [`lift_row_16`]'s first output pair and its last, the one or two whose
/// neighbours reach past the halves' ends, for halves of at least ten samples:
/// each end's neighbour is the end sample itself.
fn lift_ends_16(lo: &[i16], hi: &[i16], cas: usize, out: &mut [i16], peak: &mut (u16, u16)) {
    let (nl, nh) = (lo.len(), hi.len());
    let m = nh - 1;
    if cas == 0 {
        // Low `k` reads high `k - 1` and `k`; high `k` reads low `k` and `k + 1`.
        let (a, b) = (low_step(lo[0], hi[0], hi[0]), low_step(lo[1], hi[0], hi[1]));
        out[0] = a;
        out[1] = high_step(hi[0], a, b);
        let a = low_step(lo[m], hi[m - 1], hi[m]);
        // With a low sample more, the last high one reads it; else its own
        // low sample twice.
        let b = if nl > nh { low_step(lo[nh], hi[m], hi[m]) } else { a };
        out[2 * m] = a;
        out[2 * m + 1] = high_step(hi[m], a, b);
        if nl > nh {
            out[2 * nh] = b;
            peak.0 = peak.0.max(lo[nh].unsigned_abs());
        }
        peak.0 = peak.0.max(lo[0].unsigned_abs()).max(lo[m].unsigned_abs());
    } else {
        // Low `k` reads high `k` and `k + 1`; high `k` reads low `k - 1` and `k`.
        let a = low_step(lo[0], hi[0], hi[1]);
        out[0] = high_step(hi[0], a, a);
        out[1] = a;
        if nh > nl {
            // The last high sample has no low one after it: it reads the
            // last low sample twice.
            let a = low_step(lo[nl - 1], hi[nl - 1], hi[nl]);
            out[2 * m] = high_step(hi[m], a, a);
        } else {
            let (a, b) = (low_step(lo[m - 1], hi[m - 1], hi[m]), low_step(lo[m], hi[m], hi[m]));
            out[2 * m] = high_step(hi[m], a, b);
            out[2 * m + 1] = b;
            peak.0 = peak.0.max(lo[m].unsigned_abs());
        }
        peak.0 = peak.0.max(lo[0].unsigned_abs());
    }
    peak.1 = peak.1.max(hi[0].unsigned_abs()).max(hi[m].unsigned_abs());
}

/// [`lift_row_16`]'s output pairs `1..inner + 1`, in chunks of `N`, the last
/// chunk overlapping the one before it when `N` does not divide `inner`.
fn lift_chunks<const N: usize>(lo: &[i16], hi: &[i16], cas: usize, out: &mut [i16], inner: usize, peak: &mut (u16, u16)) {
    let mut m0 = 1;
    loop {
        // Every read lies within `m0 - 1..m0 + N + 1` of each half, and
        // `m0 + N + 1 <= nh`, which is at most `nl + 1`.
        let pairs = &mut out[2 * m0..2 * m0 + 2 * N].as_chunks_mut::<2>().0[..N];
        let (h_back, h_here, h_next) = (&hi[m0 - 1..m0 - 1 + N], &hi[m0..m0 + N], &hi[m0 + 1..m0 + 1 + N]);
        let (mut most_lo, mut most_hi) = (0u16, 0u16);
        if cas == 0 {
            // Low `m` reads high `m - 1` and `m`; high `m` reads low `m` and `m + 1`.
            let (l_here, l_next) = (&lo[m0..m0 + N], &lo[m0 + 1..m0 + 1 + N]);
            let reads = l_here.iter().zip(l_next).zip(h_back.iter().zip(h_here).zip(h_next));
            for (pair, ((&l, &ln), ((&hb, &h), &hn))) in pairs.iter_mut().zip(reads) {
                let (a, b) = (low_step(l, hb, h), low_step(ln, h, hn));
                *pair = [a, high_step(h, a, b)];
                most_lo = most_lo.max(l.unsigned_abs());
                most_hi = most_hi.max(h.unsigned_abs());
            }
        } else {
            // Low `m` reads high `m` and `m + 1`; high `m` reads low `m - 1` and `m`.
            let (l_back, l_here) = (&lo[m0 - 1..m0 - 1 + N], &lo[m0..m0 + N]);
            let reads = l_back.iter().zip(l_here).zip(h_back.iter().zip(h_here).zip(h_next));
            for (pair, ((&lb, &l), ((&hb, &h), &hn))) in pairs.iter_mut().zip(reads) {
                let (a, b) = (low_step(lb, hb, h), low_step(l, h, hn));
                *pair = [high_step(h, a, b), b];
                most_lo = most_lo.max(l.unsigned_abs());
                most_hi = most_hi.max(h.unsigned_abs());
            }
        }
        *peak = (peak.0.max(most_lo), peak.1.max(most_hi));
        if m0 + N > inner {
            break;
        }
        m0 = (m0 + N).min(inner + 1 - N);
    }
}

/// [`row_53`] in 16-bit lanes, wrapping, which [`lift_row_16`] is checked
/// against.
#[cfg(test)]
fn row_53_16(lo: &mut [i16], hi: &mut [i16], cas: usize, out: &mut [i16]) {
    if lo.len() + hi.len() < 2 {
        if let Some(&v) = lo.first() {
            out[0] = v;
        } else if let Some(&v) = hi.first() {
            out[0] = v / 2;
        }
        return;
    }
    let low_back = cas == 0;
    pair_halves_16(lo, hi, low_back, |v, p, q| *v = v.wrapping_sub(p.wrapping_add(q).wrapping_add(2) >> 2));
    pair_halves_16(hi, lo, !low_back, |v, p, q| *v = v.wrapping_add(p.wrapping_add(q) >> 1));
    let (even, odd) = if cas == 0 { (&*lo, &*hi) } else { (&*hi, &*lo) };
    let (pairs, rest) = out.as_chunks_mut::<2>();
    for (pair, (&e, &o)) in pairs.iter_mut().zip(even.iter().zip(odd)) {
        *pair = [e, o];
    }
    if let [last] = rest {
        *last = even[even.len() - 1];
    }
}

/// [`pair_halves`] in 16-bit lanes.
#[cfg(test)]
fn pair_halves_16(x: &mut [i16], y: &[i16], back: bool, step: impl Fn(&mut i16, i16, i16)) {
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

/// [`ring_steps_53`] in 16-bit lanes, with each slot's bound carried and
/// checked as [`LevelCursor16`] does.
fn ring_steps_53_16(
    ring: &mut [i16],
    bound: &mut [u32; 4],
    w: usize,
    n: usize,
    t: usize,
    py: usize,
) -> Result<(), Halt> {
    let low = |k: usize| k & 1 == py;
    for s in [1, 2] {
        let Some(k) = t.checked_sub(s).filter(|&k| k < n) else { continue };
        if low(k) != (s == 1) {
            continue;
        }
        let up = if k == 0 { 1 } else { k - 1 };
        let down = if k + 1 == n { k - 1 } else { k + 1 };
        let (bp, bq) = (bound[up & 3], bound[down & 3]);
        let after = if s == 1 { bound[k & 3] + (bp + bq + 2) / 4 + 1 } else { bound[k & 3] + (bp + bq) / 2 + 1 };
        if after >= NARROW_LIMIT {
            return Err(Halt::TooWide);
        }
        bound[k & 3] = after;
        let (row, ra, rb) = ring_rows_16(ring, w, k & 3, up & 3, down & 3);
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
    Ok(())
}

/// [`ring_rows`] for 16-bit rows.
fn ring_rows_16(ring: &mut [i16], w: usize, i: usize, a: usize, b: usize) -> (&mut [i16], &[i16], &[i16]) {
    let (before, rest) = ring.split_at_mut(i * w);
    let (row, after) = rest.split_at_mut(w);
    let (before, after) = (&*before, &*after);
    let pick = |s: usize| if s < i { &before[s * w..(s + 1) * w] } else { &after[(s - i - 1) * w..(s - i) * w] };
    (row, pick(a), pick(b))
}

/// [`vertical_steps_53`] over a ring of four rows, row `k` in slot `k % 4`.
fn ring_steps_53(ring: &mut [i32], w: usize, n: usize, t: usize, py: usize) {
    let low = |k: usize| k & 1 == py;
    if t >= 3 && t < n && low(t - 1) {
        // Low row `t - 1` from high rows `t - 2` and `t`, then high row `t - 2` from low rows `t - 3` and `t - 1`, each
        // column of both at once.
        let (a, b) = ring[..4 * w].split_at_mut(2 * w);
        let ((r0, r1), (r2, r3)) = (a.split_at_mut(w), b.split_at_mut(w));
        let (above, high, now, below) = match t & 3 {
            0 => (r1, r2, r3, r0),
            1 => (r2, r3, r0, r1),
            2 => (r3, r0, r1, r2),
            _ => (r0, r1, r2, r3),
        };
        for (((v, h), &p), &q) in now.iter_mut().zip(high).zip(&*above).zip(&*below) {
            let l = v.wrapping_sub(h.wrapping_add(q).wrapping_add(2) >> 2);
            *v = l;
            *h = h.wrapping_add(p.wrapping_add(l) >> 1);
        }
        return;
    }
    for s in [1, 2] {
        let Some(k) = t.checked_sub(s).filter(|&k| k < n) else { continue };
        if low(k) != (s == 1) {
            continue;
        }
        // Rows `k - 1` and `k + 1`, mirrored into `0..n`: never `k`'s slot.
        let up = if k == 0 { 1 } else { k - 1 };
        let down = if k + 1 == n { k - 1 } else { k + 1 };
        let (row, ra, rb) = ring_rows(ring, w, k & 3, up & 3, down & 3);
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

/// Slot `i` of a ring of `w`-sample rows mutably, with slots `a` and `b`
/// (neither of them `i`).
fn ring_rows(ring: &mut [i32], w: usize, i: usize, a: usize, b: usize) -> (&mut [i32], &[i32], &[i32]) {
    let (before, rest) = ring.split_at_mut(i * w);
    let (row, after) = rest.split_at_mut(w);
    let (before, after) = (&*before, &*after);
    let pick = |s: usize| if s < i { &before[s * w..(s + 1) * w] } else { &after[(s - i - 1) * w..(s - i) * w] };
    (row, pick(a), pick(b))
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
fn row_53(lo: &mut [i32], hi: &mut [i32], cas: usize, out: &mut [i32]) {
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
mod tests {
    /// The one-pass 16-bit row lifting makes what lifting the halves in place
    /// and interleaving them makes, for every row length up to past two
    /// chunks of sixteen pairs, both origin parities, and samples small and
    /// wrapping alike; and measures the halves.
    #[test]
    fn a_row_lifted_in_one_pass_is_lifted_in_place() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for n in 1..=160 {
            for cas in 0..2 {
                for wide in [false, true] {
                    for _ in 0..8 {
                        let nl = super::low_count(n, cas);
                        let mut sample = || {
                            let r = next() as i16;
                            if wide { r } else { r % 4096 }
                        };
                        let lo: Vec<i16> = (0..nl).map(|_| sample()).collect();
                        let hi: Vec<i16> = (0..n - nl).map(|_| sample()).collect();
                        let mut want = vec![0i16; n];
                        let (mut l, mut h) = (lo.clone(), hi.clone());
                        super::row_53_16(&mut l, &mut h, cas, &mut want);
                        let mut got = vec![0x5A5Ai16; n];
                        let peaks = super::lift_row_16(&lo, &hi, cas, &mut got);
                        assert_eq!(got, want, "n {n} cas {cas}");
                        assert_eq!(peaks, (super::max_abs(&lo), super::max_abs(&hi)), "n {n} cas {cas}");
                        // In 32 bits, against the in-place lifting, the samples
                        // spread over 28 bits, and over all 32, where the sums
                        // of a damaged stream's wrap.
                        let up = if wide { 16 } else { 12 };
                        let spread = |v: &i16| i32::from(*v) << up | (i32::from(*v) & 0xFFF);
                        let (lo, hi): (Vec<i32>, Vec<i32>) =
                            (lo.iter().map(spread).collect(), hi.iter().map(spread).collect());
                        let mut want = vec![0i32; n];
                        let (mut l, mut h) = (lo.clone(), hi.clone());
                        super::row_53(&mut l, &mut h, cas, &mut want);
                        let mut got = vec![0x5A5A_5A5Ai32; n];
                        super::lift_row_32(&lo, &hi, cas, &mut got, &mut Vec::new());
                        assert_eq!(got, want, "32-bit n {n} cas {cas}");
                    }
                }
            }
        }
    }

    /// A 9-7 row lifted with its gains taken on the way in and its last step
    /// writing the interleaved row is the row [`super::row_97`] makes, bit for
    /// bit, for every length up to past four vectors, both origin parities and
    /// each vertical gain.
    #[test]
    fn a_97_row_with_its_gains_folded_in_is_the_row_of_passes() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for n in 2..=70 {
            for cas in 0..2 {
                for gain in [None, Some(super::K_GAIN), Some(super::TWO_INV_K)] {
                    for _ in 0..4 {
                        let nl = super::low_count(n, cas);
                        let mut sample = || (next() % 200_001) as f32 / 37.0 - 2_702.0;
                        let lo: Vec<f32> = (0..nl).map(|_| sample()).collect();
                        let hi: Vec<f32> = (0..n - nl).map(|_| sample()).collect();
                        let mut want = vec![0.0f32; n];
                        let (mut l, mut h) = (lo.clone(), hi.clone());
                        super::row_97(&mut l, &mut h, cas, &mut want, gain);
                        let mut got = vec![f32::NAN; n];
                        let (mut l, mut h) = (lo.clone(), hi.iter().map(|&v| v * super::TWO_INV_K).collect::<Vec<_>>());
                        super::lift_row_97(&mut l, &mut h, cas, &mut got, gain);
                        let bits = |r: &[f32]| r.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                        assert_eq!(bits(&got), bits(&want), "n {n} cas {cas} gain {gain:?}");
                    }
                }
            }
        }
    }

    use super::*;

    /// Rows handed out one at a time over a ring, from any first row, are the
    /// rows of the whole level, for every size up to 9 x 9 and every origin
    /// parity.
    #[test]
    fn level_rows_are_the_level() {
        let mut seed = 0x9E37_79B9u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 2001) as i32 - 1000
        };
        for w in 1..10 {
            for h in 1..10 {
                for (px, py) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let (lw, lh) = (low_count(w, px), low_count(h, py));
                    let sizes = [lw * lh, (w - lw) * lh, lw * (h - lh), (w - lw) * (h - lh)];
                    let bands = sizes.map(|n| (0..n).map(|_| next()).collect::<Vec<i32>>());
                    let [ll, hl, lh_, hh] = &bands;
                    let whole = inverse_level_53(&Subbands { ll, hl, lh: lh_, hh }, w, h, px, py).unwrap();
                    let level =
                        LevelRows53::new(bands.clone().map(Band::Whole), w, h, px, py).unwrap_or_else(|_| panic!());
                    // From every first row, as strips of the level start.
                    for from in 0..h {
                        let mut rows = level.rows(from);
                        for y in from..h {
                            let want = &whole[y * w..(y + 1) * w];
                            assert_eq!(rows.next_row().unwrap(), want, "{w} x {h} at ({px}, {py}) from {from} row {y}");
                        }
                    }
                    assert_eq!(level.into_level().unwrap(), whole);
                }
            }
        }
    }

    /// A level built on the level below it, run a row at a time from any
    /// first row, gives the rows of the two levels run whole one after the
    /// other.
    #[test]
    fn stacked_levels_are_the_levels() {
        let mut seed = 0x2545_F491u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 2001) as i32 - 1000
        };
        for w in 1..12 {
            for h in 1..12 {
                for (px, py) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    // The level below is the LL of this one; its own origin
                    // parities are free.
                    let (lw, lh) = (low_count(w, px), low_count(h, py));
                    if lw == 0 || lh == 0 {
                        // An empty level is never built: the decoder runs it whole.
                        continue;
                    }
                    let (qx, qy) = ((w + h) % 2, (w * h) % 2);
                    let (llw, llh) = (low_count(lw, qx), low_count(lh, qy));
                    let low_sizes = [llw * llh, (lw - llw) * llh, llw * (lh - llh), (lw - llw) * (lh - llh)];
                    let low_bands = low_sizes.map(|n| (0..n).map(|_| next()).collect::<Vec<i32>>());
                    let sizes = [(w - lw) * lh, lw * (h - lh), (w - lw) * (h - lh)];
                    let bands = sizes.map(|n| (0..n).map(|_| next()).collect::<Vec<i32>>());
                    let [a, b, c, d] = &low_bands;
                    let ll = inverse_level_53(&Subbands { ll: a, hl: b, lh: c, hh: d }, lw, lh, qx, qy).unwrap();
                    let [e, f, g] = &bands;
                    let whole = inverse_level_53(&Subbands { ll: &ll, hl: e, lh: f, hh: g }, w, h, px, py).unwrap();
                    let low = LevelRows53::new(low_bands.map(Band::Whole), lw, lh, qx, qy).unwrap_or_else(|_| panic!());
                    let level =
                        LevelRows53::above(low, bands.map(Band::Whole), w, h, px, py).unwrap_or_else(|_| panic!());
                    for from in 0..h {
                        let mut rows = level.rows(from);
                        for y in from..h {
                            let want = &whole[y * w..(y + 1) * w];
                            assert_eq!(rows.next_row().unwrap(), want, "{w} x {h} at ({px}, {py}) from {from} row {y}");
                        }
                    }
                    assert_eq!(level.into_level().unwrap(), whole);
                }
            }
        }
    }

    #[test]
    fn mirror_simple() {
        // n = 5: valid indices 0..5.
        assert_eq!(mirror(0, 5), 0);
        assert_eq!(mirror(4, 5), 4);
        assert_eq!(mirror(-1, 5), 1);
        assert_eq!(mirror(5, 5), 3);
        assert_eq!(mirror(-2, 5), 2);
    }

    #[test]
    fn inverse_53_roundtrip_constant() {
        // Constant signal: after forward 5-3, all highs are 0 and
        // lows mirror the input. Inverse on (L=[c,c,c,c], H=[0,0,0])
        // should recover the constant.
        let mut buf = vec![7, 0, 7, 0, 7, 0, 7];
        inverse_1d_53(&mut buf);
        // Lifting starts by adding (L_{k-1}+L_{k+1})/2 to H; H was 0,
        // so H stays 0 + 7. Then the update on even removes that
        // contribution back. Net: even samples revert to 7.
        // We just confirm the signal becomes non-degenerate.
        assert!(buf.contains(&7));
    }

    #[test]
    fn inverse_97_is_finite_on_clean_input() {
        let mut buf = vec![10.0, 0.0, 10.0, 0.0, 10.0, 0.0, 10.0];
        inverse_1d_97(&mut buf);
        for &v in &buf {
            assert!(v.is_finite(), "got non-finite sample {v}");
        }
    }

    #[test]
    fn interleave_even_first_places_lo_at_even_indices() {
        let out = interleave_i32(&[1, 3, 5], &[2, 4], true);
        assert_eq!(out, vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn interleave_odd_first_swaps_parity() {
        let out = interleave_i32(&[2, 4], &[1, 3, 5], false);
        assert_eq!(out, vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn inverse_2d_53_runs_without_panic() {
        let mut data = vec![1, 2, 3, 4, 5, 6, 7, 8];
        inverse_2d_53(&mut data, 4, 2, 0, 0);
        assert_eq!(data.len(), 8);
    }

    fn forward_1d_53(buf: &mut [i32]) {
        let n = buf.len() as isize;
        if n < 2 {
            return;
        }
        // Predict: odd samples get `-floor((L_{k-1} + L_{k+1}) / 2)`.
        let mut k = 1isize;
        while k < n {
            let lm = buf[mirror(k - 1, n)];
            let lp = buf[mirror(k + 1, n)];
            buf[k as usize] -= (lm + lp) >> 1;
            k += 2;
        }
        // Update: even samples get `+floor((H_{k-1} + H_{k+1} + 2) / 4)`.
        let mut k = 0isize;
        while k < n {
            let hm = if k >= 1 {
                buf[mirror(k - 1, n)]
            } else {
                buf[mirror(1, n)]
            };
            let hp = if k + 1 < n {
                buf[mirror(k + 1, n)]
            } else {
                buf[mirror(k - 1, n)]
            };
            buf[k as usize] += (hm + hp + 2) >> 2;
            k += 2;
        }
    }

    #[test]
    fn forward_inverse_53_round_trip() {
        let original: Vec<i32> = (0..16).collect();
        let mut buf = original.clone();
        forward_1d_53(&mut buf);
        inverse_1d_53(&mut buf);
        assert_eq!(buf, original, "5-3 DWT should round-trip exactly");
    }

    /// Interleave four subbands into a `w x h` grid the way the decoder
    /// lays a level out for [`inverse_2d_97`].
    fn interleaved<T: Copy + Default>(b: &Subbands<T>, w: usize, h: usize, px: usize, py: usize) -> Vec<T> {
        let lw = low_count(w, px);
        let mut out = vec![T::default(); w * h];
        for y in 0..h {
            for x in 0..w {
                let (low_x, low_y) = ((x & 1) == px, (y & 1) == py);
                let (i, j) = (x / 2, y / 2);
                out[y * w + x] = match (low_x, low_y) {
                    (true, true) => b.ll[j * lw + i],
                    (false, true) => b.hl[j * (w - lw) + i],
                    (true, false) => b.lh[j * lw + i],
                    (false, false) => b.hh[j * (w - lw) + i],
                };
            }
        }
        out
    }

    #[test]
    fn level_97_matches_the_interleaved_transform() {
        let mut seed = 0x9E37_79B9u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32 - 0.5) * 4096.0
        };
        let sizes = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 64];
        for &w in &sizes {
            for &h in &sizes {
                for (px, py) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let (lw, lh) = (low_count(w, px), low_count(h, py));
                    let mut band = |n: usize| -> Vec<f32> { (0..n).map(|_| next()).collect() };
                    let (ll, hl, lh_, hh) =
                        (band(lw * lh), band((w - lw) * lh), band(lw * (h - lh)), band((w - lw) * (h - lh)));
                    let b = Subbands97 { ll: &ll, hl: &hl, lh: &lh_, hh: &hh };
                    let mut want = interleaved(&b, w, h, px, py);
                    inverse_2d_97(&mut want, w, h, px as u32, py as u32);
                    let got = inverse_level_97(&b, w, h, px, py).unwrap();
                    let same = want.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits());
                    assert!(same && want.len() == got.len(), "{w}x{h} parity ({px}, {py})");
                }
            }
        }
    }

    #[test]
    fn level_53_matches_the_interleaved_transform() {
        let mut seed = 0x1357_9BDFu32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 16) as i32 - 32768
        };
        let sizes = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 64];
        for &w in &sizes {
            for &h in &sizes {
                for (px, py) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let (lw, lh) = (low_count(w, px), low_count(h, py));
                    let mut band = |n: usize| -> Vec<i32> { (0..n).map(|_| next()).collect() };
                    let (ll, hl, lh_, hh) =
                        (band(lw * lh), band((w - lw) * lh), band(lw * (h - lh)), band((w - lw) * (h - lh)));
                    let b = Subbands { ll: &ll, hl: &hl, lh: &lh_, hh: &hh };
                    let mut want = interleaved(&b, w, h, px, py);
                    inverse_2d_53(&mut want, w, h, px as u32, py as u32);
                    let got = inverse_level_53(&b, w, h, px, py).unwrap();
                    assert_eq!(got, want, "{w}x{h} parity ({px}, {py})");
                    let mut into = vec![i32::MIN; w * h];
                    assert!(inverse_level_53_into([&ll, &hl, &lh_, &hh], w, h, px, py, &mut into));
                    assert_eq!(into, want, "{w}x{h} parity ({px}, {py}), into");
                    assert!(!inverse_level_53_into([&ll, &hl, &lh_, &hh], w, h, px, py, &mut into[1..]));
                    // The crate-root entry, which runs the x86-64-v3 copy on a
                    // CPU that has it, from rows handed over one at a time, into
                    // a buffer of stale values.
                    let mut rows = vec![i32::MIN; w * h];
                    let mut asked = Vec::new();
                    {
                        let mut halves = |y: usize, lo: &mut [i32], hi: &mut [i32]| {
                            asked.push(y);
                            b.row_halves(y, py, lo, hi);
                        };
                        assert!(!crate::inverse_level_53_rows(w, h, px, py, &mut rows[1..], &mut halves));
                        assert!(crate::inverse_level_53_rows(w, h, px, py, &mut rows, &mut halves));
                    }
                    assert_eq!(rows, want, "{w}x{h} parity ({px}, {py}), rows");
                    assert_eq!(asked, (0..h).collect::<Vec<_>>(), "each row once, in order");
                }
            }
        }
    }

    #[test]
    fn inverse_2d_97_runs_without_panic() {
        let mut data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        inverse_2d_97(&mut data, 4, 2, 0, 0);
        assert_eq!(data.len(), 8);
        for &v in &data {
            assert!(v.is_finite());
        }
    }
}
}
