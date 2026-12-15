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

//! The 8x8 integer inverse DCT and the level shift to 8-bit samples.
//!
//! Fixed point with 12 fractional bits. A column pass keeps 2 extra bits
//! (rounding by 512, shifting by 10), and the row pass rounds, adds the 128
//! level shift and shifts by 17, then clamps to 0..=255. All arithmetic wraps,
//! so a corrupt block gives a wrong block rather than a panic. A block whose
//! AC coefficients are all zero takes [`dc_only`], which gives the same samples.

/// Rounding, level shift and the column pass's extra bits, for the row pass.
const ROW_BIAS: i32 = 512 + 65536 + (128 << 17);

/// The full inverse DCT of the dequantised coefficients in natural order,
/// written as 8 rows of 8 samples, `stride` apart. `c` is clobbered.
pub(crate) fn idct(c: &mut [i32; 64], out: &mut [u8], stride: usize) {
    for col in 0..8 {
        let r = column(
            [c[col], c[8 + col], c[16 + col], c[24 + col], c[32 + col], c[40 + col], c[48 + col], c[56 + col]],
            512,
        );
        for (row, v) in r.into_iter().enumerate() {
            c[row * 8 + col] = v >> 10;
        }
    }
    for row in 0..8 {
        let s = &c[row * 8..row * 8 + 8];
        let r = column([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]], ROW_BIAS);
        let o = &mut out[row * stride..row * stride + 8];
        for (o, v) in o.iter_mut().zip(r) {
            *o = (v >> 17).clamp(0, 255) as u8;
        }
    }
}

/// One 8-point pass, returning the eight outputs before their final shift.
#[inline(always)]
fn column(x: [i32; 8], bias: i32) -> [i32; 8] {
    let wa = i32::wrapping_add;
    let ws = i32::wrapping_sub;
    let wm = i32::wrapping_mul;

    // Even part.
    let p1 = wm(wa(x[2], x[6]), 2217);
    let t2 = wa(p1, wm(x[6], -7567));
    let t3 = wa(p1, wm(x[2], 3135));
    let t0 = wa(x[0], x[4]) << 12;
    let t1 = ws(x[0], x[4]) << 12;
    let x0 = wa(wa(t0, t3), bias);
    let x3 = wa(ws(t0, t3), bias);
    let x1 = wa(wa(t1, t2), bias);
    let x2 = wa(ws(t1, t2), bias);

    // Odd part.
    let (o0, o1, o2, o3) = (x[7], x[5], x[3], x[1]);
    let q3 = wa(o0, o2);
    let q4 = wa(o1, o3);
    let q1 = wa(o0, o3);
    let q2 = wa(o1, o2);
    let q5 = wm(wa(q3, q4), 4816);
    let q1 = wa(q5, wm(q1, -3685));
    let q2 = wa(q5, wm(q2, -10497));
    let q3 = wm(q3, -8034);
    let q4 = wm(q4, -1597);
    let o3 = wa(wm(o3, 6149), wa(q1, q4));
    let o2 = wa(wm(o2, 12586), wa(q2, q3));
    let o1 = wa(wm(o1, 8410), wa(q2, q4));
    let o0 = wa(wm(o0, 1223), wa(q1, q3));

    [wa(x0, o3), wa(x1, o2), wa(x2, o1), wa(x3, o0), ws(x3, o0), ws(x2, o1), ws(x1, o2), ws(x0, o3)]
}

/// The 8-point pass as integer factors, for vector forms that multiply 16-bit
/// pairs. Output `i` of [`column()`] is `S[i] + F[i] + bias` and output `7 - i`
/// is `S[i] - F[i] + bias`. `S[i]`, the part the two share, is inputs 0 and 4
/// times `SHARED_FACTORS[i][0]` plus inputs 2 and 6 times `SHARED_FACTORS[i][1]`,
/// and `F[i]`, the part whose sign flips between them, the same of inputs 1 and
/// 7, then 3 and 5, with `FLIPPED_FACTORS[i]`.
/// They are [`column()`]'s products multiplied out, so the sums are its own.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code, reason = "only the vector kernels use it"))]
pub(crate) const SHARED_FACTORS: [[(i16, i16); 2]; 4] = [
    [(4096, 4096), (5352, 2217)],
    [(4096, -4096), (2217, -5350)],
    [(4096, -4096), (-2217, 5350)],
    [(4096, 4096), (-5352, -2217)],
];

/// See [`SHARED_FACTORS`].
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code, reason = "only the vector kernels use it"))]
pub(crate) const FLIPPED_FACTORS: [[(i16, i16); 2]; 4] = [
    [(5683, 1131), (4816, 3219)],
    [(4816, -3218), (-1129, -5681)],
    [(3219, 4816), (-5681, 1132)],
    [(1131, -5680), (-3218, 4816)],
];

/// The largest coefficient magnitude for which 16-bit lanes hold the column
/// pass's output. An output sums inputs with factors whose magnitudes add to
/// 30610 at most, so inputs within `NARROW` give at most `30610 * 1096 + 512`
/// before the shift by 10, which fits 16 bits after it. The row pass's sums
/// stay within 32 bits, and no stage of [`column()`] wraps, so a vector form in
/// 16-bit pairs gives [`idct`]'s samples for such a block.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code, reason = "only the AVX2 kernels use it"))]
pub(crate) const NARROW: i16 = 1096;

/// The one sample value of a block whose AC coefficients are all zero.
pub(crate) fn dc_sample(dc: i32) -> u8 {
    (dc.wrapping_add(4 + 1024) >> 3).clamp(0, 255) as u8
}

/// A block whose AC coefficients are all zero, which is one sample value.
pub(crate) fn dc_only(dc: i32, out: &mut [u8], stride: usize) {
    let v = dc_sample(dc);
    for row in 0..8 {
        out[row * stride..row * stride + 8].fill(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_only_equals_the_full_transform() {
        for dc in -1200..1200 {
            let mut c = [0i32; 64];
            c[0] = dc;
            let mut full = [0u8; 64];
            idct(&mut c, &mut full, 8);
            let mut fast = [0u8; 64];
            dc_only(dc, &mut fast, 8);
            assert_eq!(full, fast, "dc {dc}");
        }
    }

    /// Each factor of [`column()`], from its response to one input.
    fn factors() -> [[i32; 8]; 8] {
        let mut w = [[0i32; 8]; 8];
        for k in 0..8 {
            let mut x = [0i32; 8];
            x[k] = 1;
            for (i, v) in column(x, 0).into_iter().enumerate() {
                w[i][k] = v;
            }
        }
        w
    }

    #[test]
    fn the_paired_factors_are_the_pass_multiplied_out() {
        let w = factors();
        for i in 0..4 {
            let [(s0, s4), (s2, s6)] = SHARED_FACTORS[i];
            let [(f1, f7), (f3, f5)] = FLIPPED_FACTORS[i];
            let shared = [s0, 0, s2, 0, s4, 0, s6, 0];
            let flipped = [0, f1, 0, f3, 0, f5, 0, f7];
            for k in 0..8 {
                let (s, f) = (i32::from(shared[k]), i32::from(flipped[k]));
                assert_eq!(w[i][k], s + f, "output {i} input {k}");
                assert_eq!(w[7 - i][k], s - f, "output {} input {k}", 7 - i);
            }
        }
    }

    #[test]
    fn narrow_is_the_largest_bound_that_fits() {
        let most = factors().iter().map(|r| r.iter().map(|v| v.abs()).sum::<i32>()).max().unwrap();
        assert_eq!(most, 30610);
        let fits = |b: i32| (most * b + 512) >> 10 <= i32::from(i16::MAX);
        assert!(fits(i32::from(NARROW)) && !fits(i32::from(NARROW) + 1));
        assert!(i64::from(most) * 32768 + i64::from(ROW_BIAS) < i64::from(i32::MAX));
    }

    #[test]
    fn a_flat_block_is_the_level_shifted_dc() {
        // DC 0 is mid-grey; a DC of 8 per level step brightens by one.
        let mut out = [0u8; 64];
        dc_only(0, &mut out, 8);
        assert!(out.iter().all(|&v| v == 128));
        dc_only(80, &mut out, 8);
        assert!(out.iter().all(|&v| v == 138));
    }
}
