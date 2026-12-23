// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Lossless WebP (VP8L) kernels: the two gradient predictors undone along a
//! row.
//!
//! Both predictors read the pixel to the left, so a row is a chain from one
//! pixel to the next. The kernels keep that chain in vector byte lanes, one
//! pixel's four bytes a lane each, where the clamps are single saturating
//! instructions; the row above enters each step from outside the chain.
//! SSE2 (always present on x86_64) and NEON do this; elsewhere the scalar
//! form does, which is also the reference the vector forms are tested
//! against.
#![allow(unsafe_code)]

/// Undo the clamped gradient predictor on `row[from..to]` in place: each
/// pixel's four bytes add, wrapping, to `clamp(left + top - top_left)` of the
/// same bytes of the pixel to its left (as undone) and of the two above it.
/// `top` is the row above, as the predictor left it.
///
/// # Panics
///
/// When `from` is 0, or `to` is past the end of `row` or of `top`.
pub fn add_gradient(row: &mut [u32], top: &[u32], from: usize, to: usize) {
    check(row, top, from, to);
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    // SAFETY: SSE2 is part of the x86_64 baseline.
    unsafe {
        gradient_sse2(row, top, from, to)
    };
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    // SAFETY: NEON is part of the aarch64 baseline.
    unsafe {
        gradient_neon(row, top, from, to)
    };
    #[cfg(any(not(any(target_arch = "x86_64", target_arch = "aarch64")), petunia_force_scalar))]
    add_gradient_scalar(row, top, from, to);
}

/// Undo the half gradient predictor on `row[from..to]` in place: with `a` the
/// mean of left and top rounded down, each byte adds, wrapping, to
/// `clamp(a + (a - top_left) / 2)`, the halving rounding toward zero.
///
/// # Panics
///
/// As [`add_gradient`].
pub fn add_half_gradient(row: &mut [u32], top: &[u32], from: usize, to: usize) {
    check(row, top, from, to);
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    // SAFETY: SSE2 is part of the x86_64 baseline.
    unsafe {
        half_gradient_sse2(row, top, from, to)
    };
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    // SAFETY: NEON is part of the aarch64 baseline.
    unsafe {
        half_gradient_neon(row, top, from, to)
    };
    #[cfg(any(not(any(target_arch = "x86_64", target_arch = "aarch64")), petunia_force_scalar))]
    add_half_gradient_scalar(row, top, from, to);
}

fn check(row: &[u32], top: &[u32], from: usize, to: usize) {
    assert!(from >= 1, "the first pixel has no left neighbour");
    assert!(to <= row.len() && to <= top.len(), "run reaches past the row");
}

/// Each byte of `clamp(left + top - top_left)`: how far top rises above
/// top-left added, how far it falls taken away, each saturating.
#[inline(always)]
fn gradient_byte(left: u8, top_left: u8, top: u8) -> u8 {
    left.saturating_add(top.saturating_sub(top_left)).saturating_sub(top_left.saturating_sub(top))
}

/// Each byte of `clamp(a + (a - top_left) / 2)`, `a` the floor mean of left
/// and top: the positive half difference added, the negative one taken away.
#[inline(always)]
fn half_gradient_byte(left: u8, top_left: u8, top: u8) -> u8 {
    let a = ((u16::from(left) + u16::from(top)) >> 1) as u8;
    a.saturating_add(a.saturating_sub(top_left) >> 1).saturating_sub(top_left.saturating_sub(a) >> 1)
}

#[inline(always)]
fn scalar(row: &mut [u32], top: &[u32], from: usize, to: usize, predict: impl Fn(u8, u8, u8) -> u8) {
    let mut left = row[from - 1].to_le_bytes();
    for x in from..to {
        let (top_left, above, residual) = (top[x - 1].to_le_bytes(), top[x].to_le_bytes(), row[x].to_le_bytes());
        for c in 0..4 {
            left[c] = residual[c].wrapping_add(predict(left[c], top_left[c], above[c]));
        }
        row[x] = u32::from_le_bytes(left);
    }
}

/// The scalar form of [`add_gradient`].
pub fn add_gradient_scalar(row: &mut [u32], top: &[u32], from: usize, to: usize) {
    check(row, top, from, to);
    scalar(row, top, from, to, gradient_byte);
}

/// The scalar form of [`add_half_gradient`].
pub fn add_half_gradient_scalar(row: &mut [u32], top: &[u32], from: usize, to: usize) {
    check(row, top, from, to);
    scalar(row, top, from, to, half_gradient_byte);
}

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    _mm_add_epi8, _mm_adds_epu8, _mm_and_si128, _mm_avg_epu8, _mm_cvtsi32_si128, _mm_cvtsi128_si32,
    _mm_set1_epi8, _mm_srli_epi16, _mm_sub_epi8, _mm_subs_epu8, _mm_xor_si128,
};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn gradient_sse2(row: &mut [u32], top: &[u32], from: usize, to: usize) {
    let mut left = _mm_cvtsi32_si128(row[from - 1] as i32);
    let mut top_left = _mm_cvtsi32_si128(top[from - 1] as i32);
    for x in from..to {
        let above = _mm_cvtsi32_si128(top[x] as i32);
        let (rise, fall) = (_mm_subs_epu8(above, top_left), _mm_subs_epu8(top_left, above));
        left = _mm_add_epi8(_mm_subs_epu8(_mm_adds_epu8(left, rise), fall), _mm_cvtsi32_si128(row[x] as i32));
        row[x] = _mm_cvtsi128_si32(left) as u32;
        top_left = above;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn half_gradient_sse2(row: &mut [u32], top: &[u32], from: usize, to: usize) {
    let (low_bit, low_seven) = (_mm_set1_epi8(1), _mm_set1_epi8(0x7f));
    let mut left = _mm_cvtsi32_si128(row[from - 1] as i32);
    let mut top_left = _mm_cvtsi32_si128(top[from - 1] as i32);
    for x in from..to {
        let above = _mm_cvtsi32_si128(top[x] as i32);
        // The rounded-up mean, less one where the sum is odd.
        let odd = _mm_and_si128(_mm_xor_si128(left, above), low_bit);
        let a = _mm_sub_epi8(_mm_avg_epu8(left, above), odd);
        // Byte halves: a 16-bit shift, then each byte's top bit cleared.
        let up = _mm_and_si128(_mm_srli_epi16::<1>(_mm_subs_epu8(a, top_left)), low_seven);
        let down = _mm_and_si128(_mm_srli_epi16::<1>(_mm_subs_epu8(top_left, a)), low_seven);
        left = _mm_add_epi8(_mm_subs_epu8(_mm_adds_epu8(a, up), down), _mm_cvtsi32_si128(row[x] as i32));
        row[x] = _mm_cvtsi128_si32(left) as u32;
        top_left = above;
    }
}

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::{
    vadd_u8, vdup_n_u32, vget_lane_u32, vhadd_u8, vqadd_u8, vqsub_u8, vreinterpret_u8_u32,
    vreinterpret_u32_u8, vshr_n_u8,
};

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gradient_neon(row: &mut [u32], top: &[u32], from: usize, to: usize) {
    let mut left = vreinterpret_u8_u32(vdup_n_u32(row[from - 1]));
    let mut top_left = vreinterpret_u8_u32(vdup_n_u32(top[from - 1]));
    for x in from..to {
        let above = vreinterpret_u8_u32(vdup_n_u32(top[x]));
        let (rise, fall) = (vqsub_u8(above, top_left), vqsub_u8(top_left, above));
        left = vadd_u8(vqsub_u8(vqadd_u8(left, rise), fall), vreinterpret_u8_u32(vdup_n_u32(row[x])));
        row[x] = vget_lane_u32::<0>(vreinterpret_u32_u8(left));
        top_left = above;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn half_gradient_neon(row: &mut [u32], top: &[u32], from: usize, to: usize) {
    let mut left = vreinterpret_u8_u32(vdup_n_u32(row[from - 1]));
    let mut top_left = vreinterpret_u8_u32(vdup_n_u32(top[from - 1]));
    for x in from..to {
        let above = vreinterpret_u8_u32(vdup_n_u32(top[x]));
        // The halving add rounds down, as the predictor's mean does.
        let a = vhadd_u8(left, above);
        let up = vshr_n_u8::<1>(vqsub_u8(a, top_left));
        let down = vshr_n_u8::<1>(vqsub_u8(top_left, a));
        left = vadd_u8(vqsub_u8(vqadd_u8(a, up), down), vreinterpret_u8_u32(vdup_n_u32(row[x])));
        row[x] = vget_lane_u32::<0>(vreinterpret_u32_u8(left));
        top_left = above;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u64) -> Vec<u32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s as u32
            })
            .collect()
    }

    /// The spec's arithmetic, in plain integers, byte by byte.
    fn spec(row: &mut [u32], top: &[u32], from: usize, to: usize, half: bool) {
        for x in from..to {
            let (l, tl, t, r) = (row[x - 1].to_le_bytes(), top[x - 1].to_le_bytes(), top[x].to_le_bytes(), row[x].to_le_bytes());
            let mut out = [0u8; 4];
            for c in 0..4 {
                let (l, tl, t) = (i32::from(l[c]), i32::from(tl[c]), i32::from(t[c]));
                let p = if half {
                    let a = (l + t) / 2;
                    (a + (a - tl) / 2).clamp(0, 255)
                } else {
                    (l + t - tl).clamp(0, 255)
                };
                out[c] = r[c].wrapping_add(p as u8);
            }
            row[x] = u32::from_le_bytes(out);
        }
    }

    #[test]
    fn vector_forms_match_the_spec() {
        for seed in 1..200u64 {
            let n = 1 + (seed as usize * 7) % 70;
            let top = noise(n + 1, seed);
            let row = noise(n + 1, seed ^ 0x9e37_79b9);
            for (from, to) in [(1, n + 1), (1, 2), (n.div_ceil(2), n + 1), (1, (n + 2) / 2)] {
                if from >= to {
                    continue;
                }
                for half in [false, true] {
                    let mut want = row.clone();
                    spec(&mut want, &top, from, to, half);
                    let mut got = row.clone();
                    let mut scalar = row.clone();
                    if half {
                        add_half_gradient(&mut got, &top, from, to);
                        add_half_gradient_scalar(&mut scalar, &top, from, to);
                    } else {
                        add_gradient(&mut got, &top, from, to);
                        add_gradient_scalar(&mut scalar, &top, from, to);
                    }
                    assert_eq!(got, want, "seed {seed} {from}..{to} half {half}");
                    assert_eq!(scalar, want, "scalar seed {seed} {from}..{to} half {half}");
                }
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn every_byte_triple_matches_the_spec() {
        // One pixel at a time: every left and top-left, and the four lanes of
        // the pixel above taking four top values at once.
        for l in 0..256u32 {
            for tl in 0..256u32 {
                for t in (0..256u32).step_by(4) {
                    let above = u32::from_le_bytes([t as u8, t as u8 + 1, t as u8 + 2, t as u8 + 3]);
                    let top = [tl * 0x0101_0101, above];
                    for half in [false, true] {
                        let row = [l * 0x0101_0101, 0x5a3c_f00f];
                        let mut want = row;
                        spec(&mut want, &top, 1, 2, half);
                        let mut got = row;
                        if half {
                            add_half_gradient(&mut got, &top, 1, 2);
                        } else {
                            add_gradient(&mut got, &top, 1, 2);
                        }
                        assert_eq!(got, want, "l {l} tl {tl} t {t} half {half}");
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "no left neighbour")]
    fn a_run_from_the_first_pixel_panics() {
        add_gradient(&mut [0; 4], &[0; 4], 0, 4);
    }

    #[test]
    #[should_panic(expected = "past the row")]
    fn a_run_past_the_row_panics() {
        add_half_gradient(&mut [0; 4], &[0; 3], 1, 4);
    }
}
