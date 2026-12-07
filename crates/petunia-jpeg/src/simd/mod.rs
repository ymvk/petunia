// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The IDCT and colour conversion, in vector form where the CPU has one.
//!
//! aarch64 always has NEON; x86_64 uses AVX2 when the CPU reports it. A vector
//! kernel does the whole block, or a prefix of the row, and the scalar twin
//! does the rest, so each function here gives exactly the scalar result.
//! Building with `--cfg petunia_force_scalar` keeps every call scalar.
//!
//! Upsampling has no kernel. The compiler vectorises the scalar loops, and
//! hand-written ones measured no faster.

use crate::color;

#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
mod neon;
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
use neon as vector;

#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
mod avx2;
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
use avx2 as vector;

/// Without a vector unit every kernel declines and the scalar twin does it all.
#[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar))))]
mod vector {
    pub(crate) fn idct(_: &[i32; 64], _: &mut [u8], _: usize) -> bool {
        false
    }
    pub(crate) fn idct_masked(_: &[i32; 64], _: usize, _: &mut [u8], _: usize) -> bool {
        false
    }
    pub(crate) fn idct_sparse(_: &[i32; 64], _: &mut [u8], _: usize) -> bool {
        false
    }
    pub(crate) fn ycc_to_rgb(_: &[u8], _: &[u8], _: &[u8], _: &mut [u8]) -> usize {
        0
    }
    pub(crate) fn interleave3(_: &[u8], _: &[u8], _: &[u8], _: &mut [u8]) -> usize {
        0
    }
    pub(crate) fn gray_to_rgb(_: &[u8], _: &mut [u8]) -> usize {
        0
    }
    pub(crate) fn upsample_v2(_: &[u8], _: &[u8], _: &mut [u8]) -> usize {
        0
    }
    pub(crate) fn upsample_h2_pairs(_: &[u8], _: usize, _: usize, _: &mut [u8]) -> usize {
        0
    }
}

/// [`crate::idct::idct`].
#[inline]
pub(crate) fn idct(c: &mut [i32; 64], out: &mut [u8], stride: usize) {
    if !vector::idct(c, out, stride) {
        crate::idct::idct(c, out, stride);
    }
}

/// [`crate::idct::idct`] guided by the caller's bitmask `used` of coded
/// coefficient indices (`(used & 32) == 0` skips rows 4..7, `(used & 4) == 0`
/// skips columns 4..7).
#[inline]
pub(crate) fn idct_masked(c: &mut [i32; 64], used: usize, out: &mut [u8], stride: usize) {
    if !vector::idct_masked(c, used, out, stride) {
        crate::idct::idct(c, out, stride);
    }
}

/// [`crate::idct::idct`] for a block that is mostly zero, as chroma blocks
/// are. The vector form skips the zero half of the rows or columns where it
/// can; luma blocks are mostly full, and the test would cost them time.
#[inline]
pub(crate) fn idct_chroma(c: &mut [i32; 64], out: &mut [u8], stride: usize) {
    if !vector::idct_sparse(c, out, stride) {
        crate::idct::idct(c, out, stride);
    }
}

/// Bit-exact 8-bit vertical triangle filter, returning bytes handled.
#[inline]
pub(crate) fn upsample_v2(cur: &[u8], near: &[u8], out: &mut [u8]) -> usize {
    vector::upsample_v2(cur, near, out)
}

/// Bit-exact 8-bit horizontal triangle filter on interior samples, returning
/// input samples handled.
#[inline]
pub(crate) fn upsample_h2_pairs(input: &[u8], i0: usize, i1: usize, out: &mut [u8]) -> usize {
    vector::upsample_h2_pairs(input, i0, i1, out)
}

/// [`color::ycc_to_rgb`].
pub(crate) fn ycc_to_rgb(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8]) {
    let n = vector::ycc_to_rgb(y, cb, cr, out);
    color::ycc_to_rgb(&y[n..], &cb[n..], &cr[n..], &mut out[3 * n..]);
}

/// [`color::interleave3`].
pub(crate) fn interleave3(a: &[u8], b: &[u8], c: &[u8], out: &mut [u8]) {
    let n = vector::interleave3(a, b, c, out);
    color::interleave3(&a[n..], &b[n..], &c[n..], &mut out[3 * n..]);
}

/// [`color::gray_to_rgb`].
pub(crate) fn gray_to_rgb(y: &[u8], out: &mut [u8]) {
    let n = vector::gray_to_rgb(y, out);
    color::gray_to_rgb(&y[n..], &mut out[3 * n..]);
}

/// Run `f(a, b)`, the entropy decode of a scan, compiled for BMI1, BMI2 and
/// LZCNT where the CPU has them, whose shifts and bit counts take one
/// instruction each without tying up the flags or a fixed shift register;
/// `f` as it is elsewhere. `f` must be an `#[inline(always)]` function, not a
/// closure, so that its body is what the features compile.
#[inline(always)]
pub(crate) fn entropy<A, B, R, F: FnOnce(A, B) -> R>(a: A, b: B, f: F) -> R {
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    if bits::available() {
        return bits::run(a, b, f);
    }
    f(a, b)
}

#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
mod bits {
    #![allow(unsafe_code)]

    /// Whether the CPU has BMI1, BMI2 and LZCNT. The standard library caches
    /// the answer.
    #[inline]
    pub(super) fn available() -> bool {
        std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            && std::is_x86_feature_detected!("lzcnt")
    }

    /// `f(a, b)` in a body compiled with the three features.
    #[inline(always)]
    pub(super) fn run<A, B, R, F: FnOnce(A, B) -> R>(a: A, b: B, f: F) -> R {
        // SAFETY: the caller checked `available`.
        unsafe { with_features(a, b, f) }
    }

    #[target_feature(enable = "bmi1,bmi2,lzcnt")]
    unsafe fn with_features<A, B, R, F: FnOnce(A, B) -> R>(a: A, b: B, f: F) -> R {
        f(a, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reproducible byte stream.
    fn bytes(seed: u64, n: usize) -> Vec<u8> {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u8
            })
            .collect()
    }

    #[test]
    fn idct_matches_the_scalar_twin() {
        // Coefficients from small to far beyond what a valid stream holds, so
        // the wrapping and the clamp are both exercised.
        let mut stride_out = vec![0u8; 7 * 13 + 8];
        for seed in 0..if cfg!(miri) { 40 } else { 20_000u64 } {
            let b = bytes(seed, 256);
            let scale = [1i32, 8, 64, 1024, 1 << 20][seed as usize % 5];
            let mut c = [0i32; 64];
            for (k, v) in c.iter_mut().enumerate() {
                let raw = i32::from_le_bytes([b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]]);
                *v = if scale == 1 << 20 { raw } else { raw % scale };
            }
            let mut want = vec![0u8; 7 * 13 + 8];
            crate::idct::idct(&mut c.clone(), &mut want, 13);
            stride_out.fill(0);
            idct(&mut c.clone(), &mut stride_out, 13);
            assert_eq!(stride_out, want, "seed {seed}");
            // The sparse form on the full block and on each zero pattern its
            // shortcuts test for: the bottom rows, the right columns, both.
            for k in 0..4 {
                let mut s = c;
                for (i, v) in s.iter_mut().enumerate() {
                    let (row, col) = (i / 8, i % 8);
                    let zero = match k {
                        1 => row >= 4,
                        2 => col >= 4,
                        3 => row >= 4 || col >= 4,
                        _ => false,
                    };
                    if zero {
                        *v = 0;
                    }
                }
                let mut want = vec![0u8; 7 * 13 + 8];
                crate::idct::idct(&mut s.clone(), &mut want, 13);
                stride_out.fill(0);
                idct_chroma(&mut s, &mut stride_out, 13);
                assert_eq!(stride_out, want, "seed {seed} sparse {k}");
            }
        }
    }

    #[test]
    fn colour_matches_the_scalar_twin() {
        for n in 0..if cfg!(miri) { 40 } else { 100 } {
            let (y, cb, cr) = (bytes(3 * n as u64, n), bytes(3 * n as u64 + 1, n), bytes(3 * n as u64 + 2, n));
            let mut want = vec![0u8; 3 * n];
            let mut got = vec![0u8; 3 * n];
            color::ycc_to_rgb(&y, &cb, &cr, &mut want);
            ycc_to_rgb(&y, &cb, &cr, &mut got);
            assert_eq!(got, want, "ycc {n}");
            color::interleave3(&y, &cb, &cr, &mut want);
            interleave3(&y, &cb, &cr, &mut got);
            assert_eq!(got, want, "interleave {n}");
            color::gray_to_rgb(&y, &mut want);
            gray_to_rgb(&y, &mut got);
            assert_eq!(got, want, "gray {n}");
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "2^24 pixels")]
    fn ycc_matches_the_scalar_twin_on_every_triple() {
        // All 2^24 inputs, 256 luma values per row.
        let y: Vec<u8> = (0..=255).collect();
        let mut want = vec![0u8; 768];
        let mut got = vec![0u8; 768];
        for cb in 0..=255u8 {
            for cr in 0..=255u8 {
                color::ycc_to_rgb(&y, &[cb; 256], &[cr; 256], &mut want);
                ycc_to_rgb(&y, &[cb; 256], &[cr; 256], &mut got);
                assert_eq!(got, want, "cb {cb} cr {cr}");
            }
        }
    }
}
