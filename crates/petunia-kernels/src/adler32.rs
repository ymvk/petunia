// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The Adler-32 checksum of RFC 1950.
//!
//! Over a run of `n` bytes the two sums move as `b += n * a + Σ (n - i) d[i]`
//! and `a += Σ d[i]`, so a block of bytes needs only its plain sum and its sum
//! weighted by distance from the block's end. The vector kernels form both for
//! 32 bytes at a time, with widening multiplies by the weights 32 down to 1 on
//! aarch64, and with `vpmaddubsw` and a byte-sum instruction on x86_64 with
//! AVX2. Where the CPU has the dot products, UDOT on aarch64 takes 64 bytes at
//! a time, four 16-byte dots a run, and `vpdpbusd` (AVX-512 VNNI on 32-byte
//! registers) on x86_64 takes 128, four 32-byte runs a step. All are checked at
//! run time. A block stays short enough that no lane overflows before the sums
//! are reduced modulo 65521.
//! Elsewhere, and for the bytes after the last whole run, the same two sums
//! come from plain loops the compiler vectorises.

#![allow(unsafe_code)]

const MOD: u32 = 65521;

/// The most bytes the sums take before a reduction, a multiple of 32 below
/// the 5552 that keeps `b` inside 32 bits.
const BLOCK: usize = 5536;

/// The Adler-32 of `data` continued from the checksum `adler` (1 to start).
pub fn adler32(adler: u32, data: &[u8]) -> u32 {
    let (mut a, mut b) = (adler & 0xffff, adler >> 16);
    let done = vector_all(data, &mut a, &mut b);
    portable_tail(&data[done..], &mut a, &mut b);
    b << 16 | a
}

/// Finish any bytes left after the vector kernels, reducing once per [`BLOCK`].
fn portable_tail(data: &[u8], a: &mut u32, b: &mut u32) {
    if data.is_empty() {
        return;
    }
    if data.len() < 32 {
        let (mut a32, mut b32) = (*a, *b);
        for &d in data {
            a32 += u32::from(d);
            b32 += a32;
        }
        *a = a32 % MOD;
        *b = b32 % MOD;
        return;
    }
    for block in data.chunks(BLOCK) {
        portable(block, a, b);
    }
}

/// `data` into `a` and `b`, both below [`MOD`] on entry and on return.
///
/// Over a chunk of `n` bytes `x[k]`, `b` gains `n a` plus `(n - k) x[k]`, so
/// a chunk is two sums the compiler vectorises, of the bytes and of the bytes
/// weighted by their index. The weighted sum of 4096 bytes fits in 32 bits,
/// and a sum of 256 bytes in 16.
fn portable(data: &[u8], a: &mut u32, b: &mut u32) {
    let (mut a64, mut b64) = (u64::from(*a), u64::from(*b));
    for chunk in data.chunks(4096) {
        let mut weighted = 0u32;
        for (k, &x) in (0u16..).zip(chunk) {
            weighted += u32::from(k) * u32::from(x);
        }
        let sum: u64 = chunk.chunks(256).map(|part| u64::from(part.iter().map(|&x| u16::from(x)).sum::<u16>())).sum();
        let n = chunk.len() as u64;
        b64 = (b64 + n * a64 + n * sum - u64::from(weighted)) % u64::from(MOD);
        a64 = (a64 + sum) % u64::from(MOD);
    }
    (*a, *b) = (a64 as u32, b64 as u32);
}

/// The plain Rust form, a byte at a time, which is the oracle the kernels are
/// checked against.
#[cfg(test)]
fn adler32_scalar(adler: u32, data: &[u8]) -> u32 {
    let (mut a, mut b) = (adler & 0xffff, adler >> 16);
    for &d in data {
        a = (a + u32::from(d)) % MOD;
        b = (b + a) % MOD;
    }
    b << 16 | a
}

/// All whole 32-byte runs of `data` into `a` and `b`, reducing every [`BLOCK`]
/// bytes; returns the bytes taken.
///
/// Each 32-byte run adds its bytes into 32 16-bit column sums, with no
/// multiplies in the loop (173 runs of 0xff is 44,115, which fits in 16 bits).
/// The column sums are weighted by 32 down to 1 once at the end of the block.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
fn vector_all(data: &[u8], a: &mut u32, b: &mut u32) -> usize {
    if data.len() >= 64 && std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: the dot-product instructions were checked at run time.
        return unsafe { vector_dotprod(data, a, b) };
    }
    vector_neon(data, a, b)
}

/// The bytes a dot-product block takes before a reduction, a multiple of 64
/// below the 5552 that keeps `b` inside 32 bits.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
const DOT_BLOCK: usize = 5504;

/// `acc` plus the dot products of the four-byte groups of `a` and `b`, lane
/// by lane. This is the UDOT instruction, written out because its intrinsic
/// is newer than the crate's minimum Rust.
///
/// # Safety
///
/// The CPU has the dot-product instructions, and the caller is compiled with
/// them (`#[target_feature(enable = "dotprod")]`).
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
#[inline(always)]
unsafe fn udot(
    mut acc: std::arch::aarch64::uint32x4_t,
    a: std::arch::aarch64::uint8x16_t,
    b: std::arch::aarch64::uint8x16_t,
) -> std::arch::aarch64::uint32x4_t {
    // SAFETY: the caller's; UDOT reads and writes only these registers.
    unsafe {
        std::arch::asm!(
            "udot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    acc
}

/// All whole 64-byte runs of `data` into `a` and `b` by dot products, four
/// 16-byte loads a run, each dotted with the weights 64 down to 1 for `b`'s
/// weighted sum and with ones for the byte sum, each in its own register so
/// no dot product waits on another. Returns the bytes taken.
///
/// # Safety
///
/// The CPU has the dot-product instructions.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
#[target_feature(enable = "dotprod")]
unsafe fn vector_dotprod(data: &[u8], a: &mut u32, b: &mut u32) -> usize {
    use std::arch::aarch64::*;
    let whole = data.len() & !63;
    const W: [u8; 64] = {
        let mut w = [0u8; 64];
        let mut i = 0;
        while i < 64 {
            w[i] = 64 - i as u8;
            i += 1;
        }
        w
    };
    let w: [uint8x16_t; 4] = std::array::from_fn(|k| unsafe { vld1q_u8(W[16 * k..].as_ptr()) });
    let ones = vdupq_n_u8(1);
    let zero = vdupq_n_u32(0);
    let (mut a32, mut b32) = (*a, *b);
    for block in data[..whole].chunks(DOT_BLOCK) {
        let (runs, _) = block.as_chunks::<64>();
        let (mut s, mut wt) = ([zero; 4], [zero; 4]);
        let mut before = zero;
        for r in runs {
            let d: [uint8x16_t; 4] = std::array::from_fn(|k| unsafe { vld1q_u8(r[16 * k..].as_ptr()) });
            before = vaddq_u32(before, vaddq_u32(vaddq_u32(s[0], s[1]), vaddq_u32(s[2], s[3])));
            for k in 0..4 {
                // SAFETY: this function is compiled with the dot-product
                // instructions, which the caller checked for.
                (s[k], wt[k]) = unsafe { (udot(s[k], d[k], ones), udot(wt[k], d[k], w[k])) };
            }
        }
        let sum = |v: [uint32x4_t; 4]| u64::from(vaddvq_u32(vaddq_u32(vaddq_u32(v[0], v[1]), vaddq_u32(v[2], v[3]))));
        let n = runs.len() as u64;
        let (sm, bf, wsum) = (sum(s), u64::from(vaddvq_u32(before)), sum(wt));
        let b64 = u64::from(b32) + 64 * n * u64::from(a32) + 64 * bf + wsum;
        a32 = ((u64::from(a32) + sm) % u64::from(MOD)) as u32;
        b32 = (b64 % u64::from(MOD)) as u32;
    }
    (*a, *b) = (a32, b32);
    whole
}

/// [`vector_all`] without the dot-product instructions.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
fn vector_neon(data: &[u8], a: &mut u32, b: &mut u32) -> usize {
    use std::arch::aarch64::*;
    let whole = data.len() & !31;
    if whole == 0 {
        return 0;
    }
    const W: [u16; 32] = {
        let mut w = [0u16; 32];
        let mut i = 0;
        while i < 32 {
            w[i] = 32 - i as u16;
            i += 1;
        }
        w
    };
    // SAFETY: NEON is part of the aarch64 baseline; each load reads 16 bytes
    // of a 32-byte run or of the weights.
    unsafe {
        let w = [
            vld1q_u16(W.as_ptr()),
            vld1q_u16(W.as_ptr().add(8)),
            vld1q_u16(W.as_ptr().add(16)),
            vld1q_u16(W.as_ptr().add(24)),
        ];
        let (mut a32, mut b32) = (*a, *b);
        for block in data[..whole].chunks(BLOCK) {
            let (runs, _) = block.as_chunks::<32>();
            let zero16 = vdupq_n_u16(0);
            let (mut c0, mut c1, mut c2, mut c3) = (zero16, zero16, zero16, zero16);
            let (mut sums, mut before) = (vdupq_n_u32(0), vdupq_n_u32(0));
            for r in runs {
                let lo = vld1q_u8(r.as_ptr());
                let hi = vld1q_u8(r.as_ptr().add(16));
                before = vaddq_u32(before, sums);
                sums = vpadalq_u16(sums, vaddq_u16(vpaddlq_u8(lo), vpaddlq_u8(hi)));
                c0 = vaddw_u8(c0, vget_low_u8(lo));
                c1 = vaddw_high_u8(c1, lo);
                c2 = vaddw_u8(c2, vget_low_u8(hi));
                c3 = vaddw_high_u8(c3, hi);
            }
            let mut wt = vmull_u16(vget_low_u16(c0), vget_low_u16(w[0]));
            wt = vmlal_high_u16(wt, c0, w[0]);
            wt = vmlal_u16(wt, vget_low_u16(c1), vget_low_u16(w[1]));
            wt = vmlal_high_u16(wt, c1, w[1]);
            wt = vmlal_u16(wt, vget_low_u16(c2), vget_low_u16(w[2]));
            wt = vmlal_high_u16(wt, c2, w[2]);
            wt = vmlal_u16(wt, vget_low_u16(c3), vget_low_u16(w[3]));
            wt = vmlal_high_u16(wt, c3, w[3]);
            let n = runs.len() as u64;
            let (s, bf, wsum) = (u64::from(vaddvq_u32(sums)), u64::from(vaddvq_u32(before)), u64::from(vaddvq_u32(wt)));
            let b64 = u64::from(b32) + 32 * n * u64::from(a32) + 32 * bf + wsum;
            a32 = ((u64::from(a32) + s) % u64::from(MOD)) as u32;
            b32 = (b64 % u64::from(MOD)) as u32;
        }
        (*a, *b) = (a32, b32);
    }
    whole
}

#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
fn vector_all(data: &[u8], a: &mut u32, b: &mut u32) -> usize {
    if data.len() < 32 {
        return 0;
    }
    if data.len() >= 128
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx512vnni")
    {
        // SAFETY: AVX2, AVX-512F, AVX-512VL and AVX-512 VNNI are present,
        // checked above.
        let done = unsafe { vector_vnni(data, a, b) };
        return done + unsafe { vector_avx2(&data[done..], a, b) };
    }
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present, checked above.
        return unsafe { vector_avx2(data, a, b) };
    }
    if std::is_x86_feature_detected!("ssse3") {
        // SAFETY: SSSE3 is present, checked above.
        return unsafe { vector_ssse3(data, a, b) };
    }
    0
}

/// # Safety
///
/// The CPU must support AVX2.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "avx2")]
unsafe fn vector_avx2(data: &[u8], a: &mut u32, b: &mut u32) -> usize {
    use std::arch::x86_64::*;
    let whole = data.len() & !31;
    let weights = _mm256_setr_epi8(
        32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3,
        2, 1,
    );
    let ones = _mm256_set1_epi16(1);
    let zero = _mm256_setzero_si256();
    let (mut a32, mut b32) = (*a, *b);
    for block in data[..whole].chunks(BLOCK) {
        let (runs, _) = block.as_chunks::<32>();
        let (mut sums, mut before, mut weighted) = (zero, zero, zero);
        for r in runs {
            // SAFETY: reads the 32 bytes of the run.
            let d = unsafe { _mm256_loadu_si256(r.as_ptr().cast()) };
            before = _mm256_add_epi64(before, sums);
            sums = _mm256_add_epi64(sums, _mm256_sad_epu8(d, zero));
            weighted = _mm256_add_epi32(weighted, _mm256_madd_epi16(_mm256_maddubs_epi16(d, weights), ones));
        }
        let lanes64 = |v: __m256i| -> u64 {
            let mut x = [0u64; 4];
            // SAFETY: stores 32 bytes into the 32-byte array.
            unsafe { _mm256_storeu_si256(x.as_mut_ptr().cast(), v) };
            x.iter().sum()
        };
        let lanes32 = |v: __m256i| -> u64 {
            let mut x = [0u32; 8];
            // SAFETY: stores 32 bytes into the 32-byte array.
            unsafe { _mm256_storeu_si256(x.as_mut_ptr().cast(), v) };
            x.iter().map(|&v| u64::from(v)).sum()
        };
        let n = runs.len() as u64;
        let (s, bf, wt) = (lanes64(sums), lanes64(before), lanes32(weighted));
        let b64 = u64::from(b32) + 32 * n * u64::from(a32) + 32 * bf + wt;
        a32 = ((u64::from(a32) + s) % u64::from(MOD)) as u32;
        b32 = (b64 % u64::from(MOD)) as u32;
    }
    (*a, *b) = (a32, b32);
    whole
}

/// The bytes a VNNI block takes before a reduction, a whole number of
/// 128-byte steps. Every lane stays far inside 32 bits.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
const VNNI_BLOCK: usize = 5504;

/// All whole 128-byte steps of `data` into `a` and `b`, four 32-byte runs a
/// step. `vpdpbusd` multiplies each run by the weights 32 down to 1 and adds
/// the products in four-byte groups into the run's own register, and `vpsadbw`
/// sums each run's bytes into its own register. Over `g` steps of four runs
/// whose byte sums are `s0..s3`, `b` gains `128 g a` for the bytes before,
/// `128` times the sum before each step, `32 (3 s0 + 2 s1 + s2)` within the
/// steps, and the weighted sums; returns the bytes taken.
///
/// The registers are 32 bytes wide and there is one multiply per 32 bytes.
/// Wider registers, or a second multiply per run in place of `vpsadbw`, made
/// this function faster alone and whole zlib decodes slower.
///
/// # Safety
///
/// The CPU must support AVX2, AVX-512VL and AVX-512 VNNI.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "avx2,avx512f,avx512vl,avx512vnni")]
unsafe fn vector_vnni(data: &[u8], a: &mut u32, b: &mut u32) -> usize {
    use std::arch::x86_64::*;
    let whole = data.len() & !127;
    let weights = _mm256_setr_epi8(
        32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3,
        2, 1,
    );
    let zero = _mm256_setzero_si256();
    // The sums are folded by explicit 16-byte steps, so the compiler widens
    // nothing here to 64-byte registers.
    let lanes64 = |v: __m256i| -> u64 {
        let x = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        (_mm_cvtsi128_si64(x) as u64).wrapping_add(_mm_extract_epi64::<1>(x) as u64)
    };
    let lanes32 = |v: __m256i| -> u64 {
        let x = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let x = _mm_add_epi32(x, _mm_unpackhi_epi64(x, x));
        let x = _mm_add_epi32(x, _mm_shuffle_epi32::<1>(x));
        u64::from(_mm_cvtsi128_si32(x) as u32)
    };
    let (mut a32, mut b32) = (*a, *b);
    for block in data[..whole].chunks(VNNI_BLOCK) {
        let (steps, _) = block.as_chunks::<128>();
        let (mut sums, mut wt) = ([zero; 4], [zero; 4]);
        let mut before = zero;
        for step in steps {
            before = _mm256_add_epi64(
                before,
                _mm256_add_epi64(_mm256_add_epi64(sums[0], sums[1]), _mm256_add_epi64(sums[2], sums[3])),
            );
            for (k, r) in step.as_chunks::<32>().0.iter().enumerate() {
                // SAFETY: reads the 32 bytes of the run.
                let d = unsafe { _mm256_loadu_si256(r.as_ptr().cast()) };
                sums[k] = _mm256_add_epi64(sums[k], _mm256_sad_epu8(d, zero));
                wt[k] = _mm256_dpbusd_epi32(wt[k], d, weights);
            }
        }
        let (s0, s1, s2, s3) = (lanes64(sums[0]), lanes64(sums[1]), lanes64(sums[2]), lanes64(sums[3]));
        let w = lanes32(_mm256_add_epi32(_mm256_add_epi32(wt[0], wt[1]), _mm256_add_epi32(wt[2], wt[3])));
        let g = steps.len() as u64;
        let b64 = u64::from(b32) + 128 * g * u64::from(a32) + 128 * lanes64(before) + 32 * (3 * s0 + 2 * s1 + s2) + w;
        a32 = ((u64::from(a32) + s0 + s1 + s2 + s3) % u64::from(MOD)) as u32;
        b32 = (b64 % u64::from(MOD)) as u32;
    }
    (*a, *b) = (a32, b32);
    whole
}

/// # Safety
///
/// The CPU must support SSSE3.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "ssse3")]
unsafe fn vector_ssse3(data: &[u8], a: &mut u32, b: &mut u32) -> usize {
    use std::arch::x86_64::*;
    let whole = data.len() & !31;
    let w_lo = _mm_setr_epi8(32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17);
    let w_hi = _mm_setr_epi8(16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1);
    let ones = _mm_set1_epi16(1);
    let zero = _mm_setzero_si128();
    let (mut a32, mut b32) = (*a, *b);
    for block in data[..whole].chunks(BLOCK) {
        let (runs, _) = block.as_chunks::<32>();
        let (mut sums, mut before, mut weighted) = (zero, zero, zero);
        for r in runs {
            // SAFETY: reads the 32 bytes of the run in two 16-byte loads.
            let lo = unsafe { _mm_loadu_si128(r.as_ptr().cast()) };
            let hi = unsafe { _mm_loadu_si128(r.as_ptr().add(16).cast()) };
            before = _mm_add_epi64(before, sums);
            sums = _mm_add_epi64(sums, _mm_add_epi64(_mm_sad_epu8(lo, zero), _mm_sad_epu8(hi, zero)));
            let p = _mm_add_epi16(_mm_maddubs_epi16(lo, w_lo), _mm_maddubs_epi16(hi, w_hi));
            weighted = _mm_add_epi32(weighted, _mm_madd_epi16(p, ones));
        }
        let lanes64 = |v: __m128i| -> u64 {
            let mut x = [0u64; 2];
            // SAFETY: stores 16 bytes into the 16-byte array.
            unsafe { _mm_storeu_si128(x.as_mut_ptr().cast(), v) };
            x[0] + x[1]
        };
        let lanes32 = |v: __m128i| -> u64 {
            let mut x = [0u32; 4];
            // SAFETY: stores 16 bytes into the 16-byte array.
            unsafe { _mm_storeu_si128(x.as_mut_ptr().cast(), v) };
            x.iter().map(|&v| u64::from(v)).sum()
        };
        let n = runs.len() as u64;
        let (s, bf, wt) = (lanes64(sums), lanes64(before), lanes32(weighted));
        let b64 = u64::from(b32) + 32 * n * u64::from(a32) + 32 * bf + wt;
        a32 = ((u64::from(a32) + s) % u64::from(MOD)) as u32;
        b32 = (b64 % u64::from(MOD)) as u32;
    }
    (*a, *b) = (a32, b32);
    whole
}

#[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar))))]
fn vector_all(_: &[u8], _: &mut u32, _: &mut u32) -> usize {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_byte_at_a_time_form() {
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let total = if cfg!(miri) { 12_000 } else { 70_000 };
        let data: Vec<u8> = (0..total)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 40) as u8
            })
            .collect();
        let lens: Vec<usize> = if cfg!(miri) {
            (0..70).chain([5535, 5536, 5537, 11_072, 11_073]).collect()
        } else {
            (0..300).chain([5535, 5536, 5537, 11_072, 11_073, 70_000]).collect()
        };
        for n in lens {
            for start in [1u32, 0xffff_fff0 % (MOD << 16), 0x1234_5678 % (MOD << 16)] {
                assert_eq!(adler32(start, &data[..n]), adler32_scalar(start, &data[..n]), "len {n} start {start:#x}");
            }
        }
        // All 0xff, the case that grows the sums fastest.
        let ones = vec![0xffu8; if cfg!(miri) { 12_000 } else { 100_000 }];
        assert_eq!(adler32(1, &ones), adler32_scalar(1, &ones));
        // RFC 1950's reference value for "Wikipedia".
        assert_eq!(adler32(1, b"Wikipedia"), 0x11e6_0398);
    }
}
