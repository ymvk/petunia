// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The word copies of the Snappy and BloscLZ kernels.
//!
//! A match copy writes its first 16 bytes from the 16 at its start through a
//! byte shuffle that, under 16 back, repeats the period. That is one load, a
//! shuffle and a store whatever the distance, so a short match takes no
//! branch on it.
//! NEON has the shuffle on every aarch64 CPU, and SSSE3 on x86-64 where the
//! CPU reports it. Elsewhere the copy goes by distance in plain words.

#![allow(unsafe_code)]

/// How a kernel moves bytes, in the plain words every CPU has or through a
/// vector shuffle, NEON's or SSSE3's.
pub(crate) trait Words {
    /// Copy the `len` bytes `dist` back from `op` to `op`, in whole words
    /// that may write up to 15 bytes past them.
    ///
    /// # Safety
    ///
    /// `dist` is at least 1, `op - dist` to `op + len + 15` lies inside one
    /// live, initialised allocation that is writable from `op`, and the CPU
    /// has the type's features.
    unsafe fn copy_match(op: *mut u8, dist: usize, len: usize);
}

/// For each distance up to 16, the byte shuffle that repeats a period of
/// that many bytes over 16, and the longest run of whole periods in 16
/// bytes. From 16 the shuffle keeps the bytes as they are.
const SHUFFLES: [([u8; 16], usize); 17] = {
    let mut t = [([0u8; 16], 16usize); 17];
    let mut d = 1;
    while d <= 16 {
        let mut j = 0;
        while j < 16 {
            t[d].0[j] = (j % d) as u8;
            j += 1;
        }
        t[d].1 = 16 - 16 % d;
        d += 1;
    }
    t
};

/// The match copy through a 16-byte shuffle, given the vector load, table
/// shuffle and store of one instruction set as `$load`, `$shuffle` and
/// `$store`. Past the first 16 bytes the match goes on in 16-byte words that read
/// only bytes before the ones they write, or, under 16 back, stores the
/// shuffled word again at every multiple of the period that 16 bytes hold.
#[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar)))]
macro_rules! shuffled_copy {
    ($op:expr, $dist:expr, $len:expr, $load:expr, $shuffle:expr, $store:expr) => {{
        let (op, dist, len): (*mut u8, usize, usize) = ($op, $dist, $len);
        let from = op.sub(dist);
        let (pattern, step) = &SHUFFLES[dist.min(16)];
        // Under 16 back the load runs past `op`, into bytes the shuffle drops.
        let v = $shuffle($load(from), $load(pattern.as_ptr()));
        $store(op, v);
        if len > 16 {
            if dist >= 16 {
                let mut k = 16;
                loop {
                    $store(op.add(k), $load(from.add(k)));
                    k += 16;
                    if k >= len {
                        break;
                    }
                }
            } else {
                let mut k = *step;
                loop {
                    $store(op.add(k), v);
                    k += step;
                    if k >= len {
                        break;
                    }
                }
            }
        }
    }};
}

/// The NEON shuffle, which every aarch64 CPU has.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
pub(crate) struct Neon;

#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
impl Words for Neon {
    #[inline(always)]
    unsafe fn copy_match(op: *mut u8, dist: usize, len: usize) {
        use std::arch::aarch64::{vld1q_u8, vqtbl1q_u8, vst1q_u8};
        // SAFETY: the caller's, for every word: the loads read within
        // `op - dist .. op + len + 15` and the stores write within
        // `op .. op + len + 15`.
        unsafe { shuffled_copy!(op, dist, len, |p: *const u8| vld1q_u8(p), |v, m| vqtbl1q_u8(v, m), |p: *mut u8, v| vst1q_u8(p, v)) }
    }
}

/// The SSSE3 shuffle, for x86-64 CPUs that report it.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
pub(crate) struct Ssse3;

#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
impl Words for Ssse3 {
    #[inline(always)]
    unsafe fn copy_match(op: *mut u8, dist: usize, len: usize) {
        use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_shuffle_epi8, _mm_storeu_si128};
        // SAFETY: the caller's, for every word as for NEON above, and the
        // caller's CPU has SSSE3.
        unsafe {
            shuffled_copy!(
                op,
                dist,
                len,
                |p: *const u8| _mm_loadu_si128(p.cast::<__m128i>()),
                |v, m| _mm_shuffle_epi8(v, m),
                |p: *mut u8, v| _mm_storeu_si128(p.cast::<__m128i>(), v)
            )
        }
    }
}

/// Plain words, for every CPU. They are left unused where NEON is always there.
#[cfg_attr(all(target_arch = "aarch64", not(petunia_force_scalar)), allow(dead_code))]
pub(crate) struct Plain;

/// For each period `d` below 8, the mask of `d` bytes in a little-endian
/// word; the multiplier, with a 1 bit at every multiple of `8 d`, that repeats
/// them across the word; and `8 mod d`, the phase at which the period stands
/// at a word's end. The copies the multiplier makes never carry into each
/// other.
#[cfg_attr(all(target_arch = "aarch64", not(petunia_force_scalar)), allow(dead_code))]
const PERIODS: [(u64, u64, u32); 8] = {
    let mut t = [(0u64, 0u64, 0u32); 8];
    let mut d = 1;
    while d < 8 {
        let mut times = 0u64;
        let mut k = 0;
        while 8 * d * k < 64 {
            times |= 1 << (8 * d * k);
            k += 1;
        }
        t[d] = ((1u64 << (8 * d)) - 1, times, (8 % d) as u32);
        d += 1;
    }
    t
};

impl Words for Plain {
    /// From 16 back each 16-byte word reads only bytes before the one it
    /// writes; from 8, each 8-byte word. A shorter period is read once and
    /// repeated in two registers, holding 16 bytes of the pattern from its
    /// start, stored at every multiple of the period 16 bytes hold.
    #[inline(always)]
    unsafe fn copy_match(op: *mut u8, dist: usize, len: usize) {
        // SAFETY: the caller's, for every word below, which reads within
        // `op - dist .. op + len + 15` and writes within `op .. op + len + 15`.
        unsafe {
            let from = op.sub(dist);
            let mut k = 0;
            if dist >= 16 {
                loop {
                    copy::<16>(from.add(k), op.add(k));
                    k += 16;
                    if k >= len {
                        break;
                    }
                }
            } else if dist >= 8 {
                loop {
                    copy::<8>(from.add(k), op.add(k));
                    k += 8;
                    if k >= len {
                        break;
                    }
                }
            } else {
                let (mask, times, r) = PERIODS[dist];
                // The word read runs past `op` into bytes the mask drops.
                let p = u64::from_le(from.cast::<u64>().read_unaligned()) & mask;
                let lo = p.wrapping_mul(times).to_le();
                // The period turned to start where the second word does.
                let turned = ((p >> (8 * r)) | (p << (8 * (dist as u32 - r)))) & mask;
                let hi = turned.wrapping_mul(times).to_le();
                let step = SHUFFLES[dist].1;
                loop {
                    op.add(k).cast::<u64>().write_unaligned(lo);
                    op.add(k + 8).cast::<u64>().write_unaligned(hi);
                    k += step;
                    if k >= len {
                        break;
                    }
                }
            }
        }
    }
}

/// Copy the `N` bytes at `from` to `to`.
///
/// # Safety
///
/// Both ranges lie inside live allocations, `to`'s one writable, and they do
/// not overlap.
#[inline(always)]
pub(crate) unsafe fn copy<const N: usize>(from: *const u8, to: *mut u8) {
    // The x86-64 baseline counts an unaligned 16-byte move as slow and copies
    // in 8-byte moves; every x86-64 has SSE2, which moves 16 at full speed on
    // current cores.
    #[cfg(target_arch = "x86_64")]
    if N.is_multiple_of(16) {
        use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_storeu_si128};
        let mut k = 0;
        while k < N {
            // SAFETY: the caller's, for each 16 bytes of the ranges.
            unsafe { _mm_storeu_si128(to.add(k).cast::<__m128i>(), _mm_loadu_si128(from.add(k).cast::<__m128i>())) };
            k += 16;
        }
        return;
    }
    // SAFETY: the caller's.
    unsafe { std::ptr::copy_nonoverlapping(from, to, N) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each kind of words against a byte-by-byte copy, at every distance to
    /// 40 and length to 140, from different starting bytes.
    fn agrees<W: Words>() {
        let (dists, lens) = if cfg!(miri) { (20, 40) } else { (40, 140) };
        for dist in 1..dists {
            for len in 1..lens {
                let start: Vec<u8> = (0..dist + 7).map(|b| (b * 37 + 11) as u8).collect();
                let mut want = start.clone();
                want.resize(dist + 7 + len, 0);
                for k in 0..len {
                    want[dist + 7 + k] = want[7 + k];
                }
                let mut got = start.clone();
                got.resize(dist + 7 + len + 15, 0xEE);
                // SAFETY: `got` holds `dist + 7` bytes before the match and
                // 15 after it, and the CPU has `W`'s features (checked by the
                // callers).
                unsafe { W::copy_match(got.as_mut_ptr().add(dist + 7), dist, len) };
                assert_eq!(got[..want.len()], want[..], "dist {dist} len {len}");
            }
        }
    }

    #[test]
    fn plain_words_copy_as_bytes_do() {
        agrees::<Plain>();
    }

    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    #[test]
    fn neon_words_copy_as_bytes_do() {
        agrees::<Neon>();
    }

    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    #[test]
    fn ssse3_words_copy_as_bytes_do() {
        if std::is_x86_feature_detected!("ssse3") {
            agrees::<Ssse3>();
        }
    }
}
