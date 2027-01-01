// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Swapping channels 0 and 2 of every pixel, as BGR to RGB, and the bytes of
//! little-endian samples on a big-endian machine.
//!
//! The layouts with three or four channels of one- or two-byte samples fit a
//! whole number of pixels in 48 bytes, so a 48-byte block is one fixed byte
//! permutation. The vector kernels apply it with a three-register table lookup
//! on aarch64 and with byte shuffles on x86_64 (SSSE3, checked at run time).
//! Elsewhere, and for the bytes after the last whole block, the block form in
//! plain Rust does it, which the compiler vectorises in 24-byte blocks, and a
//! per-pixel walk does any pixels left after that.

#![allow(unsafe_code)]

/// Swap channels 0 and 2 of every whole pixel of `buf`, whose pixels are `ch`
/// channels of `bps`-byte samples. Bytes after the last whole pixel are left
/// as they are, and fewer than three channels leave the buffer unchanged.
pub fn swap_rb(buf: &mut [u8], ch: usize, bps: usize) {
    if ch < 3 || bps == 0 {
        return;
    }
    let done = match (ch, bps) {
        (3, 1) | (4, 1) | (3, 2) | (4, 2) => vector(buf, ch, bps),
        _ => 0,
    };
    portable(&mut buf[done..], ch, bps);
}

/// Put `samples` of `size` bytes each, which a file stores little-endian, in
/// the order of the machine, or samples in the order of the machine in the
/// one such a file stores. Both are the same swap, and no work at all on a
/// little-endian machine. Bytes after the last whole sample are left as they
/// are.
#[inline(always)]
pub fn little_endian(samples: &mut [u8], size: usize) {
    if cfg!(target_endian = "big") {
        reverse_each(samples, size);
    }
}

/// Reverse the bytes of every `size`-byte sample.
fn reverse_each(samples: &mut [u8], size: usize) {
    match size {
        0 | 1 => {}
        2 => samples.as_chunks_mut::<2>().0.iter_mut().for_each(|s| s.reverse()),
        4 => samples.as_chunks_mut::<4>().0.iter_mut().for_each(|s| s.reverse()),
        _ => samples.chunks_exact_mut(size).for_each(<[u8]>::reverse),
    }
}

/// The block form, then a per-pixel walk for what is left.
fn portable(rest: &mut [u8], ch: usize, bps: usize) {
    let rest = match (ch, bps) {
        (3, 1) => swap_blocks::<3, 1>(rest),
        (4, 1) => swap_blocks::<4, 1>(rest),
        (3, 2) => swap_blocks::<3, 2>(rest),
        (4, 2) => swap_blocks::<4, 2>(rest),
        _ => rest,
    };
    for pixel in rest.chunks_exact_mut(ch * bps) {
        for k in 0..bps {
            pixel.swap(k, 2 * bps + k);
        }
    }
}

/// The source byte of every output byte of a 48-byte block of `ch`-channel
/// pixels with `bps`-byte samples. Channel 0 takes channel 2's bytes and
/// channel 2 channel 0's.
const fn permutation(ch: usize, bps: usize) -> [u8; 48] {
    let mut p = [0u8; 48];
    let mut j = 0;
    while j < 48 {
        let within = j % (ch * bps);
        p[j] = match within / bps {
            0 => (j + 2 * bps) as u8,
            2 => (j - 2 * bps) as u8,
            _ => j as u8,
        };
        j += 1;
    }
    p
}

/// The source byte of every output byte of a 16-byte block of 4-channel
/// pixels with `bps`-byte samples (`bps` 1 or 2). Every pixel stays inside its
/// own 16-byte vector.
const fn permutation16(bps: usize) -> [u8; 16] {
    let mut p = [0u8; 16];
    let mut j = 0;
    while j < 16 {
        let within = j % (4 * bps);
        p[j] = match within / bps {
            0 => (j + 2 * bps) as u8,
            2 => (j - 2 * bps) as u8,
            _ => j as u8,
        };
        j += 1;
    }
    p
}

/// The whole blocks of `buf` through the vector kernel, returning the bytes
/// done; 0 where there is no kernel.
fn vector(buf: &mut [u8], ch: usize, bps: usize) -> usize {
    match (ch, bps) {
        (4, 1) => blocks16(buf, &const { permutation16(1) }),
        (4, 2) => blocks16(buf, &const { permutation16(2) }),
        (3, 1) => blocks48(buf, &const { permutation(3, 1) }),
        _ => blocks48(buf, &const { permutation(3, 2) }),
    }
}

#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
fn blocks16(buf: &mut [u8], p: &[u8; 16]) -> usize {
    use std::arch::aarch64::*;
    let (chunks, _) = buf.as_chunks_mut::<16>();
    // SAFETY: NEON is part of the aarch64 baseline; each load and store moves
    // 16 bytes inside a 16-byte chunk or the 16-byte permutation.
    unsafe {
        let idx = vld1q_u8(p.as_ptr());
        for c in chunks.iter_mut() {
            let v = vld1q_u8(c.as_ptr());
            vst1q_u8(c.as_mut_ptr(), vqtbl1q_u8(v, idx));
        }
        chunks.len() * 16
    }
}

#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
fn blocks48(buf: &mut [u8], p: &[u8; 48]) -> usize {
    use std::arch::aarch64::*;
    let (chunks, _) = buf.as_chunks_mut::<48>();
    // SAFETY: NEON is part of the aarch64 baseline. Each load and store moves
    // 16 bytes inside a 48-byte chunk or the 48-byte permutation.
    unsafe {
        let idx = [vld1q_u8(p.as_ptr()), vld1q_u8(p.as_ptr().add(16)), vld1q_u8(p.as_ptr().add(32))];
        for c in chunks.iter_mut() {
            let t = uint8x16x3_t(vld1q_u8(c.as_ptr()), vld1q_u8(c.as_ptr().add(16)), vld1q_u8(c.as_ptr().add(32)));
            vst1q_u8(c.as_mut_ptr(), vqtbl3q_u8(t, idx[0]));
            vst1q_u8(c.as_mut_ptr().add(16), vqtbl3q_u8(t, idx[1]));
            vst1q_u8(c.as_mut_ptr().add(32), vqtbl3q_u8(t, idx[2]));
        }
        chunks.len() * 48
    }
}

#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
fn blocks16(buf: &mut [u8], p: &[u8; 16]) -> usize {
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present, checked above.
        let done = unsafe { blocks32_avx2(buf, p) };
        let tail = unsafe { blocks16_ssse3(&mut buf[done..], p) };
        return done + tail;
    }
    if std::is_x86_feature_detected!("ssse3") {
        // SAFETY: SSSE3 is present, checked above.
        return unsafe { blocks16_ssse3(buf, p) };
    }
    0
}

/// # Safety
///
/// The CPU must support AVX2.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "avx2")]
unsafe fn blocks32_avx2(buf: &mut [u8], p: &[u8; 16]) -> usize {
    use std::arch::x86_64::*;
    // SAFETY: reads the 16-byte permutation twice into both 128-bit lanes.
    let m128 = unsafe { _mm_loadu_si128(p.as_ptr().cast()) };
    let mask = _mm256_broadcastsi128_si256(m128);
    let (chunks, _) = buf.as_chunks_mut::<32>();
    for c in chunks.iter_mut() {
        // SAFETY: loads and stores 32 bytes inside the 32-byte chunk.
        unsafe {
            let v = _mm256_loadu_si256(c.as_ptr().cast());
            _mm256_storeu_si256(c.as_mut_ptr().cast(), _mm256_shuffle_epi8(v, mask));
        }
    }
    chunks.len() * 32
}

/// # Safety
///
/// The CPU must support SSSE3.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "ssse3")]
unsafe fn blocks16_ssse3(buf: &mut [u8], p: &[u8; 16]) -> usize {
    use std::arch::x86_64::*;
    // SAFETY: reads the 16-byte permutation.
    let mask = unsafe { _mm_loadu_si128(p.as_ptr().cast()) };
    let (chunks, _) = buf.as_chunks_mut::<16>();
    for c in chunks.iter_mut() {
        // SAFETY: loads and stores 16 bytes inside the 16-byte chunk.
        unsafe {
            let v = _mm_loadu_si128(c.as_ptr().cast());
            _mm_storeu_si128(c.as_mut_ptr().cast(), _mm_shuffle_epi8(v, mask));
        }
    }
    chunks.len() * 16
}

#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
fn blocks48(buf: &mut [u8], p: &[u8; 48]) -> usize {
    if !std::is_x86_feature_detected!("ssse3") {
        return 0;
    }
    // SAFETY: SSSE3 is present, checked above.
    unsafe { blocks48_ssse3(buf, p) }
}

/// # Safety
///
/// The CPU must support SSSE3.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "ssse3")]
unsafe fn blocks48_ssse3(buf: &mut [u8], p: &[u8; 48]) -> usize {
    use std::arch::x86_64::*;
    // Output register 0 takes only from input registers 0 and 1, register 2 only
    // from 1 and 2, and register 1 from all three.
    let mut m = [[[-128i8; 16]; 3]; 3];
    for (out, &src) in p.iter().enumerate() {
        m[out / 16][usize::from(src) / 16][out % 16] = (src % 16) as i8;
    }
    // SAFETY: each load reads 16 bytes of a mask array.
    let masks: [[__m128i; 3]; 3] = std::array::from_fn(|k| std::array::from_fn(|j| unsafe { _mm_loadu_si128(m[k][j].as_ptr().cast()) }));
    let (chunks, _) = buf.as_chunks_mut::<48>();
    for c in chunks.iter_mut() {
        // SAFETY: the loads and stores move 16 bytes inside the 48-byte chunk.
        unsafe {
            let x0 = _mm_loadu_si128(c.as_ptr().cast());
            let x1 = _mm_loadu_si128(c.as_ptr().add(16).cast());
            let x2 = _mm_loadu_si128(c.as_ptr().add(32).cast());
            let o0 = _mm_or_si128(_mm_shuffle_epi8(x0, masks[0][0]), _mm_shuffle_epi8(x1, masks[0][1]));
            let o1 = _mm_or_si128(
                _mm_or_si128(_mm_shuffle_epi8(x0, masks[1][0]), _mm_shuffle_epi8(x1, masks[1][1])),
                _mm_shuffle_epi8(x2, masks[1][2]),
            );
            let o2 = _mm_or_si128(_mm_shuffle_epi8(x1, masks[2][1]), _mm_shuffle_epi8(x2, masks[2][2]));
            _mm_storeu_si128(c.as_mut_ptr().cast(), o0);
            _mm_storeu_si128(c.as_mut_ptr().add(16).cast(), o1);
            _mm_storeu_si128(c.as_mut_ptr().add(32).cast(), o2);
        }
    }
    chunks.len() * 48
}

#[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar))))]
fn blocks16(_: &mut [u8], _: &[u8; 16]) -> usize {
    0
}

#[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar))))]
fn blocks48(_: &mut [u8], _: &[u8; 48]) -> usize {
    0
}

/// Byte masks over a 24-byte block of `ch`-channel pixels with `bps`-byte
/// samples, read as three little-endian words. Row 0 selects channel 0's bytes
/// in each word, row 2 channel 2's, and row 1 every other channel's.
const fn swap_masks(ch: usize, bps: usize) -> [[u64; 3]; 3] {
    let mut m = [[0u64; 3]; 3];
    let mut j = 0;
    while j < 24 {
        let row = match j % (ch * bps) / bps {
            0 => 0,
            2 => 2,
            _ => 1,
        };
        m[row][j / 8] |= 0xff << (8 * (j % 8));
        j += 1;
    }
    m
}

/// Swap channels 0 and 2 of every whole 24-byte block of `CH`-channel pixels
/// with `BPS`-byte samples, returning the bytes after the last whole block.
///
/// A block is one 192-bit integer in three words. Channel 0 takes the sample
/// `2 * BPS` bytes above it (a right shift), channel 2 the one below (a left
/// shift), and the other channels stay, each selected by a byte mask, with the
/// shifted bytes carried between words.
fn swap_blocks<const CH: usize, const BPS: usize>(buf: &mut [u8]) -> &mut [u8] {
    let [m0, keep, m2] = const { swap_masks(CH, BPS) };
    let s = 16 * BPS as u32;
    let (blocks, rest) = buf.as_chunks_mut::<24>();
    for b in blocks {
        let w0 = u64::from_le_bytes(b[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(b[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(b[16..24].try_into().unwrap());
        let o0 = (w0 & keep[0]) | (((w0 >> s) | (w1 << (64 - s))) & m0[0]) | ((w0 << s) & m2[0]);
        let o1 = (w1 & keep[1])
            | (((w1 >> s) | (w2 << (64 - s))) & m0[1])
            | (((w1 << s) | (w0 >> (64 - s))) & m2[1]);
        let o2 = (w2 & keep[2]) | ((w2 >> s) & m0[2]) | (((w2 << s) | (w1 >> (64 - s))) & m2[2]);
        b[0..8].copy_from_slice(&o0.to_le_bytes());
        b[8..16].copy_from_slice(&o1.to_le_bytes());
        b[16..24].copy_from_slice(&o2.to_le_bytes());
    }
    rest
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

    /// Samples stored little-endian are read as the numbers they stand for,
    /// whatever the order of the machine, and go back to what was stored.
    #[test]
    fn little_endian_samples_become_those_of_the_machine() {
        let stored = bytes(99, 8 * 5 + 1);
        let mut two = stored.clone();
        little_endian(&mut two, 2);
        for (got, want) in two.as_chunks::<2>().0.iter().zip(stored.as_chunks::<2>().0) {
            assert_eq!(u16::from_ne_bytes(*got), u16::from_le_bytes(*want));
        }
        let mut four = stored.clone();
        little_endian(&mut four, 4);
        for (got, want) in four.as_chunks::<4>().0.iter().zip(stored.as_chunks::<4>().0) {
            assert_eq!(u32::from_ne_bytes(*got), u32::from_le_bytes(*want));
        }
        let mut eight = stored.clone();
        little_endian(&mut eight, 8);
        for (got, want) in eight.as_chunks::<8>().0.iter().zip(stored.as_chunks::<8>().0) {
            assert_eq!(u64::from_ne_bytes(*got), u64::from_le_bytes(*want));
        }
        for (size, mut samples) in [(2, two), (4, four), (8, eight)] {
            little_endian(&mut samples, size);
            assert_eq!(samples, stored, "samples of {size} bytes");
        }
        // The swap itself, on a machine of either order.
        let mut samples = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        reverse_each(&mut samples, 2);
        assert_eq!(samples, [2, 1, 4, 3, 6, 5, 8, 7, 9]);
        reverse_each(&mut samples, 2);
        reverse_each(&mut samples, 4);
        assert_eq!(samples, [4, 3, 2, 1, 8, 7, 6, 5, 9]);
        reverse_each(&mut samples, 1);
        assert_eq!(samples, [4, 3, 2, 1, 8, 7, 6, 5, 9]);
    }

    #[test]
    fn every_layout_matches_the_per_pixel_swap() {
        for (ch, bps) in [(3, 1), (4, 1), (3, 2), (4, 2), (5, 1), (3, 4), (6, 2)] {
            for n in 0..if cfg!(miri) { 120 } else { 300 } {
                let original = bytes(n as u64 * 31 + ch as u64, n);
                let mut want = original.clone();
                for pixel in want.chunks_exact_mut(ch * bps) {
                    for k in 0..bps {
                        pixel.swap(k, 2 * bps + k);
                    }
                }
                let mut got = original.clone();
                swap_rb(&mut got, ch, bps);
                assert_eq!(got, want, "ch {ch} bps {bps} len {n}");
            }
        }
        let mut two = bytes(7, 100);
        let before = two.clone();
        swap_rb(&mut two, 2, 1);
        assert_eq!(two, before, "two channels have nothing to swap");
    }
}
