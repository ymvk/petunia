// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Hardware-accelerated CRC-32C (Castagnoli) and IEEE CRC-32 checksums.
//!
//! A buffer of a few hundred bytes or more is split into blocks, each run in
//! one loop by two kinds of unit at once. Carry-less multiplies fold its first
//! part, sixteen bytes a register in several registers side by side, while
//! three streams of the CRC instruction take the rest. The parts' registers
//! are then moved to the block's end and summed. The multiplies are
//! `pclmulqdq` on x86_64, in 32-byte registers where the CPU has VPCLMULQDQ,
//! and PMULL (`aes`) on aarch64, with EOR3 (`sha3`) to sum three registers in
//! one step; everything is checked at run time. 64-byte registers made the
//! folds faster alone and whole decodes slower, so none are used. What is left after the blocks is folded alone, and the shortest
//! buffers take the CRC instruction alone. That instruction is SSE4.2's on
//! x86_64, which knows only CRC-32C, so x86_64 folds IEEE CRC-32 without
//! streams and takes its last register to 32 bits by a Barrett step. On
//! aarch64 the instruction does both CRCs. Everything else, and `--cfg
//! petunia_force_scalar`, uses slicing-by-8 tables.
//!
//! Folding rests on the CRC being a remainder modulo the polynomial `P`.
//! Sixteen bytes `X` followed by `d` more bytes leave the same remainder as
//! any sixteen bytes congruent to `X x^(8 d)` in their place, and the two
//! 64-bit halves of `X` times `x^(8 d + 64) mod P` and `x^(8 d) mod P` are
//! such bytes. The halves and the constants are bit-reflected, as the CRC's
//! bytes are, so each constant is `x^(e - 1) mod P` reflected and moved to
//! the top half of its 64-bit lane, the product's one-bit shift taken up by
//! the `- 1`. A CRC register moves on over `n` zero bytes the same way, as its
//! product with `x^(8 n - 33) mod P` run through the CRC instruction from 0,
//! which adds `x^32` of its own and the product's one.

#![allow(unsafe_code)]

/// Reflected Castagnoli polynomial (CRC-32C).
const POLY_C: u32 = 0x82f6_3b78;
/// Reflected IEEE 802.3 polynomial (gzip CRC-32).
const POLY_IEEE: u32 = 0xedb8_8320;

const fn make_tables(poly: u32) -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ poly } else { c >> 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut j = 1;
    while j < 8 {
        let mut i = 0;
        while i < 256 {
            let prev = t[j - 1][i];
            t[j][i] = (prev >> 8) ^ t[0][(prev & 0xff) as usize];
            i += 1;
        }
        j += 1;
    }
    t
}

static TABLES_C: [[u32; 256]; 8] = make_tables(POLY_C);

/// The Castagnoli polynomial in normal bit order, `x^32` implied.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
const NORMAL_C: u32 = 0x1edc_6f41;

/// `a b mod P` for the polynomial `P` (normal bit order, `x^32` implied).
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
const fn mul_mod(a: u32, b: u32, poly: u32) -> u32 {
    let mut p = 0u64;
    let mut i = 0;
    while i < 32 {
        if b >> i & 1 != 0 {
            p ^= (a as u64) << i;
        }
        i += 1;
    }
    let mut i = 63;
    while i >= 32 {
        if p >> i & 1 != 0 {
            p ^= (1 << 32 | poly as u64) << (i - 32);
        }
        i -= 1;
    }
    p as u32
}

/// `x^e mod P`, by squaring.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
const fn x_pow_mod(mut e: u32, poly: u32) -> u32 {
    let (mut r, mut base) = (1u32, 2u32);
    while e > 0 {
        if e & 1 != 0 {
            r = mul_mod(r, base, poly);
        }
        base = mul_mod(base, base, poly);
        e >>= 1;
    }
    r
}

/// The IEEE polynomial in normal bit order, `x^32` implied.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
const NORMAL_IEEE: u32 = 0x04c1_1db7;

/// The fold constant for a 64-bit half that the fold moves `e` bits on,
/// `x^(e - 1) mod P` bit-reflected into the top 32 bits of the lane.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
const fn fold_key_p(e: u32, poly: u32) -> u64 {
    (x_pow_mod(e - 1, poly).reverse_bits() as u64) << 32
}



/// The constant that moves a CRC register on over `n` zero bytes. Multiplied
/// by the register and the product run through the CRC instruction from 0,
/// it gives the register times `x^(8 n)`. The instruction adds `x^33` (`x^32`
/// of its own, one of the reflected product), hence `x^(8 n - 33)`.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
const fn shift_key_p(n: u32, poly: u32) -> u64 {
    x_pow_mod(8 * n - 33, poly).reverse_bits() as u64
}



/// The shift keys of a fused block whose three scalar streams take `stream`
/// bytes each. They move the vector part's register past the three streams,
/// and the first two streams past those after them.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
const fn block_shifts(stream: u32) -> [u64; 3] {
    block_shifts_p(stream, NORMAL_C)
}

/// [`block_shifts`] for the polynomial `poly`.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
const fn block_shifts_p(stream: u32, poly: u32) -> [u64; 3] {
    [shift_key_p(3 * stream, poly), shift_key_p(2 * stream, poly), shift_key_p(stream, poly)]
}

/// [`block_shifts`] for blocks of 0 to `N - 1` rounds of `stream` bytes a
/// stream (row 0 unused).
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
const fn shift_table<const N: usize>(stream: u32) -> [[u64; 3]; N] {
    shift_table_p(stream, NORMAL_C)
}

/// [`shift_table`] for the polynomial `poly`.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
const fn shift_table_p<const N: usize>(stream: u32, poly: u32) -> [[u64; 3]; N] {
    let mut t = [[0u64; 3]; N];
    let mut r = 1;
    while r < N {
        t[r] = block_shifts_p(stream * r as u32, poly);
        r += 1;
    }
    t
}

/// The two constants that fold a 16-byte register `d` bytes on, for its low
/// and high halves.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
const fn fold_keys(d: u32) -> [u64; 2] {
    fold_keys_p(d, NORMAL_C)
}

/// `floor(x^64 / P)` for `P = x^32 + poly` (normal bit order), its 33
/// coefficients reflected with `x^32` in bit 0. It is the Barrett constant
/// that takes a 64-bit remainder to 32 bits.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
const fn barrett_mu(poly: u32) -> u64 {
    let p = 1u128 << 32 | poly as u128;
    let (mut r, mut q) = (1u128 << 64, 0u64);
    let mut d = 64;
    while d >= 32 {
        if r >> d & 1 != 0 {
            q |= 1 << (d - 32);
            r ^= p << (d - 32);
        }
        d -= 1;
    }
    q.reverse_bits() >> 31
}

/// [`fold_keys`] for the polynomial `poly`.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
const fn fold_keys_p(d: u32, poly: u32) -> [u64; 2] {
    [fold_key_p(8 * d + 64, poly), fold_key_p(8 * d, poly)]
}
static TABLES_IEEE: [[u32; 256]; 8] = make_tables(POLY_IEEE);

/// Compute the CRC-32C (Castagnoli) checksum of `data`.
pub fn crc32c(data: &[u8]) -> u32 {
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    if std::is_x86_feature_detected!("sse4.2") {
        if data.len() >= x86::FOLD_MIN && std::is_x86_feature_detected!("pclmulqdq") {
            let avx512 = std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512vl");
            let wide = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("vpclmulqdq");
            if wide && data.len() >= x86::WIDE_MIN {
                // SAFETY: SSE4.2, PCLMULQDQ, AVX2 and VPCLMULQDQ support
                // were checked at run time, and the length is at least the
                // fold's minimum.
                return unsafe { !x86::crc32c_fused_wide(!0, data) };
            }
            if avx512 {
                // SAFETY: SSE4.2, PCLMULQDQ, AVX-512F and AVX-512VL support
                // were checked at run time, and the length is at least the
                // fold's minimum.
                return unsafe { !x86::crc32c_fused_tern(!0, data) };
            }
            // SAFETY: SSE4.2 and PCLMULQDQ support were checked at run time,
            // and the length is at least the fold's minimum.
            return unsafe { !x86::crc32c_fused(!0, data) };
        }
        // SAFETY: SSE4.2 support was checked at run time.
        return unsafe { x86::crc32c_sse42(data) };
    }
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    if std::arch::is_aarch64_feature_detected!("crc") {
        if data.len() >= arm::FOLD_MIN && arm::has_pmull() {
            if std::arch::is_aarch64_feature_detected!("sha3") {
                // SAFETY: CRC, PMULL (`aes`) and EOR3 (`sha3`) support were
                // checked at run time, and the length is at least the fold's
                // minimum.
                return unsafe { !arm::crc32c_fused(!0, data) };
            }
            if data.len() >= arm::PLAIN_MIN {
                // SAFETY: CRC and PMULL (`aes`) support were checked at run
                // time, and the length is past the fold's minimum.
                return unsafe { !arm::crc32c_fused_plain(!0, data) };
            }
            // SAFETY: CRC and PMULL (`aes`) support were checked at run time,
            // and the length is at least the fold's minimum.
            return unsafe { arm::crc32c_fold(data) };
        }
        // SAFETY: ARMv8 CRC support was checked at run time.
        return unsafe { arm::crc32c_hw(data) };
    }
    slice8(&TABLES_C, data)
}

/// Compute the IEEE CRC-32 checksum of `data`, as used in gzip trailers.
pub fn crc32(data: &[u8]) -> u32 {
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    if data.len() >= x86::IEEE_FOLD_MIN
        && std::is_x86_feature_detected!("pclmulqdq")
        && std::is_x86_feature_detected!("sse4.1")
    {
        let wide = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("vpclmulqdq");
        let avx512 = std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512vl");
        if wide && data.len() >= x86::IEEE_WIDE_MIN {
            // SAFETY: PCLMULQDQ, SSE4.1, AVX2 and VPCLMULQDQ support were
            // checked at run time, and the length is at least the fold's
            // minimum.
            return unsafe { !x86::crc32_fold_wide(!0, data) };
        }
        if avx512 {
            // SAFETY: PCLMULQDQ, SSE4.1, AVX-512F and AVX-512VL support were
            // checked at run time, and the length is at least the fold's
            // minimum.
            return unsafe { !x86::crc32_fold_tern(!0, data) };
        }
        // SAFETY: PCLMULQDQ and SSE4.1 support were checked at run time, and
        // the length is at least the fold's minimum.
        return unsafe { !x86::crc32_fold(!0, data) };
    }
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    if std::arch::is_aarch64_feature_detected!("crc") {
        if data.len() >= arm::FOLD_MIN && arm::has_pmull() {
            if std::arch::is_aarch64_feature_detected!("sha3") {
                // SAFETY: CRC, PMULL (`aes`) and EOR3 (`sha3`) support were
                // checked at run time, and the length is at least the fold's
                // minimum.
                return unsafe { !arm::crc32_fused(!0, data) };
            }
            if data.len() >= arm::PLAIN_MIN {
                // SAFETY: CRC and PMULL (`aes`) support were checked at run
                // time, and the length is past the fold's minimum.
                return unsafe { !arm::crc32_fused_plain(!0, data) };
            }
            // SAFETY: CRC and PMULL (`aes`) support were checked at run time,
            // and the length is at least the fold's minimum.
            return unsafe { !arm::crc32_fold(!0, data) };
        }
        // SAFETY: ARMv8 CRC support was checked at run time.
        return unsafe { arm::crc32_hw(data) };
    }
    slice8(&TABLES_IEEE, data)
}

/// Portable slicing-by-8 CRC loop shared by both polynomials.
fn slice8(t: &[[u32; 256]; 8], data: &[u8]) -> u32 {
    !slice8_from(t, !0, data)
}

/// [`slice8`] from the uninverted state `c`, returning the state.
fn slice8_from(t: &[[u32; 256]; 8], mut c: u32, data: &[u8]) -> u32 {
    let (blocks, rest) = data.as_chunks::<8>();
    for b in blocks {
        let lo = c ^ u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        c = t[7][(lo & 0xff) as usize]
            ^ t[6][((lo >> 8) & 0xff) as usize]
            ^ t[5][((lo >> 16) & 0xff) as usize]
            ^ t[4][(lo >> 24) as usize]
            ^ t[3][b[4] as usize]
            ^ t[2][b[5] as usize]
            ^ t[1][b[6] as usize]
            ^ t[0][b[7] as usize];
    }
    for &b in rest {
        c = (c >> 8) ^ t[0][((c ^ u32::from(b)) & 0xff) as usize];
    }
    c
}

#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
mod x86 {
    use std::arch::x86_64::*;

    /// The registers folded side by side, and the shortest buffer folded.
    const LANES: usize = 4;
    pub(super) const FOLD_MIN: usize = 16 * LANES;
    const KEYS_ROUND: [u64; 2] = super::fold_keys(16 * LANES as u32);
    const KEYS_ONE: [u64; 2] = super::fold_keys(16);

    /// `a ^ b ^ c`, as one ternary-logic instruction when `TERN` (AVX-512VL).
    #[inline(always)]
    unsafe fn xor3<const TERN: bool>(a: __m128i, b: __m128i, c: __m128i) -> __m128i {
        unsafe { if TERN { _mm_ternarylogic_epi64::<0x96>(a, b, c) } else { _mm_xor_si128(_mm_xor_si128(a, b), c) } }
    }

    /// One register `d` bytes on, xored into `next`.
    #[inline(always)]
    unsafe fn fold_t<const TERN: bool>(x: __m128i, keys: __m128i, next: __m128i) -> __m128i {
        unsafe {
            let lo = _mm_clmulepi64_si128::<0x00>(x, keys);
            let hi = _mm_clmulepi64_si128::<0x11>(x, keys);
            xor3::<TERN>(lo, hi, next)
        }
    }

    #[inline(always)]
    unsafe fn fold(x: __m128i, keys: __m128i, next: __m128i) -> __m128i {
        unsafe { fold_t::<false>(x, keys, next) }
    }

    /// The two keys of `fold_keys(d)` in a register.
    #[inline(always)]
    fn keys(d: [u64; 2]) -> __m128i {
        // SAFETY: SSE2 is part of the x86_64 baseline.
        unsafe { _mm_set_epi64x(d[1] as i64, d[0] as i64) }
    }

    /// The bytes each of a fused block's three scalar streams takes a round.
    /// The multiplies and the CRC instruction run on different ports, eight
    /// multiplies against nine 8-byte CRC steps a round.
    const STREAM: usize = 24;
    /// A round's bytes with sixteen-byte registers and with 32-byte ones
    /// (VPCLMULQDQ), each wide register holding two of the round's
    /// sixteen-byte blocks.
    const NARROW_ROUND: usize = 16 * LANES + 3 * STREAM;
    const WIDE_ROUND: usize = 32 * LANES + 3 * STREAM;
    /// The rounds of a long block, for big buffers, and the most and fewest
    /// of a block sized to what is left.
    const LONG: usize = 512;
    const SHORT_MAX: usize = 63;
    const SHORT_MIN: usize = 2;
    pub(super) const WIDE_MIN: usize = SHORT_MIN * WIDE_ROUND;
    const SHIFTS_LONG: [u64; 3] = super::block_shifts((STREAM * LONG) as u32);
    const SHIFTS: [[u64; 3]; SHORT_MAX + 1] = super::shift_table(STREAM as u32);
    /// The fold keys of the wide blocks, a round on and the distances the
    /// fold-downs take registers and lanes onto the last.
    const KEYS_WIDE: [u64; 2] = super::fold_keys(32 * LANES as u32);
    const K32: [u64; 2] = super::fold_keys(32);
    const K64: [u64; 2] = super::fold_keys(64);
    const K96: [u64; 2] = super::fold_keys(96);

    /// `c` times `x^(8 n)` for the `n` of `key`.
    #[inline(always)]
    unsafe fn shift(c: u32, key: u64) -> u32 {
        unsafe {
            let p = _mm_clmulepi64_si128::<0x00>(_mm_cvtsi32_si128(c as i32), _mm_cvtsi64_si128(key as i64));
            _mm_crc32_u64(0, _mm_cvtsi128_si64(p) as u64) as u32
        }
    }

    /// Three scalar streams one round on.
    #[inline(always)]
    fn streams(c: &mut [u64; 3], s: [&[u8; STREAM]; 3]) {
        for (c, s) in c.iter_mut().zip(s) {
            let (w, _) = s.as_chunks::<8>();
            // SAFETY: called only from the fused blocks, whose callers have
            // checked for SSE4.2.
            unsafe {
                *c = _mm_crc32_u64(*c, u64::from_le_bytes(w[0]));
                *c = _mm_crc32_u64(*c, u64::from_le_bytes(w[1]));
                *c = _mm_crc32_u64(*c, u64::from_le_bytes(w[2]));
            }
        }
    }

    /// A fused block's three streams, round by round.
    #[inline(always)]
    fn stream_rounds(s: &[u8], rounds: usize) -> impl Iterator<Item = [&[u8; STREAM]; 3]> {
        let (s1, s) = s.split_at(STREAM * rounds);
        let (s2, s3) = s.split_at(STREAM * rounds);
        let (a, b, c) = (s1.as_chunks::<STREAM>().0, s2.as_chunks::<STREAM>().0, s3.as_chunks::<STREAM>().0);
        a.iter().zip(b).zip(c).map(|((a, b), c)| [a, b, c])
    }

    /// The fused block's combination of the vector register `x`, finished, and
    /// the three streams, each moved to the block's end.
    #[inline(always)]
    unsafe fn combine(x: __m128i, c: [u64; 3], keys: &[u64; 3]) -> u32 {
        unsafe {
            let cv = _mm_crc32_u64(_mm_crc32_u64(0, _mm_cvtsi128_si64(x) as u64), _mm_extract_epi64::<1>(x) as u64);
            shift(cv as u32, keys[0]) ^ shift(c[0] as u32, keys[1]) ^ shift(c[1] as u32, keys[2]) ^ c[2] as u32
        }
    }

    /// Fused blocks over `data` from state `c`, `block(c, b, rounds, keys)`
    /// doing one. Long blocks come first, then blocks sized to what is left.
    /// Returns the state and what is left.
    #[inline(always)]
    unsafe fn blocks(
        mut c: u32,
        mut data: &[u8],
        round: usize,
        block: impl Fn(u32, &[u8], usize, &[u64; 3]) -> u32,
    ) -> (u32, &[u8]) {
        while data.len() >= LONG * round {
            let (b, rest) = data.split_at(LONG * round);
            c = block(c, b, LONG, &SHIFTS_LONG);
            data = rest;
        }
        while data.len() >= SHORT_MIN * round {
            let r = (data.len() / round).min(SHORT_MAX);
            let (b, rest) = data.split_at(r * round);
            c = block(c, b, r, &SHIFTS[r]);
            data = rest;
        }
        (c, data)
    }

    /// CRC-32C state `c` (uninverted) on over `data`, at least [`FOLD_MIN`]
    /// bytes, in fused blocks of sixteen-byte registers and then a plain fold
    /// of the rest.
    ///
    /// # Safety
    ///
    /// The CPU has SSE4.2 and PCLMULQDQ.
    #[target_feature(enable = "sse4.2,pclmulqdq")]
    pub(super) unsafe fn crc32c_fused(c: u32, data: &[u8]) -> u32 {
        let (c, rest) = unsafe { blocks(c, data, NARROW_ROUND, |c, b, r, k| fused_block::<false>(c, b, r, k)) };
        unsafe { finish(c, rest) }
    }

    /// [`crc32c_fused`] with each fold's two xors as one ternary-logic
    /// instruction.
    ///
    /// # Safety
    ///
    /// The CPU has SSE4.2, PCLMULQDQ, AVX-512F and AVX-512VL.
    #[target_feature(enable = "sse4.2,pclmulqdq,avx512f,avx512vl")]
    pub(super) unsafe fn crc32c_fused_tern(c: u32, data: &[u8]) -> u32 {
        let (c, rest) = unsafe { blocks(c, data, NARROW_ROUND, |c, b, r, k| fused_block::<true>(c, b, r, k)) };
        unsafe { finish(c, rest) }
    }

    /// What is left after the whole blocks, folded or by the CRC instruction.
    #[target_feature(enable = "sse4.2,pclmulqdq")]
    #[inline]
    unsafe fn finish(mut c: u32, rest: &[u8]) -> u32 {
        if rest.len() >= FOLD_MIN {
            return unsafe { fold_from(c, rest) };
        }
        for ch in rest.as_chunks::<8>().0 {
            c = _mm_crc32_u64(c.into(), u64::from_le_bytes(*ch)) as u32;
        }
        for &b in rest.as_chunks::<8>().1 {
            c = _mm_crc32_u8(c, b);
        }
        c
    }

    /// One fused block of `rounds` rounds of sixteen-byte registers from
    /// state `c`, `keys_shift` its shift keys.
    #[inline(always)]
    unsafe fn fused_block<const TERN: bool>(c: u32, b: &[u8], rounds: usize, keys_shift: &[u64; 3]) -> u32 {
        debug_assert_eq!(b.len(), rounds * NARROW_ROUND);
        unsafe {
            let load = |b: &[u8; 16]| _mm_loadu_si128(b.as_ptr().cast());
            let (v, s) = b.split_at(16 * LANES * rounds);
            let (vr, _) = v.as_chunks::<{ 16 * LANES }>();
            let (round, one) = (keys(KEYS_ROUND), keys(KEYS_ONE));
            let mut acc: [__m128i; LANES] = std::array::from_fn(|k| load(&vr[0].as_chunks::<16>().0[k]));
            acc[0] = _mm_xor_si128(acc[0], _mm_cvtsi32_si128(c as i32));
            let mut cs = [0u64; 3];
            let mut st = stream_rounds(s, rounds);
            streams(&mut cs, st.next().unwrap());
            for (vv, ss) in vr[1..].iter().zip(st) {
                let (blocks, _) = vv.as_chunks::<16>();
                for (a, blk) in acc.iter_mut().zip(blocks) {
                    *a = fold_t::<TERN>(*a, round, load(blk));
                }
                streams(&mut cs, ss);
            }
            let mut x = acc[0];
            for &a in &acc[1..] {
                x = fold_t::<TERN>(x, one, a);
            }
            combine(x, cs, keys_shift)
        }
    }

    /// [`crc32c_fused`] with 32-byte registers for the vector part, then the
    /// sixteen-byte blocks for what is left.
    ///
    /// # Safety
    ///
    /// The CPU has SSE4.2, PCLMULQDQ, AVX2 and VPCLMULQDQ.
    #[target_feature(enable = "sse4.2,pclmulqdq,avx2,vpclmulqdq")]
    pub(super) unsafe fn crc32c_fused_wide(c: u32, data: &[u8]) -> u32 {
        let (c, rest) = unsafe { blocks(c, data, WIDE_ROUND, |c, b, r, k| fused_block_wide(c, b, r, k)) };
        unsafe { crc32c_fused(c, rest) }
    }

    /// Two folds of the same distance in a 32-byte register, its two products
    /// summed.
    #[inline(always)]
    unsafe fn fold256(x: __m256i, keys: __m256i) -> __m256i {
        unsafe {
            _mm256_xor_si256(_mm256_clmulepi64_epi128::<0x00>(x, keys), _mm256_clmulepi64_epi128::<0x11>(x, keys))
        }
    }

    /// One fused block of `rounds` rounds of 32-byte registers from state
    /// `c`, `keys_shift` its shift keys.
    #[target_feature(enable = "sse4.2,pclmulqdq,avx2,vpclmulqdq")]
    #[inline]
    unsafe fn fused_block_wide(c: u32, b: &[u8], rounds: usize, keys_shift: &[u64; 3]) -> u32 {
        debug_assert_eq!(b.len(), rounds * WIDE_ROUND);
        let load = |b: &[u8; 32]| unsafe { _mm256_loadu_si256(b.as_ptr().cast()) };
        let wide = |d: [u64; 2]| _mm256_broadcastsi128_si256(keys(d));
        let (v, s) = b.split_at(32 * LANES * rounds);
        let (vr, _) = v.as_chunks::<{ 32 * LANES }>();
        let round = wide(KEYS_WIDE);
        let mut acc: [__m256i; LANES] = std::array::from_fn(|k| load(&vr[0].as_chunks::<32>().0[k]));
        acc[0] = _mm256_xor_si256(acc[0], _mm256_zextsi128_si256(_mm_cvtsi32_si128(c as i32)));
        let mut cs = [0u64; 3];
        let mut st = stream_rounds(s, rounds);
        streams(&mut cs, st.next().unwrap());
        for (vv, ss) in vr[1..].iter().zip(st) {
            let (blocks, _) = vv.as_chunks::<32>();
            for (a, blk) in acc.iter_mut().zip(blocks) {
                *a = _mm256_xor_si256(unsafe { fold256(*a, round) }, load(blk));
            }
            streams(&mut cs, ss);
        }
        // Registers 0, 1 and 2 on by 96, 64 and 32 bytes onto register 3, then
        // its low half on by 16 bytes onto its high half.
        let y = unsafe {
            _mm256_xor_si256(
                _mm256_xor_si256(fold256(acc[0], wide(K96)), fold256(acc[1], wide(K64))),
                _mm256_xor_si256(fold256(acc[2], wide(K32)), acc[3]),
            )
        };
        let x = unsafe { fold(_mm256_castsi256_si128(y), keys(KEYS_ONE), _mm256_extracti128_si256::<1>(y)) };
        unsafe { combine(x, cs, keys_shift) }
    }

    /// CRC-32C state `c` (uninverted) on over `data`, at least [`FOLD_MIN`]
    /// bytes, by folding.
    ///
    /// # Safety
    ///
    /// The CPU has SSE4.2 and PCLMULQDQ.
    #[target_feature(enable = "sse4.2,pclmulqdq")]
    unsafe fn fold_from(c: u32, data: &[u8]) -> u32 {
        debug_assert!(data.len() >= FOLD_MIN);
        let load = |b: &[u8; 16]| unsafe { _mm_loadu_si128(b.as_ptr().cast()) };
        let (blocks, tail) = data.as_chunks::<16>();
        let (rounds, rest) = blocks.as_chunks::<LANES>();
        let (round, one) = (keys(KEYS_ROUND), keys(KEYS_ONE));
        // The register's starting value goes into the first four bytes.
        let mut acc: [__m128i; LANES] = std::array::from_fn(|k| load(&rounds[0][k]));
        acc[0] = _mm_xor_si128(acc[0], _mm_cvtsi32_si128(c as i32));
        for r in &rounds[1..] {
            for k in 0..LANES {
                acc[k] = unsafe { fold(acc[k], round, load(&r[k])) };
            }
        }
        let mut x = acc[0];
        for &a in &acc[1..] {
            x = unsafe { fold(x, one, a) };
        }
        for b in rest {
            x = unsafe { fold(x, one, load(b)) };
        }
        let mut c = _mm_crc32_u64(0, _mm_cvtsi128_si64(x) as u64);
        c = _mm_crc32_u64(c, _mm_extract_epi64::<1>(x) as u64);
        let mut c = c as u32;
        for &b in tail {
            c = _mm_crc32_u8(c, b);
        }
        c
    }

    /// The IEEE CRC-32's fold keys, as those above for CRC-32C. x86 has no CRC
    /// instruction for it, so the last register and the bytes after it go
    /// through the tables.
    const I_ONE: [u64; 2] = super::fold_keys_p(16, super::NORMAL_IEEE);
    const I_32: [u64; 2] = super::fold_keys_p(32, super::NORMAL_IEEE);
    const I_64: [u64; 2] = super::fold_keys_p(64, super::NORMAL_IEEE);
    const I_96: [u64; 2] = super::fold_keys_p(96, super::NORMAL_IEEE);
    const I_128: [u64; 2] = super::fold_keys_p(128, super::NORMAL_IEEE);
    /// The shortest buffer folded in 32-byte registers, two rounds of four.
    pub(super) const IEEE_WIDE_MIN: usize = 2 * 32 * LANES;

    /// The constants of the IEEE CRC-32's reduction. They move lanes on by 96
    /// and 64 bits, then come the Barrett constant and the polynomial without
    /// `x^32`, both reflected.
    const I_BITS_96: u64 = super::fold_key_p(96, super::NORMAL_IEEE);
    const I_BITS_64: u64 = super::fold_key_p(64, super::NORMAL_IEEE);
    const I_MU: u64 = super::barrett_mu(super::NORMAL_IEEE);
    const I_POLY: u64 = super::NORMAL_IEEE.reverse_bits() as u64;

    /// The carry-less product of two 64-bit words, the low 64 bits.
    #[inline(always)]
    unsafe fn clmul_lo(a: u64, b: u64) -> u64 {
        unsafe {
            _mm_cvtsi128_si64(_mm_clmulepi64_si128::<0x00>(_mm_cvtsi64_si128(a as i64), _mm_cvtsi64_si128(b as i64)))
                as u64
        }
    }

    /// The IEEE CRC-32 state after the sixteen bytes of `x`, from state 0. The
    /// low lane moves on by 96 bits onto the high one moved to bits 32 to 95,
    /// the top 32 bits of what is left on by 64 onto its low 64, and a Barrett
    /// step takes the 64 bits to 32. The quotient is the top 32 bits of the
    /// remainder times `floor(x^64 / P)`, and the remainder's low 32 bits less
    /// the quotient times `P` is the state.
    #[inline(always)]
    unsafe fn reduce_ieee(x: __m128i) -> u32 {
        unsafe {
            let a = _mm_xor_si128(
                _mm_clmulepi64_si128::<0x00>(x, _mm_cvtsi64_si128(I_BITS_96 as i64)),
                _mm_slli_si128::<4>(_mm_srli_si128::<8>(x)),
            );
            let b = _mm_xor_si128(_mm_clmulepi64_si128::<0x00>(a, _mm_cvtsi64_si128(I_BITS_64 as i64)), a);
            let b = _mm_extract_epi64::<1>(b) as u64;
            let q = clmul_lo(b & 0xffff_ffff, I_MU) & 0xffff_ffff;
            ((b >> 32) ^ (clmul_lo(q, I_POLY) >> 31 & 0xffff_ffff)) as u32
        }
    }

    /// The IEEE CRC-32 state after the sixteen bytes of `x` and then `tail`,
    /// from state 0.
    #[inline(always)]
    fn finish_ieee(x: __m128i, tail: &[u8]) -> u32 {
        // SAFETY: called only from the folds, whose callers checked for
        // PCLMULQDQ and SSE4.1.
        let c = unsafe { reduce_ieee(x) };
        super::slice8_from(&super::TABLES_IEEE, c, tail)
    }

    /// Sixteen-byte blocks after a fold, then the finish.
    #[inline(always)]
    unsafe fn ieee_rest(mut x: __m128i, rest: &[u8]) -> u32 {
        let (blocks, tail) = rest.as_chunks::<16>();
        for b in blocks {
            x = unsafe { fold(x, keys(I_ONE), _mm_loadu_si128(b.as_ptr().cast())) };
        }
        finish_ieee(x, tail)
    }

    /// The sixteen-byte registers the IEEE CRC-32 folds side by side, which
    /// keep the multiplies busy through their latency, and the shortest buffer
    /// it folds.
    const I_LANES: usize = 8;
    pub(super) const IEEE_FOLD_MIN: usize = 16 * I_LANES;

    /// IEEE CRC-32 state `c` (uninverted) on over `data`, at least
    /// [`IEEE_FOLD_MIN`] bytes, by folding in eight sixteen-byte registers.
    #[inline(always)]
    unsafe fn crc32_fold_body<const TERN: bool>(c: u32, data: &[u8]) -> u32 {
        debug_assert!(data.len() >= IEEE_FOLD_MIN);
        unsafe {
            let load = |b: &[u8; 16]| _mm_loadu_si128(b.as_ptr().cast());
            let (rounds, rest) = data.as_chunks::<{ 16 * I_LANES }>();
            let (round, one) = (keys(I_128), keys(I_ONE));
            let mut acc: [__m128i; I_LANES] = std::array::from_fn(|k| load(&rounds[0].as_chunks::<16>().0[k]));
            acc[0] = _mm_xor_si128(acc[0], _mm_cvtsi32_si128(c as i32));
            for r in &rounds[1..] {
                for (a, blk) in acc.iter_mut().zip(r.as_chunks::<16>().0) {
                    *a = fold_t::<TERN>(*a, round, load(blk));
                }
            }
            // Four registers on by 64 bytes onto the four after them, then two
            // by 32 and one by 16: a fold-down three folds deep, not seven.
            let (k64, k32) = (keys(I_64), keys(I_32));
            let h: [__m128i; 4] = std::array::from_fn(|k| fold_t::<TERN>(acc[k], k64, acc[k + 4]));
            let q: [__m128i; 2] = std::array::from_fn(|k| fold_t::<TERN>(h[k], k32, h[k + 2]));
            ieee_rest(fold_t::<TERN>(q[0], one, q[1]), rest)
        }
    }

    /// [`crc32_fold_body`].
    ///
    /// # Safety
    ///
    /// The CPU has PCLMULQDQ and SSE4.1.
    #[target_feature(enable = "pclmulqdq,sse4.1")]
    pub(super) unsafe fn crc32_fold(c: u32, data: &[u8]) -> u32 {
        unsafe { crc32_fold_body::<false>(c, data) }
    }

    /// [`crc32_fold_body`] with each fold's two xors as one ternary-logic
    /// instruction.
    ///
    /// # Safety
    ///
    /// The CPU has PCLMULQDQ, SSE4.1, AVX-512F and AVX-512VL.
    #[target_feature(enable = "pclmulqdq,sse4.1,avx512f,avx512vl")]
    pub(super) unsafe fn crc32_fold_tern(c: u32, data: &[u8]) -> u32 {
        unsafe { crc32_fold_body::<true>(c, data) }
    }

    /// [`crc32_fold`] in four 32-byte registers.
    ///
    /// # Safety
    ///
    /// The CPU has PCLMULQDQ, SSE4.1, AVX2 and VPCLMULQDQ.
    #[target_feature(enable = "pclmulqdq,sse4.1,avx2,vpclmulqdq")]
    pub(super) unsafe fn crc32_fold_wide(c: u32, data: &[u8]) -> u32 {
        debug_assert!(data.len() >= IEEE_WIDE_MIN);
        let load = |b: &[u8; 32]| unsafe { _mm256_loadu_si256(b.as_ptr().cast()) };
        let wide = |d: [u64; 2]| _mm256_broadcastsi128_si256(keys(d));
        let (rounds, rest) = data.as_chunks::<{ 32 * LANES }>();
        let round = wide(I_128);
        let mut acc: [__m256i; LANES] = std::array::from_fn(|k| load(&rounds[0].as_chunks::<32>().0[k]));
        acc[0] = _mm256_xor_si256(acc[0], _mm256_zextsi128_si256(_mm_cvtsi32_si128(c as i32)));
        for r in &rounds[1..] {
            for (a, blk) in acc.iter_mut().zip(r.as_chunks::<32>().0) {
                *a = _mm256_xor_si256(unsafe { fold256(*a, round) }, load(blk));
            }
        }
        let y = unsafe {
            _mm256_xor_si256(
                _mm256_xor_si256(fold256(acc[0], wide(I_96)), fold256(acc[1], wide(I_64))),
                _mm256_xor_si256(fold256(acc[2], wide(I_32)), acc[3]),
            )
        };
        let x = unsafe { fold(_mm256_castsi256_si128(y), keys(I_ONE), _mm256_extracti128_si256::<1>(y)) };
        unsafe { ieee_rest(x, rest) }
    }

    #[target_feature(enable = "sse4.2")]
    pub(super) unsafe fn crc32c_sse42(data: &[u8]) -> u32 {
        let mut c = u64::from(!0u32);
        let (chunks, rest) = data.as_chunks::<8>();
        for ch in chunks {
            c = _mm_crc32_u64(c, u64::from_le_bytes(*ch));
        }
        let mut c32 = c as u32;
        for &b in rest {
            c32 = _mm_crc32_u8(c32, b);
        }
        !c32
    }
}

#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
mod arm {
    use std::arch::aarch64::*;

    /// Whether the CPU multiplies 64-bit polynomials. The compiler takes the
    /// instruction to come with those for AES, but a CPU may have these alone,
    /// and Linux reports the two apart.
    #[inline]
    pub(super) fn has_pmull() -> bool {
        std::arch::is_aarch64_feature_detected!("aes") && std::arch::is_aarch64_feature_detected!("pmull")
    }

    /// The registers folded side by side, and the shortest buffer folded.
    const LANES: usize = 8;
    pub(super) const FOLD_MIN: usize = 16 * LANES;
    /// The shortest buffer that fused blocks without EOR3 are faster on than
    /// the fold alone.
    pub(super) const PLAIN_MIN: usize = 1024;
    /// The registers of a fused block's vector part, and the bytes each of
    /// its three scalar streams takes a round. The two kinds of unit, PMULL
    /// and the CRC instruction, run side by side, nine 16-byte folds against
    /// six 8-byte CRC steps a round.
    const VLANES: usize = 9;
    const STREAM: usize = 16;
    const ROUND: usize = 16 * VLANES + 3 * STREAM;
    /// The rounds of a long block, for big buffers, and the most and fewest
    /// of a block sized to what is left.
    const LONG: usize = 512;
    const SHORT_MAX: usize = 63;
    const SHORT_MIN: usize = 2;

    /// A CRC this module computes, with its polynomial's keys and its CRC
    /// instructions.
    trait Kind {
        const POLY: u32;
        const KEYS_ROUND: [u64; 2] = super::fold_keys_p(16 * LANES as u32, Self::POLY);
        const KEYS_ONE: [u64; 2] = super::fold_keys_p(16, Self::POLY);
        const KEYS_FUSED: [u64; 2] = super::fold_keys_p(16 * VLANES as u32, Self::POLY);
        const SHIFTS_LONG: [u64; 3] = super::block_shifts_p((STREAM * LONG) as u32, Self::POLY);
        const SHIFTS: [[u64; 3]; SHORT_MAX + 1] = super::shift_table_p(STREAM as u32, Self::POLY);
        /// The CRC instruction on eight bytes and on one.
        ///
        /// # Safety
        ///
        /// The caller is compiled with the CRC instructions.
        unsafe fn word(c: u32, w: u64) -> u32;
        unsafe fn byte(c: u32, b: u8) -> u32;
    }

    struct Castagnoli;
    struct Ieee;

    impl Kind for Castagnoli {
        const POLY: u32 = super::NORMAL_C;
        #[inline(always)]
        unsafe fn word(c: u32, w: u64) -> u32 {
            unsafe { __crc32cd(c, w) }
        }
        #[inline(always)]
        unsafe fn byte(c: u32, b: u8) -> u32 {
            unsafe { __crc32cb(c, b) }
        }
    }

    impl Kind for Ieee {
        const POLY: u32 = super::NORMAL_IEEE;
        #[inline(always)]
        unsafe fn word(c: u32, w: u64) -> u32 {
            unsafe { __crc32d(c, w) }
        }
        #[inline(always)]
        unsafe fn byte(c: u32, b: u8) -> u32 {
            unsafe { __crc32b(c, b) }
        }
    }

    /// One register `d` bytes on, xored into `next`.
    #[inline(always)]
    unsafe fn fold(x: uint64x2_t, keys: uint64x2_t, next: uint64x2_t) -> uint64x2_t {
        unsafe {
            let lo = vmull_p64(vgetq_lane_u64::<0>(x), vgetq_lane_u64::<0>(keys));
            let hi = vmull_high_p64(vreinterpretq_p64_u64(x), vreinterpretq_p64_u64(keys));
            veorq_u64(veorq_u64(vreinterpretq_u64_p128(lo), vreinterpretq_u64_p128(hi)), next)
        }
    }

    /// [`fold`] with the two xors as one EOR3.
    #[inline(always)]
    unsafe fn fold3(x: uint64x2_t, keys: uint64x2_t, next: uint64x2_t) -> uint64x2_t {
        unsafe {
            let lo = vmull_p64(vgetq_lane_u64::<0>(x), vgetq_lane_u64::<0>(keys));
            let hi = vmull_high_p64(vreinterpretq_p64_u64(x), vreinterpretq_p64_u64(keys));
            veor3q_u64(vreinterpretq_u64_p128(lo), vreinterpretq_u64_p128(hi), next)
        }
    }

    /// `c` times `x^(8 n)` for the `n` of `key`.
    #[inline(always)]
    unsafe fn shift<K: Kind>(c: u32, key: u64) -> u32 {
        unsafe { K::word(0, vgetq_lane_u64::<0>(vreinterpretq_u64_p128(vmull_p64(u64::from(c), key)))) }
    }

    /// CRC state `c` (uninverted) on over `data`, at least [`FOLD_MIN`]
    /// bytes, in long fused blocks, then blocks sized to what is left, then a
    /// plain fold of the rest. `EOR3` is whether the CPU has that instruction.
    #[inline(always)]
    unsafe fn fused<K: Kind, const EOR3: bool>(mut c: u32, mut data: &[u8]) -> u32 {
        debug_assert!(data.len() >= FOLD_MIN);
        while data.len() >= LONG * ROUND {
            let (b, rest) = data.split_at(LONG * ROUND);
            c = unsafe { fused_block::<K, EOR3>(c, b, LONG, &K::SHIFTS_LONG) };
            data = rest;
        }
        while data.len() >= SHORT_MIN * ROUND {
            let r = (data.len() / ROUND).min(SHORT_MAX);
            let (b, rest) = data.split_at(r * ROUND);
            c = unsafe { fused_block::<K, EOR3>(c, b, r, &K::SHIFTS[r]) };
            data = rest;
        }
        if data.len() >= FOLD_MIN { unsafe { fold_from::<K>(c, data) } } else { unsafe { hw_from::<K>(c, data) } }
    }

    /// One fused block of `rounds` rounds from state `c`, `keys_shift` its
    /// shift keys.
    #[inline(always)]
    unsafe fn fused_block<K: Kind, const EOR3: bool>(c: u32, b: &[u8], rounds: usize, keys_shift: &[u64; 3]) -> u32 {
        debug_assert_eq!(b.len(), rounds * ROUND);
        unsafe {
            let load = |b: &[u8; 16]| vreinterpretq_u64_u8(vld1q_u8(b.as_ptr()));
            let (v, s) = b.split_at(16 * VLANES * rounds);
            let (vr, _) = v.as_chunks::<{ 16 * VLANES }>();
            let (s1, s) = s.split_at(STREAM * rounds);
            let (s2, s3) = s.split_at(STREAM * rounds);
            let (r1, r2, r3) = (s1.as_chunks::<STREAM>().0, s2.as_chunks::<STREAM>().0, s3.as_chunks::<STREAM>().0);
            let keys = vld1q_u64(K::KEYS_FUSED.as_ptr());
            let one = vld1q_u64(K::KEYS_ONE.as_ptr());
            let mut acc: [uint64x2_t; VLANES] = std::array::from_fn(|k| load(&vr[0].as_chunks::<16>().0[k]));
            acc[0] = veorq_u64(acc[0], vcombine_u64(vcreate_u64(u64::from(c)), vcreate_u64(0)));
            let (mut c1, mut c2, mut c3) = (0u32, 0u32, 0u32);
            let step = |c: u32, w: &[u8; STREAM]| {
                let (w, _) = w.as_chunks::<8>();
                K::word(K::word(c, u64::from_le_bytes(w[0])), u64::from_le_bytes(w[1]))
            };
            let rounds_in = vr.iter().zip(r1).zip(r2).zip(r3);
            for (i, (((vv, a1), a2), a3)) in rounds_in.enumerate() {
                if i > 0 {
                    let (blocks, _) = vv.as_chunks::<16>();
                    for (a, blk) in acc.iter_mut().zip(blocks) {
                        *a = if EOR3 { fold3(*a, keys, load(blk)) } else { fold(*a, keys, load(blk)) };
                    }
                }
                (c1, c2, c3) = (step(c1, a1), step(c2, a2), step(c3, a3));
            }
            let mut x = acc[0];
            for &a in &acc[1..] {
                x = if EOR3 { fold3(x, one, a) } else { fold(x, one, a) };
            }
            let cv = K::word(K::word(0, vgetq_lane_u64::<0>(x)), vgetq_lane_u64::<1>(x));
            shift::<K>(cv, keys_shift[0]) ^ shift::<K>(c1, keys_shift[1]) ^ shift::<K>(c2, keys_shift[2]) ^ c3
        }
    }

    /// CRC state `c` (uninverted) on over `data`, at least [`FOLD_MIN`]
    /// bytes, by folding.
    #[inline(always)]
    unsafe fn fold_from<K: Kind>(c: u32, data: &[u8]) -> u32 {
        debug_assert!(data.len() >= FOLD_MIN);
        unsafe {
            let load = |b: &[u8; 16]| vreinterpretq_u64_u8(vld1q_u8(b.as_ptr()));
            let (blocks, tail) = data.as_chunks::<16>();
            let (rounds, rest) = blocks.as_chunks::<LANES>();
            let keys = vld1q_u64(K::KEYS_ROUND.as_ptr());
            let one = vld1q_u64(K::KEYS_ONE.as_ptr());
            // The register's starting value goes into the first four bytes.
            let mut acc: [uint64x2_t; LANES] = std::array::from_fn(|k| load(&rounds[0][k]));
            acc[0] = veorq_u64(acc[0], vcombine_u64(vcreate_u64(u64::from(c)), vcreate_u64(0)));
            for r in &rounds[1..] {
                for k in 0..LANES {
                    acc[k] = fold(acc[k], keys, load(&r[k]));
                }
            }
            let mut x = acc[0];
            for &a in &acc[1..] {
                x = fold(x, one, a);
            }
            for b in rest {
                x = fold(x, one, load(b));
            }
            let c = K::word(K::word(0, vgetq_lane_u64::<0>(x)), vgetq_lane_u64::<1>(x));
            hw_from::<K>(c, tail)
        }
    }

    /// CRC state `c` (uninverted) on over `data` by the CRC instruction alone.
    #[inline(always)]
    unsafe fn hw_from<K: Kind>(mut c: u32, data: &[u8]) -> u32 {
        let (chunks, rest) = data.as_chunks::<8>();
        for ch in chunks {
            c = unsafe { K::word(c, u64::from_le_bytes(*ch)) };
        }
        for &b in rest {
            c = unsafe { K::byte(c, b) };
        }
        c
    }

    /// CRC-32C state `c` (uninverted) on over `data`, at least [`FOLD_MIN`]
    /// bytes, by fused blocks.
    ///
    /// # Safety
    ///
    /// The CPU has the CRC instructions, PMULL (`aes`) and EOR3 (`sha3`).
    #[target_feature(enable = "crc,aes,sha3")]
    pub(super) unsafe fn crc32c_fused(c: u32, data: &[u8]) -> u32 {
        unsafe { fused::<Castagnoli, true>(c, data) }
    }

    /// [`crc32c_fused`] for the IEEE CRC-32.
    ///
    /// # Safety
    ///
    /// As [`crc32c_fused`].
    #[target_feature(enable = "crc,aes,sha3")]
    pub(super) unsafe fn crc32_fused(c: u32, data: &[u8]) -> u32 {
        unsafe { fused::<Ieee, true>(c, data) }
    }

    /// [`crc32c_fused`] without EOR3, for at least [`PLAIN_MIN`] bytes.
    ///
    /// # Safety
    ///
    /// The CPU has the CRC instructions and PMULL (`aes`).
    #[target_feature(enable = "crc,aes")]
    pub(super) unsafe fn crc32c_fused_plain(c: u32, data: &[u8]) -> u32 {
        unsafe { fused::<Castagnoli, false>(c, data) }
    }

    /// [`crc32c_fused_plain`] for the IEEE CRC-32.
    ///
    /// # Safety
    ///
    /// As [`crc32c_fused_plain`].
    #[target_feature(enable = "crc,aes")]
    pub(super) unsafe fn crc32_fused_plain(c: u32, data: &[u8]) -> u32 {
        unsafe { fused::<Ieee, false>(c, data) }
    }

    /// CRC-32C by folding, for at least [`FOLD_MIN`] bytes.
    ///
    /// # Safety
    ///
    /// The CPU has the CRC instructions and PMULL (`aes`).
    #[target_feature(enable = "crc,aes")]
    pub(super) unsafe fn crc32c_fold(data: &[u8]) -> u32 {
        unsafe { !fold_from::<Castagnoli>(!0, data) }
    }

    /// IEEE CRC-32 state `c` (uninverted) on over `data`, at least
    /// [`FOLD_MIN`] bytes, by folding.
    ///
    /// # Safety
    ///
    /// The CPU has the CRC instructions and PMULL (`aes`).
    #[target_feature(enable = "crc,aes")]
    pub(super) unsafe fn crc32_fold(c: u32, data: &[u8]) -> u32 {
        unsafe { fold_from::<Ieee>(c, data) }
    }

    /// CRC-32C by the CRC instruction alone.
    ///
    /// # Safety
    ///
    /// The CPU has the CRC instructions.
    #[target_feature(enable = "crc")]
    pub(super) unsafe fn crc32c_hw(data: &[u8]) -> u32 {
        unsafe { !hw_from::<Castagnoli>(!0, data) }
    }

    /// IEEE CRC-32 by the CRC instruction alone.
    ///
    /// # Safety
    ///
    /// The CPU has the CRC instructions.
    #[target_feature(enable = "crc")]
    pub(super) unsafe fn crc32_hw(data: &[u8]) -> u32 {
        unsafe { !hw_from::<Ieee>(!0, data) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_vectors_and_scalar_parity() {
        assert_eq!(crc32c(&[0u8; 32]), 0x8a91_36aa);
        assert_eq!(crc32c(&[0xffu8; 32]), 0x62a8_ab43);
        let up: Vec<u8> = (0..32u8).collect();
        assert_eq!(crc32c(&up), 0x46dd_794e);
        assert_eq!(crc32c(b"123456789"), 0xe306_9283);
        assert_eq!(crc32c(b""), 0);
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32(b""), 0);

        for len in [0usize, 1, 7, 8, 9, 15, 31, 64, 127, 128, 1025] {
            let buf: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(131) ^ (i >> 3)) as u8).collect();
            assert_eq!(crc32c(&buf), slice8(&TABLES_C, &buf), "crc32c len={len}");
            assert_eq!(crc32(&buf), slice8(&TABLES_IEEE, &buf), "crc32 len={len}");
        }
    }

    /// Every path the CPU has, folding included, against the tables at every
    /// length to past a few rounds of every fold width and at every start
    /// within sixteen bytes, so a key, a lane order or a tail cannot be off
    /// unnoticed.
    #[test]
    fn every_length_and_start_matches_the_tables() {
        let rounds = if cfg!(miri) { 1 } else { 16 };
        let buf: Vec<u8> = (0..250_000usize).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        // Past every block length of every layout: rounds of 136 and 200 bytes
        // (x86_64) and 192 (aarch64), 2 to 63 of them a short block, 512 a
        // long one.
        let lens: Vec<usize> = (0..=if cfg!(miri) { 300 } else { 1100 })
            .chain([2047, 2048, 4096, 4111, 8567, 8568, 8569, 8705, 12_095, 12_096, 12_097, 12_599, 12_600, 12_601])
            .chain([30_000, 33_799, 69_631, 69_632, 69_633, 69_632 + 137, 98_303, 98_304, 98_305, 102_399, 102_400])
            .chain([102_401, 102_400 + 201, 139_264 + 8568 + 136, 200_000, 240_000])
            .filter(|&n| !cfg!(miri) || n <= 20_000)
            .collect();
        for start in 0..rounds {
            for &len in &lens {
                if start + len > buf.len() {
                    continue;
                }
                let s = &buf[start..start + len];
                let (c, ieee) = (slice8(&TABLES_C, s), slice8(&TABLES_IEEE, s));
                assert_eq!(crc32c(s), c, "crc32c start={start} len={len}");
                assert_eq!(crc32(s), ieee, "crc32 start={start} len={len}");
                // The paths of a CPU without EOR3, which one with it passes by.
                #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
                if len >= arm::FOLD_MIN && std::arch::is_aarch64_feature_detected!("crc") && arm::has_pmull() {
                    // SAFETY: the CPU has the CRC instructions and PMULL, and
                    // the length is at least the fold's minimum.
                    let got = unsafe {
                        [arm::crc32c_fold(s), !arm::crc32c_fused_plain(!0, s), !arm::crc32_fold(!0, s), !arm::crc32_fused_plain(!0, s)]
                    };
                    assert_eq!(got, [c, c, ieee, ieee], "without EOR3, start={start} len={len}");
                }
            }
        }
    }
}
