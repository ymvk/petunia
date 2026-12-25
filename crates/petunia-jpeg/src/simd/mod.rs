// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The IDCT, the 2x chroma upsampling filters and colour conversion, in vector
//! form where the CPU has one.
//!
//! aarch64 always has NEON; x86_64 uses AVX2 when the CPU reports it. A vector
//! kernel does the whole block, or a prefix of the row, and the scalar twin
//! does the rest, so each function here gives exactly the scalar result.
//! Building with `--cfg petunia_force_scalar` keeps every call scalar.

use crate::color;
use std::mem::MaybeUninit;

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
    pub(crate) fn idct_masked(_: &[i32; 64], _: usize, _: &super::Quantiser, _: &mut [u8], _: usize) -> bool {
        false
    }
    pub(crate) fn idct_sparse(_: &[i32; 64], _: &mut [u8], _: usize) -> bool {
        false
    }
    pub(crate) fn ycc_to_rgb(_: &[u8], _: &[u8], _: &[u8], _: &mut [std::mem::MaybeUninit<u8>]) -> usize {
        0
    }
    pub(crate) fn interleave3(_: &[u8], _: &[u8], _: &[u8], _: &mut [std::mem::MaybeUninit<u8>]) -> usize {
        0
    }
    pub(crate) fn gray_to_rgb(_: &[u8], _: &mut [std::mem::MaybeUninit<u8>]) -> usize {
        0
    }
    pub(crate) fn upsample_v2(_: &[u8], _: &[u8], _: &mut [u8]) -> usize {
        0
    }
    pub(crate) fn upsample_h2_pairs(_: &[u8], _: usize, _: usize, _: &mut [u8]) -> usize {
        0
    }
    pub(crate) fn settle(_: &mut [i16; 64], _: &super::Corrections) -> bool {
        false
    }
    pub(crate) fn idct_row_coded(_: &[[i16; 64]], _: &[u64], _: &super::Quantiser, _: bool, _: &mut [u8], _: usize) -> bool {
        false
    }
}

/// The correction bits of a progressive refinement for one block, laid out
/// for a vector kernel that finds each coefficient's own bit by table
/// lookups, a lane per coefficient in natural order.
///
/// A coefficient at zigzag position `z` is the `r`th prior one, `r` counting
/// the prior positions below `z`. Those are the ones in the bytes of `prior`
/// below byte `z / 8`, which `before` counts, and the ones below bit `z % 8`
/// of that byte. Its bit is bit `7 - r % 8` of byte `r / 8` of `bits`, which
/// is 0 from the `taken`th on.
pub(crate) struct Corrections {
    /// The prior positions, those earlier scans made nonzero, a bit each in
    /// zigzag order, as eight bytes.
    pub(crate) prior: u64,
    /// Per byte of `prior`, how many prior positions the bytes below it hold.
    pub(crate) before: u64,
    /// The bits, the first taken in the top bit of byte 0 and on from there.
    pub(crate) bits: u64,
    /// The magnitude bit the refinement codes.
    pub(crate) bit: i16,
}

/// Zigzag masks of the positions from natural index 16, 32 and 48 on.
const LATER: [u64; 3] = {
    let mut m = [0u64; 3];
    let mut z = 0;
    while z < 64 {
        let quarter = crate::markers::UNZIGZAG[z] / 16;
        let mut q = 0;
        while q < quarter {
            m[q] |= 1 << z;
            q += 1;
        }
        z += 1;
    }
    m
};

impl Corrections {
    /// How many runs of 16 coefficients in natural order, from the first on,
    /// hold every prior position.
    #[inline(always)]
    #[cfg_attr(not(all(target_arch = "aarch64", not(petunia_force_scalar))), allow(dead_code, reason = "only the NEON kernel asks"))]
    pub(crate) fn sixteenths(&self) -> usize {
        1 + LATER.iter().map(|later| usize::from(self.prior & later != 0)).sum::<usize>()
    }

    /// The corrections of the first `taken` prior positions (1 to 63), whose
    /// bits are the low `taken` bits of `gathered`, the first taken highest.
    #[inline(always)]
    pub(crate) fn new(prior: u64, gathered: u64, taken: u32, bit: i16) -> Corrections {
        const ONES: u64 = 0x0101_0101_0101_0101;
        let pairs = prior - ((prior >> 1) & 0x5555_5555_5555_5555);
        let quads = (pairs & 0x3333_3333_3333_3333) + ((pairs >> 2) & 0x3333_3333_3333_3333);
        let counts = (quads + (quads >> 4)) & 0x0F0F_0F0F_0F0F_0F0F;
        // Running sums, shifted a byte up so each byte counts those below it.
        let before = counts.wrapping_mul(ONES) << 8;
        Corrections { prior, before, bits: (gathered << (64 - taken)).swap_bytes(), bit }
    }
}

/// Per coefficient in natural order, the byte of a zigzag mask that holds its
/// position, the bits of that byte below its position, and its own bit.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code, reason = "only the vector kernels read them"))]
pub(crate) struct RankTables {
    pub(crate) byte: [u8; 64],
    pub(crate) below: [u8; 64],
    pub(crate) own: [u8; 64],
}

#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code, reason = "only the vector kernels read them"))]
pub(crate) static RANK_TABLES: RankTables = {
    let mut t = RankTables { byte: [0; 64], below: [0; 64], own: [0; 64] };
    let mut z = 0;
    while z < 64 {
        let i = crate::markers::UNZIGZAG[z];
        t.byte[i] = (z / 8) as u8;
        t.own[i] = 1 << (z % 8);
        t.below[i] = t.own[i] - 1;
        z += 1;
    }
    t
};

/// Raise each coefficient of `blk` (natural order) that `c` gives a 1 bit and
/// whose bit `c.bit` is clear, by `c.bit` away from zero, where a vector
/// kernel can; `false` leaves it to the caller's scalar loop. The coefficients
/// at the prior positions are not zero, as a block's fill keeps them.
#[inline]
pub(crate) fn settle(blk: &mut [i16; 64], c: &Corrections) -> bool {
    vector::settle(blk, c)
}

/// Zigzag positions whose coefficient lies in rows 4 to 7, and those in
/// columns 4 to 7. A block's fill against them gives the shape the transforms
/// take.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code, reason = "only the vector kernels read them"))]
pub(crate) const LOWER_ROWS: u64 = zigzag_where(32);
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code, reason = "only the vector kernels read them"))]
pub(crate) const RIGHT_COLUMNS: u64 = zigzag_where(4);

/// The zigzag positions whose natural index has bit `b` set.
const fn zigzag_where(b: usize) -> u64 {
    let (mut m, mut k) = (0u64, 0);
    while k < 64 {
        if crate::markers::UNZIGZAG[k] & b != 0 {
            m |= 1 << k;
        }
        k += 1;
    }
    m
}

#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
pub(crate) use vector::{Coded, idct_coded};

/// [`idct`] of a row of blocks of coded coefficients, each dequantised first
/// by `q` (made by [`Quantiser::coded`]) with a wrapping 32-bit multiply,
/// through the passes its fill's shape allows (the NEON kernel takes the full
/// passes for a block unless `sparse`), block `k` making samples `8 * k` to
/// `8 * k + 7` of `out`'s eight rows. A block whose fill says it has no AC coefficient takes
/// [`crate::idct::dc_only`] of its dequantised DC coefficient. `false` when no
/// vector kernel does it. One call does the row, from the blocks' 16-bit
/// store to the samples, so no block pays for a call or a check of the CPU.
#[inline]
pub(crate) fn idct_row_coded(blocks: &[[i16; 64]], fills: &[u64], q: &Quantiser, sparse: bool, out: &mut [u8], stride: usize) -> bool {
    vector::idct_row_coded(blocks, fills, q, sparse, out, stride)
}

/// [`crate::idct::idct`], leaving `c` as it was. The scalar twin transforms in
/// place, so it works on a copy.
#[inline]
pub(crate) fn idct(c: &[i32; 64], out: &mut [u8], stride: usize) {
    if !vector::idct(c, out, stride) {
        crate::idct::idct(&mut c.clone(), out, stride);
    }
}

/// A component's quantisation table as the transforms take it, for a block
/// whose DC coefficient comes dequantised and whose AC coefficients come as
/// coded, which is how the sequential decoders leave it. The entropy loop
/// spends no multiply on a coefficient, and a vector transform dequantises
/// eight or sixteen at a time.
pub(crate) struct Quantiser {
    /// The table in natural order, with 1 at the DC position, or the table's
    /// own DC quantiser for [`Quantiser::coded`].
    pub(crate) ac: [i32; 64],
    /// For the 16-bit AVX2 form, the table as word pairs of rows (0, 4),
    /// (2, 6), (1, 7), (3, 5), then (0, 2) and (1, 3) for a block whose rows 4
    /// to 7 are zero, lane `k` holding column `COLUMN_ORDER[k]` of the first
    /// row and then of the second; and last rows 0 and 2, then 1 and 3, once
    /// more, for a block whose coefficients lie in rows 0 to 3 and columns 0 to
    /// 3, lane `k` holding column `COLUMN_ORDER[k % 4]`, so that each 128-bit
    /// lane carries columns 0 to 3.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code, reason = "only the AVX2 kernel reads it"))]
    pub(crate) vector_table: [[i16; 16]; 8],
    /// Laid out as `vector_table`, the largest coded magnitude whose product
    /// stays within [`crate::idct::NARROW`], so that one 16-bit comparison
    /// proves the products exact; 65535 for a quantiser of 0, whose products
    /// are 0.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code, reason = "only the AVX2 kernel reads it"))]
    pub(crate) vector_bounds: [[u16; 16]; 8],
}

/// The columns of a block across the eight lanes of the 16-bit AVX2 form. Each
/// 128-bit lane holds its even columns ahead of its odd ones, so that packing
/// two rows of 32-bit values leaves columns 0 and 2, 1 and 3, 4 and 6, and 5
/// and 7 of each row side by side as word pairs.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code, reason = "only the AVX2 kernel reads it"))]
pub(crate) const COLUMN_ORDER: [usize; 8] = [0, 2, 1, 3, 4, 6, 5, 7];

impl Quantiser {
    /// The quantiser of table `qt` (natural order, each entry 0 to 65535).
    pub(crate) const fn new(qt: &[i32; 64]) -> Self {
        Self::with_dc(qt, 1)
    }

    /// The quantiser of table `qt` for blocks whose DC coefficient comes as
    /// coded too, as a progressive frame's store keeps it, so that `ac` is the
    /// whole table.
    pub(crate) const fn coded(qt: &[i32; 64]) -> Self {
        Self::with_dc(qt, qt[0])
    }

    /// The quantiser of `qt` with `dc` at the DC position.
    const fn with_dc(qt: &[i32; 64], dc: i32) -> Self {
        let mut ac = *qt;
        ac[0] = dc;
        let row_pairs = [(0, 4), (2, 6), (1, 7), (3, 5), (0, 2), (1, 3), (0, 2), (1, 3)];
        let mut vector_table = [[0i16; 16]; 8];
        let mut vector_bounds = [[0u16; 16]; 8];
        let mut i = 0;
        while i < row_pairs.len() {
            let mut w = 0;
            while w < 16 {
                let row = if w % 2 == 0 { row_pairs[i].0 } else { row_pairs[i].1 };
                let col = COLUMN_ORDER[if i >= 6 { w / 2 % 4 } else { w / 2 }];
                let q = ac[row * 8 + col];
                // A quantiser past 16 bits has a bound of 0, which only a zero
                // meets, so its wrapped word multiplies nothing.
                vector_table[i][w] = q as i16;
                vector_bounds[i][w] = if q == 0 { u16::MAX } else { (crate::idct::NARROW as i32 / q) as u16 };
                w += 1;
            }
            i += 1;
        }
        Quantiser { ac, vector_table, vector_bounds }
    }
}

/// The quantiser of a table of ones, for a block that comes dequantised.
#[cfg_attr(not(all(target_arch = "aarch64", not(petunia_force_scalar))), allow(dead_code, reason = "only the NEON sparse form takes it outside tests"))]
pub(crate) static UNIT: Quantiser = Quantiser::new(&[1; 64]);

/// [`crate::idct::idct`] of block `c`, its AC coefficients as coded and
/// dequantised here by `q`, guided by the caller's bitmask `used` of coded
/// coefficient indices (`(used & 32) == 0` skips rows 4..7, `(used & 4) == 0`
/// skips columns 4..7). `c` is left as it was.
#[inline]
pub(crate) fn idct_masked(c: &[i32; 64], used: usize, q: &Quantiser, out: &mut [u8], stride: usize) {
    if !vector::idct_masked(c, used, q, out, stride) {
        idct_masked_scalar(c, q, out, stride);
    }
}

/// [`idct_masked`] by the scalar twin, on a copy of `c`, out of line so that
/// the decode loops a vector kernel serves do not carry it.
#[cold]
#[inline(never)]
fn idct_masked_scalar(c: &[i32; 64], q: &Quantiser, out: &mut [u8], stride: usize) {
    let mut d = *c;
    dequantise(&mut d, q);
    crate::idct::idct(&mut d, out, stride);
}

/// Dequantise the AC coefficients of `c` by `q` in place, multiplying in 32
/// bits with wrapping, as the decoders once did coefficient by coefficient.
#[inline]
pub(crate) fn dequantise(c: &mut [i32; 64], q: &Quantiser) {
    for (v, &m) in c.iter_mut().zip(&q.ac) {
        *v = v.wrapping_mul(m);
    }
}

/// [`crate::idct::idct`] for a block that is mostly zero, as chroma blocks
/// are. The vector form skips the zero half of the rows or columns where it
/// can; luma blocks are mostly full, and the test would cost them time. `c` is
/// left as it was.
#[inline]
pub(crate) fn idct_chroma(c: &[i32; 64], out: &mut [u8], stride: usize) {
    if !vector::idct_sparse(c, out, stride) {
        crate::idct::idct(&mut c.clone(), out, stride);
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
pub(crate) fn ycc_to_rgb(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [MaybeUninit<u8>]) {
    let n = vector::ycc_to_rgb(y, cb, cr, out);
    color::ycc_to_rgb(&y[n..], &cb[n..], &cr[n..], &mut out[3 * n..]);
}

/// [`color::interleave3`].
pub(crate) fn interleave3(a: &[u8], b: &[u8], c: &[u8], out: &mut [MaybeUninit<u8>]) {
    let n = vector::interleave3(a, b, c, out);
    color::interleave3(&a[n..], &b[n..], &c[n..], &mut out[3 * n..]);
}

/// [`color::gray_to_rgb`].
pub(crate) fn gray_to_rgb(y: &[u8], out: &mut [MaybeUninit<u8>]) {
    let n = vector::gray_to_rgb(y, out);
    color::gray_to_rgb(&y[n..], &mut out[3 * n..]);
}

/// Whether the CPU has AVX2, BMI1, BMI2, LZCNT and POPCNT, for a caller that
/// compiles an entropy decode with them. The shifts and bit counts take one
/// instruction each without tying up the flags or a fixed shift register, and
/// with AVX2 the transforms can go into the block loop.
///
/// Such a function names the `#[inline(always)]` body it compiles. Handed the
/// body as a value, it only calls a copy of it compiled without the features.
/// The standard library caches the answer.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[inline]
pub(crate) fn bits_available() -> bool {
    std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("bmi2")
        && std::is_x86_feature_detected!("lzcnt")
        && std::is_x86_feature_detected!("popcnt")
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
            idct(&c, &mut stride_out, 13);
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
                idct_chroma(&s, &mut stride_out, 13);
                assert_eq!(stride_out, want, "seed {seed} sparse {k}");
                // The masked form, with the mask of the AC coefficients set,
                // as the decoder builds it from the positions it writes.
                let used = s.iter().enumerate().skip(1).filter(|&(_, &v)| v != 0).fold(0, |m, (i, _)| m | i);
                if used != 0 {
                    stride_out.fill(0);
                    idct_masked(&s, used, &UNIT, &mut stride_out, 13);
                    assert_eq!(stride_out, want, "seed {seed} masked {k}");
                }
            }
        }
    }

    #[test]
    fn idct_matches_the_scalar_twin_at_the_narrow_bound() {
        // Every coefficient at the bound a 16-bit form takes (or one past it),
        // signed to drive one output of the column pass, and of the row pass
        // after it, as far as it goes; then random signs.
        let w = |i: usize, k: usize| {
            let (s, f) = (crate::idct::SHARED_FACTORS[i % 4], crate::idct::FLIPPED_FACTORS[i % 4]);
            let v = match k {
                0 => s[0].0,
                4 => s[0].1,
                2 => s[1].0,
                6 => s[1].1,
                1 => f[0].0,
                7 => f[0].1,
                3 => f[1].0,
                _ => f[1].1,
            };
            if i >= 4 && k % 2 == 1 { -v } else { v }
        };
        let mut blocks = Vec::new();
        for bound in [i32::from(crate::idct::NARROW), i32::from(crate::idct::NARROW) + 1] {
            for i in 0..8 {
                for j in 0..8 {
                    let mut c = [0i32; 64];
                    for (n, v) in c.iter_mut().enumerate() {
                        let s = w(i, n / 8).signum() * w(j, n % 8).signum();
                        *v = if s < 0 { -bound } else { bound };
                    }
                    blocks.push(c);
                }
            }
            for seed in 0..if cfg!(miri) { 4 } else { 400u64 } {
                let b = bytes(seed + 77, 64);
                blocks.push(std::array::from_fn(|n| if b[n] & 1 == 0 { bound } else { -bound }));
            }
        }
        let mut got = vec![0u8; 7 * 11 + 8];
        for c in blocks {
            let mut want = vec![0u8; 7 * 11 + 8];
            crate::idct::idct(&mut c.clone(), &mut want, 11);
            got.fill(0);
            idct(&c, &mut got, 11);
            assert_eq!(got, want, "{c:?}");
            got.fill(0);
            idct_masked(&c, 63, &UNIT, &mut got, 11);
            assert_eq!(got, want, "masked {c:?}");
            // With the bottom rows, the right columns, or both, zeroed, and
            // the mask the decoder would build.
            for (bottom, right) in [(false, true), (true, false), (false, false)] {
                let s: [i32; 64] = std::array::from_fn(|n| if (n / 8 >= 4 && !bottom) || (n % 8 >= 4 && !right) { 0 } else { c[n] });
                let used = s.iter().enumerate().skip(1).filter(|&(_, &v)| v != 0).fold(0, |m, (i, _)| m | i);
                let mut want = vec![0u8; 7 * 11 + 8];
                crate::idct::idct(&mut s.clone(), &mut want, 11);
                got.fill(0);
                idct_masked(&s, used, &UNIT, &mut got, 11);
                assert_eq!(got, want, "masked bottom {bottom} right {right} {s:?}");
            }
        }
    }

    #[test]
    fn a_coded_block_dequantises_like_the_scalar_twin() {
        // Quantisers from 0 to past 16 bits, those either side of the 16-bit
        // bound among them; coded values at their position's bound and one
        // past it, small, at the limits of 16 bits and past them; a DC from
        // small to anything 32 bits hold; and each shape the mask names.
        let special = [0, 1, 2, 3, 7, 255, 1095, 1096, 1097, 32767, 32768, 65535];
        let narrow = i32::from(crate::idct::NARROW);
        let mut got = vec![0u8; 7 * 11 + 8];
        let mut want = vec![0u8; 7 * 11 + 8];
        for seed in 0..if cfg!(miri) { 30 } else { 30_000u64 } {
            let b = bytes(seed + 5, 64 * 6 + 8);
            let qt: [i32; 64] = std::array::from_fn(|n| match b[n] % 4 {
                0 => special[usize::from(b[64 + n]) % special.len()],
                1 => i32::from(b[64 + n] % 16) + 1,
                _ => i32::from(u16::from_le_bytes([b[64 + n], b[128 + n]])) % if seed % 3 == 0 { 65536 } else { 64 },
            });
            let q = Quantiser::new(&qt);
            let mut c: [i32; 64] = std::array::from_fn(|n| {
                let bound = if qt[n] == 0 { 32767 } else { narrow / qt[n] };
                let sign = if b[192 + n] & 1 == 0 { 1 } else { -1 };
                sign * match b[256 + n] % 8 {
                    0 => 0,
                    1 => bound,
                    2 => bound + 1,
                    3 => i32::from(b[320 + n] % 8),
                    4 => 32767,
                    5 => 40000,
                    6 => i32::from(b[320 + n]),
                    _ => 0,
                }
            });
            c[0] = match seed % 4 {
                0 => i32::from(b[384]) - 128,
                1 => narrow * if b[385] & 1 == 0 { 1 } else { -1 },
                2 => (narrow + 1) * if b[385] & 1 == 0 { 1 } else { -1 },
                _ => i32::from_le_bytes([b[384], b[385], b[386], b[387]]),
            };
            for (bottom, right) in [(true, true), (false, true), (true, false), (false, false)] {
                let s: [i32; 64] =
                    std::array::from_fn(|n| if (n / 8 >= 4 && !bottom) || (n % 8 >= 4 && !right) { 0 } else { c[n] });
                let used = s.iter().enumerate().skip(1).filter(|&(_, &v)| v != 0).fold(0, |m, (i, _)| m | i);
                if used == 0 {
                    continue;
                }
                let mut d = s;
                dequantise(&mut d, &q);
                crate::idct::idct(&mut d, &mut want, 11);
                got.fill(0);
                idct_masked(&s, used, &q, &mut got, 11);
                assert_eq!(got, want, "seed {seed} bottom {bottom} right {right}");
            }
        }
    }

    /// `b` as bytes to write, for the colour functions, which write values
    /// only.
    #[allow(unsafe_code)]
    fn w(b: &mut [u8]) -> &mut [std::mem::MaybeUninit<u8>] {
        // SAFETY: the colour functions write values only.
        unsafe { crate::decode::as_uninit(b) }
    }

    #[test]
    fn colour_matches_the_scalar_twin() {
        for n in 0..if cfg!(miri) { 40 } else { 100 } {
            let (y, cb, cr) = (bytes(3 * n as u64, n), bytes(3 * n as u64 + 1, n), bytes(3 * n as u64 + 2, n));
            let mut want = vec![0u8; 3 * n];
            let mut got = vec![0u8; 3 * n];
            color::ycc_to_rgb(&y, &cb, &cr, w(&mut want));
            ycc_to_rgb(&y, &cb, &cr, w(&mut got));
            assert_eq!(got, want, "ycc {n}");
            color::interleave3(&y, &cb, &cr, w(&mut want));
            interleave3(&y, &cb, &cr, w(&mut got));
            assert_eq!(got, want, "interleave {n}");
            color::gray_to_rgb(&y, w(&mut want));
            gray_to_rgb(&y, w(&mut got));
            assert_eq!(got, want, "gray {n}");
        }
    }

    /// `(3 * near + far + 2) >> 2`, the triangle filter written out.
    fn tri(near: u8, far: u8) -> u8 {
        ((3 * u16::from(near) + u16::from(far) + 2) >> 2) as u8
    }

    #[test]
    fn upsampling_matches_the_scalar_twin() {
        for n in 0..if cfg!(miri) { 70 } else { 300 } {
            let (cur, near) = (bytes(5 * n as u64, n), bytes(5 * n as u64 + 1, n));
            let want: Vec<u8> = cur.iter().zip(&near).map(|(&c, &r)| tri(c, r)).collect();
            let mut got = vec![0u8; n];
            let done = upsample_v2(&cur, &near, &mut got);
            assert!(done == 0 || done == n, "v2 {n} did {done}");
            assert_eq!(got[..done], want[..done], "v2 {n}");
            // Interior samples `[i0, i1)` of a row, each making two outputs.
            for (i0, i1) in [(1, n.saturating_sub(1)), (3, n.saturating_sub(2))] {
                if i1 <= i0 {
                    continue;
                }
                let mut want = Vec::new();
                for i in i0..i1 {
                    want.extend([tri(cur[i], cur[i - 1]), tri(cur[i], cur[i + 1])]);
                }
                let mut got = vec![0u8; 2 * (i1 - i0)];
                let done = upsample_h2_pairs(&cur, i0, i1, &mut got);
                assert!(done == 0 || done == i1 - i0, "h2 {n} [{i0}, {i1}) did {done}");
                assert_eq!(got[..2 * done], want[..2 * done], "h2 {n} [{i0}, {i1})");
            }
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
                color::ycc_to_rgb(&y, &[cb; 256], &[cr; 256], w(&mut want));
                ycc_to_rgb(&y, &[cb; 256], &[cr; 256], w(&mut got));
                assert_eq!(got, want, "cb {cb} cr {cr}");
            }
        }
    }
    #[test]
    fn idct_row_coded_matches_the_scalar_transform() {
        for seed in 0..if cfg!(miri) { 30 } else { 4000u64 } {
            let b = bytes(seed, 4096);
            let n = 1 + (b[0] % 9) as usize;
            let sparse = b[1].is_multiple_of(2);
            let mut q = [0i32; 64];
            for (k, v) in q.iter_mut().enumerate() {
                // Some tables past `NARROW` and some past 16 bits.
                *v = i32::from(b[2 + k] % 40) + if seed % 7 == 0 { 600 } else if seed % 11 == 0 { 32_740 } else { 1 };
            }
            let mut blocks = vec![[0i16; 64]; n];
            let mut fills = vec![0u64; n];
            for (j, (blk, rec)) in blocks.iter_mut().zip(&mut fills).enumerate() {
                let kind = b[100 + j] % 6;
                let scale = [3i32, 40, 400, 9000][usize::from(b[110 + j] % 4)];
                for z in 0..64usize {
                    let i = crate::markers::UNZIGZAG[z];
                    let inside = i % 8 < 4 && i / 8 < 4;
                    let keep = match kind {
                        0 => z == 0,
                        1 => inside && b[200 + 64 * j + z].is_multiple_of(3),
                        // Rows 0 to 3 only, then columns 0 to 3 only.
                        2 => i / 8 < 4 && b[200 + 64 * j + z].is_multiple_of(3),
                        3 => i % 8 < 4 && b[200 + 64 * j + z].is_multiple_of(3),
                        _ => b[200 + 64 * j + z].is_multiple_of(3),
                    };
                    if keep {
                        let raw = i32::from(i16::from_le_bytes([b[800 + 128 * j + 2 * z % 128], b[801 + 128 * j + 2 * z % 128]]));
                        blk[i] = (raw % scale) as i16;
                        if blk[i] != 0 && z != 0 {
                            *rec |= 1 << z;
                        }
                    }
                }
            }
            let stride = 8 * n + 5;
            let mut got = vec![0u8; 7 * stride + 8 * n];
            let mut want = got.clone();
            for (j, (blk, &rec)) in blocks.iter().zip(&fills).enumerate() {
                let mut d = [0i32; 64];
                for ((o, &x), &m) in d.iter_mut().zip(blk).zip(&q) {
                    *o = i32::from(x).wrapping_mul(m);
                }
                if rec == 0 {
                    crate::idct::dc_only(d[0], &mut want[8 * j..], stride);
                } else {
                    crate::idct::idct(&mut d, &mut want[8 * j..], stride);
                }
            }
            if idct_row_coded(&blocks, &fills, &Quantiser::coded(&q), sparse, &mut got, stride) {
                assert_eq!(got, want, "seed {seed}");
            }
        }
    }

}
