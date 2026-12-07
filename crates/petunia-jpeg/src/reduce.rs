// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Reduced blocks for a scaled decode, which turn an 8x8 block into `bh` rows
//! of `bw` samples, each `bw` and `bh` being 1, 2, 4 or 8.
//!
//! Each output sample is the rounded mean of its `8 / bw` by `8 / bh` share
//! of the block's full decode, so a reduced component is exactly a box
//! downsample of the component the full decode makes. A 1x1 block is the
//! block's DC value, which skips the inverse DCT; the other sizes run it and
//! average.

use crate::{idct, simd};

/// Reduce the block with dequantised coefficients `c` (natural order) to
/// `bh` rows of `bw` samples, `stride` apart. `has_ac` says whether any AC
/// coefficient was coded. `c` is clobbered.
pub(crate) fn block(c: &mut [i32; 64], has_ac: bool, bw: usize, bh: usize, out: &mut [u8], stride: usize) {
    if !has_ac || (bw, bh) == (1, 1) {
        // The mean of a block is its DC value; a flat block has it everywhere.
        let v = idct::dc_sample(c[0]);
        for row in 0..bh {
            out[row * stride..row * stride + bw].fill(v);
        }
        return;
    }
    let mut full = [0u8; 64];
    simd::idct(c, &mut full, 8);
    match (bw, bh) {
        (4, 4) => average::<2, 2>(&full, out, stride),
        (2, 2) => average::<4, 4>(&full, out, stride),
        _ => {
            let (gw, gh) = (8 / bw, 8 / bh);
            let bits = (gw * gh).trailing_zeros();
            for i in 0..bh {
                for j in 0..bw {
                    let mut sum = (1u32 << bits) >> 1;
                    for y in i * gh..(i + 1) * gh {
                        sum += full[y * 8 + j * gw..y * 8 + (j + 1) * gw].iter().map(|&v| u32::from(v)).sum::<u32>();
                    }
                    out[i * stride + j] = (sum >> bits) as u8;
                }
            }
        }
    }
}

/// The rounded means of the `GW x GH` groups of a block, `8 / GH` rows of
/// `8 / GW` samples, `stride` apart.
#[inline(always)]
fn average<const GW: usize, const GH: usize>(full: &[u8; 64], out: &mut [u8], stride: usize) {
    let bits = (GW * GH).trailing_zeros();
    for i in 0..8 / GH {
        let o = &mut out[i * stride..i * stride + 8 / GW];
        for (j, o) in o.iter_mut().enumerate() {
            let mut sum = (1u32 << bits) >> 1;
            for y in 0..GH {
                for x in 0..GW {
                    sum += u32::from(full[(i * GH + y) * 8 + j * GW + x]);
                }
            }
            *o = (sum >> bits) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic block with energy in every frequency.
    fn coefficients(seed: u32) -> [i32; 64] {
        let mut c = [0i32; 64];
        let mut s = seed.wrapping_mul(2_654_435_761).max(1);
        for (k, x) in c.iter_mut().enumerate() {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let span = if k == 0 { 1600 } else { 400 / (1 + k as i32 / 8) };
            *x = (s % (2 * span as u32 + 1)) as i32 - span;
        }
        c
    }

    #[test]
    fn every_sample_is_the_mean_of_its_share_of_the_full_block() {
        for seed in 0..300 {
            let c = coefficients(seed);
            let mut full = [0u8; 64];
            idct::idct(&mut c.clone(), &mut full, 8);
            for (bw, bh) in [(2, 2), (4, 4), (8, 4), (4, 8), (2, 4), (8, 2), (1, 2)] {
                let mut out = [0u8; 64];
                block(&mut c.clone(), true, bw, bh, &mut out, 8);
                let (gw, gh) = (8 / bw, 8 / bh);
                for i in 0..bh {
                    for j in 0..bw {
                        let sum: u32 = (i * gh..(i + 1) * gh)
                            .flat_map(|y| (j * gw..(j + 1) * gw).map(move |x| (y, x)))
                            .map(|(y, x)| u32::from(full[y * 8 + x]))
                            .sum();
                        let n = (gw * gh) as u32;
                        assert_eq!(out[i * 8 + j], ((sum + n / 2) / n) as u8, "seed {seed} {bw}x{bh} ({i},{j})");
                    }
                }
            }
        }
    }

    #[test]
    fn a_one_sample_block_is_its_dc_value() {
        for dc in [-1200, -80, 0, 80, 1200] {
            let mut c = [0i32; 64];
            c[0] = dc;
            c[9] = 37;
            let mut out = [0u8; 1];
            block(&mut c, true, 1, 1, &mut out, 1);
            assert_eq!(out[0], idct::dc_sample(dc), "dc {dc}");
        }
    }
}
