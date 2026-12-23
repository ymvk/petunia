// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Lossy reconstruction: intra prediction and the inverse transforms (RFC
//! 6386, sections 12 and 14); `petunia_kernels::vp8` holds the 4x4 inverse
//! transform and the loop filter (section 15).
//!
//! A macroblock is predicted and reconstructed in three small planes of its
//! own, luma and each chroma; the pixels around it come in as arguments. The
//! loop filter runs over the rows of a whole macroblock row afterwards.

x86_v3_items! {
/// The four whole-block modes of 16x16 luma and of chroma, in the order
/// RFC 6386 numbers them.
pub(crate) const DC_PRED: u8 = 0;
pub(crate) const V_PRED: u8 = 1;
pub(crate) const H_PRED: u8 = 2;
pub(crate) const TM_PRED: u8 = 3;

/// The subblock mode each whole-block mode stands in for as the context of
/// a neighbouring subblock's mode.
pub(crate) const AS_SUBBLOCK: [u8; 4] = [B_DC_PRED, B_VE_PRED, B_HE_PRED, B_TM_PRED];

/// The subblock modes in the order RFC 6386 numbers them.
pub(crate) const B_DC_PRED: u8 = 0;
pub(crate) const B_TM_PRED: u8 = 1;
pub(crate) const B_VE_PRED: u8 = 2;
pub(crate) const B_HE_PRED: u8 = 3;
pub(crate) const B_LD_PRED: u8 = 4;
pub(crate) const B_RD_PRED: u8 = 5;
pub(crate) const B_VR_PRED: u8 = 6;
pub(crate) const B_VL_PRED: u8 = 7;
pub(crate) const B_HD_PRED: u8 = 8;
pub(crate) const B_HU_PRED: u8 = 9;

#[inline(always)]
fn avg3(a: u8, b: u8, c: u8) -> u8 {
    ((u16::from(a) + 2 * u16::from(b) + u16::from(c) + 2) >> 2) as u8
}

#[inline(always)]
fn avg2(a: u8, b: u8) -> u8 {
    ((u16::from(a) + u16::from(b) + 1) >> 1) as u8
}

#[inline(always)]
fn clip(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Predict an `N`-square block into `out`, rows `N` apart, with one of the
/// four whole-block modes from the pixels `above` it, to its `left` and at
/// its `corner`: the 16x16 luma of a macroblock or one of its 8x8 chroma
/// blocks. `top` and `left_side` say whether the macroblock has neighbours
/// there; DC prediction leaves out a missing side.
#[inline(always)]
fn predict_square<const N: usize>(
    out: &mut [u8],
    above: &[u8; N],
    left: &[u8; N],
    corner: u8,
    mode: u8,
    top: bool,
    left_side: bool,
) {
    let mut put = |r: usize, values: [u8; N]| out[N * r..N * r + N].copy_from_slice(&values);
    match mode {
        DC_PRED => {
            let sum = |v: &[u8; N]| v.iter().map(|&x| u32::from(x)).sum::<u32>();
            // The mean of the sides present, rounded; 128 with neither.
            let n = N as u32;
            let mean = match (top, left_side) {
                (true, true) => (sum(above) + sum(left) + n) / (2 * n),
                (true, false) => (sum(above) + n / 2) / n,
                (false, true) => (sum(left) + n / 2) / n,
                (false, false) => 128,
            } as u8;
            for r in 0..N {
                put(r, [mean; N]);
            }
        }
        TM_PRED => {
            let corner = i32::from(corner);
            for (r, &s) in left.iter().enumerate() {
                put(r, std::array::from_fn(|c| clip(i32::from(s) + i32::from(above[c]) - corner)));
            }
        }
        V_PRED => {
            for r in 0..N {
                put(r, *above);
            }
        }
        _ => {
            for (r, &s) in left.iter().enumerate() {
                put(r, [s; N]);
            }
        }
    }
}

/// Predict the luma of a 16x16 macroblock.
pub(crate) fn predict_luma(
    out: &mut [u8; 256],
    above: &[u8; 16],
    left: &[u8; 16],
    corner: u8,
    mode: u8,
    top: bool,
    left_side: bool,
) {
    predict_square(out, above, left, corner, mode, top, left_side);
}

/// Predict one 8x8 chroma plane of a macroblock.
pub(crate) fn predict_chroma(
    out: &mut [u8; 64],
    above: &[u8; 8],
    left: &[u8; 8],
    corner: u8,
    mode: u8,
    top: bool,
    left_side: bool,
) {
    predict_square(out, above, left, corner, mode, top, left_side);
}

/// A 4x4 block whose cell at row `r`, column `c` is `f(r, c)`.
#[inline(always)]
fn grid(f: impl Fn(usize, usize) -> u8) -> [[u8; 4]; 4] {
    std::array::from_fn(|r| std::array::from_fn(|c| f(r, c)))
}

/// Predict a 4x4 luma subblock with a subblock mode into `out`, whose
/// rows lie `stride` apart from `at`. `edge` holds the pixels around the
/// block read from the bottom-left up to the corner and then right along
/// the row above: the four to the left (lowest first), the corner, the four
/// above, the four above-right, and the last of those once more. Each
/// directional mode averages two or three neighbours along that edge, and
/// which ones follows from the cell's row `r` and column `c`.
pub(crate) fn predict_subblock(edge: &[u8; 14], out: &mut [u8], at: usize, stride: usize, mode: u8) {
    // Averages of three edge pixels around `q`, and of two from `q`.
    let three = |q: usize| avg3(edge[q - 1], edge[q], edge[q + 1]);
    let two = |q: usize| avg2(edge[q], edge[q + 1]);
    const CORNER: usize = 4;
    // Signed zones for the two half-diagonal modes.
    let zone = |a: usize, b: usize| 2 * a as isize - b as isize;
    let block = match mode {
        B_DC_PRED => {
            let sum: u32 = edge[..4].iter().chain(&edge[5..9]).map(|&p| u32::from(p)).sum();
            [[((sum + 4) >> 3) as u8; 4]; 4]
        }
        B_TM_PRED => grid(|r, c| clip(i32::from(edge[3 - r]) + i32::from(edge[5 + c]) - i32::from(edge[CORNER]))),
        B_VE_PRED => grid(|_, c| three(5 + c)),
        // The bottom row's average runs off the edge and repeats its end.
        B_HE_PRED => grid(|r, _| if r == 3 { avg3(edge[1], edge[0], edge[0]) } else { three(3 - r) }),
        B_LD_PRED => grid(|r, c| three(6 + r + c)),
        B_RD_PRED => grid(|r, c| three(CORNER + c - r)),
        B_VR_PRED => grid(|r, c| match zone(c, r) {
            z if z < 0 => three((5 + z) as usize),
            z if z % 2 == 0 => two(CORNER + (z / 2) as usize),
            z => three(CORNER + ((z + 1) / 2) as usize),
        }),
        // Down the left: rows alternate between two and three pixels, each a
        // step further right, but for two cells at the far end.
        B_VL_PRED => grid(|r, c| match (r, c) {
            (2, 3) => three(10),
            (3, 3) => three(11),
            _ if r % 2 == 0 => two(5 + c + r / 2),
            _ => three(6 + c + r / 2),
        }),
        B_HD_PRED => grid(|r, c| match zone(r, c) {
            z if z < 0 => three((3 - z) as usize),
            z if z % 2 == 0 => two(3 - (z / 2) as usize),
            z => three(3 - ((z - 1) / 2) as usize),
        }),
        // B_HU_PRED, up the left edge, ending on its last pixel.
        _ => grid(|r, c| match 2 * r + c {
            z if z >= 6 => edge[0],
            5 => avg3(edge[1], edge[0], edge[0]),
            z if z % 2 == 0 => two(2 - z / 2),
            z => three(3 - z.div_ceil(2)),
        }),
    };
    for (r, row) in block.iter().enumerate() {
        out[at + r * stride..][..4].copy_from_slice(row);
    }
}

/// Add a block whose only non-zero coefficient is its DC.
pub(crate) fn dc_add(dc: i16, out: &mut [u8], at: usize, stride: usize) {
    let v = (i32::from(dc) + 4) >> 3;
    for r in 0..4 {
        for p in &mut out[at + r * stride..][..4] {
            *p = clip(i32::from(*p) + v);
        }
    }
}

/// The inverse Walsh-Hadamard transform of the second-order block (RFC 6386,
/// section 14.3): the DC of each of the 16 luma blocks, block `n` (in raster
/// order) written to `out[16 * n]`.
pub(crate) fn inverse_wht(input: &[i16; 16], out: &mut [i16]) {
    // Sums and differences of the outer pair and the inner pair, combined.
    fn butterfly([w, x, y, z]: [i32; 4]) -> [i32; 4] {
        let (outer_sum, outer_diff) = (w + z, w - z);
        let (inner_sum, inner_diff) = (x + y, x - y);
        [outer_sum + inner_sum, outer_diff + inner_diff, outer_sum - inner_sum, outer_diff - inner_diff]
    }
    let at = |r: usize, c: usize| i32::from(input[4 * r + c]);
    // Columns first: `columns[c][r]` is row `r` of column `c`.
    let columns: [[i32; 4]; 4] = std::array::from_fn(|c| butterfly([at(0, c), at(1, c), at(2, c), at(3, c)]));
    for r in 0..4 {
        let row = butterfly([columns[0][r], columns[1][r], columns[2][r], columns[3][r]]);
        for (c, v) in row.into_iter().enumerate() {
            out[16 * (4 * r + c)] = ((v + 3) >> 3) as i16;
        }
    }
}

}
