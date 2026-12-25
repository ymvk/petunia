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
use petunia_kernels::vp8::Residuals;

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
            // The pixel to the left plus the difference between the one above and the corner, cut to a byte.
            for (r, &s) in left.iter().enumerate() {
                put(
                    r,
                    above.map(|a| s.saturating_add(a.saturating_sub(corner)).saturating_sub(corner.saturating_sub(a))),
                );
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

/// Predicted pixels with their residuals added and taken off.
#[inline(always)]
pub(crate) fn add<const N: usize>(pixels: &mut [u8; N], more: &[u8; N], less: &[u8; N]) {
    for ((px, &more), &less) in pixels.iter_mut().zip(more).zip(less) {
        *px = px.saturating_add(more).saturating_sub(less);
    }
}

/// [`add`] for a 16x16 macroblock, whose residuals come block by block.
pub(crate) fn add_blocks(out: &mut [u8; 256], residuals: Residuals) {
    for (r, row) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        // Row `r % 4` of each of the four blocks, side by side.
        let line =
            |of: &[[u8; 64]; 4]| -> [u8; 16] { std::array::from_fn(|c| of[r / 4][16 * (c / 4) + 4 * (r % 4) + c % 4]) };
        add(row, &line(residuals.more), &line(residuals.less));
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
