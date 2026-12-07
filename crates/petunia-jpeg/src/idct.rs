// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// The arithmetic of this file follows an MIT / Apache-2.0 / Zlib licensed
// decoder; see NOTICE at the crate root.

//! The 8x8 integer inverse DCT and the level shift to 8-bit samples.
//!
//! Fixed point with 12 fractional bits. A column pass keeps 2 extra bits
//! (rounding by 512, shifting by 10), and the row pass rounds, adds the 128
//! level shift and shifts by 17, then clamps to 0..=255. All arithmetic wraps,
//! so a corrupt block gives a wrong block rather than a panic. A block whose
//! AC coefficients are all zero takes [`dc_only`], which gives the same samples.

/// Rounding, level shift and the column pass's extra bits, for the row pass.
const ROW_BIAS: i32 = 512 + 65536 + (128 << 17);

/// The full inverse DCT of the dequantised coefficients in natural order,
/// written as 8 rows of 8 samples, `stride` apart. `c` is clobbered.
pub(crate) fn idct(c: &mut [i32; 64], out: &mut [u8], stride: usize) {
    for col in 0..8 {
        let r = column(
            [c[col], c[8 + col], c[16 + col], c[24 + col], c[32 + col], c[40 + col], c[48 + col], c[56 + col]],
            512,
        );
        for (row, v) in r.into_iter().enumerate() {
            c[row * 8 + col] = v >> 10;
        }
    }
    for row in 0..8 {
        let s = &c[row * 8..row * 8 + 8];
        let r = column([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]], ROW_BIAS);
        let o = &mut out[row * stride..row * stride + 8];
        for (o, v) in o.iter_mut().zip(r) {
            *o = (v >> 17).clamp(0, 255) as u8;
        }
    }
}

/// One 8-point pass, returning the eight outputs before their final shift.
#[inline(always)]
fn column(x: [i32; 8], bias: i32) -> [i32; 8] {
    let wa = i32::wrapping_add;
    let ws = i32::wrapping_sub;
    let wm = i32::wrapping_mul;

    // Even part.
    let p1 = wm(wa(x[2], x[6]), 2217);
    let t2 = wa(p1, wm(x[6], -7567));
    let t3 = wa(p1, wm(x[2], 3135));
    let t0 = wa(x[0], x[4]) << 12;
    let t1 = ws(x[0], x[4]) << 12;
    let x0 = wa(wa(t0, t3), bias);
    let x3 = wa(ws(t0, t3), bias);
    let x1 = wa(wa(t1, t2), bias);
    let x2 = wa(ws(t1, t2), bias);

    // Odd part.
    let (o0, o1, o2, o3) = (x[7], x[5], x[3], x[1]);
    let q3 = wa(o0, o2);
    let q4 = wa(o1, o3);
    let q1 = wa(o0, o3);
    let q2 = wa(o1, o2);
    let q5 = wm(wa(q3, q4), 4816);
    let q1 = wa(q5, wm(q1, -3685));
    let q2 = wa(q5, wm(q2, -10497));
    let q3 = wm(q3, -8034);
    let q4 = wm(q4, -1597);
    let o3 = wa(wm(o3, 6149), wa(q1, q4));
    let o2 = wa(wm(o2, 12586), wa(q2, q3));
    let o1 = wa(wm(o1, 8410), wa(q2, q4));
    let o0 = wa(wm(o0, 1223), wa(q1, q3));

    [wa(x0, o3), wa(x1, o2), wa(x2, o1), wa(x3, o0), ws(x3, o0), ws(x2, o1), ws(x1, o2), ws(x0, o3)]
}

/// The one sample value of a block whose AC coefficients are all zero.
pub(crate) fn dc_sample(dc: i32) -> u8 {
    (dc.wrapping_add(4 + 1024) >> 3).clamp(0, 255) as u8
}

/// A block whose AC coefficients are all zero, which is one sample value.
pub(crate) fn dc_only(dc: i32, out: &mut [u8], stride: usize) {
    let v = dc_sample(dc);
    for row in 0..8 {
        out[row * stride..row * stride + 8].fill(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_only_equals_the_full_transform() {
        for dc in -1200..1200 {
            let mut c = [0i32; 64];
            c[0] = dc;
            let mut full = [0u8; 64];
            idct(&mut c, &mut full, 8);
            let mut fast = [0u8; 64];
            dc_only(dc, &mut fast, 8);
            assert_eq!(full, fast, "dc {dc}");
        }
    }

    #[test]
    fn a_flat_block_is_the_level_shifted_dc() {
        // DC 0 is mid-grey; a DC of 8 per level step brightens by one.
        let mut out = [0u8; 64];
        dc_only(0, &mut out, 8);
        assert!(out.iter().all(|&v| v == 128));
        dc_only(80, &mut out, 8);
        assert!(out.iter().all(|&v| v == 138));
    }
}
