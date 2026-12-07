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

//! Chroma upsampling by two, a triangle filter in each direction.
//!
//! Each output sample is `(3 * near + far + 2) >> 2` of the two input samples
//! it falls between. At the ends of a row, and at the first and last row of
//! the padded component, the edge sample stands in for its missing neighbour.
//! Upsampling in both directions runs the vertical filter, rounds, then the
//! horizontal one.

/// Double a row horizontally. `out` is exactly twice `input`, which holds at
/// least two samples.
pub(crate) fn h2(input: &[u8], out: &mut [u8]) {
    debug_assert_eq!(out.len(), 2 * input.len());
    h2_pairs(input, 1, input.len() - 1, &mut out[2..]);
    h2_ends(input, out);
}

/// The output pairs of interior samples `[i0, i1)` of [`h2`], written from the
/// start of `out`. Needs `1 <= i0` and `i1 < input.len()`.
pub(crate) fn h2_pairs(input: &[u8], i0: usize, i1: usize, out: &mut [u8]) {
    let done = crate::simd::upsample_h2_pairs(input, i0, i1, out);
    for (o, i) in out[2 * done..].as_chunks_mut::<2>().0.iter_mut().zip(i0 + done..i1) {
        o[0] = tri(input[i], input[i - 1]);
        o[1] = tri(input[i], input[i + 1]);
    }
}

/// The first and last output pairs of [`h2`].
pub(crate) fn h2_ends(input: &[u8], out: &mut [u8]) {
    let n = input.len();
    out[0] = input[0];
    out[1] = tri(input[0], input[1]);
    out[2 * n - 2] = tri(input[n - 1], input[n - 2]);
    out[2 * n - 1] = input[n - 1];
}

/// `(3 * near + far + 2) >> 2`.
#[inline(always)]
fn tri(near: u8, far: u8) -> u8 {
    ((3 * u16::from(near) + u16::from(far) + 2) >> 2) as u8
}

/// Columns `[x0, x1)` of [`h2`] of a row of `n` samples, written to
/// `out[..x1 - x0]`. `input` holds the row from its sample `base` on, as far
/// as the window's columns and their neighbours reach. Samples inside the row
/// use their real neighbours, so a narrow window gives the same values as the
/// whole row.
pub(crate) fn h2_window(input: &[u8], base: usize, n: usize, x0: usize, x1: usize, out: &mut [u8]) {
    // Whole pairs of interior samples take the loop the compiler vectorises;
    // the window's ragged ends and the row's edges go sample by sample.
    let i0 = x0.div_ceil(2).max(1);
    let i1 = (x1 / 2).min(n - 1);
    if i1 <= i0 {
        return h2_samples(input, base, n, x0, x1, out);
    }
    h2_samples(input, base, n, x0, 2 * i0, out);
    h2_pairs(input, i0 - base, i1 - base, &mut out[2 * i0 - x0..]);
    h2_samples(input, base, n, 2 * i1, x1, &mut out[2 * i1 - x0..]);
}

/// Columns `[x0, x1)` of [`h2`], one at a time, written to `out[..x1 - x0]`,
/// from a row of `n` samples held from sample `base` on.
fn h2_samples(input: &[u8], base: usize, n: usize, x0: usize, x1: usize, out: &mut [u8]) {
    for (o, x) in out[..x1 - x0].iter_mut().zip(x0..x1) {
        let i = x / 2 - base;
        *o = if x == 0 || x == 2 * n - 1 {
            input[i]
        } else if x.is_multiple_of(2) {
            tri(input[i], input[i - 1])
        } else {
            tri(input[i], input[i + 1])
        };
    }
}

/// One row of vertical doubling, `cur` filtered toward its neighbour row `near`.
pub(crate) fn v2(cur: &[u8], near: &[u8], out: &mut [u8]) {
    let done = crate::simd::upsample_v2(cur, near, out);
    for ((o, &c), &n) in out[done..].iter_mut().zip(&cur[done..]).zip(&near[done..]) {
        *o = tri(c, n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h2_endpoints_and_interior() {
        let mut out = [0u8; 8];
        h2(&[10, 20, 30, 40], &mut out);
        // 10, (30+20+2)/4=13, (60+10+2)/4=18, (60+30+2)/4=23, ... 40.
        assert_eq!(out, [10, 13, 18, 23, 28, 33, 38, 40]);
    }

    #[test]
    fn the_window_matches_the_whole_row() {
        let input: Vec<u8> = (0..37u32).map(|i| (i * 53 % 251) as u8).collect();
        let mut full = vec![0u8; 74];
        h2(&input, &mut full);
        for x0 in 0..74 {
            for x1 in x0 + 1..=74 {
                let mut w = vec![0u8; x1 - x0];
                h2_window(&input, 0, input.len(), x0, x1, &mut w);
                assert_eq!(w, full[x0..x1], "[{x0}, {x1})");
                // The same from only the samples the window reads, a sample
                // to each side of its own where the row has one.
                let (lo, hi) = ((x0 / 2).saturating_sub(1), ((x1 - 1) / 2 + 2).min(input.len()));
                let mut held = vec![0u8; x1 - x0];
                h2_window(&input[lo..hi], lo, input.len(), x0, x1, &mut held);
                assert_eq!(held, full[x0..x1], "[{x0}, {x1}) held from {lo}");
            }
        }
    }
}
