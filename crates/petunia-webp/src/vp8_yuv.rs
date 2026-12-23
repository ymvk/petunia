// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Lossy output: chroma upsampled as the format's reference decoder does by
//! default, so the output matches it byte for byte; `petunia_kernels::vp8`
//! converts the result to RGB.
//!
//! Each output row takes its chroma from the two nearest chroma rows, the
//! nearer weighted three times the farther, and across the row from the two
//! nearest chroma columns likewise: weights 9, 3, 3 and 1 in sixteenths. The
//! first row, and the last of an image of even height, have one chroma row
//! only.

x86_v3_items! {
/// Upsample one chroma plane for an output row: `near` is the chroma row
/// nearer the output row, `far` the other, and `out` takes one value per
/// output pixel. Each chroma column is first blended down into `columns`,
/// three parts near to one far; output pixels between two columns then take
/// three parts of the nearer column and one of the other, rounded, and the
/// pixels at either end the column alone.
#[inline(never)]
pub(crate) fn upsample(near: &[u8], far: &[u8], columns: &mut [u16], out: &mut [u8]) {
    let w = out.len();
    let columns = &mut columns[..w.div_ceil(2)];
    for ((c, &n), &f) in columns.iter_mut().zip(near).zip(far) {
        *c = 3 * u16::from(n) + u16::from(f);
    }
    let last = (w - 1) / 2;
    out[0] = ((columns[0] + 2) >> 2) as u8;
    let (pairs, _) = out[1..1 + 2 * last].as_chunks_mut::<2>();
    for (pair, ab) in pairs.iter_mut().zip(columns.windows(2)) {
        let (a, b) = (ab[0], ab[1]);
        *pair = [((3 * a + b + 8) >> 4) as u8, ((a + 3 * b + 8) >> 4) as u8];
    }
    if w.is_multiple_of(2) {
        out[w - 1] = ((columns[last] + 2) >> 2) as u8;
    }
}
}
