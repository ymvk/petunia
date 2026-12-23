// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The inverse transforms, a row at a time.
//!
//! Pixels are ARGB words, alpha in the top byte.

x86_v3_items! {
/// A transform the stream applied, with what undoing it needs.
pub(crate) enum Transform {
    /// Each block of `1 << bits` square pixels predicts from its neighbours
    /// with one of 14 modes; `modes` holds a block's mode, row by row.
    Predictor { bits: u32, row_width: usize, modes: Vec<u8> },
    /// Each block adds multiples of green to red and blue, and of red to blue:
    /// `factors` holds a block's three as the stream codes them in a pixel.
    Color { bits: u32, factors: Vec<u32> },
    /// Green was taken from red and blue.
    SubtractGreen,
    /// Pixels index `colors`; below 17 colours, several share a byte.
    Indexing { bits: u32, row_width: usize, colors: Vec<u32> },
}

/// The four bytes of `a` and `b` added each on its own, wrapping: the low
/// seven bits of each byte add without reaching the next byte, and the top
/// bit is the carry into it flipped by the two top bits.
#[inline(always)]
pub(crate) fn add(a: u32, b: u32) -> u32 {
    const LOW: u32 = 0x7f7f_7f7f;
    ((a & LOW) + (b & LOW)) ^ ((a ^ b) & !LOW)
}

/// The four bytes of `a` and `b` averaged each on its own, rounding down:
/// the shared bits, plus half the bits only one has.
#[inline(always)]
fn avg(a: u32, b: u32) -> u32 {
    (a & b) + (((a ^ b) >> 1) & 0x7f7f_7f7f)
}

/// The spec's `Select`: of `left` and `top`, the one nearer, summed over the
/// four bytes, to the estimate `left + top - top_left`. Its distance from
/// `left` is that of `top` from `top_left`, and the other way round; a tie
/// goes to `top`.
#[inline(always)]
fn select(left: u32, top: u32, top_left: u32) -> u32 {
    let distance = |a: u32, b: u32| -> u32 {
        a.to_le_bytes().iter().zip(b.to_le_bytes()).map(|(&x, y)| u32::from(x.abs_diff(y))).sum()
    };
    if distance(top, top_left) < distance(left, top_left) { left } else { top }
}

const BLACK: u32 = 0xff00_0000;

/// Undo the predictor on row `y` in place; `top` is the previous row as this
/// transform produced it.
#[inline(never)]
pub(crate) fn unpredict(bits: u32, modes: &[u8], y: usize, top: &[u32], row: &mut [u32]) {
    let w = row.len();
    if y == 0 {
        // The first row: black before its first pixel, then each pixel from
        // the one to its left.
        let mut left = BLACK;
        for p in row.iter_mut() {
            left = add(*p, left);
            *p = left;
        }
        return;
    }
    // A later row's first pixel predicts from the one above it; the rest
    // follow the mode image, a run of blocks with one mode at a time.
    row[0] = add(row[0], top[0]);
    let per_row = w.div_ceil(1 << bits);
    let modes = &modes[(y >> bits) * per_row..][..per_row];
    let mut block = 0;
    while block < per_row {
        let mode = modes[block];
        let run = modes[block..].iter().take_while(|&&m| m == mode).count();
        let from = if block == 0 { 1 } else { block << bits };
        let to = ((block + run) << bits).min(w);
        block += run;
        if from >= to {
            continue;
        }
        match mode {
            1 => serial(row, top, from, to, |l, _, _, _| l),
            2 => vertical(row, top, from, to, |_, t, _| t),
            3 => vertical(row, top, from, to, |_, _, tr| tr),
            4 => vertical(row, top, from, to, |tl, _, _| tl),
            5 => serial(row, top, from, to, |l, _, t, tr| avg(avg(l, tr), t)),
            6 => serial(row, top, from, to, |l, tl, _, _| avg(l, tl)),
            7 => serial(row, top, from, to, |l, _, t, _| avg(l, t)),
            8 => vertical(row, top, from, to, |tl, t, _| avg(tl, t)),
            9 => vertical(row, top, from, to, |_, t, tr| avg(t, tr)),
            10 => serial(row, top, from, to, |l, tl, t, tr| avg(avg(l, tl), avg(t, tr))),
            11 => serial(row, top, from, to, |l, tl, t, _| select(l, t, tl)),
            12 => petunia_kernels::vp8l::add_gradient(row, top, from, to),
            13 => petunia_kernels::vp8l::add_half_gradient(row, top, from, to),
            _ => {
                for p in &mut row[from..to] {
                    *p = add(*p, BLACK);
                }
            }
        }
    }
}

/// Run a mode that reads the left pixel over `row[x..end]`, `x >= 1`. The
/// last column's top-right neighbour is the row's own first pixel.
#[inline(always)]
fn serial(
    row: &mut [u32],
    top: &[u32],
    x: usize,
    end: usize,
    pred: impl Fn(u32, u32, u32, u32) -> u32,
) {
    let w = row.len();
    let inner = end.min(w - 1);
    let mut left = row[x - 1];
    if x < inner {
        let tops = &top[x - 1..inner + 1];
        for (p, t) in row[x..inner].iter_mut().zip(tops.windows(3)) {
            left = add(*p, pred(left, t[0], t[1], t[2]));
            *p = left;
        }
    }
    if end == w {
        let first = row[0];
        row[w - 1] = add(row[w - 1], pred(left, top[w - 2], top[w - 1], first));
    }
}

/// Run a mode that reads only the row above over `row[x..end]`, `x >= 1`.
#[inline(always)]
fn vertical(
    row: &mut [u32],
    top: &[u32],
    x: usize,
    end: usize,
    pred: impl Fn(u32, u32, u32) -> u32,
) {
    let w = row.len();
    let inner = end.min(w - 1);
    if x < inner {
        let tops = &top[x - 1..inner + 1];
        for (p, t) in row[x..inner].iter_mut().zip(tops.windows(3)) {
            *p = add(*p, pred(t[0], t[1], t[2]));
        }
    }
    if end == w {
        let first = row[0];
        row[w - 1] = add(row[w - 1], pred(top[w - 2], top[w - 1], first));
    }
}

/// Undo the colour transform on row `y` in place.
#[inline(never)]
pub(crate) fn uncolor(bits: u32, factors: &[u32], y: usize, row: &mut [u32]) {
    let per_row = row.len().div_ceil(1 << bits);
    let factors = &factors[(y >> bits) * per_row..][..per_row];
    for (block, &f) in row.chunks_mut(1 << bits).zip(factors) {
        let green_to_red = i32::from(f as u8 as i8);
        let green_to_blue = i32::from((f >> 8) as u8 as i8);
        let red_to_blue = i32::from((f >> 16) as u8 as i8);
        for p in block {
            let green = i32::from((*p >> 8) as u8 as i8);
            let red = (((*p >> 16) & 0xff) as i32 + ((green_to_red * green) >> 5)) & 0xff;
            let blue = ((*p & 0xff) as i32
                + ((green_to_blue * green) >> 5)
                + ((red_to_blue * i32::from(red as u8 as i8)) >> 5))
                & 0xff;
            *p = (*p & 0xff00_ff00) | (red as u32) << 16 | blue as u32;
        }
    }
}

/// Add green back to red and blue, in place: green, copied into the red
/// and blue bytes, added bytewise.
#[inline(never)]
pub(crate) fn add_green(row: &mut [u32]) {
    for p in row {
        *p = add(*p, ((*p >> 8) & 0xff) * 0x0001_0001);
    }
}

/// Replace indices by colours: `packed` holds `1 << bits` indices a pixel.
#[inline(never)]
pub(crate) fn unindex(bits: u32, colors: &[u32], packed: &[u32], row: &mut [u32]) {
    if bits == 0 {
        for (out, &p) in row.iter_mut().zip(packed) {
            *out = colors[((p >> 8) & 0xff) as usize];
        }
        return;
    }
    // Each packed green byte holds `1 << bits` indices of `8 >> bits` bits,
    // the first in the lowest bits.
    let index_bits = 8 >> bits;
    for (pixels, &p) in row.chunks_mut(1 << bits).zip(packed) {
        let mut indices = (p >> 8) & 0xff;
        for out in pixels {
            *out = colors[(indices & ((1 << index_bits) - 1)) as usize];
            indices >>= index_bits;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytewise_helpers_match_per_channel_arithmetic() {
        let a = 0x80ff_017fu32;
        let b = 0x81_02_ff_81u32;
        assert_eq!(add(a, b), 0x0101_0000);
        assert_eq!(avg(a, b), 0x8080_8080);
    }

    #[test]
    fn select_takes_the_neighbour_nearer_the_gradient() {
        // |left - top_left| = |top - top_left| = 1: a tie keeps top.
        assert_eq!(select(1, 3, 2), 3);
        // Left is farther from top-left than top is: left.
        assert_eq!(select(2, 1, 0), 2);
        assert_eq!(select(1, 5, 0), 5);
    }
}
}
