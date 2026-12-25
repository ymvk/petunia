// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The decoding tables of the sequences section.
//!
//! A table stores, per state, the FSE transition together with what the
//! state's code means (a baseline and a count of extra bits), so a sequence
//! takes no separate code lookup.
//!
//! The rows come in two layouts, each the one that its CPU reads fastest:
//! [`whole`] packs everything into 64 bits, and [`halves`], for AArch64,
//! packs it into 32.

use crate::Error;

#[cfg(target_arch = "aarch64")]
mod halves;
#[cfg(target_arch = "aarch64")]
pub(crate) use halves::*;
#[cfg(not(target_arch = "aarch64"))]
mod whole;
#[cfg(not(target_arch = "aarch64"))]
pub(crate) use whole::*;

/// The literal length distribution of predefined mode, at accuracy log 6.
pub(crate) const LL_DEFAULT: [i16; 36] =
    [4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1];

/// The match length distribution of predefined mode, at accuracy log 6.
pub(crate) const ML_DEFAULT: [i16; 53] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];

/// The offset code distribution of predefined mode, at accuracy log 5.
pub(crate) const OF_DEFAULT: [i16; 29] =
    [1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1];

/// Literal length codes 16 to 35, as (baseline, extra bits).
const LL_CODES: [(u32, u8); 20] = [
    (16, 1),
    (18, 1),
    (20, 1),
    (22, 1),
    (24, 2),
    (28, 2),
    (32, 3),
    (40, 3),
    (48, 4),
    (64, 6),
    (128, 7),
    (256, 8),
    (512, 9),
    (1024, 10),
    (2048, 11),
    (4096, 12),
    (8192, 13),
    (16384, 14),
    (32768, 15),
    (65536, 16),
];

/// Match length codes 32 to 52, as (baseline, extra bits).
const ML_CODES: [(u32, u8); 21] = [
    (35, 1),
    (37, 1),
    (39, 1),
    (41, 1),
    (43, 2),
    (47, 2),
    (51, 3),
    (59, 3),
    (67, 4),
    (83, 4),
    (99, 5),
    (131, 7),
    (259, 8),
    (515, 9),
    (1027, 10),
    (2051, 11),
    (4099, 12),
    (8195, 13),
    (16387, 14),
    (32771, 15),
    (65539, 16),
];

const fn ll_code(c: u8) -> (u32, u8) {
    if c < 16 { (c as u32, 0) } else { LL_CODES[c as usize - 16] }
}

const fn ml_code(c: u8) -> (u32, u8) {
    if c < 32 { (c as u32 + 3, 0) } else { ML_CODES[c as usize - 32] }
}

/// One of the three symbol types.
#[derive(Clone, Copy)]
pub(crate) struct Kind {
    pub max_log: u8,
    pub max_symbol: usize,
}

pub(crate) const LL: Kind = Kind { max_log: 9, max_symbol: 35 };
// The format allows offset codes up to 31, which the reference decoder takes.
pub(crate) const OF: Kind = Kind { max_log: 8, max_symbol: 31 };
pub(crate) const ML: Kind = Kind { max_log: 9, max_symbol: 52 };

/// On a cache line, whose address the x86-64 loops shift by.
#[repr(align(64))]
pub(crate) struct Aligned<T>(pub T);

/// Where the literal length, offset and match length tables start.
pub(crate) const START: [usize; 3] = [0, 1024, 512];
pub(crate) const ROWS: usize = 1280;

/// One state of a table.
pub(crate) type Row = u64;

/// The three tables in one allocation, reached from one address.
pub(crate) type Tables = [Row; ROWS];

/// More bits than a sequence ever has unread. A cold row, which the fast loops
/// leave to a path of its own, has it among the bits it takes.
const COLD: u64 = 64;

/// The first code with extra bits of the literal and the match lengths.
/// For offsets, the first code of those a near cache may not reach back to.
pub(crate) const FIRST_LONG: [usize; 3] = [16, 19, 32];

const SPREAD: Error = Error::Corrupt("FSE distribution does not spread over the table");

/// The symbol of no code, in no cell that is read.
const NONE: u8 = 63;

/// Whether few states of a table have codes from [`FIRST_LONG`] on.
pub(crate) fn few_long(which: usize, probs: &[i16], log: u8) -> bool {
    let long: usize = probs.iter().skip(FIRST_LONG[which]).map(|p| usize::from(p.unsigned_abs())).sum();
    long * 8 <= 1 << log
}

/// Fill table `which` from a distribution on a scale of `1 << log`, with the
/// states [`crate::fse::build`] gives. In a `plain` table of lengths, every
/// row with extra bits is cold.
pub(crate) fn build(t: &mut Tables, which: usize, probs: &[i16], log: u8, plain: bool) -> Result<(), Error> {
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    if std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("bmi2")
        && std::is_x86_feature_detected!("lzcnt")
    {
        // SAFETY: the CPU has them, checked above.
        #[allow(unsafe_code)]
        return unsafe { build_avx2(t, which, probs, log, plain) };
    }
    build_body(t, which, probs, log, plain)
}

/// [`build`] compiled for AVX2, BMI1, BMI2 and LZCNT.
///
/// # Safety
///
/// The CPU must support them.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[allow(unsafe_code)]
unsafe fn build_avx2(t: &mut Tables, which: usize, probs: &[i16], log: u8, plain: bool) -> Result<(), Error> {
    build_body(t, which, probs, log, plain)
}

/// The symbols in the order the spread hands out their cells, each as often as
/// it has cells, with room to write 32 at a time.
type Hand = [u8; 512 + 32];

/// How far the spread moves from one cell to the next.
const fn stride(size: usize) -> usize {
    (size >> 1) + (size >> 3) + 3
}

/// Deal the symbols of `hand` out: the symbol of every cell. The cells from
/// `top` up are set apart, and the symbol a stride brings there goes to the
/// next cell as well. What it leaves there is one too many of a symbol, past
/// all the cells that count.
#[inline(always)]
fn deal(hand: &Hand, size: usize, top: usize) -> [u8; 512] {
    let mut symbols = [0u8; 512];
    let (mask, stride) = (size - 1, stride(size));
    let mut cell = 0;
    if top == size {
        for four in hand[..size].as_chunks::<4>().0 {
            for (k, &s) in four.iter().enumerate() {
                symbols[(cell + k * stride) & mask & 511] = s;
            }
            cell += 4 * stride;
        }
    } else {
        let mut dealt = 0;
        for _ in 0..size {
            let at = cell & mask;
            symbols[at & 511] = hand[dealt & 511];
            dealt += usize::from(at < top);
            cell += stride;
        }
    }
    symbols
}

/// The cells of a table that is mostly one symbol: which cells have another,
/// a bit each, and what symbol those have.
struct Others {
    marks: [u64; 8],
    symbols: [u8; 512],
}

/// Deal out only the symbols of `hand` before and after `likely`, a range of
/// it. Those before it take the first cells of the spread, and those after it
/// the last: a whole round of strides ends where it began, so their cells are
/// found walking back from there. `count` symbols are in the hand, and the
/// cells from `top` up are passed over.
#[inline(always)]
fn deal_others(hand: &Hand, size: usize, top: usize, count: usize, likely: core::ops::Range<usize>) -> Others {
    let mut others = Others { marks: [0; 8], symbols: [NONE; 512] };
    let (mask, stride) = (size - 1, stride(size));
    let mut put = |cell: usize, i: usize| {
        others.symbols[cell & 511] = hand[i & 511];
        others.marks[cell >> 6 & 7] |= 1 << (cell & 63);
    };
    let (mut cell, mut i) = (0, 0);
    while i < likely.start {
        if cell < top {
            put(cell, i);
            i += 1;
        }
        cell = (cell + stride) & mask;
    }
    let (mut cell, mut i) = (0usize, count);
    while i > likely.end {
        cell = cell.wrapping_sub(stride) & mask;
        if cell < top {
            i -= 1;
            put(cell, i);
        }
    }
    others
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_tables_reach_the_documented_ranges() {
        assert_eq!(ll_code(35), (65536, 16));
        assert_eq!(ml_code(0), (3, 0));
        assert_eq!(ml_code(52), (65539, 16));
    }

    /// Every state of a table against [`crate::fse::build`], for drawn
    /// distributions: even ones and ones that are mostly one symbol, with and
    /// without symbols less likely than one in the table's size.
    #[test]
    fn rows_are_the_states_of_the_plain_table() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut below = |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 33) as usize % n
        };
        let mut rows: Box<Tables> = vec![0; ROWS].into_boxed_slice().try_into().unwrap();
        let mut cells = Vec::new();
        let mut most_one = 0;
        for round in 0..if cfg!(miri) { 40 } else { 6000 } {
            let which = round % 3;
            let kind = [LL, OF, ML][which];
            let log = 5 + below(usize::from(kind.max_log) - 4) as u8;
            let size = 1usize << log;
            let symbols = 1 + below(kind.max_symbol + 1);
            let mut probs = vec![0i16; symbols];
            let mut left = size;
            if below(2) == 0 {
                for p in probs.iter_mut().filter(|_| below(3) == 0) {
                    *p = -1;
                    left -= 1;
                    if left == 0 {
                        break;
                    }
                }
            }
            // One symbol may take most of what is left first.
            if below(2) == 0 && left > 0 {
                let s = below(symbols);
                if probs[s] == 0 {
                    let some = left - below(left / 4 + 1);
                    probs[s] = some as i16;
                    left -= some;
                }
            }
            let free: Vec<usize> = (0..symbols).filter(|&s| probs[s] >= 0).collect();
            if left > 0 && free.is_empty() {
                continue;
            }
            for _ in 0..left {
                probs[free[below(free.len()).min(below(free.len()))]] += 1;
            }
            most_one += usize::from(probs.iter().any(|&p| p as i64 * 4 >= size as i64 * 3));
            crate::fse::build(&probs, log, &mut cells).unwrap();
            for plain in [false, true] {
                build(&mut rows, which, &probs, log, plain).unwrap();
                for (at, cell) in cells.iter().enumerate() {
                    let row = rows[START[which] + at];
                    let what = format!("table {which} plain {plain} log {log} state {at} of {probs:?}");
                    assert_eq!(next(row, which), START[which] + usize::from(cell.base), "{what}");
                    assert_eq!(state_bits(row, which, plain) & 63, u64::from(cell.nb), "{what}");
                    if which == 1 {
                        assert_eq!(extra_bits(row, which) & 63, u64::from(cell.symbol), "{what}");
                    } else {
                        let (base, add) = if which == 0 { ll_code(cell.symbol) } else { ml_code(cell.symbol) };
                        assert_eq!(any_length(row, which, plain), (base as usize, u32::from(add)), "{what}");
                    }
                }
            }
        }
        assert!(cfg!(miri) || most_one > 1000, "{most_one} tables of mostly one symbol");
    }
}
