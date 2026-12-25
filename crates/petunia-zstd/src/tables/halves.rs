// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Rows of 32 bits, stored twice, since the fast loops read a row by an index
//! with one bit of the stream left below it.
//!
//! From bit 0, an offset's holds
//! - its extra bits, in 6;
//! - 63 less its state bits, in 6;
//! - both kinds of bits together, in 6;
//! - 3 zero bits;
//! - the row its next state counts from, in 11.
//!
//! A length's has its next state, counted from its table's start, in the top 9
//! bits, and three bits below that, zeros for literals and ones for matches.
//! In a plain table the others are, from bit 0,
//! - its state bits, in 8, and [`COLD`] more if it has extra bits;
//! - its code, in 6, plus [`MATCH`] for a match: the length itself, where it
//!   has no extra bits.
//!
//! In another they are
//! - its extra bits, in 8, or [`COLD`] if its length may be 256 or more;
//! - its state bits, in 4, and 2 zero bits;
//! - its code as in a plain table, in 6.

use super::*;

/// Whether the two tables of lengths are plain or not together, as the loops
/// need them to be here.
pub(crate) const TOGETHER: bool = true;

/// What a match length's code is higher by in its rows, and its codes'
/// places in [`LENGTHS`] past the literal lengths'.
const MATCH: usize = 3;
const MATCHES: usize = 64;
/// Where the rows of a table hold the next state.
const NEXT: [u32; 3] = [23, 21, 23];

/// The lengths' codes, literals' and then matches': the baselines, with the
/// extra bits above their 24 bits; then the baselines less `1 << extra bits`.
pub(crate) static LENGTHS: Aligned<[u32; 256]> = {
    let mut t = [0; 256];
    let mut c = 0;
    while c < 53 {
        if c < 36 {
            let (base, add) = ll_code(c as u8);
            t[c] = base | (add as u32) << 24;
            t[128 + c] = base.wrapping_sub(1 << add);
        }
        let (base, add) = ml_code(c as u8);
        t[MATCHES + MATCH + c] = base | (add as u32) << 24;
        t[128 + MATCHES + MATCH + c] = base.wrapping_sub(1 << add);
        c += 1;
    }
    Aligned(t)
};

/// A row's half of a code without its state bits and its next state.
const fn fixed(which: usize, plain: bool, code: u8) -> u64 {
    if which == 1 {
        let add = code as u64;
        return add | 63 << 6 | add << 12 | (START[1] as u64) << NEXT[1];
    }
    let (base, add) = if which == 0 { ll_code(code) } else { ml_code(code) };
    let (code, ones) = if which == 0 { (code as u64, 0) } else { ((code as usize + MATCH) as u64, 7 << 20) };
    if plain {
        ones | code << 8 | if add != 0 { COLD } else { 0 }
    } else {
        ones | code << 14 | if base > 255 { COLD } else { add as u64 }
    }
}

/// What each state bit adds to a row's half.
const fn per_bit(which: usize, plain: bool) -> u64 {
    if which == 1 {
        (1 << 12) - (1 << 6)
    } else if plain {
        1
    } else {
        1 << 8
    }
}

/// [`fixed`] of every code, by table, for tables that are not and are plain.
static SHARED: [[[u32; 64]; 2]; 3] = {
    let mut t = [[[0; 64]; 2]; 3];
    let mut c = 0;
    while c < 53 {
        let mut plain = 0;
        while plain < 2 {
            if c < 36 {
                t[0][plain][c] = fixed(0, plain == 1, c as u8) as u32;
            }
            if c < 32 {
                t[1][plain][c] = fixed(1, false, c as u8) as u32;
            }
            t[2][plain][c] = fixed(2, plain == 1, c as u8) as u32;
            plain += 1;
        }
        c += 1;
    }
    t
};

/// A row of its half.
#[inline(always)]
const fn twice(half: u64) -> Row {
    half | half << 32
}

/// A symbol of `n` cells steps through the numbers `n..2 * n`, in cell order.
/// A number shifted up by the state bits of `n` is its state's place on a
/// line from `size` to under `4 * size`. Up to `2 * size` the next state
/// counts from that place less `size`; past it the state takes a bit less
/// and counts from half the place, less `size`. So the cells take their
/// symbol's running row, which moves a fixed step along the line, and one
/// pass over the table then sets the rows past `2 * size` right.
#[inline(always)]
pub(super) fn build_body(t: &mut Tables, which: usize, probs: &[i16], log: u8, plain: bool) -> Result<(), Error> {
    let size = 1usize << log;
    let codes = &SHARED[which][usize::from(plain)];
    let (at, per_bit) = (NEXT[which], per_bit(which, plain));
    // What a place on the line counts from; the first row whose place is past
    // `2 * size`; and what a row past it loses with half its place.
    let start = if which == 1 { START[1] as u64 } else { 0 };
    let from = (size as u64).wrapping_neg() << at;
    let past = (start + size as u64) << at;
    let fix = per_bit.wrapping_sub(start.wrapping_sub(size as u64) << (at - 1));
    let line = u64::MAX << at;
    let mut row = [0u64; 64];
    let mut slope = [0u64; 64];
    let mut by = [0u32; 64];
    let mut hand: Hand = [0; 512 + 32];
    // The symbols less likely than one in `size`, which have a cell each set
    // apart for them, from the last one down.
    let mut apart = [0u8; 64];
    let (mut n, mut rare) = (0, 0);
    let (mut most, mut likely, mut before) = (0, 0, 0);
    for (s, (&p, c)) in probs.iter().zip(codes).enumerate() {
        let count = u64::from(p.unsigned_abs());
        let nb = u64::from(log).wrapping_sub(u64::from((count | 1).ilog2()));
        row[s] = u64::from(*c)
            .wrapping_add(nb.wrapping_mul(per_bit))
            .wrapping_add(count.wrapping_shl(nb as u32) << at)
            .wrapping_add(from);
        by[s] = nb as u32 + at;
        slope[s] = 1u64.wrapping_shl(by[s]);
        let run = p.max(0) as usize;
        hand[n.min(512)..][..32].copy_from_slice(&[s as u8; 32]);
        if run > 32 {
            hand.get_mut(n..n + run).ok_or(SPREAD)?.fill(s as u8);
        }
        (most, likely, before) = if run > most { (run, s, n) } else { (most, likely, before) };
        n += run;
        apart[rare & 63] = s as u8;
        rare += usize::from(p < 0);
    }
    if n + rare != size {
        return Err(SPREAD);
    }
    // Past the last symbol dealt may be one of those set apart.
    hand[n] = NONE;
    let cells = &mut t[START[which]..][..size];
    // A row whose place is past `2 * size` takes a bit less, from half the
    // place.
    let last = |row: u64| {
        let less = row.wrapping_sub((row & line) >> 1).wrapping_sub(fix);
        core::hint::select_unpredictable(row >= past, less, row)
    };
    if most * 4 >= size * 3 {
        // Mostly one symbol: its rows run from each cell of another to the
        // next.
        let Others { marks, symbols } = deal_others(&hand, size, n, n, before..before + most);
        // Its rows are past `2 * size` from one of them on, `turn` rows ahead.
        let (mut next, mut by) = (row[likely & 63], by[likely & 63]);
        let mut turn = most.next_power_of_two() - most;
        if turn == 0 {
            turn = usize::MAX;
        }
        let ramp = |by: u32| -> [u64; 16] { core::array::from_fn(|k| twice((k as u64).wrapping_shl(by))) };
        let mut steps = ramp(by);
        let mut at = 0;
        let mut run = |cells: &mut [u64], at: usize, end: usize| {
            let mut n = end - at;
            if n < turn
                && n <= 16
                && let Some(to) = cells.get_mut(at..at + 16)
            {
                let to: &mut [u64; 16] = to.try_into().unwrap();
                let both = twice(next);
                for (to, step) in to.iter_mut().zip(&steps) {
                    *to = both.wrapping_add(*step);
                }
                next = next.wrapping_add((n as u64).wrapping_shl(by));
                turn -= n;
                return;
            }
            let mut at = at;
            while n != 0 {
                let some = n.min(16).min(turn);
                let both = twice(next);
                for (to, step) in cells[at..at + some].iter_mut().zip(&steps) {
                    *to = both.wrapping_add(*step);
                }
                next = next.wrapping_add((some as u64).wrapping_shl(by));
                (at, n, turn) = (at + some, n - some, turn - some);
                if turn == 0 {
                    (next, by, turn) = (last(next), by - 1, usize::MAX);
                    steps = ramp(by);
                }
            }
        };
        for (w, &mark) in marks.iter().enumerate() {
            let mut mark = mark;
            while mark != 0 {
                let cell = w * 64 + mark.trailing_zeros() as usize;
                mark &= mark - 1;
                run(cells, at, cell);
                let s = usize::from(symbols[cell & 511] & 63);
                cells[cell] = twice(last(row[s]));
                row[s] = row[s].wrapping_add(slope[s]);
                at = cell + 1;
            }
        }
        run(cells, at, n);
    } else {
        // Two cells at a time: neighbours often share a symbol, and the second
        // then need not wait for the first one's row to come back from memory.
        let symbols = deal(&hand, size, n);
        for (to, pair) in cells.as_chunks_mut::<2>().0.iter_mut().zip(symbols.as_chunks::<2>().0) {
            let (s, u) = (usize::from(pair[0] & 63), usize::from(pair[1] & 63));
            let first = row[s];
            let more = first.wrapping_add(slope[s]);
            let second = core::hint::select_unpredictable(s == u, more, row[u]);
            *to = [twice(last(first)), twice(last(second))];
            row[s] = more;
            row[u] = second.wrapping_add(slope[u]);
        }
    }
    for (i, &s) in apart[..rare & 63].iter().enumerate() {
        cells[(size - 1 - i) & (size - 1)] = twice(last(row[usize::from(s & 63)]));
    }
    Ok(())
}

/// Turn a table of lengths into a plain one, or back.
pub(crate) fn recast(cells: &mut [Row], which: usize, plain: bool) {
    let (from, to) = (&SHARED[which][usize::from(!plain)], &SHARED[which][usize::from(plain)]);
    let (add, code) = if plain { (8, 14) } else { (0, 8) };
    let first = if which == 0 { 0 } else { MATCH };
    for row in cells {
        let half = *row & 0xFFFF_FFFF;
        let c = ((half >> code & 63) as usize).saturating_sub(first) & 63;
        let bits = half.wrapping_sub(u64::from(from[c])) & ((1 << NEXT[which]) - 1);
        *row = twice((half & u64::MAX << NEXT[which]) + u64::from(to[c]) + (bits >> add) * per_bit(which, plain));
    }
}

/// The row of a table of one state, which is 0, in no bits.
pub(crate) fn single(which: usize, plain: bool, code: u8) -> Row {
    twice(fixed(which, plain, code))
}

/// Where a row of lengths has its state bits and its code.
#[inline(always)]
fn places(plain: bool) -> (u32, u32) {
    if plain { (0, 8) } else { (8, 14) }
}

/// The bits a sequence takes in all.
#[inline(always)]
pub(crate) fn taken(rl: Row, ro: Row, rm: Row, plain: bool) -> u64 {
    let lengths = (rl & 0xFFFF_FFFF) + (rm & 0xFFFF_FFFF);
    let state = if plain { 0 } else { lengths >> 8 & 31 };
    (lengths + (ro >> 12) + state) & 0xFF
}

/// A row's state bits, in the low 6 bits, unless it is a cold one of a plain
/// table.
#[inline(always)]
pub(crate) fn state_bits(r: Row, which: usize, plain: bool) -> u64 {
    if which == 1 { !(r >> 6) } else { r >> places(plain).0 }
}

/// The row its next state counts from.
#[inline(always)]
pub(crate) fn next(r: Row, which: usize) -> usize {
    (r as u32 >> NEXT[which]) as usize + if which == 2 { START[2] } else { 0 }
}

/// A row's extra bits, in the low 6 bits, unless it is a cold one. A plain
/// table's lengths have none.
#[inline(always)]
pub(crate) fn extra_bits(r: Row, _which: usize) -> u64 {
    r
}

/// The length a row stands for, less its extra bits, unless it is a cold one.
#[inline(always)]
pub(crate) fn length(r: Row, which: usize, plain: bool) -> usize {
    let code = (r >> places(plain).1) as usize & 63;
    if plain { code } else { LENGTHS.0[if which == 0 { 0 } else { MATCHES } + code] as u8 as usize }
}

/// The baseline and the extra bits of any row of lengths.
#[inline(always)]
pub(crate) fn any_length(r: Row, which: usize, plain: bool) -> (usize, u32) {
    let code = LENGTHS.0[if which == 0 { 0 } else { MATCHES } + (r >> places(plain).1) as usize % 64];
    ((code & 0xFF_FFFF) as usize, code >> 24)
}
