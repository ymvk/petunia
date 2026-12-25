// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Rows of 64 bits, packed, from bit 0:
//!
//! - the state bits, in 8, and [`COLD`] more in a cold row;
//! - the extra bits, in 8;
//! - the first byte of the value's baseline;
//! - 8 unused bits;
//! - the bits a sequence takes for the row, the two together, in 8, or
//!   [`COLD`] in a cold row;
//! - the second byte of the baseline, or 1 for a baseline of 17 bits, so that
//!   only a baseline under 256 has 0 here;
//! - the row the next state counts from, in 16.
//!
//! An offset's baseline is one shifted by its extra bits and is not kept.

use super::*;

/// Whether the two tables of lengths are plain or not together. Here each is
/// what suits it: the loops for tables that are not plain take plain ones too.
pub(crate) const TOGETHER: bool = false;

/// The low byte of the baselines of the longest literal runs, which are
/// multiples of 256.
const LONG: u32 = 255;
const EXTRA_BITS: u32 = 8;
const BASE: u32 = 16;
const TAKEN: u32 = 32;
const BASE_HIGH: u32 = 40;
const NEXT: u32 = 48;

/// What each state bit adds to a row.
const PER_BIT: u64 = 1 | 1 << TAKEN;

/// A row of a code without its state bits and its next state.
const fn fixed(which: usize, plain: bool, (base, add): (u32, u8)) -> u64 {
    let cold = which != 1 && (base > 255 || plain && add != 0);
    // A run of 256 literals or more starts at one shifted by its extra bits.
    let base = if which == 0 && base > 255 { base | LONG } else { base };
    let second = if base >> 16 == 0 { base >> 8 } else { 1 };
    let fixed = (add as u64) << EXTRA_BITS | (second as u64) << BASE_HIGH | (base as u8 as u64) << BASE;
    if cold { fixed | COLD << TAKEN | COLD } else { fixed | (add as u64) << TAKEN }
}

/// [`fixed`] of every code, by table, for tables with and without extra
/// bits outside cold rows.
static SHARED: [[[u64; 64]; 2]; 3] = {
    let mut t = [[[0; 64]; 2]; 3];
    let mut c = 0;
    while c < 53 {
        let mut plain = 0;
        while plain < 2 {
            if c < 36 {
                t[0][plain][c] = fixed(0, plain == 1, ll_code(c as u8));
            }
            if c < 32 {
                t[1][plain][c] = fixed(1, false, (1 << c, c as u8));
            }
            t[2][plain][c] = fixed(2, plain == 1, ml_code(c as u8));
            plain += 1;
        }
        c += 1;
    }
    t
};

/// What the assembly takes from the rows of lengths, as its bounds need: which
/// ones are cold, and how long the others and the cold ones that it takes can be.
const _: () = {
    let (mut c, mut plain) = (0, 0);
    while plain < 2 {
        while c < 53 {
            let (base, add) = ml_code(c as u8);
            let (row, most) = (SHARED[2][plain][c], base + (1 << add) - 1);
            let (cold, second) = (row & COLD != 0, (row >> BASE_HIGH) as u8);
            // In a plain table a cold row runs if its second byte is 0. In
            // another table none does.
            assert!(if plain == 1 { cold == (add != 0) } else { cold == (most > 258) });
            assert!((second == 0) == (most <= 258) && (second != 0 || (row >> BASE) as u8 as u32 == base));
            assert!(cold || plain == 0 || most <= 34);
            if c < 36 {
                let (base, add) = ll_code(c as u8);
                let (row, most) = (SHARED[0][plain][c], base + (1 << add) - 1);
                let (cold, low) = (row & COLD != 0, (row >> BASE) as u8 as u32);
                assert!(if plain == 1 { cold == (add != 0) } else { cold == (most > 255) });
                assert!(if most > 255 { low == LONG && base == 1 << add && add >= 8 } else { low == base && add < 8 });
                assert!(cold || plain == 0 || most <= 15);
            }
            c += 1;
        }
        (c, plain) = (0, plain + 1);
    }
};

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
        row[s] = c.wrapping_add(nb | nb << TAKEN).wrapping_add(count.wrapping_shl(nb as u32) << NEXT);
        by[s] = nb as u32 + NEXT;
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
    let mut cells = [0u64; 512 + 16];
    if most * 4 >= size * 3 {
        // Mostly one symbol: its rows run from each cell of another to the
        // next.
        let Others { marks, symbols } = deal_others(&hand, size, n, n, before..before + most);
        let (mut next, by) = (row[likely & 63], by[likely & 63]);
        let mut at = 0;
        let mut run = |cells: &mut [u64; 512 + 16], at: &mut usize, end: usize| {
            let mut a = *at;
            loop {
                let to: &mut [u64; 16] = (&mut cells[a & 511..][..16]).try_into().unwrap();
                for (k, to) in to.iter_mut().enumerate() {
                    *to = next.wrapping_add(((a - *at + k) as u64).wrapping_shl(by));
                }
                a += 16;
                if a >= end {
                    break;
                }
            }
            next = next.wrapping_add(((end - *at) as u64).wrapping_shl(by));
            *at = end + 1;
        };
        for (w, &mark) in marks.iter().enumerate() {
            let mut mark = mark;
            while mark != 0 {
                let cell = w * 64 + mark.trailing_zeros() as usize;
                mark &= mark - 1;
                run(&mut cells, &mut at, cell);
                let s = usize::from(symbols[cell & 511] & 63);
                cells[cell & 511] = row[s];
                row[s] = row[s].wrapping_add(slope[s]);
            }
        }
        if at < n {
            run(&mut cells, &mut at, n);
        }
    } else {
        // Two cells at a time: neighbours often share a symbol, and the second
        // then need not wait for the first one's row to come back from memory.
        let symbols = deal(&hand, size, n);
        for (to, pair) in cells[..size].as_chunks_mut::<2>().0.iter_mut().zip(symbols.as_chunks::<2>().0) {
            let (s, u) = (usize::from(pair[0] & 63), usize::from(pair[1] & 63));
            let first = row[s];
            let more = first.wrapping_add(slope[s]);
            let second = core::hint::select_unpredictable(s == u, more, row[u]);
            *to = [first, second];
            row[s] = more;
            row[u] = second.wrapping_add(slope[u]);
        }
    }
    for (i, &s) in apart[..rare & 63].iter().enumerate() {
        cells[(size - 1 - i) & 511] = row[usize::from(s & 63)];
    }
    let from = (START[which] as u64).wrapping_sub(size as u64) << NEXT;
    let line = 0x1FFFu64 << NEXT;
    let up = 62 - NEXT - u32::from(log);
    for (to, &row) in t[START[which]..][..size].iter_mut().zip(&cells) {
        let past = ((row << up) as i64 >> 63) as u64;
        *to = row.wrapping_sub(((row & line) >> 1 | PER_BIT) & past).wrapping_add(from);
    }
    Ok(())
}

/// The row of a table of one state, which is 0, in no bits.
pub(crate) fn single(which: usize, plain: bool, code: u8) -> Row {
    SHARED[which][usize::from(plain)][usize::from(code)] + ((START[which] as u64) << NEXT)
}

/// Turn a table of lengths into a plain one, or back. No table needs it here.
pub(crate) fn recast(_: &mut [Row], _: usize, _: bool) {}

/// The bits a sequence takes in all.
#[inline(always)]
pub(crate) fn taken(rl: Row, ro: Row, rm: Row, _plain: bool) -> u64 {
    rl.wrapping_add(ro).wrapping_add(rm) >> TAKEN & 0xFF
}

/// A row's state bits, in the low 6 bits.
#[inline(always)]
pub(crate) fn state_bits(r: Row, _which: usize, _plain: bool) -> u64 {
    r
}

/// The row its next state counts from.
#[inline(always)]
pub(crate) fn next(r: Row, _which: usize) -> usize {
    (r >> NEXT) as usize
}

/// A row's extra bits, in the low 6 bits, unless it is a cold one.
#[inline(always)]
pub(crate) fn extra_bits(r: Row, _which: usize) -> u64 {
    r >> EXTRA_BITS
}

/// The length a row stands for, less its extra bits, unless it is a cold one.
#[inline(always)]
pub(crate) fn length(r: Row, _which: usize, _plain: bool) -> usize {
    (r >> BASE) as u8 as usize
}

/// The baseline and the extra bits of any row of lengths.
#[inline(always)]
pub(crate) fn any_length(r: Row, _which: usize, _plain: bool) -> (usize, u32) {
    // 16 extra bits are those of the one code whose baseline takes 17, and
    // whose second byte is 1 for 256.
    let extra = (r >> EXTRA_BITS) as u32 & 0xFF;
    let low = (r >> BASE) as u8 as usize;
    let low = if low == LONG as usize { 0 } else { low };
    (low + (((r >> BASE_HIGH) as u8 as usize) << 8) + if extra == 16 { (1 << 16) - (1 << 8) } else { 0 }, extra)
}
