// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! FSE on the encoding side, which normalises counts, writes a distribution,
//! and encodes symbols through the table the decoder builds from it.

use super::bits::Writer;

/// Counts scaled to sum to `1 << log`, with -1 for a symbol so rare it takes
/// one cell of its own.
pub(crate) struct Normalized {
    pub probs: Vec<i16>,
    pub log: u8,
}

/// The accuracy log for `total` symbols over a largest symbol of `max_symbol`,
/// at most `max_log`. It is small enough that the table is not mostly empty,
/// and large enough to give every symbol a cell.
pub(crate) fn table_log(total: usize, max_symbol: usize, max_log: u8) -> u8 {
    let bits = |v: usize| usize::BITS - v.max(1).leading_zeros();
    let from_total = bits(total.saturating_sub(1)).saturating_sub(2);
    let floor = (bits(max_symbol) + 1).max(5);
    (from_total.max(floor).min(u32::from(max_log))).max(5) as u8
}

/// Scale `counts`, summing to `total` (more than 1 symbol used), to the table
/// of `1 << log` cells. Every used symbol keeps at least one cell; one whose
/// share is under half a cell gets -1.
pub(crate) fn normalize(counts: &[u32], total: u32, log: u8) -> Normalized {
    let size = 1i64 << log;
    let total64 = i64::from(total);
    let mut probs = vec![0i16; counts.len()];
    let mut sum = 0i64;
    for (p, &c) in probs.iter_mut().zip(counts) {
        if c == 0 {
            continue;
        }
        let scaled = i64::from(c) * size;
        if 2 * scaled < total64 {
            *p = -1;
            sum += 1;
        } else {
            let v = ((scaled + total64 / 2) / total64).max(1);
            *p = v as i16;
            sum += v;
        }
    }
    // Hand the rounding error to the largest probabilities, one cell at a
    // time, so no symbol drops below one cell.
    while sum != size {
        let (i, _) = probs.iter().enumerate().filter(|(_, p)| **p > 1 || (sum < size && **p > 0)).max_by_key(|(_, p)| **p).unwrap();
        if sum > size {
            probs[i] -= 1;
            sum -= 1;
        } else {
            probs[i] += 1;
            sum += 1;
        }
    }
    let last = probs.iter().rposition(|&p| p != 0).map_or(0, |i| i + 1);
    probs.truncate(last);
    Normalized { probs, log }
}

/// Write the distribution in the format [`crate::fse::read_distribution`]
/// reads.
pub(crate) fn write_distribution(n: &Normalized, out: &mut Vec<u8>) {
    let mut w = Writer::new(out);
    w.add(u64::from(n.log - 5), 4);
    let size = 1i32 << n.log;
    let mut remaining = size + 1;
    let mut threshold = size;
    let mut bits = u32::from(n.log) + 1;
    let mut s = 0usize;
    while remaining > 1 {
        let prob = i32::from(n.probs[s]);
        let value = prob + 1;
        let small = (2 * threshold - 1) - remaining;
        if value < small {
            w.add(value as u64, bits - 1);
        } else if value < threshold {
            w.add(value as u64, bits);
        } else {
            w.add((value + small) as u64, bits);
        }
        remaining -= prob.abs();
        s += 1;
        if prob == 0 {
            let mut zeros = n.probs[s..].iter().take_while(|&&p| p == 0).count();
            s += zeros;
            while zeros >= 3 {
                w.add(3, 2);
                zeros -= 3;
            }
            w.add(zeros as u64, 2);
        }
        while remaining < threshold {
            bits -= 1;
            threshold >>= 1;
        }
    }
    w.flush();
}

/// The encoding side of a table, each symbol's cells in natural order, which
/// are the cells whose next-state numbers run from its count up.
pub(crate) struct Table {
    /// Per symbol, the bits a step reads, as `(state + delta) >> 16`; the
    /// cell of next-state number `k` at `k + find`; and its first cell.
    symbols: Vec<Step>,
    /// Each cell's state, its position plus `1 << log`.
    cells: Vec<u16>,
}

/// One symbol's encoding step.
#[derive(Clone, Copy)]
struct Step {
    delta: u32,
    find: u32,
    first: u32,
}

impl Table {
    /// The table of `n`, spread exactly as the decoder spreads it.
    pub(crate) fn new(n: &Normalized) -> Table {
        let log = u32::from(n.log);
        let size = 1usize << log;
        // The symbol of each cell: those of "less than 1" probability take
        // one each from the top down, and the rest step over the cells
        // below them.
        // Tables have up to 512 cells, of log 9.
        let mut spread = [0u8; 512];
        let mut high = size - 1;
        for (s, &p) in n.probs.iter().enumerate() {
            if p == -1 {
                spread[high] = s as u8;
                high = high.wrapping_sub(1);
            }
        }
        let step = (size >> 1) + (size >> 3) + 3;
        let mask = size - 1;
        let mut pos = 0usize;
        for (s, &p) in n.probs.iter().enumerate() {
            for _ in 0..p.max(0) {
                spread[pos] = s as u8;
                pos = (pos + step) & mask;
                while pos > high {
                    pos = (pos + step) & mask;
                }
            }
        }
        debug_assert_eq!(pos, 0, "a normalised distribution spreads");
        let mut start = 0u32;
        let symbols: Vec<Step> = n
            .probs
            .iter()
            .map(|&p| {
                let c = if p == -1 { 1 } else { p.max(0) as u32 };
                // A step from a state at or above `c << most` reads `most`
                // bits, one fewer below: the state's top bits must land in
                // `c..2c`. The sum never goes below zero, as `c << most` is at
                // most twice the table and `most` at least one.
                let most = if c <= 1 { log + 1 } else { log - (31 - (c - 1).leading_zeros()) };
                let s = Step { delta: (most << 16).wrapping_sub(c << most), find: start.wrapping_sub(c), first: start };
                start += c;
                s
            })
            .collect();
        let mut fill = [0u32; 256];
        for (f, s) in fill.iter_mut().zip(&symbols) {
            *f = s.first;
        }
        let mut cells = vec![0u16; size];
        for (pos, &s) in spread[..size].iter().enumerate() {
            let f = &mut fill[usize::from(s)];
            cells[*f as usize] = (size + pos) as u16;
            *f += 1;
        }
        Table { symbols, cells }
    }

    /// The state that encodes `s` first, the last the decoder reads. It is the
    /// symbol's first cell, whose step reads the most bits.
    #[inline]
    pub(crate) fn start(&self, s: u8) -> u32 {
        u32::from(self.cells[self.symbols[usize::from(s)].first as usize])
    }

    /// Encode `s` from `state`, returning the bits the decoder reads to step
    /// back to it and their count.
    #[inline(always)]
    pub(crate) fn encode(&self, state: &mut u32, s: u8) -> (u64, u32) {
        let step = self.symbols[usize::from(s)];
        let nb = state.wrapping_add(step.delta) >> 16;
        let bits = u64::from(*state & ((1 << nb) - 1));
        *state = u32::from(self.cells[(*state >> nb).wrapping_add(step.find) as usize]);
        (bits, nb)
    }

    /// The bits of the final state, which the decoder reads first, and their
    /// count, the table's log.
    #[inline]
    pub(crate) fn last(&self, state: u32) -> (u64, u32) {
        let log = self.cells.len().trailing_zeros();
        (u64::from(state - (1 << log)), log)
    }
}

/// The approximate bits `counts` cost through `probs` at `log`, or `None`
/// when a used symbol has no cell. A -1 costs the whole log.
pub(crate) fn cost(counts: &[u32], probs: &[i16], log: u8) -> Option<u64> {
    let mut bits = 0f64;
    for (s, &c) in counts.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let p = *probs.get(s)?;
        let share = match p {
            0 => return None,
            -1 => 1.0,
            p => f64::from(p),
        };
        bits += f64::from(c) * (f64::from(log) - share.log2());
    }
    Some(bits as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distributions_read_back_as_written() {
        for (counts, log) in [
            (vec![10u32, 3, 0, 0, 0, 0, 1, 50, 0, 2], 6u8),
            (vec![1, 1], 5),
            (vec![1000, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7], 9),
            ((0..36).map(|k| (k * 7 % 13) as u32).collect(), 8),
        ] {
            let total = counts.iter().sum();
            let n = normalize(&counts, total, log);
            let sum: i32 = n.probs.iter().map(|&p| i32::from(p).abs()).sum();
            assert_eq!(sum, 1 << log);
            let mut out = Vec::new();
            write_distribution(&n, &mut out);
            let (back, used) = crate::fse::read_distribution(&out, log, 255).unwrap();
            assert_eq!(used, out.len());
            assert_eq!(back.log, log);
            assert_eq!(&back.probs[..back.symbols], &n.probs[..], "{counts:?}");
        }
    }
}
