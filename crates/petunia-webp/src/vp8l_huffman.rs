// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Prefix-code lookup tables.
//!
//! A code's table is a 256-entry root indexed by the next eight bits, followed
//! by second-level tables for codes longer than eight bits. An entry holds the
//! symbol in its upper 16 bits and the code's whole length in its low byte.
//! A root entry with [`LINK`] set in its low byte points instead at a
//! second-level table: its upper bits give the table's offset from the root,
//! and the rest of its low byte the bits after the first eight that index it.

x86_v3_items! {
/// Bits the root table is indexed by.
pub(crate) const ROOT_BITS: u32 = 8;
const ROOT_SIZE: usize = 1 << ROOT_BITS;
/// The longest code the format allows.
pub(crate) const MAX_LENGTH: usize = 15;
/// Marks a root entry that links to a second-level table.
const LINK: u32 = 0x80;

/// Make an entry.
#[inline(always)]
const fn entry(value: u32, bits: u32) -> u32 {
    value << 16 | bits
}

/// Builds tables, keeping its scratch space between codes.
#[derive(Default)]
pub(crate) struct Builder {
    /// The codes longer than the root's bits, met while filling the root:
    /// symbol, length, and the code's bits in the order they are read.
    deep: Vec<(u16, u8, u16)>,
}

impl Builder {
    /// Append the table of the code with these lengths to `out` and return
    /// where it starts, or `None` when the lengths do not describe a code: all
    /// zero, oversubscribed, or incomplete. One used symbol makes a code of
    /// zero bits, whatever its length.
    pub(crate) fn build(&mut self, lengths: &[u8], out: &mut Vec<u32>) -> Option<usize> {
        let mut count = [0u32; MAX_LENGTH + 1];
        for &l in lengths {
            count[usize::from(l)] += 1;
        }
        let used = lengths.len() as u32 - count[0];
        if used == 0 {
            return None;
        }
        let start = out.len();
        if used == 1 {
            let symbol = lengths.iter().position(|&l| l != 0).unwrap() as u32;
            out.resize(start + ROOT_SIZE, entry(symbol, 0));
            return Some(start);
        }
        // Kraft: the code must fill the tree exactly.
        let mut room = 1i64;
        for &c in &count[1..] {
            room = 2 * room - i64::from(c);
            if room < 0 {
                return None;
            }
        }
        if room != 0 {
            return None;
        }

        // Canonical codes: those of one length are consecutive, in symbol
        // order, and follow on from the shorter ones doubled.
        let mut next_code = [0u32; MAX_LENGTH + 1];
        for len in 2..=MAX_LENGTH {
            next_code[len] = (next_code[len - 1] + count[len - 1]) << 1;
        }
        out.resize(start + ROOT_SIZE, 0);
        self.deep.clear();
        for (symbol, &len) in lengths.iter().enumerate().filter(|(_, l)| **l != 0) {
            let code = next_code[usize::from(len)];
            next_code[usize::from(len)] += 1;
            // The stream sends a code's top bit first, so the bits as read
            // are the code reversed.
            let read = code.reverse_bits() >> (32 - u32::from(len));
            if u32::from(len) <= ROOT_BITS {
                // Every root slot whose low bits are this code.
                let e = entry(symbol as u32, u32::from(len));
                for slot in (read as usize..ROOT_SIZE).step_by(1 << len) {
                    out[start + slot] = e;
                }
            } else {
                self.deep.push((symbol as u16, len, read as u16));
            }
        }
        if self.deep.is_empty() {
            return Some(start);
        }
        // A root slot the longer codes share leads to a table as deep as the
        // longest of them; shorter ones repeat across it.
        let mut depth = [0u32; ROOT_SIZE];
        for &(_, len, read) in &self.deep {
            let slot = usize::from(read) % ROOT_SIZE;
            depth[slot] = depth[slot].max(u32::from(len) - ROOT_BITS);
        }
        let mut offset = [0usize; ROOT_SIZE];
        for (slot, &d) in depth.iter().enumerate().filter(|(_, d)| **d != 0) {
            offset[slot] = out.len() - start;
            out[start + slot] = entry(offset[slot] as u32, LINK | d);
            out.resize(out.len() + (1 << d), 0);
        }
        for &(symbol, len, read) in &self.deep {
            let slot = usize::from(read) % ROOT_SIZE;
            let rest = u32::from(len) - ROOT_BITS;
            let e = entry(u32::from(symbol), u32::from(len));
            for i in (usize::from(read) >> ROOT_BITS..1 << depth[slot]).step_by(1 << rest) {
                out[start + offset[slot] + i] = e;
            }
        }
        Some(start)
    }
}

/// Decode one symbol from the table at `tables[at..]`; the caller has
/// refilled for a whole code.
#[inline(always)]
pub(crate) fn read(tables: &[u32], at: usize, bits: &mut crate::vp8l_bits::Bits<'_>) -> u32 {
    let word = bits.word();
    let e = tables[at + (word as usize & (ROOT_SIZE - 1))];
    let n = e & 0xff;
    if n <= ROOT_BITS {
        bits.consume(n);
        e >> 16
    } else {
        // A link: the next bits pick the entry in its table.
        let sub = (word >> ROOT_BITS) as usize & ((1 << (n & !LINK)) - 1);
        let e2 = tables[at + (e >> 16) as usize + sub];
        bits.consume(e2 & 0xff);
        e2 >> 16
    }
}

/// Decode one symbol through a root already cut out of the table arena.
#[inline(always)]
pub(crate) fn read_root(
    root: &[u32; ROOT_SIZE],
    tables: &[u32],
    at: usize,
    bits: &mut crate::vp8l_bits::Bits<'_>,
) -> u32 {
    let word = bits.word();
    let e = root[word as usize & (ROOT_SIZE - 1)];
    let n = e & 0xff;
    if n <= ROOT_BITS {
        // The length sits in the entry's low six bits and nothing else does,
        // so the shift can take the entry as its count.
        bits.consume_entry(e, n);
        e >> 16
    } else {
        // A link: the next bits pick the entry in its table.
        let sub = (word >> ROOT_BITS) as usize & ((1 << (n & !LINK)) - 1);
        let e2 = tables[at + (e >> 16) as usize + sub];
        bits.consume(e2 & 0xff);
        e2 >> 16
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vp8l_bits::Bits;

    /// Canonical codes, most significant bit first, as a reference.
    fn canonical(lengths: &[u8]) -> Vec<(u32, u8)> {
        let mut out = vec![(0, 0); lengths.len()];
        let mut code = 0u32;
        for len in 1..=15u8 {
            for (s, &l) in lengths.iter().enumerate() {
                if l == len {
                    out[s] = (code, len);
                    code += 1;
                }
            }
            code <<= 1;
        }
        out
    }

    /// Write `codes` LSB-first, as the stream stores them (each code's first
    /// bit is its most significant).
    fn pack(codes: &[(u32, u8)]) -> Vec<u8> {
        let mut out = vec![0u8; 64];
        let mut at = 0usize;
        for &(c, l) in codes {
            for i in (0..l).rev() {
                if (c >> i) & 1 != 0 {
                    out[at / 8] |= 1 << (at % 8);
                }
                at += 1;
            }
        }
        out
    }

    #[test]
    fn decodes_every_symbol_of_mixed_length_codes() {
        // A complete code with one symbol of each length 1..14 and two of 15,
        // so most symbols sit in second-level tables.
        let mut lengths = vec![0u8; 40];
        let spec: [(usize, u8); 16] = [
            (0, 1),
            (3, 2),
            (5, 3),
            (7, 4),
            (9, 5),
            (11, 6),
            (13, 7),
            (17, 8),
            (19, 9),
            (23, 10),
            (29, 11),
            (31, 12),
            (33, 13),
            (35, 14),
            (37, 15),
            (39, 15),
        ];
        for &(s, l) in &spec {
            lengths[s] = l;
        }
        let codes = canonical(&lengths);
        let mut tables = Vec::new();
        let at = Builder::default().build(&lengths, &mut tables).unwrap();
        for &(s, _) in &spec {
            let data = pack(&[codes[s]]);
            let mut bits = Bits::new(&data);
            assert_eq!(read(&tables, at, &mut bits), s as u32, "symbol {s}");
        }
        // A run of symbols in one stream.
        let seq: Vec<(u32, u8)> = spec.iter().map(|&(s, _)| codes[s]).collect();
        let data = pack(&seq);
        let mut bits = Bits::new(&data);
        for &(s, _) in &spec {
            bits.refill();
            assert_eq!(read(&tables, at, &mut bits), s as u32);
        }
    }

    #[test]
    fn refuses_codes_that_do_not_fill_the_tree() {
        let mut b = Builder::default();
        let mut t = Vec::new();
        assert!(b.build(&[0, 0, 0], &mut t).is_none());
        assert!(b.build(&[1, 2, 0], &mut t).is_none());
        assert!(b.build(&[1, 1, 1], &mut t).is_none());
        assert!(b.build(&[1, 1, 0], &mut t).is_some());
    }

    #[test]
    fn one_symbol_takes_no_bits() {
        let mut t = Vec::new();
        let at = Builder::default().build(&[0, 0, 7, 0], &mut t).unwrap();
        let data = [0xffu8; 8];
        let mut bits = Bits::new(&data);
        assert_eq!(read(&t, at, &mut bits), 2);
        // A single-symbol code takes no bits: all 56 are still held.
        assert_eq!(bits.held(), 56);
    }
}
}
