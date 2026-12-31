// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A compressed block, its literals section and then its sequences section.
//!
//! Each of the three sequence tables takes the cheapest of the predefined
//! distribution, a single repeated code, or a distribution of its own written
//! before the stream. No table is carried over from an earlier block, so
//! every block stands on its own but for the repeat offsets.

use super::bits::Packed;
use super::fse::{self, Normalized, Table};
use super::huffman::Code;
use super::matcher::Seq;
use crate::tables::{LL_DEFAULT, ML_DEFAULT, OF_DEFAULT};

/// The literal length code of `ll` and its extra bits.
#[inline]
fn ll_code(ll: u32) -> (u8, u32, u8) {
    const LOW: [u8; 64] = {
        let mut t = [0u8; 64];
        let mut v = 0;
        while v < 64 {
            t[v] = if v < 16 {
                v as u8
            } else if v < 24 {
                16 + ((v - 16) / 2) as u8
            } else if v < 32 {
                20 + ((v - 24) / 4) as u8
            } else if v < 48 {
                22 + ((v - 32) / 8) as u8
            } else {
                24
            };
            v += 1;
        }
        t
    };
    let code = if ll < 64 { LOW[ll as usize] } else { (31 - ll.leading_zeros()) as u8 + 19 };
    let (base, bits) = ll_base(code);
    (code, ll - base, bits)
}

fn ll_base(code: u8) -> (u32, u8) {
    const HIGH: [(u32, u8); 20] = [
        (16, 1), (18, 1), (20, 1), (22, 1), (24, 2), (28, 2), (32, 3), (40, 3), (48, 4), (64, 6),
        (128, 7), (256, 8), (512, 9), (1024, 10), (2048, 11), (4096, 12), (8192, 13), (16384, 14), (32768, 15),
        (65536, 16),
    ];
    if code < 16 { (u32::from(code), 0) } else { HIGH[usize::from(code) - 16] }
}

/// The match length code of `ml` (at least 3) and its extra bits.
#[inline]
fn ml_code(ml: u32) -> (u8, u32, u8) {
    const LOW: [u8; 128] = {
        let mut t = [0u8; 128];
        let bases: [(u32, u8); 11] =
            [(32, 32), (34, 33), (36, 34), (38, 35), (40, 36), (44, 37), (48, 38), (56, 39), (64, 40), (80, 41), (96, 42)];
        let mut v = 0;
        while v < 128 {
            if v < 32 {
                t[v] = v as u8;
            } else {
                let mut k = 0;
                while k + 1 < bases.len() && bases[k + 1].0 as usize <= v {
                    k += 1;
                }
                t[v] = bases[k].1;
            }
            v += 1;
        }
        t
    };
    let b = ml - 3;
    let code = if b < 128 { LOW[b as usize] } else { (31 - b.leading_zeros()) as u8 + 36 };
    let (base, bits) = ml_base(code);
    (code, ml - base, bits)
}

fn ml_base(code: u8) -> (u32, u8) {
    const HIGH: [(u32, u8); 21] = [
        (35, 1), (37, 1), (39, 1), (41, 1), (43, 2), (47, 2), (51, 3), (59, 3), (67, 4), (83, 4),
        (99, 5), (131, 7), (259, 8), (515, 9), (1027, 10), (2051, 11), (4099, 12), (8195, 13), (16387, 14),
        (32771, 15), (65539, 16),
    ];
    if code < 32 { (u32::from(code) + 3, 0) } else { HIGH[usize::from(code) - 32] }
}

/// One table's mode and, for a distribution of its own, the distribution.
enum Mode {
    Predefined,
    Rle(u8),
    Own(Normalized),
}

impl Mode {
    fn bits(&self) -> u8 {
        match self {
            Mode::Predefined => 0,
            Mode::Rle(_) => 1,
            Mode::Own(_) => 2,
        }
    }
}

/// The cheapest mode for codes counted in `counts`.
fn choose(counts: &[u32], total: usize, predefined: &[i16], predefined_log: u8, max_log: u8) -> Mode {
    let used: Vec<usize> = (0..counts.len()).filter(|&s| counts[s] > 0).collect();
    if used.len() == 1 {
        // One code: one byte names it and its symbols take no bits.
        return Mode::Rle(used[0] as u8);
    }
    let pre = fse::cost(counts, predefined, predefined_log);
    // Few sequences: a description of its own cannot pay for itself.
    if total < 16 && pre.is_some() {
        return Mode::Predefined;
    }
    let max_symbol = *used.last().unwrap();
    let log = fse::table_log(total, max_symbol, max_log);
    let own = fse::normalize(&counts[..=max_symbol], total as u32, log);
    let mut desc = Vec::new();
    fse::write_distribution(&own, &mut desc);
    let own_cost = fse::cost(counts, &own.probs, log).unwrap() + 8 * desc.len() as u64;
    match pre {
        Some(p) if p <= own_cost => Mode::Predefined,
        _ => Mode::Own(own),
    }
}

/// Literals per sequence at which a block's literals are suspected of
/// being noise.
const SUSPECT_RATIO: usize = 20;

/// The bytes sampled at each end of suspected literals.
const SAMPLE: usize = 4096;

/// Whether literals suspected of noise look it. They do when no byte value is
/// more common, in a sample from each end, than about twice its share if
/// every value were equally common. Such literals would gain too little from a code to pay for
/// counting and coding them.
fn looks_like_noise(lits: &[u8]) -> bool {
    if lits.len() < 10 * SAMPLE {
        return false;
    }
    let most = |part: &[u8]| histogram(part).into_iter().max().unwrap_or(0) as usize;
    most(&lits[..SAMPLE]) + most(&lits[lits.len() - SAMPLE..]) <= ((2 * SAMPLE) >> 7) + 4
}

/// What a literals section or a block must save to stay coded, a 64th of
/// its size and 2 bytes more, as the reference encoder requires.
pub(crate) fn min_gain(n: usize) -> usize {
    n / 64 + 2
}

/// The literals section for `lits` coded, RLE or Huffman, appended to `out`;
/// `suspect` when the literals far outnumber the sequences. False, with
/// nothing written, when they are better raw.
fn coded_literals(lits: &[u8], suspect: bool, out: &mut Vec<u8>) -> bool {
    let n = lits.len();
    if n == 0 {
        return false;
    }
    if lits.iter().all(|&b| b == lits[0]) {
        header_raw(1, n, out);
        out.push(lits[0]);
        return true;
    }
    // Huffman only pays past a handful of literals.
    if n < 64 || suspect && looks_like_noise(lits) {
        return false;
    }
    let counts = histogram(lits);
    // As in the reference encoder: when no byte value is more common than
    // one in 128, a code would save too little to be worth building.
    if counts.iter().max().map_or(0, |&c| c as usize) <= (n >> 7) + 4 {
        return false;
    }
    let code = Code::new(&counts);
    // A tree over nearly uniform bytes saves less than it costs.
    if code.cost(&counts) / 8 + 64 >= n as u64 {
        return false;
    }
    // The header's size format follows from the literal count, the coded
    // size being smaller: 10-bit sizes in 3 bytes, 14-bit in 4, 18-bit in 5.
    // The body goes straight after it, and the section goes raw when the
    // body does not pay.
    let four = n >= 256;
    let (format, head) = match n {
        _ if !four => (0, 3),
        0..1024 => (1, 3),
        1024..16384 => (2, 4),
        _ => (3, 5),
    };
    let at = out.len();
    out.resize(at + head, 0);
    let coded = code.write_tree(out).is_some()
        && if four {
            code.streams4(lits, out).is_some()
        } else {
            code.stream(lits, out);
            true
        };
    let comp = out.len() - at - head;
    if !coded || comp + min_gain(n) + 3 >= n || comp >= 1 << 18 {
        out.truncate(at);
        return false;
    }
    let (n32, c32) = (n as u64, comp as u64);
    let shift = [14, 14, 18, 22][format];
    let v = 2 | (format as u64) << 2 | (n32 << 4) | (c32 << shift);
    out[at..at + head].copy_from_slice(&v.to_le_bytes()[..head]);
    true
}

/// The count of each byte value in `data`, counted into eight tables in turn
/// so a run of one value does not wait on its own count. The bytes come out
/// of a word read whole, which spares a load per byte.
fn histogram(data: &[u8]) -> [u32; 256] {
    let mut t = [[0u32; 256]; 8];
    let (words, rest) = data.as_chunks::<8>();
    for w in words {
        let v = u64::from_le_bytes(*w);
        for (k, table) in t.iter_mut().enumerate() {
            table[(v >> (8 * k)) as usize & 0xFF] += 1;
        }
    }
    for &b in rest {
        t[0][usize::from(b)] += 1;
    }
    let mut counts = t[0];
    for table in &t[1..] {
        for (c, &x) in counts.iter_mut().zip(table) {
            *c += x;
        }
    }
    counts
}

/// A raw (0) or RLE (1) literals header for `n` literals.
fn header_raw(kind: u8, n: usize, out: &mut Vec<u8>) {
    let n32 = n as u32;
    if n < 32 {
        out.push(kind | (n32 << 3) as u8);
    } else if n < 4096 {
        out.extend_from_slice(&(u32::from(kind) | (1 << 2) | (n32 << 4)).to_le_bytes()[..2]);
    } else {
        out.extend_from_slice(&(u32::from(kind) | (3 << 2) | (n32 << 4)).to_le_bytes()[..3]);
    }
}

/// The codes and extra bits of one sequence.
#[derive(Clone, Copy)]
struct Coded {
    ll: (u8, u32, u8),
    ml: (u8, u32, u8),
    of: (u8, u32, u8),
}

/// The predefined tables, literal length, offset and match length, which a
/// thread builds the first time it codes a block and keeps.
///
/// They are a thread's own, some two kilobytes, and not one set for all: with
/// one set, the threads that first code a block at the same time wait for the
/// one that builds it, and a process copied by `fork` while it is being built
/// would wait for it without end.
fn predefined_tables() -> std::rc::Rc<[Table; 3]> {
    fn build() -> std::rc::Rc<[Table; 3]> {
        let table = |probs: &[i16], log| Table::new(&Normalized { probs: probs.to_vec(), log });
        std::rc::Rc::new([table(&LL_DEFAULT, 6), table(&OF_DEFAULT, 5), table(&ML_DEFAULT, 6)])
    }
    thread_local! {
        static TABLES: std::rc::Rc<[Table; 3]> = build();
    }
    // A thread that is ending has given its own up.
    TABLES.try_with(std::rc::Rc::clone).unwrap_or_else(|_| build())
}

/// The compressed block of `seqs` over `lits`, appended to `out`. False,
/// with nothing written, when there are no sequences and the literals go
/// raw, as the block would then be larger than the bytes it holds.
pub(crate) fn compress(seqs: &[Seq], lits: &[u8], out: &mut Vec<u8>) -> bool {
    let n = seqs.len();
    if !coded_literals(lits, n == 0 || lits.len() / n >= SUSPECT_RATIO, out) {
        if n == 0 {
            return false;
        }
        header_raw(0, lits.len(), out);
        out.extend_from_slice(lits);
    }
    if n < 128 {
        out.push(n as u8);
    } else if n < 0x7F00 {
        out.extend_from_slice(&[(n >> 8) as u8 + 128, n as u8]);
    } else {
        out.push(255);
        out.extend_from_slice(&((n - 0x7F00) as u16).to_le_bytes());
    }
    if n == 0 {
        return true;
    }
    let coded: Vec<Coded> = seqs
        .iter()
        .map(|s| {
            let ob = 31 - s.off_value.leading_zeros();
            Coded { ll: ll_code(s.lit_len), ml: ml_code(s.match_len), of: (ob as u8, s.off_value - (1 << ob), ob as u8) }
        })
        .collect();
    let mut counts = [[0u32; 53]; 3];
    for c in &coded {
        counts[0][usize::from(c.ll.0)] += 1;
        counts[1][usize::from(c.of.0)] += 1;
        counts[2][usize::from(c.ml.0)] += 1;
    }
    let modes = [
        choose(&counts[0][..36], n, &LL_DEFAULT, 6, 9),
        choose(&counts[1][..32], n, &OF_DEFAULT, 5, 8),
        choose(&counts[2], n, &ML_DEFAULT, 6, 9),
    ];
    out.push(modes[0].bits() << 6 | modes[1].bits() << 4 | modes[2].bits() << 2);
    let mut own: [Option<Table>; 3] = [None, None, None];
    for (m, o) in modes.iter().zip(&mut own) {
        match m {
            Mode::Predefined => {}
            Mode::Rle(s) => out.push(*s),
            Mode::Own(norm) => {
                fse::write_distribution(norm, out);
                *o = Some(Table::new(norm));
            }
        }
    }
    let predefined = predefined_tables();
    let tables: [Option<&Table>; 3] = std::array::from_fn(|k| match modes[k] {
        Mode::Predefined => Some(&predefined[k]),
        _ => own[k].as_ref(),
    });
    let symbol = |c: &Coded, k: usize| [c.ll.0, c.of.0, c.ml.0][k];
    // States in the order ll, of, ml; an RLE table has none.
    let mut state = [0u32; 3];
    let last = &coded[n - 1];
    for k in 0..3 {
        if let Some(t) = &tables[k] {
            state[k] = t.start(symbol(last, k));
        }
    }
    // At most 9 + 9 + 8 state bits and 16 + 16 + 31 extra bits a sequence,
    // under 12 bytes.
    let start = out.len();
    out.resize(start + n * 12 + 16, 0);
    let mut w = Packed::new(&mut out[start..]);
    // The decoder reads offset, match length, then literal length bits. A
    // word holds 7 bits and the states' 26, then the literal length's 16,
    // and after a store the other two's 47.
    let extras = |w: &mut Packed<'_>, c: &Coded| {
        w.add(u64::from(c.ll.1), u32::from(c.ll.2));
        w.store();
        w.add(u64::from(c.ml.1), u32::from(c.ml.2));
        w.add(u64::from(c.of.1), u32::from(c.of.2));
        w.store();
    };
    extras(&mut w, last);
    for c in coded[..n - 1].iter().rev() {
        // The decoder steps literal length, match length, then offset.
        for k in [1, 2, 0] {
            if let Some(t) = &tables[k] {
                let (v, nb) = t.encode(&mut state[k], symbol(c, k));
                w.add(v, nb);
            }
        }
        extras(&mut w, c);
    }
    for k in [2, 1, 0] {
        if let Some(t) = &tables[k] {
            let (v, nb) = t.last(state[k]);
            w.add(v, nb);
        }
    }
    let len = w.finish();
    out.truncate(start + len);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn length_codes_cover_their_values() {
        for ll in 0..131_072u32 {
            let (code, extra, bits) = ll_code(ll);
            let (base, b) = ll_base(code);
            assert_eq!((b, base + extra), (bits, ll), "ll {ll}");
            assert!(extra < 1 << bits || bits == 0 && extra == 0, "ll {ll}");
        }
        for ml in 3..131_075u32 {
            let (code, extra, bits) = ml_code(ml);
            let (base, b) = ml_base(code);
            assert_eq!((b, base + extra), (bits, ml), "ml {ml}");
            assert!(extra < 1 << bits || bits == 0 && extra == 0, "ml {ml}");
        }
    }
}
