// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Huffman-coded literals, with code lengths from counts, the tree
//! description, and one or four backward streams.

use super::bits::Writer;
use super::fse;

/// The longest code the format allows.
const MAX_BITS: u32 = 11;

/// A literal code, holding per symbol its code and length (0 for unused).
pub(crate) struct Code {
    codes: [(u16, u8); 256],
    /// One past the largest used symbol, whose weight goes unwritten.
    symbols: usize,
    max_bits: u32,
}

/// Code lengths for `counts`, at most [`MAX_BITS`], filling the code space
/// exactly. Needs at least two used symbols.
fn lengths(counts: &[u32; 256]) -> [u8; 256] {
    // The used symbols by count, rarest first, each `count << 8 | symbol`.
    let mut leaves = [0u64; 256];
    let mut n = 0;
    for (s, &c) in counts.iter().enumerate() {
        if c > 0 {
            leaves[n] = u64::from(c) << 8 | s as u64;
            n += 1;
        }
    }
    let leaves = &mut leaves[..n];
    leaves.sort_unstable();
    // Huffman's merge: the two lightest of the leaves left and the nodes
    // made so far, which come out in weight order. Node `k` is `n + k`, and
    // `parent` links each leaf (by rank) and node up.
    let mut weight = [0u64; 256];
    let mut parent = [0u16; 512];
    let (mut li, mut ni) = (0, 0);
    for k in 0..n - 1 {
        let mut take = || {
            if ni >= k || li < n && leaves[li] >> 8 <= weight[ni] {
                li += 1;
                (leaves[li - 1] >> 8, li - 1)
            } else {
                ni += 1;
                (weight[ni - 1], n + ni - 1)
            }
        };
        let (wa, a) = take();
        let (wb, b) = take();
        weight[k] = wa + wb;
        parent[a] = (n + k) as u16;
        parent[b] = (n + k) as u16;
    }
    // Depths from the root down: a node's parent is made after it.
    let root = n + n - 2;
    let mut depth = [0u8; 512];
    for node in (n..root).rev() {
        depth[node] = depth[usize::from(parent[node])] + 1;
    }
    let mut len = [0u8; 256];
    for (rank, &leaf) in leaves.iter().enumerate() {
        len[(leaf & 0xFF) as usize] = depth[usize::from(parent[rank])] + 1;
    }
    limit(&mut len, leaves);
    len
}

/// Cap code lengths at [`MAX_BITS`] and restore a full code, working on the
/// count of codes of each length. Codes cut to the cap overfill the code
/// space, which lengthening the longest codes under it empties again, and
/// any room left goes to shortening the longest that fit. The lengths then go out again by
/// count, shortest to the commonest. `by_count` holds the used symbols,
/// `count << 8 | symbol`, rarest first.
fn limit(len: &mut [u8; 256], by_count: &[u64]) {
    let cap = MAX_BITS as usize;
    if len.iter().all(|&l| usize::from(l) <= cap) {
        return;
    }
    let mut per = [0usize; 33];
    for &l in len.iter() {
        per[usize::from(l).min(cap)] += 1;
    }
    per[0] = 0;
    let unit = |l: usize| 1usize << (cap - l);
    let full = 1usize << cap;
    let mut used: usize = (1..=cap).map(|l| per[l] * unit(l)).sum();
    while used > full {
        let l = (1..cap).rev().find(|&l| per[l] > 0).expect("a code under the cap");
        per[l] -= 1;
        per[l + 1] += 1;
        used -= unit(l) / 2;
    }
    while used < full {
        let room = full - used;
        let Some(l) = (2..=cap).rev().find(|&l| per[l] > 0 && unit(l) <= room) else {
            break;
        };
        per[l] -= 1;
        per[l - 1] += 1;
        used += unit(l);
    }
    debug_assert_eq!(used, full);
    // Commonest first, shortest lengths first.
    let mut l = 1;
    for &leaf in by_count.iter().rev() {
        while per[l] == 0 {
            l += 1;
        }
        per[l] -= 1;
        len[(leaf & 0xFF) as usize] = l as u8;
    }
}

impl Code {
    /// The code for `counts`, which use at least two symbols.
    pub(crate) fn new(counts: &[u32; 256]) -> Code {
        let len = lengths(counts);
        let max_bits = u32::from(*len.iter().max().unwrap());
        let symbols = len.iter().rposition(|&l| l > 0).unwrap() + 1;
        // Codes go out from the longest up, symbols in natural order within a
        // length, as the decoder lays its table out from the lowest weight:
        // each length's first code follows all the longer ones.
        let mut per = [0u32; 16];
        for &l in &len[..symbols] {
            per[usize::from(l)] += 1;
        }
        let mut next = [0u32; 16];
        let mut at = 0u32;
        for l in (1..=max_bits as usize).rev() {
            next[l] = at >> (max_bits as usize - l);
            at += per[l] << (max_bits as usize - l);
        }
        let mut codes = [(0u16, 0u8); 256];
        for (code, &l) in codes.iter_mut().zip(&len[..symbols]) {
            if l > 0 {
                let l = usize::from(l);
                *code = (next[l] as u16, l as u8);
                next[l] += 1;
            }
        }
        Code { codes, symbols, max_bits }
    }

    /// The weight of each symbol below the last, `max_bits + 1 - length`, or 0
    /// for unused.
    fn weights(&self) -> Vec<u8> {
        (0..self.symbols - 1)
            .map(|s| match self.codes[s].1 {
                0 => 0,
                l => (self.max_bits + 1 - u32::from(l)) as u8,
            })
            .collect()
    }

    /// The bits `counts` take through this code.
    pub(crate) fn cost(&self, counts: &[u32; 256]) -> u64 {
        counts.iter().zip(&self.codes).map(|(&c, &(_, l))| u64::from(c) * u64::from(l)).sum()
    }

    /// Write the tree description, with weights FSE-coded when that is smaller
    /// or there are more than 128 of them, else four bits each. `None` when
    /// neither can hold them.
    pub(crate) fn write_tree(&self, out: &mut Vec<u8>) -> Option<()> {
        let w = self.weights();
        let mut fse = Vec::new();
        let coded = write_fse_weights(&w, &mut fse);
        let direct = 1 + w.len().div_ceil(2);
        match coded {
            // The header byte is the coded length, and from 128 up it means
            // direct weights.
            Some(()) if fse.len() < 128 && (fse.len() < direct || w.len() > 128) => {
                out.push(fse.len() as u8);
                out.extend_from_slice(&fse);
            }
            _ if w.len() <= 128 => {
                out.push(127 + w.len() as u8);
                for pair in w.chunks(2) {
                    out.push(pair[0] << 4 | pair.get(1).copied().unwrap_or(0));
                }
            }
            _ => return None,
        }
        Some(())
    }

    /// The table [`Code::stream`] codes from, `code << 8 | length` per symbol.
    fn packed(&self) -> [u32; 256] {
        let mut packed = [0u32; 256];
        for (p, &(c, l)) in packed.iter_mut().zip(&self.codes) {
            *p = u32::from(c) << 8 | u32::from(l);
        }
        packed
    }

    /// Append the backward stream of `lits` to `out`.
    pub(crate) fn stream(&self, lits: &[u8], out: &mut Vec<u8>) {
        let packed = self.packed();
        let start = out.len();
        out.resize(start + room(lits.len()), 0);
        let mut w = Stream::default();
        let buf = &mut out[start..];
        let (rest, quads) = lits.as_rchunks::<4>();
        for q in quads.iter().rev() {
            w.put4([q[3], q[2], q[1], q[0]].map(|b| packed[usize::from(b)]));
            w.store(buf);
        }
        let n = w.finish(rest, &packed, buf);
        out.truncate(start + n);
    }

    /// Append `lits` as four streams after their jump table, the first three
    /// a quarter (rounded up) each.
    pub(crate) fn streams4(&self, lits: &[u8], out: &mut Vec<u8>) -> Option<()> {
        let quarter = lits.len().div_ceil(4);
        let at = out.len();
        out.extend_from_slice(&[0; 6]);
        for (k, part) in lits.chunks(quarter).enumerate() {
            let start = out.len();
            self.stream(part, out);
            if k < 3 {
                let n = u16::try_from(out.len() - start).ok()?;
                out[at + 2 * k..at + 2 * k + 2].copy_from_slice(&n.to_le_bytes());
            }
        }
        Some(())
    }
}

/// The bytes a stream of `n` literals may take, with room for the last
/// store's spill past them.
fn room(n: usize) -> usize {
    n * MAX_BITS as usize / 8 + 16
}

/// A backward stream being written. Bits gather in a 64-bit word, four codes
/// (at most 44 bits) between stores, and each store writes the whole word and
/// moves on by the whole bytes in it, so the loop takes no branch for the
/// output.
#[derive(Clone, Copy, Default)]
struct Stream {
    acc: u64,
    bits: u32,
    pos: usize,
}

impl Stream {
    /// Add one `code << 8 | length` entry.
    #[inline(always)]
    fn put(&mut self, e: u32) {
        self.acc |= u64::from(e >> 8) << self.bits;
        self.bits += e & 0xFF;
    }

    /// Add four entries, in order. The four codes are laid side by side
    /// apart from the bits held, each after the lengths before it, so the
    /// word waits on the count held for one shift only.
    #[inline(always)]
    fn put4(&mut self, e: [u32; 4]) {
        let [l0, l1, l2, l3] = e.map(|e| e & 0xFF);
        let (s1, s2) = (l0, l0 + l1);
        let s3 = s2 + l2;
        let c = e.map(|e| u64::from(e >> 8));
        let four = (c[0] | c[1] << s1) | (c[2] << s2 | c[3] << s3);
        self.acc |= four << self.bits;
        self.bits += s3 + l3;
    }

    #[inline(always)]
    fn store(&mut self, buf: &mut [u8]) {
        buf[self.pos..self.pos + 8].copy_from_slice(&self.acc.to_le_bytes());
        self.pos += (self.bits >> 3) as usize;
        // At most 7 + 44 bits are held, so the shift is under 64.
        self.acc >>= self.bits & !7;
        self.bits &= 7;
    }

    /// Add the first literals, `rest`, then the end mark, and write out what
    /// is left padded to a byte, returning the stream's length.
    fn finish(mut self, rest: &[u8], packed: &[u32; 256], buf: &mut [u8]) -> usize {
        for &b in rest.iter().rev() {
            self.put(packed[usize::from(b)]);
        }
        self.put(1 << 8 | 1);
        buf[self.pos..self.pos + 8].copy_from_slice(&self.acc.to_le_bytes());
        self.pos + self.bits.div_ceil(8) as usize
    }
}

/// The FSE description of Huffman weights, a distribution and then one stream
/// two states share, symbols alternating between them from the first.
/// `None` when the weights do not suit it, as under two of them or one value
/// only.
fn write_fse_weights(w: &[u8], out: &mut Vec<u8>) -> Option<()> {
    if w.len() < 2 {
        return None;
    }
    let mut counts = [0u32; 13];
    for &x in w {
        counts[usize::from(x)] += 1;
    }
    if counts.iter().filter(|&&c| c > 0).count() < 2 {
        return None;
    }
    let max = counts.iter().rposition(|&c| c > 0).unwrap();
    let log = fse::table_log(w.len(), max, 6);
    let n = fse::normalize(&counts[..=max], w.len() as u32, log);
    fse::write_distribution(&n, out);
    let table = fse::Table::new(&n);
    // The decoder takes weight i from state i % 2 and ends when stepping the
    // state that gave the second-last weight reads past the stream's start,
    // so both states begin on the last two weights, with no bits.
    let k = w.len();
    let mut state = [0u32; 2];
    state[(k - 1) % 2] = table.start(w[k - 1]);
    state[(k - 2) % 2] = table.start(w[k - 2]);
    let mut bits = Writer::new(out);
    for i in (0..k - 2).rev() {
        let (v, n) = table.encode(&mut state[i % 2], w[i]);
        bits.add(v, n);
    }
    for s in [state[1], state[0]] {
        let (v, n) = table.last(s);
        bits.add(v, n);
    }
    bits.finish();
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lengths_fill_the_code_space_under_the_cap() {
        let mut counts = [0u32; 256];
        // Fibonacci counts make the deepest unlimited tree.
        let (mut a, mut b) = (1u32, 1u32);
        for c in counts.iter_mut().take(30) {
            *c = a;
            (a, b) = (b, a.saturating_add(b));
        }
        for c in counts.iter_mut().skip(100) {
            *c = 3;
        }
        let len = lengths(&counts);
        assert!(len.iter().all(|&l| u32::from(l) <= MAX_BITS));
        let kraft: u64 = len.iter().filter(|&&l| l > 0).map(|&l| 1u64 << (MAX_BITS - u32::from(l))).sum();
        assert_eq!(kraft, 1 << MAX_BITS);
        assert!((0..256).all(|s| (counts[s] > 0) == (len[s] > 0)));
    }
}
