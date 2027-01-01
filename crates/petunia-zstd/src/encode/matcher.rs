// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Finding matches, in one of three ways by level. The fastest levels probe
//! one hash table at positions in pairs and the next ones two tables a
//! position, of eight bytes and of five, with no chains; both grow a match
//! back over the literals before it, step faster through a long run of
//! literals, and keep their tables on the thread from frame to frame, which
//! spares clearing them for each. From level 6 a hash of the
//! next bytes leads to a chain of earlier positions with that hash, searched
//! to a depth the level sets, with the three repeat offsets tried first,
//! since they cost the fewest bits; a match found is kept only if one at the
//! next position or two is not better (lazy matching), weighing length
//! against the bits of the offset.

/// The shortest match a sequence takes, which a repeat offset may; a hash
/// probe takes its level's `min_match`.
const MIN_MATCH: usize = 4;

/// The positions at each end of a long match that go in the tables.
const LONG_MATCH_ENDS: usize = 16;

/// The longest match one sequence holds, the largest match length code's
/// baseline plus its 16 extra bits.
const MAX_MATCH: usize = 65539 + 65535;

/// A sequence, its literals and then a match.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Seq {
    pub lit_len: u32,
    pub match_len: u32,
    /// The value the sequence stores, 1 to 3 for a repeat offset and above
    /// that the distance plus 3.
    pub off_value: u32,
}

/// What a level searches.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Params {
    hash_log: u32,
    chain_log: u32,
    /// Chain entries tried per position.
    depth: u32,
    /// Positions ahead tried before settling on a match, 0, 1 or 2.
    lazy: u32,
    /// A match this long ends the search.
    enough: usize,
    /// The literal run a search steps one more position for, as a log. In a
    /// long run of literals, data that does not match, the search thins out.
    skip: u32,
    /// One hash probe a position and no chain ([`Matcher::block_fast`]).
    fast: bool,
    /// Two hash probes a position, of eight bytes and of `min_match`, and no
    /// chain ([`Matcher::block_double`]); `chain_log` sizes the eight-byte
    /// table.
    double: bool,
    /// The shortest match a hash probe takes, 4 to 6 bytes, and the bytes the
    /// hash covers. A repeat offset takes four.
    min_match: usize,
}

impl Params {
    /// The parameters of `level`, 1 (fastest) to 22; 0 is 3, and below 0
    /// trades ratio for speed by skipping through literal runs. One hash
    /// probe a position up to 2 and two to 5, then a chain searched greedily
    /// at 6, one position ahead at 7, and two from 8. Each level was set
    /// against the reference encoder's on image chunks, raw and bit-shuffled,
    /// as fast or faster where that held the size, else close in both.
    pub(crate) fn of(level: i32) -> Params {
        let chain = |hash_log, chain_log, depth, lazy, enough, min_match| Params {
            hash_log,
            chain_log,
            depth,
            lazy,
            enough,
            skip: 8,
            fast: false,
            double: false,
            min_match,
        };
        let fast = |hash_log, min_match, skip| Params { skip, fast: true, ..chain(hash_log, 0, 1, 0, 0, min_match) };
        let double = |hash_log, long_log, skip| Params { skip, double: true, ..chain(hash_log, long_log, 1, 0, 0, 5) };
        match level {
            i32::MIN..=-1 => fast(14, 6, 4),
            1 => fast(15, 6, 7),
            2 => fast(16, 5, 7),
            0 | 3 => double(17, 18, 7),
            4 | 5 => double(18, 19, 8),
            6 => chain(19, 18, 8, 0, 16, 5),
            7 => chain(20, 19, 16, 1, 32, 5),
            8 => chain(20, 19, 16, 2, 32, 5),
            9 => chain(21, 20, 16, 2, 32, 5),
            10..=12 => chain(21, 20, 48, 2, 128, 5),
            13..=16 => chain(21, 21, 128, 2, 256, 4),
            _ => chain(21, 21, 512, 2, 999, 4),
        }
    }
}

/// The hash tables and repeat offsets of one frame's encode.
pub(crate) struct Matcher {
    p: Params,
    head: Vec<u32>,
    prev: Vec<u32>,
    /// What a table slot holds over the position it marks. The single-probe
    /// levels keep their tables from frame to frame, and every frame's base
    /// is past the slots of the frames before, so those mark no position.
    /// The chain's tables are the frame's own, with base 0.
    base: u32,
    /// The repeat offsets as the decoder will hold them.
    pub rep: [usize; 3],
    /// The longest distance a match may reach back.
    window: usize,
    /// Positions below this are in the tables; inserting one twice would
    /// chain it to itself.
    indexed: usize,
    /// The input's length, which moves the kept tables' base on.
    len: usize,
}

/// No position.
const NONE: u32 = u32::MAX;

/// The multiplier of the hash of 5 to 8 bytes.
const HASH_PRIME: u64 = 0xCF1B_BCDC_B7A5_6463;

/// The largest table a thread keeps, in slots.
const KEEP_MAX: usize = 1 << 18;

/// The single-probe levels' tables a thread keeps between frames, and the
/// base the next frame's slots start from (at least 1, as a slot never
/// written holds 0).
#[derive(Default)]
struct Kept {
    head: Vec<u32>,
    prev: Vec<u32>,
    base: u32,
}

thread_local! {
    static KEPT: std::cell::Cell<Kept> = std::cell::Cell::new(Kept::default());
}

impl Matcher {
    /// The tables for an input of `len` bytes, no larger than the input
    /// needs, so a small frame does not clear a level's whole tables.
    pub(crate) fn new(mut p: Params, window: usize, len: usize) -> Matcher {
        // A table no larger than the input's positions: a larger one only
        // spreads them over more memory.
        let bits = (usize::BITS - len.max(1).leading_zeros()).max(10);
        p.hash_log = p.hash_log.min(bits);
        if p.chain_log > 0 {
            p.chain_log = p.chain_log.min(bits - 1);
        }
        let chain = if p.chain_log == 0 { 0 } else { 1usize << p.chain_log };
        let (head, prev, base) = if p.fast || p.double {
            let mut kept = KEPT.try_with(std::cell::Cell::take).unwrap_or_default();
            // A frame whose slots would pass the largest a slot holds starts
            // the tables over.
            if kept.base == 0 || u64::from(kept.base) + len as u64 >= u64::from(u32::MAX) {
                kept.head.fill(0);
                kept.prev.fill(0);
                kept.base = 1;
                #[cfg(test)]
                STARTED_OVER.set(STARTED_OVER.get() + 1);
            }
            // Slots added hold 0, below any base.
            for (table, size) in [(&mut kept.head, 1 << p.hash_log), (&mut kept.prev, chain)] {
                if table.len() < size {
                    table.resize(size, 0);
                }
            }
            (kept.head, kept.prev, kept.base)
        } else {
            (vec![NONE; 1 << p.hash_log], vec![NONE; chain], 0)
        };
        Matcher { p, head, prev, base, rep: [1, 4, 8], window, indexed: 0, len }
    }

    /// Count positions from `by` bytes further on, a multiple of the chain's
    /// length. The next calls of [`Matcher::block`] take the input from there.
    /// A match that would start before is out of reach, so `by` leaves a
    /// window before the next block.
    pub(crate) fn advance(&mut self, by: usize) {
        self.indexed = self.indexed.saturating_sub(by);
        if self.p.fast || self.p.double {
            // The slots hold what they held, and mark positions `by` lower.
            self.base = self.base.wrapping_add(by as u32);
            return;
        }
        for slot in self.head.iter_mut().chain(&mut self.prev) {
            *slot = if *slot == NONE { NONE } else { slot.checked_sub(by as u32).unwrap_or(NONE) };
        }
    }

    /// The position a table slot marks. A slot written before this frame
    /// marks one past any position, and an empty slot of the chain's tables
    /// [`NONE`].
    #[inline(always)]
    fn pos(&self, slot: u32) -> usize {
        slot.wrapping_sub(self.base) as usize
    }

    /// The slot that marks `at`.
    #[inline(always)]
    fn slot(&self, at: usize) -> u32 {
        (at as u32).wrapping_add(self.base)
    }

    #[inline(always)]
    fn hash8(&self, src: &[u8], at: usize) -> usize {
        (read64(src, at).wrapping_mul(0x9E37_79B1_85EB_CA87) >> (64 - self.p.chain_log)) as usize
    }

    /// The hash of the `min_match` bytes at `at`, which has 8 bytes after it.
    #[inline(always)]
    fn hash(&self, src: &[u8], at: usize) -> usize {
        if self.p.min_match == 4 {
            return (read32(src, at).wrapping_mul(0x9E37_79B1) >> (32 - self.p.hash_log)) as usize;
        }
        let v = read64(src, at) << (64 - 8 * self.p.min_match);
        (v.wrapping_mul(HASH_PRIME) >> (64 - self.p.hash_log)) as usize
    }

    #[inline(always)]
    fn insert(&mut self, src: &[u8], at: usize) {
        if at < self.indexed {
            return;
        }
        self.indexed = at + 1;
        let h = self.hash(src, at);
        if !self.prev.is_empty() {
            let mask = self.prev.len() - 1;
            self.prev[at & mask] = self.head[h];
        }
        self.head[h] = at as u32;
    }

    /// The best (length, distance) at `at` among chain candidates, inserting
    /// `at`; matches end by `end`.
    fn search(&mut self, src: &[u8], at: usize, end: usize) -> (usize, usize) {
        // The table entry a search eight positions on reads, loaded now so the
        // memory it misses is on its way by then.
        if at + 8 + 8 <= src.len() {
            std::hint::black_box(self.head[self.hash(src, at + 8)]);
        }
        let h = self.hash(src, at);
        let mut cand = self.head[h];
        let mut best = (0usize, 0usize);
        let mut tries = self.p.depth;
        let mask = self.prev.len().wrapping_sub(1);
        while cand != NONE && tries > 0 {
            let c = cand as usize;
            let dist = at - c;
            if dist > self.window || dist == 0 {
                break;
            }
            // A candidate beats the best only if it matches in the four
            // bytes up to the best's length too, which one compare rules out
            // cheaply; under four, its first four bytes must match.
            let probe = best.0.saturating_sub(3);
            if at + probe + 4 <= end && read32(src, c + probe) == read32(src, at + probe) {
                let len = match_len(src, c, at, end);
                if len > best.0 {
                    best = (len, dist);
                    if len >= self.p.enough {
                        break;
                    }
                }
            }
            if self.prev.is_empty() {
                break;
            }
            let next = self.prev[c & mask];
            // Chain entries older than the chain's reach were overwritten.
            if next == NONE || next as usize >= c || at - next as usize > mask {
                break;
            }
            cand = next;
            tries -= 1;
        }
        self.insert(src, at);
        best
    }

    /// The longest repeat-offset match at `at`, as (length, index of the
    /// repeat offset), with `lit_len` literals before it.
    fn repeat(&self, src: &[u8], at: usize, end: usize, lit_len: usize) -> (usize, usize) {
        let mut best = (0, 0);
        let here = read32(src, at);
        // A sequence with no literals cannot reuse the newest offset.
        for k in usize::from(lit_len == 0)..3 {
            let r = self.rep[k];
            if r == 0 || r > at || r > self.window || read32(src, at - r) != here {
                continue;
            }
            let len = 4 + match_len(src, at - r + 4, at + 4, end);
            if len > best.0 {
                best = (len, k);
            }
        }
        best
    }

    /// The sequences for `src[start..end]`, matches reaching back over all of
    /// `src[..end]`, with the literals they leave appended to `lits` (those
    /// after the last match included). Positions before `start` must already
    /// be in the tables.
    pub(crate) fn block(&mut self, src: &[u8], start: usize, end: usize, seqs: &mut Vec<Seq>, lits: &mut Vec<u8>) {
        if self.p.fast {
            return match self.p.min_match {
                5 => self.block_fast::<5>(src, start, end, seqs, lits),
                _ => self.block_fast::<6>(src, start, end, seqs, lits),
            };
        }
        if self.p.double {
            return self.block_double(src, start, end, seqs, lits);
        }
        // A match needs four bytes to hash and 8 to compare a word at a time;
        // the last positions of the input are literals.
        let last = end.min(src.len().saturating_sub(8));
        let mut anchor = start;
        let mut at = start;
        while at + MIN_MATCH <= last {
            let lit_len = at - anchor;
            let (rlen, rk) = self.repeat(src, at, end, lit_len);
            let (mut len, mut dist) = self.search(src, at, end);
            let mut rep_index = None;
            if rlen >= MIN_MATCH && rlen + 1 >= len {
                (len, dist, rep_index) = (rlen, self.rep[rk], Some(rk));
            }
            if len < self.p.min_match && rep_index.is_none() || len < MIN_MATCH {
                at += 1 + (lit_len >> self.p.skip);
                continue;
            }
            // Lazy: a match one or two positions on wins if its gain, length
            // against offset bits, beats this one's plus the literal it costs.
            let mut ahead = 0;
            while ahead < self.p.lazy as usize && at + 1 + MIN_MATCH <= last && len < self.p.enough {
                let next = at + 1;
                let (rl, rk2) = self.repeat(src, next, end, next - anchor);
                let (l2, d2) = self.search(src, next, end);
                let here = gain(len, dist, rep_index.is_some()) + 4;
                let l2 = if l2 >= self.p.min_match { l2 } else { 0 };
                let (cand, cd, cr) = if rl >= MIN_MATCH && gain(rl, self.rep[rk2], true) >= gain(l2, d2, false) {
                    (rl, self.rep[rk2], Some(rk2))
                } else {
                    (l2, d2, None)
                };
                if cand >= MIN_MATCH && gain(cand, cd, cr.is_some()) > here {
                    (len, dist, rep_index) = (cand, cd, cr);
                    at = next;
                    ahead += 1;
                } else {
                    break;
                }
            }
            let len = len.min(MAX_MATCH);
            let lit_len = at - anchor;
            lits.extend_from_slice(&src[anchor..at]);
            let off_value = self.off_value(dist, rep_index, lit_len);
            seqs.push(Seq { lit_len: lit_len as u32, match_len: len as u32, off_value: off_value as u32 });
            // Index the matched bytes so later data finds them: all of a
            // short match, and the two ends of a long one, whose middle the
            // positions around it repeat.
            let stop = (at + len).min(last.saturating_sub(MIN_MATCH - 1));
            let mut k = at + 1;
            while k < stop {
                self.insert(src, k);
                k += 1;
                if len > 4 * LONG_MATCH_ENDS && k == at + 1 + LONG_MATCH_ENDS {
                    k = k.max(stop.saturating_sub(LONG_MATCH_ENDS));
                }
            }
            at += len;
            anchor = at;
        }
        lits.extend_from_slice(&src[anchor..end]);
    }

    /// [`Matcher::block`] at the fastest levels. Positions are probed in
    /// pairs, one hash probe each with no chain, and the first of a pair also
    /// tries the newest repeat offset; the pairs' step lengthens through a
    /// run of literals. A match grows back over the literals before it, and
    /// where one ends the second repeat offset is tried, for a match that
    /// needs no literals.
    fn block_fast<const MLS: usize>(
        &mut self,
        src: &[u8],
        start: usize,
        end: usize,
        seqs: &mut Vec<Seq>,
        lits: &mut Vec<u8>,
    ) {
        debug_assert_eq!(MLS, self.p.min_match);
        let last = end.min(src.len().saturating_sub(8));
        let window = self.window;
        let shift = 64 - self.p.hash_log;
        // [`Matcher::hash`], with the bytes hashed fixed; it is below the
        // table's length.
        let hash = |v: u64| ((v << (64 - 8 * MLS)).wrapping_mul(HASH_PRIME) >> shift) as usize;
        assert!(self.head.len() >= 1 << self.p.hash_log);
        let mut anchor = start;
        let mut at = start;
        // Both of the pair have 8 bytes to hash and 4 to match before `end`.
        while at + 1 + MIN_MATCH <= last {
            let next = at + 1;
            // The probe reads with no bounds checks, which held the loop
            // back. SAFETY: `at + 5 <= last <= src.len() - 8`, so the 9
            // bytes at `at` are in `src`, as are 4 at any position up to
            // `next`, where every read below is clamped; `hash` is below the
            // table's length, asserted above.
            #[allow(unsafe_code)]
            let (v0, v1, c0, c1) = unsafe {
                // The pair's bytes, read once, the second word shifted out
                // of the first.
                let v0 = read64_unchecked(src, at);
                let v1 = v0 >> 8 | u64::from(*src.get_unchecked(at + 8)) << 56;
                let (h0, h1) = (hash(v0), hash(v1));
                let (c0, c1) = (*self.head.get_unchecked(h0), *self.head.get_unchecked(h1));
                *self.head.get_unchecked_mut(h0) = (at as u32).wrapping_add(self.base);
                *self.head.get_unchecked_mut(h1) = (next as u32).wrapping_add(self.base);
                (v0, v1, self.pos(c0), self.pos(c1))
            };
            let (here, there) = (v0 as u32, v1 as u32);
            let r0 = self.rep[0];
            // The three tests are made whole and combined, so the loop
            // branches once, on whether any matched. A slot from before this
            // frame marks a position past this one, out of reach, and is
            // read at this one.
            let (d0, d1) = (at.wrapping_sub(c0), next.wrapping_sub(c1));
            // SAFETY: as above, each read at or before `next`.
            #[allow(unsafe_code)]
            let (rv, cv0, cv1) = unsafe {
                (
                    read32_unchecked(src, at.saturating_sub(r0)),
                    read32_unchecked(src, c0.min(at)),
                    read32_unchecked(src, c1.min(next)),
                )
            };
            let repeat = (at > anchor) & (r0 <= at.min(window)) & (rv == here);
            let m0 = (d0.wrapping_sub(1) < window) & (cv0 == here);
            let m1 = (d1.wrapping_sub(1) < window) & (cv1 == there);
            if !(repeat | m0 | m1) {
                at += 2 + ((at - anchor) >> self.p.skip);
                continue;
            }
            let (mut pos, dist) = if repeat {
                (at, r0)
            } else if m0 {
                (at, d0)
            } else {
                (next, d1)
            };
            let mut len = 4 + match_len(src, pos - dist + 4, pos + 4, end);
            // A repeat offset costs almost nothing, so any length pays.
            if !repeat && len < self.p.min_match {
                at += 2 + ((at - anchor) >> self.p.skip);
                continue;
            }
            while pos > anchor && pos > dist && src[pos - 1] == src[pos - 1 - dist] {
                pos -= 1;
                len += 1;
            }
            self.emit(src, anchor, pos, len.min(MAX_MATCH), dist, last, seqs, lits);
            at = pos + len.min(MAX_MATCH);
            anchor = at;
            // The second repeat offset where the match ends.
            while at + MIN_MATCH <= last {
                let r1 = self.rep[1];
                if r1 > at || r1 > window || read32(src, at - r1) != read32(src, at) {
                    break;
                }
                let len = (4 + match_len(src, at - r1 + 4, at + 4, end)).min(MAX_MATCH);
                let h = self.hash(src, at);
                self.head[h] = self.slot(at);
                self.emit(src, at, at, len, r1, last, seqs, lits);
                at += len;
                anchor = at;
            }
        }
        lits.extend_from_slice(&src[anchor..end]);
    }

    /// Push the sequence of the literals `src[anchor..at]` and a match of
    /// `len` at `at`, `dist` back, coded as a repeat offset when it is one,
    /// and put two of its positions in the table so data like it finds it.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn emit(
        &mut self,
        src: &[u8],
        anchor: usize,
        at: usize,
        len: usize,
        dist: usize,
        last: usize,
        seqs: &mut Vec<Seq>,
        lits: &mut Vec<u8>,
    ) {
        let lit_len = at - anchor;
        lits.extend_from_slice(&src[anchor..at]);
        let off_value = self.off_value(dist, None, lit_len);
        seqs.push(Seq { lit_len: lit_len as u32, match_len: len as u32, off_value: off_value as u32 });
        for k in [at + 2, at + len - 2] {
            if k + MIN_MATCH <= last {
                let h = self.hash(src, k);
                self.head[h] = self.slot(k);
            }
        }
    }

    /// [`Matcher::block`] at the levels between. Each position tries the
    /// newest repeat offset, then an eight-byte hash probe, then a shorter
    /// one, whose match yields to an eight-byte one at the next position.
    /// There is no chain; a match grows back over the literals before it, and
    /// the step lengthens through a run of literals. `prev` is the eight-byte
    /// table.
    fn block_double(&mut self, src: &[u8], start: usize, end: usize, seqs: &mut Vec<Seq>, lits: &mut Vec<u8>) {
        let last = end.min(src.len().saturating_sub(8));
        let mut anchor = start;
        let mut at = start;
        let ok = |c: usize, at: usize, window: usize| c < at && at - c <= window;
        while at + MIN_MATCH <= last {
            let lit_len = at - anchor;
            let (hs, hl) = (self.hash(src, at), self.hash8(src, at));
            let (cs, cl) = (self.pos(self.head[hs]), self.pos(self.prev[hl]));
            self.head[hs] = self.slot(at);
            self.prev[hl] = self.slot(at);
            let here = read32(src, at);
            let r0 = self.rep[0];
            let (mut len, mut dist, rep_index);
            if lit_len > 0 && r0 <= at && r0 <= self.window && read32(src, at - r0) == here {
                (len, dist, rep_index) = (4 + match_len(src, at - r0 + 4, at + 4, end), r0, Some(0));
            } else if at + 8 <= end && ok(cl, at, self.window) && read64(src, cl) == read64(src, at) {
                let c = cl;
                (len, dist, rep_index) = (8 + match_len(src, c + 8, at + 8, end), at - c, None);
            } else if ok(cs, at, self.window) && read32(src, cs) == here {
                let c = cs;
                let candidate = 4 + match_len(src, c + 4, at + 4, end);
                if candidate < self.p.min_match {
                    at += 1 + (lit_len >> self.p.skip);
                    continue;
                }
                (len, dist, rep_index) = (candidate, at - c, None);
                // An eight-byte match one position on is likely longer.
                let next = at + 1;
                if next + 8 <= last.min(end) {
                    let h = self.hash8(src, next);
                    let c1 = self.pos(self.prev[h]);
                    self.prev[h] = self.slot(next);
                    if ok(c1, next, self.window) && read64(src, c1) == read64(src, next) {
                        let l1 = 8 + match_len(src, c1 + 8, next + 8, end);
                        if l1 > len {
                            (len, dist, at) = (l1, next - c1, next);
                        }
                    }
                }
            } else {
                at += 1 + (lit_len >> self.p.skip);
                continue;
            }
            if rep_index.is_none() {
                while at > anchor && at > dist && src[at - 1] == src[at - 1 - dist] {
                    at -= 1;
                    len += 1;
                }
            }
            let len = len.min(MAX_MATCH);
            let lit_len = at - anchor;
            lits.extend_from_slice(&src[anchor..at]);
            let off_value = self.off_value(dist, rep_index, lit_len);
            seqs.push(Seq { lit_len: lit_len as u32, match_len: len as u32, off_value: off_value as u32 });
            // Positions of the match go in both tables, so data like it
            // finds it.
            for k in [at + 2, at + len - 2, at + len - 1] {
                if k + 8 <= last {
                    let (hs, hl) = (self.hash(src, k), self.hash8(src, k));
                    self.head[hs] = self.slot(k);
                    self.prev[hl] = self.slot(k);
                }
            }
            at += len;
            anchor = at;
        }
        lits.extend_from_slice(&src[anchor..end]);
    }

    /// The offset value for a match `dist` back, using repeat offset
    /// `rep_index` when it is one, and the repeat offsets after it, as the
    /// decoder's update leaves them.
    fn off_value(&mut self, dist: usize, rep_index: Option<usize>, lit_len: usize) -> usize {
        let r = self.rep;
        // A chain match at a repeat distance is coded as the repeat.
        let rep_index = rep_index.or_else(|| (usize::from(lit_len == 0)..3).find(|&k| r[k] == dist));
        let value = match rep_index {
            Some(k) => k + 1 - usize::from(lit_len == 0),
            None if lit_len == 0 && r[0] > 1 && dist == r[0] - 1 => 3,
            None => dist + 3,
        };
        // The decoder's update for that value.
        if value > 3 {
            self.rep = [dist, r[0], r[1]];
        } else {
            let idx = value - 1 + usize::from(lit_len == 0);
            match idx {
                0 => {}
                1 => self.rep = [r[1], r[0], r[2]],
                2 => self.rep = [r[2], r[0], r[1]],
                _ => self.rep = [r[0] - 1, r[0], r[1]],
            }
        }
        value
    }
}

#[cfg(test)]
thread_local! {
    /// The frames that cleared the thread's kept tables.
    pub(crate) static STARTED_OVER: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The base of the thread's kept tables, or 0 when it keeps none.
#[cfg(test)]
pub(crate) fn kept_base() -> u32 {
    KEPT.with(|k| {
        let kept = k.take();
        let base = kept.base;
        k.set(kept);
        base
    })
}

/// Move the thread's kept tables' base, with their slots left as they are.
#[cfg(test)]
pub(crate) fn set_kept_base(base: u32) {
    KEPT.with(|k| {
        let mut kept = k.take();
        kept.base = base;
        k.set(kept);
    });
}

impl Drop for Matcher {
    /// The single-probe levels' tables go back to the thread, unless large,
    /// with the base moved past this frame.
    fn drop(&mut self) {
        if self.base == 0 || self.head.len() > KEEP_MAX || self.prev.len() > KEEP_MAX {
            return;
        }
        // A frame whose positions the slots cannot tell apart, of 4 GiB or
        // more, leaves tables the next frame starts over.
        let Some(base) = u32::try_from(self.len).ok().and_then(|len| self.base.checked_add(len)) else {
            return;
        };
        let kept = Kept { head: std::mem::take(&mut self.head), prev: std::mem::take(&mut self.prev), base };
        let _ = KEPT.try_with(|k| k.set(kept));
    }
}

/// A match's worth, four units a byte less the bits of its offset.
fn gain(len: usize, dist: usize, rep: bool) -> i64 {
    let off_bits = if rep { 1 } else { i64::from(usize::BITS - (dist + 3).leading_zeros()) };
    4 * len as i64 - off_bits
}

/// The four bytes at `at`.
#[inline(always)]
fn read32(src: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(src[at..at + 4].try_into().unwrap())
}

/// The eight bytes at `at`.
#[inline(always)]
fn read64(src: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(src[at..at + 8].try_into().unwrap())
}

/// The bytes `src[a..]` and `src[b..]` share, `a < b`, up to `end`.
#[inline]
fn match_len(src: &[u8], a: usize, b: usize, end: usize) -> usize {
    let max = end - b;
    let (sa, sb) = (&src[a..a + max], &src[b..b + max]);
    let (ca, ta) = sa.as_chunks::<8>();
    let (cb, tb) = sb.as_chunks::<8>();
    let mut n = 0;
    for (xa, xb) in ca.iter().zip(cb.iter()) {
        let d = u64::from_le_bytes(*xa) ^ u64::from_le_bytes(*xb);
        if d != 0 {
            return n + (d.trailing_zeros() / 8) as usize;
        }
        n += 8;
    }
    for (&xa, &xb) in ta.iter().zip(tb.iter()) {
        if xa != xb {
            break;
        }
        n += 1;
    }
    n
}


/// The four bytes at `at`, read with no bounds check.
///
/// # Safety
///
/// `at + 4 <= src.len()`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn read32_unchecked(src: &[u8], at: usize) -> u32 {
    debug_assert!(at + 4 <= src.len());
    // SAFETY: the caller keeps the four bytes within `src`.
    u32::from_le(unsafe { src.as_ptr().add(at).cast::<u32>().read_unaligned() })
}

/// The eight bytes at `at`, read with no bounds check.
///
/// # Safety
///
/// `at + 8 <= src.len()`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn read64_unchecked(src: &[u8], at: usize) -> u64 {
    debug_assert!(at + 8 <= src.len());
    // SAFETY: the caller keeps the eight bytes within `src`.
    u64::from_le(unsafe { src.as_ptr().add(at).cast::<u64>().read_unaligned() })
}
