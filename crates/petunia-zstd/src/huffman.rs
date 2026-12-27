// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Huffman literals (RFC 8878 section 4.2).
//!
//! Every lookup peeks [`PEEK`] bits, the format's longest code, so the table
//! has one entry per 11-bit pattern whatever the tree's depth, and a shorter
//! code fills every entry that starts with it. An entry packs the symbol in its
//! high byte and the code length in its low byte.
//!
//! Streams decode in rounds of [`PER_RELOAD`] lookups per container reload,
//! and the four streams of a block advance together so their lookups overlap.
//! A second table, built from the first, gives two symbols per lookup where
//! both codes fit in the peeked bits, which is most lookups on literals with
//! short codes; a stream's last symbols decode one at a time.

use crate::Error;
use crate::bits::Backward;
use crate::fse::{self, Cell};

/// The longest code the format allows, and the bits every lookup peeks.
pub(crate) const PEEK: u32 = 11;

/// One entry per [`PEEK`]-bit pattern.
pub(crate) const TABLE: usize = 1 << PEEK;

/// Symbols per stream between reloads. Five 11-bit codes use at most 55 of the
/// 57 bits a reload guarantees and move the stream back at most 7 bytes.
const PER_RELOAD: usize = 5;

/// The literal table of a frame, which a treeless literals block reuses.
pub(crate) struct Huffman {
    pub table: Box<[u16; TABLE]>,
    /// The symbols one lookup decodes, an entry a little-endian word: the
    /// first at bit [`FIRST`]; the second, if both codes fit in [`PEEK`] bits,
    /// at [`SECOND`]; their count, 1 or 2, at [`HOLDS`]; and their total length
    /// in the low byte.
    pub pair: Box<[[u8; 4]; TABLE]>,
    /// Whether the two-symbol table pays for this tree. Each entry stands for
    /// one equally likely [`PEEK`]-bit pattern, so the share of entries with
    /// two symbols is the share of lookups that decode two.
    pub pairs_pay: bool,
    /// The entries of `pair` that hold two symbols, of [`TABLE`].
    pub doubles: usize,
    /// Whether `table` and `pair` have been built for the current tree.
    table_built: bool,
    pairs_built: bool,
    /// Whether a tree has been read in this frame.
    pub valid: bool,
    /// Each symbol's code length, for the two-lane streams.
    pub code_len: [u8; 256],
    weights: [u8; 256],
    fse: Vec<Cell>,
    /// The count of codes of each length, and the length of the longest, which
    /// is the code of all zeros.
    lens: [u32; 13],
    pub longest: u32,
    /// The symbols in the order of their codes: `symbols` of them, after
    /// those the tree does not have.
    order: [u8; 256],
    symbols: core::ops::Range<usize>,
}

impl Huffman {
    pub(crate) fn new() -> Self {
        Huffman {
            table: Box::new([0; TABLE]),
            pair: Box::new([[0; 4]; TABLE]),
            pairs_pay: false,
            doubles: 0,
            table_built: false,
            pairs_built: false,
            valid: false,
            code_len: [0; 256],
            weights: [0; 256],
            fse: Vec::new(),
            lens: [0; 13],
            longest: 0,
            order: [0; 256],
            symbols: 0..0,
        }
    }

    /// Read the tree description at the start of `src`, returning the bytes it
    /// took. The tables wait for the literals that need them.
    pub(crate) fn read_tree(&mut self, src: &[u8]) -> Result<usize, Error> {
        self.valid = false;
        self.table_built = false;
        self.pairs_built = false;
        let (count, used) = read_weights(src, &mut self.weights, &mut self.fse)?;
        self.arrange(count)?;
        self.doubles = pair_share(&self.lens);
        self.pairs_pay = self.doubles >= PAIRS_PAY;
        self.valid = true;
        Ok(used)
    }

    /// Whether `regen` literals go through the two-symbol table, having built
    /// it, or else the one-symbol table.
    #[inline]
    pub(crate) fn use_pairs(&mut self, regen: usize) -> bool {
        let two = self.pairs_pay && regen >= 128;
        if !two {
            self.need_table();
        } else if !self.pairs_built {
            build_pairs(&self.order[self.symbols.clone()], &self.code_len, &self.lens, &mut self.pair);
            self.pairs_built = true;
        }
        two
    }

    /// Ensure the one-symbol table is built.
    fn need_table(&mut self) {
        if !self.table_built {
            build_table(&self.order[self.symbols.clone()], &self.code_len, &mut self.table);
            self.table_built = true;
        }
    }
}

/// Read the weights of every symbol but the last, returning their count and
/// the bytes the description took.
fn read_weights(src: &[u8], weights: &mut [u8; 256], cells: &mut Vec<Cell>) -> Result<(usize, usize), Error> {
    let &head = src.first().ok_or(Error::Truncated("Huffman tree description"))?;
    if head >= 128 {
        // Direct 4-bit weights, two to a byte, high nibble first.
        let count = usize::from(head) - 127;
        let bytes = src.get(1..1 + count.div_ceil(2)).ok_or(Error::Truncated("Huffman tree description"))?;
        for (i, w) in weights[..count].iter_mut().enumerate() {
            let b = bytes[i / 2];
            *w = if i % 2 == 0 { b >> 4 } else { b & 0x0F };
        }
        return Ok((count, 1 + bytes.len()));
    }
    // FSE-coded weights: a distribution, then one backward stream decoded by
    // two interleaved states that share the table.
    let len = usize::from(head);
    let data = src.get(1..1 + len).ok_or(Error::Truncated("Huffman tree description"))?;
    let (dist, used) = fse::read_distribution(data, 6, 12)?;
    fse::build(&dist.probs[..dist.symbols], dist.log, cells)?;
    let stream = data.get(used..).ok_or(Error::Truncated("Huffman weights"))?;
    let mut pad = [0u8; 8];
    let mut br = Backward::new(stream, &mut pad)?;
    let log = u32::from(dist.log);
    let mask = cells.len() - 1;
    let mut s1 = br.read(log) as usize & mask;
    let mut s2 = br.read(log) as usize & mask;
    if br.bits_left() < 0 {
        return Err(Error::Corrupt("Huffman weights end within their first states"));
    }
    let mut count = 0usize;
    // Eight weights take at most 48 of the 57 bits a reload leaves, and end
    // no stream that has another 8 bytes before them.
    let mut table = [Cell::default(); 64];
    table[..cells.len()].copy_from_slice(cells);
    while br.pos >= 8 && count + 8 < 256 {
        br.reload();
        let mut bits = br.left_aligned();
        let mut taken = 0;
        let some: &mut [u8; 8] = (&mut weights[count..count + 8]).try_into().expect("eight weights");
        for two in some.as_chunks_mut::<2>().0 {
            for (state, weight) in [&mut s1, &mut s2].into_iter().zip(two) {
                let c = table[*state & 63];
                *weight = c.symbol;
                let nb = u32::from(c.nb);
                *state = usize::from(c.base) + (bits >> 1 >> ((63 - nb) & 63)) as usize;
                bits <<= nb & 63;
                taken += nb;
            }
        }
        br.consume(taken);
        count += 8;
    }
    // Each state emits its symbol and steps. When a step reads past the start
    // of the stream, the other state emits its last symbol and decoding ends.
    loop {
        for turn in 0..2 {
            let (state, other) = if turn == 0 { (&mut s1, s2) } else { (&mut s2, s1) };
            if count >= 255 {
                return Err(Error::Corrupt("too many Huffman weights"));
            }
            let c = cells[*state];
            weights[count] = c.symbol;
            count += 1;
            if br.consumed >= 48 {
                br.reload();
            }
            *state = (usize::from(c.base) + br.read(u32::from(c.nb)) as usize) & mask;
            if br.bits_left() < 0 {
                if count >= 255 {
                    return Err(Error::Corrupt("too many Huffman weights"));
                }
                weights[count] = cells[other].symbol;
                return Ok((count + 1, 1 + len));
            }
        }
    }
}

/// The entries of a two-symbol table that hold two symbols, from the count of
/// codes of each length (`lens[l]` codes of `l` bits).
///
/// Codes of at most `k` bits cover `Σ lens[l] 2^(k - l)` of the `2^k`
/// patterns of `k` bits. An entry holds two symbols when the code after its
/// first, of `l1` bits, is at most `PEEK - l1` bits, so the count is
/// `Σ lens[l1] 2^(PEEK - l1)` times that share at `k = PEEK - l1`. That is
/// what [`build_pairs`] counts, without building the table.
fn pair_share(lens: &[u32; 13]) -> usize {
    let mut doubles = 0u64;
    for l1 in 1..=PEEK as usize {
        let k = PEEK as usize - l1;
        let covered: u64 = (1..=k).map(|l| u64::from(lens[l]) << (k - l)).sum();
        doubles += u64::from(lens[l1]) * covered;
    }
    doubles as usize
}

impl Huffman {
    /// Find the length of every symbol's code and the symbols' order from the
    /// weights of all but the last, whose weight completes the total to a
    /// power of two.
    fn arrange(&mut self, count: usize) -> Result<(), Error> {
        let weights = &self.weights[..count];
        // Ten bits a weight count the symbols of all sixteen a nibble can hold.
        let count_of = |weights: &[u8]| {
            let mut counts = [0u64; 3];
            for &w in weights {
                let [a, b, c] = COUNT[usize::from(w & 15)];
                counts[0] += a;
                counts[1] += b;
                counts[2] += c;
            }
            core::array::from_fn(|w| (counts[w / 6] >> (10 * (w % 6)) & 1023) as u32)
        };
        let half = count / 2;
        let first: [u32; 13] = count_of(&weights[..half]);
        let second: [u32; 13] = count_of(&weights[half..]);
        if weights.iter().fold(0, |most, &w| w.max(most)) > PEEK as u8 {
            return Err(Error::Corrupt("Huffman weight over 11"));
        }
        let mut slots: [u32; 13] = core::array::from_fn(|w| first[w] + second[w]);
        let total: u32 = (1..=PEEK as usize).map(|w| slots[w] << (w - 1)).sum();
        if total == 0 {
            return Err(Error::Corrupt("Huffman tree with no weights"));
        }
        let deepest = 32 - total.leading_zeros();
        if deepest > PEEK {
            return Err(Error::Corrupt("Huffman tree deeper than 11 bits"));
        }
        let rest = (1u32 << deepest) - total;
        if !rest.is_power_of_two() {
            return Err(Error::Corrupt("Huffman weights do not complete a tree"));
        }
        let last = rest.trailing_zeros() as u8 + 1;
        slots[usize::from(last)] += 1;
        self.weights[count] = last;
        let weights = &self.weights[..=count];
        // From the lowest weight up, in natural order within a weight. Both
        // halves are placed at once, the second's after as many as the first
        // has of the weight: neighbours often share one, and the place of a
        // symbol waits for that of the one before it.
        let mut places = [[0u8; 2]; 16];
        let mut start = 0;
        for (place, (&n, &ahead)) in places.iter_mut().zip(slots.iter().zip(&first)) {
            *place = [start as u8, (start + ahead) as u8];
            start += n;
        }
        let order = &mut self.order;
        let mut put = |symbol: usize, part: usize| {
            let at = &mut places[usize::from(weights[symbol] & 15)][part];
            order[usize::from(*at)] = symbol as u8;
            *at = at.wrapping_add(1);
        };
        for i in 0..half {
            put(i, 0);
            put(half + i, 1);
        }
        for i in 2 * half..weights.len() {
            put(i, 1);
        }
        self.symbols = slots[0] as usize..weights.len();
        // A weight of 0 is a symbol the tree does not have, whose length
        // nothing reads.
        for (len, &w) in self.code_len.iter_mut().zip(weights) {
            *len = deepest as u8 + 1 - w;
        }
        self.lens = [0; 13];
        let of_weight = &slots[1..=deepest as usize];
        for (len, &n) in self.lens[1..=deepest as usize].iter_mut().rev().zip(of_weight) {
            *len = n;
        }
        // Shorter than the tree is deep if no symbol has a weight of 1.
        self.longest = (1..=deepest).rev().find(|&l| self.lens[l as usize] != 0).unwrap_or(deepest);
        Ok(())
    }
}

/// Write `e` to `run` entries of `pair` from `at` on, and where there is room
/// to more, up to a multiple of 8: the next run starts after them.
#[inline(always)]
fn put(pair: &mut [[u8; 4]; TABLE], at: usize, run: usize, e: u32) {
    if at + 8 > TABLE {
        for slot in &mut pair[at..at + run] {
            *slot = e.to_le_bytes();
        }
        return;
    }
    let mut k = at;
    loop {
        for slot in &mut pair[k..k + 8] {
            *slot = e.to_le_bytes();
        }
        k += 8;
        if k >= at + run {
            break;
        }
    }
}

/// [`put`] of the one-symbol table, up to a multiple of 16.
#[inline(always)]
fn put_one(table: &mut [u16; TABLE], at: usize, run: usize, e: u16) {
    if at + 16 > TABLE {
        table[at..at + run].fill(e);
        return;
    }
    let mut k = at;
    loop {
        table[k..k + 16].copy_from_slice(&[e; 16]);
        k += 16;
        if k >= at + run {
            break;
        }
    }
}

/// The one-symbol table, from the symbols in the order of their codes, which
/// is that of their entries, longest code first.
#[inline(never)]
fn build_table(symbols: &[u8], code_len: &[u8; 256], table: &mut [u16; TABLE]) {
    let mut at = 0;
    for &s in symbols {
        let len = code_len[usize::from(s)];
        let run = TABLE >> (len & 15);
        put_one(table, at, run, u16::from(s) << 8 | u16::from(len));
        at += run;
    }
}

/// One of a weight in the three words that count them, ten bits each.
const COUNT: [[u64; 3]; 16] = {
    let mut t = [[0; 3]; 16];
    let mut w = 0;
    while w < 16 {
        t[w][w / 6] = 1 << (10 * (w % 6));
        w += 1;
    }
    t
};

/// The entries of [`TABLE`] that must hold two symbols for the two-symbol
/// table to decode a stream faster than the one-symbol table. A two-symbol
/// lookup costs more than a one-symbol one, and noisy 8-bit samples, whose
/// codes are long, measured slower through it.
const PAIRS_PAY: usize = TABLE / 2;

/// Where a two-symbol entry has its first symbol and its second. On x86-64
/// the first is on top, for a byte swap to bring the two down in the order
/// they are stored: a rotate would take one of the two ports that the lanes'
/// shifts need.
const FIRST: u32 = if cfg!(target_arch = "x86_64") { 24 } else { 8 };
const SECOND: u32 = 16;
/// Where it has their count. Elsewhere that is on top, for one instruction to
/// shift it down and add it.
const HOLDS: u32 = if cfg!(target_arch = "x86_64") { 8 } else { 30 };

/// How many symbols an entry holds.
#[inline(always)]
pub(crate) fn holds(e: u32) -> usize {
    (e >> HOLDS & 3) as usize
}

/// The two symbols of an entry, in order.
#[inline(always)]
pub(crate) fn symbols(e: u32) -> [u8; 2] {
    let e = if cfg!(target_arch = "x86_64") { e.swap_bytes() } else { e >> 8 };
    (e as u16).to_le_bytes()
}

/// Every other entry of `from` with `to` added, `N` of them.
#[inline(never)]
fn thin<const N: usize>(run: &mut [[u8; 4]], from: &[[u8; 4]], to: u32) {
    let Some(run) = run.first_chunk_mut::<N>() else { return };
    let Some(from) = from.as_chunks::<2>().0.first_chunk::<N>() else { return };
    for (slot, e) in run.iter_mut().zip(from) {
        *slot = u32::from_le_bytes(e[0]).wrapping_add(to).to_le_bytes();
    }
}

/// The entries of further first symbols, `N` to each, from the `run` of the
/// one whose place in an entry holds `first`.
#[inline(never)]
fn repeat<const N: usize>(run: &[[u8; 4]], more: &mut [[u8; 4]], first: u32, symbols: &[u8]) {
    let Some(run) = run.first_chunk::<N>() else { return };
    for (next, &s) in more.as_chunks_mut::<N>().0.iter_mut().zip(symbols) {
        let to = (u32::from(s) << FIRST).wrapping_sub(first);
        for (slot, from) in next.iter_mut().zip(run) {
            *slot = u32::from_le_bytes(*from).wrapping_add(to).to_le_bytes();
        }
    }
}

/// The two-symbol table, from the `symbols` in the order of their codes. After
/// a first code of `l` bits the peeked pattern holds `PEEK - l` known bits of
/// the next code, which is the next symbol whenever its code is no longer than
/// that.
///
/// First symbols of one length share everything but the symbol, and their
/// entries lie one after another, so all their runs follow from the first of
/// them. That one follows from a run of a shorter length, whose every other
/// entry has the same second symbol.
#[inline(never)]
fn build_pairs(symbols: &[u8], code_len: &[u8; 256], lens: &[u32; 13], pair: &mut [[u8; 4]; TABLE]) {
    let least = (1..PEEK).find(|&l| lens[l as usize] != 0).unwrap_or(PEEK);
    // Longest codes come first, and those too long for the shortest code to
    // follow them within a lookup leave one symbol to an entry.
    let many = |from: u32, to: u32| (from..=to).map(|l| lens[l as usize] as usize).sum::<usize>().min(symbols.len());
    let covered =
        |from: u32| (from..=PEEK).map(|l| (lens[l as usize] as usize) << (PEEK - l)).sum::<usize>().min(TABLE);
    let singles = many(PEEK - least + 1, PEEK);
    let mut at = 0;
    for &s in &symbols[..singles] {
        let len = code_len[usize::from(s)];
        let run = TABLE >> (len & 15);
        put(pair, at, run, u32::from(s) << FIRST | 1 << HOLDS | u32::from(len));
        at += run;
    }
    let (mut end, mut last, mut to) = (TABLE, 0, symbols.len());
    for l in least..=PEEK - least {
        let count = lens[l as usize] as usize;
        if count == 0 {
            continue;
        }
        let n = TABLE >> l;
        let start = end - (count * n).min(end);
        let firsts = &symbols[to - count.min(to)..to];
        to -= firsts.len();
        let first = u32::from(firsts[0]) << FIRST;
        let single = covered(PEEK - l + 1) >> l;
        if last == 0 {
            let mut at = start + single;
            for &s in &symbols[symbols.len() - many(least, PEEK - l)..] {
                let both = l + u32::from(code_len[usize::from(s)]);
                let run = TABLE >> (both & 15);
                put(pair, at, run, u32::from(s) << SECOND | first | 2 << HOLDS | both);
                at += run;
            }
        } else {
            let (below, above) = pair.split_at_mut(end);
            let by = l - last;
            let to = first.wrapping_sub(u32::from_le_bytes(above[0]) & 0xFF << FIRST).wrapping_add(by);
            let run = &mut below[start..][..n];
            if by == 1 {
                match l {
                    2 => thin::<512>(run, above, to),
                    3 => thin::<256>(run, above, to),
                    4 => thin::<128>(run, above, to),
                    5 => thin::<64>(run, above, to),
                    6 => thin::<32>(run, above, to),
                    7 => thin::<16>(run, above, to),
                    8 => thin::<8>(run, above, to),
                    9 => thin::<4>(run, above, to),
                    _ => thin::<2>(run, above, to),
                }
            } else {
                for (slot, e) in run.iter_mut().zip(above.iter().step_by(1 << by)) {
                    *slot = u32::from_le_bytes(*e).wrapping_add(to).to_le_bytes();
                }
            }
        }
        let (run, more) = pair[start..end].split_at_mut(n);
        run[..single.min(n)].fill((first | 1 << HOLDS | l).to_le_bytes());
        let firsts = &firsts[1..];
        match l {
            1 => repeat::<1024>(run, more, first, firsts),
            2 => repeat::<512>(run, more, first, firsts),
            3 => repeat::<256>(run, more, first, firsts),
            4 => repeat::<128>(run, more, first, firsts),
            5 => repeat::<64>(run, more, first, firsts),
            6 => repeat::<32>(run, more, first, firsts),
            7 => repeat::<16>(run, more, first, firsts),
            8 => repeat::<8>(run, more, first, firsts),
            9 => repeat::<4>(run, more, first, firsts),
            _ => repeat::<2>(run, more, first, firsts),
        }
        (end, last) = (start, l);
    }
}

/// One stream into `out`, which is exactly the stream's symbol count.
pub(crate) fn decode_1(huf: &mut Huffman, stream: &[u8], out: &mut [u8]) -> Result<(), Error> {
    let mut pad = [0u8; 8];
    let mut s = Backward::new(stream, &mut pad)?;
    let mut done = 0;
    if huf.use_pairs(out.len()) {
        let src = s.src();
        let mut lane = Lane::of(&s, 0);
        loop {
            let rounds = (lane.pos / 7).min((out.len() - done) / (2 * PER_RELOAD));
            if rounds == 0 {
                break;
            }
            for _ in 0..rounds {
                for _ in 0..PER_RELOAD {
                    lane.pair(&huf.pair, out, &mut done);
                }
                lane.reload(src);
            }
        }
        lane.put_back(&mut s, 0);
        huf.need_table();
    }
    done += decode_fast(&huf.table, &mut s, &mut out[done..]);
    decode_tail(&huf.table, &mut s, &mut out[done..])?;
    finish(&s)
}

/// A stream in the rounds. The container's unused bits sit at the top of
/// `bits`, so a lookup is one shift and a step another, with the bits `used`
/// of the word at `pos` counted beside them for the next reload. The count
/// stays off the chain from one lookup to the next, which is the loop's
/// bound.
#[derive(Clone, Copy)]
struct Lane {
    bits: u64,
    used: u32,
    pos: usize,
}

impl Lane {
    /// The lane of `s`, a stream that starts `start` bytes into the bytes the
    /// lane reads.
    fn of(s: &Backward<'_>, start: usize) -> Lane {
        Lane { bits: s.left_aligned(), used: s.consumed, pos: start + s.pos }
    }

    fn put_back(self, s: &mut Backward<'_>, start: usize) {
        s.seek(self.pos - start, self.used);
    }

    /// One symbol. Needs `used <= 53`, so the 11-bit lookup stays in the
    /// word.
    #[inline(always)]
    fn symbol(&mut self, table: &[u16; TABLE]) -> u8 {
        let e = table[(self.bits >> (64 - PEEK)) as usize];
        // The length is the low byte, at most 11, so masking to the shift
        // range keeps it whole.
        self.bits <<= e & 63;
        self.used += u32::from(e & 63);
        (e >> 8) as u8
    }

    /// One or two symbols into `out` at `*at`, which has two bytes free,
    /// moving `*at` past them. Needs `used <= 53`.
    #[inline(always)]
    fn pair(&mut self, table: &[[u8; 4]; TABLE], out: &mut [u8], at: &mut usize) {
        let e = u32::from_le_bytes(table[(self.bits >> (64 - PEEK)) as usize]);
        out[*at..*at + 2].copy_from_slice(&symbols(e));
        let len = e & 63;
        self.bits <<= len;
        self.used += len;
        *at += holds(e);
    }

    /// Move back over the whole bytes used; needs `pos >= used / 8`.
    #[inline(always)]
    fn reload(&mut self, src: &[u8]) {
        self.pos -= (self.used >> 3) as usize;
        self.used &= 7;
        self.bits = crate::bits::le64(src, self.pos) << self.used;
    }

    /// [`Lane::reload`] without a slice bounds check.
    ///
    /// # Safety
    ///
    /// `self.pos - (self.used >> 3)` must be at most `src_len - 8`.
    #[cfg(not(target_arch = "x86_64"))]
    #[allow(unsafe_code)]
    #[inline(always)]
    unsafe fn reload_unchecked(&mut self, src: *const u8) {
        self.pos -= (self.used >> 3) as usize;
        self.used &= 7;
        // SAFETY: caller guarantees `self.pos + 8 <= src_len`.
        self.bits = unsafe { crate::bits::le64_unchecked(src.add(self.pos)) } << self.used;
    }
}

/// Four streams into the four segments of `out`. The streams lie one after
/// another in `data`, the first three `lens` bytes long, which the caller has
/// checked fit. The first three segments take `(len + 3) / 4` symbols and the
/// last the rest.
pub(crate) fn decode_4(huf: &mut Huffman, data: &[u8], lens: [usize; 3], out: &mut [u8]) -> Result<(), Error> {
    let use_pairs = huf.use_pairs(out.len());
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    if std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("bmi2") {
        // SAFETY: the CPU has BMI1 and BMI2, checked above.
        #[allow(unsafe_code)]
        return unsafe { decode_4_bmi(huf, use_pairs, data, lens, out) };
    }
    decode_4_body::<false>(huf, use_pairs, data, lens, out)
}

/// [`decode_4`] compiled for BMI1 and BMI2, whose shifts take their count
/// from any register and leave the flags alone, as the rounds want.
///
/// # Safety
///
/// The CPU must support BMI1 and BMI2.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "bmi1,bmi2")]
#[allow(unsafe_code)]
unsafe fn decode_4_bmi(
    huf: &Huffman,
    use_pairs: bool,
    data: &[u8],
    lens: [usize; 3],
    out: &mut [u8],
) -> Result<(), Error> {
    decode_4_body::<true>(huf, use_pairs, data, lens, out)
}

#[inline(always)]
fn decode_4_body<const KERNEL: bool>(
    huf: &Huffman,
    use_pairs: bool,
    data: &[u8],
    lens: [usize; 3],
    out: &mut [u8],
) -> Result<(), Error> {
    if out.len() < 6 {
        return Err(Error::Corrupt("four literal streams need six literals"));
    }
    let [a, b, c] = lens;
    let starts = [0, a, a + b, a + b + c];
    let seg = out.len().div_ceil(4);
    let (o0, rest) = out.split_at_mut(seg);
    let (o1, rest) = rest.split_at_mut(seg);
    let (o2, o3) = rest.split_at_mut(seg);
    let mut o = [o0, o1, o2, o3];
    let mut pads = [[0u8; 8]; 4];
    let [p0, p1, p2, p3] = &mut pads;
    let mut s = [
        Backward::new(&data[..a], p0)?,
        Backward::new(&data[a..a + b], p1)?,
        Backward::new(&data[a + b..a + b + c], p2)?,
        Backward::new(&data[a + b + c..], p3)?,
    ];
    // Long segments go to the eight-lane legs first, and what they leave to
    // the four-lane rounds and the tails.
    let led = if crate::relay::pays(o[3].len(), use_pairs) {
        crate::relay::run::<KERNEL>(huf, use_pairs, &mut s, &mut o)
    } else {
        [0; 4]
    };
    let [o0, o1, o2, o3] = o;
    let mut o = [&mut o0[led[0]..], &mut o1[led[1]..], &mut o2[led[2]..], &mut o3[led[3]..]];
    let done = if use_pairs {
        pairs_4::<KERNEL>(&huf.pair, data, starts, &mut s, &mut o)
    } else {
        rounds_4(&huf.table, data, starts, &mut s, &mut o)
    };
    let [o0, o1, o2, o3] = o;
    let rest = [&mut o0[done[0]..], &mut o1[done[1]..], &mut o2[done[2]..], &mut o3[done[3]..]];
    crate::close::close::<KERNEL>(
        huf,
        use_pairs,
        [&data[..a], &data[a..a + b], &data[a + b..a + b + c], &data[a + b + c..]],
        &s,
        rest,
    )
}

/// Whole rounds of five symbols from each of the four streams, returning the
/// symbols each stream wrote. Symbol-major, so the four lookups of a step are
/// independent, while every stream has a round's input and every segment a
/// round's room (after the eight-lane legs the last segment need not be the
/// shortest); the input bound is retaken after each batch,
/// as in `decode_fast`. The rounds run on lanes that nothing else borrows, so
/// they stay in registers.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn rounds_4(table: &[u16; TABLE], data: &[u8], starts: [usize; 4], s: &mut [Backward<'_>; 4], o: &mut [&mut [u8]; 4]) -> [usize; 4] {
    // A stream too short for a round, which may be one padded to a word,
    // leaves every stream to the one-symbol tails, untouched.
    if s.iter().any(|s| s.pos < 7) {
        return [0; 4];
    }
    let [o0, o1, o2, o3] = o;
    let mut n = 0;
    let mut r = [0, 1, 2, 3].map(|k| Lane::of(&s[k], starts[k]));
    let [r0, r1, r2, r3] = &mut r;
    let src_ptr = data.as_ptr();
    assert!(r0.pos + 8 <= data.len() && r1.pos + 8 <= data.len() && r2.pos + 8 <= data.len() && r3.pos + 8 <= data.len());
    loop {
        let input = (r0.pos - starts[0]).min(r1.pos - starts[1]).min(r2.pos - starts[2]).min(r3.pos - starts[3]) / 7;
        let rounds = input.min((o0.len().min(o1.len()).min(o2.len()).min(o3.len()) - n) / PER_RELOAD);
        if rounds < 8 {
            break;
        }
        let end = n + rounds * PER_RELOAD;
        let chunks = o0[n..end]
            .as_chunks_mut::<PER_RELOAD>()
            .0
            .iter_mut()
            .zip(o1[n..end].as_chunks_mut::<PER_RELOAD>().0)
            .zip(o2[n..end].as_chunks_mut::<PER_RELOAD>().0)
            .zip(o3[n..end].as_chunks_mut::<PER_RELOAD>().0);
        for (((d0, d1), d2), d3) in chunks {
            for k in 0..PER_RELOAD {
                d0[k] = r0.symbol(table);
                d1[k] = r1.symbol(table);
                d2[k] = r2.symbol(table);
                d3[k] = r3.symbol(table);
            }
            // SAFETY: each lane started with `pos + 8 <= data.len()` and at
            // least `7 * rounds` bytes above `starts[k]`, and each round moves
            // `pos` back by at most 7 bytes.
            #[allow(unsafe_code)]
            unsafe {
                r0.reload_unchecked(src_ptr);
                r1.reload_unchecked(src_ptr);
                r2.reload_unchecked(src_ptr);
                r3.reload_unchecked(src_ptr);
            }
        }
        n = end;
    }
    for k in 0..4 {
        r[k].put_back(&mut s[k], starts[k]);
    }
    [n; 4]
}

/// [`rounds_4`] for x86-64, whose 16 registers cannot hold four lanes, so
/// each stream keeps only its bits and a pointer into its bytes. The bits sit
/// above a marker bit, whose trailing zeros count the bits used since the
/// last load, and the reads go through the pointers unchecked, since the
/// rounds' input bound is what keeps them in the streams.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn rounds_4(table: &[u16; TABLE], data: &[u8], starts: [usize; 4], s: &mut [Backward<'_>; 4], o: &mut [&mut [u8]; 4]) -> [usize; 4] {
    // A stream too short for a round, which may be one padded to a word,
    // leaves every stream to the one-symbol tails, untouched.
    if s.iter().any(|s| s.pos < 7) {
        return [0; 4];
    }
    let [o0, o1, o2, o3] = o;
    let mut n = 0;
    let (mut b0, mut b1, mut b2, mut b3) = (marked(&s[0]), marked(&s[1]), marked(&s[2]), marked(&s[3]));
    let mut at = [0, 1, 2, 3].map(|k| starts[k] + s[k].pos);
    loop {
        let input = (0..4).map(|k| at[k] - starts[k]).min().unwrap_or(0) / 7;
        let rounds = input.min((o0.len().min(o1.len()).min(o2.len()).min(o3.len()) - n) / PER_RELOAD);
        if rounds < 8 {
            break;
        }
        let end = n + rounds * PER_RELOAD;
        let chunks = o0[n..end]
            .as_chunks_mut::<PER_RELOAD>()
            .0
            .iter_mut()
            .zip(o1[n..end].as_chunks_mut::<PER_RELOAD>().0)
            .zip(o2[n..end].as_chunks_mut::<PER_RELOAD>().0)
            .zip(o3[n..end].as_chunks_mut::<PER_RELOAD>().0);
        let [mut i0, mut i1, mut i2, mut i3] = at.map(|a| word_at(data, a));
        for (((d0, d1), d2), d3) in chunks {
            for k in 0..PER_RELOAD {
                d0[k] = marked_symbol(table, &mut b0);
                d1[k] = marked_symbol(table, &mut b1);
                d2[k] = marked_symbol(table, &mut b2);
                d3[k] = marked_symbol(table, &mut b3);
            }
            // SAFETY: each stream had the input for `rounds` rounds when the
            // batch began, at least 7 bytes a round past its start, and a
            // round moves its pointer back at most 7 bytes; so every word
            // read starts at or after the stream's start, and at or before
            // the word the batch began on.
            #[allow(unsafe_code)]
            unsafe {
                marked_reload(&mut i0, &mut b0);
                marked_reload(&mut i1, &mut b1);
                marked_reload(&mut i2, &mut b2);
                marked_reload(&mut i3, &mut b3);
            }
        }
        for (a, i) in at.iter_mut().zip([i0, i1, i2, i3]) {
            *a = i as usize - data.as_ptr() as usize;
        }
        n = end;
    }
    for (k, b) in [b0, b1, b2, b3].into_iter().enumerate() {
        s[k].seek(at[k] - starts[k], b.trailing_zeros());
    }
    [n; 4]
}

/// [`rounds_4`] through the two-symbol table. Each stream advances by what
/// its lookups decode, so the streams keep their own positions, and a round
/// runs while every stream has the input for one and room for ten symbols.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn pairs_4<const KERNEL: bool>(
    table: &[[u8; 4]; TABLE],
    data: &[u8],
    starts: [usize; 4],
    s: &mut [Backward<'_>; 4],
    o: &mut [&mut [u8]; 4],
) -> [usize; 4] {
    // A stream too short for a round, which may be one padded to a word,
    // leaves every stream to the one-symbol tails, untouched.
    if s.iter().any(|s| s.pos < 7) {
        return [0; 4];
    }
    let [o0, o1, o2, o3] = o;
    let (mut n0, mut n1, mut n2, mut n3) = (0usize, 0usize, 0usize, 0usize);
    let mut r = [0, 1, 2, 3].map(|k| Lane::of(&s[k], starts[k]));
    let [r0, r1, r2, r3] = &mut r;
    let src_ptr = data.as_ptr();
    assert!(r0.pos + 8 <= data.len() && r1.pos + 8 <= data.len() && r2.pos + 8 <= data.len() && r3.pos + 8 <= data.len());
    loop {
        let input = (r0.pos - starts[0]).min(r1.pos - starts[1]).min(r2.pos - starts[2]).min(r3.pos - starts[3]) / 7;
        let room = (o0.len() - n0).min(o1.len() - n1).min(o2.len() - n2).min(o3.len() - n3) / (2 * PER_RELOAD);
        let rounds = input.min(room);
        if rounds < 8 {
            break;
        }
        for _ in 0..rounds {
            for _ in 0..PER_RELOAD {
                r0.pair(table, o0, &mut n0);
                r1.pair(table, o1, &mut n1);
                r2.pair(table, o2, &mut n2);
                r3.pair(table, o3, &mut n3);
            }
            // SAFETY: each lane started with `pos + 8 <= data.len()` and at
            // least `7 * rounds` bytes above `starts[k]`, and each round moves
            // `pos` back by at most 7 bytes.
            #[allow(unsafe_code)]
            unsafe {
                r0.reload_unchecked(src_ptr);
                r1.reload_unchecked(src_ptr);
                r2.reload_unchecked(src_ptr);
                r3.reload_unchecked(src_ptr);
            }
        }
    }
    for k in 0..4 {
        r[k].put_back(&mut s[k], starts[k]);
    }
    [n0, n1, n2, n3]
}

/// [`pairs_4`] for x86-64, on marked bits and pointers as [`rounds_4`]
/// there. The output moves through a pointer per segment too, since four
/// slices and their positions on top of the streams spilled out of the 16
/// registers, and each pair's bound is the batch's room check.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn pairs_4<const KERNEL: bool>(
    table: &[[u8; 4]; TABLE],
    data: &[u8],
    starts: [usize; 4],
    s: &mut [Backward<'_>; 4],
    o: &mut [&mut [u8]; 4],
) -> [usize; 4] {
    // A stream too short for a round, which may be one padded to a word,
    // leaves every stream to the one-symbol tails, untouched.
    if s.iter().any(|s| s.pos < 7) {
        return [0; 4];
    }
    let len = [0, 1, 2, 3].map(|k| o[k].len());
    let base = [0, 1, 2, 3].map(|k| o[k].as_mut_ptr());
    let [mut p0, mut p1, mut p2, mut p3] = base;
    let (mut b0, mut b1, mut b2, mut b3) = (marked(&s[0]), marked(&s[1]), marked(&s[2]), marked(&s[3]));
    let mut at = [0, 1, 2, 3].map(|k| starts[k] + s[k].pos);
    let written = |p: [*mut u8; 4]| [0, 1, 2, 3].map(|k| p[k].addr() - base[k].addr());
    loop {
        let input = (0..4).map(|k| at[k] - starts[k]).min().unwrap_or(0) / 7;
        let n = written([p0, p1, p2, p3]);
        let room = (0..4).map(|k| len[k] - n[k]).min().unwrap_or(0) / (3 * PER_RELOAD);
        let rounds = input.min(room);
        if rounds < 8 {
            break;
        }
        let [mut i0, mut i1, mut i2, mut i3] = at.map(|a| word_at(data, a));
        #[cfg(not(petunia_force_scalar))]
        if KERNEL {
            let mut c =
                crate::lanes::Two { bits: [b0, b1, b2, b3], to: [p0, p1, p2, p3], at: [i0, i1, i2, i3], table, rounds };
            // SAFETY: `KERNEL` says that the CPU has the features. Every word
            // is at least `7 * rounds` bytes into its stream and has at most 8
            // bits used, and every segment has room for `15 * rounds` bytes.
            #[allow(unsafe_code)]
            unsafe {
                crate::lanes::two(&mut c);
            }
            [b0, b1, b2, b3] = c.bits;
            [p0, p1, p2, p3] = c.to;
            at = c.at.map(|i| i as usize - data.as_ptr() as usize);
            continue;
        }
        for _ in 0..rounds {
            // SAFETY: a lookup writes two bytes at its segment's pointer and
            // moves it on at most three, so a round moves each pointer at
            // most `3 * PER_RELOAD` and writes no further; every segment had
            // room for `rounds` rounds when the batch began. The reloads are
            // as in `rounds_4`.
            #[allow(unsafe_code)]
            unsafe {
                for _ in 0..PER_RELOAD {
                    marked_pair(table, &mut b0, &mut p0);
                    marked_pair(table, &mut b1, &mut p1);
                    marked_pair(table, &mut b2, &mut p2);
                    marked_pair(table, &mut b3, &mut p3);
                }
                marked_reload(&mut i0, &mut b0);
                marked_reload(&mut i1, &mut b1);
                marked_reload(&mut i2, &mut b2);
                marked_reload(&mut i3, &mut b3);
            }
        }
        for (a, i) in at.iter_mut().zip([i0, i1, i2, i3]) {
            *a = i as usize - data.as_ptr() as usize;
        }
    }
    for (k, b) in [b0, b1, b2, b3].into_iter().enumerate() {
        s[k].seek(at[k] - starts[k], b.trailing_zeros());
    }
    written([p0, p1, p2, p3])
}

/// The container's unused bits moved to the top, above a marker bit at the
/// count of bits used. Needs `consumed < 64`.
#[cfg(target_arch = "x86_64")]
fn marked(s: &Backward<'_>) -> u64 {
    s.left_aligned() | 1 << s.consumed
}

/// One symbol from marked bits. Needs at most 53 bits used since the load.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn marked_symbol(table: &[u16; TABLE], bits: &mut u64) -> u8 {
    let e = table[(*bits >> (64 - PEEK)) as usize];
    *bits <<= e & 63;
    (e >> 8) as u8
}

/// One or two symbols from marked bits, as [`Lane::pair`], written at `op`,
/// which moves past them. The entry is loaded as one word. Its fields loaded
/// as bytes each needed a register of their own, and with four streams'
/// state in the 16 that spilled the streams' bits. The step is the count
/// masked to two bits, one shift; one plus the count's high bit took a bit
/// test and an add with carry, and on Intel cores before Ice Lake shifts,
/// bit tests and adds with carry share two ports, which bound this loop.
///
/// # Safety
///
/// The two bytes at `op` are writable.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn marked_pair(table: &[[u8; 4]; TABLE], bits: &mut u64, op: &mut *mut u8) {
    let e = u32::from_le_bytes(table[(*bits >> (64 - PEEK)) as usize]);
    // SAFETY: the caller's. An entry's count is 1 or 2, and masked to two
    // bits `op` moves at most 3 whatever the entry holds.
    unsafe {
        op.cast::<[u8; 2]>().write_unaligned(symbols(e));
        *op = op.add((e >> 8 & 3) as usize);
    }
    *bits <<= e & 63;
}

/// A pointer to the word at `data[at..]`, which must be in `data`, carrying
/// all of `data`, since the rounds move it back toward the stream's start.
#[cfg(target_arch = "x86_64")]
fn word_at(data: &[u8], at: usize) -> *const u8 {
    assert!(at + 8 <= data.len(), "the word is in the streams");
    data.as_ptr().wrapping_add(at)
}

/// Move marked bits back over the whole bytes used. At most 63 bits are
/// used, so the marker is still in the word, and the pointer moves back at
/// most 7 bytes. The word's lowest bit gives way to the marker; a round never
/// reaches it.
///
/// # Safety
///
/// The 8 bytes at the pointer, once moved back, are readable.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn marked_reload(ip: &mut *const u8, bits: &mut u64) {
    let used = bits.trailing_zeros();
    // SAFETY: the caller's.
    unsafe {
        *ip = ip.sub((used >> 3) as usize);
        *bits = (u64::from_le_bytes(ip.cast::<[u8; 8]>().read_unaligned()) | 1) << (used & 7);
    }
}

/// One symbol. Needs `consumed <= 53`, so the 11-bit peek stays in the
/// container.
#[inline(always)]
fn symbol(table: &[u16; TABLE], s: &mut Backward<'_>) -> u8 {
    let e = table[s.peek(PEEK) as usize];
    s.consume(u32::from(e as u8));
    (e >> 8) as u8
}

/// Whole rounds of one stream while its container can reload without a bounds
/// concern, returning the symbols written. A round moves the stream back at
/// most 7 bytes, so `pos / 7` rounds are always safe; most move less, so the
/// bound is retaken after each batch.
#[inline(always)]
fn decode_fast(table: &[u16; TABLE], s: &mut Backward<'_>, out: &mut [u8]) -> usize {
    let mut done = 0;
    loop {
        let rounds = (s.pos / 7).min((out.len() - done) / PER_RELOAD);
        if rounds == 0 {
            return done;
        }
        let n = rounds * PER_RELOAD;
        let src = s.src();
        let mut lane = Lane::of(s, 0);
        for chunk in out[done..done + n].as_chunks_mut::<PER_RELOAD>().0 {
            for o in chunk {
                *o = lane.symbol(table);
            }
            lane.reload(src);
        }
        lane.put_back(s, 0);
        done += n;
    }
}

/// The rest of one stream, a symbol at a time, reading zeros past its start.
fn decode_tail(table: &[u16; TABLE], s: &mut Backward<'_>, out: &mut [u8]) -> Result<(), Error> {
    for o in out {
        if s.consumed > 64 - PEEK {
            s.reload();
            if s.consumed >= 64 {
                return Err(Error::Corrupt("literal stream too short"));
            }
        }
        *o = symbol(table, s);
    }
    Ok(())
}

/// A stream must be used exactly, every bit and no more.
fn finish(s: &Backward<'_>) -> Result<(), Error> {
    if s.bits_left() != 0 {
        return Err(Error::Corrupt("literal stream not consumed exactly"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_that_end_within_their_first_states_are_refused() {
        // Every distribution of two bytes, and after it a stream of each count
        // of bits, all zeros, under the bit that marks its end.
        let (mut weights, mut cells) = ([0; 256], Vec::new());
        let mut tried = 0;
        for word in 0..=if cfg!(miri) { 300 } else { u16::MAX } {
            let bytes = word.to_le_bytes();
            let Ok((dist, 2)) = fse::read_distribution(&bytes, 6, 12) else { continue };
            for bits in 0..16 {
                let stream = &(1u32 << bits).to_le_bytes()[..bits / 8 + 1];
                let src = [&[2 + stream.len() as u8][..], &bytes, stream].concat();
                let got = read_weights(&src, &mut weights, &mut cells);
                if bits < 2 * dist.log as usize {
                    assert!(got.is_err(), "{word:#06x}, {bits} bits");
                    tried += 1;
                } else if let Err(e) = got {
                    assert!(!format!("{e:?}").contains("first states"), "{word:#06x}, {bits} bits");
                }
            }
        }
        assert!(tried > 0 || cfg!(miri));
    }

    /// The tree of `weights`, the last symbol's left out, with both tables.
    fn tree(weights: &[u8]) -> Result<Huffman, Error> {
        let mut huf = Huffman::new();
        huf.weights[..weights.len()].copy_from_slice(weights);
        huf.arrange(weights.len())?;
        huf.doubles = pair_share(&huf.lens);
        huf.pairs_pay = huf.doubles >= PAIRS_PAY;
        huf.need_table();
        let symbols = huf.order[huf.symbols.clone()].to_vec();
        build_pairs(&symbols, &huf.code_len, &huf.lens, &mut huf.pair);
        Ok(huf)
    }

    /// Check every entry of the two-symbol table against two lookups in the
    /// one-symbol table, and the count of those with two.
    fn check_pairs(huf: &Huffman) {
        let mut doubles = 0;
        for idx in 0..TABLE {
            let one = u32::from(huf.table[idx]);
            let l1 = one & 0xFF;
            let next = u32::from(huf.table[(idx << l1) & (TABLE - 1)]);
            let e = u32::from_le_bytes(huf.pair[idx]);
            let [first, second] = symbols(e).map(u32::from);
            assert_eq!(first, one >> 8, "first symbol at {idx:#b}");
            if l1 + (next & 0xFF) <= PEEK {
                assert_eq!((holds(e), second, e & 0xFF), (2, next >> 8, l1 + (next & 0xFF)), "at {idx:#b}");
                doubles += 1;
            } else {
                assert_eq!((holds(e), e & 0xFF), (1, l1), "at {idx:#b}");
            }
        }
        assert_eq!(huf.doubles, doubles);
    }

    #[test]
    fn spec_tree_and_stream() {
        // RFC 8878 section 4.2.1.3: weights 4, 3, 2, 0, 1 and a deduced 1 for
        // symbol 5 give codes 1, 01, 001, -, 0000, 0001 (table 25). The
        // example stream of section 4.2.2 was written with the two 4-bit codes
        // swapped, so under table 25 it reads "0154".
        let mut huf = tree(&[4, 3, 2, 0, 1]).unwrap();
        let table = &huf.table;
        let len_of = |s: u16| table.iter().find(|&&e| e >> 8 == s).map(|e| e & 0xFF);
        assert_eq!(len_of(0), Some(1));
        assert_eq!(len_of(1), Some(2));
        assert_eq!(len_of(2), Some(3));
        assert_eq!(len_of(3), None);
        assert_eq!(len_of(4), Some(4));
        assert_eq!(len_of(5), Some(4));
        let mut out = [0u8; 4];
        decode_1(&mut huf, &[0b0001_0000, 0b0000_1101], &mut out).unwrap();
        assert_eq!(out, [0, 1, 5, 4]);
        // One symbol too many runs past the stream.
        let mut out = [0u8; 5];
        assert!(decode_1(&mut huf, &[0b0001_0000, 0b0000_1101], &mut out).is_err());
    }

    #[test]
    fn pair_entries_hold_both_codes_where_they_fit() {
        // Codes 1, 01, 001, 0000, 0001 for symbols 0, 1, 2, 4, 5 (table 25).
        let huf = tree(&[4, 3, 2, 0, 1]).unwrap();
        assert!(huf.pairs_pay, "short codes pair often");
        check_pairs(&huf);
        // "1" then "01" at the top of the pattern: symbols 0 and 1, 3 bits.
        let e = u32::from_le_bytes(huf.pair[0b101 << (PEEK - 3)]);
        assert_eq!((symbols(e), e & 0xFF, holds(e)), ([0, 1], 3, 2));
    }

    #[test]
    fn both_tables_hold_the_canonical_codes_of_random_trees() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut tried = 0;
        for round in 0..if cfg!(miri) { 300 } else { 20_000 } {
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state >> 8
            };
            let n = 1 + (next() % if round % 2 == 0 { 60 } else { 255 }) as usize;
            let most = 1 + next() % 11;
            let weights: Vec<u8> = (0..n).map(|_| (next() % (most + 1)) as u8).collect();
            let Ok(huf) = tree(&weights) else { continue };
            // The format's order: from the lowest weight up, in natural order
            // within a weight, each symbol with as many entries as its weight
            // asks for.
            let depth = (1..=PEEK as u8).find(|&d| {
                let total: u32 = huf.weights[..=n].iter().filter(|&&w| w != 0).map(|&w| 1 << (w - 1)).sum();
                total == 1 << d
            });
            let depth = depth.expect("a complete tree");
            let mut entries = Vec::new();
            for w in 1..=PEEK as u8 {
                for (s, _) in huf.weights[..=n].iter().enumerate().filter(|&(_, &x)| x == w) {
                    let len = depth + 1 - w;
                    entries.extend(std::iter::repeat_n(u16::from(s as u8) << 8 | u16::from(len), TABLE >> len));
                }
            }
            assert_eq!(huf.table[..], entries, "weights {weights:?}");
            assert_eq!(huf.table[0] & 0xFF, huf.longest as u16, "the code of all zeros");
            check_pairs(&huf);
            tried += 1;
        }
        assert!(cfg!(miri) || tried > 500, "only {tried} weight sets made a tree");
    }

    #[test]
    fn incomplete_trees_are_refused() {
        // Total 1 + 2 = 3; the rest to 4 is 1, a power of two: fine.
        assert!(tree(&[1, 2]).is_ok());
        // Total 1 + 4 = 5; the rest to 8 is 3: not a tree.
        assert!(tree(&[1, 3]).is_err());
        assert!(tree(&[0, 0]).is_err());
        assert!(tree(&[12]).is_err());
    }

    #[test]
    fn direct_weights() {
        // Header 127 + 3 symbols, weights 2, 1, 1 in two bytes; the last
        // symbol's weight completes 2 + 1 + 1 = 4 to 8 with weight 3.
        let mut h = Huffman::new();
        assert_eq!(h.read_tree(&[130, 0x21, 0x10]).unwrap(), 3);
        h.need_table();
        let len_of = |s: u16| h.table.iter().find(|&&e| e >> 8 == s).map(|e| e & 0xFF);
        assert_eq!((len_of(0), len_of(1), len_of(2), len_of(3)), (Some(2), Some(3), Some(3), Some(1)));
    }
}
