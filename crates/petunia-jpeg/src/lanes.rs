// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Sequential blocks decoded from four places of a scan at once.
//!
//! Decoding one block after another waits on each code's length before it can
//! look up the next, and mispredicts where a block ends. Here four lanes take
//! turns, each a state machine over tables: a step looks up the next bits,
//! writes up to two coefficients into the lane's record, and picks the next
//! table and record without a branch. While one lane waits on a lookup, the
//! others work.
//!
//! The lanes start at restart intervals where those are short. In any other
//! stretch of a scan the first starts at a block and the rest at guessed bits.
//! A decode from a wrong bit falls into step with the true codes within some
//! tens or hundreds of bytes, so the lane before runs on until one of its
//! blocks ends where one of the next lane's does, at the same block of the MCU,
//! and the decode goes on with the next lane's blocks from there.
//!
//! A block is used only if it is an ordinary one that ends inside the data.
//! Anything else, which only damaged data and a few legal rarities hold, is
//! left to [`crate::unstuffed`], so both give the same pixels for any data.

#![allow(unsafe_code)]

use std::cell::RefCell;
use std::sync::Arc;

use crate::huffman::{HuffTable, LOOKAHEAD};
use crate::markers::UNZIGZAG;
use crate::unstuffed::{End, Interval, unstuff};

/// How many places decode at once. With fewer, a core waits; more would not
/// fit their state in its registers.
const LANES: usize = 4;
/// Steps each lane takes between two looks at how far it is.
const STEPS: usize = 16;
/// The most blocks a lane is asked for.
const BLOCKS: usize = 192;
/// Records per lane: a lane passes its last block by at most a round's steps.
const CAP: usize = BLOCKS + STEPS + 1;
/// Blocks aimed at per lane from guessed starts, at the most. Where dense and
/// empty blocks mix, fewer, so that a lane meets the next one's start before
/// its records are full.
const TARGET: usize = 128;
const LEAST_AIM: usize = 24;
/// How far, in bits, a lane runs on past the next one's guessed start to meet
/// it, at the most. A chroma-subsampled scan needs the most, where the block of
/// the MCU has to agree as well.
const OVERLAP: u64 = 8000;
/// Bits a block below which the ordinary path is as fast. It spends little on a
/// block of few symbols, where a lane's step costs the same whatever it finds.
const SPARSE: f32 = 70.;
/// Fewer blocks than this are not worth starting the lanes for.
const FEWEST: usize = 48;

/// Entries of a table, one per pattern of the next [`LOOKAHEAD`] bits.
const ENTRIES: usize = 1 << LOOKAHEAD;
/// Tables in a group: an AC table, and up to three for the AC and DC codes too
/// long for one lookup.
const GROUP: usize = 4;
/// Which of a component pair's tables is the DC table, after the group most
/// steps use and the one of [`DENSE`].
const DC: usize = 2 * GROUP;
/// The position from which a coefficient can be the block's last with the next
/// block's code behind it. A lookup of two codes there may take the second from
/// the next block. The blocks of a finely quantised image often reach the last
/// position, so its lanes look in a group of one code an entry from here on.
const DENSE: u32 = 48;
/// Bits a lookup takes of a code too long for it. The next lookup, in the
/// table its entry names, sees the rest.
const PREFIX: u32 = 6;
/// The most bits a step takes, so that two fit a 64-bit load that starts up to
/// 7 bits into its first byte.
const MOST_BITS: u32 = 28;

/// Where in a lane's state, and in an entry, the coefficient position starts.
/// Below it a state holds the bit position.
const PLACE: u32 = 53;
const BITS: u64 = (1 << PLACE) - 1;
/// What a state adds of an entry: its coefficient positions and its bits.
const ADDS: u64 = !BITS | 0xFF;
/// What the position moves back by between the two lookups of a long code, so
/// that the first writes nowhere.
const HALFWAY: i32 = 512;
/// How far an end of block moves, and a coefficient with an end of block
/// behind it on top of its own move, as in [`crate::huffman::EOB_MOVE`].
const EOB: i32 = 208;
const LAST: i32 = 128;
/// How far a pattern no code starts moves. From a DC code's position, 0, or an AC
/// code's, 1 to 63, it lands where [`Record::ordinary`] refuses the block.
const FAULT: i32 = 65;
/// The position after a block of only a DC coefficient.
const DC_ONLY: u64 = 209;

/// The natural index of each position from -512 on, or 64, a record's spare
/// slot, for one with no coefficient. A block's position is 1 after its DC
/// coefficient, and a last coefficient taken with its end of block is
/// [`LAST`] further.
static NATURAL: [u8; 1536] = {
    let mut t = [64u8; 1536];
    let mut k = 1;
    while k <= 64 {
        t[HALFWAY as usize + k] = UNZIGZAG[k - 1] as u8;
        t[HALFWAY as usize + k + LAST as usize] = UNZIGZAG[k - 1] as u8;
        k += 1;
    }
    t
};

/// One decoded block, and the tables the steps that decode it and the next
/// one read.
#[repr(C, align(16))]
pub(crate) struct Record {
    /// The coefficients in natural order as coded, the DC one a difference.
    pub(crate) c: [i16; 64],
    spare: [i16; 4],
    /// The DC table of the block after this one.
    next: *const u64,
    /// The AC table of this one.
    ac: *const u64,
    /// The state after the block: the bit it ends at and its last position.
    end: u64,
}

const _: () = {
    use std::mem::offset_of;
    assert!(size_of::<Record>() == 160 && offset_of!(Record, c) == 0 && offset_of!(Record, spare) == 128);
    assert!(offset_of!(Record, next) == 136 && offset_of!(Record, ac) == 144 && offset_of!(Record, end) == 152);
};

impl Record {
    /// Whether only the DC coefficient was coded.
    #[inline(always)]
    pub(crate) fn dc_only(&self) -> bool {
        self.end >> PLACE == DC_ONLY
    }

    /// Zero the coefficients, for the next block to use the record.
    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        self.c = [0; 64];
    }

    #[inline(always)]
    fn ends(&self) -> u64 {
        self.end & BITS
    }

    /// Whether the block is one the scalar decoder would end the same way: not
    /// one with an undefined code, a run past the last coefficient, or an end
    /// of block taken after the last coefficient, where the next block starts
    /// (see [`crate::unstuffed::block`]).
    #[inline(always)]
    fn ordinary(&self) -> bool {
        !matches!(self.end >> PLACE, 65..=128 | 192..=208)
    }
}

/// One entry: what a step does for a pattern of the next bits.
#[derive(Clone, Copy)]
struct Entry {
    /// Bits taken.
    total: u32,
    /// Bits up to the end of the last coefficient's magnitude.
    before: u32,
    /// Positions moved.
    moves: i32,
    /// Positions to the first of two coefficients, or past the block for none.
    first_moves: u32,
    first: i32,
    /// What the `before` bits as a number are off the last coefficient by.
    offset: i32,
    /// The table after this one's AC table to look in next, or 0.
    link: usize,
}

impl Entry {
    const FAULT: Entry = Entry { total: 1, before: 1, moves: FAULT, first_moves: 255, first: 0, offset: 0, link: 0 };

    /// Bits 0 to 7 hold `total`, 8 to 13 the shift that leaves the `before`
    /// bits, 14 and 15 `link`, so that they are its table's offset in bytes, 16
    /// to 23 `first_moves`, 24 to 31 `first`, 32 to 47 `offset`, and 53 on
    /// `moves`.
    fn pack(self) -> u64 {
        // [`round`] counts on these.
        assert!(self.total <= MOST_BITS && (1..=64).contains(&self.before) && self.link < GROUP);
        u64::from(self.total)
            | u64::from(64 - self.before) << 8
            | (self.link as u64) << 14
            | u64::from(self.first_moves) << 16
            | u64::from(self.first as u8) << 24
            | u64::from(self.offset as u16) << 32
            | (i64::from(self.moves) as u64) << PLACE
    }
}

/// A code found in known bits: its length, run and magnitude size.
enum Code {
    Is(u32, i32, u32),
    /// No code starts so.
    Undefined,
    /// The known bits end before the code, or before its magnitude's sign.
    Longer,
}

/// The code of `h` at bit `from` of the `len` bits `bits`.
fn code_at(h: &HuffTable, dc: bool, bits: u32, len: u32, from: u32) -> Code {
    match h.code(bits << (32 - len) << from >> 16) {
        Err(_) => Code::Undefined,
        Ok((n, symbol)) => {
            let (run, size) = if dc { (0, u32::from(symbol)) } else { (i32::from(symbol >> 4), u32::from(symbol & 15)) };
            if from + n + u32::from(size > 0) > len { Code::Longer } else { Code::Is(n, run, size) }
        }
    }
}

/// The lookups of one component's DC and AC tables.
struct Lookups {
    tables: Box<[u64]>,
    /// How many tables of a group are used.
    used: usize,
}

impl Lookups {
    /// `None` when the tables have more long codes than there is room for.
    fn new(dc: &HuffTable, ac: &HuffTable) -> Option<Lookups> {
        let mut t = vec![0u64; (DC + 1) * ENTRIES].into_boxed_slice();
        let mut links = 1;
        for is_dc in [false, true] {
            let base = if is_dc { DC * ENTRIES } else { 0 };
            let mut i = 0;
            while i < ENTRIES {
                if let Some((e, run)) = Self::entry(dc, ac, is_dc, i as u32, None, true) {
                    t[base + i..][..run].fill(e.pack());
                    i += run;
                    continue;
                }
                // Longer codes, all those with this prefix in one table.
                if links == GROUP {
                    return None;
                }
                let run = ENTRIES >> PREFIX;
                let prefix = (i / run) as u32;
                let mut j = 0;
                while j < ENTRIES {
                    let (e, run) = Self::entry(dc, ac, is_dc, j as u32, Some(prefix), false)?;
                    t[links * ENTRIES + j..][..run].fill(Entry { moves: e.moves + HALFWAY, ..e }.pack());
                    j += run;
                }
                let e = Entry { total: PREFIX, before: PREFIX, moves: -HALFWAY, first_moves: 255, first: 0, offset: -(prefix as i32), link: links };
                // The prefix's shorter codes keep their entries.
                let mut k = i;
                while k < (i / run + 1) * run {
                    match Self::entry(dc, ac, is_dc, k as u32, None, true) {
                        Some((e, run)) => {
                            t[base + k..][..run].fill(e.pack());
                            k += run;
                        }
                        None => {
                            t[base + k] = e.pack();
                            k += 1;
                        }
                    }
                }
                links += 1;
                i = k;
            }
        }
        Some(Lookups { tables: t, used: links })
    }

    /// Fill the group [`DENSE`] positions look in: the first group with one code
    /// an entry.
    fn add_dense(&mut self, dc: &HuffTable, ac: &HuffTable) {
        let (first, second) = self.tables.split_at_mut(GROUP * ENTRIES);
        second[..self.used * ENTRIES].copy_from_slice(&first[..self.used * ENTRIES]);
        let mut i = 0;
        while i < ENTRIES {
            i += Self::entry(dc, ac, false, i as u32, None, false).map_or(1, |(e, run)| {
                second[i..][..run].fill(e.pack());
                run
            });
        }
    }

    /// The entry of pattern `i`, its code starting there or, with a `prefix`,
    /// [`PREFIX`] bits before, with what follows it when `more`, and how many
    /// patterns from `i` on have the same, `i` being the first of them. `None`
    /// when the code needs more bits.
    fn entry(dc: &HuffTable, ac: &HuffTable, is_dc: bool, i: u32, prefix: Option<u32>, more: bool) -> Option<(Entry, usize)> {
        // Patterns alike in their first `bits` bits.
        let run = |bits: u32| ENTRIES >> bits.min(LOOKAHEAD);
        let (bits, skip) = prefix.map_or((i, 0), |p| (p << LOOKAHEAD | i, PREFIX));
        let (n, zeros, size) = match code_at(if is_dc { dc } else { ac }, is_dc, bits, LOOKAHEAD + skip, 0) {
            Code::Is(n, zeros, size) if size <= 11 => (n - skip, zeros, size),
            Code::Longer => return None,
            _ => return Some((Entry::FAULT, 1)),
        };
        // A magnitude of `size` bits at bit `at` of the pattern, whose first
        // bit says its sign: the bits before it are the pattern's, so they and
        // what a negative one is short of come off in one number.
        let offset = |at: u32, size: u32| {
            let short = if size > 0 && i >> (LOOKAHEAD - at - 1) & 1 == 0 { 1 - (1 << size) } else { 0 };
            short - ((i >> (LOOKAHEAD - at)) << size) as i32
        };
        let moves = match (is_dc, size, zeros) {
            (true, ..) => 1,
            (_, 0, 15) => 16,
            (_, 0, _) => EOB,
            _ => zeros + 1,
        };
        let at = n + size;
        let one = Entry { total: at, before: at, moves, first_moves: 255, first: 0, offset: offset(n, size), link: 0 };
        // What follows, when the whole of this coefficient shows, and fits the
        // byte a first one has.
        if !more || !(is_dc || size > 0) || size > 7 || at >= LOOKAHEAD {
            return Some((one, run(n + u32::from(size > 0))));
        }
        let first = crate::huffman::extend(i >> (LOOKAHEAD - at) & ((1 << size) - 1), size);
        Some(match code_at(ac, false, i, LOOKAHEAD, at) {
            Code::Is(m, zeros, size) if (1..=11).contains(&size) => {
                let from = at + m;
                let before = from + size;
                (Entry { total: before, before, moves: moves + zeros + 1, first_moves: moves as u32, first, offset: offset(from, size), link: 0 }, run(from + 1))
            }
            Code::Is(m, 0..15, 0) if is_dc => {
                (Entry { total: at + m, before: at + m, moves: 1 + EOB, first_moves: 1, first, offset: offset(at + m, 0), link: 0 }, run(at + m))
            }
            Code::Is(m, 0..15, 0) => (Entry { total: at + m, moves: moves + LAST, ..one }, run(at + m)),
            _ => (one, 1),
        })
    }

    fn dc(&self) -> *const u64 {
        self.tables[DC * ENTRIES..].as_ptr()
    }

    fn ac(&self) -> *const u64 {
        self.tables.as_ptr()
    }
}

/// One lane's state: the bit and coefficient position, the record it fills and
/// the table its next lookup reads.
#[repr(C)]
#[derive(Clone, Copy)]
struct Lane {
    state: u64,
    record: *mut Record,
    table: *const u64,
}

/// A stretch for a lane: the bit it starts at, and the bit and the number of
/// blocks either of which ends it.
#[derive(Clone, Copy)]
struct Stretch {
    start: u64,
    stop: u64,
    blocks: usize,
}

/// The stretches of `len` bits each from bit `from` on that lie before `end`,
/// and how many there are, at least one. Each goes [`OVERLAP`] bits into the
/// next, for its lane to meet the next one's, and the last stops where the next
/// would start or at `end`.
fn stretches(from: u64, end: u64, len: u64) -> ([Stretch; LANES], usize) {
    let mut s = [Stretch { start: 0, stop: 0, blocks: BLOCKS }; LANES];
    let mut n = 0;
    for i in 0..LANES as u64 {
        // Any bit would do; a whole byte is as good as another.
        let start = if i == 0 { from } else { (from + i * len) & !7 };
        if i > 0 && start + 512 > end {
            break;
        }
        s[n].start = start;
        s[n].stop = (from + (i + 1) * len + OVERLAP).min(end);
        n += 1;
    }
    s[n - 1].stop = (from + n as u64 * len).min(end);
    (s, n)
}

/// The DC and AC tables of a block of the MCU.
pub(crate) type Pair = (Arc<HuffTable>, Arc<HuffTable>);

/// Four lanes with their records and tables, kept by the thread from one
/// decode to the next.
pub(crate) struct Lanes {
    /// [`CAP`] per lane, then a round's worth for a lane with nothing to do.
    /// Coefficients are zero except in the records `order` still holds.
    records: Box<[Record]>,
    /// The DC table of an MCU's first block.
    first: *const u64,
    /// The tables of each block of an MCU.
    pairs: Vec<Pair>,
    /// What the records' tables point into, one per different pair.
    lookups: Vec<(Pair, Lookups)>,
    /// After how many blocks the tables repeat.
    period: usize,
    /// Per lane, how many blocks it finished.
    done: [usize; LANES],
    /// Per lane, the blocks of it and of the next one before their meeting.
    meets: [Option<(usize, usize)>; LANES],
    /// The records of the blocks ready, in scan order, and how many are taken.
    order: Vec<u16>,
    taken: usize,
    /// The bit the last block ready ends at.
    end: u64,
    /// Whether the lanes look in the [`DENSE`] group, and how many blocks they
    /// had to leave without it.
    dense: bool,
    left: u32,
    /// Blocks aimed at per lane, [`LEAST_AIM`] to [`TARGET`].
    aim: usize,
    /// How many times in a row few of the blocks decoded were of use, up to 4.
    pub(crate) poor: u32,
    /// Bits a block has taken lately.
    bits_per_block: f32,
    /// The intervals being decoded, unstuffed, each with zeros after it.
    packed: Vec<u8>,
}

thread_local! {
    /// The lanes of the thread's last decode, or the tables of one too small
    /// to be worth their lookups.
    static KEPT: RefCell<(Option<Box<Lanes>>, Vec<Pair>)> = const { RefCell::new((None, Vec::new())) };
}

fn same(a: &Pair, b: &Pair) -> bool {
    Arc::ptr_eq(&a.0, &b.0) && Arc::ptr_eq(&a.1, &b.1)
}

fn all_same(a: &[Pair], b: &[Pair]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
}

/// Bits a decode must have for its tables to be worth building, unless the
/// thread meets them again.
const WORTH: f32 = 8. * 30. * 1024.;

impl Lanes {
    /// Lanes for a decode of `blocks` blocks of about `bits` each, whose MCU's
    /// blocks have the tables `pairs`. `None` when they would not pay, or the
    /// tables do not fit.
    pub(crate) fn take(pairs: Vec<Pair>, blocks: usize, bits: f32) -> Option<Box<Lanes>> {
        if blocks < LANES * FEWEST || bits < SPARSE * 0.5 {
            return None;
        }
        KEPT.with(|kept| {
            let mut kept = kept.borrow_mut();
            let old = kept.0.take();
            if let Some(mut lanes) = old
                && all_same(&lanes.pairs, &pairs)
            {
                lanes.bits_per_block = bits;
                lanes.aim = TARGET;
                lanes.poor = 0;
                return Some(lanes);
            }
            if (blocks as f32) * bits < WORTH && !all_same(&kept.1, &pairs) {
                kept.1 = pairs;
                return None;
            }
            kept.1 = Vec::new();
            let mut lanes = Lanes::new(pairs)?;
            lanes.bits_per_block = bits;
            Some(lanes)
        })
    }

    /// Leave the lanes to the thread's next decode.
    pub(crate) fn give(mut self: Box<Self>) {
        self.drop_rest();
        KEPT.with(|kept| kept.borrow_mut().0 = Some(self));
    }

    fn new(pairs: Vec<Pair>) -> Option<Box<Lanes>> {
        let mut lookups: Vec<(Pair, Lookups)> = Vec::new();
        for p in &pairs {
            if !lookups.iter().any(|(q, _)| same(p, q)) {
                lookups.push((p.clone(), Lookups::new(&p.0, &p.1)?));
            }
        }
        let period = (1..=pairs.len()).find(|&n| pairs.len().is_multiple_of(n) && (0..pairs.len()).all(|i| same(&pairs[i], &pairs[i % n])))?;
        let blank = || Record { c: [0; 64], spare: [0; 4], next: std::ptr::null(), ac: std::ptr::null(), end: 0 };
        let records = std::iter::repeat_with(blank).take(LANES * CAP + STEPS + 1).collect();
        let mut lanes = Box::new(Lanes {
            records,
            first: std::ptr::null(),
            pairs,
            lookups,
            period,
            done: [0; LANES],
            meets: [None; LANES],
            order: Vec::with_capacity(LANES * CAP),
            taken: 0,
            end: 0,
            dense: false,
            left: 0,
            aim: TARGET,
            poor: 0,
            bits_per_block: 0.,
            packed: Vec::new(),
        });
        lanes.point();
        Some(lanes)
    }

    /// Point the records and the lanes' start at the tables, after any write to
    /// those.
    fn point(&mut self) {
        let of = |b: usize| {
            let pair = &self.pairs[b % self.pairs.len()];
            &self.lookups.iter().find(|(q, _)| same(pair, q)).expect("every pair has its lookups").1
        };
        let tables: Vec<_> = (0..=self.pairs.len()).map(|b| (of(b).dc(), of(b).ac())).collect();
        self.first = tables[0].0;
        for (i, x) in self.records.iter_mut().enumerate() {
            // The records of a lane start over at an MCU's first block.
            let b = i % CAP % self.pairs.len();
            (x.next, x.ac) = (tables[b + 1].0, tables[b].1);
        }
    }

    /// Whether lanes suit restart intervals of `blocks` blocks each: those one
    /// lane takes whole, and those long enough to split among all.
    pub(crate) fn suit(blocks: usize) -> bool {
        Lanes::fits(blocks) || blocks >= LANES * BLOCKS
    }

    /// Whether intervals of `blocks` blocks each are for [`Lanes::intervals`].
    pub(crate) fn fits(blocks: usize) -> bool {
        (FEWEST..=BLOCKS).contains(&blocks)
    }

    /// How many bits past an MCU [`Lanes::guess`] makes use of.
    pub(crate) fn reach(&self) -> usize {
        ((LANES * TARGET) as f32 * self.bits_per_block) as usize + OVERLAP as usize
    }

    /// Whether the last blocks were too sparse for the lanes.
    pub(crate) fn sparse(&self) -> bool {
        self.bits_per_block < SPARSE
    }

    /// Note that blocks just decoded elsewhere took `bits` each.
    pub(crate) fn note(&mut self, bits: f32) {
        self.bits_per_block = bits;
    }

    /// Whether a block is ready.
    #[inline(always)]
    pub(crate) fn ready(&self) -> bool {
        self.taken < self.order.len()
    }

    /// The next block's record, for the caller to clear once it has used it.
    #[inline(always)]
    pub(crate) fn next(&mut self) -> Option<&mut Record> {
        let i = usize::from(*self.order.get(self.taken)?);
        self.taken += 1;
        self.records.get_mut(i)
    }

    /// The bit the blocks ready end at.
    pub(crate) fn end(&self) -> usize {
        self.end as usize
    }

    /// Give up the blocks ready.
    fn drop_rest(&mut self) {
        while let Some(r) = self.next() {
            r.clear();
        }
        self.order.clear();
        self.taken = 0;
    }

    /// Ready up to `most` blocks, whole MCUs, of the interval `iv` from the MCU
    /// that starts at bit `from` of its copy. Returns whether there are any.
    pub(crate) fn guess(&mut self, iv: &Interval<'_>, from: usize, most: usize) -> bool {
        debug_assert!(!self.ready());
        self.order.clear();
        self.taken = 0;
        let (from, end) = (from as u64, 8 * iv.filled() as u64);
        if most < FEWEST || from + 512 > end {
            return false;
        }
        let aim = self.aim.min(most.div_ceil(LANES)) as f32;
        let len = ((aim * self.bits_per_block) as u64).max(256);
        let (s, n) = stretches(from, end, len);
        self.run(iv.bytes(), &s[..n], true);
        // From block `b` of lane `r` to where it meets the next lane, and on
        // from there.
        let (mut r, mut b) = (0, 0);
        loop {
            let to = self.meets[r].map_or(self.done[r], |(e, _)| e).max(b).min(b + most - self.order.len());
            let own = &self.records[r * CAP + b..r * CAP + to];
            let good = own.iter().position(|x| !x.ordinary() || x.ends() > end).unwrap_or(own.len());
            if good < own.len() {
                self.left += u32::from(own[good].ends() <= end);
            }
            self.order.extend((r * CAP + b..r * CAP + b + good).map(|i| i as u16));
            self.clear(r, 0, b);
            self.clear(r, b + good, self.done[r] + 1);
            match self.meets[r] {
                Some((e, m)) if b + good == e => (r, b) = (r + 1, m),
                _ => break,
            }
        }
        for q in r + 1..n {
            self.clear(q, 0, self.done[q] + 1);
        }
        let whole = self.order.len() - self.order.len() % self.pairs.len();
        for i in self.order.drain(whole..) {
            self.records[usize::from(i)].clear();
        }
        let Some(&last) = self.order.last() else { return false };
        self.end = self.records[usize::from(last)].ends();
        let took = (self.end - from) as f32 / whole as f32;
        let all: usize = self.done[..n].iter().sum();
        // Too few of the blocks decoded were of use to pay for the rest. The
        // caller decodes a stretch the plain way and looks again.
        let poor = 5 * whole < 3 * all;
        self.poor = if poor { (self.poor + 1).min(4) } else { 0 };
        self.note(if poor { 0. } else { 0.5 * (self.bits_per_block + took) });
        if r + 1 == n {
            self.aim = (self.aim * 3 / 2).min(TARGET);
        } else if self.done[r] >= BLOCKS {
            self.aim = (self.aim / 2).max(LEAST_AIM);
        }
        true
    }

    /// Ready the blocks of up to four restart intervals of `n` blocks each, the
    /// last of a frame as many as are left of `most`. `start` gives where in
    /// `data` an interval starts from its number and how the one before it
    /// ended, and [`None`] past the last. Returns how many intervals are ready
    /// and how the last of them ended.
    pub(crate) fn intervals(
        &mut self,
        data: &[u8],
        n: usize,
        most: usize,
        mut start: impl FnMut(usize, Option<End>) -> Option<usize>,
    ) -> Option<(usize, End)> {
        debug_assert!(!self.ready());
        self.order.clear();
        self.taken = 0;
        let mut s = [Stretch { start: 0, stop: 0, blocks: 0 }; LANES];
        let mut ends = [End::Data; LANES];
        let (mut found, mut at) = (0, 0);
        while found < LANES && found * n < most {
            let before = if found == 0 { None } else { Some(ends[found - 1]) };
            let Some(from) = start(found, before).filter(|&f| f <= data.len()) else { break };
            // A block takes at most 256 bytes, so no more than these are read.
            let room = 256 * n;
            if self.packed.len() < at + room + PAD {
                self.packed.resize(at + room + PAD, 0);
            }
            let (mut next, mut filled) = (from, at);
            let Some(end) = unstuff(data, &mut next, &mut self.packed, &mut filled, at + room) else { break };
            self.packed[filled..filled + PAD].fill(0);
            s[found] = Stretch { start: 8 * at as u64, stop: 8 * filled as u64, blocks: n.min(most - found * n) };
            ends[found] = end;
            found += 1;
            at = filled + PAD;
        }
        if found == 0 {
            return None;
        }
        let (bits, blocks) = s[..found].iter().fold((0, 0), |(a, b), x| (a + x.stop - x.start, b + x.blocks));
        self.note(bits as f32 / blocks as f32);
        if self.sparse() {
            return None;
        }
        let packed = std::mem::take(&mut self.packed);
        self.run(&packed, &s[..found], false);
        self.packed = packed;
        let mut good = 0;
        for (r, s) in s[..found].iter().enumerate() {
            let own = &self.records[r * CAP..][..s.blocks];
            if good < r || self.done[r] < s.blocks || !own.iter().all(Record::ordinary) || own.last().is_none_or(|x| x.ends() > s.stop) {
                self.left += u32::from(!own.iter().all(Record::ordinary));
                self.clear(r, 0, self.done[r] + 1);
                continue;
            }
            self.order.extend((r * CAP..r * CAP + s.blocks).map(|i| i as u16));
            self.clear(r, s.blocks, self.done[r] + 1);
            good += 1;
        }
        if good == 0 { None } else { Some((good, ends[good - 1])) }
    }

    /// Clear records `from` to `to` of lane `r`.
    fn clear(&mut self, r: usize, from: usize, to: usize) {
        for x in &mut self.records[r * CAP + from..r * CAP + to] {
            x.clear();
        }
    }

    /// Decode the stretches `s` of `bytes`, one per lane, each into its lane's
    /// records, and set `done`. A lane may pass its stretch's end by the steps
    /// of a round. When they `meet`, a lane also ends where it meets the next
    /// one, which sets `meets`.
    fn run(&mut self, bytes: &[u8], s: &[Stretch], meet: bool) {
        if self.left > 1 && !self.dense {
            for ((dc, ac), l) in &mut self.lookups {
                l.add_dense(dc, ac);
            }
            self.point();
            self.dense = true;
        }
        let round = if self.dense { round_dense } else { round };
        const { assert!((MOST_BITS as usize * STEPS).div_ceil(8) + 8 <= PAD) };
        for x in s {
            assert!(x.start <= x.stop && x.blocks <= BLOCKS && x.stop as usize / 8 + PAD <= bytes.len(), "a lane past its data");
        }
        assert!(s.len() <= LANES && self.records.len() == LANES * CAP + STEPS + 1);
        let records = self.records.as_mut_ptr();
        // SAFETY: the offsets are inside `records`, by the assert.
        let at = |r: usize, state: u64| Lane { state, record: unsafe { records.add(r * CAP) }, table: self.first };
        let idle = at(LANES, s.first().map_or(0, |x| x.start));
        let mut lanes = [idle; LANES];
        for (r, x) in s.iter().enumerate() {
            lanes[r] = at(r, x.start);
        }
        self.done = [0; LANES];
        let mut busy = s.len();
        self.meets = [None; LANES];
        // Per lane, how many of its blocks and of the next one's end too early to
        // be where they meet.
        let mut passed = [(0, 0); LANES];
        let mut on = [false; LANES];
        on[..s.len()].fill(true);
        while busy > 0 {
            // SAFETY: each lane is at a bit no later than its stretch's `stop`,
            // from which a round's bits and the 8 bytes of a load stay within
            // `PAD`, asserted above, and at a record no later than its last
            // block's, from which a round's records stay within its `CAP`, or
            // for an idle one the `STEPS + 1` at the end. The records' tables
            // and `first` point into `lookups`, which this holds.
            unsafe { round(bytes.as_ptr(), &mut lanes) };
            for r in 0..LANES {
                if !on[r] {
                    lanes[r] = idle;
                    continue;
                }
                // SAFETY: both point into `records`.
                let b = unsafe { lanes[r].record.offset_from(records) } as usize - r * CAP;
                self.done[r] = b;
                if meet && r + 1 < s.len() && lanes[r].state & BITS >= s[r + 1].start {
                    // The next lane's count is of the round before, or its last.
                    let next = self.done[r + 1];
                    // SAFETY: both ranges are inside `records`, and hold blocks
                    // the lanes are done with.
                    let ends = |lane: usize, i: usize| unsafe { (*records.add(lane * CAP + i)).end & BITS };
                    self.meets[r] = meeting(&mut passed[r], (b, next), self.period, s[r + 1].start, |i| ends(r, i), |i| ends(r + 1, i));
                }
                if b >= s[r].blocks || lanes[r].state & BITS >= s[r].stop || self.meets[r].is_some() {
                    on[r] = false;
                    lanes[r] = idle;
                    busy -= 1;
                }
            }
        }
    }
}

/// Where a lane meets the next one, which started at bit `start`: after how many
/// of its blocks, and of the next one's. The first ends where the second starts,
/// and both are at the same block of the MCU, as the tables tell those apart.
/// `done` is how many blocks each has finished, `ends` and `next` give the bit a
/// block ends at, and `passed` keeps what an earlier call ruled out.
#[inline]
fn meeting(
    passed: &mut (usize, usize),
    done: (usize, usize),
    period: usize,
    start: u64,
    ends: impl Fn(usize) -> u64,
    next: impl Fn(usize) -> u64,
) -> Option<(usize, usize)> {
    while passed.0 < done.0 {
        let end = ends(passed.0);
        let at = |m: usize| if m == 0 { start } else { next(m - 1) };
        while passed.1 < done.1 && at(passed.1) < end {
            passed.1 += 1;
        }
        // The next lane has yet to get there.
        if passed.1 == done.1 && at(passed.1) < end {
            return None;
        }
        passed.0 += 1;
        if at(passed.1) == end && passed.0 % period == passed.1 % period {
            return Some(*passed);
        }
    }
    None
}

/// Bytes a round may read past the last a lane may start it at.
const PAD: usize = 72;

/// A step's assembly, for the lane whose state is in the operands `$s`, `$r` and
/// `$t`, from the bits at the top of `w`.
#[cfg(not(miri))]
macro_rules! step {
    ($s:literal, $r:literal, $t:literal, $dense:expr) => {
        concat!(
            "lsr {a}, {w}, #{INDEX}\n",
            "ldr {e}, [", $t, ", {a}, lsl #3]\n",
            "add {n}, {natural}, ", $s, ", asr #{PLACE}\n",
            "lsr {a}, {e}, #8\n",
            "ubfx {f}, {e}, #16, #8\n",
            "lsr {v}, {w}, {a}\n",
            "ldrb {f:w}, [{n}, {f}]\n",
            "sbfx {g}, {e}, #24, #8\n",
            "and {m}, {e}, {adds}\n",
            "lsr {c}, {e}, #32\n",
            "strh {g:w}, [", $r, ", {f}, lsl #1]\n",
            "add ", $s, ", ", $s, ", {m}\n",
            "add {v}, {v}, {c}\n",
            "asr {n}, ", $s, ", #{PLACE}\n",
            "ldp {g}, {f}, [", $r, ", #136]\n",
            "ldrb {n:w}, [{natural}, {n}]\n",
            "str ", $s, ", [", $r, ", #152]\n",
            "and {c}, {e}, #0xC000\n",
            "strh {v:w}, [", $r, ", {n}, lsl #1]\n",
            $dense,
            "tst ", $s, ", #{OVER}\n",
            "add {m}, ", $r, ", #160\n",
            "csel ", $t, ", {f}, {g}, eq\n",
            "and {a}, ", $s, ", #{BITS}\n",
            "csel ", $r, ", ", $r, ", {m}, eq\n",
            "add ", $t, ", ", $t, ", {c}\n",
            "csel ", $s, ", ", $s, ", {a}, eq\n",
        )
    };
}

/// Two steps of a lane, from one load of its bits.
#[cfg(not(miri))]
macro_rules! two_steps {
    ($s:literal, $r:literal, $t:literal) => {
        two_steps!($s, $r, $t, "")
    };
    (dense $s:literal, $r:literal, $t:literal) => {
        // Positions 48 to 63 have both the 16 and the 32 bit.
        two_steps!($s, $r, $t, concat!("and {a}, ", $s, ", ", $s, ", lsl #1\n", "ubfx {a}, {a}, #{PLACE} + 5, #1\n", "add {f}, {f}, {a}, lsl #{GROUP_SHIFT}\n"))
    };
    ($s:literal, $r:literal, $t:literal, $dense:expr) => {
        concat!(
            "ubfx {a}, ", $s, ", #3, #50\n",
            "ldr {w}, [{bytes}, {a}]\n",
            "and {f}, ", $s, ", #7\n",
            "rev {w}, {w}\n",
            "lsl {w}, {w}, {f}\n",
            step!($s, $r, $t, $dense),
            "lsl {w}, {w}, {e}\n",
            step!($s, $r, $t, $dense),
        )
    };
}

/// The assembly of [`round`] and [`round_dense`], which differ in what a
/// lane's steps start with.
#[cfg(not(miri))]
macro_rules! rounds {
    ($bytes:ident, $lanes:ident $(, $dense:tt)?) => {{
        let [a, b, c, d] = $lanes;
        std::arch::asm!(
            "2:",
            two_steps!($($dense)? "{state0}", "{record0}", "{table0}"),
            two_steps!($($dense)? "{state1}", "{record1}", "{table1}"),
            two_steps!($($dense)? "{state2}", "{record2}", "{table2}"),
            two_steps!($($dense)? "{state3}", "{record3}", "{table3}"),
            "subs {turns}, {turns}, #1",
            "b.ne 2b",
            // Named in both, used by one.
            "/* {GROUP_SHIFT} */",
            state0 = inout(reg) a.state, record0 = inout(reg) a.record, table0 = inout(reg) a.table,
            state1 = inout(reg) b.state, record1 = inout(reg) b.record, table1 = inout(reg) b.table,
            state2 = inout(reg) c.state, record2 = inout(reg) c.record, table2 = inout(reg) c.table,
            state3 = inout(reg) d.state, record3 = inout(reg) d.record, table3 = inout(reg) d.table,
            bytes = in(reg) $bytes,
            natural = in(reg) NATURAL.as_ptr().add(HALFWAY as usize),
            adds = in(reg) ADDS,
            turns = inout(reg) STEPS / 2 => _,
            w = out(reg) _, e = out(reg) _, a = out(reg) _, v = out(reg) _, c = out(reg) _,
            f = out(reg) _, g = out(reg) _, m = out(reg) _, n = out(reg) _,
            INDEX = const 64 - LOOKAHEAD,
            PLACE = const PLACE,
            OVER = const 0x1C0u64 << PLACE,
            BITS = const BITS,
            GROUP_SHIFT = const (GROUP * ENTRIES * 8).ilog2(),
            options(nostack),
        );
    }};
}

const _: () = assert!((GROUP * ENTRIES * 8).is_power_of_two() && DENSE == 48);

/// [`STEPS`] steps of every lane.
///
/// # Safety
///
/// Each lane's record and the [`STEPS`] after it must be valid for writes, their
/// tables and the lane's must be [`Lookups`]' own, and the eight bytes at each
/// bit a lane can reach in [`STEPS`] steps of at most [`MOST_BITS`] bits must be
/// readable from `bytes`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline(never)]
unsafe fn round(bytes: *const u8, lanes: &mut [Lane; LANES]) {
    // SAFETY: a step reads its lane's table at an index of `LOOKAHEAD` bits,
    // `NATURAL` at a position of -512 to 271 and up to 255 past one of -512 to
    // 63 (a block ends at 64), and `bytes` as the caller allows. It writes a
    // record's `c` and `spare`, as `NATURAL` holds 0 to 64, and its `end`, and
    // moves on at most one record.
    unsafe { rounds!(bytes, lanes) }
}

/// [`round`], from position [`DENSE`] of a block on in the second group of
/// tables.
///
/// # Safety
///
/// As [`round`], with [`Lookups::add_dense`] done.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline(never)]
unsafe fn round_dense(bytes: *const u8, lanes: &mut [Lane; LANES]) {
    // SAFETY: as in `round`. The second group is as long as the first.
    unsafe { rounds!(bytes, lanes, dense) }
}

/// [`round`] in Rust, or [`round_dense`], for the tests and for Miri.
///
/// # Safety
///
/// As those.
#[cfg(any(test, miri))]
#[cfg_attr(not(miri), allow(dead_code))]
unsafe fn round_twin<const D: bool>(bytes: *const u8, lanes: &mut [Lane; LANES]) {
    // SAFETY: as in `round`.
    unsafe {
        for l in lanes {
            for _ in 0..STEPS {
                let at = (l.state & BITS) as usize;
                let w = u64::from_be_bytes(bytes.add(at / 8).cast::<[u8; 8]>().read_unaligned()) << (at % 8);
                let e = *l.table.add((w >> (64 - LOOKAHEAD)) as usize);
                let r = &mut *l.record;
                let natural = |k: i64| usize::from(NATURAL[(k + i64::from(HALFWAY)) as usize]);
                let mut put = |z: usize, v: i16| if z < 64 { r.c[z] = v } else { r.spare[0] = v };
                put(natural((l.state as i64 >> PLACE) + (e >> 16 & 255) as i64), i16::from((e >> 24) as i8));
                l.state = l.state.wrapping_add(e & ADDS);
                put(natural(l.state as i64 >> PLACE), ((w >> (e >> 8 & 63)) as u16).wrapping_add((e >> 32) as u16) as i16);
                r.end = l.state;
                let over = l.state & 0x1C0 << PLACE != 0;
                let group = if D && !over && (l.state >> PLACE) as u32 & DENSE == DENSE { GROUP * ENTRIES } else { 0 };
                l.table = if over { r.next } else { r.ac }.add(group).byte_add((e & 0xC000) as usize);
                if over {
                    l.state &= BITS;
                    l.record = l.record.add(1);
                }
            }
        }
    }
}

#[cfg(miri)]
use twins::{round, round_dense};

#[cfg(miri)]
mod twins {
    use super::*;
    pub(super) unsafe fn round(bytes: *const u8, lanes: &mut [Lane; LANES]) {
        // SAFETY: the caller's.
        unsafe { round_twin::<false>(bytes, lanes) }
    }
    pub(super) unsafe fn round_dense(bytes: *const u8, lanes: &mut [Lane; LANES]) {
        // SAFETY: the caller's.
        unsafe { round_twin::<true>(bytes, lanes) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drawn::{self, Rng, seeds};
    #[cfg(not(miri))]
    use crate::drawn::{Table, runs_and_sizes};
    use crate::unstuffed::ReadHead;

    #[cfg(not(miri))]
    fn pair(r: &mut Rng) -> Pair {
        let dc = Table::draw(r, &(0..=13).collect::<Vec<_>>(), 0);
        let long = r.below(3);
        let ac = Table::draw(r, &runs_and_sizes(15), long);
        (Arc::new(dc.huff(false)), Arc::new(ac.huff(true)))
    }

    /// What rounds leave of a lane: its state, its record and table as numbers,
    /// and the records it wrote.
    #[cfg(not(miri))]
    type Left = (u64, usize, usize, Vec<([i16; 64], [i16; 4], u64)>);

    /// What some rounds from four bits of `bytes` leave of each lane.
    #[cfg(not(miri))]
    fn rounds(
        lanes: &mut Lanes,
        bytes: &[u8],
        starts: [u64; LANES],
        round: unsafe fn(*const u8, &mut [Lane; LANES]),
    ) -> Vec<Left> {
        const ROUNDS: usize = 5;
        let records = lanes.records.as_mut_ptr();
        // SAFETY: the first record of each lane.
        let mut l = std::array::from_fn(|i| Lane { state: starts[i], record: unsafe { records.add(i * CAP) }, table: lanes.first });
        for _ in 0..ROUNDS {
            // SAFETY: the starts are at least `ROUNDS` times `PAD` bytes before
            // the end, and a lane passes at most one record a step.
            unsafe { round(bytes.as_ptr(), &mut l) };
        }
        let of = |i: usize, l: &Lane| (l.state, l.record as usize - records as usize, l.table as usize, i);
        let ends: Vec<_> = l.iter().enumerate().map(|(i, l)| of(i, l)).collect();
        ends.into_iter()
            .map(|(state, record, table, i)| {
                let own = &mut lanes.records[i * CAP..][..ROUNDS * STEPS + 1];
                let left = own.iter().map(|x| (x.c, x.spare, x.end)).collect();
                own.iter_mut().for_each(|x| (x.c, x.spare, x.end) = ([0; 64], [0; 4], 0));
                (state, record, table, left)
            })
            .collect()
    }

    #[test]
    #[cfg(not(miri))]
    fn a_round_does_what_its_twin_does() {
        let mut fit = 0;
        for seed in seeds(500, 0) {
            let mut r = Rng::new(seed);
            let pairs = (0..1 + r.below(4)).map(|_| pair(&mut r)).collect();
            let Some(mut lanes) = Lanes::new(pairs) else { continue };
            fit += 1;
            for ((dc, ac), l) in &mut lanes.lookups {
                l.add_dense(dc, ac);
            }
            lanes.point();
            let bytes: Vec<u8> = (0..2000).map(|_| r.next() as u8).collect();
            let starts = std::array::from_fn(|_| r.below(8 * (bytes.len() - 5 * PAD)) as u64);
            assert!(rounds(&mut lanes, &bytes, starts, round) == rounds(&mut lanes, &bytes, starts, round_twin::<false>), "seed {seed}");
            assert!(rounds(&mut lanes, &bytes, starts, round_dense) == rounds(&mut lanes, &bytes, starts, round_twin::<true>), "seed {seed} dense");
        }
        assert!(fit > 250, "{fit}");
    }

    #[test]
    fn the_blocks_ready_are_the_ones_coded() {
        let (mut all, mut got, mut dense) = (0, 0, 0);
        for seed in seeds(800, 3) {
            let mut r = Rng::new(seed);
            let blocks = 300 + r.below(if cfg!(miri) { 1 } else { 1500 });
            let restart = if r.one_in(2) { 0 } else { FEWEST + r.below(BLOCKS - FEWEST - 5) };
            let d = drawn::sequential(&mut r, blocks, restart, true);
            let (st, frame, scan, at) = drawn::open(&d.data);
            let pairs: Vec<Pair> = scan
                .comps
                .iter()
                .flat_map(|s| {
                    let (dc, ac) = (st.dc[s.td].clone().unwrap(), st.ac[s.ta].clone().unwrap());
                    std::iter::repeat_n((dc, ac), usize::from(frame.comps[s.comp].h * frame.comps[s.comp].v))
                })
                .collect();
            let per_mcu = pairs.len();
            let Some(mut lanes) = Lanes::new(pairs) else { continue };
            lanes.note(8. * (d.data.len() - at) as f32 / d.blocks.len() as f32);
            all += d.blocks.len();
            let mut b = 0;
            let mut check = |lanes: &mut Lanes| {
                while let Some(x) = lanes.next() {
                    assert_eq!(x.c, d.blocks[b], "seed {seed} block {b}");
                    assert!(!x.dc_only() || x.c[1..].iter().all(|&v| v == 0), "seed {seed} block {b}");
                    x.clear();
                    b += 1;
                }
                b
            };
            let mut b = 0;
            // A try may leave a block to the plain path, then look in the other
            // group of tables from the next one on.
            let mut misses = 0;
            if st.restart > 0 {
                let n = usize::from(st.restart) * per_mcu;
                let mut next = Some(at);
                while b < d.blocks.len() && misses < 4 {
                    let first = next;
                    match lanes.intervals(&d.data, n, d.blocks.len() - b, |_, end| end.map_or(first, End::next_interval)) {
                        Some((_, end)) => (b, next) = (check(&mut lanes), end.next_interval()),
                        None => misses += 1,
                    }
                }
            } else {
                let (mut iv, mut cur) = Interval::new(&d.data, at, per_mcu, Vec::new());
                while b < d.blocks.len() && misses < 4 {
                    cur = iv.ahead(cur, lanes.reach());
                    if lanes.guess(&iv, cur.pos(), d.blocks.len() - b) {
                        b = check(&mut lanes);
                        cur = ReadHead::at(iv.bytes(), lanes.end());
                    } else {
                        misses += 1;
                    }
                }
            }
            got += b;
            dense += usize::from(lanes.dense);
            // Every lane's records are ready for the next decode.
            assert!(lanes.records[..LANES * CAP].iter().all(|x| x.c == [0; 64]), "seed {seed}");
        }
        assert!(10 * got > 7 * all, "{got} of {all} blocks");
        assert!(cfg!(miri) || dense > 25, "{dense}");
    }

    #[test]
    fn stretches_cover_the_bits_up_to_the_end() {
        for len in [256u64, 3_000, 40_001] {
            for from in [0u64, 5, 777] {
                for room in (512..5 * len + 2 * OVERLAP).step_by(97) {
                    let end = from + room;
                    let (s, n) = stretches(from, end, len);
                    let what = format!("{room} bits by {len} from {from}");
                    assert_eq!(s[0].start, from, "{what}");
                    for w in s[..n].windows(2) {
                        assert!(w[0].stop > w[1].start && w[1].start > w[0].start, "{what}");
                    }
                    // The last lane has all that is left of its share.
                    assert_eq!(s[n - 1].stop, (from + n as u64 * len).min(end), "{what}");
                    assert!(n == LANES || end < s[n - 1].start + len + 520, "{what}");
                }
            }
        }
    }

    #[test]
    fn an_ordinary_block_ends_where_a_sound_one_can() {
        let after = |place: i32| Record { c: [0; 64], spare: [0; 4], next: std::ptr::null(), ac: std::ptr::null(), end: (place as u64) << PLACE }.ordinary();
        // Every position a code can start at, 0 that of the DC one.
        for k in 0..64 {
            assert!(!after(k + FAULT), "an undefined code at {k}");
            if k == 0 {
                continue;
            }
            assert!(after(k + EOB), "an end of block at {k}");
            for run in 0..16 {
                let to = k + run + 1;
                assert_eq!(after(to), to <= 64, "a run of {run} at {k}");
                // The last coefficient ends the block by itself, and the bits
                // after it are the next block's.
                assert_eq!(after(to + LAST), to < 64, "a run of {run} and an end at {k}");
            }
        }
    }

    #[test]
    fn lanes_meet_at_the_first_block_both_end() {
        for seed in seeds(20_000, 20) {
            let mut r = Rng::new(seed);
            let period = 1 + r.below(6);
            let start = 1000 + r.below(500) as u64;
            // Bits each lane's blocks end at, in order.
            let mut ends = |from: u64| -> Vec<u64> {
                let mut at = from;
                (0..60).map(|_| { at += 1 + r.below(30) as u64; at }).collect()
            };
            let (a, b) = (ends(900), ends(start));
            let at = |m: usize| if m == 0 { start } else { b[m - 1] };
            let want = (1..=a.len()).flat_map(|e| (0..=b.len()).map(move |m| (e, m))).find(|&(e, m)| a[e - 1] == at(m) && e % period == m % period);
            // Both lanes a few blocks further each time.
            let (mut passed, mut done, mut got) = ((0, 0), (0, 0), None);
            while got.is_none() && done != (a.len(), b.len()) {
                done = ((done.0 + r.below(8)).min(a.len()), (done.1 + r.below(8)).min(b.len()));
                got = meeting(&mut passed, done, period, start, |i| a[i], |i| b[i]);
            }
            assert_eq!(got, want, "seed {seed}");
        }
    }
}
