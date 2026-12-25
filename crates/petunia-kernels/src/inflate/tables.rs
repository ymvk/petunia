// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The decode tables of a block, in the layout of either loop.
//!
//! A table is indexed by the next input bits. Its primary part resolves every
//! code up to its index width in one lookup; the entry of a longer code links
//! to a subtable for the bits after those. An entry holds what a loop needs to
//! act on the symbol.
//!
//! Both layouts live in one buffer of little-endian bytes, which holds one of
//! them at a time. Every place an entry names lies inside that buffer: this
//! module is the only one that writes it, and the loops rely on it to look
//! entries up without a bounds check.

use super::{Fail, LITS};

/// The longest Huffman code DEFLATE allows.
const MAX_LEN: usize = 15;

/// Index width of the literal/length table's primary part, in both layouts.
pub(super) const LIT_BITS: usize = 11;
/// Index width of the distance table's primary part, in both layouts.
pub(super) const DIST_BITS: usize = 8;

/// The buffer's bytes, in chunks of 256.
const CHUNKS: usize = 104;
pub(super) const SIZE: usize = 256 * CHUNKS;
pub(super) type Buffer = [u8; SIZE];

// ---- the lanes' layout
//
// An entry is a `u32`:
//   bits 0-5    the bits to consume, extra bits included
//   bits 6-7    the kind
//   bits 8-15   a value: the literal, or a length or distance as below
//   bits 16-31  the state after it, which is the table to look up next
//
// A state is where a table starts, in bytes from `PAD` on, and its low byte is
// the table's index width. So the tables start at such places, and `PAD` puts
// the literal/length table on a multiple of four.
//
// A length is 3 + (m << x) + the x extra bits, with x in the value's low four
// bits and m in the next three; the top bit adds 248, for the length 258. A
// distance is 1 + (m << x) + the x extra bits. The extra bits are the last
// the entry consumes.

/// Index widths of the subtables, which hold any code's rest.
const LIT_SUB_BITS: usize = MAX_LEN - LIT_BITS;
const DIST_SUB_BITS: usize = MAX_LEN - DIST_BITS;
/// Where state 0 lies in the buffer.
pub(super) const PAD: usize = 1;

/// The state before a literal or length: the literal/length table.
pub(super) const START: usize = LIT_BITS;
/// The state after a length: the distance table.
const DISTANCE: usize = 256 * 33 + DIST_BITS;
/// The state after the end of the block and after an unassigned code: a table
/// of one entry, which takes no bits and leads to itself.
pub(super) const HALT: usize = 256 * 38;
/// The first chunk of the subtables.
const SUBS: usize = 39;

/// The kinds of an entry: a literal, a length, a distance, and, by value,
/// another.
pub(super) const LITERAL: u32 = 0;
pub(super) const LENGTH: u32 = 1 << 6;
pub(super) const DISTANCE_KIND: u32 = 2 << 6;
/// A link to a subtable (value 0), the end of the block (1) or a code that
/// no symbol has (2).
pub(super) const OTHER: u32 = 3 << 6;
pub(super) const KIND: u32 = 3 << 6;
pub(super) const END: u32 = OTHER | 1 << 8 | (HALT as u32) << 16;
const NO_CODE: u32 = OTHER | 2 << 8 | (HALT as u32) << 16;

/// The most bits an entry consumes: 8 of a distance's code and 13 extra.
pub(super) const TOKEN_BITS: usize = 21;

const _: () = assert!(
    START + 4 * (1 << LIT_BITS) <= DISTANCE
        && DISTANCE + 4 * (1 << DIST_BITS) <= HALT
        && HALT + 4 <= 256 * SUBS
        && (PAD + START).is_multiple_of(4)
        && LIT_SUB_BITS + 4 * (1 << LIT_SUB_BITS) <= 256
        && DIST_SUB_BITS + 4 * (1 << DIST_SUB_BITS) <= 3 * 256
);

// ---- the dense loop's layout
//
// A literal/length entry is a `u64`:
//   bits 0-5    the bits to consume, extra bits included
//   bits 8-11   the flags below, all clear for a literal alone
//   bit 12      set if it holds a literal, before the length if there is one
//   bit 14      set if it holds a literal and no length
//   bits 16-21  where the length's extra bits start in the bits it consumes
//   bits 32-47  the length's base
//   bits 48-55  the literal
// A link has its subtable's index width in bits 16-21 and its first entry in
// bits 32-47.
//
// A distance entry is a `u32`:
//   bits 0-5    the bits to consume, extra bits included
//   bits 8-11   the flags
//   bits 12-15  where the extra bits start
//   bits 16-31  the base
// A link has its subtable's width in bits 12-15 and its first entry in 16-31.
pub(super) const HAS_LENGTH: u64 = 1 << 8;
pub(super) const LINK: u64 = 1 << 9;
pub(super) const BLOCK_END: u64 = 1 << 10;
pub(super) const UNASSIGNED: u64 = 1 << 11;
pub(super) const HAS_LITERAL: u64 = 1 << 12;
const ONE_LITERAL: u64 = HAS_LITERAL | 1 << 14 | 63 << 16;

/// Entries of the literal/length table: the primary part and the most
/// subtables that any code of a block's at most 286 symbols needs, complete or
/// not. An incomplete one needs the most, 281 codes of 12 bits, one of 13, one
/// of 14 and three of 15.
const LIT_ENTRIES: usize = 2360;
/// The distance table's primary part, as many entries that take no bits and
/// stand for a distance of 16, then the subtables.
pub(super) const NO_DISTANCE: usize = 1 << DIST_BITS;
/// The most for 30 symbols, and [`NO_DISTANCE`] more.
const DIST_ENTRIES: usize = 532 + NO_DISTANCE;
/// Where the distance table starts, in bytes.
pub(super) const DISTANCES: usize = 8 * LIT_ENTRIES;
const _: () = assert!(DISTANCES + 4 * DIST_ENTRIES <= SIZE && DISTANCES.is_multiple_of(8));

// ---- the symbols

/// The base and the extra bits of the length symbols 257 to 285.
const LEN_BASE: [u16; 29] =
    [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
/// The base of the distance symbols 0 to 29.
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
    8193, 12289, 16385, 24577,
];

/// The extra bits of a distance symbol.
const fn dist_extra(sym: usize) -> u32 {
    if sym < 4 { 0 } else { (sym as u32 >> 1) - 1 }
}

/// The lanes' entry of each literal/length symbol, without its code's bits.
static LANE_LIT: [u32; LITS] = {
    let mut t = [NO_CODE; LITS];
    let mut s = 0;
    while s < 286 {
        t[s] = if s < 256 {
            LITERAL | (s as u32) << 8 | (START as u32) << 16
        } else if s == 256 {
            END
        } else {
            let x = LEN_EXTRA[s - 257] as u32;
            let value = if s == 285 { 0xF0 } else { ((LEN_BASE[s - 257] as u32 - 3) >> x) << 4 | x };
            LENGTH | x | value << 8 | (DISTANCE as u32) << 16
        };
        s += 1;
    }
    t
};

/// The lanes' entry of each distance symbol, without its code's bits.
static LANE_DIST: [u32; 32] = {
    let mut t = [NO_CODE; 32];
    let mut s = 0;
    while s < 30 {
        let x = dist_extra(s);
        let value = ((DIST_BASE[s] as u32 - 1) >> x) << 4 | x;
        t[s] = DISTANCE_KIND | x | value << 8 | (START as u32) << 16;
        s += 1;
    }
    t
};

/// The dense entry of each literal/length symbol, without its code's bits.
static DENSE_LIT: [u64; LITS] = {
    let mut t = [UNASSIGNED; LITS];
    let mut s = 0;
    while s < 286 {
        t[s] = if s < 256 {
            (s as u64) << 48 | ONE_LITERAL
        } else if s == 256 {
            BLOCK_END
        } else {
            (LEN_BASE[s - 257] as u64) << 32 | HAS_LENGTH | LEN_EXTRA[s - 257] as u64
        };
        s += 1;
    }
    t
};

/// The dense entry of each distance symbol, without its code's bits.
static DENSE_DIST: [u32; 32] = {
    let mut t = [UNASSIGNED as u32; 32];
    let mut s = 0;
    while s < 30 {
        t[s] = (DIST_BASE[s] as u32) << 16 | dist_extra(s);
        s += 1;
    }
    t
};

/// An entry, stored in the buffer as little-endian bytes.
trait Entry: Copy {
    const SIZE: usize;
    fn put(self, t: &mut [u8], at: usize);
}

impl Entry for u32 {
    const SIZE: usize = 4;
    #[inline(always)]
    fn put(self, t: &mut [u8], at: usize) {
        t[at..at + 4].copy_from_slice(&self.to_le_bytes());
    }
}

impl Entry for u64 {
    const SIZE: usize = 8;
    #[inline(always)]
    fn put(self, t: &mut [u8], at: usize) {
        t[at..at + 8].copy_from_slice(&self.to_le_bytes());
    }
}

/// A code's symbols by code length and then by value, and how many codes have
/// each length.
pub(super) struct Order {
    count: [u16; MAX_LEN + 1],
    syms: [u16; LITS],
}

impl Order {
    /// The order of the code whose lengths per symbol are `lens`, 0 for a
    /// symbol without one, or an error if there are more codes than fit.
    pub(super) fn of(lens: &[u8]) -> Result<Order, Fail> {
        let mut count = [0u16; MAX_LEN + 1];
        for &len in lens {
            count[usize::from(len & 15)] += 1;
        }
        count[0] = 0;
        let (mut room, mut at, mut start) = (1i32, 0u16, [0u16; 16]);
        for len in 1..=MAX_LEN {
            room = (room << 1) - i32::from(count[len]);
            if room < 0 {
                return Err(Fail::Codes);
            }
            start[len] = at;
            at += count[len];
        }
        // The symbols without a code go past the others.
        start[0] = at;
        let mut syms = [0u16; LITS];
        for (sym, &len) in lens.iter().enumerate() {
            let at = &mut start[usize::from(len & 15)];
            syms[usize::from(*at).min(LITS - 1)] = sym as u16;
            *at += 1;
        }
        Ok(Order { count, syms })
    }
}

/// The code of `len` bits after `code`, both counted from their first bit
/// down: DEFLATE packs a code from its first bit into the low bits of the
/// stream, so a table index is the code bit-reversed. After the last code of
/// a length comes 0.
#[inline(always)]
fn next(code: usize, len: usize) -> usize {
    let free = !code & ((1 << len) - 1);
    if free == 0 {
        return 0;
    }
    let top = 1 << free.ilog2();
    (code & (top - 1)) | top
}

/// The length of the longest code that shares its first `width` bits with the
/// next one, which has `len`, where `left` codes of each length are to come.
/// They come shortest first and fill the prefix without gaps, so the ones
/// under it are those that fit, counted in codes of the greatest length.
#[inline(always)]
fn longest(left: &[u16; MAX_LEN + 1], len: usize, width: usize) -> usize {
    let mut room = 1usize << (MAX_LEN - width);
    let mut longest = len;
    for (l, &n) in left.iter().enumerate().skip(len).filter(|&(_, &n)| n != 0) {
        longest = l;
        let need = usize::from(n) << (MAX_LEN - l);
        if need >= room {
            break;
        }
        room -= need;
    }
    longest
}

/// Fill the table at byte `base` of `t`, whose primary part is `width` index
/// bits wide, for the code `order`. `entry(sym, bits)` is the entry of a
/// symbol with that many bits of its code left. `sub(bits)` makes room for a
/// subtable for `bits` more bits and returns its first byte, its index width
/// and the link to it; without room this returns false.
///
/// Codes are assigned canonically, shortest first and in symbol order within a
/// length. A code of `len` bits fills every index whose low `len` bits are its
/// reversed code. So the primary part is built by doubling: the codes of each
/// length go into the first `2^len` entries, each once, and before the codes
/// of the next length the filled part is copied above itself. An incomplete
/// code leaves entries that no symbol has, which stay `none`.
#[inline(always)]
fn fill<E: Entry>(
    t: &mut [u8],
    base: usize,
    width: usize,
    order: &Order,
    none: E,
    entry: impl Fn(usize, usize) -> E,
    mut sub: impl FnMut(usize) -> Option<(usize, usize, E)>,
) -> bool {
    let size = E::SIZE;
    let mut filled = 1usize;
    none.put(t, base);
    let (mut code, mut i) = (0usize, 0usize);
    for len in 1..=width {
        let n = usize::from(order.count[len]);
        if n == 0 {
            continue;
        }
        while filled < 1 << len {
            t.copy_within(base..base + size * filled, base + size * filled);
            filled <<= 1;
        }
        for &sym in &order.syms[i..i + n] {
            entry(usize::from(sym), len).put(t, base + size * code);
            code = next(code, len);
        }
        i += n;
    }
    while filled < 1 << width {
        t.copy_within(base..base + size * filled, base + size * filled);
        filled <<= 1;
    }
    // The longer codes, those with one prefix after one another.
    let (mut prefix, mut at, mut wide) = (usize::MAX, 0, 0);
    let mut left = order.count;
    for len in width + 1..=MAX_LEN {
        for _ in 0..order.count[len] {
            let sym = usize::from(order.syms[i]);
            i += 1;
            if code & ((1 << width) - 1) != prefix {
                prefix = code & ((1 << width) - 1);
                let Some((from, index, link)) = sub(longest(&left, len, width) - width) else { return false };
                (at, wide) = (from, index);
                for k in 0..1 << wide {
                    none.put(t, at + size * k);
                }
                link.put(t, base + size * prefix);
            }
            let e = entry(sym, len - width);
            let mut k = code >> width;
            while k < 1 << wide {
                e.put(t, at + size * k);
                k += 1 << (len - width);
            }
            left[len] -= 1;
            code = next(code, len);
        }
    }
    true
}

/// Build the lanes' tables. Returns false for a code that needs more
/// subtables than there is room for.
pub(super) fn for_lanes(tab: &mut Buffer, lits: &Order, dists: &Order) -> bool {
    let t = &mut tab[PAD..];
    let mut chunk = SUBS;
    END.put(t, HALT);
    let entry = |e: u32, bits: usize| if e == NO_CODE { e } else { e + bits as u32 };
    let mut sub = |chunks: usize, width: usize, primary: usize| {
        let at = 256 * chunk + width;
        chunk += chunks;
        (chunk < CHUNKS).then_some((at, width, OTHER | primary as u32 | (at as u32) << 16))
    };
    fill(t, START, LIT_BITS, lits, NO_CODE, |s, k| entry(LANE_LIT[s], k), |_| sub(1, LIT_SUB_BITS, LIT_BITS))
        && fill(
            t,
            DISTANCE,
            DIST_BITS,
            dists,
            NO_CODE,
            |s, k| entry(LANE_DIST[s], k),
            |_| sub(3, DIST_SUB_BITS, DIST_BITS),
        )
}

/// Build the dense loop's tables. With `merged`, a literal's entries take the
/// length after it too, where both fit the index. Returns how many entries of
/// the primary part hold a literal and no length, or 0 without `merged`.
pub(super) fn for_dense(tab: &mut Buffer, lits: &Order, dists: &Order, lens: &[u8], merged: bool) -> usize {
    let mut free = 1 << LIT_BITS;
    let entry = |sym: usize, bits: usize| {
        let (e, bits) = (DENSE_LIT[sym], bits as u64);
        match e & (HAS_LENGTH | UNASSIGNED) {
            HAS_LENGTH => e + (bits << 16 | bits),
            UNASSIGNED => e,
            _ => e + bits,
        }
    };
    let ok = fill(&mut tab[..], 0, LIT_BITS, lits, UNASSIGNED, entry, |bits| {
        let at = free;
        free += 1 << bits;
        let link = LINK | LIT_BITS as u64 | (bits as u64) << 16 | (at as u64) << 32;
        (free <= LIT_ENTRIES).then_some((8 * at, bits, link))
    });
    assert!(ok, "a literal/length code fits");
    let alone = if merged { merge(tab, lits, lens) } else { 0 };
    let t = &mut tab[DISTANCES..];
    let mut free = 2 * NO_DISTANCE;
    for i in NO_DISTANCE..2 * NO_DISTANCE {
        (16u32 << 16).put(t, 4 * i);
    }
    let entry = |sym: usize, bits: usize| {
        let (e, bits) = (DENSE_DIST[sym], bits as u32);
        if e & UNASSIGNED as u32 != 0 { e } else { e + (bits << 12 | bits) }
    };
    let ok = fill(t, 0, DIST_BITS, dists, UNASSIGNED as u32, entry, |bits| {
        let at = free;
        free += 1 << bits;
        let link = LINK as u32 | DIST_BITS as u32 | (bits as u32) << 12 | (at as u32) << 16;
        (free <= DIST_ENTRIES).then_some((4 * at, bits, link))
    });
    assert!(ok, "a distance code fits");
    alone
}

/// Give each literal's entries of the dense primary part the length after it,
/// where both fit the index. Returns how many entries are left that hold a
/// literal and no length.
///
/// The entries of a literal of `n` bits differ in the bits after it, so the
/// one with `k` there takes entry `k` as built.
#[inline(never)]
fn merge(tab: &mut Buffer, order: &Order, lens: &[u8]) -> usize {
    let t = tab[..8 << LIT_BITS].as_chunks_mut::<8>().0;
    let lengths = lens.get(257..).unwrap_or(&[]);
    let Some(least) = lengths.iter().filter(|&&l| l != 0).min().map(|&l| usize::from(l)) else {
        return 1 << LIT_BITS;
    };
    let (mut code, mut i, mut alone) = (0, 0, 0);
    // The entries as built, as far as a literal's own bits leave an index.
    let mut single = [0u64; 1 << (LIT_BITS - 1)];
    let mut copied = false;
    for n in 1..=LIT_BITS {
        for &sym in &order.syms[i..i + usize::from(order.count[n])] {
            if sym < 256 {
                let own = 1usize << (LIT_BITS - n);
                alone += own;
                if n + least <= LIT_BITS {
                    if !copied {
                        copied = true;
                        for (to, from) in single.iter_mut().zip(&t[..own]) {
                            *to = u64::from_le_bytes(*from);
                        }
                    }
                    let lit = u64::from(sym) << 48;
                    let before = (n as u64) << 16 | n as u64 | lit | HAS_LITERAL;
                    let only = lit | ONE_LITERAL | n as u64;
                    let room = (LIT_BITS - n) as u64;
                    let mut fit = 0;
                    for (k, &e) in single[..own].iter().enumerate() {
                        let ok = e & HAS_LENGTH != 0 && e >> 16 & 63 <= room;
                        fit += usize::from(ok);
                        let e = if ok { e + before } else { only };
                        t[(code | k << n) & ((1 << LIT_BITS) - 1)] = e.to_le_bytes();
                    }
                    alone -= fit;
                }
            }
            code = next(code, n);
        }
        i += usize::from(order.count[n]);
    }
    alone
}
