// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Four literal streams decoded by eight lanes.
//!
//! A Huffman stream can be entered at any bit. Decoding from a wrong point
//! gives wrong symbols at first, but the code boundaries it finds soon fall
//! on the true ones, and from there its symbols are the stream's. So each
//! stream gets a front lane, started at an estimate of where the stream will be
//! once its own lane has decoded a leg, and the eight lanes decode a leg
//! together, each into a tray of its own: twice the lookups in flight.
//!
//! Then each front lane's code boundaries are worked out again from the
//! lengths of its symbols. Where one falls exactly where the stream's lane
//! stopped, the front lane's symbols from there on are the stream's next
//! ones, since decoding from one bit gives one sequence of symbols, and the
//! stream goes on from where the front lane stopped. Where none does within
//! a few symbols, the stream's lane goes on alone and the front lane's leg
//! is dropped. Either way the symbols kept are the ones a single lane reads.

use crate::bits::Backward;
use crate::huffman::{Huffman, PEEK, TABLE};
#[cfg(test)]
use std::cell::Cell;

/// Lookups between two reloads: five codes of up to 11 bits use at most 55
/// of the 56 bits a reload leaves above the mark.
const PER_RELOAD: usize = 5;

/// The most rounds of a leg through the one-symbol table.
const ROUNDS: usize = if cfg!(target_arch = "aarch64") { 128 } else { 192 };

/// The fewest rounds of a leg that gain on the four-lane rounds.
const ROUNDS_LEAST: usize = 24;

/// The most rounds of a leg through the two-symbol table, whose lookups give
/// up to two symbols each.
const ROUNDS_TWO: usize = 64;

/// How many symbols before the stream lane's expected stop the front lane
/// starts, so that it has locked onto the code boundaries by the time the
/// two join.
const MARGIN: usize = 24;

/// [`MARGIN`] of a leg through the two-symbol table.
const MARGIN_TWO: usize = 56;

/// Symbols the stream lane may decode past its leg to reach a boundary of
/// the front lane.
const REACH: usize = 64;

/// The most symbols a leg gives a lane: a two-symbol lookup moves its lane
/// on by its count masked to two bits, so at most 3, whatever the entry.
const LEG_MOST: usize = max(ROUNDS * PER_RELOAD, 3 * ROUNDS_TWO * PER_RELOAD);

/// A lane's tray: its leg, the reach, and the second byte a two-symbol
/// lookup writes past its last symbol.
const TRAY: usize = LEG_MOST + REACH + 2;

/// Whether the stream lanes of a leg write straight to their segments, and
/// only the front lanes to trays.
const DIRECT: bool = cfg!(all(target_arch = "aarch64", not(petunia_force_scalar), not(miri)));

/// The trays a leg needs, the front lanes' last.
const TRAYS: usize = if DIRECT { 4 } else { 8 };

const fn max(a: usize, b: usize) -> usize {
    if a > b { a } else { b }
}

/// Whether segments of `seg` symbols take legs, through the two-symbol table
/// if `two`. On x86-64 a two-symbol leg's eight places, eight words and
/// eight pointers spill out of the 16 registers, and its legs measured
/// slower than the four-lane rounds; there only one-symbol trees take them.
pub(crate) fn pays(seg: usize, two: bool) -> bool {
    !(two && cfg!(target_arch = "x86_64")) && seg >= 2 * ROUNDS_LEAST * PER_RELOAD + REACH
}

/// A lane: the unused bits of its word at the top, above a mark bit whose
/// trailing zeros count the word's bits used, and where the word starts in
/// the stream.
#[derive(Clone, Copy)]
struct Lane {
    bits: u64,
    at: usize,
}

impl Lane {
    /// The lane that has `left` bits of `src` still to read; `64 <= left`
    /// and `left <= 8 * src.len()`. Its word has at most 7 bits used.
    fn with_left(src: &[u8], left: usize) -> Lane {
        let at = (left - 57) / 8;
        let used = (8 * at + 64 - left) as u32;
        Lane { bits: (crate::bits::le64(src, at) | 1) << used, at }
    }

    /// The bits of the stream still to read.
    fn left(self) -> usize {
        8 * self.at + 64 - self.bits.trailing_zeros() as usize
    }

    /// One symbol through the one-symbol table, whose entry's low byte is
    /// the code's length, at most 11.
    #[inline(always)]
    fn symbol(&mut self, table: &[u16; TABLE]) -> u8 {
        let e = table[(self.bits >> (64 - PEEK)) as usize];
        self.bits <<= e & 63;
        (e >> 8) as u8
    }
}

/// Decode the four streams `s` into the segments `out` by legs of eight
/// lanes, through the two-symbol table if `two`, while each has enough
/// symbols left for a leg. Leaves each reader where its stream goes on and returns the
/// symbols each segment received. Every segment is as long as [`pays`] asks.
#[inline(always)]
pub(crate) fn run<const KERNEL: bool>(
    huf: &Huffman,
    two: bool,
    s: &mut [Backward<'_>; 4],
    out: &mut [&mut [u8]; 4],
) -> [usize; 4] {
    if two { legs::<true, KERNEL>(huf, s, out) } else { legs::<false, KERNEL>(huf, s, out) }
}

#[inline(always)]
fn legs<const TWO: bool, const KERNEL: bool>(
    huf: &Huffman,
    s: &mut [Backward<'_>; 4],
    out: &mut [&mut [u8]; 4],
) -> [usize; 4] {
    let srcs = [0, 1, 2, 3].map(|k| s[k].src());
    let mut done = [0usize; 4];
    let lanes = [0, 1, 2, 3].map(|k| match usize::try_from(s[k].bits_left()) {
        Ok(left) if left >= 64 && left <= 8 * srcs[k].len() => Some(Lane::with_left(srcs[k], left)),
        _ => None,
    });
    if lanes.iter().any(Option::is_none) {
        return done;
    }
    let mut lanes = lanes.map(Option::unwrap);
    // The symbols a leg is expected to give, in 1/TABLE: each of a table's
    // entries stands for an equally likely pattern, so a two-symbol lookup
    // gives `1 + doubles / TABLE` symbols on average.
    let per_lookup = if TWO { TABLE + huf.doubles } else { TABLE };
    let mut trays = [[0u8; TRAY]; TRAYS];
    loop {
        // A leg gives a stream the symbols of its two lanes, which should
        // stop short of the segment's end; its own lane's always do. And the
        // front lane has the input for the most that its rounds can use, past
        // what the stream's lane is expected to.
        let mut rounds = if TWO { ROUNDS_TWO } else { ROUNDS };
        for k in 0..4 {
            let (rest, left) = (out[k].len() - done[k], lanes[k].left());
            if rest < 2 * ROUNDS_LEAST * PER_RELOAD {
                return finish(s, &lanes, done);
            }
            let room = (rest - REACH) * TABLE / (2 * PER_RELOAD * per_lookup);
            // In 64 bits, since a block's bits by a table's entries pass 32.
            let used = (PER_RELOAD * per_lookup) as u64 * left as u64 / (TABLE * rest) as u64;
            let input = left.saturating_sub(128) / (56 + used as usize);
            rounds = rounds.min(room).min(input);
        }
        if rounds < ROUNDS_LEAST {
            return finish(s, &lanes, done);
        }
        let expected = rounds * PER_RELOAD * per_lookup;
        // Each front lane starts where its stream is expected to be a leg
        // on, less the margin, by the stream's bits per symbol still to read.
        let mut eight = [lanes[0], lanes[1], lanes[2], lanes[3], lanes[0], lanes[1], lanes[2], lanes[3]];
        let mut starts = [0usize; 4];
        for k in 0..4 {
            let left = lanes[k].left();
            let symbols = (expected / TABLE).saturating_sub(if TWO { MARGIN_TWO } else { MARGIN });
            let span = (symbols as u64 * left as u64 / (out[k].len() - done[k]) as u64) as usize;
            if left < span + 64 {
                return finish(s, &lanes, done);
            }
            starts[k] = left - span;
            // Tests move the front lanes off, so that some never join.
            #[cfg(test)]
            {
                starts[k] = starts[k].saturating_sub(tests::SKEW.with(Cell::get)).max(64 + span);
            }
            eight[4 + k] = Lane::with_left(srcs[k], starts[k]);
        }
        // A round moves a lane's word back at most 7 bytes.
        if eight.iter().any(|lane| lane.at < 7 * rounds) {
            break;
        }
        let words = [0, 1, 2, 3, 0, 1, 2, 3].map(|k| srcs[k].as_ptr());
        #[cfg(test)]
        tests::LEGS.with(|legs| legs.set(legs.get() + [1, 1 << 32][usize::from(TWO)]));
        // SAFETY: every lane's word is at least `7 * rounds` bytes into its
        // stream, and a tray holds a leg.
        #[allow(unsafe_code)]
        let counts = unsafe {
            let mut to = [core::ptr::null_mut::<u8>(); 8];
            let tray = trays.as_mut_ptr();
            for k in 0..4 {
                to[k] = if DIRECT { out[k][done[k]..].as_mut_ptr() } else { tray.add(k).cast() };
                to[4 + k] = tray.add(TRAYS - 4 + k).cast();
            }
            if TWO {
                leg_two(&huf.pair, &mut eight, words, to, rounds)
            } else {
                leg::<KERNEL>(&huf.table, &mut eight, words, to, rounds)
            }
        };
        let met = if TWO {
            let at = [0, 1, 2, 3].map(|k| eight[k].left());
            let least = counts[4..].iter().fold(usize::MAX, |least, &n| least.min(n));
            meet(huf, &trays[TRAYS - 4..], at, starts, least)
        } else {
            [None; 4]
        };
        for k in 0..4 {
            let (own, front) = trays.split_at_mut(TRAYS - 4);
            let own = if DIRECT { &mut out[k][done[k]..] } else { &mut own[k][..] };
            let (a, b) = ((eight[k], own, counts[k]), (eight[4 + k], &front[k][..counts[4 + k]], starts[k]));
            let (own_lane, kept, from) =
                if met[k].is_some() { (a.0, a.2, met[k]) } else { join::<TWO>(huf, srcs[k], a, b) };
            // A front lane that went past the segment's end is dropped with
            // one that never joined.
            let from = from.filter(|from| kept + counts[4 + k] - from <= out[k].len() - done[k]);
            let lane = if from.is_some() { eight[4 + k] } else { own_lane };
            #[cfg(test)]
            tests::JOINED.with(|joined| joined.set(joined.get() + [1 << 32, 1][usize::from(from.is_some())]));
            if !DIRECT {
                out[k][done[k]..done[k] + kept].copy_from_slice(&trays[k][..kept]);
            }
            done[k] += kept;
            if let Some(from) = from {
                let n = counts[4 + k] - from;
                out[k][done[k]..done[k] + n].copy_from_slice(&trays[TRAYS - 4 + k][from..counts[4 + k]]);
                done[k] += n;
            }
            // A leg starts from a word with at most 7 bits used, which the
            // reach may have passed.
            lanes[k] = Lane::with_left(srcs[k], lane.left());
        }
    }
    finish(s, &lanes, done)
}

/// Leave each reader where its stream lane is, with its whole used bytes
/// behind it, as the four-lane rounds take it.
fn finish(s: &mut [Backward<'_>; 4], lanes: &[Lane; 4], done: [usize; 4]) -> [usize; 4] {
    for k in 0..4 {
        s[k].seek(lanes[k].at, lanes[k].bits.trailing_zeros());
        s[k].reload();
    }
    done
}

/// A leg of the eight lanes through the one-symbol table, each lane's
/// symbols into its tray, returning how many each wrote. The lanes carry
/// bare pointers to their words, so the eight words and pointers are eight the
/// loop holds.
///
/// # Safety
///
/// `words[l]` is the start of lane `l`'s stream, and each lane's word is at
/// least `7 * rounds` bytes into it. Each of `to` may write
/// `PER_RELOAD * rounds` bytes, and with `KERNEL` on x86-64 they lie `TRAY`
/// bytes apart. `rounds` is not 0.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn leg<const KERNEL: bool>(
    table: &[u16; TABLE],
    lanes: &mut [Lane; 8],
    words: [*const u8; 8],
    to: [*mut u8; 8],
    rounds: usize,
) -> [usize; 8] {
    let bits = lanes.map(|lane| lane.bits);
    // SAFETY: each word is in its stream.
    let at = [0, 1, 2, 3, 4, 5, 6, 7].map(|l| unsafe { words[l].add(lanes[l].at) });
    let mut put_back = |bits: [u64; 8], at: [*const u8; 8]| {
        for l in 0..8 {
            lanes[l] = Lane { bits: bits[l], at: at[l].addr() - words[l].addr() };
        }
        [rounds * PER_RELOAD; 8]
    };
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar), not(miri)))]
    {
        let mut c = crate::legs::Eight::new(bits, at, to);
        // SAFETY: the caller's.
        unsafe { crate::legs::one(&mut c, table, rounds) };
        put_back(c.bits, c.at)
    }
    #[cfg(not(all(target_arch = "aarch64", not(petunia_force_scalar), not(miri))))]
    {
        #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
        if KERNEL {
            // SAFETY: a tray holds a leg.
            let end = unsafe { to[0].add(rounds * PER_RELOAD) };
            let mut c = crate::lanes::One { bits, at, table, to: to[0], end };
            // SAFETY: the caller's, and the trays lie one after another.
            unsafe { crate::lanes::one::<TRAY>(&mut c) };
            return put_back(c.bits, c.at);
        }
        let (mut bits, mut at) = (bits, at);
        for round in 0..rounds {
            for step in 0..PER_RELOAD {
                for l in 0..8 {
                    let e = table[(bits[l] >> (64 - PEEK)) as usize];
                    bits[l] <<= e & 63;
                    // SAFETY: `round * PER_RELOAD + step` is below a leg, so
                    // the byte is in lane `l`'s tray.
                    unsafe { *to[l].add(round * PER_RELOAD + step) = (e >> 8) as u8 };
                }
            }
            // SAFETY: the caller's.
            unsafe { reload(&mut bits, &mut at) };
        }
        put_back(bits, at)
    }
}

/// [`leg`] through the two-symbol table: a lookup writes two bytes at its
/// lane's place in the tray and moves it on by the entry's count, so each
/// lane keeps a place of its own.
///
/// # Safety
///
/// As for [`leg`], with twice the bytes to write.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn leg_two(
    pair: &[[u8; 4]; TABLE],
    lanes: &mut [Lane; 8],
    words: [*const u8; 8],
    to: [*mut u8; 8],
    rounds: usize,
) -> [usize; 8] {
    let bits = lanes.map(|lane| lane.bits);
    // SAFETY: each word is in its stream.
    let at = [0, 1, 2, 3, 4, 5, 6, 7].map(|l| unsafe { words[l].add(lanes[l].at) });
    let mut put_back = |bits: [u64; 8], at: [*const u8; 8], end: [*mut u8; 8]| {
        for l in 0..8 {
            lanes[l] = Lane { bits: bits[l], at: at[l].addr() - words[l].addr() };
        }
        [0, 1, 2, 3, 4, 5, 6, 7].map(|l| end[l].addr() - to[l].addr())
    };
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar), not(miri)))]
    {
        let mut c = crate::legs::Eight::new(bits, at, to);
        // SAFETY: the caller's.
        unsafe { crate::legs::two(&mut c, pair, rounds) };
        put_back(c.bits, c.at, c.to)
    }
    #[cfg(not(all(target_arch = "aarch64", not(petunia_force_scalar), not(miri))))]
    {
        let (mut bits, mut at, mut place) = (bits, at, to);
        for _ in 0..rounds {
            for _ in 0..PER_RELOAD {
                for l in 0..8 {
                    let e = u32::from_le_bytes(pair[(bits[l] >> (64 - PEEK)) as usize]);
                    // SAFETY: a lookup moves its place on at most 3 and writes
                    // 2 bytes there, so a leg's `3 * ROUNDS_TWO * PER_RELOAD`
                    // and the two bytes after stay in the tray.
                    unsafe {
                        place[l].cast::<[u8; 2]>().write_unaligned(crate::huffman::symbols(e));
                        place[l] = place[l].add(crate::huffman::holds(e));
                    }
                    bits[l] <<= e & 63;
                }
            }
            // SAFETY: the caller's.
            unsafe { reload(&mut bits, &mut at) };
        }
        put_back(bits, at, place)
    }
}

/// Move each lane's word back over the whole bytes it used.
///
/// # Safety
///
/// A round uses at most 62 bits of a word, so a word moves back at most 7
/// bytes; each must stay in its stream.
#[cfg(not(all(target_arch = "aarch64", not(petunia_force_scalar), not(miri))))]
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn reload(bits: &mut [u64; 8], at: &mut [*const u8; 8]) {
    for l in 0..8 {
        let used = bits[l].trailing_zeros();
        // SAFETY: the caller's.
        unsafe {
            at[l] = at[l].sub((used >> 3) as usize);
            bits[l] = (u64::from_le_bytes(at[l].cast::<[u8; 8]>().read_unaligned()) | 1) << (used & 7);
        }
    }
}

/// Where each front lane's symbols go on from its stream lane's stop, for the
/// streams whose two lanes meet there: the front lane's boundaries down to
/// the stop, of all four side by side, with no branch on any of them. `at` is
/// the bits each stream lane has left and `starts` those each front lane
/// started with; every front tray holds `least` symbols.
#[inline(always)]
fn meet(huf: &Huffman, fronts: &[[u8; TRAY]], at: [usize; 4], starts: [usize; 4], least: usize) -> [Option<usize>; 4] {
    const STEP: usize = 8;
    let [f0, f1, f2, f3] = fronts else { return [None; 4] };
    let (mut left, mut next) = (starts.map(|s| s as i64), [0usize; 4]);
    let at = at.map(|a| a as i64);
    let steps = f0
        .as_chunks::<STEP>()
        .0
        .iter()
        .zip(f1.as_chunks::<STEP>().0)
        .zip(f2.as_chunks::<STEP>().0)
        .zip(f3.as_chunks::<STEP>().0);
    for (((a, b), c), d) in steps.take(least.min(2 * REACH) / STEP) {
        for i in 0..STEP {
            for (k, f) in [a, b, c, d].into_iter().enumerate() {
                let len = i64::from(huf.code_len[usize::from(f[i])]);
                let more = left[k] > at[k];
                left[k] -= if more { len } else { 0 };
                next[k] += usize::from(more);
            }
        }
        if (0..4).all(|k| left[k] <= at[k]) {
            break;
        }
    }
    [0, 1, 2, 3].map(|k| (left[k] == at[k]).then_some(next[k]))
}

/// Where a stream lane joins its front lane. The first tuple is the stream
/// lane, its tray, and the symbols in it; the second is the front lane, its
/// symbols, and the bits it started with left. Returns the lane the stream
/// goes on with, the stream lane's symbols to keep, and, if the two joined,
/// where the front lane's symbols to keep begin. The stream lane decodes on
/// into its tray while the front lane's boundaries lie beyond it, up to
/// [`REACH`] symbols.
#[inline(always)]
fn join<const TWO: bool>(
    huf: &Huffman,
    src: &[u8],
    (mut a, own, mut kept): (Lane, &mut [u8], usize),
    (_, front, start): (Lane, &[u8], usize),
) -> (Lane, usize, Option<usize>) {
    let (limit, mut at, mut boundary, mut next) = (kept + REACH, a.left(), start, 0);
    loop {
        while boundary > at && next < front.len() {
            boundary -= usize::from(huf.code_len[usize::from(front[next])]);
            next += 1;
        }
        if boundary == at {
            return (a, kept, Some(next));
        }
        if boundary > at || kept == limit {
            return (a, kept, None);
        }
        // The front lane's next boundary lies behind the stream lane's
        // position: the stream lane decodes another symbol.
        let used = a.bits.trailing_zeros();
        if used > 63 - PEEK {
            let back = (used >> 3) as usize;
            if back > a.at {
                return (a, kept, None);
            }
            a.at -= back;
            a.bits = (crate::bits::le64(src, a.at) | 1) << (used & 7);
        }
        own[kept] = if TWO {
            let s = crate::huffman::symbols(u32::from_le_bytes(huf.pair[(a.bits >> (64 - PEEK)) as usize]))[0];
            a.bits <<= huf.code_len[usize::from(s)] & 63;
            s
        } else {
            a.symbol(&huf.table)
        };
        kept += 1;
        at = a.left();
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::Cell;

    std::thread_local! {
        /// Legs run: one-symbol legs in the low half, two-symbol legs in the high.
        pub(crate) static LEGS: Cell<u64> = const { Cell::new(0) };
        /// Front lanes joined in the low half, dropped in the high.
        pub(crate) static JOINED: Cell<u64> = const { Cell::new(0) };
        /// Bits to move each front lane's start on by, past its estimate.
        pub(crate) static SKEW: Cell<usize> = const { Cell::new(0) };
    }

    /// Front lanes started far off their estimate are dropped, and the
    /// symbols are still the stream's.
    #[test]
    fn front_lanes_that_never_join_are_dropped() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        JOINED.with(|joined| joined.set(0));
        let all_bits: &[u32] = if cfg!(miri) { &[8] } else { &[6, 7, 8] };
        for &bits in all_bits {
            for shape in 0..3 {
                let mask = (1u64 << bits) - 1;
                let data: Vec<u8> = (0..if cfg!(miri) { 24_000 } else { 120_000 })
                    .map(|_| {
                        let r = next();
                        let v = match shape {
                            0 => r & mask,
                            1 => r & (r >> 17) & mask,
                            _ => (r & mask) % (1 + (r >> 40) % (mask + 1)),
                        };
                        v as u8
                    })
                    .collect();
                let frame = crate::encode(&data, 3, false);
                for skew in [0, 3, 97, 1500, 9000] {
                    SKEW.with(|s| s.set(skew));
                    let got = crate::decode_to_vec(&frame, 1 << 20).unwrap();
                    assert_eq!(got, data, "bits {bits}, shape {shape}, skew {skew}");
                }
            }
        }
        SKEW.with(|s| s.set(0));
        let joined = JOINED.with(Cell::get);
        assert!(joined >> 32 > 0, "some front lanes were dropped");
        assert!(joined & 0xFFFF_FFFF > 0, "some joined");
    }

    /// Long literal sections, from byte distributions with long codes and
    /// with short ones, round-trip through the encoder and the legs.
    #[test]
    fn long_literal_sections_decode_through_the_legs() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        LEGS.with(|legs| legs.set(0));
        JOINED.with(|joined| joined.set(0));
        let all_bits: &[u32] = if cfg!(miri) { &[3, 8] } else { &[2, 3, 4, 5, 6, 7, 8] };
        for &bits in all_bits {
            for shape in 0..3 {
                let mask = (1u64 << bits) - 1;
                let data: Vec<u8> = (0..if cfg!(miri) { 24_000 } else { 120_000 })
                    .map(|_| {
                        let r = next();
                        let v = match shape {
                            0 => r & mask,
                            1 => r & (r >> 17) & mask,
                            _ => (r & mask) % (1 + (r >> 40) % (mask + 1)),
                        };
                        v as u8
                    })
                    .collect();
                let frame = crate::encode(&data, 3, false);
                assert_eq!(crate::decode_to_vec(&frame, 1 << 20).unwrap(), data, "bits {bits}, shape {shape}");
            }
        }
        let (legs, joined) = (LEGS.with(Cell::get), JOINED.with(Cell::get));
        assert!(legs & 0xFFFF_FFFF > 0, "one-symbol legs ran");
        if cfg!(not(target_arch = "x86_64")) {
            assert!(legs >> 32 > 0, "two-symbol legs ran");
        }
        assert!(joined & 0xFFFF_FFFF > 0, "front lanes joined");
    }
}
