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

/// Rounds of a leg through the one-symbol table.
const ROUNDS: usize = 128;

/// Rounds of a leg through the two-symbol table, whose lookups give up to
/// two symbols each.
const ROUNDS_TWO: usize = 64;

/// How many symbols before the stream lane's expected stop the front lane
/// starts, so that it has locked onto the code boundaries by the time the
/// two join.
const MARGIN: usize = 24;

/// Symbols the stream lane may decode past its leg to reach a boundary of
/// the front lane.
const REACH: usize = 64;

/// The most symbols a leg gives a lane: a two-symbol lookup moves its lane
/// on by its count masked to two bits, so at most 3, whatever the entry.
const LEG_MOST: usize = max(ROUNDS * PER_RELOAD, 3 * ROUNDS_TWO * PER_RELOAD);

/// A lane's tray: its leg, the reach, and the second byte a two-symbol
/// lookup writes past its last symbol.
const TRAY: usize = LEG_MOST + REACH + 2;

const fn max(a: usize, b: usize) -> usize {
    if a > b { a } else { b }
}

/// A stream takes another leg while it has this many symbols left, so the
/// two legs and the reach it may keep stay inside its segment.
const fn enough(two: bool) -> usize {
    2 * if two { 3 * ROUNDS_TWO * PER_RELOAD } else { ROUNDS * PER_RELOAD } + REACH
}

/// Whether segments of `seg` symbols take legs, through the two-symbol table
/// if `two`. On x86-64 a two-symbol leg's eight places, eight words and
/// eight pointers spill out of the 16 registers, and its legs measured
/// slower than the four-lane rounds; there only one-symbol trees take them.
pub(crate) fn pays(seg: usize, two: bool) -> bool {
    !(two && cfg!(target_arch = "x86_64")) && seg >= enough(two) + ROUNDS * PER_RELOAD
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
pub(crate) fn run(huf: &Huffman, two: bool, s: &mut [Backward<'_>; 4], out: &mut [&mut [u8]; 4]) -> [usize; 4] {
    if two { legs::<true>(huf, s, out) } else { legs::<false>(huf, s, out) }
}

#[inline(always)]
fn legs<const TWO: bool>(huf: &Huffman, s: &mut [Backward<'_>; 4], out: &mut [&mut [u8]; 4]) -> [usize; 4] {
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
    let rounds = if TWO { ROUNDS_TWO } else { ROUNDS };
    // The symbols a leg is expected to give, in 1/TABLE: each of a table's
    // entries stands for an equally likely pattern, so a two-symbol lookup
    // gives `1 + doubles / TABLE` symbols on average.
    let per_lookup = if TWO { TABLE + huf.doubles } else { TABLE };
    let expected = rounds * PER_RELOAD * per_lookup;
    let mut trays = [[0u8; TRAY]; 8];
    while (0..4).all(|k| out[k].len() - done[k] >= enough(TWO)) {
        // Each front lane starts where its stream is expected to be a leg
        // on, less the margin, by the stream's bits per symbol still to read.
        let mut eight = [lanes[0], lanes[1], lanes[2], lanes[3], lanes[0], lanes[1], lanes[2], lanes[3]];
        let mut starts = [0usize; 4];
        for k in 0..4 {
            let left = lanes[k].left();
            let symbols = (expected / TABLE).saturating_sub(MARGIN);
            let span = symbols * left / (out[k].len() - done[k]);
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
            if TWO { leg_two(&huf.pair, &mut eight, words, &mut trays) } else { leg(&huf.table, &mut eight, words, &mut trays) }
        };
        for k in 0..4 {
            let (own, front) = trays.split_at_mut(4);
            let (a, b) = ((eight[k], &mut own[k], counts[k]), (eight[4 + k], &front[k][..counts[4 + k]], starts[k]));
            let (lane, kept, from) = join(&huf.table, &huf.code_len, srcs[k], a, b);
            #[cfg(test)]
            tests::JOINED.with(|joined| joined.set(joined.get() + [1 << 32, 1][usize::from(from.is_some())]));
            out[k][done[k]..done[k] + kept].copy_from_slice(&own[k][..kept]);
            done[k] += kept;
            if let Some(from) = from {
                let n = counts[4 + k] - from;
                out[k][done[k]..done[k] + n].copy_from_slice(&front[k][from..counts[4 + k]]);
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
/// least `7 * ROUNDS` bytes into it.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn leg(table: &[u16; TABLE], lanes: &mut [Lane; 8], words: [*const u8; 8], trays: &mut [[u8; TRAY]; 8]) -> [usize; 8] {
    let mut bits = lanes.map(|lane| lane.bits);
    // SAFETY: each word is in its stream.
    let mut at = [0, 1, 2, 3, 4, 5, 6, 7].map(|l| unsafe { words[l].add(lanes[l].at) });
    let to = trays.as_mut_ptr().cast::<u8>();
    for round in 0..ROUNDS {
        for step in 0..PER_RELOAD {
            for l in 0..8 {
                let e = table[(bits[l] >> (64 - PEEK)) as usize];
                bits[l] <<= e & 63;
                // SAFETY: `round * PER_RELOAD + step` is below a leg, so the
                // byte is in lane `l`'s tray.
                unsafe { *to.add(l * TRAY + round * PER_RELOAD + step) = (e >> 8) as u8 };
            }
        }
        // SAFETY: the caller's.
        unsafe { reload(&mut bits, &mut at) };
    }
    for l in 0..8 {
        lanes[l] = Lane { bits: bits[l], at: at[l].addr() - words[l].addr() };
    }
    [ROUNDS * PER_RELOAD; 8]
}

/// [`leg`] through the two-symbol table: a lookup writes two bytes at its
/// lane's place in the tray and moves it on by the entry's count, so each
/// lane keeps a place of its own.
///
/// # Safety
///
/// As for [`leg`], with `7 * ROUNDS_TWO` bytes.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn leg_two(pair: &[[u8; 4]; TABLE], lanes: &mut [Lane; 8], words: [*const u8; 8], trays: &mut [[u8; TRAY]; 8]) -> [usize; 8] {
    let mut bits = lanes.map(|lane| lane.bits);
    // SAFETY: each word is in its stream.
    let mut at = [0, 1, 2, 3, 4, 5, 6, 7].map(|l| unsafe { words[l].add(lanes[l].at) });
    let base = trays.as_mut_ptr().cast::<u8>();
    // SAFETY: each place starts its lane's tray.
    let mut to = [0, 1, 2, 3, 4, 5, 6, 7].map(|l| unsafe { base.add(l * TRAY) });
    for _ in 0..ROUNDS_TWO {
        for _ in 0..PER_RELOAD {
            for l in 0..8 {
                let e = u32::from_le_bytes(pair[(bits[l] >> (64 - PEEK)) as usize]);
                // SAFETY: a lookup moves its place on at most 3 and writes 2
                // bytes there, so a leg's `3 * ROUNDS_TWO * PER_RELOAD` and
                // the two bytes after stay in the tray.
                unsafe {
                    to[l].cast::<[u8; 2]>().write_unaligned((e as u16).to_le_bytes());
                    to[l] = to[l].add((e >> 24 & 3) as usize);
                }
                bits[l] <<= (e >> 16) & 63;
            }
        }
        // SAFETY: the caller's.
        unsafe { reload(&mut bits, &mut at) };
    }
    for l in 0..8 {
        lanes[l] = Lane { bits: bits[l], at: at[l].addr() - words[l].addr() };
    }
    [0, 1, 2, 3, 4, 5, 6, 7].map(|l| to[l].addr() - base.addr() - l * TRAY)
}

/// Move each lane's word back over the whole bytes it used.
///
/// # Safety
///
/// A round uses at most 62 bits of a word, so a word moves back at most 7
/// bytes; each must stay in its stream.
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

/// Where a stream lane joins its front lane. The first tuple is the stream
/// lane, its tray, and the symbols in it; the second is the front lane, its
/// symbols, and the bits it started with left. Returns the lane the stream
/// goes on with, the stream lane's symbols to keep, and, if the two joined,
/// where the front lane's symbols to keep begin. The stream lane decodes on
/// into its tray while the front lane's boundaries lie beyond it, up to
/// [`REACH`] symbols.
#[inline(always)]
fn join(
    table: &[u16; TABLE],
    code_len: &[u8; 256],
    src: &[u8],
    (mut a, own, mut kept): (Lane, &mut [u8; TRAY], usize),
    (b, front, start): (Lane, &[u8], usize),
) -> (Lane, usize, Option<usize>) {
    let (limit, mut at, mut boundary, mut next) = (kept + REACH, a.left(), start, 0);
    loop {
        while boundary > at && next < front.len() {
            boundary -= usize::from(code_len[usize::from(front[next])]);
            next += 1;
        }
        if boundary == at {
            return (b, kept, Some(next));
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
        own[kept] = a.symbol(table);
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
