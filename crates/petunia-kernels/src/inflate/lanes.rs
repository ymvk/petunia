// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The lanes: several places of a block's symbols decoded at once, to tokens.
//!
//! A *leg* starts every lane at the output of a guess: the first at the next
//! symbol, and each of the others as many bits further as the lanes' tokens
//! took lately. A lane decodes a fixed number of tokens, one table lookup
//! each, whatever they are: a literal, a length, a distance, or a link to a
//! longer code's table. An entry names the table of the token after it, so
//! that nothing branches on the kind.
//!
//! A lane that started inside a symbol decodes wrong ones, until one of them
//! happens to end where a right one does; from there on it is in step. So each
//! lane overlaps the start of the one after it by some tokens, and
//! [`run`] walks the two to a place between symbols that both have. It uses
//! the tokens of the first up to there and those of the second from there.
//! Without such a place it drops the rest of the leg and starts the next one
//! where the last good lane ended.

use super::tables::{Buffer, DISTANCE_KIND, END, HALT, KIND, LITERAL, OTHER, PAD, START, TOKEN_BITS};
use super::tokens::{self, LEG_ROOM};
use super::{Stop, low, peek};

/// The lanes: as many as keep an M3's or a Skylake's lookups busy, and on
/// x86-64 no more than its registers hold.
#[cfg(target_arch = "aarch64")]
pub(super) const LANES: usize = 8;
#[cfg(not(target_arch = "aarch64"))]
pub(super) const LANES: usize = 5;

/// The most tokens of a lane in a leg, and how many it may run on for to meet
/// the lane after it.
pub(super) const TOKENS: usize = 512;
pub(super) const REACH: usize = 64;
/// Room for a lane's tokens: those, up to three more that finish a symbol, and
/// what a vector of 64 reads past them.
pub(super) const ROOM: usize = TOKENS + REACH + 64;
/// The fewest tokens of a lane that are worth a leg.
const LEAST: usize = 64;
/// By how many tokens' bits a lane overlaps the one after it, or a quarter of
/// its own if that is less.
const OVERLAP: usize = 32;

/// The bits of a block from which the lanes are worth their tables, about two
/// whole legs.
pub(super) const LONG: usize = 2 * LANES * TOKENS * 8;

/// The tables and the buffers of a leg. Its fields' offsets reach the
/// assembly of [`super::lanes_x86`].
#[repr(C, align(64))]
pub(super) struct Memory {
    pub(super) tab: Buffer,
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    pub(super) x86: super::lanes_x86::Registers,
    /// Each lane's tokens: the low half of the entries.
    pub(super) toks: [[u16; ROOM]; LANES],
    /// The bits that each token was looked up under, its own at the bottom.
    pub(super) raws: [[u32; ROOM]; LANES],
    /// The value bytes of the lane that is written out, and the places of its
    /// tokens that are no literal.
    pub(super) vals: [u8; ROOM],
    pub(super) picks: [u16; ROOM],
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    pub(super) matches: super::tokens_x86::Matches,
}

impl Memory {
    pub(super) fn boxed() -> Box<Self> {
        // SAFETY: every field is made of integers, for which zeros are a
        // value.
        unsafe { Box::new_zeroed().assume_init() }
    }
}

/// Decode symbols from bit `at` of `src` to `out[op..]`, leg after leg, while
/// both have room for one, through the tables that
/// [`super::tables::for_lanes`] left in `m`. `token_bits` is the average of a
/// token's bits, in 1/16.
///
/// Also returns whether the lanes gave up on a block that has more to come:
/// because they rarely meet, or because of a code that no symbol has or a
/// match from before the output. The dense loop is to go on from there, and to
/// tell what is wrong, if anything. A lane sees the bits after the last ones it
/// loaded as others than they are, which no code that a symbol has can depend
/// on, but which may look like one that no symbol has.
///
/// # Safety
///
/// `m.tab` is as [`super::tables::for_lanes`] left it when it returned true,
/// and `vectors` is what [`super::vectors`] says.
pub(super) unsafe fn run(
    m: &mut Memory,
    token_bits: &mut usize,
    vectors: bool,
    src: &[u8],
    mut at: usize,
    out: &mut [u8],
    mut op: usize,
) -> (Stop, bool) {
    let bits = 8 * src.len();
    let mut poor = 0;
    loop {
        // Lanes so short that none can run past the input.
        let mut n = TOKENS;
        let apart = |n: usize| (n - (n / 4).min(OVERLAP)) * *token_bits / 16;
        while n >= LEAST && at + (LANES - 1) * apart(n) + (n + REACH) * TOKEN_BITS + 64 > bits {
            n = (n / 2) & !3;
        }
        if n < LEAST || out.len() - op < super::tokens::LEAST_ROOM {
            return (Stop { at, op, ended: false }, false);
        }
        let start: [usize; LANES] = std::array::from_fn(|l| at + l * apart(n));
        // SAFETY: the caller's.
        let (ends, states) = unsafe { leg(m, vectors, src, &start, n) };

        // Join the lanes. `last` is the last one joined so far, which stands
        // before bit `pos` in state `state`. Its tokens from `from` to `to`
        // are in use. Token `i` of the lane after it starts at bit `q`.
        let (mut from, mut to) = ([0; LANES], [n; LANES]);
        let (mut last, mut pos, mut state) = (0, ends[0], states[0]);
        let (mut q, mut i) = (start[1], 0);
        while state != HALT {
            if state == START {
                let j = last + 1;
                if j == LANES {
                    break;
                }
                let toks = &m.toks[j][..n];
                while q < pos && i < n {
                    q += usize::from(toks[i] & 63);
                    i += 1;
                }
                if q < pos {
                    break;
                }
                let between = i == 0 || matches!(u32::from(toks[i - 1]) & KIND, LITERAL | DISTANCE_KIND);
                if q == pos && between {
                    from[j] = i;
                    (last, pos, state) = (j, ends[j], states[j]);
                    if j + 1 < LANES {
                        (q, i) = (start[j + 1], 0);
                    }
                    continue;
                }
                if to[last] >= n + REACH {
                    break;
                }
            }
            // One more token of this lane.
            let raw = peek(src, pos);
            let e = entry(&m.tab, state, raw);
            m.toks[last][to[last]] = e as u16;
            m.raws[last][to[last]] = raw as u32;
            to[last] += 1;
            pos += (e & 63) as usize;
            state = (e >> 16) as usize;
        }

        let mut used = 0;
        for l in 0..=last {
            // SAFETY: the caller's.
            let (end, stop) = unsafe { tokens::write(m, vectors, l, from[l], to[l], out, op) };
            op = end;
            if stop < to[l] {
                let toks = &m.toks[l];
                let bits_to = |i: usize| start[l] + toks[..i].iter().map(|&t| usize::from(t & 63)).sum::<usize>();
                if toks[stop] & !63 == END as u16 {
                    return (Stop { at: bits_to(stop + 1), op, ended: true }, false);
                }
                // A symbol of a longer code starts with the link to it.
                let linked = stop > from[l] && toks[stop - 1] & !63 == OTHER as u16;
                let at = bits_to(stop - usize::from(linked));
                return (Stop { at, op, ended: false }, out.len() - op > LEG_ROOM);
            }
            used += to[l] - from[l];
        }
        *token_bits = (*token_bits + (pos - at) * 16 / used.max(1)) / 2;
        at = pos;
        // Lanes that do not meet are lost work.
        poor = if 4 * used < LANES * n { poor + 1 } else { 0 };
        if poor == 3 {
            return (Stop { at, op, ended: false }, true);
        }
    }
}

/// The entry under the low end of `bits` in the table that `state` names.
#[inline(always)]
pub(super) fn entry(tab: &Buffer, state: usize, bits: u64) -> u32 {
    let at = PAD + state + 4 * low(bits, (state & 255) as u32) as usize;
    u32::from_le_bytes(*tab[at..].first_chunk().expect("an entry"))
}

/// Decode `n` tokens, a multiple of 4 and not 0, from each of the bits `start`
/// of `src`.
/// Returns each lane's next bit and state.
///
/// # Safety
///
/// As [`run`].
unsafe fn leg(
    m: &mut Memory,
    vectors: bool,
    src: &[u8],
    start: &[usize; LANES],
    n: usize,
) -> ([usize; LANES], [usize; LANES]) {
    assert!(n > 0 && n.is_multiple_of(4) && n <= TOKENS);
    for &s in start {
        assert!(s + TOKEN_BITS * n + 64 <= 8 * src.len());
    }
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    // The kernel counts an address in bits, for which one with something in its
    // top three, as a tagged pointer has, is too large.
    if vectors && src.as_ptr().addr() >> 61 == 0 {
        // SAFETY: `vectors` says that the CPU has the features. A token takes
        // at most `TOKEN_BITS`, so by the asserts every lane ends 8 bytes
        // before the end of the input or earlier.
        return unsafe { super::lanes_x86::leg(m, src, start, n) };
    }
    let _ = vectors;
    // SAFETY: as above.
    unsafe { leg_plain(m, src.as_ptr(), start, n) }
}

/// [`leg`] in plain Rust.
///
/// Each lane keeps the bits it has loaded with a one above them. After four
/// tokens the zeros above the one tell how many bits are gone, and nothing
/// left means that the four took more than the load had, so they are decoded
/// again, with a load each.
///
/// # Safety
///
/// `m` holds the lanes' tables, `n` is a multiple of 4 and at most [`TOKENS`],
/// and the 8 bytes from any bit within `n * TOKEN_BITS` of each lane's start on
/// can be read from `src`.
#[inline(never)]
unsafe fn leg_plain(
    m: &mut Memory,
    src: *const u8,
    start: &[usize; LANES],
    n: usize,
) -> ([usize; LANES], [usize; LANES]) {
    // SAFETY: a state names a table that lies inside `m.tab` from `PAD` on,
    // with an entry for every value of as many bits as its low byte says. A
    // lane writes its tokens under `n`, which is less than `ROOM`. The caller
    // has the input.
    unsafe {
        let tab = m.tab.as_ptr().add(PAD);
        let toks = (&raw mut m.toks).cast::<u16>();
        let raws = (&raw mut m.raws).cast::<u32>();
        let load = |x: usize| (u64::from_le(src.add(x >> 3).cast::<u64>().read_unaligned()) | 1 << 63) >> (x & 7);
        let mut x = *start;
        let mut e = [(START as u32) << 16; LANES];
        let mut b: [u64; LANES] = std::array::from_fn(|l| load(x[l]));
        // Written out for every lane, which keeps each in registers.
        macro_rules! each {
            ($step:ident) => {
                $step!(0);
                $step!(1);
                $step!(2);
                $step!(3);
                $step!(4);
                #[cfg(target_arch = "aarch64")]
                {
                    $step!(5);
                    $step!(6);
                    $step!(7);
                }
            };
        }
        let mut i = 0;
        while i < n {
            let before = e;
            for h in 0..4 {
                macro_rules! token {
                    ($l:literal) => {{
                        let state = (e[$l] >> 16) as usize;
                        let at = state + 4 * low(b[$l], state as u32 & 255) as usize;
                        let f = u32::from_le(tab.add(at).cast::<u32>().read_unaligned());
                        *toks.add($l * ROOM + i + h) = f as u16;
                        *raws.add($l * ROOM + i + h) = b[$l] as u32;
                        b[$l] >>= f & 63;
                        e[$l] = f;
                    }};
                }
                each!(token);
            }
            macro_rules! reload {
                ($l:literal) => {{
                    if b[$l] == 0 {
                        let (toks, raws) = (toks.add($l * ROOM + i), raws.add($l * ROOM + i));
                        (x[$l], e[$l]) = again(tab, src, toks, raws, x[$l], before[$l]);
                    } else {
                        x[$l] = (x[$l] & !7) + b[$l].leading_zeros() as usize;
                    }
                    b[$l] = load(x[$l]);
                }};
            }
            each!(reload);
            i += 4;
        }
        (x, e.map(|e| (e >> 16) as usize))
    }
}

/// Four tokens from bit `x` on after entry `e`, with a load each. Returns the
/// bit after them and the last entry.
///
/// # Safety
///
/// As [`leg_plain`], with `tab` its tables' state 0 and `toks` and `raws` the
/// places of the four.
#[cold]
#[inline(never)]
unsafe fn again(
    tab: *const u8,
    src: *const u8,
    toks: *mut u16,
    raws: *mut u32,
    mut x: usize,
    mut e: u32,
) -> (usize, u32) {
    for h in 0..4 {
        // SAFETY: the caller's.
        unsafe {
            let b = u64::from_le(src.add(x >> 3).cast::<u64>().read_unaligned()) >> (x & 7);
            let state = (e >> 16) as usize;
            let at = state + 4 * low(b, state as u32 & 255) as usize;
            e = u32::from_le(tab.add(at).cast::<u32>().read_unaligned());
            *toks.add(h) = e as u16;
            *raws.add(h) = b as u32;
        }
        x += (e & 63) as usize;
    }
    (x, e)
}
