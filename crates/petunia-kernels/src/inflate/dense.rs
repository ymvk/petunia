// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The loop for blocks of many matches, one symbol after another.
//!
//! The next symbol is looked up before the bit buffer is refilled, and the
//! distance of a match before the loop knows that there is one, so the
//! lookups overlap with the work of the symbol before them. A literal's entry
//! may take in the length after it, which makes a literal and a match one turn
//! of the loop without a branch between them.

use super::copy::{Cpu, PAST, copy_match, copy_short};
use super::tables::{
    BLOCK_END, Buffer, DIST_BITS, DISTANCES, HAS_LENGTH, HAS_LITERAL, LINK, LIT_BITS, NO_DISTANCE, UNASSIGNED,
};
use super::{Fail, Stop, Symbol, low};

/// Blocks of mostly literals alone, or mostly matches.
pub(super) const ALONE: u8 = 0;
/// Blocks where literals alone and matches are about as many: a literal alone
/// takes the path of a match, of no bytes, and no branch tells the two apart.
pub(super) const MIXED: u8 = 1;
/// Blocks of the fixed codes, whose literals are told from their bits.
pub(super) const FIXED: u8 = 2;

/// The most output a turn touches from where it starts: a literal and the
/// longest match, and what the copy may write past its end. A turn without a
/// match writes three literals.
const TURN: usize = 1 + 258 + PAST;

/// Which low six bits start a literal of the fixed code, and which of those
/// one of nine bits. A code's first five bits tell: 00000 to 00101 start the
/// 7-bit codes, 11000 the lengths of 8 bits, and 11001 to 11111 the literals
/// of 9.
const FIXED_LITERAL: u64 = first_bits(6, 24) | first_bits(25, 32);
const FIXED_NINE: u64 = first_bits(25, 32);

/// The values of six bits whose low five, first bit on top, are in a range.
const fn first_bits(from: u32, to: u32) -> u64 {
    let (mut set, mut i) = (0, 0);
    while i < 64u32 {
        let code = (i & 31).reverse_bits() >> 27;
        if code >= from && code < to {
            set |= 1 << i;
        }
        i += 1;
    }
    set
}

/// The literal under nine bits of the fixed code.
static FIXED_VALUE: [u8; 512] = {
    let (mut t, mut i) = ([0; 512], 0);
    while i < 512u32 {
        let code = i.reverse_bits() >> 23;
        t[i as usize] = if code >= 400 { code - 400 + 144 } else { (code >> 1).wrapping_sub(48) } as u8;
        i += 1;
    }
    t
};

/// Decode symbols from bit `at` of `src` to `out[op..]` while either has room
/// for a turn.
///
/// `buf` starts with the next `left` bits of the input. A refill reads eight
/// bytes, whatever is left, and counts whole bytes, which leaves `left` at 56
/// to 63. The bits it reads past those are the stream's too, so all 64 of
/// `buf` are, and a turn may look at more of them than `left` says. It takes
/// at most 48, a length's 15 and 5 extra and a distance's 15 and 13, and looks
/// the next symbol up in the 11 after them.
///
/// # Safety
///
/// `tab` is as [`super::tables::for_dense`] left it, for the fixed codes if
/// `MODE` is [`FIXED`]. The CPU has the features of `C`.
#[inline(always)]
pub(super) unsafe fn run<C: Cpu, const MODE: u8>(
    tab: &Buffer,
    src: &[u8],
    at: usize,
    out: &mut [u8],
    op: usize,
) -> Result<Stop, Fail> {
    if src.len() < (at >> 3) + 24 || out.len() - op < TURN {
        return Ok(Stop { at, op, ended: false });
    }
    let lits = tab.as_ptr().cast::<u64>();
    // SAFETY:
    // - Input: a refill happens only with `ip <= ip_most`, 16 bytes before the
    //   end, and the first with `ip` at most 17 before it; it reads 8 bytes
    //   and moves `ip` by at most 7.
    // - Output: a turn starts with `o <= o_most`, `TURN` bytes before the
    //   end, and writes at most `TURN` bytes from there. A match is copied
    //   only from `dist <= o - base` back.
    // - Tables: `lits` is indexed by `LIT_BITS` bits and `dists` by
    //   `DIST_BITS`, in `MIXED` also with `NO_DISTANCE` more, or by a link's
    //   first entry and as many bits as its subtable is wide. All of these
    //   lie in the two tables that `for_dense` built. `lits` and `dists` need
    //   no alignment, as every read is an unaligned one.
    unsafe {
        let dists = tab.as_ptr().add(DISTANCES).cast::<u32>();
        let (begin, base) = (src.as_ptr(), out.as_mut_ptr());
        let (ip_most, o_most) = (begin.add(src.len() - 16), base.add(out.len() - TURN));
        let load = |p: *const u8| u64::from_le(p.cast::<u64>().read_unaligned());
        let lit_entry = |i: usize| u64::from_le(lits.add(i).read_unaligned());
        let dist_entry = |i: usize| u32::from_le(dists.add(i).read_unaligned());
        // Bit 14 of a literal's entry, moved to `NO_DISTANCE`: no distance
        // follows it.
        let dist_base = |e: u64| if MODE == MIXED { (e >> 6) as usize & NO_DISTANCE } else { 0 };
        let wide = C::width(LIT_BITS as u32);
        let next_entry = |buf: u64| lit_entry(C::low(buf, wide) as usize);

        let mut ip = begin.add(at >> 3);
        let mut o = base.add(op);
        let mut left = 56 - (at & 7) as u32;
        let mut buf = low(load(ip) >> (at & 7), left);
        ip = ip.add(7);
        macro_rules! refill {
            () => {{
                buf |= load(ip) << (left & 63);
                ip = ip.add(((63 - (left & 63)) >> 3) as usize);
                left |= 56;
            }};
        }
        macro_rules! take {
            ($e:expr) => {
                left = left.wrapping_sub($e as u8 as u32)
            };
        }
        // The entry's literal. Without one the place stays, and the byte is
        // written over.
        macro_rules! literal {
            ($e:expr) => {{
                *o = ($e >> 48) as u8;
                o = o.add(($e >> 12 & 1) as usize);
            }};
        }
        macro_rules! stop {
            ($ended:expr) => {{
                let at = 8 * (ip.addr() - begin.addr()) - (left & 63) as usize;
                return Ok(Stop { at, op: o.addr() - base.addr(), ended: $ended });
            }};
        }

        refill!();
        let mut e = next_entry(buf);
        loop {
            // The bits with the symbol's own, for its extra bits.
            let mut whole = buf;
            buf = buf.wrapping_shr(e as u32);
            let mut d = dist_entry(dist_base(e) + (buf & 255) as usize);
            let special = LINK | BLOCK_END | UNASSIGNED;
            if if MODE == MIXED { e & special != 0 } else { e & HAS_LENGTH == 0 } {
                if e & LINK != 0 {
                    let sub = lit_entry((e >> 32) as usize + low(buf, (e >> 16) as u32) as usize);
                    take!(e);
                    e = sub;
                    whole = buf;
                    buf = buf.wrapping_shr(e as u32);
                    d = dist_entry(dist_base(e) + (buf & 255) as usize);
                }
                if e & UNASSIGNED != 0 {
                    return Err(Fail::Literal);
                }
                if e & BLOCK_END != 0 {
                    take!(e);
                    stop!(true);
                }
                if MODE != MIXED && e & HAS_LENGTH == 0 {
                    take!(e);
                    literal!(e);
                    if MODE == FIXED {
                        // A run of literals, whose lengths need no table.
                        'run: while ip <= ip_most && o <= o_most {
                            refill!();
                            for _ in 0..6 {
                                if FIXED_LITERAL >> (buf & 63) & 1 == 0 {
                                    break 'run;
                                }
                                *o = FIXED_VALUE[(buf & 511) as usize];
                                o = o.add(1);
                                C::take_fixed(&mut buf, &mut left, FIXED_NINE);
                            }
                        }
                    } else {
                        // Up to two more literals from the bits at hand.
                        e = next_entry(buf);
                        for _ in 0..2 {
                            if e & (HAS_LENGTH | special) != 0 {
                                break;
                            }
                            take!(e);
                            buf = buf.wrapping_shr(e as u32);
                            literal!(e);
                            e = next_entry(buf);
                        }
                    }
                    if ip > ip_most || o > o_most {
                        stop!(false);
                    }
                    refill!();
                    if MODE == FIXED {
                        e = next_entry(buf);
                    }
                    continue;
                }
            }
            take!(e);
            literal!(e);
            let len = (e >> 32) as u16 as usize + C::low(whole, e as u32).wrapping_shr((e >> 16) as u32) as usize;
            whole = buf;
            buf = buf.wrapping_shr(d);
            take!(d);
            if d & (LINK | UNASSIGNED) as u32 != 0 {
                if d & LINK as u32 != 0 {
                    d = dist_entry((d >> 16) as usize + low(buf, d >> 12 & 15) as usize);
                    whole = buf;
                    buf = buf.wrapping_shr(d);
                    take!(d);
                }
                if d & UNASSIGNED as u32 != 0 {
                    return Err(Fail::Distance);
                }
            }
            let dist = (d >> 16) as usize + (C::low(whole, d) >> (d >> 12 & 15)) as usize;
            e = next_entry(buf);
            if dist > o.addr() - base.addr() {
                if MODE != MIXED || len != 0 {
                    return Err(Fail::Far);
                }
            } else if MODE == MIXED {
                copy_short::<C>(o, dist, len);
            } else {
                copy_match::<C>(o, dist, len);
            }
            o = o.add(len);
            if ip > ip_most || o > o_most {
                stop!(false);
            }
            refill!();
        }
    }
}

/// The symbol at the low end of `bits` and how many of them it takes, through
/// the same tables, with every lookup checked.
#[inline(always)]
pub(super) fn symbol(tab: &Buffer, mut bits: u64) -> (Result<Symbol, Fail>, usize) {
    let lit_entry = |i: usize| u64::from_le_bytes(*tab[8 * i..].first_chunk().expect("an entry"));
    let dist_entry = |i: usize| u32::from_le_bytes(*tab[DISTANCES + 4 * i..].first_chunk().expect("an entry"));
    let (link, unassigned) = (LINK as u32, UNASSIGNED as u32);
    let mut used = 0;
    let mut e = lit_entry(low(bits, LIT_BITS as u32) as usize);
    if e & LINK != 0 {
        bits >>= LIT_BITS;
        used = LIT_BITS;
        e = lit_entry((e >> 32) as usize + low(bits, (e >> 16) as u32) as usize);
    }
    if e & UNASSIGNED != 0 {
        return (Err(Fail::Literal), used);
    }
    let n = (e & 63) as u32;
    used += n as usize;
    if e & BLOCK_END != 0 {
        return (Ok(Symbol::End), used);
    }
    let literal = (e >> 48) as u8;
    if e & HAS_LENGTH == 0 {
        return (Ok(Symbol::Literal(literal)), used);
    }
    let before = (e & HAS_LITERAL != 0).then_some(literal);
    let len = (e >> 32) as u16 as usize + (low(bits, n) >> (e >> 16 & 63)) as usize;
    bits >>= n;
    let mut d = dist_entry(low(bits, DIST_BITS as u32) as usize);
    if d & link != 0 {
        bits >>= DIST_BITS;
        used += DIST_BITS;
        d = dist_entry((d >> 16) as usize + low(bits, d >> 12 & 15) as usize);
    }
    if d & unassigned != 0 {
        return (Err(Fail::Distance), used);
    }
    let dist = (d >> 16) as usize + (low(bits, d & 63) >> (d >> 12 & 15)) as usize;
    (Ok(Symbol::Match(before, len, dist)), used + (d & 63) as usize)
}
