// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The lanes' tokens turned into bytes.
//!
//! Every token has a value byte, which is the literal if the token is one. So
//! the value bytes of a lane's tokens are laid out in a row first, and a run of
//! literals is then a copy from that row. Only the tokens that are no literal,
//! the *picks*, are looked at one by one.

use super::copy::{Here, PAST, copy_match, copy_run};
use super::lanes::{Memory, REACH, TOKENS};
use super::tables::{Buffer, DISTANCE_KIND, END, KIND, LENGTH, LITERAL, OTHER, START};
use super::{Fail, Symbol, lanes};

/// Output from which on no lane stops for want of room: its literals, a match,
/// and what the copies write past their ends.
pub(super) const LEG_ROOM: usize = TOKENS + REACH + 258 + PAST + 32;

/// The value of a length's or distance's entry `e`, whose bits are at the
/// bottom of `raw`: the value's high part from the entry, over the extra bits.
#[inline(always)]
fn value(e: u32, raw: u32) -> u32 {
    let extra = e >> 8 & 15;
    ((e >> 12 & 7) << extra) + (raw >> ((e & 63) - extra) & !(!0 << extra))
}

#[inline(always)]
pub(super) fn length(e: u32, raw: u32) -> usize {
    (3 + value(e, raw) + (e >> 15 & 1) * 248) as usize
}

#[inline(always)]
pub(super) fn distance(e: u32, raw: u32) -> usize {
    (1 + value(e, raw)) as usize
}

/// Whether token `e` is a link to a longer code.
#[inline(always)]
pub(super) fn is_link(e: u32) -> bool {
    e >> 6 == OTHER >> 6
}

/// The symbol at the low end of `bits` and how many of them it takes, through
/// the lanes' tables.
#[inline(always)]
pub(super) fn symbol(tab: &Buffer, mut bits: u64) -> (Result<Symbol, Fail>, usize) {
    let (mut state, mut used, mut len) = (START, 0, 0);
    loop {
        let entry = lanes::entry(tab, state, bits);
        let e = entry & 0xFFFF;
        state = (entry >> 16) as usize;
        used += (e & 63) as usize;
        match e & KIND {
            LITERAL => return (Ok(Symbol::Literal((e >> 8) as u8)), used),
            DISTANCE_KIND => return (Ok(Symbol::Match(None, len, distance(e, bits as u32))), used),
            LENGTH => len = length(e, bits as u32),
            _ if is_link(e) => {}
            _ if e & !63 == END & 0xFFFF => return (Ok(Symbol::End), used),
            _ => return (Err(if len == 0 { Fail::Literal } else { Fail::Distance }), used),
        }
        bits >>= e & 63;
    }
}

/// The least room in the output [`write`] writes anything with.
pub(super) const LEAST_ROOM: usize = 2 * PAST;

/// Write the output of lane `l`'s tokens `[from, to)` to `out[op..]`. Returns
/// its end and the token it stopped before: `to`, or the first token of a
/// symbol, after its link if it has one, that is no whole literal or match, that
/// reaches back before the output, or that the output has no room for.
///
/// # Safety
///
/// `vectors` is what [`super::vectors`] says.
pub(super) unsafe fn write(
    m: &mut Memory,
    vectors: bool,
    l: usize,
    from: usize,
    to: usize,
    out: &mut [u8],
    op: usize,
) -> (usize, usize) {
    assert!(op <= out.len() && from <= to && to < TOKENS + REACH + 4);
    if out.len() - op < LEAST_ROOM {
        return (op, from);
    }
    // What follows a length at the end is then no distance.
    m.toks[l][to] = 0;
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    if vectors {
        // SAFETY: `vectors` says that the CPU has the features, and the rest is
        // checked above.
        return unsafe { super::tokens_x86::write(m, l, from, to, out, op) };
    }
    let _ = vectors;
    let picks = sift(m, l, from, to);
    // SAFETY: `sift` left the places, all under `to`, and the value bytes, and
    // the rest is checked above.
    unsafe { write_picks(m, l, from, to, picks, out, op) }
}

/// Put the value bytes of lane `l`'s tokens `[from, to)` in `vals`, and the
/// places of those that are no literal in `picks`. Returns how many. A
/// distance after its length is no pick.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
fn sift(m: &mut Memory, l: usize, from: usize, to: usize) -> usize {
    use std::arch::aarch64::*;
    let mut count = 0;
    // SAFETY: a turn reads tokens and writes values from `t` to `t + 64`, with
    // `t` a multiple of 64 under `to`, and writes at most 64 places from
    // `count` on, itself at most `t`. The buffers hold 64 more than
    // `TOKENS + REACH`, which is a multiple of 64.
    unsafe {
        let toks = m.toks[l].as_ptr();
        let vals = m.vals.as_mut_ptr();
        let picks = m.picks.as_mut_ptr();
        let weights = vld1q_u8([1u8, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
        let mut t = from & !63;
        while t < to {
            // Bit 6 is set in a length, a link and the end, and in no other
            // kind.
            let part = |k: usize| {
                let e = vld2q_u8(toks.add(t + 16 * k).cast::<u8>());
                vst1q_u8(vals.add(t + 16 * k), e.1);
                vandq_u8(vtstq_u8(e.0, vdupq_n_u8(LENGTH as u8)), weights)
            };
            let half = vpaddq_u8(vpaddq_u8(part(0), part(1)), vpaddq_u8(part(2), part(3)));
            let mut bits = vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(half, half)), 0);
            if t < from {
                bits &= !0 << (from - t);
            }
            if to - t < 64 {
                bits &= (1 << (to - t)) - 1;
            }
            // Eight places at a time, whatever is left.
            let n = bits.count_ones() as usize;
            let mut i = 0;
            loop {
                for h in 0..8 {
                    *picks.add(count + i + h) = (t + (bits | 1 << 63).trailing_zeros() as usize) as u16;
                    bits &= bits.wrapping_sub(1);
                }
                i += 8;
                if i >= n {
                    break;
                }
            }
            count += n;
            t += 64;
        }
    }
    count
}

#[cfg(not(all(target_arch = "aarch64", not(petunia_force_scalar))))]
fn sift(m: &mut Memory, l: usize, from: usize, to: usize) -> usize {
    let mut count = 0;
    for t in from..to {
        let e = u32::from(m.toks[l][t]);
        m.vals[t] = (e >> 8) as u8;
        m.picks[count] = t as u16;
        count += usize::from(e & LENGTH != 0);
    }
    count
}

/// Write out the tokens whose values and picks [`sift`] has put in place.
///
/// # Safety
///
/// `picks` places are set, in order, all from `from` on and under `to`, which
/// is less than `TOKENS + REACH + 4`. The token at `to` is a literal.
/// `op + 2 * PAST` is at most `out.len()`.
unsafe fn write_picks(
    m: &Memory,
    l: usize,
    from: usize,
    to: usize,
    picks: usize,
    out: &mut [u8],
    op: usize,
) -> (usize, usize) {
    // SAFETY: `o` is at most `most` throughout, `PAST + 32` bytes before the end
    // of the output. A run of literals and a match are written only if they
    // end before `most`, so a run's copy, 32 bytes at most past its end, and a
    // match's, `PAST`, stay inside. A match is copied only from inside the
    // output. A pick is under `to` and the tokens after it are looked at only
    // up to the first literal, so never past `to`. `vals` holds 32 bytes past
    // any place up to `to`.
    unsafe {
        let base = out.as_mut_ptr();
        let most = base.add(out.len() - PAST - 32);
        let mut o = base.add(op);
        let toks = m.toks[l].as_ptr();
        let raws = m.raws[l].as_ptr();
        let vals = m.vals.as_ptr();
        // The first token not written yet.
        let mut next = from;
        for &i in m.picks.get_unchecked(..picks) {
            let i = usize::from(i);
            // The link of a distance that is already written.
            if i < next {
                continue;
            }
            let first = u32::from(*toks.add(i));
            if is_link(first) {
                // It puts out nothing, but its value is no literal.
                let run = i - next;
                if run >= most.addr() - o.addr() {
                    return finish(base, o, vals, next, i, most);
                }
                copy_run(vals.add(next), o, run);
                o = o.add(run);
                next = i + 1;
                continue;
            }
            let Some(at) = distance_after(toks, i) else { return finish(base, o, vals, next, i, most) };
            let len = length(first, *raws.add(i));
            let dist = distance(u32::from(*toks.add(at)), *raws.add(at));
            let run = i - next;
            if run + len >= most.addr() - o.addr() {
                return finish(base, o, vals, next, i, most);
            }
            copy_run(vals.add(next), o, run);
            o = o.add(run);
            if dist > o.addr() - base.addr() {
                return (o.addr() - base.addr(), i);
            }
            copy_match::<Here>(o, dist, len);
            o = o.add(len);
            next = at + 1;
        }
        finish(base, o, vals, next, to, most)
    }
}

/// The place of the distance that follows token `i`, itself no literal or
/// link, or `None` if they are no whole match.
///
/// # Safety
///
/// Tokens can be read from `toks` from `i` on up to the first literal.
#[inline(always)]
pub(super) unsafe fn distance_after(toks: *const u16, i: usize) -> Option<usize> {
    // SAFETY: the caller's. The second token after `i` is read only if the
    // first is a link.
    unsafe {
        let (first, second) = (u32::from(*toks.add(i)), u32::from(*toks.add(i + 1)));
        // Both kinds in one test.
        if first & KIND | (second & KIND) << 2 == LENGTH | DISTANCE_KIND << 2 {
            return Some(i + 1);
        }
        let linked = first & KIND == LENGTH && is_link(second) && u32::from(*toks.add(i + 2)) & KIND == DISTANCE_KIND;
        linked.then_some(i + 2)
    }
}

/// Write the literals `[next, to)` if there is room for them. Returns the
/// output's end and the token stopped before.
///
/// # Safety
///
/// `o` is in the output that starts at `base`, at most at `most`, and 32 bytes
/// can be written from `most` on. `next` is at most `to`, and `vals` can be
/// read for 32 bytes past `to`.
#[inline(always)]
pub(super) unsafe fn finish(
    base: *mut u8,
    o: *mut u8,
    vals: *const u8,
    next: usize,
    to: usize,
    most: *mut u8,
) -> (usize, usize) {
    let (op, run) = (o.addr() - base.addr(), to - next);
    if run >= most.addr() - o.addr() {
        return (op, next);
    }
    // SAFETY: the run ends before `most`, and the copy at most 32 bytes past
    // the run.
    unsafe { copy_run(vals.add(next), o, run) };
    (op + run, to)
}
