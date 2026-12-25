// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! [`super::tokens`] with AVX2: the lengths and distances of a lane's matches
//! are worked out eight at a time, and most matches are then two loads and
//! copies without a branch.

use std::arch::x86_64::*;

use super::copy::{Avx2, PAST, copy_match, copy_run, copy16};
use super::lanes::{Memory, ROOM};
use super::tables::{DISTANCE_KIND, LENGTH, OTHER};
use super::tokens::{distance, distance_after, finish, is_link, length};

/// What is worked out for each pick.
#[repr(C)]
pub(super) struct Matches {
    /// Its token and the one after it.
    pairs: [u32; ROOM],
    /// The bits that those were looked up under.
    first_raws: [u32; ROOM],
    second_raws: [u32; ROOM],
    lens: [u16; ROOM],
    dists: [u16; ROOM],
    /// The first token after the pick before, if that one was not slow.
    nexts: [u16; ROOM],
    /// Not 0 where the pick needs a look: anything but a link, or a match of
    /// at most 32 bytes from 16 or more back.
    slow: [u8; ROOM],
}

/// Put the value bytes of lane `l`'s tokens `[from, to)` in `vals`, the places
/// of those that are no literal in `picks`, and what is known of them in
/// `matches`, for a link as for a match of no bytes. Returns how many. One
/// place after them is marked slow.
///
/// # Safety
///
/// `from <= to`, which is less than `TOKENS + REACH + 4`. The CPU must support
/// the features.
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt,lzcnt")]
#[inline]
unsafe fn solve(m: &mut Memory, l: usize, from: usize, to: usize) -> usize {
    let toks = m.toks[l].as_ptr();
    let raws = m.raws[l].as_ptr();
    let vals = m.vals.as_mut_ptr();
    let picks = m.picks.as_mut_ptr();
    let s = &mut m.matches;
    let mut count = 0;
    // SAFETY: a turn reads tokens and writes values from `t` to `t + 64`, with
    // `t` a multiple of 64 under `to`, and writes at most 64 places from
    // `count` on, itself at most `t`. The buffers hold 64 more than
    // `TOKENS + REACH`, which is a multiple of 64.
    unsafe {
        let mut t = from & !63;
        while t < to {
            // The value bytes, and bit 6 of each token, which is set in a
            // length, a link and the end, and in no other kind.
            let half = |k: usize| {
                let a = _mm256_loadu_si256(toks.add(t + k).cast());
                let b = _mm256_loadu_si256(toks.add(t + k + 16).cast());
                let values = _mm256_packus_epi16(_mm256_srli_epi16::<8>(a), _mm256_srli_epi16::<8>(b));
                _mm256_storeu_si256(vals.add(t + k).cast(), _mm256_permute4x64_epi64::<0xD8>(values));
                let kinds = _mm256_packs_epi16(_mm256_slli_epi16::<9>(a), _mm256_slli_epi16::<9>(b));
                u64::from(_mm256_movemask_epi8(_mm256_permute4x64_epi64::<0xD8>(kinds)) as u32)
            };
            let mut bits = half(0) | half(32) << 32;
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
                    *picks.add(count + i + h) = (t as u64 + u64::from((bits | 1 << 63).trailing_zeros())) as u16;
                    bits = _blsr_u64(bits);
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
    // SAFETY: a pick is under `to`, so it and the token after it are in the
    // buffers, as are the 16 picks, or 17 for `nexts`, from any multiple of 16
    // under `count` on, which is at most `to`.
    unsafe {
        let pairs = s.pairs.as_mut_ptr();
        let (first_raws, second_raws) = (s.first_raws.as_mut_ptr(), s.second_raws.as_mut_ptr());
        for k in 0..count {
            let i = usize::from(*picks.add(k));
            *pairs.add(k) = toks.add(i).cast::<u32>().read_unaligned();
            *first_raws.add(k) = *raws.add(i);
            *second_raws.add(k) = *raws.add(i + 1);
        }
        let set = |x: u32| _mm256_set1_epi32(x as i32);
        let and = |a, b| _mm256_and_si256(a, b);
        let ones = set(!0);
        // `tokens::value` of eight tokens.
        let value = |e: __m256i, raw: __m256i| {
            let extra = and(_mm256_srli_epi32::<8>(e), set(15));
            let high = and(_mm256_srli_epi32::<12>(e), set(7));
            let shifted = _mm256_srlv_epi32(raw, _mm256_sub_epi32(and(e, set(63)), extra));
            let above = _mm256_sllv_epi32(ones, extra);
            _mm256_or_si256(_mm256_sllv_epi32(high, extra), _mm256_andnot_si256(above, shifted))
        };
        let mut k = 0;
        while k < count {
            let part = |k: usize| {
                let pair = _mm256_loadu_si256(pairs.add(k).cast());
                let second = _mm256_srli_epi32::<16>(pair);
                let top = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<16>(pair));
                let first_raw = _mm256_loadu_si256(first_raws.add(k).cast());
                let second_raw = _mm256_loadu_si256(second_raws.add(k).cast());
                let len = _mm256_add_epi32(value(pair, first_raw), set(3));
                let len = _mm256_add_epi32(len, and(top, set(248)));
                let dist = _mm256_add_epi32(value(second, second_raw), set(1));
                let link = _mm256_cmpeq_epi32(and(pair, set(0xFFC0)), set(OTHER));
                let kinds = set(DISTANCE_KIND << 16 | LENGTH);
                let whole = _mm256_cmpeq_epi32(and(pair, set(OTHER << 16 | OTHER)), kinds);
                let not_quick = _mm256_or_si256(_mm256_cmpgt_epi32(len, set(32)), _mm256_cmpgt_epi32(set(16), dist));
                let quick = _mm256_or_si256(link, _mm256_andnot_si256(not_quick, whole));
                (_mm256_andnot_si256(link, len), _mm256_andnot_si256(link, dist), link, quick)
            };
            let (a, b) = (part(k), part(k + 8));
            let unsigned = |a, b| _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(a, b));
            let signed = |a, b| _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(a, b));
            _mm256_storeu_si256(s.lens.as_mut_ptr().add(k).cast(), unsigned(a.0, b.0));
            _mm256_storeu_si256(s.dists.as_mut_ptr().add(k).cast(), unsigned(a.1, b.1));
            // Two tokens on, or one for a link.
            let places = _mm256_loadu_si256(picks.add(k).cast());
            let next = _mm256_add_epi16(places, _mm256_add_epi16(_mm256_set1_epi16(2), signed(a.2, b.2)));
            _mm256_storeu_si256(s.nexts.as_mut_ptr().add(k + 1).cast(), next);
            let quick = signed(a.3, b.3);
            let quick = _mm_packs_epi16(_mm256_castsi256_si128(quick), _mm256_extracti128_si256::<1>(quick));
            _mm_storeu_si128(s.slow.as_mut_ptr().add(k).cast(), _mm_xor_si128(quick, _mm_set1_epi8(-1)));
            k += 16;
        }
    }
    s.nexts[0] = from as u16;
    s.slow[count] = 255;
    count
}

/// [`super::tokens::write`].
///
/// # Safety
///
/// `from <= to`, which is less than `TOKENS + REACH + 4`. The token at `to` is
/// a literal. `op + 2 * PAST` is at most `out.len()`. The CPU must support the
/// features.
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt,lzcnt")]
#[inline(never)]
pub(super) unsafe fn write(
    m: &mut Memory,
    l: usize,
    from: usize,
    to: usize,
    out: &mut [u8],
    op: usize,
) -> (usize, usize) {
    // SAFETY: the caller's.
    let count = unsafe { solve(m, l, from, to) };
    // SAFETY: as in `tokens::write_picks`. The loop ends at `slow[count]`: a
    // quick match moves `k` on by one, past at most `count - 1`, and a match
    // with a link before its distance by two, past two picks.
    unsafe {
        let base = out.as_mut_ptr();
        let most = base.add(out.len() - PAST - 32);
        let mut o = base.add(op);
        let toks = m.toks[l].as_ptr();
        let raws = m.raws[l].as_ptr();
        let vals = m.vals.as_ptr();
        let picks = m.picks.as_ptr();
        let s = &mut m.matches;
        let (lens, dists, nexts) = (s.lens.as_ptr(), s.dists.as_ptr(), s.nexts.as_ptr());
        let slow = s.slow.as_mut_ptr();
        let copy32 = |from: *const u8, to: *mut u8| _mm256_storeu_si256(to.cast(), _mm256_loadu_si256(from.cast()));
        // The pick, and the first token not written yet, which is `nexts` of a
        // quick pick.
        let (mut k, mut next) = (0, from);
        loop {
            while *slow.add(k) == 0 {
                let pick = usize::from(*picks.add(k));
                let run = pick - next;
                let len = usize::from(*lens.add(k));
                let dist = usize::from(*dists.add(k));
                if o.wrapping_add(run + len).addr() > most.addr() {
                    return finish(base, o, vals, next, pick, most);
                }
                copy32(vals.add(next), o);
                if run > 32 {
                    let mut i = 32;
                    loop {
                        copy32(vals.add(next + i), o.add(i));
                        i += 32;
                        if i >= run {
                            break;
                        }
                    }
                }
                o = o.add(run);
                if dist > o.addr() - base.addr() {
                    return (o.addr() - base.addr(), pick);
                }
                copy16(o.sub(dist), o);
                copy16(o.sub(dist).add(16), o.add(16));
                o = o.add(len);
                k += 1;
                next = usize::from(*nexts.add(k));
            }
            if k >= count {
                return finish(base, o, vals, next, to, most);
            }
            let i = usize::from(*picks.add(k));
            let first = u32::from(*toks.add(i));
            if is_link(first) {
                let run = i - next;
                if run >= most.addr() - o.addr() {
                    return finish(base, o, vals, next, i, most);
                }
                copy_run(vals.add(next), o, run);
                o = o.add(run);
                next = i + 1;
                k += 1;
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
            copy_match::<Avx2>(o, dist, len);
            o = o.add(len);
            next = at + 1;
            k += 1;
            if at > i + 1 {
                // The link is a pick too. The one after it starts from `next`,
                // not from where `nexts` says.
                k += 1;
                *slow.add(k) = 255;
            }
        }
    }
}
