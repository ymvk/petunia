// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The body of an LZ4 block, decoded through raw pointers.
//!
//! An LZ4 block is a run of sequences. Each starts with a token whose high
//! nibble is the literal count and low nibble the match length less 4, a
//! nibble of 15 continuing in bytes that add up until one is below 255. The
//! literals follow, then a two-byte little-endian match distance and any match
//! length bytes. The last sequence holds literals only and ends the input.
//!
//! [`decode_body`] decodes sequences from the start of a block while each one
//! lies well inside both buffers and checks out. It stops at the first that
//! does not, the last ones among them, and returns where that sequence starts,
//! so a checked decoder can finish the block and report any fault. While the
//! room lasts, literals and matches move in whole words, which may write past
//! the end of the copy; what follows overwrites those bytes before anything
//! reads them.
//!
//! Whether a literal run goes on past its token can be a coin toss, as in the
//! high bytes of shuffled 16-bit pixels, where a branch on it is wrong at every
//! third sequence. Where runs are short, the branch is right nearly always and
//! costs less than doing without. The sequences are therefore decoded in legs
//! by one of two loops: a short leg with the branch counts the long runs, and
//! where they are many a long leg without it follows.

#![allow(unsafe_code)]

use std::hint::select_unpredictable;

/// The input bytes at least that a sequence must start before the end. A
/// literal run under 15 then moves in one 16-byte word from inside the input
/// with its match distance after it, and a longer one in 32-byte words.
const IN_ROOM: usize = 32;

/// [`IN_ROOM`] for the loop that moves 64 bytes of literals at every sequence:
/// the token, a length byte, the 64 bytes, and a match distance after them.
const WIDE_IN_ROOM: usize = 68;

/// The output bytes at least that a sequence must start before the end, and
/// end before it, so that its words, up to 64 bytes past where the sequence or
/// its literals start and 63 past where they end, stay inside the output.
const OUT_ROOM: usize = 64;

/// The input bytes a leg with the branch takes, about. The tests take short
/// legs, for many changes from one loop to the other.
const LEG: usize = if cfg!(test) { 64 } else { 2048 };

/// The input bytes a leg without the branch takes, about.
const WIDE_LEG: usize = if cfg!(test) { 300 } else { 65536 };

/// The runs of 15 literals and up in a leg with the branch from which the next
/// leg does without it.
const MANY_LONG: usize = if cfg!(test) { 1 } else { 12 };

/// For each distance `d` below 8, the mask of a period's `d` bytes in a
/// little-endian word, the multiplier that repeats them across the word, with
/// a 1 bit at every multiple of `8 d`, and the whole periods a word holds, in
/// bytes. The copies never carry into each other.
const PERIOD: [(u64, u64, usize); 8] = {
    let mut t = [(0u64, 0u64, 8usize); 8];
    let mut d = 1;
    while d < 8 {
        let mut m = 0u64;
        let mut k = 0;
        while 8 * d * k < 64 {
            m |= 1 << (8 * d * k);
            k += 1;
        }
        t[d] = ((1u64 << (8 * d)) - 1, m, 8 - 8 % d);
        d += 1;
    }
    t
};

/// Decode the sequences at the start of the LZ4 block `src` into `dst`, for
/// as long as each starts at least 32 bytes before the end of the input and
/// ends at least 64 bytes before the end of the output, and its match
/// distance points into what is decoded. Return the input and output
/// positions of the first sequence not decoded, `(0, 0)` if none was.
///
/// `dst[..o]`, for the `o` returned, then holds the block's first `o` bytes,
/// whatever the rest of the block holds. Bytes after it may have been
/// overwritten. The sequence at the input position returned is the next to
/// decode, and none decoded holds the block's last literals.
pub fn decode_body(src: &[u8], dst: &mut [u8]) -> (usize, usize) {
    if src.len() < IN_ROOM || dst.len() < OUT_ROOM {
        return (0, 0);
    }
    let begin = src.as_ptr();
    let out = dst.as_mut_ptr();
    // SAFETY: `ip` and `op` start at the buffers' starts and then are what a
    // leg returned, so they are in the buffers and `op <= olimit`. Each leg's
    // `ilimit` and `stop` are its room before the input's end at least, and
    // `ip` is no further when it starts.
    unsafe {
        let iend = begin.add(src.len());
        let olimit = out.add(dst.len() - OUT_ROOM);
        let (mut ip, mut op) = (begin, out);
        loop {
            let ilimit = iend.sub(IN_ROOM);
            let stop = ip.add(LEG.min(room(ip, ilimit)));
            let long;
            (ip, op, long) = leg::<false>(ip, op, stop, out, olimit, &Input { iend, ilimit });
            // The leg stopped short, at a sequence for the checked decoder.
            if ip <= stop || ip > ilimit {
                return (ip.addr() - begin.addr(), op.addr() - out.addr());
            }
            if long >= MANY_LONG && room(ip, iend) >= WIDE_IN_ROOM {
                let ilimit = iend.sub(WIDE_IN_ROOM);
                let stop = ip.add(WIDE_LEG.min(room(ip, ilimit)));
                // Where this one stops at a fault, the next leg does too.
                (ip, op, _) = leg::<true>(ip, op, stop, out, olimit, &Input { iend, ilimit });
            }
            if ip > iend.sub(IN_ROOM) {
                return (ip.addr() - begin.addr(), op.addr() - out.addr());
            }
        }
    }
}

/// Where a block's input ends, and the last place a sequence of a leg may
/// start. Only the longer runs and matches ask for these, so they stay out of
/// the registers the loop has for the rest.
struct Input {
    iend: *const u8,
    ilimit: *const u8,
}

/// Decode the sequences that start from `ip` up to `stop` into `op`, and
/// return the input and output positions of the first not decoded, with the
/// runs of 15 literals and up when not `WIDE`. That sequence starts past
/// `stop`, or it does not check out or lacks the room.
///
/// `WIDE` copies 64 bytes of literals at every sequence and finds the end of
/// a run of up to 64 without a branch on its length; else a run under 15 is
/// copied by one 16-byte word and a longer one takes a branch.
///
/// # Safety
///
/// `ip` and `input` point into one live buffer or to its end, `iend`, and
/// `ip <= stop <= ilimit`, with `ilimit` at least [`WIDE_IN_ROOM`] bytes before
/// `iend` when `WIDE` and [`IN_ROOM`] when not. `out`, `op` and `olimit` point
/// into another, writable one, `out <= op <= olimit`, with `olimit` at least
/// [`OUT_ROOM`] bytes before its end, and the bytes from `out` to `op` are
/// written.
#[inline(never)]
unsafe fn leg<const WIDE: bool>(
    mut ip: *const u8,
    mut op: *mut u8,
    stop: *const u8,
    out: *mut u8,
    olimit: *mut u8,
    input: &Input,
) -> (*const u8, *mut u8, usize) {
    let mut long_runs = 0usize;
    // SAFETY: the loop moves `ip` through the input and `op` through the
    // output, and each step says why its reads and writes stay inside them.
    // Every pointer it forms is inside its buffer or one past the end, but for
    // those formed with `wrapping_add`, which are used only where they are.
    unsafe {
        // Here `ip <= stop` is checked and `op <= olimit` holds, from the
        // caller or the last sequence's check.
        while ip <= stop {
            let token = *ip;
            let short = usize::from(token >> 4);
            // Find where the literals end, `p` in the input and `at` in the
            // output, and copy them.
            let (mut p, at) = if WIDE {
                // A count of 15 goes on in the next byte. Both ends the run
                // may have are reckoned, and one is taken.
                let long = token >= 0xF0;
                let next = usize::from(*ip.add(1));
                let lit = select_unpredictable(long, 15 + next, short);
                let from = ip.add(1 + usize::from(long));
                if lit <= 64 {
                    // `from + 64 <= ip + 66 <= iend`, and `op + 64` is at most
                    // `olimit + 64`. The run ends no later than either.
                    copy::<64>(from, op);
                    let end = select_unpredictable(long, ip.wrapping_add(17 + next), ip.add(1 + short));
                    (end, op.add(lit))
                } else {
                    // `from` is past the one length byte there is, or the
                    // first of several.
                    let Some((p, lit)) = (if next == 255 { length(from, lit, input.iend) } else { Some((from, lit)) }) else {
                        return (ip, op, long_runs);
                    };
                    if !copy_run::<64>(p, op, lit, input.ilimit, olimit) {
                        return (ip, op, long_runs);
                    }
                    (p.add(lit), op.add(lit))
                }
            } else if short < 15 {
                // `ip + 17 <= iend` and `op + 16 <= olimit + 16`.
                copy::<16>(ip.add(1), op);
                (ip.add(1 + short), op.add(short))
            } else {
                long_runs += 1;
                let Some((p, lit)) = length(ip.add(1), short, input.iend) else {
                    return (ip, op, long_runs);
                };
                if !copy_run::<32>(p, op, lit, input.ilimit, olimit) {
                    return (ip, op, long_runs);
                }
                (p.add(lit), op.add(lit))
            };
            // The literals end at least 2 bytes before `iend`: 17 or 32 when
            // not `WIDE`, 2 or 68 when it is. The distance is inside the
            // input, and this is no block's last sequence.
            let dist = usize::from(u16::from_le(p.cast::<u16>().read_unaligned()));
            p = p.add(2);
            // The match ends inside `olimit`, so its words, which write at
            // most 24 bytes from its start or 15 past its end, stay inside the
            // output. `at` is at most 64 bytes past `olimit`, in the output or
            // at its end, so a length from the token alone, at most 18, adds
            // to it without overflow.
            let mut len = usize::from(token & 15) + 4;
            if len < 19 {
                if at.addr() + len > olimit.addr() {
                    return (ip, op, long_runs);
                }
            } else {
                match length(p, len, input.iend) {
                    Some(l) => (p, len) = l,
                    None => return (ip, op, long_runs),
                }
                if len > room(at, olimit) {
                    return (ip, op, long_runs);
                }
            }
            // The match starts in what is decoded: `dist` is 1 or more and at
            // most the bytes before `at`. Each word reads only bytes before
            // the ones it writes, or, for a period under 8, a word from the
            // match start of which it keeps the period.
            if dist.wrapping_sub(1) >= at.addr() - out.addr() {
                return (ip, op, long_runs);
            }
            let from = at.sub(dist);
            if dist >= 8 {
                copy::<8>(from, at);
                copy::<8>(from.add(8), at.add(8));
                copy::<8>(from.add(16), at.add(16));
                if len > 24 {
                    let mut k = 24;
                    if dist >= 16 {
                        while k < len {
                            copy::<16>(from.add(k), at.add(k));
                            k += 16;
                        }
                    } else {
                        while k < len {
                            copy::<8>(from.add(k), at.add(k));
                            k += 8;
                        }
                    }
                }
            } else {
                let (mask, times, step) = PERIOD[dist];
                let word = ((from.cast::<u64>().read_unaligned().to_le() & mask).wrapping_mul(times)).to_le();
                at.cast::<u64>().write_unaligned(word);
                at.add(step).cast::<u64>().write_unaligned(word);
                at.add(2 * step).cast::<u64>().write_unaligned(word);
                let mut k = 3 * step;
                while k < len {
                    at.add(k).cast::<u64>().write_unaligned(word);
                    k += step;
                }
            }
            ip = p;
            op = at.add(len);
        }
        (ip, op, long_runs)
    }
}

/// `count` and the length bytes from `p` on, up to and with the first below
/// 255, and the position after it. `None` where the input ends first.
///
/// # Safety
///
/// `p` points into a live buffer that ends at `iend`, or to its end.
#[inline(always)]
unsafe fn length(mut p: *const u8, mut count: usize, iend: *const u8) -> Option<(*const u8, usize)> {
    loop {
        if p >= iend {
            return None;
        }
        // SAFETY: `p` is before the end, and at most at the end after.
        let b = unsafe {
            let b = *p;
            p = p.add(1);
            b
        };
        count = count.saturating_add(usize::from(b));
        if b != 255 {
            return Some((p, count));
        }
    }
}

/// Copy the run of `lit` literals at `from` to `to` in words of `N` bytes, up
/// to `N - 1` past its end. False where the run ends past `ilimit` in the
/// input or `olimit` in the output, and nothing is copied.
///
/// # Safety
///
/// `from` and `ilimit` point into one live buffer or to its end, `to` and
/// `olimit` into another, writable one, and `N - 1` bytes at least follow
/// each limit in its buffer.
#[inline(always)]
unsafe fn copy_run<const N: usize>(from: *const u8, to: *mut u8, lit: usize, ilimit: *const u8, olimit: *const u8) -> bool {
    if lit > room(from, ilimit) || lit > room(to, olimit) {
        return false;
    }
    let mut k = 0;
    while k < lit {
        // SAFETY: a word starts before the run's end, which is inside both
        // limits, and stops within `N - 1` bytes of it.
        unsafe { copy::<N>(from.add(k), to.add(k)) };
        k += N;
    }
    true
}

/// The bytes from `from` up to `to`, none when `to` is before it.
#[inline(always)]
fn room(from: *const u8, to: *const u8) -> usize {
    to.addr().saturating_sub(from.addr())
}

/// Copy the `N` bytes at `from` to `to`.
///
/// # Safety
///
/// Both ranges lie inside live allocations, `to`'s one writable, and they
/// do not overlap.
#[inline(always)]
unsafe fn copy<const N: usize>(from: *const u8, to: *mut u8) {
    // The x86-64 baseline counts an unaligned 16-byte move as slow, so a
    // copy of 16 or 32 bytes went as 8-byte moves, a store each. SSE2, in
    // every x86-64, moves 16 bytes in one, as current cores do at full speed.
    #[cfg(target_arch = "x86_64")]
    if N.is_multiple_of(16) {
        use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_storeu_si128};
        let mut k = 0;
        while k < N {
            // SAFETY: the caller's, for each 16 bytes of the range.
            unsafe { _mm_storeu_si128(to.add(k).cast::<__m128i>(), _mm_loadu_si128(from.add(k).cast::<__m128i>())) };
            k += 16;
        }
        return;
    }
    // SAFETY: the caller's.
    unsafe { std::ptr::copy_nonoverlapping(from, to, N) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plain LZ4 decoder over the whole block, from `(i, o)` on, with
    /// every access checked. It returns `None` where the block is malformed.
    fn plain(src: &[u8], dst: &mut [u8], (mut i, mut o): (usize, usize)) -> Option<()> {
        let length = |i: &mut usize| -> Option<usize> {
            let mut n = 0usize;
            loop {
                let b = *src.get(*i)?;
                *i += 1;
                n += usize::from(b);
                if b != 255 {
                    return Some(n);
                }
            }
        };
        loop {
            let token = *src.get(i)?;
            i += 1;
            let mut lit = usize::from(token >> 4);
            if lit == 15 {
                lit += length(&mut i)?;
            }
            dst.get_mut(o..o.checked_add(lit)?)?.copy_from_slice(src.get(i..i.checked_add(lit)?)?);
            i += lit;
            o += lit;
            if i + 2 > src.len() {
                return (i == src.len() && o == dst.len()).then_some(());
            }
            let dist = usize::from(u16::from_le_bytes([src[i], src[i + 1]]));
            i += 2;
            let mut len = usize::from(token & 15);
            if len == 15 {
                len += length(&mut i)?;
            }
            len += 4;
            if dist == 0 || dist > o || len > dst.len() - o {
                return None;
            }
            for k in o..o + len {
                dst[k] = dst[k - dist];
            }
            o += len;
        }
    }

    /// A reproducible byte stream.
    fn noise(seed: u64, n: usize) -> Vec<u8> {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 24) as u8
            })
            .collect()
    }

    /// A block of random sequences that decodes to `n` bytes, with literal
    /// runs and match lengths of every size class and distances of every
    /// period.
    fn block(seed: u64, n: usize) -> Vec<u8> {
        let r = noise(seed, 4 * n + 64);
        let mut k = 0;
        let mut next = || {
            k += 1;
            usize::from(r[k % r.len()])
        };
        let mut out = Vec::new();
        let put = |out: &mut Vec<u8>, mut v: usize| {
            while v >= 255 {
                out.push(255);
                v -= 255;
            }
            out.push(v as u8);
        };
        let mut o = 0;
        loop {
            let pick = next();
            // The first sequence needs a literal for its match to reach.
            let lit = match pick % 5 {
                0 => 0,
                1 => next() % 15,
                2 => next() % 40,
                // Up to and over the 64 literals a wide leg copies at once.
                3 => 13 + next() % 56,
                _ => next() * 3,
            }
            .max(usize::from(o == 0));
            let len = 4 + match next() % 4 {
                0 => next() % 15,
                1 => next() % 40,
                2 => next() * 5,
                _ => next() % 4,
            };
            if o + lit + len + 5 >= n {
                let lit = n - o;
                out.push((lit.min(15) as u8) << 4);
                if lit >= 15 {
                    put(&mut out, lit - 15);
                }
                out.extend((0..lit).map(|_| next() as u8));
                return out;
            }
            let reach = o + lit;
            let dist = match next() % 3 {
                0 => 1 + next() % 8,
                1 => 1 + next() % 32,
                _ => 1 + (next() << 8 | next()),
            }
            .min(reach)
            .min(65535);
            out.push((lit.min(15) as u8) << 4 | (len - 4).min(15) as u8);
            if lit >= 15 {
                put(&mut out, lit - 15);
            }
            out.extend((0..lit).map(|_| next() as u8));
            out.extend_from_slice(&(dist as u16).to_le_bytes());
            if len - 4 >= 15 {
                put(&mut out, len - 4 - 15);
            }
            o += lit + len;
        }
    }

    /// Decode with the kernel and finish with the plain decoder, against the
    /// plain decoder alone, and return the output the kernel decoded.
    fn agree(src: &[u8], n: usize) -> usize {
        let mut want = vec![0u8; n];
        let ok = plain(src, &mut want, (0, 0)).is_some();
        let mut got = vec![0xAAu8; n];
        let (i, o) = decode_body(src, &mut got);
        assert!(i <= src.len() && o <= n);
        if ok {
            assert!(got[..o] == want[..o], "the body differs");
        }
        assert_eq!(plain(src, &mut got, (i, o)).is_some(), ok, "the finish disagrees");
        if ok {
            assert!(got == want, "the block differs");
        }
        o
    }

    /// Fewer cases under Miri, which runs each a thousand times slower.
    const SEEDS: u64 = if cfg!(miri) { 4 } else { 60 };

    #[test]
    fn bodies_decode_as_the_plain_decoder_does() {
        for seed in 0..SEEDS {
            for n in [0, 1, 40, 63, 64, 65, 100, 300, 2000, 20_000] {
                let o = agree(&block(seed, n), n);
                // The kernel stops only for the last sequences, each at most
                // 765 literals and a match of 1279.
                assert!(n < 4000 || o > n - 2100, "seed {seed}: the kernel stopped at {o} of {n}");
            }
        }
    }

    #[test]
    fn damaged_blocks_stop_where_the_plain_decoder_fails() {
        // Cut short, a byte changed, and the wrong output size: the kernel
        // must stay inside both buffers and leave the verdict to the finish.
        for seed in 0..SEEDS / 2 {
            let src = block(seed, 3000);
            for cut in [src.len() / 3, src.len() - 1, src.len() - 20] {
                agree(&src[..cut], 3000);
            }
            let r = noise(seed + 99, 64);
            for k in 0..32 {
                let mut bad = src.clone();
                let at = usize::from(r[2 * k]) * bad.len() / 256;
                bad[at] ^= r[2 * k + 1] | 1;
                agree(&bad, 3000);
            }
            for n in [2999, 3001, 100] {
                agree(&src, n);
            }
        }
    }

    #[test]
    fn noise_never_leaves_the_buffers() {
        for seed in 0..SEEDS * 3 {
            let src = noise(seed, 40 + seed as usize * 7);
            agree(&src, 64 + seed as usize * 13);
        }
    }
}
