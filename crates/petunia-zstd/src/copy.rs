// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The output of a frame and the copies that fill it.
//!
//! A frame decodes front to back into one flat slice, so every byte it has
//! produced stays addressable and a match reads its source from the output
//! itself. Where the output has room before its limit, literal and match
//! copies move 16 or 8 bytes at a time and may write up to 15 bytes past the
//! copy; the next copy writes over them.

use std::mem::MaybeUninit;

/// The output a frame writes, front to back.
///
/// Every store goes through these methods or `copy_within` of bytes already
/// written, so every byte before the write position has been written.
pub(crate) trait Output {
    /// Copy `src` in; `self` is exactly as long.
    fn put(&mut self, src: &[u8]);
    fn fill_byte(&mut self, byte: u8);
}

impl Output for [u8] {
    #[inline(always)]
    fn put(&mut self, src: &[u8]) {
        self.copy_from_slice(src);
    }
    #[inline(always)]
    fn fill_byte(&mut self, byte: u8) {
        self.fill(byte);
    }
}

/// A vector's spare capacity, written without a zero fill first.
impl Output for [MaybeUninit<u8>] {
    #[inline(always)]
    fn put(&mut self, src: &[u8]) {
        self.write_copy_of_slice(src);
    }
    #[inline(always)]
    fn fill_byte(&mut self, byte: u8) {
        self.fill(MaybeUninit::new(byte));
    }
}

/// The room a sequence needs after its end, in the output, for its copies
/// to move whole words.
pub(crate) const ROOM: usize = 16;

/// The bytes the literal buffer needs past its last literal for a sequence's
/// literals to move as whole words.
pub(crate) const LITERAL_ROOM: usize = 16;

/// Execute one sequence in whole words, `llen` literals from `lits[lit..]` to
/// `out[at..]` and then `mlen` bytes from `offset` back.
///
/// The literals move 16 bytes at a time. A match at least 16 back moves 16 at
/// a time and one at least 8 back moves 8, since neither move then reads what
/// it writes. A shorter offset repeats its source, so the first 8 bytes are
/// spread one at a time; after them the pattern recurs a whole number of
/// periods (at least 8 bytes) back, and 8-byte moves take over. Each part
/// writes up to 15 bytes past itself, which the next writes over. Every read
/// is of literals or of output already written.
///
/// # Safety
///
/// `T` is one byte, `at + llen + mlen + ROOM <= out.len()`,
/// `lit + llen + LITERAL_ROOM <= lits.len()`, `1 <= offset <= at + llen`,
/// `mlen >= 3`, and `out[..at]` has been written.
#[allow(unsafe_code)]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sequence<T: Copy>(
    out: &mut [T],
    at: usize,
    lits: &[u8],
    lit: usize,
    llen: usize,
    offset: usize,
    mlen: usize,
) {
    const { assert!(size_of::<T>() == 1) };
    let o = out.as_mut_ptr().cast::<u8>();
    // SAFETY: the bounds above keep every move inside `out` and `lits`: the
    // literals write to at most `at + llen + 16 <= at + llen + mlen + 13`,
    // the match to at most `at + llen + mlen + 15`, and the literal reads end
    // by `lit + llen + 15`.
    unsafe {
        let (d, s) = (o.add(at), lits.as_ptr().add(lit));
        copy16(d, s);
        let mut i = 16;
        while i < llen {
            copy16(d.add(i), s.add(i));
            i += 16;
        }
        let d = o.add(at + llen);
        let s = d.sub(offset);
        if offset >= 16 {
            copy16(d, s);
            let mut i = 16;
            while i < mlen {
                copy16(d.add(i), s.add(i));
                i += 16;
            }
        } else if offset >= 8 {
            let mut i = 0;
            while i < mlen {
                copy8(d.add(i), s.add(i));
                i += 8;
            }
        } else {
            const BACK: [usize; 8] = [0, 8, 8, 9, 8, 10, 12, 14];
            for k in 0..8 {
                *d.add(k) = *s.add(k);
            }
            // A whole number of periods, at least 8 bytes and at most 14,
            // so it can reach back past the match's start.
            let back = BACK[offset];
            let mut i = 8;
            while i < mlen {
                copy8(d.add(i), d.add(i).sub(back));
                i += 8;
            }
        }
    }
}

/// Move 16 bytes; the two ranges do not overlap.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn copy16(d: *mut u8, s: *const u8) {
    // SAFETY: the caller's.
    unsafe { d.cast::<[u8; 16]>().write_unaligned(s.cast::<[u8; 16]>().read_unaligned()) }
}

/// Move 8 bytes; the two ranges do not overlap.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn copy8(d: *mut u8, s: *const u8) {
    // SAFETY: the caller's.
    unsafe { d.cast::<[u8; 8]>().write_unaligned(s.cast::<[u8; 8]>().read_unaligned()) }
}

/// A match copied exactly, without writing past it, for the end of the
/// output.
pub(crate) fn matched_exact<T: Copy>(out: &mut [T], at: usize, offset: usize, n: usize) {
    // Each round copies a whole number of periods, doubling the span.
    let src = at - offset;
    let mut done = 0;
    while done < n {
        let k = (at + done - src).min(n - done);
        out.copy_within(src..src + k, at + done);
        done += k;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The byte-at-a-time definition of a match.
    fn reference(out: &mut [u8], at: usize, offset: usize, n: usize) {
        for i in 0..n {
            out[at + i] = out[at + i - offset];
        }
    }

    #[test]
    fn sequences_agree_with_the_definition_for_every_short_shape() {
        let lits: Vec<u8> = (0..120).map(|i| 200 - i).collect();
        for offset in 1..40 {
            for mlen in 3..70 {
                for llen in [0usize, 1, 7, 16, 17, 40] {
                    let at = 48;
                    let end = at + llen + mlen;
                    let seed: Vec<u8> = (0..end + ROOM).map(|i| (i * 7 + 3) as u8).collect();
                    let mut want = seed.clone();
                    want[at..at + llen].copy_from_slice(&lits[5..5 + llen]);
                    reference(&mut want, at + llen, offset, mlen);
                    let mut got = seed.clone();
                    // SAFETY: `got` has ROOM past the sequence and `lits` has
                    // LITERAL_ROOM past the literals; the offset is within
                    // what came before.
                    #[allow(unsafe_code)]
                    unsafe {
                        sequence(&mut got, at, &lits, 5, llen, offset, mlen);
                    }
                    assert_eq!(&got[..end], &want[..end], "offset {offset} mlen {mlen} llen {llen}");
                }
            }
        }
    }

    #[test]
    fn exact_matches_write_nothing_past_themselves() {
        for offset in 1..40 {
            for n in 1..70 {
                let at = 48;
                let seed: Vec<u8> = (0..at + n + 8).map(|i| (i * 7 + 3) as u8).collect();
                let mut want = seed.clone();
                reference(&mut want, at, offset, n);
                let mut got = seed.clone();
                matched_exact(&mut got, at, offset, n);
                assert_eq!(got, want, "offset {offset} n {n}");
            }
        }
    }
}
