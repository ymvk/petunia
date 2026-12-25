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
//! copies move whole words and may write up to 63 bytes past the copy; the next
//! copy writes over them.

use std::mem::MaybeUninit;

/// The output a frame writes, front to back.
///
/// Every store goes through these methods or `copy_within` of bytes already
/// written, so every byte before the write position has been written.
pub(crate) trait Output {
    /// Copy `src` in; `self` is exactly as long.
    fn put(&mut self, src: &[u8]);
    fn fill_byte(&mut self, byte: u8);
    /// The first `n` bytes.
    ///
    /// # Safety
    ///
    /// They have been written.
    #[allow(unsafe_code)]
    unsafe fn written(&self, n: usize) -> &[u8];
}

impl Output for [u8] {
    #[inline(always)]
    fn put(&mut self, src: &[u8]) {
        if !block(self.as_mut_ptr(), self.len(), src) {
            self.copy_from_slice(src);
        }
    }
    #[inline(always)]
    fn fill_byte(&mut self, byte: u8) {
        self.fill(byte);
    }
    #[inline(always)]
    #[allow(unsafe_code)]
    unsafe fn written(&self, n: usize) -> &[u8] {
        &self[..n]
    }
}

/// A vector's spare capacity, written without a zero fill first.
impl Output for [MaybeUninit<u8>] {
    #[inline(always)]
    fn put(&mut self, src: &[u8]) {
        if !block(self.as_mut_ptr().cast(), self.len(), src) {
            self.write_copy_of_slice(src);
        }
    }
    #[inline(always)]
    fn fill_byte(&mut self, byte: u8) {
        self.fill(MaybeUninit::new(byte));
    }
    #[inline(always)]
    #[allow(unsafe_code)]
    unsafe fn written(&self, n: usize) -> &[u8] {
        // SAFETY: the caller's.
        unsafe { self[..n].assume_init_ref() }
    }
}

/// Copy a long `src` over the `len` bytes at `to`, which are writable, from
/// three places in it side by side, and return whether it did.
///
/// A stored block comes straight from the input, most of it from memory, and
/// one place at a time leaves the CPU waiting on one run of misses. The
/// stores start where a cache line does: ones that straddle two lose the gain.
#[inline(always)]
#[allow(unused_variables)]
fn block(to: *mut u8, len: usize, src: &[u8]) -> bool {
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    if len >= 1 << 15 && src.len() == len && std::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2, and `to` starts `len` writable bytes.
        #[allow(unsafe_code)]
        unsafe {
            thirds(to, src);
        }
        return true;
    }
    false
}

/// How far ahead of each place [`thirds`] prefetches.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
const AHEAD: usize = 512;

/// # Safety
///
/// The CPU must support AVX2, and `to` must start `src.len()` writable bytes
/// that `src` does not overlap.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn thirds(to: *mut u8, src: &[u8]) {
    use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch, _mm256_loadu_si256, _mm256_storeu_si256};
    let head = to.addr().wrapping_neg() & 63;
    // SAFETY: a block is longer than the 64 bytes that hold its head.
    unsafe { to.cast::<[u8; 64]>().write_unaligned(src.as_ptr().cast::<[u8; 64]>().read_unaligned()) };
    let (to, src) = (to.wrapping_add(head), &src[head..]);
    let part = (src.len() / 3) & !63;
    let from = src.as_ptr();
    let mut i = 0;
    while i < part {
        for k in 0..3 {
            let at = k * part + i;
            // SAFETY: `at + 64 <= 3 * part <= src.len()`; a prefetch may name
            // any address.
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(from.wrapping_add(at + AHEAD).cast());
                let a = _mm256_loadu_si256(from.add(at).cast());
                let b = _mm256_loadu_si256(from.add(at + 32).cast());
                _mm256_storeu_si256(to.add(at).cast(), a);
                _mm256_storeu_si256(to.add(at + 32).cast(), b);
            }
        }
        i += 64;
    }
    // SAFETY: the caller's.
    unsafe { core::ptr::copy_nonoverlapping(from.add(3 * part), to.add(3 * part), src.len() - 3 * part) };
}

/// The room a sequence needs after its end, in the output, for its copies
/// to move whole words.
pub(crate) const ROOM: usize = 64;

/// The bytes the literal buffer needs past its last literal for a sequence's
/// literals to move as whole words.
pub(crate) const LITERAL_ROOM: usize = 64;

/// Execute one sequence in whole words, `llen` literals from `lits[lit..]` to
/// `out[at..]` and then `mlen` bytes from `offset` back.
///
/// The first 64 literals move at once, or the first 16 when `SHORT` says that
/// there are no more, and the rest 32 at a time. A match at least 16 back moves
/// 16 bytes at a time and one at least 8 back moves 8, since neither move then
/// reads what it writes. A shorter offset repeats its source, so the first 8
/// bytes are spread one at a time; after them the pattern recurs a whole number
/// of periods (at least 8 bytes) back, and 8-byte moves take over. The literals
/// write up to 64 bytes past themselves and the match up to 15, which the next
/// copy writes over. Every read is of literals or of output already written.
///
/// # Safety
///
/// `T` is one byte, `at + llen + mlen + ROOM <= out.len()`,
/// `lit + llen + LITERAL_ROOM <= lits.len()`, `1 <= offset <= at + llen`,
/// `mlen >= 3`, `out[..at]` has been written, and `llen <= 16` if `SHORT`.
#[allow(unsafe_code)]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sequence<T: Copy, const SHORT: bool>(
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
    // literals write to at most `at + llen + 64 <= at + llen + mlen + 61`,
    // the match to at most `at + llen + mlen + 15`, and the literal reads end
    // by `lit + llen + 64`.
    unsafe {
        let (d, s) = (o.add(at), lits.as_ptr().add(lit));
        if SHORT {
            copy16(d, s);
        } else {
            for i in [0, 16, 32, 48] {
                copy16(d.add(i), s.add(i));
            }
            let mut i = 64;
            while i < llen {
                copy16(d.add(i), s.add(i));
                copy16(d.add(i + 16), s.add(i + 16));
                i += 32;
            }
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
                        sequence::<u8, false>(&mut got, at, &lits, 5, llen, offset, mlen);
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
