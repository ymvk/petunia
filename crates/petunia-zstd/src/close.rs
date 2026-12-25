// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The ends of four literal streams, decoded side by side.
//!
//! The streams run out at different symbols and different bytes, and a loop
//! that stops for each of them mispredicts its way through the last hundred
//! symbols. Here each stream's first bytes, which are the last it decodes,
//! are copied above a run of zeros, and all four lanes decode on past the end
//! of theirs until the longest is done.
//!
//! What a lane decodes past its stream is the code of all zeros again and
//! again, and that is the longest code there is. So the stream was used
//! exactly if and only if the lane stopped that many codes of that length
//! past the start: a stream with bits to spare left at least one symbol of
//! its own among the extra ones, and its lane stops higher, since no code is
//! longer; one that fell short stops lower.

use crate::Error;
use crate::bits::Backward;
use crate::huffman::{Huffman, PEEK, TABLE};

/// Lookups between two reloads: five codes of up to 11 bits use at most 55
/// of the 56 bits a reload leaves above the mark.
const PER_RELOAD: usize = 5;

/// The most rounds between two looks at which streams are done.
const ROUNDS: usize = 16;

/// The most bytes a lane's word moves back in that many rounds.
const BACK: usize = 7 * ROUNDS;

/// Zeros below a stream's first bytes: what the rounds move back from a word
/// 8 bytes below them, which is where a stream with no bits left has it.
const ZEROS: usize = BACK + 16;

/// A stream's first bytes, those of every word that the rounds could move
/// past the start.
const FIRST: usize = BACK + 16;

/// What the rounds write for a lane: two symbols a lookup, and the byte after
/// that a lookup of one symbol writes.
const TRAY: usize = 2 * PER_RELOAD * ROUNDS + 1;

/// Decode the rest of the streams, each `s` a reader in one of `streams`,
/// into the rest of their segments `o`, and check that it uses them exactly.
#[inline(always)]
pub(crate) fn close<const KERNEL: bool>(
    huf: &Huffman,
    two: bool,
    streams: [&[u8]; 4],
    s: &[Backward<'_>; 4],
    mut o: [&mut [u8]; 4],
) -> Result<(), Error> {
    let longest = huf.longest as isize;
    let mut left = [0, 1, 2, 3].map(|k| s[k].bits_left());
    if (0..4).any(|k| left[k] < 0 || o[k].is_empty() && left[k] != 0) {
        return Err(Error::Corrupt("literal stream not consumed exactly"));
    }
    let mut firsts = [[0u8; ZEROS + FIRST]; 4];
    for (first, stream) in firsts.iter_mut().zip(streams) {
        match stream.first_chunk::<FIRST>() {
            Some(bytes) => first[ZEROS..].copy_from_slice(bytes),
            None => first[ZEROS..ZEROS + stream.len()].copy_from_slice(stream),
        }
    }
    let mut trays = [[0u8; TRAY]; 4];
    loop {
        let most = o.iter().map(|o| o.len()).max().unwrap_or(0);
        if most == 0 {
            return Ok(());
        }
        // A one-symbol lookup is a symbol, and a two-symbol one takes some
        // eight bits or more of a tree that has pairs.
        let mut rounds = most.div_ceil(PER_RELOAD).min(ROUNDS);
        if two {
            let bits = left.iter().max().map_or(0, |&l| l as usize);
            rounds = rounds.min(bits / (8 * PER_RELOAD) + 1);
        }
        // Where each lane's word is, from the start of its stream, or for a
        // stream that is done, in the zeros below the first bytes.
        let at = left.map(|l| (l - 57).div_euclid(8));
        let mut lanes = Lanes {
            bits: [1; 4],
            at: firsts.each_ref().map(|f| f.as_ptr().wrapping_add(BACK)),
            to: trays.each_mut().map(|t| t.as_mut_ptr()),
        };
        let mut base = [core::ptr::null(); 4];
        for k in 0..4 {
            if o[k].is_empty() {
                continue;
            }
            let (from, word) = if at[k] < BACK as isize {
                let word = (at[k] + ZEROS as isize) as usize;
                (&firsts[k][..], word)
            } else {
                (streams[k], at[k] as usize)
            };
            let used = (8 * at[k] + 64 - left[k]) as u32;
            lanes.bits[k] = (crate::bits::le64(from, word) | 1) << (used & 7);
            lanes.at[k] = from.as_ptr().wrapping_add(word);
            base[k] = lanes.at[k];
        }
        // SAFETY: a word in the stream starts at least `BACK` bytes into it,
        // one in the copy at least `BACK` bytes into the zeros, and so does
        // that of a stream that is done; and a tray holds what `ROUNDS` give.
        #[allow(unsafe_code)]
        unsafe {
            if two { pairs::<KERNEL>(&huf.pair, &mut lanes, rounds) } else { singles(&huf.table, &mut lanes, rounds) }
        }
        for k in 0..4 {
            let want = o[k].len();
            if want == 0 {
                continue;
            }
            let back = (base[k].addr() - lanes.at[k].addr()) as isize;
            left[k] = 8 * (at[k] - back) + 64 - lanes.bits[k].trailing_zeros() as isize;
            let got = lanes.to[k].addr() - trays[k].as_ptr().addr();
            let (now, later) = core::mem::take(&mut o[k]).split_at_mut(got.min(want));
            now.copy_from_slice(&trays[k][..now.len()]);
            o[k] = later;
            if if got < want { left[k] < 0 } else { left[k] != -((got - want) as isize * longest) } {
                return Err(Error::Corrupt("literal stream not consumed exactly"));
            }
            if got >= want {
                left[k] = 0;
            }
        }
    }
}

/// Four lanes: the unused bits of each word at the top, above a mark bit
/// whose trailing zeros count the bits used; where each word is; and where
/// each lane writes.
struct Lanes {
    bits: [u64; 4],
    at: [*const u8; 4],
    to: [*mut u8; 4],
}

/// `rounds` rounds through the one-symbol table.
///
/// # Safety
///
/// Each word is at least `7 * rounds` bytes into bytes that may be read, and
/// each lane may write `PER_RELOAD * rounds` bytes.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn singles(table: &[u16; TABLE], lanes: &mut Lanes, rounds: usize) {
    let ([mut a, mut b, mut c, mut d], [mut ia, mut ib, mut ic, mut id], [oa, ob, oc, od]) =
        (lanes.bits, lanes.at, lanes.to);
    let one = |bits: &mut u64| {
        let e = table[(*bits >> (64 - PEEK)) as usize];
        *bits <<= e & 63;
        (e >> 8) as u8
    };
    for n in 0..rounds {
        for i in n * PER_RELOAD..(n + 1) * PER_RELOAD {
            // SAFETY: the caller's.
            unsafe {
                *oa.add(i) = one(&mut a);
                *ob.add(i) = one(&mut b);
                *oc.add(i) = one(&mut c);
                *od.add(i) = one(&mut d);
            }
        }
        // SAFETY: the caller's.
        unsafe {
            reload(&mut ia, &mut a);
            reload(&mut ib, &mut b);
            reload(&mut ic, &mut c);
            reload(&mut id, &mut d);
        }
    }
    *lanes =
        Lanes { bits: [a, b, c, d], at: [ia, ib, ic, id], to: lanes.to.map(|to| to.wrapping_add(rounds * PER_RELOAD)) };
}

/// `rounds` rounds through the two-symbol table.
///
/// # Safety
///
/// As for [`singles`], with twice the bytes to write and one more.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn pairs<const KERNEL: bool>(table: &[[u8; 4]; TABLE], lanes: &mut Lanes, rounds: usize) {
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    if KERNEL {
        let mut c = crate::lanes::Two { bits: lanes.bits, to: lanes.to, at: lanes.at, table, rounds };
        // SAFETY: the caller's.
        unsafe { crate::lanes::two(&mut c) };
        *lanes = Lanes { bits: c.bits, at: c.at, to: c.to };
        return;
    }
    let ([mut a, mut b, mut c, mut d], [mut ia, mut ib, mut ic, mut id], [mut oa, mut ob, mut oc, mut od]) =
        (lanes.bits, lanes.at, lanes.to);
    let two = |bits: &mut u64, to: &mut *mut u8| {
        let e = u32::from_le_bytes(table[(*bits >> (64 - PEEK)) as usize]);
        // SAFETY: the caller's; an entry's count is 1 or 2.
        unsafe {
            to.cast::<[u8; 2]>().write_unaligned(crate::huffman::symbols(e));
            *to = to.add(crate::huffman::holds(e));
        }
        *bits <<= e & 63;
    };
    for _ in 0..rounds {
        for _ in 0..PER_RELOAD {
            two(&mut a, &mut oa);
            two(&mut b, &mut ob);
            two(&mut c, &mut oc);
            two(&mut d, &mut od);
        }
        // SAFETY: the caller's.
        unsafe {
            reload(&mut ia, &mut a);
            reload(&mut ib, &mut b);
            reload(&mut ic, &mut c);
            reload(&mut id, &mut d);
        }
    }
    *lanes = Lanes { bits: [a, b, c, d], at: [ia, ib, ic, id], to: [oa, ob, oc, od] };
}

/// Move a lane's word back over the whole bytes it used, at most 7.
///
/// # Safety
///
/// The word, once moved, may be read.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn reload(at: &mut *const u8, bits: &mut u64) {
    let used = bits.trailing_zeros();
    // SAFETY: the caller's.
    unsafe {
        *at = at.sub((used >> 3) as usize);
        *bits = (u64::from_le_bytes(at.cast::<[u8; 8]>().read_unaligned()) | 1) << (used & 7);
    }
}
