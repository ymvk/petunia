// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The encoder, writing one frame from a buffer in memory.
//!
//! The frame declares its content size and, up to 8 MiB, is a single
//! segment, which needs no window descriptor. The input goes out in blocks of
//! up to 128 KiB. A block is compressed when that saves a 64th of it and 2
//! bytes more, as the reference encoder requires, and stored, or run-length
//! coded when all its bytes are one, otherwise. Matches reach back across
//! blocks, up to the window.

mod bits;
pub(crate) mod block;
mod fse;
mod huffman;
pub(crate) mod matcher;

use matcher::{Matcher, Params, Seq};
use std::cell::Cell;

/// The frame magic number.
const MAGIC: u32 = 0xFD2F_B528;

/// The largest block the format allows, 128 KiB.
const BLOCK: usize = crate::frame::MAX_BLOCK;

/// The largest window, as a log, 8 MiB, which every decoder accepts.
const WINDOW_LOG: u32 = 23;

/// The bytes the matcher is given at most, under the 4 GiB its 32-bit
/// positions tell apart.
const REACH: usize = 1 << 31;

/// The levels [`encode`] accepts, as the format's reference encoder numbers
/// them.
pub const LEVELS: std::ops::RangeInclusive<i32> = -7..=22;

thread_local! {
    /// A thread's sequence and literal buffers, kept from frame to frame
    /// rather than allocated for each.
    static BUFFERS: Cell<(Vec<Seq>, Vec<u8>)> = const { Cell::new((Vec::new(), Vec::new())) };
}

/// Compress `input` into one zstd frame at `level` ([`LEVELS`]; 0 is the
/// default, 3, and a level out of range is clamped), with a content checksum
/// when `checksum`.
pub fn encode(input: &[u8], level: i32, checksum: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len() / 2 + 64);
    encode_into(input, level, checksum, &mut out);
    out
}

/// [`encode`], appending the frame to `out`.
pub fn encode_into(input: &[u8], level: i32, checksum: bool, out: &mut Vec<u8>) {
    encode_within(input, level, checksum, out, REACH);
}

/// [`encode_into`], with the matcher given at most `reach` bytes of the input,
/// two windows and a block or more.
fn encode_within(input: &[u8], level: i32, checksum: bool, out: &mut Vec<u8>, reach: usize) {
    let level = level.clamp(*LEVELS.start(), *LEVELS.end());
    let n = input.len();
    let window_log = (usize::BITS - n.saturating_sub(1).leading_zeros()).clamp(10, WINDOW_LOG);
    let single = n <= 1 << WINDOW_LOG;
    // Frame header: the descriptor, a window descriptor unless single
    // segment, and the content size in the fewest bytes that hold it.
    let (fcs_flag, fcs): (u8, Vec<u8>) = if single && n < 256 {
        (0, vec![n as u8])
    } else if (256..256 + 65536).contains(&n) {
        (1, ((n - 256) as u16).to_le_bytes().to_vec())
    } else if u32::try_from(n).is_ok() {
        (2, (n as u32).to_le_bytes().to_vec())
    } else {
        (3, (n as u64).to_le_bytes().to_vec())
    };
    out.extend_from_slice(&MAGIC.to_le_bytes());
    out.push(fcs_flag << 6 | u8::from(single) << 5 | u8::from(checksum) << 2);
    if !single {
        // Exponent only: a power-of-two window.
        out.push(((WINDOW_LOG - 10) << 3) as u8);
    }
    out.extend_from_slice(&fcs);
    let window = if single { n } else { 1 << window_log };
    let mut m = Matcher::new(Params::of(level), window, n);
    let (mut seqs, mut lits) = BUFFERS.try_with(Cell::take).unwrap_or_default();
    let mut start = 0;
    // The byte the matcher counts positions from. A long input moves it on to
    // the last window before the block, since no match reaches further back.
    let mut origin = 0;
    loop {
        let end = (start + BLOCK).min(n);
        if end - origin > reach {
            // A whole number of windows, which the matcher's tables divide.
            let by = (start - origin) / window * window - window;
            m.advance(by);
            origin += by;
        }
        let last = end == n;
        let src = &input[start..end];
        let rep = m.rep;
        let header = |kind: u32, size: usize| (u32::from(last) | kind << 1 | (size as u32) << 3).to_le_bytes();
        seqs.clear();
        lits.clear();
        if !src.is_empty() {
            // Matched even when run-length coded, so later blocks find it.
            m.block(&input[origin..], start - origin, end - origin, &mut seqs, &mut lits);
        }
        // Bytes that each equal the one before are all the same, and comparing
        // the block with itself one byte on is one call to `memcmp`.
        if src.len() > 1 && src[1..] == src[..src.len() - 1] {
            m.rep = rep;
            out.extend_from_slice(&header(1, src.len())[..3]);
            out.push(src[0]);
        } else {
            // The block goes straight after its header, and is stored
            // instead unless it saves what the reference encoder requires.
            let at = out.len();
            out.extend_from_slice(&[0; 3]);
            let coded = !src.is_empty() && block::compress(&seqs, &lits, out);
            let size = out.len() - at - 3;
            if coded && size + block::min_gain(src.len()) < src.len() {
                out[at..at + 3].copy_from_slice(&header(2, size)[..3]);
            } else {
                // Stored, so the decoder sees none of its sequences and
                // keeps the repeat offsets it had.
                m.rep = rep;
                out.truncate(at);
                out.extend_from_slice(&header(0, src.len())[..3]);
                out.extend_from_slice(src);
            }
        }
        if last {
            break;
        }
        start = end;
    }
    let _ = BUFFERS.try_with(|b| b.set((seqs, lits)));
    if checksum {
        out.extend_from_slice(&(crate::xxh64::xxh64(input) as u32).to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// Buffers that compress the ways image data does, and some that do not.
    fn shapes(n: usize, seed: u64) -> Vec<Vec<u8>> {
        let j = noise(seed, n);
        vec![
            (0..n).map(|k| ((k / 3) as u32 * 7 / 5) as u8 ^ (j[k] & 3)).collect(),
            (0..n).map(|k| ((k / 37) % 5) as u8 * 50 + (k % (1 + k / 1000 % 17)) as u8).collect(),
            (0..n).map(|k| if (k / 300).is_multiple_of(3) { 0 } else { j[k % 700] }).collect(),
            (0..n).map(|k| j[k] & 0x0F).collect(),
            j,
            vec![9; n],
        ]
    }

    #[test]
    fn frames_decode_to_their_input() {
        for n in [0, 1, 7, 64, 255, 256, 300, 4096, 70_000, 131_072, 131_073, 400_001] {
            for (k, data) in shapes(n, n as u64).into_iter().enumerate() {
                for level in [-3, 1, 2, 3, 5, 6, 9, 15] {
                    for checksum in [false, true] {
                        let f = encode(&data, level, checksum);
                        let back = crate::decode_to_vec(&f, usize::MAX).unwrap_or_else(|e| panic!("n {n} shape {k} level {level}: {e:?}"));
                        assert!(back == data, "n {n} shape {k} level {level}: decoded differs");
                    }
                }
            }
        }
    }

    /// A block of one byte is run-length coded at every level, whatever its
    /// length, and one that differs in a single byte, wherever, is not.
    #[test]
    fn only_a_block_of_one_byte_is_run_length_coded() {
        for level in LEVELS.step_by(if cfg!(miri) { 10 } else { 1 }) {
            for n in [2usize, 3, 15, 16, 17, 1000, if cfg!(miri) { 2000 } else { BLOCK }] {
                let frame = encode(&vec![9; n], level, false);
                // The last block's header, its type in bits 1 and 2 and its
                // decoded size above, and then the byte.
                let header = (1 | 1 << 1 | (n as u32) << 3).to_le_bytes();
                assert_eq!(frame[frame.len() - 4..], [header[0], header[1], header[2], 9], "{n} bytes at level {level}");
                assert_eq!(crate::decode_to_vec(&frame, BLOCK).unwrap(), vec![9; n]);
                for at in [0, 1, n / 2, n - 1] {
                    let mut data = vec![9; n];
                    data[at] = 8;
                    assert_eq!(crate::decode_to_vec(&encode(&data, level, false), BLOCK).unwrap(), data, "{n} bytes, {at} differs");
                }
            }
        }
    }

    #[test]
    fn compressible_data_shrinks() {
        let data = &shapes(200_000, 3)[1];
        let f = encode(data, 3, false);
        assert!(f.len() < data.len() / 10, "{} of {}", f.len(), data.len());
        assert!(encode(&vec![0; 100_000], 1, false).len() < 100);
    }

    #[test]
    fn frames_in_turn_decode_through_tables_kept() {
        // The single-probe levels keep a thread's tables from frame to frame,
        // so each frame here meets the slots of those before it, larger and
        // smaller, at other levels.
        for n in [3000, 300, 5000, 64] {
            for (k, data) in shapes(n, 11).into_iter().enumerate() {
                for level in [1, 4, 2] {
                    let f = encode(&data, level, false);
                    let back = crate::decode_to_vec(&f, usize::MAX).unwrap();
                    assert!(back == data, "n {n} shape {k} level {level}: decoded differs");
                }
            }
        }
    }

    /// A matcher made for a frame of 4 GiB or more, whose positions pass
    /// what a slot holds, keeps none of its tables for the next frame. Only
    /// the matcher is made: the frame itself is not needed.
    #[test]
    fn tables_of_a_frame_past_what_a_slot_holds_are_not_kept() {
        let data = &shapes(4000, 5)[0];
        let want = encode(data, 1, false);
        for len in [u32::MAX as usize, (u32::MAX as usize).saturating_add(6), isize::MAX as usize] {
            drop(Matcher::new(Params::of(1), 1 << WINDOW_LOG, len));
            assert!(encode(data, 1, false) == want, "after a frame of {len} bytes");
        }
    }

    #[test]
    fn tables_start_over_before_their_slots_overflow() {
        let data = &shapes(4000, 5)[0];
        let want = encode(data, 1, false);
        matcher::set_kept_base(u32::MAX - 1000);
        assert!(encode(data, 1, false) == want);
        assert!(encode(data, 1, false) == want);
    }

    /// Phrases drawn from a few, each between bytes of noise, as image data
    /// repeats. Every copy of a phrase is at a distance of its own, so that it
    /// is found through the tables and not as a repeat offset.
    fn records(seed: u64, n: usize) -> Vec<u8> {
        let phrases = noise(seed, 48 * 300);
        // A record takes about 23 bytes drawn for its 195, so these last.
        let mut draw = noise(seed + 1, n / 6 + 1000).into_iter().map(usize::from);
        let mut out = Vec::with_capacity(n + 340);
        while out.len() < n {
            let (k, len, gap) = (draw.next().unwrap() % 48, 45 + draw.next().unwrap(), draw.next().unwrap() % 40);
            out.extend_from_slice(&phrases[k * 300..][..len]);
            out.extend((0..gap).map(|_| draw.next().unwrap() as u8));
        }
        out.truncate(n);
        out
    }

    /// What each block of `frame` takes, coded. Each must decode to its part
    /// of `input`. The output is a buffer of a few windows that is moved
    /// along, so that a long frame is never held twice.
    fn block_sizes(frame: &[u8], input: &[u8]) -> Vec<usize> {
        let Ok(crate::Header::Frame(h)) = crate::header(frame) else { panic!("no frame header") };
        assert_eq!(h.content_size, Some(input.len() as u64));
        let mut dec = crate::Decoder::new();
        dec.start(&h).unwrap();
        let window = h.window_size as usize;
        let mut out = vec![0; 4 * window + BLOCK];
        let (mut sizes, mut ip, mut pos, mut done) = (Vec::new(), h.len, 0, 0);
        loop {
            if pos + BLOCK > out.len() {
                out.copy_within(pos - window..pos, 0);
                pos = window;
            }
            let (from, at) = (pos, ip);
            let last = dec.block(&h, frame, &mut ip, &mut out[..], &mut pos).unwrap();
            assert!(out[from..pos] == input[done..done + pos - from], "block {} decodes to other bytes", sizes.len());
            done += pos - from;
            sizes.push(ip - at);
            if last {
                break;
            }
        }
        assert_eq!(done, input.len());
        if h.has_checksum {
            ip = dec.check(crate::xxh64::xxh64(input), frame, ip).unwrap();
        }
        assert_eq!(ip, frame.len());
        sizes
    }

    /// The matches of an input that the matcher is given in stretches are
    /// those it finds with all of it at hand.
    #[test]
    #[cfg_attr(miri, ignore = "encodes 25 MiB at each of four levels")]
    fn a_long_input_in_stretches_gives_the_same_frame() {
        let window = 1 << WINDOW_LOG;
        // The matcher's origin moves after 17 MiB and 24, to a window or more
        // before the block, and each time phrases lie on both sides.
        let mut input = vec![0; 3 * window + BLOCK];
        for (seed, at) in [(1, 0), (3, 2 * window - BLOCK), (3, 2 * window + 3 * BLOCK), (5, 3 * window - 2 * BLOCK)] {
            input[at..at + 3 * BLOCK].copy_from_slice(&records(seed, 3 * BLOCK));
        }
        for level in [1, 3, 6, 16] {
            let whole = encode(&input, level, true);
            for reach in [2 * window + BLOCK, 2 * window + 2 * BLOCK, 2 * window + 5 * BLOCK] {
                let mut stretches = Vec::new();
                encode_within(&input, level, true, &mut stretches, reach);
                assert!(stretches == whole, "level {level}, {reach} bytes at a time");
            }
            block_sizes(&whole, &input);
        }
    }

    /// Positions pass what a table slot holds. The bytes before and after are
    /// the same phrases, and those at the start of the input, whose positions
    /// have the same low 32 bits as the ones after, are others.
    #[test]
    #[ignore = "encodes a little over 4 GiB at every kind of level, with the input in memory"]
    fn matches_are_right_across_4_gib() {
        const LINE: usize = 1 << 32;
        const MIB: usize = 1 << 20;
        let mut input = vec![0; LINE + 16 * MIB];
        input[..16 * MIB].copy_from_slice(&records(1, 16 * MIB));
        input[LINE - 8 * MIB..].copy_from_slice(&records(3, 24 * MIB));
        let small = &shapes(100_000, 5)[2];
        let mut failures = Vec::new();
        for level in [-1, 1, 2, 3, 4, 6, 7, 8, 9, 12, 16, 22] {
            // What tables that hold no slots yet make of a small frame, which
            // leaves its own behind.
            let want = std::thread::scope(|s| s.spawn(|| encode(small, level, true)).join().unwrap());
            assert!(encode(small, level, true) == want);
            // The levels that keep their tables from frame to frame clear them
            // for a frame whose positions pass what a slot holds, and keep
            // none of its own.
            let keeps = level < 6;
            assert!(!keeps || matcher::kept_base() > 1);
            let cleared = matcher::STARTED_OVER.get();
            let start = std::time::Instant::now();
            let frame = encode(&input, level, true);
            let took = start.elapsed();
            assert_eq!(matcher::STARTED_OVER.get() - cleared, usize::from(keeps), "level {level}");
            assert!(!keeps || matcher::kept_base() == 0, "level {level} keeps tables");
            let sizes = block_sizes(&frame, &input);
            let blocks = |from: usize, to: usize| sizes[from / BLOCK..to / BLOCK].iter().sum::<usize>();
            // Two stretches of the phrases, each a window after they start.
            let before = blocks(LINE - 4 * MIB, LINE);
            let after = blocks(LINE + 12 * MIB, LINE + 16 * MIB);
            println!("level {level}: {} bytes in {took:.1?}, 4 MiB before the line in {before}, after it in {after}", frame.len());
            if after > before + before / 20 {
                failures.push(format!("level {level}: 4 MiB in {before} bytes before 4 GiB and in {after} after"));
            }
            assert!(encode(small, level, true) == want, "a frame after the long one, level {level}");
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }
}
