// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! BloscLZ blocks, Blosc's own LZ77 codec.
//!
//! A block is a run of instructions, each led by a control byte; the first
//! control byte keeps only its low five bits. Below 32 it is a literal run of
//! `ctrl + 1` bytes. From 32 up it is a match. Its top three bits are the
//! length less 2 (7 continues in bytes that add up until one is below 255),
//! and its low five bits, with the byte after any length bytes, the distance
//! less 1. A distance byte of 255 under the highest five bits instead takes a
//! two-byte big-endian distance beyond the short range. A block ends with
//! literals, since a match is copied only when another control byte follows
//! it.

use crate::Error;
use crate::lz::{Effort, Search, copy_match};

/// The longest short distance, less 1, which is thirteen bits.
const NEAR: usize = 8191;

/// Decode the BloscLZ block `src` into `dst`, which it must fill exactly.
pub(crate) fn decode(src: &[u8], dst: &mut [u8]) -> Result<(), Error> {
    const BAD: Error = Error::Corrupt("BloscLZ");
    let Some(&first) = src.first() else {
        return if dst.is_empty() { Ok(()) } else { Err(BAD) };
    };
    let mut ctrl = usize::from(first & 31);
    let (mut i, mut o) = (1usize, 0usize);
    let next = |i: &mut usize| -> Result<usize, Error> {
        let b = *src.get(*i).ok_or(Error::Truncated("BloscLZ block"))?;
        *i += 1;
        Ok(usize::from(b))
    };
    // A match's length, distance and far-distance bytes are read only with a
    // byte after them still to come.
    let more = |i: usize| if i + 1 < src.len() { Ok(()) } else { Err(Error::Truncated("BloscLZ match")) };
    loop {
        if ctrl >= 32 {
            let mut len = (ctrl >> 5) - 1;
            let high = (ctrl & 31) << 8;
            if len == 6 {
                loop {
                    more(i)?;
                    let b = next(&mut i)?;
                    len = len.saturating_add(b);
                    if b != 255 {
                        break;
                    }
                }
            }
            more(i)?;
            let low = next(&mut i)?;
            len = len.saturating_add(3);
            let mut dist = high + low + 1;
            if low == 255 && high == 31 << 8 {
                more(i + 1)?;
                let far = next(&mut i)? << 8 | next(&mut i)?;
                dist = far + NEAR + 1;
            }
            if dist > o || len > dst.len() - o {
                return Err(BAD);
            }
            if i >= src.len() {
                break;
            }
            copy_match(dst, o, dist, len);
            o += len;
        } else {
            let n = ctrl + 1;
            let from = src.get(i..i + n).ok_or(Error::Truncated("BloscLZ literals"))?;
            dst.get_mut(o..o + n).ok_or(BAD)?.copy_from_slice(from);
            i += n;
            o += n;
            if i >= src.len() {
                break;
            }
        }
        // A control byte is at `i`. Instructions well inside both buffers
        // decode in the kernel; the one it stops at, and the last few, decode
        // here, which reports any fault.
        (i, o) = petunia_kernels::blosclz::decode_body(src, dst, i, o);
        ctrl = next(&mut i)?;
    }
    if o == dst.len() { Ok(()) } else { Err(BAD) }
}

/// The longest literal run one control byte holds.
const RUN: usize = 32;

/// The longest distance, near or far.
const FAR: usize = 65535 + NEAR;

/// Compress `src` into one BloscLZ block appended to `out`, with matches of
/// at least `min` bytes, giving up (false) once it would take more than
/// `limit` bytes.
pub(crate) fn encode(src: &[u8], out: &mut Vec<u8>, effort: Effort, min: usize, limit: usize, s: &mut Search) -> bool {
    let n = src.len();
    let start = out.len();
    let mut anchor = 0;
    // The last bytes stay literals, so the block ends with a literal run.
    if n > 12 {
        s.reset(effort, n);
        let stop = n - 12;
        let (mut at, mut misses) = (0usize, 0u32);
        while at < stop {
            let (len, dist) = s.find(src, at, n - 4, min, FAR);
            // A short far match costs more than its literals.
            if len == 0 || (len <= 5 && dist > NEAR) {
                at += s.step(misses);
                misses += 1;
                continue;
            }
            misses = 0;
            // Literals alone past the limit end the block before they are
            // copied.
            if out.len() - start + (at - anchor) > limit {
                return false;
            }
            literals(out, &src[anchor..at]);
            put_match(out, len, dist);
            if out.len() - start > limit {
                return false;
            }
            let end = at + len;
            s.index_match(src, at, end, stop);
            at = end;
            anchor = end;
        }
    }
    if out.len() - start + (n - anchor) > limit {
        return false;
    }
    literals(out, &src[anchor..]);
    // The first control byte's top bits are free; they mark the codec.
    if out.len() > start {
        out[start] |= 1 << 5;
    }
    out.len() - start <= limit
}

/// An estimate of the ratio a block compresses by, from a quick pass over
/// `sample` (its first 4 KiB) that counts the bytes literals and 3-byte
/// matches would take, as the reference BloscLZ encoder makes before
/// encoding a block, from the block's last quarter.
pub(crate) fn probe(sample: &[u8]) -> f64 {
    const HASH_LOG: u32 = 12;
    let limit = sample.len().min(1 << HASH_LOG);
    if limit < 13 {
        return 0.0;
    }
    let (bound, ip_limit) = (limit - 1, limit - 12);
    let read = |at: usize| u32::from_le_bytes(sample[at..at + 4].try_into().unwrap());
    let hash = |v: u32| (v.wrapping_mul(2_654_435_761) >> (32 - HASH_LOG)) as usize;
    let mut table = [0u16; 1 << HASH_LOG];
    // Bytes out so far, starting with a literal run's control byte, and the
    // run's length.
    let (mut out, mut run) = (5i64, 4u32);
    let mut ip = 0usize;
    while ip < ip_limit {
        let anchor = ip;
        let seq = read(ip);
        let h = hash(seq);
        let dist = anchor - usize::from(table[h]);
        table[h] = anchor as u16;
        // One more literal, and a control byte every RUN of them.
        let mut literal = |ip: &mut usize| {
            out += 1;
            *ip = anchor + 1;
            run += 1;
            if run as usize == RUN {
                run = 0;
                out += 1;
            }
        };
        if dist == 0 || dist >= FAR - 1 || read(anchor - dist) != seq {
            literal(&mut ip);
            continue;
        }
        // Past the match, less the reference encoder's shift of 3.
        let end = if dist == 1 { run_end(sample, anchor + 4, bound) } else { match_end(sample, anchor + 4, anchor + 4 - dist, bound) };
        let len = end - 3 - anchor;
        if len < 3 {
            literal(&mut ip);
            continue;
        }
        if run == 0 {
            out -= 1;
        }
        run = 0;
        if len >= 7 {
            out += ((len - 7) / 255 + 1) as i64;
        }
        out += if dist - 1 < NEAR { 2 } else { 4 };
        let at = end - 3;
        table[hash(read(at))] = at as u16;
        ip = at + 2;
        out += 1;
    }
    ip as f64 / out as f64
}

/// Where a run of the byte before `ip` ends, scanning no further than
/// `bound`, as the reference encoder's scan leaves it. That scan counts the
/// run from the byte itself, so it ends one past.
fn run_end(src: &[u8], mut ip: usize, bound: usize) -> usize {
    let x = src[ip - 1];
    let mut r = ip - 1;
    while ip < bound && src[r] == x {
        ip += 1;
        r += 1;
    }
    ip
}

/// One past the first byte where `src[ip..]` and `src[r..]` differ, or
/// `bound`, as the reference encoder's scan leaves it.
fn match_end(src: &[u8], ip: usize, r: usize, bound: usize) -> usize {
    if ip >= bound {
        return ip;
    }
    let m = crate::lz::common(src, r, ip, bound);
    (ip + m + 1).min(bound)
}

/// Literal runs of at most [`RUN`] bytes.
fn literals(out: &mut Vec<u8>, mut lits: &[u8]) {
    while !lits.is_empty() {
        let k = lits.len().min(RUN);
        out.push((k - 1) as u8);
        out.extend_from_slice(&lits[..k]);
        lits = &lits[k..];
    }
}

/// A match of `len` bytes (3 or more) `dist` back.
fn put_match(out: &mut Vec<u8>, len: usize, dist: usize) {
    let l = len - 2;
    let d = dist - 1;
    let (high, far) = if d < NEAR { (d >> 8, None) } else { (31, Some(d - NEAR)) };
    if l < 7 {
        out.push((l << 5 | high) as u8);
    } else {
        out.push((7 << 5 | high) as u8);
        let mut rest = l - 7;
        while rest >= 255 {
            out.push(255);
            rest -= 255;
        }
        out.push(rest as u8);
    }
    match far {
        None => out.push(d as u8),
        Some(f) => out.extend_from_slice(&[255, (f >> 8) as u8, f as u8]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literals_then_a_match_then_literals() {
        // Literal "abc", a match of 6 at distance 3, literal "z".
        let block = [2, b'a', b'b', b'c', 4 << 5, 2, 0, b'z'];
        let mut dst = [0u8; 10];
        decode(&block, &mut dst).unwrap();
        assert_eq!(&dst, b"abcabcabcz");
    }

    #[test]
    fn encoded_blocks_decode_to_their_input() {
        for n in [0usize, 1, 12, 13, 33, 100, 5000, 100_000] {
            // Repeats near and beyond the short distance range.
            let data: Vec<u8> =
                (0..n).map(|k| if (k / 9000).is_multiple_of(2) { ((k / 5) % 11) as u8 } else { (k * 7 % 255) as u8 }).collect();
            for min in [3, 4] {
                let mut block = Vec::new();
                let mut search = Search::default();
                assert!(encode(&data, &mut block, Effort { hash_log: 14, depth: 8, accel: 0, hash5: false }, min, usize::MAX, &mut search));
                let mut back = vec![0u8; n];
                decode(&block, &mut back).unwrap();
                assert_eq!(back, data, "{n} bytes, min {min}");
            }
        }
    }

    #[test]
    fn length_bytes_that_run_to_the_end_are_refused() {
        // A literal run of 3, then a match whose length bytes end the input
        // with no distance byte after them.
        let mut src = vec![0x02, 1, 2, 3, 0xE0];
        src.extend([0xFF; 40]);
        src.push(0x00);
        let mut dst = [0u8; 64];
        assert!(matches!(decode(&src, &mut dst), Err(Error::Truncated(_))));
    }

    #[test]
    fn a_far_distance_with_nothing_after_it_is_cut_short() {
        // A run of 9,000 equal bytes, then a match 8,192 + 1 back, and one
        // literal. The input ends within the match, right after it, or whole.
        let run = [&[0, b'a', 7 << 5][..], &[255; 35], &[65, 0]].concat();
        let block = [&run[..], &[4 << 5 | 31, 255, 0, 1, 0, b'z']].concat();
        let mut out = vec![0; 1 + 9 + 8990 + 6 + 1];
        decode(&block, &mut out).unwrap();
        assert!(out.ends_with(b"aaaaaaz"));
        for cut in 1..=5 {
            let got = decode(&block[..block.len() - cut], &mut out);
            assert!(matches!(got, Err(Error::Truncated(_))), "{cut}: {got:?}");
        }
    }

    #[test]
    fn a_block_that_ends_in_a_match_is_refused() {
        let block = [2, b'a', b'b', b'c', 4 << 5, 2];
        assert!(decode(&block, &mut [0u8; 9]).is_err());
        assert!(decode(&block, &mut [0u8; 3]).is_err());
    }
}
