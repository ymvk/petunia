// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! LZ4 blocks, the raw block format with no frame around it.
//!
//! A block is a run of sequences. Each starts with a token whose high nibble
//! is the literal count and low nibble the match length less 4, a nibble of 15
//! continuing in bytes that add up until one is below 255. The literals follow,
//! then a two-byte little-endian match distance and any match length bytes.
//! The last sequence holds literals only and ends the input.
//!
//! The kernel decodes a block's sequences while they lie well inside both
//! buffers. The last few, and any the kernel finds faulty, are decoded and
//! checked here.

use crate::Error;
use crate::lz::{Effort, Search, copy_match};

/// Decode the LZ4 block `src` into `dst`, which it must fill exactly.
///
/// Kept out of line, since inlined into the frame walk it ran a quarter
/// slower.
#[inline(never)]
pub(crate) fn decode(src: &[u8], dst: &mut [u8]) -> Result<(), Error> {
    const BAD: Error = Error::Corrupt("LZ4");
    let (mut i, mut o) = petunia_kernels::lz4::decode_body(src, dst);
    loop {
        let token = *src.get(i).ok_or(Error::Truncated("LZ4 block"))?;
        i += 1;
        let mut lit = usize::from(token >> 4);
        if lit == 15 {
            lit = length(src, &mut i)?.saturating_add(lit);
        }
        let from = src.get(i..).and_then(|s| s.get(..lit)).ok_or(Error::Truncated("LZ4 literals"))?;
        dst.get_mut(o..).and_then(|d| d.get_mut(..lit)).ok_or(BAD)?.copy_from_slice(from);
        i += lit;
        o += lit;
        if i + 2 > src.len() {
            return if i == src.len() && o == dst.len() { Ok(()) } else { Err(BAD) };
        }
        let dist = usize::from(u16::from_le_bytes([src[i], src[i + 1]]));
        i += 2;
        let mut len = usize::from(token & 15);
        if len == 15 {
            len = length(src, &mut i)?.saturating_add(len);
        }
        len = len.saturating_add(4);
        if dist == 0 || dist > o || len > dst.len() - o {
            return Err(BAD);
        }
        copy_match(dst, o, dist, len);
        o += len;
    }
}

/// The literals a block ends with, at least.
const LAST_LITERALS: usize = 5;

/// How far before the end the last match may start.
const MATCH_LIMIT: usize = 12;

/// Compress `src` into one LZ4 block appended to `out`, giving up (false)
/// once it would take more than `limit` bytes.
pub(crate) fn encode(src: &[u8], out: &mut Vec<u8>, effort: Effort, limit: usize, s: &mut Search) -> bool {
    let n = src.len();
    let begin = out.len();
    let mut anchor = 0;
    if n > MATCH_LIMIT {
        s.reset(effort, n);
        let stop = n - MATCH_LIMIT;
        let (mut at, mut misses) = (0usize, 0u32);
        while at < stop {
            let (mut len, dist) = s.find(src, at, n - LAST_LITERALS, 4, 65535);
            if len == 0 {
                at += s.step(misses);
                misses += 1;
                continue;
            }
            misses = 0;
            // Extend back over literals that match too.
            let mut start = at;
            while start > anchor && start > dist && src[start - 1] == src[start - 1 - dist] {
                start -= 1;
                len += 1;
            }
            // Literals alone past the limit end the block before they are
            // copied.
            if out.len() - begin + (start - anchor) > limit {
                return false;
            }
            sequence(out, &src[anchor..start], Some((len, dist)));
            if out.len() - begin > limit {
                return false;
            }
            let end = start + len;
            s.index_match(src, at, end, stop);
            at = end;
            anchor = end;
        }
    }
    if out.len() - begin + (n - anchor) > limit {
        return false;
    }
    sequence(out, &src[anchor..], None);
    out.len() - begin <= limit
}

/// One sequence, with its token, literals, and the match when there is one.
fn sequence(out: &mut Vec<u8>, lits: &[u8], m: Option<(usize, usize)>) {
    let lit = lits.len();
    let ml = m.map_or(0, |(len, _)| len - 4);
    out.push((lit.min(15) as u8) << 4 | ml.min(15) as u8);
    if lit >= 15 {
        put_length(out, lit - 15);
    }
    out.extend_from_slice(lits);
    if let Some((_, dist)) = m {
        out.extend_from_slice(&(dist as u16).to_le_bytes());
        if ml >= 15 {
            put_length(out, ml - 15);
        }
    }
}

/// A length's continuation bytes, 255s and then what is left.
fn put_length(out: &mut Vec<u8>, mut n: usize) {
    while n >= 255 {
        out.push(255);
        n -= 255;
    }
    out.push(n as u8);
}

/// The bytes that continue a literal count or match length. Each adds its
/// value, and one below 255 ends it.
#[inline]
fn length(src: &[u8], i: &mut usize) -> Result<usize, Error> {
    let mut n = 0usize;
    loop {
        let b = *src.get(*i).ok_or(Error::Truncated("LZ4 length"))?;
        *i += 1;
        n = n.saturating_add(usize::from(b));
        if b != 255 {
            return Ok(n);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block of one literal run.
    fn literals(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        if data.len() < 15 {
            out.push((data.len() as u8) << 4);
        } else {
            out.push(0xF0);
            let mut rest = data.len() - 15;
            while rest >= 255 {
                out.push(255);
                rest -= 255;
            }
            out.push(rest as u8);
        }
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn literal_runs_of_every_length_decode() {
        for n in 0..600 {
            let data: Vec<u8> = (0..n).map(|k| (k * 7) as u8).collect();
            let mut dst = vec![0u8; n];
            decode(&literals(&data), &mut dst).unwrap();
            assert_eq!(dst, data, "{n} literals");
        }
    }

    #[test]
    fn a_match_repeats_and_runs_into_the_last_literals() {
        // "abcd" then a match of 20 at distance 4, then five literals.
        let mut block = vec![0x4F, b'a', b'b', b'c', b'd', 4, 0, 1];
        block.extend_from_slice(&literals(b"vwxyz"));
        let mut dst = vec![0u8; 4 + 20 + 5];
        decode(&block, &mut dst).unwrap();
        assert_eq!(&dst[..24], b"abcdabcdabcdabcdabcdabcd");
        assert_eq!(&dst[24..], b"vwxyz");
    }

    #[test]
    fn encoded_blocks_decode_to_their_input() {
        for n in [0usize, 1, 12, 13, 20, 100, 5000, 70_000] {
            let data: Vec<u8> = (0..n).map(|k| (((k / 7) % 13) as u8 * 19) ^ (k % 3) as u8).collect();
            for effort in [Effort { hash_log: 12, depth: 1, accel: 5, hash5: false }, Effort { hash_log: 15, depth: 64, accel: 0, hash5: false }] {
                let mut block = Vec::new();
                let mut search = Search::default();
                assert!(encode(&data, &mut block, effort, usize::MAX, &mut search));
                let mut back = vec![0u8; n];
                decode(&block, &mut back).unwrap();
                assert_eq!(back, data, "{n} bytes, {effort:?}");
                assert!(n < 1000 || block.len() < n / 2, "{n} bytes took {}", block.len());
            }
        }
    }

    #[test]
    fn malformed_blocks_are_refused() {
        let mut dst = [0u8; 8];
        // Distance 0, distance past the start, a short output, and a cut input.
        for block in [&[0x10, b'a', 0, 0, 0x50, 1, 2, 3, 4, 5][..], &[0x10, b'a', 9, 0], &[0x80, 1, 2], &[0x40, 1]] {
            assert!(decode(block, &mut dst).is_err(), "{block:?}");
        }
    }
}
