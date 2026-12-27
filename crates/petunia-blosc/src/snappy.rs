// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Snappy blocks, the raw format without the framing.
//!
//! A block opens with its decoded length as a little-endian base-128 varint.
//! Elements follow, each led by a tag byte whose low two bits name it. A
//! literal (0) holds its length less one in the upper six bits, or for values
//! 60 to 63 in the next one to four bytes, little-endian. A copy holds a
//! length and a distance back, as 4 to 11 bytes within 2047 (1), 1 to 64
//! bytes with a two-byte distance (2), or with a four-byte distance (3).

use crate::Error;
use crate::lz::{Effort, Search, copy_match};

/// Decode the Snappy block `src` into `dst`, which it must fill exactly.
pub(crate) fn decode(src: &[u8], dst: &mut [u8]) -> Result<(), Error> {
    const BAD: Error = Error::Corrupt("Snappy");
    let (len, mut i) = varint(src)?;
    if len != dst.len() as u64 {
        return Err(BAD);
    }
    let mut o = 0usize;
    loop {
        // Elements well inside both buffers decode in the kernel; the one it
        // stops at, and the last few, decode here, which reports any fault.
        (i, o) = petunia_kernels::snappy::decode_body(src, dst, i, o);
        if i >= src.len() {
            break;
        }
        let tag = src[i];
        i += 1;
        let (len, dist) = match tag & 3 {
            0 => {
                let mut lit = usize::from(tag >> 2);
                if lit >= 60 {
                    let n = lit - 59;
                    let bytes = src.get(i..i + n).ok_or(Error::Truncated("Snappy literal length"))?;
                    lit = bytes.iter().rev().fold(0, |acc, &b| acc << 8 | usize::from(b));
                    i += n;
                }
                let lit = lit.saturating_add(1);
                let from = src.get(i..).and_then(|s| s.get(..lit)).ok_or(Error::Truncated("Snappy literal"))?;
                dst.get_mut(o..).and_then(|d| d.get_mut(..lit)).ok_or(BAD)?.copy_from_slice(from);
                i += lit;
                o += lit;
                continue;
            }
            1 => {
                let low = *src.get(i).ok_or(Error::Truncated("Snappy copy"))?;
                i += 1;
                (4 + usize::from((tag >> 2) & 7), usize::from(tag >> 5) << 8 | usize::from(low))
            }
            2 => {
                let b = src.get(i..i + 2).ok_or(Error::Truncated("Snappy copy"))?;
                i += 2;
                (1 + usize::from(tag >> 2), usize::from(u16::from_le_bytes([b[0], b[1]])))
            }
            _ => {
                let b = src.get(i..i + 4).ok_or(Error::Truncated("Snappy copy"))?;
                i += 4;
                let dist = usize::try_from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])).map_err(|_| BAD)?;
                (1 + usize::from(tag >> 2), dist)
            }
        };
        if dist == 0 || dist > o || len > dst.len() - o {
            return Err(BAD);
        }
        copy_match(dst, o, dist, len);
        o += len;
    }
    if o == dst.len() { Ok(()) } else { Err(BAD) }
}

/// Compress `src` into one Snappy block appended to `out`, giving up (false)
/// once it would take more than `limit` bytes.
pub(crate) fn encode(src: &[u8], out: &mut Vec<u8>, effort: Effort, limit: usize, s: &mut Search) -> bool {
    let n = src.len();
    let start = out.len();
    let mut v = n as u64;
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
    let mut anchor = 0;
    if n > 15 {
        s.reset(effort, n);
        let stop = n - 15;
        // Through data that does not match the step grows by a 32nd of the
        // distance skipped so far, as the reference encoder's does.
        let (mut at, mut skip) = (0usize, 32usize);
        while at < stop {
            let (len, dist) = s.find(src, at, n, 4, u32::MAX as usize);
            if len == 0 {
                at += skip >> 5;
                skip += skip >> 5;
                continue;
            }
            skip = 32;
            // Literals alone past the limit end the block before they are
            // copied.
            if out.len() - start + (at - anchor) > limit {
                return false;
            }
            literal(out, &src[anchor..at]);
            copies(out, len, dist);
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
    literal(out, &src[anchor..]);
    out.len() - start <= limit
}

/// One literal element, its length less one in the tag or the bytes after.
fn literal(out: &mut Vec<u8>, lits: &[u8]) {
    if lits.is_empty() {
        return;
    }
    let l = lits.len() - 1;
    if l < 60 {
        out.push((l << 2) as u8);
    } else {
        let bytes = (usize::BITS - l.leading_zeros()).div_ceil(8) as usize;
        out.push(((59 + bytes) << 2) as u8);
        out.extend_from_slice(&(l as u32).to_le_bytes()[..bytes]);
    }
    out.extend_from_slice(lits);
}

/// A match of `len` bytes `dist` back, as copies of at most 64 bytes; none
/// left shorter than 4, which only the short form could hold.
fn copies(out: &mut Vec<u8>, mut len: usize, dist: usize) {
    while len > 0 {
        let k = if len > 64 && len < 68 { 60 } else { len.min(64) };
        if (4..12).contains(&k) && dist < 2048 {
            out.push((((dist >> 8) << 5) | ((k - 4) << 2) | 1) as u8);
            out.push(dist as u8);
        } else if dist < 65536 {
            out.push((((k - 1) << 2) | 2) as u8);
            out.extend_from_slice(&(dist as u16).to_le_bytes());
        } else {
            out.push((((k - 1) << 2) | 3) as u8);
            out.extend_from_slice(&(dist as u32).to_le_bytes());
        }
        len -= k;
    }
}

/// The varint at the start of `src` and the bytes it took. Snappy lengths
/// are at most 32 bits, so five bytes at most.
fn varint(src: &[u8]) -> Result<(u64, usize), Error> {
    let mut v = 0u64;
    for (k, &b) in src.iter().take(5).enumerate() {
        v |= u64::from(b & 0x7F) << (7 * k);
        if b & 0x80 == 0 {
            return Ok((v, k + 1));
        }
    }
    Err(Error::Truncated("Snappy length"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literals_and_each_copy_kind_decode() {
        // 12 bytes: literal "abcd", copy-1 of 4 at 4, copy-2 of 2 at 8, copy-4
        // of 2 at 8.
        let block = [12, 3 << 2, b'a', b'b', b'c', b'd', 0b0000_0001, 4, (1 << 2) | 2, 8, 0, (1 << 2) | 3, 8, 0, 0, 0];
        let mut dst = [0u8; 12];
        decode(&block, &mut dst).unwrap();
        assert_eq!(&dst, b"abcdabcdabcd");
    }

    #[test]
    fn a_long_literal_takes_its_length_from_the_next_bytes() {
        let data: Vec<u8> = (0..300u32).map(|k| k as u8).collect();
        let mut block = vec![0xAC, 0x02, 61 << 2];
        block.extend_from_slice(&299u16.to_le_bytes());
        block.extend_from_slice(&data);
        let mut dst = vec![0u8; 300];
        decode(&block, &mut dst).unwrap();
        assert_eq!(dst, data);
    }

    #[test]
    fn encoded_blocks_decode_to_their_input() {
        for n in [0usize, 1, 15, 16, 100, 5000, 100_000] {
            let data: Vec<u8> = (0..n).map(|k| ((k / 3) % 7) as u8 + if k % 5000 < 70 { 100 } else { 0 }).collect();
            let mut block = Vec::new();
            let mut search = Search::default();
            assert!(encode(&data, &mut block, Effort { hash_log: 14, depth: 1, accel: 0, hash5: false }, usize::MAX, &mut search));
            let mut back = vec![0u8; n];
            decode(&block, &mut back).unwrap();
            assert_eq!(back, data, "{n} bytes");
        }
    }

    #[test]
    fn a_length_other_than_the_output_is_refused() {
        assert!(decode(&[3, 2 << 2, 1, 2, 3], &mut [0u8; 4]).is_err());
        assert!(decode(&[4, 1 << 2, 1, 2, (1 << 2) | 2, 9, 0], &mut [0u8; 4]).is_err());
    }
}
