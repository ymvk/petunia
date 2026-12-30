// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The literals section of a compressed block (RFC 8878 section 3.1.1.3.1).

use crate::Error;
use crate::huffman::{self, Huffman};

/// Zero bytes kept after a block's literals, so a wide literal copy may read
/// past the last one.
pub(crate) const SLACK: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Raw,
    Rle,
    Compressed,
    Treeless,
}

/// Decode the literals section at the start of `src`. Returns a slice holding
/// the literals plus at least [`crate::copy::LITERAL_ROOM`] readable bytes past
/// them (borrowing `src` directly for raw literals when enough trailing bytes
/// exist, or decoding into `lits` otherwise), the literal count, and the bytes
/// the section took.
pub(crate) fn decode<'a>(
    src: &'a [u8],
    block_max: usize,
    huf: &mut Huffman,
    lits: &'a mut Vec<u8>,
) -> Result<(&'a [u8], usize, usize), Error> {
    let &b0 = src.first().ok_or(Error::Truncated("literals section header"))?;
    let kind = match b0 & 3 {
        0 => Kind::Raw,
        1 => Kind::Rle,
        2 => Kind::Compressed,
        _ => Kind::Treeless,
    };
    let format = (b0 >> 2) & 3;
    let byte = |i: usize| src.get(i).copied().map(u32::from).ok_or(Error::Truncated("literals section header"));
    // (header bytes, regenerated size, compressed size, stream count)
    let (head, regen, comp, streams) = match kind {
        Kind::Raw | Kind::Rle => match format {
            0 | 2 => (1, u32::from(b0 >> 3), 0, 1),
            1 => (2, u32::from(b0 >> 4) | (byte(1)? << 4), 0, 1),
            _ => (3, u32::from(b0 >> 4) | (byte(1)? << 4) | (byte(2)? << 12), 0, 1),
        },
        Kind::Compressed | Kind::Treeless => {
            let streams = if format == 0 { 1 } else { 4 };
            match format {
                0 | 1 => {
                    let v = u32::from(b0) | (byte(1)? << 8) | (byte(2)? << 16);
                    (3, (v >> 4) & 0x3FF, (v >> 14) & 0x3FF, streams)
                }
                2 => {
                    let v = u32::from(b0) | (byte(1)? << 8) | (byte(2)? << 16) | (byte(3)? << 24);
                    (4, (v >> 4) & 0x3FFF, v >> 18, streams)
                }
                _ => {
                    let v = u64::from(b0)
                        | (u64::from(byte(1)?) << 8)
                        | (u64::from(byte(2)?) << 16)
                        | (u64::from(byte(3)?) << 24)
                        | (u64::from(byte(4)?) << 32);
                    (5, ((v >> 4) & 0x3_FFFF) as u32, ((v >> 22) & 0x3_FFFF) as u32, streams)
                }
            }
        }
    };
    let regen = regen as usize;
    if regen > block_max {
        return Err(Error::Corrupt("literals larger than the block maximum"));
    }
    let body = &src[head..];
    if kind == Kind::Raw {
        let raw = body.get(..regen).ok_or(Error::Truncated("raw literals"))?;
        if body.len() >= regen + crate::copy::LITERAL_ROOM {
            return Ok((body, regen, head + regen));
        }
        grow(lits, regen + SLACK);
        lits[..regen].copy_from_slice(raw);
        lits[regen..regen + SLACK].fill(0);
        return Ok((&lits[..], regen, head + regen));
    }
    // The buffer keeps its longest length from block to block, so only the
    // slack after this block's literals needs zeros.
    grow(lits, regen + SLACK);
    lits[regen..regen + SLACK].fill(0);
    match kind {
        Kind::Raw => unreachable!(),
        Kind::Rle => {
            let &b = body.first().ok_or(Error::Truncated("RLE literals"))?;
            lits[..regen].fill(b);
            Ok((&lits[..], regen, head + 1))
        }
        Kind::Compressed | Kind::Treeless => {
            let comp = comp as usize;
            let mut data = body.get(..comp).ok_or(Error::Truncated("compressed literals"))?;
            #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar), not(miri)))]
            {
                if data.len() <= 1 << 15 {
                    crate::legs::soon(data);
                }
                crate::legs::soon(&body[(body.len() - 1024.min(body.len()))..]);
            }
            if kind == Kind::Compressed {
                let used = huf.read_tree(data)?;
                data = &data[used..];
            } else if !huf.valid {
                return Err(Error::Corrupt("treeless literals with no earlier tree in the frame"));
            }
            let out = &mut lits[..regen];
            if streams == 1 {
                huffman::decode_1(huf, data, out)?;
            } else {
                let jump = data.get(..6).ok_or(Error::Truncated("literal jump table"))?;
                let size = |i: usize| usize::from(u16::from_le_bytes([jump[2 * i], jump[2 * i + 1]]));
                let (a, b, c) = (size(0), size(1), size(2));
                let rest = &data[6..];
                if a + b + c > rest.len() {
                    return Err(Error::Corrupt("literal jump table past the section"));
                }
                huffman::decode_4(huf, rest, [a, b, c], out)?;
            }
            Ok((&lits[..], regen, head + comp))
        }
    }
}

/// Lengthen the literal buffer to `n` bytes, with no spare capacity: grown by
/// doubling, it could keep twice the longest block's literals for as long as
/// the decoder lives.
fn grow(lits: &mut Vec<u8>, n: usize) {
    if lits.len() < n {
        lits.reserve_exact(n - lits.len());
        lits.resize(n, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_and_rle_headers() {
        let mut huf = Huffman::new();
        let mut lits = Vec::new();
        // Raw, 1-byte header, 3 literals.
        let (buf, n, used) = decode(&[3 << 3, 7, 8, 9, 0xEE], 1000, &mut huf, &mut lits).unwrap();
        assert_eq!((n, used, &buf[..3]), (3, 4, &[7u8, 8, 9][..]));
        // RLE, 2-byte header (format 01), 300 copies of 0x5A: 300 = 12 + (18 << 4).
        let (buf, n, used) = decode(&[197, 18, 0x5A], 1000, &mut huf, &mut lits).unwrap();
        assert_eq!((n, used), (300, 3));
        assert!(buf[..300].iter().all(|&b| b == 0x5A));
        // Over the block maximum.
        assert!(decode(&[3 << 3, 1, 2, 3], 2, &mut huf, &mut lits).is_err());
        // Treeless with no tree yet.
        assert!(decode(&[3, 0, 0, 0, 0], 1000, &mut huf, &mut lits).is_err());
    }
}
