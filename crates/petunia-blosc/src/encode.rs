// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Writing frames.
//!
//! The block size, the split and the header follow the rules every Blosc
//! reader assumes. A block is 32 KiB grown with the level (twice that for the
//! zlib, zstd and LZ4 high-compression codecs), widened for codecs that split,
//! and a multiple of the element width. Blocks split per element byte for
//! every codec but zstd, when the elements are at most 16 bytes wide and a
//! block holds 128 or more. A stream that does not shrink is stored, and a
//! frame that would not is stored whole.

use petunia_kernels::shuffle::{bitshuffle_direct, shuffle};

use crate::lz::{Effort, Search};
use crate::{HEADER, Shuffle, VERSION, blosclz, lz4, snappy};

/// The codec a frame's blocks are compressed with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Compressor {
    /// Blosc's own LZ77 codec.
    BloscLz,
    /// LZ4.
    Lz4,
    /// LZ4 with a deeper search, in the same block format.
    Lz4Hc,
    /// Snappy.
    Snappy,
    /// zlib.
    Zlib,
    /// zstd.
    Zstd,
}

impl Compressor {
    /// The format code stored in the flags.
    fn code(self) -> u8 {
        match self {
            Compressor::BloscLz => 0,
            Compressor::Lz4 | Compressor::Lz4Hc => 1,
            Compressor::Snappy => 2,
            Compressor::Zlib => 3,
            Compressor::Zstd => 4,
        }
    }

    /// The codecs whose blocks start twice as large.
    fn high(self) -> bool {
        matches!(self, Compressor::Lz4Hc | Compressor::Zlib | Compressor::Zstd)
    }
}

/// How [`encode`] writes a frame.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// The block codec.
    pub compressor: Compressor,
    /// 0 (stored) to 9.
    pub level: u8,
    /// The shuffle applied before compressing.
    pub shuffle: Shuffle,
    /// The element width the shuffle uses, in bytes; over 255 counts as 1.
    pub typesize: usize,
    /// A block size to use instead of the chosen one; 0 chooses.
    pub block_size: usize,
}

/// The smallest buffer compressed, and the smallest forced block.
const MIN_BUFFER: usize = 128;

/// The base block size, an L1 cache's worth.
const L1: usize = 32 * 1024;

/// The largest block a frame may hold.
const MAX_BLOCK: usize = crate::MAX_BLOCK;

/// Whether blocks of `block` bytes split per element byte.
fn splits(c: Compressor, typesize: usize, block: usize) -> bool {
    c != Compressor::Zstd && typesize <= 16 && block / typesize >= MIN_BUFFER
}

/// The block size for `len` bytes.
fn block_size(o: &Options, typesize: usize, len: usize) -> usize {
    if len < typesize {
        return 1;
    }
    let level = usize::from(o.level);
    let mut b = len;
    if o.block_size > 0 {
        b = o.block_size.clamp(MIN_BUFFER, MAX_BLOCK);
    } else if len >= L1 {
        b = L1 * if o.compressor.high() { 2 } else { 1 };
        b = match level {
            0 => b / 4,
            1 => b / 2,
            2 => b,
            3 => b * 2,
            4 | 5 => b * 4,
            6..=8 => b * 8,
            _ => b * 8 * if o.compressor.high() { 2 } else { 1 },
        };
    }
    if level > 0 && splits(o.compressor, typesize, b) {
        b = (b.min(1 << 18) * typesize).clamp(1 << 16, 1 << 20);
    }
    b = b.min(len);
    if b > typesize { b / typesize * typesize } else { b }
}

/// Compress one stream of a block into `out`, returning false when the
/// result is no smaller than the stream, or than `budget` bytes, the room the
/// frame has left; the LZ codecs stop as soon as they pass it.
fn stream(o: &Options, src: &[u8], out: &mut Vec<u8>, min_match: usize, budget: usize, search: &mut Search) -> bool {
    let start = out.len();
    let level = u32::from(o.level);
    let limit = budget.min(src.len().saturating_sub(1));
    let fits = match o.compressor {
        // LZ4 hashes five bytes, as the reference encoder does on 64-bit
        // machines, which finds fewer of the short matches that save least.
        Compressor::Lz4 => {
            lz4::encode(src, out, Effort { hash_log: 12, depth: 1, accel: 10 - level, hash5: true }, limit, search)
        }
        Compressor::Lz4Hc => {
            lz4::encode(
                src,
                out,
                Effort { hash_log: 15, depth: 1 << (level - 1).min(8), accel: 1, hash5: false },
                limit,
                search,
            )
        }
        Compressor::BloscLz => {
            // The reference encoder first estimates the ratio from the last
            // quarter of the stream, and stores a stream that falls short of
            // its level's bar; one that compresses less than 4 to 1 takes
            // 3-byte matches.
            const BAR: [f64; 10] = [0.0, 2.0, 1.5, 1.2, 1.2, 1.2, 1.2, 1.15, 1.1, 1.0];
            let ratio = blosclz::probe(&src[src.len() - src.len() / 4..]);
            if ratio < BAR[level as usize] {
                return false;
            }
            let min = if ratio < 4.0 { 3 } else { min_match };
            let hash_log = match level {
                1 => 12,
                2 => 13,
                _ => 14,
            };
            blosclz::encode(src, out, Effort { hash_log, depth: 1, accel: 1, hash5: false }, min, limit, search)
        }
        Compressor::Snappy => {
            // The reference encoder tries a stream only when its worst case,
            // 32 + n + n / 6 bytes, fits in the room left.
            if budget < 32 + src.len() + src.len() / 6 {
                return false;
            }
            snappy::encode(src, out, Effort { hash_log: 14, depth: 1, accel: 1, hash5: false }, limit, search)
        }
        Compressor::Zlib => {
            petunia_codec::deflate::compress_zlib_into(src, o.level, out);
            true
        }
        Compressor::Zstd => {
            // Blosc spreads its nine levels over zstd's: 2l - 1 below 8, near
            // the top for 8, the top for 9.
            let z = match o.level {
                9 => 22,
                8 => 20,
                l => 2 * i32::from(l) - 1,
            };
            petunia_zstd::encode_into(src, z, false, out);
            true
        }
    };
    if fits && out.len() - start <= limit {
        true
    } else {
        out.truncate(start);
        false
    }
}

/// Compress `input` into one frame.
pub fn encode(input: &[u8], o: &Options) -> Vec<u8> {
    let o = Options { level: o.level.min(9), ..*o };
    let n = input.len();
    let typesize = if o.typesize == 0 || o.typesize > 255 { 1 } else { o.typesize };
    let block = block_size(&o, typesize, n).max(1);
    let dont_split = !splits(o.compressor, typesize, block);
    let mut flags = u8::from(dont_split) << 4 | o.compressor.code() << 5;
    flags |= match o.shuffle {
        Shuffle::None => 0,
        Shuffle::Byte => 1,
        Shuffle::Bit => 4,
    };
    let write_header = |out: &mut Vec<u8>, flags: u8, len: usize| {
        out.extend_from_slice(&[VERSION, 1, flags, typesize as u8]);
        for v in [n, block, len] {
            out.extend_from_slice(&(v as u32).to_le_bytes());
        }
    };
    let stored = || {
        let mut out = Vec::with_capacity(n + HEADER);
        write_header(&mut out, flags | 0x2, n + HEADER);
        out.extend_from_slice(input);
        out
    };
    if o.level == 0 || n < MIN_BUFFER {
        return stored();
    }
    let blocks = n.div_ceil(block);
    let mut out = Vec::with_capacity(HEADER + 4 * blocks + n / 2);
    write_header(&mut out, flags, 0);
    out.resize(HEADER + 4 * blocks, 0);
    let needs_staged = (o.shuffle == Shuffle::Byte && typesize > 1) || o.shuffle == Shuffle::Bit;
    let mut staged = if needs_staged { vec![0u8; block] } else { Vec::new() };
    let mut search = Search::default();
    // Short matches pay in BloscLZ only when blocks do not split.
    let min_match = if dont_split { 3 } else { 4 };
    for (j, src) in input.chunks(block).enumerate() {
        let at = out.len() as u32;
        out[HEADER + 4 * j..HEADER + 4 * j + 4].copy_from_slice(&at.to_le_bytes());
        let b = src.len();
        let whole = b / typesize * typesize;
        // A block no shuffle applies to is compressed where it is.
        let data: &[u8] = match o.shuffle {
            Shuffle::Byte if typesize > 1 => {
                let staged = &mut staged[..b];
                shuffle(typesize, &src[..whole], &mut staged[..whole]);
                staged[whole..].copy_from_slice(&src[whole..]);
                staged
            }
            Shuffle::Bit if b >= typesize && (b / typesize).is_multiple_of(8) => {
                let staged = &mut staged[..b];
                bitshuffle_direct(typesize, &src[..whole], &mut staged[..whole]);
                staged[whole..].copy_from_slice(&src[whole..]);
                staged
            }
            _ => src,
        };
        let parts = if !dont_split && b == block { typesize } else { 1 };
        for part in data.chunks(b / parts) {
            let len_at = out.len();
            out.extend_from_slice(&[0; 4]);
            // What the frame may still take and stay smaller than stored.
            let Some(budget) = (n + HEADER).checked_sub(out.len()) else {
                return stored();
            };
            let len = if stream(&o, part, &mut out, min_match, budget, &mut search) {
                out.len() - len_at - 4
            } else if part.len() <= budget {
                out.extend_from_slice(part);
                part.len()
            } else {
                return stored();
            };
            out[len_at..len_at + 4].copy_from_slice(&(len as u32).to_le_bytes());
        }
    }
    let len = out.len() as u32;
    out[12..16].copy_from_slice(&len.to_le_bytes());
    out
}
