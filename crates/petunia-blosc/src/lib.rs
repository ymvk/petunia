// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Blosc frames, as Zarr stores chunks under the `blosc` codec.
//!
//! A frame is a 16-byte header, a table of block starts and the blocks. The
//! header holds the frame format version (2), the block codec's version (1), a
//! flags byte, the element width in bytes, and three little-endian 32-bit
//! sizes. They are the decoded bytes, the block size, and the frame's own
//! length. The flags say how the blocks were prepared.
//!
//! | bits | meaning |
//! |------|---------|
//! | 0 | byte shuffle |
//! | 1 | stored, the decoded bytes following the header as they are |
//! | 2 | bit shuffle |
//! | 4 | blocks are not split |
//! | 5-7 | block codec, BloscLZ (0), LZ4 (1), Snappy (2), zlib (3) or zstd (4) |
//!
//! Every block decodes to the block size, the last one to what is left, and
//! its start in the frame is a 32-bit entry of the table after the header. A
//! block holds one compressed stream or, split, one per byte of the element
//! width, each led by its 32-bit compressed length. A length equal to the
//! stream's decoded size means the stream is stored as it is. A block is split
//! when the flags allow it, its elements are at most 16 bytes wide, it holds at
//! least 128 elements, and it is not the shorter last block.
//!
//! A shuffle applies block by block, to the block's whole elements; the bytes
//! after the last one stay in place. A bit shuffle needs whole groups of eight
//! elements, and a block without them is stored unshuffled
//! ([`petunia_kernels::shuffle`] has both). The sequences of an LZ4 block,
//! and the instructions of a BloscLZ block and elements of a Snappy one,
//! decode in [`petunia_kernels::lz4`], [`petunia_kernels::blosclz`] and
//! [`petunia_kernels::snappy`] while they lie well inside both buffers; the
//! last few, and any of the others a kernel stops at, are decoded and
//! checked here.
//!
//! [`decode_into`] decodes a frame into a slice and [`decode_to_vec`] into a
//! new vector; [`decode_range`] decodes only the blocks a byte range of the
//! decoded value covers. Blocks that need staging, a shuffle or a partial
//! copy, go through buffers kept per thread, so a decode allocates nothing
//! beyond what it returns. [`encode`] writes a frame with the [`Options`]
//! given.

#![deny(unsafe_code)]
#![warn(missing_docs)]

mod blosclz;
mod encode;
mod error;
mod lz;
mod lz4;
mod snappy;

use std::cell::RefCell;
use std::sync::{Mutex, PoisonError};

pub use encode::{Compressor, Options, encode};
pub use error::Error;
use petunia_kernels::pool;
use petunia_kernels::shuffle::{bitunshuffle_direct, unshuffle};

/// The header's length, and the offset of the block table.
const HEADER: usize = 16;

/// The frame format version every frame carries.
const VERSION: u8 = 2;

/// The largest block a frame may declare. Three blocks' worth of staging and
/// a table of 255 split lengths have to fit a signed 32-bit size.
const MAX_BLOCK: usize = (i32::MAX as usize - 255 * 4) / 3;

/// A frame's block codec, from bits 5 to 7 of its flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Codec {
    /// Blosc's own LZ77 codec.
    BloscLz,
    /// LZ4 blocks, as both LZ4 and its high-compression mode write them.
    Lz4,
    /// Snappy blocks.
    Snappy,
    /// zlib streams.
    Zlib,
    /// zstd frames.
    Zstd,
}

impl Codec {
    /// The codec numbered `code` in the flags, and the version every codec has.
    fn of(code: u8, version: u8) -> Result<Codec, Error> {
        let codec = match code {
            0 => Codec::BloscLz,
            1 => Codec::Lz4,
            2 => Codec::Snappy,
            3 => Codec::Zlib,
            4 => Codec::Zstd,
            _ => return Err(Error::Codec { code, version }),
        };
        if version == 1 { Ok(codec) } else { Err(Error::Codec { code, version }) }
    }
}

/// How a frame's blocks were shuffled before compressing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shuffle {
    /// Not at all.
    None,
    /// Byte by byte of the element width.
    Byte,
    /// Bit by bit.
    Bit,
}

/// A frame header, checked against itself and the frame's length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Header {
    /// The element width the shuffles use, in bytes.
    pub typesize: usize,
    /// The bytes the frame decodes to.
    pub decoded_len: usize,
    /// The decoded bytes per block, all but the last.
    pub block_size: usize,
    /// The frame's own length; bytes after it are not the frame's.
    pub frame_len: usize,
    /// The shuffle the blocks undo.
    pub shuffle: Shuffle,
    /// The block codec, `None` for a stored frame.
    pub codec: Option<Codec>,
    /// The flags byte as stored.
    flags: u8,
}

impl Header {
    /// The number of blocks.
    fn blocks(&self) -> usize {
        self.decoded_len.div_ceil(self.block_size)
    }

    /// Whether the decoded bytes follow the header as they are.
    pub fn is_stored(&self) -> bool {
        self.flags & 0x2 != 0
    }
}

/// The header of `frame`, checked.
///
/// # Errors
///
/// [`Error::Truncated`] for a frame shorter than its header or than its
/// declared length, [`Error::Version`] and [`Error::Codec`] for versions and
/// codecs other than the format's, and [`Error::Header`] for sizes that do not
/// fit together.
pub fn header(frame: &[u8]) -> Result<Header, Error> {
    let head: &[u8; HEADER] = frame.get(..HEADER).ok_or(Error::Truncated("header"))?.try_into().unwrap();
    if head[0] != VERSION {
        return Err(Error::Version(head[0]));
    }
    let size = |at: usize, what| {
        let v = u32::from_le_bytes(head[at..at + 4].try_into().unwrap());
        i32::try_from(v).map(|v| v as usize).map_err(|_| Error::Header(what))
    };
    let (flags, typesize) = (head[2], usize::from(head[3]));
    let (decoded_len, block_size, frame_len) =
        (size(4, "decoded size")?, size(8, "block size")?, size(12, "frame length")?);
    if flags & 0x08 != 0 {
        return Err(Error::Header("reserved flag set"));
    }
    if frame_len > frame.len() {
        return Err(Error::Truncated("frame"));
    }
    let shuffle = match (flags & 1 != 0, flags & 4 != 0) {
        (true, _) => Shuffle::Byte,
        (false, true) => Shuffle::Bit,
        _ => Shuffle::None,
    };
    let mut h = Header { typesize, decoded_len, block_size, frame_len, shuffle, codec: None, flags };
    if decoded_len == 0 {
        return Ok(h);
    }
    if typesize == 0 || block_size == 0 || block_size > decoded_len || block_size > MAX_BLOCK {
        return Err(Error::Header("block size"));
    }
    if h.is_stored() {
        if frame_len != decoded_len + HEADER {
            return Err(Error::Header("stored frame length"));
        }
    } else {
        h.codec = Some(Codec::of(flags >> 5, head[1])?);
        if h.blocks() > frame_len.saturating_sub(HEADER) / 4 {
            return Err(Error::Header("block table"));
        }
    }
    Ok(h)
}

/// Decode `frame` into the start of `out` and return the bytes written, its
/// decoded length.
///
/// # Errors
///
/// [`Error::TargetTooSmall`] when `out` is shorter than the decoded length,
/// and the errors of [`header`] and of the blocks.
pub fn decode_into(frame: &[u8], out: &mut [u8]) -> Result<usize, Error> {
    let h = header(frame)?;
    // A frame of nothing has no blocks, and may give no block size.
    if h.decoded_len == 0 {
        return Ok(0);
    }
    let out = out.get_mut(..h.decoded_len).ok_or(Error::TargetTooSmall { needed: h.decoded_len })?;
    let frame = &frame[..h.frame_len];
    with_scratch(|s| {
        for (j, block) in out.chunks_mut(h.block_size).enumerate() {
            decode_block(&h, frame, j, block, s)?;
        }
        Ok(())
    })?;
    Ok(h.decoded_len)
}

/// [`decode_into`] with the frame's blocks shared between up to `budget`
/// threads, the caller among them. A frame is a run of blocks that decode
/// apart, each into its own stretch of `out`.
///
/// The frame goes to one thread for every two blocks, since a thread that is
/// called arrives while the caller is on its first. A walk of chunks of two
/// 128 KiB blocks took 1.09 to 1.13 times as long with a second thread called
/// to each, and a walk of chunks of eight took 0.72 times as long on two
/// threads either way. A frame stored as it was, with no codec, stays on the
/// caller whatever its blocks, which are then copies that memory bounds.
///
/// # Errors
///
/// As [`decode_into`].
pub fn decode_into_split(frame: &[u8], out: &mut [u8], budget: usize) -> Result<usize, Error> {
    let h = header(frame)?;
    // A frame of nothing has no block size to count blocks by.
    let blocks = if h.block_size == 0 { 0 } else { h.blocks() };
    let budget = budget.min(blocks / 2);
    if budget <= 1 || h.is_stored() {
        return decode_into(frame, out);
    }
    let out = out.get_mut(..h.decoded_len).ok_or(Error::TargetTooSmall { needed: h.decoded_len })?;
    let frame = &frame[..h.frame_len];
    let failed: Mutex<Option<Error>> = Mutex::new(None);
    pool::for_range_into(out, 0, h.block_size, pool::Grain::ONE, budget, |blocks, part| {
        let done = with_scratch(|s| {
            for (k, block) in part.chunks_mut(h.block_size).enumerate() {
                decode_block(&h, frame, blocks.start + k, block, s)?;
            }
            Ok(())
        });
        if let Err(e) = done {
            failed.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(e);
        }
    });
    match failed.into_inner().unwrap_or_else(PoisonError::into_inner) {
        Some(e) => Err(e),
        None => Ok(h.decoded_len),
    }
}

/// Decode `frame` into a new vector of its decoded length.
///
/// # Errors
///
/// [`Error::LimitExceeded`] for a frame that decodes to more than `limit`
/// bytes, and the errors of [`decode_into`].
pub fn decode_to_vec(frame: &[u8], limit: usize) -> Result<Vec<u8>, Error> {
    let h = header(frame)?;
    if h.decoded_len > limit {
        return Err(Error::LimitExceeded { needed: h.decoded_len, limit });
    }
    let mut out = petunia_kernels::mem::zeroed(h.decoded_len);
    let frame = &frame[..h.frame_len];
    with_scratch(|s| {
        for (j, dst) in out.chunks_mut(h.block_size.max(1)).enumerate() {
            decode_block(&h, frame, j, dst, s)?;
        }
        Ok(())
    })?;
    Ok(out)
}

/// Decode bytes `start .. start + out.len()` of what `frame` decodes to into
/// `out`, decoding only the blocks they lie in.
///
/// # Errors
///
/// [`Error::Header`] for a range past the decoded length, and the errors of
/// [`header`] and of the blocks.
pub fn decode_range(frame: &[u8], start: usize, out: &mut [u8]) -> Result<(), Error> {
    let h = header(frame)?;
    let end = start.checked_add(out.len()).filter(|&e| e <= h.decoded_len).ok_or(Error::Header("range past the end"))?;
    if out.is_empty() {
        return Ok(());
    }
    let frame = &frame[..h.frame_len];
    let bs = h.block_size;
    with_scratch(|s| {
        for j in start / bs..end.div_ceil(bs) {
            let (lo, hi) = (j * bs, ((j + 1) * bs).min(h.decoded_len));
            let (from, to) = (start.max(lo), end.min(hi));
            let dst = &mut out[from - start..to - start];
            if (from, to) == (lo, hi) {
                decode_block(&h, frame, j, dst, s)?;
            } else {
                let mut whole = std::mem::take(&mut s.whole);
                let len = hi - lo;
                if whole.len() < len {
                    whole.resize(len, 0);
                }
                let r = decode_block(&h, frame, j, &mut whole[..len], s);
                dst.copy_from_slice(&whole[from - lo..to - lo]);
                s.whole = whole;
                r?;
            }
        }
        Ok(())
    })
}

/// The buffers a decode stages blocks in, kept per thread.
#[derive(Default)]
struct Scratch {
    /// A block as its streams decode, before the unshuffle.
    block: Vec<u8>,
    /// A whole block of which a ranged decode wants part.
    whole: Vec<u8>,
    /// zstd tables, reused from block to block, made at the first zstd block.
    zstd: Option<petunia_zstd::Decoder>,
}

/// The most bytes of each buffer of [`Scratch`] a thread keeps for its next
/// frame. A block is larger only where a writer asked for that.
const SCRATCH_KEPT: usize = 16 << 20;

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// Run `f` with this thread's scratch buffers, dropping one it leaves larger
/// than [`SCRATCH_KEPT`].
fn with_scratch<R>(f: impl FnOnce(&mut Scratch) -> R) -> R {
    SCRATCH.with(|s| {
        let s = &mut *s.borrow_mut();
        let r = f(s);
        for buffer in [&mut s.block, &mut s.whole] {
            if buffer.capacity() > SCRATCH_KEPT {
                *buffer = Vec::new();
            }
        }
        r
    })
}

/// Decode block `j` of `frame` into `out`, the block's decoded bytes.
fn decode_block(h: &Header, frame: &[u8], j: usize, out: &mut [u8], s: &mut Scratch) -> Result<(), Error> {
    let bsize = out.len();
    if h.is_stored() {
        out.copy_from_slice(&frame[HEADER + j * h.block_size..][..bsize]);
        return Ok(());
    }
    let codec = h.codec.ok_or(Error::Header("block codec"))?;
    let t = h.typesize;
    let byte = h.shuffle == Shuffle::Byte && t > 1;
    let bit = h.shuffle == Shuffle::Bit && bsize >= t && (bsize / t).is_multiple_of(8);
    let split = h.flags & 0x10 == 0 && t <= 16 && bsize / t >= 128 && bsize == h.block_size;
    let streams = if split { t } else { 1 };
    if !bsize.is_multiple_of(streams) {
        return Err(Error::Header("split block of partial elements"));
    }
    let len = bsize / streams;
    let Scratch { block, zstd, .. } = s;
    let staged: &mut [u8] = if byte || bit {
        if block.len() < bsize {
            block.resize(bsize, 0);
        }
        &mut block[..bsize]
    } else {
        out
    };
    let mut at = read_u32(frame, HEADER + 4 * j, "block table")?;
    for dst in staged.chunks_exact_mut(len) {
        let n = read_u32(frame, at, "stream length")?;
        at += 4;
        let src = frame.get(at..at + n).ok_or(Error::Truncated("stream"))?;
        if n == len {
            dst.copy_from_slice(src);
        } else {
            inner(codec, src, dst, zstd)?;
        }
        at += n;
    }
    if byte {
        let whole = bsize / t * t;
        unshuffle(t, &block[..whole], &mut out[..whole]);
        out[whole..].copy_from_slice(&block[whole..bsize]);
    } else if bit {
        let whole = bsize / t * t;
        bitunshuffle_direct(t, &block[..whole], &mut out[..whole]);
        out[whole..].copy_from_slice(&block[whole..bsize]);
    }
    Ok(())
}

/// A 32-bit little-endian size or offset at `at`.
fn read_u32(frame: &[u8], at: usize, what: &'static str) -> Result<usize, Error> {
    let b = frame.get(at..at + 4).ok_or(Error::Truncated(what))?;
    let v = u32::from_le_bytes(b.try_into().unwrap());
    i32::try_from(v).map(|v| v as usize).map_err(|_| Error::Header(what))
}

/// Decode one compressed stream into `dst`, which it must fill exactly.
fn inner(codec: Codec, src: &[u8], dst: &mut [u8], zstd: &mut Option<petunia_zstd::Decoder>) -> Result<(), Error> {
    let short = |codec, n, of| Error::Stream { codec, reason: format!("the stream holds {n} bytes of {of}") };
    match codec {
        Codec::BloscLz => blosclz::decode(src, dst),
        Codec::Lz4 => lz4::decode(src, dst),
        Codec::Snappy => snappy::decode(src, dst),
        Codec::Zlib => match petunia_codec::deflate::inflate_zlib_into(src, dst) {
            Ok(n) if n == dst.len() => Ok(()),
            Ok(n) => Err(short("zlib", n, dst.len())),
            Err(e) => Err(Error::Stream { codec: "zlib", reason: e.to_string() }),
        },
        Codec::Zstd => {
            let zstd = zstd.get_or_insert_with(petunia_zstd::Decoder::new);
            // A stream may hold several frames back to back.
            let (mut input, mut written) = (src, 0);
            while !input.is_empty() {
                let d = zstd
                    .decode_frame(input, &mut dst[written..])
                    .map_err(|e| Error::Stream { codec: "zstd", reason: e.to_string() })?;
                input = &input[d.consumed..];
                written += d.written;
            }
            if written == dst.len() { Ok(()) } else { Err(short("zstd", written, dst.len())) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame of `blocks` built by hand, each block one stored stream.
    fn frame(flags: u8, typesize: u8, block_size: usize, data: &[u8]) -> Vec<u8> {
        let blocks: Vec<&[u8]> = data.chunks(block_size).collect();
        let mut out = vec![VERSION, 1, flags, typesize];
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(block_size as u32).to_le_bytes());
        out.extend_from_slice(&[0; 4]);
        let mut at = HEADER + 4 * blocks.len();
        for b in &blocks {
            out.extend_from_slice(&(at as u32).to_le_bytes());
            at += 4 + b.len();
        }
        for b in &blocks {
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(b);
        }
        let len = out.len() as u32;
        out[12..16].copy_from_slice(&len.to_le_bytes());
        out
    }

    #[test]
    fn blocks_shared_between_threads_decode_as_on_one() {
        let data: Vec<u8> = (0..300_000u32).map(|k| ((k / 7) ^ (k * 31 % 251)) as u8).collect();
        for (compressor, shuffle, typesize, block_size) in [
            (Compressor::Lz4, Shuffle::Byte, 2, 4096),
            (Compressor::Lz4, Shuffle::None, 1, 65_536),
            (Compressor::Zstd, Shuffle::Bit, 4, 10_000),
            (Compressor::BloscLz, Shuffle::Byte, 1, 0),
        ] {
            let frame = encode(&data, &Options { compressor, level: 5, shuffle, typesize, block_size });
            let mut one = vec![0u8; data.len()];
            assert_eq!(decode_into(&frame, &mut one), Ok(data.len()));
            assert_eq!(one, data);
            for budget in [2, 3, 8] {
                let mut split = vec![0xAAu8; data.len() + 5];
                assert_eq!(decode_into_split(&frame, &mut split, budget), Ok(data.len()));
                assert!(split[..data.len()] == data[..], "{compressor:?} on {budget} threads");
                assert!(split[data.len()..].iter().all(|&b| b == 0xAA), "nothing written past the frame");
            }
            // A frame cut short fails the same way on any number of threads.
            let cut = &frame[..frame.len() - 9];
            let mut head = frame[..16].to_vec();
            head.extend_from_slice(&cut[16..]);
            assert!(decode_into_split(&head, &mut one, 4).is_err());
        }
        // An empty frame decodes to nothing on any number of threads.
        let empty = encode(&[], &Options { compressor: Compressor::Lz4, level: 5, shuffle: Shuffle::None, typesize: 1, block_size: 0 });
        assert_eq!(decode_into_split(&empty, &mut [], 8), Ok(0));
    }

    #[test]
    fn an_empty_frame_with_no_block_size_decodes_to_nothing() {
        // 16 header bytes: nothing decoded, a block size of zero.
        let mut frame = vec![VERSION, 1, 0, 1];
        frame.extend_from_slice(&0u32.to_le_bytes());
        frame.extend_from_slice(&0u32.to_le_bytes());
        frame.extend_from_slice(&(HEADER as u32).to_le_bytes());
        assert_eq!(decode_into(&frame, &mut []), Ok(0));
        assert_eq!(decode_into_split(&frame, &mut [0u8; 4], 8), Ok(0));
        assert_eq!(decode_to_vec(&frame, 1 << 20), Ok(Vec::new()));
        assert_eq!(decode_range(&frame, 0, &mut []), Ok(()));
    }

    #[test]
    fn stored_streams_unshuffle_block_by_block() {
        // 2-byte elements, byte-shuffled per block, LZ4 code but every
        // stream stored; unsplit (flag 0x10).
        let data: Vec<u8> = (0..1000u32).map(|k| (k * 31 % 251) as u8).collect();
        let mut shuffled = Vec::new();
        for b in data.chunks(256) {
            let whole = b.len() / 2 * 2;
            let mut p = vec![0u8; whole];
            petunia_kernels::shuffle::shuffle(2, &b[..whole], &mut p);
            shuffled.extend_from_slice(&p);
            shuffled.extend_from_slice(&b[whole..]);
        }
        let f = frame(0x10 | (1 << 5) | 1, 2, 256, &shuffled);
        assert_eq!(decode_to_vec(&f, usize::MAX).unwrap(), data);
        let mut part = vec![0u8; 300];
        decode_range(&f, 250, &mut part).unwrap();
        assert_eq!(part, data[250..550]);
    }

    #[test]
    fn a_stored_frame_is_its_bytes() {
        let data: Vec<u8> = (0..100).collect();
        let mut f = vec![VERSION, 1, 0x2, 1];
        for v in [100u32, 100, 116] {
            f.extend_from_slice(&v.to_le_bytes());
        }
        f.extend_from_slice(&data);
        assert_eq!(decode_to_vec(&f, 100).unwrap(), data);
        assert!(matches!(decode_to_vec(&f, 99), Err(Error::LimitExceeded { .. })));
    }

    /// A thread keeps its buffers for the next frame while they are small, and
    /// nothing of a block larger than that.
    #[test]
    fn a_large_block_leaves_no_buffer_behind() {
        let kept = || SCRATCH.with(|s| (s.borrow().block.capacity(), s.borrow().whole.capacity()));
        let decode = |block_size: usize| {
            let data: Vec<u8> = (0..2 * block_size).map(|k| (k / 9) as u8).collect();
            let frame = encode(&data, &Options { compressor: Compressor::Zstd, level: 1, shuffle: Shuffle::Byte, typesize: 2, block_size });
            assert_eq!(header(&frame).unwrap().block_size, block_size);
            let mut out = vec![0; block_size];
            decode_range(&frame, 6, &mut out).unwrap();
            assert!(out[..] == data[6..6 + block_size]);
        };
        decode(64 << 10);
        assert!(kept().0 >= 64 << 10 && kept().1 >= 64 << 10, "kept {:?}", kept());
        decode(SCRATCH_KEPT + 2);
        assert_eq!(kept(), (0, 0));
    }

    /// A frame of one block, `data` as the one stream `stream` of `codec`.
    fn frame_of(codec: u8, stream: &[u8], decoded: u32) -> Vec<u8> {
        let mut f = vec![VERSION, 1, codec << 5 | 0x10, 1];
        for v in [decoded, decoded, (HEADER + 8 + stream.len()) as u32, HEADER as u32 + 4, stream.len() as u32] {
            f.extend_from_slice(&v.to_le_bytes());
        }
        f.extend_from_slice(stream);
        f
    }

    /// What is wrong with a zlib or zstd stream reaches the error's text.
    #[test]
    fn a_damaged_stream_says_what_is_wrong_with_it() {
        let data = [5u8; 400];
        let zlib = petunia_codec::deflate::compress_zlib(&data, 6);
        let zstd = petunia_zstd::encode(&data, 1, false);
        assert_eq!(decode_to_vec(&frame_of(3, &zlib, 400), 400).unwrap(), data);
        assert_eq!(decode_to_vec(&frame_of(4, &zstd, 400), 400).unwrap(), data);
        let says = |codec, stream: &[u8], decoded, what: &str| {
            let e = decode_to_vec(&frame_of(codec, stream, decoded), 1000).unwrap_err().to_string();
            assert!(e.contains(what), "{e}");
        };
        let mut bad = zlib.clone();
        *bad.last_mut().unwrap() ^= 1;
        says(3, &bad, 400, "corrupt zlib block (");
        says(3, &bad, 400, "the checksum does not match");
        says(3, &zlib, 401, "the stream holds 400 bytes of 401");
        says(3, &zlib, 399, "more than 399 bytes");
        let mut bad = zstd.clone();
        bad[0] ^= 1;
        says(4, &bad, 400, "corrupt zstd block (");
        says(4, &bad, 400, "bad frame magic");
        says(4, &zstd, 401, "the stream holds 400 bytes of 401");
        says(4, &zstd, 399, "too small");
    }

    #[test]
    fn bad_headers_are_refused() {
        let good = frame(0x10 | (1 << 5), 1, 64, &[7; 100]);
        assert!(header(&good).is_ok());
        for (at, v) in [(0, 3), (1, 2), (2, 0x18 | (1 << 5)), (2, 0x10 | (7 << 5)), (8, 0), (8, 200)] {
            let mut f = good.clone();
            f[at] = v;
            assert!(header(&f).is_err(), "byte {at} = {v}");
        }
        assert!(header(&good[..good.len() - 1]).is_err());
    }
}
