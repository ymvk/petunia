// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A pure-Rust Zstandard decoder and encoder for whole frames, after RFC 8878.
//!
//! The decoder takes a frame that is in memory and writes its content to one
//! flat output, as container formats store zstd (one frame per tile or
//! subblock, with the decoded size known). Every byte a frame has produced
//! stays addressable in that output, so a match reads its source from the
//! output itself and no window buffer is kept.
//!
//! [`Decoder::decode_frame`] decodes one frame into a slice and
//! [`Decoder::decode_frame_to_vec`] appends one to a vector, sized from the
//! frame's declared content size when it has one. [`decode_all`] and
//! [`decode_to_vec`] walk several frames and step over skippable frames.
//! [`header`] parses a frame header without decoding.
//!
//! # Coverage
//!
//! Everything a frame without a dictionary can hold. That covers raw, RLE and
//! compressed blocks; raw, RLE, Huffman and treeless literals in one or four
//! streams; FSE sequence tables in predefined, RLE, compressed and repeat
//! modes; and repeat offsets. A frame that names a dictionary is refused with
//! [`Error::DictionaryUnsupported`]. A frame with a content checksum is hashed as
//! it decodes, and refused with [`Error::ChecksumMismatch`] when the two differ.
//!
//! # Encoding
//!
//! [`encode`] compresses a buffer into one frame at a level from [`LEVELS`],
//! as the format's reference encoder numbers them; the level sets how far the
//! match search goes. Literals are Huffman-coded and the sequence codes take,
//! table by table, the predefined distribution, one repeated code, or a
//! distribution of their own, whichever is smallest.
//!
//! # Limits
//!
//! The output a caller passes bounds the memory a frame can claim. A frame
//! declaring more content than the output holds, or than the limit given to
//! [`Decoder::decode_frame_to_vec`], is refused before anything is written,
//! and the window size a frame declares allocates nothing.

#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

mod bits;
mod close;
mod copy;
mod encode;
mod error;
mod frame;
mod fse;
mod huffman;
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
mod kernel;
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar), not(miri)))]
#[path = "kernel_a64.rs"]
mod kernel;
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
mod lanes;
mod literals;
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar), not(miri)))]
mod legs;
mod relay;
mod sequences;
mod spare;
mod tables;
mod xxh64;

pub use encode::{LEVELS, encode, encode_into};
pub use error::Error;
pub use frame::{FrameHeader, Header, header};

use copy::Output;
use huffman::Huffman;
use sequences::Sequences;
use xxh64::Hasher;

/// What decoding one frame consumed and produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Decoded {
    /// Input bytes the frame took, header, blocks and checksum included.
    pub consumed: usize,
    /// Output bytes the frame produced.
    pub written: usize,
}

/// A reusable decoder holding the tables and the literal buffer one frame
/// needs, so a caller that decodes many frames allocates them once.
pub struct Decoder {
    huf: Huffman,
    seq: Sequences,
    lits: Vec<u8>,
    /// The content checksum of the last frame decoded, when it had one.
    checksum: Option<u32>,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    /// A decoder with empty tables.
    pub fn new() -> Self {
        Decoder { huf: Huffman::new(), seq: Sequences::new(), lits: Vec::new(), checksum: None }
    }

    /// The content checksum of the last frame decoded, when it had one. The
    /// decode has checked it.
    pub fn stored_checksum(&self) -> Option<u32> {
        self.checksum
    }

    /// Decode the frame at the start of `input` into the start of `out`.
    ///
    /// Bytes after the frame in `input` are left alone. A skippable frame
    /// decodes to nothing. When the frame declares its content size, `out`
    /// past that size is left alone; without one, up to 63 bytes of `out` past
    /// the content may be overwritten, since copies move whole words.
    ///
    /// # Errors
    ///
    /// [`Error::TargetTooSmall`] when `out` cannot hold the frame (checked
    /// before any write when the frame declares its size), and the other
    /// [`Error`] variants for malformed or unsupported frames.
    pub fn decode_frame(&mut self, input: &[u8], out: &mut [u8]) -> Result<Decoded, Error> {
        let h = match header(input)? {
            Header::Skippable { len } => return skip(input, len),
            Header::Frame(h) => h,
        };
        self.start(&h)?;
        let out = match h.content_size {
            Some(n) if n > out.len() as u64 => return Err(Error::TargetTooSmall),
            Some(n) => &mut out[..n as usize],
            None => out,
        };
        spare::decode_slice(self, &h, input, out)
    }

    /// Decode the frame at the start of `input`, appending its content to
    /// `out`, and return the input bytes it took.
    ///
    /// A frame that declares its content size is decoded straight into a
    /// region of exactly that size, so a caller that reserved it sees no
    /// reallocation. A frame without one grows `out` a block at a time. At
    /// most `limit` bytes are appended, and `out` is left as it was on error.
    ///
    /// # Errors
    ///
    /// [`Error::LimitExceeded`] when the frame declares, or decodes to, more
    /// than `limit` bytes, and the other [`Error`] variants for malformed or
    /// unsupported frames.
    pub fn decode_frame_to_vec(&mut self, input: &[u8], out: &mut Vec<u8>, limit: usize) -> Result<usize, Error> {
        let h = match header(input)? {
            Header::Skippable { len } => return skip(input, len).map(|d| d.consumed),
            Header::Frame(h) => h,
        };
        self.start(&h)?;
        let start = out.len();
        let result = match h.content_size {
            Some(n) => {
                if n > limit as u64 {
                    return Err(Error::LimitExceeded { needed: n, limit });
                }
                // A claim this far past the input is held to the blocks before
                // memory is set aside for it. Blank tiles reach it too, and
                // finding their block headers takes far less than filling them.
                if n / 128 > input.len() as u64 && n > most(&h, input)? {
                    return Err(Error::Corrupt("content size larger than the blocks can hold"));
                }
                spare::decode_declared(self, &h, input, out, n as usize)
            }
            None => self.frame_growing(&h, input, out, start, limit),
        };
        if result.is_err() {
            out.truncate(start);
        }
        result
    }

    /// Check what the frame needs and forget the previous frame's state.
    fn start(&mut self, h: &FrameHeader) -> Result<(), Error> {
        if let Some(id) = h.dictionary_id {
            return Err(Error::DictionaryUnsupported(id));
        }
        self.huf.valid = false;
        self.seq.reset();
        self.checksum = None;
        Ok(())
    }

    /// The blocks and checksum of a frame into `out`, which is exactly the
    /// declared content size when the frame has one.
    pub(crate) fn frame_into<T: Copy>(&mut self, h: &FrameHeader, input: &[u8], out: &mut [T]) -> Result<Decoded, Error>
    where
        [T]: Output,
    {
        let mut ip = h.len;
        let mut pos = 0;
        let mut hash = h.has_checksum.then(Hasher::new);
        loop {
            let last = match self.block(h, input, &mut ip, out, &mut pos) {
                Ok(last) => last,
                Err(Error::TargetTooSmall) if h.content_size.is_some() => {
                    return Err(mismatch(h, pos));
                }
                Err(e) => return Err(e),
            };
            if let Some(hash) = &mut hash {
                // SAFETY: the blocks so far wrote every byte before `pos`.
                #[allow(unsafe_code)]
                hash.advance(unsafe { out.written(pos) });
            }
            if last {
                break;
            }
        }
        if h.content_size.is_some_and(|n| n != pos as u64) {
            return Err(mismatch(h, pos));
        }
        if let Some(hash) = hash {
            // SAFETY: as above.
            #[allow(unsafe_code)]
            let content = unsafe { out.written(pos) };
            ip = self.check(hash.finish(content), input, ip)?;
        }
        Ok(Decoded { consumed: ip, written: pos })
    }

    /// The blocks of a frame without a declared size, growing `out`'s spare
    /// capacity so each block finds room for the block maximum, and past it for
    /// the sequence loops to run to its end, without zero-filling first.
    fn frame_growing(
        &mut self,
        h: &FrameHeader,
        input: &[u8],
        out: &mut Vec<u8>,
        start: usize,
        limit: usize,
    ) -> Result<usize, Error> {
        let mut ip = h.len;
        let mut pos = 0;
        let room = h.block_max() + 4096;
        let mut hash = h.has_checksum.then(Hasher::new);
        loop {
            // Taken before the block, which moves `pos` before it may fail.
            let end = pos + room;
            let want = end.min(limit);
            let last = match spare::block_growing(self, h, input, &mut ip, out, start, want, &mut pos) {
                Ok(last) => last,
                // With the full room a block that overflows is over the
                // block maximum; with less, the limit cut the room short.
                Err(Error::TargetTooSmall) if want == end => {
                    return Err(Error::BlockTooLarge { size: room, max: h.block_max() });
                }
                Err(Error::TargetTooSmall) => {
                    return Err(Error::LimitExceeded { needed: end as u64, limit });
                }
                Err(e) => return Err(e),
            };
            if let Some(hash) = &mut hash {
                hash.advance(&out[start..]);
            }
            if last {
                break;
            }
        }
        match hash {
            Some(hash) => self.check(hash.finish(&out[start..]), input, ip),
            None => Ok(ip),
        }
    }

    /// Hold the content's `hash` to the checksum at `ip`, and return where the
    /// frame ends.
    fn check(&mut self, hash: u64, input: &[u8], ip: usize) -> Result<usize, Error> {
        let b = input.get(ip..ip + 4).ok_or(Error::Truncated("content checksum"))?;
        let (stored, computed) = (u32::from_le_bytes([b[0], b[1], b[2], b[3]]), hash as u32);
        if stored != computed {
            return Err(Error::ChecksumMismatch { stored, computed });
        }
        self.checksum = Some(stored);
        Ok(ip + 4)
    }

    /// Decode the block at `input[*ip..]` into `out[*pos..]`, advancing both.
    /// Returns whether it was the frame's last block.
    pub(crate) fn block<T: Copy>(&mut self, h: &FrameHeader, input: &[u8], ip: &mut usize, out: &mut [T], pos: &mut usize) -> Result<bool, Error>
    where
        [T]: Output,
    {
        let b = input.get(*ip..*ip + 3).ok_or(Error::Truncated("block header"))?;
        let word = u32::from(b[0]) | (u32::from(b[1]) << 8) | (u32::from(b[2]) << 16);
        *ip += 3;
        let last = word & 1 != 0;
        let size = (word >> 3) as usize;
        let max = h.block_max();
        if size > max {
            return Err(Error::BlockTooLarge { size, max });
        }
        match (word >> 1) & 3 {
            0 => {
                let data = input.get(*ip..*ip + size).ok_or(Error::Truncated("raw block"))?;
                out.get_mut(*pos..*pos + size).ok_or(Error::TargetTooSmall)?.put(data);
                *ip += size;
                *pos += size;
            }
            1 => {
                let &byte = input.get(*ip).ok_or(Error::Truncated("RLE block"))?;
                out.get_mut(*pos..*pos + size).ok_or(Error::TargetTooSmall)?.fill_byte(byte);
                *ip += 1;
                *pos += size;
            }
            2 => {
                let content = input.get(*ip..*ip + size).ok_or(Error::Truncated("compressed block"))?;
                let begin = *pos;
                let (lits, lit_len, used) = literals::decode(content, max, &mut self.huf, &mut self.lits)?;
                self.seq.execute(&content[used..], lits, lit_len, out, pos)?;
                if *pos - begin > max {
                    return Err(Error::BlockTooLarge { size: *pos - begin, max });
                }
                *ip += size;
            }
            _ => return Err(Error::Corrupt("reserved block type")),
        }
        Ok(last)
    }
}

/// The most content the blocks of the frame `h` heads can hold, by their
/// headers alone.
///
/// A block counts only when the frame decoder could accept it: no larger than
/// the frame's block maximum, of a known type, and with its stored bytes, and
/// the checksum after the last one, inside `input`.
fn most(h: &FrameHeader, input: &[u8]) -> Result<u64, Error> {
    let max = h.block_max();
    let (mut ip, mut sum) = (h.len, 0);
    loop {
        let b = input.get(ip..).and_then(|b| b.first_chunk::<3>()).ok_or(Error::Truncated("block header"))?;
        let word = u32::from_le_bytes([b[0], b[1], b[2], 0]);
        let size = (word >> 3) as usize;
        if size > max {
            return Err(Error::BlockTooLarge { size, max });
        }
        let (stored, held) = match (word >> 1) & 3 {
            0 => (size, size),
            1 => (1, size),
            // A compressed block has a literals header and a sequence count,
            // so one of fewer than two bytes holds nothing.
            2 if size < 2 => (size, 0),
            2 => (size, max),
            _ => return Err(Error::Corrupt("reserved block type")),
        };
        // A slice is no longer than `isize::MAX` and a block is under 2 MiB,
        // so the sum stays inside `usize`.
        ip += 3 + stored;
        if ip > input.len() {
            return Err(Error::Truncated("block"));
        }
        sum += held as u64;
        if word & 1 != 0 {
            if h.has_checksum && input.len() - ip < 4 {
                return Err(Error::Truncated("content checksum"));
            }
            return Ok(sum);
        }
    }
}

fn skip(input: &[u8], len: u64) -> Result<Decoded, Error> {
    if len > input.len() as u64 {
        return Err(Error::Truncated("skippable frame"));
    }
    Ok(Decoded { consumed: len as usize, written: 0 })
}

fn mismatch(h: &FrameHeader, pos: usize) -> Error {
    Error::ContentSizeMismatch { declared: h.content_size.unwrap_or(0), decoded: pos as u64 }
}

thread_local! {
    /// Per-thread decoder reused by the one-shot functions so callers that
    /// decode one tile or chunk per call do not allocate tables each time.
    static DECODER: std::cell::RefCell<Option<Decoder>> = const { std::cell::RefCell::new(None) };
}

fn with_decoder<R>(f: impl FnOnce(&mut Decoder) -> R) -> R {
    let mut dec = DECODER.with(|cell| cell.borrow_mut().take()).unwrap_or_default();
    let out = f(&mut dec);
    if dec.lits.capacity() > 256 * 1024 {
        dec.lits = Vec::new();
    }
    DECODER.with(|cell| *cell.borrow_mut() = Some(dec));
    out
}

/// Decode the frame at the start of `input`, appending it to `out` (up to
/// `limit` bytes) using a pooled per-thread decoder.
///
/// # Errors
///
/// As [`Decoder::decode_frame_to_vec`].
pub fn decode_frame_to_vec(input: &[u8], out: &mut Vec<u8>, limit: usize) -> Result<usize, Error> {
    with_decoder(|dec| dec.decode_frame_to_vec(input, out, limit))
}

/// Decode the frame at the start of `input` into `out` with a pooled decoder.
/// See [`Decoder::decode_frame`].
///
/// # Errors
///
/// As [`Decoder::decode_frame`].
pub fn decode_frame(input: &[u8], out: &mut [u8]) -> Result<Decoded, Error> {
    with_decoder(|dec| dec.decode_frame(input, out))
}

/// Decode every frame in `input` into `out`, one after another, stepping over
/// skippable frames, and return the bytes written.
///
/// # Errors
///
/// As [`Decoder::decode_frame`], for the first frame that fails.
pub fn decode_all(mut input: &[u8], out: &mut [u8]) -> Result<usize, Error> {
    with_decoder(|dec| {
        let mut written = 0;
        while !input.is_empty() {
            let d = dec.decode_frame(input, &mut out[written..])?;
            input = &input[d.consumed..];
            written += d.written;
        }
        Ok(written)
    })
}

/// Decode every frame in `input` into a new vector, stepping over skippable
/// frames, with at most `limit` bytes in all.
///
/// # Errors
///
/// As [`Decoder::decode_frame_to_vec`], for the first frame that fails.
pub fn decode_to_vec(mut input: &[u8], limit: usize) -> Result<Vec<u8>, Error> {
    with_decoder(|dec| {
        let mut out = Vec::new();
        while !input.is_empty() {
            let left = limit - out.len();
            let consumed = dec.decode_frame_to_vec(input, &mut out, left)?;
            input = &input[consumed..];
        }
        Ok(out)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::MAX_BLOCK;

    const MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];

    /// A frame of `blocks` RLE blocks of 128 KiB that declares `size` bytes.
    fn blank(size: u64, blocks: usize) -> Vec<u8> {
        // An 8-byte content size, a window of 128 KiB and no checksum.
        let mut z = [&MAGIC[..], &[0xC0, 0x38], &size.to_le_bytes()].concat();
        for i in 0..blocks {
            let word = (MAX_BLOCK as u32) << 3 | 1 << 1 | u32::from(i + 1 == blocks);
            z.extend_from_slice(&word.to_le_bytes()[..3]);
            z.push(7);
        }
        z
    }

    /// A frame may declare any content size. One its blocks cannot hold is an
    /// error with no memory set aside for it, and one they can still decodes,
    /// however few bytes they are stored in.
    #[test]
    fn a_content_size_the_blocks_cannot_hold_is_an_error() {
        let held = 40 * MAX_BLOCK;
        let mut out = Vec::new();
        assert_eq!(decode_frame_to_vec(&blank(held as u64, 40), &mut out, held), Ok(14 + 40 * 4));
        assert!(out.len() == held && out.iter().all(|&b| b == 7));

        for claimed in [held as u64 + 1, 1 << 40, u64::MAX] {
            let mut out = Vec::new();
            assert!(decode_frame_to_vec(&blank(claimed, 40), &mut out, usize::MAX).is_err(), "{claimed}");
            assert_eq!(out.capacity(), 0, "{claimed}");
        }
        let cut = &blank(1 << 40, 40)[..100];
        assert_eq!(decode_frame_to_vec(cut, &mut Vec::new(), usize::MAX), Err(Error::Truncated("block header")));
    }

    /// A frame that declares `size` bytes in a window of 128 KiB, without a
    /// checksum, followed by `blocks`.
    fn claiming(size: u64, blocks: &[u8]) -> Vec<u8> {
        [&MAGIC[..], &[0xC0, 0x38], &size.to_le_bytes(), blocks].concat()
    }

    /// A block header for `size` bytes of type `kind`.
    fn block_header(size: u32, kind: u32, last: bool) -> [u8; 3] {
        let word = size << 3 | kind << 1 | u32::from(last);
        [word as u8, (word >> 8) as u8, (word >> 16) as u8]
    }

    /// Blocks that the frame decoder would refuse count for nothing when a
    /// declared size is held to the blocks: no memory is set aside for a size
    /// that only they could hold.
    #[test]
    fn blocks_that_cannot_decode_hold_no_content() {
        let mut cases = Vec::new();
        // Run-length blocks larger than the block maximum of 128 KiB.
        let large = (1 << 21) - 1;
        let mut blocks = Vec::new();
        for i in 0..1000 {
            blocks.extend_from_slice(&block_header(large, 1, i == 999));
            blocks.push(7);
        }
        cases.push(("blocks over the maximum", claiming(1000 * u64::from(large), &blocks)));
        // Blocks of the reserved type, and compressed blocks of no bytes.
        for (name, kind) in [("reserved blocks", 3), ("empty compressed blocks", 2)] {
            let blocks: Vec<u8> = (0..1000).flat_map(|i| block_header(0, kind, i == 999)).collect();
            cases.push((name, claiming(1000 * MAX_BLOCK as u64, &blocks)));
        }
        // A last stored block whose bytes are not there.
        cases.push(("a cut last block", claiming(MAX_BLOCK as u64, &block_header(MAX_BLOCK as u32, 0, true))));
        // A last block whose checksum is not there.
        let mut z = claiming(MAX_BLOCK as u64, &block_header(MAX_BLOCK as u32, 1, true));
        z[4] |= 0x04;
        z.push(7);
        cases.push(("a cut checksum", z.clone()));

        let kept: Vec<&str> = cases
            .iter()
            .filter(|(_, z)| {
                let mut out = Vec::new();
                decode_frame_to_vec(z, &mut out, usize::MAX).is_ok() || out.capacity() != 0
            })
            .map(|&(name, _)| name)
            .collect();
        assert!(kept.is_empty(), "memory was set aside for {kept:?}");

        // With a checksum of the wrong value the last frame's blocks do hold
        // its size: it gets its memory and is refused for the checksum.
        z.extend_from_slice(&[0; 4]);
        assert!(matches!(decode_frame_to_vec(&z, &mut Vec::new(), usize::MAX), Err(Error::ChecksumMismatch { .. })));
    }

    /// Small frames from the reference encoder, as (frame, content length,
    /// FNV-1a of the content). Between them they hold raw, 1-stream and
    /// 4-stream Huffman literals and predefined, RLE and FSE sequence tables.
    const VECTORS: [(&[u8], usize, u64); 4] = [
        (
            &[
                0x28, 0xB5, 0x2F, 0xFD, 0x20, 0xFF, 0x65, 0x00, 0x00, 0x28, 0xA9, 0xA8, 0x54, 0x35, 0xAF, 0x01,
                0x00, 0x77, 0x50, 0x45, 0x0B
            ],
            255,
            0x64D360CA480FC8F6,
        ),
        (
            &[
                0x28, 0xB5, 0x2F, 0xFD, 0x20, 0xFF, 0x85, 0x00, 0x00, 0x28, 0x41, 0x41, 0x50, 0xC5, 0x93, 0x04,
                0x10, 0x00, 0x39, 0x85, 0xD2, 0xFD, 0xC4, 0x84, 0x36
            ],
            255,
            0x82591C75C20FBA0F,
        ),
        (
            &[
                0x28, 0xB5, 0x2F, 0xFD, 0x20, 0xFF, 0x55, 0x03, 0x00, 0xC2, 0x44, 0x09, 0x0A, 0xD0, 0xA5, 0x03,
                0x04, 0x6C, 0x29, 0x25, 0x03, 0x50, 0x1E, 0xEA, 0x6A, 0x74, 0x30, 0xC4, 0x48, 0xDA, 0x26, 0xFD,
                0x38, 0x10, 0x9C, 0x78, 0x1D, 0x71, 0x11, 0x2B, 0xD9, 0x63, 0x93, 0x3A, 0x91, 0x57, 0xDF, 0x55,
                0x06, 0x21, 0xA8, 0x90, 0x5E, 0x49, 0xE5, 0x1A, 0x20, 0x02, 0xC4, 0x1C, 0xBC, 0x03, 0x10, 0x58,
                0x68, 0xE7, 0x27, 0xC0, 0xBC, 0x0C, 0x3E, 0x6A, 0xB3, 0x5E, 0x74, 0x65, 0xEA, 0x69, 0x1F, 0x31,
                0x21, 0xE4, 0xAC, 0x3A, 0x0D, 0x32, 0x71, 0x99, 0x4A, 0x7F, 0x18, 0xFA, 0xD8, 0x9A, 0xE7, 0x41,
                0x59, 0x45, 0xB3, 0xCB, 0x73, 0x4D, 0xF1, 0xF4, 0xCE, 0x47, 0xAB, 0x4D, 0x73, 0x30, 0x95, 0xA0,
                0x23, 0x95, 0x15
            ],
            255,
            0x81EDB3B130AB9144,
        ),
        (
            &[
                0x28, 0xB5, 0x2F, 0xFD, 0x64, 0xE8, 0x02, 0xCD, 0x08, 0x00, 0x36, 0x7D, 0x43, 0x0F, 0xA0, 0xA5,
                0x20, 0xE9, 0xF3, 0x83, 0xFE, 0xB7, 0xB6, 0x91, 0xCD, 0xFF, 0xFF, 0x87, 0x19, 0x3E, 0x00, 0x3D,
                0x00, 0x3D, 0x00, 0x55, 0x17, 0x76, 0x1E, 0x41, 0x4B, 0x4F, 0x30, 0x66, 0x7A, 0x9B, 0xAE, 0x83,
                0x5B, 0x5B, 0x50, 0xBC, 0x1D, 0x0C, 0x67, 0x9E, 0x6B, 0x67, 0xCC, 0x36, 0xA6, 0xEF, 0xDA, 0xCB,
                0x2B, 0x7F, 0x01, 0xAA, 0x38, 0x51, 0x10, 0x01, 0x5C, 0x0E, 0x25, 0x82, 0xC6, 0xAE, 0x3A, 0xE0,
                0x84, 0x3D, 0x83, 0xB5, 0xD3, 0xCB, 0xDD, 0xB2, 0xF9, 0xB8, 0x82, 0x38, 0x5D, 0xF1, 0xB2, 0x74,
                0x1C, 0x65, 0xAF, 0xA6, 0xDE, 0xEB, 0x7C, 0x0F, 0x65, 0x67, 0x3D, 0x2F, 0xB8, 0xD6, 0xD0, 0xE0,
                0xB7, 0x4B, 0x95, 0x1E, 0x57, 0xE8, 0xA3, 0xE0, 0x97, 0xE4, 0xBB, 0xCC, 0xC8, 0x6A, 0xC3, 0x41,
                0x68, 0x10, 0x2F, 0x58, 0x80, 0x57, 0xD0, 0x24, 0x0D, 0x67, 0xF8, 0xCF, 0xE4, 0xB9, 0x85, 0x6D,
                0xFC, 0x52, 0x0F, 0x17, 0xAA, 0xAE, 0x34, 0xC1, 0x9A, 0xE6, 0xAC, 0x23, 0x97, 0x04, 0xAF, 0x8B,
                0x5A, 0xD4, 0x31, 0xF0, 0x3B, 0xC1, 0x56, 0xAA, 0x60, 0x4C, 0x6F, 0x57, 0xDF, 0x47, 0x1F, 0x9B,
                0x3D, 0x35, 0x7E, 0xEF, 0xA2, 0x6B, 0xCB, 0xB0, 0x2A, 0xE3, 0xE6, 0x38, 0xAC, 0x28, 0x8B, 0x57,
                0x9F, 0x55, 0xCD, 0x5B, 0x50, 0x5E, 0x01, 0x3A, 0xC3, 0x09, 0x96, 0x83, 0x13, 0x87, 0x07, 0xCB,
                0xAA, 0x3A, 0xF1, 0xAD, 0x6D, 0x89, 0x4D, 0x31, 0x86, 0xB8, 0x01, 0x4D, 0x6F, 0x60, 0x07, 0xB9,
                0xD9, 0x9B, 0x33, 0xF1, 0x38, 0xB4, 0xC2, 0x42, 0x00, 0xA3, 0xDB, 0x34, 0x91, 0x5E, 0x81, 0xDF,
                0xC7, 0x46, 0x70, 0x94, 0x7E, 0x95, 0x92, 0x71, 0xAA, 0x8E, 0xA5, 0x94, 0xCE, 0x4E, 0x53, 0x4B,
                0xD2, 0xB0, 0x9B, 0x1B, 0xB7, 0x6B, 0x64, 0xB6, 0xC4, 0xF0, 0x77, 0xD1, 0xE9, 0xBA, 0xEC, 0xD0,
                0xF1, 0x0F, 0x80, 0x61, 0x38, 0x69, 0x8A, 0x21, 0xF8, 0x08, 0x02, 0x00, 0x8F, 0xEB, 0x57, 0x4F,
                0x64, 0xB8, 0x7B, 0x59, 0xC1, 0x50, 0x71
            ],
            1000,
            0xFEBFC1F00BCB70C5,
        ),
    ];

    fn fnv1a(b: &[u8]) -> u64 {
        b.iter().fold(0xCBF2_9CE4_8422_2325, |h, &x| (h ^ u64::from(x)).wrapping_mul(0x0100_0000_01B3))
    }

    /// A frame of stored blocks with a checksum, which declares its size or
    /// not.
    fn stored_frame(content: &[u8], block: usize, sized: bool) -> Vec<u8> {
        let mut f = MAGIC.to_vec();
        if sized {
            f.push(0x84);
            f.push(0x38);
            f.extend_from_slice(&(content.len() as u32).to_le_bytes());
        } else {
            f.extend_from_slice(&[0x04, 0x38]);
        }
        let blocks = content.len().div_ceil(block).max(1);
        for k in 0..blocks {
            let part = &content[(k * block).min(content.len())..((k + 1) * block).min(content.len())];
            f.extend_from_slice(&(((part.len() as u32) << 3) | u32::from(k + 1 == blocks)).to_le_bytes()[..3]);
            f.extend_from_slice(part);
        }
        f.extend_from_slice(&(xxh64::xxh64(content) as u32).to_le_bytes());
        f
    }

    /// What every entry point makes of `frame`, which holds up to `room` bytes.
    fn every_way(frame: &[u8], room: usize) -> [Result<Vec<u8>, Error>; 4] {
        let mut dec = Decoder::new();
        let mut slice = vec![0; room];
        let by_slice = dec.decode_frame(frame, &mut slice).map(|d| {
            assert_eq!(d.consumed, frame.len());
            slice[..d.written].to_vec()
        });
        let mut kept = b"before".to_vec();
        let by_vec = dec.decode_frame_to_vec(frame, &mut kept, room);
        assert!(by_vec.is_ok() || kept == b"before", "an error leaves the vector as it was");
        let mut all = vec![0; room];
        [
            by_slice,
            by_vec.map(|_| kept[6..].to_vec()),
            decode_all(frame, &mut all).map(|n| all[..n].to_vec()),
            decode_to_vec(frame, room),
        ]
    }

    #[test]
    fn a_frame_that_does_not_match_its_checksum_is_refused() {
        let content: Vec<u8> = (0..1000u32).map(|i| ((i * i) >> 5) as u8).collect();
        for sized in [true, false] {
            for block in [1000, 333, 64] {
                let good = stored_frame(&content, block, sized);
                for got in every_way(&good, 1100) {
                    assert_eq!(got.as_ref(), Ok(&content), "blocks of {block}, sized {sized}");
                }
                // Any bit of a block's content or of the checksum.
                let first = if sized { 13 } else { 9 };
                for at in (first..first + block).step_by(5).chain(good.len() - 4..good.len()) {
                    let mut bad = good.clone();
                    bad[at] ^= 1 << (at % 8);
                    for got in every_way(&bad, 1100) {
                        assert!(matches!(got, Err(Error::ChecksumMismatch { .. })), "byte {at}, blocks of {block}, sized {sized}: {got:?}");
                    }
                }
                for cut in 1..=4 {
                    for got in every_way(&good[..good.len() - cut], 1100) {
                        assert_eq!(got, Err(Error::Truncated("content checksum")));
                    }
                }
            }
            let empty = stored_frame(&[], 1, sized);
            assert!(every_way(&empty, 10).iter().all(|got| got.as_deref() == Ok(&[])));
        }
    }

    #[test]
    fn no_flipped_bit_of_a_checked_frame_changes_what_it_decodes_to() {
        // Coded blocks, where a flip often leaves a stream that decodes. A
        // flip may still land where it changes nothing.
        let mut x = 1u32;
        let content: Vec<u8> = (0..6000u32)
            .map(|i| {
                x = x.wrapping_mul(0x915F_77F5).wrapping_add(1);
                (i / 50 % 90) as u8 + (x >> 29) as u8
            })
            .collect();
        let good = encode(&content, 3, true);
        assert!(good.len() < 5000, "coded, not stored");
        let step = if cfg!(miri) { 97 } else { 1 };
        let mut caught = 0;
        for at in (0..good.len()).step_by(step) {
            let mut bad = good.clone();
            bad[at] ^= 1 << (at % 8);
            match decode_to_vec(&bad, 1 << 20) {
                Ok(got) => assert!(got == content, "byte {at}"),
                Err(Error::ChecksumMismatch { .. }) => caught += 1,
                Err(_) => {}
            }
        }
        assert!(cfg!(miri) || caught > good.len() / 2, "the checksum caught {caught} of {}", good.len());
    }

    #[test]
    fn literals_that_run_out_take_nothing_from_after_the_frame() {
        // A block of no literals, whose sequences ask for 15 each, the fourth
        // with a match length that a kernel's quick step does not take. What
        // lies after the frame must not reach the output.
        #[rustfmt::skip]
        let frame: [u8; 75] = [
            0x28, 0xB5, 0x2F, 0xFD, 0x60, 0x00, 0x0F, 0x0D, 0x02, 0x00, 0x00, 0x64, 0x58, 0x0F, 0x02, 0xD0,
            0xFB, 0xFF, 0x7F, 0x0E, 0x5F, 0xF5, 0x11, 0x17, 0x62, 0xB6, 0xBB, 0xB5, 0xBF, 0xAF, 0x3D, 0x5E,
            0xC0, 0x10, 0x8A, 0x6B, 0x1F, 0x7E, 0x9B, 0xA7, 0xCE, 0x7D, 0xB8, 0x19, 0x76, 0x94, 0x03, 0x64,
            0x31, 0x45, 0x72, 0xBC, 0x88, 0x48, 0x53, 0x74, 0x26, 0x9F, 0xDD, 0xE0, 0xF3, 0x5D, 0xB6, 0x64,
            0xDD, 0x25, 0x8D, 0x69, 0x75, 0x48, 0x44, 0x6A, 0x0A, 0x53, 0x7D,
        ];
        let mut input = frame.to_vec();
        input.resize(frame.len() + 256, 0xEE);
        let mut out = [0u8; 4096];
        assert!(Decoder::new().decode_frame(&input[..frame.len()], &mut out).is_err());
        assert!(!out.windows(8).any(|w| w == [0xEE; 8]));
    }

    #[test]
    fn reference_vectors_decode_through_every_entry_point() {
        let mut dec = Decoder::new();
        for (frame, len, digest) in VECTORS {
            let mut out = vec![0u8; len];
            let d = dec.decode_frame(frame, &mut out).unwrap();
            assert_eq!((d.consumed, d.written, fnv1a(&out)), (frame.len(), len, digest));
            let mut v = Vec::new();
            assert_eq!(dec.decode_frame_to_vec(frame, &mut v, len).unwrap(), frame.len());
            assert_eq!(fnv1a(&v), digest);
            assert!(dec.decode_frame_to_vec(frame, &mut Vec::new(), len - 1).is_err());
        }
    }

    #[test]
    fn four_stream_literals_decode_through_both_tables() {
        // Literals with no matches to take them, under distributions skewed
        // enough for the two-symbol table and too flat for it, long enough
        // for every stream to run whole rounds before its tail.
        let mut s = 0x9E37_79B9u32;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        for spread in [3u32, 6, 8] {
            let data: Vec<u8> = (0..6000).map(|_| (next() % (1 << spread)) as u8 ^ (next() % 3) as u8).collect();
            let frame = encode(&data, 1, false);
            let mut out = vec![0u8; data.len()];
            Decoder::new().decode_frame(&frame, &mut out).unwrap();
            assert!(out == data, "spread {spread}");
        }
    }

    /// The conformance corpus frames of up to 16 KiB, when `PETUNIA_TEST_DATA`
    /// names the fixture folder; skips otherwise.
    #[test]
    fn small_corpus_frames_if_present() {
        let Some(root) = std::env::var_os("PETUNIA_TEST_DATA") else { return };
        let dir = std::path::Path::new(&root).join("zstd");
        let Ok(entries) = std::fs::read_dir(&dir) else { return };
        let mut names: Vec<_> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "zst"))
            .collect();
        names.sort();
        let mut dec = Decoder::new();
        let mut checked = 0;
        for p in names {
            let raw = std::fs::read(p.with_extension("raw")).unwrap();
            if raw.len() > 16 * 1024 {
                continue;
            }
            let frame = std::fs::read(&p).unwrap();
            let mut out = Vec::new();
            let mut input = &frame[..];
            while !input.is_empty() {
                let left = raw.len() - out.len();
                input = &input[dec.decode_frame_to_vec(input, &mut out, left).unwrap()..];
            }
            assert_eq!(out, raw, "{}", p.display());
            checked += 1;
        }
        assert!(checked > 0);
    }

    /// A frame of one last raw block, single segment with a 1-byte size.
    fn raw_frame(data: &[u8]) -> Vec<u8> {
        let mut f = MAGIC.to_vec();
        f.extend_from_slice(&[0x20, data.len() as u8]);
        let word = 1 | ((data.len() as u32) << 3);
        f.extend_from_slice(&word.to_le_bytes()[..3]);
        f.extend_from_slice(data);
        f
    }

    #[test]
    fn raw_and_rle_blocks() {
        let f = raw_frame(b"hello");
        let mut out = [0u8; 8];
        let d = decode_frame(&f, &mut out).unwrap();
        assert_eq!((d.consumed, d.written, &out[..5]), (f.len(), 5, &b"hello"[..]));
        // An RLE block of 40 bytes in a windowed frame with no declared size.
        let mut g = MAGIC.to_vec();
        g.extend_from_slice(&[0x00, 0x00]);
        g.extend_from_slice(&(1u32 | (1 << 1) | (40 << 3)).to_le_bytes()[..3]);
        g.push(b'z');
        let v = decode_to_vec(&g, 1000).unwrap();
        assert_eq!(v, vec![b'z'; 40]);
        assert!(matches!(decode_to_vec(&g, 10), Err(Error::LimitExceeded { .. })));
    }

    #[test]
    fn declared_size_guards_the_output() {
        let f = raw_frame(b"abc");
        let mut out = [0u8; 2];
        assert_eq!(decode_frame(&f, &mut out), Err(Error::TargetTooSmall));
        // Declares 4 bytes but its block holds 3.
        let mut g = raw_frame(b"abc");
        g[5] = 4;
        let mut out = [0u8; 8];
        assert!(matches!(decode_frame(&g, &mut out), Err(Error::ContentSizeMismatch { declared: 4, decoded: 3 })));
        // Declares 2 bytes, which in a single-segment frame is also the window
        // and so the block maximum, and its block holds 3.
        g[5] = 2;
        assert_eq!(decode_frame(&g, &mut out), Err(Error::BlockTooLarge { size: 3, max: 2 }));
    }

    #[test]
    fn a_block_past_its_maximum_is_not_blamed_on_the_limit() {
        // A frame of no stated size with a window of 1 KiB, whose one block has
        // 1,000 equal literals and one sequence, of 4 literals and a match of
        // 4,099 + 100 at the last offset. The match fits the room a block has,
        // and what overflows are the literals after it.
        let literals = (1000u32 << 4 | 3 << 2 | 1).to_le_bytes();
        let block = [&literals[..3], b"a", &[1, 0x54, 4, 0, 48, 100, 1 << 4]].concat();
        let head = ((block.len() as u32) << 3 | 2 << 1 | 1).to_le_bytes();
        let frame = [&MAGIC[..], &[0, 0], &head[..3], &block].concat();
        let got = decode_to_vec(&frame, 1 << 20);
        assert!(matches!(got, Err(Error::BlockTooLarge { max: 1024, .. })), "{got:?}");
        assert!(matches!(decode_to_vec(&frame, 2000), Err(Error::LimitExceeded { limit: 2000, .. })));
    }

    #[test]
    fn skippable_frames_and_multiple_frames() {
        let mut input = vec![0x50, 0x2A, 0x4D, 0x18, 2, 0, 0, 0, 0xAB, 0xCD];
        input.extend(raw_frame(b"xy"));
        input.extend(raw_frame(b"z"));
        let mut out = [0u8; 4];
        assert_eq!(decode_all(&input, &mut out).unwrap(), 3);
        assert_eq!(&out[..3], b"xyz");
        assert_eq!(decode_to_vec(&input, 3).unwrap(), b"xyz");
    }

    #[test]
    fn to_vec_restores_the_vector_on_error() {
        let mut g = raw_frame(b"abc");
        g.truncate(g.len() - 1);
        let mut v = vec![9u8];
        assert!(Decoder::new().decode_frame_to_vec(&g, &mut v, 100).is_err());
        assert_eq!(v, [9]);
    }

    #[test]
    fn dictionaries_are_refused() {
        let f = [0x28, 0xB5, 0x2F, 0xFD, 0x21, 7, 0];
        assert_eq!(decode_frame(&f, &mut [0u8; 4]), Err(Error::DictionaryUnsupported(7)));
    }
}
