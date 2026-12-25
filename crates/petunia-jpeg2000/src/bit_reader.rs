// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Bit-stuffed MSB-first bit reader for packet headers (Annex B.10.1).
//!
//! The rule is that when the most recently consumed byte was `0xFF`, the next
//! byte has its most-significant bit skipped. This prevents a packet header
//! from accidentally containing a `FF Dx` marker sequence that a naive
//! stream scanner would mistake for codestream delimiters.

x86_v3_items! {
use crate::error::{DecodeError, Result};

pub struct BitReader<'a> {
    bytes: &'a [u8],
    /// Byte index of the *next* byte to consume from `bytes`.
    pos: usize,
    /// Current byte's unread bit buffer, left-justified.
    ///
    /// `bit_count` holds how many bits are still valid in `buf`.
    buf: u8,
    bit_count: u8,
    /// Set when the most recently loaded byte was `0xFF`; the next
    /// load will drop the MSB of the freshly read byte.
    last_was_ff: bool,
}

impl<'a> BitReader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            pos: 0,
            buf: 0,
            bit_count: 0,
            last_was_ff: false,
        }
    }

    /// Byte offset (within the originally-supplied slice) of the next byte to
    /// be consumed, after accounting for any buffered bits.
    ///
    /// When `align_to_byte` has been called this is the exact start of the
    /// packet body.
    pub fn byte_pos(&self) -> usize {
        self.pos
    }

    /// Skip any currently-buffered bits; subsequent reads start on a fresh byte
    /// boundary.
    ///
    /// Per the bit-stuffing rule of ISO/IEC 15444-1 B.10.1, when the most
    /// recently loaded raw byte was `0xFF` the stuffed `0x00` that follows it
    /// must also be consumed.
    pub fn align_to_byte(&mut self) {
        self.bit_count = 0;
        self.buf = 0;
        if self.last_was_ff {
            self.last_was_ff = false;
            if self.pos < self.bytes.len() {
                self.pos += 1;
            }
        }
    }

    /// Advance the read cursor by `n` whole bytes.
    ///
    /// Used to walk past packet-body code-block segments after a packet header
    /// has been decoded (and aligned to a byte boundary).
    pub fn advance_bytes(&mut self, n: usize) -> Result<()> {
        self.bit_count = 0;
        self.buf = 0;
        self.last_was_ff = false;
        if self.pos + n > self.bytes.len() {
            return Err(DecodeError::Truncated {
                at: "advance_bytes past end of packet body",
                pos: self.pos,
            });
        }
        self.pos += n;
        Ok(())
    }

    /// Immutable view into the underlying byte slice from the current byte
    /// position to `end` (exclusive).
    ///
    /// Used to hand a packet-body code-block segment to the entropy decoder.
    pub fn underlying(&self) -> &'a [u8] {
        self.bytes
    }

    fn load_next_byte(&mut self) -> Result<()> {
        if self.pos >= self.bytes.len() {
            return Err(DecodeError::Truncated {
                at: "packet-header bit read",
                pos: self.pos,
            });
        }
        let mut byte = self.bytes[self.pos];
        self.pos += 1;
        if self.last_was_ff {
            // Previous byte was 0xFF -> this byte's MSB is stuffed,
            // contributes 7 real bits in its lower portion.
            byte &= 0x7F;
            self.buf = byte << 1;
            self.bit_count = 7;
        } else {
            self.buf = byte;
            self.bit_count = 8;
        }
        self.last_was_ff = byte == 0xFF && !self.last_was_ff;
        // Note: an 0xFF that has already had its high bit stripped
        // (i.e. 0x7F after masking) can't start a new stuffing - we
        // keyed off the already-masked value above, which is safe.
        Ok(())
    }

    /// Read one bit, MSB-first.
    pub fn read_bit(&mut self) -> Result<u8> {
        if self.bit_count == 0 {
            self.load_next_byte()?;
        }
        let bit = (self.buf >> 7) & 1;
        self.buf <<= 1;
        self.bit_count -= 1;
        Ok(bit)
    }

    /// The number of zero bits before the next one bit, all of them read.
    pub fn zeros_before_one(&mut self) -> Result<u32> {
        let mut n = 0;
        loop {
            // `buf` holds nothing but zeros past its `bit_count` bits.
            if self.buf != 0 {
                let run = self.buf.leading_zeros();
                self.buf = self.buf << run << 1;
                self.bit_count -= run as u8 + 1;
                return Ok(n + run);
            }
            n += u32::from(self.bit_count);
            self.load_next_byte()?;
        }
    }

    /// Read `n` bits into a `u32` (MSB of the first bit read ends up as the
    /// most-significant bit of the result).
    ///
    /// `n` must be <= 32.
    pub fn read_bits(&mut self, n: u8) -> Result<u32> {
        if n > 32 {
            return Err(crate::error::DecodeError::OutOfRange(format!("a read of {n} bits")));
        }
        let mut out: u32 = 0;
        for _ in 0..n {
            out = (out << 1) | self.read_bit()? as u32;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_simple_bit_pattern() {
        // 0b1010_1100 -> bits 1,0,1,0,1,1,0,0
        let mut r = BitReader::new(&[0xAC]);
        for &expected in &[1u8, 0, 1, 0, 1, 1, 0, 0] {
            assert_eq!(r.read_bit().unwrap(), expected);
        }
    }

    #[test]
    fn stuffs_after_ff() {
        // [0xFF, 0xFF] - first byte supplies 8 bits of 1; second
        // byte has its MSB stuffed, supplying 7 bits (also all 1
        // since the raw byte is FF, masked to 7F = 0111_1111).
        let mut r = BitReader::new(&[0xFF, 0xFF]);
        for _ in 0..8 {
            assert_eq!(r.read_bit().unwrap(), 1);
        }
        for _ in 0..7 {
            assert_eq!(r.read_bit().unwrap(), 1);
        }
        // Third bit would require another byte, which doesn't exist.
        assert!(r.read_bit().is_err());
    }

    #[test]
    fn multi_bit_reads() {
        // 0xAB = 1010_1011 -> read 4 + 4.
        let mut r = BitReader::new(&[0xAB]);
        assert_eq!(r.read_bits(4).unwrap(), 0b1010);
        assert_eq!(r.read_bits(4).unwrap(), 0b1011);
    }
}
}
