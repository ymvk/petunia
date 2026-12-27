// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! MSB-first bit reader for the T.832 `u(n)` / `i(n)` descriptors.
//!
//! Unlike JPEG 2000 packet headers there is no bit-stuffing, so bits are
//! consumed straight out of the byte sequence, most significant first.
//! `IS_BYTE_ALIGNED()` and the byte-alignment padding used at the end of
//! `IMAGE_PLANE_HEADER()` and the tile headers fall out of [`BitReader::
//! is_byte_aligned`] / [`BitReader::align_to_byte`].

x86_v3_items! {
use crate::error::{DecodeError, Result};

pub struct BitReader<'a> {
    bytes: &'a [u8],
    /// Absolute position of the next bit to consume, in bits from the
    /// start of `bytes`.
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit_pos: 0 }
    }

    /// Byte offset of the next unread byte.
    ///
    /// Only meaningful when the reader is byte-aligned.
    #[inline(always)]
    pub fn byte_pos(&self) -> usize {
        self.bit_pos / 8
    }

    #[inline(always)]
    pub fn bit_pos(&self) -> usize {
        self.bit_pos
    }

    #[inline(always)]
    pub fn is_byte_aligned(&self) -> bool {
        self.bit_pos.is_multiple_of(8)
    }

    /// Consume padding bits up to the next byte boundary.
    ///
    /// The spec spells this as a `while (!IS_BYTE_ALIGNED())
    /// BYTE_ALIGNMENT_BIT` loop; the padding bits are required to be 0 but
    /// decoders ignore them.
    #[inline(always)]
    pub fn align_to_byte(&mut self) {
        self.bit_pos = self.bit_pos.div_ceil(8) * 8;
    }

    /// Reposition to an absolute byte offset (the spec's `POS_SEEK()`).
    ///
    /// An offset past the end is kept, so the next read reports where the
    /// stream asked to go. One too large to count in bits saturates, which
    /// is just as far past the end.
    #[inline(always)]
    pub fn seek_byte(&mut self, byte: usize) {
        self.bit_pos = byte.saturating_mul(8);
    }

    /// Reposition to an absolute bit offset.
    ///
    /// Tile headers do not end on a byte boundary, so a band packet's body
    /// starts mid-byte.
    #[inline(always)]
    pub fn seek_bit(&mut self, bit: usize) {
        self.bit_pos = bit;
    }

    #[cold]
    #[inline(never)]
    fn truncated(&self, at: &'static str) -> DecodeError {
        DecodeError::Truncated {
            at,
            pos: self.bit_pos / 8,
        }
    }

    #[cold]
    #[inline(never)]
    fn window_tail(&self) -> u64 {
        let byte = self.bit_pos >> 3;
        let mut buf = [0u8; 8];
        for (d, &b) in buf.iter_mut().zip(self.bytes.get(byte..).unwrap_or(&[])) {
            *d = b;
        }
        u64::from_be_bytes(buf) << (self.bit_pos & 7)
    }

    #[cold]
    #[inline(never)]
    fn u_tail(&mut self, n: u32, at: &'static str) -> Result<u64> {
        if self.bit_pos.saturating_add(n as usize) > self.bytes.len().saturating_mul(8) {
            return Err(self.truncated(at));
        }
        let v = self.window_tail() >> (64 - n);
        self.bit_pos += n as usize;
        Ok(v)
    }

    /// `u(n)`, an unsigned value read MSB first, with `n <= 64`.
    #[inline]
    pub fn u(&mut self, n: u32, at: &'static str) -> Result<u64> {
        debug_assert!(n <= 64);
        if n == 0 {
            return Ok(0);
        }
        if n <= 57 {
            let byte = self.bit_pos >> 3;
            if let Some(chunk) = self.bytes.get(byte..byte + 8) {
                let word = u64::from_be_bytes(chunk.try_into().unwrap());
                let v = (word << (self.bit_pos & 7)) >> (64 - n);
                self.bit_pos += n as usize;
                return Ok(v);
            }
            return self.u_tail(n, at);
        }
        let hi = self.u(32, at)?;
        let lo = self.u(n - 32, at)?;
        Ok((hi << (n - 32)) | lo)
    }

    /// The next 64 bits from the read position, MSB first, zero past the end.
    #[inline]
    fn window(&self) -> u64 {
        let byte = self.bit_pos >> 3;
        if let Some(b) = self.bytes.get(byte..byte + 8) {
            u64::from_be_bytes(b.try_into().unwrap()) << (self.bit_pos & 7)
        } else {
            self.window_tail()
        }
    }

    /// The next `n` bits without consuming them, with `1 <= n <= 57` and zero
    /// bits standing in past the end of the data.
    #[inline]
    pub fn peek(&self, n: u32) -> u64 {
        debug_assert!((1..=57).contains(&n));
        self.window() >> (64 - n)
    }

    /// Consume `n` bits already examined with [`Self::peek`].
    ///
    /// # Errors
    ///
    /// [`DecodeError::Truncated`] when fewer than `n` bits remain.
    #[inline]
    pub fn skip(&mut self, n: u32, at: &'static str) -> Result<()> {
        if self.bit_pos.saturating_add(n as usize) > self.bytes.len().saturating_mul(8) {
            return Err(self.truncated(at));
        }
        self.bit_pos += n as usize;
        Ok(())
    }

    /// `u(n)` narrowed to `u32`, when `1 <= n <= 32`.
    #[inline]
    pub(crate) fn u32_nz(&mut self, n: u32, at: &'static str) -> Result<u32> {
        debug_assert!((1..=32).contains(&n));
        let byte = self.bit_pos >> 3;
        if let Some(chunk) = self.bytes.get(byte..byte + 8) {
            let word = u64::from_be_bytes(chunk.try_into().unwrap());
            let v = ((word << (self.bit_pos & 7)) >> (64 - n)) as u32;
            self.bit_pos += n as usize;
            return Ok(v);
        }
        Ok(self.u_tail(n, at)? as u32)
    }

    /// `u(n)` narrowed to `u32`.
    ///
    /// Callers use this for the many small fields; `n` must be `<= 32`.
    #[inline]
    pub fn u32(&mut self, n: u32, at: &'static str) -> Result<u32> {
        debug_assert!(n <= 32);
        if n == 0 {
            return Ok(0);
        }
        self.u32_nz(n, at)
    }

    /// `u(1)` as a bool.
    #[inline]
    pub fn flag(&mut self, at: &'static str) -> Result<bool> {
        let byte = self.bit_pos >> 3;
        let Some(&b) = self.bytes.get(byte) else {
            return Err(self.truncated(at));
        };
        let bit = (b >> (7 - (self.bit_pos & 7))) & 1;
        self.bit_pos += 1;
        Ok(bit != 0)
    }

    /// `i(n)`, a signed two's-complement value read MSB first.
    pub fn i(&mut self, n: u32, at: &'static str) -> Result<i64> {
        let raw = self.u(n, at)?;
        let sign_bit = 1u64 << (n - 1);
        Ok(if raw & sign_bit != 0 {
            (raw as i64) - (1i64 << n)
        } else {
            raw as i64
        })
    }

    /// Read a fixed-value element and check it (`GDI_SIGNATURE`,
    /// `INDEX_TABLE_STARTCODE`).
    pub fn expect(&mut self, n: u32, expected: u64, element: &'static str) -> Result<()> {
        let got = self.u(n, element)?;
        if got != expected {
            return Err(DecodeError::BadValue {
                element,
                expected,
                got,
            });
        }
        Ok(())
    }

    /// The variable-length unsigned value used for `SubsequentBytes` and the
    /// tile index offsets, `VLW_ESC()` in 8.2.4.
    ///
    /// `0xFD`, `0xFE` and `0xFF` are the "escape mode" lead bytes; they yield
    /// 0 and consume only the lead byte.
    pub fn vlw_esc(&mut self) -> Result<u64> {
        Ok(self.vlw_esc_escapable()?.unwrap_or(0))
    }

    /// `VLW_ESC()` distinguishing escape mode from a coded zero.
    ///
    /// Both produce the value 0, but they are not interchangeable in the tile
    /// index table. A coded 0 addresses the first byte of `CODED_TILES()`,
    /// whereas escape mode signals that the packet has no offset at all
    /// (see 8.7.10.1). Returns `None` for escape mode.
    pub fn vlw_esc_escapable(&mut self) -> Result<Option<u64>> {
        let first = self.u(8, "VLW_ESC.FIRST_BYTE")?;
        Ok(Some(match first {
            0..=0xFA => {
                let second = self.u(8, "VLW_ESC.SECOND_BYTE")?;
                first * 256 + second
            }
            0xFB => self.u(32, "VLW_ESC.FOUR_BYTES")?,
            0xFC => self.u(64, "VLW_ESC.EIGHT_BYTES")?,
            _ => return Ok(None),
        }))
    }
}

/// Eight bytes from `byte` on, zeros past the end of `bytes`.
#[inline(always)]
fn word_at(bytes: &[u8], byte: usize) -> u64 {
    if let Some(b) = bytes.get(byte..byte + 8) {
        return u64::from_be_bytes(b.try_into().unwrap());
    }
    crate::output::tail_word(bytes, byte)
}

/// The reader of a band packet's macroblock data, which keeps the next bits
/// in a register: `left` of them, from the top of `win`.
///
/// A [`BitReader`] loads from its bit position for every read, so each code
/// waits for that load as well as for the length of the code before it. Here
/// a read shifts the register and reloads it only when fewer bits remain than
/// the read takes, and the next code waits for the shift alone.
///
/// Past the end of the data the reads give zeros and succeed. The band loops
/// call [`BandReader::check`] after every macroblock, so a truncated packet
/// fails at the macroblock that ran past its end, and nothing a read returns
/// from beyond it outlives that macroblock.
#[derive(Clone, Copy)]
pub struct BandReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    win: u64,
    left: u32,
}

impl<'a> BandReader<'a> {
    /// The bits of `bytes` from bit `bit` on.
    #[inline(always)]
    pub fn at(bytes: &'a [u8], bit: usize) -> Self {
        let mut r = BandReader { bytes, pos: bit, win: 0, left: 0 };
        r.reload();
        r
    }

    /// The data the reads come from.
    #[inline(always)]
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// The position of the next bit.
    #[inline(always)]
    pub fn bit_pos(&self) -> usize {
        self.pos
    }

    /// Continue from bit `bit`.
    #[inline(always)]
    pub fn seek_bit(&mut self, bit: usize) {
        self.pos = bit;
        self.reload();
    }

    /// Whether the reads so far stayed within the data.
    ///
    /// # Errors
    ///
    /// [`DecodeError::Truncated`] when they ran past its end.
    #[inline(always)]
    pub fn check(&self, at: &'static str) -> Result<()> {
        if self.pos > self.bytes.len().saturating_mul(8) {
            return Err(DecodeError::Truncated { at, pos: self.bytes.len() });
        }
        Ok(())
    }

    /// The byte after the last one read, which is where a packet's
    /// byte-alignment padding ends.
    ///
    /// # Errors
    ///
    /// As [`BandReader::check`].
    #[inline(always)]
    pub fn end_byte(&self, at: &'static str) -> Result<usize> {
        self.check(at)?;
        Ok(self.pos.div_ceil(8))
    }

    #[inline(always)]
    fn reload(&mut self) {
        self.win = word_at(self.bytes, self.pos >> 3) << (self.pos & 7);
        self.left = 64 - (self.pos & 7) as u32;
    }

    /// At least `n <= 57` bits in the register.
    #[inline(always)]
    fn ensure(&mut self, n: u32) {
        if self.left < n {
            self.reload();
        }
    }

    /// The next eight bits, for a code-table lookup.
    #[inline(always)]
    pub fn peek8(&mut self) -> usize {
        self.ensure(8);
        (self.win >> 56) as usize
    }

    /// Move past `n <= 8` bits that [`BandReader::peek8`] showed.
    #[inline(always)]
    pub fn take(&mut self, n: u32) {
        self.win <<= n;
        self.left -= n;
        self.pos += n as usize;
    }

    /// `u(n)` with `1 <= n <= 32`. Never fails: see the type's note on the
    /// end of the data.
    #[inline(always)]
    pub fn u32_nz(&mut self, n: u32, _at: &'static str) -> Result<u32> {
        self.ensure(n);
        let v = (self.win >> (64 - n)) as u32;
        self.take(n);
        Ok(v)
    }

    /// `u(n)` with `n <= 32`.
    #[inline(always)]
    pub fn u32(&mut self, n: u32, at: &'static str) -> Result<u32> {
        if n == 0 { Ok(0) } else { self.u32_nz(n, at) }
    }

    /// `u(1)` as a bool.
    #[inline(always)]
    pub fn flag(&mut self, _at: &'static str) -> Result<bool> {
        self.ensure(1);
        let v = self.win >> 63 != 0;
        self.take(1);
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windowed_reads_match_bit_by_bit() {
        let bytes: Vec<u8> = (0..40u32).map(|i| (i * 73 + 29) as u8).collect();
        let bit = |p: usize| ((bytes[p / 8] >> (7 - p % 8)) & 1) as u64;
        for start in 0..20 {
            for n in 1..=64u32 {
                if start + n as usize > bytes.len() * 8 {
                    continue;
                }
                let mut r = BitReader::new(&bytes);
                r.seek_bit(start);
                let want = (0..n as usize).fold(0u64, |v, k| (v << 1) | bit(start + k));
                if n <= 57 {
                    assert_eq!(r.peek(n), want, "peek start={start} n={n}");
                }
                assert_eq!(r.u(n, "t").unwrap(), want, "u start={start} n={n}");
                assert_eq!(r.bit_pos(), start + n as usize);
            }
        }
        // Peeking past the end pads with zeros; consuming past it fails.
        let mut r = BitReader::new(&[0xFF]);
        r.seek_bit(6);
        assert_eq!(r.peek(4), 0b1100);
        assert!(r.skip(3, "t").is_err());
        assert!(r.skip(2, "t").is_ok());
    }

    #[test]
    fn msb_first_across_byte_boundary() {
        // 0b1011_0010 0b1100_0000
        let mut r = BitReader::new(&[0xB2, 0xC0]);
        assert_eq!(r.u32(3, "t").unwrap(), 0b101);
        assert_eq!(r.u32(7, "t").unwrap(), 0b1001011);
        assert!(!r.is_byte_aligned());
        r.align_to_byte();
        assert_eq!(r.byte_pos(), 2);
    }

    #[test]
    fn signed_two_complement() {
        let mut r = BitReader::new(&[0xFF, 0x01]);
        assert_eq!(r.i(8, "t").unwrap(), -1);
        assert_eq!(r.i(8, "t").unwrap(), 1);
    }

    #[test]
    fn vlw_esc_forms() {
        // two-byte form: 0x02 0xC8 -> 712
        assert_eq!(BitReader::new(&[0x02, 0xC8]).vlw_esc().unwrap(), 712);
        // four-byte form: 0xFB then u32
        assert_eq!(
            BitReader::new(&[0xFB, 0x00, 0x01, 0x65, 0xF1])
                .vlw_esc()
                .unwrap(),
            0x000165F1
        );
        // escape mode yields 0, and is distinguishable from a coded 0
        assert_eq!(BitReader::new(&[0xFD]).vlw_esc().unwrap(), 0);
        assert_eq!(BitReader::new(&[0xFF]).vlw_esc().unwrap(), 0);
        assert_eq!(BitReader::new(&[0xFF]).vlw_esc_escapable().unwrap(), None);
        assert_eq!(
            BitReader::new(&[0x00, 0x00]).vlw_esc_escapable().unwrap(),
            Some(0)
        );
    }

    #[test]
    fn band_reads_match_the_bit_reader() {
        let bytes: Vec<u8> = (0..64u32).map(|i| (i * 151 + 7) as u8).collect();
        for start in 0..40 {
            // A run of reads of every width, so the register is reloaded at
            // every offset within a byte.
            let mut plain = BitReader::new(&bytes);
            plain.seek_bit(start);
            let mut band = BandReader::at(&bytes, start);
            for n in (1..=32u32).chain(1..=32).chain([5, 2, 8, 6, 1]) {
                if plain.bit_pos() + n as usize + 1 > bytes.len() * 8 {
                    break;
                }
                assert_eq!(band.u32_nz(n, "t").unwrap(), plain.u32_nz(n, "t").unwrap(), "start {start} n {n}");
                assert_eq!(band.bit_pos(), plain.bit_pos());
                let peeked = band.peek8();
                assert_eq!(peeked as u64, plain.peek(8), "peek at {}", plain.bit_pos());
                assert_eq!(band.flag("t").unwrap(), plain.flag("t").unwrap());
            }
        }
    }

    #[test]
    fn band_reads_past_the_end_give_zeros_and_fail_the_check() {
        let mut r = BandReader::at(&[0xFF, 0xA5], 4);
        assert_eq!(r.u32_nz(12, "t").unwrap(), 0xFA5);
        assert!(r.check("t").is_ok());
        assert_eq!(r.end_byte("t").unwrap(), 2);
        // Ten bits beyond the data read as zeros, and then the check fails.
        assert_eq!(r.u32_nz(10, "t").unwrap(), 0);
        assert!(r.check("t").is_err());
        assert!(r.end_byte("t").is_err());
        // Mid-byte, the end is the next byte boundary.
        let mut r = BandReader::at(&[0xFF, 0xA5], 0);
        r.take(9);
        assert_eq!(r.end_byte("t").unwrap(), 2);
    }

    #[test]
    fn truncation_is_an_error() {
        let mut r = BitReader::new(&[0x00]);
        assert!(r.u(9, "t").is_err());
    }
}
}
