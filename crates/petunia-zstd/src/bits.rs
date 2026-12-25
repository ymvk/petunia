// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The two bit readers of the format.
//!
//! FSE table descriptions are read forward, least significant bit first
//! ([`Forward`]). Huffman and sequence streams are read backward from their
//! last byte, whose highest set bit marks where the data ends ([`Backward`]).

use crate::Error;

/// A forward little-endian bit reader. Bits past the end read as zero; the
/// caller checks [`Forward::bytes_used`] against the input.
pub(crate) struct Forward<'a> {
    src: &'a [u8],
    bit: usize,
}

impl<'a> Forward<'a> {
    pub(crate) fn new(src: &'a [u8]) -> Self {
        Forward { src, bit: 0 }
    }

    /// The next `n` bits (at most 25) without consuming them.
    pub(crate) fn peek(&self, n: u32) -> u32 {
        let rest = self.src.get(self.bit >> 3..).unwrap_or(&[]);
        let mut w = [0u8; 4];
        let have = rest.len().min(4);
        w[..have].copy_from_slice(&rest[..have]);
        (u32::from_le_bytes(w) >> (self.bit & 7)) & ((1u32 << n) - 1)
    }

    /// The next 25 bits or more, with whatever follows them above.
    #[inline(always)]
    pub(crate) fn word(&self) -> u32 {
        match self.src.get(self.bit >> 3..).and_then(|rest| rest.first_chunk::<4>()) {
            Some(w) => u32::from_le_bytes(*w) >> (self.bit & 7),
            None => self.peek(25),
        }
    }

    pub(crate) fn skip(&mut self, n: u32) {
        self.bit += n as usize;
    }

    pub(crate) fn read(&mut self, n: u32) -> u32 {
        let v = self.word() & ((1 << n) - 1);
        self.skip(n);
        v
    }

    /// Whole bytes the bits read so far occupy.
    pub(crate) fn bytes_used(&self) -> usize {
        self.bit.div_ceil(8)
    }
}

/// A backward bit reader through a 64-bit container.
///
/// The container holds the 8 bytes at `pos` as a little-endian word, and
/// `consumed` counts its bits already used, from the top. Bits left in the
/// stream are `pos * 8 + 64 - consumed`. Reads take no bounds check. A caller
/// reloads before the container runs dry, and a corrupt stream that reads past
/// its start leaves fewer than zero bits, which the caller checks; until then
/// the reads return zeros or, once `consumed` passes 64, unspecified bits.
#[derive(Clone, Copy)]
pub(crate) struct Backward<'a> {
    src: &'a [u8],
    pub(crate) pos: usize,
    container: u64,
    pub(crate) consumed: u32,
}

impl<'a> Backward<'a> {
    /// A reader positioned past the zero padding and the end-mark bit of the
    /// stream's last byte. A stream shorter than 8 bytes is copied to the low
    /// end of `pad`, with the empty top counted as consumed.
    pub(crate) fn new(stream: &'a [u8], pad: &'a mut [u8; 8]) -> Result<Self, Error> {
        let last = match stream.last() {
            Some(&b) if b != 0 => b,
            Some(_) => return Err(Error::Corrupt("bitstream ends in a zero byte")),
            None => return Err(Error::Corrupt("empty bitstream")),
        };
        let mark = last.leading_zeros() + 1;
        if stream.len() >= 8 {
            let pos = stream.len() - 8;
            return Ok(Backward { src: stream, pos, container: le64(stream, pos), consumed: mark });
        }
        pad[..stream.len()].copy_from_slice(stream);
        let pad: &'a [u8; 8] = pad;
        Ok(Backward {
            src: &pad[..],
            pos: 0,
            container: le64(pad, 0),
            consumed: (8 - stream.len() as u32) * 8 + mark,
        })
    }

    /// The next `n` bits, `n` at most 56. Zero bits read as 0. The shifts keep
    /// `n == 0` defined, and the mask keeps an overrun from shifting by 64.
    #[inline(always)]
    pub(crate) fn read(&mut self, n: u32) -> u64 {
        let v = (self.container << (self.consumed & 63)) >> 1 >> (63 - n);
        self.consumed += n;
        v
    }

    /// The next `n` bits without consuming them, `n` from 1 to 56. Needs
    /// `consumed < 64`.
    #[inline(always)]
    pub(crate) fn peek(&self, n: u32) -> u64 {
        (self.container << self.consumed) >> (64 - n)
    }

    #[inline(always)]
    pub(crate) fn consume(&mut self, n: u32) {
        self.consumed += n;
    }

    /// Move the container back over the whole bytes consumed, as far as the
    /// stream allows.
    #[inline(always)]
    pub(crate) fn reload(&mut self) {
        let n = ((self.consumed >> 3) as usize).min(self.pos);
        self.pos -= n;
        self.consumed -= (n as u32) * 8;
        // x86-64 loads the container unchecked, and other targets checked:
        // each measured the faster form where it is, the check costing the
        // sequence loop a register there and helping its layout here.
        //
        // SAFETY: `Backward::new` and `seek` leave `self.pos + 8` within
        // `self.src`, and `self.pos` only falls here.
        #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
        #[allow(unsafe_code)]
        {
            self.container = unsafe { le64_unchecked(self.src.as_ptr().add(self.pos)) };
        }
        #[cfg(not(all(target_arch = "x86_64", not(petunia_force_scalar))))]
        {
            self.container = le64(self.src, self.pos);
        }
    }

    /// The stream's bytes.
    pub(crate) fn src(&self) -> &'a [u8] {
        self.src
    }

    /// The container as loaded, its bits still counted from the top.
    pub(crate) fn container(&self) -> u64 {
        self.container
    }

    /// Put back a position, container and count a caller took apart, the
    /// container being the 8 bytes at `pos`.
    pub(crate) fn restore(&mut self, pos: usize, container: u64, consumed: u32) {
        self.pos = pos;
        self.container = container;
        self.consumed = consumed;
    }

    /// The container's unused bits, moved to its top.
    pub(crate) fn left_aligned(&self) -> u64 {
        self.container << (self.consumed & 63)
    }

    /// Move the container to the 8 bytes at `pos`, with `consumed` of its
    /// bits used; `pos + 8` is within the stream.
    pub(crate) fn seek(&mut self, pos: usize, consumed: u32) {
        self.pos = pos;
        self.consumed = consumed;
        self.container = le64(self.src, pos);
    }

    pub(crate) fn bits_left(&self) -> isize {
        (self.pos * 8) as isize + 64 - self.consumed as isize
    }
}

#[inline(always)]
pub(crate) fn le64(b: &[u8], at: usize) -> u64 {
    let mut w = [0u8; 8];
    w.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(w)
}

/// Read eight little-endian bytes at `p` without a bounds check.
///
/// # Safety
///
/// `p` must point to at least 8 readable bytes.
#[allow(unsafe_code)]
#[inline(always)]
pub(crate) unsafe fn le64_unchecked(p: *const u8) -> u64 {
    // SAFETY: guaranteed by caller.
    u64::from_le(unsafe { p.cast::<u64>().read_unaligned() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backward_reads_the_spec_example() {
        // RFC 8878 section 4.2.2: "0145" under the example prefix code is the
        // 2-byte stream 00001101 00010000 (last byte first), read as
        // 1, 01, 0001, 0000 after the padding and the end mark.
        let stream = [0b0001_0000u8, 0b0000_1101];
        let mut pad = [0u8; 8];
        let mut br = Backward::new(&stream, &mut pad).unwrap();
        assert_eq!(br.bits_left(), 11);
        assert_eq!(br.read(1), 1);
        assert_eq!(br.read(2), 0b01);
        assert_eq!(br.read(4), 0b0001);
        assert_eq!(br.read(4), 0b0000);
        assert_eq!(br.bits_left(), 0);
        assert_eq!(br.read(0), 0);
    }

    #[test]
    fn backward_reload_walks_a_long_stream() {
        // 16 bytes of alternating bits and a final 0x01 end mark: every read
        // of 7 bits below the mark returns the same pattern.
        let mut stream = vec![0b1010_1010u8; 16];
        stream.push(0x01);
        let mut pad = [0u8; 8];
        let mut br = Backward::new(&stream, &mut pad).unwrap();
        let mut got = 0;
        while br.bits_left() >= 8 {
            br.reload();
            assert_eq!(br.read(8), 0b1010_1010);
            got += 1;
        }
        assert_eq!(got, 16);
        assert_eq!(br.bits_left(), 0);
    }

    #[test]
    fn forward_reads_low_bits_first() {
        let mut f = Forward::new(&[0b1011_0110, 0xFF]);
        assert_eq!(f.read(4), 0b0110);
        assert_eq!(f.read(6), 0b11_1011);
        assert_eq!(f.bytes_used(), 2);
        assert_eq!(f.read(20), 0b11_1111);
    }

    #[test]
    fn forward_reads_zeros_well_past_the_end() {
        let mut f = Forward::new(&[0xFF, 0xFF, 0xFF]);
        f.skip(40);
        assert_eq!(f.read(8), 0);
        assert_eq!(f.bytes_used(), 6);
    }

    #[test]
    fn empty_and_zero_ended_streams_are_refused() {
        let mut pad = [0u8; 8];
        assert!(Backward::new(&[], &mut pad).is_err());
        let mut pad = [0u8; 8];
        assert!(Backward::new(&[5, 0], &mut pad).is_err());
    }
}
