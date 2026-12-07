// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The bit writer every encoded stream goes through.
//!
//! Bits go in least significant first, so a table description written with
//! it reads forward, and a stream closed with [`Writer::finish`] reads
//! backward from its end mark, last bits first.

/// A little-endian bit writer appending to a byte vector.
pub(crate) struct Writer<'a> {
    out: &'a mut Vec<u8>,
    acc: u64,
    bits: u32,
}

impl<'a> Writer<'a> {
    pub(crate) fn new(out: &'a mut Vec<u8>) -> Self {
        Writer { out, acc: 0, bits: 0 }
    }

    /// Append the low `n` bits of `v`, `n` at most 32.
    #[inline(always)]
    pub(crate) fn add(&mut self, v: u64, n: u32) {
        debug_assert!(n <= 32 && (n == 32 || v >> n == 0));
        self.acc |= v << self.bits;
        self.bits += n;
        if self.bits >= 32 {
            self.out.extend_from_slice(&(self.acc as u32).to_le_bytes());
            self.acc >>= 32;
            self.bits -= 32;
        }
    }

    /// Write out what is left, padded with zeros to a whole byte.
    pub(crate) fn flush(mut self) {
        while self.bits > 0 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.bits = self.bits.saturating_sub(8);
        }
    }

    /// Close a backward stream with a 1 bit marking its end, then the
    /// padding.
    pub(crate) fn finish(mut self) {
        self.add(1, 1);
        self.flush();
    }
}

/// A bit writer into a slice sized beforehand, for a stream whose length is
/// bounded. Bits gather in a word, and [`Packed::store`] writes the whole word
/// and moves on by its whole bytes, testing neither room nor count; the
/// caller stores before the word could pass 63 bits.
pub(crate) struct Packed<'a> {
    buf: &'a mut [u8],
    pos: usize,
    acc: u64,
    bits: u32,
}

impl<'a> Packed<'a> {
    pub(crate) fn new(buf: &'a mut [u8]) -> Self {
        Packed { buf, pos: 0, acc: 0, bits: 0 }
    }

    /// Append the low `n` bits of `v`.
    #[inline(always)]
    pub(crate) fn add(&mut self, v: u64, n: u32) {
        debug_assert!(self.bits + n <= 63 && v >> n == 0);
        self.acc |= v << self.bits;
        self.bits += n;
    }

    /// Write the word, leaving at most 7 bits held.
    #[inline(always)]
    pub(crate) fn store(&mut self) {
        self.buf[self.pos..self.pos + 8].copy_from_slice(&self.acc.to_le_bytes());
        self.pos += (self.bits >> 3) as usize;
        self.acc >>= self.bits & !7;
        self.bits &= 7;
    }

    /// Close a backward stream with a 1 bit marking its end and return its
    /// length in bytes.
    pub(crate) fn finish(mut self) -> usize {
        self.add(1, 1);
        self.store();
        self.pos + usize::from(self.bits > 0)
    }
}
