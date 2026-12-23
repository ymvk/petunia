// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The lossless bit reader: least significant bit first.
//!
//! Bits sit in a 64-bit word, the next one lowest. A refill tops the word up
//! to at least 56 bits from an unaligned eight-byte load. Near the end of the
//! input it loads zero bytes instead and counts them, so a stream that reads
//! past its end is caught by [`Bits::overran`] rather than at every read.
x86_v3_items! {
#[derive(Clone, Copy)]
pub(crate) struct Bits<'a> {
    /// The bytes not yet loaded.
    rest: &'a [u8],
    word: u64,
    /// Valid bits in `word`.
    held: u32,
    /// Zero bytes loaded past the end of `data`.
    padded: u64,
    /// Bits a stream may read past its end: a stream shorter than eight bytes
    /// reads as if padded with zeros to eight, as the format's reference
    /// decoder reads it.
    slack: u64,
}

impl<'a> Bits<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        let slack = 64u64.saturating_sub(data.len() as u64 * 8);
        let mut bits = Bits { rest: data, word: 0, held: 0, padded: 0, slack };
        bits.refill();
        bits
    }

    /// Top the word up to at least 56 valid bits. All of it inline, the
    /// tail near the end of the data too, so a copy of the reader in locals
    /// can stay in registers.
    #[inline(always)]
    pub(crate) fn refill(&mut self) {
        if let Some(chunk) = self.rest.first_chunk::<8>() {
            // Place the eight bytes above the bits held. The whole bytes that
            // land below the word's top bit count as taken, which leaves 56 to
            // 63 bits held: the same count as setting the bits of 56.
            self.word |= u64::from_le_bytes(*chunk) << self.held;
            // At most seven bytes are taken, as `held` is under 64; the `% 8`
            // says so, which lets the bound check on `rest` go.
            self.rest = &self.rest[(63 - self.held as usize) / 8 % 8..];
            self.held |= 56;
            return;
        }
        while self.held <= 56 {
            let byte = match self.rest.split_first() {
                Some((&b, after)) => {
                    self.rest = after;
                    b
                }
                None => {
                    self.padded += 1;
                    0
                }
            };
            self.word |= u64::from(byte) << self.held;
            self.held += 8;
        }
    }

    /// The whole word, for table lookups that mask it themselves.
    #[inline(always)]
    pub(crate) fn word(&self) -> u64 {
        self.word
    }

    /// Drop `n` bits; the caller has refilled for them.
    #[inline(always)]
    pub(crate) fn consume(&mut self, n: u32) {
        self.word >>= n;
        self.held = self.held.wrapping_sub(n);
    }

    /// Drop the `n` bits a table entry `e` gives in its low six bits, the
    /// rest of the low byte being zero.
    #[inline(always)]
    pub(crate) fn consume_entry(&mut self, e: u32, n: u32) {
        self.word >>= e & 63;
        self.held = self.held.wrapping_sub(n);
    }

    /// Valid bits in the word.
    #[cfg(test)]
    pub(crate) fn held(&self) -> u32 {
        self.held
    }

    /// Read `n <= 32` bits, the first read lowest.
    #[inline(always)]
    pub(crate) fn read(&mut self, n: u32) -> u32 {
        if n > self.held {
            self.refill();
        }
        let value = (self.word & ((1u64 << n) - 1)) as u32;
        self.consume(n);
        value
    }

    /// Whether more bits were consumed than the input holds, beyond the slack
    /// a short stream has.
    #[inline(always)]
    pub(crate) fn overran(&self) -> bool {
        u64::from(self.held) + self.slack < self.padded * 8
    }
}

#[cfg(test)]
mod tests {
    use super::Bits;

    #[test]
    fn reads_least_significant_bit_first() {
        let data = [0b1010_1100u8, 0xff, 0x01];
        let mut b = Bits::new(&data);
        assert_eq!(b.read(2), 0b00);
        assert_eq!(b.read(3), 0b011);
        assert_eq!(b.read(3), 0b101);
        assert_eq!(b.read(9), 0x1ff);
        assert_eq!(b.read(7), 0);
        // A three-byte stream reads zeros up to 64 bits before it overruns.
        assert_eq!(b.read(24), 0);
        assert_eq!(b.read(16), 0);
        assert!(!b.overran());
        assert_eq!(b.read(1), 0);
        assert!(b.overran());
    }

    #[test]
    fn long_inputs_refill_from_whole_words() {
        let data: Vec<u8> = (0..64u8).collect();
        let mut b = Bits::new(&data);
        for expect in 0..64u32 {
            assert_eq!(b.read(8), expect);
        }
        assert!(!b.overran());
        b.read(1);
        assert!(b.overran());
    }
}
}
