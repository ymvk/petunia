// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The entropy-coded data reader (T.81 F.2.2.5).
//!
//! Bits are read most significant first through a 64-bit buffer whose top
//! `count` bits are the next ones in the stream; the bits below are zero. A
//! `0xFF 0x00` pair is a data byte of `0xFF`. Any other byte after `0xFF` (fill
//! `0xFF` bytes aside) is a marker, where reading stops and the buffer is
//! padded with zero bits, as a decoder must do at a marker. Zero bits padded
//! in because the data ended are counted, so a caller can tell a stream that
//! was cut short.

use crate::Error;

pub(crate) struct Bits<'a> {
    data: &'a [u8],
    /// The next byte to load.
    pos: usize,
    buf: u64,
    count: u32,
    /// The marker byte reading stopped at, and the index just past it.
    marker: Option<(u8, usize)>,
    /// Zero bits padded in at a marker or the end of the data.
    padded: u32,
    /// Of those, the ones padded in because the data ended with no marker.
    eof: u32,
    /// Whether an earlier restart interval consumed padded bits, or a decoder
    /// reported a fault, either a rule a lenient decode steps over.
    fault: bool,
}

impl<'a> Bits<'a> {
    /// A reader over `data`, starting at `pos`.
    pub(crate) fn new(data: &'a [u8], pos: usize) -> Self {
        Bits { data, pos, buf: 0, count: 0, marker: None, padded: 0, eof: 0, fault: false }
    }

    /// Top up the buffer to at least 57 bits.
    #[inline(always)]
    pub(crate) fn refill(&mut self) {
        if self.count < 57 {
            self.fill();
        }
    }

    fn fill(&mut self) {
        let room = ((64 - self.count) >> 3) as usize;
        if self.marker.is_none()
            && let Some(w) = self.data.get(self.pos..self.pos + 8)
        {
            let w = u64::from_be_bytes(w.try_into().unwrap());
            // No 0xFF byte among the eight: take as many whole bytes as fit.
            if !has_ff(w) {
                self.buf |= w >> self.count;
                self.pos += room;
                self.count += (room as u32) * 8;
                if self.count < 64 {
                    self.buf &= !(u64::MAX >> self.count);
                }
                return;
            }
        }
        for _ in 0..room {
            let byte = self.next_byte();
            self.buf |= u64::from(byte) << (56 - self.count);
            self.count += 8;
        }
    }

    /// The next data byte, or a padding zero at a marker or the end.
    fn next_byte(&mut self) -> u8 {
        if self.marker.is_some() {
            self.padded += 8;
            return 0;
        }
        if self.pos >= self.data.len() {
            self.padded += 8;
            self.eof += 8;
            return 0;
        }
        let b = self.data[self.pos];
        if b != 0xFF {
            self.pos += 1;
            return b;
        }
        let mut q = self.pos + 1;
        while q < self.data.len() && self.data[q] == 0xFF {
            q += 1;
        }
        match self.data.get(q) {
            Some(0x00) => {
                self.pos = q + 1;
                0xFF
            }
            Some(&m) => {
                self.marker = Some((m, q + 1));
                self.padded += 8;
                0
            }
            None => {
                self.pos = self.data.len();
                self.padded += 8;
                self.eof += 8;
                0
            }
        }
    }

    /// The next `n` bits (1 to 32) without consuming them.
    #[inline(always)]
    pub(crate) fn peek(&self, n: u32) -> u32 {
        (self.buf >> (64 - n)) as u32
    }

    /// Drop `n` bits, at most the buffered count.
    #[inline(always)]
    pub(crate) fn consume(&mut self, n: u32) {
        self.buf <<= n;
        self.count -= n;
    }

    /// The next `n` bits (0 to 16) as an unsigned value.
    #[inline(always)]
    pub(crate) fn get(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek(n);
        self.consume(n);
        v
    }

    /// The buffered bits, copied out.
    #[inline(always)]
    pub(crate) fn window(&self) -> Window {
        Window { buf: self.buf, count: self.count }
    }

    /// Hand back bits taken with [`Bits::window`].
    #[inline(always)]
    pub(crate) fn put(&mut self, w: Window) {
        self.buf = w.buf;
        self.count = w.count;
    }

    /// Run `f` with the buffered bits taken out as a [`Window`], putting them
    /// back after, however `f` returns.
    #[inline(always)]
    pub(crate) fn with_window<T>(&mut self, f: impl FnOnce(&mut Self, &mut Window) -> T) -> T {
        let mut w = self.window();
        let r = f(self, &mut w);
        self.put(w);
        r
    }

    /// `w` with at least 32 bits, enough for a Huffman code and the magnitude
    /// bits that follow it. Below that it is topped up to 57 or more.
    #[inline(always)]
    pub(crate) fn refill_window(&mut self, w: Window) -> Window {
        if w.count >= 32 {
            return w;
        }
        // Eight bytes with no 0xFF among them, before any marker, go in whole
        // here; the rest take the byte-by-byte path.
        if self.marker.is_none()
            && let Some(b) = self.data.get(self.pos..self.pos + 8)
        {
            let x = u64::from_be_bytes(b.try_into().unwrap());
            if !has_ff(x) {
                let room = (64 - w.count) >> 3;
                let count = w.count + room * 8;
                let buf = (w.buf | x >> w.count) & !u64::MAX.checked_shr(count).unwrap_or(0);
                self.pos += room as usize;
                return Window { buf, count };
            }
        }
        self.put(w);
        self.fill();
        self.window()
    }

    /// Whether decoding has consumed bits past the end of the data, which a
    /// stream that ends without a marker reaches when it is cut short.
    pub(crate) fn ran_out(&self) -> bool {
        self.eof > self.count
    }

    /// Whether the data broke a rule that a strict decode refuses and a lenient
    /// one steps over. That is padded bits consumed at a marker or the end, in
    /// this restart interval or an earlier one, or a fault a decoder recorded
    /// with [`Bits::fault`].
    pub(crate) fn faulted(&self) -> bool {
        self.fault || self.padded > self.count
    }

    /// Mark the end of a scan's or restart interval's coded data, recording a
    /// fault when data is left before the next marker. Past the consumed bits
    /// the buffer may hold the rest of the last byte (whatever its padding),
    /// whole bytes of one-bit padding (some encoders pad with a stuffed 0xFF),
    /// and zeros padded in at a marker.
    pub(crate) fn finish(&mut self) {
        let left = self.count.saturating_sub(self.padded);
        let whole = left / 8 * 8;
        if whole > 0 && (self.buf << (left % 8)) >> (64 - whole) != u64::MAX >> (64 - whole) {
            self.fault = true;
        }
        if self.marker.is_none() && self.pos < self.data.len() {
            // The next byte must start the marker, after any fill bytes.
            let rest = &self.data[self.pos..];
            let marker = rest[0] == 0xFF && rest.iter().find(|&&b| b != 0xFF).is_none_or(|&b| b != 0x00);
            self.fault |= !marker;
        }
    }

    /// Record a fault in the coded data, such as a run past the end of a block.
    pub(crate) fn fault(&mut self) {
        self.fault = true;
    }

    /// Restart (T.81 F.2.2.5 and E.2.4), dropping the buffered bits and
    /// stepping past the next restart marker. Returns `false` when the next marker is not a
    /// restart marker, which a lenient caller treats as the end of the data.
    pub(crate) fn restart(&mut self) -> Result<bool, Error> {
        self.finish();
        self.fault = self.faulted();
        self.buf = 0;
        self.count = 0;
        self.padded = 0;
        self.eof = 0;
        let (m, after) = match self.marker.take() {
            Some(found) => found,
            None => match self.find_marker() {
                Some(found) => found,
                None => return Ok(false),
            },
        };
        if (0xD0..=0xD7).contains(&m) {
            self.pos = after;
            return Ok(true);
        }
        // Not a restart: keep it for the caller.
        self.marker = Some((m, after));
        Ok(false)
    }

    /// The index of the `0xFF` starting the marker reading stopped at, or else
    /// the next marker after the read position, or the end of the data.
    pub(crate) fn marker_start(&mut self) -> usize {
        if let Some((_, after)) = self.marker {
            return after - 2;
        }
        match self.find_marker() {
            Some((_, after)) => after - 2,
            None => self.data.len(),
        }
    }

    /// The next marker at or after the read position, skipping stuffed bytes.
    fn find_marker(&mut self) -> Option<(u8, usize)> {
        let mut i = self.pos;
        while i + 1 < self.data.len() {
            if self.data[i] == 0xFF {
                let mut q = i + 1;
                while q < self.data.len() && self.data[q] == 0xFF {
                    q += 1;
                }
                match self.data.get(q) {
                    Some(0x00) => i = q + 1,
                    Some(&m) => return Some((m, q + 1)),
                    None => return None,
                }
            } else {
                i += 1;
            }
        }
        self.pos = self.data.len();
        None
    }
}

/// The buffered bits of a [`Bits`] as a value, so a hot loop keeps them in
/// registers. Kept in the reader's own fields, they would be memory that
/// every call to the refill pins there.
#[derive(Clone, Copy)]
pub(crate) struct Window {
    buf: u64,
    count: u32,
}

impl Window {
    /// The next `n` bits (1 to 32) without consuming them.
    #[inline(always)]
    pub(crate) fn peek(&self, n: u32) -> u32 {
        (self.buf >> (64 - n)) as u32
    }

    /// Drop `n` bits, at most the buffered count.
    #[inline(always)]
    pub(crate) fn consume(&mut self, n: u32) {
        self.buf <<= n;
        self.count -= n;
    }

    /// Drop as many bits as the low six bits of `e` count, whatever its other
    /// bits hold. A shift by a register already masks the count to six bits,
    /// so the table entry goes to the shift with no mask on the critical path.
    #[inline(always)]
    pub(crate) fn consume_low(&mut self, e: u32) {
        self.buf = self.buf.wrapping_shl(e);
        self.count -= e & 63;
    }

    /// The next `n` bits (0 to 16) as an unsigned value.
    #[inline(always)]
    pub(crate) fn get(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek(n);
        self.consume(n);
        v
    }

    /// Buffered bits.
    #[inline(always)]
    pub(crate) fn count(&self) -> u32 {
        self.count
    }
}

/// Whether any byte of `w` is 0xFF.
#[inline(always)]
fn has_ff(w: u64) -> bool {
    let x = !w;
    x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080 != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stuffed_bytes_and_markers() {
        // 0xAB, a stuffed 0xFF, 0x12, then RST3 and one more byte.
        let data = [0xAB, 0xFF, 0x00, 0x12, 0xFF, 0xD3, 0x77];
        let mut b = Bits::new(&data, 0);
        b.refill();
        assert_eq!(b.get(8), 0xAB);
        assert_eq!(b.get(8), 0xFF);
        assert_eq!(b.get(8), 0x12);
        // Padding past a marker reads as zeros and is not running out.
        assert_eq!(b.get(16), 0);
        assert!(!b.ran_out());
        assert!(b.restart().unwrap());
        b.refill();
        assert_eq!(b.get(8), 0x77);
    }

    #[test]
    fn the_fast_refill_agrees_with_the_byte_path() {
        let data: Vec<u8> = (0..64u32).map(|i| (i * 37 + 5) as u8 % 0xF0).collect();
        let mut b = Bits::new(&data, 0);
        let mut got = Vec::new();
        for _ in 0..data.len() * 8 / 13 {
            b.refill();
            got.push(b.get(13));
        }
        let mut want = Vec::new();
        let mut acc = 0u64;
        let mut n = 0;
        for &x in &data {
            acc = acc << 8 | u64::from(x);
            n += 8;
            while n >= 13 {
                want.push(((acc >> (n - 13)) & 0x1FFF) as u32);
                n -= 13;
            }
        }
        assert_eq!(got, want[..got.len()]);
    }

    #[test]
    fn running_out_at_the_end_of_the_data() {
        let mut b = Bits::new(&[0x12, 0x34], 0);
        b.refill();
        assert_eq!(b.get(16), 0x1234);
        assert!(!b.ran_out());
        assert_eq!(b.get(1), 0);
        assert!(b.ran_out());
    }

    #[test]
    fn fill_bytes_before_a_marker() {
        let data = [0x01, 0xFF, 0xFF, 0xFF, 0xD0, 0x02];
        let mut b = Bits::new(&data, 0);
        b.refill();
        assert_eq!(b.get(8), 1);
        assert!(b.restart().unwrap());
        b.refill();
        assert_eq!(b.get(8), 2);
    }

    #[test]
    fn has_ff_finds_every_lane() {
        for lane in 0..8 {
            let w = 0x1122_3344_5566_7788u64 | (0xFFu64 << (lane * 8));
            assert!(has_ff(w));
        }
        assert!(!has_ff(0x1122_3344_5566_77FE));
        assert!(!has_ff(0));
    }
}
