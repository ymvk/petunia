// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The boolean entropy decoder of the lossy format (RFC 6386, section 7).
//!
//! A decision's split is the RFC's, and the range lies from 128 to 255
//! between decisions. On x86_64 the range is held 24 bits up, so that one
//! multiply gives an outcome's range 32 bits up, which its own leading zeros
//! double back above 127, and decisions whose outcome is only a value work
//! out both outcomes and keep one. Elsewhere, where a multiply-add and a
//! one-cycle leading-zero count leave that nothing to gain, the range is
//! held whole and every decision is a plain one.
//!
//! Loaded bits gather in a 64-bit accumulator, the newest lowest, and a
//! decision reads the window of them that starts `below` bits up: the bits
//! loaded but not yet shifted out, less eight. Loads take seven bytes while
//! eight are left, then one at a time, so that even a damaged partition,
//! whose window can outgrow a byte, decodes as the format's reference
//! decoder decodes it.
//!
//! The input ends where its partition does. Past it the decoder loads one
//! zero byte and marks the partition exhausted, at the moment a decision
//! starts with fewer than eight bits loaded and nothing left to load. That is
//! when the reference decoder gives up on a frame, and a decode that ends
//! with an exhausted partition fails the same way.

x86_v3_items! {
#[derive(Clone, Copy)]
pub(crate) struct BoolReader<'a> {
    /// The bytes not yet loaded.
    rest: &'a [u8],
    /// Loaded bits, the newest lowest.
    acc: u64,
    /// Where a decision's window starts in `acc`: negative while fewer than
    /// eight unread bits are loaded.
    below: i32,
    /// The range: 24 bits up on x86_64, whole elsewhere.
    range: Range,
    exhausted: bool,
}

/// How the range is held, and where it sits in [`BoolReader::range`].
#[cfg(target_arch = "x86_64")]
type Range = u64;
#[cfg(target_arch = "x86_64")]
const UP: u32 = 24;
#[cfg(not(target_arch = "x86_64"))]
type Range = u32;
#[cfg(not(target_arch = "x86_64"))]
const UP: u32 = 0;

impl<'a> BoolReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        let mut reader = BoolReader { rest: data, acc: 0, below: -8, range: 255 << UP, exhausted: false };
        reader.load();
        reader
    }

    /// Whether a decision started past the end of the data.
    pub(crate) fn exhausted(&self) -> bool {
        self.exhausted
    }

    /// Load more bits under the window. All of it inline, even the rare
    /// tail, so the reader's state can stay in registers.
    #[inline(always)]
    fn load(&mut self) {
        if let Some(eight) = self.rest.first_chunk::<8>() {
            // Seven bytes, the first highest.
            self.acc = self.acc << 56 | u64::from_be_bytes(*eight) >> 8;
            (self.rest, self.below) = (&self.rest[7..], self.below + 56);
            return;
        }
        match self.rest.split_first() {
            Some((&byte, after)) => {
                self.acc = self.acc << 8 | u64::from(byte);
                (self.rest, self.below) = (after, self.below + 8);
            }
            // Zeros past the end. Needing one marks the partition exhausted,
            // which fails the frame, so what is read after it never shows.
            None => {
                self.acc <<= 8;
                self.below += 8;
                self.exhausted = true;
            }
        }
    }

    /// The window a decision reads, as 32 bits hold it, and where it starts.
    #[inline(always)]
    fn window(&mut self) -> (u32, u32) {
        if self.below < 0 {
            self.load();
        }
        let at = self.below as u32;
        ((self.acc >> at) as u32, at)
    }

    /// An unsigned `n`-bit value, most significant bit first.
    pub(crate) fn literal(&mut self, n: u32) -> u32 {
        let mut v = 0;
        for _ in 0..n {
            v = v << 1 | u32::from(self.bit(128));
        }
        v
    }

    /// An `n`-bit magnitude followed by its sign.
    pub(crate) fn signed_literal(&mut self, n: u32) -> i32 {
        let v = self.literal(n) as i32;
        if self.bit(128) { -v } else { v }
    }

    /// A flag, then, when it is set, a signed `n`-bit value; else zero.
    pub(crate) fn flagged_signed(&mut self, n: u32) -> i32 {
        if self.bit(128) { self.signed_literal(n) } else { 0 }
    }
}

/// The reader's arithmetic on x86_64: the range 24 bits up.
#[cfg(target_arch = "x86_64")]
impl BoolReader<'_> {
    /// Make the range a decision leaves, `held` 32 bits up over bits that do
    /// not count, the range again. Its leading zeros shift it to the top of
    /// 32 bits, which is the range 24 bits up and doubled back above 127;
    /// the zeros past 24 are the doublings, and the window moves down as
    /// many bits.
    #[inline(always)]
    fn renormalise(&mut self, held: u64) {
        let zeros = held.leading_zeros();
        self.range = (held >> 32) << zeros;
        self.below -= zeros as i32 - UP as i32;
    }

    /// Decode one decision whose probability of zero is `prob / 256`.
    #[inline(always)]
    pub(crate) fn bit(&mut self, prob: u8) -> bool {
        let (window, at) = self.window();
        // Each outcome's range comes from one multiply of the range as it is
        // held, 32 bits up over a remainder: for a zero the split, RFC 6386's
        // `1 + ((range - 1) * prob >> 8)`, and for a one what lies above it,
        // `((range - 1) * (256 - prob) + 255) >> 8`.
        let p = u64::from(prob);
        let zero = self.range * p + ((256 - p) << UP);
        let split = (zero >> 32) as u32;
        if window >= split {
            self.acc -= u64::from(split) << at;
            self.renormalise(self.range * (256 - p) + (p << UP) - (1 << UP));
            true
        } else {
            self.renormalise(zero);
            false
        }
    }

    /// Decode a decision whose outcome is only a value, such as an extra
    /// bit of a coefficient's magnitude: both outcomes' ranges are made and
    /// one kept, so there is no branch to mispredict.
    #[inline(always)]
    pub(crate) fn value_bit(&mut self, prob: u8) -> u32 {
        self.decide_both(u64::from(prob), u64::MAX)
    }

    /// [`Self::value_bit`], made only when `live`. Otherwise it decides zero
    /// and leaves the reader as it was: a probability of 256 makes the split
    /// the whole range, which then stands unshifted. It must come just
    /// before a decision that is always made, which loads as it would have.
    #[inline(always)]
    pub(crate) fn value_bit_if(&mut self, live: bool, prob: u8) -> u32 {
        let p = if live { u64::from(prob) } else { 256 };
        self.decide_both(p, u64::from(live).wrapping_neg())
    }

    /// A decision against `p` from 0 to 256 with no branch, a one taken only
    /// under `live`, all ones.
    #[inline(always)]
    fn decide_both(&mut self, p: u64, live: u64) -> u32 {
        let (window, at) = self.window();
        let zero = self.range * p + ((256 - p) << UP);
        let one = self.range * (256 - p) + (p << UP) - (1 << UP);
        let split = (zero >> 32) as u32;
        let mask = u64::from(window >= split).wrapping_neg() & live;
        let (z0, z1) = (zero.leading_zeros(), one.leading_zeros());
        let (r0, r1) = ((zero >> 32) << z0, (one >> 32) << z1);
        self.acc -= (u64::from(split) << at) & mask;
        self.range = r0 ^ ((r0 ^ r1) & mask);
        let zeros = z0 ^ ((z0 ^ z1) & mask as u32);
        self.below -= zeros as i32 - UP as i32;
        (mask & 1) as u32
    }

    /// Decode a coefficient's sign, an even-odds decision, as whether it is
    /// negative. Its outcome follows no pattern, so it takes no branch: both
    /// ranges are formed and the outcome picks one. The outcome is the sign
    /// of the window less the split as a 32-bit difference, which matches the
    /// reference decoder on a damaged partition's oversized window and is a
    /// plain comparison on any other. The split is the range halved and
    /// rounded up. Either half doubled back is the range rounded to even:
    /// down after a one, up after a zero, so the new range is the range, or
    /// the range plus one, with its lowest bit cleared. A range of 255 would
    /// round up to 256, but a sign always follows the decisions that named
    /// its token, and no decision leaves a range of 255.
    #[inline(always)]
    pub(crate) fn negative(&mut self) -> bool {
        debug_assert!(self.range < 255 << UP, "a range of 255 would round up to 256");
        let (window, at) = self.window();
        let up = self.range + (1 << UP);
        let split = (up >> (UP + 1)) as u32;
        let one = (window.wrapping_sub(split) as i32) >= 0;
        self.acc -= (u64::from(split) << at) & u64::from(one).wrapping_neg();
        self.range = if one { self.range } else { up } & (0xfe << UP);
        self.below -= 1;
        one
    }
}

/// The reader's arithmetic elsewhere: the range whole.
#[cfg(not(target_arch = "x86_64"))]
impl BoolReader<'_> {
    /// Apply a decision against `split` made on the window at `at`: take the
    /// split off the window and the range for a one, keep the split as the
    /// range for a zero, then double the range back above 127, the window
    /// moving down as many bits.
    #[inline(always)]
    fn settle(&mut self, at: u32, split: u32, one: bool) -> bool {
        let range = if one {
            self.acc -= u64::from(split) << at;
            self.range - split
        } else {
            split
        };
        let shift = range.leading_zeros() - 24;
        self.range = range << shift;
        self.below -= shift as i32;
        one
    }

    /// Decode one decision whose probability of zero is `prob / 256`.
    #[inline(always)]
    pub(crate) fn bit(&mut self, prob: u8) -> bool {
        let (window, at) = self.window();
        // RFC 6386's split, `1 + ((range - 1) * prob >> 8)`, with the one
        // folded in before the shift.
        let prob = u32::from(prob);
        let split = (self.range * prob + (256 - prob)) >> 8;
        self.settle(at, split, window >= split)
    }

    /// Decode a decision whose outcome is only a value, such as an extra
    /// bit of a coefficient's magnitude: here a plain decision.
    #[inline(always)]
    pub(crate) fn value_bit(&mut self, prob: u8) -> u32 {
        u32::from(self.bit(prob))
    }

    /// [`Self::value_bit`], made only when `live`; otherwise zero, and the
    /// reader is left as it was.
    #[inline(always)]
    pub(crate) fn value_bit_if(&mut self, live: bool, prob: u8) -> u32 {
        if live { self.value_bit(prob) } else { 0 }
    }

    /// Decode a coefficient's sign, an even-odds decision, as whether it is
    /// negative. Its outcome follows no pattern, so it takes no branch: both
    /// ranges are formed and the outcome picks one. The outcome is the sign
    /// of the window less the split as a 32-bit difference, which matches the
    /// reference decoder on a damaged partition's oversized window and is a
    /// plain comparison on any other. The split is the range halved and
    /// rounded up, and the part kept, a half of the range, takes one doubling
    /// to be back in place. A range of 255 would double to 256, but a sign
    /// always follows the decisions that named its token, and no decision
    /// leaves a range of 255.
    #[inline(always)]
    pub(crate) fn negative(&mut self) -> bool {
        debug_assert!(self.range < 255, "a range of 255 would double to 256");
        let (window, at) = self.window();
        let split = 1 + ((self.range - 1) >> 1);
        let one = (window.wrapping_sub(split) as i32) >= 0;
        self.acc -= (u64::from(split) << at) & u64::from(one).wrapping_neg();
        self.range = 2 * if one { self.range - split } else { split };
        self.below -= 1;
        one
    }
}

#[cfg(test)]
mod tests {
    use super::BoolReader;

    /// The format's reference decoder, decision by decision.
    struct Reference<'a> {
        input: &'a [u8],
        at: usize,
        range: u32,
        value: u32,
        count: u32,
        /// Every shift so far.
        shifts: u64,
    }

    impl<'a> Reference<'a> {
        fn new(input: &'a [u8]) -> Self {
            let byte = |i: usize| u32::from(input.get(i).copied().unwrap_or(0));
            let value = (byte(0) << 8) | byte(1);
            Reference { input, at: 2, range: 255, value, count: 0, shifts: 0 }
        }

        fn bit(&mut self, prob: u8) -> bool {
            let split = 1 + (((self.range - 1) * u32::from(prob)) >> 8);
            let big = split << 8;
            let one = self.value >= big;
            if one {
                self.range -= split;
                self.value -= big;
            } else {
                self.range = split;
            }
            while self.range < 128 {
                self.value <<= 1;
                self.range <<= 1;
                self.count += 1;
                self.shifts += 1;
                if self.count == 8 {
                    self.count = 0;
                    if let Some(&b) = self.input.get(self.at) {
                        self.value |= u32::from(b);
                        self.at += 1;
                    }
                }
            }
            one
        }
    }

    #[test]
    fn matches_the_reference_decoder() {
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let data: Vec<u8> = (0..4000).map(|_| next() as u8).collect();
        let mut fast = BoolReader::new(&data);
        let mut slow = Reference::new(&data);
        for i in 0..20_000 {
            let prob = (next() % 255 + 1) as u8;
            if i % 7 == 3 {
                assert_eq!(fast.negative(), slow.bit(128), "sign decision {i}");
            } else {
                assert_eq!(fast.bit(prob), slow.bit(prob), "decision {i}, probability {prob}");
            }
        }
        assert!(!fast.exhausted());
    }

    #[test]
    fn every_decision_form_matches_the_reference_decoder() {
        let mut state = 0x0bad_5eed_1234_9876u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let data: Vec<u8> = (0..4000).map(|_| next() as u8).collect();
        let mut fast = BoolReader::new(&data);
        let mut slow = Reference::new(&data);
        // A plain decision first, as a token's decisions come before its sign.
        assert_eq!(fast.bit(128), slow.bit(128));
        for i in 0..30_000 {
            // Every probability, zero included.
            let prob = next() as u8;
            match next() % 6 {
                0 => assert_eq!(fast.bit(prob), slow.bit(prob), "decision {i}, probability {prob}"),
                1 => assert_eq!(fast.bit(prob), slow.bit(prob), "decision {i}, probability {prob}"),
                2 => assert_eq!(fast.value_bit(prob) == 1, slow.bit(prob), "value decision {i}, probability {prob}"),
                3 => assert_eq!(fast.value_bit_if(true, prob) == 1, slow.bit(prob), "live decision {i}, probability {prob}"),
                // Not made: the reference reads nothing, and both must stay in step.
                4 => assert_eq!(fast.value_bit_if(false, prob), 0, "skipped decision {i}"),
                _ => assert_eq!(fast.negative(), slow.bit(128), "sign decision {i}"),
            }
        }
        assert!(!fast.exhausted());
    }

    #[test]
    fn a_skipped_decision_before_a_made_one_keeps_exhaustion() {
        // As below, with a decision that is not made before about a third of
        // the made ones, up to and past the end of the data.
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for len in 0..24usize {
            for _ in 0..40 {
                let mut data: Vec<u8> = (0..len).map(|_| next() as u8).collect();
                if let Some(first) = data.first_mut() {
                    *first = (*first).min(254);
                }
                let mut fast = BoolReader::new(&data);
                let mut slow = Reference::new(&data);
                let limit = 8 * len as i64 - 8;
                let mut want = 0 > limit;
                for i in 0..120 {
                    want |= slow.shifts as i64 > limit;
                    if next() % 3 == 0 {
                        assert_eq!(fast.value_bit_if(false, next() as u8), 0);
                    }
                    let prob = (next() % 255 + 1) as u8;
                    let (got, expected) = (fast.value_bit(prob) == 1, slow.bit(prob));
                    assert_eq!(fast.exhausted(), want, "length {len}, decision {i}");
                    if !want {
                        assert_eq!(got, expected, "length {len}, decision {i}");
                    }
                }
            }
        }
    }

    #[test]
    fn marks_a_partition_read_past_its_end() {
        let data = [0x55u8; 4];
        let mut b = BoolReader::new(&data);
        // Even odds consume about one bit each: 16 decisions stay inside.
        for _ in 0..16 {
            b.bit(128);
        }
        assert!(!b.exhausted());
        for _ in 0..16 {
            b.bit(128);
        }
        assert!(b.exhausted());
    }

    #[test]
    fn exhaustion_comes_when_a_decision_starts_past_the_data() {
        // The rule: exhausted once the reader starts, or a decision starts,
        // with more than `8 * len - 8` bits shifted out of a `len`-byte input.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for len in 0..24usize {
            for _ in 0..40 {
                // A first byte below 255, as every encoder writes: the window
                // then never outgrows the range, the case the reference models.
                let mut data: Vec<u8> = (0..len).map(|_| next() as u8).collect();
                if let Some(first) = data.first_mut() {
                    *first = (*first).min(254);
                }
                let mut fast = BoolReader::new(&data);
                let mut slow = Reference::new(&data);
                let limit = 8 * len as i64 - 8;
                let mut want = 0 > limit;
                assert_eq!(fast.exhausted(), want, "length {len} at the start");
                for i in 0..120 {
                    want |= slow.shifts as i64 > limit;
                    let prob = (next() % 255 + 1) as u8;
                    let (got, expected) = (fast.bit(prob), slow.bit(prob));
                    assert_eq!(fast.exhausted(), want, "length {len}, decision {i}");
                    if !want {
                        assert_eq!(got, expected, "length {len}, decision {i}");
                    }
                }
            }
        }
    }
}
}
