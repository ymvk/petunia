// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! High-Throughput (HT) JPEG 2000 block decoding, from clause 7 of ITU-T T.814
//! (2019) | ISO/IEC 15444-15.
//!
//! HT replaces *only* the Tier-1 block coder of Part 1. The MQ arithmetic
//! coder is swapped for a combination of variable-length coding, an adaptive
//! run-length coder (MEL), and simple little-endian bit-packing. Everything
//! else in [`crate`] (DWT, quantization, MCT, packet/precinct parsing,
//! geometry) is reused unchanged, so this module produces the same signed
//! coefficient grid ([`crate::ebcot::CodeblockOutput`]) that `ebcot` does for
//! the MQ path, and `decode` dispatches per code-block on the HT flag.
//!
//! # Provenance
//!
//! Implemented from the normative specification (ITU-T T.814, textually
//! identical to ISO/IEC 15444-15 but published free by ITU-T). The MEL / VLC /
//! MagSgn state machines here are Rust transcriptions of the normative
//! pseudocode of clause 7; the tables (`MEL_E`, the CxtVLC tables of Annex C)
//! are transcriptions of normative table *data*, which is standard-dictated
//! and expected to match any conforming decoder.
//!
//! No other implementation was consulted. Correctness is established against
//! the conformance corpus and a differential comparison in the test harness,
//! which is where the comparison decoder is named and invoked.
//!
//! # What lives here
//!
//! The bit-stream recovery layer of clause 7.1, which every HT pass builds on.
//!
//! - `CleanupSegment`: the HT cleanup segment framing (§7.1.1): the suffix
//!   length `Scup`, prefix length `Pcup`, and the `modDcup` byte view.
//! - `MagSgnReader` (§7.1.2), `MelBitReader` (§7.1.3), `VlcReader`
//!   (§7.1.4) over the cleanup segment; `SigPropReader` (§7.1.5) and
//!   `MagRefReader` (§7.1.6) over the refinement segment.
//! - `MelDecoder`: the adaptive run-length symbol decoder (§7.3.3) and its
//!   `MEL_E` exponent table (Table 2).
//! - the U-VLC prefix / suffix / extension readers (§7.3.6) and the MagSgn
//!   value assembler (§7.3.8).
//!
//! Three passes run over it. The cleanup pass (quad scan §7.2, context
//! formation and CxtVLC decoding §7.3.4-7.3.5, predictor and exponent-bound
//! logic §7.3.7, the Annex C CxtVLC tables), then SigProp and MagRef
//! (§7.4-7.5).
//!
//! A block that carries the cleanup pass alone, without an ROI shift, is
//! decoded by `ht_cleanup` instead, in two scans over unstuffed streams; the
//! cleanup scan here is the reference it falls back to and is tested against.
//!
//! # A map of the byte-streams
//!
//! An HT cleanup segment (`Dcup`, `Lcup` bytes) is unpacked into three
//! bit-streams that share its bytes (§7.1.1, Figure 1).
//!
//! ```text
//!  byte 0                     Pcup                         Lcup-1
//!  |---------------------------|--------------------------------|
//!  | MagSgn  ->                | MEL ->        <- VLC           |
//!  |     (forward, LE)         | (fwd, BE)  (backward, LE)      |
//!  |<------- Pcup bytes -------|<---------- Scup bytes -------->|
//! ```
//!
//! MagSgn grows forward from byte 0 over the `Pcup`-byte prefix; MEL grows
//! forward from byte `Pcup`; VLC grows *backward* from the last byte. MEL and
//! VLC "meet" inside the shared `Scup`-byte suffix, and reads past the meeting
//! point synthesize `0xFF`. The readers below reproduce that exactly. A
//! refinement segment (`Dref`, `Lref` bytes) similarly carries SigProp forward
//! from byte 0 and MagRef backward from the end.

// The readers, decoders, and tables below are exercised by this module's own
// unit tests and will be consumed by the cleanup-pass orchestration landing in
// increment 2; until then they are dead to the rest of the crate.
#![allow(dead_code)]

x86_v3_items! {
use crate::error::{DecodeError, Result};
use crate::ht_tables::{self, CxtVlcMatch};

/// Largest legal `Scup` for an HT cleanup segment (§7.1.1). `Scup` is packed
/// into 12 bits (`16 * Dcup[Lcup-1] + (Dcup[Lcup-2] & 0x0F)`), but the spec
/// caps it at 4079.
const MAX_SCUP: usize = 4079;

/// Whether any byte of `word` is `b`.
#[inline(always)]
pub(crate) fn has_byte(word: u64, b: u8) -> bool {
    let x = word ^ (u64::from(b) * 0x0101_0101_0101_0101);
    (x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080) != 0
}

/// The low `n` bytes of `word`, `n` from 1 to 8.
#[inline(always)]
fn low_bytes(word: u64, n: u32) -> u64 {
    if n >= 8 { word } else { word & ((1u64 << (8 * n)) - 1) }
}

/// Framing of an HT cleanup segment (§7.1.1).
///
/// Holds the raw `Dcup` bytes plus the derived suffix length `Scup` and prefix
/// length `Pcup = Lcup - Scup`. The [`Self::mod_dcup`] accessor applies the
/// `modDcup` procedure, which (for the purpose of *reading*) treats the last
/// byte as `0xFF` and forces the low nibble of the second-last byte to all-ones
/// (these positions carry the `Scup` field, which the readers must skip).
pub(crate) struct CleanupSegment<'a> {
    dcup: &'a [u8],
    lcup: usize,
    scup: usize,
    pcup: usize,
}

impl<'a> CleanupSegment<'a> {
    /// Frame a cleanup segment, recovering `Scup`/`Pcup` from its last two
    /// bytes.
    ///
    /// Errors if the length or `Scup` violate the §7.1.1 constraints.
    pub(crate) fn new(dcup: &'a [u8]) -> Result<Self> {
        let lcup = dcup.len();
        if lcup < 2 {
            return Err(DecodeError::OutOfRange(format!(
                "HTJ2K HT cleanup segment length {lcup} < 2"
            )));
        }
        // Scup is read from the *original* last two bytes; modDcup only rewrites
        // reads, not this field-extraction.
        let scup = 16 * (dcup[lcup - 1] as usize) + (dcup[lcup - 2] as usize & 0x0F);
        if scup < 2 || scup > lcup.min(MAX_SCUP) {
            return Err(DecodeError::OutOfRange(format!(
                "HTJ2K HT cleanup Scup {scup} out of range [2, min(Lcup={lcup}, {MAX_SCUP})]"
            )));
        }
        Ok(Self { dcup, lcup, scup, pcup: lcup - scup })
    }

    pub(crate) fn lcup(&self) -> usize {
        self.lcup
    }
    pub(crate) fn scup(&self) -> usize {
        self.scup
    }
    pub(crate) fn pcup(&self) -> usize {
        self.pcup
    }

    /// The `modDcup` byte view (§7.1.1), which is `0xFF` for the last byte,
    /// the raw byte OR `0x0F` for the second-last, and otherwise the raw
    /// byte.
    #[inline]
    fn mod_dcup(&self, pos: usize) -> u32 {
        if pos == self.lcup - 1 {
            0xFF
        } else if pos == self.lcup - 2 {
            self.dcup[pos] as u32 | 0x0F
        } else {
            self.dcup[pos] as u32
        }
    }
}

/// MagSgn bit-stream reader (§7.1.2), reading forward and little-endian over
/// the first
/// `Pcup` bytes.
///
/// After a `0xFF` byte only 7 bits are taken from the next byte, whose
/// most-significant bit is a stuffing bit and must be 0.
#[cfg_attr(test, derive(Clone, Debug, PartialEq))]
pub(crate) struct MagSgnReader {
    /// Next byte to import.
    pos: usize,
    /// Last imported byte, which decides whether the next yields 7 bits.
    last: u32,
    /// Imported bits not yet consumed, first bit lowest.
    acc: u64,
    acc_bits: u32,
    /// Bits imported since the start.
    imported: u64,
    /// Where the first byte that violates the stream rules starts, in imported
    /// bits, or `u64::MAX`. Bytes are imported ahead of use, so the violation
    /// only counts once a bit of that byte is consumed, as a reader that
    /// imported a byte only when it needed a bit would see it.
    bad_from: u64,
    /// The stream asked for a value no valid one holds.
    failed: bool,
}

impl MagSgnReader {
    pub(crate) fn new() -> Self {
        Self {
            pos: 0,
            last: 0,
            acc: 0,
            acc_bits: 0,
            imported: 0,
            bad_from: u64::MAX,
            failed: false,
        }
    }

    /// Record that the stream asked for something no valid one does, so
    /// [`MagSgnReader::error`] reports it.
    pub(crate) fn fail(&mut self) {
        self.failed = true;
    }

    /// Bits consumed so far.
    pub(crate) fn consumed(&self) -> u64 {
        self.imported - u64::from(self.acc_bits)
    }

    /// Whether a consumed bit came from a byte that violates a stuffing
    /// constraint (`error()` in the spec, where behaviour is undefined).
    /// Consumption only grows, so callers check once, after decoding.
    pub(crate) fn error(&self) -> bool {
        self.failed || self.consumed() > self.bad_from
    }

    /// Import whole bytes until at least 57 bits are buffered.
    ///
    /// Eight bytes inside the prefix, none of them `0xFF` and none following
    /// one, yield 8 bits each and cannot break the stuffing rule, so they go
    /// in with one load; everything else takes [`Self::refill_by_bytes`].
    fn refill(&mut self, seg: &CleanupSegment) {
        if self.last != 0xFF && self.pos + 8 <= seg.pcup {
            let word = u64::from_le_bytes(seg.dcup[self.pos..self.pos + 8].try_into().unwrap());
            if !has_byte(word, 0xFF) {
                // As many bytes as the byte loop would take.
                let n = (56 - self.acc_bits) / 8 + 1;
                self.acc |= low_bytes(word, n) << self.acc_bits;
                self.acc_bits += 8 * n;
                self.imported += u64::from(8 * n);
                self.last = u32::from(seg.dcup[self.pos + n as usize - 1]);
                self.pos += n as usize;
                return;
            }
        }
        self.refill_by_bytes(seg);
    }

    /// [`Self::refill`] one byte at a time, as §7.1.2 states it.
    fn refill_by_bytes(&mut self, seg: &CleanupSegment) {
        while self.acc_bits <= 56 {
            let bits = if self.last == 0xFF { 7 } else { 8 };
            let (byte, bad) = if self.pos < seg.pcup {
                let b = seg.mod_dcup(self.pos);
                (b, b & (1 << bits) != 0)
            } else if self.pos == seg.pcup {
                (0xFF, false)
            } else {
                (0xFF, true)
            };
            if bad && self.bad_from == u64::MAX {
                self.bad_from = self.imported;
            }
            self.acc |= u64::from(byte & ((1 << bits) - 1)) << self.acc_bits;
            self.acc_bits += bits;
            self.imported += u64::from(bits);
            self.last = byte;
            self.pos += 1;
        }
    }

    /// The next `n` bits, first-read bit lowest, with `n <= 56`.
    #[inline]
    pub(crate) fn read_bits(&mut self, seg: &CleanupSegment, n: u32) -> u64 {
        debug_assert!(n <= 56);
        if n == 0 {
            return 0;
        }
        if self.acc_bits < n {
            self.refill(seg);
        }
        let v = self.acc & ((1u64 << n) - 1);
        self.acc >>= n;
        self.acc_bits -= n;
        v
    }

    pub(crate) fn import_bit(&mut self, seg: &CleanupSegment) -> u32 {
        self.read_bits(seg, 1) as u32
    }

    /// Buffer at least `n` bits, `n <= 56`, for [`Self::take`].
    #[inline]
    fn ensure(&mut self, seg: &CleanupSegment, n: u32) {
        if self.acc_bits < n {
            self.refill(seg);
        }
    }

    /// The next `n` buffered bits, first-read bit lowest; [`Self::ensure`]
    /// has buffered them.
    #[inline]
    fn take(&mut self, n: u32) -> u64 {
        debug_assert!(n <= self.acc_bits);
        let v = self.acc & ((1u64 << n) - 1);
        self.acc >>= n;
        self.acc_bits -= n;
        v
    }
}

/// MEL bit-stream reader (§7.1.3), reading forward from byte `Pcup`,
/// big-endian
/// (most-significant bit first), synthesizing `0xFF` past the segment end.
///
/// Stuffing skips the MSB of any byte following a `0xFF`.
#[derive(Clone, Copy)]
pub(crate) struct MelBitReader {
    pos: usize,
    bits: u32,
    tmp: u32,
}

impl MelBitReader {
    pub(crate) fn new(seg: &CleanupSegment) -> Self {
        Self { pos: seg.pcup, bits: 0, tmp: 0 }
    }

    pub(crate) fn import_bit(&mut self, seg: &CleanupSegment) -> u32 {
        if self.bits == 0 {
            self.bits = if self.tmp == 0xFF { 7 } else { 8 };
            if self.pos < seg.lcup {
                self.tmp = seg.mod_dcup(self.pos);
                self.pos += 1;
            } else {
                self.tmp = 0xFF;
            }
        }
        self.bits -= 1;
        (self.tmp >> self.bits) & 1
    }
}

/// The MEL bits of [`MelBitReader`], whole bytes at a time into an
/// accumulator, so that a codeword is a shift and a mask: its first bit
/// highest, `n` of them held.
#[derive(Clone, Copy)]
pub(crate) struct MelBits {
    acc: u64,
    n: u32,
    pos: usize,
    last: u32,
}

impl MelBits {
    pub(crate) fn new(seg: &CleanupSegment) -> Self {
        Self { acc: 0, n: 0, pos: seg.pcup, last: 0 }
    }

    /// Hold at least 57 bits: a byte after `0xFF` gives its low seven, past
    /// the segment the bytes are `0xFF`, as [`MelBitReader::import_bit`]
    /// reads them.
    #[inline]
    pub(crate) fn fill(&mut self, seg: &CleanupSegment) {
        while self.n <= 56 {
            let bits = if self.last == 0xFF { 7 } else { 8 };
            let byte = if self.pos < seg.lcup {
                self.pos += 1;
                seg.mod_dcup(self.pos - 1)
            } else {
                0xFF
            };
            self.last = byte;
            self.acc |= u64::from(byte & ((1 << bits) - 1)) << (64 - self.n - bits);
            self.n += bits;
        }
    }

    /// How many bits are held.
    #[inline]
    pub(crate) fn held(&self) -> u32 {
        self.n
    }

    /// Whether the next bit is a 1; one must be held.
    #[inline]
    pub(crate) fn next_is_one(&self) -> bool {
        self.acc >> 63 == 1
    }

    /// The next `k` bits (1 to 32), first highest; `k` of them must be held.
    #[inline]
    pub(crate) fn take(&mut self, k: u32) -> u32 {
        let v = (self.acc >> (64 - k)) as u32;
        self.acc <<= k;
        self.n -= k;
        v
    }
}

/// VLC bit-stream reader (§7.1.4), reading backward and little-endian from the
/// last byte
/// of the cleanup segment.
///
/// Initialization primes the reader from the high nibble of the (modified)
/// second-last byte, since the low nibble held the `Scup` field. Stuffing skips
/// the MSB of a byte whose 7 LSBs are all 1 when the previously consumed byte
/// exceeded `0x8F`.
#[cfg_attr(test, derive(Clone, Debug, PartialEq))]
pub(crate) struct VlcReader {
    /// Next byte to import, walking backward.
    pos: isize,
    /// Last imported byte, which decides whether the next yields 7 bits.
    last: u32,
    /// Imported bits not yet consumed, first bit lowest.
    acc: u64,
    acc_bits: u32,
    /// Bits imported, and where the first byte below `Pcup` starts, as in
    /// [`MagSgnReader`].
    imported: u64,
    bad_from: u64,
}

impl VlcReader {
    pub(crate) fn new(seg: &CleanupSegment) -> Self {
        let last = seg.mod_dcup(seg.lcup - 2);
        let nibble = last >> 4;
        let bits = if (nibble & 7) < 7 { 4 } else { 3 };
        Self {
            pos: seg.lcup as isize - 3,
            last,
            acc: u64::from(nibble & ((1 << bits) - 1)),
            acc_bits: bits,
            imported: u64::from(bits),
            bad_from: u64::MAX,
        }
    }

    /// Bits consumed so far.
    pub(crate) fn consumed(&self) -> u64 {
        self.imported - u64::from(self.acc_bits)
    }

    /// Whether a consumed bit came from below `Pcup`, as
    /// [`MagSgnReader::error`].
    pub(crate) fn error(&self) -> bool {
        self.consumed() > self.bad_from
    }

    /// Import whole bytes until at least 57 bits are buffered.
    ///
    /// Eight bytes above the prefix, none with its low seven bits all set,
    /// yield 8 bits each whatever precedes them, so they go in with one load
    /// (big-endian, since this stream runs backward); everything else takes
    /// [`Self::refill_by_bytes`]. The reader starts below the two bytes
    /// `modDcup` rewrites, so the raw bytes are the ones it would see.
    fn refill(&mut self, seg: &CleanupSegment) {
        if self.pos >= seg.pcup as isize + 7 {
            let p = self.pos as usize;
            let word = u64::from_be_bytes(seg.dcup[p - 7..=p].try_into().unwrap());
            if !has_byte(word | 0x8080_8080_8080_8080, 0xFF) {
                let n = (56 - self.acc_bits) / 8 + 1;
                self.acc |= low_bytes(word, n) << self.acc_bits;
                self.acc_bits += 8 * n;
                self.imported += u64::from(8 * n);
                self.last = u32::from(seg.dcup[p + 1 - n as usize]);
                self.pos -= n as isize;
                return;
            }
        }
        self.refill_by_bytes(seg);
    }

    /// [`Self::refill`] one byte at a time, as §7.1.4 states it.
    fn refill_by_bytes(&mut self, seg: &CleanupSegment) {
        while self.acc_bits <= 56 {
            let (byte, bad) = if self.pos >= seg.pcup as isize {
                (seg.mod_dcup(self.pos as usize), false)
            } else {
                (0xFF, true)
            };
            if bad && self.bad_from == u64::MAX {
                self.bad_from = self.imported;
            }
            let bits = if self.last > 0x8F && (byte & 0x7F) == 0x7F { 7 } else { 8 };
            self.acc |= u64::from(byte & ((1 << bits) - 1)) << self.acc_bits;
            self.acc_bits += bits;
            self.imported += u64::from(bits);
            self.last = byte;
            self.pos -= 1;
        }
    }

    /// The next `n` bits without consuming them, first-read bit lowest, with
    /// `n <= 32`.
    #[inline]
    pub(crate) fn peek(&mut self, seg: &CleanupSegment, n: u32) -> u32 {
        debug_assert!(n <= 32);
        if self.acc_bits < n {
            self.refill(seg);
        }
        (self.acc & ((1u64 << n) - 1)) as u32
    }

    /// Consume the next `n` bits, first-read bit lowest, with `n <= 32`.
    #[inline]
    pub(crate) fn read_bits(&mut self, seg: &CleanupSegment, n: u32) -> u32 {
        let v = self.peek(seg, n);
        self.acc >>= n;
        self.acc_bits -= n;
        v
    }

    pub(crate) fn import_bit(&mut self, seg: &CleanupSegment) -> u32 {
        self.read_bits(seg, 1)
    }
}

/// SigProp bit-stream reader (§7.1.5), reading forward and little-endian over
/// the
/// refinement segment `Dref`.
///
/// Unlike MagSgn, bytes past the end read as 0 (no `0xFF` synthesis).
pub(crate) struct SigPropReader {
    pos: usize,
    bits: u32,
    tmp: u32,
    last: u32,
    pub(crate) error: bool,
}

impl SigPropReader {
    pub(crate) fn new() -> Self {
        Self { pos: 0, bits: 0, tmp: 0, last: 0, error: false }
    }

    pub(crate) fn import_bit(&mut self, dref: &[u8]) -> u32 {
        if self.bits == 0 {
            self.bits = if self.last == 0xFF { 7 } else { 8 };
            if self.pos < dref.len() {
                self.tmp = dref[self.pos] as u32;
                self.pos += 1;
                if self.tmp & (1 << self.bits) != 0 {
                    self.error = true;
                }
            } else {
                self.tmp = 0;
            }
            self.last = self.tmp;
        }
        let bit = self.tmp & 1;
        self.tmp >>= 1;
        self.bits -= 1;
        bit
    }
}

/// MagRef bit-stream reader (§7.1.6), reading backward from the last byte of
/// the
/// refinement segment `Dref`, little-endian.
///
/// Bytes before the start read as 0.
pub(crate) struct MagRefReader {
    pos: isize,
    bits: u32,
    tmp: u32,
    last: u32,
}

impl MagRefReader {
    pub(crate) fn new(dref: &[u8]) -> Self {
        Self { pos: dref.len() as isize - 1, bits: 0, tmp: 0, last: 0xFF }
    }

    pub(crate) fn import_bit(&mut self, dref: &[u8]) -> u32 {
        if self.bits == 0 {
            if self.pos >= 0 {
                self.tmp = dref[self.pos as usize] as u32;
                self.pos -= 1;
            } else {
                self.tmp = 0;
            }
            self.bits = 8;
            if self.last > 0x8F && (self.tmp & 0x7F) == 0x7F {
                self.bits = 7;
            }
            self.last = self.tmp;
        }
        let bit = self.tmp & 1;
        self.tmp >>= 1;
        self.bits -= 1;
        bit
    }
}

/// MEL exponent table `MEL_E[k]` (T.814 Table 2), indexed by the MEL adaptive
/// state `k` in `0..=12`.
pub(crate) const MEL_E: [u32; 13] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5];

/// Adaptive run-length ("MEL") symbol decoder (§7.3.3).
///
/// Wraps a [`MelBitReader`] and turns its bits into a stream of binary symbols
/// using the run-length state (`k`, `run`, `one`).
pub(crate) struct MelDecoder {
    k: usize,
    run: u32,
    one: u32,
    bits: MelBitReader,
}

impl MelDecoder {
    pub(crate) fn new(seg: &CleanupSegment) -> Self {
        Self { k: 0, run: 0, one: 0, bits: MelBitReader::new(seg) }
    }

    /// Decode the next MEL symbol (0 or 1).
    pub(crate) fn decode_sym(&mut self, seg: &CleanupSegment) -> u32 {
        if self.run == 0 && self.one == 0 {
            let mut eval = MEL_E[self.k];
            if self.bits.import_bit(seg) == 1 {
                self.run = 1 << eval;
                self.k = (self.k + 1).min(12);
            } else {
                self.run = 0;
                while eval > 0 {
                    let b = self.bits.import_bit(seg);
                    self.run = 2 * self.run + b;
                    eval -= 1;
                }
                self.k = self.k.saturating_sub(1);
                self.one = 1;
            }
        }
        if self.run > 0 {
            self.run -= 1;
            0
        } else {
            self.one = 0;
            1
        }
    }
}

/// Decode a U-VLC prefix (§7.3.6, `decodeUPrefix`), giving 1, 2, 3 or 5.
///
/// The prefix is the position of the first 1 among up to three bits, so it
/// is read with one peek and one consume rather than bit by bit.
pub(crate) fn decode_u_prefix(vlc: &mut VlcReader, seg: &CleanupSegment) -> u32 {
    let first_one = (vlc.peek(seg, 3) | 8).trailing_zeros();
    vlc.read_bits(seg, (first_one + 1).min(3));
    [1, 2, 3, 5][first_one as usize]
}

/// Decode a U-VLC suffix (§7.3.6, `decodeUSuffix`) given the prefix. It is
/// one bit after a prefix of 3 and five (first-read bit lowest) after a
/// prefix of 5.
pub(crate) fn decode_u_suffix(vlc: &mut VlcReader, seg: &CleanupSegment, u_pfx: u32) -> u32 {
    match u_pfx {
        0..3 => 0,
        3 => vlc.read_bits(seg, 1),
        _ => vlc.read_bits(seg, 5),
    }
}

/// Decode a U-VLC extension (§7.3.6, `decodeUExtension`) given the suffix,
/// four bits (first-read bit lowest) when the suffix is 28 or more.
pub(crate) fn decode_u_extension(vlc: &mut VlcReader, seg: &CleanupSegment, u_sfx: u32) -> u32 {
    if u_sfx < 28 { 0 } else { vlc.read_bits(seg, 4) }
}

/// Assemble one HT MagSgn value ν_n (§7.3.8, `decodeMagSgnValue`), unpacking
/// `m_n`
/// magnitude bits from the MagSgn stream (little-endian) and add the implicit-1
/// contribution `i_n << m_n`.
///
/// Returns `u64`, which suffices for the <=16-bit sample path at increment 2
/// or 3. The
/// full 74-bit magnitude range (increment 4) will widen this.
pub(crate) fn decode_mag_sgn_value(
    ms: &mut MagSgnReader,
    seg: &CleanupSegment,
    m_n: u32,
    i_n: u64,
) -> u64 {
    // A magnitude of 64 bits or more is no sample: a stream that asks for
    // one has lost its place, and the block is refused.
    if m_n >= 64 {
        ms.fail();
        return 0;
    }
    if m_n <= 56 {
        return ms.read_bits(seg, m_n) + (i_n << m_n);
    }
    let mut val: u64 = 0;
    let mut got = 0;
    while got < m_n {
        let take = (m_n - got).min(56);
        val += ms.read_bits(seg, take) << got;
        got += take;
    }
    val + (i_n << m_n)
}

/// Magnitude exponent `E_n` for a sample magnitude μ (T.814 §7.3.2, Table 1).
/// the least `E` with `2μ - 1 < 2^E`.
///
/// `E(0) = 0`; otherwise it is the bit-length of `2μ - 1`.
pub(crate) fn exponent(mu: u64) -> u32 {
    if mu == 0 {
        0
    } else {
        // One bit more than `mu - 1`, which holds for every `mu`.
        65 - (mu - 1).leading_zeros()
    }
}

/// `decodeCxtVLC` from T.814 §7.3.5, which reads the codeword for context
/// `c_q` from the VLC bits, first-read bit lowest (`first_line` selects
/// `CxtVLC_table_0` for the initial line-pair, else `table_1`).
///
/// Returns the decoded `(ρ_q, u_off, ε^k, ε^1)`.
pub(crate) fn decode_cxt_vlc(
    vlc: &mut VlcReader,
    seg: &CleanupSegment,
    c_q: u8,
    first_line: bool,
) -> CxtVlcMatch {
    let lut = &ht_tables::CXT_VLC_LUT[usize::from(!first_line)][c_q as usize];
    // Peek seven bits, look the codeword up, then consume exactly its length.
    // A window no codeword prefixes cannot occur in a conforming stream; it
    // consumes seven bits and yields an all-zero match, as the bit-at-a-time
    // search did.
    let hit = lut[vlc.peek(seg, 7) as usize];
    let len = u32::from(hit >> 13);
    vlc.read_bits(seg, if len == 0 { 7 } else { len });
    CxtVlcMatch {
        rho: (hit & 0xF) as u8,
        u_off: ((hit >> 4) & 1) as u8,
        e_k: ((hit >> 5) & 0xF) as u8,
        e_1: ((hit >> 9) & 0xF) as u8,
    }
}

/// `decodeSigEMB` from T.814 §7.3.5. For an all-zero-context quad (`c_q == 0`)
/// a
/// single MEL symbol gates whether the quad is significant at all; significant
/// AZC quads and every non-AZC quad then decode a CxtVLC codeword.
pub(crate) fn decode_sig_emb(
    mel: &mut MelDecoder,
    vlc: &mut VlcReader,
    seg: &CleanupSegment,
    c_q: u8,
    first_line: bool,
) -> CxtVlcMatch {
    if c_q == 0 && mel.decode_sym(seg) == 0 {
        return CxtVlcMatch { rho: 0, u_off: 0, e_k: 0, e_1: 0 };
    }
    decode_cxt_vlc(vlc, seg, c_q, first_line)
}

/// Decode a full unsigned residual `u_q` for a quad in a non-initial line-pair
/// (T.814 §7.3.6, Formula 3), where `u = u_pfx + u_sfx + 4*u_ext`.
///
/// The initial line-pair's quad-pair coupling (Formula 4) is handled by the
/// cleanup-pass orchestration, not here.
pub(crate) fn decode_u(vlc: &mut VlcReader, seg: &CleanupSegment) -> u32 {
    let pfx = decode_u_prefix(vlc, seg);
    let sfx = decode_u_suffix(vlc, seg, pfx);
    let ext = decode_u_extension(vlc, seg, sfx);
    pfx + sfx + 4 * ext
}

// ---------------------------------------------------------------------------
// HT cleanup pass orchestration (T.814 §7.2-7.6)
// ---------------------------------------------------------------------------

/// Decode the unsigned residuals `(u_q1, u_q2)` for one quad-pair (T.814
/// §7.3.4/§7.3.6).
///
/// Non-initial line-pairs use Formula 3 per quad; the initial line-pair adds
/// the MEL-gated coupling of §7.3.6 when both quads set their residual offset
/// and the second quad is not AZC (`c_q2 != 0`).
///
/// The `c_q2 != 0` gate is easy to miss and changes the parse. Per T.814
/// Annex F.3,
/// the coupling MEL symbol occupies the second quad's MEL slot, which is taken
/// by that quad's AZC significance symbol when `c_q2 == 0`, so no coupling
/// symbol is emitted then, and reading one desynchronizes the MEL stream.
#[allow(clippy::too_many_arguments)]
fn decode_u_residuals(
    vlc: &mut VlcReader,
    mel: &mut MelDecoder,
    seg: &CleanupSegment,
    first_line: bool,
    u_off1: u8,
    u_off2: u8,
    c_q2: u8,
) -> (u32, u32) {
    if first_line && u_off1 == 1 && u_off2 == 1 && c_q2 != 0 {
        // Both offsets set in the initial line-pair: a shared MEL symbol picks
        // between the "+2" interleaved form (Formula 4) and the sequential form
        // where the second residual is predicted from the first.
        if mel.decode_sym(seg) == 1 {
            let p1 = decode_u_prefix(vlc, seg);
            let p2 = decode_u_prefix(vlc, seg);
            let s1 = decode_u_suffix(vlc, seg, p1);
            let s2 = decode_u_suffix(vlc, seg, p2);
            let e1 = decode_u_extension(vlc, seg, s1);
            let e2 = decode_u_extension(vlc, seg, s2);
            (2 + p1 + s1 + 4 * e1, 2 + p2 + s2 + 4 * e2)
        } else {
            // s_mel = 0: min(u_q1, u_q2) <= 2. u_q1 uses Formula 3, but its
            // *prefix* already decides q2's fate, and (per the Figure-4
            // interleaving) that must be resolved before q1's suffix/extension
            // are read. If u_pfx1 > 2, equivalently u_q1 > 2 (§7.3.6 Note),
            // q2's prefix is replaced by a single bit that sits immediately
            // after q1's prefix, ahead of q1's suffix.
            let pfx1 = decode_u_prefix(vlc, seg);
            if pfx1 > 2 {
                let u2 = vlc.import_bit(seg) + 1;
                let sfx1 = decode_u_suffix(vlc, seg, pfx1);
                let ext1 = decode_u_extension(vlc, seg, sfx1);
                (pfx1 + sfx1 + 4 * ext1, u2)
            } else {
                // u_q1 <= 2 -> pfx1 in {1,2}, no suffix/extension; q2 Formula 3.
                (pfx1, decode_u(vlc, seg))
            }
        }
    } else {
        // Formula 3 per quad, in the §7.3.4 interleaved order (both prefixes,
        // then both suffixes, then both extensions). Quads without an offset
        // consume nothing.
        let (mut p1, mut p2, mut s1, mut s2, mut e1, mut e2) = (0, 0, 0, 0, 0, 0);
        if u_off1 == 1 {
            p1 = decode_u_prefix(vlc, seg);
        }
        if u_off2 == 1 {
            p2 = decode_u_prefix(vlc, seg);
        }
        if u_off1 == 1 {
            s1 = decode_u_suffix(vlc, seg, p1);
        }
        if u_off2 == 1 {
            s2 = decode_u_suffix(vlc, seg, p2);
        }
        if u_off1 == 1 {
            e1 = decode_u_extension(vlc, seg, s1);
        }
        if u_off2 == 1 {
            e2 = decode_u_extension(vlc, seg, s2);
        }
        let u1 = if u_off1 == 1 { p1 + s1 + 4 * e1 } else { 0 };
        let u2 = if u_off2 == 1 { p2 + s2 + 4 * e2 } else { 0 };
        (u1, u2)
    }
}

/// Context for a quad on the first line-pair (`qy == 0`, Formula 1), given the
/// preceding quad's significance pattern `west_rho` (0 for `qx == 0`).
#[inline(always)]
fn context_first_line(west_rho: u8) -> u8 {
    ((west_rho & 1) | ((west_rho >> 1) & 1))
        + 2 * ((west_rho >> 2) & 1)
        + 4 * ((west_rho >> 3) & 1)
}

/// Context for a quad on a non-initial line-pair (`qy > 0`, Formula 2), using
/// 1-padded `prev_rho` (sentinel 0 at indices `0` and `qw + 1`) and `west_rho`.
#[inline(always)]
fn context_other_line(qx: usize, prev_rho: &[u8], west_rho: u8) -> u8 {
    let rnw = prev_rho[qx];
    let rn = prev_rho[qx + 1];
    let rnf = prev_rho[qx + 2];
    let s_nw = (rnw >> 3) & 1;
    let s_n = (rn >> 1) & 1;
    let s_ne = (rn >> 3) & 1;
    let s_nf = (rnf >> 1) & 1;
    let s_w = (west_rho >> 2) & 1;
    let s_sw = (west_rho >> 3) & 1;
    (s_nw | s_n) + 2 * (s_w | s_sw) + 4 * (s_ne | s_nf)
}

/// Exponent predictor `kappa_q` for quad `qx` using 1-padded `prev_exp`
/// (bottom-row exponents of the previous line-pair, 2 bytes per quad).
#[inline(always)]
fn predictor_row(qx: usize, first_line: bool, rho: u8, prev_exp: &[u8]) -> u32 {
    if first_line || matches!(rho, 0 | 1 | 2 | 4 | 8) {
        return 1;
    }
    let b = 2 * qx;
    let max_e = prev_exp[b]
        .max(prev_exp[b + 1])
        .max(prev_exp[b + 2])
        .max(prev_exp[b + 3]);
    u32::from(max_e.saturating_sub(1)).max(1)
}

/// Decode one quad's four samples using rolling exponent rows, invoking
/// `emit(j, mu, sgn)` for every significant sample (`(m.rho >> j) & 1 != 0`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn decode_quad_streaming(
    qx: usize,
    first_line: bool,
    u_q: u32,
    m: &CxtVlcMatch,
    prev_exp: &[u8],
    cur_exp: &mut [u8],
    ms: &mut MagSgnReader,
    seg: &CleanupSegment,
    mut emit: impl FnMut(usize, u64, u8),
) {
    let b = 2 * qx;
    cur_exp[b + 1] = 0;
    cur_exp[b + 2] = 0;
    let rho = m.rho;
    if rho == 0 {
        return;
    }
    let big_u = predictor_row(qx, first_line, rho, prev_exp) + u_q;
    let mut m_n = [0u32; 4];
    let mut total = 0u32;
    for j in 0..4 {
        if (rho >> j) & 1 != 0 {
            let k_n = u32::from((m.e_k >> j) & 1);
            let bits = big_u - k_n;
            m_n[j] = bits;
            total += bits;
        }
    }
    let fused = total <= 56;
    if fused {
        ms.ensure(seg, total);
    }
    for j in 0..4 {
        let bits = m_n[j];
        if bits == 0 {
            continue;
        }
        let i_n = u64::from((m.e_1 >> j) & 1);
        let nu = if fused {
            ms.take(bits) + (i_n << bits)
        } else {
            decode_mag_sgn_value(ms, seg, bits, i_n)
        };
        let mu = nu / 2 + 1;
        let sgn = (nu & 1) as u8;
        if j == 1 {
            cur_exp[b + 1] = exponent(mu) as u8;
        } else if j == 3 {
            cur_exp[b + 2] = exponent(mu) as u8;
        }
        emit(j, mu, sgn);
    }
}

/// Run the HT cleanup quad scan over a `w` x `h` block using 1-row stack
/// buffers (`SmallVec`) for `rho` and bottom-row `exp`, invoking
/// `emit(x, y, mu, sgn)` for every significant sample inside `0..w` x `0..h`.
#[allow(clippy::too_many_arguments)]
fn run_cleanup_scan(
    dcup: &[u8],
    w: usize,
    h: usize,
    mut emit: impl FnMut(usize, usize, u64, u8),
) -> Result<()> {
    let seg = CleanupSegment::new(dcup)?;
    let mut ms = MagSgnReader::new();
    let mut mel = MelDecoder::new(&seg);
    let mut vlc = VlcReader::new(&seg);

    let qw = w.div_ceil(2);
    let qh = h.div_ceil(2);

    // 1-padded rolling rows: index 0 and last index remain 0 as sentinels.
    let mut prev_rho: smallvec::SmallVec<[u8; 128]> = smallvec::smallvec![0u8; qw + 2];
    let mut cur_rho: smallvec::SmallVec<[u8; 128]> = smallvec::smallvec![0u8; qw + 2];
    let mut prev_exp: smallvec::SmallVec<[u8; 256]> = smallvec::smallvec![0u8; 2 * qw + 2];
    let mut cur_exp: smallvec::SmallVec<[u8; 256]> = smallvec::smallvec![0u8; 2 * qw + 2];

    for qy in 0..qh {
        let first_line = qy == 0;
        let mut west_rho = 0u8;
        let mut qx = 0usize;
        let y_base = 2 * qy;
        while qx < qw {
            let has_q2 = qx + 1 < qw;
            let c1 = if first_line {
                context_first_line(west_rho)
            } else {
                context_other_line(qx, &prev_rho, west_rho)
            };
            let m1 = decode_sig_emb(&mut mel, &mut vlc, &seg, c1, first_line);
            cur_rho[qx + 1] = m1.rho;
            west_rho = m1.rho;

            let (m2, c2) = if has_q2 {
                let c2 = if first_line {
                    context_first_line(west_rho)
                } else {
                    context_other_line(qx + 1, &prev_rho, west_rho)
                };
                let m2 = decode_sig_emb(&mut mel, &mut vlc, &seg, c2, first_line);
                cur_rho[qx + 2] = m2.rho;
                west_rho = m2.rho;
                (Some(m2), c2)
            } else {
                (None, 0)
            };

            let u_off2 = m2.map_or(0, |m| m.u_off);
            let (u1, u2) =
                decode_u_residuals(&mut vlc, &mut mel, &seg, first_line, m1.u_off, u_off2, c2);

            let x1_base = 2 * qx;
            decode_quad_streaming(
                qx,
                first_line,
                u1,
                &m1,
                &prev_exp,
                &mut cur_exp,
                &mut ms,
                &seg,
                |j, mu, sgn| {
                    let x = x1_base + (j >> 1);
                    let y = y_base + (j & 1);
                    if x < w && y < h {
                        emit(x, y, mu, sgn);
                    }
                },
            );
            if let Some(m2) = m2 {
                let x2_base = 2 * (qx + 1);
                decode_quad_streaming(
                    qx + 1,
                    first_line,
                    u2,
                    &m2,
                    &prev_exp,
                    &mut cur_exp,
                    &mut ms,
                    &seg,
                    |j, mu, sgn| {
                        let x = x2_base + (j >> 1);
                        let y = y_base + (j & 1);
                        if x < w && y < h {
                            emit(x, y, mu, sgn);
                        }
                    },
                );
            }
            qx += if has_q2 { 2 } else { 1 };
        }
        std::mem::swap(&mut prev_rho, &mut cur_rho);
        std::mem::swap(&mut prev_exp, &mut cur_exp);
    }

    if ms.error() || vlc.error() {
        return Err(DecodeError::OutOfRange(
            "HTJ2K HT cleanup bit-stream desynchronized (MagSgn/VLC read past its \
             segment); the HT block decoder is not yet fully conformant"
                .into(),
        ));
    }
    Ok(())
}

/// Cleanup-only convenience wrapper (`Z_blk == 1`, no refinement segment).
pub(crate) fn decode_cleanup(dcup: &[u8], w: usize, h: usize, p_shift: u32) -> Result<Vec<i32>> {
    decode_ht(dcup, None, w, h, p_shift, 1, false)
}

/// [`decode_ht_into_band`] for two cleanup-only blocks of one band, without
/// an ROI shift, their quad scans run side by side. Each block comes out as
/// that function would make it, and the first block's error comes before
/// anything more is done to the second.
pub(crate) fn decode_ht_pair_into_band(
    a: &crate::ht_cleanup::PairBlock,
    b: &crate::ht_cleanup::PairBlock,
    out: &mut crate::ht_cleanup::Out,
    band_w: usize,
) -> Result<()> {
    let (mut sa, mut sb) = crate::recycle::take_ht_cleanup_pair();
    let [ra, rb] = crate::ht_cleanup::decode_cleanup_pair(a, b, out, band_w, &mut sa, &mut sb);
    crate::recycle::give_ht_cleanup_pair(sa, sb);
    for (block, done) in [(a, ra), (b, rb)] {
        if !done? {
            alone(block, out, band_w)?;
        }
    }
    Ok(())
}

/// [`decode_ht_pair_into_band`] for two blocks each with a band of its own.
pub(crate) fn decode_ht_pair_two(
    a: &crate::ht_cleanup::PairBlock,
    out_a: &mut crate::ht_cleanup::Out,
    band_w_a: usize,
    b: &crate::ht_cleanup::PairBlock,
    out_b: &mut crate::ht_cleanup::Out,
    band_w_b: usize,
) -> Result<()> {
    let (mut sa, mut sb) = crate::recycle::take_ht_cleanup_pair();
    let [ra, rb] = crate::ht_cleanup::decode_cleanup_pair_two(a, out_a, band_w_a, b, out_b, band_w_b, &mut sa, &mut sb);
    crate::recycle::give_ht_cleanup_pair(sa, sb);
    if !ra? {
        alone(a, out_a, band_w_a)?;
    }
    if !rb? {
        alone(b, out_b, band_w_b)?;
    }
    Ok(())
}

/// [`decode_ht_pair_into_band`] for one block.
pub(crate) fn decode_ht_one_into_band(
    a: &crate::ht_cleanup::PairBlock,
    out: &mut crate::ht_cleanup::Out,
    band_w: usize,
) -> Result<()> {
    let mut s = crate::recycle::take_ht_cleanup();
    let done = crate::ht_cleanup::decode_cleanup_one(a, out, band_w, &mut s);
    crate::recycle::give_ht_cleanup(s);
    if !done? {
        alone(a, out, band_w)?;
    }
    Ok(())
}

/// A block the two-scan decoder leaves, the way it would go alone; for a
/// 16-bit band, through 32-bit rows of its own, which must fit.
fn alone(block: &crate::ht_cleanup::PairBlock, out: &mut crate::ht_cleanup::Out, band_w: usize) -> Result<()> {
    let (x, y, w, h) = (block.bx0, block.by0, block.w, block.h);
    match out {
        crate::ht_cleanup::Out::Wide(band_out) => {
            decode_ht_into_band(block.dcup, None, w, h, block.p_shift, 1, false, 0, band_out, band_w, x, y)
        }
        crate::ht_cleanup::Out::Narrow(band) => {
            let mut rows = crate::recycle::overwritten(w * h);
            let decoded = decode_ht_into_band(block.dcup, None, w, h, block.p_shift, 1, false, 0, &mut rows, w, 0, 0);
            let fits = decoded.is_ok() && crate::ht_cleanup::narrow_into(band, band_w, (x, y), &rows, w, (w, h));
            crate::recycle::give(rows);
            decoded?;
            if !fits {
                return Err(crate::error::DecodeError::OutOfRange(
                    "a coefficient wider than its band's magnitude bit-planes".into(),
                ));
            }
            Ok(())
        }
    }
}

/// Decode an HT code-block directly into the subband buffer `band_out` at
/// `(bx0, by0)` with row stride `band_w`, writing every sample of its
/// rectangle and applying optional `roishift` MAXSHIFT inline without
/// allocating a per-block `Vec<i32>`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_ht_into_band(
    dcup: &[u8],
    dref: Option<&[u8]>,
    w: usize,
    h: usize,
    p_shift: u32,
    z_blk: u32,
    vsc: bool,
    roishift: u32,
    band_out: &mut [i32],
    band_w: usize,
    bx0: usize,
    by0: usize,
) -> Result<()> {
    let apply_roi = |mut v: i32| -> i32 {
        if roishift > 0 {
            let thresh = 1i32 << roishift;
            let mag = v.unsigned_abs() as i32;
            if mag >= thresh {
                v = v.signum() * (mag >> roishift);
            }
        }
        v
    };

    if z_blk < 2 && roishift == 0 && crate::recycle::two_scan_cleanup() {
        let mut scratch = crate::recycle::take_ht_cleanup();
        let done = crate::ht_cleanup::decode_cleanup_block(
            dcup, w, h, p_shift, band_out, band_w, bx0, by0, &mut scratch,
        );
        crate::recycle::give_ht_cleanup(scratch);
        if done? {
            return Ok(());
        }
    }
    // The paths below write only the significant samples, so the block starts
    // from zeros: the band's buffer is not zeroed for HT blocks.
    for y in 0..h {
        let at = (by0 + y) * band_w + bx0;
        band_out[at..at + w].fill(0);
    }
    if z_blk < 2 {
        let half_lsb = if p_shift >= 1 { 1u64 << (p_shift - 1) } else { 0 };
        return run_cleanup_scan(dcup, w, h, |x, y, mu, sgn| {
            let v = (mu << p_shift).wrapping_add(half_lsb) as i32;
            let signed = if sgn != 0 { v.wrapping_neg() } else { v };
            band_out[(by0 + y) * band_w + bx0 + x] = apply_roi(signed);
        });
    }

    let n = w * h;
    let mut sc = crate::recycle::take_ht_refine();
    sc.mu.clear();
    sc.mu.resize(n, 0);
    sc.sgn.clear();
    sc.sgn.resize(n, 0);
    sc.sig.clear();
    sc.sig.resize(n, 0);
    sc.r.clear();
    sc.r.resize(n, 0);
    sc.z.clear();
    sc.z.resize(n, 0);

    let res = run_cleanup_scan(dcup, w, h, |x, y, mu, sgn| {
        let idx = y * w + x;
        sc.mu[idx] = mu;
        sc.sgn[idx] = sgn;
        sc.sig[idx] = 1;
    });
    if let Err(e) = res {
        crate::recycle::give_ht_refine(sc);
        return Err(e);
    }

    let dref = dref.unwrap_or(&[]);
    sig_prop_pass(w, h, vsc, &sc.sig, &mut sc.r, &mut sc.z, &mut sc.sgn, dref);
    if z_blk >= 3 {
        mag_ref_pass(w, h, &sc.sig, &mut sc.r, &mut sc.z, dref);
    }

    for y in 0..h {
        let row_src = y * w;
        let row_dst = (by0 + y) * band_w + bx0;
        for x in 0..w {
            let i = row_src + x;
            let mut mag = sc.mu[i] << p_shift;
            if sc.z[i] != 0 && p_shift >= 1 {
                mag += (sc.r[i] as u64) << (p_shift - 1);
            }
            if mag != 0 {
                let lsb = p_shift.saturating_sub(sc.z[i] as u32);
                if lsb >= 1 {
                    mag += 1u64 << (lsb - 1);
                }
                let v = mag as i32;
                let signed = if sc.sgn[i] != 0 { v.wrapping_neg() } else { v };
                band_out[row_dst + x] = apply_roi(signed);
            }
        }
    }
    crate::recycle::give_ht_refine(sc);
    Ok(())
}

/// Decode an HT code-block into a row-major grid of signed coefficients
/// (`w * h` entries), matching the layout of [`crate::ebcot::CodeblockOutput`].
///
/// `dcup` is the HT cleanup segment; `dref` is the HT refinement segment (holds
/// the SigProp and, when `z_blk == 3`, MagRef passes). `None`/unused for a
/// cleanup-only block. `z_blk` is the number of HT coding passes (1, 2 or 3).
/// `p_shift` left-aligns each cleanup magnitude onto the code-block's
/// bit-plane-0 frame (`block_mb - 1`), and a set refinement bit contributes
/// the next lower plane.
/// `vsc` selects the vertical-causal propagation neighbourhood (SPcod bit 3).
/// The output is subband-orientation independent. HT contexts derive purely
/// from significance, not the ZC class.
pub(crate) fn decode_ht(
    dcup: &[u8],
    dref: Option<&[u8]>,
    w: usize,
    h: usize,
    p_shift: u32,
    z_blk: u32,
    vsc: bool,
) -> Result<Vec<i32>> {
    let mut coeffs = vec![0i32; w * h];
    decode_ht_into_band(dcup, dref, w, h, p_shift, z_blk, vsc, 0, &mut coeffs, w, 0, 0)?;
    Ok(coeffs)
}

/// The eight immediate neighbours `(dx, dy)`.
const NEIGH8: [(isize, isize); 8] = [
    (0, -1),
    (0, 1),
    (-1, 0),
    (1, 0),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
];

/// HT SigProp coding pass (T.814 §7.4).
///
/// Follows the four-line stripe scan (column-major within each 4-line stripe),
/// interleaving a magnitude step and a sign step per 4-column column-group. An
/// insignificant sample (`σ == 0`) whose propagation neighbourhood already
/// carries significance (`σ` of any of the 8 neighbours, or `r` of a
/// scan-causal neighbour) is refined, so `z` is set and one bit `r` is read,
/// followed later by a sign bit when `r == 1`.
#[allow(clippy::too_many_arguments)]
fn sig_prop_pass(
    w: usize,
    h: usize,
    vsc: bool,
    sig: &[u8],
    r: &mut [u8],
    z: &mut [u8],
    sgn: &mut [u8],
    dref: &[u8],
) {
    let mut sp = SigPropReader::new();
    let mut y0 = 0;
    while y0 < h {
        let y1 = (y0 + 4).min(h);
        let mut x0 = 0;
        while x0 < w {
            let x1 = (x0 + 4).min(w);
            // Magnitude step over the column-group.
            for x in x0..x1 {
                for y in y0..y1 {
                    let n = y * w + x;
                    if sig[n] != 0 {
                        continue;
                    }
                    let mut mbr = 0u8;
                    // Significance of the propagation neighbourhood (all 8, minus
                    // the next-stripe row under vertical-causal context).
                    for &(dx, dy) in &NEIGH8 {
                        if vsc && dy == 1 && y == y1 - 1 {
                            continue;
                        }
                        let (nx, ny) = (x as isize + dx, y as isize + dy);
                        if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                            mbr |= sig[ny as usize * w + nx as usize];
                        }
                    }
                    // Refinement of the scan-causal neighbourhood: NW, N, W
                    // always; SW unless this is the stripe's last line; NE only
                    // on the stripe's first line (its N-row is the prior stripe).
                    if y > 0 {
                        mbr |= r[(y - 1) * w + x]; // N
                        if x > 0 {
                            mbr |= r[(y - 1) * w + x - 1]; // NW
                        }
                        if y == y0 && x + 1 < w {
                            mbr |= r[(y - 1) * w + x + 1]; // NE
                        }
                    }
                    if x > 0 {
                        mbr |= r[y * w + x - 1]; // W
                        if y + 1 < y1 {
                            mbr |= r[(y + 1) * w + x - 1]; // SW
                        }
                    }
                    if mbr != 0 {
                        z[n] = 1;
                        r[n] = sp.import_bit(dref) as u8;
                    }
                }
            }
            // Sign step over the same column-group, in the same order.
            for x in x0..x1 {
                for y in y0..y1 {
                    let n = y * w + x;
                    if r[n] != 0 {
                        sgn[n] = sp.import_bit(dref) as u8;
                    }
                }
            }
            x0 += 4;
        }
        y0 += 4;
    }
}

/// HT MagRef coding pass (T.814 §7.5).
///
/// The same four-line stripe scan; each already-significant sample (`σ != 0`)
/// gets one further refinement bit `r` (and `z` set), read from the refinement
/// segment backward.
fn mag_ref_pass(w: usize, h: usize, sig: &[u8], r: &mut [u8], z: &mut [u8], dref: &[u8]) {
    let mut mr = MagRefReader::new(dref);
    let mut y0 = 0;
    while y0 < h {
        let y1 = (y0 + 4).min(h);
        for x in 0..w {
            for y in y0..y1 {
                let n = y * w + x;
                if sig[n] != 0 {
                    z[n] = 1;
                    r[n] = mr.import_bit(dref) as u8;
                }
            }
        }
        y0 += 4;
    }
}

#[cfg(test)]
mod tests {
    /// Random cleanup segments, dense in the bytes the stuffing rules turn on.
    fn stuffed_segments() -> Vec<Vec<u8>> {
        let mut seed = 0x51ED_2701u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        (0..300)
            .map(|k| {
                let len = 2 + (next() % 600) as usize;
                let mut d: Vec<u8> = (0..len)
                    .map(|_| match next() % 8 {
                        0 => 0xFF,
                        1 => 0x7F,
                        2 => 0x8F | (next() as u8 & 0x70),
                        _ => next() as u8,
                    })
                    .collect();
                // A legal Scup in the last two bytes.
                let scup = (2 + (k * 7) % (len - 1)).min(MAX_SCUP);
                d[len - 1] = (scup >> 4) as u8;
                d[len - 2] = (d[len - 2] & 0xF0) | (scup & 0xF) as u8;
                d
            })
            .collect()
    }

    /// From every state a walk of reads reaches, one bulk refill leaves the
    /// MagSgn and VLC readers exactly where the byte-by-byte refill does.
    #[test]
    fn bulk_refills_match_the_byte_loop() {
        let mut checked = 0;
        for d in stuffed_segments() {
            let Ok(seg) = CleanupSegment::new(&d) else { continue };
            let mut ms = MagSgnReader::new();
            let mut vlc = VlcReader::new(&seg);
            for step in 0..400u32 {
                let n = 1 + step % 23;
                let mut a = ms.clone();
                let mut b = ms.clone();
                if a.acc_bits < n {
                    a.refill(&seg);
                    b.refill_by_bytes(&seg);
                    assert_eq!(a, b, "MagSgn refill at step {step}");
                    checked += 1;
                }
                ms.read_bits(&seg, n);
                let mut a = vlc.clone();
                let mut b = vlc.clone();
                if a.acc_bits < n {
                    a.refill(&seg);
                    b.refill_by_bytes(&seg);
                    assert_eq!(a, b, "VLC refill at step {step}");
                    checked += 1;
                }
                vlc.read_bits(&seg, n);
            }
        }
        assert!(checked > 10_000, "only {checked} refills compared");
    }

    /// The U-VLC fields read whole match reading them bit by bit (§7.3.6).
    #[test]
    fn u_vlc_fields_match_a_bit_at_a_time_read() {
        fn by_bits(vlc: &mut VlcReader, seg: &CleanupSegment) -> u32 {
            let pfx = if vlc.import_bit(seg) == 1 {
                1
            } else if vlc.import_bit(seg) == 1 {
                2
            } else if vlc.import_bit(seg) == 1 {
                3
            } else {
                5
            };
            let sfx = match pfx {
                0..3 => 0,
                3 => vlc.import_bit(seg),
                _ => (0..5).map(|i| vlc.import_bit(seg) << i).sum(),
            };
            let ext = if sfx < 28 { 0 } else { (0..4).map(|i| vlc.import_bit(seg) << i).sum() };
            pfx + sfx + 4 * ext
        }
        for d in stuffed_segments() {
            let Ok(seg) = CleanupSegment::new(&d) else { continue };
            let mut a = VlcReader::new(&seg);
            let mut b = VlcReader::new(&seg);
            for _ in 0..200 {
                assert_eq!(decode_u(&mut a, &seg), by_bits(&mut b, &seg));
                assert_eq!((a.consumed(), a.error()), (b.consumed(), b.error()));
            }
        }
    }

    use super::*;

    /// A hand-constructed cleanup segment used across the reader tests.
    ///
    /// `Lcup = 12`; the last two bytes give `Scup = 16*0 + (0x06 & 0x0F) = 6`,
    /// so `Pcup = 6`. Byte 0/1 seed the MagSgn (prefix) stream; byte 6 seeds
    /// MEL; byte 9 seeds VLC.
    const DCUP: [u8; 12] = [
        0xB4, 0x2C, 0x00, 0x00, 0x00, 0x00, 0xE0, 0x00, 0x00, 0x5A, 0x06, 0x00,
    ];

    fn seg() -> CleanupSegment<'static> {
        CleanupSegment::new(&DCUP).expect("valid segment")
    }

    #[test]
    fn segment_framing_and_mod_dcup() {
        let s = seg();
        assert_eq!(s.lcup(), 12);
        assert_eq!(s.scup(), 6);
        assert_eq!(s.pcup(), 6);
        // Last byte reads as 0xFF; second-last has its low nibble forced high.
        assert_eq!(s.mod_dcup(11), 0xFF);
        assert_eq!(s.mod_dcup(10), 0x06 | 0x0F);
        // Ordinary positions pass through untouched.
        assert_eq!(s.mod_dcup(0), 0xB4);
        assert_eq!(s.mod_dcup(9), 0x5A);
    }

    #[test]
    fn segment_rejects_bad_length_and_scup() {
        assert!(CleanupSegment::new(&[0x00]).is_err()); // too short
        assert!(CleanupSegment::new(&[0x00, 0x00]).is_err()); // Scup = 0
        // Scup = 16*0xFF + 0 = 4080 > min(Lcup=2, 4079).
        assert!(CleanupSegment::new(&[0x00, 0xFF]).is_err());
    }

    fn collect_bits<F: FnMut() -> u32>(n: usize, mut f: F) -> Vec<u32> {
        (0..n).map(|_| f()).collect()
    }

    #[test]
    fn magsgn_reads_little_endian() {
        let s = seg();
        let mut r = MagSgnReader::new();
        // 0xB4 = 1011_0100 -> LSB-first 0,0,1,0,1,1,0,1.
        let bits = collect_bits(8, || r.import_bit(&s));
        assert_eq!(bits, [0, 0, 1, 0, 1, 1, 0, 1]);
        assert!(!r.error());
    }

    #[test]
    fn magsgn_skips_stuffing_after_ff() {
        // Pcup = 4 (Scup = 2 from the last two bytes); byte 0 = 0xFF forces a
        // 7-bit read of byte 1 whose MSB is the (zero) stuffing bit.
        let dcup = [0xFF, 0x55, 0x00, 0x00, 0x02, 0x00];
        let s = CleanupSegment::new(&dcup).expect("segment");
        let mut r = MagSgnReader::new();
        let bits = collect_bits(15, || r.import_bit(&s));
        // Eight 1s from 0xFF, then seven LSBs of 0x55 = 0101_0101 -> 1,0,1,0,1,0,1
        // (the high stuffing bit is skipped).
        assert_eq!(
            bits,
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1]
        );
        assert!(!r.error());
    }

    #[test]
    fn magsgn_error_counts_only_once_its_byte_is_consumed() {
        // Byte 1 follows 0xFF but has its stuffing bit set, which is an error
        // only when one of its bits is read; Pcup = 4.
        let dcup = [0xFF, 0x80, 0x00, 0x00, 0x02, 0x00];
        let s = CleanupSegment::new(&dcup).expect("segment");
        let mut r = MagSgnReader::new();
        assert_eq!(r.read_bits(&s, 8), 0xFF);
        assert!(!r.error(), "the bad byte was imported ahead but not consumed");
        r.read_bits(&s, 1);
        assert!(r.error());
    }

    #[test]
    fn mel_bits_are_big_endian() {
        let s = seg();
        let mut r = MelBitReader::new(&s);
        // byte 6 = 0xE0 = 1110_0000 -> MSB-first 1,1,1,0,0,0,0,0.
        let bits = collect_bits(8, || r.import_bit(&s));
        assert_eq!(bits, [1, 1, 1, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn mel_symbol_run_length() {
        let s = seg();
        let mut d = MelDecoder::new(&s);
        // MEL bits 1,1,1,0,0 (from 0xE0): three "1"s in the eval=0 regime emit
        // three 0-symbols while walking k up to 3; at k=3 (eval=1) the "0"
        // consumes a second bit and emits a 1.
        let syms = collect_bits(4, || d.decode_sym(&s));
        assert_eq!(syms, [0, 0, 0, 1]);
    }

    #[test]
    fn vlc_reads_backward_little_endian() {
        let s = seg();
        let mut r = VlcReader::new(&s);
        // Init primes 4 bits from the high nibble of modDcup(10)=0x0F -> 0x00,
        // so the first four bits are 0; then byte 9 = 0x5A = 0101_1010 is read
        // LSB-first: 0,1,0,1,...
        let bits = collect_bits(8, || r.import_bit(&s));
        assert_eq!(bits, [0, 0, 0, 0, 0, 1, 0, 1]);
        assert!(!r.error());
    }

    #[test]
    fn u_vlc_prefix_suffix_extension() {
        let s = seg();
        let mut vlc = VlcReader::new(&s);
        // VLC bit sequence: 0,0,0,0, then 0x5A LSB (0,1,0,1,1,0,1,0).
        // prefix consumes 0,0,0 -> 5; suffix(5) consumes 0 + {0,1,0,1}<<{1..4}
        // = 4 + 16 = 20; extension(20): 20 < 28 -> 0.
        let p = decode_u_prefix(&mut vlc, &s);
        assert_eq!(p, 5);
        let sfx = decode_u_suffix(&mut vlc, &s, p);
        assert_eq!(sfx, 20);
        let ext = decode_u_extension(&mut vlc, &s, sfx);
        assert_eq!(ext, 0);
        // u = u_pfx + u_sfx + 4*u_ext  (Formula 3): 5 + 20 + 0 = 25.
        assert_eq!(p + sfx + 4 * ext, 25);
    }

    #[test]
    fn mag_sgn_value_assembles_magnitude_and_implicit_one() {
        let s = seg();
        let mut ms = MagSgnReader::new();
        // m_n = 3 magnitude bits from the MagSgn stream (0xB4 LSB: 0,0,1) form
        // the low bits (= 4), plus i_n=1 shifted up by m_n (= 8) -> 12.
        let v = decode_mag_sgn_value(&mut ms, &s, 3, 1);
        assert_eq!(v, 12);
    }

    #[test]
    fn sigprop_reader_zero_fills_past_end() {
        // Dref = [0x03]; 0x03 = 0000_0011 LSB-first is 1,1,0,0,0,0,0,0, then the
        // reader synthesizes 0 forever.
        let dref = [0x03u8];
        let mut r = SigPropReader::new();
        let bits = collect_bits(10, || r.import_bit(&dref));
        assert_eq!(bits, [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert!(!r.error);
    }

    #[test]
    fn exponent_matches_table_1() {
        // T.814 Table 1: μ 0->0, 1->1, 2->2, 3..4->3, 5..8->4, 9..16->5.
        assert_eq!(exponent(0), 0);
        assert_eq!(exponent(1), 1);
        assert_eq!(exponent(2), 2);
        assert_eq!(exponent(3), 3);
        assert_eq!(exponent(4), 3);
        assert_eq!(exponent(5), 4);
        assert_eq!(exponent(8), 4);
        assert_eq!(exponent(9), 5);
        assert_eq!(exponent(16), 5);
        assert_eq!(exponent(17), 6);
        assert_eq!(exponent(u64::MAX), 65);
    }

    #[test]
    fn decode_cxt_vlc_matches_table_entry() {
        // The DCUP VLC stream begins 0,0,0,... For table_0 context 0 the first
        // codeword of length 3 with value 0b000 is {ρ=2, u_off=0}.
        let s = seg();
        let mut vlc = VlcReader::new(&s);
        let m = decode_cxt_vlc(&mut vlc, &s, 0, true);
        assert_eq!(m.rho, 0x2);
        assert_eq!(m.u_off, 0x0);
    }

    #[test]
    fn decode_u_composes_prefix_suffix_extension() {
        // Same VLC stream as the U-VLC test: prefix 5, suffix 20, extension 0.
        let s = seg();
        let mut vlc = VlcReader::new(&s);
        assert_eq!(decode_u(&mut vlc, &s), 25);
    }

    #[test]
    fn magref_reader_runs_backward() {
        // Dref = [0x01, 0x80]; reads the last byte first (0x80 LSB: 0,0,0,0,0,0,0,1),
        // then 0x01 (1,0,0,0,0,0,0,0).
        let dref = [0x01u8, 0x80];
        let mut r = MagRefReader::new(&dref);
        let bits = collect_bits(16, || r.import_bit(&dref));
        assert_eq!(
            bits,
            [0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]
        );
    }
}
}
