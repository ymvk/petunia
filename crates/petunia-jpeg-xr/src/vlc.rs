// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Variable-length code tables and adaptive table selection (8.8).
//!
//! Several syntax elements are coded with one of a small set of predefined
//! VLC tables. Which table is in use is not signalled, so both encoder and
//! decoder track running statistics ("discriminants") over previously coded
//! symbols and switch tables in lockstep. [`AdaptiveVlc`] holds that state and
//! [`AdaptiveVlc::adapt1`] / [`AdaptiveVlc::adapt2`] apply the switching rules.
//!
//! Every table here is transcribed from the normative tables of T.832.

x86_v3_items! {
use crate::bits::BitReader;
use crate::error::{DecodeError, Result};

/// One entry of a prefix code table, being `(bit length, code, value)`.
pub type CodeEntry = (u8, u16, u8);

/// A prefix code table.
///
/// Every code is at most [`CodeTable::MAX_LEN`] bits, so decoding peeks that
/// many bits and resolves the symbol and its length with one lookup.
pub struct CodeTable {
    entries: &'static [CodeEntry],
    /// For each `MAX_LEN`-bit window, `(length << 8) | value` of the code that
    /// prefixes it, or 0 where none does.
    lut: [u16; 1 << CodeTable::MAX_LEN],
}

impl CodeTable {
    /// The longest code any table here holds.
    pub const MAX_LEN: u32 = 8;

    /// A table over `entries`, which must form a prefix code.
    pub const fn new(entries: &'static [CodeEntry]) -> Self {
        let mut lut = [0u16; 1 << Self::MAX_LEN];
        let mut i = 0;
        while i < entries.len() {
            let (len, code, value) = entries[i];
            assert!(
                len as u32 <= Self::MAX_LEN,
                "code longer than CodeTable::MAX_LEN"
            );
            let spare = Self::MAX_LEN - len as u32;
            let base = (code as usize) << spare;
            let mut k = 0;
            while k < 1 << spare {
                lut[base + k] = ((len as u16) << 8) | value as u16;
                k += 1;
            }
            i += 1;
        }
        Self { entries, lut }
    }

    /// The table's `(bit length, code, value)` rows.
    pub fn entries(&self) -> &'static [CodeEntry] {
        self.entries
    }

    #[cold]
    #[inline(never)]
    fn no_match(at: &'static str) -> DecodeError {
        DecodeError::OutOfRange(format!("no {at} code matched"))
    }

    #[inline]
    pub fn decode(&self, r: &mut BitReader, at: &'static str) -> Result<u8> {
        let (idx, fast) = r.peek8_fast();
        let hit = self.lut[idx];
        if hit == 0 {
            return Err(Self::no_match(at));
        }
        let len = (hit >> 8) as usize;
        if fast {
            r.advance_unchecked_len(len);
        } else {
            r.skip(len as u32, at)?;
        }
        Ok(hit as u8)
    }
}

/// The code table for `VAL_DC_YUV` (8.7.14.2), from Table 51.
pub static VAL_DC_YUV: CodeTable = CodeTable::new(&[
    (2, 0b10, 0),
    (3, 0b001, 1),
    (5, 0b00001, 2),
    (4, 0b0001, 3),
    (2, 0b11, 4),
    (3, 0b010, 5),
    (5, 0b00000, 6),
    (3, 0b011, 7),
]);

/// The two code tables for `ABS_LEVEL_INDEX` (8.7.14.5), from Table 52.
pub static ABS_LEVEL_INDEX: [CodeTable; 2] = [
    CodeTable::new(&[
        (2, 0b01, 0),
        (2, 0b10, 1),
        (2, 0b11, 2),
        (3, 0b001, 3),
        (4, 0b0001, 4),
        (5, 0b00000, 5),
        (5, 0b00001, 6),
    ]),
    CodeTable::new(&[
        (1, 0b1, 0),
        (2, 0b01, 1),
        (3, 0b001, 2),
        (4, 0b0001, 3),
        (5, 0b00001, 4),
        (6, 0b000000, 5),
        (6, 0b000001, 6),
    ]),
];

/// `RUN_VALUE` from Tables 76, 77 and 78, selected by `iMaxRun` of 2, 3 or 4.
///
/// Indexed by `iMaxRun`; slots 0, 1 are unused because `DECODE_RUN()` only
/// parses a `RUN_VALUE` when `iMaxRun` is in 2..=4.
pub static RUN_VALUE: [CodeTable; 5] = [
    CodeTable::new(&[]),
    CodeTable::new(&[]),
    CodeTable::new(&[(1, 0b1, 1), (1, 0b0, 2)]),
    CodeTable::new(&[(1, 0b1, 1), (2, 0b01, 2), (2, 0b00, 3)]),
    CodeTable::new(&[(1, 0b1, 1), (2, 0b01, 2), (3, 0b001, 3), (3, 0b000, 4)]),
];

/// `RUN_INDEX` from Table 79.
pub static RUN_INDEX: CodeTable = CodeTable::new(&[
    (1, 0b1, 0),
    (2, 0b01, 1),
    (3, 0b001, 2),
    (4, 0b0000, 3),
    (4, 0b0001, 4),
]);

/// The four code tables for `INDEX_A` (8.7.18.9.4), from Table 80.
pub static INDEX_A: [CodeTable; 4] = [
    CodeTable::new(&[
        (1, 0b1, 0),
        (5, 0b00000, 1),
        (3, 0b001, 2),
        (5, 0b00001, 3),
        (2, 0b01, 4),
        (4, 0b0001, 5),
    ]),
    CodeTable::new(&[
        (2, 0b01, 0),
        (4, 0b0000, 1),
        (2, 0b10, 2),
        (4, 0b0001, 3),
        (2, 0b11, 4),
        (3, 0b001, 5),
    ]),
    CodeTable::new(&[
        (4, 0b0000, 0),
        (4, 0b0001, 1),
        (2, 0b01, 2),
        (2, 0b10, 3),
        (2, 0b11, 4),
        (3, 0b001, 5),
    ]),
    CodeTable::new(&[
        (5, 0b00000, 0),
        (5, 0b00001, 1),
        (2, 0b01, 2),
        (1, 0b1, 3),
        (4, 0b0001, 4),
        (3, 0b001, 5),
    ]),
];

/// `INDEX_B` (8.7.18.9.5), from Table 81.
///
/// Note the value order, where `10` codes 2 and `110` codes 1.
pub static INDEX_B: CodeTable =
    CodeTable::new(&[(1, 0b0, 0), (2, 0b10, 2), (3, 0b110, 1), (3, 0b111, 3)]);

/// The five code tables for `FIRST_INDEX` (8.7.18.9.7), from Table 82.
pub static FIRST_INDEX: [CodeTable; 5] = [
    CodeTable::new(&[
        (5, 0b00001, 0),
        (6, 0b000001, 1),
        (7, 0b0000000, 2),
        (7, 0b0000001, 3),
        (5, 0b00100, 4),
        (3, 0b010, 5),
        (5, 0b00101, 6),
        (1, 0b1, 7),
        (5, 0b00110, 8),
        (4, 0b0001, 9),
        (5, 0b00111, 10),
        (3, 0b011, 11),
    ]),
    CodeTable::new(&[
        (4, 0b0010, 0),
        (5, 0b00010, 1),
        (6, 0b000000, 2),
        (6, 0b000001, 3),
        (4, 0b0011, 4),
        (3, 0b010, 5),
        (5, 0b00011, 6),
        (2, 0b11, 7),
        (3, 0b011, 8),
        (3, 0b100, 9),
        (5, 0b00001, 10),
        (3, 0b101, 11),
    ]),
    CodeTable::new(&[
        (2, 0b11, 0),
        (3, 0b001, 1),
        (7, 0b0000000, 2),
        (7, 0b0000001, 3),
        (5, 0b00001, 4),
        (3, 0b010, 5),
        (7, 0b0000010, 6),
        (3, 0b011, 7),
        (3, 0b100, 8),
        (3, 0b101, 9),
        (7, 0b0000011, 10),
        (4, 0b0001, 11),
    ]),
    CodeTable::new(&[
        (3, 0b001, 0),
        (2, 0b11, 1),
        (7, 0b0000000, 2),
        (5, 0b00001, 3),
        (5, 0b00010, 4),
        (3, 0b010, 5),
        (7, 0b0000001, 6),
        (3, 0b011, 7),
        (5, 0b00011, 8),
        (3, 0b100, 9),
        (6, 0b000001, 10),
        (3, 0b101, 11),
    ]),
    CodeTable::new(&[
        (3, 0b010, 0),
        (1, 0b1, 1),
        (7, 0b0000001, 2),
        (4, 0b0001, 3),
        (7, 0b0000010, 4),
        (3, 0b011, 5),
        (8, 0b00000000, 6),
        (4, 0b0010, 7),
        (7, 0b0000011, 8),
        (4, 0b0011, 9),
        (8, 0b00000001, 10),
        (5, 0b00001, 11),
    ]),
];

/// `CBPLP_YUV1` from Table 55, for `INTERNAL_CLR_FMT` of `YUV444`.
pub static CBPLP_YUV1_444: CodeTable = CodeTable::new(&[
    (1, 0b0, 0),
    (3, 0b100, 1),
    (4, 0b1010, 2),
    (4, 0b1011, 3),
    (4, 0b1100, 4),
    (4, 0b1101, 5),
    (4, 0b1110, 6),
    (4, 0b1111, 7),
]);

/// `CBPLP_YUV1` from Table 56, for `INTERNAL_CLR_FMT` of `YUV420` or `YUV422`.
pub static CBPLP_YUV1_42X: CodeTable =
    CodeTable::new(&[(1, 0b0, 0), (2, 0b10, 1), (3, 0b110, 2), (3, 0b111, 3)]);

/// The two code tables for `NUM_CBPHP` (8.7.17.4.1).
///
/// `NUM_BLKCBPHP` reuses these verbatim when `INTERNAL_CLR_FMT` is `YONLY`,
/// `YUVK` or `NCOMPONENT`.
pub static NUM_CBPHP: [CodeTable; 2] = [
    CodeTable::new(&[
        (1, 0b1, 0),
        (2, 0b01, 1),
        (3, 0b001, 2),
        (4, 0b0000, 3),
        (4, 0b0001, 4),
    ]),
    CodeTable::new(&[
        (1, 0b1, 0),
        (3, 0b000, 1),
        (3, 0b001, 2),
        (3, 0b010, 3),
        (3, 0b011, 4),
    ]),
];

/// `NUM_BLKCBPHP` (8.7.17.4.2) for the chroma-bearing colour formats, with nine
/// symbols, two code tables.
pub static NUM_BLKCBPHP_9: [CodeTable; 2] = [
    CodeTable::new(&[
        (3, 0b010, 0),
        (5, 0b00000, 1),
        (4, 0b0010, 2),
        (5, 0b00001, 3),
        (5, 0b00010, 4),
        (1, 0b1, 5),
        (3, 0b011, 6),
        (5, 0b00011, 7),
        (4, 0b0011, 8),
    ]),
    CodeTable::new(&[
        (1, 0b1, 0),
        (3, 0b001, 1),
        (3, 0b010, 2),
        (4, 0b0001, 3),
        (6, 0b000001, 4),
        (3, 0b011, 5),
        (5, 0b00001, 6),
        (7, 0b0000000, 7),
        (7, 0b0000001, 8),
    ]),
];

/// The three-symbol code `VALUE_012` (8.7.17.5), used for `CHR_CBP` and for
/// the second-stage widening of `NUM_BLKCBPHP`.
pub static VALUE_012: CodeTable = CodeTable::new(&[(1, 0b1, 0), (2, 0b01, 1), (2, 0b00, 2)]);

/// The per-chroma-block coded count in YUV444, `NUM_CH_BLK` (8.7.17.6).
pub static NUM_CH_BLK: CodeTable =
    CodeTable::new(&[(1, 0b1, 0), (2, 0b01, 1), (3, 0b000, 2), (3, 0b001, 3)]);

// ---------------------------------------------------------------------------
// deltaDisc tables (8.8.2)
// ---------------------------------------------------------------------------

/// `AbslevelIndexDelta[m][n]` from Table 86, one delta table with `m = 0`.
pub const ABSLEVEL_INDEX_DELTA: [[i32; 7]; 1] = [[1, 0, -1, -1, -1, -1, -1]];

/// `FirstIndexDelta[m][n]` from Table 87, four delta tables.
pub const FIRST_INDEX_DELTA: [[i32; 12]; 4] = [
    [1, 1, 1, 1, 1, 0, 0, -1, 2, 1, 0, 0],
    [2, 2, -1, -1, -1, 0, -2, -1, 0, 0, -2, -1],
    [-1, 1, 0, 2, 0, 0, 0, 0, -2, 0, 1, 1],
    [0, 1, 0, 1, -2, 0, -1, -1, -2, -1, -2, -2],
];

/// `Index1Delta[m][n]` from Table 88, three delta tables.
pub const INDEX1_DELTA: [[i32; 6]; 3] = [
    [-1, 1, 1, 1, 0, 1],
    [-2, 0, 0, 2, 0, 0],
    [-1, -1, 0, 1, -2, 0],
];

/// `NumCBPHPDelta[m][n]` from Table 89, one delta table.
pub const NUM_CBPHP_DELTA: [[i32; 5]; 1] = [[0, -1, 0, 1, 1]];

/// `NumBlkCBPHPDelta[m][n]` from Table 90, for `INTERNAL_CLR_FMT` of `YONLY`,
/// `NCOMPONENT` or `YUVK` (five-symbol code table).
pub const NUM_BLKCBPHP_DELTA_5: [[i32; 5]; 1] = [[0, -1, 0, 1, 1]];

/// `NumBlkCBPHPDelta` from Table 91, for every other `INTERNAL_CLR_FMT` value
/// (nine-symbol code table).
pub const NUM_BLKCBPHP_DELTA_9: [[i32; 9]; 1] = [[2, 2, 1, 1, -1, -2, -2, -2, -3]];

// ---------------------------------------------------------------------------
// Adaptive VLC state (5.5.5, 8.8.3, 8.8.4)
// ---------------------------------------------------------------------------

/// Per-syntax-element adaptive VLC selection state.
#[derive(Debug, Clone, Copy, Default)]
pub struct AdaptiveVlc {
    /// Index of the code table currently in use.
    pub table_index: usize,
    /// The deltaDisc table that modifies `discrim_val1`.
    pub delta_table_index: usize,
    /// The deltaDisc table that modifies `discrim_val2`, in the
    /// two-discriminant case.
    pub delta2_table_index: usize,
    pub discrim_val1: i32,
    pub discrim_val2: i32,
}

/// Discriminant switching thresholds, shared by `AdaptVLCTable1()` and
/// `AdaptVLCTable2()` (Tables 101, 102).
const LOWER_BOUND: i32 = -8;
const UPPER_BOUND: i32 = 8;
/// Clamp applied to a discriminant when no table change occurs.
const DISCRIM_CLAMP: i32 = 64;

impl AdaptiveVlc {
    /// `InitializeVLCTable1()` from Table 96, for elements with exactly two
    /// code tables, which need only one discriminant.
    pub const fn init1() -> Self {
        Self {
            table_index: 0,
            delta_table_index: 0,
            delta2_table_index: 0,
            discrim_val1: 0,
            discrim_val2: 0,
        }
    }

    /// `InitializeVLCTable2()` from Table 97, for elements with more than two
    /// code tables.
    pub const fn init2() -> Self {
        Self {
            table_index: 1,
            delta_table_index: 0,
            delta2_table_index: 1,
            discrim_val1: 0,
            discrim_val2: 0,
        }
    }

    /// `AdaptVLCTable1()` (Table 101).
    ///
    /// Two code tables, one discriminant.
    pub fn adapt1(&mut self) {
        const MAX_TABLE_INDEX: usize = 1;
        if self.discrim_val1 < LOWER_BOUND && self.table_index != 0 {
            self.table_index -= 1;
            self.discrim_val1 = 0;
        } else if self.discrim_val1 > UPPER_BOUND && self.table_index != MAX_TABLE_INDEX {
            self.table_index += 1;
            self.discrim_val1 = 0;
        } else {
            self.discrim_val1 = self.discrim_val1.clamp(-DISCRIM_CLAMP, DISCRIM_CLAMP);
        }
    }

    /// `AdaptVLCTable2()` (Table 102).
    ///
    /// More than two code tables; `discrim_val1` drives decreases and
    /// `discrim_val2` drives increases.
    pub fn adapt2(&mut self, max_table_index: usize) {
        let mut changed = false;
        if self.discrim_val1 < LOWER_BOUND && self.table_index != 0 {
            self.table_index -= 1;
            changed = true;
        } else if self.discrim_val2 > UPPER_BOUND && self.table_index != max_table_index {
            self.table_index += 1;
            changed = true;
        }
        if changed {
            self.discrim_val1 = 0;
            self.discrim_val2 = 0;
            if self.table_index == max_table_index {
                self.delta_table_index = self.table_index - 1;
                self.delta2_table_index = self.table_index - 1;
            } else if self.table_index == 0 {
                self.delta_table_index = self.table_index;
                self.delta2_table_index = self.table_index;
            } else {
                self.delta_table_index = self.table_index - 1;
                self.delta2_table_index = self.table_index;
            }
        } else {
            self.discrim_val1 = self.discrim_val1.clamp(-DISCRIM_CLAMP, DISCRIM_CLAMP);
            self.discrim_val2 = self.discrim_val2.clamp(-DISCRIM_CLAMP, DISCRIM_CLAMP);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn val_dc_yuv_round_trip() {
        // 0b10 -> 0, 0b11 -> 4, 0b00001 -> 2
        let mut r = BitReader::new(&[0b1011_0000, 0b1000_0000]);
        assert_eq!(VAL_DC_YUV.decode(&mut r, "t").unwrap(), 0);
        assert_eq!(VAL_DC_YUV.decode(&mut r, "t").unwrap(), 4);
        assert_eq!(VAL_DC_YUV.decode(&mut r, "t").unwrap(), 2);
    }

    /// A prefix code must not have any codeword that prefixes another, and a
    /// transcribed table should carry each value exactly once over a contiguous
    /// range.
    ///
    /// Both catch the realistic transcription slips, being a mistyped bit
    /// length, a duplicated row, a dropped row.
    fn check_table(name: &str, t: &CodeTable) {
        for &(la, ca, _) in t.entries() {
            for &(lb, cb, _) in t.entries() {
                if la >= lb {
                    continue;
                }
                assert_ne!(cb >> (lb - la), ca, "{name}: {ca:b} prefixes {cb:b}");
            }
            assert!(
                la == 0 || ca < (1 << la),
                "{name}: code {ca:b} wider than its {la}-bit length"
            );
        }
        let mut values: Vec<u8> = t.entries().iter().map(|&(_, _, v)| v).collect();
        values.sort_unstable();
        let expected: Vec<u8> = (0..t.entries().len() as u8).collect();
        assert_eq!(values, expected, "{name}: values are not 0..n exactly once");
    }

    #[test]
    fn all_code_tables_are_well_formed() {
        check_table("VAL_DC_YUV", &VAL_DC_YUV);
        for (i, t) in ABS_LEVEL_INDEX.iter().enumerate() {
            check_table(&format!("ABS_LEVEL_INDEX[{i}]"), t);
        }
        for (i, t) in INDEX_A.iter().enumerate() {
            check_table(&format!("INDEX_A[{i}]"), t);
        }
        for (i, t) in FIRST_INDEX.iter().enumerate() {
            check_table(&format!("FIRST_INDEX[{i}]"), t);
        }
        check_table("RUN_INDEX", &RUN_INDEX);
        for (i, t) in NUM_CBPHP.iter().enumerate() {
            check_table(&format!("NUM_CBPHP[{i}]"), t);
        }
        for (i, t) in NUM_BLKCBPHP_9.iter().enumerate() {
            check_table(&format!("NUM_BLKCBPHP_9[{i}]"), t);
        }
        check_table("CBPLP_YUV1_444", &CBPLP_YUV1_444);
        check_table("CBPLP_YUV1_42X", &CBPLP_YUV1_42X);
        check_table("VALUE_012", &VALUE_012);
        check_table("NUM_CH_BLK", &NUM_CH_BLK);
    }

    #[test]
    fn value_indexed_tables_are_prefix_free() {
        // INDEX_B and RUN_VALUE do not run 0..n (INDEX_B skips no value but
        // orders them oddly; RUN_VALUE starts at 1), so only check the prefix
        // property for these.
        let prefix_free = |name: &str, t: &CodeTable| {
            for &(la, ca, _) in t.entries() {
                for &(lb, cb, _) in t.entries() {
                    if la >= lb {
                        continue;
                    }
                    assert_ne!(cb >> (lb - la), ca, "{name}: {ca:b} prefixes {cb:b}");
                }
            }
        };
        prefix_free("INDEX_B", &INDEX_B);
        for (i, t) in RUN_VALUE.iter().enumerate().skip(2) {
            prefix_free(&format!("RUN_VALUE[{i}]"), t);
        }
    }

    #[test]
    fn adapt1_switches_on_threshold_and_clamps_otherwise() {
        let mut a = AdaptiveVlc::init1();
        assert_eq!(a.table_index, 0);
        // Above the upper bound the table index rises and the discriminant
        // resets.
        a.discrim_val1 = 9;
        a.adapt1();
        assert_eq!((a.table_index, a.discrim_val1), (1, 0));
        // Already at the maximum index: no change, discriminant clamped.
        a.discrim_val1 = 900;
        a.adapt1();
        assert_eq!((a.table_index, a.discrim_val1), (1, 64));
        // Below the lower bound it falls back.
        a.discrim_val1 = -9;
        a.adapt1();
        assert_eq!((a.table_index, a.discrim_val1), (0, 0));
    }

    #[test]
    fn adapt2_tracks_delta_table_indices() {
        let mut a = AdaptiveVlc::init2();
        assert_eq!(
            (a.table_index, a.delta_table_index, a.delta2_table_index),
            (1, 0, 1)
        );
        // Rise to the maximum index: both delta tables track index - 1.
        a.discrim_val2 = 9;
        a.adapt2(2);
        assert_eq!(
            (a.table_index, a.delta_table_index, a.delta2_table_index),
            (2, 1, 1)
        );
        // Fall to 0: both delta tables track the index itself.
        a.discrim_val1 = -9;
        a.adapt2(2);
        assert_eq!(
            (a.table_index, a.delta_table_index, a.delta2_table_index),
            (1, 0, 1)
        );
        a.discrim_val1 = -9;
        a.adapt2(2);
        assert_eq!(
            (a.table_index, a.delta_table_index, a.delta2_table_index),
            (0, 0, 0)
        );
    }
}
}
