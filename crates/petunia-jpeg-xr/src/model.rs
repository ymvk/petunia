// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Context models the parser adapts as it walks a tile, covering adaptive
//! coefficient normalization (8.12), CBPLP state (8.9), CBPHP prediction state
//! (8.10) and the adaptive inverse scanning tables (8.11).
//!
//! Scan-order arrays are kept 1-based, with index 0 unused, to match the
//! spec's own indexing. The transcription risk of re-basing them outweighs
//! the one wasted element.

x86_v3_items! {
use crate::header::InternalClrFmt;

// ---------------------------------------------------------------------------
// 8.12 Adaptive coefficient normalization
// ---------------------------------------------------------------------------

/// `MAX_COMPONENTS`, the width of the `iWeight1` rows in Table 116.
const MAX_COMPONENTS: usize = 16;

/// `iModelWeight` from Table 116.
const MODEL_WEIGHT: i32 = 70;

/// `iWeight0[3]` from Table 116, indexed by `iBand`.
const WEIGHT0: [i32; 3] = [240, 12, 1];

/// `iWeight1[3][MAX_COMPONENTS]` from Table 116, indexed by
/// `[iBand][NumComponents - 1]`.
const WEIGHT1: [[i32; MAX_COMPONENTS]; 3] = [
    [
        0, 240, 120, 80, 60, 48, 40, 34, 30, 27, 24, 22, 20, 18, 17, 16,
    ],
    [0, 12, 6, 4, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1],
    [0, 16, 8, 5, 4, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1],
];

/// `iWeight2[6]` from Table 116, three YUV420 entries then three YUV422 ones.
const WEIGHT2: [i32; 6] = [120, 37, 2, 120, 18, 1];

/// The `Model` data structure of 5.5.6, holding per-band normalization state,
/// with index 0 for luma and index 1 for chroma.
#[derive(Debug, Clone, Copy, Default)]
pub struct Model {
    pub m_state: [i32; 2],
    pub m_bits: [i32; 2],
}

impl Model {
    /// `InitializeModelMB()` (Table 115).
    pub fn init(i_band: usize) -> Self {
        let bits = (2 - i_band as i32) * 4;
        Self {
            m_state: [0, 0],
            m_bits: [bits, bits],
        }
    }

    /// `UpdateModelMB()` (Table 116).
    ///
    /// `lap_mean` is consumed by value. The pseudocode scales it in place, and
    /// the caller does not read the scaled values afterwards.
    pub fn update(
        &mut self,
        mut lap_mean: [i32; 2],
        i_band: usize,
        clr_fmt: InternalClrFmt,
        num_components: usize,
    ) {
        lap_mean[0] *= WEIGHT0[i_band];
        match clr_fmt {
            InternalClrFmt::Yuv420 => lap_mean[1] *= WEIGHT2[i_band],
            InternalClrFmt::Yuv422 => lap_mean[1] *= WEIGHT2[3 + i_band],
            _ => {
                // NumComponents can exceed the tabulated range for
                // NCOMPONENT images; the last row entry is the smallest
                // weight, so saturate rather than index out of bounds.
                let idx = (num_components - 1).min(MAX_COMPONENTS - 1);
                lap_mean[1] *= WEIGHT1[i_band][idx];
                if i_band == 2 {
                    lap_mean[1] >>= 4;
                }
            }
        }

        let num_models = if clr_fmt == InternalClrFmt::YOnly {
            1
        } else {
            2
        };
        // `j` indexes three parallel arrays (lap_mean, m_state, m_bits), so
        // the range loop stays closer to the pseudocode than an iterator over
        // any one of them.
        #[allow(clippy::needless_range_loop)]
        for j in 0..num_models {
            let mut ms = self.m_state[j];
            let mut delta = (lap_mean[j] - MODEL_WEIGHT) >> 2;
            if delta <= -8 {
                delta += 4;
                if delta < -16 {
                    delta = -16;
                }
                ms += delta;
                if ms < -8 {
                    if self.m_bits[j] == 0 {
                        ms = -8;
                    } else {
                        ms = 0;
                        self.m_bits[j] -= 1;
                    }
                }
            } else if delta >= 8 {
                delta -= 4;
                if delta > 15 {
                    delta = 15;
                }
                ms += delta;
                if ms > 8 {
                    if self.m_bits[j] >= 15 {
                        self.m_bits[j] = 15;
                        ms = 8;
                    } else {
                        ms = 0;
                        self.m_bits[j] += 1;
                    }
                }
            }
            self.m_state[j] = ms;
        }
    }
}

// ---------------------------------------------------------------------------
// 8.9 Adaptation of CBPLP state variables
// ---------------------------------------------------------------------------

/// `CountZeroCBPLP` / `CountMaxCBPLP` (5.5.8).
#[derive(Debug, Clone, Copy)]
pub struct CountCbplp {
    pub zero: i32,
    pub max: i32,
}

impl Default for CountCbplp {
    fn default() -> Self {
        Self::init()
    }
}

impl CountCbplp {
    /// `InitializeCountCBPLP()` (Table 103).
    pub const fn init() -> Self {
        Self { zero: 1, max: 1 }
    }

    /// `UpdateCountCBPLP()` (Table 104).
    pub fn update(&mut self, cbplp: u32, i_max: u32) {
        self.zero += 1 - (4 * i32::from(cbplp == 0));
        self.zero = self.zero.clamp(-8, 7);
        self.max += 1 - (4 * i32::from(cbplp == i_max));
        self.max = self.max.clamp(-8, 7);
    }
}

// ---------------------------------------------------------------------------
// 8.10 Adaptive CBPHP prediction
// ---------------------------------------------------------------------------

/// The `CBPHPModel` data structure (5.5.7), indexed 0 for luma, 1 for chroma.
#[derive(Debug, Clone, Copy)]
pub struct CbphpModel {
    pub state: [i32; 2],
    pub count_ones: [i32; 2],
    pub count_zeroes: [i32; 2],
}

impl Default for CbphpModel {
    fn default() -> Self {
        Self::init()
    }
}

/// The already-predicted CBPHP of the two macroblocks CBPHP prediction can
/// seed from, each `None` at the corresponding edge of the *tile* (prediction
/// never crosses a tile boundary).
#[derive(Debug, Clone, Copy, Default)]
pub struct CbphpNeighbours {
    pub left: Option<u32>,
    pub top: Option<u32>,
}

impl CbphpNeighbours {
    /// The single seed bit mode-0 prediction starts from, which is the left
    /// macroblock's bit `left_shift`, else the upper macroblock's bit
    /// `top_shift`, else 1 at the tile's first macroblock.
    fn seed(self, left_shift: u32, top_shift: u32) -> u32 {
        match (self.left, self.top) {
            (Some(l), _) => (l >> left_shift) & 1,
            (None, Some(t)) => (t >> top_shift) & 1,
            (None, None) => 1,
        }
    }
}

impl CbphpModel {
    /// `InitializeCBPHPModel()` (Table 105).
    pub const fn init() -> Self {
        Self {
            state: [0, 0],
            count_ones: [-4, -4],
            count_zeroes: [4, 4],
        }
    }

    /// Turn one channel's parsed CBPHP *difference* into the 16-bit
    /// coded-block pattern, per `PredCBPHP444()` in Table 66.
    ///
    /// Mode 0 propagates a single seed bit through the macroblock with a
    /// cascade of shifted exclusive-ors; mode 2 inverts every bit; mode 1
    /// leaves the difference as-is. The seed comes from the block above or to
    /// the left of the macroblock, or is 1 at the tile's first macroblock.
    pub fn predict_444(&mut self, diff: u32, chroma: bool, nb: CbphpNeighbours) -> u32 {
        let i = usize::from(chroma);
        let mut cbp = diff;
        match self.state[i] {
            0 => {
                cbp ^= nb.seed(5, 10);
                cbp ^= 0x02 & (cbp << 1);
                cbp ^= 0x10 & (cbp << 3);
                cbp ^= 0x20 & (cbp << 1);
                cbp ^= (cbp & 0x33) << 2;
                cbp ^= (cbp & 0xcc) << 6;
                cbp ^= (cbp & 0x3300) << 2;
            }
            2 => cbp ^= 0xffff,
            _ => {}
        }
        self.update(i, cbp.count_ones() as i32);
        cbp
    }

    /// `PredCBPHP422()` from Table 67, with eight blocks, so a shorter cascade
    /// and a doubled `NOrig`.
    pub fn predict_422(&mut self, diff: u32, nb: CbphpNeighbours) -> u32 {
        let mut cbp = diff;
        match self.state[1] {
            0 => {
                cbp ^= nb.seed(1, 6);
                cbp ^= 0x02 & (cbp << 1);
                cbp ^= 0x0c & (cbp << 2);
                cbp ^= 0x30 & (cbp << 2);
                cbp ^= 0xc0 & (cbp << 2);
            }
            2 => cbp ^= 0xff,
            _ => {}
        }
        self.update(1, cbp.count_ones() as i32 * 2);
        cbp
    }

    /// `PredCBPHP420()` from Table 68, with four blocks and `NOrig` scaled by
    /// four.
    pub fn predict_420(&mut self, diff: u32, nb: CbphpNeighbours) -> u32 {
        let mut cbp = diff;
        match self.state[1] {
            0 => {
                cbp ^= nb.seed(1, 2);
                cbp ^= 0x02 & (cbp << 1);
                cbp ^= 0x0c & (cbp << 2);
            }
            2 => cbp ^= 0xf,
            _ => {}
        }
        self.update(1, cbp.count_ones() as i32 * 4);
        cbp
    }

    /// `UpdateCBPHPModel()` (Table 106).
    pub fn update(&mut self, i: usize, n_orig: i32) {
        const N_DIFF: i32 = 3;
        self.count_ones[i] = (self.count_ones[i] + n_orig - N_DIFF).clamp(-16, 15);
        self.count_zeroes[i] = (self.count_zeroes[i] + 16 - n_orig - N_DIFF).clamp(-16, 15);
        self.state[i] = if self.count_ones[i] < 0 {
            if self.count_ones[i] < self.count_zeroes[i] {
                1
            } else {
                2
            }
        } else if self.count_zeroes[i] < 0 {
            2
        } else {
            0
        };
    }
}

// ---------------------------------------------------------------------------
// 8.11 Adaptive inverse scanning
// ---------------------------------------------------------------------------

/// `ScanOrder0[i]` from Table 107, 1-based, with index 0 unused.
const SCAN_ORDER0: [u8; 16] = [0, 4, 1, 5, 8, 2, 9, 6, 12, 3, 10, 13, 7, 14, 11, 15];

/// `ScanOrder1[i]` from Table 107, 1-based, with index 0 unused.
const SCAN_ORDER1: [u8; 16] = [0, 1, 2, 5, 4, 3, 6, 9, 8, 7, 12, 15, 13, 10, 11, 14];

/// `ScanTotals[i]` from Table 108, 1-based, with index 0 unused.
const SCAN_TOTALS: [u16; 16] = [0, 32, 30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4];

/// One adaptive scan order plus the totals that drive its reordering.
#[derive(Debug, Clone, Copy)]
pub struct ScanOrder {
    pub order: [u8; 16],
    pub totals: [u16; 16],
}

impl ScanOrder {
    const fn new(order: [u8; 16]) -> Self {
        Self {
            order,
            totals: SCAN_TOTALS,
        }
    }

    /// Reset only the totals (`ResetTotalsAdaptiveScanLP/HP()`, Tables 111,
    /// 112).
    ///
    /// The scan order itself persists across the reset.
    pub fn reset_totals(&mut self) {
        self.totals = SCAN_TOTALS;
    }

    /// Return the block position for scan slot `i`, bump its total, and bubble
    /// it one place earlier when it overtakes its predecessor.
    ///
    /// This is the common body of `AdaptiveLPScan()` and `AdaptiveHPScan()`,
    /// Tables 113 and 114.
    pub fn place(&mut self, i: usize) -> usize {
        let k = self.order[i] as usize;
        self.totals[i] += 1;
        if i > 1 && self.totals[i] > self.totals[i - 1] {
            self.totals.swap(i, i - 1);
            self.order.swap(i, i - 1);
        }
        k
    }
}

/// The three adaptive scan orders of 8.11.1.
#[derive(Debug, Clone, Copy)]
pub struct ScanState {
    pub lowpass: ScanOrder,
    pub highpass_hor: ScanOrder,
    pub highpass_ver: ScanOrder,
}

impl Default for ScanState {
    fn default() -> Self {
        Self::init()
    }
}

impl ScanState {
    /// `InitializeAdaptiveScanLP()` + `InitializeAdaptiveScanHP()`
    /// (Tables 109, 110).
    pub const fn init() -> Self {
        Self {
            lowpass: ScanOrder::new(SCAN_ORDER0),
            highpass_hor: ScanOrder::new(SCAN_ORDER0),
            highpass_ver: ScanOrder::new(SCAN_ORDER1),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_init_per_band() {
        // MBits = (2 - iBand) * 4: 8 for DC, 4 for LP, 0 for HP.
        assert_eq!(Model::init(0).m_bits, [8, 8]);
        assert_eq!(Model::init(1).m_bits, [4, 4]);
        assert_eq!(Model::init(2).m_bits, [0, 0]);
    }

    #[test]
    fn model_bits_floor_at_zero() {
        // A strongly negative delta with MBits already 0 pins MState at -8
        // rather than decrementing MBits below zero.
        let mut m = Model::init(2);
        assert_eq!(m.m_bits, [0, 0]);
        m.update([0, 0], 2, InternalClrFmt::Yuv444, 3);
        assert_eq!(m.m_bits, [0, 0]);
        assert_eq!(m.m_state[0], -8);
    }

    #[test]
    fn yonly_updates_luma_model_only() {
        let mut m = Model::init(0);
        m.update([0, 0], 0, InternalClrFmt::YOnly, 1);
        // Chroma state is left untouched when there is no chroma.
        assert_eq!(m.m_state[1], 0);
    }

    #[test]
    fn count_cbplp_saturates() {
        let mut c = CountCbplp::init();
        for _ in 0..50 {
            c.update(1, 4); // neither zero nor max
        }
        assert_eq!((c.zero, c.max), (7, 7));
        for _ in 0..50 {
            c.update(0, 0); // both zero and max
        }
        assert_eq!((c.zero, c.max), (-8, -8));
    }

    #[test]
    fn cbphp_model_states() {
        let mut m = CbphpModel::init();
        // n_orig == 16 drives count_ones up and count_zeroes down.
        for _ in 0..20 {
            m.update(0, 16);
        }
        assert_eq!(m.state[0], 2);
        assert_eq!(m.count_ones[0], 15);
    }

    #[test]
    fn cbphp_mode0_propagates_the_seed() {
        // Mode 0 codes "same as the neighbour": a zero difference must resolve
        // to every block coded or none, decided solely by the seed bit. The
        // widths differ per colour format, so each cascade is checked against
        // its own all-ones value.
        for (set, clear, width) in [
            (
                CbphpNeighbours {
                    left: Some(1 << 5),
                    top: None,
                },
                CbphpNeighbours {
                    left: Some(0),
                    top: None,
                },
                0xffffu32,
            ),
            (
                CbphpNeighbours {
                    left: None,
                    top: Some(1 << 10),
                },
                CbphpNeighbours {
                    left: None,
                    top: Some(0),
                },
                0xffff,
            ),
        ] {
            assert_eq!(CbphpModel::init().predict_444(0, false, set), width);
            assert_eq!(CbphpModel::init().predict_444(0, false, clear), 0);
        }
        // The tile's first macroblock has no neighbour and seeds with 1.
        let first = CbphpNeighbours::default();
        assert_eq!(CbphpModel::init().predict_444(0, false, first), 0xffff);
        assert_eq!(CbphpModel::init().predict_422(0, first), 0xff);
        assert_eq!(CbphpModel::init().predict_420(0, first), 0xf);
    }

    #[test]
    fn cbphp_mode0_is_a_bijection() {
        // The cascade is a fixed affine map over the difference bits, so it
        // must be invertible: two different differences can never predict the
        // same pattern. A mistyped mask would collapse the map and this
        // catches that without knowing the intended masks.
        for seed in [0u32, 1] {
            let nb = CbphpNeighbours {
                left: Some(seed << 5),
                top: None,
            };
            let mut seen = vec![false; 0x10000];
            for diff in 0..0x10000u32 {
                let v = CbphpModel::init().predict_444(diff, false, nb) as usize;
                assert!(!seen[v], "seed {seed}: two differences predict {v:#06x}");
                seen[v] = true;
            }
        }
    }

    #[test]
    fn scan_order_bubbles_on_overtake() {
        let mut s = ScanOrder::new(SCAN_ORDER0);
        let (a, b) = (s.order[2], s.order[3]);
        // Slot 3 starts 2 below slot 2 (28 vs 30); three hits overtake it.
        s.place(3);
        s.place(3);
        assert_eq!(s.order[3], b, "not yet overtaken");
        s.place(3);
        assert_eq!((s.order[2], s.order[3]), (b, a), "slots swapped");
    }

    #[test]
    fn scan_slot_one_never_bubbles() {
        // The i > 1 guard keeps slot 1 pinned no matter how often it is hit.
        let mut s = ScanOrder::new(SCAN_ORDER0);
        let first = s.order[1];
        for _ in 0..100 {
            s.place(1);
        }
        assert_eq!(s.order[1], first);
    }
}
}
