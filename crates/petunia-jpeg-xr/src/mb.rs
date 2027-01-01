// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Macroblock-layer parsing from 8.7.11 onwards, covering the four frequency
//! bands' per-macroblock syntax structures and the adaptive VLC instances they
//! drive.
//!
//! - DC: `MB_DC()` (Table 48), `DECODE_DC()` (49), `DECODE_ABS_LEVEL()` (50).
//! - Lowpass: `MB_LP()` (53), `REFINE_LP()` (54), and the shared run/level core
//!   `DECODE_BLOCK()` (72) with `DECODE_RUN()` (73) and `DECODE_INDEX()` (74).
//! - Highpass: `MB_CBPHP()` (57), `REFINE_CBPHP()` (8.7.17.3), `MB_HP()` (58)
//!   and `DECODE_BLOCK_ADAPTIVE()` (59).
//! - Flexbits: `MB_FLEXBITS()` (62), `BLOCK_FLEXBITS()` (64),
//!   `DECODE_FLEX()` (65).
//!
//! Callers own the tile-level context state, because the
//! `Initialize*`/`Adapt*`/`ResetTotals*` triggers depend on tile geometry that
//! the macroblock layer does not carry.

x86_v3_items! {
use crate::bits::BandReader;
use crate::error::{DecodeError, Result};
use crate::header::InternalClrFmt;
use crate::model::{CountCbplp, Model, ScanOrder, ScanState};
use crate::vlc::{
    ABS_LEVEL_INDEX, ABSLEVEL_INDEX_DELTA, AdaptiveVlc, CBPLP_YUV1_42X, CBPLP_YUV1_444,
    FIRST_INDEX, FIRST_INDEX_DELTA, INDEX_A, INDEX_B, INDEX1_DELTA, NUM_BLKCBPHP_9,
    NUM_BLKCBPHP_DELTA_5, NUM_BLKCBPHP_DELTA_9, NUM_CBPHP, NUM_CBPHP_DELTA, NUM_CH_BLK, RUN_INDEX,
    RUN_VALUE, VAL_DC_YUV, VALUE_012,
};

/// `iRemap[]` from Table 50, the initial level for each `ABS_LEVEL_INDEX`
/// below the escape value.
const REMAP: [i32; 6] = [2, 3, 4, 6, 10, 14];

/// `iFixedLen[]` from Table 50, the VLC refinement width for each
/// `ABS_LEVEL_INDEX` below the escape value.
const FIXED_LEN: [u32; 6] = [0, 0, 1, 2, 2, 2];

/// The DC band's adaptive VLC instances (5.5.5.2), initialized by
/// `InitializeDCVLC()` (Table 92).
#[derive(Debug, Clone, Copy)]
pub struct DcVlc {
    /// `AbslevelIndDCLum`.
    pub lum: AdaptiveVlc,
    /// `AbslevelIndDCChr`.
    pub chr: AdaptiveVlc,
}

impl Default for DcVlc {
    fn default() -> Self {
        Self::init()
    }
}

impl DcVlc {
    /// `InitializeDCVLC()` (Table 92).
    ///
    /// Both instances have exactly two code tables, so they use the
    /// one-discriminant initialization.
    pub const fn init() -> Self {
        Self {
            lum: AdaptiveVlc::init1(),
            chr: AdaptiveVlc::init1(),
        }
    }

    /// `AdaptDC()` (Table 98).
    pub fn adapt(&mut self) {
        self.lum.adapt1();
        self.chr.adapt1();
    }
}

/// `DECODE_ABS_LEVEL()` (Table 50) for the DC band.
///
/// `iBand`, `bChroma` and `iContext` only select which [`AdaptiveVlc`]
/// instance is in play; the caller resolves that and passes it in directly.
#[inline(always)]
pub fn decode_abs_level(r: &mut BandReader, vlc: &mut AdaptiveVlc) -> Result<i32> {
    let index = ABS_LEVEL_INDEX[vlc.table_index].decode(r, "ABS_LEVEL_INDEX")? as usize;
    vlc.discrim_val1 += ABSLEVEL_INDEX_DELTA[0][index];

    if index < 6 {
        let fixed = FIXED_LEN[index];
        let mut level = REMAP[index];
        if fixed > 0 {
            level += r.u32_nz(fixed, "LEVEL_REF")? as i32;
        }
        Ok(level)
    } else {
        // Escape mode: the refinement width is itself coded, in up to three
        // stages.
        let mut fixed = r.u32_nz(4, "FIXED_NUM")? + 4;
        if fixed == 19 {
            fixed += r.u32_nz(2, "FIXED_NUM_EXT")?;
            if fixed == 22 {
                fixed += r.u32_nz(3, "FIXED_NUM_EXT2")?;
            }
        }
        let level_ref = r.u32_nz(fixed, "LEVEL_REF")? as i64;
        Ok((2 + (1i64 << fixed) + level_ref) as i32)
    }
}

/// `DECODE_DC()` (Table 49).
#[inline]
fn decode_dc(
    r: &mut BandReader,
    model_bits: i32,
    vlc: &mut AdaptiveVlc,
    abs_level: bool,
) -> Result<i32> {
    let mut dc: i32 = 0;
    if abs_level {
        dc = decode_abs_level(r, vlc)? - 1;
    }
    if model_bits > 0 {
        let dc_ref = r.u32_nz(model_bits as u32, "DC_REF")? as i32;
        dc = (dc << model_bits) | dc_ref;
    }
    if dc != 0 && r.flag("SIGN_FLAG")? {
        // Wraps for the one value, of a crafted stream, that has no opposite.
        dc = dc.wrapping_neg();
    }
    Ok(dc)
}

/// Parse one macroblock's DC coefficient for every colour component into
/// `dc_input`, per `MB_DC()` in Table 48.
///
/// The caller owns the tile-level state (`vlc`, `model`) and is responsible
/// for the `InitializeDCVLC()` / `InitializeModelMB()` calls at the top-left
/// macroblock of a tile and the `AdaptDC()` call at the reset positions.
/// Those depend on tile geometry the macroblock layer does not carry.
pub fn mb_dc(
    r: &mut BandReader,
    vlc: &mut DcVlc,
    model: &mut Model,
    clr_fmt: InternalClrFmt,
    num_components: usize,
    dc_input: &mut [i32],
) -> Result<()> {
    const I_BAND: usize = 0;
    let mut lap_mean = [0i32; 2];

    match clr_fmt {
        InternalClrFmt::YOnly | InternalClrFmt::Yuvk | InternalClrFmt::NComponent => {
            for (n, out) in dc_input.iter_mut().enumerate().take(num_components) {
                let abs_level = r.flag("IS_DC_CH_FLAG")?;
                let m = usize::from(n != 0);
                if abs_level {
                    lap_mean[m] += 1;
                }
                // Table 48 sets bChroma = FALSE for every component on this
                // branch, so all components share the luma VLC instance even
                // when the format has chroma (YUVK).
                *out = decode_dc(r, model.m_bits[m], &mut vlc.lum, abs_level)?;
            }
        }
        _ => {
            // YUV420 / YUV422 / YUV444: one code word jointly signals the
            // zero/non-zero status of Y, U and V.
            let val = VAL_DC_YUV.decode(r, "VAL_DC_YUV")?;

            let abs_level = (val & 4) != 0;
            if abs_level {
                lap_mean[0] += 1;
            }
            dc_input[0] = decode_dc(r, model.m_bits[0], &mut vlc.lum, abs_level)?;

            let abs_level = (val & 2) != 0;
            if abs_level {
                lap_mean[1] += 1;
            }
            dc_input[1] = decode_dc(r, model.m_bits[1], &mut vlc.chr, abs_level)?;

            let abs_level = (val & 1) != 0;
            if abs_level {
                lap_mean[1] += 1;
            }
            dc_input[2] = decode_dc(r, model.m_bits[1], &mut vlc.chr, abs_level)?;
        }
    }

    model.update(lap_mean, I_BAND, clr_fmt, num_components);
    Ok(())
}

/// The eight adaptive VLC instances a non-DC band needs (5.5.5.3, 5.5.5.4).
///
/// `InitializeLPVLC()` (Table 93) and `InitializeHPVLC()` (Table 94) have the
/// same shape, as do `AdaptLP()` (Table 99) and the first eight lines of
/// `AdaptHP()` (Table 100), so one type serves both bands.
#[derive(Debug, Clone, Copy)]
pub struct BandVlc {
    pub first_ind_lum: AdaptiveVlc,
    pub ind_lum0: AdaptiveVlc,
    pub ind_lum1: AdaptiveVlc,
    pub first_ind_chr: AdaptiveVlc,
    pub ind_chr0: AdaptiveVlc,
    pub ind_chr1: AdaptiveVlc,
    pub abs_level0: AdaptiveVlc,
    pub abs_level1: AdaptiveVlc,
}

impl Default for BandVlc {
    fn default() -> Self {
        Self::init()
    }
}

impl BandVlc {
    pub const fn init() -> Self {
        Self {
            first_ind_lum: AdaptiveVlc::init2(),
            ind_lum0: AdaptiveVlc::init2(),
            ind_lum1: AdaptiveVlc::init2(),
            first_ind_chr: AdaptiveVlc::init2(),
            ind_chr0: AdaptiveVlc::init2(),
            ind_chr1: AdaptiveVlc::init2(),
            abs_level0: AdaptiveVlc::init1(),
            abs_level1: AdaptiveVlc::init1(),
        }
    }

    /// `AdaptLP()` from Table 99. `FIRST_INDEX` has five code tables and
    /// `INDEX_A` four, hence the differing maximum table indices.
    pub fn adapt(&mut self) {
        self.first_ind_lum.adapt2(4);
        self.ind_lum0.adapt2(3);
        self.ind_lum1.adapt2(3);
        self.first_ind_chr.adapt2(4);
        self.ind_chr0.adapt2(3);
        self.ind_chr1.adapt2(3);
        self.abs_level0.adapt1();
        self.abs_level1.adapt1();
    }

    #[inline(always)]
    fn abs_level(&mut self, r: &mut BandReader, context: u32) -> Result<i32> {
        let v = if context != 0 {
            &mut self.abs_level1
        } else {
            &mut self.abs_level0
        };
        decode_abs_level(r, v)
    }
}

/// `iRemap[]` from Table 73.
const RUN_REMAP: [i32; 15] = [1, 2, 3, 5, 7, 1, 2, 3, 5, 7, 1, 2, 3, 4, 5];
/// `iRunBin[]` from Table 73, indexed by `iMaxRun`.
///
/// The bin boundaries are 4..=6, 7..=10, 11..=14. The printed table's spacing
/// invites reading it as 4..=7 / 8..=11 / 12..=14, which selects the wrong run
/// code table for `iMaxRun` of 7 and 11 and desyncs the bitstream.
const RUN_BIN: [i32; 15] = [-1, -1, -1, -1, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0];
/// `iRunFixedLength[]` from Table 73.
const RUN_FIXED_LENGTH: [u32; 15] = [0, 0, 1, 1, 3, 0, 0, 1, 1, 2, 0, 0, 0, 0, 1];

/// `DECODE_RUN()` (Table 73).
///
/// Always inlined, like the index, level and code-table reads beside it. The
/// lowpass and highpass bands would otherwise share one copy of each, and
/// with two callers the compiler kept them as calls in the highpass loop,
/// whose band then took about an eighth longer on a 16-bit image (Arm
/// laptop).
///
/// 8.7.18.9.1 restricts `RUN_VALUE` to `2 <= iMaxRun < 5`; outside that range
/// the run is 1 with nothing parsed. `max_run` is signed because the caller's
/// `15 - iLocation` can go negative once the location passes the end of a
/// block, and such a run is likewise unparsed.
#[inline(always)]
pub fn decode_run(r: &mut BandReader, max_run: i32) -> Result<i32> {
    // `iMaxRun` of 1 codes a run of 1 with no bits; 0 (or less, once the
    // location has passed the end of the block) leaves the run at 0.
    if max_run <= 0 {
        return Ok(0);
    }
    if max_run == 1 {
        return Ok(1);
    }
    if max_run < 5 {
        return Ok(RUN_VALUE[max_run as usize].decode(r, "RUN_VALUE")? as i32);
    }
    let bin = RUN_BIN[max_run as usize];
    let index = (RUN_INDEX.decode(r, "RUN_INDEX")? as i32 + 5 * bin) as usize;
    let fixed = RUN_FIXED_LENGTH[index];
    let mut run = RUN_REMAP[index];
    if fixed > 0 {
        run += r.u32_nz(fixed, "RUN_REF")? as i32;
    }
    Ok(run)
}

/// `DECODE_FIRST_INDEX()` (Table 75).
#[inline(always)]
fn decode_first_index(r: &mut BandReader, vlc: &mut BandVlc, chroma: bool) -> Result<u32> {
    let v = if chroma {
        &mut vlc.first_ind_chr
    } else {
        &mut vlc.first_ind_lum
    };
    let fi = FIRST_INDEX[v.table_index].decode(r, "FIRST_INDEX")? as usize;
    v.discrim_val1 += FIRST_INDEX_DELTA[v.delta_table_index][fi];
    v.discrim_val2 += FIRST_INDEX_DELTA[v.delta2_table_index][fi];
    Ok(fi as u32)
}

/// `DECODE_INDEX()` (Table 74).
///
/// Only the `INDEX_A` path adapts; `INDEX_B` and `INDEX_C_FLAG` are fixed
/// codes used once the location reaches the end of the block.
#[inline(always)]
fn decode_index(
    r: &mut BandReader,
    vlc: &mut BandVlc,
    location: i32,
    chroma: bool,
    context: u32,
) -> Result<u32> {
    if location < 15 {
        let v = match (chroma, context != 0) {
            (true, true) => &mut vlc.ind_chr1,
            (true, false) => &mut vlc.ind_chr0,
            (false, true) => &mut vlc.ind_lum1,
            (false, false) => &mut vlc.ind_lum0,
        };
        let a = INDEX_A[v.table_index].decode(r, "INDEX_A")? as usize;
        v.discrim_val1 += INDEX1_DELTA[v.delta_table_index][a];
        v.discrim_val2 += INDEX1_DELTA[v.delta2_table_index][a];
        Ok(a as u32)
    } else if location == 15 {
        Ok(INDEX_B.decode(r, "INDEX_B")? as u32)
    } else {
        Ok(u32::from(r.flag("INDEX_C_FLAG")?))
    }
}

/// The run/level core shared by the LP and HP bands, `DECODE_BLOCK()` in
/// Table 72.
///
/// `coeff` receives interleaved `(run, level)` pairs and must hold at least 32
/// entries. Returns the number of non-zero coefficients decoded.
#[cfg_attr(not(target_arch = "x86_64"), inline(never))] // see the crate root
pub fn decode_block(
    r: &mut BandReader,
    vlc: &mut BandVlc,
    chroma: bool,
    coeff: &mut [i32],
    mut location: i32,
) -> Result<usize> {
    let mut num_nz = 1usize;

    let first_index = decode_first_index(r, vlc, chroma)?;
    let sign = r.flag("SIGN_FLAG")?;
    let mut sr = first_index & 1;
    let mut srn = first_index >> 2;
    let mut context = sr & srn;

    coeff[1] = if first_index & 2 != 0 {
        vlc.abs_level(r, context)?
    } else {
        1
    };
    if sign {
        coeff[1] = -coeff[1];
    }

    coeff[0] = 0;
    if sr == 0 {
        coeff[0] = decode_run(r, 15 - location)?;
    }
    location += coeff[0] + 1;

    while srn != 0 {
        sr = srn & 1;
        coeff[num_nz * 2] = 0;
        if sr == 0 {
            coeff[num_nz * 2] = decode_run(r, 15 - location)?;
        }
        location += coeff[num_nz * 2] + 1;

        let index = decode_index(r, vlc, location, chroma, context)?;
        srn = index >> 1;
        // The context narrows against the *newly decoded* srn, not the sr
        // computed at the top of this iteration. Table 72 reads `iContext &=
        // iSR`, but that leaves `iSR` write-only inside the loop (the run test
        // above uses it before this point and nothing reads it after), and
        // narrowing against `iSR` desyncs ~15% of conformance tiles.
        context &= srn;

        let sign = r.flag("SIGN_FLAG")?;
        coeff[num_nz * 2 + 1] = if index & 1 != 0 {
            vlc.abs_level(r, context)?
        } else {
            1
        };
        if sign {
            coeff[num_nz * 2 + 1] = -coeff[num_nz * 2 + 1];
        }

        num_nz += 1;
        if num_nz * 2 + 1 >= coeff.len() {
            return Err(DecodeError::OutOfRange(
                "DECODE_BLOCK produced more than 16 non-zero coefficients".into(),
            ));
        }
    }
    Ok(num_nz)
}

/// Expand a coded-block count into the 4-bit pattern naming *which* of the
/// four blocks are coded, per `REFINE_CBPHP()` in 8.7.17.3.
///
/// Counts 0 and 4 are unambiguous (none / all) and cost no bits; 1 and 3 need
/// two bits to name the single set or single clear block; 2 uses a short
/// prefix code over the six two-of-four patterns.
pub fn refine_cbphp(r: &mut BandReader, num: u32) -> Result<u32> {
    Ok(match num {
        1 => 1 << r.u32(2, "REFINE_CBPHP")?,
        2 => {
            if !r.flag("REFINE_CBPHP")? {
                if !r.flag("REFINE_CBPHP")? { 3 } else { 5 }
            } else if !r.flag("REFINE_CBPHP")? {
                if !r.flag("REFINE_CBPHP")? { 6 } else { 9 }
            } else if !r.flag("REFINE_CBPHP")? {
                10
            } else {
                12
            }
        }
        3 => 0x0F ^ (1 << r.u32(2, "REFINE_CBPHP")?),
        4 => 0x0F,
        _ => 0x00,
    })
}

/// `iHPScanMap[]` from Table 63, mapping a `CBPHP` bit position to the block
/// it describes.
///
/// `CBPHP` is grouped by 2x2 quadrant of the macroblock's 4x4 block grid, while
/// the blocks themselves are stored in raster order.
pub const HP_SCAN_MAP: [usize; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

/// The highpass band's adaptive VLC instances, being the eight a non-DC band
/// always needs plus the two that code the coded-block pattern.
///
/// `AdaptHP()` (Table 100) adapts all ten together, which is why they live in
/// one type even though `MB_CBPHP()` and `MB_HP()` are separate syntax
/// structures.
#[derive(Debug, Clone, Copy, Default)]
pub struct HpVlc {
    pub band: BandVlc,
    /// `NumCBPHP`.
    pub num_cbp: AdaptiveVlc,
    /// `NumBlkCBPHP`.
    pub num_blk_cbp: AdaptiveVlc,
}

impl HpVlc {
    /// `InitializeHPVLC()` (Table 94) together with `InitializeCBPHPVLC()`.
    pub const fn init() -> Self {
        Self {
            band: BandVlc::init(),
            num_cbp: AdaptiveVlc::init1(),
            num_blk_cbp: AdaptiveVlc::init1(),
        }
    }

    /// `AdaptHP()` (Table 100).
    pub fn adapt(&mut self) {
        self.band.adapt();
        self.num_cbp.adapt1();
        self.num_blk_cbp.adapt1();
    }
}

/// `NUM_BLKCBPHP()` (8.7.17.4.2). The chroma-free colour formats reuse the
/// `NUM_CBPHP` code tables and its five-symbol deltaDisc row; the others use
/// the nine-symbol tables, whose extra values carry the chroma blocks.
fn decode_num_blkcbphp(
    r: &mut BandReader,
    v: &mut AdaptiveVlc,
    clr_fmt: InternalClrFmt,
) -> Result<usize> {
    match clr_fmt {
        InternalClrFmt::YOnly | InternalClrFmt::Yuvk | InternalClrFmt::NComponent => {
            let n = NUM_CBPHP[v.table_index].decode(r, "NUM_BLKCBPHP")? as usize;
            v.discrim_val1 += NUM_BLKCBPHP_DELTA_5[0][n];
            Ok(n)
        }
        _ => {
            let n = NUM_BLKCBPHP_9[v.table_index].decode(r, "NUM_BLKCBPHP")? as usize;
            v.discrim_val1 += NUM_BLKCBPHP_DELTA_9[0][n];
            Ok(n)
        }
    }
}

/// Bit offsets within a YUV422 chroma component's 2x4 block grid, from
/// Table 57.
///
/// The same four offsets serve twice over, once to place a macroblock quadrant
/// and once to place the pattern coded within it.
#[inline]
fn chroma_shift_422(n: usize) -> u32 {
    [0, 1, 4, 5][n]
}

/// The block a `CBPHP` bit describes.
///
/// A sixteen-block component groups its bits by 2x2 quadrant of the 4x4 block
/// grid, so they need the scan map; subsampled chroma blocks are already in
/// coding order.
#[inline]
fn block_position(nblocks: usize, bit: usize) -> usize {
    if nblocks == 16 { HP_SCAN_MAP[bit] } else { bit }
}

/// Parse one macroblock's coded-block-pattern *differences* into `diff_cbp`,
/// one 16-bit pattern per colour component, per `MB_CBPHP()` in Table 57.
///
/// The differences still have to go through `PredCBPHP()` before they name the
/// blocks the highpass band codes.
pub fn mb_cbphp(
    r: &mut BandReader,
    vlc: &mut HpVlc,
    clr_fmt: InternalClrFmt,
    num_components: usize,
    diff_cbp: &mut [u32],
) -> Result<()> {
    /// `iFLC[]` from Table 57, the fixed-length refinement width per `iVal`.
    const FLC: [u32; 6] = [0, 2, 1, 2, 2, 0];
    /// `iOff[]` from Table 57, the code offset per `iVal`.
    const OFF: [usize; 6] = [0, 4, 2, 8, 12, 1];
    /// `iOut[]` from Table 57, mapping a code to a four-block pattern.
    const OUT: [u32; 16] = [0, 15, 3, 12, 1, 2, 4, 8, 5, 6, 9, 10, 7, 11, 13, 14];

    diff_cbp[..num_components].fill(0);

    // "Channels" is not "planes" here: the chroma-bearing formats code one
    // channel whose symbols carry the chroma blocks too, and only YUVK and
    // NCOMPONENT iterate over the components.
    let channels = match clr_fmt {
        InternalClrFmt::Yuvk | InternalClrFmt::NComponent => num_components,
        _ => 1,
    };

    for chan in 0..channels {
        let num_cbp = NUM_CBPHP[vlc.num_cbp.table_index].decode(r, "NUM_CBPHP")? as usize;
        vlc.num_cbp.discrim_val1 += NUM_CBPHP_DELTA[0][num_cbp];
        let cbp = refine_cbphp(r, num_cbp as u32)?;

        for blk in 0..4 {
            if cbp & (1 << blk) == 0 {
                continue;
            }
            let mut val = decode_num_blkcbphp(r, &mut vlc.num_blk_cbp, clr_fmt)? + 1;
            let mut blkcbp = 0u32;

            // Values of 6 and up only arise from the nine-symbol table and
            // signal that this quadrant codes chroma blocks as well; the top
            // value widens once more before the luma part is recovered.
            if val >= 6 {
                let chr_cbp = VALUE_012.decode(r, "CHR_CBP")? as u32;
                blkcbp = 0x10 * (chr_cbp + 1);
                if val >= 9 {
                    val += VALUE_012.decode(r, "NUM_BLKCBPHP_EXT")? as usize;
                }
                val -= 6;
            }
            if val >= OFF.len() {
                return Err(DecodeError::OutOfRange(format!(
                    "MB_CBPHP iVal {val} out of range (desynced bitstream)"
                )));
            }

            let mut code = OFF[val];
            if FLC[val] > 0 {
                code += r.u32(FLC[val], "BLKCBPHP_REF")? as usize;
            }
            blkcbp += OUT[code];

            match clr_fmt {
                InternalClrFmt::Yuv444 => {
                    diff_cbp[0] |= (blkcbp & 0xf) << (blk * 4);
                    for (bit, out) in [(0x10u32, 1usize), (0x20, 2)] {
                        if blkcbp & bit != 0 {
                            let n = NUM_CH_BLK.decode(r, "NUM_CH_BLK")? as u32;
                            diff_cbp[out] |= refine_cbphp(r, n + 1)? << (blk * 4);
                        }
                    }
                }
                InternalClrFmt::Yuv422 => {
                    diff_cbp[0] |= (blkcbp & 0xf) << (blk * 4);
                    for (bit, out) in [(0x10u32, 1usize), (0x20, 2)] {
                        if blkcbp & bit != 0 {
                            let v = VALUE_012.decode(r, "CBP_CH_BLK")? as usize;
                            diff_cbp[out] |= chroma_shift_422(v + 1) << chroma_shift_422(blk);
                        }
                    }
                }
                InternalClrFmt::Yuv420 => {
                    // Four chroma blocks, one per quadrant, so each quadrant
                    // contributes a single bit per chroma component.
                    diff_cbp[0] |= (blkcbp & 0xf) << (blk * 4);
                    diff_cbp[1] |= ((blkcbp >> 4) & 1) << blk;
                    diff_cbp[2] |= ((blkcbp >> 5) & 1) << blk;
                }
                _ => diff_cbp[chan] |= blkcbp << (blk * 4),
            }
        }
    }
    Ok(())
}

/// One coded highpass block, `DECODE_BLOCK_ADAPTIVE()` in Table 59, which
/// run/level decodes and places the levels directly through the adaptive scan.
///
/// `out` receives the block's 15 coefficients (positions 1..=15), already
/// scaled by `model_bits` the way `DECODE_FLEX()` expects to find them.
#[inline]
pub fn decode_block_adaptive(
    r: &mut BandReader,
    vlc: &mut BandVlc,
    scan: &mut ScanOrder,
    chroma: bool,
    model_bits: i32,
    out: &mut [i32],
) -> Result<usize> {
    let mut num_nz = 1usize;
    let mut location = 1i32;

    let first_index = decode_first_index(r, vlc, chroma)?;
    let sign = r.flag("SIGN_FLAG")?;
    let mut sr = first_index & 1;
    let mut srn = first_index >> 2;
    let mut context = sr & srn;

    let mut level = if first_index & 2 != 0 {
        vlc.abs_level(r, context)?
    } else {
        1
    };
    if sign {
        level = -level;
    }

    let run = if sr == 0 {
        decode_run(r, 15 - location)?
    } else {
        0
    };
    let pos = (location + run) as usize;
    if pos > 15 {
        return Err(DecodeError::OutOfRange(format!(
            "HP scan position {pos} exceeds 15 (desynced bitstream)"
        )));
    }
    out[scan.place(pos) - 1] = level << model_bits;
    location = (pos + 1) as i32;

    while srn != 0 {
        sr = srn & 1;
        let run = if sr == 0 {
            decode_run(r, 15 - location)?
        } else {
            0
        };
        let pos = (location + run) as usize;
        location = (pos + 1) as i32;

        let index = decode_index(r, vlc, location, chroma, context)?;
        srn = index >> 1;
        context &= srn;

        let sign = r.flag("SIGN_FLAG")?;
        let mut level = if index & 1 != 0 {
            vlc.abs_level(r, context)?
        } else {
            1
        };
        if sign {
            level = -level;
        }

        if pos > 15 {
            return Err(DecodeError::OutOfRange(format!(
                "HP scan position {pos} exceeds 15 (desynced bitstream)"
            )));
        }
        out[scan.place(pos) - 1] = level << model_bits;

        num_nz += 1;
        if num_nz >= 16 {
            return Err(DecodeError::OutOfRange(
                "DECODE_BLOCK produced more than 16 non-zero coefficients".into(),
            ));
        }
    }
    Ok(num_nz)
}

/// How many blocks one component of a macroblock holds, given the colour
/// format. It is sixteen for luma and every non-subsampled component, and four
/// or eight for subsampled chroma.
pub fn blocks_per_component(clr_fmt: InternalClrFmt, chroma: bool) -> usize {
    match (chroma, clr_fmt) {
        (true, InternalClrFmt::Yuv420) => 4,
        (true, InternalClrFmt::Yuv422) => 8,
        _ => 16,
    }
}

/// Parse one macroblock's highpass coefficients into `hp`, laid out as
/// `num_components` groups of 16 blocks of 15 coefficients, per `MB_HP()` in
/// Table 58.
///
/// `vertical_scan` comes from `MBHPMode`, which unlike `MBLPMode` is needed
/// *during* parsing because it selects the adaptive scan order. Returns the
/// model bits the blocks were parsed with, which `MB_FLEXBITS()` needs later
/// and which `UpdateModelMB()` is about to change.
#[allow(clippy::too_many_arguments)]
pub fn mb_hp(
    r: &mut BandReader,
    vlc: &mut HpVlc,
    model: &mut Model,
    scan: &mut ScanState,
    clr_fmt: InternalClrFmt,
    num_components: usize,
    hp_cbp: &[u32],
    vertical_scan: bool,
    hp: &mut [i32],
) -> Result<[i32; 2]> {
    const I_BAND: usize = 2;
    let model_bits = model.m_bits;
    let mut lap_mean = [0i32; 2];
    let scan_order = if vertical_scan {
        &mut scan.highpass_ver
    } else {
        &mut scan.highpass_hor
    };

    for (i, &component_cbp) in hp_cbp.iter().enumerate().take(num_components) {
        let chroma = i != 0;
        let m = usize::from(chroma);
        let nblocks = blocks_per_component(clr_fmt, chroma);
        let mask = (1u32 << nblocks) - 1;
        let mut cbp = component_cbp & mask;
        let comp_base = i * 16;
        let mbits = model_bits[m];

        while cbp != 0 {
            let block = cbp.trailing_zeros() as usize;
            cbp &= cbp - 1;
            let bpos = block_position(nblocks, block);
            let base = (comp_base + bpos) * 15;
            lap_mean[m] += decode_block_adaptive(
                r,
                &mut vlc.band,
                scan_order,
                chroma,
                mbits,
                &mut hp[base..base + 15],
            )? as i32;
        }
    }

    model.update(lap_mean, I_BAND, clr_fmt, num_components);
    Ok(model_bits)
}

/// Refine one highpass coefficient with its flexbits, per `DECODE_FLEX()` in
/// Table 65.
///
/// The `model_bits` scaling was already applied when the coefficient was
/// parsed, so the refinement only has to be shifted past the trimmed bits.
#[inline]
fn decode_flex(r: &mut BandReader, coeff: &mut i32, flexbits: u32, trim: u32) -> Result<()> {
    let flex_ref = r.u32_nz(flexbits, "FLEX_REF")?;
    let refinement = (flex_ref << trim) as i32;
    let c = *coeff;
    // Wraps like the branchless path in `mb_flexbits`: a coefficient the
    // stream already pushed to the edge of the range is a crafted one.
    *coeff = if c > 0 {
        c.wrapping_add(refinement)
    } else if c < 0 {
        c.wrapping_sub(refinement)
    } else if flex_ref != 0 && r.flag("SIGN_FLAG")? {
        // A coefficient the highpass band left at zero takes its sign from an
        // explicit flag, which is only present when the refinement is nonzero.
        refinement.wrapping_neg()
    } else {
        refinement
    };
    Ok(())
}

/// The flexbits band packet's per-macroblock body, `MB_FLEXBITS()` in
/// Table 62.
pub fn mb_flexbits(
    r: &mut BandReader,
    clr_fmt: InternalClrFmt,
    num_components: usize,
    model_bits: [i32; 2],
    trim: u32,
    hp: &mut [i32],
) -> Result<()> {
    let bytes = r.bytes();
    let len = bytes.len();

    for i in 0..num_components {
        let chroma = i != 0;
        let mbits = model_bits[usize::from(chroma)].max(0) as u32;
        let flexbits = mbits.saturating_sub(trim);
        if flexbits == 0 {
            continue;
        }
        let nblocks = blocks_per_component(clr_fmt, chroma);
        let comp_base = i * 16;
        // Worst-case bits for one component's blocks: every coefficient zero
        // with a nonzero refinement consumes `flexbits + 1` bits.
        let max_bytes = (nblocks * 15 * (flexbits as usize + 1)).div_ceil(8) + 8;
        let mut bit_pos = r.bit_pos();

        if flexbits <= 31 && (bit_pos >> 3) + max_bytes <= len {
            // Fast branchless path: all loads are in-bounds and no truncation
            // can occur within this component.
            let shift_ref = 64 - flexbits;
            let shift_sign = 63 - flexbits;
            let fb = flexbits;
            // The next bits sit at the top of `win`, `left` of them valid; a
            // coefficient takes at most `fb + 1`, and the window is reloaded
            // only when fewer remain, so most coefficients wait on shifts
            // alone rather than on a load.
            let load = |pos: usize| u64::from_be_bytes(bytes[pos >> 3..(pos >> 3) + 8].try_into().unwrap()) << (pos & 7);
            let mut win = load(bit_pos);
            let mut left = 64 - (bit_pos & 7) as u32;
            for block in 0..nblocks {
                let base = (comp_base + block_position(nblocks, block)) * 15;
                let blk = &mut hp[base..base + 15];
                for &t in &TRANSPOSE444[1..16] {
                    if left <= fb {
                        win = load(bit_pos);
                        left = 64 - (bit_pos & 7) as u32;
                    }
                    let flex_ref = (win >> shift_ref) as u32;
                    let refinement = (flex_ref << trim) as i32;
                    let slot = &mut blk[t - 1];
                    let c = *slot;
                    let sign_bit = ((win >> shift_sign) & 1) as i32;
                    // 1 when the coefficient is zero, else 0, in arithmetic:
                    // a branch on it mispredicts about every other time.
                    let zero = ((c | c.wrapping_neg()) >> 31) + 1;
                    let consume_sign = zero as u32 & u32::from(flex_ref != 0);
                    // The sign to apply: the coded one for a zero coefficient,
                    // the coefficient's own otherwise (`c >> 31` is 0 there).
                    let mask = (c >> 31) | -(sign_bit & zero);
                    *slot = c.wrapping_add((refinement ^ mask).wrapping_sub(mask));
                    let used = fb + consume_sign;
                    win <<= used;
                    left -= used;
                    bit_pos += used as usize;
                }
            }
            r.seek_bit(bit_pos);
        } else {
            for block in 0..nblocks {
                let base = (comp_base + block_position(nblocks, block)) * 15;
                let blk = &mut hp[base..base + 15];
                for &t in &TRANSPOSE444[1..16] {
                    decode_flex(r, &mut blk[t - 1], flexbits, trim)?;
                }
            }
        }
    }
    Ok(())
}

/// `REFINE_LP()` (Table 54).
#[inline]
fn refine_lp(r: &mut BandReader, coeff: i32, model_bits: i32) -> Result<i32> {
    let coeff_ref = r.u32_nz(model_bits as u32, "COEFF_REF")? as i32;
    Ok(if coeff > 0 {
        (coeff << model_bits).wrapping_add(coeff_ref)
    } else if coeff < 0 {
        (coeff << model_bits).wrapping_sub(coeff_ref)
    } else if coeff_ref != 0 && r.flag("SIGN_FLAG")? {
        coeff_ref.wrapping_neg()
    } else {
        coeff_ref
    })
}

/// `iTranspose444[]` from Table 53.
const TRANSPOSE444: [usize; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];
/// `iTranspose422[]` from Table 53.
const TRANSPOSE422: [usize; 8] = [0, 2, 1, 3, 4, 6, 5, 7];
/// `iTranspose420[]` from Table 53.
const TRANSPOSE420: [usize; 4] = [0, 2, 1, 3];

/// Parse one macroblock's lowpass coefficients into `lp_input`, laid out as
/// `num_components` groups of 16, per `MB_LP()` in Table 53.
///
/// As with [`mb_dc`], the caller owns the context initialization and the
/// `AdaptLP()` reset, which depend on tile geometry.
#[allow(clippy::too_many_arguments)]
pub fn mb_lp(
    r: &mut BandReader,
    vlc: &mut BandVlc,
    model: &mut Model,
    scan: &mut ScanState,
    counts: &mut CountCbplp,
    clr_fmt: InternalClrFmt,
    num_components: usize,
    lp_input: &mut [i32],
) -> Result<()> {
    const I_BAND: usize = 1;
    let mut lap_mean = [0i32; 2];
    let subsampled = matches!(clr_fmt, InternalClrFmt::Yuv420 | InternalClrFmt::Yuv422);
    let full_planes = if subsampled { 2 } else { num_components };

    // Coded block pattern lowpass.
    let cbplp: u32 = if matches!(
        clr_fmt,
        InternalClrFmt::Yuv420 | InternalClrFmt::Yuv422 | InternalClrFmt::Yuv444
    ) {
        let i_max = (full_planes as u32) * 4 - 5;
        let v = if counts.zero <= 0 || counts.max < 0 {
            let table = if clr_fmt == InternalClrFmt::Yuv444 {
                &CBPLP_YUV1_444
            } else {
                &CBPLP_YUV1_42X
            };
            let raw = table.decode(r, "CBPLP_YUV1")? as u32;
            if counts.max < counts.zero {
                i_max - raw
            } else {
                raw
            }
        } else {
            r.u32(full_planes as u32, "CBPLP_YUV2")?
        };
        counts.update(v, i_max);
        v
    } else {
        let mut v = 0u32;
        for n in 0..num_components {
            v |= r.u32(1, "CBPLP_CH_BIT")? << n;
        }
        v
    };

    lp_input.fill(0);

    let mut rl_coeffs = [0i32; 32];
    for n in 0..full_planes {
        let index = usize::from(n != 0);
        let mut num_non_zero = 0usize;

        if (cbplp >> n) & 1 != 0 {
            if subsampled && n != 0 {
                let location = match clr_fmt {
                    InternalClrFmt::Yuv420 => 10,
                    _ => 2,
                };
                num_non_zero = decode_block(r, vlc, true, &mut rl_coeffs, location)?;

                // The interleaved U/V coefficients are placed by a fixed
                // remap rather than the adaptive scan.
                let mut temp = [0i32; 14];
                const REMAP_ARR: [usize; 7] = [4, 1, 2, 3, 5, 6, 7];
                let remap_offset = usize::from(clr_fmt == InternalClrFmt::Yuv420);
                let count_chr = if clr_fmt == InternalClrFmt::Yuv422 {
                    14
                } else {
                    6
                };
                // A run that steps past the 14 interleaved positions belongs
                // to a desynced or corrupt stream, like an HP run past 15.
                let mut i = 0usize;
                for k in 0..num_non_zero {
                    let Some(pos) = usize::try_from(rl_coeffs[k * 2])
                        .ok()
                        .and_then(|run| i.checked_add(run))
                        .filter(|&p| p < temp.len())
                    else {
                        return Err(DecodeError::OutOfRange(format!(
                            "chroma LP scan position past {} (desynced bitstream)",
                            temp.len() - 1
                        )));
                    };
                    temp[pos] = rl_coeffs[k * 2 + 1];
                    i = pos + 1;
                }
                for k in 0..count_chr {
                    // The offset indexes iRemapArr, it does not shift its
                    // result: with `iRemapArr[k >> 1] + iRemapOffset` the
                    // 4:2:0 path would address iTranspose420[5] on a
                    // four-entry array, which no input can make valid.
                    let remap = REMAP_ARR[(k >> 1) + remap_offset];
                    let comp = (k & 1) + 1;
                    let slot = if clr_fmt == InternalClrFmt::Yuv420 {
                        TRANSPOSE420[remap]
                    } else {
                        TRANSPOSE422[remap]
                    };
                    lp_input[comp * 16 + slot] = temp[k];
                }
            } else {
                // Direct-place the 15 LP coefficients (positions 1..=15)
                // without an intermediate run/level scratch array.
                let out = &mut lp_input[n * 16 + 1..n * 16 + 16];
                num_non_zero =
                    decode_block_adaptive(r, vlc, &mut scan.lowpass, n != 0, 0, out)?;
            }
        }

        let model_bits = model.m_bits[index];
        lap_mean[index] += num_non_zero as i32;

        if model_bits > 0 {
            if subsampled && n != 0 {
                let (count, transpose): (usize, &[usize]) = if clr_fmt == InternalClrFmt::Yuv420 {
                    (4, &TRANSPOSE420)
                } else {
                    (8, &TRANSPOSE422)
                };
                for &t in &transpose[1..count] {
                    for comp in [1usize, 2] {
                        let slot = comp * 16 + t;
                        lp_input[slot] = refine_lp(r, lp_input[slot], model_bits)?;
                    }
                }
            } else {
                for &t in &TRANSPOSE444[1..16] {
                    let slot = n * 16 + t;
                    lp_input[slot] = refine_lp(r, lp_input[slot], model_bits)?;
                }
            }
        }
    }

    model.update(lap_mean, I_BAND, clr_fmt, num_components);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The one value with no opposite, which only crafted streams code, wraps.
    #[test]
    fn a_value_of_the_lowest_32_bits_keeps_its_sign() {
        // A refinement of 1 past 31 trimmed bits, and one of 32 bits, each with
        // the sign bit set after it.
        let mut coeff = 0;
        decode_flex(&mut BandReader::at(&[0b1100_0000; 16], 0), &mut coeff, 1, 31).unwrap();
        assert_eq!(coeff, i32::MIN);
        assert_eq!(refine_lp(&mut BandReader::at(&[&[0x80, 0, 0, 0, 0x80][..], &[0; 16]].concat(), 0), 0, 32).unwrap(), i32::MIN);
        // The code word of the escape, whichever of these it is, then a level of
        // 4 more bits, all set, and 26 bits of 0: 32 << 26, and a sign.
        let found = (1..=8).any(|len| {
            (0..1u128 << len).any(|word| {
                let rest = (0b1111u128 << 27 | 1) << (128 - len - 35);
                let bits = (word << (128 - len) | rest).to_be_bytes();
                decode_dc(&mut BandReader::at(&bits, 0), 26, &mut AdaptiveVlc::init1(), true).unwrap() == i32::MIN
            })
        });
        assert!(found);
    }

    /// Build a reader over a bit string written MSB-first, e.g. "1011".
    fn bits(s: &str) -> Vec<u8> {
        let mut out = vec![0u8; s.len().div_ceil(8)];
        for (i, c) in s.chars().enumerate() {
            if c == '1' {
                out[i / 8] |= 0x80 >> (i % 8);
            }
        }
        out
    }

    #[test]
    fn refine_cbphp_sets_exactly_num_bits() {
        // The returned pattern names which of four blocks are coded, so its
        // population count must equal the count that selected it, for every
        // reachable bit pattern of every branch.
        for (num, codes) in [
            (0u32, vec![""]),
            (1, vec!["00", "01", "10", "11"]),
            (2, vec!["00", "01", "100", "101", "110", "111"]),
            (3, vec!["00", "01", "10", "11"]),
            (4, vec![""]),
        ] {
            for b in codes {
                let data = bits(b);
                let mut r = BandReader::at(&data, 0);
                let v = refine_cbphp(&mut r, num).unwrap();
                assert!(v < 16, "num {num} bits {b}: {v:#x} is not 4 bits");
                assert_eq!(
                    v.count_ones(),
                    num,
                    "num {num} bits {b}: {v:#06b} has {} set",
                    v.count_ones()
                );
            }
        }
    }

    #[test]
    fn refine_cbphp_two_of_four_codes() {
        // The six two-of-four patterns, in code order.
        for (code, want) in [
            ("00", 3u32),
            ("01", 5),
            ("100", 6),
            ("101", 9),
            ("110", 10),
            ("111", 12),
        ] {
            let data = bits(code);
            let mut r = BandReader::at(&data, 0);
            assert_eq!(refine_cbphp(&mut r, 2).unwrap(), want, "code {code}");
        }
    }

    #[test]
    fn abs_level_low_index_uses_remap_table() {
        // Table index 0, code "01" -> ABS_LEVEL_INDEX 0 -> level 2, no
        // refinement bits.
        let data = bits("01");
        let mut r = BandReader::at(&data, 0);
        let mut v = AdaptiveVlc::init1();
        assert_eq!(decode_abs_level(&mut r, &mut v).unwrap(), 2);
        // deltaDisc for index 0 is +1.
        assert_eq!(v.discrim_val1, 1);
    }

    #[test]
    fn abs_level_applies_fixed_refinement() {
        // Code "11" -> index 2 -> remap 4, iFixedLen 1, then refinement bit 1
        // gives level 5.
        let data = bits("111");
        let mut r = BandReader::at(&data, 0);
        let mut v = AdaptiveVlc::init1();
        assert_eq!(decode_abs_level(&mut r, &mut v).unwrap(), 5);
    }

    #[test]
    fn abs_level_escape_mode() {
        //   00001  ABS_LEVEL_INDEX = 6 (escape, table 0)
        //   0000   FIXED_NUM = 0    -> iFixed = 4
        //   0000   LEVEL_REF = 0
        // level = 2 + (1 << 4) + 0 = 18
        let data = bits("0000100000000");
        let mut r = BandReader::at(&data, 0);
        let mut v = AdaptiveVlc::init1();
        assert_eq!(decode_abs_level(&mut r, &mut v).unwrap(), 18);
    }

    #[test]
    fn abs_level_escape_widens_twice() {
        //   00001  index 6 (escape)
        //   1111   FIXED_NUM = 15   -> iFixed = 19, triggers the first widening
        //   11     FIXED_NUM_EXT = 3 -> iFixed = 22, triggers the second
        //   000    FIXED_NUM_EXT2 = 0 -> iFixed stays 22
        //   22 zero bits of LEVEL_REF
        let data = bits(&("00001111111000".to_owned() + &"0".repeat(22)));
        let mut r = BandReader::at(&data, 0);
        let mut v = AdaptiveVlc::init1();
        assert_eq!(
            decode_abs_level(&mut r, &mut v).unwrap(),
            2 + (1i64 << 22) as i32
        );
    }

    /// Refine one block's 15 coefficients, per `BLOCK_FLEXBITS()` in Table 64.
    ///
    /// `TRIM_FLEXBITS` discards that many low bits of each coefficient's
    /// refinement; if it swallows the whole width the block codes nothing.
    fn block_flexbits(
        r: &mut BandReader,
        model_bits: i32,
        trim: u32,
        block: &mut [i32],
    ) -> Result<()> {
        let flexbits = model_bits.max(0) as u32;
        let Some(flexbits) = flexbits.checked_sub(trim).filter(|&n| n > 0) else {
            return Ok(());
        };
        for &t in &TRANSPOSE444[1..16] {
            decode_flex(r, &mut block[t - 1], flexbits, trim)?;
        }
        Ok(())
    }

    /// The flexbits loop that refines a whole component in place against
    /// `DECODE_FLEX()` one coefficient at a time ([`block_flexbits`]), for
    /// every width the fast loop takes, several trims, and coefficients at
    /// zero, at one either side, at the ends of the range and in between.
    #[test]
    fn flexbits_loop_matches_one_coefficient_at_a_time() {
        let mut seed = 0x2545_f491_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let picks = [0, 0, 0, 1, -1, 2, -7, i32::MAX, i32::MIN, i32::MAX - 3, i32::MIN + 5, 1 << 20, -(1 << 20)];
        for flexbits in 1..=31u32 {
            for trim in [0u32, 1, 2, 5] {
                for round in 0..4 {
                    // Room for all three components at the widest code, so
                    // every one of them takes the fast loop.
                    let data: Vec<u8> = (0..3 * (16 * 15 * 32 / 8 + 8) + 64).map(|_| next() as u8).collect();
                    let mut hp = vec![0i32; 3 * crate::decode::HP_PER_COMPONENT];
                    for c in hp.iter_mut() {
                        let r = next();
                        *c = if r % 3 == 0 { picks[(r >> 8) as usize % picks.len()] } else { (r >> 16) as i32 >> (r % 31) };
                    }
                    let model = [(flexbits + trim) as i32, (flexbits + trim) as i32 - (round & 1)];
                    let start = round as usize * 3;

                    let mut whole = hp.clone();
                    let mut r = BandReader::at(&data, start);
                    mb_flexbits(&mut r, InternalClrFmt::Yuv444, 3, model, trim, &mut whole).unwrap();

                    let mut one = hp.clone();
                    let mut s = BandReader::at(&data, start);
                    for i in 0..3 {
                        let m = model[usize::from(i != 0)];
                        for block in 0..16 {
                            let base = (i * 16 + block_position(16, block)) * 15;
                            block_flexbits(&mut s, m, trim, &mut one[base..base + 15]).unwrap();
                        }
                    }
                    assert_eq!(whole, one, "flexbits {flexbits} trim {trim} round {round}");
                    assert_eq!(r.bit_pos(), s.bit_pos(), "flexbits {flexbits} trim {trim} round {round}");
                }
            }
        }
    }

    #[test]
    fn dc_sign_flag_only_read_for_nonzero() {
        // model_bits = 0, abs_level = false -> iDC stays 0 and no SIGN_FLAG
        // is consumed.
        let data = bits("1");
        let mut r = BandReader::at(&data, 0);
        let mut v = AdaptiveVlc::init1();
        assert_eq!(decode_dc(&mut r, 0, &mut v, false).unwrap(), 0);
        assert_eq!(r.bit_pos(), 0, "no bits consumed for a zero DC");
    }

    #[test]
    fn dc_model_bits_shift_in_refinement() {
        // abs_level = false, model_bits = 3, DC_REF = 0b101 = 5, then
        // SIGN_FLAG = 1 negates.
        let data = bits("1011");
        let mut r = BandReader::at(&data, 0);
        let mut v = AdaptiveVlc::init1();
        assert_eq!(decode_dc(&mut r, 3, &mut v, false).unwrap(), -5);
    }
}
}
