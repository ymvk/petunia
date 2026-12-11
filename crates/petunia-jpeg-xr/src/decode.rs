// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The decoding process of clause 9, covering coefficient decoding for all
//! four frequency bands.
//!
//! The pipeline runs one band at a time over the whole image plane, in
//! codestream order.
//!
//! 1. [`decode_dc_band`] parses, remaps (9.5.1) and predicts (9.6.1).
//! 2. [`parse_lp_band`] parses and remaps (9.5.2), and [`finish_lp_band`]
//!    predicts (9.6.2).
//! 3. [`parse_hp_band`] runs `MB_CBPHP()`, `PredCBPHP()` and `MB_HP()`.
//! 4. [`parse_flexbits_band`] refines the highpass coefficients.
//! 5. [`propagate_hp_predictions`] applies highpass prediction (9.6.3), which
//!    can only run once the flexbits are folded in.
//! 6. [`dequantize`] scales every band at once (9.8).
//!
//! Coefficients stay quantized until step 6, and dequantizing earlier changes
//! the output. Prediction is defined on quantized
//! values, and `CalcHPPredMode()` weighs quantized lowpass magnitudes across
//! luma *and* chroma (which carry different quantizers) so dequantizing
//! earlier changes the mode it picks. That mode selects the highpass scan
//! order, so it would desync the bitstream, not merely shift pixel values.
//!
//! `PredDCLP` is a separate array from `MbDCLP` for the same family of
//! reasons. It publishes exactly the seven slots prediction propagates, under
//! indices that do not match the slot numbers.

x86_v3_items! {
use crate::bits::BitReader;
use crate::error::{DecodeError, Result};
use crate::header::{CodedImage, InternalClrFmt, QpSet};
use crate::mb::{DcVlc, mb_dc};
use crate::model::Model;
use crate::tile::{Band, BandPacket};

/// Turn a quantization parameter into a scaling factor, per `QuantMap()` in
/// Table 149.
///
/// `scaled_shift` is 1 for the luma component and 0 otherwise.
pub fn quant_map(qp: u32, scaled_shift: i32, scaled_flag: bool) -> i32 {
    if qp == 0 {
        return 1;
    }
    let (man, exp): (i32, i32) = if !scaled_flag {
        const NOT_SCALED_SHIFT: i32 = -2;
        let qp = qp as i32;
        if qp < 32 {
            ((qp + 3) >> 2, 0)
        } else if qp < 48 {
            ((16 + (qp % 16) + 1) >> 1, (qp >> 4) + NOT_SCALED_SHIFT)
        } else {
            (16 + (qp % 16), (qp >> 4) - 1 + NOT_SCALED_SHIFT)
        }
    } else {
        let qp = qp as i32;
        if qp < 16 {
            (qp, scaled_shift)
        } else {
            (16 + (qp % 16), ((qp >> 4) - 1) + scaled_shift)
        }
    };
    man << exp
}

/// The DC prediction direction, `MBDCMode` in 9.6.1.3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DcPredMode {
    /// Predict from the left macroblock, coded `0`.
    Left,
    /// Predict from the top macroblock, coded `1`.
    Top,
    /// Predict from both, coded `2`.
    Both,
    /// No prediction, coded `3`.
    None,
}

/// Highpass coefficients per component per macroblock, being 16 blocks of 15.
///
/// Subsampled chroma uses only the first 4 or 8 blocks; keeping the stride at
/// 16 for every component makes the indexing uniform at the cost of some
/// unused space in those formats.
pub(crate) const HP_PER_COMPONENT: usize = 16 * 15;

/// Slots `PredDCLP` publishes per component per macroblock (DC at 0, LP at
/// 1..=6).
const PRED_STRIDE: usize = 7;

/// Zero block returned by [`CoeffPlane::hp_block`] when a plane has no
/// highpass band.
static ZERO_HP_BLOCK: [i32; 15] = [0; 15];

/// The transform-coefficient plane of one image plane, holding
/// `MbDCLP[MBx][MBy][i][j]` and `MbHP[MBx][MBy][i][k][j]`, the parallel
/// `PredDCLP` prediction carries, and the per-macroblock state later bands
/// need.
///
/// Coefficients stay quantized for the whole parse. Prediction runs on
/// quantized values and `CalcHPPredMode()` weighs quantized lowpass
/// magnitudes, so dequantizing early would both break prediction and change
/// the highpass scan order. [`dequantize`] applies the scaling once every band
/// has been read.
///
/// The plane covers the macroblocks of the tiles a decode reads, which for a
/// window of a large image is a small part of it. Sized to the whole image, a
/// 512 px window of a 2056 x 2464 subblock zeroed about 65 MB of coefficients,
/// which took as long as parsing the window's blocks, and two such decodes at
/// once ran slower than one after the other.
pub struct CoeffPlane {
    /// The plane's first macroblock column and row in the coded image.
    pub mb_x0: usize,
    pub mb_y0: usize,
    /// The plane's size in macroblocks.
    pub mb_width: usize,
    pub mb_height: usize,
    pub num_components: usize,
    dclp: Vec<i32>,
    pred: Vec<i32>,
    hp: Vec<i32>,
    /// Nonzero if macroblock component `(mb, i)` has any coded highpass or
    /// flexbits data in `hp`; zero entries are logically all-zero without
    /// touching `hp`.
    hp_coded: Vec<u8>,
    /// The per-macroblock LP QP index, `MBQPIndexLP[MBx][MBy]`.
    ///
    /// Empty when every macroblock uses QP index 0.
    lp_qp_index: Vec<u8>,
    /// `MBQPIndexHP[MBx][MBy]`, empty when every macroblock uses QP index 0.
    hp_qp_index: Vec<u8>,
    /// `MBHPMode[MBx][MBy]`, kept because the flexbits band runs after the
    /// highpass band and prediction propagation happens only once both have.
    hp_pred_mode: Vec<HpPredMode>,
    /// The `MBits` the highpass band parsed each macroblock with, which its
    /// flexbits refinement must reuse.
    hp_model_bits: Vec<[u8; 2]>,
}

impl Drop for CoeffPlane {
    fn drop(&mut self) {
        crate::recycle::give(std::mem::take(&mut self.dclp));
        crate::recycle::give(std::mem::take(&mut self.hp));
        crate::recycle::give(std::mem::take(&mut self.pred));
    }
}

impl CoeffPlane {
    fn new(mb_x0: usize, mb_y0: usize, mb_width: usize, mb_height: usize, num_components: usize) -> Self {
        let mbs = mb_width * mb_height;
        Self {
            mb_x0,
            mb_y0,
            mb_width,
            mb_height,
            num_components,
            dclp: crate::recycle::zeroed(mbs * num_components * 16),
            pred: crate::recycle::zeroed(mbs * num_components * PRED_STRIDE),
            hp: Vec::new(),
            hp_coded: Vec::new(),
            lp_qp_index: Vec::new(),
            hp_qp_index: Vec::new(),
            hp_pred_mode: Vec::new(),
            hp_model_bits: Vec::new(),
        }
    }

    fn ensure_hp(&mut self) {
        let mbs = self.mb_width * self.mb_height;
        let comps = mbs * self.num_components;
        let need = comps * HP_PER_COMPONENT;
        if self.hp.len() < need {
            // Only macroblock components marked in `hp_coded` are zeroed and
            // read; uncoded components stay untouched.
            self.hp = crate::recycle::overwritten(need);
        }
        if self.hp_coded.len() < comps {
            self.hp_coded = vec![0; comps];
        }
    }

    #[inline(always)]
    fn lp_qp(&self, mb: usize) -> usize {
        self.lp_qp_index.get(mb).copied().unwrap_or(0) as usize
    }

    #[inline(always)]
    fn hp_qp(&self, mb: usize) -> usize {
        self.hp_qp_index.get(mb).copied().unwrap_or(0) as usize
    }

    /// Where macroblock `(mbx, mby)` of the coded image sits in the plane's
    /// per-macroblock arrays.
    #[inline(always)]
    fn mb(&self, mbx: usize, mby: usize) -> usize {
        (mby - self.mb_y0) * self.mb_width + (mbx - self.mb_x0)
    }

    /// One block's 15 highpass coefficients.
    #[inline]
    pub fn hp_block(&self, mbx: usize, mby: usize, i: usize, block: usize) -> &[i32] {
        if self.hp.is_empty() {
            return &ZERO_HP_BLOCK;
        }
        let mb = self.mb(mbx, mby);
        let comp = mb * self.num_components + i;
        if self.hp_coded[comp] == 0 {
            return &ZERO_HP_BLOCK;
        }
        let k = (comp * 16 + block) * 15;
        &self.hp[k..k + 15]
    }

    /// All 240 highpass coefficients of one macroblock component, or `None`
    /// when the component has no coded highpass or flexbits data.
    #[inline(always)]
    pub(crate) fn hp_comp(&self, mbx: usize, mby: usize, i: usize) -> Option<&[i32; HP_PER_COMPONENT]> {
        if self.hp.is_empty() {
            return None;
        }
        let mb = self.mb(mbx, mby);
        let comp = mb * self.num_components + i;
        if self.hp_coded[comp] == 0 {
            return None;
        }
        let k = comp * HP_PER_COMPONENT;
        self.hp[k..k + HP_PER_COMPONENT].try_into().ok()
    }

    /// All 16 DC/LP coefficients of one macroblock component.
    #[inline(always)]
    pub(crate) fn dclp_comp(&self, mbx: usize, mby: usize, i: usize) -> &[i32; 16] {
        let k = self.idx(mbx, mby, i, 0);
        self.dclp[k..k + 16].try_into().unwrap()
    }

    #[inline(always)]
    fn idx(&self, mbx: usize, mby: usize, i: usize, j: usize) -> usize {
        ((self.mb(mbx, mby) * self.num_components) + i) * 16 + j
    }

    #[inline(always)]
    fn pred_idx(&self, mbx: usize, mby: usize, i: usize, j: usize) -> usize {
        ((self.mb(mbx, mby) * self.num_components) + i) * PRED_STRIDE + j
    }

    /// `MbDCLP[MBx][MBy][i][j]`.
    #[inline(always)]
    pub fn get(&self, mbx: usize, mby: usize, i: usize, j: usize) -> i32 {
        self.dclp[self.idx(mbx, mby, i, j)]
    }

    #[inline(always)]
    fn set(&mut self, mbx: usize, mby: usize, i: usize, j: usize, v: i32) {
        let k = self.idx(mbx, mby, i, j);
        self.dclp[k] = v;
    }

    /// `PredDCLP[MBx][MBy][i][j]`.
    #[inline(always)]
    fn pred(&self, mbx: usize, mby: usize, i: usize, j: usize) -> i32 {
        self.pred[self.pred_idx(mbx, mby, i, j)]
    }

    /// The DC value of every component of one macroblock.
    pub fn dc(&self, mbx: usize, mby: usize) -> &[i32] {
        let k = self.idx(mbx, mby, 0, 0);
        // Components are 16 apart; expose the raw span and let callers step.
        &self.dclp[k..k + self.num_components * 16]
    }
}

/// `CalcDCPredMode()` (Table 128).
fn calc_dc_pred_mode(
    plane: &CoeffPlane,
    mbx: usize,
    mby: usize,
    left_edge: bool,
    top_edge: bool,
    clr_fmt: InternalClrFmt,
) -> DcPredMode {
    match (left_edge, top_edge) {
        (true, true) => return DcPredMode::None,
        (true, false) => return DcPredMode::Top,
        (false, true) => return DcPredMode::Left,
        (false, false) => {}
    }

    let left = plane.pred(mbx - 1, mby, 0, 0);
    let top = plane.pred(mbx, mby - 1, 0, 0);
    let top_left = plane.pred(mbx - 1, mby - 1, 0, 0);

    // The strengths are summed in 64 bits. A crafted stream can carry DC
    // values whose differences, scaled and summed, leave the 32-bit range,
    // and the mode chosen must not depend on how a wrapped sum came out.
    let d = |a: i32, b: i32| (i64::from(a) - i64::from(b)).abs();
    let (str_hor, str_ver) = match clr_fmt {
        InternalClrFmt::YOnly | InternalClrFmt::NComponent => (d(top_left, left), d(top_left, top)),
        _ => {
            let left_u = plane.pred(mbx - 1, mby, 1, 0);
            let top_u = plane.pred(mbx, mby - 1, 1, 0);
            let top_left_u = plane.pred(mbx - 1, mby - 1, 1, 0);
            let left_v = plane.pred(mbx - 1, mby, 2, 0);
            let top_v = plane.pred(mbx, mby - 1, 2, 0);
            let top_left_v = plane.pred(mbx - 1, mby - 1, 2, 0);
            let scale: i64 = match clr_fmt {
                InternalClrFmt::Yuv420 => 8,
                InternalClrFmt::Yuv422 => 4,
                _ => 2,
            };
            (
                d(top_left, left) * scale + d(top_left_u, left_u) + d(top_left_v, left_v),
                d(top_left, top) * scale + d(top_left_u, top_u) + d(top_left_v, top_v),
            )
        }
    };

    const OR_WT: i64 = 4;
    if str_hor * OR_WT < str_ver {
        DcPredMode::Top
    } else if str_ver * OR_WT < str_hor {
        DcPredMode::Left
    } else {
        DcPredMode::Both
    }
}

/// Compute the mode, apply the prediction, then publish the result into
/// `PredDCLP`, per `DCPredictionGeneral()` in Table 127.
fn dc_prediction_general(
    plane: &mut CoeffPlane,
    mbx: usize,
    mby: usize,
    left_edge: bool,
    top_edge: bool,
    clr_fmt: InternalClrFmt,
) {
    let mode = calc_dc_pred_mode(plane, mbx, mby, left_edge, top_edge, clr_fmt);

    // Table 129: DCCoefficientPrediction(). Skipped entirely for mode 3.
    //
    // The pseudocode assigns iLeft and iTop unconditionally, but each is only
    // in range when the corresponding neighbour exists: `Left` and `Both`
    // imply the macroblock is not on the tile's left edge, `Top` and `Both`
    // that it is not on the top edge. Reading them lazily keeps the
    // out-of-range access from happening at all.
    if mode != DcPredMode::None {
        for i in 0..plane.num_components {
            let cur = plane.get(mbx, mby, i, 0);
            let updated = match mode {
                DcPredMode::Left => cur.wrapping_add(plane.pred(mbx - 1, mby, i, 0)),
                DcPredMode::Top => cur.wrapping_add(plane.pred(mbx, mby - 1, i, 0)),
                DcPredMode::Both => {
                    let left = plane.pred(mbx - 1, mby, i, 0);
                    let top = plane.pred(mbx, mby - 1, i, 0);
                    // The subsampled chroma components round the average up;
                    // luma and all non-subsampled formats round down.
                    if i == 0 || !matches!(clr_fmt, InternalClrFmt::Yuv420 | InternalClrFmt::Yuv422)
                    {
                        cur.wrapping_add(top.wrapping_add(left) >> 1)
                    } else {
                        cur.wrapping_add(top.wrapping_add(left).wrapping_add(1) >> 1)
                    }
                }
                DcPredMode::None => unreachable!(),
            };
            plane.set(mbx, mby, i, 0, updated);
        }
    }

    // Table 130: UpdateDCPredictionVariables(). Runs for every mode, and
    // before dequantization, so PredDCLP carries quantized values.
    for i in 0..plane.num_components {
        let v = plane.get(mbx, mby, i, 0);
        let k = plane.pred_idx(mbx, mby, i, 0);
        plane.pred[k] = v;
    }
}

/// The result of decoding the DC band, with the per-tile end positions that
/// make a desync detectable.
pub struct DcBand {
    pub plane: CoeffPlane,
    /// Byte offset just past each tile's DC packet, after the trailing
    /// `BYTE_ALIGNMENT_BIT` padding of Table 40. Indexed by tile; `None` for
    /// tiles with no DC packet.
    ///
    /// A correct parse lands exactly on the start of the next packet in the
    /// codestream, so this is the cheapest end-to-end check that every VLC
    /// table and adaptation rule consumed the right number of bits.
    pub tile_end_byte: Vec<Option<usize>>,
}

/// Decode the DC band of every tile into a [`CoeffPlane`].
///
/// Prediction never crosses a tile boundary (`CalcDCPredMode()` degrades to
/// "predict from top", "predict from left" or "no prediction" at tile edges)
/// so tiles are independent here.
pub fn decode_dc_band(
    ci: &CodedImage,
    packets: &[BandPacket],
    codestream: &[u8],
) -> Result<DcBand> {
    let ih = &ci.image;
    let plane_hdr = &ci.primary;
    let nc = plane_hdr.num_components;
    let clr_fmt = plane_hdr.internal_clr_fmt;

    let cols = ih.num_tile_cols();
    // The macroblocks of the tiles read, which every later band and the
    // reconstruction stay within. Every band's tiles count, not just the DC
    // band's. An index table can leave a tile's DC packet absent and still
    // locate its other bands, and those bands must land inside the plane. The
    // tile's DC values are then zero, which is what NOTE 1 of 8.7.10.1
    // suggests for a tile packet the decoder cannot use.
    let mut rows = (usize::MAX, 0);
    let mut spans = (usize::MAX, 0);
    for packet in packets {
        let (row, col) = (packet.tile / cols, packet.tile % cols);
        rows = (rows.0.min(row), rows.1.max(row + 1));
        spans = (spans.0.min(col), spans.1.max(col + 1));
    }
    let mut plane = if rows.0 < rows.1 {
        let (x0, x1) = (ih.left_mb_index_of_tile[spans.0] as usize, ih.left_mb_index_of_tile[spans.1] as usize);
        let (y0, y1) = (ih.top_mb_index_of_tile[rows.0] as usize, ih.top_mb_index_of_tile[rows.1] as usize);
        CoeffPlane::new(x0, y0, x1 - x0, y1 - y0, nc)
    } else {
        CoeffPlane::new(0, 0, 0, 0, nc)
    };
    let mut tile_end_byte = vec![None; ih.num_tiles()];

    let mut dc_input = vec![0i32; nc];

    for packet in packets.iter().filter(|p| p.band == Band::Dc) {
        let (tile_row, tile_col) = (packet.tile / cols, packet.tile % cols);
        let left_mb = ih.left_mb_index_of_tile[tile_col] as usize;
        let right_mb = ih.left_mb_index_of_tile[tile_col + 1] as usize;
        let top_mb = ih.top_mb_index_of_tile[tile_row] as usize;
        let bottom_mb = ih.top_mb_index_of_tile[tile_row + 1] as usize;

        // A tile with no DC QP set has an unusable quantizer; reject it here
        // rather than at dequantization, where the tile is out of context.
        if packet.quant.dc.is_none() {
            return Err(DecodeError::OutOfRange(format!(
                "tile {} has no DC QP set",
                packet.tile
            )));
        }

        let mut r = BitReader::new(codestream);
        r.seek_bit(packet.body_start_bit);

        let mut vlc = DcVlc::init();
        let mut model = Model::init(0);
        dc_input.fill(0);

        for mby in top_mb..bottom_mb {
            for mbx in left_mb..right_mb {
                let left_edge = mbx == left_mb;
                let top_edge = mby == top_mb;

                // Table 48: bInitializeContext at the tile's top-left MB.
                if left_edge && top_edge {
                    vlc = DcVlc::init();
                    model = Model::init(0);
                }

                mb_dc(&mut r, &mut vlc, &mut model, clr_fmt, nc, &mut dc_input)?;

                // 9.5.1 DCMBCoefficientRemap() (Table 123).
                for (i, &v) in dc_input.iter().enumerate() {
                    plane.set(mbx, mby, i, 0, v);
                }

                // 9.6.1.1 DCPredictionGeneral(). Dequantization is deferred to
                // [`dequantize`]: the later bands' prediction and mode
                // decisions all read quantized coefficients.
                dc_prediction_general(&mut plane, mbx, mby, left_edge, top_edge, clr_fmt);

                // Table 48: bResetContext, then AdaptDC().
                let reset = mbx == right_mb - 1 || (mbx - left_mb).is_multiple_of(16);
                if reset {
                    vlc.adapt();
                }
            }
        }

        // Table 40 closes TILE_DC() with byte-alignment padding.
        r.align_to_byte();
        tile_end_byte[packet.tile] = Some(r.byte_pos());
    }

    Ok(DcBand {
        plane,
        tile_end_byte,
    })
}

/// Parse the LP band of every tile, checking bit consumption.
///
/// This currently stops after `LPMBCoefficientRemap()` (9.5.2). LP prediction
/// (9.6.2) and dequantization (9.8.2) are not applied yet, so the coefficients
/// it writes into `plane` are remapped but unpredicted. The returned end
/// positions are already meaningful, because they verify the whole LP parse
/// consumed exactly the bits the index table accounts for.
pub fn parse_lp_band(
    ci: &CodedImage,
    packets: &[BandPacket],
    codestream: &[u8],
    plane: &mut CoeffPlane,
) -> Result<Vec<Option<usize>>> {
    use crate::mb::{BandVlc, mb_lp};
    use crate::model::{CountCbplp, ScanState};

    let ih = &ci.image;
    let plane_hdr = &ci.primary;
    let nc = plane_hdr.num_components;
    let clr_fmt = plane_hdr.internal_clr_fmt;
    let cols = ih.num_tile_cols();
    let mut tile_end_byte = vec![None; ih.num_tiles()];

    if !plane_hdr.bands_present.has_lowpass() {
        return Ok(tile_end_byte);
    }

    let mut lp_input = vec![0i32; nc * 16];

    for packet in packets.iter().filter(|p| p.band == Band::Lowpass) {
        let (tile_row, tile_col) = (packet.tile / cols, packet.tile % cols);
        let left_mb = ih.left_mb_index_of_tile[tile_col] as usize;
        let right_mb = ih.left_mb_index_of_tile[tile_col + 1] as usize;
        let top_mb = ih.top_mb_index_of_tile[tile_row] as usize;
        let bottom_mb = ih.top_mb_index_of_tile[tile_row + 1] as usize;

        let mut r = BitReader::new(codestream);
        r.seek_bit(packet.body_start_bit);

        let mut vlc = BandVlc::init();
        let mut model = Model::init(1);
        let mut scan = ScanState::init();
        let mut counts = CountCbplp::init();
        let num_lp_qps = packet.quant.lp.len();
        let has_lp_qp_index = packet.quant.lp_qp_index_present();
        if has_lp_qp_index && plane.lp_qp_index.is_empty() {
            plane.lp_qp_index = vec![0; plane.mb_width * plane.mb_height];
        }

        for mby in top_mb..bottom_mb {
            for mbx in left_mb..right_mb {
                let left_edge = mbx == left_mb;
                let top_edge = mby == top_mb;

                // Table 53: bInitializeContext at the tile's top-left MB.
                if left_edge && top_edge {
                    counts = CountCbplp::init();
                    vlc = BandVlc::init();
                    scan = ScanState::init();
                    model = Model::init(1);
                }
                // bResetTotals every 16 macroblocks across the tile.
                if (mbx - left_mb).is_multiple_of(16) {
                    scan.lowpass.reset_totals();
                }

                // Table 42: LP_QP_INDEX is coded per macroblock only when the
                // tile carries more than one LP QP set and does not reuse DC's.
                if has_lp_qp_index {
                    let q = crate::tile::decode_qp_index(&mut r, num_lp_qps)?;
                    let mb = plane.mb(mbx, mby);
                    plane.lp_qp_index[mb] = q as u8;
                }

                mb_lp(
                    &mut r,
                    &mut vlc,
                    &mut model,
                    &mut scan,
                    &mut counts,
                    clr_fmt,
                    nc,
                    &mut lp_input,
                )?;

                // 9.5.2 LPMBCoefficientRemap() (Table 124), non-subsampled
                // case: coefficients 1..=15 map straight across.
                let base = plane.idx(mbx, mby, 0, 0);
                for i in 0..nc {
                    plane.dclp[base + i * 16 + 1..base + i * 16 + 16]
                        .copy_from_slice(&lp_input[i * 16 + 1..i * 16 + 16]);
                }

                let reset = mbx == right_mb - 1 || (mbx - left_mb).is_multiple_of(16);
                if reset {
                    vlc.adapt();
                }
            }
        }

        r.align_to_byte();
        tile_end_byte[packet.tile] = Some(r.byte_pos());
    }

    Ok(tile_end_byte)
}

/// The LP prediction direction, `MBLPMode` in 9.6.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LpPredMode {
    Left,
    Top,
    None,
}

/// Which DC/LP slots LP prediction moves, for one component geometry
/// (Tables 132-137).
///
/// Every entry is a `(slot, index)` pair, and the two numbers differ.
/// `slot` is a position in the macroblock's 16-entry DC-LP array, while
/// `index` names one of the seven `PredDCLP` publication slots the neighbour
/// exposes. Conflating them is the easiest way to get LP prediction subtly
/// wrong.
struct LpPredGeometry {
    /// Fed from the left neighbour under `MBLPMode` Left.
    left: &'static [(usize, usize)],
    /// Fed from the upper neighbour under `MBLPMode` Top.
    top: &'static [(usize, usize)],
    /// The coefficients this component publishes for its own neighbours.
    publish: &'static [(usize, usize)],
}

/// Full-resolution components, taking the top row of the 4x4 block array
/// (slots 1, 2, 3) and its left column (slots 4, 8, 12), six slots in all.
const LP_GEOM_FULL: LpPredGeometry = LpPredGeometry {
    left: &[(4, 4), (8, 5), (12, 6)],
    top: &[(1, 1), (2, 2), (3, 3)],
    publish: &[(1, 1), (2, 2), (3, 3), (4, 4), (8, 5), (12, 6)],
};

/// YUV422 chroma, a 2x4 block array, so only slots 1, 2, 4, 5, 6 participate.
const LP_GEOM_422: LpPredGeometry = LpPredGeometry {
    left: &[(4, 4), (2, 2), (6, 6)],
    top: &[(4, 4), (1, 5)],
    publish: &[(1, 1), (2, 2), (4, 4), (5, 5), (6, 6)],
};

/// YUV420 chroma, a 2x2 block array with one slot per direction.
const LP_GEOM_420: LpPredGeometry = LpPredGeometry {
    left: &[(2, 2)],
    top: &[(1, 1)],
    publish: &[(1, 1), (2, 2)],
};

/// `LPPredictionGeneral()` (9.6.2.2).
///
/// LP prediction is only allowed between macroblocks that share an LP
/// quantizer. Otherwise the residual would be added to a differently-scaled
/// neighbour, which is why the DC mode alone does not determine `MBLPMode`.
fn lp_prediction(
    plane: &mut CoeffPlane,
    mbx: usize,
    mby: usize,
    dc_mode: DcPredMode,
    clr_fmt: InternalClrFmt,
    nc: usize,
) {
    let cur_qp = plane.lp_qp(plane.mb(mbx, mby));
    let mode = match dc_mode {
        DcPredMode::Left if cur_qp == plane.lp_qp(plane.mb(mbx - 1, mby)) => LpPredMode::Left,
        DcPredMode::Top if cur_qp == plane.lp_qp(plane.mb(mbx, mby - 1)) => LpPredMode::Top,
        _ => LpPredMode::None,
    };

    for i in 0..nc {
        let geom = match (i, clr_fmt) {
            (0, _) => &LP_GEOM_FULL,
            (_, InternalClrFmt::Yuv422) => &LP_GEOM_422,
            (_, InternalClrFmt::Yuv420) => &LP_GEOM_420,
            _ => &LP_GEOM_FULL,
        };

        let (pairs, dx, dy) = match mode {
            LpPredMode::Left => (geom.left, 1, 0),
            LpPredMode::Top => (geom.top, 0, 1),
            LpPredMode::None => (&[][..], 0, 0),
        };
        for &(slot, index) in pairs {
            let v = plane.get(mbx, mby, i, slot).wrapping_add(plane.pred(mbx - dx, mby - dy, i, index));
            plane.set(mbx, mby, i, slot, v);
        }

        // YUV422 chroma carries one extra step, inside the macroblock: the
        // second row's first slot predicts from the first row's. The reference
        // applies it under `MBLPMode` Top and under None when `MBDCMode` is
        // Top; since Top implies `MBDCMode` Top and Left excludes it, the
        // condition reduces to "`MBDCMode` is Top".
        if i > 0 && clr_fmt == InternalClrFmt::Yuv422 && dc_mode == DcPredMode::Top {
            let v = plane.get(mbx, mby, i, 5).wrapping_add(plane.get(mbx, mby, i, 1));
            plane.set(mbx, mby, i, 5, v);
        }

        for &(slot, index) in geom.publish {
            let v = plane.get(mbx, mby, i, slot);
            let k = plane.pred_idx(mbx, mby, i, index);
            plane.pred[k] = v;
        }
    }
}

/// Apply LP prediction (9.6.2) to a plane whose LP coefficients have already
/// been parsed and remapped by [`parse_lp_band`].
///
/// The coefficients stay quantized; [`dequantize`] scales them once every band
/// has been read.
pub fn finish_lp_band(
    ci: &CodedImage,
    packets: &[BandPacket],
    plane: &mut CoeffPlane,
) -> Result<()> {
    let ih = &ci.image;
    let hdr = &ci.primary;
    if !hdr.bands_present.has_lowpass() {
        return Ok(());
    }
    let nc = hdr.num_components;
    let cols = ih.num_tile_cols();

    for packet in packets.iter().filter(|p| p.band == Band::Lowpass) {
        let (tile_row, tile_col) = (packet.tile / cols, packet.tile % cols);
        let left_mb = ih.left_mb_index_of_tile[tile_col] as usize;
        let right_mb = ih.left_mb_index_of_tile[tile_col + 1] as usize;
        let top_mb = ih.top_mb_index_of_tile[tile_row] as usize;
        let bottom_mb = ih.top_mb_index_of_tile[tile_row + 1] as usize;

        for mby in top_mb..bottom_mb {
            for mbx in left_mb..right_mb {
                let dc_mode = calc_dc_pred_mode(
                    plane,
                    mbx,
                    mby,
                    mbx == left_mb,
                    mby == top_mb,
                    hdr.internal_clr_fmt,
                );
                lp_prediction(plane, mbx, mby, dc_mode, hdr.internal_clr_fmt, nc);
            }
        }
    }
    // `PredDCLP` is never read after LP prediction finishes; recycle it before
    // the much larger highpass buffer is allocated.
    crate::recycle::give(std::mem::take(&mut plane.pred));
    Ok(())
}

/// The highpass prediction direction, `MBHPMode` in 9.6.3.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HpPredMode {
    /// Predict from the block to the left, coded `0`.
    Left,
    /// Predict from the block above, coded `1`.
    Top,
    /// No prediction, coded `2`.
    #[default]
    None,
}

/// Weigh the macroblock's lowpass energy along its top edge against its left
/// edge, per `CalcHPPredMode()` in Table 131.
///
/// The coefficients read here must be predicted but not dequantized. Both
/// strengths mix luma and chroma, which carry different quantizers, so
/// dequantizing first reweights the comparison and can pick a different mode.
/// Unlike `MBLPMode`, this mode selects the highpass scan order, so a
/// wrong answer desyncs the bitstream rather than just corrupting pixels.
fn calc_hp_pred_mode(
    plane: &CoeffPlane,
    mbx: usize,
    mby: usize,
    clr_fmt: InternalClrFmt,
) -> HpPredMode {
    let lp = |i: usize, j: usize| i64::from(plane.get(mbx, mby, i, j)).abs();
    // Slots 1, 2, 3 are the top row of the luma block array and 4, 8, 12 its
    // left column.
    let mut hor = lp(0, 1) + lp(0, 2) + lp(0, 3);
    let mut ver = lp(0, 4) + lp(0, 8) + lp(0, 12);
    match clr_fmt {
        InternalClrFmt::YOnly | InternalClrFmt::NComponent => {}
        InternalClrFmt::Yuv420 => {
            hor += lp(1, 1) + lp(2, 1);
            ver += lp(1, 2) + lp(2, 2);
        }
        InternalClrFmt::Yuv422 => {
            hor += lp(1, 1) + lp(2, 1) + lp(1, 5) + lp(2, 5);
            ver += lp(1, 2) + lp(2, 2) + lp(1, 6) + lp(2, 6);
        }
        // YUV444 and YUVK: chroma has the same block geometry as luma.
        _ => {
            hor += lp(1, 1) + lp(2, 1);
            ver += lp(1, 4) + lp(2, 4);
        }
    }

    const OR_WT: i64 = 4;
    if hor * OR_WT < ver {
        HpPredMode::Left
    } else if ver * OR_WT < hor {
        HpPredMode::Top
    } else {
        HpPredMode::None
    }
}

/// Parse the highpass band of every tile, running `MB_CBPHP()` then `MB_HP()`
/// per macroblock, with `PredCBPHP()` in between.
///
/// Returns the byte offset just past each tile's highpass packet, for the same
/// exact-consumption check the DC and LP bands use.
pub fn parse_hp_band(
    ci: &CodedImage,
    packets: &[BandPacket],
    codestream: &[u8],
    plane: &mut CoeffPlane,
) -> Result<Vec<Option<usize>>> {
    use crate::mb::{HpVlc, mb_cbphp, mb_hp};
    use crate::model::{CbphpModel, CbphpNeighbours, ScanState};

    let ih = &ci.image;
    let hdr = &ci.primary;
    let nc = hdr.num_components;
    let clr_fmt = hdr.internal_clr_fmt;
    let cols = ih.num_tile_cols();
    let mut tile_end_byte = vec![None; ih.num_tiles()];

    if !hdr.bands_present.has_highpass() {
        return Ok(tile_end_byte);
    }

    let mbs = plane.mb_width * plane.mb_height;
    plane.ensure_hp();
    if plane.hp_pred_mode.len() < mbs {
        plane.hp_pred_mode = vec![HpPredMode::None; mbs];
    }
    let has_flexbits = hdr.bands_present.has_flexbits();
    if has_flexbits && plane.hp_model_bits.len() < mbs {
        plane.hp_model_bits = vec![[0; 2]; mbs];
    }

    let mut diff_cbp = vec![0u32; nc];
    let mut cur_cbp = vec![0u32; nc];
    let mut row_cbp: Vec<u32> = Vec::new();

    for packet in packets.iter().filter(|p| p.band == Band::Highpass) {
        let (tile_row, tile_col) = (packet.tile / cols, packet.tile % cols);
        let left_mb = ih.left_mb_index_of_tile[tile_col] as usize;
        let right_mb = ih.left_mb_index_of_tile[tile_col + 1] as usize;
        let top_mb = ih.top_mb_index_of_tile[tile_row] as usize;
        let bottom_mb = ih.top_mb_index_of_tile[tile_row + 1] as usize;
        let tile_mbw = right_mb - left_mb;
        let row_need = tile_mbw * nc;
        if row_cbp.len() < row_need {
            row_cbp.resize(row_need, 0);
        }

        let mut r = BitReader::new(codestream);
        r.seek_bit(packet.body_start_bit);

        let mut vlc = HpVlc::init();
        let mut model = Model::init(2);
        let mut scan = ScanState::init();
        let mut cbp_model = CbphpModel::init();

        let has_hp_qp_index = packet.quant.hp_qp_index_present();
        let copy_lp_qp = !has_hp_qp_index && packet.quant.use_lp_qp && !plane.lp_qp_index.is_empty();
        if (has_hp_qp_index || copy_lp_qp) && plane.hp_qp_index.is_empty() {
            plane.hp_qp_index = vec![0; mbs];
        }

        for mby in top_mb..bottom_mb {
            for mbx in left_mb..right_mb {
                let x = mbx - left_mb;
                let left_edge = x == 0;
                let top_edge = mby == top_mb;
                let mb = plane.mb(mbx, mby);

                // Tables 57, 58: bInitializeContext at the tile's top-left MB.
                if left_edge && top_edge {
                    vlc = HpVlc::init();
                    model = Model::init(2);
                    scan = ScanState::init();
                    cbp_model = CbphpModel::init();
                }
                // bResetTotals every 16 macroblocks across the tile.
                if x.is_multiple_of(16) {
                    scan.highpass_hor.reset_totals();
                    scan.highpass_ver.reset_totals();
                }

                // Table 44: HP_QP_INDEX is coded per macroblock only when the
                // tile carries more than one HP QP set; with USE_LP_QP_FLAG it
                // is not coded at all and the LP index is reused.
                if has_hp_qp_index {
                    plane.hp_qp_index[mb] =
                        crate::tile::decode_qp_index(&mut r, packet.quant.hp.len())? as u8;
                } else if copy_lp_qp {
                    plane.hp_qp_index[mb] = plane.lp_qp_index[mb];
                }

                mb_cbphp(&mut r, &mut vlc, clr_fmt, nc, &mut diff_cbp)?;

                // 8.10 PredCBPHP() (Tables 66-68): resolve the differences
                // against the neighbouring macroblocks' patterns, kept in a
                // single tile-wide rolling row.
                let row_off = x * nc;
                for i in 0..nc {
                    let nb = CbphpNeighbours {
                        left: (!left_edge).then(|| row_cbp[row_off - nc + i]),
                        top: (!top_edge).then(|| row_cbp[row_off + i]),
                    };
                    let cbp = match (i, clr_fmt) {
                        (0, _) => cbp_model.predict_444(diff_cbp[0], false, nb),
                        (_, InternalClrFmt::Yuv420) => cbp_model.predict_420(diff_cbp[i], nb),
                        (_, InternalClrFmt::Yuv422) => cbp_model.predict_422(diff_cbp[i], nb),
                        _ => cbp_model.predict_444(diff_cbp[i], true, nb),
                    };
                    row_cbp[row_off + i] = cbp;
                    cur_cbp[i] = cbp;
                }

                // 9.6.3.2: the mode has to be settled before AdaptiveHPScan().
                let mode = calc_hp_pred_mode(plane, mbx, mby, clr_fmt);
                plane.hp_pred_mode[mb] = mode;

                // Zero only the components whose CBP actually codes blocks;
                // untouched components remain marked uncoded in `hp_coded`.
                let mb_hp_base = mb * nc * HP_PER_COMPONENT;
                for (i, &cbp) in cur_cbp.iter().enumerate() {
                    let nblocks = crate::mb::blocks_per_component(clr_fmt, i != 0);
                    let mask = (1u32 << nblocks) - 1;
                    if (cbp & mask) != 0 {
                        let comp = mb * nc + i;
                        plane.hp_coded[comp] = 1;
                        let off = mb_hp_base + i * HP_PER_COMPONENT;
                        plane.hp[off..off + HP_PER_COMPONENT].fill(0);
                    }
                }

                let hp = &mut plane.hp[mb_hp_base..mb_hp_base + nc * HP_PER_COMPONENT];
                let model_bits = mb_hp(
                    &mut r,
                    &mut vlc,
                    &mut model,
                    &mut scan,
                    clr_fmt,
                    nc,
                    &cur_cbp,
                    mode == HpPredMode::Top,
                    hp,
                )?;
                if has_flexbits {
                    plane.hp_model_bits[mb] = [model_bits[0] as u8, model_bits[1] as u8];
                }

                let reset = mbx == right_mb - 1 || x.is_multiple_of(16);
                if reset {
                    vlc.adapt();
                }
            }
        }

        r.align_to_byte();
        tile_end_byte[packet.tile] = Some(r.byte_pos());
    }

    Ok(tile_end_byte)
}

/// Parse the flexbits band of every tile, refining the highpass coefficients
/// in place.
///
/// A tile whose flexbits packet is absent from the index table has no entry
/// here. 8.7.10.1 directs a decoder that cannot locate the packet to infer zero
/// for all of its flexbits, which is what leaving the coefficients alone
/// amounts to.
pub fn parse_flexbits_band(
    ci: &CodedImage,
    packets: &[BandPacket],
    codestream: &[u8],
    plane: &mut CoeffPlane,
) -> Result<Vec<Option<usize>>> {
    use crate::mb::mb_flexbits;

    let ih = &ci.image;
    let hdr = &ci.primary;
    let nc = hdr.num_components;
    let clr_fmt = hdr.internal_clr_fmt;
    let cols = ih.num_tile_cols();
    let mut tile_end_byte = vec![None; ih.num_tiles()];

    if !hdr.bands_present.has_flexbits() || plane.hp.is_empty() {
        return Ok(tile_end_byte);
    }

    for packet in packets.iter().filter(|p| p.band == Band::Flexbits) {
        let (tile_row, tile_col) = (packet.tile / cols, packet.tile % cols);
        let left_mb = ih.left_mb_index_of_tile[tile_col] as usize;
        let right_mb = ih.left_mb_index_of_tile[tile_col + 1] as usize;
        let top_mb = ih.top_mb_index_of_tile[tile_row] as usize;
        let bottom_mb = ih.top_mb_index_of_tile[tile_row + 1] as usize;

        let mut r = BitReader::new(codestream);
        r.seek_bit(packet.body_start_bit);

        for mby in top_mb..bottom_mb {
            for mbx in left_mb..right_mb {
                let mb = plane.mb(mbx, mby);
                let mbits = plane.hp_model_bits[mb];
                let model_bits = [i32::from(mbits[0]), i32::from(mbits[1])];
                let trim = packet.trim_flexbits;
                let lum_fb = (model_bits[0] as u32).saturating_sub(trim);
                let chr_fb = (model_bits[1] as u32).saturating_sub(trim);
                if lum_fb == 0 && (nc == 1 || chr_fb == 0) {
                    continue;
                }
                let mb_hp_base = mb * nc * HP_PER_COMPONENT;
                for i in 0..nc {
                    let fb = if i == 0 { lum_fb } else { chr_fb };
                    if fb > 0 {
                        let comp = mb * nc + i;
                        if plane.hp_coded[comp] == 0 {
                            plane.hp_coded[comp] = 1;
                            let off = mb_hp_base + i * HP_PER_COMPONENT;
                            plane.hp[off..off + HP_PER_COMPONENT].fill(0);
                        }
                    }
                }
                let hp = &mut plane.hp[mb_hp_base..mb_hp_base + nc * HP_PER_COMPONENT];
                mb_flexbits(&mut r, clr_fmt, nc, model_bits, trim, hp)?;
            }
        }

        r.align_to_byte();
        tile_end_byte[packet.tile] = Some(r.byte_pos());
    }

    plane.hp_model_bits = Vec::new();
    Ok(tile_end_byte)
}

/// Propagate each macroblock's highpass edge coefficients from block to block,
/// per `HPPrediction()` in 9.6.3.
///
/// This runs after the flexbits band rather than inside `MB_HP()`, because in
/// frequency mode the coefficients are not final until their flexbits have
/// been folded in. Propagation is confined to a single macroblock, so a
/// separate pass is equivalent to doing it inline.
pub fn propagate_hp_predictions(ci: &CodedImage, plane: &mut CoeffPlane) {
    /// Coefficient positions of a block's left column and top row, as offsets
    /// into its 15 stored coefficients (positions 1..=15 at indices 0..=14).
    const LEFT_COLUMN: [usize; 3] = [3, 7, 11];
    const TOP_ROW: [usize; 3] = [0, 1, 2];

    let hdr = &ci.primary;
    if !hdr.bands_present.has_highpass() || plane.hp.is_empty() {
        return;
    }
    let nc = hdr.num_components;
    let clr_fmt = hdr.internal_clr_fmt;
    let mbs = plane.mb_width * plane.mb_height;
    let stride = nc * HP_PER_COMPONENT;

    for mb in 0..mbs {
        let mode = plane.hp_pred_mode[mb];
        if mode == HpPredMode::None {
            continue;
        }
        let hp = &mut plane.hp[mb * stride..(mb + 1) * stride];
        for i in 0..nc {
            if plane.hp_coded[mb * nc + i] == 0 {
                continue;
            }
            let blocks = crate::mb::blocks_per_component(clr_fmt, i != 0);
            let plane_base = i * HP_PER_COMPONENT;
            match (mode, blocks) {
                (HpPredMode::Left, 16) => {
                    for br in 0..4 {
                        let row_base = plane_base + br * 60;
                        for bc in 1..4 {
                            let cur = row_base + bc * 15;
                            let prev = cur - 15;
                            hp[cur + 3] = hp[prev + 3].wrapping_add(hp[cur + 3]);
                            hp[cur + 7] = hp[prev + 7].wrapping_add(hp[cur + 7]);
                            hp[cur + 11] = hp[prev + 11].wrapping_add(hp[cur + 11]);
                        }
                    }
                }
                (HpPredMode::Top, 16) => {
                    for block in 4..16 {
                        let cur = plane_base + block * 15;
                        let prev = cur - 60;
                        hp[cur] = hp[prev].wrapping_add(hp[cur]);
                        hp[cur + 1] = hp[prev + 1].wrapping_add(hp[cur + 1]);
                        hp[cur + 2] = hp[prev + 2].wrapping_add(hp[cur + 2]);
                    }
                }
                _ => {
                    let row = if blocks == 16 { 4 } else { 2 };
                    let (step, slots) = match mode {
                        HpPredMode::Left => (1, &LEFT_COLUMN),
                        HpPredMode::Top => (row, &TOP_ROW),
                        HpPredMode::None => unreachable!(),
                    };
                    for block in step..blocks {
                        if step == 1 && block.is_multiple_of(row) {
                            continue;
                        }
                        for &k in slots {
                            let cur = plane_base + block * 15 + k;
                            let prev = plane_base + (block - step) * 15 + k;
                            hp[cur] = hp[prev].wrapping_add(hp[cur]);
                        }
                    }
                }
            }
        }
    }
    plane.hp_pred_mode = Vec::new();
}

/// Dequantize every band (9.8), covering DC (Table 146), LP (Table 147) and
/// HP (Table 148).
///
/// Deferred until all bands are parsed because prediction and
/// `CalcHPPredMode()` both operate on quantized coefficients.
pub fn dequantize(ci: &CodedImage, packets: &[BandPacket], plane: &mut CoeffPlane) -> Result<()> {
    let ih = &ci.image;
    let hdr = &ci.primary;
    let nc = hdr.num_components;
    let scaled = hdr.scaled;
    let cols = ih.num_tile_cols();
    let has_lp = hdr.bands_present.has_lowpass();
    let has_hp = hdr.bands_present.has_highpass() && !plane.hp.is_empty();

    let mut dc_factors = vec![1i32; nc];
    let mut lp_factors: Vec<i32> = Vec::new();
    let mut hp_factors: Vec<i32> = Vec::new();

    for packet in packets.iter().filter(|p| p.band == Band::Dc) {
        let (tile_row, tile_col) = (packet.tile / cols, packet.tile % cols);
        let left_mb = ih.left_mb_index_of_tile[tile_col] as usize;
        let right_mb = ih.left_mb_index_of_tile[tile_col + 1] as usize;
        let top_mb = ih.top_mb_index_of_tile[tile_row] as usize;
        let bottom_mb = ih.top_mb_index_of_tile[tile_row + 1] as usize;

        let dc_qp = packet.quant.dc.as_ref().ok_or_else(|| {
            DecodeError::OutOfRange(format!("tile {} has no DC QP set", packet.tile))
        })?;
        let lp_packet = packets
            .iter()
            .find(|p| p.band == Band::Lowpass && p.tile == packet.tile);
        let hp_packet = packets
            .iter()
            .find(|p| p.band == Band::Highpass && p.tile == packet.tile);

        // Table 141: USE_DC_QP_FLAG makes the LP band reuse the DC set, and
        // USE_LP_QP_FLAG makes the HP band reuse the LP sets.
        let lp_qps: &[QpSet] = match lp_packet {
            Some(p) if p.quant.use_dc_qp => std::slice::from_ref(dc_qp),
            Some(p) => &p.quant.lp,
            None => &[],
        };
        let hp_qps: &[QpSet] = match hp_packet {
            Some(p) if p.quant.use_lp_qp => lp_qps,
            Some(p) => &p.quant.hp,
            None => &[],
        };

        let qp = |sets: &[QpSet], k: usize, i: usize| {
            sets.get(k)
                .and_then(|s| s.per_component.get(i))
                .copied()
                .unwrap_or(0) as u32
        };

        // Precompute quant_map factors once per tile rather than per macroblock.
        let mut any_dc = false;
        for (i, f) in dc_factors.iter_mut().enumerate() {
            let v = quant_map(qp(std::slice::from_ref(dc_qp), 0, i), i32::from(i == 0), scaled);
            *f = v;
            any_dc |= v != 1;
        }

        let lp_sets = lp_qps.len().max(1);
        lp_factors.clear();
        let mut any_lp = false;
        if has_lp {
            lp_factors.reserve(lp_sets * nc);
            for k in 0..lp_sets {
                for i in 0..nc {
                    let v = quant_map(qp(lp_qps, k, i), i32::from(i == 0), scaled);
                    lp_factors.push(v);
                    any_lp |= v != 1;
                }
            }
        }

        let hp_sets = hp_qps.len().max(1);
        hp_factors.clear();
        let mut any_hp = false;
        if has_hp {
            hp_factors.reserve(hp_sets * nc);
            for k in 0..hp_sets {
                for i in 0..nc {
                    let v = quant_map(qp(hp_qps, k, i), 1, scaled);
                    hp_factors.push(v);
                    any_hp |= v != 1;
                }
            }
        }

        if !any_dc && !any_lp && !any_hp {
            continue;
        }

        for mby in top_mb..bottom_mb {
            for mbx in left_mb..right_mb {
                let mb = plane.mb(mbx, mby);
                let lp_k = if any_lp { plane.lp_qp(mb).min(lp_sets - 1) } else { 0 };
                let hp_k = if any_hp { plane.hp_qp(mb).min(hp_sets - 1) } else { 0 };

                if any_dc || any_lp {
                    let dclp_base = mb * nc * 16;
                    for i in 0..nc {
                        let comp = dclp_base + i * 16;
                        let df = dc_factors[i];
                        if df != 1 {
                            plane.dclp[comp] = plane.dclp[comp].wrapping_mul(df);
                        }
                        if any_lp {
                            let lf = lp_factors[lp_k * nc + i];
                            if lf != 1 {
                                for v in &mut plane.dclp[comp + 1..comp + 16] {
                                    *v = v.wrapping_mul(lf);
                                }
                            }
                        }
                    }
                }
                if any_hp {
                    let hp_base = mb * nc * HP_PER_COMPONENT;
                    for i in 0..nc {
                        if plane.hp_coded[mb * nc + i] == 0 {
                            continue;
                        }
                        let hf = hp_factors[hp_k * nc + i];
                        if hf != 1 {
                            let base = hp_base + i * HP_PER_COMPONENT;
                            for v in &mut plane.hp[base..base + HP_PER_COMPONENT] {
                                *v = v.wrapping_mul(hf);
                            }
                        }
                    }
                }
            }
        }
    }
    crate::recycle::give(std::mem::take(&mut plane.pred));
    plane.lp_qp_index = Vec::new();
    plane.hp_qp_index = Vec::new();
    plane.hp_pred_mode = Vec::new();
    plane.hp_model_bits = Vec::new();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_map_zero_qp_is_identity() {
        assert_eq!(quant_map(0, 0, false), 1);
        assert_eq!(quant_map(0, 1, true), 1);
    }

    #[test]
    fn quant_map_unscaled_branches() {
        // iQP < 32: iMan = (qp + 3) >> 2, iExp = 0.
        assert_eq!(quant_map(1, 0, false), 1);
        assert_eq!(quant_map(5, 0, false), 2);
        assert_eq!(quant_map(31, 0, false), 8);
        // 32 <= iQP < 48: iExp = (qp >> 4) - 2 = 0.
        // iMan = (16 + (32 % 16) + 1) >> 1 = 8, iExp = (32 >> 4) - 2 = 0.
        assert_eq!(quant_map(32, 0, false), 8);
        // iQP >= 48: iExp = (qp >> 4) - 1 - 2 = 0 for 48..63.
        assert_eq!(quant_map(48, 0, false), 16);
    }

    #[test]
    fn quant_map_scaled_uses_shift() {
        // iQP < 16: iMan = qp, iExp = scaled_shift.
        assert_eq!(quant_map(5, 0, true), 5);
        assert_eq!(quant_map(5, 1, true), 10);
        // iQP >= 16: iMan = 16 + qp % 16, iExp = (qp >> 4) - 1 + shift.
        assert_eq!(quant_map(16, 0, true), 16);
        assert_eq!(quant_map(16, 1, true), 32);
        assert_eq!(quant_map(35, 1, true), (16 + 3) << 2);
    }

    #[test]
    fn lp_prediction_uses_the_right_slots() {
        // Left prediction feeds the left column (block slots 4, 8, 12) from
        // the neighbour's PredDCLP[4..=6]; top prediction feeds the top row
        // (slots 1, 2, 3) from PredDCLP[1..=3]. Mixing the two up is the
        // easiest way to get LP prediction subtly wrong.
        let mut plane = CoeffPlane::new(0, 0, 3, 3, 1);
        for (n, v) in [11, 22, 33].into_iter().enumerate() {
            let k = plane.pred_idx(0, 1, 0, 4 + n);
            plane.pred[k] = v;
        }
        plane.set(1, 1, 0, 4, 1);
        plane.set(1, 1, 0, 8, 2);
        plane.set(1, 1, 0, 12, 3);
        lp_prediction(
            &mut plane,
            1,
            1,
            DcPredMode::Left,
            InternalClrFmt::Yuv444,
            1,
        );
        assert_eq!(
            [
                plane.get(1, 1, 0, 4),
                plane.get(1, 1, 0, 8),
                plane.get(1, 1, 0, 12)
            ],
            [12, 24, 36]
        );
        // The six predictable slots are republished for the next macroblock.
        assert_eq!(plane.pred(1, 1, 0, 4), 12);
        assert_eq!(plane.pred(1, 1, 0, 5), 24);
        assert_eq!(plane.pred(1, 1, 0, 6), 36);
    }

    #[test]
    fn lp_prediction_blocked_by_differing_quantizer() {
        // Prediction must not cross macroblocks with different LP QPs.
        let mut plane = CoeffPlane::new(0, 0, 3, 3, 1);
        let k = plane.pred_idx(0, 1, 0, 4);
        plane.pred[k] = 100;
        let mb = plane.mb_width + 1; // mb (1, 1)
        plane.lp_qp_index = vec![0; plane.mb_width * plane.mb_height];
        plane.lp_qp_index[mb] = 1; // current MB uses a different QP
        plane.set(1, 1, 0, 4, 7);
        lp_prediction(
            &mut plane,
            1,
            1,
            DcPredMode::Left,
            InternalClrFmt::Yuv444,
            1,
        );
        assert_eq!(plane.get(1, 1, 0, 4), 7, "prediction should be suppressed");
    }

    #[test]
    fn pred_mode_at_tile_edges() {
        let plane = CoeffPlane::new(0, 0, 4, 4, 3);
        let f = InternalClrFmt::Yuv444;
        assert_eq!(
            calc_dc_pred_mode(&plane, 0, 0, true, true, f),
            DcPredMode::None
        );
        assert_eq!(
            calc_dc_pred_mode(&plane, 0, 1, true, false, f),
            DcPredMode::Top
        );
        assert_eq!(
            calc_dc_pred_mode(&plane, 1, 0, false, true, f),
            DcPredMode::Left
        );
        // Interior with all-zero neighbours: both strengths are 0, so neither
        // inequality holds and the mode is Both.
        assert_eq!(
            calc_dc_pred_mode(&plane, 1, 1, false, false, f),
            DcPredMode::Both
        );
    }

    #[test]
    fn pred_mode_follows_the_weaker_gradient() {
        let mut plane = CoeffPlane::new(0, 0, 4, 4, 3);
        // Make the horizontal gradient large and the vertical one zero, so
        // prediction should come from the top.
        let k = plane.pred_idx(0, 1, 0, 0);
        plane.pred[k] = 1000; // left
        let k = plane.pred_idx(1, 0, 0, 0);
        plane.pred[k] = 0; // top
        let k = plane.pred_idx(0, 0, 0, 0);
        plane.pred[k] = 0; // top-left
        // iStrHor = |0 - 1000| * 2 = 2000, iStrVer = 0 -> str_ver * 4 < str_hor
        assert_eq!(
            calc_dc_pred_mode(&plane, 1, 1, false, false, InternalClrFmt::Yuv444),
            DcPredMode::Left
        );
    }
}
}
