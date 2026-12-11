// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Precinct-partition geometry (Annex B.6).
//!
//! Each resolution inside a tile is divided into a grid of
//! `pw x ph` precincts of size `2^PPx x 2^PPy`. Every precinct
//! groups one packet header and the code-blocks from all bands at
//! that resolution which fall inside it. With the default partition
//! (`PPx = PPy = 15`) a single precinct covers the entire
//! resolution; SVS J2K encoders routinely use smaller precincts
//! (`PPx, PPy ∈ 5..10`) to allow region-level random access.
//!
//! The precinct and code-block partitions of ISO/IEC 15444-1 Annex B.6
//! and B.7, expressed as pure geometry helpers the decoder calls during
//! per-tile state setup.

x86_v3_items! {
use crate::geometry::{self, ComponentTileBox, Orientation, ResolutionBox};

/// Precinct exponents for one resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrecinctExp {
    pub ppx: u8,
    pub ppy: u8,
}

impl PrecinctExp {
    pub const fn default_max() -> Self {
        Self { ppx: 15, ppy: 15 }
    }
}

/// Decode precinct exponents for every resolution from the COD's
/// `precinct_sizes` byte vector (`(PPy << 4) | PPx` per resolution,
/// low-to-high). If `precinct_sizes` is `None`, returns `15, 15`
/// for every resolution.
pub fn precinct_exponents(
    precinct_sizes: Option<&[u8]>,
    num_resolutions: u32,
) -> Vec<PrecinctExp> {
    match precinct_sizes {
        Some(bytes) => (0..num_resolutions as usize)
            .map(|r| {
                let b = *bytes.get(r).unwrap_or(&0xFF);
                PrecinctExp {
                    ppx: b & 0x0F,
                    ppy: (b >> 4) & 0x0F,
                }
            })
            .collect(),
        None => vec![PrecinctExp::default_max(); num_resolutions as usize],
    }
}

/// Precinct grid at a given resolution.
#[derive(Clone, Copy, Debug)]
pub struct ResolutionPrecincts {
    /// Number of precincts in x / y on this resolution.
    pub pw: u32,
    pub ph: u32,
    /// Grid start in the resolution's coordinate system, the top-left of the
    /// first precinct. It may be negative relative to the resolution box when
    /// that box is not aligned to the precinct grid.
    ///
    /// Stored as i64 to keep the negative case expressible.
    pub tl_prc_x: i64,
    pub tl_prc_y: i64,
    /// Precinct exponents in effect for this resolution.
    pub exp: PrecinctExp,
    /// Code-block-group exponents, equal to the precinct exponents at `r = 0`
    /// and to the precinct exponents minus 1 for `r > 0`.
    pub cbg_x_exp: u32,
    pub cbg_y_exp: u32,
    /// Effective code-block width and height exponents, the minimum of COD's
    /// `xcb` and `ycb` and the cbg exponents.
    pub cblk_x_exp: u32,
    pub cblk_y_exp: u32,
}

/// Compute the precinct grid + code-block-group geometry for one
/// resolution, per ISO/IEC 15444-1 B.6.
pub fn resolution_precincts(
    res_box: ResolutionBox,
    r: u32,
    exp: PrecinctExp,
    cblk_w_exp: u32,
    cblk_h_exp: u32,
) -> ResolutionPrecincts {
    let pdx = exp.ppx as u32;
    let pdy = exp.ppy as u32;
    let tl_prc_x = floor_shift(res_box.trx0 as i64, pdx);
    let tl_prc_y = floor_shift(res_box.try0 as i64, pdy);
    let br_prc_x = ceil_shift(res_box.trx1 as i64, pdx);
    let br_prc_y = ceil_shift(res_box.try1 as i64, pdy);
    let pw = if res_box.trx0 == res_box.trx1 {
        0
    } else {
        ((br_prc_x - tl_prc_x) >> pdx) as u32
    };
    let ph = if res_box.try0 == res_box.try1 {
        0
    } else {
        ((br_prc_y - tl_prc_y) >> pdy) as u32
    };
    let (cbg_x_exp, cbg_y_exp) = if r == 0 {
        (pdx, pdy)
    } else {
        (pdx - 1, pdy - 1)
    };
    ResolutionPrecincts {
        pw,
        ph,
        tl_prc_x,
        tl_prc_y,
        exp,
        cbg_x_exp,
        cbg_y_exp,
        cblk_x_exp: cblk_w_exp.min(cbg_x_exp),
        cblk_y_exp: cblk_h_exp.min(cbg_y_exp),
    }
}

/// The precinct's extent within a particular band, clipped to the band box.
///
/// Returns the inclusive top-left / exclusive bottom-right corner in the band's
/// coordinate system.
#[derive(Clone, Copy, Debug)]
pub struct PrecinctBandExtent {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
    /// Number of code-blocks in x / y.
    pub cw: u32,
    pub ch: u32,
    /// Offset of this precinct's top-left code-block within the
    /// band's full code-block grid.
    pub cblk_bx_start: u32,
    pub cblk_by_start: u32,
}

/// Compute the precinct's band-local extent and code-block sub-grid.
pub fn precinct_band_extent(
    precincts: ResolutionPrecincts,
    prec_x: u32,
    prec_y: u32,
    band_box: ResolutionBox,
) -> PrecinctBandExtent {
    // Precinct group coords in RES coordinate system.
    let tl_cbg_x: i64;
    let tl_cbg_y: i64;
    if precincts.cbg_x_exp == precincts.exp.ppx as u32 {
        // r == 0 - precinct == cbg.
        tl_cbg_x = precincts.tl_prc_x;
        tl_cbg_y = precincts.tl_prc_y;
    } else {
        // r > 0 - cbg = precinct / 2, using ceil-div.
        tl_cbg_x = (precincts.tl_prc_x + 1) >> 1;
        tl_cbg_y = (precincts.tl_prc_y + 1) >> 1;
    }
    let cbgxstart = tl_cbg_x + (prec_x as i64) * (1i64 << precincts.cbg_x_exp);
    let cbgystart = tl_cbg_y + (prec_y as i64) * (1i64 << precincts.cbg_y_exp);
    let cbgxend = cbgxstart + (1i64 << precincts.cbg_x_exp);
    let cbgyend = cbgystart + (1i64 << precincts.cbg_y_exp);

    // Clip to band.
    let x0 = (cbgxstart.max(band_box.trx0 as i64)).max(0) as u32;
    let y0 = (cbgystart.max(band_box.try0 as i64)).max(0) as u32;
    let x1 = (cbgxend.min(band_box.trx1 as i64)).max(0) as u32;
    let y1 = (cbgyend.min(band_box.try1 as i64)).max(0) as u32;
    let (x0, x1) = if x0 > x1 { (x0, x0) } else { (x0, x1) };
    let (y0, y1) = if y0 > y1 { (y0, y0) } else { (y0, y1) };

    let cbw = 1u32 << precincts.cblk_x_exp;
    let cbh = 1u32 << precincts.cblk_y_exp;
    let tlcblkxstart = (x0 >> precincts.cblk_x_exp) * cbw;
    let tlcblkystart = (y0 >> precincts.cblk_y_exp) * cbh;
    let brcblkxend = x1.div_ceil(cbw) * cbw;
    let brcblkyend = y1.div_ceil(cbh) * cbh;
    let cw = if x0 == x1 {
        0
    } else {
        (brcblkxend - tlcblkxstart) >> precincts.cblk_x_exp
    };
    let ch = if y0 == y1 {
        0
    } else {
        (brcblkyend - tlcblkystart) >> precincts.cblk_y_exp
    };

    // Block-grid offset within the band.
    let band_cblk_origin_x =
        (band_box.trx0 >> precincts.cblk_x_exp) << precincts.cblk_x_exp;
    let band_cblk_origin_y =
        (band_box.try0 >> precincts.cblk_y_exp) << precincts.cblk_y_exp;
    let cblk_bx_start = (tlcblkxstart - band_cblk_origin_x) >> precincts.cblk_x_exp;
    let cblk_by_start = (tlcblkystart - band_cblk_origin_y) >> precincts.cblk_y_exp;
    PrecinctBandExtent {
        x0,
        y0,
        x1,
        y1,
        cw,
        ch,
        cblk_bx_start,
        cblk_by_start,
    }
}

fn floor_shift(v: i64, shift: u32) -> i64 {
    // Spec form: `floor(v / 2^shift) << shift`, but on negative v we
    // want arithmetic shift.
    (v >> shift) << shift
}

fn ceil_shift(v: i64, shift: u32) -> i64 {
    let m = (1i64 << shift) - 1;
    ((v + m) >> shift) << shift
}

/// Count of code-blocks in the full band, which sizes the per-band
/// `block_states` array once during setup.
pub fn band_codeblock_grid(
    band_box: ResolutionBox,
    cblk_x_exp: u32,
    cblk_y_exp: u32,
) -> (u32, u32) {
    let cbw = 1u32 << cblk_x_exp;
    let cbh = 1u32 << cblk_y_exp;
    if band_box.width() == 0 || band_box.height() == 0 {
        return (0, 0);
    }
    // Align band origin to code-block grid.
    let tlx = (band_box.trx0 / cbw) * cbw;
    let tly = (band_box.try0 / cbh) * cbh;
    let brx = band_box.trx1.div_ceil(cbw) * cbw;
    let bry = band_box.try1.div_ceil(cbh) * cbh;
    ((brx - tlx) / cbw, (bry - tly) / cbh)
}

/// Translate a band-local (bx, by) pair + the precinct that owns it
/// into the corresponding code-block origin on the subband
/// coordinate system (useful for scatter-back during Tier-1).
pub fn codeblock_origin_in_band(
    band_box: ResolutionBox,
    cblk_x_exp: u32,
    cblk_y_exp: u32,
    bx: u32,
    by: u32,
) -> (u32, u32) {
    let cbw = 1u32 << cblk_x_exp;
    let cbh = 1u32 << cblk_y_exp;
    let partition_x0 = (band_box.trx0 / cbw) * cbw + bx * cbw;
    let partition_y0 = (band_box.try0 / cbh) * cbh + by * cbh;
    let origin_x = partition_x0.max(band_box.trx0) - band_box.trx0;
    let origin_y = partition_y0.max(band_box.try0) - band_box.try0;
    (origin_x, origin_y)
}

/// Actual code-block size at position (bx, by) within the band,
/// clipped to the band box (edge blocks may be smaller).
pub fn codeblock_size_in_band(
    band_box: ResolutionBox,
    cblk_x_exp: u32,
    cblk_y_exp: u32,
    bx: u32,
    by: u32,
) -> (u32, u32) {
    let cbw = 1u32 << cblk_x_exp;
    let cbh = 1u32 << cblk_y_exp;
    let partition_x0 = (band_box.trx0 / cbw) * cbw + bx * cbw;
    let partition_y0 = (band_box.try0 / cbh) * cbh + by * cbh;
    let real_x0 = partition_x0.max(band_box.trx0);
    let real_y0 = partition_y0.max(band_box.try0);
    let real_x1 = (partition_x0 + cbw).min(band_box.trx1);
    let real_y1 = (partition_y0 + cbh).min(band_box.try1);
    (real_x1 - real_x0, real_y1 - real_y0)
}

/// Subband box for (resolution, orientation) in component-tile-local coords.
///
/// Thin forward to `geometry::subband_box`.
pub fn subband_box(
    ctb: ComponentTileBox,
    nl: u32,
    r: u32,
    o: Orientation,
) -> ResolutionBox {
    geometry::subband_box(ctb, nl, r, o)
}
}
