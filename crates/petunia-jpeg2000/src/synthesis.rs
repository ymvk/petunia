// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Band coefficients to component samples, with the quantiser steps, the
//! inverse wavelet over a tile-component's resolutions, and the write into the
//! image.

x86_v3_items! {
use crate::codestream::{QcdSegment, QuantStyle};
use crate::dwt;
use crate::geometry::{self, ComponentTileBox, Orientation};
use crate::image::ImageComponent;
use crate::packet_walk::ResolutionState;
use crate::quant::StepParams;

pub(crate) fn subband_index(r: usize, o: Orientation) -> usize {
    if r == 0 {
        0
    } else {
        1 + 3 * (r - 1)
            + match o {
                Orientation::Hl => 0,
                Orientation::Lh => 1,
                Orientation::Hh => 2,
                Orientation::Ll => 0,
            }
    }
}

/// The packed step (exponent and mantissa) of subband `sb_num`, in the order
/// of [`subband_index`].
///
/// Derived quantisation signals one step, the LL band's, and gives a band of
/// decomposition level `n_b` that mantissa with the exponent `e_0 - N_L + n_b`
/// (T.800 E.1.1.1, equation E-5). The bands of resolution `r` are of level
/// `N_L - r + 1`, so the exponent is the LL band's for the first resolution
/// and one less for each after it.
///
/// Giving every band the LL exponent decodes the same samples, as long as no
/// band's bit-plane count passes what a coefficient holds: an exponent too
/// large by `k` counts `k` more bit-planes, which places every magnitude `k`
/// bits higher, against a step `2^k` smaller. The exponent the standard gives
/// keeps the count true, and with it the limit this decoder checks.
pub(crate) fn step_packed(qcd: &QcdSegment, sb_num: usize) -> u16 {
    if qcd.quant_style() == QuantStyle::ScalarDerived {
        let base = qcd.step_sizes.first().copied().unwrap_or(0);
        let fall = (sb_num.saturating_sub(1) / 3) as u16;
        return (base >> 11).saturating_sub(fall) << 11 | (base & 0x7FF);
    }
    if sb_num < qcd.step_sizes.len() {
        qcd.step_sizes[sb_num]
    } else {
        qcd.step_sizes[0]
    }
}

// -------- DWT synthesis --------------------------------------------

pub(crate) fn reconstruct_reversible(res: &mut [ResolutionState], nl: u32, ctb: ComponentTileBox) -> Vec<i32> {
    reversible_levels(res, nl, ctb, nl).0
}

/// [`reconstruct_reversible`] as a chain of [`dwt::LevelRows53`], each level
/// on the one below, for the caller to run a row at a time; or, when a
/// level's subbands do not fit one, the whole component.
pub(crate) fn reversible_to_last(
    res: &mut [ResolutionState],
    nl: u32,
    ctb: ComponentTileBox,
) -> std::result::Result<dwt::LevelRows53<'static>, Vec<i32>> {
    use dwt::Band::Whole;
    let whole = |b: dwt::Band| match b {
        Whole(v) => v,
        dwt::Band::Lazy(_) => unreachable!("only whole bands are made here"),
    };
    let ll0 = std::mem::take(&mut res[0].bands[0].coeffs);
    let mut low: std::result::Result<dwt::LevelRows53, Vec<i32>> = Err(ll0);
    for r in 1..=nl as usize {
        // An empty level below every level with samples is passed over, as
        // the levels decoded a row at a time pass it.
        if low.is_err() && level_shape(ctb, nl, r as u32).is_some_and(|(w, h, ..)| w == 0 || h == 0) {
            continue;
        }
        let bands = [Orientation::Hl, Orientation::Lh, Orientation::Hh].map(|o| take_coeffs(&mut res[r], o));
        let built = match (level_shape(ctb, nl, r as u32), low) {
            (Some((w, h, px, py)), Err(ll)) => {
                let [hl, lh, hh] = bands;
                dwt::LevelRows53::new([ll, hl, lh, hh].map(Whole), w, h, px, py)
                    .map_err(|[ll, hl, lh, hh]| (Err(whole(ll)), [hl, lh, hh].map(whole)))
            }
            (Some((w, h, px, py)), Ok(below)) => dwt::LevelRows53::above(below, bands.map(Whole), w, h, px, py)
                .map_err(|(below, bands)| (Ok(below), bands.map(whole))),
            (None, below) => Err((below, bands)),
        };
        match built {
            Ok(level) => low = Ok(level),
            Err((below, bands)) => {
                // This level and those above it run whole, the subbands back
                // where the plain path takes them.
                for (o, coeffs) in [Orientation::Hl, Orientation::Lh, Orientation::Hh].into_iter().zip(bands) {
                    if let Some(band) = res[r].bands.iter_mut().find(|b| b.orientation == o) {
                        band.coeffs = coeffs;
                    }
                }
                let (mut ll, mut dims) = match below {
                    Ok(level) => {
                        let dims = (level.w, level.h);
                        // Whole bands make every row.
                        (level.into_level().unwrap_or_default(), dims)
                    }
                    Err(ll) => {
                        let b = geometry::subband_box(ctb, nl, 0, Orientation::Ll);
                        (ll, (b.width() as usize, b.height() as usize))
                    }
                };
                for r in r..=nl as usize {
                    (ll, dims) = reversible_level(res, nl, ctb, r, ll, dims);
                }
                return Err(ll);
            }
        }
    }
    low
}

/// The size and origin parities of level `r` (1 to `nl`) of a component's
/// 5-3 transform, when its LL and subbands tile it as [`dwt::Subbands`] lays
/// them out.
pub(crate) fn level_shape(ctb: ComponentTileBox, nl: u32, r: u32) -> Option<(usize, usize, usize, usize)> {
    let prev = if r == 1 {
        geometry::subband_box(ctb, nl, 0, Orientation::Ll)
    } else {
        geometry::resolution_box(ctb, nl, r - 1)
    };
    let next = geometry::resolution_box(ctb, nl, r);
    let dims = |o| {
        let b = geometry::subband_box(ctb, nl, r, o);
        (b.width() as usize, b.height() as usize)
    };
    let (w, h) = (next.width() as usize, next.height() as usize);
    let (px, py) = ((next.trx0 & 1) as usize, (next.try0 & 1) as usize);
    let ll = (prev.width() as usize, prev.height() as usize);
    level_is_tiled(ll, [Orientation::Hl, Orientation::Lh, Orientation::Hh].map(dims), (w, h), (px, py))
        .then_some((w, h, px, py))
}

/// Levels `1..=levels` of the inverse 5-3 transform of a component: its
/// samples at resolution `levels`, and their width and height.
fn reversible_levels(
    res: &mut [ResolutionState],
    nl: u32,
    ctb: ComponentTileBox,
    levels: u32,
) -> (Vec<i32>, (usize, usize)) {
    let mut ll = std::mem::take(&mut res[0].bands[0].coeffs);
    let mut dims = {
        let r0 = geometry::subband_box(ctb, nl, 0, Orientation::Ll);
        (r0.width() as usize, r0.height() as usize)
    };
    for r in 1..=levels as usize {
        (ll, dims) = reversible_level(res, nl, ctb, r, ll, dims);
    }
    (ll, dims)
}

/// Level `r` of the inverse 5-3 transform of a component, from the samples
/// `ll` of resolution `r - 1` (`ll_w x ll_h`) and level `r`'s three subbands,
/// taken from `res`: the samples of resolution `r`, and their size.
fn reversible_level(
    res: &mut [ResolutionState],
    nl: u32,
    ctb: ComponentTileBox,
    r: usize,
    ll: Vec<i32>,
    (ll_w, ll_h): (usize, usize),
) -> (Vec<i32>, (usize, usize)) {
    let hl = take_coeffs(&mut res[r], Orientation::Hl);
    let lh = take_coeffs(&mut res[r], Orientation::Lh);
    let hh = take_coeffs(&mut res[r], Orientation::Hh);
    let hl_box = geometry::subband_box(ctb, nl, r as u32, Orientation::Hl);
    let lh_box = geometry::subband_box(ctb, nl, r as u32, Orientation::Lh);
    let hh_box = geometry::subband_box(ctb, nl, r as u32, Orientation::Hh);
    let next = geometry::resolution_box(ctb, nl, r as u32);
    let next_w = next.width() as usize;
    let next_h = next.height() as usize;
    // Per Annex B.5: the interleaved signal's parity at position
    // p depends on `(p + tbx0) mod 2` for the reconstructed
    // signal X. Concretely, LL goes at even X positions globally;
    // expressed in LOCAL positions within the next-resolution
    // box this maps to a parity offset of `next.trx0 mod 2` for
    // LL, and `1 - that` for HL. Tile origins at odd
    // reference-grid positions (common in multi-tile images)
    // swap the parity of LL / HL assignment.
    let px = (next.trx0 & 1) as usize;
    let py = (next.try0 & 1) as usize;
    let tiles_level = level_is_tiled(
        (ll_w, ll_h),
        [hl_box, lh_box, hh_box].map(|b| (b.width() as usize, b.height() as usize)),
        (next_w, next_h),
        (px, py),
    );
    let bands = dwt::Subbands { ll: &ll, hl: &hl, lh: &lh, hh: &hh };
    let fused = if tiles_level { dwt::inverse_level_53(&bands, next_w, next_h, px, py) } else { None };
    let buf = match fused {
        Some(buf) => buf,
        None => {
            let mut buf = interleave_subbands_i32(
                &ll,
                ll_w,
                ll_h,
                &hl,
                hl_box.width() as usize,
                hl_box.height() as usize,
                &lh,
                lh_box.width() as usize,
                lh_box.height() as usize,
                &hh,
                hh_box.width() as usize,
                hh_box.height() as usize,
                next_w,
                next_h,
                px,
                py,
            );
            dwt::inverse_2d_53(&mut buf, next_w, next_h, px as u32, py as u32);
            buf
        }
    };
    for done in [ll, hl, lh, hh] {
        crate::recycle::give(done);
    }
    (buf, (next_w, next_h))
}

pub(crate) fn reconstruct_irreversible(
    res: &mut [ResolutionState],
    nl: u32,
    ctb: ComponentTileBox,
    qcd: &QcdSegment,
    bit_depth: u32,
    _c_idx: usize,
    ht: bool,
) -> Vec<f32> {
    // MQ code-blocks come out of `ebcot::reconstruct` in half quantiser steps,
    // each at the middle of its decoded interval. HT code-blocks place their
    // own mid-points in whole steps (see `ht::decode_ht`).
    let half = !ht;
    let scale_for = |r: usize, o: Orientation| -> f32 {
        let sp = StepParams::from_packed(step_packed(qcd, subband_index(r, o)));
        // Gain is deliberately 0 for detail bands (see `dwt::TWO_INV_K`).
        let step = sp.step_size(bit_depth as i32);
        if half { 0.5f32 * step } else { step }
    };

    // Recycle LL's i32 buffer as soon as it is dequantised into f32.
    let ll0_i32 = std::mem::take(&mut res[0].bands[0].coeffs);
    let mut ll_f = dequantize_f32(
        &ll0_i32,
        step_packed(qcd, subband_index(0, Orientation::Ll)),
        subband_gain(Orientation::Ll),
        bit_depth,
        half,
    );
    crate::recycle::give(ll0_i32);
    let (mut ll_w, mut ll_h) = {
        let r0 = geometry::subband_box(ctb, nl, 0, Orientation::Ll);
        (r0.width() as usize, r0.height() as usize)
    };
    for r in 1..=nl as usize {
        let hl_box = geometry::subband_box(ctb, nl, r as u32, Orientation::Hl);
        let lh_box = geometry::subband_box(ctb, nl, r as u32, Orientation::Lh);
        let hh_box = geometry::subband_box(ctb, nl, r as u32, Orientation::Hh);
        let next = geometry::resolution_box(ctb, nl, r as u32);
        let next_w = next.width() as usize;
        let next_h = next.height() as usize;
        let px = (next.trx0 & 1) as usize;
        let py = (next.try0 & 1) as usize;
        let tiles_level = level_is_tiled(
            (ll_w, ll_h),
            [hl_box, lh_box, hh_box].map(|b| (b.width() as usize, b.height() as usize)),
            (next_w, next_h),
            (px, py),
        );
        let hl_i32 = take_coeffs(&mut res[r], Orientation::Hl);
        let lh_i32 = take_coeffs(&mut res[r], Orientation::Lh);
        let hh_i32 = take_coeffs(&mut res[r], Orientation::Hh);
        if tiles_level {
            let scales = [
                scale_for(r, Orientation::Hl),
                scale_for(r, Orientation::Lh),
                scale_for(r, Orientation::Hh),
            ];
            if let Some(buf) = dwt::inverse_level_97_dequant(
                &ll_f, &hl_i32, &lh_i32, &hh_i32, scales, next_w, next_h, px, py,
            ) {
                crate::recycle::give(std::mem::replace(&mut ll_f, buf));
                for done in [hl_i32, lh_i32, hh_i32] {
                    crate::recycle::give(done);
                }
                ll_w = next_w;
                ll_h = next_h;
                continue;
            }
        }
        let hl = dequantize_f32(&hl_i32, step_packed(qcd, subband_index(r, Orientation::Hl)), 0, bit_depth, half);
        let lh = dequantize_f32(&lh_i32, step_packed(qcd, subband_index(r, Orientation::Lh)), 0, bit_depth, half);
        let hh = dequantize_f32(&hh_i32, step_packed(qcd, subband_index(r, Orientation::Hh)), 0, bit_depth, half);
        for done in [hl_i32, lh_i32, hh_i32] {
            crate::recycle::give(done);
        }
        let mut buf = interleave_subbands_f32(
            &ll_f,
            ll_w,
            ll_h,
            &hl,
            hl_box.width() as usize,
            hl_box.height() as usize,
            &lh,
            lh_box.width() as usize,
            lh_box.height() as usize,
            &hh,
            hh_box.width() as usize,
            hh_box.height() as usize,
            next_w,
            next_h,
            px,
            py,
        );
        dwt::inverse_2d_97(&mut buf, next_w, next_h, px as u32, py as u32);
        for done in [std::mem::replace(&mut ll_f, buf), hl, lh, hh] {
            crate::recycle::give(done);
        }
        ll_w = next_w;
        ll_h = next_h;
    }
    ll_f
}

/// Whether `LL` and the `HL`, `LH` and `HH` boxes tile a `w x h` level the
/// way its origin parities say, which the fused level transforms need;
/// anything else takes the interleaved path.
fn level_is_tiled(
    (ll_w, ll_h): (usize, usize),
    [hl, lh, hh]: [(usize, usize); 3],
    (w, h): (usize, usize),
    (px, py): (usize, usize),
) -> bool {
    let (hw, hh_rows) = (w - ll_w.min(w), h - ll_h.min(h));
    ll_w == dwt::low_count(w, px)
        && ll_h == dwt::low_count(h, py)
        && hl == (hw, ll_h)
        && lh == (ll_w, hh_rows)
        && hh == (hw, hh_rows)
}

fn take_coeffs(res: &mut ResolutionState, o: Orientation) -> Vec<i32> {
    for band in res.bands.iter_mut() {
        if band.orientation == o {
            return std::mem::take(&mut band.coeffs);
        }
    }
    Vec::new()
}

/// Coefficients times their band's quantiser step, which is half a step per
/// unit when `half` (the MQ path's half-step counts, see
/// [`ebcot::reconstruct`]) and a whole one otherwise. The sign rides on the
/// coefficient, and zero stays zero.
fn dequantize_f32(
    coeffs: &[i32],
    step_packed: u16,
    gain: i32,
    bit_depth: u32,
    half: bool,
) -> Vec<f32> {
    let sp = StepParams::from_packed(step_packed);
    let r_b = bit_depth as i32 + gain;
    let step = sp.step_size(r_b);
    let scale = if half { 0.5f32 * step } else { step };
    let n = coeffs.len();
    let mut out = crate::recycle::overwritten(n);
    let vec_end = n - (n % 8);
    if vec_end > 0 {
        dequantize_f32_simd(&coeffs[..vec_end], &mut out[..vec_end], scale);
    }
    for i in vec_end..n {
        out[i] = coeffs[i] as f32 * scale;
    }
    out
}

/// Inner dequant loop, consuming one block of 8 i32 coefficients per iteration,
/// emits 8 f32 samples.
///
/// Runtime-dispatched via `multiversion`. The 8-way i32->f32 convert and
/// multiply is the hot sequence, `cvtdq2ps` + `mulps` on x86-64 and `scvtf` +
/// `fmul` on aarch64 NEON.
#[multiversion::multiversion(targets(
    "x86_64+avx2+fma",
    "x86_64+avx",
    "x86_64+sse2",
    "aarch64+neon"
))]
fn dequantize_f32_simd(coeffs: &[i32], out: &mut [f32], scale: f32) {
    use wide::f32x8;

    let n = coeffs.len();
    debug_assert_eq!(n, out.len());
    debug_assert_eq!(n % 8, 0);

    let scale_v = f32x8::splat(scale);
    let mut i = 0;
    while i < n {
        // i32 -> f32 conversion. Going via `as f32` per lane is recognised by
        // the codegen as one vector convert.
        let q = &coeffs[i..i + 8];
        let q_f = f32x8::new([
            q[0] as f32,
            q[1] as f32,
            q[2] as f32,
            q[3] as f32,
            q[4] as f32,
            q[5] as f32,
            q[6] as f32,
            q[7] as f32,
        ]);
        out[i..i + 8].copy_from_slice(&(q_f * scale_v).to_array());
        i += 8;
    }
}

fn subband_gain(o: Orientation) -> i32 {
    match o {
        Orientation::Ll => 0,
        Orientation::Lh | Orientation::Hl => 1,
        Orientation::Hh => 2,
    }
}

#[allow(clippy::too_many_arguments)]
fn interleave_subbands_i32(
    ll: &[i32],
    ll_w: usize,
    ll_h: usize,
    hl: &[i32],
    hl_w: usize,
    hl_h: usize,
    lh: &[i32],
    lh_w: usize,
    lh_h: usize,
    hh: &[i32],
    hh_w: usize,
    hh_h: usize,
    out_w: usize,
    out_h: usize,
    parity_x: usize,
    parity_y: usize,
) -> Vec<i32> {
    let mut out = crate::recycle::zeroed(out_w * out_h);
    // LL takes the (parity_x, parity_y) slot; HL takes (1-px, py);
    // LH takes (px, 1-py); HH takes (1-px, 1-py).
    scatter_i32(&mut out, out_w, out_h, ll, ll_w, ll_h, parity_x, parity_y);
    scatter_i32(
        &mut out,
        out_w,
        out_h,
        hl,
        hl_w,
        hl_h,
        1 - parity_x,
        parity_y,
    );
    scatter_i32(
        &mut out,
        out_w,
        out_h,
        lh,
        lh_w,
        lh_h,
        parity_x,
        1 - parity_y,
    );
    scatter_i32(
        &mut out,
        out_w,
        out_h,
        hh,
        hh_w,
        hh_h,
        1 - parity_x,
        1 - parity_y,
    );
    out
}

#[allow(clippy::too_many_arguments)]
fn scatter_i32(
    out: &mut [i32],
    out_w: usize,
    out_h: usize,
    src: &[i32],
    src_w: usize,
    src_h: usize,
    parity_x: usize,
    parity_y: usize,
) {
    if src_w == 0 || src_h == 0 || src.is_empty() {
        return;
    }
    for y in 0..src_h {
        for x in 0..src_w {
            let ox = 2 * x + parity_x;
            let oy = 2 * y + parity_y;
            if ox < out_w && oy < out_h {
                let idx = y * src_w + x;
                if idx < src.len() {
                    out[oy * out_w + ox] = src[idx];
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn interleave_subbands_f32(
    ll: &[f32],
    ll_w: usize,
    ll_h: usize,
    hl: &[f32],
    hl_w: usize,
    hl_h: usize,
    lh: &[f32],
    lh_w: usize,
    lh_h: usize,
    hh: &[f32],
    hh_w: usize,
    hh_h: usize,
    out_w: usize,
    out_h: usize,
    parity_x: usize,
    parity_y: usize,
) -> Vec<f32> {
    let mut out = crate::recycle::zeroed(out_w * out_h);
    scatter_f32(&mut out, out_w, out_h, ll, ll_w, ll_h, parity_x, parity_y);
    scatter_f32(
        &mut out,
        out_w,
        out_h,
        hl,
        hl_w,
        hl_h,
        1 - parity_x,
        parity_y,
    );
    scatter_f32(
        &mut out,
        out_w,
        out_h,
        lh,
        lh_w,
        lh_h,
        parity_x,
        1 - parity_y,
    );
    scatter_f32(
        &mut out,
        out_w,
        out_h,
        hh,
        hh_w,
        hh_h,
        1 - parity_x,
        1 - parity_y,
    );
    out
}

#[allow(clippy::too_many_arguments)]
fn scatter_f32(
    out: &mut [f32],
    out_w: usize,
    out_h: usize,
    src: &[f32],
    src_w: usize,
    src_h: usize,
    parity_x: usize,
    parity_y: usize,
) {
    if src_w == 0 || src_h == 0 || src.is_empty() {
        return;
    }
    for y in 0..src_h {
        for x in 0..src_w {
            let ox = 2 * x + parity_x;
            let oy = 2 * y + parity_y;
            if ox < out_w && oy < out_h {
                let idx = y * src_w + x;
                if idx < src.len() {
                    out[oy * out_w + ox] = src[idx];
                }
            }
        }
    }
}

/// Whether a `tw x th` tile at `(x0, y0)` with `n` samples is exactly the
/// whole of `comp`, so its buffer can become the component's.
pub(crate) fn tile_is_component(comp: &ImageComponent, x0: usize, y0: usize, tw: usize, th: usize, n: usize) -> bool {
    comp.samples.is_empty()
        && x0 == 0
        && y0 == 0
        && tw == comp.width as usize
        && th == comp.height as usize
        && n == tw * th
}

/// Copy a decoded tile into its component, or move it there when the tile is
/// the whole component.
pub(crate) fn write_back_to_component(
    comp: &mut ImageComponent,
    ctb: ComponentTileBox,
    component_origin_x: u32,
    component_origin_y: u32,
    samples: Vec<i32>,
) {
    let cw = comp.width as usize;
    let tw = ctb.width() as usize;
    let th = ctb.height() as usize;
    let x0 = ctb.tcx0.saturating_sub(component_origin_x) as usize;
    let y0 = ctb.tcy0.saturating_sub(component_origin_y) as usize;
    if tile_is_component(comp, x0, y0, tw, th, samples.len()) {
        comp.samples = samples;
        return;
    }
    if comp.samples.is_empty() {
        comp.samples = crate::recycle::zeroed(cw * comp.height as usize);
    }
    for y in 0..th {
        for x in 0..tw {
            let src = y * tw + x;
            if src < samples.len() {
                let dst_x = x0 + x;
                let dst_y = y0 + y;
                if dst_y < comp.height as usize && dst_x < cw {
                    comp.samples[dst_y * cw + dst_x] = samples[src];
                }
            }
        }
    }
    crate::recycle::give(samples);
}

/// [`write_back_to_component`] for 9-7 samples, rounding each with [`lrintf`].
///
/// A tile that is the whole component is rounded into a buffer of its own,
/// and its `f32` buffer goes back to [`crate::recycle`].
pub(crate) fn write_back_to_component_f32(
    comp: &mut ImageComponent,
    ctb: ComponentTileBox,
    component_origin_x: u32,
    component_origin_y: u32,
    samples: Vec<f32>,
) {
    let cw = comp.width as usize;
    let tw = ctb.width() as usize;
    let th = ctb.height() as usize;
    let x0 = ctb.tcx0.saturating_sub(component_origin_x) as usize;
    let y0 = ctb.tcy0.saturating_sub(component_origin_y) as usize;
    if tile_is_component(comp, x0, y0, tw, th, samples.len()) {
        let mut out = crate::recycle::overwritten(samples.len());
        round_all(&samples, &mut out);
        comp.samples = out;
        crate::recycle::give(samples);
        return;
    }
    if comp.samples.is_empty() {
        comp.samples = crate::recycle::zeroed(cw * comp.height as usize);
    }
    let w = tw.min(cw.saturating_sub(x0));
    for y in 0..th {
        let (dst_y, start) = (y0 + y, y * tw);
        if dst_y >= comp.height as usize || start >= samples.len() {
            break;
        }
        let n = w.min(samples.len() - start);
        let at = dst_y * cw + x0;
        round_all(&samples[start..start + n], &mut comp.samples[at..at + n]);
    }
    crate::recycle::give(samples);
}

/// [`lrintf`] of every sample of `samples` into `out`, in a loop that
/// vectorises.
///
/// `f32::round_ties_even` and the saturating `as i32` each keep a loop of them
/// scalar on x86-64, and on its baseline the first is a call to a software
/// `rintf`, which took 15-28% of a JPEG 2000 decode on a Xeon. Below 2^23,
/// adding 2^23 to a magnitude rounds it to an integer, halves to even, in the
/// default rounding mode, and that integer is the sum's bits less those of
/// 2^23; the sign then goes on as integers. A sample of 2^23 or more, or not
/// finite, takes [`lrintf`] in a second pass, which a buffer without one skips.
pub(crate) fn round_all(samples: &[f32], out: &mut [i32]) {
    const INTEGRAL: f32 = 8_388_608.0;
    let mut wide = false;
    for (o, &v) in out.iter_mut().zip(samples) {
        let a = v.abs();
        let small = a < INTEGRAL;
        let n = (a + INTEGRAL).to_bits().wrapping_sub(INTEGRAL.to_bits()) as i32;
        let sign = (v.to_bits() as i32) >> 31;
        *o = if small { (n ^ sign) - sign } else { 0 };
        wide |= !small;
    }
    if wide {
        for (o, &v) in out.iter_mut().zip(samples) {
            if v.abs() >= INTEGRAL || v.is_nan() {
                *o = lrintf(v);
            }
        }
    }
}

/// Round to nearest, ties to even, which is the default IEEE-754 rounding mode,
/// which is what the standard's `lrintf`-style write-back assumes. A value
/// past the `i32` range saturates and a non-finite one is 0.
///
/// Rust's `f32::round()` rounds halves away from zero instead, so using it
/// here would shift every exact-.5 sample by one integer step.
#[inline]
fn lrintf(v: f32) -> i32 {
    if v.is_finite() { v.round_ties_even() as i32 } else { 0 }
}

/// [`lrintf`] spelled out step by step, the twin it is tested against.
#[cfg(test)]
fn lrintf_by_steps(v: f32) -> i32 {
    if !v.is_finite() {
        return 0;
    }
    let t = v.trunc();
    let frac = v - t;
    let abs_frac = frac.abs();
    if abs_frac < 0.5 {
        t as i32
    } else if abs_frac > 0.5 {
        (t + frac.signum()) as i32
    } else {
        // tie: round to even
        let ti = t as i32;
        if ti % 2 == 0 {
            ti
        } else {
            ti + frac.signum() as i32
        }
    }
}

#[cfg(test)]
mod tests;
}
