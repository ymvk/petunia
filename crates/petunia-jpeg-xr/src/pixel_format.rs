// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Output formatting (9.10), which is the colour transform and then the step
//! from a sample to an output value of the codestream's depth.

x86_v3_items! {
use crate::error::{DecodeError, Result};
use crate::header::{CodedImage, InternalClrFmt, OutputBitDepth, OutputClrFmt};
use crate::output::{Formatted, Samples};
#[cfg(doc)]
use crate::reconstruct::reconstruct_window;
use crate::reconstruct::{SamplePlane, Window};

/// `floor(x / 2)`, which is not `x / 2` for negative `x` in Rust any more than
/// in C.
#[inline(always)]
fn floor_div2(x: i32) -> i32 {
    x >> 1
}

/// `ceil(x / 2)`.
#[inline(always)]
fn ceil_div2(x: i32) -> i32 {
    (x.wrapping_neg() >> 1).wrapping_neg()
}

/// The inverse colour transform (9.10.2), YUV to RGB.
///
/// Wraps, as the inverse transforms in [`crate::transform`] do. A conforming
/// stream never leaves the 32-bit range here, and a crafted one gets wrapped
/// samples, the same in every build.
#[inline(always)]
fn yuv_to_rgb(yy: i32, u: i32, v: i32) -> (i32, i32, i32) {
    let g = yy.wrapping_sub(floor_div2(u.wrapping_neg()));
    let r = g.wrapping_sub(u).wrapping_sub(ceil_div2(v));
    let b = v.wrapping_add(r);
    (r, g, b)
}

/// Output formatting parameters derived from the image and plane headers.
#[derive(Clone, Copy)]
pub(crate) struct FormatParams {
    pub(crate) colour: bool,
    pub(crate) scale: u32,
    pub(crate) shift_bits: u32,
    pub(crate) add: i32,
    pub(crate) clip_low: i32,
    pub(crate) clip_high: i32,
    pub(crate) bitdepth: OutputBitDepth,
}

impl FormatParams {
    /// An output with no sample in it.
    pub(crate) fn no_samples(&self) -> Formatted {
        Formatted::Samples(match self.bitdepth {
            OutputBitDepth::Bd16 | OutputBitDepth::Bd10 => Samples::U16(Vec::new()),
            _ => Samples::U8(Vec::new()),
        })
    }

    pub(crate) fn from_image(ci: &CodedImage) -> Result<Self> {
        let ih = &ci.image;
        let hdr = &ci.primary;
        let nc = hdr.num_components;

        // Table 158. These are two independent conditions and conflating them is
        // wrong: a YUV or CMYK-direct *output* format wants the internal
        // representation as-is, but even when it does not, which transform runs is
        // selected by the *internal* format. `YONLY` and `NCOMPONENT` have no
        // colour transform at all, whatever the output format asks for.
        let wants_transform = !matches!(
            ih.output_clr_fmt,
            OutputClrFmt::Yuv420
                | OutputClrFmt::Yuv422
                | OutputClrFmt::Yuv444
                | OutputClrFmt::CmykDirect
        );
        if wants_transform && hdr.internal_clr_fmt == InternalClrFmt::Yuvk {
            return Err(DecodeError::Unsupported("CMYK output formatting".into()));
        }
        if ih.output_clr_fmt == OutputClrFmt::Rgbe {
            return Err(DecodeError::Unsupported("RGBE output formatting".into()));
        }
        let colour_transform = wants_transform
            && matches!(
                hdr.internal_clr_fmt,
                InternalClrFmt::Yuv420 | InternalClrFmt::Yuv422 | InternalClrFmt::Yuv444
            );

        let scale = if hdr.scaled { 3 } else { 0 };
        let shift_bits = hdr.shift_bits;
        // Table 159: the bias, rounding term and clipping range per bit depth.
        let (bias, round, clip_low, clip_high) = match ih.output_bitdepth {
            OutputBitDepth::Bd8 => (1 << 7, if hdr.scaled { 3 } else { 0 }, 0, 255),
            OutputBitDepth::Bd16 => (1 << 15, if hdr.scaled { 4 } else { 0 }, 0, 65535),
            OutputBitDepth::Bd5 => (16, if hdr.scaled { 3 } else { 0 }, 0, 31),
            OutputBitDepth::Bd10 => (512, if hdr.scaled { 3 } else { 0 }, 0, 1023),
            other => {
                return Err(DecodeError::Unsupported(format!(
                    "output bit depth {other:?}"
                )));
            }
        };
        let offset = (bias >> shift_bits) << scale;
        Ok(Self {
            colour: colour_transform && nc >= 3,
            scale,
            shift_bits,
            add: offset + round,
            clip_low,
            clip_high,
            bitdepth: ih.output_bitdepth,
        })
    }
}

/// Output formatting per 9.10, running colour conversion, then bias, scaling
/// and clipping to the output bit depth, cropped to the coded image window.
pub fn format_output(ci: &CodedImage, plane: &SamplePlane) -> Result<Samples> {
    format_window(ci, plane, &Window::whole(ci))
}

/// [`format_output`] of the output pixels of `window` from `plane`, the
/// window's reconstruction ([`reconstruct_window`]).
pub fn format_window(ci: &CodedImage, plane: &SamplePlane, window: &Window) -> Result<Samples> {
    let ih = &ci.image;
    let params = FormatParams::from_image(ci)?;

    // The output rectangle, from the window's first macroblock.
    let out = window.out;
    let (w, h) = (out.width as usize, out.height as usize);
    let x0 = (out.x + ih.left_margin) as usize - window.mbx.0 * 16;
    let y0 = (out.y + ih.top_margin) as usize - window.mby.0 * 16;
    let nc = plane.num_components;
    let comps: Vec<&[i32]> = (0..nc).map(|i| plane.component(i)).collect();

    Ok(format_from_components(&comps, plane.width, w, h, x0, y0, params))
}

/// Run `$body` with `$finish` the step from a sample to an 8-bit output value under `$params`.
///
/// The closures take the values, not references to them: where the band
/// loop is not inlined into this frame, the bytes it stores could alias
/// such a reference, and the loop that formats a row would stay scalar.
macro_rules! with_finish_u8 {
    ($params:expr, |$finish:ident| $body:expr) => {{
        let FormatParams { add, clip_low: low, clip_high: high, scale, shift_bits: shift, .. } = $params;
        match ($params.bitdepth, scale, shift) {
            (OutputBitDepth::Bd8, 0, 0) => {
                let $finish = move |s: i32| s.wrapping_add(add).clamp(low, high) as u8;
                $body
            }
            (OutputBitDepth::Bd8, 3, 0) => {
                let $finish = move |s: i32| (s.wrapping_add(add) >> 3).clamp(low, high) as u8;
                $body
            }
            (OutputBitDepth::Bd5, _, _) => {
                let $finish = move |s: i32| widen5(((s.wrapping_add(add) >> scale) << shift).clamp(low, high) as u8);
                $body
            }
            _ => {
                let $finish = move |s: i32| ((s.wrapping_add(add) >> scale) << shift).clamp(low, high) as u8;
                $body
            }
        }
    }};
}
pub(crate) use with_finish_u8;

/// [`with_finish_u8`] for a 16-bit output, each value through `$wrap`.
macro_rules! with_finish_u16 {
    ($params:expr, $wrap:expr, |$finish:ident| $body:expr) => {{
        let FormatParams { add, clip_low: low, clip_high: high, scale, shift_bits: shift, .. } = $params;
        match ($params.bitdepth, scale, shift) {
            (OutputBitDepth::Bd16, 0, 0) => {
                let $finish = move |s: i32| $wrap(s.wrapping_add(add).clamp(low, high) as u16);
                $body
            }
            (OutputBitDepth::Bd16, 3, 0) => {
                let $finish = move |s: i32| $wrap((s.wrapping_add(add) >> 3).clamp(low, high) as u16);
                $body
            }
            (OutputBitDepth::Bd10, _, _) => {
                let $finish =
                    move |s: i32| $wrap(widen10(((s.wrapping_add(add) >> scale) << shift).clamp(low, high) as u16));
                $body
            }
            _ => {
                let $finish = move |s: i32| $wrap(((s.wrapping_add(add) >> scale) << shift).clamp(low, high) as u16);
                $body
            }
        }
    }};
}
pub(crate) use with_finish_u16;

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn format_one_row<T: Copy, F: Fn(i32) -> T>(
    strip: &[i32],
    comp_stride: usize,
    nc: usize,
    offset: usize,
    w: usize,
    colour: bool,
    out_row: &mut [T],
    finish: &F,
) {
    if colour && nc == 3 {
        let c0 = &strip[offset..offset + w];
        let c1 = &strip[comp_stride + offset..comp_stride + offset + w];
        let c2 = &strip[2 * comp_stride + offset..2 * comp_stride + offset + w];
        for (((px, &yy), &u), &v) in out_row.as_chunks_mut::<3>().0.iter_mut().zip(c0).zip(c1).zip(c2) {
            let (r, g, b) = yuv_to_rgb(yy, u, v);
            px[0] = finish(r);
            px[1] = finish(g);
            px[2] = finish(b);
        }
    } else if !colour && nc == 1 {
        let c0 = &strip[offset..offset + w];
        for (o, &s) in out_row.iter_mut().zip(c0) {
            *o = finish(s);
        }
    } else if colour {
        let c0 = &strip[offset..offset + w];
        let c1 = &strip[comp_stride + offset..comp_stride + offset + w];
        let c2 = &strip[2 * comp_stride + offset..2 * comp_stride + offset + w];
        for (x, px) in out_row.chunks_exact_mut(nc).enumerate() {
            let (yy, u, v) = (c0[x], c1[x], c2[x]);
            let (r, g, b) = yuv_to_rgb(yy, u, v);
            px[0] = finish(r);
            px[1] = finish(g);
            px[2] = finish(b);
            for (i, o) in px[3..].iter_mut().enumerate() {
                *o = finish(strip[(i + 3) * comp_stride + offset + x]);
            }
        }
    } else {
        for (x, px) in out_row.chunks_exact_mut(nc).enumerate() {
            for (i, o) in px.iter_mut().enumerate() {
                *o = finish(strip[i * comp_stride + offset + x]);
            }
        }
    }
}

fn format_from_components(
    comps: &[&[i32]],
    plane_w: usize,
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    params: FormatParams,
) -> Samples {
    let add = params.add;
    let low = params.clip_low;
    let high = params.clip_high;
    let scale = params.scale;
    let shift = params.shift_bits;
    match (params.bitdepth, scale, shift) {
        (OutputBitDepth::Bd16, 0, 0) => Samples::U16(write_pixels_comps(
            comps, plane_w, w, h, x0, y0, params.colour,
            move |s| s.wrapping_add(add).clamp(low, high) as u16,
        )),
        (OutputBitDepth::Bd16, 3, 0) => Samples::U16(write_pixels_comps(
            comps, plane_w, w, h, x0, y0, params.colour,
            move |s| (s.wrapping_add(add) >> 3).clamp(low, high) as u16,
        )),
        (OutputBitDepth::Bd16, _, _) => Samples::U16(write_pixels_comps(
            comps, plane_w, w, h, x0, y0, params.colour,
            move |s| ((s.wrapping_add(add) >> scale) << shift).clamp(low, high) as u16,
        )),
        (OutputBitDepth::Bd10, _, _) => Samples::U16(write_pixels_comps(
            comps, plane_w, w, h, x0, y0, params.colour,
            move |s| widen10(((s.wrapping_add(add) >> scale) << shift).clamp(low, high) as u16),
        )),
        (OutputBitDepth::Bd5, _, _) => Samples::U8(write_pixels_comps(
            comps, plane_w, w, h, x0, y0, params.colour,
            move |s| widen5(((s.wrapping_add(add) >> scale) << shift).clamp(low, high) as u8),
        )),
        (_, 0, 0) => Samples::U8(write_pixels_comps(
            comps, plane_w, w, h, x0, y0, params.colour,
            move |s| s.wrapping_add(add).clamp(low, high) as u8,
        )),
        (_, 3, 0) => Samples::U8(write_pixels_comps(
            comps, plane_w, w, h, x0, y0, params.colour,
            move |s| (s.wrapping_add(add) >> 3).clamp(low, high) as u8,
        )),
        _ => Samples::U8(write_pixels_comps(
            comps, plane_w, w, h, x0, y0, params.colour,
            move |s| ((s.wrapping_add(add) >> scale) << shift).clamp(low, high) as u8,
        )),
    }
}

/// A 10-bit sample over the 16-bit range: 0 stays 0 and 1023 becomes 65535.
#[inline(always)]
pub(crate) fn widen10(v: u16) -> u16 {
    v << 6 | v >> 4
}

/// A 5-bit sample over the 8-bit range: 0 stays 0 and 31 becomes 255.
#[inline(always)]
pub(crate) fn widen5(v: u8) -> u8 {
    v << 3 | v >> 2
}

/// Interleave the coded window of `comps` into output samples, applying the
/// inverse colour transform (9.10.2) to the first three components when
/// `colour` is set and then `finish` to every sample.
#[allow(clippy::too_many_arguments)]
fn write_pixels_comps<T: Copy + Default, F: Fn(i32) -> T>(
    comps: &[&[i32]],
    plane_w: usize,
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    colour: bool,
    finish: F,
) -> Vec<T> {
    let nc = comps.len();
    let mut out = vec![T::default(); w * h * nc];
    if w == 0 || nc == 0 {
        return out;
    }
    let mut rows: Vec<&[i32]> = Vec::with_capacity(nc);
    for (y, out_row) in out.chunks_exact_mut(w * nc).enumerate() {
        let start = (y + y0) * plane_w + x0;
        if colour && nc == 3 {
            let c0 = &comps[0][start..start + w];
            let c1 = &comps[1][start..start + w];
            let c2 = &comps[2][start..start + w];
            for (((px, &yy), &u), &v) in out_row.as_chunks_mut::<3>().0.iter_mut().zip(c0).zip(c1).zip(c2) {
                let (r, g, b) = yuv_to_rgb(yy, u, v);
                px[0] = finish(r);
                px[1] = finish(g);
                px[2] = finish(b);
            }
        } else if !colour && nc == 1 {
            let c0 = &comps[0][start..start + w];
            for (o, &s) in out_row.iter_mut().zip(c0) {
                *o = finish(s);
            }
        } else {
            rows.clear();
            rows.extend(comps.iter().map(|c| &c[start..start + w]));
            if colour {
                let (c0, c1, c2) = (rows[0], rows[1], rows[2]);
                for (x, px) in out_row.chunks_exact_mut(nc).enumerate() {
                    let (yy, u, v) = (c0[x], c1[x], c2[x]);
                    let (r, g, b) = yuv_to_rgb(yy, u, v);
                    px[0] = finish(r);
                    px[1] = finish(g);
                    px[2] = finish(b);
                    for (o, row) in px[3..].iter_mut().zip(&rows[3..]) {
                        *o = finish(row[x]);
                    }
                }
            } else {
                for (x, px) in out_row.chunks_exact_mut(nc).enumerate() {
                    for (o, row) in px.iter_mut().zip(&rows) {
                        *o = finish(row[x]);
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests;
}
