// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Typed inner loops for [`crate::window`].
//!
//! Compiled a second time for x86-64-v3 on x86_64 (see the crate root) so
//! floating-point rescaling and integer min/max vectorise with AVX2/FMA.

x86_v3_items! {
use crate::pixel::SampleType;

/// Find `(min, max)` across all samples in `src` as `f64`.
///
/// Mirrors the `<` / `>` comparison semantics of [`crate::window::normalize`],
/// ignoring `NaN` values for floating-point inputs.
pub fn min_max_slice(src_type: SampleType, src: &[u8]) -> (f64, f64) {
    if src.is_empty() {
        return (f64::INFINITY, f64::NEG_INFINITY);
    }
    macro_rules! int_minmax {
        ($t:ty) => {{
            let s: &[$t] = bytemuck::cast_slice(src);
            let mut lo = s[0];
            let mut hi = s[0];
            for &v in &s[1..] {
                lo = lo.min(v);
                hi = hi.max(v);
            }
            (lo as f64, hi as f64)
        }};
    }
    match src_type {
        SampleType::U8 => int_minmax!(u8),
        SampleType::U16 => int_minmax!(u16),
        SampleType::U32 => int_minmax!(u32),
        SampleType::I8 => int_minmax!(i8),
        SampleType::I16 => int_minmax!(i16),
        SampleType::I32 => int_minmax!(i32),
        SampleType::F32 => {
            let s: &[f32] = bytemuck::cast_slice(src);
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &v in s {
                let v = v as f64;
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
            (lo, hi)
        }
        SampleType::F64 => {
            let s: &[f64] = bytemuck::cast_slice(src);
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &v in s {
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
            (lo, hi)
        }
    }
}

/// Rescale every sample in `src` from `[lo, ..]` onto `[out_lo, out_hi]` using
/// `gain`, writing `dst_type` samples into `dst`.
#[allow(clippy::too_many_arguments)]
pub fn rescale_slice(
    src_type: SampleType,
    dst_type: SampleType,
    src: &[u8],
    dst: &mut [u8],
    lo: f64,
    out_lo: f64,
    out_hi: f64,
    gain: f64,
) {
    if src.is_empty() {
        return;
    }
    macro_rules! dispatch_dst {
        ($src_ty:ty, $src_slice:expr) => {{
            let s: &[$src_ty] = $src_slice;
            match dst_type {
                SampleType::U8 => {
                    for (o, &v) in dst.iter_mut().zip(s.iter()) {
                        let m = (out_lo + (v as f64 - lo) * gain).clamp(out_lo, out_hi);
                        *o = m.round().clamp(0.0, 255.0) as u8;
                    }
                }
                SampleType::U16 => {
                    let d: &mut [u16] = bytemuck::cast_slice_mut(dst);
                    for (o, &v) in d.iter_mut().zip(s.iter()) {
                        let m = (out_lo + (v as f64 - lo) * gain).clamp(out_lo, out_hi);
                        *o = m.round().clamp(0.0, u16::MAX as f64) as u16;
                    }
                }
                SampleType::U32 => {
                    let d: &mut [u32] = bytemuck::cast_slice_mut(dst);
                    for (o, &v) in d.iter_mut().zip(s.iter()) {
                        let m = (out_lo + (v as f64 - lo) * gain).clamp(out_lo, out_hi);
                        *o = m.round().clamp(0.0, u32::MAX as f64) as u32;
                    }
                }
                SampleType::I8 => {
                    let d: &mut [i8] = bytemuck::cast_slice_mut(dst);
                    for (o, &v) in d.iter_mut().zip(s.iter()) {
                        let m = (out_lo + (v as f64 - lo) * gain).clamp(out_lo, out_hi);
                        *o = m.round().clamp(i8::MIN as f64, i8::MAX as f64) as i8;
                    }
                }
                SampleType::I16 => {
                    let d: &mut [i16] = bytemuck::cast_slice_mut(dst);
                    for (o, &v) in d.iter_mut().zip(s.iter()) {
                        let m = (out_lo + (v as f64 - lo) * gain).clamp(out_lo, out_hi);
                        *o = m.round().clamp(i16::MIN as f64, i16::MAX as f64) as i16;
                    }
                }
                SampleType::I32 => {
                    let d: &mut [i32] = bytemuck::cast_slice_mut(dst);
                    for (o, &v) in d.iter_mut().zip(s.iter()) {
                        let m = (out_lo + (v as f64 - lo) * gain).clamp(out_lo, out_hi);
                        *o = m.round().clamp(i32::MIN as f64, i32::MAX as f64) as i32;
                    }
                }
                SampleType::F32 => {
                    let d: &mut [f32] = bytemuck::cast_slice_mut(dst);
                    for (o, &v) in d.iter_mut().zip(s.iter()) {
                        let m = (out_lo + (v as f64 - lo) * gain).clamp(out_lo, out_hi);
                        *o = m as f32;
                    }
                }
                SampleType::F64 => {
                    let d: &mut [f64] = bytemuck::cast_slice_mut(dst);
                    for (o, &v) in d.iter_mut().zip(s.iter()) {
                        let m = (out_lo + (v as f64 - lo) * gain).clamp(out_lo, out_hi);
                        *o = m;
                    }
                }
            }
        }};
    }
    match src_type {
        SampleType::U8 => dispatch_dst!(u8, src),
        SampleType::U16 => dispatch_dst!(u16, bytemuck::cast_slice(src)),
        SampleType::U32 => dispatch_dst!(u32, bytemuck::cast_slice(src)),
        SampleType::I8 => dispatch_dst!(i8, bytemuck::cast_slice(src)),
        SampleType::I16 => dispatch_dst!(i16, bytemuck::cast_slice(src)),
        SampleType::I32 => dispatch_dst!(i32, bytemuck::cast_slice(src)),
        SampleType::F32 => dispatch_dst!(f32, bytemuck::cast_slice(src)),
        SampleType::F64 => dispatch_dst!(f64, bytemuck::cast_slice(src)),
    }
}
}
