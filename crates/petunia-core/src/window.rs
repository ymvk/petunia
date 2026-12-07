// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Turning sample values into something displayable.
//!
//! Readers return raw samples in the source's own dtype, so 16-bit
//! fluorescence stays 16-bit and `f32` stays `f32`. That is right for analysis
//! and wrong for a screen, which wants 8 bits per channel. This module bridges
//! the two.
//!
//! Casting is not enough. [`Array::as_u16`] and its siblings only reinterpret
//! bytes, and taking the high byte of a 16-bit channel whose signal occupies
//! 40..900 renders near-black, because the top byte of 900 is 3. What makes it
//! visible is mapping a window onto `0..=255`, either the range the data
//! occupies or the range the instrument recorded.
//!
//! | Situation | Function |
//! |---|---|
//! | a recorded [`ChannelWindow`] | [`apply_window`] |
//! | no window, and the data should be visible | [`normalize`] |
//! | a dtype change only | [`convert_sample_type`] |

use crate::array::Array;
use crate::container::ChannelWindow;
use crate::error::{Error, Result};
use crate::pixel::SampleType;

/// The value range a sample type can hold, as `f64`.
///
/// Floats report `0.0..=1.0`, the microscopy convention for normalised float
/// images; `f32::MIN..=f32::MAX` would render every real image a flat
/// mid-grey.
fn full_range(t: SampleType) -> (f64, f64) {
    match t {
        SampleType::U8 => (0.0, u8::MAX as f64),
        SampleType::U16 => (0.0, u16::MAX as f64),
        SampleType::U32 => (0.0, u32::MAX as f64),
        SampleType::I8 => (i8::MIN as f64, i8::MAX as f64),
        SampleType::I16 => (i16::MIN as f64, i16::MAX as f64),
        SampleType::I32 => (i32::MIN as f64, i32::MAX as f64),
        SampleType::F32 | SampleType::F64 => (0.0, 1.0),
    }
}

fn sample_count(img: &Array) -> usize {
    img.as_slice().len() / img.sample_type().bytes()
}

/// Minimum sample count before windowing fans out across the pool.
const PARALLEL_SAMPLES: usize = 262_144;

/// Map `[lo, hi]` onto the full range of `to`, sample by sample.
///
/// `lo == hi` would divide by zero; a constant image maps to the bottom of the
/// target range, which is the only answer that doesn't invent contrast.
fn rescale(img: &Array, lo: f64, hi: f64, to: SampleType) -> Array {
    let n = sample_count(img);
    let (out_lo, out_hi) = full_range(to);
    let span = hi - lo;
    let mut out = Array::new(img.shape(), img.layout(), to);
    if n == 0 || span.abs() < f64::EPSILON {
        return out;
    }
    let gain = (out_hi - out_lo) / span;
    let src_type = img.sample_type();
    let src_bytes = img.as_slice();
    let dst_bytes = out.as_mut_slice();
    let budget = if n >= PARALLEL_SAMPLES { crate::concurrency::inner_parallelism() } else { 1 };

    // 64 KiB LUT for the overwhelmingly common `u16 -> u8` display path.
    if src_type == SampleType::U16 && to == SampleType::U8 && n >= 16_384 {
        let mut lut = vec![0u8; 65_536];
        for (v, slot) in lut.iter_mut().enumerate() {
            let m = (out_lo + (v as f64 - lo) * gain).clamp(out_lo, out_hi);
            *slot = m.round().clamp(0.0, 255.0) as u8;
        }
        let src_u16: &[u16] = bytemuck::cast_slice(src_bytes);
        if budget > 1 {
            petunia_kernels::pool::for_range_into(
                dst_bytes,
                0,
                1,
                petunia_kernels::pool::Grain { align: 4096, least: 16_384 },
                budget,
                |range, dst_part| {
                    for (o, &v) in dst_part.iter_mut().zip(&src_u16[range]) {
                        *o = lut[v as usize];
                    }
                },
            );
        } else {
            for (o, &v) in dst_bytes.iter_mut().zip(src_u16.iter()) {
                *o = lut[v as usize];
            }
        }
        return out;
    }

    let src_bps = src_type.bytes();
    let dst_bps = to.bytes();
    if budget > 1 {
        petunia_kernels::pool::for_range_into(
            dst_bytes,
            0,
            dst_bps,
            petunia_kernels::pool::Grain { align: 4096, least: 16_384 },
            budget,
            |range, dst_part| {
                let s = &src_bytes[range.start * src_bps..range.end * src_bps];
                crate::rescale_slice(src_type, to, s, dst_part, lo, out_lo, out_hi, gain);
            },
        );
    } else {
        crate::rescale_slice(src_type, to, src_bytes, dst_bytes, lo, out_lo, out_hi, gain);
    }
    out
}

/// Map a channel's recorded display window onto the full range of `to`.
///
/// Reach for this when the source recorded a window. It uses `window.start`
/// and `window.end`, the soft bounds a renderer maps to black and white, not
/// `min` and `max`, which are the hard data bounds and usually the dtype's
/// full range.
///
/// # Errors
///
/// [`Error::InvalidOperation`] when the window is empty or not finite, which
/// would otherwise produce a silently black image.
pub fn apply_window(img: &Array, window: ChannelWindow, to: SampleType) -> Result<Array> {
    if !window.start.is_finite() || !window.end.is_finite() || window.end <= window.start {
        return Err(Error::InvalidOperation {
            operation: "apply_window",
            reason: format!(
                "window start {} / end {} is empty or not finite",
                window.start, window.end
            ),
        });
    }
    Ok(rescale(img, window.start, window.end, to))
}

/// Map the image's own min..max onto the full range of `to`.
///
/// The fallback when no window was recorded. The window is per-image, so a tile
/// walk normalised this way is not consistent between tiles; compute the range
/// once over a coarse level and use [`apply_window`] when that matters.
pub fn normalize(img: &Array, to: SampleType) -> Array {
    let n = sample_count(img);
    if n == 0 {
        return Array::new(img.shape(), img.layout(), to);
    }
    let (lo, hi) = crate::min_max_slice(img.sample_type(), img.as_slice());
    rescale(img, lo, hi, to)
}

/// Change dtype, rescaling each type's full range onto the other's.
///
/// `u16` to `u8` divides by 257 and back multiplies by it, so a round trip is
/// lossless. There is no windowing, so a faint 16-bit channel stays as dark as
/// it was; use [`normalize`] or [`apply_window`] to make it visible, and this
/// to change the container. A same-type conversion clones.
pub fn convert_sample_type(img: &Array, to: SampleType) -> Array {
    if img.sample_type() == to {
        return img.clone();
    }
    let (lo, hi) = full_range(img.sample_type());
    rescale(img, lo, hi, to)
}

/// [`convert_sample_type`] to [`SampleType::U8`], the display case.
pub fn to_u8(img: &Array) -> Array {
    convert_sample_type(img, SampleType::U8)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::pixel::ChannelStorage;

    /// A 1-row, 1-channel array, which is the shape every check here uses,
    /// since windowing walks the sample stream and never looks at the geometry.
    fn row(data: Vec<u8>, n: usize, st: SampleType) -> Array {
        Array::from_raw(data, [1, 1, 1, n as u32, 1], ChannelStorage::Interleaved, st)
            .expect("test fixture buffer matches its shape")
    }

    fn u16_img(vals: &[u16]) -> Array {
        let mut data = Vec::with_capacity(vals.len() * 2);
        for v in vals {
            data.extend_from_slice(&v.to_ne_bytes());
        }
        row(data, vals.len(), SampleType::U16)
    }

    #[test]
    fn full_range_conversion_round_trips_u8() {
        let src = row(vec![0, 1, 127, 128, 254, 255], 6, SampleType::U8);
        let wide = convert_sample_type(&src, SampleType::U16);
        let back = convert_sample_type(&wide, SampleType::U8);
        assert_eq!(back.as_slice(), src.as_slice(), "u8 -> u16 -> u8 must be lossless");
    }

    #[test]
    fn full_range_conversion_maps_the_extremes_exactly() {
        let src = u16_img(&[0, u16::MAX]);
        let out = to_u8(&src);
        assert_eq!(out.as_slice(), &[0, 255]);
        assert_eq!(out.sample_type(), SampleType::U8);
    }

    /// The motivating case, a faint 16-bit channel occupying 40..900.
    ///
    /// A naive high-byte cast renders it black; windowing makes it visible.
    #[test]
    fn windowing_a_faint_channel_uses_the_whole_output_range() {
        let src = u16_img(&[40, 300, 600, 900]);

        // 900/257 is ~3.5, so the brightest sample lands on 4 of 255. The
        // exact number does not matter; that it is indistinguishable from black
        // does.
        let naive = to_u8(&src);
        assert!(
            naive.as_slice().iter().all(|&b| b < 8),
            "full-range cast should be near-black here: {:?}",
            naive.as_slice()
        );

        let windowed = apply_window(
            &src,
            ChannelWindow {
                start: 40.0,
                end: 900.0,
                min: 0.0,
                max: 65535.0,
            },
            SampleType::U8,
        )
        .expect("window");
        assert_eq!(windowed.as_slice().first(), Some(&0));
        assert_eq!(windowed.as_slice().last(), Some(&255));
        // ...and monotone in between, which is what "a window" means.
        assert!(windowed.as_slice().windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn values_outside_the_window_clamp_rather_than_wrap() {
        let src = u16_img(&[0, 100, 500, 1000, 5000]);
        let out = apply_window(
            &src,
            ChannelWindow {
                start: 100.0,
                end: 1000.0,
                min: 0.0,
                max: 65535.0,
            },
            SampleType::U8,
        )
        .expect("window");
        assert_eq!(out.as_slice()[0], 0, "below start must floor, not wrap");
        assert_eq!(out.as_slice()[1], 0);
        assert_eq!(out.as_slice()[3], 255);
        assert_eq!(out.as_slice()[4], 255, "above end must ceil, not wrap");
    }

    #[test]
    fn an_empty_or_inverted_window_is_an_error_not_a_black_image() {
        let src = u16_img(&[1, 2, 3]);
        let bad = [
            ChannelWindow {
                start: 10.0,
                end: 10.0,
                min: 0.0,
                max: 1.0,
            },
            ChannelWindow {
                start: 900.0,
                end: 40.0,
                min: 0.0,
                max: 1.0,
            },
            ChannelWindow {
                start: f64::NAN,
                end: 1.0,
                min: 0.0,
                max: 1.0,
            },
        ];
        for w in bad {
            assert!(
                apply_window(&src, w, SampleType::U8).is_err(),
                "{w:?} accepted"
            );
        }
    }

    #[test]
    fn normalize_derives_the_window_from_the_data() {
        let src = u16_img(&[1000, 1500, 2000]);
        let out = normalize(&src, SampleType::U8);
        assert_eq!(out.as_slice(), &[0, 128, 255]);
    }

    /// A constant image has no contrast to find.
    ///
    /// Inventing some by dividing through a zero span would give a NaN or a
    /// wall of white.
    #[test]
    fn normalize_of_a_constant_image_is_flat_not_nan() {
        let src = u16_img(&[7, 7, 7, 7]);
        let out = normalize(&src, SampleType::U8);
        assert_eq!(out.as_slice(), &[0, 0, 0, 0]);
    }

    #[test]
    fn signed_and_float_sources_convert_through_their_own_ranges() {
        // i16: the range is symmetric about zero, so the midpoint maps to mid-grey.
        let data: Vec<u8> = [i16::MIN, 0i16, i16::MAX]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        let src = row(data, 3, SampleType::I16);
        let out = to_u8(&src);
        assert_eq!(out.as_slice()[0], 0);
        assert_eq!(out.as_slice()[2], 255);
        assert!((127..=128).contains(&out.as_slice()[1]), "got {}", out.as_slice()[1]);

        // f32 uses the 0..1 microscopy convention, not f32::MIN..MAX.
        let data: Vec<u8> = [0.0f32, 0.5, 1.0]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        let src = row(data, 3, SampleType::F32);
        let out = to_u8(&src);
        assert_eq!(out.as_slice(), &[0, 128, 255]);
    }

    #[test]
    fn geometry_and_channel_count_are_preserved() {
        let src = Array::new([1, 1, 5, 7, 3], ChannelStorage::Interleaved, SampleType::U16);
        let out = to_u8(&src);
        assert_eq!((out.width(), out.height(), out.channels()), (7, 5, 3));
        assert_eq!(out.as_slice().len(), 7 * 5 * 3);
    }

    #[test]
    fn a_same_type_conversion_is_an_identity() {
        let src = row(vec![1, 2, 3, 4], 4, SampleType::U8);
        assert_eq!(convert_sample_type(&src, SampleType::U8).as_slice(), src.as_slice());
    }
}
