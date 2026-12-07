// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Multiscale (pyramid) downsampler.
//!
//! Used by [`super::write_ome_zarr`] / [`super::write_ozx`] to
//! generate each lower-resolution level from the level above.
//! There are two methods, both pure CPU, with no allocation past
//! the output image.
//!
//! - **[`DownsampleMethod::Area`]** block-averages a `factor_y x
//!   factor_x` window of source pixels into one destination
//!   pixel. Best for natural or continuous-tone images
//!   (brightfield histology, fluorescence). Default for unsigned
//!   integer and floating-point images.
//! - **[`DownsampleMethod::Point`]** picks the top-left pixel of
//!   each window, which is nearest-neighbour. Default for
//!   signed-integer images, where averaging label or sentinel
//!   values is meaningless.
//!
//! Per-axis factors are taken from the caller's
//! [`super::MultiscaleOptions::downsample_factors`]. Channels
//! and Z (when present) typically use factor `1`.

use petunia_core::{Array, ChannelStorage, Result, SampleType};

/// Downsampling method for one pyramid level -> the next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownsampleMethod {
    /// Block-average a `factor_y x factor_x` window of source pixels into one
    /// destination pixel.
    ///
    /// Continuous-tone preserving.
    Area,
    /// Pick the top-left pixel of each window (nearest-neighbour downsample).
    ///
    /// Preserves discrete label values without interpolation artefacts.
    Point,
}

/// Downsample `image` by `factors` using `method`.
///
/// `factors` is in array order, so single-channel `(y, x)` takes `[fy, fx]`
/// and multi-channel `(c, y, x)` takes `[fc, fy, fx]`, typically
/// `[1, fy, fx]`.
///
/// Returns a new interleaved [`Array`] whose dims are
/// `ceil(orig / factor)` along Y and X. The channel axis is
/// reduced by the channel-axis factor (typically `1`). Per-axis
/// factor of `1` is a no-op.
///
/// The kernels index `(y * width + x) * C + c`, so `image` must be a 2-D
/// interleaved array; anything else is refused rather than averaged as if it
/// were one.
pub fn downsample(
    image: &Array,
    factors: &[u64],
    method: DownsampleMethod,
) -> Result<Array> {
    if factors.contains(&0) {
        return Err(crate::error::Error::InvalidFormat(
            "downsample factors must be > 0".into(),
        ));
    }
    if image.layout() != ChannelStorage::Interleaved || image.t() != 1 || image.z() != 1 {
        return Err(crate::error::Error::InvalidFormat(format!(
            "the downsampler is 2-D interleaved; got {:?} shape {:?}",
            image.layout(),
            image.shape()
        )));
    }
    let nc = image.channels();
    let (fc, fy, fx) = if nc == 1 {
        if factors.len() != 2 {
            return Err(crate::error::Error::InvalidFormat(format!(
                "single-channel image expects 2 downsample factors (y, x); got {}",
                factors.len()
            )));
        }
        (1u64, factors[0], factors[1])
    } else {
        if factors.len() != 3 {
            return Err(crate::error::Error::InvalidFormat(format!(
                "multi-channel image expects 3 downsample factors (c, y, x); got {}",
                factors.len()
            )));
        }
        (factors[0], factors[1], factors[2])
    };
    if fc != 1 {
        return Err(crate::error::Error::InvalidFormat(
            "channel-axis downsampling > 1 not supported in v1; pass `[1, fy, fx]`".into(),
        ));
    }

    let new_h = ((image.height() as u64).div_ceil(fy)) as u32;
    let new_w = ((image.width() as u64).div_ceil(fx)) as u32;

    if fy == 1 && fx == 1 {
        return Ok(image.clone());
    }

    match method {
        DownsampleMethod::Point => downsample_point(image, fy, fx, new_w, new_h),
        DownsampleMethod::Area => downsample_area(image, fy, fx, new_w, new_h),
    }
}

/// One 2-D interleaved level, from bytes the caller has just produced.
fn level(data: Vec<u8>, w: u32, h: u32, c: u32, st: SampleType) -> Result<Array> {
    Array::from_raw(data, [1, 1, h, w, c], ChannelStorage::Interleaved, st)
}

/// Top-left pixel of each `fy x fx` block.
///
/// Works for any sample type because it copies bytes and does no arithmetic
/// on samples.
fn downsample_point(image: &Array, fy: u64, fx: u64, new_w: u32, new_h: u32) -> Result<Array> {
    let bps = image.sample_type().bytes();
    let nc = image.channels() as usize;
    let pixel_bytes = nc * bps;
    let mut out = vec![0u8; new_w as usize * new_h as usize * pixel_bytes];
    let src_stride = image.width() as usize * pixel_bytes;
    let dst_stride = new_w as usize * pixel_bytes;
    for dy in 0..new_h as u64 {
        let sy = dy * fy;
        let src_row = sy as usize * src_stride;
        let dst_row = dy as usize * dst_stride;
        for dx in 0..new_w as u64 {
            let sx = dx * fx;
            let src_off = src_row + sx as usize * pixel_bytes;
            let dst_off = dst_row + dx as usize * pixel_bytes;
            out[dst_off..dst_off + pixel_bytes]
                .copy_from_slice(&image.as_slice()[src_off..src_off + pixel_bytes]);
        }
    }
    level(out, new_w, new_h, image.channels(), image.sample_type())
}

/// Block-average a `fy x fx` window into one pixel per channel.
///
/// Dispatches on sample type so each variant can use a native accumulator (u32
/// / i32 / f64) avoiding precision loss and staying SIMD-friendly per channel.
fn downsample_area(
    image: &Array,
    fy: u64,
    fx: u64,
    new_w: u32,
    new_h: u32,
) -> Result<Array> {
    macro_rules! run_area {
        ($ty:ty, $acc:ty, $variant:ident) => {{
            let src = bytemuck::cast_slice::<u8, $ty>(image.as_slice());
            let nc = image.channels() as usize;
            let src_w = image.width() as usize;
            let src_h = image.height() as usize;
            let src_pixel_stride = nc;
            let src_row_stride = src_w * src_pixel_stride;
            let mut out: Vec<$ty> = vec![<$ty>::default(); new_w as usize * new_h as usize * nc];
            let dst_row_stride = new_w as usize * nc;
            for dy in 0..new_h as u64 {
                let y0 = (dy * fy) as usize;
                let y1 = (y0 + fy as usize).min(src_h);
                for dx in 0..new_w as u64 {
                    let x0 = (dx * fx) as usize;
                    let x1 = (x0 + fx as usize).min(src_w);
                    let count = ((y1 - y0) * (x1 - x0)) as $acc;
                    if count == 0 {
                        continue;
                    }
                    let dst_off = dy as usize * dst_row_stride + dx as usize * nc;
                    for ch in 0..nc {
                        let mut sum: $acc = 0 as $acc;
                        for sy in y0..y1 {
                            let row = sy * src_row_stride;
                            for sx in x0..x1 {
                                let off = row + sx * src_pixel_stride + ch;
                                sum += src[off] as $acc;
                            }
                        }
                        out[dst_off + ch] = (sum / count) as $ty;
                    }
                }
            }
            let bytes = bytemuck::cast_slice::<$ty, u8>(&out).to_vec();
            return level(bytes, new_w, new_h, image.channels(), SampleType::$variant);
        }};
    }
    macro_rules! run_area_float {
        ($ty:ty, $acc:ty, $variant:ident) => {{
            let src = bytemuck::cast_slice::<u8, $ty>(image.as_slice());
            let nc = image.channels() as usize;
            let src_w = image.width() as usize;
            let src_h = image.height() as usize;
            let src_pixel_stride = nc;
            let src_row_stride = src_w * src_pixel_stride;
            let mut out: Vec<$ty> = vec![<$ty>::default(); new_w as usize * new_h as usize * nc];
            let dst_row_stride = new_w as usize * nc;
            for dy in 0..new_h as u64 {
                let y0 = (dy * fy) as usize;
                let y1 = (y0 + fy as usize).min(src_h);
                for dx in 0..new_w as u64 {
                    let x0 = (dx * fx) as usize;
                    let x1 = (x0 + fx as usize).min(src_w);
                    let count = ((y1 - y0) * (x1 - x0)) as $acc;
                    if count == 0.0 {
                        continue;
                    }
                    let dst_off = dy as usize * dst_row_stride + dx as usize * nc;
                    for ch in 0..nc {
                        let mut sum: $acc = 0.0;
                        for sy in y0..y1 {
                            let row = sy * src_row_stride;
                            for sx in x0..x1 {
                                let off = row + sx * src_pixel_stride + ch;
                                sum += src[off] as $acc;
                            }
                        }
                        out[dst_off + ch] = (sum / count) as $ty;
                    }
                }
            }
            let bytes = bytemuck::cast_slice::<$ty, u8>(&out).to_vec();
            return level(bytes, new_w, new_h, image.channels(), SampleType::$variant);
        }};
    }

    match image.sample_type() {
        SampleType::U8 => run_area!(u8, u32, U8),
        SampleType::U16 => run_area!(u16, u64, U16),
        SampleType::U32 => run_area!(u32, u64, U32),
        SampleType::I8 => run_area!(i8, i32, I8),
        SampleType::I16 => run_area!(i16, i64, I16),
        SampleType::I32 => run_area!(i32, i64, I32),
        SampleType::F32 => run_area_float!(f32, f64, F32),
        SampleType::F64 => run_area_float!(f64, f64, F64),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill_u8(w: u32, h: u32, c: u32, val: u8) -> Array {
        let n = (w * h * c) as usize;
        level(vec![val; n], w, h, c, SampleType::U8).unwrap()
    }

    #[test]
    fn area_downsample_2x_uniform_preserves_value() {
        let img = fill_u8(8, 8, 1, 42);
        let out = downsample(&img, &[2, 2], DownsampleMethod::Area).unwrap();
        assert_eq!((out.width(), out.height()), (4, 4));
        assert!(out.as_slice().iter().all(|&v| v == 42));
    }

    #[test]
    fn point_downsample_picks_top_left() {
        // Build a 4x4 single-channel u8 image where each pixel
        // value is its row*4+col index. Point-sample with
        // factor 2 should pick (0,0)=0, (0,2)=2, (2,0)=8, (2,2)=10.
        let mut data = vec![0u8; 16];
        for (i, d) in data.iter_mut().enumerate() {
            *d = i as u8;
        }
        let img = level(data, 4, 4, 1, SampleType::U8).unwrap();
        let out = downsample(&img, &[2, 2], DownsampleMethod::Point).unwrap();
        assert_eq!(out.as_slice(), vec![0, 2, 8, 10]);
    }

    #[test]
    fn area_downsample_3channel_block_average() {
        // 4x4 RGB u8 image, each channel a different gradient.
        let mut data = Vec::with_capacity(4 * 4 * 3);
        for y in 0..4u8 {
            for x in 0..4u8 {
                data.push(x);          // R = column index
                data.push(y);          // G = row index
                data.push(x + y);      // B = sum
            }
        }
        let img = level(data, 4, 4, 3, SampleType::U8).unwrap();
        let out = downsample(&img, &[1, 2, 2], DownsampleMethod::Area).unwrap();
        assert_eq!((out.width(), out.height(), out.channels()), (2, 2, 3));
        // top-left destination = mean of pixels (0,0),(1,0),(0,1),(1,1)
        // R: (0+1+0+1)/4 = 0 (integer div)
        // G: (0+0+1+1)/4 = 0
        // B: (0+1+1+2)/4 = 1
        assert_eq!(&out.as_slice()[0..3], &[0, 0, 1]);
    }

    #[test]
    fn factor_1_is_clone() {
        let img = fill_u8(7, 5, 1, 9);
        let out = downsample(&img, &[1, 1], DownsampleMethod::Area).unwrap();
        assert_eq!((out.width(), out.height()), (7, 5));
        assert_eq!(out.as_slice(), img.as_slice());
    }

    #[test]
    fn ceil_div_rounds_up() {
        // 7x9 with factor 2 -> 4x5 (ceil)
        let img = fill_u8(7, 9, 1, 0);
        let out = downsample(&img, &[2, 2], DownsampleMethod::Point).unwrap();
        assert_eq!((out.width(), out.height()), (4, 5));
    }
}
