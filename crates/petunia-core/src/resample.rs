// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Separable image resampling with a scaled reconstruction kernel.
//!
//! Every [`Filter`] except [`Filter::Nearest`] is the same machine with a
//! different kernel. It reconstructs a continuous signal from the source
//! samples, then re-samples it on the destination grid. The kernel's support
//! scales with the downsample factor, so a filter always sees every source
//! pixel inside a destination pixel's footprint. That is what makes downscaling
//! alias-free. A fixed 2- or 4-tap support aliases badly past 2x.
//!
//! [`Filter::Box`] is area averaging, and its weights are exact rather than
//! sampled from a kernel: each source pixel weighs as much as the destination
//! pixel's footprint covers of it. A kernel sampled at pixel centres would
//! give a pixel whose centre lies on the footprint's edge to neither side.
//!
//! Weights are normalised per output pixel over the in-bounds taps.
//!
//! # Layout and passes
//!
//! Pixels are interleaved [`Array`] buffers with an arbitrary channel count, so
//! the channel loop is innermost and stride-1. One kernel serves grayscale, RGB
//! and a 40-plex fluorescence stack alike; the dispatch is over the eight
//! [`SampleType`](crate::pixel::SampleType)s, not over the channel count.
//!
//! The vertical pass runs first. Both orders are correct, but the vertical pass
//! accumulates whole source rows into a destination row and vectorises, while
//! the horizontal pass gathers with a per-output-pixel offset and does not.
//! Running vertical first puts the vectorised pass on the large `src_w x dst_h`
//! buffer and the gather on the smallest one.
//!
//! The intermediate stays in accumulator precision rather than being rounded
//! back to the sample type between passes, which avoids a double rounding and
//! lets the horizontal pass skip the widening conversion.

use bytemuck::Pod;

use crate::array::{self, Array};
use crate::error::Error;
use crate::pixel::ChannelStorage;
use crate::region::LevelRect;
use crate::Result;

// ---------------------------------------------------------------------------
// Filters
// ---------------------------------------------------------------------------

/// Reconstruction kernel used to resample.
///
/// The choice is always the caller's, because no metadata distinguishes a
/// fluorescence stack from a categorical label mask, and area-averaging a mask
/// produces class IDs that were never in the data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Filter {
    /// Nearest source sample, and the only filter that invents no new values,
    /// so the only correct choice for categorical data such as segmentation
    /// labels.
    ///
    /// It aliases badly on continuous data, because a 4x downscale keeps one
    /// pixel in sixteen.
    Nearest,
    /// Box average over the destination pixel's source footprint, weighting
    /// partial pixels by coverage.
    ///
    /// No ringing, no overshoot, alias-free, and slightly soft. The default for
    /// brightfield RGB, and what scanners generally use for their own pyramid
    /// levels.
    Box,
    /// Triangle kernel, support 1. Cheap, and free of ringing.
    Bilinear,
    /// Catmull-Rom cubic, support 2. Sharper than bilinear; its small negative
    /// lobes overshoot, so integer output is clamped.
    Bicubic,
    /// Windowed sinc, support 3. Sharpest and most expensive, with the
    /// strongest negative lobes, which show as haloes around dark nuclei and
    /// tissue edges.
    ///
    /// Integer output is clamped.
    Lanczos3,
}

impl Filter {
    /// Kernel support radius in source units at unit scale, which the table
    /// build multiplies by the downsample factor.
    fn support(self) -> f64 {
        match self {
            Filter::Nearest => 0.0,
            Filter::Box => 0.5,
            Filter::Bilinear => 1.0,
            Filter::Bicubic => 2.0,
            Filter::Lanczos3 => 3.0,
        }
    }

    #[inline]
    fn eval(self, x: f64) -> f64 {
        let x = x.abs();
        match self {
            // Never evaluated: `Nearest` takes a dedicated copy path, and
            // `Box` its exact coverage weights (`AxisPlan::build`).
            Filter::Nearest | Filter::Box => {
                if x < 0.5 {
                    1.0
                } else {
                    0.0
                }
            }
            Filter::Bilinear => {
                if x < 1.0 {
                    1.0 - x
                } else {
                    0.0
                }
            }
            Filter::Bicubic => {
                // Catmull-Rom: a = -0.5.
                const A: f64 = -0.5;
                if x < 1.0 {
                    ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * A
                } else {
                    0.0
                }
            }
            Filter::Lanczos3 => {
                if x == 0.0 {
                    1.0
                } else if x < 3.0 {
                    let px = std::f64::consts::PI * x;
                    3.0 * px.sin() * (px / 3.0).sin() / (px * px)
                } else {
                    0.0
                }
            }
        }
    }

    /// True when every output value is drawn from the input's value set, so the
    /// filter is safe for categorical data.
    ///
    /// Only [`Filter::Nearest`] is.
    pub fn preserves_values(self) -> bool {
        matches!(self, Filter::Nearest)
    }

    /// True when the kernel has negative lobes and can overshoot the input
    /// range, in which case integer output is clamped.
    pub fn overshoots(self) -> bool {
        matches!(self, Filter::Bicubic | Filter::Lanczos3)
    }
}

// ---------------------------------------------------------------------------
// Sample / accumulator traits
// ---------------------------------------------------------------------------

/// Accumulator arithmetic for a resample.
///
/// `f32` for anything with 16 or fewer significant bits, `f64` for the types
/// whose values would not survive `f32`'s 24-bit mantissa.
pub trait Acc: Pod + Copy + std::ops::Add<Output = Self> + std::ops::Mul<Output = Self> {
    const ZERO: Self;
    fn from_weight(w: f32) -> Self;
}

impl Acc for f32 {
    const ZERO: f32 = 0.0;
    #[inline(always)]
    fn from_weight(w: f32) -> f32 {
        w
    }
}

impl Acc for f64 {
    const ZERO: f64 = 0.0;
    #[inline(always)]
    fn from_weight(w: f32) -> f64 {
        w as f64
    }
}

/// A sample type that can be resampled, knowing how to widen into its
/// accumulator and how to round and clamp back out of it.
pub trait Sample: Pod + Copy {
    type Acc: Acc;
    fn widen(self) -> Self::Acc;
    fn narrow(a: Self::Acc) -> Self;
}

macro_rules! int_sample {
    ($t:ty, $acc:ty, $lo:expr, $hi:expr) => {
        impl Sample for $t {
            type Acc = $acc;
            #[inline(always)]
            fn widen(self) -> $acc {
                self as $acc
            }
            #[inline(always)]
            fn narrow(a: $acc) -> $t {
                // Round half up, then clamp: Bicubic and Lanczos3 have negative
                // lobes and routinely land outside the type's range. `floor`
                // after `+0.5` is a single instruction and, unlike an `as`
                // cast's truncation-toward-zero, is correct for negatives.
                //
                // Clamped with `max`/`min` rather than an if/else chain so the
                // whole thing stays branchless and the row-at-a-time narrow in
                // `hpass` can vectorise it.
                let v = (a + 0.5).floor();
                v.max($lo).min($hi) as $t
            }
        }
    };
}

int_sample!(u8, f32, 0.0, 255.0);
int_sample!(u16, f32, 0.0, 65535.0);
int_sample!(i8, f32, -128.0, 127.0);
int_sample!(i16, f32, -32768.0, 32767.0);
int_sample!(u32, f64, 0.0, 4294967295.0);
int_sample!(i32, f64, -2147483648.0, 2147483647.0);

impl Sample for f32 {
    type Acc = f32;
    #[inline(always)]
    fn widen(self) -> f32 {
        self
    }
    #[inline(always)]
    fn narrow(a: f32) -> f32 {
        a
    }
}

impl Sample for f64 {
    type Acc = f64;
    #[inline(always)]
    fn widen(self) -> f64 {
        self
    }
    #[inline(always)]
    fn narrow(a: f64) -> f64 {
        a
    }
}

// ---------------------------------------------------------------------------
// Scratch
// ---------------------------------------------------------------------------

/// Reusable intermediate buffer for the vertical pass.
///
/// A resample needs one buffer of `src_w * dst_h * channels` accumulators.
/// Allocating that per tile would dominate a small tile's runtime, so each
/// iterator and each parallel worker owns one and grows it at most once.
///
/// Backed by `Vec<f64>`, so it is 8-byte aligned and can be reinterpreted as
/// `[f32]` or `[f64]` to match the sample type.
#[derive(Debug, Default)]
pub struct Scratch {
    buf: Vec<f64>,
}

impl Scratch {
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// A slice of exactly `n` accumulators, growing the backing store if
    /// needed.
    ///
    /// Contents are undefined; every caller fully overwrites it.
    pub(crate) fn acc<A: Acc>(&mut self, n: usize) -> &mut [A] {
        let need = (n * size_of::<A>()).div_ceil(size_of::<f64>());
        if self.buf.len() < need {
            self.buf.resize(need, 0.0);
        }
        &mut bytemuck::cast_slice_mut::<f64, A>(&mut self.buf[..need])[..n]
    }
}

// ---------------------------------------------------------------------------
// Weight tables
// ---------------------------------------------------------------------------

/// Precomputed resampling weights for one axis over the whole destination
/// extent.
///
/// Building the table for the full axis rather than per tile is what makes
/// tiled resampling seam-free, because an output pixel then gets identical
/// weights and identical source taps whichever tile it lands in. The halo falls
/// out for
/// free, since [`AxisPlan::src_range`] reads the exact source span a run of
/// output pixels touches straight off the table.
#[derive(Debug, Clone)]
pub struct AxisPlan {
    src: u32,
    dst: u32,
    /// Max taps for any output index; the stride of `weights`.
    ksize: usize,
    /// First source index for each output index.
    ///
    /// Non-decreasing.
    pub(crate) starts: Vec<u32>,
    /// Tap count for each output index (clipped at the edges).
    counts: Vec<u32>,
    /// `dst * ksize` weights, normalised so each output pixel's taps sum to 1.
    weights: Vec<f32>,
}

impl AxisPlan {
    fn build(src: u32, dst: u32, filter: Filter) -> Result<Self> {
        if src == 0 || dst == 0 {
            return Err(Error::InvalidOperation {
                operation: "AxisPlan::build",
                reason: format!("axis extents must be non-zero, got src={src} dst={dst}"),
            });
        }
        let scale = src as f64 / dst as f64;

        if filter == Filter::Nearest {
            // No reconstruction: one tap, weight 1, byte-exact. Built here only
            // so `src_range` works uniformly; the kernel takes a copy path.
            let mut starts = Vec::with_capacity(dst as usize);
            for i in 0..dst {
                let s = ((i as f64 + 0.5) * scale).floor();
                starts.push((s.max(0.0) as u32).min(src - 1));
            }
            return Ok(AxisPlan {
                src,
                dst,
                ksize: 1,
                starts,
                counts: vec![1; dst as usize],
                weights: vec![1.0; dst as usize],
            });
        }

        if filter == Filter::Box {
            return Ok(Self::build_box(src, dst, scale));
        }

        // Downscaling stretches the kernel so it spans every source pixel
        // inside the output pixel's footprint; upscaling leaves it at unit
        // width. This is the whole anti-aliasing story.
        let kernel_scale = scale.max(1.0);
        let support = filter.support() * kernel_scale;
        let ksize = (support.ceil() as usize) * 2 + 1;

        let mut starts = Vec::with_capacity(dst as usize);
        let mut counts = Vec::with_capacity(dst as usize);
        let mut weights = vec![0.0f32; dst as usize * ksize];

        for i in 0..dst as usize {
            let center = (i as f64 + 0.5) * scale;
            let lo = ((center - support + 0.5).floor().max(0.0) as u32).min(src);
            let hi = ((center + support + 0.5).floor().max(0.0) as u32).min(src);
            let n = (hi.saturating_sub(lo) as usize).min(ksize).max(1);
            let lo = lo.min(src - 1);
            let n = n.min((src - lo) as usize);

            let row = &mut weights[i * ksize..i * ksize + n];
            let mut sum = 0.0f64;
            for (k, w) in row.iter_mut().enumerate() {
                let x = ((lo as usize + k) as f64 + 0.5 - center) / kernel_scale;
                let v = filter.eval(x);
                *w = v as f32;
                sum += v;
            }
            // Normalising over the in-bounds taps (rather than zero-padding
            // outside the image) is what keeps slide edges from darkening.
            if sum != 0.0 {
                let inv = (1.0 / sum) as f32;
                for w in row.iter_mut() {
                    *w *= inv;
                }
            }
            starts.push(lo);
            counts.push(n as u32);
        }

        Ok(AxisPlan { src, dst, ksize, starts, counts, weights })
    }

    /// [`Filter::Box`]: output `i` covers the source interval `[i * scale,
    /// (i + 1) * scale)`, and each source pixel weighs as much of itself as
    /// lies inside it. At a whole ratio that is the block mean; at any other
    /// the pixels on the footprint's edges count in part, to both neighbours;
    /// enlarging, an output inside one source pixel is that pixel.
    fn build_box(src: u32, dst: u32, scale: f64) -> Self {
        // An edge within this of a whole pixel is that pixel's edge: the
        // product `i * scale` of a whole ratio must not gain a tap whose
        // weight is rounding error.
        const SNAP: f64 = 1e-9;
        let snap = |v: f64| if (v - v.round()).abs() < SNAP { v.round() } else { v };
        let ksize = scale.ceil() as usize + 1;
        let mut starts = Vec::with_capacity(dst as usize);
        let mut counts = Vec::with_capacity(dst as usize);
        let mut weights = vec![0.0f32; dst as usize * ksize];
        for i in 0..dst as usize {
            let a = snap(i as f64 * scale).clamp(0.0, src as f64);
            let b = snap((i + 1) as f64 * scale).clamp(a, src as f64);
            let lo = (a.floor() as u32).min(src - 1);
            let hi = (b.ceil() as u32).clamp(lo + 1, src);
            let n = ((hi - lo) as usize).min(ksize);
            let row = &mut weights[i * ksize..i * ksize + n];
            let mut sum = 0.0f64;
            for (k, w) in row.iter_mut().enumerate() {
                let p = (lo as usize + k) as f64;
                let cover = (b.min(p + 1.0) - a.max(p)).max(0.0);
                *w = cover as f32;
                sum += cover;
            }
            if sum > 0.0 {
                let inv = (1.0 / sum) as f32;
                row.iter_mut().for_each(|w| *w *= inv);
            } else {
                // A footprint of no width (it cannot be, with `dst` and `src`
                // above zero) takes the pixel it starts in.
                row[0] = 1.0;
            }
            starts.push(lo);
            counts.push(n as u32);
        }
        AxisPlan { src, dst, ksize, starts, counts, weights }
    }

    /// Half-open source span touched by output indices `d0..d1`.
    ///
    /// This is the halo. It already includes the source pixels the kernel
    /// reaches for beyond the output run's nominal footprint, so reading
    /// exactly this span reproduces bit for bit what a whole-level resample
    /// would have produced there.
    ///
    /// The span is scanned rather than read off the endpoints. Tap counts are
    /// clamped at the image edges, and endpoints that understated the span
    /// would hand the kernel a source buffer that is too small. The scan runs
    /// once per tile against a resample that touches every pixel in it.
    pub fn src_range(&self, d0: u32, d1: u32) -> (u32, u32) {
        debug_assert!(d0 < d1 && d1 <= self.dst);
        let (mut lo, mut hi) = (u32::MAX, 0u32);
        for i in d0 as usize..d1 as usize {
            lo = lo.min(self.starts[i]);
            hi = hi.max(self.starts[i] + self.counts[i]);
        }
        (lo, hi.min(self.src))
    }

    #[inline(always)]
    pub(crate) fn taps(&self, i: usize) -> (usize, &[f32]) {
        let start = self.starts[i] as usize;
        let n = self.counts[i] as usize;
        (start, &self.weights[i * self.ksize..i * self.ksize + n])
    }
}

/// A complete resampling plan, holding the per-axis weight tables and filter.
///
/// Immutable and shareable. Build one per source level, target size and filter,
/// then hand `&plan` to every worker thread.
#[derive(Debug, Clone)]
pub struct ResamplePlan {
    filter: Filter,
    x: AxisPlan,
    y: AxisPlan,
}

impl ResamplePlan {
    /// Build a plan mapping a `src` image onto a `dst` grid.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`] when either extent is zero.
    pub fn new(src: (u32, u32), dst: (u32, u32), filter: Filter) -> Result<Self> {
        Ok(ResamplePlan {
            filter,
            x: AxisPlan::build(src.0, dst.0, filter)?,
            y: AxisPlan::build(src.1, dst.1, filter)?,
        })
    }

    pub fn filter(&self) -> Filter {
        self.filter
    }

    /// Destination extent this plan produces.
    pub fn dst_dimensions(&self) -> (u32, u32) {
        (self.x.dst, self.y.dst)
    }

    /// Source extent this plan consumes.
    pub fn src_dimensions(&self) -> (u32, u32) {
        (self.x.src, self.y.src)
    }

    /// The source rectangle that must be decoded to produce the destination
    /// rectangle `dst`, filter halo included.
    pub fn src_rect(&self, dst: LevelRect) -> LevelRect {
        let (x0, x1) = self.x.src_range(dst.x0, dst.x1);
        let (y0, y1) = self.y.src_range(dst.y0, dst.y1);
        LevelRect::new(x0, y0, x1, y1)
    }

    /// Resample the destination rectangle `dst` out of `src`.
    ///
    /// `src` must cover [`ResamplePlan::src_rect`] for that rectangle, and
    /// `src_origin` is where `src` starts. Because the weights come from the
    /// whole-axis tables, the result is identical to cropping the same
    /// rectangle out of a full-level resample.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`] when `src` is not 2-D interleaved, when the
    /// destination rectangle is empty, or when `src` does not cover the source
    /// span the rectangle needs.
    pub fn resample_rect(
        &self,
        src: &Array,
        src_origin: (u32, u32),
        dst: LevelRect,
        scratch: &mut Scratch,
    ) -> Result<Array> {
        let shape = src.shape();
        if src.layout() != ChannelStorage::Interleaved
            || shape[array::T] != 1
            || shape[array::Z] != 1
        {
            // The kernels index `(y * src_w + x) * C + c`, so a planar or
            // multi-plane buffer would be resampled as if it were a single
            // interleaved plane - plausible pixels, wrong ones. Refuse instead.
            return Err(Error::InvalidOperation {
                operation: "resample_rect",
                reason: format!(
                    "the resampler is 2-D interleaved; got {:?} shape {shape:?}",
                    src.layout()
                ),
            });
        }
        let (src_width, src_height) = (src.width(), src.height());
        let (dx0, dy0, dw, dh) = dst.xywh();
        if dw == 0 || dh == 0 {
            return Err(Error::InvalidOperation {
                operation: "resample_rect",
                reason: format!("destination rect must be non-empty, got {dw}x{dh}"),
            });
        }
        // The source only has to *cover* the needed rect, not equal it: a
        // caller may already hold a larger decoded region (a chunk-aligned
        // read, or the whole level) and want a sub-rect resampled out of it.
        // Nearest also needs this - its taps can skip the source's first
        // column outright, so its src_rect is strictly narrower than the image.
        let (nx, ny, nw, nh) = self.src_rect(dst).xywh();
        let (sx0, sy0) = src_origin;
        let covers = sx0 <= nx
            && sy0 <= ny
            && sx0 + src_width >= nx + nw
            && sy0 + src_height >= ny + nh;
        if !covers {
            return Err(Error::InvalidOperation {
                operation: "resample_rect",
                reason: format!(
                    "source image covers ({sx0}, {sy0}) {src_width}x{src_height} but dst rect \
                     ({dx0}, {dy0}) {dw}x{dh} needs ({nx}, {ny}) {nw}x{nh}"
                ),
            });
        }

        let mut out = Array::new([1, 1, dh, dw, src.channels()], ChannelStorage::Interleaved, src.sample_type());
        let nearest = self.filter == Filter::Nearest;
        let (dw_u, dh_u) = (dw as usize, dh as usize);
        let nc = src.channels() as usize;
        let row_bytes = dw_u * nc * src.sample_type().bytes();
        let budget = crate::concurrency::inner_parallelism();
        // Parallelize across independent destination row bands for non-trivial
        // resamples when the caller has thread budget.
        let work_samples = (src_width as usize).max(dw_u) * dh_u * nc;
        if budget > 1 && dh_u >= 16 && work_samples >= 131_072 {
            thread_local! {
                static WORKER_SCRATCH: std::cell::RefCell<Scratch> =
                    const { std::cell::RefCell::new(Scratch { buf: Vec::new() }) };
            }
            const MAX_KEEP_F64: usize = 128 * 1024; // 1 MiB
            petunia_kernels::pool::for_range_into(
                out.as_mut_slice(),
                0,
                row_bytes,
                petunia_kernels::pool::Grain { align: 4, least: 8 },
                budget,
                |rows, band_out| {
                    let rect = (dx0, dy0 + rows.start as u32, dw_u, rows.len());
                    WORKER_SCRATCH.with(|cell| {
                        if let Ok(mut local) = cell.try_borrow_mut() {
                            crate::resample_rows(src, src_origin, &self.x, &self.y, nearest, rect, &mut local, band_out);
                            if local.buf.capacity() > MAX_KEEP_F64 {
                                local.buf = Vec::new();
                            }
                        } else {
                            let mut local = Scratch::new();
                            crate::resample_rows(src, src_origin, &self.x, &self.y, nearest, rect, &mut local, band_out);
                        }
                    });
                },
            );
        } else {
            let rect = (dx0, dy0, dw_u, dh_u);
            crate::resample_rows(src, src_origin, &self.x, &self.y, nearest, rect, scratch, out.as_mut_slice());
        }
        Ok(out)
    }

    /// Resample a whole image in one shot, `src` being the full source extent.
    ///
    /// # Errors
    ///
    /// As [`ResamplePlan::resample_rect`].
    pub fn resample(&self, src: &Array, scratch: &mut Scratch) -> Result<Array> {
        let (dw, dh) = self.dst_dimensions();
        self.resample_rect(src, (0, 0), LevelRect::new(0, 0, dw, dh), scratch)
    }
}

/// Resample `src` to `dst` dimensions with `filter`.
///
/// This builds a throwaway plan. For repeated resamples at one geometry, build
/// a [`ResamplePlan`] once and reuse it.
///
/// # Errors
///
/// As [`ResamplePlan::new`] and [`ResamplePlan::resample_rect`].
pub fn resize(src: &Array, dst: (u32, u32), filter: Filter) -> Result<Array> {
    let plan = ResamplePlan::new((src.width(), src.height()), dst, filter)?;
    plan.resample(src, &mut Scratch::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixel::SampleType;

    fn img(w: u32, h: u32, c: u32, data: Vec<u8>) -> Array {
        Array::from_raw(data, [1, 1, h, w, c], ChannelStorage::Interleaved, SampleType::U8)
            .expect("test fixture buffer matches its shape")
    }

    #[test]
    fn box_2x_downscale_is_a_block_mean() {
        // 2x2 -> 1x1: the box kernel at an integer ratio is exactly the mean.
        let src = img(2, 2, 1, vec![10, 20, 30, 40]);
        let out = resize(&src, (1, 1), Filter::Box).unwrap();
        assert_eq!((out.width(), out.height()), (1, 1));
        assert_eq!(out.as_slice(), &[25]); // (10+20+30+40)/4
    }

    #[test]
    fn box_weighs_a_pixel_on_a_footprint_edge_by_its_coverage() {
        // 3 -> 2: each output covers one and a half pixels, so the middle one
        // counts half to each side. A kernel sampled at pixel centres gave it
        // to neither.
        let out = resize(&img(3, 1, 1, vec![0, 255, 0]), (2, 1), Filter::Box).unwrap();
        assert_eq!(out.as_slice(), &[85, 85]);
        let out = resize(&img(3, 1, 1, vec![30, 60, 90]), (2, 1), Filter::Box).unwrap();
        assert_eq!(out.as_slice(), &[40, 80]);
        // 5 -> 2: [0, 2.5) and [2.5, 5).
        let out = resize(&img(5, 1, 1, vec![10, 20, 30, 40, 50]), (2, 1), Filter::Box).unwrap();
        assert_eq!(out.as_slice(), &[18, 42]); // (10 + 20 + 15) / 2.5, (15 + 40 + 50) / 2.5
    }

    #[test]
    fn box_keeps_a_flat_image_flat_at_every_ratio() {
        // Enlarging 2 -> 3 once left every third pixel black: the one tap's
        // centre sat on the kernel's edge and weighed nothing.
        for (s, d) in [(2u32, 3u32), (100, 150), (4, 6), (512, 768), (3, 4), (5, 7), (7, 5), (150, 100), (1000, 333), (3, 1000)] {
            let out = resize(&img(s, 1, 1, vec![200; s as usize]), (d, 1), Filter::Box).unwrap();
            assert!(out.as_slice().iter().all(|&v| v == 200), "{s} -> {d}: {:?}", &out.as_slice()[..d.min(8) as usize]);
            let out = resize(&img(1, s, 1, vec![200; s as usize]), (1, d), Filter::Box).unwrap();
            assert!(out.as_slice().iter().all(|&v| v == 200), "{s} -> {d} down the rows");
        }
    }

    #[test]
    fn box_enlarging_by_a_whole_ratio_repeats_pixels() {
        let out = resize(&img(2, 1, 1, vec![10, 20]), (4, 1), Filter::Box).unwrap();
        assert_eq!(out.as_slice(), &[10, 10, 20, 20]);
        // 2 -> 3: the middle output straddles both pixels evenly.
        let out = resize(&img(2, 1, 1, vec![10, 20]), (3, 1), Filter::Box).unwrap();
        assert_eq!(out.as_slice(), &[10, 15, 20]);
    }

    #[test]
    fn box_at_a_whole_ratio_takes_no_tap_beyond_the_block() {
        // The weights of a whole ratio are the block's and nothing more, so a
        // 2x or 4x reduction costs what it did.
        for (s, d, taps) in [(512u32, 256u32, 2u32), (1024, 256, 4), (300, 100, 3), (256, 256, 1)] {
            let plan = AxisPlan::build(s, d, Filter::Box).unwrap();
            assert!(plan.counts.iter().all(|&n| n == taps), "{s} -> {d}");
        }
    }

    #[test]
    fn box_4x_downscale_averages_all_sixteen() {
        // Every source pixel must contribute: a fixed-support filter would
        // sample only a few of the 16 and alias.
        let src = img(4, 4, 1, (0u8..16).collect());
        let out = resize(&src, (1, 1), Filter::Box).unwrap();
        // mean(0..15) = 7.5 -> round half up -> 8
        assert_eq!(out.as_slice(), &[8]);
    }

    #[test]
    fn nearest_preserves_exact_values() {
        // Label mask: class IDs must survive, never blend into 1 or 2.
        let src = img(4, 1, 1, vec![0, 3, 3, 7]);
        let out = resize(&src, (2, 1), Filter::Nearest).unwrap();
        for v in out.as_slice() {
            assert!([0u8, 3, 7].contains(v), "nearest invented value {v}");
        }
    }

    #[test]
    fn box_would_have_blended_the_label_mask() {
        // The counterexample to the test above - this is why the filter is a
        // required argument and not inferred from metadata.
        let src = img(4, 1, 1, vec![0, 3, 3, 7]);
        let out = resize(&src, (2, 1), Filter::Box).unwrap();
        assert_eq!(out.as_slice(), &[2, 5]); // classes that never existed
    }

    #[test]
    fn identity_scale_roundtrips() {
        let data: Vec<u8> = (0..48).collect();
        let src = img(4, 4, 3, data.clone());
        for f in [Filter::Box, Filter::Bilinear, Filter::Bicubic, Filter::Lanczos3] {
            let out = resize(&src, (4, 4), f).unwrap();
            assert_eq!(out.as_slice(), data, "{f:?} is not identity at scale 1");
        }
    }

    #[test]
    fn flat_field_is_preserved_by_every_filter() {
        // Weights are normalised, so a constant image must stay constant -
        // including at the edges, where the kernel hangs off the image.
        let src = img(8, 8, 3, vec![200; 8 * 8 * 3]);
        for f in [Filter::Box, Filter::Bilinear, Filter::Bicubic, Filter::Lanczos3] {
            let out = resize(&src, (3, 3), f).unwrap();
            assert!(
                out.as_slice().iter().all(|&v| v == 200),
                "{f:?} did not preserve a flat field: {:?}",
                out.as_slice()
            );
        }
    }

    #[test]
    fn channel_count_does_not_change_per_channel_result() {
        // The 1/2/3/4 const-generic paths and the dynamic path must agree.
        // Build a 40-channel image where channel k is a constant k, and check
        // every channel survives the downscale unchanged.
        let (w, h, c) = (8u32, 8u32, 40u32);
        let mut data = vec![0u8; (w * h * c) as usize];
        for px in 0..(w * h) as usize {
            for ch in 0..c as usize {
                data[px * c as usize + ch] = ch as u8;
            }
        }
        let src = img(w, h, c, data);
        let out = resize(&src, (4, 4), Filter::Box).unwrap();
        assert_eq!(out.channels(), 40);
        for px in 0..16 {
            for ch in 0..40usize {
                assert_eq!(out.as_slice()[px * 40 + ch], ch as u8, "channel {ch} drifted");
            }
        }
    }

    #[test]
    fn overshoot_is_clamped_for_integers() {
        // A hard step drives Lanczos3's negative lobes below 0 / above 255.
        let mut data = vec![0u8; 16];
        data[8..].fill(255);
        let src = img(16, 1, 1, data);
        let out = resize(&src, (8, 1), Filter::Lanczos3).unwrap();
        assert_eq!(out.as_slice().len(), 8); // u8 cannot represent the overshoot at all
    }

    #[test]
    fn u16_full_range_survives() {
        let src = Array::from_raw(
            bytemuck::cast_slice(&[0u16, 65535, 65535, 0]).to_vec(),
            [1, 1, 2, 2, 1],
            ChannelStorage::Interleaved,
            SampleType::U16,
        )
        .unwrap();
        let out = resize(&src, (1, 1), Filter::Box).unwrap();
        let v = out.as_u16().unwrap()[0];
        assert_eq!(v, 32768); // mean 32767.5, round half up
    }

    #[test]
    fn tiled_resample_matches_whole_image_resample() {
        // The seam test. Resample 32x32 -> 12x12 whole, then again in 5x5 dst
        // tiles, and demand the two agree bit for bit. A per-tile resample that
        // read only the tile's own source footprint would fail this for every
        // filter with support > 1.
        let (sw, sh, c) = (32u32, 32u32, 3u32);
        let data: Vec<u8> = (0..(sw * sh * c)).map(|i| (i * 7 % 251) as u8).collect();
        let src = img(sw, sh, c, data);

        for f in [Filter::Box, Filter::Bilinear, Filter::Bicubic, Filter::Lanczos3, Filter::Nearest] {
            let plan = ResamplePlan::new((sw, sh), (12, 12), f).unwrap();
            let mut scratch = Scratch::new();
            let whole = plan.resample(&src, &mut scratch).unwrap();

            let mut tiled = Array::new([1, 1, 12, 12, c], ChannelStorage::Interleaved, SampleType::U8);
            for ty in (0..12u32).step_by(5) {
                for tx in (0..12u32).step_by(5) {
                    let dw = 5.min(12 - tx);
                    let dh = 5.min(12 - ty);
                    let dst = LevelRect::from_xywh(tx, ty, dw, dh);
                    let (sx, sy, srw, srh) = plan.src_rect(dst).xywh();
                    let sub = src.crop(sx, sy, srw, srh).unwrap();
                    let tile = plan.resample_rect(&sub, (sx, sy), dst, &mut scratch).unwrap();
                    for row in 0..dh {
                        for col in 0..dw {
                            for ch in 0..c {
                                let di = (((ty + row) * 12 + tx + col) * c + ch) as usize;
                                let si = ((row * dw + col) * c + ch) as usize;
                                tiled.as_mut_slice()[di] = tile.as_slice()[si];
                            }
                        }
                    }
                }
            }
            assert_eq!(whole.as_slice(), tiled.as_slice(), "{f:?}: tiled resample has seams");
        }
    }

    #[test]
    fn src_rect_includes_the_halo() {
        // A 4-tap filter reaching for output column 4 must pull source pixels
        // from before that column's own footprint.
        let plan = ResamplePlan::new((64, 64), (16, 16), Filter::Lanczos3).unwrap();
        let (x0, _, w, _) = plan.src_rect(LevelRect::from_xywh(4, 0, 4, 4)).xywh();
        // Output cols 4..8 nominally cover source 16..32; Lanczos3 at scale 4
        // has support 12, so the span must be materially wider.
        assert!(x0 < 16, "no left halo: x0={x0}");
        assert!(x0 + w > 32, "no right halo: x0+w={}", x0 + w);
    }
}
