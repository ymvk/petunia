// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The one pixel buffer petunia returns.
//!
//! [`Array`] keeps dimensionality and channel layout independent. `shape` is
//! always the logical extent `[T, Z, Y, X, C]`, and [`ChannelStorage`] says how
//! those axes sit in memory. Any combination is expressible, including an
//! interleaved multi-Z stack.
//!
//! Layout is something a caller asks for rather than something a return type
//! dictates, because fixing one layout would force a transpose on half the
//! backends. Interleaved is native to the JPEG-family backends and is what a
//! 2-D array or an RGBA blit wants. Planar is native to the zarr family, where
//! a decoded region goes straight to the chunk encoder. [`ChannelStorage`] on a
//! level says which request is free.
//!
//! # Memory order
//!
//! | Layout | Order | Offset of `(t, z, y, x, c)` |
//! |---|---|---|
//! | [`ChannelStorage::Interleaved`] | `T Z Y X C` | `((((t*Z + z)*Y + y)*X + x)*C + c)*bps` |
//! | [`ChannelStorage::Planar`] | `T C Z Y X` | `((((t*C + c)*Z + z)*Y + y)*X + x)*bps` |
//!
//! Planar order is the OME-NGFF axis order, which makes the zarr writer a
//! byte-for-byte pass-through.

use crate::concurrency::inner_parallelism;
use crate::pixel::{ChannelStorage, SampleType};
use crate::{Error, Result};

/// Axis positions within [`Array::shape`], which is the logical extent; the
/// layout decides the order those axes appear in memory.
pub const T: usize = 0;
pub const Z: usize = 1;
pub const Y: usize = 2;
pub const X: usize = 3;
pub const C: usize = 4;

/// An N-D pixel buffer with an explicit channel layout.
///
/// `shape` is always `[T, Z, Y, X, C]` regardless of layout. The axes mean the
/// same thing either way, only their memory order differs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Array {
    data: Vec<u8>,
    shape: [u32; 5],
    layout: ChannelStorage,
    sample_type: SampleType,
}

impl Array {
    /// Element count, as `usize`, without overflowing on a pathological shape.
    fn elements(shape: [u32; 5]) -> usize {
        shape.iter().fold(1usize, |acc, &n| acc.saturating_mul(n as usize))
    }

    /// A zero-filled buffer.
    pub fn new(shape: [u32; 5], layout: ChannelStorage, sample_type: SampleType) -> Self {
        let n = Self::elements(shape).saturating_mul(sample_type.bytes());
        Array { data: zeroed(n), shape, layout, sample_type }
    }

    /// Wrap an existing buffer.
    ///
    /// The length check is unconditional rather than a `debug_assert`, because
    /// a buffer whose strides do not match its bytes returns wrong pixels
    /// silently and forever.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`] when `data` is not exactly the byte length
    /// `shape` and `sample_type` imply.
    pub fn from_raw(
        data: Vec<u8>,
        shape: [u32; 5],
        layout: ChannelStorage,
        sample_type: SampleType,
    ) -> Result<Self> {
        // Saturating: a shape past what memory addresses matches no buffer.
        let expected = Self::elements(shape).saturating_mul(sample_type.bytes());
        if data.len() != expected {
            return Err(Error::InvalidOperation {
                operation: "Array::from_raw",
                reason: format!(
                    "buffer is {} bytes but shape {shape:?} of {} needs {expected}",
                    data.len(),
                    sample_type.name()
                ),
            });
        }
        Ok(Array { data, shape, layout, sample_type })
    }

    pub fn shape(&self) -> [u32; 5] {
        self.shape
    }
    pub fn layout(&self) -> ChannelStorage {
        self.layout
    }
    pub fn sample_type(&self) -> SampleType {
        self.sample_type
    }
    pub fn t(&self) -> u32 {
        self.shape[T]
    }
    pub fn z(&self) -> u32 {
        self.shape[Z]
    }
    pub fn height(&self) -> u32 {
        self.shape[Y]
    }
    pub fn width(&self) -> u32 {
        self.shape[X]
    }
    pub fn channels(&self) -> u32 {
        self.shape[C]
    }
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// Take the bytes, moving them.
    ///
    /// This must never copy. Bindings hand the `Vec` straight to their own
    /// array type on the hottest read path in the library.
    pub fn into_vec(self) -> Vec<u8> {
        self.data
    }

    /// Byte offset of one sample.
    pub fn offset(&self, t: u32, z: u32, y: u32, x: u32, c: u32) -> usize {
        let (zz, yy, xx, cc) = (
            self.shape[Z] as usize,
            self.shape[Y] as usize,
            self.shape[X] as usize,
            self.shape[C] as usize,
        );
        let (t, z, y, x, c) = (t as usize, z as usize, y as usize, x as usize, c as usize);
        let idx = match self.layout {
            ChannelStorage::Interleaved => ((((t * zz + z) * yy + y) * xx + x) * cc) + c,
            ChannelStorage::Planar => (((t * cc + c) * zz + z) * yy + y) * xx + x,
        };
        idx * self.sample_type.bytes()
    }

    /// Borrow as a 2-D height-width-channel buffer.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`] unless the array is interleaved with
    /// `T == 1` and `Z == 1`, the shape a 2-D array or an RGBA blit expects.
    pub fn as_hwc(&self) -> Result<&[u8]> {
        if self.layout != ChannelStorage::Interleaved || self.shape[T] != 1 || self.shape[Z] != 1
        {
            return Err(Error::InvalidOperation {
                operation: "Array::as_hwc",
                reason: format!(
                    "needs interleaved with T==1, Z==1; got {:?} shape {:?}",
                    self.layout, self.shape
                ),
            });
        }
        Ok(&self.data)
    }

    /// Convert to `want`, or return `self` unchanged when it already matches.
    ///
    /// The transpose permutes whole samples, so only a sample's width matters
    /// and not its numeric meaning. With `C == 1` the two layouts are the same
    /// bytes, which is the common fluorescence case, and the call does not
    /// copy. Each `(t, z)` plane group moves in one pass, its rows shared out
    /// across the thread budget.
    pub fn to_layout(self, want: ChannelStorage) -> Array {
        if self.layout == want || self.shape[C] <= 1 || self.data.is_empty() {
            return Array { layout: want, ..self };
        }
        let (tt, zz, cc) = (self.shape[T] as usize, self.shape[Z] as usize, self.shape[C] as usize);
        let row = self.shape[X] as usize;
        // For a fixed `t`, `(z, y, x)` are in the same contiguous order in both
        // `Interleaved` (T Z Y X C) and `Planar` (T C Z Y X), so all Z planes of
        // one `t` transpose together as a single `(Z * Y) x X` plane group.
        let plane_z = zz * self.shape[Y] as usize * row;
        let frame = plane_z * cc;
        let mut out = zeroed(self.data.len());
        macro_rules! permute {
            ($ty:ty) => {{
                let src: &[$ty] = samples(&self.data);
                let dst: &mut [$ty] = samples_mut(&mut out);
                transpose::convert::<$ty>(src, dst, tt, frame, plane_z, cc, row, want);
            }};
        }
        match self.sample_type.bytes() {
            1 => permute!(u8),
            2 => permute!(u16),
            4 => permute!(u32),
            8 => permute!(u64),
            other => unreachable!("sample width {other} bytes"),
        }
        Array { data: out, shape: self.shape, layout: want, sample_type: self.sample_type }
    }

    /// Keep channels `c0..c1`, leaving every other axis and the layout alone.
    ///
    /// A backend that decodes a whole storage group, such as a chunky RGB tile,
    /// and owes the caller one channel slices it here. The full range is the
    /// identity and moves rather than copies, which is the common case.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`] when the range is inverted or reaches past
    /// the channel axis.
    pub fn select_channels(self, c0: u32, c1: u32) -> Result<Array> {
        let total = self.shape[C];
        if c0 > c1 || c1 > total {
            return Err(Error::InvalidOperation {
                operation: "Array::select_channels",
                reason: format!("channel range {c0}..{c1} is outside 0..{total}"),
            });
        }
        if c0 == 0 && c1 == total {
            return Ok(self);
        }
        let bps = self.sample_type.bytes();
        let n_out = (c1 - c0) as usize;
        let cc = total as usize;
        let mut shape = self.shape;
        shape[C] = c1 - c0;
        let mut out = vec![0u8; Self::elements(shape) * bps];

        match self.layout {
            // C is an outer axis, so the selected channels of each `t` are one
            // contiguous slab, a memcpy, not a gather.
            ChannelStorage::Planar => {
                let slab = (self.shape[Z] as usize)
                    * (self.shape[Y] as usize)
                    * (self.shape[X] as usize)
                    * bps;
                let run = n_out * slab;
                for t in 0..self.shape[T] as usize {
                    let src = (t * cc + c0 as usize) * slab;
                    let dst = t * run;
                    out[dst..dst + run].copy_from_slice(&self.data[src..src + run]);
                }
            }
            // C is innermost: a strided gather over every pixel. Whole samples
            // move, so only the sample's width matters. One body, four widths.
            ChannelStorage::Interleaved => {
                macro_rules! gather {
                    ($ty:ty) => {{
                        let s: &[$ty] = samples(&self.data);
                        let d: &mut [$ty] = samples_mut(&mut out);
                        let c0 = c0 as usize;
                        if n_out == 1 {
                            // One channel out of a chunky pixel: a pure strided
                            // load with no per-pixel sub-slice to bound-check.
                            for (px, o) in d.iter_mut().enumerate() {
                                *o = s[px * cc + c0];
                            }
                        } else {
                            for (px, pixel) in d.chunks_exact_mut(n_out).enumerate() {
                                let base = px * cc + c0;
                                pixel.copy_from_slice(&s[base..base + n_out]);
                            }
                        }
                    }};
                }
                match bps {
                    1 => gather!(u8),
                    2 => gather!(u16),
                    4 => gather!(u32),
                    8 => gather!(u64),
                    other => unreachable!("sample width {other} bytes"),
                }
            }
        }
        Array::from_raw(out, shape, self.layout, self.sample_type)
    }

    /// Copy the sub-rectangle `(x0, y0, width, height)` out of every plane.
    ///
    /// The `T`, `Z` and `C` axes are untouched and the layout is preserved.
    /// Used where a backend decodes a whole stored unit, such as a padded edge
    /// tile, and owes the caller a sub-rectangle of it.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`] when the rectangle leaves the array.
    pub fn crop(&self, x0: u32, y0: u32, width: u32, height: u32) -> Result<Array> {
        let (w, h) = (self.shape[X], self.shape[Y]);
        let in_x = x0.checked_add(width).is_some_and(|x1| x1 <= w);
        let in_y = y0.checked_add(height).is_some_and(|y1| y1 <= h);
        if !in_x || !in_y {
            return Err(Error::InvalidOperation {
                operation: "Array::crop",
                reason: format!(
                    "({x0}, {y0}) {width}x{height} does not fit inside {w}x{h}"
                ),
            });
        }
        if x0 == 0 && y0 == 0 && width == w && height == h {
            return Ok(self.clone());
        }
        let bps = self.sample_type.bytes();
        let mut shape = self.shape;
        shape[Y] = height;
        shape[X] = width;
        let mut out = zeroed(Self::elements(shape) * bps);

        // A row is contiguous in both layouts; what differs is how many bytes
        // one x step costs, and how many `Y*X` planes sit above the rectangle.
        let (elem, planes) = match self.layout {
            ChannelStorage::Interleaved => (
                self.shape[C] as usize * bps,
                self.shape[T] as usize * self.shape[Z] as usize,
            ),
            ChannelStorage::Planar => (
                bps,
                self.shape[T] as usize * self.shape[C] as usize * self.shape[Z] as usize,
            ),
        };
        let src_stride = w as usize * elem;
        let dst_stride = width as usize * elem;
        let x_off = x0 as usize * elem;
        if x0 == 0 && width == w {
            let plane_bytes = height as usize * dst_stride;
            let y_off = y0 as usize * src_stride;
            for p in 0..planes {
                let s = p * h as usize * src_stride + y_off;
                let d = p * plane_bytes;
                out[d..d + plane_bytes].copy_from_slice(&self.data[s..s + plane_bytes]);
            }
        } else {
            for p in 0..planes {
                let src_plane = p * h as usize * src_stride;
                let dst_plane = p * height as usize * dst_stride;
                for row in 0..height as usize {
                    let s = src_plane + (y0 as usize + row) * src_stride + x_off;
                    let d = dst_plane + row * dst_stride;
                    out[d..d + dst_stride].copy_from_slice(&self.data[s..s + dst_stride]);
                }
            }
        }
        Array::from_raw(out, shape, self.layout, self.sample_type)
    }
}

// ---------------------------------------------------------------------------
// Typed views
// ---------------------------------------------------------------------------

/// A buffer of `len` zeros for a read to fill. One the size of a whole level
/// asks the system for large pages, which makes filling it measurably faster
/// where the system grants them (see [`petunia_kernels::mem`]). The threads the
/// caller may use share the clearing of memory used before, one for each MiB.
/// A read that knows how many tiles it has uses [`zeroed_for`].
pub fn zeroed(len: usize) -> Vec<u8> {
    zeroed_for(len, len.div_ceil(1 << 20))
}

/// [`zeroed`] for a read of `units` tiles, or whatever else its threads take
/// one at a time.
///
/// As many threads clear the buffer as will have a tile to decode, and are
/// awake for it. One more would only slow the others down. A read of four large
/// tiles on eight threads took twice as long when all eight cleared its buffer
/// first.
///
/// ```
/// assert_eq!(petunia_core::array::zeroed_for(6, 4), [0; 6]);
/// ```
pub fn zeroed_for(len: usize, units: usize) -> Vec<u8> {
    petunia_kernels::mem::zeroed_on(len, inner_parallelism().min(units))
}

/// A buffer of `len` bytes that repeat `pixel`, for a read of `units` tiles
/// to paint over the background of a sparse level, as [`zeroed_for`] makes one
/// of zeros.
///
/// ```
/// assert_eq!(petunia_core::array::filled_for(7, &[1, 2, 3], 4), [1, 2, 3, 1, 2, 3, 1]);
/// ```
pub fn filled_for(len: usize, pixel: &[u8], units: usize) -> Vec<u8> {
    petunia_kernels::mem::filled_on(len, pixel, inner_parallelism().min(units))
}

/// Fill a caller's `out` with copies of `pixel`, as [`filled_for`] does a new
/// buffer.
///
/// ```
/// let mut out = [0u8; 8];
/// petunia_core::array::fill_for(&mut out, &[1, 2, 3], 4);
/// assert_eq!(out, [1, 2, 3, 1, 2, 3, 1, 2]);
/// ```
pub fn fill_for(out: &mut [u8], pixel: &[u8], units: usize) {
    petunia_kernels::mem::fill_on(out, pixel, inner_parallelism().min(units));
}

/// `bytes` as samples of `T`. A buffer that holds nothing is no samples: an
/// empty `Vec` points nowhere a wider sample is aligned at, which the cast
/// would refuse by panicking.
fn samples<T: bytemuck::Pod>(bytes: &[u8]) -> &[T] {
    if bytes.is_empty() { &[] } else { bytemuck::cast_slice(bytes) }
}

/// [`samples`], to write through.
fn samples_mut<T: bytemuck::Pod>(bytes: &mut [u8]) -> &mut [T] {
    if bytes.is_empty() { &mut [] } else { bytemuck::cast_slice_mut(bytes) }
}

/// Generate the `as_u8` and `as_u8_mut` style accessors.
///
/// Each checks the runtime `sample_type` before casting, so a caller cannot
/// reinterpret a `u16` buffer as `u8` and read half-samples. A `Vec<u8>` is not
/// guaranteed to be `u16`-aligned, so the cast refuses rather than producing an
/// unaligned reference.
macro_rules! typed_view {
    ($name:ident, $name_mut:ident, $variant:ident, $ty:ty) => {
        pub fn $name(&self) -> Result<&[$ty]> {
            if self.sample_type != SampleType::$variant {
                return Err(Error::InvalidOperation {
                    operation: concat!("Array::", stringify!($name)),
                    reason: format!(
                        "array is {} but {} was requested",
                        self.sample_type.name(),
                        SampleType::$variant.name()
                    ),
                });
            }
            Ok(samples::<$ty>(&self.data))
        }

        pub fn $name_mut(&mut self) -> Result<&mut [$ty]> {
            if self.sample_type != SampleType::$variant {
                return Err(Error::InvalidOperation {
                    operation: concat!("Array::", stringify!($name_mut)),
                    reason: format!(
                        "array is {} but {} was requested",
                        self.sample_type.name(),
                        SampleType::$variant.name()
                    ),
                });
            }
            Ok(samples_mut::<$ty>(&mut self.data))
        }
    };
}

impl Array {
    typed_view!(as_u8, as_u8_mut, U8, u8);
    typed_view!(as_u16, as_u16_mut, U16, u16);
    typed_view!(as_u32, as_u32_mut, U32, u32);
    typed_view!(as_i8, as_i8_mut, I8, i8);
    typed_view!(as_i16, as_i16_mut, I16, i16);
    typed_view!(as_i32, as_i32_mut, I32, i32);
    typed_view!(as_f32, as_f32_mut, F32, f32);
    typed_view!(as_f64, as_f64_mut, F64, f64);
}

/// Interleaved samples to one plane per channel and back, one pass over the
/// pixels, with the rows shared out across the thread budget. A row is the
/// least a thread takes, and the pool decides how many threads the rows are
/// worth.
///
/// Two, three and four channels move through fixed-size chunks, which the
/// compiler turns into vector loads and stores that interleave or
/// de-interleave in registers. Other counts walk the channels one sample at a
/// time.
mod transpose {
    use petunia_kernels::planar;
    use petunia_kernels::pool::{for_range_into, for_range_into_each, Grain};

    use crate::concurrency::inner_parallelism;
    use crate::pixel::ChannelStorage;

    /// The fewest bytes a transpose holds for it to go to more than the
    /// thread that asked for it.
    ///
    /// A transpose copies, and memory bounds a copy more than cores do. A
    /// read of 512 by 512 pixels in three channels, 0.8 MB to interleave, took
    /// 1.08 to 1.18 times as long with the transpose cut across eight threads
    /// on two server processors, and a walk of such tiles the same. A read of
    /// 1000 by 1000 pixels, 3 MB, took 0.85 times as long cut across four.
    /// Above the bar the pieces are rows, as small as the pool hands out.
    /// With pieces of a mebibyte or more that 3 MB read took 1.07 to 1.13
    /// times as long as it had in one band a thread.
    const MIN_SPLIT_BYTES: usize = 1 << 20;

    /// The threads a transpose of `bytes` bytes goes to.
    fn budget(bytes: usize) -> usize {
        if bytes < MIN_SPLIT_BYTES { 1 } else { inner_parallelism() }
    }

    pub trait Sample: Copy + Send + Sync {
        fn split_band(src: &[Self], planes: &mut [&mut [Self]]);
        fn merge_band(planes: &[&[Self]], dst: &mut [Self]);
    }

    impl Sample for u8 {
        fn split_band(src: &[u8], planes: &mut [&mut [u8]]) {
            match planes {
                [a, b] => planar::deinterleave_u8_2(src, a, b),
                [a, b, c] => planar::deinterleave_u8_3(src, a, b, c),
                [a, b, c, d] => planar::deinterleave_u8_4(src, a, b, c, d),
                planes => split_band_generic(src, planes),
            }
        }

        fn merge_band(planes: &[&[u8]], dst: &mut [u8]) {
            match planes {
                [a, b] => planar::interleave_u8_2(a, b, dst),
                [a, b, c] => planar::interleave_u8_3(a, b, c, dst),
                [a, b, c, d] => planar::interleave_u8_4(a, b, c, d, dst),
                planes => merge_band_generic(planes, dst),
            }
        }
    }

    impl Sample for u16 {
        fn split_band(src: &[u16], planes: &mut [&mut [u16]]) {
            match planes {
                [a, b] => planar::deinterleave_u16_2(src, a, b),
                [a, b, c] => planar::deinterleave_u16_3(src, a, b, c),
                [a, b, c, d] => planar::deinterleave_u16_4(src, a, b, c, d),
                planes => split_band_generic(src, planes),
            }
        }

        fn merge_band(planes: &[&[u16]], dst: &mut [u16]) {
            match planes {
                [a, b] => planar::interleave_u16_2(a, b, dst),
                [a, b, c] => planar::interleave_u16_3(a, b, c, dst),
                [a, b, c, d] => planar::interleave_u16_4(a, b, c, d, dst),
                planes => merge_band_generic(planes, dst),
            }
        }
    }

    impl Sample for u32 {
        fn split_band(src: &[u32], planes: &mut [&mut [u32]]) {
            split_band_generic(src, planes);
        }

        fn merge_band(planes: &[&[u32]], dst: &mut [u32]) {
            merge_band_generic(planes, dst);
        }
    }

    impl Sample for u64 {
        fn split_band(src: &[u64], planes: &mut [&mut [u64]]) {
            split_band_generic(src, planes);
        }

        fn merge_band(planes: &[&[u64]], dst: &mut [u64]) {
            merge_band_generic(planes, dst);
        }
    }

    /// Convert `tt` frames of `frame == plane_z * cc` samples between
    /// interleaved and planar layouts.
    #[allow(clippy::too_many_arguments)]
    pub fn convert<T: Sample>(
        src: &[T],
        dst: &mut [T],
        tt: usize,
        frame: usize,
        plane_z: usize,
        cc: usize,
        row: usize,
        want: ChannelStorage,
    ) {
        let frame_bytes = frame * size_of::<T>();
        if tt > 1 && frame_bytes < MIN_SPLIT_BYTES {
            let par = budget(tt * frame_bytes);
            for_range_into(dst, 0, frame, Grain::ONE, par, |ts, dst_part| {
                for (i, t) in ts.enumerate() {
                    let s = &src[t * frame..(t + 1) * frame];
                    let d = &mut dst_part[i * frame..(i + 1) * frame];
                    convert_frame(s, d, plane_z, cc, row, want, 1);
                }
            });
            return;
        }
        let par = budget(frame_bytes);
        for t in 0..tt {
            let s = &src[t * frame..(t + 1) * frame];
            let d = &mut dst[t * frame..(t + 1) * frame];
            convert_frame(s, d, plane_z, cc, row, want, par);
        }
    }

    fn convert_frame<T: Sample>(
        src: &[T],
        dst: &mut [T],
        plane_z: usize,
        cc: usize,
        row: usize,
        want: ChannelStorage,
        par: usize,
    ) {
        match want {
            ChannelStorage::Planar => {
                if par <= 1 {
                    match cc {
                        2 => {
                            let (a, b) = dst.split_at_mut(plane_z);
                            T::split_band(src, &mut [a, b]);
                        }
                        3 => {
                            let (a, rest) = dst.split_at_mut(plane_z);
                            let (b, c) = rest.split_at_mut(plane_z);
                            T::split_band(src, &mut [a, b, c]);
                        }
                        4 => {
                            let (a, rest) = dst.split_at_mut(plane_z);
                            let (b, rest) = rest.split_at_mut(plane_z);
                            let (c, d) = rest.split_at_mut(plane_z);
                            T::split_band(src, &mut [a, b, c, d]);
                        }
                        _ => {
                            let mut planes: Vec<&mut [T]> = dst.chunks_exact_mut(plane_z).collect();
                            T::split_band(src, &mut planes);
                        }
                    }
                    return;
                }
                let row = row.max(1);
                let mut planes: Vec<&mut [T]> = dst.chunks_exact_mut(plane_z).collect();
                for_range_into_each(&mut planes, 0, row, Grain::ONE, par, |rows, parts| {
                    let (from, n) = (rows.start * row * cc, parts[0].len() * cc);
                    T::split_band(&src[from..from + n], parts);
                });
            }
            ChannelStorage::Interleaved => {
                if par <= 1 {
                    match cc {
                        2 => {
                            let (a, b) = src.split_at(plane_z);
                            T::merge_band(&[a, b], dst);
                        }
                        3 => {
                            let (a, rest) = src.split_at(plane_z);
                            let (b, c) = rest.split_at(plane_z);
                            T::merge_band(&[a, b, c], dst);
                        }
                        4 => {
                            let (a, rest) = src.split_at(plane_z);
                            let (b, rest) = rest.split_at(plane_z);
                            let (c, d) = rest.split_at(plane_z);
                            T::merge_band(&[a, b, c, d], dst);
                        }
                        _ => {
                            let planes: Vec<&[T]> = src.chunks_exact(plane_z).collect();
                            T::merge_band(&planes, dst);
                        }
                    }
                    return;
                }
                let row = row.max(1);
                match cc {
                    2 => {
                        let (a, b) = src.split_at(plane_z);
                        for_range_into(dst, 0, row * 2, Grain::ONE, par, |rows, part| {
                            let (from, n) = (rows.start * row, part.len() / 2);
                            T::merge_band(&[&a[from..from + n], &b[from..from + n]], part);
                        });
                    }
                    3 => {
                        let (a, rest) = src.split_at(plane_z);
                        let (b, c) = rest.split_at(plane_z);
                        for_range_into(dst, 0, row * 3, Grain::ONE, par, |rows, part| {
                            let (from, n) = (rows.start * row, part.len() / 3);
                            T::merge_band(
                                &[&a[from..from + n], &b[from..from + n], &c[from..from + n]],
                                part,
                            );
                        });
                    }
                    4 => {
                        let (a, rest) = src.split_at(plane_z);
                        let (b, rest) = rest.split_at(plane_z);
                        let (c, d) = rest.split_at(plane_z);
                        for_range_into(dst, 0, row * 4, Grain::ONE, par, |rows, part| {
                            let (from, n) = (rows.start * row, part.len() / 4);
                            T::merge_band(
                                &[
                                    &a[from..from + n],
                                    &b[from..from + n],
                                    &c[from..from + n],
                                    &d[from..from + n],
                                ],
                                part,
                            );
                        });
                    }
                    _ => {
                        let planes: Vec<&[T]> = src.chunks_exact(plane_z).collect();
                        for_range_into(dst, 0, row * cc, Grain::ONE, par, |rows, part| {
                            let (from, n) = (rows.start * row, part.len() / cc);
                            let part_planes: Vec<&[T]> =
                                planes.iter().map(|p| &p[from..from + n]).collect();
                            T::merge_band(&part_planes, part);
                        });
                    }
                }
            }
        }
    }

    fn split_band_generic<T: Copy>(src: &[T], planes: &mut [&mut [T]]) {
        match planes {
            [a, b] => {
                for ((px, a), b) in src.as_chunks::<2>().0.iter().zip(a.iter_mut()).zip(b.iter_mut())
                {
                    (*a, *b) = (px[0], px[1]);
                }
            }
            [a, b, c] => {
                for (((px, a), b), c) in src
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .zip(a.iter_mut())
                    .zip(b.iter_mut())
                    .zip(c.iter_mut())
                {
                    (*a, *b, *c) = (px[0], px[1], px[2]);
                }
            }
            [a, b, c, d] => {
                let planes = a.iter_mut().zip(b.iter_mut()).zip(c.iter_mut()).zip(d.iter_mut());
                for (px, (((a, b), c), d)) in src.as_chunks::<4>().0.iter().zip(planes) {
                    (*a, *b, *c, *d) = (px[0], px[1], px[2], px[3]);
                }
            }
            planes => {
                for (i, px) in src.chunks_exact(planes.len()).enumerate() {
                    for (plane, &v) in planes.iter_mut().zip(px) {
                        plane[i] = v;
                    }
                }
            }
        }
    }

    fn merge_band_generic<T: Copy>(planes: &[&[T]], dst: &mut [T]) {
        match planes {
            [a, b] => {
                for ((px, &a), &b) in dst.as_chunks_mut::<2>().0.iter_mut().zip(a.iter()).zip(b.iter())
                {
                    *px = [a, b];
                }
            }
            [a, b, c] => {
                for (((px, &a), &b), &c) in dst
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(a.iter())
                    .zip(b.iter())
                    .zip(c.iter())
                {
                    *px = [a, b, c];
                }
            }
            [a, b, c, d] => {
                let planes = a.iter().zip(b.iter()).zip(c.iter()).zip(d.iter());
                for (px, (((&a, &b), &c), &d)) in dst.as_chunks_mut::<4>().0.iter_mut().zip(planes) {
                    *px = [a, b, c, d];
                }
            }
            planes => {
                for (i, px) in dst.chunks_exact_mut(planes.len()).enumerate() {
                    for (v, plane) in px.iter_mut().zip(planes) {
                        *v = plane[i];
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two RGB pixels interleaved, laid out as `R0 G0 B0 R1 G1 B1`.
    fn rgb_2x1() -> Array {
        Array::from_raw(vec![1, 2, 3, 4, 5, 6], [1, 1, 1, 2, 3], ChannelStorage::Interleaved, SampleType::U8)
            .expect("6 bytes is a 1x2 RGB uint8 array")
    }

    /// `to_layout` against a sample-by-sample walk of the two index formulas,
    /// for every channel count the kernels special-case and some they do not,
    /// every sample width, several planes, and an array large enough to split
    /// into bands.
    #[test]
    fn transposes_match_a_sample_by_sample_walk() {
        let shapes: [[u32; 5]; 4] = [[1, 1, 3, 5, 2], [2, 3, 4, 7, 3], [1, 2, 9, 5, 4], [1, 1, 1024, 1024, 3]];
        for shape in shapes {
            for c in [2u32, 3, 4, 5, 6] {
                let shape = [shape[0], shape[1], shape[2], shape[3], c];
                for st in [SampleType::U8, SampleType::U16, SampleType::F32, SampleType::F64] {
                    let (tt, zz, cc) = (shape[0] as usize, shape[1] as usize, c as usize);
                    let plane = shape[2] as usize * shape[3] as usize;
                    let (w, n) = (st.bytes(), tt * zz * plane * cc);
                    if n * w > 32 << 20 {
                        continue;
                    }
                    let bytes: Vec<u8> = (0..n * w).map(|i| (i.wrapping_mul(2_654_435_761) >> 7) as u8).collect();
                    let inter = Array::from_raw(bytes.clone(), shape, ChannelStorage::Interleaved, st).unwrap();
                    let planar = inter.clone().to_layout(ChannelStorage::Planar);
                    let mut want = vec![0u8; n * w];
                    for t in 0..tt {
                        for z in 0..zz {
                            for ch in 0..cc {
                                for p in 0..plane {
                                    let pi = ((t * cc + ch) * zz + z) * plane + p;
                                    let ii = ((t * zz + z) * plane + p) * cc + ch;
                                    want[pi * w..pi * w + w].copy_from_slice(&bytes[ii * w..ii * w + w]);
                                }
                            }
                        }
                    }
                    assert_eq!(planar.as_slice(), &want[..], "to planar {shape:?} {st:?}");
                    let back = planar.to_layout(ChannelStorage::Interleaved);
                    assert_eq!(back.as_slice(), &bytes[..], "back {shape:?} {st:?}");
                }
            }
        }
    }

    #[test]
    fn the_two_layouts_are_transposes_of_each_other() {
        let inter = rgb_2x1();
        let planar = inter.clone().to_layout(ChannelStorage::Planar);
        assert_eq!(planar.as_slice(), &[1, 4, 2, 5, 3, 6]);
        let back = planar.to_layout(ChannelStorage::Interleaved);
        assert_eq!(back.as_slice(), inter.as_slice(), "round trip is exact");
    }

    #[test]
    fn offsets_agree_with_the_documented_table() {
        let inter = rgb_2x1();
        // interleaved: pixel 1, channel 2 -> index 1*3 + 2 = 5
        assert_eq!(inter.offset(0, 0, 0, 1, 2), 5);
        let planar = inter.to_layout(ChannelStorage::Planar);
        // planar: channel 2 plane starts at 2*(1*2) = 4, pixel 1 -> 5
        assert_eq!(planar.offset(0, 0, 0, 1, 2), 5);
    }

    /// Every sample must land where the offset table says in both layouts,
    /// which catches a transposed axis rather than just a wrong length.
    #[test]
    fn a_transpose_preserves_every_sample() {
        let (tt, zz, yy, xx, cc) = (2u32, 3u32, 4u32, 5u32, 3u32);
        let shape = [tt, zz, yy, xx, cc];
        let mut src = Array::new(shape, ChannelStorage::Interleaved, SampleType::U8);
        // Label each sample uniquely enough to detect a swap.
        for t in 0..tt {
            for z in 0..zz {
                for y in 0..yy {
                    for x in 0..xx {
                        for c in 0..cc {
                            let off = src.offset(t, z, y, x, c);
                            src.as_mut_slice()[off] =
                                ((t * 97 + z * 31 + y * 7 + x * 3 + c) % 251) as u8;
                        }
                    }
                }
            }
        }
        let planar = src.clone().to_layout(ChannelStorage::Planar);
        for t in 0..tt {
            for z in 0..zz {
                for y in 0..yy {
                    for x in 0..xx {
                        for c in 0..cc {
                            assert_eq!(
                                planar.as_slice()[planar.offset(t, z, y, x, c)],
                                src.as_slice()[src.offset(t, z, y, x, c)],
                                "sample ({t},{z},{y},{x},{c}) moved"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn single_channel_layouts_coincide_and_do_not_copy() {
        let a = Array::new([1, 1, 4, 4, 1], ChannelStorage::Interleaved, SampleType::U16);
        let before = a.as_slice().as_ptr();
        let b = a.to_layout(ChannelStorage::Planar);
        assert_eq!(b.as_slice().as_ptr(), before, "C==1 must not reallocate");
        assert_eq!(b.layout(), ChannelStorage::Planar);
    }

    #[test]
    fn from_raw_rejects_a_mismatched_buffer() {
        let e = Array::from_raw(vec![0; 5], [1, 1, 2, 2, 1], ChannelStorage::Planar, SampleType::U8);
        assert!(e.is_err(), "5 bytes cannot be a 2x2x1 uint8 array");
        assert!(
            Array::from_raw(vec![0; 4], [1, 1, 2, 2, 1], ChannelStorage::Planar, SampleType::U8)
                .is_ok()
        );
    }

    #[test]
    fn as_hwc_refuses_shapes_it_would_misrepresent() {
        let planar = Array::new([1, 1, 2, 2, 3], ChannelStorage::Planar, SampleType::U8);
        assert!(planar.as_hwc().is_err(), "planar is not HWC");
        let stack = Array::new([1, 6, 2, 2, 3], ChannelStorage::Interleaved, SampleType::U8);
        assert!(stack.as_hwc().is_err(), "a Z stack is not 2-D");
        let ok = rgb_2x1();
        assert!(ok.as_hwc().is_ok());
    }

    /// Dimensionality and layout are independent, so an interleaved multi-Z
    /// stack is expressible.
    #[test]
    fn an_interleaved_z_stack_is_expressible() {
        let a = Array::new([1, 12, 64, 64, 3], ChannelStorage::Interleaved, SampleType::U8);
        assert_eq!(a.z(), 12);
        assert_eq!(a.channels(), 3);
        assert_eq!(a.layout(), ChannelStorage::Interleaved);
    }


    /// An array of no samples gives empty views and converts between
    /// layouts, at every sample width, and a shape too large for memory
    /// matches no buffer.
    #[test]
    fn an_empty_array_views_and_converts() {
        for st in [SampleType::U8, SampleType::U16, SampleType::F32] {
            for shape in [[1, 1, 0, 8, 3], [1, 1, 8, 0, 3], [0, 1, 4, 4, 2]] {
                let mut a = Array::new(shape, ChannelStorage::Interleaved, st);
                assert!(a.as_slice().is_empty());
                match st {
                    SampleType::U8 => assert!(a.as_u8().unwrap().is_empty()),
                    SampleType::U16 => {
                        assert!(a.as_u16().unwrap().is_empty());
                        assert!(a.as_u16_mut().unwrap().is_empty());
                    }
                    _ => assert!(a.as_f32().unwrap().is_empty()),
                }
                let planar = a.to_layout(ChannelStorage::Planar);
                assert_eq!(planar.shape(), shape);
                assert!(planar.to_layout(ChannelStorage::Interleaved).as_slice().is_empty());
            }
        }
        let huge = [u32::MAX; 5];
        assert!(Array::from_raw(Vec::new(), huge, ChannelStorage::Interleaved, SampleType::U16).is_err());
        assert!(Array::from_raw(vec![0; 6], huge, ChannelStorage::Interleaved, SampleType::F32).is_err());
    }

    #[test]
    fn typed_views_check_the_sample_type() {
        let mut a = Array::new([1, 1, 2, 2, 1], ChannelStorage::Planar, SampleType::U16);
        assert!(a.as_u8().is_err(), "u16 array must not be viewed as u8");
        assert!(a.as_f32().is_err());
        assert_eq!(a.as_u16().unwrap().len(), 4);
        a.as_u16_mut().unwrap()[0] = 0xBEEF;
        assert_eq!(a.as_u16().unwrap()[0], 0xBEEF);
    }

    #[test]
    fn typed_views_cover_every_sample_type() {
        for st in [
            SampleType::U8,
            SampleType::U16,
            SampleType::U32,
            SampleType::I8,
            SampleType::I16,
            SampleType::I32,
            SampleType::F32,
            SampleType::F64,
        ] {
            let a = Array::new([1, 1, 2, 2, 1], ChannelStorage::Planar, st);
            let len = match st {
                SampleType::U8 => a.as_u8().map(|s| s.len()),
                SampleType::U16 => a.as_u16().map(|s| s.len()),
                SampleType::U32 => a.as_u32().map(|s| s.len()),
                SampleType::I8 => a.as_i8().map(|s| s.len()),
                SampleType::I16 => a.as_i16().map(|s| s.len()),
                SampleType::I32 => a.as_i32().map(|s| s.len()),
                SampleType::F32 => a.as_f32().map(|s| s.len()),
                SampleType::F64 => a.as_f64().map(|s| s.len()),
            };
            assert_eq!(len.unwrap(), 4, "{st:?} view returns element count, not bytes");
        }
    }

    #[test]
    fn selecting_every_channel_moves_rather_than_copies() {
        let a = rgb_2x1();
        let ptr = a.as_slice().as_ptr();
        let out = a.select_channels(0, 3).unwrap();
        assert_eq!(out.as_slice().as_ptr(), ptr, "the identity must not copy");
    }

    #[test]
    fn selecting_a_channel_takes_that_channel() {
        // 2 px RGB: [R0 G0 B0 R1 G1 B1]; channel 1 (G) is [2, 5].
        let a = rgb_2x1();
        let g = a.clone().select_channels(1, 2).unwrap();
        assert_eq!(g.shape(), [1, 1, 1, 2, 1]);
        assert_eq!(g.as_slice(), &[2, 5]);
        // A two-channel run copies whole sample pairs.
        let gb = a.select_channels(1, 3).unwrap();
        assert_eq!(gb.shape(), [1, 1, 1, 2, 2]);
        assert_eq!(gb.as_slice(), &[2, 3, 5, 6]);
    }

    /// The planar branch is a slab copy rather than a gather, so it needs its
    /// own check that it lands on the right slab.
    #[test]
    fn selecting_a_channel_from_a_planar_array_takes_its_slab() {
        // planar [T=1, C=3, Z=1, Y=1, X=2]: R0 R1 G0 G1 B0 B1
        let a = Array::from_raw(
            vec![1, 4, 2, 5, 3, 6],
            [1, 1, 1, 2, 3],
            ChannelStorage::Planar,
            SampleType::U8,
        )
        .unwrap();
        assert_eq!(a.clone().select_channels(1, 2).unwrap().as_slice(), &[2, 5]);
        assert_eq!(a.select_channels(1, 3).unwrap().as_slice(), &[2, 5, 3, 6]);
    }

    /// A gather composed with a transpose is the deinterleave path, so the two
    /// must agree sample for sample.
    #[test]
    fn select_then_transpose_deinterleaves() {
        let a = rgb_2x1();
        let planar = a.select_channels(0, 2).unwrap().to_layout(ChannelStorage::Planar);
        assert_eq!(planar.shape(), [1, 1, 1, 2, 2]);
        assert_eq!(planar.as_slice(), &[1, 4, 2, 5], "R plane then G plane");
    }

    #[test]
    fn select_channels_refuses_a_range_it_cannot_serve() {
        let a = rgb_2x1();
        assert!(a.clone().select_channels(0, 4).is_err(), "past the channel axis");
        assert!(a.select_channels(2, 1).is_err(), "inverted range");
    }

    /// Selecting a channel of a multi-plane array must reach every plane, not
    /// just the first.
    #[test]
    fn select_channels_covers_every_plane_in_both_layouts() {
        let (tt, zz, yy, xx, cc) = (2u32, 3u32, 4u32, 5u32, 3u32);
        let mut src = Array::new([tt, zz, yy, xx, cc], ChannelStorage::Interleaved, SampleType::U8);
        for t in 0..tt {
            for z in 0..zz {
                for y in 0..yy {
                    for x in 0..xx {
                        for c in 0..cc {
                            let off = src.offset(t, z, y, x, c);
                            src.as_mut_slice()[off] =
                                ((t * 97 + z * 31 + y * 7 + x * 3 + c) % 251) as u8;
                        }
                    }
                }
            }
        }
        for layout in [ChannelStorage::Interleaved, ChannelStorage::Planar] {
            let a = src.clone().to_layout(layout);
            let got = a.select_channels(1, 3).unwrap();
            assert_eq!(got.shape(), [tt, zz, yy, xx, 2]);
            assert_eq!(got.layout(), layout);
            for t in 0..tt {
                for z in 0..zz {
                    for y in 0..yy {
                        for x in 0..xx {
                            for c in 1..cc {
                                assert_eq!(
                                    got.as_slice()[got.offset(t, z, y, x, c - 1)],
                                    src.as_slice()[src.offset(t, z, y, x, c)],
                                    "{layout:?} sample ({t},{z},{y},{x},{c}) moved"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn crop_takes_the_rectangle_it_was_asked_for() {
        // 3x2 single-channel: rows [1 2 3] / [4 5 6].
        let a = Array::from_raw(
            vec![1, 2, 3, 4, 5, 6],
            [1, 1, 2, 3, 1],
            ChannelStorage::Interleaved,
            SampleType::U8,
        )
        .unwrap();
        let c = a.crop(1, 0, 2, 2).unwrap();
        assert_eq!(c.shape(), [1, 1, 2, 2, 1]);
        assert_eq!(c.as_slice(), &[2, 3, 5, 6]);
    }

    #[test]
    fn crop_refuses_a_rectangle_that_leaves_the_array() {
        let a = Array::new([1, 1, 4, 4, 3], ChannelStorage::Interleaved, SampleType::U8);
        assert!(a.crop(2, 0, 3, 1).is_err(), "runs off the right edge");
        assert!(a.crop(0, 2, 1, 3).is_err(), "runs off the bottom");
        assert!(a.crop(u32::MAX, 0, 1, 1).is_err(), "no wrap on overflow");
        assert!(a.crop(0, 0, 4, 4).is_ok(), "the whole array is a valid crop");
    }

    /// Both layouts must crop the same pixels, and every `T` / `Z` / `C` plane
    /// has to come along.
    ///
    /// The failure mode is a crop that only fixes plane 0.
    #[test]
    fn crop_agrees_across_layouts_and_planes() {
        let (tt, zz, yy, xx, cc) = (2u32, 2u32, 6u32, 7u32, 3u32);
        let mut src = Array::new([tt, zz, yy, xx, cc], ChannelStorage::Interleaved, SampleType::U16);
        for t in 0..tt {
            for z in 0..zz {
                for y in 0..yy {
                    for x in 0..xx {
                        for c in 0..cc {
                            let off = src.offset(t, z, y, x, c);
                            let v = (t * 9001 + z * 701 + y * 61 + x * 7 + c) as u16;
                            src.as_mut_slice()[off..off + 2].copy_from_slice(&v.to_ne_bytes());
                        }
                    }
                }
            }
        }
        for layout in [ChannelStorage::Interleaved, ChannelStorage::Planar] {
            let a = src.clone().to_layout(layout);
            let got = a.crop(2, 1, 4, 3).unwrap();
            assert_eq!(got.shape(), [tt, zz, 3, 4, cc]);
            assert_eq!(got.layout(), layout);
            for t in 0..tt {
                for z in 0..zz {
                    for y in 0..3 {
                        for x in 0..4 {
                            for c in 0..cc {
                                let (g, s) = (got.offset(t, z, y, x, c), src.offset(t, z, y + 1, x + 2, c));
                                assert_eq!(
                                    got.as_slice()[g..g + 2],
                                    src.as_slice()[s..s + 2],
                                    "{layout:?} sample ({t},{z},{y},{x},{c})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn into_vec_moves_the_buffer() {
        let a = rgb_2x1();
        let ptr = a.as_slice().as_ptr();
        let v = a.into_vec();
        assert_eq!(v.as_ptr(), ptr, "into_vec must not copy");
    }

    /// A transpose gives the same samples on any thread budget, since the
    /// rows a thread takes do not change what a row holds.
    #[test]
    fn a_transpose_does_not_depend_on_the_thread_budget() {
        use crate::concurrency::pin;
        // The last is large enough to be cut into several pieces.
        for (h, w, c) in [(1u32, 50u32, 3u32), (37, 50, 2), (600, 50, 3), (600, 33, 4), (211, 64, 5), (1500, 900, 3)] {
            for st in [SampleType::U8, SampleType::U16] {
                let n = (h * w * c) as usize * st.bytes();
                let data: Vec<u8> = (0..n).map(|i| (i * 31 + i / 251) as u8).collect();
                let one = pin(1, || {
                    Array::from_raw(data.clone(), [1, 1, h, w, c], ChannelStorage::Interleaved, st).unwrap().to_layout(ChannelStorage::Planar)
                });
                // Each plane holds its channel's samples in pixel order.
                let px = st.bytes();
                for (i, sample) in one.as_slice().chunks_exact(px).enumerate() {
                    let (plane, at) = (i / (h * w) as usize, i % (h * w) as usize);
                    let from = (at * c as usize + plane) * px;
                    assert_eq!(sample, &data[from..from + px], "{h}x{w}x{c} sample {i}");
                }
                for budget in [2, 3, 8] {
                    let planar = pin(budget, || {
                        Array::from_raw(data.clone(), [1, 1, h, w, c], ChannelStorage::Interleaved, st).unwrap().to_layout(ChannelStorage::Planar)
                    });
                    assert_eq!(planar.as_slice(), one.as_slice(), "{h}x{w}x{c} on {budget}");
                    let back = pin(budget, || planar.to_layout(ChannelStorage::Interleaved));
                    assert_eq!(back.as_slice(), &data[..], "{h}x{w}x{c} back on {budget}");
                }
            }
        }
    }
}
