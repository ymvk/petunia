// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! One pyramid level, a Zarr array read as pixels.

use std::sync::Arc;

// `Array` in this file is `petunia_zarr::Array`; petunia's pixel buffer is
// aliased rather than shadowing it.
use petunia_core::{
    Array as Pixels, Axes, AxisExtent, ChannelStorage, DimensionOrder, Error, LevelBackend,
    LevelInfo, LevelRect, Photometric, Result, SampleType, Selection,
};
use petunia_zarr::{Array, CacheMode, ChunkCache, DataType};

use crate::metadata::Multiscale;
use super::{ChunkCacheMode, ChunkCacheOptions, Storage, implicit_axis_names, is_indexable_axis};

/// Axis layout of one Zarr array, the positions of the canonical NGFF axes
/// `{t, c, z, y, x}` within the array's storage axis list.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub(super) struct AxisLayout {
    pub(super) t_pos: Option<usize>,
    pub(super) c_pos: Option<usize>,
    pub(super) z_pos: Option<usize>,
    pub(super) y_pos: usize,
    pub(super) x_pos: usize,
    /// Total channel axis size (>= 1).
    ///
    /// When the array has no C axis this is 1.
    pub(super) size_c: u32,
    /// Z size (>= 1).
    pub(super) size_z: u32,
    /// T size (>= 1).
    pub(super) size_t: u32,
    pub(super) shape: Vec<u64>,
    pub(super) axis_names: Vec<String>,
}

/// One resolution of one [`super::SeriesPyramid`].
///
/// Each read is one region read of the level's zarr array. The
/// underlying Zarr array carries the full (T, C, Z, Y, X) hypercube; this
/// [`Level`] threads the caller's `(t, c, z)` selection into the subset's
/// start/size vectors based on the array's declared axis order.
/// `Clone` is cheap. Every field is an `Arc`, a `LevelInfo` or a scalar, so no
/// pixel data is copied. It exists so `with_chunk_cache` can use
/// `Arc::make_mut` (copy-on-write), since levels are shared as
/// `Arc<dyn LevelBackend>`. `Arc::get_mut` would cover the documented
/// `Scan::open(..)?.with_chunk_cache(..)` flow and would silently do nothing
/// if a caller had already taken a level backend out first.
#[derive(Clone)]
pub struct Level {
    /// The array, with its chunk cache when the caller opted into one. See
    /// [`ChunkCacheOptions`].
    array: Array,
    pub(super) info: LevelInfo,
    pub(super) layout: AxisLayout,
    bytes_per_sample: usize,
    /// Set when the stored dtype is 64-bit and the level declares 32.
    ///
    /// See [`Narrowing`].
    pub(super) narrow: Option<Narrowing>,
}

/// A 64-bit integer dtype served as the 32-bit [`SampleType`] beside it.
///
/// [`SampleType`] has no 64-bit integer variant, and adding one reaches 530
/// call sites across the workspace for a value range no label image uses,
/// since a mask that overflows 32 bits names more than four billion objects.
/// numpy's
/// default integer is 64-bit, though, so a mask from `np.zeros(..., dtype=int)`
/// or a labelling function arrives as `int64` and refusing it would refuse
/// the commonest mask a Python user has.
///
/// So the level declares `I32` / `U32` at open and each retrieved buffer is
/// narrowed on the way out, with a read-time error on the first value that
/// does not fit. Late, and an error rather than a wrapped pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Narrowing {
    I64ToI32,
    U64ToU32,
}

impl Narrowing {
    /// The dtype as the store spells it, for the metadata bag and for errors.
    pub(super) fn stored_name(self) -> &'static str {
        match self {
            Narrowing::I64ToI32 => "int64",
            Narrowing::U64ToU32 => "uint64",
        }
    }

    /// The type the level declares, for the error that names both.
    fn served_name(self) -> &'static str {
        match self {
            Narrowing::I64ToI32 => "int32",
            Narrowing::U64ToU32 => "uint32",
        }
    }
}

/// Narrow `buf` from 64-bit samples to 32-bit ones, in place.
///
/// One pass with an early exit on the first value that does not fit. This runs
/// per retrieved buffer on the read path, so it stays a single pass over the
/// bytes and reuses the caller's allocation rather than building a second one.
///
/// # Errors
///
/// [`Error::Decode`] naming `array`, the subset asked for and the offending
/// value.
fn narrow_samples(
    buf: &mut Vec<u8>,
    how: Narrowing,
    array: &str,
    start: &[u64],
    size: &[u64],
) -> Result<()> {
    if !buf.len().is_multiple_of(8) {
        return Err(Error::Decode(
            format!(
                "zarr retrieve {array}: {} bytes is not a whole number of \
                 {} samples",
                buf.len(),
                how.stored_name()
            )
            .into(),
        ));
    }
    let n = buf.len() / 8;
    for i in 0..n {
        let wide: [u8; 8] = buf[i * 8..i * 8 + 8]
            .try_into()
            .expect("an 8-byte window of an 8-aligned buffer");
        let narrow: [u8; 4] = match how {
            Narrowing::I64ToI32 => i32::try_from(i64::from_le_bytes(wide))
                .map_err(|_| out_of_range(array, start, size, how, i64::from_le_bytes(wide)))?
                .to_le_bytes(),
            Narrowing::U64ToU32 => u32::try_from(u64::from_le_bytes(wide))
                .map_err(|_| out_of_range(array, start, size, how, u64::from_le_bytes(wide) as i128))?
                .to_le_bytes(),
        };
        buf[i * 4..i * 4 + 4].copy_from_slice(&narrow);
    }
    buf.truncate(n * 4);
    Ok(())
}

/// The error a value too wide for the declared type produces.
fn out_of_range(
    array: &str,
    start: &[u64],
    size: &[u64],
    how: Narrowing,
    value: impl Into<i128>,
) -> Error {
    Error::Decode(
        format!(
            "zarr retrieve {array}: {} does not fit in {}; the array is stored as \
             {} and this reader serves it as {}. Subset start {:?}, shape {:?}",
            value.into(),
            how.served_name(),
            how.stored_name(),
            how.served_name(),
            start,
            size,
        )
        .into(),
    )
}

/// Upper bound on level opens in flight.
///
/// Each is one metadata read, so the useful number is set by round-trip latency
/// rather than by cores. A multi-series collection multiplies levels by series,
/// though, and an unbounded fan-out there would be a request storm rather than
/// a warm-up.
const MAX_CONCURRENT_LEVEL_OPENS: usize = 12;

/// The local level opens a thread takes on before it is worth starting.
///
/// With a thread for every level, the opens of two slides of eight levels
/// each took 0.52 to 0.76 times as long on eight threads, and the tile walk
/// that followed it took 1.12 to 1.66 times as long on two server processors,
/// though the walk made the same reads either way. The cause is not known,
/// so the opens of a slide of few levels stay on the thread that asked.
const LOCAL_OPENS_PER_THREAD: usize = 8;

/// Open every level of every series, concurrently, in declaration order.
///
/// Opening a level is one small metadata read, which is free off a mapped file
/// and a full network round trip off an object store. Serially, a 9-level
/// pyramid would pay nine round trips before the first pixel is requested, and
/// it is the latency that gets spent nine times over rather than the reads.
///
/// Every level of every series goes in one flat job list. The alternative of
/// each series opening its own levels concurrently nests two fan-outs, and a
/// multi-series collection multiplies them, so 100 series of 12 levels becomes
/// 1200 threads and 1200 simultaneous requests. One list under one bound
/// cannot do that, and it also parallelises *across* series, which the nested
/// form does not.
///
/// Each series has its levels, or the error of the first that would not open.
pub(super) fn open_all_levels(store: &Storage, multiscales: &[Multiscale], local: bool) -> Vec<Result<Vec<Level>>> {
    let jobs: Vec<(usize, usize)> = multiscales
        .iter()
        .enumerate()
        .flat_map(|(series, ms)| (0..ms.datasets.len()).map(move |ds| (series, ds)))
        .collect();
    let mut out: Vec<Result<Vec<Level>>> = multiscales.iter().map(|_| Ok(Vec::new())).collect();
    if jobs.is_empty() {
        return out;
    }
    let mut add = |series: usize, level: Result<Level>| {
        if let Ok(levels) = &mut out[series] {
            match level {
                Ok(level) => levels.push(level),
                Err(e) => out[series] = Err(e),
            }
        }
    };

    // Remotely each open waits on a round trip, which the fan-out overlaps.
    // A local level opens from the page cache, in about what starting a
    // thread costs, so a thread pays only for several levels, within the
    // caller's thread budget.
    let threads = if local {
        (jobs.len() / LOCAL_OPENS_PER_THREAD).min(petunia_core::concurrency::inner_parallelism())
    } else {
        jobs.len()
    }
    .min(MAX_CONCURRENT_LEVEL_OPENS);
    let open = |&(series, ds): &(usize, usize)| {
        let ms = &multiscales[series];
        (series, Level::open(Arc::clone(store), ms, &ms.datasets[ds]))
    };
    if threads <= 1 {
        for (series, level) in jobs.iter().map(open) {
            add(series, level);
        }
        return out;
    }
    // The levels come back in the jobs' order. A panic in an open is raised
    // again here once the others have finished.
    let opened = petunia_kernels::pool::map_units(jobs.len(), threads, |i| open(&jobs[i]).1);
    for (&(series, _), level) in jobs.iter().zip(opened) {
        add(series, level);
    }
    out
}

impl Level {
    fn open(store: Storage, ms: &Multiscale, ds: &crate::metadata::Dataset) -> Result<Self> {
        let path = ds.path.trim_matches('/');
        let array = Array::open(store, path).map_err(|e| match e {
            Error::InvalidFormat(why) => Error::InvalidFormat(format!("open zarr array /{path}: {why}")),
            other => other,
        })?;

        let (sample_type, narrow) = sample_type_from_zarr(array.meta().data_type)?;
        let bits = sample_type.bytes();

        let shape: Vec<u64> = array.meta().shape.clone();
        let axis_names: Vec<String> = if ms.axes.is_empty() {
            implicit_axis_names(shape.len())
        } else {
            ms.axes.iter().map(|a| a.name.clone()).collect()
        };
        if shape.len() != axis_names.len() {
            return Err(Error::InvalidFormat(format!(
                "OME-Zarr: array rank {} != axes declared {}",
                shape.len(),
                axis_names.len()
            )));
        }

        let mut t_pos = None;
        let mut z_pos = None;
        let mut c_pos = None;
        let mut y_pos = None;
        let mut x_pos = None;
        for (i, name) in axis_names.iter().enumerate() {
            match name.as_str() {
                "t" | "T" => t_pos = Some(i),
                "z" | "Z" => z_pos = Some(i),
                "c" | "C" => c_pos = Some(i),
                "y" | "Y" => y_pos = Some(i),
                "x" | "X" => x_pos = Some(i),
                _ => {}
            }
        }
        let y_pos = y_pos.ok_or_else(|| Error::InvalidFormat("OME-Zarr: no Y axis declared".into()))?;
        let x_pos = x_pos.ok_or_else(|| Error::InvalidFormat("OME-Zarr: no X axis declared".into()))?;

        // A store may declare an axis this reader has no slot for - a custom
        // one, or a sixth beyond TCZYX. Reads pin every unnamed axis to index
        // 0, which is exact when the axis is degenerate and silently the wrong
        // plane when it is not. That is the failure this library least wants: a
        // plausible image rather than an error.
        //
        // So a non-degenerate unknown axis is refused by name. A size-1 one is
        // still ignored, because pinning it to its only index loses nothing.
        if let Some((i, name)) = axis_names
            .iter()
            .enumerate()
            .find(|(i, name)| !is_indexable_axis(name) && shape[*i] > 1)
        {
            return Err(Error::UnsupportedFormat(format!(
                "OME-Zarr: axis {name:?} has extent {} and is none of t/c/z/y/x, \
                 so this reader cannot address it; only a size-1 axis of another \
                 name can be ignored",
                shape[i]
            )));
        }

        // A level is addressed in 32 bits along every axis. A longer array
        // is refused, since cut to its low 32 bits it would open as another
        // size.
        let extent = |p: usize| {
            u32::try_from(shape[p]).map_err(|_| {
                Error::UnsupportedFormat(format!(
                    "OME-Zarr: axis {:?} of array /{path} has {} elements, more than the {} a level can address",
                    axis_names[p],
                    shape[p],
                    u32::MAX
                ))
            })
        };
        let size_t = t_pos.map(extent).transpose()?.unwrap_or(1);
        let size_z = z_pos.map(extent).transpose()?.unwrap_or(1);
        let size_c = c_pos.map(extent).transpose()?.unwrap_or(1);
        let (height, width) = (extent(y_pos)?, extent(x_pos)?);

        // tile_size = the unit one chunk decode yields, on Y / X, so iteration
        // aligns with it. For a sharded array that is the inner chunk, which
        // decodes on its own, not the shard: a shard-sized tile hands a
        // parallel walk one job per shard and copies whole shards to cut them.
        // A chunk too long for 32 bits is longer than the level, which is
        // then one tile along that axis.
        let chunk_shape = array.meta().read_chunk_shape();
        let tile = |p: usize, whole: u32| chunk_shape.get(p).map_or(whole, |&c| u32::try_from(c).unwrap_or(whole));
        let (tile_h, tile_w) = (tile(y_pos, height), tile(x_pos, width));

        let layout = AxisLayout {
            t_pos,
            c_pos,
            z_pos,
            y_pos,
            x_pos,
            size_c,
            size_z,
            size_t,
            shape: shape.clone(),
            axis_names,
        };

        Ok(Level {
            array,
            info: LevelInfo {
                width,
                height,
                tile_width: tile_w,
                tile_height: tile_h,
                downsample: 1.0,
                sample_type,
                // channel_storage / photometric / axes overwritten in
                // SeriesPyramid::build once the channel count is known.
                channel_storage: ChannelStorage::Planar,
                photometric: Photometric::Grayscale,
                axes: Axes::default(),
            },
            layout,
            bytes_per_sample: bits,
            narrow,
        })
    }

    /// Retrieve `n_c` consecutive channels of one (t, z) plane, `(y, x)` bytes
    /// each, from the zarr array.
    ///
    /// The returned buffer is in C-order following the array's declared axis
    /// order. Every axis but C, Y and X has size 1 in the subset, so it
    /// collapses to `n_c` back-to-back planes, each YxX bytes when y is before
    /// x and XxY when reversed, which `decode` transposes.
    ///
    /// `n_c` above 1 is only meaningful when the C axis precedes both spatial
    /// ones, which is what [`Level::channels_are_planar_contiguous`] decides;
    /// otherwise the channels would not be the outermost varying index and the
    /// planes would interleave. `decode` checks before asking.
    #[allow(clippy::too_many_arguments)]
    fn subset_bounds(
        &self,
        t: u32, c: u32, n_c: u32, z: u32,
        y0: u32, y1: u32, x0: u32, x1: u32,
    ) -> (Vec<u64>, Vec<u64>) {
        let z = self.level_z(z);
        let mut starts: Vec<u64> = Vec::with_capacity(self.layout.shape.len());
        let mut sizes: Vec<u64> = Vec::with_capacity(self.layout.shape.len());
        for name in self.layout.axis_names.iter() {
            match name.as_str() {
                "y" | "Y" => { starts.push(y0 as u64); sizes.push((y1 - y0) as u64); }
                "x" | "X" => { starts.push(x0 as u64); sizes.push((x1 - x0) as u64); }
                "c" | "C" => { starts.push(c as u64); sizes.push(n_c as u64); }
                "z" | "Z" => { starts.push(z as u64); sizes.push(1); }
                "t" | "T" => { starts.push(t as u64); sizes.push(1); }
                _ => { starts.push(0); sizes.push(1); }
            }
        }
        (starts, sizes)
    }

    #[allow(clippy::too_many_arguments)]
    fn retrieve_channel_block(
        &self,
        t: u32, c: u32, n_c: u32, z: u32,
        y0: u32, y1: u32, x0: u32, x1: u32,
    ) -> Result<Vec<u8>> {
        let (starts, sizes) = self.subset_bounds(t, c, n_c, z, y0, y1, x0, x1);
        self.retrieve_subset(starts, sizes)
    }

    /// The plane of this level that holds plane `z` of the image.
    ///
    /// A plane is named by its index at level 0, as a pixel is by its place on
    /// the slide. A pyramid may halve its depth along with its width and
    /// height, and a level with fewer planes then holds plane `z` in the one
    /// that covers the same depth, which is `z` scaled by the two depths and
    /// rounded down. A level as deep as the image reads plane `z` itself.
    fn level_z(&self, z: u32) -> u32 {
        plane_at_depth(z, self.layout.size_z, self.info.axes.z.size)
    }

    /// Whether one subset spanning several channels comes back already in
    /// planar order.
    ///
    /// True when the C axis precedes both spatial axes. Everything between them
    /// (T, Z, and any axis this reader does not name) has size 1 in the subset,
    /// so C is the outermost varying index and the region's C-order buffer is exactly
    /// `n_c` whole planes back to back. That is the layout
    /// [`ChannelStorage::Planar`] wants, so the read buffer can be handed
    /// onward without assembling it plane by plane.
    ///
    /// False for a C axis sitting between or after Y and X, where the samples
    /// of one plane would be strided rather than contiguous.
    fn channels_are_planar_contiguous(&self) -> bool {
        match self.layout.c_pos {
            Some(cp) => cp < self.layout.y_pos && cp < self.layout.x_pos,
            None => false,
        }
    }

    fn retrieve_subset(&self, starts: Vec<u64>, sizes: Vec<u64>) -> Result<Vec<u8>> {
        // The read's chunks decode on the caller's thread budget.
        let budget = petunia_core::concurrency::inner_parallelism();
        let mut raw = self.array.read(&starts, &sizes, budget)?;
        // The one place bytes leave the zarr layer, so the one place a 64-bit
        // store has to become the 32-bit samples the level declared.
        if let Some(how) = self.narrow {
            narrow_samples(&mut raw, how, &format!("/{}", self.array.path()), &starts, &sizes)?;
        }
        petunia_kernels::swap::little_endian(&mut raw, self.bytes_per_sample);
        Ok(raw)
    }

    /// Attach a chunk cache to this level, replacing any existing one.
    ///
    /// `None` mode removes it.
    pub(super) fn set_chunk_cache(&mut self, opts: ChunkCacheOptions) {
        let cap = opts.capacity_bytes_per_level;
        let cache = match opts.mode {
            ChunkCacheMode::Off => None,
            ChunkCacheMode::Encoded => Some(Arc::new(ChunkCache::new(CacheMode::Encoded, cap))),
            ChunkCacheMode::Decoded => Some(Arc::new(ChunkCache::new(CacheMode::Decoded, cap))),
        };
        self.array = self.array.clone().with_cache(cache);
    }

    /// Whether the level's reads go through a chunk cache.
    #[cfg(test)]
    pub(super) fn has_chunk_cache(&self) -> bool {
        self.array.cache().is_some()
    }

    pub fn info(&self) -> &LevelInfo {
        &self.info
    }
}

impl LevelBackend for Level {
    fn info(&self) -> &LevelInfo {
        &self.info
    }

    fn decode(
        &self,
        rect: LevelRect,
        sel: Selection,
        layout: ChannelStorage,
    ) -> Result<Pixels> {
        let (y0, y1, x0, x1) = (rect.y0, rect.y1, rect.x0, rect.x1);
        let (out_h, out_w) = (rect.height(), rect.width());
        let n_c = sel.channel_count();
        let bps = self.bytes_per_sample;
        let plane_bytes = out_h as usize * out_w as usize * bps;
        let want = n_c as usize * plane_bytes;

        // One read for every channel at once, when the array's axis order puts
        // C outside both spatial axes - which is every TCZYX and CYX store, so
        // in practice all of them. The subset comes back already planar, so an
        // N-channel region costs one region read and no assembly rather than N
        // calls and N plane copies. A single-channel array with no C axis takes
        // the same path for the same reason: the read *is* the answer.
        //
        // The two paths return the same bytes by construction. The block read
        // differs from the per-channel one only in the C extent, and every
        // other axis is pinned to size 1 in both, so the block is the
        // concatenation of the planes the loop would have fetched.
        let data = if self.channels_are_planar_contiguous()
            || (self.layout.c_pos.is_none() && n_c == 1)
        {
            let mut block = self.retrieve_channel_block(
                sel.plane.t, sel.c.0, n_c, sel.plane.z, y0, y1, x0, x1,
            )?;
            if block.len() < want {
                return Err(Error::InvalidFormat(format!(
                    "OME-Zarr channel block is {} bytes, expected {want}",
                    block.len()
                )));
            }
            block.truncate(want);
            block
        } else {
            let mut data = petunia_core::array::zeroed(want);
            for ci in 0..n_c {
                let plane = self.retrieve_channel_block(
                    sel.plane.t, sel.c.0 + ci, 1, sel.plane.z, y0, y1, x0, x1,
                )?;
                if plane.len() < plane_bytes {
                    return Err(Error::InvalidFormat(format!(
                        "OME-Zarr plane is {} bytes, expected {plane_bytes}",
                        plane.len()
                    )));
                }
                let off = ci as usize * plane_bytes;
                data[off..off + plane_bytes].copy_from_slice(&plane[..plane_bytes]);
            }
            data
        };
        // The store's order is the array's: with x declared before y each
        // plane arrives as columns, so it is turned to rows here.
        let data = if self.layout.x_pos < self.layout.y_pos {
            transpose_planes(&data, n_c as usize, out_h as usize, out_w as usize, bps)
        } else {
            data
        };

        let arr = Pixels::from_raw(
            data,
            [1, 1, out_h, out_w, n_c],
            ChannelStorage::Planar,
            self.info.sample_type,
        )?;
        Ok(arr.to_layout(layout))
    }

    fn decode_into(
        &self,
        rect: LevelRect,
        sel: Selection,
        layout: ChannelStorage,
        out: &mut [u8],
    ) -> Result<()> {
        let (y0, y1, x0, x1) = (rect.y0, rect.y1, rect.x0, rect.x1);
        let (out_h, out_w) = (rect.height(), rect.width());
        let n_c = sel.channel_count();
        let plane_bytes = out_h as usize * out_w as usize * self.bytes_per_sample;
        let want = n_c as usize * plane_bytes;
        if out.len() != want {
            return Err(Error::InvalidOperation {
                operation: "read_into",
                reason: format!("the buffer is {} bytes but the region is {want}", out.len()),
            });
        }
        if want == 0 {
            return Ok(());
        }
        // Direct decode into `out` whenever the array's C-order bytes already
        // match the caller's layout and sample width.
        if (layout == ChannelStorage::Planar || n_c == 1)
            && self.layout.x_pos > self.layout.y_pos
            && self.narrow.is_none()
        {
            let budget = petunia_core::concurrency::inner_parallelism();
            if self.channels_are_planar_contiguous() || (self.layout.c_pos.is_none() && n_c == 1) {
                let (starts, sizes) = self.subset_bounds(
                    sel.plane.t, sel.c.0, n_c, sel.plane.z, y0, y1, x0, x1,
                );
                self.array.read_into(&starts, &sizes, budget, out)?;
                petunia_kernels::swap::little_endian(out, self.bytes_per_sample);
                return Ok(());
            }
            for ci in 0..n_c {
                let (starts, sizes) = self.subset_bounds(
                    sel.plane.t, sel.c.0 + ci, 1, sel.plane.z, y0, y1, x0, x1,
                );
                let off = ci as usize * plane_bytes;
                self.array.read_into(&starts, &sizes, budget, &mut out[off..off + plane_bytes])?;
            }
            petunia_kernels::swap::little_endian(out, self.bytes_per_sample);
            return Ok(());
        }
        let decoded = self.decode(rect, sel, layout)?;
        petunia_core::backend::fill_from(out, decoded.as_slice())
    }

    /// Empties the level's chunk cache, when the caller opted into one, and
    /// drops the shard indexes its reads have kept.
    fn release(&self) {
        self.array.release();
    }
}

pub(super) fn build_axes(layout: &AxisLayout) -> Axes {
    Axes {
        z: AxisExtent::of(layout.size_z),
        c: AxisExtent::of(layout.size_c),
        t: AxisExtent::of(layout.size_t),
        dimension_order: dimension_order(layout),
    }
}

/// The order the non-spatial axes vary in, as [`DimensionOrder`] spells it.
///
/// The enum lists dimensions fastest-varying first, and a zarr array is
/// C-ordered, so the store's axis list has to be read back to front. A store
/// declaring `[t, c, z, y, x]` varies x fastest and t slowest, which is
/// `XYZCT`. Reading the list front to back names the reverse, and reporting one
/// fixed value names it for stores that do not have it. This reader did both,
/// calling every store `XYCZT` whatever its axes said.
///
/// An axis the store never declares has no position to sort by. Its extent is 1
/// so it cannot affect a read either way, and it is appended after the declared
/// ones in Z, C, T order.
pub(super) fn dimension_order(layout: &AxisLayout) -> DimensionOrder {
    let mut ranked = [('z', layout.z_pos), ('c', layout.c_pos), ('t', layout.t_pos)];
    // Declared axes first, innermost (so fastest-varying) first. `sort_by_key`
    // is stable, so the undeclared ones keep their listed order at the slow end.
    ranked.sort_by_key(|(_, pos)| match pos {
        Some(p) => (0isize, -(*p as isize)),
        None => (1isize, 0isize),
    });
    match (ranked[0].0, ranked[1].0, ranked[2].0) {
        ('z', 'c', 't') => DimensionOrder::XYZCT,
        ('z', 't', 'c') => DimensionOrder::XYZTC,
        ('c', 'z', 't') => DimensionOrder::XYCZT,
        ('c', 't', 'z') => DimensionOrder::XYCTZ,
        ('t', 'z', 'c') => DimensionOrder::XYTZC,
        _ => DimensionOrder::XYTCZ,
    }
}

/// Transpose raw bytes from the array's declared axis order into `(H, W, C)`
/// byte layout expected by `Image`. A region read returns bytes in
/// C-contiguous order following the declared axis order.
// Planar->interleaved transpose: the pixel/channel indices walk parallel
// `planes[ch][p]` slices against a running `dst` cursor, so explicit indexing
// is the natural form.
fn sample_type_from_zarr(dtype: DataType) -> Result<(SampleType, Option<Narrowing>)> {
    Ok(match dtype {
        DataType::UInt8 => (SampleType::U8, None),
        DataType::UInt16 => (SampleType::U16, None),
        DataType::UInt32 => (SampleType::U32, None),
        DataType::Int8 => (SampleType::I8, None),
        DataType::Int16 => (SampleType::I16, None),
        DataType::Int32 => (SampleType::I32, None),
        DataType::Float32 => (SampleType::F32, None),
        DataType::Float64 => (SampleType::F64, None),
        DataType::Int64 => (SampleType::I32, Some(Narrowing::I64ToI32)),
        DataType::UInt64 => (SampleType::U32, Some(Narrowing::U64ToU32)),
        _ => {
            return Err(Error::UnsupportedFormat(format!(
                "OME-Zarr dtype {} is not one this reader serves; it reads the \
                 8-, 16-, 32- and 64-bit signed and unsigned integers and the 32- and \
                 64-bit floats",
                dtype.v3_name()
            )));
        }
    })
}

/// Plane `z` of an image `image` planes deep, as an index into a level `own`
/// planes deep, which is the plane of the level that covers the same depth.
pub(super) fn plane_at_depth(z: u32, own: u32, image: u32) -> u32 {
    if own >= image {
        return z;
    }
    (u64::from(z) * u64::from(own) / u64::from(image)) as u32
}

/// `planes` planes of `w` columns of `h` samples each (x-major, as a store
/// that declares x before y holds them) as planes of `h` rows of `w` samples.
fn transpose_planes(data: &[u8], planes: usize, h: usize, w: usize, bps: usize) -> Vec<u8> {
    let plane = h * w * bps;
    let mut out = petunia_core::array::zeroed(planes * plane);
    for (src, dst) in data.chunks_exact(plane).zip(out.chunks_exact_mut(plane)) {
        for (y, row) in dst.chunks_exact_mut(w * bps).enumerate() {
            for (x, px) in row.chunks_exact_mut(bps).enumerate() {
                let at = (x * h + y) * bps;
                px.copy_from_slice(&src[at..at + bps]);
            }
        }
    }
    out
}
