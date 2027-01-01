// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Chunk-streaming writers for `.zarr` / `.ome.zarr` / `.ozx`.
//!
//! The [`super::write_ome_zarr_levels`] family materialises every pyramid
//! level as one uncompressed [`petunia_core::Volume`] in RAM and writes it in a
//! single region write. For whole-slide conversion that peak, tens of GB for a
//! level-0 brightfield plane, is the ceiling.
//!
//! These entry points invert the control flow. The caller declares each level's
//! shape ([`StreamShape`]) up front and supplies a `produce` closure that fills
//! one output chunk at a time. The writer walks the chunk grid, calls
//! `produce` for each chunk's region, and stores it immediately, so peak memory
//! is bounded to `threads x chunk` rather than a whole level. The chunk grid is
//! walked in parallel (`threads` workers over an atomic counter, the same shape
//! as [`petunia_core::par_tiles`]); each worker pins its inner codec
//! parallelism to 1 via [`petunia_core::concurrency::enter_worker`] so the
//! chunk-level fan-out owns the cores instead of stacking on top of the source
//! read's own parallelism.
//!
//! The unit of streaming is the outer chunk (the shard, when sharding is
//! on). Each worker writes a distinct outer chunk, meaning a distinct store
//! key, so concurrent region writes never contend, including
//! under the sharding codec, where an inner-chunk granularity would race on
//! the shared shard key.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use petunia_core::{Array, ChannelStorage, Note, Result, SampleType, WriteReport};
use serde_json::Value;
use petunia_zarr::{ArrayWriter, DirStore, WritableStore};

use super::ozx_pack::ZipWritingStore;
use super::{
    build_level_array, build_petunia_block, downsample, write_group_metadata, DownsampleMethod,
    EncodeOptions, OmeMeta, StreamShape, VolAxes, WrittenImage,
};

/// A closure that fills one output region on demand.
///
/// Given `(level, t, c, z, y, x)` half-open ranges, it returns the planar `(t,
/// c, z, y, x)`-order bytes for exactly that region (`len` = product of the
/// axis extents x `sample_type.bytes()`), its samples in the order of the
/// machine. Called concurrently from worker threads, so it must be `Sync`.
///
/// A `Volume` produced by `Level::read` already *is* this layout, so a source
/// backed by the reader API just returns `volume.data`.
pub trait ProduceChunk:
    Fn(
        usize,
        (u32, u32),
        (u32, u32),
        (u32, u32),
        (u32, u32),
        (u32, u32),
    ) -> Result<Vec<u8>> + Sync
{
}
impl<T> ProduceChunk for T where
    T: Fn(
            usize,
            (u32, u32),
            (u32, u32),
            (u32, u32),
            (u32, u32),
            (u32, u32),
        ) -> Result<Vec<u8>>
        + Sync
{
}

/// Stream a full OME-NGFF v0.5 hierarchy to a directory at `path`, one array
/// per level plus the root-group metadata.
///
/// `shapes` is one entry per pyramid level (level 0 first); `produce` supplies
/// each output chunk's pixels. Peak memory is bounded to `~threads x
/// outer-chunk` rather than a whole level.
pub fn write_ome_zarr_streaming<F>(
    path: &Path,
    shapes: &[StreamShape],
    produce: F,
    opts: &EncodeOptions,
    meta: &OmeMeta,
    threads: usize,
) -> Result<WriteReport>
where
    F: ProduceChunk,
{
    let store = open_fs_store(path)?;
    let notes = write_ome_zarr_streaming_into_store(store, shapes, produce, opts, meta, threads)?;
    Ok(WriteReport { notes })
}

/// Backing store-generic form of [`write_ome_zarr_streaming`], shared with the
/// `.ozx` path (which streams into a temporary filesystem store).
pub(crate) fn write_ome_zarr_streaming_into_store<F>(
    store: Arc<dyn WritableStore>,
    shapes: &[StreamShape],
    produce: F,
    opts: &EncodeOptions,
    meta: &OmeMeta,
    threads: usize,
) -> Result<Vec<Note>>
where
    F: ProduceChunk,
{
    validate_shapes(shapes)?;
    for (i, shape) in shapes.iter().enumerate() {
        let ax = VolAxes::from_stream(shape);
        let (array, arr_shape, chunk_shape) =
            build_level_array(store.clone(), &format!("/{i}"), ax, shape.sample_type, opts, None)?;
        stream_into_array(&array, &arr_shape, &chunk_shape, ax, i, &produce, threads)?;
    }
    let axes: Vec<VolAxes> = shapes.iter().map(VolAxes::from_stream).collect();
    let image = WrittenImage::single(axes, shapes[0].sample_type, meta.clone());
    write_group_metadata(store, "/", std::slice::from_ref(&image), meta, None)
}

/// Stream a single bare Zarr v3 array (no OME group) to `path`.
///
/// Mirrors [`super::write_zarr`]. With no `multiscales` to carry a physical
/// scale, the pixel size and magnification live in `attributes.petunia` on the
/// array itself (`ngff_carries_mpp = false`).
pub fn write_zarr_streaming<F>(
    path: &Path,
    shape: &StreamShape,
    produce: F,
    opts: &EncodeOptions,
    meta: Option<&OmeMeta>,
    threads: usize,
) -> Result<()>
where
    F: ProduceChunk,
{
    let store = open_fs_store(path)?;
    write_zarr_streaming_into_store(store, shape, produce, opts, meta, threads)
}

fn write_zarr_streaming_into_store<F>(
    store: Arc<dyn WritableStore>,
    shape: &StreamShape,
    produce: F,
    opts: &EncodeOptions,
    meta: Option<&OmeMeta>,
    threads: usize,
) -> Result<()>
where
    F: ProduceChunk,
{
    let attributes = meta.map(|m| {
        let mut attrs = serde_json::Map::new();
        let block = build_petunia_block(m, false);
        if !block.is_empty() {
            attrs.insert("petunia".to_string(), Value::Object(block));
        }
        attrs
    });
    let ax = VolAxes::from_stream(shape);
    let (array, arr_shape, chunk_shape) =
        build_level_array(store, "/", ax, shape.sample_type, opts, attributes.as_ref())?;
    stream_into_array(&array, &arr_shape, &chunk_shape, ax, 0, &produce, threads)
}

/// [`write_ome_zarr_streaming`] into an `.ozx` archive in a single pass. A zip
/// writing store appends every chunk's compressed bytes straight to the
/// archive as the codec produces them, so nothing is staged, with no in-RAM
/// `MemoryStore` for the whole-`Volume` path and no temporary on-disk store to
/// re-read.
///
/// The central directory (one small record per key) is written at the end.
/// This is valid only for the level-copy modes, because a write-only zip
/// cannot be read back and the Rebuild cascade requires that (see
/// [`write_ozx_rebuild_streaming`]).
pub fn write_ozx_streaming<F>(
    path: &Path,
    shapes: &[StreamShape],
    produce: F,
    opts: &EncodeOptions,
    meta: &OmeMeta,
    threads: usize,
) -> Result<WriteReport>
where
    F: ProduceChunk,
{
    let store = ZipWritingStore::create(path)?;
    let notes =
        write_ome_zarr_streaming_into_store(store.clone(), shapes, produce, opts, meta, threads)?;
    store.finalize()?;
    Ok(WriteReport { notes })
}

// ===================================================================
// Rebuild cascade - synthesise a pyramid by downsampling, streamed.
//
// Level 0 streams from `produce0` (the source). Each level i>0 is
// downsampled from level i-1 by reading that level back from the store
// per output chunk (bounded to ~factor x chunk, independent of pyramid
// depth). Downsampling directly from level 0 would instead need a
// `chunk x factor^i` source region per chunk - unbounded for deep
// levels (a single deep-level chunk can cover the whole of level 0).
// ===================================================================

/// Rebuild-stream an OME-NGFF hierarchy to a directory at `path`, taking level
/// 0 from `produce0` and downsampling deeper levels from the level above.
///
/// `factors` is the in-plane `(fy, fx)` step and `num_levels` the target level
/// count (the cascade stops early once an axis can no longer be halved).
#[expect(
    clippy::too_many_arguments,
    reason = "public entry point whose arguments are each an independent knob of the cascade"
)]
pub fn write_ome_zarr_rebuild_streaming<F>(
    path: &Path,
    level0: &StreamShape,
    num_levels: u32,
    factors: (u32, u32),
    method: DownsampleMethod,
    produce0: F,
    opts: &EncodeOptions,
    meta: &OmeMeta,
    threads: usize,
) -> Result<WriteReport>
where
    F: ProduceChunk,
{
    let store = open_fs_store(path)?;
    let notes = write_rebuild_into_store(
        store, level0, num_levels, factors, method, produce0, opts, meta, threads,
    )?;
    Ok(WriteReport { notes })
}

/// [`write_ome_zarr_rebuild_streaming`] into an `.ozx` archive.
///
/// Unlike the level-copy [`write_ozx_streaming`], the cascade must read prior
/// levels back, so this streams into a temporary filesystem store beside `path`
/// (a readable store) and then [`super::pack_to_ozx`] repacks it, because a
/// single-pass write-only zip cannot serve the readback.
#[expect(
    clippy::too_many_arguments,
    reason = "public entry point whose arguments are each an independent knob of the cascade"
)]
pub fn write_ozx_rebuild_streaming<F>(
    path: &Path,
    level0: &StreamShape,
    num_levels: u32,
    factors: (u32, u32),
    method: DownsampleMethod,
    produce0: F,
    opts: &EncodeOptions,
    meta: &OmeMeta,
    threads: usize,
) -> Result<WriteReport>
where
    F: ProduceChunk,
{
    let tmp_dir = tmp_store_dir(path);
    std::fs::create_dir_all(&tmp_dir).map_err(|e| {
        crate::error::Error::Io(std::io::Error::other(format!(
            "ozx rebuild: create temp store {}: {e}",
            tmp_dir.display()
        )))
    })?;
    let store = Arc::new(DirStore::new(&tmp_dir));
    let res = (|| {
        let notes = write_rebuild_into_store(
            store.clone(),
            level0,
            num_levels,
            factors,
            method,
            produce0,
            opts,
            meta,
            threads,
        )?;
        super::pack_to_ozx(path, store.as_ref())?;
        Ok(WriteReport { notes })
    })();
    let _ = std::fs::remove_dir_all(&tmp_dir);
    res
}

#[allow(clippy::too_many_arguments)]
fn write_rebuild_into_store<F>(
    store: Arc<dyn WritableStore>,
    level0: &StreamShape,
    num_levels: u32,
    factors: (u32, u32),
    method: DownsampleMethod,
    produce0: F,
    opts: &EncodeOptions,
    meta: &OmeMeta,
    threads: usize,
) -> Result<Vec<Note>>
where
    F: ProduceChunk,
{
    let sample_type = level0.sample_type;
    let (fy, fx) = factors;
    // A level is the one before it divided by the factors.
    if fy == 0 || fx == 0 {
        return Err(crate::error::Error::InvalidFormat(format!(
            "stream write: a downsample factor of 0 in ({fy}, {fx})"
        )));
    }

    // Level 0: stream 1:1 from the source producer.
    let ax0 = VolAxes::from_stream(level0);
    let (arr0, sh0, ch0) =
        build_level_array(store.clone(), "/0", ax0, sample_type, opts, None)?;
    stream_into_array(&arr0, &sh0, &ch0, ax0, 0, &produce0, threads)?;

    let mut axes = vec![ax0];
    let mut prev = arr0;
    let mut prev_ax = ax0;
    for i in 1..num_levels as usize {
        // Stop once a spatial axis can no longer be halved (matches the
        // whole-`Volume` Rebuild path, which breaks when a dim reaches 1).
        if prev_ax.h <= 1 || prev_ax.w <= 1 {
            break;
        }
        let new_h = (prev_ax.h as u64).div_ceil(fy as u64) as u32;
        let new_w = (prev_ax.w as u64).div_ceil(fx as u64) as u32;
        let ax_i = VolAxes {
            t: prev_ax.t,
            c: prev_ax.c,
            z: prev_ax.z,
            h: new_h,
            w: new_w,
        };
        let (arr_i, sh_i, ch_i) =
            build_level_array(store.clone(), &format!("/{i}"), ax_i, sample_type, opts, None)?;
        {
            let prev_ref = &prev;
            let produce_i = |_l: usize,
                             t: (u32, u32),
                             c: (u32, u32),
                             z: (u32, u32),
                             y: (u32, u32),
                             x: (u32, u32)|
             -> Result<Vec<u8>> {
                downsample_prev_region(
                    prev_ref,
                    prev_ax,
                    (fy, fx),
                    method,
                    sample_type,
                    t,
                    c,
                    z,
                    y,
                    x,
                )
            };
            stream_into_array(&arr_i, &sh_i, &ch_i, ax_i, i, &produce_i, threads)?;
        }
        axes.push(ax_i);
        prev = arr_i;
        prev_ax = ax_i;
    }

    let image = WrittenImage::single(axes, sample_type, meta.clone());
    write_group_metadata(store, "/", std::slice::from_ref(&image), meta, None)
}

/// The half-open ranges of a `(t, c, z, y, x)` box over an array's collapsed
/// axes (a degenerate `t`/`c`/`z` axis is dropped, matching
/// [`VolAxes::names`]).
fn collapsed_ranges(
    ax: VolAxes,
    t: (u32, u32),
    c: (u32, u32),
    z: (u32, u32),
    y: (u32, u32),
    x: (u32, u32),
) -> Vec<Range<u64>> {
    let mut r = Vec::with_capacity(5);
    if ax.has_t() {
        r.push(t.0 as u64..t.1 as u64);
    }
    if ax.has_c() {
        r.push(c.0 as u64..c.1 as u64);
    }
    if ax.has_z() {
        r.push(z.0 as u64..z.1 as u64);
    }
    r.push(y.0 as u64..y.1 as u64);
    r.push(x.0 as u64..x.1 as u64);
    r
}

/// Produce one output chunk of level i by reading the corresponding region of
/// level i-1 (`prev`) back from the store and downsampling it in-plane.
///
/// The output region is `[t, c, z, y, x]` in level-i coordinates; the source
/// region is that box scaled up by `factors` and clamped to level i-1's extent.
/// Only y and x scale, since a pyramid downsamples in-plane and never across
/// time, channels or focal planes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn downsample_prev_region(
    prev: &ArrayWriter,
    prev_ax: VolAxes,
    factors: (u32, u32),
    method: DownsampleMethod,
    sample_type: SampleType,
    t: (u32, u32),
    c: (u32, u32),
    z: (u32, u32),
    y: (u32, u32),
    x: (u32, u32),
) -> Result<Vec<u8>> {
    let (fy, fx) = factors;
    let sy = (y.0 * fy, (y.1 * fy).min(prev_ax.h));
    let sx = (x.0 * fx, (x.1 * fx).min(prev_ax.w));
    let ranges = collapsed_ranges(prev_ax, t, c, z, sy, sx);
    let start: Vec<u64> = ranges.iter().map(|r| r.start).collect();
    let size: Vec<u64> = ranges.iter().map(|r| r.end - r.start).collect();
    let mut raw = prev.reader().read(&start, &size, 1)?;
    petunia_kernels::swap::little_endian(&mut raw, sample_type.bytes());

    // Downsample each (t, c, z) plane of the retrieved planar box
    // independently. The buffer is planar in that order, so the plane count is
    // simply the product of the three non-spatial extents.
    let bps = sample_type.bytes();
    let sy_n = (sy.1 - sy.0) as usize;
    let sx_n = (sx.1 - sx.0) as usize;
    let plane_len = sy_n * sx_n * bps;
    let n_planes =
        (t.1 - t.0) as usize * (c.1 - c.0) as usize * (z.1 - z.0) as usize;
    let mut out = Vec::with_capacity(n_planes * plane_len / (fy as usize * fx as usize).max(1));
    for p in 0..n_planes {
        let plane = &raw[p * plane_len..(p + 1) * plane_len];
        let img = Array::from_raw(
            plane.to_vec(),
            [1, 1, sy_n as u32, sx_n as u32, 1],
            ChannelStorage::Interleaved,
            sample_type,
        )?;
        let small = downsample(&img, &[fy as u64, fx as u64], method)?;
        out.extend_from_slice(small.as_slice());
    }
    Ok(out)
}

// ===================================================================
// core chunk loop
// ===================================================================

/// Walk the outer-chunk grid of an already-built array and fill each chunk from
/// `produce`.
///
/// `arr_shape` / `chunk_shape` are in collapsed array order (the order of
/// `ax.names()`); the per-chunk subset is mapped back to full `(t, c, z, y, x)`
/// ranges for `produce`, with a dropped `t`, `c` or `z` axis pinned to `0..1`.
pub(crate) fn stream_into_array<F>(
    array: &ArrayWriter,
    arr_shape: &[u64],
    chunk_shape: &[u64],
    ax: VolAxes,
    level: usize,
    produce: &F,
    threads: usize,
) -> Result<()>
where
    F: ProduceChunk,
{
    let ndim = arr_shape.len();
    let names = ax.names();
    debug_assert_eq!(names.len(), ndim);
    // The unit fed to `produce` is one *spatial* outer tile spanning the whole
    // channel axis, not one chunk: a lossy source decodes a whole tile to yield
    // any channel, so reading one channel at a time would decode it C times. We
    // therefore step the `c` axis by its full extent (produce all channels in
    // one read) and let the single region write below fan the result
    // out to the configured per-channel chunks. Every other axis steps by its
    // outer-chunk size. Distinct spatial tiles never share a chunk key across
    // any axis, so the parallel writes stay contention-free.
    let step: Vec<u64> = (0..ndim)
        .map(|a| {
            if names[a] == "c" {
                arr_shape[a].max(1)
            } else {
                chunk_shape[a].max(1)
            }
        })
        .collect();
    let grid: Vec<u64> = arr_shape
        .iter()
        .zip(step.iter())
        .map(|(&s, &c)| s.div_ceil(c.max(1)))
        .collect();
    let total: u64 = grid.iter().product();
    if total == 0 {
        return Ok(());
    }

    let run_one = |ci: u64| -> Result<()> {
        // Decode the linear tile index into per-axis (start, len), row-major
        // with the last axis fastest, clamping the final tile to the array
        // bound.
        let mut rem = ci;
        let mut starts = vec![0u64; ndim];
        let mut lens = vec![0u64; ndim];
        for axis in (0..ndim).rev() {
            let g = grid[axis].max(1);
            let idx = rem % g;
            rem /= g;
            let start = idx * step[axis];
            starts[axis] = start;
            lens[axis] = step[axis].min(arr_shape[axis] - start);
        }
        // Map the collapsed-axis subset back to full (t, c, z, y, x) ranges. A
        // dropped axis (t == 1, c == 1 or z == 1, absent from names) stays
        // 0..size, i.e. 0..1.
        let mut t_r = (0u32, ax.t);
        let mut c_r = (0u32, ax.c);
        let mut z_r = (0u32, ax.z);
        let mut y_r = (0u32, 0u32);
        let mut x_r = (0u32, 0u32);
        for axis in 0..ndim {
            let s = starts[axis] as u32;
            let e = s + lens[axis] as u32;
            match names[axis] {
                "t" => t_r = (s, e),
                "c" => c_r = (s, e),
                "z" => z_r = (s, e),
                "y" => y_r = (s, e),
                "x" => x_r = (s, e),
                _ => {}
            }
        }

        let mut bytes = produce(level, t_r, c_r, z_r, y_r, x_r)?;
        petunia_kernels::swap::little_endian(&mut bytes, array.meta().element_size());
        array.write_region(&starts, &lens, &bytes, 1)
    };

    let threads = threads.max(1);
    if threads == 1 {
        for ci in 0..total {
            run_one(ci)?;
        }
        return Ok(());
    }

    let next = AtomicUsize::new(0);
    let err: Mutex<Option<crate::error::Error>> = Mutex::new(None);
    std::thread::scope(|scope| {
        let work = || {
            // This worker owns the chunk-level parallelism; keep each
            // source read + codec single-threaded so the two don't stack.
            petunia_core::concurrency::enter_worker(1);
            loop {
                if err.lock().expect("stream err lock").is_some() {
                    break;
                }
                let ci = next.fetch_add(1, Ordering::Relaxed) as u64;
                if ci >= total {
                    break;
                }
                if let Err(e) = run_one(ci) {
                    let mut slot = err.lock().expect("stream err lock");
                    if slot.is_none() {
                        *slot = Some(e);
                    }
                    break;
                }
            }
        };
        // Joined one by one, as the scope's own wait for them uses on macOS a
        // semaphore of this thread, which a child forked by it does not
        // inherit: a conversion in the child would end it. A panic of one is
        // raised again once all are joined, or the scope would wait for the
        // rest that same way.
        let workers: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
        if let Some(panic) = join_every(workers) {
            std::panic::resume_unwind(panic);
        }
    });
    match err.into_inner().expect("stream err lock") {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Wait for every worker to end, and give the panic of the first that ended
/// in one.
fn join_every<T>(workers: Vec<std::thread::ScopedJoinHandle<'_, T>>) -> Option<Box<dyn std::any::Any + Send>> {
    let mut first = None;
    for worker in workers {
        if let Err(panic) = worker.join() {
            first.get_or_insert(panic);
        }
    }
    first
}

/// Consistency checks across pyramid levels, matching the whole-`Volume` path.
/// The channel count, the Z depth (levels downsample in-plane only) and the
/// dtype must all agree.
fn validate_shapes(shapes: &[StreamShape]) -> Result<()> {
    let head = shapes.first().ok_or_else(|| {
        crate::error::Error::InvalidFormat("stream write: empty pyramid".into())
    })?;
    for (i, s) in shapes.iter().enumerate() {
        if s.sample_type != head.sample_type {
            return Err(crate::error::Error::InvalidFormat(format!(
                "level {i} sample_type {} != level 0 {}",
                s.sample_type.name(),
                head.sample_type.name(),
            )));
        }
        if s.channels != head.channels {
            return Err(crate::error::Error::InvalidFormat(format!(
                "level {i} has {} channels, level 0 has {}",
                s.channels, head.channels,
            )));
        }
        if s.depth != head.depth {
            return Err(crate::error::Error::InvalidFormat(format!(
                "level {i} has {} Z planes, level 0 has {}; pyramid levels must \
                 share a Z depth (levels downsample in-plane only)",
                s.depth, head.depth,
            )));
        }
    }
    Ok(())
}

/// Create `path` as a directory and open a filesystem store rooted there.
pub(crate) fn open_fs_store(path: &Path) -> Result<Arc<DirStore>> {
    std::fs::create_dir_all(path).map_err(|e| {
        crate::error::Error::Io(std::io::Error::other(format!(
            "create dir {}: {e}",
            path.display()
        )))
    })?;
    Ok(Arc::new(DirStore::new(path)))
}

/// A sibling temp-store directory for the `.ozx` streaming path.
///
/// Kept beside the output (same filesystem) and stamped with the pid so
/// concurrent conversions of different files don't collide.
pub(crate) fn tmp_store_dir(path: &Path) -> PathBuf {
    let pid = std::process::id();
    let stem = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "ozx".to_string());
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    let name = format!(".{stem}.{pid}.tmp-store");
    match parent {
        Some(p) => p.join(name),
        None => PathBuf::from(name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    /// A worker that ends in a panic does not cut short the wait for the
    /// others. When its panic is handed over, each of them has ended.
    #[test]
    fn a_panic_is_handed_over_once_every_worker_has_ended() {
        let ended = AtomicBool::new(false);
        let mut seen = None;
        std::thread::scope(|scope| {
            let workers = vec![
                scope.spawn(|| std::panic::resume_unwind(Box::new("the first worker's"))),
                scope.spawn(|| {
                    std::thread::sleep(std::time::Duration::from_millis(200));
                    ended.store(true, Ordering::SeqCst);
                }),
            ];
            let panic = join_every(workers);
            seen = Some((ended.load(Ordering::SeqCst), panic.and_then(|p| p.downcast::<&str>().ok())));
        });
        assert_eq!(seen, Some((true, Some(Box::new("the first worker's")))));
    }
}
