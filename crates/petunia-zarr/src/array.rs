// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! An array in a store, and reads of a region of it.
//!
//! A read finds the chunks under the region, or for a sharded array the
//! inner chunks, through each shard's index. A chunk the region covers whole,
//! at a contiguous place in the answer, decodes straight into it; any other
//! decodes into the thread's buffer and its part under the region is copied
//! a row at a time. A chunk the store does not hold reads as the fill value.
//! Chunks decode on up to the threads the caller allows, each chunk a unit of
//! work the threads take as they come to it.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use petunia_core::{Error, Result};
use serde_json::Value;

use crate::cache::{CacheMode, ChunkCache};
use crate::codec::CodecChain;
use crate::dtype::DataType;
use crate::meta::ArrayMeta;
use crate::store::Store;
use petunia_kernels::pool::{Block, Blocks};

/// The page size the answer's zeroing is split at.
const PAGE: usize = 4096;

/// The index entry of an inner chunk a shard does not hold.
const ABSENT: u64 = u64::MAX;

/// An array, with its metadata and the store and key prefix its values are
/// under.
///
/// ```
/// # fn main() -> petunia_core::Result<()> {
/// use std::sync::Arc;
/// use petunia_zarr::{Array, DirStore};
///
/// // A 4 x 6 array of bytes in chunks of 2 x 4, uncompressed, two chunks written.
/// let dir = std::env::temp_dir().join(format!("petunia-zarr-doc-{}", std::process::id()));
/// std::fs::create_dir_all(dir.join("a/c/0"))?;
/// std::fs::write(dir.join("a/zarr.json"), r#"{"zarr_format": 3, "node_type": "array", "shape": [4, 6],
///     "data_type": "uint8", "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 4]}},
///     "chunk_key_encoding": {"name": "default"}, "fill_value": 9, "codecs": [{"name": "bytes"}]}"#)?;
/// std::fs::write(dir.join("a/c/0/0"), [0, 1, 2, 3, 10, 11, 12, 13])?;
/// std::fs::write(dir.join("a/c/0/1"), [4, 5, 0, 0, 14, 15, 0, 0])?;
///
/// let array = Array::open(Arc::new(DirStore::new(&dir)), "a")?;
/// // Two rows across both chunks, and a row of the chunks not written, the fill.
/// assert_eq!(array.read(&[0, 1], &[2, 5], 1)?, [1, 2, 3, 4, 5, 11, 12, 13, 14, 15]);
/// assert_eq!(array.read(&[2, 0], &[1, 6], 1)?, [9; 6]);
/// # Ok(()) }
/// ```
#[derive(Clone)]
pub struct Array {
    store: Arc<dyn Store>,
    /// The keys' prefix, empty or ending in `/`.
    prefix: String,
    meta: ArrayMeta,
    cache: Option<Arc<ChunkCache>>,
    /// The shard indexes this handle has read, for an array opened to be
    /// read. None for a writer's view of its own array, whose shards change
    /// under it.
    indexes: Option<Arc<ShardIndexes>>,
}

/// The indexes of the shards a handle has lately read.
///
/// A read of a sharded array needs each shard's index before it can find a
/// chunk, and a walk over a level reads the same few shards again and again:
/// without this every read asks the store for the shard's size and its index
/// anew, which over a network is a round trip or two a read.
///
/// Held to [`ShardIndexes::BUDGET`] bytes in all, emptied when a new index
/// would pass it, so a handle stays small however long it lives. A shard the
/// store does not hold is not remembered, so one that appears later is seen;
/// one rewritten after it was read is not, as a handle reads a store that
/// stays as it was opened.
#[derive(Default)]
struct ShardIndexes {
    held: Mutex<ShardIndexMap>,
}

#[derive(Default)]
struct ShardIndexMap {
    map: HashMap<String, ShardIndex>,
    order: VecDeque<String>,
    bytes: usize,
}

/// A shard's index: the `(offset, length)` pairs of its inner chunks.
type ShardIndex = Arc<Vec<u64>>;

impl ShardIndexes {
    /// The most bytes of index one handle keeps.
    const BUDGET: usize = 4 * 1024 * 1024;

    fn get(&self, key: &str) -> Option<ShardIndex> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner).map.get(key).cloned()
    }

    fn put(&self, key: &str, index: &ShardIndex) {
        let bytes = 8 * index.len();
        if bytes > Self::BUDGET {
            return;
        }
        let mut evicted: Vec<ShardIndex> = Vec::new();
        {
            let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
            if held.map.contains_key(key) {
                return;
            }
            while held.bytes + bytes > Self::BUDGET {
                let Some(old_key) = held.order.pop_front() else {
                    break;
                };
                if let Some(old_index) = held.map.remove(&old_key) {
                    held.bytes = held.bytes.saturating_sub(8 * old_index.len());
                    evicted.push(old_index);
                }
            }
            let owned = key.to_string();
            held.map.insert(owned.clone(), Arc::clone(index));
            held.order.push_back(owned);
            held.bytes += bytes;
        }
        drop(evicted);
    }

    fn clear(&self) {
        let dropped = {
            let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
            held.order.clear();
            held.bytes = 0;
            std::mem::take(&mut held.map)
        };
        drop(dropped);
    }
}

impl std::fmt::Debug for Array {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Array").field("prefix", &self.prefix).field("meta", &self.meta).finish_non_exhaustive()
    }
}

/// One decode a read makes, of a chunk or of an inner chunk of a shard.
struct Unit {
    key: String,
    /// The inner chunk's bytes in the shard, or `None` for a whole value.
    range: Option<(u64, u64)>,
    /// Whether the store holds it; a unit it does not reads as the fill.
    present: bool,
    /// The chunk's first element along each axis.
    origin: Vec<u64>,
}

/// Where a read's answer goes, given by the region's start and size and the
/// answer's strides.
struct Region<'a> {
    start: &'a [u64],
    size: &'a [u64],
    /// Bytes between neighbours along each axis of the answer.
    stride: Vec<usize>,
}

impl Array {
    /// The array whose metadata is `zarr.json` or `.zarray` under `path`
    /// (empty for the store's root).
    ///
    /// # Errors
    ///
    /// No metadata there, a document that does not parse, and the errors of
    /// [`ArrayMeta::from_v3`] and [`ArrayMeta::from_v2`].
    pub fn open(store: Arc<dyn Store>, path: &str) -> Result<Self> {
        let prefix = prefix_of(path);
        let parse = |bytes: &[u8], key: &str| -> Result<Value> {
            serde_json::from_slice(bytes).map_err(|e| Error::InvalidFormat(format!("zarr {key}: {e}")))
        };
        let v3 = format!("{prefix}zarr.json");
        if let Some(bytes) = store.get(&v3)? {
            let meta = ArrayMeta::from_v3(&parse(&bytes, &v3)?)?;
            return Ok(Array { store, prefix, meta, cache: None, indexes: Some(Arc::default()) });
        }
        let v2 = format!("{prefix}.zarray");
        if let Some(bytes) = store.get(&v2)? {
            let meta = ArrayMeta::from_v2(&parse(&bytes, &v2)?)?;
            return Ok(Array { store, prefix, meta, cache: None, indexes: Some(Arc::default()) });
        }
        Err(Error::InvalidFormat(format!("zarr: no array metadata at {path:?}")))
    }

    /// The array `meta` describes, its values under `path` of `store`.
    pub fn from_meta(store: Arc<dyn Store>, path: &str, meta: ArrayMeta) -> Self {
        Array { store, prefix: prefix_of(path), meta, cache: None, indexes: None }
    }

    /// The array with `cache` keeping the chunks its reads decode, or with
    /// none.
    pub fn with_cache(mut self, cache: Option<Arc<ChunkCache>>) -> Self {
        self.cache = cache;
        self
    }

    /// The chunk cache, if the array has one.
    pub fn cache(&self) -> Option<&Arc<ChunkCache>> {
        self.cache.as_ref()
    }

    /// Drop what the handle keeps between reads: the chunks of its cache, if
    /// it has one, and the shard indexes it has read.
    pub fn release(&self) {
        if let Some(cache) = &self.cache {
            cache.clear();
        }
        if let Some(indexes) = &self.indexes {
            indexes.clear();
        }
    }

    /// The array's metadata.
    pub fn meta(&self) -> &ArrayMeta {
        &self.meta
    }

    /// The array's path in its store, empty for the root.
    pub fn path(&self) -> &str {
        self.prefix.trim_end_matches('/')
    }

    /// The store the array's values are in.
    pub fn store(&self) -> &Arc<dyn Store> {
        &self.store
    }

    /// The key of the chunk at grid position `idx`, a shard for a sharded
    /// array.
    pub fn chunk_key(&self, idx: &[u64]) -> String {
        format!("{}{}", self.prefix, self.meta.keys.key(idx))
    }

    /// The elements of the region `size` from `start`, in C order and
    /// little-endian bytes, decoded on up to `threads` threads.
    ///
    /// # Errors
    ///
    /// A region outside the array, and the errors of the store and the
    /// codecs.
    pub fn read(&self, start: &[u64], size: &[u64], threads: usize) -> Result<Vec<u8>> {
        let n = self.region_bytes(start, size)?;
        let mut out = petunia_kernels::mem::zeroed_on(n, self.clearing_threads(start, size, n, threads));
        self.read_region(start, size, threads, &mut out, true)?;
        Ok(out)
    }

    /// How many of `threads` clear the `n` bytes a read of the region returns:
    /// one for each chunk to decode, as they are awake for it.
    ///
    /// One alone clears less than 1 MiB. The caller mostly turns these planes
    /// into pixels in a second buffer as long, and an allocator gave both back
    /// to the system after each such read, so that the next got zeros that
    /// needed no clearing. Thumbnails of three chunks took 1.08 times as long
    /// when three threads cleared theirs all the same.
    fn clearing_threads(&self, start: &[u64], size: &[u64], n: usize, threads: usize) -> usize {
        if n < 1 << 20 {
            return 1;
        }
        let chunk = self.meta.codecs.sharding().map_or(&self.meta.chunk_shape, |s| &s.chunk_shape);
        let across = |a: usize| (start[a] + size[a]).div_ceil(chunk[a].max(1)) - start[a] / chunk[a].max(1);
        (0..size.len()).map(across).fold(1, u64::saturating_mul).min(threads as u64) as usize
    }

    /// [`Array::read`] into `out`, which holds exactly the region's bytes.
    ///
    /// # Errors
    ///
    /// As [`Array::read`], and an `out` of another length.
    pub fn read_into(&self, start: &[u64], size: &[u64], threads: usize, out: &mut [u8]) -> Result<()> {
        let n = self.region_bytes(start, size)?;
        if out.len() != n {
            return Err(Error::InvalidFormat(format!("zarr read: {} bytes given for a region of {n}", out.len())));
        }
        self.read_region(start, size, threads, out, false)
    }

    fn region_bytes(&self, start: &[u64], size: &[u64]) -> Result<usize> {
        let shape = &self.meta.shape;
        if start.len() != shape.len() || size.len() != shape.len() {
            return Err(Error::InvalidFormat(format!(
                "zarr read: a region of rank {} in an array of rank {}",
                start.len(),
                shape.len()
            )));
        }
        for a in 0..shape.len() {
            if start[a].checked_add(size[a]).is_none_or(|end| end > shape[a]) {
                return Err(Error::InvalidFormat(format!(
                    "zarr read: {}..+{} along axis {a} is outside the array's {}",
                    start[a], size[a], shape[a]
                )));
            }
        }
        size.iter()
            .try_fold(self.meta.element_size() as u64, |n, &s| n.checked_mul(s))
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| Error::InvalidFormat(format!("zarr read: a region of {size:?} is too large")))
    }

    /// Fill `out` with the region. When `out_zeroed` is true, absent zero-fill
    /// regions may be skipped because `out` is already zeroed.
    ///
    /// On one thread each chunk writes the answer directly. On several, a
    /// thread takes whole rows of chunks, or each chunk is lent its own
    /// rectangle of the answer, so none waits on another.
    fn read_region(&self, start: &[u64], size: &[u64], threads: usize, out: &mut [u8], out_zeroed: bool) -> Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        let elem = self.meta.element_size();
        let rank = size.len();
        let mut stride = vec![elem; rank];
        for a in (0..rank.saturating_sub(1)).rev() {
            stride[a] = stride[a + 1] * size[a + 1] as usize;
        }
        let region = Region { start, size, stride };
        let budget = threads.max(1);
        let (units, codecs, shape) = self.units(start, size, budget)?;
        let unit_bytes = shape.iter().product::<u64>() * elem as u64;
        let fill_is_zero = self.meta.fill.iter().all(|&b| b == 0);
        // Threads the chunks leave over go inside them, to the parts of a
        // chunk that decode apart.
        let threads = budget.min(units.len()).max(1);
        let ctx = Ctx {
            array: self,
            codecs,
            shape: &shape,
            region: &region,
            fill_is_zero,
            out_zeroed,
            spare: budget / threads,
        };
        let parts: Vec<Part> = units.iter().map(|u| ctx.part(u)).collect();
        if threads == 1 {
            for (u, part) in units.iter().zip(&parts) {
                ctx.unit(u, part, Dest::Whole(out))?;
            }
            return Ok(());
        }

        // A fresh answer's pages are first touched as it is written, and
        // threads faulting the same pages in at once retried those faults
        // several times over: a read of 48 MiB on eight threads took 85
        // thousand faults where one took 12. Chunks side by side in a row of
        // chunks share pages, so where the rows of chunks are enough to go
        // round, a thread takes a whole row of them, a band of the answer no
        // other thread writes. Otherwise each thread first zeroes a
        // page-aligned stretch of its own and the chunks are shared out one
        // by one, each writing its own row segments of the answer.
        // Chunks that share rows of the answer differ only from the innermost
        // axis along which the region meets more than one chunk; along every
        // axis after it they all hold the region whole.
        let split = (0..rank)
            .rev()
            .find(|&a| (start[a] + size[a] - 1) / shape[a] > start[a] / shape[a])
            .unwrap_or(0);
        let mut bands: Vec<Vec<usize>> = Vec::new();
        for (i, u) in units.iter().enumerate() {
            let starts_band = i == 0 || units[i - 1].origin[..split] != u.origin[..split];
            if starts_band {
                bands.push(Vec::new());
            }
            bands.last_mut().expect("a band for every unit").push(i);
        }
        // Bands are taken when no thread decodes more chunks that way than
        // it would with the chunks shared out one by one, which is when the
        // bands divide evenly between the threads they go to. Otherwise the
        // chunks are shared out one by one, each lent its own rectangle of
        // the answer.
        let band_threads = threads.min(bands.len());
        let widest = bands.iter().map(Vec::len).max().unwrap_or(1);
        let by_band = bands.len().div_ceil(band_threads) * widest;
        let by_chunk = units.len().div_ceil(threads);
        if bands.len() > 1
            && by_band <= by_chunk
            && let Some(slices) = band_slices(&bands, &parts, split, size, &region.stride, unit_bytes as usize, out)
        {
            let ctx = Ctx { spare: budget / band_threads, ..ctx };
            return self.read_bands(&ctx, &units, &parts, &bands, slices, band_threads);
        }
        // Chunks side by side write the same pages of the answer, so a freshly
        // zeroed answer's pages are first touched here, each by one thread,
        // and not by the threads that then write them.
        if out_zeroed {
            petunia_kernels::pool::for_range_into(out, 0, PAGE, petunia_kernels::pool::Grain::ONE, threads, |_, pages| {
                for page in pages.chunks_mut(PAGE) {
                    page[0] = 0;
                }
            });
        }
        // The answer in rows of its last axis, and each chunk's part of it
        // as blocks of those rows.
        let row = if rank >= 2 { region.stride[rank - 2] } else { out.len() };
        let blocks: Vec<Vec<Block>> = parts.iter().map(|part| blocks_of(part, elem, &region.stride)).collect();
        let stop = AtomicBool::new(false);
        let failed: Mutex<Option<Error>> = Mutex::new(None);
        let apart = petunia_kernels::pool::for_units_into_blocks(out, row, &blocks, threads, |i, dest| {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            if let Err(e) = ctx.unit(&units[i], &parts[i], Dest::Blocks(dest)) {
                failed.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(e);
                stop.store(true, Ordering::Relaxed);
            }
        });
        if !apart {
            return Err(Error::InvalidFormat("zarr read: chunks overlap".into()));
        }
        match failed.into_inner().unwrap_or_else(PoisonError::into_inner) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Decode each band into its own slice of the answer, a band to a thread
    /// at a time, the chunks' places in it counted from the slice's start.
    fn read_bands(
        &self,
        ctx: &Ctx<'_>,
        units: &[Unit],
        parts: &[Part],
        bands: &[Vec<usize>],
        slices: Vec<(usize, &mut [u8])>,
        threads: usize,
    ) -> Result<()> {
        let work: Vec<Mutex<Option<BandJob<'_, '_>>>> = bands.iter().zip(slices).map(|job| Mutex::new(Some(job))).collect();
        let stop = AtomicBool::new(false);
        let failed: Mutex<Option<Error>> = Mutex::new(None);
        petunia_kernels::pool::for_units(work.len(), threads, |k| {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            let next = work[k].lock().unwrap_or_else(PoisonError::into_inner).take();
            let Some((band, (start, slice))) = next else { return };
            for &i in band {
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                let mut part = parts[i].clone();
                part.at -= start;
                if let Err(e) = ctx.unit(&units[i], &part, Dest::Whole(slice)) {
                    failed.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(e);
                    stop.store(true, Ordering::Relaxed);
                    return;
                }
            }
        });
        match failed.into_inner().unwrap_or_else(PoisonError::into_inner) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// The decodes a read of the region makes, the chain they go through and
    /// the shape each yields.
    fn units(&self, start: &[u64], size: &[u64], threads: usize) -> Result<(Vec<Unit>, &CodecChain, Vec<u64>)> {
        let grid = &self.meta.chunk_shape;
        let mut units = Vec::new();
        let Some(sharding) = self.meta.codecs.sharding() else {
            for idx in grid_cover(start, size, grid, &vec![0; grid.len()], None) {
                let origin = idx.iter().zip(grid).map(|(i, c)| i * c).collect();
                units.push(Unit { key: self.chunk_key(&idx), range: None, present: true, origin });
            }
            return Ok((units, &self.meta.codecs, grid.clone()));
        };
        let inner = &sharding.chunk_shape;
        let per: Vec<u64> = grid.iter().zip(inner).map(|(s, i)| s / i).collect();
        let sidxs = grid_cover(start, size, grid, &vec![0; grid.len()], None);
        let shards: Vec<(String, Option<ShardIndex>)> = if sidxs.len() > 1 && threads > 1 {
            petunia_kernels::pool::map_units(sidxs.len(), threads, |i| {
                let key = self.chunk_key(&sidxs[i]);
                let index = self.shard_index(&key, &per, sharding)?;
                Ok((key, index))
            })
            .into_iter()
            .collect::<Result<Vec<_>>>()?
        } else {
            let mut out = Vec::with_capacity(sidxs.len());
            for sidx in &sidxs {
                let key = self.chunk_key(sidx);
                let index = self.shard_index(&key, &per, sharding)?;
                out.push((key, index));
            }
            out
        };
        for (sidx, (key, index)) in sidxs.iter().zip(shards) {
            let shard_origin: Vec<u64> = sidx.iter().zip(grid).map(|(i, c)| i * c).collect();
            for within in grid_cover(start, size, inner, &shard_origin, Some(&per)) {
                let origin: Vec<u64> = within.iter().zip(inner).zip(&shard_origin).map(|((w, c), o)| o + w * c).collect();
                let entry = index.as_ref().map(|ix| {
                    let i = ravel(&within, &per);
                    (ix[2 * i], ix[2 * i + 1])
                });
                let (present, range) = match entry {
                    Some((off, len)) if off != ABSENT || len != ABSENT => (true, Some((off, len))),
                    _ => (false, None),
                };
                units.push(Unit { key: key.clone(), range, present, origin });
            }
        }
        Ok((units, &sharding.codecs, inner.clone()))
    }

    /// The `(offset, length)` pairs of a shard's inner chunks in C order, or
    /// `None` when the store holds no such shard.
    fn shard_index(&self, key: &str, per: &[u64], sharding: &crate::codec::Sharding) -> Result<Option<ShardIndex>> {
        if let Some(index) = self.indexes.as_ref().and_then(|held| held.get(key)) {
            return Ok(Some(index));
        }
        let n: u64 = per.iter().product();
        let checksums = sharding.index_codecs.bytes.iter().filter(|c| **c == crate::codec::BytesCodec::Crc32c).count();
        if checksums != sharding.index_codecs.bytes.len() {
            return Err(Error::UnsupportedFormat("zarr shard index codecs other than bytes and crc32c".into()));
        }
        let len = 16 * n + 4 * checksums as u64;
        let at = if sharding.index_at_end {
            let Some(total) = self.store.size(key)? else {
                return Ok(None);
            };
            total.checked_sub(len).ok_or_else(|| {
                Error::InvalidFormat(format!("zarr shard {key}: {total} bytes cannot hold an index of {len}"))
            })?
        } else {
            0
        };
        let mut shape = per.to_vec();
        shape.push(2);
        // Made once the store has given the index, whose length bounds it.
        let mut bytes = Vec::new();
        let held = self.store.read(key, Some((at, len)), &mut |stored| {
            if stored.len() as u64 != len {
                return Err(Error::InvalidFormat(format!("zarr shard {key}: {} bytes stored for an index of {len}", stored.len())));
            }
            bytes = vec![0u8; 16 * n as usize];
            sharding.index_codecs.decode(stored, &shape, DataType::UInt64, &mut bytes)
        })?;
        if !held {
            return Ok(None);
        }
        let index: ShardIndex = Arc::new(bytes.as_chunks::<8>().0.iter().map(|b| u64::from_le_bytes(*b)).collect());
        if let Some(held) = &self.indexes {
            held.put(key, &index);
        }
        Ok(Some(index))
    }
}

/// A band's units, with its start in the answer and its slice of it.
type BandJob<'b, 'o> = (&'b Vec<usize>, (usize, &'o mut [u8]));

/// Where a unit's elements go, the whole answer or the unit's own row
/// segments of it, in order.
enum Dest<'a, 'b> {
    Whole(&'a mut [u8]),
    Segments(&'a mut [&'b mut [u8]]),
    /// The part's rows of the answer, lent to this unit alone.
    Blocks(&'a mut Blocks<'b>),
}

#[derive(Clone, Copy)]
struct Ctx<'a> {
    array: &'a Array,
    codecs: &'a CodecChain,
    shape: &'a [u64],
    region: &'a Region<'a>,
    fill_is_zero: bool,
    out_zeroed: bool,
    /// The threads each chunk's decode may use, the caller among them.
    spare: usize,
}

/// Thread-local buffers kept from one read to the next, for decoded chunks a
/// read covers in part and for stored bytes. Keeping up to two per thread
/// avoids lock contention across worker threads while supporting nested
/// `pool::with` calls (chunk decode + store read).
pub(crate) mod pool {
    use std::cell::RefCell;

    use petunia_core::{Error, Result};

    /// The most buffers kept per thread, and the most bytes one may hold to be kept.
    const KEEP_PER_THREAD: usize = 2;
    pub(crate) const KEEP_BYTES: usize = 8 << 20;

    thread_local! {
        static BUFS: RefCell<Vec<Vec<u8>>> = const { RefCell::new(Vec::new()) };
    }

    /// `n` zero bytes, which take no memory until they are written, or an
    /// error when there is no room for them, as for a chunk of a size that
    /// only a damaged `zarr.json` claims.
    pub(crate) fn zeroed(n: usize) -> Result<Vec<u8>> {
        if n > KEEP_BYTES {
            let mut room = Vec::<u8>::new();
            let fits = room.try_reserve_exact(n).is_ok();
            // Else the compiler may leave the unused allocation out.
            std::hint::black_box(&room);
            if !fits {
                return Err(Error::InvalidFormat(format!("a zarr chunk of {n} bytes does not fit in memory")));
            }
        }
        Ok(vec![0; n])
    }

    /// Call `f` with a buffer of `n` bytes, whose contents are unspecified.
    pub(crate) fn with<R>(n: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
        let mut buf = BUFS.with(|b| b.borrow_mut().pop()).unwrap_or_default();
        if buf.len() < n {
            buf.resize(n, 0);
        }
        let r = f(&mut buf[..n]);
        if buf.capacity() <= KEEP_BYTES {
            BUFS.with(|b| {
                let mut free = b.borrow_mut();
                if free.len() < KEEP_PER_THREAD {
                    free.push(buf);
                }
            });
        }
        r
    }
}

/// Where a unit's part goes and how it is laid out. `lo` is its first element
/// in the chunk, `ext` its extent and `at` its first byte in the answer, and
/// `straight` says whether it is the whole chunk at a contiguous place there,
/// and `merged` how many trailing axes, whole in both the chunk and the
/// answer, each row run also spans.
#[derive(Clone)]
struct Part {
    lo: Vec<u64>,
    ext: Vec<u64>,
    at: usize,
    straight: bool,
    merged: usize,
}

impl Ctx<'_> {
    /// The part of the unit's chunk under the region.
    fn part(&self, u: &Unit) -> Part {
        let rank = self.shape.len();
        let Region { start, size, stride } = self.region;
        let mut part = Part { lo: vec![0; rank], ext: vec![0; rank], at: 0, straight: true, merged: 0 };
        for a in 0..rank {
            let first = start[a].max(u.origin[a]);
            let end = (start[a] + size[a]).min(u.origin[a] + self.shape[a]);
            part.lo[a] = first - u.origin[a];
            part.ext[a] = end - first;
            part.at += (first - start[a]) as usize * stride[a];
            part.straight &= part.ext[a] == self.shape[a];
        }
        // Contiguous in the answer when every axis is either whole in it or
        // preceded only by axes of extent one.
        let ext = &part.ext;
        part.straight &= (0..rank).all(|a| ext[a] == size[a] || ext[..a].iter().all(|&e| e == 1));
        part.merged = (1..rank).rev().take_while(|&a| ext[a] == size[a] && ext[a] == self.shape[a]).count();
        part
    }

    fn unit(&self, u: &Unit, part: &Part, dest: Dest<'_, '_>) -> Result<()> {
        let chunk_bytes = self.shape.iter().product::<u64>() as usize * self.array.meta.element_size();
        if !u.present {
            return self.fill(part, dest);
        }
        if let Some(cache) = self.array.cache.as_ref().filter(|c| c.mode() == CacheMode::Decoded) {
            let chunk = match cache.get(&u.key, u.range) {
                Some(c) => c,
                None => {
                    let Some(chunk) = self.decoded(u, chunk_bytes)? else {
                        return self.fill(part, dest);
                    };
                    let c = Arc::new(chunk);
                    cache.insert(&u.key, u.range, Arc::clone(&c));
                    c
                }
            };
            self.place(&chunk, part, dest);
            return Ok(());
        }
        // A whole chunk at a contiguous place decodes straight into it.
        if part.straight {
            let dst: &mut [u8] = match dest {
                Dest::Whole(out) => &mut out[part.at..part.at + chunk_bytes],
                Dest::Segments(segs) => &mut segs[0][..],
                Dest::Blocks(blocks) => blocks.whole().expect("a straight part is one run of the answer"),
            };
            if !self.stored(u, &mut |stored| self.decode(stored, dst))? {
                return self.fill(part, Dest::Segments(&mut [dst]));
            }
            return Ok(());
        }
        if chunk_bytes > pool::KEEP_BYTES {
            let Some(chunk) = self.decoded(u, chunk_bytes)? else {
                return self.fill(part, dest);
            };
            self.place(&chunk, part, dest);
            return Ok(());
        }
        pool::with(chunk_bytes, |c| {
            if !self.stored(u, &mut |stored| self.decode(stored, c))? {
                return self.fill(part, dest);
            }
            self.place(c, part, dest);
            Ok(())
        })
    }

    /// The unit's chunk of `len` bytes in a buffer of its own, or `None` when
    /// the store has no such value. The buffer is made once the store has
    /// given bytes that can fill it, as an absent chunk needs none, and one
    /// whose bytes cannot decode to `len` is an error, whatever size its
    /// `zarr.json` claims.
    fn decoded(&self, u: &Unit, len: usize) -> Result<Option<Vec<u8>>> {
        let mut chunk = Vec::new();
        let held = self.stored(u, &mut |stored| {
            if self.codecs.most_decoded(stored).is_some_and(|most| most < len) {
                return Err(Error::InvalidFormat(format!(
                    "zarr chunk {}: the {} bytes stored cannot fill the {len} its metadata gives it",
                    u.key,
                    stored.len()
                )));
            }
            chunk = pool::zeroed(len)?;
            self.decode(stored, &mut chunk)
        })?;
        Ok(held.then_some(chunk))
    }

    /// Decode the unit's stored bytes into `buf`.
    fn decode(&self, stored: &[u8], buf: &mut [u8]) -> Result<()> {
        self.codecs.decode_split(stored, self.shape, self.array.meta.data_type, buf, self.spare)
    }

    /// Call `f` with the unit's stored bytes, through the encoded cache when
    /// there is one; `false` when the store holds no such value.
    fn stored(&self, u: &Unit, f: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<bool> {
        let store = &self.array.store;
        let Some(cache) = self.array.cache.as_ref().filter(|c| c.mode() == CacheMode::Encoded) else {
            return store.read(&u.key, u.range, f);
        };
        let stored = match cache.get(&u.key, u.range) {
            Some(v) => v,
            None => {
                let mut v = Vec::new();
                if !store.read(&u.key, u.range, &mut |stored| {
                    v.extend_from_slice(stored);
                    Ok(())
                })? {
                    return Ok(false);
                }
                let v = Arc::new(v);
                cache.insert(&u.key, u.range, Arc::clone(&v));
                v
            }
        };
        f(&stored)?;
        Ok(true)
    }

    /// Copy the part of a decoded chunk under the region into the answer.
    fn place(&self, chunk: &[u8], part: &Part, dest: Dest<'_, '_>) {
        let elem = self.array.meta.element_size();
        match dest {
            Dest::Whole(out) if part.straight => out[part.at..part.at + chunk.len()].copy_from_slice(chunk),
            Dest::Whole(out) => copy_part(chunk, self.shape, part, elem, out, &self.region.stride),
            Dest::Segments(segs) => {
                let mut segs = segs.iter_mut();
                let mut seg: &mut [u8] = &mut [];
                chunk_rows(self.shape, part, elem, |c, run| {
                    if seg.is_empty() {
                        seg = segs.next().expect("a segment for every row of the part");
                    }
                    let (head, tail) = std::mem::take(&mut seg).split_at_mut(run);
                    head.copy_from_slice(&chunk[c..c + run]);
                    seg = tail;
                });
            }
            Dest::Blocks(blocks) => {
                // The chunk's rows under the region, in the order the blocks
                // give the answer's.
                let cstride = c_strides(self.shape, elem);
                let base: usize = part.lo.iter().zip(&cstride).map(|(&l, &s)| l as usize * s).sum();
                let mut rows = Vec::new();
                for_rows(&part.ext, 0, elem, base, &cstride, |c, _| rows.push(c));
                let mut rows = rows.into_iter();
                blocks.for_runs(|run| {
                    let c = rows.next().expect("a row of the chunk for every run of the part");
                    run.copy_from_slice(&chunk[c..c + run.len()]);
                });
            }
        }
    }

    /// Write the fill value over the part of the answer, skipping zeroing when
    /// the fill is zero and the answer buffer is already zeroed.
    fn fill(&self, part: &Part, dest: Dest<'_, '_>) -> Result<()> {
        if self.fill_is_zero && self.out_zeroed {
            return Ok(());
        }
        let fill = &self.array.meta.fill;
        let fill_is_zero = self.fill_is_zero;
        let paint = |run: &mut [u8]| {
            if fill_is_zero {
                run.fill(0);
            } else if fill.len() == 1 {
                run.fill(fill[0]);
            } else {
                for e in run.chunks_exact_mut(fill.len()) {
                    e.copy_from_slice(fill);
                }
            }
        };
        match dest {
            Dest::Whole(out) => {
                for_rows(&part.ext, part.merged, fill.len(), part.at, &self.region.stride, |o, run| paint(&mut out[o..o + run]))
            }
            Dest::Segments(segs) => segs.iter_mut().for_each(|s| paint(s)),
            Dest::Blocks(blocks) => blocks.for_runs(paint),
        }
        Ok(())
    }
}

/// The part's place in the answer as blocks of rows of its last axis, one
/// block for each index of the axes before the last two.
fn blocks_of(part: &Part, elem: usize, stride: &[usize]) -> Vec<Block> {
    let rank = part.ext.len();
    if part.ext.contains(&0) {
        return Vec::new();
    }
    if rank < 2 {
        return vec![Block { at: part.at, run: part.ext.first().map_or(1, |&e| e as usize) * elem, rows: 1 }];
    }
    let (run, rows) = (part.ext[rank - 1] as usize * elem, part.ext[rank - 2] as usize);
    // One call for each index of the axes before the row axis.
    let mut blocks = Vec::new();
    for_rows(&part.ext[..rank - 1], 0, 1, part.at, stride, |at, _| blocks.push(Block { at, run, rows }));
    blocks
}

/// Call `f(offset, bytes)` for every row run of a part `ext` elements wide
/// that starts at `at` in an answer of strides `stride`. A run spans the last
/// axis and the `merged` axes before it, which the part holds whole.
pub(crate) fn for_rows(ext: &[u64], merged: usize, elem: usize, at: usize, stride: &[usize], mut f: impl FnMut(usize, usize)) {
    let rank = ext.len();
    if rank == 0 {
        f(at, elem);
        return;
    }
    if ext.contains(&0) {
        return;
    }
    let outer = rank - 1 - merged.min(rank - 1);
    let run = ext[outer..].iter().product::<u64>() as usize * elem;
    let mut idx = vec![0u64; outer];
    loop {
        let o = at + idx.iter().zip(stride).map(|(&i, &s)| i as usize * s).sum::<usize>();
        f(o, run);
        let mut a = outer;
        loop {
            if a == 0 {
                return;
            }
            a -= 1;
            idx[a] += 1;
            if idx[a] < ext[a] {
                break;
            }
            idx[a] = 0;
        }
    }
}

/// The answer cut into one slice per band, each with its start, when every
/// band's part of the answer is one contiguous run and the bands follow each
/// other in it; `None` otherwise.
fn band_slices<'o>(
    bands: &[Vec<usize>],
    parts: &[Part],
    split: usize,
    size: &[u64],
    stride: &[usize],
    unit_bytes: usize,
    out: &'o mut [u8],
) -> Option<Vec<(usize, &'o mut [u8])>> {
    let mut ranges = Vec::with_capacity(bands.len());
    for band in bands {
        let first = &parts[band[0]];
        if band.len() == 1 && first.straight {
            ranges.push((first.at, unit_bytes));
            continue;
        }
        let pre = &first.ext[..split];
        // Whole along every axis from `split` on, which the band's chunks
        // tile, and contiguous over the axes before it.
        let contiguous = (0..split).all(|a| pre[a] == size[a] || pre[..a].iter().all(|&e| e == 1));
        if !contiguous {
            return None;
        }
        let len = pre.iter().product::<u64>() as usize * if split == 0 { 0 } else { stride[split - 1] };
        let len = if split == 0 { stride.first().map_or(0, |s| s * size[0] as usize) } else { len };
        // The band starts where its first chunk's first row does, at index
        // `split` zero.
        let start = band.iter().map(|&i| parts[i].at).min()?;
        ranges.push((start, len));
    }
    let mut slices = Vec::with_capacity(ranges.len());
    let mut rest: &mut [u8] = out;
    let mut pos = 0usize;
    for (start, len) in ranges {
        let skip = start.checked_sub(pos)?;
        let (_, tail) = std::mem::take(&mut rest).split_at_mut(skip);
        if len > tail.len() {
            return None;
        }
        let (slice, tail) = tail.split_at_mut(len);
        slices.push((start, slice));
        rest = tail;
        pos = start + len;
    }
    Some(slices)
}

/// Call `f(offset, bytes)` for every row run of `part` in a decoded chunk of
/// `shape`, in the order [`for_rows`] gives the answer's.
fn chunk_rows(shape: &[u64], part: &Part, elem: usize, f: impl FnMut(usize, usize)) {
    let cstride = c_strides(shape, elem);
    let base: usize = part.lo.iter().zip(&cstride).map(|(&l, &s)| l as usize * s).sum();
    for_rows(&part.ext, part.merged, elem, base, &cstride, f);
}

/// The bytes between neighbours along each axis of a C-order block of `shape`.
pub(crate) fn c_strides(shape: &[u64], elem: usize) -> Vec<usize> {
    let rank = shape.len();
    let mut st = vec![elem; rank];
    for a in (0..rank.saturating_sub(1)).rev() {
        st[a] = st[a + 1] * shape[a + 1] as usize;
    }
    st
}

/// Copy `part` of a decoded chunk of `shape` into the answer, a row run at a
/// time, the chunk's runs walked in step with the answer's.
fn copy_part(chunk: &[u8], shape: &[u64], part: &Part, elem: usize, out: &mut [u8], stride: &[usize]) {
    let cstride = c_strides(shape, elem);
    let base: usize = part.lo.iter().zip(&cstride).map(|(&l, &s)| l as usize * s).sum();
    let ext = &part.ext;
    let outer = ext.len().saturating_sub(1 + part.merged.min(ext.len().saturating_sub(1)));
    let mut idx = vec![0u64; outer];
    for_rows(ext, part.merged, elem, part.at, stride, |o, run| {
        let c = base + idx.iter().zip(&cstride).map(|(&i, &s)| i as usize * s).sum::<usize>();
        out[o..o + run].copy_from_slice(&chunk[c..c + run]);
        // Step the chunk index as `for_rows` steps the answer's.
        let mut a = outer;
        while a > 0 {
            a -= 1;
            idx[a] += 1;
            if idx[a] < ext[a] {
                break;
            }
            idx[a] = 0;
        }
    });
}

/// The grid positions, in C order, of the cells `cell` wide that the region
/// meets, counted from `origin`; with `limit`, only those below it.
pub(crate) fn grid_cover(start: &[u64], size: &[u64], cell: &[u64], origin: &[u64], limit: Option<&[u64]>) -> Vec<Vec<u64>> {
    let rank = cell.len();
    if size.contains(&0) {
        return Vec::new();
    }
    let mut lo = vec![0u64; rank];
    let mut hi = vec![0u64; rank];
    for a in 0..rank {
        if start[a] + size[a] <= origin[a] {
            return Vec::new();
        }
        let s = start[a].max(origin[a]) - origin[a];
        let e = start[a] + size[a] - origin[a];
        lo[a] = s / cell[a];
        hi[a] = (e - 1) / cell[a];
        if let Some(l) = limit {
            hi[a] = hi[a].min(l[a] - 1);
        }
        if lo[a] > hi[a] {
            return Vec::new();
        }
    }
    let mut out = Vec::new();
    let mut idx = lo.clone();
    loop {
        out.push(idx.clone());
        let mut a = rank;
        loop {
            if a == 0 {
                return out;
            }
            a -= 1;
            idx[a] += 1;
            if idx[a] <= hi[a] {
                break;
            }
            idx[a] = lo[a];
        }
    }
}

/// The C-order position of `idx` in a grid `shape` wide.
pub(crate) fn ravel(idx: &[u64], shape: &[u64]) -> usize {
    idx.iter().zip(shape).fold(0u64, |n, (&i, &s)| n * s + i) as usize
}

pub(crate) fn prefix_of(path: &str) -> String {
    let p = path.trim_matches('/');
    if p.is_empty() { String::new() } else { format!("{p}/") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_cover_finds_the_cells_a_region_meets() {
        assert_eq!(grid_cover(&[3, 0], &[4, 2], &[4, 4], &[0, 0], None), vec![vec![0, 0], vec![1, 0]]);
        assert_eq!(grid_cover(&[0], &[4], &[4], &[0], None), vec![vec![0]]);
        assert!(grid_cover(&[0], &[0], &[4], &[0], None).is_empty());
        // Inner cells of a shard at 8 that is 2 cells of 4 wide.
        assert_eq!(grid_cover(&[6], &[10], &[4], &[8], Some(&[2])), vec![vec![0], vec![1]]);
        assert_eq!(grid_cover(&[13], &[1], &[4], &[8], Some(&[2])), vec![vec![1]]);
        assert!(grid_cover(&[0], &[8], &[4], &[8], Some(&[2])).is_empty());
    }

    /// A read of `[0..8, 0..8]` of a 512 x 512 array of bytes whose metadata
    /// claims `chunk` and `codecs`, and whose store holds `stored` as its
    /// first chunk.
    fn crafted(chunk: [u64; 2], codecs: &str, stored: Option<&[u8]>, cached: bool) -> Result<Vec<u8>> {
        let store = crate::MemStore::new();
        let meta = format!(
            r#"{{"zarr_format": 3, "node_type": "array", "shape": [512, 512], "data_type": "uint8",
            "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": {chunk:?}}}}},
            "chunk_key_encoding": {{"name": "default"}}, "fill_value": 7, "codecs": [{codecs}]}}"#
        );
        crate::WritableStore::set(&store, "zarr.json", meta.as_bytes())?;
        if let Some(stored) = stored {
            crate::WritableStore::set(&store, "c/0/0", stored)?;
        }
        let cache = cached.then(|| Arc::new(ChunkCache::new(CacheMode::Decoded, 1 << 20)));
        Array::open(Arc::new(store), "")?.with_cache(cache).read(&[0, 0], &[8, 8], 1)
    }

    fn sharded(inner: [u64; 2], index_at: &str) -> String {
        format!(
            r#"{{"name": "sharding_indexed", "configuration": {{"chunk_shape": {inner:?}, "codecs": [{{"name": "bytes"}}],
            "index_codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}}], "index_location": "{index_at}"}}}}"#
        )
    }

    /// A chunk the store does not hold takes no memory, whatever size the
    /// metadata gives it. No machine has room for this one.
    #[test]
    fn an_absent_chunk_is_filled_without_a_buffer() {
        for cached in [false, true] {
            assert_eq!(crafted([1 << 31, 1 << 31], r#"{"name": "bytes"}"#, None, cached).unwrap(), [7; 64]);
        }
    }

    #[test]
    fn metadata_that_claims_too_much_is_an_error() {
        let bytes = r#"{"name": "bytes"}"#;
        let refused = |chunk, codecs: &str, stored: &[u8]| {
            [false, true].map(|cached| crafted(chunk, codecs, Some(stored), cached).unwrap_err().to_string())
        };
        // Stored bytes that cannot decode to the chunk are refused before a
        // buffer is asked for, whatever codec they are in.
        let zstd = r#"{"name": "bytes"}, {"name": "zstd", "configuration": {"level": 3, "checksum": false}}"#;
        let gzip = r#"{"name": "bytes"}, {"name": "gzip", "configuration": {"level": 1}}"#;
        let blosc = r#"{"name": "bytes"}, {"name": "blosc", "configuration": {"cname": "lz4", "clevel": 5, "shuffle": "noshuffle", "blocksize": 0}}"#;
        let transposed = r#"{"name": "transpose", "configuration": {"order": [1, 0]}}, {"name": "bytes"}, {"name": "crc32c"}"#;
        let frame = petunia_blosc::encode(&[1; 64], &petunia_blosc::Options {
            compressor: petunia_blosc::Compressor::Lz4,
            level: 5,
            shuffle: petunia_blosc::Shuffle::None,
            typesize: 1,
            block_size: 0,
        });
        for (codecs, stored) in [(bytes, &[1u8; 64][..]), (zstd, &[1; 64]), (gzip, &[1; 64]), (blosc, &frame), (transposed, &[1; 64])] {
            for said in refused([1 << 31, 1 << 31], codecs, stored) {
                assert!(said.contains("stored cannot fill"), "{codecs}: {said}");
            }
        }
        assert!(pool::zeroed(usize::MAX / 2).unwrap_err().to_string().contains("does not fit in memory"));
        for said in refused([1 << 32, 1 << 32], bytes, &[1; 64]) {
            assert!(said.contains("is too large"), "{said}");
        }
        // 2^56 inner chunks, whose index the store does not hold, then a
        // number of them that wraps to none.
        for index_at in ["start", "end"] {
            for said in refused([1 << 28, 1 << 28], &sharded([1, 1], index_at), &[1; 64]) {
                assert!(said.contains("64 bytes"), "{said}");
            }
            for said in refused([1 << 62, 4], &sharded([1, 1], index_at), &[1; 64]) {
                assert!(said.contains("too large"), "{said}");
            }
        }
    }

    /// A chunk of 16 MiB that holds one value throughout is a few hundred
    /// bytes in any codec, and still reads, with and without the cache whose
    /// chunks get buffers of their own.
    #[test]
    fn a_large_chunk_of_one_value_still_decodes() {
        use crate::codec::{Blosc, BloscShuffleMode, BytesCodec, ToBytes};
        let side = 4096u64;
        let blank = vec![5u8; (side * side) as usize];
        let blosc = |cname: &str| BytesCodec::Blosc(Blosc { cname: cname.into(), clevel: 5, shuffle: BloscShuffleMode::Shuffle, typesize: Some(1), blocksize: 0 });
        for bytes in [
            vec![BytesCodec::Zstd { level: 3, checksum: false }],
            vec![BytesCodec::Zstd { level: 19, checksum: true }, BytesCodec::Crc32c],
            vec![BytesCodec::Gzip { level: 9 }],
            vec![BytesCodec::Zlib { level: 9 }],
            vec![blosc("zstd")],
            vec![blosc("lz4")],
            vec![BytesCodec::Zstd { level: 3, checksum: false }, BytesCodec::Gzip { level: 9 }],
        ] {
            let chain = CodecChain { transpose: None, to_bytes: ToBytes::Bytes(None), bytes };
            let stored = chain.encode(&blank, DataType::UInt8).unwrap();
            assert!(stored.len() < blank.len() / 200, "{:?}: {} bytes", chain.bytes, stored.len());
            let meta = ArrayMeta::new_v3(vec![side, side], vec![side, side], DataType::UInt8, chain.clone(), None).unwrap();
            let store = crate::MemStore::new();
            crate::WritableStore::set(&store, "c/0/0", &stored).unwrap();
            let store: Arc<dyn Store> = Arc::new(store);
            for cached in [false, true] {
                let cache = cached.then(|| Arc::new(ChunkCache::new(CacheMode::Decoded, 1 << 20)));
                let array = Array::from_meta(Arc::clone(&store), "", meta.clone()).with_cache(cache);
                assert_eq!(array.read(&[7, 9], &[3, 5], 1).unwrap(), [5; 15], "{:?}", chain.bytes);
            }
        }
    }

    /// A 1024 x 1040 array of u16 in 128 x 96 chunks, every seventh one not
    /// written, read across part of most chunks on one thread and on four,
    /// 2 MiB of chunks being enough for four threads.
    #[test]
    fn several_threads_read_what_one_does() {
        let dir = std::env::temp_dir().join(format!("petunia-zarr-par-{}", std::process::id()));
        let (h, w, ch, cw) = (1024u64, 1040u64, 128u64, 96u64);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("zarr.json"), format!(
            r#"{{"zarr_format": 3, "node_type": "array", "shape": [{h}, {w}], "data_type": "uint16",
            "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": [{ch}, {cw}]}}}},
            "chunk_key_encoding": {{"name": "default", "configuration": {{"separator": "."}}}},
            "fill_value": 777, "codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}}]}}"#
        ))
        .unwrap();
        let value = |y: u64, x: u64| (y * 1000 + x) as u16;
        let held = |cy: u64, cx: u64| (cy * 11 + cx) % 7 != 3;
        for cy in 0..h.div_ceil(ch) {
            for cx in 0..w.div_ceil(cw) {
                if !held(cy, cx) {
                    continue;
                }
                let mut b = Vec::new();
                for y in cy * ch..cy * ch + ch {
                    for x in cx * cw..cx * cw + cw {
                        b.extend_from_slice(&value(y, x).to_le_bytes());
                    }
                }
                std::fs::write(dir.join(format!("c.{cy}.{cx}")), b).unwrap();
            }
        }
        let a = Array::open(Arc::new(crate::DirStore::new(&dir)), "").unwrap();
        for (start, size) in [([5u64, 7u64], [1000u64, 1001u64]), ([0, 0], [1024, 1040]), ([128, 96], [256, 192])] {
            let want: Vec<u8> = (start[0]..start[0] + size[0])
                .flat_map(|y| (start[1]..start[1] + size[1]).map(move |x| (y, x)))
                .flat_map(|(y, x)| if held(y / ch, x / cw) { value(y, x) } else { 777 }.to_le_bytes())
                .collect();
            assert_eq!(a.read(&start, &size, 1).unwrap(), want, "{start:?}+{size:?} on one thread");
            assert_eq!(a.read(&start, &size, 4).unwrap(), want, "{start:?}+{size:?} on four");
        }
    }

    /// Interleaved pixels, chunks of 64 x 48 x 3, so a read of every
    /// channel copies runs that span the channel axis too, and a read of two
    /// channels does not.
    #[test]
    fn runs_span_axes_whole_in_chunk_and_answer() {
        let dir = std::env::temp_dir().join(format!("petunia-zarr-yxc-{}", std::process::id()));
        let (h, w, ch, cw) = (600u64, 520u64, 64u64, 48u64);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("zarr.json"), format!(
            r#"{{"zarr_format": 3, "node_type": "array", "shape": [{h}, {w}, 3], "data_type": "uint8",
            "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": [{ch}, {cw}, 3]}}}},
            "chunk_key_encoding": {{"name": "default"}}, "fill_value": 0, "codecs": [{{"name": "bytes"}}]}}"#
        ))
        .unwrap();
        let value = |y: u64, x: u64, c: u64| ((y * 7 + x * 3 + c * 101) % 251) as u8;
        for cy in 0..h.div_ceil(ch) {
            for cx in 0..w.div_ceil(cw) {
                let mut b = Vec::new();
                for y in cy * ch..cy * ch + ch {
                    for x in cx * cw..cx * cw + cw {
                        for c in 0..3 {
                            b.push(value(y, x, c));
                        }
                    }
                }
                std::fs::create_dir_all(dir.join(format!("c/{cy}/{cx}"))).unwrap();
                std::fs::write(dir.join(format!("c/{cy}/{cx}/0")), b).unwrap();
            }
        }
        let a = Array::open(Arc::new(crate::DirStore::new(&dir)), "").unwrap();
        for (start, size) in [([5u64, 7, 0], [590u64, 500, 3]), ([10, 3, 1], [580, 510, 2]), ([0, 0, 0], [600, 520, 3])] {
            let want: Vec<u8> = (start[0]..start[0] + size[0])
                .flat_map(|y| (start[1]..start[1] + size[1]).map(move |x| (y, x)))
                .flat_map(|(y, x)| (start[2]..start[2] + size[2]).map(move |c| value(y, x, c)))
                .collect();
            assert_eq!(a.read(&start, &size, 1).unwrap(), want, "{start:?}+{size:?} on one thread");
            assert_eq!(a.read(&start, &size, 4).unwrap(), want, "{start:?}+{size:?} on four");
        }
    }

    #[test]
    fn copy_part_moves_the_rows_under_the_region() {
        // A 3 x 4 chunk of bytes 0..12; its 2 x 2 part from (1, 1) into a 2 x 3 answer at (0, 1).
        let chunk: Vec<u8> = (0..12).collect();
        let mut out = vec![0u8; 6];
        let part = Part { lo: vec![1, 1], ext: vec![2, 2], at: 1, straight: false, merged: 0 };
        copy_part(&chunk, &[3, 4], &part, 1, &mut out, &[3, 1]);
        assert_eq!(out, [0, 5, 6, 0, 9, 10]);
    }
}
