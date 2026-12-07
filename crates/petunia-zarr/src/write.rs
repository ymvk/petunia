// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Writing arrays and groups to a [`WritableStore`].
//!
//! [`ArrayWriter::create`] stores an array's `zarr.json`, and
//! [`ArrayWriter::write_region`] encodes every chunk a region meets, on up to
//! the threads the caller allows. A chunk the region covers in part is read
//! back first, so the elements outside the region keep what they held. A
//! chunk, or an inner chunk of a shard, that holds nothing but the fill value
//! is not stored, and a reader takes it as the fill value again.

use std::sync::Arc;

use petunia_core::{Error, Result};
use serde_json::{Map, Value};

use crate::array::{c_strides, for_rows, grid_cover, prefix_of, ravel, Array};
use crate::codec::Sharding;
use crate::dtype::DataType;
use crate::meta::ArrayMeta;
use crate::store::{Store, WritableStore};

/// An array being written.
pub struct ArrayWriter {
    store: Arc<dyn WritableStore>,
    path: String,
    meta: ArrayMeta,
}

impl std::fmt::Debug for ArrayWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArrayWriter").field("path", &self.path).field("meta", &self.meta).finish_non_exhaustive()
    }
}

/// Store a group's `zarr.json` under `path`, with `attributes` when given.
///
/// # Errors
///
/// The errors of the store.
pub fn write_group(store: &dyn WritableStore, path: &str, attributes: Option<&Map<String, Value>>) -> Result<()> {
    let doc = serde_json::json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": attributes.cloned().unwrap_or_default(),
    });
    store.set(&format!("{}zarr.json", prefix_of(path)), &to_json(&doc)?)
}

fn to_json(doc: &Value) -> Result<Vec<u8>> {
    serde_json::to_vec_pretty(doc).map_err(|e| Error::InvalidFormat(format!("zarr metadata: {e}")))
}

impl ArrayWriter {
    /// Store `meta` as the `zarr.json` of an array under `path`, with
    /// `attributes` when given, and return the writer of its chunks.
    ///
    /// # Errors
    ///
    /// The errors of [`ArrayMeta::to_v3`] and of the store.
    pub fn create(
        store: Arc<dyn WritableStore>,
        path: &str,
        meta: ArrayMeta,
        attributes: Option<&Map<String, Value>>,
    ) -> Result<Self> {
        let doc = meta.to_v3(attributes)?;
        store.set(&format!("{}zarr.json", prefix_of(path)), &to_json(&doc)?)?;
        Ok(ArrayWriter { store, path: path.to_string(), meta })
    }

    /// The array's metadata.
    pub fn meta(&self) -> &ArrayMeta {
        &self.meta
    }

    /// The array as written so far, to read back.
    pub fn reader(&self) -> Array {
        let store: Arc<dyn Store> = self.store.clone();
        Array::from_meta(store, &self.path, self.meta.clone())
    }

    /// Encode the elements `data` of the region `size` from `start`, in C
    /// order and little-endian bytes, into every chunk the region meets, on up
    /// to `threads` threads.
    ///
    /// # Errors
    ///
    /// A region outside the array or `data` of another length, and the errors
    /// of the codecs and the store.
    pub fn write_region(&self, start: &[u64], size: &[u64], data: &[u8], threads: usize) -> Result<()> {
        let meta = &self.meta;
        let rank = meta.shape.len();
        let elem = meta.element_size();
        if start.len() != rank || size.len() != rank {
            return Err(Error::InvalidFormat(format!("zarr write: a region of rank {} in an array of rank {rank}", start.len())));
        }
        for a in 0..rank {
            if start[a].checked_add(size[a]).is_none_or(|end| end > meta.shape[a]) {
                return Err(Error::InvalidFormat(format!(
                    "zarr write: {}..+{} along axis {a} is outside the array's {}",
                    start[a], size[a], meta.shape[a]
                )));
            }
        }
        let n = size.iter().product::<u64>() as usize * elem;
        if data.len() != n {
            return Err(Error::InvalidFormat(format!("zarr write: {} bytes given for a region of {n}", data.len())));
        }
        let cells = grid_cover(start, size, &meta.chunk_shape, &vec![0; rank], None);
        let region = Region { start, size, stride: c_strides(size, elem) };
        petunia_kernels::pool::try_for_units(cells.len(), threads, |i| self.write_cell(&cells[i], &region, data))
    }

    /// Encode and store the chunk or shard at grid position `idx`.
    fn write_cell(&self, idx: &[u64], region: &Region<'_>, data: &[u8]) -> Result<()> {
        let meta = &self.meta;
        let rank = idx.len();
        let elem = meta.element_size();
        let cs = &meta.chunk_shape;
        let origin: Vec<u64> = idx.iter().zip(cs).map(|(i, c)| i * c).collect();
        // The cell's elements inside the array, and the part the region covers.
        let mut inside = vec![0u64; rank];
        let mut lo = vec![0u64; rank];
        let mut ext = vec![0u64; rank];
        let mut whole = true;
        for a in 0..rank {
            inside[a] = cs[a].min(meta.shape[a] - origin[a]);
            let first = region.start[a].max(origin[a]);
            let end = (region.start[a] + region.size[a]).min(origin[a] + cs[a]);
            lo[a] = first - origin[a];
            ext[a] = end - first;
            whole &= lo[a] == 0 && ext[a] == inside[a];
        }
        let cell_bytes = cs.iter().product::<u64>() as usize * elem;
        let cstride = c_strides(cs, elem);
        let src_at: usize = (0..rank).map(|a| (origin[a] + lo[a] - region.start[a]) as usize * region.stride[a]).sum();
        let built: Vec<u8>;
        let cell: &[u8] = if whole && inside == *cs && contiguous(&ext, region.size) {
            // The chunk is one run of the region's elements, so it encodes
            // from them in place.
            &data[src_at..src_at + cell_bytes]
        } else {
            let mut cell = if meta.fill.iter().all(|&b| b == 0) { vec![0; cell_bytes] } else { meta.fill.repeat(cell_bytes / elem) };
            if !whole {
                // The part of the cell outside the region keeps what is stored.
                let old = self.reader().read(&origin, &inside, 1)?;
                copy_box(&old, &c_strides(&inside, elem), 0, &mut cell, &cstride, 0, &inside, elem);
            }
            let dst_at: usize = (0..rank).map(|a| lo[a] as usize * cstride[a]).sum();
            copy_box(data, &region.stride, src_at, &mut cell, &cstride, dst_at, &ext, elem);
            built = cell;
            &built
        };

        let key = format!("{}{}", prefix_of(&self.path), meta.keys.key(idx));
        let stored = match meta.codecs.sharding() {
            Some(s) => encode_shard(s, cell, cs, meta.data_type, &meta.fill)?,
            None if is_fill(cell, &meta.fill) => None,
            None => Some(meta.codecs.encode(cell, meta.data_type)?),
        };
        match stored {
            Some(bytes) => self.store.set(&key, &bytes),
            // Nothing but the fill value, which a missing chunk reads as, so a
            // value stored before goes.
            None => self.store.erase(&key),
        }
    }
}

/// Whether the box `ext` is one run of a C-order region `size` wide. It is when
/// it is one element wide on every axis before its first longer one, and as
/// wide as the region on every axis after.
fn contiguous(ext: &[u64], size: &[u64]) -> bool {
    let first = ext.iter().position(|&n| n != 1).unwrap_or(ext.len());
    (first + 1..ext.len()).all(|a| ext[a] == size[a])
}

/// Where a write's elements come from, the region's start, size and strides.
struct Region<'a> {
    start: &'a [u64],
    size: &'a [u64],
    stride: Vec<usize>,
}

/// Whether every element of `cell` is `fill`.
fn is_fill(cell: &[u8], fill: &[u8]) -> bool {
    if fill.iter().all(|&b| b == 0) {
        cell.iter().all(|&b| b == 0)
    } else {
        cell.chunks_exact(fill.len()).all(|e| e == fill)
    }
}

/// Copy the box `ext` from `src_at` of a block of strides `src_stride` to
/// `dst_at` of one of strides `dst_stride`, a row at a time.
#[allow(clippy::too_many_arguments)]
fn copy_box(src: &[u8], src_stride: &[usize], src_at: usize, dst: &mut [u8], dst_stride: &[usize], dst_at: usize, ext: &[u64], elem: usize) {
    let rank = ext.len();
    if rank == 0 {
        dst[dst_at..dst_at + elem].copy_from_slice(&src[src_at..src_at + elem]);
        return;
    }
    let outer = rank - 1;
    let mut idx = vec![0u64; outer];
    for_rows(ext, 0, elem, dst_at, dst_stride, |o, run| {
        let s = src_at + idx.iter().zip(src_stride).map(|(&i, &st)| i as usize * st).sum::<usize>();
        dst[o..o + run].copy_from_slice(&src[s..s + run]);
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

/// A shard of the chunk elements `cell`, `shape` wide. It holds the inner
/// chunks, encoded one after another, and their index, at its end or start.
/// `None` when every inner chunk holds nothing but `fill`.
fn encode_shard(s: &Sharding, cell: &[u8], shape: &[u64], dtype: DataType, fill: &[u8]) -> Result<Option<Vec<u8>>> {
    let rank = shape.len();
    let elem = dtype.size();
    let inner = &s.chunk_shape;
    let per: Vec<u64> = shape.iter().zip(inner).map(|(o, i)| o / i).collect();
    let n: usize = per.iter().product::<u64>() as usize;
    let cstride = c_strides(shape, elem);
    let istride = c_strides(inner, elem);
    let inner_bytes = inner.iter().product::<u64>() as usize * elem;
    let mut body = Vec::new();
    let mut index = vec![u64::MAX; 2 * n];
    let mut chunk = vec![0u8; inner_bytes];
    let mut any = false;
    for within in grid_cover(&vec![0; rank], shape, inner, &vec![0; rank], Some(&per)) {
        let at: usize = (0..rank).map(|a| (within[a] * inner[a]) as usize * cstride[a]).sum();
        copy_box(cell, &cstride, at, &mut chunk, &istride, 0, inner, elem);
        if is_fill(&chunk, fill) {
            continue;
        }
        let enc = s.codecs.encode(&chunk, dtype)?;
        let i = ravel(&within, &per);
        index[2 * i] = body.len() as u64;
        index[2 * i + 1] = enc.len() as u64;
        body.extend_from_slice(&enc);
        any = true;
    }
    if !any {
        return Ok(None);
    }
    let raw: Vec<u8> = index.iter().flat_map(|v| v.to_le_bytes()).collect();
    let encoded_index = s.index_codecs.encode(&raw, DataType::UInt64)?;
    if s.index_at_end {
        body.extend_from_slice(&encoded_index);
        Ok(Some(body))
    } else {
        // Offsets count from the shard's start, past the index.
        let shift = encoded_index.len() as u64;
        for i in 0..n {
            if index[2 * i] != u64::MAX {
                index[2 * i] += shift;
            }
        }
        let raw: Vec<u8> = index.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut out = s.index_codecs.encode(&raw, DataType::UInt64)?;
        out.extend_from_slice(&body);
        Ok(Some(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{Blosc, BloscShuffleMode, BytesCodec, CodecChain, ToBytes};
    use crate::dtype::Endian;
    use crate::store::MemStore;

    fn plain() -> CodecChain {
        CodecChain { transpose: None, to_bytes: ToBytes::Bytes(Some(Endian::Little)), bytes: vec![BytesCodec::Zstd { level: 1, checksum: false }] }
    }

    fn sharded() -> CodecChain {
        let inner = CodecChain {
            transpose: None,
            to_bytes: ToBytes::Bytes(Some(Endian::Little)),
            bytes: vec![BytesCodec::Blosc(Blosc { cname: "lz4".into(), clevel: 5, shuffle: BloscShuffleMode::Shuffle, typesize: Some(2), blocksize: 0 })],
        };
        let index = CodecChain { transpose: None, to_bytes: ToBytes::Bytes(Some(Endian::Little)), bytes: vec![BytesCodec::Crc32c] };
        CodecChain {
            transpose: None,
            to_bytes: ToBytes::Sharding(Box::new(Sharding { chunk_shape: vec![16, 16], codecs: inner, index_codecs: index, index_at_end: true })),
            bytes: vec![],
        }
    }

    /// Writes whole and in parts, read back through the reader, on one thread and several.
    #[test]
    fn what_is_written_reads_back() {
        let (h, w) = (100u64, 70u64);
        let value = |y: u64, x: u64| -> u16 { if (y / 32 + x / 32).is_multiple_of(3) { 0 } else { (y * 131 + x * 7) as u16 } };
        for codecs in [plain(), sharded()] {
            for threads in [1, 4] {
                let store = Arc::new(MemStore::new());
                let meta = ArrayMeta::new_v3(vec![h, w], vec![32, 32], DataType::UInt16, codecs.clone(), Some(vec![Some("y".into()), Some("x".into())])).unwrap();
                let wr = ArrayWriter::create(store.clone(), "0", meta, None).unwrap();
                let all: Vec<u8> = (0..h).flat_map(|y| (0..w).map(move |x| value(y, x))).flat_map(u16::to_le_bytes).collect();
                wr.write_region(&[0, 0], &[h, w], &all, threads).unwrap();
                // A part that cuts chunks, overwritten with other values.
                let (sy, sx, ph, pw) = (10u64, 20u64, 50u64, 33u64);
                let part: Vec<u8> = (0..ph).flat_map(|y| (0..pw).map(move |x| (y + x) as u16 + 1)).flat_map(u16::to_le_bytes).collect();
                wr.write_region(&[sy, sx], &[ph, pw], &part, threads).unwrap();
                let back = wr.reader().read(&[0, 0], &[h, w], threads).unwrap();
                let want: Vec<u8> = (0..h)
                    .flat_map(|y| (0..w).map(move |x| (y, x)))
                    .map(|(y, x)| {
                        if (sy..sy + ph).contains(&y) && (sx..sx + pw).contains(&x) { (y - sy + x - sx) as u16 + 1 } else { value(y, x) }
                    })
                    .flat_map(u16::to_le_bytes)
                    .collect();
                assert_eq!(back, want, "threads {threads}");
                // Chunks of nothing but zero are not stored.
                let keys = store.keys();
                assert!(keys.contains(&"0/zarr.json".to_string()));
                let doc: Value = serde_json::from_slice(&store.get("0/zarr.json").unwrap().unwrap()).unwrap();
                assert_eq!(ArrayMeta::from_v3(&doc).unwrap().codecs, codecs);
                // Chunk (1, 2) is zero and outside the part.
                if codecs.sharding().is_none() {
                    assert!(!keys.contains(&"0/c/1/2".to_string()), "{keys:?}");
                }
            }
        }
    }

    /// A store that counts the times each key's size is asked for, which a
    /// sharded read does once for each index it fetches.
    struct Counting(Arc<MemStore>, std::sync::Mutex<usize>);

    impl crate::store::Store for Counting {
        fn get(&self, key: &str) -> petunia_core::Result<Option<Vec<u8>>> {
            self.0.get(key)
        }
        fn size(&self, key: &str) -> petunia_core::Result<Option<u64>> {
            *self.1.lock().unwrap() += 1;
            self.0.size(key)
        }
    }

    /// A handle opened to read fetches each shard's index once, however many
    /// reads use it, and again after a release. A writer's own view of its
    /// array fetches it every time, since its shards change.
    #[test]
    fn a_reading_handle_fetches_a_shard_index_once() {
        let (h, w) = (64u64, 64u64);
        let store = Arc::new(MemStore::new());
        let meta = ArrayMeta::new_v3(vec![h, w], vec![32, 32], DataType::UInt16, sharded(), None).unwrap();
        let wr = ArrayWriter::create(store.clone(), "0", meta, None).unwrap();
        let all: Vec<u8> = (0..h * w).map(|i| i as u16 + 1).flat_map(u16::to_le_bytes).collect();
        wr.write_region(&[0, 0], &[h, w], &all, 1).unwrap();

        let counting = Arc::new(Counting(store.clone(), std::sync::Mutex::new(0)));
        let fetched = || *counting.1.lock().unwrap();
        let array = crate::Array::open(counting.clone(), "0").unwrap();
        let first = array.read(&[0, 0], &[h, w], 1).unwrap();
        assert_eq!(first, all);
        assert_eq!(fetched(), 4, "one index for each of the four shards");
        for _ in 0..5 {
            assert_eq!(array.read(&[3, 5], &[40, 40], 2).unwrap().len(), 40 * 40 * 2);
        }
        assert_eq!(fetched(), 4, "the reads after the first fetch none");
        assert_eq!(array.clone().read(&[0, 0], &[h, w], 1).unwrap(), all, "a clone shares what is held");
        assert_eq!(fetched(), 4);
        array.release();
        array.read(&[0, 0], &[8, 8], 1).unwrap();
        assert_eq!(fetched(), 5, "a release drops the indexes");

        // The writer's view sees a shard rewritten after it was read.
        let view = wr.reader();
        assert_eq!(view.read(&[0, 0], &[2, 2], 1).unwrap(), all[..0].iter().copied().chain([1, 0, 2, 0, 65, 0, 66, 0]).collect::<Vec<u8>>());
        wr.write_region(&[0, 0], &[1, 2], &[7, 0, 9, 0], 1).unwrap();
        assert_eq!(view.read(&[0, 0], &[1, 2], 1).unwrap(), [7, 0, 9, 0]);
    }

    /// Tiles across every channel, as a conversion writes them, whose chunks
    /// encode in place, and a chunk overwritten with zeros, which goes.
    #[test]
    fn tiles_of_every_channel_and_zeroed_chunks() {
        let (c, h, w) = (3u64, 64u64, 80u64);
        let value = |k: u64, y: u64, x: u64| (k * 97 + y * 5 + x) as u8 | 1;
        let store = Arc::new(MemStore::new());
        let meta = ArrayMeta::new_v3(vec![c, h, w], vec![1, 32, 32], DataType::UInt8, plain(), None).unwrap();
        let wr = ArrayWriter::create(store.clone(), "", meta, None).unwrap();
        for ty in 0..h.div_ceil(32) {
            for tx in 0..w.div_ceil(32) {
                let (y0, x0) = (ty * 32, tx * 32);
                let (th, tw) = (32.min(h - y0), 32.min(w - x0));
                let tile: Vec<u8> = (0..c)
                    .flat_map(|k| (0..th).flat_map(move |y| (0..tw).map(move |x| value(k, y0 + y, x0 + x))))
                    .collect();
                wr.write_region(&[0, y0, x0], &[c, th, tw], &tile, 2).unwrap();
            }
        }
        let want: Vec<u8> = (0..c).flat_map(|k| (0..h).flat_map(move |y| (0..w).map(move |x| value(k, y, x)))).collect();
        assert_eq!(wr.reader().read(&[0, 0, 0], &[c, h, w], 1).unwrap(), want);
        assert!(store.keys().contains(&"c/1/1/0".to_string()));
        wr.write_region(&[1, 32, 0], &[1, 32, 32], &[0; 32 * 32], 1).unwrap();
        assert!(!store.keys().contains(&"c/1/1/0".to_string()));
        let back = wr.reader().read(&[1, 32, 0], &[1, 32, 32], 1).unwrap();
        assert!(back.iter().all(|&b| b == 0));
    }

    #[test]
    fn groups_carry_their_attributes() {
        let store = MemStore::new();
        let mut attrs = Map::new();
        attrs.insert("ome".into(), serde_json::json!({"version": "0.5"}));
        write_group(&store, "", Some(&attrs)).unwrap();
        let doc: Value = serde_json::from_slice(&store.get("zarr.json").unwrap().unwrap()).unwrap();
        assert_eq!(doc["node_type"], "group");
        assert_eq!(doc["attributes"]["ome"]["version"], "0.5");
    }
}
