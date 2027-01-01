// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! One level as a Zarr array, its axes, chunks and codecs.

use std::sync::Arc;

use petunia_core::{Array, Result, SampleType};
use petunia_zarr::{ArrayMeta, ArrayWriter, BloscShuffleMode, DataType, Endian, WritableStore};
use petunia_zarr::codec::{Blosc, BytesCodec, CodecChain, Sharding, ToBytes};
use serde_json::Value;

use super::{Codec, EncodeOptions, planar};

/// Build (and persist the metadata for) one Zarr v3 array at `array_path`
/// inside `store`, ready to accept chunk writes.
///
/// Shared by the whole-`Volume` [`write_array`] path and the chunk-streaming
/// path ([`super::stream`]). Returns the built array plus the resolved `(shape,
/// outer_chunk_shape)` in array order, from which the streaming writer
/// iterates the outer-chunk grid, or the shard grid when sharding.
pub(crate) fn build_level_array(
    store: Arc<dyn WritableStore>,
    array_path: &str,
    ax: VolAxes,
    sample_type: SampleType,
    opts: &EncodeOptions,
    attributes: Option<&serde_json::Map<String, Value>>,
) -> Result<(ArrayWriter, Vec<u64>, Vec<u64>)> {
    let shape = ax.shape();
    // The caller's request, before it meets this particular array. Sharding is
    // validated against *this*, not against the clamped result below, so an
    // impossible request is still an error even when the clamp would have
    // happened to fix it.
    let requested: Vec<u64> = opts
        .chunk_shape
        .as_deref()
        .and_then(|c| ax.fit_chunk_shape(c))
        // A chunk shape that fits neither the array's rank nor its plane can't
        // be honoured, such as a 3-D `[1, 512, 512]` against a 2-D grayscale
        // array. Fall back to the derived default rather than mis-sizing every
        // chunk.
        .unwrap_or_else(|| ax.default_chunk_shape());

    // The sharding inner-chunk shape in this array's order. Unlike the outer
    // shape it has no default to fall back to, so one that does not fit is an
    // error.
    let inner: Option<Vec<u64>> = match opts.inner_chunk_shape.as_deref() {
        Some(i) => Some(ax.fit_chunk_shape(i).ok_or_else(|| {
            crate::error::Error::InvalidFormat(format!(
                "inner_chunk_shape rank {} fits neither the array's rank {} nor its (y, x) plane",
                i.len(),
                shape.len()
            ))
        })?),
        None => None,
    };

    // Validate the inner-chunk shape, which must divide every outer-chunk axis
    // evenly.
    if let Some(inner) = inner.as_ref() {
        for (i, (&inner_n, &outer_n)) in inner.iter().zip(requested.iter()).enumerate() {
            if inner_n == 0 {
                return Err(crate::error::Error::InvalidFormat(format!(
                    "inner_chunk_shape[{i}] = 0; must be > 0"
                )));
            }
            if outer_n % inner_n != 0 {
                return Err(crate::error::Error::InvalidFormat(format!(
                    "inner_chunk_shape[{i}] = {inner_n} must divide chunk_shape[{i}] = {outer_n}"
                )));
            }
        }
    }

    // The shard below follows an inner chunk that is cut.
    let inner = inner.map(|inner| array_inner_chunk(inner, &shape, sample_type));

    // Clamping the chunk to the array is only an optimisation - it keeps a
    // 512-chunk request from allocating 512 rows for a 64-row array - so it
    // must not be allowed to break sharding's one hard constraint, that the
    // inner chunk divides the outer. Round the clamped size *down* to a
    // multiple of the inner chunk, with the inner chunk itself as the floor.
    // A shard larger than the array is legal Zarr; a shard the inner chunk
    // does not divide is not. This matters as soon as a conversion writes more
    // than one image: a chunk shape sized for the main pyramid meets a 732-px
    // label next, and the clamp lands somewhere the inner chunk misses.
    let chunk_shape: Vec<u64> = shape
        .iter()
        .zip(requested.iter())
        .enumerate()
        .map(|(a, (&size, &want))| {
            let clamped = want.min(size).max(1);
            match inner.as_ref().map(|i| i[a]).filter(|&n| n > 0) {
                Some(n) => (clamped / n).max(1) * n,
                None => clamped,
            }
        })
        .collect();

    let dim_names = ax.names().iter().map(|s| Some((*s).to_string())).collect();
    let codecs = codec_chain(opts.codec, opts.checksum, inner.as_deref(), sample_type.bytes());
    let meta = ArrayMeta::new_v3(
        shape.clone(),
        chunk_shape.clone(),
        sample_type_to_zarr(sample_type),
        codecs,
        Some(dim_names),
    )
    .map_err(|e| crate::error::Error::InvalidFormat(format!("array {array_path}: {e}")))?;
    let array = ArrayWriter::create(store, array_path, meta, attributes)?;
    Ok((array, shape, chunk_shape))
}

/// The pixels of one inner chunk that an array is given whatever its size,
/// 256 MiB, which is a chunk of 8192 x 8192 pixels of four bytes.
const CHUNK_BYTES: u64 = 256 << 20;

/// The inner chunk shape an array of `shape` is written with. That is the one
/// `asked` for, and for a chunk over [`CHUNK_BYTES`] each side of it is no
/// longer than the array. An inner chunk is stored whole, so one far larger than the array
/// would take the memory of all that lies past it.
pub(super) fn array_inner_chunk(asked: Vec<u64>, shape: &[u64], sample_type: SampleType) -> Vec<u64> {
    let bytes = asked.iter().fold(sample_type.bytes() as u64, |n, &side| n.saturating_mul(side));
    if bytes <= CHUNK_BYTES {
        return asked;
    }
    asked.iter().zip(shape).map(|(&side, &size)| side.min(size).max(1)).collect()
}

/// Write one Zarr v3 array at `array_path` inside `store`, the whole level in
/// one region write.
///
/// Used by the pre-built-pyramid public entry points; the memory-bounded
/// `convert` path streams instead (see [`stream`]).
///
/// `vol` is stored planar; an interleaved level is transposed once here.
pub(super) fn write_array(
    store: Arc<dyn WritableStore>,
    array_path: &str,
    vol: &Array,
    opts: &EncodeOptions,
    attributes: Option<&serde_json::Map<String, Value>>,
) -> Result<()> {
    if vol.t() != 1 {
        return Err(crate::error::Error::InvalidFormat(format!(
            "writer expects a single timepoint, got T = {}",
            vol.t()
        )));
    }
    // NGFF stores `(c, z, y, x)`, so the bytes have to be planar. Doing it
    // here rather than at each call site is deliberate: the two public entry
    // points would otherwise both have to remember, and forgetting writes
    // interleaved bytes under a planar shape - wrong pixels, no error.
    let vol = &planar(vol);
    let ax = VolAxes::of(vol);
    let (array, shape, _chunk_shape) =
        build_level_array(store, array_path, ax, vol.sample_type(), opts, attributes)?;

    // No transpose. A planar `Array` is `[T][C][Z][Y][X]` and contiguous, so
    // with T == 1 its bytes already *are* the declared `(c, z, y, x)` layout -
    // and dropping a degenerate C or Z axis doesn't move a single byte. An
    // interleaved level pays one transpose, in `planar`, on the way in.
    let origin = vec![0; shape.len()];
    let threads = petunia_core::concurrency::inner_parallelism();
    let size = vol.sample_type().bytes();
    if cfg!(target_endian = "big") && size > 1 {
        let mut stored = vol.as_slice().to_vec();
        petunia_kernels::swap::little_endian(&mut stored, size);
        return array.write_region(&origin, &shape, &stored, threads);
    }
    array.write_region(&origin, &shape, vol.as_slice(), threads)
}

/// The axes a level needs, in NGFF storage order, giving `[H, W]` for a
/// single-channel [`Image`] and `[C, H, W]` for a multi-channel one.
///
/// Degenerate axes are dropped, so a plain RGB slide writes `(c, y, x)`, a
/// grayscale one `(y, x)`, and a Z-stack gains `z`. `T` is not emitted,
/// because the converter pins it (see `warn_on_dropped_planes`).
///
/// This is also why the writer stores planar bytes. A planar `Array` is
/// `[T][C][Z][Y][X]` and contiguous, which with `T == 1` is *byte for byte*
/// the NGFF `(c, z, y, x)` layout, so nothing needs transposing. An
/// interleaved level pays exactly one transpose on the way in.
#[derive(Debug, Clone, Copy)]
pub(crate) struct VolAxes {
    /// Timepoints. `1` drops the `t` axis, as `c == 1` drops `c`.
    pub(super) t: u32,
    pub(super) c: u32,
    pub(super) z: u32,
    pub(super) h: u32,
    pub(super) w: u32,
}

impl VolAxes {
    pub(super) fn of(vol: &Array) -> Self {
        VolAxes {
            t: vol.t(),
            c: vol.channels(),
            z: vol.z(),
            h: vol.height(),
            w: vol.width(),
        }
    }
    pub(super) fn has_t(&self) -> bool {
        self.t > 1
    }
    pub(super) fn has_c(&self) -> bool {
        self.c > 1
    }
    pub(super) fn has_z(&self) -> bool {
        self.z > 1
    }
    /// Axis names in storage order.
    pub(super) fn names(&self) -> Vec<&'static str> {
        let mut v = Vec::with_capacity(5);
        // NGFF fixes the order t, c, z, y, x; a dropped axis is simply absent.
        if self.has_t() {
            v.push("t");
        }
        if self.has_c() {
            v.push("c");
        }
        if self.has_z() {
            v.push("z");
        }
        v.push("y");
        v.push("x");
        v
    }
    fn shape(&self) -> Vec<u64> {
        let mut v = Vec::with_capacity(5);
        if self.has_t() {
            v.push(self.t as u64);
        }
        if self.has_c() {
            v.push(self.c as u64);
        }
        if self.has_z() {
            v.push(self.z as u64);
        }
        v.push(self.h as u64);
        v.push(self.w as u64);
        v
    }
    /// One chunk per (channel, plane), 512x512 in-plane.
    fn default_chunk_shape(&self) -> Vec<u64> {
        self.names()
            .iter()
            .map(|n| if matches!(*n, "y" | "x") { 512 } else { 1 })
            .collect()
    }

    /// A requested chunk shape in this array's order, or `None` when it fits
    /// neither of the two forms.
    ///
    /// A request of the array's rank is already in array order. A two-entry
    /// request is the `(y, x)` plane, and every axis before it (`t`, `c`, `z`)
    /// takes one index per chunk. The plane form is what a caller can state
    /// once for a conversion whose images differ in rank, such as an RGB
    /// pyramid beside a grayscale label.
    fn fit_chunk_shape(&self, request: &[u64]) -> Option<Vec<u64>> {
        let rank = self.names().len();
        if request.len() == rank {
            return Some(request.to_vec());
        }
        if request.len() == 2 {
            let mut shape = vec![1; rank - 2];
            shape.extend_from_slice(request);
            return Some(shape);
        }
        None
    }
}

/// Shape + dtype of one output pyramid level, in the chunk-streaming API.
///
/// The streaming writer never sees a whole level; the caller declares each
/// level's planar extent up front with these and supplies pixels a chunk at a
/// time. `c` / `z` of `1` collapse to a `(y, x)` or `(c, y, x)` array exactly
/// as the whole-level path does (degenerate axes are dropped).
#[derive(Debug, Clone, Copy)]
pub struct StreamShape {
    /// Timepoints. `1` drops the `t` axis.
    pub timepoints: u32,
    /// Total channels (photometric samples).
    ///
    /// `1` drops the `c` axis.
    pub channels: u32,
    /// Focal planes. `1` drops the `z` axis.
    pub depth: u32,
    pub height: u32,
    pub width: u32,
    pub sample_type: SampleType,
}

impl VolAxes {
    pub(super) fn from_stream(s: &StreamShape) -> Self {
        VolAxes {
            t: s.timepoints,
            c: s.channels,
            z: s.depth,
            h: s.height,
            w: s.width,
        }
    }
}

fn sample_type_to_zarr(s: SampleType) -> DataType {
    match s {
        SampleType::U8 => DataType::UInt8,
        SampleType::U16 => DataType::UInt16,
        SampleType::U32 => DataType::UInt32,
        SampleType::I8 => DataType::Int8,
        SampleType::I16 => DataType::Int16,
        SampleType::I32 => DataType::Int32,
        SampleType::F32 => DataType::Float32,
        SampleType::F64 => DataType::Float64,
    }
}

/// The codecs of every chunk of an array, its fill value zero.
///
/// Three knobs interact.
///
/// - **`compression`** applies to the bytes-to-bytes layer of
///   either the inner shard codec chain, when sharding, or the
///   outer codec chain when not.
/// - **`checksum`** appends a `crc32c` codec to the same
///   bytes-to-bytes layer the compression lives on. The shard
///   *index* is always crc32c'd, as the sharding specification
///   recommends.
/// - **`inner_chunk_shape`**, when `Some`, swaps the array-to-bytes
///   codec from a plain `bytes` codec to `sharding_indexed`,
///   pushing compression and checksum into the inner chain.
///
/// Compression and checksum live on different layers, so they
/// compose freely. Sharding wraps both.
fn codec_chain(
    compression: Codec,
    checksum: bool,
    inner_chunk_shape: Option<&[u64]>,
    typesize: usize,
) -> CodecChain {
    let le = ToBytes::Bytes(Some(Endian::Little));
    let bytes = bytes_codecs(compression, checksum, typesize);
    match inner_chunk_shape {
        // The shard's own bytes-to-bytes list is empty, since its payload is
        // the inner chunks, each already encoded, plus an index. Wrapping it
        // in another codec would cost the reading of one inner chunk alone,
        // which is what sharding is for.
        Some(inner) => CodecChain {
            transpose: None,
            to_bytes: ToBytes::Sharding(Box::new(Sharding {
                chunk_shape: inner.to_vec(),
                codecs: CodecChain { transpose: None, to_bytes: le.clone(), bytes },
                index_codecs: CodecChain {
                    transpose: None,
                    to_bytes: le,
                    bytes: vec![BytesCodec::Crc32c],
                },
                index_at_end: true,
            })),
            bytes: Vec::new(),
        },
        None => CodecChain { transpose: None, to_bytes: le, bytes },
    }
}

fn bytes_codecs(compression: Codec, checksum: bool, typesize: usize) -> Vec<BytesCodec> {
    let mut chain = Vec::with_capacity(2);
    match compression {
        Codec::None => {}
        Codec::Gzip { level } => chain.push(BytesCodec::Gzip { level: u32::from(level.min(9)) }),
        Codec::Zstd { level } => chain.push(BytesCodec::Zstd { level, checksum: false }),
        Codec::Blosc {
            cname,
            clevel,
            shuffle,
        } => {
            // Blosc's (bit)shuffle preconditions the byte stream on the
            // data type's element width, so the typesize must be that width
            // (e.g. 2 for u16, 4 for f32) for the shuffle to line up
            // same-significance bytes across elements - a typesize of 1
            // shuffles nothing and throws away most of the ratio win on any
            // dtype wider than a byte. For NoShuffle the field is irrelevant.
            let typesize = if matches!(shuffle, BloscShuffleMode::NoShuffle) {
                None
            } else {
                Some(typesize.max(1))
            };
            chain.push(BytesCodec::Blosc(Blosc {
                cname: cname.name().to_string(),
                clevel: u8::from(clevel),
                shuffle,
                typesize,
                blocksize: 0,
            }));
        }
    }
    if checksum {
        chain.push(BytesCodec::Crc32c);
    }
    chain
}
