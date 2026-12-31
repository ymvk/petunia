// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Codec chains, from Zarr v3 `codecs` lists and Zarr v2 compressors, and
//! the decode of a chunk through one.
//!
//! A chain is at most one transpose, then the codec that turns elements into
//! bytes (`bytes` or `sharding_indexed`), then the codecs from bytes to bytes
//! (`blosc`, `zstd`, `gzip`, `zlib` and `crc32c`). A chunk decodes through
//! them in reverse. When the chain has no transpose and its elements are
//! stored in little-endian order, the last codec to run writes straight into
//! the caller's buffer.

use std::cell::RefCell;

use petunia_core::{Error, Result};
use serde_json::Value;

use crate::crc::crc32c;
use crate::dtype::{DataType, Endian};

/// Blosc's block codecs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BloscCompressor {
    BloscLZ,
    LZ4,
    LZ4HC,
    Snappy,
    Zlib,
    Zstd,
}

impl BloscCompressor {
    /// The name a `blosc` codec's `cname` gives.
    pub fn name(self) -> &'static str {
        match self {
            BloscCompressor::BloscLZ => "blosclz",
            BloscCompressor::LZ4 => "lz4",
            BloscCompressor::LZ4HC => "lz4hc",
            BloscCompressor::Snappy => "snappy",
            BloscCompressor::Zlib => "zlib",
            BloscCompressor::Zstd => "zstd",
        }
    }

    /// The codec a `cname` names.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "blosclz" => BloscCompressor::BloscLZ,
            "lz4" => BloscCompressor::LZ4,
            "lz4hc" => BloscCompressor::LZ4HC,
            "snappy" => BloscCompressor::Snappy,
            "zlib" => BloscCompressor::Zlib,
            "zstd" => BloscCompressor::Zstd,
            _ => return None,
        })
    }
}

/// A blosc compression level, 0 (stored) to 9.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BloscCompressionLevel(u8);

/// A blosc level above 9.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BloscLevelError(pub u8);

impl std::fmt::Display for BloscLevelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "blosc level {} is above 9", self.0)
    }
}

impl std::error::Error for BloscLevelError {}

impl TryFrom<u8> for BloscCompressionLevel {
    type Error = BloscLevelError;

    fn try_from(level: u8) -> std::result::Result<Self, BloscLevelError> {
        if level > 9 { Err(BloscLevelError(level)) } else { Ok(BloscCompressionLevel(level)) }
    }
}

impl From<BloscCompressionLevel> for u8 {
    fn from(level: BloscCompressionLevel) -> u8 {
        level.0
    }
}

/// How a `blosc` codec shuffles before it compresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BloscShuffleMode {
    NoShuffle,
    Shuffle,
    BitShuffle,
}

/// A `blosc` codec's settings. Decoding needs none of them, since a frame
/// records its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Blosc {
    pub cname: String,
    pub clevel: u8,
    pub shuffle: BloscShuffleMode,
    pub typesize: Option<usize>,
    pub blocksize: usize,
}

/// A codec from bytes to bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BytesCodec {
    Blosc(Blosc),
    Zstd { level: i32, checksum: bool },
    Gzip { level: u32 },
    Zlib { level: u32 },
    Crc32c,
}

/// The codec that turns a chunk's elements into bytes.
#[derive(Debug, Clone, PartialEq)]
pub enum ToBytes {
    /// The elements as they are, in the byte order given; `None` for
    /// one-byte elements.
    Bytes(Option<Endian>),
    /// The chunk is a shard of inner chunks.
    Sharding(Box<Sharding>),
}

/// A `sharding_indexed` codec. A shard holds inner chunks, each encoded
/// through `codecs`, and an index of their places encoded through
/// `index_codecs`.
#[derive(Debug, Clone, PartialEq)]
pub struct Sharding {
    pub chunk_shape: Vec<u64>,
    pub codecs: CodecChain,
    pub index_codecs: CodecChain,
    pub index_at_end: bool,
}

/// A chunk's codecs, in encoding order.
#[derive(Debug, Clone, PartialEq)]
pub struct CodecChain {
    /// The axis order of a `transpose`, if the chain has one.
    pub transpose: Option<Vec<usize>>,
    pub to_bytes: ToBytes,
    pub bytes: Vec<BytesCodec>,
}

fn cfg(codec: &Value) -> Option<&serde_json::Map<String, Value>> {
    codec.get("configuration").and_then(Value::as_object)
}

fn bad(what: impl std::fmt::Display) -> Error {
    Error::InvalidFormat(format!("zarr codecs: {what}"))
}

fn unsupported(what: impl std::fmt::Display) -> Error {
    Error::UnsupportedFormat(format!("zarr codec {what}"))
}

fn parse_shuffle_v3(v: Option<&Value>) -> Result<BloscShuffleMode> {
    Ok(match v.and_then(Value::as_str) {
        None | Some("noshuffle") => BloscShuffleMode::NoShuffle,
        Some("shuffle") => BloscShuffleMode::Shuffle,
        Some("bitshuffle") => BloscShuffleMode::BitShuffle,
        Some(s) => return Err(bad(format!("blosc shuffle {s:?}"))),
    })
}

fn as_u64(v: Option<&Value>, default: u64) -> u64 {
    v.and_then(Value::as_u64).unwrap_or(default)
}

impl CodecChain {
    /// The chain of a Zarr v3 `codecs` list.
    ///
    /// # Errors
    ///
    /// A list without a codec from elements to bytes, codecs out of order,
    /// and codecs this crate does not read.
    pub fn from_v3(list: &Value) -> Result<Self> {
        let list = list.as_array().ok_or_else(|| bad("not a list"))?;
        let mut transpose: Option<Vec<usize>> = None;
        let mut to_bytes = None;
        let mut bytes = Vec::new();
        for codec in list {
            let name = codec
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| bad("a codec without a name"))?;
            let c = cfg(codec);
            let get = |k: &str| c.and_then(|c| c.get(k));
            match name {
                "transpose" => {
                    if to_bytes.is_some() || transpose.is_some() {
                        return Err(unsupported("transpose after another transpose or after bytes"));
                    }
                    let order = get("order").and_then(Value::as_array).ok_or_else(|| bad("transpose without order"))?;
                    let order: Vec<usize> = order
                        .iter()
                        .map(|v| v.as_u64().map(|n| n as usize))
                        .collect::<Option<_>>()
                        .ok_or_else(|| bad("transpose order"))?;
                    transpose = Some(order);
                }
                "bytes" => {
                    if to_bytes.is_some() {
                        return Err(bad("two codecs from elements to bytes"));
                    }
                    to_bytes = Some(ToBytes::Bytes(match get("endian").and_then(Value::as_str) {
                        None => None,
                        Some("little") => Some(Endian::Little),
                        Some("big") => Some(Endian::Big),
                        Some(e) => return Err(bad(format!("bytes endian {e:?}"))),
                    }));
                }
                "sharding_indexed" => {
                    if to_bytes.is_some() {
                        return Err(bad("two codecs from elements to bytes"));
                    }
                    let chunk_shape: Vec<u64> = get("chunk_shape")
                        .and_then(Value::as_array)
                        .and_then(|a| a.iter().map(Value::as_u64).collect())
                        .ok_or_else(|| bad("sharding without chunk_shape"))?;
                    let codecs = CodecChain::from_v3(get("codecs").ok_or_else(|| bad("sharding without codecs"))?)?;
                    let index_codecs = match get("index_codecs") {
                        Some(v) => CodecChain::from_v3(v)?,
                        None => CodecChain::plain(Some(Endian::Little)),
                    };
                    let index_at_end = match get("index_location").and_then(Value::as_str) {
                        None | Some("end") => true,
                        Some("start") => false,
                        Some(s) => return Err(bad(format!("sharding index_location {s:?}"))),
                    };
                    to_bytes = Some(ToBytes::Sharding(Box::new(Sharding { chunk_shape, codecs, index_codecs, index_at_end })));
                }
                _ => {
                    if to_bytes.is_none() {
                        return Err(bad(format!("{name} before the codec from elements to bytes")));
                    }
                    bytes.push(match name {
                        "blosc" => BytesCodec::Blosc(Blosc {
                            cname: get("cname").and_then(Value::as_str).unwrap_or("lz4").to_string(),
                            clevel: as_u64(get("clevel"), 5) as u8,
                            shuffle: parse_shuffle_v3(get("shuffle"))?,
                            typesize: get("typesize").and_then(Value::as_u64).map(|n| n as usize),
                            blocksize: as_u64(get("blocksize"), 0) as usize,
                        }),
                        "zstd" => BytesCodec::Zstd {
                            level: get("level").and_then(Value::as_i64).unwrap_or(0) as i32,
                            checksum: get("checksum").and_then(Value::as_bool).unwrap_or(false),
                        },
                        "gzip" => BytesCodec::Gzip { level: as_u64(get("level"), 5) as u32 },
                        "zlib" | "numcodecs.zlib" => BytesCodec::Zlib { level: as_u64(get("level"), 5) as u32 },
                        "crc32c" => BytesCodec::Crc32c,
                        _ => return Err(unsupported(format!("{name:?}"))),
                    });
                }
            }
        }
        let to_bytes = to_bytes.ok_or_else(|| bad("no codec from elements to bytes"))?;
        // A shard is read through its own index and its inner chunks' codecs.
        // Codecs around `sharding_indexed` (a transpose of the shard, or bytes
        // codecs over the whole of it) are not applied by that read, so a
        // chain that names them is refused instead of read as if it did not:
        // the index would be looked for in bytes still encoded, and the axes
        // taken in the wrong order.
        if matches!(to_bytes, ToBytes::Sharding(_)) && (transpose.is_some() || !bytes.is_empty()) {
            return Err(unsupported("order: a transpose before `sharding_indexed`, or bytes codecs after it"));
        }
        Ok(CodecChain { transpose, to_bytes, bytes })
    }

    /// The chain a Zarr v2 array's `order`, `filters` and `compressor` amount
    /// to, for elements stored in `endian` order.
    ///
    /// # Errors
    ///
    /// Filters, an order other than C or F, and compressors this crate does
    /// not read.
    pub fn from_v2(rank: usize, order: &str, filters: &Value, compressor: &Value, endian: Endian, size: usize) -> Result<Self> {
        if !(filters.is_null() || filters.as_array().is_some_and(Vec::is_empty)) {
            return Err(unsupported(format!("zarr v2 filters {filters}")));
        }
        let transpose = match order {
            "C" => None,
            "F" => Some((0..rank).rev().collect()),
            _ => return Err(bad(format!("zarr v2 order {order:?}"))),
        };
        let mut bytes = Vec::new();
        if !compressor.is_null() {
            let id = compressor.get("id").and_then(Value::as_str).ok_or_else(|| bad("v2 compressor without an id"))?;
            let get = |k: &str| compressor.get(k);
            bytes.push(match id {
                "blosc" => BytesCodec::Blosc(Blosc {
                    cname: get("cname").and_then(Value::as_str).unwrap_or("lz4").to_string(),
                    clevel: as_u64(get("clevel"), 5) as u8,
                    shuffle: match get("shuffle").and_then(Value::as_i64).unwrap_or(1) {
                        0 => BloscShuffleMode::NoShuffle,
                        2 => BloscShuffleMode::BitShuffle,
                        // -1 asks for a bit shuffle of bytes and a byte
                        // shuffle of anything wider; a frame says which.
                        -1 if size == 1 => BloscShuffleMode::BitShuffle,
                        _ => BloscShuffleMode::Shuffle,
                    },
                    typesize: Some(size),
                    blocksize: as_u64(get("blocksize"), 0) as usize,
                }),
                "zstd" => BytesCodec::Zstd {
                    level: get("level").and_then(Value::as_i64).unwrap_or(0) as i32,
                    checksum: get("checksum").and_then(Value::as_bool).unwrap_or(false),
                },
                "gzip" => BytesCodec::Gzip { level: as_u64(get("level"), 5) as u32 },
                "zlib" => BytesCodec::Zlib { level: as_u64(get("level"), 5) as u32 },
                _ => return Err(unsupported(format!("zarr v2 compressor {id:?}"))),
            });
        }
        let to_bytes = ToBytes::Bytes(if size == 1 { None } else { Some(endian) });
        Ok(CodecChain { transpose, to_bytes, bytes })
    }

    /// The chain of the `bytes` codec alone, in `endian` order.
    pub fn plain(endian: Option<Endian>) -> Self {
        CodecChain { transpose: None, to_bytes: ToBytes::Bytes(endian), bytes: Vec::new() }
    }

    /// The chain as a Zarr v3 `codecs` list.
    pub fn to_v3(&self) -> Value {
        use serde_json::json;
        let mut list = Vec::new();
        if let Some(order) = &self.transpose {
            list.push(json!({"name": "transpose", "configuration": {"order": order}}));
        }
        list.push(match &self.to_bytes {
            ToBytes::Bytes(None) => json!({"name": "bytes"}),
            ToBytes::Bytes(Some(e)) => {
                let endian = if *e == Endian::Little { "little" } else { "big" };
                json!({"name": "bytes", "configuration": {"endian": endian}})
            }
            ToBytes::Sharding(s) => json!({"name": "sharding_indexed", "configuration": {
                "chunk_shape": s.chunk_shape,
                "codecs": s.codecs.to_v3(),
                "index_codecs": s.index_codecs.to_v3(),
                "index_location": if s.index_at_end { "end" } else { "start" },
            }}),
        });
        for c in &self.bytes {
            list.push(match c {
                BytesCodec::Blosc(b) => {
                    let shuffle = match b.shuffle {
                        BloscShuffleMode::NoShuffle => "noshuffle",
                        BloscShuffleMode::Shuffle => "shuffle",
                        BloscShuffleMode::BitShuffle => "bitshuffle",
                    };
                    let mut cfg = serde_json::Map::new();
                    cfg.insert("cname".into(), json!(b.cname));
                    cfg.insert("clevel".into(), json!(b.clevel));
                    cfg.insert("shuffle".into(), json!(shuffle));
                    if let Some(t) = b.typesize {
                        cfg.insert("typesize".into(), json!(t));
                    }
                    cfg.insert("blocksize".into(), json!(b.blocksize));
                    json!({"name": "blosc", "configuration": cfg})
                }
                BytesCodec::Zstd { level, checksum } => {
                    json!({"name": "zstd", "configuration": {"level": level, "checksum": checksum}})
                }
                BytesCodec::Gzip { level } => json!({"name": "gzip", "configuration": {"level": level}}),
                BytesCodec::Zlib { level } => json!({"name": "numcodecs.zlib", "configuration": {"level": level}}),
                BytesCodec::Crc32c => json!({"name": "crc32c"}),
            });
        }
        Value::Array(list)
    }

    /// Encode one chunk's elements, of type `dtype` in C order and
    /// little-endian bytes, through the chain.
    ///
    /// # Errors
    ///
    /// A shard, which the writer assembles itself, and a transpose, which no
    /// petunia writer emits.
    pub fn encode(&self, elements: &[u8], dtype: DataType) -> Result<Vec<u8>> {
        let ToBytes::Bytes(endian) = self.to_bytes else {
            return Err(unsupported("sharding_indexed inside an encode of one chunk"));
        };
        if self.transpose.as_ref().is_some_and(|o| !o.iter().enumerate().all(|(i, &a)| i == a)) {
            return Err(unsupported("transpose on write"));
        }
        let size = dtype.size();
        let mut data: std::borrow::Cow<'_, [u8]> = std::borrow::Cow::Borrowed(elements);
        if endian == Some(Endian::Big) && size > 1 {
            let mut swapped = elements.to_vec();
            swap_bytes(&mut swapped, size);
            data = std::borrow::Cow::Owned(swapped);
        }
        for codec in &self.bytes {
            data = std::borrow::Cow::Owned(encode_one(codec, &data));
        }
        Ok(data.into_owned())
    }

    /// The most bytes `stored` can decode to through the chain's codecs from
    /// bytes to bytes, where its length or its own header bounds them, and
    /// `None` where neither does. A chunk that is given more than that cannot
    /// be filled, so a caller need set no buffer aside for it.
    ///
    /// The bounds are those of the formats. A value with no compressor holds
    /// its own length. A blosc frame states what it decodes to. A DEFLATE
    /// stream holds at most 1032 times its length, its longest match being
    /// 258 bytes in two bits. A zstd block holds at most 128 KiB and takes
    /// four bytes at the least, three of header and the one it repeats.
    pub(crate) fn most_decoded(&self, stored: &[u8]) -> Option<usize> {
        let sums = self.bytes.iter().rev().take_while(|c| **c == BytesCodec::Crc32c).count();
        let len = stored.len().saturating_sub(4 * sums);
        match &self.bytes[..self.bytes.len() - sums] {
            [] => Some(len),
            [BytesCodec::Blosc(_)] => petunia_blosc::header(&stored[..len]).ok().map(|h| h.decoded_len),
            [BytesCodec::Zstd { .. }] => Some((len / 4).saturating_mul(ZSTD_BLOCK)),
            [BytesCodec::Gzip { .. } | BytesCodec::Zlib { .. }] => Some(most_inflated(len)),
            _ => None,
        }
    }

    /// The shard layout, when the chain is a shard of inner chunks.
    pub fn sharding(&self) -> Option<&Sharding> {
        match &self.to_bytes {
            ToBytes::Sharding(s) => Some(s),
            ToBytes::Bytes(_) => None,
        }
    }

    /// Decode a chunk's `stored` bytes into `out`, which holds the chunk's
    /// elements, `shape` of type `dtype`, in C order and little-endian bytes.
    ///
    /// # Errors
    ///
    /// A stored value that does not decode, or decodes to another length, a
    /// checksum that does not match, and a shard, which the region read
    /// takes apart itself.
    pub fn decode(&self, stored: &[u8], shape: &[u64], dtype: DataType, out: &mut [u8]) -> Result<()> {
        self.decode_split(stored, shape, dtype, out, 1)
    }

    /// [`CodecChain::decode`] on up to `budget` threads, the caller among
    /// them, where the stored value is made of parts that decode apart, as
    /// the blocks of a blosc frame do. Any other value decodes on the caller.
    ///
    /// # Errors
    ///
    /// As [`CodecChain::decode`].
    pub fn decode_split(&self, stored: &[u8], shape: &[u64], dtype: DataType, out: &mut [u8], budget: usize) -> Result<()> {
        let ToBytes::Bytes(endian) = self.to_bytes else {
            return Err(unsupported("sharding_indexed inside a decode of one chunk"));
        };
        let size = dtype.size();
        let swap = endian == Some(Endian::Big) && size > 1;
        let transposed = self.transpose.as_ref().filter(|o| !o.iter().enumerate().all(|(i, &a)| i == a));
        if let Some(order) = transposed {
            SCRATCH.with(|s| -> Result<()> {
                let mut enc = s.borrow_mut();
                // Every byte is written, or the decode is an error.
                if enc.capacity() < out.len() {
                    *enc = crate::array::pool::zeroed(out.len())?;
                }
                enc.resize(out.len(), 0);
                let put = decode_bytes(&self.bytes, stored, &mut enc, budget).and_then(|()| {
                    if swap {
                        swap_bytes(&mut enc, size);
                    }
                    untranspose(&enc, out, shape, order, size)
                });
                if enc.capacity() > SCRATCH_KEPT {
                    *enc = Vec::new();
                }
                put
            })
        } else {
            decode_bytes(&self.bytes, stored, out, budget)?;
            if swap {
                swap_bytes(out, size);
            }
            Ok(())
        }
    }
}

/// The most bytes one block of a zstd frame decodes to.
const ZSTD_BLOCK: usize = 128 << 10;

/// The most bytes a DEFLATE stream of `len` bytes holds, in a zlib or gzip
/// wrapper or in none.
fn most_inflated(len: usize) -> usize {
    len.saturating_mul(1032).saturating_add(4096)
}

/// The most bytes of [`SCRATCH`] a thread keeps for its next chunk.
const SCRATCH_KEPT: usize = 16 << 20;

thread_local! {
    /// A thread's buffer for a transposed chunk before it is put in order.
    static SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// The bytes-to-bytes codecs of `codecs` undone in reverse over `stored`,
/// the last of them writing `out`, which the result must fill exactly.
fn decode_bytes(codecs: &[BytesCodec], stored: &[u8], out: &mut [u8], budget: usize) -> Result<()> {
    let n = out.len();
    // Checksums applied last come off first, without a copy.
    let mut end = codecs.len();
    let mut data = stored;
    while end > 0 && codecs[end - 1] == BytesCodec::Crc32c {
        data = strip_crc32c(data)?;
        end -= 1;
    }
    match end {
        0 => {
            if data.len() != n {
                return Err(Error::InvalidFormat(format!("zarr chunk: {} bytes stored for {n} decoded", data.len())));
            }
            out.copy_from_slice(data);
            Ok(())
        }
        1 => decode_one_into(&codecs[0], data, out, budget),
        // Several compressors, which no writer in use chains: every step but
        // the first codec's goes through a buffer of its own.
        _ => {
            let mut cur = decode_one_to_vec(&codecs[end - 1], data, n)?;
            for codec in codecs[1..end - 1].iter().rev() {
                cur = decode_one_to_vec(codec, &cur, n)?;
            }
            decode_one_into(&codecs[0], &cur, out, budget)
        }
    }
}

fn strip_crc32c(data: &[u8]) -> Result<&[u8]> {
    let Some((body, sum)) = data.split_last_chunk::<4>() else {
        return Err(Error::InvalidFormat("zarr crc32c: a value shorter than its checksum".into()));
    };
    if crc32c(body) != u32::from_le_bytes(*sum) {
        return Err(Error::InvalidFormat("zarr crc32c: the checksum does not match".into()));
    }
    Ok(body)
}

/// One compressor's decode of `data` into `out`, which it must fill, on up
/// to `budget` threads where the value divides.
fn decode_one_into(codec: &BytesCodec, data: &[u8], out: &mut [u8], budget: usize) -> Result<()> {
    let n = out.len();
    let got = match codec {
        BytesCodec::Blosc(_) => petunia_blosc::decode_into_split(data, out, budget).map_err(Error::decode)?,
        BytesCodec::Zstd { .. } => zstd_all(data, out)?,
        BytesCodec::Zlib { .. } => petunia_codec::deflate::inflate_zlib_into(data, out)?,
        BytesCodec::Gzip { .. } => petunia_codec::deflate::inflate_gzip_into(data, out)?,
        BytesCodec::Crc32c => {
            let body = strip_crc32c(data)?;
            if body.len() != n {
                return Err(Error::InvalidFormat(format!("zarr chunk: {} bytes stored for {n} decoded", body.len())));
            }
            out.copy_from_slice(body);
            n
        }
    };
    if got != n {
        return Err(Error::InvalidFormat(format!("zarr chunk: decoded {got} bytes of {n}")));
    }
    Ok(())
}

thread_local! {
    /// A thread's zstd decoder, whose tables outlive one chunk.
    static ZSTD: RefCell<petunia_zstd::Decoder> = RefCell::new(petunia_zstd::Decoder::new());
}

/// Every zstd frame of `data` decoded into `out`, through the thread's
/// decoder; the bytes written.
fn zstd_all(mut data: &[u8], out: &mut [u8]) -> Result<usize> {
    ZSTD.with(|d| {
        let mut d = d.borrow_mut();
        let mut written = 0;
        while !data.is_empty() {
            let f = d.decode_frame(data, &mut out[written..]).map_err(Error::decode)?;
            data = &data[f.consumed..];
            written += f.written;
        }
        Ok(written)
    })
}

/// One codec's decode of `data` when another still follows, so its length is
/// not known; a step stops at four times the chunk or 1 MiB. A DEFLATE step
/// sets aside no more than `data` can hold, as the chunk's size is what its
/// `zarr.json` claims and a damaged one may claim any.
fn decode_one_to_vec(codec: &BytesCodec, data: &[u8], n: usize) -> Result<Vec<u8>> {
    let limit = n.saturating_mul(4).max(1 << 20);
    let inflated = || crate::array::pool::zeroed(limit.min(most_inflated(data.len())));
    Ok(match codec {
        BytesCodec::Blosc(_) => petunia_blosc::decode_to_vec(data, limit).map_err(Error::decode)?,
        BytesCodec::Zstd { .. } => petunia_zstd::decode_to_vec(data, limit).map_err(Error::decode)?,
        BytesCodec::Zlib { .. } => {
            let mut out = inflated()?;
            let len = petunia_codec::deflate::inflate_zlib_into(data, &mut out)?;
            out.truncate(len);
            out
        }
        BytesCodec::Gzip { .. } => {
            let mut out = inflated()?;
            let len = petunia_codec::deflate::inflate_gzip_into(data, &mut out)?;
            out.truncate(len);
            out
        }
        BytesCodec::Crc32c => strip_crc32c(data)?.to_vec(),
    })
}

/// One bytes-to-bytes codec's encode of `data`.
fn encode_one(codec: &BytesCodec, data: &[u8]) -> Vec<u8> {
    match codec {
        BytesCodec::Blosc(b) => {
            use petunia_blosc::{Compressor, Shuffle};
            let compressor = match BloscCompressor::from_name(&b.cname).unwrap_or(BloscCompressor::LZ4) {
                BloscCompressor::BloscLZ => Compressor::BloscLz,
                BloscCompressor::LZ4 => Compressor::Lz4,
                BloscCompressor::LZ4HC => Compressor::Lz4Hc,
                BloscCompressor::Snappy => Compressor::Snappy,
                BloscCompressor::Zlib => Compressor::Zlib,
                BloscCompressor::Zstd => Compressor::Zstd,
            };
            let shuffle = match b.shuffle {
                BloscShuffleMode::NoShuffle => Shuffle::None,
                BloscShuffleMode::Shuffle => Shuffle::Byte,
                BloscShuffleMode::BitShuffle => Shuffle::Bit,
            };
            petunia_blosc::encode(data, &petunia_blosc::Options {
                compressor,
                level: b.clevel,
                shuffle,
                typesize: b.typesize.unwrap_or(1),
                block_size: b.blocksize,
            })
        }
        BytesCodec::Zstd { level, checksum } => petunia_zstd::encode(data, *level, *checksum),
        BytesCodec::Zlib { level } => petunia_codec::deflate::compress_zlib(data, (*level).min(9) as u8),
        BytesCodec::Gzip { level } => gzip_member(data, (*level).min(9) as u8),
        BytesCodec::Crc32c => {
            let mut out = Vec::with_capacity(data.len() + 4);
            out.extend_from_slice(data);
            out.extend_from_slice(&crc32c(data).to_le_bytes());
            out
        }
    }
}

/// `data` as one gzip member (RFC 1952). The member is a header naming
/// nothing, the deflate stream of the zlib one, and the CRC-32 and length of
/// `data`.
fn gzip_member(data: &[u8], level: u8) -> Vec<u8> {
    let zlib = petunia_codec::deflate::compress_zlib(data, level);
    let body = &zlib[2..zlib.len() - 4];
    let mut out = Vec::with_capacity(body.len() + 18);
    out.extend_from_slice(&[0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff]);
    out.extend_from_slice(body);
    out.extend_from_slice(&crate::crc::crc32(data).to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out
}

/// Reverse the bytes of every `size`-byte element of `buf` in place.
fn swap_bytes(buf: &mut [u8], size: usize) {
    match size {
        2 => buf.as_chunks_mut::<2>().0.iter_mut().for_each(|e| e.reverse()),
        4 => buf.as_chunks_mut::<4>().0.iter_mut().for_each(|e| *e = u32::from_le_bytes(*e).swap_bytes().to_le_bytes()),
        8 => buf.as_chunks_mut::<8>().0.iter_mut().for_each(|e| *e = u64::from_le_bytes(*e).swap_bytes().to_le_bytes()),
        _ => buf.chunks_exact_mut(size).for_each(<[u8]>::reverse),
    }
}

/// Undo a transpose. `enc` holds the chunk with its axes in `order`, so its
/// axis `i` is the chunk's axis `order[i]`; `out` takes the chunk in C order.
fn untranspose(enc: &[u8], out: &mut [u8], shape: &[u64], order: &[usize], size: usize) -> Result<()> {
    let rank = shape.len();
    if order.len() != rank {
        return Err(bad(format!("transpose order {order:?} for rank {rank}")));
    }
    const MAX_STACK_RANK: usize = 8;
    if rank <= MAX_STACK_RANK {
        let mut seen = [false; MAX_STACK_RANK];
        if !order.iter().all(|&a| a < rank && !std::mem::replace(&mut seen[a], true)) {
            return Err(bad(format!("transpose order {order:?} for rank {rank}")));
        }
        let mut sh = [0usize; MAX_STACK_RANK];
        for i in 0..rank {
            sh[i] = shape[i] as usize;
        }
        let mut stride = [size; MAX_STACK_RANK];
        for a in (0..rank.saturating_sub(1)).rev() {
            stride[a] = stride[a + 1] * sh[a + 1];
        }
        let mut enc_shape = [0usize; MAX_STACK_RANK];
        let mut enc_stride = [0usize; MAX_STACK_RANK];
        for i in 0..rank {
            enc_shape[i] = sh[order[i]];
            enc_stride[i] = stride[order[i]];
        }
        let mut idx = [0usize; MAX_STACK_RANK];
        untranspose_loop(enc, out, &enc_shape[..rank], &enc_stride[..rank], &mut idx[..rank], size);
        return Ok(());
    }
    let mut seen = vec![false; rank];
    if !order.iter().all(|&a| a < rank && !std::mem::replace(&mut seen[a], true)) {
        return Err(bad(format!("transpose order {order:?} for rank {rank}")));
    }
    let shape: Vec<usize> = shape.iter().map(|&n| n as usize).collect();
    let mut stride = vec![size; rank];
    for a in (0..rank.saturating_sub(1)).rev() {
        stride[a] = stride[a + 1] * shape[a + 1];
    }
    let enc_shape: Vec<usize> = order.iter().map(|&a| shape[a]).collect();
    let enc_stride: Vec<usize> = order.iter().map(|&a| stride[a]).collect();
    let mut idx = vec![0usize; rank];
    untranspose_loop(enc, out, &enc_shape, &enc_stride, &mut idx, size);
    Ok(())
}

fn untranspose_loop(
    enc: &[u8],
    out: &mut [u8],
    enc_shape: &[usize],
    enc_stride: &[usize],
    idx: &mut [usize],
    size: usize,
) {
    let rank = enc_shape.len();
    macro_rules! run_fixed {
        ($n:literal) => {{
            let mut at = 0usize;
            for e in enc.as_chunks::<$n>().0 {
                out[at..at + $n].copy_from_slice(e);
                let mut a = rank;
                while a > 0 {
                    a -= 1;
                    idx[a] += 1;
                    at += enc_stride[a];
                    if idx[a] < enc_shape[a] {
                        break;
                    }
                    at -= enc_stride[a] * enc_shape[a];
                    idx[a] = 0;
                }
            }
        }};
    }
    match size {
        1 => run_fixed!(1),
        2 => run_fixed!(2),
        4 => run_fixed!(4),
        8 => run_fixed!(8),
        _ => {
            let mut at = 0usize;
            for e in enc.chunks_exact(size) {
                out[at..at + size].copy_from_slice(e);
                let mut a = rank;
                while a > 0 {
                    a -= 1;
                    idx[a] += 1;
                    at += enc_stride[a];
                    if idx[a] < enc_shape[a] {
                        break;
                    }
                    at -= enc_stride[a] * enc_shape[a];
                    idx[a] = 0;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn v3_lists_parse_in_order() {
        let c = CodecChain::from_v3(&json!([
            {"name": "transpose", "configuration": {"order": [1, 0]}},
            {"name": "bytes", "configuration": {"endian": "big"}},
            {"name": "zstd", "configuration": {"level": 3, "checksum": true}},
            {"name": "crc32c"}
        ]))
        .unwrap();
        assert_eq!(c.transpose, Some(vec![1, 0]));
        assert_eq!(c.to_bytes, ToBytes::Bytes(Some(Endian::Big)));
        assert_eq!(c.bytes, [BytesCodec::Zstd { level: 3, checksum: true }, BytesCodec::Crc32c]);
        assert!(CodecChain::from_v3(&json!([{"name": "zstd"}])).is_err());
        assert!(CodecChain::from_v3(&json!([{"name": "bytes"}, {"name": "bz2"}])).is_err());
        let s = CodecChain::from_v3(&json!([{"name": "sharding_indexed", "configuration": {
            "chunk_shape": [2, 2], "codecs": [{"name": "bytes"}],
            "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}]}}]))
        .unwrap();
        let s = s.sharding().unwrap();
        assert!(s.index_at_end);
        assert_eq!(s.chunk_shape, [2, 2]);
        assert_eq!(s.index_codecs.bytes, [BytesCodec::Crc32c]);
    }

    #[test]
    fn codecs_around_a_shard_are_refused() {
        let shard = json!({"name": "sharding_indexed", "configuration": {
            "chunk_shape": [16, 16],
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}],
        }});
        assert!(CodecChain::from_v3(&json!([shard.clone()])).is_ok());
        let after = CodecChain::from_v3(&json!([shard.clone(), {"name": "crc32c"}]));
        assert!(matches!(after, Err(Error::UnsupportedFormat(_))), "bytes codecs after a shard");
        let before = CodecChain::from_v3(&json!([{"name": "transpose", "configuration": {"order": [1, 0]}}, shard]));
        assert!(matches!(before, Err(Error::UnsupportedFormat(_))), "a transpose before a shard");
    }

    #[test]
    fn a_transposed_big_endian_chunk_with_a_checksum_decodes() {
        // A 2 x 3 chunk of u16, stored with axes swapped (3 x 2), big-endian.
        let shape = [2u64, 3];
        let want: Vec<u16> = vec![1, 2, 3, 4, 5, 6];
        let mut stored = Vec::new();
        for c in 0..3 {
            for r in 0..2 {
                stored.extend_from_slice(&want[r * 3 + c].to_be_bytes());
            }
        }
        let sum = crc32c(&stored);
        stored.extend_from_slice(&sum.to_le_bytes());
        let chain = CodecChain {
            transpose: Some(vec![1, 0]),
            to_bytes: ToBytes::Bytes(Some(Endian::Big)),
            bytes: vec![BytesCodec::Crc32c],
        };
        let mut out = vec![0u8; 12];
        chain.decode(&stored, &shape, DataType::UInt16, &mut out).unwrap();
        let got: Vec<u16> = out.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect();
        assert_eq!(got, want);
        *stored.last_mut().unwrap() ^= 1;
        assert!(chain.decode(&stored, &shape, DataType::UInt16, &mut out).is_err());
    }

    #[test]
    fn a_thread_keeps_no_more_scratch_than_its_limit() {
        let chain = CodecChain { transpose: Some(vec![1, 0]), to_bytes: ToBytes::Bytes(None), bytes: vec![] };
        let kept = || SCRATCH.with(|s| s.borrow().capacity());
        let decode = |columns: usize| {
            let stored: Vec<u8> = (0..2 * columns).map(|i| (i / 2 * 3 + i % 2) as u8).collect();
            let mut out = vec![0; stored.len()];
            chain.decode(&stored, &[2, columns as u64], DataType::UInt8, &mut out).unwrap();
            let (one, two) = out.split_at(columns);
            assert!(one.iter().zip(two).enumerate().all(|(i, (&a, &b))| a == (3 * i) as u8 && b == a.wrapping_add(1)));
        };
        decode(1000);
        assert!(kept() >= 2000);
        // A chunk smaller than the last leaves nothing of it behind.
        decode(10);
        decode(SCRATCH_KEPT / 2 + 1);
        assert_eq!(kept(), 0);
    }

    /// A step of a chain of compressors sets aside what its input can hold
    /// and no more, whatever size the chunk is given. No memory holds four
    /// times this one.
    #[test]
    fn a_step_between_two_compressors_is_bounded_by_its_input() {
        let data = b"a value between two codecs";
        for codec in [BytesCodec::Gzip { level: 1 }, BytesCodec::Zlib { level: 1 }] {
            let stored = encode_one(&codec, data);
            assert_eq!(decode_one_to_vec(&codec, &stored, usize::MAX / 2).unwrap(), data, "{codec:?}");
        }
    }

    /// What a stored value can decode to, by its length or its own header,
    /// is never less than what it does decode to.
    #[test]
    fn the_most_a_value_decodes_to_covers_what_it_holds() {
        let blosc = |cname: &str| BytesCodec::Blosc(Blosc { cname: cname.into(), clevel: 9, shuffle: BloscShuffleMode::Shuffle, typesize: Some(1), blocksize: 0 });
        let noise: Vec<u8> = (0..70_000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        for data in [vec![], vec![9u8; 1], vec![0u8; 3 << 20], vec![255u8; (1 << 20) + 1], noise] {
            for bytes in [
                vec![],
                vec![BytesCodec::Crc32c],
                vec![BytesCodec::Zstd { level: 1, checksum: false }],
                vec![BytesCodec::Zstd { level: 22, checksum: true }, BytesCodec::Crc32c],
                vec![BytesCodec::Gzip { level: 9 }],
                vec![BytesCodec::Zlib { level: 9 }, BytesCodec::Crc32c, BytesCodec::Crc32c],
                vec![blosc("zstd")],
                vec![blosc("blosclz"), BytesCodec::Crc32c],
            ] {
                let chain = CodecChain { transpose: None, to_bytes: ToBytes::Bytes(None), bytes };
                let stored = chain.encode(&data, DataType::UInt8).unwrap();
                let most = chain.most_decoded(&stored).expect("a bound for one compressor");
                assert!(most >= data.len(), "{:?}: {most} for {} bytes in {}", chain.bytes, data.len(), stored.len());
            }
        }
        // Two compressors give none.
        let two = CodecChain { transpose: None, to_bytes: ToBytes::Bytes(None), bytes: vec![BytesCodec::Gzip { level: 1 }, BytesCodec::Zstd { level: 1, checksum: false }] };
        assert_eq!(two.most_decoded(&[0; 64]), None);
        // A zstd frame of blocks that each repeat one byte 128 KiB times is
        // the most a value of its length holds.
        let mut blank = vec![0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x58];
        for last in [0u32, 0, 1] {
            blank.extend_from_slice(&((128u32 << 10) << 3 | 1 << 1 | last).to_le_bytes()[..3]);
            blank.push(7);
        }
        let chain = CodecChain { transpose: None, to_bytes: ToBytes::Bytes(None), bytes: vec![BytesCodec::Zstd { level: 1, checksum: false }] };
        let mut out = vec![0u8; 3 * (128 << 10)];
        chain.decode(&blank, &[out.len() as u64], DataType::UInt8, &mut out).unwrap();
        assert!(out.iter().all(|&b| b == 7));
        assert!(chain.most_decoded(&blank).unwrap() >= out.len());
    }

    #[test]
    fn untranspose_handles_three_axes() {
        // Chunk shape (2, 3, 4), stored with order [2, 0, 1].
        let shape = [2u64, 3, 4];
        let n = 24;
        let val = |i: usize, j: usize, k: usize| (i * 12 + j * 4 + k) as u8;
        let mut enc = Vec::with_capacity(n);
        for k in 0..4 {
            for i in 0..2 {
                for j in 0..3 {
                    enc.push(val(i, j, k));
                }
            }
        }
        let mut out = vec![0u8; n];
        untranspose(&enc, &mut out, &shape, &[2, 0, 1], 1).unwrap();
        assert_eq!(out, (0..24u8).collect::<Vec<_>>());
    }

    #[test]
    fn every_codec_decodes_what_it_encodes() {
        let elements: Vec<u8> = (0..4096u32).flat_map(|i| (((i * 37) % 1000) as u16).to_le_bytes()).collect();
        let shape = [64u64, 32];
        let blosc = |cname: &str, shuffle| BytesCodec::Blosc(Blosc { cname: cname.into(), clevel: 5, shuffle, typesize: Some(2), blocksize: 0 });
        for bytes in [
            vec![],
            vec![BytesCodec::Zstd { level: 3, checksum: false }],
            vec![BytesCodec::Gzip { level: 6 }],
            vec![BytesCodec::Zlib { level: 6 }],
            vec![blosc("zstd", BloscShuffleMode::BitShuffle)],
            vec![blosc("lz4", BloscShuffleMode::Shuffle), BytesCodec::Crc32c],
            vec![BytesCodec::Crc32c],
        ] {
            for endian in [Some(Endian::Little), Some(Endian::Big)] {
                let chain = CodecChain { transpose: None, to_bytes: ToBytes::Bytes(endian), bytes: bytes.clone() };
                let stored = chain.encode(&elements, DataType::UInt16).unwrap();
                let mut back = vec![0u8; elements.len()];
                chain.decode(&stored, &shape, DataType::UInt16, &mut back).unwrap();
                assert_eq!(back, elements, "{:?}", chain.bytes);
                let reparsed = CodecChain::from_v3(&chain.to_v3()).unwrap();
                assert_eq!(reparsed, chain);
            }
        }
    }

    #[test]
    fn a_chunk_that_does_not_match_its_checksum_is_refused() {
        // Every codec that stores one, alone and with another after it. A
        // flipped bit is an error, or changes nothing: a gzip header has
        // fields that do not matter.
        let elements: Vec<u8> = (0..2048u32).map(|i| (i / 40 % 50) as u8 + (((i * i) >> 9) & 3) as u8).collect();
        for bytes in [
            vec![BytesCodec::Zstd { level: 3, checksum: true }],
            vec![BytesCodec::Gzip { level: 6 }],
            vec![BytesCodec::Crc32c],
            vec![BytesCodec::Zstd { level: 3, checksum: true }, BytesCodec::Gzip { level: 1 }],
            vec![BytesCodec::Gzip { level: 6 }, BytesCodec::Zstd { level: 3, checksum: true }],
        ] {
            let chain = CodecChain { transpose: None, to_bytes: ToBytes::Bytes(None), bytes };
            let good = chain.encode(&elements, DataType::UInt8).unwrap();
            let mut back = vec![0u8; elements.len()];
            chain.decode(&good, &[2048], DataType::UInt8, &mut back).unwrap();
            assert_eq!(back, elements, "{:?}", chain.bytes);
            let mut refused = 0;
            for at in 0..good.len() {
                let mut bad = good.clone();
                bad[at] ^= 1 << (at % 8);
                match chain.decode(&bad, &[2048], DataType::UInt8, &mut back) {
                    Ok(()) => assert!(back == elements, "{:?}, byte {at}", chain.bytes),
                    Err(_) => refused += 1,
                }
            }
            assert!(refused + 20 > good.len(), "{:?}: {refused} of {} refused", chain.bytes, good.len());
        }
    }
}
