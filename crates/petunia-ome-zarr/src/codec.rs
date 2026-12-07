// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The `blosc` and `zstd` codecs, through petunia's own Blosc frames and
//! zstd frames, registered with the general zarr layer the oracle tests read
//! through. That layer links C libraries for these two names, so without
//! these it could not decode the stores the tests compare against.
//!
//! A Zarr v2 array's compressor reaches the v3 constructor in its numcodecs
//! form, which both accept.

use std::borrow::Cow;
use std::cell::RefCell;
use std::sync::{Arc, OnceLock};

use zarrs::array::codec::api::{
    BytesPartialDecoderTraits, BytesToBytesCodecTraits, Codec, CodecError, CodecMetadataOptions, CodecOptions,
    CodecPluginV2, CodecPluginV3, CodecTraits, CodecTraitsV2, CodecTraitsV3, PartialDecoderCapability,
    PartialEncoderCapability, RecommendedConcurrency,
};
use zarrs::storage::StorageError;
use zarrs::storage::byte_range::{ByteRangeIterator, InvalidByteRangeError};
use zarrs::array::{ArrayBytesRaw, BytesRepresentation};
use zarrs::metadata::v2::MetadataV2;
use zarrs::metadata::v3::MetadataV3;
use zarrs::metadata::Configuration;
use zarrs::metadata_ext::codec::blosc::{
    BloscCodecConfiguration, BloscCodecConfigurationNumcodecs, BloscCodecConfigurationV1, BloscCompressionLevel,
    BloscCompressor, BloscShuffleMode, BloscShuffleModeNumcodecs,
};
use zarrs::metadata_ext::codec::zstd::{ZstdCodecConfiguration, ZstdCodecConfigurationV1, ZstdCompressionLevel};
use zarrs::plugin::{PluginCreateError, ZarrVersion};

/// The largest chunk a frame without a declared size may decode to.
const UNSIZED_LIMIT: usize = 1 << 31;

/// The `blosc` codec.
#[derive(Clone, Debug)]
pub struct BloscCodec {
    cname: BloscCompressor,
    clevel: BloscCompressionLevel,
    shuffle: BloscShuffleMode,
    /// The element width for the shuffle; `None` when it is unknown, as for
    /// an array read through its Zarr v2 compressor.
    typesize: Option<usize>,
    blocksize: usize,
}

impl BloscCodec {
    fn of_numcodecs(c: &BloscCodecConfigurationNumcodecs) -> Self {
        let shuffle = match c.shuffle {
            BloscShuffleModeNumcodecs::NoShuffle => BloscShuffleMode::NoShuffle,
            BloscShuffleModeNumcodecs::Shuffle => BloscShuffleMode::Shuffle,
            BloscShuffleModeNumcodecs::BitShuffle => BloscShuffleMode::BitShuffle,
            // Bit shuffle for bytes, byte shuffle for wider elements; with
            // the width unknown here, the frame's flags decide on decode.
            BloscShuffleModeNumcodecs::AutoShuffle => BloscShuffleMode::Shuffle,
        };
        BloscCodec { cname: c.cname, clevel: c.clevel, shuffle, typesize: None, blocksize: c.blocksize }
    }

    fn of_configuration(c: &BloscCodecConfiguration) -> Result<Self, PluginCreateError> {
        match c {
            BloscCodecConfiguration::V1(c) => {
                Ok(BloscCodec { cname: c.cname, clevel: c.clevel, shuffle: c.shuffle, typesize: c.typesize, blocksize: c.blocksize })
            }
            BloscCodecConfiguration::Numcodecs(c) => Ok(Self::of_numcodecs(c)),
            _ => Err(PluginCreateError::Other("unsupported blosc configuration".to_string())),
        }
    }

    fn options(&self) -> petunia_blosc::Options {
        use petunia_blosc::{Compressor, Shuffle};
        let compressor = match self.cname {
            BloscCompressor::BloscLZ => Compressor::BloscLz,
            BloscCompressor::LZ4 => Compressor::Lz4,
            BloscCompressor::LZ4HC => Compressor::Lz4Hc,
            BloscCompressor::Snappy => Compressor::Snappy,
            BloscCompressor::Zlib => Compressor::Zlib,
            BloscCompressor::Zstd => Compressor::Zstd,
        };
        let shuffle = match self.shuffle {
            BloscShuffleMode::NoShuffle => Shuffle::None,
            BloscShuffleMode::Shuffle => Shuffle::Byte,
            BloscShuffleMode::BitShuffle => Shuffle::Bit,
        };
        petunia_blosc::Options {
            compressor,
            level: u8::from(self.clevel),
            shuffle,
            typesize: self.typesize.unwrap_or(1),
            block_size: self.blocksize,
        }
    }
}

zarrs::plugin::impl_extension_aliases!(BloscCodec, v3: "blosc", v2: "blosc");

inventory::submit! {
    CodecPluginV3::new::<BloscCodec>()
}

inventory::submit! {
    CodecPluginV2::new::<BloscCodec>()
}

impl CodecTraitsV3 for BloscCodec {
    fn create(metadata: &MetadataV3) -> Result<Codec, PluginCreateError> {
        let c: BloscCodecConfiguration = metadata.to_typed_configuration()?;
        Ok(Codec::BytesToBytes(Arc::new(BloscCodec::of_configuration(&c)?)))
    }
}

impl CodecTraitsV2 for BloscCodec {
    fn create(metadata: &MetadataV2) -> Result<Codec, PluginCreateError> {
        let c: BloscCodecConfigurationNumcodecs = metadata.to_typed_configuration()?;
        Ok(Codec::BytesToBytes(Arc::new(BloscCodec::of_numcodecs(&c))))
    }
}

impl CodecTraits for BloscCodec {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn configuration(&self, version: ZarrVersion, _: &CodecMetadataOptions) -> Option<Configuration> {
        Some(match version {
            ZarrVersion::V2 => {
                let shuffle = match self.shuffle {
                    BloscShuffleMode::NoShuffle => BloscShuffleModeNumcodecs::NoShuffle,
                    BloscShuffleMode::Shuffle => BloscShuffleModeNumcodecs::Shuffle,
                    BloscShuffleMode::BitShuffle => BloscShuffleModeNumcodecs::BitShuffle,
                };
                BloscCodecConfiguration::Numcodecs(BloscCodecConfigurationNumcodecs {
                    cname: self.cname,
                    clevel: self.clevel,
                    shuffle,
                    blocksize: self.blocksize,
                })
                .into()
            }
            ZarrVersion::V3 => BloscCodecConfiguration::V1(BloscCodecConfigurationV1 {
                cname: self.cname,
                clevel: self.clevel,
                shuffle: self.shuffle,
                typesize: self.typesize,
                blocksize: self.blocksize,
            })
            .into(),
        })
    }

    fn partial_decoder_capability(&self) -> PartialDecoderCapability {
        PartialDecoderCapability { partial_read: false, partial_decode: false }
    }

    fn partial_encoder_capability(&self) -> PartialEncoderCapability {
        PartialEncoderCapability { partial_encode: false }
    }
}

impl BytesToBytesCodecTraits for BloscCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn BytesToBytesCodecTraits> {
        self as Arc<dyn BytesToBytesCodecTraits>
    }

    fn recommended_concurrency(&self, _: &BytesRepresentation) -> Result<RecommendedConcurrency, CodecError> {
        Ok(RecommendedConcurrency::new_maximum(1))
    }

    fn encoded_representation(&self, decoded: &BytesRepresentation) -> BytesRepresentation {
        // At worst a frame is its bytes stored after the 16-byte header.
        decoded.size().map_or(BytesRepresentation::UnboundedSize, |n| BytesRepresentation::BoundedSize(n + 16))
    }

    fn encode<'a>(&self, decoded: ArrayBytesRaw<'a>, _: &CodecOptions) -> Result<ArrayBytesRaw<'a>, CodecError> {
        Ok(Cow::Owned(petunia_blosc::encode(&decoded, &self.options())))
    }

    fn decode<'a>(
        &self,
        encoded: ArrayBytesRaw<'a>,
        decoded: &BytesRepresentation,
        _: &CodecOptions,
    ) -> Result<ArrayBytesRaw<'a>, CodecError> {
        let limit = decoded.size().map_or(UNSIZED_LIMIT, |n| usize::try_from(n).unwrap_or(usize::MAX));
        let out = petunia_blosc::decode_to_vec(&encoded, limit).map_err(blosc_error)?;
        Ok(Cow::Owned(out))
    }

    fn partial_decoder(
        self: Arc<Self>,
        input: Arc<dyn BytesPartialDecoderTraits>,
        _: &BytesRepresentation,
        _: &CodecOptions,
    ) -> Result<Arc<dyn BytesPartialDecoderTraits>, CodecError> {
        Ok(Arc::new(BloscPartial { input }))
    }
}

fn blosc_error(e: petunia_blosc::Error) -> CodecError {
    CodecError::Other(e.to_string())
}

/// Byte ranges of a blosc chunk, each decoded from only the blocks it lies
/// in, so a read of part of a chunk decodes part of it.
struct BloscPartial {
    input: Arc<dyn BytesPartialDecoderTraits>,
}

impl BytesPartialDecoderTraits for BloscPartial {
    fn exists(&self) -> Result<bool, StorageError> {
        self.input.exists()
    }

    fn size_held(&self) -> usize {
        self.input.size_held()
    }

    fn partial_decode_many(
        &self,
        regions: ByteRangeIterator,
        options: &CodecOptions,
    ) -> Result<Option<Vec<ArrayBytesRaw<'_>>>, CodecError> {
        let Some(encoded) = self.input.decode(options)? else {
            return Ok(None);
        };
        let n = petunia_blosc::header(&encoded).map_err(blosc_error)?.decoded_len as u64;
        let ranges = regions
            .map(|r| {
                let (start, end) = (r.start(n), r.end(n));
                let len = usize::try_from(end.saturating_sub(start)).map_err(|_| CodecError::Other("blosc: range too large".to_string()))?;
                let mut out = vec![0u8; len];
                petunia_blosc::decode_range(&encoded, start as usize, &mut out).map_err(blosc_error)?;
                Ok(Cow::Owned(out))
            })
            .collect::<Result<Vec<_>, CodecError>>()?;
        Ok(Some(ranges))
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }
}

/// The `zstd` codec.
#[derive(Clone, Debug)]
pub struct ZstdCodec {
    level: i32,
    checksum: bool,
}

impl ZstdCodec {
    fn of_configuration(c: &ZstdCodecConfiguration) -> Result<Self, PluginCreateError> {
        match c {
            ZstdCodecConfiguration::V1(c) => Ok(ZstdCodec { level: c.level.into(), checksum: c.checksum }),
            ZstdCodecConfiguration::Numcodecs(c) => Ok(ZstdCodec { level: c.level.into(), checksum: false }),
            _ => Err(PluginCreateError::Other("unsupported zstd configuration".to_string())),
        }
    }
}

zarrs::plugin::impl_extension_aliases!(ZstdCodec, v3: "zstd", v2: "zstd");

inventory::submit! {
    CodecPluginV3::new::<ZstdCodec>()
}

inventory::submit! {
    CodecPluginV2::new::<ZstdCodec>()
}

impl CodecTraitsV3 for ZstdCodec {
    fn create(metadata: &MetadataV3) -> Result<Codec, PluginCreateError> {
        let c: ZstdCodecConfiguration = metadata.to_typed_configuration()?;
        Ok(Codec::BytesToBytes(Arc::new(ZstdCodec::of_configuration(&c)?)))
    }
}

impl CodecTraitsV2 for ZstdCodec {
    fn create(metadata: &MetadataV2) -> Result<Codec, PluginCreateError> {
        // A plain numcodecs configuration holds only the level; newer ones add
        // the checksum flag.
        let c: ZstdCodecConfiguration = metadata.to_typed_configuration()?;
        Ok(Codec::BytesToBytes(Arc::new(ZstdCodec::of_configuration(&c)?)))
    }
}

impl CodecTraits for ZstdCodec {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn configuration(&self, _: ZarrVersion, _: &CodecMetadataOptions) -> Option<Configuration> {
        let level = ZstdCompressionLevel::new(self.level);
        Some(ZstdCodecConfiguration::V1(ZstdCodecConfigurationV1::new(level, self.checksum)).into())
    }

    fn partial_decoder_capability(&self) -> PartialDecoderCapability {
        PartialDecoderCapability { partial_read: false, partial_decode: false }
    }

    fn partial_encoder_capability(&self) -> PartialEncoderCapability {
        PartialEncoderCapability { partial_encode: false }
    }
}

impl BytesToBytesCodecTraits for ZstdCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn BytesToBytesCodecTraits> {
        self as Arc<dyn BytesToBytesCodecTraits>
    }

    fn recommended_concurrency(&self, _: &BytesRepresentation) -> Result<RecommendedConcurrency, CodecError> {
        Ok(RecommendedConcurrency::new_maximum(1))
    }

    fn encoded_representation(&self, decoded: &BytesRepresentation) -> BytesRepresentation {
        // The frame header and checksum, and three bytes a block for blocks
        // stored as they are, at least one per kilobyte.
        decoded.size().map_or(BytesRepresentation::UnboundedSize, |n| {
            BytesRepresentation::BoundedSize(n + 22 + 3 * n.div_ceil(1000))
        })
    }

    fn encode<'a>(&self, decoded: ArrayBytesRaw<'a>, _: &CodecOptions) -> Result<ArrayBytesRaw<'a>, CodecError> {
        Ok(Cow::Owned(petunia_zstd::encode(&decoded, self.level, self.checksum)))
    }

    fn decode<'a>(
        &self,
        encoded: ArrayBytesRaw<'a>,
        decoded: &BytesRepresentation,
        _: &CodecOptions,
    ) -> Result<ArrayBytesRaw<'a>, CodecError> {
        let mut out = Vec::new();
        zstd_frames(&encoded, expected_size(decoded)?, &mut out)?;
        Ok(Cow::Owned(out))
    }

    fn partial_decoder(
        self: Arc<Self>,
        input: Arc<dyn BytesPartialDecoderTraits>,
        decoded: &BytesRepresentation,
        _: &CodecOptions,
    ) -> Result<Arc<dyn BytesPartialDecoderTraits>, CodecError> {
        Ok(Arc::new(ZstdPartial { input, expect: expected_size(decoded)?, decoded: OnceLock::new() }))
    }
}

/// The size a chunk decodes to, when its representation fixes one.
fn expected_size(decoded: &BytesRepresentation) -> Result<Option<usize>, CodecError> {
    match decoded {
        BytesRepresentation::FixedSize(n) => {
            Ok(Some(usize::try_from(*n).map_err(|_| CodecError::Other("zstd: chunk too large".to_string()))?))
        }
        _ => Ok(None),
    }
}

/// Decode the zstd frames of `encoded` onto `out`, which must end up `expect`
/// bytes long when a size is expected.
fn zstd_frames(encoded: &[u8], expect: Option<usize>, out: &mut Vec<u8>) -> Result<(), CodecError> {
    ZSTD.with(|d| {
        let err = |e: petunia_zstd::Error| CodecError::Other(format!("zstd: {e}"));
        let mut d = d.borrow_mut();
        let limit = expect.unwrap_or(UNSIZED_LIMIT);
        // Each frame decodes straight into the vector's spare capacity, so
        // nothing is written twice.
        out.reserve(expect.unwrap_or(0));
        let mut input = encoded;
        while !input.is_empty() {
            let left = limit - out.len();
            let used = d.decode_frame_to_vec(input, out, left).map_err(err)?;
            input = &input[used..];
        }
        if expect.is_some_and(|n| n != out.len()) {
            return Err(CodecError::Other(format!("zstd: decoded {} bytes of {}", out.len(), limit)));
        }
        Ok(())
    })
}

/// The largest decode buffer a thread keeps for its next partial read.
const SPARE_MAX: usize = 64 << 20;

thread_local! {
    /// The buffer the last partial read on this thread decoded into.
    static SPARE: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// A decoded chunk, whose buffer goes back to the thread's spare when the
/// partial decoder holding it is dropped.
struct Spare(Vec<u8>);

impl Drop for Spare {
    fn drop(&mut self) {
        let v = std::mem::take(&mut self.0);
        if v.capacity() <= SPARE_MAX {
            // A thread being torn down has no spare to keep.
            let _ = SPARE.try_with(|s| {
                if let Ok(mut s) = s.try_borrow_mut()
                    && s.capacity() < v.capacity()
                {
                    *s = v;
                }
            });
        }
    }
}

/// Byte ranges of a zstd chunk. The chunk decodes once, into the thread's
/// spare buffer, and the ranges borrow it, so a read of part of a chunk
/// allocates no chunk-sized buffer and copies each range once, into the
/// array.
struct ZstdPartial {
    input: Arc<dyn BytesPartialDecoderTraits>,
    expect: Option<usize>,
    decoded: OnceLock<Spare>,
}

impl ZstdPartial {
    /// The decoded chunk, decoding it on the first call; `None` when the
    /// chunk does not exist.
    fn chunk(&self, options: &CodecOptions) -> Result<Option<&[u8]>, CodecError> {
        if let Some(d) = self.decoded.get() {
            return Ok(Some(&d.0));
        }
        let Some(encoded) = self.input.decode(options)? else {
            return Ok(None);
        };
        let mut out = SPARE.with(|s| std::mem::take(&mut *s.borrow_mut()));
        out.clear();
        let mut decoded = Spare(out);
        zstd_frames(&encoded, self.expect, &mut decoded.0)?;
        // Another thread may have decoded it first; this copy then goes back
        // to the spare.
        let _ = self.decoded.set(decoded);
        Ok(self.decoded.get().map(|d| &d.0[..]))
    }
}

impl BytesPartialDecoderTraits for ZstdPartial {
    fn exists(&self) -> Result<bool, StorageError> {
        self.input.exists()
    }

    fn size_held(&self) -> usize {
        self.input.size_held() + self.decoded.get().map_or(0, |d| d.0.len())
    }

    fn partial_decode_many(
        &self,
        regions: ByteRangeIterator,
        options: &CodecOptions,
    ) -> Result<Option<Vec<ArrayBytesRaw<'_>>>, CodecError> {
        let Some(chunk) = self.chunk(options)? else {
            return Ok(None);
        };
        let n = chunk.len() as u64;
        let ranges = regions
            .map(|r| {
                let (start, end) = (r.start(n), r.end(n));
                usize::try_from(start)
                    .ok()
                    .zip(usize::try_from(end).ok())
                    .and_then(|(start, end)| chunk.get(start..end))
                    .map(Cow::Borrowed)
                    .ok_or(CodecError::InvalidByteRangeError(InvalidByteRangeError::new(r, n)))
            })
            .collect::<Result<Vec<_>, CodecError>>()?;
        Ok(Some(ranges))
    }

    fn decode(&self, options: &CodecOptions) -> Result<Option<ArrayBytesRaw<'_>>, CodecError> {
        Ok(self.chunk(options)?.map(Cow::Borrowed))
    }

    fn supports_partial_decode(&self) -> bool {
        false
    }
}

thread_local! {
    /// A zstd decoder per thread, so its tables are built once rather than
    /// per chunk.
    static ZSTD: RefCell<petunia_zstd::Decoder> = RefCell::new(petunia_zstd::Decoder::new());
}
