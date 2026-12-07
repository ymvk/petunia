// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Zarr v2 and v3 arrays, with their metadata, chunk keys and codecs, and
//! reads of a region from a [`Store`].
//!
//! [`ArrayWriter`] writes an array's `zarr.json` and encodes regions of it
//! chunk by chunk, sharded or not, and [`write_group`] a group's.
//!
//! An [`Array`] opens from a `zarr.json` or a `.zarray` under a path of a
//! store and reads any region of itself, in C order and little-endian bytes,
//! on as many threads as the caller allows. A chunk decodes through its codec
//! chain ([`codec`]), straight into the answer when the region covers it whole
//! and the chain allows it, and a sharded array reads only the inner chunks
//! under the region, found through each shard's index.
//!
//! | Area | Read |
//! | --- | --- |
//! | Metadata | v3 `zarr.json`, v2 `.zarray`, a regular chunk grid |
//! | Chunk keys | v3 `default` and `v2`, either separator |
//! | Element types | `bool`, signed and unsigned integers of 8 to 64 bits, `float16`, `float32`, `float64` |
//! | Codecs | `bytes` in either byte order, `transpose`, `sharding_indexed`, `blosc`, `zstd`, `gzip`, `zlib`, `crc32c` |
//! | v2 | `order` C and F, the `blosc`, `zstd`, `zlib` and `gzip` compressors, no filters |

#![forbid(unsafe_code)]

pub mod array;
pub mod cache;
pub mod codec;
pub mod crc;
pub mod dtype;
pub mod meta;
pub mod store;
pub mod write;

pub use array::Array;
pub use cache::{CacheMode, ChunkCache};
pub use codec::{BloscCompressionLevel, BloscCompressor, BloscShuffleMode, CodecChain};
pub use dtype::{DataType, Endian};
pub use meta::{ArrayMeta, ChunkKeys};
pub use store::{DirStore, MemStore, Store, WritableStore};
pub use write::{write_group, ArrayWriter};
