// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Writer module for `.zarr`, `.ome.zarr`, and `.ozx`.
//!
//! [`OmeZarrWriter`] is the entry point for converting a whole
//! [`petunia_core::Scan`]. It implements [`petunia_core::Writer`], authors
//! every image the source carries, and streams each one chunk by chunk. It is
//! the right choice for anything but a caller that already holds the pixels.
//!
//! Below it sit three lower-level families, all driven from the same
//! [`EncodeOptions`] and [`MultiscaleOptions`] knobs.
//!
//! - [`write_zarr`] emits a single Zarr v3 array with no OME group hierarchy.
//!   It still carries metadata. With no group to hold `multiscales`, the
//!   physical pixel size and objective magnification go into
//!   `attributes.petunia` on the array itself, and `dimension_names` labels the
//!   axes. That is the lightest output that still knows how big its pixels are.
//! - [`write_ome_zarr`] emits a full OME-NGFF 0.5 directory, a root group with
//!   `attributes.ome.multiscales` plus one child array per level.
//! - [`write_ozx`] emits the same content packed into a ZIP archive per RFC-9,
//!   with stored entries, ZIP64 unconditionally, and a `jsonFirst` comment.
//!
//! [`write_ome_zarr`] and [`write_ozx`] both take single-scale and pyramidal
//! modes through [`MultiscaleOptions`]. A multiscale list of length 1 emits a
//! single-level pyramid; otherwise each successive level is downsampled from
//! the one above according to [`DownsampleMethod`].
//!
//! ## What gets written
//!
//! Every image group's metadata is judged by the same validator
//! `petunia validate` uses, and the write fails on anything that makes it
//! unusable, not only on what breaks the schema. The documents a caller
//! supplies, a plate's, a well's and a label's `image-label` block, are judged
//! before any of their own arrays is written. A source's channel display window
//! that no renderer can use is the one exception. It is replaced by the full
//! range of the data type, with a note saying so, rather than refused.
//!
//! ## Axis ordering
//!
//! The writer emits `(c, y, x)` for multi-channel images and `(y, x)` for
//! single-channel, which is what NGFF readers expect. A planar [`Array`] is
//! already those bytes; an interleaved one is transposed once per level at
//! write time, and a single-channel level needs no transpose either way.
//!
//! ## Codecs
//!
//! Every chunk goes through `bytes` (little-endian) and then the codec
//! [`EncodeOptions::codec`] names, `blosc` with `zstd` and bit shuffling by
//! default.

use std::path::Path;
use std::sync::Arc;

use std::borrow::Cow;

use petunia_core::{
    Array, ChannelDesc, ChannelStorage, ImageRole, Note, Photometric, Result, SampleType,
    WriteReport,
};
use serde_json::{Value, json};

use crate::model::image::ImageDocument;
use crate::model::{Severity, Validate};
use petunia_zarr::{MemStore, WritableStore};

// The blosc settings `Codec::Blosc { ... }` takes, so a caller needs no other
// crate to name them.
pub use petunia_zarr::{BloscCompressionLevel, BloscCompressor, BloscShuffleMode};

mod array;
mod container;
mod documents;
mod labels;
mod multiscale;
mod ozx_pack;
mod plate;
mod stream;

use array::write_array;
use documents::{build_multiscales_entry, build_omero, build_petunia_block, role_key};

pub(crate) use array::{VolAxes, build_level_array};

pub use array::StreamShape;
pub use container::{OmeZarrWriter, ZarrTarget};
pub use labels::{write_labels, LabelSpec};
pub use multiscale::{DownsampleMethod, downsample};
pub use ozx_pack::pack_to_ozx;
pub use plate::{Acquisition, PlateField, PlateSpec, PlateWell, write_plate};
pub use stream::{
    write_ome_zarr_rebuild_streaming, write_ome_zarr_streaming, write_ozx_rebuild_streaming,
    write_ozx_streaming, write_zarr_streaming,
};

/// The amount of OME-NGFF metadata the writers emit.
///
/// Re-exported from `petunia-core` rather than redefined. The tiers are a
/// property of a *conversion* rather than of the Zarr format, so every writer
/// must mean the same thing by "Standard" or the CLI flag would be a lie for
/// some targets.
pub use petunia_core::MetadataDetail;

/// The compression the writer applies to chunk bytes after the array-to-bytes
/// step.
///
/// The `bytes` codec, little-endian, is always emitted, and one of these is
/// added on top.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum Codec {
    /// No compression, so raw little-endian bytes per chunk.
    ///
    /// Fast to write, large on disk. Useful when storage is cheap and decode
    /// latency matters.
    None,
    /// `gzip` (Zarr v3 codec).
    ///
    /// Universally supported, modest compression ratio.
    Gzip { level: u8 },
    /// `zstd` (Zarr v3 codec).
    ///
    /// Best ratio/throughput tradeoff for natural images.
    Zstd { level: i32 },
    /// `blosc` meta-codec (Zarr v3 codec).
    ///
    /// Wraps an inner compressor (lz4 / zstd / blosclz / zlib / snappy / lz4hc)
    /// with optional bit/byte shuffling. The shuffle preprocessor exploits
    /// per-channel byte structure, often yielding noticeably better ratios than
    /// raw zstd on numerical / multi-channel scientific data. Matches what most
    /// NGFF writers default to.
    Blosc {
        cname: BloscCompressor,
        clevel: BloscCompressionLevel,
        shuffle: BloscShuffleMode,
    },
}

impl Default for Codec {
    fn default() -> Self {
        // blosc(zstd, bitshuffle) - what most NGFF writers default to, and the
        // single default across every petunia write path (facade `convert`, the
        // CLI, and the Python bindings).
        Codec::blosc_default()
    }
}

impl Codec {
    /// The gzip level a conversion uses when none is named.
    pub const GZIP_LEVEL: u8 = 6;
    /// The zstd level a conversion uses when none is named.
    pub const ZSTD_LEVEL: u8 = 5;
    /// The blosc level a conversion uses when none is named.
    pub const BLOSC_LEVEL: u8 = 5;

    /// `blosc(zstd, level=5, bitshuffle)`, the "OME-Zarr default"
    /// configuration most ecosystem writers produce.
    ///
    /// Useful as a short alias when callers want parity with that default
    /// output.
    pub fn blosc_default() -> Self {
        Codec::Blosc {
            cname: BloscCompressor::Zstd,
            clevel: BloscCompressionLevel::try_from(Self::BLOSC_LEVEL).expect("5 is a valid blosc level"),
            shuffle: BloscShuffleMode::BitShuffle,
        }
    }
}

/// Per-array write options.
///
/// Applies to [`write_zarr`] (the only array) and to every level of
/// [`write_ome_zarr`] / [`write_ozx`] (each level shares the same options).
///
/// A minor version may add a field, so end a literal with
/// `..Default::default()`.
#[derive(Debug, Clone)]
#[derive(Default)]
pub struct EncodeOptions {
    /// Outer chunk shape in array order. For multi-channel images
    /// the array order is `(c, y, x)`, so a `[1, 512, 512]` chunk
    /// shape stores one channel-plane of 512² per chunk. For
    /// single-channel images the order is `(y, x)`. `None` picks
    /// a default at write time, `[512, 512]` for a 2-D `(y, x)`
    /// array and `[1, 512, 512]` for a 3-D `(c, y, x)` one.
    ///
    /// A two-entry shape is the `(y, x)` plane for an array of any
    /// rank, with one index per chunk on every axis before it, so
    /// `[1024, 1024]` gives `[1, 1024, 1024]` on a `(c, y, x)`
    /// array. A shape of any other rank that differs from the
    /// array's falls back to the default. A side longer than the
    /// array is cut to it, in whole inner chunks where there are
    /// any.
    ///
    /// When [`Self::inner_chunk_shape`] is `Some`, this becomes
    /// the shard shape; inner chunks of `inner_chunk_shape`
    /// are packed into each shard.
    pub chunk_shape: Option<Vec<u64>>,
    /// Inner chunk shape for the NGFF v0.5 sharding codec.
    ///
    /// When `Some`, the array's `array_to_bytes` codec becomes
    /// `sharding_indexed` and `chunk_shape` is reinterpreted as the outer shard
    /// shape. Each shard packs many inner chunks plus an index.
    ///
    /// Sharding is the recommended layout for cloud-hosted
    /// large arrays, since it collapses millions of chunk-keys
    /// into a few thousand shard-keys so object stores can list
    /// and fetch them quickly. For small arrays, under a few MB,
    /// the sharding overhead outweighs the benefit, so leave this
    /// `None`.
    ///
    /// Per-axis sizes must divide the matching `chunk_shape`
    /// entry (no fractional inner-chunks per shard). A two-entry
    /// shape is the `(y, x)` plane, as for `chunk_shape`, and a
    /// shape of any other rank that differs from the array's is
    /// an error. An inner chunk over 256 MiB of pixels has each
    /// side cut to the array, since the rest of it is padding.
    pub inner_chunk_shape: Option<Vec<u64>>,
    /// Compression codec applied to each inner chunk, or to each outer chunk
    /// when sharding is off.
    ///
    /// Defaults to [`Codec::blosc_default`], which is blosc with zstd and
    /// bitshuffle, the common default for NGFF output.
    pub codec: Codec,
    /// Append a `crc32c` checksum to each chunk's bytes-to-bytes chain.
    ///
    /// Worth enabling for archival storage, since it costs four bytes per
    /// chunk and Zarr v3 readers strip the suffix transparently. Off by
    /// default, to match what NGFF writers commonly produce.
    pub checksum: bool,
}

/// Which OME-NGFF revision the multiscale writers stamp and shape their
/// metadata for.
///
/// 0.6 is released and is what `--ngff-version 0.6` now stamps. 0.5 remains the
/// default because that is what the readers around this one accept today, and a
/// conversion's usefulness is decided by what can open it rather than by which
/// revision is newest. Reading every revision costs nothing and is
/// unconditional; writing the newest is an explicit choice.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum NgffWriteVersion {
    /// v0.5, on Zarr v3, with `attributes.ome` and `axes` on the multiscales
    /// object.
    ///
    /// The current released version.
    #[default]
    V05,
    /// v0.6, with `coordinateSystems` instead of `axes` and every dataset
    /// transformation carrying `input` / `output`.
    ///
    /// Stamped `0.6`, the tagged spelling. `0.6rc0` stores stay readable, and
    /// the released `_version.schema` still blesses that spelling, but nothing
    /// new is written with it.
    V06,
}

impl NgffWriteVersion {
    /// The string written to `ome.version`.
    pub fn version_string(self) -> &'static str {
        match self {
            NgffWriteVersion::V05 => "0.5",
            NgffWriteVersion::V06 => "0.6",
        }
    }

    /// Parse a CLI / binding-level spelling.
    ///
    /// Accepts 0.6 under any of its names, for the same reason the reader does,
    /// and writes the tagged one whichever was asked for.
    pub fn parse(s: &str) -> Option<Self> {
        let v = s.trim();
        match v {
            "0.5" => Some(NgffWriteVersion::V05),
            _ if v == "0.6" || v.starts_with("0.6rc") || v.starts_with("0.6.dev") => {
                Some(NgffWriteVersion::V06)
            }
            _ => None,
        }
    }
}

/// How a pyramid's lower levels were produced, the strict profile's `type` and
/// `metadata` pair.
///
/// Built from the write plan, never assumed. A conversion that *copies* the
/// source file's own pyramid did not downsample anything, and says so. Only a
/// plan that runs petunia's resampler reports a resampling method, along with
/// the factors it ran at. That distinction is what the field is for, since
/// `"type": "mean"` on a store whose levels came out of an Aperio SVS would be
/// a claim about pixels petunia never computed.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DownsampleInfo {
    /// `multiscales[].type`.
    pub method: String,
    /// `multiscales[].metadata`, holding the method's parameters.
    pub params: serde_json::Map<String, Value>,
}

impl DownsampleInfo {
    /// The description for a single-level image, where nothing was
    /// downsampled and the strict profile still wants both fields present.
    pub fn none() -> Self {
        DownsampleInfo {
            method: "none".to_string(),
            params: json!({
                "description": "single-resolution image; no downsampling was performed",
            })
            .as_object()
            .cloned()
            .unwrap_or_default(),
        }
    }

    /// Levels taken verbatim from the source file's own pyramid.
    pub fn copied() -> Self {
        DownsampleInfo {
            method: "unknown".to_string(),
            params: json!({
                "description": "resolution levels were copied from the source \
                                file's own pyramid; the method that produced \
                                them is not recorded by the source format",
                "method": "petunia::copy",
            })
            .as_object()
            .cloned()
            .unwrap_or_default(),
        }
    }

    /// Levels computed by petunia's resampler at `factors` per step.
    pub fn resampled(method: DownsampleMethod, factors: &[u64]) -> Self {
        // `mean` / `nearest` are the names the NGFF ecosystem already uses for
        // these two; `type` is a free string, so matching the vocabulary other
        // writers emit costs nothing and makes the field comparable.
        let (name, fn_name) = match method {
            DownsampleMethod::Area => ("mean", "petunia::downsample::area"),
            DownsampleMethod::Point => ("nearest", "petunia::downsample::point"),
        };
        DownsampleInfo {
            method: name.to_string(),
            params: json!({
                "method": fn_name,
                "version": env!("CARGO_PKG_VERSION"),
                "factors": factors,
                "description": match method {
                    DownsampleMethod::Area =>
                        "block mean over a factor-sized window per axis",
                    DownsampleMethod::Point =>
                        "top-left sample of each factor-sized window per axis",
                },
            })
            .as_object()
            .cloned()
            .unwrap_or_default(),
        }
    }
}

/// Source-derived metadata threaded into the multiscale writers alongside
/// [`EncodeOptions`].
///
/// Built by [`OmeZarrWriter`] from the reader's `Scan`. [`OmeMeta::default`]
/// yields [`MetadataDetail::Minimal`], so callers that don't supply it get the
/// original structural-only output.
///
/// A minor version may add a field, so end a literal with
/// `..Default::default()`.
#[derive(Debug, Clone)]
pub struct OmeMeta {
    pub detail: MetadataDetail,
    /// The NGFF revision to author.
    ///
    /// See [`NgffWriteVersion`] for why 0.5 is the default.
    pub ngff_version: NgffWriteVersion,
    /// How the levels below 0 were produced, for the strict profile's `type` /
    /// `metadata`.
    ///
    /// `None` leaves both out, which is what [`MetadataDetail::Minimal`] wants
    /// and what a caller who never filled the field in gets.
    pub downsample: Option<DownsampleInfo>,
    /// Multiscale name (the source image's name).
    ///
    /// Emitted at Standard+.
    pub name: Option<String>,
    /// In-plane physical pixel size at level 0 as `[y_um, x_um]`.
    ///
    /// When present and `detail >= Standard`, the coordinate-transformation
    /// scale is physical (micrometers) instead of a relative downsample ratio.
    pub physical_size_um: Option<[f64; 2]>,
    /// Spacing between focal planes, in micrometers.
    ///
    /// Only emitted when the source has a Z axis.
    ///
    /// Separate from [`OmeMeta::physical_size_um`] rather than folded into it,
    /// because it is a different physical quantity, the stage's focal step
    /// rather than a sampling pitch, and because it behaves differently across
    /// pyramid levels. A WSI pyramid downsamples in-plane only, so the Z scale
    /// is *constant* down the pyramid while X and Y halve.
    pub physical_size_z_um: Option<f64>,
    /// Per-channel display metadata from the source.
    ///
    /// Empty -> the writer synthesises channels from `photometric` at
    /// Standard+.
    pub channels: Vec<ChannelDesc>,
    /// Source photometric interpretation, which drives the synthesised
    /// omero block.
    pub photometric: Option<Photometric>,
    /// Source provenance `(key, value)` pairs, emitted under
    /// `attributes.petunia` when `detail == Full`.
    pub source_properties: Vec<(String, String)>,
    /// Source embedded ICC colour profile.
    ///
    /// When present it is preserved into `attributes.petunia.icc_profile`
    /// (base64) at every detail level, so the converted store stays
    /// colour-self-describing and the reader can hand it back via
    /// `Image::icc_profile`.
    pub icc_profile: Option<Vec<u8>>,
}

/// Hand-written rather than derived, because the two defaults differ. A
/// *conversion* defaults to [`MetadataDetail::Standard`], carrying the slide's
/// physical scale across so the output is more than a pile of pixels, while a
/// caller who hands the low-level writers an `OmeMeta` they never filled in
/// meant "structural only" and must keep getting it.
impl Default for OmeMeta {
    fn default() -> Self {
        OmeMeta {
            detail: MetadataDetail::Minimal,
            ngff_version: NgffWriteVersion::V05,
            downsample: None,
            name: None,
            physical_size_um: None,
            physical_size_z_um: None,
            channels: Vec::new(),
            photometric: None,
            source_properties: Vec::new(),
            icc_profile: None,
        }
    }
}

/// Multiscale (pyramid) configuration for [`write_ome_zarr`] and
/// [`write_ozx`].
///
/// A minor version may add a field, so end a literal with
/// `..Default::default()`.
#[derive(Debug, Clone)]
pub struct MultiscaleOptions {
    /// Number of resolution levels (level 0 included).
    ///
    /// `1` means "no pyramid, just level 0". Default is `1`.
    pub num_levels: u32,
    /// Per-axis downsample factor from one level to the next.
    ///
    /// For a 2D image the typical value is `[2, 2]` (halve Y and X each step).
    /// For 3D `(c, y, x)` use `[1, 2, 2]` to keep channels intact. `None` =
    /// `[2, 2]` for 2D / `[1, 2, 2]` for 3D.
    pub downsample_factors: Option<Vec<u64>>,
    /// How to compute each lower-resolution level's pixels from the level
    /// above.
    ///
    /// Default is [`DownsampleMethod::Area`] for floating-point and
    /// unsigned-integer images; [`DownsampleMethod::Point`] for signed-integer
    /// images (avoids meaningless averaging of label / int sentinel values).
    pub method: Option<DownsampleMethod>,
}

impl Default for MultiscaleOptions {
    fn default() -> Self {
        Self {
            num_levels: 1,
            downsample_factors: None,
            method: None,
        }
    }
}

impl MultiscaleOptions {
    /// Convenience builder producing a 4-level pyramid with
    /// default 2x downsampling.
    pub fn pyramid(num_levels: u32) -> Self {
        Self {
            num_levels,
            downsample_factors: None,
            method: None,
        }
    }
}

// ===================================================================
// write_zarr - single Zarr v3 array, no OME metadata
// ===================================================================

/// Write a single Zarr v3 array at `path`. No OME metadata, no group hierarchy
/// - just a `<path>/zarr.json` describing the array plus per-chunk keys.
///
/// Useful for non-bioimaging consumers that want a chunked numerical array
/// without the OME-NGFF wrapper.
///
/// Multi-channel images are emitted as `(c, y, x)`; single-channel
/// as `(y, x)`.
pub fn write_zarr(
    path: &Path,
    array: &Array,
    opts: &EncodeOptions,
    meta: Option<&OmeMeta>,
) -> Result<()> {
    let store: Arc<dyn WritableStore> = stream::open_fs_store(path)?;
    // A bare Zarr array has no OME group, so `attributes.petunia` on the array
    // itself is the only place a physical pixel size can live - hence
    // `ngff_carries_mpp = false`, which puts `mpp_*` into the block. Zarr v3's
    // native `dimension_names` (written by `write_array`) already labels the
    // axes, so xarray and friends open the result as a labelled array.
    let attributes = meta.map(|m| {
        let mut attrs = serde_json::Map::new();
        let block = build_petunia_block(m, false);
        if !block.is_empty() {
            attrs.insert("petunia".to_string(), Value::Object(block));
        }
        attrs
    });
    write_array(store.clone(), "/", array, opts, attributes.as_ref())?;
    Ok(())
}

/// An array in NGFF storage order, planar `[T][C][Z][Y][X]`, which is byte for
/// byte what the writer stores.
///
/// It borrows when the array is already planar, which covers the whole
/// zarr-to-zarr conversion path and is why this is a `Cow` rather than an
/// unconditional `to_layout`.
fn planar(a: &Array) -> Cow<'_, Array> {
    if a.layout() == ChannelStorage::Planar {
        Cow::Borrowed(a)
    } else {
        Cow::Owned(a.clone().to_layout(ChannelStorage::Planar))
    }
}

// ===================================================================
// write_ome_zarr - OME-NGFF v0.5 directory hierarchy
// ===================================================================

/// Write an OME-NGFF v0.5 directory hierarchy at `path`.
///
/// The layout is as follows.
///
/// ```text
/// path/
///   zarr.json                  # group, with attributes.ome.multiscales
///   0/zarr.json + chunks       # level 0 array
///   1/zarr.json + chunks       # level 1 array (if multiscale)
///   ...
/// ```
///
/// `image` is the full-resolution (level 0) input. When
/// `multiscale.num_levels > 1` the writer auto-downsamples each
/// successive level from the level above according to
/// `multiscale.downsample_factors` and `multiscale.method`.
pub fn write_ome_zarr(
    path: &Path,
    image: &Array,
    opts: &EncodeOptions,
    multiscale: &MultiscaleOptions,
) -> Result<WriteReport> {
    let store: Arc<dyn WritableStore> = stream::open_fs_store(path)?;
    let notes = write_ome_zarr_into_store(store, image, opts, multiscale)?;
    Ok(WriteReport { notes })
}

// ===================================================================
// write_ozx - OME-NGFF RFC-9 ZIP archive
// ===================================================================

/// Write an `.ozx` (zipped OME-Zarr) archive at `path`.
///
/// Builds the OME-NGFF directory in memory first (so the central directory can
/// be emitted with a `jsonFirst` archive comment), then packs every store entry
/// as STORED, with no per-entry compression, because the codec stack has
/// already compressed the chunk bytes.
///
/// The resulting archive opens cleanly via the existing
/// [`crate::ozx::OzxStore`] reader.
pub fn write_ozx(
    path: &Path,
    image: &Array,
    opts: &EncodeOptions,
    multiscale: &MultiscaleOptions,
) -> Result<WriteReport> {
    let store: Arc<MemStore> = Arc::new(MemStore::new());
    let notes = write_ome_zarr_into_store(store.clone(), image, opts, multiscale)?;
    pack_to_ozx(path, store.as_ref())?;
    Ok(WriteReport { notes })
}

// ===================================================================
// Pre-built pyramid entry points - used by `petunia::convert` to
// copy a source's existing pyramid level-for-level rather than
// regenerating it via the auto-downsampler. Per-level scale in the
// emitted OME multiscales metadata is derived from each level's
// dimensions, so non-2x source pyramids (e.g. SVS at 4x per step)
// are preserved faithfully.
// ===================================================================

/// Write an OME-NGFF v0.5 directory hierarchy from a pre-built pyramid.
///
/// Each level has `T == 1`, in either [`ChannelStorage`]; a planar level is
/// stored without touching a byte, an interleaved one transposes once. Levels
/// must agree on `sample_type`, channel count *and* Z depth; a WSI pyramid
/// downsamples in-plane only, so a level with a different Z depth is not a
/// coarser view of the same stack. Mismatches surface as `InvalidFormat`
/// before any data is written.
pub fn write_ome_zarr_levels(
    path: &Path,
    levels: &[&Array],
    opts: &EncodeOptions,
    meta: &OmeMeta,
) -> Result<WriteReport> {
    let store: Arc<dyn WritableStore> = stream::open_fs_store(path)?;
    let notes = write_levels_into_store(store, levels, opts, meta)?;
    Ok(WriteReport { notes })
}

/// [`write_ome_zarr_levels`], packed into an `.ozx` archive.
pub fn write_ozx_levels(
    path: &Path,
    levels: &[&Array],
    opts: &EncodeOptions,
    meta: &OmeMeta,
) -> Result<WriteReport> {
    let store: Arc<MemStore> = Arc::new(MemStore::new());
    let notes = write_levels_into_store(store.clone(), levels, opts, meta)?;
    pack_to_ozx(path, store.as_ref())?;
    Ok(WriteReport { notes })
}

// ===================================================================
// Shared core: write the OME-NGFF group + per-level arrays into
// any storage backend (filesystem or in-memory).
// ===================================================================

fn write_ome_zarr_into_store(
    store: Arc<dyn WritableStore>,
    image: &Array,
    opts: &EncodeOptions,
    multiscale: &MultiscaleOptions,
) -> Result<Vec<Note>> {
    let num_levels = multiscale.num_levels.max(1) as usize;
    let factors = multiscale
        .downsample_factors
        .clone()
        .unwrap_or_else(|| default_downsample_factors(image.channels()));
    let method = multiscale.method.unwrap_or_else(|| {
        if image.sample_type().is_signed() {
            DownsampleMethod::Point
        } else {
            DownsampleMethod::Area
        }
    });

    // Build all pyramid levels up front by downsampling level 0,
    // then route through the level-list path so the auto-build
    // and pre-built code share the same array + metadata writer.
    let mut levels: Vec<Array> = Vec::with_capacity(num_levels);
    levels.push(image.clone());
    for _ in 1..num_levels {
        let prev = levels.last().expect("at least one level");
        levels.push(multiscale::downsample(prev, &factors, method)?);
    }
    // Single-image / auto-pyramid path keeps the structural-only (Minimal)
    // metadata; the richer tiers are driven by `convert` via the `_levels`
    // entry points.
    write_levels_into_store(
        store,
        &levels.iter().collect::<Vec<_>>(),
        opts,
        &OmeMeta::default(),
    )
}

/// Write a pre-built pyramid into `store`.
///
/// Each entry of `levels` is materialised as a separate Zarr array at `/<i>`;
/// the OME multiscales metadata declares per-level scale derived from dimension
/// ratios (level 0 = scale 1.0; subsequent levels = `level0_dim / level_i_dim`
/// per axis).
///
/// Used by the `convert` API to copy a source's existing pyramid
/// without round-tripping through the auto-downsampler. Caller
/// is responsible for providing consistent sample type and
/// channel count across levels, both checked at write time.
fn write_levels_into_store(
    store: Arc<dyn WritableStore>,
    levels: &[&Array],
    opts: &EncodeOptions,
    meta: &OmeMeta,
) -> Result<Vec<Note>> {
    if levels.is_empty() {
        return Err(crate::error::Error::InvalidFormat(
            "write_levels: empty pyramid".into(),
        ));
    }
    let head = levels[0];
    let head_ax = VolAxes::of(head);
    for (i, lv) in levels.iter().enumerate() {
        let ax = VolAxes::of(lv);
        if lv.sample_type() != head.sample_type() {
            return Err(crate::error::Error::InvalidFormat(format!(
                "level {i} sample_type {} != level 0 {}",
                lv.sample_type().name(),
                head.sample_type().name(),
            )));
        }
        if ax.c != head_ax.c {
            return Err(crate::error::Error::InvalidFormat(format!(
                "level {i} has {} channels, level 0 has {}",
                ax.c, head_ax.c,
            )));
        }
        // A WSI pyramid downsamples in-plane only. A level with a different Z
        // depth is not a coarser view of the same stack, and would silently
        // mis-declare the shared z scale below.
        if ax.z != head_ax.z {
            return Err(crate::error::Error::InvalidFormat(format!(
                "level {i} has {} Z planes, level 0 has {}; pyramid levels must \
                 share a Z depth (levels downsample in-plane only)",
                ax.z, head_ax.z,
            )));
        }
    }

    for (i, lv) in levels.iter().enumerate() {
        let level_path = format!("/{i}");
        // Level arrays carry no petunia block: on an OME-Zarr the metadata
        // lives once on the root group, not duplicated per level.
        write_array(store.clone(), &level_path, lv, opts, None)?;
    }

    let axes: Vec<VolAxes> = levels.iter().map(|lv| VolAxes::of(lv)).collect();
    let image = WrittenImage::single(axes, head.sample_type(), meta.clone());
    write_group_metadata(store, "/", std::slice::from_ref(&image), meta, None)
}

/// One authored image, as the root-group metadata builder needs to see it.
///
/// Assembled by whichever write path produced the arrays, so the metadata
/// builder never has to know whether the pixels came from a whole `Volume`, a
/// streamed chunk grid, or a rebuild cascade.
pub(crate) struct WrittenImage {
    /// Axis extents per output level, level 0 first.
    pub axes: Vec<VolAxes>,
    /// Dataset paths relative to the store root, one per level, parallel to
    /// [`Self::axes`].
    ///
    /// Not derived from the level index, since an image that is not the
    /// output's default lives under a slot sub-path.
    pub paths: Vec<String>,
    /// Per-image metadata (name, physical size, channels, photometric, ICC).
    pub meta: OmeMeta,
    /// Role petunia recorded for this image.
    ///
    /// NGFF cannot express it, so it rides in `attributes.petunia.images`; see
    /// [`write_group_metadata`].
    pub role: ImageRole,
    /// Level 0's dtype, which drives the default display window in `omero`.
    pub sample_type: SampleType,
}

impl WrittenImage {
    /// The single-image case, where dataset paths are `"0"`, `"1"`, ... at
    /// the root.
    pub fn single(axes: Vec<VolAxes>, sample_type: SampleType, meta: OmeMeta) -> Self {
        let paths = (0..axes.len()).map(|i| i.to_string()).collect();
        WrittenImage {
            axes,
            paths,
            meta,
            role: ImageRole::Pyramid,
            sample_type,
        }
    }
}

/// Write the OME-NGFF root-group metadata (`multiscales` + optional `omero` +
/// petunia block) once every image's level arrays already exist in `store`.
///
/// One `multiscales` entry per image, chosen over one child group per image
/// for three reasons. A single-image store keeps the plain single-image shape.
/// The main pyramid keeps the dataset paths every other reader already looks
/// at. And a reader that only ever consults `multiscales[0]` degrades to
/// reading the slide and ignoring the barcode, which is the right thing for it
/// to do rather than an error.
///
/// `omero` stays a single root-level block describing the first image.
/// NGFF defines exactly one, and the first image is the output's default, so
/// that is the only image whose channel rendering a bare NGFF consumer could
/// mean. Per-image channel metadata for the rest is not expressible and is not
/// invented.
/// `label` adds the `image-label` block beside `multiscales`, which is what
/// makes the group a segmentation mask rather than an ordinary image.
pub(crate) fn write_group_metadata(
    store: Arc<dyn WritableStore>,
    group_path: &str,
    images: &[WrittenImage],
    root_meta: &OmeMeta,
    label: Option<&crate::model::label::ImageLabel>,
) -> Result<Vec<Note>> {
    if images.is_empty() {
        return Err(crate::error::Error::InvalidFormat(
            "write: no images to describe".into(),
        ));
    }
    let head = &images[0];
    // Absent rather than invented for a multiplex source nobody named the
    // channels of. See `derived_channels`.
    let ngff = validator_version(root_meta.ngff_version);
    let mut notes = Vec::new();
    let omero = if root_meta.detail == MetadataDetail::Minimal {
        None
    } else {
        build_omero(&head.meta, head.axes[0].c, head.sample_type, &ngff, &mut notes)
    };
    let document = ImageDocument {
        multiscales: Some(
            images
                .iter()
                .map(|img| build_multiscales_entry(&img.axes, &img.paths, &img.meta))
                .collect(),
        ),
        omero,
    };
    notes.extend(check_before_writing(&document, root_meta.ngff_version, group_path)?);

    let mut ome = serde_json::Map::new();
    ome.insert(
        "version".to_string(),
        json!(root_meta.ngff_version.version_string()),
    );
    ome.insert(
        "multiscales".to_string(),
        serde_json::to_value(document.multiscales.as_deref().unwrap_or_default())
            .map_err(|e| crate::error::Error::Parse(format!("multiscales: {e}")))?,
    );
    if let Some(omero) = &document.omero {
        ome.insert(
            "omero".to_string(),
            serde_json::to_value(omero)
                .map_err(|e| crate::error::Error::Parse(format!("omero: {e}")))?,
        );
    }
    if let Some(label) = label {
        ome.insert(
            "image-label".to_string(),
            serde_json::to_value(label)
                .map_err(|e| crate::error::Error::Parse(format!("image-label: {e}")))?,
        );
    }
    let mut attributes = serde_json::Map::new();
    attributes.insert("ome".to_string(), Value::Object(ome));
    let mut petunia = build_petunia_block(root_meta, true);
    // Only worth recording when there is something a plain `multiscales` list
    // cannot say. A single-image store's one image is a pyramid by definition,
    // so the key stays absent and its metadata is unchanged.
    if images.len() > 1 {
        let entries: Vec<Value> = images
            .iter()
            .map(|img| {
                let mut e = serde_json::Map::new();
                e.insert("role".to_string(), json!(role_key(img.role)));
                if let Some(name) = &img.meta.name {
                    e.insert("name".to_string(), json!(name));
                }
                e.insert("path".to_string(), json!(img.paths[0]));
                Value::Object(e)
            })
            .collect();
        petunia.insert("images".to_string(), json!(entries));
    }
    if !petunia.is_empty() {
        attributes.insert("petunia".to_string(), Value::Object(petunia));
    }
    write_group(store, group_path, attributes)?;
    Ok(notes)
}

/// Refuse to write a document petunia's own validator rejects.
///
/// Every convert test over every fixture becomes the property test this way,
/// with no new API and no second corpus loop. A writer that can emit a document
/// its own reader judges invalid is a bug that ships silently otherwise, and
/// the check costs one pass over metadata that has just been built.
///
/// A [`Severity::Error`] or a [`Severity::Semantic`] finding fails the write.
/// The specification calls some documents with a semantic finding valid, such
/// as a scale with two entries for three axes, but no reader can use one, and
/// everything this checks is built by petunia from a source it has already
/// read. A [`Severity::Warning`] changes nothing about the store and comes back
/// as a minor note.
fn check_before_writing(
    document: &ImageDocument,
    version: NgffWriteVersion,
    group_path: &str,
) -> Result<Vec<Note>> {
    let group = if group_path == "/" {
        "the root group".to_string()
    } else {
        format!("group {group_path}")
    };
    refuse_unless_sound(&document.report(&validator_version(version)), &group)
}

/// The revision the validator judges a write at.
pub(crate) fn validator_version(version: NgffWriteVersion) -> crate::metadata::NgffVersion {
    match version {
        NgffWriteVersion::V05 => crate::metadata::NgffVersion::V05,
        NgffWriteVersion::V06 => {
            crate::metadata::NgffVersion::V06(version.version_string().to_string())
        }
    }
}

/// Refuse a document unless the validator finds it usable, returning its
/// warnings as minor notes.
///
/// `what` names the document in the error and the notes, such as "the root
/// group" or "plate". Shared by every writer that authors a document, so the
/// rule for what may be written is stated once.
pub(crate) fn refuse_unless_sound(report: &crate::model::Report, what: &str) -> Result<Vec<Note>> {
    if !report.is_sound() {
        return Err(crate::error::Error::InvalidFormat(format!(
            "write: the metadata for {what} does not validate: {}",
            report.summary()
        )));
    }
    let notes = report
        .diagnostics
        .iter()
        .filter(|d| d.severity == Severity::Warning)
        .map(|d| {
            Note::minor(format!("Metadata for {what} at {}: {} [{}]", d.pointer, d.message, d.rule))
        })
        .collect();
    Ok(notes)
}

/// Persist one Zarr v3 group node with `attributes`.
///
/// Shared by the image-group writer and the HCS plate writer, which needs
/// group nodes at three levels (plate root, row, well) carrying three
/// different attribute blocks.
pub(crate) fn write_group(
    store: Arc<dyn WritableStore>,
    group_path: &str,
    attributes: serde_json::Map<String, Value>,
) -> Result<()> {
    petunia_zarr::write_group(store.as_ref(), group_path, Some(&attributes))
}

// ===================================================================
// helpers
// ===================================================================

fn default_downsample_factors(n_channels: u32) -> Vec<u64> {
    if n_channels == 1 {
        vec![2, 2]
    } else {
        vec![1, 2, 2]
    }
}

#[cfg(test)]
mod tests;
