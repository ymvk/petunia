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

// The multiscales document is built as the same typed model the reader parses
// back, so the two cannot drift into disagreeing about a key name or a nesting.
// Aliased on the way in because `Array`, `Axis` and `Dataset` all already mean
// something else in this file.
use crate::model::axes::Axis as ModelAxis;
use crate::model::image::{Dataset as ModelDataset, ImageDocument, Multiscales};
use crate::model::omero::{Channel, Omero, RenderDefs, Window};
use crate::model::{Severity, Validate};
use crate::model::transform::{
    CoordinateSystem as ModelCoordinateSystem, Endpoint, EndpointObject,
    Transform as ModelTransform, TransformKind,
};
use petunia_zarr::codec::{Blosc, BytesCodec, CodecChain, Sharding, ToBytes};
use petunia_zarr::{ArrayMeta, ArrayWriter, DataType, Endian, MemStore, WritableStore};

// The blosc settings `Codec::Blosc { ... }` takes, so a caller needs no other
// crate to name them.
pub use petunia_zarr::{BloscCompressionLevel, BloscCompressor, BloscShuffleMode};

mod container;
mod labels;
mod multiscale;
mod ozx_pack;
mod plate;
mod stream;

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
    /// array's falls back to the default.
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
    /// an error.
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

/// Default display window `(min, max)` for a sample dtype.
fn dtype_display_range(t: SampleType) -> (f64, f64) {
    match t {
        SampleType::U8 => (0.0, 255.0),
        SampleType::U16 => (0.0, 65535.0),
        SampleType::U32 => (0.0, u32::MAX as f64),
        SampleType::I8 => (i8::MIN as f64, i8::MAX as f64),
        SampleType::I16 => (i16::MIN as f64, i16::MAX as f64),
        SampleType::I32 => (i32::MIN as f64, i32::MAX as f64),
        SampleType::F32 | SampleType::F64 => (0.0, 1.0),
    }
}

/// The `omero` display block for one image, or `None` when the source states
/// nothing a block could be built from.
///
/// This is the one place a channel is named on the way out, which is what keeps
/// the readers out of it. `Photometric` already carries "sample 0 is red"
/// losslessly, so encoding it a second time in every reader's channel list
/// would tell a consumer nothing it could not derive, and it would erase the
/// difference between a file that said `<Channel Name="Red">` and one petunia
/// inferred it for. Naming a triple Red / Green / Blue is a document concern,
/// and a document is what this builds.
///
/// See [`derived_channels`] for what an unstated source gets, and for the one
/// case that gets no block at all.
///
/// A source's display window is copied only when the validator finds it
/// usable. One that is not, such as a start above its end or a bound with no
/// JSON number for it, is replaced by the full range of the data type, which is
/// what a source stating no window gets, and a material note in `notes` says
/// so. The pixels are right either way, so a bad display hint is no reason to
/// refuse the conversion, and no reason to write the hint either.
fn build_omero(
    meta: &OmeMeta,
    n_channels: u32,
    sample_type: SampleType,
    version: &crate::metadata::NgffVersion,
    notes: &mut Vec<Note>,
) -> Option<Omero> {
    let (lo, hi) = dtype_display_range(sample_type);
    let full_range = Window {
        min: Some(json!(lo)),
        max: Some(json!(hi)),
        start: Some(json!(lo)),
        end: Some(json!(hi)),
        extra: Default::default(),
    };

    let channels = if meta.channels.is_empty() {
        derived_channels(meta.photometric, n_channels, &full_range)?
    } else {
        meta.channels
            .iter()
            .enumerate()
            .map(|(i, c)| Channel {
                label: c.label.clone().map(|l| json!(l)),
                color: Some(json!(c
                    .color
                    .map(|[r, g, b]| format!("{r:02X}{g:02X}{b:02X}"))
                    .unwrap_or_else(|| "FFFFFF".to_string()))),
                active: Some(json!(c.active)),
                window: Some(match c.window {
                    Some(w) => {
                        let stated = Window {
                            min: Some(json!(w.min)),
                            max: Some(json!(w.max)),
                            start: Some(json!(w.start)),
                            end: Some(json!(w.end)),
                            extra: Default::default(),
                        };
                        if stated.report(version).is_sound() {
                            stated
                        } else {
                            notes.push(Note::material(format!(
                                "The source's display window for channel {i} (start {}, end \
                                 {}, min {}, max {}) cannot be used, so the full range of the \
                                 data type is written instead",
                                w.start, w.end, w.min, w.max
                            )));
                            full_range.clone()
                        }
                    }
                    None => full_range.clone(),
                }),
                family: None,
                extra: Default::default(),
            })
            .collect()
    };

    let model = match meta.photometric {
        Some(Photometric::Grayscale) => "greyscale",
        _ => "color",
    };
    Some(Omero {
        channels: Some(channels),
        rdefs: Some(RenderDefs {
            model: Some(model.to_string()),
            default_t: None,
            default_z: None,
            extra: Default::default(),
        }),
        extra: Default::default(),
    })
}

/// The channels a photometric interpretation implies, for a source that states
/// none of its own.
///
/// `None` for [`Photometric::Multichannel`], which is why this function exists
/// separately. A multiplex source whose channels nobody named used to get
/// `channel-0` … `channel-n` in white, which is display metadata the source
/// never had, and it launders. Read such a store back and petunia reports named
/// white channels as fact, and a second conversion carries them on. Viewers do
/// better without it, since an absent `omero` lets them assign their own
/// per-channel colormaps rather than honour white for every channel.
///
/// RGB and RGBA keep a derived block, because the pixel layout says which
/// sample is red. Grayscale keeps one too, since a single white channel over
/// the dtype range is what any viewer does unasked and `greyscale` is derived
/// from the layout rather than guessed. That is the line, and it is drawn here.
fn derived_channels(
    photometric: Option<Photometric>,
    n_channels: u32,
    window: &Window,
) -> Option<Vec<Channel>> {
    const RGBA: [(&str, &str); 4] = [
        ("Red", "FF0000"),
        ("Green", "00FF00"),
        ("Blue", "0000FF"),
        ("Alpha", "FFFFFF"),
    ];
    let named: &[(&str, &str)] = match photometric {
        Some(Photometric::Rgb) | Some(Photometric::Rgba) => &RGBA,
        // One channel, white, over the dtype range.
        Some(Photometric::Grayscale) => &[("Channel 0", "FFFFFF")],
        _ => return None,
    };
    Some(
        (0..n_channels)
            .map(|i| {
                let (label, color) = named
                    .get(i as usize)
                    .copied()
                    .unwrap_or(("Channel 0", "FFFFFF"));
                Channel {
                    label: Some(json!(label)),
                    color: Some(json!(color)),
                    active: Some(json!(true)),
                    window: Some(window.clone()),
                    family: None,
                    extra: Default::default(),
                }
            })
            .collect(),
    )
}

/// Multiscale (pyramid) configuration for [`write_ome_zarr`] and
/// [`write_ozx`].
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

/// Stable lower-case spelling of an [`ImageRole`] for the petunia block.
fn role_key(role: ImageRole) -> &'static str {
    match role {
        ImageRole::Pyramid => "pyramid",
        ImageRole::Label => "label",
        ImageRole::Macro => "macro",
        ImageRole::Thumbnail => "thumbnail",
    }
}

/// Build (and persist the metadata for) one Zarr v3 array at `array_path`
/// inside `store`, ready to accept chunk writes.
///
/// Shared by the whole-`Volume` [`write_array`] path and the chunk-streaming
/// path ([`stream`]). Returns the built array plus the resolved `(shape,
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

/// Write one Zarr v3 array at `array_path` inside `store`, the whole level in
/// one region write.
///
/// Used by the pre-built-pyramid public entry points; the memory-bounded
/// `convert` path streams instead (see [`stream`]).
///
/// `vol` is stored planar; an interleaved level is transposed once here.
fn write_array(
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
    array.write_region(&origin, &shape, vol.as_slice(), threads)
}

// ===================================================================
// helpers
// ===================================================================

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
    t: u32,
    c: u32,
    z: u32,
    h: u32,
    w: u32,
}

impl VolAxes {
    fn of(vol: &Array) -> Self {
        VolAxes {
            t: vol.t(),
            c: vol.channels(),
            z: vol.z(),
            h: vol.height(),
            w: vol.width(),
        }
    }
    fn has_t(&self) -> bool {
        self.t > 1
    }
    fn has_c(&self) -> bool {
        self.c > 1
    }
    fn has_z(&self) -> bool {
        self.z > 1
    }
    /// Axis names in storage order.
    fn names(&self) -> Vec<&'static str> {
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
    fn from_stream(s: &StreamShape) -> Self {
        VolAxes {
            t: s.timepoints,
            c: s.channels,
            z: s.depth,
            h: s.height,
            w: s.width,
        }
    }
}

fn default_downsample_factors(n_channels: u32) -> Vec<u64> {
    if n_channels == 1 {
        vec![2, 2]
    } else {
        vec![1, 2, 2]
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

/// Build the `petunia` attributes block, petunia's own namespace, which other
/// Zarr readers ignore (the spec requires unknown keys be passed over).
///
/// Both writers share it and need different things from it, and
/// `ngff_carries_mpp` is the switch.
///
/// * For OME-Zarr and OZX (`true`), the physical pixel size already rides the
///   canonical `coordinateTransformations` scale plus the axis `unit`, which is
///   where every NGFF reader looks and the only place a tool that crops or
///   resamples the store would think to update. The block therefore carries
///   only what NGFF *cannot* express, above all `objective_power`, for which
///   NGFF has no instrument or objective field of any kind. At Standard the
///   reader ignores any `mpp_*` that Full also leaves here.
///
/// * For a plain `.zarr` (`false`), a bare Zarr array has no OME group, no
///   `multiscales`, and so no canonical home for a physical scale at all. The
///   block is then the *only* home, and mpp belongs in it. That is the
///   "canonical home wins" rule applied to a format with no canonical home,
///   rather than an exception to it.
///
/// `Minimal` writes nothing but the ICC profile. `Standard` writes a curated
/// set. `objective_power` is on it because gating a field with nowhere else to
/// go behind an opt-in tier means the default conversion silently drops a
/// slide's "20x". `Full` dumps the entire source bag.
fn build_petunia_block(
    meta: &OmeMeta,
    ngff_carries_mpp: bool,
) -> serde_json::Map<String, Value> {
    use petunia_core::metadata;

    let mut block = serde_json::Map::new();
    let curated: &[&str] = if ngff_carries_mpp {
        &[metadata::OBJECTIVE_POWER, metadata::VENDOR, metadata::ASSERTED]
    } else {
        &[
            metadata::OBJECTIVE_POWER,
            metadata::VENDOR,
            metadata::ASSERTED,
            metadata::MPP_X,
            metadata::MPP_Y,
            metadata::MPP_Z,
        ]
    };

    match meta.detail {
        MetadataDetail::Minimal => {}
        MetadataDetail::Standard => {
            for (k, v) in &meta.source_properties {
                if curated.contains(&k.as_str()) {
                    block.insert(k.clone(), json!(v));
                }
            }
        }
        MetadataDetail::Full => {
            for (k, v) in &meta.source_properties {
                block.insert(k.clone(), json!(v));
            }
        }
    }

    // The ICC profile is preserved at every detail level, including Minimal:
    // it is not provenance, it is the only thing that makes the store's pixels
    // colour-interpretable, and NGFF has no slot for it either.
    if let Some(icc) = &meta.icc_profile {
        use base64::Engine;
        let b64 = base64::engine::general_purpose::STANDARD.encode(icc);
        block.insert("icc_profile".to_string(), json!(b64));
    }
    block
}

/// Build one OME `multiscales` entry from a list of pre-built pyramid levels.
///
/// Per-level `scale` comes from the ratio of each level's dimensions to level
/// 0's, so source-pyramid copies preserve whatever the source's actual
/// downsample was (often 4x or vendor-specific, not just 2x).
///
/// `paths` are the dataset paths relative to the store root, one per level.
/// They are passed in rather than derived from the level index because an
/// image that is not the output's default lives under a slot sub-path.
///
/// The return is the model rather than JSON, which is what makes the reader and
/// the writer agree by construction. This is the same type `crate::metadata`
/// parses back, and it is what [`write_group_metadata`] validates before
/// serialising.
fn build_multiscales_entry(
    axes: &[VolAxes],
    paths: &[String],
    meta: &OmeMeta,
) -> Multiscales {
    let ax = axes[0];

    // Physical pixel size is honoured only at Standard+ and only when known;
    // otherwise the scale is the relative downsample ratio and the space axes
    // carry no unit (claiming "micrometer" without a physical scale is wrong).
    let physical = if meta.detail != MetadataDetail::Minimal {
        meta.physical_size_um
    } else {
        None
    };
    // Z gets a unit only when it has a real spacing to declare. An axis can be
    // physical in-plane and unitless in Z (a stack whose focal step the source
    // never recorded), so the two are decided independently.
    let physical_z = if meta.detail != MetadataDetail::Minimal {
        meta.physical_size_z_um.filter(|v| v.is_finite() && *v > 0.0)
    } else {
        None
    };

    let space_axis = |name: &str, has_unit: bool| -> ModelAxis {
        let a = ModelAxis::new(name, "space");
        if has_unit { a.with_unit("micrometer") } else { a }
    };
    let model_axes: Vec<ModelAxis> = ax
        .names()
        .iter()
        .map(|n| match *n {
            // No unit: petunia has no source of frame interval today, and NGFF
            // treats a unit-less time axis as index-valued, which is honest.
            "t" => ModelAxis::new("t", "time"),
            "c" => ModelAxis::new("c", "channel"),
            "z" => space_axis("z", physical_z.is_some()),
            other => space_axis(other, physical.is_some()),
        })
        .collect();

    let l0_w = ax.w as f64;
    let l0_h = ax.h as f64;
    let mut datasets: Vec<ModelDataset> = Vec::with_capacity(axes.len());
    for (i, lax) in axes.iter().enumerate() {
        let lax = *lax;
        let ratio_y = l0_h / lax.h as f64;
        let ratio_x = l0_w / lax.w as f64;
        let (sy, sx) = match physical {
            Some([py, px]) => (py * ratio_y, px * ratio_x),
            None => (ratio_y, ratio_x),
        };
        // The Z scale does *not* change down the pyramid. Levels downsample
        // in-plane only, so every level has the same focal planes at the same
        // spacing - scaling z by the level ratio would claim the stack got
        // physically thinner as the images got smaller.
        let sz = physical_z.unwrap_or(1.0);

        let scale: Vec<f64> = ax
            .names()
            .iter()
            .map(|n| match *n {
                // Neither t nor c is downsampled, so their scale is 1 at every
                // level - exactly like z, which stays at its physical spacing.
                "t" | "c" => 1.0,
                "z" => sz,
                "y" => sy,
                _ => sx,
            })
            .collect();

        let path = paths.get(i).cloned().unwrap_or_else(|| i.to_string());
        // 0.6 requires every dataset transformation to name what it maps from
        // and into; 0.4 / 0.5 have exactly one implicit target and no syntax
        // for saying so. Same numbers either way - only the framing differs.
        let kind = TransformKind::Scale { scale: Some(scale) };
        let transform = match meta.ngff_version {
            NgffWriteVersion::V05 => ModelTransform {
                kind,
                path: None,
                interpolation: None,
                name: None,
                input: None,
                output: None,
            },
            NgffWriteVersion::V06 => ModelTransform {
                kind,
                path: None,
                interpolation: None,
                name: None,
                input: Some(Endpoint::Object(EndpointObject {
                    name: None,
                    path: Some(path.clone()),
                })),
                output: Some(Endpoint::Object(EndpointObject {
                    name: Some(INTRINSIC_SYSTEM.to_string()),
                    path: None,
                })),
            },
        };
        datasets.push(ModelDataset {
            path,
            coordinate_transformations: vec![transform],
            extra: Default::default(),
        });
    }
    // Strict profile: `name`, `type` and `metadata` are what `strict_image.
    // schema` adds over `image.schema`, and all three are things petunia
    // actually knows. Held back at Minimal, which exists to emit structure and
    // nothing else.
    let strict = meta.detail != MetadataDetail::Minimal;
    let (axes, coordinate_systems) = match meta.ngff_version {
        NgffWriteVersion::V05 => (Some(model_axes), None),
        // 0.6 has no `axes` key: the axes are the intrinsic coordinate
        // system's, and the datasets above point at it by name.
        NgffWriteVersion::V06 => (
            None,
            Some(vec![ModelCoordinateSystem {
                name: INTRINSIC_SYSTEM.to_string(),
                axes: model_axes,
                extra: Default::default(),
            }]),
        ),
    };
    // No `version` here. It is a v0.4-ism: 0.4 repeated the string inside every
    // multiscales item because there was nowhere else to put it, and 0.5 moved
    // it to the one required `ome.version` above. Neither the 0.5 nor the 0.6
    // schema has a slot for it, and petunia was emitting it into both. The
    // model has no field for it, so it cannot come back by accident.
    Multiscales {
        name: strict.then(|| multiscale_name(meta, paths)),
        axes,
        coordinate_systems,
        datasets,
        coordinate_transformations: None,
        method: strict.then(|| meta.downsample.as_ref().map(|d| d.method.clone())).flatten(),
        metadata: strict
            .then(|| meta.downsample.as_ref().map(|d| d.params.clone()))
            .flatten(),
        // Empty, always: petunia authors this document rather than passing one
        // through, so there is nothing unmodelled to carry. This is also what
        // guarantees the v0.4-era `version` key cannot reappear in output.
        extra: Default::default(),
    }
}

/// Name of the coordinate system every dataset maps into, under 0.6.
///
/// "intrinsic" is the spec's own word for it and what its examples use. The
/// string is arbitrary as far as the schema is concerned, needing only to match
/// between the `coordinateSystems` entry and every dataset's `output.name`.
/// Matching the spec's vocabulary means a reader eyeballing the JSON sees the
/// term the prose uses.
const INTRINSIC_SYSTEM: &str = "intrinsic";

/// The multiscales `name`, falling back to the output path when the source
/// supplied none.
///
/// A fallback is legitimate here in a way a fabricated pixel size never is. A
/// name is a label for humans rather than a measurement, and
/// `strict_image.schema` requires one. The fallback is the image's own slot
/// inside the store, so it is derived from the output rather than invented
/// about the input.
fn multiscale_name(meta: &OmeMeta, paths: &[String]) -> String {
    if let Some(name) = &meta.name {
        return name.clone();
    }
    match paths.first().map(String::as_str) {
        // The default image's level 0 is `"0"`, which names nothing useful.
        Some("0") | None => "image".to_string(),
        // Everything else lives under a slot: `label/0` -> `label`.
        Some(p) => p.rsplit_once('/').map_or(p, |(head, _)| head).to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use petunia_core::{ChannelDesc, ChannelWindow};

    const V05: crate::metadata::NgffVersion = crate::metadata::NgffVersion::V05;

    fn meta(photometric: Photometric, channels: Vec<ChannelDesc>) -> OmeMeta {
        OmeMeta {
            detail: MetadataDetail::Standard,
            photometric: Some(photometric),
            channels,
            ..OmeMeta::default()
        }
    }

    fn labels(o: &Omero) -> Vec<Option<String>> {
        o.channels()
            .iter()
            .map(|c| c.label.as_ref().and_then(|v| v.as_str()).map(str::to_string))
            .collect()
    }

    /// The tag defines sample 0 as red, so naming the triple is derivation
    /// rather than invention.
    #[test]
    fn an_rgb_source_gets_a_derived_red_green_blue_block() {
        let o = build_omero(&meta(Photometric::Rgb, Vec::new()), 3, SampleType::U8, &V05, &mut Vec::new())
            .expect("RGB keeps its block");
        assert_eq!(
            labels(&o),
            [Some("Red".into()), Some("Green".into()), Some("Blue".into())]
        );
        assert_eq!(o.rdefs.as_ref().and_then(|r| r.model.as_deref()), Some("color"));
    }

    /// One white channel over the dtype range is what any viewer does unasked,
    /// and `greyscale` comes from the layout.
    #[test]
    fn a_grayscale_source_gets_one_white_channel() {
        let o = build_omero(&meta(Photometric::Grayscale, Vec::new()), 1, SampleType::U16, &V05, &mut Vec::new())
            .expect("grayscale keeps its block");
        assert_eq!(o.channels().len(), 1);
        assert_eq!(
            o.channels()[0].color.as_ref().and_then(|v| v.as_str()),
            Some("FFFFFF")
        );
        let w = o.channels()[0].window.as_ref().expect("window");
        assert_eq!(w.max.as_ref().and_then(|v| v.as_f64()), Some(65535.0));
        assert_eq!(o.rdefs.as_ref().and_then(|r| r.model.as_deref()), Some("greyscale"));
    }

    /// The line this tier draws. A multiplex source nobody named the channels
    /// of gets no block, because `channel-0` in white is display metadata the
    /// source never had and a second conversion would carry it on as fact.
    #[test]
    fn an_unnamed_multichannel_source_gets_no_block_at_all() {
        assert!(
            build_omero(&meta(Photometric::Multichannel, Vec::new()), 4, SampleType::U16, &V05, &mut Vec::new())
                .is_none()
        );
    }

    /// The same source once it states one channel keeps its block, and the
    /// entries are the source's rather than derived.
    #[test]
    fn a_stated_channel_list_is_carried_through() {
        let stated = vec![
            ChannelDesc {
                label: Some("DAPI".into()),
                color: Some([0x00, 0x00, 0xFF]),
                window: None,
                active: true,
            },
            ChannelDesc { label: None, color: None, window: None, active: false },
        ];
        let o = build_omero(&meta(Photometric::Multichannel, stated), 2, SampleType::U16, &V05, &mut Vec::new())
            .expect("a stated list is a block");
        assert_eq!(labels(&o), [Some("DAPI".into()), None]);
        assert_eq!(
            o.channels()[0].color.as_ref().and_then(|v| v.as_str()),
            Some("0000FF")
        );
        // An unstated colour falls back to white, which is a display default
        // rather than a claim about the channel; the label stays absent.
        assert_eq!(
            o.channels()[1].color.as_ref().and_then(|v| v.as_str()),
            Some("FFFFFF")
        );
        assert_eq!(o.channels()[1].active.as_ref().and_then(|v| v.as_bool()), Some(false));
    }

    /// A display window no renderer can use is replaced by the full range of
    /// the data type, with a material note, rather than written as stated or
    /// failing the conversion.
    #[test]
    fn an_unusable_source_window_is_replaced_by_the_full_range() {
        let (lo, hi) = dtype_display_range(SampleType::U8);
        for (what, w) in [
            ("start above end", ChannelWindow { start: 200.0, end: 100.0, min: 0.0, max: 255.0 }),
            ("min above max", ChannelWindow { start: 0.0, end: 255.0, min: 255.0, max: 0.0 }),
            ("not a number", ChannelWindow { start: f64::NAN, end: 255.0, min: 0.0, max: 255.0 }),
        ] {
            let stated = vec![ChannelDesc {
                label: Some("DAPI".into()),
                color: None,
                window: Some(w),
                active: true,
            }];
            let mut notes = Vec::new();
            let o = build_omero(
                &meta(Photometric::Multichannel, stated),
                1,
                SampleType::U8,
                &V05,
                &mut notes,
            )
            .expect("a stated list is a block");
            let window = o.channels()[0].window.as_ref().expect("a window");
            assert_eq!((&window.start, &window.end), (&Some(json!(lo)), &Some(json!(hi))), "{what}");
            assert_eq!((&window.min, &window.max), (&Some(json!(lo)), &Some(json!(hi))), "{what}");
            assert!(o.report(&V05).is_sound(), "{what}: {:?}", o.report(&V05));
            assert_eq!(notes.len(), 1, "{what}: {notes:?}");
            assert!(notes[0].is_material(), "{what}");
            assert!(notes[0].message.contains("channel 0"), "{what}: {}", notes[0]);
        }
    }

    /// A usable window is written as the source states it, with no note.
    #[test]
    fn a_usable_source_window_is_carried_through() {
        let w = ChannelWindow { start: 10.0, end: 200.0, min: 0.0, max: 255.0 };
        let stated =
            vec![ChannelDesc { label: Some("DAPI".into()), color: None, window: Some(w), active: true }];
        let mut notes = Vec::new();
        let o = build_omero(&meta(Photometric::Multichannel, stated), 1, SampleType::U8, &V05, &mut notes)
            .expect("a stated list is a block");
        let window = o.channels()[0].window.as_ref().expect("a window");
        assert_eq!((&window.start, &window.end), (&Some(json!(10.0)), &Some(json!(200.0))));
        assert!(notes.is_empty(), "{notes:?}");
    }

    /// Whatever is emitted has to satisfy the validator that judges it on the
    /// way back in.
    #[test]
    fn every_derived_block_validates() {
        for (photometric, n) in [
            (Photometric::Rgb, 3),
            (Photometric::Rgba, 4),
            (Photometric::Grayscale, 1),
        ] {
            let o = build_omero(&meta(photometric, Vec::new()), n, SampleType::U8, &V05, &mut Vec::new())
                .expect("a block");
            let report = o.report(&crate::metadata::NgffVersion::V05);
            assert!(report.is_sound(), "{photometric:?}: {report:?}");
        }
    }

    /// The writer can no longer emit a document its own validator rejects.
    ///
    /// Nothing the writer builds today reaches an `Error`, and the check is
    /// what keeps that true. It is exercised on a hand-made document instead,
    /// because a writer bug that produced one would otherwise ship in silence.
    #[test]
    fn a_document_the_validator_rejects_fails_the_write() {
        let empty = ImageDocument { multiscales: Some(Vec::new()), omero: None };
        let err = check_before_writing(&empty, NgffWriteVersion::V05, "/")
            .expect_err("an empty multiscales list is invalid");
        assert!(err.to_string().contains("does not validate"), "{err}");
        assert!(err.to_string().contains("multiscales-non-empty"), "{err}");
    }

    /// A finding the schema blesses must not fail the write. The specification
    /// ships a document with a two-entry scale for three axes as *valid*, but
    /// no reader can apply that scale, so petunia does not write one.
    #[test]
    fn a_semantic_finding_fails_the_write() {
        let doc: ImageDocument = serde_json::from_str(
            r#"{"multiscales":[{"axes":[{"name":"z","type":"space"},
                 {"name":"y","type":"space"},{"name":"x","type":"space"}],
               "datasets":[{"path":"0","coordinateTransformations":[
                 {"type":"scale","scale":[1.0,1.0]}]}]}]}"#,
        )
        .expect("parse");
        let report = doc.report(&crate::metadata::NgffVersion::V05);
        assert!(report.is_valid() && !report.is_sound(), "{report:?}");
        let err = check_before_writing(&doc, NgffWriteVersion::V05, "/")
            .expect_err("a scale no reader can apply must not be written");
        assert!(err.to_string().contains("the root group does not validate"), "{err}");
        assert!(err.to_string().contains("transform-length-matches-axes"), "{err}");
    }
}
