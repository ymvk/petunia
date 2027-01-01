// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Unified entry point for the petunia whole-slide readers.
//!
//! Six nouns cover the API. A [`Scan`] holds [`Image`]s, a read is a
//! [`Region`], a walk is [`Tiles`], both return an [`Array`], and
//! [`Metadata`] is what the slide said about itself. One [`open`] dispatcher
//! picks the backend from the file's name and content.
//!
//! ```no_run
//! use petunia::{open, Region};
//!
//! let slide = open("slide.svs")?;
//! let image = slide.default_image().unwrap();      // the main pyramid
//! let region = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;
//! println!("{}x{}", region.width(), region.height());
//! # Ok::<(), petunia::Error>(())
//! ```
//!
//! Nothing is decoded until a region or a tile walk asks for pixels. A
//! [`Region`] is in slide coordinates whatever level it names, so one request
//! means the same tissue at every resolution.
//!
//! [`Scan::annotations`] reads what has been drawn over the slide, from SVS,
//! OME-TIFF, CZI and DICOM.
//!
//! Each backend and writer is a Cargo feature, and every one of them is on by
//! default, as is `icc`. A build that needs fewer turns the default off with
//! `default-features = false` and names the formats it reads, such as `svs`.
//! `remote` is never on by default.

#[cfg(feature = "ome-zarr-write")]
pub mod convert;
pub mod dispatch;
#[cfg(feature = "image-write")]
pub mod image_out;
pub mod ops;
#[cfg(any(feature = "ome-zarr-write", feature = "ome-tiff-write", feature = "image-write"))]
pub mod write;

pub use dispatch::{looks_like_url, open, Backend, REMOTE_SCHEMES};
#[cfg(any(feature = "ome-zarr-write", feature = "ome-tiff-write", feature = "image-write"))]
pub use write::{write, write_image, writer_for};

#[cfg(feature = "remote")]
pub use dispatch::{OpenOptions, open_remote, open_remote_with};
#[cfg(all(feature = "remote", feature = "ome-zarr-write"))]
pub use dispatch::open_remote_labelled;

#[cfg(feature = "icc")]
pub use petunia_core::SrgbTransform;

// Re-export every public item `petunia-core` exposes, so downstream code can
// write `use petunia::*` and be done with it. The list is exhaustive on
// purpose: the facade is the only surface most users see, and a name that lives
// in core but not here is invisible to them.

// Pre-decode discovery: what a scan holds, before any pixels are read.
pub use petunia_core::{ChannelDesc, ChannelWindow, ImageDesc, ImageRole, LevelInfo};

// An image held in memory, as a scan a writer takes: `Scan::from_memory`.
pub use petunia_core::InMemoryImage;

// The pixel buffer and its layout descriptors.
pub use petunia_core::{Array, ChannelStorage, Photometric, SampleType};

// Axes, planes, and range validation.
pub use petunia_core::{
    Axes, AxisExtent, AxisRead, DimensionOrder, Plane, check_axis, resolve_range,
};

// Slide-space addressing: the request builder and the exact level mapping.
pub use petunia_core::{
    At, LevelRect, NdSelection, Region, Scan, Selection, SlideRect, Tiles, base_to_level, level_to_base,
    project_span,
};

// What is drawn over a scan's images: `Scan::annotations`.
pub use petunia_core::{annotation, Annotation, AnnotationGroup, Annotations, Shape};

// The two handles a caller actually holds. `Scan` is above, with the
// addressing types it is opened into.
pub use petunia_core::Image;

// What a reader hands the core, for a caller that builds a `Scan` of its own
// or reaches the level behind an `Image`.
pub use petunia_core::{ImageParts, LevelBackend, shared, tile_rect};

// The thread budget a read runs on, and how a caller that owns its own
// worker threads pins one.
pub use petunia_core::concurrency;

// Tile iteration. One iterator, one spec, one tile type.
pub use petunia_core::{par_tiles, TileIter, TileOut, TilePlan};

// Physical resolution: microns-per-pixel / magnification -> pyramid level.
pub use petunia_core::{resolve_levels, LevelGeometry, Resolution, Target};

// Resampling and sample-type conversion.
pub use petunia_core::{
    Filter, ResamplePlan, Scratch, apply_window, convert_sample_type, normalize, resize, to_u8,
};

// Metadata. For slides that carry none, `Scan::with_metadata` overlays it.
pub use petunia_core::{Metadata, metadata};

// Decoded-tile caching. `cached(&scan, cache)` re-serves every level through
// a shared `TileCache`.
pub use petunia_core::{cached, CacheStats, CachedLevel, TileCache, TileKey};

// Where a slide's bytes come from. `MmapSource` is always available: the
// facade depends on `petunia-core` with its default features, which include
// `mmap`.
pub use petunia_core::{FileSource, MemSource, MmapSource, Source};

// The write side, mirroring the read stack.
pub use petunia_core::{
    Downsample, ImagePlan, ImageSelection, LevelPolicy, LevelShape, LevelSource, MetadataDetail,
    OutputLevel, WriteOptions, WriteReport, Writer, plan, slots, write_staged,
};

// What an open or a write noticed short of failing, returned for the caller to
// show or not. `Scan::notes` and `WriteReport::notes` carry them.
pub use petunia_core::{Impact, Note};

// Errors.
pub use petunia_core::{Axis, Error, Result};

// Re-export each enabled backend as a submodule so users can still
// reach the format-specific types (e.g. `petunia::svs::Scan::open`,
// `petunia::ome_tiff::Scan::open`) when they need them.
#[cfg(feature = "svs")]
pub use petunia_svs as svs;

#[cfg(feature = "ndpi")]
pub use petunia_ndpi as ndpi;

#[cfg(feature = "ome-tiff")]
pub use petunia_ome_tiff as ome_tiff;

#[cfg(feature = "tiff")]
pub use petunia_tiff as tiff;

#[cfg(feature = "philips")]
pub use petunia_philips as philips;

#[cfg(feature = "trestle")]
pub use petunia_trestle as trestle;

#[cfg(feature = "huron")]
pub use petunia_huron as huron;

#[cfg(feature = "ventana")]
pub use petunia_ventana as ventana;

#[cfg(feature = "qptiff")]
pub use petunia_qptiff as qptiff;

#[cfg(feature = "czi")]
pub use petunia_czi as czi;

#[cfg(feature = "zvi")]
pub use petunia_zvi as zvi;

#[cfg(feature = "vsi")]
pub use petunia_vsi as vsi;

#[cfg(feature = "kfbio")]
pub use petunia_kfbio as kfbio;

#[cfg(feature = "isyntax")]
pub use petunia_isyntax as isyntax;

#[cfg(feature = "ome-zarr")]
pub use petunia_ome_zarr as ome_zarr;

#[cfg(feature = "dicom")]
pub use petunia_dicom as dicom;

#[cfg(feature = "vms")]
pub use petunia_vms as vms;

#[cfg(feature = "scn")]
pub use petunia_scn as scn;

#[cfg(feature = "mrxs")]
pub use petunia_mrxs as mrxs;

#[cfg(any(feature = "jpeg", feature = "png"))]
pub use petunia_raster as raster;

// The byte-range `Source` layer behind `open_remote`. Re-exported so callers
// can name `HttpRangeSource` / `RemoteOptions` without a second dependency.
#[cfg(feature = "remote")]
pub use petunia_remote as remote;
