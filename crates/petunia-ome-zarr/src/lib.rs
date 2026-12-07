// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Self-contained reader and writer for OME-Zarr, also called OME-NGFF.
//!
//! # Format
//!
//! An OME-NGFF store is a Zarr hierarchy, a group carrying `multiscales`
//! metadata over one chunked array per pyramid level. Reads cover NGFF 0.4 on
//! Zarr v2, NGFF 0.5 on Zarr v3, and the unitless-axes dialect, plus `.ozx`, a
//! single-file ZIP of an OME-Zarr per RFC-9, and a bare Zarr v3 array with no
//! OME group, which reads as one level with axes from `dimension_names`.
//!
//! Any permutation of the TCZYX axes is transposed into a canonical planar
//! [`Array`], and every NGFF scalar dtype surfaces as a [`SampleType`].
//!
//! There are three container kinds.
//!
//! - An image carries `ome.multiscales` and opens through [`Scan`].
//! - A plate carries `ome.plate` and opens through [`Plate`].
//! - A well carries `ome.well` and is usually reached from [`Plate::well`].
//!
//! [`detect`] dispatches an unknown path. Remote stores open through
//! `Scan::open_remote` behind the `remote` feature.
//!
//! # API
//!
//! [`Scan::to_scan`] hands back a [`petunia_core::Scan`] in which each
//! `multiscales` entry is one addressable [`petunia_core::Image`]. OME-Zarr is
//! always [`petunia_core::ChannelStorage::Planar`] with one photometric sample
//! per array cell, so more than one channel means
//! `Photometric::Multichannel`. A read takes a [`Region`] and returns an
//! [`Array`] in whichever layout was asked for; planar is free here.
//!
//! Behind the `write` feature, [`write::OmeZarrWriter`] emits `.zarr`,
//! `.ome.zarr` and `.ozx`, converting every image a `Scan` carries chunk by
//! chunk, [`write::write_plate`] authors an HCS plate from one scan per field
//! of view, and [`write::write_labels`] adds a `labels/` group of segmentation
//! masks to a directory store.
//!
//! [`model`] is the typed NGFF document layer both halves go through, and
//! [`model::Validate`] checks a document against the revision it claims.
//!
//! # Limitations
//!
//! Physical pixel size is read only when the axes declare a unit, and NGFF
//! cannot express objective magnification at all, so that and the ICC profile
//! are carried in `attributes.petunia`. The same applies to an image's role.
//! A label and a slide are both multiscales to NGFF, so a converted store
//! records roles under `attributes.petunia.images` and a store written
//! elsewhere reads every image as a pyramid.
//!
//! Writers target local stores only. An HCS plate can be authored as a
//! directory but not as `.ozx`, because [`Plate`] navigates its wells by
//! filesystem path and [`Scan`] cannot root at a prefix inside a store. A
//! zipped plate would be a file this crate could write and not read. A `labels/` group can
//! be *added* to a directory store alone, because `.ozx` is written in one pass
//! through a write-only store and an archive cannot be appended to; masks named
//! before that pass starts reach any target through
//! [`write::OmeZarrWriter::with_labels`].
//!
//! Labels are found at the store root only. NGFF puts the group beside the
//! image group, which for a single-image store is the root; inside a
//! multi-series collection each series would carry its own. Reading those
//! would cost one probe per series on every open of every collection (a full
//! round trip each, remotely) for something no known store has, so the cost
//! is not paid rather than a feature being claimed.
//!
//! [`model::Validate`] answers conformance level 2, one attributes object
//! judged alone, under either schema profile ([`model::Profile`]). Every
//! document kind the specification defines is judged, `scene` included. A
//! `scene` is judged and not read, since composing several images into one
//! through transformations between their coordinate systems is a model this
//! library does not have.
//!
//! `.ozx` reads through [`petunia_core::Source`], so an archive opens from a
//! local mapping or a URL with the same code. DEFLATE'd entries are inflated on
//! read even though the writer only emits stored entries, as RFC-9 asks.

#[cfg(test)]
mod codec;
pub mod error;
pub mod hierarchy;
pub mod metadata;
pub mod model;
pub mod ozx;
pub mod plate;
#[cfg(feature = "remote")]
pub mod remote;
pub mod scan;
#[cfg(feature = "write")]
pub mod write;

#[cfg(test)]
mod oracle_tests;

pub use metadata::{
    AcquisitionInfo, AxisTransform, ChannelInfo, ChannelWindow, CoordinateSystem,
    CoordinateTransform, ImageLabel, LabelColor, LabelledImage, NgffKind, NgffVersion, RenderDefs,
    StoreContents, WellEntry, WellImage,
};
pub use plate::{Plate, Well};
pub use scan::{
    ChunkCacheMode, ChunkCacheOptions, LabelSeries, Level, PhysicalAxis, Scan, SeriesPyramid,
    STORED_DTYPE,
};

/// Detect what NGFF container kind is rooted at `path`.
pub fn detect<P: AsRef<std::path::Path>>(path: P) -> Result<NgffKind> {
    metadata::detect_kind(path.as_ref())
}

// `petunia_core::metadata` is not among these. This crate's own `metadata` is
// the NGFF document module, and one name cannot be both. A caller who wants
// the key constants reaches `petunia_core::metadata::MPP_X` directly.
pub use petunia_core::{
    Array, Axes, AxisExtent, AxisRead, ChannelStorage, DimensionOrder, Error, ImageDesc, ImageRole, LevelInfo, Plane, Metadata, Region, Result, SampleType, Scan as CoreScan, Tiles,
};
