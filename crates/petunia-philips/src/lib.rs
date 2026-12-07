// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Self-contained reader for Philips single-file TIFF whole-slide images.
//!
//! This is the `.tiff` export from Philips scanners; the proprietary
//! `.isyntax` format is unrelated and read by `petunia-isyntax`.
//!
//! # Format
//!
//! A tiled BigTIFF whose base IFD has a `Software` tag starting with `Philips`
//! and an `ImageDescription` holding a `<DataObject ObjectType="DPUfsImport">`
//! XML blob. Tiles are 8-bit RGB JPEG. The pyramid is the base IFD plus the
//! `NewSubfileType`-reduced `level=N` IFDs; trailing IFDs whose
//! `ImageDescription` starts with `Macro` or `Label` are the associated images.
//!
//! Background-only regions are stored sparsely, so an omitted tile has a zero
//! `TileByteCount` and reads back as white. Every level's stored dimensions are
//! padded up to a whole tile, so the reader reports each level at its real
//! extent of `ceil(base / 2^N)` with downsample `2^N`; see [`scan`].
//!
//! This crate is a metadata and sparse-tile layer over [`petunia_tiff`],
//! reusing the generic TIFF parser, tile decoder and region stitcher, and
//! reading the XML only for pixel spacing and the barcode.
//!
//! # API
//!
//! [`Scan::open`] returns a [`petunia_core::Scan`] with the WSI pyramid as the
//! default image, plus role-tagged macro and label images when present.
//! [`is_philips`] is the cheap content sniff that routes a `.tif` here ahead of
//! the generic reader.
//!
//! # Limitations
//!
//! - Label and macro are read from their TIFF IFDs; the base64
//!   `PIM_DP_IMAGE_DATA` XML form is not decoded, since every observed file
//!   carries the IFD too.
//! - The base level is reported at its stored size. Its right and bottom edges
//!   may hold up to a tile of white padding, and nothing in the file says how
//!   much, since the XML's `PIIM_PIXEL_DATA_REPRESENTATION_COLUMNS` and `ROWS`
//!   repeat the padded numbers.
//! - A WSI IFD with no `level=N` in its `ImageDescription`, or whose stored size
//!   is not `ceil(base / 2^N)` padded within its own tile grid, keeps a
//!   dimension-derived downsample.

pub mod scan;
pub mod xml;

pub use scan::{is_philips, is_philips_source, is_philips_tiff, PhilipsPyramid, Scan};

pub use petunia_core::{
    Array, Axes, AxisExtent, Error, ImageDesc, ImageRole, LevelInfo, Photometric, Plane, Metadata, Region, Result, SampleType, Scan as CoreScan, metadata,
};
