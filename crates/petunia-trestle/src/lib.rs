// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Self-contained reader for Trestle multi-file TIFF whole-slide images.
//!
//! # Format
//!
//! A Trestle slide is a folder holding the main `<name>.tif`, a classic
//! multi-page tiled-JPEG pyramid whose `Software` tag starts with `MedScan`,
//! plus proprietary sidecars for the macro, focal planes and regions of
//! interest.
//!
//! Trestle tiles overlap, so the base IFD's `Key=Value;` `ImageDescription`
//! carries per-level overlaps in `OverlapsXY`. Reported level dimensions are
//! overlap-adjusted to `width - (cols - 1) * ox`, the stored size less the
//! overlap between each pair of adjacent tiles, and reads stitch the tiles with
//! a painter's composite. Levels past the `OverlapsXY` list have no overlap and
//! a partial last tile, so their extent is the stored size itself; rounding
//! those up to the tile grid puts the coarse levels on the wrong tissue.
//!
//! This crate is a metadata and overlap-stitching layer over [`petunia_tiff`],
//! reusing the generic TIFF parser and per-tile JPEG decode. It reads the
//! `ImageDescription` for the overlaps and objective power; the resolution
//! rationals are micrometres per pixel directly. The macro comes from the
//! sibling `.Full` JPEG.
//!
//! # API
//!
//! [`Scan::open`] takes the main `.tif` and returns a [`petunia_core::Scan`]
//! with the WSI pyramid as the default image plus a macro overview.
//! [`is_trestle`] is the cheap sniff that routes a `.tif` here ahead of the
//! generic reader.
//!
//! # Limitations
//!
//! - Only the `.Full` macro sidecar is surfaced; the region-of-interest and
//!   focal-plane sidecars are not.

pub mod meta;
pub mod scan;

pub use scan::{is_trestle, is_trestle_source, is_trestle_tiff, Scan, TrestlePyramid};

pub use petunia_core::{
    Array, Error, ImageDesc, ImageRole, LevelInfo, Photometric, Plane, Metadata, Region, Result, SampleType, Scan as CoreScan, metadata,
};
