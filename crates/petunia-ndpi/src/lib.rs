// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Self-contained reader for Hamamatsu NDPI whole-slide images.
//!
//! # Format
//!
//! NDPI files are little-endian classic-TIFF containers with vendor private
//! tags in the 65420 to 65442 range. Each pyramid level is a single JPEG strip
//! rather than a tile grid, and level geometry is read from the TIFF directory
//! because NDPI zeroes the JPEG SOF on chunked strips.
//!
//! The private `McuStarts` tag records the byte offset of every restart chunk,
//! so a region read slices only the chunks overlapping the request and rebuilds
//! a minimal JPEG around them instead of decoding a multi-gigabyte level in one
//! shot.
//!
//! Strip offsets and byte counts stay 32-bit even past 4 GiB. The true 64-bit
//! values are recovered by probing each 4 GiB block for the JPEG SOI marker to
//! find the offset and the EOI marker to find the length.
//!
//! # API
//!
//! [`Scan::open`] parses the file and returns a [`petunia_core::Scan`] whose
//! first image is the main pyramid, followed by role-tagged macro, map and
//! label images. A directory that fails to parse is skipped rather than failing
//! the whole open. A read returns an [`Array`] in whichever [`ChannelStorage`]
//! the request asked for, with pixel semantics from [`Photometric`]. The base
//! IFD's ICC profile, when present, is the image handle's `icc_profile`.
//!
//! # Limitations
//!
//! NDPI carries no Z or T axis, so every image's [`Axes`] has both absent and
//! RGB levels expose three interleaved channels on the C axis. Reads return raw
//! device RGB; enable the core `icc` feature to colour-manage to sRGB.

pub mod error;
pub mod hamamatsu;
pub mod level;
pub mod scan;
pub mod tiff;

pub use level::Level;
pub use scan::Scan;

pub use petunia_core::{
    Array, Axes, AxisExtent, AxisRead, ChannelStorage, Error, ImageDesc, ImageRole, LevelInfo, Photometric, Plane, Metadata, Region, Result, SampleType, Scan as CoreScan, Tiles, metadata,
};
