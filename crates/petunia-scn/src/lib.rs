// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Self-contained reader for Leica SCN whole-slide images.
//!
//! # Format
//!
//! An SCN slide is a single-file BigTIFF whose first IFD's `ImageDescription`
//! carries a Leica XML descriptor (namespace `.../scn/2010/03/10` or
//! `.../scn/2010/10/01`) describing a `<collection>` of `<image>` blocks. Each
//! main `<image>` is a spatial ROI with its own pyramid and per-channel TIFF
//! directories; macros are low-magnification collection-extent overviews.
//! Tiles are baseline JPEG, chunky RGB for brightfield and one MONOCHROME IFD
//! per channel for fluorescence.
//!
//! # API
//!
//! [`Scan::open`] returns a [`petunia_core::Scan`] holding one
//! [`petunia_core::Image`] per main `<image>` (each addressed by its
//! index into `Scan::images`) plus role-tagged
//! [`petunia_core::ImageRole::Macro`] entries. Read pixels with the image
//! handle's `read` over a [`Region`], or walk them with `tiles`; either
//! returns an [`Array`] in whichever [`petunia_core::ChannelStorage`] the
//! request asked for. The handle's `icc_profile` returns the embedded ICC
//! profile (TIFF tag 34675) when present.
//!
//! Channels follow the uniform channel model, where `axes.c.size` is the total
//! channel count.
//!
//! - Brightfield is chunky RGB in one IFD, giving `axes.c = Full(3)`,
//!   `channel_storage = Interleaved` and `photometric = Rgb`.
//! - Fluorescence is one monochrome IFD per channel, giving `axes.c = Full(N)`,
//!   `channel_storage = Planar` and `photometric = Multichannel`. Every channel
//!   is decoded individually, and a read returns them in that native planar
//!   layout unless the request asks for `.interleaved()`.
//!
//! Focal planes come from the `z` attribute on `<dimension>`. A stack repeats
//! each (resolution, channel) once per plane, each pointing at its own IFD, and
//! those become `axes.z`. `spacingZ` is reported as `mpp_z` only when the
//! series has more than one plane, because it is the scanner's focus step and
//! is written on single-plane images too, so publishing it unconditionally
//! would assert a Z geometry the file does not have. It stays available as
//! `leica.spacing-z-nm` either way.
//!
//! # Limitations
//!
//! Read-only, and there is no T axis, since SCN has no time dimension. JPEG
//! tiles cover 8-bit brightfield only, and LZW, Deflate and uncompressed carry
//! the 16-bit fluorescence path.

pub mod descriptor;
pub mod error;
pub mod level;
pub mod series;
pub mod scan;
pub mod tiff;
pub mod tile;

pub use descriptor::{
    parse as parse_descriptor, ChannelSetting, Collection, Dimension, ImageDescriptor,
    ScnDescriptor, ScnNamespace, View,
};
pub use error::{Error, Result};
pub use series::{Catalog, Macro, Series, SeriesLevel};
pub use scan::Scan;
// The byte-range layer lives in petunia-core now; re-exported so callers
// that reach for `petunia_scn::Source` still find it.
pub use petunia_core::{
    Array, MmapSource, Region, Scan as CoreScan, Source,
};
pub use tiff::{ByteOrder, Entry, FieldType, Ifd, TiffKind, TiffReader};

pub use petunia_core::{
    Axes, AxisExtent, AxisRead, ImageDesc, ImageRole, LevelInfo, Plane, Metadata, SampleType, Tiles, metadata,
};
