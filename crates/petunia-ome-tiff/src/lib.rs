// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Self-contained reader and writer for OME-TIFF (Open Microscopy
//! Environment) whole-slide histology images.
//!
//! # Format
//!
//! OME-TIFF is a TIFF container, classic or BigTIFF in either byte order,
//! plus an OME-XML metadata block embedded in the first IFD's
//! `ImageDescription`. The XML enumerates one or more `<Image>` series and
//! declares each series's 5-D `(X, Y, Z, C, T)` shape, dimension order,
//! unit-aware physical pixel size, and objective magnification. Pyramid
//! levels hang off each base IFD as SubIFDs (tag 330) or as legacy
//! reduced-resolution siblings (`NewSubfileType = 1`). The XML's `<TiffData>`
//! elements place each plane on a page, of the same file or of another in a
//! set, and a set can keep its XML in a file of its own. Tiles and strips
//! decode through `petunia-tiff`'s engine, from JPEG, JPEG 2000, LZW, Deflate,
//! PackBits, WebP, or stored uncompressed, in chunky or planar layout.
//! Unsigned min-is-white gray is returned as min-is-black.
//!
//! # API
//!
//! [`Scan::open`] parses the TIFF and OME-XML once and returns a
//! [`petunia_core::Scan`] holding one [`petunia_core::Image`] per `<Image>`
//! series, the largest being the default. Each series declares its Z, C and T
//! extents in its [`petunia_core::Axes`], a `Photometric` interpretation, and a
//! `ChannelStorage`, which is interleaved for brightfield RGB and planar for
//! per-channel fluorescence.
//!
//! Any file of a set opens the whole set, a TIFF or the `.companion.ome` or
//! `.ome.xml` file that holds its metadata. The others are looked for in the
//! same folder and opened when their planes are read, at most 32 at a time. A
//! channel, focal plane or timepoint with no page that is there is left out,
//! which [`petunia_core::Scan::notes`] says, and reading a single missing plane
//! is an error. In a set of one image a file, the default is the largest image
//! in the file opened.
//!
//! A read takes an arbitrary `(t, c, z, y, x)` [`Region`] and returns an
//! [`Array`] in whichever [`petunia_core::ChannelStorage`] was asked for,
//! dispatching across the per-plane IFDs via the series's dimension order;
//! `tiles` / `par_tiles` walk them instead. `default_plane` picks the middle
//! Z of a multi-Z series.
//!
//! Behind the `write` feature, [`write::OmeTiffWriter`] is the reverse. It
//! authors a tiled, pyramidal BigTIFF from any [`petunia_core::Scan`],
//! one top-level IFD per plane with the reduced levels as SubIFDs, so the file
//! petunia writes is the file this reader parses.
//!
//! Reads return raw device RGB. A series's embedded ICC profile (TIFF tag
//! 34675), when present, is available via `Image::icc_profile` for
//! opt-in sRGB conversion behind the facade `icc` feature.
//!
//! [`is_ome_tiff`] tells an OME-TIFF by what it holds, for a file whose name
//! does not say. [`Scan::from_parsed`] opens one over the directories that test
//! was given, and [`Scan::mismatch`] says when the metadata is not that of the
//! file's own pages.
//!
//! # Limitations
//!
//! - A scan opened from a [`petunia_core::Source`] or a URL has no folder, so
//!   of a set it reads the planes in that one file.
//! - Roles come from the `<Image Name>`, since OME-XML has no role attribute:
//!   a series after the first named `label` / `macro` (or `overview`) /
//!   `thumbnail` is tagged with the matching `ImageRole`, and anything else
//!   stays a pyramid, including scenes, wells and unnamed series. Series 0 is
//!   always the pyramid, the largest non-reduced image of the file or set.
//! - A palette page reads as the indices it stores and a CMYK page as its
//!   four samples. Neither is converted to RGB.
//! - A page whose samples differ in width or format is refused, and so is a
//!   read of a tile the file omits.

pub mod error;
pub mod ome_xml;
mod planes;
mod roi;
pub mod scan;
/// The TIFF container parser and tag numbers, which are `petunia-tiff`'s.
pub use petunia_tiff::tiff;
/// The test that tells an OME-TIFF by what it holds.
pub use petunia_tiff::ome::is_ome_tiff;
#[cfg(feature = "write")]
pub mod write;

pub use scan::{Scan, Level, SeriesPyramid};

pub use petunia_core::{
    Array, Axes, AxisExtent, AxisRead, DimensionOrder, Error, ImageDesc, ImageRole, LevelInfo, Plane, Metadata, Region, Result, SampleType, Scan as CoreScan, Tiles, metadata,
};
