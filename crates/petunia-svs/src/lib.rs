// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A self-contained reader for Aperio SVS whole-slide images.
//!
//! # Format
//!
//! SVS is a TIFF container, classic or BigTIFF, holding a multi-IFD tile
//! pyramid. Tiles are baseline JPEG (code 7), one of the Aperio JPEG 2000
//! variants (33003 with YCbCr and ICT, 33005 with RGB and no MCT), standard
//! TIFF J2K (34712), or uncompressed. The base IFD's `ImageDescription` carries
//! a key-value header holding the pixel size, magnification and comment, and
//! its embedded ICC profile sits in `InterColorProfile`. Baseline JPEG tiles
//! label their samples YCbCr but store RGB, and share one `JPEGTables` prefix.
//! Label, macro and thumbnail images are extra strip-based IFDs.
//!
//! # API
//!
//! [`Scan::open`] maps the file and returns a [`petunia_core::Scan`] whose
//! first image is the tile pyramid, followed by any role-tagged label, macro or
//! thumbnail. Everything goes through [`petunia_core::Source`], so
//! [`Scan::from_source`] opens the same slide over any other byte-range
//! provider with no change to the decode path.
//!
//! Read pixels with [`petunia_core::Image::read`] over a [`Region`], or walk
//! them over a [`Tiles`] grid. Reads are lock-free and return owned buffers
//! safe to send between threads. The base IFD's raw ICC profile is available
//! from the image handle.
//!
//! [`petunia_core::Scan::annotations`] reads the XML file of the slide's name
//! beside it, whose layers become groups ([`annotations`]). A slide opened from
//! a source has no such file until [`Scan::at_path`] says where it is.
//!
//! # Limitations
//!
//! SVS has no Z, C or T axes. Every image's [`Axes`] is all-absent, with the
//! three RGB samples on the C axis, and reads pass [`Plane::ZERO`]. Reads
//! return raw device RGB with no colour management; enable the core `icc`
//! feature to convert to sRGB in place. CMYK samples, and YCbCr ones without an
//! image codec, read as the channels the file stores.

pub mod annotations;
pub mod aperio;
pub mod error;
pub mod level;
pub mod scan;
pub mod tiff;

pub use level::Level;
pub use scan::Scan;

pub use petunia_core::{
    Array, Axes, AxisExtent, AxisRead, Error, ImageDesc, ImageRole, LevelInfo, Plane, Metadata, Region, Result, SampleType, Scan as CoreScan, Tiles, metadata,
};
