// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Self-contained reader for generic tiled / pyramidal TIFF and BigTIFF
//! whole-slide histology images.
//!
//! # Format
//!
//! Plain TIFF, classic or BigTIFF and either byte order, with no vendor or
//! OME-XML metadata dialect. This is the fallback for slide data that ships as
//! ordinary tiled or pyramidal TIFF, and the base the vendor TIFF dialects
//! build on.
//!
//! Tiles and strips decode from uncompressed, LZW, Deflate, PackBits, JPEG
//! including the abbreviated `JPEGTables` prefix, JPEG 2000, and WebP, in
//! chunky or planar layout, with the horizontal and floating-point predictors
//! undone. Every
//! sample type is supported, since generic TIFF is the arbitrary-pixel tier.
//!
//! # API
//!
//! [`Scan::open`] parses the TIFF once and returns a [`petunia_core::Scan`].
//! Pyramid levels are discovered from reduced-resolution sibling IFDs and from
//! SubIFDs; independent full-resolution pages surface as separate images,
//! except in an ImageJ hyperstack, whose pages are one image's planes. Each
//! [`petunia_core::Image`] exposes its levels and, when present, the base IFD's
//! embedded ICC profile.
//!
//! # Dimensional model
//!
//! Dialect-less TIFF has no standard way to express Z or T, so a [`Level`]'s
//! only non-spatial axis is C, taken from `SamplesPerPixel`. An ImageJ
//! hyperstack names its channels, focal planes and timepoints in its first
//! `ImageDescription`, and reads with C, Z and T axes, its pixel size in the
//! unit the description names, its focal step as `petunia.mpp_z`, and each
//! channel's colour and display range. Other
//! multidimensional data belongs to OME-TIFF, which declares C, Z and T in
//! OME-XML, and is read by `petunia-ome-tiff`.
//!
//! # Limitations
//!
//! - A palette page reads as RGB when its indices are 8 or 16 bits. In an
//!   ImageJ file, a page whose colour map ramps straight from black to one
//!   colour is a grey image shown in that colour, and reads as its samples.
//! - Only RGB, and YCbCr that an image codec converts, reads as colour. CMYK,
//!   CIELab and other samples read as the channels the file stores.
//! - A JPEG 2000 tile reads as the components its codestream holds, with no
//!   colour transform applied from the compression code.
//! - OME-XML is passed over, whatever the file is called, so each page reads as
//!   an image without a name or a channel name. [`ome::is_ome_tiff`] tells such
//!   a file, which `petunia-ome-tiff` reads with its metadata.
//! - Outside an ImageJ hyperstack, nothing maps pages onto Z, C or T, so pages
//!   become separate images.
//! - An ImageJ stack whose page count disagrees with its description reads as
//!   separate pages, with a note saying so.

pub mod decode;
mod imagej;
pub mod layout;
pub mod ome;
pub mod pages;
pub mod photometric;
pub mod predictor;
pub mod pyramid;
pub mod scan;
pub mod tiff;
#[cfg(feature = "write")]
pub mod write;

pub use scan::{mpp_from_resolution, Level, Scan, TiffPyramid};

// Re-exported for dialect crates (petunia-philips, and later Ventana/Trestle)
// that reuse the decode engine on top of a vendor metadata layer.
pub use decode::{stack_jobs, stitch, InnerLevel, TilePlane, Unit};
pub use pages::{read_pages, read_pages_into};
pub use pyramid::unpadded_extent;
pub use tiff::{Entry, Ifd, TiffReader};

// The byte-range layer every reader sits on now lives in petunia-core; the
// dialects reach it through this crate so they need only one import.
pub use petunia_core::{
    Array, MmapSource, Region, Scan as CoreScan, Source,
};
pub use petunia_core::source::open_file;

pub use petunia_core::{
    Axes, AxisExtent, AxisRead, ChannelStorage, Error, ImageDesc, ImageRole, LevelInfo, Photometric, Plane, Metadata, Result, SampleType, Tiles, metadata,
};
