// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Self-contained reader for Hamamatsu VMS (Virtual Microscope Specimen)
//! whole-slide images.
//!
//! # Format
//!
//! A VMS slide is a folder described by one `.vms` text manifest, a Windows
//! INI file with a `[Virtual Microscope Specimen]` section. The manifest names
//! four things.
//!
//! - A `NoJpegColumns` by `NoJpegRows` grid of JPEG files holding the
//!   base-resolution image, each up to JPEG's 65535-pixel limit.
//! - One `MapFile`, a single JPEG holding a lower-resolution overview level.
//! - One `MacroImage`, a small JPEG holding the label or macro view.
//! - Optionally an `OptimisationFile` of MCU-row offsets, a hint the reader
//!   checks against the JPEG before it uses one.
//!
//! Each is looked for in the manifest's folder and the folders within it, by
//! its last part when the manifest gives the path it had on another computer.
//!
//! Base-level region reads never materialise a whole tile. A tile's restart
//! intervals, found a row of MCUs at a time as reads reach them, let a read
//! decode only the MCU rows it touches and, within them, only the intervals it
//! overlaps. A row is found by scanning it from where it starts, which the
//! optimisation file says, or the end of the row above.
//!
//! # API
//!
//! [`Scan::open`] takes the `.vms` manifest path and returns a
//! [`petunia_core::Scan`] with a two-level main pyramid, the tile grid and the
//! `MapFile` overview, plus the macro as a role-tagged [`ImageRole::Macro`]
//! image. Pixels are interleaved 8-bit RGB. The base tile JPEG's APP2 ICC
//! profile, when present, is the handle's `icc_profile`. Pixel size and
//! objective power come from the manifest, and every manifest key is mirrored
//! as a `hamamatsu.<Key>` property.
//!
//! # Limitations
//!
//! Single focal plane only, and the uncompressed `.vmu` sibling format is out
//! of scope. Output is 8-bit RGB, and only the two on-disk levels are exposed;
//! no intermediate levels are synthesised.

pub mod decode;
pub mod error;
pub mod grid;
mod index;
pub mod level;
pub mod manifest;
pub mod partial;
pub mod restart;
pub mod scan;

pub use error::{Error, Result};
pub use grid::{Tile, TileGrid};
pub use petunia_codec::jpeg::partial::{Component, JpegInfo};
pub use level::{decode_macro, BaseLevel, MapLevel};
pub use manifest::{parse_manifest, parse_manifest_file, Manifest};
pub use scan::Scan;

pub use petunia_core::{
    Array, Axes, AxisExtent, AxisRead, ImageDesc, ImageRole, LevelInfo, Plane, Metadata, Region, SampleType, Scan as CoreScan, Tiles, metadata,
};
