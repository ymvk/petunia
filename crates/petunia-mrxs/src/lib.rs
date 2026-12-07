// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Self-contained reader for 3DHistech MIRAX (`.mrxs`) whole-slide images.
//!
//! # Format
//!
//! A MIRAX slide is a `.mrxs` text stub plus a sibling `<basename>/` folder
//! holding `Slidedat.ini`, a Windows INI manifest; `Index.dat`, the binary tile
//! index as page-linked lists of hierarchical and non-hierarchical records; and
//! one or more `Data*.dat` files carrying the encoded tile blobs.
//!
//! Tiles are camera sub-tiles positioned by a per-camera-frame slide-position
//! buffer, stored raw on older versions and DEFLATE-compressed on newer ones.
//! Adjacent camera frames overlap by `OVERLAP_X` and `OVERLAP_Y`, and are
//! composited with a painter's stitch on read.
//!
//! # API
//!
//! [`Scan::open`] takes the `.mrxs` stub and returns a [`petunia_core::Scan`]
//! with one main pyramid plus role-tagged label, macro and thumbnail images.
//! Output is 8-bit and three-channel. MIRAX has no Z or T axis, so both are
//! absent and the three samples are the C axis. The image handle's
//! `icc_profile` returns the raw device profile from the base tiles' APP2
//! segment when present.
//!
//! # Acquisition mode
//!
//! What those three samples mean depends on how the slide was scanned, and the
//! manifest says which through `SLIDE_TYPE` and the slide-filter-level
//! hierarchy, resolved by name because MIRAX identifies its hierarchies by name
//! rather than index.
//!
//! A brightfield slide's samples are red, green and blue, and come back as
//! `Photometric::Rgb`. A fluorescence slide's are one fluorophore each, packed
//! by `STORING_CHANNEL_NUMBER`, and come back as `Photometric::Multichannel`
//! with the mode, channel names, display colours and exposure times in the
//! property bag. The pixels are identical either way; the label is what tells a
//! consumer whether to offer per-channel controls.
//!
//! # Limitations
//!
//! A fluorescence slide with more filters than stored samples is not handled,
//! since those cannot pack into three; such a slide reports whatever the three
//! stored samples are. Exposure times differ per filter and are surfaced but
//! not normalised, so the samples are not directly comparable. Only
//! `CameraImageDivisionsPerSide = 4` is exercised.

pub mod codec;
pub mod data_files;
pub mod error;
pub mod index;
pub mod level;
pub mod manifest;
pub mod positions;
pub mod pyramid;
pub mod scan;

pub use codec::{decode_tile, TileCodec};
pub use data_files::{DataFile, DataFiles};
pub use error::{Error, Result};
pub use index::{parse as parse_index, HierEntry, HierRecord, IndexData, NonhierEntry, NonhierRecord};
pub use level::MrxsLevel;
pub use manifest::{
    parse as parse_manifest, parse_file as parse_manifest_file, General, HierLayer, HierValue,
    Hierarchical, LayerLevel, Manifest,
};
pub use positions::{open as open_positions, Position, PositionBuffer};
pub use pyramid::{Pyramid, PyramidLevel};
pub use scan::Scan;

pub use petunia_core::{
    Array, Axes, AxisExtent, AxisRead, ImageDesc, ImageRole, LevelInfo, Plane, Metadata, Region, SampleType, Scan as CoreScan, Tiles, metadata,
};
