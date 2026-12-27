// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Self-contained reader for Zeiss CZI whole-slide and multi-dimensional
//! microscopy images.
//!
//! CZI is a segmented container rather than a TIFF, holding a metadata XML
//! block plus a directory of subblocks, each carrying `X/Y/Z/C/T/S/M`, a pixel
//! type and compression. This reader targets the full model, covering both
//! multi-dimensional fluorescence stacks and histology slides, mapping scenes
//! to images, mosaic tiles to a stitched plane, and Z, C and T to axes.
//!
//! [`petunia_core::Scan::annotations`] reads the graphics of the metadata's
//! layers, each over the scene it is drawn in. Text laid over the picture, such
//! as a scale bar, is left out, and a graphic the file turns is read as it was
//! before turning, with a note.

mod annotations;
pub mod decode;
pub mod meta;
pub mod scan;
pub mod segment;

pub use decode::{Compression, PixelType};
pub use scan::{Scan, Scene};
pub use segment::{Czi, DimEntry, DirEntry};

pub use petunia_core::{
    Array, Axes, AxisExtent, ChannelStorage, Error, ImageDesc, ImageRole, LevelInfo, Photometric, Plane, Metadata, Region, Result, SampleType, Scan as CoreScan, metadata,
};
