// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! TIFF tag numbers used while parsing generic tiled / pyramidal TIFF.
//!
//! The baseline numbers are [`petunia_core::tiff::tags`], re-exported here.
//! This module adds the compression codes and private tags that are not
//! baseline TIFF but that a generic TIFF holds.

pub use petunia_core::tiff::tags::*;

// --- Metadata ---
// ImageJ's private metadata: the byte count of each item, then the items,
// which hold per-channel colour tables and display ranges among others.
pub const IJ_METADATA_BYTE_COUNTS: u16 = 50838;
pub const IJ_METADATA: u16 = 50839;

// --- Compression sub-values (tag 259) ---
pub const COMP_JPEG_2000: u16 = 33003;
pub const COMP_JPEG_2000_RGB: u16 = 33005;
pub const COMP_JPEG_2000_STANDARD: u16 = 34712;
pub const COMP_WEBP: u16 = 50001;
