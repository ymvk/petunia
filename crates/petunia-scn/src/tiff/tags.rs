// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! TIFF tag numbers and sub-values used while parsing SCN files.
//!
//! The baseline numbers are [`petunia_core::tiff::tags`], re-exported here.
//! An SCN file has no private tags, so this module adds only its own names
//! for the resolution units.
//!
//! Three of the baseline tags carry something specific in an SCN file.
//!
//! - `IMAGE_DESCRIPTION` is where Leica stores the SCN XML descriptor, in the
//!   first IFD.
//! - `INTER_COLOR_PROFILE`, when present, is on the base full-resolution IFD
//!   of a main-image ROI.
//! - `JPEG_TABLES` is used by no Leica fixture in the tree, since each tile
//!   is a self-contained JPEG, but the dispatch is wired up for one that
//!   does.

pub use petunia_core::tiff::tags::*;

// --- ResolutionUnit sub-values (for tag 296) ---
pub const RESUNIT_NONE: u16 = UNIT_NONE;
pub const RESUNIT_INCH: u16 = UNIT_INCH;
pub const RESUNIT_CM: u16 = UNIT_CM;
