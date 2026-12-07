// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Re-export the workspace error type. petunia-mrxs uses
//! `petunia_core::Error` so callers can pattern-match on the same
//! variants whether they're holding an SVS, NDPI, OME-TIFF,
//! OME-Zarr, DICOM, VMS, SCN, or MIRAX slide.

pub use petunia_core::{Error, Result};
