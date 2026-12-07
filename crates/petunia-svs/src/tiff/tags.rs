// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! TIFF tag numbers used while parsing SVS files, plus the compression and
//! photometric sub-values the reader recognises.
//!
//! The baseline numbers are [`petunia_core::tiff::tags`], re-exported here.
//! This module adds the JPEG 2000 compression codes an SVS file uses.
//!
//! Three of the baseline tags carry something specific in an SVS file.
//!
//! - `IMAGE_DESCRIPTION` is where Aperio stores slide metadata, as
//!   `|`-delimited key/value pairs.
//! - `INTER_COLOR_PROFILE` is the slide's ICC profile, on the base IFD.
//! - `COMP_LZW` is seen on Aperio label images, and `COMP_JPEG` is the Aperio
//!   tile codec.

pub use petunia_core::tiff::tags::*;

// --- Compression sub-values (for tag 259) ---
/// Aperio YCbCr JPEG 2000, storing ICT-encoded 4:2:0 codestreams.
pub const COMP_APERIO_J2K_YCBCR: u16 = 33003;
/// Aperio RGB JPEG 2000, storing RGB codestreams with no colour transform.
pub const COMP_APERIO_J2K_RGB: u16 = 33005;
/// Standard TIFF JPEG 2000.
pub const COMP_TIFF_J2K: u16 = 34712;
