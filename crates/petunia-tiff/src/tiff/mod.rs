// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The TIFF container parser for generic tiled / pyramidal TIFF.
//!
//! The parser is [`petunia_core::tiff`], re-exported here. It handles both
//! classic TIFF (32-bit offsets, magic `42`) and BigTIFF (64-bit offsets,
//! magic `43`) in either byte order, since generic TIFF exports from
//! image-processing tools and scanner "TIFF" dumps cover all four combinations.
//!
//! There is one parser in the workspace, and it lives in the core. The
//! readers stay self-contained that way, because the core has no codecs and
//! every reader already depends on it, so no reader has to depend on this
//! crate and its codecs to parse a directory. Only the vendor tag
//! vocabularies stay separate, in each reader's own [`tags`] module.

pub use petunia_core::tiff::{ByteOrder, Entry, FieldType, Ifd, TiffKind, TiffReader};

pub mod tags;
