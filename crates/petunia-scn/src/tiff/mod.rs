// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The TIFF container parser used to walk an SCN file's IFDs.
//!
//! The parser is [`petunia_core::tiff`], re-exported here. It supports
//! classic TIFF and BigTIFF in either byte order. It lives in the core, which
//! has no codecs, so this crate stays self-contained while sharing it and
//! depends on no other reader.

pub use petunia_core::tiff::{ByteOrder, Entry, FieldType, Ifd, TiffKind, TiffReader};

pub mod tags;
