// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The TIFF container parser used to walk an SVS file's IFDs.
//!
//! The parser is [`petunia_core::tiff`], re-exported here. It supports both
//! classic TIFF (32-bit offsets, magic `42`) and BigTIFF (64-bit offsets,
//! magic `43`) in either byte order, and it writes and edits nothing. It
//! lives in the core, which has no codecs, so this crate shares it without
//! depending on another reader.
//!
//! The public surface is low-level because the only expected consumer is
//! `crate::scan`. The types are exposed so a caller can inspect IFDs directly
//! for vendor-specific tags that [`crate::Scan`] does not lift into
//! [`petunia_core::Metadata`].

pub use petunia_core::tiff::{ByteOrder, Entry, FieldType, Ifd, TiffKind, TiffReader};

pub mod tags;
