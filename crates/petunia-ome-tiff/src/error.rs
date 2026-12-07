// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Error type re-exports - `petunia-ome-tiff` doesn't define its own;
//! it shares the [`petunia_core::Error`] vocabulary.

pub use petunia_core::{Error, Result};
