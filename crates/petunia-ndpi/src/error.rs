// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Re-exports of the shared error type.
//!
//! `petunia-ndpi` defines no `Error` of its own and borrows the one from
//! [`petunia_core`], so errors from different format crates compare equal and
//! trait objects like `&dyn std::error::Error` have a single canonical source
//! chain.

pub use petunia_core::{Error, Result};
