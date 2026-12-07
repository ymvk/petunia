// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Stateless image-codec primitives shared across the petunia readers.
//!
//! A library of leaf decoders rather than a dispatcher. Each reader keeps its
//! own compression-tag match, because the tag vocabulary is format-specific,
//! and calls the primitive it needs.
//!
//! Every primitive takes a borrowed `&[u8]` and returns an owned
//! [`petunia_core::Array`], or `Vec<u8>` for the byte-stream codecs. That keeps
//! a reader's zero-copy path intact, since the input stays a view into the
//! mapping and only the decoded output is owned.
//!
//! Codecs sit behind per-codec Cargo features, so a reader pulls only what it
//! decodes.

#[cfg(feature = "packbits")]
pub mod packbits;

#[cfg(feature = "predictor")]
pub mod predictor;

#[cfg(feature = "lzw")]
pub mod lzw;

#[cfg(feature = "deflate")]
pub mod deflate;

#[cfg(feature = "jpeg")]
pub mod jpeg;

#[cfg(feature = "jpeg2000")]
pub mod jpeg2000;

#[cfg(feature = "png")]
pub mod png;

#[cfg(feature = "webp")]
pub mod webp;
