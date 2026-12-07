// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! TIFF Predictor (tag 317) undo passes.
//!
//! A predictor is a reversible pre-filter an encoder applies before the
//! byte-stream codec so the residuals compress better. Two forms exist, and
//! both undo per pixel row.
//!
//! - Horizontal, predictor 2: each integer sample was stored as its difference
//!   from the same channel's previous pixel, so undoing it is a running sum
//!   left to right, per channel. It operates in the file's byte order, leaving
//!   the buffer file-endian for the caller's swab afterwards.
//! - Floating-point, predictor 3: the encoder de-interleaves each sample's
//!   bytes into most-significant-first byte planes, then differences them
//!   byte-wise across the row. Undoing it accumulates the bytes and
//!   re-interleaves the planes into host byte order, so the caller must not
//!   swab afterwards.
//!
//! Both follow the TIFF 6.0 specification and Technical Note 3. The passes
//! live in `petunia_codec::predictor`. This module maps the tag and adapts the
//! byte order.

use petunia_core::{Error, Result, SampleType};

use crate::tiff::ByteOrder;

/// TIFF Predictor tag (317) value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Predictor {
    None,
    Horizontal,
    FloatingPoint,
}

impl Predictor {
    pub(crate) fn from_tag(v: u32) -> Result<Self> {
        match v {
            crate::tiff::tags::PRED_NONE => Ok(Predictor::None),
            crate::tiff::tags::PRED_HORIZONTAL => Ok(Predictor::Horizontal),
            crate::tiff::tags::PRED_FLOAT => Ok(Predictor::FloatingPoint),
            other => Err(Error::UnsupportedFormat(format!(
                "TIFF Predictor={other} not supported (expected 1, 2, or 3)"
            ))),
        }
    }
}

/// Undo the horizontal differencing predictor (tag 317 = 2) in place, in the
/// file's byte `order`. See [`petunia_codec::predictor::undo_horizontal`].
pub fn undo_horizontal(
    buf: &mut [u8],
    cols: u32,
    rows: u32,
    spp: u8,
    sample_type: SampleType,
    order: ByteOrder,
) -> Result<()> {
    petunia_codec::predictor::undo_horizontal(buf, cols, rows, spp, sample_type, order == ByteOrder::Big)
}

/// [`undo_horizontal`], writing host byte order so the tile needs no swab
/// afterwards. See [`petunia_codec::predictor::undo_horizontal_to_host`].
pub(crate) fn undo_horizontal_to_host(
    buf: &mut [u8],
    cols: u32,
    rows: u32,
    spp: u8,
    sample_type: SampleType,
    order: ByteOrder,
) -> Result<()> {
    petunia_codec::predictor::undo_horizontal_to_host(buf, cols, rows, spp, sample_type, order == ByteOrder::Big)
}

/// Undo the floating-point predictor (tag 317 = 3) in place, emitting host
/// byte order. See [`petunia_codec::predictor::undo_float`].
pub(crate) fn undo_float(buf: &mut [u8], cols: u32, rows: u32, spp: u8, w: usize) -> Result<()> {
    petunia_codec::predictor::undo_float(buf, cols, rows, spp, w)
}
