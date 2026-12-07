// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! JPEG decode helpers used by the map level, the macro associated
//! image, and the partial-decode path. Output is always
//! `(SampleType::U8, n_channels=3)` so the rest of the workspace
//! sees a uniform RGB buffer regardless of the underlying JPEG
//! photometric.

use petunia_core::schedule::DstRows;
use petunia_core::{Array, LevelRect};

use crate::error::{Error, Result};

/// Hard-cap the JPEG dimensions the decoder will accept.
///
/// VMS tile JPEGs are right at the format limit (65535x65535); the MAP/MACRO
/// JPEGs are smaller. Cap a hair above the spec limit so a malformed SOF (e.g.
/// width = 0xFFFF + 1) is rejected.
const JPEG_DIM_LIMIT: usize = 65_536;

/// Decode a whole JPEG buffer to an `(U8, 3)` RGB [`Array`].
///
/// Used for the map level and the macro associated image.
///
/// The base level uses the same primitive but feeds it a synthetic rebuilt-JPEG
/// covering only the requested MCU rows / chunks.
pub fn decode_rgb(bytes: &[u8]) -> Result<Array> {
    petunia_codec::jpeg::Jpeg::new(bytes, petunia_codec::jpeg::Channels::Rgb, JPEG_DIM_LIMIT).decode()
}

/// [`decode_rgb`] reduced `2^shift` times in each direction, for an overview.
pub fn decode_rgb_reduced(bytes: &[u8], shift: u32) -> Result<Array> {
    petunia_codec::jpeg::Jpeg::new(bytes, petunia_codec::jpeg::Channels::Rgb, JPEG_DIM_LIMIT).reduced(shift).decode()
}

/// Extract the embedded ICC color profile from a JPEG's APP2 `ICC_PROFILE`
/// segments, if present.
///
/// VMS has no container-level ICC tag; any profile lives inside the base tile
/// JPEG, reassembled from its (possibly chunked) APP2 markers.
///
/// This reads the header only, decodes no pixels, and is therefore cheap. It
/// never fails, because a header error, a missing profile and a malformed or
/// chunked ICC segment all collapse to `None`, so a caller can use it during
/// `open` without risking a hard error.
pub fn extract_icc(bytes: &[u8]) -> Option<Vec<u8>> {
    petunia_codec::jpeg::icc_profile(bytes)
}

/// [`decode_rgb_rect`] through restart intervals whose starts `starts` gives.
pub(crate) fn decode_rgb_rect_in(bytes: &[u8], starts: &dyn petunia_codec::jpeg::Segments, shift: u32, at: LevelRect, dst: &mut DstRows) -> Result<()> {
    let rgb = petunia_codec::jpeg::Channels::Rgb;
    let (w, h) = petunia_codec::jpeg::Jpeg::new(bytes, rgb, JPEG_DIM_LIMIT).segments(starts, None).reduced(shift).decode_rect(at, dst)?;
    if w < at.x1 || h < at.y1 {
        return Err(Error::InvalidFormat(format!(
            "VMS decode of {w}x{h} does not cover x1={} y1={}",
            at.x1, at.y1
        )));
    }
    Ok(())
}

/// Decode rectangle `at` of a tile JPEG, reduced `2^shift` times (0 for its
/// own size), straight into `dst` as RGB, decoding no MCU row below it and
/// transforming only the blocks it covers.
///
/// With `starts`, the offset of every restart interval's first entropy-coded
/// byte, it reads only the MCU rows `at` touches and only the intervals it
/// overlaps within them. Without, it walks the tile from its first MCU row.
pub fn decode_rgb_rect(bytes: &[u8], starts: Option<&[u64]>, shift: u32, at: LevelRect, dst: &mut DstRows) -> Result<()> {
    let rgb = petunia_codec::jpeg::Channels::Rgb;
    let tile = petunia_codec::jpeg::Jpeg::new(bytes, rgb, JPEG_DIM_LIMIT).reduced(shift);
    let (w, h) = match starts {
        Some(starts) => tile.segments(&starts, None).decode_rect(at, dst)?,
        None => tile.decode_rect(at, dst)?,
    };
    if w < at.x1 || h < at.y1 {
        return Err(Error::InvalidFormat(format!(
            "VMS decode of {w}x{h} does not cover x1={} y1={}",
            at.x1, at.y1
        )));
    }
    Ok(())
}
