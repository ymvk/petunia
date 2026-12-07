// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The restart intervals of a tile JPEG, for decoding a sub-rectangle of it.
//!
//! Given the offset of every RST marker in a tile's entropy stream, the byte
//! run between two adjacent markers is an independently decodable interval,
//! `restart_interval * mcu_w` pixels wide and `mcu_h` tall, and so is the run
//! between the start of entropy and the first marker. With the first entropy
//! byte of every interval, a decode of a rectangle reads only the MCU rows it
//! touches and, within them, only the intervals it overlaps, straight from
//! the tile's bytes.
//!
//! The marker table is discovered by [`crate::restart::find_markers`] rather
//! than read from a tag.

use petunia_codec::jpeg::partial::JpegInfo;

/// The restart intervals per MCU row of a tile, when the tile can be
/// partial-decoded at all.
///
/// `None` when it has no restart interval or the marker table does not match
/// the chunk grid. Every such case depends on the tile alone, never on the
/// rectangle read, so a caller can decide per tile how to split a read.
pub fn chunk_row(info: &JpegInfo, markers: &[usize]) -> Option<u32> {
    if info.restart_interval == 0 || info.mcu_rows() == 0 {
        return None;
    }
    // VMS tile JPEGs always carry a DRI, and the SOF width is
    // always > 0 (unlike NDPI's 0-width chunked-strip convention),
    // so restarts_per_row gives the canonical answer whenever the
    // interval divides a row of MCUs, which a decode by interval
    // needs.
    let rpr = info.restarts_per_row().filter(|&v| v > 0)?;
    let expected_total_chunks = (rpr as usize) * (info.mcu_rows() as usize);
    // We expect (chunks - 1) RST markers in the stream: each
    // marker separates two adjacent chunks. Some encoders emit a
    // trailing RST too, in which case we end up with `chunks`
    // markers; tolerate that. Any other count means the shape
    // doesn't match our model, so bail to full-tile decode rather
    // than slicing the wrong byte ranges.
    (markers.len() + 1 == expected_total_chunks || markers.len() == expected_total_chunks).then_some(rpr)
}

/// The offset of every restart interval's first entropy-coded byte, in frame
/// order, from a tile's marker table, when the markers match the chunk grid
/// ([`chunk_row`]).
///
/// The first interval starts at the first entropy byte and each later one
/// just after the RST marker before it. A trailing RST after the last
/// interval is ignored.
pub fn restart_starts(info: &JpegInfo, markers: &[usize]) -> Option<Vec<u64>> {
    let rpr = chunk_row(info, markers)?;
    let n = rpr as usize * info.mcu_rows() as usize;
    let mut starts = Vec::with_capacity(n);
    starts.push(info.entropy_offset as u64);
    starts.extend(markers[..n - 1].iter().map(|&m| m as u64 + 2));
    Some(starts)
}
