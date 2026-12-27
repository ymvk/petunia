// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A lossy image's alpha plane: the `ALPH` chunk.
//!
//! One header byte gives the compression (raw bytes, or a headerless
//! lossless stream whose green channel holds the plane) and a prediction
//! filter (none, horizontal, vertical, gradient) to undo afterwards. The
//! plane goes straight into the alpha bytes of an RGBA output.

use crate::Out;
use crate::error::{Error, Result};

/// Decode the chunk `data` of a `w` by `h` image into the fourth byte of each
/// pixel of `rgba`.
pub(crate) fn decode(data: &[u8], w: usize, h: usize, rgba: &mut [u8]) -> Result<()> {
    let plane = plane(data, w, h)?;
    for (px, &a) in rgba.as_chunks_mut::<4>().0.iter_mut().zip(&plane) {
        px[3] = a;
    }
    Ok(())
}

/// Decode the chunk `data` of a `w` by `h` image into a plane of its own.
pub(crate) fn plane(data: &[u8], w: usize, h: usize) -> Result<Vec<u8>> {
    let Some((&head, body)) = data.split_first().filter(|(_, b)| !b.is_empty()) else {
        return Err(Error::Truncated("ALPH chunk"));
    };
    // Two bits each: compression, filter, preprocessing, and two reserved.
    let (compression, filter, preprocessing, reserved) = (head & 3, (head >> 2) & 3, (head >> 4) & 3, head >> 6);
    let lossless = match (compression, preprocessing, reserved) {
        (0, 0 | 1, 0) => false,
        (1, 0 | 1, 0) => true,
        _ => return Err(Error::Invalid("ALPH header")),
    };
    let mut plane = if lossless {
        let mut plane = vec![0u8; w * h];
        crate::decode_lossless_headerless(body, w, h, Out::Green(&mut plane))?;
        plane
    } else {
        // Taken before room is made for it: the size is the header's word.
        body.get(..w * h).ok_or(Error::Truncated("ALPH chunk"))?.to_vec()
    };
    unfilter(filter, &mut plane, w);
    Ok(plane)
}

/// Undo a prediction filter in place, row by row. The first row predicts
/// from the left, its first pixel from zero; the first pixel of a later row
/// predicts from the one above.
fn unfilter(filter: u8, plane: &mut [u8], w: usize) {
    if filter == 0 || w == 0 {
        return;
    }
    let mut rows = plane.chunks_exact_mut(w);
    let Some(first) = rows.next() else { return };
    let mut left = 0u8;
    for p in first.iter_mut() {
        *p = p.wrapping_add(left);
        left = *p;
    }
    let mut prev: &[u8] = first;
    for row in rows {
        match filter {
            1 => {
                let mut left = prev[0];
                for p in row.iter_mut() {
                    *p = p.wrapping_add(left);
                    left = *p;
                }
            }
            2 => {
                for (p, &up) in row.iter_mut().zip(prev) {
                    *p = p.wrapping_add(up);
                }
            }
            _ => {
                // After the first pixel: clamp(A + B - C) of the pixel to
                // the left (A), the one above (B) and the one above-left (C).
                row[0] = row[0].wrapping_add(prev[0]);
                for x in 1..row.len() {
                    let (a, b, c) = (i32::from(row[x - 1]), i32::from(prev[x]), i32::from(prev[x - 1]));
                    row[x] = row[x].wrapping_add((a + b - c).clamp(0, 255) as u8);
                }
            }
        }
        prev = row;
    }
}
