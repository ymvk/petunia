// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Tests of the seams between tiles.

use super::*;
use crate::reconstruct::overlap_region;

#[test]
fn tiles_and_their_seams_filter_as_the_whole_plane() {
    // Each tile filtered with its shared sides open, and the seams from the rims after, against the plane filtered
    // whole: every sample shown, for tiles down to one macroblock and windows that cut into the outer ones.
    for (cols, rows) in [
        (vec![16, 48, 32], vec![32, 16, 16]),
        (vec![64], vec![16, 32]),
        (vec![16; 9], vec![48]),
        (vec![16], vec![16]),
    ] {
        let (w, h, nc) = (cols.iter().sum::<usize>(), rows.iter().sum::<usize>(), 3);
        let raw: Vec<i32> =
            (0..nc * w * h).map(|k| ((k as u64 * 2_654_435_761) >> 7) as i32 % 1021 - 510).collect();
        let mut whole = raw.clone();
        for plane in whole.chunks_exact_mut(w * h) {
            overlap_region(plane, Region { x0: 0, y0: 0, w, h, stride: w });
        }
        for (x0, y0, dw, dh) in [(0, 0, 0, 0), (3, 1, 7, 2), (0, 5, 5, 11)] {
            let g = Geometry { plane_w: w, plane_h: h, x0, y0, w: w - dw, h: h - dh, overlap: true };
            let mut got = vec![0i32; g.w * g.h * nc];
            let mut rims = Vec::new();
            let mut top = 0;
            for (r, &th) in rows.iter().enumerate() {
                let mut left = 0;
                for (c, &tw) in cols.iter().enumerate() {
                    let sides = Sides {
                        left: c == 0,
                        right: c + 1 == cols.len(),
                        top: r == 0,
                        bottom: r + 1 == rows.len(),
                    };
                    let mut rim = Rim::new(nc, tw, th, sides);
                    for i in 0..nc {
                        let tile: Vec<i32> =
                            (0..th).flat_map(|y| &raw[(i * h + top + y) * w + left..][..tw]).copied().collect();
                        for (k, rows) in tile.chunks(16 * tw).enumerate() {
                            rim.keep(i, 16 * k, rows);
                        }
                        let mut tile = tile;
                        let units = usize::from(!sides.top)..overlap_unit_count(th) - usize::from(!sides.bottom);
                        let from = if sides.top { 0 } else { 2 };
                        overlap_units(
                            &mut tile[from * tw..],
                            Region { x0: 0, y0: 0, w: tw, h: th, stride: tw },
                            units,
                            from,
                            sides,
                        );
                        for y in from..th - if sides.bottom { 0 } else { 2 } {
                            for x in if sides.left { 0 } else { 2 }..tw - if sides.right { 0 } else { 2 } {
                                let (px, py) = (left + x, top + y);
                                if (x0..x0 + g.w).contains(&px) && (y0..y0 + g.h).contains(&py) {
                                    got[((py - y0) * g.w + px - x0) * nc + i] = tile[y * tw + x];
                                }
                            }
                        }
                    }
                    rims.push(rim);
                    left += tw;
                }
                top += th;
            }
            let mut top = 0;
            for (r, &th) in rows.iter().enumerate() {
                let first = if r == 0 { 0 } else { top + 2 };
                let below = rims.get((r + 1) * cols.len()..(r + 2) * cols.len());
                let from = first.clamp(y0, y0 + g.h) - y0;
                let shown = got[from * g.w * nc..].chunks_exact_mut(g.w * nc);
                filter_seams(&rims[r * cols.len()..(r + 1) * cols.len()], below, g, first, nc, false, shown, |s| s);
                top += th;
            }
            let want: Vec<i32> = (0..g.h)
                .flat_map(|y| (0..g.w).flat_map(move |x| (0..nc).map(move |i| (i * h + y + y0) * w + x + x0)))
                .map(|k| whole[k])
                .collect();
            assert!(got == want, "tiles {cols:?} by {rows:?}, window {x0},{y0}");
        }
    }
}
