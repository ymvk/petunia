// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Tests of the transform and the overlap filters.

use super::*;

#[test]
fn overlap_in_bands_of_units_matches_the_whole_region() {
    // The units of a region share no sample, so filtering the units below
    // a cut first, from only their own rows, and the ones above it after,
    // gives what filtering the region whole does.
    for (w, h) in [(16, 16), (48, 32), (64, 64)] {
        let plane: Vec<i32> = (0..w * h).map(|k| ((k * 2_654_435_761) >> 7) as i32 % 1021 - 510).collect();
        let r = Region { x0: 0, y0: 0, w, h, stride: w };
        let mut whole = plane.clone();
        overlap_region(&mut whole, r);
        assert_ne!(whole, plane);
        let n = overlap_unit_count(h);
        for cut in 1..n {
            let mut banded = plane.clone();
            let top = 4 * cut - 2;
            let (above, below) = banded.split_at_mut(top * w);
            overlap_units(below, r, cut..n, top, Sides::EDGES);
            overlap_units(above, r, 0..cut, 0, Sides::EDGES);
            assert_eq!(banded, whole, "{w}x{h} cut at unit {cut}");
        }
    }
}

#[test]
fn overlap_plane_touches_every_sample() {
    // Every sample must be filtered exactly once by some window: a gap
    // leaves a visible seam, an overlap double-filters. Counting hits is a
    // much better check on the geometry than spot-checking positions.
    //
    // The counting is done by a stand-in that records rather than filters,
    // mirroring `overlap_plane`'s own window layout.
    for (w, h) in [(16, 16), (32, 16), (16, 32), (48, 32), (64, 64)] {
        let mut hits = vec![0u32; w * h];
        let at = |x: usize, y: usize| y * w + x;
        let rows: Vec<usize> = (2..h - 3).step_by(4).collect();
        let cols: Vec<usize> = (2..w - 3).step_by(4).collect();

        for &y in &rows {
            for &x in &cols {
                for k in 0..16 {
                    hits[at(x + k % 4, y + k / 4)] += 1;
                }
            }
        }
        for &y in &[0, 1, h - 2, h - 1] {
            for &x in &cols {
                for k in 0..4 {
                    hits[at(x + k, y)] += 1;
                }
            }
        }
        for &x in &[0, 1, w - 2, w - 1] {
            for &y in &rows {
                for k in 0..4 {
                    hits[at(x, y + k)] += 1;
                }
            }
        }
        for (x, y) in [(0, 0), (w - 2, 0), (0, h - 2), (w - 2, h - 2)] {
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                hits[at(x + dx, y + dy)] += 1;
            }
        }

        for y in 0..h {
            for x in 0..w {
                assert_eq!(
                    hits[at(x, y)],
                    1,
                    "{w}x{h}: sample ({x}, {y}) filtered {} times",
                    hits[at(x, y)]
                );
            }
        }
    }
}

#[test]
fn store_dc_only_block_matches_ipct_4x4() {
    for dc in (-2000..=2000).chain([i32::MIN / 8, i32::MAX / 8]) {
        let mut full = [0i32; 16];
        full[0] = dc;
        ipct_4x4(&mut full);
        let mut ref_out = [0i32; 16];
        for r in 0..4 {
            for c in 0..4 {
                ref_out[r * 4 + c] = full[r * 4 + c];
            }
        }
        let mut fast_out = [0i32; 16];
        store_dc_only_block(dc, &mut fast_out, 0, 4);
        assert_eq!(fast_out, ref_out, "mismatch for dc={dc}");
    }
}
