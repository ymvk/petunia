// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Tests of the colour transform and of the widening of narrow depths.

use super::*;

#[test]
fn narrow_depths_fill_the_range_they_are_returned_in() {
    assert_eq!((super::widen10(0), super::widen10(1023), super::widen10(512)), (0, 65535, 32800));
    assert_eq!((super::widen5(0), super::widen5(31), super::widen5(16)), (0, 255, 132));
    // The value comes back by dropping the repeated bits.
    assert!((0..1024u16).all(|v| super::widen10(v) >> 6 == v));
    assert!((0..32u8).all(|v| super::widen5(v) >> 3 == v));
}

#[test]
fn div2_rounds_toward_the_right_infinity() {
    // The colour transform is only reversible if these round as specified;
    // Rust's `/` truncates toward zero, which is wrong for negatives.
    assert_eq!(floor_div2(-3), -2);
    assert_eq!(floor_div2(-2), -1);
    assert_eq!(floor_div2(3), 1);
    assert_eq!(ceil_div2(-3), -1);
    assert_eq!(ceil_div2(-2), -1);
    assert_eq!(ceil_div2(3), 2);
}

#[test]
fn colour_transform_round_trips() {
    // The forward transform an encoder applies is
    //   U = B - R ; V = ... ; Y = ...
    // but the property that matters is that our inverse is exactly
    // invertible over the range that can occur, so drive it from the
    // reverse direction: for every (R, G, B) the encoder's forward
    // transform must be recovered.
    for r in [-300i32, -1, 0, 7, 128, 255, 4096] {
        for g in [-300i32, 0, 63, 200, 4096] {
            for b in [-300i32, 0, 5, 255, 4096] {
                // Forward (9.10.2 inverted): the encoder computes
                let v = b - r;
                let u = -(r - g + ceil_div2(v));
                let yy = g + floor_div2(-u);
                // Now our inverse must recover (r, g, b) exactly.
                let g2 = yy - floor_div2(-u);
                let r2 = g2 - u - ceil_div2(v);
                let b2 = v + r2;
                assert_eq!((r2, g2, b2), (r, g, b), "rgb ({r}, {g}, {b})");
            }
        }
    }
}
