// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Tests of the level step and of the upsampling.

use super::*;

#[test]
fn nearest_addressing_matches_the_division() {
    for (cw, ch, w, h) in [(4u32, 3u32, 7usize, 5usize), (1, 1, 3, 3), (8, 8, 8, 8), (5, 2, 10, 4), (0, 4, 4, 4)] {
        let map = Nearest::new(cw, ch, w, h);
        let samples: Vec<i32> = (0..(cw * ch) as i32).collect();
        for y in 0..h {
            for x in 0..w {
                let want = (cw > 0 && ch > 0).then(|| {
                    let (cw, ch) = (cw as usize, ch as usize);
                    samples[(y * ch / h).min(ch - 1) * cw + (x * cw / w).min(cw - 1)]
                });
                let got = map.row(&samples, y).and_then(|r| map.cols.get(x).map(|&c| r[c]));
                assert_eq!(got, want);
            }
        }
    }
}

#[test]
fn upsampled_rows_match_pixel_by_pixel() {
    let comp = |cw: u32, ch: u32| ImageComponent {
        bit_depth: 8,
        is_signed: false,
        samples: (0..(cw * ch) as i32).map(|v| v * 7 - 40).collect(),
        width: cw,
        height: ch,
    };
    let (w, h) = (9usize, 6usize);
    let comps = [comp(9, 6), comp(5, 3), comp(0, 6), comp(4, 6)];
    let maps: Vec<Nearest> = comps.iter().map(|c| Nearest::new(c.width, c.height, w, h)).collect();
    let mut got = vec![0u8; w * h * comps.len()];
    upsample_rows(&comps, &maps, w, h, &mut got, |c, s, px| px[c] = s.clamp(0, 255) as u8);
    let mut want = Vec::new();
    for y in 0..h {
        for x in 0..w {
            for (c, map) in comps.iter().zip(&maps) {
                let s = map.row(&c.samples, y).and_then(|r| map.cols.get(x).map(|&i| r[i]));
                want.push(s.map_or(0, |s| s.clamp(0, 255) as u8));
            }
        }
    }
    assert_eq!(got, want);
}

#[test]
fn the_level_step_holds_at_the_ends_of_32_bits() {
    let samples = [i32::MIN, i32::MIN + 1, -70_000, -129, -1, 0, 1, 127, 128, 70_000, i32::MAX - 1, i32::MAX];
    for bit_depth in 1..=31u8 {
        for is_signed in [false, true] {
            let c = ImageComponent { bit_depth, is_signed, samples: vec![], width: 0, height: 0 };
            let half = 1i64 << (bit_depth - 1);
            let (rise, lo, hi) = if is_signed { (0, -half, half - 1) } else { (half, 0, 2 * half - 1) };
            for s in samples {
                let want = (i64::from(s) + rise).clamp(lo, hi);
                assert_eq!(i64::from(Level::of(&c).apply(s)), want, "{s} at {bit_depth} bits, signed {is_signed}");
                let byte = Level::of(&c).to_byte().apply(s);
                assert_eq!(i64::from(byte), want.clamp(0, 255), "{s} at {bit_depth} bits, signed {is_signed}");
                if bit_depth == 16 && !is_signed {
                    assert_eq!(i64::from(centred16(s)), want, "{s}");
                }
            }
        }
    }
}
