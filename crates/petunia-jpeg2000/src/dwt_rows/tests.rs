// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Tests of the rows against the plain transforms.

use super::*;
use crate::dwt::{Subbands, inverse_level_53};

/// The one-pass 16-bit row lifting makes what lifting the halves in place
/// and interleaving them makes, for every row length up to past two
/// chunks of sixteen pairs, both origin parities, and samples small and
/// wrapping alike; and measures the halves.
#[test]
fn a_row_lifted_in_one_pass_is_lifted_in_place() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for n in 1..=160 {
        for cas in 0..2 {
            for wide in [false, true] {
                for _ in 0..8 {
                    let nl = super::low_count(n, cas);
                    let mut sample = || {
                        let r = next() as i16;
                        if wide { r } else { r % 4096 }
                    };
                    let lo: Vec<i16> = (0..nl).map(|_| sample()).collect();
                    let hi: Vec<i16> = (0..n - nl).map(|_| sample()).collect();
                    let mut want = vec![0i16; n];
                    let (mut l, mut h) = (lo.clone(), hi.clone());
                    super::row_53_16(&mut l, &mut h, cas, &mut want);
                    let mut got = vec![0x5A5Ai16; n];
                    let peaks = super::lift_row_16(&lo, &hi, cas, &mut got);
                    assert_eq!(got, want, "n {n} cas {cas}");
                    assert_eq!(peaks, (super::max_abs(&lo), super::max_abs(&hi)), "n {n} cas {cas}");
                    // In 32 bits, against the in-place lifting, the samples
                    // spread over 28 bits, and over all 32, where the sums
                    // of a damaged stream's wrap.
                    let up = if wide { 16 } else { 12 };
                    let spread = |v: &i16| i32::from(*v) << up | (i32::from(*v) & 0xFFF);
                    let (lo, hi): (Vec<i32>, Vec<i32>) =
                        (lo.iter().map(spread).collect(), hi.iter().map(spread).collect());
                    let mut want = vec![0i32; n];
                    let (mut l, mut h) = (lo.clone(), hi.clone());
                    super::row_53(&mut l, &mut h, cas, &mut want);
                    let mut got = vec![0x5A5A_5A5Ai32; n];
                    super::lift_row_32(&lo, &hi, cas, &mut got, &mut Vec::new());
                    assert_eq!(got, want, "32-bit n {n} cas {cas}");
                }
            }
        }
    }
}

/// Rows handed out one at a time over a ring, from any first row, are the
/// rows of the whole level, for every size up to 9 x 9 and every origin
/// parity.
#[test]
fn level_rows_are_the_level() {
    let mut seed = 0x9E37_79B9u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 2001) as i32 - 1000
    };
    for w in 1..10 {
        for h in 1..10 {
            for (px, py) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let (lw, lh) = (low_count(w, px), low_count(h, py));
                let sizes = [lw * lh, (w - lw) * lh, lw * (h - lh), (w - lw) * (h - lh)];
                let bands = sizes.map(|n| (0..n).map(|_| next()).collect::<Vec<i32>>());
                let [ll, hl, lh_, hh] = &bands;
                let whole = inverse_level_53(&Subbands { ll, hl, lh: lh_, hh }, w, h, px, py).unwrap();
                let level =
                    LevelRows53::new(bands.clone().map(Band::Whole), w, h, px, py).unwrap_or_else(|_| panic!());
                // From every first row, as strips of the level start.
                for from in 0..h {
                    let mut rows = level.rows(from);
                    for y in from..h {
                        let want = &whole[y * w..(y + 1) * w];
                        assert_eq!(rows.next_row().unwrap(), want, "{w} x {h} at ({px}, {py}) from {from} row {y}");
                    }
                }
                assert_eq!(level.into_level().unwrap(), whole);
            }
        }
    }
}

/// A level built on the level below it, run a row at a time from any
/// first row, gives the rows of the two levels run whole one after the
/// other.
#[test]
fn stacked_levels_are_the_levels() {
    let mut seed = 0x2545_F491u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 2001) as i32 - 1000
    };
    for w in 1..12 {
        for h in 1..12 {
            for (px, py) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                // The level below is the LL of this one; its own origin
                // parities are free.
                let (lw, lh) = (low_count(w, px), low_count(h, py));
                if lw == 0 || lh == 0 {
                    // An empty level is never built: the decoder runs it whole.
                    continue;
                }
                let (qx, qy) = ((w + h) % 2, (w * h) % 2);
                let (llw, llh) = (low_count(lw, qx), low_count(lh, qy));
                let low_sizes = [llw * llh, (lw - llw) * llh, llw * (lh - llh), (lw - llw) * (lh - llh)];
                let low_bands = low_sizes.map(|n| (0..n).map(|_| next()).collect::<Vec<i32>>());
                let sizes = [(w - lw) * lh, lw * (h - lh), (w - lw) * (h - lh)];
                let bands = sizes.map(|n| (0..n).map(|_| next()).collect::<Vec<i32>>());
                let [a, b, c, d] = &low_bands;
                let ll = inverse_level_53(&Subbands { ll: a, hl: b, lh: c, hh: d }, lw, lh, qx, qy).unwrap();
                let [e, f, g] = &bands;
                let whole = inverse_level_53(&Subbands { ll: &ll, hl: e, lh: f, hh: g }, w, h, px, py).unwrap();
                let low = LevelRows53::new(low_bands.map(Band::Whole), lw, lh, qx, qy).unwrap_or_else(|_| panic!());
                let level =
                    LevelRows53::above(low, bands.map(Band::Whole), w, h, px, py).unwrap_or_else(|_| panic!());
                for from in 0..h {
                    let mut rows = level.rows(from);
                    for y in from..h {
                        let want = &whole[y * w..(y + 1) * w];
                        assert_eq!(rows.next_row().unwrap(), want, "{w} x {h} at ({px}, {py}) from {from} row {y}");
                    }
                }
                assert_eq!(level.into_level().unwrap(), whole);
            }
        }
    }
}
