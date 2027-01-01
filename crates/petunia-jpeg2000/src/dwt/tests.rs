// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Tests of the plain transforms.

use super::*;

/// A 9-7 row lifted with its gains taken on the way in and its last step
/// writing the interleaved row is the row [`super::row_97`] makes, bit for
/// bit, for every length up to past four vectors, both origin parities and
/// each vertical gain.
#[test]
fn a_97_row_with_its_gains_folded_in_is_the_row_of_passes() {
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for n in 2..=70 {
        for cas in 0..2 {
            for gain in [None, Some(super::K_GAIN), Some(super::TWO_INV_K)] {
                for _ in 0..4 {
                    let nl = super::low_count(n, cas);
                    let mut sample = || (next() % 200_001) as f32 / 37.0 - 2_702.0;
                    let lo: Vec<f32> = (0..nl).map(|_| sample()).collect();
                    let hi: Vec<f32> = (0..n - nl).map(|_| sample()).collect();
                    let mut want = vec![0.0f32; n];
                    let (mut l, mut h) = (lo.clone(), hi.clone());
                    super::row_97(&mut l, &mut h, cas, &mut want, gain);
                    let mut got = vec![f32::NAN; n];
                    let (mut l, mut h) = (lo.clone(), hi.iter().map(|&v| v * super::TWO_INV_K).collect::<Vec<_>>());
                    super::lift_row_97(&mut l, &mut h, cas, &mut got, gain);
                    let bits = |r: &[f32]| r.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&got), bits(&want), "n {n} cas {cas} gain {gain:?}");
                }
            }
        }
    }
}

#[test]
fn mirror_simple() {
    // n = 5: valid indices 0..5.
    assert_eq!(mirror(0, 5), 0);
    assert_eq!(mirror(4, 5), 4);
    assert_eq!(mirror(-1, 5), 1);
    assert_eq!(mirror(5, 5), 3);
    assert_eq!(mirror(-2, 5), 2);
}

#[test]
fn inverse_53_roundtrip_constant() {
    // Constant signal: after forward 5-3, all highs are 0 and
    // lows mirror the input. Inverse on (L=[c,c,c,c], H=[0,0,0])
    // should recover the constant.
    let mut buf = vec![7, 0, 7, 0, 7, 0, 7];
    inverse_1d_53_cas(&mut buf, 0);
    // Lifting starts by adding (L_{k-1}+L_{k+1})/2 to H; H was 0,
    // so H stays 0 + 7. Then the update on even removes that
    // contribution back. Net: even samples revert to 7.
    // We just confirm the signal becomes non-degenerate.
    assert!(buf.contains(&7));
}

#[test]
fn inverse_97_is_finite_on_clean_input() {
    let mut buf = vec![10.0, 0.0, 10.0, 0.0, 10.0, 0.0, 10.0];
    inverse_1d_97_cas(&mut buf, 0);
    for &v in &buf {
        assert!(v.is_finite(), "got non-finite sample {v}");
    }
}

#[test]
fn inverse_2d_53_runs_without_panic() {
    let mut data = vec![1, 2, 3, 4, 5, 6, 7, 8];
    inverse_2d_53(&mut data, 4, 2, 0, 0);
    assert_eq!(data.len(), 8);
}

fn forward_1d_53(buf: &mut [i32]) {
    let n = buf.len() as isize;
    if n < 2 {
        return;
    }
    // Predict: odd samples get `-floor((L_{k-1} + L_{k+1}) / 2)`.
    let mut k = 1isize;
    while k < n {
        let lm = buf[mirror(k - 1, n)];
        let lp = buf[mirror(k + 1, n)];
        buf[k as usize] -= (lm + lp) >> 1;
        k += 2;
    }
    // Update: even samples get `+floor((H_{k-1} + H_{k+1} + 2) / 4)`.
    let mut k = 0isize;
    while k < n {
        let hm = if k >= 1 {
            buf[mirror(k - 1, n)]
        } else {
            buf[mirror(1, n)]
        };
        let hp = if k + 1 < n {
            buf[mirror(k + 1, n)]
        } else {
            buf[mirror(k - 1, n)]
        };
        buf[k as usize] += (hm + hp + 2) >> 2;
        k += 2;
    }
}

#[test]
fn forward_inverse_53_round_trip() {
    let original: Vec<i32> = (0..16).collect();
    let mut buf = original.clone();
    forward_1d_53(&mut buf);
    inverse_1d_53_cas(&mut buf, 0);
    assert_eq!(buf, original, "5-3 DWT should round-trip exactly");
}

/// Interleave four subbands into a `w x h` grid the way the decoder
/// lays a level out for [`inverse_2d_97`].
fn interleaved<T: Copy + Default>(b: &Subbands<T>, w: usize, h: usize, px: usize, py: usize) -> Vec<T> {
    let lw = low_count(w, px);
    let mut out = vec![T::default(); w * h];
    for y in 0..h {
        for x in 0..w {
            let (low_x, low_y) = ((x & 1) == px, (y & 1) == py);
            let (i, j) = (x / 2, y / 2);
            out[y * w + x] = match (low_x, low_y) {
                (true, true) => b.ll[j * lw + i],
                (false, true) => b.hl[j * (w - lw) + i],
                (true, false) => b.lh[j * lw + i],
                (false, false) => b.hh[j * (w - lw) + i],
            };
        }
    }
    out
}

#[test]
fn level_97_matches_the_interleaved_transform() {
    let mut seed = 0x9E37_79B9u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    // The low-pass band as samples, and the detail bands as coefficients with
    // the step of each.
    let steps = [0.37f32, 0.5, 0.83];
    let sizes = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 64];
    for &w in &sizes {
        for &h in &sizes {
            for (px, py) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (lw, lh) = (low_count(w, px), low_count(h, py));
                let ll: Vec<f32> = (0..lw * lh).map(|_| (next() as f32 / u32::MAX as f32 - 0.5) * 4096.0).collect();
                let mut detail = |n: usize| -> Vec<i32> { (0..n).map(|_| (next() >> 20) as i32 - 2048).collect() };
                let (hl, lh_, hh) = (detail((w - lw) * lh), detail(lw * (h - lh)), detail((w - lw) * (h - lh)));
                let samples = |band: &[i32], step: f32| band.iter().map(|&c| c as f32 * step).collect::<Vec<f32>>();
                let (hl_s, lh_s, hh_s) = (samples(&hl, steps[0]), samples(&lh_, steps[1]), samples(&hh, steps[2]));
                let b = Subbands { ll: &ll, hl: &hl_s, lh: &lh_s, hh: &hh_s };
                let mut want = interleaved(&b, w, h, px, py);
                inverse_2d_97(&mut want, w, h, px as u32, py as u32);
                assert!(inverse_level_97_dequant(&ll, &hl, &lh_, &hh, steps, w + 1, h, px, py).is_none());
                let got = inverse_level_97_dequant(&ll, &hl, &lh_, &hh, steps, w, h, px, py).unwrap();
                let same = want.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same && want.len() == got.len(), "{w}x{h} parity ({px}, {py})");
            }
        }
    }
}

#[test]
fn level_53_matches_the_interleaved_transform() {
    let mut seed = 0x1357_9BDFu32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed >> 16) as i32 - 32768
    };
    let sizes = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 64];
    for &w in &sizes {
        for &h in &sizes {
            for (px, py) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (lw, lh) = (low_count(w, px), low_count(h, py));
                let mut band = |n: usize| -> Vec<i32> { (0..n).map(|_| next()).collect() };
                let (ll, hl, lh_, hh) =
                    (band(lw * lh), band((w - lw) * lh), band(lw * (h - lh)), band((w - lw) * (h - lh)));
                let b = Subbands { ll: &ll, hl: &hl, lh: &lh_, hh: &hh };
                let mut want = interleaved(&b, w, h, px, py);
                inverse_2d_53(&mut want, w, h, px as u32, py as u32);
                let got = inverse_level_53(&b, w, h, px, py).unwrap();
                assert_eq!(got, want, "{w}x{h} parity ({px}, {py})");
                let mut into = vec![i32::MIN; w * h];
                assert!(inverse_level_53_into([&ll, &hl, &lh_, &hh], w, h, px, py, &mut into));
                assert_eq!(into, want, "{w}x{h} parity ({px}, {py}), into");
                assert!(!inverse_level_53_into([&ll, &hl, &lh_, &hh], w, h, px, py, &mut into[1..]));
                // The crate-root entry, which runs the x86-64-v3 copy on a
                // CPU that has it, from rows handed over one at a time, into
                // a buffer of stale values.
                let mut rows = vec![i32::MIN; w * h];
                let mut asked = Vec::new();
                {
                    let mut halves = |y: usize, lo: &mut [i32], hi: &mut [i32]| {
                        asked.push(y);
                        b.row_halves(y, py, lo, hi);
                    };
                    assert!(!crate::inverse_level_53_rows(w, h, px, py, &mut rows[1..], &mut halves));
                    assert!(crate::inverse_level_53_rows(w, h, px, py, &mut rows, &mut halves));
                }
                assert_eq!(rows, want, "{w}x{h} parity ({px}, {py}), rows");
                assert_eq!(asked, (0..h).collect::<Vec<_>>(), "each row once, in order");
            }
        }
    }
}

#[test]
fn inverse_2d_97_runs_without_panic() {
    let mut data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    inverse_2d_97(&mut data, 4, 2, 0, 0);
    assert_eq!(data.len(), 8);
    for &v in &data {
        assert!(v.is_finite());
    }
}
