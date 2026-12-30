// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Tests of the quantiser steps and of the rounding.

use super::*;

#[test]
fn derived_quantisation_lowers_the_exponent_by_one_a_resolution() {
    // One signalled step: exponent 14, mantissa 1824 (E-5).
    let qcd = QcdSegment { sqcd: 2 << 5 | 1, step_sizes: vec![14 << 11 | 1824] };
    let exp = |r, o| step_packed(&qcd, subband_index(r, o)) >> 11;
    assert_eq!(exp(0, Orientation::Ll), 14);
    for (r, want) in [(1usize, 14u16), (2, 13), (3, 12), (5, 10)] {
        for o in [Orientation::Hl, Orientation::Lh, Orientation::Hh] {
            assert_eq!(exp(r, o), want, "resolution {r}");
            assert_eq!(step_packed(&qcd, subband_index(r, o)) & 0x7FF, 1824, "the LL mantissa");
        }
    }
    // The exponent stops at zero.
    let low = QcdSegment { sqcd: 1, step_sizes: vec![2 << 11] };
    assert_eq!(step_packed(&low, subband_index(6, Orientation::Hh)) >> 11, 0);
    // Expounded quantisation reads each band's own step.
    let each = QcdSegment { sqcd: 2, step_sizes: vec![14 << 11, 13 << 11 | 5, 13 << 11 | 6, 12 << 11 | 7] };
    assert_eq!(step_packed(&each, subband_index(1, Orientation::Hh)), 12 << 11 | 7);
}

#[test]
fn rounding_a_buffer_matches_lrintf() {
    // The same sweep as lrintf's twin test, in one buffer (so the second
    // pass runs), and a buffer of small samples only (so it does not).
    let mut every: Vec<f32> = (0..=u32::MAX).step_by(65_521).map(f32::from_bits).collect();
    every.extend([f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 8_388_607.5, -8_388_607.5, 8_388_608.0, 3e9, -3e9]);
    for k in -(1i32 << 20)..(1 << 20) {
        let v = k as f32 + 0.5;
        every.extend([v, v.next_up(), v.next_down()]);
    }
    let small: Vec<f32> = (0..100_000).map(|i| i as f32 * 0.37 - 12_345.5).collect();
    for samples in [every, small] {
        let mut out = vec![0i32; samples.len()];
        round_all(&samples, &mut out);
        for (&v, &o) in samples.iter().zip(&out) {
            assert_eq!(o, lrintf(v), "{v:e} ({:#010x})", v.to_bits());
        }
    }
}

#[test]
fn lrintf_matches_its_step_by_step_twin() {
    // A sweep of bit patterns covers every exponent, both signs, the
    // subnormals, the saturating range and the non-finite values.
    for bits in (0..=u32::MAX).step_by(65_521).chain([0x7F80_0000, 0xFF80_0000, 0x7FC0_0000]) {
        let v = f32::from_bits(bits);
        assert_eq!(lrintf(v), lrintf_by_steps(v), "{v:e} ({bits:#010x})");
    }
    // Every half-integer tie up to 2^20 either side, and its neighbours.
    for k in -(1i32 << 20)..(1 << 20) {
        for v in [k as f32 + 0.5, (k as f32 + 0.5).next_up(), (k as f32 + 0.5).next_down()] {
            assert_eq!(lrintf(v), lrintf_by_steps(v), "{v}");
        }
    }
}

#[test]
fn subband_index_layout() {
    assert_eq!(subband_index(0, Orientation::Ll), 0);
    assert_eq!(subband_index(1, Orientation::Hl), 1);
    assert_eq!(subband_index(1, Orientation::Lh), 2);
    assert_eq!(subband_index(1, Orientation::Hh), 3);
    assert_eq!(subband_index(2, Orientation::Hl), 4);
    assert_eq!(subband_index(2, Orientation::Lh), 5);
    assert_eq!(subband_index(2, Orientation::Hh), 6);
}
