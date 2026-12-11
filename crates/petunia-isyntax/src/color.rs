// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Inverse YCoCg and the slide's white point, over whole planes.
//!
//! On x86_64 this module is compiled a second time for x86-64-v3, and the crate
//! root's `ycocg_rgb_interleaved` and `ycocg_rgb_planar` run that copy where
//! the CPU has it. Each pixel's arithmetic is written so that eight or sixteen
//! pixels go through it at once.

x86_v3_items! {

use crate::wsi::ycocg_to_rgb;

/// Map a reconstructed sample onto 8 bits, with the slide's own white at 255.
///
/// The reconstruction is not 8-bit. `test_002` states 9 bits stored and
/// reconstructs `Y` up to 497; `test_001` states *16* and reconstructs up to
/// about 314, which is neither 16 bits nor 8. `DICOM_BITS_STORED` is not usable
/// here, because it describes the coefficient container on one version and the
/// pixels on the other, and neither declared depth is the value a slide's glass
/// has.
///
/// So the scale is the same measured white the sparse fill uses, which makes
/// the two agree by construction, and an unstored background block and a stored
/// one both come out at 255. Clamping at 255 instead saturates every slide
/// whose white sits above 255 and turns the pale ones almost entirely white,
/// which is what `test_003` and `test_004` would look like.
///
/// A sample `v` maps to [`to_u8`]'s rounded division of `255 * v` by the white,
/// after clamping `v` to `[0, white]`.
#[derive(Clone, Copy)]
pub(crate) enum Scale {
    /// A white of 255, or none measured. The division by 255 is the identity on
    /// `[0, 255]`, so this clamps.
    Clamp,
    /// The division in `f32`, for a white `w` up to `2^15 - 1`.
    ///
    /// With `c` clamped to `[0, w]` and `n = 255 * c + w / 2`, the byte is the
    /// floor of `n / w`, which is the nearest whole number to
    /// `(2n - w + 1) / (2w)`. That numerator is `510 * c + odd`, where `odd` is
    /// 1 for an even white and 0 for an odd one, below `2^24`, so `f32` holds
    /// it. The quotient is never a half, since that would make an odd number
    /// even, and is at least `1 / (2w)`, more than `2^-16`, from one, while `f32`
    /// rounds a value under 256 by at most `2^-17`. So rounding the `f32`
    /// quotient to the nearest whole number gives the byte exactly.
    Divide { white: i32, odd: i32, divisor: f32 },
    /// The division in `i64`, for a larger white.
    Wide(i32),
}

impl Scale {
    #[inline(always)]
    pub(crate) fn new(white: i32) -> Scale {
        if white <= 0 || white == 255 {
            Scale::Clamp
        } else if white < 1 << 15 {
            Scale::Divide { white, odd: 1 - (white & 1), divisor: (2 * white) as f32 }
        } else {
            Scale::Wide(white)
        }
    }

    /// The 8-bit value of sample `v`.
    #[inline(always)]
    pub(crate) fn map(self, v: i32) -> u8 {
        match self {
            Scale::Clamp => v.clamp(0, 255) as u8,
            Scale::Divide { white, odd, divisor } => divide(v, white, odd, divisor),
            Scale::Wide(white) => to_u8(v, white),
        }
    }
}

#[inline(always)]
fn divide(v: i32, white: i32, odd: i32, divisor: f32) -> u8 {
    // `x` lies in `[0, 255.5)`. Added to `2^23`, it rounds to the nearest whole
    // number, which [`Scale::Divide`] shows is the byte, and that number sits
    // in the low bits of the sum. That is how it leaves `f32` here: vector
    // float-to-integer casts saturate, and the compiler converts those one
    // lane at a time.
    let x = (v.clamp(0, white) * 510 + odd) as f32 / divisor;
    (x + 8_388_608.0).to_bits() as u8
}

/// `255 * v / white`, rounded to the nearest and clamped to `[0, 255]`, which
/// is what [`Scale`] computes faster.
#[inline(always)]
pub(crate) fn to_u8(v: i32, white: i32) -> u8 {
    if white <= 0 {
        return v.clamp(0, 255) as u8;
    }
    (((v.max(0) as i64 * 255 + i64::from(white) / 2) / i64::from(white)).min(255)) as u8
}

/// Convert the `n = y.len()` samples of planes `y`, `co` and `cg` into RGB
/// bytes, `out[..3 * n]` interleaved, with `white` at 255.
pub(crate) fn ycocg_rgb_interleaved(y: &[i32], co: &[i32], cg: &[i32], white: i32, out: &mut [u8]) {
    let px = out[..3 * y.len()].as_chunks_mut::<3>().0.iter_mut();
    // Three byte stores rather than one 3-byte copy, which the compiler turns
    // into shuffled vector stores.
    for_each_scale(y, co, cg, white, px, |p, [r, g, b]| {
        p[0] = r;
        p[1] = g;
        p[2] = b;
    });
}

/// [`ycocg_rgb_interleaved`] into three planes, `r[..n]`, `g[..n]` and
/// `b[..n]`.
pub(crate) fn ycocg_rgb_planar(
    y: &[i32],
    co: &[i32],
    cg: &[i32],
    white: i32,
    r: &mut [u8],
    g: &mut [u8],
    b: &mut [u8],
) {
    let n = y.len();
    let px = r[..n].iter_mut().zip(&mut g[..n]).zip(&mut b[..n]);
    for_each_scale(y, co, cg, white, px, |((r, g), b), [rv, gv, bv]| (*r, *g, *b) = (rv, gv, bv));
}

/// Hand each pixel's output slot from `out` and its RGB bytes to `put`, in
/// one loop per scale, so each loop is a straight run of the same arithmetic.
#[inline(always)]
fn for_each_scale<T>(
    y: &[i32],
    co: &[i32],
    cg: &[i32],
    white: i32,
    out: impl Iterator<Item = T>,
    put: impl FnMut(T, [u8; 3]),
) {
    match Scale::new(white) {
        Scale::Clamp => convert(y, co, cg, out, put, |v| v.clamp(0, 255) as u8),
        Scale::Divide { white, odd, divisor } => convert(y, co, cg, out, put, |v| divide(v, white, odd, divisor)),
        Scale::Wide(white) => convert(y, co, cg, out, put, |v| to_u8(v, white)),
    }
}

#[inline(always)]
fn convert<T>(
    y: &[i32],
    co: &[i32],
    cg: &[i32],
    out: impl Iterator<Item = T>,
    mut put: impl FnMut(T, [u8; 3]),
    map: impl Fn(i32) -> u8,
) {
    for (slot, ((&y, &co), &cg)) in out.zip(y.iter().zip(co).zip(cg)) {
        let (r, g, b) = ycocg_to_rgb(y, co, cg);
        put(slot, [map(r), map(g), map(b)]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The white scale in 40-bit fixed point. [`Scale`] must give the same
    /// bytes.
    fn shipped(v: i32, white: i32) -> u8 {
        if white <= 0 || white == 255 {
            return v.clamp(0, 255) as u8;
        }
        if white > 32_767 {
            return to_u8(v, white);
        }
        let w = white as u64;
        let (half, mul) = (w / 2, (1u64 << 40) / w + 1);
        (((v.clamp(0, white) as u64 * 255 + half) * mul) >> 40) as u8
    }

    fn sweep(white: i32) {
        let scale = Scale::new(white);
        for v in -40..=white.max(300) + 40 {
            let want = to_u8(v, white);
            assert_eq!(scale.map(v), want, "white={white} v={v}");
            assert_eq!(shipped(v, white), want, "shipped white={white} v={v}");
        }
    }

    #[test]
    fn the_scale_matches_the_division_at_chosen_whites() {
        for white in [-1, 0, 1, 2, 3, 127, 254, 255, 256, 257, 314, 404, 415, 497, 1023, 4095, 32_766, 32_767, 32_768, 40_000] {
            sweep(white);
        }
        for white in (1..32_768).step_by(97) {
            sweep(white);
        }
    }

    /// Every white below `2^15` and every sample. Too slow without
    /// optimisation; `cargo test --release -p petunia-isyntax -- --ignored`.
    #[test]
    #[ignore]
    fn the_scale_matches_the_division_at_every_white() {
        for white in 1..1 << 15 {
            let scale = Scale::new(white);
            for v in -1..=white + 1 {
                assert_eq!(scale.map(v), shipped(v, white), "white={white} v={v}");
            }
        }
    }

    /// Pseudo-random planes, with samples past both ends of every white's range.
    fn planes(n: usize, seed: u32) -> [Vec<i32>; 3] {
        let mut s = seed;
        let mut next = |lo: i32, hi: i32| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            lo + (s % (hi - lo) as u32) as i32
        };
        let y: Vec<i32> = (0..n).map(|_| next(-50, 600)).collect();
        let co: Vec<i32> = (0..n).map(|_| next(-300, 300)).collect();
        let cg: Vec<i32> = (0..n).map(|_| next(-300, 300)).collect();
        [y, co, cg]
    }

    /// The crate-root entries, which run the x86-64-v3 copy where the CPU has
    /// it, against a per-pixel reference.
    #[test]
    fn the_entries_match_the_per_pixel_reference() {
        for (n, white) in [(0, 404), (1, 404), (31, 255), (1000, 404), (1001, 497), (77, 0), (513, 40_000), (4099, 314)] {
            let [y, co, cg] = planes(n, 0x9e37_79b9 ^ n as u32);
            let mut want = Vec::with_capacity(3 * n);
            for i in 0..n {
                let (r, g, b) = ycocg_to_rgb(y[i], co[i], cg[i]);
                want.extend([shipped(r, white), shipped(g, white), shipped(b, white)]);
            }
            let mut got = vec![0xAB; 3 * n + 5];
            crate::ycocg_rgb_interleaved(&y, &co, &cg, white, &mut got);
            assert_eq!(&got[..3 * n], &want[..], "interleaved n={n} white={white}");
            assert!(got[3 * n..].iter().all(|&b| b == 0xAB), "wrote past the pixels");
            let (mut r, mut g, mut b) = (vec![0; n], vec![0; n], vec![0; n]);
            crate::ycocg_rgb_planar(&y, &co, &cg, white, &mut r, &mut g, &mut b);
            for i in 0..n {
                assert_eq!([r[i], g[i], b[i]], want[3 * i..3 * i + 3], "planar n={n} white={white} i={i}");
            }
        }
    }
}

}
