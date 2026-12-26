// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The inverse irreversible colour transform (ISO/IEC 15444-1 G.2) of rows whose chroma is half as wide.

/// The offsets a chroma pair adds to a pixel's luma: `floor(1.402 cr)`, `floor(-0.34413 cb - 0.71414 cr)` and
/// `floor(1.772 cb)` for `cb` and `cr` from -128 to 127, equal for every pair to what the formula in `f32` gives.
#[inline(always)]
fn offsets(cb: i32, cr: i32) -> [i32; 3] {
    [cr + ((cr * RED) >> 16), (-(cb * GREEN_CB) - cr * GREEN_CR) >> 20, 2 * cb + ((cb * BLUE) >> 16)]
}
const RED: i32 = 26346;
const BLUE: i32 = -14940;
const GREEN_CB: i32 = 360_847;
const GREEN_CR: i32 = 748_830;

/// A row of 8-bit RGB from unrounded, zero-centred samples: each rounded to the nearest integer, halves to even, the luma
/// raised by 128, all clamped to 8 bits, and each chroma sample taken by two pixels. Returns `false`, `out` in any state,
/// when a sample is not finite or 2^23 or more.
///
/// # Panics
///
/// When `out` is not three bytes a luma sample or a chroma row is not half as long, rounded up.
pub fn halves_to_rgb8(y: &[f32], cb: &[f32], cr: &[f32], out: &mut [u8]) -> bool {
    let w = y.len();
    assert!(out.len() == 3 * w && cb.len() == w.div_ceil(2) && cr.len() == cb.len());
    let (n, top) = dispatch::halves(y, cb, cr, out);
    scalar(n, top, y, cb, cr, out) < 8_388_608.0
}

/// The pixels from `n` on, one at a time; `top` is the largest magnitude before them, and what is returned with theirs.
fn scalar(n: usize, mut top: f32, y: &[f32], cb: &[f32], cr: &[f32], out: &mut [u8]) -> f32 {
    for x in n..y.len() {
        let (a, b, c) = (y[x], cb[x / 2], cr[x / 2]);
        for v in [a, b, c] {
            top = if v.abs() < top || top.is_nan() { top } else { v.abs() };
        }
        let near = |v: f32| v.round_ties_even() as i32;
        let l = near(a).saturating_add(128).clamp(0, 255);
        let o = offsets(near(b).clamp(-128, 127), near(c).clamp(-128, 127));
        for k in 0..3 {
            out[3 * x + k] = (l + o[k]).clamp(0, 255) as u8;
        }
    }
    top
}

#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
mod dispatch {
    use super::{BLUE, GREEN_CB, GREEN_CR, RED};
    use std::arch::aarch64::*;
    pub(super) fn halves(y: &[f32], cb: &[f32], cr: &[f32], out: &mut [u8]) -> (usize, f32) {
        // An odd last pixel is the scalar loop's; the last chunk ends before it and may overlap the one before.
        let n = if y.len() < 16 { 0 } else { y.len() & !1 };
        // SAFETY: NEON is baseline; each pass reads 16 of `y` and 8 of each chroma row and writes 48 bytes, `i` even
        // and at most `n - 16`, and the caller checked the other lengths against it.
        unsafe {
            let mut top = vdupq_n_f32(0.0);
            let near = |p: *const f32, top: &mut float32x4_t| {
                let v = vld1q_f32_x2(p);
                *top = vmaxq_f32(*top, vmaxq_f32(vabsq_f32(v.0), vabsq_f32(v.1)));
                vqmovn_high_s32(vqmovn_s32(vcvtnq_s32_f32(v.0)), vcvtnq_s32_f32(v.1))
            };
            let (lo, hi, up, all) = (vdupq_n_s16(-128), vdupq_n_s16(127), vdupq_n_s16(128), vdupq_n_s16(255));
            let mut i = 0;
            while i < n {
                let y0 = near(y.as_ptr().add(i), &mut top);
                let y1 = near(y.as_ptr().add(i + 8), &mut top);
                let b = vminq_s16(vmaxq_s16(near(cb.as_ptr().add(i / 2), &mut top), lo), hi);
                let r = vminq_s16(vmaxq_s16(near(cr.as_ptr().add(i / 2), &mut top), lo), hi);
                // Twice the product's high half: the constants are halved for it, and both are even.
                let red = vaddq_s16(r, vqdmulhq_n_s16(r, (RED / 2) as i16));
                let blue = vaddq_s16(vaddq_s16(b, b), vqdmulhq_n_s16(b, (BLUE / 2) as i16));
                let green = |b: int32x4_t, r: int32x4_t| vmlaq_n_s32(vmulq_n_s32(b, -GREEN_CB), r, -GREEN_CR);
                let g0 = green(vmovl_s16(vget_low_s16(b)), vmovl_s16(vget_low_s16(r)));
                let g1 = green(vmovl_high_s16(b), vmovl_high_s16(r));
                let green = vuzp2q_s16(vreinterpretq_s16_s32(g0), vreinterpretq_s16_s32(g1));
                let green = vshrq_n_s16::<4>(green);
                let luma = |v: int16x8_t| vminq_s16(vmaxq_s16(vqaddq_s16(v, up), vdupq_n_s16(0)), all);
                let (y0, y1) = (luma(y0), luma(y1));
                let put = |o: int16x8_t| {
                    vqmovun_high_s16(vqmovun_s16(vaddq_s16(y0, vzip1q_s16(o, o))), vaddq_s16(y1, vzip2q_s16(o, o)))
                };
                vst3q_u8(out.as_mut_ptr().add(3 * i), uint8x16x3_t(put(red), put(green), put(blue)));
                i = if i + 16 == n { n } else { (i + 16).min(n - 16) };
            }
            (n, vmaxvq_f32(top))
        }
    }
}
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
mod dispatch {
    use super::{BLUE, GREEN_CB, GREEN_CR, RED};
    use std::arch::x86_64::*;
    pub(super) fn halves(y: &[f32], cb: &[f32], cr: &[f32], out: &mut [u8]) -> (usize, f32) {
        // An odd last pixel is the scalar loop's; the last chunk ends before it and may overlap the one before.
        if y.len() < 32 || !is_x86_feature_detected!("avx2") {
            return (0, 0.0);
        }
        // SAFETY: AVX2 checked above, `y` holds a chunk, and the caller checked the other lengths against it.
        unsafe { halves_avx2(y, cb, cr, out) }
    }

    /// For output `k` of a lane's three, 0xFF at the bytes that come from channel `c`: byte `j` is byte `16 k + j` of the
    /// lane's 48.
    const fn from(k: usize, c: usize) -> [u8; 16] {
        let (mut m, mut j) = ([0; 16], 0);
        while j < 16 {
            m[j] = if (16 * k + j) % 3 == c { 0xFF } else { 0 };
            j += 1;
        }
        m
    }
    /// Channel `c` of a lane's 16 pixels in the order its three outputs take them. Pixel `i` goes to byte `3 i + c`, and 3
    /// has an inverse modulo 16, so one order serves all three.
    const fn order(c: usize) -> [u8; 16] {
        let (mut m, mut i) = ([0; 16], 0);
        while i < 16 {
            m[(3 * i + c) % 16] = i as u8;
            i += 1;
        }
        m
    }
    static ORDER: [[u8; 16]; 3] = [order(0), order(1), order(2)];
    static FROM: [[[u8; 16]; 2]; 3] = [[from(0, 1), from(0, 2)], [from(1, 1), from(1, 2)], [from(2, 1), from(2, 2)]];

    /// # Safety
    ///
    /// AVX2; 32 or more of `y`, half as many of `cb` and `cr`, three times as many bytes of `out`.
    #[target_feature(enable = "avx2")]
    unsafe fn halves_avx2(y: &[f32], cb: &[f32], cr: &[f32], out: &mut [u8]) -> (usize, f32) {
        let n = y.len() & !1;
        // SAFETY: each pass reads 32 of `y` and 16 of each chroma row and writes 96 bytes, `i` even and at most `n - 32`.
        unsafe {
            let both = |m: &[u8; 16]| _mm256_broadcastsi128_si256(_mm_loadu_si128(m.as_ptr().cast()));
            let order = [both(&ORDER[0]), both(&ORDER[1]), both(&ORDER[2])];
            let from = [0, 1, 2].map(|k: usize| [both(&FROM[k][0]), both(&FROM[k][1])]);
            let mut top = _mm256_setzero_si256();
            // Sixteen samples rounded to 16 bits, the first eight of `p` in the low lane and the eight at `p + far` in the
            // high one. The magnitudes are compared as bits, which order as the floats do with NaN above them all.
            let near = |p: *const f32, far: usize, top: &mut __m256i| {
                let four = |k: usize| {
                    _mm256_insertf128_ps::<1>(
                        _mm256_castps128_ps256(_mm_loadu_ps(p.add(k))),
                        _mm_loadu_ps(p.add(far + k)),
                    )
                };
                let (a, b) = (four(0), four(4));
                let size = |v: __m256| _mm256_and_si256(_mm256_castps_si256(v), _mm256_set1_epi32(i32::MAX));
                *top = _mm256_max_epi32(*top, _mm256_max_epi32(size(a), size(b)));
                _mm256_packs_epi32(_mm256_cvtps_epi32(a), _mm256_cvtps_epi32(b))
            };
            let clamp = |v, lo: i16, hi: i16| {
                _mm256_min_epi16(_mm256_max_epi16(v, _mm256_set1_epi16(lo)), _mm256_set1_epi16(hi))
            };
            let luma = |v| clamp(_mm256_adds_epi16(v, _mm256_set1_epi16(128)), 0, 255);
            // Each green constant as `high * 2^15 + low`, a pair for one multiply-add.
            let pair = |b: i32, r: i32| _mm256_set1_epi32((-b & 0xFFFF) | (-r) << 16);
            let (high, low) = (pair(GREEN_CB >> 15, GREEN_CR >> 15), pair(GREEN_CB & 0x7FFF, GREEN_CR & 0x7FFF));
            let mut i = 0;
            while i < n {
                let y0 = luma(near(y.as_ptr().add(i), 16, &mut top));
                let y1 = luma(near(y.as_ptr().add(i + 8), 16, &mut top));
                let b = clamp(near(cb.as_ptr().add(i / 2), 8, &mut top), -128, 127);
                let r = clamp(near(cr.as_ptr().add(i / 2), 8, &mut top), -128, 127);
                let red = _mm256_add_epi16(r, _mm256_mulhi_epi16(r, _mm256_set1_epi16(RED as i16)));
                let blue =
                    _mm256_add_epi16(_mm256_add_epi16(b, b), _mm256_mulhi_epi16(b, _mm256_set1_epi16(BLUE as i16)));
                let green = |br| {
                    _mm256_srai_epi32::<20>(_mm256_add_epi32(
                        _mm256_slli_epi32::<15>(_mm256_madd_epi16(br, high)),
                        _mm256_madd_epi16(br, low),
                    ))
                };
                let green = _mm256_packs_epi32(green(_mm256_unpacklo_epi16(b, r)), green(_mm256_unpackhi_epi16(b, r)));
                let put = |o| {
                    _mm256_packus_epi16(
                        _mm256_add_epi16(y0, _mm256_unpacklo_epi16(o, o)),
                        _mm256_add_epi16(y1, _mm256_unpackhi_epi16(o, o)),
                    )
                };
                let [r, g, b] = [
                    _mm256_shuffle_epi8(put(red), order[0]),
                    _mm256_shuffle_epi8(put(green), order[1]),
                    _mm256_shuffle_epi8(put(blue), order[2]),
                ];
                let part = |k: usize| _mm256_blendv_epi8(_mm256_blendv_epi8(r, g, from[k][0]), b, from[k][1]);
                let (p, q, s) = (part(0), part(1), part(2));
                let to = out.as_mut_ptr().add(3 * i).cast::<__m256i>();
                _mm256_storeu_si256(to, _mm256_permute2x128_si256::<0x20>(p, q));
                _mm256_storeu_si256(to.add(1), _mm256_permute2x128_si256::<0x30>(s, p));
                _mm256_storeu_si256(to.add(2), _mm256_permute2x128_si256::<0x31>(q, s));
                i = if i + 32 == n { n } else { (i + 32).min(n - 32) };
            }
            let mut tops = [0u32; 8];
            _mm256_storeu_si256(tops.as_mut_ptr().cast(), top);
            (n, f32::from_bits(tops.iter().fold(0, |m, &v| m.max(v))))
        }
    }
}
#[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar))))]
mod dispatch {
    pub(super) fn halves(_: &[f32], _: &[f32], _: &[f32], _: &mut [u8]) -> (usize, f32) {
        (0, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_triple_is_the_float_formulas() {
        let byte = |v: f32| v.clamp(0.0, 255.0) as u8;
        for cb in 0..256 {
            for cr in 0..256 {
                let y: Vec<f32> = (0..256).map(|v| (v - 128) as f32).collect();
                let (b, r) = (vec![(cb - 128) as f32; 128], vec![(cr - 128) as f32; 128]);
                let mut out = vec![0; 768];
                assert!(halves_to_rgb8(&y, &b, &r, &mut out));
                for v in 0..256 {
                    let (l, b, r) = (v as f32, (cb - 128) as f32, (cr - 128) as f32);
                    assert_eq!(
                        out[3 * v..3 * v + 3],
                        [byte(l + 1.402 * r), byte(l - 0.344_13 * b - 0.714_14 * r), byte(l + 1.772 * b)],
                        "{v} {cb} {cr}"
                    );
                }
            }
        }
    }

    #[test]
    fn every_width_is_the_scalar_loops() {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let odd = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            8_388_608.0,
            -8_388_608.0,
            8_388_607.5,
            40_000.0,
            -3e9,
            3e9,
            -0.0,
        ];
        for w in 1..=140usize {
            for round in 0..60 {
                let mut row = |n: usize| -> Vec<f32> {
                    (0..n)
                        .map(|_| {
                            let r = next();
                            let v = (r >> 40) as i32 % 700 - 350;
                            v as f32 * 0.5 + if r & 3 == 0 { (r >> 20 & 0xFFFF) as f32 / 65536.0 } else { 0.0 }
                        })
                        .collect()
                };
                let (mut y, mut b, mut r) = (row(w), row(w.div_ceil(2)), row(w.div_ceil(2)));
                if round % 3 == 0 {
                    let v = odd[next() as usize % odd.len()];
                    let rows = [&mut y, &mut b, &mut r];
                    let row = rows.into_iter().nth(next() as usize % 3).unwrap();
                    let at = next() as usize % row.len();
                    row[at] = v;
                }
                let (mut a, mut c) = (vec![1; 3 * w], vec![2; 3 * w]);
                let ok = halves_to_rgb8(&y, &b, &r, &mut a);
                assert_eq!(ok, scalar(0, 0.0, &y, &b, &r, &mut c) < 8_388_608.0, "{w} {round}");
                assert_eq!(ok, y.iter().chain(&b).chain(&r).all(|v| v.abs() < 8_388_608.0));
                if ok {
                    assert_eq!(a, c, "{w} {round}");
                }
            }
        }
    }
}
