// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Inverse colour transforms (Annex G.2).
//!
//! JPEG 2000 Part 1 defines two multi-component transforms.
//!
//! - The Reversible Component Transform (RCT) is integer arithmetic paired
//!   with the 5-3 reversible DWT, mapping RGB to a YUV-like domain and back
//!   losslessly.
//! - The Irreversible Component Transform (ICT) is float YCbCr in the
//!   ITU-R BT.601 style, paired with the 9-7 irreversible DWT. It is lossy and
//!   visually close.
//!
//! `COD.multi_component_transform` says whether there is one, and the wavelet of
//! the three components it takes says which. The transform is only valid when
//! those components share the same bit-depth and subsampling.

x86_v3_items! {
/// Undo RCT for a single RGB triple (in Y/Cb/Cr order as stored).
///
/// `G = Y - floor((Cb + Cr) / 4)`, `R = Cr + G`, `B = Cb + G`. The sums wrap,
/// which only samples no encoder writes make them do.
pub fn rct_inverse(y: i32, cb: i32, cr: i32) -> (i32, i32, i32) {
    let g = y.wrapping_sub(cb.wrapping_add(cr) >> 2);
    (cr.wrapping_add(g), g, cb.wrapping_add(g))
}

/// Undo ICT for a single triple (float Y, Cb, Cr -> float R, G, B).
///
/// `R = Y + 1.402 * Cr`, `G = Y - 0.34413 * Cb - 0.71414 * Cr`,
/// `B = Y + 1.772 * Cb`.
pub fn ict_inverse(y: f32, cb: f32, cr: f32) -> (f32, f32, f32) {
    let r = y + 1.402 * cr;
    let g = y - 0.344_13 * cb - 0.714_14 * cr;
    let b = y + 1.772 * cb;
    (r, g, b)
}

/// Apply `rct_inverse` across a pair of component grids in place.
///
/// `y`, `cb`, `cr` are row-major buffers of the same length.
pub fn rct_inverse_planar(y: &mut [i32], cb: &mut [i32], cr: &mut [i32]) {
    assert_eq!(y.len(), cb.len());
    assert_eq!(y.len(), cr.len());
    for i in 0..y.len() {
        let (r, g, b) = rct_inverse(y[i], cb[i], cr[i]);
        y[i] = r;
        cb[i] = g;
        cr[i] = b;
    }
}

/// ICT constants (ISO/IEC 15444-1 G.2).
///
/// Written as f32 literals rather than computed, so per-sample rounding is
/// reproducible across targets.
const ICT_R_CR: f32 = 1.402;
const ICT_G_CB: f32 = 0.344_13;
const ICT_G_CR: f32 = 0.714_14;
const ICT_B_CB: f32 = 1.772;

/// Apply the JPEG 2000 ICT (full-swing 8-bit YCbCr -> RGB) in place over an
/// RGBA8-interleaved buffer where the layout is `[Y, Cb, Cr, A]` per pixel.
///
/// The alpha byte is left untouched.
///
/// This is the post-decode entry point for the Aperio J2K YCbCr
/// compression code, TIFF tag 33003. The codestream stores 3
/// components labelled Y/Cb/Cr with `cod.mct = 0`, and the TIFF tag
/// itself signals "the decoder must apply ICT". `decode_tile_u8`
/// can't see the TIFF compression code, so the histology readers
/// call this after decoding.
///
/// Centred at 128, which is the full-range YCbCr convention standard JPEG and
/// Aperio use, rather than the studio range 16..=235 of broadcast video.
/// Output is clamped to `[0, 255]`.
pub fn ict_inverse_rgba8_inplace(rgba: &mut [u8]) {
    assert!(rgba.len().is_multiple_of(4), "rgba buffer must be a multiple of 4 bytes");
    for px in rgba.as_chunks_mut::<4>().0 {
        let y = px[0] as f32;
        let cb = px[1] as f32 - 128.0;
        let cr = px[2] as f32 - 128.0;
        let r = y + ICT_R_CR * cr;
        let g = y - ICT_G_CB * cb - ICT_G_CR * cr;
        let b = y + ICT_B_CB * cb;
        px[0] = byte(r);
        px[1] = byte(g);
        px[2] = byte(b);
    }
}

/// `v.clamp(0.0, 255.0) as u8` for a finite `v`, in operations that vectorise.
///
/// On x86-64 the cast, which saturates and sends NaN to 0, keeps a loop of them
/// scalar. Clamped, `v` is in `[0, 255]`, where the cast's truncation is the
/// floor: adding and taking away 2^23 rounds it to an integer (to nearest, the
/// default mode), one less when that rounded up, and the integer is then the
/// sum's bits less those of 2^23. Elsewhere (AArch64 converts with saturation
/// in one vector instruction) the cast itself is the faster of the two.
#[inline(always)]
fn byte(v: f32) -> u8 {
    #[cfg(target_arch = "x86_64")]
    {
        const M: f32 = 8_388_608.0;
        let v = v.clamp(0.0, 255.0);
        let near = (v + M) - M;
        let floor = if near > v { near - 1.0 } else { near };
        (floor + M).to_bits().wrapping_sub(M.to_bits()) as u8
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        v.clamp(0.0, 255.0) as u8
    }
}

/// Eight three-byte pixels of [`ict_inverse_rgb8_inplace`], taken apart into
/// one array per channel so that the arithmetic runs eight lanes wide.
#[inline(always)]
fn ict_rgb8_block(px: &mut [u8; 24]) {
    let (mut y, mut cb, mut cr) = ([0f32; 8], [0f32; 8], [0f32; 8]);
    for i in 0..8 {
        y[i] = px[3 * i] as f32;
        cb[i] = px[3 * i + 1] as f32 - 128.0;
        cr[i] = px[3 * i + 2] as f32 - 128.0;
    }
    let mut out = [[0u8; 8]; 3];
    for i in 0..8 {
        out[0][i] = byte(y[i] + ICT_R_CR * cr[i]);
        out[1][i] = byte(y[i] - ICT_G_CB * cb[i] - ICT_G_CR * cr[i]);
        out[2][i] = byte(y[i] + ICT_B_CB * cb[i]);
    }
    for i in 0..8 {
        px[3 * i..3 * i + 3].copy_from_slice(&[out[0][i], out[1][i], out[2][i]]);
    }
}

/// [`ict_inverse_rgba8_inplace`] over three-byte pixels, the same arithmetic
/// on each, for a decoder that writes YCbCr samples into RGB rows.
///
/// On x86-64 a copy built for AVX2 runs where the processor has it. It does
/// the same operations without fused multiply-adds, so it gives the same
/// bytes as the baseline copy.
///
/// # Panics
///
/// When `rgb` is not a whole number of pixels.
#[multiversion::multiversion(targets("x86_64+avx2"))]
pub fn ict_inverse_rgb8_inplace(rgb: &mut [u8]) {
    assert!(rgb.len().is_multiple_of(3), "rgb buffer must be a multiple of 3 bytes");
    // On x86-64 eight pixels at a time, so the arithmetic and `byte` run eight
    // lanes wide; elsewhere the pixel loop below vectorises as it is.
    let (blocks, rest) = if cfg!(target_arch = "x86_64") { rgb.as_chunks_mut::<24>() } else { (&mut [][..], rgb) };
    for block in blocks {
        ict_rgb8_block(block);
    }
    for px in rest.as_chunks_mut::<3>().0 {
        let y = px[0] as f32;
        let cb = px[1] as f32 - 128.0;
        let cr = px[2] as f32 - 128.0;
        px[0] = byte(y + ICT_R_CR * cr);
        px[1] = byte(y - ICT_G_CB * cb - ICT_G_CR * cr);
        px[2] = byte(y + ICT_B_CB * cb);
    }
}

/// Apply `ict_inverse` across three f32 component grids in place.
///
/// The hot loop is vectorised 8 samples at a time via `wide::f32x8`; the tail
/// (`len % 8`) runs through the scalar formula.
pub fn ict_inverse_planar(y: &mut [f32], cb: &mut [f32], cr: &mut [f32]) {
    assert_eq!(y.len(), cb.len());
    assert_eq!(y.len(), cr.len());
    let n = y.len();
    let vec_end = n - (n % 8);
    if vec_end > 0 {
        ict_inverse_planar_simd(&mut y[..vec_end], &mut cb[..vec_end], &mut cr[..vec_end]);
    }
    for i in vec_end..n {
        let (r, g, b) = ict_inverse(y[i], cb[i], cr[i]);
        y[i] = r;
        cb[i] = g;
        cr[i] = b;
    }
}

/// Inner loop for `ict_inverse_planar`, where slice lengths are assumed equal
/// and a multiple of 8. It is runtime-dispatched via `multiversion`, so x86_64
/// gets an
/// AVX2+FMA path that folds each `a * b + c` into a `vfmadd*`; SSE2 still
/// benefits from 4-wide `mulps`/`subps` lowered from the 8-lane `wide` ops.
///
/// NEON on aarch64 uses `fmla`.
#[multiversion::multiversion(targets(
    "x86_64+avx2+fma",
    "x86_64+avx",
    "x86_64+sse2",
    "aarch64+neon"
))]
fn ict_inverse_planar_simd(y: &mut [f32], cb: &mut [f32], cr: &mut [f32]) {
    use wide::f32x8;

    let n = y.len();
    debug_assert_eq!(n % 8, 0);

    let c_r_cr = f32x8::splat(ICT_R_CR);
    let c_g_cb = f32x8::splat(ICT_G_CB);
    let c_g_cr = f32x8::splat(ICT_G_CR);
    let c_b_cb = f32x8::splat(ICT_B_CB);

    let mut i = 0;
    while i < n {
        let vy = load8(y, i);
        let vcb = load8(cb, i);
        let vcr = load8(cr, i);

        let vr = vy + c_r_cr * vcr;
        let vg = vy - c_g_cb * vcb - c_g_cr * vcr;
        let vb = vy + c_b_cb * vcb;

        store8(y, i, vr);
        store8(cb, i, vg);
        store8(cr, i, vb);
        i += 8;
    }
}

#[inline]
fn load8(data: &[f32], pos: usize) -> wide::f32x8 {
    let mut a = [0.0f32; 8];
    a.copy_from_slice(&data[pos..pos + 8]);
    wide::f32x8::new(a)
}

#[inline]
fn store8(data: &mut [f32], pos: usize, v: wide::f32x8) {
    let a = v.to_array();
    data[pos..pos + 8].copy_from_slice(&a);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rgb_ict_gives_the_rgba_icts_bytes_for_every_triple() {
        for y in 0..=255u8 {
            let mut rgb = Vec::with_capacity(256 * 256 * 3);
            let mut rgba = Vec::with_capacity(256 * 256 * 4);
            for cb in 0..=255u8 {
                for cr in 0..=255u8 {
                    rgb.extend_from_slice(&[y, cb, cr]);
                    rgba.extend_from_slice(&[y, cb, cr, 255]);
                }
            }
            // The formula with the saturating cast, which `byte` stands in for.
            let cast: Vec<u8> = rgb
                .as_chunks::<3>()
                .0
                .iter()
                .flat_map(|p| {
                    let (y, cb, cr) = (p[0] as f32, p[1] as f32 - 128.0, p[2] as f32 - 128.0);
                    [y + ICT_R_CR * cr, y - ICT_G_CB * cb - ICT_G_CR * cr, y + ICT_B_CB * cb]
                        .map(|v| v.clamp(0.0, 255.0) as u8)
                })
                .collect();
            ict_inverse_rgb8_inplace(&mut rgb);
            ict_inverse_rgba8_inplace(&mut rgba);
            let want: Vec<u8> = rgba.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
            assert!(rgb == want, "y = {y}");
            assert!(rgb == cast, "y = {y}: not the cast's bytes");
        }
    }

    #[test]
    fn byte_is_the_clamped_cast_for_every_float_from_minus_one_to_three_hundred() {
        let (lo, hi) = ((-1.0f32).to_bits(), 300.0f32.to_bits());
        // The non-negative floats up to 300, then the negative ones down to -1.
        for bits in (0..=hi).chain(0x8000_0000..=lo) {
            let v = f32::from_bits(bits);
            assert_eq!(byte(v), v.clamp(0.0, 255.0) as u8, "{v}");
        }
    }

    #[test]
    fn rct_round_trip_identity() {
        // Forward (spec): Y = floor((R + 2G + B) / 4), Cb = B - G, Cr = R - G.
        for &(r, g, b) in &[(0, 0, 0), (255, 0, 0), (100, 150, 200), (42, 42, 42)] {
            let y = (r + 2 * g + b) >> 2;
            let cb = b - g;
            let cr = r - g;
            let (rr, gg, bb) = rct_inverse(y, cb, cr);
            assert_eq!((rr, gg, bb), (r, g, b), "failed for ({r}, {g}, {b})");
        }
    }

    #[test]
    fn ict_white_stays_white_approx() {
        // Forward (ITU-R BT.601): Y = 0.299 R + 0.587 G + 0.114 B,
        //                         Cb = -0.16875 R - 0.33126 G + 0.5 B,
        //                         Cr = 0.5 R - 0.41869 G - 0.08131 B.
        let (r, g, b) = (200.0f32, 200.0f32, 200.0f32);
        let y = 0.299 * r + 0.587 * g + 0.114 * b;
        let cb = -0.168_75 * r - 0.331_26 * g + 0.5 * b;
        let cr = 0.5 * r - 0.418_69 * g - 0.081_31 * b;
        let (rr, gg, bb) = ict_inverse(y, cb, cr);
        assert!((rr - r).abs() < 1e-2, "r: want {r}, got {rr}");
        assert!((gg - g).abs() < 1e-2, "g: want {g}, got {gg}");
        assert!((bb - b).abs() < 1e-2, "b: want {b}, got {bb}");
    }

    #[test]
    fn rct_planar_matches_scalar() {
        let mut y = vec![100, 200, 50];
        let mut cb = vec![0, 10, -20];
        let mut cr = vec![5, -5, 30];
        let scalar: Vec<_> = (0..3)
            .map(|i| rct_inverse(y[i], cb[i], cr[i]))
            .collect();
        rct_inverse_planar(&mut y, &mut cb, &mut cr);
        for i in 0..3 {
            assert_eq!((y[i], cb[i], cr[i]), scalar[i]);
        }
    }
}
}
