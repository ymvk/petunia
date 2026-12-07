// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Planar and interleaved channel transpose kernels for two, three and four
//! channels of 8-bit and 16-bit samples.
//!
//! Every kernel matches the element-by-element definition on every target.
//! On aarch64 they use NEON structure loads and stores, and on x86_64 they
//! dispatch at run time to AVX2 or SSSE3. Remaining trailing pixels, and
//! other targets, finish through plain Rust.

#![allow(unsafe_code)]

/// Split interleaved 2-channel `u8` pixels into two channel planes.
///
/// # Panics
///
/// When `a` and `b` differ in length or `src.len() != a.len() * 2`.
pub fn deinterleave_u8_2(src: &[u8], a: &mut [u8], b: &mut [u8]) {
    let n = a.len();
    assert_eq!(b.len(), n);
    assert_eq!(src.len(), n * 2);
    let i = dispatch::deinterleave_u8_2(src, a, b);
    deinterleave_2_scalar(&src[i * 2..], &mut a[i..], &mut b[i..]);
}

/// Split interleaved 3-channel `u8` pixels into three channel planes.
///
/// # Panics
///
/// When the planes differ in length or `src.len() != a.len() * 3`.
pub fn deinterleave_u8_3(src: &[u8], a: &mut [u8], b: &mut [u8], c: &mut [u8]) {
    let n = a.len();
    assert_eq!(b.len(), n);
    assert_eq!(c.len(), n);
    assert_eq!(src.len(), n * 3);
    let i = dispatch::deinterleave_u8_3(src, a, b, c);
    deinterleave_3_scalar(&src[i * 3..], &mut a[i..], &mut b[i..], &mut c[i..]);
}

/// Split interleaved 4-channel `u8` pixels into four channel planes.
///
/// # Panics
///
/// When the planes differ in length or `src.len() != a.len() * 4`.
pub fn deinterleave_u8_4(src: &[u8], a: &mut [u8], b: &mut [u8], c: &mut [u8], d: &mut [u8]) {
    let n = a.len();
    assert_eq!(b.len(), n);
    assert_eq!(c.len(), n);
    assert_eq!(d.len(), n);
    assert_eq!(src.len(), n * 4);
    let i = dispatch::deinterleave_u8_4(src, a, b, c, d);
    deinterleave_4_scalar(&src[i * 4..], &mut a[i..], &mut b[i..], &mut c[i..], &mut d[i..]);
}

/// Merge two `u8` channel planes into interleaved pixels.
///
/// # Panics
///
/// When `a` and `b` differ in length or `dst.len() != a.len() * 2`.
pub fn interleave_u8_2(a: &[u8], b: &[u8], dst: &mut [u8]) {
    let n = a.len();
    assert_eq!(b.len(), n);
    assert_eq!(dst.len(), n * 2);
    let i = dispatch::interleave_u8_2(a, b, dst);
    interleave_2_scalar(&a[i..], &b[i..], &mut dst[i * 2..]);
}

/// Merge three `u8` channel planes into interleaved pixels.
///
/// # Panics
///
/// When the planes differ in length or `dst.len() != a.len() * 3`.
pub fn interleave_u8_3(a: &[u8], b: &[u8], c: &[u8], dst: &mut [u8]) {
    let n = a.len();
    assert_eq!(b.len(), n);
    assert_eq!(c.len(), n);
    assert_eq!(dst.len(), n * 3);
    let i = dispatch::interleave_u8_3(a, b, c, dst);
    interleave_3_scalar(&a[i..], &b[i..], &c[i..], &mut dst[i * 3..]);
}

/// Merge four `u8` channel planes into interleaved pixels.
///
/// # Panics
///
/// When the planes differ in length or `dst.len() != a.len() * 4`.
pub fn interleave_u8_4(a: &[u8], b: &[u8], c: &[u8], d: &[u8], dst: &mut [u8]) {
    let n = a.len();
    assert_eq!(b.len(), n);
    assert_eq!(c.len(), n);
    assert_eq!(d.len(), n);
    assert_eq!(dst.len(), n * 4);
    let i = dispatch::interleave_u8_4(a, b, c, d, dst);
    interleave_4_scalar(&a[i..], &b[i..], &c[i..], &d[i..], &mut dst[i * 4..]);
}

/// Split interleaved 2-channel `u16` pixels into two channel planes.
///
/// # Panics
///
/// When `a` and `b` differ in length or `src.len() != a.len() * 2`.
pub fn deinterleave_u16_2(src: &[u16], a: &mut [u16], b: &mut [u16]) {
    let n = a.len();
    assert_eq!(b.len(), n);
    assert_eq!(src.len(), n * 2);
    let i = dispatch::deinterleave_u16_2(src, a, b);
    deinterleave_2_scalar(&src[i * 2..], &mut a[i..], &mut b[i..]);
}

/// Split interleaved 3-channel `u16` pixels into three channel planes.
///
/// # Panics
///
/// When the planes differ in length or `src.len() != a.len() * 3`.
pub fn deinterleave_u16_3(src: &[u16], a: &mut [u16], b: &mut [u16], c: &mut [u16]) {
    let n = a.len();
    assert_eq!(b.len(), n);
    assert_eq!(c.len(), n);
    assert_eq!(src.len(), n * 3);
    let i = dispatch::deinterleave_u16_3(src, a, b, c);
    deinterleave_3_scalar(&src[i * 3..], &mut a[i..], &mut b[i..], &mut c[i..]);
}

/// Split interleaved 4-channel `u16` pixels into four channel planes.
///
/// # Panics
///
/// When the planes differ in length or `src.len() != a.len() * 4`.
pub fn deinterleave_u16_4(src: &[u16], a: &mut [u16], b: &mut [u16], c: &mut [u16], d: &mut [u16]) {
    let n = a.len();
    assert_eq!(b.len(), n);
    assert_eq!(c.len(), n);
    assert_eq!(d.len(), n);
    assert_eq!(src.len(), n * 4);
    let i = dispatch::deinterleave_u16_4(src, a, b, c, d);
    deinterleave_4_scalar(&src[i * 4..], &mut a[i..], &mut b[i..], &mut c[i..], &mut d[i..]);
}

/// Merge two `u16` channel planes into interleaved pixels.
///
/// # Panics
///
/// When `a` and `b` differ in length or `dst.len() != a.len() * 2`.
pub fn interleave_u16_2(a: &[u16], b: &[u16], dst: &mut [u16]) {
    let n = a.len();
    assert_eq!(b.len(), n);
    assert_eq!(dst.len(), n * 2);
    let i = dispatch::interleave_u16_2(a, b, dst);
    interleave_2_scalar(&a[i..], &b[i..], &mut dst[i * 2..]);
}

/// Merge three `u16` channel planes into interleaved pixels.
///
/// # Panics
///
/// When the planes differ in length or `dst.len() != a.len() * 3`.
pub fn interleave_u16_3(a: &[u16], b: &[u16], c: &[u16], dst: &mut [u16]) {
    let n = a.len();
    assert_eq!(b.len(), n);
    assert_eq!(c.len(), n);
    assert_eq!(dst.len(), n * 3);
    let i = dispatch::interleave_u16_3(a, b, c, dst);
    interleave_3_scalar(&a[i..], &b[i..], &c[i..], &mut dst[i * 3..]);
}

/// Merge four `u16` channel planes into interleaved pixels.
///
/// # Panics
///
/// When the planes differ in length or `dst.len() != a.len() * 4`.
pub fn interleave_u16_4(a: &[u16], b: &[u16], c: &[u16], d: &[u16], dst: &mut [u16]) {
    let n = a.len();
    assert_eq!(b.len(), n);
    assert_eq!(c.len(), n);
    assert_eq!(d.len(), n);
    assert_eq!(dst.len(), n * 4);
    let i = dispatch::interleave_u16_4(a, b, c, d, dst);
    interleave_4_scalar(&a[i..], &b[i..], &c[i..], &d[i..], &mut dst[i * 4..]);
}

#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
use neon as dispatch;
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
use x86 as dispatch;
#[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar))))]
mod dispatch {
    pub(super) fn deinterleave_u8_2(_: &[u8], _: &mut [u8], _: &mut [u8]) -> usize { 0 }
    pub(super) fn deinterleave_u8_3(_: &[u8], _: &mut [u8], _: &mut [u8], _: &mut [u8]) -> usize { 0 }
    pub(super) fn deinterleave_u8_4(_: &[u8], _: &mut [u8], _: &mut [u8], _: &mut [u8], _: &mut [u8]) -> usize { 0 }
    pub(super) fn interleave_u8_2(_: &[u8], _: &[u8], _: &mut [u8]) -> usize { 0 }
    pub(super) fn interleave_u8_3(_: &[u8], _: &[u8], _: &[u8], _: &mut [u8]) -> usize { 0 }
    pub(super) fn interleave_u8_4(_: &[u8], _: &[u8], _: &[u8], _: &[u8], _: &mut [u8]) -> usize { 0 }
    pub(super) fn deinterleave_u16_2(_: &[u16], _: &mut [u16], _: &mut [u16]) -> usize { 0 }
    pub(super) fn deinterleave_u16_3(_: &[u16], _: &mut [u16], _: &mut [u16], _: &mut [u16]) -> usize { 0 }
    pub(super) fn deinterleave_u16_4(_: &[u16], _: &mut [u16], _: &mut [u16], _: &mut [u16], _: &mut [u16]) -> usize { 0 }
    pub(super) fn interleave_u16_2(_: &[u16], _: &[u16], _: &mut [u16]) -> usize { 0 }
    pub(super) fn interleave_u16_3(_: &[u16], _: &[u16], _: &[u16], _: &mut [u16]) -> usize { 0 }
    pub(super) fn interleave_u16_4(_: &[u16], _: &[u16], _: &[u16], _: &[u16], _: &mut [u16]) -> usize { 0 }
}

// ---------------------------------------------------------------------------
// Portable scalar fallbacks and tails
// ---------------------------------------------------------------------------

fn deinterleave_2_scalar<T: Copy>(src: &[T], a: &mut [T], b: &mut [T]) {
    for ((px, a), b) in src.as_chunks::<2>().0.iter().zip(a.iter_mut()).zip(b.iter_mut()) {
        (*a, *b) = (px[0], px[1]);
    }
}

fn deinterleave_3_scalar<T: Copy>(src: &[T], a: &mut [T], b: &mut [T], c: &mut [T]) {
    for (((px, a), b), c) in
        src.as_chunks::<3>().0.iter().zip(a.iter_mut()).zip(b.iter_mut()).zip(c.iter_mut())
    {
        (*a, *b, *c) = (px[0], px[1], px[2]);
    }
}

fn deinterleave_4_scalar<T: Copy>(
    src: &[T],
    a: &mut [T],
    b: &mut [T],
    c: &mut [T],
    d: &mut [T],
) {
    let planes = a.iter_mut().zip(b.iter_mut()).zip(c.iter_mut()).zip(d.iter_mut());
    for (px, (((a, b), c), d)) in src.as_chunks::<4>().0.iter().zip(planes) {
        (*a, *b, *c, *d) = (px[0], px[1], px[2], px[3]);
    }
}

fn interleave_2_scalar<T: Copy>(a: &[T], b: &[T], dst: &mut [T]) {
    for ((px, &a), &b) in dst.as_chunks_mut::<2>().0.iter_mut().zip(a.iter()).zip(b.iter()) {
        *px = [a, b];
    }
}

fn interleave_3_scalar<T: Copy>(a: &[T], b: &[T], c: &[T], dst: &mut [T]) {
    for (((px, &a), &b), &c) in
        dst.as_chunks_mut::<3>().0.iter_mut().zip(a.iter()).zip(b.iter()).zip(c.iter())
    {
        *px = [a, b, c];
    }
}

fn interleave_4_scalar<T: Copy>(a: &[T], b: &[T], c: &[T], d: &[T], dst: &mut [T]) {
    let planes = a.iter().zip(b.iter()).zip(c.iter()).zip(d.iter());
    for (px, (((&a, &b), &c), &d)) in dst.as_chunks_mut::<4>().0.iter_mut().zip(planes) {
        *px = [a, b, c, d];
    }
}

// ---------------------------------------------------------------------------
// aarch64 NEON
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
mod neon {
    use std::arch::aarch64::*;

    pub(super) fn deinterleave_u8_2(src: &[u8], a: &mut [u8], b: &mut [u8]) -> usize {
        let whole = a.len() & !15;
        let (sp, ap, bp) = (src.as_ptr(), a.as_mut_ptr(), b.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: NEON is baseline on aarch64; i + 16 <= a.len() so all
            // slice accesses (32 bytes of src, 16 bytes of a and b) are in bounds.
            unsafe {
                let v = vld2q_u8(sp.add(i * 2));
                vst1q_u8(ap.add(i), v.0);
                vst1q_u8(bp.add(i), v.1);
            }
            i += 16;
        }
        whole
    }

    pub(super) fn deinterleave_u8_3(src: &[u8], a: &mut [u8], b: &mut [u8], c: &mut [u8]) -> usize {
        let whole = a.len() & !15;
        let (sp, ap, bp, cp) = (src.as_ptr(), a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: NEON is baseline on aarch64; i + 16 <= a.len() so 48 bytes
            // of src and 16 bytes of each output plane are in bounds.
            unsafe {
                let v = vld3q_u8(sp.add(i * 3));
                vst1q_u8(ap.add(i), v.0);
                vst1q_u8(bp.add(i), v.1);
                vst1q_u8(cp.add(i), v.2);
            }
            i += 16;
        }
        whole
    }

    pub(super) fn deinterleave_u8_4(
        src: &[u8],
        a: &mut [u8],
        b: &mut [u8],
        c: &mut [u8],
        d: &mut [u8],
    ) -> usize {
        let whole = a.len() & !15;
        let (sp, ap, bp, cp, dp) =
            (src.as_ptr(), a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), d.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: NEON is baseline on aarch64; i + 16 <= a.len() so 64 bytes
            // of src and 16 bytes of each output plane are in bounds.
            unsafe {
                let v = vld4q_u8(sp.add(i * 4));
                vst1q_u8(ap.add(i), v.0);
                vst1q_u8(bp.add(i), v.1);
                vst1q_u8(cp.add(i), v.2);
                vst1q_u8(dp.add(i), v.3);
            }
            i += 16;
        }
        whole
    }

    pub(super) fn interleave_u8_2(a: &[u8], b: &[u8], dst: &mut [u8]) -> usize {
        let whole = a.len() & !15;
        let (ap, bp, dp) = (a.as_ptr(), b.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: NEON is baseline on aarch64; i + 16 <= a.len() so 16 bytes
            // of each input plane and 32 bytes of dst are in bounds.
            unsafe {
                let v = uint8x16x2_t(vld1q_u8(ap.add(i)), vld1q_u8(bp.add(i)));
                vst2q_u8(dp.add(i * 2), v);
            }
            i += 16;
        }
        whole
    }

    pub(super) fn interleave_u8_3(a: &[u8], b: &[u8], c: &[u8], dst: &mut [u8]) -> usize {
        let whole = a.len() & !15;
        let (ap, bp, cp, dp) = (a.as_ptr(), b.as_ptr(), c.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: NEON is baseline on aarch64; i + 16 <= a.len() so 16 bytes
            // of each input plane and 48 bytes of dst are in bounds.
            unsafe {
                let v = uint8x16x3_t(vld1q_u8(ap.add(i)), vld1q_u8(bp.add(i)), vld1q_u8(cp.add(i)));
                vst3q_u8(dp.add(i * 3), v);
            }
            i += 16;
        }
        whole
    }

    pub(super) fn interleave_u8_4(a: &[u8], b: &[u8], c: &[u8], d: &[u8], dst: &mut [u8]) -> usize {
        let whole = a.len() & !15;
        let (ap, bp, cp, dp, out) =
            (a.as_ptr(), b.as_ptr(), c.as_ptr(), d.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: NEON is baseline on aarch64; i + 16 <= a.len() so 16 bytes
            // of each input plane and 64 bytes of dst are in bounds.
            unsafe {
                let v = uint8x16x4_t(
                    vld1q_u8(ap.add(i)),
                    vld1q_u8(bp.add(i)),
                    vld1q_u8(cp.add(i)),
                    vld1q_u8(dp.add(i)),
                );
                vst4q_u8(out.add(i * 4), v);
            }
            i += 16;
        }
        whole
    }

    pub(super) fn deinterleave_u16_2(src: &[u16], a: &mut [u16], b: &mut [u16]) -> usize {
        let whole = a.len() & !7;
        let (sp, ap, bp) = (src.as_ptr(), a.as_mut_ptr(), b.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: NEON is baseline on aarch64; i + 8 <= a.len() so 16 u16s
            // of src and 8 u16s of each output plane are in bounds.
            unsafe {
                let v = vld2q_u16(sp.add(i * 2));
                vst1q_u16(ap.add(i), v.0);
                vst1q_u16(bp.add(i), v.1);
            }
            i += 8;
        }
        whole
    }

    pub(super) fn deinterleave_u16_3(
        src: &[u16],
        a: &mut [u16],
        b: &mut [u16],
        c: &mut [u16],
    ) -> usize {
        let whole = a.len() & !7;
        let (sp, ap, bp, cp) = (src.as_ptr(), a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: NEON is baseline on aarch64; i + 8 <= a.len() so 24 u16s
            // of src and 8 u16s of each output plane are in bounds.
            unsafe {
                let v = vld3q_u16(sp.add(i * 3));
                vst1q_u16(ap.add(i), v.0);
                vst1q_u16(bp.add(i), v.1);
                vst1q_u16(cp.add(i), v.2);
            }
            i += 8;
        }
        whole
    }

    pub(super) fn deinterleave_u16_4(
        src: &[u16],
        a: &mut [u16],
        b: &mut [u16],
        c: &mut [u16],
        d: &mut [u16],
    ) -> usize {
        let whole = a.len() & !7;
        let (sp, ap, bp, cp, dp) =
            (src.as_ptr(), a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), d.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: NEON is baseline on aarch64; i + 8 <= a.len() so 32 u16s
            // of src and 8 u16s of each output plane are in bounds.
            unsafe {
                let v = vld4q_u16(sp.add(i * 4));
                vst1q_u16(ap.add(i), v.0);
                vst1q_u16(bp.add(i), v.1);
                vst1q_u16(cp.add(i), v.2);
                vst1q_u16(dp.add(i), v.3);
            }
            i += 8;
        }
        whole
    }

    pub(super) fn interleave_u16_2(a: &[u16], b: &[u16], dst: &mut [u16]) -> usize {
        let whole = a.len() & !7;
        let (ap, bp, dp) = (a.as_ptr(), b.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: NEON is baseline on aarch64; i + 8 <= a.len() so 8 u16s
            // of each input plane and 16 u16s of dst are in bounds.
            unsafe {
                let v = uint16x8x2_t(vld1q_u16(ap.add(i)), vld1q_u16(bp.add(i)));
                vst2q_u16(dp.add(i * 2), v);
            }
            i += 8;
        }
        whole
    }

    pub(super) fn interleave_u16_3(a: &[u16], b: &[u16], c: &[u16], dst: &mut [u16]) -> usize {
        let whole = a.len() & !7;
        let (ap, bp, cp, dp) = (a.as_ptr(), b.as_ptr(), c.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: NEON is baseline on aarch64; i + 8 <= a.len() so 8 u16s
            // of each input plane and 24 u16s of dst are in bounds.
            unsafe {
                let v =
                    uint16x8x3_t(vld1q_u16(ap.add(i)), vld1q_u16(bp.add(i)), vld1q_u16(cp.add(i)));
                vst3q_u16(dp.add(i * 3), v);
            }
            i += 8;
        }
        whole
    }

    pub(super) fn interleave_u16_4(
        a: &[u16],
        b: &[u16],
        c: &[u16],
        d: &[u16],
        dst: &mut [u16],
    ) -> usize {
        let whole = a.len() & !7;
        let (ap, bp, cp, dp, out) =
            (a.as_ptr(), b.as_ptr(), c.as_ptr(), d.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: NEON is baseline on aarch64; i + 8 <= a.len() so 8 u16s
            // of each input plane and 32 u16s of dst are in bounds.
            unsafe {
                let v = uint16x8x4_t(
                    vld1q_u16(ap.add(i)),
                    vld1q_u16(bp.add(i)),
                    vld1q_u16(cp.add(i)),
                    vld1q_u16(dp.add(i)),
                );
                vst4q_u16(out.add(i * 4), v);
            }
            i += 8;
        }
        whole
    }
}

// ---------------------------------------------------------------------------
// x86_64 AVX2 / SSSE3
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
mod x86 {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn mask128(m: [i8; 16]) -> __m128i {
        // SAFETY: SSE2 is baseline on x86_64; m is 16 bytes on the stack.
        unsafe { _mm_loadu_si128(m.as_ptr().cast()) }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn mask256(m: [i8; 16]) -> __m256i {
        // SAFETY: caller ensures AVX2; broadcast 128-bit lane mask to both halves.
        let lo = unsafe { mask128(m) };
        _mm256_broadcastsi128_si256(lo)
    }

    const DEINT_U8_2: [i8; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15];
    const DEINT_U8_4: [i8; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];
    const DEINT_U16_2: [i8; 16] = [0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15];
    const DEINT_U16_4: [i8; 16] = [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15];

    // 16 RGB u8 pixels = 48 bytes across 3 x 16-byte vectors.
    const R0_U8: [i8; 16] = [0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    const R1_U8: [i8; 16] = [-1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14, -1, -1, -1, -1, -1];
    const R2_U8: [i8; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 4, 7, 10, 13];
    const G0_U8: [i8; 16] = [1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    const G1_U8: [i8; 16] = [-1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1];
    const G2_U8: [i8; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14];
    const B0_U8: [i8; 16] = [2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    const B1_U8: [i8; 16] = [-1, -1, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1];
    const B2_U8: [i8; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15];

    const IR0_U8: [i8; 16] = [0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1, 5];
    const IG0_U8: [i8; 16] = [-1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1];
    const IB0_U8: [i8; 16] = [-1, -1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1];
    const IR1_U8: [i8; 16] = [-1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10, -1];
    const IG1_U8: [i8; 16] = [5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10];
    const IB1_U8: [i8; 16] = [-1, 5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1];
    const IR2_U8: [i8; 16] = [-1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1, -1];
    const IG2_U8: [i8; 16] = [-1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1];
    const IB2_U8: [i8; 16] = [10, -1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15];

    // 8 RGB u16 pixels = 48 bytes across 3 x 16-byte vectors.
    const R0_U16: [i8; 16] = [0, 1, 6, 7, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    const R1_U16: [i8; 16] = [-1, -1, -1, -1, -1, -1, 2, 3, 8, 9, 14, 15, -1, -1, -1, -1];
    const R2_U16: [i8; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 5, 10, 11];
    const G0_U16: [i8; 16] = [2, 3, 8, 9, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    const G1_U16: [i8; 16] = [-1, -1, -1, -1, -1, -1, 4, 5, 10, 11, -1, -1, -1, -1, -1, -1];
    const G2_U16: [i8; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 6, 7, 12, 13];
    const B0_U16: [i8; 16] = [4, 5, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    const B1_U16: [i8; 16] = [-1, -1, -1, -1, 0, 1, 6, 7, 12, 13, -1, -1, -1, -1, -1, -1];
    const B2_U16: [i8; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 3, 8, 9, 14, 15];

    const IR0_U16: [i8; 16] = [0, 1, -1, -1, -1, -1, 2, 3, -1, -1, -1, -1, 4, 5, -1, -1];
    const IG0_U16: [i8; 16] = [-1, -1, 0, 1, -1, -1, -1, -1, 2, 3, -1, -1, -1, -1, 4, 5];
    const IB0_U16: [i8; 16] = [-1, -1, -1, -1, 0, 1, -1, -1, -1, -1, 2, 3, -1, -1, -1, -1];
    const IR1_U16: [i8; 16] = [-1, -1, 6, 7, -1, -1, -1, -1, 8, 9, -1, -1, -1, -1, 10, 11];
    const IG1_U16: [i8; 16] = [-1, -1, -1, -1, 6, 7, -1, -1, -1, -1, 8, 9, -1, -1, -1, -1];
    const IB1_U16: [i8; 16] = [4, 5, -1, -1, -1, -1, 6, 7, -1, -1, -1, -1, 8, 9, -1, -1];
    const IR2_U16: [i8; 16] = [-1, -1, -1, -1, 12, 13, -1, -1, -1, -1, 14, 15, -1, -1, -1, -1];
    const IG2_U16: [i8; 16] = [10, 11, -1, -1, -1, -1, 12, 13, -1, -1, -1, -1, 14, 15, -1, -1];
    const IB2_U16: [i8; 16] = [-1, -1, 10, 11, -1, -1, -1, -1, 12, 13, -1, -1, -1, -1, 14, 15];

    pub(super) fn deinterleave_u8_2(src: &[u8], a: &mut [u8], b: &mut [u8]) -> usize {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above.
            let done = unsafe { deinterleave_u8_2_avx2(src, a, b) };
            let tail = unsafe { deinterleave_u8_2_ssse3(&src[done * 2..], &mut a[done..], &mut b[done..]) };
            done + tail
        } else if is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 checked above.
            unsafe { deinterleave_u8_2_ssse3(src, a, b) }
        } else {
            0
        }
    }

    pub(super) fn deinterleave_u8_3(src: &[u8], a: &mut [u8], b: &mut [u8], c: &mut [u8]) -> usize {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above.
            let done = unsafe { deinterleave_u8_3_avx2(src, a, b, c) };
            let tail = unsafe {
                deinterleave_u8_3_ssse3(&src[done * 3..], &mut a[done..], &mut b[done..], &mut c[done..])
            };
            done + tail
        } else if is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 checked above.
            unsafe { deinterleave_u8_3_ssse3(src, a, b, c) }
        } else {
            0
        }
    }

    pub(super) fn deinterleave_u8_4(
        src: &[u8],
        a: &mut [u8],
        b: &mut [u8],
        c: &mut [u8],
        d: &mut [u8],
    ) -> usize {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above.
            let done = unsafe { deinterleave_u8_4_avx2(src, a, b, c, d) };
            let tail = unsafe {
                deinterleave_u8_4_ssse3(
                    &src[done * 4..],
                    &mut a[done..],
                    &mut b[done..],
                    &mut c[done..],
                    &mut d[done..],
                )
            };
            done + tail
        } else if is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 checked above.
            unsafe { deinterleave_u8_4_ssse3(src, a, b, c, d) }
        } else {
            0
        }
    }

    pub(super) fn interleave_u8_2(a: &[u8], b: &[u8], dst: &mut [u8]) -> usize {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above.
            let done = unsafe { interleave_u8_2_avx2(a, b, dst) };
            let tail = interleave_u8_2_sse2(&a[done..], &b[done..], &mut dst[done * 2..]);
            done + tail
        } else {
            interleave_u8_2_sse2(a, b, dst)
        }
    }

    pub(super) fn interleave_u8_3(a: &[u8], b: &[u8], c: &[u8], dst: &mut [u8]) -> usize {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above.
            let done = unsafe { interleave_u8_3_avx2(a, b, c, dst) };
            let tail = unsafe {
                interleave_u8_3_ssse3(&a[done..], &b[done..], &c[done..], &mut dst[done * 3..])
            };
            done + tail
        } else if is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 checked above.
            unsafe { interleave_u8_3_ssse3(a, b, c, dst) }
        } else {
            0
        }
    }

    pub(super) fn interleave_u8_4(a: &[u8], b: &[u8], c: &[u8], d: &[u8], dst: &mut [u8]) -> usize {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above.
            let done = unsafe { interleave_u8_4_avx2(a, b, c, d, dst) };
            let tail = interleave_u8_4_sse2(
                &a[done..],
                &b[done..],
                &c[done..],
                &d[done..],
                &mut dst[done * 4..],
            );
            done + tail
        } else {
            interleave_u8_4_sse2(a, b, c, d, dst)
        }
    }

    pub(super) fn deinterleave_u16_2(src: &[u16], a: &mut [u16], b: &mut [u16]) -> usize {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above.
            let done = unsafe { deinterleave_u16_2_avx2(src, a, b) };
            let tail =
                unsafe { deinterleave_u16_2_ssse3(&src[done * 2..], &mut a[done..], &mut b[done..]) };
            done + tail
        } else if is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 checked above.
            unsafe { deinterleave_u16_2_ssse3(src, a, b) }
        } else {
            0
        }
    }

    pub(super) fn deinterleave_u16_3(
        src: &[u16],
        a: &mut [u16],
        b: &mut [u16],
        c: &mut [u16],
    ) -> usize {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above.
            let done = unsafe { deinterleave_u16_3_avx2(src, a, b, c) };
            let tail = unsafe {
                deinterleave_u16_3_ssse3(
                    &src[done * 3..],
                    &mut a[done..],
                    &mut b[done..],
                    &mut c[done..],
                )
            };
            done + tail
        } else if is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 checked above.
            unsafe { deinterleave_u16_3_ssse3(src, a, b, c) }
        } else {
            0
        }
    }

    pub(super) fn deinterleave_u16_4(
        src: &[u16],
        a: &mut [u16],
        b: &mut [u16],
        c: &mut [u16],
        d: &mut [u16],
    ) -> usize {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above.
            let done = unsafe { deinterleave_u16_4_avx2(src, a, b, c, d) };
            let tail = unsafe {
                deinterleave_u16_4_ssse3(
                    &src[done * 4..],
                    &mut a[done..],
                    &mut b[done..],
                    &mut c[done..],
                    &mut d[done..],
                )
            };
            done + tail
        } else if is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 checked above.
            unsafe { deinterleave_u16_4_ssse3(src, a, b, c, d) }
        } else {
            0
        }
    }

    pub(super) fn interleave_u16_2(a: &[u16], b: &[u16], dst: &mut [u16]) -> usize {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above.
            let done = unsafe { interleave_u16_2_avx2(a, b, dst) };
            let tail = interleave_u16_2_sse2(&a[done..], &b[done..], &mut dst[done * 2..]);
            done + tail
        } else {
            interleave_u16_2_sse2(a, b, dst)
        }
    }

    pub(super) fn interleave_u16_3(a: &[u16], b: &[u16], c: &[u16], dst: &mut [u16]) -> usize {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above.
            let done = unsafe { interleave_u16_3_avx2(a, b, c, dst) };
            let tail = unsafe {
                interleave_u16_3_ssse3(&a[done..], &b[done..], &c[done..], &mut dst[done * 3..])
            };
            done + tail
        } else if is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 checked above.
            unsafe { interleave_u16_3_ssse3(a, b, c, dst) }
        } else {
            0
        }
    }

    pub(super) fn interleave_u16_4(
        a: &[u16],
        b: &[u16],
        c: &[u16],
        d: &[u16],
        dst: &mut [u16],
    ) -> usize {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above.
            let done = unsafe { interleave_u16_4_avx2(a, b, c, d, dst) };
            let tail = interleave_u16_4_sse2(
                &a[done..],
                &b[done..],
                &c[done..],
                &d[done..],
                &mut dst[done * 4..],
            );
            done + tail
        } else {
            interleave_u16_4_sse2(a, b, c, d, dst)
        }
    }

    // ---- AVX2 implementations ----

    #[target_feature(enable = "avx2")]
    unsafe fn deinterleave_u8_2_avx2(src: &[u8], a: &mut [u8], b: &mut [u8]) -> usize {
        let whole = a.len() & !31;
        let shuf = unsafe { mask256(DEINT_U8_2) };
        let (sp, ap, bp) = (src.as_ptr(), a.as_mut_ptr(), b.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: i + 32 <= a.len() so 64 bytes of src and 32 bytes of a, b are in bounds.
            unsafe {
                let v0 = _mm256_loadu_si256(sp.add(i * 2).cast());
                let v1 = _mm256_loadu_si256(sp.add(i * 2 + 32).cast());
                let t0 = _mm256_shuffle_epi8(v0, shuf);
                let t1 = _mm256_shuffle_epi8(v1, shuf);
                let oa = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpacklo_epi64(t0, t1));
                let ob = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpackhi_epi64(t0, t1));
                _mm256_storeu_si256(ap.add(i).cast(), oa);
                _mm256_storeu_si256(bp.add(i).cast(), ob);
            }
            i += 32;
        }
        whole
    }

    #[target_feature(enable = "avx2")]
    unsafe fn deinterleave_u8_3_avx2(
        src: &[u8],
        a: &mut [u8],
        b: &mut [u8],
        c: &mut [u8],
    ) -> usize {
        let whole = a.len() & !31;
        let (mr0, mr1, mr2) = unsafe { (mask256(R0_U8), mask256(R1_U8), mask256(R2_U8)) };
        let (mg0, mg1, mg2) = unsafe { (mask256(G0_U8), mask256(G1_U8), mask256(G2_U8)) };
        let (mb0, mb1, mb2) = unsafe { (mask256(B0_U8), mask256(B1_U8), mask256(B2_U8)) };
        let (sp, ap, bp, cp) = (src.as_ptr(), a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: i + 32 <= a.len() so 96 bytes of src and 32 bytes of a, b, c are in bounds.
            unsafe {
                let m0 = _mm256_loadu_si256(sp.add(i * 3).cast());
                let m1 = _mm256_loadu_si256(sp.add(i * 3 + 32).cast());
                let m2 = _mm256_loadu_si256(sp.add(i * 3 + 64).cast());
                let v0 = _mm256_permute2x128_si256::<0x30>(m0, m1);
                let v1 = _mm256_permute2x128_si256::<0x21>(m0, m2);
                let v2 = _mm256_permute2x128_si256::<0x30>(m1, m2);
                let r = _mm256_or_si256(
                    _mm256_or_si256(_mm256_shuffle_epi8(v0, mr0), _mm256_shuffle_epi8(v1, mr1)),
                    _mm256_shuffle_epi8(v2, mr2),
                );
                let g = _mm256_or_si256(
                    _mm256_or_si256(_mm256_shuffle_epi8(v0, mg0), _mm256_shuffle_epi8(v1, mg1)),
                    _mm256_shuffle_epi8(v2, mg2),
                );
                let bl = _mm256_or_si256(
                    _mm256_or_si256(_mm256_shuffle_epi8(v0, mb0), _mm256_shuffle_epi8(v1, mb1)),
                    _mm256_shuffle_epi8(v2, mb2),
                );
                _mm256_storeu_si256(ap.add(i).cast(), r);
                _mm256_storeu_si256(bp.add(i).cast(), g);
                _mm256_storeu_si256(cp.add(i).cast(), bl);
            }
            i += 32;
        }
        whole
    }

    #[target_feature(enable = "avx2")]
    unsafe fn deinterleave_u8_4_avx2(
        src: &[u8],
        a: &mut [u8],
        b: &mut [u8],
        c: &mut [u8],
        d: &mut [u8],
    ) -> usize {
        let whole = a.len() & !31;
        let shuf = unsafe { mask256(DEINT_U8_4) };
        let (sp, ap, bp, cp, dp) =
            (src.as_ptr(), a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), d.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: i + 32 <= a.len() so 128 bytes of src and 32 bytes per plane are in bounds.
            unsafe {
                let v0 = _mm256_loadu_si256(sp.add(i * 4).cast());
                let v1 = _mm256_loadu_si256(sp.add(i * 4 + 32).cast());
                let v2 = _mm256_loadu_si256(sp.add(i * 4 + 64).cast());
                let v3 = _mm256_loadu_si256(sp.add(i * 4 + 96).cast());
                let p0 = _mm256_permute2x128_si256::<0x20>(v0, v2);
                let p1 = _mm256_permute2x128_si256::<0x31>(v0, v2);
                let p2 = _mm256_permute2x128_si256::<0x20>(v1, v3);
                let p3 = _mm256_permute2x128_si256::<0x31>(v1, v3);
                let t0 = _mm256_shuffle_epi8(p0, shuf);
                let t1 = _mm256_shuffle_epi8(p1, shuf);
                let t2 = _mm256_shuffle_epi8(p2, shuf);
                let t3 = _mm256_shuffle_epi8(p3, shuf);
                let u0 = _mm256_unpacklo_epi32(t0, t1);
                let u1 = _mm256_unpackhi_epi32(t0, t1);
                let u2 = _mm256_unpacklo_epi32(t2, t3);
                let u3 = _mm256_unpackhi_epi32(t2, t3);
                _mm256_storeu_si256(ap.add(i).cast(), _mm256_unpacklo_epi64(u0, u2));
                _mm256_storeu_si256(bp.add(i).cast(), _mm256_unpackhi_epi64(u0, u2));
                _mm256_storeu_si256(cp.add(i).cast(), _mm256_unpacklo_epi64(u1, u3));
                _mm256_storeu_si256(dp.add(i).cast(), _mm256_unpackhi_epi64(u1, u3));
            }
            i += 32;
        }
        whole
    }

    #[target_feature(enable = "avx2")]
    unsafe fn interleave_u8_2_avx2(a: &[u8], b: &[u8], dst: &mut [u8]) -> usize {
        let whole = a.len() & !31;
        let (ap, bp, dp) = (a.as_ptr(), b.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: i + 32 <= a.len() so 32 bytes of a, b and 64 bytes of dst are in bounds.
            unsafe {
                let va = _mm256_loadu_si256(ap.add(i).cast());
                let vb = _mm256_loadu_si256(bp.add(i).cast());
                let lo = _mm256_unpacklo_epi8(va, vb);
                let hi = _mm256_unpackhi_epi8(va, vb);
                _mm256_storeu_si256(dp.add(i * 2).cast(), _mm256_permute2x128_si256::<0x20>(lo, hi));
                _mm256_storeu_si256(
                    dp.add(i * 2 + 32).cast(),
                    _mm256_permute2x128_si256::<0x31>(lo, hi),
                );
            }
            i += 32;
        }
        whole
    }

    #[target_feature(enable = "avx2")]
    unsafe fn interleave_u8_3_avx2(a: &[u8], b: &[u8], c: &[u8], dst: &mut [u8]) -> usize {
        let whole = a.len() & !31;
        let (mr0, mg0, mb0) = unsafe { (mask256(IR0_U8), mask256(IG0_U8), mask256(IB0_U8)) };
        let (mr1, mg1, mb1) = unsafe { (mask256(IR1_U8), mask256(IG1_U8), mask256(IB1_U8)) };
        let (mr2, mg2, mb2) = unsafe { (mask256(IR2_U8), mask256(IG2_U8), mask256(IB2_U8)) };
        let (ap, bp, cp, dp) = (a.as_ptr(), b.as_ptr(), c.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: i + 32 <= a.len() so 32 bytes per plane and 96 bytes of dst are in bounds.
            unsafe {
                let r = _mm256_loadu_si256(ap.add(i).cast());
                let g = _mm256_loadu_si256(bp.add(i).cast());
                let bl = _mm256_loadu_si256(cp.add(i).cast());
                let v0 = _mm256_or_si256(
                    _mm256_or_si256(_mm256_shuffle_epi8(r, mr0), _mm256_shuffle_epi8(g, mg0)),
                    _mm256_shuffle_epi8(bl, mb0),
                );
                let v1 = _mm256_or_si256(
                    _mm256_or_si256(_mm256_shuffle_epi8(r, mr1), _mm256_shuffle_epi8(g, mg1)),
                    _mm256_shuffle_epi8(bl, mb1),
                );
                let v2 = _mm256_or_si256(
                    _mm256_or_si256(_mm256_shuffle_epi8(r, mr2), _mm256_shuffle_epi8(g, mg2)),
                    _mm256_shuffle_epi8(bl, mb2),
                );
                _mm256_storeu_si256(dp.add(i * 3).cast(), _mm256_permute2x128_si256::<0x20>(v0, v1));
                _mm256_storeu_si256(
                    dp.add(i * 3 + 32).cast(),
                    _mm256_permute2x128_si256::<0x30>(v2, v0),
                );
                _mm256_storeu_si256(
                    dp.add(i * 3 + 64).cast(),
                    _mm256_permute2x128_si256::<0x31>(v1, v2),
                );
            }
            i += 32;
        }
        whole
    }

    #[target_feature(enable = "avx2")]
    unsafe fn interleave_u8_4_avx2(
        a: &[u8],
        b: &[u8],
        c: &[u8],
        d: &[u8],
        dst: &mut [u8],
    ) -> usize {
        let whole = a.len() & !31;
        let (ap, bp, cp, dp, out) =
            (a.as_ptr(), b.as_ptr(), c.as_ptr(), d.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: i + 32 <= a.len() so 32 bytes per plane and 128 bytes of dst are in bounds.
            unsafe {
                let vr = _mm256_loadu_si256(ap.add(i).cast());
                let vg = _mm256_loadu_si256(bp.add(i).cast());
                let vb = _mm256_loadu_si256(cp.add(i).cast());
                let va = _mm256_loadu_si256(dp.add(i).cast());
                let rg_lo = _mm256_unpacklo_epi8(vr, vg);
                let rg_hi = _mm256_unpackhi_epi8(vr, vg);
                let ba_lo = _mm256_unpacklo_epi8(vb, va);
                let ba_hi = _mm256_unpackhi_epi8(vb, va);
                let q0 = _mm256_unpacklo_epi16(rg_lo, ba_lo);
                let q1 = _mm256_unpackhi_epi16(rg_lo, ba_lo);
                let q2 = _mm256_unpacklo_epi16(rg_hi, ba_hi);
                let q3 = _mm256_unpackhi_epi16(rg_hi, ba_hi);
                _mm256_storeu_si256(
                    out.add(i * 4).cast(),
                    _mm256_permute2x128_si256::<0x20>(q0, q1),
                );
                _mm256_storeu_si256(
                    out.add(i * 4 + 32).cast(),
                    _mm256_permute2x128_si256::<0x20>(q2, q3),
                );
                _mm256_storeu_si256(
                    out.add(i * 4 + 64).cast(),
                    _mm256_permute2x128_si256::<0x31>(q0, q1),
                );
                _mm256_storeu_si256(
                    out.add(i * 4 + 96).cast(),
                    _mm256_permute2x128_si256::<0x31>(q2, q3),
                );
            }
            i += 32;
        }
        whole
    }

    #[target_feature(enable = "avx2")]
    unsafe fn deinterleave_u16_2_avx2(src: &[u16], a: &mut [u16], b: &mut [u16]) -> usize {
        let whole = a.len() & !15;
        let shuf = unsafe { mask256(DEINT_U16_2) };
        let (sp, ap, bp) = (src.as_ptr(), a.as_mut_ptr(), b.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: i + 16 <= a.len() so 32 u16s of src and 16 u16s of a, b are in bounds.
            unsafe {
                let v0 = _mm256_loadu_si256(sp.add(i * 2).cast());
                let v1 = _mm256_loadu_si256(sp.add(i * 2 + 16).cast());
                let t0 = _mm256_shuffle_epi8(v0, shuf);
                let t1 = _mm256_shuffle_epi8(v1, shuf);
                let oa = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpacklo_epi64(t0, t1));
                let ob = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpackhi_epi64(t0, t1));
                _mm256_storeu_si256(ap.add(i).cast(), oa);
                _mm256_storeu_si256(bp.add(i).cast(), ob);
            }
            i += 16;
        }
        whole
    }

    #[target_feature(enable = "avx2")]
    unsafe fn deinterleave_u16_3_avx2(
        src: &[u16],
        a: &mut [u16],
        b: &mut [u16],
        c: &mut [u16],
    ) -> usize {
        let whole = a.len() & !15;
        let (mr0, mr1, mr2) = unsafe { (mask256(R0_U16), mask256(R1_U16), mask256(R2_U16)) };
        let (mg0, mg1, mg2) = unsafe { (mask256(G0_U16), mask256(G1_U16), mask256(G2_U16)) };
        let (mb0, mb1, mb2) = unsafe { (mask256(B0_U16), mask256(B1_U16), mask256(B2_U16)) };
        let (sp, ap, bp, cp) = (src.as_ptr(), a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: i + 16 <= a.len() so 48 u16s (96 bytes) of src and 16 u16s per plane are in bounds.
            unsafe {
                let m0 = _mm256_loadu_si256(sp.add(i * 3).cast());
                let m1 = _mm256_loadu_si256(sp.add(i * 3 + 16).cast());
                let m2 = _mm256_loadu_si256(sp.add(i * 3 + 32).cast());
                let v0 = _mm256_permute2x128_si256::<0x30>(m0, m1);
                let v1 = _mm256_permute2x128_si256::<0x21>(m0, m2);
                let v2 = _mm256_permute2x128_si256::<0x30>(m1, m2);
                let r = _mm256_or_si256(
                    _mm256_or_si256(_mm256_shuffle_epi8(v0, mr0), _mm256_shuffle_epi8(v1, mr1)),
                    _mm256_shuffle_epi8(v2, mr2),
                );
                let g = _mm256_or_si256(
                    _mm256_or_si256(_mm256_shuffle_epi8(v0, mg0), _mm256_shuffle_epi8(v1, mg1)),
                    _mm256_shuffle_epi8(v2, mg2),
                );
                let bl = _mm256_or_si256(
                    _mm256_or_si256(_mm256_shuffle_epi8(v0, mb0), _mm256_shuffle_epi8(v1, mb1)),
                    _mm256_shuffle_epi8(v2, mb2),
                );
                _mm256_storeu_si256(ap.add(i).cast(), r);
                _mm256_storeu_si256(bp.add(i).cast(), g);
                _mm256_storeu_si256(cp.add(i).cast(), bl);
            }
            i += 16;
        }
        whole
    }

    #[target_feature(enable = "avx2")]
    unsafe fn deinterleave_u16_4_avx2(
        src: &[u16],
        a: &mut [u16],
        b: &mut [u16],
        c: &mut [u16],
        d: &mut [u16],
    ) -> usize {
        let whole = a.len() & !15;
        let shuf = unsafe { mask256(DEINT_U16_4) };
        let (sp, ap, bp, cp, dp) =
            (src.as_ptr(), a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), d.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: i + 16 <= a.len() so 64 u16s of src and 16 u16s per plane are in bounds.
            unsafe {
                let v0 = _mm256_loadu_si256(sp.add(i * 4).cast());
                let v1 = _mm256_loadu_si256(sp.add(i * 4 + 16).cast());
                let v2 = _mm256_loadu_si256(sp.add(i * 4 + 32).cast());
                let v3 = _mm256_loadu_si256(sp.add(i * 4 + 48).cast());
                let p0 = _mm256_permute2x128_si256::<0x20>(v0, v2);
                let p1 = _mm256_permute2x128_si256::<0x31>(v0, v2);
                let p2 = _mm256_permute2x128_si256::<0x20>(v1, v3);
                let p3 = _mm256_permute2x128_si256::<0x31>(v1, v3);
                let t0 = _mm256_shuffle_epi8(p0, shuf);
                let t1 = _mm256_shuffle_epi8(p1, shuf);
                let t2 = _mm256_shuffle_epi8(p2, shuf);
                let t3 = _mm256_shuffle_epi8(p3, shuf);
                let u0 = _mm256_unpacklo_epi32(t0, t1);
                let u1 = _mm256_unpackhi_epi32(t0, t1);
                let u2 = _mm256_unpacklo_epi32(t2, t3);
                let u3 = _mm256_unpackhi_epi32(t2, t3);
                _mm256_storeu_si256(ap.add(i).cast(), _mm256_unpacklo_epi64(u0, u2));
                _mm256_storeu_si256(bp.add(i).cast(), _mm256_unpackhi_epi64(u0, u2));
                _mm256_storeu_si256(cp.add(i).cast(), _mm256_unpacklo_epi64(u1, u3));
                _mm256_storeu_si256(dp.add(i).cast(), _mm256_unpackhi_epi64(u1, u3));
            }
            i += 16;
        }
        whole
    }

    #[target_feature(enable = "avx2")]
    unsafe fn interleave_u16_2_avx2(a: &[u16], b: &[u16], dst: &mut [u16]) -> usize {
        let whole = a.len() & !15;
        let (ap, bp, dp) = (a.as_ptr(), b.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: i + 16 <= a.len() so 16 u16s per plane and 32 u16s of dst are in bounds.
            unsafe {
                let va = _mm256_loadu_si256(ap.add(i).cast());
                let vb = _mm256_loadu_si256(bp.add(i).cast());
                let lo = _mm256_unpacklo_epi16(va, vb);
                let hi = _mm256_unpackhi_epi16(va, vb);
                _mm256_storeu_si256(dp.add(i * 2).cast(), _mm256_permute2x128_si256::<0x20>(lo, hi));
                _mm256_storeu_si256(
                    dp.add(i * 2 + 16).cast(),
                    _mm256_permute2x128_si256::<0x31>(lo, hi),
                );
            }
            i += 16;
        }
        whole
    }

    #[target_feature(enable = "avx2")]
    unsafe fn interleave_u16_3_avx2(a: &[u16], b: &[u16], c: &[u16], dst: &mut [u16]) -> usize {
        let whole = a.len() & !15;
        let (mr0, mg0, mb0) = unsafe { (mask256(IR0_U16), mask256(IG0_U16), mask256(IB0_U16)) };
        let (mr1, mg1, mb1) = unsafe { (mask256(IR1_U16), mask256(IG1_U16), mask256(IB1_U16)) };
        let (mr2, mg2, mb2) = unsafe { (mask256(IR2_U16), mask256(IG2_U16), mask256(IB2_U16)) };
        let (ap, bp, cp, dp) = (a.as_ptr(), b.as_ptr(), c.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: i + 16 <= a.len() so 16 u16s per plane and 48 u16s of dst are in bounds.
            unsafe {
                let r = _mm256_loadu_si256(ap.add(i).cast());
                let g = _mm256_loadu_si256(bp.add(i).cast());
                let bl = _mm256_loadu_si256(cp.add(i).cast());
                let v0 = _mm256_or_si256(
                    _mm256_or_si256(_mm256_shuffle_epi8(r, mr0), _mm256_shuffle_epi8(g, mg0)),
                    _mm256_shuffle_epi8(bl, mb0),
                );
                let v1 = _mm256_or_si256(
                    _mm256_or_si256(_mm256_shuffle_epi8(r, mr1), _mm256_shuffle_epi8(g, mg1)),
                    _mm256_shuffle_epi8(bl, mb1),
                );
                let v2 = _mm256_or_si256(
                    _mm256_or_si256(_mm256_shuffle_epi8(r, mr2), _mm256_shuffle_epi8(g, mg2)),
                    _mm256_shuffle_epi8(bl, mb2),
                );
                _mm256_storeu_si256(dp.add(i * 3).cast(), _mm256_permute2x128_si256::<0x20>(v0, v1));
                _mm256_storeu_si256(
                    dp.add(i * 3 + 16).cast(),
                    _mm256_permute2x128_si256::<0x30>(v2, v0),
                );
                _mm256_storeu_si256(
                    dp.add(i * 3 + 32).cast(),
                    _mm256_permute2x128_si256::<0x31>(v1, v2),
                );
            }
            i += 16;
        }
        whole
    }

    #[target_feature(enable = "avx2")]
    unsafe fn interleave_u16_4_avx2(
        a: &[u16],
        b: &[u16],
        c: &[u16],
        d: &[u16],
        dst: &mut [u16],
    ) -> usize {
        let whole = a.len() & !15;
        let (ap, bp, cp, dp, out) =
            (a.as_ptr(), b.as_ptr(), c.as_ptr(), d.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: i + 16 <= a.len() so 16 u16s per plane and 64 u16s of dst are in bounds.
            unsafe {
                let vr = _mm256_loadu_si256(ap.add(i).cast());
                let vg = _mm256_loadu_si256(bp.add(i).cast());
                let vb = _mm256_loadu_si256(cp.add(i).cast());
                let va = _mm256_loadu_si256(dp.add(i).cast());
                let rg_lo = _mm256_unpacklo_epi16(vr, vg);
                let rg_hi = _mm256_unpackhi_epi16(vr, vg);
                let ba_lo = _mm256_unpacklo_epi16(vb, va);
                let ba_hi = _mm256_unpackhi_epi16(vb, va);
                let q0 = _mm256_unpacklo_epi32(rg_lo, ba_lo);
                let q1 = _mm256_unpackhi_epi32(rg_lo, ba_lo);
                let q2 = _mm256_unpacklo_epi32(rg_hi, ba_hi);
                let q3 = _mm256_unpackhi_epi32(rg_hi, ba_hi);
                _mm256_storeu_si256(
                    out.add(i * 4).cast(),
                    _mm256_permute2x128_si256::<0x20>(q0, q1),
                );
                _mm256_storeu_si256(
                    out.add(i * 4 + 16).cast(),
                    _mm256_permute2x128_si256::<0x20>(q2, q3),
                );
                _mm256_storeu_si256(
                    out.add(i * 4 + 32).cast(),
                    _mm256_permute2x128_si256::<0x31>(q0, q1),
                );
                _mm256_storeu_si256(
                    out.add(i * 4 + 48).cast(),
                    _mm256_permute2x128_si256::<0x31>(q2, q3),
                );
            }
            i += 16;
        }
        whole
    }

    // ---- SSSE3 / SSE2 implementations (also handle 16/8-px tails after AVX2) ----

    #[target_feature(enable = "ssse3")]
    unsafe fn deinterleave_u8_2_ssse3(src: &[u8], a: &mut [u8], b: &mut [u8]) -> usize {
        let whole = a.len() & !15;
        let shuf = unsafe { mask128(DEINT_U8_2) };
        let (sp, ap, bp) = (src.as_ptr(), a.as_mut_ptr(), b.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: i + 16 <= a.len() so 32 bytes of src and 16 bytes of a, b are in bounds.
            unsafe {
                let v0 = _mm_loadu_si128(sp.add(i * 2).cast());
                let v1 = _mm_loadu_si128(sp.add(i * 2 + 16).cast());
                let t0 = _mm_shuffle_epi8(v0, shuf);
                let t1 = _mm_shuffle_epi8(v1, shuf);
                _mm_storeu_si128(ap.add(i).cast(), _mm_unpacklo_epi64(t0, t1));
                _mm_storeu_si128(bp.add(i).cast(), _mm_unpackhi_epi64(t0, t1));
            }
            i += 16;
        }
        whole
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn deinterleave_u8_3_ssse3(
        src: &[u8],
        a: &mut [u8],
        b: &mut [u8],
        c: &mut [u8],
    ) -> usize {
        let whole = a.len() & !15;
        let (mr0, mr1, mr2) = unsafe { (mask128(R0_U8), mask128(R1_U8), mask128(R2_U8)) };
        let (mg0, mg1, mg2) = unsafe { (mask128(G0_U8), mask128(G1_U8), mask128(G2_U8)) };
        let (mb0, mb1, mb2) = unsafe { (mask128(B0_U8), mask128(B1_U8), mask128(B2_U8)) };
        let (sp, ap, bp, cp) = (src.as_ptr(), a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: i + 16 <= a.len() so 48 bytes of src and 16 bytes per plane are in bounds.
            unsafe {
                let v0 = _mm_loadu_si128(sp.add(i * 3).cast());
                let v1 = _mm_loadu_si128(sp.add(i * 3 + 16).cast());
                let v2 = _mm_loadu_si128(sp.add(i * 3 + 32).cast());
                let r = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(v0, mr0), _mm_shuffle_epi8(v1, mr1)),
                    _mm_shuffle_epi8(v2, mr2),
                );
                let g = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(v0, mg0), _mm_shuffle_epi8(v1, mg1)),
                    _mm_shuffle_epi8(v2, mg2),
                );
                let bl = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(v0, mb0), _mm_shuffle_epi8(v1, mb1)),
                    _mm_shuffle_epi8(v2, mb2),
                );
                _mm_storeu_si128(ap.add(i).cast(), r);
                _mm_storeu_si128(bp.add(i).cast(), g);
                _mm_storeu_si128(cp.add(i).cast(), bl);
            }
            i += 16;
        }
        whole
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn deinterleave_u8_4_ssse3(
        src: &[u8],
        a: &mut [u8],
        b: &mut [u8],
        c: &mut [u8],
        d: &mut [u8],
    ) -> usize {
        let whole = a.len() & !15;
        let shuf = unsafe { mask128(DEINT_U8_4) };
        let (sp, ap, bp, cp, dp) =
            (src.as_ptr(), a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), d.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: i + 16 <= a.len() so 64 bytes of src and 16 bytes per plane are in bounds.
            unsafe {
                let t0 = _mm_shuffle_epi8(_mm_loadu_si128(sp.add(i * 4).cast()), shuf);
                let t1 = _mm_shuffle_epi8(_mm_loadu_si128(sp.add(i * 4 + 16).cast()), shuf);
                let t2 = _mm_shuffle_epi8(_mm_loadu_si128(sp.add(i * 4 + 32).cast()), shuf);
                let t3 = _mm_shuffle_epi8(_mm_loadu_si128(sp.add(i * 4 + 48).cast()), shuf);
                let u0 = _mm_unpacklo_epi32(t0, t1);
                let u1 = _mm_unpackhi_epi32(t0, t1);
                let u2 = _mm_unpacklo_epi32(t2, t3);
                let u3 = _mm_unpackhi_epi32(t2, t3);
                _mm_storeu_si128(ap.add(i).cast(), _mm_unpacklo_epi64(u0, u2));
                _mm_storeu_si128(bp.add(i).cast(), _mm_unpackhi_epi64(u0, u2));
                _mm_storeu_si128(cp.add(i).cast(), _mm_unpacklo_epi64(u1, u3));
                _mm_storeu_si128(dp.add(i).cast(), _mm_unpackhi_epi64(u1, u3));
            }
            i += 16;
        }
        whole
    }

    fn interleave_u8_2_sse2(a: &[u8], b: &[u8], dst: &mut [u8]) -> usize {
        let whole = a.len() & !15;
        let (ap, bp, dp) = (a.as_ptr(), b.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: SSE2 is baseline on x86_64; i + 16 <= a.len().
            unsafe {
                let va = _mm_loadu_si128(ap.add(i).cast());
                let vb = _mm_loadu_si128(bp.add(i).cast());
                _mm_storeu_si128(dp.add(i * 2).cast(), _mm_unpacklo_epi8(va, vb));
                _mm_storeu_si128(dp.add(i * 2 + 16).cast(), _mm_unpackhi_epi8(va, vb));
            }
            i += 16;
        }
        whole
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn interleave_u8_3_ssse3(a: &[u8], b: &[u8], c: &[u8], dst: &mut [u8]) -> usize {
        let whole = a.len() & !15;
        let (mr0, mg0, mb0) = unsafe { (mask128(IR0_U8), mask128(IG0_U8), mask128(IB0_U8)) };
        let (mr1, mg1, mb1) = unsafe { (mask128(IR1_U8), mask128(IG1_U8), mask128(IB1_U8)) };
        let (mr2, mg2, mb2) = unsafe { (mask128(IR2_U8), mask128(IG2_U8), mask128(IB2_U8)) };
        let (ap, bp, cp, dp) = (a.as_ptr(), b.as_ptr(), c.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: i + 16 <= a.len() so 16 bytes per plane and 48 bytes of dst are in bounds.
            unsafe {
                let r = _mm_loadu_si128(ap.add(i).cast());
                let g = _mm_loadu_si128(bp.add(i).cast());
                let bl = _mm_loadu_si128(cp.add(i).cast());
                let v0 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(r, mr0), _mm_shuffle_epi8(g, mg0)),
                    _mm_shuffle_epi8(bl, mb0),
                );
                let v1 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(r, mr1), _mm_shuffle_epi8(g, mg1)),
                    _mm_shuffle_epi8(bl, mb1),
                );
                let v2 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(r, mr2), _mm_shuffle_epi8(g, mg2)),
                    _mm_shuffle_epi8(bl, mb2),
                );
                _mm_storeu_si128(dp.add(i * 3).cast(), v0);
                _mm_storeu_si128(dp.add(i * 3 + 16).cast(), v1);
                _mm_storeu_si128(dp.add(i * 3 + 32).cast(), v2);
            }
            i += 16;
        }
        whole
    }

    fn interleave_u8_4_sse2(a: &[u8], b: &[u8], c: &[u8], d: &[u8], dst: &mut [u8]) -> usize {
        let whole = a.len() & !15;
        let (ap, bp, cp, dp, out) =
            (a.as_ptr(), b.as_ptr(), c.as_ptr(), d.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: SSE2 is baseline on x86_64; i + 16 <= a.len().
            unsafe {
                let vr = _mm_loadu_si128(ap.add(i).cast());
                let vg = _mm_loadu_si128(bp.add(i).cast());
                let vb = _mm_loadu_si128(cp.add(i).cast());
                let va = _mm_loadu_si128(dp.add(i).cast());
                let rg_lo = _mm_unpacklo_epi8(vr, vg);
                let rg_hi = _mm_unpackhi_epi8(vr, vg);
                let ba_lo = _mm_unpacklo_epi8(vb, va);
                let ba_hi = _mm_unpackhi_epi8(vb, va);
                _mm_storeu_si128(out.add(i * 4).cast(), _mm_unpacklo_epi16(rg_lo, ba_lo));
                _mm_storeu_si128(out.add(i * 4 + 16).cast(), _mm_unpackhi_epi16(rg_lo, ba_lo));
                _mm_storeu_si128(out.add(i * 4 + 32).cast(), _mm_unpacklo_epi16(rg_hi, ba_hi));
                _mm_storeu_si128(out.add(i * 4 + 48).cast(), _mm_unpackhi_epi16(rg_hi, ba_hi));
            }
            i += 16;
        }
        whole
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn deinterleave_u16_2_ssse3(src: &[u16], a: &mut [u16], b: &mut [u16]) -> usize {
        let whole = a.len() & !7;
        let shuf = unsafe { mask128(DEINT_U16_2) };
        let (sp, ap, bp) = (src.as_ptr(), a.as_mut_ptr(), b.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: i + 8 <= a.len() so 16 u16s of src and 8 u16s of a, b are in bounds.
            unsafe {
                let t0 = _mm_shuffle_epi8(_mm_loadu_si128(sp.add(i * 2).cast()), shuf);
                let t1 = _mm_shuffle_epi8(_mm_loadu_si128(sp.add(i * 2 + 8).cast()), shuf);
                _mm_storeu_si128(ap.add(i).cast(), _mm_unpacklo_epi64(t0, t1));
                _mm_storeu_si128(bp.add(i).cast(), _mm_unpackhi_epi64(t0, t1));
            }
            i += 8;
        }
        whole
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn deinterleave_u16_3_ssse3(
        src: &[u16],
        a: &mut [u16],
        b: &mut [u16],
        c: &mut [u16],
    ) -> usize {
        let whole = a.len() & !7;
        let (mr0, mr1, mr2) = unsafe { (mask128(R0_U16), mask128(R1_U16), mask128(R2_U16)) };
        let (mg0, mg1, mg2) = unsafe { (mask128(G0_U16), mask128(G1_U16), mask128(G2_U16)) };
        let (mb0, mb1, mb2) = unsafe { (mask128(B0_U16), mask128(B1_U16), mask128(B2_U16)) };
        let (sp, ap, bp, cp) = (src.as_ptr(), a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: i + 8 <= a.len() so 24 u16s of src and 8 u16s per plane are in bounds.
            unsafe {
                let v0 = _mm_loadu_si128(sp.add(i * 3).cast());
                let v1 = _mm_loadu_si128(sp.add(i * 3 + 8).cast());
                let v2 = _mm_loadu_si128(sp.add(i * 3 + 16).cast());
                let r = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(v0, mr0), _mm_shuffle_epi8(v1, mr1)),
                    _mm_shuffle_epi8(v2, mr2),
                );
                let g = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(v0, mg0), _mm_shuffle_epi8(v1, mg1)),
                    _mm_shuffle_epi8(v2, mg2),
                );
                let bl = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(v0, mb0), _mm_shuffle_epi8(v1, mb1)),
                    _mm_shuffle_epi8(v2, mb2),
                );
                _mm_storeu_si128(ap.add(i).cast(), r);
                _mm_storeu_si128(bp.add(i).cast(), g);
                _mm_storeu_si128(cp.add(i).cast(), bl);
            }
            i += 8;
        }
        whole
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn deinterleave_u16_4_ssse3(
        src: &[u16],
        a: &mut [u16],
        b: &mut [u16],
        c: &mut [u16],
        d: &mut [u16],
    ) -> usize {
        let whole = a.len() & !7;
        let shuf = unsafe { mask128(DEINT_U16_4) };
        let (sp, ap, bp, cp, dp) =
            (src.as_ptr(), a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), d.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: i + 8 <= a.len() so 32 u16s of src and 8 u16s per plane are in bounds.
            unsafe {
                let t0 = _mm_shuffle_epi8(_mm_loadu_si128(sp.add(i * 4).cast()), shuf);
                let t1 = _mm_shuffle_epi8(_mm_loadu_si128(sp.add(i * 4 + 8).cast()), shuf);
                let t2 = _mm_shuffle_epi8(_mm_loadu_si128(sp.add(i * 4 + 16).cast()), shuf);
                let t3 = _mm_shuffle_epi8(_mm_loadu_si128(sp.add(i * 4 + 24).cast()), shuf);
                let u0 = _mm_unpacklo_epi32(t0, t1);
                let u1 = _mm_unpackhi_epi32(t0, t1);
                let u2 = _mm_unpacklo_epi32(t2, t3);
                let u3 = _mm_unpackhi_epi32(t2, t3);
                _mm_storeu_si128(ap.add(i).cast(), _mm_unpacklo_epi64(u0, u2));
                _mm_storeu_si128(bp.add(i).cast(), _mm_unpackhi_epi64(u0, u2));
                _mm_storeu_si128(cp.add(i).cast(), _mm_unpacklo_epi64(u1, u3));
                _mm_storeu_si128(dp.add(i).cast(), _mm_unpackhi_epi64(u1, u3));
            }
            i += 8;
        }
        whole
    }

    fn interleave_u16_2_sse2(a: &[u16], b: &[u16], dst: &mut [u16]) -> usize {
        let whole = a.len() & !7;
        let (ap, bp, dp) = (a.as_ptr(), b.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: SSE2 is baseline on x86_64; i + 8 <= a.len().
            unsafe {
                let va = _mm_loadu_si128(ap.add(i).cast());
                let vb = _mm_loadu_si128(bp.add(i).cast());
                _mm_storeu_si128(dp.add(i * 2).cast(), _mm_unpacklo_epi16(va, vb));
                _mm_storeu_si128(dp.add(i * 2 + 8).cast(), _mm_unpackhi_epi16(va, vb));
            }
            i += 8;
        }
        whole
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn interleave_u16_3_ssse3(a: &[u16], b: &[u16], c: &[u16], dst: &mut [u16]) -> usize {
        let whole = a.len() & !7;
        let (mr0, mg0, mb0) = unsafe { (mask128(IR0_U16), mask128(IG0_U16), mask128(IB0_U16)) };
        let (mr1, mg1, mb1) = unsafe { (mask128(IR1_U16), mask128(IG1_U16), mask128(IB1_U16)) };
        let (mr2, mg2, mb2) = unsafe { (mask128(IR2_U16), mask128(IG2_U16), mask128(IB2_U16)) };
        let (ap, bp, cp, dp) = (a.as_ptr(), b.as_ptr(), c.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: i + 8 <= a.len() so 8 u16s per plane and 24 u16s of dst are in bounds.
            unsafe {
                let r = _mm_loadu_si128(ap.add(i).cast());
                let g = _mm_loadu_si128(bp.add(i).cast());
                let bl = _mm_loadu_si128(cp.add(i).cast());
                let v0 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(r, mr0), _mm_shuffle_epi8(g, mg0)),
                    _mm_shuffle_epi8(bl, mb0),
                );
                let v1 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(r, mr1), _mm_shuffle_epi8(g, mg1)),
                    _mm_shuffle_epi8(bl, mb1),
                );
                let v2 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(r, mr2), _mm_shuffle_epi8(g, mg2)),
                    _mm_shuffle_epi8(bl, mb2),
                );
                _mm_storeu_si128(dp.add(i * 3).cast(), v0);
                _mm_storeu_si128(dp.add(i * 3 + 8).cast(), v1);
                _mm_storeu_si128(dp.add(i * 3 + 16).cast(), v2);
            }
            i += 8;
        }
        whole
    }

    fn interleave_u16_4_sse2(
        a: &[u16],
        b: &[u16],
        c: &[u16],
        d: &[u16],
        dst: &mut [u16],
    ) -> usize {
        let whole = a.len() & !7;
        let (ap, bp, cp, dp, out) =
            (a.as_ptr(), b.as_ptr(), c.as_ptr(), d.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i < whole {
            // SAFETY: SSE2 is baseline on x86_64; i + 8 <= a.len().
            unsafe {
                let vr = _mm_loadu_si128(ap.add(i).cast());
                let vg = _mm_loadu_si128(bp.add(i).cast());
                let vb = _mm_loadu_si128(cp.add(i).cast());
                let va = _mm_loadu_si128(dp.add(i).cast());
                let rg_lo = _mm_unpacklo_epi16(vr, vg);
                let rg_hi = _mm_unpackhi_epi16(vr, vg);
                let ba_lo = _mm_unpacklo_epi16(vb, va);
                let ba_hi = _mm_unpackhi_epi16(vb, va);
                _mm_storeu_si128(out.add(i * 4).cast(), _mm_unpacklo_epi32(rg_lo, ba_lo));
                _mm_storeu_si128(out.add(i * 4 + 8).cast(), _mm_unpackhi_epi32(rg_lo, ba_lo));
                _mm_storeu_si128(out.add(i * 4 + 16).cast(), _mm_unpacklo_epi32(rg_hi, ba_hi));
                _mm_storeu_si128(out.add(i * 4 + 24).cast(), _mm_unpackhi_epi32(rg_hi, ba_hi));
            }
            i += 8;
        }
        whole
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i.wrapping_mul(131) ^ (i >> 3) ^ 0x5A) as u8).collect()
    }

    fn words(n: usize) -> Vec<u16> {
        (0..n).map(|i| (i.wrapping_mul(257) ^ (i >> 2) ^ 0xA55A) as u16).collect()
    }

    #[test]
    fn u8_kernels_match_scalar() {
        for n in [0, 1, 2, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 99, 135] {
            // 2 channels
            let src2 = bytes(n * 2);
            let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
            let (mut ea, mut eb) = (vec![0u8; n], vec![0u8; n]);
            deinterleave_u8_2(&src2, &mut a, &mut b);
            deinterleave_2_scalar(&src2, &mut ea, &mut eb);
            assert_eq!((&a, &b), (&ea, &eb), "deinterleave_u8_2 n={n}");
            let mut back2 = vec![0u8; n * 2];
            interleave_u8_2(&a, &b, &mut back2);
            assert_eq!(back2, src2, "interleave_u8_2 n={n}");

            // 3 channels
            let src3 = bytes(n * 3);
            let (mut a, mut b, mut c) = (vec![0u8; n], vec![0u8; n], vec![0u8; n]);
            let (mut ea, mut eb, mut ec) = (vec![0u8; n], vec![0u8; n], vec![0u8; n]);
            deinterleave_u8_3(&src3, &mut a, &mut b, &mut c);
            deinterleave_3_scalar(&src3, &mut ea, &mut eb, &mut ec);
            assert_eq!((&a, &b, &c), (&ea, &eb, &ec), "deinterleave_u8_3 n={n}");
            let mut back3 = vec![0u8; n * 3];
            interleave_u8_3(&a, &b, &c, &mut back3);
            assert_eq!(back3, src3, "interleave_u8_3 n={n}");

            // 4 channels
            let src4 = bytes(n * 4);
            let (mut a, mut b, mut c, mut d) =
                (vec![0u8; n], vec![0u8; n], vec![0u8; n], vec![0u8; n]);
            let (mut ea, mut eb, mut ec, mut ed) =
                (vec![0u8; n], vec![0u8; n], vec![0u8; n], vec![0u8; n]);
            deinterleave_u8_4(&src4, &mut a, &mut b, &mut c, &mut d);
            deinterleave_4_scalar(&src4, &mut ea, &mut eb, &mut ec, &mut ed);
            assert_eq!((&a, &b, &c, &d), (&ea, &eb, &ec, &ed), "deinterleave_u8_4 n={n}");
            let mut back4 = vec![0u8; n * 4];
            interleave_u8_4(&a, &b, &c, &d, &mut back4);
            assert_eq!(back4, src4, "interleave_u8_4 n={n}");
        }
    }

    #[test]
    fn u16_kernels_match_scalar() {
        for n in [0, 1, 2, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 65, 135] {
            // 2 channels
            let src2 = words(n * 2);
            let (mut a, mut b) = (vec![0u16; n], vec![0u16; n]);
            let (mut ea, mut eb) = (vec![0u16; n], vec![0u16; n]);
            deinterleave_u16_2(&src2, &mut a, &mut b);
            deinterleave_2_scalar(&src2, &mut ea, &mut eb);
            assert_eq!((&a, &b), (&ea, &eb), "deinterleave_u16_2 n={n}");
            let mut back2 = vec![0u16; n * 2];
            interleave_u16_2(&a, &b, &mut back2);
            assert_eq!(back2, src2, "interleave_u16_2 n={n}");

            // 3 channels
            let src3 = words(n * 3);
            let (mut a, mut b, mut c) = (vec![0u16; n], vec![0u16; n], vec![0u16; n]);
            let (mut ea, mut eb, mut ec) = (vec![0u16; n], vec![0u16; n], vec![0u16; n]);
            deinterleave_u16_3(&src3, &mut a, &mut b, &mut c);
            deinterleave_3_scalar(&src3, &mut ea, &mut eb, &mut ec);
            assert_eq!((&a, &b, &c), (&ea, &eb, &ec), "deinterleave_u16_3 n={n}");
            let mut back3 = vec![0u16; n * 3];
            interleave_u16_3(&a, &b, &c, &mut back3);
            assert_eq!(back3, src3, "interleave_u16_3 n={n}");

            // 4 channels
            let src4 = words(n * 4);
            let (mut a, mut b, mut c, mut d) =
                (vec![0u16; n], vec![0u16; n], vec![0u16; n], vec![0u16; n]);
            let (mut ea, mut eb, mut ec, mut ed) =
                (vec![0u16; n], vec![0u16; n], vec![0u16; n], vec![0u16; n]);
            deinterleave_u16_4(&src4, &mut a, &mut b, &mut c, &mut d);
            deinterleave_4_scalar(&src4, &mut ea, &mut eb, &mut ec, &mut ed);
            assert_eq!((&a, &b, &c, &d), (&ea, &eb, &ec, &ed), "deinterleave_u16_4 n={n}");
            let mut back4 = vec![0u16; n * 4];
            interleave_u16_4(&a, &b, &c, &d, &mut back4);
            assert_eq!(back4, src4, "interleave_u16_4 n={n}");
        }
    }
}
