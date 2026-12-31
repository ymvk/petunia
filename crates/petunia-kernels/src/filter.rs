// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Row filter and prefix-sum kernels for PNG unfiltering and TIFF horizontal
//! predictors.
//!
//! Every kernel matches its byte-at-a-time definition on every target. On
//! aarch64 they use NEON, and on x86_64 they use SSE2 (plus SSSE3 where
//! present). Elsewhere, and for trailing pixels, plain Rust finishes the row.

#![allow(unsafe_code)]

/// Running wrapping sum along one row of `spp`-channel 8-bit pixels in place.
///
/// Sample `i` becomes `row[i] + row[i - spp]` wrapping mod 256, left to right.
pub fn prefix_sum_u8(spp: usize, row: &mut [u8]) {
    if spp == 0 || row.len() <= spp {
        return;
    }
    // The kernels take whole pixels. The samples of a last, partial pixel,
    // which only a cut-off row has, follow from the definition after them.
    let whole = row.len() / spp * spp;
    prefix_sum_u8_whole(spp, &mut row[..whole]);
    for i in whole..row.len() {
        row[i] = row[i].wrapping_add(row[i - spp]);
    }
}

/// [`prefix_sum_u8`] on a row of whole pixels, more than one.
fn prefix_sum_u8_whole(spp: usize, row: &mut [u8]) {
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    match spp {
        1 => {
            neon::prefix_sum_u8_1(row);
            return;
        }
        2 => {
            neon::prefix_sum_u8_2(row);
            return;
        }
        3 => {
            neon::prefix_sum_u8_3(row);
            return;
        }
        4 => {
            neon::prefix_sum_u8_4(row);
            return;
        }
        _ => {}
    }
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    match spp {
        1 => {
            sse2::prefix_sum_u8_1(row);
            return;
        }
        2 => {
            sse2::prefix_sum_u8_2(row);
            return;
        }
        3 => {
            sse2::prefix_sum_u8_3(row);
            return;
        }
        4 => {
            sse2::prefix_sum_u8_4(row);
            return;
        }
        _ => {}
    }
    prefix_sum_u8_scalar(spp, row);
}

/// Running wrapping sum along one row of `spp`-channel native-endian `u16`
/// pixels in place. A last odd byte is no sample, and is left as it is.
pub fn prefix_sum_u16_ne(spp: usize, row: &mut [u8]) {
    // A pixel of more samples than a row can hold leaves the row as it is.
    let stride = spp.saturating_mul(2);
    if spp == 0 || row.len() <= stride {
        return;
    }
    // As in [`prefix_sum_u8`], the samples of a last, partial pixel follow
    // the whole pixels.
    let whole = row.len() / stride * stride;
    prefix_sum_u16_ne_whole(spp, &mut row[..whole]);
    let mut i = whole;
    while i + 2 <= row.len() {
        let sum = u16::from_ne_bytes([row[i], row[i + 1]])
            .wrapping_add(u16::from_ne_bytes([row[i - stride], row[i - stride + 1]]));
        row[i..i + 2].copy_from_slice(&sum.to_ne_bytes());
        i += 2;
    }
}

/// [`prefix_sum_u16_ne`] on a row of whole pixels, more than one.
fn prefix_sum_u16_ne_whole(spp: usize, row: &mut [u8]) {
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    match spp {
        1 => {
            neon::prefix_sum_u16_1(row);
            return;
        }
        2 => {
            neon::prefix_sum_u16_2(row);
            return;
        }
        3 => {
            neon::prefix_sum_u16_3(row);
            return;
        }
        4 => {
            neon::prefix_sum_u16_4(row);
            return;
        }
        _ => {}
    }
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    match spp {
        1 => {
            sse2::prefix_sum_u16_1(row);
            return;
        }
        2 => {
            sse2::prefix_sum_u16_2(row);
            return;
        }
        3 => {
            sse2::prefix_sum_u16_3(row);
            return;
        }
        4 => {
            sse2::prefix_sum_u16_4(row);
            return;
        }
        _ => {}
    }
    prefix_sum_u16_ne_scalar(spp, row);
}

/// Undo PNG Paeth filtering on one row of `B`-byte pixels (`B` in `1..=4`).
///
/// # Panics
///
/// When `src`, `above`, and `out` differ in length or are not whole pixels.
pub fn png_paeth_row<const B: usize>(src: &[u8], above: &[u8], out: &mut [u8]) {
    assert_eq!(src.len(), out.len());
    assert_eq!(above.len(), out.len());
    assert_eq!(src.len() % B, 0);
    if src.is_empty() {
        return;
    }
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    if B == 3 || B == 4 {
        neon::png_paeth::<B>(src, above, out);
        return;
    }
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    if B == 3 || B == 4 {
        sse2::png_paeth::<B>(src, above, out);
        return;
    }
    png_paeth_scalar::<B>(src, above, out);
}

/// Undo PNG Average filtering on one row of `B`-byte pixels (`B` in `1..=4`).
///
/// # Panics
///
/// When `src`, `above`, and `out` differ in length or are not whole pixels.
pub fn png_average_row<const B: usize>(src: &[u8], above: &[u8], out: &mut [u8]) {
    assert_eq!(src.len(), out.len());
    assert_eq!(above.len(), out.len());
    assert_eq!(src.len() % B, 0);
    if src.is_empty() {
        return;
    }
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    if B == 3 || B == 4 {
        neon::png_average::<B>(src, above, out);
        return;
    }
    png_average_scalar::<B>(src, above, out);
}

fn prefix_sum_u8_scalar(spp: usize, row: &mut [u8]) {
    if spp == 3 {
        let (pixels, tail) = row.as_chunks_mut::<3>();
        if let Some((first, rest)) = pixels.split_first_mut() {
            let (mut r, mut g, mut b) = (first[0], first[1], first[2]);
            for px in rest {
                r = r.wrapping_add(px[0]);
                g = g.wrapping_add(px[1]);
                b = b.wrapping_add(px[2]);
                *px = [r, g, b];
            }
            if !tail.is_empty() {
                tail[0] = tail[0].wrapping_add(r);
                if tail.len() > 1 {
                    tail[1] = tail[1].wrapping_add(g);
                }
            }
        }
        return;
    }
    for i in spp..row.len() {
        row[i] = row[i].wrapping_add(row[i - spp]);
    }
}

fn prefix_sum_u16_ne_scalar(spp: usize, row: &mut [u8]) {
    let (samples, _) = row.as_chunks_mut::<2>();
    if spp == 3 {
        let (pixels, tail) = samples.as_chunks_mut::<3>();
        if let Some((first, rest)) = pixels.split_first_mut() {
            let mut acc = [
                u16::from_ne_bytes(first[0]),
                u16::from_ne_bytes(first[1]),
                u16::from_ne_bytes(first[2]),
            ];
            for px in rest {
                for k in 0..3 {
                    acc[k] = acc[k].wrapping_add(u16::from_ne_bytes(px[k]));
                    px[k] = acc[k].to_ne_bytes();
                }
            }
            for (k, s) in tail.iter_mut().enumerate() {
                acc[k] = acc[k].wrapping_add(u16::from_ne_bytes(*s));
                *s = acc[k].to_ne_bytes();
            }
        }
        return;
    }
    for i in spp..samples.len() {
        let a = u16::from_ne_bytes(samples[i - spp]);
        let b = u16::from_ne_bytes(samples[i]);
        samples[i] = a.wrapping_add(b).to_ne_bytes();
    }
}

fn png_paeth_scalar<const B: usize>(src: &[u8], above: &[u8], out: &mut [u8]) {
    let (src_px, above_px) = (src.as_chunks::<B>().0, above.as_chunks::<B>().0);
    let (mut left, mut corner) = ([0i32; B], [0i32; B]);
    for ((px, s), a) in out.as_chunks_mut::<B>().0.iter_mut().zip(src_px).zip(above_px) {
        for k in 0..B {
            let (l, u, c) = (left[k], i32::from(a[k]), corner[k]);
            let (dl, du, dc) = ((u - c).abs(), (l - c).abs(), (l + u - 2 * c).abs());
            let take_left = -i32::from(dl <= du && dl <= dc);
            let take_above = -i32::from(du <= dc) & !take_left;
            let nearest = (l & take_left) | (u & take_above) | (c & !(take_left | take_above));
            let value = s[k].wrapping_add(nearest as u8);
            px[k] = value;
            left[k] = i32::from(value);
            corner[k] = u;
        }
    }
}

fn png_average_scalar<const B: usize>(src: &[u8], above: &[u8], out: &mut [u8]) {
    let (src_px, above_px) = (src.as_chunks::<B>().0, above.as_chunks::<B>().0);
    let mut left = [0u8; B];
    for ((px, s), a) in out.as_chunks_mut::<B>().0.iter_mut().zip(src_px).zip(above_px) {
        for k in 0..B {
            left[k] = s[k].wrapping_add(((u16::from(left[k]) + u16::from(a[k])) >> 1) as u8);
        }
        *px = left;
    }
}

#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
mod neon {
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn scan_u8_16(mut v: uint8x16_t, carry: uint8x16_t, zero: uint8x16_t) -> (uint8x16_t, uint8x16_t) {
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe {
            v = vaddq_u8(v, vextq_u8::<15>(zero, v));
            v = vaddq_u8(v, vextq_u8::<14>(zero, v));
            v = vaddq_u8(v, vextq_u8::<12>(zero, v));
            v = vaddq_u8(v, vextq_u8::<8>(zero, v));
            v = vaddq_u8(v, carry);
            (v, vdupq_laneq_u8::<15>(v))
        }
    }

    pub(super) fn prefix_sum_u8_1(row: &mut [u8]) {
        let (chunks, tail) = row.as_chunks_mut::<16>();
        let mut last = 0u8;
        // SAFETY: NEON is part of the aarch64 baseline; each chunk is 16 bytes.
        unsafe {
            let zero = vdupq_n_u8(0);
            let mut carry = zero;
            for c in chunks.iter_mut() {
                let v = vld1q_u8(c.as_ptr());
                let (out, next) = scan_u8_16(v, carry, zero);
                vst1q_u8(c.as_mut_ptr(), out);
                carry = next;
            }
            if !chunks.is_empty() {
                last = vgetq_lane_u8::<15>(carry);
            }
        }
        for b in tail.iter_mut() {
            last = last.wrapping_add(*b);
            *b = last;
        }
    }

    pub(super) fn prefix_sum_u8_2(row: &mut [u8]) {
        let (chunks, tail) = row.as_chunks_mut::<16>();
        let mut last = [0u8; 2];
        // SAFETY: NEON is part of the aarch64 baseline; each chunk is 16 bytes.
        unsafe {
            let zero = vdupq_n_u8(0);
            let mut carry = zero;
            for c in chunks.iter_mut() {
                let mut v = vld1q_u8(c.as_ptr());
                v = vaddq_u8(v, vextq_u8::<14>(zero, v));
                v = vaddq_u8(v, vextq_u8::<12>(zero, v));
                v = vaddq_u8(v, vextq_u8::<8>(zero, v));
                v = vaddq_u8(v, carry);
                vst1q_u8(c.as_mut_ptr(), v);
                carry = vreinterpretq_u8_u16(vdupq_laneq_u16::<7>(vreinterpretq_u16_u8(v)));
            }
            if !chunks.is_empty() {
                last = vgetq_lane_u16::<7>(vreinterpretq_u16_u8(carry)).to_ne_bytes();
            }
        }
        for px in tail.as_chunks_mut::<2>().0 {
            last[0] = last[0].wrapping_add(px[0]);
            last[1] = last[1].wrapping_add(px[1]);
            *px = last;
        }
    }

    pub(super) fn prefix_sum_u8_3(row: &mut [u8]) {
        let (chunks, tail) = row.as_chunks_mut::<48>();
        let mut last = [0u8; 3];
        // SAFETY: NEON is part of the aarch64 baseline; each chunk is 48 bytes.
        unsafe {
            let zero = vdupq_n_u8(0);
            let (mut c0, mut c1, mut c2) = (zero, zero, zero);
            for c in chunks.iter_mut() {
                let p = vld3q_u8(c.as_ptr());
                let (r, nr) = scan_u8_16(p.0, c0, zero);
                let (g, ng) = scan_u8_16(p.1, c1, zero);
                let (b, nb) = scan_u8_16(p.2, c2, zero);
                vst3q_u8(c.as_mut_ptr(), uint8x16x3_t(r, g, b));
                (c0, c1, c2) = (nr, ng, nb);
            }
            if !chunks.is_empty() {
                last = [vgetq_lane_u8::<15>(c0), vgetq_lane_u8::<15>(c1), vgetq_lane_u8::<15>(c2)];
            }
        }
        for px in tail.as_chunks_mut::<3>().0 {
            last[0] = last[0].wrapping_add(px[0]);
            last[1] = last[1].wrapping_add(px[1]);
            last[2] = last[2].wrapping_add(px[2]);
            *px = last;
        }
    }

    pub(super) fn prefix_sum_u8_4(row: &mut [u8]) {
        let (chunks, tail) = row.as_chunks_mut::<16>();
        let mut last = [0u8; 4];
        // SAFETY: NEON is part of the aarch64 baseline; each chunk is 16 bytes.
        unsafe {
            let zero = vdupq_n_u8(0);
            let mut carry = zero;
            for c in chunks.iter_mut() {
                let mut v = vld1q_u8(c.as_ptr());
                v = vaddq_u8(v, vextq_u8::<12>(zero, v));
                v = vaddq_u8(v, vextq_u8::<8>(zero, v));
                v = vaddq_u8(v, carry);
                vst1q_u8(c.as_mut_ptr(), v);
                carry = vreinterpretq_u8_u32(vdupq_laneq_u32::<3>(vreinterpretq_u32_u8(v)));
            }
            if !chunks.is_empty() {
                last = vgetq_lane_u32::<3>(vreinterpretq_u32_u8(carry)).to_ne_bytes();
            }
        }
        for px in tail.as_chunks_mut::<4>().0 {
            for k in 0..4 {
                last[k] = last[k].wrapping_add(px[k]);
            }
            *px = last;
        }
    }

    #[inline(always)]
    unsafe fn scan_u16_8(mut v: uint16x8_t, carry: uint16x8_t, zero: uint16x8_t) -> (uint16x8_t, uint16x8_t) {
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe {
            v = vaddq_u16(v, vextq_u16::<7>(zero, v));
            v = vaddq_u16(v, vextq_u16::<6>(zero, v));
            v = vaddq_u16(v, vextq_u16::<4>(zero, v));
            v = vaddq_u16(v, carry);
            (v, vdupq_laneq_u16::<7>(v))
        }
    }

    pub(super) fn prefix_sum_u16_1(row: &mut [u8]) {
        let (chunks, tail) = row.as_chunks_mut::<16>();
        let mut last = 0u16;
        // SAFETY: NEON is part of the aarch64 baseline; each chunk is 16 bytes.
        unsafe {
            let zero = vdupq_n_u16(0);
            let mut carry = zero;
            for c in chunks.iter_mut() {
                let v = vreinterpretq_u16_u8(vld1q_u8(c.as_ptr()));
                let (out, next) = scan_u16_8(v, carry, zero);
                vst1q_u8(c.as_mut_ptr(), vreinterpretq_u8_u16(out));
                carry = next;
            }
            if !chunks.is_empty() {
                last = vgetq_lane_u16::<7>(carry);
            }
        }
        for s in tail.as_chunks_mut::<2>().0 {
            last = last.wrapping_add(u16::from_ne_bytes(*s));
            *s = last.to_ne_bytes();
        }
    }

    pub(super) fn prefix_sum_u16_2(row: &mut [u8]) {
        let (chunks, tail) = row.as_chunks_mut::<16>();
        let mut last = [0u16; 2];
        // SAFETY: NEON is part of the aarch64 baseline; each chunk is 16 bytes.
        unsafe {
            let zero = vdupq_n_u16(0);
            let mut carry = zero;
            for c in chunks.iter_mut() {
                let mut v = vreinterpretq_u16_u8(vld1q_u8(c.as_ptr()));
                v = vaddq_u16(v, vextq_u16::<6>(zero, v));
                v = vaddq_u16(v, vextq_u16::<4>(zero, v));
                v = vaddq_u16(v, carry);
                vst1q_u8(c.as_mut_ptr(), vreinterpretq_u8_u16(v));
                carry = vreinterpretq_u16_u32(vdupq_laneq_u32::<3>(vreinterpretq_u32_u16(v)));
            }
            if !chunks.is_empty() {
                last = [vgetq_lane_u16::<6>(carry), vgetq_lane_u16::<7>(carry)];
            }
        }
        for px in tail.as_chunks_mut::<4>().0 {
            let a = last[0].wrapping_add(u16::from_ne_bytes([px[0], px[1]]));
            let b = last[1].wrapping_add(u16::from_ne_bytes([px[2], px[3]]));
            last = [a, b];
            px[0..2].copy_from_slice(&a.to_ne_bytes());
            px[2..4].copy_from_slice(&b.to_ne_bytes());
        }
    }

    pub(super) fn prefix_sum_u16_3(row: &mut [u8]) {
        let (chunks, tail) = row.as_chunks_mut::<48>();
        let mut last = [0u16; 3];
        // SAFETY: NEON is part of the aarch64 baseline; each chunk is 48 bytes.
        unsafe {
            let zero = vdupq_n_u16(0);
            let (mut c0, mut c1, mut c2) = (zero, zero, zero);
            for c in chunks.iter_mut() {
                // Load via unaligned byte pointers cast to u16 (vld3q_u16 takes
                // an unaligned pointer on aarch64).
                let p = vld3q_u16(c.as_ptr().cast::<u16>());
                let (r, nr) = scan_u16_8(p.0, c0, zero);
                let (g, ng) = scan_u16_8(p.1, c1, zero);
                let (b, nb) = scan_u16_8(p.2, c2, zero);
                vst3q_u16(c.as_mut_ptr().cast::<u16>(), uint16x8x3_t(r, g, b));
                (c0, c1, c2) = (nr, ng, nb);
            }
            if !chunks.is_empty() {
                last = [vgetq_lane_u16::<7>(c0), vgetq_lane_u16::<7>(c1), vgetq_lane_u16::<7>(c2)];
            }
        }
        for px in tail.as_chunks_mut::<6>().0 {
            for k in 0..3 {
                let s = last[k].wrapping_add(u16::from_ne_bytes([px[2 * k], px[2 * k + 1]]));
                last[k] = s;
                px[2 * k..2 * k + 2].copy_from_slice(&s.to_ne_bytes());
            }
        }
    }

    pub(super) fn prefix_sum_u16_4(row: &mut [u8]) {
        let (chunks, tail) = row.as_chunks_mut::<16>();
        let mut last = [0u16; 4];
        // SAFETY: NEON is part of the aarch64 baseline; each chunk is 16 bytes.
        unsafe {
            let zero = vdupq_n_u16(0);
            let mut carry = zero;
            for c in chunks.iter_mut() {
                let mut v = vreinterpretq_u16_u8(vld1q_u8(c.as_ptr()));
                v = vaddq_u16(v, vextq_u16::<4>(zero, v));
                v = vaddq_u16(v, carry);
                vst1q_u8(c.as_mut_ptr(), vreinterpretq_u8_u16(v));
                carry = vreinterpretq_u16_u64(vdupq_laneq_u64::<1>(vreinterpretq_u64_u16(v)));
            }
            if !chunks.is_empty() {
                last = [
                    vgetq_lane_u16::<4>(carry),
                    vgetq_lane_u16::<5>(carry),
                    vgetq_lane_u16::<6>(carry),
                    vgetq_lane_u16::<7>(carry),
                ];
            }
        }
        for px in tail.as_chunks_mut::<8>().0 {
            for k in 0..4 {
                let s = last[k].wrapping_add(u16::from_ne_bytes([px[2 * k], px[2 * k + 1]]));
                last[k] = s;
                px[2 * k..2 * k + 2].copy_from_slice(&s.to_ne_bytes());
            }
        }
    }

    /// Load `B` bytes (3 or 4) from `p` (which has at least 4 readable bytes)
    /// zero-extended into the 4 lanes of an `int16x4_t`.
    #[inline(always)]
    unsafe fn load_px_s16(p: *const u8) -> int16x4_t {
        // SAFETY: caller guarantees at least 4 readable bytes at `p`.
        unsafe {
            let w = p.cast::<u32>().read_unaligned();
            let b = vreinterpret_u8_u32(vdup_n_u32(w));
            vreinterpret_s16_u16(vget_low_u16(vmovl_u8(b)))
        }
    }

    pub(super) fn png_paeth<const B: usize>(src: &[u8], above: &[u8], out: &mut [u8]) {
        let n = out.len();
        // Fast loop reads/writes 4 bytes at a time, so stop before the last
        // pixel when B == 3 (the last 3 bytes have only 3 bytes left).
        let fast_end = if B == 3 { n.saturating_sub(3) } else { n };
        let mut i = 0;
        // SAFETY: NEON is baseline on aarch64; while `i < fast_end`, at least
        // 4 bytes remain in `src`, `above`, and `out`.
        unsafe {
            let mut l = vdup_n_s16(0);
            let mut c = vdup_n_s16(0);
            let mask = vdup_n_s16(0xFF);
            let sp = src.as_ptr();
            let ap = above.as_ptr();
            let op = out.as_mut_ptr();
            while i < fast_end {
                let s = load_px_s16(sp.add(i));
                let u = load_px_s16(ap.add(i));
                let du_c = vsub_s16(u, c);
                let dl_c = vsub_s16(l, c);
                let dl = vabs_s16(du_c);
                let du = vabs_s16(dl_c);
                let dc = vabs_s16(vadd_s16(du_c, dl_c));
                let uc = vbsl_s16(vcle_s16(du, dc), u, c);
                let take_l = vand_u16(vcle_s16(dl, du), vcle_s16(dl, dc));
                let nearest = vbsl_s16(take_l, l, uc);
                let val = vand_s16(vadd_s16(s, nearest), mask);
                let packed = vqmovun_s16(vcombine_s16(val, val));
                let w = vget_lane_u32::<0>(vreinterpret_u32_u8(packed));
                op.add(i).cast::<u32>().write_unaligned(w);
                l = val;
                c = u;
                i += B;
            }
            if i < n {
                // Final 3-byte pixel for B == 3.
                let l_arr: [i16; 4] = [vget_lane_s16::<0>(l), vget_lane_s16::<1>(l), vget_lane_s16::<2>(l), 0];
                let c_arr: [i16; 4] = [vget_lane_s16::<0>(c), vget_lane_s16::<1>(c), vget_lane_s16::<2>(c), 0];
                for k in 0..B {
                    let (lk, uk, ck) = (i32::from(l_arr[k]), i32::from(above[i + k]), i32::from(c_arr[k]));
                    let (dl, du, dc) = ((uk - ck).abs(), (lk - ck).abs(), (lk + uk - 2 * ck).abs());
                    let nearest = if dl <= du && dl <= dc { lk } else if du <= dc { uk } else { ck };
                    out[i + k] = src[i + k].wrapping_add(nearest as u8);
                }
            }
        }
    }

    pub(super) fn png_average<const B: usize>(src: &[u8], above: &[u8], out: &mut [u8]) {
        let n = out.len();
        let fast_end = if B == 3 { n.saturating_sub(3) } else { n };
        let mut i = 0;
        // SAFETY: NEON is baseline on aarch64; while `i < fast_end`, at least
        // 4 bytes remain in `src`, `above`, and `out`.
        unsafe {
            let mut l = vdup_n_u8(0);
            let sp = src.as_ptr();
            let ap = above.as_ptr();
            let op = out.as_mut_ptr();
            while i < fast_end {
                let s = vreinterpret_u8_u32(vdup_n_u32(sp.add(i).cast::<u32>().read_unaligned()));
                let u = vreinterpret_u8_u32(vdup_n_u32(ap.add(i).cast::<u32>().read_unaligned()));
                let avg = vhadd_u8(l, u);
                let val = vadd_u8(s, avg);
                let w = vget_lane_u32::<0>(vreinterpret_u32_u8(val));
                op.add(i).cast::<u32>().write_unaligned(w);
                l = val;
                i += B;
            }
            if i < n {
                let l_bytes = vget_lane_u32::<0>(vreinterpret_u32_u8(l)).to_ne_bytes();
                for k in 0..B {
                    let avg = ((u16::from(l_bytes[k]) + u16::from(above[i + k])) >> 1) as u8;
                    out[i + k] = src[i + k].wrapping_add(avg);
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
mod sse2 {
    use std::arch::x86_64::*;

    pub(super) fn prefix_sum_u8_1(row: &mut [u8]) {
        let (chunks, tail) = row.as_chunks_mut::<16>();
        let mut last = 0u8;
        // SAFETY: SSE2 is baseline on x86_64; each chunk is 16 bytes.
        unsafe {
            let mut carry = _mm_setzero_si128();
            for c in chunks.iter_mut() {
                let mut v = _mm_loadu_si128(c.as_ptr().cast());
                v = _mm_add_epi8(v, _mm_slli_si128::<1>(v));
                v = _mm_add_epi8(v, _mm_slli_si128::<2>(v));
                v = _mm_add_epi8(v, _mm_slli_si128::<4>(v));
                v = _mm_add_epi8(v, _mm_slli_si128::<8>(v));
                v = _mm_add_epi8(v, carry);
                _mm_storeu_si128(c.as_mut_ptr().cast(), v);
                last = (_mm_extract_epi16::<7>(v) >> 8) as u8;
                carry = _mm_set1_epi8(last as i8);
            }
        }
        for b in tail.iter_mut() {
            last = last.wrapping_add(*b);
            *b = last;
        }
    }

    pub(super) fn prefix_sum_u8_2(row: &mut [u8]) {
        let (chunks, tail) = row.as_chunks_mut::<16>();
        let mut last = [0u8; 2];
        // SAFETY: SSE2 is baseline on x86_64; each chunk is 16 bytes.
        unsafe {
            let mut carry = _mm_setzero_si128();
            for c in chunks.iter_mut() {
                let mut v = _mm_loadu_si128(c.as_ptr().cast());
                v = _mm_add_epi8(v, _mm_slli_si128::<2>(v));
                v = _mm_add_epi8(v, _mm_slli_si128::<4>(v));
                v = _mm_add_epi8(v, _mm_slli_si128::<8>(v));
                v = _mm_add_epi8(v, carry);
                _mm_storeu_si128(c.as_mut_ptr().cast(), v);
                let w = _mm_extract_epi16::<7>(v) as i16;
                last = (w as u16).to_ne_bytes();
                carry = _mm_set1_epi16(w);
            }
        }
        for px in tail.as_chunks_mut::<2>().0 {
            last[0] = last[0].wrapping_add(px[0]);
            last[1] = last[1].wrapping_add(px[1]);
            *px = last;
        }
    }

    pub(super) fn prefix_sum_u8_3(row: &mut [u8]) {
        if row.len() >= 16 && std::is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 was checked above.
            unsafe { prefix_sum_u8_3_ssse3(row) };
            return;
        }
        super::prefix_sum_u8_scalar(3, row);
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn prefix_sum_u8_3_ssse3(row: &mut [u8]) {
        let len = row.len();
        let ptr = row.as_mut_ptr();
        let shuf = _mm_setr_epi8(9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 9);
        let mut carry = _mm_setzero_si128();
        let mut i = 0usize;
        // Preload each 16-byte chunk before the previous 16-byte store can
        // overwrite its first 4 bytes; the final 12-byte chunk stores 8 + 4.
        // SAFETY: `len >= 16` was checked by the caller.
        let mut v = unsafe { _mm_loadu_si128(ptr.cast()) };
        while i + 28 <= len {
            // SAFETY: `i + 28 <= len`, so `i + 12 .. i + 28` is in bounds.
            let next_v = unsafe { _mm_loadu_si128(ptr.add(i + 12).cast()) };
            v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
            v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
            v = _mm_add_epi8(v, carry);
            // SAFETY: `i + 16 <= len`.
            unsafe { _mm_storeu_si128(ptr.add(i).cast(), v) };
            carry = _mm_shuffle_epi8(v, shuf);
            v = next_v;
            i += 12;
        }
        v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
        v = _mm_add_epi8(v, carry);
        let lo = _mm_cvtsi128_si64(v);
        let hi = _mm_cvtsi128_si32(_mm_srli_si128::<8>(v));
        // SAFETY: `i + 12 <= len`.
        unsafe {
            ptr.add(i).cast::<i64>().write_unaligned(lo);
            ptr.add(i + 8).cast::<i32>().write_unaligned(hi);
        }
        i += 12;
        let last = (hi as u32).to_ne_bytes();
        let (mut r, mut g, mut b) = (last[1], last[2], last[3]);
        let (pixels, tail) = row[i..].as_chunks_mut::<3>();
        for px in pixels {
            r = r.wrapping_add(px[0]);
            g = g.wrapping_add(px[1]);
            b = b.wrapping_add(px[2]);
            *px = [r, g, b];
        }
        if !tail.is_empty() {
            tail[0] = tail[0].wrapping_add(r);
            if tail.len() > 1 {
                tail[1] = tail[1].wrapping_add(g);
            }
        }
    }

    pub(super) fn prefix_sum_u16_3(row: &mut [u8]) {
        if row.len() >= 16 && std::is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 was checked above.
            unsafe { prefix_sum_u16_3_ssse3(row) };
            return;
        }
        super::prefix_sum_u16_ne_scalar(3, row);
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn prefix_sum_u16_3_ssse3(row: &mut [u8]) {
        let len = row.len();
        let ptr = row.as_mut_ptr();
        let shuf = _mm_setr_epi8(6, 7, 8, 9, 10, 11, 6, 7, 8, 9, 10, 11, 6, 7, 8, 9);
        let mut carry = _mm_setzero_si128();
        let mut i = 0usize;
        // SAFETY: `len >= 16` was checked by the caller.
        let mut v = unsafe { _mm_loadu_si128(ptr.cast()) };
        while i + 28 <= len {
            // SAFETY: `i + 28 <= len`, so `i + 12 .. i + 28` is in bounds.
            let next_v = unsafe { _mm_loadu_si128(ptr.add(i + 12).cast()) };
            v = _mm_add_epi16(v, _mm_slli_si128::<6>(v));
            v = _mm_add_epi16(v, carry);
            // SAFETY: `i + 16 <= len`.
            unsafe { _mm_storeu_si128(ptr.add(i).cast(), v) };
            carry = _mm_shuffle_epi8(v, shuf);
            v = next_v;
            i += 12;
        }
        v = _mm_add_epi16(v, _mm_slli_si128::<6>(v));
        v = _mm_add_epi16(v, carry);
        let lo = _mm_cvtsi128_si64(v);
        let hi = _mm_cvtsi128_si32(_mm_srli_si128::<8>(v));
        // SAFETY: `i + 12 <= len`.
        unsafe {
            ptr.add(i).cast::<i64>().write_unaligned(lo);
            ptr.add(i + 8).cast::<i32>().write_unaligned(hi);
        }
        i += 12;
        let mut acc = [
            u16::from_ne_bytes([row[i - 6], row[i - 5]]),
            u16::from_ne_bytes([row[i - 4], row[i - 3]]),
            u16::from_ne_bytes([row[i - 2], row[i - 1]]),
        ];
        let (samples, _) = row[i..].as_chunks_mut::<2>();
        let (pixels, tail) = samples.as_chunks_mut::<3>();
        for px in pixels {
            for k in 0..3 {
                acc[k] = acc[k].wrapping_add(u16::from_ne_bytes(px[k]));
                px[k] = acc[k].to_ne_bytes();
            }
        }
        for (k, s) in tail.iter_mut().enumerate() {
            acc[k] = acc[k].wrapping_add(u16::from_ne_bytes(*s));
            *s = acc[k].to_ne_bytes();
        }
    }

    pub(super) fn prefix_sum_u8_4(row: &mut [u8]) {
        let (chunks, tail) = row.as_chunks_mut::<16>();
        let mut last = [0u8; 4];
        // SAFETY: SSE2 is baseline on x86_64; each chunk is 16 bytes.
        unsafe {
            let mut carry = _mm_setzero_si128();
            for c in chunks.iter_mut() {
                let mut v = _mm_loadu_si128(c.as_ptr().cast());
                v = _mm_add_epi8(v, _mm_slli_si128::<4>(v));
                v = _mm_add_epi8(v, _mm_slli_si128::<8>(v));
                v = _mm_add_epi8(v, carry);
                _mm_storeu_si128(c.as_mut_ptr().cast(), v);
                carry = _mm_shuffle_epi32::<0xFF>(v);
            }
            if !chunks.is_empty() {
                last = (_mm_cvtsi128_si32(carry) as u32).to_ne_bytes();
            }
        }
        for px in tail.as_chunks_mut::<4>().0 {
            for k in 0..4 {
                last[k] = last[k].wrapping_add(px[k]);
            }
            *px = last;
        }
    }

    pub(super) fn prefix_sum_u16_1(row: &mut [u8]) {
        let (chunks, tail) = row.as_chunks_mut::<16>();
        let mut last = 0u16;
        // SAFETY: SSE2 is baseline on x86_64; each chunk is 16 bytes.
        unsafe {
            let mut carry = _mm_setzero_si128();
            for c in chunks.iter_mut() {
                let mut v = _mm_loadu_si128(c.as_ptr().cast());
                v = _mm_add_epi16(v, _mm_slli_si128::<2>(v));
                v = _mm_add_epi16(v, _mm_slli_si128::<4>(v));
                v = _mm_add_epi16(v, _mm_slli_si128::<8>(v));
                v = _mm_add_epi16(v, carry);
                _mm_storeu_si128(c.as_mut_ptr().cast(), v);
                let w = _mm_extract_epi16::<7>(v) as i16;
                last = w as u16;
                carry = _mm_set1_epi16(w);
            }
        }
        for s in tail.as_chunks_mut::<2>().0 {
            last = last.wrapping_add(u16::from_ne_bytes(*s));
            *s = last.to_ne_bytes();
        }
    }

    pub(super) fn prefix_sum_u16_2(row: &mut [u8]) {
        let (chunks, tail) = row.as_chunks_mut::<16>();
        let mut last = [0u16; 2];
        // SAFETY: SSE2 is baseline on x86_64; each chunk is 16 bytes.
        unsafe {
            let mut carry = _mm_setzero_si128();
            for c in chunks.iter_mut() {
                let mut v = _mm_loadu_si128(c.as_ptr().cast());
                v = _mm_add_epi16(v, _mm_slli_si128::<4>(v));
                v = _mm_add_epi16(v, _mm_slli_si128::<8>(v));
                v = _mm_add_epi16(v, carry);
                _mm_storeu_si128(c.as_mut_ptr().cast(), v);
                carry = _mm_shuffle_epi32::<0xFF>(v);
            }
            if !chunks.is_empty() {
                let b = (_mm_cvtsi128_si32(carry) as u32).to_ne_bytes();
                last = [u16::from_ne_bytes([b[0], b[1]]), u16::from_ne_bytes([b[2], b[3]])];
            }
        }
        for px in tail.as_chunks_mut::<4>().0 {
            let a = last[0].wrapping_add(u16::from_ne_bytes([px[0], px[1]]));
            let b = last[1].wrapping_add(u16::from_ne_bytes([px[2], px[3]]));
            last = [a, b];
            px[0..2].copy_from_slice(&a.to_ne_bytes());
            px[2..4].copy_from_slice(&b.to_ne_bytes());
        }
    }

    pub(super) fn prefix_sum_u16_4(row: &mut [u8]) {
        let (chunks, tail) = row.as_chunks_mut::<16>();
        let mut last = [0u16; 4];
        // SAFETY: SSE2 is baseline on x86_64; each chunk is 16 bytes.
        unsafe {
            let mut carry = _mm_setzero_si128();
            for c in chunks.iter_mut() {
                let mut v = _mm_loadu_si128(c.as_ptr().cast());
                v = _mm_add_epi16(v, _mm_slli_si128::<8>(v));
                v = _mm_add_epi16(v, carry);
                _mm_storeu_si128(c.as_mut_ptr().cast(), v);
                carry = _mm_unpackhi_epi64(v, v);
            }
            if !chunks.is_empty() {
                let mut b = [0u8; 16];
                _mm_storeu_si128(b.as_mut_ptr().cast(), carry);
                for k in 0..4 {
                    last[k] = u16::from_ne_bytes([b[2 * k], b[2 * k + 1]]);
                }
            }
        }
        for px in tail.as_chunks_mut::<8>().0 {
            for k in 0..4 {
                let s = last[k].wrapping_add(u16::from_ne_bytes([px[2 * k], px[2 * k + 1]]));
                last[k] = s;
                px[2 * k..2 * k + 2].copy_from_slice(&s.to_ne_bytes());
            }
        }
    }

    #[inline(always)]
    unsafe fn abs_epi16(x: __m128i) -> __m128i {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { _mm_max_epi16(x, _mm_sub_epi16(_mm_setzero_si128(), x)) }
    }

    pub(super) fn png_paeth<const B: usize>(src: &[u8], above: &[u8], out: &mut [u8]) {
        let n = out.len();
        let fast_end = if B == 3 { n.saturating_sub(3) } else { n };
        let mut i = 0;
        // SAFETY: SSE2 is baseline on x86_64; while `i < fast_end`, at least 4
        // bytes remain in `src`, `above`, and `out`.
        unsafe {
            let zero = _mm_setzero_si128();
            let mask = _mm_set1_epi16(0xFF);
            let mut l = zero;
            let mut c = zero;
            let sp = src.as_ptr();
            let ap = above.as_ptr();
            let op = out.as_mut_ptr();
            while i < fast_end {
                let s = _mm_unpacklo_epi8(_mm_cvtsi32_si128(sp.add(i).cast::<i32>().read_unaligned()), zero);
                let u = _mm_unpacklo_epi8(_mm_cvtsi32_si128(ap.add(i).cast::<i32>().read_unaligned()), zero);
                let du_c = _mm_sub_epi16(u, c);
                let dl_c = _mm_sub_epi16(l, c);
                let dl = abs_epi16(du_c);
                let du = abs_epi16(dl_c);
                let dc = abs_epi16(_mm_add_epi16(du_c, dl_c));
                // `du <= dc` is `!(du > dc)`.
                let u_gt_c = _mm_cmpgt_epi16(du, dc);
                let uc = _mm_or_si128(_mm_andnot_si128(u_gt_c, u), _mm_and_si128(u_gt_c, c));
                let l_gt = _mm_or_si128(_mm_cmpgt_epi16(dl, du), _mm_cmpgt_epi16(dl, dc));
                let nearest = _mm_or_si128(_mm_andnot_si128(l_gt, l), _mm_and_si128(l_gt, uc));
                let val = _mm_and_si128(_mm_add_epi16(s, nearest), mask);
                let packed = _mm_packus_epi16(val, val);
                op.add(i).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(packed));
                l = val;
                c = u;
                i += B;
            }
            if i < n {
                let mut lb = [0i16; 8];
                let mut cb = [0i16; 8];
                _mm_storeu_si128(lb.as_mut_ptr().cast(), l);
                _mm_storeu_si128(cb.as_mut_ptr().cast(), c);
                for k in 0..B {
                    let (lk, uk, ck) = (i32::from(lb[k]), i32::from(above[i + k]), i32::from(cb[k]));
                    let (dl, du, dc) = ((uk - ck).abs(), (lk - ck).abs(), (lk + uk - 2 * ck).abs());
                    let nearest = if dl <= du && dl <= dc { lk } else if du <= dc { uk } else { ck };
                    out[i + k] = src[i + k].wrapping_add(nearest as u8);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(seed: u64, n: usize) -> Vec<u8> {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 24) as u8
            })
            .collect()
    }

    #[test]
    fn a_pixel_wider_than_any_row_leaves_the_row() {
        for spp in [usize::MAX / 2, usize::MAX / 2 + 1, usize::MAX] {
            let mut row = [1u8, 2, 3, 4, 5, 6];
            prefix_sum_u16_ne(spp, &mut row);
            prefix_sum_u8(spp, &mut row);
            assert_eq!(row, [1, 2, 3, 4, 5, 6], "{spp} samples a pixel");
        }
    }

    #[test]
    fn a_partial_last_pixel_is_summed_too() {
        for spp in 1..=5usize {
            for len in 0..=(spp * 40 + spp) {
                let src = bytes(len as u64 * 31 + spp as u64, len);
                let mut want = src.clone();
                for i in spp..len {
                    want[i] = want[i].wrapping_add(want[i - spp]);
                }
                let mut got = src.clone();
                prefix_sum_u8(spp, &mut got);
                assert_eq!(got, want, "u8 spp {spp} len {len}");

                let mut want: Vec<u16> = src.as_chunks::<2>().0.iter().map(|p| u16::from_ne_bytes(*p)).collect();
                for i in spp..want.len() {
                    want[i] = want[i].wrapping_add(want[i - spp]);
                }
                let mut want: Vec<u8> = want.iter().flat_map(|v| v.to_ne_bytes()).collect();
                want.extend_from_slice(&src[len / 2 * 2..]);
                let mut got = src.clone();
                prefix_sum_u16_ne(spp, &mut got);
                assert_eq!(got, want, "u16 spp {spp} len {len}");
            }
        }
    }

    #[test]
    fn prefix_sums_match_scalar() {
        for spp in 1..=5usize {
            for cols in [0, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 100] {
                let orig = bytes((spp * 997 + cols) as u64, cols * spp);
                let (mut a, mut b) = (orig.clone(), orig.clone());
                prefix_sum_u8(spp, &mut a);
                prefix_sum_u8_scalar(spp, &mut b);
                assert_eq!(a, b, "u8 spp={spp} cols={cols}");

                let orig16 = bytes((spp * 1999 + cols) as u64, cols * spp * 2);
                let (mut a16, mut b16) = (orig16.clone(), orig16.clone());
                prefix_sum_u16_ne(spp, &mut a16);
                prefix_sum_u16_ne_scalar(spp, &mut b16);
                assert_eq!(a16, b16, "u16 spp={spp} cols={cols}");
            }
        }
    }

    #[test]
    fn png_filters_match_scalar() {
        macro_rules! check {
            ($b:literal) => {
                for cols in [0, 1, 2, 3, 7, 15, 16, 17, 63, 64, 65, 257] {
                    let n = cols * $b;
                    let src = bytes(($b * 100 + cols) as u64, n);
                    let above = bytes(($b * 200 + cols) as u64, n);
                    let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
                    png_paeth_row::<$b>(&src, &above, &mut a);
                    png_paeth_scalar::<$b>(&src, &above, &mut b);
                    assert_eq!(a, b, "paeth B={} cols={cols}", $b);
                    png_average_row::<$b>(&src, &above, &mut a);
                    png_average_scalar::<$b>(&src, &above, &mut b);
                    assert_eq!(a, b, "average B={} cols={cols}", $b);
                }
            };
        }
        check!(1);
        check!(2);
        check!(3);
        check!(4);
    }
}
