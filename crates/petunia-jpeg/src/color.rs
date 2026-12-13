// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// The arithmetic of the YCbCr conversion follows an MIT / Apache-2.0 / Zlib
// licensed decoder; see NOTICE at the crate root.

//! Rows of component samples to interleaved output pixels. The output may
//! hold bytes not yet written ([`MaybeUninit`]); each function writes every
//! byte of the pixels it makes.

use std::mem::MaybeUninit;

/// Fixed-point fraction bits of the YCbCr conversion.
const PREC: i32 = 14;
const ROUND: i32 = (1 << (PREC - 1)) - 1;
const Y_CF: i32 = 16384;
const CR_R: i32 = 22970;
const CB_B: i32 = 29032;
const CR_G: i32 = -11700;
const CB_G: i32 = -5638;

/// YCbCr (JFIF, full range) to interleaved RGB, one pixel per entry of `y`.
pub(crate) fn ycc_to_rgb(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [MaybeUninit<u8>]) {
    for (((px, &y), &cb), &cr) in out.as_chunks_mut::<3>().0.iter_mut().zip(y).zip(cb).zip(cr) {
        let cb = i32::from(cb) - 128;
        let cr = i32::from(cr) - 128;
        let y0 = i32::from(y) * Y_CF + ROUND;
        px[0].write(((y0 + cr * CR_R) >> PREC).clamp(0, 255) as u8);
        px[1].write(((y0 + cr * CR_G + cb * CB_G) >> PREC).clamp(0, 255) as u8);
        px[2].write(((y0 + cb * CB_B) >> PREC).clamp(0, 255) as u8);
    }
}

/// Three component rows interleaved as they are.
pub(crate) fn interleave3(a: &[u8], b: &[u8], c: &[u8], out: &mut [MaybeUninit<u8>]) {
    for (((px, &a), &b), &c) in out.as_chunks_mut::<3>().0.iter_mut().zip(a).zip(b).zip(c) {
        *px = [MaybeUninit::new(a), MaybeUninit::new(b), MaybeUninit::new(c)];
    }
}

/// One component row written to all three channels.
pub(crate) fn gray_to_rgb(y: &[u8], out: &mut [MaybeUninit<u8>]) {
    for (px, &v) in out.as_chunks_mut::<3>().0.iter_mut().zip(y) {
        px.fill(MaybeUninit::new(v));
    }
}

/// Copy `src` into the start of `out`.
pub(crate) fn copy(src: &[u8], out: &mut [MaybeUninit<u8>]) {
    for (d, &v) in out.iter_mut().zip(src) {
        d.write(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `b` as bytes to write, for the colour functions, which write values
    /// only.
    #[allow(unsafe_code)]
    fn w(b: &mut [u8]) -> &mut [std::mem::MaybeUninit<u8>] {
        // SAFETY: the colour functions write values only.
        unsafe { crate::decode::as_uninit(b) }
    }

    #[test]
    fn neutral_chroma_is_gray() {
        let mut out = [0u8; 9];
        ycc_to_rgb(&[0, 128, 255], &[128; 3], &[128; 3], w(&mut out));
        assert_eq!(out, [0, 0, 0, 128, 128, 128, 255, 255, 255]);
    }

    #[test]
    fn saturated_red_clamps() {
        let mut out = [0u8; 3];
        ycc_to_rgb(&[76], &[85], &[255], w(&mut out));
        assert_eq!(out[0], 254);
        assert!(out[1] < 5 && out[2] < 5);
    }
}
