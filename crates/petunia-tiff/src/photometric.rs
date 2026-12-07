// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Photometric fix-ups applied after decode.
//!
//! Baseline TIFF encodes grayscale two ways. `MINISBLACK` puts 0 at black and
//! is the modern default, and `MINISWHITE` puts 0 at white and comes from the
//! print world. The reader always returns min-is-black samples, so a MINISWHITE
//! tile is inverted per sample here, in host byte order after the endian swab.
//!
//! `PALETTE` expansion from ColorMap to RGB is scaffolded but not wired,
//! because it rewrites the pixel model from 1 channel to 3.

use petunia_core::SampleType;

/// Invert min-is-white samples to min-is-black, in place, host byte order.
///
/// The complement is taken over the sample's full value range, so `max - v`
/// for unsigned integers. Non-integer and signed forms are left untouched,
/// since MINISWHITE is a grayscale integer convention in practice.
pub(crate) fn invert_miniswhite(buf: &mut [u8], sample_type: SampleType) {
    match sample_type {
        SampleType::U8 => {
            for b in buf.iter_mut() {
                *b = !*b;
            }
        }
        SampleType::U16 => {
            for c in buf.as_chunks_mut::<2>().0 {
                let v = u16::from_ne_bytes([c[0], c[1]]);
                c.copy_from_slice(&(u16::MAX - v).to_ne_bytes());
            }
        }
        SampleType::U32 => {
            for c in buf.as_chunks_mut::<4>().0 {
                let v = u32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
                c.copy_from_slice(&(u32::MAX - v).to_ne_bytes());
            }
        }
        // Signed / float MINISWHITE has no well-defined complement here and
        // is vanishingly rare; leave the samples as decoded.
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invert_u8() {
        let mut b = vec![0u8, 1, 254, 255];
        invert_miniswhite(&mut b, SampleType::U8);
        assert_eq!(b, vec![255, 254, 1, 0]);
    }

    #[test]
    fn invert_u16() {
        let mut b = 0u16.to_ne_bytes().to_vec();
        b.extend_from_slice(&1000u16.to_ne_bytes());
        invert_miniswhite(&mut b, SampleType::U16);
        let v0 = u16::from_ne_bytes([b[0], b[1]]);
        let v1 = u16::from_ne_bytes([b[2], b[3]]);
        assert_eq!(v0, u16::MAX);
        assert_eq!(v1, u16::MAX - 1000);
    }
}
