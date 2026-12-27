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
//! A `PALETTE` page stores one index a pixel, which its `ColorMap` turns into a
//! colour (`ColorMap`). The map's entries are 16-bit, and the colours read as
//! 8-bit RGB.

use petunia_core::{Error, Result, SampleType};

/// A page's `ColorMap` as 8-bit colours, one for each value an index can take.
pub(crate) struct ColorMap(Box<[[u8; 3]]>);

impl ColorMap {
    /// The map of a page whose indices have `bits` bits, 8 or 16, from the
    /// tag's values, which are every red, then every green, then every blue.
    ///
    /// The high byte of an entry is its 8-bit value. A map with no entry above
    /// 255 was written in 8 bits, against the standard but in use, and is read
    /// as it is.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] when the map is not `3 * 2^bits` values.
    pub(crate) fn new(values: &[u32], bits: u8) -> Result<ColorMap> {
        let n = 1usize << bits;
        if values.len() != 3 * n {
            return Err(Error::InvalidFormat(format!(
                "tiff: a colour map of {} values for {bits}-bit indices, which need {}",
                values.len(),
                3 * n
            )));
        }
        let shift = if values.iter().all(|&v| v <= 255) { 0 } else { 8 };
        let entry = |c: usize, i: usize| (values[c * n + i] >> shift) as u8;
        Ok(ColorMap((0..n).map(|i| [entry(0, i), entry(1, i), entry(2, i)]).collect()))
    }

    /// The brightest colour, when the map is a straight ramp from black up to
    /// it, so that index `i` is that colour at `i` parts of the last index.
    ///
    /// Such a map is a grey image's display colour, and the indices are the
    /// image. An entry may be off by two from the ramp, which covers the ways
    /// it is rounded.
    pub(crate) fn ramp(&self) -> Option<[u8; 3]> {
        let last = self.0.len() - 1;
        let top = self.0[last];
        let on = |i: usize, c: usize| (i * usize::from(top[c]) / last).abs_diff(usize::from(self.0[i][c])) <= 2;
        (top != [0; 3] && (0..=last).all(|i| (0..3).all(|c| on(i, c)))).then_some(top)
    }

    /// The colours of 8-bit or 16-bit host-order `indices` into `out`, three
    /// bytes a pixel.
    pub(crate) fn expand(&self, indices: &[u8], index: SampleType, out: &mut [u8]) {
        let pixels = out.as_chunks_mut::<3>().0;
        if let (SampleType::U8, Some(map)) = (index, self.0.first_chunk::<256>()) {
            for (px, &i) in pixels.iter_mut().zip(indices) {
                *px = map[usize::from(i)];
            }
        } else if let Some(map) = self.0.first_chunk::<65536>() {
            for (px, &i) in pixels.iter_mut().zip(indices.as_chunks::<2>().0) {
                *px = map[usize::from(u16::from_ne_bytes(i))];
            }
        }
    }

    /// [`ColorMap::expand`] where the indices are the last bytes of `out`.
    ///
    /// Going forwards, a pixel's three bytes never reach an index that is still
    /// to be read.
    pub(crate) fn expand_within(&self, index: SampleType, out: &mut [u8]) {
        let pixels = out.len() / 3;
        if let (SampleType::U8, Some(map)) = (index, self.0.first_chunk::<256>()) {
            let from = out.len() - pixels;
            for p in 0..pixels {
                let px = map[usize::from(out[from + p])];
                out[3 * p..3 * p + 3].copy_from_slice(&px);
            }
        } else if let Some(map) = self.0.first_chunk::<65536>() {
            let from = out.len() - 2 * pixels;
            for p in 0..pixels {
                let i = u16::from_ne_bytes([out[from + 2 * p], out[from + 2 * p + 1]]);
                out[3 * p..3 * p + 3].copy_from_slice(&map[usize::from(i)]);
            }
        }
    }
}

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

    /// A map whose entries differ in every channel.
    fn map(bits: u8) -> (ColorMap, impl Fn(usize) -> [u8; 3]) {
        let n = 1u32 << bits;
        let colour = move |i: u32| [i * 40 % 65536, 65535 - i * 7 % 65536, (i ^ 0x2A) * 200 % 65536];
        let values: Vec<u32> = (0..3).flat_map(|c| (0..n).map(move |i| colour(i)[c])).collect();
        (ColorMap::new(&values, bits).unwrap(), move |i| colour(i as u32).map(|v| (v >> 8) as u8))
    }

    #[test]
    fn indices_become_their_colours() {
        for (bits, index) in [(8u8, SampleType::U8), (16, SampleType::U16)] {
            let (map, colour) = map(bits);
            for pixels in [0usize, 1, 2, 3, 5, 700] {
                let values: Vec<usize> = (0..pixels).map(|p| (p * 40_503 + 17) % (1 << bits)).collect();
                let indices: Vec<u8> = match index {
                    SampleType::U8 => values.iter().map(|&v| v as u8).collect(),
                    _ => values.iter().flat_map(|&v| (v as u16).to_ne_bytes()).collect(),
                };
                let want: Vec<u8> = values.iter().flat_map(|&v| colour(v)).collect();
                let mut out = vec![0; 3 * pixels];
                map.expand(&indices, index, &mut out);
                assert_eq!(out, want, "{pixels} pixels of {bits}-bit indices");
                let mut within = vec![0; 3 * pixels - indices.len()];
                within.extend(&indices);
                map.expand_within(index, &mut within);
                assert_eq!(within, want, "{pixels} pixels of {bits}-bit indices in place");
            }
        }
    }

    #[test]
    fn a_map_written_in_8_bits_is_read_as_it_is() {
        let eight: Vec<u32> = (0..768).map(|v| v % 256).collect();
        assert_eq!(ColorMap::new(&eight, 8).unwrap().0[200], [200; 3]);
        let sixteen: Vec<u32> = eight.iter().map(|v| v * 257).collect();
        assert_eq!(ColorMap::new(&sixteen, 8).unwrap().0[200], [200; 3]);
        for short in [0, 3, 765, 769] {
            assert!(ColorMap::new(&vec![0; short], 8).is_err(), "{short} values");
        }
    }

    #[test]
    fn only_a_straight_ramp_is_a_display_colour() {
        let of = |f: &dyn Fn(u32) -> [u32; 3]| {
            let values: Vec<u32> = (0..3).flat_map(|c| (0..256).map(move |i| (i, c))).map(|(i, c)| f(i)[c] * 257).collect();
            ColorMap::new(&values, 8).unwrap().ramp()
        };
        assert_eq!(of(&|i| [i, i, i]), Some([255; 3]));
        assert_eq!(of(&|i| [0, i, 0]), Some([0, 255, 0]));
        assert_eq!(of(&|i| [i, i * 128 / 256, 0]), Some([255, 127, 0]));
        assert_eq!(of(&|_| [0; 3]), None);
        assert_eq!(of(&|i| [255 - i, 0, 0]), None);
        assert_eq!(of(&|i| [i, i * i / 255, 0]), None);
        assert_eq!(of(&|i| [i * 37 % 256, i, i]), None);
    }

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
