// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Codestreams made here, for the headers no encoder writes.

use crate::bits::BandReader;
use crate::output::{threads, with_threads};
use crate::{DecodeError, decode, tile};

#[derive(Default)]
struct Writer {
    bytes: Vec<u8>,
    bits: usize,
}

impl Writer {
    /// `v` in `n` bits, the highest first.
    fn u(&mut self, n: u32, v: u64) -> &mut Writer {
        for i in (0..n).rev() {
            if self.bits.is_multiple_of(8) {
                self.bytes.push(0);
            }
            *self.bytes.last_mut().unwrap() |= ((v >> i & 1) as u8) << (7 - self.bits % 8);
            self.bits += 1;
        }
        self
    }

    fn align(&mut self) -> &mut Writer {
        self.bits = self.bits.next_multiple_of(8);
        self
    }
}

/// A frequency-mode image of the DC, lowpass and highpass bands.
struct Stream {
    width: u32,
    height: u32,
    /// 16-bit samples, with this SHIFT_BITS, instead of 8-bit ones.
    shift: Option<u64>,
    /// One is grey, any other count N-component.
    components: u64,
    /// Tile columns and rows, each but the last of one macroblock.
    tiles: (u32, u32),
    /// Bytes of zeros after each band's start code.
    band: usize,
}

impl Default for Stream {
    fn default() -> Stream {
        Stream { width: 16, height: 16, shift: None, components: 1, tiles: (1, 1), band: 400 }
    }
}

impl Stream {
    /// The headers, up to the index table.
    fn header(&self) -> Writer {
        let mut w = Writer::default();
        let several = self.tiles != (1, 1);
        // The signature, the codec's versions, soft tiles in the frequency
        // order, the index table, and no overlap filter.
        w.u(64, 0x574D_5048_4F54_4F00).u(4, 1).u(1, 0).u(3, 1);
        w.u(1, several.into()).u(1, 1).u(3, 0).u(1, 1).u(2, 0).u(1, 0).u(1, 1);
        w.u(1, 0).u(1, 0).u(1, 0).u(1, 1).u(1, 0).u(1, 0);
        w.u(4, if self.components == 1 { 0 } else { 6 }).u(4, if self.shift.is_some() { 2 } else { 1 });
        w.u(32, u64::from(self.width) - 1).u(32, u64::from(self.height) - 1);
        if several {
            w.u(12, u64::from(self.tiles.0) - 1).u(12, u64::from(self.tiles.1) - 1);
            for _ in 2..self.tiles.0 + self.tiles.1 {
                w.u(16, 1);
            }
        }
        // The image plane: its format, not scaled, no flexbits.
        w.u(3, if self.components == 1 { 0 } else { 6 }).u(1, 0).u(4, 1);
        match self.components {
            1 => {}
            n @ 2..16 => {
                w.u(4, n - 1).u(4, 0);
            }
            n => {
                w.u(4, 15).u(12, n - 16);
            }
        }
        if let Some(shift) = self.shift {
            w.u(8, shift);
        }
        // A quantiser of 1 for each band, for every component.
        for band in 0..3 {
            if band > 0 {
                w.u(1, 0);
            }
            w.u(1, 1);
            if self.components > 1 {
                w.u(2, 0);
            }
            w.u(8, 1);
        }
        w.align();
        w
    }

    /// The whole codestream of an image of one tile.
    fn bytes(&self) -> Vec<u8> {
        let mut w = self.header();
        w.u(16, 1);
        for band in 0..3 {
            w.u(16, (band * (4 + self.band)) as u64);
        }
        w.u(16, 0);
        for _ in 0..3 {
            w.u(24, 1).u(8, 0);
            w.bytes.extend(vec![0; self.band]);
            w.bits = 8 * w.bytes.len();
        }
        w.bytes
    }

    /// The samples of the whole image, the same on one thread and on several.
    fn decoded(&self) -> Result<(u32, u32, usize), DecodeError> {
        let bytes = self.bytes();
        let of = |n| with_threads(n, || decode(&bytes)).map(|(h, components, _)| (h.width, h.height, components));
        let one = of(1);
        assert_eq!(one.as_ref().ok(), of(4).as_ref().ok());
        one
    }
}

#[test]
fn components_past_a_coded_block_pattern_are_refused() {
    for components in [1, 2, 4, 15, 16, 17, 31, 32] {
        let got = Stream { components, band: 20_000, ..Stream::default() }.decoded();
        assert_eq!(got.unwrap(), (16, 16, components as usize));
    }
    for components in [33, 40, 255, 256, 4111] {
        let got = Stream { components, band: 20_000, ..Stream::default() }.decoded();
        assert!(matches!(got, Err(DecodeError::Unsupported(_))), "{components}: {got:?}");
    }
}

#[test]
fn a_shift_past_32_bits_is_refused() {
    for shift in 0..32 {
        Stream { shift: Some(shift), ..Stream::default() }.decoded().unwrap();
    }
    for shift in [32, 33, 64, 255] {
        let got = Stream { shift: Some(shift), ..Stream::default() }.decoded();
        assert!(matches!(got, Err(DecodeError::OutOfRange(_))), "{shift}: {got:?}");
    }
}

#[test]
fn a_size_its_margins_take_past_32_bits_is_refused() {
    for (width, height) in [(u32::MAX, 16), (u32::MAX - 5, 16), (16, u32::MAX), (u32::MAX, u32::MAX)] {
        let got = Stream { width, height, ..Stream::default() }.decoded();
        assert!(matches!(got, Err(DecodeError::OutOfRange(_))), "{width} x {height}: {got:?}");
    }
}

#[test]
fn an_image_of_more_macroblocks_than_the_data_has_bits_is_refused() {
    for (width, height) in [(1 << 16, 1 << 16), (u32::MAX - 15, u32::MAX - 15), (16, 1 << 24)] {
        let got = Stream { width, height, ..Stream::default() }.decoded();
        assert!(matches!(got, Err(DecodeError::Truncated { .. })), "{width} x {height}: {got:?}");
    }
    // One whose data goes on for as long as its macroblocks do is not.
    let flat = Stream { width: 256, height: 256, band: 20_000, ..Stream::default() };
    assert_eq!(flat.decoded().unwrap(), (256, 256, 1));
}

#[test]
fn an_image_of_more_coded_components_than_the_data_has_bits_is_refused() {
    // 64 macroblocks, whose DC coefficients take a bit or more a component:
    // 256 bytes at 32 components. The headers and all three bands have fewer.
    let of = |side, components, band| Stream { width: side, height: side, components, band, ..Stream::default() }.decoded();
    for (components, band) in [(32, 40), (16, 5)] {
        let got = of(128, components, band);
        let want = "coded tiles, too few bytes for the image's size";
        assert!(matches!(got, Err(DecodeError::Truncated { at, .. }) if at == want), "{components}: {got:?}");
    }
    for (side, components) in [(128, 1), (64, 16), (32, 32)] {
        assert_eq!(of(side, components, 20_000).unwrap(), (side, side, components as usize));
    }
}

#[test]
fn an_index_table_longer_than_the_data_is_refused() {
    let mut w = Stream { width: 1 << 16, height: 1 << 16, tiles: (4096, 4096), ..Stream::default() }.header();
    w.u(16, 1);
    w.bytes.extend([0; 200]);
    let got = decode(&w.bytes);
    assert!(matches!(got, Err(DecodeError::Truncated { at: "index table", .. })), "{:?}", got.err());
}

#[test]
fn every_one_of_sixteen_quantisers_can_be_named() {
    let index = |bits: u64, count| tile::decode_qp_index(&mut BandReader::at(&bits.to_be_bytes().repeat(4), 0), count);
    for count in 1..=16usize {
        assert_eq!(index(0, count).unwrap(), 0, "the first of {count}");
        // The flag, then enough bits for the last of them.
        let most = count.saturating_sub(2) as u64;
        let bits = if count <= 2 { 0 } else { 64 - most.leading_zeros() };
        let last = index((1 << 63) | most.checked_shl(63 - bits).unwrap(), count).unwrap();
        assert_eq!(last as usize, (count - 1).max(1), "the last of {count}");
    }
    assert!(index(0, 17).is_err());
}

#[test]
fn a_thread_budget_ends_with_its_closure() {
    assert_eq!(with_threads(3, threads), 3);
    assert!(std::panic::catch_unwind(|| with_threads(3, || panic!("inside"))).is_err());
    assert_eq!(threads(), 1);
}
