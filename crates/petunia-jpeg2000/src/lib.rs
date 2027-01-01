// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A pure-Rust JPEG 2000 decoder for the whole-slide-histology subset of
//! ISO/IEC 15444-1 Part 1.
//!
//! This is the shared codec behind the readers that pull JPEG 2000 tiles from a
//! slide. It needs no native dependency. Its `unsafe` is the unchecked reads
//! and writes of the Tier-1 passes (`ebcot`, `mq`) alone, and every other
//! function is denied any.
//!
//! # Codec
//!
//! Full Part 1 decode path. [`decode_any`] dispatches on the magic prefix. A
//! JP2 container (`0000 000C 6A50 2020 ...`) flows through [`container`] to
//! extract the embedded codestream; a raw codestream (`FF 4F FF 51 ...`) goes
//! straight to [`codestream`]. From there the stages run as follows.
//!
//! 1. [`codestream`] parses the main header (`SIZ`, `COD`, `COC`, `QCD`,
//!    `QCC`, `RGN`, `POC`, `PPM`, `TLM`, `PLM`, `CRG`, `COM`) into a
//!    [`CodestreamHeader`].
//! 2. `tilepart` walks the tile-part sequence, concatenating multi-part
//!    tiles and collecting per-tile marker overrides.
//! 3. Each tile is then driven end-to-end: geometry via `geometry` and
//!    `precinct`, packet headers via `packet` (bit-stuffed reads from
//!    `bit_reader`), Tier-1 via `ebcot` (MQ decoder in `mq`), inverse
//!    quantization via `quant`, inverse DWT via `dwt`, and inverse RCT /
//!    ICT via [`color`]. Hot paths are vectorised with `wide`.
//!
//! On x86_64 the modules of step 3 are compiled twice, once for the x86-64
//! baseline and once for x86-64-v3 (AVX2, BMI2, LZCNT and the rest), and
//! [`decode_tile_u8`], [`decode_tile_u16`] and [`decode_any`] run the second
//! where the CPU has those features.
//!
//! Handles both reversible (5-3 + RCT) and irreversible (9-7 + ICT)
//! transforms, all five progression orders (LRCP / RLCP / RPCL / PCRL /
//! CPRL), multi-POC tile-parts, multi-tile codestreams with non-aligned
//! origins, the six Part 1 code-block style bits (`LAZY`, `RESET`, `TERMALL`,
//! `VSC`, `SEGSYM`, `PTERM`), RGN MAXSHIFT ROI, per-component COC overrides,
//! and 1-257 components at arbitrary subsampling with signed / unsigned
//! samples up to 16 bits.
//!
//! # API
//!
//! [`decode_tile_u8`] and [`decode_tile_u16`] return interleaved pixels ready
//! for a reader, upsampling subsampled components to the full tile grid.
//! [`decode_any`] returns per-component `i32` samples at their native grid.
//!
//! [`with_threads`] sets how many threads Tier-1 may use for one tile's
//! code-blocks. The caller supplies the budget, which is every core for a
//! stand-alone read and `1` inside a parallel tile walk, so code-block and tile
//! parallelism
//! never oversubscribe. Unsupported features surface as
//! [`DecodeError::Unsupported`].
//!
//! Correctness is pinned by the ISO/IEC 15444-4 Class 1 conformance suite.
//!
//! # Limitations
//!
//! Four things are out of scope, being Part 2 and later extensions, windowed
//! or partial decode,
//! half-resolution decode, sparse-array tile storage, multi-threaded DWT,
//! encoding, and JP2 palette expansion.

// `unsafe` only where a function allows it: the Tier-1 passes' unchecked
// reads and writes of their column grid (ebcot.rs), whose bounds each pass
// asserts once before its loops, and the MQ decoder's reads of its input
// (mq.rs).
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
// Codec inner loops (Tier-1 decode, subband interleave, tag-tree walks) index
// parallel arrays and reuse the index for bit-plane / geometry arithmetic, so
// explicit `for i in 0..n` is the clearest and most cache-predictable form.
#![allow(clippy::needless_range_loop)]

// The compiler inlines a private function into its only caller, however large
// both are. The `inline(never)` attributes that name the crate root keep the hot
// functions of that kind where they stood when the speed of the decoder was
// measured, which is out of line, but for those the x86-64 copy had inlined.

// The modules `x86_v3_copy!` compiles a second time wrap their items in
// this. Here it passes them through; inside the copy it stamps them.
macro_rules! x86_v3_items {
    ($($items:tt)*) => { $($items)* };
}

pub mod codestream;
pub mod color;
pub mod container;
pub mod error;

mod bit_reader;
mod blocks;
mod decode;
mod dwt;
mod dwt_rows;
mod ebcot;
mod geometry;
mod ht;
mod ht_cleanup;
mod ht_tables;
mod image;
mod markers;
mod mq;
mod overrides;
mod packet;
mod packet_walk;
mod precinct;
mod quant;
mod recycle;
mod sparse;
mod synthesis;
mod tag_tree;
mod tile_out;
mod tilepart;

pub use error::{DecodeError, Result};
pub use codestream::{peek_size, CodestreamHeader, SizComponent, SizSegment};
pub use image::{with_threads, Image, ImageComponent, TileU16, TileU8};

/// The row source [`inverse_level_53_rows`] takes. Given row `y` of a level,
/// it fills that row's low-pass and high-pass halves.
pub type RowHalves<'a> = dyn FnMut(usize, &mut [i32], &mut [i32]) + 'a;

petunia_macros::x86_v3_copy! {
    mod v3 = [
        bit_reader, blocks, color, decode, dwt, dwt_rows, ebcot, geometry, ht, ht_cleanup, ht_tables, mq, overrides,
        packet, packet_walk, precinct, quant, synthesis, tag_tree, tile_out,
    ];
    /// Decode a JPEG 2000 codestream (raw or JP2) and materialise an 8-bit
    /// interleaved tile.
    ///
    /// Subsampled components are nearest-neighbour upsampled to the full image
    /// grid; samples are clamped to `[0, 255]`. This is the shape every
    /// histology reader in this workspace wants from a J2K tile. A caller that
    /// needs 16-bit output or per-component i32 samples should use
    /// [`decode_any`] directly.
    pub fn decode_tile_u8 = decode::decode_tile_u8;
    /// [`decode_tile_u8`] of components the container calls YCbCr, in RGB.
    pub fn decode_tile_u8_ycc = decode::decode_tile_u8_ycc;
    /// [`decode_tile_u8`] at 16 bits per sample.
    pub fn decode_tile_u16 = decode::decode_tile_u16;
    /// Decode a raw codestream or a JP2 file into per-component samples at
    /// their native grid.
    pub fn decode_any = decode::decode_any;
    /// One level of the inverse 5-3 transform into `out`, the `w x h` level row
    /// by row, with its subbands handed over a row at a time.
    ///
    /// `px` and `py` are the parities of the level's origin. `halves(y, lo, hi)`
    /// fills the low-pass and high-pass halves of row `y`, which is row `y / 2`
    /// of `LL` and `HL` when `y` has the parity `py`, and of `LH` and `HH`
    /// otherwise. `lo` holds `w / 2` samples, rounded up when `px` is 0, and
    /// `hi` the rest. Each row is asked for once, in order, so the caller needs
    /// no plane per subband. Every sample of `out` is written. `false`, with
    /// `out` untouched, when `out` is not `w * h` long.
    pub fn inverse_level_53_rows = dwt::inverse_level_53_rows;
}
