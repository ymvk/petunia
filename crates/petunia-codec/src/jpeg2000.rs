// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! JPEG 2000 tiles, as every reader that stores them decodes one.
//!
//! A container names a tile's size and sample width, and the codestream names
//! them again. [`decode_tile`] decodes the codestream on the threads the read
//! may use, checks the two agree, and hands back the samples with what the
//! codestream said of its components. What the components mean is the
//! container's to say, so undoing a colour transform the codestream left in
//! place stays with the reader, which calls [`color`] for it.

use petunia_core::{Error, Result};

/// The inverse colour transforms a reader applies to a tile whose codestream
/// left its components transformed.
pub use petunia_jpeg2000::color;

/// One decoded tile.
#[derive(Debug)]
pub struct Tile {
    /// The samples, interleaved by component. A sample is one byte, or two in
    /// the host's order when the tile was decoded wide, and then it is the
    /// value the codestream stores: a 12-bit one is 0 to 4095, and a signed one
    /// its two's complement.
    pub data: Vec<u8>,
    /// The components the codestream holds.
    pub components: u8,
    /// Whether the decoder undid the codestream's own multiple-component
    /// transform. When it did not, the components are as stored, and a
    /// container that calls them YCbCr needs [`color`] to make them RGB.
    pub mct_applied: bool,
}

/// Decode one codestream that its container says is `width` by `height`.
///
/// `wide` asks for 16-bit samples, which a container with more than 8 bits
/// per sample needs. The code-blocks spread over the threads the calling read
/// may use, which is one inside a parallel tile walk.
///
/// # Errors
///
/// [`Error::UnsupportedFormat`] for a codestream feature the decoder lacks,
/// and [`Error::InvalidFormat`] for a codestream that does not decode or whose
/// size is not the container's.
pub fn decode_tile(bytes: &[u8], wide: bool, width: u32, height: u32) -> Result<Tile> {
    decode_tile_as(bytes, wide, false, width, height)
}

/// [`decode_tile`] with 8-bit samples for a codestream whose container calls
/// its components YCbCr. A tile of three comes back in RGB, as
/// [`color::ict_inverse_rgb8_inplace`] makes it; any other is left as it is.
///
/// # Errors
///
/// As [`decode_tile`].
pub fn decode_tile_ycc(bytes: &[u8], width: u32, height: u32) -> Result<Tile> {
    decode_tile_as(bytes, false, true, width, height)
}

fn decode_tile_as(bytes: &[u8], wide: bool, ycc: bool, width: u32, height: u32) -> Result<Tile> {
    // A codestream that declares another size than the tile it is stored as
    // is refused before the decoder makes buffers of that size: a damaged
    // header may claim an image of gigabytes.
    if let Some(got) = petunia_jpeg2000::peek_size(bytes)
        && got != (width, height)
    {
        return Err(Error::InvalidFormat(format!(
            "jpeg2000 tile {}x{} doesn't match declared {width}x{height}",
            got.0, got.1
        )));
    }
    let threads = petunia_core::concurrency::inner_parallelism();
    let failed = |e| match e {
        petunia_jpeg2000::DecodeError::Unsupported(msg) => Error::UnsupportedFormat(msg),
        other => Error::InvalidFormat(format!("jpeg2000 decode failed: {other}")),
    };
    let (got, tile) = if wide {
        let t = petunia_jpeg2000::with_threads(threads, || petunia_jpeg2000::decode_tile_u16(bytes)).map_err(failed)?;
        ((t.width, t.height), Tile { data: t.data, components: t.components, mct_applied: t.mct_applied })
    } else {
        let decode = if ycc { petunia_jpeg2000::decode_tile_u8_ycc } else { petunia_jpeg2000::decode_tile_u8 };
        let t = petunia_jpeg2000::with_threads(threads, || decode(bytes)).map_err(failed)?;
        ((t.width, t.height), Tile { data: t.data, components: t.components, mct_applied: t.mct_applied })
    };
    if got != (width, height) {
        return Err(Error::InvalidFormat(format!(
            "jpeg2000 tile {}x{} doesn't match declared {width}x{height}",
            got.0, got.1
        )));
    }
    Ok(tile)
}
