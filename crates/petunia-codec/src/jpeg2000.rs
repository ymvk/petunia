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

/// The size a tile's headers give it, or `None` when they do not parse, which
/// the decoder then reports.
fn declared_size(bytes: &[u8]) -> Option<(u32, u32)> {
    use petunia_jpeg2000::{codestream, container};
    let size = petunia_jpeg2000::peek_size(bytes);
    if size.is_some() {
        return size;
    }
    // A JP2 file, or a codestream whose SIZ segment comes late.
    let codestream = match container::sniff(bytes).ok()? {
        container::ContainerKind::RawCodestream => bytes,
        container::ContainerKind::Jp2 => container::find_codestream(bytes).ok()?,
    };
    let siz = codestream::parse_main_header(codestream).ok()?.siz;
    // The first component's, as the decoder gives the size of what it decodes.
    let (x, y) = siz.components.first().map(|c| (u32::from(c.xrsiz), u32::from(c.yrsiz)))?;
    Some((siz.xsiz.div_ceil(x) - siz.xosiz.div_ceil(x), siz.ysiz.div_ceil(y) - siz.yosiz.div_ceil(y)))
}

fn decode_tile_as(bytes: &[u8], wide: bool, ycc: bool, width: u32, height: u32) -> Result<Tile> {
    // A codestream that declares another size than the tile it is stored as
    // is refused before the decoder makes buffers of that size: a damaged
    // header may claim an image of gigabytes.
    if let Some(got) = declared_size(bytes)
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
        let mut t = petunia_jpeg2000::with_threads(threads, || petunia_jpeg2000::decode_tile_u16(bytes)).map_err(failed)?;
        petunia_kernels::swap::little_endian(&mut t.data, 2);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(marker: u8, body: &[u8]) -> Vec<u8> {
        [&[0xFF, marker][..], &(body.len() as u16 + 2).to_be_bytes(), body].concat()
    }

    /// The headers of a grey image of one tile, `side` samples a side on a grid
    /// of `step` times that, after the segments `before`.
    fn headers(side: u32, step: u8, before: &[u8]) -> Vec<u8> {
        let grid = side * u32::from(step);
        let siz: Vec<u8> = [0, 0]
            .into_iter()
            .chain([grid, grid, 0, 0, grid, grid, 0, 0].iter().flat_map(|v| v.to_be_bytes()))
            .chain([0, 1, 7, step, step])
            .collect();
        let cod = segment(0x52, &[0, 0, 0, 1, 0, 0, 4, 4, 0, 1]);
        [&[0xFF, 0x4F][..], before, &segment(0x51, &siz), &cod, &segment(0x5C, &[0x40, 9 << 3])].concat()
    }

    /// `headers` with a tile of one empty packet after them, which is grey.
    fn grey(headers: Vec<u8>) -> Vec<u8> {
        [headers, segment(0x90, &[0, 0, 0, 0, 0, 0, 0, 1]), vec![0xFF, 0x93, 0, 0xFF, 0xD9]].concat()
    }

    fn jp2(codestream: Vec<u8>) -> Vec<u8> {
        let codestream_box = [&(codestream.len() as u32 + 8).to_be_bytes()[..], b"jp2c", &codestream].concat();
        [&b"\0\0\0\x0CjP  \r\n\x87\n"[..], &codestream_box].concat()
    }

    /// A tile of another size than its container's is refused by its headers,
    /// however they are wrapped, before anything is decoded.
    #[test]
    fn a_tile_of_another_size_is_refused_before_it_is_decoded() {
        let comment = segment(0x64, &[0, 0, 1]);
        for (what, before, wrapped) in [
            ("a codestream", &[][..], false),
            ("a JP2 file", &[], true),
            ("a codestream with SIZ second", &comment, false),
        ] {
            let wrap = |b: Vec<u8>| if wrapped { jp2(b) } else { b };
            for wide in [false, true] {
                let whole = wrap(grey(headers(16, 1, before)));
                let tile = decode_tile(&whole, wide, 16, 16).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert_eq!(tile.data.len(), 256 * (1 + usize::from(wide)), "{what}");
                // Headers and a tile cut short, which no decode gets through.
                let cut = wrap([headers(64, 1, before), vec![0xFF, 0x90]].concat());
                let e = decode_tile(&cut, wide, 16, 16).unwrap_err().to_string();
                assert!(e.contains("jpeg2000 tile 64x64 doesn't match declared 16x16"), "{what}: {e}");
            }
        }
    }

    /// Samples of 16 bits are numbers of the machine, whatever its byte order.
    /// Those of a blank 12-bit tile are half the range.
    #[test]
    fn wide_samples_are_in_the_order_of_the_machine() {
        let mut headers = headers(16, 1, &[]);
        let depth = headers.windows(4).position(|w| w == [1, 7, 1, 1]).expect("the component") + 1;
        headers[depth] = 11;
        let tile = decode_tile(&grey(headers), true, 16, 16).unwrap();
        assert_eq!(tile.data.as_chunks::<2>().0.iter().map(|s| u16::from_ne_bytes(*s)).collect::<Vec<_>>(), [2048; 256]);
    }

    /// A JP2 file's size is its first component's, as the decoder gives it.
    #[test]
    fn a_jp2_tile_on_a_finer_grid_decodes() {
        let tile = decode_tile(&jp2(grey(headers(16, 2, &[]))), false, 16, 16).unwrap();
        assert_eq!(tile.data, [128; 256]);
    }
}
