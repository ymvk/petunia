// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A pure-Rust WebP decoder for still images, after RFC 9649 and RFC 6386.
//!
//! [`decode_into`] decodes a whole file held in memory into an interleaved
//! RGB or RGBA buffer, and [`decode`] into a new one; [`info`] reads the
//! headers alone. TIFF stores WebP tiles this way (compression 50001), one
//! complete file a tile.
//!
//! # Coverage
//!
//! Simple and extended files holding one image: lossless (`VP8L`) images with
//! every transform, colour cache and group map, and lossy (`VP8 `) key frames
//! with the loop filter and an `ALPH` alpha plane, raw or lossless, with any
//! of its filters. Lossy images are upsampled and converted to RGB as the
//! format's reference decoder does by default, so the output matches it byte
//! for byte. An animated file is refused with [`Error::Unsupported`].
//!
//! # Example
//!
//! ```no_run
//! use petunia_webp::{Channels, decode, decode_into, info};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let file = std::fs::read("tile.webp")?;
//! let i = info(&file)?;
//! println!("{}x{}, alpha flag {}, lossy {}", i.width, i.height, i.alpha, i.lossy);
//!
//! let (i, rgb) = decode(&file, Channels::Rgb)?;
//! assert_eq!(rgb.len(), i.width as usize * i.height as usize * 3);
//!
//! let mut rgba = vec![0u8; i.width as usize * i.height as usize * 4];
//! decode_into(&file, Channels::Rgba, &mut rgba)?;
//! # Ok(())
//! # }
//! ```
//!
//! # Alpha
//!
//! RGBA output carries the alpha a lossless image stores, whatever its header
//! hint says, the decoded alpha plane of a lossy image, and 255 for a lossy
//! image without one. RGB output drops alpha.

#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

// The modules `x86_v3_copy!` compiles a second time wrap their items in
// this. Here it passes them through; inside the copy it stamps them.
macro_rules! x86_v3_items {
    ($($items:tt)*) => { $($items)* };
}

mod alpha;
mod error;
mod riff;
mod vp8;
mod vp8_bool;
mod vp8_dsp;
mod vp8_tables;
mod vp8l;
mod vp8l_bits;
mod vp8l_huffman;
mod vp8l_transform;

petunia_macros::x86_v3_copy! {
    mod v3 = [vp8, vp8_bool, vp8_dsp, vp8l, vp8l_bits, vp8l_huffman, vp8l_transform];
    /// Decode a `VP8L` chunk's stream into `out`.
    fn decode_lossless = vp8l::decode;
    /// Decode a headerless lossless stream of a known size into `out`.
    fn decode_lossless_headerless = vp8l::decode_headerless;
    /// Decode a `VP8 ` frame into `out`.
    fn decode_lossy = vp8::decode;
}

pub use error::{Error, Result};

use riff::Image;

/// Where a decoded lossy frame goes: `channels` bytes a pixel (3 or 4),
/// alpha left alone unless `opaque` asks for 255.
pub(crate) struct Target<'o> {
    pub(crate) bytes: &'o mut [u8],
    pub(crate) channels: usize,
    pub(crate) opaque: bool,
}

/// Where a decoded lossless image goes, rows top to bottom.
pub(crate) enum Out<'o> {
    /// Interleaved red, green, blue bytes.
    Rgb(&'o mut [u8]),
    /// Interleaved red, green, blue, alpha bytes.
    Rgba(&'o mut [u8]),
    /// Green alone, a byte a pixel: an alpha plane's values.
    Green(&'o mut [u8]),
}

/// What a file's headers say about its image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Info {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// The alpha flag: the extended header's in an extended file, and the
    /// lossless header's hint in a simple lossless one. A simple lossy file
    /// has none.
    pub alpha: bool,
    /// Whether the image is lossy (`VP8 `) rather than lossless (`VP8L`).
    pub lossy: bool,
}

/// The channels an output pixel holds, each one byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Channels {
    /// Red, green, blue.
    Rgb,
    /// Red, green, blue, alpha.
    Rgba,
}

impl Channels {
    /// Bytes a pixel takes.
    pub const fn count(self) -> usize {
        match self {
            Channels::Rgb => 3,
            Channels::Rgba => 4,
        }
    }
}

/// Read a file's headers without decoding its pixels.
///
/// # Errors
///
/// As [`decode_into`], for the headers.
pub fn info(data: &[u8]) -> Result<Info> {
    let layout = riff::parse(data)?;
    Ok(info_of(&layout))
}

fn info_of(layout: &riff::Layout<'_>) -> Info {
    Info {
        width: layout.width,
        height: layout.height,
        alpha: layout.alpha,
        lossy: matches!(layout.image, Image::Lossy { .. }),
    }
}

/// Decode a whole file into `out`, rows top to bottom, `channels` bytes a
/// pixel; `out` holds exactly `width * height * channels.count()` bytes.
///
/// # Errors
///
/// [`Error::NotWebp`] when the input is no WebP file, [`Error::Truncated`]
/// when it ends early, [`Error::Invalid`] when a header or the bitstream is
/// malformed, [`Error::Unsupported`] for animation, and
/// [`Error::OutputSize`] when `out` does not fit the image.
pub fn decode_into(data: &[u8], channels: Channels, out: &mut [u8]) -> Result<Info> {
    let layout = riff::parse(data)?;
    let info = info_of(&layout);
    let needed = info.width as usize * info.height as usize * channels.count();
    if out.len() != needed {
        return Err(Error::OutputSize { needed, given: out.len() });
    }
    match layout.image {
        Image::Lossless(body) => decode_lossless(
            body,
            match channels {
                Channels::Rgb => Out::Rgb(out),
                Channels::Rgba => Out::Rgba(out),
            },
        ),
        Image::Lossy { frame, alpha } => {
            let (w, h) = (info.width as usize, info.height as usize);
            match (channels, alpha) {
                (Channels::Rgb, alpha) => {
                    // RGB output drops alpha, but a damaged alpha chunk still
                    // fails the image, as it does in the reference decoder.
                    if let Some(plane) = alpha {
                        alpha::plane(plane, w, h)?;
                    }
                    decode_lossy(frame, w, h, Target { bytes: out, channels: 3, opaque: false })
                }
                (Channels::Rgba, Some(plane)) => {
                    alpha::decode(plane, w, h, out)?;
                    decode_lossy(frame, w, h, Target { bytes: out, channels: 4, opaque: false })
                }
                (Channels::Rgba, None) => {
                    decode_lossy(frame, w, h, Target { bytes: out, channels: 4, opaque: true })
                }
            }
        }
    }?;
    Ok(info)
}

/// Decode a whole file into a new buffer, as [`decode_into`] does.
///
/// The buffer has the size the file's header gives, of up to 16,384 pixels
/// a side, and a file of a few bytes can be an image of one colour of any
/// size. For data of unknown origin, read [`info`] first and refuse an image
/// there is no room for. A file whose data ends early fails at the row where
/// it ends, and the rows after it are never written.
///
/// # Errors
///
/// As [`decode_into`].
pub fn decode(data: &[u8], channels: Channels) -> Result<(Info, Vec<u8>)> {
    let info = info(data)?;
    let mut out = vec![0u8; info.width as usize * info.height as usize * channels.count()];
    decode_into(data, channels, &mut out)?;
    Ok((info, out))
}
