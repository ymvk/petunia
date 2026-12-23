// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The RIFF container: which chunk holds the image, and its alpha.
//!
//! A simple file holds one `VP8 ` or `VP8L` chunk right after the header. An
//! extended file starts with `VP8X`, may hold metadata and an `ALPH` chunk,
//! and then the image chunk. Sizes are checked against both the RIFF size and
//! the input, so a chunk never reaches past either.
//!
//! Input without the RIFF header is read as the format's reference decoder
//! reads it: a bare image chunk, perhaps after an `ALPH` chunk and others, or
//! a bare bitstream. A bitstream may also follow the RIFF header without its
//! chunk header. Only a bare `VP8X` chunk is refused.

use crate::error::{Error, Result};

/// What the container says about the image, before any pixel is decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Layout<'a> {
    pub width: u32,
    pub height: u32,
    /// The alpha flag: the `VP8X` one in an extended file, the header bit of
    /// a simple lossless one, and never for a simple lossy one.
    pub alpha: bool,
    pub image: Image<'a>,
}

/// The image's bitstream: everything from the start of its chunk's payload to
/// the end of the input, as the format's reference decoder reads it. The
/// chunk's size bounds the chunk, not the stream, so a stream that runs into
/// what follows (a padding byte, a metadata chunk) still decodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Image<'a> {
    Lossless(&'a [u8]),
    Lossy { frame: &'a [u8], alpha: Option<&'a [u8]> },
}

const VP8X_SIZE: u32 = 10;
const ANIMATION: u8 = 0x02;
const ALPHA: u8 = 0x10;

/// The largest payload a chunk may declare; a larger one is refused.
const PAYLOAD_LIMIT: u32 = u32::MAX - 9;

fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn le24(b: &[u8], at: usize) -> u32 {
    u32::from(b[at]) | u32::from(b[at + 1]) << 8 | u32::from(b[at + 2]) << 16
}

/// The bytes a chunk with `payload` bytes takes: its 8-byte header, the
/// payload, and a padding byte after an odd payload.
fn span(payload: u32) -> Result<u64> {
    if payload > PAYLOAD_LIMIT {
        return Err(Error::Invalid("chunk size"));
    }
    Ok(8 + u64::from(payload) + u64::from(payload & 1))
}

/// Read the container of a whole file.
pub(crate) fn parse(data: &[u8]) -> Result<Layout<'_>> {
    if data.len() < 12 || &data[..4] != b"RIFF" {
        return bare(data);
    }
    if &data[8..12] != b"WEBP" {
        return Err(Error::NotWebp);
    }
    let riff = le32(data, 4);
    if !(12..=PAYLOAD_LIMIT).contains(&riff) {
        return Err(Error::Invalid("RIFF size"));
    }
    if riff as usize > data.len() - 8 {
        return Err(Error::Truncated("RIFF chunk"));
    }
    let whole = data;
    // Chunks end with the RIFF chunk; only a bitstream may run past it.
    let data = &data[..8 + riff as usize];
    let header = data.get(12..20).ok_or(Error::Truncated("chunk header"))?;
    if &header[..4] != b"VP8X" {
        return image(whole, 12, Some(riff), None).map(|(image, w, h, alpha)| Layout {
            width: w,
            height: h,
            alpha,
            image,
        });
    }
    if le32(header, 4) != VP8X_SIZE {
        return Err(Error::Invalid("VP8X chunk size"));
    }
    let vp8x = data.get(20..30).ok_or(Error::Truncated("VP8X chunk"))?;
    let flags = vp8x[0];
    let width = 1 + le24(vp8x, 4);
    let height = 1 + le24(vp8x, 7);
    if u64::from(width) * u64::from(height) > u64::from(u32::MAX) {
        return Err(Error::Invalid("canvas size"));
    }
    if flags & ANIMATION != 0 {
        return Err(Error::Unsupported("animation"));
    }
    let (at, alpha) = skip_to_image(data, 30, || Error::Invalid("chunk size"))?;
    // In an extended file the image chunk, padding and all, lies inside the
    // RIFF chunk as every other chunk does.
    if at as u64 + span(le32(data, at + 4))? > data.len() as u64 {
        return Err(Error::Invalid("image chunk size"));
    }
    let (image, w, h, _) = image(whole, at, Some(riff), alpha)?;
    if w != width || h != height {
        return Err(Error::Invalid("canvas size against image size"));
    }
    Ok(Layout { width, height, alpha: flags & ALPHA != 0, image })
}

/// Input without the RIFF header: the image chunk or its bitstream from the
/// start, or, when the input opens with `ALPH`, chunks up to the image chunk.
fn bare(data: &[u8]) -> Result<Layout<'_>> {
    let first = data.get(..8).ok_or(Error::NotWebp)?;
    let (at, alpha) = match &first[..4] {
        b"VP8X" => return Err(Error::Invalid("VP8X chunk outside RIFF")),
        b"ALPH" => skip_to_image(data, 0, || Error::Truncated("chunk"))?,
        _ => (0, None),
    };
    let (image, width, height, header_alpha) = image(data, at, None, alpha)?;
    // An `ALPH` chunk gives the image alpha just as the lossless header's
    // bit does.
    Ok(Layout { width, height, alpha: header_alpha || alpha.is_some(), image })
}

/// The chunks of `data` from `at` on, as their tag, where each starts and
/// its payload size, stepping over each by its padded size. The walk is
/// lazy: a chunk's size is checked against `data` only when the walk moves
/// past it, and a header that does not fit ends it with an error.
fn chunks(data: &[u8], mut at: usize, past: fn() -> Error) -> impl Iterator<Item = Result<(&[u8], usize, u32)>> {
    let mut next: Option<u64> = None;
    std::iter::from_fn(move || {
        if let Some(step) = next.take() {
            if step > data.len() as u64 {
                return Some(Err(past()));
            }
            at = step as usize;
        }
        let Some(head) = data.get(at..at + 8) else {
            return Some(Err(Error::Truncated("chunk header")));
        };
        let payload = le32(head, 4);
        next = Some(match span(payload) {
            Ok(span) => at as u64 + span,
            Err(e) => return Some(Err(e)),
        });
        Some(Ok((&head[..4], at, payload)))
    })
}

/// Walk the chunks from `at` up to the image chunk: where it starts, and
/// the payload of the last `ALPH` chunk on the way.
fn skip_to_image(data: &[u8], at: usize, past: fn() -> Error) -> Result<(usize, Option<&[u8]>)> {
    let mut alpha = None;
    for chunk in chunks(data, at, past) {
        let (tag, at, payload) = chunk?;
        match tag {
            b"VP8 " | b"VP8L" => return Ok((at, alpha)),
            // One that does not fit fails the walk at its next step.
            b"ALPH" => alpha = data.get(at + 8..).and_then(|rest| rest.get(..payload as usize)),
            _ => {}
        }
    }
    unreachable!("the chunk walk ends only in an error")
}

/// The image at `at` of the whole input `data`, with the image size and
/// alpha bit its own header gives: a `VP8 ` or `VP8L` chunk, whose payload
/// must end inside the RIFF chunk when there is one, or else a bitstream
/// with no chunk header, running to the end of the input.
fn image<'a>(
    data: &'a [u8],
    at: usize,
    riff: Option<u32>,
    alpha: Option<&'a [u8]>,
) -> Result<(Image<'a>, u32, u32, bool)> {
    let rest = &data[at..];
    let head = rest.get(..8).ok_or(Error::Truncated("chunk header"))?;
    let (stream, declared, lossless) = match &head[..4] {
        tag @ (b"VP8 " | b"VP8L") => {
            let payload = le32(head, 4);
            let ends = (at + 8) as u64 + u64::from(payload);
            if payload > PAYLOAD_LIMIT || riff.is_some_and(|riff| ends > 8 + u64::from(riff)) {
                return Err(Error::Invalid("image chunk size"));
            }
            if ends > data.len() as u64 {
                return Err(Error::Truncated("image chunk"));
            }
            (&rest[8..], payload as usize, tag == b"VP8L")
        }
        _ => {
            if rest.len() as u64 > u64::from(PAYLOAD_LIMIT) {
                return Err(Error::Invalid("bitstream size"));
            }
            (rest, rest.len(), crate::vp8l::opens_lossless(rest))
        }
    };
    if lossless {
        let (w, h, alpha) = crate::vp8l::header(stream)?;
        Ok((Image::Lossless(stream), w, h, alpha))
    } else {
        let (w, h) = lossy_header(stream, declared)?;
        Ok((Image::Lossy { frame: stream, alpha }, w, h, false))
    }
}

/// The size a key frame's opening ten bytes declare (RFC 6386, section 9.1),
/// after the checks made before any partition is read: the first partition
/// must end inside the frame's `chunk` bytes, though the frame's data runs
/// on past them.
pub(crate) fn lossy_header(frame: &[u8], chunk: usize) -> Result<(u32, u32)> {
    let start: &[u8; 10] = frame.first_chunk().ok_or(Error::Truncated("VP8 frame header"))?;
    let tag = u32::from_le_bytes([start[0], start[1], start[2], 0]);
    let side = |at: usize| u32::from(u16::from_le_bytes([start[at], start[at + 1]]) & 0x3fff);
    let (width, height) = (side(6), side(8));
    // Each condition the frame must meet, with the error for failing it.
    let conditions = [
        (tag & 1 == 0, Error::Unsupported("VP8 inter frame")),
        (start[3..6] == [0x9d, 0x01, 0x2a], Error::Invalid("VP8 start code")),
        ((tag >> 1) & 7 <= 3, Error::Invalid("VP8 profile")),
        (tag & 0x10 != 0, Error::Invalid("VP8 frame not shown")),
        (((tag >> 5) as usize) < chunk, Error::Invalid("VP8 first partition size")),
        (width != 0 && height != 0, Error::Invalid("VP8 image size")),
    ];
    match conditions.into_iter().find(|(met, _)| !met) {
        Some((_, error)) => Err(error),
        None => Ok((width, height)),
    }
}
