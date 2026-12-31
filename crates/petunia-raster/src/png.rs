// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A PNG as one level.
//!
//! A PNG's image data is one deflate stream, so no row can be reached without
//! inflating every row above it. The first read therefore decodes the whole
//! image and keeps it, every read copies from it, and
//! [`LevelBackend::release`] drops it. Opening reads only the chunks before
//! the image data.
//!
//! The samples are what the decoder makes of the stored ones, in four ways.
//!
//! - A palette image reads as the RGB its palette names, or RGBA with a
//!   `tRNS` chunk, not as the indices.
//! - A `tRNS` chunk on a grayscale or RGB image adds an alpha channel.
//! - 1, 2 and 4-bit grayscale scale to the 8-bit range, so a 1-bit mask
//!   reads as 0 and 255.
//! - 16-bit samples stay 16-bit.

use std::sync::Arc;

use petunia_core::cache::Releasable;
use petunia_core::{Array, ChannelStorage, Error, LevelBackend, LevelInfo, LevelRect, Metadata, Photometric, Result, SampleType, Selection, Source};
use zune_core::bytestream::ZCursor;
use zune_core::options::DecoderOptions;
use zune_png::PngDecoder;

use crate::scan::{Opened, Stream, axes_for, copy_rect, header_prefix};

/// What the chunks before the image data say about the samples.
struct Ihdr {
    width: u32,
    height: u32,
    sample_type: SampleType,
    channels: u32,
    icc_profile: Option<Vec<u8>>,
}

/// One PNG, decoded whole on its first read.
pub struct PngLevel {
    source: Arc<dyn Source>,
    info: LevelInfo,
    decoded: Releasable<Array>,
    /// The whole file, held for a source that is not mapped.
    bytes: Releasable<Vec<u8>>,
}

/// Parse a PNG's chunks before its image data into its level, metadata and
/// ICC profile.
pub(crate) fn open(source: Arc<dyn Source>) -> Result<Opened> {
    let (ihdr, head) = header_prefix(source.as_ref(), read_ihdr)?;
    let info = LevelInfo {
        width: ihdr.width,
        height: ihdr.height,
        tile_width: ihdr.width,
        tile_height: ihdr.height,
        downsample: 1.0,
        sample_type: ihdr.sample_type,
        channel_storage: ChannelStorage::Interleaved,
        photometric: Photometric::from_samples(ihdr.channels),
        axes: axes_for(ihdr.channels),
    };
    let mut metadata = Metadata::new();
    metadata.insert(petunia_core::metadata::VENDOR, "png");
    crate::density::png(&head, &mut metadata);
    drop(head);
    let level = PngLevel { source, info, decoded: Releasable::new(), bytes: Releasable::new() };
    Ok(Opened { level: Arc::new(level), metadata, icc_profile: ihdr.icc_profile })
}

/// The header chunk and the chunks that change the decoded layout, read up to
/// the first image data, which has to be in `b` for the read to succeed.
fn read_ihdr(b: &[u8]) -> Result<Ihdr> {
    let bad = |why: &str| Error::InvalidFormat(format!("PNG: {why}"));
    let be32 = |o: usize| b.get(o..o + 4).map(|v| u32::from_be_bytes([v[0], v[1], v[2], v[3]]));
    let (mut header, mut trns, mut icc_profile) = (None, false, None);
    let mut at = 8;
    loop {
        let (Some(len), Some(kind)) = (be32(at), b.get(at + 4..at + 8)) else {
            return Err(bad("the chunks end before any image data"));
        };
        if kind == b"IDAT" {
            break;
        }
        let data = b.get(at + 8..at + 8 + len as usize).ok_or_else(|| bad("a chunk runs past the file"))?;
        match kind {
            b"IHDR" if at == 8 && data.len() >= 13 => header = Some(data),
            b"tRNS" => trns = true,
            b"iCCP" => icc_profile = icc(data),
            _ => {}
        }
        at += 12 + len as usize;
    }
    let h = header.ok_or_else(|| bad("the first chunk is not a header"))?;
    let (width, height) = (u32::from_be_bytes([h[0], h[1], h[2], h[3]]), u32::from_be_bytes([h[4], h[5], h[6], h[7]]));
    let (depth, colour) = (h[8], h[9]);
    if width == 0 || height == 0 {
        return Err(bad("a zero dimension"));
    }
    // The layout the decoder gives: a palette expands to its colours, and
    // `tRNS` adds alpha to grayscale, RGB and palette images.
    let channels = match (colour, trns) {
        (0, false) => 1,
        (0, true) | (4, _) => 2,
        (2 | 3, false) => 3,
        (2 | 3, true) | (6, _) => 4,
        _ => return Err(bad(&format!("colour type {colour}"))),
    };
    let sample_type = match depth {
        1 | 2 | 4 | 8 => SampleType::U8,
        16 => SampleType::U16,
        _ => return Err(bad(&format!("bit depth {depth}"))),
    };
    Ok(Ihdr { width, height, sample_type, channels, icc_profile })
}

/// The most an ICC profile may hold, 16 MiB, which is more than the segments
/// of a JPEG can. A megabyte of the chunk could otherwise inflate to a
/// gigabyte.
const ICC_MOST: usize = 16 << 20;

/// The profile in an `iCCP` chunk, which holds a name, a compression method of
/// 0, and the profile as a zlib stream. A damaged profile, or one of more than
/// [`ICC_MOST`] bytes, is passed over, as the pixels do not need it.
fn icc(data: &[u8]) -> Option<Vec<u8>> {
    let name_end = data.iter().position(|&b| b == 0)?;
    let rest = data.get(name_end + 1..)?;
    if rest.first() != Some(&0) {
        return None;
    }
    petunia_codec::deflate::inflate_zlib_within(&rest[1..], ICC_MOST).ok()
}

impl PngLevel {
    fn n(&self) -> usize {
        self.info.axes.c.size.max(1) as usize
    }

    /// The whole image, decoded on the first call and kept until release.
    fn decoded(&self) -> Result<Arc<Array>> {
        self.decoded.get_or_try_init(|| {
            let bytes = Stream::of(self.source.as_ref(), &self.bytes)?;
            let img = decode(&bytes, &self.info)?;
            // Only a read needs the file, and it is decoded now.
            self.bytes.release();
            Ok(img)
        })
    }

    fn read(&self, rect: LevelRect) -> Result<Array> {
        let n = self.n();
        // The image first, so that one that does not decode costs no buffer of
        // the size its header states.
        let decoded = if rect.is_empty() { None } else { Some(self.decoded()?) };
        let bytes = rect.width() as usize * rect.height() as usize * n * self.info.sample_type.bytes();
        let mut out = vec![0u8; bytes];
        if let Some(decoded) = decoded {
            copy_rect(&decoded, rect, n, &mut out)?;
        }
        Array::from_raw(out, [1, 1, rect.height(), rect.width(), n as u32], ChannelStorage::Interleaved, self.info.sample_type)
    }
}

/// Whether the image data of the PNG in `bytes` can hold the pixels its header
/// states, checked before the decoder sets memory aside for them.
///
/// DEFLATE expands its input at most 1032 times, and the pixels of an image
/// take at least their bits, whether or not it is interlaced. A header can
/// state four billion pixels a side over no data at all.
///
/// # Errors
///
/// [`Error::InvalidFormat`] for image data too short for the pixels, and for
/// pixels of more bytes than the platform addresses.
fn can_hold(bytes: &[u8], info: &LevelInfo) -> Result<()> {
    let bad = |why: &str| Error::InvalidFormat(format!("PNG: {why}"));
    let decoded = (info.width as usize)
        .checked_mul(info.height as usize)
        .and_then(|pixels| pixels.checked_mul(info.axes.c.size.max(1) as usize * info.sample_type.bytes()));
    if decoded.is_none() {
        return Err(bad("an image too large to address"));
    }
    let (mut at, mut data, mut bits) = (8usize, 0u64, 0u64);
    while let Some(head) = bytes.get(at..at.saturating_add(8)) {
        let len = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
        match &head[4..] {
            b"IHDR" => {
                // The bit depth, and the samples of the colour type.
                let stored = bytes.get(at + 16..at + 18).unwrap_or(&[1, 0]);
                let samples = match stored[1] {
                    2 => 3,
                    4 => 2,
                    6 => 4,
                    _ => 1,
                };
                bits = u64::from(stored[0].max(1)) * samples;
            }
            b"IDAT" => data += u64::from(len),
            b"IEND" => break,
            _ => {}
        }
        at = at.saturating_add(12).saturating_add(len as usize);
    }
    let needed = (u64::from(info.width) * u64::from(info.height)).saturating_mul(bits.max(1)).div_ceil(8);
    if needed > data.saturating_mul(1032).saturating_add(4096) {
        return Err(bad(&format!(
            "{data} bytes of image data cannot hold the {}x{} pixels its header states",
            info.width, info.height
        )));
    }
    Ok(())
}

/// Decode a whole PNG, checking it against the layout its header chunks
/// promised at open.
fn decode(bytes: &[u8], info: &LevelInfo) -> Result<Array> {
    let fail = |e: zune_png::error::PngDecodeErrors| Error::Decode(format!("png: {e:?}").into());
    can_hold(bytes, info)?;
    // The header's own size is the largest the decoder is to expect, as its
    // own limit is lower than a PNG may be wide or high.
    let options = DecoderOptions::default().set_max_width(info.width as usize).set_max_height(info.height as usize);
    let mut decoder = PngDecoder::new_with_options(ZCursor::new(bytes), options);
    decoder.decode_headers().map_err(fail)?;
    let n = decoder.colorspace().map(|c| c.num_components() as u32);
    if decoder.dimensions() != Some((info.width as usize, info.height as usize)) || n != Some(info.axes.c.size.max(1)) {
        return Err(Error::InvalidFormat(format!(
            "PNG decodes as {:?} with {n:?} channels, where its header chunks said {}x{} with {}",
            decoder.dimensions(),
            info.width,
            info.height,
            info.axes.c.size.max(1),
        )));
    }
    let raw = match (decoder.decode().map_err(fail)?, info.sample_type) {
        (zune_core::result::DecodingResult::U8(v), SampleType::U8) => v,
        (zune_core::result::DecodingResult::U16(v), SampleType::U16) => v.iter().flat_map(|s| s.to_ne_bytes()).collect(),
        _ => return Err(Error::InvalidFormat("PNG decodes at a bit depth its header did not state".into())),
    };
    Array::from_raw(raw, [1, 1, info.height, info.width, info.axes.c.size.max(1)], ChannelStorage::Interleaved, info.sample_type)
}

/// Native [`LevelBackend`]. Core validates the rectangle and channels above
/// the trait.
impl LevelBackend for PngLevel {
    fn info(&self) -> &LevelInfo {
        &self.info
    }

    fn decode(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage) -> Result<Array> {
        Ok(self.read(rect)?.select_channels(sel.c.0, sel.c.1)?.to_layout(layout))
    }

    fn decode_into(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage, out: &mut [u8]) -> Result<()> {
        let n = self.n();
        let whole = sel.c == (0, n as u32) && (layout == ChannelStorage::Interleaved || n == 1);
        let size = rect.width() as usize * rect.height() as usize * n * self.info.sample_type.bytes();
        if whole && !rect.is_empty() && out.len() == size {
            return copy_rect(&*self.decoded()?, rect, n, out);
        }
        petunia_core::backend::fill_from(out, self.decode(rect, sel, layout)?.as_slice())
    }

    /// Drops the decoded image and any held copy of the file.
    fn release(&self) {
        self.decoded.release();
        self.bytes.release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use petunia_core::MemSource;

    /// A chunk of `payload`. Opening checks no CRC, so it is left at zero.
    fn chunk(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        [&(payload.len() as u32).to_be_bytes(), &kind[..], payload, &[0; 4]].concat()
    }

    /// The ICC profile a PNG opens with, given the one `profile` deflated.
    fn opened(profile: &[u8]) -> Option<Vec<u8>> {
        let stream = petunia_codec::deflate::compress_zlib(profile, 6);
        let png = [
            b"\x89PNG\r\n\x1a\n".to_vec(),
            chunk(b"IHDR", &[0, 0, 0, 2, 0, 0, 0, 2, 8, 2, 0, 0, 0]),
            chunk(b"iCCP", &[b"name\0\0", &stream[..]].concat()),
            chunk(b"IDAT", &[]),
        ];
        let opened = open(Arc::new(MemSource::new(png.concat()))).expect("a profile does not decide whether a file opens");
        assert_eq!((opened.level.info().width, opened.level.info().height), (2, 2));
        opened.icc_profile
    }

    /// A grayscale PNG of `width` by `height` 8-bit samples whose image data
    /// is `stream`.
    fn gray(width: u32, height: u32, stream: &[u8]) -> Arc<MemSource> {
        let header = [&width.to_be_bytes()[..], &height.to_be_bytes(), &[8, 0, 0, 0, 0]].concat();
        let png = [b"\x89PNG\r\n\x1a\n".to_vec(), chunk(b"IHDR", &header), chunk(b"IDAT", stream), chunk(b"IEND", &[])];
        Arc::new(MemSource::new(png.concat()))
    }

    /// The rows of a `width` by `height` image of samples `at(x, y)`, each
    /// behind the filter byte of a row stored as it is, deflated.
    fn rows(width: u32, height: u32, at: impl Fn(u32, u32) -> u8) -> Vec<u8> {
        let raw: Vec<u8> = (0..height).flat_map(|y| std::iter::once(0).chain((0..width).map(|x| at(x, y))).collect::<Vec<_>>()).collect();
        petunia_codec::deflate::compress_zlib(&raw, 6)
    }

    fn pixels(source: Arc<MemSource>) -> Result<Array> {
        let level = open(source)?.level;
        let (w, h) = (level.info().width, level.info().height);
        level.decode(LevelRect::new(0, 0, w, h), Selection::all(1), ChannelStorage::Interleaved)
    }

    /// A PNG is as wide and as high as its header says, which may be more
    /// than any one size.
    #[test]
    fn a_png_of_any_size_decodes() {
        let at = |x: u32, y: u32| (x * 7 + y * 13) as u8;
        for (w, h) in [(40, 30), (16_384, 2), (16_385, 2), (3, 16_385), (70_000, 1)] {
            let img = pixels(gray(w, h, &rows(w, h, at))).unwrap_or_else(|e| panic!("{w}x{h}: {e}"));
            assert_eq!((img.width(), img.height()), (w, h));
            let want: Vec<u8> = (0..h).flat_map(|y| (0..w).map(move |x| at(x, y))).collect();
            assert!(img.as_slice() == want, "{w}x{h}");
        }
    }

    /// A header that states more pixels than the image data can inflate to
    /// is refused by that, before anything is set aside for the pixels.
    #[test]
    fn image_data_too_short_for_its_header_is_refused() {
        let all_zero = |w, h| rows(w, h, |_, _| 0);
        // Rows of zeros deflate about a thousandfold, and still decode.
        let stream = all_zero(4000, 4000);
        assert!(stream.len() < 4000 * 4001 / 1000, "{}", stream.len());
        assert!(pixels(gray(4000, 4000, &stream)).unwrap().as_slice().iter().all(|&s| s == 0));
        for (w, h) in [(16_000, 16_000), (60_000, 60_000), (u32::MAX, u32::MAX)] {
            let why = pixels(gray(w, h, &all_zero(64, 64))).unwrap_err().to_string();
            assert!(why.contains("cannot hold") || why.contains("too large to address"), "{w}x{h}: {why}");
        }
    }

    /// A profile up to the limit is returned as stored, and one past it is
    /// passed over as a damaged one is.
    #[test]
    fn a_profile_past_the_limit_is_passed_over() {
        let small: Vec<u8> = (0..3000u32).map(|i| ((i * i) >> 5) as u8).collect();
        assert_eq!(opened(&small).as_ref(), Some(&small));
        assert_eq!(opened(&vec![7; ICC_MOST]).map(|p| p.len()), Some(ICC_MOST));
        assert_eq!(opened(&vec![7; ICC_MOST + 1]).map(|p| p.len()), None);
    }
}
