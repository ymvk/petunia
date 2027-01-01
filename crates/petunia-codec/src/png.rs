// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! PNG encoding of one decoded [`Array`], for exporting an image, and the
//! decode of the plain PNGs a slide's lossless tiles are.
//!
//! A PNG for the cases here, 8 or 16-bit grey, grey with alpha, RGB or RGBA,
//! with no interlacing and no palette, is a header, a zlib stream of filtered
//! rows and a CRC per chunk, so the deflate side this crate already has is the
//! whole of the work. Samples PNG cannot hold, signed, 32-bit or float, are
//! rescaled to 8 bits from the image's own range.

use petunia_core::{Array, ChannelStorage, Error, Result, SampleType};

use crate::deflate;

/// Encode `img`, one plane of 1 to 4 channels, as a PNG, recording `mpp`
/// (micrometres per pixel along x and y) in a `pHYs` chunk when given.
///
/// # Errors
///
/// [`Error::InvalidOperation`] for more than one plane or a channel count PNG
/// cannot hold.
pub fn encode(img: &Array, mpp: Option<(f64, f64)>) -> Result<Vec<u8>> {
    encode_in_chunks(img, mpp, IDAT_MOST)
}

/// The most image data one chunk is given, 1 GiB. A chunk's length may not
/// pass `2^31 - 1`, so an image that deflates to more takes several chunks.
const IDAT_MOST: usize = 1 << 30;

/// The most pixels a side of a PNG has: its header holds a side in four
/// bytes, of which the format leaves the top bit unused.
const SIDE_MOST: u32 = i32::MAX as u32;

/// Whether a PNG can be `width` by `height` pixels, which is neither none
/// nor more than [`SIDE_MOST`] a side.
fn sides_fit(width: u32, height: u32) -> bool {
    (1..=SIDE_MOST).contains(&width) && (1..=SIDE_MOST).contains(&height)
}

/// [`encode`], with at most `most` bytes of image data to a chunk.
fn encode_in_chunks(img: &Array, mpp: Option<(f64, f64)>, most: usize) -> Result<Vec<u8>> {
    let refuse = |reason: String| Error::InvalidOperation { operation: "png::encode", reason };
    if img.t() != 1 || img.z() != 1 {
        return Err(refuse(format!(
            "a PNG holds one plane, and this image has {} timepoints and {} focal planes",
            img.t(),
            img.z()
        )));
    }
    if !sides_fit(img.width(), img.height()) {
        return Err(refuse(format!(
            "a PNG is 1 to {SIDE_MOST} pixels a side, and this image is {} by {}",
            img.width(),
            img.height()
        )));
    }
    // PNG colour types: 0 grey, 2 RGB, 4 grey + alpha, 6 RGBA.
    let color_type: u8 = match img.channels() {
        1 => 0,
        2 => 4,
        3 => 2,
        4 => 6,
        n => return Err(refuse(format!("a PNG holds 1 to 4 channels, not {n}"))),
    };
    let interleaved;
    let img = if img.layout() == ChannelStorage::Interleaved {
        img
    } else {
        interleaved = img.clone().to_layout(ChannelStorage::Interleaved);
        &interleaved
    };
    let (bit_depth, data): (u8, std::borrow::Cow<'_, [u8]>) = match img.sample_type() {
        SampleType::U8 => (8, std::borrow::Cow::Borrowed(img.as_slice())),
        // Network order; the buffer is native-endian.
        SampleType::U16 => (
            16,
            std::borrow::Cow::Owned(
                img.as_slice().as_chunks::<2>().0.iter().flat_map(|p| u16::from_ne_bytes(*p).to_be_bytes()).collect(),
            ),
        ),
        _ => (8, std::borrow::Cow::Owned(petunia_core::normalize(img, SampleType::U8).into_vec())),
    };
    let stride = img.width() as usize * img.channels() as usize * (bit_depth as usize / 8);
    // Filter type 0 (None) on every row: deflate does the work, and a per-row
    // filter choice would buy ratio, not correctness.
    let mut raw = Vec::with_capacity((stride + 1) * img.height() as usize);
    for row in data.chunks_exact(stride.max(1)) {
        raw.push(0);
        raw.extend_from_slice(row);
    }

    let mut out = Vec::with_capacity(64 + raw.len() / 2);
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&img.width().to_be_bytes());
    ihdr[4..8].copy_from_slice(&img.height().to_be_bytes());
    // Deflate, adaptive filtering, no interlace.
    ihdr[8..13].copy_from_slice(&[bit_depth, color_type, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    if let Some((x, y)) = mpp.and_then(|(x, y)| Some((per_metre(x)?, per_metre(y)?))) {
        let mut phys = [0u8; 9];
        phys[0..4].copy_from_slice(&x.to_be_bytes());
        phys[4..8].copy_from_slice(&y.to_be_bytes());
        phys[8] = 1; // the unit is the metre
        chunk(&mut out, b"pHYs", &phys);
    }
    // Stream the image data directly into `out`, each chunk's length and CRC
    // written once it is full.
    let mut data = begin_chunk(&mut out, b"IDAT");
    deflate::compress_zlib_to(&raw, 6, |mut piece| {
        while out.len() - data + piece.len() > most {
            let (fits, rest) = piece.split_at(most - (out.len() - data));
            out.extend_from_slice(fits);
            end_chunk(&mut out, data);
            data = begin_chunk(&mut out, b"IDAT");
            piece = rest;
        }
        out.extend_from_slice(piece);
    });
    end_chunk(&mut out, data);
    chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// A decoded PNG of 8-bit samples, as it stores them.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Decoded {
    /// The samples, row by row, `channels` a pixel.
    pub pixels: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// 1 grey, 2 grey and alpha, 3 RGB, 4 RGBA.
    pub channels: u8,
}

/// Decode a PNG of 8-bit grey, grey with alpha, RGB or RGBA samples that is
/// not interlaced, which is what a scanner's lossless tile is. `Ok(None)` for
/// any other PNG (a palette, another depth, interlacing), which a caller
/// hands to a general decoder.
///
/// The stream's Adler-32 is checked, and the chunks' CRCs are not: every
/// byte that reaches a pixel is under the first.
///
/// # Errors
///
/// [`Error::Decode`] for bytes that are no PNG, a chunk cut short, a stream
/// that does not inflate to the rows the header declares, and a row filter
/// PNG does not define.
pub fn decode(bytes: &[u8]) -> Result<Option<Decoded>> {
    let bad = |what: &str| Error::Decode(format!("png: {what}").into());
    let body = bytes.strip_prefix(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]).ok_or_else(|| bad("no PNG signature"))?;
    let (mut at, mut header, mut first, mut idat_count, mut idat_total) = (0usize, None, None::<&[u8]>, 0usize, 0usize);
    while let Some(head) = body.get(at..at + 8) {
        let len = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let payload = body.get(at + 8..).and_then(|rest| rest.get(..len)).ok_or_else(|| bad("a chunk runs past the end"))?;
        match &head[4..8] {
            b"IHDR" if payload.len() == 13 => header = Some(payload),
            b"IHDR" => return Err(bad("a header chunk of the wrong length")),
            b"IDAT" => {
                if idat_count == 0 {
                    first = Some(payload);
                }
                idat_count += 1;
                idat_total += len;
            }
            b"IEND" => break,
            _ => {}
        }
        // Length, type, payload and CRC.
        at += 12 + len;
    }
    let header = header.ok_or_else(|| bad("no header chunk"))?;
    let width = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
    let height = u32::from_be_bytes([header[4], header[5], header[6], header[7]]);
    let channels: usize = match (header[8], header[9]) {
        (8, 0) => 1,
        (8, 2) => 3,
        (8, 4) => 2,
        (8, 6) => 4,
        _ => return Ok(None),
    };
    // Compression and filter methods are 0 in every PNG; 1 is Adam7.
    if header[10] != 0 || header[11] != 0 || header[12] != 0 {
        return Ok(None);
    }
    if width == 0 || height == 0 {
        return Err(bad("an image of no pixels"));
    }
    let line = (width as usize).checked_mul(channels).ok_or_else(|| bad("a row too long to address"))?;
    let rows = height as usize;
    let filtered = line.checked_add(1).and_then(|n| n.checked_mul(rows)).ok_or_else(|| bad("an image too large to address"))?;
    let first = first.ok_or_else(|| bad("no image data"))?;
    // Deflate expands its input at most 1032 times, so data too short for the rows the header
    // declares is refused before their buffer is made: a header may claim four billion rows.
    if filtered > idat_total.saturating_mul(1032).saturating_add(4096) {
        return Err(bad("the data is not the rows the header declares"));
    }
    // The rows' buffer is made once the stream has inflated to the rows the
    // header declares, so data that is no such stream takes no second buffer.
    let unfiltered = |raw: &[u8]| -> Result<Vec<u8>> {
        if raw.len() != filtered {
            return Err(bad("the data is not the rows the header declares"));
        }
        let mut pixels = petunia_kernels::mem::zeroed(line * rows);
        if !unfilter_all(raw, &mut pixels, line, channels) {
            return Err(bad("a row filter PNG does not define"));
        }
        Ok(pixels)
    };
    let decode_stream = |stream: &[u8]| -> Result<Vec<u8>> {
        let possible = stream.len().saturating_mul(1032).saturating_add(4096);
        if filtered <= SCRATCH_CAP && filtered <= possible {
            RAW_SCRATCH.with(|cell| -> Result<Vec<u8>> {
                let mut raw = cell.borrow_mut();
                if raw.len() < filtered {
                    raw.resize(filtered, 0);
                }
                let n = deflate::inflate_zlib_into(stream, &mut raw[..filtered])?;
                unfiltered(&raw[..n])
            })
        } else {
            unfiltered(&deflate::inflate_zlib_sized(stream, filtered)?)
        }
    };
    let pixels = if idat_count == 1 {
        decode_stream(first)?
    } else {
        JOINED_SCRATCH.with(|cell| -> Result<Vec<u8>> {
            let mut joined = cell.borrow_mut();
            joined.clear();
            joined.reserve(idat_total);
            let mut pos = 0usize;
            while let Some(head) = body.get(pos..pos + 8) {
                let len = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
                match &head[4..8] {
                    b"IDAT" => joined.extend_from_slice(&body[pos + 8..pos + 8 + len]),
                    b"IEND" => break,
                    _ => {}
                }
                pos += 12 + len;
            }
            let res = decode_stream(&joined);
            if joined.capacity() > SCRATCH_CAP {
                *joined = Vec::new();
            }
            res
        })?
    };
    Ok(Some(Decoded { pixels, width, height, channels: channels as u8 }))
}

/// Cap on the per-thread inflated-row and joined-IDAT scratch buffers (4 MiB).
const SCRATCH_CAP: usize = 4 << 20;

thread_local! {
    static RAW_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    static JOINED_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Undo row filters on all `rows` filtered rows in `raw` into `pixels`.
fn unfilter_all(raw: &[u8], pixels: &mut [u8], line: usize, channels: usize) -> bool {
    let mut row_iter = raw.chunks_exact(line + 1);
    let Some(first) = row_iter.next() else { return true };
    let ok = match channels {
        1 => unfilter_first_row::<1>(first[0], &first[1..], &mut pixels[..line]),
        2 => unfilter_first_row::<2>(first[0], &first[1..], &mut pixels[..line]),
        3 => unfilter_first_row::<3>(first[0], &first[1..], &mut pixels[..line]),
        _ => unfilter_first_row::<4>(first[0], &first[1..], &mut pixels[..line]),
    };
    if !ok {
        return false;
    }
    let unfilter = match channels {
        1 => unfilter_row::<1>,
        2 => unfilter_row::<2>,
        3 => unfilter_row::<3>,
        _ => unfilter_row::<4>,
    };
    for (idx, row) in row_iter.enumerate() {
        let y = idx + 1;
        let (above, here) = pixels.split_at_mut(y * line);
        if !unfilter(row[0], &row[1..], &above[(y - 1) * line..], &mut here[..line]) {
            return false;
        }
    }
    true
}

/// Undo row 0's filter, where the implicit row above is all zeros.
fn unfilter_first_row<const B: usize>(filter: u8, src: &[u8], out: &mut [u8]) -> bool {
    match filter {
        // None or Up with an all-zero above row is a straight copy.
        0 | 2 => out.copy_from_slice(src),
        // Sub or Paeth with above = corner = 0 reduces to Sub.
        1 | 4 => {
            out.copy_from_slice(src);
            petunia_kernels::filter::prefix_sum_u8(B, out);
        }
        // Average with above = 0 adds `left >> 1`.
        3 => {
            let mut left = [0u8; B];
            for (px, s) in out.as_chunks_mut::<B>().0.iter_mut().zip(src.as_chunks::<B>().0) {
                for k in 0..B {
                    left[k] = s[k].wrapping_add(left[k] >> 1);
                }
                *px = left;
            }
        }
        _ => return false,
    }
    true
}

/// Undo one row's filter after row 0: `src` is the row as stored, `above` the
/// row before it as decoded, `out` the row decoded. `B` is the bytes of a
/// pixel. False for a filter type past Paeth.
fn unfilter_row<const B: usize>(filter: u8, src: &[u8], above: &[u8], out: &mut [u8]) -> bool {
    match filter {
        0 => out.copy_from_slice(src),
        // Sub: each byte adds the same byte of the pixel to its left.
        1 => {
            out.copy_from_slice(src);
            petunia_kernels::filter::prefix_sum_u8(B, out);
        }
        // Up: each byte adds the byte above it.
        2 => {
            for ((o, s), a) in out.iter_mut().zip(src).zip(above) {
                *o = s.wrapping_add(*a);
            }
        }
        // Average: the mean of left and above, rounded down.
        3 => petunia_kernels::filter::png_average_row::<B>(src, above, out),
        // Paeth: whichever of left, above and above-left is nearest their
        // linear estimate, in that order on a tie.
        4 => petunia_kernels::filter::png_paeth_row::<B>(src, above, out),
        _ => return false,
    }
    true
}

/// Pixels per metre at `mpp` micrometres per pixel, when it is a whole number
/// PNG can hold.
fn per_metre(mpp: f64) -> Option<u32> {
    let v = (1e6 / mpp).round();
    (mpp > 0.0 && v >= 1.0 && v <= f64::from(u32::MAX)).then_some(v as u32)
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
    let data = begin_chunk(out, kind);
    out.extend_from_slice(payload);
    end_chunk(out, data);
}

/// Start a chunk whose payload is written to `out` next, returning where the
/// payload starts, for [`end_chunk`].
fn begin_chunk(out: &mut Vec<u8>, kind: &[u8; 4]) -> usize {
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(kind);
    out.len()
}

/// Finish the chunk whose payload is `out` from `data` on, writing its length
/// and its CRC, which covers the kind as well.
fn end_chunk(out: &mut Vec<u8>, data: usize) {
    let len = (out.len() - data) as u32;
    out[data - 8..data - 4].copy_from_slice(&len.to_be_bytes());
    let crc = petunia_kernels::crc::crc32(&out[data - 4..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A PNG of `pixels`, each row stored under the filter `filters` names
    /// for it in turn, its data cut into `parts` data chunks.
    fn filtered_png(pixels: &[u8], width: usize, channels: usize, filters: &[u8], parts: usize) -> Vec<u8> {
        let line = width * channels;
        let rows = pixels.len() / line;
        let at = |y: isize, x: isize| if y < 0 || x < 0 { 0i16 } else { i16::from(pixels[y as usize * line + x as usize]) };
        let mut raw = Vec::new();
        for y in 0..rows as isize {
            let filter = filters[y as usize % filters.len()];
            raw.push(filter);
            for x in 0..line as isize {
                let (l, u, c) = (at(y, x - channels as isize), at(y - 1, x), at(y - 1, x - channels as isize));
                let predicted = match filter {
                    0 => 0,
                    1 => l,
                    2 => u,
                    3 => (l + u) >> 1,
                    _ => {
                        let p = l + u - c;
                        let (dl, du, dc) = ((p - l).abs(), (p - u).abs(), (p - c).abs());
                        if dl <= du && dl <= dc { l } else if du <= dc { u } else { c }
                    }
                };
                raw.push((at(y, x) - predicted) as u8);
            }
        }
        let colour = [0u8, 0, 4, 2, 6][channels];
        let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&(width as u32).to_be_bytes());
        ihdr.extend_from_slice(&(rows as u32).to_be_bytes());
        ihdr.extend_from_slice(&[8, colour, 0, 0, 0]);
        chunk(&mut out, b"IHDR", &ihdr);
        chunk(&mut out, b"tEXt", b"Comment\0a chunk to pass over");
        let stream = deflate::compress_zlib(&raw, 6);
        for part in stream.chunks(stream.len().div_ceil(parts)) {
            chunk(&mut out, b"IDAT", part);
        }
        chunk(&mut out, b"IEND", &[]);
        out
    }

    /// Every row filter, at every pixel width, decodes to the pixels the
    /// encoder filtered, whether the data is one chunk or several.
    #[test]
    fn decode_undoes_every_filter_at_every_pixel_width() {
        for channels in 1..=4usize {
            let (width, rows) = (37usize, 23usize);
            let pixels: Vec<u8> = (0..width * rows * channels).map(|i| ((i * 2654435761usize) >> 9) as u8 ^ (i / 7) as u8).collect();
            for filters in [&[0u8][..], &[1], &[2], &[3], &[4], &[4, 3, 2, 1, 0]] {
                for parts in [1, 3] {
                    let png = filtered_png(&pixels, width, channels, filters, parts);
                    let got = decode(&png).unwrap().expect("an 8-bit PNG");
                    assert_eq!((got.width, got.height, got.channels), (width as u32, rows as u32, channels as u8));
                    assert_eq!(got.pixels, pixels, "{channels} channels, filters {filters:?}, {parts} chunks");
                }
            }
        }
    }

    /// What `encode` writes reads back, and what this decoder does not take
    /// is told apart from what is damaged.
    #[test]
    fn decode_reads_what_encode_writes_and_refuses_what_is_damaged() {
        let mut img = Array::new([1, 1, 9, 11, 3], ChannelStorage::Interleaved, SampleType::U8);
        for (i, b) in img.as_mut_slice().iter_mut().enumerate() {
            *b = (i * 5 % 253) as u8;
        }
        let png = encode(&img, None).unwrap();
        assert_eq!(decode(&png).unwrap().unwrap().pixels, img.as_slice());
        // 16-bit samples, a palette and interlacing are another decoder's.
        let wide = Array::new([1, 1, 4, 4, 1], ChannelStorage::Interleaved, SampleType::U16);
        assert_eq!(decode(&encode(&wide, None).unwrap()).unwrap(), None);
        for (at, value) in [(25usize, 3u8), (28, 1)] {
            let mut other = png.clone();
            other[at] = value;
            assert_eq!(decode(&other).unwrap(), None, "header byte {at}");
        }
        // Not a PNG, cut short at every length, a filter past Paeth, and a
        // header that claims more rows than the data holds.
        assert!(decode(b"not a png at all").is_err());
        // Up to the last byte of the data: past it only the data chunk's
        // CRC and the end chunk are missing, and the pixels are all there.
        for cut in 8..png.len() - 16 {
            assert!(decode(&png[..cut]).is_err(), "cut at {cut}");
        }
        assert_eq!(decode(&png[..png.len() - 14]).unwrap().unwrap().pixels, img.as_slice());
        let pixels = [7u8; 12];
        assert!(decode(&filtered_png(&pixels, 2, 3, &[5], 1)).is_err());
        let mut tall = png.clone();
        tall[20..24].copy_from_slice(&1000u32.to_be_bytes());
        assert!(decode(&tall).is_err());
        tall[20..24].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(decode(&tall).is_err());
    }

    /// The chunks of `png`, each its kind and payload, their CRCs checked.
    fn chunks(png: &[u8]) -> Vec<(&[u8], &[u8])> {
        let (mut at, mut out) = (8, Vec::new());
        while at < png.len() {
            let len = u32::from_be_bytes(png[at..at + 4].try_into().unwrap()) as usize;
            let end = at + 8 + len;
            let crc = petunia_kernels::crc::crc32(&png[at + 4..end]);
            assert_eq!(png[end..end + 4], crc.to_be_bytes(), "the chunk at {at}");
            out.push((&png[at + 4..at + 8], &png[at + 8..end]));
            at = end + 4;
        }
        out
    }

    /// Image data past the most a chunk is given goes into several, which
    /// decode to the same pixels and hold the same stream as one would.
    #[test]
    fn image_data_past_the_limit_is_split_into_chunks() {
        let mut img = Array::new([1, 1, 200, 300, 3], ChannelStorage::Interleaved, SampleType::U8);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for b in img.as_mut_slice() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *b = seed as u8;
        }
        let whole = encode(&img, None).unwrap();
        let data = |png: &[u8]| -> Vec<Vec<u8>> {
            chunks(png).iter().filter(|(kind, _)| *kind == b"IDAT").map(|(_, payload)| payload.to_vec()).collect()
        };
        let one = data(&whole);
        assert_eq!(one.len(), 1, "below the limit it is one chunk");
        let len = one[0].len();
        assert!(len > 100_000, "the stream is {len} bytes");
        for most in [997, 4096, len / 2, len - 1] {
            let png = encode_in_chunks(&img, None, most).unwrap();
            let parts = data(&png);
            assert_eq!(parts.len(), len.div_ceil(most), "chunks of {most}");
            assert!(parts.iter().all(|p| !p.is_empty() && p.len() <= most));
            assert!(parts.concat() == one[0], "chunks of {most} hold the same stream");
            assert!(decode(&png).unwrap().unwrap().pixels == img.as_slice(), "chunks of {most} decode");
        }
        // A stream that just fits stays one chunk, and the file is the same.
        assert!(encode_in_chunks(&img, None, len).unwrap() == whole);
    }

    #[test]
    fn crc32_matches_the_png_spec_vector() {
        // Every PNG ends in an empty IEND chunk with this CRC.
        assert_eq!(petunia_kernels::crc::crc32(b"IEND"), 0xAE42_6082);
    }

    /// A PNG has at least one pixel and at most `2^31 - 1` a side, and the
    /// writer makes no file that says otherwise.
    #[test]
    fn an_image_of_no_pixels_or_of_a_side_past_the_formats_is_refused() {
        for (h, w) in [(0, 5), (5, 0), (0, 0)] {
            let img = Array::from_raw(Vec::new(), [1, 1, h, w, 3], ChannelStorage::Interleaved, SampleType::U8).unwrap();
            assert!(encode(&img, None).is_err(), "{w} by {h}");
        }
        assert!(sides_fit(1, 1) && sides_fit(SIDE_MOST, SIDE_MOST));
        assert!(!sides_fit(SIDE_MOST + 1, 1) && !sides_fit(1, u32::MAX));
    }

    #[test]
    fn a_channel_count_png_cannot_hold_is_refused() {
        let img = Array::new([1, 1, 4, 4, 5], ChannelStorage::Interleaved, SampleType::U8);
        assert!(encode(&img, None).is_err());
        let stack = Array::new([1, 2, 4, 4, 1], ChannelStorage::Interleaved, SampleType::U8);
        assert!(encode(&stack, None).is_err());
    }

    #[test]
    fn the_pixel_size_lands_in_phys() {
        let img = Array::new([1, 1, 2, 2, 1], ChannelStorage::Interleaved, SampleType::U8);
        let png = encode(&img, Some((0.25, 0.25))).unwrap();
        let at = png.windows(4).position(|w| w == b"pHYs").unwrap();
        let x = u32::from_be_bytes(png[at + 4..at + 8].try_into().unwrap());
        assert_eq!((x, png[at + 12]), (4_000_000, 1));
    }
}
