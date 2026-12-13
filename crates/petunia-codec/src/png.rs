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
    let refuse = |reason: String| Error::InvalidOperation { operation: "png::encode", reason };
    if img.t() != 1 || img.z() != 1 {
        return Err(refuse(format!(
            "a PNG holds one plane, and this image has {} timepoints and {} focal planes",
            img.t(),
            img.z()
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
    // Stream IDAT directly into `out`, then backpatch its length and CRC.
    let len_at = out.len();
    out.extend_from_slice(&[0; 4]);
    let crc_start = out.len();
    out.extend_from_slice(b"IDAT");
    let data_start = out.len();
    deflate::compress_zlib_into(&raw, 6, &mut out);
    let data_len = (out.len() - data_start) as u32;
    out[len_at..len_at + 4].copy_from_slice(&data_len.to_be_bytes());
    let crc = crc32(&out[crc_start..]);
    out.extend_from_slice(&crc.to_be_bytes());
    chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// A decoded PNG of 8-bit samples, as it stores them.
#[derive(Debug, Clone, PartialEq, Eq)]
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
    let mut pixels = petunia_kernels::mem::zeroed(line * rows);
    let decode_stream = |stream: &[u8], pixels: &mut [u8]| -> Result<()> {
        let possible = stream.len().saturating_mul(1032).saturating_add(4096);
        if filtered <= SCRATCH_CAP && filtered <= possible {
            RAW_SCRATCH.with(|cell| -> Result<()> {
                let mut raw = cell.borrow_mut();
                if raw.len() < filtered {
                    raw.resize(filtered, 0);
                }
                let n = deflate::inflate_zlib_into(stream, &mut raw[..filtered])?;
                if n != filtered {
                    return Err(bad("the data is not the rows the header declares"));
                }
                if !unfilter_all(&raw[..filtered], pixels, line, channels) {
                    return Err(bad("a row filter PNG does not define"));
                }
                Ok(())
            })
        } else {
            let raw = deflate::inflate_zlib_sized(stream, filtered)?;
            if raw.len() != filtered {
                return Err(bad("the data is not the rows the header declares"));
            }
            if !unfilter_all(&raw, pixels, line, channels) {
                return Err(bad("a row filter PNG does not define"));
            }
            Ok(())
        }
    };
    if idat_count == 1 {
        decode_stream(first, &mut pixels)?;
    } else {
        JOINED_SCRATCH.with(|cell| -> Result<()> {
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
            let res = decode_stream(&joined, &mut pixels);
            if joined.capacity() > SCRATCH_CAP {
                *joined = Vec::new();
            }
            res
        })?;
    }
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
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Slicing-by-4 CRC-32 tables for the PNG polynomial `0xEDB8_8320`.
const CRC_TABLES: [[u32; 256]; 4] = {
    let mut t = [[0u32; 256]; 4];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut s = 1;
    while s < 4 {
        let mut i = 0;
        while i < 256 {
            let prev = t[s - 1][i];
            t[s][i] = (prev >> 8) ^ t[0][(prev & 0xFF) as usize];
            i += 1;
        }
        s += 1;
    }
    t
};

/// The CRC PNG puts after each chunk, computed four bytes at a time.
fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let (chunks, tail) = data.as_chunks::<4>();
    for c in chunks {
        crc ^= u32::from_le_bytes(*c);
        crc = CRC_TABLES[3][(crc & 0xFF) as usize]
            ^ CRC_TABLES[2][((crc >> 8) & 0xFF) as usize]
            ^ CRC_TABLES[1][((crc >> 16) & 0xFF) as usize]
            ^ CRC_TABLES[0][(crc >> 24) as usize];
    }
    for &byte in tail {
        crc = (crc >> 8) ^ CRC_TABLES[0][((crc ^ u32::from(byte)) & 0xFF) as usize];
    }
    !crc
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

    #[test]
    fn crc32_matches_the_png_spec_vector() {
        // Every PNG ends in an empty IEND chunk with this CRC.
        assert_eq!(crc32(b"IEND"), 0xAE42_6082);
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
