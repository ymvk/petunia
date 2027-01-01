// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! CZI pixel types + per-subblock decode (compression dispatch).
//!
//! A subblock's stored bytes are decoded to a chunky [`Array`] of its stored
//! `X x Y` tile. Channel-interleaved CZI `Bgr` is reordered to petunia's RGB.

use std::cell::RefCell;

use petunia_core::schedule::{DstRows, copy_rect};
use petunia_core::{Array, ChannelStorage, Error, LevelRect, Result, SampleType};

/// Largest decoded subblock retained in thread-local scratch across calls.
const SCRATCH_MAX: usize = 8 << 20;

thread_local! {
    /// Thread-local scratch buffer for Zstd subblock decodes, kept separate
    /// from `petunia_core::source`'s read scratch so both can nest safely.
    static SUBBLOCK_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn with_subblock_scratch<R>(f: impl FnOnce(&mut Vec<u8>) -> R) -> R {
    SUBBLOCK_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        buf.clear();
        let out = f(&mut buf);
        if buf.capacity() > SCRATCH_MAX {
            *buf = Vec::new();
        }
        out
    })
}

/// CZI `PixelType` (metadata + directory entry).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelType {
    Gray8,
    Gray16,
    Gray32Float,
    Bgr24,
    Bgr48,
    Bgr96Float,
    Bgra32,
    Gray32,
    Gray64,
}

impl PixelType {
    pub fn from_i32(v: i32) -> Result<Self> {
        Ok(match v {
            0 => Self::Gray8,
            1 => Self::Gray16,
            2 => Self::Gray32Float,
            3 => Self::Bgr24,
            4 => Self::Bgr48,
            8 => Self::Bgr96Float,
            9 => Self::Bgra32,
            12 => Self::Gray32,
            13 => Self::Gray64,
            other => {
                return Err(Error::UnsupportedFormat(format!("CZI PixelType {other}")));
            }
        })
    }

    /// petunia sample type + channel count.
    pub fn layout(self) -> Result<(SampleType, u32)> {
        Ok(match self {
            Self::Gray8 => (SampleType::U8, 1),
            Self::Gray16 => (SampleType::U16, 1),
            Self::Gray32 => (SampleType::U32, 1),
            Self::Gray32Float => (SampleType::F32, 1),
            Self::Bgr24 => (SampleType::U8, 3),
            Self::Bgr48 => (SampleType::U16, 3),
            Self::Bgr96Float => (SampleType::F32, 3),
            Self::Bgra32 => (SampleType::U8, 4),
            other => {
                return Err(Error::UnsupportedFormat(format!(
                    "CZI PixelType {other:?} decode"
                )));
            }
        })
    }

    /// True when the channels are stored B,G,R(,A) and need reordering to RGB.
    fn is_bgr(self) -> bool {
        matches!(
            self,
            Self::Bgr24 | Self::Bgr48 | Self::Bgr96Float | Self::Bgra32
        )
    }

    fn bytes_per_sample(self) -> usize {
        self.layout().map(|(st, _)| st.bytes()).unwrap_or(1)
    }
}

/// CZI subblock compression (directory entry).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compression {
    Uncompressed,
    Jpeg,
    Lzw,
    JpegXr,
    Zstd0,
    Zstd1,
    Other(i32),
}

impl Compression {
    pub fn from_i32(v: i32) -> Self {
        match v {
            0 => Self::Uncompressed,
            1 => Self::Jpeg,
            2 => Self::Lzw,
            4 => Self::JpegXr,
            5 => Self::Zstd0,
            6 => Self::Zstd1,
            other => Self::Other(other),
        }
    }
}

/// The bytes a `w x h` subblock of `pixel_type` decodes to. The directory may
/// claim any size, so one past counting is an error.
pub(crate) fn subblock_bytes(pixel_type: PixelType, w: u32, h: u32) -> Result<usize> {
    let (st, ch) = pixel_type.layout()?;
    (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(ch as usize * st.bytes()))
        .ok_or_else(|| Error::InvalidFormat(format!("CZI: a {w}x{h} subblock of {pixel_type:?} pixels")))
}

/// Decode one subblock's stored bytes into a chunky `w x h` [`Array`].
pub fn decode_subblock(
    data: &[u8],
    compression: Compression,
    pixel_type: PixelType,
    w: u32,
    h: u32,
) -> Result<Array> {
    let (st, ch) = pixel_type.layout()?;
    let expected = subblock_bytes(pixel_type, w, h)?;
    let raw = match compression {
        Compression::Uncompressed => {
            let stored = data.get(..expected).unwrap_or(data);
            finish_uncompressed(stored.to_vec(), pixel_type, w, h)?
        }
        Compression::Zstd0 => finish_uncompressed(zstd_decode(data, expected)?, pixel_type, w, h)?,
        Compression::Jpeg => decode_jpeg(data, pixel_type, w, h)?,
        Compression::JpegXr => decode_jpeg_xr(data, pixel_type, w, h, LevelRect::new(0, 0, w, h))?,
        Compression::Zstd1 => {
            let (stream, hilo) = zstd1_header(data)?;
            if hilo && st.bytes() == 2 {
                // The packed bytes are read once, by the unpack, so they decode
                // into the thread's scratch buffer and the unpacked ones are the
                // subblock's only allocation. A packed buffer allocated and
                // freed per subblock was faulted in again on every read on Linux.
                let unpacked = with_subblock_scratch(|packed| {
                    zstd_decode_into(stream, expected, packed)?;
                    packed_fits(packed.len(), expected)?;
                    Ok::<_, Error>(hilo_unpack16(packed))
                })?;
                finish_uncompressed(unpacked, pixel_type, w, h)?
            } else {
                finish_uncompressed(zstd_decode(stream, expected)?, pixel_type, w, h)?
            }
        }
        other => {
            return Err(Error::UnsupportedFormat(format!(
                "CZI compression {other:?}"
            )));
        }
    };
    Array::from_raw(raw, [1, 1, h, w, ch], ChannelStorage::Interleaved, st)
}

/// An uncompressed `w x h` subblock of `pixel_type` samples from its stored
/// bytes, as [`decode_subblock`] makes it.
pub fn uncompressed(stored: Vec<u8>, pixel_type: PixelType, w: u32, h: u32) -> Result<Array> {
    let (st, ch) = pixel_type.layout()?;
    Array::from_raw(finish_uncompressed(stored, pixel_type, w, h)?, [1, 1, h, w, ch], ChannelStorage::Interleaved, st)
}

/// A subblock decoded for pasting into a canvas.
///
/// A zstd subblock stays as the decoder wrote it, possibly hi/lo packed and in
/// BGR order, and becomes pixels row by row as it is pasted, so a region read
/// makes one pass over it rather than three. Other compressions arrive as
/// finished pixels.
pub enum ForPaste {
    /// Finished RGB-ordered chunky pixels.
    Pixels(Array),
    /// Finished pixels of the part of the subblock from `(x0, y0)`, decoded
    /// alone, as a JPEG XR subblock's part is.
    Part { pixels: Array, x0: u32, y0: u32 },
    /// The zstd output of a `width x height` subblock, hi/lo packed when
    /// `hilo` is set, channels in stored order.
    Raw { bytes: Vec<u8>, pixel_type: PixelType, width: u32, height: u32, hilo: bool },
}

impl ForPaste {
    /// The subblock column the pixels reach to, its width but for a part.
    pub fn width(&self) -> u32 {
        match self {
            ForPaste::Pixels(a) => a.width(),
            ForPaste::Part { pixels, x0, .. } => x0 + pixels.width(),
            ForPaste::Raw { width, .. } => *width,
        }
    }

    /// The subblock row the pixels reach to, its height but for a part.
    pub fn height(&self) -> u32 {
        match self {
            ForPaste::Pixels(a) => a.height(),
            ForPaste::Part { pixels, y0, .. } => y0 + pixels.height(),
            ForPaste::Raw { height, .. } => *height,
        }
    }

    /// Paste subblock pixels `src` into the rows of `dst`, as
    /// [`petunia_core::schedule::copy_rect`] does for finished pixels.
    pub fn paste(&self, src: LevelRect, bpp: usize, dst: &mut DstRows) {
        let (bytes, pixel_type, width, hilo) = match self {
            ForPaste::Pixels(a) => return copy_rect(a.as_slice(), a.width() as usize * bpp, src, bpp, dst),
            ForPaste::Part { pixels, x0, y0 } => {
                let src = LevelRect::new(src.x0 - x0, src.y0 - y0, src.x1 - x0, src.y1 - y0);
                return copy_rect(pixels.as_slice(), pixels.width() as usize * bpp, src, bpp, dst);
            }
            ForPaste::Raw { bytes, pixel_type, width, hilo, .. } => (bytes, *pixel_type, *width, *hilo),
        };
        paste_raw_bytes(bytes, pixel_type, width, hilo, src, bpp, dst);
    }
}

/// Paste `src` from raw subblock `bytes` (optionally hi/lo packed and/or BGR)
/// into `dst` in the order of the machine, using SIMD hi/lo unpack and BGR->RGB
/// swap per row.
fn paste_raw_bytes(
    bytes: &[u8],
    pixel_type: PixelType,
    width: u32,
    hilo: bool,
    src: LevelRect,
    bpp: usize,
    dst: &mut DstRows,
) {
    let bps = pixel_type.bytes_per_sample();
    let ch = bpp / bps;
    let bgr = pixel_type.is_bgr() && ch >= 3;
    let stride = width as usize * bpp;
    let half = bytes.len() / 2;
    for (i, row) in dst.rows_mut().take(src.height() as usize).enumerate() {
        let n = (src.width() as usize * bpp).min(row.len());
        let at = (src.y0 as usize + i) * stride + src.x0 as usize * bpp;
        let out = &mut row[..n];
        if hilo {
            let s0 = at / 2;
            let pairs = n / 2;
            petunia_kernels::planar::interleave_u8_2(
                &bytes[s0..s0 + pairs],
                &bytes[half + s0..half + s0 + pairs],
                &mut out[..pairs * 2],
            );
        } else {
            out.copy_from_slice(&bytes[at..at + n]);
        }
        if bgr {
            bgr_to_rgb(out, ch, bps);
        }
        petunia_kernels::swap::little_endian(out, bps);
    }
}

/// Decode one subblock and paste `src` directly into `dst`, reusing
/// thread-local scratch for Zstd subblocks and avoiding full-subblock copies
/// and BGR swaps on uncompressed subblocks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paste_subblock_into(
    data: &[u8],
    compression: Compression,
    pixel_type: PixelType,
    w: u32,
    h: u32,
    src: LevelRect,
    bpp: usize,
    dst: &mut DstRows,
) -> Result<()> {
    let (st, ch) = pixel_type.layout()?;
    let expected = subblock_bytes(pixel_type, w, h)?;
    let clipped = LevelRect::new(src.x0.min(w), src.y0.min(h), src.x1.min(w), src.y1.min(h));
    if clipped.is_empty() {
        return Ok(());
    }
    match compression {
        Compression::Uncompressed => {
            if data.len() < expected {
                return Err(Error::InvalidFormat(format!(
                    "CZI subblock has {} bytes, expected {expected} ({w}x{h}x{ch}@{})",
                    data.len(),
                    st.bytes()
                )));
            }
            paste_raw_bytes(&data[..expected], pixel_type, w, false, clipped, bpp, dst);
            Ok(())
        }
        Compression::Zstd0 | Compression::Zstd1 => {
            let (stream, hilo) = match compression {
                Compression::Zstd0 => (data, false),
                Compression::Zstd1 => {
                    let (stream, hilo) = zstd1_header(data)?;
                    (stream, hilo && st.bytes() == 2)
                }
                _ => unreachable!(),
            };
            with_subblock_scratch(|buf| {
                zstd_decode_into(stream, expected, buf)?;
                if hilo {
                    packed_fits(buf.len(), expected)?;
                }
                if buf.len() < expected {
                    return Err(Error::InvalidFormat(format!(
                        "CZI subblock has {} bytes, expected {expected} ({w}x{h}x{ch}@{})",
                        buf.len(),
                        st.bytes()
                    )));
                }
                paste_raw_bytes(&buf[..expected], pixel_type, w, hilo, clipped, bpp, dst);
                Ok(())
            })
        }
        _ => {
            let img = decode_subblock_for_paste(data, compression, pixel_type, w, h, clipped)?;
            let clamped = LevelRect::new(
                src.x0,
                src.y0,
                src.x1.min(img.width()),
                src.y1.min(img.height()),
            );
            img.paste(clamped, bpp, dst);
            Ok(())
        }
    }
}

/// Decode one subblock for pasting `part` of it, leaving zstd output raw (see
/// [`ForPaste`]). A JPEG XR subblock decodes only the tiles under `part`; any
/// other decodes whole.
pub fn decode_subblock_for_paste(
    data: &[u8],
    compression: Compression,
    pixel_type: PixelType,
    w: u32,
    h: u32,
    part: LevelRect,
) -> Result<ForPaste> {
    let (st, ch) = pixel_type.layout()?;
    let expected = subblock_bytes(pixel_type, w, h)?;
    let part = LevelRect::new(part.x0.min(w), part.y0.min(h), part.x1.min(w), part.y1.min(h));
    let (stream, hilo) = match compression {
        Compression::JpegXr if part != LevelRect::new(0, 0, w, h) && !part.is_empty() => {
            let pixels = decode_jpeg_xr(data, pixel_type, w, h, part)?;
            let shape = [1, 1, part.height(), part.width(), ch];
            let pixels = Array::from_raw(pixels, shape, ChannelStorage::Interleaved, st)?;
            return Ok(ForPaste::Part { pixels, x0: part.x0, y0: part.y0 });
        }
        Compression::Zstd0 => (data, false),
        Compression::Zstd1 => {
            let (stream, hilo) = zstd1_header(data)?;
            (stream, hilo && st.bytes() == 2)
        }
        _ => return decode_subblock(data, compression, pixel_type, w, h).map(ForPaste::Pixels),
    };
    let bytes = zstd_decode(stream, expected)?;
    if hilo {
        packed_fits(bytes.len(), expected)?;
    }
    if bytes.len() < expected {
        return Err(Error::InvalidFormat(format!(
            "CZI subblock has {} bytes, expected {expected} ({w}x{h}x{ch}@{})",
            bytes.len(),
            st.bytes()
        )));
    }
    Ok(ForPaste::Raw { bytes, pixel_type, width: w, height: h, hilo })
}

/// Decode a JPEG subblock into an RGB-ordered chunky buffer.
///
/// The stored bytes are a complete JPEG stream holding RGB or gray samples, so
/// they decode straight to the output order and skip the BGR swap that
/// [`finish_uncompressed`] applies to raw subblocks. JPEG samples are 8-bit, so
/// only `Gray8` and `Bgr24` subblocks can hold one.
fn decode_jpeg(data: &[u8], pixel_type: PixelType, w: u32, h: u32) -> Result<Vec<u8>> {
    let channels = match pixel_type {
        PixelType::Gray8 => petunia_codec::jpeg::Channels::Luma,
        PixelType::Bgr24 => petunia_codec::jpeg::Channels::Rgb,
        other => {
            return Err(Error::UnsupportedFormat(format!(
                "CZI JPEG subblock with pixel type {other:?}"
            )));
        }
    };
    let max_dim = w.max(h) as usize;
    let img = petunia_codec::jpeg::Jpeg::new(data, channels, max_dim).decode()?;
    if img.width() != w || img.height() != h {
        return Err(Error::InvalidFormat(format!(
            "CZI JPEG subblock decodes to {}x{}, but the directory says {w}x{h}",
            img.width(),
            img.height()
        )));
    }
    Ok(img.into_vec())
}

/// Decode a JPEG XR subblock into an RGB-ordered chunky buffer.
///
/// The codestream's components come out red, green, blue whatever the CZI
/// pixel type or the JPEG XR container's pixel format says. Zeiss labels its
/// 8-bit mosaics `Bgr24` and `24bppBGR` and its 16-bit previews `Bgr48` and
/// `48bppRGB`, and both decode to RGB, so the BGR swap [`finish_uncompressed`]
/// applies to stored bytes is not applied here. The vendor's own library and
/// the uncompressed copy of the same slide agree.
///
/// Only `part` of the `w x h` subblock is decoded, and only the codestream's
/// tiles under it are, unless it is the whole subblock.
fn decode_jpeg_xr(data: &[u8], pixel_type: PixelType, w: u32, h: u32, part: LevelRect) -> Result<Vec<u8>> {
    let (st, ch) = pixel_type.layout()?;
    // The codec returns 8-bit or 16-bit samples, and a wider type would be
    // handed the narrower ones.
    if !matches!(st, SampleType::U8 | SampleType::U16) {
        return Err(Error::UnsupportedFormat(format!("CZI JPEG-XR subblock with pixel type {pixel_type:?}")));
    }
    let map = |e: petunia_jpeg_xr::DecodeError| Error::InvalidFormat(format!("CZI JPEG-XR: {e}"));
    let whole = part == LevelRect::new(0, 0, w, h);
    if !whole {
        // The directory's size, which places the part, must be the image's.
        let (ci, _) = petunia_jpeg_xr::decode_headers(data).map_err(map)?;
        if (ci.image.width, ci.image.height) != (w, h) {
            return Err(Error::InvalidFormat(format!(
                "CZI JPEG-XR subblock is {}x{}, directory says {w}x{h}",
                ci.image.width, ci.image.height
            )));
        }
    }
    let rect = petunia_jpeg_xr::Rect { x: part.x0, y: part.y0, width: part.width(), height: part.height() };

    // Reconstruction is component-parallel; `inner_parallelism()` is every core
    // for a stand-alone subblock read and 1 inside a `par_tiles` worker, so the
    // two levels compose instead of oversubscribing.
    let threads = petunia_core::concurrency::inner_parallelism();
    let (got_w, got_h, got_ch, mut buf) = petunia_jpeg_xr::with_threads(threads, || {
        use petunia_jpeg_xr::{decode_region_u16, decode_region_u8, decode_tile_u16, decode_tile_u8};
        match (st.bytes(), whole) {
            (2, true) => decode_tile_u16(data).map(|t| (t.width, t.height, t.components, t.data)),
            (2, false) => decode_region_u16(data, rect).map(|t| (t.width, t.height, t.components, t.data)),
            (_, true) => decode_tile_u8(data).map(|t| (t.width, t.height, t.components, t.data)),
            (_, false) => decode_region_u8(data, rect).map(|t| (t.width, t.height, t.components, t.data)),
        }
    })
    .map_err(map)?;

    if got_w != part.width() || got_h != part.height() || u32::from(got_ch) != ch {
        return Err(Error::InvalidFormat(format!(
            "CZI JPEG-XR subblock decoded {got_w}x{got_h}x{got_ch}, directory says {w}x{h}x{ch}"
        )));
    }
    // The codec hands out little-endian samples.
    petunia_kernels::swap::little_endian(&mut buf, st.bytes());
    Ok(buf)
}

/// Uncompressed chunky bytes, in place, to an RGB-ordered buffer of exactly
/// the subblock's size, its samples in the order of the machine.
fn finish_uncompressed(
    mut buf: Vec<u8>,
    pixel_type: PixelType,
    w: u32,
    h: u32,
) -> Result<Vec<u8>> {
    let (_, ch) = pixel_type.layout()?;
    let bps = pixel_type.bytes_per_sample();
    let expected = subblock_bytes(pixel_type, w, h)?;
    if buf.len() < expected {
        return Err(Error::InvalidFormat(format!(
            "CZI subblock has {} bytes, expected {expected} ({w}x{h}x{ch}@{bps})",
            buf.len()
        )));
    }
    buf.truncate(expected);
    // CZI stores channel-interleaved B,G,R(,A); reorder to R,G,B(,A) by swapping
    // channel 0 (B) with channel 2 (R), each `bps` bytes wide. G / A stay put.
    if pixel_type.is_bgr() && ch >= 3 {
        bgr_to_rgb(&mut buf, ch as usize, bps);
    }
    petunia_kernels::swap::little_endian(&mut buf, bps);
    Ok(buf)
}

/// Swap channels 0 and 2 of every pixel, each `bps` bytes wide, through the
/// platform kernel where there is one.
fn bgr_to_rgb(buf: &mut [u8], ch: usize, bps: usize) {
    petunia_kernels::swap::swap_rb(buf, ch, bps);
}

/// Parse the CZI Zstd1 (`ZSTD1`) chunk header, which is a size byte followed by
/// `[chunk-id][value]` pairs, then the raw zstd stream.
///
/// Chunk id 1 is the hi/lo byte-packing flag. Returns `(zstd_stream,
/// hilo_packed)`.
fn zstd1_header(data: &[u8]) -> Result<(&[u8], bool)> {
    if data.is_empty() {
        return Err(Error::InvalidFormat("CZI Zstd1: empty payload".into()));
    }
    let hsz = data[0] as usize;
    if hsz == 0 || hsz > data.len() {
        return Err(Error::InvalidFormat(format!(
            "CZI Zstd1: bad header size {hsz}"
        )));
    }
    let mut hilo = false;
    let mut pos = 1;
    while pos + 1 < hsz {
        let chunk_id = data[pos];
        let value = data[pos + 1];
        if chunk_id == 1 {
            hilo = value & 1 != 0;
        }
        pos += 2;
    }
    Ok((&data[hsz..], hilo))
}

/// Checks that a hi/lo packed subblock unpacked to `len` bytes holds no more
/// than the `expected` bytes of its pixels.
///
/// The high bytes start halfway through what was packed. With bytes left over
/// that is either half the pixels or half the stream, and the two give
/// different samples, so neither is chosen. A subblock with too few bytes is
/// refused where its pixels are counted.
fn packed_fits(len: usize, expected: usize) -> Result<()> {
    if len > expected {
        return Err(Error::InvalidFormat(format!(
            "CZI Zstd1 subblock unpacks to {len} bytes, more than the {expected} of its pixels"
        )));
    }
    Ok(())
}

/// Undo CZI hi/lo byte-packing for 16-bit samples. The encoder wrote all low
/// bytes then all high bytes, so this re-interleaves to little-endian `u16`
/// through the platform SIMD interleave kernel.
fn hilo_unpack16(packed: &[u8]) -> Vec<u8> {
    let n = packed.len() / 2;
    let lo = &packed[..n];
    let hi = &packed[n..2 * n];
    let mut out = vec![0u8; n * 2];
    petunia_kernels::planar::interleave_u8_2(lo, hi, &mut out);
    out
}

/// Decode the zstd frame at the start of `data` into a buffer of `size` bytes,
/// the subblock's expected size.
///
/// A frame that declares its size decodes straight into that buffer. A frame
/// that holds more than `size` bytes is decoded whole, up to twice `size` plus
/// 1 MiB, and the caller keeps the first `size`.
fn zstd_decode(data: &[u8], size: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    zstd_decode_into(data, size, &mut out)?;
    Ok(out)
}

/// [`zstd_decode`] into the end of `out`.
fn zstd_decode_into(data: &[u8], size: usize, out: &mut Vec<u8>) -> Result<()> {
    let limit = size.saturating_mul(2).saturating_add(1 << 20);
    // A frame that declares its size sets aside what it needs. For one that
    // does not, `size` is the directory's claim, which the stored bytes bound.
    out.reserve(size.min(data.len().saturating_mul(128)));
    petunia_zstd::decode_frame_to_vec(data, out, limit)
        .map_err(|e| Error::InvalidFormat(format!("CZI {e}")))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The directory may claim any size for a subblock. One its frame does not
    /// fill is an error, with no memory set aside for the claim.
    #[test]
    fn a_subblock_larger_than_its_frame_is_an_error() {
        let pixels: Vec<u8> = (0..32).collect();
        let frame = petunia_zstd::encode(&pixels, 3, false);
        let decode = |w, h| decode_subblock(&frame, Compression::Zstd0, PixelType::Gray16, w, h);
        let samples = decode(4, 4).unwrap();
        for (got, want) in samples.as_slice().as_chunks::<2>().0.iter().zip(pixels.as_chunks::<2>().0) {
            assert_eq!(u16::from_ne_bytes(*got), u16::from_le_bytes(*want));
        }
        for (w, h) in [(4, 5), (1 << 20, 1 << 24), (u32::MAX, u32::MAX)] {
            assert!(decode(w, h).is_err(), "{w}x{h}");
            let whole = LevelRect::new(0, 0, w, h);
            assert!(decode_subblock_for_paste(&frame, Compression::Zstd0, PixelType::Gray16, w, h, whole).is_err(), "{w}x{h}");
        }
    }

    /// A Zstd1 payload of `packed` bytes with the hi/lo flag set.
    fn zstd1_packed(packed: &[u8]) -> Vec<u8> {
        let mut data = vec![3, 1, 1];
        data.extend_from_slice(&petunia_zstd::encode(packed, 3, false));
        data
    }

    /// The three ways a subblock is read, each as the whole subblock's bytes.
    fn every_path(data: &[u8], compression: Compression, pixel_type: PixelType, w: u32, h: u32) -> [Result<Vec<u8>>; 3] {
        use petunia_core::schedule::{Canvas, Job, run_into};
        let (st, ch) = pixel_type.layout().unwrap();
        let bpp = st.bytes() * ch as usize;
        let whole = LevelRect::new(0, 0, w, h);
        let jobs = [Job { unit: (), src: whole, dst: whole }];
        let canvas = |fill: &(dyn Fn(LevelRect, &mut DstRows) -> Result<()> + Sync)| {
            let mut out = vec![0u8; w as usize * h as usize * bpp];
            run_into(Canvas::new(&mut out, w, h, bpp)?, &jobs, |job, dst| fill(job.src, dst))?;
            Ok(out)
        };
        [
            decode_subblock(data, compression, pixel_type, w, h).map(Array::into_vec),
            canvas(&|src, dst| paste_subblock_into(data, compression, pixel_type, w, h, src, bpp, dst)),
            canvas(&|src, dst| {
                decode_subblock_for_paste(data, compression, pixel_type, w, h, src).map(|img| img.paste(src, bpp, dst))
            }),
        ]
    }

    /// A hi/lo packed subblock holds its low bytes and then its high bytes,
    /// and reads as the same samples whichever way it is read. One that
    /// unpacks to more bytes than its pixels has no place for the high bytes
    /// to start that every reading agrees on, so it is an error on each.
    #[test]
    fn a_packed_subblock_reads_the_same_on_every_path() {
        let samples: [u16; 8] = [0x0102, 0x0304, 0xA0B0, 0xFFEE, 0x0001, 0x8000, 0x1234, 0xBEEF];
        let packed = |n: usize| -> Vec<u8> {
            let low = samples[..n].iter().map(|s| *s as u8);
            low.chain(samples[..n].iter().map(|s| (*s >> 8) as u8)).collect()
        };
        let pixels: Vec<u8> = samples[..6].iter().flat_map(|s| s.to_ne_bytes()).collect();
        for read in every_path(&zstd1_packed(&packed(6)), Compression::Zstd1, PixelType::Gray16, 3, 2) {
            assert_eq!(read.unwrap(), pixels);
        }
        for (path, read) in every_path(&zstd1_packed(&packed(8)), Compression::Zstd1, PixelType::Gray16, 3, 2).into_iter().enumerate() {
            assert!(read.is_err(), "path {path} read {read:?}");
        }
        // Without the packing, bytes after the pixels are left unread.
        let mut longer: Vec<u8> = samples[..6].iter().flat_map(|s| s.to_le_bytes()).collect();
        longer.extend_from_slice(&[7, 7, 7, 7]);
        let frame = petunia_zstd::encode(&longer, 3, false);
        for read in every_path(&frame, Compression::Zstd0, PixelType::Gray16, 3, 2) {
            assert_eq!(read.unwrap(), pixels);
        }
    }

    /// The file holds little-endian samples, and every path hands out those of
    /// the machine, red first.
    #[test]
    fn samples_are_in_the_order_of_the_machine_on_every_path() {
        let wide: [u16; 12] = std::array::from_fn(|i| 0x0102 + 0x1011 * i as u16);
        let floats: [f32; 12] = std::array::from_fn(|i| 0.1 + 37.5 * i as f32);
        // The samples of four pixels, as stored and as read.
        fn colours<T: Copy, const N: usize>(samples: &[T; 12], bytes: impl Fn(T) -> [u8; N]) -> Vec<u8> {
            samples.as_chunks::<3>().0.iter().flat_map(|&[b, g, r]| [r, g, b]).flat_map(bytes).collect()
        }
        for (pixel_type, stored, want) in [
            (PixelType::Gray16, wide[..4].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), wide[..4].iter().flat_map(|v| v.to_ne_bytes()).collect()),
            (PixelType::Bgr48, wide.iter().flat_map(|v| v.to_le_bytes()).collect(), colours(&wide, u16::to_ne_bytes)),
            (PixelType::Gray32Float, floats[..4].iter().flat_map(|v| v.to_le_bytes()).collect(), floats[..4].iter().flat_map(|v| v.to_ne_bytes()).collect()),
            (PixelType::Bgr96Float, floats.iter().flat_map(|v| v.to_le_bytes()).collect(), colours(&floats, f32::to_ne_bytes)),
        ] {
            let frame = petunia_zstd::encode(&stored, 3, false);
            let headed = [&[1][..], &frame].concat();
            for (compression, data) in [(Compression::Uncompressed, &stored), (Compression::Zstd0, &frame), (Compression::Zstd1, &headed)] {
                for (path, read) in every_path(data, compression, pixel_type, 2, 2).into_iter().enumerate() {
                    assert_eq!(read.unwrap(), want, "{pixel_type:?}, {compression:?}, path {path}");
                }
            }
        }
    }

    /// A JPEG XR subblock of 16-bit samples comes back as numbers of the
    /// machine too, whole and in part. Coefficients of next to nothing leave
    /// them about half the range, which is 128 with its bytes swapped.
    #[test]
    fn wide_jpeg_xr_samples_are_in_the_order_of_the_machine() {
        // A grey image of 16 x 16 pixels in one tile: its headers, the places
        // of the three bands of coefficients, and bands of nothing but zeros.
        let headers = [0x11, 0x44, 0x44, 0x02, 0x00, 0x00, 0x00, 0x0F, 0x00, 0x00, 0x00, 0x0F, 0x01, 0x00, 0x80, 0xA0, 0x28, 0x08];
        let mut data = [&b"WMPHOTO\0"[..], &headers, &[0, 1]].concat();
        const BAND: u16 = 404;
        for at in [0, BAND, 2 * BAND, 0] {
            data.extend_from_slice(&at.to_be_bytes());
        }
        for _ in 0..3 {
            data.extend_from_slice(&[0, 0, 1, 0]);
            data.resize(data.len() + usize::from(BAND) - 4, 0);
        }
        let numbers = |bytes: &[u8]| -> Vec<u16> { bytes.as_chunks::<2>().0.iter().map(|s| u16::from_ne_bytes(*s)).collect() };
        let [whole, pasted, lent] = every_path(&data, Compression::JpegXr, PixelType::Gray16, 16, 16).map(Result::unwrap);
        assert!(whole == pasted && whole == lent);
        let whole = numbers(&whole);
        assert!(whole.iter().all(|s| s.abs_diff(0x8000) < 16), "{whole:?}");
        let part = decode_subblock_for_paste(&data, Compression::JpegXr, PixelType::Gray16, 16, 16, LevelRect::new(3, 2, 7, 5)).unwrap();
        let ForPaste::Part { pixels, .. } = part else { panic!("a part was asked for") };
        let want: Vec<u16> = (2..5).flat_map(|y| whole[y * 16 + 3..y * 16 + 7].to_vec()).collect();
        assert_eq!(numbers(pixels.as_slice()), want);
    }

    /// JPEG XR subblocks are decoded as 8-bit or 16-bit samples. One of
    /// another sample type is refused as such before any decode.
    #[test]
    fn a_jpeg_xr_subblock_of_wide_samples_is_unsupported() {
        for pixel_type in [PixelType::Gray32Float, PixelType::Gray32, PixelType::Bgr96Float] {
            let whole = decode_subblock(&[], Compression::JpegXr, pixel_type, 4, 4);
            assert!(matches!(whole, Err(Error::UnsupportedFormat(_))), "{pixel_type:?}: {whole:?}");
            let part = decode_subblock_for_paste(&[], Compression::JpegXr, pixel_type, 4, 4, LevelRect::new(0, 0, 2, 2));
            assert!(matches!(part.map(|_| ()), Err(Error::UnsupportedFormat(_))), "{pixel_type:?}");
        }
    }

    #[test]
    fn bgr_fast_paths_match_the_general_swap() {
        for (ch, bps) in [(3usize, 1usize), (4, 1), (3, 2), (4, 2), (3, 4)] {
            // Fewer pixels than one block, and several blocks plus a tail.
            for pixels in [7, 101] {
                let data: Vec<u8> = (0..ch * bps * pixels).map(|i| (i * 37 + 11) as u8).collect();
                let mut fast = data.clone();
                bgr_to_rgb(&mut fast, ch, bps);
                let mut slow = data.clone();
                for pixel in slow.chunks_exact_mut(ch * bps) {
                    for k in 0..bps {
                        pixel.swap(k, 2 * bps + k);
                    }
                }
                assert_eq!(fast, slow, "ch={ch} bps={bps} pixels={pixels}");
            }
        }
    }

    #[test]
    fn hilo_unpack_interleaves_low_then_high() {
        assert_eq!(hilo_unpack16(&[1, 2, 3, 10, 20, 30]), vec![1, 10, 2, 20, 3, 30]);
        assert_eq!(hilo_unpack16(&[1, 2, 10, 20, 99]), vec![1, 10, 2, 20]);
    }
}
