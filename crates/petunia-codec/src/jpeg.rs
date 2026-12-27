// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Baseline, extended and progressive JPEG decode through petunia-jpeg.
//!
//! Whole-buffer decode, the abbreviated `JPEGTables` variant the TIFF-family
//! formats need, a reduced decode for thumbnails, a rectangle decoded straight
//! into a region's rows, and the embedded ICC profile. The input is a borrowed view, typically into a
//! mapping; only the decoded [`Array`] is owned.

/// The restart-marker bitstream walker behind the partial decoders.
pub mod partial;

use std::sync::atomic::{AtomicBool, Ordering};

use petunia_core::schedule::DstRows;
use petunia_core::{Array, ChannelStorage, Error, LevelRect, Result, SampleType};
use petunia_jpeg::{Color, Decoder, Options, Tables, Window};
use petunia_kernels::pool;

pub use petunia_jpeg::{Coding, Header, Segments};

/// Output layout to force from the decoder.
///
/// Histology JPEG is either brightfield RGB, three samples possibly stored as
/// YCbCr, or single-channel grayscale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Channels {
    /// Three channels, converting YCbCr to RGB as standard JPEG requires.
    Rgb,
    /// Three channels with the colour transform skipped, returning the decoded
    /// components as-is.
    ///
    /// Some formats store RGB pixels in a YCbCr-tagged JPEG, where converting
    /// would apply a second transform and corrupt the colours.
    RgbNoConvert,
    /// One channel, grayscale.
    Luma,
}

impl Channels {
    /// The decode options for this layout, leniently filling what corrupt or
    /// truncated data leaves undecoded with mid-grey.
    fn options(self, max_dim: usize) -> Options {
        let color = match self {
            Channels::Rgb => Color::Rgb,
            Channels::RgbNoConvert => Color::Components,
            Channels::Luma => Color::Luma,
        };
        Options { color, max_dim: u32::try_from(max_dim).unwrap_or(u32::MAX), strict: false }
    }
}

fn decode_error(e: petunia_jpeg::Error) -> Error {
    Error::Decode(format!("jpeg: {e}").into())
}

/// An 8-bit [`Array`] of a decoded image.
fn array(img: petunia_jpeg::Image) -> Result<Array> {
    let shape = [1, 1, img.height, img.width, img.channels];
    Array::from_raw(img.pixels, shape, ChannelStorage::Interleaved, SampleType::U8)
}

/// One JPEG to decode, with the samples to make of it and how.
///
/// A request names the stream, the layout to force, and a cap on the frame's
/// width and height as a guard against absurd SOF dimensions. The builders
/// add what a format needs, and [`Jpeg::decode`] or [`Jpeg::decode_rect`]
/// runs it.
///
/// ```
/// use petunia_codec::jpeg::{Channels, Jpeg};
///
/// // Not a JPEG, so the decode says so.
/// assert!(Jpeg::new(b"no image here", Channels::Rgb, 1 << 16).decode().is_err());
/// ```
#[derive(Clone, Copy)]
#[must_use = "a request decodes nothing until `decode` or `decode_rect` is called"]
pub struct Jpeg<'a> {
    body: &'a [u8],
    tables: &'a [u8],
    channels: Channels,
    max_dim: usize,
    shift: u32,
    threads: usize,
    /// Where each restart interval starts, for a decode through them.
    starts: Option<&'a dyn Segments>,
    /// The frame's size where the SOF does not record it.
    frame: Option<(u32, u32)>,
}

impl<'a> Jpeg<'a> {
    /// A request for `body` as `channels`, refusing a frame wider or taller
    /// than `max_dim`.
    pub fn new(body: &'a [u8], channels: Channels, max_dim: usize) -> Self {
        Jpeg { body, tables: &[], channels, max_dim, shift: 0, threads: 1, starts: None, frame: None }
    }

    /// Decode with the Huffman and quantisation tables of an abbreviated
    /// `JPEGTables` stream, as the TIFF family stores them apart from each
    /// tile. Empty tables leave the stream to carry its own.
    pub fn tables(mut self, tables: &'a [u8]) -> Self {
        self.tables = tables;
        self
    }

    /// Decode the frame reduced `2^shift` times in each direction, `shift`
    /// being 0 to 3 and the size rounded up, for a thumbnail or overview.
    ///
    /// Each sample is close to the mean of its `2^shift` square of the full
    /// decode (exactly so for luma below 1/8), while the decode skips most
    /// of the work for the samples it does not make. A reduced decode runs
    /// on one thread.
    pub fn reduced(mut self, shift: u32) -> Self {
        self.shift = shift;
        self
    }

    /// Decode on up to `budget` threads, the caller among them, where the
    /// stream's restart intervals let bands of its MCU rows decode apart.
    ///
    /// A stream is cut where its restart interval divides a row of MCUs and
    /// the rows asked for hold at least two bands. A stream that does not
    /// divide that way, and one whose bands do not all decode, is decoded on
    /// one thread, so the pixels and the errors are those of the one decode.
    pub fn threads(mut self, budget: usize) -> Self {
        self.threads = budget;
        self
    }

    /// Decode a rectangle of a complete stream through its restart
    /// intervals, reading only those the rectangle overlaps, for a frame too
    /// large to walk.
    ///
    /// `starts` holds the offset into the stream of every restart interval's
    /// first entropy-coded byte, in frame order, as a vector or as a reader's
    /// own lookup into its file, and the restart interval must divide a row
    /// of MCUs. `frame` is the frame's width and height where the SOF records
    /// 0 for either, as a strip wider or taller than an SOF can record may,
    /// and is ignored where it records the size. It applies to
    /// [`Jpeg::decode_rect`] alone.
    pub fn segments(mut self, starts: &'a dyn Segments, frame: Option<(u32, u32)>) -> Self {
        self.starts = Some(starts);
        self.frame = frame;
        self
    }

    /// Decode the whole frame into an 8-bit [`Array`].
    ///
    /// # Errors
    ///
    /// [`Error::Decode`] for a stream that is not JPEG, a coding process or
    /// layout the decoder does not handle, a frame past the cap, a stream
    /// that cannot make the channels asked for, malformed headers or tables,
    /// or a reduction past 3.
    pub fn decode(self) -> Result<Array> {
        let Jpeg { body, tables, channels, max_dim, shift, threads, .. } = self;
        if shift > 0 {
            decode_reduced(tables, body, channels, max_dim, shift)
        } else if threads > 1 {
            decode_with_tables_split(tables, body, channels, max_dim, threads)
        } else {
            decode_with_tables(tables, body, channels, max_dim)
        }
    }

    /// [`Jpeg::decode`] into `buf`, reusing its allocation, as from
    /// [`TileCache::buffer`](petunia_core::TileCache::buffer). Every byte of
    /// the result is written, so what `buf` held does not matter. The buffer
    /// is reused for a full-scale stream that carries its own tables, and
    /// dropped for any other request.
    ///
    /// # Errors
    ///
    /// As [`Jpeg::decode`].
    pub fn decode_reusing(self, buf: Vec<u8>) -> Result<Array> {
        if self.shift > 0 || self.threads > 1 {
            return self.decode();
        }
        if !self.tables.is_empty() {
            let tables = Tables::parse(self.tables).map_err(decode_error)?;
            let img = Decoder::new(self.body)
                .with_tables(&tables)
                .decode_reusing(&self.channels.options(self.max_dim), buf)
                .map_err(decode_error)?;
            return array(img);
        }
        decode_reusing(self.body, self.channels, self.max_dim, buf)
    }

    /// Decode rectangle `src` of the frame straight into `dst`, one row of
    /// `dst` per row of `src`, as decoding the whole frame and copying `src`
    /// out of it would. Returns the frame's width and height, reduced when
    /// the request is.
    ///
    /// Each row of `dst` holds `src.width()` pixels of the samples the
    /// channels make (three, or one for [`Channels::Luma`]). `src` counts the
    /// pixels of the frame as decoded, so reduced ones for a reduced request.
    /// Only the part of `src` inside the frame is written, and no MCU row
    /// below it is decoded. With [`Jpeg::segments`], a rectangle wholly
    /// outside the frame writes nothing.
    ///
    /// # Errors
    ///
    /// As [`Jpeg::decode`], plus [`Error::Decode`] when the rows of `dst` are
    /// not `src.width()` pixels wide or are fewer than `src.height()`, and
    /// with [`Jpeg::segments`] for a progressive or multi-scan frame, a
    /// restart interval that does not divide a row of MCUs, or starts that
    /// do not match the frame.
    pub fn decode_rect(self, src: LevelRect, dst: &mut DstRows) -> Result<(u32, u32)> {
        let Jpeg { body, tables, channels, max_dim, shift, threads, starts, frame } = self;
        if let Some(starts) = starts {
            decode_rect_segments(body, starts, frame, channels, max_dim, shift, src, dst)
        } else if shift > 0 {
            decode_rect_reduced(tables, body, channels, max_dim, shift, src, dst)
        } else if threads > 1 {
            decode_rect_split(tables, body, channels, max_dim, src, dst, threads)
        } else {
            decode_rect(tables, body, channels, max_dim, src, dst)
        }
    }
}

/// Decode a complete JPEG into an 8-bit [`Array`].
///
/// The output is forced to `channels`, and `max_dim` caps the decoded width and
/// height as a guard against absurd SOF dimensions.
///
/// # Errors
///
/// [`Error::Decode`] for a stream that is not JPEG, a coding process or layout
/// the decoder does not handle, a frame past `max_dim`, a stream that cannot
/// make `channels`, or malformed headers.
fn decode(bytes: &[u8], channels: Channels, max_dim: usize) -> Result<Array> {
    array(Decoder::new(bytes).decode_with(&channels.options(max_dim), petunia_kernels::mem::reserved).map_err(decode_error)?)
}

/// A frame's buffer of `len` zeros, on large pages where the system grants
/// them, since a large frame mapped a small page at a time spends a good part
/// of its decode in the kernel. A whole decode takes
/// [`petunia_kernels::mem::reserved`] instead, as it writes every byte before
/// the buffer has a length.
fn frame(len: usize) -> Vec<u8> {
    petunia_kernels::mem::zeroed(len)
}

/// [`decode`] into `buf`, reusing its allocation, as from
/// [`TileCache::buffer`](petunia_core::TileCache::buffer). Every byte of the
/// result is written, so what `buf` held does not matter.
///
/// # Errors
///
/// As [`decode`].
fn decode_reusing(bytes: &[u8], channels: Channels, max_dim: usize, buf: Vec<u8>) -> Result<Array> {
    let img = Decoder::new(bytes).decode_reusing(&channels.options(max_dim), buf).map_err(decode_error)?;
    array(img)
}

/// The width and height a complete JPEG's frame header states, read without
/// decoding the image.
///
/// Lets a reader describe an image it decodes only when it is read.
///
/// # Errors
///
/// [`Error::Decode`] for a stream that is not JPEG or whose headers are
/// malformed.
pub fn dimensions(bytes: &[u8]) -> Result<(u32, u32)> {
    let header = petunia_jpeg::Decoder::new(bytes).header().map_err(decode_error)?;
    Ok((header.width, header.height))
}

/// The size, coding process, components and restart interval a complete
/// JPEG's frame and scan headers state, read without decoding the image.
///
/// The bytes need only run through the first scan header.
///
/// # Errors
///
/// [`Error::Decode`] for a stream that is not JPEG, a coding process or
/// precision the decoder does not handle, or malformed or truncated headers.
pub fn header(bytes: &[u8]) -> Result<Header> {
    petunia_jpeg::Decoder::new(bytes).header().map_err(decode_error)
}

/// The offset of each restart interval's first entropy-coded byte in a
/// complete JPEG, found by scanning its markers, for
/// [`Jpeg::segments`].
///
/// A restart marker after the last interval, which some encoders write, adds
/// one offset past the last interval.
///
/// # Errors
///
/// As [`header`].
pub fn restart_starts(bytes: &[u8]) -> Result<Vec<u64>> {
    petunia_jpeg::restart_starts(bytes).map_err(decode_error)
}

/// Decode a JPEG tile whose quantization and Huffman tables live in a separate
/// abbreviated `JPEGTables` stream, as the TIFF family stores them.
///
/// The tables are parsed and the tile decoded with them, as if they were
/// spliced in front of it. Empty `tables` decode `body` on its own.
///
/// # Errors
///
/// As [`decode`], plus [`Error::Decode`] for malformed tables.
fn decode_with_tables(tables: &[u8], body: &[u8], channels: Channels, max_dim: usize) -> Result<Array> {
    if tables.is_empty() {
        return decode(body, channels, max_dim);
    }
    let tables = Tables::parse(tables).map_err(decode_error)?;
    let img = Decoder::new(body).with_tables(&tables).decode_with(&channels.options(max_dim), petunia_kernels::mem::reserved).map_err(decode_error)?;
    array(img)
}

/// Decode a JPEG reduced `2^shift` times in each direction, `shift` being 0
/// to 3, its size rounded up, for a thumbnail or overview.
///
/// Each sample is close to the mean of its `2^shift` square of the full
/// decode (exactly so for luma below 1/8), while the decode skips most of
/// the work for the samples it does not make. `tables` is an abbreviated
/// `JPEGTables` stream, empty for a complete stream, as in
/// [`decode_with_tables`].
///
/// # Errors
///
/// As [`decode_with_tables`], plus [`Error::Decode`] for a `shift` past 3.
fn decode_reduced(tables: &[u8], body: &[u8], channels: Channels, max_dim: usize, shift: u32) -> Result<Array> {
    let parsed = if tables.is_empty() { None } else { Some(Tables::parse(tables).map_err(decode_error)?) };
    let mut decoder = Decoder::new(body).with_scale(shift);
    if let Some(t) = &parsed {
        decoder = decoder.with_tables(t);
    }
    array(decoder.decode_with(&channels.options(max_dim), petunia_kernels::mem::reserved).map_err(decode_error)?)
}

/// Decode rectangle `src` of a JPEG tile straight into `dst`, one row of `dst`
/// per row of `src`, as decoding the whole tile and copying `src` out of it
/// would. Returns the frame's width and height.
///
/// `tables` is the tile's abbreviated `JPEGTables` stream, empty for a
/// complete stream, as in [`decode_with_tables`]. Each row of `dst` holds
/// `src.width()` pixels of the samples `channels` makes (three, or one for
/// [`Channels::Luma`]). Only the part of `src` inside the frame is written,
/// and no MCU row below it is decoded.
///
/// # Errors
///
/// As [`decode_with_tables`], plus [`Error::Decode`] when the rows of `dst`
/// are not `src.width()` pixels wide or are fewer than `src.height()`.
fn decode_rect(
    tables: &[u8],
    body: &[u8],
    channels: Channels,
    max_dim: usize,
    src: LevelRect,
    dst: &mut DstRows,
) -> Result<(u32, u32)> {
    decode_rect_reduced(tables, body, channels, max_dim, 0, src, dst)
}

/// [`decode_rect`] on up to `budget` threads, the caller among them, where
/// the tile's restart intervals let bands of its MCU rows decode apart.
///
/// A tile is cut where its restart interval divides a row of MCUs and `src`
/// holds at least two bands of [`partial::JpegInfo::band_least`] rows. Each
/// band then decodes through the intervals it needs, found by a scan of the
/// tile's markers, and writes its own rows of `dst`. Any other tile, and one
/// whose bands do not all decode, is decoded by [`decode_rect`], so the
/// pixels and the errors are those of the one decode.
///
/// # Errors
///
/// As [`decode_rect`].
fn decode_rect_split(
    tables: &[u8],
    body: &[u8],
    channels: Channels,
    max_dim: usize,
    src: LevelRect,
    dst: &mut DstRows,
    budget: usize,
) -> Result<(u32, u32)> {
    if budget > 1
        && let Some(size) = rect_in_bands(tables, body, channels, max_dim, src, dst, budget)
    {
        return Ok(size);
    }
    decode_rect(tables, body, channels, max_dim, src, dst)
}

/// Decode `src` of a tile into `dst` in bands of MCU rows shared between
/// `budget` threads, and return the frame's size, or `None` when the tile
/// does not divide that way or a band fails.
fn rect_in_bands(
    tables: &[u8],
    body: &[u8],
    channels: Channels,
    max_dim: usize,
    src: LevelRect,
    dst: &mut DstRows,
    budget: usize,
) -> Option<(u32, u32)> {
    let info = partial::parse(body).ok()?;
    let n = if channels == Channels::Luma { 1 } else { 3 };
    let rows = dst.as_mut_slices();
    if rows.len() < src.height() as usize || rows.iter().any(|r| r.len() != src.width() as usize * n) {
        return None;
    }
    let y1 = src.y1.min(u32::from(info.height));
    if !splits(&info, src.y0 as usize, y1.saturating_sub(src.y0) as usize) {
        return None;
    }
    let starts = every_start(body, &info)?;
    rows_in_bands(tables, body, &starts, channels, max_dim, &info, src, rows, budget)
}

/// [`decode_with_tables`] on up to `budget` threads, the caller among them,
/// where the tile's restart intervals let bands of its MCU rows decode apart,
/// as [`decode_rect_split`] does for part of a tile.
///
/// # Errors
///
/// As [`decode_with_tables`].
fn decode_with_tables_split(tables: &[u8], body: &[u8], channels: Channels, max_dim: usize, budget: usize) -> Result<Array> {
    if budget > 1
        && let Some(img) = whole_in_bands(tables, body, channels, max_dim, budget)
    {
        return Ok(img);
    }
    decode_with_tables(tables, body, channels, max_dim)
}

/// A whole tile decoded in bands shared between `budget` threads, or `None`
/// when the tile does not divide that way, a band fails, or the frame is not
/// plainly the 8-bit samples `channels` names.
fn whole_in_bands(tables: &[u8], body: &[u8], channels: Channels, max_dim: usize, budget: usize) -> Option<Array> {
    let info = partial::parse(body).ok()?;
    let n = match (channels, info.components.len()) {
        (Channels::Luma, 1) => 1,
        (Channels::Rgb | Channels::RgbNoConvert, 3) => 3,
        _ => return None,
    };
    let (w, h) = (usize::from(info.width), usize::from(info.height));
    if info.precision != 8 || w == 0 || h == 0 || w.max(h) > max_dim || !splits(&info, 0, h) {
        return None;
    }
    // A stream that does not hold every interval its size states has no frame
    // set aside for it.
    let starts = every_start(body, &info)?;
    let mut pixels = frame(w * h * n);
    let mut rows: Vec<&mut [u8]> = pixels.chunks_exact_mut(w * n).collect();
    let src = LevelRect::new(0, 0, w as u32, h as u32);
    rows_in_bands(tables, body, &starts, channels, max_dim, &info, src, &mut rows, budget)?;
    drop(rows);
    Array::from_raw(pixels, [1, 1, h as u32, w as u32, n as u32], ChannelStorage::Interleaved, SampleType::U8).ok()
}

/// Whether `rows` rows of the tile `info` describes, from row `y0`, split into
/// at least two bands. They do when the tile restarts a whole number of times
/// a row of MCUs and the rows span two bands of
/// [`partial::JpegInfo::band_least`] MCU rows each.
fn splits(info: &partial::JpegInfo, y0: usize, rows: usize) -> bool {
    let step = info.mcu_h as usize;
    info.restarts_per_row().is_some() && (y0 % step + rows).div_ceil(step) >= 2 * info.band_least(0) as usize
}

/// Where each restart interval of the tile `info` describes starts in `body`,
/// or `None` when it does not hold as many as the frame's size makes.
fn every_start(body: &[u8], info: &partial::JpegInfo) -> Option<Vec<u64>> {
    let intervals = info.restarts_per_row()? as usize * info.mcu_rows() as usize;
    petunia_jpeg::restart_starts(body).ok().filter(|starts| starts.len() == intervals)
}

/// Decode `src` of the tile `info` describes into `rows`, one for each row of
/// `src`, in bands of MCU rows shared between `budget` threads, through the
/// intervals at `starts`. The tile has to divide, as [`splits`] says. Returns
/// the frame's size, or `None` when a band fails.
#[allow(clippy::too_many_arguments)]
fn rows_in_bands(
    tables: &[u8],
    body: &[u8],
    starts: &Vec<u64>,
    channels: Channels,
    max_dim: usize,
    info: &partial::JpegInfo,
    src: LevelRect,
    rows: &mut [&mut [u8]],
    budget: usize,
) -> Option<(u32, u32)> {
    let (width, height) = (u32::from(info.width), u32::from(info.height));
    let (x1, y1) = (src.x1.min(width), src.y1.min(height));
    if src.x0 >= x1 || src.y0 >= y1 {
        return None;
    }
    let step = info.mcu_h as usize;
    let lead = src.y0 as usize % step;
    let least = info.band_least(0) as usize;
    let inside = &mut rows[..(y1 - src.y0) as usize];
    let parsed = if tables.is_empty() { None } else { Some(Tables::parse(tables).ok()?) };
    let opts = channels.options(max_dim);
    let failed = AtomicBool::new(false);
    pool::for_range_into(inside, lead, step, pool::Grain { align: 1, least }, budget, |units, part| {
        if failed.load(Ordering::Relaxed) {
            return;
        }
        let top = src.y0 + (units.start * step).saturating_sub(lead) as u32;
        let win = Window { x0: src.x0, y0: top, x1, y1: top + part.len() as u32 };
        let mut decoder = Decoder::new(body);
        if let Some(t) = &parsed {
            decoder = decoder.with_tables(t);
        }
        if decoder.decode_segments_rows(&opts, starts, win, part).is_err() {
            failed.store(true, Ordering::Relaxed);
        }
    });
    (!failed.into_inner()).then_some((width, height))
}

/// [`decode_rect`] of the frame reduced `2^shift` times, as [`decode_reduced`]
/// makes it. `src` counts reduced pixels, and the reduced frame's size is
/// returned.
///
/// # Errors
///
/// As [`decode_rect`], plus [`Error::Decode`] for a `shift` past 3.
fn decode_rect_reduced(
    tables: &[u8],
    body: &[u8],
    channels: Channels,
    max_dim: usize,
    shift: u32,
    src: LevelRect,
    dst: &mut DstRows,
) -> Result<(u32, u32)> {
    let parsed = if tables.is_empty() { None } else { Some(Tables::parse(tables).map_err(decode_error)?) };
    let mut decoder = Decoder::new(body).with_scale(shift);
    if let Some(t) = &parsed {
        decoder = decoder.with_tables(t);
    }
    fill_rect(&mut decoder, None, channels, max_dim, shift, src, dst)
}

/// [`decode_rect`] of a complete stream through its restart intervals,
/// reading only those the rectangle overlaps, for a frame too large to walk.
///
/// `starts` holds the offset into `body` of every restart interval's first
/// entropy-coded byte, in frame order, as a vector or as a reader's own
/// lookup into its file, and the restart interval must divide a row of MCUs.
/// `frame` is the frame's width and height where the SOF records 0 for either,
/// as a strip wider or taller than an SOF can record may, and is ignored where
/// it records the size. With a `shift` above 0 the frame is
/// reduced `2^shift` times, as in [`decode_rect_reduced`]. A rectangle wholly
/// outside the frame writes nothing.
///
/// # Errors
///
/// As [`decode_rect`], plus [`Error::Decode`] for a progressive or multi-scan
/// frame, a restart interval that does not divide a row of MCUs, or `starts`
/// that do not match the frame.
#[allow(clippy::too_many_arguments)]
fn decode_rect_segments(
    body: &[u8],
    starts: &dyn Segments,
    frame: Option<(u32, u32)>,
    channels: Channels,
    max_dim: usize,
    shift: u32,
    src: LevelRect,
    dst: &mut DstRows,
) -> Result<(u32, u32)> {
    let mut decoder = Decoder::new(body).with_scale(shift);
    if let Some((w, h)) = frame {
        decoder = decoder.with_frame_size(w, h);
    }
    fill_rect(&mut decoder, Some(starts), channels, max_dim, shift, src, dst)
}

/// Decode `src` of the frame `decoder` reads, reduced `2^shift` times, into
/// `dst`, through the restart intervals at `starts` when given. Returns the
/// reduced frame's width and height.
fn fill_rect(
    decoder: &mut Decoder<'_>,
    starts: Option<&dyn Segments>,
    channels: Channels,
    max_dim: usize,
    shift: u32,
    src: LevelRect,
    dst: &mut DstRows,
) -> Result<(u32, u32)> {
    let head = decoder.header().map_err(decode_error)?;
    let (width, height) = (head.width.div_ceil(1 << shift.min(3)), head.height.div_ceil(1 << shift.min(3)));
    let win = Window { x0: src.x0, y0: src.y0, x1: src.x1.min(width), y1: src.y1.min(height) };
    let n = if channels == Channels::Luma { 1 } else { 3 };
    let rows = dst.as_mut_slices();
    if rows.len() < src.height() as usize || rows.iter().any(|r| r.len() != src.width() as usize * n) {
        return Err(Error::Decode("jpeg: the destination rows do not fit the rectangle".into()));
    }
    let opts = channels.options(max_dim);
    let inside = win.x0 < win.x1 && win.y0 < win.y1;
    match starts {
        Some(starts) if inside => decoder.decode_segments_rows(&opts, starts, win, rows),
        None if inside => decoder.decode_window_rows(&opts, win, rows),
        // A segmented frame is too large to decode whole for nothing.
        Some(_) => Ok(()),
        // No pixel of the frame falls in `src`; decode it only for its errors.
        None => decoder.decode(&opts).map(|_| ()),
    }
    .map_err(decode_error)?;
    Ok((width, height))
}

/// Encode `img`, one plane of 8-bit samples in one or three channels, as a
/// baseline JPEG at `quality` (1 to 100), recording `mpp` (micrometres per
/// pixel along x and y) as its JFIF density when it fits.
///
/// Three channels are taken as RGB and stored as Y'CbCr with chroma halved in
/// both directions.
///
/// # Errors
///
/// [`Error::InvalidOperation`] for more than one plane, a sample type other
/// than 8-bit, or a channel count other than one or three.
pub fn encode(img: &Array, quality: u8, mpp: Option<(f64, f64)>) -> Result<Vec<u8>> {
    let refuse = |reason: String| Error::InvalidOperation { operation: "jpeg::encode", reason };
    if img.t() != 1 || img.z() != 1 {
        return Err(refuse(format!(
            "a JPEG holds one plane, and this image has {} timepoints and {} focal planes",
            img.t(),
            img.z()
        )));
    }
    if img.sample_type() != SampleType::U8 {
        return Err(refuse(format!("a JPEG holds 8-bit samples, not {}", img.sample_type().name())));
    }
    if !matches!(img.channels(), 1 | 3) {
        return Err(refuse(format!("a JPEG holds one or three channels, not {}", img.channels())));
    }
    let interleaved;
    let img = if img.layout() == ChannelStorage::Interleaved {
        img
    } else {
        interleaved = img.clone().to_layout(ChannelStorage::Interleaved);
        &interleaved
    };
    // Dots per centimetre, when both sides are a whole number a JFIF segment
    // can hold.
    let per_cm = |mpp: f64| {
        let v = (1e4 / mpp).round();
        (mpp > 0.0 && (1.0..=65535.0).contains(&v)).then_some(v as u16)
    };
    let density = mpp.and_then(|(x, y)| Some((per_cm(x)?, per_cm(y)?)));
    let opts = petunia_jpeg::EncodeOptions { quality, subsample: true, density };
    petunia_jpeg::encode(img.as_slice(), img.width(), img.height(), img.channels(), &opts).map_err(decode_error)
}

/// The ICC profile embedded in a JPEG's APP2 `ICC_PROFILE` segments,
/// reassembled from its chunks, reading the headers only.
///
/// `None` when the stream has none, a header cannot be parsed, or the chunks
/// disagree on their count or skip or repeat a sequence number.
pub fn icc_profile(bytes: &[u8]) -> Option<Vec<u8>> {
    petunia_jpeg::icc_profile(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_garbage() {
        assert!(Jpeg::new(b"not a jpeg", Channels::Rgb, 4096).decode().is_err());
    }

    /// A 40 by 24 picture with a gradient in each channel, as a JPEG.
    fn picture() -> Vec<u8> {
        let (w, h) = (40u32, 24u32);
        let mut px = Vec::new();
        for y in 0..h {
            for x in 0..w {
                px.extend_from_slice(&[(x * 6) as u8, (y * 10) as u8, ((x + y) * 3) as u8]);
            }
        }
        let img = Array::from_raw(px, [1, 1, h, w, 3], ChannelStorage::Interleaved, SampleType::U8).unwrap();
        encode(&img, 90, None).unwrap()
    }

    /// Every way of asking for the whole frame gives the one decode, and a
    /// rectangle gives that decode's pixels under it.
    #[test]
    fn a_request_decodes_as_its_parts_say() {
        use petunia_core::schedule::{self, Canvas, Job};

        let bytes = picture();
        let request = Jpeg::new(&bytes, Channels::Rgb, 4096);
        let whole = request.decode().unwrap();
        assert_eq!((whole.width(), whole.height(), whole.channels()), (40, 24, 3));
        assert_eq!(request.threads(4).decode().unwrap().as_slice(), whole.as_slice());
        assert_eq!(request.tables(&[]).decode().unwrap().as_slice(), whole.as_slice());
        assert_eq!(request.decode_reusing(vec![7; 16]).unwrap().as_slice(), whole.as_slice());

        let half = request.reduced(1).decode().unwrap();
        assert_eq!((half.width(), half.height()), (20, 12));
        assert_eq!(request.reduced(1).decode_reusing(Vec::new()).unwrap().as_slice(), half.as_slice());
        assert!(request.reduced(4).decode().is_err());

        let src = LevelRect::new(9, 5, 30, 20);
        let want = whole.crop(src.x0, src.y0, src.width(), src.height()).unwrap();
        for threads in [1, 4] {
            let mut out = vec![0u8; want.as_slice().len()];
            let job = [Job { unit: (), src, dst: LevelRect::new(0, 0, src.width(), src.height()) }];
            let mut size = (0, 0);
            let seen = std::sync::Mutex::new(&mut size);
            schedule::run_into(Canvas::new(&mut out, src.width(), src.height(), 3).unwrap(), &job, |job, dst| {
                **seen.lock().unwrap() = request.threads(threads).decode_rect(job.src, dst)?;
                Ok(())
            })
            .unwrap();
            assert_eq!(size, (40, 24), "threads {threads}");
            assert_eq!(out, want.as_slice(), "threads {threads}");
        }
    }

    /// A few bytes that state a frame of 65,535 pixels a side are refused, on
    /// one thread and on several, before room for the frame is made.
    #[test]
    fn a_huge_frame_of_a_few_bytes_is_refused() {
        let mut bytes = picture();
        let sof = bytes.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
        bytes[sof + 5..sof + 9].fill(0xFF);
        // A restart interval of one row of MCUs, so that the frame would divide.
        let across = 65535u32.div_ceil(partial::parse(&bytes).unwrap().mcu_w) as u16;
        let sos = bytes.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
        bytes.splice(sos..sos, [0xFF, 0xDD, 0, 4].into_iter().chain(across.to_be_bytes()));
        let info = partial::parse(&bytes).unwrap();
        assert!(splits(&info, 0, 65535));
        assert_eq!(every_start(&bytes, &info), None);
        for threads in [1, 8] {
            assert!(Jpeg::new(&bytes, Channels::Rgb, 1 << 20).threads(threads).decode().is_err(), "threads {threads}");
        }
        // A tile's own size refuses the frame whatever its data.
        assert!(Jpeg::new(&picture(), Channels::Rgb, 39).decode().is_err());
    }
}
