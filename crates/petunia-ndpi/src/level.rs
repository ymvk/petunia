// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! One resolution of an NDPI pyramid.
//!
//! Each level is a single JPEG strip rather than a tile grid. The `McuStarts`
//! index, when present, holds the offset of every restart interval's first
//! entropy-coded byte, so a region decodes straight from the strip's bytes,
//! reading only the MCU rows it touches and, within them, only the intervals
//! it overlaps. A level with no index decodes its strip from the top and stops
//! below the region.
//!
//! A strip wider or taller than the 65,535 px a JPEG frame header can record
//! has 0 for that size in its SOF. The decode then takes the size from the
//! level, and for the width from the index, since the table holds the same
//! number of intervals for every MCU row.

use std::borrow::Cow;
use std::sync::Arc;

use petunia_core::cache::OnceValue;
use petunia_core::schedule::{self, copy_rect, Canvas, DstRows, Job};
use petunia_core::{Array, Axes, AxisExtent, ChannelStorage, Error, LevelBackend, LevelInfo, LevelRect, Photometric, Result, SampleType, Selection};

/// Upper bound for a single JPEG frame's declared width or height.
///
/// Set high enough to accept any realistic histology pyramid level (the biggest
/// NDPI base levels in circulation are ~200k px on a side).
const JPEG_DIM_LIMIT: usize = 1 << 20;

use petunia_codec::jpeg::partial as jpeg;
use petunia_core::Source;
use petunia_core::source::with_scratch;
use crate::tiff::{McuStarts, ParsedIfd, tags};

/// One resolution of a [`crate::Scan`] pyramid.
pub struct Level {
    source: Arc<dyn Source>,
    info: LevelInfo,
    strip_offset: u64,
    strip_byte_count: u64,
    mcu_starts: Option<McuStarts>,
    /// Lazily-parsed JPEG header info.
    ///
    /// NDPI files map multi-GiB strips and the header walk is the bulk of
    /// `from_parsed`'s cost, so deferring it to the first `decode` call keeps
    /// `Scan::open` fast on a large file. For a non-JPEG compression the cell
    /// stays empty and is never populated.
    jpeg_info: OnceValue<jpeg::JpegInfo>,
    /// The strip's bytes before its first restart interval, its JPEG
    /// headers, kept from the first band read through a source that reads.
    head: OnceValue<Vec<u8>>,
    compression: u16,
}

/// The start of every restart interval of a band's bytes, either the level's
/// own table, read from the file, or the starts of a window of the table
/// rebuilt for bytes read in runs.
enum Starts<'a> {
    Level(&'a McuStarts),
    Window(Window),
}

/// The intervals of rows `rows` and columns `cols` of a table `count` entries
/// long and `rpr` entries a row, with their starts in bytes read in runs. No
/// other interval is in those bytes.
struct Window {
    count: usize,
    rpr: usize,
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    starts: Vec<u64>,
}

impl petunia_codec::jpeg::Segments for Starts<'_> {
    fn count(&self) -> usize {
        match self {
            Starts::Level(t) => t.len(),
            Starts::Window(w) => w.count,
        }
    }

    fn start(&self, i: usize) -> Option<u64> {
        match self {
            Starts::Level(t) => t.get(i),
            Starts::Window(w) => {
                let (r, c) = (i / w.rpr, i % w.rpr);
                if !w.rows.contains(&r) || !w.cols.contains(&c) {
                    return None;
                }
                w.starts.get((r - w.rows.start) * w.cols.len() + c - w.cols.start).copied()
            }
        }
    }
}

/// How many times the bytes a band's runs need its whole span may be for one
/// read of the span to replace a read per run.
const SPAN_RATIO: u64 = 4;

/// The bytes of `h` rows of `w` pixels of `bpp` bytes.
///
/// # Errors
///
/// [`Error::InvalidOperation`] for more bytes than a buffer holds, which on a
/// 32-bit target is an image of 2 GiB.
fn image_len(w: u32, h: u32, bpp: usize) -> Result<usize> {
    (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(bpp))
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| Error::InvalidOperation {
            operation: "read",
            reason: format!("{w} x {h} pixels of {bpp} bytes are more bytes than a buffer holds"),
        })
}

/// `n` bytes of a strip as the length of a buffer to read them into.
///
/// # Errors
///
/// [`Error::InvalidOperation`] for more bytes than a buffer holds. A strip can
/// be gigabytes, which on a 32-bit target only its bands fit.
fn addressed(n: u64) -> Result<usize> {
    isize::try_from(n).map(isize::unsigned_abs).map_err(|_| Error::InvalidOperation {
        operation: "read",
        reason: format!("{n} bytes of an ndpi strip are more than a buffer holds"),
    })
}

/// The most restart intervals a row of MCUs holds for a window's rows of the
/// table to be read whole in one call, however few of each row's entries the
/// window needs. A scanner's intervals are a couple of thousand pixels wide,
/// so a row of the widest levels holds some tens of them.
const TABLE_ROW: usize = 512;

/// The restart intervals of a level's strip, from [`Level::partial_geometry`].
struct Geometry<'a> {
    mcu_starts: &'a McuStarts,
    mcu_w: u32,
    mcu_h: u32,
    /// MCUs per restart interval, and intervals per MCU row.
    interval: u32,
    rpr: u32,
    /// The frame's width and height, the SOF's or, where it records 0, the
    /// ones the level and the index imply.
    frame: (u32, u32),
    /// The strip's parsed header.
    info: &'a jpeg::JpegInfo,
}

impl Level {
    /// Build a [`Level`] from a [`ParsedIfd`] that has already had its
    /// strip offsets reconstructed.
    ///
    /// NDPI levels must be single-strip; multi-strip IFDs are rejected.
    /// When the compression is JPEG, the header is pre-parsed so that
    /// later `decode` calls don't pay per-request parse cost.
    pub(crate) fn from_parsed(source: Arc<dyn Source>, parsed: &ParsedIfd) -> Result<Self> {
        if parsed.strip_offsets.len() != 1 || parsed.strip_byte_counts.len() != 1 {
            return Err(Error::UnsupportedFormat(format!(
                "ndpi level expected 1 strip, got {} offsets / {} counts",
                parsed.strip_offsets.len(),
                parsed.strip_byte_counts.len(),
            )));
        }
        let (sample_type, channels) = match (
            parsed.samples_per_pixel,
            parsed.bits_per_sample.as_slice(),
        ) {
            (1, [8]) => (SampleType::U8, 1u32),
            (1, [16]) => (SampleType::U16, 1u32),
            (3, [8, 8, 8]) => (SampleType::U8, 3u32),
            (4, [8, 8, 8, 8]) => (SampleType::U8, 4u32),
            (spp, bps) => {
                return Err(Error::UnsupportedFormat(format!(
                    "{spp} samples x {bps:?} bits per sample"
                )));
            }
        };

        // NDPI's JPEG codec only ever yields 3-channel RGB, so a JPEG-compressed
        // level that declares a different channel count would decode into a buffer
        // whose shape contradicts its own metadata (grayscale / RGBA JPEG NDPI does
        // not occur in practice). Reject it here rather than mis-striding or
        // panicking mid-read; the uncompressed path keeps its 1/3/4-channel,
        // u8/u16 handling.
        if parsed.compression == tags::COMP_JPEG && channels != 3 {
            return Err(Error::UnsupportedFormat(format!(
                "ndpi JPEG level declares {channels} channel(s); JPEG strips decode \
                 to 3-channel RGB only"
            )));
        }

        let strip_offset = parsed.strip_offsets[0];
        let strip_byte_count = parsed.strip_byte_counts[0];

        let jpeg_info = OnceValue::new();
        let head = OnceValue::new();

        Ok(Level {
            source,
            info: LevelInfo {
                width: parsed.width,
                height: parsed.height,
                tile_width: parsed.width,
                tile_height: parsed.height,
                downsample: 1.0,
                sample_type,
                channel_storage: ChannelStorage::Interleaved,
                photometric: Photometric::from_samples(channels),
                axes: Axes { c: AxisExtent::of(channels), ..Axes::default() },
            },
            strip_offset,
            strip_byte_count,
            mcu_starts: parsed.mcu_starts.clone(),
            jpeg_info,
            head,
            compression: parsed.compression,
        })
    }

    pub(crate) fn set_downsample(&mut self, d: f64) {
        self.info.downsample = d;
    }

    /// TIFF compression tag value for this level (`7` = JPEG, `1` =
    /// uncompressed).
    pub fn compression(&self) -> u16 {
        self.compression
    }

    /// Borrow the cached JPEG header, parsing on first call.
    ///
    /// Returns `None` for a non-JPEG compression, where there is nothing to
    /// parse. Two threads racing to first-touch is harmless, because both
    /// produce identical `JpegInfo`, the cell keeps one, and the other parse
    /// is dropped.
    fn jpeg_info(&self) -> Result<Option<&jpeg::JpegInfo>> {
        if self.compression != tags::COMP_JPEG {
            return Ok(None);
        }
        if let Some(info) = self.jpeg_info.get() {
            return Ok(Some(info));
        }
        // The headers sit at the front of the strip, so they parse from a
        // prefix grown until it holds them, which over a source that copies
        // reads kilobytes of a strip that can be gigabytes, and more of them
        // than a count of 32 bits holds.
        let len = usize::try_from(self.strip_byte_count).unwrap_or(usize::MAX);
        let mut n = len.min(4 << 10);
        let parsed = loop {
            match jpeg::parse(&self.source.range(self.strip_offset, n)?) {
                Ok(parsed) => break parsed,
                Err(_) if n < len => n = n.saturating_mul(4).min(len),
                Err(e) => return Err(e),
            }
        };
        Ok(Some(self.jpeg_info.get_or_init(|| parsed)))
    }

    /// Level geometry and pixel format.
    pub fn info(&self) -> &LevelInfo {
        &self.info
    }

    /// Decode the level's single strip, in bands on the thread budget when
    /// its restart intervals allow, as [`Level::decode_region`] does.
    ///
    /// NDPI pyramid levels aren't tiled, so the only valid tile coordinate is
    /// `(0, 0)`.
    pub(crate) fn decode_tile(&self, col: u32, row: u32) -> Result<Array> {
        if col != 0 {
            return Err(Error::OutOfBounds {
                axis: "tile_col",
                index: col,
                bound: 1,
            });
        }
        if row != 0 {
            return Err(Error::OutOfBounds {
                axis: "tile_row",
                index: row,
                bound: 1,
            });
        }
        self.decode_region(0, self.info.height, 0, self.info.width)
    }

    /// Decode an axis-aligned region `[y0..y1) x [x0..x1)` of the level.
    ///
    /// Uses the `McuStarts` index when the level carries one.
    pub(crate) fn decode_region(&self, y0: u32, y1: u32, x0: u32, x1: u32) -> Result<Array> {
        self.check(y0, y1, x0, x1)?;
        let (st, n_ch) = (self.info.sample_type, self.info.axes.c.size);
        let (out_w, out_h) = (x1 - x0, y1 - y0);
        if out_w == 0 || out_h == 0 {
            return Ok(Array::new([1, 1, out_h, out_w, n_ch], ChannelStorage::Interleaved, st));
        }
        let whole = y0 == 0 && x0 == 0 && y1 == self.info.height && x1 == self.info.width;
        // Before the buffer, as it may read the strip's headers: threads awake
        // for the clearing would only wait through that.
        let geometry = self.partial_geometry()?;
        if whole && geometry.is_none() {
            return self.decode_full_strip();
        }
        let bands = geometry.as_ref().map_or(1, |g| out_h.div_ceil(g.mcu_h * g.info.band_least(0).max(1)));
        let mut out = petunia_core::array::zeroed_for(image_len(out_w, out_h, st.bytes() * n_ch as usize)?, bands as usize);
        self.paste_region(geometry.as_ref(), y0, y1, x0, x1, &mut out)?;
        Array::from_raw(out, [1, 1, out_h, out_w, n_ch], ChannelStorage::Interleaved, st)
    }

    fn check(&self, y0: u32, y1: u32, x0: u32, x1: u32) -> Result<()> {
        if y1 > self.info.height {
            return Err(Error::OutOfBounds {
                axis: "y",
                index: y1,
                bound: self.info.height,
            });
        }
        if x1 > self.info.width {
            return Err(Error::OutOfBounds {
                axis: "x",
                index: x1,
                bound: self.info.width,
            });
        }
        if y0 > y1 || x0 > x1 {
            return Err(Error::Parse(format!(
                "invalid region y={y0}..{y1} x={x0}..{x1}"
            )));
        }
        Ok(())
    }

    /// Decode the non-empty region `[y0..y1) x [x0..x1)` into `out`, which
    /// holds exactly its interleaved pixels.
    ///
    /// Partial-decodes through `geometry`, and without one decodes the whole
    /// strip and copies the region out of it.
    fn paste_region(&self, geometry: Option<&Geometry<'_>>, y0: u32, y1: u32, x0: u32, x1: u32, out: &mut [u8]) -> Result<()> {
        if let Some(geometry) = geometry {
            return self.paste_bands(geometry, y0, y1, x0, x1, out);
        }
        let bpp = self.info.sample_type.bytes() * self.info.axes.c.size as usize;
        let jobs = [Job { unit: (), src: LevelRect::new(x0, y0, x1, y1), dst: LevelRect::new(0, 0, x1 - x0, y1 - y0) }];
        schedule::run_into(Canvas::new(out, x1 - x0, y1 - y0, bpp)?, &jobs, |job, dst| {
            if self.compression == tags::COMP_JPEG && bpp == 3 {
                // The strip decodes straight into the region, no MCU row
                // below it and only the blocks it covers.
                return decode_rect(&self.strip()?, job.src, dst);
            }
            let img = self.decode_full_strip()?;
            copy_rect(img.as_slice(), img.width() as usize * bpp, job.src, bpp, dst);
            Ok(())
        })
    }

    /// The restart intervals of the strip, when the level can be
    /// partial-decoded at all.
    ///
    /// `None` when it has no `McuStarts` index, no restart interval, or an
    /// index that does not hold the same whole number of intervals for every
    /// MCU row. Every such case depends on the level alone, never on the
    /// rectangle read.
    fn partial_geometry(&self) -> Result<Option<Geometry<'_>>> {
        let Some(info) = self.jpeg_info()? else {
            return Ok(None);
        };
        let Some(mcu_starts) = &self.mcu_starts else {
            return Ok(None);
        };
        if mcu_starts.is_empty() {
            return Ok(None);
        }

        let mcu_h = info.mcu_h;
        let mcu_w = info.mcu_w;
        let restart_interval = info.restart_interval as u32;
        if restart_interval == 0 {
            return Ok(None);
        }
        if mcu_w == 0 || mcu_h == 0 {
            return Ok(None);
        }

        // On a fully-chunked strip NDPI writes a zero SOF: neither the frame
        // width nor its height is recorded there, because both are implied by
        // the level geometry, `restart_interval * mcu_w`, and the McuStarts
        // table. Fall back to the level height, which the TIFF directory
        // records, whenever the SOF cannot supply it.
        let mcu_rows = match info.mcu_rows() {
            0 => self.info.height.div_ceil(mcu_h),
            n => n,
        };
        if mcu_rows == 0 {
            return Ok(None);
        }
        // Same story on the width axis: prefer the SOF-derived
        // `restarts_per_row`, and when the zero SOF makes it unavailable,
        // recover it from the McuStarts table as `len / mcu_rows`.
        let rpr = match info.restarts_per_row() {
            Some(v) if v > 0 => v,
            _ if mcu_starts.len() % mcu_rows as usize == 0 => {
                (mcu_starts.len() / mcu_rows as usize) as u32
            }
            _ => return Ok(None),
        };
        let expected_total_chunks = (rpr as usize).checked_mul(mcu_rows as usize);
        if expected_total_chunks == Some(0) || expected_total_chunks != Some(mcu_starts.len()) {
            // Partial-decode geometry precondition failed - bail to
            // full-frame decode rather than erroring.
            return Ok(None);
        }
        // A zero SOF size becomes the one the intervals span, which holds
        // the level and pads it to whole MCUs as the encoder did.
        let spanned = |blocks: Option<u32>, size: u32| {
            blocks.and_then(|n| n.checked_mul(size)).ok_or_else(|| {
                Error::InvalidFormat(format!(
                    "ndpi: {rpr} restart intervals of {restart_interval} MCUs a row, in {mcu_rows} rows,                      span more pixels than a frame holds"
                ))
            })
        };
        let width = match info.width {
            0 => spanned(rpr.checked_mul(restart_interval), mcu_w)?,
            w => u32::from(w),
        };
        let height = match info.height {
            0 => spanned(Some(mcu_rows), mcu_h)?,
            h => u32::from(h),
        };
        Ok(Some(Geometry { mcu_starts, mcu_w, mcu_h, interval: restart_interval, rpr, frame: (width, height), info }))
    }

    /// Decode the region into `out` through the partial decode, in bands of
    /// whole MCU rows that decode concurrently.
    ///
    /// Each band reads and decodes only its own MCU rows and restart chunks,
    /// and the rows next to them where smoothing the chroma reaches into
    /// those. The pool cuts the bands across the thread budget as the decode
    /// goes, none shorter than the frame's sampling allows without decoding
    /// more beyond the bands than inside them. On one thread this is the
    /// single partial decode it always was.
    fn paste_bands(&self, geometry: &Geometry<'_>, y0: u32, y1: u32, x0: u32, x1: u32, out: &mut [u8]) -> Result<()> {
        let mcu_h = geometry.mcu_h;
        let bpp = self.info.sample_type.bytes() * self.info.axes.c.size as usize;
        let canvas = Canvas::new(out, x1 - x0, y1 - y0, bpp)?;
        schedule::run_bands(canvas, y0 % mcu_h, mcu_h, geometry.info.band_least(0), |rows, dst| {
            let at = LevelRect::new(x0, y0 + rows.start, x1, y0 + rows.end);
            self.with_band(geometry, at, 0, |strip, starts| decode_segments(strip, starts, geometry.frame, 0, at, dst))
        })
    }

    /// The whole level reduced `2^shift` times in each direction, or `None`
    /// for a level that is not 8-bit RGB JPEG.
    ///
    /// A level the partial decode serves decodes in full-width bands of whole
    /// MCU rows on the thread budget, each reading only its own restart
    /// intervals. Any other JPEG level decodes its strip reduced in one pass.
    fn reduced(&self, shift: u32) -> Result<Option<Array>> {
        if self.compression != tags::COMP_JPEG || self.info.axes.c.size != 3 || self.info.sample_type != SampleType::U8 {
            return Ok(None);
        }
        let (w, h) = (self.info.width, self.info.height);
        let (rw, rh) = (w.div_ceil(1 << shift), h.div_ceil(1 << shift));
        let Some(geometry) = self.partial_geometry()? else {
            let strip = self.strip()?;
            let rgb = petunia_codec::jpeg::Channels::Rgb;
            let img = petunia_codec::jpeg::Jpeg::new(&strip, rgb, JPEG_DIM_LIMIT).reduced(shift).decode()?;
            if (img.width(), img.height()) != (rw, rh) {
                return Err(Error::InvalidFormat(format!(
                    "ndpi strip reduced to {}x{}, expected {rw}x{rh}",
                    img.width(),
                    img.height()
                )));
            }
            return Ok(Some(img));
        };
        // A band of whole MCU rows is whole rows of the reduced level when
        // the reduction divides the MCU height, as it does for heights that
        // are multiples of 8. Otherwise the level is one band.
        let mcu_h = geometry.mcu_h;
        let step = if mcu_h % (1 << shift) == 0 { mcu_h >> shift } else { rh };
        let mut out = vec![0u8; image_len(rw, rh, 3)?];
        // The least band is counted in MCU rows, as the steps are unless
        // the level is one band.
        schedule::run_bands(Canvas::new(&mut out, rw, rh, 3)?, 0, step, geometry.info.band_least(shift), |rows, dst| {
            let src = LevelRect::new(0, rows.start << shift, w, (rows.end << shift).min(h));
            let at = LevelRect::new(0, rows.start, rw, rows.end);
            self.with_band(&geometry, src, shift, |strip, starts| decode_segments(strip, starts, geometry.frame, shift, at, dst))
        })?;
        Ok(Some(Array::from_raw(out, [1, 1, rh, rw, 3], ChannelStorage::Interleaved, SampleType::U8)?))
    }

    /// Call `f` with the strip's bytes for decoding rectangle `at` of the level
    /// through its restart intervals, reduced `2^shift` times, and the table
    /// of interval starts into them.
    ///
    /// A source that lends its bytes, as a mapping does, lends the whole strip
    /// with the strip's own table and copies nothing. Any other source reads
    /// the strip's headers and, for each MCU row the decode visits, the run
    /// of intervals it overlaps together with the marker that ends the run,
    /// so a few tiles of a gigabyte strip read about what they decode. The
    /// columns read take one MCU more on each side than `at` covers, which
    /// holds whatever a filter across the row reaches for. The rows read
    /// take one more above and below only where the decode reads them, which
    /// is where chroma stored at half height is smoothed up
    /// (`JpegInfo::band_context`). A level decoded in bands of a row or two
    /// otherwise read each row three times over, and a tile walk on eight
    /// threads was 1.1 times slower where reads of one file wait on one
    /// another. Those reads go into a buffer the thread keeps, so a walk
    /// allocates none per tile.
    fn with_band<R>(&self, g: &Geometry<'_>, at: LevelRect, shift: u32, f: impl FnOnce(&[u8], &Starts<'_>) -> Result<R>) -> Result<R> {
        if self.source.as_contiguous().is_some() {
            return f(&self.strip()?, &Starts::Level(g.mcu_starts));
        }
        with_scratch(|bytes| {
            let starts = self.gather_band(g, at, g.info.band_context(shift), bytes)?;
            f(bytes, &starts)
        })
    }

    /// [`Level::with_band`] for a source that does not lend its bytes. It
    /// appends the strip's headers and the runs `at` needs to `bytes`, with
    /// `context` MCU rows beyond its first and last, and returns the window
    /// of interval starts into them.
    fn gather_band(&self, g: &Geometry<'_>, at: LevelRect, context: u32, bytes: &mut Vec<u8>) -> Result<Starts<'static>> {
        let starts = g.mcu_starts;
        let (rpr, interval) = (g.rpr as usize, g.interval as usize);
        let rows = starts.len() / rpr;
        let row0 = (at.y0 / g.mcu_h).saturating_sub(context) as usize;
        let row1 = ((at.y1.div_ceil(g.mcu_h) + context) as usize).min(rows);
        let col0 = (at.x0 / g.mcu_w).saturating_sub(1) as usize / interval;
        let col1 = (at.x1.div_ceil(g.mcu_w) as usize + 1).div_ceil(interval).min(rpr);
        if row1 <= row0 || col1 <= col0 {
            return Err(Error::InvalidFormat(format!("ndpi: no restart intervals cover {at:?}")));
        }
        let first = starts.get(0).ok_or_else(|| Error::InvalidFormat("ndpi: an empty McuStarts table".into()))?;
        // The headers end where the first interval starts, inside the strip.
        // The table only keeps its entries inside the file, so a start past
        // the strip would read, and keep, whatever lies before it.
        if first >= self.strip_byte_count {
            return Err(Error::InvalidFormat(format!(
                "ndpi: the first restart interval starts at byte {first}, past its strip of {} bytes",
                self.strip_byte_count
            )));
        }
        match self.head.get() {
            Some(head) if head.len() as u64 == first => bytes.extend_from_slice(head),
            _ => {
                let head = self.source.range(self.strip_offset, addressed(first)?)?.into_owned();
                bytes.extend_from_slice(&head);
                self.head.get_or_init(|| head);
            }
        }
        // The window's starts, with each row's end: the start after its last
        // interval, or the strip's end. One read covers the window when it is
        // most of the rows it spans, or when a row of the table is short
        // enough that reading the rows whole costs less than a call for
        // each; a narrow window of a long row reads row by row.
        let (n_rows, n_cols) = (row1 - row0, col1 - col0);
        let bad = || Error::InvalidFormat("ndpi: a McuStarts entry could not be read".into());
        let mut rows: Vec<Vec<u64>> = Vec::with_capacity(n_rows);
        let span_end = ((row1 - 1) * rpr + col1 + 1).min(starts.len());
        if rpr <= 4 * (n_cols + 1) || rpr <= TABLE_ROW {
            let span = starts.range(row0 * rpr + col0, span_end - (row0 * rpr + col0)).ok_or_else(bad)?;
            for r in 0..n_rows {
                let at = r * rpr;
                let mut v = span[at..(at + n_cols + 1).min(span.len())].to_vec();
                v.resize(n_cols + 1, self.strip_byte_count);
                rows.push(v);
            }
        } else {
            for r in row0..row1 {
                let k0 = r * rpr + col0;
                let n = (n_cols + 1).min(starts.len() - k0);
                let mut v = starts.range(k0, n).ok_or_else(bad)?;
                v.resize(n_cols + 1, self.strip_byte_count);
                rows.push(v);
            }
        }
        let mut table = Vec::with_capacity(n_rows * n_cols);
        // When the rows' runs follow each other and the bytes between them
        // are few next to the runs, the whole span is read in one call.
        let need: u64 = rows.iter().map(|v| v[n_cols].saturating_sub(v[0])).sum();
        let ordered = rows.windows(2).all(|w| w[0][n_cols] <= w[1][0]) && rows.iter().all(|v| v[0] < v[n_cols]);
        let (lo, hi) = (rows[0][0], rows[n_rows - 1][n_cols]);
        if ordered && hi <= self.strip_byte_count && hi - lo <= SPAN_RATIO * need {
            let base = bytes.len() as u64;
            self.source.read_append(self.strip_offset + lo, addressed(hi - lo)?, bytes)?;
            table.extend(rows.iter().flat_map(|v| v[..n_cols].iter().map(|&s| base + (s - lo))));
            let window = Window { count: starts.len(), rpr, rows: row0..row1, cols: col0..col1, starts: table };
            return Ok(Starts::Window(window));
        }
        // Otherwise rows whose runs touch, as a band's full-width rows do, are
        // read in one call.
        let mut r = 0;
        while r < n_rows {
            let lo = rows[r][0];
            let mut last = r;
            while last + 1 < n_rows && rows[last][n_cols] == rows[last + 1][0] {
                last += 1;
            }
            let hi = rows[last][n_cols];
            if hi <= lo || hi > self.strip_byte_count {
                return Err(Error::InvalidFormat(format!(
                    "ndpi restart intervals {}..{} span [{lo}..{hi}) of a {}-byte strip",
                    (row0 + r) * rpr + col0,
                    (row0 + last) * rpr + col1,
                    self.strip_byte_count
                )));
            }
            let base = bytes.len() as u64;
            self.source.read_append(self.strip_offset + lo, addressed(hi - lo)?, bytes)?;
            for row in &rows[r..=last] {
                table.extend(row[..n_cols].iter().map(|&s| base + (s - lo)));
            }
            r = last + 1;
        }
        let window = Window { count: starts.len(), rpr, rows: row0..row1, cols: col0..col1, starts: table };
        Ok(Starts::Window(window))
    }

    /// The strip's bytes, all of them.
    fn strip(&self) -> Result<Cow<'_, [u8]>> {
        self.source.range(self.strip_offset, addressed(self.strip_byte_count)?)
    }

    fn decode_full_strip(&self) -> Result<Array> {
        let bytes = self.strip()?;
        let bytes: &[u8] = &bytes;
        match self.compression {
            tags::COMP_JPEG => decode_jpeg(bytes),
            tags::COMP_NONE => {
                let bpp = self.info.sample_type.bytes() * self.info.axes.c.size as usize;
                let expected = image_len(self.info.width, self.info.height, bpp)?;
                if bytes.len() != expected {
                    return Err(Error::InvalidFormat(format!(
                        "uncompressed strip size {} != expected {expected}",
                        bytes.len()
                    )));
                }
                let mut samples = bytes.to_vec();
                // The file's samples are little-endian, as the file is, and
                // an array's are in the order of the machine.
                if cfg!(target_endian = "big") && self.info.sample_type.bytes() == 2 {
                    samples.as_chunks_mut::<2>().0.iter_mut().for_each(|s| s.swap(0, 1));
                }
                Array::from_raw(
                    samples,
                    [1, 1, self.info.height, self.info.width, self.info.axes.c.size],
                    ChannelStorage::Interleaved,
                    self.info.sample_type,
                )
            }
            c => Err(Error::UnsupportedFormat(format!("compression code {c}"))),
        }
    }
}

/// Hamamatsu stores one strip per level, so `LevelInfo::tile_width` is the
/// whole level.
///
/// That is why `decode_tile` matters here more than anywhere. Recovering a
/// tile index from a pixel range would need a `width == tile_width` test rather
/// than the usual `width <= tile_width`, since the usual one routes every read
/// anchored at (0, 0) through a full-level decode, gigabytes to return a
/// 256x256 rect. Addressing a tile by index removes that distinction.
impl LevelBackend for Level {
    fn info(&self) -> &LevelInfo {
        &self.info
    }

    fn decode(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage) -> Result<Array> {
        let img = self.decode_region(rect.y0, rect.y1, rect.x0, rect.x1)?;
        Ok(img.select_channels(sel.c.0, sel.c.1)?.to_layout(layout))
    }

    fn decode_reduced(&self, sel: Selection, shift: u32) -> Result<Option<Array>> {
        if sel.c != (0, self.info.axes.c.size) {
            return Ok(None);
        }
        self.reduced(shift)
    }

    fn decode_into(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage, out: &mut [u8]) -> Result<()> {
        let n = self.info.axes.c.size;
        let full = sel.c == (0, n) && (layout == ChannelStorage::Interleaved || n == 1);
        if full && !rect.is_empty() {
            self.check(rect.y0, rect.y1, rect.x0, rect.x1)?;
            return self.paste_region(self.partial_geometry()?.as_ref(), rect.y0, rect.y1, rect.x0, rect.x1, out);
        }
        petunia_core::backend::fill_from(out, self.decode(rect, sel, layout)?.as_slice())
    }

    fn decode_tile(
        &self,
        col: u32,
        row: u32,
        sel: Selection,
        layout: ChannelStorage,
    ) -> Result<Array> {
        let tile = self.decode_tile(col, row)?;
        Ok(tile.select_channels(sel.c.0, sel.c.1)?.to_layout(layout))
    }

    /// A level with restart intervals decodes only those a part covers. A
    /// level without decodes its whole strip for any part.
    fn decodes_parts(&self) -> bool {
        self.partial_geometry().is_ok_and(|g| g.is_some())
    }
}

/// Decode a contiguous baseline-JPEG NDPI strip into an RGB8 [`Array`].
///
/// NDPI strips are YCbCr-encoded RGB (Hamamatsu scanners don't emit grayscale).
fn decode_jpeg(bytes: &[u8]) -> Result<Array> {
    petunia_codec::jpeg::Jpeg::new(bytes, petunia_codec::jpeg::Channels::Rgb, JPEG_DIM_LIMIT).decode()
}

/// Decode rectangle `at` of a JPEG strip straight into `dst` as RGB.
fn decode_rect(bytes: &[u8], at: LevelRect, dst: &mut DstRows) -> Result<()> {
    let rgb = petunia_codec::jpeg::Channels::Rgb;
    let (w, h) = petunia_codec::jpeg::Jpeg::new(bytes, rgb, JPEG_DIM_LIMIT).decode_rect(at, dst)?;
    covers(w, h, at)
}

/// Decode rectangle `at` of a strip reduced `2^shift` times (0 for its own
/// size), in the reduced frame's pixels, straight into `dst` as RGB through
/// the restart intervals starting at `starts`, in a frame of `frame` pixels.
fn decode_segments(strip: &[u8], starts: &dyn petunia_codec::jpeg::Segments, frame: (u32, u32), shift: u32, at: LevelRect, dst: &mut DstRows) -> Result<()> {
    let rgb = petunia_codec::jpeg::Channels::Rgb;
    let (w, h) = petunia_codec::jpeg::Jpeg::new(strip, rgb, JPEG_DIM_LIMIT).segments(starts, Some(frame)).reduced(shift).decode_rect(at, dst)?;
    covers(w, h, at)
}

/// Refuse a decoded frame of `w x h` that does not cover rectangle `at`.
fn covers(w: u32, h: u32, at: LevelRect) -> Result<()> {
    if w < at.x1 || h < at.y1 {
        return Err(Error::InvalidFormat(format!(
            "ndpi decode of {w}x{h} does not cover x1={} y1={}",
            at.x1, at.y1
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use petunia_core::source::OffsetTable;

    use super::*;

    /// A source that is not held in memory, and keeps the length of the
    /// longest read it served.
    struct Reading(Vec<u8>, AtomicUsize);

    impl Source for Reading {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }
        fn range(&self, offset: u64, len: usize) -> Result<Cow<'_, [u8]>> {
            self.1.fetch_max(len, Ordering::Relaxed);
            let at = offset as usize;
            self.0.get(at..at + len).map(|b| Cow::Owned(b.to_vec())).ok_or_else(|| Error::Parse("past the end".into()))
        }
    }

    /// The header of a frame of `width` by `height` pixels in MCUs `across`
    /// blocks wide, with a restart marker every `interval` of them.
    fn frame(width: u16, height: u16, across: u8, interval: u16) -> jpeg::JpegInfo {
        let component = |id, h_sampling| jpeg::Component { id, h_sampling, v_sampling: 1, quant_table: 0 };
        jpeg::JpegInfo {
            precision: 8,
            height,
            width,
            components: vec![component(1, across), component(2, 1), component(3, 1)],
            max_h: across,
            max_v: 1,
            mcu_w: u32::from(across) * 8,
            mcu_h: 8,
            restart_interval: interval,
            sof_offset: 2,
            sos_offset: 21,
            entropy_offset: 35,
        }
    }

    /// A JPEG level of `width` by 8 pixels over `file`, whose strip is the
    /// file's first `strip` bytes and whose table is the 32-bit `entries`
    /// values at `table`.
    fn level(file: Vec<u8>, strip: u64, table: u64, entries: usize, width: u32, info: jpeg::JpegInfo) -> (Level, Arc<Reading>) {
        let reading = Arc::new(Reading(file, AtomicUsize::new(0)));
        let source: Arc<dyn Source> = reading.clone();
        let raw = OffsetTable::in_source(&source, table, entries, 4, false).unwrap();
        let jpeg_info = OnceValue::new();
        jpeg_info.get_or_init(|| info);
        let level = Level {
            mcu_starts: Some(McuStarts::new(raw, source.len()).unwrap()),
            source,
            info: LevelInfo {
                width,
                height: 8,
                tile_width: width,
                tile_height: 8,
                downsample: 1.0,
                sample_type: SampleType::U8,
                channel_storage: ChannelStorage::Interleaved,
                photometric: Photometric::Rgb,
                axes: Axes { c: AxisExtent::of(3), ..Axes::default() },
            },
            strip_offset: 0,
            strip_byte_count: strip,
            jpeg_info,
            head: OnceValue::new(),
            compression: tags::COMP_JPEG,
        };
        (level, reading)
    }

    /// The table says where the first restart interval starts, and the bytes
    /// before it are the strip's headers. A start past the strip is refused
    /// before those are read: it may be anywhere in the file, and a read of
    /// everything before it would be kept with the level.
    #[test]
    fn a_first_interval_past_the_strip_is_refused_before_it_is_read() {
        const STRIP: u64 = 4096;
        for first in [STRIP as u32, STRIP as u32 + 1, 900_000] {
            let mut file = vec![0u8; 1 << 20];
            let table = 1 << 19;
            file[table..table + 4].copy_from_slice(&first.to_le_bytes());
            file[table + 4..table + 8].copy_from_slice(&(first + 10).to_le_bytes());
            let (level, reading) = level(file, STRIP, table as u64, 2, 16, frame(16, 8, 1, 1));
            reading.1.store(0, Ordering::Relaxed);
            let e = level.decode_region(0, 8, 0, 16).unwrap_err().to_string();
            assert!(e.contains("past its strip"), "{first}: {e}");
            assert_eq!(reading.1.load(Ordering::Relaxed), 0, "{first}: a read before the refusal");
            assert!(level.head.get().is_none());
        }
    }

    /// An image is as many bytes as its pixels, and one of more bytes than a
    /// buffer holds is an error, as is a run of a strip. A product or a length
    /// cut to the bits of a count would be a short buffer.
    #[test]
    fn an_image_larger_than_a_buffer_is_an_error() {
        let fits = |n: u64| isize::try_from(n).ok().map(isize::unsigned_abs);
        for (w, h, bpp) in [(1000, 700, 3), (0, 9, 3), (1 << 16, 1 << 15, 1), (1 << 16, 1 << 16, 3), (103_680, 51_968, 3)] {
            let bytes = u64::from(w) * u64::from(h) * bpp as u64;
            assert_eq!(image_len(w, h, bpp).ok(), fits(bytes), "{w} x {h} pixels of {bpp} bytes");
        }
        // 2^64 bytes, which 64 bits wrap to none, and the largest there is.
        assert!(image_len(1 << 31, 1 << 31, 4).is_err());
        assert!(image_len(u32::MAX, u32::MAX, 6).is_err());
        for n in [0, 4096, (1 << 31) + 1, (1 << 32) + 100] {
            assert_eq!(addressed(n).ok(), fits(n), "{n} bytes");
        }
        assert!(addressed(u64::MAX).is_err());
    }

    /// A strip can be longer than a `usize` counts, and its headers are still
    /// found in its first bytes. The length cut to 32 bits would end the
    /// search 40 bytes into them.
    #[test]
    fn a_strip_past_four_gib_gives_its_headers() {
        struct Long(Vec<u8>);
        impl Source for Long {
            fn len(&self) -> u64 {
                1 << 33
            }
            fn range(&self, offset: u64, len: usize) -> Result<Cow<'_, [u8]>> {
                let at = |i: u64| self.0.get(usize::try_from(i).unwrap_or(usize::MAX)).copied().unwrap_or(0);
                Ok((offset..offset + len as u64).map(at).collect())
            }
        }
        let segment = |marker: u8, body: &[u8]| [&[0xFF, marker], &(body.len() as u16 + 2).to_be_bytes()[..], body].concat();
        let (mut quant, mut code) = (vec![1u8; 65], vec![0u8; 18]);
        quant[0] = 0;
        code[1] = 1;
        let jpeg = [
            vec![0xFF, 0xD8],
            segment(0xDB, &quant),
            segment(0xC0, &[8, 0, 8, 0, 16, 3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0]),
            segment(0xC4, &code),
            segment(0xDD, &[0, 1]),
            segment(0xDA, &[3, 1, 0, 2, 0, 3, 0, 0, 63, 0]),
        ]
        .concat();
        let (mut level, _) = level(vec![0u8; 64], (1 << 32) + 40, 0, 2, 16, frame(16, 8, 1, 1));
        level.source = Arc::new(Long(jpeg));
        level.jpeg_info = OnceValue::new();
        let info = level.jpeg_info().unwrap().expect("a JPEG level");
        assert_eq!((info.width, info.height, info.restart_interval), (16, 8, 1));
    }

    /// The samples of an uncompressed strip are little-endian, as the file is,
    /// and an array's are in the order of the machine, whichever way the strip
    /// is read. Samples of one byte have no order.
    #[test]
    fn uncompressed_samples_are_in_the_order_of_the_machine() {
        let (w, h) = (5u32, 3u32);
        let raw = |sample_type, channels: u32, strip: Vec<u8>| {
            let (mut level, _) = level(vec![0u8; 64], strip.len() as u64, 0, 2, w, frame(8, 8, 1, 1));
            level.source = Arc::new(Reading(strip, AtomicUsize::new(0)));
            level.compression = tags::COMP_NONE;
            level.mcu_starts = None;
            level.info.height = h;
            level.info.sample_type = sample_type;
            level.info.axes.c = AxisExtent::of(channels);
            level
        };
        let samples: Vec<u16> = (0..(w * h) as u16).map(|i| 0x0100 * i + 0x37).collect();
        let wide = raw(SampleType::U16, 1, samples.iter().flat_map(|s| s.to_le_bytes()).collect());
        let read = |bytes: &[u8]| -> Vec<u16> { bytes.as_chunks::<2>().0.iter().map(|&s| u16::from_ne_bytes(s)).collect() };
        assert_eq!(read(wide.decode_tile(0, 0).unwrap().as_slice()), samples);
        // Columns 1 to 4 of rows 1 to 3, as an array and into a buffer.
        let part: Vec<u16> = (1..3).flat_map(|y| (1..4).map(move |x| y * 5 + x)).map(|i: usize| samples[i]).collect();
        assert_eq!(read(wide.decode_region(1, 3, 1, 4).unwrap().as_slice()), part);
        let sel = Selection { plane: petunia_core::Plane::default(), c: (0, 1) };
        for layout in [ChannelStorage::Interleaved, ChannelStorage::Planar] {
            let mut out = vec![0u8; 2 * part.len()];
            wide.decode_into(LevelRect::new(1, 1, 4, 3), sel, layout, &mut out).unwrap();
            assert_eq!(read(&out), part, "{layout:?}");
        }
        let bytes: Vec<u8> = (0..(w * h * 3) as u8).collect();
        let rgb = raw(SampleType::U8, 3, bytes.clone());
        assert_eq!(rgb.decode_tile(0, 0).unwrap().as_slice(), bytes);
    }

    /// A frame header that records no width leaves it to the intervals: as
    /// many as a row of the table holds, each of the stated MCUs. A width
    /// that no frame can have is an error, where the product cut to 32 bits
    /// would be decoded as a frame of some other width.
    #[test]
    fn a_width_the_intervals_cannot_span_is_an_error() {
        // 4096 intervals of 65,535 MCUs of 32 pixels: 2^33 pixels and more.
        let (wide, _) = level(vec![0u8; 1 << 16], 4096, 1 << 15, 4096, 1 << 20, frame(0, 0, 4, u16::MAX));
        let e = wide.partial_geometry().err().expect("a frame of 2^33 pixels").to_string();
        assert!(e.contains("restart intervals"), "{e}");
        // The same table with intervals of one MCU is a frame 131,072 wide.
        let (fits, _) = level(vec![0u8; 1 << 16], 4096, 1 << 15, 4096, 1 << 17, frame(0, 0, 4, 1));
        assert_eq!(fits.partial_geometry().unwrap().expect("a level with intervals").frame, (4096 * 32, 8));
    }
}
