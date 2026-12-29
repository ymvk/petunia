// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A pure-Rust JPEG decoder for the streams whole-slide formats store.
//!
//! It decodes baseline and extended sequential 8-bit Huffman-coded frames,
//! with restart intervals and any sampling factors that divide the largest. A
//! tile whose tables live in a separate abbreviated stream (TIFF `JPEGTables`)
//! decodes against a [`Tables`] value parsed once and shared, with the tile's
//! own tables taking precedence.
//!
//! [`Decoder::decode`] returns the whole frame. [`Decoder::decode_window`]
//! writes a window of it into a caller's buffer with a row stride, and
//! [`Decoder::decode_window_rows`] into one slice per row, both decoding no
//! MCU row past the window and transforming only the blocks it reads.
//! [`Decoder::decode_segments`] and [`Decoder::decode_segments_rows`] do the
//! same from a table of restart-interval offsets, reading only the intervals
//! the window overlaps, for a strip too large to walk. [`icc_profile`] reads
//! an embedded ICC profile without decoding.
//!
//! # Output
//!
//! [`Color`] picks the output. [`Color::Rgb`] converts YCbCr to RGB, passes an
//! RGB stream through and repeats a grayscale one in three channels.
//! [`Color::Components`] returns three stored components unchanged, for formats
//! that store RGB in a stream tagged as YCbCr. [`Color::Luma`] returns the
//! first component. A three-component stream is RGB when its component
//! identifiers are `R`, `G`, `B` or its Adobe APP14 transform is 0, and YCbCr
//! otherwise.
//!
//! Chroma upsampling by two is a triangle filter (`(3 * near + far + 2) >> 2`
//! in each direction, rounded after each), run over the component padded to
//! whole MCUs, with edge samples standing in for missing neighbours. Other
//! ratios repeat the nearest sample.
//!
//! # Threads
//!
//! A decode runs on the thread that asks for it unless
//! [`Decoder::with_threads`] allows more, which then share a scan that has no
//! restart markers. Each decodes from a place inside the coded data. A decode
//! that starts at the wrong bit falls into step with the right one within a
//! few hundred bytes, and where the thread before arrives at the same bit in
//! the same place of an MCU the rest is right. The pixels are those of one
//! thread. A scan with restart markers divides at its intervals instead, which
//! the caller hands out ([`Decoder::decode_segments_rows`]).
//!
//! # Errors and leniency
//!
//! Arithmetic coding, lossless and hierarchical frames, 12- and 16-bit
//! precision, DNL and four-component streams are refused with
//! [`Error::Unsupported`]. By default a stream whose entropy-coded data is
//! corrupt or cut short decodes as far as it can and fills the rest with
//! mid-grey; [`Options::strict`] makes that an error.

#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

mod apart;
mod bits;
mod color;
mod decode;
#[cfg(test)]
mod drawn;
mod encode;
mod error;
mod huffman;
mod idct;
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
mod lanes;
mod markers;
mod progressive;
mod reduce;
mod simd;
#[cfg(test)]
mod tests;
mod unstuffed;
mod upsample;

pub use encode::{EncodeOptions, encode};
pub use error::Error;
pub use markers::{Coding, Component};

use decode::{Convert, Rows, Sequential, Sink};
use markers::{State, Stop, walk};

/// The output a decode makes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Color {
    /// Interleaved RGB.
    Rgb,
    /// Three components interleaved as stored, with no colour transform.
    Components,
    /// One channel, the first component.
    Luma,
}

/// Decode settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// The output to make.
    pub color: Color,
    /// The largest width or height accepted, a guard against absurd SOF
    /// dimensions.
    pub max_dim: u32,
    /// Refuse corrupt or truncated entropy-coded data instead of filling the
    /// rest of the image with mid-grey.
    pub strict: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { color: Color::Rgb, max_dim: 65535, strict: false }
    }
}

/// The offset into the stream of each restart interval's first entropy-coded
/// byte, in frame order, as [`Decoder::decode_segments`] reads them.
///
/// A vector or slice holds them outright. A reader whose file stores them can
/// look each one up there instead, so that it never holds the table.
pub trait Segments: Sync {
    /// The number of intervals.
    fn count(&self) -> usize;
    /// The start of interval `i`, or `None` past the end.
    fn start(&self, i: usize) -> Option<u64>;
}

impl Segments for &[u64] {
    fn count(&self) -> usize {
        self.len()
    }

    fn start(&self, i: usize) -> Option<u64> {
        self.get(i).copied()
    }
}

impl Segments for Vec<u64> {
    fn count(&self) -> usize {
        self.len()
    }

    fn start(&self, i: usize) -> Option<u64> {
        self.get(i).copied()
    }
}

/// What the frame and scan headers say about a stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// The coding process.
    pub coding: Coding,
    /// The frame's components.
    pub components: Vec<Component>,
    /// The restart interval in MCUs, 0 for none.
    pub restart_interval: u16,
    /// The Adobe APP14 colour transform, when the stream has one.
    pub adobe_transform: Option<u8>,
}

/// A rectangle of the frame, columns `[x0, x1)` and rows `[y0, y1)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    /// First column.
    pub x0: u32,
    /// First row.
    pub y0: u32,
    /// One past the last column.
    pub x1: u32,
    /// One past the last row.
    pub y1: u32,
}

/// A decoded frame, interleaved 8-bit samples row after row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    /// `width * height * channels` samples.
    pub pixels: Vec<u8>,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Samples per pixel, 1 or 3.
    pub channels: u32,
}

/// Quantisation and Huffman tables from an abbreviated table-specification
/// stream (`SOI`, `DQT` / `DHT` segments, `EOI`), as TIFF's `JPEGTables` tag
/// stores them, parsed once and shared by every tile.
#[derive(Clone, Default)]
pub struct Tables {
    st: State,
}

impl Tables {
    /// Parse a table-specification stream.
    ///
    /// # Errors
    ///
    /// [`Error::Corrupt`] or [`Error::Truncated`] for a malformed table, and
    /// [`Error::Corrupt`] when the stream holds a frame or a scan.
    pub fn parse(stream: &[u8]) -> Result<Tables, Error> {
        let mut st = State::default();
        match walk(stream, 0, &mut st)? {
            Stop::End if st.frame.is_none() => Ok(Tables { st }),
            _ => Err(Error::Corrupt("a table-specification stream holds a frame or scan")),
        }
    }
}

/// A decoder over one stream, parsing its headers once.
pub struct Decoder<'a> {
    data: &'a [u8],
    tables: Option<&'a Tables>,
    frame_size: Option<(u32, u32)>,
    shift: u32,
    threads: usize,
    parsed: Option<Parsed>,
}

struct Parsed {
    st: State,
    scan: markers::Scan,
    entropy: usize,
}

impl<'a> Decoder<'a> {
    /// A decoder over a complete or abbreviated stream.
    pub fn new(data: &'a [u8]) -> Self {
        Decoder { data, tables: None, frame_size: None, shift: 0, threads: 1, parsed: None }
    }

    /// Start from shared tables; the stream's own tables replace them slot by
    /// slot. The stream may then omit its SOI marker.
    pub fn with_tables(mut self, tables: &'a Tables) -> Self {
        self.tables = Some(tables);
        self
    }

    /// The frame size to use where the SOF records a width or height of 0,
    /// as a strip split into restart intervals may when the container holds
    /// the size. Either may exceed the 65,535 an SOF can record.
    pub fn with_frame_size(mut self, width: u32, height: u32) -> Self {
        self.frame_size = Some((width, height));
        self
    }

    /// Decode the frame reduced `2^shift` times in each direction, `shift`
    /// being 0 to 3, its size rounded up.
    ///
    /// Each component sample is the rounded mean of its share of the full
    /// decode's block, and at 1/8 the block's DC value, which skips the
    /// inverse DCT. A subsampled component whose ratio the reduction covers
    /// decodes straight to the output's resolution, so the reduced frame is
    /// close to an area downsample of the full decode while upsampling and
    /// converting a fraction of its samples. Windows and rows then count
    /// reduced pixels, while [`Decoder::header`] keeps the frame's own size.
    pub fn with_scale(mut self, shift: u32) -> Self {
        self.shift = shift;
        self
    }

    /// Decode on up to `threads` threads, the caller among them.
    ///
    /// They share a sequential scan without restart markers that holds every
    /// component and some 8 KB of coded data or more, in any decode but one
    /// with [`Options::strict`] or a table of segments. Any other stream is
    /// decoded by the caller alone. The pixels and the errors are the same on
    /// any number of threads.
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }

    fn parse(&mut self) -> Result<&Parsed, Error> {
        if self.parsed.is_none() {
            if self.tables.is_none() && !self.data.starts_with(&[0xFF, 0xD8]) {
                return Err(Error::NotJpeg);
            }
            let mut st = self.tables.map(|t| t.st.clone()).unwrap_or_default();
            let (scan, entropy) = match walk(self.data, 0, &mut st)? {
                Stop::Scan(scan, at) => (scan, at),
                Stop::End => return Err(Error::Truncated("headers, before any scan")),
            };
            if let (Some(f), Some((w, h))) = (st.frame.as_mut(), self.frame_size) {
                if f.width == 0 {
                    f.width = w;
                }
                if f.height == 0 {
                    f.height = h;
                }
            }
            self.parsed = Some(Parsed { st, scan, entropy });
        }
        Ok(self.parsed.as_ref().expect("parsed above"))
    }

    /// The frame header.
    ///
    /// # Errors
    ///
    /// As [`Decoder::decode`], for the headers.
    pub fn header(&mut self) -> Result<Header, Error> {
        let p = self.parse()?;
        let f = p.st.frame.as_ref().ok_or(Error::Corrupt("no SOF"))?;
        Ok(Header {
            width: f.width,
            height: f.height,
            coding: f.coding,
            components: f.comps.clone(),
            restart_interval: p.st.restart,
            adobe_transform: p.st.adobe,
        })
    }

    /// Decode the whole frame.
    ///
    /// # Errors
    ///
    /// [`Error::NotJpeg`] without an SOI marker, [`Error::Unsupported`] for a
    /// coding process or layout this decoder does not handle,
    /// [`Error::TooLarge`] past [`Options::max_dim`], [`Error::Color`] when the
    /// stream cannot make [`Options::color`], and [`Error::Corrupt`] or
    /// [`Error::Truncated`] for malformed headers (or, with
    /// [`Options::strict`], malformed entropy-coded data).
    pub fn decode(&mut self, opts: &Options) -> Result<Image, Error> {
        self.decode_reusing(opts, Vec::new())
    }

    /// [`Decoder::decode`] into `buf`, reusing its allocation when it is large
    /// enough. The buffer is resized to the frame and every byte of it is
    /// written, so what it held does not matter.
    ///
    /// A decoder that keeps decoded frames, and drops one for each it decodes,
    /// hands the dropped frame's buffer back here. Memory freshly allocated is
    /// mapped a page at a time as the decode first writes it, which costs about
    /// a tenth of the decode of a large frame.
    ///
    /// # Errors
    ///
    /// As [`Decoder::decode`].
    pub fn decode_reusing(&mut self, opts: &Options, buf: Vec<u8>) -> Result<Image, Error> {
        self.decode_with(opts, |_| buf)
    }

    /// [`Decoder::decode`] into the buffer `alloc` returns when given the
    /// frame's length in bytes. A caller whose system maps large buffers
    /// better on request (large pages) allocates the frame that way here.
    /// What the buffer holds, and its length, do not matter. The decode
    /// reserves the room the frame needs, writes every byte of it, and gives
    /// the buffer the frame's length only then, so nothing is zeroed first.
    ///
    /// # Errors
    ///
    /// As [`Decoder::decode`]. `alloc` is called only once the headers have
    /// been read and the frame's size is known.
    #[allow(unsafe_code)]
    pub fn decode_with(&mut self, opts: &Options, alloc: impl FnOnce(usize) -> Vec<u8>) -> Result<Image, Error> {
        let (width, height, convert) = self.prepare(opts)?;
        self.plausible()?;
        let n = convert.channels();
        let size = (width as usize).checked_mul(height as usize).and_then(|p| p.checked_mul(n));
        let size = size.ok_or(Error::Output("frame too large to allocate"))?;
        let mut buf = alloc(size);
        buf.clear();
        buf.reserve_exact(size);
        let rows = Rows::Strided { out: &mut buf.spare_capacity_mut()[..size], stride: width as usize * n };
        let mut sink = Sink { rows, x0: 0, x1: width as usize, y0: 0, y1: height as usize, shift: self.shift };
        self.run(opts, convert, None, &mut sink)?;
        // SAFETY: the room holds `size` bytes, and a decode that returns `Ok`
        // has written every one. It writes each row of the frame in full, and
        // fills with mid-grey the rows it could not make.
        unsafe { buf.set_len(size) };
        Ok(Image { pixels: buf, width, height, channels: n as u32 })
    }

    /// Decode the whole frame into `out`, rows `stride` bytes apart, each
    /// `width * channels` bytes long, at the size [`Decoder::with_scale`]
    /// leaves it.
    ///
    /// # Errors
    ///
    /// As [`Decoder::decode_window`].
    pub fn decode_into(&mut self, opts: &Options, out: &mut [u8], stride: usize) -> Result<(), Error> {
        // The window is in the pixels the decode makes, which a scale has
        // reduced from the frame's.
        let (width, height, _) = self.prepare(opts)?;
        let win = Window { x0: 0, y0: 0, x1: width, y1: height };
        self.decode_window(opts, win, out, stride)
    }

    /// Decode window `win` of the frame into `out`, its first pixel at
    /// `out[0]` and rows `stride` bytes apart, each `(x1 - x0) * channels`
    /// bytes long. The pixels are those of the whole frame's decode.
    ///
    /// # Errors
    ///
    /// As [`Decoder::decode`], plus [`Error::Output`] when the window leaves
    /// the frame or is empty, or `out` cannot hold it at `stride`.
    pub fn decode_window(&mut self, opts: &Options, win: Window, out: &mut [u8], stride: usize) -> Result<(), Error> {
        let (width, height, convert) = self.prepare(opts)?;
        let mut sink = sink(out, stride, win, width, height, convert, self.shift)?;
        self.run(opts, convert, None, &mut sink)
    }

    /// Decode window `win` of the frame into `rows`, one slice per window row
    /// from the top, each at least `(x1 - x0) * channels` bytes, of which the
    /// first `(x1 - x0) * channels` are written. The pixels are those of the
    /// whole frame's decode.
    ///
    /// # Errors
    ///
    /// As [`Decoder::decode`], plus [`Error::Output`] when the window leaves
    /// the frame or is empty, or `rows` holds too few rows or a row too short.
    pub fn decode_window_rows(&mut self, opts: &Options, win: Window, rows: &mut [&mut [u8]]) -> Result<(), Error> {
        let (width, height, convert) = self.prepare(opts)?;
        let mut sink = rows_sink(rows, win, width, height, convert, self.shift)?;
        self.run(opts, convert, None, &mut sink)
    }

    /// Decode window `win` from the restart intervals starting at `starts`,
    /// the offset into the stream of each interval's first entropy-coded byte
    /// in frame order, reading only the intervals the window overlaps. The
    /// stream's restart interval must divide a row of MCUs, and `starts` must
    /// hold every interval of the frame.
    ///
    /// # Errors
    ///
    /// As [`Decoder::decode_window`], plus [`Error::Unsupported`] for a
    /// progressive or multi-scan frame or a restart interval that does not
    /// divide a row of MCUs, and [`Error::Corrupt`] when `starts` does not
    /// match the frame.
    pub fn decode_segments(
        &mut self,
        opts: &Options,
        starts: &dyn Segments,
        win: Window,
        out: &mut [u8],
        stride: usize,
    ) -> Result<(), Error> {
        let (width, height, convert) = self.prepare(opts)?;
        let mut sink = sink(out, stride, win, width, height, convert, self.shift)?;
        self.run(opts, convert, Some(starts), &mut sink)
    }

    /// [`Decoder::decode_segments`] into `rows`, one slice per window row from
    /// the top, as [`Decoder::decode_window_rows`] takes them.
    ///
    /// # Errors
    ///
    /// As [`Decoder::decode_segments`], with the row checks of
    /// [`Decoder::decode_window_rows`].
    pub fn decode_segments_rows(&mut self, opts: &Options, starts: &dyn Segments, win: Window, rows: &mut [&mut [u8]]) -> Result<(), Error> {
        let (width, height, convert) = self.prepare(opts)?;
        let mut sink = rows_sink(rows, win, width, height, convert, self.shift)?;
        self.run(opts, convert, Some(starts), &mut sink)
    }

    /// Check the frame against the options and pick the conversion. Returns
    /// the size of the output, the frame's reduced by the scale.
    fn prepare(&mut self, opts: &Options) -> Result<(u32, u32, Convert), Error> {
        let shift = self.shift;
        let p = self.parse()?;
        if opts.strict && p.st.irregular {
            return Err(Error::Corrupt("bytes or markers a well-formed stream lacks"));
        }
        let f = p.st.frame.as_ref().ok_or(Error::Corrupt("no SOF"))?;
        let (w, h) = (f.width, f.height);
        if w == 0 || h == 0 {
            return Err(Error::Unsupported("a frame of zero width or height"));
        }
        if w > opts.max_dim || h > opts.max_dim {
            return Err(Error::TooLarge { width: w, height: h, max: opts.max_dim });
        }
        if shift > 3 {
            return Err(Error::Unsupported("a reduction past 1/8"));
        }
        let (rw, rh) = (decode::reduced(f.width, shift), decode::reduced(f.height, shift));
        Ok((rw as u32, rh as u32, convert_for(f, p.st.adobe, opts.color)?))
    }

    /// Refuse a large frame that the bytes after its headers cannot begin to
    /// code, before room for all of it is made.
    ///
    /// Every block takes at least a bit, whatever the coding. A frame past
    /// [`LARGE_FRAME`] pixels has to come with a [`LEAST_SHARE`]th of that, so
    /// a truncated stream still decodes as far as it goes, while a few hundred
    /// bytes that state 65535 x 65535 pixels are refused for what they are.
    fn plausible(&self) -> Result<(), Error> {
        let p = self.parsed.as_ref().expect("prepared");
        let f = p.st.frame.as_ref().expect("prepared");
        if u64::from(f.width) * u64::from(f.height) <= LARGE_FRAME {
            return Ok(());
        }
        let g = decode::Geometry::new(f)?;
        let blocks = (g.mcux * g.mcuy) as u64 * g.factors.iter().map(|&(h, v)| (h * v) as u64).sum::<u64>();
        let bytes = self.data.len().saturating_sub(p.entropy) as u64;
        if blocks / 8 / LEAST_SHARE > bytes {
            return Err(Error::Truncated("entropy-coded data, far too little for the frame's size"));
        }
        Ok(())
    }

    fn run(&mut self, opts: &Options, convert: Convert, starts: Option<&dyn Segments>, sink: &mut Sink<'_>) -> Result<(), Error> {
        let data = self.data;
        let p = self.parsed.as_ref().expect("prepared");
        let f = p.st.frame.as_ref().expect("prepared");
        let multi = f.coding == Coding::Progressive || p.scan.comps.len() != f.comps.len();
        if let Some(starts) = starts {
            if multi {
                return Err(Error::Unsupported("segments of a progressive or multi-scan frame"));
            }
            return Sequential::new(data, p.entropy, &p.st, f, &p.scan, convert, opts.strict, sink)?
                .run_segments(starts, sink);
        }
        if multi {
            // Every coefficient of the frame may be held at once.
            self.plausible()?;
            // Several scans: the scans between them may redefine tables, so
            // they walk a copy of the state.
            let mut st = p.st.clone();
            let frame = f.clone();
            return progressive::decode(data, &mut st, &frame, p.scan.clone(), p.entropy, convert, opts.strict, sink);
        }
        if self.threads > 1
            && !opts.strict
            && p.st.restart == 0
            && apart::run(data, p.entropy, &p.st, f, &p.scan, convert, sink, self.threads, apart::Cut::USUAL)?
        {
            return Ok(());
        }
        Sequential::new(data, p.entropy, &p.st, f, &p.scan, convert, opts.strict, sink)?.run(sink)
    }
}

/// The most pixels a frame has without its size being held against the bytes
/// that code it.
const LARGE_FRAME: u64 = 1 << 24;

/// A large frame needs one part in this many of the fewest bytes that could
/// code it.
const LEAST_SHARE: u64 = 16;

/// The sink for window `win` of a `width x height` frame into `out`.
#[allow(unsafe_code)]
fn sink(out: &mut [u8], stride: usize, win: Window, width: u32, height: u32, convert: Convert, shift: u32) -> Result<Sink<'_>, Error> {
    check_window(win, width, height)?;
    let row = (win.x1 - win.x0) as usize * convert.channels();
    let rows = (win.y1 - win.y0) as usize;
    let need = (rows - 1).checked_mul(stride).and_then(|n| n.checked_add(row));
    if stride < row || need.is_none_or(|need| out.len() < need) {
        return Err(Error::Output("the buffer is too small for the window at that stride"));
    }
    // SAFETY: the decode writes values into the rows and nothing else.
    let out = unsafe { decode::as_uninit(out) };
    Ok(Sink {
        rows: Rows::Strided { out, stride },
        x0: win.x0 as usize,
        x1: win.x1 as usize,
        y0: win.y0 as usize,
        y1: win.y1 as usize,
        shift,
    })
}

/// The sink for window `win` of a `width x height` frame into `rows`, one
/// slice per window row.
#[allow(unsafe_code)]
fn rows_sink<'o>(
    rows: &'o mut [&mut [u8]],
    win: Window,
    width: u32,
    height: u32,
    convert: Convert,
    shift: u32,
) -> Result<Sink<'o>, Error> {
    check_window(win, width, height)?;
    let len = (win.x1 - win.x0) as usize * convert.channels();
    let n = (win.y1 - win.y0) as usize;
    if rows.len() < n || rows[..n].iter().any(|r| r.len() < len) {
        return Err(Error::Output("the rows are too few or too short for the window"));
    }
    Ok(Sink {
        // SAFETY: the decode writes values into the rows and nothing else.
        rows: Rows::Each(rows[..n].iter_mut().map(|r| unsafe { decode::as_uninit(r) }).collect()),
        x0: win.x0 as usize,
        x1: win.x1 as usize,
        y0: win.y0 as usize,
        y1: win.y1 as usize,
        shift,
    })
}

/// Refuse a window that is empty or leaves a `width x height` frame.
fn check_window(win: Window, width: u32, height: u32) -> Result<(), Error> {
    if win.x0 >= win.x1 || win.y0 >= win.y1 || win.x1 > width || win.y1 > height {
        return Err(Error::Output("the window is empty or leaves the frame"));
    }
    Ok(())
}

/// The offset of each restart interval's first entropy-coded byte, found by
/// scanning the stream's markers, for [`Decoder::decode_segments`] on a
/// stream that comes with no such table.
///
/// # Errors
///
/// As [`Decoder::header`], for the headers.
pub fn restart_starts(data: &[u8]) -> Result<Vec<u64>, Error> {
    let mut st = State::default();
    let entropy = match walk(data, 0, &mut st)? {
        Stop::Scan(_, at) => at,
        Stop::End => return Err(Error::Truncated("headers, before any scan")),
    };
    let mut starts = vec![entropy as u64];
    let mut i = entropy;
    while i + 1 < data.len() {
        i = unstuffed::next_ff(data, i);
        if i + 1 >= data.len() {
            break;
        }
        let mut q = i + 1;
        while q < data.len() && data[q] == 0xFF {
            q += 1;
        }
        match data.get(q) {
            Some(0xD0..=0xD7) => {
                starts.push(q as u64 + 1);
                i = q + 1;
            }
            Some(0x00) => i = q + 1,
            _ => break,
        }
    }
    Ok(starts)
}

/// The input colour space of a frame and the conversion `color` asks of it.
fn convert_for(f: &markers::Frame, adobe: Option<u8>, color: Color) -> Result<Convert, Error> {
    let rgb_ids = f.comps.len() == 3 && f.comps[0].id == b'R' && f.comps[1].id == b'G' && f.comps[2].id == b'B';
    match (f.comps.len(), color) {
        (1, Color::Rgb) => Ok(Convert::GrayToRgb),
        (1, Color::Luma) => Ok(Convert::Gray),
        (1, Color::Components) => Err(Error::Color("a one-component stream has no three components to return")),
        (3, Color::Rgb) if rgb_ids || adobe == Some(0) => Ok(Convert::Interleave),
        (3, Color::Rgb) => Ok(Convert::YccToRgb),
        (3, Color::Components) => Ok(Convert::Interleave),
        (3, Color::Luma) if rgb_ids || adobe == Some(0) => Err(Error::Color("an RGB stream has no luma component")),
        (3, Color::Luma) => Ok(Convert::Gray),
        (4, _) => Err(Error::Unsupported("four-component (CMYK or YCCK) JPEG")),
        _ => Err(Error::Unsupported("a stream of two components")),
    }
}

/// Decode a complete stream with the given options.
///
/// # Errors
///
/// As [`Decoder::decode`].
pub fn decode(data: &[u8], opts: &Options) -> Result<Image, Error> {
    Decoder::new(data).decode(opts)
}

/// The ICC profile embedded in a stream's APP2 `ICC_PROFILE` segments,
/// reassembled from its chunks, reading the headers only.
///
/// `None` when the stream has none, a header cannot be parsed, or the chunks
/// disagree on their count or skip or repeat a sequence number.
pub fn icc_profile(data: &[u8]) -> Option<Vec<u8>> {
    let mut st = State::default();
    walk(data, 0, &mut st).ok()?;
    markers::icc(data, &st.icc)
}
