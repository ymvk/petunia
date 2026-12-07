// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A JPEG as one level.
//!
//! A JPEG has no tiles, so a region read reaches its pixels one of three
//! ways.
//!
//! - **By restart interval.** A sequential stream whose restart intervals
//!   divide a row of MCUs decodes any rectangle from the intervals it
//!   overlaps, in bands of MCU rows across the thread budget. The interval
//!   offsets are found by one scan of the stream on the first read, and kept.
//! - **Decoded whole.** Any other stream, progressive ones included, is
//!   decoded once on the first read and kept, and every read copies from it.
//! - **Walked per read.** A stream of that kind past [`KEEP_DECODED_MAX`]
//!   decoded bytes is not kept. Each read decodes from the first row down to
//!   its own last one.
//!
//! Whatever a read builds, [`LevelBackend::release`] drops.

use std::sync::Arc;

use petunia_codec::jpeg::{self as codec, Channels, Coding, Segments};
use petunia_core::cache::Releasable;
use petunia_core::schedule::{self, Canvas, Job};
use petunia_core::{Array, ChannelStorage, Error, LevelBackend, LevelInfo, LevelRect, Metadata, Photometric, Result, SampleType, Selection, Source};

use crate::scan::{Opened, Stream, axes_for, copy_rect, header_prefix};

/// Guard against an absurd frame header. A JPEG cannot state more than
/// 65,535 in either direction.
const MAX_DIM: usize = 1 << 16;

/// The most decoded bytes a stream that cannot be read by interval is kept
/// decoded at, 1 GiB. A larger one is walked again by each read rather than
/// held.
pub const KEEP_DECODED_MAX: u64 = 1 << 30;

/// One JPEG, read as described in the module docs.
pub struct JpegLevel {
    source: Arc<dyn Source>,
    info: LevelInfo,
    channels: Channels,
    /// The number of restart intervals the frame holds, when it can be read
    /// by interval at all.
    intervals: Option<usize>,
    /// MCU height in pixels, the unit a band is cut in.
    mcu_h: u32,
    /// The least MCU rows a band holds, by how many times the frame is
    /// halved.
    band_least: [u32; 4],
    /// [`KEEP_DECODED_MAX`], which the tests lower to reach the walk.
    keep_max: u64,
    /// Each interval's first entropy byte, empty when the markers found do not
    /// match the frame.
    starts: Releasable<Vec<u64>>,
    decoded: Releasable<Array>,
    /// The whole file, held for a source that is not mapped.
    bytes: Releasable<Vec<u8>>,
}

/// Parse a JPEG's headers into its level, metadata and ICC profile, reading
/// the stream only through its first scan header.
pub(crate) fn open(source: Arc<dyn Source>) -> Result<Opened> {
    let (level, metadata, icc_profile) = open_level(source)?;
    Ok(Opened { level: Arc::new(level), metadata, icc_profile })
}

fn open_level(source: Arc<dyn Source>) -> Result<(JpegLevel, Metadata, Option<Vec<u8>>)> {
    let (header, head) = header_prefix(source.as_ref(), codec::header)?;
    let channels = match header.components.len() {
        1 => Channels::Luma,
        3 => Channels::Rgb,
        n => {
            return Err(Error::UnsupportedFormat(format!(
                "JPEG with {n} components; only grayscale and three-component colour read"
            )));
        }
    };
    let n = if channels == Channels::Luma { 1 } else { 3 };
    let frame = codec::partial::parse(&head)?;
    // A one-component frame codes 8x8 blocks whatever its sampling factors
    // say, which the MCU arithmetic does not model, so only 1x1 is read by
    // interval.
    let one_by_one = header.components.iter().all(|c| c.h == 1 && c.v == 1);
    let intervals = match (header.coding, frame.restarts_per_row()) {
        (Coding::Progressive, _) | (_, None) => None,
        _ if n == 1 && !one_by_one => None,
        (_, Some(per_row)) => Some(per_row as usize * frame.mcu_rows() as usize),
    };
    let info = LevelInfo {
        width: header.width,
        height: header.height,
        // One stored unit, as for the other single-strip formats.
        tile_width: header.width,
        tile_height: header.height,
        downsample: 1.0,
        sample_type: SampleType::U8,
        channel_storage: ChannelStorage::Interleaved,
        photometric: Photometric::from_samples(n),
        axes: axes_for(n),
    };
    let mut metadata = Metadata::new();
    metadata.insert(petunia_core::metadata::VENDOR, "jpeg");
    metadata.insert(
        "jpeg.coding",
        match header.coding {
            Coding::Baseline => "baseline",
            Coding::Extended => "extended",
            Coding::Progressive => "progressive",
        },
    );
    metadata.insert("jpeg.restart_interval", header.restart_interval.to_string());
    crate::density::jpeg(&head, &mut metadata);
    let icc_profile = codec::icc_profile(&head);
    drop(head);
    let level = JpegLevel {
        source,
        info,
        channels,
        intervals,
        mcu_h: frame.mcu_h.max(1),
        band_least: [0, 1, 2, 3].map(|shift| frame.band_least(shift)),
        keep_max: KEEP_DECODED_MAX,
        starts: Releasable::new(),
        decoded: Releasable::new(),
        bytes: Releasable::new(),
    };
    Ok((level, metadata, icc_profile))
}

impl JpegLevel {
    /// Samples per pixel.
    fn n(&self) -> usize {
        if self.channels == Channels::Luma { 1 } else { 3 }
    }

    /// The whole stream.
    fn bytes(&self) -> Result<Stream<'_>> {
        Stream::of(self.source.as_ref(), &self.bytes)
    }

    /// The restart intervals' starts, when the frame reads by interval and
    /// the markers match it, scanned on the first call.
    fn starts(&self, bytes: &[u8]) -> Result<Option<Arc<Vec<u64>>>> {
        let Some(intervals) = self.intervals else { return Ok(None) };
        let starts = self.starts.get_or_try_init(|| {
            let mut s = codec::restart_starts(bytes)?;
            // A marker after the last interval adds one start past the end.
            if s.len() == intervals + 1 {
                s.truncate(intervals);
            }
            if s.len() != intervals {
                s = Vec::new();
            }
            Ok(s)
        })?;
        Ok((!starts.is_empty()).then_some(starts))
    }

    fn decoded_bytes(&self) -> u64 {
        u64::from(self.info.width) * u64::from(self.info.height) * self.n() as u64
    }

    /// The whole frame decoded, kept until release.
    fn whole(&self, bytes: &[u8]) -> Result<Arc<Array>> {
        self.decoded.get_or_try_init(|| codec::Jpeg::new(bytes, self.channels, MAX_DIM).decode())
    }

    /// Decode `rect` into `out`, which holds exactly its interleaved pixels.
    fn paste(&self, rect: LevelRect, out: &mut [u8]) -> Result<()> {
        let n = self.n();
        if let Some(img) = self.decoded.get() {
            return copy_rect(&img, rect, n, out);
        }
        let bytes = self.bytes()?;
        if let Some(starts) = self.starts(&bytes)? {
            return self.banded(&bytes, &starts, 0, rect, out);
        }
        if self.decoded_bytes() <= self.keep_max {
            return copy_rect(&*self.whole(&bytes)?, rect, n, out);
        }
        let job = [Job { unit: (), src: rect, dst: LevelRect::new(0, 0, rect.width(), rect.height()) }];
        schedule::run_into(Canvas::new(out, rect.width(), rect.height(), n)?, &job, |job, dst| {
            codec::Jpeg::new(&bytes, self.channels, MAX_DIM).decode_rect(job.src, dst).map(drop)
        })
    }

    /// Decode `rect` of the frame reduced `2^shift` times through its restart
    /// intervals, in bands of whole MCU rows across the thread budget.
    fn banded(&self, bytes: &[u8], starts: &Vec<u64>, shift: u32, rect: LevelRect, out: &mut [u8]) -> Result<()> {
        // The bands' edges fall on whole MCU rows of the frame, and a band
        // holds as many as the frame's sampling asks.
        let mcu_h = (self.mcu_h >> shift).max(1);
        let least = self.band_least[shift.min(3) as usize];
        let segments: &dyn Segments = starts;
        let canvas = Canvas::new(out, rect.width(), rect.height(), self.n())?;
        schedule::run_bands(canvas, rect.y0 % mcu_h, mcu_h, least, |rows, dst| {
            let at = LevelRect::new(rect.x0, rect.y0 + rows.start, rect.x1, rect.y0 + rows.end);
            codec::Jpeg::new(bytes, self.channels, MAX_DIM).segments(segments, None).reduced(shift).decode_rect(at, dst).map(drop)
        })
    }

    fn read(&self, rect: LevelRect) -> Result<Array> {
        let n = self.n();
        let mut out = vec![0u8; rect.width() as usize * rect.height() as usize * n];
        if !rect.is_empty() {
            self.paste(rect, &mut out)?;
        }
        Array::from_raw(out, [1, 1, rect.height(), rect.width(), n as u32], ChannelStorage::Interleaved, SampleType::U8)
    }
}

/// Native [`LevelBackend`]. Core validates the rectangle and channels above
/// the trait.
impl LevelBackend for JpegLevel {
    fn info(&self) -> &LevelInfo {
        &self.info
    }

    fn decode(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage) -> Result<Array> {
        Ok(self.read(rect)?.select_channels(sel.c.0, sel.c.1)?.to_layout(layout))
    }

    fn decode_into(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage, out: &mut [u8]) -> Result<()> {
        let n = self.n();
        let whole = sel.c == (0, n as u32) && (layout == ChannelStorage::Interleaved || n == 1);
        if whole && !rect.is_empty() && out.len() == rect.width() as usize * rect.height() as usize * n {
            return self.paste(rect, out);
        }
        petunia_core::backend::fill_from(out, self.decode(rect, sel, layout)?.as_slice())
    }

    /// The frame reduced in the DCT, which skips most of a full decode. It goes
    /// through the restart intervals in bands when the frame has them, and in
    /// one pass otherwise.
    fn decode_reduced(&self, sel: Selection, shift: u32) -> Result<Option<Array>> {
        // A frame already decoded whole is a copy away from any read.
        if sel.c != (0, self.n() as u32) || self.decoded.get().is_some() {
            return Ok(None);
        }
        let bytes = self.bytes()?;
        let Some(starts) = self.starts(&bytes)? else {
            return Ok(Some(codec::Jpeg::new(&bytes, self.channels, MAX_DIM).reduced(shift).decode()?));
        };
        let (w, h) = (self.info.width.div_ceil(1 << shift), self.info.height.div_ceil(1 << shift));
        let n = self.n();
        let mut out = vec![0u8; w as usize * h as usize * n];
        self.banded(&bytes, &starts, shift, LevelRect::new(0, 0, w, h), &mut out)?;
        Ok(Some(Array::from_raw(out, [1, 1, h, w, n as u32], ChannelStorage::Interleaved, SampleType::U8)?))
    }

    /// Drops the decoded frame, the interval offsets and any held copy of the
    /// file.
    fn release(&self) {
        self.decoded.release();
        self.starts.release();
        self.bytes.release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use petunia_core::{FileSource, MemSource, Plane};

    const RESTART: &[u8] = include_bytes!("../testdata/rgb_420_restart.jpg");
    const PLAIN: &[u8] = include_bytes!("../testdata/rgb_420.jpg");

    fn level(bytes: &[u8]) -> JpegLevel {
        open_level(Arc::new(MemSource::new(bytes.to_vec()))).expect("open").0
    }

    fn all(level: &JpegLevel) -> Selection {
        Selection::new(Plane::ZERO, (0, level.n() as u32))
    }

    /// Rectangles off the MCU grid on every side, plus single pixels at the
    /// corners and the full frame, of the 70 x 41 test frame.
    const RECTS: [(u32, u32, u32, u32); 6] =
        [(0, 0, 70, 41), (0, 0, 1, 1), (69, 40, 70, 41), (5, 3, 22, 19), (17, 15, 70, 33), (0, 16, 70, 32)];

    /// What a crop of the whole decode gives.
    fn crop(whole: &Array, (x0, y0, x1, y1): (u32, u32, u32, u32)) -> Vec<u8> {
        let mut out = vec![0; ((x1 - x0) * (y1 - y0) * 3) as usize];
        copy_rect(whole, LevelRect::new(x0, y0, x1, y1), 3, &mut out).unwrap();
        out
    }

    #[test]
    fn reads_by_interval_match_the_whole_decode() {
        let level = level(RESTART);
        assert!(level.intervals.is_some(), "a restart interval per MCU row reads by interval");
        let whole = codec::Jpeg::new(RESTART, Channels::Rgb, MAX_DIM).decode().unwrap();
        for r in RECTS {
            let got = level.decode(LevelRect::new(r.0, r.1, r.2, r.3), all(&level), ChannelStorage::Interleaved).unwrap();
            assert_eq!(got.as_slice(), crop(&whole, r), "{r:?}");
        }
        assert!(level.starts.get().is_some_and(|s| !s.is_empty()), "the intervals were found and kept");
        assert!(level.decoded.get().is_none(), "nothing was decoded whole");
    }

    #[test]
    fn walked_reads_match_the_whole_decode() {
        let mut level = level(PLAIN);
        assert!(level.intervals.is_none());
        level.keep_max = 0;
        let whole = codec::Jpeg::new(PLAIN, Channels::Rgb, MAX_DIM).decode().unwrap();
        for r in RECTS {
            let got = level.decode(LevelRect::new(r.0, r.1, r.2, r.3), all(&level), ChannelStorage::Interleaved).unwrap();
            assert_eq!(got.as_slice(), crop(&whole, r), "{r:?}");
        }
        assert!(level.decoded.get().is_none(), "past the limit nothing is kept");
    }

    #[test]
    fn a_frame_under_the_limit_is_decoded_once_and_released() {
        let level = level(PLAIN);
        let r = LevelRect::new(5, 3, 22, 19);
        let first = level.decode(r, all(&level), ChannelStorage::Interleaved).unwrap();
        assert!(level.decoded.get().is_some());
        level.release();
        assert!(level.decoded.get().is_none());
        let again = level.decode(r, all(&level), ChannelStorage::Interleaved).unwrap();
        assert_eq!(first.as_slice(), again.as_slice());
    }

    #[test]
    fn reduced_decodes_agree_through_intervals_and_whole() {
        for shift in 1..=3 {
            let banded = level(RESTART).decode_reduced(all(&level(RESTART)), shift).unwrap().unwrap();
            let whole = codec::Jpeg::new(RESTART, Channels::Rgb, MAX_DIM).reduced(shift).decode().unwrap();
            assert_eq!(banded.as_slice(), whole.as_slice(), "shift {shift}");
        }
    }

    /// A source that is not mapped is read in growing windows at open, and
    /// copied whole on the first read.
    #[test]
    fn an_unmapped_source_opens_on_its_headers_and_reads_the_same() {
        let dir = std::env::temp_dir().join(format!("petunia-raster-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("restart.jpg");
        std::fs::write(&path, RESTART).unwrap();
        let unmapped = open_level(Arc::new(FileSource::open(&path).unwrap())).unwrap().0;
        let mapped = level(RESTART);
        let r = LevelRect::new(5, 3, 22, 19);
        let a = unmapped.decode(r, all(&unmapped), ChannelStorage::Interleaved).unwrap();
        let b = mapped.decode(r, all(&mapped), ChannelStorage::Interleaved).unwrap();
        assert_eq!(a.as_slice(), b.as_slice());
        assert!(unmapped.bytes.get().is_some(), "the unmapped file is held after a read");
        unmapped.release();
        assert!(unmapped.bytes.get().is_none());
        let _ = std::fs::remove_file(&path);
    }
}
