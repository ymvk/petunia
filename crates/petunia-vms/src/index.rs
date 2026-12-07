// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The restart intervals of a base tile JPEG, found as reads need them.
//!
//! A tile JPEG is tens of thousands of pixels a side, and its entropy data
//! hundreds of megabytes, which restart markers cut into intervals a read can
//! decode on their own. Where an interval starts is known only by scanning the
//! data before it for the marker that opens it. So a tile is indexed one row of
//! MCUs at a time, the rows a read covers, each scanned from where it starts.
//! The first row starts at the first entropy byte and every other row where
//! the row above it ends, or where the slide's optimisation file says.
//!
//! The optimisation file holds where each MCU row of each tile starts, the
//! byte after the restart marker before it, tile after tile in grid order. A
//! record is 40 bytes, the offset in its first eight, little-endian, and the
//! last row of the last tile may have none. It is a hint. A row is scanned
//! from its hint only when the restart marker right before it is the one that
//! should end the row above, and the scan must end where the next row's hint
//! says. A hint that fails either check drops every hint of its tile, and the
//! tile's rows are found from the top.

use std::ops::Range;
use std::path::Path;

use petunia_codec::jpeg::partial::JpegInfo;
use petunia_codec::jpeg::Segments;
use petunia_core::Source;

use crate::error::Result;
use crate::restart::{is_restart, Markers};

/// The bytes of one optimisation-file record.
const RECORD: usize = 40;

/// Where each MCU row of each tile starts per the optimisation file at
/// `path`, for tiles of `rows` MCU rows each in grid order. A tile the file
/// ends inside gets fewer hints than rows, and every tile gets none when the
/// file cannot be read or is not whole records.
pub(crate) fn load_hints(path: &Path, rows: &[usize]) -> Vec<Vec<u64>> {
    let offsets: Vec<u64> = match std::fs::read(path) {
        Ok(bytes) if bytes.len().is_multiple_of(RECORD) => {
            bytes.as_chunks::<RECORD>().0.iter().map(|r| u64::from_le_bytes(r.as_chunks::<8>().0[0])).collect()
        }
        _ => Vec::new(),
    };
    let mut at = 0;
    rows.iter()
        .map(|&n| {
            let tile = offsets.get(at..(at + n).min(offsets.len())).unwrap_or_default().to_vec();
            at += n;
            tile
        })
        .collect()
}

/// One MCU row's restart intervals.
#[derive(Clone)]
struct Row {
    /// The first entropy byte of each interval.
    starts: Box<[u64]>,
    /// Where the row's data ends. That is where the next row starts, just
    /// after the restart marker that ends this one, or the end of the entropy
    /// data after the last row.
    end: u64,
}

/// Where a scan of rows begins.
struct Start {
    /// The row.
    row: usize,
    /// Its first entropy byte.
    at: u64,
    /// Whether `at` is a hint, so the restart marker right before it must be
    /// the one that ends the row above.
    hinted: bool,
}

/// A tile's restart intervals, found one MCU row at a time as reads need them.
pub(crate) struct TileIndex {
    /// Intervals per MCU row.
    rpr: usize,
    /// Each MCU row's intervals, once found.
    rows: Vec<Option<Row>>,
    /// Where rows start per the optimisation file, while its hints hold.
    hints: Vec<u64>,
    /// The first entropy byte.
    entropy: u64,
    /// Whether a scan found markers that do not cut the rows into `rpr`
    /// intervals each, so the tile cannot be read by interval.
    misfit: bool,
}

impl TileIndex {
    /// The index of a tile with header `info` and row hints `hints`, or `None`
    /// when the tile has no restart intervals or they do not divide its rows.
    pub(crate) fn new(info: &JpegInfo, hints: Vec<u64>) -> Option<Self> {
        let rpr = info.restarts_per_row().filter(|&n| n > 0)? as usize;
        let rows = info.mcu_rows() as usize;
        (rows > 0).then(|| TileIndex { rpr, rows: vec![None; rows], hints, entropy: info.entropy_offset as u64, misfit: false })
    }

    /// Return the intervals of MCU rows `want` without scanning when every
    /// requested row is already indexed (or the tile is known to be a misfit).
    /// Returns `None` when at least one row still needs scanning.
    pub(crate) fn cached_span(&self, want: Range<usize>) -> Option<Option<Span>> {
        let want = want.start.min(self.rows.len())..want.end.min(self.rows.len());
        if self.misfit {
            return Some(None);
        }
        if self.rows[want.clone()].iter().any(Option::is_none) {
            return None;
        }
        Some(Some(self.collect_span(want)))
    }

    /// Build a [`Span`] from `want`, whose rows must all be populated.
    fn collect_span(&self, want: Range<usize>) -> Span {
        let mut starts = Vec::with_capacity(want.len() * self.rpr);
        let mut ends = Vec::with_capacity(want.len());
        for r in &self.rows[want.clone()] {
            let r = r.as_ref().expect("every row of the span was scanned above");
            starts.extend_from_slice(&r.starts);
            ends.push(r.end);
        }
        Span { rpr: self.rpr, count: self.rpr * self.rows.len(), rows: want, starts, ends }
    }

    /// The intervals of MCU rows `want`, scanning the rows not yet found from
    /// `source` into `buf`. `None` when the tile's markers do not fit its rows,
    /// so it has to be read whole.
    ///
    /// # Errors
    ///
    /// The errors of the reads.
    pub(crate) fn span(&mut self, source: &dyn Source, buf: &mut Vec<u8>, want: Range<usize>) -> Result<Option<Span>> {
        let want = want.start.min(self.rows.len())..want.end.min(self.rows.len());
        let mut row = want.start;
        while row < want.end && !self.misfit {
            if self.rows[row].is_some() {
                row += 1;
                continue;
            }
            let mut stop = row;
            while stop < want.end && self.rows[stop].is_none() {
                stop += 1;
            }
            let start = self.start_before(row);
            if !self.scan(source, buf, start, stop)? {
                // A hint failed its check. The rows found so far may rest on
                // it, so the tile starts over without hints.
                self.hints = Vec::new();
                self.rows.iter_mut().for_each(|r| *r = None);
                row = want.start;
            }
        }
        if self.misfit {
            return Ok(None);
        }
        Ok(Some(self.collect_span(want)))
    }

    /// Where to scan from to find row `row`. That is the row itself when its
    /// start is known, and otherwise the nearest row above it that is.
    fn start_before(&self, row: usize) -> Start {
        let mut r = row;
        loop {
            if r == 0 {
                return Start { row: 0, at: self.entropy, hinted: false };
            }
            if let Some(above) = &self.rows[r - 1] {
                return Start { row: r, at: above.end, hinted: false };
            }
            if let Some(&at) = self.hints.get(r) {
                return Start { row: r, at, hinted: true };
            }
            r -= 1;
        }
    }

    /// Scan rows `start.row..stop`, one after another. `false` when a hint
    /// fails its check.
    fn scan(&mut self, source: &dyn Source, buf: &mut Vec<u8>, start: Start, stop: usize) -> Result<bool> {
        let rpr = self.rpr;
        let last = self.rows.len() - 1;
        // A hinted scan starts on the marker before the row, to check it.
        let from = if start.hinted {
            match start.at.checked_sub(2).filter(|&m| m >= self.entropy) {
                Some(m) => m,
                None => return Ok(false),
            }
        } else {
            start.at
        };
        // The bytes the rows likely span, so one read takes them.
        let expect = self.hints.get(stop).map_or(1 << 20, |&end| end.saturating_sub(from) as usize);
        let mut markers = Markers::new(source, buf, from, expect);
        if start.hinted {
            let ends_above = (start.row * rpr - 1) % 8;
            match markers.next()? {
                Some((at, code)) if at == from && usize::from(code) == 0xD0 + ends_above => {}
                _ => return Ok(false),
            }
        }
        let mut at = start.at;
        for row in start.row..stop {
            let mut starts = Vec::with_capacity(rpr);
            starts.push(at);
            // The markers inside the row, then the one that ends it.
            let mut end = None;
            while end.is_none() {
                let marker = markers.next()?;
                match marker {
                    Some((m, code)) if is_restart(code) && starts.len() < rpr => starts.push(m + 2),
                    Some((m, code)) if is_restart(code) && row < last => end = Some(m + 2),
                    // A restart marker after the last interval is allowed, and
                    // ends nothing.
                    Some((_, code)) if is_restart(code) && starts.len() == rpr => starts.push(u64::MAX),
                    Some((m, _)) if row == last && starts.len() >= rpr => end = Some(m),
                    None if row == last && starts.len() >= rpr => end = Some(source.len()),
                    // Rows scanned from a hint that do not fit say only that
                    // the hint is wrong. The scan from the top decides.
                    _ if start.hinted => return Ok(false),
                    _ => {
                        self.misfit = true;
                        return Ok(true);
                    }
                }
            }
            starts.truncate(rpr);
            let end = end.expect("the loop above sets it");
            if self.hints.get(row + 1).is_some_and(|&hint| hint != end) {
                return Ok(false);
            }
            self.rows[row] = Some(Row { starts: starts.into_boxed_slice(), end });
            at = end;
        }
        Ok(true)
    }
}

/// The restart intervals of MCU rows `rows` of a tile, copied out of its
/// index ([`TileIndex::span`]).
pub(crate) struct Span {
    /// Intervals per MCU row.
    pub(crate) rpr: usize,
    /// The tile's interval count.
    count: usize,
    /// The rows.
    pub(crate) rows: Range<usize>,
    /// The first entropy byte of each interval of the rows, row after row.
    starts: Vec<u64>,
    /// Where each row's data ends.
    ends: Vec<u64>,
}

impl Span {
    /// Where interval `col` of row `row` starts.
    pub(crate) fn start(&self, row: usize, col: usize) -> u64 {
        self.starts[(row - self.rows.start) * self.rpr + col]
    }

    /// Where interval `col` of row `row` ends, which is where the next one
    /// starts, or where the row ends.
    pub(crate) fn end(&self, row: usize, col: usize) -> u64 {
        if col + 1 < self.rpr {
            self.start(row, col + 1)
        } else {
            self.ends[row - self.rows.start]
        }
    }
}

impl Segments for Span {
    fn count(&self) -> usize {
        self.count
    }

    fn start(&self, i: usize) -> Option<u64> {
        let (row, col) = (i / self.rpr, i % self.rpr);
        self.rows.contains(&row).then(|| Span::start(self, row, col))
    }
}
