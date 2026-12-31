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
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::path::Path;
use std::sync::Mutex;

use petunia_codec::jpeg::partial::JpegInfo;
use petunia_codec::jpeg::Segments;
use petunia_core::Source;
use petunia_core::concurrency::inner_parallelism;
use petunia_core::source::with_scratch;
use petunia_kernels::pool::{Grain, for_range_into};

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
    /// How many MCU rows there are, and the intervals of each, once found.
    count: usize,
    rows: Vec<Option<Row>>,
    /// Where rows start per the optimisation file, while its hints hold.
    hints: Vec<u64>,
    /// The first entropy byte.
    entropy: u64,
    /// Whether a scan found markers that do not cut the rows into `rpr`
    /// intervals each, so the tile cannot be read by interval.
    misfit: bool,
}

/// How a scan of rows ended.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Scan {
    /// With every row's intervals.
    Found,
    /// At a hint that is wrong.
    BadHint,
    /// At markers that do not cut the rows into whole intervals.
    Misfit,
}

/// The fewest bytes of rows a thread is asked in to scan.
const SCAN_BYTES: u64 = 128 << 10;

/// How much the end of one part of a scan weighs among the ends of the others,
/// the heaviest being the end of the scan whichever part ends last. A read
/// that failed is told before anything the bytes read say, and markers that
/// do not fit the rows before a hint that is wrong, which they settle.
fn weight(ended: &Result<Scan>) -> u8 {
    match ended {
        Ok(Scan::Found) => 0,
        Ok(Scan::BadHint) => 1,
        Ok(Scan::Misfit) => 2,
        Err(_) => 3,
    }
}

impl TileIndex {
    /// The index of a tile with header `info` and row hints `hints`, or `None`
    /// when the tile has no restart intervals or they do not divide its rows.
    pub(crate) fn new(info: &JpegInfo, hints: Vec<u64>) -> Option<Self> {
        let rpr = info.restarts_per_row().filter(|&n| n > 0)? as usize;
        let rows = info.mcu_rows() as usize;
        (rows > 0).then(|| TileIndex { rpr, count: rows, rows: vec![None; rows], hints, entropy: info.entropy_offset as u64, misfit: false })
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
            match self.scan(source, buf, row, stop)? {
                Scan::Found => {}
                Scan::Misfit => self.misfit = true,
                Scan::BadHint => {
                    // The rows found so far may rest on the hint, so the tile
                    // starts over without hints.
                    self.hints = Vec::new();
                    self.rows.iter_mut().for_each(|r| *r = None);
                    row = want.start;
                }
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

    /// Find rows `row..stop`, none of them known, on the threads the caller may
    /// use where the hints say where each starts, and otherwise one after
    /// another from the nearest row above that is known.
    fn scan(&mut self, source: &dyn Source, buf: &mut Vec<u8>, row: usize, stop: usize) -> Result<Scan> {
        let start = self.start_before(row);
        // The rows are lent to the scan, and come back whatever becomes of it.
        // After a scan that panicked they are all to find again, as the ones
        // found may rest on a hint that nothing checked.
        let mut rows = std::mem::take(&mut self.rows);
        let outcome = catch_unwind(AssertUnwindSafe(|| self.scan_into(source, buf, start, &mut rows, row, stop)));
        if outcome.is_err() {
            rows.iter_mut().for_each(|r| *r = None);
        }
        self.rows = rows;
        outcome.unwrap_or_else(|panic| resume_unwind(panic))
    }

    /// [`TileIndex::scan`] into `rows`, the tile's own, from `start`.
    fn scan_into(&self, source: &dyn Source, buf: &mut Vec<u8>, start: Start, rows: &mut [Option<Row>], row: usize, stop: usize) -> Result<Scan> {
        let threads = inner_parallelism();
        // Each hint is checked against the marker before it and the end of the
        // row above, whichever thread finds that.
        match (self.hints.get(row), self.hints.get(stop - 1)) {
            (Some(&from), Some(&to)) if threads > 1 && to > from => {
                let row_bytes = ((to - from) / (stop - 1 - row) as u64).max(1);
                let least = SCAN_BYTES.div_ceil(row_bytes).min((stop - row) as u64) as usize;
                let worst = Mutex::new(Ok(Scan::Found));
                for_range_into(&mut rows[row..stop], 0, 1, Grain { align: 1, least }, threads, |piece, part| {
                    let r = row + piece.start;
                    let start = if r == 0 { self.start_before(0) } else { Start { row: r, at: self.hints[r], hinted: true } };
                    let ended = with_scratch(|buf| self.scan_rows(source, buf, start, part));
                    if !matches!(ended, Ok(Scan::Found)) {
                        let mut worst = worst.lock().unwrap_or_else(|p| p.into_inner());
                        if weight(&ended) > weight(&worst) {
                            *worst = ended;
                        }
                    }
                });
                worst.into_inner().unwrap_or_else(|p| p.into_inner())
            }
            _ => {
                let first = start.row;
                self.scan_rows(source, buf, start, &mut rows[first..stop])
            }
        }
    }

    /// Scan for the rows from `start.row` on, one after another, into `rows`.
    fn scan_rows(&self, source: &dyn Source, buf: &mut Vec<u8>, start: Start, rows: &mut [Option<Row>]) -> Result<Scan> {
        let rpr = self.rpr;
        let stop = start.row + rows.len();
        // A hinted scan starts on the marker before the row, to check it.
        let from = if start.hinted {
            match start.at.checked_sub(2).filter(|&m| m >= self.entropy) {
                Some(m) => m,
                None => return Ok(Scan::BadHint),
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
                _ => return Ok(Scan::BadHint),
            }
        }
        let last = self.count - 1;
        let mut at = start.at;
        for (row, found) in (start.row..).zip(rows) {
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
                    _ if start.hinted => return Ok(Scan::BadHint),
                    _ => return Ok(Scan::Misfit),
                }
            }
            starts.truncate(rpr);
            let end = end.expect("the loop above sets it");
            if self.hints.get(row + 1).is_some_and(|&hint| hint != end) {
                return Ok(Scan::BadHint);
            }
            *found = Some(Row { starts: starts.into_boxed_slice(), end });
            at = end;
        }
        Ok(Scan::Found)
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

#[cfg(test)]
mod tests {
    use super::*;
    use petunia_core::concurrency::pin;
    use petunia_core::source::MemSource;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Entropy data of `rows` rows of `rpr` intervals of unlike lengths, and
    /// where each row starts.
    fn tile(rows: usize, rpr: usize) -> (Vec<u8>, Vec<u64>) {
        let mut state = 0x2545_F491u32;
        let (mut data, mut starts) = (vec![1, 2, 3], Vec::new());
        for i in 0..rows * rpr {
            if i % rpr == 0 {
                starts.push(data.len() as u64);
            }
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            for k in 0..200 + (state >> 20) % 3000 {
                data.push((k % 251) as u8);
                if k % 97 == 0 {
                    data.extend([0xFF, 0x00]);
                }
            }
            data.extend(if i + 1 == rows * rpr { [0xFF, 0xD9] } else { [0xFF, 0xD0 + (i % 8) as u8] });
        }
        (data, starts)
    }

    fn index(rows: usize, rpr: usize, hints: Vec<u64>) -> TileIndex {
        TileIndex { rpr, count: rows, rows: vec![None; rows], hints, entropy: 3, misfit: false }
    }

    #[test]
    fn rows_scanned_on_several_threads_are_those_scanned_on_one() {
        let (rows, rpr) = (90, 6);
        let (data, starts) = tile(rows, rpr);
        let source = MemSource::new(data);
        // The offsets of `want`, scanned after `before` on `threads` threads.
        let scan = |hints: Vec<u64>, threads: usize, before: Range<usize>, want: Range<usize>| {
            let mut index = index(rows, rpr, hints);
            pin(threads, || {
                index.span(&source, &mut Vec::new(), before).unwrap();
                index.span(&source, &mut Vec::new(), want).unwrap().map(|s| (s.starts, s.ends))
            })
        };
        let mut wrong = starts.clone();
        wrong[50] += 2;
        let short = starts[..40].to_vec();
        for want in [0..rows, 10..80, 45..46, 88..rows, 0..1] {
            for before in [0..0, 30..35, 70..90] {
                let plain = scan(Vec::new(), 1, before.clone(), want.clone());
                assert_eq!(plain.as_ref().unwrap().1.len(), want.len());
                for hints in [&starts, &wrong, &short] {
                    for threads in [1, 2, 8] {
                        assert_eq!(scan(hints.clone(), threads, before.clone(), want.clone()), plain, "{want:?} after {before:?} on {threads}");
                    }
                }
            }
        }
    }

    /// A source whose reads can be made to panic, to fail once where they
    /// meet `fails`, and to take their time where they meet `slow`.
    struct Fickle {
        data: MemSource,
        panics: AtomicBool,
        failing: AtomicBool,
        fails: Range<u64>,
        slow: Range<u64>,
    }

    impl Source for Fickle {
        fn len(&self) -> u64 {
            self.data.len()
        }

        fn range(&self, offset: u64, len: usize) -> Result<std::borrow::Cow<'_, [u8]>> {
            let meets = |part: &Range<u64>| offset < part.end && part.start < offset + len as u64;
            assert!(!self.panics.load(Ordering::Relaxed), "a read that panics");
            if meets(&self.fails) && self.failing.swap(false, Ordering::Relaxed) {
                return Err(crate::error::Error::Io(std::io::Error::other("a read that fails")));
            }
            if meets(&self.slow) {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            self.data.range(offset, len)
        }
    }

    fn fickle(data: Vec<u8>, fails: Range<u64>, slow: Range<u64>) -> Fickle {
        Fickle { data: MemSource::new(data), panics: AtomicBool::new(false), failing: AtomicBool::new(false), fails, slow }
    }

    /// A scan that panics leaves the tile as it was before any scan, so the
    /// next read finds its rows.
    #[test]
    fn a_scan_that_panicked_leaves_the_rows_to_find_again() {
        let (rows, rpr) = (90, 6);
        let (data, starts) = tile(rows, rpr);
        let plain = index(rows, rpr, Vec::new()).span(&MemSource::new(data.clone()), &mut Vec::new(), 10..80).unwrap().map(|s| (s.starts, s.ends));
        let source = fickle(data, 0..0, 0..0);
        for (threads, hints) in [(1, Vec::new()), (1, starts.clone()), (8, starts)] {
            let mut index = index(rows, rpr, hints);
            source.panics.store(true, Ordering::Relaxed);
            let scanned = catch_unwind(AssertUnwindSafe(|| pin(threads, || index.span(&source, &mut Vec::new(), 0..rows).map(|_| ()))));
            assert!(scanned.is_err(), "the scan reads, and the read panics");
            source.panics.store(false, Ordering::Relaxed);
            let found = pin(threads, || index.span(&source, &mut Vec::new(), 10..80)).unwrap().map(|s| (s.starts, s.ends));
            assert_eq!(found, plain, "on {threads}");
        }
    }

    /// A read that fails in one part of a scan fails the scan, though another
    /// part ends later at a wrong hint.
    #[test]
    fn a_read_that_fails_ends_a_scan_before_a_wrong_hint_does() {
        let (rows, rpr) = (90, 6);
        let (data, starts) = tile(rows, rpr);
        let mut wrong = starts.clone();
        wrong[50] += 2;
        // The part that scans row 49 finds the hint wrong, and takes longer
        // over it than the part whose read of row 85 fails.
        let source = fickle(data, starts[85]..starts[86], starts[49]..starts[50]);
        for threads in [1, 8] {
            source.failing.store(true, Ordering::Relaxed);
            let mut index = index(rows, rpr, wrong.clone());
            let scanned = pin(threads, || index.span(&source, &mut Vec::new(), 0..rows));
            assert!(matches!(scanned, Err(crate::error::Error::Io(_))), "on {threads}");
            // The read fails once, so the rows are there for the next scan.
            assert!(pin(threads, || index.span(&source, &mut Vec::new(), 0..rows)).unwrap().is_some());
        }
    }

    #[test]
    fn a_tile_whose_markers_do_not_fit_is_read_whole_on_any_threads() {
        let (data, starts) = tile(90, 6);
        let source = MemSource::new(data);
        for threads in [1, 8] {
            // Five intervals a row, where the markers make six.
            let mut index = index(108, 5, starts.clone());
            assert!(pin(threads, || index.span(&source, &mut Vec::new(), 0..108)).unwrap().is_some());
            let mut index = self::index(100, 6, starts.clone());
            assert!(pin(threads, || index.span(&source, &mut Vec::new(), 0..100)).unwrap().is_none(), "ten rows more than the data holds");
        }
    }
}
