// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A region-read scheduler, [`run`], over a list of [`Job`]s and a borrowed [`Canvas`].
//!
//! A reader turns a region into jobs, one per stored unit it must decode (a
//! tile, a tile plane, a subblock, a placement). [`run`] decodes the jobs on
//! the thread budget and hands each result to the reader's paste, and
//! [`run_into`] hands each job its destination rows to decode straight into.
//! The reader keeps its own geometry, decode and paste rules, so the scheduler
//! never looks inside a unit. [`run_bands`] is for work with no units, one
//! decode that can start at any of the format's row steps. It fills the
//! canvas in bands of whole steps that the pool cuts as the work goes.
//!
//! # Threads
//!
//! The budget is [`inner_parallelism`] and the worker count is the smaller of
//! the budget and the job count. The workers are the calling thread and
//! threads of the pool in `petunia_kernels`, kept from one read to the next.
//! A decode runs on its worker alone while there is a job for every worker.
//! Once fewer are left to start, a codec with threads of its own gets the
//! whole budget, and the workers with no job left help it. A codec whose
//! threads do more work between them than one alone uses them only where
//! enough would otherwise stand idle
//! ([`inner_parallelism_at_cost`](crate::concurrency::inner_parallelism_at_cost)).
//! No reader decides any of this, so every format is scheduled alike. The run is one
//! [`pool::team`], so its threads at work never pass the budget, except that a
//! run that pastes in order has one worker more than it decodes on. With one
//! worker, [`run`] is a plain loop on the calling thread that leaves the codec
//! the whole budget.
//!
//! # Paste order
//!
//! [`Paste::Disjoint`] splits the canvas into per-job rows up front and each
//! worker pastes as its decode finishes, so peak memory is the canvas plus one
//! decoded unit per worker.
//!
//! [`Paste::InOrder`] leaves the canvas as pasting in job order would, so
//! where destinations overlap the later job wins. The order of two pastes
//! changes nothing where their destinations do not meet, and even in a list
//! with overlaps most do not. So the canvas is cut into bands of rows, and a
//! unit is pasted band by band, each part as soon as no earlier unit is still
//! to be pasted under it. Workers paste into different bands at once, and a
//! unit that is slow to decode holds up only the units over it. A band takes
//! one worker at a time, and a canvas of a few tiles is one band. A worker
//! pastes all it can of a unit in one go while no other unit waits, since
//! parts are more work than the whole. The units decoding or not pasted to
//! the end are at most twice the worker count, which bounds the decoded units
//! held.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use petunia_kernels::pool::{self, Block, BlockMut, BlockRowsMut, Grain};

use crate::concurrency::{UnitThreads, inner_parallelism, pin};
use crate::error::{Error, Result};
use crate::region::LevelRect;

/// One stored unit to decode, with the rectangle it reads and the canvas rectangle it fills.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Job<U> {
    /// The format's handle for the unit, such as `(col, row)` or a subblock index.
    pub unit: U,
    /// The rectangle of the decoded unit the read needs, in the unit's own pixels.
    pub src: LevelRect,
    /// The rectangle of the canvas the job fills.
    pub dst: LevelRect,
}

impl<U> Job<U> {
    /// The job that reads the part of a unit lying under a region, or `None`
    /// when no part does.
    ///
    /// `at` is the rectangle the unit covers and `region` the rectangle being
    /// read, both in the level's pixels. The job's `src` is their overlap in
    /// the unit's own pixels, and its `dst` the same overlap in a canvas whose
    /// top-left pixel is the region's.
    ///
    /// ```
    /// use petunia_core::LevelRect;
    /// use petunia_core::schedule::Job;
    ///
    /// // A 256 px tile at (256, 0), under a read of x 200..300, y 10..20.
    /// let tile = LevelRect::new(256, 0, 512, 256);
    /// let job = Job::clipped("b", tile, LevelRect::new(200, 10, 300, 20)).unwrap();
    /// assert_eq!(job.src, LevelRect::new(0, 10, 44, 20));
    /// assert_eq!(job.dst, LevelRect::new(56, 0, 100, 10));
    /// assert!(Job::clipped("b", tile, LevelRect::new(0, 0, 256, 256)).is_none());
    /// ```
    pub fn clipped(unit: U, at: LevelRect, region: LevelRect) -> Option<Self> {
        let (x0, y0) = (at.x0.max(region.x0), at.y0.max(region.y0));
        let (x1, y1) = (at.x1.min(region.x1), at.y1.min(region.y1));
        (x1 > x0 && y1 > y0).then(|| Job {
            unit,
            src: LevelRect::new(x0 - at.x0, y0 - at.y0, x1 - at.x0, y1 - at.y0),
            dst: LevelRect::new(x0 - region.x0, y0 - region.y0, x1 - region.x0, y1 - region.y0),
        })
    }

    /// The same job `rows` further down the canvas, for a read that stacks
    /// its planes as rows and fills one plane with each list of jobs.
    #[must_use]
    pub fn lowered(mut self, rows: u32) -> Self {
        self.dst.y0 += rows;
        self.dst.y1 += rows;
        self
    }

    /// The part of the job that fills rows `rows` of the canvas, which lie
    /// within its `dst`. A `src` shorter than the destination has nothing for
    /// the rows past its end.
    fn cut(&self, rows: Range<u32>) -> Self
    where
        U: Clone,
    {
        let (src, dst) = (self.src, self.dst);
        let row = |y: u32| src.y0.saturating_add(y - dst.y0).min(src.y1);
        Job {
            unit: self.unit.clone(),
            src: LevelRect::new(src.x0, row(rows.start), src.x1, row(rows.end)),
            dst: LevelRect::new(dst.x0, rows.start, dst.x1, rows.end),
        }
    }

    /// The same job for another handle on its unit.
    pub fn map<V>(self, f: impl FnOnce(U) -> V) -> Job<V> {
        Job { unit: f(self.unit), src: self.src, dst: self.dst }
    }
}

/// One job for each cell of a grid of `tile.0` by `tile.1` pixels that
/// `region` touches, a row of cells at a time, with the cell's
/// `(column, row)` as its unit.
///
/// A cell is its whole pitch, so a cell on the level's far edge clips to the
/// region and not to the level. An empty region has no jobs.
///
/// # Panics
///
/// When a side of `tile` is zero.
pub fn grid_jobs(region: LevelRect, tile: (u32, u32)) -> impl Iterator<Item = Job<(u32, u32)>> {
    let (tw, th) = tile;
    let (cols, rows) = if region.is_empty() {
        (0..0, 0..0)
    } else {
        (region.x0 / tw..region.x1.div_ceil(tw), region.y0 / th..region.y1.div_ceil(th))
    };
    rows.flat_map(move |row| cols.clone().map(move |col| (col, row))).filter_map(move |(col, row)| {
        let at = LevelRect::new(col * tw, row * th, (col * tw).saturating_add(tw), (row * th).saturating_add(th));
        Job::clipped((col, row), at, region)
    })
}

/// How [`run`] orders pastes, chosen by whether job destinations can overlap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Paste {
    /// Destinations never overlap, so each job pastes as soon as it decodes.
    /// An overlap is an error once the canvas is split between workers.
    Disjoint,
    /// Destinations may overlap, and where they do the later job in the list
    /// wins. A job may be pasted in parts.
    InOrder,
}

/// The output of a region read, as rows of `width * bpp` bytes over a borrowed buffer.
///
/// A planar layout stacks the channel planes as rows, with plane `c` starting
/// at row `c * height`, so jobs for different planes fill disjoint rows.
pub struct Canvas<'a> {
    buf: &'a mut [u8],
    width: u32,
    height: u32,
    bpp: usize,
}

impl<'a> Canvas<'a> {
    /// A canvas of `height` rows of `width` pixels at `bpp` bytes each over `buf`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`] when `buf` is not exactly `width * height * bpp` bytes.
    pub fn new(buf: &'a mut [u8], width: u32, height: u32, bpp: usize) -> Result<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(bpp));
        if expected != Some(buf.len()) {
            return Err(Error::InvalidOperation {
                operation: "schedule",
                reason: format!(
                    "a {width}x{height} canvas at {bpp} bytes per pixel cannot use a {}-byte buffer",
                    buf.len()
                ),
            });
        }
        Ok(Canvas { buf, width, height, bpp })
    }

    fn stride(&self) -> usize {
        self.width as usize * self.bpp
    }

    fn check(&self, dst: LevelRect) -> Result<()> {
        if dst.x0 > dst.x1 || dst.y0 > dst.y1 || dst.x1 > self.width || dst.y1 > self.height {
            return Err(Error::InvalidOperation {
                operation: "schedule",
                reason: format!(
                    "job destination x={}..{} y={}..{} falls outside the {}x{} canvas",
                    dst.x0, dst.x1, dst.y0, dst.y1, self.width, self.height
                ),
            });
        }
        Ok(())
    }

    /// The rows of `dst`, which [`Canvas::check`] has accepted.
    fn rows(&mut self, dst: LevelRect) -> DstRows<'_> {
        let stride = self.stride();
        if dst.is_empty() || stride == 0 {
            return DstRows::empty();
        }
        let block = Block {
            at: dst.y0 as usize * stride + dst.x0 as usize * self.bpp,
            run: dst.width() as usize * self.bpp,
            rows: dst.height() as usize,
        };
        let bm = BlockMut::from_rect(self.buf, stride, block).expect("checked destination fits canvas");
        DstRows(DstRowsInner::Block(bm))
    }
}

enum DstRowsInner<'a> {
    Block(BlockMut<'a>),
    Slices(Vec<&'a mut [u8]>),
}

enum RowsMut<'b, 'a> {
    Block(BlockRowsMut<'b>),
    Slices(std::slice::IterMut<'b, &'a mut [u8]>),
}

impl<'b> Iterator for RowsMut<'b, '_> {
    type Item = &'b mut [u8];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            RowsMut::Block(it) => it.next(),
            RowsMut::Slices(it) => it.next().map(|row| &mut **row),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            RowsMut::Block(it) => it.size_hint(),
            RowsMut::Slices(it) => it.size_hint(),
        }
    }
}

/// One job's destination rows, split out of the canvas.
pub struct DstRows<'a>(DstRowsInner<'a>);

impl<'a> DstRows<'a> {
    fn empty() -> Self {
        DstRows(DstRowsInner::Block(BlockMut::empty()))
    }

    /// The number of rows.
    pub fn len(&self) -> usize {
        match &self.0 {
            DstRowsInner::Block(b) => b.len(),
            DstRowsInner::Slices(rows) => rows.len(),
        }
    }

    /// Whether the destination has no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The rows, top to bottom, each `dst.width() * bpp` bytes.
    pub fn rows_mut(&mut self) -> impl Iterator<Item = &mut [u8]> {
        match &mut self.0 {
            DstRowsInner::Block(b) => RowsMut::Block(b.rows_mut()),
            DstRowsInner::Slices(rows) => RowsMut::Slices(rows.iter_mut()),
        }
    }

    fn into_slices(self) -> Vec<&'a mut [u8]> {
        match self.0 {
            DstRowsInner::Block(block) => block.into_mut_slices(),
            DstRowsInner::Slices(rows) => rows,
        }
    }

    /// The rows as slices, for a decoder that writes one row at a time.
    pub fn as_mut_slices(&mut self) -> &mut [&'a mut [u8]] {
        if let DstRowsInner::Block(b) = &mut self.0 {
            let block = std::mem::replace(b, BlockMut::empty());
            self.0 = DstRowsInner::Slices(block.into_mut_slices());
        }
        match &mut self.0 {
            DstRowsInner::Slices(rows) => rows,
            DstRowsInner::Block(_) => unreachable!(),
        }
    }
}

/// Copy `src` out of a decoded unit with rows `stride` bytes apart into `dst`.
///
/// Row `i` of `src` fills the start of row `i` of `dst`. A `src` smaller than
/// the destination fills its top-left corner and leaves the rest untouched.
///
/// # Panics
///
/// When `src` reaches past the end of `unit` at the given stride.
pub fn copy_rect(unit: &[u8], stride: usize, src: LevelRect, bpp: usize, dst: &mut DstRows) {
    let (x0, y0) = (src.x0 as usize * bpp, src.y0 as usize);
    let width = src.width() as usize * bpp;
    for (i, row) in dst.rows_mut().take(src.height() as usize).enumerate() {
        let n = width.min(row.len());
        let at = (y0 + i) * stride + x0;
        row[..n].copy_from_slice(&unit[at..at + n]);
    }
}

/// Decode `jobs` and paste each into `canvas`.
///
/// `decode` is the format's decode of one unit, for which
/// [`inner_parallelism`] says how many threads it may use. `put` is the
/// format's paste of a decoded unit into the job's rows, with any crop, clamp
/// or channel swap the format needs.
///
/// With [`Paste::InOrder`] a unit may be pasted in parts, by several threads
/// at once. `put` is then called for each part, with the job cut to it. The
/// cut job's `dst` is the canvas rows of the part, its `src` the rows of the
/// unit that fill them, and its unit the same.
///
/// # Errors
///
/// [`Error::InvalidOperation`] when a destination falls outside the canvas, or
/// when [`Paste::Disjoint`] destinations overlap on a run with more than one
/// worker. Otherwise the first error `decode` returns, after which no further
/// jobs start. When several decodes fail, the error of the earliest job among
/// them is the one returned.
pub fn run<U: Clone + Sync, D: Send + Sync>(
    canvas: Canvas,
    jobs: &[Job<U>],
    paste: Paste,
    decode: impl Fn(&Job<U>) -> Result<D> + Sync,
    put: impl Fn(&Job<U>, &D, &mut DstRows) + Sync,
) -> Result<()> {
    let fill = |job: &Job<U>, rows: &mut DstRows| {
        put(job, &decode(job)?, rows);
        Ok(())
    };
    match paste {
        Paste::Disjoint => run_into(canvas, jobs, fill),
        Paste::InOrder => {
            let Some(workers) = plan(&canvas, jobs)? else {
                return serial(canvas, jobs, &fill);
            };
            let band_rows = band_rows(jobs, canvas.height, canvas.stride());
            in_order(canvas, jobs, workers, band_rows, &decode, &put)
        }
    }
}

/// Fill each job's rows of `canvas` with `fill`, for a format that decodes a
/// unit straight into its destination rather than into a buffer of its own.
///
/// `fill` writes the job's `src` into its rows as [`copy_rect`] would. The
/// destinations must not overlap, as with [`Paste::Disjoint`], and the
/// threads and errors are those of [`run`].
///
/// # Errors
///
/// As [`run`] with [`Paste::Disjoint`], with `fill` in place of `decode`.
pub fn run_into<U: Sync>(
    canvas: Canvas,
    jobs: &[Job<U>],
    fill: impl Fn(&Job<U>, &mut DstRows) -> Result<()> + Sync,
) -> Result<()> {
    match plan(&canvas, jobs)? {
        Some(workers) => disjoint(canvas, jobs, workers, &fill),
        None => serial(canvas, jobs, &fill),
    }
}

/// Fill `canvas` in bands of whole rows, for work that can be cut at every
/// `step` rows, as a JPEG with restart intervals can at every MCU row.
///
/// The steps are counted from `lead` rows above the canvas, so a canvas that
/// starts partway into a step has a short first one. A band holds at least
/// `least` steps, which is for work that costs something at every cut, as a
/// decode that reads rows beyond its band does. `fill` is called with a
/// band's rows of the canvas, top to bottom and whole steps but for the
/// canvas's two ends, and with those rows to write. The bands cover the
/// canvas between them. Where they are cut is the pool's choice and changes
/// with the thread budget, so what `fill` writes for a row must not depend on
/// the band the row came in. On one thread the canvas is one band.
///
/// The budget is [`inner_parallelism`], and each `fill` runs pinned to its
/// share of it, as a job of [`run`] does.
///
/// # Errors
///
/// The first error `fill` returns, after which no further band starts. When
/// several bands fail, the error of the topmost among them is returned.
pub fn run_bands(
    canvas: Canvas,
    lead: u32,
    step: u32,
    least: u32,
    fill: impl Fn(std::ops::Range<u32>, &mut DstRows) -> Result<()> + Sync,
) -> Result<()> {
    let Canvas { buf, width, height, bpp } = canvas;
    let stride = width as usize * bpp;
    if stride == 0 || height == 0 {
        return Ok(());
    }
    let step = step.max(1);
    let lead = lead % step;
    let least = least.max(1);
    let budget = inner_parallelism();
    let steps = (u64::from(height) + u64::from(lead)).div_ceil(u64::from(step));
    let max_bands = (steps / u64::from(least)).max(1);
    let workers = (budget as u64).min(max_bands).max(1) as usize;
    let share = (budget / workers).max(1);
    let stop = AtomicBool::new(false);
    let failed = FirstError::new();
    let grain = Grain { align: 1, least: least as usize };
    pool::for_range_into(buf, lead as usize * stride, step as usize * stride, grain, budget, |steps, part| {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        let row = |k: usize| (k as u64 * u64::from(step)).saturating_sub(u64::from(lead)).min(u64::from(height)) as u32;
        let block = Block { at: 0, run: stride, rows: part.len() / stride };
        let bm = BlockMut::from_rect(part, stride, block).expect("band slice is whole rows");
        let mut rows = DstRows(DstRowsInner::Block(bm));
        if let Err(e) = pin(share, || fill(row(steps.start)..row(steps.end), &mut rows)) {
            stop.store(true, Ordering::Relaxed);
            failed.record(steps.start, e);
        }
    });
    failed.into_result()
}

/// Check every destination against the canvas, then size the run. Returns
/// the worker count, or `None` for one worker.
fn plan<U>(canvas: &Canvas, jobs: &[Job<U>]) -> Result<Option<usize>> {
    for job in jobs {
        canvas.check(job.dst)?;
    }
    let workers = inner_parallelism().min(jobs.len());
    Ok((workers > 1).then_some(workers))
}

fn serial<U>(
    mut canvas: Canvas,
    jobs: &[Job<U>],
    fill: &(impl Fn(&Job<U>, &mut DstRows) -> Result<()> + Sync),
) -> Result<()> {
    for job in jobs {
        fill(job, &mut canvas.rows(job.dst))?;
    }
    Ok(())
}

/// The error of the earliest failed job, kept across workers.
struct FirstError(Mutex<Option<(usize, Error)>>);

impl FirstError {
    fn new() -> Self {
        FirstError(Mutex::new(None))
    }

    fn record(&self, index: usize, e: Error) {
        let mut slot = lock(&self.0);
        if slot.as_ref().is_none_or(|(at, _)| index < *at) {
            *slot = Some((index, e));
        }
    }

    fn into_result(self) -> Result<()> {
        match self.0.into_inner().unwrap_or_else(|p| p.into_inner()) {
            Some((_, e)) => Err(e),
            None => Ok(()),
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn disjoint<U: Sync>(
    canvas: Canvas,
    jobs: &[Job<U>],
    workers: usize,
    fill: &(impl Fn(&Job<U>, &mut DstRows) -> Result<()> + Sync),
) -> Result<()> {
    let Canvas { buf, width, bpp, .. } = canvas;
    let stride = width as usize * bpp;
    let blocks: Vec<Block> = jobs
        .iter()
        .map(|j| {
            if j.dst.is_empty() || stride == 0 {
                Block { at: 0, run: 0, rows: 0 }
            } else {
                Block {
                    at: j.dst.y0 as usize * stride + j.dst.x0 as usize * bpp,
                    run: j.dst.width() as usize * bpp,
                    rows: j.dst.height() as usize,
                }
            }
        })
        .collect();
    let stop = AtomicBool::new(false);
    let failed = FirstError::new();
    let budget = inner_parallelism();
    let threads = UnitThreads::new(jobs.len(), budget);
    // Claims go round the workers' even shares of the list (`strided = true`),
    // so concurrent workers touch distant pages of a fresh canvas instead of
    // faulting the same pages at once.
    let ok = pool::team(budget, || {
        pool::for_units_into_rect_blocks(buf, stride, &blocks, true, workers, |i, bm| {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            let mut rows = DstRows(DstRowsInner::Block(bm));
            if let Err(e) = threads.next().pin(|| fill(&jobs[i], &mut rows)) {
                stop.store(true, Ordering::Relaxed);
                failed.record(i, e);
            }
        })
    });
    if !ok {
        return Err(Error::InvalidOperation {
            operation: "schedule",
            reason: "disjoint job destinations overlap on canvas".into(),
        });
    }
    failed.into_result()
}

/// The canvas bytes worth a band of their own in an in-order run. A canvas of
/// less than two bands' worth is one band, which one worker at a time pastes
/// into, as the smallest units are pasted in less time than it takes a second
/// thread to come and help.
///
/// Bands of 32 to 128 KiB took the same time on an Arm laptop and on an x86
/// server, and wider ones more, since a coarse level of a mosaic is a small
/// canvas that is pasted from a great many pieces.
const BAND_BYTES: usize = 1 << 17;

/// How many rows each band of an in-order run's canvas has.
///
/// A unit is pasted in about four parts, so that units side by side, which
/// reach into the same bands, can each be pasted into a different one. No
/// unit reaches into more bands than [`Bands`] has bits.
fn band_rows<U>(jobs: &[Job<U>], height: u32, stride: usize) -> u32 {
    let filled = jobs.iter().filter(|job| !job.dst.is_empty()).map(|job| job.dst.height());
    let (count, sum, tallest) =
        filled.fold((0u64, 0u64, 0), |(count, sum, most), h| (count + 1, sum + u64::from(h), h.max(most)));
    let mean = (sum / count.max(1)) as u32;
    let bands = (u64::from(height) * stride as u64 / BAND_BYTES as u64).clamp(1, u64::from(height.max(1))) as u32;
    height.div_ceil(bands).max(mean / 4).max(tallest.div_ceil(u64::BITS - 1)).max(1)
}

/// What a worker of an in-order run does next.
enum Task<D> {
    /// Decode the job of this index.
    Decode(usize),
    /// Paste the decoded unit of a job into these bands, which are
    /// neighbours.
    Paste { job: usize, bands: Bands, unit: Arc<D> },
}

/// What a worker of an in-order run has just done.
enum Did<D> {
    Nothing,
    /// Decoded a job, whose unit is here unless there is nothing to paste.
    Decoded { job: usize, unit: Option<Arc<D>> },
    Pasted { job: usize, bands: Bands },
}

/// A set of bands that lie within 64 of each other.
#[derive(Debug, Clone, Copy)]
struct Bands {
    first: usize,
    /// A bit for each band from `first` on, the lowest for `first`.
    bits: u64,
}

impl Bands {
    const NONE: Bands = Bands { first: 0, bits: 0 };

    fn bit(self, band: usize) -> u64 {
        band.checked_sub(self.first).and_then(|k| 1u64.checked_shl(k as u32)).unwrap_or(0)
    }

    fn has(self, band: usize) -> bool {
        self.bits & self.bit(band) != 0
    }

    /// The last band of a set that has one.
    fn last(self) -> usize {
        self.first + self.bits.ilog2() as usize
    }

    fn insert(&mut self, band: usize) {
        self.bits |= self.bit(band);
    }

    fn remove(&mut self, band: usize) {
        self.bits &= !self.bit(band);
    }

    /// The bands from `band` on up to the first that is not in the set.
    fn run_from(self, band: usize) -> Self {
        let bits = self.bits >> (band - self.first);
        let run = (!bits).trailing_zeros();
        Bands { first: band, bits: u64::MAX.checked_shr(u64::BITS - run).unwrap_or(0) }
    }

    fn iter(self) -> impl Iterator<Item = usize> {
        let mut bits = self.bits;
        std::iter::from_fn(move || {
            let band = (bits != 0).then(|| self.first + bits.trailing_zeros() as usize);
            bits &= bits.wrapping_sub(1);
            band
        })
    }
}

/// The jobs of an in-order run, and how far the units under way have come.
///
/// Workers ask for their tasks one at a time and with the state locked. Jobs
/// are handed out in order, so every earlier unit that is not pasted to the
/// end is in [`State::held`]. What is under a part is looked up when its job
/// is handed out and when something under it has been pasted, and never to
/// find a task, so that workers with nothing to do cost the others no time.
struct Line<'j, U, D> {
    jobs: &'j [Job<U>],
    /// How many bands the canvas is cut into, and the rows to each.
    bands: usize,
    band_rows: u32,
    /// The most units decoding or held at once.
    window: usize,
    state: Mutex<State<D>>,
    /// Told when there may be a task for a worker that found none.
    moved: Condvar,
}

struct State<D> {
    /// The next job to decode.
    next: usize,
    /// The units that are decoding or not pasted to the end, in job order.
    held: Vec<Held<D>>,
    /// Whether a worker is pasting into each band.
    busy: Vec<bool>,
    /// Workers asleep until there is a task for them.
    asleep: usize,
    /// Whether a worker failed, and the rest are to leave.
    stopped: bool,
}

/// A unit that is decoding, or decoded and not pasted to the end.
struct Held<D> {
    job: usize,
    /// The bands it is still to be pasted into.
    todo: Bands,
    /// Those of them with no earlier unit still to be pasted under it, and
    /// not handed out.
    free: Bands,
    /// How many of them are not handed out.
    left: u32,
    /// The decoded unit, from when there is one until its last band is handed
    /// out. Whoever pastes that one has the unit then, so it is freed before
    /// its place here is given to another, and a window of them is the most
    /// there ever are.
    unit: Option<Arc<D>>,
}

impl<D> State<D> {
    /// Where the unit of `job`, which is under way, is in `held`.
    fn place_of(&self, job: usize) -> usize {
        self.held.partition_point(|h| h.job < job)
    }
}

impl<'j, U, D> Line<'j, U, D> {
    fn new(jobs: &'j [Job<U>], bands: usize, band_rows: u32, window: usize) -> Self {
        let held = Vec::with_capacity(window.min(jobs.len()));
        let state = State { next: 0, held, busy: vec![false; bands], asleep: 0, stopped: false };
        Line { jobs, bands, band_rows, window, state: Mutex::new(state), moved: Condvar::new() }
    }

    /// The bands a destination reaches into.
    fn reach(&self, dst: LevelRect) -> Bands {
        if dst.is_empty() || self.bands == 0 {
            return Bands::NONE;
        }
        let (first, last) = (dst.y0 / self.band_rows, (dst.y1 - 1) / self.band_rows);
        Bands { first: first as usize, bits: u64::MAX >> (u64::BITS - 1 - (last - first)) }
    }

    /// The bands in which the destinations of two jobs meet.
    fn meet(&self, a: usize, b: usize) -> Bands {
        let (a, b) = (self.jobs[a].dst, self.jobs[b].dst);
        let (x0, x1) = (a.x0.max(b.x0), a.x1.min(b.x1));
        let (y0, y1) = (a.y0.max(b.y0), a.y1.min(b.y1));
        if x0 < x1 && y0 < y1 { self.reach(LevelRect::new(x0, y0, x1, y1)) } else { Bands::NONE }
    }

    /// The canvas rows of `dst` that lie in `band`.
    fn rows_in(&self, dst: LevelRect, band: usize) -> Range<u32> {
        let top = band as u32 * self.band_rows;
        dst.y0.max(top)..dst.y1.min(top.saturating_add(self.band_rows))
    }

    /// The first part that can be pasted now, as the place of its unit in
    /// `state.held` and its band.
    fn ready(&self, state: &State<D>) -> Option<(usize, usize)> {
        let decoded = state.held.iter().enumerate().filter(|(_, held)| held.unit.is_some());
        decoded.flat_map(|(at, held)| held.free.iter().map(move |band| (at, band))).find(|&(_, band)| !state.busy[band])
    }

    /// The rows of `dst` in `band`, whose canvas this is.
    fn part<'c>(&self, canvas: &'c mut Canvas, dst: LevelRect, band: usize) -> DstRows<'c> {
        let (rows, top) = (self.rows_in(dst, band), band as u32 * self.band_rows);
        canvas.rows(LevelRect::new(dst.x0, rows.start - top, dst.x1, rows.end - top))
    }

    /// Whether another unit may be decoded before one is pasted to the end.
    fn has_room(&self, state: &State<D>) -> bool {
        state.next < self.jobs.len() && state.held.len() < self.window
    }

    /// Take note of what a worker `did`, and leave the state locked.
    fn note(&self, did: Did<D>) -> MutexGuard<'_, State<D>> {
        let mut state = lock(&self.state);
        let at = match did {
            Did::Nothing => return state,
            Did::Decoded { job, unit } => {
                let at = state.place_of(job);
                state.held[at].unit = unit;
                at
            }
            Did::Pasted { job, bands } => {
                let at = state.place_of(job);
                for band in bands.iter() {
                    state.busy[band] = false;
                    state.held[at].todo.remove(band);
                    self.free_over(&mut state, at, band);
                }
                at
            }
        };
        if state.held[at].todo.bits == 0 {
            state.held.remove(at);
        }
        state
    }

    /// Free the parts in `band` that waited for the unit at `at` and for no
    /// other.
    fn free_over(&self, state: &mut State<D>, at: usize, band: usize) {
        let pasted = state.held[at].job;
        for later in at + 1..state.held.len() {
            let (earlier, later) = state.held.split_at_mut(later);
            let later = &mut later[0];
            let over = |job: usize| self.meet(job, later.job).has(band);
            if later.todo.has(band)
                && !later.free.has(band)
                && over(pasted)
                && !earlier.iter().any(|held| held.todo.has(band) && over(held.job))
            {
                later.free.insert(band);
            }
        }
    }

    /// A task for a worker, which is a paste when one is ready.
    ///
    /// A unit pasted in one go takes less work than one pasted in parts. So a
    /// worker takes every band of a unit that it can, unless other units wait
    /// to be pasted. It then takes one band and leaves the rest to others.
    fn take(&self, state: &mut State<D>) -> Option<Task<D>> {
        if let Some((at, band)) = self.ready(state) {
            let others_wait = state.held.iter().enumerate().any(|(other, held)| other != at && held.unit.is_some());
            let mut bands = state.held[at].free.run_from(band);
            if others_wait {
                bands.bits = 1;
            }
            if let Some(taken) = bands.iter().find(|&band| state.busy[band]) {
                bands.bits &= bands.bit(taken) - 1;
            }
            let held = &mut state.held[at];
            for band in bands.iter() {
                state.busy[band] = true;
                held.free.remove(band);
                held.left -= 1;
            }
            let unit = if held.left == 0 { held.unit.take() } else { held.unit.clone() };
            return Some(Task::Paste { job: held.job, bands, unit: unit.expect("a ready part has its unit") });
        }
        if !self.has_room(state) {
            return None;
        }
        let job = state.next;
        state.next += 1;
        let todo = self.reach(self.jobs[job].dst);
        let mut free = todo;
        for held in &state.held {
            self.meet(held.job, job).iter().filter(|&band| held.todo.has(band)).for_each(|band| free.remove(band));
        }
        state.held.push(Held { job, todo, free, left: todo.bits.count_ones(), unit: None });
        Some(Task::Decode(job))
    }

    /// Take note of what this worker `did` and give it its next task. Sleeps
    /// while every task waits for other workers. `None` when the worker is to
    /// leave, which is so once every job is handed out and no part is ready.
    /// The workers still at a unit then paste the parts that wait for it.
    fn next(&self, did: Did<D>) -> Option<Task<D>> {
        let mut state = self.note(did);
        loop {
            if state.stopped {
                return None;
            }
            if let Some(task) = self.take(&mut state) {
                // What this worker did may have made room for more than the
                // task it takes. Whoever is woken for that looks for more in
                // turn.
                if state.asleep > 0 {
                    if state.next == self.jobs.len() {
                        self.moved.notify_all();
                    } else if self.has_room(&state) || self.ready(&state).is_some() {
                        self.moved.notify_one();
                    }
                }
                return Some(task);
            }
            if state.next == self.jobs.len() {
                return None;
            }
            state.asleep += 1;
            state = self.moved.wait(state).unwrap_or_else(|p| p.into_inner());
            state.asleep -= 1;
        }
    }

    /// Have every worker leave once it is done with its task.
    fn halt(&self) {
        lock(&self.state).stopped = true;
        self.moved.notify_all();
    }
}

/// Halts the run when a worker unwinds, so that none waits for a paste that
/// will never come.
struct HaltOnPanic<'a, 'j, U, D>(&'a Line<'j, U, D>);

impl<U, D> Drop for HaltOnPanic<'_, '_, U, D> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.halt();
        }
    }
}

/// [`run`] with [`Paste::InOrder`] on more than one worker, over a canvas cut
/// into bands of `band_rows` rows. No job's destination may reach into more
/// than 64 of them.
fn in_order<U: Clone + Sync, D: Send + Sync>(
    canvas: Canvas,
    jobs: &[Job<U>],
    workers: usize,
    band_rows: u32,
    decode: &(impl Fn(&Job<U>) -> Result<D> + Sync),
    put: &(impl Fn(&Job<U>, &D, &mut DstRows) + Sync),
) -> Result<()> {
    let stride = canvas.stride();
    let Canvas { buf, width, bpp, .. } = canvas;
    // Each band is lent to the worker that pastes into it, and `Line` gives
    // it to one at a time. A canvas without bytes has no bands.
    let bands: Vec<Mutex<Canvas>> = buf
        .chunks_mut((band_rows as usize).saturating_mul(stride).max(1))
        .map(|buf| Mutex::new(Canvas { width, height: (buf.len() / stride) as u32, bpp, buf }))
        .collect();
    let line = Line::new(jobs, bands.len(), band_rows, 2 * workers);
    let failed = FirstError::new();
    let budget = inner_parallelism();
    let threads = UnitThreads::new(jobs.len(), budget);
    let paste = |job: &Job<U>, reached: Bands, unit: &D| {
        let (dst, first) = (job.dst, reached.first);
        let rows = line.rows_in(dst, first).start..line.rows_in(dst, reached.last()).end;
        let put = |dst: &mut DstRows| {
            if (rows.start, rows.end) == (job.dst.y0, job.dst.y1) {
                put(job, unit, dst);
            } else {
                put(&job.cut(rows.clone()), unit, dst);
            }
        };
        // The worker has these bands to itself, so no lock here is waited for.
        if reached.bits == 1 {
            put(&mut line.part(&mut lock(&bands[first]), dst, first));
        } else {
            let mut held: Vec<_> = reached.iter().map(|band| (band, lock(&bands[band]))).collect();
            let parts = held.iter_mut().map(|(band, canvas)| line.part(canvas, dst, *band));
            put(&mut DstRows(DstRowsInner::Slices(parts.flat_map(DstRows::into_slices).collect())));
        }
    };
    let work = || {
        let _halt = HaltOnPanic(&line);
        let mut did = Did::Nothing;
        while let Some(task) = line.next(did) {
            did = match task {
                Task::Decode(job) => match threads.of(job).pin(|| decode(&jobs[job])) {
                    Ok(unit) => {
                        let mut unit = Some(Arc::new(unit));
                        if line.reach(jobs[job].dst).bits == 0
                            && let Some(unit) = unit.take()
                        {
                            put(&jobs[job], &unit, &mut DstRows::empty());
                        }
                        Did::Decoded { job, unit }
                    }
                    Err(e) => {
                        failed.record(job, e);
                        line.halt();
                        return;
                    }
                },
                Task::Paste { job, bands, unit } => {
                    paste(&jobs[job], bands, &unit);
                    Did::Pasted { job, bands }
                }
            };
        }
    };
    // One worker more than the decodes, since pasting a large read is a large
    // share of it.
    pool::team(budget.max(workers + 1), || pool::for_units(workers + 1, workers + 1, |_| pin(1, work)));
    failed.into_result()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    const BPP: usize = 3;

    /// A unit filled with a value derived from its job index and pixel, so a
    /// misplaced or reordered paste changes the canvas.
    fn unit_for(index: usize, w: u32, h: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(w as usize * h as usize * BPP);
        for y in 0..h {
            for x in 0..w {
                for c in 0..BPP as u32 {
                    out.push((index as u32 * 31 + y * 7 + x * 3 + c) as u8);
                }
            }
        }
        out
    }

    /// The jobs a tiled reader builds for `rect` over a `tw x th` grid.
    fn grid_jobs(rect: LevelRect, tw: u32, th: u32) -> Vec<Job<(u32, u32)>> {
        super::grid_jobs(rect, (tw, th)).collect()
    }

    /// A halt reaches a worker that is on its way to sleep. It comes once, so
    /// one that is missed would leave the worker asleep for good.
    #[test]
    fn a_halt_wakes_a_worker_that_waits_for_the_window() {
        let jobs = [Job { unit: (), src: LevelRect::new(0, 0, 1, 1), dst: LevelRect::new(0, 0, 1, 1) }; 2];
        for _ in 0..if cfg!(miri) { 30 } else { 500 } {
            let line: Line<(), ()> = Line::new(&jobs, 1, 1, 1);
            assert!(matches!(line.next(Did::Nothing), Some(Task::Decode(0))));
            std::thread::scope(|s| {
                // The only unit the window holds never finishes.
                s.spawn(|| assert!(line.next(Did::Nothing).is_none()));
                line.halt();
            });
            assert_eq!(lock(&line.state).asleep, 0);
        }
    }

    /// A worker that sleeps because the window is full is woken once there is
    /// a part for it, beside the one that the worker which made it ready takes.
    #[test]
    fn a_sleeping_worker_is_woken_for_a_part() {
        let rect = LevelRect::new(0, 0, 1, 2);
        let jobs = [Job { unit: (), src: rect, dst: rect }; 3];
        let line: Line<(), ()> = Line::new(&jobs, 2, 1, 2);
        assert!(matches!(line.next(Did::Nothing), Some(Task::Decode(0))));
        assert!(matches!(line.next(Did::Nothing), Some(Task::Decode(1))));
        // The unit over the first waits, so the first is pasted in parts.
        drop(line.note(Did::Decoded { job: 1, unit: Some(Arc::new(())) }));
        let pastes = |task: Option<Task<()>>, at: usize| {
            matches!(task, Some(Task::Paste { job: 0, bands, .. }) if (bands.first, bands.bits) == (at, 1))
        };
        let [slept, first, woken] = [const { AtomicBool::new(false) }; 3];
        std::thread::scope(|s| {
            s.spawn(|| {
                woken.store(pastes(line.next(Did::Nothing), 1), Ordering::SeqCst);
            });
            let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
            let waits = |done: &dyn Fn() -> bool| {
                while !done() && std::time::Instant::now() < until {
                    std::thread::yield_now();
                }
            };
            waits(&|| lock(&line.state).asleep == 1);
            slept.store(lock(&line.state).asleep == 1, Ordering::SeqCst);
            let mine = line.next(Did::Decoded { job: 0, unit: Some(Arc::new(())) });
            first.store(pastes(mine, 0), Ordering::SeqCst);
            waits(&|| woken.load(Ordering::SeqCst));
            line.halt();
        });
        assert_eq!([slept, first, woken].map(AtomicBool::into_inner), [true; 3]);
    }

    /// The grid's jobs tile the region exactly. Every pixel of the canvas
    /// belongs to one job, and each job reads the pixel of its cell that
    /// lies at that place in the level.
    #[test]
    fn grid_jobs_tile_the_region_once() {
        for (rect, tw, th) in [
            (LevelRect::new(0, 0, 64, 64), 16, 16),
            (LevelRect::new(5, 9, 70, 41), 16, 12),
            (LevelRect::new(31, 31, 33, 33), 32, 32),
            (LevelRect::new(100, 3, 101, 4), 7, 50),
        ] {
            let jobs = grid_jobs(rect, tw, th);
            let (w, h) = (rect.width(), rect.height());
            let mut seen = vec![0u8; (w * h) as usize];
            for job in &jobs {
                let (col, row) = job.unit;
                assert_eq!((job.src.width(), job.src.height()), (job.dst.width(), job.dst.height()));
                assert!(job.src.x1 <= tw && job.src.y1 <= th, "{job:?}");
                // The first pixel the job reads is the first it fills.
                assert_eq!(col * tw + job.src.x0, rect.x0 + job.dst.x0, "{job:?}");
                assert_eq!(row * th + job.src.y0, rect.y0 + job.dst.y0, "{job:?}");
                for y in job.dst.y0..job.dst.y1 {
                    for x in job.dst.x0..job.dst.x1 {
                        seen[(y * w + x) as usize] += 1;
                    }
                }
            }
            assert!(seen.iter().all(|&n| n == 1), "{rect:?} over {tw}x{th}");
        }
        assert_eq!(grid_jobs(LevelRect::new(4, 4, 4, 9), 8, 8), []);
        let lowered = Job::clipped(0u8, LevelRect::new(0, 0, 8, 8), LevelRect::new(2, 2, 6, 6)).unwrap().lowered(10);
        assert_eq!(lowered.dst, LevelRect::new(0, 10, 4, 14));
        assert_eq!(lowered.map(|u| u + 1).unit, 1);
    }

    fn read<U: Clone + Sync>(
        threads: usize,
        w: u32,
        h: u32,
        jobs: &[Job<U>],
        paste: Paste,
        unit_size: (u32, u32),
    ) -> Result<Vec<u8>> {
        let mut out = vec![0u8; w as usize * h as usize * BPP];
        pin(threads, || {
            run(
                Canvas::new(&mut out, w, h, BPP)?,
                jobs,
                paste,
                |job| {
                    let i = jobs.iter().position(|j| std::ptr::eq(j, job)).unwrap();
                    // Early jobs finish last, so a parallel run completes out of order.
                    std::thread::sleep(std::time::Duration::from_micros(
                        50 * (jobs.len() - i) as u64,
                    ));
                    Ok(unit_for(i, unit_size.0, unit_size.1))
                },
                |job, unit, dst| {
                    copy_rect(unit, unit_size.0 as usize * BPP, job.src, BPP, dst);
                },
            )
        })?;
        Ok(out)
    }

    #[test]
    fn a_disjoint_read_matches_across_thread_counts() {
        let rects = [
            LevelRect::new(0, 0, 100, 70),
            LevelRect::new(13, 7, 91, 66),
            LevelRect::new(31, 31, 33, 33),
            LevelRect::new(64, 32, 96, 64),
            LevelRect::new(90, 60, 100, 70),
        ];
        for rect in rects {
            let jobs = grid_jobs(rect, 32, 32);
            let one = read(1, rect.width(), rect.height(), &jobs, Paste::Disjoint, (32, 32)).unwrap();
            for threads in [2, 3, 8, 64] {
                let many =
                    read(threads, rect.width(), rect.height(), &jobs, Paste::Disjoint, (32, 32))
                        .unwrap();
                assert!(one == many, "{rect:?} differs at {threads} threads");
            }
        }
    }

    #[test]
    fn filling_rows_in_place_matches_decode_and_paste() {
        let rect = LevelRect::new(13, 7, 91, 66);
        let jobs = grid_jobs(rect, 32, 32);
        let (w, h) = (rect.width(), rect.height());
        let want = read(1, w, h, &jobs, Paste::Disjoint, (32, 32)).unwrap();
        for threads in [1, 2, 3, 8] {
            let mut out = vec![0u8; w as usize * h as usize * BPP];
            pin(threads, || {
                run_into(Canvas::new(&mut out, w, h, BPP)?, &jobs, |job, dst| {
                    let i = jobs.iter().position(|j| std::ptr::eq(j, job)).unwrap();
                    let unit = unit_for(i, 32, 32);
                    let s = job.src;
                    for (y, row) in (s.y0 as usize..).zip(dst.as_mut_slices().iter_mut()) {
                        let at = (y * 32 + s.x0 as usize) * BPP;
                        row.copy_from_slice(&unit[at..at + row.len()]);
                    }
                    Ok(())
                })
            })
            .unwrap();
            assert!(out == want, "differs at {threads} threads");
        }
    }

    #[test]
    fn in_order_pastes_let_the_later_job_win() {
        // Three 10x10 units at overlapping offsets on a 20x20 canvas.
        let jobs: Vec<Job<()>> = [(0, 0), (5, 5), (10, 0)]
            .into_iter()
            .map(|(x, y)| Job {
                unit: (),
                src: LevelRect::new(0, 0, 10, 10),
                dst: LevelRect::new(x, y, x + 10, y + 10),
            })
            .collect();
        let one = read(1, 20, 20, &jobs, Paste::InOrder, (10, 10)).unwrap();
        let px = |buf: &[u8], x: usize, y: usize| buf[(y * 20 + x) * BPP];
        // (7, 7) is covered by jobs 0 and 1; job 1 is later.
        assert_eq!(px(&one, 7, 7), unit_for(1, 10, 10)[(2 * 10 + 2) * BPP]);
        // (12, 7) is covered by jobs 1 and 2; job 2 is later.
        assert_eq!(px(&one, 12, 7), unit_for(2, 10, 10)[(7 * 10 + 2) * BPP]);
        for threads in [2, 3, 16] {
            let many = read(threads, 20, 20, &jobs, Paste::InOrder, (10, 10)).unwrap();
            assert!(one == many, "differs at {threads} threads");
        }
    }

    #[test]
    fn many_in_order_jobs_stay_ordered_under_a_small_window() {
        let jobs: Vec<Job<()>> = (0..60)
            .map(|i| {
                let x = (i % 7) as u32;
                Job { unit: (), src: LevelRect::new(0, 0, 4, 4), dst: LevelRect::new(x, 0, x + 4, 4) }
            })
            .collect();
        let one = read(1, 10, 4, &jobs, Paste::InOrder, (4, 4)).unwrap();
        let many = read(2, 10, 4, &jobs, Paste::InOrder, (4, 4)).unwrap();
        assert!(one == many);
    }

    /// Numbers drawn from a seed.
    struct Draw(u64);

    impl Draw {
        /// A number below `n`.
        fn below(&mut self, n: u32) -> u32 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) % u64::from(n)) as u32
        }

        /// A range within `0..n` that may be empty.
        fn span(&mut self, n: u32) -> (u32, u32) {
            let (a, b) = (self.below(n + 1), self.below(n + 1));
            (a.min(b), a.max(b))
        }

        /// A canvas and a list of jobs over it. They overlap, touch, lie in
        /// one another, repeat, cross the canvas either way or fill nothing,
        /// and some read fewer rows or columns than they have room for. A
        /// job's unit is its index.
        fn layout(&mut self, most: u32) -> (u32, u32, Vec<Job<usize>>) {
            let (w, h) = (1 + self.below(40), 1 + self.below(40));
            let mut jobs: Vec<Job<usize>> = Vec::new();
            for unit in 0..1 + self.below(most) as usize {
                let last = jobs.last().map_or(LevelRect::new(0, 0, w, h), |job| job.dst);
                let ((x0, x1), (y0, y1)) = (self.span(w), self.span(h));
                let dst = match self.below(9) {
                    0 => LevelRect::new(0, y0, w, y1),
                    1 => LevelRect::new(x0, 0, x1, h),
                    2 => LevelRect::new(0, 0, w, h),
                    3 => last,
                    4 => LevelRect::new(last.x1, last.y0, last.x1 + self.below(w - last.x1 + 1), last.y1),
                    5 => LevelRect::new(last.x0, last.y1, last.x1, last.y1 + self.below(h - last.y1 + 1)),
                    6 => {
                        let ((a, b), (c, d)) = (self.span(last.width()), self.span(last.height()));
                        LevelRect::new(last.x0 + a, last.y0 + c, last.x0 + b, last.y0 + d)
                    }
                    _ => LevelRect::new(x0, y0, x1, y1),
                };
                let (x, y) = (self.below(4), self.below(4));
                let short = |n: u32, by: u32| if by < 6 { n } else { n.saturating_sub(by - 5) };
                let (cols, rows) = (short(dst.width(), self.below(8)), short(dst.height(), self.below(8)));
                jobs.push(Job { unit, src: LevelRect::new(x, y, x + cols, y + rows), dst });
            }
            (w, h, jobs)
        }
    }

    /// A decoded unit that is counted for as long as it lives.
    struct Counted<'a> {
        pixels: Vec<u8>,
        alive: &'a AtomicUsize,
    }

    impl Drop for Counted<'_> {
        fn drop(&mut self) {
            self.alive.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// What `jobs` leave on a canvas when one is pasted after the other,
    /// pixel by pixel.
    fn in_turn(w: u32, h: u32, jobs: &[Job<usize>]) -> Vec<u8> {
        let mut out = vec![0u8; (w * h) as usize * BPP];
        for job in jobs {
            let (src, dst) = (job.src, job.dst);
            let unit = unit_for(job.unit, src.x1, src.y1);
            for y in 0..src.height().min(dst.height()) {
                for x in 0..src.width().min(dst.width()) {
                    let from = ((src.y0 + y) * src.x1 + src.x0 + x) as usize * BPP;
                    let to = ((dst.y0 + y) * w + dst.x0 + x) as usize * BPP;
                    out[to..to + BPP].copy_from_slice(&unit[from..from + BPP]);
                }
            }
        }
        out
    }

    /// What goes wrong at a job of [`paste_parts`].
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Fault {
        None,
        Error,
        DecodePanic,
        PastePanic,
    }

    /// How a run of [`paste_parts`] went.
    struct Went {
        /// What the run returned, or the job whose panic it raised.
        result: std::result::Result<Result<()>, usize>,
        out: Vec<u8>,
        /// The canvas rows each job was pasted into, a range for each part.
        parts: Vec<Vec<Range<u32>>>,
        /// The faults that were met, each with its job.
        met: Vec<(usize, Fault)>,
        /// The most units alive at once, and those left at the end.
        most: usize,
        left: usize,
    }

    /// Paste `jobs` in order into bands of `band_rows` rows, each decode and
    /// paste taking as long as `draw` says.
    fn paste_parts(
        draw: &mut Draw,
        (w, h): (u32, u32),
        jobs: &[Job<usize>],
        faults: &[Fault],
        threads: usize,
        band_rows: u32,
    ) -> Went {
        let waits: Vec<u32> = jobs.iter().map(|_| draw.below(4) * draw.below(8)).collect();
        let pause = |job: usize| (0..waits[job]).for_each(|_| std::thread::yield_now());
        let (alive, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let parts = Mutex::new(vec![Vec::new(); jobs.len()]);
        let met = Mutex::new(Vec::new());
        let mut out = vec![0u8; (w * h) as usize * BPP];
        let decode = |job: &Job<usize>| {
            most.fetch_max(alive.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            let unit = Counted { pixels: unit_for(job.unit, job.src.x1, job.src.y1), alive: &alive };
            pause(job.unit);
            match faults[job.unit] {
                fault @ Fault::Error => {
                    lock(&met).push((job.unit, fault));
                    Err(Error::Parse(job.unit.to_string()))
                }
                fault @ Fault::DecodePanic => {
                    lock(&met).push((job.unit, fault));
                    std::panic::resume_unwind(Box::new(job.unit))
                }
                _ => Ok(unit),
            }
        };
        let put = |job: &Job<usize>, unit: &Counted, dst: &mut DstRows| {
            pause(jobs.len() - 1 - job.unit);
            if faults[job.unit] == Fault::PastePanic {
                lock(&met).push((job.unit, Fault::PastePanic));
                std::panic::resume_unwind(Box::new(job.unit));
            }
            let whole = jobs[job.unit].dst;
            assert_eq!((job.dst.x0, job.dst.x1), (whole.x0, whole.x1));
            assert_eq!(dst.len(), if whole.is_empty() { 0 } else { job.dst.height() as usize });
            assert!(dst.rows_mut().all(|row| row.len() == whole.width() as usize * BPP));
            copy_rect(&unit.pixels, job.src.x1 as usize * BPP, job.src, BPP, dst);
            lock(&parts)[job.unit].push(job.dst.y0..job.dst.y1);
        };
        let canvas = Canvas::new(&mut out, w, h, BPP).unwrap();
        let run = || pin(threads, || in_order(canvas, jobs, threads.min(jobs.len()), band_rows, &decode, &put));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).map_err(|p| *p.downcast::<usize>().unwrap());
        let (parts, met) = (parts.into_inner().unwrap(), met.into_inner().unwrap());
        Went { result, out, parts, met, most: most.into_inner(), left: alive.into_inner() }
    }

    /// Rounds of a drawn test, and the most jobs in each.
    const ROUNDS: (u64, u32) = if cfg!(miri) { (3, 8) } else { (200, 40) };

    #[test]
    fn parts_pasted_side_by_side_match_pasting_in_turn() {
        let mut cut = 0;
        for seed in 0..ROUNDS.0 {
            let draw = &mut Draw(seed);
            let (w, h, jobs) = draw.layout(ROUNDS.1);
            let want = in_turn(w, h, &jobs);
            let faults = vec![Fault::None; jobs.len()];
            for threads in [2, 3, 8] {
                let band_rows = 1 + draw.below(h);
                let went = paste_parts(draw, (w, h), &jobs, &faults, threads, band_rows);
                let case = format!("seed {seed}, {threads} threads, bands of {band_rows}");
                went.result.unwrap().unwrap();
                assert!(went.out == want, "{case}");
                // Each job's parts are its rows cut at edges of bands.
                for (job, mut parts) in jobs.iter().zip(went.parts) {
                    parts.sort_by_key(|p| p.start);
                    let (first, last) = (parts[0].start, parts[parts.len() - 1].end);
                    assert_eq!((first, last), (job.dst.y0, job.dst.y1), "{case}, {job:?}");
                    for pair in parts.windows(2) {
                        assert!(pair[0].end == pair[1].start && pair[0].end % band_rows == 0, "{case}, {job:?}: {parts:?}");
                    }
                    cut += parts.len() - 1;
                }
                assert!(went.most <= 2 * threads.min(jobs.len()), "{} units at once, {case}", went.most);
                assert_eq!(went.left, 0, "{case}");
            }
        }
        assert!(cfg!(miri) || cut > ROUNDS.0 as usize, "{cut} cuts");
    }

    /// A part is handed out as soon as no earlier unit is still to be pasted
    /// under it and no sooner, whatever order the workers finish in. One
    /// thread stands in for all of them and looks at the pixels.
    #[test]
    fn a_part_is_handed_out_once_the_units_under_it_are_pasted() {
        for seed in 0..ROUNDS.0 {
            let draw = &mut Draw(seed + 2_000_000);
            let (w, h, jobs) = draw.layout(ROUNDS.1);
            let band_rows = 1 + draw.below(h);
            let bands_all = h.div_ceil(band_rows) as usize;
            let window = 1 + draw.below(9) as usize;
            let line: Line<usize, ()> = Line::new(&jobs, bands_all, band_rows, window);
            // Every pixel's units that are not pasted there yet, by job, and
            // what the workers are at.
            let mut under = vec![std::collections::BTreeSet::new(); (w * h) as usize];
            let cells = |job: usize, band: usize| {
                let (dst, top) = (jobs[job].dst, band as u32 * band_rows);
                (dst.y0..dst.y1)
                    .filter(move |y| (top..top + band_rows).contains(y))
                    .flat_map(move |y| (dst.x0..dst.x1).map(move |x| (y * w + x) as usize))
            };
            for job in 0..jobs.len() {
                (0..bands_all).flat_map(|band| cells(job, band)).for_each(|at| _ = under[at].insert(job));
            }
            let (mut decoded, mut at_work) = (vec![false; jobs.len()], Vec::new());
            let workers = 1 + draw.below(6) as usize;
            loop {
                while at_work.len() < workers {
                    let mut state = line.note(Did::Nothing);
                    let task = line.take(&mut state);
                    let busy = |band: usize| at_work.iter().any(|t| matches!(t, Task::Paste { bands, .. } if bands.has(band)));
                    let may_paste = |job: usize, band: usize| {
                        let mut left = cells(job, band).filter(|&at| under[at].contains(&job)).peekable();
                        decoded[job] && !busy(band) && left.peek().is_some() && left.all(|at| under[at].first() == Some(&job))
                    };
                    match &task {
                        Some(Task::Paste { job, bands, .. }) => {
                            assert!(bands.iter().all(|band| may_paste(*job, band)), "seed {seed}: {job} in {bands:?}");
                            let handed_out = |job: usize, band: usize| {
                                at_work.iter().any(|t| matches!(t, Task::Paste { job: j, bands, .. } if *j == job && bands.has(band)))
                            };
                            let waits = |job: usize, band: usize| {
                                decoded[job] && !handed_out(job, band) && cells(job, band).any(|at| under[at].contains(&job))
                            };
                            let other = (0..jobs.len()).any(|other| other != *job && (0..bands_all).any(|band| waits(other, band)));
                            // All that can be pasted at once goes to one
                            // worker, or one band of it when others wait.
                            let longer = may_paste(*job, bands.last() + 1);
                            assert!(if other { bands.iter().count() == 1 } else { !longer }, "seed {seed}: {job} in {bands:?}");
                        }
                        _ => {
                            let missed = (0..jobs.len()).flat_map(|job| (0..bands_all).map(move |band| (job, band)));
                            assert_eq!(missed.clone().find(|&(job, band)| may_paste(job, band)), None, "seed {seed}");
                        }
                    }
                    assert!(state.held.len() <= window);
                    drop(state);
                    match task {
                        Some(task) => at_work.push(task),
                        None => break,
                    }
                }
                if at_work.is_empty() {
                    break;
                }
                let did = match at_work.swap_remove(draw.below(at_work.len() as u32) as usize) {
                    Task::Decode(job) => {
                        decoded[job] = true;
                        Did::Decoded { job, unit: (!jobs[job].dst.is_empty()).then(|| Arc::new(())) }
                    }
                    Task::Paste { job, bands, .. } => {
                        bands.iter().flat_map(|band| cells(job, band)).for_each(|at| _ = under[at].remove(&job));
                        Did::Pasted { job, bands }
                    }
                };
                drop(line.note(did));
            }
            assert!(decoded.iter().all(|&d| d) && under.iter().all(|jobs| jobs.is_empty()), "seed {seed}");
            assert!(lock(&line.state).held.is_empty());
        }
    }

    /// Wherever a decode or a paste fails, the run ends, frees its units and
    /// reports the error of the first unit in the list that has one, or
    /// raises a panic.
    #[test]
    fn a_failure_anywhere_ends_a_run_that_pastes_in_parts() {
        for seed in 0..ROUNDS.0 {
            let draw = &mut Draw(seed + 1_000_000);
            let (w, h, jobs) = draw.layout(ROUNDS.1);
            // Errors alone in half of the rounds, and panics too in the rest.
            let kinds = 1 + 2 * draw.below(2);
            let mut faults: Vec<Fault> = jobs
                .iter()
                .map(|_| match (draw.below(8), draw.below(kinds)) {
                    (0, 0) => Fault::Error,
                    (0, 1) => Fault::DecodePanic,
                    (0, _) => Fault::PastePanic,
                    _ => Fault::None,
                })
                .collect();
            let at = draw.below(jobs.len() as u32) as usize;
            if faults.iter().all(|&f| f == Fault::None) {
                faults[at] = Fault::Error;
            }
            for threads in [2, 3, 8] {
                let band_rows = 1 + draw.below(h);
                let went = paste_parts(draw, (w, h), &jobs, &faults, threads, band_rows);
                let case = format!("seed {seed}, {threads} threads, bands of {band_rows}, met {:?}", went.met);
                // Units are started in order, so the first that fails is
                // reached before or beside any other that does.
                let first = faults.iter().position(|&f| f == Fault::Error);
                match went.result {
                    Err(job) => assert!(went.met.iter().any(|&(j, f)| j == job && f != Fault::Error), "{case}"),
                    Ok(Err(Error::Parse(job))) => {
                        assert!(went.met.iter().all(|&(_, f)| f == Fault::Error), "a panic is raised, {case}");
                        assert_eq!(Some(job), first.map(|job| job.to_string()), "{case}");
                    }
                    other => panic!("{other:?}, {case}"),
                }
                assert_eq!(went.left, 0, "{case}");
            }
        }
    }

    /// The first unit decodes until every unit that is not over it has been
    /// pasted. There are more of those than units may be held at once.
    #[test]
    fn a_slow_unit_holds_back_only_the_units_over_it() {
        let job = |unit: usize, x: u32, y: u32| Job {
            unit,
            src: LevelRect::new(0, 0, 4, 4),
            dst: LevelRect::new(x, y, x + 4, y + 4),
        };
        let mut jobs = vec![job(0, 0, 0), job(1, 2, 2)];
        jobs.extend((0..28).map(|k| job(2 + k, 8 + 4 * (k as u32 % 4), 4 * (k as u32 / 4))));
        let (rows, early) = (AtomicUsize::new(0), AtomicBool::new(false));
        let over = AtomicBool::new(false);
        let mut out = vec![0u8; 24 * 28 * BPP];
        let canvas = Canvas::new(&mut out, 24, 28, BPP).unwrap();
        let decode = |job: &Job<usize>| {
            let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
            while job.unit == 0 && rows.load(Ordering::SeqCst) < 28 * 4 && std::time::Instant::now() < until {
                std::thread::yield_now();
            }
            over.fetch_or(job.unit == 0 && rows.load(Ordering::SeqCst) == 28 * 4, Ordering::SeqCst);
            Ok(unit_for(job.unit, 4, 4))
        };
        let put = |job: &Job<usize>, unit: &Vec<u8>, dst: &mut DstRows| {
            if job.unit > 1 {
                rows.fetch_add(dst.len(), Ordering::SeqCst);
            } else {
                early.fetch_or(!over.load(Ordering::SeqCst), Ordering::SeqCst);
            }
            copy_rect(unit, 4 * BPP, job.src, BPP, dst);
        };
        pin(3, || in_order(canvas, &jobs, 3, 3, &decode, &put)).unwrap();
        assert!(over.into_inner(), "the other units waited for the first");
        assert!(!early.into_inner(), "the unit over the first did not wait for it");
        assert!(out == in_turn(24, 28, &jobs));
    }

    #[test]
    fn a_band_is_worth_its_bytes_and_a_unit_has_few_of_them() {
        let rows = |heights: &[u32]| -> Vec<Job<()>> {
            let rect = |h| LevelRect::new(0, 0, 1, h);
            heights.iter().map(|&h| Job { unit: (), src: rect(h), dst: rect(h) }).collect()
        };
        // Less than two bands' worth is one band, and two bands' worth is two.
        assert_eq!(band_rows(&rows(&[100; 30]), 512, 2 * BAND_BYTES / 512 - 1), 512);
        assert_eq!(band_rows(&rows(&[100; 30]), 512, 2 * BAND_BYTES / 512), 256);
        // Four parts to a unit, unless that is less than a band's worth.
        assert_eq!(band_rows(&rows(&[400; 30]), 4096, BAND_BYTES / 64), 100);
        assert_eq!(band_rows(&rows(&[100; 30]), 4096, BAND_BYTES / 64), 64);
        // One tall unit among short ones still has no more bands than bits.
        let mut mixed = rows(&[1; 1000]);
        mixed.extend(rows(&[1_000_000]));
        let band = band_rows(&mixed, 1_000_000, 1 << 20);
        assert_eq!(band, 1_000_000u32.div_ceil(63));
        for (jobs, height, stride) in [(rows(&[]), 9, 9), (rows(&[0, 0]), 9, 9), (rows(&[3]), 9, 0), (rows(&[0]), 0, 9)] {
            assert!(band_rows(&jobs, height, stride) >= 1);
        }
    }

    /// A canvas large enough to be cut into bands, through [`run`].
    #[test]
    #[cfg_attr(miri, ignore = "fills megabytes")]
    fn a_large_in_order_read_matches_across_thread_counts() {
        let (w, h) = (900, 1000);
        let jobs: Vec<Job<usize>> = (0..48)
            .map(|unit| {
                let (x, y) = (unit as u32 % 6 * 140, unit as u32 / 6 * 120 + unit as u32 % 5);
                Job { unit, src: LevelRect::new(0, 0, 150, 130), dst: LevelRect::new(x, y, x + 150, y + 130) }
            })
            .collect();
        assert!(band_rows(&jobs, h, w as usize * BPP) <= h / 2);
        let want = in_turn(w, h, &jobs);
        for threads in [1, 2, 5, 16] {
            let got = read(threads, w, h, &jobs, Paste::InOrder, (150, 130)).unwrap();
            assert!(got == want, "differs at {threads} threads");
        }
    }

    #[test]
    fn overlapping_disjoint_jobs_fail_when_split() {
        let jobs: Vec<Job<()>> = [(0, 0), (8, 8)]
            .into_iter()
            .map(|(x, y)| Job {
                unit: (),
                src: LevelRect::new(0, 0, 10, 10),
                dst: LevelRect::new(x, y, x + 10, y + 10),
            })
            .collect();
        let err = read(2, 20, 20, &jobs, Paste::Disjoint, (10, 10)).unwrap_err();
        assert!(matches!(err, Error::InvalidOperation { .. }), "{err}");
    }

    #[test]
    fn a_destination_outside_the_canvas_fails_on_every_path() {
        let jobs = [Job { unit: (), src: LevelRect::new(0, 0, 4, 4), dst: LevelRect::new(8, 0, 12, 4) }];
        for paste in [Paste::Disjoint, Paste::InOrder] {
            for threads in [1, 4] {
                let err = read(threads, 10, 4, &jobs, paste, (4, 4)).unwrap_err();
                assert!(matches!(err, Error::InvalidOperation { .. }), "{err}");
            }
        }
    }

    #[test]
    fn the_earliest_failed_job_is_reported_and_stops_the_rest() {
        let jobs = grid_jobs(LevelRect::new(0, 0, 64, 64), 8, 8);
        for paste in [Paste::Disjoint, Paste::InOrder] {
            for threads in [1, 4] {
                let started = AtomicUsize::new(0);
                let mut out = vec![0u8; 64 * 64 * BPP];
                let r = pin(threads, || {
                    run(
                        Canvas::new(&mut out, 64, 64, BPP).unwrap(),
                        &jobs,
                        paste,
                        |job| {
                            started.fetch_add(1, Ordering::Relaxed);
                            let (tx, ty) = job.unit;
                            if ty >= 2 {
                                return Err(Error::Parse(format!("unit {tx},{ty}")));
                            }
                            Ok(unit_for(0, 8, 8))
                        },
                        |job, unit, dst| copy_rect(unit, 8 * BPP, job.src, BPP, dst),
                    )
                });
                match r {
                    Err(Error::Parse(m)) if threads == 1 => assert_eq!(m, "unit 0,2"),
                    Err(Error::Parse(_)) => {}
                    other => panic!("{paste:?} at {threads} threads gave {other:?}"),
                }
                assert!(started.load(Ordering::Relaxed) < jobs.len(), "{paste:?} at {threads}");
            }
        }
    }

    /// A decode gets the whole budget once some thread has no job of its own,
    /// and one thread until then.
    #[test]
    fn decodes_get_the_whole_budget_when_threads_are_left_over() {
        let jobs = grid_jobs(LevelRect::new(0, 0, 32, 8), 8, 8);
        for paste in [Paste::Disjoint, Paste::InOrder] {
            for (threads, helped) in [(1, 0), (2, 1), (4, 3), (5, 4), (9, 4)] {
                let mut out = vec![0u8; 32 * 8 * BPP];
                let given = Mutex::new(Vec::new());
                pin(threads, || {
                    run(
                        Canvas::new(&mut out, 32, 8, BPP).unwrap(),
                        &jobs,
                        paste,
                        |_| {
                            given.lock().unwrap().push(inner_parallelism());
                            Ok(())
                        },
                        |_, _, _| {},
                    )
                })
                .unwrap();
                let mut given = given.into_inner().unwrap();
                given.sort_unstable();
                let mut want = vec![1; 4 - helped];
                want.extend(vec![threads; helped]);
                assert_eq!(given, want, "{paste:?} at {threads}");
            }
        }
    }

    /// The decodes' own calls and the run together never have more threads at
    /// work than the budget, or one more when units are pasted in order.
    #[test]
    fn nested_decodes_keep_to_the_budget() {
        let jobs = grid_jobs(LevelRect::new(0, 0, 56, 8), 8, 8);
        for (paste, extra) in [(Paste::Disjoint, 0), (Paste::InOrder, 1)] {
            for threads in [2, 3, 5, 9] {
                let (inside, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
                for _ in 0..10 {
                    let mut out = vec![0u8; 56 * 8 * BPP];
                    pin(threads, || {
                        run(
                            Canvas::new(&mut out, 56, 8, BPP).unwrap(),
                            &jobs,
                            paste,
                            |_| {
                                pool::for_units(24, inner_parallelism(), |_| {
                                    most.fetch_max(inside.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                                    std::thread::yield_now();
                                    inside.fetch_sub(1, Ordering::SeqCst);
                                });
                                Ok(())
                            },
                            |_, _, _| {},
                        )
                    })
                    .unwrap();
                }
                let most = most.load(Ordering::SeqCst);
                assert!(most <= threads + extra, "{most} at work, {paste:?} at {threads}");
            }
        }
    }

    #[test]
    fn a_single_job_keeps_the_whole_budget() {
        // One job keeps the whole budget on the calling thread.
        let one = grid_jobs(LevelRect::new(0, 0, 8, 8), 8, 8);
        let mut out = vec![0u8; 8 * 8 * BPP];
        pin(6, || {
            run(
                Canvas::new(&mut out, 8, 8, BPP).unwrap(),
                &one,
                Paste::Disjoint,
                |_| {
                    assert_eq!(inner_parallelism(), 6);
                    Ok(())
                },
                |_, _, _| {},
            )
        })
        .unwrap();
    }

    #[test]
    fn a_canvas_needs_a_buffer_of_its_exact_size() {
        let mut buf = vec![0u8; 10];
        assert!(Canvas::new(&mut buf, 2, 2, 3).is_err());
        assert!(Canvas::new(&mut buf, 5, 2, 1).is_ok());
        let mut empty: Vec<u8> = Vec::new();
        assert!(Canvas::new(&mut empty, 0, 4, 3).is_ok());
        // A zero-byte pixel gives every destination zero rows on both paths.
        let jobs = [Job { unit: (), src: LevelRect::new(0, 0, 2, 2), dst: LevelRect::new(0, 0, 2, 2) }; 2];
        for threads in [1, 2] {
            pin(threads, || {
                run(Canvas::new(&mut empty, 4, 4, 0).unwrap(), &jobs, Paste::Disjoint, |_| Ok(()), |_, _, d| {
                    assert!(d.is_empty());
                })
            })
            .unwrap();
        }
    }

    #[test]
    fn no_jobs_and_empty_destinations_are_fine() {
        let mut out = vec![7u8; 4 * 4 * BPP];
        let none: [Job<()>; 0] = [];
        run(Canvas::new(&mut out, 4, 4, BPP).unwrap(), &none, Paste::Disjoint, |_| Ok(()), |_, _, _| {})
            .unwrap();
        let empty = [
            Job { unit: (), src: LevelRect::new(0, 0, 0, 0), dst: LevelRect::new(2, 2, 2, 2) },
            Job { unit: (), src: LevelRect::new(0, 0, 0, 0), dst: LevelRect::new(2, 2, 2, 2) },
        ];
        pin(4, || {
            run(Canvas::new(&mut out, 4, 4, BPP).unwrap(), &empty, Paste::Disjoint, |_| Ok(()), |_, _, d| {
                assert!(d.is_empty());
            })
        })
        .unwrap();
        assert!(out.iter().all(|&b| b == 7));
    }

    /// A row of the canvas filled from its own number, so a row written by
    /// the wrong band or not at all changes the canvas.
    fn row_of(y: u32, row: &mut [u8]) {
        for (x, v) in row.iter_mut().enumerate() {
            *v = (y as usize * 7 + x) as u8;
        }
    }

    #[test]
    fn bands_fill_the_canvas_on_any_budget() {
        for (w, h, lead, step) in [(5, 1, 0, 1), (7, 100, 0, 8), (7, 100, 3, 8), (3, 1000, 15, 16), (4, 37, 0, 64), (4, 37, 63, 64)] {
            let mut want = vec![0u8; w as usize * h as usize * BPP];
            for (y, row) in want.chunks_exact_mut(w as usize * BPP).enumerate() {
                row_of(y as u32, row);
            }
            for (budget, least) in [(1, 1), (2, 1), (3, 1), (8, 1), (3, 4), (8, 4)] {
                let mut out = vec![0u8; want.len()];
                let bands = Mutex::new(Vec::new());
                pin(budget, || {
                    run_bands(Canvas::new(&mut out, w, h, BPP).unwrap(), lead, step, least, |rows, dst| {
                        assert_eq!(dst.len(), rows.len());
                        // A band starts and ends on a whole step, or at an
                        // end of the canvas.
                        assert!(rows.start == 0 || (rows.start + lead) % step == 0, "{rows:?}");
                        assert!(rows.end == h || (rows.end + lead) % step == 0, "{rows:?}");
                        for (y, row) in rows.clone().zip(dst.rows_mut()) {
                            row_of(y, row);
                        }
                        lock(&bands).push(rows);
                        Ok(())
                    })
                })
                .unwrap();
                assert_eq!(out, want, "{w}x{h} lead {lead} step {step} budget {budget} least {least}");
                let mut bands = bands.into_inner().unwrap();
                bands.sort_by_key(|b| b.start);
                assert!(bands.windows(2).all(|b| b[0].end == b[1].start), "{bands:?}");
                assert_eq!((bands[0].start, bands[bands.len() - 1].end), (0, h));
                // A band holds at least `least` steps, unless it is the whole
                // canvas. The first step is short by `lead` rows.
                let steps = |b: &std::ops::Range<u32>| (b.end + lead).div_ceil(step) - (b.start + lead) / step;
                assert!(bands.len() == 1 || bands.iter().all(|b| steps(b) >= least), "least {least} {bands:?}");
                if budget == 1 {
                    assert_eq!(bands.len(), 1, "one thread fills one band");
                }
            }
        }
    }

    #[test]
    fn an_empty_canvas_has_no_bands() {
        let mut none = [];
        run_bands(Canvas::new(&mut none, 0, 9, BPP).unwrap(), 0, 4, 1, |_, _| panic!("no rows")).unwrap();
        run_bands(Canvas::new(&mut none, 9, 0, BPP).unwrap(), 0, 4, 1, |_, _| panic!("no rows")).unwrap();
    }

    #[test]
    fn a_failed_band_is_the_error_and_stops_the_rest() {
        for budget in [1, 4] {
            let mut out = vec![0u8; 4 * 600 * BPP];
            let started = AtomicUsize::new(0);
            let r = pin(budget, || {
                run_bands(Canvas::new(&mut out, 4, 600, BPP).unwrap(), 0, 1, 1, |rows, _| {
                    started.fetch_add(1, Ordering::Relaxed);
                    Err(Error::Parse(format!("band at {}", rows.start)))
                })
            });
            // Every band fails, and nothing starts after the first failure
            // but the bands other threads already hold. On one thread the
            // one band is the whole canvas.
            assert!(matches!(&r, Err(Error::Parse(m)) if m.starts_with("band at ")), "{r:?}");
            assert!(budget > 1 || matches!(&r, Err(Error::Parse(m)) if m == "band at 0"), "{r:?}");
            assert!(started.load(Ordering::Relaxed) <= budget);
        }
    }
}
