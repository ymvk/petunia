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
//! decoded unit per worker. [`Paste::InOrder`] pastes in job order, by one
//! worker at a time, which pastes every unit that is ready, so where
//! destinations overlap the later job wins. Claims stay within twice the
//! worker count of the next paste, which bounds the decoded units held for
//! reordering.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};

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
    /// Destinations may overlap, so jobs paste in list order and the later job wins.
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
/// # Errors
///
/// [`Error::InvalidOperation`] when a destination falls outside the canvas, or
/// when [`Paste::Disjoint`] destinations overlap on a run with more than one
/// worker. Otherwise the first error `decode` returns, after which no further
/// jobs start. When several decodes fail, the error of the earliest job among
/// them is the one returned.
pub fn run<U: Sync, D: Send>(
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
            in_order(canvas, jobs, workers, &decode, &put)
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

/// The paste cursor workers wait on, so claims stay near the next paste.
struct Gate {
    pasted: AtomicUsize,
    waiters: AtomicUsize,
    mu: Mutex<()>,
    moved: Condvar,
    stop: AtomicBool,
}

impl Gate {
    fn new() -> Self {
        Gate {
            pasted: AtomicUsize::new(0),
            waiters: AtomicUsize::new(0),
            mu: Mutex::new(()),
            moved: Condvar::new(),
            stop: AtomicBool::new(false),
        }
    }

    fn advance(&self, next: usize) {
        self.pasted.store(next, Ordering::Release);
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.waiters.load(Ordering::Acquire) > 0 {
            let _held = lock(&self.mu);
            self.moved.notify_all();
        }
    }

    fn wait_for_window(&self, index: usize, window: usize) {
        if index < self.pasted.load(Ordering::Acquire) + window || self.stopped() {
            return;
        }
        let mut guard = lock(&self.mu);
        self.waiters.fetch_add(1, Ordering::SeqCst);
        // Pairs with the fences in `advance` and `halt`: either the loads
        // below see what those stored, or those see this waiter and wake it.
        // A halt comes once, so a waiter that missed it would sleep for good.
        std::sync::atomic::fence(Ordering::SeqCst);
        while index >= self.pasted.load(Ordering::Acquire) + window && !self.stopped() {
            guard = self.moved.wait(guard).unwrap_or_else(|p| p.into_inner());
        }
        self.waiters.fetch_sub(1, Ordering::Relaxed);
    }

    fn halt(&self) {
        self.stop.store(true, Ordering::Release);
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.waiters.load(Ordering::Acquire) > 0 {
            let _held = lock(&self.mu);
            self.moved.notify_all();
        }
    }

    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }
}

/// Halts the gate when a worker or the paster unwinds, so no thread waits on
/// a paste that will never come.
struct HaltOnPanic<'a>(&'a Gate);

impl Drop for HaltOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.halt();
        }
    }
}

/// The decoded units of an in-order run waiting for their turn, and the next
/// job to paste, stored in a fixed power-of-two ring buffer indexed by
/// `job_index & mask`.
struct Held<D> {
    units: Vec<Option<D>>,
    mask: usize,
    cursor: usize,
}

impl<D> Held<D> {
    fn new(window: usize) -> Self {
        let len = window.max(1).next_power_of_two();
        let mut units = Vec::with_capacity(len);
        units.resize_with(len, || None);
        Held { units, mask: len - 1, cursor: 0 }
    }
}

fn in_order<U: Sync, D: Send>(
    canvas: Canvas,
    jobs: &[Job<U>],
    workers: usize,
    decode: &(impl Fn(&Job<U>) -> Result<D> + Sync),
    put: &(impl Fn(&Job<U>, &D, &mut DstRows) + Sync),
) -> Result<()> {
    let window = 2 * workers;
    let gate = Gate::new();
    let held = Mutex::new(Held::new(window));
    // The canvas, which the worker pasting holds.
    let canvas = Mutex::new(canvas);
    let next = AtomicUsize::new(0);
    let failed = FirstError::new();
    let budget = inner_parallelism();
    let threads = UnitThreads::new(jobs.len(), budget);
    // Paste the units next in line for as long as this worker holds the
    // canvas. A unit handed in while another worker holds it is left to that
    // worker, which looks again once it lets go, so the hand-in never waits.
    let paste = || loop {
        let mut canvas = match canvas.try_lock() {
            Ok(canvas) => canvas,
            Err(_) => return,
        };
        loop {
            let (i, unit) = {
                let mut h = lock(&held);
                let i = h.cursor;
                let slot = i & h.mask;
                match h.units[slot].take() {
                    Some(unit) if !gate.stopped() => (i, unit),
                    _ => break,
                }
            };
            put(&jobs[i], &unit, &mut canvas.rows(jobs[i].dst));
            lock(&held).cursor = i + 1;
            gate.advance(i + 1);
        }
        drop(canvas);
        let h = lock(&held);
        let slot = h.cursor & h.mask;
        if gate.stopped() || h.units[slot].is_none() {
            return;
        }
    };
    // The job at the cursor never waits for the window, so a worker holding
    // it always finishes, and a worker that runs alone claims and pastes
    // every job in turn.
    let work = || {
        let _halt = HaltOnPanic(&gate);
        while !gate.stopped() {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(job) = jobs.get(i) else { return };
            gate.wait_for_window(i, window);
            if gate.stopped() {
                return;
            }
            match threads.of(i).pin(|| decode(job)) {
                Ok(unit) => {
                    let mut h = lock(&held);
                    let slot = i & h.mask;
                    debug_assert!(h.units[slot].is_none());
                    h.units[slot] = Some(unit);
                    drop(h);
                    paste();
                }
                Err(e) => {
                    failed.record(i, e);
                    gate.halt();
                    return;
                }
            }
        }
    };
    // One worker more than the decodes, as when the calling thread pasted
    // while the others decoded: pasting a large read is a large share of it.
    pool::team(budget.max(workers + 1), || pool::for_units(workers + 1, workers + 1, |_| pin(1, work)));
    failed.into_result()
}

#[cfg(test)]
mod tests {
    use super::*;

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
    /// one that is missed leaves the worker asleep for good. The processors
    /// this was run on never miss it, and Miri does within a few rounds when
    /// the gate's fences do not pair up.
    #[test]
    fn a_halt_wakes_a_worker_that_waits_for_the_window() {
        for _ in 0..if cfg!(miri) { 30 } else { 500 } {
            let gate = Gate::new();
            std::thread::scope(|s| {
                s.spawn(|| gate.wait_for_window(16, 16));
                gate.halt();
            });
            assert_eq!(gate.waiters.load(Ordering::Relaxed), 0);
        }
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

    fn read<U: Sync>(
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
