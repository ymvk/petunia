// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Threads kept from one call to the next, for work split across a call's
//! threads.
//!
//! A caller describes its work and the pool hands it out. [`for_units`] takes
//! work made of pieces that cannot be cut, such as tiles or compressed chunks,
//! and runs `f(i)` for every `i` in `0..n`. [`for_range`] takes work that can
//! be cut anywhere a [`Grain`] allows, such as the rows of a copy, and runs
//! `f` on pieces that cover `0..len` between them. [`for_range_into`] does
//! the same and lends each piece its own part of a buffer to fill, and
//! [`for_range_into_each`] its part of several. All of them run on up to the
//! threads the caller allows, the calling thread among them, and return once
//! every call of `f` has returned. They do what `std::thread::scope` with a
//! thread per share of the work does, without starting threads each time. A
//! read of a few milliseconds on eight threads spent a large part of its time
//! starting them, and a thread started afresh also starts with empty
//! thread-local buffers.
//!
//! No thread is given a share ahead of time. Every thread at a call, the
//! caller first, claims its next piece from one cursor when it has finished
//! the last, so a thread that comes late or runs slowly holds up nothing but
//! the piece it holds. A range is claimed in pieces that shrink as the work
//! runs out, each one the work left over twice the threads allowed, down to
//! the grain's least piece. The first pieces are large and cost little to
//! hand out, and the last are small, so the threads finish close together.
//!
//! Nor is the number of threads chosen ahead of time. The caller calls one
//! thread and starts on the work. A thread that arrives while there are still
//! pieces for others calls two more, until the call's threads are all there.
//! Work that ends before the first thread arrives has woken one thread, and
//! work that goes on has every thread it may use after a few arrivals. A thread
//! that arrives after the last piece was claimed never touches `f`, and the
//! caller does not wait for it.
//!
//! `f` may borrow from the caller, since the call does not return while any
//! thread could still be running it. A panic in `f` is caught where it
//! happens and raised again in the caller once every other piece has
//! finished. The calling thread always takes pieces itself, so the work is
//! done even when every pool thread is busy, as when `f` splits work of its
//! own in turn, or in a child process forked without the pool's threads.
//!
//! A thread that was called keeps looking for work a while before it sleeps,
//! whether it found a piece left or not, and so does a caller waiting for its
//! last pieces. A walk makes one read
//! after another, each split across the threads, and a thread woken from
//! sleep on a server processor took longer to start than the share of a small
//! read it came for. Both look for a millisecond, yielding the processor
//! between short bursts of looking. Looking only for as long as work last
//! took to come, from a twentieth of a millisecond up, cost reads made one by
//! one a fifth of their time, since they slept through every gap. A thread
//! called to a short job often arrives after its last piece was claimed. One
//! that then slept at once was woken again for the next job and was late
//! again, and a walk of short jobs on eight threads took 1.04 to 1.16 times
//! as long.

#![allow(unsafe_code)]

use std::any::Any;
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ops::Range;
use std::panic::{self, AssertUnwindSafe};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// The most threads the pool keeps.
const MAX_THREADS: usize = 256;

/// How long a pool thread that ran a piece keeps looking for work before it
/// sleeps, and a caller for the end of its last pieces.
const LINGER: Duration = Duration::from_millis(1);

/// Isolates a hot atomic on its own 128-byte cache line across both Apple
/// Silicon (128 B lines) and x86_64 (64 B lines plus adjacent-line prefetcher).
#[repr(align(128))]
struct CachePadded<T>(T);

/// Per-worker entry point for a [`Job`]. Returns the size of its last claimed
/// piece so [`Job::work`] calls `finish` only after all borrows of `ctx` end.
type DriveFn = fn(*const (), &Job, Range<usize>) -> usize;

/// Where work that can be cut may be cut, in the units its length is counted
/// in.
///
/// ```
/// use petunia_kernels::pool::Grain;
///
/// // Rows that decode sixteen at a time, in pieces of at least thirty-two.
/// let grain = Grain { align: 16, least: 32 };
/// assert_eq!(Grain::ONE, Grain { align: 1, least: 1 });
/// # let _ = grain;
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grain {
    /// A piece starts on a multiple of this, and ends on one or at the end of
    /// the work. Zero counts as one.
    pub align: usize,
    /// The least a piece holds, taken up to a multiple of `align`. Work
    /// shorter than this is one piece.
    pub least: usize,
}

impl Grain {
    /// A cut anywhere, and pieces as small as one.
    pub const ONE: Grain = Grain { align: 1, least: 1 };
}

/// One call's work, the pieces of `0..len`.
struct Job {
    /// Erased pointer to the caller's `Sync` closure/context. Dereferenced
    /// inside `drive` only by a thread that has claimed a piece and not yet
    /// taken that piece's length from `left`. Once every piece is claimed the
    /// pointer is never followed again, and may dangle.
    ctx: *const (),
    drive: DriveFn,
    len: usize,
    /// A piece ends on a multiple of this or at `len`. At least one.
    align: usize,
    /// The least a piece holds, a multiple of `align` below `len`.
    least: usize,
    /// For a range, twice the threads the call allows; a claim takes the
    /// work left over this. Zero for units, which are claimed one at a time.
    shares: usize,
    /// Where the next piece starts. A range's stops at `len`. Units' passes
    /// `len` by one each time a thread finds no unit left, which a pool
    /// thread does once for its seat and the caller at most twice. A job has
    /// at most `MAX_THREADS` seats, so it cannot wrap (see [`for_units`]).
    next: CachePadded<AtomicUsize>,
    /// The work not yet finished, which is the lengths of the pieces not yet
    /// claimed and of those claimed and still running.
    left: CachePadded<AtomicUsize>,
    /// Pool threads that may still join, besides the caller. Written only
    /// with the queue locked.
    seats: CachePadded<AtomicUsize>,
    /// True while this job sits in `QUEUE.jobs`. Lets `EndOnDrop` skip locking
    /// the global queue once `Queue::seat` has already popped the job.
    queued: AtomicBool,
    /// Set by the caller before blocking on `finished`, so the finishing worker
    /// skips locking `done` when the caller is still running or lingering.
    waiter_sleeping: AtomicBool,
    /// Set when any piece panics, so `run` skips locking `panic` on the common
    /// non-panicking exit.
    panicked: AtomicBool,
    /// The first panic a call raised.
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    /// Set when `left` reaches zero and a waiter is sleeping.
    done: Mutex<bool>,
    finished: Condvar,
}

// SAFETY: `ctx` points at a `Sync` value whose pointer is only followed while
// it is alive, as `Job::ctx` sets out. Every other field is `Send` and `Sync`.
unsafe impl Send for Job {}
// SAFETY: as above.
unsafe impl Sync for Job {}

impl Job {
    /// A job for the pieces of `0..len` that `seats` pool threads may join.
    /// `align` is at least one, `least` a multiple of it below `len`, and
    /// `shares` as [`Job::shares`] sets out.
    ///
    /// # Safety
    ///
    /// `ctx` must remain valid for shared reads by `drive` until `left`
    /// reaches zero. A job whose pieces have all finished may outlive `ctx`.
    unsafe fn new(
        len: usize,
        align: usize,
        least: usize,
        shares: usize,
        seats: usize,
        ctx: *const (),
        drive: DriveFn,
    ) -> Arc<Job> {
        Arc::new(Job {
            ctx,
            drive,
            len,
            align,
            least,
            shares,
            next: CachePadded(AtomicUsize::new(0)),
            left: CachePadded(AtomicUsize::new(len)),
            seats: CachePadded(AtomicUsize::new(seats)),
            queued: AtomicBool::new(false),
            waiter_sleeping: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            panic: Mutex::new(None),
            done: Mutex::new(false),
            finished: Condvar::new(),
        })
    }

    /// The work no thread has claimed yet.
    fn unclaimed(&self) -> usize {
        self.len.saturating_sub(self.next.0.load(Ordering::Relaxed))
    }

    /// The length of the piece a claim takes when `rest` is unclaimed, which
    /// is not zero. A range's piece is the work left over twice the threads,
    /// taken up to the alignment and to the least piece. What would be left
    /// after it, when less than the least piece, goes with it.
    fn piece(&self, rest: usize) -> usize {
        if self.shares == 0 {
            return 1;
        }
        let take = (rest / self.shares).div_ceil(self.align).saturating_mul(self.align).max(self.least);
        if take >= rest || rest - take < self.least { rest } else { take }
    }

    /// Whether a thread that came now would find a piece after `ahead` other
    /// threads had each claimed one.
    #[cfg(test)]
    fn has_piece_after(&self, ahead: usize) -> bool {
        let mut rest = self.unclaimed();
        for _ in 0..ahead {
            if rest == 0 {
                return false;
            }
            rest -= self.piece(rest);
        }
        rest > 0
    }

    /// How many further threads (at most `limit`) would find a piece after
    /// `ahead` threads (0 or 1) have each claimed one.
    fn pieces_available(&self, ahead: usize, limit: usize) -> usize {
        if limit == 0 {
            return 0;
        }
        let mut rest = self.unclaimed();
        if self.shares == 0 {
            return rest.saturating_sub(ahead).min(limit);
        }
        if ahead > 0 && rest > 0 {
            rest -= self.piece(rest);
        }
        let mut count = 0;
        while count < limit && rest > 0 {
            rest -= self.piece(rest);
            count += 1;
        }
        count
    }

    /// Claim the next piece, or `None` when every piece is claimed. No two
    /// claims overlap, and between them the claims cover `0..len`.
    fn claim(&self) -> Option<Range<usize>> {
        if self.shares == 0 {
            let i = self.next.0.fetch_add(1, Ordering::Relaxed);
            return (i < self.len).then(|| i..i + 1);
        }
        let mut at = self.next.0.load(Ordering::Relaxed);
        loop {
            if at >= self.len {
                return None;
            }
            let end = at + self.piece(self.len - at);
            match self.next.0.compare_exchange_weak(at, end, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return Some(at..end),
                Err(now) => at = now,
            }
        }
    }

    /// Record the first panic raised by any piece of this job.
    fn record_panic(&self, p: Box<dyn Any + Send>) {
        let mut first = self.panic.lock().unwrap_or_else(PoisonError::into_inner);
        if first.is_none() {
            *first = Some(p);
            self.panicked.store(true, Ordering::Release);
        } else {
            drop(first);
            // A later payload is dropped here, and one whose drop panics is
            // let go, so the piece is still counted below.
            if let Err(again) = panic::catch_unwind(AssertUnwindSafe(|| drop(p))) {
                std::mem::forget(again);
            }
        }
    }

    /// Run pieces until none is left to claim, and say whether this thread
    /// ran any.
    fn work(&self) -> bool {
        let Some(first) = self.claim() else {
            return false;
        };
        // `drive` returns the length of its last claimed piece while still
        // holding that count in `left`, so all borrows of `ctx` end before
        // `self.finish(last_size)` can allow the caller to return.
        let last_size = (self.drive)(self.ctx, self, first);
        self.finish(last_size);
        true
    }

    /// Take a piece's length from `left` now that no thread is running it,
    /// and tell the caller when it was the last.
    fn finish(&self, size: usize) {
        // Release this piece's writes; the last piece also acquires the
        // others', through the chain of read-modify-writes.
        if self.left.0.fetch_sub(size, Ordering::AcqRel) == size {
            // Pair with `waiter_sleeping.store(true, SeqCst)` in `wait` so no
            // wakeup can be lost when skipping the `done` mutex on the fast path.
            std::sync::atomic::fence(Ordering::SeqCst);
            if self.waiter_sleeping.load(Ordering::Acquire) {
                *self.done.lock().unwrap_or_else(PoisonError::into_inner) = true;
                self.finished.notify_all();
            }
        }
    }

    fn wait(&self) {
        // Acquire pairs with the pieces' subtractions from `left`, so a zero
        // seen here makes every piece's writes visible, as `done` does below.
        if linger(|| self.left.0.load(Ordering::Acquire) == 0) {
            return;
        }
        let mut done = self.done.lock().unwrap_or_else(PoisonError::into_inner);
        self.waiter_sleeping.store(true, Ordering::SeqCst);
        // Sequentially consistent, as the store above and the fence in
        // `finish` are: either this load sees the last piece's subtraction,
        // or that piece sees the flag and sets `done`.
        while !*done && self.left.0.load(Ordering::SeqCst) != 0 {
            done = self.finished.wait(done).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Look at `ready` until it holds or `deadline` has passed, and say which.
/// Between short bursts of looking the thread yields, so on a machine with
/// more threads ready to run than cores, one that has work gets the core.
fn linger_until(deadline: Instant, ready: impl Fn() -> bool) -> bool {
    loop {
        for _ in 0..64 {
            if ready() {
                return true;
            }
            std::hint::spin_loop();
        }
        if Instant::now() >= deadline {
            return ready();
        }
        std::thread::yield_now();
    }
}

/// Look at `ready` until it holds or [`LINGER`] has passed, and say which.
fn linger(ready: impl Fn() -> bool) -> bool {
    linger_until(Instant::now() + LINGER, ready)
}

/// Ends the job when dropped, so the caller's borrow cannot end while a call
/// may still run, however the call that made the job is left. It is made
/// before the job is put on the queue. Pieces nobody has claimed are claimed
/// here and not run, which only happens when the caller is unwinding, since
/// otherwise it has worked the job until none was left. The pieces other
/// threads hold are then waited for, and the job is taken off the queue.
struct EndOnDrop<'j>(&'j Arc<Job>);

impl Drop for EndOnDrop<'_> {
    fn drop(&mut self) {
        let job = self.0;
        while let Some(piece) = job.claim() {
            job.finish(piece.len());
        }
        job.wait();
        // Any seat still open goes with the job. Skip the global queue lock
        // when `Queue::seat` has already popped it.
        if job.queued.load(Ordering::Acquire) {
            let mut q = queue();
            if job.queued.swap(false, Ordering::Relaxed) {
                q.jobs.retain(|j| !Arc::ptr_eq(j, job));
                q.counted();
            }
        }
    }
}

/// Jobs waiting for pool threads, and what the pool's threads are doing.
///
/// Threads are called one at a time, and each call is met by one thread
/// coming to look at the queue. The counts below keep the two even. Whenever
/// a job is pushed or a seat is taken, threads are called until one is on its
/// way for every job that has a piece for another thread, so two jobs pushed
/// together do not both count on the same idle thread.
struct Queue {
    jobs: VecDeque<Arc<Job>>,
    threads: usize,
    /// Threads asleep that no call has been sent to.
    sleeping: usize,
    /// Calls sent to sleeping threads that none has woken to take yet.
    wakes: usize,
    /// Threads looking for work before they sleep.
    lingering: usize,
    /// How many of the lingering threads a call already counts on.
    expected: usize,
    /// Threads started that have not locked the queue for their first look.
    starting: usize,
}

/// How an arriving thread calls others. The first number is how many threads
/// it counts on per job, and the second the most it calls. It counts on a
/// thread for every seat that would find a piece and calls two, so the
/// threads at a job double with each arrival and a job that lasts has all of
/// its threads after a few. Calling one, each thread calling the next, had
/// the eighth thread of a short read arrive seven wakes late, and reads of
/// eight units on eight threads took 1.1 to 1.2 times as long.
const ARRIVAL: (usize, usize) = (usize::MAX, 2);

/// What became of a call for one more thread.
enum Called {
    /// A thread is on its way without a wake.
    Coming,
    /// A sleeper is to be woken once the queue is unlocked.
    Wake,
    /// No thread could be called.
    Nobody,
}

impl Queue {
    /// A seat at the job at the front of the queue, dropping jobs with no
    /// seat or piece left.
    fn seat(&mut self) -> Option<Arc<Job>> {
        while let Some(job) = self.jobs.front().cloned() {
            let seats = job.seats.0.load(Ordering::Relaxed);
            let spent = job.unclaimed() == 0;
            if seats <= 1 || spent {
                self.jobs.pop_front();
                self.counted();
                job.queued.store(false, Ordering::Release);
            }
            if seats == 0 || spent {
                continue;
            }
            job.seats.0.store(seats - 1, Ordering::Relaxed);
            return Some(job);
        }
        None
    }

    /// Whether fewer threads are on their way than the queued jobs have use
    /// for. A job has use for a thread for each seat it has open that would
    /// find a piece, up to `per_job` of them. `seated` is the job the asking
    /// thread just took a seat at, where the pieces must be beyond the one
    /// that thread is about to claim.
    fn short_of_threads(&self, seated: Option<&Arc<Job>>, per_job: usize) -> bool {
        let coming = self.wakes + self.expected + self.starting;
        let mut wanted = 0;
        for job in &self.jobs {
            let ahead = usize::from(seated.is_some_and(|s| Arc::ptr_eq(s, job)));
            let cap = per_job.min(job.seats.0.load(Ordering::Relaxed));
            let need = (coming + 1 - wanted).min(cap);
            wanted += job.pieces_available(ahead, need);
            if wanted > coming {
                return true;
            }
        }
        false
    }

    /// Call threads, at most `most` of them, until as many are on their way
    /// as the queued jobs have use for at `per_job` a job, and give the
    /// number of sleepers to wake for it once the queue is unlocked.
    fn call_threads(&mut self, seated: Option<&Arc<Job>>, (per_job, most): (usize, usize)) -> usize {
        let (mut calls, mut wakes) = (0, 0);
        while calls < most && self.short_of_threads(seated, per_job) {
            calls += 1;
            match self.call() {
                Called::Coming => {}
                Called::Wake => wakes += 1,
                Called::Nobody => break,
            }
        }
        wakes
    }

    /// Have one more thread come and look at the queue. A lingering thread
    /// that no call counts on yet comes by itself. Failing that a sleeper is
    /// woken, and failing that a thread is started, since every thread there
    /// is has work, as when the work is itself a piece of a call that fills
    /// the pool.
    fn call(&mut self) -> Called {
        if self.lingering > self.expected {
            self.expected += 1;
            return Called::Coming;
        }
        if self.sleeping > 0 {
            self.sleeping -= 1;
            self.wakes += 1;
            tally::wake();
            return Called::Wake;
        }
        if self.threads < MAX_THREADS {
            let slot = self.threads;
            // A start that panics is a start that failed, so no panic leaves
            // here with the queue locked.
            let spawned = panic::catch_unwind(|| {
                std::thread::Builder::new().name(format!("petunia-pool-{slot}")).spawn(move || serve(slot)).is_ok()
            });
            if matches!(spawned, Ok(true)) {
                self.threads += 1;
                self.starting += 1;
                tally::start();
                return Called::Coming;
            }
        }
        // The threads already at the job do the work.
        Called::Nobody
    }

    /// Publish the queue's length for threads looking for work without the lock.
    fn counted(&self) {
        QUEUED.store(self.jobs.len(), Ordering::Relaxed);
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue {
    jobs: VecDeque::new(),
    threads: 0,
    sleeping: 0,
    wakes: 0,
    lingering: 0,
    expected: 0,
    starting: 0,
});
static READY: Condvar = Condvar::new();
/// The queue's length as of its last change, read by lingering threads.
static QUEUED: AtomicUsize = AtomicUsize::new(0);

fn queue() -> MutexGuard<'static, Queue> {
    QUEUE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A pool thread's life. It takes a seat at the job at the front of the
/// queue, calls more threads when jobs have pieces for them, works the
/// job, and looks for the next. When it finds none it lingers before it
/// sleeps if it ran a piece or was called since it last lingered, and sleeps
/// at once if not.
fn serve(slot: usize) {
    tally::enter(slot);
    let mut started = false;
    // A thread starts because a job called it, as a woken thread does.
    let mut called = true;
    let mut worked = false;
    let mut deadline: Option<Instant> = None;
    loop {
        let (job, wakes) = {
            let mut q = queue();
            if !started {
                started = true;
                q.starting -= 1;
            }
            let job = loop {
                if let Some(job) = q.seat() {
                    deadline = None;
                    break job;
                }
                // A thread that ran a piece, or was called and found none
                // left, looks for work before it sleeps. If a small job wakes
                // a lingering thread early and leaves no seat, keep the rest
                // of its linger budget instead of sleeping immediately.
                if worked || called {
                    if !worked {
                        tally::came_for_nothing();
                    }
                    worked = false;
                    called = false;
                    deadline = Some(Instant::now() + LINGER);
                }
                if let Some(until) = deadline {
                    if Instant::now() < until {
                        q.lingering += 1;
                        drop(q);
                        let saw_work = linger_until(until, || QUEUED.load(Ordering::Relaxed) > 0);
                        q = queue();
                        // This thread now looks at the queue, which is what a
                        // call that counted on a lingering thread waits for.
                        q.lingering -= 1;
                        q.expected = q.expected.saturating_sub(1);
                        if !saw_work {
                            deadline = None;
                        }
                        continue;
                    }
                    deadline = None;
                }
                // A job pushed after this look finds this thread counted as
                // sleeping and wakes it. A wake is taken once, so a thread
                // woken with no call to take sleeps on.
                q.sleeping += 1;
                loop {
                    q = READY.wait(q).unwrap_or_else(PoisonError::into_inner);
                    if q.wakes > 0 {
                        break;
                    }
                }
                q.wakes -= 1;
                called = true;
            };
            let wakes = q.call_threads(Some(&job), ARRIVAL);
            (job, wakes)
        };
        for _ in 0..wakes {
            READY.notify_one();
        }
        worked = job.work();
        called &= !worked;
    }
}

/// Run `f(i)` for every `i` in `0..n` on up to `budget` threads, the calling
/// one among them, and return once every call has returned. Each `i` is one
/// unit of work that cannot be cut. Calls run in no particular order, and
/// each `i` once.
///
/// # Panics
///
/// When a call of `f` panics, with the first such payload, once no call is
/// running. Split across threads, every other piece still runs first. On one
/// thread the calls run in order and the panic ends them.
///
/// ```
/// use std::sync::atomic::{AtomicU64, Ordering};
///
/// let squares: Vec<AtomicU64> = (0..100).map(|_| AtomicU64::new(0)).collect();
/// petunia_kernels::pool::for_units(100, 4, |i| squares[i].store((i * i) as u64, Ordering::Relaxed));
/// assert_eq!(squares[9].load(Ordering::Relaxed), 81);
/// ```
pub fn for_units(n: usize, budget: usize, f: impl Fn(usize) + Sync) {
    let helpers = budget.min(n).saturating_sub(1).min(MAX_THREADS);
    // The claim cursor passes `n` by one for each seat and by two for the
    // caller at most (see `Job::next`), so a count that close to the largest
    // there is runs on the calling thread.
    if helpers == 0 || n > usize::MAX - MAX_THREADS - 2 {
        (0..n).for_each(f);
        return;
    }
    run(n, 1, 1, 0, helpers, &|piece: Range<usize>| f(piece.start));
}

/// [`for_units`] for work that keeps something between units, such as a
/// decoder's buffers. `f(state, i)` runs for every `i` with a state no other
/// call holds at the time. A state is made by `init` when a call finds none
/// free, so there are never more of them than threads at the call, and each
/// goes from unit to unit. The states come back once every call has
/// returned, for whatever the units left in them.
///
/// # Panics
///
/// When a call of `f` or of `init` panics, as [`for_units`] does. The state a
/// panicking call held is dropped.
///
/// ```
/// // Each thread sums into a count of its own, and the counts are added up.
/// let sums = petunia_kernels::pool::for_units_with(1000, 4, || 0u64, |sum, i| *sum += i as u64);
/// assert!(sums.len() <= 4);
/// assert_eq!(sums.iter().sum::<u64>(), 499_500);
/// ```
pub fn for_units_with<S: Send, Init: Fn() -> S + Sync, F: Fn(&mut S, usize) + Sync>(
    n: usize,
    budget: usize,
    init: Init,
    f: F,
) -> Vec<S> {
    let helpers = budget.min(n).saturating_sub(1).min(MAX_THREADS);
    if helpers == 0 || n > usize::MAX - MAX_THREADS - 2 {
        if n == 0 {
            return Vec::new();
        }
        let mut state = init();
        for i in 0..n {
            f(&mut state, i);
        }
        return vec![state];
    }
    struct WithCtx<'a, S, Init, F> {
        init: &'a Init,
        f: &'a F,
        collected: Mutex<Vec<S>>,
    }

    fn drive_with<S: Send, Init: Fn() -> S + Sync, F: Fn(&mut S, usize) + Sync>(
        ctx: *const (),
        job: &Job,
        first: Range<usize>,
    ) -> usize {
        // SAFETY: `ctx` points to a live `WithCtx<S, Init, F>` while `left > 0`.
        let shared = unsafe { &*ctx.cast::<WithCtx<'_, S, Init, F>>() };
        let mut state: Option<S> = None;
        let mut piece = first;
        loop {
            let claimed = tally::claim();
            let size = piece.len();
            let i = piece.start;
            let res = panic::catch_unwind(AssertUnwindSafe(|| {
                let mut s = match state.take() {
                    Some(s) => s,
                    None => (shared.init)(),
                };
                (shared.f)(&mut s, i);
                s
            }));
            match res {
                Ok(s) => state = Some(s),
                Err(p) => job.record_panic(p),
            }
            tally::piece_done(claimed);
            match job.claim() {
                Some(next) => {
                    job.finish(size);
                    piece = next;
                }
                None => {
                    if let Some(s) = state {
                        shared.collected.lock().unwrap_or_else(PoisonError::into_inner).push(s);
                    }
                    return size;
                }
            }
        }
    }

    let ctx = WithCtx { init: &init, f: &f, collected: Mutex::new(Vec::with_capacity(helpers + 1)) };
    run_driver(
        n,
        1,
        1,
        0,
        helpers,
        (&raw const ctx).cast(),
        drive_with::<S, Init, F>,
    );
    ctx.collected.into_inner().unwrap_or_else(PoisonError::into_inner)
}

/// [`for_units`] for units that give a value. It runs `f(i)` for every `i` in
/// `0..n` and returns the values in the units' order.
///
/// # Panics
///
/// As [`for_units`].
///
/// ```
/// use petunia_kernels::pool::map_units;
///
/// assert_eq!(map_units(5, 3, |i| i * i), [0, 1, 4, 9, 16]);
/// ```
pub fn map_units<T: Send>(n: usize, budget: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    if budget <= 1 || n <= 1 {
        return (0..n).map(f).collect();
    }
    let mut buf: Vec<MaybeUninit<T>> = (0..n).map(|_| MaybeUninit::uninit()).collect();
    let written: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(false)).collect();
    struct Cleanup<'a, T> {
        buf: *mut MaybeUninit<T>,
        written: &'a [AtomicBool],
        disarmed: bool,
    }
    impl<T> Drop for Cleanup<'_, T> {
        fn drop(&mut self) {
            if self.disarmed {
                return;
            }
            for (i, flag) in self.written.iter().enumerate() {
                if flag.load(Ordering::Acquire) {
                    // SAFETY: `flag` is set only after `buf.add(i)` is written,
                    // and `for_units` waits for all workers before unwinding.
                    unsafe { (*self.buf.add(i)).assume_init_drop() };
                }
            }
        }
    }
    struct Ptr<T>(*mut MaybeUninit<T>);
    // SAFETY: each index in `0..n` is written once by a single thread.
    unsafe impl<T: Send> Sync for Ptr<T> {}

    let raw = buf.as_mut_ptr();
    let mut guard = Cleanup { buf: raw, written: &written, disarmed: false };
    let ptr = Ptr(raw);
    for_units(n, budget, |i| {
        let ptr = &ptr;
        let value = f(i);
        // SAFETY: `i < n` and `for_units` runs each `i` once.
        unsafe { (*ptr.0.add(i)).write(value) };
        written[i].store(true, Ordering::Release);
    });
    guard.disarmed = true;
    drop(guard);
    let len = buf.len();
    let cap = buf.capacity();
    let ptr = buf.as_mut_ptr().cast::<T>();
    std::mem::forget(buf);
    // SAFETY: `for_units` completed without panic, so all `n` slots were
    // initialized once. `MaybeUninit<T>` has the same layout as `T`.
    unsafe { Vec::from_raw_parts(ptr, len, cap) }
}

/// [`for_units`] for units that can fail. Once a unit has failed, no unit
/// after it is run, and every unit before it still is, so the error returned
/// is that of the first unit that fails in the units' order, as it is on one
/// thread.
///
/// # Errors
///
/// The error of the lowest-numbered unit that fails.
///
/// # Panics
///
/// As [`for_units`].
///
/// ```
/// use petunia_kernels::pool::try_for_units;
///
/// let odd = |i: usize| if i % 2 == 1 { Err(i) } else { Ok(()) };
/// assert_eq!(try_for_units(1, 4, odd), Ok(()));
/// assert_eq!(try_for_units(2, 1, odd), Err(1));
/// ```
pub fn try_for_units<E: Send>(n: usize, budget: usize, f: impl Fn(usize) -> Result<(), E> + Sync) -> Result<(), E> {
    let failed: Mutex<Option<(usize, E)>> = Mutex::new(None);
    // The lowest unit that has failed. Units are claimed in order, so every
    // unit below it is already claimed, and those still run.
    let lowest = AtomicUsize::new(usize::MAX);
    for_units(n, budget, |i| {
        if i > lowest.load(Ordering::Relaxed) {
            return;
        }
        if let Err(e) = f(i) {
            lowest.fetch_min(i, Ordering::Relaxed);
            let mut first = failed.lock().unwrap_or_else(PoisonError::into_inner);
            if first.as_ref().is_none_or(|&(at, _)| i < at) {
                *first = Some((i, e));
            }
        }
    });
    match failed.into_inner().unwrap_or_else(PoisonError::into_inner) {
        Some((_, e)) => Err(e),
        None => Ok(()),
    }
}

/// Run `f` on pieces of `0..len` on up to `budget` threads, the calling one
/// among them, and return once every call has returned. The pieces cover
/// `0..len` between them and no two overlap. Each starts on a multiple of
/// `grain.align`, ends on one or at `len`, and holds at least `grain.least`,
/// unless `len` is less, when the one piece is `0..len`. Where the pieces are
/// cut follows from the length, the grain and the budget, and is not part of
/// what this function promises, so what `f` does for a piece must not depend
/// on where its neighbours end. Calls run in no particular order. An empty
/// range makes no call.
///
/// # Panics
///
/// When a call of `f` panics, with the first such payload, once no call is
/// running. Split across threads, every other piece still runs first. On one
/// thread the calls run in order and the panic ends them.
///
/// ```
/// use petunia_kernels::pool::{for_range, Grain};
/// use std::sync::atomic::{AtomicU64, Ordering};
///
/// let rows: Vec<AtomicU64> = (0..1000).map(|_| AtomicU64::new(0)).collect();
/// for_range(rows.len(), Grain { align: 16, least: 32 }, 4, |piece| {
///     assert!(piece.start % 16 == 0 && piece.len() >= 32);
///     for row in piece {
///         rows[row].fetch_add(1, Ordering::Relaxed);
///     }
/// });
/// assert!(rows.iter().all(|r| r.load(Ordering::Relaxed) == 1));
/// ```
pub fn for_range(len: usize, grain: Grain, budget: usize, f: impl Fn(Range<usize>) + Sync) {
    if len == 0 {
        return;
    }
    let align = grain.align.max(1);
    let least = grain.least.max(1).div_ceil(align).saturating_mul(align);
    let helpers = budget.min(len / least).saturating_sub(1).min(MAX_THREADS);
    if helpers == 0 {
        f(0..len);
        return;
    }
    run(len, align, least, 2 * (helpers + 1), helpers, &f);
}

/// A buffer lent out in parts to the pieces of one call. The buffer is cut
/// into units of `step` elements, of which the first is short by `lead`, so
/// unit `k` starts at element `k * step - lead`, or at zero for the first.
struct Lent<T> {
    at: *mut T,
    len: usize,
    lead: usize,
    step: usize,
}

// SAFETY: sharing a `Lent` lets several threads each take a part of the
// buffer as `&mut [T]`, which moves nothing that sending the elements to
// those threads would not, so it needs `T: Send` and no more. No `&T` is
// ever made from it.
unsafe impl<T: Send> Sync for Lent<T> {}

impl<T> Lent<T> {
    /// `out` for lending, and how many units it holds.
    ///
    /// # Panics
    ///
    /// When `step` is zero or `lead` is not below it.
    fn new(out: &mut [T], lead: usize, step: usize) -> (Self, usize) {
        assert!(lead < step, "a first unit short by {lead} of {step}");
        // A slice holds at most `isize::MAX` bytes, so the sum only passes
        // `usize::MAX` for a `lead` past any buffer's length.
        let units = if out.is_empty() { 0 } else { out.len().checked_add(lead).expect("a lead past any length").div_ceil(step) };
        (Lent { at: out.as_mut_ptr(), len: out.len(), lead, step }, units)
    }

    /// Where unit `k` starts, which is the buffer's end for the count of
    /// units and beyond. It never falls as `k` grows.
    fn cut(&self, k: usize) -> usize {
        k.saturating_mul(self.step).saturating_sub(self.lead).min(self.len)
    }

    /// The elements of `units`.
    ///
    /// # Safety
    ///
    /// The buffer this was made from must still be mutably borrowed, by a
    /// borrow that outlives the returned slice, and no other slice this has
    /// returned for an overlapping range of units may be alive.
    #[allow(clippy::mut_from_ref)]
    unsafe fn part(&self, units: &Range<usize>) -> &mut [T] {
        let (from, to) = (self.cut(units.start), self.cut(units.end).max(self.cut(units.start)));
        // SAFETY: `from <= to <= len`, so the part lies inside the buffer the
        // pointer came from, which the caller keeps borrowed. Parts of ranges
        // that do not overlap do not overlap, since `cut` never falls, and
        // the caller keeps overlapping ranges apart.
        unsafe { std::slice::from_raw_parts_mut(self.at.add(from), to - from) }
    }
}

/// [`for_range`] over a buffer that the pieces fill, each lent its own part.
///
/// `out` is counted in units of `step` elements. The first unit is short by
/// `lead` elements, as when a read starts partway into a block the format
/// cuts its work on, and the last holds whatever is left. `f` is called with
/// a piece of the units and the elements of `out` those units hold. `grain`
/// is in units, and the pieces and the threads are those of [`for_range`].
///
/// # Panics
///
/// When `step` is zero or `lead` is not below it. When a call of `f` panics,
/// as [`for_range`] does.
///
/// ```
/// use petunia_kernels::pool::{for_range_into, Grain};
///
/// // Rows of 10 elements in blocks of 8 rows, starting 3 rows into a block.
/// let mut out = vec![0u32; 10 * 100];
/// for_range_into(&mut out, 3 * 10, 8 * 10, Grain::ONE, 4, |blocks, part| {
///     let first_row = (blocks.start * 8).saturating_sub(3);
///     for (i, v) in part.iter_mut().enumerate() {
///         *v = (first_row * 10 + i) as u32;
///     }
/// });
/// assert!(out.iter().enumerate().all(|(i, &v)| v == i as u32));
/// ```
pub fn for_range_into<T: Send>(
    out: &mut [T],
    lead: usize,
    step: usize,
    grain: Grain,
    budget: usize,
    f: impl Fn(Range<usize>, &mut [T]) + Sync,
) {
    let (lent, units) = Lent::new(out, lead, step);
    for_range(units, grain, budget, |piece| {
        // SAFETY: `out` is mutably borrowed until this function returns,
        // which is after every call of this closure has. The pieces of one
        // `for_range` do not overlap, each is passed to one call, and the
        // part does not outlive that call.
        let part = unsafe { lent.part(&piece) };
        f(piece, part);
    });
}

/// [`for_range_into`] over several buffers of one length, cut alike, such as
/// the planes of an image. `f` is called with a piece and that piece's part
/// of every buffer, in the buffers' order.
///
/// # Panics
///
/// When the buffers differ in length, and as [`for_range_into`] does.
///
/// ```
/// use petunia_kernels::pool::{for_range_into_each, Grain};
///
/// let (mut evens, mut odds) = (vec![0u8; 64], vec![0u8; 64]);
/// for_range_into_each(&mut [&mut evens, &mut odds], 0, 4, Grain::ONE, 4, |units, parts| {
///     let [evens, odds] = parts else { unreachable!() };
///     for (i, (e, o)) in evens.iter_mut().zip(odds.iter_mut()).enumerate() {
///         let at = (units.start * 4 + i) as u8;
///         (*e, *o) = (2 * at, 2 * at + 1);
///     }
/// });
/// assert_eq!((evens[5], odds[5]), (10, 11));
/// ```
pub fn for_range_into_each<T: Send>(
    outs: &mut [&mut [T]],
    lead: usize,
    step: usize,
    grain: Grain,
    budget: usize,
    f: impl Fn(Range<usize>, &mut [&mut [T]]) + Sync,
) {
    let len = outs.first().map_or(0, |out| out.len());
    assert!(outs.iter().all(|out| out.len() == len), "buffers of different lengths");
    let mut units = 0;
    let lent: Vec<Lent<T>> = outs
        .iter_mut()
        .map(|out| {
            let (lent, n) = Lent::new(out, lead, step);
            units = n;
            lent
        })
        .collect();
    // SAFETY (every arm below): every buffer is mutably borrowed through `outs`
    // until this function returns, which is after every call of the closure
    // has. The pieces of one `for_range` do not overlap, each is passed to one
    // call, the buffers are apart from one another, and the parts do not
    // outlive that call.
    match lent.as_slice() {
        [] => {}
        [a] => for_range(units, grain, budget, |piece| {
            let mut parts = [unsafe { a.part(&piece) }];
            f(piece, &mut parts);
        }),
        [a, b] => for_range(units, grain, budget, |piece| {
            let mut parts = [unsafe { a.part(&piece) }, unsafe { b.part(&piece) }];
            f(piece, &mut parts);
        }),
        [a, b, c] => for_range(units, grain, budget, |piece| {
            let mut parts = [
                unsafe { a.part(&piece) },
                unsafe { b.part(&piece) },
                unsafe { c.part(&piece) },
            ];
            f(piece, &mut parts);
        }),
        [a, b, c, d] => for_range(units, grain, budget, |piece| {
            let mut parts = [
                unsafe { a.part(&piece) },
                unsafe { b.part(&piece) },
                unsafe { c.part(&piece) },
                unsafe { d.part(&piece) },
            ];
            f(piece, &mut parts);
        }),
        lent => for_range(units, grain, budget, |piece| {
            let mut parts: Vec<&mut [T]> =
                lent.iter().map(|lent| unsafe { lent.part(&piece) }).collect();
            f(piece, &mut parts);
        }),
    }
}

/// Rows of a buffer for one unit of [`for_units_into_blocks`] to fill. The
/// block is `rows` runs of `run` bytes, the first at byte `at` and each one
/// the call's stride after the last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    /// Where the first run starts in the buffer.
    pub at: usize,
    /// How many bytes a run holds, which is no more than is left of its row.
    pub run: usize,
    /// How many runs there are.
    pub rows: usize,
}

/// One unit's blocks of the buffer [`for_units_into_blocks`] lends.
pub struct Blocks<'a> {
    base: *mut u8,
    stride: usize,
    blocks: &'a [Block],
    /// The buffer is mutably borrowed while this lives.
    lent: std::marker::PhantomData<&'a mut [u8]>,
}

impl Blocks<'_> {
    /// Call `f` with every run of the unit, block by block in the order they
    /// were given and from each block's first run to its last.
    pub fn for_runs(&mut self, mut f: impl FnMut(&mut [u8])) {
        for b in self.blocks.iter().filter(|b| b.run > 0) {
            for row in 0..b.rows {
                // SAFETY: `blocks_fit` found every run of every block inside
                // the buffer and no two of them sharing a byte, in this unit
                // or between units, and the buffer stays mutably borrowed
                // for `'a`. The slice ends before the next is made.
                f(unsafe { std::slice::from_raw_parts_mut(self.base.add(b.at + row * self.stride), b.run) });
            }
        }
    }

    /// The unit's bytes as one slice, when its runs follow one another with
    /// nothing between them. `None` when they do not, or when the unit holds
    /// no byte.
    pub fn whole(&mut self) -> Option<&mut [u8]> {
        let mut blocks = self.blocks.iter().filter(|b| b.run > 0 && b.rows > 0);
        let first = blocks.next()?;
        let mut end = first.at;
        for b in std::iter::once(first).chain(blocks) {
            if b.at != end || (b.rows > 1 && b.run != self.stride) {
                return None;
            }
            end = b.at + (b.rows - 1) * self.stride + b.run;
        }
        // SAFETY: as in `for_runs`, and the range is exactly the unit's
        // runs, which `blocks_fit` found inside the buffer and apart from
        // every other unit's.
        Some(unsafe { std::slice::from_raw_parts_mut(self.base.add(first.at), end - first.at) })
    }
}

/// The buffer [`for_units_into_blocks`] lends, for the threads of the call.
struct LentBytes(*mut u8);

// SAFETY: the pointer is only used to make `&mut [u8]` of runs that no two
// units share, which sends nothing but bytes to the threads.
unsafe impl Sync for LentBytes {}

/// Whether every run of every block lies inside a buffer of `len` bytes in
/// rows of `stride`, within one row, and no two runs share a byte.
fn blocks_fit(len: usize, stride: usize, units: &[Vec<Block>]) -> bool {
    // Each block as a rectangle of rows and of columns within the rows.
    let mut rects: Vec<(usize, usize, usize, usize)> = Vec::new();
    for b in units.iter().flatten().filter(|b| b.run > 0 && b.rows > 0) {
        if stride == 0 {
            return false;
        }
        let (row, col) = (b.at / stride, b.at % stride);
        let (Some(col_end), Some(row_end)) = (col.checked_add(b.run), row.checked_add(b.rows)) else {
            return false;
        };
        let last = (row_end - 1).checked_mul(stride).and_then(|at| at.checked_add(col_end));
        if col_end > stride || last.is_none_or(|last| last > len) {
            return false;
        }
        rects.push((row, row_end, col, col_end));
    }
    // Rectangles that share a row are neighbours once sorted by first row.
    rects.sort_unstable();
    for (i, a) in rects.iter().enumerate() {
        for b in rects[i + 1..].iter().take_while(|b| b.0 < a.1) {
            if b.2 < a.3 && a.2 < b.3 {
                return false;
            }
        }
    }
    true
}

/// [`for_units`] over a buffer the units fill, each lent its own blocks of
/// it.
///
/// `buf` is laid out in rows of `stride` bytes, and `units[i]` lists the
/// blocks unit `i` writes, rectangles of whole or part rows, as the part of
/// an image under one tile is. `f(i, blocks)` runs for every unit on up to
/// `budget` threads. Units side by side in the same rows can then be filled
/// by different threads at once, which a buffer cut into slices allows only
/// with a slice for every row of every unit.
///
/// Returns `false`, without calling `f`, when a block reaches outside the
/// buffer or past the end of its row, or when two blocks share a byte.
///
/// # Panics
///
/// When a call of `f` panics, as [`for_units`] does.
///
/// ```
/// use petunia_kernels::pool::{for_units_into_blocks, Block};
///
/// // An 8 x 4 buffer filled as a left half and a right half.
/// let mut buf = vec![0u8; 32];
/// let halves = vec![vec![Block { at: 0, run: 4, rows: 4 }], vec![Block { at: 4, run: 4, rows: 4 }]];
/// assert!(for_units_into_blocks(&mut buf, 8, &halves, 2, |i, blocks| blocks.for_runs(|run| run.fill(i as u8 + 1))));
/// assert_eq!(&buf[..8], &[1, 1, 1, 1, 2, 2, 2, 2]);
/// // Halves that overlap are refused.
/// let overlap = vec![vec![Block { at: 0, run: 5, rows: 4 }], vec![Block { at: 4, run: 4, rows: 4 }]];
/// assert!(!for_units_into_blocks(&mut buf, 8, &overlap, 2, |_, _| unreachable!()));
/// ```
pub fn for_units_into_blocks(
    buf: &mut [u8],
    stride: usize,
    units: &[Vec<Block>],
    budget: usize,
    f: impl Fn(usize, &mut Blocks<'_>) + Sync,
) -> bool {
    if !blocks_fit(buf.len(), stride, units) {
        return false;
    }
    let lent = LentBytes(buf.as_mut_ptr());
    for_units(units.len(), budget, |i| {
        let lent = &lent;
        f(i, &mut Blocks { base: lent.0, stride, blocks: &units[i], lent: std::marker::PhantomData });
    });
    true
}

/// One strided rectangular block of a borrowed byte buffer.
pub struct BlockMut<'a> {
    base: *mut u8,
    stride: usize,
    run: usize,
    rows: usize,
    lent: PhantomData<&'a mut [u8]>,
}

/// Iterator over the rows of a [`BlockMut`].
pub struct BlockRowsMut<'a> {
    ptr: *mut u8,
    stride: usize,
    run: usize,
    left: usize,
    lent: PhantomData<&'a mut [u8]>,
}

impl<'a> Iterator for BlockRowsMut<'a> {
    type Item = &'a mut [u8];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.left == 0 {
            return None;
        }
        self.left -= 1;
        if self.run == 0 {
            return Some(&mut []);
        }
        let ptr = self.ptr;
        if self.left > 0 {
            // SAFETY: every row lies within the validated block in the borrowed buffer.
            self.ptr = unsafe { self.ptr.add(self.stride) };
        }
        // SAFETY: each yielded row is disjoint from all others and valid for `'a`.
        Some(unsafe { std::slice::from_raw_parts_mut(ptr, self.run) })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}

impl ExactSizeIterator for BlockRowsMut<'_> {}

impl<'a> BlockMut<'a> {
    /// An empty block with zero rows.
    pub fn empty() -> Self {
        BlockMut {
            base: NonNull::dangling().as_ptr(),
            stride: 0,
            run: 0,
            rows: 0,
            lent: PhantomData,
        }
    }

    /// Borrow one rectangular [`Block`] out of `buf`, returning `None` when
    /// the block does not fit inside `buf` at `stride`.
    pub fn from_rect(buf: &'a mut [u8], stride: usize, block: Block) -> Option<Self> {
        if block.rows == 0 || block.run == 0 {
            return Some(BlockMut {
                base: NonNull::dangling().as_ptr(),
                stride: 0,
                run: 0,
                rows: if block.run == 0 { 0 } else { block.rows },
                lent: PhantomData,
            });
        }
        if stride == 0 {
            return None;
        }
        let (row, col) = (block.at / stride, block.at % stride);
        let col_end = col.checked_add(block.run)?;
        let row_end = row.checked_add(block.rows)?;
        let last = (row_end - 1).checked_mul(stride)?.checked_add(col_end)?;
        if col_end > stride || last > buf.len() {
            return None;
        }
        // SAFETY: `block.at < last <= buf.len()`, so `base` lies within `buf`.
        let base = unsafe { buf.as_mut_ptr().add(block.at) };
        Some(BlockMut { base, stride, run: block.run, rows: block.rows, lent: PhantomData })
    }

    /// Number of rows in this block.
    #[inline]
    pub fn len(&self) -> usize {
        self.rows
    }

    /// Whether the block has no rows.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    /// Iterate the block's rows mutably from top to bottom.
    #[inline]
    pub fn rows_mut(&mut self) -> BlockRowsMut<'_> {
        BlockRowsMut {
            ptr: self.base,
            stride: self.stride,
            run: self.run,
            left: self.rows,
            lent: PhantomData,
        }
    }

    /// Materialize the block's rows as a `Vec` of mutable slices.
    pub fn into_mut_slices(self) -> Vec<&'a mut [u8]> {
        let mut out = Vec::with_capacity(self.rows);
        if self.run == 0 {
            return out;
        }
        for row in 0..self.rows {
            // SAFETY: validated on construction to lie within the borrowed buffer
            // with non-overlapping rows (`run <= stride`).
            out.push(unsafe {
                std::slice::from_raw_parts_mut(self.base.add(row * self.stride), self.run)
            });
        }
        out
    }
}

/// Whether every block in `blocks` fits within a `len`-byte buffer at `stride`
/// and no two non-empty blocks share a byte.
fn rect_blocks_fit(len: usize, stride: usize, blocks: &[Block]) -> bool {
    let mut rects: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(blocks.len());
    for b in blocks.iter().filter(|b| b.run > 0 && b.rows > 0) {
        if stride == 0 {
            return false;
        }
        let (row, col) = (b.at / stride, b.at % stride);
        let (Some(col_end), Some(row_end)) = (col.checked_add(b.run), row.checked_add(b.rows)) else {
            return false;
        };
        let last = (row_end - 1).checked_mul(stride).and_then(|at| at.checked_add(col_end));
        if col_end > stride || last.is_none_or(|last| last > len) {
            return false;
        }
        rects.push((row, row_end, col, col_end));
    }
    rects.sort_unstable();
    for (i, a) in rects.iter().enumerate() {
        for b in rects[i + 1..].iter().take_while(|b| b.0 < a.1) {
            if b.2 < a.3 && a.2 < b.3 {
                return false;
            }
        }
    }
    true
}

/// Like [`for_units_into_blocks`], specialized for one rectangular [`Block`]
/// per unit, lending a zero-allocation [`BlockMut`] to each unit.
///
/// When `strided` is true, units are claimed in strided order across `budget`
/// shares so concurrent threads spread initial page faults across a fresh
/// buffer.
///
/// Returns `false` without calling `f` when any block falls outside `buf` or
/// two blocks overlap.
pub fn for_units_into_rect_blocks(
    buf: &mut [u8],
    stride: usize,
    blocks: &[Block],
    strided: bool,
    budget: usize,
    f: impl Fn(usize, BlockMut<'_>) + Sync,
) -> bool {
    if !rect_blocks_fit(buf.len(), stride, blocks) {
        return false;
    }
    if blocks.is_empty() {
        return true;
    }
    let lent = LentBytes(buf.as_mut_ptr());
    let run_unit = |i: usize| {
        let lent = &lent;
        let b = blocks[i];
        let bm = if b.run == 0 || b.rows == 0 {
            BlockMut::empty()
        } else {
            // SAFETY: `rect_blocks_fit` verified `b` is in bounds and disjoint
            // from every other unit's block, and each unit `i` runs once.
            BlockMut {
                base: unsafe { lent.0.add(b.at) },
                stride,
                run: b.run,
                rows: b.rows,
                lent: PhantomData,
            }
        };
        f(i, bm);
    };
    if strided {
        let workers = budget.min(blocks.len()).max(1);
        let share_len = blocks.len().div_ceil(workers);
        for_units(share_len * workers, workers, |claim| {
            let i = (claim % workers) * share_len + claim / workers;
            if i < blocks.len() {
                run_unit(i);
            }
        });
    } else {
        for_units(blocks.len(), budget, run_unit);
    }
    true
}

fn drive_piece<F: Fn(Range<usize>) + Sync>(ctx: *const (), job: &Job, first: Range<usize>) -> usize {
    // SAFETY: `ctx` points to a live `F` while `left > 0`.
    let f = unsafe { &*ctx.cast::<F>() };
    let mut piece = first;
    loop {
        let claimed = tally::claim();
        let size = piece.len();
        if let Err(p) = panic::catch_unwind(AssertUnwindSafe(|| f(piece))) {
            job.record_panic(p);
        }
        tally::piece_done(claimed);
        match job.claim() {
            Some(next) => {
                job.finish(size);
                piece = next;
            }
            None => return size,
        }
    }
}

/// Put the pieces of `0..len` before the pool's threads, work them on this
/// thread too, and return once every piece has finished. `helpers` is how
/// many pool threads may join, and is not zero.
fn run<F: Fn(Range<usize>) + Sync>(
    len: usize,
    align: usize,
    least: usize,
    shares: usize,
    helpers: usize,
    f: &F,
) {
    run_driver(len, align, least, shares, helpers, (f as *const F).cast(), drive_piece::<F>);
}

/// Shared dispatch for [`run`] and [`for_units_with`].
fn run_driver(
    len: usize,
    align: usize,
    least: usize,
    shares: usize,
    helpers: usize,
    ctx: *const (),
    drive: DriveFn,
) {
    // SAFETY: `ctx` is borrowed for the whole of this function, which leaves,
    // by return or by panic, only once `EndOnDrop` below has seen `left` at
    // zero. The guard is made before the job is pushed, and until the push no
    // other thread has the job.
    let job = unsafe { Job::new(len, align, least, shares, helpers, ctx, drive) };
    let end = EndOnDrop(&job);
    let began = tally::job();
    let wakes = {
        let mut q = queue();
        job.queued.store(true, Ordering::Release);
        q.jobs.push_back(Arc::clone(&job));
        q.counted();
        // One thread is called for this job, unless one is on its way that
        // no other job has a piece for, or the piece this thread is about to
        // claim is the only one. The threads that come call the rest, each
        // when it finds pieces left for others.
        q.call_threads(Some(&job), (1, usize::MAX))
    };
    for _ in 0..wakes {
        READY.notify_one();
    }
    job.work();
    drop(end);
    // Every piece has finished.
    tally::job_done(began);
    if job.panicked.load(Ordering::Acquire)
        && let Some(p) = job.panic.lock().unwrap_or_else(PoisonError::into_inner).take()
    {
        panic::resume_unwind(p);
    }
}

#[cfg(petunia_pool_counts)]
pub use tally::{counts, Counts};

/// Counts of what the pool does, kept only in a build with
/// `--cfg petunia_pool_counts`, for measuring how a split went.
#[cfg(petunia_pool_counts)]
mod tally {
    use super::MAX_THREADS;
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// What the pool has done since the process began.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Counts {
        /// Calls that put work before the pool's threads.
        pub jobs: u64,
        /// The time those calls took between them, in nanoseconds, each
        /// from its work going before the threads to its last piece's end.
        pub job_nanos: u64,
        /// The time every thread spent inside pieces, in nanoseconds.
        pub piece_nanos: u64,
        /// Sleeping threads woken.
        pub wakes: u64,
        /// Threads started.
        pub starts: u64,
        /// Threads woken or started that found no piece left.
        pub came_for_nothing: u64,
        /// Pieces claimed. The first count is that of every thread outside
        /// the pool, and each one after is a pool thread's, whether it came
        /// to a job or made one of its own inside a piece.
        pub claims: Vec<u64>,
    }

    static JOBS: AtomicU64 = AtomicU64::new(0);
    static JOB_NANOS: AtomicU64 = AtomicU64::new(0);
    static PIECE_NANOS: AtomicU64 = AtomicU64::new(0);
    static WAKES: AtomicU64 = AtomicU64::new(0);
    static STARTS: AtomicU64 = AtomicU64::new(0);
    static NOTHING: AtomicU64 = AtomicU64::new(0);
    static CLAIMS: [AtomicU64; MAX_THREADS + 1] = [const { AtomicU64::new(0) }; MAX_THREADS + 1];

    thread_local! {
        /// Where this thread's claims are counted. Zero on a calling thread.
        static SLOT: Cell<usize> = const { Cell::new(0) };
    }

    /// The counts so far.
    pub fn counts() -> Counts {
        let mut claims: Vec<u64> = CLAIMS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        claims.truncate(claims.iter().rposition(|&c| c > 0).map_or(1, |last| last + 1));
        Counts {
            jobs: JOBS.load(Ordering::Relaxed),
            job_nanos: JOB_NANOS.load(Ordering::Relaxed),
            piece_nanos: PIECE_NANOS.load(Ordering::Relaxed),
            wakes: WAKES.load(Ordering::Relaxed),
            starts: STARTS.load(Ordering::Relaxed),
            came_for_nothing: NOTHING.load(Ordering::Relaxed),
            claims,
        }
    }

    pub(super) fn enter(slot: usize) {
        SLOT.with(|s| s.set(slot + 1));
    }

    /// When a job or a piece began.
    pub(super) struct Began(std::time::Instant);

    pub(super) fn claim() -> Began {
        CLAIMS[SLOT.with(Cell::get)].fetch_add(1, Ordering::Relaxed);
        Began(std::time::Instant::now())
    }

    pub(super) fn piece_done(claimed: Began) {
        PIECE_NANOS.fetch_add(claimed.0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    pub(super) fn job() -> Began {
        JOBS.fetch_add(1, Ordering::Relaxed);
        Began(std::time::Instant::now())
    }

    pub(super) fn job_done(began: Began) {
        JOB_NANOS.fetch_add(began.0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    pub(super) fn wake() {
        WAKES.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn start() {
        STARTS.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn came_for_nothing() {
        NOTHING.fetch_add(1, Ordering::Relaxed);
    }
}

/// The counts' places in a build that keeps none.
#[cfg(not(petunia_pool_counts))]
mod tally {
    /// Where a build that keeps counts holds when a job or a piece began.
    pub(super) struct Began;

    pub(super) fn enter(_slot: usize) {}
    pub(super) fn claim() -> Began {
        Began
    }
    pub(super) fn piece_done(_claimed: Began) {}
    pub(super) fn job() -> Began {
        Began
    }
    pub(super) fn job_done(_began: Began) {}
    pub(super) fn wake() {}
    pub(super) fn start() {}
    pub(super) fn came_for_nothing() {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;
    use std::sync::{Barrier, RwLock, RwLockReadGuard, RwLockWriteGuard};

    /// Held shared by every test, and alone by a test that needs the pool to
    /// itself, since the tests of one process share the pool.
    static POOL: RwLock<()> = RwLock::new(());

    fn busy() -> RwLockReadGuard<'static, ()> {
        POOL.read().unwrap_or_else(PoisonError::into_inner)
    }

    /// The pool to this test alone, once every thread of it is asleep with
    /// nothing left over in the queue's counts. A count that stuck would
    /// keep this from ever holding, which fails the test.
    fn quiet() -> RwLockWriteGuard<'static, ()> {
        let alone = POOL.write().unwrap_or_else(PoisonError::into_inner);
        settle();
        alone
    }

    fn settle() {
        let mut last = String::new();
        for _ in 0..5000 {
            let q = queue();
            let queued = QUEUED.load(Ordering::Relaxed);
            let settled = q.jobs.is_empty()
                && queued == 0
                && q.wakes == 0
                && q.lingering == 0
                && q.expected == 0
                && q.starting == 0
                && q.sleeping == q.threads;
            last = format!(
                "jobs {} queued {queued} wakes {} lingering {} expected {} starting {} sleeping {} of {}",
                q.jobs.len(),
                q.wakes,
                q.lingering,
                q.expected,
                q.starting,
                q.sleeping,
                q.threads
            );
            drop(q);
            if settled {
                return;
            }
            std::thread::sleep(LINGER);
        }
        panic!("the pool did not settle, {last}");
    }

    /// The most calls of `f` running at once, counted by `inside`.
    fn enter(inside: &AtomicUsize, most: &AtomicUsize) {
        most.fetch_max(inside.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
        std::thread::yield_now();
    }

    /// Fewer rounds under Miri, which runs each a thousand times slower.
    fn rounds(native: usize, miri: usize) -> usize {
        if cfg!(miri) { miri } else { native }
    }

    /// A job nobody else holds, for claiming by hand.
    fn job_of<F: Fn(Range<usize>) + Sync>(len: usize, grain: Grain, shares: usize, f: &F) -> Arc<Job> {
        let align = grain.align.max(1);
        let least = grain.least.max(1).div_ceil(align).saturating_mul(align);
        // SAFETY: every test that uses this keeps `f` alive while it runs
        // pieces, and says so where it lets `f` go first.
        unsafe { Job::new(len, align, least, shares, 0, (f as *const F).cast(), drive_piece::<F>) }
    }

    /// Check one piece of `0..len` against the grain, and count its elements.
    fn check_piece(piece: &Range<usize>, len: usize, grain: Grain, hits: &[AtomicU64]) {
        let align = grain.align.max(1);
        let least = grain.least.max(1).div_ceil(align).saturating_mul(align);
        assert!(piece.start < piece.end && piece.end <= len, "{piece:?} of {len}");
        assert_eq!(piece.start % align, 0, "{piece:?} starts off {align}");
        assert!(piece.end.is_multiple_of(align) || piece.end == len, "{piece:?} ends off {align}");
        assert!(piece.len() >= least.min(len), "{piece:?} holds less than {least}");
        for h in &hits[piece.clone()] {
            h.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn every_index_runs_once() {
        let _busy = busy();
        for (n, threads) in [(0, 4), (1, 4), (7, 1), (100, 3), (1000, 8)] {
            let hits: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
            for_units(n, threads, |i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "n {n} threads {threads}");
        }
    }

    #[test]
    fn mapped_units_come_back_in_their_order() {
        let _busy = busy();
        for (n, threads) in [(0, 4), (1, 4), (7, 1), (40, 3), (257, 8)] {
            let got = map_units(n, threads, |i| i * 3 + 1);
            assert_eq!(got, (0..n).map(|i| i * 3 + 1).collect::<Vec<_>>(), "n {n} threads {threads}");
        }
    }

    #[test]
    fn a_failing_unit_stops_the_rest_and_the_lowest_is_reported() {
        let _busy = busy();
        // Every unit from 5 on fails. Whichever thread fails first, unit 5
        // was claimed before any later one and still runs, so its error is
        // the one returned.
        for threads in [1, 3, 8] {
            let ran = AtomicU64::new(0);
            let got = try_for_units(4000, threads, |i| {
                ran.fetch_add(1, Ordering::Relaxed);
                if i >= 5 { Err(i) } else { Ok(()) }
            });
            assert_eq!(got, Err(5), "threads {threads}");
            assert!(ran.load(Ordering::Relaxed) < 4000, "the rest were not all run on {threads}");
        }
        assert_eq!(try_for_units(64, 4, |_| Ok::<(), ()>(())), Ok(()));
    }

    #[test]
    fn a_count_near_the_largest_runs_on_the_caller() {
        let _busy = busy();
        // Nothing is run for it here; the cursor of a job this long could wrap.
        let calls = AtomicU64::new(0);
        let r = panic::catch_unwind(AssertUnwindSafe(|| {
            for_units(usize::MAX - MAX_THREADS - 1, 8, |i| {
                calls.fetch_add(1, Ordering::Relaxed);
                assert!(i < 5, "enough");
            });
        }));
        assert!(r.is_err());
        // In order and on this thread, so the sixth call is the one that stops it.
        assert_eq!(calls.load(Ordering::Relaxed), 6);
    }

    #[test]
    fn borrowed_writes_are_seen_after_the_call() {
        let _busy = busy();
        let mut out = vec![0u64; 64];
        let slots: Vec<Mutex<&mut u64>> = out.iter_mut().map(Mutex::new).collect();
        for_units(64, 4, |i| **slots[i].lock().unwrap() = i as u64 * 3);
        drop(slots);
        assert_eq!(out[21], 63);

        let mut out = vec![0u64; 640];
        let rows: Vec<Mutex<&mut u64>> = out.iter_mut().map(Mutex::new).collect();
        for_range(640, Grain::ONE, 4, |piece| {
            for i in piece {
                **rows[i].lock().unwrap() = i as u64 * 3;
            }
        });
        drop(rows);
        assert_eq!(out[21], 63);
        assert_eq!(out[639], 1917);
    }

    #[test]
    fn a_range_is_covered_once_in_pieces_the_grain_allows() {
        let _busy = busy();
        let lens = if cfg!(miri) { vec![1, 33, 257] } else { vec![1, 2, 15, 16, 17, 33, 100, 257, 1000, 4099] };
        for &len in &lens {
            for (align, least) in [(1, 1), (1, 7), (16, 16), (16, 40), (3, 3), (0, 0), (64, 1)] {
                for budget in [2, 3, 8] {
                    let grain = Grain { align, least };
                    let hits: Vec<AtomicU64> = (0..len).map(|_| AtomicU64::new(0)).collect();
                    for_range(len, grain, budget, |piece| check_piece(&piece, len, grain, &hits));
                    assert!(
                        hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                        "len {len} align {align} least {least} budget {budget}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_range_too_short_to_cut_is_one_piece() {
        let _busy = busy();
        let pieces = Mutex::new(Vec::new());
        let note = |piece: Range<usize>| pieces.lock().unwrap().push(piece);
        // Nothing to do, one thread, less than two least pieces, a least
        // piece or an alignment past the end, and ones past any length.
        for_range(0, Grain::ONE, 8, note);
        for_range(100, Grain::ONE, 1, note);
        for_range(100, Grain::ONE, 0, note);
        for_range(100, Grain { align: 1, least: 51 }, 8, note);
        for_range(100, Grain { align: 16, least: 100 }, 8, note);
        for_range(100, Grain { align: 128, least: 1 }, 8, note);
        for_range(100, Grain { align: usize::MAX, least: 3 }, 8, note);
        for_range(100, Grain { align: 7, least: usize::MAX }, 8, note);
        assert_eq!(pieces.into_inner().unwrap(), vec![0..100; 7]);
    }

    #[test]
    fn claims_of_a_range_shrink_to_the_least_piece() {
        let _busy = busy();
        let nothing = |_: Range<usize>| {};
        // Eight threads, so a claim is a sixteenth of what is left, taken up
        // to whole sixteens, and never under thirty-two.
        let grain = Grain { align: 16, least: 32 };
        let job = job_of(10_000, grain, 16, &nothing);
        let mut sizes = Vec::new();
        let mut at = 0;
        while let Some(piece) = job.claim() {
            assert_eq!(piece.start, at, "claims follow one another");
            at = piece.end;
            sizes.push(piece.len());
        }
        assert_eq!(at, 10_000);
        assert_eq!(sizes[0], 640, "10000 / 16 = 625, taken up to 640");
        assert_eq!(sizes[1], 592, "9360 / 16 = 585, taken up to 592");
        let (last, rest) = sizes.split_last().unwrap();
        assert!(rest.windows(2).all(|w| w[0] >= w[1]), "{sizes:?}");
        assert!(rest.iter().all(|&s| s % 16 == 0 && s >= 32), "{sizes:?}");
        assert!(rest.contains(&32), "{sizes:?}");
        // The last piece takes what would be too little for a piece after it.
        assert!((32..64).contains(last), "{sizes:?}");
        assert!(job.claim().is_none() && job.unclaimed() == 0);
    }

    #[test]
    fn claims_by_hand_cover_every_range_once() {
        let _busy = busy();
        let nothing = |_: Range<usize>| {};
        let top = rounds(300, 40);
        for len in 1..top {
            for (align, least) in [(1, 1), (1, 5), (4, 4), (4, 12), (16, 16), (7, 21)] {
                for shares in [0, 4, 6, 16] {
                    let grain = if shares == 0 { Grain::ONE } else { Grain { align, least } };
                    if shares != 0 && len <= grain.least {
                        continue;
                    }
                    let job = job_of(len, grain, shares, &nothing);
                    let hits: Vec<AtomicU64> = (0..len).map(|_| AtomicU64::new(0)).collect();
                    let mut ahead = 0;
                    while job.has_piece_after(ahead) {
                        ahead += 1;
                    }
                    let mut claims = 0;
                    while let Some(piece) = job.claim() {
                        check_piece(&piece, len, grain, &hits);
                        assert!(shares != 0 || piece.len() == 1);
                        claims += 1;
                    }
                    assert_eq!(claims, ahead, "the pieces counted ahead are the pieces claimed");
                    assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "len {len} {grain:?} shares {shares}");
                }
            }
        }
    }

    #[test]
    fn a_thread_that_comes_late_never_calls_the_function() {
        let _busy = busy();
        // The job outlives the function it ran, as it does for a pool thread
        // that took a seat and was slow to start. Such a thread must find no
        // piece and leave the function alone, which Miri checks here, since
        // the function is gone by then.
        let job = {
            let ran = AtomicU64::new(0);
            let f = |piece: Range<usize>| {
                ran.fetch_add(piece.len() as u64, Ordering::Relaxed);
            };
            let job = job_of(1000, Grain { align: 8, least: 8 }, 8, &f);
            assert!(job.work());
            assert_eq!(ran.load(Ordering::Relaxed), 1000);
            assert_eq!(job.left.0.load(Ordering::Relaxed), 0);
            job
        };
        job.wait();
        assert!(!job.work());
        let late = Arc::clone(&job);
        assert!(!std::thread::spawn(move || late.work()).join().unwrap());

        let job = {
            let f = |_: Range<usize>| {};
            let job = job_of(10, Grain::ONE, 0, &f);
            assert!(job.work());
            job
        };
        let late = Arc::clone(&job);
        assert!(!std::thread::spawn(move || late.work()).join().unwrap());
        assert!(!job.work());
    }

    #[test]
    fn work_that_ends_before_its_threads_arrive_is_whole() {
        let _busy = busy();
        // Each call is over long before a sleeping thread could start, and
        // the pause between calls outlasts the linger, so the threads called
        // mostly come for nothing. The counts must still be whole each time.
        for round in 0..rounds(40, 4) {
            let sum = AtomicU64::new(0);
            for_units(3, 8, |i| {
                sum.fetch_add(i as u64 + 1, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), 6);
            let sum = AtomicU64::new(0);
            for_range(64, Grain::ONE, 8, |piece| {
                sum.fetch_add(piece.len() as u64, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), 64);
            if round % 2 == 0 {
                std::thread::sleep(LINGER * 2);
            }
        }
    }

    #[test]
    fn work_that_lasts_gathers_every_thread() {
        let _busy = busy();
        // Each unit waits until six threads hold one, which only happens if
        // the threads called one after another all arrive.
        let all = Barrier::new(6);
        for_units(6, 6, |_| {
            all.wait();
        });
        // A range has pieces enough for every thread, and each waits for
        // three more to hold one.
        let waiting = AtomicUsize::new(0);
        let four = Barrier::new(4);
        for_range(1 << 16, Grain::ONE, 4, |_| {
            if waiting.fetch_add(1, Ordering::Relaxed) < 4 {
                four.wait();
            }
        });
    }

    #[test]
    fn a_panic_reaches_the_caller_after_the_other_calls() {
        let _busy = busy();
        let done = AtomicU64::new(0);
        let r = panic::catch_unwind(AssertUnwindSafe(|| {
            for_units(50, 4, |i| {
                if i == 7 {
                    panic!("seven");
                }
                done.fetch_add(1, Ordering::Relaxed);
            })
        }));
        let p = r.expect_err("the panic is raised again");
        assert_eq!(p.downcast_ref::<&str>(), Some(&"seven"));
        assert_eq!(done.load(Ordering::Relaxed), 49);
        // The pool still works after.
        let sum = AtomicU64::new(0);
        for_units(10, 4, |i| {
            sum.fetch_add(i as u64, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 45);
    }

    #[test]
    fn a_panic_in_a_piece_reaches_the_caller_after_the_other_pieces() {
        let _busy = busy();
        let done = AtomicU64::new(0);
        let r = panic::catch_unwind(AssertUnwindSafe(|| {
            for_range(4096, Grain { align: 16, least: 16 }, 4, |piece| {
                if piece.contains(&1000) {
                    panic!("the piece with row 1000");
                }
                done.fetch_add(piece.len() as u64, Ordering::Relaxed);
            })
        }));
        let p = r.expect_err("the panic is raised again");
        assert_eq!(p.downcast_ref::<&str>(), Some(&"the piece with row 1000"));
        // Every row outside the one piece was done, and that piece is whole
        // sixteens of rows.
        let missed = 4096 - done.load(Ordering::Relaxed);
        assert!(missed >= 16 && missed.is_multiple_of(16), "{missed}");
        let sum = AtomicU64::new(0);
        for_range(100, Grain::ONE, 4, |piece| {
            sum.fetch_add(piece.len() as u64, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 100);
    }

    #[test]
    fn nested_calls_get_threads_of_their_own() {
        let _busy = busy();
        // Two outer calls each wait until their inner calls have run on two
        // threads at once, which needs four threads besides the caller's.
        let inner = Barrier::new(4);
        for_units(2, 2, |_| {
            for_units(2, 2, |_| {
                inner.wait();
            });
        });
    }

    #[test]
    fn calls_nest() {
        let _busy = busy();
        let sum = AtomicU64::new(0);
        for_units(6, 3, |i| {
            for_units(5, 3, |j| {
                sum.fetch_add((i * 10 + j) as u64, Ordering::Relaxed);
            });
        });
        let want: u64 = (0..6).flat_map(|i| (0..5).map(move |j| (i * 10 + j) as u64)).sum();
        assert_eq!(sum.load(Ordering::Relaxed), want);
    }

    #[test]
    fn ranges_and_units_nest_in_each_other() {
        let _busy = busy();
        let rows = rounds(600, 48);
        let hits: Vec<AtomicU64> = (0..5 * rows).map(|_| AtomicU64::new(0)).collect();
        for_units(5, 3, |i| {
            for_range(rows, Grain { align: 4, least: 8 }, 3, |piece| {
                for_units(piece.len(), 2, |k| {
                    hits[i * rows + piece.start + k].fetch_add(1, Ordering::Relaxed);
                });
            });
        });
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn callers_on_several_threads_share_the_pool() {
        let _busy = busy();
        std::thread::scope(|s| {
            for t in 0..4u64 {
                s.spawn(move || {
                    for round in 0..rounds(50, 2) {
                        let sum = AtomicU64::new(0);
                        for_units(20, 3, |i| {
                            sum.fetch_add(i as u64 + t, Ordering::Relaxed);
                        });
                        assert_eq!(sum.load(Ordering::Relaxed), 190 + 20 * t);
                        let len = 500 + round;
                        let grain = Grain { align: 2, least: 6 };
                        let hits: Vec<AtomicU64> = (0..len).map(|_| AtomicU64::new(0)).collect();
                        for_range(len, grain, 3, |piece| check_piece(&piece, len, grain, &hits));
                        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "thread {t} round {round}");
                    }
                });
            }
        });
    }

    #[test]
    fn the_queue_counts_stay_even() {
        let _busy = busy();
        // While calls of every kind come and go, the threads the queue counts
        // in each state never outnumber the threads there are.
        let stop = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for t in 0..3usize {
                let stop = &stop;
                s.spawn(move || {
                    for round in 0..rounds(200, 3) {
                        for_units(2 + (round + t) % 7, 2 + t, |_| std::hint::spin_loop());
                        for_range(64 << (round % 4), Grain::ONE, 2 + t, |_| std::hint::spin_loop());
                        if round % 16 == t {
                            std::thread::sleep(LINGER * 2);
                        }
                    }
                    stop.fetch_add(1, Ordering::Relaxed);
                });
            }
            while stop.load(Ordering::Relaxed) < 3 {
                let q = queue();
                assert!(q.expected <= q.lingering, "expected {} lingering {}", q.expected, q.lingering);
                let counted = q.sleeping + q.wakes + q.lingering + q.starting;
                assert!(counted <= q.threads, "{counted} counted of {} threads", q.threads);
                assert!(q.threads <= MAX_THREADS);
                drop(q);
                std::thread::yield_now();
            }
        });
    }

    #[test]
    fn the_pool_settles_after_calls_of_every_kind() {
        let _alone = quiet();
        for round in 0..rounds(30, 2) {
            std::thread::scope(|s| {
                for t in 0..3usize {
                    s.spawn(move || {
                        for_units(3 + t, 8, |_| std::hint::spin_loop());
                        for_range(64 << t, Grain::ONE, 4, |_| std::hint::spin_loop());
                        for_units(4, 4, |_| for_range(256, Grain { align: 4, least: 8 }, 2, |_| {}));
                        let r = panic::catch_unwind(|| for_units(9, 3, |i| assert!(i != t, "one unit")));
                        assert!(r.is_err());
                    });
                }
            });
            if round % 3 == 0 {
                settle();
            }
        }
        settle();
    }

    #[test]
    fn no_more_threads_than_the_budget_run_at_once() {
        let _busy = busy();
        for budget in [1, 2, 3, 5] {
            let (inside, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
            for_units(rounds(400, 24), budget, |_| {
                enter(&inside, &most);
                inside.fetch_sub(1, Ordering::SeqCst);
            });
            assert!(most.load(Ordering::SeqCst) <= budget, "units on {budget}");
            let (inside, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
            for_range(rounds(4000, 96), Grain::ONE, budget, |_| {
                enter(&inside, &most);
                inside.fetch_sub(1, Ordering::SeqCst);
            });
            assert!(most.load(Ordering::SeqCst) <= budget, "a range on {budget}");
        }
        // A range that allows fewer pieces than threads runs on that many.
        let (inside, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        for_range(100, Grain { align: 1, least: 40 }, 8, |piece| {
            assert!(piece.len() >= 40);
            enter(&inside, &most);
            std::thread::sleep(LINGER);
            inside.fetch_sub(1, Ordering::SeqCst);
        });
        assert!(most.load(Ordering::SeqCst) <= 2);
    }

    #[test]
    fn panics_in_every_piece_reach_the_caller_as_one() {
        let _busy = busy();
        // Every thread at the call panics, pool threads among them, and some
        // of the payloads panic again when dropped.
        struct Loud(usize);
        impl Drop for Loud {
            fn drop(&mut self) {
                if self.0 % 2 == 1 && !std::thread::panicking() {
                    panic!("dropped");
                }
            }
        }
        for _ in 0..rounds(20, 2) {
            let ran = AtomicU64::new(0);
            let r = panic::catch_unwind(AssertUnwindSafe(|| {
                for_units(12, 4, |i| {
                    ran.fetch_add(1, Ordering::Relaxed);
                    std::thread::yield_now();
                    panic::panic_any(Loud(i));
                })
            }));
            assert_eq!(ran.load(Ordering::Relaxed), 12);
            // The payload that arrives is let go, since dropping it may panic.
            std::mem::forget(r.expect_err("one panic is raised again").downcast::<Loud>().expect("a unit's payload"));
        }
        // A panic in a call made inside a piece passes through both calls.
        let done = AtomicU64::new(0);
        let r = panic::catch_unwind(AssertUnwindSafe(|| {
            for_units(4, 4, |i| {
                for_range(64, Grain::ONE, 2, |piece| {
                    if i == 2 && piece.contains(&40) {
                        panic!("inner");
                    }
                    done.fetch_add(piece.len() as u64, Ordering::Relaxed);
                });
            })
        }));
        assert_eq!(r.expect_err("the inner panic").downcast_ref::<&str>(), Some(&"inner"));
        assert!(done.load(Ordering::Relaxed) >= 3 * 64);
        // The pool still works after.
        let sum = AtomicU64::new(0);
        for_units(10, 4, |i| {
            sum.fetch_add(i as u64, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 45);
    }

    #[test]
    fn a_caller_that_leaves_early_runs_nothing_more_and_waits_for_the_rest() {
        let _busy = busy();
        // No piece was claimed, as when the caller unwinds before it starts
        // on the work. Ending the job claims them all and runs none.
        let ran = AtomicU64::new(0);
        let f = |piece: Range<usize>| {
            ran.fetch_add(piece.len() as u64, Ordering::Relaxed);
        };
        for (len, shares) in [(1000, 8), (10, 0)] {
            let job = job_of(len, Grain::ONE, shares, &f);
            drop(EndOnDrop(&job));
            assert_eq!(job.left.0.load(Ordering::Relaxed), 0);
            assert!(job.claim().is_none() && !job.work());
        }
        assert_eq!(ran.load(Ordering::Relaxed), 0);

        // Another thread holds a piece when the caller leaves. The end waits
        // for that piece, and no piece is started after it.
        let (started, finished) = (AtomicU64::new(0), AtomicU64::new(0));
        let hold = Barrier::new(2);
        let slow = |_: Range<usize>| {
            started.fetch_add(1, Ordering::SeqCst);
            hold.wait();
            std::thread::sleep(LINGER * 3);
            finished.fetch_add(1, Ordering::SeqCst);
        };
        let job = job_of(5, Grain::ONE, 0, &slow);
        std::thread::scope(|s| {
            let other = Arc::clone(&job);
            s.spawn(move || other.work());
            // The other thread is inside its first piece.
            hold.wait();
            drop(EndOnDrop(&job));
            assert_eq!(finished.load(Ordering::SeqCst), 1, "the end waited for the piece in hand");
        });
        assert_eq!(started.load(Ordering::SeqCst), 1);
        assert_eq!(job.left.0.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn the_cursor_of_the_longest_units_job_does_not_wrap() {
        let _busy = busy();
        let nothing = |_: Range<usize>| {};
        // The longest count that goes to the pool, with one unit left.
        let len = usize::MAX - MAX_THREADS - 2;
        let job = job_of(len, Grain::ONE, 0, &nothing);
        job.next.0.store(len - 1, Ordering::Relaxed);
        assert_eq!(job.claim(), Some(len - 1..len));
        // Every seat fails one claim and the caller two.
        for _ in 0..MAX_THREADS + 2 {
            assert!(job.claim().is_none());
        }
        assert_eq!(job.next.0.load(Ordering::Relaxed), usize::MAX);
        assert_eq!(job.unclaimed(), 0);
    }

    #[test]
    fn each_piece_is_lent_its_own_part_of_the_buffer() {
        let _busy = busy();
        let lens = if cfg!(miri) { vec![0, 1, 97] } else { vec![0, 1, 7, 97, 1000, 4099] };
        for &len in &lens {
            for (lead, step) in [(0, 1), (0, 8), (3, 8), (7, 8), (0, 1000), (999, 1000), (5, usize::MAX)] {
                for (budget, least) in [(1, 1), (3, 1), (8, 1), (8, 3)] {
                    let mut out = vec![0u32; len];
                    let calls = AtomicU64::new(0);
                    for_range_into(&mut out, lead, step, Grain { align: 1, least }, budget, |units, part| {
                        calls.fetch_add(1, Ordering::Relaxed);
                        // The part is the elements of its units and no others.
                        let from = (units.start.saturating_mul(step)).saturating_sub(lead).min(len);
                        let to = (units.end.saturating_mul(step)).saturating_sub(lead).min(len);
                        assert_eq!(part.len(), to - from, "units {units:?} lead {lead} step {step} len {len}");
                        for (i, v) in part.iter_mut().enumerate() {
                            *v += (from + i) as u32 + 1;
                        }
                    });
                    assert!(out.iter().enumerate().all(|(i, &v)| v == i as u32 + 1), "len {len} lead {lead} step {step}");
                    assert_eq!(calls.load(Ordering::Relaxed) == 0, len == 0);
                }
            }
        }
    }

    #[test]
    fn each_piece_is_lent_its_part_of_every_buffer() {
        let _busy = busy();
        let len = rounds(3000, 120);
        // Elements that are not `Copy` and own memory, which a part handed
        // out twice or dropped would show under Miri.
        let mut a: Vec<String> = vec![String::new(); len];
        let mut b: Vec<String> = vec![String::new(); len];
        let mut c: Vec<String> = vec![String::new(); len];
        for_range_into_each(&mut [&mut a, &mut b, &mut c], 2, 5, Grain::ONE, 4, |units, parts| {
            let from = (units.start * 5).saturating_sub(2);
            let [a, b, c] = parts else { panic!("three buffers") };
            assert!(a.len() == b.len() && b.len() == c.len());
            for i in 0..a.len() {
                a[i].push_str(&format!("a{}", from + i));
                b[i].push_str(&format!("b{}", from + i));
                c[i].push_str(&format!("c{}", from + i));
            }
        });
        for i in 0..len {
            assert_eq!((a[i].as_str(), b[i].as_str(), c[i].as_str()), (&*format!("a{i}"), &*format!("b{i}"), &*format!("c{i}")));
        }
        // No buffers, and empty ones, make no call.
        for_range_into_each::<u8>(&mut [], 0, 4, Grain::ONE, 4, |_, _| panic!("nothing to lend"));
        for_range_into_each::<u8>(&mut [&mut [], &mut []], 0, 4, Grain::ONE, 4, |_, _| panic!("nothing to lend"));
    }

    #[test]
    fn units_with_a_state_share_no_more_states_than_threads() {
        let _busy = busy();
        for budget in [1, 2, 3, 8] {
            for _ in 0..rounds(50, 2) {
                let made = AtomicUsize::new(0);
                let hits: Vec<AtomicU64> = (0..500).map(|_| AtomicU64::new(0)).collect();
                let states = for_units_with(
                    hits.len(),
                    budget,
                    || {
                        made.fetch_add(1, Ordering::Relaxed);
                        Vec::new()
                    },
                    |seen: &mut Vec<usize>, i| {
                        hits[i].fetch_add(1, Ordering::Relaxed);
                        seen.push(i);
                    },
                );
                assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
                // Every state made comes back, and between them they saw
                // every unit once.
                assert_eq!(states.len(), made.load(Ordering::Relaxed));
                assert!((1..=budget).contains(&states.len()), "{} states on {budget} threads", states.len());
                let mut seen: Vec<usize> = states.into_iter().flatten().collect();
                seen.sort_unstable();
                assert!(seen.iter().copied().eq(0..hits.len()));
            }
        }
    }

    #[test]
    fn each_unit_is_lent_its_blocks_of_the_buffer() {
        let _busy = busy();
        // A buffer of rows of 12 bytes, tiled by units 5, 4 and 3 bytes
        // wide and 3 rows tall, the last row of units a row shorter.
        let (stride, rows) = (12usize, 8usize);
        let widths = [5usize, 4, 3];
        let mut units = Vec::new();
        for top in (0..rows).step_by(3) {
            let mut left = 0;
            for w in widths {
                units.push(vec![Block { at: top * stride + left, run: w, rows: 3.min(rows - top) }]);
                left += w;
            }
        }
        for budget in [1, 2, 3, 8] {
            for _ in 0..rounds(50, 2) {
                let mut buf = vec![0u8; stride * rows];
                assert!(for_units_into_blocks(&mut buf, stride, &units, budget, |i, blocks| {
                    blocks.for_runs(|run| run.fill(i as u8 + 1));
                }));
                for (i, unit) in units.iter().enumerate() {
                    let b = unit[0];
                    for row in 0..b.rows {
                        let at = b.at + row * stride;
                        assert!(buf[at..at + b.run].iter().all(|&v| v == i as u8 + 1), "unit {i} row {row}");
                    }
                }
            }
        }
    }

    #[test]
    fn blocks_that_do_not_fit_are_refused() {
        let mut buf = vec![0u8; 40];
        let never = |_: usize, _: &mut Blocks<'_>| unreachable!("a refused call runs nothing");
        let one = |b: Block| vec![vec![b]];
        // Past the buffer's end, past the row's end, and with no rows to lie in.
        assert!(!for_units_into_blocks(&mut buf, 10, &one(Block { at: 0, run: 10, rows: 5 }), 2, never));
        assert!(!for_units_into_blocks(&mut buf, 10, &one(Block { at: 6, run: 5, rows: 1 }), 2, never));
        assert!(!for_units_into_blocks(&mut buf, 0, &one(Block { at: 0, run: 1, rows: 1 }), 2, never));
        assert!(!for_units_into_blocks(&mut buf, 10, &one(Block { at: usize::MAX, run: 2, rows: 2 }), 2, never));
        // Sharing a byte between units, and between the blocks of one unit.
        let apart = [Block { at: 0, run: 5, rows: 4 }, Block { at: 5, run: 5, rows: 4 }];
        let shared = [Block { at: 0, run: 5, rows: 4 }, Block { at: 34, run: 3, rows: 1 }];
        assert!(for_units_into_blocks(&mut buf, 10, &[vec![apart[0]], vec![apart[1]]], 2, |_, _| {}));
        assert!(!for_units_into_blocks(&mut buf, 10, &[vec![shared[0]], vec![shared[1]]], 2, never));
        assert!(!for_units_into_blocks(&mut buf, 10, &[shared.to_vec()], 2, never));
        // Blocks of nothing lie anywhere and are never run.
        assert!(for_units_into_blocks(&mut buf, 10, &one(Block { at: 99, run: 0, rows: 7 }), 2, |_, blocks| {
            blocks.for_runs(|_| unreachable!("no run of no bytes"));
            assert!(blocks.whole().is_none());
        }));
    }

    #[test]
    fn a_unit_whose_runs_follow_one_another_is_one_slice() {
        let mut buf: Vec<u8> = (0..60).collect();
        // Whole rows, then part of the next row, are one slice.
        let whole = vec![vec![Block { at: 10, run: 10, rows: 3 }, Block { at: 40, run: 4, rows: 1 }]];
        assert!(for_units_into_blocks(&mut buf, 10, &whole, 1, |_, blocks| {
            let all = blocks.whole().expect("one run after another");
            assert_eq!((all[0], all.len()), (10, 34));
            all.fill(0);
        }));
        assert!(buf[10..44].iter().all(|&v| v == 0) && buf[9] == 9 && buf[44] == 44);
        // Part rows one under another are not.
        let parts = vec![vec![Block { at: 2, run: 4, rows: 3 }]];
        assert!(for_units_into_blocks(&mut buf, 10, &parts, 1, |_, blocks| assert!(blocks.whole().is_none())));
    }

    #[test]
    fn a_buffer_cannot_be_lent_in_units_of_nothing() {
        let _busy = busy();
        let mut out = [0u8; 8];
        assert!(panic::catch_unwind(AssertUnwindSafe(|| for_range_into(&mut out, 0, 0, Grain::ONE, 2, |_, _| {}))).is_err());
        assert!(panic::catch_unwind(AssertUnwindSafe(|| for_range_into(&mut out, 4, 4, Grain::ONE, 2, |_, _| {}))).is_err());
        let (mut a, mut b) = ([0u8; 8], [0u8; 9]);
        let unequal = panic::catch_unwind(AssertUnwindSafe(|| {
            for_range_into_each(&mut [&mut a[..], &mut b[..]], 0, 1, Grain::ONE, 2, |_, _| {})
        }));
        assert!(unequal.is_err());
    }

    #[test]
    fn a_panic_while_filling_leaves_the_buffer_whole() {
        let _busy = busy();
        let mut out: Vec<String> = vec![String::from("x"); rounds(2000, 80)];
        let r = panic::catch_unwind(AssertUnwindSafe(|| {
            for_range_into(&mut out, 0, 1, Grain::ONE, 4, |units, part| {
                for s in part.iter_mut() {
                    s.push('y');
                }
                assert!(!units.contains(&40), "the piece with unit 40");
            })
        }));
        assert!(r.is_err());
        assert!(out.iter().all(|s| s == "xy"));
    }

    #[cfg(petunia_pool_counts)]
    #[test]
    fn the_counts_follow_the_calls() {
        let _alone = quiet();
        let claimed = |c: &Counts| c.claims.iter().sum::<u64>();
        let before = counts();
        let n = 5000;
        for_units(n, 4, |_| std::hint::spin_loop());
        let after = counts();
        assert_eq!(after.jobs - before.jobs, 1);
        assert_eq!(claimed(&after) - claimed(&before), n as u64);

        // Eight units that each wait for all eight threads, from a pool
        // asleep. Seven threads are woken or started, each claims one unit,
        // and a thread called beyond those found nothing.
        settle();
        let before = counts();
        let all = Barrier::new(8);
        for_units(8, 8, |_| {
            all.wait();
        });
        settle();
        let after = counts();
        assert_eq!(claimed(&after) - claimed(&before), 8);
        assert_eq!(after.claims[0] - before.claims[0], 1, "the caller's one unit");
        let called = (after.wakes + after.starts) - (before.wakes + before.starts);
        assert!(called >= 7, "{called} threads called");
        assert_eq!(after.came_for_nothing - before.came_for_nothing, called - 7);
    }
}
