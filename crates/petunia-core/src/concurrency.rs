// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A per-thread budget for inner parallelism.
//!
//! Two layers of the pipeline can each use threads. Tile iteration
//! ([`crate::Image::par_tiles`]) runs one thread per tile, and a codec can fan
//! out per code-block inside a single tile. Nesting them oversubscribes the
//! machine, so a reader asks [`inner_parallelism`] how many threads a nested
//! decode may use. The answer is every core normally, and `1` inside a
//! `par_tiles` worker that has already claimed them. Codecs take the number as
//! an argument and never depend on this module.
//!
//! A read or a walk that has fewer tiles left to start than threads gives a
//! tile the whole budget, since a thread with no tile of its own can help
//! decode another's. The threads at work never pass the budget all the same
//! (see [`petunia_kernels::pool::team`]).
//!
//! Some codecs can only split a tile by doing part of its work twice. They ask
//! [`inner_parallelism_at_cost`], which counts the tiles that share the
//! threads and says when the split pays.
//!
//! [`set_num_threads`] replaces "every core" as the process-wide default, and
//! so does `PETUNIA_NUM_THREADS` when it is set to a positive number. They
//! are for a caller that cannot reach [`pin`], such as a Python program, or
//! one that must keep petunia to a fixed number of threads. The variable is
//! read once, on first use.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

pub use petunia_kernels::pool::{blocked, cores, forked};

thread_local! {
    static BUDGET: Cell<Budget> = const { Cell::new(Budget::Ambient) };
    /// How many units the threads of `BUDGET` are for, this thread's and those
    /// that run beside it.
    static SHARING: Cell<usize> = const { Cell::new(1) };
}

/// What this thread may use.
#[derive(Clone, Copy)]
enum Budget {
    /// Nothing is set, and callers use the process default.
    Ambient,
    /// An explicit cap on nested work.
    Pinned(usize),
    /// One worker of a `par_tiles` walk of `walk` threads, holding `share`
    /// of them.
    Walk { share: usize, walk: usize },
}

/// The thread budget for a nested, per-tile decode on this thread.
///
/// Returns the process default normally ([`num_threads`]), and the worker's
/// share while a `par_tiles` worker is running. That is `1`, so tile-level and
/// codec-level parallelism don't stack, until the walk has fewer tiles left to
/// start than threads.
pub fn inner_parallelism() -> usize {
    match BUDGET.with(Cell::get) {
        Budget::Ambient => num_threads(),
        Budget::Pinned(n) | Budget::Walk { share: n, .. } => n,
    }
}

/// [`inner_parallelism`] for a decode whose parts take `cost` times the work
/// of the whole between them, as when each has to find where it starts.
///
/// That is `1` unless enough threads have nothing else to do. Two tiles on
/// eight threads are worth splitting at half again the work, and four tiles on
/// four threads are not, as every thread has one.
pub fn inner_parallelism_at_cost(cost: f32) -> usize {
    let threads = inner_parallelism();
    if SHARING.with(Cell::get) as f32 * cost <= threads as f32 { threads } else { 1 }
}

/// What [`set_num_threads`] was last given, or zero.
static CHOSEN: AtomicUsize = AtomicUsize::new(0);

/// Set how many threads a call may use when it names no number of its own,
/// for the whole process and from the next call on. Zero goes back to the
/// default, `PETUNIA_NUM_THREADS` or else every core.
///
/// It suits a process that is one of several on the machine, such as a worker
/// that loads training data. Eight workers that each use every core get in
/// each other's way.
///
/// ```
/// use petunia_core::concurrency::{num_threads, set_num_threads};
///
/// set_num_threads(4);
/// assert_eq!(num_threads(), 4);
/// set_num_threads(0);
/// assert!(num_threads() >= 1);
/// ```
pub fn set_num_threads(n: usize) {
    CHOSEN.store(n, Ordering::Relaxed);
}

/// How many threads a call may use when it names no number of its own. That
/// is what [`set_num_threads`] set, or else `PETUNIA_NUM_THREADS` when it
/// holds a positive number, or else every core.
pub fn num_threads() -> usize {
    match CHOSEN.load(Ordering::Relaxed) {
        0 => default_threads(),
        n => n,
    }
}

/// `PETUNIA_NUM_THREADS` when it holds a positive number, or else every core.
///
/// Threads that ask together before there is an answer each work it out, and
/// all get the one that was kept first. None waits for another, since a
/// forked process may not get past such a wait. On macOS a thread that has
/// waited so and then forks ends its child at the child's next wait of the
/// kind, and anywhere a child copied while another thread was working the
/// answer out would wait for it for good.
fn default_threads() -> usize {
    /// The answer, or zero before there is one.
    static DEFAULT: AtomicUsize = AtomicUsize::new(0);
    match DEFAULT.load(Ordering::Relaxed) {
        0 => {
            let found = threads_from(std::env::var("PETUNIA_NUM_THREADS").ok().as_deref()).unwrap_or_else(cores).max(1);
            match DEFAULT.compare_exchange(0, found, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => found,
                Err(first) => first,
            }
        }
        n => n,
    }
}

/// A positive thread count from an environment value; anything else is no setting.
fn threads_from(value: Option<&str>) -> Option<usize> {
    value?.trim().parse::<usize>().ok().filter(|&n| n > 0)
}

/// The thread budget for work that other threads wait on, such as a value
/// one thread builds on first use while the rest wait for it.
///
/// In a `par_tiles` worker that is the whole walk's budget, since the walk's
/// other workers want the same value and sit idle until it is built. A level
/// decoded whole on first use was otherwise decoded on one thread while the
/// rest of the walk's threads waited. Elsewhere it is [`inner_parallelism`].
pub fn shared_parallelism() -> usize {
    match BUDGET.with(Cell::get) {
        Budget::Walk { walk, .. } => walk,
        Budget::Ambient | Budget::Pinned(_) => inner_parallelism(),
    }
}

/// Run `f` with [`inner_parallelism`] pinned to `n` on this thread, restoring
/// the previous value afterward. Inside `f`, [`shared_parallelism`] is `n`
/// too, so a pin inside a `par_tiles` worker holds for what `f` builds.
pub fn pin<R>(n: usize, f: impl FnOnce() -> R) -> R {
    let _restore = Restore::set(Budget::Pinned(n.max(1)), 1);
    f()
}

/// Run `f` as one worker of a `par_tiles` walk of `walk` threads holding
/// `share` of them, restoring this thread's setting afterward. Inside `f`,
/// [`inner_parallelism`] is `share` and [`shared_parallelism`] is `walk`.
///
/// The setting ends with the call, so it suits a thread that goes on to other
/// work after, such as a pool thread.
pub fn as_walk_worker<R>(share: usize, walk: usize, f: impl FnOnce() -> R) -> R {
    let share = share.max(1);
    let _restore = Restore::set(Budget::Walk { share, walk: walk.max(share) }, 1);
    f()
}

/// How many threads each unit of one call gets for work it splits itself.
///
/// While a thread of the call is free for every unit there is, a unit gets
/// one. Once fewer units are left to start than the call has threads, some
/// thread will find none, so a unit started then gets the whole budget and
/// those threads come to help with it. The call must run in a
/// [`petunia_kernels::pool::team`], which keeps the total to the budget.
pub(crate) struct UnitThreads {
    units: usize,
    budget: usize,
    begun: AtomicUsize,
    /// How many units the call's own budget is for.
    sharing: usize,
}

/// The threads of one unit of a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Share {
    pub(crate) threads: usize,
    /// How many units those threads are for.
    sharing: usize,
}

impl Share {
    /// [`pin`] to the share.
    pub(crate) fn pin<R>(self, f: impl FnOnce() -> R) -> R {
        let _restore = Restore::set(Budget::Pinned(self.threads), self.sharing);
        f()
    }

    /// [`as_walk_worker`] with the share.
    pub(crate) fn as_walk_worker<R>(self, walk: usize, f: impl FnOnce() -> R) -> R {
        let _restore = Restore::set(Budget::Walk { share: self.threads, walk: walk.max(self.threads) }, self.sharing);
        f()
    }
}

impl UnitThreads {
    pub(crate) fn new(units: usize, budget: usize) -> Self {
        UnitThreads { units, budget: budget.max(1), begun: AtomicUsize::new(0), sharing: SHARING.with(Cell::get) }
    }

    /// The threads of the unit that starts now, for units that start in no
    /// known order.
    pub(crate) fn next(&self) -> Share {
        self.of(self.begun.fetch_add(1, Ordering::Relaxed))
    }

    /// The threads of a unit that `before` others started ahead of.
    ///
    /// Units take about as long as each other, so they run in rounds of one to
    /// a thread, and those of the last round share the threads.
    pub(crate) fn of(&self, before: usize) -> Share {
        if self.units.saturating_sub(before) >= self.budget {
            return Share { threads: 1, sharing: 1 };
        }
        let round = self.units.saturating_sub(before - before % self.budget).clamp(1, self.budget);
        Share { threads: self.budget, sharing: self.sharing.saturating_mul(round) }
    }
}

/// This thread's budget as it was, put back when dropped, so a panic that a
/// pool thread survives does not leave the setting behind.
struct Restore(Budget, usize);

impl Restore {
    fn set(budget: Budget, sharing: usize) -> Self {
        Restore(BUDGET.with(|b| b.replace(budget)), SHARING.with(|s| s.replace(sharing)))
    }
}

impl Drop for Restore {
    fn drop(&mut self) {
        BUDGET.with(|b| b.set(self.0));
        SHARING.with(|s| s.set(self.1));
    }
}

/// Pin [`inner_parallelism`] to `n` for the rest of this thread's life.
///
/// There is no restore, so this is for a thread the caller started and owns,
/// such as a writer's encode thread. Pinning such a thread to `1` keeps its
/// decodes single-threaded. A thread that goes on to other work after uses
/// [`pin`] or [`as_walk_worker`].
pub fn enter_worker(n: usize) {
    BUDGET.with(|b| b.set(Budget::Pinned(n.max(1))));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_reports_available_cores() {
        assert!(inner_parallelism() >= 1);
    }

    #[test]
    fn a_unit_gets_every_thread_once_some_have_no_unit() {
        let few = UnitThreads::new(3, 8);
        assert_eq!([few.next().threads, few.next().threads, few.next().threads], [8, 8, 8]);
        let many = UnitThreads::new(10, 4);
        let given: Vec<usize> = (0..10).map(|_| many.next().threads).collect();
        assert_eq!(given, [1, 1, 1, 1, 1, 1, 1, 4, 4, 4]);
        assert_eq!(UnitThreads::new(5, 1).next().threads, 1);
    }

    #[test]
    fn a_split_that_costs_work_waits_for_enough_free_threads() {
        // The threads each unit splits on, at half again the work.
        let given = |units: usize, budget: usize| -> Vec<usize> {
            let shares = UnitThreads::new(units, budget);
            (0..units).map(|i| shares.of(i).pin(|| inner_parallelism_at_cost(1.5))).collect()
        };
        assert_eq!(given(1, 2), [2]);
        assert_eq!(given(2, 8), [8, 8]);
        assert_eq!(given(4, 4), [1; 4], "every thread has a unit");
        assert_eq!(given(6, 8), [1; 6], "two threads are too few to pay for six splits");
        assert_eq!(given(9, 8), [1, 1, 1, 1, 1, 1, 1, 1, 8], "the ninth has all eight to itself");
        assert_eq!(given(11, 4), [1; 11]);
        // Units of a unit share what it shares.
        let inside = UnitThreads::new(2, 8).of(0).pin(|| given(4, 8));
        assert_eq!(inside, [1; 4]);
        assert_eq!(pin(8, || inner_parallelism_at_cost(1.5)), 8, "a pin starts afresh");
    }

    /// Calls nested deep enough multiply the units that share the threads
    /// past any number, which is then as many as can be counted.
    #[test]
    fn units_shared_past_counting_split_nothing() {
        let deep = Share { threads: 8, sharing: usize::MAX / 2 };
        let inner = deep.pin(|| UnitThreads::new(4, 8).of(0));
        assert_eq!(inner, Share { threads: 8, sharing: usize::MAX });
        assert_eq!(inner.pin(|| inner_parallelism_at_cost(1.5)), 1);
    }

    #[test]
    fn only_a_positive_count_sets_the_default() {
        assert_eq!(threads_from(Some("1")), Some(1));
        assert_eq!(threads_from(Some(" 8 ")), Some(8));
        assert_eq!(threads_from(Some("0")), None);
        assert_eq!(threads_from(Some("all")), None);
        assert_eq!(threads_from(None), None);
    }

    #[test]
    fn a_walk_worker_shares_the_walk_budget_until_pinned() {
        as_walk_worker(1, 8, || {
            assert_eq!(inner_parallelism(), 1);
            assert_eq!(shared_parallelism(), 8);
            pin(2, || assert_eq!(shared_parallelism(), 2));
            assert_eq!(shared_parallelism(), 8);
        });
        assert_eq!(shared_parallelism(), inner_parallelism());
    }

    #[test]
    fn a_walk_worker_scope_restores_after_a_panic() {
        let outer = (inner_parallelism(), shared_parallelism());
        let r = std::panic::catch_unwind(|| {
            as_walk_worker(2, 8, || {
                assert_eq!((inner_parallelism(), shared_parallelism()), (2, 8));
                panic!("in the worker");
            })
        });
        assert!(r.is_err());
        assert_eq!((inner_parallelism(), shared_parallelism()), outer);
    }

    #[test]
    fn pin_caps_and_restores() {
        let outer = inner_parallelism();
        pin(1, || {
            assert_eq!(inner_parallelism(), 1);
            // Nesting restores the inner value on exit.
            pin(4, || assert_eq!(inner_parallelism(), 4));
            assert_eq!(inner_parallelism(), 1);
        });
        assert_eq!(inner_parallelism(), outer);
    }
}
