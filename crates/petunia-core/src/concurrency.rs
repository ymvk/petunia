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
//! [`set_num_threads`] replaces "every core" as the process-wide default, and
//! so does `PETUNIA_NUM_THREADS` when it is set to a positive number. They
//! are for a caller that cannot reach [`pin`], such as a Python program, or
//! one that must keep petunia to a fixed number of threads. The variable is
//! read once, on first use.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

pub use petunia_kernels::pool::{blocked, cores};

thread_local! {
    static BUDGET: Cell<Budget> = const { Cell::new(Budget::Ambient) };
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
    static DEFAULT: OnceLock<usize> = OnceLock::new();
    match CHOSEN.load(Ordering::Relaxed) {
        0 => *DEFAULT
            .get_or_init(|| threads_from(std::env::var("PETUNIA_NUM_THREADS").ok().as_deref()).unwrap_or_else(cores)),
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
    let _restore = Restore::set(Budget::Pinned(n.max(1)));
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
    let _restore = Restore::set(Budget::Walk { share, walk: walk.max(share) });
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
}

impl UnitThreads {
    pub(crate) fn new(units: usize, budget: usize) -> Self {
        UnitThreads { units, budget: budget.max(1), begun: AtomicUsize::new(0) }
    }

    /// The threads of the unit that starts now, for units that start in no
    /// known order.
    pub(crate) fn next(&self) -> usize {
        self.of(self.begun.fetch_add(1, Ordering::Relaxed))
    }

    /// The threads of a unit that `before` others started ahead of.
    pub(crate) fn of(&self, before: usize) -> usize {
        if self.units.saturating_sub(before) < self.budget { self.budget } else { 1 }
    }
}

/// This thread's budget as it was, put back when dropped, so a panic that a
/// pool thread survives does not leave the setting behind.
struct Restore(Budget);

impl Restore {
    fn set(budget: Budget) -> Self {
        Restore(BUDGET.with(|b| b.replace(budget)))
    }
}

impl Drop for Restore {
    fn drop(&mut self) {
        BUDGET.with(|b| b.set(self.0));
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
        assert_eq!([few.next(), few.next(), few.next()], [8, 8, 8]);
        let many = UnitThreads::new(10, 4);
        let given: Vec<usize> = (0..10).map(|_| many.next()).collect();
        assert_eq!(given, [1, 1, 1, 1, 1, 1, 1, 4, 4, 4]);
        assert_eq!(UnitThreads::new(5, 1).next(), 1);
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
