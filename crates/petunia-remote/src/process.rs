// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! [`PerProcess`], a value a forked process does not take from its parent.

use std::convert::Infallible;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError, TryLockError};

use petunia_core::concurrency::blocked;

/// A value of which each process that uses it makes its own.
///
/// A forked child has a copy of its parent's memory and none of its threads
/// but the one that forked. A runtime in that memory runs nothing, so a request
/// handed to it is never answered, and a lock another thread held is never
/// released. The child therefore makes a value for itself, and its parent's is
/// neither used nor dropped there. A drop could wait for such a lock, or close
/// a connection the parent still uses.
///
/// A process is known by its id, which costs a system call each time the value
/// is reached.
///
/// Threads that ask while one makes the value wait on a [`Mutex`] that only
/// threads of their own process lock. A thread
/// that waits in `OnceLock`, `RwLock`, a channel of the standard library or
/// `std::thread::park` does so on macOS with a semaphore of its own, which a
/// forked child does not inherit. If the thread that forked had ever waited so,
/// its next such wait ends the child.
///
/// No process waits for what a thread of another began. A child may be forked
/// while another thread of its parent is anywhere in here, and what that
/// thread was doing is never finished in the child's memory. So a thread first
/// writes the id of its process, in one step, on what it is about to make. A
/// process that finds the id of another on something unfinished passes it by,
/// and holds no lock that a thread of another process may have locked.
pub struct PerProcess<T> {
    /// The id of the process `value` belongs to, 0 until one takes it.
    owner: AtomicU32,
    /// Set only under `making`.
    value: OnceLock<T>,
    /// Locked only by threads of the owner.
    making: Mutex<()>,
    /// Where a process forked from the owner, or from a child of it, keeps
    /// its value. The first place serves every such process, each in its own
    /// copy of this memory. The others are for a child forked while a thread
    /// of its parent was filling the one before, which neither the child nor
    /// a process forked from it can then use.
    heirs: [Heir<T>; HEIRS],
}

/// How many places a value has for those of forked processes. A place after
/// the first is used only by a process forked at the moment its parent first
/// reached the value, so all are used only when that happened as many
/// generations in a row.
const HEIRS: usize = 4;

/// A place for the value of the processes forked from the owner of another.
struct Heir<T> {
    /// The id of the process that fills `next`, 0 until one takes that on.
    by: AtomicU32,
    /// Set only by the thread that wrote `by`, so no thread waits in it.
    next: OnceLock<Box<PerProcess<T>>>,
}

impl<T> PerProcess<T> {
    /// No value yet in any process.
    pub const fn new() -> Self {
        PerProcess {
            owner: AtomicU32::new(0),
            value: OnceLock::new(),
            making: Mutex::new(()),
            heirs: [const { Heir { by: AtomicU32::new(0), next: OnceLock::new() } }; HEIRS],
        }
    }

    /// `value` in this process, and none yet in its children.
    pub fn with(value: T) -> Self {
        let mut made = Self::new();
        made.owner = AtomicU32::new(std::process::id());
        made.value = OnceLock::from(value);
        made
    }

    /// The value of this process, if it has made one.
    pub fn get(&self) -> Option<&T> {
        self.here().value.get()
    }

    /// The value of this process, made by `make` when there is none. One
    /// thread makes it, and others that ask meanwhile wait for it.
    ///
    /// # Errors
    ///
    /// What `make` returns, in which case nothing is kept.
    pub fn get_or_try_init<E>(&self, make: impl FnOnce() -> Result<T, E>) -> Result<&T, E> {
        let here = self.here();
        if let Some(value) = here.value.get() {
            return Ok(value);
        }
        let _one = match here.making.try_lock() {
            Ok(one) => one,
            Err(TryLockError::Poisoned(one)) => one.into_inner(),
            // Another thread is making the value, which may take as long as
            // an answer from the network. The work this thread would have
            // done meanwhile may go to another.
            Err(TryLockError::WouldBlock) => waiting(|| here.making.lock().unwrap_or_else(PoisonError::into_inner)),
        };
        if let Some(value) = here.value.get() {
            return Ok(value);
        }
        let value = make()?;
        Ok(here.value.get_or_init(|| value))
    }

    /// [`PerProcess::get_or_try_init`] with a `make` that cannot fail.
    pub fn get_or_init(&self, make: impl FnOnce() -> T) -> &T {
        match self.get_or_try_init(|| Ok::<T, Infallible>(make())) {
            Ok(value) => value,
        }
    }

    /// Whether a process this one was forked from has a value here.
    pub fn inherited(&self) -> bool {
        let owner = self.owner.load(Ordering::Acquire);
        owner != 0 && owner != std::process::id()
    }

    /// Where this process keeps its value.
    ///
    /// # Panics
    ///
    /// As [`PerProcess::heir`].
    fn here(&self) -> &Self {
        let this = std::process::id();
        let mut at = self;
        // The owner is written once, before anything is put in `value`, and by
        // the process that will. So a child that finds its parent halfway
        // through making a value passes it by, and never waits for it.
        while let Err(owner) = at.owner.compare_exchange(0, this, Ordering::Relaxed, Ordering::Relaxed)
            && owner != this
        {
            at = at.heir(this);
        }
        at
    }

    /// Where the processes forked from the owner keep their values, the
    /// process `this` being one of them.
    ///
    /// # Panics
    ///
    /// When a thread was filling each of the places as the next process was
    /// forked, [`HEIRS`] generations in a row.
    fn heir(&self, this: u32) -> &Self {
        for heir in &self.heirs {
            match heir.by.compare_exchange(0, this, Ordering::Relaxed, Ordering::Relaxed) {
                // This thread alone fills the place, and waits for nobody.
                Ok(_) => return heir.next.get_or_init(Box::default),
                // Another thread of this process is filling it, which takes
                // as long as setting the memory aside.
                Err(by) if by == this => loop {
                    if let Some(next) = heir.next.get() {
                        return next;
                    }
                    std::thread::yield_now();
                },
                // A process this one descends from took it on. If the place
                // is empty, the thread that would have filled it is not in
                // this process, and it stays empty here.
                Err(_) => {
                    if let Some(next) = heir.next.get() {
                        return next;
                    }
                }
            }
        }
        panic!("a process was forked while its parent first reached a value kept for each process, {HEIRS} generations in a row");
    }
}

/// Run `wait`, in which this thread only waits for another or for the
/// network, and tell the pool so, whose work another thread may then do in
/// its place.
pub(crate) fn waiting<R>(wait: impl FnOnce() -> R) -> R {
    #[cfg(test)]
    WAITS.with(|n| n.set(n.get() + 1));
    blocked(wait)
}

#[cfg(test)]
thread_local! {
    /// How often this thread went through [`waiting`].
    pub(crate) static WAITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl<T> Default for PerProcess<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Drop for PerProcess<T> {
    fn drop(&mut self) {
        let owner = *self.owner.get_mut();
        if owner != 0 && owner != std::process::id() {
            std::mem::forget(self.value.take());
        }
    }
}

#[cfg(test)]
impl<T> PerProcess<T> {
    /// Leave this process as a child of the one it was, so that what it made
    /// of the value so far is another's from here on.
    pub(crate) fn fork(&self) {
        let this = std::process::id();
        // No process has this id while this one runs.
        let parent = this ^ (1 << 31);
        let _ = self.owner.compare_exchange(this, parent, Ordering::Relaxed, Ordering::Relaxed);
        for heir in &self.heirs {
            let _ = heir.by.compare_exchange(this, parent, Ordering::Relaxed, Ordering::Relaxed);
            if let Some(next) = heir.next.get() {
                next.fork();
            }
        }
    }

    /// [`PerProcess::fork`] twice, the second time while a thread of the
    /// first child is on its way to that child's value and has taken on a
    /// place for it that it has not filled.
    pub(crate) fn fork_amid_first_use(&self) {
        self.fork();
        let mut at = self;
        'walk: loop {
            for heir in &at.heirs {
                match heir.next.get() {
                    Some(next) => {
                        at = next;
                        continue 'walk;
                    }
                    None if heir.by.load(Ordering::Relaxed) == 0 => {
                        heir.by.store(std::process::id(), Ordering::Relaxed);
                        break 'walk;
                    }
                    None => {}
                }
            }
            panic!("every place is taken");
        }
        self.fork();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;

    #[test]
    fn a_process_keeps_the_value_it_made() {
        let v = PerProcess::new();
        assert!(v.get().is_none() && !v.inherited());
        assert_eq!(v.get_or_try_init(|| Err("no")), Err("no"));
        assert_eq!(*v.get_or_init(|| 7), 7);
        assert_eq!(*v.get_or_init(|| 8), 7);
        assert!(!v.inherited());
        assert_eq!(PerProcess::with(3).get(), Some(&3));
    }

    /// Every thread that asks at once gets the one value, in a process that
    /// makes it first and in a child of one.
    #[test]
    fn one_thread_makes_it_for_all() {
        for _ in 0..200 {
            let v = PerProcess::with(0);
            v.fork();
            let made = AtomicU32::new(0);
            std::thread::scope(|s| {
                for _ in 0..4 {
                    s.spawn(|| assert_eq!(*v.get_or_init(|| made.fetch_add(1, Ordering::Relaxed) + 1), 1));
                }
            });
            assert_eq!(made.into_inner(), 1);
        }
    }

    #[test]
    fn a_child_makes_its_own_and_leaves_its_parents_alone() {
        let made: Vec<Arc<u32>> = (0..4).map(Arc::new).collect();
        let v = PerProcess::with(Arc::clone(&made[0]));
        for own in &made[1..] {
            v.fork();
            assert!(v.inherited());
            assert!(v.get().is_none(), "the parent's is not this process's");
            v.get_or_init(|| Arc::clone(own));
            assert_eq!(v.get(), Some(own));
        }
        drop(v);
        let held: Vec<usize> = made.iter().map(Arc::strong_count).collect();
        assert_eq!(held, [2, 2, 2, 1], "a process drops what it made and nothing it inherited");
    }

    /// The value of this process, asked for on a thread that is given up
    /// after a while, so that a wait that never ends fails the test.
    fn asked(v: &Arc<PerProcess<u32>>, make: u32) -> Option<u32> {
        let (tell, told) = mpsc::channel();
        let v = Arc::clone(v);
        std::thread::spawn(move || tell.send(*v.get_or_init(|| make)));
        told.recv_timeout(Duration::from_secs(20)).ok()
    }

    /// A child forked while another thread of its parent was on its way to
    /// the parent's own value has in its memory whatever that thread had
    /// begun. It waits for none of it, and neither does a child forked from
    /// it at the same moment of its own life.
    #[test]
    fn a_child_forked_amid_its_parents_first_use_makes_its_own() {
        let v = Arc::new(PerProcess::with(0));
        for generation in 1..=3 {
            // The parent made a value, and its child was forked on its own
            // way to one.
            v.fork_amid_first_use();
            assert_eq!(asked(&v, generation), Some(generation), "generation {generation} waits for a thread it has not got");
            assert_eq!(v.get(), Some(&generation));
        }
        // None of them got as far as a value.
        let v = Arc::new(PerProcess::with(0));
        for _ in 1..HEIRS {
            v.fork_amid_first_use();
        }
        assert_eq!(asked(&v, 9), Some(9));
        assert_eq!(asked(&v, 10), Some(9));
    }

    /// With every place taken by a thread that is gone, the process is told
    /// so where it would otherwise wait for ever.
    #[test]
    #[should_panic(expected = "generations in a row")]
    fn the_places_for_forked_processes_run_out_loudly() {
        let v = PerProcess::with(0);
        for _ in 0..HEIRS {
            v.fork_amid_first_use();
        }
        v.get();
    }

    /// A thread that finds another making the value waits for it, and says
    /// that it only waits.
    #[test]
    fn a_thread_that_waits_for_the_value_says_so() {
        for patience in [50, 200, 1000, 5000] {
            let v = Arc::new(PerProcess::new());
            let (making, released) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
            let maker = {
                let (v, making, released) = (Arc::clone(&v), Arc::clone(&making), Arc::clone(&released));
                std::thread::spawn(move || {
                    *v.get_or_init(|| {
                        making.store(true, Ordering::Release);
                        while !released.load(Ordering::Acquire) {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        7
                    })
                })
            };
            while !making.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            let waiter = {
                let v = Arc::clone(&v);
                std::thread::spawn(move || {
                    let before = WAITS.with(std::cell::Cell::get);
                    (*v.get_or_init(|| 8), WAITS.with(std::cell::Cell::get) - before)
                })
            };
            // Long enough for the waiter to find the value being made, on
            // any but a machine that is busy with something else.
            std::thread::sleep(Duration::from_millis(patience));
            released.store(true, Ordering::Release);
            assert_eq!(maker.join().unwrap(), 7);
            let (value, waits) = waiter.join().unwrap();
            assert_eq!(value, 7);
            if waits == 1 {
                return;
            }
            assert_eq!(waits, 0);
        }
        panic!("a thread waited for the value without saying so");
    }

    /// A thread that finds the value there, or nobody making it, does not.
    #[test]
    fn a_thread_that_does_not_wait_says_nothing() {
        let v = PerProcess::new();
        let before = WAITS.with(std::cell::Cell::get);
        assert_eq!(*v.get_or_init(|| 7), 7);
        assert_eq!(*v.get_or_init(|| 8), 7);
        assert_eq!(WAITS.with(std::cell::Cell::get), before);
    }
}
