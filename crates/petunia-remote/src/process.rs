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
use std::sync::{Mutex, OnceLock, PoisonError};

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
/// Threads that ask while one makes the value wait on a [`Mutex`]. A thread
/// that waits in `OnceLock`, `RwLock`, a channel of the standard library or
/// `std::thread::park` does so on macOS with a semaphore of its own, which a
/// forked child does not inherit. If the thread that forked had ever waited so,
/// its next such wait ends the child.
pub struct PerProcess<T> {
    /// The id of the process `value` belongs to, 0 until one takes it.
    owner: AtomicU32,
    /// Set only under `making`.
    value: OnceLock<T>,
    making: Mutex<()>,
    /// The value of a process forked from the owner, or from a child of it.
    /// Set only under `linking`, and never in the owner.
    next: OnceLock<Box<PerProcess<T>>>,
    linking: Mutex<()>,
}

impl<T> PerProcess<T> {
    /// No value yet in any process.
    pub const fn new() -> Self {
        PerProcess {
            owner: AtomicU32::new(0),
            value: OnceLock::new(),
            making: Mutex::new(()),
            next: OnceLock::new(),
            linking: Mutex::new(()),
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
        let _one = here.making.lock().unwrap_or_else(PoisonError::into_inner);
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
    fn here(&self) -> &Self {
        let this = std::process::id();
        let mut at = self;
        // The owner is written once, before anything is put in `value`, and by
        // the process that will. So a child that finds its parent halfway
        // through making a value passes it by, and never waits for it.
        while let Err(owner) = at.owner.compare_exchange(0, this, Ordering::Relaxed, Ordering::Relaxed)
            && owner != this
        {
            at = match at.next.get() {
                Some(next) => next,
                None => {
                    let _one = at.linking.lock().unwrap_or_else(PoisonError::into_inner);
                    at.next.get_or_init(Box::default)
                }
            };
        }
        at
    }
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
        let mut at = Some(self);
        let mut other = this;
        while let Some(v) = at {
            other = other.wrapping_add(1);
            let _ = v.owner.compare_exchange(this, other, Ordering::Relaxed, Ordering::Relaxed);
            at = v.next.get().map(|next| &**next);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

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
}
