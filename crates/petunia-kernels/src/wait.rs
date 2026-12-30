// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A value made once and a lock for reading, whose waits a forked process
//! survives.
//!
//! A thread that waits in `OnceLock`, `RwLock`, a channel of the standard
//! library, `std::thread::scope` or `std::thread::park` does so on macOS with
//! a semaphore of its own, which a forked process does not inherit. If the
//! thread that forked had ever waited so, its next such wait ends the child.
//! `Mutex`, `Condvar` and joining a thread wait another way, and what is here
//! waits only on a `Mutex`. Reading a value that is there costs what it does
//! with the types of the standard library.

use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError};

/// Lock `mutex`, whatever a thread that panicked with it did.
fn lock(mutex: &Mutex<()>) -> MutexGuard<'_, ()> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A value made by its first use, as in an `OnceLock`.
pub struct OnceValue<T> {
    /// Set only under `making`, so that no thread waits in it.
    value: OnceLock<T>,
    making: Mutex<()>,
}

impl<T> OnceValue<T> {
    /// No value yet.
    pub const fn new() -> Self {
        OnceValue { value: OnceLock::new(), making: Mutex::new(()) }
    }

    /// The value, if it is made.
    #[inline]
    pub fn get(&self) -> Option<&T> {
        self.value.get()
    }

    /// The value, made by `make` when there is none. One thread makes it, and
    /// others that ask meanwhile wait for it. `make` must not ask for it.
    #[inline]
    pub fn get_or_init(&self, make: impl FnOnce() -> T) -> &T {
        match self.value.get() {
            Some(value) => value,
            None => self.make(make),
        }
    }

    #[cold]
    fn make(&self, make: impl FnOnce() -> T) -> &T {
        let _one = lock(&self.making);
        self.value.get_or_init(make)
    }
}

impl<T> Default for OnceValue<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for OnceValue<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("OnceValue").field(&self.get()).finish()
    }
}

/// A value many threads read at once and one changes, as in an `RwLock`.
///
/// A thread that finds it being changed sleeps until that is done. One that
/// changes it lets the readers it finds finish without sleeping, so a reader
/// must be brief with it.
#[derive(Default)]
pub struct Shared<T> {
    /// Locked for writing only under `writing`, and never waited for.
    value: RwLock<T>,
    writing: Mutex<()>,
}

/// A [`Shared`] value while one thread may change it.
pub struct Writing<'a, T> {
    // Let go before the turn, so that a thread the turn wakes finds it free.
    value: RwLockWriteGuard<'a, T>,
    _turn: MutexGuard<'a, ()>,
}

impl<T> Shared<T> {
    /// A lock around `value`.
    pub const fn new(value: T) -> Self {
        Shared { value: RwLock::new(value), writing: Mutex::new(()) }
    }

    /// The value, to read.
    #[inline]
    pub fn read(&self) -> RwLockReadGuard<'_, T> {
        loop {
            match self.value.try_read() {
                Ok(value) => return value,
                Err(TryLockError::Poisoned(value)) => return value.into_inner(),
                Err(TryLockError::WouldBlock) => drop(lock(&self.writing)),
            }
        }
    }

    /// The value, to change.
    pub fn write(&self) -> Writing<'_, T> {
        let turn = lock(&self.writing);
        loop {
            match self.value.try_write() {
                Ok(value) => return Writing { value, _turn: turn },
                Err(TryLockError::Poisoned(value)) => return Writing { value: value.into_inner(), _turn: turn },
                Err(TryLockError::WouldBlock) => std::thread::yield_now(),
            }
        }
    }
}

impl<T> Deref for Writing<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.value
    }
}

impl<T> DerefMut for Writing<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.value
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    const ROUNDS: usize = if cfg!(miri) { 5 } else { 300 };

    #[test]
    fn one_thread_makes_a_value_for_all() {
        for _ in 0..ROUNDS {
            let (value, made) = (OnceValue::new(), AtomicUsize::new(0));
            assert_eq!(value.get(), None);
            std::thread::scope(|s| {
                for _ in 0..4 {
                    s.spawn(|| assert_eq!(*value.get_or_init(|| made.fetch_add(1, Ordering::Relaxed) + 7), 7));
                }
            });
            assert_eq!((value.get(), made.into_inner()), (Some(&7), 1));
        }
    }

    #[test]
    fn a_value_whose_maker_panicked_is_made_by_the_next() {
        let value = OnceValue::new();
        assert!(std::panic::catch_unwind(|| *value.get_or_init(|| panic!("no value"))).is_err());
        assert_eq!(*value.get_or_init(|| 3), 3);
    }

    /// Every reader sees both halves of a change, and no change is lost.
    #[test]
    fn readers_see_whole_changes() {
        let both = Shared::new((0usize, 0usize));
        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| {
                    for _ in 0..ROUNDS {
                        let mut now = both.write();
                        now.0 += 1;
                        std::hint::spin_loop();
                        now.1 += 1;
                    }
                });
                s.spawn(|| {
                    for _ in 0..ROUNDS {
                        let now = both.read();
                        assert_eq!(now.0, now.1);
                    }
                });
            }
        });
        assert_eq!(*both.read(), (2 * ROUNDS, 2 * ROUNDS));
    }

    #[test]
    fn a_lock_outlives_a_panic() {
        let value = Shared::new(1);
        let broken = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _held = value.write();
            panic!("while writing");
        }));
        assert!(broken.is_err());
        *value.write() += 1;
        assert_eq!(*value.read(), 2);
    }
}
