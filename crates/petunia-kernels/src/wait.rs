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
//! waits only on the first two. Reading a value that is there costs what it
//! does with the types of the standard library.

use std::ops::{Deref, DerefMut};
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError};
use std::time::{Duration, Instant};

/// Lock `mutex`, whatever a thread that panicked with it did.
fn lock(mutex: &Mutex<()>) -> MutexGuard<'_, ()> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `mutex` locked, or `None` when another thread holds it.
fn try_lock(mutex: &Mutex<()>) -> Option<MutexGuard<'_, ()>> {
    match mutex.try_lock() {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(guard)) => Some(guard.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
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
/// A thread that finds it being changed sleeps until that is done, and one
/// that is to change it sleeps until the readers it finds have let go. Readers
/// that come meanwhile wait for the change, so readers that keep coming do
/// not keep it waiting. A thread that reads the value must not ask for it
/// again before it lets go, since a change may be waiting for it.
pub struct Shared<T> {
    /// Locked for writing only under `writing`, and never waited for.
    value: RwLock<T>,
    writing: Mutex<()>,
    readers: Readers,
}

/// How a change waits for the threads that read a [`Shared`] value.
struct Readers {
    /// Whether the thread that holds `writing` is waiting for the readers to
    /// finish. Set and cleared under `writing`.
    waiting: AtomicBool,
    /// Held by that thread from its look at the value to its sleep, and for a
    /// moment by a reader that has let go and is about to wake it.
    door: Mutex<()>,
    left: Condvar,
    /// The looks taken and the sleeps begun by all changes so far.
    #[cfg(test)]
    counts: (AtomicUsize, AtomicUsize),
}

/// How many looks a change takes at a value that is being read before it
/// sleeps, yielding the processor after each. A reader is mostly done before a
/// thread could have gone to sleep and been woken.
const LOOKS: usize = 32;

/// How long a change sleeps at least before it looks again without having been
/// woken. In the tests that is long enough to tell a wake-up that was lost.
const PATIENCE: Duration = Duration::from_millis(if cfg!(all(test, not(miri))) { 20_000 } else { 1 });

/// How long a reader tries to get the door before it takes the thread that
/// holds it for one that is not there. Longer than a thread that lost its
/// processor mostly waits to get it back.
const DOOR: Duration = Duration::from_millis(if cfg!(all(test, not(miri))) { 500 } else { 20 });

/// A [`Shared`] value while this thread may read it.
#[must_use = "the value is let go of at once"]
pub struct Reading<'a, T> {
    // Let go before the look for a change that waits.
    value: RwLockReadGuard<'a, T>,
    _leaving: Leaving<'a>,
}

/// Wakes a change that waits for the readers, when dropped.
struct Leaving<'a>(&'a Readers);

/// A [`Shared`] value while one thread may change it.
pub struct Writing<'a, T> {
    // Let go before the turn, so that a thread the turn wakes finds it free.
    value: RwLockWriteGuard<'a, T>,
    _turn: MutexGuard<'a, ()>,
}

impl<T> Shared<T> {
    /// A lock around `value`.
    pub const fn new(value: T) -> Self {
        let readers = Readers {
            waiting: AtomicBool::new(false),
            door: Mutex::new(()),
            left: Condvar::new(),
            #[cfg(test)]
            counts: (AtomicUsize::new(0), AtomicUsize::new(0)),
        };
        Shared { value: RwLock::new(value), writing: Mutex::new(()), readers }
    }

    /// The value, to read.
    #[inline]
    pub fn read(&self) -> Reading<'_, T> {
        loop {
            // A reader that came while a change waits for the readers before
            // it would make it wait longer, and with enough of them for good.
            // The flag only keeps readers from overtaking, so a reader that
            // misses it by a moment does no harm.
            if !self.readers.waiting.load(Ordering::Relaxed) {
                match self.value.try_read() {
                    Ok(value) => return Reading { value, _leaving: Leaving(&self.readers) },
                    Err(TryLockError::Poisoned(value)) => {
                        return Reading { value: value.into_inner(), _leaving: Leaving(&self.readers) };
                    }
                    Err(TryLockError::WouldBlock) => {}
                }
            }
            drop(lock(&self.writing));
        }
    }

    /// The value, to change.
    pub fn write(&self) -> Writing<'_, T> {
        let turn = lock(&self.writing);
        let value = match self.try_write() {
            Some(value) => value,
            None => self.after_the_readers(),
        };
        Writing { value, _turn: turn }
    }

    /// The value locked for a change, or `None` while a thread reads it. For
    /// the thread that holds `writing`.
    fn try_write(&self) -> Option<RwLockWriteGuard<'_, T>> {
        match self.value.try_write() {
            Ok(value) => Some(value),
            Err(TryLockError::Poisoned(value)) => Some(value.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// The value locked for a change once the threads reading it have let go,
    /// for the thread that holds `writing`.
    ///
    /// A reader lets go of the value, looks at `waiting`, and when that is set
    /// takes the door and wakes this thread. This thread holds the door from
    /// its look at the value until it sleeps. So either that look finds the
    /// value let go of, or the reader gets the door once this thread sleeps.
    ///
    /// That leaves a reader that finds `waiting` not set yet while this thread
    /// still finds the value held. Only a fence between the reader's two steps
    /// would rule it out, and every read would pay for it. Such a reader looked
    /// before this thread began to yield, so it is seen to let go long before
    /// the last of those looks. Were it not, this thread would wake by itself
    /// after as long a sleep as the wait had lasted.
    #[cold]
    fn after_the_readers(&self) -> RwLockWriteGuard<'_, T> {
        let Readers { waiting, door, left, .. } = &self.readers;
        waiting.store(true, Ordering::Relaxed);
        let began = Instant::now();
        let mut looks = 0;
        let value = loop {
            // A reader about to wake this thread may hold the door. In a
            // forked process it may be one that is not there to leave it, so
            // this thread looks again and does not wait for the door.
            let door = if looks < LOOKS { None } else { try_lock(door) };
            if let Some(value) = self.try_write() {
                break value;
            }
            looks += 1;
            #[cfg(test)]
            self.readers.count(door.is_some());
            match door {
                Some(door) => drop(left.wait_timeout(door, began.elapsed().max(PATIENCE))),
                None => std::thread::yield_now(),
            }
        };
        // With the value locked, readers sleep on `writing` by themselves.
        waiting.store(false, Ordering::Relaxed);
        value
    }
}

impl Readers {
    /// Wake the change that waits, for a reader that has let go.
    ///
    /// The door is free but for moments. In a forked process it may be held
    /// for good by a thread that is not there, so the reader goes on without
    /// it after a while. The change then misses this call at worst, and wakes
    /// by itself.
    #[cold]
    #[inline(never)]
    fn wake(&self) {
        let until = Instant::now() + DOOR;
        while try_lock(&self.door).is_none() && Instant::now() < until {
            std::thread::yield_now();
        }
        self.left.notify_one();
    }

    #[cfg(test)]
    fn count(&self, sleeps: bool) {
        self.counts.0.fetch_add(1, Ordering::Relaxed);
        self.counts.1.fetch_add(usize::from(sleeps), Ordering::Relaxed);
        if sleeps {
            // More time for a reader to leave between the look and the sleep.
            std::thread::yield_now();
        }
    }
}

impl Drop for Leaving<'_> {
    #[inline]
    fn drop(&mut self) {
        if self.0.waiting.load(Ordering::Relaxed) {
            self.0.wake();
        }
    }
}

impl<T: Default> Default for Shared<T> {
    fn default() -> Self {
        Shared::new(T::default())
    }
}

impl<T> Deref for Reading<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        &self.value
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
    use super::*;

    const ROUNDS: usize = if cfg!(miri) { 5 } else { 300 };

    /// Add one to `value`, and say whether that was done without waiting for a
    /// wake-up that never came. In Miri a reader may miss the flag.
    #[must_use]
    fn change(value: &Shared<usize>) -> bool {
        let began = Instant::now();
        *value.write() += 1;
        cfg!(miri) || began.elapsed() < PATIENCE / 2
    }

    /// The looks taken and the sleeps begun for changes of `value`.
    fn counts(value: &Shared<usize>) -> (usize, usize) {
        let (looks, sleeps) = &value.readers.counts;
        (looks.load(Ordering::Relaxed), sleeps.load(Ordering::Relaxed))
    }

    /// Change `value` while another thread reads it, which does `leave` with it
    /// once `ready` says so, or after a long time in which it did not.
    fn change_among(
        value: &Shared<usize>,
        ready: impl Fn() -> bool + Sync,
        leave: impl FnOnce(Reading<'_, usize>) + Send,
    ) {
        let reading = AtomicBool::new(false);
        std::thread::scope(|s| {
            let reader = s.spawn(|| {
                let now = value.read();
                reading.store(true, Ordering::Release);
                let until = Instant::now() + PATIENCE.max(Duration::from_secs(5)) / 5;
                while !ready() && Instant::now() < until {
                    std::thread::sleep(Duration::from_millis(1));
                }
                leave(now);
            });
            while !reading.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            let woken = change(value);
            let _ = reader.join();
            assert!(woken, "a wake-up was lost");
        });
    }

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

    /// Readers that each let go for a moment only, so that some reader holds
    /// the value nearly all the time. A change must not wait until none does
    /// by chance.
    #[test]
    fn a_change_gets_its_turn_among_readers_that_come_without_pause() {
        let value = Shared::new(0usize);
        let (reading, over, changed) = (AtomicUsize::new(0), AtomicBool::new(false), AtomicBool::new(false));
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let until = Instant::now() + Duration::from_secs(if cfg!(miri) { 20 } else { 3 });
                    while !changed.load(Ordering::Relaxed) && Instant::now() < until {
                        let now = value.read();
                        reading.fetch_add(1, Ordering::Relaxed);
                        for _ in 0..if cfg!(miri) { 20 } else { 20_000 } {
                            std::hint::spin_loop();
                        }
                        drop(now);
                    }
                    over.store(true, Ordering::Relaxed);
                });
            }
            while reading.load(Ordering::Relaxed) < 8 {
                std::thread::yield_now();
            }
            *value.write() += 1;
            // Before any reader gave up, or the change only got in once
            // readers stopped coming.
            assert!(!over.load(Ordering::Relaxed), "the change waited for the readers to stop coming");
            changed.store(true, Ordering::Relaxed);
        });
        assert_eq!(*value.read(), 1);
    }

    #[test]
    fn a_change_sleeps_while_a_reader_goes_on() {
        let value = Shared::new(0);
        change_among(
            &value,
            || counts(&value).1 > 0,
            |_now| std::thread::sleep(Duration::from_millis(100)),
        );
        assert_eq!(*value.read(), 1);
        // One sleep, or a few when something else ends it. With no wake-up a
        // change sleeps for a millisecond, two, four and so on.
        let (looks, _) = counts(&value);
        assert!(looks < LOOKS + 30, "{looks} looks");
    }

    /// A reader that leaves about when the change goes to sleep, a little
    /// earlier or later each time.
    #[test]
    fn a_reader_that_leaves_as_the_change_falls_asleep_wakes_it() {
        let (value, held, over) = (Shared::new(0), AtomicUsize::new(0), AtomicBool::new(false));
        let until = Instant::now() + Duration::from_millis(500);
        let going_on = || !over.load(Ordering::Relaxed);
        std::thread::scope(|s| {
            s.spawn(|| {
                for round in 1.. {
                    let now = value.read();
                    let before = counts(&value).0;
                    held.store(round, Ordering::Release);
                    while going_on() && counts(&value).0 < before + LOOKS - 1 {
                        std::hint::spin_loop();
                    }
                    (0..round * 61 % 512).for_each(|_| std::hint::spin_loop());
                    drop(now);
                    while going_on() && *value.read() < round {
                        std::thread::yield_now();
                    }
                    if !going_on() {
                        return;
                    }
                }
            });
            let mut round = 0;
            let woken = loop {
                round += 1;
                while held.load(Ordering::Acquire) < round {
                    std::thread::yield_now();
                }
                let woken = change(&value);
                if !woken || Instant::now() > until || cfg!(miri) && round == 5 {
                    break woken;
                }
            };
            over.store(true, Ordering::Relaxed);
            assert!(woken, "a wake-up was lost in round {round}");
        });
    }

    /// Several readers that hold the value for longer than a change looks for
    /// it, and leave one after another while it sleeps.
    #[test]
    fn a_change_waits_for_every_reader() {
        let (value, over) = (Shared::new(0), AtomicUsize::new(0));
        let rounds = ROUNDS / 5;
        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| {
                    let woken = (0..rounds).all(|_| change(&value));
                    over.fetch_add(1, Ordering::Relaxed);
                    assert!(woken, "a wake-up was lost");
                });
            }
            for reader in 0..4u64 {
                let (value, over) = (&value, &over);
                s.spawn(move || {
                    let mut wait = reader;
                    while over.load(Ordering::Relaxed) < 2 {
                        let now = value.read();
                        let was = *now;
                        wait = (wait * 5 + 3) % 64;
                        std::thread::sleep(Duration::from_micros(wait * 32));
                        assert_eq!(*now, was);
                        drop(now);
                    }
                });
            }
        });
        assert_eq!(*value.read(), 2 * rounds);
    }

    #[test]
    fn a_reader_that_panics_lets_the_change_in() {
        let value = Shared::new(0);
        change_among(&value, || counts(&value).1 > 0, |_now| panic!("while reading"));
        assert_eq!(*value.read(), 1);
        assert!(change(&value));
        assert_eq!(*value.read(), 2);
    }

    /// In a forked process the door may be held by a thread that is not there.
    #[test]
    fn a_door_held_for_good_holds_up_nobody() {
        let value = Shared::new(0);
        let _held = lock(&value.readers.door);
        for round in 1..3 {
            let looked = || counts(&value).0 > round * (LOOKS + 5);
            change_among(&value, looked, |now| drop(now));
        }
        assert_eq!((*value.read(), counts(&value).1), (2, 0));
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
