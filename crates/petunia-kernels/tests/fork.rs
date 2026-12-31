// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The pool in a forked process, as a Python program that loads data in
//! worker processes makes. The one test is in a process of its own, since a
//! child copied while any other thread of a test run starts may be unable to
//! start threads.

#![cfg(all(unix, not(miri)))]

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use petunia_kernels::pool::{for_units, forked, team};

unsafe extern "C" {
    fn fork() -> i32;
    fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
    fn kill(pid: i32, signal: i32) -> i32;
    fn signal(signal: i32, handler: extern "C" fn(i32)) -> usize;
    fn _exit(code: i32) -> !;
}

const WNOHANG: i32 = 1;
const SIGKILL: i32 = 9;

/// Ends a child that the system would end, with no report of a crash.
extern "C" fn ended(signal: i32) {
    // SAFETY: ends the child without running anything else.
    unsafe { _exit(signal) }
}

/// Whether two pieces of one call run at once, which takes a pool thread.
fn two_at_once() -> bool {
    let here = AtomicUsize::new(0);
    let deadline = Instant::now() + Duration::from_secs(5);
    for_units(2, 2, |_| {
        here.fetch_add(1, Ordering::SeqCst);
        while here.load(Ordering::SeqCst) < 2 && Instant::now() < deadline {
            std::thread::yield_now();
        }
    });
    Instant::now() < deadline
}

/// How a child that runs [`two_at_once`] ends. Zero is well.
fn in_a_child() -> i32 {
    in_a_child_that(two_at_once, Duration::from_secs(20))
}

/// How a child that runs `f` ends, killed if it takes longer than `limit`.
/// Zero is well, with `f` true.
fn in_a_child_that(f: impl FnOnce() -> bool, limit: Duration) -> i32 {
    // SAFETY: the child runs work on its own pool and leaves with `_exit`, so
    // it never returns into this process's state.
    let child = unsafe { fork() };
    assert!(child >= 0, "no process was made");
    if child == 0 {
        for fatal in [4, 5, 6, 10, 11] {
            // SAFETY: `ended` does nothing but end the process.
            unsafe { signal(fatal, ended) };
        }
        let code = if f() { 0 } else { 1 };
        // SAFETY: ends the child without running anything else.
        unsafe { _exit(code) };
    }
    let (mut status, began) = (-1, Instant::now());
    // SAFETY: `status` is a live integer, and the child is this process's.
    while unsafe { waitpid(child, &mut status, WNOHANG) } == 0 {
        if began.elapsed() > limit {
            // SAFETY: the child has not been waited for, so the number is its.
            unsafe {
                kill(child, SIGKILL);
                waitpid(child, &mut status, 0);
            }
            return status;
        }
        std::thread::sleep(Duration::from_micros(100));
    }
    status
}

#[test]
fn a_forked_child_gets_a_pool_of_its_own() {
    // Before this process has a pool, and with every thread of it asleep.
    assert_eq!(in_a_child(), 0, "a child of a process that has no pool");
    assert!(two_at_once());
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(in_a_child(), 0, "a child of an idle process");
    assert_eq!(in_a_child_that(forked, Duration::from_secs(20)), 0, "a child that knows it is one");
    assert!(!forked());

    // A child that has made no call yet has no pool, and a thread it starts
    // has kept nothing for a fork. The child of that thread is the first to
    // look at what a forking thread keeps.
    let forks_on_a_new_thread = || std::thread::spawn(in_a_child).join().is_ok_and(|end| end == 0);
    assert_eq!(in_a_child_that(forks_on_a_new_thread, Duration::from_secs(40)), 0, "a child of a new thread of a child");

    // Right after calls that start threads, some of them not yet at work.
    for threads in 3..12 {
        for_units(threads, threads, |_| std::hint::spin_loop());
        assert_eq!(in_a_child(), 0, "a child made while threads of the pool start, {threads} wanted");
    }

    // Right after the first call of a process, whose threads all start then.
    // A child has no pool yet, so its first call is one. Later and later
    // forks meet the threads at each step of starting.
    for trial in 0..1000 {
        let first_call_then_fork = || {
            for_units(16, 16, |_| std::hint::spin_loop());
            let forks = Instant::now() + Duration::from_nanos(trial * 200);
            while Instant::now() < forks {
                std::hint::spin_loop();
            }
            in_a_child() == 0
        };
        assert_eq!(in_a_child_that(first_call_then_fork, Duration::from_secs(60)), 0, "a child of a process at its first call");
    }

    // From inside a piece, with a thread at every seat of its team. The child
    // has none of those threads, so its own calls have the team's room.
    let (here, ended) = (AtomicUsize::new(0), AtomicBool::new(false));
    let child = AtomicI32::new(-1);
    team(4, || {
        for_units(4, 4, |_| {
            let last = here.fetch_add(1, Ordering::SeqCst) == 3;
            if last {
                child.store(in_a_child(), Ordering::SeqCst);
                ended.store(true, Ordering::SeqCst);
            }
            while !ended.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
            assert!(!last || two_at_once(), "the parent's team is as it was");
        });
    });
    assert_eq!(child.into_inner(), 0, "a child made inside a call");

    // While other threads keep the queue locked.
    let (stop, calls) = (AtomicBool::new(false), AtomicUsize::new(0));
    std::thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    for_units(8, 3, |_| std::hint::spin_loop());
                    calls.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
        while calls.load(Ordering::Relaxed) < 100 {
            std::thread::yield_now();
        }
        let ends: Vec<i32> = (0..40).map(|_| in_a_child()).take_while(|&end| end == 0).collect();
        stop.store(true, Ordering::Relaxed);
        assert_eq!(ends.len(), 40, "children of a busy process that ended well before one did not");
    });
}
