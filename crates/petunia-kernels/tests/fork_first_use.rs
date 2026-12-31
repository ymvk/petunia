// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Forks of a process whose threads all made their first call here at once.
//!
//! What is worked out once per process, the number of cores and the pool's
//! handlers for a fork, must not make a thread wait for another that is at
//! it. On macOS a thread that has waited so in the standard library ends a
//! forked child at its next such wait, and anywhere a child copied while the
//! other thread was still at it would wait for good. The one test is in a
//! process of its own, since a child copied while any other thread of a test
//! run starts may be unable to start threads.

#![cfg(all(unix, not(miri)))]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use petunia_kernels::pool::{cores, for_units};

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

/// How a child that runs `f` ends, killed after twenty seconds. Zero is
/// well, with `f` true.
fn in_a_child(f: impl FnOnce() -> bool) -> i32 {
    // SAFETY: the child leaves with `_exit`, so it never returns into this
    // process's state.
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
        if began.elapsed() > Duration::from_secs(20) {
            // SAFETY: the child has not been waited for, so the number is its.
            unsafe {
                kill(child, SIGKILL);
                waitpid(child, &mut status, 0);
            }
            return status;
        }
        std::thread::sleep(Duration::from_micros(200));
    }
    status
}

/// Run `first` on this thread and on seven others, all let go at once by a
/// ninth, so that this one is as likely as any to find another at it. The
/// threads are joined, which is no wait of the kind that harms a child.
fn all_at_once(first: fn()) {
    let (ready, go) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicBool::new(false)));
    let others: Vec<_> = (0..7)
        .map(|_| {
            let (ready, go) = (Arc::clone(&ready), Arc::clone(&go));
            std::thread::spawn(move || {
                ready.fetch_add(1, Ordering::SeqCst);
                while !go.load(Ordering::Relaxed) {
                    std::hint::spin_loop();
                }
                first();
            })
        })
        .collect();
    let starter = {
        let (ready, go) = (Arc::clone(&ready), Arc::clone(&go));
        std::thread::spawn(move || {
            while ready.load(Ordering::SeqCst) < 7 {
                std::thread::yield_now();
            }
            std::thread::sleep(Duration::from_millis(1));
            go.store(true, Ordering::Relaxed);
        })
    };
    while !go.load(Ordering::Relaxed) {
        std::hint::spin_loop();
    }
    first();
    for thread in others.into_iter().chain([starter]) {
        thread.join().unwrap();
    }
}

/// A wait of the kind a forked child does not survive on macOS when the
/// thread that forked had waited so before.
fn waits() -> bool {
    std::thread::park_timeout(Duration::from_millis(2));
    true
}

#[test]
fn threads_that_start_together_leave_a_child_able_to_wait() {
    let firsts: [(&str, fn()); 2] = [
        ("the number of cores", || {
            cores();
        }),
        ("the pool", || for_units(2, 2, |_| ())),
    ];
    for (what, first) in firsts {
        // Each try in a process that has made no call yet.
        for _ in 0..40 {
            let end = in_a_child(|| {
                all_at_once(first);
                in_a_child(waits) == 0 && cores() >= 1
            });
            assert_eq!(end, 0, "a child of threads that asked for {what} at once");
        }
    }
}
