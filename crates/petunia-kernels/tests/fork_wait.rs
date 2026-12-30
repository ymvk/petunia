// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Waits in a process forked by a thread that has waited before. On macOS the
//! types of the standard library end the child there. The one test is in a
//! process of its own, since a child copied while any other thread of a test
//! run starts may be unable to start threads.

#![cfg(all(unix, not(miri)))]

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use petunia_kernels::wait::{OnceValue, Shared};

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

/// Call `wait` while another thread is inside `held`, which lets go a while
/// after it is entered.
fn while_held(held: impl FnOnce(&dyn Fn()) + Send, wait: impl FnOnce()) {
    let entered = AtomicBool::new(false);
    let hold = || {
        entered.store(true, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(5));
    };
    std::thread::scope(|s| {
        let other = s.spawn(|| held(&hold));
        while !entered.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        wait();
        other.join().unwrap();
    });
}

/// Wait for a value another thread makes, for one another thread changes, and
/// to change it.
fn waits() -> bool {
    let value = OnceValue::new();
    let make = |hold: &dyn Fn()| {
        value.get_or_init(|| {
            hold();
            1
        });
    };
    while_held(make, || assert_eq!(*value.get_or_init(|| 2), 1));

    let shared = Shared::new(0);
    let change = |hold: &dyn Fn()| {
        let mut now = shared.write();
        hold();
        *now += 1;
    };
    while_held(change, || assert_eq!(*shared.read(), 1));
    while_held(change, || *shared.write() += 1);
    *shared.read() == 3 && *value.get_or_init(|| 2) == 1
}

#[test]
fn a_thread_that_waited_can_wait_in_a_child() {
    assert!(waits());
    // SAFETY: the child waits for threads of its own and leaves with `_exit`,
    // so it never returns into this process's state.
    let child = unsafe { fork() };
    assert!(child >= 0, "no process was made");
    if child == 0 {
        for fatal in [4, 5, 6, 10, 11] {
            // SAFETY: `ended` does nothing but end the process.
            unsafe { signal(fatal, ended) };
        }
        let code = if waits() { 0 } else { 1 };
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
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(status, 0, "the child, by its wait status");
}
