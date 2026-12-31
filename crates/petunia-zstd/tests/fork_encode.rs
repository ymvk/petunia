// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The first frames of a process, encoded on several threads at once, and a
//! `fork` by one of those threads. On macOS a thread that has waited through
//! the standard library's thread parking cannot wait so again in the child,
//! which the system ends there. So the encoder must not make its threads wait
//! for one another through it.
//!
//! What a process does first it does once, so the test runs itself again as a
//! number of processes, each of which makes one attempt. The one test is in a
//! file of its own, since a child copied while any other thread of a test run
//! starts may be unable to start threads.

#![cfg(all(unix, not(miri)))]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

unsafe extern "C" {
    fn fork() -> i32;
    fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
    fn kill(pid: i32, signal: i32) -> i32;
    fn signal(signal: i32, handler: extern "C" fn(i32)) -> usize;
    fn _exit(code: i32) -> !;
}

const WNOHANG: i32 = 1;
const SIGKILL: i32 = 9;

/// The variable that tells a process it is one attempt, and which.
const ATTEMPT: &str = "PETUNIA_ZSTD_FORK_ATTEMPT";

/// Ends a child that the system would end, with no report of a crash.
extern "C" fn ended(signal: i32) {
    // SAFETY: ends the child without running anything else.
    unsafe { _exit(signal) }
}

/// Data whose frame has sequences, coded with the predefined tables or not.
fn data() -> Vec<u8> {
    (0..6000u32).map(|k| (k % 7 + (k / 97) % 5) as u8).collect()
}

fn round_trips(data: &[u8]) -> bool {
    let frame = petunia_zstd::encode(data, 1, false);
    petunia_zstd::decode_to_vec(&frame, data.len()).is_ok_and(|back| back == data)
}

/// Wait for a value that another thread is making, as a thread of the
/// standard library waits.
fn waits() -> bool {
    let value = std::sync::OnceLock::new();
    let entered = AtomicBool::new(false);
    std::thread::scope(|s| {
        let other = s.spawn(|| {
            value.get_or_init(|| {
                entered.store(true, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(5));
                1
            });
        });
        while !entered.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        let sound = *value.get_or_init(|| 2) == 1;
        other.join().unwrap();
        sound
    })
}

/// Encode this process's first frames on eight threads and this one, this one
/// starting `late` spins after the others, then fork: the child encodes, and
/// waits as a thread of the standard library waits. The system ends it there
/// if this thread waited so for another's first frame.
fn attempt(late: usize) {
    let data = data();
    let (go, ready) = (AtomicBool::new(false), AtomicUsize::new(0));
    std::thread::scope(|s| {
        let others: Vec<_> = (0..8)
            .map(|_| {
                s.spawn(|| {
                    ready.fetch_add(1, Ordering::SeqCst);
                    while !go.load(Ordering::Acquire) {
                        std::hint::spin_loop();
                    }
                    assert!(round_trips(&data));
                })
            })
            .collect();
        while ready.load(Ordering::SeqCst) < 8 {
            std::thread::yield_now();
        }
        go.store(true, Ordering::Release);
        for _ in 0..late {
            std::hint::spin_loop();
        }
        assert!(round_trips(&data));
        for other in others {
            other.join().unwrap();
        }
    });
    // SAFETY: the child waits for a thread of its own and leaves with `_exit`,
    // so it never returns into this process's state.
    let child = unsafe { fork() };
    assert!(child >= 0, "no process was made");
    if child == 0 {
        // Illegal instruction, trap, abort, bus error (7 on Linux, 10 on
        // macOS) and segmentation fault.
        for fatal in [4, 5, 6, 7, 10, 11] {
            // SAFETY: `ended` does nothing but end the process.
            unsafe { signal(fatal, ended) };
        }
        let sound = round_trips(&data) && waits();
        // SAFETY: ends the child without running anything else.
        unsafe { _exit(if sound { 0 } else { 1 }) };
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

#[test]
fn threads_that_encoded_first_at_once_can_wait_in_a_child() {
    if let Ok(late) = std::env::var(ATTEMPT) {
        return attempt(late.parse().expect("a number of spins"));
    }
    let this = std::env::current_exe().expect("the test's own path");
    let failed: Vec<usize> = (0..48)
        .map(|k| 40 * k)
        .filter(|late| {
            let run = std::process::Command::new(&this)
                .args(["--exact", "threads_that_encoded_first_at_once_can_wait_in_a_child", "--test-threads", "1"])
                .env(ATTEMPT, late.to_string())
                .output()
                .expect("the test runs again");
            !run.status.success()
        })
        .collect();
    assert!(failed.is_empty(), "attempts that failed, by their spins: {failed:?}");
}
