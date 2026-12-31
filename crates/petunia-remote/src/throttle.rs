// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! An adaptive cap on the requests one source keeps in flight.
//!
//! A server that sheds load answers what it will not serve with 503 or 429,
//! and many limit the rate of requests rather than their number, so no fixed
//! cap suits every server. The window here starts at the configured cap and
//! adapts as a congestion window does. A refusal halves it, and a window's
//! worth of answers grows it by one. Refusals of requests sent before the last
//! cut are one burst and cut it once. So when a server refuses, the requests
//! queue for a narrower window, the rate falls to what the server takes, and
//! it climbs back as the server allows.

use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

/// The shared window, behind one lock.
pub(crate) struct Throttle {
    state: Mutex<State>,
    freed: Condvar,
    max: usize,
}

struct State {
    window: usize,
    in_flight: usize,
    /// Answers since the window last grew.
    served: usize,
    /// Bumped by each cut, so refusals of requests already in flight at the
    /// cut do not cut it again.
    generation: u64,
}

/// One request's place in the window, given back when it is dropped.
pub(crate) struct Slot {
    throttle: Arc<Throttle>,
    generation: u64,
}

impl Throttle {
    /// The window, whatever a thread that panicked with it did. Every change
    /// under the lock is whole, and a place is given back in a `drop`, where
    /// a second panic would end the process.
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A window of `max` requests, which it starts at and never exceeds.
    pub(crate) fn new(max: usize) -> Arc<Throttle> {
        let max = max.max(1);
        Arc::new(Throttle {
            state: Mutex::new(State { window: max, in_flight: 0, served: 0, generation: 0 }),
            freed: Condvar::new(),
            max,
        })
    }

    /// Wait for a place in the window.
    pub(crate) fn acquire(self: &Arc<Self>) -> Slot {
        let mut state = self.state();
        while state.in_flight >= state.window {
            state = self.freed.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        state.in_flight += 1;
        Slot { throttle: Arc::clone(self), generation: state.generation }
    }

    /// A place in the window if one is free now, for a request that may be
    /// skipped instead of waiting.
    pub(crate) fn try_acquire(self: &Arc<Self>) -> Option<Slot> {
        let mut state = self.state();
        if state.in_flight >= state.window {
            return None;
        }
        state.in_flight += 1;
        Some(Slot { throttle: Arc::clone(self), generation: state.generation })
    }

    /// The current window.
    #[cfg(test)]
    fn window(&self) -> usize {
        self.state().window
    }
}

impl Slot {
    /// The server answered this request.
    pub(crate) fn served(self) {
        let throttle = &self.throttle;
        let mut state = throttle.state();
        state.served += 1;
        if state.served >= state.window && state.window < throttle.max {
            state.window += 1;
            state.served = 0;
            throttle.freed.notify_one();
        }
    }

    /// The server refused this request as more than it would take.
    pub(crate) fn refused(self) {
        let mut state = self.throttle.state();
        if self.generation == state.generation {
            state.window = (state.window / 2).max(1);
            state.served = 0;
            state.generation += 1;
        }
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let mut state = self.throttle.state();
        state.in_flight = state.in_flight.saturating_sub(1);
        self.throttle.freed.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_bounds_the_requests_in_flight() {
        let throttle = Throttle::new(2);
        let a = throttle.acquire();
        let _b = throttle.acquire();
        assert!(throttle.try_acquire().is_none(), "a full window has no place");
        drop(a);
        assert!(throttle.try_acquire().is_some(), "a returned place is free again");
    }

    #[test]
    fn one_burst_of_refusals_halves_the_window_once() {
        let throttle = Throttle::new(16);
        let burst: Vec<Slot> = (0..8).map(|_| throttle.acquire()).collect();
        for slot in burst {
            slot.refused();
        }
        assert_eq!(throttle.window(), 8, "eight refusals from one burst are one cut");
        throttle.acquire().refused();
        assert_eq!(throttle.window(), 4, "a request sent after the cut cuts again");
    }

    #[test]
    fn answers_grow_the_window_back_one_window_at_a_time() {
        let throttle = Throttle::new(4);
        throttle.acquire().refused();
        throttle.acquire().refused();
        assert_eq!(throttle.window(), 1);
        throttle.acquire().served();
        assert_eq!(throttle.window(), 2, "one answer fills a window of one");
        throttle.acquire().served();
        assert_eq!(throttle.window(), 2);
        throttle.acquire().served();
        assert_eq!(throttle.window(), 3);
        for _ in 0..20 {
            throttle.acquire().served();
        }
        assert_eq!(throttle.window(), 4, "the window never passes its start");
    }

    #[test]
    fn a_waiting_request_takes_the_place_another_gives_back() {
        let throttle = Throttle::new(1);
        let held = throttle.acquire();
        let waiter = {
            let throttle = Arc::clone(&throttle);
            std::thread::spawn(move || throttle.acquire().served())
        };
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(!waiter.is_finished(), "the window is full");
        drop(held);
        waiter.join().unwrap();
    }

    /// A thread that panics with the window locked takes no request after it
    /// down with it, and none of the places it had given out is lost.
    #[test]
    fn the_window_outlives_a_thread_that_panicked_with_it() {
        let throttle = Throttle::new(2);
        let held = throttle.acquire();
        let panicked = {
            let throttle = Arc::clone(&throttle);
            std::thread::spawn(move || {
                let _state = throttle.state.lock().unwrap();
                panic!("with the window locked");
            })
        };
        assert!(panicked.join().is_err());
        assert!(throttle.state.is_poisoned());
        let second = throttle.acquire();
        assert!(throttle.try_acquire().is_none(), "the window is still two");
        second.served();
        held.refused();
        assert_eq!(throttle.window(), 1);
        assert!(throttle.try_acquire().is_some());
    }
}
