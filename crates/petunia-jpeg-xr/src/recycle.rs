// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Per-thread reuse of the large coefficient and sample buffers a JPEG XR
//! decode allocates and drops.
//!
//! Lives outside the `x86_v3_copy!` module set so the baseline and v3 copies
//! share one pool.

use std::cell::RefCell;

/// Fewer elements than this are left to the allocator.
const MIN_LEN: usize = 1 << 10;

/// Maximum buffers kept per thread.
const KEEP_COUNT: usize = 16;

/// Maximum bytes of `i32` buffers kept per thread, sized to hold a full
/// macroblock-plane's coefficient buffers across consecutive tiles.
const KEEP_BYTES: usize = 68 << 20;

thread_local! {
    static I32: RefCell<Vec<Vec<i32>>> = const { RefCell::new(Vec::new()) };
}

fn with_pool<R>(f: impl FnOnce(&mut Vec<Vec<i32>>) -> R) -> Option<R> {
    I32.try_with(|p| p.try_borrow_mut().ok().map(|mut p| f(&mut p)))
        .ok()
        .flatten()
}

fn kept(n: usize) -> Option<Vec<i32>> {
    if n < MIN_LEN {
        return None;
    }
    with_pool(|p| {
        let best = (0..p.len())
            .filter(|&i| p[i].capacity() >= n)
            .min_by_key(|&i| p[i].capacity())?;
        Some(p.swap_remove(best))
    })
    .flatten()
}

/// `n` zeros, reusing a kept buffer when one is large enough.
pub(crate) fn zeroed(n: usize) -> Vec<i32> {
    match kept(n) {
        Some(mut v) => {
            v.clear();
            v.resize(n, 0);
            v
        }
        None => vec![0; n],
    }
}

/// `n` elements for a caller that writes every element before reading any,
/// skipping zero-fill on a reused buffer.
pub(crate) fn overwritten(n: usize) -> Vec<i32> {
    match kept(n) {
        Some(mut v) => {
            v.resize(n, 0);
            #[cfg(debug_assertions)]
            {
                use std::sync::atomic::{AtomicU32, Ordering};
                static CALLS: AtomicU32 = AtomicU32::new(0);
                let seed = CALLS.fetch_add(1, Ordering::Relaxed) % 1024;
                v.fill(0x2000_0000 + seed as i32);
            }
            v
        }
        None => vec![0; n],
    }
}

/// Keep `v` for a later allocation on this thread, or drop it if it is too
/// small or exceeds the per-thread budget.
pub(crate) fn give(v: Vec<i32>) {
    let bytes = |v: &Vec<i32>| v.capacity() * std::mem::size_of::<i32>();
    if v.capacity() < MIN_LEN || bytes(&v) > KEEP_BYTES {
        return;
    }
    with_pool(move |p| {
        let mut held: usize = p.iter().map(bytes).sum();
        while held + bytes(&v) > KEEP_BYTES || p.len() >= KEEP_COUNT {
            let Some(small) = (0..p.len()).min_by_key(|&i| p[i].capacity()) else {
                break;
            };
            if p[small].capacity() >= v.capacity() {
                return;
            }
            held -= bytes(&p[small]);
            p.swap_remove(small);
        }
        p.push(v);
    });
}
