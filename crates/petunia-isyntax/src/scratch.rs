// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Sample buffers a thread keeps between reads.
//!
//! A read rebuilds each component through two `i32` planes, each about the
//! size of the region at its largest scale. Allocating them per read would zero
//! every one of them as it grows, so a thread keeps the buffers a read gives
//! back, up to [`KEEP_BYTES`], and the next read takes them as they were left.
//! The buffers belong to the thread, not to a handle, and last as long as it.
//! Only a read that rebuilds its components on the calling thread uses them.
//!
//! A buffer only grows. [`take`] hands out one at least `n` long, and the caller
//! works on its first `n` elements, which hold whatever the last user left
//! there. Debug builds and `--cfg petunia_poison_reuse` fill those elements
//! with a value that changes per call, so a read that uses an element before
//! writing it decodes differently each time.

use std::cell::RefCell;

/// The most a thread keeps, in bytes.
const KEEP_BYTES: usize = 8 << 20;

/// The most buffers a thread keeps. A read holds four at once at most.
const KEEP_COUNT: usize = 12;

thread_local! {
    static KEPT: RefCell<Vec<Vec<i32>>> = const { RefCell::new(Vec::new()) };
}

/// A buffer at least `n` long whose first `n` elements the caller writes
/// before it reads them.
///
/// It is the shortest kept buffer that is long enough, else the longest kept
/// one grown to `n`, so only the part past its old length is zeroed, else a
/// new one.
pub(crate) fn take(n: usize) -> Vec<i32> {
    let kept = KEPT
        .try_with(|k| {
            let mut k = k.try_borrow_mut().ok()?;
            let fits = (0..k.len()).filter(|&i| k[i].len() >= n).min_by_key(|&i| k[i].len());
            let pick = fits.or_else(|| (0..k.len()).max_by_key(|&i| k[i].len()))?;
            Some(k.swap_remove(pick))
        })
        .ok()
        .flatten();
    let mut v = kept.unwrap_or_default();
    if v.len() < n {
        v.resize(n, 0);
    }
    #[cfg(any(debug_assertions, petunia_poison_reuse))]
    {
        use std::sync::atomic::{AtomicI32, Ordering};
        static CALLS: AtomicI32 = AtomicI32::new(0);
        let seed = CALLS.fetch_add(1, Ordering::Relaxed) & 1023;
        v[..n].fill(0x2000_0000 + seed);
    }
    v
}

/// Keep `v` for a later [`take`] on this thread, or free it when it is larger
/// than [`KEEP_BYTES`]. To make room, the shortest kept buffers go first.
pub(crate) fn give(v: Vec<i32>) {
    let bytes = |v: &Vec<i32>| v.len() * size_of::<i32>();
    if v.is_empty() || bytes(&v) > KEEP_BYTES {
        return;
    }
    let _ = KEPT.try_with(|k| {
        let Ok(mut k) = k.try_borrow_mut() else { return };
        let mut held: usize = k.iter().map(bytes).sum();
        while held + bytes(&v) > KEEP_BYTES || k.len() >= KEEP_COUNT {
            let Some(short) = (0..k.len()).min_by_key(|&i| k[i].len()) else { break };
            held -= bytes(&k[short]);
            k.swap_remove(short);
        }
        k.push(v);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_given_buffer_comes_back_without_shrinking() {
        let mut v = take(1000);
        v[..1000].fill(7);
        let ptr = v.as_ptr();
        give(v);
        let w = take(10);
        assert_eq!(w.as_ptr(), ptr);
        assert!(w.len() >= 1000);
        give(w);
    }

    #[test]
    fn a_buffer_over_the_budget_is_not_kept() {
        give(take(KEEP_BYTES / size_of::<i32>() + 1));
        // Nothing was kept, so this one is new and exactly as long as asked.
        assert_eq!(take(16).len(), 16);
    }
}
