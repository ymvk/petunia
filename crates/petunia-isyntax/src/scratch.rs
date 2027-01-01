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
use std::ops::{Deref, DerefMut};

/// The most a thread keeps, in bytes.
const KEEP_BYTES: usize = 8 << 20;

/// The most buffers a thread keeps. A read holds four at once at most.
const KEEP_COUNT: usize = 12;

thread_local! {
    static KEPT: RefCell<Vec<Plane>> = const { RefCell::new(Vec::new()) };
}

/// Samples from the start of a cache line on.
///
/// The wavelet moves 32 bytes at a time, and in a buffer that starts 16 bytes
/// off, as an allocation may, half of those moves touch two lines. A tile walk
/// then took 3% longer.
#[derive(Default)]
pub(crate) struct Plane {
    held: Vec<i32>,
    /// Where in `held` the samples start.
    at: usize,
}

impl Plane {
    /// Samples a cache line holds.
    const LINE: usize = 64 / size_of::<i32>();

    /// The most samples a plane can be made of, which leaves room for the line
    /// that aligns them.
    pub(crate) const MOST: usize = isize::MAX as usize / size_of::<i32>() - Self::LINE;

    /// `n` zeros.
    pub(crate) fn zeroed(n: usize) -> Self {
        let held = vec![0; n + Self::LINE];
        Plane { at: Self::first_line(&held), held }
    }

    /// Make it at least `n` long. What it holds may move.
    fn grow(&mut self, n: usize) {
        if self.len() < n {
            self.held.resize(n + Self::LINE, 0);
            self.at = Self::first_line(&self.held);
        }
    }

    fn first_line(held: &[i32]) -> usize {
        held.as_ptr().align_offset(64).min(Self::LINE)
    }
}

impl Deref for Plane {
    type Target = [i32];
    fn deref(&self) -> &[i32] {
        &self.held[self.at..]
    }
}

impl DerefMut for Plane {
    fn deref_mut(&mut self) -> &mut [i32] {
        &mut self.held[self.at..]
    }
}

/// A buffer at least `n` long whose first `n` elements the caller writes
/// before it reads them.
///
/// It is the shortest kept buffer that is long enough, else the longest kept
/// one grown to `n`, so only the part past its old length is zeroed, else a
/// new one.
pub(crate) fn take(n: usize) -> Plane {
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
    v.grow(n);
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
pub(crate) fn give(v: Plane) {
    let bytes = |v: &Plane| v.held.len() * size_of::<i32>();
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
        // Nothing was kept, so this one is new and no longer than one made for
        // sixteen samples.
        assert!(take(16).len() <= 16 + Plane::LINE);
    }

    #[test]
    fn a_plane_starts_on_a_cache_line_however_it_was_made() {
        let on_a_line = |p: &Plane| p.as_ptr().align_offset(64) == 0;
        let mut kept = Vec::new();
        for n in (0..60).map(|i| 1 + i * 37) {
            // The small allocations between shift where the next one starts.
            kept.push(vec![0u8; 24 + n % 5 * 16]);
            let new = Plane::zeroed(n);
            assert!(on_a_line(&new) && new.len() >= n, "a new plane of {n}");
            let mut grown = take(n);
            assert!(on_a_line(&grown) && grown.len() >= n, "a plane taken for {n}");
            grown.grow(3 * n);
            assert!(on_a_line(&grown) && grown.len() >= 3 * n, "a plane grown to {}", 3 * n);
            give(grown);
        }
    }
}
