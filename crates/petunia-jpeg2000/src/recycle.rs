// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Per-thread reuse of the large sample buffers a tile decode makes and drops.
//!
//! A tile's decode goes through several planes the size of a component: its
//! subbands' coefficients, their dequantised values, each wavelet level's
//! output and the rounded samples. Freed at the end of every tile, megabytes of
//! them reach the top of the heap at once, and an allocator that gives the top
//! back to the system then faults the same pages in, zeroed, for the next tile:
//! on Linux that cost a JPEG 2000 tile one tenth of its decode. Buffers that go
//! back here are kept for the next tile of the same thread instead.
//!
//! A buffer comes out of [`zeroed`] like `vec![0; n]`, or of [`overwritten`]
//! holding whatever it last held, for a caller that writes every element, and
//! goes back with [`give`]; one never given back is freed as usual. A thread
//! keeps at most [`KEEP_COUNT`] buffers and [`KEEP_BYTES`] of either kind, and
//! none shorter than [`MIN_LEN`].

use std::cell::RefCell;

/// Fewer elements than this are left to the allocator. Small buffers are kept
/// too, since a kept one skips the zeroing a fresh one pays.
const MIN_LEN: usize = 1 << 10;

/// The most buffers of one element type a thread keeps.
const KEEP_COUNT: usize = 64;

/// The most bytes of one element type a thread keeps.
const KEEP_BYTES: usize = 4 << 20;

/// An element type the pool keeps buffers of.
pub(crate) trait Pooled: Copy + Default + 'static {
    fn pool<R>(f: impl FnOnce(&mut Vec<Vec<Self>>) -> R) -> Option<R>;
    /// A value no decode writes, different for each `seed`.
    #[cfg(any(debug_assertions, petunia_poison_reuse))]
    fn poison(seed: u32) -> Self;
}

/// Scratch buffers for HT refinement passes (`z_blk >= 2`), kept per thread so
/// multi-pass HT code-blocks avoid five heap allocations per block.
#[derive(Default)]
pub(crate) struct HtRefineScratch {
    pub mu: Vec<u64>,
    pub sgn: Vec<u8>,
    pub sig: Vec<u8>,
    pub r: Vec<u8>,
    pub z: Vec<u8>,
}

thread_local! {
    static F32: RefCell<Vec<Vec<f32>>> = const { RefCell::new(Vec::new()) };
    static I32: RefCell<Vec<Vec<i32>>> = const { RefCell::new(Vec::new()) };
    static T1: RefCell<Option<(Vec<u64>, Vec<u32>)>> = const { RefCell::new(None) };
    static HT_REF: RefCell<Option<HtRefineScratch>> = const { RefCell::new(None) };
}

pub(crate) fn take_ht_refine() -> HtRefineScratch {
    HT_REF
        .try_with(|c| c.try_borrow_mut().ok().and_then(|mut s| s.take()))
        .ok()
        .flatten()
        .unwrap_or_default()
}

pub(crate) fn give_ht_refine(scratch: HtRefineScratch) {
    let _ = HT_REF.try_with(|c| {
        if let Ok(mut s) = c.try_borrow_mut() {
            *s = Some(scratch);
        }
    });
}

/// Take a thread-local Tier-1 scratch pair `(cols, mag)`, if one is cached.
pub(crate) fn take_t1() -> (Vec<u64>, Vec<u32>) {
    T1.try_with(|c| c.try_borrow_mut().ok().and_then(|mut s| s.take()))
        .ok()
        .flatten()
        .unwrap_or_default()
}

/// Return a Tier-1 scratch pair `(cols, mag)` to this thread's cache.
pub(crate) fn give_t1(cols: Vec<u64>, mag: Vec<u32>) {
    if cols.capacity() == 0 && mag.capacity() == 0 {
        return;
    }
    let _ = T1.try_with(|c| {
        if let Ok(mut s) = c.try_borrow_mut() {
            *s = Some((cols, mag));
        }
    });
}

impl Pooled for f32 {
    fn pool<R>(f: impl FnOnce(&mut Vec<Vec<Self>>) -> R) -> Option<R> {
        F32.try_with(|p| p.try_borrow_mut().ok().map(|mut p| f(&mut p))).ok().flatten()
    }
    #[cfg(any(debug_assertions, petunia_poison_reuse))]
    fn poison(seed: u32) -> Self {
        // Large and finite, so it survives the transforms visibly.
        1.0e7 + seed as f32
    }
}

impl Pooled for i32 {
    fn pool<R>(f: impl FnOnce(&mut Vec<Vec<Self>>) -> R) -> Option<R> {
        I32.try_with(|p| p.try_borrow_mut().ok().map(|mut p| f(&mut p))).ok().flatten()
    }
    #[cfg(any(debug_assertions, petunia_poison_reuse))]
    fn poison(seed: u32) -> Self {
        0x2000_0000 + seed as i32
    }
}

/// `n` zeros, in a kept buffer when one is large enough: the smallest such.
pub(crate) fn zeroed<T: Pooled>(n: usize) -> Vec<T> {
    match kept(n) {
        Some(mut v) => {
            v.clear();
            v.resize(n, T::default());
            v
        }
        None => vec![T::default(); n],
    }
}

/// `n` elements for a caller that writes every one of them before reading
/// any: a kept buffer as it was left, cut or extended to `n`, which skips the
/// pass that zeroes it, or zeros when none is kept.
pub(crate) fn overwritten<T: Pooled>(n: usize) -> Vec<T> {
    match kept(n) {
        Some(mut v) => {
            v.resize(n, T::default());
            // With debug assertions or `--cfg petunia_poison_reuse` the buffer
            // holds a value that changes per call instead, so a caller that
            // reads an element before writing it decodes differently each time.
            #[cfg(any(debug_assertions, petunia_poison_reuse))]
            {
                use std::sync::atomic::{AtomicU32, Ordering};
                static CALLS: AtomicU32 = AtomicU32::new(0);
                let seed = CALLS.fetch_add(1, Ordering::Relaxed) % 1024;
                v.fill(T::poison(seed));
            }
            v
        }
        None => vec![T::default(); n],
    }
}

/// The smallest kept buffer that holds `n` elements, taken out of the pool.
fn kept<T: Pooled>(n: usize) -> Option<Vec<T>> {
    if n < MIN_LEN {
        return None;
    }
    T::pool(|p| {
        let best = (0..p.len()).filter(|&i| p[i].capacity() >= n).min_by_key(|&i| p[i].capacity())?;
        Some(p.swap_remove(best))
    })
    .flatten()
}

/// Keep `v` for a later [`zeroed`] on this thread, or free it when it is small
/// or the thread already keeps enough. A kept buffer makes way for a larger one.
pub(crate) fn give<T: Pooled>(v: Vec<T>) {
    let bytes = |v: &Vec<T>| v.capacity() * std::mem::size_of::<T>();
    if v.capacity() < MIN_LEN || bytes(&v) > KEEP_BYTES {
        return;
    }
    T::pool(move |p| {
        let mut held: usize = p.iter().map(bytes).sum();
        // Make room by dropping the smallest kept buffers, while they are
        // smaller than this one.
        while held + bytes(&v) > KEEP_BYTES || p.len() >= KEEP_COUNT {
            let Some(small) = (0..p.len()).min_by_key(|&i| p[i].capacity()) else { break };
            if p[small].capacity() >= v.capacity() {
                return;
            }
            held -= bytes(&p[small]);
            p.swap_remove(small);
        }
        p.push(v);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_given_buffer_comes_back_zeroed() {
        let mut v = zeroed::<i32>(MIN_LEN * 2);
        v.iter_mut().for_each(|x| *x = 7);
        let at = v.as_ptr();
        give(v);
        let w = zeroed::<i32>(MIN_LEN);
        assert_eq!(w.as_ptr(), at, "the kept buffer is reused");
        assert_eq!(w.len(), MIN_LEN);
        assert!(w.iter().all(|&x| x == 0));
    }

    #[test]
    fn an_overwritten_buffer_has_the_length_asked_for() {
        give(vec![3.0f32; MIN_LEN * 2]);
        let v = overwritten::<f32>(MIN_LEN);
        assert_eq!(v.len(), MIN_LEN);
        give(v);
        assert_eq!(overwritten::<f32>(MIN_LEN + 5).len(), MIN_LEN + 5);
    }

    #[cfg(any(debug_assertions, petunia_poison_reuse))]
    #[test]
    fn a_reused_buffer_is_poisoned_differently_each_time() {
        give(vec![0i32; MIN_LEN]);
        let a = overwritten::<i32>(MIN_LEN);
        let first = a[0];
        give(a);
        let b = overwritten::<i32>(MIN_LEN);
        assert!(first != 0 && b[0] != 0 && b[0] != first);
    }

    #[test]
    fn small_and_oversized_buffers_are_not_kept_and_the_budget_holds() {
        give(vec![1.0f32; MIN_LEN - 1]);
        give(vec![1.0f32; KEEP_BYTES / 4 + 1]);
        assert_eq!(f32::pool(|p| p.len()), Some(0));
        for _ in 0..64 {
            give(vec![0.0f32; MIN_LEN * 4]);
        }
        let held = f32::pool(|p| p.iter().map(|v| v.capacity() * 4).sum::<usize>()).unwrap();
        assert!(held <= KEEP_BYTES, "{held} bytes kept");
    }
}
