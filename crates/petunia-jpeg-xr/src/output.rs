// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! What a decode is asked for and gives back, and the threads it may use.
//!
//! These live apart from the decode itself, which on x86_64 is compiled twice
//! (see the crate root), so that both copies take the same rectangle, give the
//! same samples and read the same thread budget.

use std::cell::Cell;

/// A rectangle of an image's output pixels, `width` x `height` from its
/// top-left pixel at `(x, y)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// The decoded samples of an image, cropped to the coded window and
/// interleaved at the output bit depth.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Samples {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

thread_local! {
    // Maximum threads reconstruction may use. Defaults to 1 so every existing
    // caller is unaffected until it opts in via `with_threads`.
    static THREADS: Cell<usize> = const { Cell::new(1) };
}

/// Run `f` allowing sample reconstruction to use up to `threads` threads.
///
/// The codec has no dependency on the reader crates, so the caller supplies the
/// budget, typically `petunia_core::concurrency::inner_parallelism()`, which is
/// every core for a stand-alone decode and `1` inside a `par_tiles` worker, so
/// the two levels of parallelism compose instead of oversubscribing. Restores
/// the previous budget on return.
pub fn with_threads<R>(threads: usize, f: impl FnOnce() -> R) -> R {
    let prev = THREADS.with(|c| c.replace(threads.max(1)));
    let result = f();
    THREADS.with(|c| c.set(prev));
    result
}

/// The budget [`with_threads`] set on this thread.
pub(crate) fn threads() -> usize {
    THREADS.with(|c| c.get()).max(1)
}
