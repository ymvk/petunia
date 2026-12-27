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

/// What one codestream's decode gives back: its samples, or, for a 16-bit
/// output the caller asked for as little-endian bytes, those bytes, formatted
/// straight into the buffer the tile is returned in.
#[derive(Debug)]
pub(crate) enum Formatted {
    Samples(Samples),
    U16Le(Vec<u8>),
}

impl Formatted {
    /// The samples, whichever form they came in.
    pub(crate) fn into_samples(self) -> Samples {
        match self {
            Formatted::Samples(s) => s,
            Formatted::U16Le(b) => {
                Samples::U16(b.as_chunks::<2>().0.iter().map(|p| u16::from_le_bytes(*p)).collect())
            }
        }
    }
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
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            THREADS.with(|c| c.set(self.0));
        }
    }
    // Put back as this returns, or as a panic of `f` unwinds through it.
    let _restore = Restore(THREADS.with(|c| c.replace(threads.max(1))));
    f()
}

/// The budget [`with_threads`] set on this thread.
pub(crate) fn threads() -> usize {
    THREADS.with(|c| c.get()).max(1)
}

/// Eight bytes of `data` from `at` on, zeros past its end, for a read
/// that reaches the last eight bytes. Outside the modules the x86-64-v3 copy
/// compiles twice, so the copy's always-inlined readers can call it.
#[cold]
#[inline(never)]
pub(crate) fn tail_word(data: &[u8], at: usize) -> u64 {
    let rest = data.get(at..).unwrap_or(&[]);
    let rest = &rest[..rest.len().min(8)];
    let mut buf = [0u8; 8];
    buf[..rest.len()].copy_from_slice(rest);
    u64::from_be_bytes(buf)
}

/// The error for a VLC window no code of the table prefixes, here for the
/// same reason as [`tail_word`].
#[cold]
#[inline(never)]
pub(crate) fn no_code(at: &'static str) -> crate::error::DecodeError {
    crate::error::DecodeError::OutOfRange(format!("no {at} code matched"))
}
