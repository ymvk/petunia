// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! What a decode gives back, and the threads its Tier-1 may use.
//!
//! These live apart from the decode itself, which on x86_64 is compiled twice
//! (see the crate root), so that both copies give the same image types and
//! read the same thread budget.

use std::cell::Cell;

thread_local! {
    // Maximum threads Tier-1 may use to decode the code-blocks of one tile.
    // Defaults to 1 (fully serial) so every existing caller - the conformance
    // harness included - is unaffected until it opts in via `with_threads`.
    static T1_THREADS: Cell<usize> = const { Cell::new(1) };
}

/// Run `f` allowing Tier-1 code-block decoding to use up to `threads` threads.
///
/// The decoder itself has no dependency on the reader crates, so the caller
/// supplies the budget, typically
/// `petunia_core::concurrency::inner_parallelism()`,
/// which is every core for a stand-alone region read and `1` inside a
/// `par_tiles` worker. Restores the previous budget on return.
pub fn with_threads<R>(threads: usize, f: impl FnOnce() -> R) -> R {
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            T1_THREADS.with(|c| c.set(self.0));
        }
    }
    // Put back as this returns, or as a panic of `f` unwinds through it.
    let _restore = Restore(T1_THREADS.with(|c| c.replace(threads.max(1))));
    f()
}

/// The budget [`with_threads`] set on this thread.
pub(crate) fn t1_threads() -> usize {
    T1_THREADS.with(|c| c.get()).max(1)
}

#[derive(Debug, Clone)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub components: Vec<ImageComponent>,
    /// `true` when the codestream's COD `mct` bit was 1 and the decoder ran the
    /// inverse RCT or ICT colour transform on components 0..3, meaning the
    /// returned samples are RGB.
    ///
    /// When `false`, components are in whatever colour space the codestream
    /// produced (typically YBR for ICT-encoded data with mct=0); receivers that
    /// know the codestream is supposed to be RGB must apply the inverse
    /// transform themselves (see [`crate::color::ict_inverse_planar`] /
    /// [`crate::color::rct_inverse_planar`]).
    pub mct_applied: bool,
}

#[derive(Debug, Clone)]
pub struct ImageComponent {
    pub bit_depth: u8,
    pub is_signed: bool,
    pub samples: Vec<i32>,
    pub width: u32,
    pub height: u32,
}

/// One decoded tile ready to feed into a TIFF or SVS reader, 8-bit per sample,
/// row-major, interleaved across components.
///
/// `components` is 1 (grayscale) or 3 (RGB); other component counts would
/// require caller-specific handling and surface as
/// [`DecodeError::Unsupported`](crate::DecodeError::Unsupported).
#[derive(Debug, Clone)]
pub struct TileU8 {
    pub width: u32,
    pub height: u32,
    pub components: u8,
    pub data: Vec<u8>,
    /// Mirrors [`Image::mct_applied`], so it is `true` when the codec ran the
/// inverse
    /// RCT / ICT, so `data` is RGB-shaped.
    ///
    /// `false` when components are still in the codestream's native colour
    /// space (typically YBR for ICT-encoded data with mct=0); receivers must
    /// apply the inverse transform themselves.
    pub mct_applied: bool,
}

/// 16-bit variant of [`TileU8`].
///
/// Used by callers (OME-TIFF fluorescence, primarily) where the source
/// codestream's bit depth exceeds 8, and collapsing those to u8 erases the
/// dynamic range that makes the data scientifically useful.
///
/// The bytes are little-endian on every machine, so consumers can reinterpret
/// them as `&[u16]` without a byte-swap on x86 / ARM.
#[derive(Debug, Clone)]
pub struct TileU16 {
    pub width: u32,
    pub height: u32,
    pub components: u8,
    /// `width * height * components * 2` little-endian bytes.
    pub data: Vec<u8>,
    /// Mirrors [`TileU8::mct_applied`].
    pub mct_applied: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thread_budget_ends_with_its_closure() {
        assert_eq!(with_threads(3, t1_threads), 3);
        assert!(std::panic::catch_unwind(|| with_threads(3, || panic!("inside"))).is_err());
        assert_eq!(t1_threads(), 1);
    }
}
