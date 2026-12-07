// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The `.vsi` tag numbers this reader depends on, each with the cross-check
//! that established it.
//!
//! There is no published tag dictionary for VSI. Every id below was found by
//! reading the corpus files and confirming the value against something the
//! file states independently, such as a TIFF IFD, a tile grid or a sibling
//! image's stage coordinates. A tag whose meaning could only be guessed is not
//! named here and is surfaced verbatim under `vsi.tag_*` instead, which keeps
//! a fact and a hunch distinguishable.

/// Root collection holding the whole document.
///
/// One per file, the only field of the outermost block.
pub const ROOT: u32 = 2000;

/// One image entry.
///
/// The `u32` at payload offset 4 is the stack id, which names the sibling
/// directory `_<base>_/stack<id>/`.
///
/// Established by matching the ids the corpus carries (`1`, `10000`, `10001`,
/// `10002`, `10003`) against the two directories that exist on disk, `stack1`
/// and `stack10001`.
pub const IMAGE: u32 = 2001;

/// An image's *data* block, saying where its pixels are rather than what they
/// mean.
pub const IMAGE_DATA: u32 = 2002;

/// An image's *metadata* block, holding name, timestamp, origin and pixel size.
pub const IMAGE_META: u32 = 2005;

/// The external-pyramid descriptor, inside [`IMAGE_DATA`].
///
/// Present exactly when the image has an `.ets` beside it, which is what this
/// reader uses to decide whether an entry is a pyramid or a single inline
/// image. Holds [`RECT`].
pub const EXTERNAL: u32 = 2018;

/// The image rectangle as four `i32`, `[x, y, w, h]`, inside [`EXTERNAL`].
///
/// Confirmed against the `.ets` tile grid on all four stacks, where
/// `ceil(w/512)` and `ceil(h/512)` give the exact level-0 tile counts, and the
/// sum over all levels reproduces the exact tile-record count in the index.
pub const RECT: u32 = 2053;

/// Acquisition time inside [`IMAGE_META`], as `u64` seconds since the Unix
/// epoch.
///
/// Cross-checked against the `.vsi`'s own TIFF `DateTime` tag, which agrees to
/// the day and hour on both fixtures.
pub const TIMESTAMP: u32 = 2015;

/// The image origin inside [`IMAGE_META`], as two `f64` in the unit named by
/// [`UNIT`]. These are stage coordinates rather than pixels.
///
/// Confirmed by geometry, since the `20x` image's origin plus its extent lands
/// inside the `Overview`'s, which is what a high-resolution scan of part of an
/// overview must do.
pub const ORIGIN: u32 = 2018;

/// Physical pixel size inside [`IMAGE_META`], as two `f64`, `[x, y]`, in the
/// unit named by [`UNIT`].
///
/// This is the mpp. Stored as a pair of doubles which a naive reader sees as
/// four `f32`; the payload's declared element type says `f32` and it is wrong,
/// so the length (16 bytes) and the unit tag are what identify it.
///
/// Confirmed three ways. The `20x` value (0.34605 um) matches a 20x objective
/// on the scanner the file names, `Overview` x `mpp` and `20x` x `mpp` give
/// physical extents that agree with the stage origins above; and the
/// `Sample Mask` and `FocusMap` images' pixel sizes are exactly their parent's
/// extent divided by their own pixel dimensions.
pub const PIXEL_SIZE: u32 = 2019;

/// The unit that [`ORIGIN`] and [`PIXEL_SIZE`] are in, inside [`IMAGE_META`],
/// as a UTF-16 string.
///
/// Every image in the corpus says `10^-6m^1`, meaning micrometres.
pub const UNIT: u32 = 2020;

/// The image name inside [`IMAGE_META`], as UTF-16.
///
/// The corpus spells five, being `Overview`, `Sample Mask`, `20x`,
/// `20x FocusMap` and `FocusPoints`.
pub const NAME: u32 = 2030;

/// The unit string every corpus image uses for [`ORIGIN`] / [`PIXEL_SIZE`].
///
/// Micrometres, so [`PIXEL_SIZE`] needs no conversion to reach `petunia.mpp_*`.
pub const UNIT_MICRON: &str = "10^-6m^1";

#[cfg(test)]
mod tests {
    use super::*;

    /// [`EXTERNAL`] and [`ORIGIN`] are both 2018, and [`PIXEL_SIZE`] and the
    /// nested-block spelling of 2019 collide too.
    ///
    /// The table is right. VSI tag numbers are scoped to their parent block,
    /// so the same id means different things under [`IMAGE_DATA`] and
    /// [`IMAGE_META`]. This is pinned so nobody "fixes" one of them.
    #[test]
    fn tag_numbers_are_scoped_to_their_parent_block() {
        assert_eq!(EXTERNAL, ORIGIN);
        assert_eq!(EXTERNAL, 2018);
        assert_eq!(PIXEL_SIZE, 2019);
    }
}
