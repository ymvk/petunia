// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! ZVI tag ids.
//!
//! There is no published tag dictionary for ZVI, so every constant here was
//! established by checking its value against something independent.
//!
//! - For [`MPP_X`] and [`MPP_Y`], `width * mpp` equals [`EXTENT_X`] exactly,
//!   and the values match what the optics imply for the stated objective.
//! - [`SPACING_Z`] matches the step between consecutive [`FOCUS_Z`] values.
//! - [`INDEX_C`] is the axis that tracks [`CHANNEL_NAME`], and [`INDEX_Z`] the
//!   axis that tracks [`FOCUS_Z`].
//! - [`INDEX_TILE`] is the only per-plane index that varies in a mosaic, and
//!   grouping by it yields tiles whose stage positions form a regular grid.
//! - [`CHANNEL_COLOR`]: a `COLORREF` laid out as `0x00BBGGRR`, decoded so each
//!   fluorophore comes out its own colour; the other byte order makes every one
//!   of them wrong.
//! - [`STAGE_X`] and [`STAGE_Y`]: `(max - min) / mpp + tile size` reproduces a
//!   mosaic's declared [`WIDTH`] and [`HEIGHT`] to the pixel.
//!
//! Ids seen but not named are left unread. Several per-plane indices are
//! present and zero in every file seen; one is plausibly the time axis, but
//! that is not a reason to expose a T axis, so [`crate::scan`] treats T as
//! absent and guards the collision instead.

// ---- geometry, in `/Image/Tags` and per plane -------------------------

/// Image width in pixels.
///
/// Global in `/Image/Tags`; also per plane, where it is the *tile* width for a
/// mosaic.
pub const WIDTH: i32 = 0x0203;
/// Image height in pixels.
///
/// See [`WIDTH`].
pub const HEIGHT: i32 = 0x0204;
/// Pixel format code.
///
/// See [`crate::plane::PixelFormat`].
pub const PIXEL_FORMAT: i32 = 0x0206;
/// Number of `Item(n)` planes in the file.
pub const PLANE_COUNT: i32 = 0x0205;

// ---- physical scaling, `/Image/Tags` only -----------------------------

/// Microns per pixel in X. Only meaningful when [`UNIT_X`] is [`UNIT_MICRON`].
pub const MPP_X: i32 = 0x0301;
/// Unit code for [`MPP_X`].
pub const UNIT_X: i32 = 0x0302;
/// Image extent in X, in the unit of [`UNIT_X`].
///
/// Used as a cross-check.
pub const EXTENT_X: i32 = 0x0303;
/// Microns per pixel in Y. Gated on [`UNIT_Y`].
pub const MPP_Y: i32 = 0x0304;
/// Unit code for [`MPP_Y`].
pub const UNIT_Y: i32 = 0x0305;
/// Image extent in Y. See [`EXTENT_X`].
pub const EXTENT_Y: i32 = 0x0306;
/// Focal-plane spacing. Gated on [`UNIT_Z`], because the mosaic carries a value
/// of 1.0 here with a unit of 0, meaning unset, which is the case that would
/// otherwise become a fabricated `mpp_z`.
pub const SPACING_Z: i32 = 0x0307;
/// Unit code for [`SPACING_Z`].
pub const UNIT_Z: i32 = 0x0308;

/// The unit code meaning micrometre.
///
/// Every scaling tag is gated on it, because a value whose unit is anything
/// else is a number in an unknown unit, worth less than no number at all.
pub const UNIT_MICRON: i64 = 76;

// ---- channel identity, per plane --------------------------------------

/// Display colour as a Windows `COLORREF`, laid out `0x00BBGGRR`.
pub const CHANNEL_COLOR: i32 = 0x0502;
/// Fluorophore / channel name, e.g. `"Hoechst 33342"`.
pub const CHANNEL_NAME: i32 = 0x0504;

// ---- plane coordinates, per plane -------------------------------------

/// Focal-plane index.
pub const INDEX_Z: i32 = 0x0b03;
/// Channel index.
pub const INDEX_C: i32 = 0x0b04;
/// Mosaic tile index.
///
/// Zero on non-mosaic files.
pub const INDEX_TILE: i32 = 0x0b06;

/// Stage X position in microns, where a mosaic tile sits on the slide.
pub const STAGE_X: i32 = 0x0819;
/// Stage Y position in microns.
pub const STAGE_Y: i32 = 0x081a;
/// Focus position in microns.
///
/// Tracks [`INDEX_Z`]; used only to corroborate [`SPACING_Z`], never as a
/// source of geometry.
pub const FOCUS_Z: i32 = 0x0817;

/// Original file name as saved by the acquisition software.
pub const FILE_NAME: i32 = 0x0611;
