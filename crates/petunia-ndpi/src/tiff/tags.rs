// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! TIFF tag numbers used while parsing NDPI files, plus the compression and
//! photometric sub-values and the Hamamatsu-specific tags in the 65420-65442
//! range.
//!
//! Standard numbers are from the TIFF 6.0 specification and TechNote 2 for
//! JPEG. The `NDPI_*` block is Hamamatsu's private extension, and the numbers
//! below are the ones NDPI files carry.

// --- IFD / sub-file metadata ---
pub const NEW_SUBFILE_TYPE: u16 = 254;

// --- Pixel layout ---
pub const IMAGE_WIDTH: u16 = 256;
pub const IMAGE_LENGTH: u16 = 257;
pub const BITS_PER_SAMPLE: u16 = 258;
pub const COMPRESSION: u16 = 259;
pub const PHOTOMETRIC: u16 = 262;
pub const SAMPLES_PER_PIXEL: u16 = 277;
pub const PLANAR_CONFIG: u16 = 284;

// --- Strip layout (NDPI levels are a single strip = a single JPEG stream) ---
pub const STRIP_OFFSETS: u16 = 273;
pub const ROWS_PER_STRIP: u16 = 278;
pub const STRIP_BYTE_COUNTS: u16 = 279;

// --- Resolution / provenance ---
pub const X_RESOLUTION: u16 = 282;
pub const Y_RESOLUTION: u16 = 283;
pub const RESOLUTION_UNIT: u16 = 296;
pub const SOFTWARE: u16 = 305;
pub const DATE_TIME: u16 = 306;
pub const IMAGE_DESCRIPTION: u16 = 270;

/// Embedded ICC colour profile (`InterColorProfile`, TIFF/EP).
///
/// An `Undefined`-type byte array holding the raw `.icc` profile. Present on
/// the base (full-resolution) IFD when the scanner records a profile.
pub const INTER_COLOR_PROFILE: u16 = 34675;

// --- JPEG-specific ---
pub const YCBCR_SUBSAMPLING: u16 = 530;

// --- Compression sub-values (for tag 259) ---
pub const COMP_NONE: u16 = 1;
pub const COMP_JPEG: u16 = 7;

// --- Photometric interpretation sub-values (for tag 262) ---
pub const PHOTO_MINISWHITE: u16 = 0;
pub const PHOTO_MINISBLACK: u16 = 1;
pub const PHOTO_RGB: u16 = 2;
pub const PHOTO_YCBCR: u16 = 6;

// --- Resolution-unit sub-values (for tag 296) ---
pub const UNIT_NONE: u16 = 1;
pub const UNIT_INCH: u16 = 2;
pub const UNIT_CM: u16 = 3;

// --- Hamamatsu NDPI private tags (65420-65442) -----------------------------
//
// TIFF reserves 65000-65535 for private use. Hamamatsu's assignments are not
// published as a standard; the numbers and interpretations below hold across
// every NDPI fixture in this repository.

/// `NDPI_Version`, an ASCII string such as "NDP.scan".
pub const NDPI_VERSION: u16 = 65420;

/// `NDPI_SourceLens`, the objective magnification encoded as a float.
///
/// `> 0` is a pyramid level at the given objective power, such as 20.0.
/// `-1.0` is the macro image, and `-2.0` the map or slide-overview image.
pub const NDPI_SOURCELENS: u16 = 65421;

/// `NDPI_XOffsetFromSlideCenter`, a signed integer in nanometres.
pub const NDPI_X_OFFSET_FROM_CENTER: u16 = 65422;

/// `NDPI_YOffsetFromSlideCenter`, a signed integer in nanometres.
pub const NDPI_Y_OFFSET_FROM_CENTER: u16 = 65423;

/// `NDPI_ZOffsetFromSlideCenter`, the focal-plane depth, signed nanometres.
pub const NDPI_Z_OFFSET_FROM_CENTER: u16 = 65424;

/// `NDPI_McuStarts`, a `u64` array.
///
/// One byte offset per MCU row inside the level's concatenated JPEG strip.
/// Enables partial-region decode.
pub const NDPI_MCU_STARTS: u16 = 65426;

/// `NDPI_SlideLabel`, ASCII text.
pub const NDPI_SLIDE_LABEL: u16 = 65427;

/// `NDPI_Reference`, an ASCII string.
pub const NDPI_REFERENCE: u16 = 65432;

/// `NDPI_AuthCode`, holding scan-time metadata as an ASCII string.
pub const NDPI_AUTH_CODE: u16 = 65439;

/// `NDPI_ScannerSerialNumber`, an ASCII string.
pub const NDPI_SCANNER_SERIAL: u16 = 65440;

/// `NDPI_FocusPoints`, binary with an undocumented layout.
pub const NDPI_FOCUS_POINTS: u16 = 65442;

/// The inclusive range of Hamamatsu NDPI-private tag numbers.
pub const NDPI_PRIVATE_RANGE: std::ops::RangeInclusive<u16> = 65420..=65442;
