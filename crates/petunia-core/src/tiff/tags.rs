// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Baseline TIFF tag numbers, and the sub-values of the tags that hold a
//! code.
//!
//! These are the standard numbers from the TIFF 6.0 specification, its
//! TechNote 2 for JPEG and the supplements every TIFF-based reader meets.
//! They're grouped by use-case below rather than by numeric value. A vendor's
//! private tags and compression codes are not here. Each reader crate keeps
//! its own in a `tags` module that re-exports this one.
//!
//! Two of the tags are how a pyramid is found.
//!
//! - `NewSubfileType` (254), whose bit 0 marks a reduced-resolution version.
//!   It folds reduced-resolution sibling IFDs into the main image as pyramid
//!   levels.
//! - `SubIFDs` (330), an array of IFD offsets pointing at child IFDs carrying
//!   down-sampled pyramid levels, which is the modern encoding.

// --- IFD / sub-file metadata ---
/// Bit field indicating the kind of sub-file (full image, reduced res, etc.).
pub const NEW_SUBFILE_TYPE: u16 = 254;
pub const SUB_IFDS: u16 = 330;

// --- Pixel layout ---
pub const IMAGE_WIDTH: u16 = 256;
pub const IMAGE_LENGTH: u16 = 257;
pub const BITS_PER_SAMPLE: u16 = 258;
pub const COMPRESSION: u16 = 259;
pub const PHOTOMETRIC: u16 = 262;
pub const SAMPLES_PER_PIXEL: u16 = 277;
pub const PLANAR_CONFIG: u16 = 284;
pub const PREDICTOR: u16 = 317;
pub const EXTRA_SAMPLES: u16 = 338;
pub const SAMPLE_FORMAT: u16 = 339;
pub const COLOR_MAP: u16 = 320;

// --- Strip layout ---
pub const STRIP_OFFSETS: u16 = 273;
pub const ROWS_PER_STRIP: u16 = 278;
pub const STRIP_BYTE_COUNTS: u16 = 279;

// --- Tile layout ---
pub const TILE_WIDTH: u16 = 322;
pub const TILE_LENGTH: u16 = 323;
pub const TILE_OFFSETS: u16 = 324;
pub const TILE_BYTE_COUNTS: u16 = 325;

// --- JPEG-specific ---
/// Shared JPEG DQT/DHT tables prepended to every tile payload
/// (TIFF TechNote 2).
pub const JPEG_TABLES: u16 = 347;
/// Chroma subsampling factors for YCbCr JPEG.
pub const YCBCR_SUBSAMPLING: u16 = 530;

// --- Color management ---
/// Embedded ICC colour profile (`InterColorProfile`).
///
/// An `Undefined`-type byte array holding the raw `.icc` profile.
pub const INTER_COLOR_PROFILE: u16 = 34675;

// --- Resolution / provenance ---
pub const IMAGE_DESCRIPTION: u16 = 270;
pub const X_RESOLUTION: u16 = 282;
pub const Y_RESOLUTION: u16 = 283;
pub const RESOLUTION_UNIT: u16 = 296;
pub const SOFTWARE: u16 = 305;
pub const DATE_TIME: u16 = 306;

// --- Compression sub-values (tag 259) ---
/// Uncompressed samples.
pub const COMP_NONE: u16 = 1;
pub const COMP_LZW: u16 = 5;
/// JPEG (TechNote 2).
pub const COMP_JPEG: u16 = 7;
pub const COMP_DEFLATE: u16 = 8;
pub const COMP_PACKBITS: u16 = 32773;
pub const COMP_DEFLATE_OLD: u16 = 32946;

// --- Photometric interpretation (tag 262) ---
pub const PHOTO_MINISWHITE: u16 = 0;
pub const PHOTO_MINISBLACK: u16 = 1;
pub const PHOTO_RGB: u16 = 2;
pub const PHOTO_PALETTE: u16 = 3;
pub const PHOTO_CMYK: u16 = 5;
pub const PHOTO_YCBCR: u16 = 6;

// --- Predictor sub-values (tag 317) ---
pub const PRED_NONE: u32 = 1;
pub const PRED_HORIZONTAL: u32 = 2;
pub const PRED_FLOAT: u32 = 3;

// --- Resolution unit (tag 296) ---
pub const UNIT_NONE: u16 = 1;
pub const UNIT_INCH: u16 = 2;
pub const UNIT_CM: u16 = 3;

// --- Sample format (tag 339) ---
pub const SAMPLE_FMT_UINT: u16 = 1;
pub const SAMPLE_FMT_INT: u16 = 2;
pub const SAMPLE_FMT_IEEE_FLOAT: u16 = 3;
