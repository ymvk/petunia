// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Self-contained reader for DICOM Whole Slide Imaging (VL Whole Slide
//! Microscopy Image SOP class).
//!
//! # Format
//!
//! A WSI in DICOM is a folder of `*.dcm` SOP instances of the VL Whole Slide
//! Microscopy Image class, one per pyramid level (or one per level and optical
//! path), plus the associated label, overview, thumbnail and localizer images. The parser is scoped to WSI,
//! covering explicit and implicit VR little-endian, sequence recursion, and an
//! encapsulated-`PixelData` iterator recording each fragment's byte range for
//! zero-copy decode. Each SOP is classified by its `ImageType`, and the volume
//! instances are grouped into a pyramid sorted by `TotalPixelMatrixColumns`.
//!
//! An image's frames are a 4-D sequence over column, row, focal plane and
//! optical path, not a tile grid. `TILED_FULL` computes the index in the order
//! PS3.3 C.7.6.17.3 fixes, column fastest and optical path slowest, while
//! `TILED_SPARSE` reads the coordinates off each frame's
//! `PlanePositionSlideSequence`.
//!
//! A frame may span several encapsulation fragments, reassembled through the
//! basic offset table, and an image may span several SOP instances sharing a
//! `ConcatenationUID`, stitched back into one frame sequence. Native planar
//! frames are de-planarised to interleaved, and frame decode dispatches on the
//! transfer syntax to the JPEG, JPEG 2000 (HTJ2K included), native or RLE paths.
//!
//! # API
//!
//! [`Scan::open`] takes the folder and returns a [`petunia_core::Scan`] holding
//! the main pyramid plus role-tagged label, macro and thumbnail images. Every
//! read returns an [`Array`] in whichever layout was asked for.
//!
//! Pixel size is reported from `SharedFunctionalGroups > PixelMeasures` rather
//! than the top level, `mpp_z` from `SpacingBetweenSlices`, which is distinct
//! from `SliceThickness` and surfaced separately, and objective power is
//! optional. The image handle's `icc_profile` returns the embedded profile when
//! present; pixels are raw device RGB.
//! [`Scan::set_frame_cache_budget`] tunes the decoded-frame cache, one for the
//! whole slide.
//!
//! [`petunia_core::Scan::annotations`] reads the Microscopy Bulk Simple
//! Annotations instances (PS3.3 C.37) in the folder. Their coordinates are
//! pixels of any level or of one frame, or millimetres in the slide coordinate
//! system, and come out in pixels of level 0. An instance is of the slide when
//! it refers to one of the slide's own, or, where it is in slide coordinates,
//! shares its frame of reference.
//!
//! # Axes
//!
//! `axes.z` is the focal stack, from `TotalPixelMatrixFocalPlanes` or the
//! distinct Z offsets the sparse frames carry. Optical paths become channels,
//! so a multi-path level is [`petunia_core::ChannelStorage::Planar`] with one
//! channel per path, since each path's pixels arrive in their own frames, while
//! an ordinary RGB level stays interleaved. The paths may share an instance or
//! have one each; same-size instances holding different paths are joined into
//! one level, ordered by `OpticalPathIdentifier`. `axes.t` is always absent, because
//! the WSI SOP class has no time dimension and the frame order the standard
//! defines ends at optical path.
//!
//! # Limitations
//!
//! Multiple optical paths are supported only for single-sample frames, the
//! shape fluorescence uses. Paths combined with multi-sample frames are
//! refused rather than flattened into a channel order no file exercises. A
//! frame split across fragments needs either one fragment per frame, a usable
//! basic offset table, or a single-frame instance, and any other split is
//! refused rather than guessed at. LOCALIZER images are collected but not
//! surfaced. The crate is read-only, with no write paths and no DIMSE
//! networking.

mod annotations;
pub mod codec;
pub mod error;
pub mod frames;
pub mod parser;
pub mod pyramid;
pub mod series;
pub mod scan;

pub use error::{Error, Result};
pub use frames::{FrameGrid, FrameTable, SparseIndex};
pub use parser::{
    decode_string, parse, DicomFile, Element, ElementData, FrameRange, Tag, Vr,
};
pub use pyramid::{sample_type_for, FrameOrganization, Pyramid, PyramidLevel};
pub use series::{
    dcm_files, probe_dir, probe_file, probe_files, probe_from_dicom, SopKind, SopProbe,
    SOP_CLASS_VL_WHOLE_SLIDE,
};
pub use scan::{DicomLevel, Scan};

pub use petunia_core::{
    Array, Axes, AxisExtent, AxisRead, ImageDesc, ImageRole, LevelInfo, Plane, Metadata, Region, SampleType, Scan as CoreScan, Tiles, metadata,
};
