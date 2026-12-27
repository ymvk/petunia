// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Core types and traits shared by every petunia reader and writer.
//!
//! A reader implements [`LevelBackend`] once per resolution and hands the
//! results to [`Scan::from_parts`]. Everything a caller touches is concrete.
//! A [`Scan`] holds [`Image`]s, meaning the main pyramid plus a role-tagged
//! label, macro and thumbnail. [`Image::read`] takes a slide-space [`Region`]
//! and [`Image::tiles`] walks a [`Tiles`] grid, and both return an [`Array`]
//! shaped `[T, Z, Y, X, C]` in either [`ChannelStorage`].
//!
//! [`Scan::images`] reports each image's pixel type, axis extents and pyramid
//! depth before any decode. Backends declare per-axis readability through
//! [`AxisRead`] (`Absent`, `Full`, `Pinned(i)`); reading an index a backend
//! cannot return yields [`Error::AxisUnreadable`].
//!
//! [`Scan::annotations`] reads what has been drawn over the images, where the
//! format has a place for it. Nothing is read of it before then.
//!
//! # Shared pixel machinery
//!
//! Four layers sit between a backend and a caller. A resolution layer
//! ([`Image::resolve`], [`Target`], [`Resolution`]) maps microns-per-pixel or
//! magnification onto a pyramid level. A separable resampler ([`resize`],
//! [`Filter`]) backs the seam-free rescaled tile walk ([`Tiles::extent`]). A
//! metadata overlay ([`Scan::with_metadata`]) supplies a pixel size for a
//! slide that carries none. Behind the `icc` feature, `SrgbTransform` converts
//! device colour to sRGB.
//!
//! # Where the bytes come from
//!
//! [`Source`] answers that behind one `(offset, len)` call. [`MmapSource`]
//! (feature `mmap`, on by default) maps a local file zero-copy, [`MemSource`]
//! wraps bytes already in hand, and [`FileSource`] uses positioned reads.
//! Another source implements the same trait without touching a reader.

// The modules `x86_v3_copy!` compiles a second time wrap their items in
// this. Here it passes them through; inside the copy it stamps them.
macro_rules! x86_v3_items {
    ($($items:tt)*) => { $($items)* };
}

pub mod annotation;
pub mod array;
pub mod axes;
pub mod backend;
pub mod cache;
pub mod concurrency;
pub mod container;
pub mod error;
#[cfg(feature = "icc")]
pub mod icc;
pub mod handle;
pub mod memory;
pub mod metadata;
pub mod note;
pub mod pixel;
pub mod region;
pub mod resample;
mod resample_kernels;
pub mod resolution;
pub mod schedule;
pub mod source;
pub mod tiff;
pub mod tiles;
pub mod window;
mod window_kernels;
pub mod writer;

#[cfg(feature = "icc")]
pub use icc::SrgbTransform;

pub use cache::{
    cached, CacheStats, CachedLevel, TileCache, TileKey,
};
pub use axes::{
    check_axis, resolve_range, AxisExtent, AxisRead, Axes, DimensionOrder, Plane,
};
pub use container::{
    ChannelDesc, ChannelWindow, ImageDesc, ImageRole,
};
pub use error::{Axis, Error, Result};
pub use annotation::{Annotation, AnnotationGroup, Annotations, Shape};
pub use array::Array;
pub use handle::{IccProfile, Image, ImageParts, Scan};
pub use memory::InMemoryImage;
pub use tiles::{par_tiles, Tile as TileOut, TileIter, TilePlan, Tiles};
pub use backend::{shared, tile_rect, LevelBackend, LevelInfo};
pub use pixel::{ChannelStorage, Photometric, SampleType};
pub use metadata::Metadata;
pub use note::{Impact, Note};
pub use region::{
    base_to_level, level_to_base, project_span, At, LevelRect, NdSelection, Region, Selection, SlideRect,
};
pub use resample::{resize, Filter, ResamplePlan, Scratch};

petunia_macros::x86_v3_copy! {
    mod v3 = [resample_kernels, window_kernels];
    /// [`resample_kernels::resample_rows`], on the copy compiled for
    /// x86-64-v3 where the CPU has it.
    fn resample_rows = resample_kernels::resample_rows;
    /// [`window_kernels::min_max_slice`], on the copy compiled for x86-64-v3.
    fn min_max_slice = window_kernels::min_max_slice;
    /// [`window_kernels::rescale_slice`], on the copy compiled for x86-64-v3.
    fn rescale_slice = window_kernels::rescale_slice;
}
pub use resolution::{resolve_levels, LevelGeometry, Resolution, Target};
#[cfg(feature = "mmap")]
pub use source::MmapSource;
pub use source::{FileSource, MemSource, Source};
pub use window::{apply_window, convert_sample_type, normalize, to_u8};
pub use writer::{
    plan, slots, write_staged, Downsample, ImagePlan, ImageSelection, LevelPolicy, LevelShape,
    LevelSource, MetadataDetail, OutputLevel, WriteOptions, WriteReport, Writer,
};
