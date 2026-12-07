// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Self-contained reader for Akoya / PerkinElmer qptiff whole-slide images.
//!
//! # Format
//!
//! A qptiff is a tiled TIFF with a `<PerkinElmer-QPI-ImageDescription>` XML
//! block in every IFD's `ImageDescription`. It is a [`petunia_tiff`] dialect,
//! and the only one that is natively multiplex fluorescence, which puts its
//! pixel model beside SCN and CZI rather than with the fixed 8-bit RGB
//! scanners.
//!
//! Both acquisition modes read.
//!
//! - Fluorescence stores one IFD per channel per level, so a five-band slide is
//!   five `Planar` `Multichannel` channels with names and display colours.
//! - Brightfield stores a single `Interleaved` `Rgb` band per level.
//!
//! A `.qptiff` opens through the generic TIFF reader with correct pixels, but
//! not as a slide. A brightfield file comes back as a one-level pyramid,
//! because a thumbnail IFD sits between the base and the first reduced level; a
//! fluorescence file comes back as several unrelated single-channel images plus
//! one claiming 26 levels, with no channel axis at all.
//!
//! # Layout
//!
//! - [`meta`] parses the QPI XML, reading only the root's direct children,
//!   because the base IFD embeds a `<ScanProfile>` full of unrelated `<Name>`
//!   elements that a naive search would pick up instead of the channel.
//! - [`scan`] sorts IFDs by their declared `<ImageType>` and assembles the
//!   level-by-channel grid.
//!
//! # API
//!
//! ```no_run
//! use petunia_qptiff::Scan;
//! use petunia_core::Region;
//!
//! let slide = Scan::open("slide.qptiff")?.to_scan();
//! let image = slide.default_image().unwrap();
//! for ch in image.channel_info() {
//!     println!("{:?} {:?}", ch.label, ch.color);   // DAPI, [0, 0, 255]
//! }
//! // One fluorescence channel: only that channel's IFD is decoded.
//! let img = image.read(Region::at(0, 0).size(256, 256).level(0).c(0..1))?;
//! # Ok::<(), petunia_core::Error>(())
//! ```
//!
//! # Limitations
//!
//! - No Z or T axis. The corpus has neither, and the format's own description
//!   block carries no index for either, so both are declared absent rather than
//!   guessed at.
//! - Unmixed-component files, where `IsUnmixedComponent` is true, are read the
//!   same way as raw bands. The flag is surfaced as
//!   `qptiff.isunmixedcomponent`, but nothing downstream treats them
//!   differently.

pub mod meta;
pub mod scan;

pub use meta::{ImageType, Qpi};
pub use scan::{is_qptiff, is_qptiff_source, is_qptiff_tiff, QptiffLevel, QptiffPyramid, Scan};

pub use petunia_core::{
    Array, Axes, AxisExtent, ChannelDesc, ChannelStorage, Error, ImageDesc, ImageRole, LevelInfo, Photometric, Plane, Metadata, Region, Result, SampleType, Scan as CoreScan, metadata,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_qptiff_on_a_missing_path_is_false_not_an_error() {
        assert!(!is_qptiff(std::path::Path::new("/nonexistent/nothing.qptiff")));
    }

    #[test]
    fn is_qptiff_rejects_non_tiff_bytes() {
        use std::sync::Arc;
        let src: Arc<dyn petunia_core::Source> =
            Arc::new(petunia_core::MemSource::new(b"not a tiff".to_vec()));
        assert!(!is_qptiff_source(&src));
    }
}
