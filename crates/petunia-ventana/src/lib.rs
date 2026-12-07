// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Self-contained reader for Ventana / Roche BIF whole-slide histology images.
//!
//! # Format
//!
//! A BIF is a pyramidal tiled BigTIFF whose vendor metadata is an XMP packet
//! in TIFF tag 700, containing an `<iScan>` element. Levels state their own
//! index and magnification in `ImageDescription`, and the label, thumbnail and
//! a derived probability map are separate IFDs. It is a [`petunia_tiff`]
//! dialect.
//!
//! # The two shapes a BIF comes in
//!
//! A BIF's stored tiles are either the finished slide re-tiled, on scanners
//! that composited the frames, or the raw overlapping camera frames. This
//! reader handles both. It tells them apart from the metadata (see
//! [`scan::Dialect`]) and un-overlaps the second by placing frames on a uniform
//! fractional grid, a layout [`stitch`] documents.
//!
//! Multi-area slides read too. A slide with several scanned areas packs them
//! all into the one stored raster, separated by blank tiles, so un-overlapping
//! that raster places every area at once. There is nothing to composite and no
//! stage coordinate to convert.
//!
//! # API
//!
//! [`Scan::open`] parses the file; [`Scan::to_scan`] hands back the
//! [`petunia_core::Scan`] whose default image is the WSI pyramid, plus the
//! probability map and role-tagged
//! [`petunia_core::ImageRole::Macro`] / [`petunia_core::ImageRole::Thumbnail`]
//! images. [`is_ventana`] is the dispatcher's sniff.
//!
//! ```no_run
//! use petunia_ventana::Scan;
//! use petunia_core::Region;
//!
//! let slide = Scan::open("slide.bif")?.to_scan();
//! let image = slide.default_image().unwrap();
//! let coarsest = image.level_count() - 1;
//! let img = image.read(Region::at(0, 0).size(64, 64).level(coarsest))?;
//! # Ok::<(), petunia_core::Error>(())
//! ```
//!
//! # Limitations
//!
//! - On a multi-area slide the empty gap between areas is narrowed, because the
//!   overlap advance applies across the blank columns too. The areas themselves
//!   are unaffected; only blank canvas differs.
//! - The ICC profile on the base level is not surfaced through the image
//!   handle's `icc_profile`.

pub mod meta;
pub mod scan;
pub mod stitch;

pub use meta::{Aoi, Meta, Overlap};
pub use scan::{is_ventana, is_ventana_source, is_ventana_tiff, Dialect, Scan, VentanaPyramid};
pub use stitch::{Grid, StitchLevel};

pub use petunia_core::{
    Array, Error, ImageDesc, ImageRole, LevelInfo, Photometric, Plane, Metadata, Region, Result, SampleType, Scan as CoreScan, metadata,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_ventana_on_a_missing_path_is_false_not_an_error() {
        assert!(!is_ventana(std::path::Path::new("/nonexistent/nothing.bif")));
    }

    #[test]
    fn is_ventana_rejects_non_tiff_bytes() {
        use std::sync::Arc;
        let src: Arc<dyn petunia_core::Source> =
            Arc::new(petunia_core::MemSource::new(b"not a tiff".to_vec()));
        assert!(!is_ventana_source(&src));
    }
}
