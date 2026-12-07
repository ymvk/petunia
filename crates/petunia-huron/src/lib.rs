// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Self-contained reader for Huron TissueScope / MACROscan whole-slide
//! histology images.
//!
//! # Format
//!
//! A Huron slide is a single BigTIFF written by the scanner's MACROscan
//! software (`Make` = `Huron Digital Pathology`). Its pyramid levels, its
//! label and its macro are all plain IFDs; the vendor metadata is a
//! `Key = Value` block in the base IFD's `ImageDescription`, parsed by
//! [`meta::Meta`].
//!
//! Huron tiles do not overlap, so [`petunia_tiff`] supplies the entire pixel
//! path and this crate only decides which IFD is which and reads the
//! description.
//!
//! Deciding which IFD is which is the work. Huron marks none of its levels
//! `NewSubfileType = 1`, so the generic reader sees several unrelated images
//! and reports the base as a one-level pyramid. The /4 and /16 levels the file
//! already stores are then invisible, the label and macro carry no role, and
//! one IFD is an unnoticed duplicate. See [`scan`] for the IFD layout and the
//! parts of it that cannot be guessed.
//!
//! # API
//!
//! [`Scan::open`] parses the file; [`Scan::to_scan`] hands back the
//! [`petunia_core::Scan`] whose default image is the WSI pyramid, plus
//! role-tagged [`petunia_core::ImageRole::Label`],
//! [`petunia_core::ImageRole::Macro`] and [`petunia_core::ImageRole::Thumbnail`]
//! images. [`is_huron`] is the cheap sniff the dispatcher uses to route `.tif`
//! here ahead of the generic reader.
//!
//! ```no_run
//! use petunia_huron::Scan;
//! use petunia_core::Region;
//!
//! let slide = Scan::open("test_001.tif")?.to_scan();
//! let image = slide.default_image().unwrap();
//! // Levels step by 4: 1, 4, 16.
//! let coarsest = image.level_count() - 1;
//! let img = image.read(Region::at(0, 0).size(64, 64).level(coarsest))?;
//! # Ok::<(), petunia_core::Error>(())
//! ```
//!
//! # Limitations
//!
//! - No objective power, because the file does not state one and deriving it
//!   from the pixel size would present a convention as a measurement.
//! - The `ImageID` GUID in private tag 42016 is not surfaced separately, since
//!   the same value appears in `ImageDescription` and reaches `huron.imageid`.

pub mod meta;
pub mod scan;

pub use meta::Meta;
pub use scan::{is_huron, is_huron_source, is_huron_tiff, HuronPyramid, Scan};

pub use petunia_core::{
    Array, Error, ImageDesc, ImageRole, LevelInfo, Photometric, Plane, Metadata, Region, Result, SampleType, Scan as CoreScan, metadata,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_huron_on_a_missing_path_is_false_not_an_error() {
        assert!(!is_huron(std::path::Path::new("/nonexistent/nothing.tif")));
    }

    /// A buffer that is not a TIFF at all must not be claimed.
    #[test]
    fn is_huron_rejects_non_tiff_bytes() {
        use std::sync::Arc;
        let src: Arc<dyn petunia_core::Source> =
            Arc::new(petunia_core::MemSource::new(b"not a tiff at all".to_vec()));
        assert!(!is_huron_source(&src));
    }
}
