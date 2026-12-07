// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Reader for standard raster images, JPEG and PNG, as one-image,
//! one-level scans.
//!
//! These are the images that sit beside slides, such as patches cut for
//! training, masks and label maps, exported crops, overview photos, and the
//! occasional scan saved as one large JPEG. Reading them through the same
//! [`Scan`] as a slide means region reads, tile walks and conversion work on
//! them unchanged.
//!
//! The format is told from the signature, not the extension. Opening reads
//! the headers only; pixels are decoded when read, as [`jpeg`] and [`png`]
//! describe, and [`petunia_core::Scan::release`] drops what a read kept.
//!
//! The pixel size is reported only from a stated density that lands in the
//! range slides occupy, since a print density such as 72 dpi is not a
//! microscope calibration. The raw values are kept under `jpeg.*` and
//! `png.*`.
//!
//! ```no_run
//! use petunia_core::Region;
//! use petunia_raster::Scan;
//!
//! let scan = Scan::open("patch.png")?.to_scan();
//! let image = scan.default_image().unwrap();
//! let pixels = image.read(Region::bbox(0, 0, 256, 256))?;
//! # Ok::<(), petunia_core::Error>(())
//! ```
//!
//! # Limitations
//!
//! - A JPEG of four components (CMYK or YCCK), or of 12-bit precision, is
//!   refused at open.
//! - A palette PNG reads as its colours, not its indices.
//! - A PNG, and a JPEG without restart intervals that divide its MCU rows,
//!   decode whole on their first read and keep that decode; a JPEG of that
//!   kind past [`jpeg::KEEP_DECODED_MAX`] decoded bytes walks the stream on
//!   every read instead.
//! - Only the first frame of an animated PNG is read.

mod density;
#[cfg(feature = "jpeg")]
pub mod jpeg;
#[cfg(feature = "png")]
pub mod png;
pub mod scan;

pub use scan::{Kind, Scan};

use std::path::Path;
use std::sync::Arc;

use petunia_core::Source;

/// Whether `head`, the first bytes of a file, starts like a JPEG or a PNG
/// this build reads.
pub fn has_raster_shape(head: &[u8]) -> bool {
    match Kind::sniff(head) {
        Some(Kind::Jpeg) => cfg!(feature = "jpeg"),
        Some(Kind::Png) => cfg!(feature = "png"),
        None => false,
    }
}

/// Open a JPEG or PNG.
pub fn open(path: impl AsRef<Path>) -> petunia_core::Result<Scan> {
    Scan::open(path)
}

/// Open a JPEG or PNG over an already-open [`Source`].
pub fn open_source(source: Arc<dyn Source>) -> petunia_core::Result<Scan> {
    Scan::from_source(source)
}
