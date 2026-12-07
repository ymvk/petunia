// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Self-contained reader for Zeiss ZVI images.
//!
//! ZVI is the legacy Zeiss format, written before CZI. Despite the shared
//! vendor the two have nothing in common. A CZI is a segmented container with
//! its own directory, while a ZVI is an OLE2 Compound File Binary document, the
//! same structured storage a legacy office document uses. None of the CZI
//! parser is reusable here.
//!
//! A ZVI holds a flat set of uncompressed image planes plus tag tables
//! describing them, which this reader turns into the three shapes the format
//! has.
//!
//! - Merged multi-channel, one plane per fluorescence channel.
//! - Z-stacks, one plane per focal plane per channel.
//! - Mosaics, many overlapping tiles placed by stage position and stitched into
//!   one image on read.
//!
//! # Layout
//!
//! - [`cfb`] walks the compound file, covering FAT and miniFAT chains, the
//!   directory tree, and stream extraction. It is written here rather than
//!   pulled in,
//!   being a few hundred lines against a stable specification and the only
//!   dependency ZVI would otherwise need.
//! - [`variant`] reads the OLE `VARIANT` sequences every metadata stream is,
//!   and the `(value, id, attribute)` tag tables built from them.
//! - [`tags`] names the tag ids.
//! - [`plane`] parses a plane's header.
//! - [`thumbnail`] decodes the saved `/Thumbnail` bitmap.
//! - [`scan`] assembles the plane table, the axes and the mosaic placement.
//!
//! # Scope
//!
//! ZVI carries no pyramid. Every file is a single resolution, so the level
//! count is always 1 and coarser views come from the shared resampler.
//!
//! Only 16-bit grayscale planes, pixel format 4, decode. The multi-channel
//! formats cannot be added without a file to check the sample order against;
//! see [`plane::PixelFormat`]. Other formats return
//! [`Error::UnsupportedFormat`] naming the code rather than guessing.
//!
//! ```no_run
//! use petunia_zvi::Scan;
//! use petunia_core::Region;
//!
//! let slide = Scan::open("test_001.zvi")?.to_scan();
//! let image = slide.default_image().unwrap();
//! // One fluorescence channel of the middle focal plane.
//! let region = Region::at(0, 0)
//!     .size(256, 256)
//!     .level(0)
//!     .plane(image.default_plane())
//!     .c(0..1);
//! let img = image.read(region)?;
//! # Ok::<(), petunia_core::Error>(())
//! ```

pub mod cfb;
pub mod plane;
pub mod scan;
pub mod tags;
pub mod thumbnail;
pub mod variant;

pub use cfb::Cfb;
pub use plane::{PixelFormat, PlaneHeader};
pub use scan::{Scan, Series, TileRect};
pub use variant::{TagTable, Variant};

pub use petunia_core::{
    Array, Axes, AxisExtent, ChannelStorage, Error, ImageDesc, ImageRole, LevelInfo, Photometric, Plane, Metadata, Region, Result, SampleType, Scan as CoreScan, metadata,
};

use std::path::Path;
use std::sync::Arc;

use petunia_core::Source;

/// Whether this file is a ZVI.
///
/// The compound-file magic alone is not enough, since every legacy Office
/// document shares it, so this also requires the `/Image` storage and at least
/// one `Item(0)` plane inside it. It never errors, because an unreadable or
/// unrelated file is not a ZVI.
pub fn is_zvi(path: impl AsRef<Path>) -> bool {
    petunia_core::source::open_file(path.as_ref()).is_ok_and(|s| is_zvi_source(&s))
}

/// [`is_zvi`] over an already-open [`Source`], for the remote dispatch path.
pub fn is_zvi_source(source: &Arc<dyn Source>) -> bool {
    let Ok(head) = source.range(0, 8) else {
        return false;
    };
    if !Cfb::has_magic(&head) {
        return false;
    }
    Cfb::open(Arc::clone(source))
        .map(|c| c.exists("/Image/Item(0)/Contents") && c.exists("/Image/Tags/Contents"))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use petunia_core::MemSource;

    #[test]
    fn is_zvi_rejects_non_compound_files() {
        let src: Arc<dyn Source> = Arc::new(MemSource::new(b"II*\0 not a zvi".to_vec()));
        assert!(!is_zvi_source(&src));
    }

    /// The compound-file magic is shared with legacy Office documents, so a
    /// bare CFB header must not be claimed as a ZVI.
    #[test]
    fn is_zvi_rejects_a_compound_file_without_an_image_storage() {
        let mut buf = vec![0u8; 4096];
        buf[..8].copy_from_slice(&cfb::MAGIC);
        let src: Arc<dyn Source> = Arc::new(MemSource::new(buf));
        assert!(!is_zvi_source(&src));
    }

    #[test]
    fn is_zvi_on_a_missing_path_is_false_not_an_error() {
        assert!(!is_zvi("/nonexistent/nothing.zvi"));
    }
}
