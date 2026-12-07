// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Self-contained reader for KFBio (`.kfb` / `.kfbf`) whole-slide images.
//!
//! KFBio is proprietary and has no published specification. Its tile stream is
//! JPEG, and the file says so. The header carries the ASCII string `JPEG` at
//! offset `0x20`, and the tiles behind it are ordinary JFIF streams. So
//! [`petunia_codec::jpeg`] is the entire pixel path and this crate is container
//! parsing.
//!
//! # Layout
//!
//! - [`header`] parses the fixed header and the record framing every structure
//!   in the file is wrapped in.
//! - [`index`] parses the tile index, one 64-byte record per tile giving its
//!   position, its own size, its magnification and its byte range.
//! - [`scan`] assembles the levels and reads regions.
//!
//! # Three things that are easy to get wrong
//!
//! Offset `0x10` is the tile count, not the width, and reads exactly like a
//! dimension; the width is at `0x18`. A reader that took the first would report
//! a plausible slide of entirely the wrong size, so [`scan`] cross-checks the
//! header's dimensions against the extent of the finest level's tiles and
//! refuses a file where they disagree.
//!
//! Tile offsets are relative to the index. The stored field is
//! `real - index_offset` as a wrapping `u32`, and since the tiles precede the
//! index it underflows, leaving offsets near `2^32` that look like obfuscation
//! and are not.
//!
//! The index's field order is `x, y, w, h`. Reading it as `y, x` produces
//! recognisable tissue in a broken lattice rather than an obvious failure. What
//! settles it is that each record's `(w, h)` matches its own JPEG's `SOF`
//! dimensions in only one of the two readings.
//!
//! # Scope
//!
//! Levels are sparse, with background tiles absent rather than blank, and a
//! missing tile is painted white. Tiles carry their own size, so edge tiles are
//! stored cropped and a level's size is read from the index rather than derived
//! by a rounding rule.
//!
//! The channel count comes from each JPEG's frame header rather than being
//! asserted, so a single-channel file reads correctly. A multi-channel
//! fluorescence file is a shape no fixture proves, and it would fail the
//! index-versus-header dimension check rather than transpose silently.
//!
//! ```no_run
//! use petunia_kfbio::Scan;
//! use petunia_core::Region;
//!
//! let slide = Scan::open("test_001.kfb")?.to_scan();
//! let image = slide.default_image().unwrap();
//! let img = image.read(Region::at(0, 0).size(512, 512).level(0))?;
//! # Ok::<(), petunia_core::Error>(())
//! ```

pub mod header;
pub mod index;
pub mod scan;

pub use header::{Header, ImageRecord, Tag};
pub use index::{Level, Tile};
pub use scan::{KfbImage, KfbLevel, Scan};

pub use petunia_core::{
    Array, Axes, AxisExtent, ChannelStorage, Error, ImageDesc, ImageRole, LevelInfo, Photometric, Plane, Metadata, Region, Result, SampleType, Scan as CoreScan, metadata,
};

use std::path::Path;
use std::sync::Arc;

use petunia_core::Source;

/// Whether this file is a KFBio slide.
///
/// The check wants the first record's opening marker plus the `KFB` magic
/// behind it. It never errors, since an unreadable or unrelated file is not a
/// KFB.
///
/// `.kfb` and `.kfbf` are the same container as far as anything observable
/// says, and the corpus is `.kfb` only, so that is not proven here. Detection
/// keys on the magic rather than the extension, so a `.kfbf` that shares the
/// header shape opens through the same path, and one that does not is refused
/// rather than misread.
pub fn is_kfb(path: impl AsRef<Path>) -> bool {
    petunia_core::MmapSource::open(path.as_ref())
        .ok()
        .map(|s| Arc::new(s) as Arc<dyn Source>)
        .is_some_and(|s| is_kfb_source(&s))
}

/// [`is_kfb`] over an already-open [`Source`], for the remote dispatch path.
pub fn is_kfb_source(source: &Arc<dyn Source>) -> bool {
    source
        .range(0, header::HEADER_LEN)
        .map(|head| header::has_kfb_shape(&head))
        .unwrap_or(false)
}

/// Open a KFBio slide.
pub fn open(path: impl AsRef<Path>) -> Result<Scan> {
    Scan::open(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use petunia_core::MemSource;

    fn src(bytes: Vec<u8>) -> Arc<dyn Source> {
        Arc::new(MemSource::new(bytes))
    }

    fn shaped() -> Vec<u8> {
        let mut b = vec![0u8; header::HEADER_LEN];
        b[0..2].copy_from_slice(&((header::KIND_HEADER << 8) | 0xF1).to_le_bytes());
        b[2..4].copy_from_slice(&header::MARKER.to_le_bytes());
        b[4..8].copy_from_slice(&header::MAGIC);
        b
    }

    #[test]
    fn accepts_the_marker_plus_magic() {
        assert!(is_kfb_source(&src(shaped())));
    }

    #[test]
    fn rejects_a_bare_kfb_string() {
        let mut b = vec![0u8; header::HEADER_LEN];
        b[4..8].copy_from_slice(&header::MAGIC);
        assert!(!is_kfb_source(&src(b)));
    }

    /// The framing bytes alone are four bytes of a private scheme and could
    /// coincide, so the magic has to be there too.
    #[test]
    fn rejects_the_marker_without_the_magic() {
        let mut b = shaped();
        b[4..8].copy_from_slice(b"TIFF");
        assert!(!is_kfb_source(&src(b)));
    }

    #[test]
    fn rejects_a_short_file() {
        assert!(!is_kfb_source(&src(b"KFB\0".to_vec())));
    }

    #[test]
    fn rejects_other_vendor_magics() {
        for magic in [b"II*\0".as_slice(), b"MM\0*", b"ZISRAWFI", b"SIS\0"] {
            let mut b = vec![0u8; header::HEADER_LEN];
            b[..magic.len()].copy_from_slice(magic);
            assert!(!is_kfb_source(&src(b)), "claimed {magic:?}");
        }
    }
}
