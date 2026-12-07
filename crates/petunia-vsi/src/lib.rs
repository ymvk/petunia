// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Self-contained reader for Olympus VSI whole-slide images.
//!
//! A VSI slide is two things on disk, a small `.vsi` header file and a
//! sibling `_<basename>_` directory holding one `.ets` per image. The `.vsi` is
//! 1-2 MB and contains no slide pixels at all; every pyramid is in the `.ets`
//! files, which run to hundreds of megabytes.
//!
//! That split is what a generic reader gets wrong. A `.vsi` opens as an
//! ordinary classic TIFF and returns a handful of preview images a few hundred
//! pixels across, with the slide itself nowhere in the result.
//!
//! # Layout
//!
//! - [`meta`] walks the `.vsi`'s vendor tag tree, a linked list of blocks and
//!   variable-length fields that begins immediately after the TIFF header and
//!   shares nothing with TIFF but the first eight bytes. Names, image
//!   rectangles, stage origins and the physical pixel size are all here.
//! - [`ets`] parses an `.ets`: a fixed header and a flat tile index giving each
//!   tile's grid position, focal plane, pyramid level and byte range. The record
//!   size follows the header's dimension count.
//! - [`ifd`] reads the `.vsi`'s few TIFF IFDs, which hold the preview images.
//! - [`tags`] names the `.vsi` tag ids.
//! - [`scan`] assembles the images, decides which entry is the slide, and reads
//!   regions.
//!
//! # Pixels
//!
//! Most `.ets` tiles are standalone JPEG 2000 codestreams using ICT and the 9/7
//! irreversible wavelet, so [`petunia_jpeg2000`] carries the pixel path and
//! there is no vendor codec. The tiles butt-join on a regular grid with no
//! overlap, which makes a region read a crop out of whole tiles rather than the
//! slot arithmetic an overlapping format needs.
//!
//! Tiles come in two shapes, JPEG 2000 codestreams and raw samples, which the
//! `.ets` header distinguishes along with the pixel type and channel count. A
//! JPEG 2000 tile is still cross-checked against its own `SIZ` marker, which is
//! independent of that header.
//!
//! # Scope
//!
//! Focal planes read. An `.ets` whose index carries a populated extra
//! dimension is exposed on the Z axis, one plane per index. The container does
//! not name its axes, so treating that axis as Z rather than T rests on pixels,
//! which defocus symmetrically about the middle plane the way a focus sweep
//! does and a time series does not. A file with two populated extra dimensions
//! is refused by name, because the slot order would then have to say which is
//! which and nothing in the file does.
//!
//! A VSI is multi-file, so it cannot be opened remotely, because one URL
//! cannot name a header plus a directory of tile files. A `.vsi` copied
//! without its directory is refused too, naming the missing `.ets`. Every
//! entry backed by one also carries a small inline preview, so falling back to
//! those would open the lone header as a successful few-hundred-pixel slide
//! that nothing downstream could tell from a real one.
//!
//! ```no_run
//! use petunia_vsi::Scan;
//! use petunia_core::Region;
//!
//! let slide = Scan::open("test_001.vsi")?.to_scan();
//! let image = slide.default_image().unwrap();
//! let img = image.read(Region::at(0, 0).size(512, 512).level(0))?;
//! # Ok::<(), petunia_core::Error>(())
//! ```

pub mod ets;
pub mod ifd;
pub mod meta;
pub mod scan;
pub mod tags;

pub use ets::{Ets, TileEntry};
pub use ifd::Preview;
pub use meta::Meta;
pub use scan::{Scan, VsiImage, VsiLevel, ets_path};

pub use petunia_core::{
    Array, Axes, AxisExtent, ChannelStorage, Error, ImageDesc, ImageRole, LevelInfo, Photometric, Plane, Metadata, Region, Result, SampleType, Scan as CoreScan, metadata,
};

use std::path::Path;
use std::sync::Arc;

use petunia_core::Source;

/// Whether this file is a `.vsi`.
///
/// A `.vsi` starts with a classic little-endian TIFF header, which it shares
/// with Philips, Trestle and every generic TIFF in the tree, so the header
/// alone proves nothing. What follows it does. An Olympus metadata block
/// (`0x18 0x00 'I' 'S'`) sits at offset 8, exactly where a plain TIFF has the
/// first IFD's bytes or padding. Both together are the test, and it never
/// errors, because an unreadable or unrelated file is not a VSI.
///
/// This checks the header file only. A `.vsi` whose `_<basename>_`
/// directory is missing is still recognisably a `.vsi`; it fails at
/// [`Scan::open`] with a message naming the directory, which is a better
/// outcome than declining to recognise it.
pub fn is_vsi(path: impl AsRef<Path>) -> bool {
    petunia_core::MmapSource::open(path.as_ref())
        .ok()
        .map(|s| Arc::new(s) as Arc<dyn Source>)
        .is_some_and(|s| is_vsi_source(&s))
}

/// [`is_vsi`] over an already-open [`Source`].
pub fn is_vsi_source(source: &Arc<dyn Source>) -> bool {
    source
        .range(0, 8 + meta::BLOCK_HEADER_LEN)
        .map(|head| meta::has_vsi_shape(&head))
        .unwrap_or(false)
}

/// Open a VSI slide.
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

    #[test]
    fn is_vsi_rejects_a_plain_classic_tiff() {
        let mut b = vec![0u8; 64];
        b[..4].copy_from_slice(b"II*\0");
        assert!(!is_vsi_source(&src(b)));
    }

    #[test]
    fn is_vsi_accepts_the_tiff_header_plus_the_olympus_block() {
        let mut b = vec![0u8; 64];
        b[..4].copy_from_slice(b"II*\0");
        b[8..12].copy_from_slice(&meta::BLOCK_MAGIC);
        assert!(is_vsi_source(&src(b)));
    }

    /// The block magic on its own is two bytes and could fall anywhere.
    ///
    /// It only counts behind a classic little-endian TIFF header.
    #[test]
    fn is_vsi_rejects_the_block_magic_without_the_tiff_header() {
        let mut b = vec![0u8; 64];
        b[..4].copy_from_slice(b"II+\0");
        b[8..12].copy_from_slice(&meta::BLOCK_MAGIC);
        assert!(!is_vsi_source(&src(b)));
    }

    #[test]
    fn is_vsi_rejects_a_short_file() {
        assert!(!is_vsi_source(&src(b"II*\0".to_vec())));
    }
}
