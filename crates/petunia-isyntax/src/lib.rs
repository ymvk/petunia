// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Philips iSyntax (`.isyntax` / `.i2syntax`).
//!
//! Reads in full on both header layouts. The plain-text XML header gives
//! dimensions, pyramid depth, physical pixel size, the colour model and the two
//! associated images, and the slide's own pixels are reconstructed from the
//! vendor wavelet codec at any level, over any window.
//!
//! # The two versions, and why the extension does not name them
//!
//! iSyntax comes in two incompatible layouts, and the file extension does not
//! say which. The header attribute `PIM_DP_UFS_INTERFACE_VERSION` does, where
//! `5.0` is v1 and `100.x` is v2. Both extensions carry both versions in
//! practice, so a reader that switched on the extension would take the wrong
//! path on most real files.
//!
//! They are also distinguishable at byte 0, since v1 opens with an `<?xml?>`
//! prolog and v2 goes straight to `<DataObject`.
//!
//! | | v1 | v2 |
//! | --- | --- | --- |
//! | `PIM_DP_UFS_INTERFACE_VERSION` | `5.0` | `100.4` / `100.5` |
//! | header | `<?xml?>` prolog | none |
//! | block index | one base64 `UFS_IMAGE_BLOCK_HEADER_TABLE` | `UFS_IMAGE_CLUSTER_HEADER_TABLE` + structured `UFS_IMAGE_BLOCK_HEADERS` |
//! | extra grouping | blocks only | blocks inside clusters |
//! | `UFS_IMAGE_BLOCK_COMPRESSION_METHOD` | `16` | `19` |
//! | codec, per the file's own `DICOM_DERIVATION_DESCRIPTION` | `DWT=1 \| Compressor=16` | `DWT=LeGall53 \| Compressor=Hulsken2` |
//!
//! Note the last row, where the file states its own codec. The wavelet is
//! LeGall 5/3,
//! which [`petunia_jpeg2000`]'s `dwt` module already implements; only the
//! entropy stage, in two mutually incompatible versions, is vendor-specific.
//!
//! # The codec
//!
//! [`codec`] is written from the algorithm's published specification, Bas
//! Hulsken, "Fast Compression Method for Medical Images on the Web",
//! arXiv:2005.08713, whose author states it is the method iSyntax uses. Three
//! details the paper leaves open were established against real files, and the
//! module docs name all three, because each is a trap that produces
//! plausible-looking wrong pixels.
//!
//! Four modules do the pixel work. [`codec`] turns a codeblock into signed
//! wavelet coefficients, covering the header, Huffman tree, zero-run expansion
//! and bitplane assembly for both compressor versions. [`blocks`] says which
//! codeblock holds which coefficients on both index layouts, which is the
//! harder half. [`wsi`] runs the inverse 5/3 wavelet across scales, the inverse
//! YCoCg, and the crop that removes the wavelet padding the axis ranges
//! include. [`header`] parses the XML.
//!
//! Slides are commonly lossy, and `DP_WAVELET_QUANTIZER` is nonzero on most
//! files.
//! It needs no handling, because the encoder implements it by dropping low
//! bitplanes and each block's bitmask records which survive, and it is reported
//! as `isyntax.lossy`.

// The modules `x86_v3_copy!` compiles a second time wrap their items in
// this. Here it passes them through; inside the copy it stamps them.
macro_rules! x86_v3_items {
    ($($items:tt)*) => { $($items)* };
}

pub mod blocks;
pub mod codec;
mod color;
pub mod header;
pub mod scan;
mod scratch;
pub mod wsi;
pub mod xml;

petunia_macros::x86_v3_copy! {
    mod v3 = [color];
    /// Convert `Y`, `Co` and `Cg` planes to interleaved RGB bytes, as
    /// [`color::ycocg_rgb_interleaved`].
    fn ycocg_rgb_interleaved = color::ycocg_rgb_interleaved;
    /// Convert `Y`, `Co` and `Cg` planes to RGB planes, as
    /// [`color::ycocg_rgb_planar`].
    fn ycocg_rgb_planar = color::ycocg_rgb_planar;
}

pub use blocks::{BlockIndex, BlockTemplate, Codeblock};
pub use codec::{BitReader, BlockHeader, Compressor, HuffmanTree};
pub use header::{Header, ImageKind, ScannedImage};
pub use scan::{IsyntaxImage, IsyntaxLevel, Scan};
pub use wsi::{BandOrder, Geometry};

pub use petunia_core::{
    Array, Error, ImageDesc, ImageRole, LevelInfo, Photometric, Plane, Metadata, Region, Result, SampleType, Scan as CoreScan, metadata,
};

use std::path::Path;
use std::sync::Arc;

use petunia_core::Source;

/// Whether this file is an iSyntax.
///
/// The header is plain text, so the check wants the root element plus the
/// interface version attribute that names the layout. It never errors, because
/// an unreadable or unrelated file is not an iSyntax.
pub fn is_isyntax(path: impl AsRef<Path>) -> bool {
    petunia_core::MmapSource::open(path.as_ref())
        .ok()
        .map(|s| Arc::new(s) as Arc<dyn Source>)
        .is_some_and(|s| is_isyntax_source(&s))
}

/// [`is_isyntax`] over an already-open [`Source`].
///
/// Reads a 64 KB prefix, because v1 puts an `<?xml?>` prolog before the root
/// and both versions state the interface version within the first few hundred
/// bytes.
pub fn is_isyntax_source(source: &Arc<dyn Source>) -> bool {
    let probe = (source.len() as usize).min(64 << 10);
    source
        .range(0, probe)
        .map(|head| has_isyntax_shape(&head))
        .unwrap_or(false)
}

/// Whether this prefix opens like an iSyntax header.
///
/// Three things are checked, and the first is what makes it unambiguous. The
/// file must begin with XML. An iSyntax opens with `<?xml` on v1 or
/// `<DataObject` on v2, so requiring the first non-blank byte to be `<`
/// separates it from Philips *TIFF*, which carries a `DPUfsImport` block of its
/// own inside a TIFF tag and would otherwise be a live collision. The two are
/// the same vendor describing the same scanner in the same schema.
pub fn has_isyntax_shape(head: &[u8]) -> bool {
    let window = &head[..head.len().min(64 << 10)];
    let starts_with_xml = window
        .iter()
        .find(|b| !b.is_ascii_whitespace())
        .is_some_and(|&b| b == b'<');
    starts_with_xml
        && contains(window, b"ObjectType=\"DPUfsImport\"")
        && contains(window, b"PIM_DP_UFS_INTERFACE_VERSION")
}

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    hay.len() >= needle.len() && hay.windows(needle.len()).any(|w| w == needle)
}

/// Open an iSyntax slide.
pub fn open(path: impl AsRef<Path>) -> Result<Scan> {
    Scan::open(path)
}

/// The block layout a header declares.
///
/// Read from `PIM_DP_UFS_INTERFACE_VERSION` and never from the file extension.
/// Extension and version do not correlate, so going by the extension gives the
/// wrong block layout and the wrong compressor. See the crate docs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Version {
    /// `5.0`, with one flat block-header table and compression method 16.
    V1,
    /// `100.x`, with blocks grouped into clusters and compression method 19.
    V2,
}

impl Version {
    /// Classify a `PIM_DP_UFS_INTERFACE_VERSION` string.
    ///
    /// Keyed on the major component so a `100.5` file is treated as the `100.4`
    /// files in this corpus are; both spellings occur in files in the wild.
    pub fn from_interface_version(s: &str) -> Option<Version> {
        let major: u32 = s.trim().split('.').next()?.parse().ok()?;
        match major {
            5 => Some(Version::V1),
            100 => Some(Version::V2),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_needs_the_root_object_and_the_version_attribute() {
        assert!(has_isyntax_shape(
            br#"<DataObject ObjectType="DPUfsImport"><Attribute Name="PIM_DP_UFS_INTERFACE_VERSION">100.4</Attribute>"#
        ));
        // The root alone is not enough, and neither is the attribute alone.
        assert!(!has_isyntax_shape(br#"<DataObject ObjectType="DPUfsImport"/>"#));
        assert!(!has_isyntax_shape(br#"<Attribute Name="PIM_DP_UFS_INTERFACE_VERSION"/>"#));
        assert!(!has_isyntax_shape(b""));
    }

    /// Philips *TIFF* carries a `DPUfsImport` block too, inside a TIFF tag, and
    /// it is the same vendor describing the same scanner in the same schema.
    ///
    /// A file that begins with a TIFF magic is never an iSyntax, whatever its
    /// XML says.
    #[test]
    fn detection_rejects_a_tiff_carrying_the_same_schema() {
        for magic in [b"II*\0".as_slice(), b"II+\0", b"MM\0*"] {
            let mut b = magic.to_vec();
            b.extend_from_slice(
                br#"<DataObject ObjectType="DPUfsImport"><Attribute Name="PIM_DP_UFS_INTERFACE_VERSION">5.0</Attribute>"#,
            );
            assert!(!has_isyntax_shape(&b), "{magic:?} must not be claimed as an iSyntax");
        }
    }

    /// v1 leads with an `<?xml?>` prolog and v2 with `<DataObject`; both are
    /// "begins with XML".
    #[test]
    fn both_header_spellings_are_accepted() {
        let v1 = br#"<?xml version="1.0"?><DataObject ObjectType="DPUfsImport"><Attribute Name="PIM_DP_UFS_INTERFACE_VERSION">5.0</Attribute>"#;
        assert!(has_isyntax_shape(v1));
    }

    /// Every spelling the corpus and files in the wild have shown.
    #[test]
    fn interface_version_selects_the_layout() {
        assert_eq!(Version::from_interface_version("5.0"), Some(Version::V1));
        assert_eq!(Version::from_interface_version("100.4"), Some(Version::V2));
        assert_eq!(Version::from_interface_version("100.5"), Some(Version::V2));
        // An unknown major is not guessed at.
        assert_eq!(Version::from_interface_version("7.0"), None);
        assert_eq!(Version::from_interface_version(""), None);
    }
}
