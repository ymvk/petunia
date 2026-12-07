// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The Huron scan and its pyramid.
//!
//! A Huron `.tif` opens through [`petunia_tiff`] with correct pixels but does
//! not come out as a slide. Huron marks none of its levels
//! `NewSubfileType = 1`, so the generic reader sees several unrelated images
//! and reports the base as a one-level pyramid. A caller asking for a coarse
//! view then gets the full-resolution level and resamples tens of megabytes to
//! reach something the file already stores. The label and macro come back with
//! no role, and one IFD is silently a duplicate. The work here is structural.
//!
//! # The IFD layout
//!
//! ```text
//! IFD 0   6022 x 10503  tiled   PageNumber 0/4   pyramid level 0  (/1)
//! IFD 1    377 x   657  STRIP   PageNumber 1/4   uncompressed duplicate
//! IFD 2   1506 x  2626  tiled   PageNumber 2/4   pyramid level 1  (/4)
//! IFD 3    377 x   657  tiled   PageNumber 3/4   pyramid level 2  (/16)
//! IFD 4    250 x   230  strip   "label 250x230"  ImageRole::Label
//! IFD 5    273 x   530  strip   "macro 273x530"  ImageRole::Macro
//! ```
//!
//! Three properties of that layout are not guessable.
//!
//! - The pyramid steps by 4 rather than 2, so a caller assuming halving picks
//!   the wrong level.
//! - IFD 1 is a thumbnail rather than a level. It duplicates the /16 level, and
//!   is always stored uncompressed and stripped even when the rest of the file
//!   is tiled JPEG. The published layout puts the thumbnail second in the file,
//!   and this reader follows that positional rule. It is surfaced as
//!   [`ImageRole::Thumbnail`] rather than dropped, being the only losslessly
//!   stored overview in an otherwise lossy file.
//! - `PageNumber` is not the pyramid order, so levels are ordered by size
//!   rather than by the tag that looks like it should order them.
//!
//! Huron tiles do not overlap, so each level is a [`petunia_tiff::Level`] over
//! the shared decoder with no stitching layer of its own.

use std::path::Path;
use std::sync::Arc;

use petunia_core::{Error, ImageDesc, ImageRole, Metadata, Result, metadata};
use petunia_tiff::tiff::tags;
use petunia_tiff::{Ifd, InnerLevel, Level, open_file, Source, TiffReader};

use petunia_core::ImageParts;
use crate::meta::Meta;

/// TIFF baseline `Make`, which Huron sets to `"Huron Digital Pathology"`.
///
/// This is the cleanest detection key in the file. `ImageDescription` also
/// identifies it, but only on the base IFD and only by the shape of its
/// contents.
const TAG_MAKE: u16 = 271;
const TAG_MODEL: u16 = 272;

/// The kind of image one Huron IFD holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Level,
    /// The stripped duplicate of the coarsest level.
    Thumbnail,
    Label,
    Macro,
}

/// Whether `path` is a Huron TIFF.
///
/// The check never errors. An unreadable or non-Huron file returns `false`, so
/// the dispatcher falls through to the generic reader.
pub fn is_huron(path: &Path) -> bool {
    let Ok(source) = open_file(path) else {
        return false;
    };
    is_huron_source(&source)
}

/// [`is_huron`] over an already-open [`Source`], for the remote dispatch path.
///
/// This requires a *vendor* string rather than the description shape alone.
/// `.tif` is shared with Philips, Trestle and generic TIFF, and a sniff that
/// can false-positive on those is worse than no sniff at all.
pub fn is_huron_source(source: &Arc<dyn Source>) -> bool {
    let Ok((reader, ifds)) = TiffReader::from_source(Arc::clone(source)) else {
        return false;
    };
    is_huron_tiff(&reader, &ifds)
}

/// [`is_huron_source`] over a TIFF already parsed, so a caller trying several
/// dialects walks the file's directories once for all of them.
pub fn is_huron_tiff(reader: &TiffReader, ifds: &[Ifd]) -> bool {
    let Some(ifd0) = ifds.first() else {
        return false;
    };
    let ascii = |tag: u16| {
        ifd0.get(tag)
            .and_then(|e| reader.entry_ascii(e).ok())
            .unwrap_or_default()
    };
    ascii(TAG_MAKE).starts_with("Huron")
        || ascii(tags::SOFTWARE).starts_with("MACROscan")
}

/// An opened Huron slide.
pub struct Scan {
    #[allow(dead_code)]
    source: Arc<dyn Source>,
    pyramids: Vec<HuronPyramid>,
    properties: Metadata,
}

impl Scan {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let source: Arc<dyn Source> = open_file(path.as_ref())?;
        Self::from_source(source)
    }

    /// Parse a Huron TIFF over an already-open [`Source`].
    ///
    /// Huron is a single self-contained file with no sidecars, unlike Trestle,
    /// so this reader works unchanged over a remote or in-memory source.
    pub fn from_source(source: Arc<dyn Source>) -> Result<Self> {
        let (reader, ifds) = TiffReader::from_source(Arc::clone(&source))?;
        Self::from_parsed(source, reader, ifds)
    }

    /// [`Scan::from_source`] for a caller that has walked the file's
    /// directories already: `reader` and `ifds` are what
    /// [`TiffReader::from_source`] returned for this `source`, and are not
    /// read again.
    ///
    /// # Errors
    ///
    /// As [`Scan::from_source`].
    pub fn from_parsed(source: Arc<dyn Source>, reader: TiffReader, ifds: Vec<Ifd>) -> Result<Self> {
        let ifd0 = ifds
            .first()
            .ok_or_else(|| Error::InvalidFormat("Huron TIFF has no IFDs".into()))?;

        let ascii = |ifd: &Ifd, tag: u16| {
            ifd.get(tag)
                .and_then(|e| reader.entry_ascii(e).ok())
                .unwrap_or_default()
        };
        let make = ascii(ifd0, TAG_MAKE);
        let software = ascii(ifd0, tags::SOFTWARE);
        if !make.starts_with("Huron") && !software.starts_with("MACROscan") {
            return Err(Error::UnsupportedFormat(
                "not a Huron TIFF (no `Huron` Make, no `MACROscan` Software)".into(),
            ));
        }
        let meta = Meta::parse(&ascii(ifd0, tags::IMAGE_DESCRIPTION));

        // ---- classify every IFD ------------------------------------------
        let mut levels: Vec<InnerLevel> = Vec::new();
        let mut thumbnail: Option<InnerLevel> = None;
        let mut label: Option<InnerLevel> = None;
        let mut macro_: Option<InnerLevel> = None;
        for (i, ifd) in ifds.iter().enumerate() {
            let desc = ascii(ifd, tags::IMAGE_DESCRIPTION);
            let subfile = ifd
                .get(tags::NEW_SUBFILE_TYPE)
                .and_then(|e| reader.entry_scalar_u32(e).ok())
                .unwrap_or(0);
            let mut inner = InnerLevel::from_ifd(Arc::clone(&source), &reader, ifd)?;
            match classify(i, subfile, desc.trim(), inner.tiled()) {
                Kind::Level => levels.push(inner),
                // Keep only the first of each; a second would mean an IFD
                // layout this reader has not seen, and quietly overwriting is
                // how that surprise gets lost.
                Kind::Thumbnail => {
                    inner.set_downsample(1.0);
                    thumbnail.get_or_insert(inner);
                }
                Kind::Label => {
                    inner.set_downsample(1.0);
                    label.get_or_insert(inner);
                }
                Kind::Macro => {
                    inner.set_downsample(1.0);
                    macro_.get_or_insert(inner);
                }
            }
        }
        if levels.is_empty() {
            return Err(Error::InvalidFormat(
                "Huron TIFF has no pyramid levels".into(),
            ));
        }

        // Coarsest last, and `downsample` relative to the base. Huron steps by
        // 4, and the dimensions are `ceil`-rounded at each step, so the ratios
        // are not exactly integral (6022/1506 = 3.998) - which is why this is
        // measured per level rather than assumed.
        levels.sort_by_key(|l| std::cmp::Reverse(l.info.width));
        let base_w = f64::from(levels[0].info.width.max(1));
        for lvl in &mut levels {
            let ds = base_w / f64::from(lvl.info.width.max(1));
            lvl.set_downsample(ds);
        }

        let wsi: Vec<std::sync::Arc<Level>> = levels
            .into_iter()
            .map(|l| std::sync::Arc::new(Level::new(l)))
            .collect();
        let mut pyramids = vec![HuronPyramid::new(ImageRole::Pyramid, "WSI", wsi)];
        for (role, name, inner) in [
            (ImageRole::Label, "Label", label),
            (ImageRole::Macro, "Macro", macro_),
            (ImageRole::Thumbnail, "Thumbnail", thumbnail),
        ] {
            if let Some(inner) = inner {
                pyramids.push(HuronPyramid::new(
                    role,
                    name,
                    vec![std::sync::Arc::new(Level::new(inner))],
                ));
            }
        }

        // The TIFF resolution tags say the same thing as `Resolution` in the
        // description, in a different unit. Kept as the fallback (and, in the
        // tests, as the cross-check): the tags are the conventional mpp source,
        // so preferring the description must not disagree with them.
        let unit = ifd0
            .get(tags::RESOLUTION_UNIT)
            .and_then(|e| reader.entry_scalar_u32(e).ok())
            .unwrap_or(0) as u16;
        let res_mpp = |tag: u16| {
            ifd0.get(tag)
                .and_then(|e| reader.entry_rational_f64(e).ok())
                .and_then(|v| petunia_tiff::mpp_from_resolution(v, unit))
        };
        let properties = build_properties(
            &meta,
            &make,
            &software,
            &ascii(ifd0, TAG_MODEL),
            (res_mpp(tags::X_RESOLUTION), res_mpp(tags::Y_RESOLUTION)),
        );
        Ok(Scan { source, pyramids, properties })
    }
}

/// Decide what an IFD is, following the layout Huron documents.
///
/// - Label / macro name themselves in `ImageDescription` (`label 250x230`),
///   and are also flagged by `NewSubfileType` 1 and 9. The text is checked
///   first because it is unambiguous, while `NewSubfileType` 1 is a generic
///   TIFF "reduced resolution" flag that a level could in principle carry.
/// - The thumbnail is the second image in the file, and is stripped where
///   the pyramid levels are tiled.
/// - Everything else is a pyramid level.
///
/// The positional thumbnail rule is the vendor-documented one, and the pixels
/// corroborate it. That IFD and the /16 level are the same image, identical
/// byte for byte where the file is uncompressed and differing only by codec
/// loss where it is not. Electing the duplicate by geometry would misfile a
/// thumbnail whose size happened to match no level, turning it into a bogus
/// level.
fn classify(index: usize, subfile_type: u32, desc: &str, tiled: bool) -> Kind {
    let first = desc.split_whitespace().next().unwrap_or("");
    if first.eq_ignore_ascii_case("label") || subfile_type == 1 {
        return Kind::Label;
    }
    if first.eq_ignore_ascii_case("macro") || subfile_type == 9 {
        return Kind::Macro;
    }
    if index == 1 && !tiled {
        return Kind::Thumbnail;
    }
    Kind::Level
}

impl Scan {
    /// This parse, as the user-facing [`petunia_core::Scan`].
    ///
    /// This borrows rather than consumes. Every level is an `Arc`, so the call
    /// is a handful of refcount bumps and the reader's own accessors stay
    /// usable.
    pub fn to_scan(&self) -> petunia_core::Scan {
        let images = self
            .pyramids
            .iter()
            .map(|p| ImageParts {
                desc: p.desc.clone(),
                levels: p
                    .levels
                    .iter()
                    .map(|l| Arc::clone(l) as Arc<dyn petunia_core::LevelBackend>)
                    .collect(),
                channels: Vec::new(),
                icc_profile: None,
                default_plane: p.desc.middle_plane(),
            })
            .collect();
        petunia_core::Scan::from_parts(images, self.properties.clone(), 0)
    }
}

/// One Huron image, either the WSI pyramid or a single-level associated image.
pub struct HuronPyramid {
    desc: ImageDesc,
    levels: Vec<std::sync::Arc<Level>>,
}

impl HuronPyramid {
    fn new(role: ImageRole, name: &str, levels: Vec<std::sync::Arc<Level>>) -> Self {
        let base = levels[0].level_info();
        let desc = ImageDesc {
            role,
            name: Some(name.to_string()),
            base_dimensions: (base.width, base.height),
            level_count: levels.len(),
            sample_type: base.sample_type,
            channel_storage: base.channel_storage,
            photometric: base.photometric,
            axes: base.axes,
        };
        HuronPyramid { desc, levels }
    }
}


fn build_properties(
    meta: &Meta,
    make: &str,
    software: &str,
    model: &str,
    resolution_mpp: (Option<f64>, Option<f64>),
) -> Metadata {
    let mut p = Metadata::new();
    p.insert(metadata::VENDOR, "huron");
    // `Resolution = 0.40 um` is the vendor's own statement, in microns, and is
    // preferred. The TIFF resolution tags are the fallback and say the same
    // thing (25000 px/cm -> 0.4 um/px on every known file), so preferring the
    // description must not change the answer.
    let described = meta.mpp();
    if let Some(mpp) = described.or(resolution_mpp.0) {
        p.insert(metadata::MPP_X, mpp.to_string());
    }
    if let Some(mpp) = described.or(resolution_mpp.1) {
        p.insert(metadata::MPP_Y, mpp.to_string());
    }
    // Always expose the derived tag values too, so a disagreement between the
    // two statements is visible rather than silently resolved.
    if let Some(v) = resolution_mpp.0 {
        p.insert("huron.resolution_tag_mpp_x", v.to_string());
    }
    if let Some(v) = resolution_mpp.1 {
        p.insert("huron.resolution_tag_mpp_y", v.to_string());
    }
    // No objective power. Huron's own description does not carry one - the
    // corpus files are 20x and 40x and say so nowhere in the file - and
    // deriving it from the pixel size would be a convention dressed up as a
    // measurement.
    if !make.is_empty() {
        p.insert("huron.make", make);
    }
    if !model.is_empty() {
        p.insert("huron.model", model);
    }
    if !software.is_empty() {
        p.insert("huron.software", software);
    }
    for (k, v) in meta.iter() {
        // `Scan Size` -> `huron.scan_size`
        let key: String = k
            .chars()
            .map(|c| if c.is_whitespace() { '_' } else { c.to_ascii_lowercase() })
            .collect();
        p.insert(format!("huron.{key}"), v);
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every known Huron file layout in one table, with the classification
    /// this reader has to produce for each.
    #[test]
    fn classifies_the_corpus_layout() {
        //          (index, NewSubfileType, description,      tiled)
        let ifds = [
            (0usize, 2u32, "Scan Size = 2.41x4.20 mm", true, Kind::Level),
            (1, 0, "", false, Kind::Thumbnail),
            (2, 0, "", true, Kind::Level),
            (3, 0, "", true, Kind::Level),
            (4, 1, "label 250x230", false, Kind::Label),
            (5, 9, "macro 273x530", false, Kind::Macro),
        ];
        for (i, sft, desc, tiled, want) in ifds {
            assert_eq!(classify(i, sft, desc, tiled), want, "IFD {i}");
        }
    }

    #[test]
    fn label_and_macro_are_found_by_text_or_by_subfile_type() {
        // Text alone, with no flag.
        assert_eq!(classify(4, 0, "label 250x230", false), Kind::Label);
        assert_eq!(classify(5, 0, "MACRO 273x530", false), Kind::Macro);
        // Flag alone, with no text.
        assert_eq!(classify(4, 1, "", false), Kind::Label);
        assert_eq!(classify(5, 9, "", false), Kind::Macro);
    }

    /// The thumbnail is the *second* image and is stripped.
    ///
    /// A tiled IFD at index 1 is a pyramid level, which is what keeps the
    /// positional rule from eating a level in a file shaped differently.
    #[test]
    fn only_a_stripped_second_ifd_is_the_thumbnail() {
        assert_eq!(classify(1, 0, "", false), Kind::Thumbnail);
        assert_eq!(classify(1, 0, "", true), Kind::Level);
        // Position matters: a stripped IFD anywhere else is not the thumbnail.
        assert_eq!(classify(2, 0, "", false), Kind::Level);
        assert_eq!(classify(0, 2, "", false), Kind::Level);
    }

    /// The base IFD carries `NewSubfileType = 2` ("page of a multi-page
    /// image"), which must not be mistaken for the label's 1.
    #[test]
    fn the_base_ifd_is_a_level_despite_its_subfile_type() {
        assert_eq!(classify(0, 2, "Scan Size = 2.41x4.20 mm", true), Kind::Level);
    }

    #[test]
    fn properties_omit_an_mpp_the_file_did_not_state() {
        let p = build_properties(&Meta::parse("Source = Bright Field"), "Huron", "", "", (None, None));
        assert_eq!(p.get(metadata::MPP_X), None);
        assert_eq!(p.vendor(), Some("huron"));
        assert_eq!(p.get("huron.source"), Some("Bright Field"));
    }

    #[test]
    fn property_keys_are_lowercased_with_underscores() {
        let p = build_properties(&Meta::parse("Compress Option = JPEG"), "", "", "", (None, None));
        assert_eq!(p.get("huron.compress_option"), Some("JPEG"));
    }
}
