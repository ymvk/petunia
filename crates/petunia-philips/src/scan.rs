// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The Philips scan and its pyramid.
//!
//! Structure comes from the IFDs. The base IFD plus the
//! `NewSubfileType`-reduced `level=N` IFDs form the WSI pyramid, and trailing
//! IFDs whose `ImageDescription` starts with `Macro` or `Label` are the
//! associated images. Tiles decode through [`petunia_tiff::InnerLevel`] with a
//! white fill for the format's omitted tiles.
//!
//! # Padded levels
//!
//! Every level's `ImageWidth` and `ImageLength` are padded up to a whole tile,
//! while its pixels are the base downsampled by exactly `2^N` and placed at the
//! top left, the rest white. The padding varies. A 45056 x 35840 base stores
//! its 16x level as 3072 x 2560 for a real extent of 2816 x 2240, so a
//! downsample derived from the stored dimensions is wrong by an amount that
//! grows with the coordinate. The XML repeats the padded number and is no help.
//!
//! The one field that states the true ratio is the `level=N` index in each
//! reduced IFD's `ImageDescription`, which the XML's per-level
//! `DICOM_PIXEL_SPACING` agrees with. Each level is reported at
//! `ceil(base / 2^N)` with downsample
//! `2^N`, after checking the stored size really is that extent padded within
//! its own tile grid. A file that fails the check keeps the dimension-derived
//! downsample.

use std::path::Path;
use std::sync::Arc;

use petunia_core::ImageParts;
use petunia_core::{Error, ImageDesc, ImageRole, Metadata, Result, metadata};
use petunia_tiff::tiff::tags;
use petunia_tiff::{InnerLevel, Level, open_file, Source, TiffReader, unpadded_extent};

/// White fill for the format's omitted tiles, as an 8-bit RGB background.
const PHILIPS_BACKGROUND: u8 = 255;

/// An opened Philips single-file TIFF.
pub struct Scan {
    #[allow(dead_code)]
    source: Arc<dyn Source>,
    pyramids: Vec<PhilipsPyramid>,
    properties: Metadata,
}

/// Whether `path` is a Philips `DPUfsImport` TIFF.
///
/// The check is infallible. An unreadable or non-Philips file returns `false`,
/// so the dispatcher falls back to the generic TIFF reader.
pub fn is_philips(path: &Path) -> bool {
    let Ok(source) = open_file(path) else {
        return false;
    };
    is_philips_source(&source)
}

/// Whether an already-open [`Source`] holds a Philips `DPUfsImport` TIFF.
///
/// Same rules as [`is_philips`], for callers whose slide is not a local path.
pub fn is_philips_source(source: &Arc<dyn Source>) -> bool {
    let Ok((reader, ifds)) = TiffReader::from_source(Arc::clone(source)) else {
        return false;
    };
    is_philips_tiff(&reader, &ifds)
}

/// [`is_philips_source`] over a TIFF already parsed, so a caller trying several
/// dialects walks the file's directories once for all of them.
pub fn is_philips_tiff(reader: &TiffReader, ifds: &[petunia_core::tiff::Ifd]) -> bool {
    let Some(ifd0) = ifds.first() else {
        return false;
    };
    let software = ifd0
        .get(tags::SOFTWARE)
        .and_then(|e| reader.entry_ascii(e).ok())
        .unwrap_or_default();
    if !software.starts_with("Philips") {
        return false;
    }
    ifd0.get(tags::IMAGE_DESCRIPTION)
        .and_then(|e| reader.entry_ascii(e).ok())
        .map(|d| d.contains("DPUfsImport"))
        .unwrap_or(false)
}

impl Scan {
    /// Open the Philips TIFF at `path`.
    ///
    /// # Errors
    ///
    /// As [`Scan::from_source`], plus [`Error::Io`] when the file cannot be
    /// opened.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::from_source(open_file(path.as_ref())?)
    }

    /// Parse a Philips TIFF over an already-open [`Source`].
    ///
    /// [`Scan::open`] is this over the file.
    ///
    /// # Errors
    ///
    /// [`Error::UnsupportedFormat`] when the base IFD carries no
    /// `DPUfsImport` XML, and [`Error::InvalidFormat`] when the file has no
    /// IFDs or no WSI levels.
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
    pub fn from_parsed(source: Arc<dyn Source>, reader: TiffReader, ifds: Vec<petunia_core::tiff::Ifd>) -> Result<Self> {

        let ifd0 = ifds
            .first()
            .ok_or_else(|| Error::InvalidFormat("Philips TIFF has no IFDs".into()))?;
        let xml = ifd0
            .get(tags::IMAGE_DESCRIPTION)
            .and_then(|e| reader.entry_ascii(e).ok())
            .unwrap_or_default();
        if !xml.contains("DPUfsImport") {
            return Err(Error::UnsupportedFormat(
                "not a Philips DPUfsImport TIFF".into(),
            ));
        }

        // Classify IFDs by ImageDescription: `Label` and `Macro` are the
        // associated images, and everything else is a WSI pyramid level whose
        // description says which level it is.
        let mut wsi: Vec<(Option<u32>, InnerLevel)> = Vec::new();
        let mut label: Option<InnerLevel> = None;
        let mut macro_img: Option<InnerLevel> = None;
        for ifd in &ifds {
            let desc = ifd
                .get(tags::IMAGE_DESCRIPTION)
                .and_then(|e| reader.entry_ascii(e).ok())
                .unwrap_or_default();
            let d = desc.trim_start();
            if d.starts_with("Label") {
                if label.is_none() {
                    label = Some(InnerLevel::from_ifd(Arc::clone(&source), &reader, ifd)?);
                }
            } else if d.starts_with("Macro") {
                if macro_img.is_none() {
                    macro_img = Some(InnerLevel::from_ifd(Arc::clone(&source), &reader, ifd)?);
                }
            } else {
                let mut inner = InnerLevel::from_ifd(Arc::clone(&source), &reader, ifd)?;
                inner.set_background(Some(PHILIPS_BACKGROUND));
                wsi.push((level_number(d), inner));
            }
        }
        if wsi.is_empty() {
            return Err(Error::InvalidFormat("Philips TIFF has no WSI levels".into()));
        }

        // Largest resolution first. Each level's scale is `2^N` from its
        // `level=N` and its extent is the base at that scale, since the stored
        // dimensions are tile-padded (see the module docs). A level whose
        // description carries no number, or whose stored size is not that
        // extent padded within its own tile grid, keeps the dimension-derived
        // downsample.
        wsi.sort_by_key(|l| std::cmp::Reverse(l.1.info.width));
        let base = (wsi[0].1.info.width, wsi[0].1.info.height);
        let wsi: Vec<InnerLevel> = wsi
            .into_iter()
            .map(|(n, mut inner)| {
                let scale = n.and_then(|n| 1u32.checked_shl(n));
                let extent = |d: u32| {
                    let i = &inner.info;
                    unpadded_extent((i.width, i.height), (i.tile_width, i.tile_height), base, d)
                };
                match scale.and_then(|d| extent(d).map(|e| (d, e))) {
                    Some((d, (w, h))) => {
                        inner.set_dimensions(w, h);
                        inner.set_downsample(f64::from(d));
                    }
                    None => {
                        inner.set_downsample(f64::from(base.0) / f64::from(inner.info.width.max(1)));
                    }
                }
                inner
            })
            .collect();

        let mut pyramids: Vec<PhilipsPyramid> = Vec::new();
        pyramids.push(PhilipsPyramid::build(ImageRole::Pyramid, "WSI", wsi));
        if let Some(m) = macro_img {
            pyramids.push(PhilipsPyramid::build(ImageRole::Macro, "Macro", vec![m]));
        }
        if let Some(l) = label {
            pyramids.push(PhilipsPyramid::build(ImageRole::Label, "Label", vec![l]));
        }
        let properties = build_properties(&xml);

        Ok(Scan { source, pyramids, properties })
    }
}

impl Scan {
    /// This parse, as the user-facing [`petunia_core::Scan`].
    ///
    /// This borrows rather than consumes. Every level is an `Arc`, so the call
    /// costs a handful of refcount bumps and leaves the reader's accessors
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

/// The pyramid level a WSI IFD's `ImageDescription` declares.
///
/// The reduced IFDs carry `level=N`; the base IFD carries the `DPUfsImport`
/// XML and is level 0.
fn level_number(desc: &str) -> Option<u32> {
    if let Some(rest) = desc.strip_prefix("level=") {
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        return digits.parse().ok();
    }
    desc.contains("DPUfsImport").then_some(0)
}

/// One Philips image, either the WSI pyramid or a single-level label or macro.
pub struct PhilipsPyramid {
    desc: ImageDesc,
    levels: Vec<Arc<Level>>,
}

impl PhilipsPyramid {
    fn build(role: ImageRole, name: &str, inners: Vec<InnerLevel>) -> Self {
        let base = &inners[0].info;
        let desc = ImageDesc {
            role,
            name: Some(name.to_string()),
            base_dimensions: (base.width, base.height),
            level_count: inners.len(),
            sample_type: base.sample_type,
            channel_storage: base.channel_storage,
            photometric: base.photometric,
            axes: base.axes,
        };
        let levels = inners.into_iter().map(|i| Arc::new(Level::new(i))).collect();
        PhilipsPyramid { desc, levels }
    }
}

fn build_properties(xml: &str) -> Metadata {
    let mut p = Metadata::new();
    p.insert(metadata::VENDOR, "philips");
    // The XML pixel spacing is a real optical calibration, unlike a generic
    // TIFF's print-DPI resolution tags.
    if let Some((mx, my)) = crate::xml::pixel_spacing_um(xml) {
        if mx.is_finite() && mx > 0.0 {
            p.insert(metadata::MPP_X, mx.to_string());
        }
        if my.is_finite() && my > 0.0 {
            p.insert(metadata::MPP_Y, my.to_string());
        }
    }
    if let Some(bc) = crate::xml::barcode(xml) {
        p.insert("philips.barcode", bc);
    }
    if let Some(mfr) = crate::xml::manufacturer(xml) {
        p.insert("philips.manufacturer", mfr);
    }
    p
}
