// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The Ventana scan and its pyramid.
//!
//! # Two dialects, where a stored tile means different things
//!
//! A BIF's base IFD is a grid of JPEG tiles, but what those tiles are differs
//! by scanner generation, and reading one as the other produces a slide with
//! duplicated seams and dimensions off by about 10%.
//!
//! - Pre-stitched, where `Software` is `ScanOutputManager`: the scanner has
//!   already composited the camera frames, and the stored tiles are a re-tiling
//!   of the finished image that butt-joins. See [`Dialect`].
//! - Raw frames, where `Software` is `StitchEncode.exe`: each stored tile is a
//!   camera frame, and adjacent frames overlap by roughly 90 to 190 px, so the
//!   stored `ImageWidth` and `ImageLength` describe the frame grid rather than
//!   the slide. The overlaps come from the joint records and are taken out; see
//!   [`crate::stitch`] for the layout.
//!
//! A multi-area slide packs its areas into the one stored raster with blank
//! tiles between them, so un-overlapping that raster places every area at once.
//!
//! The overlaps live in `<TileJointInfo>` elements in the base IFD's XMP, one
//! per adjacent frame pair, carrying `OverlapX`, `OverlapY`, a `Direction` and
//! a `FlagJoined`. Frames are numbered serpentine, alternating direction each
//! row, which every joint's declared direction agrees with.
//!
//! # IFD layout
//!
//! ```text
//! ImageDescription            role
//! "Label Image"/"Label_Image"  ImageRole::Macro
//! "Thumbnail"                  ImageRole::Thumbnail
//! "Probability_Image"          an extra 1-channel image
//! "level=N mag=M quality=Q"    pyramid level N
//! ```
//!
//! Levels state their own index and magnification, so ordering needs no
//! inference. The ICC profile is on the base level.

use std::path::Path;
use std::sync::Arc;

use petunia_core::{Error, ImageDesc, ImageRole, Metadata, Result, metadata};
use petunia_tiff::tiff::tags;
use petunia_tiff::{Ifd, InnerLevel, Level, open_file, Source, TiffReader};

use crate::stitch::{half, Grid, StitchLevel};

use crate::meta::Meta;

/// TIFF tag 700, the XMP packet Ventana writes its metadata into.
const TAG_XMP: u16 = 700;

/// The two shapes a BIF's stored tiles can take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    /// The stored raster is the finished slide, and its tiles butt-join.
    ///
    /// Established on pixels rather than from the metadata. The last column of
    /// one tile matches the first column of its right neighbour far more
    /// closely than any assumed overlap does, so the tiles are adjacent.
    PreStitched,
    /// Each stored tile is a raw camera frame and the frames overlap, so the
    /// reader takes the overlaps out.
    ///
    /// See [`crate::stitch`] for the layout.
    RawFrames,
}

/// Whether `path` is a Ventana BIF.
///
/// Infallible; an unreadable file is `false`.
pub fn is_ventana(path: &Path) -> bool {
    let Ok(source) = open_file(path) else {
        return false;
    };
    is_ventana_source(&source)
}

/// [`is_ventana`] over an already-open [`Source`].
///
/// The detection key is an `iScan` element in the XMP tag's XML. A `.bif` name
/// is unambiguous, but the same content also ships as `.tif`, so this has to
/// hold its own against the other TIFF dialects.
pub fn is_ventana_source(source: &Arc<dyn Source>) -> bool {
    let Ok((reader, ifds)) = TiffReader::from_source(Arc::clone(source)) else {
        return false;
    };
    is_ventana_tiff(&reader, &ifds)
}

/// [`is_ventana_source`] over a TIFF already parsed, so a caller trying several
/// dialects walks the file's directories once for all of them.
pub fn is_ventana_tiff(reader: &TiffReader, ifds: &[Ifd]) -> bool {
    ifds.first()
        .and_then(|ifd| xmp(reader, ifd))
        .is_some_and(|x| Meta::is_ventana(&x))
}

/// Read the XMP packet as text.
///
/// It is `BYTE`-typed rather than `ASCII`, and on the base IFD it can be
/// megabytes, so this caps what it will materialise. The elements this reader
/// needs are in the first few hundred bytes, but the `<ImageInfo>` blocks trail
/// the `<TileJointInfo>` list on some files, so the cap has to be generous
/// rather than tight.
fn xmp(reader: &TiffReader, ifd: &Ifd) -> Option<String> {
    let e = ifd.get(TAG_XMP)?;
    let mut bytes = reader.entry_bytes(e).ok()?;
    // The document ends at its first NUL, if it has one.
    if let Ok(text) = std::ffi::CStr::from_bytes_until_nul(&bytes) {
        let end = text.to_bytes().len();
        bytes.truncate(end);
    }
    // Nearly every document is valid UTF-8, which is checked a word at a
    // time and kept as it is; only another one is rewritten.
    Some(String::from_utf8(bytes).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
}

/// The role one IFD declares in its `ImageDescription`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A pyramid level, with its stated index.
    Level(u32),
    Macro,
    Thumbnail,
    Probability,
    Other,
}

fn classify(desc: &str) -> Kind {
    let d = desc.trim();
    // The *label* IFD maps to the macro role, and both spellings
    // occur across scanner generations.
    if d.eq_ignore_ascii_case("Label Image") || d.eq_ignore_ascii_case("Label_Image") {
        return Kind::Macro;
    }
    if d.eq_ignore_ascii_case("Thumbnail") {
        return Kind::Thumbnail;
    }
    if d.eq_ignore_ascii_case("Probability_Image") || d.eq_ignore_ascii_case("Probability Image") {
        return Kind::Probability;
    }
    // "level=0 mag=40 quality=90"
    if let Some(rest) = d.strip_prefix("level=")
        && let Some(tok) = rest.split_whitespace().next()
        && let Ok(n) = tok.parse::<u32>()
    {
        return Kind::Level(n);
    }
    Kind::Other
}

/// An opened Ventana BIF.
pub struct Scan {
    #[allow(dead_code)]
    source: Arc<dyn Source>,
    pyramids: Vec<VentanaPyramid>,
    properties: Metadata,
    dialect: Dialect,
}

impl Scan {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let source: Arc<dyn Source> = open_file(path.as_ref())?;
        Self::from_source(source)
    }

    /// Parse a BIF over an already-open [`Source`].
    ///
    /// BIF is one self-contained file, so this works unchanged over a remote
    /// source.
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
            .ok_or_else(|| Error::InvalidFormat("Ventana BIF has no IFDs".into()))?;
        if !xmp(&reader, ifd0).is_some_and(|x| Meta::is_ventana(&x)) {
            return Err(Error::UnsupportedFormat(
                "not a Ventana BIF (no iScan element in the XMP tag)".into(),
            ));
        }

        let ascii = |ifd: &Ifd, tag: u16| {
            ifd.get(tag)
                .and_then(|e| reader.entry_ascii(e).ok())
                .unwrap_or_default()
        };

        // Sort the IFDs by role first: the base level carries the large XMP
        // that describes the acquisition, and the associated IFDs carry a short
        // one with no ImageInfo in it.
        let mut levels: Vec<(u32, InnerLevel)> = Vec::new();
        let mut macro_: Option<InnerLevel> = None;
        let mut thumbnail: Option<InnerLevel> = None;
        let mut probability: Option<InnerLevel> = None;
        let mut base_ifd: Option<&Ifd> = None;
        for ifd in &ifds {
            let kind = classify(&ascii(ifd, tags::IMAGE_DESCRIPTION));
            if kind == Kind::Other {
                continue;
            }
            let inner = InnerLevel::from_ifd(Arc::clone(&source), &reader, ifd)?;
            match kind {
                Kind::Level(n) => {
                    if n == 0 {
                        base_ifd = Some(ifd);
                    }
                    levels.push((n, inner));
                }
                Kind::Macro => {
                    macro_.get_or_insert(inner);
                }
                Kind::Thumbnail => {
                    thumbnail.get_or_insert(inner);
                }
                Kind::Probability => {
                    probability.get_or_insert(inner);
                }
                Kind::Other => unreachable!(),
            }
        }
        if levels.is_empty() {
            return Err(Error::InvalidFormat(
                "Ventana BIF has no `level=N` image directories".into(),
            ));
        }
        levels.sort_by_key(|(n, _)| *n);

        // The acquisition metadata lives on the base level, not on IFD 0.
        let meta = Meta::parse(&base_ifd.and_then(|i| xmp(&reader, i)).unwrap_or_default());

        // ---- which dialect? ----------------------------------------------
        let base = &levels[0].1;
        let mut byte_counts = base_ifd
            .and_then(|i| i.get(tags::TILE_BYTE_COUNTS))
            .and_then(|e| reader.entry_u64(e).ok())
            .unwrap_or_default();
        let dialect = detect_dialect(&meta, base, &mut byte_counts);

        let mut wsi: Vec<Arc<dyn petunia_core::LevelBackend>> = Vec::with_capacity(levels.len());
        match dialect {
            Dialect::PreStitched => {
                let base_w = f64::from(base.info.width.max(1));
                for (_, mut inner) in levels {
                    inner.set_downsample(base_w / f64::from(inner.info.width.max(1)));
                    wsi.push(Arc::new(Level::new(inner)) as Arc<dyn petunia_core::LevelBackend>);
                }
            }
            Dialect::RawFrames => {
                // The stored tiles are the camera frames, so take the overlaps
                // out. The grid is the whole raster's tile grid, not one area's:
                // a multi-area slide packs its areas into this one grid with
                // blank tiles between them, so un-overlapping it places every
                // area at once.
                let ov = meta.overlap.ok_or_else(|| {
                    Error::InvalidFormat(
                        "Ventana BIF: frames overlap but the XMP carries no TileJointInfo \
                         to say by how much"
                            .into(),
                    )
                })?;
                let (fw, fh) = (base.info.tile_width.max(1), base.info.tile_height.max(1));
                if base.info.width == 0 || base.info.height == 0 {
                    return Err(Error::InvalidFormat("Ventana BIF: a raster of no pixels has no frames to stitch".into()));
                }
                let grid = Grid {
                    cols: base.info.width.div_ceil(fw),
                    rows: base.info.height.div_ceil(fh),
                    advance_x: f64::from(fw) - ov.x,
                    advance_y: f64::from(fh) - ov.y,
                };
                if grid.advance_x <= 0.0 || grid.advance_y <= 0.0 {
                    return Err(Error::InvalidFormat(format!(
                        "Ventana BIF: mean frame overlap {:.1}x{:.1} is not smaller than the \
                         {}x{} frame",
                        ov.x, ov.y, base.info.tile_width, base.info.tile_height
                    )));
                }
                let (mut ow, mut oh) =
                    grid.base_size(base.info.tile_width, base.info.tile_height);
                let (base_ow, base_oh) = (ow, oh);
                for (n, inner) in levels {
                    if n > 0 {
                        ow = half(ow);
                        oh = half(oh);
                    }
                    let mut lvl = StitchLevel::new(inner, grid, ow, oh);
                    lvl.info_mut().downsample = f64::from(base_ow) / f64::from(ow.max(1));
                    let _ = base_oh;
                    wsi.push(Arc::new(lvl) as Arc<dyn petunia_core::LevelBackend>);
                }
            }
        }
        let mut pyramids = vec![VentanaPyramid::new(ImageRole::Pyramid, "WSI", wsi)];
        // The probability map is a real image the file carries and nothing else
        // would surface; it goes after the WSI so `default_image` still finds
        // the slide first.
        for (role, name, inner) in [
            (ImageRole::Pyramid, "Probability Image", probability),
            (ImageRole::Macro, "Macro", macro_),
            (ImageRole::Thumbnail, "Thumbnail", thumbnail),
        ] {
            if let Some(mut inner) = inner {
                inner.set_downsample(1.0);
                pyramids.push(VentanaPyramid::new(
                    role,
                    name,
                    vec![Arc::new(Level::new(inner)) as Arc<dyn petunia_core::LevelBackend>],
                ));
            }
        }
        let properties = build_properties(&meta, dialect);
        Ok(Scan { source, pyramids, properties, dialect })
    }

    /// The BIF shape this file was detected as.
    ///
    /// Both shapes open. [`Dialect::RawFrames`] additionally requires the XMP
    /// to carry the `<TileJointInfo>` records the un-overlapping needs.
    pub fn dialect(&self) -> Dialect {
        self.dialect
    }
}

/// Whether the stored tiles are the finished image or the raw camera frames.
///
/// The test counts tiles that hold anything. A slide's scanned areas declare
/// how many camera frames they hold, so if the stored tiles *are* those frames
/// the two counts agree exactly and every remaining tile is blank canvas
/// between or around the areas. A re-tiled raster gives counts that disagree.
///
/// Blank tiles are found from the `TileByteCounts` tag alone, since a uniform
/// white JPEG compresses to a small fraction of a tissue tile and nothing has
/// to be decoded. The threshold is not delicate. On the corpus the verdict is
/// identical anywhere from 10% to 40% of the median tile size.
///
/// ```text
///                    tiles   non-blank   frames declared   verdict
///   test_001   116 x  75 =    8700          8700   8700    raw frames
///   test_002   125 x  61 =    7625          5982   5982    raw frames (2 areas)
///   test_003    24 x  21 =     504           504    483    pre-stitched
/// ```
///
/// The count is summed over every scanned area rather than taken from one
/// area's grid, so a multi-area slide is classified like any other. Its areas
/// are already positioned inside the one stored raster, so nothing has to be
/// composited and no stage-coordinate conversion is needed. See
/// [`Dialect::RawFrames`].
fn detect_dialect(meta: &Meta, base: &InnerLevel, byte_counts: &mut [u64]) -> Dialect {
    let declared = declared_frames(meta);
    if declared == 0 || byte_counts.is_empty() {
        // Nothing claims the tiles are frames.
        return Dialect::PreStitched;
    }
    let mid = byte_counts.len() / 2;
    let (_, median, _) = byte_counts.select_nth_unstable(mid);
    let floor = *median / 5; // 20% of a typical tile
    let occupied = byte_counts.iter().filter(|&&b| b >= floor).count() as u64;
    let _ = base;
    if occupied == declared {
        Dialect::RawFrames
    } else {
        Dialect::PreStitched
    }
}

/// The camera frames the scanned areas of `meta` say they hold, which is the
/// largest count when they say more than can be counted.
fn declared_frames(meta: &Meta) -> u64 {
    meta.scanned_aois()
        .iter()
        .fold(0, |sum: u64, a| sum.saturating_add(u64::from(a.cols) * u64::from(a.rows)))
}

/// One Ventana image, either the WSI pyramid or a single-level associated one.
pub struct VentanaPyramid {
    desc: ImageDesc,
    levels: Vec<Arc<dyn petunia_core::LevelBackend>>,
}

impl VentanaPyramid {
    fn new(role: ImageRole, name: &str, levels: Vec<Arc<dyn petunia_core::LevelBackend>>) -> Self {
        let base = levels[0].info();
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
        VentanaPyramid { desc, levels }
    }
}

fn build_properties(meta: &Meta, dialect: Dialect) -> Metadata {
    let mut p = Metadata::new();
    p.insert(metadata::VENDOR, "ventana");
    if let Some(mpp) = meta.mpp() {
        p.insert(metadata::MPP_X, mpp.to_string());
        p.insert(metadata::MPP_Y, mpp.to_string());
    }
    if let Some(mag) = meta.objective_power() {
        p.insert(metadata::OBJECTIVE_POWER, mag.to_string());
    }
    p.insert(
        "ventana.dialect",
        match dialect {
            Dialect::PreStitched => "pre-stitched",
            Dialect::RawFrames => "raw-frames",
        },
    );
    p.insert("ventana.aoi_count", meta.scanned_aois().len().to_string());
    // Every iScan attribute, exposed under `ventana.*`.
    for (k, v) in &meta.iscan {
        p.insert(format!("ventana.{k}"), v.clone());
    }
    p
}

impl Scan {
    /// This parse, as the user-facing [`petunia_core::Scan`].
    pub fn to_scan(&self) -> petunia_core::Scan {
        let images = self
            .pyramids
            .iter()
            .map(|p| petunia_core::ImageParts {
                desc: p.desc.clone(),
                levels: p.levels.iter().map(Arc::clone).collect(),
                channels: Vec::new(),
                icc_profile: None,
                default_plane: p.desc.middle_plane(),
            })
            .collect();
        petunia_core::Scan::from_parts(images, self.properties.clone(), 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_the_corpus_image_descriptions() {
        assert_eq!(classify("level=0 mag=40 quality=90"), Kind::Level(0));
        assert_eq!(classify("level=7 mag=0.3125 quality=95"), Kind::Level(7));
        // Both spellings occur across scanner generations.
        assert_eq!(classify("Label Image"), Kind::Macro);
        assert_eq!(classify("Label_Image"), Kind::Macro);
        assert_eq!(classify("Thumbnail"), Kind::Thumbnail);
        assert_eq!(classify("Probability_Image"), Kind::Probability);
        assert_eq!(classify("something else"), Kind::Other);
        assert_eq!(classify(""), Kind::Other);
    }

    /// A level index that is not a number must not be read as level 0, which
    /// would silently promote an unrelated IFD to the base of the pyramid.
    #[test]
    fn a_malformed_level_description_is_not_a_level() {
        assert_eq!(classify("level=x mag=40"), Kind::Other);
        assert_eq!(classify("level="), Kind::Other);
    }

    /// Areas that say they hold more frames than can be counted hold the
    /// largest count, which no file's tiles match.
    #[test]
    fn frames_past_what_can_be_counted_do_not_wrap() {
        let area = |n: u32| format!(r#"<ImageInfo AOIScanned="1" NumCols="{n}" NumRows="{n}" Width="8" Height="8"/>"#);
        let meta = Meta::parse(&format!("<iScan/>{}{}", area(11), area(3)));
        assert_eq!(declared_frames(&meta), 130);
        let meta = Meta::parse(&format!("<iScan/>{}{}{}", area(u32::MAX), area(u32::MAX), area(u32::MAX)));
        assert_eq!(declared_frames(&meta), u64::MAX);
    }

    #[test]
    fn properties_carry_the_iscan_block_and_the_dialect() {
        let meta = Meta::parse(r#"<iScan Magnification="40" ScanRes="0.2325" UnitNumber="BI10"/>"#);
        let p = build_properties(&meta, Dialect::PreStitched);
        assert_eq!(p.vendor(), Some("ventana"));
        assert_eq!(p.mpp_x(), Some(0.2325));
        assert_eq!(p.objective_power(), Some(40.0));
        assert_eq!(p.get("ventana.UnitNumber"), Some("BI10"));
        assert_eq!(p.get("ventana.dialect"), Some("pre-stitched"));
    }

    #[test]
    fn no_scan_res_means_no_mpp() {
        let p = build_properties(&Meta::parse(r#"<iScan Magnification="40"/>"#), Dialect::PreStitched);
        assert_eq!(p.mpp_x(), None);
        assert_eq!(p.objective_power(), Some(40.0));
    }
}
