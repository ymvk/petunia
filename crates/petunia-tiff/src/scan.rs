// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Generic TIFF `Scan`, `TiffPyramid` and `Level`.
//!
//! `Scan::open` parses the TIFF once, groups the IFDs into images and their
//! pyramid levels, and exposes each as a `petunia_core::Image`. Every level
//! wraps one IFD decoder; reads are 2-D (no Z / T) with the channel axis
//! coming from `SamplesPerPixel`. An ImageJ hyperstack is the exception, one
//! image whose planes are its pages, as the crate's `imagej` module lays them
//! out.

use std::path::Path;
use std::sync::Arc;

use petunia_core::{Array, ChannelDesc, ChannelStorage, Error, ImageDesc, ImageRole, LevelBackend, LevelInfo, LevelRect, Metadata, Note, Result, Selection, metadata};

use petunia_core::source::open_file;
use petunia_core::Source;

use petunia_core::ImageParts;
use crate::decode::InnerLevel;
use crate::imagej;
use crate::pyramid;
use crate::tiff::{Ifd, TiffReader, tags};

/// An opened generic TIFF container.
pub struct Scan {
    #[allow(dead_code)]
    source: Arc<dyn Source>,
    pyramids: Vec<TiffPyramid>,
    properties: Metadata,
    default_idx: usize,
    notes: Vec<Note>,
}

impl Scan {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::from_source(open_file(path.as_ref())?)
    }

    /// Parse a TIFF over an already-open [`Source`], such as an in-memory
    /// buffer, positioned file reads, or any other byte-range provider.
    ///
    /// [`Scan::open`] is this over the file ([`open_file`]).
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
        let imagej = ifds.first().and_then(|ifd| imagej::Description::of(&reader, ifd));
        let properties = build_properties(&reader, &ifds, imagej.as_ref());

        let mut notes = Vec::new();
        if let Some(desc) = imagej.as_ref().filter(|d| d.images > 1) {
            match imagej::stack(&source, &reader, &ifds, desc)? {
                Ok((image, level)) => {
                    let icc = ifds[0].get(tags::INTER_COLOR_PROFILE).map(|e| reader.entry_profile(e)).transpose()?;
                    let channels = imagej_channels(&reader, &ifds[0], desc, &image);
                    let stack = TiffPyramid { desc: image, levels: vec![Arc::new(level)], icc, channels };
                    return Ok(Scan { source, pyramids: vec![stack], properties, default_idx: 0, notes });
                }
                Err(note) => notes.push(note),
            }
        }

        let plans = pyramid::group_images(&reader, &ifds)?;
        let mut pyramids: Vec<TiffPyramid> = Vec::with_capacity(plans.len());
        let mut image_descs: Vec<ImageDesc> = Vec::with_capacity(plans.len());
        for plan in &plans {
            let pyr = TiffPyramid::build(&source, &reader, plan, imagej.is_some())?;
            image_descs.push(pyr.desc.clone());
            pyramids.push(pyr);
        }
        // A single ImageJ image still carries its channel's colour and range.
        if let (Some(desc), [only]) = (imagej.as_ref(), pyramids.as_mut_slice()) {
            only.channels = imagej_channels(&reader, &ifds[0], desc, &only.desc);
        }

        // Default to the largest image (by base pixel area). A single-pyramid
        // TIFF has one image; a multi-page TIFF's "main" is almost always the
        // biggest page.
        let default_idx = image_descs
            .iter()
            .enumerate()
            .max_by_key(|(_, d)| d.base_dimensions.0 as u64 * d.base_dimensions.1 as u64)
            .map(|(i, _)| i)
            .unwrap_or(0);

        Ok(Scan {
            source,
            pyramids,
            properties,
            default_idx,
            notes,
        })
    }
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
                levels: p.levels.clone(),
                channels: p.channels.clone(),
                icc_profile: p.icc.clone(),
                default_plane: p.desc.middle_plane(),
            })
            .collect();
        petunia_core::Scan::from_parts(images, self.properties.clone(), self.default_idx).with_notes(self.notes.clone())
    }
}

/// One image, a resolution pyramid of [`Level`]s, or an ImageJ stack's one
/// level.
///
/// Generic TIFF images have no Z / T axis, so a plane read is fully determined
/// by the channel range.
pub struct TiffPyramid {
    desc: ImageDesc,
    levels: Vec<Arc<dyn LevelBackend>>,
    /// Raw embedded ICC profile from this image's base IFD (tag 34675).
    icc: Option<petunia_core::IccProfile>,
    /// Per-channel colour and window, which only an ImageJ file gives.
    channels: Vec<ChannelDesc>,
}

impl TiffPyramid {
    fn build(source: &Arc<dyn Source>, reader: &TiffReader, level_ifds: &[Ifd], imagej: bool) -> Result<Self> {
        if level_ifds.is_empty() {
            return Err(Error::InvalidFormat("image has no IFDs".into()));
        }

        let mut inners: Vec<InnerLevel> = Vec::with_capacity(level_ifds.len());
        for ifd in level_ifds {
            inners.push(if imagej { imagej::page(source, reader, ifd)? } else { InnerLevel::from_ifd(Arc::clone(source), reader, ifd)? });
        }
        // Largest resolution first; recompute each level's downsample from the
        // base width.
        inners.sort_by_key(|l| std::cmp::Reverse(l.info.width));
        let base_width = inners[0].info.width as f64;
        for inner in &mut inners {
            inner.info.downsample = base_width / inner.info.width.max(1) as f64;
        }

        let base = &inners[0].info;
        let desc = ImageDesc {
            role: ImageRole::Pyramid,
            name: None,
            base_dimensions: (base.width, base.height),
            level_count: inners.len(),
            sample_type: base.sample_type,
            channel_storage: base.channel_storage,
            photometric: base.photometric,
            axes: base.axes,
        };

        // Embedded ICC profile (tag 34675) lives in the base IFD.
        let icc = level_ifds
            .iter()
            .find_map(|ifd| ifd.get(tags::INTER_COLOR_PROFILE))
            .map(|e| reader.entry_profile(e))
            .transpose()?;

        let levels = inners
            .into_iter()
            .map(|inner| Arc::new(Level { inner }) as Arc<dyn LevelBackend>)
            .collect();
        Ok(TiffPyramid { desc, levels, icc, channels: Vec::new() })
    }
}

/// One resolution level, a single IFD decoder.
pub struct Level {
    inner: InnerLevel,
}

impl Level {
    /// Wrap a decoder as a level.
    ///
    /// Dialect crates (e.g. `petunia-philips`) that build the pyramid
    /// themselves reuse this so the fast-path region reads live in one place.
    pub fn new(inner: InnerLevel) -> Self {
        Level { inner }
    }
}

impl Level {
    /// This level's geometry.
    ///
    /// `pub` because the dialect crates (`petunia-huron`, `petunia-philips`)
    /// build pyramids out of this `Level` directly.
    pub fn level_info(&self) -> &LevelInfo {
        &self.inner.info
    }

    /// [`Level::level_info`], without [`LevelBackend`] in scope.
    pub fn info(&self) -> &LevelInfo {
        &self.inner.info
    }

    /// TIFF compression tag value for this level (e.g. `7` for JPEG,
    /// `1` for uncompressed).
    pub fn compression(&self) -> u16 {
        self.inner.compression()
    }
}

// ---------------------------------------------------------------------------
// Native `LevelBackend`
// ---------------------------------------------------------------------------

/// The generic tiled/pyramidal TIFF reader, and by extension Huron, which uses
/// this `Level` directly.
///
/// `decode_tile` is overridden because a tiled TIFF has a codec-native
/// single-tile path. It needs no tile-alignment predicate, since the iterators
/// say which tile they want instead of encoding it in a pixel range.
impl LevelBackend for Level {
    fn info(&self) -> &LevelInfo {
        &self.inner.info
    }

    fn decode(
        &self,
        rect: LevelRect,
        sel: Selection,
        layout: ChannelStorage,
    ) -> Result<Array> {
        self.inner.read_region(rect, sel.c, layout)
    }

    fn decode_into(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage, out: &mut [u8]) -> Result<()> {
        self.inner.read_region_into(rect, sel.c, layout, out)
    }

    fn prefetch(&self, tiles: &[(u32, u32)], _sel: Selection) {
        self.inner.prefetch_tiles(tiles);
    }

    fn decode_tile(
        &self,
        col: u32,
        row: u32,
        sel: Selection,
        layout: ChannelStorage,
    ) -> Result<Array> {
        let info = &self.inner.info;
        let rect = petunia_core::tile_rect(info, col, row);
        // A stored tile is always the full `tile_width x tile_height`, padded
        // where the level runs out, and only the part inside the level is the
        // tile's. A tile past the grid is empty.
        let edge = !rect.is_empty() && (rect.width(), rect.height()) != (info.tile_width, info.tile_height);
        if edge || !self.inner.tiled() || self.inner.planar_separate() {
            // Stripped TIFFs have no tile grid to decode from; the default's
            // region path is the only one there is. A planar-separate tile
            // reads as a region too, which decodes only the planes asked for,
            // each straight into its place in the layout asked for.
            return self.decode(rect, sel, layout);
        }
        let tile = self.inner.decode_tile(col, row)?;
        Ok(tile.select_channels(sel.c.0, sel.c.1)?.to_layout(layout))
    }
}

/// The colour and window of each of `image`'s channels from an ImageJ
/// description and its private tags in `ifd`. ImageJ gives them per channel
/// of one sample, so pages of several samples get none.
fn imagej_channels(reader: &TiffReader, ifd: &Ifd, desc: &imagej::Description, image: &ImageDesc) -> Vec<ChannelDesc> {
    let n = image.axes.c.size.max(1);
    if n != desc.channels {
        return Vec::new();
    }
    imagej::channel_descs(reader, ifd, desc, n, image.sample_type)
}

/// Plausible microscopy pixel size, micrometres per pixel.
///
/// TIFF's `XResolution` is a *print or scan DPI* field rather than a guaranteed
/// microscopy calibration, and generic exports routinely leave it at a
/// placeholder such as 72 dpi (about 353 µm/px) or 1 px/cm (10 000 µm/px).
/// Deriving `mpp` from such a value fabricates a measurement, which is worse
/// than reporting none, because it makes `Target::Mpp` "succeed" at a
/// meaningless resolution.
///
/// So `mpp` is surfaced only when the derived value lands in the band real
/// slides occupy, 0.01 to 10 µm/px, matching the project's
/// `reported_mpp_is_absent_or_plausible` invariant. The raw tags are always
/// exposed under `tiff.*`.
const PLAUSIBLE_MPP: std::ops::RangeInclusive<f64> = 0.01..=10.0;

/// Physical pixel size from the base IFD's `XResolution` / `YResolution` /
/// `ResolutionUnit`, and what an ImageJ description adds.
///
/// An ImageJ description that names a length unit is a calibration, not a
/// print density, so the pixel size it gives is kept whatever its value.
/// Unless `ResolutionUnit` names inches or centimetres, the tags count pixels
/// per that unit.
fn build_properties(reader: &TiffReader, ifds: &[Ifd], imagej: Option<&imagej::Description>) -> Metadata {
    let mut p = Metadata::new();
    p.insert(metadata::VENDOR, "tiff");
    let calibrated = imagej.and_then(imagej::Description::micrometres_per_unit);
    if let Some(ifd) = ifds.first() {
        let stated = ifd
            .get(tags::RESOLUTION_UNIT)
            .and_then(|e| reader.entry_scalar_u32(e).ok())
            .map(|u| u as u16);
        let unit = stated.unwrap_or(tags::UNIT_INCH);
        let xres = ifd
            .get(tags::X_RESOLUTION)
            .and_then(|e| reader.entry_rational_f64(e).ok());
        let yres = ifd
            .get(tags::Y_RESOLUTION)
            .and_then(|e| reader.entry_rational_f64(e).ok());
        // Always expose the raw resolution so nothing is silently discarded.
        if let Some(x) = xres {
            p.insert("tiff.x_resolution", x.to_string());
        }
        if let Some(y) = yres {
            p.insert("tiff.y_resolution", y.to_string());
        }
        p.insert("tiff.resolution_unit", unit.to_string());
        // Surface a standardized mpp only when it is physically plausible, or
        // when an ImageJ description calibrated it. Units per pixel are the
        // rational upside down, which keeps a size such as 13/40 exact.
        let mpp = |tag: u16| {
            let entry = ifd.get(tag)?;
            let (num, den) = reader.entry_rational(entry).ok().filter(|&(num, _)| num > 0)?;
            let res = f64::from(num) / f64::from(den);
            match (calibrated, stated) {
                (Some(_), Some(tags::UNIT_INCH | tags::UNIT_CM)) => mpp_from_resolution(res, unit),
                (Some(per_unit), _) => Some(per_unit * f64::from(den) / f64::from(num)),
                (None, _) => mpp_from_resolution(res, unit).filter(|mpp| PLAUSIBLE_MPP.contains(mpp)),
            }
        };
        if let Some(mpp) = mpp(tags::X_RESOLUTION) {
            p.insert(metadata::MPP_X, mpp.to_string());
        }
        if let Some(mpp) = mpp(tags::Y_RESOLUTION) {
            p.insert(metadata::MPP_Y, mpp.to_string());
        }
    }
    if let Some(desc) = imagej {
        if let (Some(spacing), Some(per_unit)) = (desc.spacing, calibrated)
            && desc.slices > 1
        {
            p.insert(metadata::MPP_Z, (spacing * per_unit).to_string());
        }
        for (key, value) in &desc.entries {
            let key = if key == "ImageJ" { "version" } else { key.as_str() };
            p.insert(format!("imagej.{key}"), value.clone());
        }
    }
    p
}

/// Microns per pixel from an `XResolution` or `YResolution`, which counts
/// pixels per `ResolutionUnit`.
///
/// `None` for a unit that is not the inch or the centimetre, and for a count
/// that gives no positive, finite size. In a generic TIFF the tag is a print
/// resolution as often as a calibration, so whether the value is believed is
/// the caller's to decide.
///
/// ```
/// use petunia_tiff::mpp_from_resolution;
///
/// assert_eq!(mpp_from_resolution(20_000.0, 3), Some(0.5));
/// assert_eq!(mpp_from_resolution(50_800.0, 2), Some(0.5));
/// assert_eq!(mpp_from_resolution(20_000.0, 1), None);
/// assert_eq!(mpp_from_resolution(0.0, 3), None);
/// ```
pub fn mpp_from_resolution(pixels_per_unit: f64, unit: u16) -> Option<f64> {
    if pixels_per_unit <= 0.0 {
        return None;
    }
    let um_per_unit = match unit {
        tags::UNIT_INCH => 25_400.0,
        tags::UNIT_CM => 10_000.0,
        _ => return None,
    };
    let mpp = um_per_unit / pixels_per_unit;
    (mpp.is_finite() && mpp > 0.0).then_some(mpp)
}
