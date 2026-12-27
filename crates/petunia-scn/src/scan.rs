// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! [`Scan`] for SCN slides.
//!
//! Unlike single-image readers, SCN slides can carry multiple main-image
//! ROIs. petunia-scn exposes each as a separate [`petunia_core::Image`] on
//! the `Scan` it builds, with axes reflecting the real
//! channel structure. Brightfield gives `axes.c = Full(3)`, `Interleaved` and
//! `Rgb`, while fluorescence gives `axes.c = Full(N)`, `Planar` and
//! `Multichannel`, with one IFD per channel decoded independently.

use std::path::Path;
use std::sync::Arc;

use petunia_core::cache::Releasable;
use petunia_core::{Array, Axes, AxisExtent, ChannelDesc, ChannelStorage, ImageDesc, ImageRole, LevelInfo, Photometric, Metadata, SampleType};

use petunia_core::ImageParts;
use crate::descriptor::{parse as parse_descriptor, ScnDescriptor};
use crate::error::{Error, Result};
use crate::level::ScnLevel;
use crate::series::{Catalog, Macro, Series};
use crate::tiff::{tags, Ifd, TiffReader};
use crate::tile::TileReader;


/// Opened SCN slide.
///
/// Builds a [`petunia_core::Scan`] with one image per main-image ROI +
/// role-tagged macro associated images.
pub struct Scan {
    series_pyramids: Vec<SeriesPyramid>,
    macro_pyramids: Vec<MacroPyramid>,
    properties: Metadata,
}

struct SeriesPyramid {
    desc: ImageDesc,
    levels: Vec<Arc<ScnLevel>>,
    /// Raw embedded ICC profile (TIFF tag 34675) from the base
    /// full-resolution IFD of this main-image ROI, if present.
    icc: Option<petunia_core::IccProfile>,
    /// One per stored channel on a fluorescence series, empty otherwise.
    /// See [`channel_descs`].
    channels: Vec<ChannelDesc>,
}

struct MacroPyramid {
    desc: ImageDesc,
    level: Arc<MacroLevel>,
}

/// Lazy-decoded macro overview level.
///
/// The decoded image is cached after the first read so subsequent crops are
/// zero-extra-decode, until the level is released.
struct MacroLevel {
    info: LevelInfo,
    reader: Arc<TiffReader>,
    ifds: Arc<Vec<Ifd>>,
    macro_meta: Macro,
    cached: Releasable<Array>,
}

impl MacroLevel {
    fn new(
        reader: Arc<TiffReader>,
        ifds: Arc<Vec<Ifd>>,
        macro_meta: Macro,
    ) -> Self {
        let info = LevelInfo {
            width: macro_meta.width,
            height: macro_meta.height,
            tile_width: macro_meta.width,
            tile_height: macro_meta.height,
            downsample: 1.0,
            sample_type: SampleType::U8,
            channel_storage: ChannelStorage::Interleaved,
            photometric: Photometric::Rgb,
            axes: Axes { c: AxisExtent::full(3), ..Axes::default() },
        };
        Self { info, reader, ifds, macro_meta, cached: Releasable::new() }
    }

    fn decoded(&self) -> Result<Arc<Array>> {
        self.cached.get_or_try_init(|| self.decode_macro())
    }

    fn decode_macro(&self) -> Result<Array> {
        let m = &self.macro_meta;
        let target = self.ifds.get(m.highest_resolution_ifd as usize).ok_or_else(|| {
            Error::InvalidFormat(format!(
                "SCN macro: IFD index {} out of range ({} IFDs)",
                m.highest_resolution_ifd,
                self.ifds.len()
            ))
        })?;
        let tile_reader = TileReader::from_ifd(&self.reader, target)?;
        decode_full_image_to_rgb(&tile_reader)
    }
}

/// Native `LevelBackend` for associated images.
///
/// `decode` *is* this level's decode, and it carries no axis checks. Core runs
/// those once against `LevelInfo::axes` above the trait.
impl petunia_core::LevelBackend for MacroLevel {
    fn info(&self) -> &petunia_core::LevelInfo {
        self.level_info()
    }

    fn decode(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
    ) -> petunia_core::Result<petunia_core::Array> {
        let c = sel.c;
        let (y, x) = ((rect.y0, rect.y1), (rect.x0, rect.x1));
        self.info.check_region((y.0, y.1), (x.0, x.1))?;
        let full = self.decoded()?;
        Ok(full.crop(x.0, y.0, x.1 - x.0, y.1 - y.0)?.select_channels(c.0, c.1)?.to_layout(layout))
    }

    fn release(&self) {
        self.cached.release();
    }
}

impl MacroLevel {
    pub(crate) fn level_info(&self) -> &LevelInfo {
        &self.info
    }

}

impl Scan {
    /// Open an SCN file (`.scn` BigTIFF) and parse the Leica XML descriptor.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let (reader, ifds) = TiffReader::open(path)?;
        Self::build(reader, ifds, path)
    }

    /// Parse an SCN over an already-open [`petunia_core::Source`], such as an
    /// in-memory buffer, a ranged HTTP source, or another byte-range provider.
    ///
    /// [`Scan::open`] is this over the file ([`petunia_core::source::open_file`]).
    ///
    /// `name` is recorded as the `scn.path` property and is otherwise unused,
    /// so a caller with no filesystem path can pass anything descriptive
    /// (a URL, say) or an empty path.
    pub fn from_source(source: Arc<dyn petunia_core::Source>, name: &Path) -> Result<Self> {
        let (reader, ifds) = TiffReader::from_source(source)?;
        Self::build(reader, ifds, name)
    }

    fn build(reader: TiffReader, ifds: Vec<Ifd>, path: &Path) -> Result<Self> {
        let descriptor = read_descriptor(&reader, &ifds)?;
        let catalog = Catalog::build(&descriptor, &reader, &ifds)?;

        let reader = Arc::new(reader);
        let ifds = Arc::new(ifds);

        let mut image_descs: Vec<ImageDesc> = Vec::with_capacity(
            catalog.series.len() + catalog.macros.len(),
        );
        let mut series_pyramids: Vec<SeriesPyramid> = Vec::with_capacity(catalog.series.len());

        for series in &catalog.series {
            let pyramid = SeriesPyramid::build(&reader, &ifds, series)?;
            image_descs.push(pyramid.desc.clone());
            series_pyramids.push(pyramid);
        }

        let mut macro_pyramids: Vec<MacroPyramid> = Vec::with_capacity(catalog.macros.len());
        for m in &catalog.macros {
            let level = MacroLevel::new(Arc::clone(&reader), Arc::clone(&ifds), m.clone());
            let desc = ImageDesc {
                role: ImageRole::Macro,
                name: m.name.clone(),
                base_dimensions: (m.width, m.height),
                level_count: 1,
                sample_type: SampleType::U8,
                channel_storage: ChannelStorage::Interleaved,
                photometric: Photometric::Rgb,
                axes: Axes { c: AxisExtent::full(3), ..Axes::default() },
            };
            image_descs.push(desc.clone());
            macro_pyramids.push(MacroPyramid { desc, level: Arc::new(level) });
        }

        let properties = build_root_properties(&descriptor, &catalog, path);

        Ok(Scan {
            series_pyramids,
            macro_pyramids,
            properties,
        })
    }

    /// Number of main-image series (real spatial ROIs).
    ///
    /// Convenience accessor; equivalent to counting `images()` entries with
    /// role `ImageRole::Pyramid`.
    pub fn main_image_count(&self) -> usize {
        self.series_pyramids.len()
    }
}

impl Scan {
    /// This parse, as the user-facing [`petunia_core::Scan`].
    ///
    /// `image_descs` is built series-first then macros, so the two lists are
    /// concatenated in that order to keep image indices stable.
    pub fn to_scan(&self) -> petunia_core::Scan {
        let mut images =
            Vec::with_capacity(self.series_pyramids.len() + self.macro_pyramids.len());
        for p in &self.series_pyramids {
            images.push(ImageParts {
                desc: p.desc.clone(),
                levels: p
                    .levels
                    .iter()
                    .map(|l| Arc::clone(l) as Arc<dyn petunia_core::LevelBackend>)
                    .collect(),
                channels: p.channels.clone(),
                icc_profile: p.icc.clone(),
                default_plane: p.desc.middle_plane(),
            });
        }
        for m in &self.macro_pyramids {
            images.push(ImageParts {
                desc: m.desc.clone(),
                levels: vec![Arc::clone(&m.level) as Arc<dyn petunia_core::LevelBackend>],
                channels: Vec::new(),
                icc_profile: None,
                default_plane: m.desc.middle_plane(),
            });
        }
        petunia_core::Scan::from_parts(images, self.properties.clone(), 0)
    }
}

impl SeriesPyramid {
    fn build(
        reader: &TiffReader,
        ifds: &[Ifd],
        series: &Series,
    ) -> Result<Self> {
        let base_width = series
            .levels
            .first()
            .map(|l| l.width)
            .ok_or_else(|| Error::InvalidFormat("SCN series has no levels".into()))?;
        let mut levels: Vec<Arc<ScnLevel>> = Vec::with_capacity(series.levels.len());
        for lvl in &series.levels {
            let downsample = if base_width == 0 {
                1.0
            } else {
                base_width as f64 / lvl.width as f64
            };
            let level = ScnLevel::build(reader, ifds, lvl, series, downsample)?;
            levels.push(Arc::new(level));
        }
        let base_info = levels[0].level_info();
        let desc = ImageDesc {
            role: ImageRole::Pyramid,
            name: series.name.clone(),
            base_dimensions: (base_info.width, base_info.height),
            level_count: levels.len(),
            sample_type: base_info.sample_type,
            channel_storage: base_info.channel_storage,
            photometric: base_info.photometric,
            axes: base_info.axes,
        };
        let icc = extract_icc(reader, ifds, series)?;
        let channels = channel_descs(series, desc.axes.c.size);
        Ok(SeriesPyramid { desc, levels, icc, channels })
    }
}

/// What `<channelSettings>` says about each stored channel.
///
/// Empty for brightfield, which declares none. Its three samples are red, green
/// and blue by the chunky layout, and [`Photometric`] states that. Empty too
/// when the entry count does not match the stored channel count, because
/// indexing a short list by channel labels a fluorophore with its neighbour's
/// name.
///
/// The `index` attribute is the channel it describes, so the entries are placed
/// by it rather than by their order in the file.
fn channel_descs(series: &Series, total_c: u32) -> Vec<ChannelDesc> {
    let settings = &series.channel_settings;
    if settings.is_empty() || settings.len() != total_c as usize {
        return Vec::new();
    }
    // `active: true` rather than a derived default: a channel the scanner
    // measured is one it meant to be shown.
    let unstated = ChannelDesc { label: None, color: None, window: None, active: true };
    let mut out = vec![unstated; settings.len()];
    for ch in settings {
        if let Some(slot) = out.get_mut(ch.index as usize) {
            *slot = ChannelDesc {
                label: ch.name.clone(),
                color: ch.rgb.as_deref().and_then(parse_rgb_hex),
                window: None,
                active: true,
            };
        }
    }
    out
}

/// Parse the `rgb="00FF00"` attribute into RGB.
///
/// Six hex digits with no `#`, which is how Leica writes it.
fn parse_rgb_hex(s: &str) -> Option<[u8; 3]> {
    let s = s.trim().strip_prefix('#').unwrap_or(s.trim());
    // Six bytes that are not six ASCII characters cannot be cut in pairs.
    if s.len() != 6 || !s.is_ascii() {
        return None;
    }
    let byte = |i: usize| u8::from_str_radix(&s[i..i + 2], 16).ok();
    Some([byte(0)?, byte(2)?, byte(4)?])
}

/// Extract the embedded ICC color profile (TIFF tag 34675) for a main-image
/// ROI, if present.
///
/// Leica stores it on the base full-resolution IFD. The SCN IFD layout is
/// per-level, and per-channel for fluorescence, so this scans the series' IFDs
/// from base to coarse and returns the first that carries the tag. The base
/// full-resolution IFDs are visited first, matching where the profile lives.
fn extract_icc(
    reader: &TiffReader,
    ifds: &[Ifd],
    series: &Series,
) -> Result<Option<petunia_core::IccProfile>> {
    for level in &series.levels {
        for &ifd_idx in &level.ifds {
            if let Some(ifd) = ifds.get(ifd_idx as usize)
                && let Some(entry) = ifd.get(tags::INTER_COLOR_PROFILE)
            {
                return Ok(Some(reader.entry_profile(entry)?));
            }
        }
    }
    Ok(None)
}

/// Decode every tile of an IFD into one full-image `Array`.
///
/// Used for the macro associated image, which decodes to at most about 5 MB.
pub(crate) fn decode_full_image_to_rgb(tr: &TileReader) -> Result<Array> {
    let w = tr.image_width;
    let h = tr.image_height;
    let nch = u32::from(tr.samples_per_pixel);
    if nch != 1 && nch != 3 {
        return Err(Error::UnsupportedFormat(format!("SCN macro: SamplesPerPixel = {nch} (only 1 or 3 are supported)")));
    }
    let bpp = nch as usize * tr.sample_type.bytes();
    let mut out = vec![0u8; crate::tile::image_bytes(w, h, nch, tr.sample_type)?];
    let out_stride = w as usize * bpp;
    let tw = tr.tile_width;
    let th = tr.tile_height;
    for ty in 0..tr.tile_rows {
        for tx in 0..tr.tile_cols {
            let tile = tr.decode_tile(tx, ty)?;
            let tile_x0 = tx * tw;
            let tile_y0 = ty * th;
            let copy_w = (w - tile_x0).min(tw) as usize;
            let copy_h = (h - tile_y0).min(th) as usize;
            let src_stride = tile.width as usize * bpp;
            for r in 0..copy_h {
                let src_off = r * src_stride;
                let dst_y = tile_y0 as usize + r;
                let dst_off = dst_y * out_stride + tile_x0 as usize * bpp;
                out[dst_off..dst_off + copy_w * bpp]
                    .copy_from_slice(&tile.data[src_off..src_off + copy_w * bpp]);
            }
        }
    }
    Array::from_raw(out, [1, 1, h, w, nch], ChannelStorage::Interleaved, tr.sample_type)
}

fn build_root_properties(
    descriptor: &ScnDescriptor,
    catalog: &Catalog,
    path: &Path,
) -> Metadata {
    use petunia_core::metadata as kp;
    let mut meta = Metadata::new();
    meta.insert(kp::VENDOR, "leica");
    meta.insert("scn.path", path.display().to_string());

    if let Some(name) = &descriptor.collection.name {
        meta.insert("leica.collection-name", name.clone());
    }
    if let Some(uuid) = &descriptor.collection.uuid {
        meta.insert("leica.collection-uuid", uuid.clone());
    }
    if let Some(barcode) = &descriptor.collection.barcode {
        meta.insert("leica.barcode", barcode.clone());
    }

    // Mirror per-series fields from the *first* series (closest match to
    // the old single-Slide properties shape).
    if let Some(series) = catalog.series.first() {
        if let Some(power) = series.objective {
            meta.insert(kp::OBJECTIVE_POWER, format!("{power}"));
            meta.insert("leica.objective", format!("{power}"));
        }
        if let Some(na) = series.numerical_aperture {
            meta.insert("leica.aperture", format!("{na}"));
        }
        if let Some(src) = &series.illumination_source {
            meta.insert("leica.illumination-source", src.clone());
        }
        if let Some(d) = &series.creation_date {
            meta.insert("leica.creation-date", d.clone());
        }
        if let Some(m) = &series.device_model {
            meta.insert("leica.device-model", m.clone());
        }
        if let Some(v) = &series.device_version {
            meta.insert("leica.device-version", v.clone());
        }
        if let Some(name) = &series.name {
            meta.insert("leica.image-name", name.clone());
        }
        if let Some(level0) = series.levels.first() {
            if level0.width > 0 {
                let mpp_x = series.view.size_x_nm as f64 / (1000.0 * level0.width as f64);
                meta.insert(kp::MPP_X, format!("{mpp_x}"));
            }
            if level0.height > 0 {
                let mpp_y = series.view.size_y_nm as f64 / (1000.0 * level0.height as f64);
                meta.insert(kp::MPP_Y, format!("{mpp_y}"));
            }
        }
        // `spacingZ` is the scanner's focus step and is written whether or
        // not more than one plane was kept - two of the three fixtures in
        // the tree carry `spacingZ="400"` on a single-plane image. It only
        // describes a distance *between planes* once there are planes to be
        // between, so it is reported as `mpp_z` only then; publishing it for
        // a single-plane scan would assert a Z geometry the file does not
        // have.
        if series.focal_planes > 1 && series.view.spacing_z_nm > 0 {
            let mpp_z = series.view.spacing_z_nm as f64 / 1000.0;
            meta.insert(kp::MPP_Z, format!("{mpp_z}"));
        }
        // Kept under a vendor key regardless, since it is real metadata even
        // when it is not a plane spacing.
        if series.view.spacing_z_nm != 0 {
            meta.insert(
                "leica.spacing-z-nm",
                format!("{}", series.view.spacing_z_nm),
            );
        }
        for (i, ch) in series.channel_settings.iter().enumerate() {
            if let Some(name) = &ch.name {
                meta.insert(format!("leica.channel{i}.name"), name.clone());
            }
            if let Some(rgb) = &ch.rgb {
                meta.insert(format!("leica.channel{i}.rgb"), rgb.clone());
            }
        }
    }

    meta.insert("scn.main-image-count", format!("{}", catalog.series.len()));
    meta.insert("scn.macro-count", format!("{}", catalog.macros.len()));
    meta
}

fn read_descriptor(reader: &TiffReader, ifds: &[Ifd]) -> Result<ScnDescriptor> {
    let ifd0 = ifds
        .first()
        .ok_or_else(|| Error::InvalidFormat("SCN: file has no IFDs".into()))?;
    let entry = ifd0
        .get(tags::IMAGE_DESCRIPTION)
        .ok_or_else(|| Error::InvalidFormat("SCN: IFD0 missing ImageDescription".into()))?;
    let xml = reader.entry_ascii(entry)?;
    parse_descriptor(&xml)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_colour_that_is_not_six_hex_digits_is_no_colour() {
        assert_eq!(parse_rgb_hex("00FF7f"), Some([0, 255, 127]));
        assert_eq!(parse_rgb_hex(" #00FF7F "), Some([0, 255, 127]));
        // The last two are six bytes, with a character across a pair's edge.
        for bad in ["", "00FF", "00FF000", "00GG00", "000\u{435}F", "\u{FFFD}\u{FFFD}"] {
            assert_eq!(parse_rgb_hex(bad), None, "{bad:?}");
        }
    }
}
