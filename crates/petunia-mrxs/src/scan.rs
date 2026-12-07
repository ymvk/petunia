// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! [`Scan`] for MIRAX (`.mrxs`) whole-slide images.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use petunia_core::cache::Releasable;
use petunia_core::{Array, Axes, ChannelDesc, ChannelStorage, ImageDesc, ImageRole, LevelInfo, Photometric, Metadata, Result, SampleType, metadata};

use petunia_core::{ImageParts, MmapSource};
use crate::codec::{decode_tile, TileCodec};
use crate::data_files::DataFiles;
use crate::error::Error;
use crate::index::{IndexData, NonhierRecord};
use crate::level::{MrxsLevel};
use crate::manifest::{parse_file as parse_manifest_file, Manifest, SlideMode};
use crate::positions::open as open_positions;
use crate::pyramid::Pyramid;

const MRXS_EXT: &str = ".mrxs";
const SLIDEDAT_INI: &str = "Slidedat.ini";

/// An opened MIRAX file.
///
/// Builds a [`petunia_core::Scan`] with one main pyramid + role-tagged
/// label/macro/thumbnail entries.
pub struct Scan {
    companion_dir: PathBuf,
    mrxs_path: PathBuf,
    #[allow(dead_code)]
    data_files: Arc<DataFiles>,
    main: MainPyramid,
    associated: Vec<AssociatedPyramid>,
    properties: Metadata,
    /// One per stored sample on a fluorescence slide, empty otherwise.
    /// See [`channel_descs`].
    channels: Vec<ChannelDesc>,
}

struct MainPyramid {
    desc: ImageDesc,
    levels: Vec<Arc<MrxsLevel>>,
    /// Embedded ICC color profile, extracted at open time from the base level's
    /// first JPEG tile (MIRAX has no container ICC tag).
    ///
    /// `None` for PNG/BMP24-tiled slides or tiles without a profile.
    icc: Option<Vec<u8>>,
}

struct AssociatedPyramid {
    desc: ImageDesc,
    level: Arc<AssociatedLevel>,
}

/// Lazy-decoded MIRAX associated image (label / macro / thumbnail).
///
/// Wraps the encoded blob bytes + tile codec; decodes on first read and keeps
/// the image until the level is released.
struct AssociatedLevel {
    info: LevelInfo,
    data_files: Arc<DataFiles>,
    file: u32,
    offset: u32,
    length: u32,
    codec: TileCodec,
    cached: Releasable<Array>,
}

impl AssociatedLevel {
    fn new(
        data_files: Arc<DataFiles>,
        file: u32,
        offset: u32,
        length: u32,
        codec: TileCodec,
        width: u32,
        height: u32,
    ) -> Self {
        let channels: u32 = 3;
        Self {
            info: LevelInfo {
                width,
                height,
                tile_width: width,
                tile_height: height,
                downsample: 1.0,
                sample_type: SampleType::U8,
                channel_storage: ChannelStorage::Interleaved,
                photometric: Photometric::from_samples(channels),
                axes: Axes { c: petunia_core::AxisExtent::of(channels), ..Axes::default() },
            },
            data_files,
            file,
            offset,
            length,
            codec,
            cached: Releasable::new(),
        }
    }

    fn decoded(&self) -> Result<Arc<Array>> {
        self.cached.get_or_try_init(|| {
            let bytes = self.data_files.range(self.file, self.offset, self.length)?;
            decode_tile(&bytes, self.codec)
        })
    }
}

/// Native `LevelBackend` for associated images.
///
/// `decode` *is* this level's decode, and it carries no axis checks. Core runs
/// those once against `LevelInfo::axes` above the trait.
impl petunia_core::LevelBackend for AssociatedLevel {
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

impl AssociatedLevel {
    pub(crate) fn level_info(&self) -> &LevelInfo {
        &self.info
    }

}

impl std::fmt::Debug for Scan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Scan")
            .field("mrxs_path", &self.mrxs_path)
            .field("companion_dir", &self.companion_dir)
            .field("level_count", &self.main.levels.len())
            .finish()
    }
}

impl Scan {
    /// Open and parse a MIRAX file.
    ///
    /// `path` should point at the `.mrxs` stub; the companion `<basename>/`
    /// folder must sit next to it.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mrxs_path = path.as_ref().to_path_buf();
        let path_str = mrxs_path.to_string_lossy();
        if !path_str.to_lowercase().ends_with(MRXS_EXT) {
            return Err(Error::InvalidFormat(format!(
                "MIRAX path does not end with {MRXS_EXT}: {}",
                mrxs_path.display()
            )));
        }
        let companion_dir = {
            let stripped = &path_str[..path_str.len() - MRXS_EXT.len()];
            PathBuf::from(stripped.to_string())
        };
        if !companion_dir.is_dir() {
            return Err(Error::InvalidFormat(format!(
                "MIRAX companion folder not found: {}",
                companion_dir.display()
            )));
        }
        let slidedat = companion_dir.join(SLIDEDAT_INI);
        if !slidedat.is_file() {
            return Err(Error::InvalidFormat(format!(
                "MIRAX companion folder is missing {SLIDEDAT_INI}: {}",
                companion_dir.display()
            )));
        }

        let manifest = parse_manifest_file(&slidedat)?;
        let index_path = companion_dir.join(&manifest.hierarchical.index_file);
        // Mapped rather than read, since each level walks its record's pages
        // again when it is first read.
        let index_file = Arc::new(MmapSource::open(&index_path)?);
        let index = crate::index::parse(index_file.as_slice(), &manifest)?;
        let data_files = Arc::new(DataFiles::open(&manifest, &companion_dir)?);
        let pyramid = Arc::new(Pyramid::from_manifest(&manifest)?);
        let positions = open_positions(&manifest, &index, &data_files)?.map(Arc::new);
        let photometric = photometric_for(&manifest);

        // Build all pyramid levels eagerly - MIRAX has a single addressable
        // image with no Z/C/T axes, so there's no point deferring. Each places
        // its tiles when it is first read, and all of them share one cache of
        // decoded source images.
        let image_cache = Arc::new(petunia_core::TileCache::new(crate::level::DEFAULT_IMAGE_CACHE_BYTES));
        let mut levels: Vec<Arc<MrxsLevel>> = Vec::with_capacity(pyramid.levels.len());
        for (i, py_level) in pyramid.levels.iter().enumerate() {
            let section = format!("LAYER_0_LEVEL_{i}_SECTION");
            let record = index.hier_by_section(&section).ok_or_else(|| {
                Error::InvalidFormat(format!(
                    "MIRAX index has no record for [{section}]"
                ))
            })?;
            let level = MrxsLevel::build(
                &pyramid,
                py_level.level,
                record,
                &index_file,
                positions.as_ref(),
                Arc::clone(&data_files),
                &image_cache,
                photometric,
            )?;
            levels.push(Arc::new(level));
        }

        let top = &levels[0];
        // MIRAX carries no container-level ICC tag; the profile (if any)
        // is embedded in the base level's JPEG tiles' APP2 segments.
        // Header-only parse of a single tile - never fails open.
        let icc = top.first_tile_icc();
        let main_desc = ImageDesc {
            role: ImageRole::Pyramid,
            name: None,
            base_dimensions: (top.level_info().width, top.level_info().height),
            level_count: levels.len(),
            sample_type: top.level_info().sample_type,
            channel_storage: top.level_info().channel_storage,
            photometric: top.level_info().photometric,
            axes: top.level_info().axes,
        };

        let mut image_descs: Vec<ImageDesc> = Vec::with_capacity(1 + 3);
        image_descs.push(main_desc.clone());

        let associated = build_associated(&index, &manifest, &data_files, &mut image_descs);

        let properties = build_properties(&manifest);
        let channels = channel_descs(&manifest);

        Ok(Self {
            companion_dir,
            mrxs_path,
            data_files,
            main: MainPyramid { desc: main_desc, levels, icc },
            associated,
            properties,
            channels,
        })
    }

    /// Path to the `.mrxs` stub file.
    pub fn path(&self) -> &Path {
        &self.mrxs_path
    }

    /// Path to the companion `<basename>/` folder.
    pub fn companion_dir(&self) -> &Path {
        &self.companion_dir
    }
}

impl Scan {
    /// This parse, as the user-facing [`petunia_core::Scan`].
    ///
    /// This borrows rather than consumes. Every level is an `Arc`, so the call
    /// is a handful of refcount bumps and the reader's own accessors stay
    /// usable.
    pub fn to_scan(&self) -> petunia_core::Scan {
        let mut images = Vec::with_capacity(1 + self.associated.len());
        images.push(ImageParts {
            desc: self.main.desc.clone(),
            levels: self
                .main
                .levels
                .iter()
                .map(|l| Arc::clone(l) as Arc<dyn petunia_core::LevelBackend>)
                .collect(),
            channels: self.channels.clone(),
            icc_profile: self.main.icc.clone().map(Into::into),
            default_plane: self.main.desc.middle_plane(),
        });
        for a in &self.associated {
            images.push(ImageParts {
                desc: a.desc.clone(),
                levels: vec![Arc::clone(&a.level) as Arc<dyn petunia_core::LevelBackend>],
                channels: Vec::new(),
                icc_profile: None,
                default_plane: a.desc.middle_plane(),
            });
        }
        petunia_core::Scan::from_parts(images, self.properties.clone(), 0)
    }
}

fn build_associated(
    index: &IndexData,
    manifest: &Manifest,
    data_files: &Arc<DataFiles>,
    image_descs: &mut Vec<ImageDesc>,
) -> Vec<AssociatedPyramid> {
    let mut out: Vec<AssociatedPyramid> = Vec::new();
    let table: &[(ImageRole, &str, &str, &str, &str, &str)] = &[
        (
            ImageRole::Macro,
            "macro",
            "ScanDataLayer_SlideThumbnail",
            "THUMBNAIL_IMAGE_TYPE",
            "THUMBNAIL_IMAGE_WIDTH",
            "THUMBNAIL_IMAGE_HEIGHT",
        ),
        (
            ImageRole::Label,
            "label",
            "ScanDataLayer_SlideBarcode",
            "BARCODE_IMAGE_TYPE",
            "BARCODE_IMAGE_WIDTH",
            "BARCODE_IMAGE_HEIGHT",
        ),
        (
            ImageRole::Thumbnail,
            "thumbnail",
            "ScanDataLayer_SlidePreview",
            "PREVIEW_IMAGE_TYPE",
            "PREVIEW_IMAGE_WIDTH",
            "PREVIEW_IMAGE_HEIGHT",
        ),
    ];

    let scan_layer = manifest
        .hierarchical
        .nonhier_layers
        .iter()
        .find(|n| n.name == "Scan data layer");
    let Some(scan_layer) = scan_layer else {
        return out;
    };

    for &(role, name, val_value, type_key, width_key, height_key) in table {
        let Some(val) = scan_layer.values.iter().find(|v| v.name == val_value) else {
            continue;
        };
        let Some(section_block) =
            manifest.nonhier_levels.values().find(|s| s.section == val.section)
        else {
            continue;
        };
        let Some(format_str) = section_block.raw.get(type_key) else {
            continue;
        };
        let Ok(codec) = TileCodec::parse(format_str) else {
            continue;
        };
        let Some(record) = find_nonhier_record(index, &val.section) else {
            continue;
        };
        let Some(entry) = record.entries.first() else {
            continue;
        };
        let width = section_block
            .raw
            .get(width_key)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0u32);
        let height = section_block
            .raw
            .get(height_key)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0u32);

        let level = AssociatedLevel::new(
            Arc::clone(data_files),
            entry.file,
            entry.offset,
            entry.length,
            codec,
            width,
            height,
        );
        let assoc_channels: u32 = 3;
        let desc = ImageDesc {
            role,
            name: Some(name.to_string()),
            base_dimensions: (width, height),
            level_count: 1,
            sample_type: SampleType::U8,
            channel_storage: ChannelStorage::Interleaved,
            photometric: Photometric::from_samples(assoc_channels),
            axes: Axes { c: petunia_core::AxisExtent::of(assoc_channels), ..Axes::default() },
        };
        image_descs.push(desc.clone());
        out.push(AssociatedPyramid { desc, level: Arc::new(level) });
    }
    out
}

fn find_nonhier_record<'a>(index: &'a IndexData, section: &str) -> Option<&'a NonhierRecord> {
    index.nonhier_by_section(section)
}

/// The meaning of the three stored samples.
///
/// MIRAX always stores three interleaved 8-bit samples per pixel, but on a
/// fluorescence slide those are one fluorophore each, packed one per sample by
/// `STORING_CHANNEL_NUMBER`. Such a slide often renders correctly as RGB,
/// because the scanner assigns the primaries as display colours, and that is
/// why `Rgb` is the wrong label. A consumer told "colour triple" has no reason
/// to offer per-channel controls over three independent measurements.
///
/// `Multichannel` is claimed only when the filters account for the samples one
/// for one. The slide must say fluorescence, there must be as many filters as
/// samples, and their storing channels must be exactly `0..n` with no
/// duplicates. A
/// fluorescence slide with more filters than samples stores them somewhere this
/// reader does not look, and labelling that as three tidy channels would be
/// worse than saying `Rgb`.
/// The fluorophore per stored sample, in `petunia_core` terms.
///
/// Empty unless [`photometric_for`] says the filters account for the samples
/// one for one, which is the same condition and for the same reason. A partial
/// mapping would tint some channels correctly and guess at the rest.
///
/// A brightfield slide gets nothing. Its three samples are red, green and blue
/// by the storage layout, which [`Photometric`] states, and its one filter is
/// called `Default`.
fn channel_descs(manifest: &Manifest) -> Vec<ChannelDesc> {
    if photometric_for(manifest) != Photometric::Multichannel {
        return Vec::new();
    }
    let filters = manifest.filters();
    // `active: true` rather than a derived default: a channel the slide
    // measured is one it meant to be shown.
    let unstated = ChannelDesc { label: None, color: None, window: None, active: true };
    let mut out = vec![unstated; filters.len()];
    for f in &filters {
        if let Some(ch) = f.storing_channel
            && let Some(slot) = out.get_mut(ch as usize)
        {
            *slot = ChannelDesc {
                label: f.name.clone(),
                color: f.color_rgb,
                window: None,
                active: true,
            };
        }
    }
    out
}

fn photometric_for(manifest: &Manifest) -> Photometric {
    const SAMPLES: usize = 3;
    if manifest.slide_mode() != SlideMode::Fluorescence {
        return Photometric::from_samples(SAMPLES as u32);
    }
    let filters = manifest.filters();
    if filters.len() != SAMPLES {
        return Photometric::from_samples(SAMPLES as u32);
    }
    let mut seen = [false; SAMPLES];
    for f in &filters {
        match f.storing_channel {
            Some(ch) if (ch as usize) < SAMPLES => seen[ch as usize] = true,
            _ => return Photometric::from_samples(SAMPLES as u32),
        }
    }
    if seen.iter().all(|&v| v) {
        Photometric::Multichannel
    } else {
        Photometric::from_samples(SAMPLES as u32)
    }
}

fn build_properties(manifest: &Manifest) -> Metadata {
    let mut p = Metadata::new();
    p.insert(metadata::VENDOR, "mirax");

    if let Some(level0) = manifest.layer_level(0, 0) {
        if let Some(mpp_x) = level0.mpp_x {
            p.insert(metadata::MPP_X, format!("{mpp_x}"));
        }
        if let Some(mpp_y) = level0.mpp_y {
            p.insert(metadata::MPP_Y, format!("{mpp_y}"));
        }
    }
    if let Some(mag) = manifest.general.objective_magnification
        && mag > 0.0
    {
        p.insert(metadata::OBJECTIVE_POWER, format!("{mag}"));
    }

    // Acquisition mode and the filters behind it. Every one of these values
    // is already in the raw dump below, but only as `mirax.LAYER_1_LEVEL_0_
    // SECTION.FILTER_NAME` - which a caller can only find if it already knows
    // that this slide happens to put filters in `HIER_1`. MIRAX identifies
    // its hierarchies by name and not by index, so resolving that is the
    // reader's job, and these keys are the resolved answer.
    //
    // They matter because of what the pixels are: petunia returns the
    // scanner's stored image, which on a fluorescence slide is a composite
    // and not the per-filter channels. A consumer that knows the slide is
    // fluorescent, and knows the filter names and colours, can say so instead
    // of presenting a composite as if it were ordinary RGB.
    let mode = manifest.slide_mode();
    p.insert(
        "mirax.slide-mode",
        match mode {
            SlideMode::Brightfield => "brightfield",
            SlideMode::Fluorescence => "fluorescence",
            SlideMode::Unknown => "unknown",
        },
    );
    let filters = manifest.filters();
    if !filters.is_empty() {
        p.insert("mirax.filter-count", filters.len().to_string());
    }
    // Which stored sample each filter landed in. Published only when the
    // mapping is complete, because a partial one is worse than none: a
    // consumer would tint some channels correctly and guess at the rest.
    if photometric_for(manifest) == Photometric::Multichannel {
        let mut by_channel = vec![String::new(); filters.len()];
        for f in &filters {
            if let Some(ch) = f.storing_channel
                && let Some(slot) = by_channel.get_mut(ch as usize)
                && let Some(name) = &f.name
            {
                *slot = name.clone();
            }
        }
        p.insert("mirax.channel-names", by_channel.join(","));
    }
    for f in &filters {
        let i = f.index;
        if let Some(name) = &f.name {
            p.insert(format!("mirax.filter{i}.name"), name.clone());
        }
        if let Some([r, g, b]) = f.color_rgb {
            p.insert(
                format!("mirax.filter{i}.color"),
                format!("#{r:02X}{g:02X}{b:02X}"),
            );
        }
        if let Some(ch) = f.storing_channel {
            p.insert(format!("mirax.filter{i}.storing-channel"), ch.to_string());
        }
        if let Some(t) = f.exposure_time {
            p.insert(format!("mirax.filter{i}.exposure-time"), t.to_string());
        }
    }

    for (section, kvs) in &manifest.raw {
        for (key, value) in kvs {
            p.insert(format!("mirax.{section}.{key}"), value.clone());
        }
    }
    p
}
