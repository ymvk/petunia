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
        let index_name = &manifest.hierarchical.index_file;
        let index_path = petunia_core::source::sibling(&companion_dir, index_name).ok_or_else(|| {
            Error::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "MIRAX Slidedat.ini: INDEXFILE names {index_name:?}, which is not a file in {}",
                    companion_dir.display()
                ),
            ))
        })?;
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder of its own, gone when the test is.
    struct Folder(PathBuf);

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A data file of one uncompressed 4 x 4 image, every sample of it `value`.
    fn data(value: u8) -> Vec<u8> {
        let mut out = vec![0; crate::data_files::DATA_FILE_HEADER_LEN];
        out.extend(b"BM");
        for (len, field) in [(4, 54 + 48), (4, 0), (4, 54), (4, 40), (4, 4), (4, 4), (2, 1), (2, 24), (24, 0u32)] {
            let mut field = field.to_le_bytes().to_vec();
            field.resize(len.max(4), 0);
            out.extend(&field[..len]);
        }
        out.extend([value; 48]);
        out
    }

    /// The index of a slide whose one level is the one image of [`data`].
    fn index() -> Vec<u8> {
        index_of(0)
    }

    /// As [`index`], for a slide that numbers its one image `image`.
    fn index_of(image: u32) -> Vec<u8> {
        let mut out = vec![0; 45];
        out[..5].copy_from_slice(b"01.02");
        let mut put = |at: usize, value: u32| {
            out.resize(out.len().max(at + 4), 0);
            out[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        // The roots, the record of the level, and its page of one entry.
        for (at, value) in [(37, 64), (41, 72), (64, 80), (72, 0), (80, 1), (84, 0)] {
            put(at, value);
        }
        for (i, value) in [image, crate::data_files::DATA_FILE_HEADER_LEN as u32, 54 + 48, 0].into_iter().enumerate() {
            put(88 + 4 * i, value);
        }
        out
    }

    /// Open the slide in `dir` whose manifest names its data file `data` and
    /// its index `index`, and return the first sample of its pixels.
    fn first_sample(dir: &Path, data: &str, index: &str) -> Result<u8> {
        first_sample_of(dir, data, index, 4)
    }

    /// As [`first_sample`], for a slide whose manifest says its images are
    /// `side` pixels wide and high.
    fn first_sample_of(dir: &Path, data: &str, index: &str, side: u32) -> Result<u8> {
        let ini = format!(
            "[GENERAL]\nIMAGENUMBER_X = 1\nIMAGENUMBER_Y = 1\nCameraImageDivisionsPerSide = 1\n\
             [HIERARCHICAL]\nINDEXFILE = {index}\nPAGEELEMENTCOUNT = 1\nHIER_COUNT = 1\nNONHIER_COUNT = 0\n\
             HIER_0_NAME = Slide zoom level\nHIER_0_COUNT = 1\nHIER_0_SECTION = LAYER_0_SECTION\n\
             HIER_0_VAL_0_SECTION = LAYER_0_LEVEL_0_SECTION\n\
             [DATAFILE]\nFILE_COUNT = 1\nFILE_0 = {data}\n\
             [LAYER_0_LEVEL_0_SECTION]\nDIGITIZER_WIDTH = {side}\nDIGITIZER_HEIGHT = {side}\nIMAGE_FORMAT = BMP24\n\
             IMAGE_CONCAT_FACTOR = 0\n"
        );
        std::fs::write(dir.join("slide").join(SLIDEDAT_INI), ini).unwrap();
        let scan = Scan::open(dir.join("slide.mrxs"))?.to_scan();
        Ok(scan.read(petunia_core::Region::all())?.as_slice()[0])
    }

    /// A stored image smaller or larger than its level says is an error of
    /// the read, so nothing is painted from pixels the image does not have.
    #[test]
    fn a_stored_image_of_another_size_than_its_level_says_is_an_error() {
        let dir = Folder(std::env::temp_dir().join(format!("petunia-mrxs-sizes-{}", std::process::id())));
        let slide = dir.0.join("slide");
        std::fs::create_dir_all(&slide).unwrap();
        for (path, bytes) in [(dir.0.join("slide.mrxs"), Vec::new()), (slide.join("Index.dat"), index()), (slide.join("Data0000.dat"), data(10))] {
            std::fs::write(path, bytes).unwrap();
        }
        assert_eq!(first_sample_of(&dir.0, "Data0000.dat", "Index.dat", 4).unwrap(), 10);
        for side in [2, 8, 300] {
            let why = first_sample_of(&dir.0, "Data0000.dat", "Index.dat", side).unwrap_err().to_string();
            assert!(why.contains("4x4") && why.contains(&format!("{side}x{side}")), "{why}");
        }
    }

    /// A read makes what it returns and no more, wherever it starts. A tile
    /// is as large as the manifest says, so a read of one pixel at a tile's
    /// corner does not take the rest of the tile with it. It still reads where
    /// the image that covers the other end of the tile is damaged.
    #[test]
    fn a_read_at_the_corner_of_a_tile_leaves_the_rest_of_it() {
        let dir = Folder(std::env::temp_dir().join(format!("petunia-mrxs-corner-{}", std::process::id())));
        let slide = dir.0.join("slide");
        std::fs::create_dir_all(&slide).unwrap();
        let ini = "[GENERAL]\nIMAGENUMBER_X = 2\nIMAGENUMBER_Y = 1\nCameraImageDivisionsPerSide = 1\n\
             [HIERARCHICAL]\nINDEXFILE = Index.dat\nPAGEELEMENTCOUNT = 2\nHIER_COUNT = 1\nNONHIER_COUNT = 1\n\
             HIER_0_NAME = Slide zoom level\nHIER_0_COUNT = 1\nHIER_0_SECTION = LAYER_0_SECTION\n\
             HIER_0_VAL_0_SECTION = LAYER_0_LEVEL_0_SECTION\n\
             NONHIER_0_NAME = VIMSLIDE_POSITION_BUFFER\nNONHIER_0_COUNT = 1\n\
             NONHIER_0_SECTION = NONHIERLAYER_0_SECTION\nNONHIER_0_VAL_0 = default\n\
             NONHIER_0_VAL_0_SECTION = NONHIERLAYER_0_LEVEL_0_SECTION\n\
             [DATAFILE]\nFILE_COUNT = 1\nFILE_0 = Data0000.dat\n\
             [LAYER_0_LEVEL_0_SECTION]\nDIGITIZER_WIDTH = 4\nDIGITIZER_HEIGHT = 4\nOVERLAP_X = 2\n\
             IMAGE_FORMAT = BMP24\nIMAGE_CONCAT_FACTOR = 0\n";
        // The second camera stands two pixels on, and its image starts a byte
        // into the first one's, where none does.
        let mut images = data(10);
        let (image, positions) = (crate::data_files::DATA_FILE_HEADER_LEN as u32, images.len() as u32);
        for x in [0i32, 2] {
            images.push(1);
            images.extend([x, 0].into_iter().flat_map(i32::to_le_bytes));
        }
        // The two roots, each of one record, and the page of each record.
        let mut index = b"01.02".to_vec();
        index.resize(156, 0);
        let level = [2, 0, 0, image, 54 + 48, 0, 1, image + 1, 54 + 47, 0];
        let layer = [1, 0, 0, 0, positions, 18, 0];
        let words = [(37, &[64u32, 68][..]), (64, &[72, 128]), (72, &level), (128, &layer)];
        for (at, words) in words {
            for (i, word) in words.iter().enumerate() {
                index[at + 4 * i..at + 4 * i + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        for (path, bytes) in [
            (dir.0.join("slide.mrxs"), Vec::new()),
            (slide.join(SLIDEDAT_INI), ini.into()),
            (slide.join("Index.dat"), index),
            (slide.join("Data0000.dat"), images),
        ] {
            std::fs::write(path, bytes).unwrap();
        }
        let scan = Scan::open(dir.0.join("slide.mrxs")).unwrap().to_scan();
        assert_eq!(scan.default_image().unwrap().dimensions(), (6, 4));
        assert!(scan.read(petunia_core::Region::bbox(0, 0, 4, 4)).is_err());
        assert_eq!(scan.read(petunia_core::Region::bbox(0, 0, 1, 1)).unwrap().as_slice(), [10; 3]);
    }

    /// A manifest of a few hundred bytes may state millions of camera rows.
    /// The slide opens and reads its one image where the index puts it, in
    /// the last of them, and its fill colour everywhere else.
    #[test]
    fn a_slide_that_states_millions_of_rows_reads_its_one_image() {
        let dir = Folder(std::env::temp_dir().join(format!("petunia-mrxs-rows-{}", std::process::id())));
        let slide = dir.0.join("slide");
        std::fs::create_dir_all(&slide).unwrap();
        let rows = 3_000_000u32;
        let ini = format!(
            "[GENERAL]\nIMAGENUMBER_X = 1\nIMAGENUMBER_Y = {rows}\nCameraImageDivisionsPerSide = 1\n\
             [HIERARCHICAL]\nINDEXFILE = Index.dat\nPAGEELEMENTCOUNT = 1\nHIER_COUNT = 1\nNONHIER_COUNT = 0\n\
             HIER_0_NAME = Slide zoom level\nHIER_0_COUNT = 1\nHIER_0_SECTION = LAYER_0_SECTION\n\
             HIER_0_VAL_0_SECTION = LAYER_0_LEVEL_0_SECTION\n\
             [DATAFILE]\nFILE_COUNT = 1\nFILE_0 = Data0000.dat\n\
             [LAYER_0_LEVEL_0_SECTION]\nDIGITIZER_WIDTH = 4\nDIGITIZER_HEIGHT = 4\nIMAGE_FORMAT = BMP24\n\
             IMAGE_CONCAT_FACTOR = 0\n"
        );
        for (path, bytes) in [
            (dir.0.join("slide.mrxs"), Vec::new()),
            (slide.join(SLIDEDAT_INI), ini.into_bytes()),
            (slide.join("Index.dat"), index_of(rows - 1)),
            (slide.join("Data0000.dat"), data(10)),
        ] {
            std::fs::write(path, bytes).unwrap();
        }
        let scan = Scan::open(dir.0.join("slide.mrxs")).unwrap().to_scan();
        assert_eq!(scan.default_image().unwrap().dimensions(), (4, 4 * rows));
        let read = |y: u32, h: u32| scan.read(petunia_core::Region::bbox(0, y, 4, h)).unwrap();
        assert!(read(4 * (rows - 1), 4).as_slice().iter().all(|&sample| sample == 10));
        let above = read(4 * (rows - 2) + 1, 6);
        let (fill, image) = above.as_slice().split_at(3 * 4 * 3);
        assert!(fill.iter().all(|&sample| sample == 0) && image.iter().all(|&sample| sample == 10));
        assert!(read(0, 8).as_slice().iter().all(|&sample| sample == 0));
    }

    /// A slide's manifest names its files, and only the ones in the slide's
    /// folder are read, by whatever path it spells.
    #[test]
    fn a_manifest_reaches_no_file_outside_the_slides_folder() {
        let dir = Folder(std::env::temp_dir().join(format!("petunia-mrxs-names-{}", std::process::id())));
        let (slide, outside) = (dir.0.join("slide"), dir.0.join("outside"));
        std::fs::create_dir_all(slide.join("sub")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        for (path, bytes) in [
            (dir.0.join("slide.mrxs"), Vec::new()),
            (slide.join("Index.dat"), index()),
            (slide.join("Data0000.dat"), data(10)),
            (slide.join("sub/Data0001.dat"), data(20)),
            (outside.join("Data0000.dat"), data(99)),
            (outside.join("Secret.dat"), data(99)),
            (outside.join("Other.dat"), index()),
        ] {
            std::fs::write(path, bytes).unwrap();
        }
        let there = |name: &str| outside.join(name).to_str().unwrap().to_owned();

        assert_eq!(first_sample(&dir.0, "Data0000.dat", "Index.dat").unwrap(), 10);
        for name in ["sub/Data0001.dat", "sub\\Data0001.dat"] {
            assert_eq!(first_sample(&dir.0, name, "Index.dat").unwrap(), 20, "{name}");
        }
        // A path of the computer that wrote the slide means its own copy.
        for name in [there("Data0000.dat"), "../outside/Data0000.dat".into(), "C:\\scans\\slide\\Data0000.dat".into()] {
            assert_eq!(first_sample(&dir.0, &name, "Index.dat").unwrap(), 10, "{name}");
        }
        for name in [there("Secret.dat"), "../outside/Secret.dat".into(), "..\\outside\\Secret.dat".into(), "Data0007.dat".into()] {
            let why = first_sample(&dir.0, &name, "Index.dat").unwrap_err().to_string();
            assert!(why.contains(name.rsplit(['/', '\\']).next().unwrap()), "{why}");
        }
        for name in [there("Other.dat"), "../outside/Other.dat".into(), "Index2.dat".into()] {
            let why = first_sample(&dir.0, "Data0000.dat", &name).unwrap_err();
            assert!(matches!(&why, Error::Io(e) if e.kind() == std::io::ErrorKind::NotFound), "{why}");
            let why = why.to_string();
            assert!(why.contains("INDEXFILE") && why.contains(&format!("{name:?}")), "{why}");
        }
    }
}
