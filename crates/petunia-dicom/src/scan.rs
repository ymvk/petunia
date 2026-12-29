// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! [`Scan`] and [`DicomLevel`] for DICOM WSI folders.

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use petunia_core::Array;
use petunia_core::source::open_file;
use petunia_core::{ChannelDesc, ChannelStorage, ImageDesc, ImageRole, LevelBackend, LevelInfo, Plane, Metadata, Result as CoreResult, SampleType, Source, TileCache, TileKey};

use petunia_core::ImageParts;
use petunia_core::LevelRect;
use petunia_core::schedule::{self, copy_rect, Canvas, Job};
use crate::annotations::{self, Instance};
use crate::codec::{self, CodecHints, PaletteLut, TileDims};
use crate::error::{Error, Result};
use crate::frames::{build_sparse_index, FrameGrid, FrameTable, PartSpec};
use crate::parser;
use crate::pyramid::{
    decoded_layout, level_axes, sample_type_for, FrameOrganization, Pyramid, PyramidLevel,
};
use crate::series::{self, Head, SopProbe, HEAD_SEQUENCES};


/// PixelData `(7FE0,0010)`, holding the frames themselves, native or
/// encapsulated.
const TAG_PIXEL_DATA: u32 = 0x7FE0_0010;

/// ICC Profile attribute `(0028,2000)`, VR OB, the raw embedded `.icc` colour
/// profile.
///
/// Optional; absent on many WSI SOPs and typically identical across pyramid
/// levels when present.
const TAG_ICC_PROFILE: u32 = 0x0028_2000;

// PALETTE COLOR lookup table: per-channel descriptors (3x u16) + data (OW),
// PS3.3 C.7.6.3.1.5-6. Only the non-segmented data form is read.
const TAG_PALETTE_RED_DESC: u32 = 0x0028_1101;
const TAG_PALETTE_GREEN_DESC: u32 = 0x0028_1102;
const TAG_PALETTE_BLUE_DESC: u32 = 0x0028_1103;
const TAG_PALETTE_RED_DATA: u32 = 0x0028_1201;
const TAG_PALETTE_GREEN_DATA: u32 = 0x0028_1202;
const TAG_PALETTE_BLUE_DATA: u32 = 0x0028_1203;

// Resolution metadata. In WSI DICOM the physical pixel size is nested two
// sequences deep rather than sitting at the top level; see `pixel_spacing_um`.
const TAG_PIXEL_SPACING: u32 = 0x0028_0030;
const TAG_PIXEL_MEASURES: u32 = 0x0028_9110;
const TAG_SHARED_FUNCTIONAL_GROUPS: u32 = 0x5200_9229;
const TAG_IMAGED_VOLUME_WIDTH: u32 = 0x0048_0001;
const TAG_OPTICAL_PATH: u32 = 0x0048_0105;
const TAG_OBJECTIVE_LENS_POWER: u32 = 0x0048_0112;
const TAG_SLICE_THICKNESS: u32 = 0x0018_0050;
const TAG_SPACING_BETWEEN_SLICES: u32 = 0x0018_0088;

/// DICOM WSI directory.
///
/// Builds a [`petunia_core::Scan`] with one main pyramid plus role-tagged label
/// / macro / thumbnail entries.
pub struct Scan {
    main: MainPyramid,
    associated: Vec<AssociatedPyramid>,
    properties: Metadata,
    /// The decoded-frame cache every level and associated image shares.
    frame_cache: Arc<SlideCache>,
    /// What annotations of the slide refer to.
    slide: Arc<annotations::Slide>,
}

/// The decoded-frame cache of a slide, which its levels and associated images
/// share, and who sizes it.
struct SlideCache {
    frames: TileCache,
    /// Held while the budget is changed, so a walk growing the cache and a
    /// caller setting it cannot undo one another.
    budget: Mutex<Budget>,
    /// Lock-free mirror of whether the caller has pinned the budget.
    caller_set: std::sync::atomic::AtomicBool,
}

/// Who sizes a slide's frame cache.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Budget {
    /// A walk grows it to hold a row of frames
    /// ([`DicomLevel::fit_a_row_of_frames`]).
    Walks,
    /// The caller set it, and it stays as set.
    Caller,
}

struct MainPyramid {
    desc: ImageDesc,
    levels: Vec<Arc<DicomLevel>>,
    /// Raw embedded ICC profile from the base level's dataset
    /// (tag `(0028,2000)`), if present.
    icc: Option<Vec<u8>>,
    /// One per optical path when the channel axis *is* the optical path,
    /// empty otherwise. See [`channel_descs`].
    channels: Vec<ChannelDesc>,
}

/// What each optical path calls itself, in `petunia_core` terms.
///
/// A DICOM WSI's channel axis is the optical path, and only then. A brightfield
/// slide's three samples arrive inside one frame and are red, green and blue by
/// the photometric interpretation, which says so already. So this is empty
/// unless the level is [`ChannelStorage::Planar`], which
/// `pyramid::level_axes` reserves for the multi-path case.
///
/// No colour, because DICOM does not state one. `IlluminationWaveLength` and
/// the illumination-colour code sequence describe the light, and turning a
/// wavelength into a display colour is a choice a viewer makes.
fn channel_descs(labels: &[Option<String>], desc: &ImageDesc) -> Vec<ChannelDesc> {
    if desc.channel_storage != ChannelStorage::Planar
        || labels.len() != desc.axes.c.size as usize
    {
        return Vec::new();
    }
    labels
        .iter()
        .map(|label| ChannelDesc {
            label: label.clone(),
            color: None,
            window: None,
            // A path the instrument recorded is one it meant to be shown.
            active: true,
        })
        .collect()
}

struct AssociatedPyramid {
    desc: ImageDesc,
    level: Arc<DicomLevel>,
}

impl Scan {
    /// Set the budget in bytes of the decoded-frame cache, which every level
    /// and associated image of the slide shares, evicting down to it
    /// immediately.
    ///
    /// Pass 0 to disable frame caching, which suits a caller that keeps its own
    /// output cache and does not want this layer holding a duplicate working
    /// set. The default is 32 MiB for the slide, which a walk in tiles shorter
    /// than the frames grows to hold a row of them, up to 256 MiB. A budget set
    /// here stays as set.
    pub fn set_frame_cache_budget(&self, bytes: usize) {
        let mut budget = self.frame_cache.budget.lock().unwrap_or_else(PoisonError::into_inner);
        *budget = Budget::Caller;
        self.frame_cache.caller_set.store(true, std::sync::atomic::Ordering::Release);
        self.frame_cache.frames.set_budget_bytes(bytes);
    }

    /// Open a folder of `*.dcm` SOPs, or one `.dcm` file.
    ///
    /// Skips `DICOMDIR`; rejects folders without any `VL Whole Slide
    /// Microscopy` SOPs. A file opens the slide it belongs to, meaning every
    /// instance in its folder that shares its `SeriesInstanceUID`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if path.is_file() {
            return Scan::open_file(path);
        }
        Scan::open_listed(path, series::dcm_files(path)?)
    }

    /// Open folder `dir`, whose `*.dcm` files a caller has already listed
    /// ([`series::dcm_files`]), so the folder is not listed again.
    pub fn open_listed(dir: &Path, files: Vec<PathBuf>) -> Result<Self> {
        let probes = series::probe_files(dir, files)?;
        let pyramid = Pyramid::from_probes(probes)?;
        Scan::from_pyramid(dir, pyramid)
    }

    /// One instance's series, gathered from the folder it sits in.
    fn open_file(file: &Path) -> Result<Self> {
        let own = series::probe_file(file)?;
        let dir = match file.parent() {
            Some(d) if !d.as_os_str().is_empty() => d,
            _ => Path::new("."),
        };
        let mut probes: Vec<_> = series::probe_dir(dir)?
            .into_iter()
            .filter(|p| {
                own.series_instance_uid.is_empty()
                    || p.series_instance_uid == own.series_instance_uid
            })
            .collect();
        // A file whose name the folder walk skips still opens.
        if !probes.iter().any(|p| p.sop_instance_uid == own.sop_instance_uid) {
            probes.push(own);
        }
        let pyramid = Pyramid::from_probes(probes)?;
        Scan::from_pyramid(dir, pyramid)
    }

    fn from_pyramid(path: &Path, pyramid: Pyramid) -> Result<Self> {
        // Taken before the levels are consumed. The base level's optical
        // paths, across however many instances hold them, are the slide's
        // channels.
        let path_labels = pyramid
            .levels
            .first()
            .map(|l| l.optical_path_labels.clone())
            .unwrap_or_default();
        // One cache for the slide, so its decoded frames stay within one budget
        // however many levels are read. Each level keys its frames by its own
        // slot in it.
        let frame_cache = Arc::new(SlideCache {
            frames: TileCache::new(DEFAULT_FRAME_CACHE_BYTES),
            budget: Mutex::new(Budget::Walks),
            caller_set: std::sync::atomic::AtomicBool::new(false),
        });
        let mut slide = annotations::Slide { folder: path.to_path_buf(), base: PathBuf::new(), instances: Vec::new() };
        if let Some(base) = pyramid.levels.first() {
            slide.base = base.probe().path.clone();
        }
        for level in &pyramid.levels {
            slide.instances.extend(level.parts.iter().map(|part| Instance::new(part, 0, level.info.downsample)));
        }
        let mut slot = 0u32;
        let mut next_slot = || {
            slot += 1;
            (Arc::clone(&frame_cache), slot - 1)
        };
        let mut levels: Vec<Arc<DicomLevel>> = Vec::with_capacity(pyramid.levels.len());
        for lvl in pyramid.levels {
            levels.push(Arc::new(DicomLevel::from_pyramid_level(lvl, next_slot())?));
        }
        if levels.is_empty() {
            return Err(Error::InvalidFormat(
                "DICOM: no VL Whole Slide Microscopy VOLUME levels".into(),
            ));
        }

        let top = &levels[0];
        let main_desc = ImageDesc {
            role: ImageRole::Pyramid,
            name: None,
            base_dimensions: (top.info.width, top.info.height),
            level_count: levels.len(),
            sample_type: top.info.sample_type,
            channel_storage: top.info.channel_storage,
            photometric: top.info.photometric,
            axes: top.info.axes,
        };

        let channels = channel_descs(&path_labels, &main_desc);

        let mut image_descs: Vec<ImageDesc> = Vec::with_capacity(1);
        image_descs.push(main_desc.clone());

        let mut associated: Vec<AssociatedPyramid> = Vec::new();
        for (role, name, probe) in [
            (ImageRole::Label, "label", pyramid.label.as_ref()),
            (ImageRole::Macro, "macro", pyramid.overview.as_ref()),
            (ImageRole::Thumbnail, "thumbnail", pyramid.thumbnail.as_ref()),
        ] {
            if let Some(probe) = probe {
                let level = Arc::new(DicomLevel::from_associated(
                    probe.clone(),
                    name.to_string(),
                    next_slot(),
                )?);
                let desc = ImageDesc {
                    role,
                    name: Some(name.to_string()),
                    base_dimensions: (level.info.width, level.info.height),
                    level_count: 1,
                    sample_type: level.info.sample_type,
                    channel_storage: level.info.channel_storage,
                    photometric: level.info.photometric,
                    axes: level.info.axes,
                };
                image_descs.push(desc.clone());
                associated.push(AssociatedPyramid { desc, level });
                slide.instances.push(Instance::new(probe, associated.len(), 1.0));
            }
        }

        let mut properties = Metadata::new();
        properties.insert(petunia_core::metadata::VENDOR, "dicom");
        properties.insert("dicom.path", path.display().to_string());
        if let Some(first) = levels.first() {
            properties.insert(
                "dicom.transfer_syntax",
                first.transfer_syntax.clone(),
            );
            properties.insert(
                "dicom.photometric",
                first.photometric.clone(),
            );
            // `levels` is sorted largest-first by `Pyramid::from_probes`, and it
            // holds only VOLUME instances -- so this is the base pyramid level,
            // which is the only instance whose spacing describes the slide. The
            // LABEL / OVERVIEW SOPs are not in this list precisely because
            // their spacing (~100 um/px) would be catastrophic here.
            if let Some((mpp_x, mpp_y)) = first.mpp {
                properties.insert(petunia_core::metadata::MPP_X, mpp_x.to_string());
                properties.insert(petunia_core::metadata::MPP_Y, mpp_y.to_string());
            }
            if let Some(power) = first.objective_power {
                properties.insert(
                    petunia_core::metadata::OBJECTIVE_POWER,
                    power.to_string(),
                );
            }
            if let Some(z) = first.mpp_z {
                properties.insert(petunia_core::metadata::MPP_Z, z.to_string());
            }
            // Kept under a vendor key, not `mpp_z`: the depth a plane images is
            // not the distance between planes.
            if let Some(t) = first.slice_thickness {
                properties.insert("dicom.slice_thickness_um", t.to_string());
            }
            // Only ever present when the base level holds frames its
            // declared geometry cannot name; see `DicomLevel::open`.
            if first.unaddressed_frames > 0 {
                properties.insert(
                    "dicom.unaddressed_frames",
                    first.unaddressed_frames.to_string(),
                );
            }
        }

        // The ICC profile lives on the SOP dataset (typically the
        // same across levels); surface the base level's copy.
        let icc = levels.first().and_then(|l| l.icc.clone());

        Ok(Self {
            main: MainPyramid { desc: main_desc, levels, icc, channels },
            associated,
            properties,
            frame_cache,
            slide: Arc::new(slide),
        })
    }

    /// Borrow the i-th DICOM pyramid level (concrete-type accessor).
    pub fn dicom_level(&self, idx: usize) -> Option<&DicomLevel> {
        self.main.levels.get(idx).map(Arc::as_ref)
    }
}

impl Scan {
    /// This parse, as the user-facing [`petunia_core::Scan`].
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
            channels: self.main.channels.clone(),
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
        let slide = Arc::clone(&self.slide);
        petunia_core::Scan::from_parts(images, self.properties.clone(), 0).with_annotations(move || annotations::read(&slide))
    }
}

/// One pyramid level (or associated image) of a DICOM WSI.
///
/// Default decoded-frame cache budget for a whole slide, which its levels and
/// associated images share, matching the conventional 32 MiB tile cache used
/// by mature slide readers. Large enough for the frames a viewer's reads
/// revisit, small enough to sit comfortably under a viewer's own output cache,
/// and the most a slide's decoded frames hold however many of its levels are
/// read, but for a walk ([`WALK_FRAME_CACHE_BYTES`]).
const DEFAULT_FRAME_CACHE_BYTES: usize = 32 * 1024 * 1024;

/// The most a walk in tiles shorter than the frames grows the frame cache to,
/// so it holds a row of them ([`DicomLevel::fit_a_row_of_frames`]). That is a
/// row of 98 RGB frames of 1024 x 1024 pixels, a level 100,000 pixels wide.
const WALK_FRAME_CACHE_BYTES: usize = 256 * 1024 * 1024;

/// Physical pixel size of one instance, as `(mpp_x, mpp_y)` micrometers.
///
/// In WSI DICOM `PixelSpacing` is absent from the top level of the dataset. It
/// lives at
///
/// ```text
/// SharedFunctionalGroupsSequence (5200,9229)
///   -> PixelMeasuresSequence     (0028,9110)
///        -> PixelSpacing         (0028,0030)
/// ```
///
/// so reading `(0028,0030)` directly, which is right for ordinary radiology
/// DICOM, finds nothing on a slide.
///
/// Two things fail silently if got wrong. `PixelSpacing` is row spacing then
/// column spacing, so `(y, x)` rather than `(x, y)`, and the two axes differ by
/// well under a percent on real scanners, so a swap yields a plausible wrong
/// number no test would catch. And the values are millimetres, a factor of a
/// thousand from micrometres.
///
/// Falls back to `ImagedVolumeWidth` divided by `TotalPixelMatrixColumns` when
/// the functional groups are absent, which happens on some instances.
fn pixel_spacing_um(ds: &parser::Dataset, total_cols: u32) -> Option<(f64, f64)> {
    let nested = pixel_measures(ds)
        .and_then(|pm| pm.get(&TAG_PIXEL_SPACING))
        .and_then(|e| e.as_string_list());

    if let Some(v) = nested
        && v.len() >= 2
        && let (Ok(row_mm), Ok(col_mm)) =
            (v[0].trim().parse::<f64>(), v[1].trim().parse::<f64>())
        && row_mm > 0.0
        && col_mm > 0.0
    {
        // (row, column) -> (y, x). Returned as (x, y).
        return Some((col_mm * 1000.0, row_mm * 1000.0));
    }

    // Fallback: physical slide extent over the pixel-matrix width.
    let width_mm = ds
        .get(&TAG_IMAGED_VOLUME_WIDTH)
        .and_then(|e| e.as_bytes())
        .filter(|b| b.len() >= 4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64)?;
    if width_mm <= 0.0 || total_cols == 0 {
        return None;
    }
    let mpp = width_mm * 1000.0 / total_cols as f64;
    Some((mpp, mpp))
}

/// One millimeter-valued attribute from the `PixelMeasures` item, in
/// micrometers.
fn pixel_measure_um(ds: &parser::Dataset, tag: u32) -> Option<f64> {
    let mm = pixel_measures(ds)?
        .get(&tag)?
        .as_string()?
        .trim()
        .parse::<f64>()
        .ok()?;
    (mm.is_finite() && mm > 0.0).then_some(mm * 1000.0)
}

/// Spacing between focal planes, in micrometers, from
/// `SpacingBetweenSlices (0018,0088)`.
///
/// `SliceThickness (0018,0050)` is a different quantity and the easy mistake to
/// make. Thickness is the depth of tissue each plane images, and spacing is the
/// distance between consecutive planes. They coincide only when the planes
/// exactly abut, and they diverge the moment a stack is gapped or overlapped,
/// silently, since both are plausible sub-micron numbers.
///
/// The reference fixture makes the distinction visible. `SpacingBetweenSlices`
/// appears only on the VOLUME instances, where a plane spacing is meaningful,
/// while `SliceThickness` is copied onto every instance including the LABEL
/// image, which is a photograph of a barcode and has no slice thickness.
/// Thickness is surfaced separately as `dicom.slice_thickness_um`.
fn spacing_between_slices_um(ds: &parser::Dataset) -> Option<f64> {
    pixel_measure_um(ds, TAG_SPACING_BETWEEN_SLICES)
}

/// `SliceThickness (0018,0050)` in micrometers, the depth of tissue a single
/// plane images.
///
/// Real and useful, though not a plane spacing. See
/// [`spacing_between_slices_um`].
fn slice_thickness_um(ds: &parser::Dataset) -> Option<f64> {
    pixel_measure_um(ds, TAG_SLICE_THICKNESS)
}

/// The `PixelMeasures` item of the shared functional groups, the one place a
/// WSI DICOM keeps its physical geometry.
///
/// See [`pixel_spacing_um`] for why it is not at the top level.
fn pixel_measures(ds: &parser::Dataset) -> Option<&parser::Dataset> {
    ds.get(&TAG_SHARED_FUNCTIONAL_GROUPS)?
        .as_sequence()?
        .first()?
        .get(&TAG_PIXEL_MEASURES)?
        .as_sequence()?
        .first()
}

/// `ObjectiveLensPower (0048,0112)`, nested inside
/// `OpticalPathSequence (0048,0105)`.
///
/// Frequently absent, since it is optional and missing from every instance of
/// the reference fixture, which is why `Target::Magnification` cannot be relied
/// on for DICOM even with this implemented. `Target::Mpp` can.
fn objective_lens_power(ds: &parser::Dataset) -> Option<f64> {
    ds.get(&TAG_OPTICAL_PATH)
        .and_then(|e| e.as_sequence())
        .and_then(|items| items.first())
        .and_then(|item| item.get(&TAG_OBJECTIVE_LENS_POWER))
        .and_then(|e| e.as_string())
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
}

/// Pull the PALETTE COLOR lookup table from a SOP dataset.
///
/// Returns `None` when any of the six required elements is missing or the
/// tables are malformed, so a palette SOP without a usable LUT falls through to
/// the codec's clear "missing lookup table" error rather than decoding garbage.
fn extract_palette(ds: &parser::Dataset) -> Option<PaletteLut> {
    let bytes = |tag: u32| ds.get(&tag).and_then(|el| el.as_bytes());
    let red = (bytes(TAG_PALETTE_RED_DESC)?, bytes(TAG_PALETTE_RED_DATA)?);
    let green = (bytes(TAG_PALETTE_GREEN_DESC)?, bytes(TAG_PALETTE_GREEN_DATA)?);
    let blue = (bytes(TAG_PALETTE_BLUE_DESC)?, bytes(TAG_PALETTE_BLUE_DATA)?);
    PaletteLut::from_rgb_tables(red, green, blue).ok()
}

pub struct DicomLevel {
    info: LevelInfo,
    /// Where each frame's bytes live, across every instance of a
    /// concatenation and every fragment of a frame.
    frames: FrameTable,
    /// The frame index for a given `(col, row, z, optical path)` tile.
    grid: FrameGrid,
    /// Channels one decoded *frame* carries.
    ///
    /// Equal to `info.axes.c.size` for interleaved levels, but 1 for a
    /// multi-optical-path level, where the level's channels are spread across
    /// frames rather than packed inside one.
    frame_channels: u32,
    /// Frames present in the instances but outside what the tile grid addresses
    /// - planes the file holds without declaring which axis they belong to.
    ///
    /// Normally 0.
    unaddressed_frames: usize,
    transfer_syntax: String,
    photometric: String,
    samples_per_pixel: u16,
    bits_allocated: u16,
    planar_configuration: u16,
    sample_type: SampleType,
    associated_name: Option<String>,
    /// Raw embedded ICC profile from this SOP's dataset
    /// (tag `(0028,2000)`), if present.
    icc: Option<Vec<u8>>,
    /// PALETTE COLOR lookup table, resolved to 8-bit RGB.
    ///
    /// Populated only when this SOP's photometric interpretation is `PALETTE
    /// COLOR`.
    palette: Option<PaletteLut>,
    /// This instance's physical pixel size as `(mpp_x, mpp_y)` micrometers.
    ///
    /// Per-*instance* rather than per-file. The LABEL and OVERVIEW SOPs in a
    /// WSI folder carry their own spacing, around 100 um/px on the reference
    /// fixture against 0.12 um/px for the base VOLUME, so lifting the wrong
    /// instance's value into the container yields a plausible-looking number
    /// wrong by three orders of magnitude. Only the base VOLUME level's copy is
    /// surfaced.
    mpp: Option<(f64, f64)>,
    /// This instance's `ObjectiveLensPower`.
    ///
    /// Usually absent.
    objective_power: Option<f64>,
    /// Focal-plane spacing (`SpacingBetweenSlices`) in micrometers, if present.
    mpp_z: Option<f64>,
    /// Depth of tissue this plane images (`SliceThickness`), in micrometers.
    ///
    /// A different quantity from `mpp_z`; see `spacing_between_slices_um`.
    slice_thickness: Option<f64>,
    #[allow(dead_code)]
    source_path: PathBuf,
    /// The slide's decoded-frame cache, shared with its other levels, and
    /// this level's slot in it.
    frame_cache: Arc<SlideCache>,
    cache_slot: u32,
    /// This level's number among the levels opened in the process, which
    /// names it in a thread's record of its last reads ([`LAST_READS`]).
    id: u64,
}

/// The number the next level opened takes.
static NEXT_LEVEL_ID: AtomicU64 = AtomicU64::new(0);

/// How many levels a thread remembers its last read of.
const REMEMBERED: usize = 4;

/// What a thread remembers of a read. That is the level's number, the rect,
/// and whether the read continued the one before it.
type LastRead = (u64, LevelRect, bool);

thread_local! {
    /// This thread's last read of each of the levels it read most recently,
    /// newest first.
    static LAST_READS: Cell<[Option<LastRead>; REMEMBERED]> = const { Cell::new([None; REMEMBERED]) };
}

/// Record `rect` as this thread's last read of level `id`, and say whether it
/// continues the thread's last read of that level ([`continues`]). The same
/// rect again is the same read, which core asks for one plane at a time, so
/// it gets the answer the first plane got.
fn follows_last_read(id: u64, rect: LevelRect) -> bool {
    LAST_READS.with(|cell| {
        let mut reads = cell.get();
        let at = reads.iter().position(|r| r.is_some_and(|(level, ..)| level == id));
        let follows = match at.and_then(|i| reads[i]) {
            Some((_, prev, follows)) if prev == rect => follows,
            Some((_, prev, _)) => continues(prev, rect),
            None => false,
        };
        reads.copy_within(0..at.unwrap_or(REMEMBERED - 1), 1);
        reads[0] = Some((id, rect, follows));
        cell.set(reads);
        follows
    })
}

/// Whether `next`, the read after `prev`, continues it. It does when it
/// overlaps or touches it, as the next tile along a row or down a column of a
/// walk does, and when it starts on the line where `prev` ended, as the first
/// tile of a walk's next row or column does.
fn continues(prev: LevelRect, next: LevelRect) -> bool {
    let touches = next.x0 <= prev.x1 && prev.x0 <= next.x1 && next.y0 <= prev.y1 && prev.y0 <= next.y1;
    touches || next.x0 == prev.x1 || next.y0 == prev.y1
}

/// A slide's frame cache and the slot one of its levels keys frames under.
type FrameCache = (Arc<SlideCache>, u32);

impl DicomLevel {
    fn from_pyramid_level(lvl: PyramidLevel, cache: FrameCache) -> Result<Self> {
        DicomLevel::open(
            lvl.parts,
            lvl.info,
            lvl.organization,
            lvl.optical_paths,
            None,
            cache,
        )
    }

    fn from_associated(probe: SopProbe, name: String, cache: FrameCache) -> Result<Self> {
        let sample_type = sample_type_for(&probe)?;
        let channels = probe.samples_per_pixel as u32;
        let (frame_channels, out_sample_type, _) =
            decoded_layout(&probe, channels, sample_type);
        // Associated images are single-frame photographs of the slide,
        // so they carry neither a focal stack nor multiple optical
        // paths whatever the instance declares.
        let (axes, channel_storage, photometric) = level_axes(frame_channels, 1, 1)?;
        let info = LevelInfo {
            width: probe.columns,
            height: probe.rows,
            tile_width: probe.columns,
            tile_height: probe.rows,
            downsample: 1.0,
            sample_type: out_sample_type,
            channel_storage,
            photometric,
            axes,
        };
        DicomLevel::open(vec![probe], info, FrameOrganization::TiledFull, 1, Some(name), cache)
    }

    /// Open one image, covering every SOP instance it spans, its frame table
    /// and its tile-to-frame grid.
    ///
    /// `parts` is the concatenation, or the instances holding the image's
    /// optical paths, ordered by frame offset, and is a single instance for
    /// all but the split images. Metadata comes from `parts[0]`, since every
    /// such part repeats the image-level attributes. `optical_paths` counts
    /// the paths across every part.
    fn open(
        mut parts: Vec<SopProbe>,
        mut info: LevelInfo,
        organization: FrameOrganization,
        optical_paths: u32,
        associated_name: Option<String>,
        (frame_cache, cache_slot): FrameCache,
    ) -> Result<Self> {
        // Each instance's file and head, as its probe read them where it did.
        let mut sources: Vec<Arc<dyn Source>> = Vec::with_capacity(parts.len());
        let mut heads = Vec::with_capacity(parts.len());
        for part in &mut parts {
            let head = match part.head.take() {
                Some(Head(head)) => head,
                None => {
                    let source = open_file(&part.path).map_err(|e| {
                        Error::InvalidFormat(format!(
                            "DICOM: cannot open SOP {}: {e}",
                            part.path.display()
                        ))
                    })?;
                    let file = parser::parse_source_keeping(source.as_ref(), HEAD_SEQUENCES)?;
                    Arc::new((source, file))
                }
            };
            sources.push(Arc::clone(&head.0));
            heads.push(head);
        }
        let files: Vec<&parser::DicomFile<'static>> = heads.iter().map(|h| &h.1).collect();
        let probe = parts
            .first()
            .cloned()
            .ok_or_else(|| Error::InvalidFormat("DICOM: image with no SOP instances".into()))?;
        let dicom = files[0];
        let sample_type = sample_type_for(&probe)?;

        // Raw ICC colour profile (VR OB): copy the value bytes
        // verbatim -- it is the `.icc` profile, not to be trimmed
        // or numerically decoded.
        let icc = dicom
            .dataset
            .get(&TAG_ICC_PROFILE)
            .and_then(|el| el.as_bytes())
            .map(|b| b.to_vec());

        // PALETTE COLOR indices are expanded to RGB at decode time, so the LUT
        // has to be pulled here while this SOP's dataset is in hand -- same as
        // the ICC blob. Only meaningful for palette SOPs.
        let palette = if codec::is_palette_color(&probe.photometric_interpretation) {
            extract_palette(&dicom.dataset)
        } else {
            None
        };

        // Physical resolution is per-instance, so it has to be pulled here,
        // while we hold this SOP's dataset -- the same reason `icc` is.
        let mpp = pixel_spacing_um(&dicom.dataset, probe.total_pixel_matrix_columns);
        let objective_power = objective_lens_power(&dicom.dataset);
        let mpp_z = spacing_between_slices_um(&dicom.dataset);
        let slice_thickness = slice_thickness_um(&dicom.dataset);

        let cols = info.width.div_ceil(info.tile_width.max(1));
        let rows = info.height.div_ceil(info.tile_height.max(1));
        // An associated image is one photograph of the slide: a single
        // frame, whatever the instance declares. It matters that this is
        // forced rather than read, because `OpticalPathSequence` is an
        // image-level attribute copied onto *every* instance in the folder
        // - so on a fluorescence slide the LABEL would otherwise claim as
        // many optical paths as the pyramid, and be refused at open for
        // holding one frame where its grid wanted several.
        let (declared_focal, declared_paths) = if associated_name.is_some() {
            (1, 1)
        } else {
            (probe.focal_planes, optical_paths)
        };
        let grid = match organization {
            FrameOrganization::TiledFull => {
                FrameGrid::tiled_full(cols, rows, declared_focal, declared_paths)
            }
            FrameOrganization::TiledSparse => {
                // Each part's per-frame groups index into its own frames,
                // so they are offset into the combined sequence before the
                // walk - otherwise every part would claim frame 0.
                let datasets: Vec<(&parser::Dataset, usize)> = files
                    .iter()
                    .zip(&parts)
                    .map(|(f, p)| (&f.dataset, p.concatenation_frame_offset as usize))
                    .collect();
                let index = build_sparse_index(&datasets, probe.columns, probe.rows)?;
                FrameGrid::tiled_sparse(cols, rows, index)
            }
            FrameOrganization::Other => {
                return Err(Error::UnsupportedFormat(format!(
                    "DICOM: DimensionOrganizationType {:?} on {} is neither \
                     TILED_FULL nor TILED_SPARSE; the frame order is undefined",
                    probe.dimension_organization_type,
                    probe.path.display()
                )));
            }
        };

        // A frame decodes to the SOP's own samples per pixel (or to RGB
        // for PALETTE COLOR); the level's channel count can be larger,
        // when optical paths contribute a channel each.
        let (frame_channels, _, _) =
            decoded_layout(&probe, probe.samples_per_pixel as u32, sample_type);
        // The grid was built from declared attributes for TILED_FULL and
        // derived from the frames themselves for TILED_SPARSE, so the
        // axes are settled only now.
        let (axes, channel_storage, photometric) =
            level_axes(frame_channels, grid.focal_planes(), grid.optical_paths())?;
        info.axes = axes;
        info.channel_storage = channel_storage;
        info.photometric = photometric;

        let bpp = sample_type.bytes() * probe.samples_per_pixel as usize;
        let frame_size = (probe.rows as usize)
            .checked_mul(probe.columns as usize)
            .and_then(|p| p.checked_mul(bpp))
            .ok_or_else(|| {
                Error::InvalidFormat(format!(
                    "DICOM: frame_size overflow for {}",
                    probe.path.display()
                ))
            })?;
        let mut specs = Vec::with_capacity(parts.len());
        for ((part, source), file) in parts.iter().zip(&sources).zip(&files) {
            let pixel_data = file
                .dataset
                .get(&TAG_PIXEL_DATA)
                .map(|el| &el.data)
                .ok_or_else(|| {
                    Error::UnsupportedFormat(format!(
                        "DICOM: SOP {} has no PixelData element",
                        part.path.display()
                    ))
                })?;
            specs.push(PartSpec {
                source: source.clone(),
                path: Some(part.path.clone()),
                pixel_data,
                first_frame: part.concatenation_frame_offset as usize,
                n_frames: part.number_of_frames.max(1) as usize,
                frame_size,
            });
        }
        let frames = FrameTable::build(specs)?;

        // The grid addresses `cols * rows * focal * paths` frames; the
        // instances supply a count of their own. Too few and a read
        // would run off the end of the sequence, so that is refused
        // here rather than at the first tile that happens to fall in
        // the missing part.
        let mut unaddressed_frames = 0;
        if let Some(addressed) = grid.addressed_frames() {
            if addressed > frames.total_frames() {
                return Err(Error::InvalidFormat(format!(
                    "DICOM: {} declares {} frames but its {}x{} tile grid over {} \
                     focal plane(s) and {} optical path(s) addresses {addressed}",
                    probe.path.display(),
                    frames.total_frames(),
                    cols,
                    rows,
                    grid.focal_planes(),
                    grid.optical_paths(),
                )));
            }
            // The other direction is not an error: the surplus frames are
            // planes the instance holds but does not declare, and there is
            // no way to tell a focal plane from an optical path without a
            // declaration. Reading them would mean guessing which axis they
            // belong to, so they stay unread - but the count is surfaced,
            // because "some of this file was never read" is exactly the
            // kind of thing that should not be silent.
            unaddressed_frames = frames.total_frames() - addressed;
        }

        Ok(Self {
            info,
            frames,
            grid,
            frame_channels,
            transfer_syntax: probe.transfer_syntax.clone(),
            photometric: probe.photometric_interpretation.clone(),
            samples_per_pixel: probe.samples_per_pixel,
            bits_allocated: probe.bits_allocated,
            planar_configuration: probe.planar_configuration,
            sample_type,
            unaddressed_frames,
            associated_name,
            icc,
            palette,
            mpp,
            objective_power,
            mpp_z,
            slice_thickness,
            source_path: probe.path.clone(),
            frame_cache,
            cache_slot,
            id: NEXT_LEVEL_ID.fetch_add(1, Ordering::Relaxed),
        })
    }

    fn hints(&self) -> CodecHints<'_> {
        CodecHints {
            transfer_syntax: &self.transfer_syntax,
            photometric: &self.photometric,
            samples_per_pixel: self.samples_per_pixel,
            bits_allocated: self.bits_allocated,
            planar_configuration: self.planar_configuration,
            sample_type: self.sample_type,
            palette: self.palette.as_ref(),
        }
    }

    fn tile_dims(&self) -> TileDims {
        TileDims {
            width: self.info.tile_width,
            height: self.info.tile_height,
        }
    }

    /// True when this level's channels are optical paths stored in
    /// separate frames rather than samples packed inside one.
    fn planar_channels(&self) -> bool {
        self.info.channel_storage == ChannelStorage::Planar
    }

    /// The role name of an associated image level, being label, macro or
    /// thumbnail, or `None` for a pyramid level.
    pub fn associated_name(&self) -> Option<&str> {
        self.associated_name.as_deref()
    }

    /// Decode the tile at `(col, row)` of focal plane `z` and optical path
    /// `path`, sharing the result through the frame cache.
    ///
    /// Region reads crop directly from the returned `Arc` without copying, so a
    /// walk that revisits a frame (a sub-frame tile step) pays one decode.
    /// The tile at `(col, row)` of focal plane `z` and optical path `path`, one
    /// whole frame. For a read of the `whole` frame it is decoded for this read
    /// alone, unless the cache already holds it. A read of only its top-left
    /// `part` goes through the cache, since the cache is for frames read in
    /// parts, and copies the part out of the cached frame. A read that starts
    /// at a frame's corner and stops inside it, as a walk in tiles smaller than
    /// the frames makes, is the second kind.
    fn decode_tile_inner(&self, col: u32, row: u32, z: u32, path: u32, whole: bool, part: (u32, u32)) -> Result<Array> {
        let cols = self.info.width.div_ceil(self.info.tile_width);
        let rows = self.info.height.div_ceil(self.info.tile_height);
        if col >= cols {
            return Err(Error::OutOfBounds { axis: "col", index: col, bound: cols });
        }
        if row >= rows {
            return Err(Error::OutOfBounds { axis: "row", index: row, bound: rows });
        }
        match self.grid.frame_index(col, row, z, path) {
            Some(frame_idx) if !whole => self.decode_frame_cached(frame_idx)?.crop(0, 0, part.0, part.1),
            Some(frame_idx) => match self.frame_cache.frames.get(&self.frame_key(frame_idx)) {
                Some(frame) => Ok((*frame).clone()),
                None => codec::decode_frame(&self.frames.bytes(frame_idx)?, self.tile_dims(), &self.hints()),
            },
            // An absent sparse tile is a blank, not a decode.
            None => Ok(Array::new(
                [1, 1, self.info.tile_height, self.info.tile_width, self.frame_channels],
                petunia_core::ChannelStorage::Interleaved,
                self.info.sample_type,
            )),
        }
    }

    /// The frame cache's key for frame `frame_idx`.
    ///
    /// One `DicomLevel` owns one cache and the frame index is unique within
    /// the level, since it already folds in the focal plane and the optical
    /// path. So it alone distinguishes entries, and the image, level and plane
    /// fields of the key are constant.
    fn frame_key(&self, frame_idx: usize) -> TileKey {
        TileKey::new(0, self.cache_slot, Plane::ZERO, (0, self.frame_channels), frame_idx as u64)
    }

    fn decode_frame_cached(&self, frame_idx: usize) -> Result<Arc<Array>> {
        // The decode runs outside the cache's locks, and threads that miss on
        // the same frame meanwhile wait for it rather than decoding it again.
        // The decode reuses the buffer of a frame the cache evicted, which
        // a walk does once for each frame it decodes.
        let key = self.frame_key(frame_idx);
        let cache = &self.frame_cache.frames;
        cache.get_or_insert_with(key, || {
            let dims = self.tile_dims();
            let len = dims.width as usize * dims.height as usize * self.frame_channels as usize * self.info.sample_type.bytes();
            let hints = self.hints();
            self.frames.with_bytes(frame_idx, |frame| {
                codec::decode_frame_reusing(frame, dims, &hints, cache.buffer(len))
            })
        })
    }

    /// Stitch one `(z, path)` plane's region out of its frames.
    ///
    /// The result is interleaved HWC with `frame_channels` channels. The
    /// level's channel selection happens above this, since with several optical
    /// paths the channels live in different frames. `keep_parts` is the read's
    /// [`DicomLevel::keeps_parts`].
    fn decode_region_inner(&self, z: u32, path: u32, rect: LevelRect, keep_parts: bool) -> Result<Array> {
        let LevelRect { x0, y0, x1, y1 } = rect;
        self.info.check_region((y0, y1), (x0, x1))?;
        let out_h = y1 - y0;
        let out_w = x1 - x0;
        let bpp = self.info.sample_type.bytes() * self.frame_channels as usize;
        if out_w == 0 || out_h == 0 {
            return Ok(Array::new(
                [1, 1, out_h, out_w, self.frame_channels],
                ChannelStorage::Interleaved,
                self.info.sample_type,
            ));
        }
        let jobs = self.plane_jobs(z, path, rect, 0);
        let mut out = petunia_core::array::zeroed_for(out_w as usize * out_h as usize * bpp, jobs.len());
        self.stitch(Canvas::new(&mut out, out_w, out_h, bpp)?, &jobs, bpp, keep_parts)?;
        Array::from_raw(
            out,
            [1, 1, out_h, out_w, self.frame_channels],
            ChannelStorage::Interleaved,
            self.info.sample_type,
        )
    }

    /// One job per frame of the `(z, path)` plane that `rect` covers, pasting
    /// into a canvas whose rows for this plane start at `top`.
    ///
    /// An absent sparse frame gets no job, so its cells keep the canvas's
    /// zeros.
    fn plane_jobs(&self, z: u32, path: u32, rect: LevelRect, top: u32) -> Vec<Job<usize>> {
        schedule::grid_jobs(rect, (self.info.tile_width, self.info.tile_height))
            .filter_map(|job| {
                let frame = self.grid.frame_index(job.unit.0, job.unit.1, z, path)?;
                Some(job.map(|_| frame).lowered(top))
            })
            .collect()
    }

    /// Whether a read of `rect` keeps the frames it covers in part, for the
    /// reads after it that want the rest of them. It does when it is one tile
    /// of a walk ([`petunia_core::tiles::in_walk`]), when it continues this
    /// thread's last read of the level, as each tile of a walk written as a
    /// loop of reads does ([`continues`]), and when it is narrower or shorter
    /// than a frame, as the reads of a viewer in tiles smaller than the frames
    /// are. A read made on its own at least a frame wide and tall takes only
    /// the edges of the frames around it, and keeping them cost a whole
    /// frame's decode and buffer for each.
    ///
    /// It records `rect` as the thread's last read of the level, so a read
    /// asks once, however many planes it stitches. A walk's read that ends
    /// inside a row of frames also makes room for the row
    /// ([`DicomLevel::fit_a_row_of_frames`]).
    fn keeps_parts(&self, rect: LevelRect) -> bool {
        let walk = follows_last_read(self.id, rect) || petunia_core::tiles::in_walk();
        if walk && !rect.y1.is_multiple_of(self.info.tile_height) && rect.y1 < self.info.height {
            self.fit_a_row_of_frames();
        }
        walk || rect.width() < self.info.tile_width || rect.height() < self.info.tile_height
    }

    /// Grow the frame cache, unless its caller set its budget, to hold a row
    /// of this level's frames and one more, when that is at most
    /// [`WALK_FRAME_CACHE_BYTES`].
    ///
    /// A walk whose tiles end inside a row of frames comes back to that row
    /// with its next row of tiles, after reading every other frame of the row.
    /// With less room each frame is evicted before then and decoded again, as
    /// an LRU cache fares worst on a cycle longer than it holds. A row too wide
    /// for the cap leaves the cache as it is, since a partial row would hold
    /// frames that are gone again by the time they are needed.
    fn fit_a_row_of_frames(&self) {
        let frame = self.info.tile_width as usize
            * self.info.tile_height as usize
            * self.frame_channels as usize
            * self.info.sample_type.bytes();
        let frames = self.info.width.div_ceil(self.info.tile_width.max(1)) as usize * self.grid.optical_paths() as usize + 1;
        let need = frames.saturating_mul(frame);
        let cache = &self.frame_cache.frames;
        if need > WALK_FRAME_CACHE_BYTES
            || need <= cache.budget_bytes()
            || self.frame_cache.caller_set.load(std::sync::atomic::Ordering::Acquire)
        {
            return;
        }
        let budget = self.frame_cache.budget.lock().unwrap_or_else(PoisonError::into_inner);
        if *budget == Budget::Walks && need <= WALK_FRAME_CACHE_BYTES && need > cache.budget_bytes() {
            cache.set_budget_bytes(need);
        }
    }

    /// Decode the frames `jobs` name and paste each into `canvas`, keeping the
    /// frames read in part in the frame cache when `keep_parts` says so
    /// ([`DicomLevel::keeps_parts`]). The frames fill disjoint cells, so they
    /// decode concurrently and paste as they finish.
    fn stitch(&self, canvas: Canvas, jobs: &[Job<usize>], bpp: usize, keep_parts: bool) -> Result<()> {
        let hints = self.hints();
        let into = codec::decodes_into(&hints, bpp);
        let whole = LevelRect::new(0, 0, self.info.tile_width, self.info.tile_height);
        self.frames.place(jobs.iter().map(|job| job.unit))?;
        schedule::run_into(canvas, jobs, |job, dst| {
            // A frame read whole and not already cached is decoded for this
            // read alone, a JPEG one straight into the region. A frame read in
            // part goes through the cache when the read keeps parts, and
            // otherwise is decoded for this read alone too, a JPEG one only as
            // far as the part reaches.
            let frame = if job.src == whole || (into && !keep_parts) {
                match self.frame_cache.frames.get(&self.frame_key(job.unit)) {
                    Some(frame) => frame,
                    None => {
                        if into {
                            return self.frames.with_bytes(job.unit, |bytes| {
                                codec::decode_jpeg_into(bytes, self.tile_dims(), &hints, job.src, dst)
                            });
                        }
                        self.frames.with_bytes(job.unit, |bytes| {
                            Ok(Arc::new(codec::decode_frame(bytes, self.tile_dims(), &hints)?))
                        })?
                    }
                }
            } else {
                self.decode_frame_cached(job.unit)?
            };
            // A frame that decodes smaller than its cell fills only the pixels
            // it has.
            let s = job.src;
            let src = LevelRect::new(s.x0, s.y0, s.x1.min(frame.width()), s.y1.min(frame.height()));
            copy_rect(frame.as_slice(), frame.width() as usize * bpp, src, bpp, dst);
            Ok(())
        })
    }
}

/// Native `LevelBackend`.
///
/// `decode` *is* this reader's decode, and it carries no axis checks. Core runs
/// those once against `LevelInfo::axes` above the trait.
impl LevelBackend for DicomLevel {
    fn info(&self) -> &LevelInfo {
        self.level_info()
    }

    fn decode(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
    ) -> petunia_core::Result<petunia_core::Array> {
        let (plane, c) = (sel.plane, sel.c);
        let (y, x) = ((rect.y0, rect.y1), (rect.x0, rect.x1));
        // The spatial range still gets checked here. Core clamps a footprint
        // to the level, but the tile-aligned path below crops an edge tile by
        // the request, so a rect past the end is this reader's own data
        // question, not an axis question.
        self.info.check_region(y, x)?;
        // Several optical paths mean several frames per pixel, so there is no
        // single frame to crop and the answer has to be built from the planar
        // read - which converts once, to whatever was asked for.
        if self.planar_channels() {
            return Ok(self
                .read(c, (plane.z, plane.z + 1), y, x)?
                .to_layout(layout));
        }
        let keep_parts = self.keeps_parts(rect);
        let (tw, th) = (self.info.tile_width, self.info.tile_height);
        let width = x.1 - x.0;
        let height = y.1 - y.0;
        // Tile-aligned fast path: one codec tile, no stitching. The request
        // must lie inside a single tile, and an edge tile is shorter than the
        // nominal size, so compare against what this tile actually spans.
        let tile_w_here = tw.min(self.info.width.saturating_sub(x.0));
        let tile_h_here = th.min(self.info.height.saturating_sub(y.0));
        if tw > 0 && th > 0
            && x.0.is_multiple_of(tw) && y.0.is_multiple_of(th)
            && width <= tile_w_here && height <= tile_h_here
        {
            let whole = width == tile_w_here && height == tile_h_here;
            let tile = self
                .decode_tile_inner(x.0 / tw, y.0 / th, plane.z, 0, whole, (width, height))
                .map_err(error_into_core)?;
            let tile = if tile.width() == width && tile.height() == height {
                tile
            } else {
                tile.crop(0, 0, width, height)?
            };
            return Ok(tile.select_channels(c.0, c.1)?.to_layout(layout));
        }
        let img = self
            .decode_region_inner(plane.z, 0, rect, keep_parts)
            .map_err(error_into_core)?;
        Ok(img.select_channels(c.0, c.1)?.to_layout(layout))
    }

    fn decode_into(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
        out: &mut [u8],
    ) -> petunia_core::Result<()> {
        let (plane, c) = (sel.plane, sel.c);
        self.info.check_region((rect.y0, rect.y1), (rect.x0, rect.x1))?;
        let (w, h) = (rect.width(), rect.height());
        if self.planar_channels() {
            // One optical path per channel, stacked as planes. With one
            // channel the two layouts coincide.
            if c.1 - c.0 == 1 || layout == ChannelStorage::Planar {
                let n_c = c.1 - c.0;
                let rows = n_c.checked_mul(h).ok_or_else(|| petunia_core::Error::InvalidOperation {
                    operation: "read",
                    reason: format!("{n_c} planes of {h} rows overflow u32"),
                })?;
                let mut jobs = Vec::new();
                for (ci, path) in (c.0..c.1).enumerate() {
                    jobs.extend(self.plane_jobs(plane.z, path, rect, ci as u32 * h));
                }
                let bpp = self.info.sample_type.bytes();
                blank_gaps(out, &jobs, w as u64 * rows as u64);
                return self.stitch(Canvas::new(out, w, rows, bpp)?, &jobs, bpp, self.keeps_parts(rect)).map_err(error_into_core);
            }
        } else if c == (0, self.frame_channels) && (layout == ChannelStorage::Interleaved || self.frame_channels == 1) {
            // Every sample of a frame, side by side, is what the stitch lays
            // down.
            let bpp = self.info.sample_type.bytes() * self.frame_channels as usize;
            let jobs = self.plane_jobs(plane.z, 0, rect, 0);
            blank_gaps(out, &jobs, w as u64 * h as u64);
            return self.stitch(Canvas::new(out, w, h, bpp)?, &jobs, bpp, self.keeps_parts(rect)).map_err(error_into_core);
        }
        petunia_core::backend::fill_from(out, self.decode(rect, sel, layout)?.as_slice())
    }

    /// Empties the decoded-frame cache.
    fn release(&self) {
        self.frame_cache.frames.clear();
    }
}

/// Clear `out` when `jobs`, whose destinations never overlap, leave part of
/// its `area` pixels uncovered. A sparse tiling stores no frame for an empty
/// cell, and a caller's buffer holds whatever it held there.
fn blank_gaps(out: &mut [u8], jobs: &[Job<usize>], area: u64) {
    let covered: u64 = jobs.iter().map(|j| j.dst.width() as u64 * j.dst.height() as u64).sum();
    if covered < area {
        out.fill(0);
    }
}

impl DicomLevel {
    pub(crate) fn level_info(&self) -> &LevelInfo {
        &self.info
    }

    /// The planar gather across optical paths.
    ///
    /// There is no `t` argument, because DICOM WSI declares the T axis absent.
    /// The only selection core can hand down pins it, so the result is always
    /// `[1, n_z, h, w, n_c]`.
    pub(crate) fn read(
        &self,
        c: (u32, u32),
        z: (u32, u32),
        y: (u32, u32),
        x: (u32, u32),
    ) -> CoreResult<Array> {
        // Bound the spatial range before sizing the output. `decode_region_
        // inner` checks it too, but only once a buffer for the whole request
        // has been allocated - and an out-of-bounds request can name a region
        // far larger than the level, which should come back as an error and
        // not as an allocation failure.
        self.info.check_region(y, x)?;
        let n_c = (c.1 - c.0) as usize;
        let n_z = (z.1 - z.0) as usize;
        let (w, h) = (x.1 - x.0, y.1 - y.0);
        let plane_bytes = w as usize * h as usize * self.info.sample_type.bytes();
        let mut out = petunia_core::array::zeroed_for(n_c * n_z * plane_bytes, self.info.tiles_under(LevelRect::new(x.0, y.0, x.1, y.1)).saturating_mul(n_c * n_z));
        // A planar `Array` is `[T][C][Z][Y][X]` in memory, so plane (ci, zi)
        // sits at `(ci * n_z + zi) * plane_bytes`.
        if self.planar_channels() {
            // One optical path per channel: each plane has its own frames, and
            // a channel subset reads only that path's frames. The planes stack
            // as rows of one canvas, so every plane's frames share one run.
            let rows = u32::try_from(n_c * n_z).ok().and_then(|p| p.checked_mul(h));
            let rows = rows.ok_or_else(|| petunia_core::Error::InvalidOperation {
                operation: "read",
                reason: format!("{n_c} x {n_z} planes of {h} rows overflow u32"),
            })?;
            let rect = LevelRect::new(x.0, y.0, x.1, y.1);
            let mut jobs = Vec::new();
            for (ci, path) in (c.0..c.1).enumerate() {
                for (zi, zz) in (z.0..z.1).enumerate() {
                    jobs.extend(self.plane_jobs(zz, path, rect, (ci * n_z + zi) as u32 * h));
                }
            }
            let bpp = self.info.sample_type.bytes();
            self.stitch(Canvas::new(&mut out, w, rows, bpp)?, &jobs, bpp, self.keeps_parts(rect))?;
        } else {
            // Interleaved storage: decode each focal plane's HWC region
            // once, then deinterleave the requested channels out of it.
            let rect = LevelRect { x0: x.0, y0: y.0, x1: x.1, y1: y.1 };
            let keep_parts = self.keeps_parts(rect);
            for (zi, zz) in (z.0..z.1).enumerate() {
                let img = self
                    .decode_region_inner(zz, 0, rect, keep_parts)
                    .map_err(error_into_core)?;
                let planar = img
                    .select_channels(c.0, c.1)?
                    .to_layout(ChannelStorage::Planar);
                for ci in 0..n_c {
                    let at = (ci * n_z + zi) * plane_bytes;
                    let from = ci * plane_bytes;
                    out[at..at + plane_bytes]
                        .copy_from_slice(&planar.as_slice()[from..from + plane_bytes]);
                }
            }
        }
        Array::from_raw(
            out,
            [1, n_z as u32, h, w, n_c as u32],
            ChannelStorage::Planar,
            self.info.sample_type,
        )
    }

}

fn error_into_core(e: Error) -> petunia_core::Error {
    e
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reads of a walk over a `w` x `h` level in `tile`-sized tiles placed
    /// `step` apart, row by row, or column by column when `by_column`.
    fn walk(w: u32, h: u32, tile: u32, step: u32, by_column: bool) -> Vec<LevelRect> {
        let at = |x: u32, y: u32| LevelRect::new(x, y, (x + tile).min(w), (y + tile).min(h));
        let (xs, ys) = ((0..w).step_by(step as usize), (0..h).step_by(step as usize));
        if by_column {
            xs.flat_map(|x| ys.clone().map(move |y| at(x, y))).collect()
        } else {
            ys.flat_map(|y| xs.clone().map(move |x| at(x, y))).collect()
        }
    }

    #[test]
    fn each_read_of_a_walk_continues_the_one_before() {
        for by_column in [false, true] {
            for tile in [512, 768, 1000] {
                let reads = walk(4096, 3000, tile, tile, by_column);
                for pair in reads.windows(2) {
                    assert!(continues(pair[0], pair[1]), "{tile} px, by column {by_column}: {pair:?}");
                }
            }
            // Tiles that overlap their neighbours continue along a row or
            // down a column, all but the first tile of the next one.
            let reads = walk(4096, 3000, 768, 512, by_column);
            let breaks = reads.windows(2).filter(|pair| !continues(pair[0], pair[1])).count();
            assert_eq!(breaks, if by_column { 4096 / 512 - 1 } else { 3000usize.div_ceil(512) - 1 });
        }
    }

    #[test]
    fn reads_apart_do_not_continue() {
        let prev = LevelRect::new(1000, 1000, 2000, 2000);
        for next in [LevelRect::new(0, 0, 999, 999), LevelRect::new(2500, 100, 3500, 900), LevelRect::new(10, 2100, 900, 2900)] {
            assert!(!continues(prev, next), "{next:?}");
        }
    }

    #[test]
    fn a_read_follows_only_its_own_levels_last_read_on_its_own_thread() {
        let level = || NEXT_LEVEL_ID.fetch_add(1, Ordering::Relaxed);
        let (a, b) = (level(), level());
        let tile = |col: u32| LevelRect::new(col * 768, 0, col * 768 + 768, 768);
        assert!(!follows_last_read(a, tile(0)), "a first read follows nothing");
        assert!(!follows_last_read(b, tile(1)), "nor does one of another level");
        assert!(follows_last_read(a, tile(1)), "a walk that alternates between levels still continues");
        assert!(follows_last_read(a, tile(1)), "another plane of the same read gets the same answer");
        assert!(!follows_last_read(b, tile(3)), "a read away from the last is not a continuation");
        assert!(!follows_last_read(b, tile(3)), "and its other planes are not either");
        let elsewhere = std::thread::spawn(move || follows_last_read(a, tile(2))).join().unwrap();
        assert!(!elsewhere, "another thread's reads are its own");
        // A level forgotten behind four newer ones starts over.
        let others: Vec<u64> = (0..REMEMBERED).map(|_| level()).collect();
        for id in others {
            follows_last_read(id, tile(0));
        }
        assert!(!follows_last_read(a, tile(2)));
    }
}
