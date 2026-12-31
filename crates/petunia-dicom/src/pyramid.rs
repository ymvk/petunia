// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Pyramid construction for DICOM WSI folders.
//!
//! A WSI series is split across many SOP instances.
//! [`crate::series::probe_dir`] returns one [`SopProbe`] per file, and
//! [`Pyramid`] groups them into a sorted list of volume levels, largest first,
//! each with a derived [`LevelInfo`], plus the associated images surfaced
//! through dedicated accessors.
//!
//! Instances that are pieces of one concatenated image are grouped into a
//! single level here, and so are instances that each hold some of a level's
//! optical paths, so nothing downstream has to know an image arrived in
//! several files. Turning a tile coordinate into a frame index is
//! [`crate::frames`], which also owns the focal-plane and optical-path axes.

use std::collections::HashMap;

use petunia_core::{Axes, AxisExtent, ChannelStorage, LevelInfo, Photometric, SampleType};

use crate::error::{Error, Result};
use crate::series::{SopKind, SopProbe};

/// Frame-organisation flag drawn from
/// `(0020,9311)` `DimensionOrganizationType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameOrganization {
    /// The frame index is computed from the tile coordinate, the focal plane
    /// and the optical path (see `frames::FrameGrid`).
    ///
    /// The implicit default when the tag is absent on a SOP whose frames cover
    /// the whole pixel matrix.
    TiledFull,
    /// Frame coordinates come from `PerFrameFunctionalGroupsSequence`,
    /// walked into an explicit index when the level is opened.
    TiledSparse,
    /// Anything else, meaning the dataset declared an organization this reader
    /// does not know.
    ///
    /// The reader rejects this with `UnsupportedFormat` rather than guessing.
    Other,
}

impl FrameOrganization {
    fn from_str(s: &str) -> Self {
        match s.to_ascii_uppercase().as_str() {
            "" | "TILED_FULL" => FrameOrganization::TiledFull,
            "TILED_SPARSE" => FrameOrganization::TiledSparse,
            _ => FrameOrganization::Other,
        }
    }
}

/// One pyramid level.
///
/// Wraps the underlying [`SopProbe`]s with derived [`LevelInfo`] and tile-grid
/// math.
#[derive(Debug, Clone)]
pub struct PyramidLevel {
    /// Every SOP instance this level's frames live in, ordered by the frame
    /// index each contributes first.
    ///
    /// One entry unless the image is a *concatenation*, meaning one image split
    /// across files, or its optical paths are stored one instance per path.
    /// Either way the reader has to rejoin them, because a single part is only
    /// a slice of the frame sequence and addresses nothing on its own. The
    /// datasets and per-frame byte ranges are re-opened lazily at decode time.
    pub parts: Vec<SopProbe>,
    /// Optical paths across every part, which is the channel count when there
    /// is more than one.
    pub optical_paths: u32,
    /// What each of those optical paths calls itself, in channel order (see
    /// [`SopProbe::optical_path_labels`]).
    pub optical_path_labels: Vec<Option<String>>,
    /// Derived `LevelInfo` keyed off the SOP's pixel-matrix
    /// dimensions, tile dimensions, and pixel layout.
    pub info: LevelInfo,
    /// `TILED_FULL` / `TILED_SPARSE`.
    pub organization: FrameOrganization,
}

impl PyramidLevel {
    /// The instance carrying this level's metadata, which is the first piece of
    /// a concatenation or the only instance.
    ///
    /// Every part of a concatenation repeats the image-level attributes, so any
    /// of them would do, and taking the first keeps it deterministic.
    pub fn probe(&self) -> &SopProbe {
        &self.parts[0]
    }

    /// Number of tile columns in this level (matches `info.width
    /// / info.tile_width`, rounded up).
    pub fn tile_cols(&self) -> u32 {
        self.info.width.div_ceil(self.info.tile_width)
    }

    /// Number of tile rows in this level.
    pub fn tile_rows(&self) -> u32 {
        self.info.height.div_ceil(self.info.tile_height)
    }

    /// Total frames this level's instances declare, summed over a
    /// concatenation.
    pub fn declared_frames(&self) -> usize {
        self.parts.iter().map(|p| p.number_of_frames as usize).sum()
    }
}

/// Discovered pyramid, holding the VOLUME levels in resolution-descending order
/// plus the associated images.
///
/// Built from a Vec of [`SopProbe`] returned by [`crate::series::probe_dir`].
#[derive(Debug, Clone)]
pub struct Pyramid {
    pub levels: Vec<PyramidLevel>,
    pub label: Option<SopProbe>,
    pub overview: Option<SopProbe>,
    pub thumbnail: Option<SopProbe>,
    pub localizers: Vec<SopProbe>,
}

impl Pyramid {
    /// Group `probes` into a pyramid.
    ///
    /// - VOLUME instances become [`PyramidLevel`]s sorted by descending
    ///   `TotalPixelMatrixColumns`, so the largest level is index 0. A level
    ///   whose pixel layout disagrees, with a different `BitsAllocated` or
    ///   `SamplesPerPixel`, is rejected, since real-world WSI scanners keep
    ///   those consistent across levels.
    /// - LABEL / OVERVIEW / THUMBNAIL go into their respective
    ///   slots; if the dataset has more than one of any (rare),
    ///   the first wins.
    /// - LOCALIZER instances are collected as `localizers`.
    /// - `Other` is dropped silently.
    pub fn from_probes(probes: Vec<SopProbe>) -> Result<Self> {
        let mut volumes = Vec::new();
        let mut label = None;
        let mut overview = None;
        let mut thumbnail = None;
        let mut localizers = Vec::new();

        for probe in probes {
            match probe.kind {
                SopKind::Volume => volumes.push(probe),
                SopKind::Label => {
                    if label.is_none() {
                        label = Some(probe);
                    }
                }
                SopKind::Overview => {
                    if overview.is_none() {
                        overview = Some(probe);
                    }
                }
                SopKind::Thumbnail => {
                    if thumbnail.is_none() {
                        thumbnail = Some(probe);
                    }
                }
                SopKind::Localizer => localizers.push(probe),
                SopKind::Other => {}
            }
        }

        if volumes.is_empty() {
            return Err(Error::InvalidFormat(
                "DICOM: no VOLUME pyramid levels found in folder".into(),
            ));
        }

        // Largest level first.
        volumes.sort_by(|a, b| {
            b.total_pixel_matrix_columns
                .cmp(&a.total_pixel_matrix_columns)
                .then_with(|| {
                    b.total_pixel_matrix_rows.cmp(&a.total_pixel_matrix_rows)
                })
        });

        // Verify pixel-layout consistency across levels. A
        // pyramid where level 0 is RGB8 and level 1 is YBR16
        // would break tile dispatch; that's not how real WSI
        // scanners build pyramids.
        let head = &volumes[0];
        for v in volumes.iter().skip(1) {
            if v.bits_allocated != head.bits_allocated
                || v.samples_per_pixel != head.samples_per_pixel
                || v.pixel_representation != head.pixel_representation
            {
                return Err(Error::InvalidFormat(format!(
                    "DICOM: pyramid level pixel layout inconsistent: \
                     base={} bits / {} samples / repr {}, \
                     this={} bits / {} samples / repr {}",
                    head.bits_allocated,
                    head.samples_per_pixel,
                    head.pixel_representation,
                    v.bits_allocated,
                    v.samples_per_pixel,
                    v.pixel_representation,
                )));
            }
        }

        let base_cols = head.total_pixel_matrix_columns.max(1) as f64;
        let mut levels = Vec::new();
        for image in join_optical_paths(group_concatenations(volumes)?) {
            let parts = image.parts;
            let info = level_info_for(&parts[0], base_cols, image.optical_paths)?;
            let organization =
                FrameOrganization::from_str(&parts[0].dimension_organization_type);
            levels.push(PyramidLevel {
                parts,
                info,
                organization,
                optical_paths: image.optical_paths,
                optical_path_labels: image.labels,
            });
        }

        Ok(Self {
            levels,
            label,
            overview,
            thumbnail,
            localizers,
        })
    }

    /// Number of VOLUME levels.
    pub fn level_count(&self) -> usize {
        self.levels.len()
    }
}

/// Group instances that are pieces of one concatenated image.
///
/// Instances sharing a `ConcatenationUID (0020,9161)` are one image
/// split across files; each carries the frame offset its piece starts
/// at. Grouping them here means everything downstream sees one image, covering
/// level ranking, axes and tile addressing, which is the only way the frame
/// indices mean anything. A part's frames are a *slice* of the combined
/// sequence, so reading a part alone addresses tiles it does not hold.
///
/// Instances without a concatenation UID stay one group each. Groups
/// come back ordered by their first piece, and within a group by frame
/// offset, so the caller can rely on `parts[0]` being the piece that
/// starts at frame 0.
fn group_concatenations(volumes: Vec<SopProbe>) -> Result<Vec<Vec<SopProbe>>> {
    let mut groups: Vec<Vec<SopProbe>> = Vec::new();
    let mut by_uid: HashMap<String, usize> = HashMap::new();
    for probe in volumes {
        match probe.concatenation_uid.clone() {
            Some(uid) => match by_uid.get(&uid) {
                Some(&at) => groups[at].push(probe),
                None => {
                    by_uid.insert(uid, groups.len());
                    groups.push(vec![probe]);
                }
            },
            None => groups.push(vec![probe]),
        }
    }
    for group in &mut groups {
        if group.len() == 1 {
            continue;
        }
        // Order by the frame each piece starts at. Encoders that emit
        // the piece order but not the offsets fall through to the
        // branch below, which derives the offsets from that order.
        group.sort_by_key(|p| p.concatenation_frame_offset);
        let all_zero = group.iter().all(|p| p.concatenation_frame_offset == 0);
        if all_zero {
            // Every piece claims to start at frame 0. That is only
            // meaningful for a single-piece image, so here it means the
            // offsets were omitted: rebuild them by accumulating frame
            // counts in `InConcatenationNumber` order, which is the
            // only other ordering the standard gives.
            if group.iter().any(|p| p.in_concatenation_number.is_none()) {
                return Err(Error::InvalidFormat(format!(
                    "DICOM concatenation {:?}: {} instances carry neither \
                     ConcatenationFrameOffsetNumber (0020,9228) nor \
                     InConcatenationNumber (0020,9162); their frame order is \
                     undetermined",
                    group[0].concatenation_uid,
                    group.len()
                )));
            }
            group.sort_by_key(|p| p.in_concatenation_number.unwrap_or(0));
            let mut offset = 0u32;
            for p in group.iter_mut() {
                p.concatenation_frame_offset = offset;
                offset = offset.saturating_add(p.number_of_frames);
            }
        }
    }
    Ok(groups)
}

/// One image's instances, and the optical paths they hold between them.
struct Image {
    parts: Vec<SopProbe>,
    optical_paths: u32,
    labels: Vec<Option<String>>,
}

impl Image {
    fn of(parts: Vec<SopProbe>) -> Self {
        let paths = parts[0].optical_paths.max(1);
        Image {
            labels: path_labels(&parts[0], paths),
            optical_paths: paths,
            parts,
        }
    }
}

/// `probe`'s labels, one per path whether or not the sequence named them.
fn path_labels(probe: &SopProbe, paths: u32) -> Vec<Option<String>> {
    if probe.optical_path_labels.is_empty() {
        return Vec::new();
    }
    let mut labels = probe.optical_path_labels.clone();
    labels.resize(paths as usize, None);
    labels
}

/// Join images that are one level's optical paths stored one instance (or
/// concatenation) per path.
///
/// The frame order PS3.3 C.7.6.17.3 fixes puts optical path slowest, so such
/// instances, laid end to end in path order, are exactly the frame sequence a
/// single multi-path instance would hold. They are joined the way the pieces
/// of a concatenation are, each part's frame offset moved past the paths
/// before it, and the level gets one channel per path. Paths are ordered by
/// `OpticalPathIdentifier`, numerically when every identifier is a number.
///
/// Images are joined only when they agree on everything a frame's decode and
/// address depend on (matrix and tile size, focal planes, pixel layout,
/// transfer syntax, organisation), every one names its paths, no path appears
/// twice, and, under `TILED_FULL`, each holds exactly its paths' frames, so
/// the joined sequence lines up with the grid. A frame's number is 32 bits
/// wide, so the joined frames must be few enough for one to count them.
/// Anything else stays one level per image, as before.
fn join_optical_paths(groups: Vec<Vec<SopProbe>>) -> Vec<Image> {
    // Same-geometry images, in first-seen order, which keeps the levels
    // largest first.
    let mut buckets: Vec<Vec<Vec<SopProbe>>> = Vec::new();
    for group in groups {
        match buckets
            .iter_mut()
            .find(|b| same_geometry(&b[0][0], &group[0]))
        {
            Some(bucket) => bucket.push(group),
            None => buckets.push(vec![group]),
        }
    }
    let mut out = Vec::new();
    for bucket in buckets {
        if bucket.len() > 1 && paths_split_across(&bucket) {
            out.push(join(bucket));
        } else {
            out.extend(bucket.into_iter().map(Image::of));
        }
    }
    out
}

fn same_geometry(a: &SopProbe, b: &SopProbe) -> bool {
    a.total_pixel_matrix_columns == b.total_pixel_matrix_columns
        && a.total_pixel_matrix_rows == b.total_pixel_matrix_rows
        && a.columns == b.columns
        && a.rows == b.rows
        && a.focal_planes == b.focal_planes
        && a.samples_per_pixel == b.samples_per_pixel
        && a.bits_allocated == b.bits_allocated
        && a.pixel_representation == b.pixel_representation
        && a.photometric_interpretation == b.photometric_interpretation
        && a.transfer_syntax == b.transfer_syntax
        && a.dimension_organization_type
            .eq_ignore_ascii_case(&b.dimension_organization_type)
}

/// Whether same-geometry images are one level's optical paths, one image per
/// path (or set of paths). See [`join_optical_paths`].
fn paths_split_across(images: &[Vec<SopProbe>]) -> bool {
    let mut seen: Vec<&str> = Vec::new();
    // The frames of every image, and the furthest any part starts into its
    // own image, which bound every frame number of the joined sequence.
    let (mut frames, mut furthest) = (0u64, 0u64);
    for parts in images {
        let head = &parts[0];
        let ids = &head.optical_path_identifiers;
        if ids.is_empty() || ids.iter().any(|id| id.is_empty()) {
            return false;
        }
        for id in ids {
            if seen.contains(&id.as_str()) {
                return false;
            }
            seen.push(id);
        }
        let sparse = FrameOrganization::from_str(&head.dimension_organization_type)
            == FrameOrganization::TiledSparse;
        let expected = u64::from(head.tile_cols())
            * u64::from(head.tile_rows())
            * u64::from(head.focal_planes.max(1))
            * ids.len() as u64;
        let declared: u64 = parts.iter().map(|p| u64::from(p.number_of_frames)).sum();
        if !sparse && declared != expected {
            return false;
        }
        frames += declared;
        furthest = parts.iter().map(|p| u64::from(p.concatenation_frame_offset)).fold(furthest, u64::max);
    }
    frames + furthest <= u64::from(u32::MAX)
}

fn join(mut images: Vec<Vec<SopProbe>>) -> Image {
    let first_id = |parts: &Vec<SopProbe>| parts[0].optical_path_identifiers[0].clone();
    let numeric = images.iter().all(|p| first_id(p).parse::<u64>().is_ok());
    if numeric {
        images.sort_by_key(|p| first_id(p).parse::<u64>().unwrap_or(0));
    } else {
        images.sort_by_key(first_id);
    }
    let mut parts = Vec::new();
    let mut labels = Vec::new();
    let mut named = false;
    let mut offset = 0u32;
    let mut paths = 0u32;
    for image in images {
        let n = image[0].optical_path_identifiers.len() as u32;
        named |= !image[0].optical_path_labels.is_empty();
        let mut own = path_labels(&image[0], n);
        own.resize(n as usize, None);
        labels.extend(own);
        paths += n;
        let frames: u32 = image.iter().map(|p| p.number_of_frames).sum();
        for mut part in image {
            part.concatenation_frame_offset += offset;
            parts.push(part);
        }
        offset = offset.saturating_add(frames);
    }
    if !named {
        labels.clear();
    }
    Image {
        parts,
        optical_paths: paths,
        labels,
    }
}

/// Resolve a DICOM SOP's pixel layout to a [`SampleType`].
///
/// The sample type covers the integer / float / signed axis; the orthogonal
/// channel-count axis lives in `n_channels`.
pub fn sample_type_for(probe: &SopProbe) -> Result<SampleType> {
    let signed = probe.pixel_representation != 0;
    match (probe.bits_allocated, signed) {
        (8, false) => Ok(SampleType::U8),
        (8, true) => Ok(SampleType::I8),
        (16, false) => Ok(SampleType::U16),
        (16, true) => Ok(SampleType::I16),
        (32, false) => Ok(SampleType::U32),
        (32, true) => Ok(SampleType::I32),
        (bits, signed) => Err(Error::UnsupportedFormat(format!(
            "DICOM: BitsAllocated={bits} signed={signed} not supported \
             (WSI scope is 8 / 16 / 32 bit integer; float pixel data is \
             not emitted by the WSI SOP class)"
        ))),
    }
}

/// Output pixel layout of a decoded frame, which can differ from the SOP's
/// *stored* layout. PALETTE COLOR stores single-sample indices but decodes to
/// interleaved 8-bit RGB (the codec expands them through the lookup table);
/// every other photometric decodes in its stored dtype and channel count.
pub(crate) fn decoded_layout(
    probe: &SopProbe,
    stored_channels: u32,
    stored_sample_type: SampleType,
) -> (u32, SampleType, Photometric) {
    if crate::codec::is_palette_color(&probe.photometric_interpretation) {
        (3, SampleType::U8, Photometric::Rgb)
    } else {
        (
            stored_channels,
            stored_sample_type,
            Photometric::from_samples(stored_channels),
        )
    }
}

/// Non-spatial axes of a level, given what one *frame* decodes to and how
/// many focal planes and optical paths the instance spreads its frames over.
///
/// The two multipliers land on different axes, because they are different
/// things. Focal planes are a Z stack of the same channels, while each optical
/// path is a separate channel stored in its own frames. So a multi-path level
/// is `Planar`, where selecting one channel reads only that path's frames,
/// while an ordinary RGB level is `Interleaved`, its three samples arriving
/// together inside one frame.
///
/// A path count above 1 combined with multi-sample frames is refused rather
/// than flattened into `paths * samples` channels. Nothing in the WSI SOP class
/// emits it, since multiple optical paths are the fluorescence case and
/// fluorescence frames are single-sample, so supporting it would mean inventing
/// a channel order no file exercises.
pub(crate) fn level_axes(
    frame_channels: u32,
    focal_planes: u32,
    optical_paths: u32,
) -> Result<(Axes, ChannelStorage, Photometric)> {
    let z = if focal_planes > 1 {
        AxisExtent::full(focal_planes)
    } else {
        AxisExtent::ABSENT
    };
    if optical_paths <= 1 {
        return Ok((
            Axes { z, c: AxisExtent::of(frame_channels), ..Axes::default() },
            ChannelStorage::Interleaved,
            Photometric::from_samples(frame_channels),
        ));
    }
    if frame_channels != 1 {
        return Err(Error::UnsupportedFormat(format!(
            "DICOM: {optical_paths} optical paths with {frame_channels} samples \
             per pixel; petunia maps optical paths to channels and so supports \
             multiple paths only for single-sample frames"
        )));
    }
    Ok((
        Axes { z, c: AxisExtent::full(optical_paths), ..Axes::default() },
        ChannelStorage::Planar,
        Photometric::Multichannel,
    ))
}

/// `probe`'s level, with `optical_paths` across every instance it spans.
fn level_info_for(probe: &SopProbe, base_cols: f64, optical_paths: u32) -> Result<LevelInfo> {
    let sample_type = sample_type_for(probe)?;
    let channels = probe.samples_per_pixel as u32;
    if channels == 0 {
        return Err(Error::InvalidFormat(format!(
            "DICOM: SamplesPerPixel=0 for {}",
            probe.path.display()
        )));
    }
    if probe.rows == 0 || probe.columns == 0 {
        return Err(Error::InvalidFormat(format!(
            "DICOM: VOLUME tile dimensions are 0×0 for {}",
            probe.path.display()
        )));
    }
    if probe.total_pixel_matrix_columns == 0 || probe.total_pixel_matrix_rows == 0 {
        return Err(Error::InvalidFormat(format!(
            "DICOM: VOLUME has TotalPixelMatrix=0 for {}",
            probe.path.display()
        )));
    }
    let downsample = if probe.total_pixel_matrix_columns == 0 {
        1.0
    } else {
        base_cols / probe.total_pixel_matrix_columns as f64
    };
    let (frame_channels, out_sample_type, _) = decoded_layout(probe, channels, sample_type);
    // Declared counts only. A TILED_SPARSE instance need not declare
    // either, and its frames are the authority, so `scan.rs` revisits
    // the axes once it has walked the per-frame groups.
    let (axes, channel_storage, photometric) =
        level_axes(frame_channels, probe.focal_planes, optical_paths)?;
    Ok(LevelInfo {
        width: probe.total_pixel_matrix_columns,
        height: probe.total_pixel_matrix_rows,
        tile_width: probe.columns,
        tile_height: probe.rows,
        downsample,
        sample_type: out_sample_type,
        channel_storage,
        photometric,
        axes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::series::SOP_CLASS_VL_WHOLE_SLIDE;
    use std::path::PathBuf;

    fn volume_probe(idx: usize, w: u32, h: u32, tile: u32) -> SopProbe {
        SopProbe {
            path: PathBuf::from(format!("/tmp/v{idx}")),
            sop_class_uid: SOP_CLASS_VL_WHOLE_SLIDE.into(),
            sop_instance_uid: format!("1.2.{idx}"),
            series_instance_uid: "1.2".into(),
            kind: SopKind::Volume,
            image_type: vec!["DERIVED".into(), "PRIMARY".into(), "VOLUME".into()],
            rows: tile,
            columns: tile,
            number_of_frames: w.div_ceil(tile) * h.div_ceil(tile),
            samples_per_pixel: 3,
            bits_allocated: 8,
            bits_stored: 8,
            pixel_representation: 0,
            planar_configuration: 0,
            photometric_interpretation: "YBR_FULL_422".into(),
            total_pixel_matrix_columns: w,
            total_pixel_matrix_rows: h,
            dimension_organization_type: "TILED_FULL".into(),
            focal_planes: 1,
            optical_paths: 1,
            optical_path_labels: Vec::new(),
            optical_path_identifiers: Vec::new(),
            concatenation_uid: None,
            in_concatenation_number: None,
            concatenation_frame_offset: 0,
            concatenation_source: None,
            transfer_syntax: "1.2.840.10008.1.2.4.50".into(),
            head: None,
        }
    }

    #[test]
    fn pyramid_sorts_volumes_descending_by_columns() {
        let probes = vec![
            volume_probe(2, 1024, 768, 256),
            volume_probe(0, 4096, 3072, 256),
            volume_probe(1, 2048, 1536, 256),
        ];
        let p = Pyramid::from_probes(probes).expect("pyramid");
        assert_eq!(p.levels.len(), 3);
        assert_eq!(p.levels[0].info.width, 4096);
        assert_eq!(p.levels[1].info.width, 2048);
        assert_eq!(p.levels[2].info.width, 1024);
        // Downsample of the base level is 1.0; finer levels have
        // proportionally larger downsample factors (yes, larger
        // means coarser in our convention -- matches petunia-core).
        assert!((p.levels[0].info.downsample - 1.0).abs() < 1e-9);
        assert!((p.levels[1].info.downsample - 2.0).abs() < 1e-9);
        assert!((p.levels[2].info.downsample - 4.0).abs() < 1e-9);
    }

    #[test]
    fn tile_grid_dimensions() {
        let p =
            Pyramid::from_probes(vec![volume_probe(0, 1024, 512, 256)]).expect("pyramid");
        let lvl = &p.levels[0];
        assert_eq!(lvl.tile_cols(), 4);
        assert_eq!(lvl.tile_rows(), 2);
        assert_eq!(lvl.parts.len(), 1);
    }

    #[test]
    fn focal_planes_become_a_z_axis() {
        let mut probe = volume_probe(0, 1024, 512, 256);
        probe.focal_planes = 5;
        let info = level_info_for(&probe, 1024.0, probe.optical_paths).expect("level info");
        assert_eq!(info.axes.z.size, 5);
        assert_eq!(info.axes.z.readable, petunia_core::AxisRead::Full);
        // The channel axis is untouched: a Z stack repeats the same
        // channels, it doesn't add any.
        assert_eq!(info.axes.c.size, 3);
        assert_eq!(info.channel_storage, ChannelStorage::Interleaved);
    }

    #[test]
    fn optical_paths_become_planar_channels() {
        let mut probe = volume_probe(0, 1024, 512, 256);
        probe.samples_per_pixel = 1;
        probe.bits_allocated = 16;
        probe.photometric_interpretation = "MONOCHROME2".into();
        probe.optical_paths = 4;
        let info = level_info_for(&probe, 1024.0, probe.optical_paths).expect("level info");
        assert_eq!(info.axes.c.size, 4);
        assert_eq!(info.channel_storage, ChannelStorage::Planar);
        assert_eq!(info.photometric, Photometric::Multichannel);
        assert_eq!(info.sample_type, SampleType::U16);
        assert!(info.axes.z.is_absent());
    }

    #[test]
    fn multi_path_multi_sample_is_refused() {
        let mut probe = volume_probe(0, 1024, 512, 256);
        probe.optical_paths = 2; // with the default 3 samples per pixel
        assert!(level_info_for(&probe, 1024.0, probe.optical_paths).is_err());
    }

    #[test]
    fn concatenated_instances_become_one_level() {
        let mut a = volume_probe(0, 1024, 512, 256);
        a.concatenation_uid = Some("1.2.3".into());
        a.in_concatenation_number = Some(1);
        a.concatenation_frame_offset = 0;
        a.number_of_frames = 4;
        let mut b = a.clone();
        b.sop_instance_uid = "1.2.9".into();
        b.in_concatenation_number = Some(2);
        b.concatenation_frame_offset = 4;
        b.number_of_frames = 4;
        // Deliberately out of order: grouping must sort by frame offset.
        let p = Pyramid::from_probes(vec![b, a]).expect("pyramid");
        assert_eq!(
            p.levels.len(),
            1,
            "concatenation must not look like two levels"
        );
        assert_eq!(p.levels[0].parts.len(), 2);
        assert_eq!(p.levels[0].parts[0].concatenation_frame_offset, 0);
        assert_eq!(p.levels[0].parts[1].concatenation_frame_offset, 4);
        assert_eq!(p.levels[0].declared_frames(), 8);
    }

    #[test]
    fn missing_concatenation_offsets_are_rebuilt_from_the_piece_order() {
        let mut a = volume_probe(0, 1024, 512, 256);
        a.concatenation_uid = Some("1.2.3".into());
        a.in_concatenation_number = Some(1);
        a.number_of_frames = 5;
        let mut b = a.clone();
        b.sop_instance_uid = "1.2.9".into();
        b.in_concatenation_number = Some(2);
        b.number_of_frames = 3;
        let p = Pyramid::from_probes(vec![b, a]).expect("pyramid");
        let parts = &p.levels[0].parts;
        assert_eq!(parts[0].in_concatenation_number, Some(1));
        assert_eq!(parts[0].concatenation_frame_offset, 0);
        assert_eq!(parts[1].concatenation_frame_offset, 5);
    }

    #[test]
    fn unordered_concatenation_is_refused() {
        let mut a = volume_probe(0, 1024, 512, 256);
        a.concatenation_uid = Some("1.2.3".into());
        let mut b = a.clone();
        b.sop_instance_uid = "1.2.9".into();
        assert!(
            Pyramid::from_probes(vec![a, b]).is_err(),
            "two pieces with neither offsets nor piece numbers cannot be ordered"
        );
    }

    /// A single-sample instance holding the one optical path `id`.
    fn path_probe(idx: usize, id: &str, w: u32, h: u32) -> SopProbe {
        let mut probe = volume_probe(idx, w, h, 256);
        probe.samples_per_pixel = 1;
        probe.bits_allocated = 16;
        probe.photometric_interpretation = "MONOCHROME2".into();
        probe.optical_path_identifiers = vec![id.into()];
        probe.optical_path_labels = vec![Some(format!("stain {id}"))];
        probe
    }

    #[test]
    fn optical_paths_in_separate_instances_join_one_level() {
        // Two levels, each stored as one instance per optical path, listed
        // in an order that agrees with neither the paths nor the levels.
        let probes = vec![
            path_probe(0, "2", 1024, 512),
            path_probe(1, "1", 512, 256),
            path_probe(2, "1", 1024, 512),
            path_probe(3, "2", 512, 256),
        ];
        let p = Pyramid::from_probes(probes).expect("pyramid");
        assert_eq!(p.levels.len(), 2, "one level per size, not per instance");
        for (level, frames) in p.levels.iter().zip([8u32, 2]) {
            assert_eq!(level.optical_paths, 2);
            assert_eq!(level.info.axes.c.size, 2, "one channel per optical path");
            assert_eq!(level.info.channel_storage, ChannelStorage::Planar);
            assert_eq!(level.info.photometric, Photometric::Multichannel);
            let ids: Vec<&str> = level
                .parts
                .iter()
                .map(|q| q.optical_path_identifiers[0].as_str())
                .collect();
            assert_eq!(ids, ["1", "2"], "parts in path order");
            // Path 2's frames follow all of path 1's, as in one instance.
            assert_eq!(level.parts[0].concatenation_frame_offset, 0);
            assert_eq!(level.parts[1].concatenation_frame_offset, frames);
            assert_eq!(level.declared_frames(), 2 * frames as usize);
            assert_eq!(
                level.optical_path_labels,
                [Some("stain 1".to_string()), Some("stain 2".to_string())]
            );
        }
    }

    /// Images whose frames together are more than a frame number counts are
    /// not joined, and each stays a level of its own.
    #[test]
    fn paths_of_more_frames_than_a_number_counts_are_not_joined() {
        let sparse = |idx, id: &str, frames, starts_at| {
            let mut probe = path_probe(idx, id, 1024, 512);
            probe.dimension_organization_type = "TILED_SPARSE".into();
            probe.number_of_frames = frames;
            probe.concatenation_frame_offset = starts_at;
            probe
        };
        // The second path would start past the last frame number.
        let p = Pyramid::from_probes(vec![sparse(0, "1", 3_000_000_000, 0), sparse(1, "2", 8, 2_000_000_000)]).expect("pyramid");
        assert_eq!(p.levels.iter().map(|l| l.optical_paths).collect::<Vec<_>>(), [1, 1]);
        // The frames of one path's two pieces are more than a number counts.
        let piece = |idx, number, starts_at| {
            let mut probe = sparse(idx, "2", 3_000_000_000, starts_at);
            probe.concatenation_uid = Some("1.2.9".into());
            probe.in_concatenation_number = Some(number);
            probe
        };
        let p = Pyramid::from_probes(vec![sparse(0, "1", 8, 0), piece(1, 1, 0), piece(2, 2, 3_000_000_000)]).expect("pyramid");
        assert_eq!(p.levels.iter().map(|l| l.optical_paths).collect::<Vec<_>>(), [1, 1]);
        // Fewer frames join as before.
        let p = Pyramid::from_probes(vec![sparse(0, "1", 8, 0), sparse(1, "2", 8, 0)]).expect("pyramid");
        assert_eq!(p.levels.iter().map(|l| l.optical_paths).collect::<Vec<_>>(), [2]);
    }

    #[test]
    fn numeric_path_identifiers_order_numerically() {
        let p = Pyramid::from_probes(vec![
            path_probe(0, "10", 1024, 512),
            path_probe(1, "9", 1024, 512),
        ])
        .expect("pyramid");
        let ids: Vec<&str> = p.levels[0]
            .parts
            .iter()
            .map(|q| q.optical_path_identifiers[0].as_str())
            .collect();
        assert_eq!(ids, ["9", "10"]);
    }

    #[test]
    fn instances_sharing_a_path_stay_separate_levels() {
        // Two instances of the same path and size are two images, not two
        // channels.
        let p = Pyramid::from_probes(vec![
            path_probe(0, "1", 1024, 512),
            path_probe(1, "1", 1024, 512),
        ])
        .expect("pyramid");
        assert_eq!(p.levels.len(), 2);
        assert!(p.levels.iter().all(|l| l.optical_paths == 1 && l.parts.len() == 1));
    }

    #[test]
    fn path_instances_whose_frames_do_not_fill_the_grid_stay_separate() {
        // Under TILED_FULL a path's frames must be exactly its share of the
        // grid, or the joined sequence would not line up with it.
        let a = path_probe(0, "1", 1024, 512);
        let mut b = path_probe(1, "2", 1024, 512);
        b.number_of_frames += 1;
        let p = Pyramid::from_probes(vec![a, b]).expect("pyramid");
        assert_eq!(p.levels.len(), 2);
    }

    #[test]
    fn unnamed_paths_are_not_joined() {
        // Brightfield instances carry no path identifiers, so two of the same
        // size are left as they are.
        let p = Pyramid::from_probes(vec![
            volume_probe(0, 1024, 512, 256),
            volume_probe(1, 1024, 512, 256),
        ])
        .expect("pyramid");
        assert_eq!(p.levels.len(), 2);
        assert!(p.levels.iter().all(|l| l.optical_paths == 1));
    }

    #[test]
    fn empty_pyramid_rejected() {
        let probes: Vec<SopProbe> = vec![];
        assert!(Pyramid::from_probes(probes).is_err());
    }

    #[test]
    fn associated_images_routed_correctly() {
        let mut label = volume_probe(0, 100, 100, 100);
        label.kind = SopKind::Label;
        label.image_type = vec!["ORIGINAL".into(), "PRIMARY".into(), "LABEL".into()];
        let mut overview = volume_probe(1, 200, 200, 200);
        overview.kind = SopKind::Overview;
        overview.image_type =
            vec!["DERIVED".into(), "PRIMARY".into(), "OVERVIEW".into()];
        let probes = vec![
            volume_probe(2, 1024, 768, 256),
            label,
            overview,
        ];
        let p = Pyramid::from_probes(probes).expect("pyramid");
        assert_eq!(p.levels.len(), 1);
        assert!(p.label.is_some());
        assert!(p.overview.is_some());
        assert!(p.thumbnail.is_none());
    }

    #[test]
    fn palette_level_reports_rgb_output_layout() {
        // A PALETTE COLOR SOP stores single-sample 16-bit indices but decodes
        // to 8-bit RGB; the level metadata must advertise the *decoded* layout
        // so the region accumulator allocates 3 channels.
        let mut probe = volume_probe(0, 512, 512, 256);
        probe.samples_per_pixel = 1;
        probe.bits_allocated = 16;
        probe.photometric_interpretation = "PALETTE COLOR".into();
        let info = level_info_for(&probe, 512.0, probe.optical_paths).expect("level info");
        assert_eq!(info.axes.c.size, 3);
        assert_eq!(info.sample_type, SampleType::U8);
        assert_eq!(info.photometric, Photometric::Rgb);
    }

    #[test]
    fn sample_type_dispatch_covers_signed_and_wide() {
        let mut probe = volume_probe(0, 1024, 1024, 256);
        probe.bits_allocated = 16;
        probe.pixel_representation = 0;
        assert_eq!(sample_type_for(&probe).unwrap(), SampleType::U16);
        probe.pixel_representation = 1;
        assert_eq!(sample_type_for(&probe).unwrap(), SampleType::I16);
        probe.bits_allocated = 8;
        probe.pixel_representation = 0;
        assert_eq!(sample_type_for(&probe).unwrap(), SampleType::U8);
        probe.bits_allocated = 32;
        probe.pixel_representation = 0;
        assert_eq!(sample_type_for(&probe).unwrap(), SampleType::U32);
    }
}
