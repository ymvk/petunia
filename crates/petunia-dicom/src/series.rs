// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Series discovery for DICOM WSI folders.
//!
//! A DICOM WSI is a directory of `*.dcm` SOP instances. Each
//! instance carries an `ImageType` tag (`(0008,0008)`) that DICOM
//! WSI Supplement 145 uses to discriminate the role of the instance. That role
//! is a pyramid level (`VOLUME`), a low-resolution preview (`OVERVIEW`), a
//! barcode or label image (`LABEL`), a thumbnail, or a localizer.
//!
//! A [`SopKind`] enum plus [`probe_dir`] and [`probe_file`] read just enough of
//! each SOP instance to classify it. Pyramid construction lives in
//! [`crate::pyramid`], and the reader surface in [`crate::scan`].

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use petunia_core::source::open_file;
use petunia_core::{Note, Source};

use crate::error::{Error, Result};
use crate::parser::{self, DicomFile};

const TAG_IMAGE_TYPE: u32 = 0x0008_0008;
const TAG_SOP_CLASS_UID: u32 = 0x0008_0016;
const TAG_SOP_INSTANCE_UID: u32 = 0x0008_0018;
const TAG_SERIES_INSTANCE_UID: u32 = 0x0020_000E;
const TAG_ROWS: u32 = 0x0028_0010;
const TAG_COLUMNS: u32 = 0x0028_0011;
const TAG_NUMBER_OF_FRAMES: u32 = 0x0028_0008;
const TAG_BITS_ALLOCATED: u32 = 0x0028_0100;
const TAG_BITS_STORED: u32 = 0x0028_0101;
const TAG_PIXEL_REPRESENTATION: u32 = 0x0028_0103;
const TAG_SAMPLES_PER_PIXEL: u32 = 0x0028_0002;
const TAG_PHOTOMETRIC_INTERPRETATION: u32 = 0x0028_0004;
const TAG_PLANAR_CONFIGURATION: u32 = 0x0028_0006;
const TAG_TOTAL_PIXEL_MATRIX_COLUMNS: u32 = 0x0048_0006;
const TAG_TOTAL_PIXEL_MATRIX_ROWS: u32 = 0x0048_0007;
const TAG_DIMENSION_ORGANIZATION_TYPE: u32 = 0x0020_9311;
/// Number of focal planes stored as separate frames.
///
/// Distinct from `NumberOfFocalPlanes (0048,0013)`, which counts the planes
/// *merged into one image* by an extended-depth-of-field acquisition and so
/// adds no Z axis at all.
const TAG_TOTAL_PIXEL_MATRIX_FOCAL_PLANES: u32 = 0x0048_0303;
const TAG_NUMBER_OF_OPTICAL_PATHS: u32 = 0x0048_0302;
const TAG_OPTICAL_PATH_SEQUENCE: u32 = 0x0048_0105;
const TAG_OPTICAL_PATH_IDENTIFIER: u32 = 0x0048_0106;
const TAG_OPTICAL_PATH_DESCRIPTION: u32 = 0x0048_0107;
// Concatenation: one image split across several SOP instances.
const TAG_CONCATENATION_UID: u32 = 0x0020_9161;
const TAG_CONCATENATION_SOURCE: u32 = 0x0020_0242;
const TAG_IN_CONCATENATION_NUMBER: u32 = 0x0020_9162;
const TAG_CONCATENATION_FRAME_OFFSET: u32 = 0x0020_9228;

/// SOP class UID for VL Whole Slide Microscopy Image.
///
/// Anything outside this UID is rejected at probe time, since petunia-dicom is
/// scoped to WSI.
pub const SOP_CLASS_VL_WHOLE_SLIDE: &str =
    "1.2.840.10008.5.1.4.1.1.77.1.6";

/// Role of one SOP instance inside a WSI folder.
///
/// DICOM WSI (Supplement 145) emits an `ImageType` of
/// `[ORIGINAL/DERIVED, PRIMARY, <ROLE>, RESAMPLED?, LABEL?, ...]`.
/// The third value, `<ROLE>`, is the key here, since it partitions the folder
/// cleanly into the pyramid (`VOLUME`) and its associated images.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SopKind {
    /// Pyramid level. There is one VOLUME instance per scale, ranked by
    /// [`SopProbe::total_pixel_matrix_columns`].
    Volume,
    /// Side / reflectance / barcode label image (one per slide).
    Label,
    /// Whole-slide overview thumbnail (one per slide).
    Overview,
    /// Smaller preview thumbnail, occasionally distinct from `Overview`, since
    /// some scanners emit both.
    Thumbnail,
    /// Localizer image (e.g. a top/side view used for slide
    /// alignment); not part of the pyramid.
    Localizer,
    /// Anything else WSI-shaped that did not classify, which is rare.
    Other,
}

impl SopKind {
    fn from_image_type(values: &[String]) -> Self {
        // The role is the third value in ImageType. Some
        // scanners stuff it elsewhere, so as a fallback we scan
        // every value.
        let upper: Vec<String> = values.iter().map(|s| s.to_ascii_uppercase()).collect();
        let role = upper.get(2).map(String::as_str).unwrap_or("");
        let any = |needle: &str| upper.iter().any(|v| v == needle);

        if role == "VOLUME" || any("VOLUME") {
            SopKind::Volume
        } else if role == "LABEL" || any("LABEL") {
            SopKind::Label
        } else if role == "OVERVIEW" || any("OVERVIEW") {
            SopKind::Overview
        } else if role == "THUMBNAIL" || any("THUMBNAIL") {
            SopKind::Thumbnail
        } else if role == "LOCALIZER" || any("LOCALIZER") {
            SopKind::Localizer
        } else {
            SopKind::Other
        }
    }
}

/// Lightweight description of one SOP instance in the folder, holding only the
/// fields series discovery and pyramid ranking need.
///
/// The bulk metadata stays inside the on-disk SOP and is re-read lazily at
/// decode time.
#[derive(Debug, Clone)]
pub struct SopProbe {
    pub path: PathBuf,
    pub sop_class_uid: String,
    pub sop_instance_uid: String,
    /// `SeriesInstanceUID`, shared by every instance of one slide. Empty when
    /// the instance does not carry it.
    pub series_instance_uid: String,
    pub kind: SopKind,
    pub image_type: Vec<String>,

    /// Frame tile geometry (per-frame).
    pub rows: u32,
    pub columns: u32,
    pub number_of_frames: u32,

    /// Pixel layout.
    pub samples_per_pixel: u16,
    pub bits_allocated: u16,
    pub bits_stored: u16,
    pub pixel_representation: u16,
    pub planar_configuration: u16,
    pub photometric_interpretation: String,

    /// Whole-slide pixel matrix (only populated for VOLUME et al.;
    /// 0 for LOCALIZER which doesn't have a pixel matrix).
    pub total_pixel_matrix_columns: u32,
    pub total_pixel_matrix_rows: u32,

    /// `TILED_FULL` / `TILED_SPARSE`.
    ///
    /// Empty if the dataset doesn't declare one.
    pub dimension_organization_type: String,

    /// Separately encoded focal planes (`TotalPixelMatrixFocalPlanes`), 1 when
    /// not declared.
    ///
    /// Under `TILED_FULL` this is what turns the frame sequence from a tile
    /// grid into a Z stack.
    pub focal_planes: u32,
    /// Optical paths (`NumberOfOpticalPaths`, else the length of
    /// `OpticalPathSequence`), 1 when neither is present.
    ///
    /// More than one means each path contributes its own frames, which is the
    /// fluorescence channel axis.
    pub optical_paths: u32,
    /// What each optical path calls itself, in `OpticalPathSequence` order.
    ///
    /// `OpticalPathDescription (0048,0107)` where present, else
    /// `OpticalPathIdentifier (0048,0106)`, which is mandatory in the sequence
    /// and is often a bare number. An item carrying neither yields `None`,
    /// which keeps the list indexable by path without inventing a name.
    ///
    /// Empty when the sequence is absent, which is every brightfield slide.
    pub optical_path_labels: Vec<Option<String>>,
    /// Each optical path's `OpticalPathIdentifier (0048,0106)`, in
    /// `OpticalPathSequence` order, empty text for an item without one.
    ///
    /// What ties an instance to the channels it holds when a level's optical
    /// paths are spread over several instances (see
    /// [`crate::pyramid::Pyramid::from_probes`]).
    pub optical_path_identifiers: Vec<String>,

    /// `ConcatenationUID (0020,9161)`. Instances sharing it are pieces of one
    /// image and must be read as one.
    pub concatenation_uid: Option<String>,
    /// `InConcatenationNumber (0020,9162)`, 1-based piece number.
    pub in_concatenation_number: Option<u32>,
    /// `ConcatenationFrameOffsetNumber (0020,9228)`, the index this instance's
    /// first frame occupies in the combined sequence.
    pub concatenation_frame_offset: u32,
    /// `SOPInstanceUIDOfConcatenationSource (0020,0242)`, the instance the
    /// pieces were split from, by which others refer to the image.
    pub concatenation_source: Option<String>,

    /// Transfer syntax UID (drives codec dispatch in later
    /// phases).
    pub transfer_syntax: String,

    /// The instance's file and parsed head as [`probe_file`] read them, which
    /// the open that builds an image from the instance takes, so it reads
    /// neither again. `None` for a probe of a dataset already in hand.
    pub(crate) head: Option<Head>,
}

/// An instance's opened file and the head [`probe_file`] parsed from it,
/// keeping the sequences an image reads ([`HEAD_SEQUENCES`]).
#[derive(Clone)]
pub(crate) struct Head(pub(crate) Arc<(Arc<dyn Source>, DicomFile<'static>)>);

impl fmt::Debug for Head {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Head")
    }
}

/// The sequences an image reads of its instances' heads. They are the optical
/// paths, the functional groups shared by every frame (with their pixel
/// measures) and those of each frame (with its position and optical path). A
/// head is parsed stepping over any other, unbuilt.
pub(crate) const HEAD_SEQUENCES: &[parser::Tag] = &[
    TAG_OPTICAL_PATH_SEQUENCE,
    0x5200_9229, // SharedFunctionalGroupsSequence
    0x0028_9110, // PixelMeasuresSequence
    0x5200_9230, // PerFrameFunctionalGroupsSequence
    0x0048_021A, // PlanePositionSlideSequence
    0x0048_0207, // OpticalPathIdentificationSequence
];

impl SopProbe {
    /// Number of tile columns in this level's pyramid grid.
    pub fn tile_cols(&self) -> u32 {
        if self.columns == 0 {
            0
        } else {
            self.total_pixel_matrix_columns.div_ceil(self.columns)
        }
    }

    /// Number of tile rows in this level's pyramid grid.
    pub fn tile_rows(&self) -> u32 {
        if self.rows == 0 {
            0
        } else {
            self.total_pixel_matrix_rows.div_ceil(self.rows)
        }
    }
}

/// Walk a folder of `*.dcm` files and probe each one.
///
/// Skips the optional `DICOMDIR` sidecar; rejects files whose SOP class isn't
/// VL Whole Slide Microscopy Image with a clear error.
pub fn probe_dir(path: impl AsRef<Path>) -> Result<Vec<SopProbe>> {
    let path = path.as_ref();
    probe_files(path, dcm_files(path)?)
}

/// The `*.dcm` files in folder `path`, leaving out `DICOMDIR`.
///
/// # Errors
///
/// [`Error::InvalidFormat`] when the folder cannot be listed.
pub fn dcm_files(path: &Path) -> Result<Vec<PathBuf>> {
    let entries = fs::read_dir(path).map_err(|e| {
        Error::InvalidFormat(format!(
            "DICOM: cannot read directory {}: {e}",
            path.display()
        ))
    })?;
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| {
            Error::InvalidFormat(format!(
                "DICOM: directory iter failed: {e}"
            ))
        })?;
        // The listing's own type answers for a plain file without a `stat`.
        let p = entry.path();
        let is_file = match entry.file_type() {
            Ok(t) if t.is_file() => true,
            Ok(t) if t.is_symlink() => p.is_file(),
            _ => false,
        };
        let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        // DICOMDIR is not a WSI SOP, and the folder is listed rather than
        // read through it.
        if is_file && !name.eq_ignore_ascii_case("DICOMDIR") && name.to_ascii_lowercase().ends_with(".dcm") {
            files.push(p);
        }
    }
    Ok(files)
}

/// [`probe_dir`] over `files`, the folder `path`'s listing.
pub fn probe_files(path: &Path, files: Vec<PathBuf>) -> Result<Vec<SopProbe>> {
    Ok(probe_listing(path, files)?.0)
}

/// [`probe_files`], and a note for each file it left out as not DICOM.
pub(crate) fn probe_listing(path: &Path, files: Vec<PathBuf>) -> Result<(Vec<SopProbe>, Vec<Note>)> {
    let (probes, notes) = probe_each(&files, 0)?;
    let out: Vec<SopProbe> = probes.into_iter().flatten().collect();
    if out.is_empty() {
        return Err(Error::InvalidFormat(format!(
            "DICOM: no VL Whole Slide Microscopy SOP instances found in {}",
            path.display()
        )));
    }
    Ok((out, notes))
}

/// The probes of the slide the `*.dcm` file `file` belongs to, meaning those of
/// folder `dir` that share its `SeriesInstanceUID`, in the order the folder
/// lists them. `file` comes last where the listing leaves its name out. Notes as
/// [`probe_listing`].
pub(crate) fn probe_beside(dir: &Path, file: &Path) -> Result<(Vec<SopProbe>, Vec<Note>)> {
    // Probed first, so that its own error is the one the caller sees, and
    // once, since its head may hold a colour profile of many megabytes.
    let (own, read) = probe_file_from(file, 0)?;
    let mut files = dcm_files(dir)?;
    let at = files.iter().position(|f| f.file_name() == file.file_name());
    if let Some(at) = at {
        files.remove(at);
    }
    let (mut probes, notes) = probe_each(&files, read)?;
    let series = own.series_instance_uid.clone();
    // A name the listing leaves out may be a second name of a file in it.
    let listed = at.is_none() && probes.iter().flatten().any(|p| p.sop_instance_uid == own.sop_instance_uid);
    if !listed {
        probes.insert(at.unwrap_or(probes.len()), Some(own));
    }
    let slide = probes.into_iter().flatten().filter(|p| series.is_empty() || p.series_instance_uid == series);
    Ok((slide.collect(), notes))
}

/// The probe of each of `files`, or `None` for one that is no image of a
/// slide, with a note for each of those that is not DICOM at all.
///
/// `head` is what the head of an instance beside them took to read, or 0.
fn probe_each(files: &[PathBuf], head: usize) -> Result<(Vec<Option<SopProbe>>, Vec<Note>)> {
    let mut out = Vec::with_capacity(files.len());
    let mut notes = Vec::new();
    let mut head = head.min(HEAD_HINT_MOST);
    let mut keep = |path: &Path, probed: Result<(SopProbe, usize)>| -> Result<Option<usize>> {
        let (probe, read) = match probed {
            Ok((probe, read)) => (Some(probe), Some(read)),
            // Non-WSI SOP class: skip rather than fail the whole folder, since
            // some folders ship a study header with a different SOP class.
            Err(Error::UnsupportedFormat(_)) => (None, None),
            // A file with the ending and none of the format, such as the
            // `._name.dcm` a Mac leaves beside each file on a drive that
            // cannot hold its attributes, is not the slide's to fail on. An
            // instance that is damaged past its first bytes still fails.
            Err(_) if open_file(path).and_then(|s| parser::has_magic(&*s)).is_ok_and(|dicom| !dicom) => {
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                // One overwritten from its start looks the same, so what is
                // left out is said, but for a Mac's own.
                if !name.starts_with("._") {
                    notes.push(Note::material(format!("The file {name} is left out, as it is not DICOM: it has no \"DICM\" at byte 128")));
                }
                (None, None)
            }
            Err(e) => return Err(e),
        };
        out.push(probe);
        Ok(read)
    };
    let threads = petunia_core::concurrency::inner_parallelism();
    // The first file's head tells how much of the others to read at once,
    // unless the caller knew, and the others are probed concurrently and
    // taken in their order.
    let first = usize::from(head == 0);
    if files.len() > 1 + first && threads > 1 {
        if first == 1 {
            head = keep(&files[0], probe_file_from(&files[0], 0))?.unwrap_or(0).min(HEAD_HINT_MOST);
        }
        let rest = &files[first..];
        let probed = petunia_kernels::pool::map_units(rest.len(), threads.min(rest.len()), |i| probe_file_from(&rest[i], head));
        for (path, probed) in rest.iter().zip(probed) {
            keep(path, probed)?;
        }
    } else {
        for path in files {
            if let Some(read) = keep(path, probe_file_from(path, head))? {
                head = if head == 0 { read } else { head.min(read) }.min(HEAD_HINT_MOST);
            }
        }
    }
    Ok((out, notes))
}

/// Probe a single `*.dcm` file.
///
/// Parses the dataset up to its pixels and pulls out the WSI-specific fields.
/// Returns `UnsupportedFormat` if the SOP class isn't VL Whole Slide
/// Microscopy.
pub fn probe_file(path: impl AsRef<Path>) -> Result<SopProbe> {
    Ok(probe_file_from(path.as_ref(), 0)?.0)
}

/// The most of a file read at once on the word of the file before it.
const HEAD_HINT_MOST: usize = 256 << 10;

/// [`probe_file`], reading `first` bytes of the file to begin with, and
/// returning the bytes its head took to read.
fn probe_file_from(path: &Path, first: usize) -> Result<(SopProbe, usize)> {
    #[cfg(test)]
    tests::PROBED.with_borrow_mut(|p| p.push(path.to_path_buf()));
    let source = open_file(path)?;
    let (dicom, read) = parser::parse_source_keeping_from(source.as_ref(), HEAD_SEQUENCES, first).map_err(|e| match e {
        Error::InvalidFormat(why) => Error::InvalidFormat(format!("{}: {why}", path.display())),
        Error::UnsupportedFormat(why) => Error::UnsupportedFormat(format!("{}: {why}", path.display())),
        e => e,
    })?;
    let mut probe = probe_from_dicom(path, &dicom)?;
    probe.head = Some(Head(Arc::new((source, dicom))));
    Ok((probe, read))
}

/// Build a [`SopProbe`] from an already-parsed [`DicomFile`].
///
/// Useful for tests that hand the probe a synthetic dataset.
pub fn probe_from_dicom(path: &Path, dicom: &DicomFile<'_>) -> Result<SopProbe> {
    let sop_class_uid = string_field(dicom, TAG_SOP_CLASS_UID).unwrap_or_default();
    if sop_class_uid != SOP_CLASS_VL_WHOLE_SLIDE {
        return Err(Error::UnsupportedFormat(format!(
            "DICOM: {} is SOP class {sop_class_uid:?}; \
             petunia-dicom is scoped to VL Whole Slide Microscopy \
             ({SOP_CLASS_VL_WHOLE_SLIDE})",
            path.display()
        )));
    }

    let image_type = string_list_field(dicom, TAG_IMAGE_TYPE).unwrap_or_default();
    let kind = SopKind::from_image_type(&image_type);
    let sop_instance_uid =
        string_field(dicom, TAG_SOP_INSTANCE_UID).unwrap_or_default();
    let series_instance_uid =
        string_field(dicom, TAG_SERIES_INSTANCE_UID).unwrap_or_default();

    let rows = u16_field(dicom, TAG_ROWS).unwrap_or(0) as u32;
    let columns = u16_field(dicom, TAG_COLUMNS).unwrap_or(0) as u32;
    let number_of_frames = int_field(dicom, TAG_NUMBER_OF_FRAMES)
        .unwrap_or(if rows > 0 && columns > 0 { 1 } else { 0 })
        .max(0) as u32;

    let samples_per_pixel = u16_field(dicom, TAG_SAMPLES_PER_PIXEL).unwrap_or(1);
    let bits_allocated = u16_field(dicom, TAG_BITS_ALLOCATED).unwrap_or(8);
    let bits_stored = u16_field(dicom, TAG_BITS_STORED).unwrap_or(bits_allocated);
    let pixel_representation = u16_field(dicom, TAG_PIXEL_REPRESENTATION).unwrap_or(0);
    let planar_configuration = u16_field(dicom, TAG_PLANAR_CONFIGURATION).unwrap_or(0);
    let photometric_interpretation =
        string_field(dicom, TAG_PHOTOMETRIC_INTERPRETATION).unwrap_or_default();

    let total_pixel_matrix_columns =
        u32_field(dicom, TAG_TOTAL_PIXEL_MATRIX_COLUMNS).unwrap_or(0);
    let total_pixel_matrix_rows =
        u32_field(dicom, TAG_TOTAL_PIXEL_MATRIX_ROWS).unwrap_or(0);

    let dimension_organization_type =
        string_field(dicom, TAG_DIMENSION_ORGANIZATION_TYPE).unwrap_or_default();

    let focal_planes = u16_field(dicom, TAG_TOTAL_PIXEL_MATRIX_FOCAL_PLANES)
        .map(u32::from)
        .filter(|v| *v > 0)
        .unwrap_or(1);
    // The sequence is the authority on optical-path *order* (PS3.3
    // C.7.6.17.3 orders frames by its items), so it also settles the
    // count whenever it is present; the scalar is the fallback.
    let optical_path_items = dicom
        .dataset
        .get(&TAG_OPTICAL_PATH_SEQUENCE)
        .and_then(|el| el.as_sequence())
        .map(|items| items.len() as u32)
        .filter(|v| *v > 0);
    let optical_paths = optical_path_items
        .or_else(|| {
            u16_field(dicom, TAG_NUMBER_OF_OPTICAL_PATHS)
                .map(u32::from)
                .filter(|v| *v > 0)
        })
        .unwrap_or(1);
    let optical_path_labels = optical_path_labels(dicom);
    let optical_path_identifiers = optical_path_identifiers(dicom);

    let concatenation_uid = string_field(dicom, TAG_CONCATENATION_UID)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let concatenation_source = string_field(dicom, TAG_CONCATENATION_SOURCE).filter(|s| !s.is_empty());
    let in_concatenation_number = u16_field(dicom, TAG_IN_CONCATENATION_NUMBER).map(u32::from);
    let concatenation_frame_offset = u32_field(dicom, TAG_CONCATENATION_FRAME_OFFSET).unwrap_or(0);

    Ok(SopProbe {
        path: path.to_path_buf(),
        sop_class_uid,
        sop_instance_uid,
        series_instance_uid,
        kind,
        image_type,
        rows,
        columns,
        number_of_frames,
        samples_per_pixel,
        bits_allocated,
        bits_stored,
        pixel_representation,
        planar_configuration,
        photometric_interpretation,
        total_pixel_matrix_columns,
        total_pixel_matrix_rows,
        dimension_organization_type,
        focal_planes,
        optical_paths,
        optical_path_labels,
        optical_path_identifiers,
        concatenation_uid,
        in_concatenation_number,
        concatenation_frame_offset,
        concatenation_source,
        transfer_syntax: dicom.transfer_syntax.clone(),
        head: None,
    })
}

// ---------- Field accessors ---------------------------------------

/// What each optical path calls itself, in sequence order.
///
/// The description is preferred over the identifier because the identifier is
/// frequently `"1"`, `"2"`, which names a channel no better than its index
/// does. See [`SopProbe::optical_path_labels`].
fn optical_path_labels(dicom: &DicomFile<'_>) -> Vec<Option<String>> {
    let Some(items) = dicom
        .dataset
        .get(&TAG_OPTICAL_PATH_SEQUENCE)
        .and_then(|el| el.as_sequence())
    else {
        return Vec::new();
    };
    items
        .iter()
        .map(|item| {
            let text = |tag: u32| {
                item.get(&tag)
                    .and_then(|e| e.as_string())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            };
            text(TAG_OPTICAL_PATH_DESCRIPTION).or_else(|| text(TAG_OPTICAL_PATH_IDENTIFIER))
        })
        .collect()
}

/// Each optical path's identifier, in sequence order. See
/// [`SopProbe::optical_path_identifiers`].
fn optical_path_identifiers(dicom: &DicomFile<'_>) -> Vec<String> {
    dicom
        .dataset
        .get(&TAG_OPTICAL_PATH_SEQUENCE)
        .and_then(|el| el.as_sequence())
        .map(|items| {
            items
                .iter()
                .map(|item| {
                    item.get(&TAG_OPTICAL_PATH_IDENTIFIER)
                        .and_then(|e| e.as_string())
                        .map(|s| s.trim().to_string())
                        .unwrap_or_default()
                })
                .collect()
        })
        .unwrap_or_default()
}

fn string_field(dicom: &DicomFile<'_>, tag: u32) -> Option<String> {
    dicom.dataset.get(&tag).and_then(|el| el.as_string())
}

fn string_list_field(dicom: &DicomFile<'_>, tag: u32) -> Option<Vec<String>> {
    dicom.dataset.get(&tag).and_then(|el| el.as_string_list())
}

fn u16_field(dicom: &DicomFile<'_>, tag: u32) -> Option<u16> {
    dicom.dataset.get(&tag).and_then(|el| el.as_u16())
}

fn u32_field(dicom: &DicomFile<'_>, tag: u32) -> Option<u32> {
    let el = dicom.dataset.get(&tag)?;
    if let Some(v) = el.as_u32() {
        return Some(v);
    }
    // Some sources emit TotalPixelMatrixColumns/Rows as IS instead
    // of UL. Be liberal in what we accept.
    el.as_int().map(|v| v as u32)
}

fn int_field(dicom: &DicomFile<'_>, tag: u32) -> Option<i64> {
    let el = dicom.dataset.get(&tag)?;
    if let Some(v) = el.as_int() {
        return Some(v);
    }
    el.as_u32().map(|v| v as i64).or_else(|| el.as_u16().map(|v| v as i64))
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// The files probed on this thread.
        pub(super) static PROBED: std::cell::RefCell<Vec<PathBuf>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// One explicit-VR element.
    fn el(tag: u32, vr: &[u8; 2], value: &[u8]) -> Vec<u8> {
        let mut v = [((tag >> 16) as u16).to_le_bytes(), (tag as u16).to_le_bytes(), *vr].concat();
        if vr == b"OB" {
            v.extend([0, 0]);
            v.extend((value.len() as u32).to_le_bytes());
        } else {
            v.extend((value.len() as u16).to_le_bytes());
        }
        v.extend(value);
        v
    }

    /// The text elements `of`, each padded to an even length.
    fn text(of: &[(u32, &[u8; 2], &str)]) -> Vec<u8> {
        of.iter().flat_map(|&(tag, vr, value)| el(tag, vr, format!("{value:0$}", value.len().next_multiple_of(2)).as_bytes())).collect()
    }

    /// A level of `size` x `size` RGB pixels in one frame, of slide `series`,
    /// under transfer syntax `syntax`.
    fn level(series: &str, size: u16, syntax: &str) -> Vec<u8> {
        let meta = text(&[(0x0002_0002, b"UI", SOP_CLASS_VL_WHOLE_SLIDE), (0x0002_0010, b"UI", syntax)]);
        let numbers = |of: &[(u32, u16)]| -> Vec<u8> { of.iter().flat_map(|&(tag, value)| el(tag, b"US", &value.to_le_bytes())).collect() };
        [
            vec![0; 128],
            b"DICM".to_vec(),
            el(0x0002_0000, b"UL", &(meta.len() as u32).to_le_bytes()),
            meta,
            text(&[
                (TAG_IMAGE_TYPE, b"CS", "ORIGINAL\\PRIMARY\\VOLUME\\NONE"),
                (TAG_SOP_CLASS_UID, b"UI", SOP_CLASS_VL_WHOLE_SLIDE),
                (TAG_SOP_INSTANCE_UID, b"UI", &format!("{series}.{size}")),
                (TAG_SERIES_INSTANCE_UID, b"UI", series),
                (TAG_DIMENSION_ORGANIZATION_TYPE, b"CS", "TILED_FULL"),
            ]),
            numbers(&[(TAG_SAMPLES_PER_PIXEL, 3)]),
            text(&[(TAG_PHOTOMETRIC_INTERPRETATION, b"CS", "RGB"), (TAG_NUMBER_OF_FRAMES, b"IS", "1")]),
            numbers(&[(TAG_ROWS, size), (TAG_COLUMNS, size), (TAG_BITS_ALLOCATED, 8), (TAG_BITS_STORED, 8)]),
            el(TAG_TOTAL_PIXEL_MATRIX_COLUMNS, b"UL", &u32::from(size).to_le_bytes()),
            el(TAG_TOTAL_PIXEL_MATRIX_ROWS, b"UL", &u32::from(size).to_le_bytes()),
            el(0x7FE0_0010, b"OB", &vec![size as u8; usize::from(size) * usize::from(size) * 3]),
        ]
        .concat()
    }

    const EXPLICIT: &str = "1.2.840.10008.1.2.1";

    /// A folder of its own, gone when the test is.
    struct Folder(PathBuf);

    impl Folder {
        fn new(tag: &str, files: &[(&str, Vec<u8>)]) -> Self {
            let dir = std::env::temp_dir().join(format!("petunia-dicom-series-{tag}-{}", std::process::id()));
            fs::create_dir_all(&dir).unwrap();
            for (name, bytes) in files {
                fs::write(dir.join(name), bytes).unwrap();
            }
            Folder(dir)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// The widths of the levels `path` opens with, and what was noted.
    fn opened(path: &Path) -> Result<(Vec<u32>, Vec<String>)> {
        let scan = crate::Scan::open(path)?.to_scan();
        let image = scan.default_image().unwrap();
        let widths = (0..image.level_count()).map(|i| image.level_info(i).unwrap().width).collect();
        Ok((widths, scan.notes().iter().map(|n| n.message.clone()).collect()))
    }

    /// A file that only has the ending does not stop a slide from opening, by
    /// its folder or by one of its files, and is named unless a Mac left it.
    #[test]
    fn a_file_that_is_not_dicom_is_left_out_of_a_folder() {
        let mac = [&[0, 5, 0x16, 7, 0, 2, 0, 0][..], &[0; 4088]].concat();
        for (tag, stray, noted) in [("mac", ("._base.dcm", mac), false), ("other", ("a.dcm", vec![0; 4096]), true), ("empty", ("a.dcm", Vec::new()), true)] {
            let files = [("base.dcm", level("1.2", 8, EXPLICIT)), ("half.dcm", level("1.2", 4, EXPLICIT)), stray.clone()];
            // Two files beside the stray one are probed on several threads,
            // and one is not.
            for n in [2, 1] {
                let dir = Folder::new(&format!("stray-{tag}-{n}"), &[&files[..n], &files[2..]].concat());
                for path in [dir.0.clone(), dir.0.join("base.dcm")] {
                    let (widths, notes) = opened(&path).unwrap_or_else(|e| panic!("{tag} {}: {e}", path.display()));
                    assert_eq!(widths, [8, 4][..n]);
                    assert_eq!(notes.len(), usize::from(noted), "{notes:?}");
                    assert!(notes.iter().all(|note| note.contains("a.dcm")), "{notes:?}");
                }
                let by_name = opened(&dir.0.join(stray.0)).unwrap_err().to_string();
                assert!(by_name.contains(stray.0) && by_name.contains("DICOM"), "{by_name}");
            }
        }
    }

    #[test]
    fn a_folder_without_a_dicom_file_is_an_error() {
        let dir = Folder::new("none", &[("a.dcm", vec![0; 4096]), ("b.dcm", b"II*\0".to_vec()), ("c.dcm", vec![1; 200])]);
        let why = opened(&dir.0).unwrap_err().to_string();
        assert!(why.contains("no VL Whole Slide Microscopy") && why.contains(dir.0.to_str().unwrap()), "{why}");
    }

    /// An instance cut short may hold a level, so it is not left out, and the
    /// error names it.
    #[test]
    fn a_damaged_instance_still_fails_the_folder() {
        let mut cut = level("1.2", 4, EXPLICIT);
        cut.truncate(300);
        let dir = Folder::new("cut", &[("base.dcm", level("1.2", 8, EXPLICIT)), ("half.dcm", cut)]);
        for path in [dir.0.clone(), dir.0.join("base.dcm")] {
            let why = opened(&path).unwrap_err().to_string();
            assert!(why.contains("half.dcm") && why.contains("truncated"), "{why}");
        }
    }

    /// Opening one file probes each file of its folder once, and finds what
    /// opening the folder finds, in the same order.
    #[test]
    fn a_file_opened_by_name_is_probed_once() {
        let other = level("1.3", 16, EXPLICIT);
        let dir = Folder::new("once", &[("a.dcm", level("1.2", 8, EXPLICIT)), ("b.dcm", level("1.2", 4, EXPLICIT)), ("c.dcm", other), ("d.dcm", level("1.2", 2, EXPLICIT))]);
        let uids = |probes: &[SopProbe]| probes.iter().map(|p| p.sop_instance_uid.clone()).collect::<Vec<_>>();
        petunia_core::concurrency::pin(1, || {
            let mut whole = probe_dir(&dir.0).unwrap();
            whole.retain(|p| p.series_instance_uid == "1.2");
            for name in ["a.dcm", "b.dcm", "d.dcm"] {
                PROBED.take();
                let (probes, notes) = probe_beside(&dir.0, &dir.0.join(name)).unwrap();
                assert_eq!(uids(&probes), uids(&whole), "{name}");
                assert!(notes.is_empty());
                let mut probed = PROBED.take();
                probed.sort();
                assert_eq!(probed, ["a.dcm", "b.dcm", "c.dcm", "d.dcm"].map(|n| dir.0.join(n)), "{name}");
            }
        });
        // A name the listing passes over opens with the rest of its slide.
        fs::rename(dir.0.join("a.dcm"), dir.0.join("a")).unwrap();
        assert_eq!(opened(&dir.0.join("a")).unwrap().0, [8, 4, 2]);
    }

    #[test]
    fn classify_volume_from_third_value() {
        let kind = SopKind::from_image_type(&[
            "DERIVED".into(),
            "PRIMARY".into(),
            "VOLUME".into(),
            "NONE".into(),
        ]);
        assert_eq!(kind, SopKind::Volume);
    }

    #[test]
    fn classify_label_anywhere() {
        let kind = SopKind::from_image_type(&[
            "ORIGINAL".into(),
            "PRIMARY".into(),
            "LABEL".into(),
        ]);
        assert_eq!(kind, SopKind::Label);
    }

    #[test]
    fn classify_overview_in_third_slot() {
        let kind = SopKind::from_image_type(&[
            "DERIVED".into(),
            "PRIMARY".into(),
            "OVERVIEW".into(),
        ]);
        assert_eq!(kind, SopKind::Overview);
    }

    #[test]
    fn classify_thumbnail_anywhere() {
        let kind = SopKind::from_image_type(&[
            "DERIVED".into(),
            "PRIMARY".into(),
            "THUMBNAIL".into(),
        ]);
        assert_eq!(kind, SopKind::Thumbnail);
    }

    #[test]
    fn classify_localizer() {
        let kind = SopKind::from_image_type(&[
            "ORIGINAL".into(),
            "PRIMARY".into(),
            "LOCALIZER".into(),
        ]);
        assert_eq!(kind, SopKind::Localizer);
    }

    #[test]
    fn classify_other_when_role_unknown() {
        let kind = SopKind::from_image_type(&[
            "DERIVED".into(),
            "PRIMARY".into(),
            "MAGIC".into(),
        ]);
        assert_eq!(kind, SopKind::Other);
    }

    #[test]
    fn tile_grid_handles_non_aligned_matrix() {
        let probe = SopProbe {
            path: PathBuf::from("/tmp/x"),
            sop_class_uid: SOP_CLASS_VL_WHOLE_SLIDE.into(),
            sop_instance_uid: "1.2".into(),
            series_instance_uid: "1.2.3".into(),
            kind: SopKind::Volume,
            image_type: vec!["DERIVED".into(), "PRIMARY".into(), "VOLUME".into()],
            rows: 256,
            columns: 256,
            number_of_frames: 12,
            samples_per_pixel: 3,
            bits_allocated: 8,
            bits_stored: 8,
            pixel_representation: 0,
            planar_configuration: 0,
            photometric_interpretation: "YBR_FULL_422".into(),
            total_pixel_matrix_columns: 700, // 700 / 256 -> 3 cols
            total_pixel_matrix_rows: 1000,   // 1000 / 256 -> 4 rows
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
        };
        assert_eq!(probe.tile_cols(), 3);
        assert_eq!(probe.tile_rows(), 4);
    }
}

