// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Annotations from the Microscopy Bulk Simple Annotations instances beside a
//! slide's own (PS3.3 C.37).
//!
//! Each item of an instance's `AnnotationGroupSequence` becomes a group. Its
//! coordinates are pixels of one instance of the slide, of any level, or
//! millimetres on the glass, and come out in pixels of level 0. They stay in
//! the file's bytes until they are placed, so a group of a million nuclei
//! costs its points and the file they are read from.

use std::path::{Path, PathBuf};

use petunia_core::annotation::{AnnotationGroup, Annotations, Measurement, Shape};
use petunia_core::source::open_file;
use petunia_core::Note;

use crate::error::{Error, Result};
use crate::parser::{self, Dataset, ElementData, Tag};
use crate::series::{self, SopProbe};

/// The SOP class of Microscopy Bulk Simple Annotations.
const SOP_CLASS_BULK_SIMPLE_ANNOTATIONS: &str = "1.2.840.10008.5.1.4.1.1.91.1";

const TAG_REFERENCED_IMAGE_SEQUENCE: Tag = 0x0008_1140;
const TAG_REFERENCED_SOP_INSTANCE_UID: Tag = 0x0008_1155;
const TAG_REFERENCED_FRAME_NUMBER: Tag = 0x0008_1160;
const TAG_FRAME_OF_REFERENCE_UID: Tag = 0x0020_0052;
const TAG_COORDINATE_TYPE: Tag = 0x006A_0001;
const TAG_PIXEL_ORIGIN: Tag = 0x0048_0301;
const TAG_GROUPS: Tag = 0x006A_0002;
const TAG_GROUP_LABEL: Tag = 0x006A_0005;
const TAG_GRAPHIC_TYPE: Tag = 0x0070_0023;
const TAG_ANNOTATION_COUNT: Tag = 0x006A_000C;
const TAG_COMMON_Z: Tag = 0x006A_0010;
const TAG_POINTS_F32: Tag = 0x0066_0016;
const TAG_POINTS_F64: Tag = 0x0066_0022;
const TAG_POINT_INDICES: Tag = 0x0066_0040;
const TAG_DISPLAY_LAB: Tag = 0x0062_000D;
const TAG_MEASUREMENTS: Tag = 0x0066_0121;
const TAG_CONCEPT_NAME: Tag = 0x0040_A043;
const TAG_MEASUREMENT_UNITS: Tag = 0x0040_08EA;
const TAG_MEASUREMENT_VALUES: Tag = 0x0066_0132;
const TAG_FLOATING_POINT_VALUES: Tag = 0x0066_0125;
const TAG_ANNOTATION_INDICES: Tag = 0x006A_0011;
const TAG_CODE_VALUE: Tag = 0x0008_0100;
const TAG_CODE_MEANING: Tag = 0x0008_0104;
const TAG_MATRIX_ORIGIN: Tag = 0x0048_0008;
const TAG_X_OFFSET: Tag = 0x0040_072A;
const TAG_Y_OFFSET: Tag = 0x0040_073A;
const TAG_ORIENTATION: Tag = 0x0048_0102;
const TAG_SHARED_GROUPS: Tag = 0x5200_9229;
const TAG_PIXEL_MEASURES: Tag = 0x0028_9110;
const TAG_PIXEL_SPACING: Tag = 0x0028_0030;

/// Elements whose values stay in the file's bytes.
pub(crate) const BULK: [Tag; 5] =
    [TAG_POINTS_F32, TAG_POINTS_F64, TAG_POINT_INDICES, TAG_FLOATING_POINT_VALUES, TAG_ANNOTATION_INDICES];

/// What the group's own text elements are called among its properties.
const PROPERTIES: [(Tag, &str); 3] = [(0x006A_0006, "description"), (0x006A_0007, "generation_type"), (0x006A_000E, "optical_path")];
/// And its codes, of which the meaning is kept.
const CODES: [(Tag, &str); 2] = [(0x006A_0009, "property_category"), (0x006A_000A, "property_type")];

/// The instances of an opened slide, for annotations to refer to.
#[derive(Debug, Clone)]
pub(crate) struct Slide {
    /// The folder the slide is in.
    pub folder: PathBuf,
    /// The instance that holds level 0.
    pub base: PathBuf,
    pub instances: Vec<Instance>,
}

/// One instance of a slide.
#[derive(Debug, Clone)]
pub(crate) struct Instance {
    uid: Box<str>,
    /// The instance a concatenation it is a piece of was split from, which is
    /// the one that is referred to.
    whole: Option<Box<str>>,
    /// Its image in the scan.
    image: usize,
    /// The pixels of level 0 to one of its own.
    scale: f64,
    /// Its frames' width and height, and how many are in a row, when they are
    /// in row order.
    tiles: Option<(u32, u32, u32)>,
}

impl Instance {
    /// The instance `probe` of image `image`, `scale` level 0 pixels to a pixel.
    pub(crate) fn new(probe: &SopProbe, image: usize, scale: f64) -> Self {
        let in_order = probe.number_of_frames <= 1 || (probe.dimension_organization_type == "TILED_FULL" && probe.concatenation_frame_offset == 0);
        Instance {
            uid: probe.sop_instance_uid.as_str().into(),
            whole: probe.concatenation_source.as_deref().map(Into::into),
            image,
            scale,
            tiles: in_order.then(|| (probe.columns, probe.rows, probe.tile_cols().max(1))),
        }
    }

    /// Where frame `number`, counted from one, starts in the pixel matrix.
    fn frame_origin(&self, number: u32) -> Option<[f64; 2]> {
        let (w, h, across) = self.tiles?;
        let i = number.checked_sub(1)?;
        Some([f64::from(i % across) * f64::from(w), f64::from(i / across) * f64::from(h)])
    }
}

/// The annotations of `slide`, from every annotation instance in its folder.
///
/// # Errors
///
/// When the folder or an annotation instance in it cannot be read.
pub(crate) fn read(slide: &Slide) -> Result<Annotations> {
    let mut files = series::dcm_files(&slide.folder)?;
    files.sort();
    let mut found = Annotations::default();
    for path in files {
        let source = open_file(&path)?;
        if parser::media_storage_class(&*source).as_deref() != Some(SOP_CLASS_BULK_SIMPLE_ANNOTATIONS) {
            continue;
        }
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let at = |e: Error| Error::InvalidFormat(format!("DICOM annotations {name}: {e}"));
        let len = usize::try_from(source.len()).map_err(|_| Error::UnsupportedFormat(format!("DICOM annotations {name}: too large to read")))?;
        let bytes = source.range(0, len)?;
        let file = match parser::parse_in_place(&bytes) {
            Ok(file) => file,
            // Its neighbours are read all the same.
            Err(Error::UnsupportedFormat(why)) => {
                found.notes.push(Note::material(format!("The annotations in {name} are left out, as they cannot be read: {why}")));
                continue;
            }
            Err(e) => return Err(at(e)),
        };
        let (place, image) = match placing(&file.dataset, slide) {
            Ok(placed) => placed,
            Err(why) => {
                found.notes.push(Note::material(format!("The annotations in {name} are left out, as {why}")));
                continue;
            }
        };
        let groups = file.dataset.get(&TAG_GROUPS).and_then(|e| e.as_sequence()).unwrap_or_default();
        for (i, item) in groups.iter().enumerate() {
            match group(item, &bytes, matches!(place, Place::Slide(_))) {
                Ok(mut group) => {
                    group.image = Some(image);
                    if place.apply(&mut group) {
                        found.groups.push(group);
                    } else {
                        found.notes.push(Note::material(format!(
                            "Annotation group {} of {name} is left out, as its points have no place in the image",
                            i + 1
                        )));
                    }
                }
                Err(why) => found.notes.push(Note::material(format!("Annotation group {} of {name} is left out, as {why}", i + 1))),
            }
        }
    }
    Ok(found)
}

/// How the coordinates of an instance become pixels of level 0.
enum Place {
    /// They are pixels of an image that starts at `origin` in its level, which
    /// has `scale` level 0 pixels to one of its own.
    Pixels { origin: [f64; 2], scale: f64 },
    /// They are millimetres on the glass.
    Slide(Glass),
}

impl Place {
    /// Move the points of `group` to pixels of level 0, and say whether they
    /// have a place there. A group that has none is still in the numbers of
    /// its file, which a caller would take for pixels.
    fn apply(&self, group: &mut AnnotationGroup) -> bool {
        match self {
            Place::Pixels { origin, scale } => {
                (*origin, *scale) == ([0.0; 2], 1.0) || group.place(|p| [0, 1].map(|k| (p[k] + origin[k]) * scale))
            }
            Place::Slide(glass) => group.place(|p| glass.pixel(p)),
        }
    }
}

/// Where level 0 lies on the glass.
struct Glass {
    /// The middle of its first pixel, in millimetres.
    origin: [f64; 2],
    /// The pixels to a millimetre, along x and along y, of the column and of
    /// the row.
    pixels: [[f64; 2]; 2],
}

impl Glass {
    /// Read it from the head of the instance at `path`, with its frame of
    /// reference.
    fn read(path: &Path) -> Result<(Option<Self>, Option<String>)> {
        const KEEP: &[Tag] = &[TAG_MATRIX_ORIGIN, TAG_SHARED_GROUPS, TAG_PIXEL_MEASURES];
        let head = parser::parse_source_keeping(&*open_file(path)?, KEEP)?.dataset;
        Ok((Self::of(&head), text(&head, TAG_FRAME_OF_REFERENCE_UID)))
    }

    fn of(head: &Dataset) -> Option<Self> {
        let numbers = |set: &Dataset, tag: Tag| -> Option<Vec<f64>> { set.get(&tag)?.as_string_list()?.iter().map(|v| v.parse().ok()).collect() };
        let start = item(head, TAG_MATRIX_ORIGIN)?;
        let origin = [*numbers(start, TAG_X_OFFSET)?.first()?, *numbers(start, TAG_Y_OFFSET)?.first()?];
        let along = numbers(head, TAG_ORIENTATION).filter(|v| v.len() == 6)?;
        let spacing = numbers(item(item(head, TAG_SHARED_GROUPS)?, TAG_PIXEL_MEASURES)?, TAG_PIXEL_SPACING).filter(|v| v.len() == 2)?;
        // One column on moves along the row's direction, by the distance
        // between columns, which is the second of the two.
        let column = [along[0] * spacing[1], along[1] * spacing[1]];
        let row = [along[3] * spacing[0], along[4] * spacing[0]];
        let det = column[0] * row[1] - row[0] * column[1];
        let pixels = [[row[1] / det, -row[0] / det], [-column[1] / det, column[0] / det]];
        pixels.iter().flatten().chain(&origin).all(|v| v.is_finite()).then_some(Glass { origin, pixels })
    }

    fn pixel(&self, at: [f64; 2]) -> [f64; 2] {
        let [x, y] = [at[0] - self.origin[0], at[1] - self.origin[1]];
        self.pixels.map(|[a, b]| a * x + b * y + 0.5)
    }
}

/// How the coordinates of the annotation instance `set` are placed, and over
/// which image of the scan, or why they cannot be.
fn placing(set: &Dataset, slide: &Slide) -> std::result::Result<(Place, usize), String> {
    let reference = item(set, TAG_REFERENCED_IMAGE_SEQUENCE);
    let uid = reference.and_then(|r| text(r, TAG_REFERENCED_SOP_INSTANCE_UID));
    let instance = slide.instances.iter().find(|i| uid.is_some() && (uid.as_deref() == Some(&*i.uid) || uid.as_deref() == i.whole.as_deref()));
    match text(set, TAG_COORDINATE_TYPE).as_deref() {
        Some("3D") => {
            let (glass, frame) = Glass::read(&slide.base).map_err(|e| e.to_string())?;
            if instance.is_none() && (frame.is_none() || frame != text(set, TAG_FRAME_OF_REFERENCE_UID)) {
                return Err("they are of another slide".into());
            }
            glass.map(|glass| (Place::Slide(glass), 0)).ok_or_else(|| "the slide does not say where on the glass it lies".into())
        }
        Some("2D") => {
            let instance = instance.ok_or("they are of an image that is not in the slide")?;
            let origin = if text(set, TAG_PIXEL_ORIGIN).as_deref() == Some("FRAME") {
                let number = reference.and_then(|r| r.get(&TAG_REFERENCED_FRAME_NUMBER)).and_then(|e| e.as_int()).and_then(|n| u32::try_from(n).ok());
                number.and_then(|n| instance.frame_origin(n)).ok_or("they are of a frame whose place is not known")?
            } else {
                [0.0; 2]
            };
            Ok((Place::Pixels { origin, scale: instance.scale }, instance.image))
        }
        other => Err(format!("their coordinates are of the type {:?}", other.unwrap_or_default())),
    }
}

/// The group an item of the group sequence describes, its coordinates as
/// stored, or why it cannot be read.
fn group(set: &Dataset, file: &[u8], on_glass: bool) -> std::result::Result<AnnotationGroup, String> {
    let kind = text(set, TAG_GRAPHIC_TYPE).unwrap_or_default();
    let shape = match kind.as_str() {
        "POINT" => Shape::Point,
        "POLYLINE" => Shape::Polyline,
        "POLYGON" => Shape::Polygon,
        "ELLIPSE" => Shape::Ellipse,
        "RECTANGLE" => Shape::Rectangle,
        _ => return Err(format!("its shapes are of the kind {kind:?}")),
    };
    let common_z = set.get(&TAG_COMMON_Z).and_then(|e| e.as_bytes()).and_then(|b| b.first_chunk()).map(|b| f64::from_le_bytes(*b));
    let each = if on_glass && common_z.is_none() { 3 } else { 2 };
    let indices = bulk(set, TAG_POINT_INDICES, file);
    let count = set.get(&TAG_ANNOTATION_COUNT).and_then(|e| e.as_u32());
    let (single, double) = (bulk(set, TAG_POINTS_F32, file), bulk(set, TAG_POINTS_F64, file));
    let made = match (single, double) {
        (Some(values), _) => {
            let points: Vec<[f32; 2]> = rows(values, 4 * each)?.map(|row| [0, 4].map(|at| f32::from_le_bytes([row[at], row[at + 1], row[at + 2], row[at + 3]]))).collect();
            let offsets = offsets(shape, points.len(), each, indices, count)?;
            AnnotationGroup::from_f32(shape, points, offsets)
        }
        (None, Some(values)) => {
            let value = |row: &[u8], at: usize| row[at..].first_chunk().map_or(f64::NAN, |b| f64::from_le_bytes(*b));
            let points: Vec<[f64; 2]> = rows(values, 8 * each)?.map(|row| [value(row, 0), value(row, 8)]).collect();
            let offsets = offsets(shape, points.len(), each, indices, count)?;
            AnnotationGroup::from_f64(shape, points, offsets)
        }
        (None, None) => return Err("it has no coordinates".into()),
    };
    let mut group = made.ok_or("its coordinates are not numbers or are not as many as its shapes take")?;
    group.name = text(set, TAG_GROUP_LABEL);
    group.color = set.get(&TAG_DISPLAY_LAB).and_then(|e| e.as_bytes()).and_then(|b| b.first_chunk()).map(display_color);
    for (tag, key) in PROPERTIES {
        if let Some(value) = text(set, tag) {
            group.properties.insert(key.into(), value);
        }
    }
    for (tag, key) in CODES {
        if let Some(value) = item(set, tag).and_then(|code| text(code, TAG_CODE_MEANING)) {
            group.properties.insert(key.into(), value);
        }
    }
    if let Some(z) = common_z {
        group.properties.insert("z_mm".into(), z.to_string());
    }
    for measured in set.get(&TAG_MEASUREMENTS).and_then(|e| e.as_sequence()).unwrap_or_default() {
        group.measurements.extend(measurement(measured, file, group.len()));
    }
    Ok(group)
}

/// `values` in rows of `size` bytes.
fn rows(values: &[u8], size: usize) -> std::result::Result<std::slice::ChunksExact<'_, u8>, String> {
    let rows = values.chunks_exact(size);
    if rows.remainder().is_empty() { Ok(rows) } else { Err("its coordinates are not whole points".into()) }
}

fn whole_numbers(values: &[u8]) -> impl ExactSizeIterator<Item = u32> + '_ {
    values.as_chunks().0.iter().map(|v| u32::from_le_bytes(*v))
}

/// Where the points of each shape start, and the last one's end, of `points`
/// points of `each` coordinates.
fn offsets(shape: Shape, points: usize, each: usize, indices: Option<&[u8]>, count: Option<u32>) -> std::result::Result<Vec<u64>, String> {
    let per = match shape {
        Shape::Point => Some(1),
        Shape::Ellipse | Shape::Rectangle => Some(4),
        _ => None,
    };
    if let Some(per) = per {
        if !points.is_multiple_of(per) {
            return Err("its last shape is not whole".into());
        }
        return Ok((0..=points / per).map(|i| (i * per) as u64).collect());
    }
    let Some(indices) = indices else {
        // One shape has only one place to start, and it has points.
        return match count {
            Some(1) if points > 0 => Ok(vec![0, points as u64]),
            Some(1) => Err("its one shape has no points".into()),
            _ => Err("it does not say where its shapes start".into()),
        };
    };
    // The index of a shape is that of its first coordinate among all of them,
    // counted from one. Some writers count points, which shows where an index
    // is not one a point starts at.
    let each = each as u64;
    let of_values = whole_numbers(indices).all(|i| i > 0 && u64::from(i - 1) % each == 0 && u64::from(i - 1) / each < points as u64);
    let step = if of_values { each } else { 1 };
    let mut offsets = Vec::with_capacity(indices.len() / 4 + 1);
    for i in whole_numbers(indices) {
        let start = u64::from(i).checked_sub(1).map(|i| i / step).filter(|&i| i < points as u64 && offsets.last().is_none_or(|&last| i > last));
        offsets.push(start.ok_or("its shapes do not start one after another")?);
    }
    if offsets.first().is_some_and(|&first| first != 0) || (offsets.is_empty() && points > 0) {
        return Err("its first shape does not start at its first point".into());
    }
    offsets.push(points as u64);
    Ok(offsets)
}

/// The measurement an item of the measurements sequence describes, of the
/// `count` annotations of a group, or `None` when its values do not match them.
fn measurement(set: &Dataset, file: &[u8], count: usize) -> Option<Measurement> {
    let name = item(set, TAG_CONCEPT_NAME).and_then(|code| text(code, TAG_CODE_MEANING))?;
    let unit = item(set, TAG_MEASUREMENT_UNITS).and_then(|code| text(code, TAG_CODE_VALUE));
    let held = item(set, TAG_MEASUREMENT_VALUES)?;
    let read = bulk(held, TAG_FLOATING_POINT_VALUES, file)?.as_chunks().0.iter().map(|v| f32::from_le_bytes(*v));
    let values = match bulk(held, TAG_ANNOTATION_INDICES, file) {
        None => Some(read.collect::<Vec<f32>>()).filter(|values| values.len() == count)?,
        Some(indices) => {
            let indices = whole_numbers(indices);
            if indices.len() != read.len() {
                return None;
            }
            let mut values = vec![f32::NAN; count];
            for (i, value) in indices.zip(read) {
                *values.get_mut((i as usize).checked_sub(1)?)? = value;
            }
            values
        }
    };
    Some(Measurement { name, unit, values })
}

/// The bytes of element `tag` of `set`, which are still in `file`.
fn bulk<'a>(set: &Dataset, tag: Tag, file: &'a [u8]) -> Option<&'a [u8]> {
    let ElementData::Native(at) = &set.get(&tag)?.data else { return None };
    file.get(at.offset..at.offset.checked_add(at.length)?)
}

fn item(set: &Dataset, tag: Tag) -> Option<&Dataset> {
    set.get(&tag)?.as_sequence()?.first()
}

fn text(set: &Dataset, tag: Tag) -> Option<String> {
    set.get(&tag)?.as_string().map(|s| s.trim().to_owned()).filter(|s| !s.is_empty())
}

/// A colour of the PCS (PS3.3 C.10.7.1.1), CIELab under D50 in 16 bits each, as
/// sRGB.
fn display_color(lab: &[u8; 6]) -> [u8; 4] {
    let [l, a, b] = [0, 2, 4].map(|at| f64::from(u16::from_le_bytes([lab[at], lab[at + 1]])) / 65535.0);
    let (l, a, b) = (l * 100.0, a * 255.0 - 128.0, b * 255.0 - 128.0);
    let fy = (l + 16.0) / 116.0;
    let linear = |f: f64| if f > 6.0 / 29.0 { f.powi(3) } else { 3.0 * (6.0f64 / 29.0).powi(2) * (f - 4.0 / 29.0) };
    let (x, y, z) = (0.9642 * linear(fy + a / 500.0), linear(fy), 0.8249 * linear(fy - b / 200.0));
    let encode = |v: f64| {
        let v = v.clamp(0.0, 1.0);
        let v = if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
        (v * 255.0).round() as u8
    };
    [
        encode(3.133_856_1 * x - 1.616_866_7 * y - 0.490_614_6 * z),
        encode(-0.978_768_4 * x + 1.916_141_5 * y + 0.033_454_0 * z),
        encode(0.071_945_3 * x - 0.228_991_4 * y + 1.405_242_7 * z),
        255,
    ]
}

#[cfg(test)]
mod tests {
    use petunia_core::annotation::Coordinates;

    use super::*;

    fn indices(of: &[u32]) -> Vec<u8> {
        of.iter().flat_map(|i| i.to_le_bytes()).collect()
    }

    /// An index counts coordinates, and points only where it cannot be that.
    #[test]
    fn shapes_start_at_the_index_of_their_first_coordinate() {
        let cut = |points, each, of: &[u32]| offsets(Shape::Polygon, points, each, Some(&indices(of)), None);
        assert_eq!(cut(12, 2, &[1, 7, 15]).unwrap(), [0, 3, 7, 12]);
        assert_eq!(cut(12, 3, &[1, 10, 22]).unwrap(), [0, 3, 7, 12]);
        assert_eq!(cut(12, 2, &[1, 4, 8]).unwrap(), [0, 3, 7, 12]);
        assert_eq!(cut(0, 2, &[]).unwrap(), [0]);
        for (points, bad) in [(12, &[0u32, 7][..]), (12, &[3, 7]), (12, &[1, 7, 7]), (12, &[1, 9, 7]), (12, &[1, 27]), (12, &[]), (0, &[1])] {
            assert!(cut(points, 2, bad).is_err(), "{bad:?}");
        }
        assert_eq!(offsets(Shape::Polyline, 5, 2, None, Some(1)).unwrap(), [0, 5]);
        assert!(offsets(Shape::Polyline, 5, 2, None, Some(2)).is_err());
        // One shape without points is no shape.
        for shape in [Shape::Polyline, Shape::Polygon] {
            assert!(offsets(shape, 0, 2, None, Some(1)).is_err());
        }
        assert_eq!(offsets(Shape::Point, 3, 2, None, None).unwrap(), [0, 1, 2, 3]);
        assert_eq!(offsets(Shape::Ellipse, 8, 2, None, None).unwrap(), [0, 4, 8]);
        assert!(offsets(Shape::Rectangle, 7, 2, None, None).is_err());
    }

    #[test]
    fn a_place_on_the_glass_is_a_pixel() {
        // Rows run down the glass and columns towards its label, turned by a
        // quarter, with pixels twice as tall as wide.
        let glass = Glass { origin: [20.0, 40.0], pixels: [[0.0, -1.0 / 0.001], [1.0 / 0.002, 0.0]] };
        let [c, r] = glass.pixel([20.0 + 0.002 * 9.5, 40.0 - 0.001 * 4.0]);
        assert!((c - 4.5).abs() < 1e-6 && (r - 10.0).abs() < 1e-6, "{c} {r}");
    }

    /// Points are moved to pixels of level 0, all of a group or none. A group
    /// whose points have no place there is said to have none, so that it is
    /// left out and not handed on in the numbers of its file.
    #[test]
    fn a_group_without_a_place_in_the_image_is_told_apart() {
        let points = || AnnotationGroup::from_f32(Shape::Point, vec![[1.0, 2.0], [3.0, 4.0]], vec![0, 1, 2]).unwrap();
        let at = |group: &AnnotationGroup| match group.coordinates() {
            Coordinates::F32(points) => points.to_vec(),
            Coordinates::F64(_) => unreachable!(),
        };
        let mut group = points();
        assert!(Place::Pixels { origin: [0.0; 2], scale: 1.0 }.apply(&mut group));
        assert_eq!(at(&group), [[1.0, 2.0], [3.0, 4.0]]);
        assert!(Place::Pixels { origin: [10.0, 20.0], scale: 4.0 }.apply(&mut group));
        assert_eq!(at(&group), [[44.0, 88.0], [52.0, 96.0]]);
        let glass = Glass { origin: [1.0, 2.0], pixels: [[2.0, 0.0], [0.0, 2.0]] };
        let mut group = points();
        assert!(Place::Slide(glass).apply(&mut group));
        assert_eq!(at(&group), [[0.5, 0.5], [4.5, 4.5]]);
        // A level of a slide too large for the numbers of the group.
        for place in [
            Place::Pixels { origin: [0.0; 2], scale: 1e39 },
            Place::Pixels { origin: [f64::NAN, 0.0], scale: 2.0 },
            Place::Slide(Glass { origin: [0.0; 2], pixels: [[1e39, 0.0], [0.0, 1.0]] }),
        ] {
            let mut group = points();
            assert!(!place.apply(&mut group));
            assert_eq!(at(&group), [[1.0, 2.0], [3.0, 4.0]]);
        }
    }

    #[test]
    fn display_colours_come_out_as_srgb() {
        let lab = |l: f64, a: f64, b: f64| {
            let of = [l / 100.0, (a + 128.0) / 255.0, (b + 128.0) / 255.0].map(|v| ((v * 65535.0).round() as u16).to_le_bytes());
            display_color(&[of[0][0], of[0][1], of[1][0], of[1][1], of[2][0], of[2][1]])
        };
        // The corners of sRGB, whose values under D50 are well known.
        for (value, want) in [
            ((100.0, 0.0, 0.0), [255, 255, 255]),
            ((0.0, 0.0, 0.0), [0, 0, 0]),
            ((54.29, 80.81, 69.89), [255, 0, 0]),
            ((87.82, -79.29, 80.99), [0, 255, 0]),
            ((29.57, 68.30, -112.03), [0, 0, 255]),
        ] {
            let got = lab(value.0, value.1, value.2);
            assert!(got.iter().zip(want).all(|(g, w): (&u8, i32)| (i32::from(*g) - w).abs() <= 2), "{value:?}: {got:?}");
        }
    }
}
