// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The regions of interest of an OME-XML document, as annotations.
//!
//! An `<ROI>` holds a union of shapes and is drawn over every `<Image>` with an
//! `<ROIRef>` to it. Schemas before 2016-06 wrap each shape in a `<Shape>`
//! that holds what every kind has in common, where later ones put that on the
//! shape itself. Both are read.

use std::collections::{BTreeMap, HashMap, HashSet};

use petunia_core::annotation::{AnnotationGroup, Annotations, Detail, Shape};
use petunia_core::{Error, Note, Result};
use quick_xml::events::Event;
use quick_xml::Reader;

use crate::ome_xml::{attrs_map, local_name_of};

type Attributes = HashMap<String, String>;

/// The image of a scan that an `<Image>` became.
#[derive(Debug, Clone)]
pub(crate) struct Target {
    /// Its place among the document's images.
    pub xml: usize,
    /// The timepoints, focal planes and channel planes it has of those the
    /// document declares, or `None` for all of them.
    pub kept: Option<[Vec<u32>; 3]>,
    /// Its channel planes, and the samples of each.
    pub channels: (u32, u32),
}

impl Target {
    /// Put the plane of `detail` in the image's own terms, or return `false`
    /// when the image does not have it.
    fn place(&self, detail: &mut Detail) -> bool {
        if let Some(kept) = &self.kept {
            for (at, kept) in [&mut detail.t, &mut detail.z, &mut detail.c].into_iter().zip(kept) {
                if let Some(i) = at {
                    let Ok(place) = kept.binary_search(i) else { return false };
                    *i = place as u32;
                }
            }
        }
        let (planes, samples) = self.channels;
        detail.c = detail.c.filter(|_| planes > 1).and_then(|c| c.checked_mul(samples));
        true
    }
}

/// Call `at` with each element's name and attributes where it starts, and with
/// its name alone where it ends.
fn walk(xml: &str, mut at: impl FnMut(&str, Option<Attributes>)) -> Result<()> {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().expand_empty_elements = true;
    let mut depth = 0u64;
    loop {
        match reader.read_event() {
            Ok(Event::Eof) if depth > 0 => return Err(Error::InvalidFormat("OME-XML ends inside an element".into())),
            Ok(Event::Eof) => return Ok(()),
            Ok(Event::Start(e)) => {
                depth += 1;
                at(&local_name_of(e.name()), Some(attrs_map(&e)?));
            }
            Ok(Event::End(e)) => {
                depth -= 1;
                at(&local_name_of(e.name()), None);
            }
            Ok(_) => {}
            Err(e) => {
                return Err(Error::InvalidFormat(format!("OME-XML parse error at byte {}: {e}", reader.buffer_position())));
            }
        }
    }
}

/// The images each ROI is drawn over, as places in `targets`, and the number
/// of images the document has.
fn references(xml: &str, targets: &[Target]) -> Result<(HashMap<String, Vec<usize>>, usize)> {
    let mut over: HashMap<String, Vec<usize>> = HashMap::new();
    let mut images = 0;
    let mut image: Option<usize> = None;
    let mut seen: HashSet<String> = HashSet::new();
    walk(xml, |tag, attributes| match (tag, attributes) {
        ("Image", Some(_)) => {
            image = targets.iter().position(|target| target.xml == images);
            images += 1;
            seen.clear();
        }
        ("Image", None) => image = None,
        ("ROIRef", Some(mut attributes)) => {
            if let (Some(image), Some(id)) = (image, attributes.remove("ID"))
                && seen.insert(id.clone())
            {
                over.entry(id).or_default().push(image);
            }
        }
        _ => {}
    })?;
    Ok((over, images))
}

/// A shape read so far.
struct Pending {
    /// The element that ends it.
    outer: String,
    kind: Option<String>,
    attributes: Attributes,
    transform: Option<[f64; 6]>,
}

/// The `<ROI>` being read.
struct Roi {
    id: Option<Box<str>>,
    name: Option<Box<str>>,
    /// The images it is drawn over, `None` standing for one the document does
    /// not name.
    over: Vec<Option<usize>>,
}

const KINDS: [&str; 8] = ["Rectangle", "Ellipse", "Point", "Line", "Polyline", "Polygon", "Label", "Mask"];

/// The annotations of the document `xml`, whose images became `targets` in the
/// scan's order.
///
/// # Errors
///
/// [`Error::InvalidFormat`] when `xml` is not well formed.
pub(crate) fn read(xml: &str, targets: &[Target]) -> Result<Annotations> {
    if !xml.contains("ROI") {
        return Ok(Annotations::default());
    }
    let (references, images) = references(xml, targets)?;
    let mut groups: BTreeMap<Option<usize>, AnnotationGroup> = BTreeMap::new();
    let (mut masks, mut unread, mut elsewhere) = (0u64, 0u64, 0u64);
    let mut roi: Option<Roi> = None;
    let mut pending: Option<Pending> = None;
    let boxed = |text: Option<String>| text.filter(|t| !t.trim().is_empty()).map(String::into_boxed_str);

    walk(xml, |tag, attributes| match attributes {
        Some(mut attributes) if tag == "ROI" => {
            let id = attributes.remove("ID");
            let over = match id.as_ref().and_then(|id| references.get(id)) {
                Some(over) => over.iter().copied().map(Some).collect(),
                // A document of one image needs no word on which it is.
                None if images == 1 && targets.len() == 1 => vec![Some(0)],
                None => vec![None],
            };
            roi = Some(Roi { id: boxed(id), name: boxed(attributes.remove("Name")), over });
            pending = None;
        }
        Some(attributes) if roi.is_some() => {
            let kind = KINDS.contains(&tag).then(|| tag.to_owned());
            if let Some(shape) = &mut pending {
                if tag == "Transform" {
                    let of = |key: &str| attributes.get(key).and_then(|v| v.trim().parse::<f64>().ok());
                    // One that cannot be read leaves the shape without a place.
                    shape.transform = Some(["A00", "A01", "A02", "A10", "A11", "A12"].map(|key| of(key).unwrap_or(f64::NAN)));
                } else if kind.is_some() {
                    shape.kind = kind;
                    shape.attributes.extend(attributes);
                }
            } else if tag == "Shape" || kind.is_some() {
                pending = Some(Pending { outer: tag.to_owned(), kind, attributes, transform: None });
            }
        }
        None if tag == "ROI" => roi = None,
        None => {
            let (Some(shape), Some(roi)) = (pending.take_if(|shape| shape.outer == tag), &roi) else { return };
            if shape.kind.as_deref() == Some("Mask") {
                masks += 1;
                return;
            }
            let Some((kind, points)) = outline(&shape) else {
                unread += 1;
                return;
            };
            for &image in &roi.over {
                let mut detail = detail(&shape.attributes, roi);
                if image.is_some_and(|image| !targets[image].place(&mut detail)) {
                    elsewhere += 1;
                } else if !groups.entry(image).or_default().push(kind, &points, detail) {
                    unread += 1;
                }
            }
        }
        _ => {}
    })?;

    let mut annotations = Annotations::default();
    for (image, mut group) in groups {
        if group.is_empty() {
            continue;
        }
        if image.is_none() {
            annotations.notes.push(Note::material(format!("{} shapes are in regions no image refers to", group.len())));
        }
        group.image = image;
        group.shrink_to_fit();
        annotations.groups.push(group);
    }
    for (count, why) in [
        (masks, "are masks, which are not read"),
        (unread, "have no outline that can be read"),
        (elsewhere, "are on planes that are not there"),
    ] {
        if count > 0 {
            annotations.notes.push(Note::material(format!("{count} shapes left out {why}")));
        }
    }
    Ok(annotations)
}

fn detail(attributes: &Attributes, roi: &Roi) -> Detail {
    let text = attributes.get("Text").filter(|t| !t.trim().is_empty());
    let plane = |key: &str| attributes.get(key).and_then(|v| v.trim().parse().ok());
    // One signed 32-bit integer packed as RGBA. Some writers leave it unsigned.
    let color = |key: &str| attributes.get(key).and_then(|v| v.trim().parse::<i64>().ok()).map(|v| (v as u32).to_be_bytes());
    Detail {
        id: roi.id.clone(),
        label: text.map(|t| t.as_str().into()).or_else(|| roi.name.clone()),
        color: color("StrokeColor").or_else(|| color("FillColor")),
        t: plane("TheT"),
        z: plane("TheZ"),
        c: plane("TheC"),
        excluded: false,
    }
}

/// What `shape` is and where its points are, or `None` when it does not say.
fn outline(shape: &Pending) -> Option<(Shape, Vec<[f64; 2]>)> {
    let of = |key: &str| shape.attributes.get(key)?.trim().parse::<f64>().ok();
    let along = || {
        let points = shape.attributes.get("Points")?.split_whitespace().map(|pair| {
            let (x, y) = pair.split_once(',')?;
            Some([x.parse().ok()?, y.parse().ok()?])
        });
        points.collect::<Option<Vec<[f64; 2]>>>()
    };
    let (kind, mut points) = match shape.kind.as_deref()? {
        "Point" | "Label" => (Shape::Point, vec![[of("X")?, of("Y")?]]),
        "Line" => (Shape::Polyline, vec![[of("X1")?, of("Y1")?], [of("X2")?, of("Y2")?]]),
        "Polyline" => (Shape::Polyline, along()?),
        "Polygon" => {
            let mut points = along()?;
            if points.len() > 1 && points.first() == points.last() {
                points.pop();
            }
            (Shape::Polygon, points)
        }
        "Rectangle" => {
            let (x, y, w, h) = (of("X")?, of("Y")?, of("Width")?, of("Height")?);
            (Shape::Rectangle, vec![[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
        }
        "Ellipse" => {
            let (x, y, rx, ry) = (of("X")?, of("Y")?, of("RadiusX")?, of("RadiusY")?);
            (Shape::Ellipse, vec![[x - rx, y], [x + rx, y], [x, y - ry], [x, y + ry]])
        }
        _ => return None,
    };
    if let Some([a00, a01, a02, a10, a11, a12]) = shape.transform {
        points.iter_mut().for_each(|[x, y]| (*x, *y) = (a00 * *x + a01 * *y + a02, a10 * *x + a11 * *y + a12));
    }
    Some((kind, points))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn whole(xml: usize) -> Target {
        Target { xml, kept: None, channels: (4, 1) }
    }

    fn points(group: &AnnotationGroup, i: usize) -> Vec<[f64; 2]> {
        group.get(i).unwrap().points().collect()
    }

    #[test]
    fn every_kind_of_shape_is_read() {
        let xml = r#"<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"><Image ID="Image:0"><ROIRef ID="ROI:0"/></Image>
          <ROI ID="ROI:0" Name="nest"><Union>
            <Rectangle ID="Shape:0" X="1" Y="2" Width="10" Height="20.5" StrokeColor="-16776961" TheZ="1" TheC="2"/>
            <Ellipse ID="Shape:1" X="50" Y="60" RadiusX="5" RadiusY="3" FillColor="16711935"/>
            <Point ID="Shape:2" X="7.25" Y="8" Text="a &lt; b"/>
            <Line ID="Shape:3" X1="0" Y1="1" X2="2" Y2="3"/>
            <Polyline ID="Shape:4" Points="0,0 1,2
              3,5"/>
            <Polygon ID="Shape:5" Points="0,0 4,0 4,4 0,0"><Transform A00="2" A10="0" A01="0" A11="3" A02="10" A12="20"/></Polygon>
            <Label ID="Shape:6" X="9" Y="9" Text="here"/>
            <Mask ID="Shape:7" X="0" Y="0" Width="8" Height="8"><BinData Length="1">AA==</BinData></Mask>
            <Polygon ID="Shape:8" Points="points[1,2, 3,4]"/>
          </Union></ROI></OME>"#;
        let found = read(xml, &[whole(0)]).unwrap();
        let group = &found.groups[0];
        assert_eq!((found.groups.len(), group.image, group.len()), (1, Some(0), 7));
        use Shape::*;
        assert_eq!(group.shapes(), [Rectangle, Ellipse, Point, Polyline, Polyline, Polygon, Point]);
        assert_eq!(points(group, 0), [[1.0, 2.0], [11.0, 2.0], [11.0, 22.5], [1.0, 22.5]]);
        assert_eq!(points(group, 1), [[45.0, 60.0], [55.0, 60.0], [50.0, 57.0], [50.0, 63.0]]);
        assert_eq!(points(group, 2), [[7.25, 8.0]]);
        assert_eq!(points(group, 3), [[0.0, 1.0], [2.0, 3.0]]);
        assert_eq!(points(group, 4), [[0.0, 0.0], [1.0, 2.0], [3.0, 5.0]]);
        assert_eq!(points(group, 5), [[10.0, 20.0], [18.0, 20.0], [18.0, 32.0]]);
        let detail = |i: usize| group.get(i).unwrap().detail().unwrap().clone();
        assert_eq!((detail(0).t, detail(0).z, detail(0).c), (None, Some(1), Some(2)));
        assert_eq!((detail(0).color, detail(1).color), (Some([255, 0, 0, 255]), Some([0, 255, 0, 255])));
        assert_eq!((detail(0).label.as_deref(), detail(2).label.as_deref()), (Some("nest"), Some("a < b")));
        assert_eq!(detail(6).id.as_deref(), Some("ROI:0"));
        let notes: Vec<&str> = found.notes.iter().map(|n| n.message.as_str()).collect();
        assert_eq!(notes, ["1 shapes left out are masks, which are not read", "1 shapes left out have no outline that can be read"]);
    }

    /// The form of the schemas before 2016-06.
    #[test]
    fn shapes_wrapped_in_a_shape_are_read() {
        let xml = r#"<ome:OME><ome:Image><ome:ROIRef ID="R"/></ome:Image><ome:ROI ID="R"><ome:Union>
            <ome:Shape ID="Shape:0" StrokeColor="-1" TheT="3" Text="old"><ome:Transform A00="1" A10="0" A01="0" A11="1" A02="5" A12="0"/><ome:Rectangle X="1" Y="2" Width="3" Height="4"/></ome:Shape>
            <ome:Shape ID="Shape:1"><ome:Point X="1" Y="2"/></ome:Shape>
          </ome:Union></ome:ROI></ome:OME>"#;
        let found = read(xml, &[whole(0)]).unwrap();
        let group = &found.groups[0];
        assert_eq!(points(group, 0), [[6.0, 2.0], [9.0, 2.0], [9.0, 6.0], [6.0, 6.0]]);
        let detail = group.get(0).unwrap().detail().unwrap();
        assert_eq!((detail.t, detail.color, detail.label.as_deref()), (Some(3), Some([255; 4]), Some("old")));
        assert_eq!(points(group, 1), [[1.0, 2.0]]);
        assert!(found.notes.is_empty(), "{:?}", found.notes);
    }

    /// A region goes to each image that refers to it, on the planes the image
    /// has, and one no image refers to belongs to none.
    #[test]
    fn regions_go_to_the_images_that_refer_to_them() {
        let xml = r#"<OME><Image><ROIRef ID="A"/><ROIRef ID="A"/></Image><Image/><Image><ROIRef ID="A"/><ROIRef ID="B"/></Image>
          <ROI ID="A"><Union><Point X="1" Y="1" TheT="2" TheC="3"/></Union></ROI>
          <ROI ID="B"><Union><Point X="2" Y="2" TheT="1"/><Point X="3" Y="3"/></Union></ROI>
          <ROI ID="C"><Union><Point X="4" Y="4"/></Union></ROI></OME>"#;
        // The scan has the third image first, and of its planes some.
        let third = Target { xml: 2, kept: Some([vec![0, 2], vec![0], vec![1, 3]]), channels: (2, 3) };
        let first = Target { xml: 0, kept: None, channels: (1, 3) };
        let found = read(xml, &[third, first]).unwrap();
        let by_image: Vec<(Option<usize>, usize)> = found.groups.iter().map(|g| (g.image, g.len())).collect();
        assert_eq!(by_image, [(None, 1), (Some(0), 2), (Some(1), 1)]);
        let plane = |g: usize, i: usize| found.groups[g].get(i).unwrap().detail().map(|d| (d.t, d.c));
        assert_eq!(plane(1, 0), Some((Some(1), Some(3))));
        assert_eq!(points(&found.groups[1], 1), [[3.0, 3.0]]);
        assert_eq!(plane(2, 0), Some((Some(2), None)), "the one channel plane is the whole image");
        let notes: Vec<&str> = found.notes.iter().map(|n| n.message.as_str()).collect();
        assert_eq!(notes, ["1 shapes are in regions no image refers to", "1 shapes left out are on planes that are not there"]);
    }

    #[test]
    fn a_document_of_one_image_needs_no_reference() {
        let found = read(r#"<OME><Image/><ROI ID="A"><Union><Point X="1" Y="1"/></Union></ROI></OME>"#, &[whole(0)]).unwrap();
        assert_eq!(found.groups[0].image, Some(0));
        assert!(read("<OME><Image/><ROI ID=\"A\"><Union></OME>", &[whole(0)]).is_err());
        assert!(read("<OME><Image/><ROI ID=\"A\"><Union/></ROI>", &[whole(0)]).is_err());
        assert_eq!(read("<OME><Image/></OME>", &[whole(0)]).unwrap(), Annotations::default());
    }
}
