// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Annotations from the XML file kept beside an Aperio slide.
//!
//! `slide.xml` holds those of `slide.svs`. Its layers become groups, and each
//! region of a layer an annotation, with its vertices in level 0 pixels.

use std::path::Path;

use petunia_core::annotation::{AnnotationGroup, Annotations, Detail, Shape};
use petunia_core::{Error, Note, Result};
use quick_xml::events::{BytesStart, Event};
use quick_xml::Reader;

/// Read the annotations of the XML file at `path`, drawn over the slide's main
/// image.
///
/// [`petunia_core::Scan::annotations`] reads the file beside the slide. This is
/// for one kept elsewhere.
///
/// # Errors
///
/// [`Error::Io`], naming `path`, when the file cannot be read, and otherwise
/// those of [`parse`].
pub fn read(path: impl AsRef<Path>) -> Result<Annotations> {
    let path = path.as_ref();
    // The kind is kept, as a file that is not there is told by it.
    let xml = std::fs::read(path).map_err(|e| Error::Io(std::io::Error::new(e.kind(), format!("{}: {e}", path.display()))))?;
    parse(&xml)
}

/// The annotations of the slide at `slide`, none when no file is beside it.
///
/// A file of its name that holds something else is not the slide's to answer
/// for, so it is noted.
pub(crate) fn beside(slide: &Path) -> Result<Annotations> {
    let path = slide.with_extension("xml");
    match read(&path) {
        Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => Ok(Annotations::default()),
        Err(Error::UnsupportedFormat(why)) => {
            Ok(Annotations { notes: vec![Note::material(format!("{} is not read: {why}", path.display()))], ..Annotations::default() })
        }
        Err(Error::InvalidFormat(why)) => Err(Error::InvalidFormat(format!("{}: {why}", path.display()))),
        read => read,
    }
}

/// [`read`] for the bytes of such a file.
///
/// # Errors
///
/// [`Error::InvalidFormat`] when `xml` is not well formed, and
/// [`Error::UnsupportedFormat`] when its root is not `<Annotations>`.
pub fn parse(xml: &[u8]) -> Result<Annotations> {
    let text = String::from_utf8_lossy(xml);
    let mut reader = Reader::from_str(text.trim_start_matches('\u{feff}'));
    reader.config_mut().expand_empty_elements = true;
    let mut found = Annotations::default();
    let mut group = AnnotationGroup::default();
    let mut region: Option<Region> = None;
    let mut rooted = false;
    let mut depth = 0u64;
    let (mut unread, mut unsure) = (0u64, 0u64);
    loop {
        let event = reader
            .read_event()
            .map_err(|e| Error::InvalidFormat(format!("annotation XML: at byte {}: {e}", reader.buffer_position())))?;
        match &event {
            Event::Start(_) => depth += 1,
            Event::End(_) => depth -= 1,
            _ => {}
        }
        match event {
            Event::Eof if depth > 0 => return Err(Error::InvalidFormat("annotation XML: it ends inside an element".into())),
            Event::Eof if rooted => break,
            Event::Eof => return Err(Error::InvalidFormat("annotation XML: no <Annotations>".into())),
            Event::Start(e) if !rooted => {
                if e.local_name().as_ref() != b"Annotations" {
                    let root = String::from_utf8_lossy(e.local_name().as_ref()).into_owned();
                    return Err(Error::UnsupportedFormat(format!("annotation XML: its root is <{root}>, not <Annotations>")));
                }
                rooted = true;
            }
            Event::Start(e) => match e.local_name().as_ref() {
                b"Annotation" => group = layer(&e)?,
                b"Attribute" if region.is_none() => {
                    let [name, value] = values(&e, ["Name", "Value"])?;
                    if let (Some(name), Some(value)) = (name, value) {
                        group.properties.insert(name, value);
                    }
                }
                b"Region" => region = Some(Region::new(&e)?),
                b"Vertex" => {
                    if let Some(region) = &mut region {
                        let [x, y] = values(&e, ["X", "Y"])?.map(|v| v.and_then(|v| v.trim().parse().ok()).unwrap_or(f64::NAN));
                        region.vertices.push([x, y]);
                    }
                }
                _ => {}
            },
            Event::End(e) => match e.local_name().as_ref() {
                b"Region" => {
                    if let Some(region) = region.take() {
                        unsure += u64::from(region.is_unsure());
                        unread += u64::from(!region.push_to(&mut group));
                    }
                }
                b"Annotation" => {
                    let mut group = std::mem::take(&mut group);
                    if !group.is_empty() {
                        group.shrink_to_fit();
                        found.groups.push(group);
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }
    if unread > 0 {
        found.notes.push(Note::material(format!("{unread} regions left out have no vertices that can be read")));
    }
    if unsure > 0 {
        found.notes.push(Note::material(format!("{unsure} ellipses are not given by two corners, and are read as polygons through their vertices")));
    }
    Ok(found)
}

/// The values of the attributes `names` of `e`, leaving out blank ones.
fn values<const N: usize>(e: &BytesStart<'_>, names: [&str; N]) -> Result<[Option<String>; N]> {
    let bad = |why: &dyn std::fmt::Display| Error::InvalidFormat(format!("annotation XML: an attribute that cannot be read: {why}"));
    let mut out = [const { None }; N];
    for attribute in e.attributes() {
        let attribute = attribute.map_err(|e| bad(&e))?;
        if let Some(i) = names.iter().position(|name| attribute.key.as_ref() == name.as_bytes()) {
            let value = attribute.unescape_value().map_err(|e| bad(&e))?;
            out[i] = Some(value.into_owned()).filter(|v| !v.trim().is_empty());
        }
    }
    Ok(out)
}

/// The group an `<Annotation>` opens, a layer.
fn layer(e: &BytesStart<'_>) -> Result<AnnotationGroup> {
    let [name, color] = values(e, ["Name", "LineColor"])?;
    // Packed with red in the lowest byte, `0x00BBGGRR`.
    let color = color.and_then(|v| v.trim().parse::<u32>().ok()).map(|v| {
        let [r, g, b, _] = v.to_le_bytes();
        [r, g, b, 255]
    });
    let mut group = AnnotationGroup::default();
    (group.name, group.color, group.image) = (name, color, Some(0));
    Ok(group)
}

/// A `<Region>` read so far.
struct Region {
    /// `Type`, 1 for a rectangle and 2 for an ellipse.
    kind: Option<u32>,
    /// `GeoShape`, a shape's name that some programs add and that then says
    /// what it is.
    name: Option<String>,
    detail: Detail,
    vertices: Vec<[f64; 2]>,
}

impl Region {
    fn new(e: &BytesStart<'_>) -> Result<Self> {
        let [id, kind, name, text, negative] = values(e, ["Id", "Type", "GeoShape", "Text", "NegativeROA"])?;
        let excluded = negative.is_some_and(|v| v.trim() == "1");
        let detail = Detail { id: id.map(Into::into), label: text.map(Into::into), excluded, ..Detail::default() };
        Ok(Region { kind: kind.and_then(|v| v.trim().parse().ok()), name, detail, vertices: Vec::new() })
    }

    /// Whether it is an ellipse whose vertices are not the two corners of its
    /// box, which is the form that says where it is.
    fn is_unsure(&self) -> bool {
        self.name.is_none() && self.kind == Some(2) && self.vertices.len() > 2
    }

    /// Add it to `group`, or return `false` when it has no shape.
    fn push_to(self, group: &mut AnnotationGroup) -> bool {
        let Region { kind, name, detail, mut vertices } = self;
        if vertices.len() > 2 && vertices.first() == vertices.last() {
            vertices.pop();
        }
        match (name.as_deref(), kind, &vertices[..]) {
            (Some("Points"), _, points) => {
                let read = points.iter().filter(|&&p| group.push(Shape::Point, &[p], detail.clone())).count();
                read > 0 && read == points.len()
            }
            (Some("Ellipse"), _, &[top, right, bottom, left]) => group.push(Shape::Ellipse, &[left, right, top, bottom], detail),
            (_, _, &[point]) => group.push(Shape::Point, &[point], detail),
            (_, Some(1), &[[x0, y0], [x1, y1]]) => group.push(Shape::Rectangle, &[[x0, y0], [x1, y0], [x1, y1], [x0, y1]], detail),
            (_, Some(2), &[[x0, y0], [x1, y1]]) => {
                let (x, y) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
                group.push(Shape::Ellipse, &[[x0, y], [x1, y], [x, y0], [x, y1]], detail)
            }
            // Arrows and rulers.
            (_, _, ends @ &[_, _]) => group.push(Shape::Polyline, ends, detail),
            (_, _, vertices) => group.push(Shape::Polygon, vertices, detail),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<Annotations MicronsPerPixel="0.499">
  <Annotation Id="1" Name="Tumour &amp; stroma" ReadOnly="0" LineColor="65280" Visible="1">
    <Attributes><Attribute Name="Description" Id="0" Value="outer edge"/><Attribute Name="Empty" Value=""/></Attributes>
    <Regions>
      <RegionAttributeHeaders><AttributeHeader Id="9999" Name="Region" ColumnWidth="-1"/></RegionAttributeHeaders>
      <Region Id="1" Type="0" Zoom="0.25" Text="nest" NegativeROA="0" Length="10.5"><Attributes/><Vertices>
        <Vertex X="100.5" Y="200" Z="0"/><Vertex X="110" Y="200"/><Vertex X="110" Y="215.25"/><Vertex X="100.5" Y="200"/></Vertices></Region>
      <Region Id="2" Type="0" Text="" NegativeROA="1"><Vertices><Vertex X="102" Y="201"/><Vertex X="104" Y="201"/><Vertex X="104" Y="203"/></Vertices></Region>
      <Region Id="3" Type="1"><Vertices><Vertex X="0" Y="0"/><Vertex X="10" Y="0"/><Vertex X="10" Y="5"/><Vertex X="0" Y="5"/></Vertices></Region>
      <Region Id="4" Type="2"><Vertices><Vertex X="10" Y="20"/><Vertex X="30" Y="50"/></Vertices></Region>
    </Regions><Plots/>
  </Annotation>
  <Annotation Id="2" Name="" LineColor="255"><Regions/></Annotation>
  <Annotation Id="3" LineColor="16711680"><Regions>
      <Region Id="1" Type="3" Text="look"><Vertices><Vertex X="1" Y="2"/><Vertex X="3" Y="4"/></Vertices></Region>
      <Region Id="2" Type="0"><Vertices/></Region>
      <Region Id="3" Type="0"><Vertices><Vertex X="1"/></Vertices></Region>
  </Regions></Annotation>
</Annotations>"#;

    #[test]
    fn layers_become_groups_and_regions_annotations() {
        let found = parse(XML.as_bytes()).unwrap();
        assert_eq!(found.groups.len(), 2, "a layer without regions is left out");
        let (first, second) = (&found.groups[0], &found.groups[1]);
        assert_eq!((first.name.as_deref(), first.color, first.image), (Some("Tumour & stroma"), Some([0, 255, 0, 255]), Some(0)));
        assert_eq!(first.properties.iter().collect::<Vec<_>>(), [(&"Description".to_owned(), &"outer edge".to_owned())]);
        assert_eq!(first.shapes(), [Shape::Polygon, Shape::Polygon, Shape::Polygon, Shape::Ellipse]);
        let points = |i: usize| first.get(i).unwrap().points().collect::<Vec<_>>();
        assert_eq!(points(0), [[100.5, 200.0], [110.0, 200.0], [110.0, 215.25]]);
        assert_eq!(points(2), [[0.0, 0.0], [10.0, 0.0], [10.0, 5.0], [0.0, 5.0]]);
        assert_eq!(first.get(3).unwrap().bounds(), Some([10.0, 20.0, 30.0, 50.0]));
        assert_eq!((first.get(0).unwrap().label(), first.get(1).unwrap().label()), (Some("nest"), None));
        assert_eq!(first.iter().map(|a| a.is_excluded()).collect::<Vec<_>>(), [false, true, false, false]);
        assert_eq!((second.name.as_deref(), second.color, second.shapes()), (None, Some([0, 0, 255, 255]), &[Shape::Polyline][..]));
        assert_eq!(found.notes.len(), 1);
        assert!(found.notes[0].message.starts_with("2 regions left out"), "{:?}", found.notes);
    }

    /// A shape's name says what it is where there is one, and an ellipse given
    /// by other than its corners is not guessed at.
    #[test]
    fn a_named_shape_is_what_it_says() {
        let region = |attributes: &str, vertices: &[[f64; 2]]| {
            let vertices: String = vertices.iter().map(|[x, y]| format!(r#"<Vertex X="{x}" Y="{y}"/>"#)).collect();
            let xml = format!("<Annotations><Annotation><Regions><Region {attributes}><Vertices>{vertices}</Vertices></Region></Regions></Annotation></Annotations>");
            parse(xml.as_bytes()).unwrap()
        };
        let four = [[5.0, 0.0], [10.0, 4.0], [5.0, 8.0], [0.0, 4.0]];
        let points = region(r#"Type="0" GeoShape="Points""#, &four);
        assert_eq!(points.groups[0].shapes(), [Shape::Point; 4]);
        let ellipse = region(r#"Type="0" GeoShape="Ellipse""#, &four);
        assert_eq!(ellipse.groups[0].get(0).unwrap().bounds(), Some([0.0, 0.0, 10.0, 8.0]));
        assert_eq!(ellipse.groups[0].shapes(), [Shape::Ellipse]);
        assert_eq!(region(r#"Type="2" GeoShape="Rectangle""#, &four).notes, []);
        let unsure = region(r#"Type="2""#, &four);
        assert_eq!((unsure.groups[0].shapes(), unsure.notes.len()), (&[Shape::Polygon][..], 1));
        assert_eq!(region(r#"Type="1""#, &four[..2]).groups[0].shapes(), [Shape::Rectangle]);
    }

    #[test]
    fn what_is_no_annotation_file_is_an_error() {
        for bad in ["", "not xml", "<Other/>", "<Annotations><Annotation></Annotations>", "<Annotations><Annotation/>", "<Annotations><Annotation Name=x/></Annotations>"] {
            assert!(parse(bad.as_bytes()).is_err(), "{bad:?}");
        }
        assert_eq!(parse("\u{feff}<Annotations/>".as_bytes()).unwrap(), Annotations::default());
    }

    /// A file that cannot be read is named in the error, whose kind is the
    /// system's, and a slide with no file beside it has no annotations.
    #[test]
    fn a_file_that_cannot_be_read_is_named() {
        let dir = std::env::temp_dir().join(format!("petunia-svs-annotations-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("none.xml");
        let Err(Error::Io(e)) = read(&path) else { panic!("a file that is not there was read") };
        assert_eq!(e.kind(), std::io::ErrorKind::NotFound);
        assert!(e.to_string().contains("none.xml"), "{e}");
        // A folder is there and is no file to read.
        let Err(Error::Io(e)) = read(&dir) else { panic!("a folder was read") };
        assert!(e.kind() != std::io::ErrorKind::NotFound && e.to_string().contains(&dir.display().to_string()), "{e}");
        assert_eq!(beside(&dir.join("none.svs")).unwrap(), Annotations::default());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
