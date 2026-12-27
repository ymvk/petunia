// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The graphics drawn over a CZI, from the `Layers` of its metadata.
//!
//! A layer becomes a group for each scene it draws over. Coordinates are stored
//! in pixels from the top left corner of all scenes together, and are given
//! from that of the scene.

use std::collections::{BTreeMap, HashMap};

use petunia_core::annotation::{AnnotationGroup, Annotations, Detail, Shape};
use petunia_core::{Error, Note, Result};
use quick_xml::events::Event;
use quick_xml::Reader;

/// The base-level box of a scene, `[x0, y0, x1, y1]` in the file's own pixels.
pub(crate) type Bounds = [i64; 4];

/// A graphic read so far.
#[derive(Default)]
struct Graphic {
    /// Its element's name.
    kind: String,
    detail: Detail,
    stroke: Option<[u8; 4]>,
    turned: bool,
    /// Each `<Geometry>`, and whether it is of a `<ChildPolygon>`, a hole.
    geometry: Vec<(bool, HashMap<String, String>)>,
}

/// The graphics of the metadata `xml` of an image of `scenes`, in the scan's
/// order.
///
/// # Errors
///
/// [`Error::InvalidFormat`] when the layers are not well formed.
pub(crate) fn read(xml: &str, scenes: &[Bounds]) -> Result<Annotations> {
    let mut found = Annotations::default();
    let layers = xml.find("<Layers>").and_then(|from| Some(&xml[from..from + xml[from..].find("</Layers>")? + "</Layers>".len()]));
    let Some(layers) = layers else { return Ok(found) };

    let mut reader = Reader::from_str(layers);
    reader.config_mut().expand_empty_elements = true;
    // The elements around the one being read, from `Layers` down.
    let mut path: Vec<String> = Vec::new();
    let mut text = String::new();
    let mut name: Option<String> = None;
    let mut groups: BTreeMap<Option<usize>, AnnotationGroup> = BTreeMap::new();
    let mut graphic = Graphic::default();
    let mut left_out: BTreeMap<String, u64> = BTreeMap::new();
    let mut turned = 0u64;
    loop {
        let event = reader
            .read_event()
            .map_err(|e| Error::InvalidFormat(format!("CZI graphics XML: at byte {}: {e}", reader.buffer_position())))?;
        match event {
            Event::Eof => break,
            Event::Start(e) => {
                let tag = String::from_utf8_lossy(e.local_name().as_ref()).into_owned();
                let attribute = |key: &str| {
                    let value = e.try_get_attribute(key).ok()??.unescape_value().ok()?;
                    Some(value.into_owned()).filter(|v| !v.trim().is_empty())
                };
                match path.len() {
                    1 => name = attribute("Name"),
                    3 if path[2] == "Elements" => graphic = Graphic { kind: tag.clone(), detail: Detail { id: attribute("Id").map(Into::into), ..Detail::default() }, ..Graphic::default() },
                    _ if tag == "Geometry" => graphic.geometry.push((path.last().is_some_and(|p| p == "ChildPolygon"), HashMap::new())),
                    _ => {}
                }
                path.push(tag);
                text.clear();
            }
            Event::Text(t) => text.push_str(&String::from_utf8_lossy(&t)),
            Event::GeneralRef(r) => {
                let named = match r.as_ref() {
                    b"amp" => Some('&'),
                    b"lt" => Some('<'),
                    b"gt" => Some('>'),
                    b"quot" => Some('"'),
                    b"apos" => Some('\''),
                    _ => r.resolve_char_ref().ok().flatten(),
                };
                text.push(named.unwrap_or(char::REPLACEMENT_CHARACTER));
            }
            Event::End(_) => {
                let Some(tag) = path.pop() else { break };
                let inside = path.last().map_or("", String::as_str);
                let value = text.trim();
                match (path.len(), inside) {
                    (1, _) => {
                        for (image, mut group) in std::mem::take(&mut groups) {
                            (group.name, group.image) = (name.clone(), image);
                            group.shrink_to_fit();
                            found.groups.push(group);
                        }
                    }
                    (3, "Elements") => {
                        let graphic = std::mem::take(&mut graphic);
                        let (kind, is_turned) = (graphic.kind.clone(), graphic.turned);
                        if place(graphic, scenes, &mut groups) {
                            turned += u64::from(is_turned);
                        } else {
                            *left_out.entry(kind).or_default() += 1;
                        }
                    }
                    (_, "Geometry" | "Attributes") if tag == "Rotation" => graphic.turned |= value.parse::<f64>().is_ok_and(|v| v != 0.0),
                    (_, "Geometry") => {
                        if let Some((_, geometry)) = graphic.geometry.last_mut() {
                            geometry.insert(tag, value.to_owned());
                        }
                    }
                    (5, "Attributes") if tag == "Name" && !value.is_empty() => graphic.detail.label = Some(value.into()),
                    (5, "Attributes") if tag == "Stroke" => graphic.stroke = argb(value),
                    _ => {}
                }
                text.clear();
            }
            _ => {}
        }
    }
    for (kind, count) in left_out {
        // Text laid over the picture by the program, such as a scale bar or the
        // stage position, outlines nothing.
        let message = format!("{count} graphics of the kind {kind} are left out");
        found.notes.push(if kind == "FrequentAnnotations" || kind.contains("Text") { Note::minor(message) } else { Note::material(message) });
    }
    if turned > 0 {
        found.notes.push(Note::material(format!("{turned} graphics are drawn turned, and are read as they were before turning")));
    }
    Ok(found)
}

/// `#AARRGGBB` as RGBA.
fn argb(text: &str) -> Option<[u8; 4]> {
    let hex = text.strip_prefix('#').filter(|h| h.len() == 8 && h.bytes().all(|b| b.is_ascii_hexdigit()))?;
    let [a, r, g, b] = u32::from_str_radix(hex, 16).ok()?.to_be_bytes();
    Some([r, g, b, a])
}

/// Add `graphic` to the group of the scene its middle is in, or return `false`
/// when it has no outline that can be read.
fn place(graphic: Graphic, scenes: &[Bounds], groups: &mut BTreeMap<Option<usize>, AnnotationGroup>) -> bool {
    let Graphic { kind, detail, stroke, geometry, .. } = graphic;
    let Some(outlines) = geometry.iter().map(|(hole, g)| Some((*hole, outline(&kind, g)?))).collect::<Option<Vec<_>>>() else {
        return false;
    };
    // All of a graphic goes where its outer outline is.
    let mut whole = AnnotationGroup::default();
    let bounds = match outlines.first() {
        Some((_, (shape, points))) if whole.push(*shape, points, Detail::default()) => whole.get(0).and_then(|a| a.bounds()),
        _ => None,
    };
    let Some([x0, y0, x1, y1]) = bounds else { return false };
    let corner = [0, 1].map(|k| scenes.iter().map(|b| b[k]).min().unwrap_or(0));
    let middle = [(x0 + x1) / 2.0 + corner[0] as f64, (y0 + y1) / 2.0 + corner[1] as f64];
    let holds = |b: &Bounds| (0..2).all(|k| middle[k] >= b[k] as f64 && middle[k] < b[k + 2] as f64);
    let scene = if scenes.len() == 1 { Some(0) } else { scenes.iter().position(holds) };
    let from = scene.map_or([0.0; 2], |s| [0, 1].map(|k| (scenes[s][k] - corner[k]) as f64));

    let group = groups.entry(scene).or_default();
    for (hole, (shape, mut points)) in outlines {
        points.iter_mut().for_each(|p| *p = [p[0] - from[0], p[1] - from[1]]);
        group.push(shape, &points, Detail { excluded: hole, color: stroke, ..detail.clone() });
    }
    true
}

/// The shape a graphic of `kind` is with `geometry`, and its points.
///
/// The parts its geometry has say how it is placed, and the kind only whether
/// a line closes, so a graphic with a name of its own is read by its parts.
fn outline(kind: &str, geometry: &HashMap<String, String>) -> Option<(Shape, Vec<[f64; 2]>)> {
    let of = |key: &str| geometry.get(key)?.parse::<f64>().ok();
    if let Some(points) = geometry.get("Points") {
        let points = points.split_whitespace().map(|pair| {
            let (x, y) = pair.split_once(',')?;
            Some([x.parse().ok()?, y.parse().ok()?])
        });
        let mut points = points.collect::<Option<Vec<[f64; 2]>>>()?;
        if kind.contains("Polygon") || kind == "ClosedPolyline" {
            if points.len() > 1 && points.first() == points.last() {
                points.pop();
            }
            return Some((Shape::Polygon, points));
        }
        return (kind == "Polyline" || kind == "OpenPolyline").then_some((Shape::Polyline, points));
    }
    if let (Some(x1), Some(y1), Some(x2), Some(y2)) = (of("X1"), of("Y1"), of("X2"), of("Y2")) {
        return Some((Shape::Polyline, vec![[x1, y1], [x2, y2]]));
    }
    if let (Some(x), Some(y)) = (of("CenterX"), of("CenterY")) {
        let (rx, ry) = (of("RadiusX").or_else(|| of("Radius"))?, of("RadiusY").or_else(|| of("Radius"))?);
        return Some((Shape::Ellipse, vec![[x - rx, y], [x + rx, y], [x, y - ry], [x, y + ry]]));
    }
    if kind == "Rectangle" {
        let (x, y, w, h) = (of("Left")?, of("Top")?, of("Width")?, of("Height")?);
        return Some((Shape::Rectangle, vec![[x, y], [x + w, y], [x + w, y + h], [x, y + h]]));
    }
    Some((Shape::Point, vec![[of("X")?, of("Y")?]]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(elements: &str) -> String {
        format!(
            "<ImageDocument><Metadata><Layers><Layer Name=\"Annotation\"><Usage>Annotation</Usage><Elements>{elements}</Elements></Layer>\
             <Layer Name=\"Empty\"><Elements/></Layer></Layers></Metadata></ImageDocument>"
        )
    }

    fn element(kind: &str, id: u32, geometry: &str) -> String {
        format!(
            "<{kind} Id=\"{id}\"><Attributes><Name>{kind} &amp; {id}</Name><Stroke>#80FF8000</Stroke></Attributes><TextElements><TextElement><Name>no</Name>\
             <Position>1,2</Position></TextElement></TextElements><Geometry>{geometry}</Geometry></{kind}>"
        )
    }

    #[test]
    fn graphics_are_read_by_the_parts_of_their_geometry() {
        let xml = document(
            &[
                element("Rectangle", 1, "<Left>10.5</Left><Top>20</Top><Width>4</Width><Height>6</Height>"),
                element("Circle", 2, "<CenterX>50</CenterX><CenterY>60</CenterY><Radius>5</Radius>"),
                element("Ellipse", 3, "<CenterX>50</CenterX><CenterY>60</CenterY><RadiusX>5</RadiusX><RadiusY>2</RadiusY>"),
                element("Line", 4, "<X1>1</X1><Y1>2</Y1><X2>3</X2><Y2>4</Y2>"),
                element("OpenPolyline", 5, "<Points>1,2 3,4 1,2</Points>"),
                element("ClosedPolyline", 6, "<Points>1,2 3,4 5,1 1,2</Points>"),
                element("Point", 7, "<X>7</X><Y>8</Y>"),
                element("Bezier", 8, "<Points>1,2 3,4 5,1</Points>"),
                element("TextBox", 9, "<Left>1</Left><Top>2</Top><Width>3</Width><Height>4</Height>"),
            ]
            .concat(),
        );
        let found = read(&xml, &[[-5, 7, 95, 107]]).unwrap();
        assert_eq!(found.groups.len(), 1);
        let group = &found.groups[0];
        assert_eq!((group.name.as_deref(), group.image), (Some("Annotation"), Some(0)));
        use Shape::*;
        assert_eq!(group.shapes(), [Rectangle, Ellipse, Ellipse, Polyline, Polyline, Polygon, Point]);
        let bounds: Vec<[f64; 4]> = group.iter().take(3).filter_map(|a| a.bounds()).collect();
        assert_eq!(bounds, [[10.5, 20.0, 14.5, 26.0], [45.0, 55.0, 55.0, 65.0], [45.0, 58.0, 55.0, 62.0]]);
        let points = |i: usize| group.get(i).unwrap().points().collect::<Vec<_>>();
        assert_eq!((points(4).len(), points(5).len(), points(6)), (3, 3, vec![[7.0, 8.0]]));
        let detail = group.get(0).unwrap().detail().unwrap();
        assert_eq!((detail.id.as_deref(), detail.label.as_deref(), detail.color), (Some("1"), Some("Rectangle & 1"), Some([255, 128, 0, 128])));
        let notes: Vec<(bool, &str)> = found.notes.iter().map(|n| (n.is_material(), n.message.as_str())).collect();
        assert_eq!(notes, [(true, "1 graphics of the kind Bezier are left out"), (false, "1 graphics of the kind TextBox are left out")]);
    }

    /// A polygon with holes keeps them beside it, and each graphic goes to the
    /// scene it is drawn over, from whose corner it is then counted.
    #[test]
    fn graphics_go_to_the_scene_they_are_drawn_over() {
        let holed = "<MultiPolygon Id=\"1\"><Geometry><Points>200,10 240,10 240,50 200,10</Points></Geometry>\
                     <ChildPolygon><Geometry><Points>220,15 225,15 225,20</Points></Geometry></ChildPolygon></MultiPolygon>";
        let xml = document(&(holed.to_owned() + &element("Point", 2, "<X>5</X><Y>6</Y>") + &element("Point", 3, "<X>150</X><Y>6</Y>")));
        // Two scenes of 100 pixels, 200 apart, the first at (-50, 30).
        let found = read(&xml, &[[150, 30, 250, 130], [-50, 30, 50, 130]]).unwrap();
        let by_scene: Vec<(Option<usize>, usize)> = found.groups.iter().map(|g| (g.image, g.len())).collect();
        assert_eq!(by_scene, [(None, 1), (Some(0), 2), (Some(1), 1)]);
        let points = |g: usize, i: usize| found.groups[g].get(i).unwrap().points().collect::<Vec<_>>();
        assert_eq!(points(1, 0), [[0.0, 10.0], [40.0, 10.0], [40.0, 50.0]]);
        assert_eq!(points(1, 1), [[20.0, 15.0], [25.0, 15.0], [25.0, 20.0]]);
        assert_eq!(found.groups[1].iter().map(|a| a.is_excluded()).collect::<Vec<_>>(), [false, true]);
        assert_eq!((points(2, 0), points(0, 0)), (vec![[5.0, 6.0]], vec![[150.0, 6.0]]));
    }

    #[test]
    fn a_turned_graphic_is_noted() {
        let xml = document(&element("Rectangle", 1, "<Left>1</Left><Top>2</Top><Width>3</Width><Height>4</Height><Rotation>30</Rotation>"));
        assert!(read(&xml, &[[0, 0, 9, 9]]).unwrap().notes[0].message.contains("drawn turned"));
        assert_eq!(read("<ImageDocument/>", &[[0, 0, 9, 9]]).unwrap(), Annotations::default());
        assert!(read("<Layers><Layer></Elements></Layers>", &[[0, 0, 9, 9]]).is_err());
    }
}
