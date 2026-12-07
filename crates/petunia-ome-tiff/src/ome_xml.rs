// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Minimal OME-XML parser, extracting only the fields petunia needs.
//!
//! OME-XML is a rich schema covering Image, Channel, Pixels, Plane, ROI and
//! more, and histology reading needs a strict subset of it. That subset is the
//! list of `<Image>` blocks, each of which maps to a petunia "series", the
//! `<Pixels>` child of each with its size, dimension order, pixel type and
//! physical sizes, and the channel names and counts. This parser ignores
//! everything else.

use std::collections::HashMap;

use petunia_core::{Error, Result};
use quick_xml::events::{BytesStart, Event};
use quick_xml::name::QName;
use quick_xml::Reader;

#[derive(Debug, Clone)]
pub struct OmeImage {
    /// Image `ID` attribute (e.g., `Image:0`).
    ///
    /// Stable across writers.
    pub id: String,
    /// Optional `Name` attribute, used as the series label when present.
    pub name: Option<String>,
    pub pixels: OmePixels,
}

#[derive(Debug, Clone)]
pub struct OmePixels {
    pub size_x: u32,
    pub size_y: u32,
    pub size_z: u32,
    pub size_c: u32,
    pub size_t: u32,
    /// One of `XYZCT`, `XYCZT`, `XYZTC`, `XYTCZ`, `XYCTZ` or `XYTZC`.
    ///
    /// Stored as-is for downstream plane-index arithmetic.
    pub dimension_order: String,
    /// OME pixel type, e.g. `uint8`, `uint16`, `uint32`, `int*`, `float`,
    /// `double`.
    ///
    /// Stored as-is and mapped to a `SampleType` at read time; OME-TIFF is the
    /// arbitrary-dtype reader, so no dtype is rejected here.
    pub pixel_type: String,
    /// µm per pixel in X / Y / Z. `None` when the attribute is absent.
    pub physical_size_x: Option<f64>,
    pub physical_size_y: Option<f64>,
    pub physical_size_z: Option<f64>,
    /// Channel names / metadata, one per `<Channel>` element under `<Pixels>`.
    ///
    /// Optional, and not always present.
    pub channels: Vec<OmeChannel>,
}

#[derive(Debug, Clone, Default)]
pub struct OmeChannel {
    pub id: Option<String>,
    pub name: Option<String>,
    pub samples_per_pixel: Option<u32>,
    /// Display colour as RGB, from the `Color` attribute.
    ///
    /// OME-XML writes it as one 32-bit RGBA integer, and writes it *signed*, so
    /// pure blue with full alpha is `-16776961` rather than `65535`. Both
    /// spellings are accepted; see [`parse_ome_color`].
    pub color: Option<[u8; 3]>,
    /// The fluorophore, from the `Fluor` attribute.
    ///
    /// Separate from `name`, which is a label the acquisition chose. A file can
    /// carry either, both or neither.
    pub fluor: Option<String>,
}

/// Parse OME-XML's `Color` attribute into RGB.
///
/// The value is one RGBA integer packed `0xRRGGBBAA`. The schema types it as
/// `xsd:int`, which is signed, so a writer emitting full alpha produces a
/// negative number for anything with the top bit set. Parsing as `i64` and
/// masking to 32 bits reads both that and the unsigned spelling other writers
/// use.
///
/// Alpha is dropped because [`petunia_core::ChannelDesc`] holds a display
/// colour, and a per-channel opacity is a compositing choice a viewer makes.
pub fn parse_ome_color(s: &str) -> Option<[u8; 3]> {
    let v: i64 = s.trim().parse().ok()?;
    let packed = (v as u32).to_be_bytes();
    Some([packed[0], packed[1], packed[2]])
}

#[derive(Debug, Clone, Default)]
pub struct OmeMetadata {
    pub images: Vec<OmeImage>,
    /// `NominalMagnification` from the first `<Instrument><Objective>`.
    ///
    /// OME-XML *can* carry the objective magnification, where NGFF metadata
    /// has no instrument or objective block of any kind, so OME-TIFF is the one
    /// OME-family format where a magnification target is answerable from
    /// standard metadata. It is frequently absent all the same, since plenty of
    /// writers emit no `<Instrument>` at all.
    pub nominal_magnification: Option<f64>,
    pub raw_length: usize,
}

/// Factor converting an OME-XML `PhysicalSize*Unit` into micrometers.
///
/// The OME default is `µm`, so an absent unit means micrometers. NGFF is the
/// opposite, where an absent unit means the scale is dimensionless. The two
/// formats differ here, so do not "harmonise" them.
///
/// An unrecognised unit returns `None` rather than silently assuming µm. A file
/// declaring `nm` read as micrometers comes out 1000x wrong, which is the kind
/// of error that survives every test.
fn unit_to_um(unit: Option<&str>) -> Option<f64> {
    match unit {
        None => Some(1.0),
        Some("µm") | Some("um") | Some("micrometer") | Some("micron") => Some(1.0),
        Some("nm") | Some("nanometer") => Some(1.0e-3),
        Some("mm") | Some("millimeter") => Some(1.0e3),
        Some("cm") | Some("centimeter") => Some(1.0e4),
        Some("m") | Some("meter") => Some(1.0e6),
        Some("Å") | Some("angstrom") => Some(1.0e-4),
        Some("pm") | Some("picometer") => Some(1.0e-6),
        _ => None,
    }
}

/// Parse an OME-XML payload (the contents of a TIFF `ImageDescription`
/// tag that starts with `<?xml ... <OME ...>` or bare `<OME ...>`).
///
/// Returns a lightweight structured view covering every `<Image>` /
/// `<Pixels>` block. Unknown elements are skipped silently; unknown
/// attributes on known elements are ignored.
pub fn parse(xml: &str) -> Result<OmeMetadata> {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);

    let mut meta = OmeMetadata {
        raw_length: xml.len(),
        ..OmeMetadata::default()
    };

    let mut in_image: Option<OmeImage> = None;
    let mut in_pixels = false;

    loop {
        match reader.read_event() {
            Ok(Event::Eof) => break,
            Ok(Event::Start(e)) | Ok(Event::Empty(e)) => {
                let tag = local_name(&e);
                let attrs = attrs_map(&e)?;
                match tag.as_str() {
                    "Image" => {
                        in_image = Some(OmeImage {
                            id: attrs.get("ID").cloned().unwrap_or_default(),
                            name: attrs.get("Name").cloned(),
                            pixels: OmePixels {
                                size_x: 0,
                                size_y: 0,
                                size_z: 1,
                                size_c: 1,
                                size_t: 1,
                                dimension_order: "XYCZT".into(),
                                pixel_type: "uint8".into(),
                                physical_size_x: None,
                                physical_size_y: None,
                                physical_size_z: None,
                                channels: Vec::new(),
                            },
                        });
                    }
                    "Pixels" if in_image.is_some() => {
                        in_pixels = true;
                        if let Some(img) = in_image.as_mut() {
                            if let Some(v) = attrs.get("SizeX").and_then(|s| s.parse().ok()) {
                                img.pixels.size_x = v;
                            }
                            if let Some(v) = attrs.get("SizeY").and_then(|s| s.parse().ok()) {
                                img.pixels.size_y = v;
                            }
                            if let Some(v) = attrs.get("SizeZ").and_then(|s| s.parse().ok()) {
                                img.pixels.size_z = v;
                            }
                            if let Some(v) = attrs.get("SizeC").and_then(|s| s.parse().ok()) {
                                img.pixels.size_c = v;
                            }
                            if let Some(v) = attrs.get("SizeT").and_then(|s| s.parse().ok()) {
                                img.pixels.size_t = v;
                            }
                            if let Some(v) = attrs.get("DimensionOrder") {
                                img.pixels.dimension_order = v.clone();
                            }
                            if let Some(v) = attrs.get("Type").or_else(|| attrs.get("PixelType"))
                            {
                                img.pixels.pixel_type = v.clone();
                            }
                            // Each PhysicalSize carries its own optional unit and
                            // they need not agree. A value whose unit we don't
                            // recognise is dropped rather than assumed to be
                            // micrometers: guessing here is how an `nm` file
                            // ends up reported 1000x off, forever, silently.
                            for (axis, unit_attr, slot) in [
                                ("PhysicalSizeX", "PhysicalSizeXUnit", 0),
                                ("PhysicalSizeY", "PhysicalSizeYUnit", 1),
                                ("PhysicalSizeZ", "PhysicalSizeZUnit", 2),
                            ] {
                                // A size that is zero, negative or not a
                                // number is no size: it is left unset, as
                                // one that is absent is.
                                let Some(raw) = attrs
                                    .get(axis)
                                    .and_then(|s| s.parse::<f64>().ok())
                                    .filter(|v| v.is_finite() && *v > 0.0)
                                else {
                                    continue;
                                };
                                let Some(factor) =
                                    unit_to_um(attrs.get(unit_attr).map(String::as_str))
                                else {
                                    continue;
                                };
                                let um = raw * factor;
                                match slot {
                                    0 => img.pixels.physical_size_x = Some(um),
                                    1 => img.pixels.physical_size_y = Some(um),
                                    _ => img.pixels.physical_size_z = Some(um),
                                }
                            }
                        }
                    }
                    "Objective" => {
                        if let Some(v) = attrs
                            .get("NominalMagnification")
                            .and_then(|s| s.parse::<f64>().ok())
                            .filter(|v| v.is_finite() && *v > 0.0)
                            && meta.nominal_magnification.is_none()
                        {
                            meta.nominal_magnification = Some(v);
                        }
                    }
                    "Channel" if in_pixels => {
                        if let Some(img) = in_image.as_mut() {
                            let ch = OmeChannel {
                                id: attrs.get("ID").cloned(),
                                name: attrs.get("Name").cloned(),
                                samples_per_pixel: attrs
                                    .get("SamplesPerPixel")
                                    .and_then(|s| s.parse().ok()),
                                color: attrs
                                    .get("Color")
                                    .and_then(|s| parse_ome_color(s)),
                                fluor: attrs.get("Fluor").cloned(),
                            };
                            img.pixels.channels.push(ch);
                        }
                    }
                    _ => {}
                }
            }
            Ok(Event::End(e)) => {
                let tag = local_name_of(e.name());
                match tag.as_str() {
                    "Image" => {
                        if let Some(img) = in_image.take() {
                            meta.images.push(img);
                        }
                    }
                    "Pixels" => {
                        in_pixels = false;
                    }
                    _ => {}
                }
            }
            Err(e) => {
                return Err(Error::InvalidFormat(format!(
                    "OME-XML parse error at byte {}: {e}",
                    reader.buffer_position()
                )));
            }
            _ => {}
        }
    }
    Ok(meta)
}

fn local_name<'a>(e: &'a BytesStart<'a>) -> String {
    local_name_of(e.name())
}

fn local_name_of(q: QName<'_>) -> String {
    let bytes = q.as_ref();
    // Strip namespace prefix if present (e.g., `ome:Image` -> `Image`).
    let name = match bytes.iter().rposition(|&b| b == b':') {
        Some(idx) => &bytes[idx + 1..],
        None => bytes,
    };
    String::from_utf8_lossy(name).into_owned()
}

fn attrs_map<'a>(e: &'a BytesStart<'a>) -> Result<HashMap<String, String>> {
    let mut out = HashMap::new();
    for attr in e.attributes() {
        let attr = attr.map_err(|err| {
            Error::InvalidFormat(format!("OME-XML attribute parse error: {err}"))
        })?;
        let key = String::from_utf8_lossy(attr.key.as_ref()).into_owned();
        let val = attr.unescape_value().map_err(|err| {
            Error::InvalidFormat(format!("OME-XML attribute value error: {err}"))
        })?;
        out.insert(key, val.into_owned());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"<?xml version="1.0"?>
<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
  <Image ID="Image:0" Name="scan_a">
    <Pixels ID="Pixels:0" SizeX="1616" SizeY="4668" SizeZ="1"
            SizeC="3" SizeT="1" DimensionOrder="XYCZT"
            Type="uint8"
            PhysicalSizeX="0.27" PhysicalSizeY="0.27">
      <Channel ID="Channel:0:0" Name="R" SamplesPerPixel="1"/>
      <Channel ID="Channel:0:1" Name="G" SamplesPerPixel="1"/>
      <Channel ID="Channel:0:2" Name="B" SamplesPerPixel="1"/>
    </Pixels>
  </Image>
  <Image ID="Image:1" Name="scan_b">
    <Pixels SizeX="800" SizeY="600" SizeZ="1" SizeC="1" SizeT="1"
            DimensionOrder="XYCZT" Type="uint16"/>
  </Image>
</OME>"#;

    #[test]
    fn parses_images() {
        let m = parse(SAMPLE).unwrap();
        assert_eq!(m.images.len(), 2);
        let a = &m.images[0];
        assert_eq!(a.id, "Image:0");
        assert_eq!(a.name.as_deref(), Some("scan_a"));
        assert_eq!(a.pixels.size_x, 1616);
        assert_eq!(a.pixels.size_y, 4668);
        assert_eq!(a.pixels.size_c, 3);
        assert_eq!(a.pixels.pixel_type, "uint8");
        assert_eq!(a.pixels.channels.len(), 3);
        let b = &m.images[1];
        assert_eq!(b.id, "Image:1");
        assert_eq!(b.pixels.size_c, 1);
        assert_eq!(b.pixels.pixel_type, "uint16");
    }

    /// A physical size that is zero, negative or not a number is left unset,
    /// as an absent one is: published, it would be a pixel size of nothing.
    #[test]
    fn a_physical_size_that_is_no_size_is_left_unset() {
        let xml = |x: &str, y: &str| {
            format!(
                r#"<OME><Image ID="Image:0"><Pixels SizeX="8" SizeY="8" SizeZ="1" SizeC="1" SizeT="1"
                   DimensionOrder="XYCZT" Type="uint8" PhysicalSizeX="{x}" PhysicalSizeY="{y}"/></Image></OME>"#
            )
        };
        let sizes = |x: &str, y: &str| {
            let m = parse(&xml(x, y)).unwrap();
            (m.images[0].pixels.physical_size_x, m.images[0].pixels.physical_size_y)
        };
        assert_eq!(sizes("0.25", "0.5"), (Some(0.25), Some(0.5)));
        assert_eq!(sizes("0", "-1"), (None, None));
        assert_eq!(sizes("NaN", "inf"), (None, None));
        assert_eq!(sizes("0.25", "0"), (Some(0.25), None));
    }
}
