// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! OME-XML generation for the writer.
//!
//! The mirror of [`crate::ome_xml`], which reads the subset petunia needs.
//! This writes that same subset plus the pieces other consumers need to make
//! sense of the file. Those are `<TiffData>`, so a reader does not have to
//! infer plane order positionally, and `<Instrument><Objective>`, so the
//! objective magnification survives, since OME-XML is the one OME-family format
//! that can express it.
//!
//! It is built as a string rather than through an XML writer because the
//! document is small, entirely generated, and has no user-controlled structure.
//! Only its *text* is user-controlled, and [`escape`] handles that.

use petunia_core::{MetadataDetail, SampleType};

/// One `<Image>` to describe.
pub struct XmlImage {
    pub name: Option<String>,
    pub size_x: u32,
    pub size_y: u32,
    pub size_z: u32,
    /// Total channels, the OME `SizeC`.
    pub size_c: u32,
    pub size_t: u32,
    /// Samples inside one IFD, 3 for interleaved RGB and 1 for planar
    /// channels.
    pub samples_per_pixel: u32,
    pub sample_type: SampleType,
    /// Physical pixel size in micrometers, `[y, x]`.
    ///
    /// `None` when unknown.
    pub physical_size_um: Option<[f64; 2]>,
    pub physical_size_z_um: Option<f64>,
    /// What the source said about each channel, index-parallel to the
    /// `<Channel>` elements written.
    ///
    /// Empty when the source said nothing, which is the common case for a
    /// brightfield slide. It holds whole descriptions rather than names alone
    /// because a colour is as much a channel's own fact as its name, and
    /// dropping it on write made a round trip lossy.
    pub channels: Vec<petunia_core::ChannelDesc>,
    /// Index of this image's first top-level IFD, and how many it owns.
    pub first_ifd: u32,
    pub plane_count: u32,
}

/// Pack RGB into OME-XML's `Color` attribute.
///
/// The attribute is one RGBA integer, `0xRRGGBBAA`, and the schema types it as
/// signed, so any colour with the top bit of red set comes out negative. It is
/// written signed for that reason, because a reader parsing it as `xsd:int`
/// would otherwise overflow on a value it is entitled to expect.
///
/// Alpha is `0xFF` because a channel the source described is one it meant to be
/// drawn, and `ChannelDesc` carries no opacity to say otherwise.
fn ome_color([r, g, b]: [u8; 3]) -> i32 {
    u32::from_be_bytes([r, g, b, 0xFF]) as i32
}

/// OME pixel-type name for a [`SampleType`].
pub fn pixel_type_name(t: SampleType) -> &'static str {
    match t {
        SampleType::U8 => "uint8",
        SampleType::U16 => "uint16",
        SampleType::U32 => "uint32",
        SampleType::I8 => "int8",
        SampleType::I16 => "int16",
        SampleType::I32 => "int32",
        SampleType::F32 => "float",
        SampleType::F64 => "double",
    }
}

/// Build the OME-XML document embedded in the first IFD's `ImageDescription`.
///
/// `DimensionOrder` is fixed at `XYZCT`, which is the OME default and the order
/// the writer emits IFDs in. It is not configurable because there is nothing to
/// gain. The file is being created, so any order is equally cheap, and a knob
/// would only create a way for the emitted order and the declared order to
/// disagree.
pub fn build(images: &[XmlImage], detail: MetadataDetail, objective_power: Option<f64>) -> String {
    let mut s = String::with_capacity(1024 + images.len() * 512);
    s.push_str(r#"<?xml version="1.0" encoding="UTF-8"?>"#);
    s.push_str(
        "\n<OME xmlns=\"http://www.openmicroscopy.org/Schemas/OME/2016-06\" \
         xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" \
         xsi:schemaLocation=\"http://www.openmicroscopy.org/Schemas/OME/2016-06 \
         http://www.openmicroscopy.org/Schemas/OME/2016-06/ome.xsd\">",
    );

    // NGFF cannot express magnification at all; OME-XML can, so it goes in the
    // standard place rather than a private one.
    let want_rich = detail != MetadataDetail::Minimal;
    if want_rich && let Some(mag) = objective_power.filter(|m| m.is_finite() && *m > 0.0) {
        s.push_str(&format!(
            "\n <Instrument ID=\"Instrument:0\">\
             \n  <Objective ID=\"Objective:0\" NominalMagnification=\"{mag}\"/>\
             \n </Instrument>"
        ));
    }

    for (i, img) in images.iter().enumerate() {
        s.push_str(&format!("\n <Image ID=\"Image:{i}\""));
        if let Some(name) = &img.name {
            s.push_str(&format!(" Name=\"{}\"", escape(name)));
        }
        s.push('>');
        s.push_str(&format!(
            "\n  <Pixels ID=\"Pixels:{i}\" DimensionOrder=\"XYZCT\" Type=\"{ty}\" \
             SizeX=\"{x}\" SizeY=\"{y}\" SizeZ=\"{z}\" SizeC=\"{c}\" SizeT=\"{t}\" \
             Interleaved=\"{inter}\" BigEndian=\"false\" SignificantBits=\"{bits}\"",
            ty = pixel_type_name(img.sample_type),
            x = img.size_x,
            y = img.size_y,
            z = img.size_z,
            c = img.size_c,
            t = img.size_t,
            inter = img.samples_per_pixel > 1,
            bits = img.sample_type.bytes() * 8,
        ));
        if want_rich && let Some([py, px]) = img.physical_size_um {
            s.push_str(&format!(
                " PhysicalSizeX=\"{px}\" PhysicalSizeXUnit=\"\u{b5}m\" \
                 PhysicalSizeY=\"{py}\" PhysicalSizeYUnit=\"\u{b5}m\""
            ));
        }
        if want_rich && let Some(pz) = img.physical_size_z_um.filter(|v| v.is_finite() && *v > 0.0)
        {
            s.push_str(&format!(
                " PhysicalSizeZ=\"{pz}\" PhysicalSizeZUnit=\"\u{b5}m\""
            ));
        }
        s.push('>');

        // One `<Channel>` per addressable channel plane. For interleaved RGB
        // that is a single channel declaring SamplesPerPixel=3, which is how
        // the reader tells "one IFD holding three samples" from "three IFDs".
        let channel_count = (img.size_c / img.samples_per_pixel.max(1)).max(1);
        for ci in 0..channel_count {
            s.push_str(&format!(
                "\n   <Channel ID=\"Channel:{i}:{ci}\" SamplesPerPixel=\"{}\"",
                img.samples_per_pixel
            ));
            if want_rich && let Some(ch) = img.channels.get(ci as usize) {
                if let Some(name) = &ch.label {
                    s.push_str(&format!(" Name=\"{}\"", escape(name)));
                }
                if let Some(rgb) = ch.color {
                    s.push_str(&format!(" Color=\"{}\"", ome_color(rgb)));
                }
            }
            s.push_str("/>");
        }

        // Contiguous IFD run, so one TiffData covers the whole image. The
        // reader ignores this and derives plane order positionally, but every
        // other consumer reads it, and writing it is what makes a multi-image
        // file unambiguous rather than merely conventional.
        s.push_str(&format!(
            "\n   <TiffData IFD=\"{}\" PlaneCount=\"{}\"/>",
            img.first_ifd, img.plane_count
        ));
        s.push_str("\n  </Pixels>\n </Image>");
    }
    s.push_str("\n</OME>\n");
    s
}

/// Escape the five XML metacharacters in attribute text.
///
/// Slide names come from vendor headers and are not sanitised anywhere
/// upstream, so an unescaped `&` in a filename is enough to produce a document
/// no parser will read back.
pub fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            // XML 1.0 forbids most control characters outright; drop them
            // rather than emit a document that cannot be parsed.
            c if (c as u32) < 0x20 && c != '\t' && c != '\n' && c != '\r' => {}
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use petunia_core::ChannelDesc;

    fn rgb_image() -> XmlImage {
        XmlImage {
            name: Some("slide".into()),
            size_x: 1024,
            size_y: 800,
            size_z: 1,
            size_c: 3,
            size_t: 1,
            samples_per_pixel: 3,
            sample_type: SampleType::U8,
            physical_size_um: Some([0.5, 0.25]),
            physical_size_z_um: None,
            channels: Vec::new(),
            first_ifd: 0,
            plane_count: 1,
        }
    }

    #[test]
    fn interleaved_rgb_declares_one_channel_of_three_samples() {
        let xml = build(&[rgb_image()], MetadataDetail::Standard, Some(20.0));
        assert!(xml.contains("SizeC=\"3\""));
        assert!(xml.contains("SamplesPerPixel=\"3\""));
        assert_eq!(xml.matches("<Channel ").count(), 1);
        assert!(xml.contains("Interleaved=\"true\""));
        assert!(xml.contains("NominalMagnification=\"20\""));
        // X and Y physical sizes must not be transposed; the struct is [y, x].
        assert!(xml.contains("PhysicalSizeX=\"0.25\""));
        assert!(xml.contains("PhysicalSizeY=\"0.5\""));
    }

    fn channel(label: Option<&str>, color: Option<[u8; 3]>) -> ChannelDesc {
        ChannelDesc {
            label: label.map(str::to_string),
            color,
            window: None,
            active: true,
        }
    }

    #[test]
    fn planar_channels_get_one_channel_element_each() {
        let img = XmlImage {
            size_c: 4,
            samples_per_pixel: 1,
            channels: vec![
                channel(Some("DAPI"), None),
                channel(None, None),
                channel(None, None),
                channel(None, None),
            ],
            ..rgb_image()
        };
        let xml = build(&[img], MetadataDetail::Standard, None);
        assert_eq!(xml.matches("<Channel ").count(), 4);
        assert!(xml.contains("Name=\"DAPI\""));
        assert!(xml.contains("Interleaved=\"false\""));
    }

    /// The attribute is one RGBA integer and the schema types it signed, so
    /// most colours come out negative. A writer emitting the unsigned value
    /// would overflow any reader parsing it as `xsd:int`.
    #[test]
    fn a_channel_colour_is_written_as_a_signed_rgba_integer() {
        // Red has the top bit set, so it is the negative one; blue is not.
        assert_eq!(ome_color([0xFF, 0x00, 0x00]), -16776961);
        assert_eq!(ome_color([0x00, 0x00, 0xFF]), 65535);

        let img = XmlImage {
            size_c: 1,
            samples_per_pixel: 1,
            channels: vec![channel(Some("DAPI"), Some([0xFF, 0x00, 0x00]))],
            ..rgb_image()
        };
        let xml = build(&[img], MetadataDetail::Standard, None);
        assert!(xml.contains("Color=\"-16776961\""), "{xml}");
    }

    /// Minimal writes structure, so a name or a colour must not appear there.
    #[test]
    fn minimal_omits_channel_names_and_colours() {
        let img = XmlImage {
            size_c: 1,
            samples_per_pixel: 1,
            channels: vec![channel(Some("DAPI"), Some([1, 2, 3]))],
            ..rgb_image()
        };
        let xml = build(&[img], MetadataDetail::Minimal, None);
        assert!(!xml.contains("Name=\"DAPI\""), "{xml}");
        assert!(!xml.contains("Color="), "{xml}");
    }

    /// Minimal must not carry physical scale or magnification, or the tier
    /// means nothing.
    #[test]
    fn minimal_omits_physical_metadata() {
        let xml = build(&[rgb_image()], MetadataDetail::Minimal, Some(40.0));
        assert!(!xml.contains("PhysicalSize"));
        assert!(!xml.contains("NominalMagnification"));
        assert!(xml.contains("SizeX=\"1024\""), "geometry is structural");
    }

    #[test]
    fn multiple_images_get_distinct_ids_and_tiff_data_runs() {
        let a = rgb_image();
        let b = XmlImage {
            name: Some("label".into()),
            first_ifd: 1,
            ..rgb_image()
        };
        let xml = build(&[a, b], MetadataDetail::Standard, None);
        assert!(xml.contains("ID=\"Image:0\""));
        assert!(xml.contains("ID=\"Image:1\""));
        assert!(xml.contains("<TiffData IFD=\"0\""));
        assert!(xml.contains("<TiffData IFD=\"1\""));
    }

    /// A vendor slide name with an ampersand in it is enough to produce a
    /// document nothing can parse, so this is a real gate, not paranoia.
    #[test]
    fn names_are_escaped() {
        let img = XmlImage {
            name: Some("H&E <2020> \"a\"".into()),
            ..rgb_image()
        };
        let xml = build(&[img], MetadataDetail::Standard, None);
        assert!(xml.contains("Name=\"H&amp;E &lt;2020&gt; &quot;a&quot;\""));
        assert!(!xml.contains("H&E"));
    }
}
