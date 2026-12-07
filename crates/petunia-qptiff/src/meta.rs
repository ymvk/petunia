// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The `<PerkinElmer-QPI-ImageDescription>` block every qptiff IFD carries.
//!
//! Every IFD carries its own copy, and each copy says what that IFD is.
//!
//! ```text
//! <PerkinElmer-QPI-ImageDescription>
//!   <ImageType>FullResolution</ImageType>       role: also ReducedResolution,
//!   <Name>DAPI</Name>                           Thumbnail, Overview, Label
//!   <Color>0,0,255</Color>
//!   <Objective>10x</Objective>
//!   <ScanProfile> ... </ScanProfile>            base IFD only, and large
//! </PerkinElmer-QPI-ImageDescription>
//! ```
//!
//! # Only the top level is read
//!
//! The base IFD's copy embeds a `<ScanProfile>` describing the whole
//! acquisition, kilobytes of it, full of `<Name>` elements belonging to
//! filters, bands and protocols. A naive search for `<Name>` finds one of those
//! on about half the files. [`Qpi::parse`] therefore reads only the direct
//! children of the root, cutting the document at `<ScanProfile`, since every
//! field this reader needs precedes it. The two values wanted from inside the
//! profile are pulled out separately, by exact path.
//!
//! There is no XML parser dependency. This needs the text of a dozen named
//! elements out of one document, and a parser would be the largest dependency
//! in the crate.

use std::collections::BTreeMap;

/// Text of the direct child elements of the QPI root, plus the two values this
/// reader needs from inside `<ScanProfile>`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Qpi {
    fields: BTreeMap<String, String>,
    /// The nominal pixel size the operator configured, present only on the base
    /// IFD, from `ScanProfile/root/ScanResolution/PixelSizeMicrons`.
    pub nominal_mpp: Option<f64>,
    /// The effective magnification, which differs from `<Objective>`, from
    /// `ScanProfile/root/ScanResolution/Magnification`.
    ///
    /// See [`Qpi::objective_power`].
    pub magnification: Option<f64>,
}

/// The role one IFD declares in its `<ImageType>` element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageType {
    FullResolution,
    ReducedResolution,
    Thumbnail,
    Overview,
    Label,
    Other,
}

/// The marker that identifies a qptiff.
pub const ROOT: &str = "PerkinElmer-QPI-ImageDescription";

impl Qpi {
    /// Whether this `ImageDescription` is a qptiff block.
    pub fn is_qptiff(description: &str) -> bool {
        description.contains(ROOT)
    }

    pub fn parse(description: &str) -> Self {
        // Direct children only - see the module docs on why `<ScanProfile>` is
        // cut rather than descended into.
        let head = description
            .split("<ScanProfile")
            .next()
            .unwrap_or(description);
        let mut fields = BTreeMap::new();
        for (k, v) in elements(head) {
            fields.entry(k).or_insert(v);
        }
        // These two live one path deep and are read by that path, not by name
        // anywhere in the document.
        let profile = section(description, "ScanResolution")
            .or_else(|| section(description, "MsiResolution"));
        let sub = |k: &str| {
            profile.as_deref().and_then(|p| {
                elements(p)
                    .into_iter()
                    .find(|(n, _)| n == k)
                    .map(|(_, v)| v)
            })
        };
        let nominal_mpp = sub("PixelSizeMicrons").and_then(|v| v.parse::<f64>().ok());
        let magnification = sub("Magnification").and_then(|v| v.parse::<f64>().ok());
        Qpi {
            fields,
            nominal_mpp,
            magnification,
        }
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.fields
            .get(key)
            .map(String::as_str)
            .filter(|s| !s.is_empty())
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.fields.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }

    pub fn image_type(&self) -> ImageType {
        match self.get("ImageType").unwrap_or("") {
            "FullResolution" => ImageType::FullResolution,
            "ReducedResolution" => ImageType::ReducedResolution,
            "Thumbnail" => ImageType::Thumbnail,
            "Overview" => ImageType::Overview,
            "Label" => ImageType::Label,
            _ => ImageType::Other,
        }
    }

    /// Channel name, e.g. `DAPI`.
    ///
    /// Absent on a brightfield slide, which has one RGB band rather than named
    /// channels.
    pub fn channel_name(&self) -> Option<&str> {
        self.get("Name")
    }

    /// Channel display colour from `<Color>r,g,b</Color>`.
    pub fn channel_color(&self) -> Option<[u8; 3]> {
        let raw = self.get("Color")?;
        let mut it = raw.split(',').map(|p| p.trim().parse::<u8>());
        match (it.next(), it.next(), it.next(), it.next()) {
            (Some(Ok(r)), Some(Ok(g)), Some(Ok(b)), None) => Some([r, g, b]),
            _ => None,
        }
    }

    /// True when the acquisition was fluorescence rather than brightfield.
    ///
    /// Read from `<ScanProfile>`'s `<Mode>` (`im_Fluorescence` /
    /// `im_Brightfield`) when present, and otherwise inferred from the presence
    /// of a channel name, which a brightfield IFD does not carry.
    pub fn is_fluorescence(&self, description: &str) -> bool {
        match section(description, "Mode").as_deref().map(str::trim) {
            Some("im_Fluorescence") => true,
            Some("im_Brightfield") => false,
            _ => self.channel_name().is_some(),
        }
    }

    /// Effective magnification, which is what "objective power" conventionally
    /// means for a slide.
    ///
    /// This reads `<Magnification>` rather than `<Objective>`. On the corpus
    /// fluorescence slide the two disagree, `<Objective>10x` against
    /// `<Magnification>20`, and both are true, because a 10x lens sits behind a
    /// 2x relay. The scan is a 20x scan and its 0.5 um/px bears that out, so
    /// `<Magnification>` is the value a caller means by objective power.
    /// `<Objective>` is surfaced separately as `qptiff.objective`.
    pub fn objective_power(&self) -> Option<f64> {
        self.magnification.filter(|v| v.is_finite() && *v > 0.0)
    }
}

/// `(name, text)` for every simple `<Name>text</Name>` element, in order.
fn elements(xml: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let b = xml.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        let Some(lt) = xml[i..].find('<') else { break };
        let start = i + lt + 1;
        if start >= b.len() || !(b[start].is_ascii_alphabetic() || b[start] == b'_') {
            i = start.max(i + 1);
            continue;
        }
        let Some(rel) = xml[start..].find('>') else {
            break;
        };
        let tag_end = start + rel;
        let tag = &xml[start..tag_end];
        // Self-closing (`<Barcode />`) or an attribute-bearing open tag: skip.
        if tag.ends_with('/') || tag.contains(char::is_whitespace) {
            i = tag_end + 1;
            continue;
        }
        let close = format!("</{tag}>");
        let Some(crel) = xml[tag_end + 1..].find(&close) else {
            i = tag_end + 1;
            continue;
        };
        let text = &xml[tag_end + 1..tag_end + 1 + crel];
        // Only leaf elements - anything containing a tag is a container.
        if !text.contains('<') {
            out.push((tag.to_string(), text.trim().to_string()));
        }
        i = tag_end + 1;
    }
    out
}

/// Inner text of the first `<name ...>` element, attributes allowed.
fn section(xml: &str, name: &str) -> Option<String> {
    let open = format!("<{name}");
    let at = xml.find(&open)?;
    let after = at + open.len();
    let rest = &xml[after..];
    match rest.as_bytes().first() {
        Some(c) if c.is_ascii_whitespace() || *c == b'>' || *c == b'/' => {}
        _ => return None,
    }
    let gt = at + open.len() + rest.find('>')?;
    let close = format!("</{name}>");
    let end = xml[gt + 1..].find(&close)? + gt + 1;
    Some(xml[gt + 1..end].to_string())
}

/// Decode an `ImageDescription` entry's bytes to text.
///
/// The declaration says `encoding="utf-16"` and the bytes usually are not,
/// since every corpus file stores plain ASCII in a TIFF `ASCII` field. A writer
/// that honoured its own declaration would produce UTF-16, which reads as text
/// separated by NULs. A TIFF ASCII field is NUL-terminated, so taking bytes up
/// to the first NUL would truncate such a file to one character. The shape is
/// therefore detected rather than assumed.
pub fn decode_description(bytes: &[u8]) -> String {
    let looks_utf16 = bytes.len() >= 4
        && (bytes[..2] == [0xFF, 0xFE] || bytes[..2] == [0xFE, 0xFF] || {
            let head = &bytes[..bytes.len().min(64)];
            head.iter().skip(1).step_by(2).filter(|&&b| b == 0).count() > head.len() / 4
        });
    if looks_utf16 {
        let (skip, big) = match bytes[..2] {
            [0xFF, 0xFE] => (2, false),
            [0xFE, 0xFF] => (2, true),
            _ => (0, false),
        };
        let units: Vec<u16> = bytes[skip..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| {
                if big {
                    u16::from_be_bytes(*c)
                } else {
                    u16::from_le_bytes(*c)
                }
            })
            .take_while(|&u| u != 0)
            .collect();
        return String::from_utf16_lossy(&units);
    }
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLUOR: &str = r#"<?xml version="1.0" encoding="utf-16"?>
<PerkinElmer-QPI-ImageDescription>
  <DescriptionVersion>2</DescriptionVersion>
  <ImageType>FullResolution</ImageType>
  <SlideID>LuCa-7color</SlideID>
  <Barcode />
  <IsUnmixedComponent>False</IsUnmixedComponent>
  <Name>DAPI</Name>
  <Color>0,0,255</Color>
  <Objective>10x</Objective>
  <ScanProfile>
    <root s_v="1" ref="ref0">
      <Mode>im_Fluorescence</Mode>
      <Name>Demo luca 6-plex</Name>
      <ScanResolution ref="ref2">
        <PixelSizeMicrons>0.5</PixelSizeMicrons>
        <Magnification>20</Magnification>
        <ObjectiveName>10x</ObjectiveName>
      </ScanResolution>
      <Bands><Bands-i><Name>FITC or AF488</Name></Bands-i></Bands>
    </root>
  </ScanProfile>
  <ValidationCode>ABC</ValidationCode>
</PerkinElmer-QPI-ImageDescription>"#;

    /// The trap this parser exists for.
    ///
    /// The base IFD's `<ScanProfile>` is full of `<Name>` elements belonging to
    /// filters and protocols, so a search for `<Name>` anywhere finds one of
    /// those rather than the channel.
    #[test]
    fn the_channel_name_is_not_taken_from_the_scan_profile() {
        let q = Qpi::parse(FLUOR);
        assert_eq!(q.channel_name(), Some("DAPI"));
        assert_eq!(q.channel_color(), Some([0, 0, 255]));
        assert_eq!(q.get("SlideID"), Some("LuCa-7color"));
        assert_eq!(q.image_type(), ImageType::FullResolution);
    }

    /// The two values that *do* come from inside the profile, by path.
    #[test]
    fn resolution_and_magnification_come_from_the_profile() {
        let q = Qpi::parse(FLUOR);
        assert_eq!(q.nominal_mpp, Some(0.5));
        assert_eq!(q.magnification, Some(20.0));
        // Not `<Objective>`: a 10x lens behind a 2x relay is a 20x scan.
        assert_eq!(q.objective_power(), Some(20.0));
        assert_eq!(q.get("Objective"), Some("10x"));
        assert!(q.is_fluorescence(FLUOR));
    }

    #[test]
    fn brightfield_has_no_channel_name() {
        let bf = r#"<PerkinElmer-QPI-ImageDescription>
          <ImageType>FullResolution</ImageType>
          <Objective>20x</Objective>
          <ScanProfile><root><Mode>im_Brightfield</Mode><Name>BF</Name>
          <ScanResolution><PixelSizeMicrons>0.5</PixelSizeMicrons>
          <Magnification>20</Magnification></ScanResolution></root></ScanProfile>
        </PerkinElmer-QPI-ImageDescription>"#;
        let q = Qpi::parse(bf);
        assert_eq!(
            q.channel_name(),
            None,
            "`BF` lives in the profile, not the header"
        );
        assert_eq!(q.channel_color(), None);
        assert!(!q.is_fluorescence(bf));
        assert_eq!(q.objective_power(), Some(20.0));
    }

    #[test]
    fn image_types_map_to_roles() {
        for (s, want) in [
            ("FullResolution", ImageType::FullResolution),
            ("ReducedResolution", ImageType::ReducedResolution),
            ("Thumbnail", ImageType::Thumbnail),
            ("Overview", ImageType::Overview),
            ("Label", ImageType::Label),
            ("Something", ImageType::Other),
        ] {
            let x = format!(
                "<PerkinElmer-QPI-ImageDescription><ImageType>{s}</ImageType></PerkinElmer-QPI-ImageDescription>"
            );
            assert_eq!(Qpi::parse(&x).image_type(), want, "{s}");
        }
    }

    #[test]
    fn detects_the_root_marker() {
        assert!(Qpi::is_qptiff(FLUOR));
        assert!(!Qpi::is_qptiff("<OME xmlns=\"...\"/>"));
        assert!(!Qpi::is_qptiff(""));
    }

    #[test]
    fn a_malformed_colour_is_absent_not_partial() {
        for bad in ["0,0", "0,0,255,7", "x,0,255", "", "300,0,0"] {
            let x = format!(
                "<PerkinElmer-QPI-ImageDescription><Color>{bad}</Color></PerkinElmer-QPI-ImageDescription>"
            );
            assert_eq!(Qpi::parse(&x).channel_color(), None, "Color={bad:?}");
        }
    }

    /// A TIFF ASCII field is NUL-terminated, so a UTF-16 document would
    /// truncate to one character if the encoding were assumed.
    #[test]
    fn description_decodes_ascii_and_utf16() {
        let ascii = b"<PerkinElmer-QPI-ImageDescription/>\0trailing";
        assert_eq!(
            decode_description(ascii),
            "<PerkinElmer-QPI-ImageDescription/>"
        );

        let text = "<PerkinElmer-QPI-ImageDescription/>";
        let mut le: Vec<u8> = vec![0xFF, 0xFE];
        le.extend(text.encode_utf16().flat_map(u16::to_le_bytes));
        assert_eq!(decode_description(&le), text);

        // No BOM, but the interleaved NULs give it away.
        let bare: Vec<u8> = text.encode_utf16().flat_map(u16::to_le_bytes).collect();
        assert_eq!(decode_description(&bare), text);
    }

    #[test]
    fn empty_and_self_closing_fields_read_as_absent() {
        let x = "<PerkinElmer-QPI-ImageDescription><Barcode /><SlideID></SlideID></PerkinElmer-QPI-ImageDescription>";
        let q = Qpi::parse(x);
        assert_eq!(q.get("Barcode"), None);
        assert_eq!(q.get("SlideID"), None);
    }
}
