// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Parser for the SCN XML descriptor in IFD 0's `ImageDescription` tag.
//!
//! Two schema namespaces occur, `.../scn/2010/03/10` and
//! `.../scn/2010/10/01`. A descriptor names a `<collection>`, the slide, and
//! one or more `<image>` blocks, each with a positioned `<view>` rectangle and
//! per-resolution `<dimension>` entries pointing at TIFF IFDs. The later
//! namespace stores a base64-encoded `<barcode>` at the collection level; the
//! earlier one stores it as plain text.

use base64::Engine as _;
use quick_xml::events::{BytesStart, Event};
use quick_xml::reader::Reader;

use crate::error::{Error, Result};

/// Recognised Leica SCN namespaces.
///
/// Anything else is rejected at parse time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScnNamespace {
    /// `http://www.leica-microsystems.com/scn/2010/03/10`, used by early
    /// Leica scanners.
    ///
    /// Stores `<barcode>` as plain text.
    V20100310,
    /// `http://www.leica-microsystems.com/scn/2010/10/01`, used by newer
    /// Leica scanners.
    ///
    /// Stores `<barcode>` Base64-encoded.
    V20101001,
}

impl ScnNamespace {
    fn from_uri(uri: &str) -> Option<Self> {
        match uri {
            "http://www.leica-microsystems.com/scn/2010/03/10" => Some(Self::V20100310),
            "http://www.leica-microsystems.com/scn/2010/10/01" => Some(Self::V20101001),
            _ => None,
        }
    }
}

/// Top-level descriptor.
#[derive(Debug, Clone)]
pub struct ScnDescriptor {
    pub namespace: ScnNamespace,
    pub collection: Collection,
}

/// A `<collection>` element, the slide-level container.
#[derive(Debug, Clone)]
pub struct Collection {
    pub name: Option<String>,
    pub uuid: Option<String>,
    /// Slide extent in nm, X axis.
    pub size_x_nm: u64,
    /// Slide extent in nm, Y axis.
    pub size_y_nm: u64,
    /// Slide barcode if present.
    ///
    /// Already Base64-decoded for the 2010/10/01 namespace; raw text for
    /// 2010/03/10.
    pub barcode: Option<String>,
    pub images: Vec<ImageDescriptor>,
}

/// One `<image>` element from the collection.
#[derive(Debug, Clone)]
pub struct ImageDescriptor {
    pub name: Option<String>,
    pub uuid: Option<String>,
    pub creation_date: Option<String>,
    pub device_model: Option<String>,
    pub device_version: Option<String>,
    /// Whole-image pixel dimensions (matches `<dimension r=0 c=0>`
    /// when present).
    pub pixels_size_x: u32,
    pub pixels_size_y: u32,
    pub dimensions: Vec<Dimension>,
    pub view: View,
    pub objective: Option<f64>,
    pub numerical_aperture: Option<f64>,
    pub illumination_source: Option<String>,
    pub channel_settings: Vec<ChannelSetting>,
}

/// A `<dimension>` entry, one (resolution, focal plane, channel) triple
/// pointing at a TIFF IFD.
#[derive(Debug, Clone, Copy)]
pub struct Dimension {
    pub size_x: u32,
    pub size_y: u32,
    pub resolution_index: u32,
    /// Focal-plane index `z` (defaults to 0 when the attribute is absent, which
    /// is what single-plane scanners emit).
    ///
    /// A slide with a focal stack repeats each (resolution, channel) once per
    /// plane, each pointing at its own IFD.
    pub focal_plane: u32,
    /// Channel index (defaults to 0 when the attribute is absent).
    pub channel_index: u32,
    pub ifd: u32,
}

/// A `<view>` element, the image's positioned rectangle on the slide, in nm.
#[derive(Debug, Clone, Copy)]
pub struct View {
    pub size_x_nm: u64,
    pub size_y_nm: u64,
    pub offset_x_nm: i64,
    pub offset_y_nm: i64,
    /// Z spacing (focal-plane stride) in nm.
    ///
    /// Not evidence of a focal stack. Every fixture in the tree is
    /// single-plane, and two of them still carry `spacingZ="400"`, because it
    /// is the scanner's focus step, written whether or not more than one plane
    /// was kept. The plane count comes from the `z` attributes on
    /// `<dimension>`. This value is only meaningful as a plane spacing once
    /// there is more than one plane, and is reported as `mpp_z` only then.
    pub spacing_z_nm: i64,
}

/// One `<channel>` block under `<channelSettings>`.
#[derive(Debug, Clone)]
pub struct ChannelSetting {
    pub index: u32,
    pub name: Option<String>,
    pub rgb: Option<String>,
}

impl ImageDescriptor {
    /// Iterate the dimensions sorted by (resolution_index,
    /// focal_plane, channel_index) so callers can group them into
    /// pyramid levels deterministically.
    pub fn dimensions_sorted(&self) -> Vec<Dimension> {
        let mut v = self.dimensions.clone();
        v.sort_by_key(|d| (d.resolution_index, d.focal_plane, d.channel_index));
        v
    }

    /// Highest resolution-index value seen on this image (= the
    /// number of pyramid levels minus 1).
    pub fn max_resolution(&self) -> u32 {
        self.dimensions
            .iter()
            .map(|d| d.resolution_index)
            .max()
            .unwrap_or(0)
    }

    /// Maximum channel index (= channels minus 1).
    ///
    /// For brightfield images that omit `c=` this is 0.
    pub fn max_channel(&self) -> u32 {
        self.dimensions
            .iter()
            .map(|d| d.channel_index)
            .max()
            .unwrap_or(0)
    }

    /// Number of focal planes = highest `z` index plus one.
    ///
    /// Images that omit `z=` have exactly one.
    ///
    /// Saturating, because the index comes straight out of the file. A
    /// descriptor declaring `z="4294967295"` is malformed, and the answer to
    /// malformed input is a level count the builder then rejects rather than an
    /// overflow.
    pub fn focal_planes(&self) -> u32 {
        self.dimensions
            .iter()
            .map(|d| d.focal_plane)
            .max()
            .unwrap_or(0)
            .saturating_add(1)
    }

    /// `true` when the image has multiple distinct channel indices, meaning a
    /// fluorescence main image whose tile data lives in N separate IFDs that
    /// are composed at decode time.
    pub fn is_multi_channel(&self) -> bool {
        self.max_channel() > 0
    }

    /// `true` when the image's view extent matches the collection
    /// extent, which is how SCN marks a "macro" image (a low-mag
    /// whole-slide overview). petunia-scn excludes these from the
    /// series list and surfaces the highest-resolution one through
    /// `decode_associated("macro")`.
    pub fn is_macro(&self, collection: &Collection) -> bool {
        self.view.size_x_nm == collection.size_x_nm
            && self.view.size_y_nm == collection.size_y_nm
    }
}

/// Parse an SCN descriptor from the IFD 0 `ImageDescription` text.
pub fn parse(xml: &str) -> Result<ScnDescriptor> {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);

    let mut buf = Vec::new();
    let mut namespace: Option<ScnNamespace> = None;
    let mut state = ParserState::Idle;
    let mut collection = Collection {
        name: None,
        uuid: None,
        size_x_nm: 0,
        size_y_nm: 0,
        barcode: None,
        images: Vec::new(),
    };
    let mut current_image: Option<ImageDescriptor> = None;
    let mut text_target: Option<TextTarget> = None;
    let mut current_channel: Option<ChannelSetting> = None;

    loop {
        let event = reader
            .read_event_into(&mut buf)
            .map_err(|e| Error::InvalidFormat(format!("SCN xml parse: {e}")))?;
        match &event {
            Event::Start(e) | Event::Empty(e) => {
                let is_empty = matches!(&event, Event::Empty(_));
                let local = local_name_start(e);
                match local.as_str() {
                    "scn" => {
                        namespace = Some(parse_namespace(e)?);
                    }
                    "collection" => {
                        for attr in e.attributes().with_checks(false).flatten() {
                            let key = attr.key.as_ref();
                            let val = attr.unescape_value().unwrap_or_default();
                            match local_attr(key) {
                                "name" => collection.name = Some(val.into_owned()),
                                "uuid" => collection.uuid = Some(val.into_owned()),
                                "sizeX" => collection.size_x_nm = parse_u64(&val)?,
                                "sizeY" => collection.size_y_nm = parse_u64(&val)?,
                                _ => {}
                            }
                        }
                        state = ParserState::Collection;
                    }
                    "barcode" => {
                        if !is_empty {
                            text_target = Some(TextTarget::Barcode);
                        }
                    }
                    "image" if matches!(state, ParserState::Collection) => {
                        let mut img = empty_image();
                        for attr in e.attributes().with_checks(false).flatten() {
                            let key = attr.key.as_ref();
                            let val = attr.unescape_value().unwrap_or_default();
                            match local_attr(key) {
                                "name" => img.name = Some(val.into_owned()),
                                "uuid" => img.uuid = Some(val.into_owned()),
                                _ => {}
                            }
                        }
                        current_image = Some(img);
                        state = ParserState::Image;
                    }
                    "creationDate" if matches!(state, ParserState::Image) => {
                        if !is_empty {
                            text_target = Some(TextTarget::CreationDate);
                        }
                    }
                    "device" if matches!(state, ParserState::Image) => {
                        if let Some(img) = current_image.as_mut() {
                            for attr in e.attributes().with_checks(false).flatten() {
                                let key = attr.key.as_ref();
                                let val = attr.unescape_value().unwrap_or_default();
                                match local_attr(key) {
                                    "model" => img.device_model = Some(val.into_owned()),
                                    "version" => img.device_version = Some(val.into_owned()),
                                    _ => {}
                                }
                            }
                        }
                    }
                    "pixels" if matches!(state, ParserState::Image) => {
                        if let Some(img) = current_image.as_mut() {
                            for attr in e.attributes().with_checks(false).flatten() {
                                let key = attr.key.as_ref();
                                let val = attr.unescape_value().unwrap_or_default();
                                match local_attr(key) {
                                    "sizeX" => img.pixels_size_x = parse_u32(&val)?,
                                    "sizeY" => img.pixels_size_y = parse_u32(&val)?,
                                    _ => {}
                                }
                            }
                        }
                        state = ParserState::Pixels;
                    }
                    "dimension" if matches!(state, ParserState::Pixels) => {
                        let mut size_x = 0u32;
                        let mut size_y = 0u32;
                        let mut r = 0u32;
                        let mut z = 0u32;
                        let mut c = 0u32;
                        let mut ifd = 0u32;
                        for attr in e.attributes().with_checks(false).flatten() {
                            let key = attr.key.as_ref();
                            let val = attr.unescape_value().unwrap_or_default();
                            match local_attr(key) {
                                "sizeX" => size_x = parse_u32(&val)?,
                                "sizeY" => size_y = parse_u32(&val)?,
                                "r" => r = parse_u32(&val)?,
                                "z" => z = parse_u32(&val)?,
                                "c" => c = parse_u32(&val)?,
                                "ifd" => ifd = parse_u32(&val)?,
                                _ => {}
                            }
                        }
                        if let Some(img) = current_image.as_mut() {
                            img.dimensions.push(Dimension {
                                size_x,
                                size_y,
                                resolution_index: r,
                                focal_plane: z,
                                channel_index: c,
                                ifd,
                            });
                        }
                    }
                    "view" if matches!(state, ParserState::Image) => {
                        if let Some(img) = current_image.as_mut() {
                            for attr in e.attributes().with_checks(false).flatten() {
                                let key = attr.key.as_ref();
                                let val = attr.unescape_value().unwrap_or_default();
                                match local_attr(key) {
                                    "sizeX" => img.view.size_x_nm = parse_u64(&val)?,
                                    "sizeY" => img.view.size_y_nm = parse_u64(&val)?,
                                    "offsetX" => img.view.offset_x_nm = parse_i64(&val)?,
                                    "offsetY" => img.view.offset_y_nm = parse_i64(&val)?,
                                    "spacingZ" => img.view.spacing_z_nm = parse_i64(&val)?,
                                    _ => {}
                                }
                            }
                        }
                    }
                    "objective" if matches!(state, ParserState::Image) => {
                        if !is_empty {
                            text_target = Some(TextTarget::Objective);
                        }
                    }
                    "numericalAperture" if matches!(state, ParserState::Image) => {
                        if !is_empty {
                            text_target = Some(TextTarget::NumericalAperture);
                        }
                    }
                    "illuminationSource" if matches!(state, ParserState::Image) => {
                        if !is_empty {
                            text_target = Some(TextTarget::IlluminationSource);
                        }
                    }
                    "channel" if matches!(state, ParserState::Image) => {
                        let mut ch = ChannelSetting {
                            index: 0,
                            name: None,
                            rgb: None,
                        };
                        for attr in e.attributes().with_checks(false).flatten() {
                            let key = attr.key.as_ref();
                            let val = attr.unescape_value().unwrap_or_default();
                            match local_attr(key) {
                                "index" => ch.index = parse_u32(&val).unwrap_or(0),
                                "name" => ch.name = Some(val.into_owned()),
                                "rgb" => ch.rgb = Some(val.into_owned()),
                                _ => {}
                            }
                        }
                        if is_empty {
                            if let Some(img) = current_image.as_mut() {
                                img.channel_settings.push(ch);
                            }
                        } else {
                            current_channel = Some(ch);
                        }
                    }
                    _ => {}
                }
            }
            Event::End(e) => {
                let local = local_name_end(e);
                match local.as_str() {
                    "image" => {
                        if let Some(img) = current_image.take() {
                            collection.images.push(img);
                        }
                        state = ParserState::Collection;
                    }
                    "pixels" => {
                        state = ParserState::Image;
                    }
                    "channel" => {
                        if let Some(ch) = current_channel.take()
                            && let Some(img) = current_image.as_mut() {
                                img.channel_settings.push(ch);
                            }
                    }
                    _ => {}
                }
            }
            Event::Text(t) => {
                if let Some(target) = text_target.take() {
                    let raw = t
                        .xml_content()
                        .map_err(|e| Error::InvalidFormat(format!("SCN xml text: {e}")))?
                        .trim()
                        .to_string();
                    apply_text(target, &raw, &mut collection, current_image.as_mut(), namespace);
                }
            }
            Event::Eof => break,
            _ => {}
        }
        buf.clear();
    }

    let namespace = namespace
        .ok_or_else(|| Error::InvalidFormat("SCN xml: missing or unknown namespace".into()))?;
    if collection.size_x_nm == 0 || collection.size_y_nm == 0 {
        return Err(Error::InvalidFormat(
            "SCN xml: <collection> sizeX/sizeY missing or zero".into(),
        ));
    }
    if collection.images.is_empty() {
        return Err(Error::InvalidFormat(
            "SCN xml: <collection> has no <image> children".into(),
        ));
    }
    Ok(ScnDescriptor {
        namespace,
        collection,
    })
}

#[derive(Debug, Clone, Copy)]
enum ParserState {
    Idle,
    Collection,
    Image,
    Pixels,
}

#[derive(Debug, Clone, Copy)]
enum TextTarget {
    Barcode,
    CreationDate,
    Objective,
    NumericalAperture,
    IlluminationSource,
}

fn empty_image() -> ImageDescriptor {
    ImageDescriptor {
        name: None,
        uuid: None,
        creation_date: None,
        device_model: None,
        device_version: None,
        pixels_size_x: 0,
        pixels_size_y: 0,
        dimensions: Vec::new(),
        view: View {
            size_x_nm: 0,
            size_y_nm: 0,
            offset_x_nm: 0,
            offset_y_nm: 0,
            spacing_z_nm: 0,
        },
        objective: None,
        numerical_aperture: None,
        illumination_source: None,
        channel_settings: Vec::new(),
    }
}

fn parse_namespace(e: &BytesStart) -> Result<ScnNamespace> {
    // The namespace can land on either the default xmlns= or a
    // prefixed xmlns:foo=. SCN consistently uses the default.
    for attr in e.attributes().with_checks(false).flatten() {
        let key = attr.key.as_ref();
        let val = attr.unescape_value().unwrap_or_default();
        if key == b"xmlns" {
            if let Some(ns) = ScnNamespace::from_uri(val.as_ref()) {
                return Ok(ns);
            } else {
                return Err(Error::UnsupportedFormat(format!(
                    "SCN xml: unrecognised namespace {val:?} (expected \
                     leica-microsystems.com/scn/2010/03/10 or 2010/10/01)"
                )));
            }
        }
    }
    Err(Error::InvalidFormat(
        "SCN xml: <scn> element missing xmlns attribute".into(),
    ))
}

fn apply_text(
    target: TextTarget,
    raw: &str,
    collection: &mut Collection,
    current_image: Option<&mut ImageDescriptor>,
    namespace: Option<ScnNamespace>,
) {
    match target {
        TextTarget::Barcode => {
            collection.barcode = Some(decode_barcode(raw, namespace));
        }
        TextTarget::CreationDate => {
            if let Some(img) = current_image {
                img.creation_date = Some(raw.to_string());
            }
        }
        TextTarget::Objective => {
            if let Some(img) = current_image {
                img.objective = raw.parse().ok();
            }
        }
        TextTarget::NumericalAperture => {
            if let Some(img) = current_image {
                img.numerical_aperture = raw.parse().ok();
            }
        }
        TextTarget::IlluminationSource => {
            if let Some(img) = current_image {
                img.illumination_source = Some(raw.to_string());
            }
        }
    }
}

/// Decode the `<barcode>` text.
///
/// The 2010/10/01 namespace stores it Base64-encoded and 2010/03/10 stores it
/// as plain text. The 2010/03/10 encoding has never been confirmed either way,
/// so it is treated as raw and a caller that establishes otherwise can
/// re-decode.
///
/// For 2010/10/01 a Base64 decode is attempted. Success yielding valid UTF-8 is
/// surfaced, and anything else falls back to the raw text rather than silently
/// dropping the field.
fn decode_barcode(raw: &str, namespace: Option<ScnNamespace>) -> String {
    if matches!(namespace, Some(ScnNamespace::V20101001))
        && let Ok(decoded) = base64::engine::general_purpose::STANDARD.decode(raw.as_bytes())
            && let Ok(s) = std::str::from_utf8(&decoded) {
                return s.to_string();
            }
    raw.to_string()
}

fn parse_u32(s: &str) -> Result<u32> {
    s.parse::<u32>().map_err(|e| {
        Error::InvalidFormat(format!("SCN xml: bad u32 value {s:?}: {e}"))
    })
}

fn parse_u64(s: &str) -> Result<u64> {
    s.parse::<u64>().map_err(|e| {
        Error::InvalidFormat(format!("SCN xml: bad u64 value {s:?}: {e}"))
    })
}

fn parse_i64(s: &str) -> Result<i64> {
    s.parse::<i64>().map_err(|e| {
        Error::InvalidFormat(format!("SCN xml: bad i64 value {s:?}: {e}"))
    })
}

fn local_name_start(e: &BytesStart) -> String {
    local_name_bytes(e.name().as_ref())
}

fn local_name_end(e: &quick_xml::events::BytesEnd) -> String {
    local_name_bytes(e.name().as_ref())
}

fn local_name_bytes(bytes: &[u8]) -> String {
    let s = std::str::from_utf8(bytes).unwrap_or("");
    // Strip any namespace prefix (e.g. "scn:image" -> "image").
    s.rsplit(':').next().unwrap_or(s).to_string()
}

fn local_attr(key: &[u8]) -> &str {
    let s = std::str::from_utf8(key).unwrap_or("");
    s.rsplit(':').next().unwrap_or(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real ImageDescription XML from test_001.scn (truncated to
    /// the structural parts so the in-source test stays small).
    const TEST_001_XML: &str = r#"<?xml version="1.0"?>
<scn xmlns="http://www.leica-microsystems.com/scn/2010/10/01">
  <collection name="04051288B0001S_CD31pERK_part" uuid="urn:uuid:3ff7651f-59bd-4bd4-a6a9-0a24c3000fe5" sizeX="26564529" sizeY="76734666">
    <image name="image_0000000586" uuid="urn:uuid:cb12513f-69a5-4c43-9993-4b5d75217b79">
      <creationDate>2012-05-02T13:14:38.877Z</creationDate>
      <device model="Leica SCN400F" version="1.5.0.10111" />
      <pixels sizeX="1616" sizeY="4668">
        <dimension sizeX="1616" sizeY="4668" r="0" ifd="0" />
        <dimension sizeX="404" sizeY="1167" r="1" ifd="1" />
        <dimension sizeX="101" sizeY="291" r="2" ifd="2" />
      </pixels>
      <view sizeX="26564529" sizeY="76734666" offsetX="0" offsetY="0" spacingZ="0" />
      <scanSettings>
        <objectiveSettings>
          <objective>0.60833</objective>
        </objectiveSettings>
        <illuminationSettings>
          <numericalAperture>0.7</numericalAperture>
          <illuminationSource>brightfield</illuminationSource>
        </illuminationSettings>
      </scanSettings>
    </image>
    <image name="image_0000000591" uuid="urn:uuid:4cefdba8-d36b-4786-898c-93c891551e52">
      <creationDate>2012-05-02T14:00:29.07Z</creationDate>
      <device model="Leica SCN400F" version="1.5.0.10111" />
      <pixels sizeX="4737" sizeY="6338">
        <dimension sizeX="4737" sizeY="6338" r="0" c="0" ifd="6" />
        <dimension sizeX="4737" sizeY="6338" r="0" c="1" ifd="7" />
        <dimension sizeX="4737" sizeY="6338" r="0" c="2" ifd="8" />
        <dimension sizeX="1184" sizeY="1584" r="1" c="0" ifd="9" />
        <dimension sizeX="1184" sizeY="1584" r="1" c="1" ifd="10" />
        <dimension sizeX="1184" sizeY="1584" r="1" c="2" ifd="11" />
      </pixels>
      <view sizeX="2368500" sizeY="3169000" offsetX="8153037" offsetY="20180503" spacingZ="400" />
      <scanSettings>
        <objectiveSettings>
          <objective>20</objective>
        </objectiveSettings>
        <illuminationSettings>
          <numericalAperture>0.4</numericalAperture>
          <illuminationSource>fluorescence</illuminationSource>
        </illuminationSettings>
      </scanSettings>
    </image>
  </collection>
</scn>"#;

    /// Same XML but in the 2010/03/10 namespace and with a barcode.
    const BARCODE_XML: &str = r#"<?xml version="1.0"?>
<scn xmlns="http://www.leica-microsystems.com/scn/2010/10/01">
  <collection sizeX="100" sizeY="100">
    <barcode>SGVsbG8gV29ybGQ=</barcode>
    <image>
      <pixels sizeX="100" sizeY="100">
        <dimension sizeX="100" sizeY="100" r="0" ifd="0" />
      </pixels>
      <view sizeX="100" sizeY="100" offsetX="0" offsetY="0" spacingZ="0" />
    </image>
  </collection>
</scn>"#;

    #[test]
    fn parses_namespace_and_collection() {
        let d = parse(TEST_001_XML).unwrap();
        assert_eq!(d.namespace, ScnNamespace::V20101001);
        assert_eq!(d.collection.size_x_nm, 26564529);
        assert_eq!(d.collection.size_y_nm, 76734666);
        assert_eq!(d.collection.images.len(), 2);
    }

    #[test]
    fn first_image_is_macro_brightfield() {
        let d = parse(TEST_001_XML).unwrap();
        let im = &d.collection.images[0];
        assert_eq!(im.objective, Some(0.60833));
        assert_eq!(im.numerical_aperture, Some(0.7));
        assert_eq!(im.illumination_source.as_deref(), Some("brightfield"));
        assert!(im.is_macro(&d.collection));
        assert!(!im.is_multi_channel());
        assert_eq!(im.dimensions.len(), 3);
        assert_eq!(im.dimensions[0].ifd, 0);
    }

    #[test]
    fn second_image_is_main_fluorescence_3ch() {
        let d = parse(TEST_001_XML).unwrap();
        let im = &d.collection.images[1];
        assert_eq!(im.illumination_source.as_deref(), Some("fluorescence"));
        assert_eq!(im.objective, Some(20.0));
        assert!(im.is_multi_channel());
        assert_eq!(im.max_channel(), 2);
        assert_eq!(im.max_resolution(), 1);
        assert!(!im.is_macro(&d.collection));
        // Dimensions sorted: r=0 c=0..2 then r=1 c=0..2.
        let sorted = im.dimensions_sorted();
        assert_eq!(sorted[0].ifd, 6);
        assert_eq!(sorted[5].ifd, 11);
    }

    #[test]
    fn rejects_unknown_namespace() {
        let bad = r#"<?xml version="1.0"?>
<scn xmlns="http://www.example.com/foo">
  <collection sizeX="1" sizeY="1"></collection>
</scn>"#;
        let err = parse(bad).unwrap_err();
        match err {
            Error::UnsupportedFormat(s) => assert!(s.contains("unrecognised")),
            _ => panic!("expected UnsupportedFormat, got {err:?}"),
        }
    }

    #[test]
    fn barcode_base64_decoded_for_20101001_namespace() {
        // SGVsbG8gV29ybGQ= => "Hello World"
        let d = parse(BARCODE_XML).unwrap();
        assert_eq!(d.collection.barcode.as_deref(), Some("Hello World"));
    }
}
