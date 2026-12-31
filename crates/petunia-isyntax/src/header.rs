// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The slide model, read out of the [`crate::xml`] tree.
//!
//! One `DPUfsImport` holds slide-level metadata plus a `PIM_DP_SCANNED_IMAGES`
//! array of up to three images, the `WSI`, a `MACROIMAGE` and a `LABELIMAGE`.
//! The associated two are base64-wrapped baseline JPEG. The WSI has no pixels
//! here at all, only a description of them.
//!
//! # Geometry is five-dimensional and self-describing
//!
//! Each image's `UFSImageGeneralHeader` carries a `UFS_IMAGE_DIMENSIONS` list
//! naming its axes and a parallel `UFS_IMAGE_DIMENSION_RANGES` list giving each
//! one's `start step end`. The corpus is always the same five, in this order.
//!
//! ```text
//! x            spatial            0 1 52761     52762 px, scale factor = mpp
//! y            spatial            0 1 48279     48280 px
//! component    colour component   0 1 2         "Y" "Co" "Cg"
//! scale        scale              0 1 6         7 pyramid levels
//! waveletcoef  waveletcoef        0 1 3         "HL" "LH" "HH" "LL"
//! ```
//!
//! The ranges settle two things a fixed reading would get wrong. The origin is
//! not always zero, so a width is `(end - start) / step + 1` rather than
//! `end + 1`. The `waveletcoef` order also differs between versions, since v1
//! lists `LL LH HL HH` while v2 lists `HL LH HH LL`. Both are read from the
//! file.
//!
//! # What is not read here
//!
//! The block and cluster tables, which are the index into the pixel data and
//! are parsed by [`crate::blocks`] instead.

use petunia_core::{Error, Result};

use crate::Version;
use crate::xml::{self, Node};

/// The three image roles a `PIM_DP_IMAGE_TYPE` names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageKind {
    Wsi,
    Macro,
    Label,
}

impl ImageKind {
    pub(crate) fn parse(s: &str) -> Option<ImageKind> {
        match s.trim().to_ascii_uppercase().as_str() {
            "WSI" => Some(ImageKind::Wsi),
            "MACROIMAGE" => Some(ImageKind::Macro),
            "LABELIMAGE" => Some(ImageKind::Label),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ImageKind::Wsi => "WSI",
            ImageKind::Macro => "MACROIMAGE",
            ImageKind::Label => "LABELIMAGE",
        }
    }
}

/// A `start step end` triple, inclusive of both ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Range {
    pub start: i64,
    pub step: i64,
    pub end: i64,
}

impl Range {
    /// The number of values the range covers.
    ///
    /// A zero or negative step is treated as a single value rather than an
    /// error, because the v1 block templates write `0 0 0` and that is a
    /// degenerate axis rather than a broken file.
    ///
    /// The numbers are the file's, so a range that spans more than a `u64`
    /// counts is the largest count there is.
    pub fn count(&self) -> u64 {
        if self.step <= 0 || self.end < self.start {
            return 1;
        }
        (self.end.abs_diff(self.start) / self.step.unsigned_abs()).saturating_add(1)
    }
}

/// One named axis plus its extent.
#[derive(Debug, Clone)]
pub struct Dimension {
    pub name: String,
    pub kind: String,
    pub unit: Option<String>,
    /// Micrometres per unit step, for a spatial axis.
    ///
    /// This is the mpp.
    pub scale_factor: Option<f64>,
    pub origin: Option<f64>,
    /// `UFS_IMAGE_DIMENSION_DISCRETE_VALUES_STRING`, e.g. `["Y", "Co", "Cg"]`.
    pub values: Vec<String>,
    pub range: Range,
}

/// One image's `UFSImageGeneralHeader`.
#[derive(Debug, Clone)]
pub struct GeneralHeader {
    pub number_of_blocks: u64,
    pub dimensions_over_block: Vec<i64>,
    pub dims: Vec<Dimension>,
}

impl GeneralHeader {
    pub fn dim(&self, name: &str) -> Option<&Dimension> {
        self.dims.iter().find(|d| d.name.eq_ignore_ascii_case(name))
    }

    fn count(&self, name: &str) -> u64 {
        self.dim(name).map(|d| d.range.count()).unwrap_or(1)
    }

    /// `(width, height)` in pixels.
    pub fn dimensions(&self) -> Option<(u32, u32)> {
        let w = u32::try_from(self.count("x")).ok()?;
        let h = u32::try_from(self.count("y")).ok()?;
        (w > 0 && h > 0).then_some((w, h))
    }

    /// Number of pyramid levels the `scale` axis declares, at least one, and
    /// `u32::MAX` for more than a `u32` counts.
    pub fn levels(&self) -> u32 {
        u32::try_from(self.count("scale").max(1)).unwrap_or(u32::MAX)
    }

    /// Colour components, 3 in the corpus, named `Y`, `Co` and `Cg`. At least
    /// one, and `u32::MAX` for more than a `u32` counts.
    pub fn components(&self) -> u32 {
        u32::try_from(self.count("component").max(1)).unwrap_or(u32::MAX)
    }

    /// Micrometres per pixel on x and y, when both spatial axes state one.
    pub fn mpp(&self) -> Option<(f64, f64)> {
        let x = self.dim("x")?.scale_factor?;
        let y = self.dim("y")?.scale_factor?;
        (x.is_finite() && x > 0.0 && y.is_finite() && y > 0.0).then_some((x, y))
    }

    /// The `waveletcoef` sub-band order this file uses. v1 and v2 disagree, so
    /// it is read rather than assumed.
    pub fn subband_order(&self) -> Vec<String> {
        self.dim("waveletcoef").map(|d| d.values.clone()).unwrap_or_default()
    }
}

/// The shift a lossy slide divided its wavelet coefficients by.
///
/// `DP_WAVELET_QUANTIZER_SETTINGS_PER_COLOR` holds one entry per colour and,
/// inside it, one per scale from the finest up. The quantizer is a bit shift
/// rather than a divisor. The encoder dropped that many least significant
/// bitplanes, so a stored coefficient is the real one over `2^quantizer` and
/// the decoder shifts it back. That is what makes it free to undo, and it is
/// why ignoring it looks like a *soft* image rather than a broken one, since
/// every fine detail arrives at an eighth or a sixteenth of its amplitude.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quantizer {
    /// Bitplanes dropped. Zero means this scale was coded losslessly.
    pub shift: u32,
    /// `DP_WAVELET_DEADZONE`, the width around zero the encoder threw away.
    ///
    /// It is `2^shift` in most of the corpus but not all of it, so it is kept
    /// as stated rather than derived.
    pub deadzone: u32,
}

/// One `DPScannedImage`.
#[derive(Debug, Clone)]
pub struct ScannedImage {
    pub kind: ImageKind,
    pub general: Option<GeneralHeader>,
    /// Per colour, then per scale from the finest.
    ///
    /// Empty on a lossless slide. Both the corpus's layouts list two colours
    /// for three components, being luminance and then the chroma that `Co` and
    /// `Cg` share.
    pub quantizers: Vec<Vec<Quantizer>>,
    /// Where `PIM_DP_IMAGE_DATA`, the macro's or label's complete JPEG file
    /// in base64, lies in the bytes the header was parsed from, which
    /// [`ScannedImage::data`] decodes.
    pub data_span: Option<std::ops::Range<usize>>,
    /// `UFS_IMAGE_BLOCK_COMPRESSION_METHOD`, 16 on v1 and 19 on v2.
    pub compression_method: Option<u32>,
    /// `DICOM_DERIVATION_DESCRIPTION`, which names the wavelet and the
    /// compressor outright.
    pub derivation: Option<String>,
    pub icc_profile: Option<Vec<u8>>,
}

/// A parsed iSyntax header.
#[derive(Debug, Clone)]
pub struct Header {
    pub version: Version,
    pub interface_version: String,
    pub manufacturer: Option<String>,
    pub model: Option<String>,
    pub serial: Option<String>,
    pub acquisition_datetime: Option<String>,
    pub software_versions: Option<String>,
    /// `PIM_DP_UFS_BARCODE`, base64-decoded when it decodes to text.
    pub barcode: Option<String>,
    pub images: Vec<ScannedImage>,
    /// Byte offset just past the `0x04` terminator, where pixel data begins.
    pub data_offset: u64,
}

impl Header {
    /// Parse the XML header at the start of `bytes`.
    pub fn parse(bytes: &[u8]) -> Result<Header> {
        Self::parse_with_tree(bytes).map(|(h, _, _)| h)
    }

    /// Parse the XML header and also return the parsed XML root and header
    /// byte length so callers that build the block index immediately do not
    /// parse the XML document twice.
    pub(crate) fn parse_with_tree(bytes: &[u8]) -> Result<(Header, Node, usize)> {
        let len = xml::header_len(bytes).ok_or_else(|| {
            Error::InvalidFormat("iSyntax: no 0x04 terminator ends the XML header".into())
        })?;
        let doc = &bytes[..len];
        let root = xml::parse(doc)?;
        if root.object_type != "DPUfsImport" {
            return Err(Error::InvalidFormat(format!(
                "iSyntax: root object is {:?}, expected DPUfsImport",
                root.object_type
            )));
        }
        let interface_version = xml::text(&root, doc, "PIM_DP_UFS_INTERFACE_VERSION")
            .ok_or_else(|| {
                Error::InvalidFormat(
                    "iSyntax: no PIM_DP_UFS_INTERFACE_VERSION; the layout cannot be chosen"
                        .into(),
                )
            })?;
        let version = Version::from_interface_version(&interface_version).ok_or_else(|| {
            Error::UnsupportedFormat(format!(
                "iSyntax: interface version {interface_version:?}; this reader knows 5.x (v1) \
                 and 100.x (v2)"
            ))
        })?;

        let images = root
            .children("PIM_DP_SCANNED_IMAGES")
            .iter()
            .filter_map(|n| scanned_image(n, doc))
            .collect();

        let header = Header {
            version,
            interface_version,
            manufacturer: xml::text(&root, doc, "DICOM_MANUFACTURER"),
            model: xml::text(&root, doc, "DICOM_MANUFACTURERS_MODEL_NAME"),
            serial: xml::text(&root, doc, "DICOM_DEVICE_SERIAL_NUMBER"),
            acquisition_datetime: xml::text(&root, doc, "DICOM_ACQUISITION_DATETIME"),
            software_versions: xml::text(&root, doc, "DICOM_SOFTWARE_VERSIONS"),
            barcode: xml::text(&root, doc, "PIM_DP_UFS_BARCODE").map(|b| decode_barcode(&b)),
            images,
            data_offset: len as u64 + 1,
        };
        Ok((header, root, len))
    }

    pub fn image(&self, kind: ImageKind) -> Option<&ScannedImage> {
        self.images.iter().find(|i| i.kind == kind)
    }
}

impl ScannedImage {
    /// The macro's or label's JPEG, decoded from `header`, the bytes the
    /// header was parsed from. `None` for an image that states none, or whose
    /// base64 does not decode.
    pub fn data(&self, header: &[u8]) -> Option<Vec<u8>> {
        // Base64 with no line breaks in the corpus, but whitespace is
        // tolerated: this is megabytes of payload and a single stray newline
        // should not lose the macro image.
        xml::base64(header.get(self.data_span.clone()?)?)
    }
}

fn scanned_image(node: &Node, doc: &[u8]) -> Option<ScannedImage> {
    let kind = ImageKind::parse(&xml::text(node, doc, "PIM_DP_IMAGE_TYPE")?)?;
    let general = node
        .children("UFS_IMAGE_GENERAL_HEADERS")
        .first()
        .and_then(|g| general_header(g, doc));
    let data_span = xml::span(node, "PIM_DP_IMAGE_DATA");
    let mut icc = None;
    let mut cm = Vec::new();
    node.descendants("DPColorManagement", &mut cm);
    for c in cm {
        if let Some(raw) = xml::raw(c, doc, "DICOM_ICCPROFILE") {
            icc = xml::base64(raw);
        }
    }
    Some(ScannedImage {
        kind,
        general,
        quantizers: quantizers(node, doc),
        data_span,
        compression_method: node
            .children("UFS_IMAGE_BLOCK_HEADER_TEMPLATES")
            .first()
            .and_then(|t| xml::text(t, doc, "UFS_IMAGE_BLOCK_COMPRESSION_METHOD"))
            .and_then(|s| s.trim().parse().ok()),
        derivation: xml::text(node, doc, "DICOM_DERIVATION_DESCRIPTION"),
        icc_profile: icc,
    })
}

/// `DP_WAVELET_QUANTIZER_SETTINGS_PER_COLOR` -> per colour, per scale.
///
/// A colour's list runs from the finest scale up and stops where the encoder
/// stopped quantising, so it is usually shorter than the pyramid; the corpus
/// ends one with an explicit zero entry and one without. Scales past the end
/// are lossless either way.
fn quantizers(node: &Node, doc: &[u8]) -> Vec<Vec<Quantizer>> {
    node.children("DP_WAVELET_QUANTIZER_SETTINGS_PER_COLOR")
        .iter()
        .map(|c| {
            c.children("DP_WAVELET_QUANTIZER_SETTINGS_PER_LEVEL")
                .iter()
                .map(|l| Quantizer {
                    shift: xml::number(l, doc, "DP_WAVELET_QUANTIZER").unwrap_or(0.0) as u32,
                    deadzone: xml::number(l, doc, "DP_WAVELET_DEADZONE").unwrap_or(0.0) as u32,
                })
                .collect()
        })
        .collect()
}

fn general_header(node: &Node, doc: &[u8]) -> Option<GeneralHeader> {
    let dim_nodes = node.children("UFS_IMAGE_DIMENSIONS");
    let range_nodes = node.children("UFS_IMAGE_DIMENSION_RANGES");
    if dim_nodes.is_empty() {
        return None;
    }
    let dims = dim_nodes
        .iter()
        .enumerate()
        .map(|(i, d)| {
            // The ranges are a parallel list, so a short one means an axis with
            // no stated extent rather than a shifted assignment.
            let range = range_nodes
                .get(i)
                .map(|r| xml::ints(r, doc, "UFS_IMAGE_DIMENSION_RANGE"))
                .filter(|v| v.len() == 3)
                .map(|v| Range { start: v[0], step: v[1], end: v[2] })
                .unwrap_or(Range { start: 0, step: 1, end: 0 });
            Dimension {
                name: xml::text(d, doc, "UFS_IMAGE_DIMENSION_NAME").unwrap_or_default(),
                kind: xml::text(d, doc, "UFS_IMAGE_DIMENSION_TYPE").unwrap_or_default(),
                unit: xml::text(d, doc, "UFS_IMAGE_DIMENSION_UNIT"),
                scale_factor: xml::number(d, doc, "UFS_IMAGE_DIMENSION_SCALE_FACTOR"),
                origin: xml::number(d, doc, "UFS_IMAGE_DIMENSION_ORIGIN"),
                values: xml::text(d, doc, "UFS_IMAGE_DIMENSION_DISCRETE_VALUES_STRING")
                    .map(|s| quoted_words(&s))
                    .unwrap_or_default(),
                range,
            }
        })
        .collect();
    Some(GeneralHeader {
        number_of_blocks: xml::number(node, doc, "UFS_IMAGE_NUMBER_OF_BLOCKS").unwrap_or(0.0)
            as u64,
        dimensions_over_block: xml::ints(node, doc, "UFS_IMAGE_DIMENSIONS_OVER_BLOCK"),
        dims,
    })
}

/// One stored codeblock, saying where its compressed bytes are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Codeblock {
    pub offset: u64,
    pub length: u64,
    /// The cluster it came from, and its position within that cluster.
    pub cluster: usize,
    pub index: usize,
}

/// One implicit-VR field of an index-table item, holding its
/// `(group, element)` and its raw value.
type Field<'a> = ((u16, u16), &'a [u8]);

/// DICOM item tag `(FFFE,E000)`, which frames every entry of both index tables.
const ITEM_TAG: (u16, u16) = (0xFFFE, 0xE000);
/// `(301D,201B)` cluster file offset, `(301D,201C)` cluster length,
/// `(301D,201D)` within-cluster offsets, `(301D,201E)` within-cluster lengths.
const CLUSTER_OFFSET: (u16, u16) = (0x301D, 0x201B);
const CLUSTER_LENGTH: (u16, u16) = (0x301D, 0x201C);
const BLOCK_OFFSETS: (u16, u16) = (0x301D, 0x201D);
const BLOCK_LENGTHS: (u16, u16) = (0x301D, 0x201E);

/// Walk one index table of a `u32` total length followed by `(FFFE,E000)`
/// items whose bodies are implicit-VR `(group, element, u32 length, value)`
/// fields.
///
/// This is DICOM's encoding, not a private one, which is why the tables can be
/// read without knowing what any particular element means.
fn table_items(raw: &[u8]) -> Result<Vec<Vec<Field<'_>>>> {
    u32_at(raw, 0).ok_or_else(|| {
        Error::InvalidFormat("iSyntax: index table is too short for its length word".into())
    })?;
    let end = crate::blocks::table_end(raw);
    let mut at = 4usize;
    let mut out = Vec::new();
    while at + 8 <= end {
        let (g, e) = (u16_at(raw, at)?, u16_at(raw, at + 2)?);
        if (g, e) != ITEM_TAG {
            return Err(Error::InvalidFormat(format!(
                "iSyntax: expected a DICOM item at {at}, found ({g:04X},{e:04X})"
            )));
        }
        let (body, body_end) = (at + 8, crate::blocks::value_end(at, u32_at(raw, at + 4).unwrap_or(0), end));
        let mut fields = Vec::new();
        let mut p = body;
        while p + 8 <= body_end {
            let (fg, fe) = (u16_at(raw, p)?, u16_at(raw, p + 2)?);
            let vend = crate::blocks::value_end(p, u32_at(raw, p + 4).unwrap_or(0), body_end);
            fields.push(((fg, fe), &raw[p + 8..vend]));
            p = vend;
        }
        out.push(fields);
        at = body_end;
    }
    Ok(out)
}

fn u16_at(b: &[u8], o: usize) -> Result<u16> {
    b.get(o..o + 2)
        .map(|v| u16::from_le_bytes([v[0], v[1]]))
        .ok_or_else(|| Error::InvalidFormat("iSyntax: index table ended early".into()))
}

fn u32_at(b: &[u8], o: usize) -> Option<u32> {
    b.get(o..o + 4).map(|v| u32::from_le_bytes([v[0], v[1], v[2], v[3]]))
}

fn u32s(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
}

/// Every codeblock a v2 file's cluster table names.
///
/// The cluster gives a file offset and a length; the two parallel arrays give
/// each block's offset within the cluster and its byte length. Verified against
/// `test_002`, where the clusters are contiguous with no gaps and the last
/// ends exactly at the file's end, and each block's offset advances by its
/// length
/// plus the eight bytes of its own `(FFFE,E000)` item header.
pub fn v2_codeblocks(bytes: &[u8]) -> Result<Vec<Codeblock>> {
    let len = xml::header_len(bytes).ok_or_else(|| {
        Error::InvalidFormat("iSyntax: no 0x04 terminator ends the XML header".into())
    })?;
    let doc = &bytes[..len];
    let root = xml::parse(doc)?;
    let wsi = root
        .children("PIM_DP_SCANNED_IMAGES")
        .iter()
        .find(|n| xml::text(n, doc, "PIM_DP_IMAGE_TYPE").as_deref() == Some("WSI"))
        .ok_or_else(|| Error::InvalidFormat("iSyntax: no WSI image".into()))?;
    let raw = xml::raw(wsi, doc, "UFS_IMAGE_CLUSTER_HEADER_TABLE")
        .and_then(xml::base64)
        .ok_or_else(|| {
            Error::UnsupportedFormat(
                "iSyntax: no UFS_IMAGE_CLUSTER_HEADER_TABLE; this is a v1 layout, whose \
                 positional block table is not read yet"
                    .into(),
            )
        })?;
    let mut out = Vec::new();
    for (ci, fields) in table_items(&raw)?.into_iter().enumerate() {
        let get = |tag: (u16, u16)| fields.iter().find(|(t, _)| *t == tag).map(|(_, v)| *v);
        let (Some(co), Some(offs), Some(lens)) =
            (get(CLUSTER_OFFSET), get(BLOCK_OFFSETS), get(BLOCK_LENGTHS))
        else {
            continue;
        };
        let base = u32_at(co, 0).unwrap_or(0) as u64 | (u32_at(co, 4).unwrap_or(0) as u64) << 32;
        let _ = get(CLUSTER_LENGTH);
        for (i, (o, l)) in u32s(offs).into_iter().zip(u32s(lens)).enumerate() {
            // Checked sums: a wrapped one would pass for a place in the file.
            let past = || Error::InvalidFormat(format!("iSyntax: cluster {ci} block {i} runs past the file"));
            let offset = base.checked_add(u64::from(o)).ok_or_else(past)?;
            if offset.checked_add(u64::from(l)).is_none_or(|end| end > bytes.len() as u64) {
                return Err(past());
            }
            out.push(Codeblock { offset, length: u64::from(l), cluster: ci, index: i });
        }
    }
    if out.is_empty() {
        return Err(Error::InvalidFormat("iSyntax: the cluster table names no blocks".into()));
    }
    Ok(out)
}

/// `"Y" "Co" "Cg"` -> `["Y", "Co", "Cg"]`.
fn quoted_words(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut inside = false;
    for c in s.chars() {
        match c {
            '"' => {
                if inside {
                    out.push(std::mem::take(&mut cur));
                }
                inside = !inside;
            }
            _ if inside => cur.push(c),
            _ => {}
        }
    }
    out
}


/// The barcode is base64 and usually wraps printable text; when it does not,
/// the original string is kept rather than replaced with mojibake.
fn decode_barcode(raw: &str) -> String {
    if let Some(bytes) = xml::base64_strict(raw.as_bytes())
        && let Ok(s) = std::str::from_utf8(&bytes)
        && s.chars().all(|c| !c.is_control())
    {
        let t = s.trim();
        if !t.is_empty() {
            return t.to_string();
        }
    }
    raw.to_string()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A slide's header, of a WSI without a block index and a label.
    pub(crate) fn doc(version: &str, x: &str, y: &str) -> Vec<u8> {
        doc_of(version, [x, y, "0 1 2", "0 1 6"])
    }

    /// [`doc`] with the ranges of its `x`, `y`, `component` and `scale` axes
    /// as given.
    pub(crate) fn doc_of(version: &str, [x, y, component, scale]: [&str; 4]) -> Vec<u8> {
        let s = format!(
            r#"<DataObject ObjectType="DPUfsImport">
<Attribute Name="PIM_DP_UFS_INTERFACE_VERSION" PMSVR="IString">{version}</Attribute>
<Attribute Name="PIM_DP_UFS_BARCODE" PMSVR="IString">RFAxOC0yMzIxQg==</Attribute>
<Attribute Name="PIM_DP_SCANNED_IMAGES" PMSVR="IDataObjectArray"><Array>
<DataObject ObjectType="DPScannedImage">
<Attribute Name="PIM_DP_IMAGE_TYPE" PMSVR="IString">WSI</Attribute>
<Attribute Name="UFS_IMAGE_GENERAL_HEADERS" PMSVR="IDataObjectArray"><Array>
<DataObject ObjectType="UFSImageGeneralHeader">
<Attribute Name="UFS_IMAGE_NUMBER_OF_BLOCKS" PMSVR="IUInt32">196632</Attribute>
<Attribute Name="UFS_IMAGE_DIMENSIONS" PMSVR="IDataObjectArray"><Array>
<DataObject ObjectType="UFSImageDimension">
<Attribute Name="UFS_IMAGE_DIMENSION_NAME" PMSVR="IString">x</Attribute>
<Attribute Name="UFS_IMAGE_DIMENSION_SCALE_FACTOR" PMSVR="IDouble">0.25</Attribute></DataObject>
<DataObject ObjectType="UFSImageDimension">
<Attribute Name="UFS_IMAGE_DIMENSION_NAME" PMSVR="IString">y</Attribute>
<Attribute Name="UFS_IMAGE_DIMENSION_SCALE_FACTOR" PMSVR="IDouble">0.25</Attribute></DataObject>
<DataObject ObjectType="UFSImageDimension">
<Attribute Name="UFS_IMAGE_DIMENSION_NAME" PMSVR="IString">component</Attribute>
<Attribute Name="UFS_IMAGE_DIMENSION_DISCRETE_VALUES_STRING" PMSVR="IStringArray">&quot;Y&quot; &quot;Co&quot; &quot;Cg&quot;</Attribute></DataObject>
<DataObject ObjectType="UFSImageDimension">
<Attribute Name="UFS_IMAGE_DIMENSION_NAME" PMSVR="IString">scale</Attribute></DataObject>
<DataObject ObjectType="UFSImageDimension">
<Attribute Name="UFS_IMAGE_DIMENSION_NAME" PMSVR="IString">waveletcoef</Attribute></DataObject>
</Array></Attribute>
<Attribute Name="UFS_IMAGE_DIMENSION_RANGES" PMSVR="IDataObjectArray"><Array>
<DataObject ObjectType="UFSImageDimensionRange"><Attribute Name="UFS_IMAGE_DIMENSION_RANGE" PMSVR="IUInt32Array">{x}</Attribute></DataObject>
<DataObject ObjectType="UFSImageDimensionRange"><Attribute Name="UFS_IMAGE_DIMENSION_RANGE" PMSVR="IUInt32Array">{y}</Attribute></DataObject>
<DataObject ObjectType="UFSImageDimensionRange"><Attribute Name="UFS_IMAGE_DIMENSION_RANGE" PMSVR="IUInt32Array">{component}</Attribute></DataObject>
<DataObject ObjectType="UFSImageDimensionRange"><Attribute Name="UFS_IMAGE_DIMENSION_RANGE" PMSVR="IUInt32Array">{scale}</Attribute></DataObject>
<DataObject ObjectType="UFSImageDimensionRange"><Attribute Name="UFS_IMAGE_DIMENSION_RANGE" PMSVR="IUInt32Array">0 1 3</Attribute></DataObject>
</Array></Attribute>
</DataObject></Array></Attribute>
</DataObject>
<DataObject ObjectType="DPScannedImage">
<Attribute Name="PIM_DP_IMAGE_TYPE" PMSVR="IString">LABELIMAGE</Attribute>
<Attribute Name="PIM_DP_IMAGE_DATA" PMSVR="IString">Zm9vYmFy</Attribute>
</DataObject>
</Array></Attribute></DataObject>"#
        );
        let mut b = s.into_bytes();
        b.push(xml::HEADER_TERMINATOR);
        b.extend_from_slice(&[0xAA; 8]);
        b
    }

    /// A barcode that is not strict base64 is kept as written, even where a
    /// relaxed decoder would read the missing padding past.
    #[test]
    fn a_barcode_is_decoded_only_when_it_is_strict_base64() {
        assert_eq!(decode_barcode("RFAxOC0yMzIxQg=="), "DP18-2321B");
        assert_eq!(decode_barcode("RFAxOC0yMzIxQg"), "RFAxOC0yMzIxQg");
        assert_eq!(decode_barcode("SLIDE-0042"), "SLIDE-0042");
    }

    #[test]
    fn reads_geometry_and_images() {
        let d = doc("100.4", "0 1 52761", "0 1 48279");
        let h = Header::parse(&d).unwrap();
        assert_eq!(h.version, Version::V2);
        assert_eq!(h.barcode.as_deref(), Some("DP18-2321B"));
        assert_eq!(h.images.len(), 2);
        let wsi = h.image(ImageKind::Wsi).unwrap();
        let g = wsi.general.as_ref().unwrap();
        assert_eq!(g.dimensions(), Some((52762, 48280)));
        assert_eq!(g.levels(), 7);
        assert_eq!(g.components(), 3);
        assert_eq!(g.mpp(), Some((0.25, 0.25)));
        assert_eq!(g.dim("component").unwrap().values, ["Y", "Co", "Cg"]);
        assert_eq!(h.image(ImageKind::Label).unwrap().data(&d).as_deref(), Some(&b"foobar"[..]));
        // Pixel data starts one byte past the terminator.
        assert_eq!(h.data_offset, (d.len() - 8) as u64);
    }

    /// The v1 fixture's axes do not start at zero, so the width is
    /// `(end - start) / step + 1`.
    ///
    /// Taking `end + 1` would report a 52443-wide slide where the file says
    /// 38912.
    #[test]
    fn a_non_zero_origin_shortens_the_image() {
        let d = doc("5.0", "13531 1 52442", "22053 1 96804");
        let h = Header::parse(&d).unwrap();
        assert_eq!(h.version, Version::V1);
        let g = h.image(ImageKind::Wsi).unwrap().general.as_ref().unwrap();
        assert_eq!(g.dimensions(), Some((38912, 74752)));
        assert_ne!(g.dimensions(), Some((52443, 96805)));
    }

    #[test]
    fn range_counts_inclusively_and_survives_a_zero_step() {
        assert_eq!(Range { start: 0, step: 1, end: 6 }.count(), 7);
        assert_eq!(Range { start: 0, step: 2, end: 254 }.count(), 128);
        assert_eq!(Range { start: 0, step: 0, end: 0 }.count(), 1);
    }

    /// A range is three numbers of the file's, and the count of one that
    /// spans more than an `i64` holds is the largest there is.
    #[test]
    fn a_range_wider_than_any_axis_is_counted_without_wrapping() {
        assert_eq!(Range { start: i64::MIN, step: 1, end: i64::MAX }.count(), u64::MAX);
        assert_eq!(Range { start: -2, step: 1, end: i64::MAX }.count(), i64::MAX as u64 + 3);
        assert_eq!(Range { start: i64::MIN, step: i64::MAX, end: i64::MAX }.count(), 3);
        assert_eq!(Range { start: 5, step: 1, end: 4 }.count(), 1);
    }

    /// More scales or components than a `u32` counts are the most it counts,
    /// where cutting the count to its low bits made 2^32 scales none at all.
    #[test]
    fn a_count_past_a_u32_is_not_cut_to_its_low_bits() {
        for (range, want) in [("0 1 4294967295", u32::MAX), ("0 1 4294967301", u32::MAX), ("0 1 7", 8)] {
            let d = doc_of("100.4", ["0 1 52761", "0 1 48279", range, range]);
            let h = Header::parse(&d).unwrap();
            let g = h.image(ImageKind::Wsi).unwrap().general.as_ref().unwrap();
            assert_eq!((g.levels(), g.components()), (want, want), "{range}");
        }
    }

    #[test]
    fn quoted_word_lists_split_on_quotes() {
        assert_eq!(quoted_words(r#""LL" "LH" "HL" "HH""#), ["LL", "LH", "HL", "HH"]);
        assert_eq!(quoted_words(""), Vec::<String>::new());
    }

    #[test]
    fn an_unknown_interface_version_is_refused_by_name() {
        let d = doc("7.2", "0 1 10", "0 1 10");
        let msg = Header::parse(&d).unwrap_err().to_string();
        assert!(msg.contains("7.2"), "{msg}");
    }

    #[test]
    fn a_header_with_no_terminator_is_an_error() {
        let msg = Header::parse(b"<DataObject ObjectType=\"DPUfsImport\"/>")
            .unwrap_err()
            .to_string();
        assert!(msg.contains("0x04"), "{msg}");
    }
}
