// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The Ventana XMP block in TIFF tag 700, and the parts this reader acts on.
//!
//! A BIF holds two different XMP documents. The associated IFDs carry a short
//! one with only `<iScan>` and its `<AOIn>` children. The base IFD carries the
//! real one, megabytes of it, wrapping the same `<iScan>` in an `<EncodeInfo>`,
//! `<SlideInfo>` and `<SlideStitchInfo>` tree, plus one `<ImageInfo>` per area
//! of interest and a `<TileJointInfo>` per pair of adjacent camera frames.
//!
//! Both spellings of the root occur, `<iScan>` alone and `<Metadata><iScan>`,
//! and attribute quoting differs between them, so the scanner here accepts
//! either and assumes nothing beyond `name="value"` pairs inside a start tag.
//! That also means no XML parser dependency, which would otherwise be the
//! largest in the crate.

use std::collections::BTreeMap;

/// Attributes of one start tag.
pub type Attrs = BTreeMap<String, String>;

/// Find every `<name ...>` start tag and return its attributes, in document
/// order.
///
/// Matches both `<name .../>` and `<name ...>`.
pub fn elements(xml: &str, name: &str) -> Vec<Attrs> {
    StartTags::new(xml, name).map(parse_attrs).collect()
}

/// The first `<name ...>` element's attributes.
pub fn element(xml: &str, name: &str) -> Option<Attrs> {
    StartTags::new(xml, name).next().map(parse_attrs)
}

/// The text of each `<name ...>` start tag after its name, up to the `>` that
/// closes it, in document order. A `>` inside a quoted value does not close it.
struct StartTags<'a> {
    xml: &'a str,
    needle: String,
    from: usize,
}

impl<'a> StartTags<'a> {
    fn new(xml: &'a str, name: &str) -> Self {
        StartTags { xml, needle: format!("<{name}"), from: 0 }
    }
}

impl<'a> Iterator for StartTags<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        let (xml, bytes) = (self.xml, self.xml.as_bytes());
        loop {
            // Each `<` is found on its own and the name compared there,
            // which is cheaper than setting up a search for the whole
            // needle on every call.
            let start = self.from + xml.get(self.from..)?.find('<')?;
            if !bytes[start..].starts_with(self.needle.as_bytes()) {
                self.from = start + 1;
                continue;
            }
            let after = start + self.needle.len();
            self.from = after;
            // `<iScan` must not also match `<iScanFoo`: the next byte has to
            // end the element name.
            match bytes.get(after) {
                Some(c) if c.is_ascii_whitespace() || *c == b'>' || *c == b'/' => {}
                _ => continue,
            }
            // Scan to the closing `>`, skipping any inside quoted values.
            let mut i = after;
            let mut quote: Option<u8> = None;
            while i < bytes.len() {
                let c = bytes[i];
                match quote {
                    Some(q) if c == q => quote = None,
                    Some(_) => {}
                    None if c == b'"' || c == b'\'' => quote = Some(c),
                    None if c == b'>' => break,
                    None => {}
                }
                i += 1;
            }
            if i >= bytes.len() {
                self.from = bytes.len();
                return None;
            }
            self.from = i;
            return Some(&xml[after..i]);
        }
    }
}

/// Parse `key="value"` / `key='value'` pairs from a start tag's text. A key
/// given twice keeps its last value.
fn parse_attrs(s: &str) -> Attrs {
    AttrPairs { s, i: 0 }.map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

/// The `key="value"` / `key='value'` pairs of a start tag's text, in order, as
/// slices of it.
struct AttrPairs<'a> {
    s: &'a str,
    i: usize,
}

impl<'a> Iterator for AttrPairs<'a> {
    type Item = (&'a str, &'a str);

    fn next(&mut self) -> Option<(&'a str, &'a str)> {
        let (s, b) = (self.s, self.s.as_bytes());
        let mut i = self.i;
        let pair = loop {
            if i >= b.len() {
                break None;
            }
            while i < b.len() && !(b[i].is_ascii_alphabetic() || b[i] == b'_') {
                i += 1;
            }
            let key_start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'-' || b[i] == b':') {
                i += 1;
            }
            if i == key_start {
                break None;
            }
            let key = &s[key_start..i];
            while i < b.len() && b[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= b.len() || b[i] != b'=' {
                continue;
            }
            i += 1;
            while i < b.len() && b[i].is_ascii_whitespace() {
                i += 1;
            }
            let Some(&q) = b.get(i) else { break None };
            if q != b'"' && q != b'\'' {
                continue;
            }
            i += 1;
            let val_start = i;
            while i < b.len() && b[i] != q {
                i += 1;
            }
            let value = &s[val_start..i.min(s.len())];
            i += 1;
            break Some((key, value));
        };
        self.i = i;
        pair
    }
}

/// One area of interest, a serpentine grid of camera frames at a stage
/// position.
///
/// A BIF may hold several, including some that were never scanned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Aoi {
    pub scanned: bool,
    /// Camera frames across and down.
    pub cols: u32,
    pub rows: u32,
    /// One frame's pixel size.
    pub frame_width: u32,
    pub frame_height: u32,
}

/// Mean overlap between adjacent camera frames, in pixels.
///
/// Each is the mean of the non-zero overlaps in that direction. A
/// `<TileJointInfo>` with `FlagJoined="0"` carries a zero overlap, and those
/// are joins the scanner's registration declined rather than joins with no
/// overlap; counting them would halve the mean and stretch the slide. A
/// direction whose joined frames all measured zero has an overlap of 0 (the
/// frames abut).
///
/// The values are fractional, because the frame advance is non-integral, which
/// is why the stitched width is not the frame count times any whole number.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Overlap {
    pub x: f64,
    pub y: f64,
}

/// The Ventana metadata this reader uses.
#[derive(Debug, Clone, Default)]
pub struct Meta {
    /// Every attribute of `<iScan>`, surfaced as `ventana.*`.
    pub iscan: Attrs,
    /// One entry per `<ImageInfo>`, i.e. per area of interest.
    pub aois: Vec<Aoi>,
    /// Mean non-zero frame overlap, when the document carries joint records.
    pub overlap: Option<Overlap>,
}

impl Meta {
    pub fn parse(xml: &str) -> Self {
        let iscan = element(xml, "iScan").unwrap_or_default();
        let aois = elements(xml, "ImageInfo")
            .into_iter()
            .map(|a| {
                let n = |k: &str| a.get(k).and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
                Aoi {
                    // Absent means scanned: the short XMP on the associated
                    // IFDs omits the flag, and the 2011 files omit it too.
                    scanned: a.get("AOIScanned").map(|v| v != "0").unwrap_or(true),
                    cols: n("NumCols"),
                    rows: n("NumRows"),
                    frame_width: n("Width"),
                    frame_height: n("Height"),
                }
            })
            .collect();
        let overlap = mean_overlap(xml);
        Meta { iscan, aois, overlap }
    }

    /// Whether this is a Ventana document, keyed on an `<iScan>` element.
    pub fn is_ventana(xml: &str) -> bool {
        element(xml, "iScan").is_some()
    }

    /// Microns per pixel from `ScanRes`.
    ///
    /// The value is already in microns, so there is no unit to normalise, but
    /// it is still range-checked. A `ScanRes` of 0 would make every
    /// physical-resolution query succeed at a meaningless scale.
    pub fn mpp(&self) -> Option<f64> {
        let v: f64 = self.iscan.get("ScanRes")?.trim().parse().ok()?;
        (v.is_finite() && (0.01..=10.0).contains(&v)).then_some(v)
    }

    /// Objective power from `Magnification`.
    pub fn objective_power(&self) -> Option<f64> {
        let v: f64 = self.iscan.get("Magnification")?.trim().parse().ok()?;
        (v.is_finite() && v > 0.0).then_some(v)
    }

    pub fn scanner_model(&self) -> Option<&str> {
        self.iscan.get("ScannerModel").map(String::as_str).filter(|s| !s.is_empty())
    }

    /// The areas of interest the scanner imaged.
    pub fn scanned_aois(&self) -> Vec<&Aoi> {
        self.aois.iter().filter(|a| a.scanned).collect()
    }
}

/// Mean non-zero `OverlapX` and `OverlapY` over the joint records.
///
/// A joint is horizontal or vertical per its `Direction`, and only the parallel
/// component is an overlap. On a horizontal joint `OverlapY` is a registration
/// residual, and mixing the two would pull both means toward each other.
///
/// This scans the document rather than building a tree, since a base-IFD XMP
/// can hold tens of thousands of these and only four fields are needed from
/// each. They are read as slices of the document, so the scan allocates
/// nothing per element.
fn mean_overlap(xml: &str) -> Option<Overlap> {
    let (mut sx, mut nx, mut sy, mut ny) = (0i64, 0i64, 0i64, 0i64);
    // Whether a joint the scanner did join measured zero, in each direction.
    let (mut zero_x, mut zero_y) = (false, false);
    for tag in StartTags::new(xml, "TileJointInfo") {
        // A key given twice keeps its last value, as in [`parse_attrs`].
        let (mut dir, mut flag, mut ox, mut oy) = (None, None, None, None);
        for (k, v) in (AttrPairs { s: tag, i: 0 }) {
            match k {
                "Direction" => dir = Some(v),
                "FlagJoined" => flag = Some(v),
                "OverlapX" => ox = Some(v),
                "OverlapY" => oy = Some(v),
                _ => {}
            }
        }
        let dir = dir.unwrap_or("");
        let joined = flag != Some("0");
        let get = |v: Option<&str>| v.and_then(|v| v.parse::<i64>().ok()).unwrap_or(0);
        match dir {
            "RIGHT" | "LEFT" => {
                let v = get(ox);
                if v > 0 {
                    sx += v;
                    nx += 1;
                } else if joined {
                    zero_x = true;
                }
            }
            "UP" | "DOWN" => {
                let v = get(oy);
                if v > 0 {
                    sy += v;
                    ny += 1;
                } else if joined {
                    zero_y = true;
                }
            }
            _ => {}
        }
    }
    if nx == 0 && ny == 0 && !zero_x && !zero_y {
        return None;
    }
    Some(Overlap {
        x: if nx > 0 { sx as f64 / nx as f64 } else { 0.0 },
        y: if ny > 0 { sy as f64 / ny as f64 } else { 0.0 },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The newer spelling, a `<Metadata>` root with double-quoted attributes.
    const DP200: &str = r#"<?xml version='1.0' encoding='utf-8' ?>
<Metadata>
  <iScan Mode="brightfield" Magnification="40" ScanRes="0.25"
   ScannerModel="VENTANA DP 200" Z-layers="1">
    <AOI0 Left="297" Top="2323" Right="574" Bottom="2069"/>
  </iScan>
  <SlideStitchInfo Left="-1">
    <ImageInfo AOIScanned="1" AOIIndex="0" NumRows="21" NumCols="23"
     Width="1024" Height="1024" Pos-X="25165" Pos-Y="175179">
      <TileJointInfo FlagJoined="1" Direction="LEFT" Tile1="1" Tile2="2" OverlapX="0" OverlapY="0"/>
    </ImageInfo>
  </SlideStitchInfo>
</Metadata>"#;

    /// The older spelling, with `<iScan>` as root and single-quoted attributes.
    const ISCAN_HT: &str = r#"<iScan Magnification='40' ScanRes='0.23250' UnitNumber='BI10N0306'
 UserName='admin' BuildVersion='3.3.1.1' ShowLabel='1'>
<AOI0 Left="97" Top="471" Right="941" Bottom="1431"/>
</iScan>"#;

    #[test]
    fn reads_both_document_spellings() {
        for (xml, mpp, model) in [
            (DP200, 0.25, Some("VENTANA DP 200")),
            (ISCAN_HT, 0.2325, None),
        ] {
            assert!(Meta::is_ventana(xml));
            let m = Meta::parse(xml);
            assert_eq!(m.mpp(), Some(mpp));
            assert_eq!(m.objective_power(), Some(40.0));
            assert_eq!(m.scanner_model(), model);
        }
    }

    #[test]
    fn reads_the_areas_of_interest() {
        let m = Meta::parse(DP200);
        assert_eq!(m.aois.len(), 1);
        assert_eq!(
            m.aois[0],
            Aoi { scanned: true, cols: 23, rows: 21, frame_width: 1024, frame_height: 1024 }
        );
        assert_eq!(m.scanned_aois().len(), 1);
        // The 2011 files carry no ImageInfo in their *short* XMP at all.
        assert!(Meta::parse(ISCAN_HT).aois.is_empty());
    }

    /// `AOIScanned="0"` marks an area the operator defined but the scanner
    /// never imaged.
    ///
    /// Counting it would misjudge whether a slide is multi-AOI.
    #[test]
    fn unscanned_areas_are_excluded() {
        let xml = r#"<Metadata>
          <iScan ScanRes="0.2325"/>
          <ImageInfo AOIScanned="1" NumRows="17" NumCols="11" Width="1024" Height="1360"/>
          <ImageInfo AOIScanned="0" NumRows="10" NumCols="12" Width="1024" Height="1360"/>
          <ImageInfo AOIScanned="1" NumRows="61" NumCols="95" Width="1024" Height="1360"/>
        </Metadata>"#;
        let m = Meta::parse(xml);
        assert_eq!(m.aois.len(), 3);
        let s = m.scanned_aois();
        assert_eq!(s.len(), 2);
        assert_eq!((s[0].cols, s[0].rows), (11, 17));
        assert_eq!((s[1].cols, s[1].rows), (95, 61));
    }

    /// The element scan must not confuse a prefix for the whole name, or a
    /// `>` inside a quoted value for the end of the tag.
    #[test]
    fn element_matching_is_exact_and_quote_aware() {
        assert!(elements("<iScanFoo a='1'/>", "iScan").is_empty());
        let e = elements(r#"<iScan note="a > b" ScanRes="0.5"/>"#, "iScan");
        assert_eq!(e.len(), 1);
        assert_eq!(e[0].get("note").map(String::as_str), Some("a > b"));
        assert_eq!(e[0].get("ScanRes").map(String::as_str), Some("0.5"));
    }

    #[test]
    fn implausible_scan_res_is_absent_not_zero() {
        for bad in ["0", "-1", "0.0001", "abc", ""] {
            let xml = format!("<iScan ScanRes='{bad}'/>");
            assert_eq!(Meta::parse(&xml).mpp(), None, "ScanRes={bad:?}");
        }
    }

    /// Joined frames that all measured zero abut, so the overlap is 0 rather
    /// than unknown. Only declined joins carry no measurement at all.
    #[test]
    fn joined_zero_overlaps_are_zero_not_unknown() {
        let joints = |flag: &str| {
            format!(
                r#"<ImageInfo NumRows="2" NumCols="2">
                <TileJointInfo FlagJoined="{flag}" Direction="RIGHT" Tile1="1" Tile2="2" OverlapX="0" OverlapY="0"/>
                <TileJointInfo FlagJoined="{flag}" Direction="UP" Tile1="1" Tile2="4" OverlapX="0" OverlapY="0"/>
                </ImageInfo>"#
            )
        };
        assert_eq!(mean_overlap(&joints("1")), Some(Overlap { x: 0.0, y: 0.0 }));
        assert_eq!(mean_overlap(&joints("0")), None);
        assert_eq!(mean_overlap("<ImageInfo/>"), None);

        // A measured overlap still sets the mean, and zero joints stay out of it.
        let mixed = r#"<TileJointInfo FlagJoined="1" Direction="RIGHT" OverlapX="40"/>
            <TileJointInfo FlagJoined="1" Direction="RIGHT" OverlapX="0"/>
            <TileJointInfo FlagJoined="1" Direction="UP" OverlapY="0"/>"#;
        assert_eq!(mean_overlap(mixed), Some(Overlap { x: 40.0, y: 0.0 }));
    }

    #[test]
    fn a_non_ventana_document_is_rejected() {
        assert!(!Meta::is_ventana("<xmpmeta><rdf:RDF/></xmpmeta>"));
        assert!(!Meta::is_ventana(""));
    }
}
