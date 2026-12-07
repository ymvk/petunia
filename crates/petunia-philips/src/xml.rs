// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Minimal extraction from the `DPUfsImport` XML.
//!
//! The XML in the base IFD's `ImageDescription` is a DICOM-keyed attribute
//! tree. The reader discovers structure from the TIFF IFDs themselves, so only
//! three scalars come from here, namely pixel spacing, the barcode and the
//! manufacturer. Each is the first matching
//! `<Attribute Name="...">value</Attribute>`, which is the WSI's value because
//! the WSI is the first scanned image. Attribute order within a tag varies
//! between writers, so the match keys on `Name=` alone.

/// Value text of the first `<Attribute Name="name" ...>value</Attribute>`.
///
/// `None` when the attribute is absent or self-closing, which is how a field
/// that was edited out is written.
pub(crate) fn attribute(xml: &str, name: &str) -> Option<String> {
    let needle = format!("Name=\"{name}\"");
    let at = xml.find(&needle)?;
    let tag_end = xml[at..].find('>')? + at;
    // A self-closing `<Attribute ... />` has no text value.
    if xml.as_bytes().get(tag_end.wrapping_sub(1)) == Some(&b'/') {
        return None;
    }
    let text_start = tag_end + 1;
    let text_end = xml[text_start..].find('<')? + text_start;
    Some(unescape(xml[text_start..text_end].trim()))
}

fn unescape(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// `DICOM_PIXEL_SPACING` as `(mpp_x, mpp_y)` in micrometres per pixel.
///
/// The attribute holds row spacing then column spacing in millimetres, per
/// DICOM order, so x comes from the column spacing and y from the row spacing.
pub(crate) fn pixel_spacing_um(xml: &str) -> Option<(f64, f64)> {
    let raw = attribute(xml, "DICOM_PIXEL_SPACING")?;
    let nums: Vec<f64> = raw
        .split('"')
        .filter_map(|t| {
            let t = t.trim();
            if t.is_empty() { None } else { t.parse::<f64>().ok() }
        })
        .collect();
    match nums.as_slice() {
        [row, col, ..] => Some((col * 1000.0, row * 1000.0)),
        [v] => Some((v * 1000.0, v * 1000.0)),
        _ => None,
    }
}

/// `PIM_DP_UFS_BARCODE` is base64-encoded; decode to the printed barcode text.
pub(crate) fn barcode(xml: &str) -> Option<String> {
    let b64 = attribute(xml, "PIM_DP_UFS_BARCODE")?;
    let b64 = b64.trim();
    if b64.is_empty() {
        return None;
    }
    let bytes = base64_decode(b64)?;
    let s = String::from_utf8_lossy(&bytes);
    let s = s.trim_end_matches('\0').trim();
    if s.is_empty() { None } else { Some(s.to_string()) }
}

pub(crate) fn manufacturer(xml: &str) -> Option<String> {
    attribute(xml, "DICOM_MANUFACTURER")
}

/// Standard base64 decode (no external dependency).
///
/// Ignores whitespace, returns `None` on an invalid character.
fn base64_decode(s: &str) -> Option<Vec<u8>> {
    fn val(c: u8) -> Option<u8> {
        match c {
            b'A'..=b'Z' => Some(c - b'A'),
            b'a'..=b'z' => Some(c - b'a' + 26),
            b'0'..=b'9' => Some(c - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let clean: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
    let mut out = Vec::with_capacity(clean.len() / 4 * 3);
    for chunk in clean.chunks(4) {
        let mut buf = [0u8; 4];
        let mut n = 0usize;
        for &c in chunk {
            if c == b'=' {
                break;
            }
            buf[n] = val(c)?;
            n += 1;
        }
        if n >= 2 {
            out.push((buf[0] << 2) | (buf[1] >> 4));
        }
        if n >= 3 {
            out.push((buf[1] << 4) | (buf[2] >> 2));
        }
        if n >= 4 {
            out.push((buf[2] << 6) | buf[3]);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"<DataObject ObjectType="DPUfsImport">
        <Attribute Name="DICOM_MANUFACTURER" Group="0x0008" Element="0x0070" PMSVR="IString">Hamamatsu</Attribute>
        <Attribute Name="DICOM_PIXEL_SPACING" Group="0x0028" Element="0x0030" PMSVR="IDoubleArray">&quot;0.000226891&quot; &quot;0.000226907&quot;</Attribute>
        <Attribute Name="PIM_DP_UFS_BARCODE" Group="0x101D" Element="0x1002" PMSVR="IString">MzMxMTk0MA==</Attribute>
        <Attribute Element="0x100A" Group="0x101D" Name="PIIM_DP_SCANNER_CALIBRATION_STATUS" PMSVR="IString">OK</Attribute>
        <Attribute Name="PIM_DP_UFS_BARCODE_EMPTY" />"#;

    #[test]
    fn extracts_attributes_regardless_of_order() {
        assert_eq!(attribute(SAMPLE, "DICOM_MANUFACTURER").as_deref(), Some("Hamamatsu"));
        // Element/Group appear before Name here:
        assert_eq!(
            attribute(SAMPLE, "PIIM_DP_SCANNER_CALIBRATION_STATUS").as_deref(),
            Some("OK")
        );
        // Self-closing yields None.
        assert_eq!(attribute(SAMPLE, "PIM_DP_UFS_BARCODE_EMPTY"), None);
    }

    #[test]
    fn pixel_spacing_to_um() {
        let (x, y) = pixel_spacing_um(SAMPLE).unwrap();
        assert!((x - 0.226907).abs() < 1e-6, "x={x}");
        assert!((y - 0.226891).abs() < 1e-6, "y={y}");
    }

    #[test]
    fn barcode_base64() {
        assert_eq!(barcode(SAMPLE).as_deref(), Some("3311940"));
    }

    #[test]
    fn base64_known_vectors() {
        assert_eq!(base64_decode("NDAxMjU5MA==").unwrap(), b"4012590");
        assert_eq!(base64_decode("TWFu").unwrap(), b"Man");
    }
}
