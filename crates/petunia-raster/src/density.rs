// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Pixel density as a JPEG or PNG states it, and the pixel size it implies.
//!
//! Both formats carry a density meant for printing. JPEG has the JFIF `APP0`
//! density and the EXIF `XResolution` / `YResolution`; PNG has `pHYs`. A
//! camera or export routinely leaves it at a placeholder such as 72 dpi,
//! which reads as 353 µm/px. So the pixel size is reported only when it
//! lands in the band real slides occupy, as the generic TIFF reader does, and
//! the raw values are always kept under `jpeg.*` / `png.*`.

use petunia_core::{Metadata, metadata};

/// Plausible microscopy pixel size, micrometres per pixel.
const PLAUSIBLE_MPP: std::ops::RangeInclusive<f64> = 0.01..=10.0;

/// Pixels per unit along x and y, with the unit's length in micrometres.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Density {
    x: f64,
    y: f64,
    um_per_unit: f64,
}

impl Density {
    /// Micrometres per pixel along one axis, when plausible.
    fn mpp(self, pixels_per_unit: f64) -> Option<f64> {
        (pixels_per_unit > 0.0)
            .then_some(self.um_per_unit / pixels_per_unit)
            .filter(|mpp| PLAUSIBLE_MPP.contains(mpp))
    }
}

#[cfg(feature = "jpeg")]
/// Record a JPEG's JFIF and EXIF densities under `jpeg.*`, and the pixel size
/// of the first that is plausible, EXIF first.
///
/// `head` holds the stream through its first scan header at least.
pub(crate) fn jpeg(head: &[u8], meta: &mut Metadata) {
    let (mut jfif, mut exif) = (None, None);
    for (marker, payload) in jpeg_segments(head) {
        match marker {
            0xE0 if jfif.is_none() => jfif = payload.strip_prefix(b"JFIF\0").and_then(|p| read_jfif(p, meta)),
            0xE1 if exif.is_none() => exif = payload.strip_prefix(b"Exif\0\0").and_then(|p| read_exif(p, meta)),
            _ => {}
        }
    }
    let found = [exif, jfif];
    let x = found.iter().flatten().find_map(|d| d.mpp(d.x));
    let y = found.iter().flatten().find_map(|d| d.mpp(d.y));
    insert_mpp(meta, x, y);
}

#[cfg(feature = "png")]
/// Record a PNG's `pHYs` under `png.*`, and its pixel size when plausible.
///
/// `chunks` is the stream from its signature, through the chunks before the
/// image data at least.
pub(crate) fn png(chunks: &[u8], meta: &mut Metadata) {
    let Some(p) = png_chunks(chunks).find_map(|(kind, data)| (kind == *b"pHYs").then_some(data)) else {
        return;
    };
    if p.len() < 9 {
        return;
    }
    let (x, y, unit) = (be32(&p[0..4]), be32(&p[4..8]), p[8]);
    meta.insert("png.pixels_per_unit_x", x.to_string());
    meta.insert("png.pixels_per_unit_y", y.to_string());
    meta.insert("png.unit", if unit == 1 { "metre" } else { "unknown" });
    if unit == 1 {
        let d = Density { x: f64::from(x), y: f64::from(y), um_per_unit: 1e6 };
        insert_mpp(meta, d.mpp(d.x), d.mpp(d.y));
    }
}

fn insert_mpp(meta: &mut Metadata, x: Option<f64>, y: Option<f64>) {
    if let Some(x) = x {
        meta.insert(metadata::MPP_X, x.to_string());
    }
    if let Some(y) = y {
        meta.insert(metadata::MPP_Y, y.to_string());
    }
}

#[cfg(feature = "jpeg")]
/// The version, units, and x and y density of a JFIF `APP0` after its
/// identifier.
fn read_jfif(p: &[u8], meta: &mut Metadata) -> Option<Density> {
    if p.len() < 7 {
        return None;
    }
    let (units, x, y) = (p[2], be16(&p[3..5]), be16(&p[5..7]));
    meta.insert("jpeg.jfif_units", units.to_string());
    meta.insert("jpeg.jfif_x_density", x.to_string());
    meta.insert("jpeg.jfif_y_density", y.to_string());
    let um_per_unit = match units {
        1 => 25_400.0,
        2 => 10_000.0,
        // 0 states an aspect ratio, not a density.
        _ => return None,
    };
    Some(Density { x: f64::from(x), y: f64::from(y), um_per_unit })
}

#[cfg(feature = "jpeg")]
/// EXIF `IFD0`'s `XResolution`, `YResolution` and `ResolutionUnit`, from the
/// TIFF structure after the `Exif` identifier.
fn read_exif(t: &[u8], meta: &mut Metadata) -> Option<Density> {
    let le = match t.get(..4)? {
        b"II*\0" => true,
        b"MM\0*" => false,
        _ => return None,
    };
    let u16_at = |o: usize| t.get(o..o + 2).map(|b| if le { u16::from_le_bytes([b[0], b[1]]) } else { u16::from_be_bytes([b[0], b[1]]) });
    let u32_at = |o: usize| {
        t.get(o..o + 4).map(|b| {
            let b = [b[0], b[1], b[2], b[3]];
            if le { u32::from_le_bytes(b) } else { u32::from_be_bytes(b) }
        })
    };
    let ifd = u32_at(4)? as usize;
    let count = usize::from(u16_at(ifd)?);
    let (mut x, mut y, mut unit) = (None, None, 2u16);
    for i in 0..count {
        let e = ifd + 2 + i * 12;
        let (Some(tag), Some(value)) = (u16_at(e), u32_at(e + 8)) else { break };
        let rational = || {
            let (n, d) = (u32_at(value as usize)?, u32_at(value as usize + 4)?);
            (d != 0).then(|| f64::from(n) / f64::from(d))
        };
        match tag {
            0x011A => x = rational(),
            0x011B => y = rational(),
            0x0128 => unit = u16_at(e + 8).unwrap_or(2),
            _ => {}
        }
    }
    if let Some(x) = x {
        meta.insert("jpeg.exif_x_resolution", x.to_string());
    }
    if let Some(y) = y {
        meta.insert("jpeg.exif_y_resolution", y.to_string());
    }
    meta.insert("jpeg.exif_resolution_unit", unit.to_string());
    let um_per_unit = match unit {
        2 => 25_400.0,
        3 => 10_000.0,
        _ => return None,
    };
    Some(Density { x: x?, y: y?, um_per_unit })
}

#[cfg(feature = "jpeg")]
/// The marker segments before a JPEG's first scan, as `(marker, payload)`.
fn jpeg_segments(b: &[u8]) -> impl Iterator<Item = (u8, &[u8])> {
    let mut at = 2;
    std::iter::from_fn(move || {
        loop {
            if b.get(at) != Some(&0xFF) {
                return None;
            }
            while b.get(at) == Some(&0xFF) {
                at += 1;
            }
            let marker = *b.get(at)?;
            at += 1;
            // Standalone markers carry no length.
            if matches!(marker, 0x01 | 0xD0..=0xD7) {
                continue;
            }
            if matches!(marker, 0xDA | 0xD9) {
                return None;
            }
            let len = usize::from(be16(b.get(at..at + 2)?));
            let payload = b.get(at + 2..at + len.max(2))?;
            at += len.max(2);
            return Some((marker, payload));
        }
    })
}

#[cfg(feature = "png")]
/// A PNG's chunks after its signature, as `(type, data)`, stopping at the
/// first image data or where the bytes run out.
fn png_chunks(b: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    let mut at = 8;
    std::iter::from_fn(move || {
        let len = be32(b.get(at..at + 4)?) as usize;
        let kind: [u8; 4] = b.get(at + 4..at + 8)?.try_into().ok()?;
        if &kind == b"IDAT" {
            return None;
        }
        let data = b.get(at + 8..(at + 8).checked_add(len)?)?;
        at += 12 + len;
        Some((kind, data))
    })
}

#[cfg(feature = "jpeg")]
fn be16(b: &[u8]) -> u16 {
    u16::from_be_bytes([b[0], b[1]])
}

#[cfg(feature = "png")]
fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "jpeg")]
    fn jfif(units: u8, x: u16, y: u16) -> Vec<u8> {
        let mut b = vec![0xFF, 0xD8, 0xFF, 0xE0, 0, 16];
        b.extend_from_slice(b"JFIF\0\x01\x02");
        b.push(units);
        b.extend_from_slice(&x.to_be_bytes());
        b.extend_from_slice(&y.to_be_bytes());
        b.extend_from_slice(&[0, 0, 0xFF, 0xDA]);
        b
    }

    #[cfg(feature = "jpeg")]
    #[test]
    fn a_placeholder_dpi_is_kept_raw_but_not_as_a_pixel_size() {
        let mut meta = Metadata::new();
        jpeg(&jfif(1, 72, 72), &mut meta);
        assert_eq!(meta.get("jpeg.jfif_x_density"), Some("72"));
        assert_eq!(meta.mpp_x(), None);
    }

    #[cfg(feature = "jpeg")]
    #[test]
    fn a_microscope_density_is_a_pixel_size() {
        // 40,000 dots per centimetre is 0.25 µm per pixel.
        let mut meta = Metadata::new();
        jpeg(&jfif(2, 40_000, 40_000), &mut meta);
        assert_eq!(meta.mpp_x(), Some(0.25));
        assert_eq!(meta.mpp_y(), Some(0.25));
    }

    #[cfg(feature = "jpeg")]
    #[test]
    fn an_aspect_ratio_is_no_density() {
        let mut meta = Metadata::new();
        jpeg(&jfif(0, 1, 1), &mut meta);
        assert_eq!(meta.mpp_x(), None);
    }

    #[cfg(feature = "jpeg")]
    #[test]
    fn exif_resolution_reads_in_either_byte_order() {
        for le in [true, false] {
            let w16 = |v: u16| if le { v.to_le_bytes() } else { v.to_be_bytes() };
            let w32 = |v: u32| if le { v.to_le_bytes() } else { v.to_be_bytes() };
            let mut t = Vec::new();
            t.extend_from_slice(if le { b"II*\0" } else { b"MM\0*" });
            t.extend_from_slice(&w32(8));
            t.extend_from_slice(&w16(3));
            // Rationals live after the 3 entries and the next-IFD offset.
            let data = 8 + 2 + 3 * 12 + 4;
            for (tag, ty, value) in [(0x011Au16, 5u16, data as u32), (0x011B, 5, data as u32 + 8), (0x0128, 3, 0)] {
                t.extend_from_slice(&w16(tag));
                t.extend_from_slice(&w16(ty));
                t.extend_from_slice(&w32(1));
                if tag == 0x0128 {
                    t.extend_from_slice(&w16(3));
                    t.extend_from_slice(&[0, 0]);
                } else {
                    t.extend_from_slice(&w32(value));
                }
            }
            t.extend_from_slice(&w32(0));
            for _ in 0..2 {
                t.extend_from_slice(&w32(20_000));
                t.extend_from_slice(&w32(1));
            }
            let mut b = vec![0xFF, 0xD8, 0xFF, 0xE1];
            b.extend_from_slice(&((t.len() + 8) as u16).to_be_bytes());
            b.extend_from_slice(b"Exif\0\0");
            b.extend_from_slice(&t);
            b.extend_from_slice(&[0xFF, 0xDA]);
            let mut meta = Metadata::new();
            jpeg(&b, &mut meta);
            assert_eq!(meta.get("jpeg.exif_resolution_unit"), Some("3"), "le {le}");
            assert_eq!(meta.mpp_x(), Some(0.5), "le {le}");
        }
    }

    #[cfg(feature = "png")]
    fn png_with(chunks: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
        let mut b = b"\x89PNG\r\n\x1a\n".to_vec();
        for (kind, data) in chunks {
            b.extend_from_slice(&(data.len() as u32).to_be_bytes());
            b.extend_from_slice(*kind);
            b.extend_from_slice(data);
            b.extend_from_slice(&[0; 4]);
        }
        b
    }

    #[cfg(feature = "png")]
    #[test]
    fn png_phys_in_metres_is_a_pixel_size() {
        // 4,000,000 pixels per metre is 0.25 µm per pixel.
        let mut phys = 4_000_000u32.to_be_bytes().to_vec();
        phys.extend_from_slice(&4_000_000u32.to_be_bytes());
        phys.push(1);
        let mut meta = Metadata::new();
        png(&png_with(&[(b"IHDR", vec![0; 13]), (b"pHYs", phys)]), &mut meta);
        assert_eq!(meta.mpp_x(), Some(0.25));
        assert_eq!(meta.get("png.unit"), Some("metre"));
    }

    #[cfg(feature = "png")]
    #[test]
    fn png_phys_without_a_unit_is_no_pixel_size() {
        let mut phys = 1u32.to_be_bytes().to_vec();
        phys.extend_from_slice(&1u32.to_be_bytes());
        phys.push(0);
        let mut meta = Metadata::new();
        png(&png_with(&[(b"pHYs", phys)]), &mut meta);
        assert_eq!(meta.mpp_x(), None);
        assert_eq!(meta.get("png.unit"), Some("unknown"));
    }

    #[cfg(feature = "png")]
    #[test]
    fn png_chunks_stop_at_the_image_data() {
        let b = png_with(&[(b"IHDR", vec![0; 13]), (b"IDAT", vec![1; 4]), (b"pHYs", vec![0; 9])]);
        let kinds: Vec<_> = png_chunks(&b).map(|(k, _)| k).collect();
        assert_eq!(kinds, vec![*b"IHDR"]);
    }
}
