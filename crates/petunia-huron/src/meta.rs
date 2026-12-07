// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The Huron `ImageDescription` block, one `Key = Value` pair per line.
//!
//! ```text
//! Scan Size = 2.41x4.20 mm
//! Image Dimensions = 6022x10503 Pixels
//! Resolution = 0.40 um
//! Source = Bright Field
//! Compress Option = JPEG
//! DeviceID = LE176
//! ```
//!
//! Both keys and values contain spaces, so the split is on the first `=` only.
//! Everything is kept as a string and surfaced under `huron.*`; the typed
//! accessors pull out the two values the reader acts on.

use std::collections::BTreeMap;

/// The parsed base-IFD description.
#[derive(Debug, Clone, Default)]
pub struct Meta {
    fields: BTreeMap<String, String>,
}

impl Meta {
    pub fn parse(description: &str) -> Self {
        let mut fields = BTreeMap::new();
        for line in description.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let (k, v) = (k.trim(), v.trim());
            if !k.is_empty() && !v.is_empty() {
                fields.insert(k.to_string(), v.to_string());
            }
        }
        Meta { fields }
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.fields.get(key).map(String::as_str)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.fields.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }

    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Microns per pixel from `Resolution = 0.40 um`.
    ///
    /// The read is unit-gated. A number whose unit was not recognised is not a
    /// resolution, so it yields `None` rather than a silently wrong scale.
    pub fn mpp(&self) -> Option<f64> {
        let raw = self.get("Resolution")?;
        let (value, unit) = raw.split_once(char::is_whitespace)?;
        if !unit.trim().eq_ignore_ascii_case("um") {
            return None;
        }
        let v: f64 = value.trim().parse().ok()?;
        (v.is_finite() && v > 0.0).then_some(v)
    }

    /// Physical scan extent in microns from `Scan Size = 2.41x4.20 mm`.
    ///
    /// Nothing is derived from it. It is the cross-check that [`Meta::mpp`] was
    /// read from the right key, since `width * mpp` reproduces it to within the
    /// two decimals the file states.
    pub fn scan_size_um(&self) -> Option<(f64, f64)> {
        let raw = self.get("Scan Size")?;
        let (dims, unit) = raw.split_once(char::is_whitespace)?;
        let scale = match unit.trim().to_ascii_lowercase().as_str() {
            "mm" => 1000.0,
            "um" => 1.0,
            _ => return None,
        };
        let (w, h) = dims.split_once(['x', 'X'])?;
        let w: f64 = w.trim().parse().ok()?;
        let h: f64 = h.trim().parse().ok()?;
        Some((w * scale, h * scale))
    }

    /// `Image Dimensions = 6022x10503 Pixels`.
    pub fn image_dimensions(&self) -> Option<(u32, u32)> {
        let raw = self.get("Image Dimensions")?;
        let dims = raw.split_whitespace().next()?;
        let (w, h) = dims.split_once(['x', 'X'])?;
        Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "Scan Size = 2.41x4.20 mm\n\
                          Image Dimensions = 6022x10503 Pixels\n\
                          Resolution = 0.40 um\n\
                          Source = Bright Field\n\
                          Compress Option = JPEG\n\
                          Image Quality = 0.900000\n\
                          DeviceID = LE176\n";

    #[test]
    fn parses_the_corpus_description() {
        let m = Meta::parse(SAMPLE);
        assert_eq!(m.get("Source"), Some("Bright Field"));
        assert_eq!(m.get("DeviceID"), Some("LE176"));
        // The key itself contains a space, which is why the split is on the
        // first `=` and not on whitespace.
        assert_eq!(m.get("Compress Option"), Some("JPEG"));
        assert_eq!(m.mpp(), Some(0.40));
        assert_eq!(m.image_dimensions(), Some((6022, 10503)));
        let (w, h) = m.scan_size_um().unwrap();
        assert!((w - 2410.0).abs() < 1e-6 && (h - 4200.0).abs() < 1e-6);
    }

    /// Whether the stated extent equals pixels times microns per pixel.
    ///
    /// Not an epsilon comparison. `Scan Size` is written in millimetres to two
    /// decimals, so 6022 px at 0.40 um is 2408.8 um but is stated as `2.41`,
    /// off by 1.2 um, which no meaningful tolerance would accept. The check is
    /// that the computed extent rounds to what the file says, which is exact
    /// and still fails when the pixel size is wrong.
    #[test]
    fn scan_size_agrees_with_dimensions_times_mpp() {
        let m = Meta::parse(SAMPLE);
        let (pw, ph) = m.image_dimensions().unwrap();
        let (sw, sh) = m.scan_size_um().unwrap();
        let mpp = m.mpp().unwrap();
        let round_mm = |um: f64| (um / 1000.0 * 100.0).round() / 100.0;
        assert_eq!(round_mm(f64::from(pw) * mpp), round_mm(sw), "width");
        assert_eq!(round_mm(f64::from(ph) * mpp), round_mm(sh), "height");
    }

    #[test]
    fn an_unrecognised_resolution_unit_is_absent_not_guessed() {
        assert_eq!(Meta::parse("Resolution = 0.40 nm").mpp(), None);
        assert_eq!(Meta::parse("Resolution = 0.40").mpp(), None);
        assert_eq!(Meta::parse("Resolution = abc um").mpp(), None);
        assert_eq!(Meta::parse("Resolution = -1 um").mpp(), None);
        assert_eq!(Meta::parse("Resolution = 0 um").mpp(), None);
    }

    #[test]
    fn tolerates_junk_and_blank_lines() {
        let m = Meta::parse("\n\nnot a pair\nResolution = 0.25 um\n\n= novalue\nkey =\n");
        assert_eq!(m.mpp(), Some(0.25));
        assert_eq!(m.get("key"), None);
    }

    #[test]
    fn an_empty_description_is_empty_not_an_error() {
        let m = Meta::parse("");
        assert!(m.is_empty());
        assert_eq!(m.mpp(), None);
        assert_eq!(m.scan_size_um(), None);
    }
}
