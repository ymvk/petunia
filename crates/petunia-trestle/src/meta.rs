// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Trestle `ImageDescription` metadata.
//!
//! The base IFD's `ImageDescription` is `Key=Value;`-delimited, such as
//! `Objective Power=10;JPEG Quality=75;OverlapsXY= 64 64 32 32 16 16`. The
//! field the reader cannot work without is `OverlapsXY`, holding
//! space-separated per-level `(x, y)` tile overlaps. Without it every reported
//! level extent is too large and every stitch places its tiles wrongly.

/// Parsed `Key=Value` pairs from a Trestle `ImageDescription`.
pub(crate) struct Meta {
    pairs: Vec<(String, String)>,
}

impl Meta {
    pub(crate) fn parse(desc: &str) -> Self {
        let pairs = desc
            .split(';')
            .filter_map(|kv| {
                let (k, v) = kv.trim().split_once('=')?;
                Some((k.trim().to_string(), v.trim().to_string()))
            })
            .collect();
        Meta { pairs }
    }

    pub(crate) fn get(&self, key: &str) -> Option<&str> {
        self.pairs
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    pub(crate) fn pairs(&self) -> &[(String, String)] {
        &self.pairs
    }

    /// `OverlapsXY` as per-level `(overlap_x, overlap_y)` pairs.
    ///
    /// Levels beyond the list have no overlap, and an absent field yields an
    /// empty list.
    pub(crate) fn overlaps(&self) -> Vec<(u32, u32)> {
        let Some(s) = self.get("OverlapsXY") else {
            return Vec::new();
        };
        let nums: Vec<u32> = s.split_whitespace().filter_map(|t| t.parse().ok()).collect();
        nums.chunks(2)
            .filter_map(|c| match c {
                [x, y] => Some((*x, *y)),
                _ => None,
            })
            .collect()
    }

    pub(crate) fn objective(&self) -> Option<f64> {
        self.get("Objective Power").and_then(|v| v.parse().ok())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DESC: &str = "Background Color=E6E6E6;White Balance=C0AAA1;Objective Power=10;JPEG Quality=75;OverlapsXY= 64 64 32 32 16 16";

    #[test]
    fn parses_pairs_and_overlaps() {
        let m = Meta::parse(DESC);
        assert_eq!(m.get("Objective Power"), Some("10"));
        assert_eq!(m.get("Background Color"), Some("E6E6E6"));
        assert_eq!(m.objective(), Some(10.0));
        assert_eq!(m.overlaps(), vec![(64, 64), (32, 32), (16, 16)]);
    }

    #[test]
    fn no_overlaps_when_absent() {
        assert!(Meta::parse("Objective Power=20").overlaps().is_empty());
    }
}
