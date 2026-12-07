// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Parser for the Aperio `ImageDescription` tag payload.
//!
//! Aperio packs slide metadata into the TIFF `ImageDescription` tag (270).
//!
//! ```text
//! Aperio Image Library v10.0.51
//! 46920x33014 [0,100 46000x32914] (256x256) JPEG/RGB Q=30|AppMag = 20|MPP = 0.4990|...
//! ```
//!
//! That is a short header line, an optional comment, then a pipe-separated list
//! of `key = value` fields. This module parses the payload into [`Parsed`], and
//! the scan layer lifts those fields into the shared
//! [`Metadata`](petunia_core::Metadata) bag under the standardised
//! `petunia.*` keys and the raw `aperio.*` ones.
//!
//! Callers normally read metadata through [`petunia_core::Scan::metadata`], on
//! the scan [`crate::Scan::to_scan`] makes, instead.

use std::collections::BTreeMap;

/// Structured view of an Aperio `ImageDescription` payload.
#[derive(Debug, Clone, Default)]
pub struct Parsed {
    /// First line of the description, typically
    /// `"Aperio Image Library v10.0.51"`.
    pub header: String,
    /// Remaining text between the header line and the first `|`, an
    /// Aperio-specific comment that encodes the source region and codec
    /// (e.g. `"46920x33014 [0,100 46000x32914] (256x256) JPEG/RGB Q=30"`).
    pub comment: String,
    /// All pipe-separated `key = value` fields, e.g. `AppMag`, `MPP`,
    /// `ScanScope ID`, `Filename`, `Date`, `Time`, `StripeWidth`.
    ///
    /// Keys are preserved verbatim (including case and spaces).
    pub fields: BTreeMap<String, String>,
}

impl Parsed {
    /// Parse an `ImageDescription` string into structured form.
    ///
    /// The parse never fails. Unparseable fields are dropped, and an empty or
    /// malformed description produces empty and default values.
    pub fn from_description(description: &str) -> Self {
        let mut parts = description.split('|');
        let first = parts.next().unwrap_or("").trim();
        let (header, comment) = match first.split_once('\n') {
            Some((h, c)) => (h.trim().to_string(), c.trim().to_string()),
            None => (first.to_string(), String::new()),
        };
        let mut fields = BTreeMap::new();
        for part in parts {
            if let Some((k, v)) = part.split_once('=') {
                fields.insert(k.trim().to_string(), v.trim().to_string());
            }
        }
        Parsed { header, comment, fields }
    }

    /// Look up a field by its Aperio-cased key (e.g. `"AppMag"`, `"ScanScope
    /// ID"`).
    ///
    /// Returns `None` when the key is absent.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.fields.get(key).map(String::as_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_description() {
        let s = "Aperio Image Library v10.0.51\n46920x33014 (256x256) JPEG/RGB Q=30|AppMag = 20|MPP = 0.4990|ScanScope ID = CPAPERIOCS";
        let p = Parsed::from_description(s);
        assert!(p.header.starts_with("Aperio Image Library"));
        assert!(p.comment.contains("46920x33014"));
        assert_eq!(p.get("AppMag"), Some("20"));
        assert_eq!(p.get("MPP"), Some("0.4990"));
        assert_eq!(p.get("ScanScope ID"), Some("CPAPERIOCS"));
    }
}
