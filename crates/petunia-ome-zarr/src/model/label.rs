// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The `image-label` document, saying what the integers in a label array mean.
//!
//! A label image is a `multiscales` image whose samples are identifiers rather
//! than intensities, plus this block saying how to colour them and what each
//! value stands for. Both parts are required to make sense of one. Without the
//! multiscales it is not readable, and without `image-label` it is a picture of
//! arbitrary numbers.
//!
//! # Not the same "label" as petunia's
//!
//! [`petunia_core::ImageRole::Label`] is the small photograph of the slide's
//! printed barcode that a scanner captures alongside the tissue. NGFF's
//! `labels/` group is a segmentation mask. They share a word and nothing else,
//! and the collision should be stated wherever either appears.

use serde::{Deserialize, Serialize};

use super::{Diagnostic, Report, Validate};
use crate::metadata::NgffVersion;

/// The `image-label` block.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ImageLabel {
    /// 0.4 repeats the revision here; carried so a passthrough keeps it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,

    /// `Option`, not `Vec`, because the schema says `minItems: 1`. Absent and
    /// present-but-empty are different claims and only the first is allowed.
    /// A defaulted `Vec` cannot tell them apart. Use [`ImageLabel::colors`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub colors: Option<Vec<LabelColor>>,

    /// Per-value attributes, carried whole.
    ///
    /// The schema fixes only `label-value`; everything beside it is whatever
    /// the writer measured (an area, a classification, a centroid). Narrowing
    /// that to a known set would discard the part a caller wanted.
    /// `Option` for the reason [`ImageLabel::colors`] gives. Use
    /// [`ImageLabel::properties`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub properties: Option<Vec<serde_json::Map<String, serde_json::Value>>>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<LabelSource>,

    #[serde(flatten, default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// One `colors` entry, pairing a label value with the colour to draw it in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LabelColor {
    #[serde(rename = "label-value")]
    pub label_value: f64,
    /// RGBA, each component 0-255.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rgba: Option<[i64; 4]>,
    #[serde(flatten, default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Where the labelled pixels came from.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct LabelSource {
    /// Relative path to the image this labels, conventionally `"../.."`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    #[serde(flatten, default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl ImageLabel {
    /// The declared colours, empty when the key is absent.
    pub fn colors(&self) -> &[LabelColor] {
        self.colors.as_deref().unwrap_or_default()
    }

    /// The declared per-value attributes, empty when the key is absent.
    pub fn properties(&self) -> &[serde_json::Map<String, serde_json::Value>] {
        self.properties.as_deref().unwrap_or_default()
    }

    /// The colour declared for `value`, if any.
    pub fn color_of(&self, value: f64) -> Option<[i64; 4]> {
        self.colors().iter().find(|c| c.label_value == value)?.rgba
    }

    /// Every `label-value` the block mentions, from either list.
    pub fn values(&self) -> Vec<f64> {
        let mut v: Vec<f64> = self.colors().iter().map(|c| c.label_value).collect();
        v.extend(
            self.properties()
                .iter()
                .filter_map(|p| p.get("label-value").and_then(serde_json::Value::as_f64)),
        );
        v
    }
}

impl Validate for ImageLabel {
    /// `strict_label.schema` requires `colors`. A label image whose values
    /// have no colours is a field of integers a viewer cannot draw, which is
    /// why the strict profile insists and the base one does not.
    fn validate_strict(&self, _version: &NgffVersion, at: &str, report: &mut Report) {
        if self.colors.is_none() {
            report.diagnostics.push(Diagnostic::error(
                format!("{at}/colors"),
                "strict-label-colors",
                "the strict profile requires `colors`",
            ));
        }
    }

    fn validate(&self, _version: &NgffVersion, at: &str, report: &mut Report) {
        // Both lists are `minItems: 1`. Present and empty is a different claim
        // from absent, and the schema allows only the latter.
        for (empty, what, rule) in [
            (
                self.colors.as_ref().is_some_and(Vec::is_empty),
                "colors",
                "label-colors-non-empty",
            ),
            (
                self.properties.as_ref().is_some_and(Vec::is_empty),
                "properties",
                "label-properties-non-empty",
            ),
        ] {
            if empty {
                report.diagnostics.push(Diagnostic::error(
                    format!("{at}/{what}"),
                    rule,
                    format!("`{what}` is present but empty; omit it instead"),
                ));
            }
        }
        for (i, c) in self.colors().iter().enumerate() {
            let ptr = format!("{at}/colors/{i}");
            if let Some(rgba) = c.rgba
                && let Some(bad) = rgba.iter().position(|v| !(0..=255).contains(v))
            {
                report.diagnostics.push(Diagnostic::error(
                    format!("{ptr}/rgba/{bad}"),
                    "label-rgba-range",
                    format!("rgba component {} is outside 0-255", rgba[bad]),
                ));
            }
            // A value coloured twice has no defined colour.
            if let Some(j) =
                self.colors()[..i].iter().position(|o| o.label_value == c.label_value)
            {
                report.diagnostics.push(Diagnostic::error(
                    format!("{ptr}/label-value"),
                    "label-colors-unique",
                    format!("label value {} is already coloured at index {j}", c.label_value),
                ));
            }
        }

        for (i, p) in self.properties().iter().enumerate() {
            if !p.contains_key("label-value") {
                report.diagnostics.push(Diagnostic::error(
                    format!("{at}/properties/{i}"),
                    "label-property-value-required",
                    "every properties entry must carry a label-value",
                ));
            }
        }

        // A property for a value nothing colours is fine; a *colour* for a
        // value nothing describes is fine too. Neither is an error, and
        // reporting them as one would be noise on every real store.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const V05: NgffVersion = NgffVersion::V05;

    fn label(doc: &str) -> ImageLabel {
        serde_json::from_str(doc).unwrap_or_else(|e| panic!("parse: {e}"))
    }

    fn rules(r: &Report) -> Vec<&str> {
        r.diagnostics.iter().map(|d| d.rule).collect()
    }

    #[test]
    fn a_well_formed_label_reports_nothing_and_round_trips() {
        let doc = r#"{"version":"0.4","colors":[{"label-value":1,"rgba":[255,0,0,255]}],
            "properties":[{"label-value":1,"area":42}],"source":{"image":"../.."}}"#;
        let l = label(doc);
        assert!(l.report(&V05).diagnostics.is_empty());
        let back: ImageLabel =
            serde_json::from_str(&serde_json::to_string(&l).expect("serialize")).expect("reparse");
        assert_eq!(l, back);
    }

    /// A property's extra keys are whatever the writer measured, and dropping
    /// them would discard the part a caller wanted.
    #[test]
    fn property_attributes_beyond_label_value_survive() {
        let l = label(r#"{"properties":[{"label-value":7,"area":123,"class":"tumour"}]}"#);
        let p = &l.properties()[0];
        assert_eq!(p.get("area").and_then(|v| v.as_i64()), Some(123));
        assert_eq!(p.get("class").and_then(|v| v.as_str()), Some("tumour"));
    }

    #[test]
    fn an_rgba_component_out_of_range_is_refused() {
        let r = label(r#"{"colors":[{"label-value":1,"rgba":[256,0,0,255]}]}"#).report(&V05);
        assert!(rules(&r).contains(&"label-rgba-range"), "{:?}", r.diagnostics);
        assert!(!r.is_valid());
    }

    #[test]
    fn a_value_coloured_twice_has_no_defined_colour() {
        let r = label(
            r#"{"colors":[{"label-value":1,"rgba":[1,2,3,4]},{"label-value":1,"rgba":[5,6,7,8]}]}"#,
        )
        .report(&V05);
        assert!(rules(&r).contains(&"label-colors-unique"), "{:?}", r.diagnostics);
    }

    #[test]
    fn a_property_without_a_label_value_describes_nothing() {
        let r = label(r#"{"properties":[{"area":5}]}"#).report(&V05);
        assert!(rules(&r).contains(&"label-property-value-required"));
    }

    #[test]
    fn colours_are_looked_up_by_value() {
        let l = label(r#"{"colors":[{"label-value":3,"rgba":[9,8,7,6]}]}"#);
        assert_eq!(l.color_of(3.0), Some([9, 8, 7, 6]));
        assert_eq!(l.color_of(4.0), None);
        assert_eq!(l.values(), vec![3.0]);
    }
}
