// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Axes, and the optional facts a revision may attach to one.
//!
//! An axis is a name, a type and a unit in every revision. 0.6 adds
//! `discrete` and `longName`, and RFC-4 adds `orientation`. All four optional
//! fields are carried rather than dropped, because a store that says which way
//! is up and then loses it on the next conversion is worse off than one that
//! never said.

use serde::{Deserialize, Serialize};

/// One entry of an `axes` list, or of a coordinate system's `axes`.
///
/// `type` is optional in the JSON. A missing one is left missing here rather
/// than defaulted to `space`, because 0.4 makes it optional and a consumer that
/// needs to know cannot tell a declared `space` from an absent type once they
/// have been merged. [`Axis::is_spatial`] applies the reading the specification's
/// prose does, in the one place it is needed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Axis {
    pub name: String,

    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub axis_type: Option<String>,

    /// A UDUNITS-2 name. Optional, and its absence changes how the scale reads.
    /// An axis without a unit has a dimensionless scale, conventionally the relative
    /// downsample ratio, and reading it as micrometers invents a physical size
    /// the file never stated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,

    /// Whether the axis indexes a set rather than sampling a continuum (0.6).
    /// True for a channel axis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discrete: Option<bool>,

    /// A human-readable expansion of `name` (0.6).
    #[serde(
        rename = "longName",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub long_name: Option<String>,

    /// Which way this axis points in the specimen (RFC-4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orientation: Option<Orientation>,

    /// Unmodelled keys, kept so a round trip loses nothing. See
    /// [`crate::model::image::Multiscales::extra`].
    #[serde(flatten, default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl Axis {
    /// A minimal axis, the shape 0.4 and 0.5 writers emit.
    pub fn new(name: impl Into<String>, axis_type: &str) -> Self {
        Axis {
            name: name.into(),
            axis_type: Some(axis_type.to_string()),
            unit: None,
            discrete: None,
            long_name: None,
            orientation: None,
            extra: serde_json::Map::new(),
        }
    }

    pub fn with_unit(mut self, unit: impl Into<String>) -> Self {
        self.unit = Some(unit.into());
        self
    }

    /// Whether this axis measures space.
    ///
    /// An absent `type` reads as spatial, which is what 0.4's prose says. The
    /// type was optional and space was the assumption. RFC-4's restriction of
    /// `orientation` to spatial axes is checked against this.
    pub fn is_spatial(&self) -> bool {
        match self.axis_type.as_deref() {
            None | Some("space") => true,
            Some(_) => false,
        }
    }
}

/// RFC-4's `orientation`, saying which way a spatial axis points.
///
/// A volume without this is a volume whose slices could be stacked either way
/// round, and the error is not visible in the pixels. The field is optional
/// and petunia writes it only when the source stated it, which for slide
/// formats is essentially never.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Orientation {
    /// The vocabulary the value is drawn from. `anatomical` is the only one
    /// RFC-4 defines; the field exists so a later domain can be added without
    /// changing the shape.
    #[serde(rename = "type")]
    pub kind: String,
    pub value: String,
}

impl Orientation {
    /// An anatomical orientation, the only domain RFC-4 defines.
    pub fn anatomical(value: impl Into<String>) -> Self {
        Orientation { kind: "anatomical".to_string(), value: value.into() }
    }

    /// Whether this is an anatomical orientation drawn from RFC-4's list.
    pub fn is_known(&self) -> bool {
        self.kind == "anatomical" && ANATOMICAL.contains(&self.value.as_str())
    }
}

/// RFC-4's controlled vocabulary of twenty-four terms in twelve opposed pairs.
///
/// Kept sorted so the diff against a later revision of the RFC reads as
/// insertions rather than as a reshuffle, and so the invariant tests below can
/// state something about the whole list rather than about members of it.
///
/// Note the three dorsal pairs. Dorsal opposes ventral in a trunk, palmar in a
/// hand and plantar in a foot, so `dorsal-to-*` appears three times and the
/// list is not twelve prefixes.
pub const ANATOMICAL: &[&str] = &[
    "anterior-to-posterior",
    "apex-to-base",
    "apical-to-basal",
    "basal-to-apical",
    "base-to-apex",
    "caudal-to-cranial",
    "caudal-to-rostral",
    "cranial-to-caudal",
    "deep-to-superficial",
    "distal-to-proximal",
    "dorsal-to-palmar",
    "dorsal-to-plantar",
    "dorsal-to-ventral",
    "inferior-to-superior",
    "left-to-right",
    "palmar-to-dorsal",
    "plantar-to-dorsal",
    "posterior-to-anterior",
    "proximal-to-distal",
    "right-to-left",
    "rostral-to-caudal",
    "superficial-to-deep",
    "superior-to-inferior",
    "ventral-to-dorsal",
];

#[cfg(test)]
mod tests {
    use super::*;

    /// RFC-4 enumerates twenty-four values. Counting them is the only test
    /// that catches a pair being left out, which is how this list was first
    /// written. The four hand-and-foot terms were missing and every other
    /// property below still held.
    #[test]
    fn the_vocabulary_has_the_twenty_four_terms_rfc_4_defines() {
        assert_eq!(ANATOMICAL.len(), 24);
    }

    #[test]
    fn the_vocabulary_is_sorted_and_free_of_duplicates() {
        let mut sorted = ANATOMICAL.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.as_slice(), ANATOMICAL, "keep ANATOMICAL sorted and unique");
    }

    #[test]
    fn every_direction_has_its_opposite() {
        for v in ANATOMICAL {
            let (a, b) = v.split_once("-to-").expect("every term is `a-to-b`");
            let opposite = format!("{b}-to-{a}");
            assert!(
                ANATOMICAL.contains(&opposite.as_str()),
                "{v} has no opposite {opposite}"
            );
        }
    }

    /// A 0.4 axis has three fields and must not grow four when written back.
    #[test]
    fn a_minimal_axis_round_trips_without_gaining_keys() {
        let a: Axis = serde_json::from_str(r#"{"name":"x","type":"space","unit":"micrometer"}"#)
            .expect("parse");
        let text = serde_json::to_string(&a).expect("serialize");
        assert_eq!(text, r#"{"name":"x","type":"space","unit":"micrometer"}"#);
    }

    /// An axis with no `type` keeps that fact rather than being defaulted, and
    /// still reads as spatial where the prose says it should.
    #[test]
    fn an_untyped_axis_stays_untyped_and_reads_as_spatial() {
        let a: Axis = serde_json::from_str(r#"{"name":"x"}"#).expect("parse");
        assert_eq!(a.axis_type, None);
        assert!(a.is_spatial());
        assert_eq!(serde_json::to_string(&a).expect("serialize"), r#"{"name":"x"}"#);
    }

    #[test]
    fn the_zero_six_and_rfc_four_fields_survive_a_round_trip() {
        let doc = r#"{"name":"z","type":"space","unit":"millimeter","discrete":false,
                      "longName":"depth",
                      "orientation":{"type":"anatomical","value":"superior-to-inferior"}}"#;
        let a: Axis = serde_json::from_str(doc).expect("parse");
        assert_eq!(a.long_name.as_deref(), Some("depth"));
        assert_eq!(a.discrete, Some(false));
        let o = a.orientation.as_ref().expect("orientation");
        assert!(o.is_known());

        let back: Axis =
            serde_json::from_str(&serde_json::to_string(&a).expect("serialize")).expect("reparse");
        assert_eq!(a, back);
    }

    #[test]
    fn an_orientation_outside_the_vocabulary_is_carried_but_not_known() {
        let o = Orientation::anatomical("sideways");
        assert!(!o.is_known());
        let o = Orientation { kind: "galactic".into(), value: "left-to-right".into() };
        assert!(!o.is_known());
    }
}
