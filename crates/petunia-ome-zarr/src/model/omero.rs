// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The `omero` block, saying what each channel is called and how to draw it.
//!
//! It sits beside `multiscales` under `attributes.ome` and is the only part of
//! an image document that says anything per channel. A multiplex viewer opens a
//! store and reads this to decide which channel is green, so a store whose
//! `color` is the number 255 rather than the string `"0000FF"` renders wrong
//! rather than failing.
//!
//! # Why the scalars are `Value`
//!
//! `color`, `label`, `family` and `active` are typed as JSON rather than as
//! `String` and `bool`, and each `window` bound as JSON rather than `f64`.
//! These are exactly the fields the specification's invalid corpus attacks,
//! with a number where the schema says string and a string where it says
//! number. A parse that refused them would report "could not be read" and lose
//! every finding about the `multiscales` beside them, which is the silent-drop
//! failure [`super`] exists to avoid. Typed loosely, each is reported by name
//! with its own pointer.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{Diagnostic, Report, Validate};
use crate::metadata::NgffVersion;

/// The `omero` block.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Omero {
    /// `Option`, not `Vec`, because the schema requires the key. Absent and
    /// present-but-empty are different claims, and a defaulted `Vec` cannot
    /// tell them apart. Use [`Omero::channels`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channels: Option<Vec<Channel>>,

    /// Viewer defaults.
    ///
    /// Not in the 0.6 `omero` schema at all, and carried because the
    /// specification's own valid corpus writes it and petunia's writer emits
    /// `model`. An unmodelled key is not a licence to drop it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rdefs: Option<RenderDefs>,

    #[serde(flatten, default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, Value>,
}

/// One `omero.channels` entry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Channel {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<Window>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<Value>,
    #[serde(flatten, default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, Value>,
}

/// A channel's display window.
///
/// `start` and `end` are the soft bounds a renderer maps to black and white;
/// `min` and `max` are the hard bounds a slider can reach. All four are
/// required where the key is present.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Window {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end: Option<Value>,
    #[serde(flatten, default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, Value>,
}

/// `omero.rdefs`, the viewer's starting plane and rendering model.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RenderDefs {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(rename = "defaultT", default, skip_serializing_if = "Option::is_none")]
    pub default_t: Option<i64>,
    #[serde(rename = "defaultZ", default, skip_serializing_if = "Option::is_none")]
    pub default_z: Option<i64>,
    #[serde(flatten, default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, Value>,
}

impl Omero {
    /// The declared channels, empty when the key is absent.
    pub fn channels(&self) -> &[Channel] {
        self.channels.as_deref().unwrap_or_default()
    }
}

/// Whether `s` is an RGB or RGBA colour written as hex digits.
///
/// The schema asks only for a string, so this decides a [`super::Severity::
/// Semantic`] finding rather than a schema violation. Six digits is the NGFF
/// convention and eight is the same with alpha.
fn is_hex_colour(s: &str) -> bool {
    matches!(s.len(), 6 | 8) && s.chars().all(|c| c.is_ascii_hexdigit())
}

/// Report `field` as the wrong JSON type, if it is one.
///
/// `fatal` decides the severity, and the corpus decides `fatal`. The
/// specification's invalid set attacks `color` and the window bounds, so those
/// are schema violations it expects a validator to catch. It attacks neither
/// `label` nor `family` nor `active`, and real stores get them wrong. One
/// writes `"label": 0`, which a viewer reads by stringifying. Reporting a fact nobody ships a case for as fatal is
/// how a validator ends up rejecting files that work.
fn expect_type(
    value: Option<&Value>,
    want: &str,
    ok: impl Fn(&Value) -> bool,
    rule: &'static str,
    fatal: bool,
    at: &str,
    report: &mut Report,
) {
    if let Some(v) = value
        && !ok(v)
    {
        let message = format!("expected a {want}, found {v}");
        report.diagnostics.push(if fatal {
            Diagnostic::error(at.to_string(), rule, message)
        } else {
            Diagnostic::warning(at.to_string(), rule, message)
        });
    }
}

impl Validate for Window {
    fn validate(&self, _version: &NgffVersion, at: &str, report: &mut Report) {
        for (value, name) in [
            (&self.start, "start"),
            (&self.min, "min"),
            (&self.end, "end"),
            (&self.max, "max"),
        ] {
            match value {
                None => report.diagnostics.push(Diagnostic::error(
                    format!("{at}/{name}"),
                    "omero-window-required",
                    format!("a window must carry `{name}`"),
                )),
                Some(v) => expect_type(
                    Some(v),
                    "number",
                    Value::is_number,
                    "omero-window-number",
                    true,
                    &format!("{at}/{name}"),
                    report,
                ),
            }
        }

        // Legal by the letter and unusable in practice: a renderer given
        // start > end has no mapping to make, and min > max has no slider.
        let number = |v: &Option<Value>| v.as_ref().and_then(Value::as_f64);
        if let (Some(start), Some(end)) = (number(&self.start), number(&self.end))
            && start > end
        {
            report.diagnostics.push(Diagnostic::semantic(
                format!("{at}/start"),
                "omero-window-ordered",
                format!("window start {start} is above its end {end}"),
            ));
        }
        if let (Some(min), Some(max)) = (number(&self.min), number(&self.max))
            && min > max
        {
            report.diagnostics.push(Diagnostic::semantic(
                format!("{at}/min"),
                "omero-window-ordered",
                format!("window min {min} is above its max {max}"),
            ));
        }
    }
}

impl Validate for Channel {
    fn validate(&self, version: &NgffVersion, at: &str, report: &mut Report) {
        expect_type(
            self.color.as_ref(),
            "string",
            Value::is_string,
            "omero-channel-color-type",
            true,
            &format!("{at}/color"),
            report,
        );
        expect_type(
            self.label.as_ref(),
            "string",
            Value::is_string,
            "omero-channel-label-type",
            false,
            &format!("{at}/label"),
            report,
        );
        expect_type(
            self.family.as_ref(),
            "string",
            Value::is_string,
            "omero-channel-family-type",
            false,
            &format!("{at}/family"),
            report,
        );
        expect_type(
            self.active.as_ref(),
            "boolean",
            Value::is_boolean,
            "omero-channel-active-type",
            false,
            &format!("{at}/active"),
            report,
        );

        if let Some(s) = self.color.as_ref().and_then(Value::as_str)
            && !is_hex_colour(s)
        {
            report.diagnostics.push(Diagnostic::semantic(
                format!("{at}/color"),
                "omero-channel-color-hex",
                format!("colour {s:?} is not six or eight hex digits, so no \
                         renderer can read it as RGB"),
            ));
        }

        if let Some(w) = &self.window {
            w.validate(version, &format!("{at}/window"), report);
        }
    }
}

impl Validate for Omero {
    fn validate(&self, version: &NgffVersion, at: &str, report: &mut Report) {
        match &self.channels {
            None => report.diagnostics.push(Diagnostic::error(
                format!("{at}/channels"),
                "omero-channels-required",
                "an omero block must carry `channels`",
            )),
            Some(channels) => {
                for (i, c) in channels.iter().enumerate() {
                    c.validate(version, &format!("{at}/channels/{i}"), report);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const V05: NgffVersion = NgffVersion::V05;

    fn omero(doc: &str) -> Omero {
        serde_json::from_str(doc).unwrap_or_else(|e| panic!("parse: {e}"))
    }

    fn rules(r: &Report) -> Vec<&str> {
        r.diagnostics.iter().map(|d| d.rule).collect()
    }

    /// The specification's `invalid_channels_color`, a number where the schema
    /// says string. The parse must survive it so the field can be named.
    #[test]
    fn a_numeric_colour_is_reported_by_name() {
        let o = omero(r#"{"channels":[{"color":255,"window":{"start":0,"min":0,"end":1,"max":1}}]}"#);
        let r = o.report(&V05);
        assert!(!r.is_valid());
        assert!(rules(&r).contains(&"omero-channel-color-type"), "{r:?}");
        assert_eq!(r.diagnostics[0].pointer, "/channels/0/color");
    }

    /// The specification's `invalid_channels_window`, a string where the
    /// schema says number.
    #[test]
    fn a_string_window_bound_is_reported_by_name() {
        let o = omero(
            r#"{"channels":[{"color":"ff0000",
                 "window":{"start":0,"min":0,"end":"100","max":1}}]}"#,
        );
        let r = o.report(&V05);
        assert!(!r.is_valid());
        assert!(rules(&r).contains(&"omero-window-number"), "{r:?}");
    }

    #[test]
    fn a_missing_window_bound_is_an_error() {
        let o = omero(r#"{"channels":[{"window":{"start":0,"end":1}}]}"#);
        let r = o.report(&V05);
        assert_eq!(
            r.errors().filter(|d| d.rule == "omero-window-required").count(),
            2,
            "both `min` and `max` are missing"
        );
    }

    /// The schema requires `channels`, so an omero block without one is
    /// malformed rather than merely empty.
    #[test]
    fn an_omero_block_without_channels_is_invalid() {
        let r = omero(r#"{"rdefs":{"model":"color"}}"#).report(&V05);
        assert!(!r.is_valid());
        assert!(rules(&r).contains(&"omero-channels-required"));
    }

    /// Ordering the schema cannot express. Valid by the letter, unusable.
    #[test]
    fn a_reversed_window_is_semantic_not_invalid() {
        let o = omero(
            r#"{"channels":[{"window":{"start":900,"min":5,"end":10,"max":1}}]}"#,
        );
        let r = o.report(&V05);
        assert!(r.is_valid(), "the schema blesses it: {r:?}");
        assert!(!r.is_sound());
        assert_eq!(
            r.diagnostics.iter().filter(|d| d.rule == "omero-window-ordered").count(),
            2
        );
    }

    /// A real store writes `"label": 0`, and the specification ships no case
    /// for it, so it is worth saying and not worth rejecting a file over.
    #[test]
    fn a_numeric_label_is_a_warning_not_an_error() {
        let o = omero(r#"{"channels":[{"label":0}]}"#);
        let r = o.report(&V05);
        assert!(r.is_valid(), "{r:?}");
        assert!(r.is_sound(), "{r:?}");
        assert!(rules(&r).contains(&"omero-channel-label-type"), "{r:?}");
    }

    #[test]
    fn a_colour_that_is_not_hex_is_semantic() {
        let o = omero(r#"{"channels":[{"color":"red","window":{"start":0,"min":0,"end":1,"max":1}}]}"#);
        let r = o.report(&V05);
        assert!(r.is_valid());
        assert!(rules(&r).contains(&"omero-channel-color-hex"));
    }

    /// The specification's own valid `image_omero` document, which carries
    /// keys the schema does not model (`id`, `version`, `coefficient`,
    /// `inverted`). Accepting it is the condition with no defence.
    #[test]
    fn the_specs_valid_omero_document_is_accepted_and_round_trips() {
        let doc = r#"{"channels":[{"label":"FITC","color":"00FF00","active":true,
             "window":{"min":102.0,"max":870.0,"start":82.0,"end":813.0},
             "family":"linear","coefficient":1.0,"inverted":false}],
             "rdefs":{"model":"color","defaultT":0,"defaultZ":2},
             "id":1,"version":"0.6rc0"}"#;
        let o = omero(doc);
        assert!(o.report(&V05).is_sound(), "{:?}", o.report(&V05));
        let back: Value = serde_json::from_str(&serde_json::to_string(&o).expect("serialize"))
            .expect("reparse");
        assert_eq!(back, serde_json::from_str::<Value>(doc).expect("parse doc"));
    }
}
