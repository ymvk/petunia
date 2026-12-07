// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The `multiscales` document, holding a pyramid, its axes and the
//! transformations that give its levels a physical size.
//!
//! One type spans 0.4, 0.5 and 0.6. They differ in exactly two places (where
//! the axes live, and whether a dataset's transformation names what it maps
//! into), and both are `Option` fields here rather than separate types, because
//! everything else about the document is the same and three near-copies would
//! drift.
//!
//! Field order matters. `serde_json` preserves insertion order in this build,
//! so the declaration order below is the key order in the file petunia writes.

use serde::{Deserialize, Serialize};

use super::axes::Axis;
use super::omero::Omero;
use super::transform::{CoordinateSystem, Transform};

/// An image document, being the `multiscales` list plus the `omero` block.
///
/// Both live under `attributes.ome`, and two rules need the pair rather than
/// either half. `multiscales` has `minItems: 1`, which no single entry can
/// check, and `omero` describes the pyramid the list declares.
///
/// Unmodelled sibling keys (`version`, `plate`, `image-label`) are ignored
/// rather than captured, because each has its own document type and a caller
/// checks them alongside this one.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ImageDocument {
    /// `Option` because absent and present-but-empty are different findings,
    /// and only one of them is a rule this type can state. A document that
    /// declares no `multiscales` at all is not an image document, while
    /// `"multiscales": []` is one that claims to be and describes nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multiscales: Option<Vec<Multiscales>>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub omero: Option<Omero>,
}

/// A single image pyramid, one entry of the `multiscales` list.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Multiscales {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,

    /// 0.4 and 0.5 put the axes here.
    ///
    /// Exactly one of this and [`Multiscales::coordinate_systems`] is present
    /// in a well-formed document; which one is what tells the revisions apart
    /// structurally, and structure is more reliable than the version string,
    /// which stores get wrong.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axes: Option<Vec<Axis>>,

    /// 0.6 (RFC-5) puts the axes inside a named coordinate system instead.
    #[serde(
        rename = "coordinateSystems",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub coordinate_systems: Option<Vec<CoordinateSystem>>,

    pub datasets: Vec<Dataset>,

    /// Transformations applied to every dataset alike.
    ///
    /// 0.4 and 0.5 compose these after each dataset's own. 0.6 uses the list
    /// to relate one *named* system to another, which is a registration rather
    /// than part of the array-to-intrinsic chain, so a reader must not compose
    /// them the same way. [`crate::metadata::Multiscale`] carries this only
    /// for the revisions where composing is correct.
    #[serde(
        rename = "coordinateTransformations",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub coordinate_transformations: Option<Vec<Transform>>,

    /// The downsampling method, e.g. `"gaussian"`. Named `type` in the
    /// document.
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,

    /// Free-form parameters of the downsampling method.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Map<String, serde_json::Value>>,

    /// Every key this build does not model, kept so a round trip loses
    /// nothing.
    ///
    /// 0.6's own strict corpus writes `@id` on a multiscales object,
    /// and a model without this dropped it, so petunia would have read such a
    /// store and written a smaller one. Converting a file is not a licence to
    /// discard the parts of it we did not understand.
    ///
    /// Empty for a document petunia builds, so this cannot put a key into
    /// petunia's own output. That includes the v0.4-era `version`, which the
    /// writer must not emit and which arrives here only when passing someone
    /// else's 0.4 document through.
    #[serde(flatten, default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// One resolution level, naming where the array is and how its indices become
/// coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dataset {
    pub path: String,

    /// The image schema requires exactly one entry here, and constrains it to
    /// a scale, an identity, or a sequence of a scale then a translation. The
    /// vector is not narrowed to that, because a document may carry something
    /// else and this type has to be able to hold it in order to report it.
    ///
    /// Skipped when empty rather than written as `[]`. The schema requires the
    /// key, so a document without one is malformed, but inventing it on the
    /// way out would hide that from the validator and silently "fix" a file
    /// petunia was only meant to read.
    #[serde(
        rename = "coordinateTransformations",
        default,
        skip_serializing_if = "Vec::is_empty"
    )]
    pub coordinate_transformations: Vec<Transform>,

    /// Unmodelled keys, kept for the reason [`Multiscales::extra`] gives.
    #[serde(flatten, default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl Multiscales {
    /// The axes this document declares, wherever the revision puts them.
    ///
    /// Under 0.6 that is the axes of the *intrinsic* system, the one every
    /// dataset maps into. When no dataset names a system, a lone declared system is
    /// taken as intrinsic, since the spec requires the datasets to reference
    /// it and there is nothing else it could be. Anything more ambiguous
    /// yields `None` rather than a guess, because the choice decides which
    /// array dimension is `c` and which is `z`.
    pub fn effective_axes(&self) -> Option<&[Axis]> {
        if let Some(axes) = &self.axes {
            return Some(axes);
        }
        let systems = self.coordinate_systems.as_ref()?;
        let named = self
            .datasets
            .iter()
            .flat_map(|d| d.coordinate_transformations.iter())
            .find_map(|t| t.output.as_ref().and_then(super::Endpoint::system))
            .and_then(|name| systems.iter().find(|s| s.name == name));
        match named {
            Some(s) => Some(&s.axes),
            None => match systems.as_slice() {
                [only] => Some(&only.axes),
                _ => None,
            },
        }
    }

    /// Whether the document is written in the 0.6 coordinate-system style.
    pub fn is_v06_shape(&self) -> bool {
        self.coordinate_systems.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_zero_five_document_round_trips_without_gaining_keys() {
        let doc = r#"{"name":"img","axes":[{"name":"y","type":"space"},{"name":"x","type":"space"}],"datasets":[{"path":"0","coordinateTransformations":[{"type":"scale","scale":[1.0,1.0]}]}]}"#;
        let ms: Multiscales = serde_json::from_str(doc).expect("parse");
        assert_eq!(serde_json::to_string(&ms).expect("serialize"), doc);
    }

    /// 0.4 repeated the version string inside each multiscales item because
    /// there was nowhere else to put it; 0.5 moved it to `ome.version` and
    /// neither the 0.5 nor the 0.6 schema has a slot for it.
    ///
    /// Two different rules meet here, and the catch-all is what keeps them
    /// apart. Reading someone else's 0.4 document and writing it back must
    /// preserve their `version`, because rewriting a file is not licence to
    /// delete from it. *Authoring* a document must not emit one, and cannot,
    /// because a `Multiscales` petunia builds has an empty `extra`.
    #[test]
    fn a_v04_era_version_key_survives_a_passthrough() {
        let ms: Multiscales = serde_json::from_str(
            r#"{"version":"0.4","axes":[{"name":"x"}],"datasets":[{"path":"0"}]}"#,
        )
        .expect("parse");
        assert_eq!(ms.extra.get("version").and_then(|v| v.as_str()), Some("0.4"));
        let text = serde_json::to_string(&ms).expect("serialize");
        assert!(text.contains(r#""version":"0.4""#), "{text}");
    }

    /// The other half of the rule above, that nothing petunia constructs
    /// carries a `version` whatever it was built from.
    #[test]
    fn an_authored_document_has_no_version_key() {
        let ms = Multiscales {
            name: Some("img".into()),
            axes: Some(vec![Axis::new("x", "space")]),
            datasets: vec![Dataset {
                path: "0".into(),
                coordinate_transformations: Vec::new(),
                extra: Default::default(),
            }],
            ..Default::default()
        };
        let text = serde_json::to_string(&ms).expect("serialize");
        assert!(!text.contains("version"), "{text}");
    }

    /// A key no revision this build models still comes back out. The 0.6
    /// draft's own strict corpus writes `@id`, and dropping it would mean
    /// petunia read a store and wrote a smaller one.
    ///
    /// Compared as parsed values, not as text, because a flattened catch-all
    /// serialises after the named fields, so the key moves even though nothing
    /// is lost, and key order is not what this pins.
    #[test]
    fn an_unmodelled_key_survives_a_round_trip() {
        let doc = r#"{"@id":"inner","datasets":[{"path":"0"}]}"#;
        let ms: Multiscales = serde_json::from_str(doc).expect("parse");
        let back: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&ms).expect("serialize")).expect("reparse");
        assert_eq!(back, serde_json::from_str::<serde_json::Value>(doc).expect("parse doc"));
    }

    #[test]
    fn the_intrinsic_system_is_the_one_the_datasets_name() {
        let ms: Multiscales = serde_json::from_str(
            r#"{"coordinateSystems":[
                 {"name":"other","axes":[{"name":"a"}]},
                 {"name":"intrinsic","axes":[{"name":"y"},{"name":"x"}]}],
               "datasets":[{"path":"0","coordinateTransformations":[
                 {"type":"scale","scale":[1.0,1.0],"output":{"name":"intrinsic"}}]}]}"#,
        )
        .expect("parse");
        assert!(ms.is_v06_shape());
        let axes = ms.effective_axes().expect("intrinsic resolves");
        assert_eq!(axes.len(), 2);
        assert_eq!(axes[0].name, "y");
    }

    /// A lone system is unambiguous even when nothing points at it.
    #[test]
    fn a_lone_system_is_intrinsic_by_elimination() {
        let ms: Multiscales = serde_json::from_str(
            r#"{"coordinateSystems":[{"name":"only","axes":[{"name":"x"}]}],
                "datasets":[{"path":"0"}]}"#,
        )
        .expect("parse");
        assert_eq!(ms.effective_axes().map(<[Axis]>::len), Some(1));
    }

    /// Two systems and nothing naming one is a document that does not identify
    /// its own axes. Picking either would decide which dimension is `c`.
    #[test]
    fn two_unreferenced_systems_resolve_to_nothing() {
        let ms: Multiscales = serde_json::from_str(
            r#"{"coordinateSystems":[
                 {"name":"a","axes":[{"name":"x"}]},
                 {"name":"b","axes":[{"name":"y"}]}],
               "datasets":[{"path":"0"}]}"#,
        )
        .expect("parse");
        assert!(ms.effective_axes().is_none());
    }

    #[test]
    fn a_zero_six_document_round_trips_including_its_endpoints() {
        let doc = r#"{"coordinateSystems":[{"name":"intrinsic","axes":[{"name":"x","type":"space"}]}],"datasets":[{"path":"0","coordinateTransformations":[{"type":"scale","scale":[0.5],"input":{"path":"0"},"output":{"name":"intrinsic"}}]}]}"#;
        let ms: Multiscales = serde_json::from_str(doc).expect("parse");
        assert_eq!(serde_json::to_string(&ms).expect("serialize"), doc);
    }
}
