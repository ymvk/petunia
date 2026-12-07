// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Coordinate systems and the transformations between them.
//!
//! NGFF 0.4 and 0.5 allow three transformation types on a dataset and one
//! implicit target system. RFC-5 replaces that with a named-coordinate-system
//! model and a full algebra. The algebra has eleven types, composition,
//! inversion, and parameters that may be stored in an array rather than written
//! out. This module models all of it, because a reader that recognises only the three it
//! can reduce cannot tell a registration it should refuse from a typo it
//! should report.
//!
//! # Reduction, and why most of the algebra does not reduce
//!
//! What this crate ultimately wants from a chain is one number per axis, the
//! micrometers per pixel. That exists only when the chain is *diagonal*,
//! meaning each output axis depends on its own input axis and nothing else.
//! `scale` and `translation` are diagonal by construction. An `affine` may or
//! may not be, and [`diagonal_of`] decides by looking rather than by
//! type. A `rotation` by a multiple of a quarter turn about an axis is
//! diagonal too, with negative entries where the axis flips.
//!
//! Everything else (`mapAxis`, `byDimension`, a displacement field) mixes
//! axes, and there is no per-axis pixel size hiding inside one. Those reduce
//! to nothing rather than to a plausible number, which is the same rule
//! [`super::super::metadata::Multiscale::effective_transform`] has always
//! applied and the reason it applies it.

use serde::{Deserialize, Serialize};

/// A named coordinate system, RFC-5's replacement for a bare `axes` list.
///
/// A multiscales object declares one or more. The one every dataset's
/// transformation names as its output is the image's *intrinsic* system, and
/// its axes are the ones 0.4 and 0.5 would have written under `axes`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoordinateSystem {
    pub name: String,
    pub axes: Vec<super::axes::Axis>,

    /// Unmodelled keys, kept so a round trip loses nothing. See
    /// [`super::image::Multiscales::extra`].
    #[serde(flatten, default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// What a transformation maps from, or into.
///
/// The schema says this is an object carrying either a `name` (a coordinate
/// system) or a `path` (an array). The specification's own `tests/zarr/**`
/// stores also write it as a bare string naming a system, and a reader that
/// took only the blessed spelling would fail on files the specification ships.
/// Both name the same thing unambiguously, so both are read; the object form
/// is what gets written back.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Endpoint {
    /// The bare-string spelling, always a coordinate system name.
    Name(String),
    Object(EndpointObject),
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EndpointObject {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

impl Endpoint {
    /// The coordinate system this endpoint names, if it names one.
    pub fn system(&self) -> Option<&str> {
        match self {
            Endpoint::Name(s) => Some(s),
            Endpoint::Object(o) => o.name.as_deref(),
        }
    }

    /// The array path this endpoint names, if it names one.
    pub fn path(&self) -> Option<&str> {
        match self {
            Endpoint::Name(_) => None,
            Endpoint::Object(o) => o.path.as_deref(),
        }
    }
}

/// A matrix written out row-major.
///
/// RFC-5 also lets a large parameter set live in its own zarr array instead of
/// in the JSON, and spells that as a `path` **beside** `type` rather than in
/// place of the parameter.
///
/// ```json
/// {"type": "affine", "path": "affineParams", "input": {...}, "output": {...}}
/// ```
///
/// So the referenced form is [`Transform::path`], not a variant here, and the
/// parameter fields are `Option` because either spelling may be the one
/// present. Which types may use which spelling is a rule rather than a shape
/// (`scale` and `translation` must be written out) and lives in
/// [`super::validate`].
pub type Matrix = Vec<Vec<f64>>;

/// The per-axis `(scale, translation)` a matrix is equivalent to, when every
/// off-diagonal entry of its linear part is zero.
///
/// An affine is stored as `rank` rows of `rank + 1` columns, the last column
/// being the translation; a rotation is `rank` rows of `rank`, with no
/// translation column. Both shapes are accepted, and anything else (including
/// a ragged matrix) reduces to nothing.
///
/// Zero is compared exactly. A matrix that is diagonal to within rounding is a
/// matrix somebody meant to be a rotation, and quietly treating it as a scale
/// would be the "plausible, wrong number" this crate refuses elsewhere.
pub fn diagonal_of(m: &Matrix, rank: usize) -> Option<Vec<AxisTransform>> {
    if m.len() != rank || rank == 0 {
        return None;
    }
    let cols = m[0].len();
    // Square (a rotation) or square-plus-a-translation-column (an affine).
    if cols != rank && cols != rank + 1 {
        return None;
    }
    let mut out = Vec::with_capacity(rank);
    for (i, row) in m.iter().enumerate() {
        if row.len() != cols {
            return None;
        }
        for (j, v) in row.iter().take(rank).enumerate() {
            if i != j && *v != 0.0 {
                return None;
            }
        }
        out.push(AxisTransform {
            scale: row[i],
            translation: if cols == rank + 1 { row[rank] } else { 0.0 },
        });
    }
    Some(out)
}

/// One `coordinateTransformations` entry.
///
/// `input` and `output` are absent under 0.4 and 0.5, which have exactly one
/// implicit target and no syntax for naming it.
///
/// `kind` is declared first because `serde` writes fields in declaration order
/// and every example in the specification leads with `type`. The endpoints
/// follow, which is also the order petunia's writer has always emitted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Transform {
    #[serde(flatten)]
    pub kind: TransformKind,
    /// A zarr array holding this transformation's parameters, for the types
    /// that may be stored rather than written out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// How to sample a stored field between its points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interpolation: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<Endpoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<Endpoint>,
}

/// The eleven RFC-5 transformation types, plus a slot for one this build does
/// not model.
///
/// `Unknown` is not a parse failure. A document may legitimately carry a type
/// from a later revision, and refusing to represent it would mean refusing to
/// read the rest of a store over a transformation the reader was never going
/// to reduce anyway. It does stop a reduction, which is the correct outcome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum TransformKind {
    Identity,
    /// A permutation, as zero-based indices of the input axes.
    ///
    /// The schema is explicit that these are integers, not axis *names*, even
    /// though its own description says "mapping input axes to output axes".
    MapAxis {
        #[serde(rename = "mapAxis")]
        map_axis: Vec<i64>,
    },
    /// Add or drop axes from a coordinate vector.
    ProjectAxis {
        #[serde(
            rename = "droppedInputs",
            default,
            skip_serializing_if = "Option::is_none"
        )]
        dropped_inputs: Option<Vec<i64>>,
        #[serde(
            rename = "createdOutputs",
            default,
            skip_serializing_if = "Option::is_none"
        )]
        created_outputs: Option<Vec<i64>>,
    },
    Translation {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        translation: Option<Vec<f64>>,
    },
    Scale {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scale: Option<Vec<f64>>,
    },
    Affine {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        affine: Option<Matrix>,
    },
    Rotation {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rotation: Option<Matrix>,
    },
    Sequence {
        transformations: Vec<Transform>,
    },
    /// A transformation per group of dimensions.
    ///
    /// Its `transformations` are *not* transformations. Each entry wraps one
    /// alongside the axes it applies to. Modelling them as bare transforms
    /// (which is what the name suggests) reads every one of these documents
    /// wrongly.
    ByDimension {
        transformations: Vec<DimensionTransform>,
    },
    Bijection {
        forward: Box<Transform>,
        inverse: Box<Transform>,
    },
    /// A vector field of absolute coordinates, always stored in an array.
    Coordinates,
    /// A vector field of offsets, always stored in an array.
    Displacements,
    #[serde(untagged)]
    Unknown(serde_json::Value),
}

/// One entry of a `byDimension`, pairing a transformation with the axes it spans.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DimensionTransform {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transformation: Option<Box<Transform>>,
    /// Indices of the input axes.
    ///
    /// Held as raw JSON so an entry of the wrong type is a diagnostic naming
    /// the position rather than a parse failure that loses the document. The
    /// schema says these are numbers while describing them as names, and real
    /// files have been written both ways.
    #[serde(
        rename = "inputAxes",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub input_axes: Option<Vec<serde_json::Value>>,
    #[serde(
        rename = "outputAxes",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub output_axes: Option<Vec<serde_json::Value>>,
}

/// The `type` strings this build models.
///
/// Used to tell a transformation whose type is unknown from one whose type is
/// known and whose *parameters* are malformed. The two look identical after
/// deserialisation (both land in [`TransformKind::Unknown`]), but they are
/// very different findings. The first is a document from a later revision, and
/// the second is a broken document.
pub const MODELLED_TYPES: &[&str] = &[
    "affine",
    "bijection",
    "byDimension",
    "coordinates",
    "displacements",
    "identity",
    "mapAxis",
    "projectAxis",
    "rotation",
    "scale",
    "sequence",
    "translation",
];

/// One axis of a reduced chain, holding `world = scale * index + translation`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AxisTransform {
    pub scale: f64,
    pub translation: f64,
}

impl AxisTransform {
    pub const IDENTITY: AxisTransform = AxisTransform { scale: 1.0, translation: 0.0 };
}

impl Transform {
    /// The name of the transformation type, as the document spells it.
    pub fn type_name(&self) -> &str {
        match &self.kind {
            TransformKind::Identity => "identity",
            TransformKind::MapAxis { .. } => "mapAxis",
            TransformKind::ProjectAxis { .. } => "projectAxis",
            TransformKind::Translation { .. } => "translation",
            TransformKind::Scale { .. } => "scale",
            TransformKind::Affine { .. } => "affine",
            TransformKind::Rotation { .. } => "rotation",
            TransformKind::Sequence { .. } => "sequence",
            TransformKind::ByDimension { .. } => "byDimension",
            TransformKind::Bijection { .. } => "bijection",
            TransformKind::Coordinates => "coordinates",
            TransformKind::Displacements => "displacements",
            TransformKind::Unknown(v) => {
                v.get("type").and_then(|t| t.as_str()).unwrap_or("<untyped>")
            }
        }
    }

    /// Compose this transformation into a running per-axis reduction.
    ///
    /// Returns `None` the moment the chain stops being diagonal, and the
    /// caller must then report no physical size at all rather than the part it
    /// managed to fold in. A half-composed chain yields a number wrong by
    /// whatever was dropped, which is worse than no number.
    ///
    /// The fold composes rather than accumulates. Applying a scale after a
    /// translation scales that translation too, because these compose as
    /// functions (`s2 * (s1 * i + t1) + t2`), not as independent parameter
    /// lists.
    pub fn fold_into(&self, acc: &mut [AxisTransform]) -> Option<()> {
        match &self.kind {
            TransformKind::Identity => Some(()),

            TransformKind::Scale { scale } => {
                let v = scale.as_ref()?;
                if v.len() != acc.len() {
                    return None;
                }
                for (a, s) in acc.iter_mut().zip(v) {
                    a.scale *= s;
                    a.translation *= s;
                }
                Some(())
            }

            TransformKind::Translation { translation } => {
                let v = translation.as_ref()?;
                if v.len() != acc.len() {
                    return None;
                }
                for (a, d) in acc.iter_mut().zip(v) {
                    a.translation += d;
                }
                Some(())
            }

            TransformKind::Sequence { transformations } => {
                for t in transformations {
                    t.fold_into(acc)?;
                }
                Some(())
            }

            // An affine or a rotation folds in exactly when it happens to be
            // diagonal. This is the leg that used to be refused by type: a
            // writer emitting `affine` with a diagonal matrix - which is a
            // legal way to spell a scale, and what some converters emit - lost
            // its pixel size for no reason.
            TransformKind::Affine { affine } => fold_matrix(acc, affine.as_ref()?),
            TransformKind::Rotation { rotation } => fold_matrix(acc, rotation.as_ref()?),

            // A bijection's forward leg is the mapping; the inverse is
            // redundant for this purpose.
            TransformKind::Bijection { forward, .. } => forward.fold_into(acc),

            // Everything below mixes axes, references a field this module
            // cannot read, or is a type from a revision this build does not
            // model. None of them has a per-axis scale to contribute.
            TransformKind::MapAxis { .. }
            | TransformKind::ProjectAxis { .. }
            | TransformKind::ByDimension { .. }
            | TransformKind::Coordinates
            | TransformKind::Displacements
            | TransformKind::Unknown(_) => None,
        }
    }

    /// This transformation's own `scale` vector, if it has one written out.
    ///
    /// Used where the spec constrains a dataset to a single scale and the
    /// caller wants that vector rather than a composition.
    pub fn scale_vector(&self) -> Option<&[f64]> {
        match &self.kind {
            TransformKind::Scale { scale } => scale.as_deref(),
            _ => None,
        }
    }

    /// This transformation's own `translation` vector, if it has one written
    /// out.
    pub fn translation_vector(&self) -> Option<&[f64]> {
        match &self.kind {
            TransformKind::Translation { translation } => translation.as_deref(),
            _ => None,
        }
    }
}

fn fold_matrix(acc: &mut [AxisTransform], m: &Matrix) -> Option<()> {
    let diag = diagonal_of(m, acc.len())?;
    for (a, d) in acc.iter_mut().zip(diag) {
        a.scale *= d.scale;
        a.translation = a.translation * d.scale + d.translation;
    }
    Some(())
}

/// Compose a whole chain, in the order the specification applies it.
///
/// `None` when any leg is not diagonal, for the reason
/// [`Transform::fold_into`] gives.
pub fn reduce<'a>(
    rank: usize,
    chain: impl IntoIterator<Item = &'a Transform>,
) -> Option<Vec<AxisTransform>> {
    if rank == 0 {
        return None;
    }
    let mut acc = vec![AxisTransform::IDENTITY; rank];
    for t in chain {
        t.fold_into(&mut acc)?;
    }
    Some(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &str) -> Transform {
        serde_json::from_str(s).unwrap_or_else(|e| panic!("parse {s}: {e}"))
    }

    #[test]
    fn a_scale_and_a_translation_compose_as_functions() {
        let chain = vec![
            parse(r#"{"type":"translation","translation":[10.0,20.0]}"#),
            parse(r#"{"type":"scale","scale":[2.0,4.0]}"#),
        ];
        let got = reduce(2, &chain).expect("diagonal");
        // Scale applies to the translation already accumulated.
        assert_eq!(got[0], AxisTransform { scale: 2.0, translation: 20.0 });
        assert_eq!(got[1], AxisTransform { scale: 4.0, translation: 80.0 });
    }

    /// A diagonal `affine` is a legal spelling of a scale plus a translation,
    /// and some converters emit it that way. Refusing it by type (which is
    /// what naming it "not a scale" amounts to) threw away a pixel size that
    /// was right there in the matrix.
    #[test]
    fn a_diagonal_affine_reduces_to_a_scale_and_a_translation() {
        let t = parse(r#"{"type":"affine","affine":[[0.5,0.0,3.0],[0.0,0.25,7.0]]}"#);
        let got = reduce(2, [&t]).expect("a diagonal affine reduces");
        assert_eq!(got[0], AxisTransform { scale: 0.5, translation: 3.0 });
        assert_eq!(got[1], AxisTransform { scale: 0.25, translation: 7.0 });
    }

    /// The off-diagonal entry here mixes x into y, so there is no per-axis
    /// pixel size and the answer must be nothing rather than the diagonal read
    /// out of it.
    #[test]
    fn an_affine_with_an_off_diagonal_term_reduces_to_nothing() {
        let t = parse(r#"{"type":"affine","affine":[[0.5,0.1,0.0],[0.0,0.25,0.0]]}"#);
        assert!(reduce(2, [&t]).is_none());
    }

    /// A half turn is diagonal, with the flip showing up as a negative scale.
    #[test]
    fn a_half_turn_rotation_is_diagonal_and_keeps_its_sign() {
        let t = parse(r#"{"type":"rotation","rotation":[[-1.0,0.0],[0.0,-1.0]]}"#);
        let got = reduce(2, [&t]).expect("a half turn is diagonal");
        assert_eq!(got[0].scale, -1.0);
        assert_eq!(got[1].scale, -1.0);
    }

    /// A quarter turn is not diagonal (y becomes x), so it reduces to
    /// nothing, unlike the half turn above.
    #[test]
    fn a_quarter_turn_rotation_does_not_reduce() {
        let t = parse(r#"{"type":"rotation","rotation":[[0.0,-1.0],[1.0,0.0]]}"#);
        assert!(reduce(2, [&t]).is_none());
    }

    /// Every type that mixes axes or points at data this module cannot read
    /// stops the reduction rather than contributing a partial answer.
    #[test]
    fn the_non_diagonal_types_all_stop_the_reduction() {
        for doc in [
            r#"{"type":"mapAxis","mapAxis":[1,0]}"#,
            r#"{"type":"byDimension","transformations":[]}"#,
            r#"{"type":"displacements","path":"disp"}"#,
            r#"{"type":"coordinates","path":"coords"}"#,
            r#"{"type":"projectAxis","droppedInputs":[0]}"#,
        ] {
            let t = parse(doc);
            assert!(reduce(2, [&t]).is_none(), "{doc} must not reduce");
        }
    }

    /// A parameter stored in an array rather than written out is carried on
    /// `path`, and reduces to nothing because this module has not seen the
    /// numbers.
    #[test]
    fn a_stored_parameter_parses_but_does_not_reduce() {
        let t = parse(r#"{"type":"scale","scale":{"path":"scales/0"}}"#);
        assert_eq!(t.type_name(), "scale");
        assert!(t.scale_vector().is_none());
        assert!(reduce(2, [&t]).is_none());
    }

    /// A type from a revision this build does not model is carried rather than
    /// rejected, so the rest of the document still reads.
    #[test]
    fn an_unmodelled_type_is_carried_under_its_own_name() {
        let t = parse(r#"{"type":"someFutureThing","k":1}"#);
        assert!(matches!(t.kind, TransformKind::Unknown(_)));
        assert_eq!(t.type_name(), "someFutureThing");
        assert!(reduce(2, [&t]).is_none());
    }

    /// 0.6 names what a transformation maps from and into. The schema says
    /// `output` is an object with a `name`; the specification's own test
    /// stores write a bare string. Both must read.
    #[test]
    fn both_spellings_of_an_endpoint_name_the_same_system() {
        let obj = parse(r#"{"type":"identity","output":{"name":"intrinsic"}}"#);
        let bare = parse(r#"{"type":"identity","output":"intrinsic"}"#);
        assert_eq!(obj.output.as_ref().and_then(Endpoint::system), Some("intrinsic"));
        assert_eq!(bare.output.as_ref().and_then(Endpoint::system), Some("intrinsic"));
    }

    /// What the writer emits must read back as what it meant, including the
    /// 0.6 input/output framing.
    #[test]
    fn a_written_transform_reads_back_unchanged() {
        let t = parse(
            r#"{"type":"scale","scale":[1.0,0.5,0.5],
                "input":{"path":"0"},"output":{"name":"intrinsic"}}"#,
        );
        let text = serde_json::to_string(&t).expect("serialize");
        let back: Transform = serde_json::from_str(&text).expect("round trip");
        assert_eq!(t, back);
    }

    /// A sequence of a scale and a translation is what the image schema
    /// permits on a dataset, so it must reduce like the two-element chain.
    #[test]
    fn a_sequence_reduces_like_the_chain_it_contains() {
        let seq = parse(
            r#"{"type":"sequence","transformations":[
                 {"type":"scale","scale":[2.0]},
                 {"type":"translation","translation":[5.0]}]}"#,
        );
        let got = reduce(1, [&seq]).expect("diagonal");
        assert_eq!(got[0], AxisTransform { scale: 2.0, translation: 5.0 });
    }
}
