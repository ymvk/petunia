// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Checking a document against the revision it claims.
//!
//! This is conformance **level 2** in the specification's own terms, meaning
//! one attributes object judged on its own. It can say that a scale has the wrong
//! number of entries for the axes beside it, and it cannot say that the scale
//! has the wrong number of entries for the *array*, because at this level the
//! array is not in view. Level 3 needs the hierarchy and is the caller's job.
//!
//! Every rule names the field it is about with a JSON pointer, because the
//! specification's conformance suites say *which* field of an invalid document
//! is wrong. A validator that only ever answers "invalid" passes those suites
//! without having looked at the right thing.
//!
//! # Which rules apply depends on the revision
//!
//! The axis rules differ between revisions, and they are read off each
//! revision's shipped schema rather than inferred. 0.4 and 0.5 require two to
//! five axes in a fixed order, and 0.6 allows one to five in any order. Both
//! still require two or three space axes.
//!
//! Everything else (unique names, matching vector lengths, a resolvable
//! coordinate system) holds everywhere.

use super::axes::{Axis, ANATOMICAL};
use super::image::{Dataset, ImageDocument, Multiscales};
use super::scene::Scene;
use super::transform::{Transform, TransformKind, MODELLED_TYPES};
use super::{Diagnostic, Report, Validate};
use crate::metadata::NgffVersion;

/// Report a field the strict profile requires and the document does not carry.
fn require_strict(present: bool, field: &str, rule: &'static str, at: &str, report: &mut Report) {
    if !present {
        report.diagnostics.push(Diagnostic::error(
            format!("{at}/{field}"),
            rule,
            format!("the strict profile requires `{field}`"),
        ));
    }
}

impl Validate for ImageDocument {
    fn validate_strict(&self, version: &NgffVersion, at: &str, report: &mut Report) {
        for (i, ms) in self.multiscales.iter().flatten().enumerate() {
            ms.validate_strict(version, &format!("{at}/multiscales/{i}"), report);
        }
    }

    fn validate(&self, version: &NgffVersion, at: &str, report: &mut Report) {
        // `minItems: 1`. An empty list marks a document as an image and then
        // describes no image, which is the shape the specification ships as
        // `no_multiscales`.
        if let Some(list) = &self.multiscales {
            if list.is_empty() {
                report.diagnostics.push(Diagnostic::error(
                    format!("{at}/multiscales"),
                    "multiscales-non-empty",
                    "`multiscales` must describe at least one image",
                ));
            }
            for (i, ms) in list.iter().enumerate() {
                ms.validate(version, &format!("{at}/multiscales/{i}"), report);
            }
        }
        if let Some(omero) = &self.omero {
            omero.validate(version, &format!("{at}/omero"), report);
        }
    }
}

/// How many axes the revision allows, and whether it fixes their order.
///
/// Read off each revision's shipped `axes.schema`, which is the only reliable
/// source, because an RFC proposing to relax one of these can sit under review
/// for a long time, and 0.6's schema still says `maxItems: 5` and still requires
/// two or three space axes. Before loosening anything here, check that
/// revision's shipped schema rather than the RFC index.
///
/// An unknown version is treated as the older, stricter one, which reports
/// more departures rather than fewer. That is the useful direction for a
/// document nobody can place.
struct AxisRules {
    min: usize,
    max: usize,
    /// 0.4 and 0.5 require time, then channel or custom, then space. 0.6's
    /// `axes.schema` says nothing about order.
    ordered: bool,
}

fn axis_rules(version: &NgffVersion) -> AxisRules {
    if version.is_v06() {
        AxisRules { min: 1, max: 5, ordered: false }
    } else {
        AxisRules { min: 2, max: 5, ordered: true }
    }
}

impl Validate for Axis {
    fn validate(&self, _version: &NgffVersion, at: &str, report: &mut Report) {
        if self.name.is_empty() {
            report.diagnostics.push(Diagnostic::error(
                format!("{at}/name"),
                "axis-name-non-empty",
                "an axis name must not be empty",
            ));
        }
        if let Some(t) = &self.axis_type
            && !matches!(t.as_str(), "space" | "time" | "channel")
        {
            // The strict profile fixes the vocabulary; the base one lets an
            // axis carry any type. Saying so is useful either way, and it is
            // not a MUST outside the strict schema.
            report.diagnostics.push(Diagnostic::warning(
                format!("{at}/type"),
                "axis-type-vocabulary",
                format!("axis type {t:?} is outside the space / time / channel set"),
            ));
        }
        // RFC-4 restricts `orientation` to spatial axes, and the restriction is
        // the point: an orientation on a channel axis is not a stricter
        // statement, it is a meaningless one.
        if let Some(o) = &self.orientation {
            if !self.is_spatial() {
                report.diagnostics.push(Diagnostic::error(
                    format!("{at}/orientation"),
                    "rfc4-orientation-spatial-only",
                    format!(
                        "axis {:?} declares an orientation but is of type {:?}, not space",
                        self.name,
                        self.axis_type.as_deref().unwrap_or("<absent>")
                    ),
                ));
            }
            if !o.is_known() {
                report.diagnostics.push(Diagnostic::warning(
                    format!("{at}/orientation/value"),
                    "rfc4-orientation-vocabulary",
                    format!(
                        "{:?} is not one of RFC-4's {} anatomical directions",
                        o.value,
                        ANATOMICAL.len()
                    ),
                ));
            }
        }
    }
}

/// Check one transformation, knowing how many axes it has to span.
///
/// `rank` is `None` where the axes could not be resolved, which suppresses the
/// length checks rather than failing them, since the document already has a
/// diagnostic about its axes and a cascade of length errors would bury it.
fn check_transform(t: &Transform, rank: Option<usize>, at: &str, report: &mut Report) {
    let expect_len = |got: usize, field: &str, report: &mut Report| {
        if let Some(rank) = rank
            && got != rank
        {
            report.diagnostics.push(Diagnostic::semantic(
                format!("{at}/{field}"),
                "transform-length-matches-axes",
                format!("{field} has {got} entries for {rank} axes"),
            ));
        }
    };

    match &t.kind {
        TransformKind::Scale { scale } => {
            if let Some(v) = scale.as_deref() {
                expect_len(v.len(), "scale", report);
            }
        }
        TransformKind::Translation { translation } => {
            if let Some(v) = translation.as_deref() {
                expect_len(v.len(), "translation", report);
            }
        }
        TransformKind::Sequence { transformations } => {
            for (i, inner) in transformations.iter().enumerate() {
                check_transform(inner, rank, &format!("{at}/transformations/{i}"), report);
            }
        }
        TransformKind::Affine { affine } => {
            check_stored_or_inline(t, affine.is_some(), "affine", at, report);
            if let Some(m) = affine {
                check_matrix(m, "affine", MatrixShape::Augmented, at, report);
            }
        }
        TransformKind::Rotation { rotation } => {
            check_stored_or_inline(t, rotation.is_some(), "rotation", at, report);
            if let Some(m) = rotation {
                check_matrix(m, "rotation", MatrixShape::Square, at, report);
            }
        }
        // A permutation names each input axis once, by index.
        TransformKind::MapAxis { map_axis } => {
            check_index_list(map_axis, "mapAxis", 2, 5, at, report);
        }
        TransformKind::ProjectAxis { dropped_inputs, created_outputs } => {
            if dropped_inputs.is_none() && created_outputs.is_none() {
                report.diagnostics.push(Diagnostic::error(
                    at.to_string(),
                    "project-axis-operation-required",
                    "a projectAxis transformation must drop inputs, create outputs, \
                     or both",
                ));
            }
            if let Some(v) = dropped_inputs {
                check_index_list(v, "droppedInputs", 1, 3, at, report);
            }
            if let Some(v) = created_outputs {
                check_index_list(v, "createdOutputs", 1, 3, at, report);
            }
        }
        TransformKind::ByDimension { transformations } => {
            for (i, d) in transformations.iter().enumerate() {
                let ptr = format!("{at}/transformations/{i}");
                if d.transformation.is_none() {
                    report.diagnostics.push(Diagnostic::error(
                        format!("{ptr}/transformation"),
                        "by-dimension-transformation-required",
                        "each byDimension entry must carry a transformation",
                    ));
                }
                for (axes, what) in [(&d.input_axes, "inputAxes"), (&d.output_axes, "outputAxes")]
                {
                    match axes {
                        None => report.diagnostics.push(Diagnostic::error(
                            format!("{ptr}/{what}"),
                            "by-dimension-axes-required",
                            format!("each byDimension entry must name its {what}"),
                        )),
                        Some(list) => {
                            for (j, v) in list.iter().enumerate() {
                                if !v.is_number() {
                                    report.diagnostics.push(Diagnostic::error(
                                        format!("{ptr}/{what}/{j}"),
                                        "by-dimension-axes-type",
                                        format!(
                                            "{what} holds axis indices; found {v} rather \
                                             than a number"
                                        ),
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
        // A vector field is only ever stored; there is no inline spelling.
        TransformKind::Coordinates | TransformKind::Displacements => {
            if t.path.is_none() {
                report.diagnostics.push(Diagnostic::error(
                    format!("{at}/path"),
                    "transform-path-required",
                    format!(
                        "a {} transformation is a stored field and must name its array",
                        t.type_name()
                    ),
                ));
            }
        }
        TransformKind::Unknown(v) => {
            let named = v.get("type").and_then(|t| t.as_str());
            report.diagnostics.push(match named {
                // A type this build models whose parameters would not parse.
                // Indistinguishable from an unknown type after the fact, and a
                // completely different finding: this one is a broken document
                // rather than a document from a later revision.
                Some(name) if MODELLED_TYPES.contains(&name) => Diagnostic::error(
                    at.to_string(),
                    "transform-parameters-malformed",
                    format!(
                        "a {name} transformation is missing its parameters or they are \
                         of the wrong shape"
                    ),
                ),
                Some(name) => Diagnostic::warning(
                    format!("{at}/type"),
                    "transform-type-unmodelled",
                    format!("transformation type {name:?} is not modelled by this build"),
                ),
                // No `type` at all is malformed in every revision.
                None => Diagnostic::error(
                    format!("{at}/type"),
                    "transform-type-required",
                    "a transformation must declare a type",
                ),
            });
        }
        _ => {}
    }

    // `scale` and `translation` are written out, never referenced. RFC-5
    // allows the stored spelling only where the parameter set is large enough
    // to be worth an array of its own.
    if let Some(i) = &t.interpolation
        && !matches!(i.as_str(), "nearest" | "linear" | "cubic")
    {
        report.diagnostics.push(Diagnostic::error(
            format!("{at}/interpolation"),
            "interpolation-vocabulary",
            format!("{i:?} is not one of nearest / linear / cubic"),
        ));
    }

    if t.path.is_some()
        && matches!(
            t.kind,
            TransformKind::Scale { .. } | TransformKind::Translation { .. }
        )
    {
        report.diagnostics.push(Diagnostic::error(
            format!("{at}/path"),
            "transform-path-not-allowed",
            format!(
                "a {} transformation must be written out, not referenced by path",
                t.type_name()
            ),
        ));
    }
}

/// The range, length and repeat checks on a list of axis indices.
///
/// The bounds come from the schema, where they are spelled as `minimum` 0 /
/// `maximum` 4 and `minItems` / `maxItems`. Four is the schema's number, not
/// this reader's, and it is reported as written rather than as it perhaps
/// ought to be.
fn check_index_list(
    v: &[i64],
    field: &str,
    min: usize,
    max: usize,
    at: &str,
    report: &mut Report,
) {
    if v.len() < min || v.len() > max {
        report.diagnostics.push(Diagnostic::error(
            format!("{at}/{field}"),
            "axis-index-count",
            format!("`{field}` has {} entries; the schema allows {min} to {max}", v.len()),
        ));
    }
    for (i, n) in v.iter().enumerate() {
        if !(0..=4).contains(n) {
            report.diagnostics.push(Diagnostic::error(
                format!("{at}/{field}/{i}"),
                "axis-index-range",
                format!("axis index {n} is outside 0-4"),
            ));
        }
        if let Some(j) = v[..i].iter().position(|o| o == n) {
            report.diagnostics.push(Diagnostic::error(
                format!("{at}/{field}/{i}"),
                "axis-index-unique",
                format!("axis index {n} is already used at position {j}"),
            ));
        }
    }
}

/// Exactly one of the inline parameter and the stored `path`.
fn check_stored_or_inline(
    t: &Transform,
    inline: bool,
    field: &str,
    at: &str,
    report: &mut Report,
) {
    match (inline, t.path.is_some()) {
        (false, false) => report.diagnostics.push(Diagnostic::error(
            at.to_string(),
            "transform-parameters-required",
            format!("a {field} transformation must carry `{field}` or a `path` to it"),
        )),
        (true, true) => report.diagnostics.push(Diagnostic::error(
            at.to_string(),
            "transform-parameters-once",
            format!("a {field} transformation carries both `{field}` and a `path`"),
        )),
        _ => {}
    }
}

/// What shape a matrix-valued transformation's matrix may be.
///
/// Read off `coordinate_transformations.schema`, which is stricter about a
/// rotation than about an affine. `rotation` is spelled as a `oneOf` over 2x2
/// through 5x5, so it is square and nothing else, while `affine` is an
/// unconstrained array of arrays of numbers. The specification ships a 2x3
/// rotation as **invalid** (`bad_rotation3`) and constrains no affine at all,
/// so the two cannot share one rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatrixShape {
    /// NxN, 2 <= N <= 5.
    Square,
    /// NxN or Nx(N+1), the extra column being the translation.
    Augmented,
}

/// A matrix must be rectangular, and the shape its transformation type allows.
fn check_matrix(
    m: &super::transform::Matrix,
    field: &str,
    shape: MatrixShape,
    at: &str,
    report: &mut Report,
) {
    let Some(cols) = m.first().map(Vec::len) else {
        report.diagnostics.push(Diagnostic::error(
            format!("{at}/{field}"),
            "transform-matrix-shape",
            format!("`{field}` is empty"),
        ));
        return;
    };
    if let Some(bad) = m.iter().position(|r| r.len() != cols) {
        report.diagnostics.push(Diagnostic::error(
            format!("{at}/{field}/{bad}"),
            "transform-matrix-shape",
            format!("row {bad} has {} entries, the first has {cols}", m[bad].len()),
        ));
        return;
    }
    let rows = m.len();
    let (ok, want) = match shape {
        MatrixShape::Square => (
            cols == rows && (2..=5).contains(&rows),
            "a rotation matrix is NxN with N between 2 and 5",
        ),
        MatrixShape::Augmented => (
            cols == rows || cols == rows + 1,
            "an affine matrix is NxN or Nx(N+1)",
        ),
    };
    if !ok {
        report.diagnostics.push(Diagnostic::error(
            format!("{at}/{field}"),
            "transform-matrix-shape",
            format!("`{field}` is {rows}x{cols}; {want}"),
        ));
    }
}

/// Whether one entry of a 0.6 dataset's `coordinateTransformations` is a shape
/// the image schema allows there.
///
/// 0.6 caps the list at one entry, so the entry has to carry everything, being
/// a scale, an identity, or a sequence of a scale and at most a translation.
/// That is why the revision added `sequence` at all.
fn is_dataset_shaped(t: &Transform) -> bool {
    match &t.kind {
        TransformKind::Identity | TransformKind::Scale { .. } => true,
        TransformKind::Sequence { transformations } => {
            let scales = transformations
                .iter()
                .filter(|i| matches!(i.kind, TransformKind::Scale { .. }))
                .count();
            let others = transformations
                .iter()
                .filter(|i| !matches!(i.kind, TransformKind::Scale { .. }))
                .count();
            let translations = transformations
                .iter()
                .filter(|i| matches!(i.kind, TransformKind::Translation { .. }))
                .count();
            scales == 1 && others == translations && translations <= 1
        }
        _ => false,
    }
}

/// The list rule 0.4 and 0.5 apply to a dataset's `coordinateTransformations`.
///
/// Their schema spells it as `contains` a scale with `maxContains: 1`, over
/// items that are each a scale or a translation. So `[scale]` and
/// `[scale, translation]` are both correct, and a bare `translation` *entry* is
/// correct as long as the list carries exactly one scale.
///
/// Checking each entry as if it had to be a whole dataset transformation
/// rejected `[scale, translation]`, which petunia's own `.ozx` fixtures are
/// written as; a level-3 walk over one is what surfaced it.
fn check_dataset_list(transforms: &[Transform], at: &str, report: &mut Report) {
    let mut scales = 0usize;
    for (i, t) in transforms.iter().enumerate() {
        match &t.kind {
            TransformKind::Scale { .. } => scales += 1,
            TransformKind::Translation { .. } => {}
            _ => report.diagnostics.push(Diagnostic::error(
                format!("{at}/{i}"),
                "dataset-transform-shape",
                format!(
                    "0.4 and 0.5 allow a scale or a translation per dataset entry; \
                     found {:?}",
                    t.type_name()
                ),
            )),
        }
    }
    if scales != 1 && !transforms.is_empty() {
        report.diagnostics.push(Diagnostic::error(
            at.to_string(),
            "dataset-transform-one-scale",
            format!("a dataset must carry exactly one scale, found {scales}"),
        ));
    }
}

impl Validate for Dataset {
    fn validate(&self, version: &NgffVersion, at: &str, report: &mut Report) {
        if self.path.is_empty() {
            report.diagnostics.push(Diagnostic::error(
                format!("{at}/path"),
                "dataset-path-required",
                "a dataset must name the array it describes",
            ));
        }
        if self.coordinate_transformations.is_empty() {
            report.diagnostics.push(Diagnostic::error(
                format!("{at}/coordinateTransformations"),
                "dataset-transform-required",
                "a dataset must carry at least one coordinateTransformations entry",
            ));
        }
        // 0.6 caps a dataset at one transformation, which is why it added
        // `sequence`: that is the only way the revision can put a scale and a
        // translation on one level.
        if version.is_v06() && self.coordinate_transformations.len() > 1 {
            report.diagnostics.push(Diagnostic::error(
                format!("{at}/coordinateTransformations"),
                "dataset-transform-single",
                format!(
                    "0.6 allows one transformation per dataset, found {}; \
                     compose them with a sequence",
                    self.coordinate_transformations.len()
                ),
            ));
        }
        // The list rule differs between the revisions, and so does what one
        // entry may be. 0.6 allows one entry carrying everything; 0.4 and 0.5
        // allow a scale plus an optional translation as separate entries.
        if version.is_v06() {
            for (i, t) in self.coordinate_transformations.iter().enumerate() {
                let ptr = format!("{at}/coordinateTransformations/{i}");
                if !is_dataset_shaped(t) {
                    report.diagnostics.push(Diagnostic::error(
                        ptr.clone(),
                        "dataset-transform-shape",
                        format!(
                            "a dataset transformation must be a scale, an identity, or \
                             a sequence of a scale and a translation; found {:?}",
                            t.type_name()
                        ),
                    ));
                }
                check_dataset_endpoints(t, &ptr, report);
            }
        } else {
            check_dataset_list(
                &self.coordinate_transformations,
                &format!("{at}/coordinateTransformations"),
                report,
            );
        }
    }
}

/// The endpoints a 0.6 dataset transformation must name.
///
/// `image.schema` requires both, with `input` carrying a `path` (the array) and
/// `output` a `name` (the coordinate system). Each is an object, and the
/// bare-string spelling is a *system name*, so it cannot say which array the
/// transformation starts from.
///
/// The bare string is reported as a warning rather than an error, and that is
/// the corpus's doing rather than a judgement. `attributes/spec/invalid/image/
/// invalid_multiscale_transform_input_output` is a bare-string pair the
/// specification calls **invalid**, while ten of its own **valid** level-3
/// stores write exactly that shape against the same `image.schema`, including
/// `zarr/strict/valid/image/image.ome.zarr`. Rejecting a document upstream
/// calls valid is the one failure with no defence, so the object-shaped rules
/// below are errors and the bare string is not.
fn check_dataset_endpoints(t: &Transform, at: &str, report: &mut Report) {
    use super::transform::Endpoint;

    let endpoint = |end: &Option<Endpoint>, what: &str, key: &str, has_key: bool| match end {
        None => Some(Diagnostic::error(
            format!("{at}/{what}"),
            "dataset-endpoints-required",
            format!("0.6 requires a dataset transformation to name its {what}"),
        )),
        Some(Endpoint::Name(_)) => Some(Diagnostic::warning(
            format!("{at}/{what}"),
            "dataset-endpoint-shape",
            format!(
                "{what} is a bare string; the schema asks for an object carrying \
                 `{key}`"
            ),
        )),
        Some(Endpoint::Object(_)) if !has_key => Some(Diagnostic::error(
            format!("{at}/{what}"),
            "dataset-endpoint-key",
            format!("a dataset transformation's {what} must carry `{key}`"),
        )),
        Some(Endpoint::Object(_)) => None,
    };

    let input_path = t.input.as_ref().and_then(Endpoint::path).is_some();
    let output_name = t.output.as_ref().and_then(Endpoint::system).is_some();
    for d in [
        endpoint(&t.input, "input", "path", input_path),
        endpoint(&t.output, "output", "name", output_name),
    ]
    .into_iter()
    .flatten()
    {
        report.diagnostics.push(d);
    }
}

/// The axis types the strict profile's vocabulary allows.
///
/// `strict_axes.schema`'s enum. The base schema lets an axis carry any type,
/// which is why the base rule above is a warning and this one is an error.
const STRICT_AXIS_TYPES: [&str; 7] = [
    "array",
    "channel",
    "time",
    "space",
    "displacement",
    "coordinate",
    "frequency",
];

impl Validate for Multiscales {
    /// `strict_image.schema` requires `name`, `type` and `metadata` on every
    /// multiscales object, and `strict_axes.schema` fixes the axis vocabulary.
    /// All four are things petunia knows and writes at Standard detail.
    fn validate_strict(&self, _version: &NgffVersion, at: &str, report: &mut Report) {
        require_strict(self.name.is_some(), "name", "strict-image-name", at, report);
        require_strict(self.method.is_some(), "type", "strict-image-type", at, report);
        require_strict(
            self.metadata.is_some(),
            "metadata",
            "strict-image-metadata",
            at,
            report,
        );

        let Some(axes) = self.effective_axes() else { return };
        let ptr = if self.axes.is_some() {
            format!("{at}/axes")
        } else {
            format!("{at}/coordinateSystems/0/axes")
        };
        for (i, a) in axes.iter().enumerate() {
            if let Some(t) = &a.axis_type
                && !STRICT_AXIS_TYPES.contains(&t.as_str())
            {
                report.diagnostics.push(Diagnostic::error(
                    format!("{ptr}/{i}/type"),
                    "strict-axis-type-vocabulary",
                    format!(
                        "axis type {t:?} is outside the strict profile's {} terms",
                        STRICT_AXIS_TYPES.len()
                    ),
                ));
            }
        }
    }

    fn validate(&self, version: &NgffVersion, at: &str, report: &mut Report) {
        let axes = self.effective_axes();

        // --- the axes exist and are where the revision puts them ------------
        match (&self.axes, &self.coordinate_systems) {
            (None, None) => report.diagnostics.push(Diagnostic::error(
                at.to_string(),
                "axes-required",
                "no axes: 0.4 and 0.5 declare them under `axes`, 0.6 under \
                 `coordinateSystems`",
            )),
            (Some(_), Some(_)) => report.diagnostics.push(Diagnostic::error(
                at.to_string(),
                "axes-one-spelling",
                "both `axes` and `coordinateSystems` are declared; a document \
                 uses one revision's spelling or the other",
            )),
            (Some(_), None) if version.is_v06() => {
                report.diagnostics.push(Diagnostic::warning(
                    format!("{at}/axes"),
                    "axes-revision-shape",
                    "0.6 declares axes inside `coordinateSystems`, not under `axes`",
                ));
            }
            (None, Some(_)) if !version.is_v06() => {
                report.diagnostics.push(Diagnostic::warning(
                    format!("{at}/coordinateSystems"),
                    "axes-revision-shape",
                    "`coordinateSystems` is RFC-5 / 0.6; this document declares an \
                     earlier revision",
                ));
            }
            _ => {}
        }
        // 0.6 with systems declared but none resolvable as intrinsic.
        if axes.is_none() && self.coordinate_systems.is_some() {
            report.diagnostics.push(Diagnostic::semantic(
                format!("{at}/coordinateSystems"),
                "intrinsic-system-unresolved",
                "no dataset names a declared coordinate system, and there is more \
                 than one to choose from, so the document does not identify its \
                 own axes",
            ));
        }

        if let Some(axes) = axes {
            let ptr = if self.axes.is_some() {
                format!("{at}/axes")
            } else {
                format!("{at}/coordinateSystems/0/axes")
            };
            for (i, a) in axes.iter().enumerate() {
                a.validate(version, &format!("{ptr}/{i}"), report);
            }
            check_axis_list(axes, version, &ptr, report);
        }

        // --- datasets -------------------------------------------------------
        if self.datasets.is_empty() {
            report.diagnostics.push(Diagnostic::error(
                format!("{at}/datasets"),
                "datasets-non-empty",
                "a multiscales object must describe at least one resolution level",
            ));
        }
        let rank = axes.map(<[Axis]>::len);
        let declared: Vec<&str> = self
            .coordinate_systems
            .iter()
            .flatten()
            .map(|s| s.name.as_str())
            .collect();
        for (i, d) in self.datasets.iter().enumerate() {
            let ptr = format!("{at}/datasets/{i}");
            d.validate(version, &ptr, report);
            for (j, t) in d.coordinate_transformations.iter().enumerate() {
                let tptr = format!("{ptr}/coordinateTransformations/{j}");
                check_transform(t, rank, &tptr, report);
                // A named output must name something that exists. An `output`
                // pointing at an undeclared system is the one cross-reference
                // error catchable without the hierarchy.
                if !declared.is_empty()
                    && let Some(name) = t.output.as_ref().and_then(super::Endpoint::system)
                    && !declared.contains(&name)
                {
                    report.diagnostics.push(Diagnostic::semantic(
                        format!("{tptr}/output"),
                        "output-system-declared",
                        format!(
                            "output names coordinate system {name:?}, which this \
                             multiscales object does not declare"
                        ),
                    ));
                }
            }
        }

        // --- the multiscales-level chain ------------------------------------
        //
        // Never checked before, and it is where the specification's own
        // invalid-transform corpus puts every one of its cases: a broken
        // registration sits here, not on a dataset.
        for (i, t) in self.coordinate_transformations.iter().flatten().enumerate() {
            let ptr = format!("{at}/coordinateTransformations/{i}");
            check_transform(t, None, &ptr, report);
            // 0.6 relates one *named* system to another here, so both ends
            // have to be named. 0.4 and 0.5 have one implicit target and no
            // syntax for saying so.
            if version.is_v06() {
                for (end, what) in [(&t.input, "input"), (&t.output, "output")] {
                    if end.is_none() {
                        report.diagnostics.push(Diagnostic::error(
                            format!("{ptr}/{what}"),
                            "transform-endpoints-required",
                            format!(
                                "a transformation between coordinate systems must name \
                                 its {what}"
                            ),
                        ));
                    }
                }
            }
        }

        // --- leftovers ------------------------------------------------------
        if self.extra.contains_key("version") {
            report.diagnostics.push(Diagnostic::warning(
                format!("{at}/version"),
                "multiscales-version-obsolete",
                "`version` inside a multiscales item is a 0.4-ism; 0.5 moved it to \
                 `ome.version` and neither later schema has a slot for it",
            ));
        }
    }
}

impl Validate for Scene {
    fn validate(&self, version: &NgffVersion, at: &str, report: &mut Report) {
        // A scene *is* its transformations. The schema requires the key and
        // gives it `minItems: 1`, which are two findings rather than one: a
        // document with no key is not a scene, and one with an empty list is a
        // scene that relates nothing.
        let Some(transforms) = &self.coordinate_transformations else {
            report.diagnostics.push(Diagnostic::error(
                format!("{at}/coordinateTransformations"),
                "scene-transformations-required",
                "a scene must carry `coordinateTransformations`",
            ));
            return;
        };
        if transforms.is_empty() {
            report.diagnostics.push(Diagnostic::error(
                format!("{at}/coordinateTransformations"),
                "scene-transformations-non-empty",
                "a scene's `coordinateTransformations` must hold at least one \
                 transformation",
            ));
        }

        for (i, system) in self.coordinate_systems.iter().flatten().enumerate() {
            let ptr = format!("{at}/coordinateSystems/{i}/axes");
            for (j, axis) in system.axes.iter().enumerate() {
                axis.validate(version, &format!("{ptr}/{j}"), report);
            }
            check_axis_list(&system.axes, version, &ptr, report);
        }

        let declared = self.declared_systems();
        for (i, t) in transforms.iter().enumerate() {
            let ptr = format!("{at}/coordinateTransformations/{i}");
            // `None` rank: a scene transformation spans two different
            // coordinate systems, so no one axis count fits its vectors.
            check_transform(t, None, &ptr, report);
            check_scene_endpoints(t, &declared, &ptr, report);
        }
    }
}

/// The endpoints a scene transformation must name.
///
/// 0.6 is explicit about this one, and says "If used inside `scene` metadata, the
/// `input` and `output` fields of `coordinateTransformations` MUST contain a
/// json object, which MUST contain the field `name` and MAY contain the field
/// `path`." Every scene document in the corpus writes them that way, valid and
/// invalid alike, so the bare string is an error here where the dataset-level
/// rule has to settle for a warning. See [`check_dataset_endpoints`].
///
/// An endpoint with a `path` names a system in another group, which only a
/// store walk can resolve. One without a `path` has to name a system this
/// block declares, and that is checkable here.
fn check_scene_endpoints(t: &Transform, declared: &[&str], at: &str, report: &mut Report) {
    use super::transform::Endpoint;

    for (end, what) in [(&t.input, "input"), (&t.output, "output")] {
        let ptr = format!("{at}/{what}");
        match end {
            None => report.diagnostics.push(Diagnostic::error(
                ptr,
                "scene-endpoints-required",
                format!("a scene transformation must name its {what}"),
            )),
            Some(Endpoint::Name(_)) => report.diagnostics.push(Diagnostic::error(
                ptr,
                "scene-endpoint-shape",
                format!(
                    "{what} is a bare string; inside a scene it must be an object \
                     carrying `name`"
                ),
            )),
            Some(Endpoint::Object(o)) => match &o.name {
                None => report.diagnostics.push(Diagnostic::error(
                    ptr,
                    "scene-endpoint-name",
                    format!("a scene transformation's {what} must carry `name`"),
                )),
                Some(name) if o.path.is_none() && !declared.contains(&name.as_str()) => {
                    report.diagnostics.push(Diagnostic::semantic(
                        ptr,
                        "scene-system-declared",
                        format!(
                            "{what} names coordinate system {name:?} with no `path`, \
                             and this scene declares no such system"
                        ),
                    ));
                }
                Some(_) => {}
            },
        }
    }
}

/// The rules about the axis list as a whole.
fn check_axis_list(axes: &[Axis], version: &NgffVersion, ptr: &str, report: &mut Report) {
    // Unique names, in every revision: it is what makes an axis addressable at
    // all. The schema's own `uniqueItems` catches the narrower case of two
    // axes being identical, rather than merely sharing a name.
    for i in 0..axes.len() {
        if let Some(j) = axes[..i].iter().position(|a| a.name == axes[i].name) {
            report.diagnostics.push(Diagnostic::error(
                format!("{ptr}/{i}/name"),
                "axis-names-unique",
                format!("axis name {:?} is already used at index {j}", axes[i].name),
            ));
        }
    }

    let rules = axis_rules(version);
    if axes.len() < rules.min || axes.len() > rules.max {
        report.diagnostics.push(Diagnostic::error(
            ptr.to_string(),
            "axes-count",
            format!(
                "this revision allows {} to {} axes, found {}",
                rules.min,
                rules.max,
                axes.len()
            ),
        ));
    }

    // Two or three space axes, or - 0.6 only, and spelled as the other half
    // of a `oneOf` - at least two axes of type `array`, which is how a
    // document says its coordinates are indices rather than positions.
    let spatial = axes.iter().filter(|a| a.is_spatial()).count();
    let array_typed =
        axes.iter().filter(|a| a.axis_type.as_deref() == Some("array")).count();
    let ok = (2..=3).contains(&spatial) || (version.is_v06() && array_typed >= 2);
    if !ok {
        report.diagnostics.push(Diagnostic::error(
            ptr.to_string(),
            "axes-spatial-count",
            format!("2 or 3 space axes are required, found {spatial}"),
        ));
    }

    if !rules.ordered {
        return;
    }

    // Ordering: time, then channel or custom, then space. Checked by rank so
    // the message can name the pair that is out of order.
    let rank_of = |a: &Axis| match a.axis_type.as_deref() {
        Some("time") => 0u8,
        Some("channel") => 1,
        None | Some("space") => 2,
        Some(_) => 1,
    };
    for i in 1..axes.len() {
        if rank_of(&axes[i]) < rank_of(&axes[i - 1]) {
            report.diagnostics.push(Diagnostic::error(
                format!("{ptr}/{i}"),
                "axes-order",
                format!(
                    "axis {:?} may not follow {:?}: 0.4 and 0.5 order axes time, \
                     then channel or custom, then space",
                    axes[i].name,
                    axes[i - 1].name
                ),
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(doc: &str) -> Multiscales {
        serde_json::from_str(doc).unwrap_or_else(|e| panic!("parse: {e}"))
    }

    fn rules(r: &Report) -> Vec<&str> {
        r.diagnostics.iter().map(|d| d.rule).collect()
    }

    const V05: NgffVersion = NgffVersion::V05;

    fn v06() -> NgffVersion {
        NgffVersion::V06("0.6".into())
    }

    #[test]
    fn a_well_formed_zero_five_image_reports_nothing() {
        let m = ms(r#"{"axes":[{"name":"y","type":"space"},{"name":"x","type":"space"}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"scale","scale":[1.0,1.0]}]}]}"#);
        let r = m.report(&V05);
        assert!(r.is_valid(), "{:?}", r.diagnostics);
        assert!(r.diagnostics.is_empty(), "{:?}", r.diagnostics);
    }

    /// The length check is the one a schema cannot make, because it relates two
    /// separate parts of the document to each other.
    ///
    /// So it is `Semantic`, not `Error`, and the document stays *valid* while
    /// ceasing to be *sound*. The specification ships exactly this shape as a
    /// valid document, and petunia has to agree with it about that while still
    /// telling a caller the store has no usable pixel size.
    #[test]
    fn a_scale_of_the_wrong_length_names_the_scale() {
        let m = ms(r#"{"axes":[{"name":"y","type":"space"},{"name":"x","type":"space"}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"scale","scale":[1.0,1.0,1.0]}]}]}"#);
        let r = m.report(&V05);
        assert!(r.is_valid(), "the schema cannot see this: {:?}", r.diagnostics);
        assert!(!r.is_sound());
        let d = r.faults().next().expect("a fault");
        assert_eq!(d.rule, "transform-length-matches-axes");
        assert_eq!(d.pointer, "/datasets/0/coordinateTransformations/0/scale");
    }

    #[test]
    fn duplicate_axis_names_are_reported_against_the_second_one() {
        let m = ms(r#"{"axes":[{"name":"x","type":"space"},{"name":"x","type":"space"}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"scale","scale":[1.0,1.0]}]}]}"#);
        let r = m.report(&V05);
        assert!(rules(&r).contains(&"axis-names-unique"), "{:?}", r.diagnostics);
        // The schema's own `uniqueItems` on the axes array catches this, so it
        // is a schema error rather than a finding beyond the schema's reach.
        assert!(!r.is_valid());
        assert_eq!(r.errors().next().unwrap().pointer, "/axes/1/name");
    }

    /// 0.6 did not loosen the upper bound, whatever an RFC index suggests.
    ///
    /// 0.6's shipped `axes.schema` still says `maxItems: 5` and still
    /// requires two or three space axes, so a six-axis document is invalid
    /// under 0.6 exactly as it is under 0.5. What the draft did change is the
    /// lower bound and the ordering rule, which the two tests below pin.
    #[test]
    fn zero_six_still_caps_the_axis_list_at_five() {
        let doc = r#"{"coordinateSystems":[{"name":"i","axes":[
              {"name":"a","type":"space"},{"name":"b","type":"space"},
              {"name":"c","type":"space"},{"name":"d","type":"space"},
              {"name":"e","type":"space"},{"name":"f","type":"space"}]}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"scale","scale":[1,1,1,1,1,1],"output":{"name":"i"}}]}]}"#;
        let m = ms(doc);
        for v in [V05, v06()] {
            let r = m.report(&v);
            let names = rules(&r);
            assert!(names.contains(&"axes-count"), "{v:?}: {names:?}");
            assert!(names.contains(&"axes-spatial-count"), "{v:?}: {names:?}");
        }
    }

    /// The lower bound is what moved. 0.4 and 0.5 require two axes, and 0.6
    /// allows one. The spatial-count rule still objects to a lone axis, so the
    /// count rule is checked on its own here.
    #[test]
    fn zero_six_allows_a_single_axis_where_zero_five_does_not() {
        let m = ms(r#"{"coordinateSystems":[{"name":"i","axes":[{"name":"x","type":"space"}]}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"scale","scale":[1],"output":{"name":"i"}}]}]}"#);
        assert!(!rules(&m.report(&v06())).contains(&"axes-count"));
        assert!(rules(&m.report(&V05)).contains(&"axes-count"));
    }

    /// 0.6 says nothing about axis order, so a document 0.5 would reject
    /// for ordering passes.
    #[test]
    fn zero_six_drops_the_ordering_rule() {
        let m = ms(r#"{"coordinateSystems":[{"name":"i","axes":[
              {"name":"y","type":"space"},{"name":"c","type":"channel"},
              {"name":"x","type":"space"}]}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"scale","scale":[1,1,1],"output":{"name":"i"}}]}]}"#);
        assert!(!rules(&m.report(&v06())).contains(&"axes-order"));
        assert!(rules(&m.report(&V05)).contains(&"axes-order"));
    }

    /// The other half of 0.6's `oneOf`. A document whose axes are indices
    /// rather than positions says so with `type: "array"`, and then the
    /// space-axis count does not apply.
    #[test]
    fn zero_six_accepts_array_typed_axes_instead_of_space_axes() {
        let m = ms(r#"{"coordinateSystems":[{"name":"i","axes":[
              {"name":"j","type":"array"},{"name":"i","type":"array"}]}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"scale","scale":[1,1],"output":{"name":"i"}}]}]}"#);
        assert!(!rules(&m.report(&v06())).contains(&"axes-spatial-count"));
    }

    #[test]
    fn axes_out_of_order_are_reported_under_zero_five() {
        let m = ms(r#"{"axes":[{"name":"y","type":"space"},{"name":"c","type":"channel"},
              {"name":"x","type":"space"}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"scale","scale":[1,1,1]}]}]}"#);
        let r = m.report(&V05);
        assert!(rules(&r).contains(&"axes-order"), "{:?}", r.diagnostics);
    }

    /// An orientation on a channel axis is a meaningless statement, and RFC-4
    /// forbids it.
    #[test]
    fn rfc4_orientation_is_refused_on_a_non_spatial_axis() {
        let m = ms(r#"{"axes":[
              {"name":"c","type":"channel",
               "orientation":{"type":"anatomical","value":"left-to-right"}},
              {"name":"y","type":"space"},{"name":"x","type":"space"}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"scale","scale":[1,1,1]}]}]}"#);
        let r = m.report(&V05);
        assert!(rules(&r).contains(&"rfc4-orientation-spatial-only"), "{:?}", r.diagnostics);
        assert_eq!(r.errors().next().unwrap().pointer, "/axes/0/orientation");
        assert!(!r.is_valid());
    }

    #[test]
    fn an_orientation_outside_the_vocabulary_is_only_a_warning() {
        let m = ms(r#"{"axes":[{"name":"y","type":"space",
               "orientation":{"type":"anatomical","value":"sideways"}},
              {"name":"x","type":"space"}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"scale","scale":[1,1]}]}]}"#);
        let r = m.report(&V05);
        assert!(r.is_valid(), "{:?}", r.diagnostics);
        assert!(rules(&r).contains(&"rfc4-orientation-vocabulary"));
    }

    #[test]
    fn a_dataset_transform_that_is_not_a_scale_is_refused() {
        let m = ms(r#"{"axes":[{"name":"y","type":"space"},{"name":"x","type":"space"}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"affine","affine":[[1,0,0],[0,1,0]]}]}]}"#);
        let r = m.report(&V05);
        assert!(rules(&r).contains(&"dataset-transform-shape"), "{:?}", r.diagnostics);
    }

    /// A sequence of a scale and a translation is exactly what 0.6 needs to
    /// put both on one dataset, so it must pass.
    #[test]
    fn a_scale_then_translation_sequence_is_accepted() {
        let m = ms(r#"{"coordinateSystems":[{"name":"i","axes":[
              {"name":"y","type":"space"},{"name":"x","type":"space"}]}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"sequence","transformations":[
                {"type":"scale","scale":[1,1]},
                {"type":"translation","translation":[0,0]}],
               "input":{"path":"0"},"output":{"name":"i"}}]}]}"#);
        let r = m.report(&v06());
        assert!(r.is_valid(), "{:?}", r.diagnostics);
    }

    #[test]
    fn zero_six_allows_one_transformation_per_dataset() {
        let m = ms(r#"{"coordinateSystems":[{"name":"i","axes":[
              {"name":"y","type":"space"},{"name":"x","type":"space"}]}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"scale","scale":[1,1],"output":{"name":"i"}},
              {"type":"translation","translation":[0,0],"output":{"name":"i"}}]}]}"#);
        let r = m.report(&v06());
        assert!(rules(&r).contains(&"dataset-transform-single"), "{:?}", r.diagnostics);
    }

    #[test]
    fn an_output_naming_an_undeclared_system_is_reported() {
        let m = ms(r#"{"coordinateSystems":[{"name":"i","axes":[
              {"name":"y","type":"space"},{"name":"x","type":"space"}]}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"scale","scale":[1,1],"output":{"name":"elsewhere"}}]}]}"#);
        let r = m.report(&v06());
        assert!(rules(&r).contains(&"output-system-declared"), "{:?}", r.diagnostics);
    }

    #[test]
    fn a_document_with_no_axes_at_all_says_so_once() {
        let m = ms(r#"{"datasets":[{"path":"0","coordinateTransformations":[
              {"type":"scale","scale":[1,1]}]}]}"#);
        let r = m.report(&V05);
        assert_eq!(rules(&r), vec!["axes-required"]);
    }

    #[test]
    fn an_empty_dataset_list_is_refused() {
        let m = ms(r#"{"axes":[{"name":"y","type":"space"},{"name":"x","type":"space"}],
            "datasets":[]}"#);
        let r = m.report(&V05);
        assert!(rules(&r).contains(&"datasets-non-empty"));
    }

    #[test]
    fn a_v04_era_version_key_is_a_warning_not_an_error() {
        let m = ms(r#"{"version":"0.4",
            "axes":[{"name":"y","type":"space"},{"name":"x","type":"space"}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"scale","scale":[1,1]}]}]}"#);
        let r = m.report(&V05);
        assert!(r.is_valid(), "{:?}", r.diagnostics);
        assert!(rules(&r).contains(&"multiscales-version-obsolete"));
    }

    fn doc(text: &str) -> ImageDocument {
        serde_json::from_str(text).unwrap_or_else(|e| panic!("parse: {e}"))
    }

    /// The specification's `no_multiscales`. Checking each entry of an empty
    /// list checks nothing, so the rule has to be about the list.
    #[test]
    fn an_empty_multiscales_list_is_refused() {
        let r = doc(r#"{"multiscales":[]}"#).report(&V05);
        assert!(!r.is_valid());
        assert!(rules(&r).contains(&"multiscales-non-empty"));
        assert_eq!(r.diagnostics[0].pointer, "/multiscales");
    }

    /// The specification's `bad_rotation3`, 2 rows of 3. A rotation matrix is
    /// square and nothing else, while an affine of the same shape is the
    /// ordinary augmented form.
    #[test]
    fn a_rotation_matrix_must_be_square_where_an_affine_need_not_be() {
        let rotation = ms(r#"{"coordinateSystems":[
              {"name":"a","axes":[{"name":"y","type":"space"},{"name":"x","type":"space"}]},
              {"name":"b","axes":[{"name":"y","type":"space"},{"name":"x","type":"space"}]}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"scale","scale":[1,1],"input":{"path":"0"},
               "output":{"name":"a"}}]}],
            "coordinateTransformations":[{"type":"rotation",
              "rotation":[[1,0,0],[0,1,0]],"input":{"name":"a"},
              "output":{"name":"b"}}]}"#);
        let r = rotation.report(&v06());
        assert!(!r.is_valid(), "{:?}", r.diagnostics);
        assert!(rules(&r).contains(&"transform-matrix-shape"));

        let affine = ms(r#"{"axes":[{"name":"y","type":"space"},{"name":"x","type":"space"}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"scale","scale":[1,1]}]}],
            "coordinateTransformations":[{"type":"affine",
              "affine":[[1,0,0],[0,1,0]]}]}"#);
        assert!(affine.report(&V05).is_valid(), "{:?}", affine.report(&V05).diagnostics);
    }

    /// 0.6 wants `input` to name the array by `path` and `output` the system by
    /// `name`. An object carrying the other key is the specification's
    /// `invalid_multiscale_transform_input` / `_output`.
    #[test]
    fn a_zero_six_dataset_endpoint_object_must_carry_the_right_key() {
        for (transform, rule) in [
            (r#"{"type":"scale","scale":[1,1],"input":{"name":"0"},"output":{"name":"i"}}"#,
             "dataset-endpoint-key"),
            (r#"{"type":"scale","scale":[1,1],"input":{"path":"0"},"output":{"path":"i"}}"#,
             "dataset-endpoint-key"),
        ] {
            let m = ms(&format!(
                r#"{{"coordinateSystems":[{{"name":"i","axes":[
                     {{"name":"y","type":"space"}},{{"name":"x","type":"space"}}]}}],
                   "datasets":[{{"path":"0","coordinateTransformations":[{transform}]}}]}}"#
            ));
            let r = m.report(&v06());
            assert!(!r.is_valid(), "{transform}: {:?}", r.diagnostics);
            assert!(rules(&r).contains(&rule), "{transform}: {:?}", r.diagnostics);
        }
    }

    /// The bare-string spelling is a warning, not an error, and that is the
    /// corpus's doing. `invalid_multiscale_transform_input_output` is a pair of
    /// bare strings the specification calls invalid, while ten of its own valid
    /// level-3 stores write exactly that against the same schema. Rejecting a
    /// document upstream calls valid is the failure with no defence.
    #[test]
    fn a_bare_string_endpoint_is_only_a_warning() {
        let m = ms(r#"{"coordinateSystems":[{"name":"i","axes":[
              {"name":"y","type":"space"},{"name":"x","type":"space"}]}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"scale","scale":[1,1],"input":"0","output":"i"}]}]}"#);
        let r = m.report(&v06());
        assert!(r.is_valid(), "{:?}", r.diagnostics);
        assert_eq!(
            r.diagnostics.iter().filter(|d| d.rule == "dataset-endpoint-shape").count(),
            2
        );
    }

    /// An absent endpoint is an error in every reading, because the schema
    /// requires both and no valid document in the corpus omits one.
    #[test]
    fn a_missing_zero_six_dataset_endpoint_is_an_error() {
        let m = ms(r#"{"coordinateSystems":[{"name":"i","axes":[
              {"name":"y","type":"space"},{"name":"x","type":"space"}]}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"scale","scale":[1,1]}]}]}"#);
        let r = m.report(&v06());
        assert_eq!(
            r.errors().filter(|d| d.rule == "dataset-endpoints-required").count(),
            2
        );
    }

    /// The strict profile is `allOf [base, extra]`, so a document it rejects
    /// must still pass the base profile it was written for.
    #[test]
    fn the_strict_profile_adds_name_type_and_metadata() {
        let d = doc(r#"{"multiscales":[{"axes":[
              {"name":"y","type":"space"},{"name":"x","type":"space"}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"scale","scale":[1,1]}]}]}]}"#);
        assert!(d.report(&V05).is_valid(), "the base profile accepts it");
        let r = d.report_with(&V05, super::super::Profile::Strict);
        assert!(!r.is_valid());
        for rule in ["strict-image-name", "strict-image-type", "strict-image-metadata"] {
            assert!(rules(&r).contains(&rule), "{rule} missing: {:?}", r.diagnostics);
        }
    }

    /// `strict_axes.schema` fixes the vocabulary the base schema leaves open,
    /// so the same axis type is a warning in one profile and an error in the
    /// other.
    #[test]
    fn the_strict_profile_fixes_the_axis_type_vocabulary() {
        let d = doc(r#"{"multiscales":[{"name":"i","type":"mean","metadata":{},
            "axes":[{"name":"q","type":"nonsense"},
                    {"name":"y","type":"space"},{"name":"x","type":"space"}],
            "datasets":[{"path":"0","coordinateTransformations":[
              {"type":"scale","scale":[1,1,1]}]}]}]}"#);
        assert!(d.report(&V05).is_valid(), "{:?}", d.report(&V05).diagnostics);
        let r = d.report_with(&V05, super::super::Profile::Strict);
        assert!(rules(&r).contains(&"strict-axis-type-vocabulary"), "{:?}", r.diagnostics);
    }

    // --- scene ------------------------------------------------------------

    fn scene(doc: &str) -> Scene {
        serde_json::from_str(doc).unwrap_or_else(|e| panic!("parse: {e}"))
    }

    /// A stitched tile grid, which is the shape the specification's own
    /// `tile_stitching` case has.
    #[test]
    fn a_scene_placing_two_images_in_a_shared_space_reports_nothing() {
        let s = scene(
            r#"{"coordinateTransformations":[
                 {"type":"translation","translation":[0,0],
                  "input":{"path":"tile_0","name":"physical"},
                  "output":{"name":"world"}},
                 {"type":"translation","translation":[0,348],
                  "input":{"path":"tile_1","name":"physical"},
                  "output":{"name":"world"}}],
               "coordinateSystems":[{"name":"world","axes":[
                 {"name":"y","type":"space","unit":"micrometer"},
                 {"name":"x","type":"space","unit":"micrometer"}]}]}"#,
        );
        let r = s.report(&v06());
        assert!(r.diagnostics.is_empty(), "{:?}", r.diagnostics);
    }

    /// The transformations are the scene. Absent and empty are two findings
    /// because the schema states them as two keywords.
    #[test]
    fn a_scene_with_no_transformations_is_invalid_either_way() {
        let missing = scene(r#"{"coordinateSystems":[{"name":"w","axes":[
              {"name":"y","type":"space"},{"name":"x","type":"space"}]}]}"#);
        let r = missing.report(&v06());
        assert!(rules(&r).contains(&"scene-transformations-required"), "{r:?}");

        let empty = scene(r#"{"coordinateTransformations":[]}"#);
        let r = empty.report(&v06());
        assert!(rules(&r).contains(&"scene-transformations-non-empty"), "{r:?}");
    }

    /// The same shape that is only a warning on a dataset transformation. 0.6
    /// says a scene's endpoints MUST be objects, and no scene document in the
    /// corpus writes them otherwise, so here the rule can be an error.
    #[test]
    fn a_bare_string_endpoint_is_an_error_inside_a_scene() {
        let s = scene(
            r#"{"coordinateTransformations":[
                 {"type":"translation","translation":[0,0],
                  "input":{"path":"tile_0","name":"physical"},
                  "output":"world"}],
               "coordinateSystems":[{"name":"world","axes":[
                 {"name":"y","type":"space"},{"name":"x","type":"space"}]}]}"#,
        );
        let r = s.report(&v06());
        assert!(!r.is_valid(), "{:?}", r.diagnostics);
        let d = r.errors().next().expect("an error");
        assert_eq!(d.rule, "scene-endpoint-shape");
        assert_eq!(d.pointer, "/coordinateTransformations/0/output");
    }

    /// Naming a system the scene does not declare, with no `path` to say it
    /// lives elsewhere. Legal by the schema, which cannot compare two parts of
    /// a document, and a dangling reference all the same.
    #[test]
    fn an_endpoint_naming_no_declared_system_is_unsound_not_invalid() {
        let s = scene(
            r#"{"coordinateTransformations":[
                 {"type":"translation","translation":[0,0],
                  "input":{"path":"tile_0","name":"physical"},
                  "output":{"name":"elsewhere"}}],
               "coordinateSystems":[{"name":"world","axes":[
                 {"name":"y","type":"space"},{"name":"x","type":"space"}]}]}"#,
        );
        let r = s.report(&v06());
        assert!(r.is_valid(), "{:?}", r.diagnostics);
        assert!(!r.is_sound());
        assert_eq!(r.faults().next().unwrap().rule, "scene-system-declared");
    }

    /// A bijection carries a forward and an inverse, and one of them alone is a
    /// transformation whose parameters do not parse rather than an unmodelled
    /// type. Both of the specification's bijection cases are this shape.
    #[test]
    fn a_bijection_missing_a_leg_is_reported_as_malformed_parameters() {
        let s = scene(
            r#"{"coordinateTransformations":[
                 {"type":"bijection","forward":{"type":"scale"},
                  "input":{"name":"one"},"output":{"name":"two"}}],
               "coordinateSystems":[{"name":"one","axes":[
                   {"name":"y","type":"space"},{"name":"x","type":"space"}]},
                 {"name":"two","axes":[
                   {"name":"y","type":"space"},{"name":"x","type":"space"}]}]}"#,
        );
        let r = s.report(&v06());
        assert!(
            rules(&r).contains(&"transform-parameters-malformed"),
            "{:?}",
            r.diagnostics
        );
    }
}
