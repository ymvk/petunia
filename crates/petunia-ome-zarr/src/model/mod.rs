// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Typed OME-NGFF metadata, as one model read and written through the same
//! definitions.
//!
//! [`super::metadata`] resolves a store and reduces what it finds to the
//! normalised shape the reader wants. This module is the layer under it. It
//! holds the documents themselves, as Rust types that serialise back to the
//! JSON they came from.
//!
//! # Lenient parse, strict validate
//!
//! Deserialising never rejects. Every optional field is `Option` or defaulted,
//! unknown keys are kept out of the way rather than refused, and a
//! transformation type from a revision this build does not model parses as
//! [`transform::TransformKind::Unknown`] instead of failing the document.
//!
//! That is deliberate, and it is not laxity. A reader whose parse is its
//! validator can only ever answer "yes" or "no", and it answers "no" to
//! documents it could have read. Those include ones the specification
//! repository itself ships, which write a transformation's `output` as a bare
//! string where the schema says object. Conformance is a separate question asked by
//! [`Validate`], which returns a list of [`Diagnostic`]s naming what is wrong
//! and where. One pass reads, the other judges, and a caller picks.
//!
//! # Nothing is dropped silently
//!
//! The parser this replaces built its lists with `filter_map`, so a malformed
//! axis vanished and the document came out one axis shorter than it declared.
//! That is not a smaller error than refusing it, because it decides which
//! array dimension is `c` and which is `z`. Here a malformed entry is either
//! carried in a shape that says so or reported as a diagnostic.

pub mod axes;
pub mod hcs;
pub mod image;
pub mod label;
pub mod omero;
pub mod scene;
pub mod transform;
pub mod validate;

pub use axes::{Axis, Orientation};
pub use hcs::{Plate, Well};
pub use image::{ImageDocument, Multiscales};
pub use label::ImageLabel;
pub use omero::Omero;
pub use scene::Scene;
pub use transform::{
    AxisTransform, CoordinateSystem, Endpoint, Matrix, Transform, TransformKind,
};

/// How badly a document departs from the revision it claims.
///
/// The three levels are not a gradient of confidence, they are three different
/// kinds of statement, and the distinction is the specification's own. Its
/// conformance levels say that a single attributes object "cannot validate
/// cross-references", so a finding that *does* relate two parts of a document
/// to each other is answering a question the schema never asked.
///
/// Without that separation the two get conflated, and the conflation shows up
/// immediately. The specification ships `mismatch_axes_units.json` as a
/// **valid** document even though its scale has two entries for three axes,
/// because JSON Schema cannot compare the lengths of two arrays. Reporting
/// that as a schema violation would make petunia disagree with the
/// specification about a file the specification is right about. Reporting it
/// as nothing at all would hide a store no reader can get a pixel size out of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    /// The document violates its schema. A validator that agrees with the
    /// specification reports exactly these.
    Error,
    /// The document satisfies its schema and contradicts itself (a vector of
    /// the wrong length, a name pointing at nothing, a duplicate axis). Legal
    /// by the letter, unusable in practice.
    Semantic,
    /// A SHOULD is violated, or the document uses something this reader
    /// understands and the schema does not bless. Readable, worth saying.
    Warning,
}

/// One departure from the specification, and where in the document it is.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Diagnostic {
    pub severity: Severity,
    /// An RFC 6901 JSON pointer into the document being validated.
    ///
    /// Naming the location is what lets a caller act on a diagnostic, and what
    /// lets the conformance suites be checked properly. The suites say which
    /// field of an invalid document is wrong, so a validator that only says
    /// "invalid" can pass them by accident.
    pub pointer: String,
    /// The rule, named as the specification names it.
    pub rule: &'static str,
    pub message: String,
}

impl Diagnostic {
    pub fn error(pointer: impl Into<String>, rule: &'static str, message: impl Into<String>) -> Self {
        Diagnostic {
            severity: Severity::Error,
            pointer: pointer.into(),
            rule,
            message: message.into(),
        }
    }

    pub fn warning(
        pointer: impl Into<String>,
        rule: &'static str,
        message: impl Into<String>,
    ) -> Self {
        Diagnostic {
            severity: Severity::Warning,
            pointer: pointer.into(),
            rule,
            message: message.into(),
        }
    }

    /// A finding the schema cannot express. See [`Severity::Semantic`].
    pub fn semantic(
        pointer: impl Into<String>,
        rule: &'static str,
        message: impl Into<String>,
    ) -> Self {
        Diagnostic {
            severity: Severity::Semantic,
            pointer: pointer.into(),
            rule,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let level = match self.severity {
            Severity::Error => "error",
            Severity::Semantic => "semantic",
            Severity::Warning => "warning",
        };
        write!(f, "{level} at {}: {} [{}]", self.pointer, self.message, self.rule)
    }
}

/// Everything a validation pass found, in document order.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct Report {
    pub diagnostics: Vec<Diagnostic>,
}

impl Report {
    /// Whether the document satisfies its schema.
    ///
    /// This is the verdict that must agree with the specification's, so it
    /// counts [`Severity::Error`] alone. A document can be valid and still
    /// unusable; [`Report::is_sound`] is the stronger question.
    pub fn is_valid(&self) -> bool {
        !self.diagnostics.iter().any(|d| d.severity == Severity::Error)
    }

    /// Whether the document is valid *and* free of self-contradiction.
    ///
    /// What a caller wants to know before trusting a store, as opposed to
    /// before claiming conformance.
    pub fn is_sound(&self) -> bool {
        !self
            .diagnostics
            .iter()
            .any(|d| matches!(d.severity, Severity::Error | Severity::Semantic))
    }

    pub fn errors(&self) -> impl Iterator<Item = &Diagnostic> {
        self.diagnostics.iter().filter(|d| d.severity == Severity::Error)
    }

    /// Findings of either kind that make the document unusable.
    pub fn faults(&self) -> impl Iterator<Item = &Diagnostic> {
        self.diagnostics
            .iter()
            .filter(|d| matches!(d.severity, Severity::Error | Severity::Semantic))
    }

    /// The one-line summary a caller prints when it does not want the list.
    ///
    /// Empty when the document is valid and has nothing worth remarking on.
    ///
    /// Schema errors and semantic findings are counted apart, so the line
    /// agrees with whichever of [`Report::is_valid`] and [`Report::is_sound`]
    /// the caller reports beside it.
    pub fn summary(&self) -> String {
        let count = |s: Severity| self.diagnostics.iter().filter(|d| d.severity == s).count();
        let (errors, semantic, warnings) =
            (count(Severity::Error), count(Severity::Semantic), count(Severity::Warning));
        match self.faults().next() {
            None if warnings == 0 => String::new(),
            None => format!("{warnings} warning(s); first: {}", self.diagnostics[0]),
            Some(first) if errors + semantic == 1 && warnings == 0 => first.to_string(),
            Some(first) => format!(
                "{errors} error(s), {semantic} semantic finding(s), {warnings} warning(s); \
                 first: {first}"
            ),
        }
    }
}

/// Which of the specification's two schema profiles to judge against.
///
/// The `strict_*` schemas are a different schema rather than a stricter
/// threshold. Each is `allOf [<base schema>, <extra requirements>]`, so a
/// strict run is the base rules plus the extras, never the extras alone, and
/// the two cannot be folded into one severity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Profile {
    /// `image.schema`, `plate.schema`, `label.schema` and friends.
    #[default]
    Base,
    /// The `strict_*` variants, which add required fields.
    Strict,
}

/// A document that can be checked against the revision it claims to follow.
pub trait Validate {
    /// Append every departure to `report`.
    ///
    /// `at` is the JSON pointer of this value inside the document, so nested
    /// types can name their own position without knowing where they sit.
    fn validate(&self, version: &crate::metadata::NgffVersion, at: &str, report: &mut Report);

    /// Append what the `strict_*` schema requires beyond the base one.
    ///
    /// Nothing by default, which is right for every document kind whose strict
    /// schema is a bare `$ref` to the base one. Run *alongside*
    /// [`Validate::validate`] rather than instead of it.
    fn validate_strict(
        &self,
        _version: &crate::metadata::NgffVersion,
        _at: &str,
        _report: &mut Report,
    ) {
    }

    /// Validate as a whole document, rooted at the empty pointer.
    fn report(&self, version: &crate::metadata::NgffVersion) -> Report {
        self.report_with(version, Profile::Base)
    }

    /// [`Validate::report`] against a chosen schema profile.
    fn report_with(&self, version: &crate::metadata::NgffVersion, profile: Profile) -> Report {
        let mut r = Report::default();
        self.validate(version, "", &mut r);
        if profile == Profile::Strict {
            self.validate_strict(version, "", &mut r);
        }
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warnings_alone_leave_a_document_valid() {
        let r = Report {
            diagnostics: vec![Diagnostic::warning("/axes/0", "unit", "unrecognised unit")],
        };
        assert!(r.is_valid());
        assert!(r.summary().contains("warning"));
    }

    #[test]
    fn one_error_invalidates_and_names_where() {
        let r = Report {
            diagnostics: vec![Diagnostic::error("/axes/1/name", "unique-names", "duplicate `x`")],
        };
        assert!(!r.is_valid());
        assert_eq!(r.errors().count(), 1);
        assert!(r.summary().contains("/axes/1/name"), "{}", r.summary());
    }

    /// A valid but unsound report must not summarise its findings as errors,
    /// or a verdict of valid would sit beside a count of errors.
    #[test]
    fn semantic_findings_are_counted_apart_from_errors() {
        let r = Report {
            diagnostics: vec![
                Diagnostic::semantic("/label", "ancestor-group-exists", "no group"),
                Diagnostic::semantic("/macro", "ancestor-group-exists", "no group"),
            ],
        };
        assert!(r.is_valid() && !r.is_sound());
        assert!(
            r.summary().starts_with("0 error(s), 2 semantic finding(s), 0 warning(s)"),
            "{}",
            r.summary()
        );
    }

    #[test]
    fn a_clean_document_summarises_to_nothing() {
        assert_eq!(Report::default().summary(), "");
    }
}
