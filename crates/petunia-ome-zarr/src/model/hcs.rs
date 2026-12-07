// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The high-content screening `plate` and `well` documents.
//!
//! A plate names its rows and columns and lists the wells that exist; a well
//! lists the fields of view inside it. Neither holds pixels (they are an index
//! over groups that do), so almost everything worth checking about one is a
//! cross-reference, and cross-references are exactly what a schema cannot see.
//! A well at `"A/1"` whose `rowIndex` points at row `"B"` satisfies every
//! schema and is nonsense, and saying so is most of what this module is for.

use serde::{Deserialize, Serialize};

use super::{Diagnostic, Report, Validate};
use crate::metadata::NgffVersion;

/// The `plate` document at the root of an HCS store.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Plate {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,

    /// 0.4 repeats the revision here. 0.5 moved it to `ome.version`, and the
    /// key is carried rather than dropped so a passthrough does not delete it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,

    #[serde(default)]
    pub rows: Vec<NamedEntry>,

    #[serde(default)]
    pub columns: Vec<NamedEntry>,

    #[serde(default)]
    pub wells: Vec<WellRef>,

    #[serde(
        rename = "field_count",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub field_count: Option<u32>,

    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub acquisitions: Vec<Acquisition>,

    #[serde(flatten, default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// One row or column label.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NamedEntry {
    pub name: String,
    #[serde(flatten, default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// A well the plate declares, by path and by grid position.
///
/// The two say the same thing twice, which is why they can disagree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WellRef {
    /// Store-relative, `"<row>/<column>"`.
    pub path: String,
    #[serde(rename = "rowIndex")]
    pub row_index: u32,
    #[serde(rename = "columnIndex")]
    pub column_index: u32,
    #[serde(flatten, default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Acquisition {
    pub id: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(
        rename = "maximumfieldcount",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub maximum_field_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Epoch seconds. Held as raw JSON so a fractional or negative stamp is a
    /// diagnostic naming the field rather than a parse failure that loses the
    /// whole plate.
    #[serde(
        rename = "starttime",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub start_time: Option<serde_json::Number>,
    #[serde(rename = "endtime", default, skip_serializing_if = "Option::is_none")]
    pub end_time: Option<serde_json::Number>,
    #[serde(flatten, default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// The `well` document listing the fields of view in one well.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Well {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(default)]
    pub images: Vec<FieldRef>,
    #[serde(flatten, default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// One field of view inside a well.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldRef {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acquisition: Option<u32>,
    #[serde(flatten, default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl Validate for Plate {
    /// `strict_plate.schema` requires the plate's `name` and, on every
    /// acquisition, `name` and `maximumfieldcount`. All three are labels and
    /// counts a plate's author knows; the base schema leaves them optional
    /// because a converter may not.
    fn validate_strict(&self, _version: &NgffVersion, at: &str, report: &mut Report) {
        let require = |present: bool, field: &str, rule: &'static str, at: &str,
                       report: &mut Report| {
            if !present {
                report.diagnostics.push(Diagnostic::error(
                    format!("{at}/{field}"),
                    rule,
                    format!("the strict profile requires `{field}`"),
                ));
            }
        };
        require(self.name.is_some(), "name", "strict-plate-name", at, report);
        for (i, a) in self.acquisitions.iter().enumerate() {
            let ptr = format!("{at}/acquisitions/{i}");
            require(a.name.is_some(), "name", "strict-acquisition-name", &ptr, report);
            require(
                a.maximum_field_count.is_some(),
                "maximumfieldcount",
                "strict-acquisition-maximumfieldcount",
                &ptr,
                report,
            );
        }
    }

    fn validate(&self, _version: &NgffVersion, at: &str, report: &mut Report) {
        if self.rows.is_empty() {
            report.diagnostics.push(Diagnostic::error(
                format!("{at}/rows"),
                "plate-rows-non-empty",
                "a plate must declare at least one row",
            ));
        }
        if self.columns.is_empty() {
            report.diagnostics.push(Diagnostic::error(
                format!("{at}/columns"),
                "plate-columns-non-empty",
                "a plate must declare at least one column",
            ));
        }
        check_unique(&self.rows, &format!("{at}/rows"), "plate-row-names-unique", report);
        check_names(&self.rows, &format!("{at}/rows"), "row", report);
        check_names(&self.columns, &format!("{at}/columns"), "column", report);
        check_unique(
            &self.columns,
            &format!("{at}/columns"),
            "plate-column-names-unique",
            report,
        );

        // `wells` is required and `minItems: 1`: a plate with no wells
        // describes a grid and nothing in it.
        if self.wells.is_empty() {
            report.diagnostics.push(Diagnostic::error(
                format!("{at}/wells"),
                "plate-wells-non-empty",
                "a plate must list at least one well",
            ));
        }
        // `field_count` is `exclusiveMinimum: 0`, so zero is not "unset", it is
        // a claim that every well has no fields.
        if self.field_count == Some(0) {
            report.diagnostics.push(Diagnostic::error(
                format!("{at}/field_count"),
                "plate-field-count-positive",
                "field_count must be greater than zero",
            ));
        }
        for (i, a) in self.acquisitions.iter().enumerate() {
            let ptr = format!("{at}/acquisitions/{i}");
            if a.maximum_field_count == Some(0) {
                report.diagnostics.push(Diagnostic::error(
                    format!("{ptr}/maximumfieldcount"),
                    "acquisition-field-count-positive",
                    "maximumfieldcount must be greater than zero",
                ));
            }
            // Epoch seconds, so `minimum: 0`. A negative or fractional stamp is
            // not an early acquisition, it is a unit mix-up.
            for (v, what) in [(&a.start_time, "starttime"), (&a.end_time, "endtime")] {
                if let Some(t) = v {
                    if !t.is_i64() {
                        report.diagnostics.push(Diagnostic::error(
                            format!("{ptr}/{what}"),
                            "acquisition-time-integer",
                            format!("{what} is epoch seconds and must be a whole number"),
                        ));
                    } else if t.as_i64().is_some_and(|n| n < 0) {
                        report.diagnostics.push(Diagnostic::error(
                            format!("{ptr}/{what}"),
                            "acquisition-time-non-negative",
                            format!("{what} is epoch seconds and must not be negative"),
                        ));
                    }
                }
            }
        }

        for (i, w) in self.wells.iter().enumerate() {
            let ptr = format!("{at}/wells/{i}");
            // The index must land inside the grid the plate just declared.
            if w.row_index as usize >= self.rows.len() {
                report.diagnostics.push(Diagnostic::semantic(
                    format!("{ptr}/rowIndex"),
                    "well-row-index-in-range",
                    format!(
                        "rowIndex {} but the plate declares {} rows",
                        w.row_index,
                        self.rows.len()
                    ),
                ));
            }
            if w.column_index as usize >= self.columns.len() {
                report.diagnostics.push(Diagnostic::semantic(
                    format!("{ptr}/columnIndex"),
                    "well-column-index-in-range",
                    format!(
                        "columnIndex {} but the plate declares {} columns",
                        w.column_index,
                        self.columns.len()
                    ),
                ));
            }
            // And the path must spell the same cell the indices point at. The
            // two are written independently and there is nothing but this to
            // stop them drifting.
            if let (Some(row), Some(col)) = (
                self.rows.get(w.row_index as usize),
                self.columns.get(w.column_index as usize),
            ) {
                let expected = format!("{}/{}", row.name, col.name);
                if w.path != expected {
                    report.diagnostics.push(Diagnostic::semantic(
                        format!("{ptr}/path"),
                        "well-path-matches-indices",
                        format!(
                            "path {:?} but rowIndex / columnIndex name {expected:?}",
                            w.path
                        ),
                    ));
                }
            }
        }

        // Acquisition ids are what a well's `acquisition` points at, so a
        // duplicate makes the reference ambiguous.
        for i in 0..self.acquisitions.len() {
            if let Some(j) =
                self.acquisitions[..i].iter().position(|a| a.id == self.acquisitions[i].id)
            {
                report.diagnostics.push(Diagnostic::semantic(
                    format!("{at}/acquisitions/{i}/id"),
                    "acquisition-ids-unique",
                    format!("acquisition id {} is already used at index {j}", self.acquisitions[i].id),
                ));
            }
        }
    }
}

impl Validate for Well {
    fn validate(&self, _version: &NgffVersion, at: &str, report: &mut Report) {
        if self.images.is_empty() {
            report.diagnostics.push(Diagnostic::error(
                format!("{at}/images"),
                "well-images-non-empty",
                "a well must list at least one field of view",
            ));
        }
        for (i, f) in self.images.iter().enumerate() {
            let ptr = format!("{at}/images/{i}/path");
            // `^[A-Za-z0-9_.-]+$`, and neither all dots nor a leading double
            // underscore. The path becomes a directory name, and `.` / `..` /
            // `__reserved` are all things a filesystem or a zarr reader treats
            // as something other than a group.
            let ok = !f.path.is_empty()
                && f.path
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
                && !f.path.chars().all(|c| c == '.')
                && !f.path.starts_with("__");
            if !ok {
                report.diagnostics.push(Diagnostic::error(
                    ptr,
                    "field-path-shape",
                    format!("field path {:?} is not a usable group name", f.path),
                ));
            } else if let Some(j) = self.images[..i].iter().position(|o| o.path == f.path) {
                report.diagnostics.push(Diagnostic::error(
                    format!("{at}/images/{i}/path"),
                    "field-paths-unique",
                    format!("field path {:?} is already used at index {j}", f.path),
                ));
            }
        }
    }
}

/// Row and column names are `^[A-Za-z0-9]+$`, and a well path is two of them
/// joined by a slash.
///
/// The restriction is not cosmetic, because the names become directory
/// components and the well path is built by concatenating them.
fn is_alphanumeric_name(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric())
}

fn check_names(entries: &[NamedEntry], at: &str, what: &str, report: &mut Report) {
    for (i, e) in entries.iter().enumerate() {
        if !is_alphanumeric_name(&e.name) {
            report.diagnostics.push(Diagnostic::error(
                format!("{at}/{i}/name"),
                "plate-name-alphanumeric",
                format!("{what} name {:?} is not alphanumeric", e.name),
            ));
        }
    }
}

fn check_unique(entries: &[NamedEntry], at: &str, rule: &'static str, report: &mut Report) {
    for i in 0..entries.len() {
        if let Some(j) = entries[..i].iter().position(|e| e.name == entries[i].name) {
            report.diagnostics.push(Diagnostic::error(
                format!("{at}/{i}/name"),
                rule,
                format!("{:?} is already used at index {j}", entries[i].name),
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const V05: NgffVersion = NgffVersion::V05;

    fn plate(doc: &str) -> Plate {
        serde_json::from_str(doc).unwrap_or_else(|e| panic!("parse: {e}"))
    }

    fn rules(r: &Report) -> Vec<&str> {
        r.diagnostics.iter().map(|d| d.rule).collect()
    }

    const GOOD: &str = r#"{"name":"p","rows":[{"name":"A"},{"name":"B"}],
        "columns":[{"name":"1"},{"name":"2"}],
        "wells":[{"path":"A/1","rowIndex":0,"columnIndex":0},
                 {"path":"B/2","rowIndex":1,"columnIndex":1}],
        "field_count":1,"acquisitions":[{"id":0,"name":"a"}]}"#;

    #[test]
    fn a_well_formed_plate_reports_nothing() {
        let r = plate(GOOD).report(&V05);
        assert!(r.diagnostics.is_empty(), "{:?}", r.diagnostics);
    }

    #[test]
    fn a_plate_round_trips() {
        let p = plate(GOOD);
        let back: Plate =
            serde_json::from_str(&serde_json::to_string(&p).expect("serialize")).expect("reparse");
        assert_eq!(p, back);
    }

    /// The path and the indices say the same thing twice, so they can disagree,
    /// and nothing but this notices. A schema sees two well-typed fields.
    #[test]
    fn a_well_path_that_contradicts_its_indices_is_reported() {
        let r = plate(
            r#"{"rows":[{"name":"A"},{"name":"B"}],"columns":[{"name":"1"}],
                "wells":[{"path":"A/1","rowIndex":1,"columnIndex":0}]}"#,
        )
        .report(&V05);
        assert!(rules(&r).contains(&"well-path-matches-indices"), "{:?}", r.diagnostics);
        assert!(!r.is_sound());
        // Still schema-valid: every field is present and of the right type.
        assert!(r.is_valid());
    }

    #[test]
    fn an_index_outside_the_grid_is_reported() {
        let r = plate(
            r#"{"rows":[{"name":"A"}],"columns":[{"name":"1"}],
                "wells":[{"path":"A/1","rowIndex":0,"columnIndex":7}]}"#,
        )
        .report(&V05);
        assert!(rules(&r).contains(&"well-column-index-in-range"), "{:?}", r.diagnostics);
    }

    #[test]
    fn duplicate_row_names_are_reported() {
        let r = plate(
            r#"{"rows":[{"name":"A"},{"name":"A"}],"columns":[{"name":"1"}],"wells":[]}"#,
        )
        .report(&V05);
        assert!(rules(&r).contains(&"plate-row-names-unique"), "{:?}", r.diagnostics);
    }

    #[test]
    fn a_plate_with_no_rows_is_refused() {
        let r = plate(r#"{"rows":[],"columns":[{"name":"1"}],"wells":[]}"#).report(&V05);
        assert!(rules(&r).contains(&"plate-rows-non-empty"));
        assert!(!r.is_valid());
    }

    #[test]
    fn a_well_lists_its_fields() {
        let w: Well = serde_json::from_str(r#"{"images":[{"path":"0","acquisition":0}]}"#)
            .expect("parse");
        assert!(w.report(&V05).diagnostics.is_empty());
        let empty: Well = serde_json::from_str(r#"{"images":[]}"#).expect("parse");
        assert!(rules(&empty.report(&V05)).contains(&"well-images-non-empty"));
    }

    #[test]
    fn duplicate_acquisition_ids_make_a_field_reference_ambiguous() {
        let r = plate(
            r#"{"rows":[{"name":"A"}],"columns":[{"name":"1"}],"wells":[],
                "acquisitions":[{"id":3},{"id":3}]}"#,
        )
        .report(&V05);
        assert!(rules(&r).contains(&"acquisition-ids-unique"), "{:?}", r.diagnostics);
    }
}
