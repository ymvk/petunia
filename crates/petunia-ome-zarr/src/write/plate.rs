// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Author an NGFF high-content-screening plate.
//!
//! The write counterpart of [`crate::Plate`] / [`crate::Well`]. A plate is a
//! Zarr group whose `attributes.ome.plate` enumerates rows, columns and wells;
//! each well is a group whose `attributes.ome.well` lists its fields of view;
//! and each field is an ordinary multiscales image group, giving this layout.
//!
//! ```text
//! plate.ome.zarr/
//!   zarr.json          # attributes.ome.plate
//!   A/zarr.json        # row group, structural only
//!   A/1/zarr.json      # attributes.ome.well
//!   A/1/0/zarr.json    # a field: attributes.ome.multiscales
//!   A/1/0/0, A/1/0/1   # that field's level arrays
//! ```
//!
//! # Not a [`petunia_core::Writer`]
//!
//! Every other writer converts one [`petunia_core::Scan`] into one output. A
//! plate is assembled from many scans, one per field of view, and no single
//! `Scan` expresses that without a scan-of-scans type whose only user would be
//! this function. The plate writer therefore takes an explicit [`PlateSpec`],
//! and each field goes through the same image-writing path a normal conversion
//! uses, rooted at the field's sub-path.
//!
//! # Directory output only
//!
//! A plate cannot be written to `.ozx`, and the refusal is explicit rather than
//! a surprise later. [`crate::Plate::well`] and [`crate::Well::field`] join
//! paths onto a filesystem root, and [`crate::Scan`] can only be rooted at a
//! store's root rather than at a prefix inside one, so a zipped plate would be
//! a file this crate could write and not read. Supporting one needs a
//! prefix-aware `Scan` and a plate reader over a store first.

use std::path::Path;

use petunia_core::{Error, Result, WriteOptions, WriteReport};
use serde_json::{Value, json};

use super::container::write_container_into_store;
use super::NgffWriteVersion;
use super::stream::open_fs_store;
use super::{EncodeOptions, write_group};

/// One field of view, naming the container that supplies its pixels and the
/// acquisition it belongs to.
pub struct PlateField<'a> {
    pub source: &'a petunia_core::Scan,
    /// Matches an [`Acquisition::id`] on the plate.
    ///
    /// `None` when the run has no acquisition structure, which is the common
    /// case for a single imaging session.
    pub acquisition: Option<u32>,
}

/// One well, holding its row and column *labels* and its fields in order.
pub struct PlateWell<'a> {
    /// Row label, e.g. `"A"`.
    ///
    /// Must appear in [`PlateSpec::rows`].
    pub row: String,
    /// Column label, e.g. `"1"`.
    ///
    /// Must appear in [`PlateSpec::columns`].
    pub column: String,
    pub fields: Vec<PlateField<'a>>,
}

/// One imaging session.
#[derive(Debug, Clone, Default)]
pub struct Acquisition {
    pub id: u32,
    pub name: Option<String>,
    pub maximum_field_count: Option<u32>,
    pub description: Option<String>,
}

/// The plate to author.
#[derive(Default)]
pub struct PlateSpec<'a> {
    pub name: Option<String>,
    /// Row labels in plate order.
    ///
    /// Empty means "derive from the wells", in the order they are first seen.
    pub rows: Vec<String>,
    /// Column labels in plate order.
    ///
    /// Empty means "derive from the wells".
    pub columns: Vec<String>,
    pub acquisitions: Vec<Acquisition>,
    pub wells: Vec<PlateWell<'a>>,
}

/// Write the plate described by `spec` to the directory `dst`.
///
/// `opts` and `encode` apply to every field identically. A plate whose wells
/// were chunked or compressed differently from each other would be a trap for
/// anything reading it as one dataset.
pub fn write_plate(
    dst: &Path,
    spec: &PlateSpec<'_>,
    encode: &EncodeOptions,
    opts: &WriteOptions,
) -> Result<WriteReport> {
    if spec.wells.is_empty() {
        return Err(Error::InvalidFormat("write_plate: no wells".into()));
    }
    let lower = dst.to_string_lossy().to_ascii_lowercase();
    if lower.ends_with(".ozx") {
        return Err(Error::InvalidFormat(
            "write_plate: `.ozx` cannot hold a plate - the plate reader resolves \
             wells and fields by filesystem path, so a zipped plate would be \
             unreadable; write a `.ome.zarr` directory instead"
                .into(),
        ));
    }

    let (rows, columns) = axis_labels(spec);
    let row_index = |label: &str| rows.iter().position(|r| r == label);
    let col_index = |label: &str| columns.iter().position(|c| c == label);

    let threads = opts
        .threads
        .unwrap_or_else(petunia_core::concurrency::inner_parallelism)
        .max(1);
    let store = open_fs_store(dst)?;

    let mut report = WriteReport::default();
    let mut well_entries: Vec<Value> = Vec::with_capacity(spec.wells.len());
    let mut max_fields = 0u32;
    let mut seen: Vec<String> = Vec::with_capacity(spec.wells.len());

    for well in &spec.wells {
        let (ri, ci) = match (row_index(&well.row), col_index(&well.column)) {
            (Some(r), Some(c)) => (r, c),
            _ => {
                return Err(Error::InvalidFormat(format!(
                    "write_plate: well {}/{} names a row or column the plate does \
                     not declare",
                    well.row, well.column
                )));
            }
        };
        if well.fields.is_empty() {
            return Err(Error::InvalidFormat(format!(
                "write_plate: well {}/{} has no fields",
                well.row, well.column
            )));
        }
        let well_path = format!("{}/{}", well.row, well.column);
        // Two wells at one address would silently overwrite each other's
        // fields, and the plate metadata would list the address twice.
        if seen.contains(&well_path) {
            return Err(Error::InvalidFormat(format!(
                "write_plate: well {well_path} appears twice"
            )));
        }
        seen.push(well_path.clone());
        max_fields = max_fields.max(well.fields.len() as u32);

        let mut field_entries: Vec<Value> = Vec::with_capacity(well.fields.len());
        for (fi, field) in well.fields.iter().enumerate() {
            let plans = petunia_core::plan(field.source, opts)?;
            let slots = petunia_core::slots(&plans);
            let root = format!("/{well_path}/{fi}");
            report.notes.extend(write_container_into_store(
                store.clone(),
                &root,
                field.source,
                &plans,
                &slots,
                encode,
                opts.detail,
                // HCS output stays on 0.5, unconditionally and for now. The
                // `plate` and `well` schemas are not the same in 0.6 as in 0.5 -
                // unlike `image`, where the change is confined to how axes and
                // transformations are spelled - so a "0.6 plate" is a separate
                // piece of work, not a version string. Writing 0.6 *fields*
                // inside a 0.5 plate would produce a store no version validates
                // whole.
                NgffWriteVersion::V05,
                threads,
                // A plate field is a plain image, not a mask.
                None,
            )?);
            let mut e = serde_json::Map::new();
            e.insert("path".to_string(), json!(fi.to_string()));
            if let Some(a) = field.acquisition {
                e.insert("acquisition".to_string(), json!(a));
            }
            field_entries.push(Value::Object(e));
        }

        // The well group, listing its fields.
        let mut well_block = serde_json::Map::new();
        well_block.insert("version".to_string(), json!("0.5"));
        well_block.insert("images".to_string(), json!(field_entries));
        let mut ome = serde_json::Map::new();
        ome.insert("version".to_string(), json!("0.5"));
        ome.insert("well".to_string(), Value::Object(well_block));
        let mut attrs = serde_json::Map::new();
        attrs.insert("ome".to_string(), Value::Object(ome));
        write_group(store.clone(), &format!("/{well_path}"), attrs)?;

        well_entries.push(json!({
            "path": well_path,
            "rowIndex": ri as u64,
            "columnIndex": ci as u64,
        }));
    }

    // Row groups. The plate reader never opens these - it goes straight from
    // the plate root to `<row>/<column>` - but a Zarr hierarchy with a hole in
    // the middle is one a strict consumer may reject, and the node costs a few
    // bytes.
    for row in &rows {
        write_group(store.clone(), &format!("/{row}"), serde_json::Map::new())?;
    }

    let mut plate = serde_json::Map::new();
    plate.insert("version".to_string(), json!("0.5"));
    if let Some(name) = &spec.name {
        plate.insert("name".to_string(), json!(name));
    }
    plate.insert(
        "rows".to_string(),
        json!(rows.iter().map(|r| json!({"name": r})).collect::<Vec<_>>()),
    );
    plate.insert(
        "columns".to_string(),
        json!(
            columns
                .iter()
                .map(|c| json!({"name": c}))
                .collect::<Vec<_>>()
        ),
    );
    plate.insert("wells".to_string(), json!(well_entries));
    // Advisory per the spec, and derived rather than asked for: it is the
    // largest field count actually written, so it cannot disagree with the
    // wells below it.
    plate.insert("field_count".to_string(), json!(max_fields));
    if !spec.acquisitions.is_empty() {
        let acqs: Vec<Value> = spec
            .acquisitions
            .iter()
            .map(|a| {
                let mut m = serde_json::Map::new();
                m.insert("id".to_string(), json!(a.id));
                if let Some(n) = &a.name {
                    m.insert("name".to_string(), json!(n));
                }
                if let Some(n) = a.maximum_field_count {
                    m.insert("maximumfieldcount".to_string(), json!(n));
                }
                if let Some(d) = &a.description {
                    m.insert("description".to_string(), json!(d));
                }
                Value::Object(m)
            })
            .collect();
        plate.insert("acquisitions".to_string(), json!(acqs));
    }

    let mut ome = serde_json::Map::new();
    ome.insert("version".to_string(), json!("0.5"));
    ome.insert("plate".to_string(), Value::Object(plate));
    let mut attrs = serde_json::Map::new();
    attrs.insert("ome".to_string(), Value::Object(ome));
    write_group(store, "/", attrs)?;
    Ok(report)
}

/// Row and column labels, taken from the spec or derived from the wells.
///
/// Deriving is the ergonomic default, since a caller listing eight wells should
/// not also have to list the rows those wells are in. An explicit list is
/// honoured because plate geometry is a physical fact. A 96-well plate with
/// three wells imaged is still a 96-well plate, and its row and column tables
/// should say so.
fn axis_labels(spec: &PlateSpec<'_>) -> (Vec<String>, Vec<String>) {
    let mut rows = spec.rows.clone();
    let mut columns = spec.columns.clone();
    if rows.is_empty() {
        for w in &spec.wells {
            if !rows.contains(&w.row) {
                rows.push(w.row.clone());
            }
        }
    }
    if columns.is_empty() {
        for w in &spec.wells {
            if !columns.contains(&w.column) {
                columns.push(w.column.clone());
            }
        }
    }
    (rows, columns)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// These tests exercise the plate *layout* logic, which never reads a
    /// pixel, so the field source is a scan carrying no images at all.
    fn empty_scan() -> &'static petunia_core::Scan {
        static EMPTY: std::sync::OnceLock<petunia_core::Scan> = std::sync::OnceLock::new();
        EMPTY.get_or_init(|| {
            petunia_core::Scan::from_parts(Vec::new(), petunia_core::Metadata::default(), 0)
        })
    }

    fn spec_with(
        rows: Vec<&str>,
        cols: Vec<&str>,
        wells: &'static [(&str, &str)],
    ) -> PlateSpec<'static> {
        PlateSpec {
            rows: rows.into_iter().map(str::to_string).collect(),
            columns: cols.into_iter().map(str::to_string).collect(),
            wells: wells
                .iter()
                .map(|(r, c)| PlateWell {
                    row: r.to_string(),
                    column: c.to_string(),
                    fields: vec![PlateField {
                        source: empty_scan(),
                        acquisition: None,
                    }],
                })
                .collect(),
            ..Default::default()
        }
    }

    #[test]
    fn axis_labels_are_derived_from_the_wells_when_absent() {
        let spec = spec_with(vec![], vec![], &[("B", "3"), ("A", "1"), ("B", "1")]);
        let (rows, cols) = axis_labels(&spec);
        assert_eq!(rows, vec!["B", "A"], "first-seen order, not sorted");
        assert_eq!(cols, vec!["3", "1"]);
    }

    /// An explicit geometry survives, so a 96-well plate with three wells
    /// imaged is still a 96-well plate.
    #[test]
    fn an_explicit_geometry_is_honoured() {
        let spec = spec_with(vec!["A", "B", "C"], vec!["1", "2"], &[("B", "2")]);
        let (rows, cols) = axis_labels(&spec);
        assert_eq!(rows, vec!["A", "B", "C"]);
        assert_eq!(cols, vec!["1", "2"]);
    }

    #[test]
    fn an_ozx_destination_is_refused_with_a_reason() {
        let spec = spec_with(vec![], vec![], &[("A", "1")]);
        let err = write_plate(
            Path::new("/nonexistent/plate.ozx"),
            &spec,
            &EncodeOptions::default(),
            &WriteOptions::default(),
        )
        .expect_err("ozx plates are not readable");
        assert!(format!("{err:?}").contains("ozx"), "{err:?}");
    }

    #[test]
    fn an_empty_plate_is_an_error_not_an_empty_file() {
        let err = write_plate(
            Path::new("/nonexistent/plate.ome.zarr"),
            &PlateSpec::default(),
            &EncodeOptions::default(),
            &WriteOptions::default(),
        )
        .expect_err("a plate with no wells is not a plate");
        assert!(format!("{err:?}").contains("no wells"), "{err:?}");
    }
}
