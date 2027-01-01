// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Plates and wells, as high-content screens lay their images out.

use std::path::Path;

use petunia_core::{Error, Result};
use serde_json::Value;

use super::read_root_attrs;

/// HCS plate metadata mirroring the NGFF `omero.plate` block.
///
/// A plate groups a 2-D array of *wells* (organised in `rows` x
/// `columns`) where each well group contains one or more *fields-
/// of-view* (each a regular multiscales image). The `wells` list
/// indexes into the row / column tables via `row_index` /
/// `column_index`; the `path` is the relative directory inside the
/// store, e.g. `"A/1"`.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct PlateInfo {
    pub name: Option<String>,
    pub version: Option<String>,
    pub rows: Vec<String>,
    pub columns: Vec<String>,
    pub wells: Vec<WellEntry>,
    pub field_count: Option<u32>,
    pub acquisitions: Vec<AcquisitionInfo>,
}

#[derive(Debug, Clone)]
pub struct WellEntry {
    /// Path inside the store, e.g. `"A/1"`.
    pub path: String,
    pub row_index: u32,
    pub column_index: u32,
}

#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct AcquisitionInfo {
    pub id: u32,
    pub name: Option<String>,
    pub maximum_field_count: Option<u32>,
    pub description: Option<String>,
}

/// HCS well metadata mirroring the NGFF `omero.well` block.
///
/// Each entry in `images` points at a field-of-view subgroup (a regular
/// multiscales image) by relative path.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct WellInfo {
    pub version: Option<String>,
    pub images: Vec<WellImage>,
}

#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct WellImage {
    /// Relative path inside the well group, typically `"0"`,
    /// `"1"`, etc.
    pub path: String,
    /// Acquisition ID this field belongs to (matches
    /// `PlateInfo::acquisitions[*].id`).
    ///
    /// `None` when the writer didn't pin one.
    pub acquisition: Option<u32>,
}

/// Load the `omero.plate` block from a plate root.
///
/// Returns `InvalidFormat` if the path doesn't have plate metadata.
pub fn load_plate(root: &Path) -> Result<PlateInfo> {
    let v = read_root_attrs(root)?;
    // v0.5: attributes.ome.plate. v0.4: top-level plate.
    let plate = v
        .get("attributes")
        .and_then(|a| a.get("ome"))
        .and_then(|o| o.get("plate"))
        .or_else(|| v.get("plate"))
        .ok_or_else(|| Error::InvalidFormat(format!("no ome.plate at {root:?}")))?;
    Ok(parse_plate(plate))
}

/// Load the `omero.well` block from a well group root.
pub fn load_well(root: &Path) -> Result<WellInfo> {
    let v = read_root_attrs(root)?;
    let well = v
        .get("attributes")
        .and_then(|a| a.get("ome"))
        .and_then(|o| o.get("well"))
        .or_else(|| v.get("well"))
        .ok_or_else(|| Error::InvalidFormat(format!("no ome.well at {root:?}")))?;
    Ok(parse_well(well))
}

fn parse_plate(v: &Value) -> PlateInfo {
    let name = v
        .get("name")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    let version = v
        .get("version")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    let rows = v
        .get("rows")
        .and_then(|x| x.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|r| r.get("name").and_then(|n| n.as_str()).map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let columns = v
        .get("columns")
        .and_then(|x| x.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|c| c.get("name").and_then(|n| n.as_str()).map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let wells = v
        .get("wells")
        .and_then(|x| x.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|w| {
                    let path = w.get("path")?.as_str()?.to_string();
                    let row_index = w.get("rowIndex")?.as_u64()? as u32;
                    let column_index = w.get("columnIndex")?.as_u64()? as u32;
                    Some(WellEntry {
                        path,
                        row_index,
                        column_index,
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let field_count = v
        .get("field_count")
        .and_then(|x| x.as_u64())
        .map(|n| n as u32);
    let acquisitions = v
        .get("acquisitions")
        .and_then(|x| x.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|a| {
                    let id = a.get("id")?.as_u64()? as u32;
                    Some(AcquisitionInfo {
                        id,
                        name: a.get("name").and_then(|n| n.as_str()).map(|s| s.to_string()),
                        maximum_field_count: a
                            .get("maximumfieldcount")
                            .or_else(|| a.get("maximumFieldCount"))
                            .and_then(|n| n.as_u64())
                            .map(|n| n as u32),
                        description: a
                            .get("description")
                            .and_then(|n| n.as_str())
                            .map(|s| s.to_string()),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    PlateInfo {
        name,
        version,
        rows,
        columns,
        wells,
        field_count,
        acquisitions,
    }
}

fn parse_well(v: &Value) -> WellInfo {
    let version = v
        .get("version")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    let images = v
        .get("images")
        .and_then(|x| x.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|img| {
                    let path = img.get("path")?.as_str()?.to_string();
                    let acquisition = img
                        .get("acquisition")
                        .and_then(|a| a.as_u64())
                        .map(|n| n as u32);
                    Some(WellImage { path, acquisition })
                })
                .collect()
        })
        .unwrap_or_default();
    WellInfo { version, images }
}
