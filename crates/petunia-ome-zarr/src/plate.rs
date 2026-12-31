// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! High-content screening (HCS) plate / well navigation.
//!
//! NGFF plates are Zarr groups whose `attributes.ome.plate` block
//! enumerates rows x columns x wells. Each well is itself a Zarr
//! group with `attributes.ome.well` listing fields-of-view (each a
//! regular multiscales image).
//!
//! A walk over every field of every well looks like this.
//!
//! ```no_run
//! use petunia_ome_zarr::Plate;
//! use petunia_core::Region;
//!
//! let plate = Plate::open("plate.ome.zarr")?;
//! println!("{} × {} plate", plate.rows().len(), plate.columns().len());
//!
//! for well_entry in plate.wells() {
//!     let well = plate.well(&well_entry.path)?;
//!     for field_idx in 0..well.field_count() {
//!         let field = well.field(field_idx)?.to_scan();
//!         let image = field.default_image().unwrap();
//!         let _img = image.read(Region::at(0, 0).size(256, 256).level(0))?;
//!     }
//! }
//! # Ok::<(), petunia_core::Error>(())
//! ```

use std::path::{Path, PathBuf};

use petunia_core::{Error, Result};

use crate::metadata::{
    self, AcquisitionInfo, PlateInfo, WellEntry, WellImage, WellInfo,
};
use crate::scan::Scan;

/// Top-level NGFF plate.
///
/// Wells and fields load on demand, so constructing a `Plate` only reads the
/// root `zarr.json` and parses the `omero.plate` block.
#[derive(Debug, Clone)]
pub struct Plate {
    root: PathBuf,
    info: PlateInfo,
}

impl Plate {
    /// Open the plate at `path`.
    ///
    /// Returns `InvalidFormat` if the path is not an NGFF plate (use
    /// [`crate::detect`] when the caller doesn't know the container kind in
    /// advance).
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let root = path.as_ref().to_path_buf();
        let info = metadata::load_plate(&root)?;
        Ok(Plate { root, info })
    }

    /// Filesystem path of the plate root.
    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn name(&self) -> Option<&str> {
        self.info.name.as_deref()
    }

    pub fn version(&self) -> Option<&str> {
        self.info.version.as_deref()
    }

    /// Row labels in declaration order (e.g. `["A", "B", "C", ...]`).
    pub fn rows(&self) -> &[String] {
        &self.info.rows
    }

    /// Column labels in declaration order (e.g. `["1", "2", ...]`).
    pub fn columns(&self) -> &[String] {
        &self.info.columns
    }

    /// Every well registered on this plate, indexed via
    /// `(row_index, column_index)` and addressed at the relative
    /// `path` (e.g. `"A/1"`).
    pub fn wells(&self) -> &[WellEntry] {
        &self.info.wells
    }

    /// Plate-wide default field count, when declared.
    ///
    /// The value is advisory, and individual wells may carry fewer or more
    /// images.
    pub fn field_count(&self) -> Option<u32> {
        self.info.field_count
    }

    /// Acquisition records (one per imaging session).
    ///
    /// NGFF plates carry zero or more acquisitions; well-image entries
    /// reference an `acquisition.id` to associate them with a specific session.
    pub fn acquisitions(&self) -> &[AcquisitionInfo] {
        &self.info.acquisitions
    }

    /// Open a single well by its relative path (e.g. `"A/1"`).
    ///
    /// Returns `InvalidFormat` if the path doesn't exist or doesn't have an
    /// `omero.well` block.
    pub fn well(&self, path: &str) -> Result<Well> {
        // Validate that the requested path is one of the registered
        // wells -- callers can otherwise pass arbitrary subpaths.
        if !self.info.wells.iter().any(|w| w.path == path) {
            return Err(Error::InvalidFormat(format!(
                "well {path:?} not registered in plate {:?}",
                self.root
            )));
        }
        Well::open(self.root.join(inside(path, "well", "plate")?))
    }

    /// Open a well by `(row, column)` *labels* rather than by indices.
    ///
    /// Looks up the row / column in the row / column tables and resolves to the
    /// matching `WellEntry`.
    pub fn well_by_label(&self, row: &str, column: &str) -> Result<Well> {
        let path = format!("{row}/{column}");
        self.well(&path)
    }
}

/// `path` as the plate's or the well's document gives it, when it names a
/// group below the `parent` it is in.
///
/// # Errors
///
/// [`Error::InvalidFormat`] for a path that leads out of the parent, which
/// is one that starts at the root of the file system or goes up through `..`.
fn inside<'a>(path: &'a str, what: &str, parent: &str) -> Result<&'a str> {
    if petunia_zarr::store::key_is_safe(path.trim_end_matches('/')) {
        Ok(path)
    } else {
        Err(Error::InvalidFormat(format!("{what} path {path:?} leaves the {parent}")))
    }
}

/// One well of an HCS plate.
///
/// Holds the parsed `omero.well` block and the filesystem path of the well
/// group; opens fields on demand.
#[derive(Debug, Clone)]
pub struct Well {
    root: PathBuf,
    info: WellInfo,
}

impl Well {
    /// Open a well group at `path` directly.
    ///
    /// Most callers go through [`Plate::well`] instead.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let root = path.as_ref().to_path_buf();
        let info = metadata::load_well(&root)?;
        Ok(Well { root, info })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn version(&self) -> Option<&str> {
        self.info.version.as_deref()
    }

    /// Number of fields-of-view (`omero.well.images` entries) in
    /// this well.
    pub fn field_count(&self) -> usize {
        self.info.images.len()
    }

    /// Field-of-view metadata in declaration order.
    pub fn fields(&self) -> &[WellImage] {
        &self.info.images
    }

    /// Open field-of-view `idx` as a regular OME-Zarr [`Scan`].
    ///
    /// `idx` is the position within `fields()`, not the `WellImage::path`
    /// value.
    pub fn field(&self, idx: usize) -> Result<Scan> {
        let entry = self.info.images.get(idx).ok_or_else(|| Error::OutOfBounds {
            axis: "field",
            index: idx as u32,
            bound: self.info.images.len() as u32,
        })?;
        Scan::open(self.root.join(inside(&entry.path, "field", "well")?))
    }

    /// Open every field-of-view in declaration order.
    pub fn fields_iter(&self) -> impl Iterator<Item = Result<Scan>> + '_ {
        (0..self.field_count()).map(move |i| self.field(i))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn put(at: &Path, ome: serde_json::Value) {
        std::fs::create_dir_all(at).unwrap();
        let doc = json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": ome}});
        std::fs::write(at.join("zarr.json"), doc.to_string()).unwrap();
    }

    /// A plate names its wells by path and a well its fields. A path that
    /// leads out of the plate is refused, whatever lies where it leads, and
    /// one inside it still opens.
    #[test]
    fn a_well_or_field_outside_the_plate_is_refused() {
        let dir = std::env::temp_dir().join(format!("petunia-plate-escape-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let well = json!({"version": "0.5", "well": {"images": [{"path": "../../../outside"}, {"path": "0"}]}});
        let outside = dir.join("outside");
        put(&outside, well.clone());
        let absolute = outside.to_string_lossy().to_string();
        let plate = dir.join("plate.ome.zarr");
        let entry = |path: &str| json!({"path": path, "rowIndex": 0, "columnIndex": 0});
        put(&plate, json!({"version": "0.5", "plate": {
            "columns": [{"name": "1"}], "rows": [{"name": "A"}],
            "wells": [entry("A/1"), entry("../outside"), entry(&absolute), entry("A/../../outside")],
        }}));
        put(&plate.join("A/1"), well);

        let opened = Plate::open(&plate).unwrap();
        let inside = opened.well("A/1");
        let leaving: Vec<_> = ["../outside", &absolute, "A/../../outside"].iter().map(|path| opened.well(path)).collect();
        let fields: Vec<_> = inside.iter().flat_map(|w| [w.field(0), w.field(1)]).collect();
        std::fs::remove_dir_all(&dir).unwrap();

        assert!(inside.is_ok(), "{:?}", inside.err());
        for refused in leaving {
            let said = refused.expect_err("a well outside the plate").to_string();
            assert!(said.contains("leaves the plate"), "{said}");
        }
        // The first field leads out. The second is inside and has no image,
        // which is another error.
        let said: Vec<String> = fields.into_iter().map(|f| f.err().expect("no field opens").to_string()).collect();
        assert!(said[0].contains("leaves the well"), "{}", said[0]);
        assert!(!said[1].contains("leaves the well"), "{}", said[1]);
    }
}
