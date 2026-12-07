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
        Well::open(self.root.join(path))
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
        Scan::open(self.root.join(&entry.path))
    }

    /// Open every field-of-view in declaration order.
    pub fn fields_iter(&self) -> impl Iterator<Item = Result<Scan>> + '_ {
        (0..self.field_count()).map(move |i| self.field(i))
    }
}
