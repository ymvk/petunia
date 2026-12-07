// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// Navigate an OME-Zarr HCS plate: enumerate wells, open each well's
// fields-of-view, and read a region from one. Plate roots open via
// `Plate::open` (not `Scan::open`); each field yields its own `Scan`.
//
// Run:  cargo run -p petunia-ome-zarr --example ome_zarr_plate -- [path-to-plate.ome.zarr]

use std::path::PathBuf;

use petunia_ome_zarr::{Plate, Region};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = plate_path();
    let plate = Plate::open(&path)?;
    println!("opened plate {}", path.display());
    println!(
        "  {} x {}  ({} wells, {} field(s)/well)",
        plate.rows().len(),
        plate.columns().len(),
        plate.wells().len(),
        plate.field_count().unwrap_or(0),
    );

    for entry in plate.wells() {
        let well = plate.well(&entry.path)?;
        for field_idx in 0..well.field_count() {
            let field = well.field(field_idx)?.to_scan();
            let main = field.default_image().expect("default image");
            let (w, h) = main.dimensions();
            let img = main.read(
                Region::bbox(0, 0, w.min(32), h.min(32)).level(0).c(0..1).interleaved(),
            )?;
            println!(
                "  well {} field {field_idx}: {}x{}  read {}x{} ({} ch)",
                entry.path, w, h, img.width(), img.height(), img.channels(),
            );
        }
    }
    Ok(())
}

fn plate_path() -> PathBuf {
    std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .expect("pass the file to open as the first argument")
}
