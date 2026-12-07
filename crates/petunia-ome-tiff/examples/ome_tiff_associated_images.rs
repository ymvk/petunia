// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// Find and decode the role-tagged associated images. An OME-TIFF converted
// from a slide often carries a macro or label series alongside the main
// pyramid; they appear in the same `images()` list, distinguished by
// `ImageRole`.
//
// Run:  cargo run -p petunia-ome-tiff --example ome_tiff_associated_images -- [path-to-ome-tiff]

use std::path::PathBuf;

use petunia_ome_tiff::{ImageRole, Region, Scan};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = slide_path();
    let slide = Scan::open(&path)?.to_scan();

    let mut found = 0;
    for (idx, desc) in slide.images().iter().enumerate() {
        if desc.role() == ImageRole::Pyramid {
            continue;
        }
        found += 1;
        let pyr = slide.image(idx).expect("image");
        let img = pyr
            .read(Region::all().level(0).interleaved())?;
        println!(
            "{:?}: {}x{}  n_channels={}  dtype={}",
            desc.role(),
            img.width(),
            img.height(),
            img.channels(),
            img.sample_type().name(),
        );
    }

    if found == 0 {
        println!("no associated images in this file");
    }
    Ok(())
}

fn slide_path() -> PathBuf {
    std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .expect("pass the file to open as the first argument")
}
