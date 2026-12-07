// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// Find and decode the role-tagged associated images (label / macro /
// thumbnail). They live in the same `images()` list as the main pyramid,
// distinguished by `ImageRole`, and decode through the same read path.
//
// Run:  cargo run -p petunia-svs --example svs_associated_images -- [path-to-slide]

use std::path::PathBuf;

use petunia_svs::{ImageRole, Region, Scan};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = slide_path();
    let slide = Scan::open(&path)?.to_scan();

    let mut found = 0;
    for (idx, desc) in slide.images().iter().enumerate() {
        // Skip the main resolution pyramid(s); keep the associated roles.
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
        println!("no associated images in this slide");
    }
    Ok(())
}

fn slide_path() -> PathBuf {
    std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .expect("pass the file to open as the first argument")
}
