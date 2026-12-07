// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// Open an OME-TIFF and print everything discoverable before reading pixels:
// the addressable images (one per OME series, plus role-tagged associated
// images), their Z/C/T axes, pyramid levels, and the property bag.
//
// Run:  cargo run -p petunia-ome-tiff --example ome_tiff_open -- [path-to-ome-tiff]

use std::path::PathBuf;

use petunia_ome_tiff::Scan;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = slide_path();
    let slide = Scan::open(&path)?.to_scan();
    println!("opened {}", path.display());

    println!("\nproperties ({}):", slide.metadata().len());
    if let Some(v) = slide.metadata().vendor() {
        println!("  vendor            = {v}");
    }
    if let Some(m) = slide.metadata().mpp() {
        println!("  microns/pixel     = {m}");
    }

    // Each OME `<Image>` series is one addressable image; the Z/C/T axes
    // are first-class here.
    println!("\n{} addressable image(s):", slide.images().len());
    for (i, d) in slide.images().iter().enumerate() {
        println!(
            "  [{i}] {:?}  {}x{}  dtype={}  samples/plane={}  Z={} C={} T={}",
            d.role(),
            d.dimensions().0,
            d.dimensions().1,
            d.sample_type().name(),
            d.axes().c.size,
            d.axes().z.size,
            d.axes().c.size,
            d.axes().t.size,
        );
    }

    let main = slide.default_image().expect("default image");
    println!("\ndefault image pyramid ({} levels):", main.level_count());
    for i in 0..main.level_count() {
        let info = main.level_info(i).unwrap();
        println!(
            "  L{i}: {}x{}  tile {}x{}  downsample {:.2}",
            info.width, info.height, info.tile_width, info.tile_height, info.downsample,
        );
    }
    Ok(())
}

fn slide_path() -> PathBuf {
    std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .expect("pass the file to open as the first argument")
}
