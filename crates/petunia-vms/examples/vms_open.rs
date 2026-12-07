// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// Open a VMS slide and print everything discoverable before reading pixels:
// the addressable images (role / dimensions / axes), each image's pyramid
// levels, and the metadata property bag.
//
// A VMS slide is anchored by a `.vms` manifest inside a folder of JPEG
// tiles; pass the `.vms` file or the containing folder.
//
// Run:  cargo run -p petunia-vms --example vms_open -- [path-to-vms-or-folder]

use std::path::{Path, PathBuf};

use petunia_vms::Scan;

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
    if let Some(o) = slide.metadata().objective_power() {
        println!("  objective power   = {o}");
    }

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
    let arg = std::env::args().nth(1).map(PathBuf::from).expect("pass the file to open as the first argument");
    resolve(&arg, "vms")
}

/// Accept either the `.vms` file directly or the folder containing it.
fn resolve(p: &Path, ext: &str) -> PathBuf {
    if p.is_file() {
        return p.to_path_buf();
    }
    std::fs::read_dir(p)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .find(|c| c.extension().and_then(|s| s.to_str()) == Some(ext))
        .unwrap_or_else(|| p.to_path_buf())
}
