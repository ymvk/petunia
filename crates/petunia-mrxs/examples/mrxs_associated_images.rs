// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// Find and decode the role-tagged associated images (MIRAX ships label /
// macro / thumbnail). They live in the same `images()` list as the main
// pyramid, distinguished by `ImageRole`.
//
// Run:  cargo run -p petunia-mrxs --example mrxs_associated_images -- [path-to-mrxs-or-folder]

use std::path::{Path, PathBuf};

use petunia_mrxs::{ImageRole, Region, Scan};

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
        println!("no associated images in this slide");
    }
    Ok(())
}

fn slide_path() -> PathBuf {
    let arg = std::env::args().nth(1).map(PathBuf::from).expect("pass the file to open as the first argument");
    resolve(&arg, "mrxs")
}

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
