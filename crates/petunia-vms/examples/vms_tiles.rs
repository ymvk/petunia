// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// Iterate a level as tiles, sequentially and in parallel.
//
// `Tiles::size(w, h)` walks a grid of that size (edges trimmed to the
// level). `Tiles::native()` walks the codec-native chunks - whatever the
// level stores, which is the shape that decodes with no stitching.
// `par_tiles` runs a closure over the same grid across N threads.
//
// Run:  cargo run -p petunia-vms --example vms_tiles -- [path-to-vms-or-folder]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use petunia_vms::{Scan, Tiles};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = slide_path();
    let slide = Scan::open(&path)?.to_scan();
    let main = slide.default_image().expect("default image");

    // Coarsest level is the cheap "map" level on VMS.
    let idx = main.level_count() - 1;
    let (lw, lh) = main.level_dimensions(idx).expect("coarsest level");

    // One spec drives both walks, so the serial and parallel grids cannot
    // drift apart.
    let spec = Tiles::size(256, 256).level(idx).interleaved();
    let (cols, rows) = main.tile_plan(spec)?.tile_grid();
    println!("level {idx}: {lw}x{lh}  tile grid {cols}x{rows}");

    let mut n = 0u64;
    let mut sum = 0u64;
    for tile in main.tiles(spec)? {
        let t = tile?;
        n += 1;
        sum += t.pixels.as_slice().iter().map(|&b| b as u64).sum::<u64>();
    }
    println!("sequential: {n} tiles, byte sum = {sum}");

    let native = main.tiles(Tiles::native().level(idx))?.count();
    println!("native tiles: {native}");

    let counter = AtomicU64::new(0);
    main.par_tiles(spec.threads(4), |_t| {
        counter.fetch_add(1, Ordering::Relaxed);
        Ok(())
    })?;
    println!("par_tiles visited {} tiles", counter.load(Ordering::Relaxed));
    Ok(())
}

fn slide_path() -> PathBuf {
    let arg = std::env::args().nth(1).map(PathBuf::from).expect("pass the file to open as the first argument");
    resolve(&arg, "vms")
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
