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
// level). `Tiles::native()` walks the codec-native chunks - the shape that
// decodes with no stitching. `par_tiles` runs a closure over the same grid
// across N threads. Multi-plane sources name the plane with `.plane(..)`.
//
// Run:  cargo run -p petunia-ome-tiff --example ome_tiff_tiles -- [path-to-ome-tiff]

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use petunia_ome_tiff::{Scan, Tiles};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = slide_path();
    let slide = Scan::open(&path)?.to_scan();
    let main = slide.default_image().expect("default image");
    let plane = main.default_plane();

    let idx = main.level_count() - 1;
    let (lw, lh) = main.level_dimensions(idx).expect("coarsest level");

    // One spec drives both walks, so the serial and parallel grids cannot
    // drift apart.
    let spec = Tiles::size(256, 256).level(idx).plane(plane).interleaved();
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

    let native = main.tiles(Tiles::native().level(idx).plane(plane))?.count();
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
    std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .expect("pass the file to open as the first argument")
}
