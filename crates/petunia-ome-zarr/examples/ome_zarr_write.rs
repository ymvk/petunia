// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// Write an image to OME-Zarr and `.ozx`, then re-open and verify the
// round-trip. Requires the `write` feature:
//
//   cargo run -p petunia-ome-zarr --example ome_zarr_write --features write -- [out-dir]
//
// `write_ome_zarr` emits an NGFF v0.5 directory; `write_ozx` packs the same
// content into a single ZIP archive. Both take a `MultiscaleOptions` to
// choose single-scale vs auto-downsampled pyramid output.

use std::path::PathBuf;

use petunia_ome_zarr::write::{write_ome_zarr, write_ozx, MultiscaleOptions, EncodeOptions};
use petunia_ome_zarr::{Array, ChannelStorage, Region, SampleType, Scan};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out = out_dir();
    std::fs::create_dir_all(&out)?;

    // A synthetic 64x48 RGB gradient so the round-trip is verifiable.
    let img = synth_rgb(64, 48);

    // --- OME-Zarr directory, single scale ---
    let zarr_path = out.join("example.ome.zarr");
    let _ = std::fs::remove_dir_all(&zarr_path);
    write_ome_zarr(&zarr_path, &img, &EncodeOptions::default(), &MultiscaleOptions::default())?;
    println!("wrote {}", zarr_path.display());
    verify(&zarr_path, &img)?;

    // --- .ozx archive, 3-level pyramid ---
    let ozx_path = out.join("example.ozx");
    let _ = std::fs::remove_file(&ozx_path);
    write_ozx(&ozx_path, &img, &EncodeOptions::default(), &MultiscaleOptions::pyramid(3))?;
    println!("wrote {}  (3-level pyramid)", ozx_path.display());

    let file = Scan::open(&ozx_path)?.to_scan();
    let main = file.default_image().expect("default image");
    println!("  re-opened: {} pyramid levels", main.level_count());

    Ok(())
}

/// Re-open a written OME-Zarr and confirm level-0 bytes survive the
/// HWC -> planar -> HWC round-trip.
fn verify(path: &std::path::Path, original: &Array) -> Result<(), Box<dyn std::error::Error>> {
    let file = Scan::open(path)?.to_scan();
    let main = file.default_image().expect("default image");
    let c = main.axes().c.size;
    let got = main.read(
        Region::bbox(0, 0, original.width(), original.height())
            .level(0)
            .c(0..c)
            .interleaved(),
    )?;
    assert_eq!(got.as_slice(), original.as_slice(), "round-trip mismatch");
    println!("  round-trip OK: {} bytes match", got.as_slice().len());
    Ok(())
}

fn synth_rgb(w: u32, h: u32) -> Array {
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            data.push((x % 256) as u8);
            data.push((y % 256) as u8);
            data.push(((x + y) % 256) as u8);
        }
    }
    Array::from_raw(data, [1, 1, h, w, 3], ChannelStorage::Interleaved, SampleType::U8)
        .expect("synthetic buffer matches its shape")
}

fn out_dir() -> PathBuf {
    std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
}
