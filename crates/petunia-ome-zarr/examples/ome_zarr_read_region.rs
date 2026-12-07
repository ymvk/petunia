// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// Read a 2-D region and access pixel values.
//
// A read returns an `Array` - shaped `[T, C, Z, Y, X]`. OME-Zarr reads
// happen at the image's default plane; one channel comes back with C == 1,
// and a channel *range* under `.interleaved()` is the HWC composite.
//
// Run:  cargo run -p petunia-ome-zarr --example ome_zarr_read_region -- [path-to-ome-zarr]

use std::path::PathBuf;

use petunia_ome_zarr::{Array, Region, SampleType, Scan};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = slide_path();
    let slide = Scan::open(&path)?.to_scan();
    let main = slide.default_image().expect("default image");
    let (w, h) = main.dimensions();

    let rw = w.min(512);
    let rh = h.min(512);

    // Single channel at the default plane (C == 1).
    let img = main.read(Region::bbox(0, 0, rw, rh).level(0).c(0..1).interleaved())?;
    println!(
        "read(c=0..1) -> {}x{}  n_channels={}  dtype={}",
        img.width(),
        img.height(),
        img.channels(),
        img.sample_type().name(),
    );
    let (cx, cy) = (img.width() / 2, img.height() / 2);
    let start = img.offset(0, 0, cy, cx, 0);
    let span = img.channels() as usize * img.sample_type().bytes();
    println!("center pixel samples = {:?}", &img.as_slice()[start..start + span]);
    describe_pixels(&img);

    // Multi-channel composite (all channels interleaved into HWC).
    let c = main.axes().c.size;
    if c > 1 {
        let comp = main.read(Region::bbox(0, 0, rw, rh).level(0).c(0..c).interleaved())?;
        println!("\nread(c=0..{c}) -> HWC composite, n_channels={}", comp.channels());
    }
    Ok(())
}

fn describe_pixels(img: &Array) {
    macro_rules! stats {
        ($buf:expr) => {{
            let b = $buf;
            let lo = b.iter().copied().fold(f64::INFINITY, |a, v| a.min(v as f64));
            let hi = b.iter().copied().fold(f64::NEG_INFINITY, |a, v| a.max(v as f64));
            let sum: f64 = b.iter().map(|&v| v as f64).sum();
            println!(
                "  {} samples  min={lo}  max={hi}  mean={:.2}",
                b.len(),
                sum / b.len() as f64,
            );
        }};
    }
    match img.sample_type() {
        SampleType::U8 => stats!(img.as_u8().unwrap()),
        SampleType::U16 => stats!(img.as_u16().unwrap()),
        SampleType::U32 => stats!(img.as_u32().unwrap()),
        SampleType::I8 => stats!(img.as_i8().unwrap()),
        SampleType::I16 => stats!(img.as_i16().unwrap()),
        SampleType::I32 => stats!(img.as_i32().unwrap()),
        SampleType::F32 => stats!(img.as_f32().unwrap()),
        SampleType::F64 => stats!(img.as_f64().unwrap()),
    }
}

fn slide_path() -> PathBuf {
    std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .expect("pass the file to open as the first argument")
}
