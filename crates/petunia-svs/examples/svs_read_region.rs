// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// Read a 2-D region and access pixel values.
//
// A read returns an `Array` - shaped `[T, C, Z, Y, X]`, laid out as the
// request asked. `.interleaved()` puts a pixel's channels contiguously,
// which is the HWC buffer a blit or a 2-D array view expects; the typed
// `as_u8()` / `as_u16()` / ... accessors give the whole buffer.
//
// Run:  cargo run -p petunia-svs --example svs_read_region -- [path-to-slide]

use std::path::PathBuf;

use petunia_svs::{Array, Region, SampleType, Scan};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = slide_path();
    let slide = Scan::open(&path)?.to_scan();
    let main = slide.default_image().expect("default image");
    let (w, h) = main.dimensions();

    // Clamp a 512x512 window to the level-0 bounds. `Region` is always in
    // slide space, so a bbox here needs no projection.
    let rw = w.min(512);
    let rh = h.min(512);

    // One read for every photometric interpretation. The region carries the
    // image's default plane and its full channel extent unless asked
    // otherwise, so brightfield RGB and a fluorescence stack differ only in
    // the shape of what comes back.
    let img = main.read(Region::bbox(0, 0, rw, rh).level(0).interleaved())?;
    println!(
        "read {}x{}  n_channels={}  dtype={}",
        img.width(),
        img.height(),
        img.channels(),
        img.sample_type().name(),
    );

    // Pixel access - `offset` is the byte index of one sample, and an
    // interleaved array holds that pixel's channels from there.
    let (cx, cy) = (img.width() / 2, img.height() / 2);
    let start = img.offset(0, 0, cy, cx, 0);
    let span = img.channels() as usize * img.sample_type().bytes();
    let center = &img.as_slice()[start..start + span];
    println!("center pixel samples = {center:?}");

    // Whole-buffer stats through the dtype-matched typed accessor.
    describe_pixels(&img);
    Ok(())
}

/// Print min / max / mean over the typed buffer, dispatching on dtype.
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
