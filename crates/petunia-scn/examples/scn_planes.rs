// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// Navigate the Z / C / T axes and read across dimensions.
//
// `Plane { t, z }` selects a 2-D slice, and `.c(..)` the channel range.
// `.interleaved()` / `.planar()` say how the channels come back; the
// `Array` is shaped `[T, C, Z, Y, X]` either way.
//
// SCN brightfield ROIs have no Z/C/T (all `Absent`) and carry their three
// colour channels interleaved. Fluorescence ROIs declare `axes.c = Full(N)`
// with `ChannelStorage::Planar`: one MONOCHROME IFD per channel, so any `c`
// range decodes exactly the channels it names.
//
// Run:  cargo run -p petunia-scn --example scn_planes -- [path-to-scn]

use std::path::PathBuf;

use petunia_scn::{Region, Scan};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = slide_path();
    let slide = Scan::open(&path)?.to_scan();
    let main = slide.default_image().expect("default image");
    let axes = main.axes();

    println!("axes:");
    println!("  Z: size={} {:?}", axes.z.size, axes.z.readable);
    println!("  C: size={} {:?}", axes.c.size, axes.c.readable);
    println!("  T: size={} {:?}", axes.t.size, axes.t.readable);
    println!(
        "storage: {:?}, photometric: {:?}",
        main.desc().channel_storage,
        main.desc().photometric,
    );

    let plane = main.default_plane();
    println!("default plane: t={} z={}", plane.t, plane.z);

    let (w, h) = main.dimensions();
    let (rw, rh) = (w.min(64), h.min(64));
    let window = Region::bbox(0, 0, rw, rh).level(0).plane(plane);

    // A single channel comes back with C == 1.
    let one = main.read(window.c(0..1).interleaved())?;
    println!("\nread(default plane, c=0..1) -> {}x{} ({} ch)", one.width(), one.height(), one.channels());

    // Every channel, HWC-interleaved: C == axes.c.size.
    let all = main.read(window.c(0..axes.c.size).interleaved())?;
    println!(
        "read(default plane, c=all)   -> {}x{} ({} ch)",
        all.width(), all.height(), all.channels(),
    );

    // The same pixels planar, channels on an outer axis.
    let vol = main.read(
        window
            .t(0..axes.t.size)
            .c(0..axes.c.size)
            .z(0..axes.z.size)
            .planar(),
    )?;
    let shape = vol.shape();
    println!(
        "\nread(t, c, z, ..) -> Array shape [T={}, C={}, Z={}, Y={}, X={}]",
        shape[0], shape[1], shape[2], shape[3], shape[4],
    );

    let byte = vol.offset(0, 0, 0, 0, 0);
    println!("voxel (0,0,0,0,0) first byte = {}", vol.as_slice()[byte]);
    Ok(())
}

fn slide_path() -> PathBuf {
    std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .expect("pass the file to open as the first argument")
}
