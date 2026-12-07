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
// Adding `.t(..)` or `.z(..)` widens the same request into a hypercube -
// there is one `read`, and the `Array` it returns is always shaped
// `[T, C, Z, Y, X]`; only the extents change.
//
// OME-TIFF carries real Z/C/T axes (e.g. a Xenium morphology Z-stack), so
// the per-plane reads below actually differ. The identical code degrades
// gracefully to a single `Plane::ZERO` slice on single-plane formats.
//
// Run:  cargo run -p petunia-ome-tiff --example ome_tiff_planes -- [path-to-ome-tiff]

use std::path::PathBuf;

use petunia_ome_tiff::{Plane, Region, Scan};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = slide_path();
    let slide = Scan::open(&path)?.to_scan();
    let main = slide.default_image().expect("default image");
    let axes = main.axes();

    println!("axes:");
    println!("  Z: size={} {:?}", axes.z.size, axes.z.readable);
    println!("  C: size={} {:?}", axes.c.size, axes.c.readable);
    println!("  T: size={} {:?}", axes.t.size, axes.t.readable);

    let plane = main.default_plane();
    println!("default plane: t={} z={}", plane.t, plane.z);

    let (w, h) = main.dimensions();
    let (rw, rh) = (w.min(64), h.min(64));
    let window = Region::bbox(0, 0, rw, rh).level(0);

    // 2-D read at the default plane, channel 0.
    let img = main.read(window.plane(plane).c(0..1).interleaved())?;
    println!("
read(default plane, c=0..1) -> {}x{} ({} ch)", img.width(), img.height(), img.channels());

    // Distinct Z planes differ when the stack has depth.
    if axes.z.size > 1 {
        let lo = main.read(window.plane(Plane::at(0, 0)).c(0..1).interleaved())?;
        let hi = main.read(window.plane(Plane::at(0, axes.z.size - 1)).c(0..1).interleaved())?;
        println!("  z=0 vs z={} differ: {}", axes.z.size - 1, lo.as_slice() != hi.as_slice());
    }

    // Distinct channels differ when there is more than one.
    if axes.c.size > 1 {
        let c0 = main.read(window.plane(plane).c(0..1).interleaved())?;
        let c1 = main.read(window.plane(plane).c(1..2).interleaved())?;
        println!("  c=0 vs c=1 differ: {}", c0.as_slice() != c1.as_slice());

        // All channels interleaved at the innermost axis (HWC composite).
        let comp = main.read(window.plane(plane).c(0..axes.c.size).interleaved())?;
        println!("  composite n_channels = {}", comp.channels());
    }

    // Hypercube read. Ranges over every axis at the same small window,
    // planar so each channel is contiguous.
    let vol = main.read(
        window
            .t(0..axes.t.size)
            .c(0..axes.c.size)
            .z(0..axes.z.size)
            .planar(),
    )?;
    let shape = vol.shape();
    println!(
        "
read(t, c, z, ..) -> Array shape [T={}, C={}, Z={}, Y={}, X={}]  channels={}",
        shape[0], shape[1], shape[2], shape[3], shape[4], vol.channels(),
    );

    // Direct voxel access. `offset` is the byte index of one sample and
    // knows the layout, so the planar stride arithmetic stays in one place.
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
