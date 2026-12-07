// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// Demonstrates ICC profile access (#1) and opt-in sRGB conversion (#2).
//
//     cargo run -p petunia --example icc_srgb --features icc -- \
//         slide.svs

use petunia::{open, Region, SrgbTransform};

fn main() {
    let path = std::env::args().nth(1).expect("usage: icc_srgb <slide>");
    let slide = open(&path).expect("open slide");
    let img = slide.default_image().expect("main image");

    // #1 - the embedded profile.
    match img.icc_profile() {
        Some(p) => println!("embedded ICC profile: {} bytes", p.len()),
        None => println!("no embedded ICC profile"),
    }

    // #2 - build the opt-in transform and apply it to a tile in place.
    let cm = SrgbTransform::for_image(img);
    println!("sRGB transform built: {}", cm.is_some());

    let mut tile = img
        .read(Region::bbox(0, 0, 4, 4).level(0).interleaved())
        .expect("read tile");
    let before = tile.as_slice().to_vec();

    if let Some(cm) = &cm {
        // `apply_rgb8` takes the interleaved bytes directly, so the tile is
        // colour-managed in place with no intermediate copy.
        let channels = tile.channels();
        let applied = cm.apply_rgb8(tile.as_mut_slice(), channels);
        let changed = tile.as_slice() != before;
        println!("applied: {applied}, pixels changed: {changed}");
        let n = 6.min(before.len());
        println!("first pixels  device: {:?}", &before[..n]);
        println!("first pixels  sRGB:   {:?}", &tile.as_slice()[..n]);
    }
}
