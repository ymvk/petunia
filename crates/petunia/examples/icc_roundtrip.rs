// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// Verifies ICC preservation through SVS -> OME-Zarr conversion.
//
//     cargo run -p petunia --example icc_roundtrip \
//         --features "svs ome-zarr-write" -- slide.svs

use petunia::convert::{convert, ConvertOptions};

fn main() {
    let src = std::env::args().nth(1).expect("usage: icc_roundtrip <slide>");
    let out = std::env::temp_dir().join("petunia-icc-roundtrip.ome.zarr");
    let _ = std::fs::remove_dir_all(&out);

    let slide = petunia::open(&src).expect("open source");
    let src_icc = slide.image(0).and_then(|i| i.icc_profile()).map(<[u8]>::to_vec);
    println!("source ICC:    {:?} bytes", src_icc.as_ref().map(Vec::len));

    convert(&slide, &out, &ConvertOptions::default()).expect("convert");

    let oz = petunia::open(&out).expect("reopen converted OME-Zarr");
    let oz_icc = oz.image(0).and_then(|i| i.icc_profile()).map(<[u8]>::to_vec);
    println!("converted ICC: {:?} bytes", oz_icc.as_ref().map(Vec::len));
    println!("round-trip identical: {}", src_icc == oz_icc);

    let _ = std::fs::remove_dir_all(&out);
}
