// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// Prints the embedded ICC profile of an SVS file, if present.
//
//     cargo run -p petunia-svs --example icc -- slide.svs

use petunia_svs::Scan;

fn main() {
    let path = std::env::args().nth(1).expect("usage: icc <file.svs>");
    let slide = Scan::open(&path).expect("open svs").to_scan();
    let img = slide.image(0).expect("image 0");
    match img.icc_profile() {
        Some(p) => {
            // ICC header: bytes 0..4 = profile size (BE), 36..40 = 'acsp' magic.
            let size = u32::from_be_bytes([p[0], p[1], p[2], p[3]]);
            let magic = &p[36..40];
            println!(
                "ICC profile: {} bytes (header size field {size}), signature {:?} {}",
                p.len(),
                std::str::from_utf8(magic).unwrap_or("??"),
                if magic == b"acsp" { "= valid ICC" } else { "= NOT acsp!" },
            );
        }
        None => println!("no ICC profile"),
    }
}
