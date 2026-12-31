// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// Quick structural probe over a directory of CZI files (dev tool).
//
// cargo run -p petunia-czi --example probe_czi -- path/to/folder
use std::collections::BTreeSet;
use std::path::PathBuf;

use petunia_czi::Czi;

fn main() {
    let dir = PathBuf::from(
        std::env::args().nth(1).expect("pass a directory of .czi files as the first argument"),
    );
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
        .filter(|n| n.ends_with(".czi"))
        .collect();
    names.sort();
    for name in names {
        let p = dir.join(&name);
        let czi = match Czi::open(&p) {
            Ok(c) => c,
            Err(e) => {
                println!("{name:16} ERR {e}");
                continue;
            }
        };
        let d = czi.directory();
        let comps: BTreeSet<i32> = d.iter().map(|e| e.compression).collect();
        let pts: BTreeSet<i32> = d.iter().map(|e| e.pixel_type).collect();
        let ms: BTreeSet<i32> = d.iter().map(|e| e.start(b'M')).collect();
        let ss: BTreeSet<i32> = d.iter().map(|e| e.start(b'S')).collect();
        // downsample set
        let dss: BTreeSet<i32> = d
            .iter()
            .map(|e| {
                let sx = e.size(b'X');
                let st = e.stored_size(b'X');
                if st > 0 && sx > st {
                    (sx as f64 / st as f64).round() as i32
                } else {
                    1
                }
            })
            .collect();
        println!(
            "{name:16} n={:<4} comp={:?} pt={:?} M={} S={} ds={:?}",
            d.len(),
            comps,
            pts,
            ms.len(),
            ss.len(),
            dss
        );
    }
}
