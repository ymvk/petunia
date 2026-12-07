// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// Decode the JPEG-XR (compression 4) subblocks of a CZI end to end (dev tool).
//
// Every file given, or every .czi in a directory given, that carries
// compression-4 subblocks is walked, and the first few of each are decoded
// through `decode_entry`, which is the same path a region read takes. Reports
// the decoded layout and a channel-mean summary so the output is recognisable
// as image data rather than noise.
use std::collections::BTreeSet;
use std::path::PathBuf;

use petunia_czi::Czi;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(!args.is_empty(), "pass .czi files, or one directory of them, as arguments");
    let dir = PathBuf::from(&args[0]);

    let paths: Vec<PathBuf> = if args.len() == 1 && dir.is_dir() {
        let mut names: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "czi"))
            .collect();
        names.sort();
        names
    } else {
        args.iter().map(PathBuf::from).collect()
    };

    let mut files = 0usize;
    let mut decoded = 0usize;
    let mut failed = 0usize;

    for p in paths {
        let name = p.file_name().unwrap().to_string_lossy().into_owned();
        let Ok(czi) = Czi::open(&p) else { continue };
        let jxr: Vec<_> = czi
            .directory()
            .iter()
            .filter(|e| e.compression == 4)
            .collect();
        if jxr.is_empty() {
            continue;
        }
        files += 1;
        let pts: BTreeSet<i32> = jxr.iter().map(|e| e.pixel_type).collect();
        println!(
            "{name}: {} JPEG-XR subblocks, pixel types {pts:?}",
            jxr.len()
        );

        for entry in jxr.iter().take(3) {
            match czi.decode_entry(entry) {
                Ok(img) => {
                    decoded += 1;
                    let ch = img.channels() as usize;
                    let means = channel_means(img.as_slice(), ch, img.sample_type().bytes());
                    let rendered: Vec<String> = means.iter().map(|m| format!("{m:.1}")).collect();
                    println!(
                        "    {}x{} {:?} x{ch} means [{}]",
                        img.width(),
                        img.height(),
                        img.sample_type(),
                        rendered.join(", ")
                    );
                }
                Err(e) => {
                    failed += 1;
                    println!("    ERR {e}");
                }
            }
        }
    }

    println!("\n{files} files with JPEG-XR, {decoded} subblocks decoded, {failed} failed");
    if failed > 0 || decoded == 0 {
        std::process::exit(1);
    }
}

fn channel_means(data: &[u8], channels: usize, bytes: usize) -> Vec<f64> {
    let mut sums = vec![0f64; channels];
    let mut n = 0usize;
    for px in data.chunks_exact(channels * bytes) {
        for (c, sum) in sums.iter_mut().enumerate() {
            let s = &px[c * bytes..(c + 1) * bytes];
            *sum += match bytes {
                1 => f64::from(s[0]),
                2 => f64::from(u16::from_le_bytes([s[0], s[1]])),
                _ => 0.0,
            };
        }
        n += 1;
    }
    sums.iter().map(|s| s / n.max(1) as f64).collect()
}
