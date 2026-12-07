// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Decode a JPEG XR codestream all the way to samples and dump them raw, so
//! they can be diffed against a known-good decode.
//!
//! The band-packet gate in `dcband` proves the *parse* is exact but says
//! nothing about the inverse transform, the colour conversion or the output
//! scaling. This writes the reconstructed samples in interleaved raster order,
//! little-endian `u16` for a 16-bit output and plain bytes for 8-bit, next to
//! the input as `<name>.raw`, alongside a one-line summary on stdout.
//!
//! ```text
//! cargo run -p petunia-jpeg-xr --example pixels -- file.jxr [more.jxr ...]
//! ```

use petunia_jpeg_xr::reconstruct::Samples;

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    if paths.is_empty() {
        eprintln!("usage: pixels <file.jxr> [...]");
        std::process::exit(2);
    }

    let mut ok = 0usize;
    let mut failed = 0usize;

    for path in &paths {
        match run(path) {
            Ok(summary) => {
                println!("{path}: {summary}");
                ok += 1;
            }
            Err(e) => {
                println!("{path}: {e}");
                failed += 1;
            }
        }
    }
    println!("\n{ok} decoded, {failed} failed");
    if failed > 0 {
        std::process::exit(1);
    }
}

fn run(path: &str) -> Result<String, Box<dyn std::error::Error>> {
    let data = std::fs::read(path)?;
    let (ih, nc, samples) = petunia_jpeg_xr::decode(&data)?;

    let (w, h) = (ih.width, ih.height);
    let out = std::path::Path::new(path).with_extension("raw");
    let (bytes, depth, head) = match &samples {
        Samples::U8(v) => (
            v.clone(),
            8,
            v.iter().take(12).map(|s| s.to_string()).collect::<Vec<_>>(),
        ),
        Samples::U16(v) => (
            v.iter().flat_map(|s| s.to_le_bytes()).collect(),
            16,
            v.iter().take(12).map(|s| s.to_string()).collect::<Vec<_>>(),
        ),
    };
    std::fs::write(&out, &bytes)?;

    Ok(format!(
        "{w}x{h}x{nc} bd{depth} -> {} ({} bytes); first {}",
        out.display(),
        bytes.len(),
        head.join(" ")
    ))
}
