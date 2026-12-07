// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Run the header and tile-framing parsers over a directory tree of JPEG XR
//! files and report a coverage census plus any failures.
//!
//! Pointed at the ITU-T T.834 conformance suite this exercises the full
//! syntax space, covering every overlap mode, tiling arrangement, colour
//! format and band combination, rather than the handful of shapes CZI emits.
//!
//! ```text
//! cargo run -p petunia-jpeg-xr --example conformance -- <dir>
//! ```

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use petunia_jpeg_xr::header::CodedImage;

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            collect(&p, out);
        } else if p.extension().is_some_and(|x| x.eq_ignore_ascii_case("jxr")) {
            out.push(p);
        }
    }
}

/// One census axis, being a label plus a tally of the values seen for it.
#[derive(Default)]
struct Census(BTreeMap<&'static str, BTreeMap<String, usize>>);

impl Census {
    fn add(&mut self, axis: &'static str, value: impl ToString) {
        *self
            .0
            .entry(axis)
            .or_default()
            .entry(value.to_string())
            .or_default() += 1;
    }
}

fn main() {
    let root = std::env::args()
        .nth(1)
        .expect("pass the conformance directory as the first argument");
    let mut files = Vec::new();
    collect(Path::new(&root), &mut files);
    files.sort();
    if files.is_empty() {
        eprintln!("no .jxr files under {root}");
        std::process::exit(2);
    }
    println!("{} files under {root}\n", files.len());

    let mut census = Census::default();
    let mut header_ok = 0usize;
    let mut tiles_ok = 0usize;
    let mut header_fail: Vec<(PathBuf, String)> = Vec::new();
    let mut tile_fail: Vec<(PathBuf, String)> = Vec::new();

    for path in &files {
        let Ok(data) = std::fs::read(path) else {
            continue;
        };
        let (ci, codestream) = match petunia_jpeg_xr::decode_headers(&data) {
            Ok(v) => v,
            Err(e) => {
                header_fail.push((path.clone(), e.to_string()));
                continue;
            }
        };
        header_ok += 1;
        record(&mut census, &ci);

        // Tile framing only applies to frequency-mode codestreams for now;
        // spatial mode is counted separately rather than as a failure.
        if ci.image.frequency_mode {
            match petunia_jpeg_xr::tile::parse_band_packets(&ci, codestream) {
                Ok(p) => {
                    tiles_ok += 1;
                    census.add("band packets", p.len());
                }
                Err(e) => tile_fail.push((path.clone(), e.to_string())),
            }
        }
    }

    for (axis, values) in &census.0 {
        let rendered: Vec<String> = values.iter().map(|(v, n)| format!("{v}×{n}")).collect();
        println!("{axis:22} {}", rendered.join("  "));
    }

    println!(
        "\nheaders   {header_ok}/{} ok, {} failed",
        files.len(),
        header_fail.len()
    );
    println!(
        "tile framing  {tiles_ok} frequency-mode ok, {} failed",
        tile_fail.len()
    );

    let show = |label: &str, v: &[(PathBuf, String)]| {
        if v.is_empty() {
            return;
        }
        println!("\n{label}:");
        // Group by message so a systematic gap reads as one line, not 200.
        let mut by_msg: BTreeMap<&str, Vec<&PathBuf>> = BTreeMap::new();
        for (p, m) in v {
            by_msg.entry(m.as_str()).or_default().push(p);
        }
        for (msg, paths) in by_msg {
            println!("  [{:3}] {msg}", paths.len());
            for p in paths.iter().take(3) {
                println!("        {}", p.display());
            }
            if paths.len() > 3 {
                println!("        ... and {} more", paths.len() - 3);
            }
        }
    };
    show("header failures", &header_fail);
    show("tile framing failures", &tile_fail);
}

fn record(census: &mut Census, ci: &CodedImage) {
    let ih = &ci.image;
    let p = &ci.primary;
    census.add(
        "mode",
        if ih.frequency_mode {
            "frequency"
        } else {
            "spatial"
        },
    );
    census.add("overlap", format!("{:?}", ih.overlap_mode));
    census.add("output_clr_fmt", format!("{:?}", ih.output_clr_fmt));
    census.add("output_bitdepth", format!("{:?}", ih.output_bitdepth));
    census.add("internal_clr_fmt", format!("{:?}", p.internal_clr_fmt));
    census.add("bands_present", format!("{:?}", p.bands_present));
    census.add("components", p.num_components);
    census.add(
        "tiling",
        format!("{}x{}", ih.num_tile_cols(), ih.num_tile_rows()),
    );
    census.add("hard_tiling", ih.hard_tiling);
    census.add("windowing", ih.windowing);
    census.add("trim_flexbits", ih.trim_flexbits);
    census.add("long_word", ih.long_word);
    census.add("scaled", p.scaled);
    census.add("alpha_plane", ih.alpha_image_plane);
    census.add("index_table", ih.index_table_present);
    census.add("spatial_xfrm", ih.spatial_xfrm_subordinate);
    census.add("shift_bits", p.shift_bits);
    census.add("dc_qp_uniform", p.dc_qp.is_some());
    census.add("lp_qp_uniform", p.lp_qp.is_some());
    census.add("hp_qp_uniform", p.hp_qp.is_some());
}
