// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Decode the DC band and check that each tile's DC packet was consumed
//! exactly.
//!
//! The index table gives the start of every band packet, so a correct DC parse
//! must finish precisely at the start of the next packet in the codestream.
//! Any mistranscribed VLC table, adaptation rule or model update desyncs the
//! bit reader and shows up here as a non-zero delta, long before pixels exist
//! to compare.
//!
//! ```text
//! cargo run -p petunia-jpeg-xr --example dcband -- file.jxr [more.jxr ...]
//! ```

use std::collections::BTreeMap;

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    if paths.is_empty() {
        eprintln!("usage: dcband <file.jxr> [...]");
        std::process::exit(2);
    }

    let mut total_tiles = 0usize;
    let mut exact_tiles = 0usize;
    // Per-band exact-consumption tallies, in index-table order.
    let mut per_band = [(0usize, 0usize); 4];
    let mut files_ok = 0usize;
    let mut files_err = 0usize;

    for path in &paths {
        let Ok(data) = std::fs::read(path) else {
            eprintln!("{path}: unreadable");
            continue;
        };
        let (ci, codestream) = match petunia_jpeg_xr::decode_headers(&data) {
            Ok(v) => v,
            Err(e) => {
                println!("{path}: header error: {e}");
                files_err += 1;
                continue;
            }
        };
        if !ci.image.frequency_mode {
            continue; // spatial mode is not implemented yet
        }
        let packets = match petunia_jpeg_xr::tile::parse_band_packets(&ci, codestream) {
            Ok(p) => p,
            Err(e) => {
                println!("{path}: tile framing error: {e}");
                files_err += 1;
                continue;
            }
        };

        // A DC packet runs until whichever packet starts next in the
        // codestream; the last one runs to the end.
        let mut starts: Vec<usize> = packets.iter().map(|p| p.start).collect();
        starts.sort_unstable();
        starts.dedup();
        let expected_end = |start: usize| -> usize {
            starts
                .iter()
                .copied()
                .find(|&s| s > start)
                .unwrap_or(codestream.len())
        };

        let band = match petunia_jpeg_xr::decode::decode_dc_band(&ci, &packets, codestream) {
            Ok(b) => b,
            Err(e) => {
                println!("{path}: DC decode error: {e}");
                files_err += 1;
                continue;
            }
        };
        files_ok += 1;

        let mut band = band;
        let lp_end = match petunia_jpeg_xr::decode::parse_lp_band(
            &ci,
            &packets,
            codestream,
            &mut band.plane,
        ) {
            Ok(v) => v,
            Err(e) => {
                println!("{path}: LP parse error: {e}");
                files_err += 1;
                continue;
            }
        };

        // LP prediction consumes no bits, so a failure here cannot affect the
        // gate below — but it must still be reported. The highpass band does
        // depend on it: `CalcHPPredMode` reads predicted LP coefficients.
        match petunia_jpeg_xr::decode::finish_lp_band(&ci, &packets, &mut band.plane) {
            Ok(()) => {}
            Err(e) => println!("{path}: LP finish skipped: {e}"),
        }

        let hp_end = match petunia_jpeg_xr::decode::parse_hp_band(
            &ci,
            &packets,
            codestream,
            &mut band.plane,
        ) {
            Ok(v) => v,
            Err(e) => {
                println!("{path}: HP parse error: {e}");
                files_err += 1;
                continue;
            }
        };

        let fb_end = match petunia_jpeg_xr::decode::parse_flexbits_band(
            &ci,
            &packets,
            codestream,
            &mut band.plane,
        ) {
            Ok(v) => v,
            Err(e) => {
                println!("{path}: FLEXBITS parse error: {e}");
                files_err += 1;
                continue;
            }
        };

        petunia_jpeg_xr::decode::propagate_hp_predictions(&ci, &mut band.plane);
        if let Err(e) = petunia_jpeg_xr::decode::dequantize(&ci, &packets, &mut band.plane) {
            println!("{path}: dequantize error: {e}");
        }

        let mut deltas: BTreeMap<i64, usize> = BTreeMap::new();
        for p in &packets {
            use petunia_jpeg_xr::tile::Band;
            let (slot, end) = match p.band {
                Band::Dc => (0, band.tile_end_byte[p.tile]),
                Band::Lowpass => (1, lp_end[p.tile]),
                Band::Highpass => (2, hp_end[p.tile]),
                Band::Flexbits => (3, fb_end[p.tile]),
            };
            let Some(end) = end else { continue };
            total_tiles += 1;
            let delta = end as i64 - expected_end(p.start) as i64;
            if delta == 0 {
                exact_tiles += 1;
            }
            per_band[slot].0 += 1;
            per_band[slot].1 += usize::from(delta == 0);
            *deltas.entry(delta).or_default() += 1;
        }

        let name = std::path::Path::new(path)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.clone());
        let rendered: Vec<String> = deltas.iter().map(|(d, n)| format!("{d:+}×{n}")).collect();
        println!("{name:52} deltas {}", rendered.join("  "));

        // Sanity: the DC of the first macroblock, to confirm values look like
        // image data rather than noise.
        let dc = band.plane.dc(0, 0);
        let first: Vec<i32> = dc.iter().step_by(16).take(4).copied().collect();
        let lp: Vec<i32> = (1..5).map(|j| band.plane.get(0, 0, 0, j)).collect();
        println!("{:52} mb(0,0) DC {first:?} LP[1..5] {lp:?}", "");
    }

    let bands: Vec<String> = ["DC", "LP", "HP", "FB"]
        .iter()
        .zip(per_band)
        .map(|(name, (tot, ok))| format!("{name} {ok}/{tot}"))
        .collect();
    println!(
        "\n{exact_tiles}/{total_tiles} tiles consumed exactly ({}); \
         {files_ok} files decoded, {files_err} errored",
        bands.join(", ")
    );
}
