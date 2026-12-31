// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Dump the image-layer headers of a JPEG XR file or bare codestream.
//!
//! ```text
//! cargo run -p petunia-jpeg-xr --example probe_jxr -- path/to/image.jxr
//! ```

fn main() {
    let Some(path) = std::env::args().nth(1) else {
        eprintln!("usage: probe_jxr <file.jxr>");
        std::process::exit(2);
    };
    let data = std::fs::read(&path).expect("read input");
    println!("file: {} ({} bytes)", path, data.len());

    if petunia_jpeg_xr::container::is_container(&data) {
        let ifd = petunia_jpeg_xr::container::parse(&data).expect("parse container");
        println!("container: {ifd:#?}");
    } else {
        println!("container: none (bare codestream)");
    }

    let (ci, codestream) = petunia_jpeg_xr::decode_headers(&data).expect("parse headers");
    println!("codestream: {} bytes", codestream.len());

    let ih = &ci.image;
    println!("\nIMAGE_HEADER");
    println!("  size            {}x{}", ih.width, ih.height);
    println!(
        "  extended        {}x{} ({}x{} MB)",
        ih.extended_width(),
        ih.extended_height(),
        ih.mb_width,
        ih.mb_height
    );
    println!(
        "  margins         top {} left {} bottom {} right {}",
        ih.top_margin, ih.left_margin, ih.bottom_margin, ih.right_margin
    );
    println!(
        "  output          {:?} / {:?}",
        ih.output_clr_fmt, ih.output_bitdepth
    );
    println!(
        "  mode            {}",
        if ih.frequency_mode {
            "frequency"
        } else {
            "spatial"
        }
    );
    println!("  overlap         {:?}", ih.overlap_mode);
    println!(
        "  tiles           {}x{} = {} (hard_tiling {})",
        ih.num_tile_cols(),
        ih.num_tile_rows(),
        ih.num_tiles(),
        ih.hard_tiling
    );
    println!("  left_mb_index   {:?}", ih.left_mb_index_of_tile);
    println!("  top_mb_index    {:?}", ih.top_mb_index_of_tile);
    println!(
        "  flags           short_header {} long_word {} windowing {} trim_flexbits {}",
        ih.short_header, ih.long_word, ih.windowing, ih.trim_flexbits
    );
    println!(
        "                  red_blue_not_swapped {} premultiplied_alpha {} alpha_plane {}",
        ih.red_blue_not_swapped, ih.premultiplied_alpha, ih.alpha_image_plane
    );
    println!("  spatial_xfrm    {}", ih.spatial_xfrm_subordinate);

    let p = &ci.primary;
    println!("\nIMAGE_PLANE_HEADER (primary)");
    println!("  internal_clr    {:?}", p.internal_clr_fmt);
    println!("  components      {}", p.num_components);
    println!(
        "  bands_present   {:?} (NumBands {})",
        p.bands_present,
        p.bands_present.num_bands()
    );
    println!("  scaled          {}", p.scaled);
    println!("  shift_bits      {}", p.shift_bits);
    println!("  dc_qp           {:?}", p.dc_qp);
    println!("  lp_qp           {:?}", p.lp_qp);
    println!("  hp_qp           {:?}", p.hp_qp);
    if let Some(a) = &ci.alpha {
        println!("\nIMAGE_PLANE_HEADER (alpha)\n  {a:#?}");
    }

    println!("\nCODED_IMAGE");
    println!("  profile/level   {:?}", ci.profile_level);
    println!("  coded_tiles at  {}", ci.coded_tiles_start);
    println!("  index entries   {}", ci.index_offset_tile.len());
    let n = ci.index_offset_tile.len().min(12);
    println!("  first {n}         {:?}", &ci.index_offset_tile[..n]);
    let absent = ci.index_offset_tile.iter().filter(|o| o.is_none()).count();
    println!("  escape-coded    {absent} (absent packets)");
    if let Some(max) = ci.index_offset_tile.iter().flatten().max() {
        println!(
            "  max offset      {} (+ start {} = {}, codestream {})",
            max,
            ci.coded_tiles_start,
            *max as usize + ci.coded_tiles_start,
            codestream.len()
        );
    }

    println!("\nBAND PACKETS");
    match petunia_jpeg_xr::tile::parse_band_packets(&ci, codestream) {
        Ok(packets) => {
            println!(
                "  parsed          {} packets, all start codes valid",
                packets.len()
            );
            for p in packets.iter().take(4) {
                println!(
                    "  tile {:3} {:8?}  start {:8}  body bit {:9}  hdr {} b  {:?}",
                    p.tile,
                    p.band,
                    p.start,
                    p.body_start_bit,
                    p.body_start_bit - p.start * 8,
                    p.quant
                );
            }
            // A packet's payload runs to the next packet's start; the last one
            // runs to the end of the codestream. Report the spread so a bogus
            // origin for the index offsets would show up as a negative or
            // absurd length.
            let mut bounds: Vec<usize> = packets.iter().map(|p| p.start).collect();
            bounds.sort_unstable();
            let min_gap = bounds.windows(2).map(|w| w[1] - w[0]).min();
            println!(
                "  packet extent   [{}, {}] of {} bytes, min gap {:?}",
                bounds.first().unwrap(),
                bounds.last().unwrap(),
                codestream.len(),
                min_gap
            );
        }
        Err(e) => println!("  FAILED: {e}"),
    }
}
