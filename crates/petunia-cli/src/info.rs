// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! `petunia info <in>`, which prints slide dimensions, dtype, channel count,
//! axes, the pyramid level summary, and the metadata bag the reader exposes.


#[derive(clap::Args, Debug)]
pub struct InfoArgs {
    /// Input slide, either a local path or a URL with `--features remote`.
    input: String,
    /// Emit machine-readable JSON instead of the aligned text summary.
    ///
    /// The text form is for reading; this is for piping. Keys are stable and
    /// every numeric field is a JSON number, so `jq` arithmetic works without
    /// parsing strings.
    #[arg(long)]
    json: bool,
}

pub fn run(args: InfoArgs) -> Result<(), Box<dyn std::error::Error>> {
    let scan = crate::input::open_input_scan(&args.input)?;
    if args.json {
        return run_json(&args, &scan);
    }
    println!("path:        {}", args.input);

    // Image-level summary: list every addressable image with its role.
    println!("images:      {}", scan.images().len());
    for (i, desc) in scan.images().iter().map(|im| im.desc()).enumerate() {
        let name = desc.name.as_deref().unwrap_or("");
        let role = desc.role.name();
        let (w, h) = desc.base_dimensions;
        println!(
            "  [{i}] {role} {w} × {h}  dtype={} channels={} ({}, {})  levels={}  {name}",
            desc.sample_type,
            desc.axes.c.size,
            desc.photometric,
            desc.channel_storage,
            desc.level_count,
        );
        // Axes when non-trivial.
        let ax = &desc.axes;
        if !ax.z.is_absent() || !ax.c.is_absent() || !ax.t.is_absent() {
            // A pinned axis also says which index it reads.
            let axis = |e: petunia::AxisExtent| match e.readable {
                petunia::AxisRead::Pinned(at) => format!("{}/pinned at {at}", e.size),
                read => format!("{}/{}", e.size, read.name()),
            };
            println!(
                "       axes: z={}  c={}  t={}  order={}",
                axis(ax.z),
                axis(ax.c),
                axis(ax.t),
                ax.dimension_order,
            );
        }
    }

    // Default image pyramid: always print level 0 in the canonical
    // format, then add the pyramid breakdown when level_count > 1.
    let main = scan.default_image().ok_or("scan has no default image")?;
    let main_idx = main.index();
    println!("default img: {main_idx}");
    println!("levels:      {}", main.level_count());
    if let Some(li) = main.level_info(0) {
        println!(
            "level 0:     {} × {} ({} channels, {})",
            li.width, li.height, li.axes.c.size, li.sample_type.name()
        );
        println!("tile shape:  {} × {}", li.tile_width, li.tile_height);
    }
    if main.level_count() > 1 {
        println!("pyramid:");
        for i in 0..main.level_count() {
            if let Some(li) = main.level_info(i) {
                println!(
                    "  L{i}: {} × {}  tile={}×{}  (downsample {:.2}x)",
                    li.width, li.height, li.tile_width, li.tile_height, li.downsample
                );
            }
        }
    }

    let meta = scan.metadata();
    let mut entries: Vec<(String, String)> = meta
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    if !entries.is_empty() {
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        println!("metadata:");
        for (k, v) in entries {
            println!("  {k} = {v}");
        }
    }
    Ok(())
}

/// One axis as the JSON form gives it, under the keys the Python binding's
/// `Scan.images` uses.
fn axis_json(e: petunia::AxisExtent) -> serde_json::Value {
    let mut axis = serde_json::json!({ "size": e.size, "readable": e.readable.name() });
    if let petunia::AxisRead::Pinned(at) = e.readable {
        axis["pinned_at"] = at.into();
    }
    axis
}

fn run_json(
    args: &InfoArgs,
    scan: &petunia::Scan,
) -> Result<(), Box<dyn std::error::Error>> {
    use serde_json::{json, Map, Value};

    let images: Vec<Value> = scan
        .images()
        .iter()
        .enumerate()
        .map(|(i, image)| {
            let desc = image.desc();
            let (w, h) = desc.base_dimensions;
            let ax = &desc.axes;
            let levels: Vec<Value> = scan
                .image(i)
                .map(|p| {
                    (0..p.level_count())
                        .filter_map(|l| p.level_info(l))
                        .map(|li| {
                            json!({
                                "width": li.width,
                                "height": li.height,
                                "tile_width": li.tile_width,
                                "tile_height": li.tile_height,
                                "downsample": li.downsample,
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            json!({
                "index": i,
                "name": desc.name,
                "role": desc.role.name(),
                "width": w,
                "height": h,
                "sample_type": desc.sample_type.name(),
                "n_channels": ax.c.size,
                "photometric": desc.photometric.name(),
                "channel_storage": desc.channel_storage.name(),
                "axes": {
                    "z": axis_json(ax.z),
                    "c": axis_json(ax.c),
                    "t": axis_json(ax.t),
                    "dimension_order": ax.dimension_order.name(),
                },
                "level_count": desc.level_count,
                "levels": levels,
            })
        })
        .collect();

    // The metadata bag as a plain object. Its values are strings by design, so
    // they stay strings here rather than being guessed into numbers.
    let mut meta = Map::new();
    for (k, v) in scan.metadata().iter() {
        meta.insert(k.to_string(), Value::String(v.to_string()));
    }

    let out = json!({
        "path": args.input,
        "default_image": scan.default_image().map(|i| i.index()).unwrap_or(0),
        "images": images,
        "metadata": Value::Object(meta),
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}
