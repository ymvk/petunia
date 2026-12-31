// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! `petunia thumbnail` and `petunia extract`, which write part of a slide to
//! one image file.
//!
//! The output's extension picks the format. A `.png`, `.jpg` or plain `.tif`
//! holds a picture, and an `.ome.tif`, `.ome.zarr`, `.ozx` or `.zarr` keeps
//! every channel, plane and sample type. Either way the file records the pixel
//! size at its own scale, and the channel names and colours of the channels it
//! holds.
//!
//! `thumbnail` wants "the whole slide, small", which
//! [`petunia::ops::thumbnail_of`] answers by preferring a stored thumbnail and
//! falling back to a resampled coarse level. `extract` wants a
//! specific rectangle at a specific level, which is a plain region read.

use std::path::{Path, PathBuf};

use petunia::convert::writer_for;
use petunia::image_out::{ImageFormat, ImageWriter};
use petunia::{metadata, Image, InMemoryImage, Metadata, Photometric, Region as ReadRegion, Scan, Writer};

#[derive(clap::Args, Debug)]
pub struct ThumbnailArgs {
    /// Input slide, either a local path or a URL with `--features remote`.
    input: String,
    /// Output file, in the format its extension names, one of `.png`, `.jpg`,
    /// `.tif`, `.ome.tif`, `.ome.zarr`, `.ozx` or `.zarr`.
    output: PathBuf,
    /// Longest edge of the result, in pixels.
    ///
    /// The aspect ratio is preserved, so the other edge comes out smaller.
    #[arg(long, default_value_t = 1024)]
    max_edge: u32,
    /// JPEG quality, 1 to 100, for a `.jpg` output.
    #[arg(long, default_value_t = 90, value_parser = clap::value_parser!(u8).range(1..=100))]
    quality: u8,
}

pub fn run_thumbnail(args: ThumbnailArgs) -> Result<(), Box<dyn std::error::Error>> {
    let scan = crate::input::open_input_scan(&args.input)?;
    let thumb = petunia::ops::thumbnail_of(&scan, args.max_edge)?;
    let image = scan.image(thumb.image).ok_or("the thumbnail's image is gone")?;
    crate::report::status(&format!(
        "Thumbnail {} x {} -> {}",
        thumb.pixels.width(),
        thumb.pixels.height(),
        args.output.display()
    ));
    let c = thumb.pixels.channels();
    let out = InMemoryImage {
        // A stored thumbnail has no scale relative to the slide, so it
        // records none.
        metadata: carried(scan.metadata(), thumb.downsample, false),
        channels: image.channel_info().iter().take(c as usize).cloned().collect(),
        photometric: Some(image.desc().photometric),
        icc_profile: image.icc_profile().map(<[u8]>::to_vec),
        name: image.desc().name.clone(),
        ..InMemoryImage::new(thumb.pixels)
    };
    write(out, &args.output, args.quality)
}

#[derive(clap::Args, Debug)]
pub struct ExtractArgs {
    /// Input slide, either a local path or a URL with `--features remote`.
    input: String,
    /// Output file, in the format its extension names, one of `.png`, `.jpg`,
    /// `.tif`, `.ome.tif`, `.ome.zarr`, `.ozx` or `.zarr`.
    output: PathBuf,
    /// Region as `X,Y,WIDTH,HEIGHT`, in the chosen level's own pixel
    /// coordinates rather than level-0 coordinates.
    ///
    /// Defaults to the whole level.
    #[arg(long, value_parser = parse_region)]
    region: Option<Region>,
    /// Pyramid level to read from.
    ///
    /// `0` is full resolution.
    #[arg(long, default_value_t = 0)]
    level: usize,
    /// Which image inside the container, as `petunia info` lists them. The
    /// default is the main pyramid, and a label, macro or extra series can be
    /// named instead.
    #[arg(long)]
    image: Option<usize>,
    /// Channels, as one index or a half-open range `START..END`, in the form
    /// `--z` and `--t` take.
    ///
    /// Defaults to every channel, which for a brightfield slide is RGB.
    #[arg(long, value_parser = parse_index_or_range)]
    channels: Option<(u32, u32)>,
    /// Focal plane, as one index or a half-open range `START..END`. A range
    /// needs a TIFF, OME-TIFF or Zarr output.
    #[arg(long, value_parser = parse_index_or_range, default_value = "0")]
    z: (u32, u32),
    /// Timepoint, as one index or a half-open range `START..END`. A range
    /// needs a TIFF, OME-TIFF or Zarr output.
    #[arg(long, value_parser = parse_index_or_range, default_value = "0")]
    t: (u32, u32),
    /// JPEG quality, 1 to 100, for a `.jpg` output.
    #[arg(long, default_value_t = 90, value_parser = clap::value_parser!(u8).range(1..=100))]
    quality: u8,
}

#[derive(Debug, Clone, Copy)]
pub struct Region {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

fn parse_region(s: &str) -> Result<Region, String> {
    let parts: Vec<&str> = s.split(',').map(str::trim).collect();
    if parts.len() != 4 {
        return Err(format!(
            "expected X,Y,WIDTH,HEIGHT (four comma-separated integers), got {s:?}"
        ));
    }
    let n = |i: usize, name: &str| -> Result<u32, String> {
        parts[i]
            .parse()
            .map_err(|_| format!("{name} {:?} is not a non-negative integer", parts[i]))
    };
    let region = Region {
        x: n(0, "x")?,
        y: n(1, "y")?,
        width: n(2, "width")?,
        height: n(3, "height")?,
    };
    if region.width == 0 || region.height == 0 {
        return Err("width and height must be > 0".into());
    }
    Ok(region)
}

fn parse_range(s: &str) -> Result<(u32, u32), String> {
    let (a, b) = s
        .split_once("..")
        .ok_or_else(|| format!("expected START..END, got {s:?}"))?;
    let start: u32 = a
        .trim()
        .parse()
        .map_err(|_| format!("range start {a:?} is not an integer"))?;
    let end: u32 = b
        .trim()
        .parse()
        .map_err(|_| format!("range end {b:?} is not an integer"))?;
    if end <= start {
        return Err(format!("range {s:?} is empty"));
    }
    Ok((start, end))
}

/// `N` as the one-index range `N..N+1`, or `START..END`.
///
/// The largest 32-bit number is refused as an index, because no end can follow
/// it in a half-open range.
fn parse_index_or_range(s: &str) -> Result<(u32, u32), String> {
    if s.contains("..") {
        return parse_range(s);
    }
    let n: u32 = s.trim().parse().map_err(|_| format!("{s:?} is neither an index nor START..END"))?;
    let end = n.checked_add(1).ok_or_else(|| format!("index {n} is too large; the largest is {}", u32::MAX - 1))?;
    Ok((n, end))
}

pub fn run_extract(args: ExtractArgs) -> Result<(), Box<dyn std::error::Error>> {
    let scan = crate::input::open_input_scan(&args.input)?;
    let image_idx = args
        .image
        .or_else(|| scan.default_image().map(|i| i.index()))
        .unwrap_or(0);
    let image = scan
        .image(image_idx)
        .ok_or_else(|| format!("image {image_idx} is out of range"))?;
    let info = image
        .level_info(args.level)
        .ok_or_else(|| format!("level {} is out of range", args.level))?;

    let region = args.region.unwrap_or(Region {
        x: 0,
        y: 0,
        width: info.width,
        height: info.height,
    });
    // Clamp rather than error: asking for a 2048-wide tile at the right edge of
    // a level is normal, and returning the 900 pixels that exist is more useful
    // than refusing.
    let x1 = region.x.saturating_add(region.width).min(info.width);
    let y1 = region.y.saturating_add(region.height).min(info.height);
    if region.x >= info.width || region.y >= info.height {
        return Err(format!(
            "region origin ({}, {}) is outside level {} ({} x {})",
            region.x, region.y, args.level, info.width, info.height
        )
        .into());
    }

    let channels = args.channels.unwrap_or((0, info.axes.c.size));
    // `--region` is documented in the chosen level's own coordinates, and
    // `Region` is slide-space: `slide_rect` is the one place that crossing
    // happens, and `.level()` pins the read so the round trip is exact.
    let rect = petunia::LevelRect::new(region.x, region.y, x1, y1);
    let slide = image
        .slide_rect(args.level, rect)
        .ok_or_else(|| format!("level {} is out of range", args.level))?;
    let pixels = image.read(
        ReadRegion::rect(slide)
            .level(args.level)
            .t(args.t.0..args.t.1)
            .z(args.z.0..args.z.1)
            .c(channels.0..channels.1)
            .interleaved(),
    )?;

    crate::report::status(&format!(
        "Extract level {} [{}..{}, {}..{}] c={}..{} t={}..{} z={}..{} -> {} ({} x {}, {}, {} ch)",
        args.level,
        region.x,
        x1,
        region.y,
        y1,
        channels.0,
        channels.1,
        args.t.0,
        args.t.1,
        args.z.0,
        args.z.1,
        args.output.display(),
        pixels.width(),
        pixels.height(),
        pixels.sample_type().name(),
        pixels.channels(),
    ));
    let (bw, bh) = image.dimensions();
    let downsample = (f64::from(bw) / f64::from(info.width), f64::from(bh) / f64::from(info.height));
    let n = channels.1 - channels.0;
    let out = InMemoryImage {
        metadata: carried(scan.metadata(), Some(downsample), args.z.1 - args.z.0 > 1),
        channels: image.channel_info().iter().skip(channels.0 as usize).take(n as usize).cloned().collect(),
        photometric: Some(photometric(image, channels)),
        icc_profile: image.icc_profile().map(<[u8]>::to_vec),
        name: image.desc().name.clone(),
        ..InMemoryImage::new(pixels)
    };
    write(out, &args.output, args.quality)
}

/// How a channel range of `image` displays. Every channel keeps the image's
/// own way, one channel is grey, and any other cut is independent channels,
/// since two channels of an RGB image are no longer a colour.
fn photometric(image: &Image, (c0, c1): (u32, u32)) -> Photometric {
    if (c0, c1) == (0, image.desc().axes.c.size) {
        image.desc().photometric
    } else if c1 - c0 == 1 {
        Photometric::Grayscale
    } else {
        Photometric::Multichannel
    }
}

/// What an output cut from `source` carries. That is the pixel size at the
/// output's scale, given how many level-0 pixels one output pixel spans (none
/// for an image with no known scale), the focal spacing when the output holds
/// more than one plane, and the objective power.
fn carried(source: &Metadata, downsample: Option<(f64, f64)>, planes: bool) -> Metadata {
    let mut out = Metadata::new();
    if let (Some((dx, dy)), Some(x), Some(y)) = (downsample, source.mpp_x(), source.mpp_y()) {
        out.insert(metadata::MPP_X, (x * dx).to_string());
        out.insert(metadata::MPP_Y, (y * dy).to_string());
    }
    if let Some(z) = source.mpp_z().filter(|_| planes) {
        out.insert(metadata::MPP_Z, z.to_string());
    }
    if let Some(power) = source.objective_power() {
        out.insert(metadata::OBJECTIVE_POWER, power.to_string());
    }
    out
}

/// Write `image` in the format `path`'s extension names, at `quality` for a
/// JPEG, and report what the format could not keep.
fn write(image: InMemoryImage, path: &Path, quality: u8) -> Result<(), Box<dyn std::error::Error>> {
    let writer: Box<dyn Writer> = match ImageFormat::for_path(path) {
        Some(ImageFormat::Jpeg { .. }) => Box::new(ImageWriter::new(ImageFormat::Jpeg { quality })),
        _ => writer_for(path).ok_or_else(|| {
            format!(
                "cannot tell the format of {} from its name; use .png, .jpg, .tif, .ome.tif, \
                 .ome.zarr, .ozx or .zarr",
                path.display()
            )
        })?,
    };
    let report = writer.write(&Scan::from_memory(image), path, &petunia::WriteOptions::default())?;
    crate::report::notes(&report.notes);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_parses_and_rejects_junk() {
        let r = parse_region("10,20,300,400").expect("valid");
        assert_eq!((r.x, r.y, r.width, r.height), (10, 20, 300, 400));
        assert!(parse_region("10,20,300").is_err(), "too few fields");
        assert!(parse_region("10,20,0,400").is_err(), "zero width");
        assert!(parse_region("a,b,c,d").is_err(), "non-numeric");
        assert!(parse_region("-1,0,10,10").is_err(), "negative");
    }

    #[test]
    fn ranges_parse_and_reject_empty_ones() {
        assert_eq!(parse_range("0..3").expect("valid"), (0, 3));
        assert_eq!(parse_range(" 1 .. 2 ").expect("spaces"), (1, 2));
        assert!(parse_range("3..3").is_err(), "empty range");
        assert!(parse_range("3..1").is_err(), "inverted range");
        assert!(parse_range("0-3").is_err(), "wrong separator");
    }

    #[test]
    fn an_index_is_a_one_index_range() {
        assert_eq!(parse_index_or_range("4").expect("index"), (4, 5));
        assert_eq!(parse_index_or_range("2..6").expect("range"), (2, 6));
        assert!(parse_index_or_range("x").is_err());
    }

    /// The largest index has no end to put after it in a half-open range, so
    /// it is reported as an error.
    #[test]
    fn the_largest_index_is_refused_and_the_one_below_it_is_a_range() {
        assert_eq!(parse_index_or_range("4294967294").expect("index"), (u32::MAX - 1, u32::MAX));
        let refused = parse_index_or_range("4294967295").expect_err("no range holds this index");
        assert!(refused.contains("4294967295"), "{refused}");
        assert_eq!(parse_index_or_range("4294967294..4294967295").expect("range"), (u32::MAX - 1, u32::MAX));
        assert!(parse_index_or_range("4294967296").is_err());
    }

    #[test]
    fn the_pixel_size_follows_the_scale_and_a_baked_image_records_none() {
        let mut slide = Metadata::new();
        slide.insert(metadata::MPP_X, "0.25");
        slide.insert(metadata::MPP_Y, "0.5");
        slide.insert(metadata::MPP_Z, "2");
        let at4 = carried(&slide, Some((4.0, 4.0)), false);
        assert_eq!((at4.mpp_x(), at4.mpp_y(), at4.mpp_z()), (Some(1.0), Some(2.0), None));
        let stack = carried(&slide, Some((1.0, 1.0)), true);
        assert_eq!(stack.mpp_z(), Some(2.0));
        let baked = carried(&slide, None, false);
        assert_eq!(baked.mpp_x(), None);
    }
}
