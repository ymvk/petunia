// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Image classification and series enumeration.
//!
//! Walks the parsed [`crate::descriptor::ScnDescriptor`] and splits the
//! collection's `<image>` blocks into one [`Series`] per main image, the
//! regions a caller can decode, and a list of low-magnification macro
//! overviews. An `<image>` is a macro exactly when its `<view>` extent equals
//! the `<collection>` extent; anything else is a main region.
//!
//! Multi-channel detection is per image. When any `<dimension>` under it
//! carries a `c` attribute, the image is fluorescence and its channel count is
//! the number of distinct `c` values. Every resolution level of such an image
//! must carry the same set of channel indices, or the pyramid would be ragged.

use crate::descriptor::{Dimension, ImageDescriptor, ScnDescriptor};
use crate::error::{Error, Result};
use crate::tiff::{tags, Ifd, TiffReader};

/// One main-image ROI exposed as a `petunia_core` series.
#[derive(Debug, Clone)]
pub struct Series {
    /// Position in `descriptor.collection.images`, which is the original
    /// `<image>` index.
    ///
    /// Diagnostic only, since downstream callers address series by their
    /// position in the [`Catalog::series`] vector.
    pub source_image_index: usize,
    /// `<image name=...>` if present.
    pub name: Option<String>,
    /// Number of channels visible to callers, which is 1 for the rare
    /// grayscale brightfield, 3 for chunky-RGB brightfield, and N for
    /// fluorescence with its per-channel IFDs.
    pub n_channels: u32,
    /// `true` when the underlying TIFF stores all channels in a single chunky
    /// IFD per level (brightfield with SamplesPerPixel >= 2).
    ///
    /// `false` when each channel lives in its own IFD (fluorescence). Drives
    /// how the level builder treats `SeriesLevel::ifds`.
    pub chunky_rgb: bool,
    /// Focal planes in this series' stack. 1 for the ordinary
    /// single-plane scan; more when the descriptor repeats each
    /// (resolution, channel) once per `z`.
    pub focal_planes: u32,
    /// Pyramid levels in resolution-descending order (level 0 = largest).
    ///
    /// Each level carries the IFDs for every focal plane and channel.
    pub levels: Vec<SeriesLevel>,
    /// View rectangle (nm) for MPP / position properties.
    pub view: crate::descriptor::View,
    /// `objective` text from `<scanSettings>`.
    ///
    /// Used by the Metadata bag's `leica.objective` and `objective_power`.
    pub objective: Option<f64>,
    /// `numericalAperture`. Surfaces as `leica.aperture`.
    pub numerical_aperture: Option<f64>,
    /// `illuminationSource`. Surfaces as `leica.illumination-source`.
    ///
    /// Drives codec dispatch (brightfield vs fluorescence).
    pub illumination_source: Option<String>,
    /// `creationDate` from the `<image>` block.
    pub creation_date: Option<String>,
    /// `<device model=...>`.
    pub device_model: Option<String>,
    /// `<device version=...>`.
    pub device_version: Option<String>,
    /// `<channelSettings><channel index=... name=... rgb=...>` entries for
    /// fluorescence images.
    ///
    /// Empty for brightfield.
    pub channel_settings: Vec<crate::descriptor::ChannelSetting>,
}

/// One pyramid level inside a [`Series`].
#[derive(Debug, Clone)]
pub struct SeriesLevel {
    /// Resolution index `r` from the descriptor, where the smallest is always
    /// 0 and is the base level.
    ///
    /// It is stored so a caller can round-trip the index back to the
    /// descriptor.
    pub resolution_index: u32,
    /// Pixel width, from `<dimension sizeX>`, which construction verifies is
    /// consistent across every channel at this level.
    pub width: u32,
    pub height: u32,
    /// IFD index per (focal plane, channel), focal plane major, so
    /// `ifds[z * n_channels + c]` is the TIFF directory holding channel `c` of
    /// plane `z` at this resolution.
    ///
    /// Length equals `focal_planes * n_channels` of the parent series, which is
    /// `n_channels` in the single-plane case.
    pub ifds: Vec<u32>,
}

impl SeriesLevel {
    /// TIFF directory for one `(focal plane, channel)` of this level.
    pub fn ifd_at(&self, z: u32, c: u32, n_channels: u32) -> Option<u32> {
        let at = (z as usize) * (n_channels as usize) + c as usize;
        self.ifds.get(at).copied()
    }
}

/// One macro (low-mag whole-slide overview) image.
#[derive(Debug, Clone)]
pub struct Macro {
    /// Source image index in `descriptor.collection.images`.
    pub source_image_index: usize,
    pub name: Option<String>,
    /// Highest-resolution dimension's IFD, the one
    /// `Slide::decode_associated("macro")` returns.
    pub highest_resolution_ifd: u32,
    /// Highest-resolution dimension's pixel size.
    pub width: u32,
    pub height: u32,
    /// Whether this macro was scanned in fluorescence mode (some
    /// slides ship both a brightfield and a fluorescence macro).
    pub illumination_source: Option<String>,
}

/// Top-level census of the slide.
///
/// Built once at `Scan::open` time and consulted to pick a series / locate the
/// macro image.
#[derive(Debug, Clone)]
pub struct Catalog {
    pub series: Vec<Series>,
    pub macros: Vec<Macro>,
}

impl Catalog {
    /// Build a catalog from a parsed descriptor + TIFF context.
    ///
    /// For a brightfield image that omits `c=` on every `<dimension>`, the
    /// descriptor alone cannot say how many samples per pixel the underlying
    /// tiles carry, since that comes from the TIFF's `SamplesPerPixel` tag. So
    /// the first IFD of every potential main image is probed to fill in the
    /// real channel count.
    pub fn build(
        descriptor: &ScnDescriptor,
        reader: &TiffReader,
        ifds: &[Ifd],
    ) -> Result<Self> {
        let collection = &descriptor.collection;
        let mut series = Vec::new();
        let mut macros = Vec::new();
        for (idx, img) in collection.images.iter().enumerate() {
            if img.is_macro(collection) {
                macros.push(build_macro(img, idx)?);
            } else {
                series.push(build_series(img, idx, reader, ifds)?);
            }
        }
        if series.is_empty() {
            return Err(Error::InvalidFormat(format!(
                "SCN: no main images found (collection has {} macros only)",
                macros.len()
            )));
        }
        Ok(Self { series, macros })
    }

    /// Pick the brightfield macro if there is one, otherwise the first macro.
    ///
    /// Used by the Slide impl to populate the `decode_associated("macro")`
    /// entry.
    pub fn primary_macro(&self) -> Option<&Macro> {
        self.macros
            .iter()
            .find(|m| {
                m.illumination_source
                    .as_deref()
                    .map(|s| s.eq_ignore_ascii_case("brightfield"))
                    .unwrap_or(false)
            })
            .or_else(|| self.macros.first())
    }
}

fn build_macro(img: &ImageDescriptor, idx: usize) -> Result<Macro> {
    if img.dimensions.is_empty() {
        return Err(Error::InvalidFormat(format!(
            "SCN macro image {idx}: no <dimension> entries"
        )));
    }
    // Highest-resolution macro dimension = smallest r index.
    let mut highest = &img.dimensions[0];
    for d in &img.dimensions {
        if d.resolution_index < highest.resolution_index
            || (d.resolution_index == highest.resolution_index
                && d.size_x as u64 * d.size_y as u64
                    > highest.size_x as u64 * highest.size_y as u64)
        {
            highest = d;
        }
    }
    Ok(Macro {
        source_image_index: idx,
        name: img.name.clone(),
        highest_resolution_ifd: highest.ifd,
        width: highest.size_x,
        height: highest.size_y,
        illumination_source: img.illumination_source.clone(),
    })
}

fn build_series(
    img: &ImageDescriptor,
    idx: usize,
    reader: &TiffReader,
    ifds: &[Ifd],
) -> Result<Series> {
    if img.dimensions.is_empty() {
        return Err(Error::InvalidFormat(format!(
            "SCN main image {idx}: no <dimension> entries"
        )));
    }
    // Two flavours:
    // - Multi-channel fluorescence: the descriptor declares c=0..N
    //   on its dimensions; n_channels = max_channel + 1, and each
    //   per-channel IFD is samples_per_pixel = 1.
    // - Brightfield: no `c=` on any dimension; the underlying IFD
    //   carries samples_per_pixel = 3 (chunky RGB) or 1 (rare
    //   grayscale). We probe SamplesPerPixel on the first dim's
    //   IFD to learn which.
    // Two flavours, distinguished by whether any <dimension> in
    // the descriptor has a `c=` attribute:
    // - is_multi_channel == true (fluorescence): the descriptor
    //   declares one <dimension> per channel per resolution. Each
    //   referenced IFD is a separate single-sample (MONOCHROME)
    //   tile stream. n_channels = max_channel + 1; chunky_rgb =
    //   false.
    // - is_multi_channel == false (brightfield): one <dimension>
    //   per resolution. The IFD's SamplesPerPixel tells us
    //   whether it's chunky-RGB (=3) or grayscale (=1).
    //   n_channels = SamplesPerPixel; chunky_rgb = (samples >= 2),
    //   as any page of several samples keeps them together.
    let (n_channels, chunky_rgb) = if img.is_multi_channel() {
        (img.max_channel().saturating_add(1), false)
    } else {
        let probe_ifd_idx = img.dimensions[0].ifd as usize;
        let probe_ifd = ifds.get(probe_ifd_idx).ok_or_else(|| {
            Error::InvalidFormat(format!(
                "SCN main image {idx}: dimension references IFD {probe_ifd_idx} \
                 but only {} IFDs in file",
                ifds.len()
            ))
        })?;
        let samples = probe_ifd
            .get(tags::SAMPLES_PER_PIXEL)
            .map(|e| reader.entry_scalar_u32(e))
            .transpose()?
            .unwrap_or(1);
        if samples == 0 {
            return Err(Error::InvalidFormat(format!(
                "SCN main image {idx}: SamplesPerPixel = 0 on probe IFD"
            )));
        }
        (samples, samples >= 2)
    };
    if n_channels == 0 {
        return Err(Error::InvalidFormat(format!(
            "SCN main image {idx}: derived n_channels = 0"
        )));
    }

    // Expected IFDs per resolution: one per (focal plane, channel).
    // The channel half depends on the layout - chunky-RGB and
    // grayscale brightfield keep every sample in one IFD, while
    // fluorescence gives each channel its own - and the focal-plane
    // half multiplies whichever it is.
    let dims_per_plane: u32 = if !chunky_rgb && img.is_multi_channel() {
        n_channels
    } else {
        1
    };
    let focal_planes = img.focal_planes();
    // Both factors are file-supplied, so the product is checked rather than
    // wrapped: a descriptor claiming billions of planes is malformed, and it
    // has to come back as an error.
    let expected_dims_per_level = dims_per_plane.checked_mul(focal_planes).ok_or_else(|| {
        Error::InvalidFormat(format!(
            "SCN main image {idx}: {focal_planes} focal planes x {dims_per_plane} \
             dimensions per plane overflows"
        ))
    })?;

    use std::collections::BTreeMap;
    let mut by_res: BTreeMap<u32, Vec<&Dimension>> = BTreeMap::new();
    for d in &img.dimensions {
        if img.is_multi_channel() && d.channel_index >= n_channels {
            return Err(Error::InvalidFormat(format!(
                "SCN main image {idx}: channel_index {} >= derived n_channels {}",
                d.channel_index, n_channels
            )));
        }
        by_res.entry(d.resolution_index).or_default().push(d);
    }

    let mut levels = Vec::with_capacity(by_res.len());
    for (r, mut group) in by_res {
        // Focal plane major, channel minor - the order `SeriesLevel::
        // ifd_at` indexes into.
        group.sort_by_key(|d| (d.focal_plane, d.channel_index));
        if group.len() as u32 != expected_dims_per_level {
            return Err(Error::InvalidFormat(format!(
                "SCN main image {idx}: resolution {r} has {} dimensions, \
                 expected {expected_dims_per_level} ({focal_planes} focal \
                 plane(s) x {dims_per_plane} per plane; chunky_rgb={chunky_rgb}, \
                 multi_channel={})",
                group.len(),
                img.is_multi_channel(),
            )));
        }
        // Every (plane, channel) slot must be filled exactly once, or the
        // flat `ifds` vector would silently associate a tile stream with
        // the wrong plane.
        for (slot, d) in group.iter().enumerate() {
            let want_z = slot as u32 / dims_per_plane;
            let want_c = if img.is_multi_channel() {
                slot as u32 % dims_per_plane
            } else {
                0
            };
            if d.focal_plane != want_z || d.channel_index != want_c {
                return Err(Error::InvalidFormat(format!(
                    "SCN main image {idx}: resolution {r} is missing focal \
                     plane {want_z} channel {want_c} (found plane {} channel {} \
                     in that slot)",
                    d.focal_plane, d.channel_index
                )));
            }
        }
        let width = group[0].size_x;
        let height = group[0].size_y;
        for d in &group[1..] {
            if d.size_x != width || d.size_y != height {
                return Err(Error::InvalidFormat(format!(
                    "SCN main image {idx}: resolution {r} plane {} channel {} \
                     dim {}x{} != {width}x{height}",
                    d.focal_plane, d.channel_index, d.size_x, d.size_y
                )));
            }
        }
        let ifds: Vec<u32> = group.iter().map(|d| d.ifd).collect();
        levels.push(SeriesLevel {
            resolution_index: r,
            width,
            height,
            ifds,
        });
    }
    if levels.is_empty() {
        return Err(Error::InvalidFormat(format!(
            "SCN main image {idx}: no pyramid levels"
        )));
    }
    // Sort levels base->coarse: largest width first.
    levels.sort_by_key(|l| std::cmp::Reverse(l.width));

    Ok(Series {
        source_image_index: idx,
        name: img.name.clone(),
        n_channels,
        chunky_rgb,
        focal_planes,
        levels,
        view: img.view,
        objective: img.objective,
        numerical_aperture: img.numerical_aperture,
        illumination_source: img.illumination_source.clone(),
        creation_date: img.creation_date.clone(),
        device_model: img.device_model.clone(),
        device_version: img.device_version.clone(),
        channel_settings: img.channel_settings.clone(),
    })
}
