// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! OME-TIFF `Scan`, `SeriesPyramid` and `Level`.
//!
//! `Scan::open` parses the TIFF + OME-XML once and exposes one
//! image per `<Image>` series. Each level dispatches reads
//! across the series's per-plane IFDs at one resolution, looking up the
//! right plane via the series's OME [`DimensionOrder`].
//!
//! The IFDs themselves decode through [`petunia_tiff`]'s engine. Each plane is
//! one [`InnerLevel`], and a read of several channels gathers them from their
//! planes with [`petunia_tiff::read_pages`]. What this module adds is which
//! IFD is which plane of which series, and what the OME-XML says about it.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use petunia_core::{Array, Axes, AxisExtent, ChannelDesc, ChannelStorage, DimensionOrder, Error, ImageDesc, ImageRole, LevelBackend, LevelInfo, LevelRect, Photometric, Plane, Metadata, Result, Source, metadata};

use petunia_core::ImageParts;
use petunia_tiff::InnerLevel;
use petunia_tiff::pyramid::is_reduced_resolution;
use crate::ome_xml::{self, OmeImage, OmeMetadata};
use crate::tiff::{Ifd, TiffReader, tags};


/// An opened OME-TIFF container.
///
/// Holds the file's source plus all per-series pyramids the OME-XML
/// declares. Builds a [`petunia_core::Scan`]; each series is reachable via
/// its `images()` index.
pub struct Scan {
    #[allow(dead_code)]
    source: Arc<dyn Source>,
    pyramids: Vec<SeriesPyramid>,
    properties: Metadata,
}

impl Scan {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::from_source(petunia_core::source::open_file(path.as_ref())?)
    }

    /// Parse an OME-TIFF over an already-open [`Source`], such as an in-memory
    /// buffer, positioned file reads, or another byte-range provider.
    ///
    /// [`Scan::open`] is this over the file ([`petunia_core::source::open_file`]).
    pub fn from_source(source: Arc<dyn Source>) -> Result<Self> {
        let (reader, ifds) = TiffReader::from_source(Arc::clone(&source))?;

        // OME-XML lives in the first IFD's ImageDescription.
        let description = ifds
            .first()
            .and_then(|ifd| ifd.get(tags::IMAGE_DESCRIPTION))
            .map(|e| reader.entry_ascii(e))
            .transpose()?
            .unwrap_or_default();
        let mut ome = if description.contains("<OME") || description.contains(":OME") {
            ome_xml::parse(&description)?
        } else {
            // Not OME-XML - treat as a single synthetic series.
            OmeMetadata::default()
        };

        let layout = build_series_ifds(&reader, &ifds, &ome)?;
        // Reorder so the largest pyramid is series 0.
        let series_ifds = reorder_series_main_first(
            &reader,
            &ifds,
            &mut ome,
            layout.series_ifds,
        );
        let legacy_pyramids = layout.legacy_pyramids;

        let properties = build_root_properties(&ome);

        // Build one SeriesPyramid per series.
        let mut pyramids: Vec<SeriesPyramid> = Vec::with_capacity(series_ifds.len());
        let mut image_descs: Vec<ImageDesc> = Vec::with_capacity(series_ifds.len());
        for (series_idx, chain) in series_ifds.iter().enumerate() {
            let img_meta = ome.images.get(series_idx);
            let pyramid = SeriesPyramid::build(
                Arc::clone(&source),
                &reader,
                &ifds,
                &legacy_pyramids,
                series_idx,
                chain,
                img_meta,
            )?;
            image_descs.push(pyramid.desc.clone());
            pyramids.push(pyramid);
        }

        Ok(Scan { source, pyramids, properties })
    }
}

impl Scan {
    /// This parse, as the user-facing [`petunia_core::Scan`].
    ///
    /// This borrows rather than consumes. Every level is an `Arc`, so the call
    /// is a handful of refcount bumps and the reader's own accessors stay
    /// usable.
    pub fn to_scan(&self) -> petunia_core::Scan {
        let images = self
            .pyramids
            .iter()
            .map(|p| ImageParts {
                desc: p.desc.clone(),
                levels: p
                    .levels
                    .iter()
                    .map(|l| Arc::clone(l) as Arc<dyn petunia_core::LevelBackend>)
                    .collect(),
                channels: p.channels.clone(),
                icc_profile: p.icc.clone(),
                default_plane: p.plane_default(),
            })
            .collect();
        petunia_core::Scan::from_parts(images, self.properties.clone(), 0)
    }
}

/// What the OME-XML's `<Channel>` elements say, in `petunia_core` terms.
///
/// Empty for an interleaved layout, where one `<Channel>` covers a whole RGB
/// triple and the samples inside it are red, green and blue by definition;
/// [`Photometric`] already states that. Empty too when the element count does
/// not match the stored channel count, because indexing a short list by channel
/// labels a fluorophore with its neighbour's name.
///
/// A channel with neither a name, a fluorophore nor a colour contributes an
/// entry with all three absent rather than being skipped, so the list stays
/// indexable. That entry says "the file states nothing about this channel",
/// which is what it means.
fn channel_descs(
    img_meta: Option<&OmeImage>,
    total_c: u32,
    storage: ChannelStorage,
) -> Vec<ChannelDesc> {
    if storage != ChannelStorage::Planar {
        return Vec::new();
    }
    let channels = match img_meta {
        Some(im) => &im.pixels.channels,
        None => return Vec::new(),
    };
    if channels.len() != total_c as usize {
        return Vec::new();
    }
    if channels
        .iter()
        .all(|c| c.name.is_none() && c.fluor.is_none() && c.color.is_none())
    {
        return Vec::new();
    }
    channels
        .iter()
        .map(|c| ChannelDesc {
            label: c.name.clone().or_else(|| c.fluor.clone()),
            color: c.color,
            window: None,
            active: true,
        })
        .collect()
}

/// One OME `<Image>` series, a pyramid of [`Level`]s with discoverable
/// `(Z, C, T)` axes.
pub struct SeriesPyramid {
    desc: ImageDesc,
    #[allow(dead_code)]
    series_idx: usize,
    levels: Vec<std::sync::Arc<Level>>,
    /// Raw embedded ICC profile from this series's base full-resolution IFD
    /// (TIFF tag 34675), if present.
    icc: Option<petunia_core::IccProfile>,
    /// What the OME-XML says about each channel, empty when it says nothing.
    /// See [`channel_descs`].
    channels: Vec<ChannelDesc>,
}

impl SeriesPyramid {
    /// The plane a caller means by "the image".
    ///
    /// Multi-Z fluorescence (Xenium morphology etc.) wants the middle Z;
    /// single-plane series fall back to ZERO via integer division. Time starts
    /// at the first point, not the middle of the series.
    ///
    /// Inherent because `Scan::to_scan` needs it while building `ImageParts`.
    pub(crate) fn plane_default(&self) -> Plane {
        let axes = &self.desc.axes;
        Plane { t: 0, z: axes.z.size / 2 }
    }

    fn build(
        source: Arc<dyn Source>,
        reader: &TiffReader,
        ifds: &[Ifd],
        legacy_pyramids: &HashMap<usize, Vec<usize>>,
        series_idx: usize,
        chain: &[usize],
        img_meta: Option<&OmeImage>,
    ) -> Result<Self> {
        if chain.is_empty() {
            return Err(Error::InvalidFormat(format!(
                "series {series_idx} has no IFDs"
            )));
        }

        // Series axis extents (from OME-XML when available).
        let (size_z, size_t, dim_order_str) = match img_meta {
            Some(im) => (
                im.pixels.size_z.max(1),
                im.pixels.size_t.max(1),
                im.pixels.dimension_order.as_str(),
            ),
            None => (1u32, 1u32, "XYZCT"),
        };
        // Effective C-plane count = top-level IFDs in this series per (z, t),
        // read from the actual chain rather than OME-XML `SizeC/SamplesPerPixel`.
        // The two disagree for PlanarConfiguration=2 RGB (`SizeC=3` stored as a
        // single planar IFD with `SamplesPerPixel=3`): the channels live inside
        // one IFD, so `eff_c = 1` and the inner samples-per-pixel supply the 3
        // channels - giving `total_c = eff_c * inner = 3`, not a double-counted 9.
        // Sizes whose product passes the chain's length (or a u32) describe
        // more planes than the file holds: the division is then 0, and one
        // channel plane per (z, t) stands.
        let per_stack = (size_z as u64).saturating_mul(size_t as u64);
        let eff_c = ((chain.len() as u64 / per_stack) as u32).max(1);
        let plane_count = (eff_c as u64).saturating_mul(per_stack);
        if plane_count as usize != chain.len() {
            // OME-XML's declared plane count doesn't match the IFD chain
            // we found. Common with simple single-plane OME-TIFFs that
            // skip the <Plane> elements entirely; trust the chain.
        }
        let dimension_order = parse_dim_order(dim_order_str);
        let plane_lookup = PlaneLookup {
            size_z,
            size_c: eff_c,
            size_t,
            dimension_order,
        };

        // Parse per-plane pyramid chains. For each plane in the series, walk
        // its top IFD's SubIFDs + any legacy reduced siblings to discover
        // the resolution levels. Sort each plane's level list largest-first
        // and assume all planes share the same pyramid structure (the
        // standard OME-TIFF convention).
        let mut per_plane_levels: Vec<Vec<InnerLevel>> = Vec::with_capacity(chain.len());
        for (plane_idx, &top_idx) in chain.iter().enumerate() {
            let top_ifd = &ifds[top_idx];
            let mut level_ifds: Vec<Ifd> = vec![top_ifd.clone()];
            if let Some(e) = top_ifd.get(tags::SUB_IFDS) {
                let offsets = reader.entry_u64(e)?;
                for off in offsets {
                    // An offset of 0 is a slot a writer left unfilled, not an
                    // IFD at the head of the file.
                    if off == 0 {
                        continue;
                    }
                    let (sub_ifd, _) = reader.read_ifd(off)?;
                    level_ifds.push(sub_ifd);
                }
            }
            if let Some(reduced) = legacy_pyramids.get(&top_idx) {
                for &reduced_idx in reduced {
                    level_ifds.push(ifds[reduced_idx].clone());
                }
            }
            let mut parsed: Vec<InnerLevel> = Vec::with_capacity(level_ifds.len());
            for ifd in &level_ifds {
                // A palette page reads as the samples it stores. Its colour
                // map is a channel's display table, not what was measured.
                let lvl = InnerLevel::from_ifd_unmapped(Arc::clone(&source), reader, ifd)?;
                parsed.push(lvl);
            }
            parsed.sort_by_key(|l| std::cmp::Reverse(l.info.width));
            let _ = plane_idx;
            per_plane_levels.push(parsed);
        }
        let n_resolutions = per_plane_levels[0].len();
        for (p, levels) in per_plane_levels.iter().enumerate() {
            if levels.len() != n_resolutions {
                return Err(Error::InvalidFormat(format!(
                    "series {series_idx} plane {p} has {} resolutions, expected {}",
                    levels.len(),
                    n_resolutions
                )));
            }
        }

        // Compute downsamples from the base level (largest).
        let base_width = per_plane_levels[0][0].info.width as f64;

        // Pivot into per-resolution Vec<InnerLevel>. Plane p's resolution
        // r ends up at out[r].planes[p].
        let mut levels: Vec<Level> = Vec::with_capacity(n_resolutions);
        for r in 0..n_resolutions {
            let mut planes: Vec<InnerLevel> = Vec::with_capacity(chain.len());
            for plane in &per_plane_levels {
                // Move out of per_plane_levels - but we can't move out of
                // a borrowed Vec. Workaround: clone the InnerLevel (cheap
                // - share Arc<dyn Source>, Vec<u64> offsets/byte_counts get
                // cloned). Acceptable; the alternative is a much bigger
                // restructure.
                planes.push(plane[r].clone());
            }
            // Recompute downsample from this resolution's width.
            let mut info = planes[0].info.clone();
            info.downsample = base_width / info.width as f64;
            // Total logical channels = eff_c (OME-XML C planes, one IFD each)
            // times the inner chunky samples-per-pixel of one IFD.
            //   brightfield: eff_c=1, inner=3 -> 3 interleaved RGB channels
            //   fluorescence: eff_c=N, inner=1 -> N planar channels
            let inner_s = planes[0].info.axes.c.size.max(1);
            let total_c = eff_c * inner_s;
            let (channel_storage, photometric) = if eff_c == 1 && inner_s > 1 {
                (ChannelStorage::Interleaved, Photometric::from_samples(inner_s))
            } else if total_c == 1 {
                (ChannelStorage::Planar, Photometric::Grayscale)
            } else {
                (ChannelStorage::Planar, Photometric::Multichannel)
            };
            info.channel_storage = channel_storage;
            info.photometric = photometric;
            info.axes = build_axes(size_z, total_c, size_t, dimension_order);
            levels.push(Level {
                planes,
                info,
                plane_lookup,
                samples: inner_s,
            });
        }

        // Embedded ICC color profile (TIFF tag 34675) lives in the base
        // full-resolution IFD. Scan this series's top-level plane IFDs and
        // take the first that carries it.
        let icc = chain
            .iter()
            .find_map(|&top_idx| ifds[top_idx].get(tags::INTER_COLOR_PROFILE))
            .map(|e| reader.entry_profile(e))
            .transpose()?;

        let name = img_meta.and_then(|im| im.name.clone());
        let desc = ImageDesc {
            role: role_for(series_idx, name.as_deref()),
            name,
            base_dimensions: (levels[0].info.width, levels[0].info.height),
            level_count: levels.len(),
            sample_type: levels[0].info.sample_type,
            channel_storage: levels[0].info.channel_storage,
            photometric: levels[0].info.photometric,
            axes: levels[0].info.axes,
        };

        let channels = channel_descs(img_meta, desc.axes.c.size, desc.channel_storage);

        // Shared only once every level is final.
        let levels = levels.into_iter().map(std::sync::Arc::new).collect();
        Ok(SeriesPyramid { desc, series_idx, levels, icc, channels })
    }
}

/// One resolution of one series, dispatching per-plane decodes through the
/// series's [`DimensionOrder`].
pub struct Level {
    /// One [`InnerLevel`] per `(z, c, t)` plane at this resolution.
    ///
    /// Indexed by `plane_lookup.index_for(z, c, t)`.
    planes: Vec<InnerLevel>,
    /// Shared LevelInfo (geometry identical across planes; axes mirrored
    /// from the parent series).
    info: LevelInfo,
    plane_lookup: PlaneLookup,
    /// Inner chunky samples-per-pixel of one IFD plane (3 for brightfield RGB,
    /// 1 for fluorescence).
    ///
    /// Total logical channels = `eff_c * samples`, and logical channel `k` is
    /// sample `k % samples` of IFD plane `k / samples`.
    samples: u32,
}

/// Native `LevelBackend`.
///
/// There are no axis checks here. Core validates the `Selection` against
/// [`LevelInfo::axes`] once, above the trait, so a backend may assume it is in
/// range.
impl LevelBackend for Level {
    fn info(&self) -> &LevelInfo {
        self.level_info()
    }

    fn decode(
        &self,
        rect: LevelRect,
        sel: petunia_core::Selection,
        layout: ChannelStorage,
    ) -> Result<Array> {
        let (plane, c) = (sel.plane, sel.c);
        let s = self.samples;
        let (e0, e1) = (c.0 / s, c.1.saturating_sub(1) / s);
        let within = (c.0 - e0 * s, c.1 - e0 * s);
        // The whole requested channel range lives in a single IFD plane
        // (covers brightfield RGB `0..3` with s=3, and any single channel).
        if e0 == e1 {
            return self.page(plane, e0)?.read_region(rect, within, layout);
        }
        // Spans multiple IFD planes (multichannel fluorescence).
        petunia_tiff::read_pages(&self.pages(plane, e0, e1)?, s, within, rect, layout)
    }

    fn decode_into(
        &self,
        rect: LevelRect,
        sel: petunia_core::Selection,
        layout: ChannelStorage,
        out: &mut [u8],
    ) -> Result<()> {
        let (plane, c) = (sel.plane, sel.c);
        let s = self.samples;
        let (e0, e1) = (c.0 / s, c.1.saturating_sub(1) / s);
        let within = (c.0 - e0 * s, c.1 - e0 * s);
        if e0 == e1 {
            return self.page(plane, e0)?.read_region_into(rect, within, layout, out);
        }
        petunia_tiff::read_pages_into(&self.pages(plane, e0, e1)?, s, within, rect, layout, out)
    }
}

impl Level {
    pub(crate) fn level_info(&self) -> &LevelInfo {
        &self.info
    }

    /// The IFD plane that holds samples `e * samples..(e + 1) * samples` of
    /// `plane`, found through the series's dimension order.
    fn page(&self, plane: Plane, e: u32) -> Result<&InnerLevel> {
        let plane_idx = self.plane_lookup.index_for(plane.z, e, plane.t);
        self.planes.get(plane_idx).ok_or_else(|| {
            Error::Parse(format!(
                "plane_index {plane_idx} out of range for {} planes",
                self.planes.len()
            ))
        })
    }

    /// IFD planes `e0..=e1` of `plane`, in channel order.
    fn pages(&self, plane: Plane, e0: u32, e1: u32) -> Result<Vec<&InnerLevel>> {
        (e0..=e1).map(|e| self.page(plane, e)).collect()
    }
}

#[derive(Debug, Clone, Copy)]
struct PlaneLookup {
    size_z: u32,
    /// Effective C (= OME size_c / samples_per_pixel).
    size_c: u32,
    size_t: u32,
    dimension_order: DimensionOrder,
}

impl PlaneLookup {
    fn index_for(&self, z: u32, c: u32, t: u32) -> usize {
        let z = (z as usize).min(self.size_z.saturating_sub(1) as usize);
        let c = (c as usize).min(self.size_c.saturating_sub(1) as usize);
        let t = (t as usize).min(self.size_t.saturating_sub(1) as usize);
        let zsz = self.size_z as usize;
        let csz = self.size_c as usize;
        let tsz = self.size_t as usize;
        match self.dimension_order {
            DimensionOrder::XYZCT => z + zsz * (c + csz * t),
            DimensionOrder::XYZTC => z + zsz * (t + tsz * c),
            DimensionOrder::XYCZT => c + csz * (z + zsz * t),
            DimensionOrder::XYCTZ => c + csz * (t + tsz * z),
            DimensionOrder::XYTZC => t + tsz * (z + zsz * c),
            DimensionOrder::XYTCZ => t + tsz * (c + csz * z),
        }
    }
}

fn build_axes(size_z: u32, size_c: u32, size_t: u32, order: DimensionOrder) -> Axes {
    Axes {
        z: AxisExtent::of(size_z),
        c: AxisExtent::of(size_c),
        t: AxisExtent::of(size_t),
        dimension_order: order,
    }
}

fn parse_dim_order(s: &str) -> DimensionOrder {
    match s {
        "XYZCT" => DimensionOrder::XYZCT,
        "XYZTC" => DimensionOrder::XYZTC,
        "XYCZT" => DimensionOrder::XYCZT,
        "XYCTZ" => DimensionOrder::XYCTZ,
        "XYTZC" => DimensionOrder::XYTZC,
        "XYTCZ" => DimensionOrder::XYTCZ,
        _ => DimensionOrder::XYZCT,
    }
}

#[derive(Debug, Default, Clone)]
struct SeriesLayout {
    series_ifds: Vec<Vec<usize>>,
    legacy_pyramids: HashMap<usize, Vec<usize>>,
}

/// Walk the TIFF IFDs and group them into per-series pyramid chains
/// (modern SubIFDs convention) plus legacy reduced-resolution siblings.
fn build_series_ifds(
    reader: &TiffReader,
    ifds: &[Ifd],
    ome: &OmeMetadata,
) -> Result<SeriesLayout> {
    if ome.images.is_empty() {
        let mut series_ifds: Vec<usize> = Vec::new();
        let mut legacy: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut current_main: Option<usize> = None;
        for (i, ifd) in ifds.iter().enumerate() {
            if is_reduced_resolution(reader, ifd) {
                if let Some(main_idx) = current_main {
                    legacy.entry(main_idx).or_default().push(i);
                } else {
                    series_ifds.push(i);
                }
            } else {
                series_ifds.push(i);
                current_main = Some(i);
            }
        }
        return Ok(SeriesLayout {
            series_ifds: vec![series_ifds],
            legacy_pyramids: legacy,
        });
    }

    let mut series_ifds: Vec<Vec<usize>> = Vec::with_capacity(ome.images.len());
    let mut legacy: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut next_ifd = 0usize;
    for img in &ome.images {
        // A `Channel` that leaves `SamplesPerPixel` out says nothing of how the
        // samples are stored, and the series' first IFD does: an RGB page
        // holds its three channels in one IFD. Taking one sample a plane for
        // it would count three IFDs for the series and take the next series'.
        let stored_samples = ifds
            .get(next_ifd..)
            .unwrap_or(&[])
            .iter()
            .find(|ifd| !is_reduced_resolution(reader, ifd))
            .and_then(|ifd| ifd.get(tags::SAMPLES_PER_PIXEL))
            .and_then(|e| reader.entry_scalar_u32(e).ok());
        let samples_per_pixel = img
            .pixels
            .channels
            .first()
            .and_then(|c| c.samples_per_pixel)
            .or(stored_samples)
            .unwrap_or(1)
            .max(1);
        let size_c = img.pixels.size_c.max(1);
        let size_z = img.pixels.size_z.max(1);
        let size_t = img.pixels.size_t.max(1);
        let eff_c = (size_c / samples_per_pixel).max(1);
        // The XML's sizes are a file's own claim. No series holds more planes
        // than there are IFDs left, whatever it says.
        let left = (ifds.len() - next_ifd.min(ifds.len())) as u64;
        let plane_count = (eff_c as u64).saturating_mul(size_z as u64).saturating_mul(size_t as u64).min(left);

        let mut chain: Vec<usize> = Vec::with_capacity(plane_count as usize);
        while chain.len() < plane_count as usize && next_ifd < ifds.len() {
            let i = next_ifd;
            next_ifd += 1;
            if is_reduced_resolution(reader, &ifds[i]) {
                if let Some(&main_idx) = chain.last() {
                    legacy.entry(main_idx).or_default().push(i);
                }
                continue;
            }
            chain.push(i);
        }
        series_ifds.push(chain);
    }
    while next_ifd < ifds.len() && is_reduced_resolution(reader, &ifds[next_ifd]) {
        if let Some(last_chain) = series_ifds.iter().rev().find(|c| !c.is_empty())
            && let Some(&main_idx) = last_chain.last() {
                legacy.entry(main_idx).or_default().push(next_ifd);
            }
        next_ifd += 1;
    }
    Ok(SeriesLayout {
        series_ifds,
        legacy_pyramids: legacy,
    })
}

/// Sort series so the main pyramid is at index 0.
/// The role a series carries.
///
/// OME-XML has no role attribute, so the *name* is the only place the
/// distinction can survive, and it is where every writer that records one puts
/// it. petunia's own OME-TIFF writer emits `Name="label"`, `"macro"` or
/// `"thumbnail"`, and the same words are what other tools use when they export
/// a slide's associated images.
///
/// Series 0 is always the pyramid, whatever it is called.
/// `reorder_series_main_first` has already put the largest non-reduced image
/// there, so this is not a guess about ordering; it is what stops a file
/// whose only image happens to be named "macro" from coming back with no
/// pyramid at all.
fn role_for(series_idx: usize, name: Option<&str>) -> ImageRole {
    if series_idx == 0 {
        return ImageRole::Pyramid;
    }
    match name.map(|n| n.trim().to_ascii_lowercase()).as_deref() {
        Some("label") => ImageRole::Label,
        // "overview" is what several vendors call the macro image, and the
        // conversion from those readers writes the name through unchanged.
        Some("macro") | Some("overview") => ImageRole::Macro,
        Some("thumbnail") | Some("thumb") => ImageRole::Thumbnail,
        // A genuine multi-series file - scenes, wells, timepoints - has
        // names that mean something else entirely, and every one of those
        // series is a pyramid.
        _ => ImageRole::Pyramid,
    }
}

fn reorder_series_main_first(
    reader: &TiffReader,
    ifds: &[Ifd],
    ome: &mut OmeMetadata,
    series_ifds: Vec<Vec<usize>>,
) -> Vec<Vec<usize>> {
    if series_ifds.len() <= 1 {
        return series_ifds;
    }
    let scores: Vec<(bool, bool, std::cmp::Reverse<u32>)> = series_ifds
        .iter()
        .map(|chain| {
            let Some(&top_idx) = chain.first() else {
                return (true, true, std::cmp::Reverse(0));
            };
            let ifd = &ifds[top_idx];
            let width = ifd
                .get(tags::IMAGE_WIDTH)
                .and_then(|e| reader.entry_scalar_u32(e).ok())
                .unwrap_or(0);
            let new_subfile = ifd
                .get(tags::NEW_SUBFILE_TYPE)
                .and_then(|e| reader.entry_scalar_u32(e).ok())
                .unwrap_or(0);
            let is_reduced = (new_subfile & 0x1) != 0;
            let no_subifds = ifd.get(tags::SUB_IFDS).is_none();
            (is_reduced, no_subifds, std::cmp::Reverse(width))
        })
        .collect();

    let mut order: Vec<usize> = (0..series_ifds.len()).collect();
    order.sort_by(|&a, &b| scores[a].cmp(&scores[b]));
    if order.iter().enumerate().all(|(i, &j)| i == j) {
        return series_ifds;
    }
    let mut new_series = Vec::with_capacity(series_ifds.len());
    let mut new_images = Vec::with_capacity(ome.images.len());
    for &i in &order {
        new_series.push(series_ifds[i].clone());
        if i < ome.images.len() {
            new_images.push(ome.images[i].clone());
        }
    }
    ome.images = new_images;
    new_series
}

fn build_root_properties(ome: &OmeMetadata) -> Metadata {
    let mut p = Metadata::new();
    p.insert(metadata::VENDOR, "ome-tiff");
    // OME-XML carries an objective block, so unlike OME-Zarr this format can
    // answer a magnification target. Absent from plenty of real files.
    if let Some(mag) = ome.nominal_magnification {
        p.insert(metadata::OBJECTIVE_POWER, mag.to_string());
    }
    if let Some(img) = ome.images.first() {
        // Already converted to micrometers from each axis's own
        // `PhysicalSize*Unit` at parse time.
        if let Some(mpp) = img.pixels.physical_size_x {
            p.insert(metadata::MPP_X, mpp.to_string());
        }
        if let Some(mpp) = img.pixels.physical_size_y {
            p.insert(metadata::MPP_Y, mpp.to_string());
        }
        // Focal-plane spacing. Parsed (and unit-converted) all along, but never
        // surfaced, so an OME-TIFF Z-stack's step size was silently discarded.
        if let Some(spacing) = img.pixels.physical_size_z {
            p.insert(metadata::MPP_Z, spacing.to_string());
        }
        p.insert("ome.image_id", &img.id);
        if let Some(name) = &img.name {
            p.insert("ome.image_name", name);
        }
        p.insert("ome.size_x", img.pixels.size_x.to_string());
        p.insert("ome.size_y", img.pixels.size_y.to_string());
        p.insert("ome.size_z", img.pixels.size_z.to_string());
        p.insert("ome.size_c", img.pixels.size_c.to_string());
        p.insert("ome.size_t", img.pixels.size_t.to_string());
        p.insert("ome.dimension_order", &img.pixels.dimension_order);
        p.insert("ome.pixel_type", &img.pixels.pixel_type);
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_zero_is_always_the_pyramid() {
        assert_eq!(role_for(0, Some("label")), ImageRole::Pyramid);
        assert_eq!(role_for(0, None), ImageRole::Pyramid);
    }

    #[test]
    fn associated_names_route_to_roles() {
        assert_eq!(role_for(1, Some("label")), ImageRole::Label);
        assert_eq!(role_for(2, Some("macro")), ImageRole::Macro);
        assert_eq!(role_for(2, Some("overview")), ImageRole::Macro);
        assert_eq!(role_for(3, Some("thumbnail")), ImageRole::Thumbnail);
        // Names arrive from other tools' XML, so matching is forgiving about
        // case and surrounding space.
        assert_eq!(role_for(1, Some(" Label ")), ImageRole::Label);
        assert_eq!(role_for(1, Some("MACRO")), ImageRole::Macro);
    }

    #[test]
    fn other_series_stay_pyramids() {
        // A genuine multi-series file: scenes, wells, channels by name.
        assert_eq!(role_for(1, Some("Scene #2")), ImageRole::Pyramid);
        assert_eq!(role_for(1, None), ImageRole::Pyramid);
        assert_eq!(role_for(4, Some("A1 field 0")), ImageRole::Pyramid);
    }
}
