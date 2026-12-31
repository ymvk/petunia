// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The qptiff scan, its pyramid and its levels.
//!
//! # Layout
//!
//! A qptiff stores one IFD per level and channel, flat, with the channels of a
//! level consecutive and in a consistent order.
//!
//! ```text
//! fluorescence (5 channels, 6 levels)      brightfield (1 RGB band, 5 levels)
//!   IFD  0..4   FullResolution  D F C T C   IFD 0   FullResolution
//!   IFD  5      Thumbnail                   IFD 1   Thumbnail
//!   IFD  6..10  ReducedResolution D F C T C IFD 2..5 ReducedResolution
//!   IFD 11..15  ReducedResolution D F C T C IFD 6   Overview
//!   ...                                     IFD 7   Label
//!   IFD 31      Overview
//!   IFD 32      Label
//! ```
//!
//! A `.qptiff` opens through [`petunia_tiff`] with correct pixels, so what this
//! crate adds is the structure, which the generic reader gets wrong. A
//! brightfield file reports its base as a one-level pyramid, because the
//! thumbnail IFD sits between the base and the first reduced level and breaks
//! the grouping, and a fluorescence file loses its channel axis entirely, its
//! channels appearing as unrelated single-channel images and its reduced IFDs
//! collapsing into one image claiming 26 levels.
//!
//! # Channel model
//!
//! Total channels are `ifds_per_level * samples_per_ifd`.
//!
//! - In fluorescence, five IFDs of one sample give five `Planar`
//!   `Multichannel` channels, and selecting one decodes only that IFD's bytes.
//! - In brightfield, one IFD of three samples gives three `Interleaved` `Rgb`
//!   channels.
//!
//! Channel names and display colours come from each IFD's own `<Name>` and
//! `<Color>`, so a caller gets a named channel in its own colour rather than
//! "channel 0".

use std::path::Path;
use std::sync::Arc;

use petunia_core::{Axes, AxisExtent, ChannelDesc, ChannelStorage, DimensionOrder, Error, ImageDesc, ImageRole, LevelBackend, LevelInfo, LevelRect, Photometric, Metadata, Result, metadata};
use petunia_tiff::tiff::tags;
use petunia_tiff::{Ifd, InnerLevel, Level, open_file, Source, TiffReader};

use crate::meta::{decode_description, ImageType, Qpi};


/// Whether `path` is a qptiff.
///
/// Infallible; an unreadable file returns `false`.
pub fn is_qptiff(path: &Path) -> bool {
    let Ok(source) = open_file(path) else {
        return false;
    };
    is_qptiff_source(&source)
}

/// [`is_qptiff`] over an already-open [`Source`].
///
/// The key is the XML root element in `ImageDescription`. A `.qptiff` name is
/// unambiguous, but the same content also ships as `.tif`, so this has to hold
/// its own against the other TIFF dialects.
pub fn is_qptiff_source(source: &Arc<dyn Source>) -> bool {
    let Ok((reader, ifds)) = TiffReader::from_source(Arc::clone(source)) else {
        return false;
    };
    is_qptiff_tiff(&reader, &ifds)
}

/// [`is_qptiff_source`] over a TIFF already parsed, so a caller trying several
/// dialects walks the file's directories once for all of them.
pub fn is_qptiff_tiff(reader: &TiffReader, ifds: &[Ifd]) -> bool {
    ifds.first()
        .and_then(|ifd| description(reader, ifd))
        .is_some_and(|d| Qpi::is_qptiff(&d))
}

fn description(reader: &TiffReader, ifd: &Ifd) -> Option<String> {
    let e = ifd.get(tags::IMAGE_DESCRIPTION)?;
    let bytes = reader.entry_bytes(e).ok()?;
    Some(decode_description(&bytes))
}

/// An opened qptiff.
pub struct Scan {
    #[allow(dead_code)]
    source: Arc<dyn Source>,
    pyramids: Vec<QptiffPyramid>,
    properties: Metadata,
}

impl Scan {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let source: Arc<dyn Source> = open_file(path.as_ref())?;
        Self::from_source(source)
    }

    /// Parse a qptiff over an already-open [`Source`].
    ///
    /// A qptiff is one self-contained file, so this works unchanged over a
    /// remote source.
    ///
    /// # Errors
    ///
    /// [`Error::UnsupportedFormat`] when the file carries no QPI description,
    /// and [`Error::InvalidFormat`] when its IFD grid is inconsistent.
    pub fn from_source(source: Arc<dyn Source>) -> Result<Self> {
        let (reader, ifds) = TiffReader::from_source(Arc::clone(&source))?;
        Self::from_parsed(source, reader, ifds)
    }

    /// [`Scan::from_source`] for a caller that has walked the file's
    /// directories already: `reader` and `ifds` are what
    /// [`TiffReader::from_source`] returned for this `source`, and are not
    /// read again.
    ///
    /// # Errors
    ///
    /// As [`Scan::from_source`].
    pub fn from_parsed(source: Arc<dyn Source>, reader: TiffReader, ifds: Vec<Ifd>) -> Result<Self> {
        let ifd0 = ifds
            .first()
            .ok_or_else(|| Error::InvalidFormat("qptiff has no IFDs".into()))?;
        let base_xml = description(&reader, ifd0)
            .filter(|d| Qpi::is_qptiff(d))
            .ok_or_else(|| {
                Error::UnsupportedFormat(
                    "not a qptiff (no PerkinElmer-QPI-ImageDescription in ImageDescription)".into(),
                )
            })?;
        let base_qpi = Qpi::parse(&base_xml);
        let fluorescence = base_qpi.is_fluorescence(&base_xml);

        // ---- sort the IFDs by what their own XML says they are -----------
        let mut full: Vec<(Qpi, InnerLevel)> = Vec::new();
        let mut reduced: Vec<(Qpi, InnerLevel)> = Vec::new();
        let mut thumbnail = None;
        let mut overview = None;
        let mut label = None;
        for ifd in &ifds {
            let Some(xml) = description(&reader, ifd) else { continue };
            let qpi = Qpi::parse(&xml);
            let kind = qpi.image_type();
            if kind == ImageType::Other {
                continue;
            }
            let inner = InnerLevel::from_ifd(Arc::clone(&source), &reader, ifd)?;
            match kind {
                ImageType::FullResolution => full.push((qpi, inner)),
                ImageType::ReducedResolution => reduced.push((qpi, inner)),
                ImageType::Thumbnail => {
                    thumbnail.get_or_insert(inner);
                }
                ImageType::Overview => {
                    overview.get_or_insert(inner);
                }
                ImageType::Label => {
                    label.get_or_insert(inner);
                }
                ImageType::Other => unreachable!(),
            }
        }
        if full.is_empty() {
            return Err(Error::InvalidFormat(
                "qptiff has no FullResolution image directories".into(),
            ));
        }

        // Channel identity comes from the full-resolution IFDs, in file order.
        let channel_names: Vec<Option<String>> = full
            .iter()
            .map(|(q, _)| q.channel_name().map(str::to_string))
            .collect();
        let channel_colors: Vec<Option<[u8; 3]>> =
            full.iter().map(|(q, _)| q.channel_color()).collect();
        let per_level = full.len();

        // Group the reduced IFDs into levels. They arrive level-major and
        // channel-minor, so grouping by dimensions rather than counting off
        // `per_level` at a time means a file that omits a channel at some level
        // fails the check below instead of silently shifting every later level
        // by one channel.
        let mut levels: Vec<Vec<InnerLevel>> = vec![full.into_iter().map(|(_, l)| l).collect()];
        let mut current: Vec<InnerLevel> = Vec::new();
        let mut current_dims: Option<(u32, u32)> = None;
        for (_, inner) in reduced {
            let dims = (inner.info.width, inner.info.height);
            if current_dims.is_some_and(|d| d != dims) {
                levels.push(std::mem::take(&mut current));
            }
            current_dims = Some(dims);
            current.push(inner);
        }
        if !current.is_empty() {
            levels.push(current);
        }
        for (i, lvl) in levels.iter().enumerate() {
            if lvl.len() != per_level {
                return Err(Error::InvalidFormat(format!(
                    "qptiff level {i} has {} image directories but the slide has {per_level} \
                     channels; the level/channel grouping would be misaligned",
                    lvl.len()
                )));
            }
            // A read gathers the channels of a level from its pages as one
            // size and one type of sample, so pages that are not are refused
            // here and not read as each other's.
            let shape = |page: &InnerLevel| (page.info.width, page.info.height, page.info.sample_type, page.info.axes.c.size);
            if let Some((c, page)) = lvl.iter().enumerate().find(|(_, page)| shape(page) != shape(&lvl[0])) {
                let told = |page: &InnerLevel| {
                    let info = &page.info;
                    format!("{}x{} of {} samples of {}", info.width, info.height, info.axes.c.size, info.sample_type)
                };
                return Err(Error::InvalidFormat(format!(
                    "qptiff level {i}: the page of channel {c} is {} and that of channel 0 is {}",
                    told(page),
                    told(&lvl[0])
                )));
            }
        }

        // ---- geometry -----------------------------------------------------
        let samples = levels[0][0].info.axes.c.size.max(1);
        let total_c = per_level as u32 * samples;
        // One channel is grey. The channels of several pages, and those of
        // a fluorescence slide, have no colour of their own, and the samples
        // of one other page are what that page says they are.
        let several = fluorescence || per_level > 1;
        let storage = if several { ChannelStorage::Planar } else { ChannelStorage::Interleaved };
        let photometric = match total_c {
            1 => Photometric::Grayscale,
            _ if several => Photometric::Multichannel,
            _ => levels[0][0].info.photometric,
        };
        let axes = Axes {
            z: AxisExtent::ABSENT,
            c: if total_c > 1 { AxisExtent::full(total_c) } else { AxisExtent::ABSENT },
            t: AxisExtent::ABSENT,
            dimension_order: DimensionOrder::default(),
        };
        let base_w = f64::from(levels[0][0].info.width.max(1));

        let wsi: Vec<Arc<dyn petunia_core::LevelBackend>> = levels
            .into_iter()
            .map(|planes| {
                let mut info = planes[0].info.clone();
                info.downsample = base_w / f64::from(info.width.max(1));
                info.channel_storage = storage;
                info.photometric = photometric;
                info.axes = axes;
                Arc::new(QptiffLevel { planes, info, samples }) as Arc<dyn petunia_core::LevelBackend>
            })
            .collect();

        let channels: Vec<ChannelDesc> = if samples == 1 {
            channel_names
                .iter()
                .zip(&channel_colors)
                .map(|(n, c)| ChannelDesc {
                    label: n.clone(),
                    color: *c,
                    window: None,
                    active: true,
                })
                .collect()
        } else {
            Vec::new()
        };

        let mut pyramids = vec![QptiffPyramid::new(ImageRole::Pyramid, "WSI", wsi, channels)];
        for (role, name, inner) in [
            (ImageRole::Macro, "Overview", overview),
            (ImageRole::Label, "Label", label),
            (ImageRole::Thumbnail, "Thumbnail", thumbnail),
        ] {
            if let Some(mut inner) = inner {
                inner.set_downsample(1.0);
                pyramids.push(QptiffPyramid::new(
                    role,
                    name,
                    vec![Arc::new(Level::new(inner)) as Arc<dyn petunia_core::LevelBackend>],
                    Vec::new(),
                ));
            }
        }
        let properties = build_properties(&base_qpi, &reader, ifd0, fluorescence, &channel_names);
        Ok(Scan { source, pyramids, properties })
    }
}

/// One qptiff image, either the WSI pyramid or a single-level associated image.
pub struct QptiffPyramid {
    desc: ImageDesc,
    levels: Vec<Arc<dyn petunia_core::LevelBackend>>,
    channels: Vec<ChannelDesc>,
}

impl QptiffPyramid {
    fn new(
        role: ImageRole,
        name: &str,
        levels: Vec<Arc<dyn petunia_core::LevelBackend>>,
        channels: Vec<ChannelDesc>,
    ) -> Self {
        let base = levels[0].info();
        let desc = ImageDesc {
            role,
            name: Some(name.to_string()),
            base_dimensions: (base.width, base.height),
            level_count: levels.len(),
            sample_type: base.sample_type,
            channel_storage: base.channel_storage,
            photometric: base.photometric,
            axes: base.axes,
        };
        QptiffPyramid { desc, levels, channels }
    }
}

/// One resolution, holding one decoder per channel, all the same size.
pub struct QptiffLevel {
    planes: Vec<InnerLevel>,
    info: LevelInfo,
    /// Samples inside one plane, 1 for fluorescence and 3 for brightfield RGB.
    samples: u32,
}

/// Core validates the `Selection` against `LevelInfo::axes` above the trait,
/// so this implementation repeats no axis checks.
///
/// There are no `t` or `z` arguments to honour, because qptiff declares both
/// axes absent, so every read is channels gathered from their planes.
impl LevelBackend for QptiffLevel {
    fn info(&self) -> &LevelInfo {
        self.level_info()
    }

    fn decode(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
    ) -> petunia_core::Result<petunia_core::Array> {
        petunia_tiff::read_pages(&self.plane_refs(), self.samples, sel.c, rect, layout)
    }

    fn decode_into(
        &self,
        rect: LevelRect,
        sel: petunia_core::Selection,
        layout: ChannelStorage,
        out: &mut [u8],
    ) -> Result<()> {
        petunia_tiff::read_pages_into(&self.plane_refs(), self.samples, sel.c, rect, layout, out)
    }

    fn prefetch(&self, tiles: &[(u32, u32)], sel: petunia_core::Selection) {
        let (first, end) = (sel.c.0 / self.samples, sel.c.1.div_ceil(self.samples));
        for plane in self.planes.iter().take(end as usize).skip(first as usize) {
            plane.prefetch_tiles(tiles);
        }
    }
}

impl QptiffLevel {
    pub(crate) fn level_info(&self) -> &LevelInfo {
        &self.info
    }

    fn plane_refs(&self) -> Vec<&InnerLevel> {
        self.planes.iter().collect()
    }
}

fn build_properties(
    qpi: &Qpi,
    reader: &TiffReader,
    ifd0: &Ifd,
    fluorescence: bool,
    channels: &[Option<String>],
) -> Metadata {
    let mut p = Metadata::new();
    p.insert(metadata::VENDOR, "akoya-qptiff");

    // Physical pixel size comes from the TIFF resolution tags rather than the
    // XML's `PixelSizeMicrons`. The two disagree slightly: the XML value is the
    // round number the operator configured and is identical across slides
    // scanned on different days, while the tag differs per file and is stored
    // at full rational precision. That is the calibration, so it wins. The
    // nominal value is kept as `qptiff.nominal_mpp` so the gap stays visible.
    let unit = ifd0
        .get(tags::RESOLUTION_UNIT)
        .and_then(|e| reader.entry_scalar_u32(e).ok())
        .unwrap_or(0) as u16;
    let mpp = |tag: u16| {
        ifd0.get(tag)
            .and_then(|e| reader.entry_rational_f64(e).ok())
            .and_then(|v| mpp_from_resolution(v, unit))
    };
    let (mx, my) = (mpp(tags::X_RESOLUTION), mpp(tags::Y_RESOLUTION));
    if let Some(v) = mx.or(qpi.nominal_mpp) {
        p.insert(metadata::MPP_X, v.to_string());
    }
    if let Some(v) = my.or(qpi.nominal_mpp) {
        p.insert(metadata::MPP_Y, v.to_string());
    }
    if let Some(v) = qpi.nominal_mpp {
        p.insert("qptiff.nominal_mpp", v.to_string());
    }
    if let Some(v) = qpi.objective_power() {
        p.insert(metadata::OBJECTIVE_POWER, v.to_string());
    }
    p.insert("qptiff.mode", if fluorescence { "fluorescence" } else { "brightfield" });
    for (i, name) in channels.iter().enumerate() {
        if let Some(n) = name {
            p.insert(format!("qptiff.channel_{i}"), n.clone());
        }
    }
    // Every top-level XML field, so nothing the vendor recorded is lost.
    for (k, v) in qpi.iter() {
        let key: String = k
            .chars()
            .map(|c| if c.is_whitespace() { '_' } else { c.to_ascii_lowercase() })
            .collect();
        p.insert(format!("qptiff.{key}"), v);
    }
    p
}

/// Microns per pixel from `XResolution`, kept only when it is a size a slide
/// scanner produces. An implausible value is absent, not passed on.
fn mpp_from_resolution(pixels_per_unit: f64, unit: u16) -> Option<f64> {
    petunia_tiff::mpp_from_resolution(pixels_per_unit, unit).filter(|mpp| (0.01..=10.0).contains(mpp))
}

impl Scan {
    /// This parse, as the user-facing [`petunia_core::Scan`].
    pub fn to_scan(&self) -> petunia_core::Scan {
        let images = self
            .pyramids
            .iter()
            .map(|p| petunia_core::ImageParts {
                desc: p.desc.clone(),
                levels: p.levels.iter().map(Arc::clone).collect(),
                channels: p.channels.clone(),
                icc_profile: None,
                default_plane: p.desc.middle_plane(),
            })
            .collect();
        petunia_core::Scan::from_parts(images, self.properties.clone(), 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolution_converts_and_range_checks() {
        // The corpus brightfield slide: 20044.37 px/cm.
        let v = mpp_from_resolution(20_044.370_009_287_217, 3).unwrap();
        assert!((v - 0.498_893).abs() < 1e-5, "{v}");
        // Inch-based, and the "no absolute unit" case.
        assert!(mpp_from_resolution(50_800.0, 2).is_some());
        assert_eq!(mpp_from_resolution(20_000.0, 1), None);
        // Implausible values are absent rather than fabricated.
        assert_eq!(mpp_from_resolution(1.0, 3), None, "10000 um/px is not a slide");
        assert_eq!(mpp_from_resolution(0.0, 3), None);
        assert_eq!(mpp_from_resolution(-5.0, 3), None);
    }

    /// A source that is not local, and keeps the ranges it is told of.
    struct Far {
        bytes: Vec<u8>,
        told: std::sync::Mutex<Vec<std::ops::Range<u64>>>,
    }

    impl petunia_core::Source for Far {
        fn len(&self) -> u64 {
            self.bytes.len() as u64
        }

        fn range(&self, offset: u64, len: usize) -> Result<std::borrow::Cow<'_, [u8]>> {
            Ok(self.bytes[offset as usize..][..len].into())
        }

        fn is_local(&self) -> bool {
            false
        }

        fn prefetch(&self, ranges: &[std::ops::Range<u64>]) {
            self.told.lock().unwrap().extend_from_slice(ranges);
        }
    }

    /// `n` pages of 8 x 8 grey pixels in four tiles, those of page `p` from
    /// [`tile`]`(p, 0)` on.
    fn pages(n: u32) -> (Arc<Far>, Vec<InnerLevel>) {
        let mut bytes = b"II*\0\x08\0\0\0".to_vec();
        for p in 0..n {
            let at = 8 + 512 * p;
            let entries = [(256, 1, 8), (257, 1, 8), (258, 1, 8), (262, 1, 1), (322, 1, 4), (323, 1, 4), (324, 4, at + 128), (325, 4, at + 144)];
            bytes.extend(8u16.to_le_bytes());
            for (tag, count, value) in entries {
                bytes.extend([u16::to_le_bytes(tag), 4u16.to_le_bytes()].concat());
                bytes.extend([u32::to_le_bytes(count), value.to_le_bytes()].concat());
            }
            bytes.extend(if p + 1 < n { at + 512 } else { 0 }.to_le_bytes());
            bytes.resize(at as usize + 128, 0);
            bytes.extend((0..4).flat_map(|i| (tile(p, i).start as u32).to_le_bytes()));
            bytes.extend([16u32; 4].iter().flat_map(|v| v.to_le_bytes()));
            bytes.resize(at as usize + 512, 0);
        }
        let far = Arc::new(Far { bytes, told: Default::default() });
        let source: Arc<dyn petunia_core::Source> = Arc::clone(&far) as _;
        let (reader, ifds) = petunia_tiff::TiffReader::from_source(Arc::clone(&source)).unwrap();
        let levels = ifds.iter().map(|ifd| InnerLevel::from_ifd(Arc::clone(&source), &reader, ifd).unwrap()).collect();
        (far, levels)
    }

    /// Where tile `i` of page `p` is.
    fn tile(p: u32, i: u32) -> std::ops::Range<u64> {
        let at = u64::from(8 + 512 * p + 192 + 16 * i);
        at..at + 16
    }

    /// A walk over a slide that is far away says which tiles it will read, of
    /// the channels it reads.
    #[test]
    fn a_walk_says_which_tiles_of_its_channels_come_next() {
        let (far, planes) = pages(3);
        let info = LevelInfo { axes: Axes { c: AxisExtent::of(3), ..Axes::default() }, ..planes[0].info.clone() };
        let level = QptiffLevel { planes, info, samples: 1 };
        for (c, on) in [((0, 3), 0..3), ((1, 3), 1..3), ((1, 2), 1..2)] {
            level.prefetch(&[(1, 0), (0, 1)], petunia_core::Selection { plane: petunia_core::Plane::ZERO, c });
            let want: Vec<_> = on.flat_map(|p| [tile(p, 1), tile(p, 2)]).collect();
            assert_eq!(std::mem::take(&mut *far.told.lock().unwrap()), want, "channels {c:?}");
        }
    }

    /// A page of a crafted slide, with what its description calls it, its
    /// size, the bits and the count of its samples and what they mean.
    #[derive(Clone, Copy)]
    struct Page {
        kind: &'static str,
        name: Option<&'static str>,
        size: (u32, u32),
        bits: u32,
        samples: u32,
        photometric: u32,
    }

    const DAPI: Page = Page { kind: "FullResolution", name: Some("DAPI"), size: (6, 4), bits: 8, samples: 1, photometric: 1 };

    impl Page {
        /// The sample at `(x, y)` of channel `c` of page `p`.
        fn sample(p: usize, x: u32, y: u32, c: u32) -> u8 {
            (40 * p as u32 + 7 * x + 30 * y + 3 * c) as u8
        }
    }

    /// A slide of `pages`, each one strip of samples that are not compressed.
    fn slide(pages: &[Page]) -> Result<petunia_core::Scan> {
        let mut out = b"II*\0\0\0\0\0".to_vec();
        let mut link = 4;
        for (p, page) in pages.iter().enumerate() {
            let (w, h) = page.size;
            let name = page.name.map(|n| format!("<Name>{n}</Name>")).unwrap_or_default();
            let text = format!(
                "<?xml version=\"1.0\"?><PerkinElmer-QPI-ImageDescription><ImageType>{}</ImageType>{name}</PerkinElmer-QPI-ImageDescription>\0",
                page.kind
            );
            let (text_at, text_len) = (out.len() as u32, text.len() as u32);
            out.extend_from_slice(text.as_bytes());
            let data_at = out.len() as u32;
            for (y, x, c) in (0..h).flat_map(|y| (0..w).flat_map(move |x| (0..page.samples).map(move |c| (y, x, c)))) {
                out.push(Page::sample(p, x, y, c));
                out.resize(out.len() + (page.bits / 8) as usize - 1, 0);
            }
            let data_len = out.len() as u32 - data_at;
            let entries = [
                (256, 4, 1, w),
                (257, 4, 1, h),
                (258, 4, 1, page.bits),
                (259, 4, 1, 1),
                (262, 4, 1, page.photometric),
                (270, 2, text_len, text_at),
                (273, 4, 1, data_at),
                (277, 4, 1, page.samples),
                (278, 4, 1, h),
                (279, 4, 1, data_len),
            ];
            let at = out.len() as u32;
            out[link..link + 4].copy_from_slice(&at.to_le_bytes());
            out.extend((entries.len() as u16).to_le_bytes());
            for (tag, kind, count, value) in entries {
                out.extend([u16::to_le_bytes(tag), u16::to_le_bytes(kind)].concat());
                out.extend([u32::to_le_bytes(count), u32::to_le_bytes(value)].concat());
            }
            link = out.len();
            out.extend(0u32.to_le_bytes());
        }
        Ok(Scan::from_source(Arc::new(petunia_core::MemSource::new(out)))?.to_scan())
    }

    /// The channels of a slide are its pages in turn.
    #[test]
    fn the_pages_of_a_level_are_its_channels() {
        let scan = slide(&[DAPI, Page { name: Some("FITC"), ..DAPI }, Page { name: Some("Cy5"), ..DAPI }]).unwrap();
        let image = &scan.images()[0];
        let level = image.level_info(0).unwrap();
        assert_eq!((image.axes().c.size, level.photometric, level.channel_storage), (3, Photometric::Multichannel, ChannelStorage::Planar));
        let got = image.read(petunia_core::Region::at(0, 0).size(6, 4).interleaved()).unwrap();
        let want: Vec<u8> = (0..4).flat_map(|y| (0..6).flat_map(move |x| (0..3).map(move |p| Page::sample(p, x, y, 0)))).collect();
        assert!(got.as_slice() == want);
    }

    /// Pages that differ in size, in the type of their samples or in how
    /// many a pixel has are not the channels of one image.
    #[test]
    fn pages_that_differ_are_not_one_level() {
        for (other, what) in [
            (Page { size: (5, 4), ..DAPI }, "5x4"),
            (Page { size: (6, 3), ..DAPI }, "6x3"),
            (Page { bits: 16, ..DAPI }, "uint16"),
            (Page { samples: 3, ..DAPI }, "3 samples"),
        ] {
            for pages in [[DAPI, other], [other, DAPI]] {
                let err = slide(&pages).err().unwrap_or_else(|| panic!("{what} opened")).to_string();
                assert!(matches!(slide(&pages), Err(Error::InvalidFormat(_))), "{err}");
                assert!(err.contains("qptiff level 0") && err.contains(what), "{what}: {err}");
            }
        }
        // The pages of a smaller level, which are told apart by their size.
        let small = Page { kind: "ReducedResolution", size: (3, 2), ..DAPI };
        assert!(slide(&[DAPI, DAPI, small, small]).is_ok());
        let err = slide(&[DAPI, DAPI, small, Page { bits: 16, ..small }]).err().unwrap().to_string();
        assert!(err.contains("qptiff level 1") && err.contains("uint16"), "{err}");
    }

    /// An image of one page is what that page's samples are, and one channel
    /// is grey whatever the slide is.
    #[test]
    fn an_image_of_one_page_is_what_its_samples_are() {
        let colour = Page { name: None, samples: 3, photometric: 2, ..DAPI };
        for (page, photometric, storage, channels) in [
            (colour, Photometric::Rgb, ChannelStorage::Interleaved, 3),
            // Three samples that are not red, green and blue.
            (Page { photometric: 1, ..colour }, Photometric::Multichannel, ChannelStorage::Interleaved, 3),
            (Page { samples: 1, photometric: 1, ..colour }, Photometric::Grayscale, ChannelStorage::Interleaved, 1),
            // One channel of a fluorescence slide.
            (DAPI, Photometric::Grayscale, ChannelStorage::Planar, 1),
        ] {
            let scan = slide(&[page]).unwrap();
            let image = &scan.images()[0];
            let level = image.level_info(0).unwrap();
            assert_eq!((level.photometric, level.channel_storage, image.axes().c.size), (photometric, storage, channels));
            let got = image.read(petunia_core::Region::at(0, 0).size(6, 4).interleaved()).unwrap();
            let want: Vec<u8> = (0..4).flat_map(|y| (0..6).flat_map(move |x| (0..channels).map(move |c| Page::sample(0, x, y, c)))).collect();
            assert!(got.as_slice() == want);
        }
    }
}
