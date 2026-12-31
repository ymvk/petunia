// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! [`Scan`] for SCN slides.
//!
//! Unlike single-image readers, SCN slides can carry multiple main-image
//! ROIs. petunia-scn exposes each as a separate [`petunia_core::Image`] on
//! the `Scan` it builds, with axes reflecting the real
//! channel structure. Brightfield gives `axes.c = Full(3)`, `Interleaved` and
//! `Rgb`, while fluorescence gives `axes.c = Full(N)`, `Planar` and
//! `Multichannel`, with one IFD per channel decoded independently.

use std::path::Path;
use std::sync::Arc;

use petunia_core::cache::Releasable;
use petunia_core::{Array, Axes, AxisExtent, ChannelDesc, ChannelStorage, ImageDesc, ImageRole, LevelInfo, Photometric, Metadata, SampleType};

use petunia_core::ImageParts;
use petunia_tiff::InnerLevel;
use crate::descriptor::{parse as parse_descriptor, ScnDescriptor};
use crate::error::{Error, Result};
use crate::level::ScnLevel;
use crate::series::{Catalog, Macro, Series};
use crate::tiff::{tags, Ifd, TiffReader};
use crate::tile::decoder;


/// Opened SCN slide.
///
/// Builds a [`petunia_core::Scan`] with one image per main-image ROI +
/// role-tagged macro associated images.
pub struct Scan {
    series_pyramids: Vec<SeriesPyramid>,
    macro_pyramids: Vec<MacroPyramid>,
    properties: Metadata,
}

struct SeriesPyramid {
    desc: ImageDesc,
    levels: Vec<Arc<ScnLevel>>,
    /// Raw embedded ICC profile (TIFF tag 34675) from the base
    /// full-resolution IFD of this main-image ROI, if present.
    icc: Option<petunia_core::IccProfile>,
    /// One per stored channel on a fluorescence series, empty otherwise.
    /// See [`channel_descs`].
    channels: Vec<ChannelDesc>,
}

struct MacroPyramid {
    desc: ImageDesc,
    level: Arc<MacroLevel>,
}

/// Lazy-decoded macro overview level.
///
/// The decoded image is cached after the first read so subsequent crops are
/// zero-extra-decode, until the level is released.
struct MacroLevel {
    info: LevelInfo,
    reader: Arc<TiffReader>,
    ifds: Arc<Vec<Ifd>>,
    macro_meta: Macro,
    cached: Releasable<Array>,
}

impl MacroLevel {
    /// The level of the macro image `macro_meta`. Its size, its samples and
    /// what they mean are what the decoder of its page says of them, from the
    /// page's tags, so that a read returns what the level says it holds. The
    /// decoder itself is made when the image is read.
    fn new(
        reader: Arc<TiffReader>,
        ifds: Arc<Vec<Ifd>>,
        macro_meta: Macro,
    ) -> Self {
        let page = ifds.get(macro_meta.highest_resolution_ifd as usize).and_then(|ifd| InnerLevel::describe(&reader, ifd).ok());
        let info = match page {
            Some(page) => LevelInfo {
                tile_width: page.width,
                tile_height: page.height,
                // The image is decoded whole and kept as pixels.
                channel_storage: ChannelStorage::Interleaved,
                ..page
            },
            // A page that says nothing usable is an error when it is read,
            // not when the slide opens. Until then it is the image the
            // descriptor names.
            None => LevelInfo {
                width: macro_meta.width,
                height: macro_meta.height,
                tile_width: macro_meta.width,
                tile_height: macro_meta.height,
                downsample: 1.0,
                sample_type: SampleType::U8,
                channel_storage: ChannelStorage::Interleaved,
                photometric: Photometric::Rgb,
                axes: Axes { c: AxisExtent::of(3), ..Axes::default() },
            },
        };
        Self { info, reader, ifds, macro_meta, cached: Releasable::new() }
    }

    fn decoded(&self) -> Result<Arc<Array>> {
        self.cached.get_or_try_init(|| self.decode_macro())
    }

    fn decode_macro(&self) -> Result<Array> {
        let m = &self.macro_meta;
        let target = self.ifds.get(m.highest_resolution_ifd as usize).ok_or_else(|| {
            Error::InvalidFormat(format!(
                "SCN macro: IFD index {} out of range ({} IFDs)",
                m.highest_resolution_ifd,
                self.ifds.len()
            ))
        })?;
        decoder(&self.reader, target)?.decode_whole()
    }
}

/// Native `LevelBackend` for associated images.
///
/// `decode` *is* this level's decode, and it carries no axis checks. Core runs
/// those once against `LevelInfo::axes` above the trait.
impl petunia_core::LevelBackend for MacroLevel {
    fn info(&self) -> &petunia_core::LevelInfo {
        self.level_info()
    }

    fn decode(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
    ) -> petunia_core::Result<petunia_core::Array> {
        let c = sel.c;
        let (y, x) = ((rect.y0, rect.y1), (rect.x0, rect.x1));
        self.info.check_region((y.0, y.1), (x.0, x.1))?;
        let full = self.decoded()?;
        Ok(full.crop(x.0, y.0, x.1 - x.0, y.1 - y.0)?.select_channels(c.0, c.1)?.to_layout(layout))
    }

    fn release(&self) {
        self.cached.release();
    }
}

impl MacroLevel {
    pub(crate) fn level_info(&self) -> &LevelInfo {
        &self.info
    }

}

impl Scan {
    /// Open an SCN file (`.scn` BigTIFF) and parse the Leica XML descriptor.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let (reader, ifds) = TiffReader::open(path)?;
        Self::build(reader, ifds, path)
    }

    /// Parse an SCN over an already-open [`petunia_core::Source`], such as an
    /// in-memory buffer, a ranged HTTP source, or another byte-range provider.
    ///
    /// [`Scan::open`] is this over the file ([`petunia_core::source::open_file`]).
    ///
    /// `name` is recorded as the `scn.path` property and is otherwise unused,
    /// so a caller with no filesystem path can pass anything descriptive
    /// (a URL, say) or an empty path.
    pub fn from_source(source: Arc<dyn petunia_core::Source>, name: &Path) -> Result<Self> {
        let (reader, ifds) = TiffReader::from_source(source)?;
        Self::build(reader, ifds, name)
    }

    fn build(reader: TiffReader, ifds: Vec<Ifd>, path: &Path) -> Result<Self> {
        let descriptor = read_descriptor(&reader, &ifds)?;
        let catalog = Catalog::build(&descriptor, &reader, &ifds)?;

        let reader = Arc::new(reader);
        let ifds = Arc::new(ifds);

        let mut image_descs: Vec<ImageDesc> = Vec::with_capacity(
            catalog.series.len() + catalog.macros.len(),
        );
        let mut series_pyramids: Vec<SeriesPyramid> = Vec::with_capacity(catalog.series.len());

        for series in &catalog.series {
            let pyramid = SeriesPyramid::build(&reader, &ifds, series)?;
            image_descs.push(pyramid.desc.clone());
            series_pyramids.push(pyramid);
        }

        let mut macro_pyramids: Vec<MacroPyramid> = Vec::with_capacity(catalog.macros.len());
        for m in &catalog.macros {
            let level = MacroLevel::new(Arc::clone(&reader), Arc::clone(&ifds), m.clone());
            let desc = ImageDesc {
                role: ImageRole::Macro,
                name: m.name.clone(),
                base_dimensions: (level.info.width, level.info.height),
                level_count: 1,
                sample_type: level.info.sample_type,
                channel_storage: level.info.channel_storage,
                photometric: level.info.photometric,
                axes: level.info.axes,
            };
            image_descs.push(desc.clone());
            macro_pyramids.push(MacroPyramid { desc, level: Arc::new(level) });
        }

        let properties = build_root_properties(&descriptor, &catalog, path);

        Ok(Scan {
            series_pyramids,
            macro_pyramids,
            properties,
        })
    }

    /// Number of main-image series (real spatial ROIs).
    ///
    /// Convenience accessor; equivalent to counting `images()` entries with
    /// role `ImageRole::Pyramid`.
    pub fn main_image_count(&self) -> usize {
        self.series_pyramids.len()
    }
}

impl Scan {
    /// This parse, as the user-facing [`petunia_core::Scan`].
    ///
    /// `image_descs` is built series-first then macros, so the two lists are
    /// concatenated in that order to keep image indices stable.
    pub fn to_scan(&self) -> petunia_core::Scan {
        let mut images =
            Vec::with_capacity(self.series_pyramids.len() + self.macro_pyramids.len());
        for p in &self.series_pyramids {
            images.push(ImageParts {
                desc: p.desc.clone(),
                levels: p
                    .levels
                    .iter()
                    .map(|l| Arc::clone(l) as Arc<dyn petunia_core::LevelBackend>)
                    .collect(),
                channels: p.channels.clone(),
                icc_profile: p.icc.clone(),
                default_plane: p.desc.middle_plane(),
            });
        }
        for m in &self.macro_pyramids {
            images.push(ImageParts {
                desc: m.desc.clone(),
                levels: vec![Arc::clone(&m.level) as Arc<dyn petunia_core::LevelBackend>],
                channels: Vec::new(),
                icc_profile: None,
                default_plane: m.desc.middle_plane(),
            });
        }
        petunia_core::Scan::from_parts(images, self.properties.clone(), 0)
    }
}

impl SeriesPyramid {
    fn build(
        reader: &TiffReader,
        ifds: &[Ifd],
        series: &Series,
    ) -> Result<Self> {
        if series.levels.is_empty() {
            return Err(Error::InvalidFormat("SCN series has no levels".into()));
        }
        // The scale of a level is that of its pages, whose width is never
        // zero, and not of the widths the descriptor gives.
        let mut levels: Vec<Arc<ScnLevel>> = Vec::with_capacity(series.levels.len());
        let mut base_width = 0;
        for lvl in &series.levels {
            let mut level = ScnLevel::build(reader, ifds, lvl, series, 1.0)?;
            let width = level.level_info().width;
            if levels.is_empty() {
                base_width = width;
            }
            level.set_downsample(f64::from(base_width) / f64::from(width));
            levels.push(Arc::new(level));
        }
        let base_info = levels[0].level_info();
        let desc = ImageDesc {
            role: ImageRole::Pyramid,
            name: series.name.clone(),
            base_dimensions: (base_info.width, base_info.height),
            level_count: levels.len(),
            sample_type: base_info.sample_type,
            channel_storage: base_info.channel_storage,
            photometric: base_info.photometric,
            axes: base_info.axes,
        };
        let icc = extract_icc(reader, ifds, series)?;
        let channels = channel_descs(series, desc.axes.c.size);
        Ok(SeriesPyramid { desc, levels, icc, channels })
    }
}

/// What `<channelSettings>` says about each stored channel.
///
/// Empty for brightfield, which declares none. Its three samples are red, green
/// and blue by the chunky layout, and [`Photometric`] states that. Empty too
/// when the entry count does not match the stored channel count, because
/// indexing a short list by channel labels a fluorophore with its neighbour's
/// name.
///
/// The `index` attribute is the channel it describes, so the entries are placed
/// by it rather than by their order in the file.
fn channel_descs(series: &Series, total_c: u32) -> Vec<ChannelDesc> {
    let settings = &series.channel_settings;
    if settings.is_empty() || settings.len() != total_c as usize {
        return Vec::new();
    }
    // `active: true` rather than a derived default: a channel the scanner
    // measured is one it meant to be shown.
    let unstated = ChannelDesc { label: None, color: None, window: None, active: true };
    let mut out = vec![unstated; settings.len()];
    for ch in settings {
        if let Some(slot) = out.get_mut(ch.index as usize) {
            *slot = ChannelDesc {
                label: ch.name.clone(),
                color: ch.rgb.as_deref().and_then(parse_rgb_hex),
                window: None,
                active: true,
            };
        }
    }
    out
}

/// Parse the `rgb="00FF00"` attribute into RGB.
///
/// Six hex digits with no `#`, which is how Leica writes it.
fn parse_rgb_hex(s: &str) -> Option<[u8; 3]> {
    let s = s.trim().strip_prefix('#').unwrap_or(s.trim());
    // Six bytes that are not six characters cannot be cut in pairs, and a
    // pair that starts with a sign parses as a number.
    if s.len() != 6 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let byte = |i: usize| u8::from_str_radix(&s[i..i + 2], 16).ok();
    Some([byte(0)?, byte(2)?, byte(4)?])
}

/// Extract the embedded ICC color profile (TIFF tag 34675) for a main-image
/// ROI, if present.
///
/// Leica stores it on the base full-resolution IFD. The SCN IFD layout is
/// per-level, and per-channel for fluorescence, so this scans the series' IFDs
/// from base to coarse and returns the first that carries the tag. The base
/// full-resolution IFDs are visited first, matching where the profile lives.
fn extract_icc(
    reader: &TiffReader,
    ifds: &[Ifd],
    series: &Series,
) -> Result<Option<petunia_core::IccProfile>> {
    for level in &series.levels {
        for &ifd_idx in &level.ifds {
            if let Some(ifd) = ifds.get(ifd_idx as usize)
                && let Some(entry) = ifd.get(tags::INTER_COLOR_PROFILE)
            {
                return Ok(Some(reader.entry_profile(entry)?));
            }
        }
    }
    Ok(None)
}

fn build_root_properties(
    descriptor: &ScnDescriptor,
    catalog: &Catalog,
    path: &Path,
) -> Metadata {
    use petunia_core::metadata as kp;
    let mut meta = Metadata::new();
    meta.insert(kp::VENDOR, "leica");
    meta.insert("scn.path", path.display().to_string());

    if let Some(name) = &descriptor.collection.name {
        meta.insert("leica.collection-name", name.clone());
    }
    if let Some(uuid) = &descriptor.collection.uuid {
        meta.insert("leica.collection-uuid", uuid.clone());
    }
    if let Some(barcode) = &descriptor.collection.barcode {
        meta.insert("leica.barcode", barcode.clone());
    }

    // Mirror per-series fields from the *first* series (closest match to
    // the old single-Slide properties shape).
    if let Some(series) = catalog.series.first() {
        if let Some(power) = series.objective {
            meta.insert(kp::OBJECTIVE_POWER, format!("{power}"));
            meta.insert("leica.objective", format!("{power}"));
        }
        if let Some(na) = series.numerical_aperture {
            meta.insert("leica.aperture", format!("{na}"));
        }
        if let Some(src) = &series.illumination_source {
            meta.insert("leica.illumination-source", src.clone());
        }
        if let Some(d) = &series.creation_date {
            meta.insert("leica.creation-date", d.clone());
        }
        if let Some(m) = &series.device_model {
            meta.insert("leica.device-model", m.clone());
        }
        if let Some(v) = &series.device_version {
            meta.insert("leica.device-version", v.clone());
        }
        if let Some(name) = &series.name {
            meta.insert("leica.image-name", name.clone());
        }
        if let Some(level0) = series.levels.first() {
            if level0.width > 0 {
                let mpp_x = series.view.size_x_nm as f64 / (1000.0 * level0.width as f64);
                meta.insert(kp::MPP_X, format!("{mpp_x}"));
            }
            if level0.height > 0 {
                let mpp_y = series.view.size_y_nm as f64 / (1000.0 * level0.height as f64);
                meta.insert(kp::MPP_Y, format!("{mpp_y}"));
            }
        }
        // `spacingZ` is the scanner's focus step and is written whether or
        // not more than one plane was kept - two of the three fixtures in
        // the tree carry `spacingZ="400"` on a single-plane image. It only
        // describes a distance *between planes* once there are planes to be
        // between, so it is reported as `mpp_z` only then; publishing it for
        // a single-plane scan would assert a Z geometry the file does not
        // have.
        if series.focal_planes > 1 && series.view.spacing_z_nm > 0 {
            let mpp_z = series.view.spacing_z_nm as f64 / 1000.0;
            meta.insert(kp::MPP_Z, format!("{mpp_z}"));
        }
        // Kept under a vendor key regardless, since it is real metadata even
        // when it is not a plane spacing.
        if series.view.spacing_z_nm != 0 {
            meta.insert(
                "leica.spacing-z-nm",
                format!("{}", series.view.spacing_z_nm),
            );
        }
        for (i, ch) in series.channel_settings.iter().enumerate() {
            if let Some(name) = &ch.name {
                meta.insert(format!("leica.channel{i}.name"), name.clone());
            }
            if let Some(rgb) = &ch.rgb {
                meta.insert(format!("leica.channel{i}.rgb"), rgb.clone());
            }
        }
    }

    meta.insert("scn.main-image-count", format!("{}", catalog.series.len()));
    meta.insert("scn.macro-count", format!("{}", catalog.macros.len()));
    meta
}

fn read_descriptor(reader: &TiffReader, ifds: &[Ifd]) -> Result<ScnDescriptor> {
    let ifd0 = ifds
        .first()
        .ok_or_else(|| Error::InvalidFormat("SCN: file has no IFDs".into()))?;
    let entry = ifd0
        .get(tags::IMAGE_DESCRIPTION)
        .ok_or_else(|| Error::InvalidFormat("SCN: IFD0 missing ImageDescription".into()))?;
    let xml = reader.entry_ascii(entry)?;
    parse_descriptor(&xml)
}

#[cfg(test)]
mod tests {
    use super::*;
    use petunia_core::LevelRect;

    #[test]
    fn a_colour_that_is_not_six_hex_digits_is_no_colour() {
        assert_eq!(parse_rgb_hex("00FF7f"), Some([0, 255, 127]));
        assert_eq!(parse_rgb_hex(" #00FF7F "), Some([0, 255, 127]));
        // The last two are six bytes, with a character across a pair's edge.
        // A sign is not a digit, though a number may start with one.
        for bad in ["", "00FF", "00FF000", "00GG00", "000\u{435}F", "\u{FFFD}\u{FFFD}", "+A+B+C", "-0-0-0", "+00000"] {
            assert_eq!(parse_rgb_hex(bad), None, "{bad:?}");
        }
    }

    /// How a test stores its samples, `bits` and `channels` a pixel.
    #[derive(Debug, Clone, Copy)]
    struct Store {
        big: bool,
        compression: u16,
        photometric: u32,
        predictor: u32,
        channels: u32,
        bits: u32,
    }

    const RGB8: Store = Store { big: false, compression: tags::COMP_LZW, photometric: 2, predictor: 1, channels: 3, bits: 8 };
    const WIDTH: u32 = 11;
    const HEIGHT: u32 = 7;

    impl Store {
        /// The samples `px`, 4 pixels a row, as the file holds them.
        fn put(&self, px: &[u16]) -> Vec<u8> {
            let max = if self.bits == 8 { 0xFF } else { 0xFFFF };
            let mut px: Vec<u16> = px.iter().map(|&v| if self.photometric == 0 { max - v } else { v }).collect();
            let n = self.channels as usize;
            if self.predictor == 2 {
                for row in px.chunks_mut(4 * n) {
                    for i in (n..row.len()).rev() {
                        row[i] = row[i].wrapping_sub(row[i - n]) & max;
                    }
                }
            }
            let bytes: Vec<u8> = match (self.bits, self.big) {
                (8, _) => px.iter().map(|&v| v as u8).collect(),
                (_, true) => px.iter().flat_map(|v| v.to_be_bytes()).collect(),
                (_, false) => px.iter().flat_map(|v| v.to_le_bytes()).collect(),
            };
            match self.compression {
                tags::COMP_LZW => petunia_codec::lzw::encode_tiff(&bytes).unwrap(),
                tags::COMP_DEFLATE | tags::COMP_DEFLATE_OLD => petunia_codec::deflate::compress_zlib(&bytes, 6),
                _ => bytes,
            }
        }

        /// A picture whose samples rise along a row, with both bytes in use.
        fn sample(&self, x: u32, y: u32, c: u32) -> u16 {
            let v = 1000 + 700 * x + 90 * y + 13 * c;
            if self.bits == 8 { (v / 64) as u8 as u16 } else { v as u16 }
        }

        /// The pixels of a region, in this machine's byte order.
        fn want(&self, r: LevelRect) -> Vec<u8> {
            let mut out = Vec::new();
            for (y, x, c) in (r.y0..r.y1).flat_map(|y| (r.x0..r.x1).flat_map(move |x| (0..self.channels).map(move |c| (y, x, c)))) {
                let v = self.sample(x, y, c);
                if self.bits == 8 { out.push(v as u8) } else { out.extend_from_slice(&v.to_ne_bytes()) }
            }
            out
        }

        /// A page of the picture in tiles of 4 x 4 appended to `out`, with
        /// `more` tags. The offset of its directory is written at `link`, and
        /// that of the next one's place is returned.
        fn page(&self, out: &mut Vec<u8>, link: usize, text: &str, more: &[(u16, u32)]) -> usize {
            let two = |v: u16| if self.big { v.to_be_bytes() } else { v.to_le_bytes() };
            let four = |v: u32| if self.big { v.to_be_bytes() } else { v.to_le_bytes() };
            let (mut offsets, mut counts) = (Vec::new(), Vec::new());
            for (x, y) in (0..HEIGHT.div_ceil(4)).flat_map(|r| (0..WIDTH.div_ceil(4)).map(move |c| (c * 4, r * 4))) {
                let px: Vec<u16> = (y..y + 4).flat_map(|y| (x..x + 4).flat_map(move |x| (0..self.channels).map(move |c| self.sample(x, y, c)))).collect();
                let tile = self.put(&px);
                offsets.extend_from_slice(&four(out.len() as u32));
                counts.extend_from_slice(&four(tile.len() as u32));
                out.extend_from_slice(&tile);
            }
            let mut entries: Vec<(u16, u16, u32, u32)> = [
                (tags::IMAGE_WIDTH, WIDTH),
                (tags::IMAGE_LENGTH, HEIGHT),
                (tags::BITS_PER_SAMPLE, self.bits),
                (tags::COMPRESSION, self.compression.into()),
                (tags::PHOTOMETRIC, self.photometric),
                (tags::SAMPLES_PER_PIXEL, self.channels),
                (tags::PREDICTOR, self.predictor),
                (tags::TILE_WIDTH, 4),
                (tags::TILE_LENGTH, 4),
            ]
            .iter()
            .chain(more)
            .map(|&(tag, v)| (tag, 4, 1, v))
            .collect();
            let arrays = [(tags::TILE_OFFSETS, 4, &offsets[..]), (tags::TILE_BYTE_COUNTS, 4, &counts), (tags::IMAGE_DESCRIPTION, 2, text.as_bytes())];
            for (tag, kind, bytes) in arrays {
                entries.push((tag, kind, (bytes.len() / if kind == 4 { 4 } else { 1 }) as u32, out.len() as u32));
                out.extend_from_slice(bytes);
            }
            entries.sort_unstable();
            let at = four(out.len() as u32);
            out[link..link + 4].copy_from_slice(&at);
            out.extend_from_slice(&two(entries.len() as u16));
            for (tag, kind, count, value) in entries {
                out.extend_from_slice(&[&two(tag)[..], &two(kind), &four(count), &four(value)].concat());
            }
            out.extend_from_slice(&four(0));
            out.len() - 4
        }

        /// A slide whose image is one page of the picture and whose macro
        /// image is another, each with `more` tags of its own.
        fn slide(&self, more: [&[(u16, u32)]; 2]) -> Result<petunia_core::Scan> {
            let size = format!(r#"sizeX="{WIDTH}" sizeY="{HEIGHT}""#);
            self.described(&[(500, &[(&size, 0)]), (1000, &[(&size, 1)])], more)
        }

        /// A slide of two pages of the picture, each with `more` tags of its
        /// own, whose descriptor names `images`. An image is the width of
        /// its view, which is 1000 for a macro image, and its levels, each
        /// the size the descriptor gives it and the page it is stored in.
        fn described(&self, images: &[(u32, &[(&str, u32)])], more: [&[(u16, u32)]; 2]) -> Result<petunia_core::Scan> {
            let image = |&(nm, levels): &(u32, &[(&str, u32)])| {
                let levels: String = levels.iter().enumerate().map(|(r, (size, ifd))| format!(r#"<dimension {size} r="{r}" ifd="{ifd}"/>"#)).collect();
                format!(
                    r#"<image><pixels sizeX="{WIDTH}" sizeY="{HEIGHT}">{levels}</pixels><view sizeX="{nm}" sizeY="{nm}" offsetX="0" offsetY="0" spacingZ="0"/></image>"#
                )
            };
            let xml = format!(
                r#"<?xml version="1.0"?><scn xmlns="http://www.leica-microsystems.com/scn/2010/10/01"><collection sizeX="1000" sizeY="1000">{}</collection></scn>"#,
                images.iter().map(image).collect::<String>()
            );
            let mut out = if self.big { b"MM\0*\0\0\0\0".to_vec() } else { b"II*\0\0\0\0\0".to_vec() };
            let link = self.page(&mut out, 4, &format!("{xml}\0"), more[0]);
            self.page(&mut out, link, "macro\0", more[1]);
            Ok(Scan::from_source(Arc::new(petunia_core::MemSource::new(out)), Path::new("crafted"))?.to_scan())
        }
    }

    fn read(image: &petunia_core::Image, r: LevelRect) -> Result<Array> {
        image.read(petunia_core::Region::at(r.x0, r.y0).size(r.width(), r.height()).interleaved())
    }

    /// Samples stored as differences, in either byte order or with zero as
    /// white come back as the pixels they stand for, from the image and from
    /// the macro image, which says of itself what its page holds.
    #[test]
    fn stored_samples_come_back_as_pixels() {
        let rects = [LevelRect::new(0, 0, WIDTH, HEIGHT), LevelRect::new(3, 1, 10, 6), LevelRect::new(8, 4, 11, 7)];
        let mut seen = 0;
        for (channels, bits, photometric) in [(3, 8, 2), (3, 16, 2), (1, 8, 1), (1, 8, 0), (1, 16, 1), (1, 16, 0)] {
            for (big, predictor) in [(false, 1), (false, 2), (true, 1), (true, 2)] {
                for compression in [tags::COMP_NONE, tags::COMP_LZW, tags::COMP_DEFLATE, tags::COMP_DEFLATE_OLD] {
                    let store = Store { big, compression, photometric, predictor, channels, bits };
                    let scan = store.slide([&[]; 2]).unwrap();
                    assert_eq!(scan.images().iter().map(|i| i.role()).collect::<Vec<_>>(), [ImageRole::Pyramid, ImageRole::Macro]);
                    for image in scan.images() {
                        assert_eq!((image.axes().c.size, image.sample_type().bytes() as u32 * 8), (channels, bits), "{store:?}");
                        assert_eq!(image.level_info(0).unwrap().photometric, Photometric::from_samples(channels));
                        for r in rects {
                            let got = read(image, r).unwrap();
                            assert_eq!((got.channels(), got.sample_type()), (channels, image.sample_type()));
                            assert!(got.as_slice() == store.want(r), "{:?}, {r:?} of {store:?}", image.role());
                        }
                    }
                    seen += 1;
                }
            }
        }
        assert_eq!(seen, 96);
    }

    /// A palette page is one channel, whose samples come back as stored.
    #[test]
    fn a_palette_page_reads_as_its_samples() {
        let whole = LevelRect::new(0, 0, WIDTH, HEIGHT);
        let store = Store { channels: 1, photometric: 3, ..RGB8 };
        let scan = store.slide([&[]; 2]).unwrap();
        for image in scan.images() {
            assert!(read(image, whole).unwrap().as_slice() == store.want(whole));
        }
    }

    /// A slide opens when only its macro image does not read, and says why when
    /// that is read.
    #[test]
    fn a_macro_that_does_not_read_leaves_the_slide() {
        let whole = LevelRect::new(0, 0, WIDTH, HEIGHT);
        let scan = RGB8.slide([&[], &[(tags::SAMPLE_FORMAT, 9)]]).unwrap();
        assert!(read(&scan.images()[0], whole).unwrap().as_slice() == RGB8.want(whole));
        let err = read(&scan.images()[1], whole).unwrap_err();
        assert!(err.to_string().contains("SampleFormat=9"), "{err}");
        // One channel is stored the same either way.
        let grey = Store { channels: 1, photometric: 1, ..RGB8 };
        let scan = grey.slide([&[(tags::PLANAR_CONFIG, 2)]; 2]).unwrap();
        assert!(read(&scan.images()[1], whole).unwrap().as_slice() == grey.want(whole));
    }

    /// A macro image is the size and the samples of its page, whatever the
    /// descriptor says of them, so that a read returns what the image says
    /// it holds.
    #[test]
    fn a_macro_is_what_its_page_holds() {
        let size = format!(r#"sizeX="{WIDTH}" sizeY="{HEIGHT}""#);
        let whole = LevelRect::new(0, 0, WIDTH, HEIGHT);
        for told in [r#"sizeX="20" sizeY="9""#, r#"sizeX="5" sizeY="3""#, ""] {
            let scan = RGB8.described(&[(500, &[(&size, 0)]), (1000, &[(told, 1)])], [&[]; 2]).unwrap();
            let image = &scan.images()[1];
            assert_eq!((image.role(), image.dimensions()), (ImageRole::Macro, (WIDTH, HEIGHT)), "{told}");
            let level = image.level_info(0).unwrap();
            assert_eq!((level.width, level.height, level.tile_width, level.tile_height), (WIDTH, HEIGHT, WIDTH, HEIGHT));
            assert!(read(image, whole).unwrap().as_slice() == RGB8.want(whole), "{told}");
        }
        // Four samples of a pixel, which are not the three a macro image
        // most often has.
        let four = Store { channels: 4, ..RGB8 };
        let scan = four.slide([&[], &[(tags::EXTRA_SAMPLES, 2)]]).unwrap();
        let image = &scan.images()[1];
        assert_eq!((image.axes().c.size, image.level_info(0).unwrap().photometric), (4, Photometric::Rgba));
        assert!(read(image, whole).unwrap().as_slice() == four.want(whole));
    }

    /// A brightfield page of two samples a pixel is one image of two
    /// channels.
    #[test]
    fn a_page_of_two_samples_is_an_image_of_two_channels() {
        let whole = LevelRect::new(0, 0, WIDTH, HEIGHT);
        let two = Store { channels: 2, photometric: 1, ..RGB8 };
        let scan = two.slide([&[]; 2]).unwrap();
        for image in scan.images() {
            assert_eq!(image.axes().c.size, 2, "{:?}", image.role());
            assert!(read(image, whole).unwrap().as_slice() == two.want(whole));
        }
    }

    /// The scale of a level is that of its page against the first level's,
    /// so a descriptor that gives a level no width gives it no scale.
    #[test]
    fn a_level_the_descriptor_gives_no_width_has_the_scale_of_its_page() {
        let size = format!(r#"sizeX="{WIDTH}" sizeY="{HEIGHT}""#);
        for told in [r#"sizeX="0" sizeY="0""#, "", r#"sizeX="3" sizeY="2""#] {
            let scan = RGB8.described(&[(500, &[(&size, 0), (told, 1)])], [&[]; 2]).unwrap();
            let image = &scan.images()[0];
            assert_eq!(image.level_count(), 2);
            let scales: Vec<f64> = (0..2).map(|l| image.level_info(l).unwrap().downsample).collect();
            assert_eq!(scales, [1.0, 1.0], "{told}");
        }
        // The first level is the one the descriptor gives the most width.
        let scan = RGB8.described(&[(500, &[(r#"sizeX="0" sizeY="0""#, 0), (r#"sizeX="0" sizeY="0""#, 1)])], [&[]; 2]).unwrap();
        assert_eq!(scan.images()[0].level_info(1).unwrap().downsample, 1.0);
    }
}
