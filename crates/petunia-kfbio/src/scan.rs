// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! `Scan`, `KfbImage` and `KfbLevel`.
//!
//! # Images
//!
//! There are four, and the header names the offset of each of the last three,
//! so nothing is inferred from ordering or scanned for.
//!
//! ```text
//! the tile pyramid          ImageRole::Pyramid    68031 x 28980 on test_001
//! 0x34 macro                ImageRole::Macro      the whole glass slide
//! 0x38 label                ImageRole::Label      the frosted end
//! 0x3c trailer thumbnail    ImageRole::Thumbnail  136 x 60
//! ```
//!
//! The roles were confirmed by decoding and looking rather than by aspect
//! ratio. The macro shows a whole slide with a red rectangle around the scanned
//! region, and the region's contents match the pyramid. The label is a close-up
//! of the frosted end.
//!
//! # Stitching
//!
//! Tiles butt-join on a regular grid and carry their own size, so a region read
//! is a crop out of whole tiles with no slot arithmetic. The one wrinkle is
//! that levels are sparse, so a slot with no tile is background, which this
//! reader paints white.
//!
//! # Orientation
//!
//! The index's first two fields are `(x, y)` and the third and fourth are
//! `(w, h)`. Reading that order backwards produces recognisable tissue in a
//! broken lattice rather than an obvious failure, so the ordering is stated
//! here and pinned by a check rather than left to a render to catch.
//!
//! The check, made as the scan is built, is that the finest level's extent
//! equals the header's declared dimensions. Swapping the fields swaps the extent, and a KFB slide
//! is more than twice as wide as it is tall, so the mismatch is unmissable.
//!
//! The tiles' own `(w, h)` agreeing with their JPEG `SOF` dimensions pins
//! nothing here, because `w` and `h` are a separate pair from `x` and `y` and
//! that agreement holds under both readings.

use std::path::Path;
use std::sync::Arc;

use petunia_core::{Array, Axes, AxisExtent, ChannelStorage, DimensionOrder, Error, ImageDesc, ImageRole, LevelBackend, LevelInfo, LevelRect, MmapSource, Photometric, Selection, Metadata, Result, SampleType, Source, metadata};

use petunia_core::ImageParts;
use petunia_core::schedule::{self, Canvas, DstRows, Job, Paste};
use crate::header::{self, Header, ImageRecord, KIND_IMAGE, KIND_LABEL};
use crate::index::{self, Level as IndexLevel};

/// Guard against an absurd `SOF`, matching the other readers' JPEG calls.
const MAX_JPEG_DIM: usize = 1 << 16;

/// An opened KFBio slide.
pub struct Scan {
    images: Vec<KfbImage>,
    properties: Metadata,
    header: Header,
}

impl Scan {
    /// Open a `.kfb` or `.kfbf`.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let source: Arc<dyn Source> = Arc::new(MmapSource::open(path.as_ref())?);
        Self::from_source(source)
    }

    /// Parse a KFBio slide over an already-open [`Source`].
    ///
    /// KFB is one self-contained file with no sidecars and no tile directory,
    /// so this reader works unchanged over a remote or in-memory source.
    pub fn from_source(source: Arc<dyn Source>) -> Result<Self> {
        let len = usize::try_from(source.len())
            .map_err(|_| Error::InvalidFormat("KFBio: file too large to address".into()))?;
        // The index and the record framing are random-access over the whole
        // file, so the parse reads it as one range; over an mmap that is a
        // borrow. The levels keep the source, not the bytes, so an open
        // handle holds the index and not the file.
        let bytes = source.range(0, len)?;
        build(&bytes, Arc::clone(&source))
    }

    /// The header exactly as the file states it.
    pub fn header(&self) -> &Header {
        &self.header
    }
}

fn axes_for(channels: u32) -> Axes {
    Axes {
        z: AxisExtent::ABSENT,
        c: if channels > 1 { AxisExtent::full(channels) } else { AxisExtent::ABSENT },
        t: AxisExtent::ABSENT,
        dimension_order: DimensionOrder::default(),
    }
}

/// Decode one JPEG, taking the channel count from the codestream.
///
/// KFB has a fluorescence mode this corpus does not contain, so the sample
/// layout is read from the stream rather than asserted to be RGB.
fn decode_jpeg(bytes: &[u8]) -> Result<Array> {
    let channels = match jpeg_components(bytes) {
        Some(1) => petunia_codec::jpeg::Channels::Luma,
        Some(3) | None => petunia_codec::jpeg::Channels::Rgb,
        Some(n) => {
            return Err(Error::UnsupportedFormat(format!(
                "KFBio: {n}-component JPEG tile; this reader handles 1 and 3"
            )));
        }
    };
    petunia_codec::jpeg::Jpeg::new(bytes, channels, MAX_JPEG_DIM).decode()
}

/// The component count from a JPEG's `SOF`, without decoding it.
fn jpeg_components(bytes: &[u8]) -> Option<u8> {
    let mut i = 2usize;
    while i + 4 <= bytes.len() {
        if bytes[i] != 0xFF {
            return None;
        }
        let marker = bytes[i + 1];
        if marker == 0xD8 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            i += 2;
            continue;
        }
        let len = u16::from_be_bytes([bytes[i + 2], bytes[i + 3]]) as usize;
        // SOF0 / SOF1 / SOF2, the baseline and progressive frame headers.
        if matches!(marker, 0xC0..=0xC2) {
            return bytes.get(i + 9).copied();
        }
        if marker == 0xDA {
            return None;
        }
        i += 2 + len;
    }
    None
}

fn build(bytes: &[u8], source: Arc<dyn Source>) -> Result<Scan> {
    let head = Header::parse(bytes)?;
    head.check_codec()?;

    let declared = head.index_tile_count();
    if u64::from(head.tile_count) != declared {
        return Err(Error::InvalidFormat(format!(
            "KFBio: header declares {} tiles but the index holds {declared}",
            head.tile_count
        )));
    }
    let count = usize::try_from(declared)
        .map_err(|_| Error::InvalidFormat("KFBio: tile count too large".into()))?;
    let records = Arc::new(index::Records::new(Arc::clone(&source), u64::from(head.index_offset), count)?);
    let levels = index::parse(&records)?;

    // Level 0 has to be the slide the header describes. If it is not, some
    // field was read as something it is not - which is exactly how a
    // 40330-wide slide would have shipped.
    let base = &levels[0];
    if (base.width, base.height) != (head.width, head.height) {
        return Err(Error::InvalidFormat(format!(
            "KFBio: header says {}x{} but the finest level's tiles cover {}x{}",
            head.width, head.height, base.width, base.height
        )));
    }

    let (sample_type, channels) = pixel_model(bytes, base)?;
    let axes = axes_for(channels);
    let base_w = f64::from(head.width.max(1));

    let pyramid_levels: Vec<KfbLevel> = levels
        .into_iter()
        .map(|l| {
            let info = LevelInfo {
                width: l.width,
                height: l.height,
                tile_width: head.tile_size.max(1),
                tile_height: head.tile_size.max(1),
                downsample: base_w / f64::from(l.width.max(1)),
                sample_type,
                channel_storage: ChannelStorage::Interleaved,
                photometric: Photometric::from_samples(channels),
                axes,
            };
            KfbLevel::Tiled { source: Arc::clone(&source), level: l, info }
        })
        .collect();

    let mut images =
        vec![KfbImage::new(ImageRole::Pyramid, "WSI", pyramid_levels.into_iter().map(Arc::new).collect())];
    for (role, name, off, kind) in [
        (ImageRole::Macro, "Macro", head.macro_offset, KIND_IMAGE),
        (ImageRole::Label, "Label", head.label_offset, KIND_LABEL),
        (ImageRole::Thumbnail, "Thumbnail", head.trailer_offset, KIND_IMAGE),
    ] {
        // An associated image that fails to parse costs that image and
        // nothing else: the pyramid is already open, and refusing the whole
        // slide over a 1.4 KB thumbnail would be the wrong trade. Only its
        // headers are read here; it decodes when it is read.
        let Some(rec) = ImageRecord::parse(bytes, off as usize, kind) else {
            continue;
        };
        let (from, len) = (rec.payload.0 as usize, rec.payload.1);
        let Some(raw) = bytes.get(from..from.saturating_add(len)) else {
            continue;
        };
        let channels = match jpeg_components(raw) {
            Some(1) => 1,
            Some(3) | None => 3,
            Some(_) => continue,
        };
        if let Ok((width, height)) = petunia_codec::jpeg::dimensions(raw) {
            let jpeg = Jpeg { source: Arc::clone(&source), offset: from as u64, length: len };
            images.push(KfbImage::associated(role, name, jpeg, width, height, channels));
        }
    }

    let properties = build_properties(&head, bytes, &images);
    Ok(Scan { images, properties, header: head })
}

/// Sample type and channel count, from a real tile rather than by assertion.
fn pixel_model(bytes: &[u8], level: &IndexLevel) -> Result<(SampleType, u32)> {
    let tile = level
        .tiles()
        .next()
        .ok_or_else(|| Error::InvalidFormat("KFBio: the finest level has no tiles".into()))?;
    let from = usize::try_from(tile.offset)
        .map_err(|_| Error::InvalidFormat("KFBio: tile offset too large".into()))?;
    let raw = bytes
        .get(from..from.saturating_add(tile.length as usize))
        .ok_or_else(|| Error::InvalidFormat("KFBio: a tile runs past the file".into()))?;
    let n = jpeg_components(raw).unwrap_or(3);
    // JPEG is 8-bit in every mode this decoder supports, so the sample type is
    // not in question; the channel count is.
    match n {
        1 => Ok((SampleType::U8, 1)),
        3 => Ok((SampleType::U8, 3)),
        n => Err(Error::UnsupportedFormat(format!(
            "KFBio: {n}-component JPEG tiles"
        ))),
    }
}

fn build_properties(head: &Header, bytes: &[u8], images: &[KfbImage]) -> Metadata {
    let mut p = Metadata::new();
    p.insert(metadata::VENDOR, "kfbio");

    // One pixel size, applied to both axes: the format stores no separate Y
    // pitch, so publishing two different numbers would be inventing one.
    if head.mpp.is_finite() && head.mpp > 0.0 {
        p.insert(metadata::MPP_X, head.mpp.to_string());
        p.insert(metadata::MPP_Y, head.mpp.to_string());
    }
    if head.objective > 0 {
        p.insert(metadata::OBJECTIVE_POWER, head.objective.to_string());
    }
    p.insert("kfbio.version", head.version.to_string());
    p.insert("kfbio.codec", head.codec.clone());
    p.insert("kfbio.tile_size", head.tile_size.to_string());
    p.insert("kfbio.tile_count", head.tile_count.to_string());
    if let Some(t) = head.scan_time {
        p.insert("kfbio.scan_unix_time", t.to_string());
    }

    // The scanner metadata block. Only the serial has a name that a corpus
    // file justifies; the rest go through as `kfbio.tag_*` rather than being
    // given invented meanings.
    for tag in header::tags(bytes, bytes.len()) {
        if tag.id == header::TAG_SCANNER_SERIAL
            && let Some(s) = tag.as_str()
        {
            p.insert("kfbio.scanner_serial", s);
            continue;
        }
        match tag.as_u32() {
            Some(v) => p.insert(format!("kfbio.tag_{}", tag.id), v.to_string()),
            None => {
                if let Some(s) = tag.as_str() {
                    p.insert(format!("kfbio.tag_{}", tag.id), s);
                }
            }
        }
    }

    if let Some(main) = images.first() {
        p.insert("kfbio.levels", main.levels.len().to_string());
    }
    p
}

impl Scan {
    /// This parse, as the user-facing [`petunia_core::Scan`].
    ///
    /// This borrows rather than consumes. Every level is an `Arc`, so the call
    /// is a handful of refcount bumps and the reader's own accessors stay
    /// usable.
    pub fn to_scan(&self) -> petunia_core::Scan {
        let images = self
            .images
            .iter()
            .map(|p| ImageParts {
                desc: p.desc.clone(),
                levels: p
                    .levels
                    .iter()
                    .map(|l| Arc::clone(l) as Arc<dyn petunia_core::LevelBackend>)
                    .collect(),
                channels: Vec::new(),
                icc_profile: None,
                default_plane: p.desc.middle_plane(),
            })
            .collect();
        petunia_core::Scan::from_parts(images, self.properties.clone(), 0)
    }
}

/// One addressable KFBio image, either the tile pyramid or one decoded JPEG.
pub struct KfbImage {
    desc: ImageDesc,
    levels: Vec<Arc<KfbLevel>>,
}

impl KfbImage {
    fn new(role: ImageRole, name: &str, levels: Vec<Arc<KfbLevel>>) -> Self {
        let base = levels[0].as_ref().level_info();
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
        KfbImage { desc, levels }
    }

    fn associated(role: ImageRole, name: &str, jpeg: Jpeg, width: u32, height: u32, channels: u32) -> Self {
        let info = LevelInfo {
            width,
            height,
            tile_width: width,
            tile_height: height,
            downsample: 1.0,
            sample_type: SampleType::U8,
            channel_storage: ChannelStorage::Interleaved,
            photometric: Photometric::from_samples(channels),
            axes: axes_for(channels),
        };
        KfbImage::new(role, name, vec![Arc::new(KfbLevel::Static { info, jpeg })])
    }
}

/// Where an associated image's JPEG sits in the file.
pub struct Jpeg {
    source: Arc<dyn Source>,
    offset: u64,
    length: usize,
}

/// One resolution, either a magnification of the tile index or one JPEG, the
/// macro, label or thumbnail, decoded when it is read.
pub enum KfbLevel {
    Tiled { source: Arc<dyn Source>, level: IndexLevel, info: LevelInfo },
    Static { info: LevelInfo, jpeg: Jpeg },
}

impl KfbLevel {
    fn bounds(&self, y: (u32, u32), x: (u32, u32)) -> Result<()> {
        let info = self.level_info();
        info.check_region((y.0, y.1), (x.0, x.1))
    }

    fn read_region(&self, y: (u32, u32), x: (u32, u32)) -> Result<Array> {
        let info = self.level_info();
        let channels = info.axes.c.size.max(1);
        let bpp = info.sample_type.bytes() * channels as usize;
        let (out_w, out_h) = (x.1 - x.0, y.1 - y.0);
        if out_w == 0 || out_h == 0 {
            return Ok(Array::new(
                [1, 1, out_h, out_w, channels],
                ChannelStorage::Interleaved,
                info.sample_type,
            ));
        }
        let KfbLevel::Tiled { source, level, .. } = self else {
            unreachable!("static levels do not read tiles");
        };
        let (tw, th) = (info.tile_width, info.tile_height);

        // Background is white. The format states no fill colour, and white is
        // what a brightfield scanner leaves where it declined to image - the
        // rendered slide is continuous under it, with the absent slots reading
        // as slide glass rather than as holes.
        let region = LevelRect::new(x.0, y.0, x.1, y.1);
        let jobs: Vec<Job<(u32, u32)>> = schedule::grid_jobs(region, (tw, th)).collect();
        let mut out = petunia_core::array::filled_for(out_w as usize * out_h as usize * bpp, &[0xFF], jobs.len());

        let decode = |job: &Job<(u32, u32)>| -> Result<Option<Array>> {
            let (ox, oy) = (job.unit.0 * tw, job.unit.1 * th);
            let Some(t) = level.tile(ox, oy) else {
                return Ok(None);
            };
            let raw = source.range(t.offset, t.length as usize).map_err(|_| {
                Error::InvalidFormat(format!("KFBio: tile at ({ox}, {oy}) runs past the file"))
            })?;
            let img = decode_jpeg(&raw)?;
            // The index states each tile's size and the JPEG states its own.
            // They agree on every tile of every corpus file, so a disagreement
            // means the index was misread rather than that the tile is odd.
            if (img.width(), img.height()) != (t.width, t.height) {
                return Err(Error::InvalidFormat(format!(
                    "KFBio: tile at ({ox}, {oy}) decodes {}x{} but the index says {}x{}",
                    img.width(), img.height(), t.width, t.height
                )));
            }
            Ok(Some(img))
        };
        // A tile fills the part of its cell it has pixels for, and a slot the
        // index leaves out fills nothing, so both leave the background there.
        let put = |job: &Job<(u32, u32)>, tile: &Option<Array>, dst: &mut DstRows| {
            let Some(tile) = tile else { return };
            let src = job.src;
            if src.x0 < tile.width() && src.y0 < tile.height() {
                let had = LevelRect::new(src.x0, src.y0, src.x1.min(tile.width()), src.y1.min(tile.height()));
                schedule::copy_rect(tile.as_slice(), tile.width() as usize * bpp, had, bpp, dst);
            }
        };
        // The tiles fill disjoint cells, so they decode on the read's threads
        // and each is pasted, and let go, as its decode finishes.
        schedule::run(Canvas::new(&mut out, out_w, out_h, bpp)?, &jobs, Paste::Disjoint, decode, put)?;
        Array::from_raw(
            out,
            [1, 1, out_h, out_w, channels],
            ChannelStorage::Interleaved,
            info.sample_type,
        )
    }
}

/// KFBio is a single-file container of ordinary JFIF tiles; interleaved is what
/// it serves for free.
///
/// `decode_tile` keeps the trait default. A `Static` level is one JPEG,
/// and a `Tiled` level already resolves a tile-aligned region to the tiles it
/// covers.
impl LevelBackend for KfbLevel {
    fn info(&self) -> &LevelInfo {
        self.level_info()
    }

    fn decode(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage) -> Result<Array> {
        let (y, x) = ((rect.y0, rect.y1), (rect.x0, rect.x1));
        self.bounds(y, x)?;
        let full = match self {
            KfbLevel::Static { jpeg, .. } => {
                decode_jpeg(&jpeg.source.range(jpeg.offset, jpeg.length)?)?.crop(x.0, y.0, x.1 - x.0, y.1 - y.0)?
            }
            KfbLevel::Tiled { .. } => self.read_region(y, x)?,
        };
        Ok(full.select_channels(sel.c.0, sel.c.1)?.to_layout(layout))
    }
}

impl KfbLevel {
    pub(crate) fn level_info(&self) -> &LevelInfo {
        match self {
            KfbLevel::Tiled { info, .. } | KfbLevel::Static { info, .. } => info,
        }
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jpeg_component_count_comes_from_the_sof() {
        // SOI, then a SOF0 whose 10th byte is the component count.
        let mut b = vec![0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x01, 0x00, 0x01, 0x00];
        b.push(3);
        assert_eq!(jpeg_components(&b), Some(3));
        b.pop();
        b.push(1);
        assert_eq!(jpeg_components(&b), Some(1));
    }

    #[test]
    fn a_stream_with_no_frame_header_reports_nothing() {
        assert_eq!(jpeg_components(&[0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x02]), None);
        assert_eq!(jpeg_components(&[]), None);
    }
}
