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
use crate::header::{self, HEADER_LEN, Header, ImageRecord, KIND_IMAGE, KIND_LABEL, Tag};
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
        // The header states where every record is, so only those are read: a
        // remote slide opens by a few requests, not by its tiles. An open
        // handle holds the index and not the file.
        build(source)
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

fn build(source: Arc<dyn Source>) -> Result<Scan> {
    let head = Header::parse(&header::piece(&*source, 0, HEADER_LEN)?.unwrap_or_default())?;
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

    let (sample_type, channels) = pixel_model(&*source, base)?;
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
        let Some(rec) = ImageRecord::read(&*source, u64::from(off), kind)? else {
            continue;
        };
        let (offset, length) = rec.payload;
        let Some(raw) = header::piece(&*source, offset, length)? else {
            continue;
        };
        let channels = match jpeg_components(&raw) {
            Some(1) => 1,
            Some(3) | None => 3,
            Some(_) => continue,
        };
        if let Ok((width, height)) = petunia_codec::jpeg::dimensions(&raw) {
            let jpeg = Jpeg { source: Arc::clone(&source), offset, length };
            images.push(KfbImage::associated(role, name, jpeg, width, height, channels));
        }
    }

    let properties = build_properties(&head, &header::read_tags(&*source)?, &images);
    Ok(Scan { images, properties, header: head })
}

/// Sample type and channel count, from a real tile rather than by assertion.
fn pixel_model(source: &dyn Source, level: &IndexLevel) -> Result<(SampleType, u32)> {
    let tile = level
        .tiles()
        .next()
        .ok_or_else(|| Error::InvalidFormat("KFBio: the finest level has no tiles".into()))?;
    let raw = header::piece(source, tile.offset, tile.length as usize)?
        .ok_or_else(|| Error::InvalidFormat("KFBio: a tile runs past the file".into()))?;
    let n = jpeg_components(&raw).unwrap_or(3);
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

fn build_properties(head: &Header, tags: &[Tag], images: &[KfbImage]) -> Metadata {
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
    for tag in tags {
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
    use std::borrow::Cow;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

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

    /// Bytes that are not in memory, and count what is asked of them.
    struct Counted {
        bytes: Vec<u8>,
        calls: AtomicU64,
        read: AtomicU64,
    }

    impl Source for Counted {
        fn len(&self) -> u64 {
            self.bytes.len() as u64
        }

        fn range(&self, offset: u64, len: usize) -> Result<Cow<'_, [u8]>> {
            self.calls.fetch_add(1, Relaxed);
            self.read.fetch_add(len as u64, Relaxed);
            let at = offset as usize;
            Ok(Cow::Owned(self.bytes[at..at + len].to_vec()))
        }
    }

    /// The bytes of a slide of `cols` x `rows` tiles of 16 x 16 pixels, with a
    /// macro, a label, a thumbnail, one tag, and 8 MiB that nothing names in
    /// front of the index.
    fn slide(cols: u32, rows: u32) -> Vec<u8> {
        fn put(b: &mut [u8], at: usize, value: u32) {
            b[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        let mark = |kind: u16, end: u16| (u32::from(header::MARKER) << 16) | u32::from(kind << 8 | end);
        let jpeg = |w: u32, h: u32, value: u8| {
            let data = vec![value; (w * h * 3) as usize];
            let img = Array::from_raw(data, [1, 1, h, w, 3], ChannelStorage::Interleaved, SampleType::U8).unwrap();
            petunia_codec::jpeg::encode(&img, 90, None).unwrap()
        };
        let mut b = vec![0u8; HEADER_LEN];
        // The tag block, which holds the scanner's serial.
        b.extend([1u32, header::TAG_SCANNER_SERIAL, 4].iter().flat_map(|v| v.to_le_bytes()));
        b.extend(b"SN42");
        let image = |b: &mut Vec<u8>, kind: u16, w: u32, h: u32, value: u8| {
            let (at, data) = (b.len(), jpeg(w, h, value));
            b.resize(at + 52, 0);
            for (field, v) in [(0, mark(kind, 0xF1)), (4, 1), (8, h), (12, w), (16, 3), (20, data.len() as u32), (24, 52), (48, mark(kind, 0xFF))] {
                put(b, at + field, v);
            }
            b.extend(data);
            at as u32
        };
        let macro_at = image(&mut b, KIND_IMAGE, 40, 16, 200);
        let label_at = image(&mut b, KIND_LABEL, 24, 16, 100);
        // Tiles of five colours.
        let tiles: Vec<(u32, u32)> = (0..5)
            .map(|v| {
                let (at, data) = (b.len(), jpeg(16, 16, 40 * v));
                b.extend(&data);
                (at as u32, data.len() as u32)
            })
            .collect();
        b.resize(b.len() + (8 << 20), 0xEE);
        let index = b.len() as u32;
        for i in 0..cols * rows {
            let (at, (offset, len)) = (b.len(), tiles[(i * 7 / 3 % 5) as usize]);
            b.resize(at + header::INDEX_RECORD_LEN, 0);
            for (field, v) in [(0, mark(header::KIND_TILE, 0xF1)), (4, i % cols * 16), (8, i / cols * 16), (12, 16), (16, 16), (20, 20f32.to_bits()), (32, len), (36, offset.wrapping_sub(index)), (60, mark(header::KIND_TILE, 0xFF))] {
                put(&mut b, at + field, v);
            }
        }
        let trailer = image(&mut b, KIND_IMAGE, 30, 10, 50);
        for (at, v) in [(0, mark(header::KIND_HEADER, 0xF1)), (4, u32::from_le_bytes(header::MAGIC)), (0x10, cols * rows), (0x14, rows * 16), (0x18, cols * 16), (0x1c, 20), (0x20, u32::from_le_bytes(*b"JPEG")), (0x34, macro_at), (0x38, label_at), (0x3c, trailer), (0x44, index), (0x4c, 0.5f32.to_bits()), (0x58, 16), (0x5c, mark(header::KIND_HEADER, 0xFF))] {
            put(&mut b, at, v);
        }
        b
    }

    /// Opening a remote slide fetches its header, its index and its small
    /// images, and gives the slide that a local open gives.
    #[test]
    fn a_remote_slide_opens_without_its_tiles() {
        // An index past one chunk of records.
        let bytes = slide(300, 250);
        let counted = Arc::new(Counted { bytes: bytes.clone(), calls: AtomicU64::new(0), read: AtomicU64::new(0) });
        let remote = Scan::from_source(Arc::clone(&counted) as Arc<dyn Source>).unwrap();
        let (calls, read) = (counted.calls.load(Relaxed), counted.read.load(Relaxed));
        let index = 300 * 250 * header::INDEX_RECORD_LEN as u64;
        assert!(calls < 30, "{calls} reads");
        assert!((index..index + 16_384).contains(&read), "{read} bytes, of an index of {index}");

        let local = Scan::from_source(Arc::new(petunia_core::MemSource::new(bytes))).unwrap();
        assert!(remote.properties.iter().eq(local.properties.iter()));
        assert_eq!(remote.properties.get("kfbio.scanner_serial"), Some("SN42"));
        let sizes = |s: &Scan| s.images.iter().map(|i| (i.desc.role, i.desc.base_dimensions)).collect::<Vec<_>>();
        assert_eq!(sizes(&remote), sizes(&local));
        assert_eq!(sizes(&remote).len(), 4);
        let level = |s: &Scan| Arc::clone(&s.images[0].levels[0]);
        let (KfbLevel::Tiled { level: a, .. }, KfbLevel::Tiled { level: b, .. }) = (&*level(&remote), &*level(&local)) else {
            panic!("the first image is the tiles")
        };
        for (x, y) in (0..250).flat_map(|y| (0..300).map(move |x| (x * 16, y * 16))) {
            assert_eq!(a.tile(x, y), b.tile(x, y));
            assert!(a.tile(x, y).is_some());
        }
        let pixels = |s: &Scan, i: usize, region: petunia_core::Region| s.to_scan().image(i).unwrap().read(region).unwrap().as_slice().to_vec();
        let region = petunia_core::Region::rect(petunia_core::SlideRect::new(3_480, 100, 3_560, 200));
        assert_eq!(pixels(&remote, 0, region), pixels(&local, 0, region));
        for i in 1..4 {
            assert_eq!(pixels(&remote, i, petunia_core::Region::all()), pixels(&local, i, petunia_core::Region::all()));
        }
    }

    #[test]
    fn a_stream_with_no_frame_header_reports_nothing() {
        assert_eq!(jpeg_components(&[0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x02]), None);
        assert_eq!(jpeg_components(&[]), None);
    }
}
