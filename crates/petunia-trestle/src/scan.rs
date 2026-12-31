// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The Trestle scan and its pyramid.
//!
//! The base `.tif` is a multi-page tiled-JPEG pyramid whose tiles overlap by
//! the per-level amounts in `OverlapsXY`. Each level reuses
//! [`petunia_tiff::InnerLevel`] for per-tile JPEG decode, then stitches the
//! tiles with a painter's composite. A tile is placed at `col * (tw - ox)` and
//! a later tile overwrites the overlap. Reported level dimensions are therefore
//! the overlap-adjusted size. The macro overview comes from the sibling `.Full`
//! JPEG, decoded when it is read.

use std::path::Path;
use std::sync::Arc;

use petunia_core::schedule::{self, copy_rect, Canvas, Job, Paste};
use petunia_core::{Array, Axes, AxisExtent, ChannelStorage, DimensionOrder, Error, ImageDesc, ImageRole, LevelInfo, LevelRect, Photometric, Metadata, Result, metadata};
use petunia_tiff::tiff::tags;
use petunia_tiff::{InnerLevel, open_file, Source, TiffReader, Unit};

use crate::meta::Meta;


/// Whether `path` is a Trestle TIFF.
///
/// The check is infallible. An unreadable or non-Trestle file returns `false`,
/// so the dispatcher falls back to the generic TIFF reader.
pub fn is_trestle(path: &Path) -> bool {
    let Ok(source) = open_file(path) else {
        return false;
    };
    is_trestle_source(&source)
}

/// Whether an already-open [`Source`] holds a Trestle TIFF.
///
/// Same rules as [`is_trestle`], for callers whose slide is not a local path.
pub fn is_trestle_source(source: &Arc<dyn Source>) -> bool {
    let Ok((reader, ifds)) = TiffReader::from_source(Arc::clone(source)) else {
        return false;
    };
    is_trestle_tiff(&reader, &ifds)
}

/// [`is_trestle_source`] over a TIFF already parsed, so a caller trying several
/// dialects walks the file's directories once for all of them.
pub fn is_trestle_tiff(reader: &TiffReader, ifds: &[petunia_core::tiff::Ifd]) -> bool {
    let Some(ifd0) = ifds.first() else {
        return false;
    };
    let software = ifd0
        .get(tags::SOFTWARE)
        .and_then(|e| reader.entry_ascii(e).ok())
        .unwrap_or_default();
    if software.starts_with("MedScan") {
        return true;
    }
    ifd0.get(tags::IMAGE_DESCRIPTION)
        .and_then(|e| reader.entry_ascii(e).ok())
        .map(|d| d.contains("OverlapsXY"))
        .unwrap_or(false)
}

/// An opened Trestle slide.
pub struct Scan {
    #[allow(dead_code)]
    source: Arc<dyn Source>,
    pyramids: Vec<TrestlePyramid>,
    properties: Metadata,
}

impl Scan {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let source: Arc<dyn Source> = open_file(path)?;
        let (reader, ifds) = TiffReader::from_source(Arc::clone(&source))?;
        let ifd0 = ifds
            .first()
            .ok_or_else(|| Error::InvalidFormat("Trestle TIFF has no IFDs".into()))?;

        let desc = ifd0
            .get(tags::IMAGE_DESCRIPTION)
            .and_then(|e| reader.entry_ascii(e).ok())
            .unwrap_or_default();
        let software = ifd0
            .get(tags::SOFTWARE)
            .and_then(|e| reader.entry_ascii(e).ok())
            .unwrap_or_default();
        let meta = Meta::parse(&desc);
        if !software.starts_with("MedScan") && meta.get("OverlapsXY").is_none() {
            return Err(Error::UnsupportedFormat("not a Trestle / MedScan TIFF".into()));
        }
        let overlaps = meta.overlaps();

        // Every IFD is a WSI pyramid level (Trestle has no label/macro IFD). The
        // per-level overlap is indexed by IFD order (IFD 0 = base level 0).
        let mut levels: Vec<OverlapLevel> = Vec::with_capacity(ifds.len());
        for (i, ifd) in ifds.iter().enumerate() {
            let inner = InnerLevel::from_ifd(Arc::clone(&source), &reader, ifd)?;
            let (ox, oy) = overlaps.get(i).copied().unwrap_or((0, 0));
            levels.push(OverlapLevel::build(inner, ox, oy, i)?);
        }
        levels.sort_by_key(|l| std::cmp::Reverse(l.info.width));
        let base_w = levels[0].info.width as f64;
        for lvl in &mut levels {
            lvl.info.downsample = base_w / lvl.info.width.max(1) as f64;
        }
        let wsi_levels: Vec<Arc<dyn petunia_core::LevelBackend>> = levels
            .into_iter()
            .map(|l| Arc::new(l) as Arc<dyn petunia_core::LevelBackend>)
            .collect();

        let mut pyramids = vec![TrestlePyramid::new(ImageRole::Pyramid, "WSI", wsi_levels)];
        // Macro overview = the sibling `<name>.Full` JPEG.
        if let Some(m) = load_macro(path) {
            pyramids.push(TrestlePyramid::new(
                ImageRole::Macro,
                "Macro",
                vec![Arc::new(m) as Arc<dyn petunia_core::LevelBackend>],
            ));
        }
        let properties = build_properties(&meta, &reader, ifd0);
        Ok(Scan { source, pyramids, properties })
    }
}

/// One Trestle image, either the WSI pyramid or the single-level macro.
pub struct TrestlePyramid {
    desc: ImageDesc,
    levels: Vec<Arc<dyn petunia_core::LevelBackend>>,
}

impl TrestlePyramid {
    fn new(role: ImageRole, name: &str, levels: Vec<Arc<dyn petunia_core::LevelBackend>>) -> Self {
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
        TrestlePyramid { desc, levels }
    }
}

// ---------------------------------------------------------------------------
// WSI level: overlapping-tile stitch over petunia_tiff::InnerLevel.
// ---------------------------------------------------------------------------

/// The bytes of the pixels of `rect`, each of `bpp`.
///
/// # Errors
///
/// [`Error::InvalidOperation`] when they are more than a buffer holds.
fn region_bytes(rect: LevelRect, bpp: usize) -> Result<usize> {
    (rect.width() as usize)
        .checked_mul(rect.height() as usize)
        .and_then(|pixels| pixels.checked_mul(bpp))
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or_else(|| Error::InvalidOperation {
            operation: "read",
            reason: format!("a region of {} x {} pixels of {bpp} bytes is more than a buffer holds", rect.width(), rect.height()),
        })
}

struct OverlapLevel {
    inner: InnerLevel,
    cols: u32,
    rows: u32,
    tw: u32,
    th: u32,
    sx: u32, // stride = tw - overlap_x
    sy: u32, // stride = th - overlap_y
    info: LevelInfo,
}

impl OverlapLevel {
    /// The level of page `inner`, directory `index` of the file, whose
    /// neighbouring tiles share `ox` columns and `oy` rows.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] when neighbours share all of a tile, which
    /// leaves no level.
    fn build(inner: InnerLevel, ox: u32, oy: u32, index: usize) -> Result<Self> {
        let tw = inner.info.tile_width.max(1);
        let th = inner.info.tile_height.max(1);
        let cols = inner.info.width.div_ceil(tw);
        let rows = inner.info.height.div_ceil(th);
        // One tile has no neighbour, so its overlap is never used. Below a
        // whole tile, what the neighbours share is less than the page.
        if (cols > 1 && ox >= tw) || (rows > 1 && oy >= th) {
            return Err(Error::InvalidFormat(format!(
                "Trestle level {index}: tiles of {tw}x{th} cannot share {ox}x{oy} with their neighbours"
            )));
        }
        let sx = tw.saturating_sub(ox).max(1);
        let sy = th.saturating_sub(oy).max(1);
        // The extent is the stored size less the overlap between each pair
        // of adjacent tiles. Not the last tile's far edge, `(cols-1)*sx + tw`:
        // that is the same number only while the last tile is full, and the
        // levels past the `OverlapsXY` list are not stored that way. CMU-1's
        // 8x level is 4992 px wide - nineteen and a half tiles - and the far
        // edge formula reported it as 5120, a 7.81x downsample for content
        // that is really at 8.01x, which put every coarse level's pixels on
        // the wrong tissue by an amount growing with the coordinate.
        let true_w = inner.info.width.saturating_sub(cols.saturating_sub(1) * ox);
        let true_h = inner.info.height.saturating_sub(rows.saturating_sub(1) * oy);
        let mut info = inner.info.clone();
        info.width = true_w;
        info.height = true_h;
        info.tile_width = sx;
        info.tile_height = sy;
        Ok(OverlapLevel { inner, cols, rows, tw, th, sx, sy, info })
    }

    fn read_region(&self, y0: u32, y1: u32, x0: u32, x1: u32) -> Result<Array> {
        self.check(y0, y1, x0, x1)?;
        let st = self.info.sample_type;
        let n_ch = self.info.axes.c.size.max(1);
        let bpp = st.bytes() * n_ch as usize;
        let rect = LevelRect::new(x0, y0, x1, y1);
        let mut out = petunia_core::array::zeroed_for(region_bytes(rect, bpp)?, self.info.tiles_under(rect));
        if x1 == x0 || y1 == y0 {
            return Array::from_raw(out, [1, 1, y1 - y0, x1 - x0, n_ch], ChannelStorage::Interleaved, st);
        }
        self.paste_region(rect, &mut out)?;
        Array::from_raw(out, [1, 1, y1 - y0, x1 - x0, n_ch], ChannelStorage::Interleaved, st)
    }

    fn check(&self, y0: u32, y1: u32, x0: u32, x1: u32) -> Result<()> {
        self.info.check_region((y0, y1), (x0, x1))
    }

    /// Decode the non-empty `rect` into `out`, which holds exactly its
    /// interleaved pixels, whatever `out` held before. A pixel no tile has
    /// reads as zero.
    fn paste_region(&self, rect: LevelRect, out: &mut [u8]) -> Result<()> {
        let bpp = self.info.sample_type.bytes() * self.info.axes.c.size.max(1) as usize;
        let jobs = self.jobs(rect);
        let filled: u64 = jobs.iter().map(|job| job.dst.width() as u64 * job.dst.height() as u64).sum();
        if filled < rect.width() as u64 * rect.height() as u64 {
            petunia_core::array::fill_for(out, &[0], jobs.len());
        }
        // A JPEG tile decodes only its kept part, straight into the read.
        if self.inner.decodes_jpeg_into() {
            let jobs: Vec<Job<Unit<'_>>> = jobs
                .iter()
                .map(|job| Job { unit: Unit::tile(&self.inner, job.unit.0, job.unit.1), src: job.src, dst: job.dst })
                .collect();
            return petunia_tiff::stitch(Canvas::new(out, rect.width(), rect.height(), bpp)?, &jobs, bpp);
        }
        schedule::run(
            Canvas::new(out, rect.width(), rect.height(), bpp)?,
            &jobs,
            Paste::Disjoint,
            |job| self.inner.decode_tile(job.unit.0, job.unit.1),
            |job, tile, dst| {
                // A tile that decodes smaller than its cell fills only the
                // pixels it has, and the rest of its part is zero.
                let s = job.src;
                let kw = s.x1.min(tile.width()).saturating_sub(s.x0);
                let kh = s.y1.min(tile.height()).saturating_sub(s.y0);
                let src = LevelRect::new(s.x0, s.y0, s.x0 + kw, s.y0 + kh);
                copy_rect(tile.as_slice(), tile.width() as usize * bpp, src, bpp, dst);
                if (kw, kh) != (s.width(), s.height()) {
                    for (i, row) in dst.rows_mut().enumerate() {
                        let from = if i < kh as usize { kw as usize * bpp } else { 0 };
                        row[from..].fill(0);
                    }
                }
            },
        )
    }

    /// The tiles under `rect`, each cut to the part no later tile paints over.
    ///
    /// A later tile in row-major order wins an overlap, and every pair of
    /// neighbours overlaps by the same amount. So each pixel belongs to the
    /// last column and row whose tile starts at or before it. Column `c`
    /// keeps `c * sx .. (c + 1) * sx`, the last column keeps the rest of its
    /// tile, and rows likewise. The kept parts never overlap, so the tiles
    /// decode and paste in any order, and a tile whose every pixel under
    /// `rect` is painted over is never decoded.
    fn jobs(&self, rect: LevelRect) -> Vec<Job<(u32, u32)>> {
        let (tw, th, sx, sy) = (self.tw, self.th, self.sx, self.sy);
        let (cols, rows) = (self.cols, self.rows);
        let (width, height) = (self.info.width, self.info.height);
        let owner = |v: u32, step: u32, n: u32| (v / step).min(n - 1);
        let kept = |i: u32, n: u32, step: u32, size: u32, end: u32| {
            let lo = i * step;
            (lo, if i + 1 < n { lo.saturating_add(step) } else { lo.saturating_add(size).min(end) })
        };
        let LevelRect { x0, y0, x1, y1 } = rect;
        (owner(y0, sy, rows)..=owner(y1 - 1, sy, rows))
            .flat_map(|row| (owner(x0, sx, cols)..=owner(x1 - 1, sx, cols)).map(move |col| (col, row)))
            .filter_map(|(col, row)| {
                // The part a tile keeps starts at the tile's own corner, so
                // clipping it to the region gives tile-local source pixels.
                let (kx0, kx1) = kept(col, cols, sx, tw, width);
                let (ky0, ky1) = kept(row, rows, sy, th, height);
                Job::clipped((col, row), LevelRect::new(kx0, ky0, kx1, ky1), rect)
            })
            .collect()
    }
}

/// Core validates the `Selection` against `LevelInfo::axes` above the trait,
/// so this implementation repeats no axis checks.
impl petunia_core::LevelBackend for OverlapLevel {
    fn info(&self) -> &petunia_core::LevelInfo {
        self.level_info()
    }

    fn decode(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
    ) -> petunia_core::Result<petunia_core::Array> {
        Ok(self
            .read_region(rect.y0, rect.y1, rect.x0, rect.x1)?
            .select_channels(sel.c.0, sel.c.1)?
            .to_layout(layout))
    }

    fn decode_into(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
        out: &mut [u8],
    ) -> petunia_core::Result<()> {
        let n = self.info.axes.c.size;
        if sel.c == (0, n) && (layout == ChannelStorage::Interleaved || n == 1) && !rect.is_empty() {
            self.check(rect.y0, rect.y1, rect.x0, rect.x1)?;
            return self.paste_region(rect, out);
        }
        petunia_core::backend::fill_from(out, self.decode(rect, sel, layout)?.as_slice())
    }
}

impl OverlapLevel {
    pub(crate) fn level_info(&self) -> &LevelInfo {
        &self.info
    }
}

// ---------------------------------------------------------------------------
// Macro level: the `.Full` sidecar JPEG, decoded when it is read.
// ---------------------------------------------------------------------------

/// The macro overview. The sidecar stays open and decodes on each read, so an
/// open slide holds none of its pixels.
struct MacroLevel {
    jpeg: Arc<dyn Source>,
    info: LevelInfo,
}

impl MacroLevel {
    fn new(jpeg: Arc<dyn Source>, width: u32, height: u32) -> Self {
        let n = 3;
        let info = LevelInfo {
            width,
            height,
            tile_width: width,
            tile_height: height,
            downsample: 1.0,
            sample_type: petunia_core::SampleType::U8,
            channel_storage: ChannelStorage::Interleaved,
            photometric: Photometric::from_samples(n),
            axes: Axes {
                z: AxisExtent::ABSENT,
                c: AxisExtent::of(n),
                t: AxisExtent::ABSENT,
                dimension_order: DimensionOrder::default(),
            },
        };
        MacroLevel { jpeg, info }
    }

    fn read_region(&self, y0: u32, y1: u32, x0: u32, x1: u32) -> Result<Array> {
        self.info.check_region((y0, y1), (x0, x1))?;
        let len = usize::try_from(self.jpeg.len())
            .map_err(|_| Error::InvalidFormat("Trestle: the .Full sidecar is too large to address".into()))?;
        let bytes = self.jpeg.range(0, len)?;
        let img = petunia_codec::jpeg::Jpeg::new(&bytes, petunia_codec::jpeg::Channels::Rgb, 1 << 20).decode()?;
        img.crop(x0, y0, x1 - x0, y1 - y0)
    }
}

/// Core validates the `Selection` against `LevelInfo::axes` above the trait,
/// so this implementation repeats no axis checks.
impl petunia_core::LevelBackend for MacroLevel {
    fn info(&self) -> &petunia_core::LevelInfo {
        &self.info
    }

    fn decode(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
    ) -> petunia_core::Result<petunia_core::Array> {
        Ok(self
            .read_region(rect.y0, rect.y1, rect.x0, rect.x1)?
            .select_channels(sel.c.0, sel.c.1)?
            .to_layout(layout))
    }
}

/// The sibling `<name>.Full` JPEG, the macro overview, if present. Its size
/// comes from the frame header, and a sidecar whose header does not parse is
/// left out.
fn load_macro(main: &Path) -> Option<MacroLevel> {
    let full = main.with_extension("Full");
    let jpeg = open_file(&full).ok()?;
    let len = usize::try_from(jpeg.len()).ok()?;
    // The frame header sits near the start; the whole file is read only when
    // it does not.
    let head = |n: usize| petunia_codec::jpeg::dimensions(&jpeg.range(0, n).ok()?).ok();
    let (width, height) = head(len.min(64 << 10)).or_else(|| head(len))?;
    Some(MacroLevel::new(jpeg, width, height))
}

fn build_properties(meta: &Meta, reader: &TiffReader, ifd0: &petunia_tiff::Ifd) -> Metadata {
    let mut p = Metadata::new();
    p.insert(metadata::VENDOR, "trestle");
    if let Some(obj) = meta.objective() {
        p.insert(metadata::OBJECTIVE_POWER, obj.to_string());
    }
    // Trestle stores micrometres-per-pixel *directly* in the XResolution /
    // YResolution rationals (not pixels-per-unit as baseline TIFF does).
    if let Some(x) = ifd0
        .get(tags::X_RESOLUTION)
        .and_then(|e| reader.entry_rational_f64(e).ok())
        && (0.0..100.0).contains(&x)
        && x > 0.0
    {
        p.insert(metadata::MPP_X, x.to_string());
    }
    if let Some(y) = ifd0
        .get(tags::Y_RESOLUTION)
        .and_then(|e| reader.entry_rational_f64(e).ok())
        && (0.0..100.0).contains(&y)
        && y > 0.0
    {
        p.insert(metadata::MPP_Y, y.to_string());
    }
    // Raw Trestle key/values, exposed under `trestle.*`.
    for (k, v) in meta.pairs() {
        p.insert(format!("trestle.{k}"), v.clone());
    }
    p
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
                channels: Vec::new(),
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

    /// The sample at `(x, y)` of tile `(col, row)`.
    fn sample(col: u32, row: u32, x: u32, y: u32) -> u8 {
        (60 * (col + 3 * row) + 4 * y + x) as u8
    }

    /// A page of `cols` by `rows` grey tiles of 4 x 4 that are not
    /// compressed.
    fn page(cols: u32, rows: u32) -> InnerLevel {
        let n = cols * rows;
        let entries = [(256, 1, 4 * cols), (257, 1, 4 * rows), (258, 1, 8), (259, 1, 1), (262, 1, 1), (322, 1, 4), (323, 1, 4), (324, n, 256), (325, n, 512)];
        let mut bytes = b"II*\0\x08\0\0\0".to_vec();
        bytes.extend((entries.len() as u16).to_le_bytes());
        for (tag, count, value) in entries {
            // One tile keeps its offset and its size in the entry itself.
            let value = match (n, tag) {
                (1, 324) => 1024,
                (1, 325) => 16,
                _ => value,
            };
            bytes.extend([u16::to_le_bytes(tag), 4u16.to_le_bytes()].concat());
            bytes.extend([u32::to_le_bytes(count), u32::to_le_bytes(value)].concat());
        }
        bytes.extend(0u32.to_le_bytes());
        bytes.resize(256, 0);
        bytes.extend((0..n).flat_map(|i| (1024 + 16 * i).to_le_bytes()));
        bytes.resize(512, 0);
        bytes.extend((0..n).flat_map(|_| 16u32.to_le_bytes()));
        bytes.resize(1024, 0);
        for (row, col) in (0..rows).flat_map(|row| (0..cols).map(move |col| (row, col))) {
            bytes.extend((0..4).flat_map(|y| (0..4).map(move |x| sample(col, row, x, y))));
        }
        let source: Arc<dyn Source> = Arc::new(petunia_core::MemSource::new(bytes));
        let (reader, ifds) = TiffReader::from_source(Arc::clone(&source)).unwrap();
        InnerLevel::from_ifd(source, &reader, &ifds[0]).unwrap()
    }

    /// A level is its tiles less what each pair of neighbours shares, and a
    /// pixel two tiles hold is the later tile's.
    #[test]
    fn tiles_that_overlap_come_back_once() {
        for (ox, oy) in [(0, 0), (1, 0), (1, 2), (3, 3)] {
            let level = OverlapLevel::build(page(3, 2), ox, oy, 0).unwrap();
            let (width, height) = (12 - 2 * ox, 8 - oy);
            assert_eq!((level.info.width, level.info.height), (width, height));
            assert_eq!((level.info.tile_width, level.info.tile_height), (4 - ox, 4 - oy));
            let got = level.read_region(0, height, 0, width).unwrap();
            let want: Vec<u8> = (0..height)
                .flat_map(|y| {
                    (0..width).map(move |x| {
                        let (col, row) = ((x / (4 - ox)).min(2), (y / (4 - oy)).min(1));
                        sample(col, row, x - col * (4 - ox), y - row * (4 - oy))
                    })
                })
                .collect();
            assert!(got.as_slice() == want, "overlap {ox} x {oy}");
        }
    }

    /// Tiles that share all of themselves with a neighbour leave no level,
    /// whatever the size of the overlap, and one tile has no neighbour to
    /// share with.
    #[test]
    fn an_overlap_of_a_whole_tile_is_refused() {
        for (ox, oy) in [(4, 0), (0, 4), (5, 5), (u32::MAX, 1), (1, u32::MAX), (4_000_000_000, 4_000_000_000)] {
            let err = OverlapLevel::build(page(3, 2), ox, oy, 2).err().unwrap_or_else(|| panic!("{ox} x {oy} opened"));
            assert!(matches!(err, Error::InvalidFormat(_)), "{err}");
            assert!(err.to_string().contains("Trestle level 2"), "{err}");
        }
        for (cols, rows, ox, oy) in [(1, 1, 4, 4), (1, 1, u32::MAX, u32::MAX), (3, 1, 1, 64), (1, 2, 64, 1)] {
            let level = OverlapLevel::build(page(cols, rows), ox, oy, 0).unwrap();
            let (width, height) = (level.info.width, level.info.height);
            assert_eq!((width, height), (4 * cols - (cols - 1) * ox.min(4), 4 * rows - (rows - 1) * oy.min(4)));
            assert_eq!(level.read_region(0, height, 0, width).unwrap().as_slice().len(), (width * height) as usize);
        }
    }

    /// A region of more bytes than a buffer holds is an error.
    #[test]
    fn a_region_of_more_bytes_than_a_buffer_holds_is_an_error() {
        assert_eq!(region_bytes(LevelRect::new(2, 1, 9, 5), 3).unwrap(), 84);
        assert!(region_bytes(LevelRect::new(0, 0, 1 << 31, 1 << 31), 4).is_err());
        assert!(region_bytes(LevelRect::new(0, 0, u32::MAX, u32::MAX), 1).is_err());
    }
}
