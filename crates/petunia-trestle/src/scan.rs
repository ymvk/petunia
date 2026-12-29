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
            levels.push(OverlapLevel::build(inner, ox, oy));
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
    fn build(inner: InnerLevel, ox: u32, oy: u32) -> Self {
        let tw = inner.info.tile_width.max(1);
        let th = inner.info.tile_height.max(1);
        let cols = inner.info.width.div_ceil(tw);
        let rows = inner.info.height.div_ceil(th);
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
        OverlapLevel { inner, cols, rows, tw, th, sx, sy, info }
    }

    fn read_region(&self, y0: u32, y1: u32, x0: u32, x1: u32) -> Result<Array> {
        self.check(y0, y1, x0, x1)?;
        let st = self.info.sample_type;
        let n_ch = self.info.axes.c.size.max(1);
        let bpp = st.bytes() * n_ch as usize;
        let rect = LevelRect::new(x0, y0, x1, y1);
        let mut out = petunia_core::array::zeroed_for((x1 - x0) as usize * (y1 - y0) as usize * bpp, self.info.tiles_under(rect));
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
            (lo, if i + 1 < n { lo + step } else { (lo + size).min(end) })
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
