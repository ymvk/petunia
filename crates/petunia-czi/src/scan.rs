// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! CZI `Scan` + `Scene` + `Level`.
//!
//! Subblocks are grouped into scenes (`S`), one addressable image each, and,
//! within a scene, into pyramid levels by their downsample (`size / stored`).
//! Each level places its subblocks by their stage `X/Y` positions and stitches
//! the covering tiles on read. The channel axis follows the OME-TIFF model of
//! `total_c = eff_c (CZI channels) x inner_samples (pixel-type samples)`, so
//! gray fluorescence is planar-multichannel and `Bgr` brightfield is
//! interleaved RGB.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use petunia_core::schedule::{self, Canvas, Job, Paste};
use petunia_core::source::open_file;
use petunia_core::{Array, Axes, AxisExtent, ChannelDesc, ChannelStorage, DimensionOrder, Error, ImageDesc, ImageRole, LevelBackend, LevelInfo, LevelRect, Photometric, Metadata, Result, metadata};

use petunia_core::ImageParts;
use crate::annotations;
use crate::decode::PixelType;
use crate::meta::CziMeta;
use crate::segment::{Czi, DirEntry};


/// One placed subblock at a level (level-pixel coordinates).
#[derive(Clone, Copy)]
struct Tile {
    entry: usize, // index into czi.directory()
    /// Where the first shown pixel sits in the level.
    px: u32,
    py: u32,
    /// Stored pixels left of and above the level's origin, which are not
    /// shown: a pyramid subblock may start before the base level's first.
    skip_x: u32,
    skip_y: u32,
    /// The stored size, skipped pixels included.
    w: u32,
    h: u32,
}

impl Tile {
    #[inline]
    fn to_job(self, rect: LevelRect, top: u32) -> Option<Job<usize>> {
        let (w, h) = (self.w.checked_sub(self.skip_x)?, self.h.checked_sub(self.skip_y)?);
        let at = LevelRect::new(self.px, self.py, self.px.saturating_add(w), self.py.saturating_add(h));
        let mut job = Job::clipped(self.entry, at, rect)?.lowered(top);
        job.src = LevelRect::new(
            job.src.x0 + self.skip_x,
            job.src.y0 + self.skip_y,
            job.src.x1 + self.skip_x,
            job.src.y1 + self.skip_y,
        );
        Some(job)
    }
}

/// Uniform 2D spatial grid stored in flat CSR format over one `(c, z, t)`
/// plane's tiles, preserving original directory order on query.
struct SpatialGrid {
    cell_w: u32,
    cell_h: u32,
    cols: usize,
    rows: usize,
    offsets: Vec<u32>,
    indices: Vec<u32>,
}

struct PlaneTiles {
    tiles: Vec<Tile>,
    grid: Option<SpatialGrid>,
}

impl PlaneTiles {
    fn build(tiles: Vec<Tile>, lw: u32, lh: u32) -> Self {
        if tiles.len() <= 32 || lw == 0 || lh == 0 {
            return PlaneTiles { tiles, grid: None };
        }
        let mut cell_w = tiles[0].w.max(64);
        let mut cell_h = tiles[0].h.max(64);
        let mut cols = (lw.div_ceil(cell_w) as usize).max(1);
        let mut rows = (lh.div_ceil(cell_h) as usize).max(1);
        // Cap total grid cells so huge sparse levels keep a tiny index.
        while cols.saturating_mul(rows) > 65_536 {
            if cols >= rows {
                cell_w = cell_w.saturating_mul(2);
                cols = (lw.div_ceil(cell_w) as usize).max(1);
            } else {
                cell_h = cell_h.saturating_mul(2);
                rows = (lh.div_ceil(cell_h) as usize).max(1);
            }
        }
        let n_cells = cols * rows;
        let tile_cells = |t: &Tile| -> Option<(usize, usize, usize, usize)> {
            let w = t.w.checked_sub(t.skip_x)?;
            let h = t.h.checked_sub(t.skip_y)?;
            if w == 0 || h == 0 || t.px >= lw || t.py >= lh {
                return None;
            }
            let x1 = t.px.saturating_add(w).min(lw) - 1;
            let y1 = t.py.saturating_add(h).min(lh) - 1;
            let cx0 = (t.px / cell_w) as usize;
            let cy0 = (t.py / cell_h) as usize;
            let cx1 = ((x1 / cell_w) as usize).min(cols - 1);
            let cy1 = ((y1 / cell_h) as usize).min(rows - 1);
            Some((cx0, cy0, cx1, cy1))
        };
        // The grid lists a tile in each cell it lies over, a few of them in a
        // mosaic. Where tiles lie over so many cells that the lists would take
        // far more memory than the tiles, each read looks through the tiles.
        let listed: u64 = tiles
            .iter()
            .filter_map(tile_cells)
            .map(|(cx0, cy0, cx1, cy1)| ((cx1 - cx0 + 1) * (cy1 - cy0 + 1)) as u64)
            .sum();
        if listed > (64 * tiles.len() as u64).min(u64::from(u32::MAX)) {
            return PlaneTiles { tiles, grid: None };
        }
        let mut counts = vec![0u32; n_cells];
        for t in &tiles {
            if let Some((cx0, cy0, cx1, cy1)) = tile_cells(t) {
                for cy in cy0..=cy1 {
                    let row_off = cy * cols;
                    for cx in cx0..=cx1 {
                        counts[row_off + cx] += 1;
                    }
                }
            }
        }
        let mut offsets = Vec::with_capacity(n_cells + 1);
        let mut sum = 0u32;
        for &c in &counts {
            offsets.push(sum);
            sum += c;
        }
        offsets.push(sum);
        let mut cursor = offsets[..n_cells].to_vec();
        let mut indices = vec![0u32; sum as usize];
        for (ti, t) in tiles.iter().enumerate() {
            if let Some((cx0, cy0, cx1, cy1)) = tile_cells(t) {
                let ti = ti as u32;
                for cy in cy0..=cy1 {
                    let row_off = cy * cols;
                    for cx in cx0..=cx1 {
                        let cell = row_off + cx;
                        let pos = cursor[cell] as usize;
                        indices[pos] = ti;
                        cursor[cell] += 1;
                    }
                }
            }
        }
        PlaneTiles {
            tiles,
            grid: Some(SpatialGrid { cell_w, cell_h, cols, rows, offsets, indices }),
        }
    }

    fn query(&self, rect: LevelRect, top: u32, out: &mut Vec<Job<usize>>) {
        if rect.is_empty() || self.tiles.is_empty() {
            return;
        }
        let Some(grid) = &self.grid else {
            for &tile in &self.tiles {
                if let Some(job) = tile.to_job(rect, top) {
                    out.push(job);
                }
            }
            return;
        };
        let cx0 = ((rect.x0 / grid.cell_w) as usize).min(grid.cols - 1);
        let cy0 = ((rect.y0 / grid.cell_h) as usize).min(grid.rows - 1);
        let cx1 = (((rect.x1 - 1) / grid.cell_w) as usize).min(grid.cols - 1);
        let cy1 = (((rect.y1 - 1) / grid.cell_h) as usize).min(grid.rows - 1);
        let span_cells = (cx1 - cx0 + 1) * (cy1 - cy0 + 1);
        // Full-plane or very wide query: linear scan already yields exact directory order.
        if span_cells > self.tiles.len() / 2 {
            for &tile in &self.tiles {
                if let Some(job) = tile.to_job(rect, top) {
                    out.push(job);
                }
            }
            return;
        }
        if span_cells == 1 {
            let cell = cy0 * grid.cols + cx0;
            let start = grid.offsets[cell] as usize;
            let end = grid.offsets[cell + 1] as usize;
            for &ti in &grid.indices[start..end] {
                if let Some(job) = self.tiles[ti as usize].to_job(rect, top) {
                    out.push(job);
                }
            }
            return;
        }
        let mut cands: Vec<u32> = Vec::new();
        for cy in cy0..=cy1 {
            let row_off = cy * grid.cols;
            for cx in cx0..=cx1 {
                let cell = row_off + cx;
                let start = grid.offsets[cell] as usize;
                let end = grid.offsets[cell + 1] as usize;
                cands.extend_from_slice(&grid.indices[start..end]);
            }
        }
        // Sorting by tile index simultaneously deduplicates multi-cell tiles and
        // restores exact directory order for overlapping mosaic subblocks.
        cands.sort_unstable();
        cands.dedup();
        for ti in cands {
            if let Some(job) = self.tiles[ti as usize].to_job(rect, top) {
                out.push(job);
            }
        }
    }
}

/// Tiles of one pyramid level partitioned by `(c, z, t)` with per-plane 2D
/// spatial indexing.
struct TileIndex {
    planes: HashMap<(i32, i32, i32), PlaneTiles>,
}

impl TileIndex {
    fn build(grouped: HashMap<(i32, i32, i32), Vec<Tile>>, lw: u32, lh: u32) -> Self {
        let planes = grouped
            .into_iter()
            .map(|(k, v)| (k, PlaneTiles::build(v, lw, lh)))
            .collect();
        TileIndex { planes }
    }

    fn jobs(&self, key: (i32, i32, i32), rect: LevelRect, top: u32, out: &mut Vec<Job<usize>>) {
        if let Some(plane) = self.planes.get(&key) {
            plane.query(rect, top, out);
        }
    }
}

/// Where a subblock that starts `delta` base pixels from the level's origin
/// begins at downsample `ds`: its position in the level, and how many of its
/// stored pixels lie before the origin.
fn place(delta: i64, ds: u32) -> (u32, u32) {
    let at = delta.div_euclid(i64::from(ds.max(1)));
    if at >= 0 {
        (u32::try_from(at).unwrap_or(u32::MAX), 0)
    } else {
        (0, u32::try_from(-at).unwrap_or(u32::MAX))
    }
}

/// An opened CZI container.
pub struct Scan {
    czi: Arc<Czi>,
    scenes: Vec<Scene>,
    properties: Metadata,
}

impl Scan {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let source: Arc<dyn petunia_core::Source> = open_file(path.as_ref())?;
        Self::from_source(source)
    }

    /// Parse a CZI over an already-open [`petunia_core::Source`], such as an
    /// in-memory buffer, a ranged HTTP source, or another byte-range provider.
    ///
    /// [`Scan::open`] is this over the file ([`petunia_core::source::open_file`]).
    pub fn from_source(source: Arc<dyn petunia_core::Source>) -> Result<Self> {
        let (czi, xml) = Czi::from_source_with_xml(source)?;
        Self::from_czi_and_xml(Arc::new(czi), &xml)
    }

    fn from_czi_and_xml(czi: Arc<Czi>, xml: &str) -> Result<Self> {
        let meta = CziMeta::parse(xml);
        let scenes = build_scenes(&czi, &meta)?;
        let properties = build_properties(&meta);
        Ok(Scan { czi, scenes, properties })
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
            .scenes
            .iter()
            .map(|p| ImageParts {
                desc: p.desc.clone(),
                levels: p
                    .levels
                    .iter()
                    .map(|l| Arc::clone(l) as Arc<dyn petunia_core::LevelBackend>)
                    .collect(),
                channels: p.channels.clone(),
                icc_profile: None,
                default_plane: p.desc.middle_plane(),
            })
            .collect();
        let scenes: Vec<annotations::Bounds> = self.scenes.iter().map(|s| s.bounds).collect();
        let czi = Arc::clone(&self.czi);
        petunia_core::Scan::from_parts(images, self.properties.clone(), 0)
            .with_annotations(move || annotations::read(&czi.metadata_xml()?, &scenes))
    }
}

/// One CZI scene = one addressable image pyramid.
pub struct Scene {
    desc: ImageDesc,
    levels: Vec<std::sync::Arc<Level>>,
    /// What the XML says about each stored channel, empty when it says
    /// nothing indexable. See [`channel_descs`].
    channels: Vec<ChannelDesc>,
    bounds: annotations::Bounds,
}

/// One resolution level of one scene.
pub struct Level {
    czi: Arc<Czi>,
    info: LevelInfo,
    inner: u32, // samples per subblock pixel (1 gray, 3 rgb)
    pixel_type: PixelType,
    tiles: TileIndex,
}

impl Level {
    /// Stitch the covering subblocks of eff-channel `ec` at plane `(z, t)` into
    /// an inner-channel HWC image for the region `[y.0,y.1) x [x.0,x.1)`.
    fn stitch(&self, ec: i32, z: i32, t: i32, y: (u32, u32), x: (u32, u32)) -> Result<Array> {
        let (st, inner) = self.pixel_type.layout()?;
        let bpp = st.bytes() * inner as usize;
        let rect = LevelRect::new(x.0, y.0, x.1, y.1);
        let jobs = self.jobs((ec, z, t), rect, 0);
        // One subblock covering the whole region, and no other under it: the
        // decoded subblock is the region, with no copy into a canvas.
        if let [job] = jobs.as_slice() {
            let whole = LevelRect::new(0, 0, rect.width(), rect.height());
            if job.dst == whole && job.src == whole {
                let img = self.czi.decode_entry(self.entry(job.unit)?)?;
                if (img.width(), img.height(), img.channels()) == (rect.width(), rect.height(), inner)
                    && img.layout() == ChannelStorage::Interleaved
                {
                    return Ok(img);
                }
            }
        }
        let mut out = petunia_core::array::zeroed_for(rect.width() as usize * rect.height() as usize * bpp, jobs.len());
        let overlaps = overlapping(&jobs);
        self.paste_checked(Canvas::new(&mut out, rect.width(), rect.height(), bpp)?, &jobs, bpp, overlaps)?;
        Array::from_raw(out, [1, 1, rect.height(), rect.width(), inner], ChannelStorage::Interleaved, st)
    }

    /// The subblocks of eff-channel `ec` at plane `(z, t)` under `rect`, in
    /// directory order, each filling its part of the canvas rows from `top`.
    fn jobs(&self, (ec, z, t): (i32, i32, i32), rect: LevelRect, top: u32) -> Vec<Job<usize>> {
        let mut out = Vec::new();
        self.tiles.jobs((ec, z, t), rect, top, &mut out);
        out
    }

    /// Directory entry `unit`, for a decode. Every subblock names its own pixel
    /// type, and the level declares its first one's, so one whose samples
    /// differ is an error. Its pixels would be laid out at the wrong size.
    fn entry(&self, unit: usize) -> Result<&DirEntry> {
        let entry = &self.czi.directory()[unit];
        let own = PixelType::from_i32(entry.pixel_type)?;
        if own.layout()? != self.pixel_type.layout()? {
            return Err(Error::UnsupportedFormat(format!(
                "CZI: a subblock of {own:?} pixels in an image of {:?}",
                self.pixel_type
            )));
        }
        Ok(entry)
    }

    /// Decode the subblocks `jobs` name and paste each into `canvas`.
    ///
    /// Mosaic subblocks can overlap, and then a later one wins, so overlapping
    /// subblocks paste in directory order. Non-overlapping subblocks decode
    /// straight into the canvas via thread-local scratch without per-subblock
    /// output allocations.
    fn paste_checked(&self, canvas: Canvas, jobs: &[Job<usize>], bpp: usize, overlaps: bool) -> Result<()> {
        if !overlaps {
            return schedule::run_into(canvas, jobs, |job, dst| {
                self.czi.paste_entry_into(self.entry(job.unit)?, job.src, bpp, dst)
            });
        }
        schedule::run(
            canvas,
            jobs,
            Paste::InOrder,
            |job| self.czi.decode_entry_for_paste(self.entry(job.unit)?, job.src),
            |job, img, dst| {
                let s = job.src;
                let src = LevelRect::new(s.x0, s.y0, s.x1.min(img.width()), s.y1.min(img.height()));
                img.paste(src, bpp, dst);
            },
        )
    }

    fn bounds(&self, y: (u32, u32), x: (u32, u32)) -> Result<()> {
        if y.1 > self.info.height {
            return Err(Error::OutOfBounds {
                axis: "y",
                index: y.1,
                bound: self.info.height,
            });
        }
        if x.1 > self.info.width {
            return Err(Error::OutOfBounds {
                axis: "x",
                index: x.1,
                bound: self.info.width,
            });
        }
        Ok(())
    }
}

/// Native `LevelBackend`.
///
/// `decode` *is* this reader's decode, and it carries no axis checks. Core runs
/// those once against `LevelInfo::axes` above the trait.
impl LevelBackend for Level {
    fn info(&self) -> &LevelInfo {
        self.level_info()
    }

    fn decode(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
    ) -> petunia_core::Result<petunia_core::Array> {
        let (plane, c) = (sel.plane, sel.c);
        let (y, x) = ((rect.y0, rect.y1), (rect.x0, rect.x1));
        self.bounds(y, x)?;
        let inner = self.inner;
        let e0 = c.0 / inner;
        let e1 = (c.1 - 1) / inner;
        // Fast path: the whole channel range lives in one eff-channel subblock
        // (RGB 0..3 with inner=3, or a single gray channel).
        if e0 == e1 {
            let img = self.stitch(e0 as i32, plane.z as i32, plane.t as i32, y, x)?;
            let (s0, s1) = (c.0 - e0 * inner, c.1 - e0 * inner);
            return Ok(img.select_channels(s0, s1)?.to_layout(layout));
        }
        // Spans several eff-channels: the gather is planar, so convert once to
        // what was asked for rather than to interleaved and back.
        Ok(self
            .read((plane.t, plane.t + 1), c, (plane.z, plane.z + 1), y, x)?
            .to_layout(layout))
    }

    fn decode_into(&self, rect: LevelRect, sel: petunia_core::Selection, layout: ChannelStorage, out: &mut [u8]) -> Result<()> {
        let (plane, c) = (sel.plane, sel.c);
        let (z, t) = (plane.z as i32, plane.t as i32);
        let (st, inner) = self.pixel_type.layout()?;
        let (w, h) = (rect.width(), rect.height());
        // One eff-channel's subblocks interleaved, or gray channels stacked
        // as planes, which is what the canvas holds.
        let stack = if inner > 1 {
            (c.0 % inner == 0 && c.1 - c.0 == inner && layout == ChannelStorage::Interleaved)
                .then(|| (self.jobs(((c.0 / inner) as i32, z, t), rect, 0), h))
        } else if c.1 - c.0 == 1 || layout == ChannelStorage::Planar {
            (c.1 - c.0).checked_mul(h).map(|rows| {
                let mut jobs = Vec::new();
                for (ci, e) in (c.0..c.1).enumerate() {
                    self.tiles.jobs((e as i32, z, t), rect, ci as u32 * h, &mut jobs);
                }
                (jobs, rows)
            })
        } else {
            None
        };
        if let Some((jobs, rows)) = stack.filter(|_| !rect.is_empty()) {
            self.bounds((rect.y0, rect.y1), (rect.x0, rect.x1))?;
            let bpp = st.bytes() * inner as usize;
            let overlaps = overlapping(&jobs);
            blank_gaps(out, &jobs, w as u64 * rows as u64, overlaps);
            return self.paste_checked(Canvas::new(out, w, rows, bpp)?, &jobs, bpp, overlaps);
        }
        petunia_core::backend::fill_from(out, self.decode(rect, sel, layout)?.as_slice())
    }
}

impl Level {
    pub(crate) fn level_info(&self) -> &LevelInfo {
        &self.info
    }

    pub(crate) fn read(
        &self,
        t: (u32, u32),
        c: (u32, u32),
        z: (u32, u32),
        y: (u32, u32),
        x: (u32, u32),
    ) -> Result<Array> {
        self.bounds(y, x)?;
        let inner = self.inner;
        let out_h = y.1 - y.0;
        let out_w = x.1 - x.0;
        let n_t = t.1 - t.0;
        let n_c = c.1 - c.0;
        let n_z = z.1 - z.0;
        let bps = self.info.sample_type.bytes();
        let plane_bytes = out_h as usize * out_w as usize * bps;
        let planes = n_t as usize * n_c as usize * n_z as usize;
        let tiles = self.info.tiles_under(LevelRect::new(x.0, y.0, x.1, y.1)).saturating_mul(planes);
        let mut data = petunia_core::array::zeroed_for(planes * plane_bytes, tiles);
        let slab_row = |ti: u32, ci: u32, zi: u32| ((ti * n_c + ci) * n_z + zi) * out_h;

        if inner == 1 {
            // One sample per eff-channel, so each channel's subblocks fill its
            // own slab of rows, and every channel's subblocks share one run.
            let rows = [n_c, n_z, out_h].into_iter().try_fold(n_t, u32::checked_mul).ok_or_else(|| {
                Error::InvalidOperation {
                    operation: "read",
                    reason: format!("{n_t} x {n_c} x {n_z} planes of {out_h} rows overflow u32"),
                }
            })?;
            let rect = LevelRect::new(x.0, y.0, x.1, y.1);
            let mut jobs = Vec::new();
            for ti in 0..n_t {
                for zi in 0..n_z {
                    for ci in 0..n_c {
                        let plane = ((c.0 + ci) as i32, (z.0 + zi) as i32, (t.0 + ti) as i32);
                        self.tiles.jobs(plane, rect, slab_row(ti, ci, zi), &mut jobs);
                    }
                }
            }
            let overlaps = overlapping(&jobs);
            self.paste_checked(Canvas::new(&mut data, out_w, rows, bps)?, &jobs, bps, overlaps)?;
            return Array::from_raw(data, [n_t, n_z, out_h, out_w, n_c], ChannelStorage::Planar, self.info.sample_type);
        }

        for ti in 0..n_t {
            for zi in 0..n_z {
                let e_start = c.0 / inner;
                let e_end = (c.1 - 1) / inner;
                for e in e_start..=e_end {
                    let img = self.stitch(e as i32, (z.0 + zi) as i32, (t.0 + ti) as i32, y, x)?;
                    // The samples of one eff-channel that the request touches
                    // are a contiguous run, so one gather serves them all. The
                    // destination slabs are *not* contiguous - C strides by
                    // n_z here - so they still go out one at a time.
                    let s0 = c.0.saturating_sub(e * inner).min(inner);
                    let s1 = (c.1 - e * inner).min(inner);
                    if s1 <= s0 {
                        continue;
                    }
                    let planar = img
                        .select_channels(s0, s1)?
                        .to_layout(ChannelStorage::Planar);
                    for (j, si) in (s0..s1).enumerate() {
                        let out_ci = e * inner + si - c.0;
                        let off = ((ti as usize * n_c as usize + out_ci as usize) * n_z as usize
                            + zi as usize)
                            * plane_bytes;
                        data[off..off + plane_bytes].copy_from_slice(
                            &planar.as_slice()[j * plane_bytes..(j + 1) * plane_bytes],
                        );
                    }
                }
            }
        }
        Array::from_raw(
            data,
            [n_t, n_z, out_h, out_w, n_c],
            ChannelStorage::Planar,
            self.info.sample_type,
        )
    }

}

/// Clear `out` unless `jobs` fill each of its `area` pixels exactly once.
///
/// A mosaic leaves gaps between subblocks, which read as zeros, and a
/// caller's buffer holds whatever it held there.
fn blank_gaps(out: &mut [u8], jobs: &[Job<usize>], area: u64, overlaps: bool) {
    let filled: u64 = jobs.iter().map(|job| job.dst.width() as u64 * job.dst.height() as u64).sum();
    if filled != area || overlaps {
        out.fill(0);
    }
}

/// Whether any two of `jobs` fill overlapping parts of the canvas.
fn overlapping(jobs: &[Job<usize>]) -> bool {
    if jobs.len() <= 1 {
        return false;
    }
    let mut dst: Vec<LevelRect> = jobs.iter().map(|job| job.dst).filter(|d| !d.is_empty()).collect();
    if dst.len() <= 1 {
        return false;
    }
    dst.sort_by_key(|d| (d.y0, d.x0));
    // Sorted by top edge, so a rectangle can only meet the ones after it that
    // start above its bottom edge.
    dst.iter().enumerate().any(|(i, a)| {
        dst[i + 1..].iter().take_while(|b| b.y0 < a.y1).any(|b| b.x0 < a.x1 && a.x0 < b.x1)
    })
}

/// Coordinates extracted from a [`DirEntry`] in a single pass over its dims.
struct EntryCoords {
    entry: usize,
    x: i32,
    y: i32,
    size_x: i32,
    size_y: i32,
    stored_x: i32,
    stored_y: i32,
    c: i32,
    z: i32,
    t: i32,
    ds: u32,
}

impl EntryCoords {
    fn from_entry(entry: usize, e: &crate::segment::DirEntry) -> Self {
        let (mut x, mut y, mut c, mut z, mut t) = (0, 0, 0, 0, 0);
        let (mut size_x, mut size_y) = (1, 1);
        let (mut stored_x, mut stored_y) = (0, 0);
        for d in &e.dims {
            match d.dim {
                b'X' => {
                    x = d.start;
                    size_x = d.size;
                    stored_x = d.stored_size;
                }
                b'Y' => {
                    y = d.start;
                    size_y = d.size;
                    stored_y = d.stored_size;
                }
                b'C' => c = d.start,
                b'Z' => z = d.start,
                b'T' => t = d.start,
                _ => {}
            }
        }
        let ds = if stored_x > 0 && size_x > stored_x {
            ((size_x as f64 / stored_x as f64).round() as u32).max(1)
        } else {
            1
        };
        EntryCoords { entry, x, y, size_x, size_y, stored_x, stored_y, c, z, t, ds }
    }
}

/// Group subblocks into scenes and pyramid levels.
fn build_scenes(czi: &Arc<Czi>, meta: &CziMeta) -> Result<Vec<Scene>> {
    // Partition directory entries by scene in a single pass.
    let mut by_scene: HashMap<i32, Vec<usize>> = HashMap::new();
    for (i, e) in czi.directory().iter().enumerate() {
        by_scene.entry(e.start(b'S')).or_default().push(i);
    }
    let mut scene_ids: Vec<i32> = by_scene.keys().copied().collect();
    scene_ids.sort_unstable();

    let mut scenes = Vec::with_capacity(scene_ids.len());
    for &sid in &scene_ids {
        let Some(entries) = by_scene.remove(&sid) else {
            continue;
        };
        if entries.is_empty() {
            continue;
        }

        // Pixel type / inner samples from the scene's base subblock.
        let base_pt = PixelType::from_i32(czi.directory()[entries[0]].pixel_type)?;
        let (sample_type, inner) = base_pt.layout()?;
        let eff_c = meta.size_c.max(1);
        let total_c = eff_c * inner;

        // Extract coordinates once per entry and group by downsample.
        let (mut ox, mut oy) = (i32::MAX, i32::MAX);
        // The far edges in 64 bits: a directory entry's position plus its size
        // can pass i32::MAX, and only a valid scene is sure not to.
        let (mut ex, mut ey) = (i64::MIN, i64::MIN);
        let mut by_ds: HashMap<u32, Vec<EntryCoords>> = HashMap::new();
        for &ei in &entries {
            let ec = EntryCoords::from_entry(ei, &czi.directory()[ei]);
            if ec.ds == 1 {
                ox = ox.min(ec.x);
                oy = oy.min(ec.y);
                ex = ex.max(i64::from(ec.x) + i64::from(ec.size_x));
                ey = ey.max(i64::from(ec.y) + i64::from(ec.size_y));
            }
            by_ds.entry(ec.ds).or_default().push(ec);
        }
        if ox == i32::MAX {
            return Err(Error::InvalidFormat(format!(
                "CZI scene {sid} has no base-level subblocks"
            )));
        }
        let extent = |far: i64, near: i32| {
            u32::try_from((far - i64::from(near)).max(0))
                .map_err(|_| Error::InvalidFormat(format!("CZI scene {sid} is more than 2^32 samples across")))
        };
        let ext_x = extent(ex, ox)?;
        let ext_y = extent(ey, oy)?;

        let mut downsamples: Vec<u32> = by_ds.keys().copied().collect();
        downsamples.sort_unstable();

        let (channel_storage, photometric) = channel_layout(eff_c, inner);
        let axes = Axes {
            z: AxisExtent::of(meta.size_z),
            c: AxisExtent::of(total_c),
            t: AxisExtent::of(meta.size_t),
            dimension_order: DimensionOrder::default(),
        };

        let mut levels = Vec::with_capacity(downsamples.len());
        for &ds in &downsamples {
            let lw = ext_x.div_ceil(ds).max(1);
            let lh = ext_y.div_ceil(ds).max(1);
            let ds_entries = by_ds.remove(&ds).unwrap_or_default();
            let mut first_wh: Option<(u32, u32)> = None;
            let mut grouped: HashMap<(i32, i32, i32), Vec<Tile>> = HashMap::new();
            for ec in ds_entries {
                let (px, skip_x) = place(i64::from(ec.x) - i64::from(ox), ds);
                let (py, skip_y) = place(i64::from(ec.y) - i64::from(oy), ds);
                let sw = crate::segment::stored_extent(ec.stored_x, ec.size_x)?;
                let sh = crate::segment::stored_extent(ec.stored_y, ec.size_y)?;
                first_wh.get_or_insert((sw, sh));
                grouped.entry((ec.c, ec.z, ec.t)).or_default().push(Tile {
                    entry: ec.entry,
                    px,
                    py,
                    skip_x,
                    skip_y,
                    w: sw,
                    h: sh,
                });
            }
            let (tw, th) = first_wh.unwrap_or((lw, lh));
            let tiles = TileIndex::build(grouped, lw, lh);
            levels.push(Level {
                czi: Arc::clone(czi),
                info: LevelInfo {
                    width: lw,
                    height: lh,
                    tile_width: lw.min(tw),
                    tile_height: lh.min(th),
                    downsample: ds as f64,
                    sample_type,
                    channel_storage,
                    photometric,
                    axes,
                },
                inner,
                pixel_type: base_pt,
                tiles,
            });
        }
        levels.sort_by(|a, b| a.info.downsample.partial_cmp(&b.info.downsample).unwrap());

        let base = &levels[0].info;
        let name = if scene_ids.len() > 1 {
            Some(format!("Scene {sid}"))
        } else {
            None
        };
        let desc = ImageDesc {
            role: ImageRole::Pyramid,
            name,
            base_dimensions: (base.width, base.height),
            level_count: levels.len(),
            sample_type,
            channel_storage,
            photometric,
            axes,
        };
        let levels = levels.into_iter().map(std::sync::Arc::new).collect();
        scenes.push(Scene { desc, levels, channels: channel_descs(meta, eff_c, inner), bounds: [i64::from(ox), i64::from(oy), ex, ey] });
    }
    Ok(scenes)
}

fn channel_layout(eff_c: u32, inner: u32) -> (ChannelStorage, Photometric) {
    if eff_c == 1 && inner > 1 {
        (
            ChannelStorage::Interleaved,
            Photometric::from_samples(inner),
        )
    } else if eff_c * inner == 1 {
        (ChannelStorage::Planar, Photometric::Grayscale)
    } else {
        (ChannelStorage::Planar, Photometric::Multichannel)
    }
}

fn build_properties(meta: &CziMeta) -> Metadata {
    let mut p = Metadata::new();
    p.insert(metadata::VENDOR, "zeiss-czi");
    if let Some(mpp) = meta.mpp_x {
        p.insert(metadata::MPP_X, mpp.to_string());
    }
    if let Some(mpp) = meta.mpp_y {
        p.insert(metadata::MPP_Y, mpp.to_string());
    }
    if let Some(mpp) = meta.mpp_z {
        p.insert(metadata::MPP_Z, mpp.to_string());
    }
    for (i, ch) in meta.channels.iter().enumerate() {
        if let Some(name) = &ch.name {
            p.insert(format!("czi.channel_{i}"), name.clone());
        }
        if let Some(dye) = &ch.dye {
            p.insert(format!("czi.channel_{i}.dye"), dye.clone());
        }
        if let Some([r, g, b]) = ch.color {
            p.insert(format!("czi.channel_{i}.color"), format!("{r:02X}{g:02X}{b:02X}"));
        }
    }
    p
}

/// The channel descriptions a scene carries, in `petunia_core` terms.
///
/// Empty unless the XML declares exactly one `<Channel>` per stored channel.
/// A shorter list cannot be indexed by channel without guessing which channel
/// each entry belongs to, and guessing wrong labels a fluorophore with its
/// neighbour's name.
///
/// Empty too for an interleaved pixel type, where `inner > 1` and a CZI channel
/// is a whole RGB triple rather than one sample. The triple's channels are
/// red, green and blue by the pixel type's own definition, which
/// [`Photometric`] already states.
fn channel_descs(meta: &CziMeta, eff_c: u32, inner: u32) -> Vec<ChannelDesc> {
    if inner != 1 || meta.channels.len() != eff_c as usize {
        return Vec::new();
    }
    meta.channels
        .iter()
        .map(|c| ChannelDesc {
            label: c.name.clone().or_else(|| c.dye.clone()),
            color: c.color,
            window: None,
            active: true,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::place;

    /// A directory entry's size is a signed number. A scene with a negative
    /// one is refused when it opens, where it used to open with a subblock
    /// four thousand million pixels wide over its other subblocks.
    #[test]
    fn a_scene_with_a_subblock_of_negative_size_does_not_open() {
        use crate::segment::testing::{file, gray8};
        let open = |blocks: &[crate::segment::testing::Block]| {
            let source = petunia_core::source::MemSource::new(file("<x/>", blocks));
            super::Scan::from_source(std::sync::Arc::new(source))
        };
        assert!(open(&[gray8(0, 0, 4, 3), gray8(4, 0, 4, 3)]).is_ok());
        for axis in 0..2 {
            let mut bad = gray8(4, 0, 4, 3);
            bad.dims[axis].2 = -4;
            bad.dims[axis].3 = 0;
            let err = open(&[gray8(0, 0, 4, 3), bad]).err().expect("refused").to_string();
            assert!(err.contains("-4"), "{err}");
        }
    }

    /// A subblock at or past the origin sits where its start falls; one that
    /// starts before it sits at 0 with its leading pixels skipped, instead of
    /// wrapping to a position billions of pixels away.
    #[test]
    fn a_subblock_before_the_origin_is_skipped_into() {
        assert_eq!(place(0, 4), (0, 0));
        assert_eq!(place(1024, 4), (256, 0));
        assert_eq!(place(1027, 4), (256, 0));
        assert_eq!(place(-4, 4), (0, 1));
        assert_eq!(place(-1, 4), (0, 1));
        assert_eq!(place(-512, 8), (0, 64));
        assert_eq!(place(-512, 1), (0, 512));
    }

    /// A grid lists a tile once per cell it lies over, so tiles as wide as the
    /// level would fill every cell of it. Such a plane keeps no grid, and its
    /// reads find the same tiles.
    #[test]
    fn tiles_that_cover_the_level_make_no_grid() {
        use super::{LevelRect, PlaneTiles, Tile};

        let side = 1 << 20;
        let tile = |entry: usize, px, py, size| Tile { entry, px, py, skip_x: 0, skip_y: 0, w: size, h: size };
        // The first tile sets the size of a cell.
        let mut tiles = vec![tile(0, 0, 0, 4096)];
        tiles.extend((1..200).map(|i| tile(i, i as u32, 0, side)));
        let plane = PlaneTiles::build(tiles, side, side);
        assert!(plane.grid.is_none());
        let mut jobs = Vec::new();
        plane.query(LevelRect::new(100, 9000, 164, 9064), 0, &mut jobs);
        let found: Vec<usize> = jobs.iter().map(|j| j.unit).collect();
        assert_eq!(found, (1..164).collect::<Vec<_>>());

        // Tiles over a cell or a few each keep it.
        let mosaic = (0..200).map(|i| tile(i, (i as u32 % 20) * 3700, (i as u32 / 20) * 3700, 4096)).collect();
        assert!(PlaneTiles::build(mosaic, 80_000, 40_000).grid.is_some());
    }

    #[test]
    fn spatial_tile_index_matches_linear_scan_in_directory_order() {
        use super::{LevelRect, PlaneTiles, Tile};
        let mut tiles = Vec::new();
        let mut entry = 0usize;
        // 10 x 10 overlapping mosaic (pitch 240, tile 256) plus an origin-clipped tile.
        tiles.push(Tile { entry, px: 0, py: 0, skip_x: 10, skip_y: 8, w: 256, h: 256 });
        entry += 1;
        for row in 0..10u32 {
            for col in 0..10u32 {
                tiles.push(Tile {
                    entry,
                    px: col * 240,
                    py: row * 240,
                    skip_x: 0,
                    skip_y: 0,
                    w: 256,
                    h: 256,
                });
                entry += 1;
            }
        }
        let lw = 10 * 240 + 256;
        let lh = 10 * 240 + 256;
        let plane = PlaneTiles::build(tiles.clone(), lw, lh);
        assert!(plane.grid.is_some());
        for rect in [
            LevelRect::new(0, 0, 100, 100),
            LevelRect::new(235, 235, 260, 260),
            LevelRect::new(500, 700, 1300, 1500),
            LevelRect::new(0, 0, lw, lh),
            LevelRect::new(lw - 10, lh - 10, lw, lh),
        ] {
            let mut got = Vec::new();
            plane.query(rect, 0, &mut got);
            let want: Vec<_> = tiles.iter().filter_map(|t| t.to_job(rect, 0)).collect();
            assert_eq!(got.len(), want.len(), "rect={rect:?}");
            for (g, w) in got.iter().zip(&want) {
                assert_eq!((g.unit, g.src, g.dst), (w.unit, w.src, w.dst), "rect={rect:?}");
            }
        }
    }
}
