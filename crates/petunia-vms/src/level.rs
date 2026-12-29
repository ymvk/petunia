// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The two [`petunia_core::LevelBackend`] impls of the VMS pyramid.
//!
//! - [`MapLevel`] wraps the `MapFile` JPEG, read through its restart
//!   intervals a strip at a time. Used as the lower-resolution overview
//!   pyramid level.
//! - [`BaseLevel`] wraps the tile grid, whose partial decode is driven by the
//!   per-tile restart-marker scan.

use std::fs;
use std::io::Read;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};

use petunia_codec::jpeg::partial::JpegInfo;
use petunia_core::cache::Releasable;
use petunia_core::concurrency::{inner_parallelism, pin, shared_parallelism};
use petunia_core::schedule::{self, Canvas, DstRows, Job};
use petunia_core::source::with_scratch;
use petunia_core::{Array, Axes, AxisExtent, ChannelStorage, LevelInfo, LevelRect, Photometric, SampleType};
use petunia_core::{Plane, TileCache, TileKey};

use crate::decode;
use crate::error::{Error, Result};
use crate::grid::{Tile, TileGrid};
use crate::index::{self, Span, TileIndex};
use crate::partial;
use crate::restart;

/// Map (overview) pyramid level.
///
/// The MapFile is a single JPEG covering the whole slide at a lower resolution.
/// A map with restart intervals that divide its MCU rows is kept as its bytes
/// and their intervals. A read on one thread decodes the intervals under it
/// straight into its pixels. A small read with threads to spare decodes the
/// `BLOCK_ROWS` x `BLOCK_COLS` blocks under it, in parallel bands, and
/// keeps them for the reads after it. A 512 px tile split eight ways gave
/// each thread too little to decode, and a walk on eight threads took twice
/// as long that way. Decoded whole, the map of a 40x slide held 366 MB from
/// its first read on, and kept as full-width 512-row strips, a walk of its
/// tiles held 100 MB.
/// A map without such intervals is decoded whole once and kept.
pub struct MapLevel {
    info: LevelInfo,
    path: PathBuf,
    /// What the first read made of the map, kept until the level is
    /// released.
    map: Releasable<Map>,
    /// Decoded blocks of an indexed map, keyed by their index in raster
    /// order.
    blocks: TileCache,
}

/// A map once it has been read.
enum Map {
    /// Restart intervals index its stream. The bytes are held, and a region
    /// decodes from the intervals under it.
    Indexed(MapStream),
    /// A map without such intervals, decoded whole once. Its bytes are not
    /// kept.
    Whole(Array),
    /// A map that did not decode. The message is kept, so a malformed
    /// MapFile is not parsed again on every read, and each read is refused
    /// with it. `petunia_core::Error` is not `Clone`, which is why it is a
    /// message.
    Failed(String),
}

impl MapLevel {
    /// Open the MapFile JPEG and parse only its header to populate LevelInfo.
    ///
    /// Decode is deferred until first read.
    pub fn open(path: PathBuf, base_width: u32, _base_height: u32) -> Result<Self> {
        let mut file = fs::File::open(&path).map_err(|e| {
            Error::InvalidFormat(format!("VMS MapFile {}: read failed: {e}", path.display()))
        })?;
        // Read only a prefix large enough to cover the JPEG headers (SOF + SOS),
        // growing 4x if large APP/metadata segments push the scan header further
        // into the file.
        let mut bytes = Vec::new();
        let mut chunk = 64 * 1024usize;
        let parsed = loop {
            let start = bytes.len();
            bytes.resize(start + chunk, 0);
            let mut read_total = 0;
            while read_total < chunk {
                match file.read(&mut bytes[start + read_total..]) {
                    Ok(0) => break,
                    Ok(n) => read_total += n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        return Err(Error::InvalidFormat(format!(
                            "VMS MapFile {}: read failed: {e}",
                            path.display()
                        )));
                    }
                }
            }
            bytes.truncate(start + read_total);
            let eof = read_total < chunk;
            match petunia_codec::jpeg::partial::parse(&bytes) {
                Ok(info) => break info,
                Err(e) if eof => {
                    return Err(Error::InvalidFormat(format!(
                        "VMS MapFile {}: header parse failed: {e}",
                        path.display()
                    )));
                }
                Err(_) => {
                    chunk = chunk.saturating_mul(4);
                }
            }
        };
        let width = parsed.width as u32;
        let height = parsed.height as u32;
        if width == 0 || height == 0 {
            return Err(Error::InvalidFormat(format!(
                "VMS MapFile {}: SOF dims 0x0",
                path.display()
            )));
        }
        let downsample = base_width as f64 / width as f64;
        let info = LevelInfo {
            width,
            height,
            // Map file is a single JPEG - treat it as one big tile so the
            // tile-aligned fast path inside `decode` reduces to
            // "decode the whole thing once" for any read.
            tile_width: width,
            tile_height: height,
            downsample,
            sample_type: SampleType::U8,
            channel_storage: ChannelStorage::Interleaved,
            photometric: Photometric::Rgb,
            axes: Axes { c: AxisExtent::of(3), ..Axes::default() },
        };
        // The file's bytes go here; the first read reads the file again.
        Ok(Self { info, path, map: Releasable::new(), blocks: TileCache::new(BLOCK_CACHE_BYTES) })
    }

    /// The MapFile's bytes.
    fn file(&self) -> Result<Vec<u8>> {
        fs::read(&self.path)
            .map_err(|e| Error::InvalidFormat(format!("VMS MapFile {}: read failed: {e}", self.path.display())))
    }

    /// The map as the first read made it, read once.
    ///
    /// A map with restart intervals that divide its MCU rows keeps its bytes
    /// and the intervals' starts. Any other is decoded whole from the same
    /// bytes, in one pass, and a decode that fails is kept as its message.
    /// `Releasable` builds one at a time, so when a viewer's decode pool fires
    /// many reads at a map at once, one thread reads or decodes it and the
    /// rest wait for the result. A file that cannot be read or parsed is not
    /// kept, and the next read tries again.
    fn map(&self) -> Result<Arc<Map>> {
        self.map.get_or_try_init(|| {
            let bytes = self.file()?;
            let info = petunia_codec::jpeg::partial::parse(&bytes)?;
            let starts = if info.restart_interval == 0 {
                None
            } else {
                restart::find_markers(&bytes, &info).ok().and_then(|m| partial::restart_starts(&info, &m))
            };
            if let Some(starts) = starts {
                let mcu_h = info.mcu_h.max(1);
                let band_least = info.band_least(0);
                return Ok(Map::Indexed(MapStream { bytes, starts, info, mcu_h, band_least }));
            }
            Ok(match self.whole(&bytes) {
                Ok(img) => Map::Whole(img),
                Err(e) => Map::Failed(format!("{e}")),
            })
        })
    }

    /// The whole MapFile, decoded and checked against its header's size.
    fn whole(&self, bytes: &[u8]) -> Result<Array> {
        let img = decode::decode_rgb(bytes)?;
        if img.width() != self.info.width || img.height() != self.info.height {
            return Err(Error::InvalidFormat(format!(
                "VMS MapFile {}: decoded {}x{}, header said {}x{}",
                self.path.display(),
                img.width(),
                img.height(),
                self.info.width,
                self.info.height,
            )));
        }
        Ok(img)
    }

    fn read_region_inner(&self, y0: u32, y1: u32, x0: u32, x1: u32) -> Result<Array> {
        self.check(y0, y1, x0, x1)?;
        let out_h = y1 - y0;
        let out_w = x1 - x0;
        let bpp = 3usize;
        if out_w == 0 || out_h == 0 {
            return Ok(Array::new([1, 1, out_h, out_w, 3], ChannelStorage::Interleaved, SampleType::U8));
        }
        let mut out = petunia_core::array::zeroed(out_w as usize * out_h as usize * bpp);
        self.copy_region(y0, y1, x0, x1, &mut out)?;
        Array::from_raw(out, [1, 1, out_h, out_w, 3], ChannelStorage::Interleaved, SampleType::U8)
    }

    fn check(&self, y0: u32, y1: u32, x0: u32, x1: u32) -> Result<()> {
        if y1 > self.info.height {
            return Err(Error::OutOfBounds {
                axis: "y",
                index: y1,
                bound: self.info.height,
            });
        }
        if x1 > self.info.width {
            return Err(Error::OutOfBounds {
                axis: "x",
                index: x1,
                bound: self.info.width,
            });
        }
        if y0 > y1 || x0 > x1 {
            return Err(Error::InvalidFormat(format!(
                "VMS map: invalid region y={y0}..{y1} x={x0}..{x1}"
            )));
        }
        Ok(())
    }

    /// The whole map reduced `2^shift` times in each direction, 0 for its own
    /// size.
    ///
    /// A map with restart intervals that divide its MCU rows decodes in bands
    /// of whole reduced MCU rows on the thread budget, each band reading only
    /// its own intervals; any other map decodes in one pass.
    fn scaled(&self, bytes: &[u8], shift: u32) -> Result<Array> {
        let info = petunia_codec::jpeg::partial::parse(bytes)?;
        let starts = if info.restart_interval == 0 {
            None
        } else {
            restart::find_markers(bytes, &info).ok().and_then(|m| partial::restart_starts(&info, &m))
        };
        let Some(starts) = starts else {
            return match shift {
                0 => decode::decode_rgb(bytes),
                _ => decode::decode_rgb_reduced(bytes, shift),
            };
        };
        self.scaled_indexed(bytes, &starts, &info, shift)
    }

    /// Decode an already-indexed map reduced `2^shift` times in each direction.
    fn scaled_indexed(&self, bytes: &[u8], starts: &[u64], info: &JpegInfo, shift: u32) -> Result<Array> {
        let (w, h) = (self.info.width.div_ceil(1 << shift), self.info.height.div_ceil(1 << shift));
        let mcu_h = (info.mcu_h >> shift).max(1);
        let mut out = vec![0u8; w as usize * h as usize * 3];
        schedule::run_bands(Canvas::new(&mut out, w, h, 3)?, 0, mcu_h, info.band_least(shift), |rows, dst| {
            decode::decode_rgb_rect(bytes, Some(starts), shift, LevelRect::new(0, rows.start, w, rows.end), dst)
        })?;
        Array::from_raw(out, [1, 1, h, w, 3], ChannelStorage::Interleaved, SampleType::U8)
    }

    /// Write the region `[y0..y1) x [x0..x1)` into `out`, which holds exactly
    /// its RGB pixels. They are decoded from the restart intervals under it,
    /// copied out of the cached blocks under a small read on several threads,
    /// or taken out of the whole map for a map without intervals.
    fn copy_region(&self, y0: u32, y1: u32, x0: u32, x1: u32, out: &mut [u8]) -> Result<()> {
        let map = self.map()?;
        let stream = match &*map {
            Map::Indexed(stream) => stream,
            Map::Whole(img) => {
                copy_from_whole(img, y0, y1, x0, x1, out);
                return Ok(());
            }
            Map::Failed(why) => return Err(Error::InvalidFormat(why.clone())),
        };
        let starts = &stream.starts[..];
        let rect = LevelRect::new(x0, y0, x1, y1);
        let (bh, bw) = (BLOCK_ROWS.div_ceil(stream.mcu_h) * stream.mcu_h, BLOCK_COLS);
        let (rows, cols) = (y0 / bh..=(y1 - 1) / bh, x0 / bw..=(x1 - 1) / bw);
        if inner_parallelism() == 1 || rows.clone().count() * cols.clone().count() > 4 {
            return decode_bands(&stream.bytes, starts, (stream.mcu_h, stream.band_least), rect, out);
        }
        let out_stride = (x1 - x0) as usize * 3;
        for by in rows {
            for bx in cols.clone() {
                let block = LevelRect::new(
                    bx * bw,
                    by * bh,
                    ((bx + 1) * bw).min(self.info.width),
                    ((by + 1) * bh).min(self.info.height),
                );
                let img = self.block(stream, starts, by * self.info.width.div_ceil(bw) + bx, block)?;
                let in_stride = block.width() as usize * 3;
                let (cx0, cx1) = (x0.max(block.x0), x1.min(block.x1));
                let n = (cx1 - cx0) as usize * 3;
                for y in y0.max(block.y0)..y1.min(block.y1) {
                    let src = (y - block.y0) as usize * in_stride + (cx0 - block.x0) as usize * 3;
                    let dst = (y - y0) as usize * out_stride + (cx0 - x0) as usize * 3;
                    out[dst..dst + n].copy_from_slice(&img.as_slice()[src..src + n]);
                }
            }
        }
        Ok(())
    }

    /// Block `k`, covering `rect`, decoded on a miss. The threads that miss on
    /// it meanwhile wait for that one decode, so it runs on the threads of
    /// everyone waiting.
    fn block(&self, stream: &MapStream, starts: &[u64], k: u32, rect: LevelRect) -> Result<Arc<Array>> {
        let key = TileKey::new(0, 0, Plane::ZERO, (0, 3), u64::from(k));
        self.blocks.get_or_insert_with(key, || {
            // An evicted block's buffer when there is one; the decode writes
            // every byte of it.
            let mut buf = self.blocks.buffer(rect.width() as usize * rect.height() as usize * 3);
            pin(shared_parallelism(), || decode_bands(&stream.bytes, starts, (stream.mcu_h, stream.band_least), rect, &mut buf))?;
            Array::from_raw(buf, [1, 1, rect.height(), rect.width(), 3], ChannelStorage::Interleaved, SampleType::U8)
        })
    }

}

/// Copy the region `[y0..y1) x [x0..x1)` of a map decoded whole into `out`,
/// which holds exactly its RGB pixels.
fn copy_from_whole(img: &Array, y0: u32, y1: u32, x0: u32, x1: u32, out: &mut [u8]) {
    let bpp = 3usize;
    let in_stride = img.width() as usize * bpp;
    let out_stride = (x1 - x0) as usize * bpp;
    for r in 0..(y1 - y0) as usize {
        let src_off = (y0 as usize + r) * in_stride + x0 as usize * bpp;
        let dst_off = r * out_stride;
        out[dst_off..dst_off + out_stride].copy_from_slice(&img.as_slice()[src_off..src_off + out_stride]);
    }
}

/// Native `LevelBackend`.
///
/// `decode` *is* this reader's decode, and it carries no axis checks. Core runs
/// those once against `LevelInfo::axes` above the trait.
impl petunia_core::LevelBackend for MapLevel {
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
        Ok(self.read_region_inner(y.0, y.1, x.0, x.1)?.select_channels(c.0, c.1)?.to_layout(layout))
    }

    fn decode_into(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
        out: &mut [u8],
    ) -> petunia_core::Result<()> {
        // A buffer of the wrong size takes the default, which refuses it.
        let fits = out.len() == rect.width() as usize * rect.height() as usize * 3;
        if sel.c == (0, 3) && layout == ChannelStorage::Interleaved && fits && !rect.is_empty() {
            self.check(rect.y0, rect.y1, rect.x0, rect.x1)?;
            return self.copy_region(rect.y0, rect.y1, rect.x0, rect.x1, out);
        }
        petunia_core::backend::fill_from(out, self.decode(rect, sel, layout)?.as_slice())
    }

    fn decode_reduced(&self, sel: petunia_core::Selection, shift: u32) -> petunia_core::Result<Option<Array>> {
        if sel.c != (0, 3) {
            return Ok(None);
        }
        match self.map.get().as_deref() {
            // A map already decoded whole is a copy away from any read.
            Some(Map::Whole(_)) => Ok(None),
            // One whose bytes and intervals are already held decodes directly.
            Some(Map::Indexed(stream)) => Ok(Some(self.scaled_indexed(&stream.bytes, &stream.starts, &stream.info, shift)?)),
            // One not read yet, or that failed, is read for this alone.
            Some(Map::Failed(_)) | None => Ok(Some(self.scaled(&self.file()?, shift)?)),
        }
    }

    fn release(&self) {
        self.map.release();
        self.blocks.clear();
    }
}

/// The rows of each block of the map a small read on several threads decodes
/// and keeps, 512 rounded up to whole MCU rows.
const BLOCK_ROWS: u32 = 512;

/// The columns of each block, eight 512 px tiles' worth, so a tile's threads
/// share the decode of the seven tiles after it.
const BLOCK_COLS: u32 = 4096;

/// The most decoded blocks a map keeps, two of 512 x 4096 RGB pixels, which
/// a tile read crosses at most, side by side; the cache keeps the buffers of
/// up to two more it evicted, to decode the next blocks into.
const BLOCK_CACHE_BYTES: usize = 12 << 20;

/// The map's stored bytes and the offset of each restart interval in them.
struct MapStream {
    bytes: Vec<u8>,
    starts: Vec<u64>,
    info: JpegInfo,
    mcu_h: u32,
    /// The least MCU rows a band of the map holds.
    band_least: u32,
}

/// Decode `rect` of the map into `out`, which holds exactly its RGB pixels, in
/// bands of whole MCU rows on the thread budget, each band reading only its
/// own restart intervals.
fn decode_bands(bytes: &[u8], starts: &[u64], (mcu_h, least): (u32, u32), rect: LevelRect, out: &mut [u8]) -> Result<()> {
    let mcu_h = mcu_h.max(1);
    schedule::run_bands(Canvas::new(out, rect.width(), rect.height(), 3)?, rect.y0 % mcu_h, mcu_h, least, |rows, dst| {
        let at = LevelRect::new(rect.x0, rect.y0 + rows.start, rect.x1, rect.y0 + rows.end);
        decode::decode_rgb_rect(bytes, Some(starts), 0, at, dst)
    })
}

impl MapLevel {
    pub(crate) fn level_info(&self) -> &LevelInfo {
        &self.info
    }

}

/// Decode the macro associated image (slide label) on demand.
pub fn decode_macro(path: &Path) -> Result<Array> {
    let bytes = fs::read(path).map_err(|e| {
        Error::InvalidFormat(format!(
            "VMS MacroImage {}: read failed: {e}",
            path.display()
        ))
    })?;
    decode::decode_rgb(&bytes)
}

/// Base pyramid level.
///
/// Carries the [`LevelInfo`] and the source of every tile JPEG via
/// [`TileGrid`]. `decode` dispatches to the partial-decode path
/// (`read_region_inner`) for arbitrary regions and the single-JPEG fast path
/// for tile-aligned requests.
pub struct BaseLevel {
    info: LevelInfo,
    grid: Arc<TileGrid>,
    /// Each tile's restart intervals, found as reads need them.
    index: Vec<RwLock<Slot>>,
    /// The slide's optimisation file, when its manifest names one.
    hints_path: Option<PathBuf>,
    /// The optimisation file's row hints for each tile, read on the first
    /// read of any tile.
    hints: OnceLock<Vec<Vec<u64>>>,
}

/// What a tile's [`BaseLevel::index`] slot holds.
enum Slot {
    /// Nothing yet, before the tile's first read.
    Unread,
    /// The tile has no restart intervals that divide its rows, so it is read
    /// whole.
    Whole,
    /// The tile's restart intervals found so far.
    Indexed(TileIndex),
}

impl BaseLevel {
    /// The base level of the tiles of `grid`, with the slide's optimisation
    /// file at `hints_path`, if it has one.
    pub fn new(grid: Arc<TileGrid>, hints_path: Option<PathBuf>) -> Self {
        let info = LevelInfo {
            width: grid.total_width(),
            height: grid.total_height(),
            // Use the (0,0) tile's JPEG dims as the "tile" reported
            // through `Tiles::native()`. Tile-grid tiles aren't
            // uniform-size at the bottom / right edges of the
            // virtual base level, but the (0,0) tile gives a
            // sensible value for the synthetic-tile iterator.
            tile_width: grid
                .tile(0, 0)
                .map(|t| t.width())
                .unwrap_or(grid.total_width()),
            tile_height: grid
                .tile(0, 0)
                .map(|t| t.height())
                .unwrap_or(grid.total_height()),
            downsample: 1.0,
            sample_type: SampleType::U8,
            channel_storage: ChannelStorage::Interleaved,
            photometric: Photometric::Rgb,
            axes: Axes { c: AxisExtent::of(3), ..Axes::default() },
        };
        let n = (grid.cols() as usize) * (grid.rows() as usize);
        Self {
            info,
            grid,
            index: (0..n).map(|_| RwLock::new(Slot::Unread)).collect(),
            hints_path,
            hints: OnceLock::new(),
        }
    }

    #[allow(dead_code)] // used by tests + future tooling
    pub(crate) fn grid(&self) -> &TileGrid {
        &self.grid
    }

    /// The restart intervals of MCU rows `rows` of `tile`, scanning the rows
    /// not found yet, or `None` when the tile cannot be read by interval.
    ///
    /// The scan holds the tile's lock, so threads that need the same rows
    /// wait for one scan of them.
    fn span(&self, tile: &Tile, rows: Range<usize>) -> Result<Option<Span>> {
        let at = tile.row as usize * self.grid.cols() as usize + tile.col as usize;
        {
            let slot = self.index[at].read().unwrap();
            match &*slot {
                Slot::Whole => return Ok(None),
                Slot::Indexed(index) => {
                    if let Some(span) = index.cached_span(rows.clone()) {
                        return Ok(span);
                    }
                }
                Slot::Unread => {}
            }
        }
        let mut slot = self.index[at].write().unwrap();
        if matches!(*slot, Slot::Unread) {
            let hints = self.hints.get_or_init(|| self.load_hints());
            let tile_hints = hints.get(at).cloned().unwrap_or_default();
            *slot = TileIndex::new(&tile.info, tile_hints).map_or(Slot::Whole, Slot::Indexed);
        }
        match &mut *slot {
            Slot::Indexed(index) => with_scratch(|buf| index.span(tile.source.as_ref(), buf, rows)),
            _ => Ok(None),
        }
    }

    /// The optimisation file's row hints for each tile, or none when the
    /// slide has no such file.
    fn load_hints(&self) -> Vec<Vec<u64>> {
        let rows: Vec<usize> = self.grid.tiles().map(|t| t.info.mcu_rows() as usize).collect();
        match &self.hints_path {
            Some(path) => index::load_hints(path, &rows),
            None => vec![Vec::new(); rows.len()],
        }
    }

    fn read_region_inner(&self, y0: u32, y1: u32, x0: u32, x1: u32) -> Result<Array> {
        self.check(y0, y1, x0, x1)?;
        let out_h = y1 - y0;
        let out_w = x1 - x0;
        let bpp = 3usize;
        if out_w == 0 || out_h == 0 {
            return Ok(Array::new([1, 1, out_h, out_w, 3], ChannelStorage::Interleaved, SampleType::U8));
        }

        // The bands first, which may scan a tile's markers: threads awake for
        // the clearing would only wait through that.
        let jobs = self.jobs(LevelRect::new(x0, y0, x1, y1))?;
        let mut out = petunia_core::array::zeroed_for(out_h as usize * out_w as usize * bpp, jobs.len());
        self.paste(Canvas::new(&mut out, out_w, out_h, bpp)?, &jobs)?;
        Array::from_raw(out, [1, 1, out_h, out_w, 3], ChannelStorage::Interleaved, SampleType::U8)
    }

    fn check(&self, y0: u32, y1: u32, x0: u32, x1: u32) -> Result<()> {
        if y1 > self.info.height {
            return Err(Error::OutOfBounds {
                axis: "y",
                index: y1,
                bound: self.info.height,
            });
        }
        if x1 > self.info.width {
            return Err(Error::OutOfBounds {
                axis: "x",
                index: x1,
                bound: self.info.width,
            });
        }
        if y0 > y1 || x0 > x1 {
            return Err(Error::InvalidFormat(format!(
                "VMS base: invalid region y={y0}..{y1} x={x0}..{x1}"
            )));
        }
        Ok(())
    }

    /// Decode `jobs` into `canvas`, whose RGB pixels under no job already
    /// hold zeros, which is how a grid cell with no stored tile reads.
    fn paste(&self, canvas: Canvas<'_>, jobs: &[Job<&Tile>]) -> Result<()> {
        schedule::run_into(canvas, jobs, |job, dst| self.fill_tile_region(job.unit, job.src, dst))
    }

    /// One job per tile under `rect`, whose `src` is the tile-local rectangle
    /// the partial decode returns exactly.
    ///
    /// A tile is one JPEG of tens of thousands of pixels, so a read rarely
    /// covers more than a few. A tile the partial decode can serve, with its
    /// markers already scanned, is cut into bands of whole MCU rows, enough
    /// to fill the thread budget. Each band decodes MCU rows no other band
    /// touches. A tile that would take the full-tile fallback stays whole,
    /// because each band would decode the whole tile again. Telling the two
    /// apart takes the tile's markers, which are scanned here on its first
    /// read, where the decode would otherwise scan them.
    fn jobs(&self, rect: LevelRect) -> Result<Vec<Job<&Tile>>> {
        let LevelRect { x0, y0, x1, y1 } = rect;
        let cols = self.grid.cols();
        let rows = self.grid.rows();
        let column_x = self.grid.column_x();
        let row_y = self.grid.row_y();

        // Bisect the column / row prefix arrays to find which tiles
        // intersect [x0..x1) x [y0..y1). Linear scans are fine -
        // grids are small (2..few cols / rows).
        let tx_start = column_x[..cols as usize]
            .iter()
            .rposition(|&p| p <= x0)
            .unwrap_or(0) as u32;
        let mut tx_end = column_x
            .iter()
            .position(|&p| p >= x1)
            .map(|i| i as u32)
            .unwrap_or(cols);
        if tx_end <= tx_start {
            tx_end = tx_start + 1;
        }
        let ty_start = row_y[..rows as usize]
            .iter()
            .rposition(|&p| p <= y0)
            .unwrap_or(0) as u32;
        let mut ty_end = row_y
            .iter()
            .position(|&p| p >= y1)
            .map(|i| i as u32)
            .unwrap_or(rows);
        if ty_end <= ty_start {
            ty_end = ty_start + 1;
        }

        let budget = inner_parallelism() as u32;
        let mut jobs = Vec::new();
        for ty in ty_start..ty_end {
            for tx in tx_start..tx_end {
                let Some(tile) = self.grid.tile(tx, ty) else {
                    continue;
                };
                let (tile_x0, tile_y0) = (column_x[tx as usize], row_y[ty as usize]);
                let (ix0, iy0) = (x0.max(tile_x0), y0.max(tile_y0));
                let (ix1, iy1) = (x1.min(column_x[tx as usize + 1]), y1.min(row_y[ty as usize + 1]));
                if ix1 <= ix0 || iy1 <= iy0 {
                    continue;
                }
                let (ly0, ly1) = (iy0 - tile_y0, iy1 - tile_y0);
                // On one thread the tile stays whole and its decode finds the
                // intervals of the rows it reads.
                let local = LevelRect::new(ix0 - tile_x0, ly0, ix1 - tile_x0, ly1);
                let partial = budget > 1 && self.span(tile, reach_rows(&tile.info, local))?.is_some();
                // Bands of whole MCU rows, at least four rows tall so a band's
                // decode setup stays small next to its pixels.
                let mcu_h = tile.info.mcu_h.max(1);
                let band = if partial {
                    ((ly1 - ly0).div_ceil(budget).div_ceil(mcu_h) * mcu_h).max(4 * mcu_h)
                } else {
                    u32::MAX
                };
                let mut b0 = ly0;
                while b0 < ly1 {
                    // The next band edge on a multiple of the band height,
                    // which is a whole number of MCU rows. An unbanded tile is
                    // one band.
                    let b1 = (b0 / band + 1).saturating_mul(band).min(ly1);
                    jobs.push(Job {
                        unit: tile,
                        src: LevelRect::new(ix0 - tile_x0, b0, ix1 - tile_x0, b1),
                        dst: LevelRect::new(ix0 - x0, iy0 - y0 + (b0 - ly0), ix1 - x0, iy0 - y0 + (b1 - ly0)),
                    });
                    b0 = b1;
                }
            }
        }
        Ok(jobs)
    }

    /// Decode a tile-local rectangle straight into `dst`, through the tile's
    /// restart intervals when it can, and otherwise through a window of the
    /// whole tile.
    ///
    /// A VMS tile JPEG is only partial-decodable when it carries a DRI
    /// (restart markers) that cuts its MCU rows into whole intervals. A tile
    /// without, or whose markers do not fit its rows, takes the full-tile
    /// fallback rather than erroring, so it stays readable. The `partial`
    /// module documents that fallback.
    fn fill_tile_region(&self, tile: &Tile, rect: LevelRect, dst: &mut DstRows) -> Result<()> {
        if let Some(span) = self.span(tile, reach_rows(&tile.info, rect))? {
            if tile.source.as_contiguous().is_some() {
                return decode::decode_rgb_rect_in(&tile.bytes()?, &span, 0, rect, dst);
            }
            return with_scratch(|bytes| {
                let window = band_bytes(tile, &span, rect, bytes)?;
                decode::decode_rgb_rect_in(bytes, &window, 0, rect, dst)
            });
        }
        decode::decode_rgb_rect(&tile.bytes()?, None, 0, rect, dst)
    }
}

/// The MCU rows a decode of tile-local rectangle `at` reads. They take one
/// more on each side than `at` covers, which holds whatever an upsampling
/// filter reaches for.
fn reach_rows(info: &JpegInfo, at: LevelRect) -> Range<usize> {
    let mcu_h = info.mcu_h.max(1);
    let row0 = (at.y0 / mcu_h).saturating_sub(1) as usize;
    let row1 = (at.y1.div_ceil(mcu_h) as usize + 1).min(info.mcu_rows() as usize);
    row0..row1
}

/// The intervals of each row a decode of tile-local rectangle `at` reads, of
/// `rpr` a row, with one MCU more on each side as [`reach_rows`] takes.
fn reach_cols(info: &JpegInfo, rpr: usize, at: LevelRect) -> Range<usize> {
    let mcu_w = info.mcu_w.max(1);
    let interval = usize::from(info.restart_interval).max(1);
    let col0 = (at.x0 / mcu_w).saturating_sub(1) as usize / interval;
    let col1 = (at.x1.div_ceil(mcu_w) as usize + 1).div_ceil(interval).min(rpr);
    col0..col1
}

/// Read into `bytes` what a decode of tile-local rectangle `at` needs through
/// the restart intervals of `span`, and return the table of interval starts
/// into them.
///
/// The bytes are the headers, then for each MCU row the decode visits, the run
/// of intervals it overlaps ([`reach_rows`], [`reach_cols`]). Rows whose runs
/// touch are read in one call.
fn band_bytes(tile: &Tile, span: &Span, at: LevelRect, bytes: &mut Vec<u8>) -> Result<Window> {
    let info = &tile.info;
    let rpr = span.rpr;
    let (rows, cols) = (reach_rows(info, at), reach_cols(info, rpr, at));
    if rows.is_empty() || cols.is_empty() || rows.start < span.rows.start || rows.end > span.rows.end {
        return Err(Error::InvalidFormat(format!("VMS tile ({}, {}): no restart intervals cover {at:?}", tile.col, tile.row)));
    }
    let (row0, row1, col0, col1) = (rows.start, rows.end, cols.start, cols.end);
    tile.source.read_append(0, info.entropy_offset, bytes)?;
    let mut table = Vec::with_capacity(rows.len() * cols.len());
    let count = petunia_codec::jpeg::Segments::count(span);
    // When the rows' runs follow each other and the bytes between them are few
    // next to the runs, the whole span is read in one call.
    let run = |r: usize| (span.start(r, col0), span.end(r, col1 - 1));
    let need: u64 = rows.clone().map(|r| run(r).1.saturating_sub(run(r).0)).sum();
    let ordered = rows.clone().all(|r| run(r).0 < run(r).1) && (row0 + 1..row1).all(|r| run(r - 1).1 <= run(r).0);
    let (lo, hi) = (run(row0).0, run(row1 - 1).1);
    if ordered && hi <= tile.source.len() && hi - lo <= SPAN_RATIO * need {
        let base = bytes.len() as u64;
        tile.source.read_append(lo, (hi - lo) as usize, bytes)?;
        for r in rows.clone() {
            table.extend((col0..col1).map(|c| base + (span.start(r, c) - lo)));
        }
        return Ok(Window { count, rpr, rows, cols, starts: table });
    }
    // Otherwise rows whose runs touch, as a band's full-width rows do, are read
    // in one call.
    let mut row = row0;
    while row < row1 {
        let lo = span.start(row, col0);
        let mut last = row;
        while last + 1 < row1 && span.end(last, col1 - 1) == span.start(last + 1, col0) {
            last += 1;
        }
        let hi = span.end(last, col1 - 1);
        if hi <= lo || hi > tile.source.len() {
            return Err(Error::InvalidFormat(format!(
                "VMS tile ({}, {}): restart intervals span [{lo}..{hi}) of a {}-byte file",
                tile.col,
                tile.row,
                tile.source.len()
            )));
        }
        let base = bytes.len() as u64;
        tile.source.read_append(lo, (hi - lo) as usize, bytes)?;
        for r in row..=last {
            table.extend((col0..col1).map(|c| base + (span.start(r, c) - lo)));
        }
        row = last + 1;
    }
    Ok(Window { count, rpr, rows, cols, starts: table })
}

/// How many times the bytes a band's runs need its whole span may be for one
/// read of the span to replace a read per run.
const SPAN_RATIO: u64 = 4;

/// The intervals of rows `rows` and columns `cols` of a tile's table, `count`
/// entries long and `rpr` entries a row, with their starts in bytes read in
/// runs. No other interval is in those bytes.
pub(crate) struct Window {
    count: usize,
    rpr: usize,
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    starts: Vec<u64>,
}

impl petunia_codec::jpeg::Segments for Window {
    fn count(&self) -> usize {
        self.count
    }

    fn start(&self, i: usize) -> Option<u64> {
        let (r, c) = (i / self.rpr, i % self.rpr);
        if !self.rows.contains(&r) || !self.cols.contains(&c) {
            return None;
        }
        self.starts.get((r - self.rows.start) * self.cols.len() + c - self.cols.start).copied()
    }
}

/// Native `LevelBackend`.
///
/// `decode` *is* this reader's decode, and it carries no axis checks. Core runs
/// those once against `LevelInfo::axes` above the trait.
impl petunia_core::LevelBackend for BaseLevel {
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
        // No tile-aligned fast path. A VMS "native tile" is an entire
        // multi-gigapixel JPEG - `tile_width`/`tile_height` here are the
        // (0,0) tile's dims (tens of thousands of px), not a modest codec
        // tile. Decoding a whole tile to satisfy a small request (e.g. a
        // viewer's 512² tile whose origin happens to land on a tile-grid
        // boundary) would allocate and decode tens of GB and OOM.
        // `read_region_inner` partial-decodes only the MCU rows the region
        // touches, which is correct and efficient for any request size.
        Ok(self.read_region_inner(y.0, y.1, x.0, x.1)?.select_channels(c.0, c.1)?.to_layout(layout))
    }

    fn decode_into(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
        out: &mut [u8],
    ) -> petunia_core::Result<()> {
        if sel.c == (0, 3) && layout == ChannelStorage::Interleaved && !rect.is_empty() {
            self.check(rect.y0, rect.y1, rect.x0, rect.x1)?;
            let jobs = self.jobs(rect)?;
            // A grid cell with no stored tile reads as zeros, which `out` may
            // not hold yet.
            let filled: u64 = jobs.iter().map(|job| job.dst.width() as u64 * job.dst.height() as u64).sum();
            if filled < rect.width() as u64 * rect.height() as u64 {
                petunia_core::array::fill_for(out, &[0], jobs.len());
            }
            return self.paste(Canvas::new(out, rect.width(), rect.height(), 3)?, &jobs);
        }
        petunia_core::backend::fill_from(out, self.decode(rect, sel, layout)?.as_slice())
    }

    /// A part decodes through the restart intervals it covers. A tile is tens
    /// of thousands of pixels a side, so a walk never decodes one whole, not
    /// even one without restart intervals.
    fn decodes_parts(&self) -> bool {
        true
    }

    /// Drops every tile's restart intervals found so far.
    fn release(&self) {
        for slot in &self.index {
            *slot.write().unwrap() = Slot::Unread;
        }
    }
}

impl BaseLevel {
    pub(crate) fn level_info(&self) -> &LevelInfo {
        &self.info
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use petunia_core::{LevelBackend, Selection};

    /// A map with no restart intervals is decoded whole on its first read,
    /// serves regions out of that image, and is read again after a release.
    #[test]
    fn a_map_without_restart_intervals_is_decoded_whole_and_kept() {
        let side = 96u32;
        let mut s = 0x2545_f491u32;
        let noise: Vec<u8> = (0..side * side * 3)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 24) as u8
            })
            .collect();
        let img = Array::from_raw(noise, [1, 1, side, side, 3], ChannelStorage::Interleaved, SampleType::U8).unwrap();
        let jpeg = petunia_codec::jpeg::encode(&img, 90, None).unwrap();
        let path = std::env::temp_dir().join(format!("petunia-vms-map-{}.jpg", std::process::id()));
        std::fs::write(&path, &jpeg).unwrap();
        let whole = decode::decode_rgb(&jpeg).unwrap();
        let sel = Selection::all(3);

        let map = MapLevel::open(path.clone(), side * 4, side * 4).unwrap();
        assert!(map.map.get().is_none(), "nothing is read before the first read");
        let rect = LevelRect::new(8, 16, 72, 80);
        let got = map.decode(rect, sel, ChannelStorage::Interleaved).unwrap();
        for y in rect.y0..rect.y1 {
            let from = (y * side + rect.x0) as usize * 3;
            let to = ((y - rect.y0) * rect.width()) as usize * 3;
            let n = rect.width() as usize * 3;
            assert_eq!(got.as_slice()[to..to + n], whole.as_slice()[from..from + n], "row {y}");
        }
        assert!(matches!(map.map.get().as_deref(), Some(Map::Whole(_))));
        assert!(map.decode_reduced(sel, 1).unwrap().is_none(), "a map decoded whole is a copy away");

        map.release();
        assert!(map.map.get().is_none());
        let half = map.decode_reduced(sel, 1).unwrap().expect("a map not held is read for its reduction");
        assert_eq!((half.width(), half.height()), (side / 2, side / 2));
        assert!(map.map.get().is_none(), "and the reduction keeps nothing");

        std::fs::remove_file(&path).unwrap();
        assert!(map.decode(rect, sel, ChannelStorage::Interleaved).is_err());
        assert!(map.map.get().is_none(), "a file that cannot be read is not kept as a failure");
    }
}
