// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Tile iteration through one builder, one iterator and one parallel driver.
//!
//! [`Tiles`] covers what would otherwise be a method per combination of tile
//! size, resolution and parallelism. Chunk-aware and chunk-unaware parallel
//! walks are a strategy [`TilePlan`] picks, not something a caller states.
//!
//! Every [`Tile`] carries its position on the slide as well as in the grid it
//! came from, so placing model output back on a slide needs no level-to-slide
//! arithmetic at the call site.
//!
//! The iterator owns `Arc<dyn LevelBackend>` rather than borrowing a level, so
//! it is `'static` and can move into a task or a pool.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::array::Array;
use crate::axes::Plane;
use crate::backend::{tile_rect, LevelBackend};
use crate::concurrency::UnitThreads;
use crate::pixel::ChannelStorage;
use crate::region::{LevelRect, Selection};
use crate::resample::{Filter, ResamplePlan, Scratch};
use crate::{Error, Result};

/// A decoded tile, with its position in both frames.
#[derive(Debug, Clone)]
pub struct Tile {
    /// Column and row in the tile grid being walked.
    pub col: u32,
    pub row: u32,
    /// Top-left in the grid's own output pixels.
    pub x: u32,
    pub y: u32,
    /// Top-left on the slide, in level-0 pixels, the frame annotations and
    /// model outputs are expressed in.
    pub slide_x: u32,
    pub slide_y: u32,
    pub width: u32,
    pub height: u32,
    pub pixels: Array,
}

/// The tile grid to walk, and the way to walk it.
///
/// Mirrors [`Region`](crate::Region). Anchor the grid, name a resolution, and
/// say what should come back. Every field defaults except the resampling
/// filter, which is never guessed. See [`Tiles::filter`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use = "a Tiles is a request, and walks nothing until it is given to `Image::tiles`"]
pub struct Tiles {
    size: Option<(u32, u32)>,
    extent: Option<(u32, u32)>,
    scale: crate::region::Scale,
    plane: Plane,
    channels: Option<(u32, u32)>,
    layout: Option<ChannelStorage>,
    filter: Option<Filter>,
    threads: Option<usize>,
}

impl Tiles {
    /// Fixed-size tiles, in output pixels.
    pub fn size(w: u32, h: u32) -> Self {
        Tiles { size: Some((w, h)), ..Tiles::blank() }
    }

    /// Codec-native tiles, meaning whatever the chosen level stores.
    ///
    /// Sizes vary by format and by level. This is the shape that decodes with
    /// no stitching and no re-decoding.
    pub fn native() -> Self {
        Tiles::blank()
    }

    fn blank() -> Self {
        Tiles {
            size: None,
            extent: None,
            scale: crate::region::Scale::Unset,
            plane: Plane::ZERO,
            channels: None,
            layout: None,
            filter: None,
            threads: None,
        }
    }

    /// Walk the level rescaled to exactly `w` by `h` destination pixels.
    ///
    /// The tile analogue of [`Region::size`](crate::Region::size), so it states
    /// a count rather than a resolution. [`Tiles::mpp`] and its siblings name a
    /// resolution and let the pyramid decide the grid, while this states the
    /// grid outright, which no ratio can express exactly when the two axes
    /// disagree.
    ///
    /// Requires a [`filter`](Tiles::filter) unless the extent happens to match
    /// the chosen level.
    pub fn extent(mut self, w: u32, h: u32) -> Self {
        self.extent = Some((w, h));
        self
    }

    pub fn level(self, level: usize) -> Self {
        self.set_at(crate::region::At::Level(level))
    }
    pub fn mpp(self, mpp: f64) -> Self {
        self.set_at(crate::region::At::Mpp(mpp))
    }
    pub fn mag(self, mag: f64) -> Self {
        self.set_at(crate::region::At::Magnification(mag))
    }
    pub fn downsample(self, d: f64) -> Self {
        self.set_at(crate::region::At::Downsample(d))
    }

    fn set_at(mut self, at: crate::region::At) -> Self {
        self.scale = self.scale.name(at);
        self
    }

    pub fn plane(mut self, plane: Plane) -> Self {
        self.plane = plane;
        self
    }
    pub fn c(mut self, range: std::ops::Range<u32>) -> Self {
        self.channels = Some((range.start, range.end));
        self
    }
    pub fn planar(mut self) -> Self {
        self.layout = Some(ChannelStorage::Planar);
        self
    }
    pub fn interleaved(mut self) -> Self {
        self.layout = Some(ChannelStorage::Interleaved);
        self
    }

    /// Resampling filter, for a grid that is not a stored level.
    ///
    /// Never inferred, for the reason given on
    /// [`Region::filter`](crate::Region::filter).
    pub fn filter(mut self, filter: Filter) -> Self {
        self.filter = Some(filter);
        self
    }

    /// The threads the walk may use, at least one.
    ///
    /// [`par_tiles`](crate::Image::par_tiles) decodes that many tiles at
    /// once, and a serial walk ([`tiles`](crate::Image::tiles)) gives each of
    /// its reads that many. Defaults to the ambient parallelism.
    pub fn threads(mut self, n: usize) -> Self {
        self.threads = Some(n.max(1));
        self
    }

    // --- accessors for the lowering layer ---

    /// The requested destination grid, if stated.
    pub fn extent_of(&self) -> Option<(u32, u32)> {
        self.extent
    }

    pub fn tile_size(&self) -> Option<(u32, u32)> {
        self.size
    }
    pub fn resolution(&self) -> Option<crate::region::At> {
        self.scale.at()
    }
    pub fn has_conflicting_resolution(&self) -> bool {
        self.scale.conflicts()
    }
    pub fn plane_of(&self) -> Plane {
        self.plane
    }
    pub fn channels(&self) -> Option<(u32, u32)> {
        self.channels
    }
    pub fn layout(&self) -> Option<ChannelStorage> {
        self.layout
    }
    pub fn filter_of(&self) -> Option<Filter> {
        self.filter
    }
    pub fn thread_count(&self) -> Option<usize> {
        self.threads
    }
}

/// The resolved walk, holding a level, a grid over it, and how to serve a cell.
///
/// Built by [`Image::tiles`](crate::Image::tiles). The iterator and the
/// parallel driver share it, so they cannot disagree about the grid.
#[derive(Clone)]
pub struct TilePlan {
    pub(crate) backend: Arc<dyn LevelBackend>,
    pub(crate) selection: Selection,
    /// Tile size in grid pixels, which are level pixels for a stored-level walk
    /// and destination pixels for a rescaled one.
    pub(crate) tile: (u32, u32),
    pub(crate) cols: u32,
    pub(crate) rows: u32,
    /// Level and base dimensions, for reporting slide coordinates.
    pub(crate) level_dims: (u32, u32),
    pub(crate) base_dims: (u32, u32),
    pub(crate) serve: Serve,
    /// The thread budget the request named, if it named one.
    pub(crate) threads: Option<usize>,
}

/// What a walk's tiles are made from.
#[derive(Clone)]
pub(crate) enum Serve {
    /// The level's own pixels, decoded in the layout the caller asked for.
    /// This is the common case.
    Stored { layout: ChannelStorage },
    /// A rescaled view of the level.
    Rescaled(Rescale),
}

/// A seam-free rescaled walk, with the level resampled to `dst` and tiled in
/// destination pixels.
///
/// Resampling each tile from its own source rectangle would put a filter
/// discontinuity on every tile boundary, because the filter footprint at an
/// edge reaches into the neighbouring tile. [`ResamplePlan`] instead holds
/// whole-axis weight tables, so a windowed resample produces exactly the pixels
/// a whole-level resample would have produced there. The halo comes for free
/// and the mosaic is bit identical to resampling the level in one piece.
#[derive(Debug, Clone)]
pub struct Rescale {
    pub(crate) plan: ResamplePlan,
    /// Destination dimensions, which are the grid this walk tiles.
    pub(crate) dst: (u32, u32),
    /// The channel layout the caller asked for.
    ///
    /// The resampler works on interleaved HWC, so the level is decoded
    /// interleaved and a planar request is transposed after resampling rather
    /// than before.
    pub(crate) layout: ChannelStorage,
}

impl TilePlan {
    pub fn tile_grid(&self) -> (u32, u32) {
        (self.cols, self.rows)
    }

    pub fn tile_count(&self) -> u64 {
        self.cols as u64 * self.rows as u64
    }

    /// The dimensions the grid covers, which are the destination for a rescaled
    /// walk and the level otherwise.
    pub(crate) fn grid_dims(&self) -> (u32, u32) {
        match &self.serve {
            Serve::Rescaled(r) => r.dst,
            Serve::Stored { .. } => self.level_dims,
        }
    }

    /// The layout a chunk is decoded in for its tiles to be cropped out of
    /// it. Only a stored walk crops from chunks, and a rescaled one, which
    /// decodes interleaved, is answered so for completeness.
    fn stored_layout(&self) -> ChannelStorage {
        match &self.serve {
            Serve::Stored { layout } => *layout,
            Serve::Rescaled(_) => ChannelStorage::Interleaved,
        }
    }

    /// The grid rectangle a cell covers, in grid pixels.
    fn rect(&self, col: u32, row: u32) -> LevelRect {
        let (tw, th) = self.tile;
        let (gw, gh) = self.grid_dims();
        let x0 = col * tw;
        let y0 = row * th;
        LevelRect { x0, y0, x1: (x0 + tw).min(gw), y1: (y0 + th).min(gh) }
    }

    fn decode(&self, col: u32, row: u32, scratch: &mut Scratch) -> Result<Tile> {
        let rect = self.rect(col, row);
        let r = match &self.serve {
            Serve::Stored { layout } => {
                let pixels = self.backend.decode(rect, self.selection, *layout)?;
                return Ok(self.tile_from(col, row, rect, pixels));
            }
            Serve::Rescaled(r) => r,
        };
        // Rescaled: read the source footprint this destination rect draws from,
        // then resample that window with the whole-axis tables.
        let from = r.plan.src_rect(rect);
        let src = self.backend.decode(from, self.selection, ChannelStorage::Interleaved)?;
        let out = r.plan.resample_rect(&src, (from.x0, from.y0), rect, scratch)?;
        let pixels = out.to_layout(r.layout);
        Ok(self.tile_from(col, row, rect, pixels))
    }

    fn tile_from(&self, col: u32, row: u32, rect: LevelRect, pixels: Array) -> Tile {
        Tile {
            col,
            row,
            x: rect.x0,
            y: rect.y0,
            slide_x: crate::region::level_to_base(rect.x0, self.grid_dims().0, self.base_dims.0),
            slide_y: crate::region::level_to_base(rect.y0, self.grid_dims().1, self.base_dims.1),
            width: rect.width(),
            height: rect.height(),
            pixels,
        }
    }

    /// Whether this walk's grid *is* the level's native tile grid.
    ///
    /// This gates prefetch hinting. The hint speaks in native tile indices, so
    /// it is only meaningful when the two grids coincide.
    pub(crate) fn is_native_grid(&self) -> bool {
        let info = self.backend.info();
        matches!(self.serve, Serve::Stored { .. }) && self.tile == (info.tile_width, info.tile_height)
    }

    /// The chunk grid to walk, when cropping from once-decoded chunks beats
    /// decoding per tile.
    ///
    /// `None` means walk tiles directly.
    fn chunk_walk(&self) -> Option<ChunkWalk> {
        if !self.crops_from_chunks() {
            return None;
        }
        let info = self.backend.info();
        Some(ChunkWalk {
            cols: info.width.div_ceil(info.tile_width.max(1)),
            rows: info.height.div_ceil(info.tile_height.max(1)),
            slot: 0,
            emitted: 0,
            held: None,
        })
    }

    /// Whether the walk decodes each native tile once and crops its tiles out
    /// of it, rather than decoding tile by tile.
    ///
    /// That pays when the tiles are smaller than native tiles and nest inside
    /// them, unless the backend decodes part of a native tile for about what
    /// the part costs ([`LevelBackend::decodes_parts`]).
    fn crops_from_chunks(&self) -> bool {
        let info = self.backend.info();
        let smaller = self.tile.0 < info.tile_width || self.tile.1 < info.tile_height;
        smaller && self.nests_in_chunks() && !self.backend.decodes_parts()
    }

    /// Whether cropping tiles out of a once-decoded native chunk is valid.
    ///
    /// Both grids are anchored at 0, so a tile lies wholly inside one chunk
    /// exactly when the tile size divides the chunk size on each axis.
    fn nests_in_chunks(&self) -> bool {
        // A rescaled tile draws from a source window that overlaps its
        // neighbours' - it does not nest in a chunk, so there is nothing to
        // crop and the direct walk is the only correct one.
        if matches!(self.serve, Serve::Rescaled(_)) {
            return false;
        }
        let info = self.backend.info();
        let (cw, ch) = (info.tile_width, info.tile_height);
        let (tw, th) = self.tile;
        tw > 0 && th > 0 && cw > 0 && ch > 0 && cw.is_multiple_of(tw) && ch.is_multiple_of(th)
    }
}

/// Serial tile iteration.
///
/// Owns its backend, so it is `'static`.
///
/// Chunk-awareness is algorithmic rather than a threading strategy, so this
/// applies it even with one worker. When the tile grid nests inside the native
/// chunk grid, each chunk is decoded once and its tiles cropped out. Decoding
/// per tile instead would decode a whole 4096-px chunk to serve one 512-px
/// tile, 64 times over. A backend that decodes parts of a chunk for what the
/// parts cost ([`LevelBackend::decodes_parts`]) is walked per tile all the
/// same.
///
/// The cost is emission order, since tiles then arrive chunk-major rather than
/// raster-major. Each tile carries its `col`, `row` and slide position, so
/// consumers that place tiles by coordinate are unaffected, and
/// [`TileIter::tile_grid`] still describes the whole grid.
pub struct TileIter {
    plan: TilePlan,
    /// Reused across tiles, since a rescaled walk resamples every one and
    /// per-tile working buffers would show up over a long walk.
    scratch: Scratch,
    walk: Walk,
}

/// How a walk steps through its tiles.
enum Walk {
    /// Tile by tile, holding the index of the next tile.
    Direct { next: u64 },
    /// Chunk by chunk, each native chunk decoded once and its tiles cropped
    /// out of it.
    Chunked(ChunkWalk),
}

struct ChunkWalk {
    cols: u32,
    rows: u32,
    /// The next slot, counted over `chunks * tiles-per-chunk`. It is not a
    /// tile index, because a short edge chunk holds fewer tiles than a full
    /// one, and counting tiles by it ends the walk early and drops edge
    /// tiles.
    slot: u64,
    /// Tiles yielded so far, or lost with a chunk that failed, which is what
    /// `size_hint` must speak in.
    emitted: u64,
    /// The chunk in hand.
    held: Option<Held>,
}

/// A decoded chunk and its place in the chunk grid.
struct Held {
    col: u32,
    row: u32,
    pixels: Array,
}

impl TileIter {
    pub fn new(plan: TilePlan) -> Self {
        let walk = plan.chunk_walk().map_or(Walk::Direct { next: 0 }, Walk::Chunked);
        TileIter { plan, scratch: Scratch::new(), walk }
    }
    pub fn tile_grid(&self) -> (u32, u32) {
        self.plan.tile_grid()
    }
}

thread_local! {
    static IN_WALK: Cell<bool> = const { Cell::new(false) };
}

/// Whether the read running on this thread is one tile of a walk
/// ([`TileIter`], [`par_tiles`]).
///
/// A walk goes on to read the tiles beside this one, so a reader that decodes
/// a stored unit larger than the read can keep the unit for them. A read made
/// on its own would keep it for nothing.
pub fn in_walk() -> bool {
    IN_WALK.with(Cell::get)
}

/// [`in_walk`] set for as long as this lives, and restored after, even when a
/// read panics.
struct Walking(bool);

impl Walking {
    fn enter() -> Self {
        Walking(IN_WALK.with(|w| w.replace(true)))
    }
}

impl Drop for Walking {
    fn drop(&mut self) {
        IN_WALK.with(|w| w.set(self.0));
    }
}

/// The number of tiles to hint ahead.
///
/// Enough to keep a link busy while the current tile decodes, and not so many
/// that a source buffers a large fraction of a level it will walk past once.
const PREFETCH_LOOKAHEAD: u64 = 8;

impl Iterator for TileIter {
    type Item = Result<Tile>;

    fn next(&mut self) -> Option<Self::Item> {
        // A walk that named a budget gives it to each of its reads.
        match self.plan.threads {
            Some(n) => crate::concurrency::pin(n, || self.step()),
            None => self.step(),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let done = match &self.walk {
            Walk::Direct { next } => *next,
            Walk::Chunked(walk) => walk.emitted,
        };
        let left = self.plan.tile_count().saturating_sub(done) as usize;
        (left, Some(left))
    }
}

impl TileIter {
    /// The next tile of the walk, on the thread budget in force.
    fn step(&mut self) -> Option<Result<Tile>> {
        let _walking = Walking::enter();
        let next = match &mut self.walk {
            // The chunk-major walk owns its own termination, since it counts
            // slots and not tiles.
            Walk::Chunked(walk) => return next_chunked(&self.plan, walk),
            Walk::Direct { next } => next,
        };
        let total = self.plan.tile_count();
        if *next >= total {
            return None;
        }
        let cols = self.plan.cols as u64;
        // Hint the next batch before decoding this one, so a fetching source
        // overlaps its round trips with this tile's decode. Only valid when
        // this walk is the native grid: `prefetch` takes native tile indices,
        // and a sized grid's indices name cells of a different grid, which
        // would fetch the wrong bytes or bytes that do not exist.
        if self.plan.is_native_grid() && next.is_multiple_of(PREFETCH_LOOKAHEAD) {
            let end = (*next + 1 + PREFETCH_LOOKAHEAD).min(total);
            let mut ahead = [(0u32, 0u32); PREFETCH_LOOKAHEAD as usize];
            let mut n = 0;
            for i in *next + 1..end {
                ahead[n] = ((i % cols) as u32, (i / cols) as u32);
                n += 1;
            }
            if n > 0 {
                self.plan.backend.prefetch(&ahead[..n], self.plan.selection);
            }
        }
        let (col, row) = ((*next % cols) as u32, (*next / cols) as u32);
        *next += 1;
        Some(self.plan.decode(col, row, &mut self.scratch))
    }
}

/// Emit the next tile of a chunk-major walk of `plan`, decoding a chunk only
/// when the walk crosses into it.
fn next_chunked(plan: &TilePlan, walk: &mut ChunkWalk) -> Option<Result<Tile>> {
    let (tw, th) = plan.tile;
    let info = plan.backend.info().clone();
    let per_x = (info.tile_width / tw.max(1)).max(1) as u64;
    let per_y = (info.tile_height / th.max(1)).max(1) as u64;
    let per_chunk = per_x * per_y;
    let (cols, rows) = (walk.cols as u64, walk.rows as u64);
    let slots = cols * rows * per_chunk;

    while walk.slot < slots {
        let chunk_idx = walk.slot / per_chunk;
        let within = walk.slot % per_chunk;
        let (cc, cr) = ((chunk_idx % cols) as u32, (chunk_idx / cols) as u32);
        let crect = tile_rect(&info, cc, cr);
        if crect.is_empty() {
            walk.slot += per_chunk - within;
            continue;
        }
        // Skip slots that fall past a short chunk's edge without decoding.
        let ic = (within % per_x) as u32;
        let ir = (within / per_x) as u32;
        let x = crect.x0 + ic * tw;
        let y = crect.y0 + ir * th;
        if x >= crect.x1 || y >= crect.y1 {
            walk.slot += 1;
            continue;
        }
        // Decode the chunk once, on first entry.
        let held = match &mut walk.held {
            Some(held) if (held.col, held.row) == (cc, cr) => held,
            stale => {
                // A chunk that does not decode is lost whole. The walk is past
                // it before the decode starts, so a caller that goes on after
                // an error, or after catching a panic, meets the next chunk and
                // not this one again, without end. Its tiles are never yielded,
                // so they are not left to come either.
                let here = (walk.slot, walk.emitted);
                walk.slot += per_chunk - within;
                walk.emitted += u64::from(crect.width().div_ceil(tw)) * u64::from(crect.height().div_ceil(th));
                match plan.backend.decode_tile(cc, cr, plan.selection, plan.stored_layout()) {
                    Ok(pixels) => {
                        (walk.slot, walk.emitted) = here;
                        stale.insert(Held { col: cc, row: cr, pixels })
                    }
                    Err(e) => return Some(Err(e)),
                }
            }
        };
        let w = (crect.x1 - x).min(tw);
        let h = (crect.y1 - y).min(th);
        let sub = crop(&held.pixels, x - crect.x0, y - crect.y0, w, h);
        walk.slot += 1;
        walk.emitted += 1;
        let sub = match sub {
            Ok(a) => a,
            Err(e) => return Some(Err(e)),
        };
        return Some(Ok(plan.tile_from(x / tw, y / th, LevelRect { x0: x, y0: y, x1: x + w, y1: y + h }, sub)));
    }
    None
}

impl ExactSizeIterator for TileIter {}

/// Walk a plan in parallel, calling `f` once per tile.
///
/// When the tile grid nests inside the native chunk grid, decoding each chunk
/// once and cropping tiles out of it beats per-tile decoding by the
/// tiles-per-chunk ratio, 64x for 512-px tiles in 4096-px chunks. Nesting alone
/// selects that path. Once fewer chunks or tiles are left to start than there
/// are threads, those with none of their own help decode the ones under way.
/// They also crop such a chunk's tiles and run `f` on them, so a level stored
/// as one large chunk is not cut up and handed out on a single thread after a
/// decode that used every core.
///
/// The workers are the calling thread and threads of the pool in
/// `petunia_kernels`, which the walk's reads share, so a walk starts no
/// threads of its own.
///
/// # Errors
///
/// Returns the first error any worker produces, from a decode or from `f`.
pub fn par_tiles<F>(plan: &TilePlan, threads: usize, f: F) -> Result<()>
where
    F: Fn(Tile) -> Result<()> + Sync,
{
    let threads = threads.max(1);
    let total = plan.tile_count();
    if total == 0 {
        return Ok(());
    }
    if threads == 1 {
        // `TileIter` is chunk-aware too, so one worker does not mean the
        // per-tile path.
        for t in TileIter::new(plan.clone()) {
            f(t?)?;
        }
        return Ok(());
    }

    let info = plan.backend.info();
    let chunked = plan.crops_from_chunks();
    let chunk_cols = info.width.div_ceil(info.tile_width.max(1)) as usize;
    let chunks = chunk_cols * info.height.div_ceil(info.tile_height.max(1)) as usize;
    let jobs = if chunked { chunks as u64 } else { total };
    let workers = jobs.min(threads as u64).max(1) as usize;
    let shares = UnitThreads::new(jobs as usize, threads);

    let stop = AtomicBool::new(false);
    let err: Mutex<Option<Error>> = Mutex::new(None);
    let f = &f;

    let record = |slot: &Mutex<Option<Error>>, e: Error| {
        stop.store(true, Ordering::Relaxed);
        let mut g = slot.lock().expect("error mutex poisoned");
        if g.is_none() {
            *g = Some(e);
        }
    };

    // The chunks, or the tiles, are the pool's units, so a thread that comes
    // once the last was claimed finds nothing and calls no other. A codec
    // decoding one of them runs on its thread alone until there are fewer
    // left to start than threads. The walk is one team, so its threads at
    // work are never more than `threads`.
    let walk = || if chunked {
        petunia_kernels::pool::for_units(chunks, workers, |i| {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            let share = shares.next();
            share.as_walk_worker(threads, || {
                let _walking = Walking::enter();
                let (cc, cr) = ((i % chunk_cols) as u32, (i / chunk_cols) as u32);
                let crect = tile_rect(info, cc, cr);
                let decoded = match plan.backend.decode_tile(cc, cr, plan.selection, plan.stored_layout()) {
                    Ok(a) => a,
                    Err(e) => return record(&err, e),
                };
                // Crop the grid's tiles out of the decoded chunk.
                let (tw, th) = plan.tile;
                let across = crect.width().div_ceil(tw) as usize;
                let count = across * crect.height().div_ceil(th) as usize;
                let emit = |k: usize| -> Result<()> {
                    let x = crect.x0 + (k % across) as u32 * tw;
                    let y = crect.y0 + (k / across) as u32 * th;
                    let w = (crect.x1 - x).min(tw);
                    let h = (crect.y1 - y).min(th);
                    let sub = crop(&decoded, x - crect.x0, y - crect.y0, w, h)?;
                    f(plan.tile_from(x / tw, y / th, LevelRect { x0: x, y0: y, x1: x + w, y1: y + h }, sub))
                };
                let helpers = share.threads.min(count);
                if helpers <= 1 {
                    for k in 0..count {
                        if stop.load(Ordering::Relaxed) {
                            return;
                        }
                        if let Err(e) = emit(k) {
                            return record(&err, e);
                        }
                    }
                    return;
                }
                // The thread's own threads cropped nothing while the codec
                // decoded, so they share the tiles now.
                petunia_kernels::pool::for_units(count, helpers, |k| {
                    if stop.load(Ordering::Relaxed) {
                        return;
                    }
                    crate::concurrency::as_walk_worker(1, threads, || {
                        if let Err(e) = emit(k) {
                            record(&err, e);
                        }
                    })
                });
            })
        });
    } else {
        // A scratch goes from tile to tile with the thread that holds it.
        petunia_kernels::pool::for_units_with(total as usize, workers, Scratch::new, |scratch, i| {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            let share = shares.next();
            share.as_walk_worker(threads, || {
                let _walking = Walking::enter();
                let cols = plan.cols as u64;
                let i = i as u64;
                match plan.decode((i % cols) as u32, (i / cols) as u32, scratch) {
                    Ok(t) => {
                        if let Err(e) = f(t) {
                            record(&err, e);
                        }
                    }
                    Err(e) => record(&err, e),
                }
            })
        });
    };
    petunia_kernels::pool::team(threads, walk);

    match err.into_inner().expect("error mutex poisoned") {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Copy a sub-rectangle out of a decoded array.
fn crop(src: &Array, x0: u32, y0: u32, w: u32, h: u32) -> Result<Array> {
    let shape = src.shape();
    let (sw, sh, c) = (shape[crate::array::X], shape[crate::array::Y], shape[crate::array::C]);
    if x0 + w > sw || y0 + h > sh {
        return Err(Error::InvalidOperation {
            operation: "tile crop",
            reason: format!("[{x0}..{}, {y0}..{}] outside {sw}x{sh}", x0 + w, y0 + h),
        });
    }
    let bps = src.sample_type().bytes();
    let layout = src.layout();
    // Rows are appended in output order, so nothing is written twice.
    let mut out = Vec::with_capacity(w as usize * h as usize * c as usize * bps);
    match layout {
        ChannelStorage::Interleaved => {
            let row = w as usize * c as usize * bps;
            let src_row = sw as usize * c as usize * bps;
            for r in 0..h as usize {
                let s = (y0 as usize + r) * src_row + x0 as usize * c as usize * bps;
                out.extend_from_slice(&src.as_slice()[s..s + row]);
            }
        }
        ChannelStorage::Planar => {
            let row = w as usize * bps;
            let src_row = sw as usize * bps;
            let src_plane = sw as usize * sh as usize * bps;
            for ch in 0..c as usize {
                for r in 0..h as usize {
                    let s = ch * src_plane + (y0 as usize + r) * src_row + x0 as usize * bps;
                    out.extend_from_slice(&src.as_slice()[s..s + row]);
                }
            }
        }
    }
    Array::from_raw(
        out,
        [shape[crate::array::T], shape[crate::array::Z], h, w, c],
        layout,
        src.sample_type(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A level whose every sample encodes its own position, stored as chunks
    /// of `chunk` pixels, so a tile carrying the wrong pixels shows.
    struct Positional {
        info: crate::backend::LevelInfo,
    }

    impl Positional {
        fn plan(w: u32, h: u32, chunk: (u32, u32), tile: (u32, u32)) -> TilePlan {
            let info = crate::backend::LevelInfo {
                width: w,
                height: h,
                tile_width: chunk.0,
                tile_height: chunk.1,
                downsample: 1.0,
                sample_type: crate::pixel::SampleType::U8,
                channel_storage: ChannelStorage::Interleaved,
                photometric: crate::pixel::Photometric::Rgb,
                axes: crate::axes::Axes { c: crate::axes::AxisExtent::full(3), ..Default::default() },
            };
            TilePlan {
                backend: Arc::new(Positional { info }),
                selection: Selection::all(3),
                tile,
                cols: w.div_ceil(tile.0),
                rows: h.div_ceil(tile.1),
                level_dims: (w, h),
                base_dims: (w, h),
                serve: Serve::Stored { layout: ChannelStorage::Planar },
                threads: None,
            }
        }
    }

    impl LevelBackend for Positional {
        fn info(&self) -> &crate::backend::LevelInfo {
            &self.info
        }

        fn decode(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage) -> Result<Array> {
            let c = sel.c.1 - sel.c.0;
            let mut data = Vec::new();
            for y in rect.y0..rect.y1 {
                for x in rect.x0..rect.x1 {
                    for ch in sel.c.0..sel.c.1 {
                        data.push((x * 7 + y * 13 + ch * 101) as u8);
                    }
                }
            }
            let shape = [1, 1, rect.height(), rect.width(), c];
            Ok(Array::from_raw(data, shape, ChannelStorage::Interleaved, crate::pixel::SampleType::U8)?
                .to_layout(layout))
        }
    }

    fn walk_in_parallel(plan: &TilePlan, threads: usize) -> Vec<(u32, u32, u32, u32, Vec<u8>)> {
        let out = Mutex::new(Vec::new());
        par_tiles(plan, threads, |t| {
            out.lock().unwrap().push((t.col, t.row, t.width, t.height, t.pixels.as_slice().to_vec()));
            Ok(())
        })
        .unwrap();
        let mut v = out.into_inner().unwrap();
        v.sort_by_key(|t| (t.0, t.1));
        v
    }

    /// One large chunk, or fewer chunks than threads, crops its tiles on the
    /// threads its worker holds, and every tile still carries its own pixels.
    #[test]
    fn a_few_large_chunks_give_the_tiles_a_serial_walk_gives() {
        for (w, h, chunk, tile, threads) in [
            (300, 200, (300, 200), (100, 50), 4),
            (300, 400, (300, 200), (100, 50), 8),
            (290, 190, (300, 200), (100, 50), 16),
            (300, 200, (300, 200), (100, 50), 1),
        ] {
            let plan = Positional::plan(w, h, chunk, tile);
            let mut serial: Vec<_> = TileIter::new(plan.clone())
                .map(|t| {
                    let t = t.unwrap();
                    (t.col, t.row, t.width, t.height, t.pixels.as_slice().to_vec())
                })
                .collect();
            serial.sort_by_key(|t| (t.0, t.1));
            assert_eq!(serial.len(), plan.tile_count() as usize);
            let direct = plan.decode(1, 1, &mut Scratch::new()).unwrap();
            let cropped = serial.iter().find(|t| (t.0, t.1) == (1, 1)).unwrap();
            assert_eq!(cropped.4, direct.pixels.as_slice(), "the crop is the tile");
            assert_eq!(walk_in_parallel(&plan, threads), serial, "{w}x{h} on {threads} threads");
        }
    }

    /// [`Positional`] decoding parts for what they cost, recording the
    /// rectangle of each read.
    struct Parts {
        inner: Positional,
        reads: Mutex<Vec<LevelRect>>,
    }

    impl LevelBackend for Parts {
        fn info(&self) -> &crate::backend::LevelInfo {
            self.inner.info()
        }

        fn decode(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage) -> Result<Array> {
            self.reads.lock().unwrap().push(rect);
            self.inner.decode(rect, sel, layout)
        }

        fn decodes_parts(&self) -> bool {
            true
        }
    }

    /// A backend that decodes parts for what they cost is walked tile by tile,
    /// serially and in parallel, never decoding a native tile whole, and its
    /// tiles are those a chunk-major walk gives.
    #[test]
    fn a_backend_that_decodes_parts_is_walked_tile_by_tile() {
        for threads in [1, 4] {
            let mut plan = Positional::plan(300, 400, (300, 200), (100, 50));
            let chunked = walk_in_parallel(&plan, threads);
            let info = plan.backend.info().clone();
            let parts = Arc::new(Parts { inner: Positional { info }, reads: Mutex::new(Vec::new()) });
            plan.backend = parts.clone();
            assert_eq!(walk_in_parallel(&plan, threads), chunked, "on {threads} threads");
            let reads = std::mem::take(&mut *parts.reads.lock().unwrap());
            assert_eq!(reads.len(), plan.tile_count() as usize, "one read a tile on {threads} threads");
            assert!(reads.iter().all(|r| r.width() <= 100 && r.height() <= 50), "on {threads} threads");
        }
    }

    /// A level whose native tile `bad` fails to decode.
    struct OneBadChunk {
        info: crate::backend::LevelInfo,
        bad: (u32, u32),
    }

    impl LevelBackend for OneBadChunk {
        fn info(&self) -> &crate::backend::LevelInfo {
            &self.info
        }

        fn decode(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage) -> Result<Array> {
            let (tw, th) = (self.info.tile_width, self.info.tile_height);
            if (rect.x0 / tw, rect.y0 / th) == self.bad {
                return Err(Error::InvalidFormat("a tile that cannot be decoded".into()));
            }
            let shape = [1, 1, rect.height(), rect.width(), sel.c.1 - sel.c.0];
            Ok(Array::new(shape, layout, crate::pixel::SampleType::U8))
        }
    }

    /// A chunk that fails to decode is reported once and the walk goes on to
    /// the next, so a caller that skips errors gets every other tile and the
    /// iterator ends.
    #[test]
    fn a_chunk_that_fails_is_reported_once_and_passed() {
        // 64-px chunks walked as 32-px tiles: the chunk-major walk.
        let mut plan = Positional::plan(128, 128, (64, 64), (32, 32));
        let info = plan.backend.info().clone();
        plan.backend = Arc::new(OneBadChunk { info, bad: (1, 0) });
        let mut errors = 0;
        let mut tiles = 0;
        let mut walk = TileIter::new(plan.clone());
        assert_eq!(walk.len(), 16);
        while let Some(t) = walk.next() {
            match t {
                Ok(_) => tiles += 1,
                Err(_) => errors += 1,
            }
            assert_eq!(walk.len(), 16 - tiles - 4 * errors, "the failed chunk's tiles are not left to come");
            assert!(tiles + errors <= 16, "the walk goes on without end");
        }
        assert_eq!(errors, 1, "the failed chunk is reported once");
        assert_eq!(tiles, 12, "the tiles of the three other chunks");
    }

    /// A caller that catches the panic of a decoder and goes on meets the next
    /// chunk, as it does after an error.
    #[test]
    fn a_chunk_that_panics_is_passed_as_well() {
        struct OnePanic(OneBadChunk);
        impl LevelBackend for OnePanic {
            fn info(&self) -> &crate::backend::LevelInfo {
                &self.0.info
            }

            fn decode(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage) -> Result<Array> {
                Ok(self.0.decode(rect, sel, layout).expect("a decoder that panics"))
            }
        }
        let mut plan = Positional::plan(128, 128, (64, 64), (32, 32));
        let info = plan.backend.info().clone();
        plan.backend = Arc::new(OnePanic(OneBadChunk { info, bad: (1, 0) }));
        let mut walk = TileIter::new(plan);
        let (mut tiles, mut panics) = (0, 0);
        loop {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| walk.next())) {
                Ok(None) => break,
                Ok(Some(tile)) => tiles += usize::from(tile.is_ok()),
                Err(_) => panics += 1,
            }
            assert!(tiles + panics <= 16, "the walk goes on without end");
        }
        assert_eq!((tiles, panics), (12, 1), "the tiles of the three other chunks, after one panic");
        assert_eq!(walk.len(), 0);
    }

    /// A level that records whether each read saw [`in_walk`].
    struct WalkProbe {
        info: crate::backend::LevelInfo,
        seen: Mutex<Vec<bool>>,
    }

    impl LevelBackend for WalkProbe {
        fn info(&self) -> &crate::backend::LevelInfo {
            &self.info
        }

        fn decode(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage) -> Result<Array> {
            self.seen.lock().unwrap().push(in_walk());
            let shape = [1, 1, rect.height(), rect.width(), sel.c.1 - sel.c.0];
            Ok(Array::new(shape, layout, crate::pixel::SampleType::U8))
        }
    }

    /// Every read of a walk, serial or parallel, chunk-major or not, sees
    /// [`in_walk`], and a read made on its own does not.
    #[test]
    fn a_walk_marks_its_reads_and_only_its_reads() {
        for (chunk, tile, threads) in [((64, 64), (32, 32), 1), ((64, 64), (32, 32), 4), ((16, 16), (48, 40), 1), ((16, 16), (48, 40), 4)] {
            let mut plan = Positional::plan(128, 96, chunk, tile);
            let info = plan.backend.info().clone();
            let probe = Arc::new(WalkProbe { info, seen: Mutex::new(Vec::new()) });
            plan.backend = probe.clone();
            par_tiles(&plan, threads, |_| Ok(())).unwrap();
            for t in TileIter::new(plan.clone()) {
                t.unwrap();
            }
            let seen = std::mem::take(&mut *probe.seen.lock().unwrap());
            assert!(!seen.is_empty() && seen.iter().all(|&w| w), "{chunk:?} {tile:?} on {threads} threads");
            assert!(!in_walk(), "the flag is restored after the walk");
            plan.decode(0, 0, &mut Scratch::new()).unwrap();
            assert_eq!(*probe.seen.lock().unwrap(), [false], "a read on its own");
        }
    }

    #[test]
    fn the_builder_flags_a_double_resolution() {
        assert!(!Tiles::size(256, 256).level(0).has_conflicting_resolution());
        assert!(Tiles::size(256, 256).level(0).mpp(0.5).has_conflicting_resolution());
    }

    #[test]
    fn native_and_sized_grids_are_distinguishable() {
        assert_eq!(Tiles::native().tile_size(), None);
        assert_eq!(Tiles::size(256, 128).tile_size(), Some((256, 128)));
    }

    #[test]
    fn crop_extracts_the_right_window_in_both_layouts() {
        // 4x2, 2 channels, interleaved: pixel p channel c -> p*2+c
        let data: Vec<u8> = (0..16).collect();
        let src = Array::from_raw(data, [1, 1, 2, 4, 2], ChannelStorage::Interleaved, crate::SampleType::U8)
            .unwrap();
        let got = crop(&src, 1, 0, 2, 1).unwrap();
        assert_eq!(got.as_slice(), &[2, 3, 4, 5]);

        // planar: channel 0 plane then channel 1 plane
        let data: Vec<u8> = (0..16).collect();
        let src =
            Array::from_raw(data, [1, 1, 2, 4, 2], ChannelStorage::Planar, crate::SampleType::U8)
                .unwrap();
        let got = crop(&src, 1, 0, 2, 1).unwrap();
        // plane 0 row 0 cols 1..3 = [1,2]; plane 1 row 0 cols 1..3 = [9,10]
        assert_eq!(got.as_slice(), &[1, 2, 9, 10]);
    }

    #[test]
    fn crop_refuses_a_window_outside_the_source() {
        let src = Array::new([1, 1, 2, 4, 1], ChannelStorage::Planar, crate::SampleType::U8);
        assert!(crop(&src, 3, 0, 2, 1).is_err());
    }
}
