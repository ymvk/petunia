// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The background tile-decode pool and the CPU pixel pipeline.
//!
//! Workers pull prioritised requests, read pixels, and composite them into a
//! fixed-size RGBA8 buffer shipped back over a channel. Two paths cover every
//! format. A fast path copies 8-bit brightfield straight to RGBA with opaque
//! alpha, and a compositor handles grayscale, 16-bit, float and N-channel
//! fluorescence, which reads planar channels, maps each active channel's window
//! to intensity, tints by its colour and adds. Both address Z and T planes
//! through the request's own plane coordinate.
//!
//! Calibration, meaning windows, channel colours and visibility, lives in
//! shared [`DisplaySettings`], and changing it invalidates the tile cache so
//! tiles re-decode under the new settings.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread;

use petunia::{Plane, SampleType};
use petunia_core::concurrency;

use super::slide::ViewSlide;
use super::tiles::{build_mips_gray, build_mips_rgba, DecodedTile, TileKey, TILE_SIZE};

/// Per-channel display state, in sample-value space.
#[derive(Clone, Copy, Debug)]
pub struct ChannelSetting {
    pub active: bool,
    /// Linear RGB tint, 0..1.
    pub color: [f32; 3],
    /// Soft window `(start, end)` mapped to 0..1 intensity.
    pub window: (f32, f32),
    /// Upper bound for the window sliders (the channel's data range).
    pub slider_max: f32,
    /// Blend strength of this channel's contribution, 0..1.
    pub opacity: f32,
}

/// Auto-computed per-channel statistics from the overview level, giving a
/// sensible default display window plus the data max the slider is bounded by.
#[derive(Clone, Copy, Debug)]
pub struct ChannelStats {
    pub window: (f32, f32),
    pub max: f32,
}

/// Shared, mutable display calibration.
///
/// Workers snapshot it per tile.
#[derive(Clone, Debug)]
pub struct DisplaySettings {
    pub channels: Vec<ChannelSetting>,
    /// Output gamma applied after compositing (1.0 = none).
    pub gamma: f32,
}

impl DisplaySettings {
    pub fn handle(self) -> Arc<Mutex<DisplaySettings>> {
        Arc::new(Mutex::new(self))
    }
}

/// The urgency of a tile request.
///
/// `Visible` always overtakes `Prefetch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodePriority {
    Prefetch,
    Visible,
}

pub struct DecodeRequest {
    pub key: TileKey,
    pub priority: DecodePriority,
    /// Distance from the viewport centre, in tiles, when this was asked for.
    ///
    /// Orders the middle of the screen ahead of its corners.
    pub dist: u32,
}

pub enum DecodeResult {
    Ok(DecodedTile),
    Err {
        key: TileKey,
        message: String,
    },
    /// The view moved on before a worker reached this request, so it was never
    /// decoded.
    ///
    /// Carries the key because the cache has it marked pending and would
    /// otherwise never re-request it, leaving a permanent hole.
    Dropped(TileKey),
}

/// The keys the current frame wants, shared with the decode workers.
///
/// A request cannot be cancelled once queued, and over a network each one is a
/// multi-second fetch, so after a zoom the workers would otherwise grind
/// through requests for where the viewport was, inserting sharp tiles off to
/// the side while the middle of the screen waited behind them.
///
/// A worker therefore checks this set before decoding and skips anything no
/// longer wanted. It is a *set of what is wanted now* rather than a generation
/// counter, because a counter bumped on camera movement would invalidate
/// everything mid-drag, including the tiles still on screen, so a continuous
/// pan would decode nothing at all until it stopped.
pub type WantedTiles = Arc<RwLock<HashSet<TileKey>>>;

struct QueuedRequest {
    request: DecodeRequest,
    seq: u64,
}
impl PartialEq for QueuedRequest {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for QueuedRequest {}
impl PartialOrd for QueuedRequest {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for QueuedRequest {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap: larger pops first.
        rank(self.request.priority)
            .cmp(&rank(other.request.priority))
            // Coarser level first (the index *is* coarseness). A level up from
            // the target covers the same screen in a quarter of the tiles at a
            // quarter of the bytes, so taking it first turns one long wait for
            // full detail into a quick rough pass that then sharpens - which
            // matters most on exactly the slow links where the wait is felt.
            .then(self.request.key.level.cmp(&other.request.key.level))
            // Nearer the viewport centre first: reversed, because smaller wins
            // and this is a max-heap.
            .then(other.request.dist.cmp(&self.request.dist))
            // Newest first, so a fresh view outranks a stale backlog.
            .then(self.seq.cmp(&other.seq))
    }
}
fn rank(p: DecodePriority) -> u8 {
    match p {
        DecodePriority::Prefetch => 0,
        DecodePriority::Visible => 1,
    }
}

/// The requests waiting for a worker, and whether the queue has closed.
///
/// Both sit under one lock. A worker that finds the heap empty and the queue
/// open waits on that lock, so a close cannot fall between its check and its
/// wait and leave it asleep for good.
struct PriorityQueue {
    state: Mutex<(BinaryHeap<QueuedRequest>, bool)>,
    cv: Condvar,
}
impl PriorityQueue {
    fn new() -> Self {
        Self { state: Mutex::new((BinaryHeap::new(), false)), cv: Condvar::new() }
    }
    fn push(&self, request: DecodeRequest, seq: u64) {
        if let Ok(mut state) = self.state.lock() {
            state.0.push(QueuedRequest { request, seq });
            self.cv.notify_one();
        }
    }
    /// The next request, waiting for one; `None` once the queue has closed
    /// and is empty.
    fn pop(&self) -> Option<DecodeRequest> {
        let mut state = self.state.lock().ok()?;
        loop {
            if let Some(item) = state.0.pop() {
                return Some(item.request);
            }
            if state.1 {
                return None;
            }
            state = self.cv.wait(state).ok()?;
        }
    }
    fn close(&self) {
        if let Ok(mut state) = self.state.lock() {
            state.1 = true;
        }
        self.cv.notify_all();
    }
}

pub struct DecoderPool {
    queue: Arc<PriorityQueue>,
    seq: AtomicU64,
    pub rx_result: Receiver<DecodeResult>,
}

impl DecoderPool {
    pub fn spawn(
        slide: Arc<ViewSlide>,
        n_workers: usize,
        settings: Arc<Mutex<DisplaySettings>>,
        channel_16bit: bool,
        wanted: WantedTiles,
    ) -> Self {
        let n_workers = n_workers.max(1);
        // Each worker reads one viewer tile at a time, so a local worker gets an
        // even share of the cores for the stored units inside its tile, rounded
        // up: rounded down, ten workers on sixteen cores kept six idle. A remote
        // worker spends its time waiting on the network and gets one.
        let share = if slide.is_remote() {
            1
        } else {
            concurrency::inner_parallelism().div_ceil(n_workers)
        };
        let queue = Arc::new(PriorityQueue::new());
        let (tx, rx_result) = mpsc::channel::<DecodeResult>();
        for i in 0..n_workers {
            let q = Arc::clone(&queue);
            let tx = tx.clone();
            let slide = Arc::clone(&slide);
            let settings = Arc::clone(&settings);
            let wanted = Arc::clone(&wanted);
            thread::Builder::new()
                .name(format!("petunia-view-decode-{i}"))
                .spawn(move || {
                    concurrency::enter_worker(share);
                    while let Some(req) = q.pop() {
                        let key = req.key;
                        // Still wanted? A pop is not a promise: the view may
                        // have moved while this sat in the queue, and decoding
                        // it now would spend a worker (and, remotely, a round
                        // trip) on a tile nothing will draw.
                        let still_wanted = wanted
                            .read()
                            .map(|w| w.contains(&key))
                            .unwrap_or(true);
                        if !still_wanted {
                            if tx.send(DecodeResult::Dropped(key)).is_err() {
                                return;
                            }
                            continue;
                        }
                        // A panic in a worker must not silently kill the
                        // thread (that would leave its tile stuck `pending`
                        // forever -> permanent hole). Catch it and report an
                        // error result instead; the worker lives on.
                        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                            || decode_one(&slide, key, &settings, channel_16bit),
                        ))
                        .unwrap_or_else(|_| DecodeResult::Err {
                            key,
                            message: "decode panicked".into(),
                        });
                        if tx.send(result).is_err() {
                            return;
                        }
                    }
                })
                .expect("spawn decode worker");
        }
        drop(tx);
        Self {
            queue,
            seq: AtomicU64::new(0),
            rx_result,
        }
    }

    pub fn request(&self, req: DecodeRequest) {
        let seq = self.seq.fetch_add(1, AtomicOrdering::Relaxed);
        self.queue.push(req, seq);
    }
}

impl Drop for DecoderPool {
    fn drop(&mut self) {
        self.queue.close();
    }
}

fn decode_one(
    slide: &ViewSlide,
    key: TileKey,
    settings: &Arc<Mutex<DisplaySettings>>,
    channel_16bit: bool,
) -> DecodeResult {
    let lvl = key.level as usize;
    let Some(info) = slide.level_info(lvl) else {
        return err(key, format!("level {} out of bounds", key.level));
    };
    let (lw, lh) = (info.width, info.height);
    let x0 = key.tile_x.saturating_mul(TILE_SIZE);
    let y0 = key.tile_y.saturating_mul(TILE_SIZE);
    if x0 >= lw || y0 >= lh {
        return err(key, format!("tile outside level {}×{}", lw, lh));
    }
    let x1 = (x0 + TILE_SIZE).min(lw);
    let y1 = (y0 + TILE_SIZE).min(lh);

    let plane = Plane { t: key.t, z: key.z };
    let is_color = slide.photometric().is_color() && slide.sample_type() == SampleType::U8;

    if is_color {
        // Fast path: 8-bit RGB/RGBA. One interleaved read, straight copy.
        let nc = slide.channel_count();
        let region =
            slide.region(lvl, (x0, x1), (y0, y1)).plane(plane).c(0..nc).interleaved();
        let img = match slide.image().read(region) {
            Ok(i) => i,
            Err(e) => return err(key, format!("read: {e}")),
        };
        let mut rgba = vec![0u8; (TILE_SIZE * TILE_SIZE * 4) as usize];
        pack_color_u8(&img, &mut rgba);
        DecodeResult::Ok(DecodedTile::Color { key, mips: build_mips_rgba(rgba) })
    } else {
        // Compositor: store each channel raw, normalized to R16Unorm.
        // Window / colour / opacity are applied later in the shader, so a
        // calibration change never re-decodes - only `slider_max` (fixed
        // per channel) affects the normalization here.
        let nc = slide.channel_count() as usize;
        let snapshot = match settings.lock() {
            Ok(s) => s.clone(),
            Err(_) => return err(key, "settings lock poisoned".into()),
        };
        let st = slide.sample_type();
        let region = slide
            .region(lvl, (x0, x1), (y0, y1))
            .t(key.t..key.t + 1)
            .z(key.z..key.z + 1)
            .c(0..nc as u32)
            .planar();
        let vol = match slide.image().read(region) {
            Ok(v) => v,
            Err(e) => return err(key, format!("read: {e}")),
        };
        let bpp = if channel_16bit { 2 } else { 1 };
        let mut channels = Vec::with_capacity(nc);
        for c in 0..nc {
            let slider_max = snapshot.channels.get(c).map(|s| s.slider_max).unwrap_or(1.0);
            let base = normalize_plane(&vol, c, channel_norm(st, slider_max), channel_16bit);
            channels.push(build_mips_gray(base, bpp));
        }
        DecodeResult::Ok(DecodedTile::Channels { key, channels })
    }
}

fn err(key: TileKey, message: String) -> DecodeResult {
    DecodeResult::Err { key, message }
}

/// Copy an interleaved 8-bit RGB/RGBA region into the top-left of a
/// `TILE_SIZE²` RGBA tile.
///
/// Alpha forced opaque so brightfield never fades into the clear colour.
fn pack_color_u8(img: &petunia::Array, dst: &mut [u8]) {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let nc = img.channels() as usize;
    let src = img.as_slice();
    let ts = TILE_SIZE as usize;
    for y in 0..h {
        for x in 0..w {
            let so = (y * w + x) * nc;
            let do_ = (y * ts + x) * 4;
            match nc {
                1 => {
                    let g = src[so];
                    dst[do_] = g;
                    dst[do_ + 1] = g;
                    dst[do_ + 2] = g;
                }
                _ => {
                    dst[do_] = src[so];
                    dst[do_ + 1] = src[so + 1];
                    dst[do_ + 2] = src[so + 2];
                }
            }
            dst[do_ + 3] = 255;
        }
    }
}

/// Normalize one channel plane of a planar array into the top-left of a
/// `TILE_SIZE²` R16Unorm buffer, mapping each raw sample to
/// `(raw / norm).clamp(0,1)` and storing it as a little-endian u16.
///
/// Edges stay zero. The window/colour/opacity are applied later in the shader;
/// this keeps decode independent of calibration.
///
/// `vol` is planar with `T == 1` and `Z == 1`, so channel `ch`'s samples are
/// one contiguous `H * W` slab at `ch * plane_stride`.
fn normalize_plane(vol: &petunia::Array, ch: usize, norm: f32, sixteen: bool) -> Vec<u8> {
    let c = vol.channels() as usize;
    let h = vol.height() as usize;
    let w = vol.width() as usize;
    let bps = vol.sample_type().bytes();
    let plane_stride = h * w * bps;
    let ts = TILE_SIZE as usize;
    let out_bpp = if sixteen { 2 } else { 1 };
    let mut out = vec![0u8; ts * ts * out_bpp];
    if ch >= c {
        return out;
    }
    let inv = if norm > 0.0 { 1.0 / norm } else { 1.0 };
    let base = ch * plane_stride;
    for y in 0..h {
        for x in 0..w {
            let off = base + (y * w + x) * bps;
            let raw = sample_to_f32(vol.as_slice(), vol.sample_type(), off);
            let n = (raw * inv).clamp(0.0, 1.0);
            let dout = (y * ts + x) * out_bpp;
            if sixteen {
                let u = (n * 65535.0 + 0.5) as u16;
                out[dout] = (u & 0xff) as u8;
                out[dout + 1] = (u >> 8) as u8;
            } else {
                out[dout] = (n * 255.0 + 0.5) as u8;
            }
        }
    }
    out
}

/// Normalization divisor for a channel, which is the sample type's max for
/// integer data, so the R16Unorm texture preserves the raw value, and the
/// channel's data max for float data.
///
/// The shader's window is normalized by the same factor so the math is
/// identical to sample-value space.
pub fn channel_norm(st: SampleType, slider_max: f32) -> f32 {
    if st.is_float() {
        slider_max.max(1.0)
    } else {
        sample_type_max(st)
    }
}

fn sample_type_max(st: SampleType) -> f32 {
    match st {
        SampleType::U8 => 255.0,
        SampleType::I8 => i8::MAX as f32,
        SampleType::U16 => 65535.0,
        SampleType::I16 => i16::MAX as f32,
        SampleType::U32 => u32::MAX as f32,
        SampleType::I32 => i32::MAX as f32,
        SampleType::F32 | SampleType::F64 => 1.0,
    }
}

/// Read one sample at byte offset `off` as f32 (native-endian).
fn sample_to_f32(data: &[u8], st: SampleType, off: usize) -> f32 {
    match st {
        SampleType::U8 => data[off] as f32,
        SampleType::I8 => (data[off] as i8) as f32,
        SampleType::U16 => u16::from_le_bytes([data[off], data[off + 1]]) as f32,
        SampleType::I16 => i16::from_le_bytes([data[off], data[off + 1]]) as f32,
        SampleType::U32 => {
            u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]) as f32
        }
        SampleType::I32 => {
            i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]) as f32
        }
        SampleType::F32 => {
            f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
        }
        SampleType::F64 => f64::from_le_bytes([
            data[off],
            data[off + 1],
            data[off + 2],
            data[off + 3],
            data[off + 4],
            data[off + 5],
            data[off + 6],
            data[off + 7],
        ]) as f32,
    }
}

/// Per-channel stats from the smallest pyramid level, giving a default display
/// window of `[min, 99.9-percentile]`, which makes dim fluorescence such as
/// Xenium morphology visible, plus the data `max` that bounds the UI sliders.
///
/// A colour 8-bit slide gets the trivial `(0, 255)` window and a max of 255.
pub fn compute_channel_stats(slide: &ViewSlide) -> Vec<ChannelStats> {
    let nc = slide.channel_count() as usize;
    let (flo, fhi) = sample_full_range(slide.sample_type());
    let default = ChannelStats { window: (flo, fhi), max: fhi.max(1.0) };
    if slide.photometric().is_color() && slide.sample_type() == SampleType::U8 {
        return vec![ChannelStats { window: (0.0, 255.0), max: 255.0 }; nc];
    }
    let n_levels = slide.level_count();
    if n_levels == 0 {
        return vec![default; nc];
    }
    let coarsest = n_levels - 1;
    let Some((w, h)) = slide.level_dimensions(coarsest) else {
        return vec![default; nc];
    };
    let plane = slide.default_plane();
    let region = slide
        .region(coarsest, (0, w), (0, h))
        .t(plane.t..plane.t + 1)
        .z(plane.z..plane.z + 1)
        .c(0..nc as u32)
        .planar();
    let vol = match slide.image().read(region) {
        Ok(v) => v,
        Err(_) => return vec![default; nc],
    };
    let bps = vol.sample_type().bytes();
    let plane_stride = (h as usize) * (w as usize) * bps;
    let mut out = Vec::with_capacity(nc);
    for ch in 0..nc {
        let base = ch * plane_stride;
        let mut vals: Vec<f32> = Vec::with_capacity((w * h) as usize);
        for i in 0..(w * h) as usize {
            vals.push(sample_to_f32(vol.as_slice(), vol.sample_type(), base + i * bps));
        }
        out.push(stats_of(vals, default));
    }
    out
}

/// The display window and slider bound for one channel's samples: from the
/// least to the 99.9th percentile, with the greatest as the bound.
///
/// Only finite samples count. A float image marks missing data with NaN, and
/// one NaN among the samples would leave a sort by comparison in no order at
/// all; an infinity would stretch the window past every real sample. A
/// channel with no finite sample gets `default`.
fn stats_of(mut vals: Vec<f32>, default: ChannelStats) -> ChannelStats {
    vals.retain(|v| v.is_finite());
    if vals.is_empty() {
        return default;
    }
    vals.sort_by(f32::total_cmp);
    let lo = vals[0];
    let dmax = vals[vals.len() - 1];
    let hi_idx = ((vals.len() as f32) * 0.999) as usize;
    let hi = vals[hi_idx.min(vals.len() - 1)];
    let hi = if hi > lo { hi } else { lo + 1.0 };
    // Slider upper bound: the real data max, but never below the
    // default window's top, and at least 1 so the slider isn't degenerate.
    let max = dmax.max(hi).max(1.0);
    ChannelStats { window: (lo, hi), max }
}

fn sample_full_range(st: SampleType) -> (f32, f32) {
    match st {
        SampleType::U8 => (0.0, 255.0),
        SampleType::I8 => (i8::MIN as f32, i8::MAX as f32),
        SampleType::U16 => (0.0, u16::MAX as f32),
        SampleType::I16 => (i16::MIN as f32, i16::MAX as f32),
        SampleType::U32 => (0.0, u32::MAX as f32),
        SampleType::I32 => (i32::MIN as f32, i32::MAX as f32),
        SampleType::F32 | SampleType::F64 => (0.0, 1.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Workers waiting on an empty queue all leave when it closes, however
    /// the close falls against their waits. Run many times over, since the
    /// race it guards is a matter of timing.
    #[test]
    fn closing_the_queue_wakes_every_waiting_worker() {
        for round in 0..300 {
            let queue = Arc::new(PriorityQueue::new());
            let (tx, rx) = mpsc::channel::<()>();
            let workers: Vec<_> = (0..4)
                .map(|_| {
                    let (queue, tx) = (Arc::clone(&queue), tx.clone());
                    std::thread::spawn(move || {
                        while queue.pop().is_some() {}
                        let _ = tx.send(());
                    })
                })
                .collect();
            // Now and then let the workers reach their wait first.
            if round % 3 == 0 {
                std::thread::yield_now();
            }
            queue.close();
            for _ in 0..workers.len() {
                rx.recv_timeout(std::time::Duration::from_secs(10)).expect("a worker slept through the close");
            }
            for w in workers {
                w.join().unwrap();
            }
        }
    }

    /// Statistics come from the finite samples alone, in any order.
    #[test]
    fn channel_statistics_pass_over_what_is_not_a_number() {
        let default = ChannelStats { window: (0.0, 1.0), max: 1.0 };
        let plain: Vec<f32> = (0..1000).map(|i| i as f32).collect();
        let want = stats_of(plain.clone(), default);
        assert_eq!((want.window, want.max), ((0.0, 999.0), 999.0));
        // The same samples with NaN and infinities scattered among them.
        let mut mixed = Vec::new();
        for (i, v) in plain.iter().rev().enumerate() {
            mixed.push(*v);
            match i % 7 {
                0 => mixed.push(f32::NAN),
                3 => mixed.push(f32::INFINITY),
                5 => mixed.push(f32::NEG_INFINITY),
                _ => {}
            }
        }
        let got = stats_of(mixed, default);
        assert_eq!((got.window, got.max), (want.window, want.max));
        // Nothing finite: the default. One value: a window of some width.
        let none = stats_of(vec![f32::NAN; 16], default);
        assert_eq!((none.window, none.max), (default.window, default.max));
        let flat = stats_of(vec![5.0; 16], default);
        assert_eq!((flat.window, flat.max), ((5.0, 6.0), 6.0));
    }

    /// A file under the directory `PETUNIA_TEST_DATA` names, or `None` when the
    /// variable is unset or the file is missing, so the test skips.
    fn fixture(rel: &str) -> Option<std::path::PathBuf> {
        let path = std::path::PathBuf::from(std::env::var_os("PETUNIA_TEST_DATA")?).join(rel);
        path.exists().then_some(path)
    }

    /// Build a no-op-ish DisplaySettings (windows from auto, white tint).
    fn settings_for(slide: &ViewSlide) -> Arc<Mutex<DisplaySettings>> {
        let channels = compute_channel_stats(slide)
            .iter()
            .map(|s| ChannelSetting {
                active: true,
                color: [1.0, 1.0, 1.0],
                window: s.window,
                slider_max: s.max,
                opacity: 1.0,
            })
            .collect();
        DisplaySettings { channels, gamma: 1.0 }.handle()
    }

    /// Decode the top-left tile of the coarsest level and assert it
    /// produces a full, correctly-sized RGBA buffer (no panic / no
    /// indexing bug in the pixel pipeline).
    fn queued(key: TileKey, priority: DecodePriority, dist: u32, seq: u64) -> QueuedRequest {
        QueuedRequest { request: DecodeRequest { key, priority, dist }, seq }
    }

    fn key_at(level: u8, tile_x: u32) -> TileKey {
        TileKey { level, tile_x, tile_y: 0, t: 0, z: 0 }
    }

    /// The scheduling policy, pinned in the order the rules apply.
    ///
    /// This is the answer to "what gets decoded first", and it is tested
    /// because every rule here is invisible from the outside. A wrong one shows
    /// up only as a viewer that feels slow.
    #[test]
    fn decode_order_is_visible_then_coarse_then_central_then_recent() {
        use DecodePriority::{Prefetch, Visible};
        let visible = queued(key_at(2, 0), Visible, 5, 1);
        let prefetch = queued(key_at(2, 0), Prefetch, 0, 99);
        assert!(visible > prefetch, "a visible tile outranks any prefetch");

        // Within one class, coarser first: it covers the same screen in a
        // quarter of the tiles, so detail arrives in stages.
        let coarse = queued(key_at(3, 0), Visible, 5, 1);
        let fine = queued(key_at(2, 0), Visible, 0, 99);
        assert!(coarse > fine, "coarser level is decoded before finer");

        // Same class and level: nearer the viewport centre first.
        let near = queued(key_at(2, 0), Visible, 0, 1);
        let far = queued(key_at(2, 9), Visible, 4, 99);
        assert!(near > far, "tiles near the centre outrank the corners");

        // Same class, level and distance: the newer request wins, so a fresh
        // view is not served behind a stale backlog.
        let newer = queued(key_at(2, 0), Visible, 2, 100);
        let older = queued(key_at(2, 1), Visible, 2, 1);
        assert!(newer > older, "the newest request of equal rank goes first");
    }

    /// A pop is not a promise. A request the view has moved past is skipped
    /// and says so, so the cache can stop treating it as on its way.
    #[test]
    fn a_request_no_longer_wanted_is_dropped_rather_than_decoded() {
        let Some(path) = fixture("ome-tiff/test_002.ome.tiff") else { return };
        let slide = ViewSlide::open(&path.to_string_lossy()).expect("open fixture");
        let settings = settings_for(&slide);
        let wanted: WantedTiles = WantedTiles::default();
        let pool = DecoderPool::spawn(Arc::clone(&slide), 1, settings, true, Arc::clone(&wanted));

        // Nothing is wanted, so this must come back undecoded.
        let key = key_at((slide.level_count() - 1) as u8, 0);
        pool.request(DecodeRequest { key, priority: DecodePriority::Visible, dist: 0 });
        match pool.rx_result.recv().expect("a result") {
            DecodeResult::Dropped(k) => assert_eq!(k, key),
            _ => panic!("an unwanted request must not be decoded"),
        }

        // Now want it, and the same request decodes.
        wanted.write().unwrap().insert(key);
        pool.request(DecodeRequest { key, priority: DecodePriority::Visible, dist: 0 });
        match pool.rx_result.recv().expect("a result") {
            DecodeResult::Ok(tile) => assert_eq!(tile.key(), key),
            DecodeResult::Dropped(_) => panic!("a wanted request must be decoded"),
            DecodeResult::Err { message, .. } => panic!("decode: {message}"),
        }
    }

    fn assert_coarsest_tile_decodes(rel: &str) {
        let Some(path) = fixture(rel) else { return };
        let slide = ViewSlide::open(&path.to_string_lossy())
            .unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
        let settings = settings_for(&slide);
        let plane = slide.default_plane();
        let level = (slide.level_count() - 1) as u8;
        let key = TileKey { level, tile_x: 0, tile_y: 0, t: plane.t, z: plane.z };
        match decode_one(&slide, key, &settings, true) {
            DecodeResult::Ok(DecodedTile::Color { mips, .. }) => {
                assert!(!mips.is_empty());
                assert_eq!(mips[0].len(), (TILE_SIZE * TILE_SIZE * 4) as usize);
            }
            DecodeResult::Ok(DecodedTile::Channels { channels, .. }) => {
                assert!(!channels.is_empty());
                for ch in &channels {
                    assert!(!ch.is_empty());
                    // 16-bit channel base plane: TILE_SIZE² x 2 bytes.
                    assert_eq!(ch[0].len(), (TILE_SIZE * TILE_SIZE * 2) as usize);
                }
            }
            DecodeResult::Err { message, .. } => panic!("decode {rel}: {message}"),
            DecodeResult::Dropped(_) => unreachable!("decode_one never drops"),
        }
    }

    #[test]
    fn color_fast_path_svs() {
        assert_coarsest_tile_decodes("svs/test_001.svs");
    }

    #[test]
    fn compositor_path_uint16() {
        assert_coarsest_tile_decodes("ome-tiff/dtype_uint16.ome.tiff");
    }

    #[test]
    fn compositor_path_int16() {
        assert_coarsest_tile_decodes("ome-tiff/dtype_int16.ome.tiff");
    }

    #[test]
    fn compositor_path_float32() {
        assert_coarsest_tile_decodes("ome-tiff/dtype_float32.ome.tiff");
    }

    /// Concurrent reproduction, spinning up the real multi-worker pool and
    /// flooding it with every fine-level SCN tile at once, which is the pattern
    /// a zoom-in produces.
    ///
    /// Catches a reader that claims `Sync` but isn't safe under concurrent
    /// `read`.
    #[test]
    fn compositor_path_scn_concurrent() {
        let Some(path) = fixture("scn/test_001.scn") else { return };
        let slide = ViewSlide::open(&path.to_string_lossy()).expect("open scn");
        let settings = settings_for(&slide);
        // Everything requested below is wanted, so nothing is skipped: this
        // test is about workers surviving concurrency, not about scheduling.
        let wanted: WantedTiles = WantedTiles::default();
        let pool = DecoderPool::spawn(
            Arc::clone(&slide),
            6,
            settings,
            true,
            Arc::clone(&wanted),
        );

        let plane = slide.default_plane();
        let (lw, lh) = slide.level_dimensions(0).unwrap();
        let tx_max = lw.div_ceil(TILE_SIZE);
        let ty_max = lh.div_ceil(TILE_SIZE);
        let mut expected = 0usize;
        for ty in 0..ty_max {
            for tx in 0..tx_max {
                let key = TileKey { level: 0, tile_x: tx, tile_y: ty, t: plane.t, z: plane.z };
                wanted.write().unwrap().insert(key);
                pool.request(DecodeRequest {
                    key,
                    priority: DecodePriority::Visible,
                    dist: 0,
                });
                expected += 1;
            }
        }
        // Drain results (blocking) until all are accounted for.
        let mut got = 0usize;
        while got < expected {
            match pool.rx_result.recv() {
                Ok(_) => got += 1,
                Err(_) => break,
            }
        }
        assert_eq!(got, expected, "all tiles must come back without a worker dying");
    }

    #[test]
    fn auto_windows_one_per_channel() {
        let Some(path) = fixture("ome-tiff/dtype_uint16.ome.tiff") else { return };
        let slide = ViewSlide::open(&path.to_string_lossy()).unwrap();
        let stats = compute_channel_stats(&slide);
        assert_eq!(stats.len(), slide.channel_count() as usize);
        for s in stats {
            assert!(s.window.1 > s.window.0, "window must be non-degenerate");
            assert!(s.max >= s.window.1, "slider max must cover the window");
        }
    }
}
