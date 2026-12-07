// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A synthetic tile grid and a bounded cache of decoded GPU tile textures.
//!
//! A tile is either one sRGB RGBA texture, for 8-bit brightfield, or one
//! single-channel texture per channel holding raw sample values. In the second
//! case window, colour and opacity are applied at draw time by the composite
//! pipeline, so changing them never re-decodes.
//!
//! Both carry a box-filter mip chain generated off-thread on the decode
//! workers, so the cache only uploads pre-made levels and the render thread
//! does no downsampling. The mips remove shimmer when a pyramid level is shown
//! well below 1:1, which matters most on pyramids whose levels are spaced more
//! than 2x apart. Both kinds share one bind-group layout, and eviction is
//! least-recently-used under a byte budget.
//!
//! # Distinct from [`petunia_core::TileCache`]
//!
//! The names collide; the caches do not. This one holds GPU resources and
//! evicts at a frame boundary, after everything visible has been touched,
//! specifically so a tile about to be drawn is never dropped.
//! [`petunia_core::TileCache`] holds decoded CPU pixels and evicts eagerly on
//! insert.
//!
//! They are layers rather than alternatives, and the viewer keeps only this
//! one. A tile is decoded once and uploaded straight to the GPU, so a CPU cache
//! underneath would hold a second copy of a working set already in video
//! memory. The core cache is for consumers reading pixels back, which the
//! viewer never does.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

/// Synthetic tile edge, in slide pixels at the tile's pyramid level. 512
/// matches the common WSI native tile (e.g. SCN) so one decode covers one
/// native tile instead of re-decoding it per 256-sub-tile.
pub const TILE_SIZE: u32 = 512;

/// Mip levels per tile.
///
/// The pyramid levels are 2x (brightfield) to 4x (SCN) apart, so a tile is
/// never minified more than ~4x before the level switches; 4 mip levels
/// (512->256->128->64, covering 8x) is ample. Capping here cuts `write_texture`
/// calls and box-downsample work markedly against a full chain to 1x1,
/// especially for multi-channel fluorescence, which builds one chain per
/// channel.
const MIP_LEVELS: usize = 4;

/// Approximate VRAM of a color tile including the mip tail.
const COLOR_TILE_BYTES: usize = (TILE_SIZE * TILE_SIZE * 4 * 4 / 3) as usize;

/// Identifies one synthetic tile.
///
/// The plane `(t, z)` is part of the key so flipping Z slices / timepoints
/// keeps both planes' tiles cached.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileKey {
    pub level: u8,
    pub tile_x: u32,
    pub tile_y: u32,
    pub t: u32,
    pub z: u32,
}

/// Decoded bytes for one tile (each variant carries a full mip chain,
/// `mips[0]` = base, generated off-thread).
pub enum DecodedTile {
    Color { key: TileKey, mips: Vec<Vec<u8>> },
    Channels { key: TileKey, channels: Vec<Vec<Vec<u8>>> },
}

impl DecodedTile {
    pub fn key(&self) -> TileKey {
        match self {
            DecodedTile::Color { key, .. } => *key,
            DecodedTile::Channels { key, .. } => *key,
        }
    }
}

/// The GPU-side payload of a cached tile, being bind groups ready to draw.
pub enum TilePayload {
    Color(wgpu::BindGroup),
    Channels(Vec<wgpu::BindGroup>),
}

struct CachedTile {
    payload: TilePayload,
    last_used_frame: u64,
    byte_size: usize,
}

/// Tiles whose decode failed, waiting to be asked for again.
///
/// A failure over a network is usually a server shedding a burst, which
/// answers 503 and serves the same range a moment later. So a failed tile is
/// not shown black at once. It waits out a backoff that doubles from a second,
/// is asked for again if it is still in view, and is given up on only after
/// [`FailedTiles::ATTEMPTS`] failures in a row.
#[derive(Default)]
pub struct FailedTiles {
    /// Failures so far, and when the tile may be asked for again.
    tiles: HashMap<TileKey, (u32, Instant)>,
}

impl FailedTiles {
    /// Failures in a row before a tile is given up on.
    pub const ATTEMPTS: u32 = 4;

    /// Record a failure of `key` at `now`, and say whether to ask again.
    pub fn record(&mut self, key: TileKey, now: Instant) -> bool {
        let (failures, retry_at) = self.tiles.entry(key).or_insert((0, now));
        *failures += 1;
        *retry_at = now + Duration::from_secs(1 << (*failures - 1).min(3));
        *failures < Self::ATTEMPTS
    }

    /// Whether `key` is waiting out its backoff at `now`.
    pub fn waiting(&self, key: TileKey, now: Instant) -> bool {
        self.tiles.get(&key).is_some_and(|&(_, retry_at)| now < retry_at)
    }

    /// Forget `key`'s failures, once it decoded.
    pub fn clear(&mut self, key: TileKey) {
        self.tiles.remove(&key);
    }

    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }
}

pub struct TileCache {
    tiles: HashMap<TileKey, CachedTile>,
    pending: HashSet<TileKey>,
    failed: FailedTiles,
    frame: u64,
    used_bytes: usize,
    budget_bytes: usize,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// Channel tiles use R16Unorm (true) or the R8Unorm fallback (false).
    channel_16bit: bool,
}

impl TileCache {
    pub fn new(
        bind_group_layout: wgpu::BindGroupLayout,
        sampler: wgpu::Sampler,
        budget_bytes: usize,
        channel_16bit: bool,
    ) -> Self {
        Self {
            tiles: HashMap::new(),
            pending: HashSet::new(),
            failed: FailedTiles::default(),
            frame: 0,
            used_bytes: 0,
            budget_bytes,
            bind_group_layout,
            sampler,
            channel_16bit,
        }
    }

    /// Change the byte budget and immediately evict down to it.
    pub fn set_budget(&mut self, budget_bytes: usize) {
        self.budget_bytes = budget_bytes;
        self.enforce_budget();
    }

    /// Bytes per sample in a channel plane, matching the texture format.
    pub fn channel_bpp(&self) -> usize {
        if self.channel_16bit {
            2
        } else {
            1
        }
    }

    pub fn begin_frame(&mut self) {
        self.frame = self.frame.wrapping_add(1);
    }

    pub fn touch(&mut self, key: TileKey) {
        if let Some(t) = self.tiles.get_mut(&key) {
            t.last_used_frame = self.frame;
        }
    }

    pub fn get(&self, key: TileKey) -> Option<&TilePayload> {
        self.tiles.get(&key).map(|t| &t.payload)
    }

    /// Whether `key` was asked for and has not arrived, or failed and is
    /// waiting out its backoff, so that it is not asked for again yet.
    pub fn is_pending(&self, key: TileKey) -> bool {
        self.pending.contains(&key) || (!self.failed.is_empty() && self.failed.waiting(key, Instant::now()))
    }

    /// Record that `key` failed to decode, and say whether it will be asked
    /// for again. It leaves `pending` either way.
    pub fn record_failure(&mut self, key: TileKey) -> bool {
        self.pending.remove(&key);
        self.failed.record(key, Instant::now())
    }

    pub fn mark_pending(&mut self, key: TileKey) {
        if !self.tiles.contains_key(&key) {
            self.pending.insert(key);
        }
    }

    /// Forget that `key` was requested, without inserting anything.
    ///
    /// For a request a worker skipped because the view moved on. The tile is
    /// not in the cache and is no longer coming, so leaving it `pending` would
    /// make `plan_tiles` skip re-requesting it forever if it came back into
    /// view.
    pub fn unmark_pending(&mut self, key: TileKey) {
        self.pending.remove(&key);
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn insert(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, decoded: DecodedTile) {
        let key = decoded.key();
        self.pending.remove(&key);
        self.failed.clear(key);
        if self.tiles.contains_key(&key) {
            return;
        }
        let (payload, byte_size) = match decoded {
            DecodedTile::Color { mips, .. } => {
                let bg = self.upload_color(device, queue, mips);
                (TilePayload::Color(bg), COLOR_TILE_BYTES)
            }
            DecodedTile::Channels { channels, .. } => {
                let n = channels.len();
                let plane_bytes = (TILE_SIZE * TILE_SIZE) as usize * self.channel_bpp() * 4 / 3;
                let bgs = channels
                    .into_iter()
                    .map(|mips| self.upload_channel(device, queue, mips))
                    .collect();
                (TilePayload::Channels(bgs), n * plane_bytes)
            }
        };
        self.used_bytes += byte_size;
        self.tiles.insert(
            key,
            CachedTile { payload, last_used_frame: self.frame, byte_size },
        );
        // NB: eviction is NOT done here. It runs once at end of frame via
        // `enforce_budget`, after `plan_tiles` has touched every tile in
        // use this frame - otherwise we'd evict a soon-to-be-drawn tile
        // (not yet touched) and leave a permanent hole.
    }

    /// Upload an RGBA8 tile from a pre-built mip chain.
    fn upload_color(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mips: Vec<Vec<u8>>,
    ) -> wgpu::BindGroup {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("view color tile"),
            size: wgpu::Extent3d {
                width: TILE_SIZE,
                height: TILE_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: mips.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (level, data) in mips.into_iter().enumerate() {
            let size = (TILE_SIZE >> level).max(1);
            write_mip(queue, &texture, level as u32, size, 4, &data);
        }
        self.bind_group(device, &texture)
    }

    /// Upload one single-channel tile (R16Unorm or R8Unorm) from a
    /// pre-built mip chain.
    fn upload_channel(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mips: Vec<Vec<u8>>,
    ) -> wgpu::BindGroup {
        let (format, bpp) = if self.channel_16bit {
            (wgpu::TextureFormat::R16Unorm, 2u32)
        } else {
            (wgpu::TextureFormat::R8Unorm, 1u32)
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("view channel tile"),
            size: wgpu::Extent3d {
                width: TILE_SIZE,
                height: TILE_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: mips.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (level, data) in mips.into_iter().enumerate() {
            let size = (TILE_SIZE >> level).max(1);
            write_mip(queue, &texture, level as u32, size, bpp, &data);
        }
        self.bind_group(device, &texture)
    }

    fn bind_group(&self, device: &wgpu::Device, texture: &wgpu::Texture) -> wgpu::BindGroup {
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("view tile bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    /// Evict least-recently-used tiles until under budget.
    ///
    /// Call once per frame AFTER touching everything in use, so current-frame
    /// tiles are the newest and are never evicted. If only current-frame tiles
    /// remain, stop (tolerate a transient over-budget rather than drop an
    /// in-use tile).
    pub fn enforce_budget(&mut self) {
        while self.used_bytes > self.budget_bytes {
            let victim = self
                .tiles
                .iter()
                .min_by_key(|(_, t)| t.last_used_frame)
                .map(|(k, t)| (*k, t.last_used_frame));
            match victim {
                Some((key, last_used)) if last_used != self.frame => {
                    if let Some(t) = self.tiles.remove(&key) {
                        self.used_bytes = self.used_bytes.saturating_sub(t.byte_size);
                    }
                }
                _ => break,
            }
        }
    }
}

fn write_mip(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    level: u32,
    size: u32,
    bytes_per_pixel: u32,
    data: &[u8],
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: level,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size * bytes_per_pixel),
            rows_per_image: Some(size),
        },
        wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
    );
}

/// Build the box-filter mip chain for an RGBA8 base tile (`base` is `TILE_SIZE²
/// x 4`).
///
/// Returned `Vec` ends at the 1x1 level.
pub fn build_mips_rgba(base: Vec<u8>) -> Vec<Vec<u8>> {
    let mut mips = vec![base];
    let mut size = TILE_SIZE;
    while mips.len() < MIP_LEVELS && size > 1 {
        let next = box_downsample_rgba(mips.last().unwrap(), size, size / 2);
        mips.push(next);
        size /= 2;
    }
    mips
}

/// Build the box-filter mip chain for a single-channel base tile, where `bpp`
/// is bytes per sample, 1 for R8Unorm and 2 for R16Unorm little-endian.
pub fn build_mips_gray(base: Vec<u8>, bpp: usize) -> Vec<Vec<u8>> {
    let mut mips = vec![base];
    let mut size = TILE_SIZE;
    while mips.len() < MIP_LEVELS && size > 1 {
        let next = box_downsample_gray(mips.last().unwrap(), size, size / 2, bpp);
        mips.push(next);
        size /= 2;
    }
    mips
}

fn box_downsample_rgba(src: &[u8], src_size: u32, dst_size: u32) -> Vec<u8> {
    debug_assert_eq!(src_size, dst_size * 2);
    let mut out = vec![0u8; (dst_size * dst_size * 4) as usize];
    for y in 0..dst_size {
        for x in 0..dst_size {
            let mut sum = [0u32; 4];
            for dy in 0..2u32 {
                for dx in 0..2u32 {
                    let so = (((y * 2 + dy) * src_size + (x * 2 + dx)) * 4) as usize;
                    sum[0] += src[so] as u32;
                    sum[1] += src[so + 1] as u32;
                    sum[2] += src[so + 2] as u32;
                    sum[3] += src[so + 3] as u32;
                }
            }
            let dout = ((y * dst_size + x) * 4) as usize;
            out[dout] = (sum[0] / 4) as u8;
            out[dout + 1] = (sum[1] / 4) as u8;
            out[dout + 2] = (sum[2] / 4) as u8;
            out[dout + 3] = (sum[3] / 4) as u8;
        }
    }
    out
}

fn box_downsample_gray(src: &[u8], src_size: u32, dst_size: u32, bpp: usize) -> Vec<u8> {
    debug_assert_eq!(src_size, dst_size * 2);
    let mut out = vec![0u8; (dst_size * dst_size) as usize * bpp];
    for y in 0..dst_size {
        for x in 0..dst_size {
            let mut sum = 0u32;
            for dy in 0..2u32 {
                for dx in 0..2u32 {
                    let idx = ((y * 2 + dy) * src_size + (x * 2 + dx)) as usize * bpp;
                    let v = if bpp == 2 {
                        u16::from_le_bytes([src[idx], src[idx + 1]]) as u32
                    } else {
                        src[idx] as u32
                    };
                    sum += v;
                }
            }
            let avg = sum / 4;
            let dout = (y * dst_size + x) as usize * bpp;
            if bpp == 2 {
                let v = avg as u16;
                out[dout] = (v & 0xff) as u8;
                out[dout + 1] = (v >> 8) as u8;
            } else {
                out[dout] = avg as u8;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: TileKey = TileKey { level: 0, tile_x: 12, tile_y: 39, t: 0, z: 0 };

    #[test]
    fn a_failed_tile_waits_a_doubling_backoff_then_is_given_up_on() {
        let mut failed = FailedTiles::default();
        let t0 = Instant::now();
        let mut now = t0;
        for (attempt, wait) in [(1, 1), (2, 2), (3, 4)] {
            assert!(failed.record(KEY, now), "attempt {attempt} is asked for again");
            assert!(failed.waiting(KEY, now + Duration::from_millis(wait * 1000 - 1)), "attempt {attempt}");
            now += Duration::from_secs(wait);
            assert!(!failed.waiting(KEY, now), "attempt {attempt} has waited");
        }
        assert!(!failed.record(KEY, now), "the fourth failure gives up");
    }

    #[test]
    fn a_tile_that_decodes_forgets_its_failures() {
        let mut failed = FailedTiles::default();
        let now = Instant::now();
        for _ in 0..3 {
            failed.record(KEY, now);
        }
        failed.clear(KEY);
        assert!(failed.is_empty());
        assert!(failed.record(KEY, now), "counting starts again");
    }
}
