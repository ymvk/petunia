// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! [`petunia_core::LevelBackend`] impl for one SCN pyramid level.
//!
//! A brightfield series has one IFD per level, so a level holds one
//! [`TileReader`] and `decode` walks the intersecting tiles the same way the
//! SVS reader does.
//!
//! A fluorescence series has N IFDs per level, one per channel, so a level
//! holds N [`TileReader`]s and decodes per-channel tiles in sequence. Each
//! channel is stitched into its own slab of a planar output, which `decode`
//! converts once to the layout the request asked for.

use std::sync::Arc;

use petunia_core::schedule::{self, copy_rect, Canvas, Job};
use petunia_core::{Array, Axes, AxisExtent, ChannelStorage, LevelInfo, LevelRect, Photometric, Result as CoreResult};

use crate::error::{Error, Result};
use crate::series::{Series, SeriesLevel};
use crate::tiff::{Ifd, TiffReader};
use crate::tile::TileReader;


/// One pyramid level of one main-image series.
pub struct ScnLevel {
    info: LevelInfo,
    /// Tile readers for this level, focal-plane major, indexed
    /// `tiles[z * planes.readers() + c]`.
    tiles: Vec<Arc<TileReader>>,
    planes: Planes,
}

/// How a level's tile readers divide a focal plane's channels.
enum Planes {
    /// One reader a focal plane, of chunky three-sample tiles (brightfield).
    Chunky,
    /// A reader for each channel of a focal plane, each of one-sample tiles
    /// (fluorescence, and a grayscale brightfield as its one channel).
    PerChannel { channels: usize },
}

impl Planes {
    /// The tile readers of one focal plane.
    fn readers(&self) -> usize {
        match self {
            Planes::Chunky => 1,
            Planes::PerChannel { channels } => *channels,
        }
    }
}

impl ScnLevel {
    /// Build a level from one resolution's worth of IFDs.
    ///
    /// The parent `series` gives the caller-facing channel count, the layout
    /// (chunky or per-channel IFDs) and the focal planes.
    pub fn build(reader: &TiffReader, ifds: &[Ifd], level: &SeriesLevel, series: &Series, downsample: f64) -> Result<Self> {
        let (series_n_channels, chunky_rgb, focal_planes) = (series.n_channels, series.chunky_rgb, series.focal_planes);
        if level.ifds.is_empty() {
            return Err(Error::InvalidFormat(
                "SCN level: no IFDs assigned to this resolution".into(),
            ));
        }
        let mut tiles = Vec::with_capacity(level.ifds.len());
        for &ifd_idx in &level.ifds {
            let ifd = ifds.get(ifd_idx as usize).ok_or_else(|| {
                Error::InvalidFormat(format!(
                    "SCN level: IFD index {ifd_idx} out of range ({} IFDs total)",
                    ifds.len()
                ))
            })?;
            tiles.push(Arc::new(TileReader::from_ifd(reader, ifd)?));
        }
        let focal_planes = focal_planes.max(1) as usize;
        let tiles_per_plane = tiles.len() / focal_planes.max(1);
        if tiles_per_plane * focal_planes != tiles.len() {
            return Err(Error::InvalidFormat(format!(
                "SCN level: {} IFDs do not divide into {focal_planes} focal \
                 plane(s)",
                tiles.len()
            )));
        }
        if chunky_rgb {
            if tiles_per_plane != 1 {
                return Err(Error::InvalidFormat(format!(
                    "SCN brightfield level: chunky_rgb = true but {tiles_per_plane} \
                     IFDs per focal plane (expected 1)"
                )));
            }
            if tiles[0].samples_per_pixel as u32 != series_n_channels {
                return Err(Error::InvalidFormat(format!(
                    "SCN brightfield level: SamplesPerPixel = {}, series \
                     n_channels = {series_n_channels}",
                    tiles[0].samples_per_pixel
                )));
            }
            // The tile decoder produces Luma or RGB, never four samples, while
            // every buffer here is sized from `samples_per_pixel`. A 4-sample
            // chunky IFD would therefore stride past the decoded tile. No SCN
            // fixture uses one, and a 4-sample TIFF-JPEG would be CMYK rather
            // than RGBA, so refuse it instead of guessing a colour model.
            if tiles[0].samples_per_pixel > 3 {
                return Err(Error::UnsupportedFormat(format!(
                    "SCN brightfield level: SamplesPerPixel = {} (only 1 or 3 \
                     are supported)",
                    tiles[0].samples_per_pixel
                )));
            }
        } else {
            if tiles_per_plane as u32 != series_n_channels {
                return Err(Error::InvalidFormat(format!(
                    "SCN per-channel level: {tiles_per_plane} channel-IFDs per \
                     focal plane, series advertises n_channels = \
                     {series_n_channels}"
                )));
            }
            for (i, t) in tiles.iter().enumerate() {
                if t.samples_per_pixel != 1 {
                    return Err(Error::UnsupportedFormat(format!(
                        "SCN per-channel level: channel {i} \
                         samples_per_pixel = {}, only 1 supported",
                        t.samples_per_pixel
                    )));
                }
            }
        }
        // Sanity-check that every channel agrees on tile geometry
        // (TileWidth / TileLength). All known SCN fixtures use 512.
        let head = &tiles[0];
        for t in tiles.iter().skip(1) {
            if t.tile_width != head.tile_width
                || t.tile_height != head.tile_height
                || t.image_width != head.image_width
                || t.image_height != head.image_height
            {
                return Err(Error::InvalidFormat(
                    "SCN level: per-channel IFDs disagree on tile / image \
                     geometry"
                        .into(),
                ));
            }
            // The channels are stitched by the first one's sample width.
            if t.sample_type != head.sample_type || t.samples_per_pixel != head.samples_per_pixel {
                return Err(Error::InvalidFormat(
                    "SCN level: per-channel IFDs disagree on the samples of a pixel".into(),
                ));
            }
        }

        // `axes.c.size` is the total channel count under both layouts:
        //
        // - Brightfield (chunky RGB / RGBA in a single IFD): the samples are
        //   interleaved channels. `channel_storage = Interleaved`,
        //   `photometric = Rgb`/`Rgba`, `axes.c = Full(N)`.
        // - Fluorescence (one monochrome IFD per channel): each channel is its
        //   own array. `channel_storage = Planar`, `photometric = Multichannel`,
        //   `axes.c = Full(N)`.
        let c_axis = if series_n_channels > 1 {
            AxisExtent::full(series_n_channels)
        } else {
            AxisExtent::ABSENT
        };
        let z_axis = if focal_planes > 1 {
            AxisExtent::full(focal_planes as u32)
        } else {
            AxisExtent::ABSENT
        };
        let axes = Axes {
            c: c_axis,
            z: z_axis,
            ..Axes::default()
        };
        let (channel_storage, photometric) = if chunky_rgb {
            (ChannelStorage::Interleaved, Photometric::from_samples(series_n_channels))
        } else if series_n_channels > 1 {
            (ChannelStorage::Planar, Photometric::Multichannel)
        } else {
            (ChannelStorage::Planar, Photometric::Grayscale)
        };
        let info = LevelInfo {
            width: head.image_width,
            height: head.image_height,
            tile_width: head.tile_width,
            tile_height: head.tile_height,
            downsample,
            // From the base IFD's BitsPerSample. Brightfield SCN is 8-bit;
            // Leica fluorescence is usually 16-bit.
            sample_type: head.sample_type,
            channel_storage,
            photometric,
            axes,
        };

        let planes = if chunky_rgb { Planes::Chunky } else { Planes::PerChannel { channels: tiles_per_plane } };
        Ok(Self { info, tiles, planes })
    }

    /// Tile reader for one `(focal plane, channel)`.
    ///
    /// Callers have already range-checked both against the level's axes.
    fn tile_reader(&self, z: u32, c: u32) -> Result<&Arc<TileReader>> {
        let at = z as usize * self.planes.readers() + c as usize;
        self.tiles.get(at).ok_or_else(|| {
            Error::InvalidFormat(format!(
                "SCN level: no tile stream for focal plane {z} channel {c}"
            ))
        })
    }

    /// Decode a region from one `TileReader` that yields `samples`-sample
    /// tiles, producing an HWC `Array` with `samples` channels.
    ///
    /// Used for both the chunky brightfield IFD (`samples` = 3/4) and a single
    /// fluorescence channel IFD (`samples` = 1).
    fn stitch_region(
        &self,
        tr: &TileReader,
        samples: usize,
        y0: u32,
        y1: u32,
        x0: u32,
        x1: u32,
    ) -> Result<Array> {
        self.info.check_region((y0, y1), (x0, x1))?;
        let out_w = x1 - x0;
        let out_h = y1 - y0;
        let sample_type = tr.sample_type;
        if out_w == 0 || out_h == 0 {
            return Ok(Array::new(
                [1, 1, out_h, out_w, samples as u32],
                ChannelStorage::Interleaved,
                sample_type,
            ));
        }
        // Bytes per pixel, not samples per pixel: the copies are byte-wise, so
        // a 16-bit fluorescence channel needs the width folded in here or every
        // row is half-copied.
        let bpp = samples * sample_type.bytes();
        let jobs = plane_jobs(tr, LevelRect::new(x0, y0, x1, y1), 0);
        let mut out = petunia_core::array::zeroed_for(out_w as usize * out_h as usize * bpp, jobs.len());
        stitch(Canvas::new(&mut out, out_w, out_h, bpp)?, &jobs, bpp)?;
        Array::from_raw(
            out,
            [1, 1, out_h, out_w, samples as u32],
            ChannelStorage::Interleaved,
            sample_type,
        )
    }
}

/// Core validates the `Selection` against `LevelInfo::axes` above the trait,
/// so this implementation repeats no axis checks.
impl petunia_core::LevelBackend for ScnLevel {
    fn info(&self) -> &petunia_core::LevelInfo {
        self.level_info()
    }

    fn prefetch(&self, tiles: &[(u32, u32)], sel: petunia_core::Selection) {
        // A chunky plane is one reader, and a per-channel one a reader for
        // each channel asked for.
        let channels = match self.planes {
            Planes::Chunky => 0..1,
            Planes::PerChannel { .. } => sel.c.0..sel.c.1,
        };
        for c in channels {
            if let Ok(reader) = self.tile_reader(sel.plane.z, c) {
                reader.prefetch_tiles(tiles);
            }
        }
    }

    fn decode(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
    ) -> petunia_core::Result<petunia_core::Array> {
        let (plane, c) = (sel.plane, sel.c);
        let (y, x) = ((rect.y0, rect.y1), (rect.x0, rect.x1));
        let (tw, th) = (self.info.tile_width, self.info.tile_height);
        let width = x.1 - x.0;
        let height = y.1 - y.0;
        let tile_aligned = tw > 0
            && th > 0
            && x.0.is_multiple_of(tw)
            && y.0.is_multiple_of(th)
            && width <= tw
            && height <= th;

        if matches!(self.planes, Planes::Chunky) {
            let tr = self.tile_reader(plane.z, 0)?;
            let samples = tr.samples_per_pixel as usize;
            if tile_aligned {
                let dec = tr.decode_tile(x.0 / tw, y.0 / th)?;
                let tile = Array::from_raw(
                    dec.data,
                    [1, 1, tr.tile_height, tr.tile_width, samples as u32],
                    ChannelStorage::Interleaved,
                    dec.sample_type,
                )?;
                let tile = if tile.width() == width && tile.height() == height {
                    tile
                } else {
                    tile.crop(0, 0, width, height)?
                };
                return Ok(tile.select_channels(c.0, c.1)?.to_layout(layout));
            }
            let img = self.stitch_region(tr, samples, y.0, y.1, x.0, x.1)?;
            Ok(img.select_channels(c.0, c.1)?.to_layout(layout))
        } else if c.1 - c.0 == 1 {
            // Single fluorescence channel: one IFD, and with C == 1 the two
            // layouts coincide, so `to_layout` never copies.
            let tr = self.tile_reader(plane.z, c.0)?;
            if tile_aligned {
                let dec = tr.decode_tile(x.0 / tw, y.0 / th)?;
                let tile = Array::from_raw(
                    dec.data,
                    [1, 1, tr.tile_height, tr.tile_width, 1],
                    ChannelStorage::Interleaved,
                    dec.sample_type,
                )?;
                if tile.width() == width && tile.height() == height {
                    return Ok(tile.to_layout(layout));
                }
                return Ok(tile.crop(0, 0, width, height)?.to_layout(layout));
            }
            Ok(self.stitch_region(tr, 1, y.0, y.1, x.0, x.1)?.to_layout(layout))
        } else {
            // Multi-channel fluorescence: the gather is planar, so convert
            // once to what was asked for rather than to interleaved and back.
            Ok(self
                .read(c, (plane.z, plane.z + 1), y, x)?
                .to_layout(layout))
        }
    }

    fn decode_into(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
        out: &mut [u8],
    ) -> petunia_core::Result<()> {
        let (plane, c) = (sel.plane, sel.c);
        self.info.check_region((rect.y0, rect.y1), (rect.x0, rect.x1))?;
        let (w, h) = (rect.width(), rect.height());
        if matches!(self.planes, Planes::Chunky) {
            // Every sample of the chunky IFD, side by side, is what the
            // stitch lays down.
            let tr = self.tile_reader(plane.z, 0)?;
            let samples = tr.samples_per_pixel as u32;
            if c == (0, samples) && (layout == ChannelStorage::Interleaved || samples == 1) {
                let bpp = samples as usize * tr.sample_type.bytes();
                stitch(Canvas::new(out, w, h, bpp)?, &plane_jobs(tr, rect, 0), bpp)?;
                return Ok(());
            }
        } else if c.1 - c.0 == 1 || layout == ChannelStorage::Planar {
            // Fluorescence channels, one IFD each, stacked as planes. With one
            // channel the two layouts coincide.
            let n_c = c.1 - c.0;
            let rows = n_c.checked_mul(h).ok_or_else(|| petunia_core::Error::InvalidOperation {
                operation: "read",
                reason: format!("{n_c} planes of {h} rows overflow u32"),
            })?;
            let mut jobs = Vec::new();
            for (ci, ch) in (c.0..c.1).enumerate() {
                jobs.extend(plane_jobs(self.tile_reader(plane.z, ch)?, rect, ci as u32 * h));
            }
            let bpp = self.info.sample_type.bytes();
            stitch(Canvas::new(out, w, rows, bpp)?, &jobs, bpp)?;
            return Ok(());
        }
        petunia_core::backend::fill_from(out, self.decode(rect, sel, layout)?.as_slice())
    }
}

impl ScnLevel {
    pub(crate) fn level_info(&self) -> &LevelInfo {
        &self.info
    }

    /// The planar gather across channels and focal planes.
    ///
    /// There is no `t` argument, because SCN declares the T axis absent. The
    /// only selection core can hand down pins it, so the result is always
    /// `[1, n_z, h, w, n_c]`.
    pub(crate) fn read(
        &self,
        c: (u32, u32),
        z: (u32, u32),
        y: (u32, u32),
        x: (u32, u32),
    ) -> CoreResult<Array> {
        // Bound the region before sizing the output. `stitch_region` checks
        // it too, but only once a buffer for the whole request exists, and an
        // out-of-bounds request can name a region far larger than the level -
        // which should come back as an error, not as an allocation failure.
        self.info.check_region(y, x)?;
        let out_w = x.1 - x.0;
        let out_h = y.1 - y.0;
        let sample_type = self.info.sample_type;
        let plane_bytes = out_w as usize * out_h as usize * sample_type.bytes();
        let n_c = (c.1 - c.0) as usize;
        let n_z = (z.1 - z.0) as usize;
        if matches!(self.planes, Planes::Chunky) && n_z == 1 {
            // Single focal plane: avoid allocating an extra full-region buffer
            // and copying the planar result into it.
            let tr = self.tile_reader(z.0, 0)?;
            let samples = tr.samples_per_pixel as usize;
            let img = self.stitch_region(tr, samples, y.0, y.1, x.0, x.1)?;
            return Ok(img.select_channels(c.0, c.1)?.to_layout(ChannelStorage::Planar));
        }
        // A planar `Array` is `[T][C][Z][Y][X]` in memory, so slab (ci, zi)
        // sits at `(ci * n_z + zi) * plane_bytes`.
        let mut data = petunia_core::array::zeroed_for(n_c * n_z * plane_bytes, self.info.tiles_under(LevelRect::new(x.0, y.0, x.1, y.1)).saturating_mul(n_c * n_z));
        if matches!(self.planes, Planes::Chunky) {
            let bps = sample_type.bytes();
            let pixels = out_w as usize * out_h as usize;
            for (zi, zz) in (z.0..z.1).enumerate() {
                // One chunky IFD per focal plane: decode its region once, then
                // scatter the requested channels straight into their planar slabs.
                let tr = self.tile_reader(zz, 0)?;
                let samples = tr.samples_per_pixel as usize;
                let img = self.stitch_region(tr, samples, y.0, y.1, x.0, x.1)?;
                let src = img.as_slice();
                let px_bytes = samples * bps;
                let c0 = c.0 as usize;
                for ci in 0..n_c {
                    let dst_slab = &mut data[(ci * n_z + zi) * plane_bytes..(ci * n_z + zi + 1) * plane_bytes];
                    let ch_off = (c0 + ci) * bps;
                    if bps == 1 {
                        for (px, dst) in dst_slab.iter_mut().enumerate().take(pixels) {
                            *dst = src[px * px_bytes + ch_off];
                        }
                    } else {
                        for (px, dst) in dst_slab.chunks_exact_mut(bps).enumerate().take(pixels) {
                            let s = px * px_bytes + ch_off;
                            dst.copy_from_slice(&src[s..s + bps]);
                        }
                    }
                }
            }
        } else {
            // Fluorescence: each channel of each plane is its own IFD. The
            // planes stack as rows of one canvas, so every plane's tiles share
            // one run.
            let rows = u32::try_from(n_c * n_z).ok().and_then(|p| p.checked_mul(out_h));
            let rows = rows.ok_or_else(|| petunia_core::Error::InvalidOperation {
                operation: "read",
                reason: format!("{n_c} x {n_z} planes of {out_h} rows overflow u32"),
            })?;
            let rect = LevelRect::new(x.0, y.0, x.1, y.1);
            let mut jobs = Vec::new();
            for (ci, ch) in (c.0..c.1).enumerate() {
                for (zi, zz) in (z.0..z.1).enumerate() {
                    let top = (ci * n_z + zi) as u32 * out_h;
                    jobs.extend(plane_jobs(self.tile_reader(zz, ch)?, rect, top));
                }
            }
            let bpp = sample_type.bytes();
            stitch(Canvas::new(&mut data, out_w, rows, bpp)?, &jobs, bpp)?;
        }
        Array::from_raw(
            data,
            [1, n_z as u32, out_h, out_w, n_c as u32],
            ChannelStorage::Planar,
            sample_type,
        )
    }

}

/// One job per tile of `tr` that `rect` covers, pasting into a canvas whose
/// rows for this plane start at `top`.
fn plane_jobs(tr: &TileReader, rect: LevelRect, top: u32) -> Vec<Job<(&TileReader, u32, u32)>> {
    schedule::grid_jobs(rect, (tr.tile_width, tr.tile_height))
        .map(|job| job.map(|(tx, ty)| (tr, tx, ty)).lowered(top))
        .collect()
}

/// Decode the tiles `jobs` name and paste each into `canvas`. The tiles fill
/// disjoint cells, so they decode concurrently and paste as they finish.
fn stitch(canvas: Canvas, jobs: &[Job<(&TileReader, u32, u32)>], bpp: usize) -> Result<()> {
    schedule::run_into(canvas, jobs, |job, dst| {
        let (tr, col, row) = job.unit;
        if let Some(filled) = tr.fill_tile(col, row, job.src, bpp, dst) {
            return filled;
        }
        let tile = tr.decode_tile(col, row)?;
        // A tile that decodes smaller than its cell fills only the pixels it
        // has.
        let s = job.src;
        let src = LevelRect::new(s.x0, s.y0, s.x1.min(tile.width), s.y1.min(tile.height));
        copy_rect(&tile.data, tile.width as usize * bpp, src, bpp, dst);
        Ok(())
    })
}
