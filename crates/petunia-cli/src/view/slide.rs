// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! `ViewSlide`, which pins a [`petunia::Scan`] to its default image and
//! exposes the metadata the viewer needs, being the pyramid levels, the Z/C/T
//! axes, the photometric interpretation, and per-channel display metadata for
//! fluorescence.
//!
//! It holds an [`petunia::Image`], which is `Clone + Send + Sync + 'static`, so
//! the decode workers share it directly rather than re-resolving a slide and an
//! index on every access.

use std::sync::Arc;

use petunia::{
    Axes, ChannelDesc, Image, LevelInfo, Photometric, Plane, Region, SampleType,
    Scan, Selection,
};

use crate::input::looks_like_url;

/// A single opened slide, pinned to its default (main pyramid) image.
pub struct ViewSlide {
    scan: Scan,
    image: Image,
    /// The name the slide was opened under, a local path or a URL.
    ///
    /// Kept as the caller's string rather than a `PathBuf`, because a URL put
    /// through `PathBuf` collapses `https://host/a.svs` into a relative path
    /// called `https:`, which is the trap `looks_like_url` exists to prevent
    /// everywhere else.
    source: String,
    /// True when `source` is a URL, so the label and the decode-thread count
    /// can both take the remote branch without re-parsing it.
    remote: bool,
    /// Per-channel display metadata, resolved once at open (the reader's
    /// own `channels()` when present, else a synthesised default).
    channels: Vec<ChannelDesc>,
}

/// The name a slide is shown by, which is the last part of its path or URL.
///
/// A URL's scheme is no part of it, so `https://host` is shown as the host.
/// `drives` says that a `\` separates the folders of a path as a `/` does, as
/// on Windows.
pub(crate) fn short_name(input: &str, drives: bool) -> &str {
    let url = looks_like_url(input);
    let separates = |c: char| c == '/' || (drives && !url && c == '\\');
    let path = input.trim_end_matches(separates);
    let path = if url { path.split_once("://").map_or(path, |(_, rest)| rest) } else { path };
    path.rsplit(separates).next().filter(|name| !name.is_empty()).unwrap_or(input)
}

impl ViewSlide {
    /// Open a local path or a URL and wrap its default image.
    pub fn open(input: &str) -> Result<Arc<Self>, Box<dyn std::error::Error>> {
        let remote = looks_like_url(input);
        let scan = crate::input::open_input_scan(input)?;
        let image = scan
            .default_image()
            .ok_or("slide has no default image")?
            .clone();
        let channels = resolve_channels(&image);
        let slide = Arc::new(Self {
            scan,
            image,
            source: input.to_string(),
            remote,
            channels,
        });
        slide.preload_overviews();
        Ok(slide)
    }

    /// Short display label, being the file name or a URL's last path segment.
    pub fn label(&self) -> String {
        short_name(&self.source, cfg!(windows)).to_string()
    }

    /// Whether this slide was opened from a URL.
    ///
    /// The viewer uses it to size the decode pool. Those threads are CPU-bound
    /// locally but I/O-bound remotely, where the useful number is set by the
    /// bandwidth-delay product rather than by the core count.
    pub fn is_remote(&self) -> bool {
        self.remote
    }

    /// Drop what reading the slide has built up, such as decoded frames or a
    /// tile index, keeping it open.
    pub fn release(&self) {
        self.scan.release();
    }

    /// The image handle.
    ///
    /// `Clone`, and cheap to clone.
    pub fn image(&self) -> &Image {
        &self.image
    }

    pub fn level_count(&self) -> usize {
        self.image.level_count()
    }

    pub fn level_info(&self, idx: usize) -> Option<&LevelInfo> {
        self.image.level_info(idx)
    }

    pub fn level_dimensions(&self, idx: usize) -> Option<(u32, u32)> {
        self.image.level_dimensions(idx)
    }

    /// A slide-space request for a rectangle in `level`'s own pixel grid. The
    /// viewer addresses the level it is drawing, and `Region` is slide-space.
    pub fn region(&self, level: usize, x: (u32, u32), y: (u32, u32)) -> Region {
        let (sx, sy, sx1, sy1) = self.slide_bounds(level, x, y);
        Region::bbox(sx, sy, sx1 - sx, sy1 - sy).level(level)
    }

    /// The slide-space bounds `(x0, y0, x1, y1)` of a rectangle in `level`'s
    /// own pixel grid, which is the same crossing [`ViewSlide::region`] reads
    /// through, so a tile is drawn over exactly the slide pixels it was decoded
    /// from.
    ///
    /// This, and not `LevelInfo::downsample`, is the viewer's notion of where
    /// a level's pixels sit. `Image::slide_rect` maps by the ratio of the
    /// level's dimensions to the base's, and the read path maps back the same
    /// way; a placement computed from the float downsample would agree only as
    /// long as the reader's two numbers agree with each other. Deriving both
    /// from one function removes that as a thing that can go wrong.
    pub fn slide_bounds(&self, level: usize, x: (u32, u32), y: (u32, u32)) -> (u32, u32, u32, u32) {
        let rect = petunia::LevelRect::new(x.0, y.0, x.1, y.1);
        let slide = self.image.slide_rect(level, rect).expect("level index checked by the caller");
        (slide.x0, slide.y0, slide.x1, slide.y1)
    }

    /// A slide-space point in `level`'s own (fractional) pixel grid.
    ///
    /// The forward direction of [`ViewSlide::slide_bounds`], for the
    /// visible-range and ordering arithmetic that wants a float rather than a
    /// pixel.
    pub fn to_level(&self, level: usize, slide: (f64, f64)) -> (f64, f64) {
        let (bw, bh) = self.base_dimensions();
        let (lw, lh) = self.level_dimensions(level).unwrap_or((0, 0));
        let sx = if bw == 0 { 1.0 } else { lw as f64 / bw as f64 };
        let sy = if bh == 0 { 1.0 } else { lh as f64 / bh as f64 };
        (slide.0 * sx, slide.1 * sy)
    }

    /// `level`'s scale relative to the base, from its dimensions, which is the
    /// number the placement arithmetic uses, so level selection agrees with it
    /// rather than with the reader's separately reported downsample.
    fn level_scale(&self, level: usize) -> Option<f64> {
        let (bw, _) = self.base_dimensions();
        let (lw, _) = self.level_dimensions(level)?;
        Some(bw as f64 / lw.max(1) as f64)
    }

    /// `(width, height)` at level 0.
    pub fn base_dimensions(&self) -> (u32, u32) {
        self.image.dimensions()
    }

    pub fn axes(&self) -> Axes {
        self.image.axes()
    }

    pub fn photometric(&self) -> Photometric {
        self.image.desc().photometric
    }

    pub fn sample_type(&self) -> SampleType {
        self.image.sample_type()
    }

    /// Total channel count, which the uniform-axes model calls `axes.c.size`.
    pub fn channel_count(&self) -> u32 {
        self.axes().c.size.max(1)
    }

    pub fn channels(&self) -> &[ChannelDesc] {
        &self.channels
    }

    pub fn default_plane(&self) -> Plane {
        self.image.default_plane()
    }

    /// Microns per pixel at level 0 (real physical scale), if the reader
    /// carries it.
    pub fn mpp(&self) -> Option<f64> {
        self.scan.metadata().mpp()
    }

    /// Nominal objective power (e.g. 20, 40), if known.
    pub fn objective_power(&self) -> Option<f64> {
        self.scan.metadata().objective_power()
    }

    /// Coarsest level whose scale is `<= target` (or base).
    pub fn best_level_for_downsample(&self, target: f64) -> usize {
        (0..self.image.level_count())
            .rev()
            .find(|&i| self.level_scale(i).is_some_and(|d| d <= target))
            .unwrap_or(0)
    }
}

/// How many of the coarsest pyramid levels to pull into the source's readahead
/// at open.
///
/// Three overview levels of a typical slide are well under a megabyte, and they
/// are what the renderer draws underneath everything while finer tiles are
/// still arriving.
const PRELOADED_OVERVIEW_LEVELS: usize = 3;

/// Cap on how many tiles one overview level may hint.
///
/// A pathological pyramid (a strip-per-row TIFF, say) can have thousands of
/// "tiles" at its coarsest level, and hinting all of them would be a fetch
/// storm rather than a warm-up.
const MAX_PRELOAD_TILES: u64 = 256;

impl ViewSlide {
    /// Put the coarsest levels' bytes in flight at open.
    ///
    /// `plan_tiles` already draws coarsest-first, so this needs no render
    /// change and buys what is most obvious over a slow link. Panning never
    /// shows blank, because the fallback layer is already resident before the
    /// first frame.
    ///
    /// Advisory in both directions - `prefetch_tiles` defaults to a no-op, and
    /// a local mmap-backed level correctly ignores it, so a local viewer pays
    /// one virtual call per level here and nothing else.
    fn preload_overviews(&self) {
        if !self.remote {
            return;
        }
        let n = self.level_count();
        if n == 0 {
            return;
        }
        let plane = self.default_plane();
        let c = (0, self.channel_count());
        let first = n.saturating_sub(PRELOADED_OVERVIEW_LEVELS);
        // Coarsest first: it is the layer drawn underneath everything else, so
        // it is the one worth having soonest.
        for idx in (first..n).rev() {
            let Some(info) = self.level_info(idx) else {
                continue;
            };
            if info.tile_count() > MAX_PRELOAD_TILES {
                continue;
            }
            let (cols, rows) = info.tile_grid();
            let tiles: Vec<(u32, u32)> = (0..rows)
                .flat_map(|row| (0..cols).map(move |col| (col, row)))
                .collect();
            self.image.prefetch(idx, &tiles, Selection::new(plane, c));
        }
    }
}

/// Resolve per-channel display metadata.
///
/// The reader's own `channels()` wins where it exists. Where it does not, one
/// is synthesised, so grayscale and RGB get the obvious tints and fluorescence
/// gets a rotating palette. Every synthesised entry is active by default.
fn resolve_channels(image: &Image) -> Vec<ChannelDesc> {
    let from_reader = image.channel_info();
    if !from_reader.is_empty() {
        return from_reader.to_vec();
    }
    let n = image.axes().c.size.max(1);
    let photometric = image.desc().photometric;
    (0..n)
        .map(|c| ChannelDesc {
            label: None,
            color: Some(default_channel_color(c, n, photometric)),
            window: None,
            active: true,
        })
        .collect()
}

/// Default display tint for channel `c` of `n`.
///
/// Color photometrics map the first three channels to R/G/B; fluorescence
/// cycles a palette of distinguishable hues.
fn default_channel_color(c: u32, _n: u32, photometric: Photometric) -> [u8; 3] {
    if photometric.is_color() {
        return match c {
            0 => [255, 0, 0],
            1 => [0, 255, 0],
            2 => [0, 0, 255],
            _ => [255, 255, 255],
        };
    }
    // Fluorescence and multichannel palette, in the conventional order.
    const PALETTE: [[u8; 3]; 7] = [
        [0, 255, 0],     // green
        [255, 0, 255],   // magenta
        [0, 255, 255],   // cyan
        [255, 255, 0],   // yellow
        [255, 0, 0],     // red
        [0, 128, 255],   // blue
        [255, 255, 255], // gray
    ];
    PALETTE[(c as usize) % PALETTE.len()]
}

#[cfg(test)]
mod name_tests {
    use super::short_name;

    #[test]
    fn a_slide_is_shown_by_the_last_part_of_its_name() {
        for (input, unix, windows) in [
            ("/slides/a.svs", "a.svs", "a.svs"),
            ("a.svs", "a.svs", "a.svs"),
            ("/slides/a.ome.zarr/", "a.ome.zarr", "a.ome.zarr"),
            ("C:/slides/a.svs", "a.svs", "a.svs"),
            (r"C:\slides\a.svs", r"C:\slides\a.svs", "a.svs"),
            (r"\\host\share\a.ome.zarr\", r"\\host\share\a.ome.zarr\", "a.ome.zarr"),
            (r"slides\more/a.svs", "a.svs", "a.svs"),
            ("https://example.org/slides/a.svs", "a.svs", "a.svs"),
            ("https://example.org", "example.org", "example.org"),
            (r"https://example.org/a\b.svs", r"a\b.svs", r"a\b.svs"),
            ("/", "/", "/"),
        ] {
            assert_eq!(short_name(input, false), unix, "{input}");
            assert_eq!(short_name(input, true), windows, "{input} on Windows");
        }
    }
}
