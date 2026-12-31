// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! [`petunia_core::LevelBackend`] impl for one SCN pyramid level.
//!
//! A brightfield series has one IFD per level, of chunky RGB tiles. A
//! fluorescence series has N IFDs per level, one per channel. Either way a
//! level holds one decoder per IFD, and a read gathers the channels it asks
//! for from the IFDs of its focal plane ([`petunia_tiff::read_pages`]).

use petunia_core::{Array, Axes, AxisExtent, ChannelStorage, LevelBackend, LevelInfo, LevelRect, Photometric, Selection};
use petunia_tiff::InnerLevel;

use crate::error::{Error, Result};
use crate::series::{Series, SeriesLevel};
use crate::tiff::{Ifd, TiffReader};
use crate::tile::decoder;

/// One pyramid level of one main-image series.
pub struct ScnLevel {
    info: LevelInfo,
    /// The decoder of each IFD, focal-plane major.
    pages: Vec<InnerLevel>,
    /// The IFDs of one focal plane, one of chunky RGB (brightfield) or one for
    /// each channel (fluorescence, and a grayscale brightfield as its one
    /// channel).
    per_plane: usize,
}

impl ScnLevel {
    /// Build a level from one resolution's worth of IFDs.
    ///
    /// The parent `series` gives the caller-facing channel count, the layout
    /// (chunky or per-channel IFDs) and the focal planes.
    pub fn build(reader: &TiffReader, ifds: &[Ifd], level: &SeriesLevel, series: &Series, downsample: f64) -> Result<Self> {
        let mut pages = Vec::with_capacity(level.ifds.len());
        for &ifd_idx in &level.ifds {
            let ifd = ifds.get(ifd_idx as usize).ok_or_else(|| {
                Error::InvalidFormat(format!(
                    "SCN level: IFD index {ifd_idx} out of range ({} IFDs total)",
                    ifds.len()
                ))
            })?;
            pages.push(decoder(reader, ifd)?);
        }
        let Some(head) = pages.first().map(|page| page.info.clone()) else {
            return Err(Error::InvalidFormat(
                "SCN level: no IFDs assigned to this resolution".into(),
            ));
        };
        let focal_planes = series.focal_planes.max(1);
        let per_plane = pages.len() / focal_planes as usize;
        if per_plane * focal_planes as usize != pages.len() {
            return Err(Error::InvalidFormat(format!(
                "SCN level: {} IFDs do not divide into {focal_planes} focal \
                 plane(s)",
                pages.len()
            )));
        }
        let (ifds_wanted, samples_wanted) = if series.chunky_rgb { (1, series.n_channels) } else { (series.n_channels, 1) };
        if (per_plane as u32, head.axes.c.size) != (ifds_wanted, samples_wanted) {
            return Err(Error::InvalidFormat(format!(
                "SCN level: {per_plane} IFDs of {} samples per focal plane, and \
                 the series says {ifds_wanted} of {samples_wanted}",
                head.axes.c.size
            )));
        }
        // The IFDs are stitched by the first one's tiles and samples. All known
        // SCN fixtures use 512.
        let shape = |i: &LevelInfo| (i.width, i.height, i.tile_width, i.tile_height, i.sample_type, i.axes.c.size);
        if pages.iter().any(|page| shape(&page.info) != shape(&head)) {
            return Err(Error::InvalidFormat(
                "SCN level: the IFDs disagree on tile / image geometry or on the \
                 samples of a pixel"
                    .into(),
            ));
        }

        // `axes.c.size` is the total channel count under both layouts:
        //
        // - Brightfield (chunky RGB in a single IFD): the samples are
        //   interleaved channels. `channel_storage = Interleaved`,
        //   `photometric = Rgb`, `axes.c = Full(N)`.
        // - Fluorescence (one monochrome IFD per channel): each channel is its
        //   own array. `channel_storage = Planar`, `photometric = Multichannel`,
        //   `axes.c = Full(N)`.
        let (channel_storage, photometric) = if series.chunky_rgb {
            (head.channel_storage, head.photometric)
        } else if series.n_channels > 1 {
            (ChannelStorage::Planar, Photometric::Multichannel)
        } else {
            (ChannelStorage::Planar, Photometric::Grayscale)
        };
        let axes = Axes { c: AxisExtent::of(series.n_channels), z: AxisExtent::of(focal_planes), ..Axes::default() };
        let info = LevelInfo { downsample, channel_storage, photometric, axes, ..head };
        Ok(Self { info, pages, per_plane })
    }

    pub(crate) fn level_info(&self) -> &LevelInfo {
        &self.info
    }

    /// Set the scale of the level against the first one of its image.
    pub(crate) fn set_downsample(&mut self, downsample: f64) {
        self.info.downsample = downsample;
    }

    /// The decoders of focal plane `z`, and the samples of each.
    fn plane(&self, z: u32) -> (Vec<&InnerLevel>, u32) {
        let pages = self.pages.iter().skip(z as usize * self.per_plane).take(self.per_plane).collect();
        (pages, self.info.axes.c.size / self.per_plane as u32)
    }
}

/// Core validates the `Selection` against `LevelInfo::axes` above the trait,
/// so this implementation repeats no axis checks.
impl LevelBackend for ScnLevel {
    fn info(&self) -> &LevelInfo {
        self.level_info()
    }

    fn prefetch(&self, tiles: &[(u32, u32)], sel: Selection) {
        let (pages, samples) = self.plane(sel.plane.z);
        for page in pages.iter().take(sel.c.1.div_ceil(samples) as usize).skip((sel.c.0 / samples) as usize) {
            page.prefetch_tiles(tiles);
        }
    }

    fn decode(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage) -> petunia_core::Result<Array> {
        let (pages, samples) = self.plane(sel.plane.z);
        petunia_tiff::read_pages(&pages, samples, sel.c, rect, layout)
    }

    fn decode_into(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage, out: &mut [u8]) -> petunia_core::Result<()> {
        let (pages, samples) = self.plane(sel.plane.z);
        petunia_tiff::read_pages_into(&pages, samples, sel.c, rect, layout, out)
    }
}
