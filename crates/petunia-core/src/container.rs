// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The [`ImageDesc`] and [`ChannelDesc`] a scan declares before any decode.
//!
//! A [`crate::Scan`] holds one or more addressable images, and an [`ImageDesc`]
//! describes each one by its role, pixel layout, axis extents and pyramid
//! depth. That is enough to choose an image without decoding anything.

use crate::axes::{Axes, Plane};
use crate::pixel::{ChannelStorage, Photometric, SampleType};

/// Role an image plays inside a scan.
///
/// One discriminator covers both main series and associated images.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageRole {
    /// Full-resolution main image (the one the user usually wants).
    Pyramid,
    /// Small ID / barcode capture (typically 1 level).
    Label,
    /// Whole-slide macro / overview image.
    Macro,
    /// Vendor-provided thumbnail.
    Thumbnail,
}

impl ImageRole {
    /// The role's name, as every text surface spells it.
    pub fn name(self) -> &'static str {
        match self {
            ImageRole::Pyramid => "pyramid",
            ImageRole::Label => "label",
            ImageRole::Macro => "macro",
            ImageRole::Thumbnail => "thumbnail",
        }
    }
}

impl std::fmt::Display for ImageRole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Pre-read description of a single image inside a [`crate::Scan`].
///
/// Every field comes from metadata, so picking an image costs no decode.
#[derive(Debug, Clone)]
pub struct ImageDesc {
    pub role: ImageRole,
    pub name: Option<String>,
    /// `(width, height)` at level 0.
    pub base_dimensions: (u32, u32),
    pub level_count: usize,
    pub sample_type: SampleType,
    /// The storage layout of the channels, interleaved or planar.
    pub channel_storage: ChannelStorage,
    /// The display interpretation of the channels, colour or multichannel.
    pub photometric: Photometric,
    /// Channel / Z / T extents.
    ///
    /// `axes.c.size` is the total channel count.
    pub axes: Axes,
}

impl ImageDesc {
    /// The plane a caller means by "the image", the middle Z at timepoint 0.
    ///
    /// Readers pass this as the image's default plane, so a focal stack opens
    /// on its central plane rather than its first.
    pub fn middle_plane(&self) -> Plane {
        Plane { t: 0, z: self.axes.z.size / 2 }
    }
}

/// Label, colour, window and default visibility for one channel.
///
/// A reader that carries no per-channel metadata returns an empty list, and
/// the converter synthesises a default, mapping RGB to red, green and blue.
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelDesc {
    /// Human-readable label (e.g. `"DAPI"`).
    ///
    /// `None` when the source has none.
    pub label: Option<String>,
    /// Display colour as `[R, G, B]`, 0..=255.
    ///
    /// `None` lets the consumer pick.
    pub color: Option<[u8; 3]>,
    /// Display window (soft `start`/`end` + hard `min`/`max` data bounds).
    pub window: Option<ChannelWindow>,
    /// Whether the channel renders active by default.
    pub active: bool,
}

/// Display window for a [`ChannelDesc`].
///
/// `start` and `end` are the soft bounds a renderer maps to 0 and 255;
/// `min` and `max` are the hard data bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChannelWindow {
    pub start: f64,
    pub end: f64,
    pub min: f64,
    pub max: f64,
}
