// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A flat key-value metadata bag with well-known `petunia.*` keys.
//!
//! Readers fill the standardised `petunia.*` keys where the slide supports it,
//! and also expose every raw vendor field under a `<vendor>.*` prefix, such as
//! `aperio.MPP`. Read the standardised keys to compare across formats; read the
//! prefixed keys for the exact vendor value.

use std::collections::BTreeMap;

/// Key of the format of the file in hand, such as `"aperio"`, read by [`Metadata::vendor`].
pub const VENDOR: &str = "petunia.vendor";
/// Key of the horizontal pixel size in micrometers, read by [`Metadata::mpp_x`].
pub const MPP_X: &str = "petunia.mpp_x";
/// Key of the vertical pixel size in micrometers, read by [`Metadata::mpp_y`].
pub const MPP_Y: &str = "petunia.mpp_y";
/// Key of the spacing between focal planes in micrometers, read by [`Metadata::mpp_z`].
pub const MPP_Z: &str = "petunia.mpp_z";
/// Key of the objective magnification, such as `"20"`, read by
/// [`Metadata::objective_power`].
pub const OBJECTIVE_POWER: &str = "petunia.objective_power";
/// Key of the slide's free-text description, read by [`Metadata::comment`].
pub const COMMENT: &str = "petunia.comment";
/// Key reserved for a content hash that identifies a slide.
///
/// No reader fills it.
pub const QUICKHASH_1: &str = "petunia.quickhash_1";
/// Vendor of the source slide when this file came from a conversion, such as
/// `"aperio"` on an OME-Zarr converted from SVS.
///
/// [`VENDOR`] always names the format of the file in hand.
pub const SOURCE_VENDOR: &str = "petunia.source_vendor";
/// Comma-separated keys whose values a caller asserted rather than the file
/// recording them.
///
/// See [`Metadata::is_asserted`].
pub const ASSERTED: &str = "petunia.asserted";

/// A slide's metadata as string key-value pairs.
#[derive(Debug, Clone, Default)]
pub struct Metadata {
    fields: BTreeMap<String, String>,
}

impl Metadata {
    pub fn new() -> Self {
        Metadata::default()
    }

    pub fn insert(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.fields.insert(key.into(), value.into());
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.fields.get(key).map(String::as_str)
    }

    pub fn contains(&self, key: &str) -> bool {
        self.fields.contains_key(key)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.fields.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }

    pub fn len(&self) -> usize {
        self.fields.len()
    }

    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Set `key`, recording that a caller asserted it rather than the file.
    ///
    /// Slides that record no pixel size are common (DICOM without
    /// `PixelSpacing`, plain TIFFs), and petunia never fabricates one, so a
    /// caller who knows the value supplies it here. The key is added to
    /// [`ASSERTED`], the marking survives conversion into another format, and
    /// [`Metadata::is_asserted`] recovers it, so asserted values stay
    /// distinguishable from measured ones.
    pub fn assert_value(&mut self, key: impl Into<String>, value: impl Into<String>) {
        let key = key.into();
        let mut keys: Vec<String> = self
            .asserted_keys()
            .map(|s| s.to_string())
            .collect();
        if !keys.contains(&key) {
            keys.push(key.clone());
            keys.sort();
        }
        self.insert(key, value);
        self.insert(ASSERTED, keys.join(","));
    }

    /// Keys a caller asserted rather than the file recording them.
    ///
    /// See [`Metadata::assert_value`].
    pub fn asserted_keys(&self) -> impl Iterator<Item = &str> {
        self.get(ASSERTED)
            .unwrap_or("")
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }

    /// Whether `key`'s value was asserted by a caller rather than measured.
    ///
    /// Check this before relying on a pixel size for anything that has to be
    /// defensible.
    pub fn is_asserted(&self, key: &str) -> bool {
        self.asserted_keys().any(|k| k == key)
    }

    pub fn vendor(&self) -> Option<&str> {
        self.get(VENDOR)
    }

    /// Vendor of the source slide when this file came from a conversion.
    ///
    /// [`Metadata::vendor`] names the format of this file instead.
    pub fn source_vendor(&self) -> Option<&str> {
        self.get(SOURCE_VENDOR)
    }

    pub fn mpp_x(&self) -> Option<f64> {
        self.get(MPP_X).and_then(|s| s.parse().ok())
    }

    pub fn mpp_y(&self) -> Option<f64> {
        self.get(MPP_Y).and_then(|s| s.parse().ok())
    }

    /// Spacing between focal planes, in micrometers.
    ///
    /// `None` for single-plane slides and backends that do not carry it.
    /// The `mpp_` prefix is shared with [`Metadata::mpp_x`] and
    /// [`Metadata::mpp_y`], which measure a sampling pitch on the sensor.
    /// This value measures the stage's focal step instead.
    ///
    /// [`crate::resolution::Target`] is in-plane only for that reason. Pyramid
    /// levels never downsample Z, and rescaling it would mean interpolating
    /// between focal planes.
    pub fn mpp_z(&self) -> Option<f64> {
        self.get(MPP_Z).and_then(|s| s.parse().ok())
    }

    /// Mean in-plane microns-per-pixel.
    ///
    /// Z is excluded. See [`Metadata::mpp_z`].
    pub fn mpp(&self) -> Option<f64> {
        match (self.mpp_x(), self.mpp_y()) {
            (Some(x), Some(y)) => Some((x + y) / 2.0),
            (Some(v), None) | (None, Some(v)) => Some(v),
            (None, None) => None,
        }
    }

    pub fn objective_power(&self) -> Option<f64> {
        self.get(OBJECTIVE_POWER).and_then(|s| s.parse().ok())
    }

    pub fn comment(&self) -> Option<&str> {
        self.get(COMMENT)
    }
}
