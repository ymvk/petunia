// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The `scene` document, saying how several images sit relative to one another.
//!
//! A `multiscales` document relates one pyramid to its own physical space. A
//! `scene` relates *whole images* to a shared space, which is what a stitched
//! tile grid or a registered pair of slides needs, and it does so with the same
//! RFC-5 transformation vocabulary pointed at coordinate systems in other
//! groups.
//!
//! petunia validates a scene and does not read one. Reading it would mean
//! resolving transformations across groups and presenting the result as one
//! image, which is a compositing model this library does not have and no
//! fixture here exercises. Judging one costs a document type and a handful of
//! rules, and a store petunia cannot compose is still a store it can tell you
//! is wrong.
//!
//! The rules are in [`super::validate`], beside the `multiscales` ones they
//! share their transformation checks with.

use serde::{Deserialize, Serialize};

use super::transform::{CoordinateSystem, Transform};

/// A `scene` block, being transformations between named coordinate systems.
///
/// Both fields are `Option` for the reason [`super::image::ImageDocument`]'s
/// are. Absent and present-but-empty are different findings, and the schema
/// states them as different keywords (`required` and `minItems`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Scene {
    /// The transformations, which the schema requires and does not default.
    ///
    /// Each relates two coordinate systems rather than an array to a system, so
    /// both endpoints are objects here where a dataset's `input` names a path.
    #[serde(
        rename = "coordinateTransformations",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub coordinate_transformations: Option<Vec<Transform>>,

    /// Systems the scene itself declares, which its transformations may name
    /// without a `path`.
    #[serde(
        rename = "coordinateSystems",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub coordinate_systems: Option<Vec<CoordinateSystem>>,

    /// Unmodelled keys, kept so a round trip loses nothing. See
    /// [`super::image::Multiscales::extra`].
    #[serde(flatten, default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl Scene {
    /// The names of the coordinate systems this block declares.
    ///
    /// An endpoint carrying a `name` and no `path` has to be one of these; with
    /// a `path` it names a system in that subgroup, which only a store walk can
    /// resolve.
    pub fn declared_systems(&self) -> Vec<&str> {
        self.coordinate_systems
            .iter()
            .flatten()
            .map(|s| s.name.as_str())
            .collect()
    }
}
