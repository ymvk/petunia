// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The writer for the `labels/` group, which holds segmentation masks alongside
//! an image.
//!
//! The write counterpart of [`crate::Scan::labels`]. A label is an ordinary
//! multiscales image whose samples are object identifiers, plus an
//! `image-label` block saying what those identifiers mean, and the two live in
//! one group under a `labels/` index.
//!
//! ```text
//! out.ome.zarr/
//!   zarr.json              # the image: attributes.ome.multiscales
//!   0, 1, 2                # its level arrays
//!   labels/zarr.json       # attributes.ome.labels = ["nuclei", "tissue"]
//!   labels/nuclei/zarr.json    # multiscales *and* image-label
//!   labels/nuclei/0, 1, 2      # the mask's level arrays
//! ```
//!
//! # Not the same "label" as petunia's
//!
//! [`petunia_core::ImageRole::Label`] is the photograph of the slide's printed
//! barcode. This module is about segmentation masks. Nothing here writes or
//! reads that other thing, and the two never meet, but the word is shared and
//! the confusion is worth heading off.
//!
//! # A mask is never area-averaged
//!
//! Block-averaging a mask invents identifiers. The mean of objects 3 and 5 is
//! object 4, which is a different cell, or no cell at all. Every pyramid level
//! written here is therefore point-sampled, whatever
//! [`petunia_core::Downsample::for_sample_type`] would have chosen.
//!
//! That default is sound but works with less information. It infers "labels,
//! not light" from signedness, which is the only signal a
//! [`petunia_core::SampleType`] carries. The commonest mask dtypes, `uint16`
//! and `uint32`, are unsigned, so the inference misses them. Here the
//! caller has *said* the image is a mask, so there is nothing to infer.

use std::path::Path;

use petunia_core::{Downsample, Error, LevelSource, Note, Result, WriteOptions, WriteReport};
use petunia_zarr::WritableStore;
use serde_json::Value;

use super::container::write_container_into_store;
use super::stream::open_fs_store;
use super::{write_group, EncodeOptions, NgffWriteVersion};
use crate::model::Validate;
use crate::model::label::ImageLabel;

/// One segmentation mask to write.
#[derive(Clone)]
pub struct LabelSpec {
    /// Group name under `labels/`, and the string that goes in the index.
    pub name: String,
    /// Where the mask pixels come from.
    ///
    /// An ordinary scan, because the mask is an image like any other and
    /// reaches this writer through the same path a slide does. Owned rather than borrowed
    /// so a spec can ride in a conversion's options, where nothing outlives
    /// the call to lend it. A [`petunia_core::Scan`] is a handful of `Arc`s,
    /// so holding one costs nothing.
    pub source: petunia_core::Scan,
    /// What the identifiers mean, covering colours, per-object attributes, and
    /// the image this labels.
    ///
    /// [`ImageLabel::source`] is conventionally `"../.."`, which is where the
    /// labelled image sits relative to `labels/<name>/`.
    pub label: ImageLabel,
}

/// Hand-written because [`petunia_core::Scan`] is a handle over open level
/// backends and has no useful rendering. The name and the block are what a
/// caller debugging a write wants to see.
impl std::fmt::Debug for LabelSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LabelSpec")
            .field("name", &self.name)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

/// Write `labels` into the store rooted at `dst`.
///
/// The store's own image is left alone; this adds the `labels/` subtree beside
/// it, so the ordinary sequence is a conversion followed by this call.
///
/// # Errors
///
/// [`Error::InvalidFormat`] when `labels` is empty, when two share a name,
/// when a name is not usable as a group, or when `dst` names a `.ozx`.
pub fn write_labels(
    dst: &Path,
    labels: &[LabelSpec],
    encode: &EncodeOptions,
    opts: &WriteOptions,
) -> Result<WriteReport> {
    // `.ozx` is written in one pass through a write-only store, so a label
    // cannot be *added* to a finished archive. One named before the pass
    // starts is a different thing, and `convert --labels` writes it inside the
    // same pass; see [`write_labels_into_store`].
    if dst.to_string_lossy().to_ascii_lowercase().ends_with(".ozx") {
        return Err(Error::InvalidFormat(
            "write_labels: `.ozx` is written in a single pass and cannot be \
             added to; name the labels up front so `convert` writes them into \
             the same pass, or write them into a `.ome.zarr` directory"
                .into(),
        ));
    }

    let store = open_fs_store(dst)?;
    let notes = write_labels_into_store(store, "", labels, encode, opts)?;
    Ok(WriteReport { notes })
}

/// Author `labels/` under `root` inside an already-open store.
///
/// Split out from [`write_labels`] because `.ozx` reaches it with a write-only
/// ZIP store instead of a directory, and a single-pass archive is exactly
/// where a mask most needs to travel.
///
/// # Errors
///
/// [`Error::InvalidFormat`] when `labels` is empty, when two share a name, or
/// when a name is not usable as a group.
pub(crate) fn write_labels_into_store(
    store: std::sync::Arc<dyn WritableStore>,
    root: &str,
    labels: &[LabelSpec],
    encode: &EncodeOptions,
    opts: &WriteOptions,
) -> Result<Vec<Note>> {
    if labels.is_empty() {
        return Err(Error::InvalidFormat("write_labels: no labels".into()));
    }

    let mut notes = Vec::new();
    let mut seen: Vec<&str> = Vec::with_capacity(labels.len());
    for spec in labels {
        if !is_group_name(&spec.name) {
            return Err(Error::InvalidFormat(format!(
                "write_labels: {:?} is not usable as a group name",
                spec.name
            )));
        }
        // Two labels at one name would overwrite each other's arrays while the
        // index listed the name twice.
        if seen.contains(&spec.name.as_str()) {
            return Err(Error::InvalidFormat(format!(
                "write_labels: label {:?} appears twice",
                spec.name
            )));
        }
        seen.push(&spec.name);
        // The `image-label` block is the caller's, so it is judged before any
        // array is written. Judged afterwards, a refusal would leave a partial
        // group in a store that already held data.
        let mut judged = crate::model::Report::default();
        spec.label.validate(&crate::metadata::NgffVersion::V05, "/image-label", &mut judged);
        notes.extend(super::refuse_unless_sound(&judged, &format!("label {:?}", spec.name))?);
    }

    let threads = opts
        .threads
        .unwrap_or_else(petunia_core::concurrency::inner_parallelism)
        .max(1);

    for spec in labels {
        let mut plans = petunia_core::plan(&spec.source, opts)?;
        force_point_sampling(&mut plans);
        let slots = petunia_core::slots(&plans);
        let group = format!("{root}/labels/{}", spec.name);

        notes.extend(write_container_into_store(
            store.clone(),
            &group,
            &spec.source,
            &plans,
            &slots,
            encode,
            opts.detail,
            // Pinned to 0.5 like the plate writer, and for the same reason: the
            // `label` schema is not the same in 0.6 as in 0.5, so a 0.6 label
            // is separate work rather than a version string.
            NgffWriteVersion::V05,
            threads,
            Some(&spec.label),
        )?);
    }

    // The index: `labels/zarr.json` naming every group beneath it. A reader
    // finds labels through this list and not by listing the directory, so a
    // group missing from it is invisible.
    let names: Vec<Value> = labels.iter().map(|s| Value::String(s.name.clone())).collect();
    let mut ome = serde_json::Map::new();
    ome.insert("version".to_string(), Value::String("0.5".to_string()));
    ome.insert("labels".to_string(), Value::Array(names));
    let mut attrs = serde_json::Map::new();
    attrs.insert("ome".to_string(), Value::Object(ome));
    write_group(store, &format!("{root}/labels"), attrs)?;
    Ok(notes)
}

/// Rewrite every rebuilt level to point-sampling.
///
/// An averaged mask holds identifiers that name nothing (see the module docs).
/// Levels copied from the source are untouched, since those are the source's
/// own pixels rather than something this writer computed.
fn force_point_sampling(plans: &mut [petunia_core::ImagePlan]) {
    for plan in plans {
        for level in &mut plan.levels {
            if let LevelSource::Downsample { factors, .. } = level.from {
                level.from = LevelSource::Downsample { factors, method: Downsample::Point };
            }
        }
    }
}

/// Whether `name` is usable as a zarr group name.
///
/// The same shape the `well` schema requires of a field path, applied here for
/// the same reason. The name becomes a directory component, and `.`, `..` and a
/// leading double underscore all mean something other than "a group" to a
/// filesystem or a zarr reader.
fn is_group_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
        && !name.chars().all(|c| c == '.')
        && !name.starts_with("__")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_usable_group_name_is_alphanumeric_and_not_a_dot_run() {
        for ok in ["nuclei", "cells_2", "tissue-mask", "a.b"] {
            assert!(is_group_name(ok), "{ok} should be usable");
        }
        for bad in ["", ".", "..", "__reserved", "a/b", "a b", "nucléi"] {
            assert!(!is_group_name(bad), "{bad} should not be usable");
        }
    }

    /// Every rebuilt level becomes point-sampled; a level copied from the
    /// source is left alone, because those pixels are the source's own.
    #[test]
    fn rebuilt_levels_are_forced_to_point_sampling() {
        use petunia_core::{ImagePlan, ImageRole, LevelShape, OutputLevel, SampleType};

        let shape = LevelShape {
            timepoints: 1,
            channels: 1,
            depth: 1,
            height: 8,
            width: 8,
            // uint32 is the commonest mask dtype and the one
            // `Downsample::for_sample_type` would area-average, which is the
            // case this override exists for.
            sample_type: SampleType::U32,
        };
        let mut plans = vec![ImagePlan {
            index: 0,
            role: ImageRole::Pyramid,
            name: None,
            levels: vec![
                OutputLevel { shape, from: LevelSource::Source(0) },
                OutputLevel {
                    shape,
                    from: LevelSource::Downsample {
                        factors: (2, 2),
                        method: Downsample::Area,
                    },
                },
            ],
        }];
        force_point_sampling(&mut plans);
        assert_eq!(plans[0].levels[0].from, LevelSource::Source(0));
        assert_eq!(
            plans[0].levels[1].from,
            LevelSource::Downsample { factors: (2, 2), method: Downsample::Point }
        );
    }
}
