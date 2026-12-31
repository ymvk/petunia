// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The images and labels a store holds, from the documents at its keys.

use std::fs;
use std::path::Path;

use petunia_core::{Error, Result};
use serde_json::Value;

use crate::model::label::ImageLabel;
use super::{Multiscale, NgffVersion};
use super::parse::{extract_bare_array_v2, extract_multiscales_from_root};

/// Everything a store root resolves to.
///
/// One struct rather than two calls, because the two are read from the same
/// keys and the label group is found relative to the images. Splitting them
/// would mean walking the root twice and would let a caller forget the second
/// walk.
#[derive(Debug, Clone, Default)]
pub struct StoreContents {
    pub images: Vec<Multiscale>,
    pub labels: Vec<LabelledImage>,
    /// Store-relative paths of the labels the group lists and that are not
    /// there, or whose metadata describes no image.
    pub labels_left_out: Vec<String>,
}

/// [`resolve_root`] plus the `labels/` group beside it.
///
/// The label probe is skipped for a bare Zarr array, which by definition has no
/// OME group for a `labels/` child to hang off. The probe costs a request for
/// an absent key, and remotely an absent key still costs a full round trip, so
/// a store that cannot carry labels does not pay for asking.
///
/// Labels are looked for at the store root only. NGFF puts the group beside
/// the image group, which for a single-image store is the root. Inside a
/// multi-series collection the image groups are the numbered series and their
/// labels would live one level down, per series. Reading those would cost one
/// probe per series on every open of every collection, and no fixture or
/// archive here has them, so it is left undone rather than done blind.
pub(crate) fn resolve_store(
    fetch: &mut dyn FnMut(&str) -> Option<Vec<u8>>,
) -> std::result::Result<StoreContents, String> {
    let images = resolve_root(fetch)?;
    let (labels, labels_left_out) = if images.iter().all(|m| m.is_bare_array) {
        Default::default()
    } else {
        // Probe only the metadata key this store's own revision uses. A miss
        // still costs a full round trip remotely, and asking for `.zattrs`
        // inside a Zarr v3 store is a request that cannot succeed.
        let keys: &[&str] = match images.first().map(|m| &m.version) {
            Some(NgffVersion::V04(_)) => &[".zattrs"],
            Some(NgffVersion::V05) | Some(NgffVersion::V06(_)) => &["zarr.json"],
            _ => METADATA_KEYS,
        };
        resolve_labels(fetch, keys)
    };
    Ok(StoreContents { images, labels, labels_left_out })
}

/// The images and labels of the store in the directory `root`.
///
/// A document names its series and its labels by path. A key that such a
/// path leads out of the directory with is read as absent, as the store of
/// the arrays refuses it too.
pub fn load_from_store(root: &Path) -> Result<StoreContents> {
    let mut fetch = |key: &str| {
        if !petunia_zarr::store::key_is_safe(key) {
            return None;
        }
        fs::read(root.join(key)).ok()
    };
    resolve_store(&mut fetch).map_err(|why| {
        // Common pitfall worth keeping ahead of the structural reason: a URL
        // passed to the local-FS API becomes a relative path whose every key
        // is missing, so "no zarr.json at the root" is true and useless.
        let root_str = root.to_string_lossy();
        if root_str.contains("://") {
            return Error::InvalidFormat(format!(
                "{root:?} looks like a URL - use `Scan::open_remote(url)` \
                 (built with `--features remote`) instead of `Scan::open(path)`"
            ));
        }
        Error::InvalidFormat(format!("no NGFF multiscales metadata under {root:?}: {why}"))
    })
}

/// How many series a multi-series collection may be probed for when it carries
/// no `OME/METADATA.ome.xml` to say.
///
/// The layout numbers its series `0..n-1` with no count anywhere else, so the
/// only way to learn `n` is to ask for `n+1` and be told no, at one request
/// each. That is why the probe is capped rather than open-ended.
const MAX_PROBED_SERIES: usize = 256;

/// Resolve a store root to its images, whatever shape the root is in.
///
/// `fetch` reads one store-relative key (`".zattrs"`, `"0/zarr.json"`) and
/// answers `None` when it is absent, so one implementation serves the local
/// filesystem, a `.ozx` archive and a remote object store alike.
///
/// # The four shapes, in the order they are tried
///
/// 1. v0.5, a `zarr.json` with `attributes.ome.multiscales`.
/// 2. v0.4, a `.zattrs` with `multiscales`.
/// 3. A collection root, holding no images itself, only numbered subgroups
///    that each hold one. This is the shape a multi-series file takes and
///    what IDR publishes, so it covers most of a public archive.
/// 4. A bare Zarr array, v3 (`zarr.json`) or v2 (`.zarray`), with no OME
///    metadata at all.
///
/// # The error names a reason
///
/// It reports which root keys were found and what was wrong with them. A
/// blanket "zarr.json and .zattrs both absent at the root" would be a wrong
/// diagnosis for a collection root, where `.zattrs` is present, valid, and
/// describing a collection. A wrong diagnosis is worse than a vague one.
pub(super) fn resolve_root(
    fetch: &mut dyn FnMut(&str) -> Option<Vec<u8>>,
) -> std::result::Result<Vec<Multiscale>, String> {
    let root = root_attrs(fetch);

    if let Some((_, v)) = &root
        && let Some(ms) = extract_multiscales_from_root(v)
        && !ms.is_empty()
    {
        return Ok(ms);
    }

    if let Some((key, v)) = &root
        && bioformats2raw_layout(v).is_some()
    {
        let series = descend_series(fetch);
        if series.is_empty() {
            return Err(format!(
                "{key} declares `bioformats2raw.layout` but no series group \
                 under it has readable multiscales metadata"
            ));
        }
        return Ok(series);
    }

    // A bare Zarr v2 array keeps its metadata in `.zarray`, which neither of
    // the root keys above is: the store is readable, just not an OME one.
    if let Some(v) = fetch(".zarray")
        .as_deref()
        .and_then(|b| serde_json::from_slice::<Value>(b).ok())
        && let Some(m) = extract_bare_array_v2(&v)
    {
        return Ok(vec![m]);
    }

    Err(match root {
        Some((key, _)) => format!(
            "{key} is present but declares no `multiscales`, no \
             `bioformats2raw.layout`, and is not a bare array"
        ),
        None => "no zarr.json, .zattrs or .zarray at the root".to_string(),
    })
}

/// The two keys a group's attributes can live under, Zarr v3's `zarr.json`
/// (NGFF 0.5+) and Zarr v2's `.zattrs` (NGFF 0.4 and earlier).
const METADATA_KEYS: &[&str] = &["zarr.json", ".zattrs"];

/// The root group's attributes, from whichever key carries them.
fn root_attrs(fetch: &mut dyn FnMut(&str) -> Option<Vec<u8>>) -> Option<(&'static str, Value)> {
    group_attrs(fetch, METADATA_KEYS)
}

/// As [`root_attrs`], restricted to a caller-chosen key set.
///
/// The restriction matters exactly once, and only remotely. An absent key
/// still costs a round trip, so a caller that already knows which Zarr version
/// it is looking at should not spend one asking the other question.
fn group_attrs(
    fetch: &mut dyn FnMut(&str) -> Option<Vec<u8>>,
    keys: &[&'static str],
) -> Option<(&'static str, Value)> {
    for key in keys {
        if let Some(bytes) = fetch(key)
            && let Ok(v) = serde_json::from_slice::<Value>(&bytes)
        {
            return Some((key, v));
        }
    }
    None
}

/// The collection-layout version, wherever the writer put it. It sits at the
/// top of a v0.4 `.zattrs`, or under `attributes` or `attributes.ome` in a v3
/// `zarr.json`.
fn bioformats2raw_layout(root: &Value) -> Option<u64> {
    const KEY: &str = "bioformats2raw.layout";
    root.get(KEY)
        .or_else(|| root.pointer("/attributes")?.get(KEY))
        .or_else(|| root.pointer("/attributes/ome")?.get(KEY))
        .and_then(Value::as_u64)
}

/// Read each numbered series group of a multi-series collection, rewriting
/// its dataset paths to be root-relative.
///
/// The rewrite is what makes a collection ordinary. A series' `multiscales`
/// names its levels `"0"`, `"1"`, ... relative to *its own* group, and every
/// other layout names them relative to the root. Prefixing here means nothing
/// downstream learns that collections exist, and `Level::open` still joins the
/// path onto the store.
fn descend_series(fetch: &mut dyn FnMut(&str) -> Option<Vec<u8>>) -> Vec<Multiscale> {
    // `OME/METADATA.ome.xml` gives the names, and (when `ome.series` is absent)
    // the count with them.
    let names = fetch("OME/METADATA.ome.xml")
        .map(|xml| ome_xml_image_names(&xml))
        .unwrap_or_default();

    // The spec's own answer to "how many series, and where": the `OME` group's
    // `ome.series`, a list of the group paths in OME-XML image order. One
    // request, an explicit list, and it does not assume the groups are named
    // `0..n-1` - which the XML-count and probe fallbacks both do.
    let paths: Vec<String> = ome_series_paths(fetch).unwrap_or_else(|| {
        let limit = if names.is_empty() { MAX_PROBED_SERIES } else { names.len() };
        (0..limit).map(|i| i.to_string()).collect()
    });

    let mut out = Vec::new();
    for (idx, path) in paths.iter().enumerate() {
        let prefix = path.trim_matches('/');
        let Some((_, v)) = root_attrs(&mut |key| fetch(&format!("{prefix}/{key}"))) else {
            break; // The series are consecutive, so the first gap is the end.
        };
        let Some(mut ms) = extract_multiscales_from_root(&v) else {
            break;
        };
        for m in &mut ms {
            for ds in &mut m.datasets {
                ds.path = format!("{prefix}/{}", ds.path.trim_start_matches('/'));
            }
            if m.name.is_none() {
                m.name = names
                    .get(idx)
                    .cloned()
                    .flatten()
                    .or_else(|| Some(format!("series {idx}")));
            }
        }
        out.extend(ms);
    }
    out
}

/// `OME/zarr.json` -> `attributes.ome.series` (0.5+), or `OME/.zattrs` ->
/// `series` (0.4).
///
/// `None` when the group or the key is absent, which is the case for any
/// collection written against a revision that lacked the key. That is why
/// [`descend_series`] falls back rather than erroring here.
fn ome_series_paths(fetch: &mut dyn FnMut(&str) -> Option<Vec<u8>>) -> Option<Vec<String>> {
    let (_, v) = root_attrs(&mut |key| fetch(&format!("OME/{key}")))?;
    let arr = v
        .pointer("/attributes/ome/series")
        .or_else(|| v.get("series"))?
        .as_array()?;
    let paths: Vec<String> = arr
        .iter()
        .filter_map(|s| s.as_str().map(str::to_string))
        .collect();
    (!paths.is_empty()).then_some(paths)
}

/// One entry of an NGFF `labels/` group, holding a label image and the
/// `image-label` block that says what its pixel values *mean*.
///
/// A label image is a regular multiscales image whose samples are label
/// identifiers rather than intensities, so the pixel side needs no new
/// machinery and it opens as a [`crate::SeriesPyramid`] like anything else.
/// What it does need is the block below, because without it the array is a
/// field of integers with no interpretation.
///
/// These are *not* folded into the container's image list, and surface through
/// [`crate::Scan::labels`] instead. petunia's
/// `ImageRole::Label` means a slide's barcode photo; a segmentation mask is a
/// different kind of thing that happens to share the word, and quietly
/// appending masks to a slide's image list would make `default_image` and every
/// "how many images does this file have" answer depend on whether someone had
/// run a segmentation.
#[derive(Debug, Clone)]
pub struct LabelledImage {
    /// Store-relative path of the label group, e.g. `"labels/0"`.
    pub path: String,
    /// The `image-label` block.
    ///
    /// Empty-but-present is legal and meaningful, since the group is declared
    /// a label image even when it names no colours.
    pub label: ImageLabel,
    /// The label image's own multiscales, dataset paths already rewritten to be
    /// store-root-relative.
    pub multiscale: Multiscale,
}

/// Read the `labels/` group beside an image, if it has one.
///
/// The group's `ome.labels` is a list of relative paths, each naming a group
/// that is itself a multiscales image *plus* an `image-label` block. Dataset
/// paths are rewritten to be store-root-relative on the way out, exactly as
/// [`descend_series`] does for a collection, so nothing downstream has to know
/// labels live one level down.
///
/// A store with no `labels/` group yields an empty list. That is the common
/// case rather than an error, and it costs one absent-key lookup to establish.
///
/// Returns the labels, and the paths of those that are listed and cannot be
/// read, for the caller to say so.
fn resolve_labels(
    fetch: &mut dyn FnMut(&str) -> Option<Vec<u8>>,
    keys: &[&'static str],
) -> (Vec<LabelledImage>, Vec<String>) {
    let Some((_, group)) = group_attrs(&mut |key| fetch(&format!("labels/{key}")), keys) else {
        return Default::default();
    };
    let names: Vec<String> = group
        .pointer("/attributes/ome/labels")
        .or_else(|| group.get("labels"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|s| s.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();

    let (mut out, mut left_out) = (Vec::new(), Vec::new());
    for name in names {
        let prefix = format!("labels/{}", name.trim_matches('/'));
        let attrs = group_attrs(&mut |key| fetch(&format!("{prefix}/{key}")), keys).map(|(_, v)| v);
        let ms = attrs.as_ref().and_then(extract_multiscales_from_root);
        let (Some(v), Some(mut ms)) = (attrs, ms) else {
            left_out.push(prefix);
            continue;
        };
        let label = parse_image_label(&v).unwrap_or_default();
        // Exactly one multiscales per label group in practice; taking them all
        // keeps a multi-entry group readable instead of silently truncated.
        for mut m in ms.drain(..) {
            for ds in &mut m.datasets {
                ds.path = format!("{prefix}/{}", ds.path.trim_start_matches('/'));
            }
            if m.name.is_none() {
                m.name = Some(name.clone());
            }
            out.push(LabelledImage {
                path: prefix.clone(),
                label: label.clone(),
                multiscale: m,
            });
        }
    }
    (out, left_out)
}

/// `attributes.ome.image-label` (0.5+) / `image-label` (0.4).
/// `attributes.ome.image-label` (0.5+) / `image-label` (0.4), deserialised.
fn parse_image_label(root: &Value) -> Option<ImageLabel> {
    let block = root
        .pointer("/attributes/ome/image-label")
        .or_else(|| root.get("image-label"))?;
    serde_json::from_value(block.clone()).ok()
}

/// `Name` attributes of the `<Image>` elements in an OME-XML document, in
/// order, which are the series names of a multi-series collection.
///
/// This is a scan rather than an XML parse. The only things wanted here are a
/// count and a label, and the count is what makes the difference between one
/// request and one per series. An unnamed image yields `None` and still
/// occupies its slot, because position *is* the series index.
fn ome_xml_image_names(xml: &[u8]) -> Vec<Option<String>> {
    let text = String::from_utf8_lossy(xml);
    text.match_indices("<Image ")
        .map(|(at, _)| {
            let tag = &text[at..];
            let end = tag.find('>').unwrap_or(tag.len());
            tag[..end]
                .split_once("Name=\"")
                .and_then(|(_, rest)| rest.split_once('"'))
                .map(|(name, _)| name.to_string())
        })
        .collect()
}
