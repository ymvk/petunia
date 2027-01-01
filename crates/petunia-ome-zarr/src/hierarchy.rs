// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Conformance level 3, a whole store, and the checks one document cannot make.
//!
//! [`crate::model::Validate`] judges one attributes object alone, which is
//! level 2. This module descends a store, judges every group document it finds
//! in place, and then asks the questions that need two nodes at once. A
//! `datasets[].path` naming an array that is not there satisfies every schema
//! clause and cannot be read; so does a `labels` index listing a group nobody
//! wrote, and a `scale` of three entries on an array of rank five.
//!
//! # Every cross-reference is `Semantic`
//!
//! Not one of them is an `Error`, and the specification's own corpus is the
//! reason. Every `*.ome.zarr` under `0.6/tests/zarr/` is a bare root
//! `zarr.json` with no arrays and no child groups at all, so a rule that
//! rejected a store whose `datasets[].path` resolves to nothing would reject
//! every store upstream calls **valid**. Rejecting a conforming document is the
//! one failure with no defence, so these findings sit at
//! [`crate::model::Severity::Semantic`], which `petunia validate` counts by
//! default and a conformance run, passing `--schema-only`, does not.
//!
//! That also means this tier moves the conformance number by zero, and says so
//! rather than claiming credit. It is checked against petunia's own fixtures.
//!
//! # Two kinds of store, one walk
//!
//! A directory and a `.ozx` archive differ only in how a key becomes bytes, so
//! [`Store`] is the whole abstraction and the walk above it is shared. The
//! archive is the store this mostly runs on, because it is what petunia
//! writes.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::error::Error;
use crate::metadata::{detect_version, NgffVersion};
use crate::model::hcs::{Plate, Well};
use crate::model::image::ImageDocument;
use crate::model::label::ImageLabel;
use crate::model::scene::Scene;
use crate::model::{Diagnostic, Profile, Report, Validate};

/// The metadata file names a zarr node can carry, v3 first.
///
/// A v2 group and a v2 array keep their attributes in a sibling of the node
/// marker, so both names are looked for.
const NODE_FILES: [&str; 4] = ["zarr.json", ".zattrs", ".zarray", ".zgroup"];

/// A store a level-3 walk can read.
///
/// The two operations a walk needs are listing the nodes and reading one
/// document. Everything else about a directory and an archive is the same from
/// here up.
pub enum Store {
    /// A directory-backed store, rooted at this path.
    Directory(PathBuf),
    /// A `.ozx` archive, per RFC-9.
    Archive(crate::ozx::OzxStore),
}

impl Store {
    /// Open whatever `path` names, an archive or a directory.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] when the path is neither, and whatever opening
    /// an archive returns.
    pub fn open(path: &Path) -> Result<Store, Error> {
        if path.is_dir() {
            return Ok(Store::Directory(path.to_path_buf()));
        }
        if path.is_file()
            && path.to_string_lossy().to_ascii_lowercase().ends_with(".ozx")
        {
            return Ok(Store::Archive(crate::ozx::OzxStore::open(path)?));
        }
        Err(Error::InvalidFormat(format!(
            "{}: not an OME-Zarr store; expected a directory or a `.ozx` archive",
            path.display()
        )))
    }

    /// The bytes at `key`, or `None` when the store has no such key. A key
    /// that leads out of a directory is none of the store's.
    fn get(&self, key: &str) -> Option<Vec<u8>> {
        match self {
            Store::Directory(root) => {
                if !petunia_zarr::store::key_is_safe(key) {
                    return None;
                }
                std::fs::read(root.join(key)).ok()
            }
            Store::Archive(store) => store.read_key(key).ok().flatten(),
        }
    }

    /// Whether the store holds `key`. A key that leads out of a directory is
    /// none of the store's, whatever file it names.
    fn has(&self, key: &str) -> bool {
        match self {
            Store::Directory(root) => petunia_zarr::store::key_is_safe(key) && root.join(key).is_file(),
            // A directory that cannot be read reports the key absent, as an
            // unreadable value does in `get`; validation then names what is
            // missing.
            Store::Archive(store) => store.contains_key(key).unwrap_or(false),
        }
    }

    /// Every node in the store, keyed by its store-relative path.
    ///
    /// The root is the empty string. A node is a path carrying one of
    /// [`NODE_FILES`], and nothing else is listed, because a slide's chunks
    /// outnumber its nodes by five orders of magnitude and none of them is a
    /// document.
    fn nodes(&self) -> BTreeMap<String, Node> {
        let mut files: BTreeMap<String, Vec<(&'static str, Value)>> = BTreeMap::new();
        match self {
            Store::Directory(root) => {
                // The directories the walk is in, by the names their links
                // resolve to. A root that does not resolve has no nodes.
                if let Ok(real) = std::fs::canonicalize(root) {
                    collect_dir(root, "", &mut vec![real], &mut files);
                }
            }
            Store::Archive(store) => {
                for key in store.keys().unwrap_or_default() {
                    let Some((path, file)) = split_node_key(&key) else { continue };
                    if let Some(doc) = self.get(&key).and_then(|b| parse_json(&b)) {
                        files.entry(path).or_default().push((file, doc));
                    }
                }
            }
        }
        files.into_iter().map(|(path, fs)| (path, node_from(fs))).collect()
    }
}

/// One node of the hierarchy, a group or an array, and its document.
struct Node {
    /// `zarr.json` for v3, else whichever v2 file was found.
    doc: Value,
    /// Whether the node is an array rather than a group.
    ///
    /// v3 says so in `node_type`; v2 says so by keeping a `.zarray`.
    is_array: bool,
    /// Array rank, from `shape`. `None` for a group.
    rank: Option<usize>,
}

/// Split a store key into `(node path, file name)`, or `None` when the key is
/// not a node marker.
///
/// The name comes back as one of [`NODE_FILES`] rather than as a slice of the
/// key, so a node record outlives the key it was found in.
fn split_node_key(key: &str) -> Option<(String, &'static str)> {
    let tail = key.rsplit('/').next()?;
    let file = NODE_FILES.iter().copied().find(|f| *f == tail)?;
    let path = key.strip_suffix(file)?.trim_end_matches('/').to_string();
    Some((path, file))
}

/// Parse a node document, tolerating the `//` comment lines the specification's
/// own examples carry.
fn parse_json(bytes: &[u8]) -> Option<Value> {
    let text = std::str::from_utf8(bytes).ok()?;
    let stripped: String = text
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .map(|l| format!("{l}\n"))
        .collect();
    serde_json::from_str(&stripped).ok()
}

/// Assemble one node from every metadata file found at its path.
///
/// A v2 node splits what a v3 `zarr.json` keeps together. `.zarray` carries the
/// shape and `.zattrs` carries the OME document, and both belong to one node,
/// so the document comes from whichever file holds attributes and the rank from
/// whichever holds a shape, rather than from whichever was listed first.
fn node_from(files: Vec<(&'static str, Value)>) -> Node {
    let find = |name: &str| files.iter().find(|(f, _)| *f == name).map(|(_, d)| d);
    let v3 = find("zarr.json");
    let zarray = find(".zarray");
    let is_array = v3.and_then(|d| d.get("node_type")).and_then(Value::as_str)
        == Some("array")
        || zarray.is_some();
    let rank = v3
        .or(zarray)
        .and_then(|d| d.get("shape"))
        .and_then(Value::as_array)
        .map(Vec::len)
        .filter(|_| is_array);
    // `.zattrs` before `.zgroup` because the attributes are what a document
    // lives in; a `.zgroup` says only that a group is here.
    let doc = v3
        .or_else(|| find(".zattrs"))
        .or_else(|| find(".zgroup"))
        .or(zarray)
        .cloned()
        .unwrap_or(Value::Null);
    Node { doc, is_array, rank }
}

/// Walk a directory store, stopping at each array.
///
/// The pruning rule is "do not descend into an array", because chunks live
/// under arrays and nothing else does. Stopping at a directory that merely
/// carries no document would be wrong, since an NGFF plate's row directory is
/// not a zarr node at all. `A/` holds nothing and `A/1/` holds the well, so a
/// walk pruning on a missing document finds no wells in any plate.
///
/// A link to a directory is followed, since a store or a group of one may be
/// kept elsewhere. A link to a directory the walk is already in is not, or a
/// store with such a link would be walked round and round. `within` holds the
/// real paths of `prefix` and of every directory above it, and a directory
/// that is one of them is passed over.
fn collect_dir(
    root: &Path,
    prefix: &str,
    within: &mut Vec<PathBuf>,
    out: &mut BTreeMap<String, Vec<(&'static str, Value)>>,
) {
    let dir = if prefix.is_empty() {
        root.to_path_buf()
    } else {
        root.join(prefix)
    };
    let mut is_array = false;
    for file in NODE_FILES {
        let Some(doc) = std::fs::read(dir.join(file)).ok().and_then(|b| parse_json(&b)) else {
            continue;
        };
        is_array |= file == ".zarray"
            || doc.get("node_type").and_then(Value::as_str) == Some("array");
        out.entry(prefix.to_string()).or_default().push((file, doc));
    }
    if is_array {
        return;
    }
    let Ok(entries) = std::fs::read_dir(&dir) else { return };
    // Each child directory with whether it is a link, which only a link's
    // own entry says.
    let mut children: Vec<(String, bool)> = entries
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_dir())
        .filter_map(|e| {
            let linked = e.file_type().is_ok_and(|kind| kind.is_symlink());
            Some((e.file_name().into_string().ok()?, linked))
        })
        .collect();
    children.sort();
    for (child, linked) in children {
        // Only a link needs resolving, since any other directory lies in
        // the one it is listed in.
        let real = if linked {
            let Ok(real) = std::fs::canonicalize(dir.join(&child)) else { continue };
            real
        } else {
            within.last().map(|parent| parent.join(&child)).unwrap_or_default()
        };
        if within.contains(&real) {
            continue;
        }
        let next = if prefix.is_empty() {
            child
        } else {
            format!("{prefix}/{child}")
        };
        within.push(real);
        collect_dir(root, &next, within, out);
        within.pop();
    }
}

/// What a level-3 pass found.
#[derive(Debug)]
#[non_exhaustive]
pub struct StoreReport {
    /// Every finding, from the documents and from the cross-references.
    pub report: Report,
    /// Document kinds recognised anywhere in the store, in the order this
    /// module names them.
    ///
    /// Empty means nothing here is a document this build judges, which is a
    /// different answer from "valid".
    pub kinds: Vec<&'static str>,
    /// How many group documents were judged.
    pub groups: usize,
}

/// Judge one `attributes.ome` object, returning the kinds it turned out to be.
///
/// A label group is both a labelled image and a multiscales image, so every
/// block present is checked rather than the first match winning.
pub fn judge_document(
    ome: &Value,
    version: &NgffVersion,
    profile: Profile,
    at: &str,
    report: &mut Report,
) -> Vec<&'static str> {
    /// Parse one block and judge it, reporting a parse failure as a diagnostic
    /// rather than losing the rest of the document over it.
    macro_rules! check {
        ($ty:ty, $v:expr, $at:expr) => {{
            let loc: String = $at;
            match serde_json::from_value::<$ty>($v.clone()) {
                Ok(parsed) => {
                    parsed.validate(version, &loc, report);
                    if profile == Profile::Strict {
                        parsed.validate_strict(version, &loc, report);
                    }
                }
                Err(e) => report.diagnostics.push(Diagnostic::error(
                    loc,
                    "document-shape",
                    format!("could not be read: {e}"),
                )),
            }
        }};
    }

    let mut kinds = Vec::new();
    if let Some(v) = ome.get("image-label") {
        kinds.push("image-label");
        check!(ImageLabel, v, format!("{at}/image-label"));
    }
    if let Some(v) = ome.get("plate") {
        kinds.push("plate");
        check!(Plate, v, format!("{at}/plate"));
    }
    if let Some(v) = ome.get("well") {
        kinds.push("well");
        check!(Well, v, format!("{at}/well"));
    }
    // `multiscales` and `omero` are one document, because the list has a rule
    // no entry can state: it must not be empty.
    if ome.get("multiscales").is_some() || ome.get("omero").is_some() {
        kinds.push("multiscales");
        check!(ImageDocument, ome, at.to_string());
    }
    if let Some(v) = ome.get("scene") {
        kinds.push("scene");
        check!(Scene, v, format!("{at}/scene"));
    }
    // Three kinds with nothing to judge at this level. A
    // `bioformats2raw.layout` root declares that its children are series and
    // says nothing else; `ome.series` is that same collection's list of
    // OME-XML image names; a `labels` group holds an index whose entries are
    // checked against the store by `check_labels_exist`, which needs the store.
    for key in ["bioformats2raw.layout", "series", "labels"] {
        if ome.get(key).is_some() {
            kinds.push(key);
        }
    }

    // Every kind the specification defines is now modelled, so a block that
    // declares none of them is not an OME-Zarr document rather than one this
    // build has no opinion about. `ome_zarr.schema` is an `anyOf` over exactly
    // these kinds and each branch requires its own key, so such a block fails
    // that schema whatever else it carries. This is what catches a document
    // that was meant to be a scene and forgot to say `scene`.
    //
    // A node with no OME block at all never reaches here: `ome_block` returns
    // `None` for it and the walk moves on.
    if kinds.is_empty() {
        let found = ome
            .as_object()
            .map(|o| o.keys().cloned().collect::<Vec<_>>().join(", "))
            .unwrap_or_default();
        report.diagnostics.push(Diagnostic::error(
            at.to_string(),
            "document-kind",
            format!(
                "no OME-Zarr document kind here: expected one of `multiscales`, \
                 `image-label`, `plate`, `well`, `scene`, `series` or \
                 `bioformats2raw.layout`, and found {}",
                if found.is_empty() { "nothing".into() } else { found }
            ),
        ));
    }
    kinds
}

/// The OME documents inside a node, wherever the shape puts them.
///
/// A 0.5 or 0.6 `zarr.json` keeps them under `attributes.ome`. Some of the
/// specification's own level-3 stores keep a document straight under
/// `attributes` with no `ome` wrapper, which is how its `well` corpus is
/// written. A bare 0.4 attributes object is the document itself.
///
/// `None` says this node carries no OME document, which is an ordinary thing
/// for a group to be. An `ome` key is the namespace saying OME metadata is
/// here, so an `attributes.ome` object is a document whatever it holds, and
/// anything else has to declare a document key to count as one. A group
/// carrying only `_ARRAY_DIMENSIONS`, which is how `ome-ozx/test_001.ozx` is
/// written, is attributes without an OME document in them.
pub fn ome_block(root: &Value) -> Option<Value> {
    if let Some(ome) = root.pointer("/attributes/ome").filter(|v| v.is_object()) {
        return Some(ome.clone());
    }
    // A document straight under `attributes`, which is how the
    // specification's own `well` stores are written, or a bare 0.4 attributes
    // file, which is the document itself.
    for candidate in [root.pointer("/attributes"), Some(root)] {
        if let Some(v) = candidate.filter(|v| declares_a_document(v)) {
            return Some(v.clone());
        }
    }
    None
}

/// The keys that make an attributes object an OME-Zarr document.
///
/// One per kind in `ome_zarr.schema`'s `anyOf`, plus `omero`, which travels
/// with a `multiscales` and can be the half that is malformed, and `labels`,
/// whose group is NGFF prose rather than a schema.
const DOCUMENT_KEYS: [&str; 9] = [
    "multiscales",
    "omero",
    "image-label",
    "plate",
    "well",
    "scene",
    "series",
    "labels",
    "bioformats2raw.layout",
];

/// Whether an object declares one of [`DOCUMENT_KEYS`] at its top level.
fn declares_a_document(v: &Value) -> bool {
    v.as_object()
        .is_some_and(|map| DOCUMENT_KEYS.iter().any(|k| map.contains_key(*k)))
}

/// Judge every group in the store at `path`, plus the cross-references.
///
/// `version` overrides what each document declares, for a caller judging a
/// store against a revision it does not claim.
///
/// # Errors
///
/// Whatever [`Store::open`] returns, and [`Error::InvalidFormat`] when the
/// store holds no node document at all.
pub fn judge_store(
    path: &Path,
    version: Option<NgffVersion>,
    profile: Profile,
) -> Result<StoreReport, Error> {
    let store = Store::open(path)?;
    let nodes = store.nodes();
    if nodes.is_empty() {
        return Err(Error::InvalidFormat(format!(
            "{}: no zarr.json (v3) and no .zattrs (v2) anywhere in the store",
            path.display()
        )));
    }

    let mut report = Report::default();
    let mut kinds: Vec<&'static str> = Vec::new();
    let mut groups = 0usize;

    for (node_path, node) in &nodes {
        if node.is_array {
            continue;
        }
        groups += 1;
        // A plain container group carries no OME block, and walking past it is
        // not a finding: a `bioformats2raw.layout` collection is built out of
        // them, and so is any hierarchy somebody nested a store inside.
        let Some(ome) = ome_block(&node.doc) else { continue };
        let ngff = version
            .clone()
            .unwrap_or_else(|| detect_version(&node.doc));
        let at = pointer_for(node_path);
        for kind in judge_document(&ome, &ngff, profile, &at, &mut report) {
            if !kinds.contains(&kind) {
                kinds.push(kind);
            }
        }
        check_labels_exist(&store, node_path, &ome, &at, &mut report);
        check_plate_wells(&store, &nodes, node_path, &ome, &at, &mut report);
        check_datasets_resolve(&nodes, node_path, &ome, &at, &mut report);
    }
    check_ancestor_groups(&nodes, &mut report);

    Ok(StoreReport { report, kinds, groups })
}

/// The JSON pointer prefix a node's findings are reported under.
///
/// The root reports at the empty pointer, matching a single-document run, and a
/// child reports under its store-relative path so a diagnostic names the group
/// it came from.
fn pointer_for(node_path: &str) -> String {
    if node_path.is_empty() {
        String::new()
    } else {
        format!("/{node_path}")
    }
}

/// Join a node path and a store-relative reference.
fn join(node_path: &str, rel: &str) -> String {
    let rel = rel.trim_matches('/');
    if node_path.is_empty() {
        rel.to_string()
    } else {
        format!("{node_path}/{rel}")
    }
}

/// Whether the store holds a node document at `path`.
fn node_exists(store: &Store, path: &str) -> bool {
    NODE_FILES.iter().any(|f| {
        let key = if path.is_empty() {
            (*f).to_string()
        } else {
            format!("{path}/{f}")
        };
        store.has(&key)
    })
}

/// Every name in a `labels` index must be a group that is there.
///
/// A reader finds labels through the index and not by listing the directory, so
/// a name pointing at nothing is a mask that cannot be opened. Tier 1's round
/// trip is what proves the writer's own output passes.
fn check_labels_exist(
    store: &Store,
    node_path: &str,
    ome: &Value,
    at: &str,
    report: &mut Report,
) {
    let Some(names) = ome.get("labels").and_then(Value::as_array) else { return };
    for (i, name) in names.iter().enumerate() {
        let Some(name) = name.as_str() else { continue };
        if !node_exists(store, &join(node_path, name)) {
            report.diagnostics.push(Diagnostic::semantic(
                format!("{at}/labels/{i}"),
                "labels-group-exists",
                format!("the labels index names {name:?}, which is not a group here"),
            ));
        }
    }
}

/// A plate's well list and the store's well groups must agree, both ways.
///
/// A path the plate declares and nobody wrote is a well a reader cannot open. A
/// well group the plate does not declare is a well no reader will look for,
/// which is the quieter of the two and the reason this is checked in both
/// directions.
fn check_plate_wells(
    store: &Store,
    nodes: &BTreeMap<String, Node>,
    node_path: &str,
    ome: &Value,
    at: &str,
    report: &mut Report,
) {
    let Some(wells) = ome.pointer("/plate/wells").and_then(Value::as_array) else { return };
    let mut declared: Vec<String> = Vec::with_capacity(wells.len());
    for (i, well) in wells.iter().enumerate() {
        let Some(rel) = well.get("path").and_then(Value::as_str) else { continue };
        let full = join(node_path, rel);
        declared.push(full.clone());
        if !node_exists(store, &full) {
            report.diagnostics.push(Diagnostic::semantic(
                format!("{at}/plate/wells/{i}/path"),
                "plate-well-exists",
                format!("the plate declares well {rel:?}, which is not a group here"),
            ));
        }
    }

    // The other direction. A well group under the plate root that the plate
    // does not list is unreachable through the plate, which is the only way in.
    for (path, node) in nodes {
        if node.is_array || path == node_path {
            continue;
        }
        let under_plate = node_path.is_empty() || path.starts_with(&format!("{node_path}/"));
        if !under_plate || declared.contains(path) {
            continue;
        }
        if ome_block(&node.doc).is_some_and(|ome| ome.get("well").is_some()) {
            report.diagnostics.push(Diagnostic::semantic(
                format!("{at}/plate/wells"),
                "plate-well-declared",
                format!("{path:?} is a well group the plate does not list"),
            ));
        }
    }
}

/// Every `datasets[].path` must resolve to an array, and its `scale` must have
/// one entry per dimension of that array.
///
/// The second is the check level 2 explicitly cannot make, and the reason
/// [`crate::model::Severity::Semantic`] exists. A scale of three entries on an
/// array of rank five has no dimension to apply its third number to, and no
/// schema can see it because the array is not in the document.
fn check_datasets_resolve(
    nodes: &BTreeMap<String, Node>,
    node_path: &str,
    ome: &Value,
    at: &str,
    report: &mut Report,
) {
    let Some(list) = ome.get("multiscales").and_then(Value::as_array) else { return };
    for (mi, ms) in list.iter().enumerate() {
        let Some(datasets) = ms.get("datasets").and_then(Value::as_array) else { continue };
        for (di, ds) in datasets.iter().enumerate() {
            let Some(rel) = ds.get("path").and_then(Value::as_str) else { continue };
            let ptr = format!("{at}/multiscales/{mi}/datasets/{di}");
            let full = join(node_path, rel);
            let Some(node) = nodes.get(&full).filter(|n| n.is_array) else {
                report.diagnostics.push(Diagnostic::semantic(
                    format!("{ptr}/path"),
                    "dataset-array-exists",
                    format!("dataset path {rel:?} does not resolve to an array"),
                ));
                continue;
            };
            let Some(rank) = node.rank else { continue };
            for (ti, t) in ds
                .get("coordinateTransformations")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or_default()
                .iter()
                .enumerate()
            {
                for (field, len) in scale_lengths(t) {
                    if len != rank {
                        report.diagnostics.push(Diagnostic::semantic(
                            format!("{ptr}/coordinateTransformations/{ti}/{field}"),
                            "transform-length-matches-array",
                            format!(
                                "{field} has {len} entries for an array of rank {rank}"
                            ),
                        ));
                    }
                }
            }
        }
    }
}

/// Every path between the store root and a v3 node must hold a group node.
///
/// Zarr v3 has no implicit groups, so each group must have a `zarr.json` of
/// its own. A node under a path that has none can still be read by a reader told
/// its path, which is how a `datasets[].path` reaches it, but a walk of the
/// hierarchy never finds it. Reported once per missing group, however many
/// nodes sit under it.
///
/// Only a gap counts, meaning a missing group with a node somewhere above it.
/// A directory holding several stores, at any depth, has nothing above them
/// and is not wrong for it. A v2 node is left alone, as this rule is not about
/// v2.
fn check_ancestor_groups(nodes: &BTreeMap<String, Node>, report: &mut Report) {
    let mut missing: BTreeMap<&str, &str> = BTreeMap::new();
    for (path, node) in nodes {
        if node.doc.get("zarr_format").and_then(Value::as_u64) != Some(3) {
            continue;
        }
        // Missing groups met on the way up, confirmed as gaps once a node
        // turns up above them.
        let mut pending: Vec<&str> = Vec::new();
        let mut ancestor = path.as_str();
        while !ancestor.is_empty() {
            ancestor = ancestor.rsplit_once('/').map_or("", |(head, _)| head);
            if nodes.contains_key(ancestor) {
                for gap in pending.drain(..) {
                    missing.entry(gap).or_insert(path.as_str());
                }
            } else if !ancestor.is_empty() {
                pending.push(ancestor);
            }
        }
    }
    for (group, below) in missing {
        report.diagnostics.push(Diagnostic::semantic(
            pointer_for(group),
            "ancestor-group-exists",
            format!(
                "{group:?} holds {below:?} but has no `zarr.json`, and a Zarr v3 \
                 group needs one of its own"
            ),
        ));
    }
}

/// Per-axis vector lengths in one transformation, a sequence's included.
///
/// A 0.6 dataset puts its scale inside a `sequence`, so the nesting has to be
/// followed or the check would pass by never looking.
fn scale_lengths(t: &Value) -> Vec<(&'static str, usize)> {
    let mut out = Vec::new();
    for (key, field) in [("scale", "scale"), ("translation", "translation")] {
        if let Some(v) = t.get(key).and_then(Value::as_array) {
            out.push((field, v.len()));
        }
    }
    for inner in t
        .get("transformations")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default()
    {
        out.extend(scale_lengths(inner));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put(at: &Path, doc: Value) {
        std::fs::create_dir_all(at).unwrap();
        std::fs::write(at.join("zarr.json"), doc.to_string()).unwrap();
    }

    fn group(ome: Value) -> Value {
        serde_json::json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": ome}})
    }

    /// A labels index and a plate name their groups by path. One that leads
    /// out of the store names nothing in it, whatever lies where it leads.
    #[test]
    fn a_name_that_leaves_the_store_is_not_a_group_in_it() {
        let dir = std::env::temp_dir().join(format!("petunia-walk-escape-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        put(&dir.join("outside"), group(serde_json::json!({"well": {"images": [{"path": "0"}]}})));
        let store = dir.join("store.ome.zarr");
        put(&store, group(serde_json::json!({"version": "0.5", "plate": {
            "columns": [{"name": "1"}], "rows": [{"name": "A"}],
            "wells": [{"path": "../outside", "rowIndex": 0, "columnIndex": 0}],
        }})));
        put(&store.join("labels"), group(serde_json::json!({"version": "0.5", "labels": ["../../outside"]})));
        let judged = judge_store(&store, None, Profile::Base);
        std::fs::remove_dir_all(&dir).unwrap();
        let rules: Vec<&str> = judged.unwrap().report.diagnostics.iter().map(|d| d.rule).collect();
        for rule in ["labels-group-exists", "plate-well-exists"] {
            assert!(rules.contains(&rule), "{rule} is not among {rules:?}");
        }
    }

    /// A link to a directory is followed, as a store or one of its groups may
    /// be kept elsewhere. A link back to a directory the walk is already in
    /// is not, so that each group of such a store is met once.
    #[cfg(unix)]
    #[test]
    fn a_link_is_followed_and_a_loop_of_links_is_not() {
        use std::os::unix::fs::symlink;

        let dir = std::env::temp_dir().join(format!("petunia-walk-links-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = dir.join("shelf/store.ome.zarr");
        put(&store, group(serde_json::json!({"version": "0.5", "labels": ["kept", "linked"]})));
        put(&store.join("kept"), group(serde_json::json!({"version": "0.5", "labels": []})));
        // A group kept outside the store, and three ways back to the root.
        put(&dir.join("elsewhere"), group(serde_json::json!({"version": "0.5", "labels": []})));
        symlink(dir.join("elsewhere"), store.join("linked")).unwrap();
        for name in ["up", "again", "once-more"] {
            symlink("..", store.join("kept").join(name)).unwrap();
        }
        symlink(&store, store.join("kept/whole")).unwrap();
        // And one to the directory the store is in, which holds no group
        // but the store's own.
        symlink(dir.join("shelf"), store.join("kept/shelf")).unwrap();
        // The store itself may be a link.
        symlink(&store, dir.join("alias.ome.zarr")).unwrap();

        let judged: Vec<_> = [&store, &dir.join("alias.ome.zarr")].map(|at| judge_store(at, None, Profile::Base)).into();
        std::fs::remove_dir_all(&dir).unwrap();
        for judged in judged {
            let judged = judged.unwrap();
            assert_eq!(judged.groups, 3, "the root, `kept` and `linked`");
            let rules: Vec<&str> = judged.report.diagnostics.iter().map(|d| d.rule).collect();
            assert!(!rules.contains(&"labels-group-exists"), "{rules:?}");
        }
    }

    #[test]
    fn a_node_key_is_recognised_and_a_chunk_key_is_not() {
        assert_eq!(split_node_key("zarr.json"), Some((String::new(), "zarr.json")));
        assert_eq!(
            split_node_key("labels/nuclei/zarr.json"),
            Some(("labels/nuclei".to_string(), "zarr.json"))
        );
        assert_eq!(split_node_key("0/c/0/0"), None);
        assert_eq!(split_node_key("0/0.0"), None);
    }

    /// A 0.6 dataset puts its scale inside a `sequence`, so a check that only
    /// looked at the outer object would pass by never looking.
    #[test]
    fn a_sequence_transformations_scale_is_still_measured() {
        let t: Value = serde_json::from_str(
            r#"{"type":"sequence","transformations":[
                 {"type":"scale","scale":[1,1,1]},
                 {"type":"translation","translation":[0,0,0]}]}"#,
        )
        .expect("parse");
        assert_eq!(
            scale_lengths(&t),
            [("scale", 3), ("translation", 3)]
        );
    }

    /// A v2 array splits its shape from its attributes, and both belong to one
    /// node. Taking whichever file was listed first made a `.zattrs` beside a
    /// `.zarray` look like a group of rank nothing, so every dataset path in a
    /// v2 store resolved to no array.
    #[test]
    fn a_v2_array_keeps_both_its_shape_and_its_attributes() {
        let node = node_from(vec![
            (".zattrs", serde_json::json!({"multiscales": []})),
            (".zarray", serde_json::json!({"shape": [1, 2, 3]})),
        ]);
        assert!(node.is_array);
        assert_eq!(node.rank, Some(3));
        assert!(node.doc.get("multiscales").is_some(), "{:?}", node.doc);
    }

    /// A v3 document is the whole node, and wins where both spellings are
    /// present.
    #[test]
    fn a_v3_document_wins_over_a_v2_marker_at_one_path() {
        let node = node_from(vec![
            (".zarray", serde_json::json!({"shape": [1, 2]})),
            ("zarr.json", serde_json::json!({"node_type": "array", "shape": [1, 2, 3]})),
        ]);
        assert_eq!(node.rank, Some(3));
    }

    /// A container group is not a broken document. Reading any attributes
    /// object as one would report every group in a collection as holding no
    /// OME-Zarr document, and `ome-ozx/test_001.ozx` has four such groups. Each
    /// level carries `_ARRAY_DIMENSIONS` and nothing else.
    #[test]
    fn a_group_without_ome_metadata_holds_no_document() {
        let empty = serde_json::json!({"zarr_format": 3, "node_type": "group",
            "attributes": {}});
        assert_eq!(ome_block(&empty), None);

        let xarray = serde_json::json!({"zarr_format": 3, "node_type": "group",
            "attributes": {"_ARRAY_DIMENSIONS": ["y", "x"]}});
        assert_eq!(ome_block(&xarray), None);

        // The `ome` key is the namespace, so what it holds is a document even
        // when what it holds is wrong.
        let named = serde_json::json!({"zarr_format": 3, "node_type": "group",
            "attributes": {"ome": {"version": "0.6"}}});
        assert_eq!(ome_block(&named), Some(serde_json::json!({"version": "0.6"})));

        // A document straight under `attributes`, as the spec's `well` stores
        // are written.
        let well = serde_json::json!({"attributes": {"well": {"images": []}}});
        assert!(ome_block(&well).is_some());

        // A bare 0.4 attributes file is the document itself.
        let bare = serde_json::json!({"multiscales": []});
        assert_eq!(ome_block(&bare), Some(bare.clone()));
    }

    /// A document that declares no kind fails `ome_zarr.schema`, whose every
    /// branch requires one. The specification's `scene_missing_scene` case is
    /// exactly this, and nothing else in the corpus can catch it.
    #[test]
    fn a_block_that_declares_no_kind_is_an_error() {
        let ome = serde_json::json!({"version": "0.6",
            "coordinateSystems": [{"name": "world", "axes": []}]});
        let mut report = Report::default();
        let kinds = judge_document(
            &ome,
            &NgffVersion::parse("0.6"),
            Profile::Base,
            "",
            &mut report,
        );
        assert!(kinds.is_empty());
        assert!(!report.is_valid(), "{:?}", report.diagnostics);
        assert_eq!(report.errors().next().unwrap().rule, "document-kind");
    }

    /// A `labels` group carries an index rather than a document to judge, and
    /// the index is checked against the store elsewhere. It still counts as a
    /// kind, or the rule above would reject a store petunia wrote itself.
    #[test]
    fn a_labels_index_is_a_kind_with_nothing_to_judge() {
        let ome = serde_json::json!({"version": "0.5", "labels": ["0"]});
        let mut report = Report::default();
        let kinds =
            judge_document(&ome, &NgffVersion::V05, Profile::Base, "", &mut report);
        assert_eq!(kinds, ["labels"]);
        assert!(report.diagnostics.is_empty(), "{:?}", report.diagnostics);
    }

    fn v3(node_type: &str) -> Node {
        Node {
            doc: serde_json::json!({"zarr_format": 3, "node_type": node_type}),
            is_array: node_type == "array",
            rank: None,
        }
    }

    /// An image under `label/` with no `label/zarr.json` is reported at
    /// `label`, once, however many levels sit beneath it, and a group two
    /// paths up is reported as well as the one above it.
    #[test]
    fn a_v3_node_under_a_path_with_no_group_is_reported() {
        let nodes: BTreeMap<String, Node> = [
            ("", v3("group")),
            ("0", v3("array")),
            ("label/0", v3("array")),
            ("label/1", v3("array")),
            ("a/b/0", v3("array")),
        ]
        .into_iter()
        .map(|(p, n)| (p.to_string(), n))
        .collect();
        let mut report = Report::default();
        check_ancestor_groups(&nodes, &mut report);
        let found: Vec<(&str, &str)> = report
            .diagnostics
            .iter()
            .map(|d| (d.pointer.as_str(), d.rule))
            .collect();
        assert_eq!(
            found,
            [
                ("/a", "ancestor-group-exists"),
                ("/a/b", "ancestor-group-exists"),
                ("/label", "ancestor-group-exists"),
            ]
        );
        assert!(report.is_valid() && !report.is_sound());
    }

    /// A slot that is a group satisfies the rule, folders holding stores at
    /// any depth have no node above them to make a gap, and a v2 node is left
    /// alone.
    #[test]
    fn explicit_groups_store_folders_and_v2_nodes_are_not_reported() {
        let nodes: BTreeMap<String, Node> = [
            ("one.ome.zarr", v3("group")),
            ("one.ome.zarr/label", v3("group")),
            ("one.ome.zarr/label/0", v3("array")),
            ("batch/two.ome.zarr", v3("group")),
            ("batch/two.ome.zarr/0", v3("array")),
            (
                "A/1",
                Node { doc: serde_json::json!({"well": {}}), is_array: false, rank: None },
            ),
        ]
        .into_iter()
        .map(|(p, n)| (p.to_string(), n))
        .collect();
        let mut report = Report::default();
        check_ancestor_groups(&nodes, &mut report);
        assert!(report.diagnostics.is_empty(), "{:?}", report.diagnostics);
    }
}
