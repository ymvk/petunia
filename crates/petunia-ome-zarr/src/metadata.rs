// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! NGFF metadata extraction.
//!
//! Three revisions of the model are read here, and the differences between
//! them are not all in the same place.
//!
//! The wrapper changed at 0.5. v0.4 keeps `multiscales` at the top of
//! `<root>/.zattrs` (Zarr v2) and repeats the version string inside each
//! multiscales item; v0.5 moved to Zarr v3, so the metadata is
//! `<root>/zarr.json` under `attributes.ome`, with a single required
//! `ome.version`. Both are loaded by trying each location in turn.
//!
//! The model changed at 0.6, released 2026. A multiscales item no
//! longer carries `axes` directly. It carries `coordinateSystems`, each a
//! *named* list of axes, and every dataset's transformation declares which
//! system it maps into (`output.name`). The system all the datasets agree on
//! is the image's "intrinsic" one, and its axes are what 0.4 / 0.5 would have
//! called `axes`. [`NgffVersion`] names the revision, and the 0.6 parser folds
//! the new shape back into the same [`Multiscale`] the rest of the crate
//! already reads, so nothing downstream learns that 0.6 exists.
//!
//! 0.6 spent long enough as a draft to be written three ways. The tagged
//! spelling is `0.6`, and `_version.schema` accepts `0.6rc0` alongside it; the
//! draft was also modelled as `0.6.dev4` by `ome-zarr-models-py`. All three read
//! as 0.6 here, because a store written against the draft is the same document
//! as one written against the release. See [`NgffVersion::parse`].

use std::fs;
use std::path::Path;

use petunia_core::{Error, Result};
use serde_json::Value;

mod hcs;
mod parse;
mod store;

pub use hcs::{AcquisitionInfo, PlateInfo, WellEntry, WellImage, WellInfo, load_plate, load_well};
pub use parse::{parse_multiscales, parse_petunia_properties};
pub use store::{LabelledImage, StoreContents, load_from_store};
pub(crate) use store::resolve_store;

/// One OME-Zarr multiscale image (may have multiple levels).
#[derive(Debug, Clone)]
pub struct Multiscale {
    /// The revision of the NGFF model this image was read as.
    ///
    /// Nothing downstream reads it, because the parsers normalise everything
    /// into the fields below. It is what the reader would report and what a
    /// round-trip would echo, so it is kept rather than discarded after
    /// dispatch.
    pub version: NgffVersion,
    /// Axis definitions in storage order, each `{name, type}` where `type` is
    /// one of `channel`, `space`, `time`.
    ///
    /// Under 0.6 these come from the *intrinsic* coordinate system (the one
    /// every dataset's transformation names as its `output`) rather than from
    /// an `axes` key, which 0.6 does not have. See [`Multiscale::systems`].
    pub axes: Vec<Axis>,
    /// The named coordinate systems a 0.6 multiscales item declares.
    ///
    /// Empty for 0.4 / 0.5, which have no such concept.
    pub systems: Vec<CoordinateSystem>,
    /// Transformations declared on the multiscales object itself, which v0.4 /
    /// v0.5 apply to every dataset in addition to that dataset's own.
    ///
    /// Composed by [`Multiscale::effective_transform`].
    ///
    /// Empty under 0.6, where the multiscales-level list means something else.
    /// There it maps between two *named* coordinate systems, one of which must
    /// be the intrinsic one, rather than adding another leg to the
    /// array-to-world chain. Folding it in would apply a registration transform
    /// as if it were a pixel size.
    pub transforms: Vec<CoordinateTransform>,
    /// Resolution-level datasets, coarsest to largest *if* the NGFF writer
    /// followed convention.
    ///
    /// This reader sorts by shape.
    pub datasets: Vec<Dataset>,
    /// Per-channel display metadata from the NGFF `omero.channels` block, when
    /// present.
    ///
    /// One entry per channel along the C axis; empty when the file has no `omero`
    /// block. Used by downstream consumers to apply per-channel windowing /
    /// colour LUTs instead of a buffer-wide auto-window.
    pub omero_channels: Vec<ChannelInfo>,
    /// Default rendering definitions from `omero.rdefs`.
    ///
    /// Mirrors the fields the spec defines today (`default_z`, `default_t`,
    /// `model`). Read when building the image's `default_plane`, to honour the
    /// writer's chosen default plane when the caller doesn't pin one.
    pub omero_rdefs: Option<RenderDefs>,
    /// Preserved ICC colour profile from the group's
    /// `attributes.petunia.icc_profile` (base64), if petunia's converter
    /// carried one across from the source slide.
    ///
    /// NGFF has no standard ICC slot; this is petunia's convention. `None` for
    /// stores without it.
    pub icc_profile: Option<Vec<u8>>,
    /// Source properties preserved under `attributes.petunia`, as
    /// `(key, value)` pairs (e.g. `("petunia.objective_power", "20")`).
    ///
    /// This is where metadata NGFF cannot express survives a conversion, above
    /// all the objective magnification, for which NGFF has no field of any
    /// kind. Empty for stores petunia didn't write. Physical pixel size is
    /// *not* taken from here when NGFF can express it; see
    /// [`parse_petunia_properties`] and [`Multiscale::is_bare_array`].
    pub petunia_properties: Vec<(String, String)>,
    /// The multiscale's own `name`, when the writer supplied one.
    ///
    /// NGFF puts it on the multiscales object; petunia surfaces it as the
    /// image's name.
    pub name: Option<String>,
    /// The image's role inside its container, one of `"pyramid"`, `"label"`,
    /// `"macro"` or `"thumbnail"`.
    ///
    /// NGFF has no concept of an associated image, since a label scan and a
    /// slide are both multiscales. petunia's converter therefore records the
    /// role it read from the source under `attributes.petunia.images`,
    /// positionally
    /// parallel to the `multiscales` list, so a conversion does not silently
    /// promote a barcode photo to a whole-slide pyramid on the way back in.
    /// `None` for stores petunia did not write, which then read as pyramids
    /// exactly as before.
    pub role: Option<String>,
    /// True when this "multiscale" was synthesised from a bare Zarr array
    /// rather than parsed from a real NGFF `multiscales` block.
    ///
    /// The flag changes exactly one thing, which is where the physical pixel
    /// size is read from. A bare array has no `coordinateTransformations` and
    /// no axis units, so there is no canonical home for a pixel size and the
    /// `attributes.petunia` bag is the only one. On a real NGFF store the
    /// opposite holds. The canonical scale is authoritative and the bag's copy
    /// is ignored, so a tool that crops or resamples the store, updating the
    /// scale and oblivious to a private bag, cannot be silently overridden by
    /// a stale value.
    ///
    /// One rule covers both formats. The canonical home wins wherever a
    /// canonical home exists.
    pub is_bare_array: bool,
}

impl Multiscale {
    /// Reduce one level's whole transform chain to a per-axis
    /// `world = scale * index + translation`, or `None` when the chain contains
    /// something that reduction cannot express.
    ///
    /// # Both transform lists are folded
    ///
    /// NGFF lets a `multiscales` object carry its own
    /// `coordinateTransformations` alongside each dataset's, and v0.4 and v0.5
    /// say the object-level list "are applied after" the per-dataset one (spec
    /// §"coordinateTransformations" metadata). Reading only the per-dataset
    /// half fails worse than reading nothing, because a store whose pixel size
    /// lives in a shared global `scale` opens successfully and reports a number
    /// off by exactly that factor. The fold therefore walks
    /// `dataset ++ multiscales`, in that order.
    ///
    /// # Why `None` rather than a partial answer
    ///
    /// A `rotation`, an `affine` and a 0.6 `byDimension` are not diagonal
    /// scales, and no per-axis micrometers-per-pixel can be extracted from one.
    /// Dropping the unrepresentable leg and reporting the rest would leave a
    /// plausible, wrong number. `None` propagates to an absent mpp, which is
    /// the same answer this crate gives for a unitless axis and for a bare
    /// array.
    pub fn effective_transform(&self, ds: &Dataset) -> Option<Vec<AxisTransform>> {
        crate::model::transform::reduce(
            self.axes.len(),
            ds.transforms.iter().chain(self.transforms.iter()),
        )
    }
}

/// One axis of a reduced transform chain, holding
/// `world = scale * index + translation`.
pub use crate::model::AxisTransform;

/// A named coordinate system, NGFF 0.6's replacement for a bare `axes` list.
///
/// A multiscales object declares one or more; the one every dataset's
/// transformation names as its `output` is the image's *intrinsic* system, and
/// its axes are the ones 0.4 / 0.5 would have written under `axes`.
pub use crate::model::CoordinateSystem;

/// One entry of an `axes` list.
pub use crate::model::Axis;

/// The revision of the OME-NGFF metadata model a store declares.
///
/// Kept as parsed rather than collapsed to a number, because the exact string
/// matters twice. Versions 0.1 to 0.3 have no `axes` at all, so the reader
/// infers them from the array's rank, and 0.6 has three strings in circulation
/// that name the same model.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum NgffVersion {
    /// 0.1 through 0.4, on Zarr v2, with `.zattrs` and the version inside
    /// each multiscales item.
    ///
    /// The string is retained because 0.1 to 0.3 predate `axes`.
    V04(String),
    /// 0.5, on Zarr v3, with `attributes.ome` and `ome.version == "0.5"`.
    ///
    /// What most of the ecosystem reads, and what petunia writes by default.
    V05,
    /// 0.6, holding whichever spelling the store used.
    ///
    /// Released as `0.6`, and `_version.schema` accepts `0.6rc0` beside it
    /// because the draft circulated under that name for a long time.
    /// `ome-zarr-models-py` modelled the same draft as `0.6.dev4`. A reader
    /// accepting only the tagged spelling would reject stores whose content is
    /// identical to the ones it accepts.
    V06(String),
    /// No version key anywhere, or a string this reader does not know.
    ///
    /// Carries what was found so an error can quote it.
    Unknown(Option<String>),
}

impl NgffVersion {
    /// Classify a version string.
    ///
    /// Unknown strings stay unknown. A `0.7` this reader has never seen is
    /// not treated as the newest revision it does know.
    pub fn parse(s: &str) -> NgffVersion {
        let v = s.trim();
        match v {
            "0.1" | "0.2" | "0.3" | "0.4" => NgffVersion::V04(v.to_string()),
            "0.5" => NgffVersion::V05,
            // `0.6`, `0.6rc0`, `0.6rc1`, `0.6.dev4`, ... - one revision,
            // several spellings, two of them blessed by the released
            // `_version.schema`. The prefix test keeps the pre-release names
            // readable now that the tag exists, since stores written during the
            // draft are still out there.
            _ if v == "0.6" || v.starts_with("0.6rc") || v.starts_with("0.6.dev") => {
                NgffVersion::V06(v.to_string())
            }
            _ => NgffVersion::Unknown(Some(v.to_string())),
        }
    }

    /// True when this is 0.6 in any of its spellings.
    pub fn is_v06(&self) -> bool {
        matches!(self, NgffVersion::V06(_))
    }

    /// The string the store carried, if it carried one.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            NgffVersion::V04(s) | NgffVersion::V06(s) => Some(s),
            NgffVersion::V05 => Some("0.5"),
            NgffVersion::Unknown(s) => s.as_deref(),
        }
    }
}

/// Read the version out of a group's attributes, wherever the revision in
/// question put it.
///
/// 0.5+ requires `attributes.ome.version` and that is checked first. 0.4 has no
/// single home, since the version rides inside each `multiscales` item and
/// inside `plate`, `well` and `image-label`, so those are consulted next. A
/// store with none of them is [`NgffVersion::Unknown`], which is not an error,
/// because the structure alone still tells the parsers what to do.
pub fn detect_version(root: &Value) -> NgffVersion {
    let probe = root
        .pointer("/attributes/ome/version")
        .or_else(|| root.pointer("/attributes/version"))
        .or_else(|| root.get("version"))
        .or_else(|| root.pointer("/multiscales/0/version"))
        .or_else(|| root.pointer("/plate/version"))
        .or_else(|| root.pointer("/well/version"))
        .or_else(|| root.pointer("/image-label/version"))
        .and_then(Value::as_str);
    match probe {
        Some(s) => NgffVersion::parse(s),
        None => NgffVersion::Unknown(None),
    }
}

/// Per-channel display metadata mirroring NGFF v0.4 / v0.5 `omero.channels`.
///
/// All fields are optional. Real-world fixtures range from minimal
/// `{label: "DAPI"}` entries up to fully populated
/// `{active, color, label, window {min,max,start,end}}` blocks. An
/// `Image` carrying `omero_channels` of length `n_channels` lines up
/// element-for-element with the channel axis of the underlying Zarr
/// array.
#[derive(Debug, Clone, Default)]
pub struct ChannelInfo {
    /// Human-readable channel label (e.g. `"DAPI"`, `"LaminB1"`).
    pub label: Option<String>,
    /// Display colour as `[R, G, B]` 0..=255, parsed from a 6-hex-
    /// digit string (`"FF0000"`).
    pub color: Option<[u8; 3]>,
    /// Display window. `start` / `end` are the soft min / max the
    /// renderer should map to 0 / 255; `min` / `max` are the hard
    /// data bounds the slider can reach.
    pub window: Option<ChannelWindow>,
    /// Whether the channel is active by default.
    ///
    /// Defaults to `true` when the field is absent.
    pub active: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct ChannelWindow {
    pub start: f64,
    pub end: f64,
    pub min: f64,
    pub max: f64,
}

/// Default rendering definitions from `omero.rdefs`.
#[derive(Debug, Clone, Default)]
pub struct RenderDefs {
    /// Default Z plane the writer recommends (0-based).
    ///
    /// When present, `Image::default_plane` returns this Z instead of the
    /// middle-Z fallback.
    pub default_z: Option<u32>,
    /// Default T plane.
    pub default_t: Option<u32>,
    /// Rendering model, either `"color"` (composite) or `"greyscale"`.
    pub model: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Dataset {
    /// Path within the Zarr store (e.g. `"0"`, `"1"`, ...).
    pub path: String,
    /// All `coordinateTransformations` declared on this level, in declaration
    /// order.
    ///
    /// Per the NGFF spec the transforms are applied in sequence to map array
    /// indices -> world coordinates. In practice WSI files carry one `scale`
    /// (and occasionally a `translation`); chained transforms are spec-legal
    /// but rare.
    pub transforms: Vec<CoordinateTransform>,
    /// Name of the coordinate system this level's transformation maps *into*
    /// (`coordinateTransformations[0].output.name`). 0.6 only; `None` for
    /// 0.4 / 0.5, where there is exactly one implicit target and no way to
    /// name it.
    pub output_system: Option<String>,
}

impl Dataset {
    /// First `scale` transform declared on this level, or `None`.
    ///
    /// Raw access to one leg of the chain, not the pixel size. It ignores any
    /// `translation` beside it, any `sequence` wrapping it, and the
    /// `coordinateTransformations` on the multiscales object above, which v0.4
    /// and v0.5 apply to every dataset as well. That last omission is why the
    /// warning is here. For a physical scale use
    /// [`Multiscale::effective_transform`], which composes all of that and
    /// answers `None` rather than guessing when it cannot.
    pub fn scale_vector(&self) -> Option<&[f64]> {
        self.transforms.iter().find_map(CoordinateTransform::scale_vector)
    }

    /// First `translation` transform on this level, or `None`.
    pub fn translation_vector(&self) -> Option<&[f64]> {
        self.transforms.iter().find_map(CoordinateTransform::translation_vector)
    }
}

/// One step in an NGFF `coordinateTransformations` list.
///
/// This is [`crate::model::Transform`], the full RFC-5 algebra, re-exported
/// under the name this crate has always used for it. Reading it is
/// [`serde`]'s job now rather than a hand-written match, so a revision that
/// adds a type costs a variant rather than a parser.
///
/// Only a *diagonal* chain reduces to a per-axis pixel size, and
/// [`Multiscale::effective_transform`] refuses a chain containing anything
/// else rather than folding in the legs that happened to be representable.
/// Which transforms are diagonal is decided by looking at their numbers, not
/// by their type (see [`crate::model::transform::diagonal_of`]).
pub use crate::model::Transform as CoordinateTransform;

/// Detect what kind of OME-NGFF container is rooted at `path`.
///
/// A single store might be a multiscales image, a plate, or a well (NGFF
/// defines all three at this layer).
///
/// Callers that don't know up front route off this and dispatch to the correct
/// API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NgffKind {
    /// `attributes.ome.multiscales`, or a top-level `multiscales` for v0.4,
    /// naming a single image.
    Image,
    /// `attributes.ome.plate`, an HCS plate whose wells are navigated to.
    Plate,
    /// `attributes.ome.well`, an HCS well whose fields are navigated to.
    Well,
}

pub fn detect_kind(root: &Path) -> Result<NgffKind> {
    let v = read_root_attrs(root)?;
    let ome = v.get("attributes").and_then(|a| a.get("ome")).cloned();
    let v04_root = if v.get("multiscales").is_some()
        || v.get("plate").is_some()
        || v.get("well").is_some()
    {
        Some(v.clone())
    } else {
        None
    };
    let probe = ome.unwrap_or(v04_root.unwrap_or(Value::Null));
    if probe.get("plate").is_some() {
        return Ok(NgffKind::Plate);
    }
    if probe.get("well").is_some() {
        return Ok(NgffKind::Well);
    }
    if probe.get("multiscales").is_some() {
        return Ok(NgffKind::Image);
    }
    Err(Error::InvalidFormat(format!(
        "no ome.plate / ome.well / ome.multiscales metadata under {root:?}"
    )))
}

fn read_root_attrs(root: &Path) -> Result<Value> {
    let zarr_json = root.join("zarr.json");
    if zarr_json.is_file() {
        let raw = fs::read_to_string(&zarr_json).map_err(Error::Io)?;
        return serde_json::from_str(&raw)
            .map_err(|e| Error::InvalidFormat(format!("zarr.json: {e}")));
    }
    let zattrs = root.join(".zattrs");
    if zattrs.is_file() {
        let raw = fs::read_to_string(&zattrs).map_err(Error::Io)?;
        return serde_json::from_str(&raw)
            .map_err(|e| Error::InvalidFormat(format!(".zattrs: {e}")));
    }
    // Common pitfall: caller passed a URL to a local-FS API. The
    // path string then literally contains the scheme (`s3://...`),
    // gets joined with `zarr.json`, and the resulting path doesn't
    // exist. Detect that case and route the user to `open_remote`.
    if names_a_url(&root.to_string_lossy()) {
        return Err(url_for_a_path(root));
    }
    Err(Error::InvalidFormat(format!(
        "no zarr.json or .zattrs in {root:?}"
    )))
}

/// Whether the text of a path is a URL's, as in `s3://bucket/a.ome.zarr`.
///
/// A drive is one letter and a scheme is more, so `C://slides/a.ome.zarr` is a
/// path.
pub(crate) fn names_a_url(path: &str) -> bool {
    path.split_once("://").is_some_and(|(scheme, _)| {
        scheme.len() > 1 && scheme.bytes().all(|b| b.is_ascii_alphanumeric() || b"+-.".contains(&b))
    })
}

/// The error for a URL given where the path of a local store belongs.
pub(crate) fn url_for_a_path(root: &Path) -> Error {
    Error::InvalidFormat(format!(
        "{root:?} looks like a URL - use `Scan::open_remote(url)` \
         (built with `--features remote`) instead of `Scan::open(path)`"
    ))
}

/// NGFF `image-label` metadata, saying what the integers in a label array
/// mean.
///
/// This is [`crate::model::label::ImageLabel`], re-exported under the name
/// this crate has used for it. Reading and writing go through the one
/// definition, so a label petunia writes is one petunia reads.
pub use crate::model::label::ImageLabel;

/// One `image-label.colors` entry.
pub use crate::model::label::LabelColor;

#[cfg(test)]
mod tests;
