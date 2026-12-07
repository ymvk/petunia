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

/// HCS plate metadata mirroring the NGFF `omero.plate` block.
///
/// A plate groups a 2-D array of *wells* (organised in `rows` x
/// `columns`) where each well group contains one or more *fields-
/// of-view* (each a regular multiscales image). The `wells` list
/// indexes into the row / column tables via `row_index` /
/// `column_index`; the `path` is the relative directory inside the
/// store, e.g. `"A/1"`.
#[derive(Debug, Clone, Default)]
pub struct PlateInfo {
    pub name: Option<String>,
    pub version: Option<String>,
    pub rows: Vec<String>,
    pub columns: Vec<String>,
    pub wells: Vec<WellEntry>,
    pub field_count: Option<u32>,
    pub acquisitions: Vec<AcquisitionInfo>,
}

#[derive(Debug, Clone)]
pub struct WellEntry {
    /// Path inside the store, e.g. `"A/1"`.
    pub path: String,
    pub row_index: u32,
    pub column_index: u32,
}

#[derive(Debug, Clone)]
pub struct AcquisitionInfo {
    pub id: u32,
    pub name: Option<String>,
    pub maximum_field_count: Option<u32>,
    pub description: Option<String>,
}

/// HCS well metadata mirroring the NGFF `omero.well` block.
///
/// Each entry in `images` points at a field-of-view subgroup (a regular
/// multiscales image) by relative path.
#[derive(Debug, Clone, Default)]
pub struct WellInfo {
    pub version: Option<String>,
    pub images: Vec<WellImage>,
}

#[derive(Debug, Clone)]
pub struct WellImage {
    /// Relative path inside the well group, typically `"0"`,
    /// `"1"`, etc.
    pub path: String,
    /// Acquisition ID this field belongs to (matches
    /// `PlateInfo::acquisitions[*].id`).
    ///
    /// `None` when the writer didn't pin one.
    pub acquisition: Option<u32>,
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
    let root_str = root.to_string_lossy();
    if root_str.contains("://") {
        return Err(Error::InvalidFormat(format!(
            "{root:?} looks like a URL - use `Scan::open_remote(url)` \
             (built with `--features remote`) instead of `Scan::open(path)`"
        )));
    }
    Err(Error::InvalidFormat(format!(
        "no zarr.json or .zattrs in {root:?}"
    )))
}

/// Load the `omero.plate` block from a plate root.
///
/// Returns `InvalidFormat` if the path doesn't have plate metadata.
pub fn load_plate(root: &Path) -> Result<PlateInfo> {
    let v = read_root_attrs(root)?;
    // v0.5: attributes.ome.plate. v0.4: top-level plate.
    let plate = v
        .get("attributes")
        .and_then(|a| a.get("ome"))
        .and_then(|o| o.get("plate"))
        .or_else(|| v.get("plate"))
        .ok_or_else(|| Error::InvalidFormat(format!("no ome.plate at {root:?}")))?;
    Ok(parse_plate(plate))
}

/// Load the `omero.well` block from a well group root.
pub fn load_well(root: &Path) -> Result<WellInfo> {
    let v = read_root_attrs(root)?;
    let well = v
        .get("attributes")
        .and_then(|a| a.get("ome"))
        .and_then(|o| o.get("well"))
        .or_else(|| v.get("well"))
        .ok_or_else(|| Error::InvalidFormat(format!("no ome.well at {root:?}")))?;
    Ok(parse_well(well))
}

fn parse_plate(v: &Value) -> PlateInfo {
    let name = v
        .get("name")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    let version = v
        .get("version")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    let rows = v
        .get("rows")
        .and_then(|x| x.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|r| r.get("name").and_then(|n| n.as_str()).map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let columns = v
        .get("columns")
        .and_then(|x| x.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|c| c.get("name").and_then(|n| n.as_str()).map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let wells = v
        .get("wells")
        .and_then(|x| x.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|w| {
                    let path = w.get("path")?.as_str()?.to_string();
                    let row_index = w.get("rowIndex")?.as_u64()? as u32;
                    let column_index = w.get("columnIndex")?.as_u64()? as u32;
                    Some(WellEntry {
                        path,
                        row_index,
                        column_index,
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let field_count = v
        .get("field_count")
        .and_then(|x| x.as_u64())
        .map(|n| n as u32);
    let acquisitions = v
        .get("acquisitions")
        .and_then(|x| x.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|a| {
                    let id = a.get("id")?.as_u64()? as u32;
                    Some(AcquisitionInfo {
                        id,
                        name: a.get("name").and_then(|n| n.as_str()).map(|s| s.to_string()),
                        maximum_field_count: a
                            .get("maximumfieldcount")
                            .or_else(|| a.get("maximumFieldCount"))
                            .and_then(|n| n.as_u64())
                            .map(|n| n as u32),
                        description: a
                            .get("description")
                            .and_then(|n| n.as_str())
                            .map(|s| s.to_string()),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    PlateInfo {
        name,
        version,
        rows,
        columns,
        wells,
        field_count,
        acquisitions,
    }
}

fn parse_well(v: &Value) -> WellInfo {
    let version = v
        .get("version")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    let images = v
        .get("images")
        .and_then(|x| x.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|img| {
                    let path = img.get("path")?.as_str()?.to_string();
                    let acquisition = img
                        .get("acquisition")
                        .and_then(|a| a.as_u64())
                        .map(|n| n as u32);
                    Some(WellImage { path, acquisition })
                })
                .collect()
        })
        .unwrap_or_default();
    WellInfo { version, images }
}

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
    let labels = if images.iter().all(|m| m.is_bare_array) {
        Vec::new()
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
    Ok(StoreContents { images, labels })
}

pub fn load_from_store(root: &Path) -> Result<StoreContents> {
    let mut fetch = |key: &str| fs::read(root.join(key)).ok();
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
pub(crate) fn resolve_root(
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

/// NGFF `image-label` metadata, saying what the integers in a label array
/// mean.
///
/// This is [`crate::model::label::ImageLabel`], re-exported under the name
/// this crate has used for it. Reading and writing go through the one
/// definition, so a label petunia writes is one petunia reads.
pub use crate::model::label::ImageLabel;

/// One `image-label.colors` entry.
pub use crate::model::label::LabelColor;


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
pub(crate) fn resolve_labels(
    fetch: &mut dyn FnMut(&str) -> Option<Vec<u8>>,
    keys: &[&'static str],
) -> Vec<LabelledImage> {
    let Some((_, group)) = group_attrs(&mut |key| fetch(&format!("labels/{key}")), keys) else {
        return Vec::new();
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

    let mut out = Vec::new();
    for name in names {
        let prefix = format!("labels/{}", name.trim_matches('/'));
        let Some((_, v)) = group_attrs(&mut |key| fetch(&format!("{prefix}/{key}")), keys) else {
            continue; // A declared-but-absent label is skipped, not fatal.
        };
        let label = parse_image_label(&v).unwrap_or_default();
        let Some(mut ms) = extract_multiscales_from_root(&v) else {
            continue;
        };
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
    out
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

/// A bare Zarr v2 array - `.zarray` at the store root, no OME metadata.
///
/// The v3 sibling of this is [`extract_bare_array`]; v2 keeps its shape in
/// `.zarray` and has no `dimension_names`, so the rank alone names the axes,
/// which is exactly the fallback v3 uses when the names are absent.
fn extract_bare_array_v2(v: &Value) -> Option<Multiscale> {
    if v.get("zarr_format").and_then(Value::as_u64) != Some(2) {
        return None;
    }
    let rank = v.get("shape").and_then(Value::as_array)?.len();
    let names: Vec<String> = match rank {
        2 => vec!["y".into(), "x".into()],
        3 => vec!["c".into(), "y".into(), "x".into()],
        _ => return None,
    };
    let axes = names
        .into_iter()
        .map(|name| {
            let axis_type = match name.as_str() {
                "c" => "channel",
                "t" => "time",
                _ => "space",
            };
            Axis::new(name, axis_type)
        })
        .collect();
    Some(Multiscale {
        // A bare array carries no OME group, so there is no version to read and
        // none is invented.
        version: NgffVersion::Unknown(None),
        axes,
        systems: Vec::new(),
        transforms: Vec::new(),
        datasets: vec![Dataset {
            path: String::new(),
            transforms: Vec::new(),
            output_system: None,
        }],
        name: None,
        role: None,
        omero_channels: Vec::new(),
        omero_rdefs: None,
        icc_profile: None,
        petunia_properties: Vec::new(),
        is_bare_array: true,
    })
}

/// Same as [`load_from_store`] but driven off raw JSON values already read by
/// the caller.
///
/// Used by the remote-storage path where the root metadata comes from an
/// `OpendalStore::get` rather than `std::fs`.
pub fn parse_multiscales(json: &Value) -> Option<Vec<Multiscale>> {
    extract_multiscales_from_root(json)
}

/// Synthesise a single-level [`Multiscale`] from a bare Zarr v3 array's
/// `zarr.json`, a store with no OME group and no `multiscales` block at all.
///
/// petunia writes these (`convert` to a plain `.zarr`) because a bare chunked
/// array is what much downstream spatial-biology tooling wants. Reading one
/// back is what makes that a format rather than a one-way export. The physical
/// pixel size petunia put in `attributes.petunia` comes home, and the store is
/// usable with `Target::Mpp` like any other slide.
///
/// Axis names come from Zarr v3's native `dimension_names`, which xarray also
/// reads, so no custom axis convention is invented. When they are absent the
/// rank alone decides, with 2-D read as `(y, x)` and 3-D as `(c, y, x)`,
/// matching what petunia's own writer emits.
fn extract_bare_array(v: &Value) -> Option<Multiscale> {
    if v.get("node_type").and_then(Value::as_str) != Some("array") {
        return None;
    }
    let rank = v.get("shape").and_then(Value::as_array)?.len();

    let names: Vec<String> = match v.get("dimension_names").and_then(Value::as_array) {
        Some(dn) if dn.len() == rank => dn
            .iter()
            .enumerate()
            .map(|(i, n)| {
                n.as_str()
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("dim_{i}"))
            })
            .collect(),
        _ => match rank {
            2 => vec!["y".into(), "x".into()],
            3 => vec!["c".into(), "y".into(), "x".into()],
            _ => return None,
        },
    };

    let axes = names
        .into_iter()
        .map(|name| {
            let axis_type = match name.as_str() {
                "x" | "y" | "z" => "space",
                "c" => "channel",
                "t" => "time",
                _ => "space",
            };
            Axis::new(name, axis_type)
        })
        .collect();

    Some(Multiscale {
        version: NgffVersion::Unknown(None),
        axes,
        systems: Vec::new(),
        transforms: Vec::new(),
        // The array *is* the level, at the store root.
        datasets: vec![Dataset {
            path: String::new(),
            transforms: Vec::new(),
            output_system: None,
        }],
        name: None,
        role: None,
        omero_channels: Vec::new(),
        omero_rdefs: None,
        icc_profile: None,
        petunia_properties: Vec::new(),
        is_bare_array: true,
    })
}

fn extract_multiscales_from_root(v: &Value) -> Option<Vec<Multiscale>> {
    // `attributes.ome.multiscales` (0.5 and 0.6) first, then the v0.4
    // `.zattrs` shape, then a bare array with no OME metadata at all. The
    // version string routes *within* the first branch; it does not choose
    // between them, because the wrapper is observable and a version key is not
    // guaranteed to be present.
    let version = detect_version(v);
    let mut ms = extract_ome(v, &version)
        .filter(|m| !m.is_empty())
        .or_else(|| extract_v04(v, &version).filter(|m| !m.is_empty()))
        .or_else(|| extract_bare_array(v).map(|m| vec![m]))?;
    // Attach the group-level preserved ICC profile and property bag (both
    // petunia conventions) to every multiscale parsed from this root.
    if let Some(icc) = parse_icc_from_root(v) {
        for m in &mut ms {
            m.icc_profile = Some(icc.clone());
        }
    }
    let petunia_properties = parse_petunia_properties(v);
    if !petunia_properties.is_empty() {
        for m in &mut ms {
            m.petunia_properties = petunia_properties.clone();
        }
    }
    // Roles ride in petunia's own namespace, positionally parallel to the
    // multiscales list. A store with fewer role entries than multiscales (or
    // none at all) simply leaves the rest `None`; the field is a hint, and a
    // mismatched or absent one must never make a readable store unreadable.
    for (m, role) in ms.iter_mut().zip(parse_image_roles(v)) {
        m.role = role;
    }
    Some(ms)
}

/// `attributes.petunia.images[i].role` for each multiscale, in order.
fn parse_image_roles(root: &Value) -> Vec<Option<String>> {
    let Some(block) = parse_petunia_block(root) else {
        return Vec::new();
    };
    let Some(arr) = block.get("images").and_then(Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .map(|e| {
            e.get("role")
                .and_then(Value::as_str)
                .map(str::to_ascii_lowercase)
        })
        .collect()
}

/// The `attributes.petunia` block (v0.5) or `petunia` block (v0.4), petunia's
/// own namespace, which its converter writes and other NGFF readers ignore
/// (the spec requires unknown keys be passed over).
///
/// It is the *only* home for metadata NGFF cannot express, chiefly
/// `petunia.objective_power`, since NGFF has no instrument or objective block
/// at all. Nothing NGFF *can* express is read from it. Physical pixel size
/// always comes from the canonical `coordinateTransformations` scale plus the
/// axis unit. A tool that crops or
/// resamples a store will correctly update the NGFF scale and has no way to
/// know this private bag exists, so letting a stale bag override the canonical
/// scale would silently defeat a correct edit. See
/// [`crate::scan::build_root_metadata`].
fn parse_petunia_block(root: &Value) -> Option<&serde_json::Map<String, Value>> {
    root.get("attributes")
        .and_then(|a| a.get("petunia"))
        .or_else(|| root.get("petunia"))?
        .as_object()
}

/// String-valued entries of the petunia block, minus `icc_profile` (which is
/// base64 pixel-adjacent data, surfaced separately as each multiscale's ICC
/// profile, not a property).
pub fn parse_petunia_properties(root: &Value) -> Vec<(String, String)> {
    let Some(block) = parse_petunia_block(root) else {
        return Vec::new();
    };
    block
        .iter()
        .filter(|(k, _)| k.as_str() != "icc_profile")
        .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
        .collect()
}

/// Decode the ICC profile petunia's converter preserves under
/// `attributes.petunia.icc_profile` (v0.5) / `petunia.icc_profile` (v0.4),
/// base64.
///
/// `None` when absent or undecodable.
fn parse_icc_from_root(root: &Value) -> Option<Vec<u8>> {
    use base64::Engine;
    let b64 = parse_petunia_block(root)?.get("icc_profile")?.as_str()?;
    base64::engine::general_purpose::STANDARD.decode(b64).ok()
}

fn extract_v04(root: &Value, version: &NgffVersion) -> Option<Vec<Multiscale>> {
    let arr = root.get("multiscales")?.as_array()?;
    let omero = root.get("omero");
    Some(
        arr.iter()
            .filter_map(|v| parse_multiscale(v, omero, version))
            .collect(),
    )
}

/// `attributes.ome.multiscales`, read for 0.5 and 0.6 alike, since
/// both put the block in the same place and differ only in what is inside it.
fn extract_ome(root: &Value, version: &NgffVersion) -> Option<Vec<Multiscale>> {
    let ome = root.get("attributes")?.get("ome")?;
    let arr = ome.get("multiscales")?.as_array()?;
    let omero = ome.get("omero");
    Some(
        arr.iter()
            .filter_map(|v| parse_multiscale(v, omero, version))
            .collect(),
    )
}

/// One multiscales item, routed to the parser for its model.
///
/// The declared version decides, but the *structure* gets the casting vote.
/// `coordinateSystems` exists only in 0.6 and `axes` only outside it, so a
/// store that carries the new shape under an old (or absent) version string
/// still reads correctly. Dispatching on the string alone would turn one
/// missing key into "this file has no axes".
fn parse_multiscale(v: &Value, omero: Option<&Value>, version: &NgffVersion) -> Option<Multiscale> {
    let looks_v06 = v.get("coordinateSystems").is_some();
    if looks_v06 || (version.is_v06() && v.get("axes").is_none()) {
        return parse_multiscale_v06(v, omero, version);
    }
    parse_multiscale_v04(v, omero, version)
}

/// The NGFF 0.6 parser, where axes live inside a *named* coordinate system and
/// every dataset says which one it maps into.
///
/// Resolving that name is the whole job. The system all datasets agree on is
/// the "intrinsic" one and its axes are this image's axes. When the name does
/// not resolve, a lone declared system is taken as intrinsic, since the spec
/// requires the datasets to reference it and there is nothing else it could
/// be, and anything more ambiguous is refused. Guessing an axis list is no
/// smaller an error than refusing one, because it decides which array
/// dimension is `c` and which is `z`.
fn parse_multiscale_v06(
    v: &Value,
    omero: Option<&Value>,
    version: &NgffVersion,
) -> Option<Multiscale> {
    let systems: Vec<CoordinateSystem> = v
        .get("coordinateSystems")?
        .as_array()?
        .iter()
        .filter_map(parse_coordinate_system)
        .collect();
    let datasets: Vec<Dataset> = v
        .get("datasets")?
        .as_array()?
        .iter()
        .filter_map(parse_dataset)
        .collect();

    // With exactly one declared system there is nothing to resolve: the spec
    // requires every dataset to reference the intrinsic one, so a lone system
    // *is* it, whatever a transformation's `output` happens to say. Two or more
    // and an unmatched name means the document does not identify its own
    // intrinsic system, which is refused rather than guessed at.
    let lone_system = match systems.as_slice() {
        [only] => Some(only),
        _ => None,
    };
    let intrinsic = datasets
        .iter()
        .find_map(|d| d.output_system.as_deref())
        .and_then(|name| systems.iter().find(|s| s.name == name))
        .or(lone_system)?;
    let axes = intrinsic.axes.clone();

    Some(Multiscale {
        version: version.clone(),
        axes,
        systems,
        // Deliberately not carried across: see `Multiscale::transforms`. In 0.6
        // this list maps one *named* system to another, so composing it into
        // the array-to-intrinsic chain would apply a registration as a scale.
        transforms: Vec::new(),
        datasets,
        name: v.get("name").and_then(|x| x.as_str()).map(str::to_string),
        role: None,
        icc_profile: None,
        petunia_properties: Vec::new(),
        is_bare_array: false,
        omero_channels: parse_omero_channels(omero),
        omero_rdefs: omero.and_then(|o| o.get("rdefs")).and_then(parse_rdefs),
    })
}

fn parse_coordinate_system(v: &Value) -> Option<CoordinateSystem> {
    Some(CoordinateSystem {
        name: v.get("name")?.as_str()?.to_string(),
        axes: v
            .get("axes")?
            .as_array()?
            .iter()
            .filter_map(parse_axis)
            .collect(),
        extra: serde_json::Map::new(),
    })
}

fn parse_omero_channels(omero: Option<&Value>) -> Vec<ChannelInfo> {
    omero
        .and_then(|o| o.get("channels"))
        .and_then(|c| c.as_array())
        .map(|arr| arr.iter().filter_map(parse_channel).collect())
        .unwrap_or_default()
}

fn parse_multiscale_v04(
    v: &Value,
    omero: Option<&Value>,
    version: &NgffVersion,
) -> Option<Multiscale> {
    // NGFF v0.4+ declares per-axis metadata under `axes`. v0.1 / v0.2
    // / v0.3 omit the `axes` array entirely - the axes are *implicit*
    // and inferred from the array rank (the suffix of "tczyx" of the
    // appropriate length, e.g. rank 5 -> tczyx, rank 2 -> yx). We
    // surface an empty list here when `axes` is absent and let
    // `Level::open` fill in the implicit axes once it knows the
    // underlying array's shape.
    let axes = v
        .get("axes")
        .and_then(|x| x.as_array())
        .map(|arr| arr.iter().filter_map(parse_axis).collect::<Vec<_>>())
        .unwrap_or_default();
    let datasets = v
        .get("datasets")?
        .as_array()?
        .iter()
        .filter_map(parse_dataset)
        .collect::<Vec<_>>();
    // The multiscales-level list, which the spec says applies to every dataset
    // "after" that dataset's own. Reading it is what keeps a store whose pixel
    // size lives in one shared `scale` from opening with an mpp off by exactly
    // that factor.
    let transforms = v
        .get("coordinateTransformations")
        .and_then(|x| x.as_array())
        .map(|arr| arr.iter().filter_map(parse_transform).collect())
        .unwrap_or_default();
    let omero_rdefs = omero.and_then(|o| o.get("rdefs")).and_then(parse_rdefs);
    Some(Multiscale {
        version: version.clone(),
        axes,
        systems: Vec::new(),
        transforms,
        datasets,
        name: v.get("name").and_then(|x| x.as_str()).map(str::to_string),
        // All three set from the group root by `extract_multiscales_from_root` -
        // this per-multiscale parse doesn't see the root-level petunia block.
        role: None,
        icc_profile: None,
        petunia_properties: Vec::new(),
        is_bare_array: false,
        omero_channels: parse_omero_channels(omero),
        omero_rdefs,
    })
}

fn parse_channel(v: &Value) -> Option<ChannelInfo> {
    // Spec allows minimal entries (just a `label`); accept anything
    // that's an object. Bail only if the value isn't an object at
    // all (e.g. `null` / array - non-spec-compliant writers).
    if !v.is_object() {
        return None;
    }
    let label = v
        .get("label")
        .and_then(|x| match x {
            Value::String(s) => Some(s.clone()),
            // Some writers emit numeric labels. Stringify them so the
            // field stays useful for display.
            Value::Number(n) => Some(n.to_string()),
            _ => None,
        });
    let color = v
        .get("color")
        .and_then(|x| x.as_str())
        .and_then(parse_hex_color);
    let window = v.get("window").and_then(parse_window);
    let active = v
        .get("active")
        .and_then(|x| x.as_bool())
        .unwrap_or(true);
    Some(ChannelInfo {
        label,
        color,
        window,
        active,
    })
}

fn parse_window(v: &Value) -> Option<ChannelWindow> {
    let obj = v.as_object()?;
    let start = obj.get("start").and_then(|x| x.as_f64()).unwrap_or(0.0);
    let end = obj.get("end").and_then(|x| x.as_f64()).unwrap_or(1.0);
    let min = obj.get("min").and_then(|x| x.as_f64()).unwrap_or(start);
    let max = obj.get("max").and_then(|x| x.as_f64()).unwrap_or(end);
    Some(ChannelWindow { start, end, min, max })
}

fn parse_rdefs(v: &Value) -> Option<RenderDefs> {
    if !v.is_object() {
        return None;
    }
    Some(RenderDefs {
        default_z: v
            .get("defaultZ")
            .and_then(|x| x.as_u64())
            .map(|n| n as u32),
        default_t: v
            .get("defaultT")
            .and_then(|x| x.as_u64())
            .map(|n| n as u32),
        model: v
            .get("model")
            .and_then(|x| x.as_str())
            .map(|s| s.to_string()),
    })
}

/// Parse a 6-hex-digit colour (`"FF0000"`) into `[R, G, B]`.
///
/// Accepts an optional leading `#`. Returns `None` if any digit isn't valid
/// hex.
fn parse_hex_color(s: &str) -> Option<[u8; 3]> {
    let s = s.strip_prefix('#').unwrap_or(s);
    // Six bytes that are not six ASCII characters cannot be cut in pairs.
    if s.len() != 6 || !s.is_ascii() {
        return None;
    }
    let r = u8::from_str_radix(&s[0..2], 16).ok()?;
    let g = u8::from_str_radix(&s[2..4], 16).ok()?;
    let b = u8::from_str_radix(&s[4..6], 16).ok()?;
    Some([r, g, b])
}

/// One `axes` entry, deserialised.
///
/// `name` is the only required field, so `None` means the entry has no usable
/// name. Absent `type` stays absent rather than being defaulted to `space`.
/// See [`Axis::is_spatial`] for where that reading is applied instead.
fn parse_axis(v: &Value) -> Option<Axis> {
    serde_json::from_value(v.clone()).ok()
}

fn parse_dataset(v: &Value) -> Option<Dataset> {
    let path = v.get("path")?.as_str()?.to_string();
    let raw = v
        .get("coordinateTransformations")
        .and_then(|x| x.as_array())
        .map(Vec::as_slice)
        .unwrap_or_default();
    let transforms = raw.iter().filter_map(parse_transform).collect();
    // 0.6 names the target coordinate system on the transformation itself.
    // 0.4 / 0.5 have no `output` at all, so this stays `None` and the intrinsic
    // system is implicit.
    //
    // Two spellings are accepted. The schema says `output` is an object with a
    // `name`; the specification's *own* `tests/zarr/**` stores write it as a
    // bare string. Both name the same coordinate system unambiguously, and a
    // reader that took only the blessed form would fail on files shipped by the
    // spec repository itself. This is not a guess about meaning - it is one
    // spelling of an unambiguous reference.
    let output_system = raw
        .iter()
        .find_map(|t| {
            let out = t.get("output")?;
            out.as_str().or_else(|| out.get("name")?.as_str())
        })
        .map(str::to_string);
    Some(Dataset { path, transforms, output_system })
}

/// One `coordinateTransformations` entry, deserialised.
///
/// A transformation whose `type` this build does not model deserialises as
/// [`crate::model::TransformKind::Unknown`] rather than failing, so a document
/// carrying one still reads. `None` here means the entry was not an object at
/// all (malformed rather than merely unfamiliar), and the caller reports it.
fn parse_transform(v: &Value) -> Option<CoordinateTransform> {
    serde_json::from_value(v.clone()).ok()
}

#[cfg(test)]
mod root_tests {
    use super::*;
    use std::collections::HashMap;

    /// A colour is six hex digits. Six bytes that are fewer characters are
    /// no colour, and are not cut between the bytes of one.
    #[test]
    fn a_colour_that_is_not_six_hex_digits_is_no_colour() {
        assert_eq!(parse_hex_color("FF8000"), Some([255, 128, 0]));
        assert_eq!(parse_hex_color("#00ff7F"), Some([0, 255, 127]));
        for bad in ["\u{e9}\u{e9}\u{e9}", "F\u{20ac}00", "\u{1F600}00", "GG0000", "FFF", ""] {
            assert_eq!(parse_hex_color(bad), None, "{bad:?}");
        }
    }

    /// A store as a key -> bytes map, which is all `resolve_root` asks for.
    fn store(entries: &[(&str, &str)]) -> HashMap<String, Vec<u8>> {
        entries
            .iter()
            .map(|(k, v)| (k.to_string(), v.as_bytes().to_vec()))
            .collect()
    }

    fn resolve(map: &HashMap<String, Vec<u8>>) -> std::result::Result<Vec<Multiscale>, String> {
        let mut fetch = |key: &str| map.get(key).cloned();
        resolve_root(&mut fetch)
    }

    const SERIES_ATTRS: &str = r#"{"multiscales":[{"axes":[{"name":"y","type":"space"},
        {"name":"x","type":"space"}],"datasets":[{"path":"0"},{"path":"1"}]}]}"#;

    /// A root that is a *collection*, with its images one level down, which
    /// is the shape an IDR store takes.
    #[test]
    fn a_bioformats2raw_root_resolves_its_series() {
        let map = store(&[
            (".zattrs", r#"{"bioformats2raw.layout":3}"#),
            ("0/.zattrs", SERIES_ATTRS),
            ("1/.zattrs", SERIES_ATTRS),
        ]);
        let ms = resolve(&map).expect("collection resolves");
        assert_eq!(ms.len(), 2, "one multiscale per series group");
    }

    /// A series names its levels relative to itself, so without the rewrite
    /// every series would open series 0's arrays.
    #[test]
    fn series_dataset_paths_are_rewritten_to_be_root_relative() {
        let map = store(&[
            (".zattrs", r#"{"bioformats2raw.layout":3}"#),
            ("0/.zattrs", SERIES_ATTRS),
            ("1/.zattrs", SERIES_ATTRS),
        ]);
        let ms = resolve(&map).unwrap();
        let paths: Vec<&str> = ms
            .iter()
            .flat_map(|m| m.datasets.iter().map(|d| d.path.as_str()))
            .collect();
        assert_eq!(paths, vec!["0/0", "0/1", "1/0", "1/1"]);
    }

    /// Series stop at the first gap, and the OME-XML supplies the names.
    #[test]
    fn series_names_come_from_the_ome_xml_and_probing_stops_at_a_gap() {
        let map = store(&[
            (".zattrs", r#"{"bioformats2raw.layout":3}"#),
            (
                "OME/METADATA.ome.xml",
                r#"<OME><Image ID="Image:0" Name="first.ome.zarr"></Image>
                   <Image ID="Image:1" Name="second.ome.zarr"></Image></OME>"#,
            ),
            ("0/.zattrs", SERIES_ATTRS),
            // No `1/.zattrs`: the XML claims two, the store has one.
        ]);
        let ms = resolve(&map).unwrap();
        assert_eq!(ms.len(), 1, "a missing series ends the walk, it is not faked");
        assert_eq!(ms[0].name.as_deref(), Some("first.ome.zarr"));
    }

    /// A bare Zarr v2 array, which is readable without being an OME store.
    #[test]
    fn a_bare_zarr_v2_array_at_the_root_is_one_level() {
        let map = store(&[(
            ".zarray",
            r#"{"zarr_format":2,"shape":[8,8],"chunks":[4,4],"dtype":"|u1"}"#,
        )]);
        let ms = resolve(&map).expect("bare v2 array resolves");
        assert_eq!(ms.len(), 1);
        assert!(ms[0].is_bare_array);
        assert_eq!(ms[0].datasets[0].path, "", "the array is the store root");
    }

    /// `ome.series` names the series groups outright, so a collection whose
    /// groups are *not* `0..n-1` resolves. Neither the OME-XML count nor the
    /// probe can do that, since both assume consecutive integers.
    #[test]
    fn ome_series_names_the_series_groups() {
        let map = store(&[
            (
                "zarr.json",
                r#"{"attributes":{"ome":{"version":"0.5","bioformats2raw.layout":3}}}"#,
            ),
            (
                "OME/zarr.json",
                r#"{"attributes":{"ome":{"version":"0.5","series":["A","B"]}}}"#,
            ),
            ("A/.zattrs", SERIES_ATTRS),
            ("B/.zattrs", SERIES_ATTRS),
        ]);
        let ms = resolve(&map).expect("collection resolves off ome.series");
        assert_eq!(ms.len(), 2);
        let paths: Vec<&str> = ms
            .iter()
            .flat_map(|m| m.datasets.iter().map(|d| d.path.as_str()))
            .collect();
        assert_eq!(paths, vec!["A/0", "A/1", "B/0", "B/1"]);
    }

    /// A 0.4 collection has no `OME/zarr.json`, so the XML-and-probe path has
    /// to keep working unchanged.
    #[test]
    fn a_collection_without_ome_series_still_probes() {
        let map = store(&[
            (".zattrs", r#"{"bioformats2raw.layout":3}"#),
            ("0/.zattrs", SERIES_ATTRS),
            ("1/.zattrs", SERIES_ATTRS),
        ]);
        assert_eq!(resolve(&map).unwrap().len(), 2);
    }

    /// The error has to say which of the two failures happened, because the
    /// message it replaced said "absent" for a root that was present and fine.
    #[test]
    fn the_error_distinguishes_an_absent_root_from_an_unusable_one() {
        let empty = store(&[]);
        assert!(
            resolve(&empty).unwrap_err().contains("no zarr.json"),
            "nothing at the root"
        );

        let present = store(&[(".zattrs", r#"{"omero":{"channels":[]}}"#)]);
        let err = resolve(&present).unwrap_err();
        assert!(
            err.contains("present but declares no `multiscales`"),
            "a root that exists and simply is not an image: {err}"
        );
    }
}

#[cfg(test)]
mod version_tests {
    use super::*;

    /// 0.6 is spelled three ways by the authorities that model it,
    /// and a store written against either is the same store.
    ///
    /// Reading one and rejecting the other would split the draft in half.
    #[test]
    fn the_contested_0_6_spellings_are_one_draft() {
        for s in ["0.6", "0.6rc0", "0.6rc1", "0.6.dev4", "0.6.dev12"] {
            assert!(
                NgffVersion::parse(s).is_v06(),
                "{s} should read as 0.6"
            );
        }
        assert_eq!(NgffVersion::parse("0.6rc0").as_str(), Some("0.6rc0"));
        assert_eq!(NgffVersion::parse("0.6.dev4").as_str(), Some("0.6.dev4"));
    }

    /// An unknown version stays unknown.
    ///
    /// Rounding a future 0.7 up to "the newest model I know" is how a reader
    /// silently misparses the next revision instead of saying it cannot read
    /// it.
    #[test]
    fn released_versions_map_exactly_and_unknown_ones_stay_unknown() {
        assert_eq!(NgffVersion::parse("0.4"), NgffVersion::V04("0.4".into()));
        assert_eq!(NgffVersion::parse("0.1"), NgffVersion::V04("0.1".into()));
        assert_eq!(NgffVersion::parse("0.5"), NgffVersion::V05);
        assert!(matches!(NgffVersion::parse("0.7"), NgffVersion::Unknown(_)));
        assert!(!NgffVersion::parse("0.7").is_v06());
    }

    /// 0.4 has no single home for the version, which rides inside each
    /// multiscales item, so detection has to look there too.
    #[test]
    fn the_version_is_found_wherever_its_revision_put_it() {
        let v05: Value =
            serde_json::from_str(r#"{"attributes":{"ome":{"version":"0.5"}}}"#).unwrap();
        assert_eq!(detect_version(&v05), NgffVersion::V05);

        let v04: Value =
            serde_json::from_str(r#"{"multiscales":[{"version":"0.4"}]}"#).unwrap();
        assert_eq!(detect_version(&v04), NgffVersion::V04("0.4".into()));

        let none: Value = serde_json::from_str(r#"{"multiscales":[{}]}"#).unwrap();
        assert_eq!(detect_version(&none), NgffVersion::Unknown(None));
    }
}

#[cfg(test)]
mod transform_tests {
    use super::*;

    fn parse_one(json: &str) -> Multiscale {
        let v: Value = serde_json::from_str(json).unwrap();
        let mut ms = extract_multiscales_from_root(&v).expect("parses");
        assert_eq!(ms.len(), 1);
        ms.remove(0)
    }

    const AXES: &str = r#"[{"name":"y","type":"space","unit":"micrometer"},
                           {"name":"x","type":"space","unit":"micrometer"}]"#;

    /// A store that factors its pixel size out into the multiscales-level
    /// `coordinateTransformations`.
    ///
    /// Reading the per-dataset scale alone would report 1 um/px for a slide
    /// that says 0.5.
    #[test]
    fn a_global_scale_composes_with_the_per_dataset_one() {
        let ms = parse_one(&format!(
            r#"{{"attributes":{{"ome":{{"version":"0.5","multiscales":[{{
                "axes":{AXES},
                "datasets":[
                  {{"path":"0","coordinateTransformations":[{{"type":"scale","scale":[1,1]}}]}},
                  {{"path":"1","coordinateTransformations":[{{"type":"scale","scale":[2,2]}}]}}
                ],
                "coordinateTransformations":[{{"type":"scale","scale":[0.5,0.5]}}]
            }}]}}}}}}"#
        ));
        let l0 = ms.effective_transform(&ms.datasets[0]).unwrap();
        assert_eq!(l0[0].scale, 0.5);
        assert_eq!(l0[1].scale, 0.5);
        // The global leg applies to every level in the same manner.
        let l1 = ms.effective_transform(&ms.datasets[1]).unwrap();
        assert_eq!(l1[0].scale, 1.0);
    }

    /// Order stops being a detail once a translation is involved. The spec
    /// applies the multiscales-level list *after* the dataset's, so a global
    /// scale scales the dataset's offset too.
    ///
    /// Composing the other way round would put the level's origin in the wrong
    /// place.
    #[test]
    fn a_global_scale_also_scales_a_per_dataset_translation() {
        let ms = parse_one(&format!(
            r#"{{"attributes":{{"ome":{{"version":"0.5","multiscales":[{{
                "axes":{AXES},
                "datasets":[{{"path":"0","coordinateTransformations":[
                    {{"type":"scale","scale":[1,1]}},
                    {{"type":"translation","translation":[10,20]}}
                ]}}],
                "coordinateTransformations":[{{"type":"scale","scale":[0.5,0.5]}}]
            }}]}}}}}}"#
        ));
        let t = ms.effective_transform(&ms.datasets[0]).unwrap();
        assert_eq!(t[0].translation, 5.0, "0.5 * 10");
        assert_eq!(t[1].translation, 10.0, "0.5 * 20");
    }

    /// An `affine` that mixes axes cannot be reduced to a per-axis scale, and
    /// the legs beside it must go down with it.
    ///
    /// Reporting the representable half would leave a plausible pixel size that
    /// is wrong by whatever the affine did.
    #[test]
    fn an_irreducible_transform_poisons_the_whole_chain() {
        let ms = parse_one(&format!(
            r#"{{"attributes":{{"ome":{{"version":"0.5","multiscales":[{{
                "axes":{AXES},
                "datasets":[{{"path":"0","coordinateTransformations":[
                    {{"type":"scale","scale":[0.25,0.25]}}
                ]}}],
                "coordinateTransformations":[{{"type":"affine","affine":[[1,0.3,0],[0,1,0]]}}]
            }}]}}}}}}"#
        ));
        assert_eq!(
            ms.datasets[0].scale_vector(),
            Some(&[0.25, 0.25][..]),
            "the dataset's own leg is still parsed"
        );
        assert!(
            ms.effective_transform(&ms.datasets[0]).is_none(),
            "but the chain as a whole yields no physical scale"
        );
    }

    /// Whether an `affine` reduces is decided by its numbers, not its type.
    ///
    /// A diagonal one is a legal spelling of a scale plus a translation, and
    /// refusing it by type (which is what this reader used to do to every
    /// affine alike) threw away a pixel size that was written down. The
    /// matrix here is the identity, so the dataset's own 0.25 must come
    /// through untouched.
    #[test]
    fn a_diagonal_affine_leaves_the_rest_of_the_chain_intact() {
        let ms = parse_one(&format!(
            r#"{{"attributes":{{"ome":{{"version":"0.5","multiscales":[{{
                "axes":{AXES},
                "datasets":[{{"path":"0","coordinateTransformations":[
                    {{"type":"scale","scale":[0.25,0.25]}}
                ]}}],
                "coordinateTransformations":[{{"type":"affine","affine":[[1,0,0],[0,1,0]]}}]
            }}]}}}}}}"#
        ));
        let t = ms
            .effective_transform(&ms.datasets[0])
            .expect("a diagonal affine composes like a scale");
        assert_eq!(t[0].scale, 0.25);
        assert_eq!(t[1].scale, 0.25);
    }

    /// A rank mismatch is a malformed store rather than a partial answer,
    /// since a 3-vector against 2 axes has no correct truncation.
    #[test]
    fn a_wrong_rank_scale_is_refused() {
        let ms = parse_one(&format!(
            r#"{{"attributes":{{"ome":{{"version":"0.5","multiscales":[{{
                "axes":{AXES},
                "datasets":[{{"path":"0","coordinateTransformations":[
                    {{"type":"scale","scale":[1,2,3]}}
                ]}}]
            }}]}}}}}}"#
        ));
        assert!(ms.effective_transform(&ms.datasets[0]).is_none());
    }
}

#[cfg(test)]
mod v06_tests {
    use super::*;

    /// The spec's own strict example, trimmed to its structure. Axes arrive
    /// through a named coordinate system, and a level's scale + translation
    /// arrive wrapped in a `sequence` because 0.6 allows a dataset exactly one
    /// transformation.
    const V06: &str = r#"{"attributes":{"ome":{"version":"0.6rc0","multiscales":[{
        "name":"example",
        "coordinateSystems":[
          {"name":"intrinsic","axes":[
            {"name":"y","type":"space","unit":"micrometer"},
            {"name":"x","type":"space","unit":"micrometer"}]},
          {"name":"other","axes":[
            {"name":"j","type":"space"},{"name":"i","type":"space"}]}
        ],
        "datasets":[
          {"path":"s0","coordinateTransformations":[
            {"type":"scale","scale":[0.5,0.5],
             "input":{"path":"s0"},"output":{"name":"intrinsic"}}]},
          {"path":"s1","coordinateTransformations":[
            {"type":"sequence","input":{"path":"s1"},"output":{"name":"intrinsic"},
             "transformations":[
               {"type":"scale","scale":[1.0,1.0]},
               {"type":"translation","translation":[0.25,0.25]}]}]}
        ],
        "type":"gaussian","metadata":{"method":"gaussian"}
    }]}}}"#;

    fn parsed() -> Multiscale {
        let v: Value = serde_json::from_str(V06).unwrap();
        extract_multiscales_from_root(&v).expect("0.6 parses").remove(0)
    }

    /// 0.6 has no `axes` key at all.
    ///
    /// They come from whichever coordinate system the datasets name as their
    /// `output`, which is not necessarily the first one declared. That is why
    /// the resolution goes by name rather than by position.
    #[test]
    fn axes_come_from_the_intrinsic_coordinate_system() {
        let ms = parsed();
        assert!(ms.version.is_v06());
        assert_eq!(ms.systems.len(), 2);
        let names: Vec<&str> = ms.axes.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, vec!["y", "x"], "not the 'other' system's j/i");
        assert_eq!(ms.axes[0].unit.as_deref(), Some("micrometer"));
        assert_eq!(ms.datasets[0].output_system.as_deref(), Some("intrinsic"));
    }

    /// `sequence` is the only way 0.6 can put a scale and a translation on one
    /// dataset, so a reader that treats it as an unknown type loses the pixel
    /// size of every level below the first.
    #[test]
    fn a_sequence_reduces_to_scale_plus_translation() {
        let ms = parsed();
        let s0 = ms.effective_transform(&ms.datasets[0]).unwrap();
        assert_eq!(s0[0].scale, 0.5);
        assert_eq!(s0[0].translation, 0.0);

        let s1 = ms.effective_transform(&ms.datasets[1]).unwrap();
        assert_eq!(s1[0].scale, 1.0);
        assert_eq!(s1[0].translation, 0.25);
    }

    /// The multiscales-level list means something different in 0.6, mapping
    /// one *named* system to another rather than array to world.
    ///
    /// Composing it into the dataset chain would apply a registration as if it
    /// were a pixel size.
    #[test]
    fn the_multiscales_level_list_is_not_folded_into_the_dataset_chain() {
        let with_extra = V06.replace(
            r#""type":"gaussian""#,
            r#""coordinateTransformations":[{"type":"scale","scale":[1000,1000],
                "input":{"name":"intrinsic"},"output":{"name":"other"}}],
               "type":"gaussian""#,
        );
        let v: Value = serde_json::from_str(&with_extra).unwrap();
        let ms = extract_multiscales_from_root(&v).unwrap().remove(0);
        assert!(ms.transforms.is_empty());
        let s0 = ms.effective_transform(&ms.datasets[0]).unwrap();
        assert_eq!(s0[0].scale, 0.5, "still the dataset's own scale, not 500");
    }

    /// Structure decides, not the version string.
    ///
    /// A store carrying the 0.6 shape under a stale or absent version still has
    /// to read as 0.6, or one missing key becomes "this image has no axes".
    #[test]
    fn the_0_6_shape_is_recognised_without_a_0_6_version_string() {
        let v: Value = serde_json::from_str(&V06.replace(r#""0.6rc0""#, r#""0.5""#)).unwrap();
        let ms = extract_multiscales_from_root(&v).unwrap().remove(0);
        let names: Vec<&str> = ms.axes.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, vec!["y", "x"]);
    }

    /// When the intrinsic system cannot be identified, the image is refused
    /// rather than given the first system's axes.
    ///
    /// An axis list decides which array dimension is `c` and which is `z`;
    /// guessing one is not a smaller error than declining to.
    #[test]
    fn an_unresolvable_intrinsic_system_is_refused() {
        let broken = V06.replace(
            r#""output":{"name":"intrinsic"}"#,
            r#""output":{"name":"nowhere"}"#,
        );
        let v: Value = serde_json::from_str(&broken).unwrap();
        let ms = extract_multiscales_from_root(&v);
        assert!(
            ms.is_none() || ms.as_ref().unwrap().is_empty(),
            "two systems and neither is named by the datasets"
        );
    }

    /// ...but a lone declared system *is* the intrinsic one, since the spec
    /// requires the datasets to reference it and there is nothing else it
    /// could be.
    #[test]
    fn a_single_declared_system_is_taken_as_intrinsic() {
        let one_system = V06
            .replace(
                r#"{"name":"other","axes":[
            {"name":"j","type":"space"},{"name":"i","type":"space"}]}"#,
                "",
            )
            .replace("},\n          \n        ]", "}\n        ]")
            .replace(r#""output":{"name":"intrinsic"}"#, r#""output":{"name":"typo"}"#);
        let v: Value = serde_json::from_str(&one_system).expect("still valid json");
        let ms = extract_multiscales_from_root(&v).unwrap().remove(0);
        let names: Vec<&str> = ms.axes.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, vec!["y", "x"]);
    }
}
