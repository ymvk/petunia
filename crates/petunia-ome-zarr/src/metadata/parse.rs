// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! From the JSON of a group or an array to the types of [`super`].

use serde_json::Value;

use crate::model::{Axis, CoordinateSystem, Transform as CoordinateTransform};
use super::{ChannelInfo, ChannelWindow, Dataset, Multiscale, NgffVersion, RenderDefs, detect_version};

/// A bare Zarr v2 array - `.zarray` at the store root, no OME metadata.
///
/// The v3 sibling of this is [`extract_bare_array`]; v2 keeps its shape in
/// `.zarray` and has no `dimension_names`, so the rank alone names the axes,
/// which is exactly the fallback v3 uses when the names are absent.
pub(super) fn extract_bare_array_v2(v: &Value) -> Option<Multiscale> {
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

/// Same as [`super::load_from_store`] but driven off raw JSON values already read by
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

pub(super) fn extract_multiscales_from_root(v: &Value) -> Option<Vec<Multiscale>> {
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
pub(super) fn parse_hex_color(s: &str) -> Option<[u8; 3]> {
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
