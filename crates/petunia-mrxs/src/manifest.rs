// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Slidedat.ini parser.
//!
//! The MIRAX manifest is a Windows INI file, and two of its sections matter
//! here.
//!
//! - `[GENERAL]`, slide-level metadata: image counts, objective magnification,
//!   slide type and version, camera divisions, and the frame overlaps.
//! - `[HIERARCHICAL]`, declaring the hierarchical layer system through
//!   `INDEXFILE`, the `HIER_*` keys and the parallel `NONHIER_*` ones.
//! - `[DATAFILE]`, mapping `FILE_0` upward to `Data*.dat` names.
//! - `[LAYER_X_LEVEL_Y_SECTION]`, per-level codec and geometry keys: image
//!   format, pixel size, digitizer dimensions, fill colour and concat factor.
//! - `[NONHIERLAYER_X_LEVEL_Y_SECTION]`, the same shape for non-hierarchical
//!   records such as associated images.
//!
//! Every key of every section is also kept verbatim, so the scan can mirror the
//! whole bag as `mirax.<Section>.<Key>` properties.

use std::collections::BTreeMap;
use std::path::Path;

use crate::error::{Error, Result};

/// Decoded view of `Slidedat.ini`.
#[derive(Debug, Clone)]
pub struct Manifest {
    pub general: General,
    pub hierarchical: Hierarchical,
    pub data_files: BTreeMap<u32, String>,
    /// `[LAYER_X_LEVEL_Y_SECTION]` blocks keyed by `(layer_idx,
    /// level_idx)`.
    pub layer_levels: BTreeMap<(u32, u32), LayerLevel>,
    /// `[NONHIERLAYER_X_LEVEL_Y_SECTION]` blocks keyed by
    /// `(layer_idx, level_idx)`.
    pub nonhier_levels: BTreeMap<(u32, u32), LayerLevel>,
    /// Every section -> key -> value, kept verbatim so the slide
    /// impl can emit `mirax.<Section>.<Key>` properties.
    pub raw: BTreeMap<String, BTreeMap<String, String>>,
}

/// Decoded `[GENERAL]` section.
#[derive(Debug, Clone)]
pub struct General {
    pub slide_version: Option<String>,
    pub current_slide_version: Option<String>,
    pub slide_id: Option<String>,
    pub slide_name: Option<String>,
    pub project_name: Option<String>,
    pub slide_creation_datetime: Option<String>,
    pub camera_type: Option<String>,
    /// `OBJECTIVE_MAGNIFICATION`. Every scanner writes it, but a slide without
    /// it is still a readable slide, so it is optional.
    pub objective_magnification: Option<f64>,
    pub objective_name: Option<String>,
    pub slide_type: Option<String>,
    /// `IMAGENUMBER_X`, the number of camera frames across.
    pub image_number_x: u32,
    /// `IMAGENUMBER_Y`, the number of camera frames down.
    pub image_number_y: u32,
    /// `IMAGE_OVERLAP_MICROMETERS_X`. Often 0 on test fixtures.
    pub overlap_um_x: f64,
    pub overlap_um_y: f64,
    /// `CameraImageDivisionsPerSide`, the sub-tile factor. Only 4 is
    /// supported.
    pub camera_image_divisions_per_side: u32,
}

/// Decoded `[HIERARCHICAL]` section.
#[derive(Debug, Clone)]
pub struct Hierarchical {
    pub index_file: String,
    pub page_element_count: u32,
    /// `PAGELENGTH`, which is optional. Reading the index does not need it,
    /// since each page records its own length.
    pub page_length: Option<u32>,
    pub hier_count: u32,
    pub nonhier_count: u32,
    /// One entry per `HIER_X` group, in `X` order.
    pub hier_layers: Vec<HierLayer>,
    /// One entry per `NONHIER_X` group, in `X` order.
    pub nonhier_layers: Vec<HierLayer>,
}

/// Per-layer description, being one `HIER_X` or `NONHIER_X` group.
#[derive(Debug, Clone)]
pub struct HierLayer {
    pub name: String,
    pub default: u32,
    pub section: String,
    /// One entry per `VAL_Y`, in `Y` order.
    pub values: Vec<HierValue>,
}

/// Per-value description, being one `HIER_X_VAL_Y` or `NONHIER_X_VAL_Y`.
#[derive(Debug, Clone)]
pub struct HierValue {
    pub name: String,
    pub section: String,
    /// `IMAGENUMBER_X` override on nonhier-only values (e.g.
    /// always 1 for the associated-image records).
    pub image_number_x: Option<u32>,
    /// `IMAGENUMBER_Y` override on nonhier-only values.
    pub image_number_y: Option<u32>,
}

/// Decoded `[LAYER_X_LEVEL_Y_SECTION]` (or
/// `[NONHIERLAYER_X_LEVEL_Y_SECTION]`) block.
#[derive(Debug, Clone)]
pub struct LayerLevel {
    /// Section name, such as `LAYER_0_LEVEL_0_SECTION`.
    pub section: String,
    pub image_format: Option<String>,
    pub digitizer_width: Option<u32>,
    pub digitizer_height: Option<u32>,
    pub mpp_x: Option<f64>,
    pub mpp_y: Option<f64>,
    pub fill_color_bgr: Option<u32>,
    /// `IMAGE_CONCAT_FACTOR` is an *exponent* rather than a literal factor,
    /// so `image_concat = 2 ^ Σ concat_factor[0..=level]`.
    ///
    /// Level 0 typically has 0 here, which starts `image_concat` at 1, and a
    /// later level typically has 1, which doubles the concat factor each time.
    /// A slide re-saved at a reduced resolution has more than 0 at level 0,
    /// so its pyramid starts at a downsample of the camera images.
    pub concat_factor: Option<u32>,
    /// `OVERLAP_X` in pixels, the per-level overlap between adjacent camera
    /// frames in the X direction.
    ///
    /// Distinct from `IMAGE_OVERLAP_MICROMETERS_X` in `[GENERAL]`, which is 0
    /// on every slide in the corpus.
    pub overlap_x: Option<f64>,
    /// `OVERLAP_Y` in pixels.
    pub overlap_y: Option<f64>,
    /// Verbatim key-value bag for this section.
    pub raw: BTreeMap<String, String>,
}

/// Name of the hierarchy that describes the acquisition filters.
///
/// MIRAX declares parallel hierarchies and identifies them by name, not by
/// index, so this is looked up rather than assumed to be `HIER_1`.
pub const SLIDE_FILTER_LEVEL: &str = "Slide filter level";

/// One entry of the "Slide filter level" hierarchy, being one acquisition
/// filter.
///
/// Present on brightfield slides too, where the filters describe how the
/// camera's R, G and B were composed into the single stored image
/// (`STORING_CHANNEL_NUMBER` 0/1/2, unnamed, no display colour). On a
/// fluorescence slide the same entries carry the real fluorophores.
#[derive(Debug, Clone, PartialEq)]
pub struct FilterLevel {
    /// Index within the filter hierarchy (`LAYER_<n>_LEVEL_<index>_SECTION`).
    pub index: u32,
    /// `FILTER_NAME`. Brightfield slides emit `Default`.
    pub name: Option<String>,
    /// `COLOR_R`, `COLOR_G` and `COLOR_B`, the display colour a viewer should
    /// tint this filter with.
    ///
    /// `None` when the keys are absent; brightfield slides emit an all-zero
    /// triple, which is kept as `Some([0, 0, 0])` rather than folded into
    /// `None` so a caller can tell "black" from "not stated".
    pub color_rgb: Option<[u8; 3]>,
    /// `STORING_CHANNEL_NUMBER`, which channel of the stored image this
    /// filter's signal was written to.
    pub storing_channel: Option<u32>,
    /// `EXPOSURE_TIME`, in the scanner's own units (microseconds on the
    /// slides seen here; the manifest does not state a unit).
    pub exposure_time: Option<u32>,
    /// `IS_MASTER_FILTER`.
    pub is_master: bool,
}

impl FilterLevel {
    fn from_raw(index: u32, raw: &BTreeMap<String, String>) -> Self {
        let get = |k: &str| raw.get(k).map(|v| v.trim().to_string());
        let num = |k: &str| get(k).and_then(|v| v.parse::<u32>().ok());
        let color = match (num("COLOR_R"), num("COLOR_G"), num("COLOR_B")) {
            (Some(r), Some(g), Some(b)) => {
                Some([r.min(255) as u8, g.min(255) as u8, b.min(255) as u8])
            }
            _ => None,
        };
        Self {
            index,
            name: get("FILTER_NAME").filter(|s| !s.is_empty()),
            color_rgb: color,
            storing_channel: num("STORING_CHANNEL_NUMBER"),
            exposure_time: num("EXPOSURE_TIME"),
            is_master: get("IS_MASTER_FILTER")
                .map(|v| v.eq_ignore_ascii_case("true"))
                .unwrap_or(false),
        }
    }

    /// Does this filter carry a real fluorophore name? Brightfield slides
    /// name every filter `Default`, so anything else is a scanner-supplied
    /// label worth believing.
    pub fn is_named(&self) -> bool {
        self.name
            .as_deref()
            .is_some_and(|n| !n.eq_ignore_ascii_case("Default"))
    }

    /// Does this filter state a display colour? Brightfield slides leave it
    /// all-zero.
    pub fn has_display_color(&self) -> bool {
        self.color_rgb.is_some_and(|c| c != [0, 0, 0])
    }
}

/// The acquisition mode of the slide, as far as the manifest says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlideMode {
    /// `SLIDE_TYPE` says brightfield, and nothing contradicts it.
    Brightfield,
    /// `SLIDE_TYPE` names fluorescence, or the filters do.
    Fluorescence,
    /// Neither the slide type nor the filters settle it.
    Unknown,
}

impl Manifest {
    /// The acquisition filters, in index order.
    ///
    /// Empty when the manifest declares no filter hierarchy.
    pub fn filters(&self) -> Vec<FilterLevel> {
        let Some(layer_idx) = self
            .hierarchical
            .hier_layers
            .iter()
            .position(|h| h.name == SLIDE_FILTER_LEVEL)
        else {
            return Vec::new();
        };
        let count = self.hierarchical.hier_layers[layer_idx].values.len() as u32;
        (0..count)
            .filter_map(|k| {
                let level = self.layer_level(layer_idx as u32, k)?;
                Some(FilterLevel::from_raw(k, &level.raw))
            })
            .collect()
    }

    /// Brightfield or fluorescence.
    ///
    /// `SLIDE_TYPE` in `[GENERAL]` is the scanner's own statement and is
    /// believed first, and the CMU-1 reference slide says
    /// `SLIDE_TYPE_BRIGHTFIELD`. Only the brightfield spelling is confirmed
    /// against a real file, so fluorescence is matched on the `FLUO` stem to
    /// cover whichever variant a scanner writes, and an unrecognised value
    /// falls through to the filters.
    ///
    /// The filter fallback is biased toward *not* claiming fluorescence. It
    /// fires only on a filter that is named something other than `Default` or
    /// that states a non-black display colour, both of which a brightfield
    /// slide leaves empty. A false negative leaves a caller where it already
    /// was, while a false positive would tell it a brightfield slide is
    /// multi-channel.
    pub fn slide_mode(&self) -> SlideMode {
        let declared = self
            .general
            .slide_type
            .as_deref()
            .map(|s| s.trim().to_ascii_uppercase());
        if let Some(t) = declared.as_deref() {
            if t.contains("FLUO") {
                return SlideMode::Fluorescence;
            }
            if t.contains("BRIGHTFIELD") {
                return SlideMode::Brightfield;
            }
        }
        let filters = self.filters();
        let named_or_coloured = filters
            .iter()
            .any(|f| f.is_named() || f.has_display_color());
        if named_or_coloured {
            return SlideMode::Fluorescence;
        }
        // A filter hierarchy of unnamed, uncoloured filters is what
        // brightfield looks like, but it is also what an under-described
        // fluorescence slide would look like, so it settles nothing.
        SlideMode::Unknown
    }
}

impl Manifest {
    /// Look up one `LAYER_X_LEVEL_Y_SECTION` block.
    pub fn layer_level(&self, layer: u32, level: u32) -> Option<&LayerLevel> {
        self.layer_levels.get(&(layer, level))
    }

    /// Number of camera frames, one entry per slide-position-buffer record,
    /// giving `IMAGENUMBER_X / divisions x IMAGENUMBER_Y / divisions`.
    ///
    /// Each camera frame is split into a `CameraImageDivisionsPerSide` x
    /// `CameraImageDivisionsPerSide` sub-tile grid.
    pub fn camera_frame_count(&self) -> u64 {
        let div = self.general.camera_image_divisions_per_side.max(1) as u64;
        (self.general.image_number_x as u64 / div)
            * (self.general.image_number_y as u64 / div)
    }

    /// Alias for [`Self::camera_frame_count`] kept for backwards-
    /// compatible callers.
    pub fn position_count(&self) -> u64 {
        self.camera_frame_count()
    }
}

/// Parse a Slidedat.ini text into a typed [`Manifest`].
pub fn parse(text: &str) -> Result<Manifest> {
    let raw = parse_ini(text)?;

    let general = parse_general(&raw)?;

    let hierarchical = parse_hierarchical(&raw)?;
    let data_files = parse_datafiles(&raw)?;
    let layer_levels = parse_layer_levels(&raw, "LAYER_");
    let nonhier_levels = parse_layer_levels(&raw, "NONHIERLAYER_");

    Ok(Manifest {
        general,
        hierarchical,
        data_files,
        layer_levels,
        nonhier_levels,
        raw,
    })
}

/// Read and parse Slidedat.ini from disk.
pub fn parse_file(path: impl AsRef<Path>) -> Result<Manifest> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|e| {
        Error::InvalidFormat(format!(
            "MIRAX Slidedat.ini at {}: read failed: {e}",
            path.display()
        ))
    })?;
    let text = strip_bom(&bytes);
    parse(text.as_ref())
}

fn strip_bom(bytes: &[u8]) -> std::borrow::Cow<'_, str> {
    let body: &[u8] = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        &bytes[3..]
    } else {
        bytes
    };
    String::from_utf8_lossy(body)
}

// ---------- INI tokenizer ---------------------------------------

fn parse_ini(text: &str) -> Result<BTreeMap<String, BTreeMap<String, String>>> {
    let mut sections: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    let mut current = "".to_string();
    sections.insert(current.clone(), BTreeMap::new());
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with(';') || line.starts_with('#') {
            continue;
        }
        if let Some(stripped) = line.strip_prefix('[') {
            let end = stripped
                .strip_suffix(']')
                .ok_or_else(|| {
                    Error::InvalidFormat(format!(
                        "MIRAX Slidedat.ini: unterminated section header {raw_line:?}"
                    ))
                })?
                .trim();
            current = end.to_string();
            sections.entry(current.clone()).or_default();
            continue;
        }
        let (key, value) = match line.split_once('=') {
            Some(kv) => kv,
            None => continue,
        };
        let key = key.trim().to_string();
        let value = value.trim().trim_end_matches(';').trim().to_string();
        if key.is_empty() {
            continue;
        }
        sections.entry(current.clone()).or_default().insert(key, value);
    }
    Ok(sections)
}

// ---------- Section decoders ------------------------------------

fn parse_general(
    raw: &BTreeMap<String, BTreeMap<String, String>>,
) -> Result<General> {
    let g = raw.get("GENERAL").ok_or_else(|| {
        Error::InvalidFormat("MIRAX Slidedat.ini: missing [GENERAL] section".into())
    })?;
    let image_number_x = parse_required_u32(g, "IMAGENUMBER_X", "GENERAL")?;
    let image_number_y = parse_required_u32(g, "IMAGENUMBER_Y", "GENERAL")?;
    let objective_magnification = parse_optional_f64(g, "OBJECTIVE_MAGNIFICATION")?;
    let cam_div = g
        .get("CameraImageDivisionsPerSide")
        .map(|s| s.parse::<u32>())
        .transpose()
        .map_err(|e| {
            Error::InvalidFormat(format!(
                "MIRAX [GENERAL] CameraImageDivisionsPerSide: {e}"
            ))
        })?
        .unwrap_or(1);
    Ok(General {
        slide_version: g.get("SLIDE_VERSION").cloned(),
        current_slide_version: g.get("CURRENT_SLIDE_VERSION").cloned(),
        slide_id: g.get("SLIDE_ID").cloned(),
        slide_name: g.get("SLIDE_NAME").cloned(),
        project_name: g.get("PROJECT_NAME").cloned(),
        slide_creation_datetime: g.get("SLIDE_CREATIONDATETIME").cloned(),
        camera_type: g.get("CAMERA_TYPE").cloned(),
        objective_magnification,
        objective_name: g.get("OBJECTIVE_NAME").cloned(),
        slide_type: g.get("SLIDE_TYPE").cloned(),
        image_number_x,
        image_number_y,
        overlap_um_x: parse_optional_f64(g, "IMAGE_OVERLAP_MICROMETERS_X")?.unwrap_or(0.0),
        overlap_um_y: parse_optional_f64(g, "IMAGE_OVERLAP_MICROMETERS_Y")?.unwrap_or(0.0),
        camera_image_divisions_per_side: cam_div,
    })
}

fn parse_hierarchical(
    raw: &BTreeMap<String, BTreeMap<String, String>>,
) -> Result<Hierarchical> {
    let h = raw.get("HIERARCHICAL").ok_or_else(|| {
        Error::InvalidFormat("MIRAX Slidedat.ini: missing [HIERARCHICAL] section".into())
    })?;
    let index_file = h
        .get("INDEXFILE")
        .cloned()
        .ok_or_else(|| {
            Error::InvalidFormat(
                "MIRAX [HIERARCHICAL] missing INDEXFILE key".into(),
            )
        })?;
    let page_element_count = parse_required_u32(h, "PAGEELEMENTCOUNT", "HIERARCHICAL")?;
    let page_length = parse_optional_u32(h, "PAGELENGTH")?;
    let hier_count = parse_required_u32(h, "HIER_COUNT", "HIERARCHICAL")?;
    let nonhier_count = parse_required_u32(h, "NONHIER_COUNT", "HIERARCHICAL")?;

    // A count is the file's own word, and each entry it counts takes at least
    // one key of the section, so the keys present bound what is set aside.
    let mut hier_layers = Vec::with_capacity((hier_count as usize).min(h.len()));
    for x in 0..hier_count {
        hier_layers.push(parse_hier_layer(h, x, "HIER")?);
    }
    let mut nonhier_layers = Vec::with_capacity((nonhier_count as usize).min(h.len()));
    for x in 0..nonhier_count {
        nonhier_layers.push(parse_hier_layer(h, x, "NONHIER")?);
    }

    Ok(Hierarchical {
        index_file,
        page_element_count,
        page_length,
        hier_count,
        nonhier_count,
        hier_layers,
        nonhier_layers,
    })
}

fn parse_hier_layer(
    h: &BTreeMap<String, String>,
    x: u32,
    prefix: &str,
) -> Result<HierLayer> {
    let name_key = format!("{prefix}_{x}_NAME");
    let count_key = format!("{prefix}_{x}_COUNT");
    let default_key = format!("{prefix}_{x}_DEFAULT");
    let section_key = format!("{prefix}_{x}_SECTION");
    let name = h
        .get(&name_key)
        .cloned()
        .ok_or_else(|| Error::InvalidFormat(format!("MIRAX [HIERARCHICAL] missing {name_key}")))?;
    let count = h
        .get(&count_key)
        .ok_or_else(|| Error::InvalidFormat(format!("MIRAX [HIERARCHICAL] missing {count_key}")))?
        .parse::<u32>()
        .map_err(|e| Error::InvalidFormat(format!("MIRAX [HIERARCHICAL] {count_key}: {e}")))?;
    let default = h
        .get(&default_key)
        .map(|s| s.parse::<u32>())
        .transpose()
        .map_err(|e| {
            Error::InvalidFormat(format!("MIRAX [HIERARCHICAL] {default_key}: {e}"))
        })?
        .unwrap_or(0);
    let section = h
        .get(&section_key)
        .cloned()
        .ok_or_else(|| Error::InvalidFormat(format!("MIRAX [HIERARCHICAL] missing {section_key}")))?;
    let mut values = Vec::with_capacity((count as usize).min(h.len()));
    for y in 0..count {
        let val_key = format!("{prefix}_{x}_VAL_{y}");
        let val_section_key = format!("{prefix}_{x}_VAL_{y}_SECTION");
        let name = h
            .get(&val_key)
            .cloned()
            .unwrap_or_else(|| format!("{prefix}_{x}_VAL_{y}"));
        let section = h
            .get(&val_section_key)
            .cloned()
            .ok_or_else(|| {
                Error::InvalidFormat(format!(
                    "MIRAX [HIERARCHICAL] missing {val_section_key}"
                ))
            })?;
        let inum_x_key = format!("{prefix}_{x}_VAL_{y}_IMAGENUMBER_X");
        let inum_y_key = format!("{prefix}_{x}_VAL_{y}_IMAGENUMBER_Y");
        values.push(HierValue {
            name,
            section,
            image_number_x: h
                .get(&inum_x_key)
                .map(|s| s.parse::<u32>())
                .transpose()
                .map_err(|e| {
                    Error::InvalidFormat(format!("MIRAX [HIERARCHICAL] {inum_x_key}: {e}"))
                })?,
            image_number_y: h
                .get(&inum_y_key)
                .map(|s| s.parse::<u32>())
                .transpose()
                .map_err(|e| {
                    Error::InvalidFormat(format!("MIRAX [HIERARCHICAL] {inum_y_key}: {e}"))
                })?,
        });
    }
    Ok(HierLayer { name, default, section, values })
}

fn parse_datafiles(
    raw: &BTreeMap<String, BTreeMap<String, String>>,
) -> Result<BTreeMap<u32, String>> {
    let d = raw.get("DATAFILE").ok_or_else(|| {
        Error::InvalidFormat("MIRAX Slidedat.ini: missing [DATAFILE] section".into())
    })?;
    let count = parse_required_u32(d, "FILE_COUNT", "DATAFILE")?;
    let mut out = BTreeMap::new();
    for n in 0..count {
        let key = format!("FILE_{n}");
        let name = d.get(&key).cloned().ok_or_else(|| {
            Error::InvalidFormat(format!("MIRAX [DATAFILE] missing {key}"))
        })?;
        out.insert(n, name);
    }
    Ok(out)
}

fn parse_layer_levels(
    raw: &BTreeMap<String, BTreeMap<String, String>>,
    prefix: &str,
) -> BTreeMap<(u32, u32), LayerLevel> {
    let mut out = BTreeMap::new();
    for (section_name, kvs) in raw {
        let stripped = match section_name.strip_prefix(prefix) {
            Some(rest) => rest,
            None => continue,
        };
        // Format: "<X>_LEVEL_<Y>_SECTION"
        let mut parts = stripped.splitn(2, '_');
        let layer_str = match parts.next() {
            Some(s) => s,
            None => continue,
        };
        let rest = match parts.next() {
            Some(r) => r,
            None => continue,
        };
        let layer_idx = match layer_str.parse::<u32>() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let level_str = rest
            .strip_prefix("LEVEL_")
            .and_then(|s| s.strip_suffix("_SECTION"))
            .unwrap_or("");
        let level_idx = match level_str.parse::<u32>() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let level = LayerLevel {
            section: section_name.clone(),
            image_format: kvs.get("IMAGE_FORMAT").cloned(),
            digitizer_width: kvs.get("DIGITIZER_WIDTH").and_then(|s| s.parse().ok()),
            digitizer_height: kvs.get("DIGITIZER_HEIGHT").and_then(|s| s.parse().ok()),
            mpp_x: kvs.get("MICROMETER_PER_PIXEL_X").and_then(|s| s.parse().ok()),
            mpp_y: kvs.get("MICROMETER_PER_PIXEL_Y").and_then(|s| s.parse().ok()),
            fill_color_bgr: kvs
                .get("IMAGE_FILL_COLOR_BGR")
                .and_then(|s| s.parse().ok()),
            concat_factor: kvs.get("IMAGE_CONCAT_FACTOR").and_then(|s| s.parse().ok()),
            overlap_x: kvs.get("OVERLAP_X").and_then(|s| s.parse().ok()),
            overlap_y: kvs.get("OVERLAP_Y").and_then(|s| s.parse().ok()),
            raw: kvs.clone(),
        };
        out.insert((layer_idx, level_idx), level);
    }
    out
}

// ---------- Tiny helpers -----------------------------------------

fn parse_required_u32(
    section: &BTreeMap<String, String>,
    key: &str,
    section_name: &str,
) -> Result<u32> {
    let v = section.get(key).ok_or_else(|| {
        Error::InvalidFormat(format!("MIRAX [{section_name}] missing {key}"))
    })?;
    v.parse::<u32>().map_err(|e| {
        Error::InvalidFormat(format!("MIRAX [{section_name}] {key}={v:?}: {e}"))
    })
}

fn parse_optional_u32(
    section: &BTreeMap<String, String>,
    key: &str,
) -> Result<Option<u32>> {
    section
        .get(key)
        .map(|s| s.parse::<u32>())
        .transpose()
        .map_err(|e| Error::InvalidFormat(format!("MIRAX {key}: {e}")))
}

fn parse_optional_f64(
    section: &BTreeMap<String, String>,
    key: &str,
) -> Result<Option<f64>> {
    section
        .get(key)
        .map(|s| s.parse::<f64>())
        .transpose()
        .map_err(|e| Error::InvalidFormat(format!("MIRAX {key}: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthetic INI matching the test_001 (CMU-1) shape.
    const TEST_001_INI: &str = "[GENERAL]
SLIDE_VERSION = 01.02
SLIDE_NAME = CMU-1
SLIDE_ID = 176E0EA4F1F24519A9CFCE64A3E9E5BD
IMAGENUMBER_X = 352
IMAGENUMBER_Y = 976
CURRENT_SLIDE_VERSION = 1.9
IMAGE_OVERLAP_MICROMETERS_X = 0
IMAGE_OVERLAP_MICROMETERS_Y = 0
OBJECTIVE_MAGNIFICATION = 20
SLIDE_TYPE = SLIDE_TYPE_BRIGHTFIELD
CameraImageDivisionsPerSide = 4

[HIERARCHICAL]
INDEXFILE = Index.dat
PAGEELEMENTCOUNT = 128
PAGELENGTH = 2048
HIER_COUNT = 1
NONHIER_COUNT = 1
HIER_0_NAME = Slide zoom level
HIER_0_COUNT = 2
HIER_0_DEFAULT = 0
HIER_0_SECTION = LAYER_0_SECTION
HIER_0_VAL_0 = ZoomLevel_0
HIER_0_VAL_0_SECTION = LAYER_0_LEVEL_0_SECTION
HIER_0_VAL_1 = ZoomLevel_1
HIER_0_VAL_1_SECTION = LAYER_0_LEVEL_1_SECTION
NONHIER_0_NAME = Scan data layer
NONHIER_0_COUNT = 1
NONHIER_0_SECTION = NONHIERLAYER_0_SECTION
NONHIER_0_VAL_0 = ScanDataLayer_SlideThumbnail
NONHIER_0_VAL_0_SECTION = NONHIERLAYER_0_LEVEL_0_SECTION
NONHIER_0_VAL_0_IMAGENUMBER_X = 1
NONHIER_0_VAL_0_IMAGENUMBER_Y = 1

[DATAFILE]
FILE_COUNT = 2
FILE_0 = Data0000.dat
FILE_1 = Data0001.dat

[LAYER_0_LEVEL_0_SECTION]
DIGITIZER_WIDTH = 340
DIGITIZER_HEIGHT = 256
IMAGE_FORMAT = JPEG
IMAGE_FILL_COLOR_BGR = 16777215
MICROMETER_PER_PIXEL_X = 0.2325
MICROMETER_PER_PIXEL_Y = 0.2325
IMAGE_CONCAT_FACTOR = 1

[LAYER_0_LEVEL_1_SECTION]
DIGITIZER_WIDTH = 340
DIGITIZER_HEIGHT = 256
IMAGE_FORMAT = JPEG
IMAGE_FILL_COLOR_BGR = 16777215
MICROMETER_PER_PIXEL_X = 0.465
MICROMETER_PER_PIXEL_Y = 0.465
IMAGE_CONCAT_FACTOR = 2

[NONHIERLAYER_0_LEVEL_0_SECTION]
IMAGE_FORMAT = JPEG
";

    /// Same shape with PNG and two camera divisions per side.
    fn test_003_ini() -> String {
        TEST_001_INI
            .replace("CameraImageDivisionsPerSide = 4", "CameraImageDivisionsPerSide = 2")
            .replace("IMAGE_FORMAT = JPEG", "IMAGE_FORMAT = PNG")
    }

    #[test]
    fn parses_general_block() {
        let m = parse(TEST_001_INI).expect("parse");
        assert_eq!(m.general.image_number_x, 352);
        assert_eq!(m.general.image_number_y, 976);
        assert_eq!(m.general.objective_magnification, Some(20.0));
        assert_eq!(m.general.camera_image_divisions_per_side, 4);
        assert_eq!(m.general.slide_id.as_deref(), Some("176E0EA4F1F24519A9CFCE64A3E9E5BD"));
        assert_eq!(
            m.general.slide_type.as_deref(),
            Some("SLIDE_TYPE_BRIGHTFIELD")
        );
    }

    #[test]
    fn a_slide_without_a_page_length_still_parses() {
        let ini = TEST_001_INI.replace("PAGELENGTH = 2048\n", "");
        let m = parse(&ini).expect("parse");
        assert_eq!(m.hierarchical.page_length, None);
        assert_eq!(parse(TEST_001_INI).expect("parse").hierarchical.page_length, Some(2048));
    }

    #[test]
    fn a_slide_without_a_magnification_still_parses() {
        let ini = TEST_001_INI.replace("OBJECTIVE_MAGNIFICATION = 20\n", "");
        let m = parse(&ini).expect("parse");
        assert_eq!(m.general.objective_magnification, None);
        assert_eq!(m.general.image_number_x, 352);
    }

    /// A count far past the entries the file holds is an error at the first
    /// entry missing, and sets aside no memory for the rest.
    #[test]
    fn a_count_past_the_entries_present_is_an_error() {
        for key in ["HIER_COUNT", "NONHIER_COUNT", "HIER_0_COUNT", "NONHIER_0_COUNT"] {
            let line = TEST_001_INI
                .lines()
                .find(|l| l.split('=').next().is_some_and(|k| k.trim() == key))
                .unwrap_or_else(|| panic!("the fixture has {key}"));
            let ini = TEST_001_INI.replace(&format!("{line}\n"), &format!("{key} = 4294967295\n"));
            assert!(matches!(parse(&ini), Err(Error::InvalidFormat(_))), "{key}");
        }
    }

    #[test]
    fn parses_hierarchical_layers() {
        let m = parse(TEST_001_INI).expect("parse");
        assert_eq!(m.hierarchical.hier_count, 1);
        assert_eq!(m.hierarchical.hier_layers.len(), 1);
        assert_eq!(m.hierarchical.hier_layers[0].name, "Slide zoom level");
        assert_eq!(m.hierarchical.hier_layers[0].values.len(), 2);
        assert_eq!(
            m.hierarchical.hier_layers[0].values[0].section,
            "LAYER_0_LEVEL_0_SECTION"
        );
        assert_eq!(
            m.hierarchical.nonhier_layers[0].values[0].name,
            "ScanDataLayer_SlideThumbnail"
        );
    }

    #[test]
    fn parses_datafile_section() {
        let m = parse(TEST_001_INI).expect("parse");
        assert_eq!(m.data_files.len(), 2);
        assert_eq!(m.data_files.get(&0).unwrap(), "Data0000.dat");
        assert_eq!(m.data_files.get(&1).unwrap(), "Data0001.dat");
    }

    /// The data files are the ones `FILE_COUNT` counts, each of which has to
    /// be named, so a number in a `FILE_` key sets nothing aside by itself.
    #[test]
    fn only_the_counted_data_files_are_read() {
        let with = |files: &str| parse(&TEST_001_INI.replace("FILE_COUNT = 2\nFILE_0 = Data0000.dat\nFILE_1 = Data0001.dat\n", files));
        let m = with("FILE_COUNT = 1\nFILE_0 = Data0000.dat\nFILE_1000000000 = Data0001.dat\n").expect("parse");
        assert_eq!(m.data_files.keys().copied().collect::<Vec<_>>(), [0]);
        let why = with("FILE_COUNT = 1000000000\nFILE_0 = Data0000.dat\nFILE_999999999 = Data0001.dat\n").unwrap_err().to_string();
        assert!(why.contains("missing FILE_1"), "{why}");
    }

    #[test]
    fn parses_layer_level_sections() {
        let m = parse(TEST_001_INI).expect("parse");
        let l0 = m.layer_level(0, 0).unwrap();
        assert_eq!(l0.image_format.as_deref(), Some("JPEG"));
        assert_eq!(l0.digitizer_width, Some(340));
        assert_eq!(l0.digitizer_height, Some(256));
        assert_eq!(l0.mpp_x, Some(0.2325));
        assert_eq!(l0.fill_color_bgr, Some(16777215));
        let l1 = m.layer_level(0, 1).unwrap();
        assert_eq!(l1.concat_factor, Some(2));
        let nonhier = m.nonhier_levels.get(&(0, 0)).unwrap();
        assert_eq!(nonhier.image_format.as_deref(), Some("JPEG"));
    }

    /// The CMU-1 shape with a filter hierarchy bolted on, in the two flavours
    /// that matter. Brightfield names every filter `Default` and leaves the
    /// display colour black, while fluorescence names its fluorophores and
    /// gives each a colour.
    fn ini_with_filters(fluorescent: bool) -> String {
        let hier = "\nHIER_COUNT = 1";
        let filters_hier = "\nHIER_COUNT = 2
HIER_1_NAME = Slide filter level
HIER_1_COUNT = 2
HIER_1_DEFAULT = 0
HIER_1_SECTION = LAYER_1_SECTION
HIER_1_VAL_0 = FilterLevel_0
HIER_1_VAL_0_SECTION = LAYER_1_LEVEL_0_SECTION
HIER_1_VAL_1 = FilterLevel_1
HIER_1_VAL_1_SECTION = LAYER_1_LEVEL_1_SECTION";
        let sections = if fluorescent {
            "
[LAYER_1_LEVEL_0_SECTION]
FILTER_NAME = DAPI
COLOR_R = 0
COLOR_G = 0
COLOR_B = 255
STORING_CHANNEL_NUMBER = 0
EXPOSURE_TIME = 1200
IS_MASTER_FILTER = True

[LAYER_1_LEVEL_1_SECTION]
FILTER_NAME = FITC
COLOR_R = 0
COLOR_G = 255
COLOR_B = 0
STORING_CHANNEL_NUMBER = 1
EXPOSURE_TIME = 800
IS_MASTER_FILTER = False
"
        } else {
            "
[LAYER_1_LEVEL_0_SECTION]
FILTER_NAME = Default
COLOR_R = 0
COLOR_G = 0
COLOR_B = 0
STORING_CHANNEL_NUMBER = 0
IS_MASTER_FILTER = True

[LAYER_1_LEVEL_1_SECTION]
FILTER_NAME = Default
COLOR_R = 0
COLOR_G = 0
COLOR_B = 0
STORING_CHANNEL_NUMBER = 1
IS_MASTER_FILTER = True
"
        };
        let mut out = TEST_001_INI.replace(hier, filters_hier);
        if fluorescent {
            // A fluorescence slide would not call itself brightfield; drop
            // the declaration so the filters are what decides.
            out = out.replace("SLIDE_TYPE = SLIDE_TYPE_BRIGHTFIELD\n", "");
        }
        out.push_str(sections);
        out
    }

    #[test]
    fn brightfield_slide_type_is_believed() {
        let m = parse(TEST_001_INI).expect("parse");
        assert_eq!(m.slide_mode(), SlideMode::Brightfield);
        // No filter hierarchy declared in the minimal fixture.
        assert!(m.filters().is_empty());
    }

    #[test]
    fn brightfield_filters_describe_rgb_composition_not_channels() {
        let m = parse(&ini_with_filters(false)).expect("parse");
        let filters = m.filters();
        assert_eq!(filters.len(), 2);
        assert_eq!(filters[0].storing_channel, Some(0));
        assert_eq!(filters[1].storing_channel, Some(1));
        assert!(!filters[0].is_named(), "\"Default\" is not a fluorophore");
        assert!(
            !filters[0].has_display_color(),
            "black is not a display colour"
        );
        // SLIDE_TYPE still says brightfield, and nothing contradicts it.
        assert_eq!(m.slide_mode(), SlideMode::Brightfield);
    }

    #[test]
    fn named_and_coloured_filters_read_as_fluorescence() {
        let m = parse(&ini_with_filters(true)).expect("parse");
        let filters = m.filters();
        assert_eq!(filters.len(), 2);
        assert_eq!(filters[0].name.as_deref(), Some("DAPI"));
        assert_eq!(filters[0].color_rgb, Some([0, 0, 255]));
        assert_eq!(filters[0].exposure_time, Some(1200));
        assert!(filters[0].is_master);
        assert_eq!(filters[1].name.as_deref(), Some("FITC"));
        assert_eq!(filters[1].color_rgb, Some([0, 255, 0]));
        assert!(!filters[1].is_master);
        // Detected without any SLIDE_TYPE to lean on.
        assert_eq!(m.slide_mode(), SlideMode::Fluorescence);
    }

    #[test]
    fn an_unrecognised_slide_type_with_plain_filters_stays_unknown() {
        let ini = ini_with_filters(false).replace(
            "SLIDE_TYPE = SLIDE_TYPE_BRIGHTFIELD",
            "SLIDE_TYPE = SLIDE_TYPE_MYSTERY",
        );
        let m = parse(&ini).expect("parse");
        assert_eq!(
            m.slide_mode(),
            SlideMode::Unknown,
            "unnamed filters settle nothing either way"
        );
    }

    #[test]
    fn a_fluorescent_slide_type_is_believed_over_plain_filters() {
        let ini = ini_with_filters(false).replace(
            "SLIDE_TYPE = SLIDE_TYPE_BRIGHTFIELD",
            "SLIDE_TYPE = SLIDE_TYPE_FLUORESCENCE",
        );
        let m = parse(&ini).expect("parse");
        assert_eq!(m.slide_mode(), SlideMode::Fluorescence);
    }

    /// Every division count is the same format (a camera frame of `n x n`
    /// stored images). Four is the common value, not the only one.
    #[test]
    fn accepts_any_camera_division_count() {
        let m = parse(&test_003_ini()).expect("parse");
        assert_eq!(m.general.camera_image_divisions_per_side, 2);
        assert_eq!(m.camera_frame_count(), 176 * 488);
        let one = TEST_001_INI.replace("CameraImageDivisionsPerSide = 4", "CameraImageDivisionsPerSide = 1");
        let m = parse(&one).expect("parse");
        assert_eq!(m.camera_frame_count(), 352 * 976);
    }

    #[test]
    fn rejects_missing_general_section() {
        let bad = "[HIERARCHICAL]\nINDEXFILE = Index.dat\n";
        assert!(parse(bad).is_err());
    }
}
