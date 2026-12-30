// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! VMS manifest parser. The `.vms` file is a Windows INI text file, and the
//! one section this reader uses is
//! `[Virtual Microscope Specimen]`. Every key under that section is
//! captured into [`Manifest`]; tile-grid / map / macro / .opt
//! references are resolved into typed accessors, and unrecognised
//! keys are kept verbatim in [`Manifest::extra`] so the slide impl
//! can mirror them as `hamamatsu.<Key>` properties.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::error::{Error, Result};

/// The required section header.
const SECTION: &str = "Virtual Microscope Specimen";

/// Decoded view of a `.vms` manifest.
///
/// Mandatory fields are typed (e.g. `no_jpeg_columns: u32`,
/// `image_files: BTreeMap<...>`); optional fields are `Option<T>`;
/// every other manifest key lands in [`extra`](Self::extra) keyed
/// by its raw INI name (case-preserved) so callers can mirror the
/// full bag as `hamamatsu.<Key>` properties.
#[derive(Debug, Clone)]
pub struct Manifest {
    /// `NoLayers`. Only `1` is supported.
    pub no_layers: u32,
    /// `NoJpegColumns`, the number of tile JPEGs across.
    pub no_jpeg_columns: u32,
    /// `NoJpegRows`, the number of tile JPEGs down.
    pub no_jpeg_rows: u32,
    /// Tile-grid filename map.
    ///
    /// Key is `(col, row)` (0-based). `(0,0)` is filled from the bare
    /// `ImageFile=` key (which is semantically `ImageFile(0,0)`); `(c,r)` for
    /// any other slot is filled from `ImageFile(c,r)=`. Per the spec the file
    /// may also use the 3-tuple form `ImageFile(z,c,r)=`, which is accepted for
    /// `z == 0` and rejected for other focal planes, since a non-zero focal
    /// plane is out of scope under the single-layer constraint.
    pub image_files: BTreeMap<(u32, u32), String>,

    /// `MapFile`, a single JPEG holding the mid-resolution overview pyramid.
    pub map_file: Option<String>,
    /// `OptimisationFile`, a `.opt` of MCU-row offsets, which is a hint.
    pub optimisation_file: Option<String>,
    /// `MacroImage`, a single JPEG holding the slide-label / macro view.
    pub macro_image: Option<String>,

    /// `SourceLens`, the objective power (e.g. `40.0`).
    pub source_lens: Option<f64>,
    /// `PhysicalWidth`, the base-image width in nanometres.
    pub physical_width_nm: Option<u64>,
    /// `PhysicalHeight`, the base-image height in nanometres.
    pub physical_height_nm: Option<u64>,
    /// `PhysicalMacroWidth`, the macro-image width in nanometres.
    pub physical_macro_width_nm: Option<u64>,
    /// `PhysicalMacroHeight`, the macro-image height in nanometres.
    pub physical_macro_height_nm: Option<u64>,
    /// `XOffsetFromSlideCentre`, in nanometres.
    pub x_offset_from_slide_centre_nm: Option<i64>,
    /// `YOffsetFromSlideCentre`, in nanometres.
    pub y_offset_from_slide_centre_nm: Option<i64>,

    /// Every key found under `[Virtual Microscope Specimen]`, keyed by raw INI
    /// name (case-preserved).
    ///
    /// Includes the typed fields above so callers that want to mirror the
    /// manifest as `hamamatsu.<Key>` properties don't have to remember which
    /// names were typed.
    pub extra: BTreeMap<String, String>,
}

impl Manifest {
    /// Resolve a tile-grid filename for tile `(col, row)`.
    pub fn image_file(&self, col: u32, row: u32) -> Option<&str> {
        self.image_files.get(&(col, row)).map(String::as_str)
    }

    /// Iterate every `(col, row, filename)` tile in row-major order, which is
    /// col-major within a row, so `(0,0), (1,0), ..., (cols-1, 0), (0,1), ...`.
    pub fn tiles(&self) -> impl Iterator<Item = (u32, u32, &str)> + '_ {
        let cols = self.no_jpeg_columns;
        let rows = self.no_jpeg_rows;
        (0..rows).flat_map(move |row| {
            (0..cols).filter_map(move |col| {
                self.image_files
                    .get(&(col, row))
                    .map(|s| (col, row, s.as_str()))
            })
        })
    }
}

/// Parse a `.vms` manifest from text.
pub fn parse_manifest(text: &str) -> Result<Manifest> {
    let mut in_target_section = false;
    let mut seen_target_section = false;
    let mut entries: BTreeMap<String, String> = BTreeMap::new();

    for (lineno, raw_line) in text.lines().enumerate() {
        let line = strip_inline_comment(raw_line.trim());
        if line.is_empty() {
            continue;
        }
        // INI section header.
        if let Some(stripped) = line.strip_prefix('[') {
            let header = stripped
                .strip_suffix(']')
                .ok_or_else(|| {
                    Error::InvalidFormat(format!(
                        "VMS manifest: unterminated section at line {}",
                        lineno + 1
                    ))
                })?
                .trim();
            in_target_section = header.eq_ignore_ascii_case(SECTION);
            if in_target_section {
                seen_target_section = true;
            }
            continue;
        }
        if !in_target_section {
            continue;
        }
        let (key, value) = match line.split_once('=') {
            Some(kv) => kv,
            None => continue, // garbage / continuation; skip silently
        };
        let key = key.trim();
        let value = value.trim().trim_end_matches(';').trim();
        if key.is_empty() {
            continue;
        }
        entries.insert(key.to_string(), value.to_string());
    }

    if !seen_target_section {
        return Err(Error::InvalidFormat(format!(
            "VMS manifest: missing [{}] section",
            SECTION
        )));
    }

    let no_layers = parse_required_u32(&entries, "NoLayers")?;
    if no_layers != 1 {
        return Err(Error::UnsupportedFormat(format!(
            "VMS NoLayers={no_layers}; only NoLayers=1 supported \
             (multi-focal-plane VMS is out of scope)"
        )));
    }
    let no_jpeg_columns = parse_required_u32(&entries, "NoJpegColumns")?;
    let no_jpeg_rows = parse_required_u32(&entries, "NoJpegRows")?;
    if no_jpeg_columns == 0 || no_jpeg_rows == 0 {
        return Err(Error::InvalidFormat(format!(
            "VMS manifest: tile grid {}x{} must be at least 1x1",
            no_jpeg_columns, no_jpeg_rows
        )));
    }

    // Walk image-file keys. `ImageFile=` is the (0,0) anchor.
    // `ImageFile(c,r)=` is the 2-tuple form; `ImageFile(z,c,r)=` is
    // the 3-tuple form (z must be 0 under our single-layer rule).
    let mut image_files: BTreeMap<(u32, u32), String> = BTreeMap::new();
    for (k, v) in &entries {
        if k == "ImageFile" {
            image_files.insert((0, 0), v.clone());
        } else if let Some(rest) = k.strip_prefix("ImageFile(") {
            let coords = rest
                .strip_suffix(')')
                .ok_or_else(|| {
                    Error::InvalidFormat(format!(
                        "VMS manifest: malformed key {k:?}"
                    ))
                })?;
            let parts: Vec<&str> = coords.split(',').map(str::trim).collect();
            let (z, col, row) = match parts.as_slice() {
                [c, r] => (
                    0u32,
                    parse_u32_field(k, c)?,
                    parse_u32_field(k, r)?,
                ),
                [z, c, r] => (
                    parse_u32_field(k, z)?,
                    parse_u32_field(k, c)?,
                    parse_u32_field(k, r)?,
                ),
                _ => {
                    return Err(Error::InvalidFormat(format!(
                        "VMS manifest: malformed ImageFile coords {k:?}"
                    )));
                }
            };
            if z != 0 {
                return Err(Error::UnsupportedFormat(format!(
                    "VMS manifest: ImageFile(z={z},...) - only focal \
                     plane 0 supported (single-layer constraint)"
                )));
            }
            if col >= no_jpeg_columns || row >= no_jpeg_rows {
                return Err(Error::InvalidFormat(format!(
                    "VMS manifest: tile {k:?} at ({col},{row}) \
                     outside grid {}x{}",
                    no_jpeg_columns, no_jpeg_rows
                )));
            }
            image_files.insert((col, row), v.clone());
        }
    }

    // A bare `ImageFile=` key stands in for tile (0, 0), so grid
    // completeness can only be judged once every explicit key has been
    // walked. Any cell still missing at that point is a manifest error.
    for col in 0..no_jpeg_columns {
        for row in 0..no_jpeg_rows {
            if !image_files.contains_key(&(col, row)) {
                return Err(Error::InvalidFormat(format!(
                    "VMS manifest: missing tile ({col},{row}); grid \
                     declared {}x{}",
                    no_jpeg_columns, no_jpeg_rows
                )));
            }
        }
    }

    let map_file = entries.get("MapFile").cloned();
    let optimisation_file = entries.get("OptimisationFile").cloned();
    let macro_image = entries.get("MacroImage").cloned();

    let source_lens = entries
        .get("SourceLens")
        .map(|s| {
            s.parse::<f64>().map_err(|e| {
                Error::InvalidFormat(format!("VMS SourceLens={s:?}: {e}"))
            })
        })
        .transpose()?;
    let physical_width_nm = parse_optional_u64(&entries, "PhysicalWidth")?;
    let physical_height_nm = parse_optional_u64(&entries, "PhysicalHeight")?;
    let physical_macro_width_nm = parse_optional_u64(&entries, "PhysicalMacroWidth")?;
    let physical_macro_height_nm = parse_optional_u64(&entries, "PhysicalMacroHeight")?;
    let x_offset_from_slide_centre_nm = parse_optional_i64(&entries, "XOffsetFromSlideCentre")?;
    let y_offset_from_slide_centre_nm = parse_optional_i64(&entries, "YOffsetFromSlideCentre")?;

    Ok(Manifest {
        no_layers,
        no_jpeg_columns,
        no_jpeg_rows,
        image_files,
        map_file,
        optimisation_file,
        macro_image,
        source_lens,
        physical_width_nm,
        physical_height_nm,
        physical_macro_width_nm,
        physical_macro_height_nm,
        x_offset_from_slide_centre_nm,
        y_offset_from_slide_centre_nm,
        extra: entries,
    })
}

/// The `what` that a manifest calls `name`, a file in the manifest's folder
/// `dir` or in one within it.
pub(crate) fn named_file(dir: &Path, name: &str, what: &str) -> Result<PathBuf> {
    // A name without folders is not looked for, since opening the file says
    // whether it is there, and asking first made an open a sixth slower.
    if !name.contains('\\') && Path::new(name).file_name() == Some(name.as_ref()) {
        return Ok(dir.join(name));
    }
    petunia_core::source::sibling(dir, name).ok_or_else(|| {
        let missing = std::io::Error::new(std::io::ErrorKind::NotFound, "no such file beside the manifest");
        in_file(what, &dir.join(name), missing)
    })
}

/// The error `e` of reading the `what` at `path`, saying so. An i/o error
/// stays one.
pub(crate) fn in_file(what: &str, path: &Path, e: impl Into<Error>) -> Error {
    match e.into() {
        Error::Io(e) => Error::Io(std::io::Error::new(e.kind(), format!("VMS {what} {}: {e}", path.display()))),
        e => Error::InvalidFormat(format!("VMS {what} {}: {e}", path.display())),
    }
}

/// The `what` at `path`, opened. The error of opening a file names it already.
pub(crate) fn open_named(path: &Path, what: &str) -> Result<Arc<dyn petunia_core::Source>> {
    petunia_core::source::open_file(path).map_err(|e| match e {
        Error::Io(e) => Error::Io(std::io::Error::new(e.kind(), format!("VMS {what} {e}"))),
        e => e,
    })
}

/// Read and parse a `.vms` manifest from disk.
pub fn parse_manifest_file(path: impl AsRef<Path>) -> Result<Manifest> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|e| in_file("manifest", path, e))?;
    // VMS files are Windows-style ASCII / Latin-1 in practice; treat
    // as UTF-8-ish via `from_utf8_lossy` so a stray non-ASCII byte
    // doesn't kill the parse.
    let text = String::from_utf8_lossy(&bytes);
    parse_manifest(text.as_ref())
}

fn strip_inline_comment(line: &str) -> &str {
    if line.starts_with('#') || line.starts_with(';') {
        return "";
    }
    line
}

fn parse_required_u32(entries: &BTreeMap<String, String>, key: &str) -> Result<u32> {
    let v = entries.get(key).ok_or_else(|| {
        Error::InvalidFormat(format!("VMS manifest: missing required key {key:?}"))
    })?;
    v.parse::<u32>().map_err(|e| {
        Error::InvalidFormat(format!("VMS manifest: {key}={v:?} not u32: {e}"))
    })
}

fn parse_u32_field(key: &str, raw: &str) -> Result<u32> {
    raw.parse::<u32>().map_err(|e| {
        Error::InvalidFormat(format!(
            "VMS manifest: {key:?} component {raw:?} not u32: {e}"
        ))
    })
}

fn parse_optional_u64(entries: &BTreeMap<String, String>, key: &str) -> Result<Option<u64>> {
    entries
        .get(key)
        .map(|s| {
            s.parse::<u64>().map_err(|e| {
                Error::InvalidFormat(format!("VMS manifest: {key}={s:?} not u64: {e}"))
            })
        })
        .transpose()
}

fn parse_optional_i64(entries: &BTreeMap<String, String>, key: &str) -> Result<Option<i64>> {
    entries
        .get(key)
        .map(|s| {
            s.parse::<i64>().map_err(|e| {
                Error::InvalidFormat(format!("VMS manifest: {key}={s:?} not i64: {e}"))
            })
        })
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_001_MANIFEST: &str = "[Virtual Microscope Specimen]\n\
NoLayers=1\n\
NoJpegColumns=2\n\
NoJpegRows=2\n\
ImageFile=CMU-1-40x - 2010-01-12 13.24.05.jpg\n\
ImageFile(1,0)=CMU-1-40x - 2010-01-12 13.24.05(1,0).jpg\n\
ImageFile(0,1)=CMU-1-40x - 2010-01-12 13.24.05(0,1).jpg\n\
ImageFile(1,1)=CMU-1-40x - 2010-01-12 13.24.05(1,1).jpg\n\
MapFile=CMU-1-40x - 2010-01-12 13.24.05_map2.jpg\n\
OptimisationFile=CMU-1-40x - 2010-01-12 13.24.05.opt\n\
AuthCode=635108335\n\
SourceLens=40.000000\n\
PhysicalWidth=23367500\n\
PhysicalHeight=17357904\n\
LayerSpacing=2032236150\n\
MacroImage=CMU-1-40x - 2010-01-12 13.24.05_macro.jpg\n\
PhysicalMacroWidth=76000000\n\
PhysicalMacroHeight=26000000\n\
XOffsetFromSlideCentre=4876667\n\
YOffsetFromSlideCentre=-2340000\n\
Reference=CMU-1-40x\n";

    #[test]
    fn parses_real_manifest_shape() {
        let m = parse_manifest(TEST_001_MANIFEST).expect("parse");
        assert_eq!(m.no_layers, 1);
        assert_eq!(m.no_jpeg_columns, 2);
        assert_eq!(m.no_jpeg_rows, 2);
        assert_eq!(m.image_files.len(), 4);
        assert_eq!(
            m.image_file(0, 0),
            Some("CMU-1-40x - 2010-01-12 13.24.05.jpg")
        );
        assert_eq!(
            m.image_file(1, 1),
            Some("CMU-1-40x - 2010-01-12 13.24.05(1,1).jpg")
        );
        assert_eq!(m.source_lens, Some(40.0));
        assert_eq!(m.physical_width_nm, Some(23367500));
        assert_eq!(m.physical_height_nm, Some(17357904));
        assert_eq!(m.physical_macro_width_nm, Some(76000000));
        assert_eq!(m.x_offset_from_slide_centre_nm, Some(4876667));
        assert_eq!(m.y_offset_from_slide_centre_nm, Some(-2340000));
        assert!(m.optimisation_file.is_some());
        assert!(m.map_file.is_some());
        assert!(m.macro_image.is_some());
        // Pass-through bag includes everything we typed plus the
        // unknowns (AuthCode, LayerSpacing, Reference).
        assert!(m.extra.contains_key("AuthCode"));
        assert!(m.extra.contains_key("Reference"));
    }

    #[test]
    fn rejects_multilayer() {
        let bad = TEST_001_MANIFEST.replace("NoLayers=1", "NoLayers=3");
        let err = parse_manifest(&bad).unwrap_err();
        match err {
            Error::UnsupportedFormat(s) => assert!(s.contains("NoLayers=3")),
            _ => panic!("expected UnsupportedFormat, got {err:?}"),
        }
    }

    #[test]
    fn rejects_missing_section() {
        let bad = "[Some Other Section]\nFoo=Bar\n";
        assert!(parse_manifest(bad).is_err());
    }

    #[test]
    fn rejects_missing_required_key() {
        let bad = "[Virtual Microscope Specimen]\nNoLayers=1\nNoJpegColumns=2\n";
        // Missing NoJpegRows.
        let err = parse_manifest(bad).unwrap_err();
        match err {
            Error::InvalidFormat(s) => assert!(s.contains("NoJpegRows")),
            _ => panic!("expected InvalidFormat"),
        }
    }

    #[test]
    fn rejects_missing_grid_cell() {
        let bad = "[Virtual Microscope Specimen]\n\
NoLayers=1\n\
NoJpegColumns=2\n\
NoJpegRows=1\n\
ImageFile=a.jpg\n"; // missing (1,0)
        let err = parse_manifest(bad).unwrap_err();
        match err {
            Error::InvalidFormat(s) => assert!(s.contains("missing tile")),
            _ => panic!("expected InvalidFormat"),
        }
    }

    #[test]
    fn accepts_3tuple_image_file_with_z_zero() {
        let txt = "[Virtual Microscope Specimen]\n\
NoLayers=1\n\
NoJpegColumns=1\n\
NoJpegRows=1\n\
ImageFile(0,0,0)=hello.jpg\n";
        let m = parse_manifest(txt).expect("parse");
        assert_eq!(m.image_file(0, 0), Some("hello.jpg"));
    }

    #[test]
    fn rejects_3tuple_image_file_with_nonzero_z() {
        let txt = "[Virtual Microscope Specimen]\n\
NoLayers=1\n\
NoJpegColumns=1\n\
NoJpegRows=1\n\
ImageFile(1,0,0)=z1.jpg\n";
        let err = parse_manifest(txt).unwrap_err();
        match err {
            Error::UnsupportedFormat(s) => assert!(s.contains("focal plane 0")),
            _ => panic!("expected UnsupportedFormat"),
        }
    }

    #[test]
    fn trailing_semicolon_is_stripped() {
        // The spec notes PhysicalMacroHeight is sometimes emitted
        // with a trailing semicolon.
        let txt = "[Virtual Microscope Specimen]\n\
NoLayers=1\n\
NoJpegColumns=1\n\
NoJpegRows=1\n\
ImageFile=a.jpg\n\
PhysicalMacroHeight=26000000;\n";
        let m = parse_manifest(txt).expect("parse");
        assert_eq!(m.physical_macro_height_nm, Some(26000000));
    }
}
