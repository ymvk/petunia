// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Slide-position-buffer parser.
//!
//! The position buffer holds one record per camera position, not per sub-tile,
//! saying whether that position has tile data and where it sits in pixel space.
//! Each record is 9 bytes, a `u8` flag then `x` and `y` as little-endian `i32`.
//!
//! It lives in one of two places, by slide version. Older slides use a
//! non-hierarchical layer named `VIMSLIDE_POSITION_BUFFER` holding raw records;
//! newer ones use `StitchingIntensityLayer` holding DEFLATE-compressed records.
//!
//! Either way the blob is referenced by an `Index.dat` non-hierarchical record.
//! Its first 296 bytes mirror the `Data*.dat` header layout, and the position
//! records follow.
//!
//! Positions come back in camera-image pixels, the full resolution that
//! `IMAGENUMBER_X` and `DIGITIZER_WIDTH` count. A slide re-saved at a reduced
//! resolution records them in its own level-0 pixels, and they are scaled up
//! here by its level-0 `2 ^ IMAGE_CONCAT_FACTOR`.

use crate::data_files::DataFiles;
use crate::error::{Error, Result};
use crate::index::IndexData;
use crate::manifest::Manifest;

/// The bytes of one record.
const RECORD_LEN: usize = 9;

/// Per-camera-position record from the slide-position buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Position {
    /// `1` when the position has tile data (per
    /// `CURRENT_SLIDE_VERSION >= 1.9`); always `0` on older
    /// slides where the flag is unused.
    pub flag: u8,
    /// X-coordinate of the camera position, in camera-image pixels.
    ///
    /// May be negative.
    pub x: i32,
    /// Y-coordinate of the camera position, in camera-image pixels.
    ///
    /// May be negative.
    pub y: i32,
}

impl Position {
    /// `true` when the slide-position-buffer flag indicates this position has
    /// tile data.
    ///
    /// Older slides always emit flag=0 regardless, so callers should also treat
    /// all-zero position buffers as "every position is populated".
    pub fn populated(&self) -> bool {
        self.flag != 0
    }
}

/// Parsed slide-position buffer, indexed row-major as
/// `positions[image_y * IMAGENUMBER_X + image_x]`.
#[derive(Debug, Clone, Default)]
pub struct PositionBuffer {
    /// `IMAGENUMBER_X * IMAGENUMBER_Y` entries.
    pub positions: Vec<Position>,
    /// `true` when the source blob was DEFLATE-compressed
    /// (newer-style v2.2 layout); `false` for the raw v1.x
    /// layout.
    pub compressed: bool,
    /// `true` when at least one position carries a non-zero flag.
    ///
    /// An older slide sets every flag to 0, so a present but uniformly zero
    /// buffer says nothing about sparsity.
    pub has_meaningful_flags: bool,
}

impl PositionBuffer {
    /// Number of positions advertised.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// `(image_x, image_y) -> Option<&Position>`, returning `None`
    /// when the indices fall outside the buffer.
    pub fn at(&self, image_x: u32, image_y: u32, stride_x: u32) -> Option<&Position> {
        let idx = image_y as usize * stride_x as usize + image_x as usize;
        self.positions.get(idx)
    }

    /// Whether to trust the populated-flag during sparse-tile detection.
    ///
    /// Returns `true` only when at least one position carries a non-zero flag
    /// and the source layout supports the flag, meaning compressed v2.2 or
    /// v1.9+ raw. Telling v1.9+ apart from an older v1.x raw layout is not
    /// cheap, so raw with all-zero flags is read as a flag that says nothing,
    /// and every position is assumed populated.
    pub fn flag_is_authoritative(&self) -> bool {
        self.has_meaningful_flags
    }
}

/// Locate and decode the slide-position buffer, if any.
///
/// Returns `Ok(None)` when neither the v2.2 nor the v1.x location carries a
/// record. Some fixtures ship none, and that case is read as every position
/// being populated.
pub fn open(
    manifest: &Manifest,
    index: &IndexData,
    data_files: &DataFiles,
) -> Result<Option<PositionBuffer>> {
    let expected = manifest.position_count();
    if expected == 0 {
        return Ok(None);
    }

    // Try v2.2 first (DEFLATE'd via miniz_oxide), then fall back
    // to v1.x (raw 9-byte-per-position).
    if let Some(buf) = try_v22(manifest, index, data_files)? {
        return Ok(Some(buf));
    }
    if let Some(buf) = try_v1x(manifest, index, data_files)? {
        return Ok(Some(buf));
    }
    Ok(None)
}

fn try_v22(
    manifest: &Manifest,
    index: &IndexData,
    data_files: &DataFiles,
) -> Result<Option<PositionBuffer>> {
    let Some((layer_idx, value_idx)) = find_nonhier(manifest, "StitchingIntensityLayer", "StitchingIntensityLevel") else {
        return Ok(None);
    };
    let Some(record) = lookup_nonhier_record(index, layer_idx, value_idx) else {
        return Ok(None);
    };
    let Some(entry) = record.entries.first() else {
        return Ok(None);
    };
    // The blob bytes ARE the DEFLATE'd position records - the
    // index entry's offset already points past any Data*.dat
    // header.
    let blob = data_files.range(entry.file, entry.offset, entry.length)?;
    let raw = inflate_records(&blob, manifest).map_err(|e| {
        Error::InvalidFormat(format!(
            "MIRAX position buffer (v2.2): DEFLATE decompress failed: {e}"
        ))
    })?;
    let buf = decode_position_records(&raw, manifest, true)?;
    Ok(Some(buf))
}

fn try_v1x(
    manifest: &Manifest,
    index: &IndexData,
    data_files: &DataFiles,
) -> Result<Option<PositionBuffer>> {
    let Some((layer_idx, value_idx)) = find_nonhier(manifest, "VIMSLIDE_POSITION_BUFFER", "default") else {
        return Ok(None);
    };
    let Some(record) = lookup_nonhier_record(index, layer_idx, value_idx) else {
        return Ok(None);
    };
    let Some(entry) = record.entries.first() else {
        return Ok(None);
    };
    let blob = data_files.range(entry.file, entry.offset, entry.length)?;
    let buf = decode_position_records(&blob, manifest, false)?;
    Ok(Some(buf))
}

fn find_nonhier(
    manifest: &Manifest,
    layer_name: &str,
    value_name: &str,
) -> Option<(u32, u32)> {
    for (lx, layer) in manifest.hierarchical.nonhier_layers.iter().enumerate() {
        if layer.name != layer_name {
            continue;
        }
        for (vy, val) in layer.values.iter().enumerate() {
            if val.name == value_name {
                return Some((lx as u32, vy as u32));
            }
        }
    }
    None
}

fn lookup_nonhier_record(
    index: &IndexData,
    layer_idx: u32,
    value_idx: u32,
) -> Option<&crate::index::NonhierRecord> {
    index
        .nonhier_records
        .iter()
        .find(|r| r.layer_index == layer_idx && r.value_index == value_idx)
}

fn inflate_records(input: &[u8], manifest: &Manifest) -> petunia_core::Result<Vec<u8>> {
    // The manifest says how many records there are, and a blob that holds more
    // or fewer still inflates.
    let len = usize::try_from(manifest.position_count()).unwrap_or(usize::MAX).saturating_mul(RECORD_LEN);
    // Some MIRAX writers ship raw DEFLATE without the 2-byte zlib header, so
    // fall back to the raw-deflate decoder.
    petunia_codec::deflate::inflate_zlib_sized(input, len).or_else(|_| petunia_codec::deflate::inflate_raw_sized(input, len))
}

fn decode_position_records(
    bytes: &[u8],
    manifest: &Manifest,
    compressed: bool,
) -> Result<PositionBuffer> {
    if bytes.len() < RECORD_LEN {
        return Ok(PositionBuffer {
            positions: Vec::new(),
            compressed,
            has_meaningful_flags: false,
        });
    }
    let n_positions = bytes.len() / RECORD_LEN;
    let expected = manifest.position_count();
    // Tolerate the buffer being smaller (some fixtures truncate
    // the trailing all-zero rows) or slightly larger (alignment
    // padding); just decode what we have, capped at expected.
    let cap = (n_positions as u64).min(expected) as usize;
    let scale = position_scale(manifest)?;
    let mut positions = Vec::with_capacity(cap);
    let mut has_flag = false;
    for i in 0..cap {
        let off = i * RECORD_LEN;
        let flag = bytes[off];
        let x = i32::from_le_bytes([
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
            bytes[off + 4],
        ]);
        let y = i32::from_le_bytes([
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
            bytes[off + 8],
        ]);
        if flag != 0 {
            has_flag = true;
        }
        let (Some(x), Some(y)) = (x.checked_mul(scale), y.checked_mul(scale)) else {
            return Err(Error::InvalidFormat(format!(
                "MIRAX position buffer: camera {i} at ({x}, {y}) overflows scaled by {scale}"
            )));
        };
        positions.push(Position { flag, x, y });
    }
    Ok(PositionBuffer {
        positions,
        compressed,
        has_meaningful_flags: has_flag,
    })
}

/// How many camera-image pixels one recorded position unit spans.
///
/// A slide re-saved at a reduced resolution records its positions in its
/// level-0 pixels, each of which spans the level's `2 ^ IMAGE_CONCAT_FACTOR`
/// camera-image pixels per axis. An original scan's level 0 has a factor of 0.
fn position_scale(manifest: &Manifest) -> Result<i32> {
    let exp = manifest.layer_level(0, 0).and_then(|l| l.concat_factor).unwrap_or(0);
    if exp >= 30 {
        return Err(Error::InvalidFormat(format!(
            "MIRAX level-0 IMAGE_CONCAT_FACTOR too large: {exp}"
        )));
    }
    Ok(1i32 << exp)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synth_records(n: usize, set_flag: bool) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 9);
        for i in 0..n as i32 {
            out.push(if set_flag { 1 } else { 0 });
            out.extend_from_slice(&(i * 100).to_le_bytes());
            out.extend_from_slice(&(i * 200).to_le_bytes());
        }
        out
    }

    fn make_synth_manifest(image_x: u32, image_y: u32) -> crate::manifest::Manifest {
        crate::manifest::Manifest {
            general: crate::manifest::General {
                slide_version: None,
                current_slide_version: None,
                slide_id: None,
                slide_name: None,
                project_name: None,
                slide_creation_datetime: None,
                camera_type: None,
                objective_magnification: Some(20.0),
                objective_name: None,
                slide_type: None,
                image_number_x: image_x,
                image_number_y: image_y,
                overlap_um_x: 0.0,
                overlap_um_y: 0.0,
                camera_image_divisions_per_side: 4,
            },
            hierarchical: crate::manifest::Hierarchical {
                index_file: "Index.dat".into(),
                page_element_count: 0,
                page_length: None,
                hier_count: 0,
                nonhier_count: 0,
                hier_layers: vec![],
                nonhier_layers: vec![],
            },
            data_files: Default::default(),
            layer_levels: Default::default(),
            nonhier_levels: Default::default(),
            raw: Default::default(),
        }
    }

    #[test]
    fn decodes_raw_positions_without_flags() {
        // IMAGENUMBER 8x8 with divisions=4 -> 2x2 = 4 camera
        // frames, matching the 4 synthetic records.
        let m = make_synth_manifest(8, 8);
        let bytes = make_synth_records(4, false);
        let buf = decode_position_records(&bytes, &m, false).unwrap();
        assert_eq!(buf.len(), 4);
        assert_eq!(buf.positions[0], Position { flag: 0, x: 0, y: 0 });
        assert_eq!(buf.positions[3], Position { flag: 0, x: 300, y: 600 });
        assert!(!buf.has_meaningful_flags);
    }

    #[test]
    fn decodes_raw_positions_with_flags() {
        let m = make_synth_manifest(8, 8);
        let bytes = make_synth_records(4, true);
        let buf = decode_position_records(&bytes, &m, false).unwrap();
        assert!(buf.has_meaningful_flags);
        assert!(buf.positions[0].populated());
    }

    /// A slide re-saved at 1/16 (level-0 factor 4) records its positions in
    /// its own pixels, and they come back 16 times larger.
    #[test]
    fn scales_a_resaved_slides_positions_to_camera_pixels() {
        let mut m = make_synth_manifest(8, 8);
        m.layer_levels.insert(
            (0, 0),
            crate::manifest::LayerLevel {
                section: "LAYER_0_LEVEL_0_SECTION".into(),
                image_format: Some("JPEG".into()),
                digitizer_width: Some(340),
                digitizer_height: Some(256),
                mpp_x: None,
                mpp_y: None,
                fill_color_bgr: None,
                concat_factor: Some(4),
                overlap_x: Some(7.5),
                overlap_y: Some(7.5),
                raw: Default::default(),
            },
        );
        let bytes = make_synth_records(4, true);
        let buf = decode_position_records(&bytes, &m, false).unwrap();
        assert_eq!(buf.positions[0], Position { flag: 1, x: 0, y: 0 });
        assert_eq!(buf.positions[3], Position { flag: 1, x: 300 * 16, y: 600 * 16 });

        // A record too far out to scale is refused, not wrapped.
        let mut far = make_synth_records(1, true);
        far[1..5].copy_from_slice(&(i32::MAX / 8).to_le_bytes());
        assert!(decode_position_records(&far, &m, false).is_err());
    }

    #[test]
    fn caps_at_manifest_position_count() {
        // IMAGENUMBER 4x8 / divisions=4 -> 1x2 = 2 camera frames.
        let m = make_synth_manifest(4, 8);
        let bytes = make_synth_records(8, true);
        let buf = decode_position_records(&bytes, &m, false).unwrap();
        // Only 2 camera frames are taken.
        assert_eq!(buf.len(), 2);
    }

    /// The records inflate into room for as many as the manifest states, with
    /// or without the zlib header, and a blob that holds fewer or more does too.
    #[test]
    fn inflates_the_records_a_manifest_states() {
        for held in [4, 1, 9] {
            // Four camera frames.
            let m = make_synth_manifest(8, 8);
            let records = make_synth_records(held, true);
            let zlib = petunia_codec::deflate::compress_zlib(&records, 6);
            for blob in [&zlib[..], &zlib[2..zlib.len() - 4]] {
                let raw = inflate_records(blob, &m).unwrap();
                assert_eq!(raw, records);
                assert!(held != 4 || raw.capacity() == raw.len());
            }
            assert!(inflate_records(&zlib[..zlib.len() / 2], &m).is_err());
        }
        // A manifest may state more than any file holds.
        let zlib = petunia_codec::deflate::compress_zlib(&make_synth_records(4, true), 6);
        assert_eq!(inflate_records(&zlib, &make_synth_manifest(u32::MAX, u32::MAX)).unwrap().len(), 36);
    }
}
