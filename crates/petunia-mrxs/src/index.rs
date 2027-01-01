// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! `Index.dat` parser.
//!
//! MIRAX has no published specification. The layout below is what real slides
//! carry, with all integers little-endian.
//!
//! ```text
//! [0..5)        : 5-byte ASCII version
//! [5..37)       : 32-byte ASCII (or UTF-16LE-truncated) slide ID
//! [37..41)      : u32 little-endian -> offset of hier-root table
//! [41..45)      : u32 little-endian -> offset of nonhier-root table
//! ```
//!
//! Each root table has one `u32` per `VAL` declared in the
//! [`crate::manifest::Hierarchical`] block. The flat ordering is
//! `HIER_0_VAL_0..N, HIER_1_VAL_0..M, ...` (and similarly
//! `NONHIER_*`). Each pointer is the file offset of the head of a
//! linked list of pages. The first page always reports
//! `count = 0` and just chains forward; the last page in the
//! chain has `next = 0`.
//!
//! A page header is `[u32 count, u32 next, ...entries]`.
//!
//! A hier entry is 16 bytes of `[u32 image, u32 offset, u32 length, u32 file]`,
//! and a nonhier entry is 20 bytes of
//! `[u32 pad, u32 pad, u32 offset, u32 length, u32 file]`.

use crate::error::{Error, Result};
use crate::manifest::Manifest;

/// One hierarchical record's data, corresponding to one `HIER_X_VAL_Y` in the
/// Slidedat.
///
/// Names the VAL and where its pages start. Its entries, one per populated
/// tile position, run to tens of thousands at the base level, so a slide
/// opens without reading them and a level walks its own when first read.
#[derive(Debug, Clone, Default)]
pub struct HierRecord {
    /// Section name from the Slidedat (e.g.
    /// `LAYER_0_LEVEL_0_SECTION`) so callers can join with
    /// [`crate::manifest::LayerLevel`] without re-walking.
    pub section: String,
    /// Owner layer / value indices from the manifest.
    pub layer_index: u32,
    pub value_index: u32,
    /// The offset in `Index.dat` of the first page of the record's entries,
    /// or 0 for none. The entries stay there until a level is read, when
    /// [`hier_entries`] walks them.
    pub head: u32,
}

/// Hier entry, holding an image position and an (offset, length) into Data
/// file number `file`.
#[derive(Debug, Clone, Copy)]
pub struct HierEntry {
    /// `image_y * IMAGENUMBER_X + image_x` (flat camera-position
    /// index at this zoom level's downsampled grid).
    pub image: u32,
    pub offset: u32,
    pub length: u32,
    pub file: u32,
}

/// One nonhierarchical record (associated images / metadata).
#[derive(Debug, Clone, Default)]
pub struct NonhierRecord {
    pub section: String,
    pub layer_index: u32,
    pub value_index: u32,
    pub entries: Vec<NonhierEntry>,
}

/// Nonhier entry. The two leading `u32`s are typically 0 and are kept only
/// for forensics, and the (offset, length, file) triple is what the reader
/// uses.
#[derive(Debug, Clone, Copy)]
pub struct NonhierEntry {
    pub pad1: u32,
    pub pad2: u32,
    pub offset: u32,
    pub length: u32,
    pub file: u32,
}

/// Parsed Index.dat.
#[derive(Debug, Clone)]
pub struct IndexData {
    pub version: String,
    pub slide_id: String,
    pub hier_records: Vec<HierRecord>,
    pub nonhier_records: Vec<NonhierRecord>,
}

impl IndexData {
    /// Find a hier record by its section name (e.g. `LAYER_0_LEVEL_3_SECTION`).
    ///
    /// Returns `None` if no record claims that section.
    pub fn hier_by_section(&self, section: &str) -> Option<&HierRecord> {
        self.hier_records.iter().find(|r| r.section == section)
    }

    /// Find a nonhier record by section name.
    pub fn nonhier_by_section(&self, section: &str) -> Option<&NonhierRecord> {
        self.nonhier_records.iter().find(|r| r.section == section)
    }
}

/// Parse Index.dat bytes against an already-parsed Manifest.
///
/// The Manifest is needed because Index.dat does not self-describe how many
/// records each root table holds. That count is `Σ HIER_X_COUNT` or
/// `Σ NONHIER_X_COUNT` from the manifest.
pub fn parse(bytes: &[u8], manifest: &Manifest) -> Result<IndexData> {
    if bytes.len() < 5 + 32 + 4 + 4 {
        return Err(Error::InvalidFormat(format!(
            "MIRAX Index.dat: file too short ({} bytes)",
            bytes.len()
        )));
    }
    let version = decode_ascii(&bytes[0..5]);
    let slide_id = decode_slide_id(&bytes[5..37]);
    let hier_root = u32_at(bytes, 37)? as usize;
    let nonhier_root = u32_at(bytes, 41)? as usize;

    let hier_total: u32 = manifest
        .hierarchical
        .hier_layers
        .iter()
        .map(|l| l.values.len() as u32)
        .sum();
    let nonhier_total: u32 = manifest
        .hierarchical
        .nonhier_layers
        .iter()
        .map(|l| l.values.len() as u32)
        .sum();

    let hier_records = root_heads(bytes, hier_root, hier_total as usize)?;
    let nonhier_records = walk_root::<NonhierEntry>(
        bytes,
        nonhier_root,
        nonhier_total as usize,
        20,
        decode_nonhier_entry,
    )?;

    // Stamp section / layer / value identity from the manifest.
    let labelled_hier = label_hier(&manifest.hierarchical.hier_layers, hier_records);
    let labelled_nonhier = label_nonhier(&manifest.hierarchical.nonhier_layers, nonhier_records);

    Ok(IndexData {
        version,
        slide_id,
        hier_records: labelled_hier,
        nonhier_records: labelled_nonhier,
    })
}

fn label_hier(layers: &[crate::manifest::HierLayer], heads: Vec<u32>) -> Vec<HierRecord> {
    let mut out = Vec::with_capacity(heads.len());
    let mut iter = heads.into_iter();
    for (lx, layer) in layers.iter().enumerate() {
        for (vy, val) in layer.values.iter().enumerate() {
            out.push(HierRecord {
                section: val.section.clone(),
                layer_index: lx as u32,
                value_index: vy as u32,
                head: iter.next().unwrap_or_default(),
            });
        }
    }
    out
}

fn label_nonhier(
    layers: &[crate::manifest::HierLayer],
    raw: Vec<(u32, Vec<NonhierEntry>)>,
) -> Vec<NonhierRecord> {
    let mut out = Vec::with_capacity(raw.len());
    let mut iter = raw.into_iter();
    for (lx, layer) in layers.iter().enumerate() {
        for (vy, val) in layer.values.iter().enumerate() {
            let (_, entries) = iter.next().unwrap_or_default();
            out.push(NonhierRecord {
                section: val.section.clone(),
                layer_index: lx as u32,
                value_index: vy as u32,
                entries,
            });
        }
    }
    out
}

/// The `count` `u32` pointers of the root table at `root_offset`, each the
/// offset of a record's first page, or 0 for an empty record.
///
/// # Errors
///
/// [`Error::InvalidFormat`] when the table runs past the end of `bytes`.
fn root_heads(bytes: &[u8], root_offset: usize, record_count: usize) -> Result<Vec<u32>> {
    if record_count == 0 {
        return Ok(Vec::new());
    }
    let table_end = root_offset
        .checked_add(record_count * 4)
        .ok_or_else(|| Error::InvalidFormat("MIRAX Index.dat: root table arithmetic overflow".into()))?;
    if table_end > bytes.len() {
        return Err(Error::InvalidFormat(format!(
            "MIRAX Index.dat: root table extends past EOF \
             ({record_count} pointers at offset {root_offset}; file len {})",
            bytes.len()
        )));
    }
    (0..record_count).map(|i| u32_at(bytes, root_offset + i * 4)).collect()
}

/// Walk one root table of `count` `u32` pointers, each pointing at the head
/// of a linked list of pages, into each list's head and entries.
///
/// A page belongs to one record, so the records' pages together are no longer
/// than `bytes`, and a table that chains more is refused.
fn walk_root<T: Copy>(
    bytes: &[u8],
    root_offset: usize,
    record_count: usize,
    entry_size: usize,
    decode_entry: fn(&[u8]) -> T,
) -> Result<Vec<(u32, Vec<T>)>> {
    let mut left = bytes.len();
    root_heads(bytes, root_offset, record_count)?
        .into_iter()
        .map(|head| {
            let mut entries = Vec::new();
            visit_pages(bytes, head as usize, &mut left, entry_size, decode_entry, |e| {
                entries.push(e);
                true
            })?;
            Ok((head, entries))
        })
        .collect()
}

/// The entries of the hier record whose pages start at `head` of `bytes`,
/// the `Index.dat` the record was read from.
///
/// # Errors
///
/// As [`parse`], for a page that runs past `bytes` or a chain that loops.
pub fn hier_entries(bytes: &[u8], head: u32) -> Result<Vec<HierEntry>> {
    // Count first, so a record of tens of thousands of entries lands in one
    // allocation. A malformed chain stops the count, and the walk reports it.
    // Each page has a header of its own, so there are no more than fit.
    let (mut total, mut at, mut pages) = (0usize, head as usize, 0usize);
    while at != 0 && at + 8 <= bytes.len() && pages <= bytes.len() / 8 {
        total += u32_at(bytes, at)? as usize;
        at = u32_at(bytes, at + 4)? as usize;
        pages += 1;
    }
    let mut entries = Vec::with_capacity(total.min(bytes.len() / 16));
    visit_hier_entries(bytes, head, |e| {
        entries.push(e);
        true
    })?;
    Ok(entries)
}

/// Hand `visit` each entry of the hier record whose pages start at `head`, in
/// order, until it returns `false`.
///
/// # Errors
///
/// As [`hier_entries`].
pub(crate) fn visit_hier_entries(bytes: &[u8], head: u32, visit: impl FnMut(HierEntry) -> bool) -> Result<()> {
    visit_pages(bytes, head as usize, &mut bytes.len(), 16, decode_hier_entry, visit)
}

/// Hand `visit` each entry of the record whose pages chain from
/// `page_offset`, or none where that is 0, in order, until it returns `false`.
///
/// Every page is a part of `bytes` of its own, so the pages of a chain that
/// ends are no longer than `bytes` together. `left` is how many bytes the
/// chain may still take, and the length of each page is taken from it.
///
/// # Errors
///
/// [`Error::InvalidFormat`] for a page past the end of `bytes` or a chain
/// that comes back to a page it has been through.
fn visit_pages<T>(
    bytes: &[u8],
    mut page_offset: usize,
    left: &mut usize,
    entry_size: usize,
    decode_entry: fn(&[u8]) -> T,
    mut visit: impl FnMut(T) -> bool,
) -> Result<()> {
    while page_offset != 0 {
        if page_offset + 8 > bytes.len() {
            return Err(Error::InvalidFormat(format!(
                "MIRAX Index.dat: page header at {page_offset} past EOF"
            )));
        }
        let count = u32_at(bytes, page_offset)? as usize;
        let next = u32_at(bytes, page_offset + 4)? as usize;
        let body_start = page_offset + 8;
        let body_end = body_start
            .checked_add(count * entry_size)
            .ok_or_else(|| Error::InvalidFormat("MIRAX Index.dat: page body overflow".into()))?;
        if body_end > bytes.len() {
            return Err(Error::InvalidFormat(format!(
                "MIRAX Index.dat: page at {page_offset} body extends past EOF"
            )));
        }
        *left = left.checked_sub(body_end - page_offset).ok_or_else(|| {
            Error::InvalidFormat("MIRAX Index.dat: page-chain longer than the file, suspected loop".into())
        })?;
        for entry in bytes[body_start..body_end].chunks_exact(entry_size) {
            if !visit(decode_entry(entry)) {
                return Ok(());
            }
        }
        page_offset = next;
    }
    Ok(())
}

fn decode_hier_entry(b: &[u8]) -> HierEntry {
    HierEntry {
        image: u32_le(&b[0..4]),
        offset: u32_le(&b[4..8]),
        length: u32_le(&b[8..12]),
        file: u32_le(&b[12..16]),
    }
}

fn decode_nonhier_entry(b: &[u8]) -> NonhierEntry {
    NonhierEntry {
        pad1: u32_le(&b[0..4]),
        pad2: u32_le(&b[4..8]),
        offset: u32_le(&b[8..12]),
        length: u32_le(&b[12..16]),
        file: u32_le(&b[16..20]),
    }
}

fn u32_at(bytes: &[u8], off: usize) -> Result<u32> {
    if off + 4 > bytes.len() {
        return Err(Error::InvalidFormat(format!(
            "MIRAX Index.dat: u32 read at {off} past EOF"
        )));
    }
    Ok(u32_le(&bytes[off..off + 4]))
}

fn u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn decode_ascii(b: &[u8]) -> String {
    let trimmed = b
        .iter()
        .take_while(|&&c| c != 0)
        .copied()
        .collect::<Vec<u8>>();
    String::from_utf8_lossy(&trimmed).into_owned()
}

/// Newer MIRAX slides encode the slide ID as UTF-16LE, which truncates to the
/// first half of the 32-byte field when read as ASCII.
///
/// Detect by checking for interleaved 0 bytes; if so, decode as UTF-16LE.
fn decode_slide_id(b: &[u8]) -> String {
    let utf16ish = b.len() >= 2 && b[1] == 0 && b[3] == 0;
    if utf16ish {
        let chars: Vec<u16> = b
            .as_chunks::<2>().0.iter()
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .take_while(|&u| u != 0)
            .collect();
        String::from_utf16_lossy(&chars)
    } else {
        decode_ascii(b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::{HierLayer, HierValue, Hierarchical};

    fn synth_manifest_with_one_hier_one_nonhier() -> crate::manifest::Manifest {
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
                image_number_x: 10,
                image_number_y: 10,
                overlap_um_x: 0.0,
                overlap_um_y: 0.0,
                camera_image_divisions_per_side: 4,
            },
            hierarchical: Hierarchical {
                index_file: "Index.dat".into(),
                page_element_count: 128,
                page_length: Some(2048),
                hier_count: 1,
                nonhier_count: 1,
                hier_layers: vec![HierLayer {
                    name: "zoom".into(),
                    default: 0,
                    section: "LAYER_0_SECTION".into(),
                    values: vec![HierValue {
                        name: "ZoomLevel_0".into(),
                        section: "LAYER_0_LEVEL_0_SECTION".into(),
                        image_number_x: None,
                        image_number_y: None,
                    }],
                }],
                nonhier_layers: vec![HierLayer {
                    name: "scan".into(),
                    default: 0,
                    section: "NONHIERLAYER_0_SECTION".into(),
                    values: vec![HierValue {
                        name: "ScanDataLayer_SlideThumbnail".into(),
                        section: "NONHIERLAYER_0_LEVEL_0_SECTION".into(),
                        image_number_x: Some(1),
                        image_number_y: Some(1),
                    }],
                }],
            },
            data_files: Default::default(),
            layer_levels: Default::default(),
            nonhier_levels: Default::default(),
            raw: Default::default(),
        }
    }

    fn build_synthetic_index() -> Vec<u8> {
        // Layout:
        //   [0..5)   "01.02"
        //   [5..37)  slide_id (zero-padded ASCII)
        //   [37..41) hier_root pointer = 64
        //   [41..45) nonhier_root pointer = 96
        //   [45..64) padding (19 bytes)
        //   [64..68) hier_root[0] = 128 (hier record 0 head page)
        //   [68..96) padding (28 bytes)
        //   [96..100) nonhier_root[0] = 200 (nonhier record 0 head page)
        //   [100..128) padding
        //   [128..) hier page 1: count=2, next=0, then 2 hier entries
        //   ...
        //   [200..) nonhier page 1: count=1, next=0, then 1 nonhier entry
        let mut buf = vec![0u8; 256];
        buf[0..5].copy_from_slice(b"01.02");
        let id = b"DEADBEEFCAFEBABE";
        buf[5..5 + id.len()].copy_from_slice(id);
        // Roots.
        buf[37..41].copy_from_slice(&64u32.to_le_bytes());
        buf[41..45].copy_from_slice(&96u32.to_le_bytes());
        // Hier root[0].
        buf[64..68].copy_from_slice(&128u32.to_le_bytes());
        // Nonhier root[0].
        buf[96..100].copy_from_slice(&200u32.to_le_bytes());
        // Hier page at 128: count=2, next=0.
        buf[128..132].copy_from_slice(&2u32.to_le_bytes());
        buf[132..136].copy_from_slice(&0u32.to_le_bytes());
        // Hier entries (16 bytes each).
        let entries = [
            (0u32, 1024u32, 4096u32, 0u32),
            (1u32, 5120u32, 4096u32, 0u32),
        ];
        let mut p = 136;
        for (img, off, len, file) in entries {
            buf[p..p + 4].copy_from_slice(&img.to_le_bytes());
            buf[p + 4..p + 8].copy_from_slice(&off.to_le_bytes());
            buf[p + 8..p + 12].copy_from_slice(&len.to_le_bytes());
            buf[p + 12..p + 16].copy_from_slice(&file.to_le_bytes());
            p += 16;
        }
        // Nonhier page at 200: count=1, next=0.
        buf[200..204].copy_from_slice(&1u32.to_le_bytes());
        buf[204..208].copy_from_slice(&0u32.to_le_bytes());
        // Nonhier entry (20 bytes): pad, pad, offset, length, file.
        let nh = (0u32, 0u32, 16384u32, 65536u32, 1u32);
        let mut p = 208;
        buf[p..p + 4].copy_from_slice(&nh.0.to_le_bytes());
        buf[p + 4..p + 8].copy_from_slice(&nh.1.to_le_bytes());
        buf[p + 8..p + 12].copy_from_slice(&nh.2.to_le_bytes());
        buf[p + 12..p + 16].copy_from_slice(&nh.3.to_le_bytes());
        buf[p + 16..p + 20].copy_from_slice(&nh.4.to_le_bytes());
        p += 20;
        let _ = p;
        buf
    }

    #[test]
    fn parses_synthetic_index() {
        let bytes = build_synthetic_index();
        let m = synth_manifest_with_one_hier_one_nonhier();
        let idx = parse(&bytes, &m).expect("parse");
        assert_eq!(idx.version, "01.02");
        assert!(idx.slide_id.starts_with("DEADBEEF"));
        assert_eq!(idx.hier_records.len(), 1);
        assert_eq!(idx.hier_records[0].section, "LAYER_0_LEVEL_0_SECTION");
        let entries = hier_entries(&bytes, idx.hier_records[0].head).expect("entries");
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].image, 0);
        assert_eq!(entries[0].offset, 1024);
        assert_eq!(entries[1].image, 1);
        assert_eq!(idx.nonhier_records.len(), 1);
        assert_eq!(
            idx.nonhier_records[0].section,
            "NONHIERLAYER_0_LEVEL_0_SECTION"
        );
        assert_eq!(idx.nonhier_records[0].entries[0].offset, 16384);
        assert_eq!(idx.nonhier_records[0].entries[0].length, 65536);
        assert_eq!(idx.nonhier_records[0].entries[0].file, 1);
    }

    #[test]
    fn empty_root_pointer_yields_empty_record() {
        // Build an index where hier_root[0] = 0 (empty list).
        let mut buf = vec![0u8; 128];
        buf[0..5].copy_from_slice(b"01.02");
        buf[37..41].copy_from_slice(&64u32.to_le_bytes());
        buf[41..45].copy_from_slice(&96u32.to_le_bytes());
        // Both root entries already 0 from zero-init.
        let m = synth_manifest_with_one_hier_one_nonhier();
        let idx = parse(&buf, &m).expect("parse");
        assert_eq!(idx.hier_records[0].head, 0);
        assert_eq!(idx.nonhier_records[0].entries.len(), 0);
    }

    /// Pages that chain in a circle are walked for as many bytes as the file
    /// has and no further, whether the circle is one page or several and
    /// whether they hold entries.
    #[test]
    fn a_chain_that_loops_is_left_once_it_is_longer_than_the_file() {
        for (next, count) in [(128u32, 2u32), (200, 2), (128, 0)] {
            let mut bytes = build_synthetic_index();
            bytes[128..132].copy_from_slice(&count.to_le_bytes());
            bytes[132..136].copy_from_slice(&next.to_le_bytes());
            // The page at 200, read as one of hier entries, has one of them.
            bytes[204..208].copy_from_slice(&128u32.to_le_bytes());
            let mut seen = 0;
            let why = visit_hier_entries(&bytes, 128, |_| {
                seen += 1;
                true
            });
            assert!(why.unwrap_err().to_string().contains("loop"), "next {next}, {count} entries");
            assert!(seen <= bytes.len() / 16, "next {next}, {count} entries: {seen} seen");
            assert!(hier_entries(&bytes, 128).is_err());
        }
    }

    /// Every nonhier record may point at one page, and the entries read for
    /// all of them are no more than the file has room for.
    #[test]
    fn records_that_share_a_page_are_refused_past_the_length_of_the_file() {
        let mut m = synth_manifest_with_one_hier_one_nonhier();
        let layer = &mut m.hierarchical.nonhier_layers[0];
        layer.values = vec![layer.values[0].clone(); 6];
        let mut bytes = build_synthetic_index();
        // Six records of the one page at 200, of 8 + 2 x 20 of the 256 bytes.
        for record in 0..6 {
            bytes[96 + 4 * record..100 + 4 * record].copy_from_slice(&200u32.to_le_bytes());
        }
        bytes[200..204].copy_from_slice(&2u32.to_le_bytes());
        assert!(parse(&bytes, &m).unwrap_err().to_string().contains("loop"));
        // Fewer take less than the file is long, whoever they share it with.
        m.hierarchical.nonhier_layers[0].values.truncate(5);
        let index = parse(&bytes, &m).expect("parse");
        assert!(index.nonhier_records.iter().all(|r| r.entries.len() == 2 && r.entries[0].offset == 16384));
    }

    #[test]
    fn rejects_truncated_file() {
        let m = synth_manifest_with_one_hier_one_nonhier();
        let bytes = vec![0u8; 32];
        assert!(parse(&bytes, &m).is_err());
    }
}
