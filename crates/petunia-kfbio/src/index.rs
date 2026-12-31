// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The tile index, holding one 64-byte record per stored tile.
//!
//! ```text
//! +0   u16 0x04F1  u16 0xEEEE     record opens
//! +4   u32 x       +8  u32 y      position in this level's pixels
//! +12  u32 w       +16 u32 h      the tile's own size
//! +20  f32                        magnification, e.g. 20.0 / 10.0 / 5.0
//! +32  u32                        JPEG byte length
//! +36  u32                        byte offset, relative to the index
//! +60  u16 0x04FF  u16 0xEEEE     record closes
//! ```
//!
//! Two properties of this layout matter.
//!
//! Tiles carry their own size. Edge tiles are stored cropped, and the JPEG's
//! `SOF` dimensions match the record's `(w, h)`, so a level's size is
//! `max(x + w)` by `max(y + h)`, read from the file rather than derived by a
//! rounding rule that would have to be guessed.
//!
//! The offset is relative, not obfuscated. The stored value is
//! `real - index_offset` as a wrapping `u32`, and because the tiles precede the
//! index the subtraction underflows, leaving a large number near `2^32` that
//! looks scrambled. Adding the index's own offset back, modulo `2^32`, lands on
//! a JPEG `SOI`.
//!
//! Levels are sparse. Background tiles are absent, and a missing tile is
//! painted with the background colour rather than left black.

use std::collections::HashMap;
use std::sync::Arc;

use petunia_core::{Error, Result, Source};

use crate::header::{self, INDEX_RECORD_LEN, KIND_TILE};

/// One stored tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tile {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    /// Absolute byte offset of the JPEG payload.
    pub offset: u64,
    pub length: u32,
}

/// The tile index's records, read where the file stores them.
///
/// Over a source resident in memory, as a mapped file is, each record is read
/// from the source when it is asked for, so the index costs only the levels'
/// grids. Over any other source the records are read once, many at a time, and
/// held.
pub struct Records {
    source: Arc<dyn Source>,
    index_offset: u64,
    count: usize,
    /// Each record's tile, and its magnification.
    held: Option<(Vec<Tile>, Vec<f32>)>,
}

/// How many records are read at once, 4 MiB of them, which is the whole index
/// of most slides.
const RECORDS_AT_ONCE: usize = 1 << 16;

impl Records {
    /// The `count` records at `index_offset` of `source`, each checked.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] when the index runs past the source, or a
    /// record is not framed as one or states a magnification or tile size no
    /// tile has.
    pub fn new(source: Arc<dyn Source>, index_offset: u64, count: usize) -> Result<Self> {
        let need = count
            .checked_mul(INDEX_RECORD_LEN)
            .and_then(|n| index_offset.checked_add(n as u64))
            .ok_or_else(|| Error::InvalidFormat("KFBio: tile index length overflows".into()))?;
        if need > source.len() {
            return Err(Error::InvalidFormat(format!(
                "KFBio: tile index ({count} records at {index_offset}) runs past the file"
            )));
        }
        let mut records = Records { source, index_offset, count, held: None };
        if records.source.as_contiguous().is_none() {
            records.held = Some(records.read()?);
        }
        for i in 0..count {
            let (tile, mag) = records.parse(i)?;
            if !mag.is_finite() || mag <= 0.0 {
                return Err(Error::InvalidFormat(format!(
                    "KFBio: tile index record {i} declares magnification {mag}"
                )));
            }
            if tile.width == 0 || tile.height == 0 {
                return Err(Error::InvalidFormat(format!(
                    "KFBio: tile index record {i} declares a {}x{} tile",
                    tile.width, tile.height
                )));
            }
        }
        Ok(records)
    }

    /// Every record's tile and magnification.
    fn read(&self) -> Result<(Vec<Tile>, Vec<f32>)> {
        let mut held = (Vec::new(), Vec::new());
        for first in (0..self.count).step_by(RECORDS_AT_ONCE) {
            let n = RECORDS_AT_ONCE.min(self.count - first);
            let bytes = self.source.range(self.at(first), n * INDEX_RECORD_LEN)?;
            for (i, record) in bytes.as_chunks::<INDEX_RECORD_LEN>().0.iter().enumerate() {
                let (tile, mag) = self.decode(first + i, record)?;
                held.0.push(tile);
                held.1.push(mag);
            }
        }
        Ok(held)
    }

    /// The number of records.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Where record `i` starts.
    fn at(&self, i: usize) -> u64 {
        self.index_offset + (i * INDEX_RECORD_LEN) as u64
    }

    /// Record `i`'s tile and magnification.
    #[inline(always)]
    fn parse(&self, i: usize) -> Result<(Tile, f32)> {
        match &self.held {
            Some((tiles, mags)) => Ok((tiles[i], mags[i])),
            None => self.decode(i, &self.source.range(self.at(i), INDEX_RECORD_LEN)?),
        }
    }

    /// The tile and magnification that the bytes `r` of record `i` state.
    #[inline(always)]
    fn decode(&self, i: usize, r: &[u8]) -> Result<(Tile, f32)> {
        if !header::opens(r, 0, KIND_TILE) || !header::closes(r, 60, KIND_TILE) {
            return Err(Error::InvalidFormat(format!(
                "KFBio: tile index record {i} is not framed as one"
            )));
        }
        let g = |o: usize| header::u32_at(r, o).unwrap_or(0);
        // Wrapping on purpose: the tiles precede the index, so the stored
        // value is a negative displacement written as a `u32`.
        let offset = u64::from(g(36).wrapping_add(self.index_offset as u32));
        let tile = Tile { x: g(4), y: g(8), width: g(12), height: g(16), offset, length: g(32) };
        Ok((tile, header::f32_at(r, 20).unwrap_or(0.0)))
    }

    /// Record `i`'s tile.
    fn tile(&self, i: usize) -> Option<Tile> {
        self.parse(i).ok().map(|(t, _)| t)
    }
}

/// One magnification's worth of tiles.
///
/// Tiles sit on a grid of the level's tile pitch, so each grid cell holds the
/// number of its record, and a tile's own fields are read from the record when
/// it is asked for. A level whose tiles leave the grid keeps a map instead.
pub struct Level {
    /// The magnification the file states, e.g. `20.0`.
    pub magnification: f32,
    /// `max(x + w)` and `max(y + h)` over the level's tiles.
    pub width: u32,
    pub height: u32,
    cells: Cells,
    records: Arc<Records>,
    count: usize,
}

/// Where a level finds the record of the tile at a position.
enum Cells {
    /// One plus the record of each grid cell's tile, or 0 for no tile.
    Grid { pitch: (u32, u32), cols: u32, cells: Vec<u32> },
    /// The record of each tile, by position.
    Map(HashMap<(u32, u32), u32>),
}

impl Level {
    pub fn tile(&self, x: u32, y: u32) -> Option<Tile> {
        let record = match &self.cells {
            Cells::Grid { pitch, cols, cells } => {
                if !x.is_multiple_of(pitch.0) || !y.is_multiple_of(pitch.1) || x / pitch.0 >= *cols {
                    return None;
                }
                let at = (y / pitch.1) as usize * *cols as usize + (x / pitch.0) as usize;
                cells.get(at).copied().filter(|&c| c != 0)? - 1
            }
            Cells::Map(map) => *map.get(&(x, y))?,
        };
        self.records.tile(record as usize)
    }

    pub fn tile_count(&self) -> usize {
        self.count
    }

    pub fn tiles(&self) -> impl Iterator<Item = Tile> + '_ {
        let (grid, map) = match &self.cells {
            Cells::Grid { cells, .. } => (Some(cells.iter().filter(|&&c| c != 0).map(|&c| c - 1)), None),
            Cells::Map(map) => (None, Some(map.values().copied())),
        };
        grid.into_iter().flatten().chain(map.into_iter().flatten()).filter_map(|r| self.records.tile(r as usize))
    }
}

/// Parse the tile index into levels, finest first.
pub fn parse(records: &Arc<Records>) -> Result<Vec<Level>> {
    struct Building {
        width: u32,
        height: u32,
        pitch: (u32, u32),
        members: Vec<(u32, u32, u32)>,
    }
    let mut by_mag: HashMap<u32, Building> = HashMap::new();
    for i in 0..records.count() {
        let (t, mag) = records.parse(i)?;
        let b = by_mag
            .entry(mag.to_bits())
            .or_insert_with(|| Building { width: 0, height: 0, pitch: (0, 0), members: Vec::new() });
        // A tile's far corner is a position on its level like any other. One
        // past what a position holds has no level to belong to.
        let (Some(right), Some(bottom)) = (t.x.checked_add(t.width), t.y.checked_add(t.height)) else {
            return Err(Error::InvalidFormat(format!(
                "KFBio: tile index record {i} places a {}x{} tile at ({}, {}), past any level",
                t.width, t.height, t.x, t.y
            )));
        };
        b.width = b.width.max(right);
        b.height = b.height.max(bottom);
        // Edge tiles are stored cropped, so the largest tile is the pitch.
        b.pitch = (b.pitch.0.max(t.width), b.pitch.1.max(t.height));
        b.members.push((t.x, t.y, i as u32));
    }

    let mut levels: Vec<Level> = by_mag
        .into_iter()
        .map(|(bits, b)| {
            let (pw, ph) = b.pitch;
            let (cols, rows) = (b.width.div_ceil(pw), b.height.div_ceil(ph));
            // A grid is held cell by cell unless most of its cells would be
            // empty, where a map of the tiles is smaller.
            let len = u64::from(cols) * u64::from(rows);
            let mut on_grid = len <= 4 * b.members.len() as u64 + 1024;
            let mut cells = vec![0u32; if on_grid { len as usize } else { 0 }];
            for &(x, y, r) in b.members.iter().take_while(|_| on_grid) {
                let at = (y / ph) as usize * cols as usize + (x / pw) as usize;
                if !x.is_multiple_of(pw) || !y.is_multiple_of(ph) || cells[at] != 0 {
                    on_grid = false;
                    break;
                }
                cells[at] = r + 1;
            }
            let (cells, count) = if on_grid {
                (Cells::Grid { pitch: (pw, ph), cols, cells }, b.members.len())
            } else {
                let map: HashMap<(u32, u32), u32> = b.members.iter().map(|&(x, y, r)| ((x, y), r)).collect();
                let count = map.len();
                (Cells::Map(map), count)
            };
            Level {
                magnification: f32::from_bits(bits),
                width: b.width,
                height: b.height,
                cells,
                records: Arc::clone(records),
                count,
            }
        })
        .collect();
    // Finest first. Magnifications are exact binary halves of the objective
    // power, so this ordering is total and needs no tolerance.
    levels.sort_by(|a, b| b.magnification.total_cmp(&a.magnification));

    // The pyramid runs all the way down to a single pixel, and the last step
    // can repeat a size: `test_001` ends with two 1 x 1 levels. Keep only
    // levels that are actually smaller than the one before, so
    // `best_level_for_downsample` cannot pick between two identical ones.
    let mut kept: Vec<Level> = Vec::with_capacity(levels.len());
    for l in levels {
        if kept
            .last()
            .is_some_and(|p: &Level| (p.width, p.height) == (l.width, l.height))
        {
            continue;
        }
        kept.push(l);
    }
    if kept.is_empty() {
        return Err(Error::InvalidFormat("KFBio: tile index holds no tiles".into()));
    }
    Ok(kept)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::header::MARKER;

    fn record(x: u32, y: u32, w: u32, h: u32, mag: f32, len: u32, rel: u32) -> Vec<u8> {
        let mut r = vec![0u8; INDEX_RECORD_LEN];
        r[0..2].copy_from_slice(&((KIND_TILE << 8) | 0xF1).to_le_bytes());
        r[2..4].copy_from_slice(&MARKER.to_le_bytes());
        r[4..8].copy_from_slice(&x.to_le_bytes());
        r[8..12].copy_from_slice(&y.to_le_bytes());
        r[12..16].copy_from_slice(&w.to_le_bytes());
        r[16..20].copy_from_slice(&h.to_le_bytes());
        r[20..24].copy_from_slice(&mag.to_le_bytes());
        r[32..36].copy_from_slice(&len.to_le_bytes());
        r[36..40].copy_from_slice(&rel.to_le_bytes());
        r[60..62].copy_from_slice(&((KIND_TILE << 8) | 0xFF).to_le_bytes());
        r[62..64].copy_from_slice(&MARKER.to_le_bytes());
        r
    }

    fn index(recs: &[Vec<u8>], base: usize) -> (Vec<u8>, u64) {
        let mut b = vec![0u8; base];
        for r in recs {
            b.extend_from_slice(r);
        }
        (b, base as u64)
    }

    /// The levels of an index held in memory.
    fn parse(b: &[u8], off: u64, n: usize) -> Result<Vec<Level>> {
        let source: Arc<dyn Source> = Arc::new(petunia_core::MemSource::new(b.to_vec()));
        super::parse(&Arc::new(Records::new(source, off, n)?))
    }

    /// A tile that ends past the largest position a level can state is refused:
    /// its level would have no width to give, and a width cut to fit puts the
    /// tile outside the grid built from it.
    #[test]
    fn a_tile_that_ends_past_any_level_is_refused() {
        for (x, y, w, h) in [(u32::MAX, 0, u32::MAX, 1), (0, u32::MAX, 1, u32::MAX), (u32::MAX, 0, 1, 1), (0, 2, 1, u32::MAX - 1)] {
            let (b, off) = index(&[record(x, y, w, h, 20.0, 1, 0)], 0);
            let e = parse(&b, off, 1).err().unwrap_or_else(|| panic!("{w}x{h} at ({x}, {y}) opened"));
            assert!(e.to_string().contains("past"), "{e}");
        }
        // The largest tile a level can hold still opens.
        let (b, off) = index(&[record(0, 0, u32::MAX, 1, 20.0, 1, 0)], 0);
        let levels = parse(&b, off, 1).unwrap();
        assert_eq!((levels[0].width, levels[0].height), (u32::MAX, 1));
        assert!(levels[0].tile(0, 0).is_some());
    }

    /// The stored offset is `real - index_offset` wrapped into a `u32`, which
    /// is why tile offsets look like garbage near `2^32` in a much smaller
    /// file.
    #[test]
    fn a_relative_offset_wraps_back_to_the_real_one() {
        let idx = 443_129_022u32;
        let real = 135_493u32;
        let rel = real.wrapping_sub(idx);
        assert!(rel > 3_000_000_000, "the stored field really is near 2^32: {rel}");
        let (b, off) = index(&[record(0, 0, 256, 256, 20.0, 8229, rel)], idx as usize);
        let lv = parse(&b, off, 1).unwrap();
        assert_eq!(lv[0].tile(0, 0).unwrap().offset, u64::from(real));
    }

    /// Level size comes from the tiles, so a cropped edge tile shortens the
    /// level rather than rounding it up to a tile multiple.
    #[test]
    fn level_size_is_the_extent_of_its_tiles() {
        let (b, off) = index(
            &[
                record(0, 0, 256, 256, 20.0, 1, 0),
                record(256, 0, 100, 256, 20.0, 1, 0),
                record(0, 256, 256, 40, 20.0, 1, 0),
                record(256, 256, 100, 40, 20.0, 1, 0),
            ],
            0,
        );
        let lv = parse(&b, off, 4).unwrap();
        assert_eq!((lv[0].width, lv[0].height), (356, 296));
        assert_eq!(lv[0].tile_count(), 4);
    }

    /// Levels come back finest first, and a trailing repeat of the same size is
    /// dropped, because the pyramid bottoms out at 1x1 and then states it
    /// twice.
    #[test]
    fn levels_are_ordered_and_deduplicated() {
        let (b, off) = index(
            &[
                record(0, 0, 4, 4, 20.0, 1, 0),
                record(0, 0, 2, 2, 10.0, 1, 0),
                record(0, 0, 1, 1, 5.0, 1, 0),
                record(0, 0, 1, 1, 2.5, 1, 0),
            ],
            0,
        );
        let lv = parse(&b, off, 4).unwrap();
        assert_eq!(lv.len(), 3, "the duplicate 1x1 level should be dropped");
        assert_eq!(lv[0].magnification, 20.0);
        assert_eq!((lv[2].width, lv[2].height), (1, 1));
    }

    /// A sparse level is normal, since background tiles are absent rather than
    /// stored blank.
    #[test]
    fn a_missing_tile_is_simply_absent() {
        let (b, off) = index(
            &[record(0, 0, 256, 256, 20.0, 1, 0), record(512, 0, 256, 256, 20.0, 1, 0)],
            0,
        );
        let lv = parse(&b, off, 2).unwrap();
        assert!(lv[0].tile(0, 0).is_some());
        assert!(lv[0].tile(256, 0).is_none());
        assert!(lv[0].tile(512, 0).is_some());
    }

    #[test]
    fn an_unframed_record_is_rejected() {
        let mut r = record(0, 0, 256, 256, 20.0, 1, 0);
        r[60] = 0;
        let (b, off) = index(&[r], 0);
        assert!(parse(&b, off, 1).is_err());
    }
}
