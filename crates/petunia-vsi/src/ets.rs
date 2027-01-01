// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The `.ets` tile container.
//!
//! One `.ets` holds one image's whole pyramid. It is not TIFF, so none of
//! `petunia-tiff` applies, and it is far simpler than one. There is a fixed
//! header, a run of tile payloads, and a flat index at the end.
//!
//! ```text
//! 0x00  "SIS\0"   u32 header_len (64)   u32 version   u32 dimension_count
//! 0x10  u64 ets_offset (64)             u64 ?
//! 0x20  u64 index_offset                u64 tile_count
//! 0x30  u64 end_of_file                 u64 ?
//!
//! 0x40  "ETS\0"   u16 major  u16 minor
//! 0x48  u32 pixel_type        u32 channels
//! 0x50  u32 compression       u32 ?
//! 0x58  u32 quality
//! 0x5C  u32 tile_width        u32 tile_height        u32 tile_depth
//!       ..
//! 0xAC  u32 background colour
//! ```
//!
//! The index at `index_offset` is `tile_count` records of
//! `4 + 4 * dimension_count + 16` bytes.
//!
//! ```text
//! u32 dimension_count            repeated per record, and checked against it
//! u32 coord[dimension_count]     x and y are TILE INDICES, not pixels
//! u64 offset
//! u32 length     u32 ?           zero on a WSI, the storage block index on the
//!                                Z-stack, so the length is read as a u32
//! ```
//!
//! # The record size is not fixed
//!
//! `dimension_count` is a header field and files disagree about it. A
//! whole-slide file says 4, giving 36-byte records, while a Z-stack says 6,
//! giving 44-byte records. Hardcoding either turns a readable file into a parse
//! error.
//!
//! In the coordinate slots, `0` is x and `1` is y as tile indices rather than
//! pixel positions, the last is the pyramid level, and everything between is an
//! extra dimension. The `.vsi` states the same extent vector in its own tag, so
//! the slot count and its meaning are cross-checked between the two files.
//!
//! # Which extra dimension is Z
//!
//! The container does not name its axes, and slot order alone cannot settle Z
//! against T. A Z-stack can have several extra slots with only one populated,
//! and its per-plane metadata is an acquisition timestamp, which every
//! acquisition has.
//!
//! The pixels settle it. Decoding the first, middle and last planes of a stack
//! gives a blurred image, a sharp one and a blurred one, a symmetric focal
//! series that a time series would not produce. The gradient energy per plane
//! is tested to peak in the interior, so the claim rests on a measurement
//! rather than on the file's name.
//!
//! A file with more than one populated extra dimension is refused by name.
//! Reading one would mean trusting the slot order to say which axis is which,
//! and nothing in the container settles that.
//!
//! # Geometry
//!
//! Tiles butt-join with no overlap and no missing tiles. Edge tiles are stored
//! padded to the full tile size rather than cropped, so the stored raster is
//! always `ceil(w / tile)` by `ceil(h / tile)` tiles and the true level size
//! comes from elsewhere; see [`level_size`].

use std::collections::HashMap;
use std::sync::Arc;

use petunia_core::{Error, Result, SampleType, Source};

/// `SIS\0`, the first four bytes of every `.ets`.
pub const SIS_MAGIC: [u8; 4] = [b'S', b'I', b'S', 0];
/// `ETS\0`, at offset 0x40.
pub const ETS_MAGIC: [u8; 4] = [b'E', b'T', b'S', 0];
/// Bytes of header this reader reads.
pub const HEADER_LEN: usize = 0xB0;

/// Pixel-type codes, named because a second fixture disambiguated them. The
/// whole-slide files are 3-channel 8-bit and the Z-stack is 1-channel 16-bit,
/// so `0x48` (2 against 4) and `0x4C` (3 against 1) move independently and can
/// no longer be confused for one another.
pub const PIXEL_U8: u32 = 2;
pub const PIXEL_U16: u32 = 4;

/// Compression codes, on the same evidence. `0x50` is 4 where the tiles are
/// JPEG 2000 codestreams and 1 where they are raw samples.
pub const COMPRESSION_RAW: u32 = 1;
pub const COMPRESSION_JPEG2000: u32 = 4;

/// One tile, holding where it is, which plane it is on, and where its bytes
/// are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileEntry {
    pub x: u32,
    pub y: u32,
    /// Index along the one populated extra dimension, the focal plane.
    pub plane: u32,
    pub level: u32,
    pub offset: u64,
    pub length: u32,
}

/// A parsed `.ets`, holding the header fields this reader uses and the tile
/// index.
pub struct Ets {
    source: Arc<dyn Source>,
    pub tile_width: u32,
    pub tile_height: u32,
    pub quality: u32,
    /// The number of coordinate slots each index record carries.
    pub dimension_count: u32,
    /// Extent of every extra dimension, in slot order, meaning the vector
    /// between x/y and the pyramid level.
    ///
    /// Published verbatim as `vsi.ets_dimensions`.
    pub extra_extents: Vec<u32>,
    /// Number of focal planes, being the one populated extra extent, or 1.
    pub planes: u32,
    pub pixel_type: u32,
    pub channels: u32,
    pub compression: u32,
    /// Fill for a tile the index does not list, as `[r, g, b]`.
    pub background: [u8; 3],
    /// Per level, where to find the index record of each tile.
    cells: Vec<Cells>,
    /// `(cols, rows)` of the stored tile grid at each level.
    grids: Vec<(u32, u32)>,
    /// Where the index records are, and their size.
    index_offset: u64,
    record: usize,
    /// The level slot and the focal-plane slot of a record's coordinates.
    slots: (usize, Option<usize>),
    /// The records, held when the source is not resident in memory.
    held: Option<Vec<TileEntry>>,
}

/// Where a level finds the index record of the tile at a grid cell.
enum Cells {
    /// One plus the record of each `(plane, y, x)` cell's tile, or 0 for none.
    Dense(Vec<u32>),
    /// The record of each tile by `(x, y, plane)`, for a grid too sparse to
    /// hold cell by cell.
    Sparse(HashMap<(u32, u32, u32), u32>),
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes([
        b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7],
    ])
}

/// The tile entry of one index record, with the level and focal-plane slots
/// of its coordinates.
fn entry_at(r: &[u8], (level_slot, plane_slot): (usize, Option<usize>)) -> TileEntry {
    let coord = |d: usize| u32_at(r, 4 + 4 * d);
    let base = r.len() - 16;
    TileEntry {
        x: coord(0),
        y: coord(1),
        plane: plane_slot.map_or(0, coord),
        level: coord(level_slot),
        offset: u64_at(r, base),
        length: u32_at(r, base + 8),
    }
}

/// Bytes per index record for a given dimension count.
pub fn record_len(dimension_count: u32) -> usize {
    4 + 4 * dimension_count as usize + 16
}

impl Ets {
    /// Parse an `.ets` header and its tile index.
    pub fn open(source: Arc<dyn Source>) -> Result<Self> {
        let head = source.range(0, HEADER_LEN)?.into_owned();
        if head.len() < HEADER_LEN || head[..4] != SIS_MAGIC || head[0x40..0x44] != ETS_MAGIC {
            return Err(Error::InvalidFormat(
                "VSI: .ets does not start with SIS\\0 .. ETS\\0".into(),
            ));
        }
        let dimension_count = u32_at(&head, 0x0C);
        // Fewer than 3 leaves no room for x, y and a level; 16 is far past
        // anything the format plausibly writes and bounds the record size.
        if !(3..=16).contains(&dimension_count) {
            return Err(Error::UnsupportedFormat(format!(
                "VSI: .ets declares {dimension_count} dimensions per tile"
            )));
        }
        let index_offset = u64_at(&head, 0x20);
        let tile_count = u64_at(&head, 0x28);
        let tile_width = u32_at(&head, 0x5C);
        let tile_height = u32_at(&head, 0x60);
        if tile_width == 0 || tile_height == 0 {
            return Err(Error::InvalidFormat(format!(
                "VSI: .ets declares a {tile_width}x{tile_height} tile"
            )));
        }
        let bg = u32_at(&head, 0xAC);

        let count = usize::try_from(tile_count)
            .map_err(|_| Error::InvalidFormat("VSI: .ets tile count too large".into()))?;
        let rec = record_len(dimension_count);
        let index_len = count
            .checked_mul(rec)
            .ok_or_else(|| Error::InvalidFormat("VSI: .ets index length overflows".into()))?;
        if index_offset.saturating_add(index_len as u64) > source.len() {
            return Err(Error::InvalidFormat(format!(
                "VSI: .ets tile index ({count} records of {rec} bytes at {index_offset}) \
                 runs past the file"
            )));
        }
        let index = source.range(index_offset, index_len)?;

        // Slot 0 is x, slot 1 is y, the last is the pyramid level; the rest are
        // extra dimensions whose extents we learn by walking the index.
        let n_extra = dimension_count as usize - 3;
        let level_slot = dimension_count as usize - 1;
        let mut extra_extents = vec![0u32; n_extra];
        for i in 0..count {
            let r = &index[i * rec..(i + 1) * rec];
            let dims = u32_at(r, 0);
            if dims != dimension_count {
                return Err(Error::InvalidFormat(format!(
                    "VSI: .ets tile {i} declares {dims} dimensions, the header says \
                     {dimension_count}"
                )));
            }
            for (d, e) in extra_extents.iter_mut().enumerate() {
                *e = (*e).max(u32_at(r, 4 + 4 * (2 + d)).saturating_add(1));
            }
        }

        // Exactly one extra dimension may be populated. With two, the slot
        // order would have to say which is Z and which is T, and nothing in
        // either file does.
        let populated: Vec<usize> = (0..n_extra).filter(|&d| extra_extents[d] > 1).collect();
        if populated.len() > 1 {
            return Err(Error::UnsupportedFormat(format!(
                "VSI: .ets has {} populated extra dimensions (extents {extra_extents:?}); \
                 this reader handles one, because the container does not name its axes and \
                 nothing in it settles which of two is Z",
                populated.len()
            )));
        }
        let plane_slot = populated.first().copied();
        let planes = plane_slot.map(|d| extra_extents[d]).unwrap_or(1).max(1);
        let slots = (level_slot, plane_slot.map(|d| 2 + d));

        // `x` and `y` are tile indices, not pixel positions, so the grid is
        // the maximum plus one rather than a division. (KFBio's index, which
        // looks similar, stores pixels - the two are not interchangeable.)
        if u32::try_from(count).is_err() {
            return Err(Error::InvalidFormat(format!("VSI: .ets lists {count} tiles")));
        }
        let mut grids: Vec<(u32, u32)> = Vec::new();
        let mut listed: Vec<usize> = Vec::new();
        for i in 0..count {
            let e = entry_at(&index[i * rec..(i + 1) * rec], slots);
            let l = e.level as usize;
            // Each level halves the last, so 64 of them exhaust any size.
            if l >= 64 {
                return Err(Error::InvalidFormat(format!("VSI: .ets tile {i} is on level {l}")));
            }
            if grids.len() <= l {
                grids.resize(l + 1, (0, 0));
                listed.resize(l + 1, 0);
            }
            grids[l] = (grids[l].0.max(e.x.saturating_add(1)), grids[l].1.max(e.y.saturating_add(1)));
            listed[l] += 1;
        }
        if grids.is_empty() || listed.contains(&0) {
            return Err(Error::InvalidFormat(
                "VSI: .ets pyramid has a level with no tiles".into(),
            ));
        }
        // A grid is held cell by cell unless most of its cells would be
        // empty, where a map of the listed tiles is smaller.
        let mut cells: Vec<Cells> = grids
            .iter()
            .zip(&listed)
            .map(|(&(c, r), &n)| {
                let len = (u64::from(c) * u64::from(r)).saturating_mul(u64::from(planes));
                if len <= 4 * n as u64 + 1024 {
                    Cells::Dense(vec![0; len as usize])
                } else {
                    Cells::Sparse(HashMap::with_capacity(n))
                }
            })
            .collect();
        for i in 0..count {
            let e = entry_at(&index[i * rec..(i + 1) * rec], slots);
            let (cols, rows) = grids[e.level as usize];
            let twice = match &mut cells[e.level as usize] {
                Cells::Dense(cells) => {
                    let at = (e.plane as usize * rows as usize + e.y as usize) * cols as usize + e.x as usize;
                    let cell = &mut cells[at];
                    let twice = *cell != 0;
                    *cell = i as u32 + 1;
                    twice
                }
                Cells::Sparse(map) => map.insert((e.x, e.y, e.plane), i as u32).is_some(),
            };
            if twice {
                return Err(Error::InvalidFormat(format!(
                    "VSI: .ets lists two tiles at level {} ({}, {}) plane {}",
                    e.level, e.x, e.y, e.plane
                )));
            }
        }
        let held = source
            .as_contiguous()
            .is_none()
            .then(|| (0..count).map(|i| entry_at(&index[i * rec..(i + 1) * rec], slots)).collect());
        drop(index);

        Ok(Ets {
            source,
            tile_width,
            tile_height,
            quality: u32_at(&head, 0x58),
            dimension_count,
            extra_extents,
            planes,
            pixel_type: u32_at(&head, 0x48),
            channels: u32_at(&head, 0x4C),
            compression: u32_at(&head, 0x50),
            // Stored as `00 BB GG RR` on the corpus files, i.e. an 0x00RRGGBB
            // word read little-endian.
            background: [(bg >> 16) as u8, (bg >> 8) as u8, bg as u8],
            cells,
            grids,
            index_offset,
            record: rec,
            slots,
            held,
        })
    }

    pub fn level_count(&self) -> usize {
        self.cells.len()
    }

    /// `(cols, rows)` of stored tiles at `level`.
    pub fn grid(&self, level: usize) -> Option<(u32, u32)> {
        self.grids.get(level).copied()
    }

    /// The tile at grid position `(x, y)` of `level`, on `plane`.
    ///
    /// Both are tile indices, not pixels.
    pub fn tile(&self, level: usize, x: u32, y: u32, plane: u32) -> Option<TileEntry> {
        let (cols, rows) = self.grid(level)?;
        if x >= cols || y >= rows {
            return None;
        }
        let record = match self.cells.get(level)? {
            Cells::Dense(cells) => {
                // Any plane may be asked for. One past the last is a cell past
                // the last as long as the cell's number does not wrap.
                let row = (plane as usize).checked_mul(rows as usize)?.checked_add(y as usize)?;
                let at = row.checked_mul(cols as usize)?.checked_add(x as usize)?;
                cells.get(at).copied().filter(|&c| c != 0)? as usize - 1
            }
            Cells::Sparse(map) => *map.get(&(x, y, plane))? as usize,
        };
        self.entry(record)
    }

    /// A tile `level` holds, whichever its grid lists first: every tile of a
    /// level has the level's pixel model, and a sparse level need not hold
    /// the one at its origin.
    pub fn any_tile(&self, level: usize) -> Option<TileEntry> {
        let record = match self.cells.get(level)? {
            Cells::Dense(cells) => cells.iter().copied().find(|&c| c != 0)? as usize - 1,
            Cells::Sparse(map) => *map.values().min()? as usize,
        };
        self.entry(record)
    }

    /// The index record numbered `record`.
    fn entry(&self, record: usize) -> Option<TileEntry> {
        if let Some(held) = &self.held {
            return held.get(record).copied();
        }
        petunia_core::source::with_range(
            &*self.source,
            self.index_offset + (record * self.record) as u64,
            self.record,
            |r| Ok(entry_at(r, self.slots)),
        )
        .ok()
    }

    /// A tile's stored bytes, either one JPEG 2000 codestream or raw samples.
    pub fn tile_bytes(&self, entry: &TileEntry) -> Result<Vec<u8>> {
        Ok(self.source.range(entry.offset, entry.length as usize)?.into_owned())
    }

    /// Borrow a tile's stored bytes directly from the underlying source without
    /// copying when the source is contiguous (for example mmap), or through
    /// thread-local scratch otherwise.
    pub fn with_tile_bytes<R>(
        &self,
        entry: &TileEntry,
        f: impl FnOnce(&[u8]) -> Result<R>,
    ) -> Result<R> {
        petunia_core::source::with_range(&*self.source, entry.offset, entry.length as usize, f)
    }

    /// The pixel model the header declares.
    pub fn pixel_model(&self) -> Result<(SampleType, u32)> {
        let sample = match self.pixel_type {
            PIXEL_U8 => SampleType::U8,
            PIXEL_U16 => SampleType::U16,
            t => {
                return Err(Error::UnsupportedFormat(format!(
                    "VSI: .ets pixel type {t}; this reader handles {PIXEL_U8} (8-bit) and \
                     {PIXEL_U16} (16-bit)"
                )));
            }
        };
        if self.channels == 0 || self.channels > 4 {
            return Err(Error::UnsupportedFormat(format!(
                "VSI: .ets declares {} channels per tile",
                self.channels
            )));
        }
        Ok((sample, self.channels))
    }

    /// Bytes an uncompressed tile of this container occupies.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] for a tile size whose bytes no count holds,
    /// and the errors of [`Ets::pixel_model`].
    pub fn raw_tile_bytes(&self) -> Result<usize> {
        let (sample, channels) = self.pixel_model()?;
        (self.tile_width as usize)
            .checked_mul(self.tile_height as usize)
            .and_then(|n| n.checked_mul(channels as usize * sample.bytes()))
            .ok_or_else(|| {
                Error::InvalidFormat(format!(
                    "VSI: .ets declares a {}x{} tile of {channels} channels",
                    self.tile_width, self.tile_height
                ))
            })
    }

    pub fn source(&self) -> &Arc<dyn Source> {
        &self.source
    }
}

/// The true pixel size of `level`, given the base size.
///
/// Integer halving, truncating. The stored tile grid cannot settle this,
/// because edge tiles are padded to a full tile rather than cropped, so both
/// the truncating and the rounding-up rule produce the same tile counts at
/// every level of every fixture. What settles it is the `.vsi`. Each pyramid
/// also carries a small preview image in a TIFF IFD, and that preview is
/// exactly the pyramid's coarsest level at its true size. Truncating halving
/// reproduces all three, on both axes.
///
/// | image | base | levels | coarsest by `>>` | `.vsi` preview |
/// | --- | --- | --- | --- | --- |
/// | slide 1 `Overview` | 6753 x 13196 | 6 | 211 x 412 | 211 x 412 |
/// | slide 1 `20x` | 66982 x 76963 | 9 | 261 x 300 | 261 x 300 |
/// | slide 2 `20x` | 47938 x 79322 | 9 | 187 x 309 | 187 x 309 |
///
/// Rounding up gives 262 x 301 and 188 x 310 for the last two, which match
/// nothing.
pub fn level_size(base: (u32, u32), level: usize) -> (u32, u32) {
    let shift = u32::try_from(level).unwrap_or(u32::MAX).min(31);
    (base.0 >> shift, base.1 >> shift)
}

/// The bytes of a container of `tiles` side by side on level 0, each of
/// `tile` pixels, with the pixel type, channel count and compression given.
#[cfg(test)]
pub(crate) fn container(tile: (u32, u32), pixel_type: u32, channels: u32, compression: u32, tiles: &[&[u8]]) -> Vec<u8> {
    let mut b = vec![0u8; HEADER_LEN];
    let put = |b: &mut [u8], at: usize, v: u32| b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    b[..4].copy_from_slice(&SIS_MAGIC);
    b[0x40..0x44].copy_from_slice(&ETS_MAGIC);
    put(&mut b, 0x0C, 3);
    put(&mut b, 0x28, tiles.len() as u32);
    put(&mut b, 0x48, pixel_type);
    put(&mut b, 0x4C, channels);
    put(&mut b, 0x50, compression);
    put(&mut b, 0x5C, tile.0);
    put(&mut b, 0x60, tile.1);
    let mut records = Vec::new();
    for (x, bytes) in tiles.iter().enumerate() {
        // Three coordinates, then where the tile is and how long.
        for v in [3, x as u32, 0, 0] {
            records.extend_from_slice(&v.to_le_bytes());
        }
        records.extend_from_slice(&(b.len() as u64).to_le_bytes());
        records.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        records.extend_from_slice(&[0; 4]);
        b.extend_from_slice(bytes);
    }
    let index = b.len() as u64;
    b[0x20..0x28].copy_from_slice(&index.to_le_bytes());
    b.extend_from_slice(&records);
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    fn open(bytes: Vec<u8>) -> Ets {
        Ets::open(Arc::new(petunia_core::MemSource::new(bytes))).unwrap()
    }

    /// A raw tile is as many bytes as its samples. A tile size whose bytes
    /// no count holds is an error, where the product cut short would pass
    /// for a tile of that many bytes.
    #[test]
    fn a_raw_tile_too_large_to_count_is_an_error() {
        let small = open(container((512, 256), PIXEL_U16, 3, COMPRESSION_RAW, &[&[]]));
        assert_eq!(small.raw_tile_bytes().unwrap(), 512 * 256 * 3 * 2);
        // 2^31 by 2^31 pixels of four 16-bit samples: 2^65 bytes.
        let huge = open(container((1 << 31, 1 << 31), PIXEL_U16, 4, COMPRESSION_RAW, &[&[]]));
        let e = huge.raw_tile_bytes().unwrap_err().to_string();
        assert!(e.contains("2147483648x2147483648"), "{e}");
    }

    /// A plane past the last holds no tile, however large its number. The cell
    /// of plane `2^31` in a grid two tiles wide is `2^32`, which 32 bits wrap
    /// to the first.
    #[test]
    fn a_plane_past_the_last_has_no_tile() {
        let ets = open(container((16, 16), PIXEL_U8, 1, COMPRESSION_RAW, &[&[1; 256], &[2; 256]]));
        assert_eq!(ets.tile(0, 1, 0, 0).unwrap().length, 256);
        for plane in [1, 1 << 30, 1 << 31, u32::MAX] {
            assert_eq!(ets.tile(0, 0, 0, plane), None, "plane {plane}");
        }
    }

    /// The three (base, levels, coarsest) triples the corpus states, and which
    /// `level_size` has to reproduce.
    ///
    /// See the doc comment for where the right-hand column comes from. It is
    /// the file's own preview image rather than this function's output.
    #[test]
    fn coarsest_level_matches_the_vsi_preview() {
        assert_eq!(level_size((6753, 13196), 5), (211, 412));
        assert_eq!(level_size((66982, 76963), 8), (261, 300));
        assert_eq!(level_size((47938, 79322), 8), (187, 309));
    }

    /// Rounding up instead of truncating is the plausible alternative, and it
    /// disagrees with the file.
    ///
    /// Pinned so the difference stays visible.
    #[test]
    fn rounding_up_would_disagree_with_the_file() {
        let ceil = |v: u32, l: u32| (v + (1 << l) - 1) >> l;
        assert_eq!((ceil(66982, 8), ceil(76963, 8)), (262, 301));
        assert_ne!(level_size((66982, 76963), 8), (262, 301));
    }

    #[test]
    fn level_zero_is_the_base() {
        assert_eq!(level_size((66982, 76963), 0), (66982, 76963));
    }

    /// The record length follows the header's dimension count.
    ///
    /// Both shapes are pinned, since 4 dimensions give 36 bytes and 6 give 44.
    /// Hardcoding either rejects the files that use the other.
    #[test]
    fn record_length_follows_the_dimension_count() {
        assert_eq!(record_len(4), 36);
        assert_eq!(record_len(6), 44);
    }
}
