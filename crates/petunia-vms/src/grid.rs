// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Tile grid resolution.
//!
//! It opens every JPEG named in the manifest, pulls its SOF dimensions and DRI,
//! validates row and column dimensional consistency, and computes the total
//! slide dimensions.
//!
//! VMS splits a slide that exceeds JPEG's 65535-pixel limit into a
//! `cols x rows` grid of independent JPEG files. All tiles in the
//! same column must share the same pixel width; all tiles in the
//! same row must share the same pixel height. The base-level
//! pyramid dimensions are then `Σ col widths x Σ row heights`.

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use petunia_core::Source;
use petunia_core::source::open_file;

use crate::error::{Error, Result};
use petunia_codec::jpeg::partial::{self as jpeg, JpegInfo};
use crate::manifest::Manifest;

/// One tile JPEG resolved from the manifest.
///
/// `source` owns the file's bytes for the lifetime of the [`TileGrid`];
/// downstream code reads ranges out of it.
pub struct Tile {
    pub col: u32,
    pub row: u32,
    pub path: PathBuf,
    /// JPEG header view (SOF dims, DRI, marker offsets).
    pub info: JpegInfo,
    pub source: Arc<dyn Source>,
}

impl Tile {
    /// Tile width in pixels (= `info.width`, but cast to `u32`).
    pub fn width(&self) -> u32 {
        self.info.width as u32
    }
    /// Tile height in pixels.
    pub fn height(&self) -> u32 {
        self.info.height as u32
    }
    /// Tile JPEG bytes, meaning the whole file.
    ///
    /// Borrowed from a resident source; any other source pays a copy, which
    /// is why a decode by restart interval reads only its intervals.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] if the source can no longer supply its own bytes
    /// (a truncated file, a dropped connection).
    pub fn bytes(&self) -> Result<Cow<'_, [u8]>> {
        self.source.range(0, self.source.len() as usize)
    }

    /// The tile JPEG's marker segments up to its first scan, which is all its
    /// ICC profile needs. It is a prefix of the file, not the whole of it.
    ///
    /// # Errors
    ///
    /// As [`Tile::bytes`], and [`Error::InvalidFormat`] when the file never
    /// reaches a scan.
    pub fn head(&self) -> Result<Cow<'_, [u8]>> {
        head(self.source.as_ref()).map(|(_, bytes)| bytes)
    }
}

impl std::fmt::Debug for Tile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tile")
            .field("col", &self.col)
            .field("row", &self.row)
            .field("path", &self.path)
            .field("width", &self.width())
            .field("height", &self.height())
            .field("restart_interval", &self.info.restart_interval)
            .finish_non_exhaustive()
    }
}

/// Resolved tile grid, holding the open tile JPEGs plus the per-column width
/// and per-row height arrays that derive the total slide dimensions.
pub struct TileGrid {
    /// Tiles in row-major order, indexed `tiles[row * cols + col]`.
    tiles: Vec<Tile>,
    cols: u32,
    rows: u32,
    /// Per-column tile width in pixels (length = `cols`).
    column_widths: Vec<u32>,
    /// Per-row tile height in pixels (length = `rows`).
    row_heights: Vec<u32>,
    /// Cumulative column-width prefix, giving the pixel x-origin of column
    /// `c` inside the virtual base level.
    ///
    /// Length = `cols + 1`.
    column_x: Vec<u32>,
    /// Cumulative row-height prefix, giving the pixel y-origin of row `r`.
    ///
    /// Length = `rows + 1`.
    row_y: Vec<u32>,
}

impl TileGrid {
    /// Resolve every tile JPEG referenced by `manifest`, using
    /// `manifest_dir` as the base for relative filenames (the spec
    /// says all peer files live next to the .vms manifest).
    pub fn open(manifest: &Manifest, manifest_dir: &Path) -> Result<Self> {
        let cols = manifest.no_jpeg_columns;
        let rows = manifest.no_jpeg_rows;

        let mut tiles: Vec<Option<Tile>> = (0..(cols as usize * rows as usize))
            .map(|_| None)
            .collect();

        for (col, row, name) in manifest.tiles() {
            let path = manifest_dir.join(name);
            let source = open_source(&path)?;
            let info = header(source.as_ref()).map_err(|e| {
                Error::InvalidFormat(format!(
                    "VMS tile ({col},{row}) at {}: {e}",
                    path.display()
                ))
            })?;
            tiles[row as usize * cols as usize + col as usize] = Some(Tile {
                col,
                row,
                path,
                info,
                source,
            });
        }

        // Manifest::tiles() iterates only the keys that exist;
        // parse_manifest already enforces every grid cell is
        // present. Treat any None remaining as an internal bug.
        let tiles: Vec<Tile> = tiles
            .into_iter()
            .map(|t| {
                t.ok_or_else(|| {
                    Error::InvalidFormat(
                        "VMS grid: internal: manifest claimed all tiles \
                         present but a slot is empty"
                            .into(),
                    )
                })
            })
            .collect::<Result<_>>()?;

        // Validate per-column width consistency and per-row height
        // consistency. The spec's tile geometry is: every column
        // shares one width, every row shares one height. If a
        // scanner ever emits a non-rectangular grid we surface a
        // clear error rather than silently picking a width.
        let mut column_widths = vec![0u32; cols as usize];
        let mut row_heights = vec![0u32; rows as usize];
        for tile in &tiles {
            let c = tile.col as usize;
            let r = tile.row as usize;
            let w = tile.width();
            let h = tile.height();
            if w == 0 || h == 0 {
                return Err(Error::InvalidFormat(format!(
                    "VMS tile ({},{}) at {}: SOF reports 0x0 dims",
                    tile.col,
                    tile.row,
                    tile.path.display()
                )));
            }
            if column_widths[c] == 0 {
                column_widths[c] = w;
            } else if column_widths[c] != w {
                return Err(Error::InvalidFormat(format!(
                    "VMS column {c}: tile ({},{}) has width {w}, \
                     expected {} from sibling tiles",
                    tile.col, tile.row, column_widths[c]
                )));
            }
            if row_heights[r] == 0 {
                row_heights[r] = h;
            } else if row_heights[r] != h {
                return Err(Error::InvalidFormat(format!(
                    "VMS row {r}: tile ({},{}) has height {h}, \
                     expected {} from sibling tiles",
                    tile.col, tile.row, row_heights[r]
                )));
            }
        }

        // Cumulative origins. Use checked arithmetic so a
        // pathological 65535 * 65535 * 4 grid doesn't silently
        // wrap u32.
        let mut column_x = Vec::with_capacity(cols as usize + 1);
        let mut acc: u32 = 0;
        column_x.push(0);
        for &w in &column_widths {
            acc = acc.checked_add(w).ok_or_else(|| {
                Error::InvalidFormat(format!(
                    "VMS grid: cumulative column width overflow at {acc}+{w}"
                ))
            })?;
            column_x.push(acc);
        }
        let total_width = acc;

        let mut row_y = Vec::with_capacity(rows as usize + 1);
        let mut acc: u32 = 0;
        row_y.push(0);
        for &h in &row_heights {
            acc = acc.checked_add(h).ok_or_else(|| {
                Error::InvalidFormat(format!(
                    "VMS grid: cumulative row height overflow at {acc}+{h}"
                ))
            })?;
            row_y.push(acc);
        }
        let total_height = acc;

        if total_width == 0 || total_height == 0 {
            return Err(Error::InvalidFormat(format!(
                "VMS grid resolved to {total_width}x{total_height} pixels"
            )));
        }

        Ok(Self {
            tiles,
            cols,
            rows,
            column_widths,
            row_heights,
            column_x,
            row_y,
        })
    }

    pub fn cols(&self) -> u32 {
        self.cols
    }
    pub fn rows(&self) -> u32 {
        self.rows
    }

    /// Total pixel width = Σ column widths.
    pub fn total_width(&self) -> u32 {
        *self.column_x.last().unwrap_or(&0)
    }
    /// Total pixel height = Σ row heights.
    pub fn total_height(&self) -> u32 {
        *self.row_y.last().unwrap_or(&0)
    }

    /// Per-column tile widths.
    pub fn column_widths(&self) -> &[u32] {
        &self.column_widths
    }
    /// Per-row tile heights.
    pub fn row_heights(&self) -> &[u32] {
        &self.row_heights
    }
    /// Per-column pixel x-origins (length cols+1).
    pub fn column_x(&self) -> &[u32] {
        &self.column_x
    }
    /// Per-row pixel y-origins (length rows+1).
    pub fn row_y(&self) -> &[u32] {
        &self.row_y
    }

    /// Borrow the tile at grid position `(col, row)`.
    pub fn tile(&self, col: u32, row: u32) -> Option<&Tile> {
        if col >= self.cols || row >= self.rows {
            return None;
        }
        self.tiles
            .get(row as usize * self.cols as usize + col as usize)
    }

    /// Iterator over every tile in row-major order.
    pub fn tiles(&self) -> impl Iterator<Item = &Tile> {
        self.tiles.iter()
    }
}

impl std::fmt::Debug for TileGrid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TileGrid")
            .field("cols", &self.cols)
            .field("rows", &self.rows)
            .field("total_width", &self.total_width())
            .field("total_height", &self.total_height())
            .finish_non_exhaustive()
    }
}

/// The header of the JPEG in `source`, parsed from a prefix that grows
/// fourfold until it holds the headers or the file ends.
pub(crate) fn header(source: &dyn Source) -> Result<JpegInfo> {
    head(source).map(|(info, _)| info)
}

/// [`header`], and the prefix it was parsed from. The prefix holds every
/// marker segment up to the first scan, which includes the tables and the APP2
/// segments an ICC profile is split across.
fn head(source: &dyn Source) -> Result<(JpegInfo, Cow<'_, [u8]>)> {
    let len = source.len() as usize;
    let mut n = len.min(64 << 10);
    loop {
        let bytes = source.range(0, n)?;
        match jpeg::parse(&bytes) {
            Ok(info) => return Ok((info, bytes)),
            Err(e) if n == len => return Err(e),
            Err(_) => n = n.saturating_mul(4).min(len),
        }
    }
}

fn open_source(path: &Path) -> Result<Arc<dyn Source>> {
    open_file(path).map_err(|e| {
        Error::InvalidFormat(format!(
            "VMS: cannot open tile {}: {e}",
            path.display()
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use petunia_core::source::MemSource;
    use petunia_core::{Array, ChannelStorage, SampleType};

    /// A noisy RGB JPEG `side` pixels a side, with `icc` split across APP2
    /// segments straight after SOI, as a scanner writes them.
    fn jpeg_with_icc(side: u32, icc: &[u8]) -> Vec<u8> {
        let mut s = 0x2545_f491u32;
        let noise = (0..side * side * 3)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 24) as u8
            })
            .collect();
        let img = Array::from_raw(noise, [1, 1, side, side, 3], ChannelStorage::Interleaved, SampleType::U8).unwrap();
        let jpeg = petunia_codec::jpeg::encode(&img, 90, None).unwrap();
        let chunks: Vec<&[u8]> = icc.chunks(65_519).collect();
        let mut out = jpeg[..2].to_vec();
        for (i, chunk) in chunks.iter().enumerate() {
            out.extend_from_slice(&[0xFF, 0xE2]);
            out.extend_from_slice(&((2 + 12 + 2 + chunk.len()) as u16).to_be_bytes());
            out.extend_from_slice(b"ICC_PROFILE\0");
            out.extend_from_slice(&[i as u8 + 1, chunks.len() as u8]);
            out.extend_from_slice(chunk);
        }
        out.extend_from_slice(&jpeg[2..]);
        out
    }

    #[test]
    fn the_head_holds_the_whole_icc_profile_but_not_the_scan() {
        // Two APP2 chunks, so the profile runs past the first 64 KiB the head reads.
        let icc: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
        let file = jpeg_with_icc(1024, &icc);
        let source = MemSource::new(file.clone());
        let (info, prefix) = head(&source).unwrap();
        assert!(prefix.len() < file.len() / 2, "the head is {} of {} bytes", prefix.len(), file.len());
        assert!(prefix.len() >= info.entropy_offset);
        assert_eq!(crate::decode::extract_icc(&prefix), Some(icc.clone()));
        assert_eq!(crate::decode::extract_icc(&file), Some(icc));
    }
}
