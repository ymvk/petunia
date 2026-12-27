// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Tile decode for one TIFF IFD.
//!
//! Each pyramid level, and each channel of a fluorescence level, lives in its
//! own IFD carrying the tile layout tags plus the encoded tile data.
//! [`TileReader`] reads the layout once at construction and serves individual
//! tiles through [`TileReader::decode_tile`], routed by the IFD's photometric
//! interpretation. A three-sample IFD gives chunky 24-bit RGB and a one-sample
//! IFD gives 8-bit grayscale.
//!
//! An IFD carrying a `JPEGTables` abbreviated-tables segment has its tables
//! stand in front of each tile's own. Files seen so far store each tile as a
//! self-contained JPEG, but the dispatch is there for writers that do not.

use std::sync::Arc;

use petunia_core::schedule::{copy_rect, DstRows};
use petunia_core::source::{with_range, OffsetTable};
use petunia_core::{LevelRect, SampleType, Source};

use crate::error::{Error, Result};
use crate::tiff::{tags, Ifd, TiffReader};

/// The bytes `w x h` pixels of `samples` take, for a buffer sized from the
/// header alone. More than 4 GiB is an error: no tile or macro image comes near
/// it, and a damaged header may claim any size.
pub(crate) fn image_bytes(w: u32, h: u32, samples: u32, sample_type: SampleType) -> Result<usize> {
    (u64::from(w) * u64::from(h))
        .checked_mul(u64::from(samples) * sample_type.bytes() as u64)
        .filter(|&n| n <= 1 << 32)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| Error::InvalidFormat(format!("SCN IFD: {w}x{h} pixels of {samples} samples are more than petunia decodes at once")))
}

/// Layout of a single TIFF IFD's tiled JPEG payload.
pub struct TileReader {
    source: Arc<dyn Source>,
    /// Pixel width of the IFD's full image.
    pub image_width: u32,
    pub image_height: u32,
    /// Tile dimensions (TileWidth / TileLength).
    pub tile_width: u32,
    pub tile_height: u32,
    /// Number of tiles in row-major order, `tile_cols` by `tile_rows`.
    pub tile_cols: u32,
    pub tile_rows: u32,
    /// Per-tile file offsets and byte counts (length = tile_cols
    /// * tile_rows), read from the file as they are needed.
    pub tile_offsets: OffsetTable,
    pub tile_byte_counts: OffsetTable,
    /// Compression scheme, which must be `COMP_JPEG` for a JPEG-coded SCN
    /// tile. Anything unsupported surfaces `UnsupportedFormat`.
    pub compression: u16,
    /// Photometric interpretation. Drives RGB vs Luma output.
    pub photometric: u16,
    /// Samples per pixel, 1 for a fluorescence channel and 3 for chunky-RGB
    /// brightfield.
    pub samples_per_pixel: u16,
    /// Sample width from `BitsPerSample`.
    ///
    /// Brightfield SCN is 8-bit and JPEG-coded, while real Leica fluorescence
    /// is usually 16-bit, stored uncompressed, LZW or Deflate. Assuming 8 here
    /// would silently truncate every 16-bit channel to its low byte, so a
    /// bright signal would read as noise.
    pub sample_type: SampleType,
    /// Optional `JPEGTables` stream, whose tables stand in front of every
    /// tile's own.
    ///
    /// `None` when the IFD doesn't carry tag 347.
    pub jpeg_tables: Option<Vec<u8>>,
}

impl TileReader {
    /// Build a TileReader by extracting the relevant tags from a
    /// pre-parsed IFD.
    pub fn from_ifd(reader: &TiffReader, ifd: &Ifd) -> Result<Self> {
        let image_width = scalar_u32(reader, ifd, tags::IMAGE_WIDTH, "ImageWidth")?;
        let image_height = scalar_u32(reader, ifd, tags::IMAGE_LENGTH, "ImageLength")?;
        let tile_width = scalar_u32(reader, ifd, tags::TILE_WIDTH, "TileWidth")?;
        let tile_height = scalar_u32(reader, ifd, tags::TILE_LENGTH, "TileLength")?;
        if tile_width == 0 || tile_height == 0 {
            return Err(Error::InvalidFormat(format!(
                "SCN IFD: tile dims {tile_width}x{tile_height}"
            )));
        }
        let tile_cols = image_width.div_ceil(tile_width);
        let tile_rows = image_height.div_ceil(tile_height);
        let expected_tiles = tile_cols as u64 * tile_rows as u64;

        let offsets_entry = ifd
            .get(tags::TILE_OFFSETS)
            .ok_or_else(|| Error::InvalidFormat("SCN IFD: missing TileOffsets".into()))?;
        let counts_entry = ifd
            .get(tags::TILE_BYTE_COUNTS)
            .ok_or_else(|| Error::InvalidFormat("SCN IFD: missing TileByteCounts".into()))?;
        let tile_offsets = reader.entry_table(offsets_entry)?;
        let tile_byte_counts = reader.entry_table(counts_entry)?;
        if tile_offsets.len() as u64 != expected_tiles {
            return Err(Error::InvalidFormat(format!(
                "SCN IFD: TileOffsets count {} != expected {expected_tiles}",
                tile_offsets.len()
            )));
        }
        if tile_byte_counts.len() as u64 != expected_tiles {
            return Err(Error::InvalidFormat(format!(
                "SCN IFD: TileByteCounts count {} != expected {expected_tiles}",
                tile_byte_counts.len()
            )));
        }

        let compression = scalar_u32(reader, ifd, tags::COMPRESSION, "Compression")? as u16;
        let photometric =
            scalar_u32(reader, ifd, tags::PHOTOMETRIC, "PhotometricInterpretation")? as u16;
        let samples_per_pixel = ifd
            .get(tags::SAMPLES_PER_PIXEL)
            .map(|e| reader.entry_scalar_u32(e).map(|v| v as u16))
            .transpose()?
            .unwrap_or(1);
        if samples_per_pixel == 0 {
            return Err(Error::InvalidFormat("SCN IFD: SamplesPerPixel = 0".into()));
        }

        // BitsPerSample is per-sample and may be an array (one entry per
        // channel); SCN never mixes widths within an IFD, so the first entry
        // decides. Absent means 8, per the TIFF default.
        let bits = ifd
            .get(tags::BITS_PER_SAMPLE)
            .map(|e| reader.entry_u64(e))
            .transpose()?
            .and_then(|v| v.first().copied())
            .unwrap_or(8);
        let sample_type = match bits {
            8 => SampleType::U8,
            16 => SampleType::U16,
            other => {
                return Err(Error::UnsupportedFormat(format!(
                    "SCN IFD: BitsPerSample = {other} (only 8 and 16 occur in SCN)"
                )));
            }
        };

        image_bytes(tile_width, tile_height, u32::from(samples_per_pixel), sample_type)?;

        let jpeg_tables = if let Some(t) = ifd.get(tags::JPEG_TABLES) {
            Some(reader.entry_bytes(t)?)
        } else {
            None
        };

        Ok(Self {
            source: reader.source().clone(),
            image_width,
            image_height,
            tile_width,
            tile_height,
            tile_cols,
            tile_rows,
            tile_offsets,
            tile_byte_counts,
            compression,
            photometric,
            samples_per_pixel,
            sample_type,
            jpeg_tables,
        })
    }

    /// Turn upcoming `(col, row)` tiles into byte ranges and hand them to the
    /// source, so a remote read can overlap round trips with the current tile's
    /// decode, with two table lookups per tile. A local file would ignore the
    /// hint, so none is made. Empty tile slots (byte count 0) are
    /// skipped, since they decode to zeros without reading anything.
    pub fn prefetch_tiles(&self, tiles: &[(u32, u32)]) {
        if self.source.is_local() {
            return;
        }
        let ranges: Vec<std::ops::Range<u64>> = tiles
            .iter()
            .filter(|(col, row)| *col < self.tile_cols && *row < self.tile_rows)
            .filter_map(|(col, row)| {
                let idx = *row as usize * self.tile_cols as usize + *col as usize;
                let offset = self.tile_offsets.get(idx)?;
                let count = self.tile_byte_counts.get(idx)?;
                (count > 0).then(|| offset..offset + count)
            })
            .collect();
        if !ranges.is_empty() {
            self.source.prefetch(&ranges);
        }
    }

    /// The offset and byte count of tile `idx`.
    fn tile_span(&self, idx: usize) -> Result<(u64, usize)> {
        let missing = || Error::InvalidFormat(format!("SCN: tile {idx} is past the {} stored tiles", self.tile_offsets.len()));
        let offset = self.tile_offsets.get(idx).ok_or_else(missing)?;
        let count = self.tile_byte_counts.get(idx).ok_or_else(missing)?;
        let count = usize::try_from(count).map_err(|_| Error::InvalidFormat(format!("SCN: tile {idx} holds {count} bytes")))?;
        Ok((offset, count))
    }

    /// Decode tile at grid coordinate `(col, row)`.
    ///
    /// Output is always `tile_width x tile_height` (codec-padded if the
    /// requested tile straddles the IFD's right / bottom edge).
    ///
    /// Returns RGB bytes for 3-sample IFDs and Luma bytes for 1-sample IFDs.
    pub fn decode_tile(&self, col: u32, row: u32) -> Result<DecodedTile> {
        if col >= self.tile_cols || row >= self.tile_rows {
            return Err(Error::OutOfBounds {
                axis: "tile",
                index: col.max(row),
                bound: self.tile_cols.max(self.tile_rows),
            });
        }
        let idx = row as usize * self.tile_cols as usize + col as usize;
        let (offset, count) = self.tile_span(idx)?;
        if count == 0 {
            // Tile slot reserved but empty - return a zeroed tile.
            return Ok(DecodedTile::zeroed(
                self.tile_width,
                self.tile_height,
                self.samples_per_pixel,
                self.sample_type,
            ));
        }
        if self.compression == tags::COMP_NONE {
            return self.finish_raw_tile(self.source.range(offset, count)?.into_owned());
        }
        with_range(&*self.source, offset, count, |raw| match self.compression {
            tags::COMP_JPEG => self.decode_jpeg_tile(raw),
            tags::COMP_LZW => {
                let len = self.tile_width as usize
                    * self.tile_height as usize
                    * self.samples_per_pixel as usize
                    * self.sample_type.bytes();
                self.finish_raw_tile(petunia_codec::lzw::decode_tiff_sized(raw, len)?)
            }
            tags::COMP_DEFLATE => {
                let len = self.tile_width as usize
                    * self.tile_height as usize
                    * self.samples_per_pixel as usize
                    * self.sample_type.bytes();
                self.finish_raw_tile(petunia_codec::deflate::inflate_zlib_sized(raw, len)?)
            }
            c => Err(Error::UnsupportedFormat(format!(
                "SCN: compression {c} not supported (JPEG / uncompressed / LZW / Deflate)"
            ))),
        })
    }

    /// Decode `src` of the tile at `(col, row)` straight into `dst`, rows of
    /// `bpp` bytes per pixel, as [`TileReader::decode_tile`] and a paste would.
    /// Returns `None` when the tile needs a separate decode buffer before
    /// pasting.
    pub fn fill_tile(&self, col: u32, row: u32, src: LevelRect, bpp: usize, dst: &mut DstRows) -> Option<Result<()>> {
        if col >= self.tile_cols || row >= self.tile_rows {
            return None;
        }
        let idx = row as usize * self.tile_cols as usize + col as usize;
        let count = self.tile_byte_counts.get(idx)?;
        if count == 0 {
            for row in dst.rows_mut() {
                row.fill(0);
            }
            return Some(Ok(()));
        }
        if self.compression == tags::COMP_JPEG
            && self.sample_type == SampleType::U8
            && matches!(self.samples_per_pixel, 1 | 3)
            && bpp == self.samples_per_pixel as usize
        {
            return Some(self.fill_jpeg_tile(idx, src, dst));
        }
        if self.compression == tags::COMP_NONE
            && self.samples_per_pixel <= 3
            && bpp == self.samples_per_pixel as usize * self.sample_type.bytes()
        {
            return Some(self.fill_raw_tile(idx, src, bpp, dst));
        }
        None
    }

    fn fill_raw_tile(&self, idx: usize, src: LevelRect, bpp: usize, dst: &mut DstRows) -> Result<()> {
        let (offset, count) = self.tile_span(idx)?;
        let expected = self.tile_width as usize * self.tile_height as usize * bpp;
        with_range(&*self.source, offset, count, |raw| {
            if raw.len() < expected {
                return Err(Error::InvalidFormat(format!(
                    "SCN raw tile has {} bytes, expected at least {expected}",
                    raw.len()
                )));
            }
            let clamped = LevelRect::new(
                src.x0,
                src.y0,
                src.x1.min(self.tile_width),
                src.y1.min(self.tile_height),
            );
            copy_rect(&raw[..expected], self.tile_width as usize * bpp, clamped, bpp, dst);
            Ok(())
        })
    }

    fn fill_jpeg_tile(&self, idx: usize, src: LevelRect, dst: &mut DstRows) -> Result<()> {
        let (offset, count) = self.tile_span(idx)?;
        let channels = if self.samples_per_pixel == 3 {
            petunia_codec::jpeg::Channels::Rgb
        } else {
            petunia_codec::jpeg::Channels::Luma
        };
        let tables = self.jpeg_tables.as_deref().unwrap_or_default();
        // The threads a read's tiles leave over go to the tile's own bands.
        let spare = petunia_core::concurrency::inner_parallelism();
        let (w, h) = with_range(&*self.source, offset, count, |raw| {
            petunia_codec::jpeg::Jpeg::new(raw, channels, self.tile_width.max(self.tile_height) as usize)
                .tables(tables)
                .threads(spare)
                .decode_rect(src, dst)
                .map_err(|e| Error::InvalidFormat(format!("SCN tile JPEG decode failed: {e}")))
        })?;
        if (w, h) != (self.tile_width, self.tile_height) {
            return Err(Error::InvalidFormat(format!(
                "SCN tile decoded {w}x{h}, expected {}x{}",
                self.tile_width, self.tile_height
            )));
        }
        Ok(())
    }

    /// Decode a JPEG tile, with the level's abbreviated `JPEGTables`, when it
    /// has them, standing in front of the tile's own tables.
    fn decode_jpeg_tile(&self, raw: &[u8]) -> Result<DecodedTile> {
        // A JPEG tile decodes to 8-bit samples, whatever `BitsPerSample` says.
        if self.sample_type != SampleType::U8 {
            return Err(Error::UnsupportedFormat(format!(
                "SCN JPEG tile of {:?} samples: only 8-bit JPEG is read",
                self.sample_type
            )));
        }
        self.decode_assembled(self.jpeg_tables.as_deref().unwrap_or_default(), raw)
    }

    /// Finish an uncompressed, LZW or Deflate tile, whose `raw` is already HWC
    /// pixel bytes.
    ///
    /// The length is validated against `tile_w x tile_h x samples_per_pixel x
    /// bytes_per_sample` and wrapped. 16-bit samples stay in the file's own
    /// byte order, which for SCN is the TIFF header's, the same order the rest
    /// of the reader indexes with. There is no TIFF predictor handling, since
    /// no SCN carries one, and horizontal differencing would go here if a
    /// `Predictor = 2` fixture appeared.
    fn finish_raw_tile(&self, mut raw: Vec<u8>) -> Result<DecodedTile> {
        if self.samples_per_pixel > 3 {
            return Err(Error::UnsupportedFormat(format!(
                "SCN tile: SamplesPerPixel = {} (only 1 or 3 are supported)",
                self.samples_per_pixel
            )));
        }
        let n_channels = self.samples_per_pixel as u32;
        let expected = self.tile_width as usize
            * self.tile_height as usize
            * n_channels as usize
            * self.sample_type.bytes();
        if raw.len() < expected {
            return Err(Error::InvalidFormat(format!(
                "SCN raw tile has {} bytes, expected at least {expected}",
                raw.len()
            )));
        }
        raw.truncate(expected);
        Ok(DecodedTile {
            data: raw,
            width: self.tile_width,
            height: self.tile_height,
            n_channels,
            sample_type: self.sample_type,
        })
    }

    fn decode_assembled(&self, tables: &[u8], bytes: &[u8]) -> Result<DecodedTile> {
        // We ask the decoder for Luma or RGB, so anything wider than 3 samples
        // would come back with fewer channels than the caller's buffers assume.
        if self.samples_per_pixel > 3 {
            return Err(Error::UnsupportedFormat(format!(
                "SCN tile: SamplesPerPixel = {} (only 1 or 3 are supported)",
                self.samples_per_pixel
            )));
        }
        let want_rgb = self.samples_per_pixel >= 3;
        let channels = if want_rgb {
            petunia_codec::jpeg::Channels::Rgb
        } else {
            petunia_codec::jpeg::Channels::Luma
        };
        // The threads a read's tiles leave over go to the tile's own bands.
        let spare = petunia_core::concurrency::inner_parallelism();
        let img = petunia_codec::jpeg::Jpeg::new(bytes, channels, self.tile_width.max(self.tile_height) as usize).tables(tables).threads(spare).decode().map_err(|e| {
            Error::InvalidFormat(format!("SCN tile JPEG decode failed: {e}"))
        })?;
        let dec_w = img.width();
        let dec_h = img.height();
        if dec_w != self.tile_width || dec_h != self.tile_height {
            return Err(Error::InvalidFormat(format!(
                "SCN tile decoded {}x{}, expected {}x{}",
                dec_w, dec_h, self.tile_width, self.tile_height
            )));
        }
        let pixels = img.into_vec();
        let n_channels: u32 = if want_rgb { 3 } else { 1 };
        let expected = dec_w as usize * dec_h as usize * n_channels as usize;
        if pixels.len() != expected {
            return Err(Error::InvalidFormat(format!(
                "SCN tile buffer {} bytes, expected {expected}",
                pixels.len()
            )));
        }
        Ok(DecodedTile {
            data: pixels,
            width: dec_w,
            height: dec_h,
            n_channels,
            // The JPEG path is 8-bit by construction: SCN's JPEG tiles are
            // baseline, and 16-bit fluorescence arrives uncompressed / LZW /
            // Deflate through `finish_raw_tile`.
            sample_type: SampleType::U8,
        })
    }
}

/// One decoded tile.
///
/// `data` is row-major HWC (or HW for grayscale), in `sample_type`'s native
/// width.
pub struct DecodedTile {
    pub data: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub n_channels: u32,
    /// Sample width of `data`.
    ///
    /// Follows the IFD except on the JPEG path, which is 8-bit by construction.
    pub sample_type: SampleType,
}

impl DecodedTile {
    fn zeroed(width: u32, height: u32, samples: u16, sample_type: SampleType) -> Self {
        let n_channels = if samples >= 3 { 3 } else { 1 };
        let len =
            width as usize * height as usize * n_channels as usize * sample_type.bytes();
        Self {
            data: vec![0; len],
            width,
            height,
            n_channels,
            sample_type,
        }
    }
}

fn scalar_u32(reader: &TiffReader, ifd: &Ifd, tag: u16, label: &str) -> Result<u32> {
    let entry = ifd
        .get(tag)
        .ok_or_else(|| Error::InvalidFormat(format!("SCN IFD: missing {label}")))?;
    reader.entry_scalar_u32(entry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiff::TiffReader;
    use petunia_core::MemSource;
    use std::sync::Arc;

    /// Build a one-IFD little-endian TIFF with a single uncompressed tile.
    ///
    /// There is no SCN XML descriptor here, because [`TileReader::from_ifd`]
    /// works off a plain IFD, and this exercises the layer that decides sample
    /// width. The fixture set has no 16-bit SCN, since all three real slides
    /// are 8-bit brightfield, so without this the 16-bit path would ship
    /// untested.
    fn tiff_with_tile(bits: u16, samples: u16, pixels: &[u8]) -> Vec<u8> {
        tiff_with_tile_count(bits, samples, pixels, pixels.len() as u32)
    }

    /// As [`tiff_with_tile`], with an explicit `TileByteCounts` so a test can
    /// declare the "reserved but empty" tile (count 0).
    fn tiff_with_tile_count(bits: u16, samples: u16, pixels: &[u8], count: u32) -> Vec<u8> {
        const TILE: u32 = 2;
        let entries: [(u16, u16, u32, u32); 9] = [
            (tags::IMAGE_WIDTH, 3, 1, TILE),
            (tags::IMAGE_LENGTH, 3, 1, TILE),
            (tags::BITS_PER_SAMPLE, 3, 1, bits as u32),
            (tags::COMPRESSION, 3, 1, 1), // none
            (tags::PHOTOMETRIC, 3, 1, if samples >= 3 { 2 } else { 1 }),
            (tags::SAMPLES_PER_PIXEL, 3, 1, samples as u32),
            (tags::TILE_WIDTH, 3, 1, TILE),
            (tags::TILE_LENGTH, 3, 1, TILE),
            (tags::TILE_BYTE_COUNTS, 4, 1, count),
        ];
        // Header (8) + entry count (2) + entries (12 each) + next-IFD (4).
        let ifd_start = 8u32;
        let ifd_len = 2 + (entries.len() as u32 + 1) * 12 + 4;
        let data_start = ifd_start + ifd_len;

        let mut out = Vec::new();
        out.extend_from_slice(b"II");
        out.extend_from_slice(&42u16.to_le_bytes());
        out.extend_from_slice(&ifd_start.to_le_bytes());
        out.extend_from_slice(&((entries.len() + 1) as u16).to_le_bytes());
        let push = |out: &mut Vec<u8>, tag: u16, ty: u16, count: u32, value: u32| {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(&value.to_le_bytes());
        };
        // Tags must be written in ascending order; TileOffsets (324) sorts
        // before TileByteCounts (325), so it is spliced in rather than appended.
        let mut all: Vec<(u16, u16, u32, u32)> = entries.to_vec();
        all.push((tags::TILE_OFFSETS, 4, 1, data_start));
        all.sort_by_key(|e| e.0);
        for (tag, ty, count, value) in all {
            push(&mut out, tag, ty, count, value);
        }
        out.extend_from_slice(&0u32.to_le_bytes()); // no next IFD
        assert_eq!(out.len() as u32, data_start, "IFD length miscomputed");
        out.extend_from_slice(pixels);
        out
    }

    fn reader_for(bytes: Vec<u8>) -> TileReader {
        let source: Arc<dyn Source> = Arc::new(MemSource::new(bytes));
        let (reader, ifds) = TiffReader::from_source(source).expect("parse tiff");
        TileReader::from_ifd(&reader, &ifds[0]).expect("tile reader")
    }

    /// A 16-bit tile must come back 16-bit, with both bytes of every sample
    /// intact.
    ///
    /// Reading it as 8-bit keeps only the low byte, so a bright 16-bit signal
    /// decodes as noise.
    #[test]
    fn a_16_bit_tile_decodes_at_full_width() {
        let values: [u16; 4] = [0, 4096, 32768, 65535];
        let pixels: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tr = reader_for(tiff_with_tile(16, 1, &pixels));

        assert_eq!(tr.sample_type, SampleType::U16);
        let tile = tr.decode_tile(0, 0).expect("decode");
        assert_eq!(tile.sample_type, SampleType::U16);
        assert_eq!(tile.n_channels, 1);
        assert_eq!(
            tile.data.len(),
            4 * 2,
            "16-bit tile came back {} bytes; a truncating read gives 4",
            tile.data.len()
        );

        let got: Vec<u16> = tile
            .data
            .as_chunks::<2>().0.iter()
            .map(|p| u16::from_le_bytes([p[0], p[1]]))
            .collect();
        assert_eq!(got, values, "sample values were truncated or byte-swapped");
    }

    /// A header may claim no samples, two, or a tile past counting. Each is an
    /// error, where a macro image was pasted from a tile that held less than it
    /// took.
    #[test]
    fn samples_and_sizes_a_macro_cannot_have_are_errors() {
        let parse = |bytes: Vec<u8>| {
            let (reader, ifds) = TiffReader::from_source(Arc::new(MemSource::new(bytes))).expect("parse tiff");
            TileReader::from_ifd(&reader, &ifds[0])
        };
        assert!(parse(tiff_with_tile(8, 0, &[1, 2, 3, 4])).is_err());
        let two = parse(tiff_with_tile(8, 2, &[0; 8])).expect("two samples parse");
        assert!(crate::scan::decode_full_image_to_rgb(&two).is_err());
        let three = parse(tiff_with_tile(8, 3, &[7; 12])).expect("three samples parse");
        assert_eq!(crate::scan::decode_full_image_to_rgb(&three).unwrap().as_slice(), [7; 12]);

        assert_eq!(image_bytes(1 << 16, 1 << 15, 1, SampleType::U16).unwrap(), 1 << 32);
        assert!(image_bytes(1 << 16, 1 << 16, 3, SampleType::U8).is_err());
        assert!(image_bytes(u32::MAX, u32::MAX, 0xFFFF, SampleType::U16).is_err());
    }

    /// The 8-bit path must be untouched by the change.
    #[test]
    fn an_8_bit_tile_still_decodes_as_before() {
        let pixels = vec![10u8, 20, 30, 40];
        let tr = reader_for(tiff_with_tile(8, 1, &pixels));
        assert_eq!(tr.sample_type, SampleType::U8);
        let tile = tr.decode_tile(0, 0).expect("decode");
        assert_eq!(tile.data, pixels);
        assert_eq!(tile.sample_type, SampleType::U8);
    }

    /// A missing tile is a zero fill, and it must be the *right size*. A
    /// zeroed 8-bit buffer handed to a 16-bit stitcher is a half-row of garbage
    /// rather than a blank tile.
    #[test]
    fn a_missing_16_bit_tile_zero_fills_at_the_right_width() {
        // Count 0 is the "slot reserved, nothing written" case.
        let bytes = tiff_with_tile_count(16, 1, &[0u8; 8], 0);
        let tile = reader_for(bytes).decode_tile(0, 0).expect("decode");
        assert_eq!(tile.data.len(), 2 * 2 * 2, "zero-fill sized for 8-bit");
        assert!(tile.data.iter().all(|&b| b == 0));
    }

    /// Widths SCN never uses must be refused at construction rather than
    /// producing mis-strided pixels later.
    #[test]
    fn unsupported_sample_widths_are_rejected() {
        let source: Arc<dyn Source> = Arc::new(MemSource::new(tiff_with_tile(32, 1, &[0; 16])));
        let (reader, ifds) = TiffReader::from_source(source).expect("parse tiff");
        match TileReader::from_ifd(&reader, &ifds[0]) {
            Err(Error::UnsupportedFormat(msg)) => {
                assert!(msg.contains("BitsPerSample"), "unhelpful message: {msg}");
            }
            Err(other) => panic!("expected UnsupportedFormat, got {other:?}"),
            Ok(_) => panic!("32-bit samples were accepted"),
        }
    }
}
