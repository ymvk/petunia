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
//! own IFD carrying the tile layout tags plus the encoded tile data. The tile
//! decoder of [`petunia_tiff`] reads them all (`decoder`). A three-sample IFD
//! gives chunky 24-bit RGB and a one-sample IFD gives 8-bit grayscale.
//!
//! [`TileReader`] serves the tiles of one IFD to a caller that walks the IFDs
//! itself. The levels of a slide do not go through it.

use petunia_core::schedule::{copy_rect, DstRows};
use petunia_core::source::OffsetTable;
use petunia_core::{LevelRect, SampleType};
use petunia_tiff::InnerLevel;

use crate::error::{Error, Result};
use crate::tiff::{tags, Ifd, TiffReader};

/// The decoder of `ifd`, whose tiles of no bytes read as zeros.
///
/// The descriptor says what the samples mean, so a palette page reads as the
/// samples it stores.
pub(crate) fn decoder(reader: &TiffReader, ifd: &Ifd) -> Result<InnerLevel> {
    let mut inner = InnerLevel::from_ifd_unmapped(reader.source().clone(), reader, ifd)?;
    inner.set_background(Some(0));
    Ok(inner)
}

/// Layout of a single TIFF IFD's tiles.
pub struct TileReader {
    inner: InnerLevel,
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
    /// Compression scheme, which is `COMP_JPEG` for a JPEG-coded SCN tile.
    pub compression: u16,
    /// Photometric interpretation. Drives RGB vs Luma output.
    pub photometric: u16,
    /// Samples per pixel, 1 for a fluorescence channel and 3 for chunky-RGB
    /// brightfield.
    pub samples_per_pixel: u16,
    /// Sample width from `BitsPerSample`.
    ///
    /// Brightfield SCN is 8-bit and JPEG-coded, while real Leica fluorescence
    /// is usually 16-bit, stored uncompressed, LZW or Deflate.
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
        let entry = |tag, label| ifd.get(tag).ok_or_else(|| Error::InvalidFormat(format!("SCN IFD: missing {label}")));
        let (samples_per_pixel, sample_type) = pixel_samples(reader, ifd)?;
        let tile_offsets = reader.entry_table(entry(tags::TILE_OFFSETS, "TileOffsets")?)?;
        let tile_byte_counts = reader.entry_table(entry(tags::TILE_BYTE_COUNTS, "TileByteCounts")?)?;
        let inner = decoder(reader, ifd)?;
        let info = &inner.info;
        Ok(Self {
            image_width: info.width,
            image_height: info.height,
            tile_width: info.tile_width,
            tile_height: info.tile_height,
            tile_cols: info.width.div_ceil(info.tile_width),
            tile_rows: info.height.div_ceil(info.tile_height),
            tile_offsets,
            tile_byte_counts,
            compression: inner.compression(),
            photometric: reader.entry_scalar_u32(entry(tags::PHOTOMETRIC, "PhotometricInterpretation")?)? as u16,
            samples_per_pixel,
            sample_type,
            jpeg_tables: ifd.get(tags::JPEG_TABLES).map(|e| reader.entry_bytes(e)).transpose()?,
            inner,
        })
    }

    /// Hint that `tiles`, as `(col, row)`, are read next, so a remote read can
    /// overlap round trips with the current tile's decode.
    pub fn prefetch_tiles(&self, tiles: &[(u32, u32)]) {
        self.inner.prefetch_tiles(tiles);
    }

    /// Decode tile at grid coordinate `(col, row)`.
    ///
    /// Output is always `tile_width x tile_height` (codec-padded if the
    /// requested tile straddles the IFD's right / bottom edge).
    ///
    /// Returns RGB bytes for 3-sample IFDs and Luma bytes for 1-sample IFDs.
    pub fn decode_tile(&self, col: u32, row: u32) -> Result<DecodedTile> {
        let tile = self.inner.decode_tile(col, row)?;
        Ok(DecodedTile {
            width: tile.width(),
            height: tile.height(),
            n_channels: tile.channels(),
            sample_type: tile.sample_type(),
            data: tile.into_vec(),
        })
    }

    /// Decode `src` of the tile at `(col, row)` into `dst`, rows of `bpp` bytes
    /// per pixel, as [`TileReader::decode_tile`] and a paste would. Returns
    /// `None` when there is no such tile, or its pixels are not `bpp` bytes.
    pub fn fill_tile(&self, col: u32, row: u32, src: LevelRect, bpp: usize, dst: &mut DstRows) -> Option<Result<()>> {
        if col >= self.tile_cols || row >= self.tile_rows || bpp != self.samples_per_pixel as usize * self.sample_type.bytes() {
            return None;
        }
        Some(self.decode_tile(col, row).map(|tile| {
            let src = LevelRect::new(src.x0, src.y0, src.x1.min(tile.width), src.y1.min(tile.height));
            copy_rect(&tile.data, tile.width as usize * bpp, src, bpp, dst);
        }))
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

/// The samples of a pixel of an IFD, and their type.
pub(crate) fn pixel_samples(reader: &TiffReader, ifd: &Ifd) -> Result<(u16, SampleType)> {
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
    Ok((samples_per_pixel, sample_type))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiff::TiffReader;
    use petunia_core::{MemSource, Source};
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

    /// A header may claim no samples, or an image its tile does not fill. Each
    /// is an error, with no memory set aside for the claim.
    #[test]
    fn samples_and_sizes_a_macro_cannot_have_are_errors() {
        let whole = |bytes: Vec<u8>| {
            let (reader, ifds) = TiffReader::from_source(Arc::new(MemSource::new(bytes))).expect("parse tiff");
            decoder(&reader, &ifds[0]).and_then(|inner| inner.decode_whole())
        };
        assert!(whole(tiff_with_tile(8, 0, &[1, 2, 3, 4])).is_err());
        assert_eq!(whole(tiff_with_tile(8, 2, &[5; 8])).unwrap().as_slice(), [5; 8]);
        let three = tiff_with_tile(8, 3, &[7; 12]);
        assert_eq!(whole(three.clone()).unwrap().as_slice(), [7; 12]);
        // The values of the first two entries, the width and height.
        for side in [3u16, 1 << 14, u16::MAX] {
            let mut claims = three.clone();
            for at in [18, 30] {
                claims[at..at + 2].copy_from_slice(&side.to_le_bytes());
            }
            assert!(whole(claims).is_err(), "{side}");
        }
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
