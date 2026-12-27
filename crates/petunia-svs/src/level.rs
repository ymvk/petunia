// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! [`Level`], one resolution of an SVS pyramid.
//!
//! It decodes tiles on demand from the shared [`petunia_core::Source`], the
//! file itself for a local slide, and implements
//! [`petunia_core::LevelBackend`] for the generic API.

use std::sync::Arc;

use petunia_core::schedule::{self, copy_rect, Canvas, Job};
use petunia_core::source::{with_range, OffsetTable};
use petunia_core::cache::Releasable;
use petunia_core::{Array, Axes, AxisExtent, ChannelStorage, Error, LevelBackend, LevelInfo, LevelRect, Photometric, Result, SampleType, Selection, Source};

/// Upper bound for a single JPEG frame's declared width / height.
pub(crate) const JPEG_DIM_LIMIT: usize = 1 << 20;

use crate::tiff::{Ifd, TiffReader, tags};

/// One resolution of a tiled SVS pyramid.
///
/// Decodes JPEG / J2K / uncompressed tiles straight out of the [`Source`] the
/// slide was opened over. SVS has no Z/C/T axes, so every call must pass
/// [`petunia_core::Plane::ZERO`], which the [`petunia_core::LevelInfo::axes`]
/// declaration states explicitly.
pub struct Level {
    source: Arc<dyn Source>,
    info: LevelInfo,
    /// Each tile's offset and byte count, read from the file as they are
    /// needed.
    tile_offsets: OffsetTable,
    tile_byte_counts: OffsetTable,
    /// `JPEGTables` with its trailing `EOI` stripped, giving
    /// `SOI + DQT + DHT + ...`.
    jpeg_prefix: Vec<u8>,
    compression: u16,
    /// How a JPEG tile's components become RGB: see [`jpeg_channels`].
    jpeg_channels: petunia_codec::jpeg::Channels,
}

/// TIFF `PhotometricInterpretation` 6, YCbCr.
const PHOTOMETRIC_YCBCR: u32 = 6;

/// How a JPEG tile or strip of an IFD tagged `photometric` is decoded.
///
/// Aperio tags its JPEG data RGB and means it: the three components are the
/// pixels as they are, whatever the JPEG stream itself would suggest, so no
/// colour transform runs. An IFD tagged YCbCr asks for the standard transform,
/// which is what a TIFF library gives it.
pub(crate) fn jpeg_channels(photometric: u32) -> petunia_codec::jpeg::Channels {
    if photometric == PHOTOMETRIC_YCBCR {
        petunia_codec::jpeg::Channels::Rgb
    } else {
        petunia_codec::jpeg::Channels::RgbNoConvert
    }
}

impl Level {
    pub(crate) fn from_ifd(
        source: Arc<dyn Source>,
        reader: &TiffReader,
        ifd: &Ifd,
    ) -> Result<Self> {
        let width = reader.entry_scalar_u32(require(ifd, tags::IMAGE_WIDTH)?)?;
        let height = reader.entry_scalar_u32(require(ifd, tags::IMAGE_LENGTH)?)?;
        let tile_width = reader.entry_scalar_u32(require(ifd, tags::TILE_WIDTH)?)?;
        let tile_height = reader.entry_scalar_u32(require(ifd, tags::TILE_LENGTH)?)?;
        // A grid of tiles of no size would divide by zero.
        if tile_width == 0 || tile_height == 0 {
            return Err(Error::InvalidFormat(format!("svs: a tile of {tile_width}x{tile_height}")));
        }
        let compression = optional_scalar(reader, ifd, tags::COMPRESSION, 1)? as u16;
        let jpeg_channels = jpeg_channels(optional_scalar(reader, ifd, tags::PHOTOMETRIC, 2)?);
        let samples = optional_scalar(reader, ifd, tags::SAMPLES_PER_PIXEL, 3)? as u8;
        let bits = optional_scalar(reader, ifd, tags::BITS_PER_SAMPLE, 8)? as u8;

        let (sample_type, channels) = match (samples, bits) {
            (1, 8) => (SampleType::U8, 1u32),
            (1, 16) => (SampleType::U16, 1u32),
            (3, 8) => (SampleType::U8, 3u32),
            (4, 8) => (SampleType::U8, 4u32),
            _ => {
                return Err(Error::UnsupportedFormat(format!(
                    "{samples} samples x {bits} bits per sample"
                )));
            }
        };

        let tile_offsets = reader.entry_table(require(ifd, tags::TILE_OFFSETS)?)?;
        let tile_byte_counts = reader.entry_table(require(ifd, tags::TILE_BYTE_COUNTS)?)?;
        let expected =
            (width.div_ceil(tile_width) as usize) * (height.div_ceil(tile_height) as usize);
        if tile_offsets.len() != expected || tile_byte_counts.len() != expected {
            return Err(Error::InvalidFormat(format!(
                "tile offset/count mismatch: expected {expected}, got {} / {}",
                tile_offsets.len(),
                tile_byte_counts.len(),
            )));
        }

        let jpeg_prefix = ifd
            .get(tags::JPEG_TABLES)
            .map(|e| reader.entry_bytes(e))
            .transpose()?
            .map(|mut t| {
                if t.len() >= 2 && t[t.len() - 2..] == [0xff, 0xd9] {
                    t.truncate(t.len() - 2);
                }
                t
            })
            .unwrap_or_default();

        Ok(Level {
            source,
            info: LevelInfo {
                width,
                height,
                tile_width,
                tile_height,
                downsample: 1.0,
                sample_type,
                channel_storage: ChannelStorage::Interleaved,
                photometric: Photometric::from_samples(channels),
                axes: Axes { c: AxisExtent::of(channels), ..Axes::default() },
            },
            tile_offsets,
            tile_byte_counts,
            jpeg_prefix,
            compression,
            jpeg_channels,
        })
    }

    pub(crate) fn set_downsample(&mut self, d: f64) {
        self.info.downsample = d;
    }

    /// TIFF compression tag value for this level (e.g. `7` for JPEG,
    /// `1` for uncompressed).
    pub fn compression(&self) -> u16 {
        self.compression
    }

    pub fn info(&self) -> &LevelInfo {
        &self.info
    }

    fn check(&self, y0: u32, y1: u32, x0: u32, x1: u32) -> Result<()> {
        self.info.check_region((y0, y1), (x0, x1))
    }

    fn decode_region(&self, y0: u32, y1: u32, x0: u32, x1: u32) -> Result<Array> {
        self.check(y0, y1, x0, x1)?;
        let out_h = y1 - y0;
        let out_w = x1 - x0;
        let bpp = self.info.sample_type.bytes() * self.info.axes.c.size as usize;
        if out_w == 0 || out_h == 0 {
            return Ok(Array::new(
                [1, 1, out_h, out_w, self.info.axes.c.size],
                ChannelStorage::Interleaved,
                self.info.sample_type,
            ));
        }

        let mut out = petunia_core::array::zeroed(out_w as usize * out_h as usize * bpp);
        self.paste_region(LevelRect::new(x0, y0, x1, y1), &mut out)?;
        Array::from_raw(
            out,
            [1, 1, out_h, out_w, self.info.axes.c.size],
            ChannelStorage::Interleaved,
            self.info.sample_type,
        )
    }

    /// Stitch the tiles under `rect` into `out`, every channel interleaved,
    /// exactly the region's size.
    fn paste_region(&self, rect: LevelRect, out: &mut [u8]) -> Result<()> {
        if rect.is_empty() {
            return petunia_core::backend::fill_from(out, &[]);
        }
        let (out_w, out_h) = (rect.width(), rect.height());
        let bpp = self.info.sample_type.bytes() * self.info.axes.c.size as usize;
        let tw = self.info.tile_width;
        let th = self.info.tile_height;

        // Each covering tile fills its own cell of the region, so the tiles
        // decode concurrently and paste as they finish.
        let (cols, rows) = self.grid();
        let rgb8 = self.info.sample_type == SampleType::U8 && self.info.axes.c.size == 3;
        let tile_expected = tw as usize * th as usize * bpp;
        let jobs: Vec<Job<(u32, u32)>> = schedule::grid_jobs(rect, (tw, th)).collect();
        schedule::run_into(Canvas::new(out, out_w, out_h, bpp)?, &jobs, |job, dst| {
            let (col, row) = job.unit;
            if col >= cols {
                return Err(Error::OutOfBounds { axis: "tile_col", index: col, bound: cols });
            }
            if row >= rows {
                return Err(Error::OutOfBounds { axis: "tile_row", index: row, bound: rows });
            }
            let idx = row as usize * cols as usize + col as usize;
            let (offset, count) = self.tile_span(idx)?;
            if count == 0 {
                for row in dst.rows_mut() {
                    row.fill(0);
                }
                return Ok(());
            }
            if self.compression == tags::COMP_JPEG && rgb8 {
                // The tile decodes straight into the region, and only the part
                // of the tile it covers.
                let rgb = self.jpeg_channels;
                let spare = petunia_core::concurrency::inner_parallelism();
                return with_range(&*self.source, offset, count, |bytes| {
                    petunia_codec::jpeg::Jpeg::new(bytes, rgb, tw.max(th) as usize)
                        .tables(&self.jpeg_prefix)
                        .threads(spare)
                        .decode_rect(job.src, dst)?;
                    Ok(())
                });
            }
            if self.compression == tags::COMP_NONE {
                return with_range(&*self.source, offset, count, |tile_bytes| {
                    if tile_bytes.len() != tile_expected {
                        return Err(Error::InvalidFormat(format!(
                            "uncompressed tile size {} != expected {tile_expected}",
                            tile_bytes.len()
                        )));
                    }
                    let s = job.src;
                    let src = LevelRect::new(s.x0, s.y0, s.x1.min(tw), s.y1.min(th));
                    copy_rect(tile_bytes, tw as usize * bpp, src, bpp, dst);
                    Ok(())
                });
            }
            let tile = with_range(&*self.source, offset, count, |bytes| {
                self.decode_tile_bytes(bytes)
            })?;
            // A tile that decodes smaller than its cell fills only the pixels
            // it has.
            let s = job.src;
            let src = LevelRect::new(s.x0, s.y0, s.x1.min(tile.width()), s.y1.min(tile.height()));
            copy_rect(tile.as_slice(), tile.width() as usize * bpp, src, bpp, dst);
            Ok(())
        })
    }

    fn decode_tile(&self, col: u32, row: u32) -> Result<Array> {
        let (cols, rows) = self.grid();
        if col >= cols {
            return Err(Error::OutOfBounds { axis: "tile_col", index: col, bound: cols });
        }
        if row >= rows {
            return Err(Error::OutOfBounds { axis: "tile_row", index: row, bound: rows });
        }
        self.decode_tile_index(row as usize * cols as usize + col as usize)
    }

    /// The offset and byte count of tile `idx`.
    fn tile_span(&self, idx: usize) -> Result<(u64, usize)> {
        let missing = || Error::InvalidFormat(format!("tile {idx} is past the {} stored tiles", self.tile_offsets.len()));
        let offset = self.tile_offsets.get(idx).ok_or_else(missing)?;
        let count = self.tile_byte_counts.get(idx).ok_or_else(missing)?;
        let count = usize::try_from(count).map_err(|_| Error::InvalidFormat(format!("tile {idx} holds {count} bytes")))?;
        Ok((offset, count))
    }

    fn grid(&self) -> (u32, u32) {
        (
            self.info.width.div_ceil(self.info.tile_width),
            self.info.height.div_ceil(self.info.tile_height),
        )
    }

    fn decode_tile_index(&self, idx: usize) -> Result<Array> {
        let (offset, count) = self.tile_span(idx)?;
        if count == 0 {
            return Ok(Array::new(
                [1, 1, self.info.tile_height, self.info.tile_width, self.info.axes.c.size],
                ChannelStorage::Interleaved,
                self.info.sample_type,
            ));
        }
        if self.compression == tags::COMP_NONE {
            let bpp = self.info.sample_type.bytes() * self.info.axes.c.size as usize;
            let expected = self.info.tile_width as usize * self.info.tile_height as usize * bpp;
            let raw = self.source.range(offset, count)?.into_owned();
            if raw.len() != expected {
                return Err(Error::InvalidFormat(format!(
                    "uncompressed tile size {} != expected {expected}",
                    raw.len()
                )));
            }
            return Array::from_raw(
                raw,
                [1, 1, self.info.tile_height, self.info.tile_width, self.info.axes.c.size],
                ChannelStorage::Interleaved,
                self.info.sample_type,
            );
        }
        with_range(&*self.source, offset, count, |tile_bytes| {
            self.decode_tile_bytes(tile_bytes)
        })
    }

    fn decode_tile_bytes(&self, tile_bytes: &[u8]) -> Result<Array> {
        match self.compression {
            tags::COMP_JPEG => self.decode_jpeg(tile_bytes),
            tags::COMP_APERIO_J2K_YCBCR
            | tags::COMP_APERIO_J2K_RGB
            | tags::COMP_TIFF_J2K => self.decode_jpeg2000(tile_bytes),
            tags::COMP_NONE => {
                let bpp = self.info.sample_type.bytes() * self.info.axes.c.size as usize;
                let expected = self.info.tile_width as usize * self.info.tile_height as usize * bpp;
                if tile_bytes.len() != expected {
                    return Err(Error::InvalidFormat(format!(
                        "uncompressed tile size {} != expected {expected}",
                        tile_bytes.len()
                    )));
                }
                Array::from_raw(
                    tile_bytes.to_vec(),
                    [1, 1, self.info.tile_height, self.info.tile_width, self.info.axes.c.size],
                    ChannelStorage::Interleaved,
                    self.info.sample_type,
                )
            }
            tags::COMP_LZW => {
                // Rare for SVS pyramid tiles (they are JPEG / J2K), but valid
                // TIFF. Decode via the shared LZW primitive, then treat like an
                // uncompressed tile. No predictor handling (SVS emits none).
                let bpp = self.info.sample_type.bytes() * self.info.axes.c.size as usize;
                let expected =
                    self.info.tile_width as usize * self.info.tile_height as usize * bpp;
                let mut raw = petunia_codec::lzw::decode_tiff_sized(tile_bytes, expected)?;
                if raw.len() < expected {
                    return Err(Error::InvalidFormat(format!(
                        "SVS LZW tile decoded {} bytes < expected {expected}",
                        raw.len()
                    )));
                }
                raw.truncate(expected);
                Array::from_raw(
                    raw,
                    [1, 1, self.info.tile_height, self.info.tile_width, self.info.axes.c.size],
                    ChannelStorage::Interleaved,
                    self.info.sample_type,
                )
            }
            c => Err(Error::UnsupportedFormat(format!("compression code {c}"))),
        }
    }

    fn decode_jpeg2000(&self, tile_bytes: &[u8]) -> Result<Array> {
        // A level that declares 16-bit samples decodes wide, which is rare for
        // this format but valid.
        let wide = self.info.sample_type == SampleType::U16;
        let (tw, th) = (self.info.tile_width, self.info.tile_height);
        // The YCbCr code stores its components transformed and leaves the
        // transform to the reader. It is an 8-bit brightfield path.
        let tile = if !wide && self.compression == tags::COMP_APERIO_J2K_YCBCR {
            petunia_codec::jpeg2000::decode_tile_ycc(tile_bytes, tw, th)?
        } else {
            petunia_codec::jpeg2000::decode_tile(tile_bytes, wide, tw, th)?
        };
        if u32::from(tile.components) != self.info.axes.c.size {
            return Err(Error::UnsupportedFormat(format!(
                "SVS JPEG2000 tile has {} component(s) but the level declares {}",
                tile.components, self.info.axes.c.size
            )));
        }
        Array::from_raw(tile.data, [1, 1, th, tw, self.info.axes.c.size], ChannelStorage::Interleaved, self.info.sample_type)
    }

    fn decode_jpeg(&self, tile_bytes: &[u8]) -> Result<Array> {
        // The colour handling follows the IFD's photometric tag
        // (`jpeg_channels`). The quant / Huffman tables live in a shared
        // `JPEGTables` prefix.
        let rgb = self.jpeg_channels;
        // A frame larger than the tile it fills is refused before it decodes.
        let limit = self.info.tile_width.max(self.info.tile_height) as usize;
        let img = petunia_codec::jpeg::Jpeg::new(tile_bytes, rgb, limit).tables(&self.jpeg_prefix).decode()?;
        // A JPEG-compressed SVS tile is expected to be 3-channel; if the level
        // declared a grayscale or RGBA layout alongside JPEG, the decoded shape
        // would contradict `c.size` and mis-stride downstream - reject cleanly.
        if img.channels() != self.info.axes.c.size {
            return Err(Error::UnsupportedFormat(format!(
                "SVS JPEG tile decoded {} channel(s) but the level declares {}; \
                 JPEG tiles are 3-channel RGB",
                img.channels(),
                self.info.axes.c.size
            )));
        }
        Ok(img)
    }
}

impl Level {
    /// Turn upcoming `(col, row)` tiles into byte ranges and hand them to the
    /// source, which is what lets a remote read overlap round trips with the
    /// current tile's decode.
    ///
    /// This costs two table lookups per tile. A local file would ignore the
    /// hint, so none is made.
    pub(crate) fn prefetch_tiles(&self, tiles: &[(u32, u32)]) {
        if self.source.is_local() {
            return;
        }
        let (cols, rows) = self.grid();
        let ranges: Vec<std::ops::Range<u64>> = tiles
            .iter()
            .filter(|(col, row)| *col < cols && *row < rows)
            .filter_map(|(col, row)| {
                let idx = *row as usize * cols as usize + *col as usize;
                let offset = self.tile_offsets.get(idx)?;
                let count = self.tile_byte_counts.get(idx)?;
                // A zero-length tile is a blank, decoded without reading bytes.
                (count > 0).then(|| offset..offset + count)
            })
            .collect();
        if !ranges.is_empty() {
            self.source.prefetch(&ranges);
        }
    }

}

// ---------------------------------------------------------------------------
// Native `LevelBackend`
// ---------------------------------------------------------------------------

/// SVS stores chunky RGB JPEG tiles, so [`ChannelStorage::Interleaved`] is what
/// it serves for free, and a planar request is one transpose on top.
///
/// There is no tile-alignment predicate here. The iterators call
/// [`decode_tile`] directly, so a backend never has to recover `(col, row)` by
/// dividing pixel ranges it was handed. Axis checks are absent for the same
/// reason, because core validates the `Selection` once, above the trait.
///
/// [`decode_tile`]: LevelBackend::decode_tile
impl LevelBackend for Level {
    fn info(&self) -> &LevelInfo {
        &self.info
    }

    fn decode(
        &self,
        rect: LevelRect,
        sel: Selection,
        layout: ChannelStorage,
    ) -> Result<Array> {
        let img = self.decode_region(rect.y0, rect.y1, rect.x0, rect.x1)?;
        Ok(img.select_channels(sel.c.0, sel.c.1)?.to_layout(layout))
    }

    fn decode_into(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage, out: &mut [u8]) -> Result<()> {
        let n = self.info.axes.c.size;
        if sel.c == (0, n) && (layout == ChannelStorage::Interleaved || n == 1) {
            self.check(rect.y0, rect.y1, rect.x0, rect.x1)?;
            return self.paste_region(rect, out);
        }
        petunia_core::backend::fill_from(out, self.decode(rect, sel, layout)?.as_slice())
    }

    fn decode_tile(
        &self,
        col: u32,
        row: u32,
        sel: Selection,
        layout: ChannelStorage,
    ) -> Result<Array> {
        // The codec-native path: one JPEG tile, no stitch, no crop.
        let tile = self.decode_tile(col, row)?;
        Ok(tile.select_channels(sel.c.0, sel.c.1)?.to_layout(layout))
    }

    fn prefetch(&self, tiles: &[(u32, u32)], _sel: Selection) {
        self.prefetch_tiles(tiles);
    }
}

impl LevelBackend for AssociatedLevel {
    fn info(&self) -> &LevelInfo {
        &self.info
    }

    fn decode(
        &self,
        rect: LevelRect,
        sel: Selection,
        layout: ChannelStorage,
    ) -> Result<Array> {
        let full = self.decoded()?;
        let cropped = full.crop(rect.x0, rect.y0, rect.width(), rect.height())?;
        Ok(cropped.select_channels(sel.c.0, sel.c.1)?.to_layout(layout))
    }

    fn release(&self) {
        self.cached.release();
    }
}

/// Single-plane level wrapping an associated image (label / macro / thumbnail).
///
/// Associated images come back as `1 x 1` tile grids and are decoded lazily on
/// first access, and kept until released. Sub-region reads are supported via
/// crop.
pub struct AssociatedLevel {
    info: LevelInfo,
    cached: Releasable<Array>,
    decoder: Box<dyn Fn() -> Result<Array> + Send + Sync>,
}

impl AssociatedLevel {
    pub(crate) fn new(
        width: u32,
        height: u32,
        sample_type: SampleType,
        channels: u32,
        decoder: Box<dyn Fn() -> Result<Array> + Send + Sync>,
    ) -> Self {
        AssociatedLevel {
            info: LevelInfo {
                width,
                height,
                tile_width: width,
                tile_height: height,
                downsample: 1.0,
                sample_type,
                channel_storage: ChannelStorage::Interleaved,
                photometric: Photometric::from_samples(channels),
                axes: Axes { c: AxisExtent::of(channels), ..Axes::default() },
            },
            cached: Releasable::new(),
            decoder,
        }
    }

    fn decoded(&self) -> Result<Arc<Array>> {
        self.cached.get_or_try_init(|| (self.decoder)())
    }
}

impl AssociatedLevel {
}

fn require(ifd: &Ifd, tag: u16) -> Result<&crate::tiff::Entry> {
    ifd.get(tag)
        .ok_or_else(|| Error::MissingField(format!("tiff tag {tag}")))
}

fn optional_scalar(reader: &TiffReader, ifd: &Ifd, tag: u16, default: u32) -> Result<u32> {
    match ifd.get(tag) {
        Some(e) => reader.entry_scalar_u32(e),
        None => Ok(default),
    }
}
