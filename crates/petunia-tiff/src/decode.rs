// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Per-IFD decoder covering one resolution of one image.
//!
//! It unifies tiled and stripped layouts behind one grid, dispatches the
//! byte-stream and image codecs, then applies the fix-up chain. The chain is
//! decompress, undo predictor, endian swab, MINISWHITE invert, and running it
//! in any other order corrupts the samples. Both predictors write host-order
//! bytes as they undo, so a tile with a predictor skips the swab. JPEG owns
//! its own colour transform, so it bypasses the predictor, swab and invert
//! chain. A JPEG 2000 tile bypasses the chain too, and reads as the
//! components its codestream holds.

use std::cell::RefCell;
use std::sync::Arc;

use petunia_codec::jpeg::{Channels, Jpeg};
use petunia_core::schedule::{self, copy_rect, Canvas, DstRows, Job};
use petunia_core::source::OffsetTable;
use petunia_core::{Array, Axes, AxisExtent, ChannelStorage, DimensionOrder, Error, LevelInfo, LevelRect, Result, SampleType, Source};

use crate::layout;
use crate::photometric::{self, ColorMap};
use crate::predictor::{self, Predictor};
use crate::tiff::{ByteOrder, Entry, Ifd, TiffReader, tags};

thread_local! {
    /// Per-thread buffer a stored unit decodes into before its paste.
    static UNIT_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Per-unit sample count and MINISWHITE inversion override, letting planar
/// single-sample decodes share `InnerLevel` without cloning `Arc`/`Vec` fields.
#[derive(Clone, Copy)]
struct UnitSpec {
    spp: u8,
    invert: bool,
}

/// The largest unit that decodes into [`UNIT_SCRATCH`]. A larger one, such as
/// a strip holding a whole level, gets a buffer of its own, so that the thread
/// does not keep it.
const SCRATCH_MAX: usize = 8 << 20;

/// Decoder for one TIFF IFD (one resolution level of one image).
///
/// Cheap to clone, since it shares `Arc<dyn Source>` and clones the `Vec<u64>`
/// offset tables and `Vec<u8>` JPEG prefix. `info` is the finished
/// [`LevelInfo`] the outer `Level` exposes. `downsample` starts at 1.0 and the
/// pyramid layer rewrites it once the base width is known.
/// The decoder is `pub` so dialect crates (e.g. `petunia-philips`) can reuse
/// the tile/strip decode + region stitcher instead of re-parsing TIFF. The
/// `background` fill and the dimension/downsample setters are the hooks those
/// dialects need (Philips uses sparse tiles + XML-declared true dimensions).
/// How a page stores its pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stored {
    /// A grid of tiles of the level's tile size.
    Tiles,
    /// Strips the level's width across, each of `rows` rows but the last,
    /// which holds what is left.
    Strips { rows: u32 },
}

#[derive(Clone)]
pub struct InnerLevel {
    source: Arc<dyn Source>,
    pub info: LevelInfo,
    stored: Stored,
    /// Each stored unit's offset and byte count, read from the file as they
    /// are needed.
    offsets: OffsetTable,
    byte_counts: OffsetTable,
    /// Why the tables of a page of strips could not be read, when they could
    /// not. They are then empty, and every read of the page is this error.
    unreadable: Option<Arc<str>>,
    compression: u16,
    predictor: Predictor,
    samples_per_pixel: u8,
    bits_per_sample: u8,
    invert: bool,
    jpeg_prefix: Vec<u8>,
    planar_config: u16,
    big_endian: bool,
    /// The page of indices and the colours they stand for, when this level is
    /// a palette page read as RGB. Its units decode through here.
    palette: Option<Arc<Palette>>,
    /// When set, a tile whose `TileByteCount` is 0 (an omitted / sparse tile)
    /// decodes to a solid tile of this byte value instead of erroring.
    ///
    /// Philips TIFF uses this for background-only regions (fill = 255 = white).
    background: Option<u8>,
    /// Whether three-sample JPEG tiles hold the pixels themselves, with no
    /// colour transform to undo.
    jpeg_unconverted: bool,
    /// Whether a JPEG tile may be of another size than its cell.
    jpeg_any_size: bool,
    /// Whether JPEG 2000 tiles of 8-bit samples hold YCbCr that their stream
    /// does not say is transformed.
    jpeg2000_ycc: bool,
}

/// What a palette page's units decode through.
#[derive(Clone)]
struct Palette {
    indices: InnerLevel,
    colours: Arc<ColorMap>,
}

/// What a palette page reads as.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PaletteAs {
    /// The colours its indices stand for.
    Rgb,
    /// The indices it stores.
    Indices,
}

impl InnerLevel {
    pub fn tiled(&self) -> bool {
        self.stored == Stored::Tiles
    }

    /// Fill omitted (`TileByteCount == 0`) tiles with `Some(byte)` instead of
    /// erroring.
    ///
    /// Off by default; dialect readers opt in (Philips -> white).
    pub fn set_background(&mut self, fill: Option<u8>) {
        self.set(|level| level.background = fill);
    }

    /// Make a change to this level and, where it is a palette page, to the
    /// page of indices its units decode through, so that the two stay one
    /// page.
    fn set(&mut self, change: impl Fn(&mut InnerLevel)) {
        change(self);
        if let Some(palette) = &mut self.palette {
            change(&mut Arc::make_mut(palette).indices);
        }
    }

    /// Read the three components of a JPEG tile as red, green and blue as
    /// they are, instead of undoing the YCbCr transform the stream implies.
    ///
    /// Off by default. For a dialect whose tags say so where the stream does
    /// not.
    pub fn set_jpeg_unconverted(&mut self, unconverted: bool) {
        self.set(|level| level.jpeg_unconverted = unconverted);
    }

    /// Read a JPEG tile of another size than its cell, up to the longer side
    /// of the cell, instead of refusing it. It fills the pixels it shares with
    /// the cell, and any others of the cell are zero.
    ///
    /// Off by default.
    pub fn set_jpeg_any_size(&mut self, any: bool) {
        self.set(|level| level.jpeg_any_size = any);
    }

    /// Convert 8-bit JPEG 2000 tiles from YCbCr to RGB after their decode, for
    /// a dialect that leaves the transform to the reader.
    ///
    /// Off by default, as such a tile reads as the components it holds.
    pub fn set_jpeg2000_ycc(&mut self, ycc: bool) {
        self.set(|level| level.jpeg2000_ycc = ycc);
    }

    /// The page's `Compression` tag, 7 for JPEG and 1 for samples stored as
    /// they are.
    pub fn compression(&self) -> u16 {
        self.compression
    }

    /// Override the level's logical dimensions.
    ///
    /// TIFF `ImageWidth`/`Length` can be tile-padded (Philips); the true
    /// dimensions come from a metadata dialect, and the tile grid is unchanged
    /// (the last tile just crops).
    pub fn set_dimensions(&mut self, width: u32, height: u32) {
        self.set(|level| (level.info.width, level.info.height) = (width, height));
    }

    /// Set the level's downsample relative to the pyramid base.
    pub fn set_downsample(&mut self, downsample: f64) {
        self.set(|level| level.info.downsample = downsample);
    }

    /// The decoder of `ifd`. A palette page reads as 8-bit RGB, each index as
    /// the colour the page's `ColorMap` gives it.
    ///
    /// # Errors
    ///
    /// [`Error::MissingField`], [`Error::InvalidFormat`] or
    /// [`Error::UnsupportedFormat`] for a page this reader cannot decode.
    pub fn from_ifd(source: Arc<dyn Source>, reader: &TiffReader, ifd: &Ifd) -> Result<Self> {
        Self::build(source, reader, ifd, PaletteAs::Rgb)
    }

    /// [`InnerLevel::from_ifd`] for a dialect whose own metadata says what the
    /// samples mean, where a palette page reads as the indices it stores.
    ///
    /// An OME-TIFF channel can carry a colour map as its display table while
    /// its samples stay the measurement.
    ///
    /// # Errors
    ///
    /// As [`InnerLevel::from_ifd`].
    pub fn from_ifd_unmapped(source: Arc<dyn Source>, reader: &TiffReader, ifd: &Ifd) -> Result<Self> {
        Self::build(source, reader, ifd, PaletteAs::Indices)
    }

    /// What [`InnerLevel::from_ifd_unmapped`] says of the pixels of `ifd`,
    /// from the page's own tags.
    ///
    /// The tables of its tiles, its JPEG tables and its colour map are not
    /// looked at, so a page this describes may still have no decoder. It is
    /// for a level that is described when its slide opens and decoded when it
    /// is read.
    ///
    /// # Errors
    ///
    /// As [`InnerLevel::from_ifd`], for what the tags alone show.
    pub fn describe(reader: &TiffReader, ifd: &Ifd) -> Result<LevelInfo> {
        let page = Page::read(reader, ifd)?;
        let (tile_width, tile_height, stored) = grid(reader, ifd, page.width, page.height)?;
        if tile_width == 0 || tile_height == 0 {
            return Err(Error::InvalidFormat(format!("tiff: {stored:?} of {tile_width}x{tile_height}")));
        }
        Ok(LevelInfo {
            width: page.width,
            height: page.height,
            tile_width,
            tile_height,
            downsample: 1.0,
            sample_type: page.sample_type,
            channel_storage: page.channel_storage,
            photometric: page.photo,
            axes: page.axes,
        })
    }

    /// The decoder of `ifd`, a palette page reading as `palette` says.
    fn build(source: Arc<dyn Source>, reader: &TiffReader, ifd: &Ifd, palette: PaletteAs) -> Result<Self> {
        let Page { width, height, compression, samples, bits, photometric, planar_config, predictor, sample_type, photo, invert, channel_storage, axes } =
            Page::read(reader, ifd)?;
        let big_endian = reader.byte_order() == ByteOrder::Big;

        let mut unreadable: Option<Arc<str>> = None;
        let (tile_width, tile_height, stored) = grid(reader, ifd, width, height)?;
        let (offsets, byte_counts) = if stored == Stored::Tiles {
            (reader.entry_table(require(ifd, tags::TILE_OFFSETS)?)?, reader.entry_table(require(ifd, tags::TILE_BYTE_COUNTS)?)?)
        } else {
            // A page of strips whose tables cannot be read still opens, as it
            // may be a label beside a slide that is whole. Its reads fail, and
            // say why.
            let mut table = |tag| -> Result<OffsetTable> {
                Ok(reader.entry_table(require(ifd, tag)?).unwrap_or_else(|e| {
                    unreadable.get_or_insert_with(|| format!("tiff tag {tag} cannot be read: {e}").into());
                    OffsetTable::held(Vec::new())
                }))
            };
            (table(tags::STRIP_OFFSETS)?, table(tags::STRIP_BYTE_COUNTS)?)
        };
        // A grid of tiles or strips of no size would divide by zero.
        if tile_width == 0 || tile_height == 0 {
            return Err(Error::InvalidFormat(format!("tiff: {stored:?} of {tile_width}x{tile_height}")));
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

        let level = InnerLevel {
            source,
            info: LevelInfo {
                width,
                height,
                tile_width,
                tile_height,
                downsample: 1.0,
                sample_type,
                channel_storage,
                photometric: photo,
                axes,
            },
            stored,
            offsets,
            byte_counts,
            unreadable,
            compression,
            predictor,
            samples_per_pixel: samples,
            bits_per_sample: bits,
            invert,
            jpeg_prefix,
            planar_config,
            big_endian,
            palette: None,
            background: None,
            jpeg_unconverted: false,
            jpeg_any_size: false,
            jpeg2000_ycc: false,
        };
        if photometric != tags::PHOTO_PALETTE || palette == PaletteAs::Indices {
            return Ok(level);
        }
        if samples != 1 || !matches!(sample_type, SampleType::U8 | SampleType::U16) {
            return Err(Error::UnsupportedFormat(format!(
                "a TIFF palette page of {samples} samples of {sample_type}: one 8-bit or 16-bit index is read"
            )));
        }
        let colours = ColorMap::new(&reader.entry_u32(require(ifd, tags::COLOR_MAP)?)?, bits)?;
        Ok(level.coloured(Arc::new(colours)))
    }

    /// This level of indices as the RGB level of their `colours`.
    fn coloured(self, colours: Arc<ColorMap>) -> InnerLevel {
        let info = LevelInfo {
            sample_type: SampleType::U8,
            channel_storage: ChannelStorage::Interleaved,
            photometric: petunia_core::Photometric::Rgb,
            axes: Axes { c: AxisExtent::of(3), ..self.info.axes },
            ..self.info.clone()
        };
        InnerLevel {
            info,
            samples_per_pixel: 3,
            bits_per_sample: 8,
            planar_config: 1,
            jpeg_prefix: Vec::new(),
            palette: Some(Arc::new(Palette { indices: self.clone(), colours })),
            ..self
        }
    }

    /// The colour a palette page's map ramps up to from black, when it does
    /// so in a straight line ([`ColorMap::ramp`]).
    pub(crate) fn palette_ramp(&self) -> Option<[u8; 3]> {
        self.palette.as_ref()?.colours.ramp()
    }

    /// The level of the indices of a palette page, and any other level as it
    /// is.
    pub(crate) fn unmapped(self) -> InnerLevel {
        match &self.palette {
            Some(p) => p.indices.clone(),
            None => self,
        }
    }

    /// Where this page's samples start and how many bytes they take, when its
    /// strips are uncompressed and stored back to back, so that a stack whose
    /// pages follow each other puts the next page that far on. `None` for any
    /// other page.
    pub(crate) fn contiguous_span(&self) -> Option<(u64, u64)> {
        if let Some(p) = &self.palette {
            return p.indices.contiguous_span();
        }
        if self.tiled() || self.compression != tags::COMP_NONE || self.planar_separate() || self.offsets.is_empty() {
            return None;
        }
        let start = self.offsets.get(0)?;
        let mut end = start;
        for (offset, count) in self.offsets.iter().zip(self.byte_counts.iter()) {
            if offset != end {
                return None;
            }
            end = end.checked_add(count)?;
        }
        let pixels = u64::from(self.info.width) * u64::from(self.info.height);
        let page = pixels.checked_mul(u64::from(self.samples_per_pixel) * self.info.sample_type.bytes() as u64)?;
        (end - start == page).then_some((start, page))
    }

    /// This page with every stored unit `by` bytes further into the file.
    pub(crate) fn shifted(&self, by: u64) -> Result<InnerLevel> {
        if let Some(p) = &self.palette {
            return Ok(p.indices.shifted(by)?.coloured(Arc::clone(&p.colours)));
        }
        let offsets = self
            .offsets
            .iter()
            .map(|offset| offset.checked_add(by))
            .collect::<Option<Vec<u64>>>()
            .ok_or_else(|| Error::InvalidFormat(format!("a page {by} bytes on overflows the file offsets")))?;
        Ok(InnerLevel { offsets: OffsetTable::held(offsets), ..self.clone() })
    }

    fn byte_order(&self) -> ByteOrder {
        if self.big_endian {
            ByteOrder::Big
        } else {
            ByteOrder::Little
        }
    }

    fn grid(&self) -> (u32, u32) {
        let cols = self.info.width.div_ceil(self.info.tile_width);
        let rows = self.info.height.div_ceil(self.cell().1);
        (cols, rows)
    }

    /// Whether the tiles are in memory or in a local file, where
    /// [`InnerLevel::prefetch_tiles`] has nothing to do.
    pub fn is_local(&self) -> bool {
        self.source.is_local()
    }

    /// Turn upcoming `(col, row)` tiles into byte ranges and hand them to the
    /// source, so a remote read can overlap round trips with the current
    /// tile's decode.
    ///
    /// This is two table lookups per tile. A local file would ignore the hint,
    /// so none is made. Sparse tiles, whose byte count
    /// is zero, are skipped, since they decode to a fill without reading
    /// anything.
    pub fn prefetch_tiles(&self, tiles: &[(u32, u32)]) {
        let (cols, rows) = self.grid();
        if cols == 0 || rows == 0 || self.source.is_local() {
            return;
        }
        let planar = self.planar_config == 2 && self.samples_per_pixel > 1;
        let per_plane = u64::from(cols) * u64::from(rows);
        let planes = if planar { u32::from(self.samples_per_pixel) } else { 1 };
        let mut ranges: Vec<std::ops::Range<u64>> = Vec::with_capacity(tiles.len().saturating_mul(planes as usize));
        for (col, row) in tiles {
            if *col >= cols || *row >= rows {
                continue;
            }
            for plane in 0..planes {
                let idx = plane_index(plane, per_plane, *col, *row, cols);
                let (Some(offset), Some(count)) =
                    (self.offsets.get(idx), self.byte_counts.get(idx))
                else {
                    continue;
                };
                if count > 0 {
                    ranges.push(offset..offset.saturating_add(count));
                }
            }
        }
        if !ranges.is_empty() {
            self.source.prefetch(&ranges);
        }
    }

    /// The file offset of stored unit `idx`.
    fn unit_offset(&self, idx: usize) -> Result<u64> {
        self.offsets.get(idx).ok_or_else(|| match &self.unreadable {
            Some(why) => Error::InvalidFormat(why.to_string()),
            None => Error::InvalidFormat(format!("unit {idx} is past the {} stored offsets", self.offsets.len())),
        })
    }

    /// The stored byte count of unit `idx`.
    fn unit_len(&self, idx: usize) -> Result<usize> {
        let n = self.byte_counts.get(idx).ok_or_else(|| match &self.unreadable {
            Some(why) => Error::InvalidFormat(why.to_string()),
            None => Error::InvalidFormat(format!("unit {idx} is past the {} stored byte counts", self.byte_counts.len())),
        })?;
        usize::try_from(n).map_err(|_| Error::InvalidFormat(format!("unit {idx} holds {n} bytes")))
    }

    /// Whether each sample is stored as its own plane (`PlanarConfiguration` 2).
    pub(crate) fn planar_separate(&self) -> bool {
        self.planar_config == 2 && self.samples_per_pixel > 1
    }

    /// The pitch of the stored grid, which is the tile size, or the full width
    /// and the rows per strip.
    fn cell(&self) -> (u32, u32) {
        match self.stored {
            Stored::Tiles => (self.info.tile_width, self.info.tile_height),
            Stored::Strips { rows } => (self.info.width, rows),
        }
    }

    /// The grid position `(col, row)` checked against the grid, and the
    /// stored size of the unit there. The last strip holds only the rows left.
    fn unit_size(&self, col: u32, row: u32) -> Result<(u32, u32, u32, u32)> {
        let (cols, rows) = self.grid();
        if col >= cols {
            return Err(Error::OutOfBounds { axis: "tile_col", index: col, bound: cols });
        }
        if row >= rows {
            return Err(Error::OutOfBounds { axis: "tile_row", index: row, bound: rows });
        }
        let (tw, th) = match self.stored {
            Stored::Tiles => (self.info.tile_width, self.info.tile_height),
            Stored::Strips { rows: per } => (self.info.width, (self.info.height - row * per).min(per)),
        };
        Ok((cols, rows, tw, th))
    }

    fn full_spec(&self) -> UnitSpec {
        UnitSpec { spp: self.samples_per_pixel, invert: self.invert }
    }

    /// Single-sample spec for one plane of a planar-separate level.
    /// MINISWHITE is a single-sample grayscale convention; a planar colour
    /// image never carries it, so never invert per plane.
    fn plane_spec(&self) -> UnitSpec {
        UnitSpec { spp: 1, invert: false }
    }

    pub fn decode_tile(&self, col: u32, row: u32) -> Result<Array> {
        let (cols, rows, tw, th) = self.unit_size(col, row)?;

        if self.planar_separate() {
            return self.decode_tile_planar(col, row, cols, rows, tw, th);
        }

        let idx = unit_index(col, row, cols);
        // An omitted (sparse) tile has a zero byte-count. With a background
        // fill configured it decodes to a solid tile; otherwise it is an error.
        if self.unit_len(idx)? == 0 {
            return self.blank_tile(self.samples_per_pixel, tw, th);
        }
        self.decode_unit(self.full_spec(), idx, tw, th)
    }

    /// Decode unit `idx` of this level, a `tw x th` tile or strip, with
    /// `spec`, this level or one plane of it. An uncompressed unit is read
    /// straight into the buffer that becomes its pixels; any other is read
    /// where the source keeps it or into the thread's scratch.
    fn decode_unit(&self, spec: UnitSpec, idx: usize, tw: u32, th: u32) -> Result<Array> {
        if let Some(Palette { indices, colours }) = self.palette.as_deref() {
            let stored = indices.decode_unit(indices.full_spec(), idx, tw, th)?;
            let mut out = vec![0; unit_bytes(tw, th, 3, 1)?];
            colours.expand(stored.as_slice(), indices.info.sample_type, &mut out);
            return Array::from_raw(out, [1, 1, th, tw, 3], ChannelStorage::Interleaved, SampleType::U8);
        }
        if self.compression == tags::COMP_NONE {
            let mut raw = Vec::new();
            self.source.read_append(self.unit_offset(idx)?, self.unit_len(idx)?, &mut raw)?;
            return self.finish_raw(spec, raw, tw, th);
        }
        self.with_unit(idx, |bytes| self.decode_compressed(spec, bytes, tw, th))
    }

    /// [`InnerLevel::decode_unit`] into `out`, which holds exactly the decoded
    /// unit.
    fn decode_unit_into(&self, spec: UnitSpec, idx: usize, tw: u32, th: u32, out: &mut [u8]) -> Result<()> {
        if let Some(Palette { indices, colours }) = self.palette.as_deref() {
            // The indices go to the end of `out`, where their colours do not
            // overwrite them before they are read.
            let from = out.len().checked_sub(indices.raw_tile_len(tw, th)).filter(|_| out.len() == self.raw_tile_len(tw, th));
            let Some(from) = from else {
                return petunia_core::backend::fill_from(out, self.decode_unit(spec, idx, tw, th)?.as_slice());
            };
            indices.decode_unit_into(indices.full_spec(), idx, tw, th, &mut out[from..])?;
            colours.expand_within(indices.info.sample_type, out);
            return Ok(());
        }
        if self.compression == tags::COMP_NONE
            && out.len() == self.raw_tile_len_spec(spec.spp, tw, th)
            && self.unit_len(idx)? >= out.len()
        {
            self.source.read_at(self.unit_offset(idx)?, out)?;
            return self.fix_up(spec, out, tw, th);
        }
        self.with_unit(idx, |bytes| self.decode_compressed_into(spec, bytes, tw, th, out))
    }

    /// Call `f` with the stored bytes of unit `idx`
    /// ([`petunia_core::source::with_range`]).
    fn with_unit<R>(&self, idx: usize, f: impl FnOnce(&[u8]) -> Result<R>) -> Result<R> {
        petunia_core::source::with_range(&*self.source, self.unit_offset(idx)?, self.unit_len(idx)?, f)
    }

    /// Background fill byte for a sparse (`unit_len == 0`) tile, or error if
    /// no background fill is configured.
    fn sparse_fill(&self) -> Result<u8> {
        self.background.ok_or_else(|| {
            Error::InvalidFormat(
                "TIFF tile has zero byte-count (sparse) but no background fill is configured".into(),
            )
        })
    }

    /// A solid tile of `spp` samples for an omitted / sparse tile position.
    fn blank_tile(&self, spp: u8, tw: u32, th: u32) -> Result<Array> {
        let fill = self.sparse_fill()?;
        let len = unit_bytes(tw, th, spp as usize, self.info.sample_type.bytes())?;
        Array::from_raw(
            vec![fill; len],
            [1, 1, th, tw, spp as u32],
            ChannelStorage::Interleaved,
            self.info.sample_type,
        )
    }

    /// Fill `out` directly with the configured sparse background byte without
    /// allocating an intermediate tile buffer.
    fn fill_blank_into(&self, spp: u8, tw: u32, th: u32, out: &mut [u8]) -> Result<()> {
        let fill = self.sparse_fill()?;
        let expected = self.raw_tile_len_spec(spp, tw, th);
        if out.len() != expected {
            return Err(Error::InvalidOperation {
                operation: "LevelBackend::decode_into",
                reason: format!("output buffer is {} bytes, expected {expected}", out.len()),
            });
        }
        out.fill(fill);
        Ok(())
    }

    /// The stored index and size of sample plane `sample` of the
    /// planar-separate tile at `(col, row)`.
    fn plane_unit(&self, col: u32, row: u32, sample: u32) -> Result<(usize, u32, u32)> {
        let (cols, rows, tw, th) = self.unit_size(col, row)?;
        let per_plane = self.plane_units(cols, rows)?;
        Ok((plane_index(sample, per_plane, col, row, cols), tw, th))
    }

    /// The units one sample plane of a planar-separate level of `cols` by
    /// `rows` units has.
    ///
    /// # Errors
    ///
    /// When the level stores fewer offsets than its planes have units.
    fn plane_units(&self, cols: u32, rows: u32) -> Result<u64> {
        let per_plane = u64::from(cols) * u64::from(rows);
        let all = per_plane.checked_mul(self.samples_per_pixel.into());
        if all.is_none_or(|all| (self.offsets.len() as u64) < all) {
            return Err(Error::InvalidFormat(format!(
                "planar=2 expects {per_plane} tile offsets for each of {} samples, got {}",
                self.samples_per_pixel,
                self.offsets.len()
            )));
        }
        Ok(per_plane)
    }

    /// Sample plane `sample` of the planar-separate tile at `(col, row)`, one
    /// channel wide.
    fn decode_tile_plane(&self, col: u32, row: u32, sample: u32) -> Result<Array> {
        let (idx, tw, th) = self.plane_unit(col, row, sample)?;
        if self.unit_len(idx)? == 0 {
            return self.blank_tile(1, tw, th);
        }
        self.decode_unit(self.plane_spec(), idx, tw, th)
    }

    /// [`InnerLevel::decode_tile_plane`] into `out`, which holds exactly the
    /// plane's samples.
    fn decode_tile_plane_into(&self, col: u32, row: u32, sample: u32, out: &mut [u8]) -> Result<()> {
        let (idx, tw, th) = self.plane_unit(col, row, sample)?;
        if self.unit_len(idx)? == 0 {
            return self.fill_blank_into(1, tw, th, out);
        }
        self.decode_unit_into(self.plane_spec(), idx, tw, th, out)
    }

    /// [`InnerLevel::decode_tile`] into `out`, which holds exactly the tile's
    /// samples, for a level that is not planar-separate.
    fn decode_tile_into(&self, col: u32, row: u32, out: &mut [u8]) -> Result<()> {
        let (cols, _, tw, th) = self.unit_size(col, row)?;
        let idx = unit_index(col, row, cols);
        if self.unit_len(idx)? == 0 {
            return self.fill_blank_into(self.samples_per_pixel, tw, th, out);
        }
        self.decode_unit_into(self.full_spec(), idx, tw, th, out)
    }

    fn decode_tile_planar(
        &self,
        col: u32,
        row: u32,
        cols: u32,
        rows: u32,
        tw: u32,
        th: u32,
    ) -> Result<Array> {
        let chans = self.samples_per_pixel as usize;
        if chans == 0 {
            return Err(Error::InvalidFormat("planar=2 with samples=0".into()));
        }
        self.plane_units(cols, rows)?;
        let plane_byte_per_pixel = (self.bits_per_sample as usize / 8).max(1);
        self.planes_can_fill(col, row, 0..chans as u32, tw, th)?;
        let mut out = vec![0u8; unit_bytes(tw, th, chans, plane_byte_per_pixel)?];
        for c in 0..chans {
            let plane = self.decode_tile_plane(col, row, c as u32)?;
            let plane_stride = plane.channels() as usize * plane.sample_type().bytes();
            // Fits: `out` above holds this many pixels times the channels.
            let n_pix = tw as usize * th as usize;
            let expected_pixels = plane.as_slice().len() / plane_stride;
            if expected_pixels < n_pix {
                return Err(Error::InvalidFormat(format!(
                    "planar tile decode produced {expected_pixels} pixels, expected {n_pix}"
                )));
            }
            let sample_bytes = plane_byte_per_pixel.min(plane_stride);
            for i in 0..n_pix {
                let dst = (i * chans + c) * plane_byte_per_pixel;
                let src = i * plane_stride;
                out[dst..dst + sample_bytes]
                    .copy_from_slice(&plane.as_slice()[src..src + sample_bytes]);
                if sample_bytes < plane_byte_per_pixel {
                    for j in sample_bytes..plane_byte_per_pixel {
                        out[dst + j] = 0;
                    }
                }
            }
        }
        Array::from_raw(
            out,
            [1, 1, th, tw, self.samples_per_pixel as u32],
            ChannelStorage::Interleaved,
            self.info.sample_type,
        )
    }

    /// Every sample of the region, interleaved.
    pub fn decode_region(&self, y0: u32, y1: u32, x0: u32, x1: u32) -> Result<Array> {
        self.info.check_region((y0, y1), (x0, x1))?;
        let all = (0, self.samples_per_pixel as u32);
        self.read_region(LevelRect::new(x0, y0, x1, y1), all, ChannelStorage::Interleaved)
    }

    /// Every sample of the level, interleaved, for an image a reader decodes
    /// whole and keeps, such as a label.
    ///
    /// # Errors
    ///
    /// As [`InnerLevel::read_region`], and [`Error::InvalidFormat`] for a level
    /// of more than 4 GiB, or one whose units store too few bytes for its
    /// pixels. The size comes from the header alone, which in a damaged file
    /// may claim any, so both are refused before memory is set aside for it.
    pub fn decode_whole(&self) -> Result<Array> {
        if let Some(why) = &self.unreadable {
            return Err(Error::InvalidFormat(why.to_string()));
        }
        let (w, h) = (self.info.width, self.info.height);
        unit_bytes(w, h, self.samples_per_pixel as usize, self.info.sample_type.bytes())?;
        let stored = self.palette.as_ref().map_or(self, |p| &p.indices);
        let blank = |n| n == 0 && self.background.is_some();
        let most = |n: u64| if blank(n) { usize::MAX } else { self.most_decoded(usize::try_from(n).unwrap_or(usize::MAX)) };
        let held = self.byte_counts.iter().fold(0usize, |sum, n| sum.saturating_add(most(n)));
        if held < stored.raw_tile_len(w, h) {
            return Err(Error::InvalidFormat(format!("an image of {w}x{h} stores too few bytes to decode to that")));
        }
        self.decode_region(0, h, 0, w)
    }

    /// Samples `c0..c1` of `rect` in `layout`.
    ///
    /// A planar-separate level decodes only the requested planes. Read
    /// planar, each plane of each tile is its own job. Read interleaved, each
    /// tile is one job that decodes its planes concurrently on its share of
    /// the budget and interleaves them as it pastes, so no pass over the whole
    /// region converts the layout afterwards.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] when `rect` leaves the level, and
    /// [`Error::InvalidOperation`] when `c0..c1` is not within the samples.
    pub fn read_region(&self, rect: LevelRect, (c0, c1): (u32, u32), layout: ChannelStorage) -> Result<Array> {
        let spp = self.samples_per_pixel as u32;
        if c0 > c1 || c1 > spp {
            return Err(Error::InvalidOperation {
                operation: "read",
                reason: format!("samples {c0}..{c1} are outside 0..{spp}"),
            });
        }
        // One whole stored tile: the decoded tile is the region, with no
        // canvas to fill and no copy into it.
        if let Some((col, row)) = self.whole_tile(rect) {
            if !self.planar_separate() {
                return Ok(self.decode_tile(col, row)?.select_channels(c0, c1)?.to_layout(layout));
            }
            if layout == ChannelStorage::Planar {
                return self.decode_tile_planes(col, row, (c0, c1));
            }
        }
        let (w, h) = (rect.width(), rect.height());
        let st = self.info.sample_type;
        if self.pastes_as(c0, c1, layout) {
            let n = c1 - c0;
            let mut out = petunia_core::array::zeroed_for(region_bytes(w, h, n, st.bytes())?, self.info.tiles_under(rect));
            self.paste_into(rect, (c0, c1), layout, &mut out)?;
            return Array::from_raw(out, [1, 1, h, w, n], layout, st);
        }
        // A chunky level asked for some of its samples, or for planes: stitch
        // every sample interleaved, then take what was asked.
        let mut out = petunia_core::array::zeroed_for(region_bytes(w, h, spp, st.bytes())?, self.info.tiles_under(rect));
        self.paste_into(rect, (0, spp), ChannelStorage::Interleaved, &mut out)?;
        Ok(Array::from_raw(out, [1, 1, h, w, spp], ChannelStorage::Interleaved, st)?
            .select_channels(c0, c1)?
            .to_layout(layout))
    }

    /// [`InnerLevel::read_region`] into `out`, which is exactly
    /// `[1, 1, height, width, c1 - c0]` in `layout`.
    ///
    /// Where the stitch produces that layout it pastes straight into `out`;
    /// otherwise it reads and copies.
    ///
    /// # Errors
    ///
    /// As [`InnerLevel::read_region`], plus [`Error::InvalidOperation`] when
    /// `out` is not the region's size.
    pub fn read_region_into(&self, rect: LevelRect, (c0, c1): (u32, u32), layout: ChannelStorage, out: &mut [u8]) -> Result<()> {
        let spp = self.samples_per_pixel as u32;
        if c0 > c1 || c1 > spp {
            return Err(Error::InvalidOperation {
                operation: "read",
                reason: format!("samples {c0}..{c1} are outside 0..{spp}"),
            });
        }
        if self.pastes_as(c0, c1, layout) {
            return self.paste_into(rect, (c0, c1), layout, out);
        }
        petunia_core::backend::fill_from(out, self.read_region(rect, (c0, c1), layout)?.as_slice())
    }

    /// Whether the stitch itself produces samples `c0..c1` in `layout`. A
    /// planar-separate level does for any samples and either layout. A chunky
    /// level does for all its samples interleaved, or for a single sample.
    fn pastes_as(&self, c0: u32, c1: u32, layout: ChannelStorage) -> bool {
        let spp = self.samples_per_pixel as u32;
        self.planar_separate() || ((c0, c1) == (0, spp) && (layout == ChannelStorage::Interleaved || spp == 1))
    }

    /// Stitch samples `c0..c1` of `rect` into `out`, laid out as the stitch
    /// lays them. A planar-separate level read planar stacks its planes as
    /// rows, and any other read puts the samples side by side.
    fn paste_into(&self, rect: LevelRect, (c0, c1): (u32, u32), layout: ChannelStorage, out: &mut [u8]) -> Result<()> {
        let (w, h) = (rect.width(), rect.height());
        let bytes = self.info.sample_type.bytes();
        let jobs = self.region_jobs(rect, (c0, c1), 0, layout)?;
        if self.planar_separate() && layout == ChannelStorage::Planar {
            let n = c1 - c0;
            let rows = n.checked_mul(h).ok_or_else(|| Error::InvalidOperation {
                operation: "read",
                reason: format!("{n} planes of {h} rows overflow u32"),
            })?;
            return stitch(Canvas::new(out, w, rows, bytes)?, &jobs, bytes);
        }
        let bpp = (c1 - c0) as usize * bytes;
        stitch(Canvas::new(out, w, h, bpp)?, &jobs, bpp)
    }

    /// The tile `rect` covers exactly, when it is one whole stored tile inside
    /// the level.
    fn whole_tile(&self, rect: LevelRect) -> Option<(u32, u32)> {
        let (tw, th) = (self.info.tile_width, self.info.tile_height);
        let whole = self.tiled()
            && tw > 0
            && th > 0
            && rect.x0.is_multiple_of(tw)
            && rect.y0.is_multiple_of(th)
            && (rect.width(), rect.height()) == (tw, th)
            && rect.x1 <= self.info.width
            && rect.y1 <= self.info.height;
        whole.then(|| (rect.x0 / tw, rect.y0 / th))
    }

    /// The jobs that read samples `c0..c1` of `rect`, filling canvas rows
    /// from `top`.
    ///
    /// A chunky level gets one job per tile carrying every sample, because its
    /// samples share one stored unit, and ignores the range and `layout`. A
    /// planar-separate level read into a planar canvas gets one job per tile
    /// and sample, and sample `c0 + k` fills the rows from
    /// `top + k * rect.height()`, so the planes stack as rows. Read into an
    /// interleaved canvas, it gets one job per tile holding samples `c0..c1`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] when `rect` leaves the level.
    pub fn region_jobs(
        &self,
        rect: LevelRect,
        (c0, c1): (u32, u32),
        top: u32,
        layout: ChannelStorage,
    ) -> Result<Vec<Job<Unit<'_>>>> {
        self.info.check_region((rect.y0, rect.y1), (rect.x0, rect.x1))?;
        if rect.is_empty() {
            return Ok(Vec::new());
        }
        let whats: Vec<What> = match (self.planar_separate(), layout) {
            (false, _) => vec![What::Tile(self)],
            (true, ChannelStorage::Interleaved) => vec![What::Planes(self, c0, c1)],
            (true, ChannelStorage::Planar) => (c0..c1).map(|sample| What::Plane(self, sample)).collect(),
        };
        Ok(grid_jobs(self.cell(), rect, top, &whats))
    }

    /// Sample planes `c0..c1` of the planar-separate tile at `(col, row)` as
    /// one planar tile. The planes decode concurrently on the calling thread's
    /// budget.
    fn decode_tile_planes(&self, col: u32, row: u32, (c0, c1): (u32, u32)) -> Result<Array> {
        let (_, _, tw, th) = self.unit_size(col, row)?;
        self.planes_can_fill(col, row, c0..c1, tw, th)?;
        stack_tile(tw, th, self.info.sample_type, c1 - c0, |k, out| self.decode_tile_plane_into(col, row, c0 + k, out))
    }

    /// Refuse a planar tile one of whose planes stores too few bytes to decode
    /// to a whole plane ([`InnerLevel::can_fill`]).
    fn planes_can_fill(&self, col: u32, row: u32, planes: std::ops::Range<u32>, tw: u32, th: u32) -> Result<()> {
        let plane = unit_bytes(tw, th, 1, self.info.sample_type.bytes())?;
        for c in planes {
            let (idx, _, _) = self.plane_unit(col, row, c)?;
            self.can_fill(idx, plane).map_err(|e| within_plane(e, c, col, row))?;
        }
        Ok(())
    }

    /// Refuse stored unit `idx` when it holds too few bytes to decode to
    /// `need`, or holds none and the level has no background to read it as.
    ///
    /// The unit would fail to decode anyway. Refusing it first keeps a damaged
    /// file from having a whole tile of several planes set aside before any of
    /// them is read, as the tile's size comes from the header alone. A unit
    /// that stores nothing is a blank one, and passes where the level has a
    /// background.
    fn can_fill(&self, idx: usize, need: usize) -> Result<()> {
        let stored = self.unit_len(idx)?;
        if stored == 0 {
            return self.sparse_fill().map(|_| ());
        }
        if self.most_decoded(stored) < need {
            return Err(Error::InvalidFormat(format!("it stores {stored} bytes, too few to decode to {need}")));
        }
        Ok(())
    }

    /// The most bytes `stored` bytes of this level's compression decode to.
    ///
    /// A bound that no stream passes, for the codecs whose expansion is bounded
    /// by construction. An uncompressed unit is its own size, an LZW code of at
    /// least 9 bits stands for at most 4096 bytes, DEFLATE expands at most 1032
    /// times, and PackBits at most 64 times. Any other compression gets 2^24
    /// times, which no real tile approaches. Nothing stored decodes to nothing.
    fn most_decoded(&self, stored: usize) -> usize {
        let ratio = match self.compression {
            tags::COMP_NONE => 1,
            tags::COMP_LZW => 4096,
            tags::COMP_DEFLATE | tags::COMP_DEFLATE_OLD => 1032,
            tags::COMP_PACKBITS => 64,
            _ => 1 << 24,
        };
        stored.saturating_mul(ratio)
    }

    fn decode_compressed(&self, spec: UnitSpec, bytes: &[u8], tw: u32, th: u32) -> Result<Array> {
        let len = self.raw_tile_len_spec(spec.spp, tw, th);
        match self.compression {
            tags::COMP_NONE => self.finish_raw(spec, bytes.to_vec(), tw, th),
            tags::COMP_JPEG => self.finish_jpeg(spec, bytes, tw, th),
            tags::COMP_LZW => {
                let raw = petunia_codec::lzw::decode_tiff_sized(bytes, len)?;
                self.finish_raw(spec, raw, tw, th)
            }
            tags::COMP_DEFLATE | tags::COMP_DEFLATE_OLD => {
                // Most producers wrap Deflate in a zlib header; a few emit a
                // raw stream, so fall back before failing.
                let raw = petunia_codec::deflate::inflate_zlib_sized(bytes, len)
                    .or_else(|_| petunia_codec::deflate::inflate_raw_sized(bytes, len))?;
                self.finish_raw(spec, raw, tw, th)
            }
            tags::COMP_PACKBITS => {
                let raw = petunia_codec::packbits::decode(bytes, len)?;
                self.finish_raw(spec, raw, tw, th)
            }
            tags::COMP_WEBP => self.finish_webp(spec, bytes, tw, th),
            tags::COMP_JPEG_2000 | tags::COMP_JPEG_2000_RGB | tags::COMP_JPEG_2000_STANDARD => {
                self.finish_jpeg2000(spec, bytes, tw, th)
            }
            c => Err(Error::UnsupportedFormat(format!(
                "compression code {c} not supported"
            ))),
        }
    }

    /// [`InnerLevel::decode_compressed`] into `out`, which holds exactly the
    /// decoded `tw x th` unit.
    ///
    /// Uncompressed, Deflate (zlib or raw), PackBits, and LZW units decode
    /// without per-tile output allocations. Any other unit, or a stream that
    /// does not fill `out` exactly, falls back to [`Self::decode_compressed`]
    /// so malformed streams keep their usual error.
    fn decode_compressed_into(
        &self,
        spec: UnitSpec,
        bytes: &[u8],
        tw: u32,
        th: u32,
        out: &mut [u8],
    ) -> Result<()> {
        let len = self.raw_tile_len_spec(spec.spp, tw, th);
        let direct = out.len() == len
            && match self.compression {
                tags::COMP_NONE if bytes.len() >= len => {
                    out.copy_from_slice(&bytes[..len]);
                    true
                }
                tags::COMP_DEFLATE | tags::COMP_DEFLATE_OLD => {
                    petunia_codec::deflate::inflate_zlib_into(bytes, out)
                        .or_else(|_| petunia_codec::deflate::inflate_raw_into(bytes, out))
                        .is_ok_and(|n| n == len)
                }
                tags::COMP_PACKBITS => petunia_codec::packbits::decode_into(bytes, out).is_ok(),
                tags::COMP_LZW => petunia_codec::lzw::decode_tiff_into(bytes, out).is_ok_and(|n| n == len),
                _ => false,
            };
        if direct {
            return self.fix_up(spec, out, tw, th);
        }
        petunia_core::backend::fill_from(out, self.decode_compressed(spec, bytes, tw, th)?.as_slice())
    }

    /// Whether [`InnerLevel::decode_compressed_into`] decodes this level's
    /// units in place rather than allocating a fresh buffer per unit.
    fn decodes_in_place(&self) -> bool {
        matches!(
            self.compression,
            tags::COMP_NONE
                | tags::COMP_DEFLATE
                | tags::COMP_DEFLATE_OLD
                | tags::COMP_LZW
                | tags::COMP_PACKBITS
        )
    }

    /// The decoded byte length of a `tw x th` tile or strip.
    fn raw_tile_len(&self, tw: u32, th: u32) -> usize {
        self.raw_tile_len_spec(self.samples_per_pixel, tw, th)
    }

    /// Saturates where the product passes `usize`, which only the dimensions
    /// of a damaged file reach. Every use compares it with what a unit decoded
    /// to, or sizes a decoder's output by it, and a decoder sets aside no more
    /// than its input can fill, so a saturated length fails as a short unit.
    fn raw_tile_len_spec(&self, spp: u8, tw: u32, th: u32) -> usize {
        (tw as usize)
            .saturating_mul(th as usize)
            .saturating_mul(self.info.sample_type.bytes())
            .saturating_mul(spp as usize)
    }

    /// Byte-stream tile finish, running predictor, endian swab, then invert.
    fn finish_raw(&self, spec: UnitSpec, mut raw: Vec<u8>, tw: u32, th: u32) -> Result<Array> {
        let expected = self.raw_tile_len_spec(spec.spp, tw, th);
        if raw.len() < expected {
            return Err(short_unit(raw.len(), expected));
        }
        raw.truncate(expected);
        self.fix_up(spec, &mut raw, tw, th)?;
        Array::from_raw(
            raw,
            [1, 1, th, tw, spec.spp as u32],
            ChannelStorage::Interleaved,
            self.info.sample_type,
        )
    }

    /// The fix-up chain after decompression, in place on a decoded `tw x th`
    /// unit. It undoes the predictor, swabs, then inverts.
    fn fix_up(&self, spec: UnitSpec, raw: &mut [u8], tw: u32, th: u32) -> Result<()> {
        let spp = spec.spp;
        match self.predictor {
            Predictor::Horizontal => {
                // The undo writes host byte order, so there is no swab.
                predictor::undo_horizontal_to_host(raw, tw, th, spp, self.info.sample_type, self.byte_order())?;
            }
            Predictor::FloatingPoint => {
                predictor::undo_float(raw, tw, th, spp, self.info.sample_type.bytes())?;
                // Float predictor already emits host byte order - do NOT swab.
            }
            Predictor::None => {
                self.swab_to_host(raw);
            }
        }

        if spec.invert {
            photometric::invert_miniswhite(raw, self.info.sample_type);
        }
        Ok(())
    }

    fn swab_to_host(&self, raw: &mut [u8]) {
        if self.big_endian != cfg!(target_endian = "big") {
            match self.info.sample_type.bytes() {
                2 => {
                    for chunk in raw.as_chunks_mut::<2>().0 {
                        chunk.swap(0, 1);
                    }
                }
                4 => {
                    for chunk in raw.as_chunks_mut::<4>().0 {
                        chunk.swap(0, 3);
                        chunk.swap(1, 2);
                    }
                }
                8 => {
                    for chunk in raw.as_chunks_mut::<8>().0 {
                        chunk.swap(0, 7);
                        chunk.swap(1, 6);
                        chunk.swap(2, 5);
                        chunk.swap(3, 4);
                    }
                }
                _ => {}
            }
        }
    }

    fn finish_webp(&self, spec: UnitSpec, bytes: &[u8], tw: u32, th: u32) -> Result<Array> {
        // A tile of another size than the IFD's is refused before a buffer is
        // made for it: a damaged header may claim an image of gigabytes.
        let (w, h) = petunia_codec::webp::size(bytes)?;
        if (w, h) != (tw, th) {
            return Err(Error::InvalidFormat(format!("webp tile {w}x{h} doesn't match declared {tw}x{th}")));
        }
        // An all-opaque tile of an RGBA image carries no alpha flag, so a
        // four-sample level decodes every tile as RGBA.
        let img = if spec.spp == 4 {
            petunia_codec::webp::decode_rgba(bytes)?
        } else {
            petunia_codec::webp::decode(bytes)?
        };
        if img.sample_type() != SampleType::U8 {
            return Err(Error::UnsupportedFormat("WebP tile is not 8-bit".into()));
        }
        if img.channels() != spec.spp as u32 {
            return Err(Error::InvalidFormat(format!(
                "webp tile has {} channels, IFD declares {}",
                img.channels(),
                spec.spp
            )));
        }
        Ok(img)
    }

    /// Whether [`stitch`] decodes this level's tiles, every sample of them,
    /// straight into the read's rows, decoding only the part of each tile a
    /// job takes, rather than decoding the tile whole and copying the part.
    pub fn decodes_jpeg_into(&self) -> bool {
        self.jpeg_into(self.samples_per_pixel as usize)
    }

    /// Whether a tile of this level decodes straight into canvas rows of
    /// `bpp` bytes per pixel. That takes chunky 8-bit JPEG of one or three
    /// samples, which the decoder makes as luma or RGB.
    fn jpeg_into(&self, bpp: usize) -> bool {
        self.compression == tags::COMP_JPEG
            && self.palette.is_none()
            && !self.planar_separate()
            && self.info.sample_type == SampleType::U8
            && matches!(self.samples_per_pixel, 1 | 3)
            && bpp == self.samples_per_pixel as usize
    }

    /// Decode `src` of the JPEG tile at `(col, row)` straight into `dst`, as
    /// [`InnerLevel::decode_tile`] and a paste would, for a level that
    /// [`InnerLevel::jpeg_into`] accepts.
    fn fill_jpeg_tile(&self, col: u32, row: u32, src: LevelRect, dst: &mut DstRows) -> Result<()> {
        let (cols, _, tw, th) = self.unit_size(col, row)?;
        let idx = unit_index(col, row, cols);
        if self.unit_len(idx)? == 0 {
            return self.fill_blank_rows((tw, th), src, dst);
        }
        let (w, h) = self.with_unit(idx, |bytes| self.jpeg(self.samples_per_pixel, bytes, tw, th).decode_rect(src, dst))?;
        self.check_jpeg_size((w, h), (tw, th))?;
        if (w, h) != (tw, th) {
            // The frame leaves the rows and columns past it as they were, and
            // a caller's buffer may hold anything.
            let held = w.saturating_sub(src.x0) as usize * self.samples_per_pixel as usize;
            for (y, row) in (src.y0..).zip(dst.rows_mut()) {
                let held = if y < h { held.min(row.len()) } else { 0 };
                row[held..].fill(0);
            }
        }
        Ok(())
    }

    /// Fill `src` of the `tw x th` unit that stores nothing with the background,
    /// into `dst`.
    fn fill_blank_rows(&self, (tw, th): (u32, u32), src: LevelRect, dst: &mut DstRows) -> Result<()> {
        let fill = self.sparse_fill()?;
        let bpp = self.samples_per_pixel as usize * self.info.sample_type.bytes();
        let w = src.x1.min(tw).saturating_sub(src.x0) as usize * bpp;
        let h = src.y1.min(th).saturating_sub(src.y0) as usize;
        for row in dst.rows_mut().take(h) {
            let n = w.min(row.len());
            row[..n].fill(fill);
        }
        Ok(())
    }

    /// Whether the stored bytes of a unit are its pixels, of `bpp` bytes each,
    /// so that a read copies the part it takes from where the source keeps
    /// them.
    fn holds_pixels(&self, bpp: usize) -> bool {
        self.compression == tags::COMP_NONE
            && self.predictor == Predictor::None
            && !self.invert
            && self.palette.is_none()
            && !self.planar_separate()
            && (self.info.sample_type.bytes() == 1 || self.big_endian == cfg!(target_endian = "big"))
            && self.raw_tile_len(1, 1) == bpp
    }

    /// Copy `src` of the unit at `(col, row)` into `dst`, as
    /// [`InnerLevel::decode_tile`] and a paste would, for a level that
    /// [`InnerLevel::holds_pixels`].
    fn copy_unit(&self, col: u32, row: u32, src: LevelRect, dst: &mut DstRows) -> Result<()> {
        let (cols, _, tw, th) = self.unit_size(col, row)?;
        let idx = unit_index(col, row, cols);
        let (len, stored) = (self.raw_tile_len(tw, th), self.unit_len(idx)?);
        if stored == 0 {
            return self.fill_blank_rows((tw, th), src, dst);
        }
        if stored < len {
            return Err(short_unit(stored, len));
        }
        petunia_core::source::with_range(&*self.source, self.unit_offset(idx)?, len, |bytes| {
            let bpp = self.raw_tile_len(1, 1);
            let src = LevelRect::new(src.x0, src.y0, src.x1.min(tw), src.y1.min(th));
            copy_rect(bytes, tw as usize * bpp, src, bpp, dst);
            Ok(())
        })
    }

    /// The decode of a `tw x th` JPEG tile to the `spp` samples the IFD
    /// declares, three as RGB and one as luma. A frame larger than the tile is
    /// refused before it decodes.
    fn jpeg<'a>(&'a self, spp: u8, bytes: &'a [u8], tw: u32, th: u32) -> Jpeg<'a> {
        let channels = match spp {
            3 if self.jpeg_unconverted => Channels::RgbNoConvert,
            3 => Channels::Rgb,
            _ => Channels::Luma,
        };
        Jpeg::new(bytes, channels, tw.max(th) as usize).tables(&self.jpeg_prefix)
    }

    /// An error for a JPEG tile that is not its cell's size, unless the level
    /// takes any ([`InnerLevel::set_jpeg_any_size`]).
    fn check_jpeg_size(&self, (w, h): (u32, u32), (tw, th): (u32, u32)) -> Result<()> {
        if (w, h) == (tw, th) || self.jpeg_any_size {
            return Ok(());
        }
        Err(Error::InvalidFormat(format!("jpeg tile {w}x{h} doesn't match declared {tw}x{th}")))
    }

    fn finish_jpeg(&self, spec: UnitSpec, bytes: &[u8], tw: u32, th: u32) -> Result<Array> {
        // The decoder makes one or three 8-bit samples a pixel. A level that
        // declares another shape would have its tiles pasted by that shape,
        // over the end of what was decoded.
        if !matches!(spec.spp, 1 | 3) || self.info.sample_type != SampleType::U8 {
            return Err(Error::UnsupportedFormat(format!(
                "JPEG tiles of {} samples of {:?}: one or three 8-bit samples are read",
                spec.spp, self.info.sample_type
            )));
        }
        let img = self.jpeg(spec.spp, bytes, tw, th).decode()?;
        let size = (img.width(), img.height());
        self.check_jpeg_size(size, (tw, th))?;
        if size == (tw, th) {
            return Ok(img);
        }
        let mut cell = vec![0; unit_bytes(tw, th, spec.spp as usize, 1)?];
        let bytes = |w: u32| w as usize * spec.spp as usize;
        for (to, from) in cell.chunks_exact_mut(bytes(tw)).zip(img.as_slice().chunks_exact(bytes(size.0))) {
            let n = to.len().min(from.len());
            to[..n].copy_from_slice(&from[..n]);
        }
        Array::from_raw(cell, [1, 1, th, tw, spec.spp as u32], ChannelStorage::Interleaved, SampleType::U8)
    }

    /// A JPEG 2000 tile, as the components its codestream holds, with no
    /// inverse colour transform applied on top of the decoder's unless the
    /// level asks for one ([`InnerLevel::set_jpeg2000_ycc`]). Samples wider
    /// than 8 bits decode to 16.
    fn finish_jpeg2000(&self, spec: UnitSpec, bytes: &[u8], tw: u32, th: u32) -> Result<Array> {
        let wide = self.bits_per_sample > 8;
        let tile = if self.jpeg2000_ycc && !wide {
            petunia_codec::jpeg2000::decode_tile_ycc(bytes, tw, th)?
        } else {
            petunia_codec::jpeg2000::decode_tile(bytes, wide, tw, th)?
        };
        Array::from_raw(tile.data, [1, 1, th, tw, spec.spp as u32], ChannelStorage::Interleaved, self.info.sample_type)
    }
}

/// One stored unit a region read decodes, which is the tile or strip at
/// `(col, row)` of a level, some of its sample planes when the level is
/// planar-separate, or the same tile of several levels stacked as channels.
#[derive(Clone, Copy)]
pub struct Unit<'a> {
    col: u32,
    row: u32,
    what: What<'a>,
}

/// What a [`Unit`] decodes at its grid position.
#[derive(Clone, Copy)]
enum What<'a> {
    /// Every sample of a chunky tile.
    Tile(&'a InnerLevel),
    /// One sample plane of a planar-separate tile.
    Plane(&'a InnerLevel, u32),
    /// Sample planes `c0..c1` of a planar-separate tile, as one planar tile.
    Planes(&'a InnerLevel, u32, u32),
    /// One plane from each of several levels, as one planar tile.
    Stack(&'a [TilePlane<'a>]),
}

impl<'a> Unit<'a> {
    /// Every sample of the chunky tile at `(col, row)` of `level`, for a
    /// reader that plans its own jobs over a level's tiles and runs them
    /// through [`stitch`].
    pub fn tile(level: &'a InnerLevel, col: u32, row: u32) -> Self {
        Unit { col, row, what: What::Tile(level) }
    }
}

impl Unit<'_> {
    fn decode(&self) -> Result<Array> {
        let (col, row) = (self.col, self.row);
        match self.what {
            What::Tile(level) => level.decode_tile(col, row),
            What::Plane(level, sample) => level.decode_tile_plane(col, row, sample),
            What::Planes(level, c0, c1) => level.decode_tile_planes(col, row, (c0, c1)),
            What::Stack(planes) => {
                let first = planes[0].level;
                let (_, _, tw, th) = first.unit_size(col, row)?;
                // Each plane is checked before the stack is made for them all,
                // as the planes of one page are.
                let need = unit_bytes(tw, th, 1, first.info.sample_type.bytes())?;
                for (c, plane) in (0u32..).zip(planes) {
                    let idx = match plane.sample {
                        Some(sample) => plane.level.plane_unit(col, row, sample)?.0,
                        None => {
                            let (cols, ..) = plane.level.unit_size(col, row)?;
                            unit_index(col, row, cols)
                        }
                    };
                    plane.level.can_fill(idx, need).map_err(|e| within_plane(e, c, col, row))?;
                }
                stack_tile(tw, th, first.info.sample_type, planes.len() as u32, |k, out| {
                    let plane = planes[k as usize];
                    match plane.sample {
                        Some(sample) => plane.level.decode_tile_plane_into(col, row, sample, out),
                        None => plane.level.decode_tile_into(col, row, out),
                    }
                })
            }
        }
    }
}

/// One channel of a stacked read, which is a single-sample level or one
/// sample of a planar-separate level.
#[derive(Clone, Copy)]
pub struct TilePlane<'a> {
    level: &'a InnerLevel,
    sample: Option<u32>,
}

impl<'a> TilePlane<'a> {
    /// Sample `sample` of `level`, or its only sample when `None`.
    pub fn new(level: &'a InnerLevel, sample: Option<u32>) -> Self {
        TilePlane { level, sample }
    }

    /// Whether the plane is one channel wide.
    fn single(&self) -> bool {
        match self.sample {
            Some(sample) => self.level.planar_separate() && sample < self.level.samples_per_pixel as u32,
            None => self.level.samples_per_pixel == 1,
        }
    }

    /// Whether the plane's tiles are JPEG frames that [`stitch`] decodes no
    /// more of than a read takes.
    fn decodes_parts(&self) -> bool {
        self.sample.is_none() && self.level.jpeg_into(1)
    }
}

/// The jobs that read `rect` of `planes`, one channel each, into an
/// interleaved canvas whose pixels hold every plane's sample side by side.
///
/// Each job is one tile of every plane, so the planes decode together on
/// the job's share of the budget and interleave as they paste, and no pass
/// over the whole region converts the layout afterwards. `None` when the
/// planes do not share one grid and sample type, or one is not one channel.
///
/// # Errors
///
/// [`Error::OutOfBounds`] when `rect` leaves the levels.
pub fn stack_jobs<'a>(planes: &'a [TilePlane<'a>], rect: LevelRect) -> Result<Option<Vec<Job<Unit<'a>>>>> {
    let Some(first) = planes.first() else {
        return Ok(Some(Vec::new()));
    };
    let base = first.level;
    let shared = planes.iter().all(|p| {
        let level = p.level;
        p.single()
            && level.tiled() == base.tiled()
            && level.cell() == base.cell()
            && (level.info.width, level.info.height) == (base.info.width, base.info.height)
            && level.info.sample_type == base.info.sample_type
    });
    if !shared {
        return Ok(None);
    }
    base.info.check_region((rect.y0, rect.y1), (rect.x0, rect.x1))?;
    Ok(Some(grid_jobs(base.cell(), rect, 0, &[What::Stack(planes)])))
}

/// One job per grid cell of pitch `(tw, th)` under `rect` and per entry of
/// `whats`, where entry `k` fills the canvas rows from
/// `top + k * rect.height()`.
fn grid_jobs<'a>((tw, th): (u32, u32), rect: LevelRect, top: u32, whats: &[What<'a>]) -> Vec<Job<Unit<'a>>> {
    let mut jobs = Vec::new();
    for cell in schedule::grid_jobs(rect, (tw, th)) {
        let (col, row) = cell.unit;
        for (k, &what) in (0u32..).zip(whats) {
            jobs.push(cell.map(|_| Unit { col, row, what }).lowered(top + k * rect.height()));
        }
    }
    jobs
}

/// The most bytes one tile or strip may decode to, 4 GiB.
///
/// A classic TIFF cannot store a larger uncompressed strip, and no scanner's
/// tiles come near it. The dimensions a unit is sized by come from the file's
/// header, so without a ceiling a damaged file of a few hundred bytes could
/// ask for terabytes before any of its data is read.
const MAX_UNIT_BYTES: u64 = 1 << 32;

/// The bytes a `tw x th` unit of `n` samples, each `bytes` wide, decodes to,
/// for a buffer sized from the header alone.
///
/// An error past [`MAX_UNIT_BYTES`], or where the product cannot be counted,
/// rather than a wrapped length, an allocation the system refuses, or a
/// panic.
fn unit_bytes(tw: u32, th: u32, n: usize, bytes: usize) -> Result<usize> {
    (tw as usize)
        .checked_mul(th as usize)
        .and_then(|p| p.checked_mul(n))
        .and_then(|p| p.checked_mul(bytes))
        .filter(|&b| b as u64 <= MAX_UNIT_BYTES)
        .ok_or_else(|| {
            Error::InvalidFormat(format!(
                "a {tw} x {th} unit of {n} samples is larger than the {MAX_UNIT_BYTES} bytes petunia decodes at once"
            ))
        })
}

/// `e`, an error of plane `c` of the tile at `(col, row)`, saying so.
fn within_plane(e: Error, c: u32, col: u32, row: u32) -> Error {
    match e {
        Error::InvalidFormat(why) => Error::InvalidFormat(format!("plane {c} of tile ({col}, {row}): {why}")),
        e => e,
    }
}

/// The place in a level's tables of the unit at `(col, row)` of a grid `cols`
/// units across. A place too far to count is one past every table.
fn unit_index(col: u32, row: u32, cols: u32) -> usize {
    plane_index(0, 0, col, row, cols)
}

/// [`unit_index`] in sample plane `plane` of a planar-separate level whose
/// planes hold `per_plane` units each.
fn plane_index(plane: u32, per_plane: u64, col: u32, row: u32, cols: u32) -> usize {
    // The place within a plane is under 2^64, as its three terms are 32 bits.
    let within = u64::from(row) * u64::from(cols) + u64::from(col);
    let place = u64::from(plane).checked_mul(per_plane).and_then(|before| before.checked_add(within));
    place.and_then(|place| usize::try_from(place).ok()).unwrap_or(usize::MAX)
}

/// The bytes a read of `w x h` pixels of `n` samples, each `bytes` wide, takes.
///
/// An error where the product is more than a buffer holds, which the whole of
/// a level whose header claims any size reaches, rather than a wrapped length.
pub(crate) fn region_bytes(w: u32, h: u32, n: u32, bytes: usize) -> Result<usize> {
    (w as usize)
        .checked_mul(h as usize)
        .and_then(|p| p.checked_mul(n as usize))
        .and_then(|p| p.checked_mul(bytes))
        .filter(|&b| isize::try_from(b).is_ok())
        .ok_or_else(|| Error::InvalidOperation {
            operation: "read",
            reason: format!("a region of {w} x {h} pixels of {n} samples is more bytes than a buffer holds"),
        })
}

/// The error of a unit of `len` bytes that takes `expected`.
fn short_unit(len: usize, expected: usize) -> Error {
    Error::InvalidFormat(format!("decoded tile has {len} bytes, expected at least {expected}"))
}

/// `n` single-channel planes of one `tw x th` tile as one planar tile. The
/// planes decode concurrently on the calling thread's budget, each straight
/// into its slot, and `fill(k, slot)` decodes plane `k`.
fn stack_tile(tw: u32, th: u32, st: SampleType, n: u32, fill: impl Fn(u32, &mut [u8]) -> Result<()> + Sync) -> Result<Array> {
    let mut out = vec![0u8; unit_bytes(tw, th, n as usize, st.bytes())?];
    fill_planes(&mut out, tw, th, st.bytes(), n, fill)?;
    Array::from_raw(out, [1, 1, th, tw, n], ChannelStorage::Planar, st)
}

/// Fill `out` with `n` planes of `tw x th` samples, `bytes` wide, one plane
/// after another, as [`stack_tile`] does.
fn fill_planes(
    out: &mut [u8],
    tw: u32,
    th: u32,
    bytes: usize,
    n: u32,
    fill: impl Fn(u32, &mut [u8]) -> Result<()> + Sync,
) -> Result<()> {
    // A canvas row per plane, so that each job's destination is one whole slot.
    let width = tw.checked_mul(th).ok_or_else(|| Error::InvalidOperation {
        operation: "read",
        reason: format!("a {tw} x {th} tile overflows u32"),
    })?;
    let jobs: Vec<Job<u32>> = (0..n)
        .map(|k| Job { unit: k, src: LevelRect::new(0, 0, width, 1), dst: LevelRect::new(0, k, width, k + 1) })
        .collect();
    schedule::run_into(Canvas::new(out, width, n, bytes)?, &jobs, |job, dst| fill(job.unit, &mut *dst.as_mut_slices()[0]))
}

/// Decode `jobs` and paste each into `canvas`, whose pixels are `bpp` bytes.
///
/// The jobs may come from several levels, such as one per channel, as long as
/// their pixels are `bpp` bytes once pasted. A unit of several planes pastes
/// interleaved. Their cells never overlap, so they decode concurrently and
/// paste as they finish.
pub fn stitch(canvas: Canvas, jobs: &[Job<Unit<'_>>], bpp: usize) -> Result<()> {
    schedule::run_into(canvas, jobs, |job, dst| {
        let Unit { col, row, what } = job.unit;
        match what {
            What::Tile(level) if level.jpeg_into(bpp) => return level.fill_jpeg_tile(col, row, job.src, dst),
            What::Tile(level) if level.holds_pixels(bpp) => return level.copy_unit(col, row, job.src, dst),
            What::Tile(level) if level.decodes_in_place() && !level.planar_separate() && level.raw_tile_len(1, 1) == bpp => {
                let (_, _, tw, th) = level.unit_size(col, row)?;
                if let Some(pasted) = paste_scratch(tw, th, bpp, job.src, dst, |out| level.decode_tile_into(col, row, out)) {
                    return pasted;
                }
            }
            What::Planes(level, c0, c1) if level.info.sample_type.bytes() * (c1 - c0) as usize == bpp => {
                let (_, _, tw, th) = level.unit_size(col, row)?;
                let (n, bytes) = (c1 - c0, level.info.sample_type.bytes());
                let len = (tw as usize).saturating_mul(th as usize).saturating_mul(bpp);
                if len <= SCRATCH_MAX {
                    return UNIT_SCRATCH.with(|cell| {
                        let mut buf = cell.borrow_mut();
                        if buf.len() < len {
                            buf.resize(len, 0);
                        }
                        let planes = &mut buf[..len];
                        fill_planes(planes, tw, th, bytes, n, |k, out| level.decode_tile_plane_into(col, row, c0 + k, out))?;
                        let src = LevelRect::new(job.src.x0, job.src.y0, job.src.x1.min(tw), job.src.y1.min(th));
                        interleave_planes(planes, (tw as usize, th as usize, n as usize), bytes, src, dst);
                        Ok(())
                    });
                }
            }
            What::Plane(level, sample) if level.decodes_in_place() && level.info.sample_type.bytes() == bpp => {
                let (_, tw, th) = level.plane_unit(col, row, sample)?;
                if let Some(pasted) =
                    paste_scratch(tw, th, bpp, job.src, dst, |out| level.decode_tile_plane_into(col, row, sample, out))
                {
                    return pasted;
                }
            }
            What::Stack(planes) if planes.len() == bpp && planes.iter().all(TilePlane::decodes_parts) => {
                let (_, _, tw, th) = planes[0].level.unit_size(col, row)?;
                let part = LevelRect::new(job.src.x0, job.src.y0, job.src.x1.min(tw), job.src.y1.min(th));
                let (w, h) = (part.width(), part.height());
                let jobs: Vec<Job<&TilePlane>> = (0u32..)
                    .zip(planes)
                    .map(|(k, plane)| Job { unit: plane, src: part, dst: LevelRect::new(0, k * h, w, (k + 1) * h) })
                    .collect();
                let size = (w as usize, h as usize, planes.len());
                let stacked = unit_scratch(size.0 * size.1 * size.2, |stack| {
                    schedule::run_into(Canvas::new(stack, w, jobs.len() as u32 * h, 1)?, &jobs, |job, dst| {
                        job.unit.level.fill_jpeg_tile(col, row, job.src, dst)
                    })?;
                    interleave_planes(stack, size, 1, LevelRect::new(0, 0, w, h), dst);
                    Ok(())
                });
                if let Some(pasted) = stacked {
                    return pasted;
                }
            }
            What::Stack(planes)
                if !planes.is_empty()
                    && planes[0].level.info.sample_type.bytes() * planes.len() == bpp =>
            {
                let first = planes[0].level;
                let (_, _, tw, th) = first.unit_size(col, row)?;
                let (n, bytes) = (planes.len() as u32, first.info.sample_type.bytes());
                let len = (tw as usize).saturating_mul(th as usize).saturating_mul(bpp);
                if len <= SCRATCH_MAX {
                    return UNIT_SCRATCH.with(|cell| {
                        let mut buf = cell.borrow_mut();
                        if buf.len() < len {
                            buf.resize(len, 0);
                        }
                        let stack = &mut buf[..len];
                        fill_planes(stack, tw, th, bytes, n, |k, out| {
                            let plane = planes[k as usize];
                            match plane.sample {
                                Some(sample) => plane.level.decode_tile_plane_into(col, row, sample, out),
                                None => plane.level.decode_tile_into(col, row, out),
                            }
                        })?;
                        let src = LevelRect::new(job.src.x0, job.src.y0, job.src.x1.min(tw), job.src.y1.min(th));
                        interleave_planes(stack, (tw as usize, th as usize, n as usize), bytes, src, dst);
                        Ok(())
                    });
                }
            }
            _ => {}
        }
        paste(&job.unit.decode()?, job.src, bpp, dst);
        Ok(())
    })
}

/// Decode a `tw x th` unit of `bpp`-byte pixels with `fill` into the thread's
/// scratch buffer and copy `src` of it into `dst`, or `None` when the unit is
/// too large for the scratch buffer.
fn paste_scratch(
    tw: u32,
    th: u32,
    bpp: usize,
    src: LevelRect,
    dst: &mut DstRows,
    fill: impl FnOnce(&mut [u8]) -> Result<()>,
) -> Option<Result<()>> {
    unit_scratch(unit_bytes(tw, th, 1, bpp).ok()?, |unit| {
        fill(unit)?;
        let src = LevelRect::new(src.x0, src.y0, src.x1.min(tw), src.y1.min(th));
        copy_rect(unit, tw as usize * bpp, src, bpp, dst);
        Ok(())
    })
}

/// Call `f` with `len` bytes of the thread's scratch buffer, which hold what
/// its last use left, or give `None` when they are more than it keeps.
fn unit_scratch(len: usize, f: impl FnOnce(&mut [u8]) -> Result<()>) -> Option<Result<()>> {
    if len > SCRATCH_MAX {
        return None;
    }
    Some(UNIT_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < len {
            buf.resize(len, 0);
        }
        f(&mut buf[..len])
    }))
}

/// Copy `src` of a decoded tile into `dst`. A tile that decodes smaller than
/// its cell, such as the last strip, fills only the pixels it has.
fn paste(tile: &Array, src: LevelRect, bpp: usize, dst: &mut DstRows) {
    let src = LevelRect::new(src.x0, src.y0, src.x1.min(tile.width()), src.y1.min(tile.height()));
    if tile.layout() == ChannelStorage::Planar && tile.channels() > 1 {
        interleave(tile, src, dst);
    } else {
        copy_rect(tile.as_slice(), tile.width() as usize * bpp, src, bpp, dst);
    }
}

/// Copy `src` of the planar `tile` into `dst`, with each pixel's samples side
/// by side.
fn interleave(tile: &Array, src: LevelRect, dst: &mut DstRows) {
    let size = (tile.width() as usize, tile.height() as usize, tile.channels() as usize);
    interleave_planes(tile.as_slice(), size, tile.sample_type().bytes(), src, dst);
}

/// Copy `src` of a planar tile of `n` planes of `tw x th` samples, `bytes`
/// wide, one plane after another in `planes`, into `dst` with each pixel's
/// samples side by side.
fn interleave_planes(planes: &[u8], size: (usize, usize, usize), bytes: usize, src: LevelRect, dst: &mut DstRows) {
    match bytes {
        1 => interleave_as::<1>(planes, size, src, dst),
        2 => interleave_as::<2>(planes, size, src, dst),
        4 => interleave_as::<4>(planes, size, src, dst),
        8 => interleave_as::<8>(planes, size, src, dst),
        other => unreachable!("sample width {other} bytes"),
    }
}

/// [`interleave_planes`] for samples of `B` bytes, moved as whole samples.
fn interleave_as<const B: usize>(planes: &[u8], (tw, th, n): (usize, usize, usize), src: LevelRect, dst: &mut DstRows) {
    let (samples, _) = planes.as_chunks::<B>();
    let (x0, w) = (src.x0 as usize, src.width() as usize);
    for (i, row) in dst.rows_mut().take(src.height() as usize).enumerate() {
        let (pixels, _) = row.as_chunks_mut::<B>();
        let y = src.y0 as usize + i;
        let plane_row = |k: usize| &samples[(k * th + y) * tw + x0..][..w];
        match n {
            2 => merge_row::<B, 2>(pixels, std::array::from_fn(plane_row)),
            3 => merge_row::<B, 3>(pixels, std::array::from_fn(plane_row)),
            4 => merge_row::<B, 4>(pixels, std::array::from_fn(plane_row)),
            8 => merge_row::<B, 8>(pixels, std::array::from_fn(plane_row)),
            _ => {
                for k in 0..n {
                    for (d, s) in pixels.iter_mut().skip(k).step_by(n).zip(plane_row(k)) {
                        *d = *s;
                    }
                }
            }
        }
    }
}

/// Fill `pixels`, `N` samples of `B` bytes each, from `N` rows of one sample
/// per pixel, a whole pixel at a time.
#[inline(always)]
fn merge_row<const B: usize, const N: usize>(pixels: &mut [[u8; B]], rows: [&[[u8; B]]; N]) {
    let (pixels, _) = pixels.as_chunks_mut::<N>();
    let w = pixels.len().min(rows[0].len());
    let rows = rows.map(|r| &r[..w]);
    for (i, px) in pixels[..w].iter_mut().enumerate() {
        // One store a sample: an array built first and moved whole does not
        // vectorize.
        for k in 0..N {
            px[k] = rows[k][i];
        }
    }
}

/// What the tags of a page say of its pixels, before the tables of its tiles
/// are looked at.
struct Page {
    width: u32,
    height: u32,
    compression: u16,
    samples: u8,
    bits: u8,
    photometric: u16,
    planar_config: u16,
    predictor: Predictor,
    sample_type: SampleType,
    photo: petunia_core::Photometric,
    invert: bool,
    channel_storage: ChannelStorage,
    axes: Axes,
}

impl Page {
    fn read(reader: &TiffReader, ifd: &Ifd) -> Result<Page> {
        let width = reader.entry_scalar_u32(require(ifd, tags::IMAGE_WIDTH)?)?;
        let height = reader.entry_scalar_u32(require(ifd, tags::IMAGE_LENGTH)?)?;
        // A page of no width or height has no pixels, and a pyramid scales
        // its levels by their widths.
        if width == 0 || height == 0 {
            return Err(Error::InvalidFormat(format!("tiff: an image of {width}x{height}")));
        }
        let compression = optional_u16(reader, ifd, tags::COMPRESSION, 1)?;
        let samples = optional_scalar(reader, ifd, tags::SAMPLES_PER_PIXEL, 1)?;
        let samples = u8::try_from(samples)
            .map_err(|_| Error::UnsupportedFormat(format!("TIFF SamplesPerPixel = {samples}, and at most 255 are read")))?;
        // One width and one format for every sample. The whole tile is keyed
        // on one dtype, so mixed widths such as 8, 8 and 16 would mis-stride.
        let bits = uniform(reader, ifd, tags::BITS_PER_SAMPLE, 8)?;
        let bits = u8::try_from(bits).map_err(|_| Error::UnsupportedFormat(format!("TIFF BitsPerSample = {bits} not supported")))?;
        let sample_format = uniform(reader, ifd, tags::SAMPLE_FORMAT, 1)?;
        let sample_format = narrow(tags::SAMPLE_FORMAT, sample_format)?;
        let photometric_default = if samples >= 3 {
            tags::PHOTO_RGB
        } else {
            tags::PHOTO_MINISBLACK
        };
        let photometric = optional_u16(reader, ifd, tags::PHOTOMETRIC, photometric_default)?;
        let planar_config = optional_u16(reader, ifd, tags::PLANAR_CONFIG, 1)?;
        let predictor = Predictor::from_tag(optional_scalar(
            reader,
            ifd,
            tags::PREDICTOR,
            tags::PRED_NONE,
        )?)?;

        let (sample_type, channels) = layout::sample_layout(sample_format, bits, samples)?;
        let rgb_codec = matches!(
            compression,
            tags::COMP_JPEG | tags::COMP_WEBP | tags::COMP_JPEG_2000 | tags::COMP_JPEG_2000_RGB | tags::COMP_JPEG_2000_STANDARD
        );
        let (photo, invert) = layout::derive_photometric(photometric, channels, rgb_codec);
        // A level stores its channels apart when each sample is its own plane
        // (`PlanarConfiguration` 2), and that is the layout it serves without
        // a transpose. Planar colour is the exception: an RGB or YCbCr image
        // is read as pixels, as every other colour image is.
        let colour = matches!(photometric, tags::PHOTO_RGB | tags::PHOTO_YCBCR);
        let channel_storage = if planar_config == 2 && samples > 1 && !colour {
            ChannelStorage::Planar
        } else {
            ChannelStorage::Interleaved
        };
        let axes = Axes {
            z: AxisExtent::ABSENT,
            c: petunia_core::AxisExtent::of(channels),
            t: AxisExtent::ABSENT,
            dimension_order: DimensionOrder::default(),
        };
        Ok(Page { width, height, compression, samples, bits, photometric, planar_config, predictor, sample_type, photo, invert, channel_storage, axes })
    }
}

/// The size of the tiles of a page of `width x height`, and whether they are
/// tiles or strips. A strip is a tile the page's width across, so a page of
/// strips gives that as its tile size. A page may state more rows per strip
/// than it has, which is how one strip for the whole page is written, and the
/// tile is then as high as the page: a tile size is one a caller can size a
/// buffer by.
fn grid(reader: &TiffReader, ifd: &Ifd, width: u32, height: u32) -> Result<(u32, u32, Stored)> {
    if ifd.get(tags::TILE_WIDTH).is_some() {
        let tw = reader.entry_scalar_u32(require(ifd, tags::TILE_WIDTH)?)?;
        let th = reader.entry_scalar_u32(require(ifd, tags::TILE_LENGTH)?)?;
        Ok((tw, th, Stored::Tiles))
    } else {
        let rows = optional_scalar(reader, ifd, tags::ROWS_PER_STRIP, height)?;
        Ok((width, rows.min(height), Stored::Strips { rows }))
    }
}

fn require(ifd: &Ifd, tag: u16) -> Result<&Entry> {
    ifd.get(tag)
        .ok_or_else(|| Error::MissingField(format!("tiff tag {tag}")))
}

fn optional_scalar(reader: &TiffReader, ifd: &Ifd, tag: u16, default: u32) -> Result<u32> {
    match ifd.get(tag) {
        Some(e) => reader.entry_scalar_u32(e),
        None => Ok(default),
    }
}

/// [`optional_scalar`] for a tag whose values are 16 bits.
fn optional_u16(reader: &TiffReader, ifd: &Ifd, tag: u16, default: u16) -> Result<u16> {
    narrow(tag, optional_scalar(reader, ifd, tag, default.into())?)
}

/// `value` of `tag`, whose values are 16 bits. A larger one is no value of the
/// tag, and is not read as the value its low bits spell.
fn narrow(tag: u16, value: u32) -> Result<u16> {
    u16::try_from(value).map_err(|_| Error::UnsupportedFormat(format!("TIFF tag {tag} = {value} not supported")))
}

/// The value every sample shares in a per-sample tag such as `BitsPerSample`
/// or `SampleFormat`, or `default` for a page without the tag. The tag is read
/// once, which for three samples in a classic TIFF is one read of the file.
fn uniform(reader: &TiffReader, ifd: &Ifd, tag: u16, default: u32) -> Result<u32> {
    let Some(e) = ifd.get(tag) else { return Ok(default) };
    let vals = reader.entry_u32(e)?;
    let first = *vals.first().ok_or_else(|| Error::Parse(format!("tag {tag} has no value")))?;
    if vals.iter().any(|&v| v != first) {
        return Err(Error::UnsupportedFormat(format!(
            "TIFF tag {tag}: heterogeneous per-sample values {vals:?} not supported"
        )));
    }
    Ok(first)
}

#[cfg(test)]
mod tests {
    use super::*;
    use petunia_core::source::MemSource;

    /// The level of a 20 by 16 image of three samples, each a plane of two
    /// 16 by 16 tiles, stored as they are. Every byte of tile `i` is
    /// `10 * (i + 1)`, but for the tiles `left_out`, which store nothing.
    fn planar(left_out: &[usize]) -> InnerLevel {
        let entries: [(u16, u16, Vec<u32>); 10] = [
            (tags::IMAGE_WIDTH, 4, vec![20]),
            (tags::IMAGE_LENGTH, 4, vec![16]),
            (tags::COMPRESSION, 4, vec![1]),
            (tags::PHOTOMETRIC, 4, vec![tags::PHOTO_RGB.into()]),
            (tags::SAMPLES_PER_PIXEL, 4, vec![3]),
            (tags::PLANAR_CONFIG, 4, vec![2]),
            (tags::TILE_WIDTH, 4, vec![16]),
            (tags::TILE_LENGTH, 4, vec![16]),
            (tags::TILE_OFFSETS, 4, (0..6).map(|i| 1000 + 256 * i).collect()),
            (tags::TILE_BYTE_COUNTS, 4, (0..6).map(|i| if left_out.contains(&i) { 0 } else { 256 }).collect()),
        ];
        let mut file = b"II*\0\x08\0\0\0".to_vec();
        file.extend((entries.len() as u16).to_le_bytes());
        let mut lists = Vec::new();
        for (tag, kind, values) in &entries {
            file.extend([tag.to_le_bytes(), kind.to_le_bytes()].concat());
            file.extend((values.len() as u32).to_le_bytes());
            if let [one] = values[..] {
                file.extend(one.to_le_bytes());
            } else {
                file.extend((500 + lists.len() as u32).to_le_bytes());
                lists.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            }
        }
        file.resize(500, 0);
        file.extend(lists);
        file.resize(1000, 0);
        file.extend((0..6u8).flat_map(|i| [10 * (i + 1); 256]));
        let source: Arc<dyn Source> = Arc::new(MemSource::new(file));
        let (reader, ifds) = TiffReader::from_source(Arc::clone(&source)).unwrap();
        InnerLevel::from_ifd(source, &reader, &ifds[0]).unwrap()
    }

    /// A count of samples past 255 is refused, where it was read as what is
    /// left of it in a byte.
    #[test]
    fn more_samples_than_a_level_counts_are_refused() {
        for (samples, read) in [(1u32, true), (255, true), (256, false), (300, false), (65_535, false)] {
            let entries = [
                (tags::IMAGE_WIDTH, 2),
                (tags::IMAGE_LENGTH, 1),
                (tags::STRIP_OFFSETS, 0),
                (tags::SAMPLES_PER_PIXEL, samples),
                (tags::STRIP_BYTE_COUNTS, 2 * samples),
            ];
            let mut file = b"II*\0\x08\0\0\0".to_vec();
            file.extend((entries.len() as u16).to_le_bytes());
            for (tag, value) in entries {
                file.extend([tag, 4, 1, 0].map(u16::to_le_bytes).concat());
                file.extend(value.to_le_bytes());
            }
            file.resize(200_000, 0);
            let source: Arc<dyn Source> = Arc::new(MemSource::new(file));
            let (reader, ifds) = TiffReader::from_source(Arc::clone(&source)).unwrap();
            match InnerLevel::from_ifd(source, &reader, &ifds[0]) {
                Ok(level) => assert!(read && level.info.axes.c.size == samples, "{samples} samples read as {}", level.info.axes.c.size),
                Err(e) => assert!(!read && e.to_string().contains(&format!("SamplesPerPixel = {samples}")), "{samples}: {e}"),
            }
        }
    }

    /// The level of an RGB image of one 16 by 16 tile, stored as `tile` in WebP.
    fn webp(tile: &[u8]) -> InnerLevel {
        let entries: [(u16, u32); 9] = [
            (tags::IMAGE_WIDTH, 16),
            (tags::IMAGE_LENGTH, 16),
            (tags::COMPRESSION, tags::COMP_WEBP.into()),
            (tags::PHOTOMETRIC, tags::PHOTO_RGB.into()),
            (tags::SAMPLES_PER_PIXEL, 3),
            (tags::TILE_WIDTH, 16),
            (tags::TILE_LENGTH, 16),
            (tags::TILE_OFFSETS, 200),
            (tags::TILE_BYTE_COUNTS, tile.len() as u32),
        ];
        let mut file = b"II*\0\x08\0\0\0".to_vec();
        file.extend((entries.len() as u16).to_le_bytes());
        for (tag, value) in entries {
            file.extend([&tag.to_le_bytes()[..], &[4, 0, 1, 0, 0, 0], &value.to_le_bytes()].concat());
        }
        file.resize(200, 0);
        file.extend(tile);
        let source: Arc<dyn Source> = Arc::new(MemSource::new(file));
        let (reader, ifds) = TiffReader::from_source(Arc::clone(&source)).unwrap();
        InnerLevel::from_ifd(source, &reader, &ifds[0]).unwrap()
    }

    /// A WebP tile of another size than the IFD's is refused by its headers,
    /// before its pixels are decoded.
    #[test]
    fn a_webp_tile_of_another_size_is_refused_before_it_is_decoded() {
        // A lossless header of `side` by `side` pixels, and nothing to decode.
        let lossless = |side: u32| {
            let size = (side - 1) | (side - 1) << 14;
            let image = [&[0x2F][..], &size.to_le_bytes()].concat();
            let chunk = [&b"WEBPVP8L"[..], &(image.len() as u32).to_le_bytes(), &image, &[0]].concat();
            [&b"RIFF"[..], &(chunk.len() as u32).to_le_bytes(), &chunk].concat()
        };
        let refused = |side| webp(&lossless(side)).decode_tile(0, 0).unwrap_err().to_string();
        let e = refused(64);
        assert!(e.contains("webp tile 64x64 doesn't match declared 16x16"), "{e}");
        let e = refused(16);
        assert!(!e.contains("declared"), "a tile of the right size is decoded: {e}");
    }

    /// A tile left out of one plane of a planar image is blank in that sample
    /// and in no other, however it is read, and an error without a background.
    #[test]
    fn a_tile_left_out_of_one_plane_is_blank_in_that_sample() {
        let mut level = planar(&[2]);
        let all = LevelRect::new(0, 0, 20, 16);
        for layout in [ChannelStorage::Interleaved, ChannelStorage::Planar] {
            assert!(level.read_region(all, (0, 3), layout).is_err());
        }
        assert!(level.decode_tile(0, 0).is_err());
        assert_eq!(level.decode_tile(1, 0).unwrap().as_slice()[..3], [20, 40, 60]);

        level.set_background(Some(255));
        assert!(level.decode_tile(0, 0).unwrap().as_slice().as_chunks().0.iter().all(|px| *px == [10, 255, 50]));
        let pixels = level.read_region(all, (0, 3), ChannelStorage::Interleaved).unwrap();
        let planes = level.read_region(all, (0, 3), ChannelStorage::Planar).unwrap();
        for i in 0..20 * 16 {
            let want = if i % 20 < 16 { [10, 255, 50] } else { [20, 40, 60] };
            assert_eq!(pixels.as_slice()[3 * i..][..3], want, "pixel {i}");
            assert_eq!([0, 1, 2].map(|c| planes.as_slice()[320 * c + i]), want, "pixel {i}");
        }
        let one = level.read_region(all, (1, 2), ChannelStorage::Planar).unwrap();
        assert_eq!((one.as_slice()[0], one.as_slice()[19]), (255, 40));
    }

    /// The page of a 40 by 24 image of one sample in 16 by 16 JPEG tiles, which
    /// `seed` tells from another. Its second tile stores nothing.
    fn jpeg_page(seed: u32) -> InnerLevel {
        let mut file = vec![0u8; 400];
        let (mut offsets, mut counts) = (Vec::new(), Vec::new());
        for tile in 0..6 {
            let pixels = (0..256).map(|i| (seed * 60 + tile * 7 + i % 16 * 5 + i / 16 * 3) as u8).collect();
            let img = Array::from_raw(pixels, [1, 1, 16, 16, 1], ChannelStorage::Interleaved, SampleType::U8).unwrap();
            let bytes = petunia_codec::jpeg::encode(&img, 90, None).unwrap();
            offsets.push(file.len() as u32);
            counts.push(if tile == 1 { 0 } else { bytes.len() as u32 });
            file.extend(bytes);
        }
        let entries = [
            (tags::IMAGE_WIDTH, 1, 40),
            (tags::IMAGE_LENGTH, 1, 24),
            (tags::COMPRESSION, 1, tags::COMP_JPEG.into()),
            (tags::PHOTOMETRIC, 1, tags::PHOTO_MINISBLACK.into()),
            (tags::TILE_WIDTH, 1, 16),
            (tags::TILE_LENGTH, 1, 16),
            (tags::TILE_OFFSETS, 6, 200),
            (tags::TILE_BYTE_COUNTS, 6, 224),
        ];
        let mut head = b"II*\0\x08\0\0\0".to_vec();
        head.extend((entries.len() as u16).to_le_bytes());
        for (tag, count, value) in entries {
            head.extend([&tag.to_le_bytes()[..], &[4, 0], &u32::to_le_bytes(count), &u32::to_le_bytes(value)].concat());
        }
        head.resize(200, 0);
        head.extend(offsets.iter().chain(&counts).flat_map(|v| v.to_le_bytes()));
        file[..head.len()].copy_from_slice(&head);
        let source: Arc<dyn Source> = Arc::new(MemSource::new(file));
        let (reader, ifds) = TiffReader::from_source(Arc::clone(&source)).unwrap();
        let mut level = InnerLevel::from_ifd(source, &reader, &ifds[0]).unwrap();
        level.set_background(Some(9));
        level
    }

    /// JPEG channels stored a page apart gather into the same pixels whichever
    /// part of their tiles a read takes, on any number of threads.
    #[test]
    fn jpeg_pages_gather_into_the_pixels_of_each() {
        for n in [2, 3, 4, 5] {
            let pages: Vec<InnerLevel> = (0..n).map(jpeg_page).collect();
            let tiles: Vec<Vec<Array>> =
                pages.iter().map(|page| (0..6).map(|i| page.decode_tile(i % 3, i / 3).unwrap()).collect()).collect();
            let pages: Vec<&InnerLevel> = pages.iter().collect();
            for rect in [(0, 0, 40, 24), (3, 5, 14, 9), (10, 10, 33, 24), (17, 2, 30, 13), (39, 23, 40, 24)] {
                let rect = LevelRect::new(rect.0, rect.1, rect.2, rect.3);
                for threads in [1, 8] {
                    let read = |layout| crate::read_pages(&pages, 1, (0, n), rect, layout).unwrap();
                    let (planes, pixels) = petunia_core::concurrency::pin(threads, || {
                        (read(ChannelStorage::Planar), read(ChannelStorage::Interleaved))
                    });
                    let area = (rect.width() * rect.height()) as usize;
                    for i in 0..area {
                        let (x, y) = (rect.x0 + i as u32 % rect.width(), rect.y0 + i as u32 / rect.width());
                        for (c, tiles) in tiles.iter().enumerate() {
                            let want = tiles[(y / 16 * 3 + x / 16) as usize].as_slice()[(y % 16 * 16 + x % 16) as usize];
                            assert_eq!(planes.as_slice()[c * area + i], want, "{n} pages, channel {c} at {x}, {y}");
                            assert_eq!(pixels.as_slice()[i * n as usize + c], want, "{n} pages, channel {c} at {x}, {y}");
                        }
                    }
                }
            }
        }
    }

    /// A plane that stores nothing is blank only where the level has a
    /// background. Without one the tile is refused before its buffer is made,
    /// as a plane that stores too few bytes is.
    #[test]
    fn a_blank_plane_without_a_background_is_refused_before_the_tile_is_set_aside() {
        let mut level = planar(&[2]);
        // Tiles of a gigabyte a plane, which the header alone would claim.
        (level.info.tile_width, level.info.tile_height) = (1 << 15, 1 << 15);
        (level.info.width, level.info.height) = (1 << 16, 1 << 15);
        let e = level.planes_can_fill(0, 0, 0..3, 1 << 15, 1 << 15).unwrap_err().to_string();
        assert!(e.contains("too few to decode"), "{e}");
        let e = level.planes_can_fill(0, 0, 1..2, 1 << 15, 1 << 15).unwrap_err().to_string();
        assert!(e.contains("no background"), "{e}");
        level.set_background(Some(255));
        level.planes_can_fill(0, 0, 1..2, 1 << 15, 1 << 15).unwrap();
        // A plane that stores what it decodes to passes, blank neighbours or not.
        let whole = planar(&[2]);
        whole.planes_can_fill(1, 0, 0..3, 16, 16).unwrap();
        whole.planes_can_fill(0, 0, 0..1, 16, 16).unwrap();
    }

    /// Nothing stored decodes to nothing, and bytes stored as they are decode
    /// to as many, so strips of no bytes do not add up to an image.
    #[test]
    fn strips_that_store_nothing_do_not_add_up_to_an_image() {
        let mut level = planar(&[]);
        level.planar_config = 1;
        for compression in [tags::COMP_NONE, tags::COMP_LZW, tags::COMP_DEFLATE, tags::COMP_PACKBITS, tags::COMP_JPEG] {
            level.compression = compression;
            assert_eq!(level.most_decoded(0), 0, "compression {compression}");
        }
        level.compression = tags::COMP_NONE;
        assert_eq!((level.most_decoded(1), level.most_decoded(960)), (1, 960));
        // 3000 strips of one row of 100 pixels, none of which stores a byte.
        level.stored = Stored::Strips { rows: 1 };
        (level.info.width, level.info.height) = (100, 3000);
        (level.info.tile_width, level.info.tile_height) = (100, 1);
        level.offsets = OffsetTable::held(vec![1000; 3000]);
        level.byte_counts = OffsetTable::held(vec![0; 3000]);
        let e = level.decode_whole().unwrap_err().to_string();
        assert!(e.contains("stores too few bytes"), "{e}");
        // With a background they are blank strips, and the image is that.
        level.set_background(Some(7));
        assert!(level.decode_whole().unwrap().as_slice().iter().all(|&b| b == 7));
        // Strips that hold their rows decode as they did.
        let mut level = planar(&[]);
        (level.planar_config, level.stored) = (1, Stored::Strips { rows: 16 });
        (level.info.tile_width, level.info.tile_height) = (20, 16);
        level.offsets = OffsetTable::held(vec![1000]);
        level.byte_counts = OffsetTable::held(vec![20 * 16 * 3]);
        assert_eq!(level.decode_whole().unwrap().as_slice().len(), 20 * 16 * 3);
    }

    /// Data that compresses as far as its codec can still passes the check of
    /// what its stored bytes can decode to.
    #[test]
    fn a_unit_compressed_as_far_as_its_codec_goes_can_fill_its_tile() {
        let zeros = vec![0u8; 1 << 20];
        let mut level = planar(&[]);
        let deflated = petunia_codec::deflate::compress_zlib(&zeros, 9);
        level.compression = tags::COMP_DEFLATE;
        assert!(level.most_decoded(deflated.len()) >= zeros.len(), "{} bytes of Deflate", deflated.len());
        // PackBits at its best is two bytes for each run of 128.
        level.compression = tags::COMP_PACKBITS;
        assert!(level.most_decoded(2 * (zeros.len() / 128)) >= zeros.len());
        // LZW at its best stays under a code's longest string, 4094 bytes for
        // each 12 bits.
        level.compression = tags::COMP_LZW;
        assert!(level.most_decoded(3) >= 2 * 4094);
    }

    /// Pages stacked as channels are checked as the planes of one page are. A
    /// tile one of them cannot fill is refused before the stack is set aside.
    #[test]
    fn a_stacked_tile_one_page_cannot_fill_is_refused_before_it_is_set_aside() {
        let page = |blank: bool| {
            let mut level = planar(if blank { &[0] } else { &[] });
            (level.planar_config, level.samples_per_pixel) = (1, 1);
            level.info.axes.c = AxisExtent::of(1);
            // A tile of 64 MiB, of which the file stores 256 bytes.
            (level.info.tile_width, level.info.tile_height) = (1 << 13, 1 << 13);
            (level.info.width, level.info.height) = (1 << 14, 1 << 13);
            level
        };
        let refused = |pages: [&InnerLevel; 2]| {
            let planes = pages.map(|page| TilePlane::new(page, None));
            let jobs = stack_jobs(&planes, LevelRect::new(0, 0, 1 << 13, 1 << 13)).unwrap().unwrap();
            jobs[0].unit.decode().unwrap_err().to_string()
        };
        let (short, blank) = (page(false), page(true));
        let e = refused([&short, &short]);
        assert!(e.contains("too few to decode"), "{e}");
        let e = refused([&blank, &blank]);
        assert!(e.contains("no background"), "{e}");
    }

    /// The page of a 2 by 1 image of one 8-bit sample in one strip, the bytes
    /// 7 and 9, with each of `over` in place of the entry of its tag or added
    /// to them. An entry is its tag, the count of its 32-bit values, and its
    /// value or where its values are.
    fn strip_page(over: &[(u16, u32, u32)], data: &[u8]) -> Result<InnerLevel> {
        let source: Arc<dyn Source> = Arc::new(MemSource::new(strip_file(over, data)));
        let (reader, ifds) = TiffReader::from_source(Arc::clone(&source))?;
        InnerLevel::from_ifd(source, &reader, &ifds[0])
    }

    /// The file of [`strip_page`].
    fn strip_file(over: &[(u16, u32, u32)], data: &[u8]) -> Vec<u8> {
        let mut entries = vec![
            (tags::IMAGE_WIDTH, 1, 2),
            (tags::IMAGE_LENGTH, 1, 1),
            (tags::BITS_PER_SAMPLE, 1, 8),
            (tags::COMPRESSION, 1, 1),
            (tags::PHOTOMETRIC, 1, tags::PHOTO_MINISBLACK.into()),
            (tags::STRIP_OFFSETS, 1, 400),
            (tags::SAMPLES_PER_PIXEL, 1, 1),
            (tags::STRIP_BYTE_COUNTS, 1, data.len() as u32),
        ];
        for &entry in over {
            entries.retain(|e| e.0 != entry.0);
            entries.push(entry);
        }
        entries.sort_by_key(|e| e.0);
        let mut file = b"II*\0\x08\0\0\0".to_vec();
        file.extend((entries.len() as u16).to_le_bytes());
        for (tag, count, value) in entries {
            file.extend([&tag.to_le_bytes()[..], &[4, 0], &count.to_le_bytes(), &value.to_le_bytes()].concat());
        }
        file.resize(400, 0);
        file.extend(data);
        file
    }

    /// A page written as one strip may state more rows per strip than it has,
    /// up to the largest number the tag holds. Its tile is then as high as
    /// the page, and reads as the page does.
    #[test]
    fn a_strip_higher_than_its_page_is_a_tile_of_the_page() {
        let data = [7, 9, 11, 13, 15, 17];
        let size = [(tags::IMAGE_WIDTH, 1, 2), (tags::IMAGE_LENGTH, 1, 3)];
        for rows in [3, 4, 1 << 20, u32::MAX] {
            let level = strip_page(&[&size[..], &[(tags::ROWS_PER_STRIP, 1, rows)]].concat(), &data).unwrap();
            assert_eq!((level.info.tile_width, level.info.tile_height), (2, 3), "{rows} rows a strip");
            assert_eq!(level.decode_tile(0, 0).unwrap().as_slice(), data, "{rows} rows a strip");
        }
        // Strips shorter than the page keep their height.
        let level = strip_page(&[&size[..], &[(tags::ROWS_PER_STRIP, 1, 2)]].concat(), &data).unwrap();
        assert_eq!((level.info.tile_width, level.info.tile_height), (2, 2));
    }

    /// A value that does not fit the 8 or 16 bits its tag has is refused,
    /// where it was read as what is left of it: 264 bits a sample as 8, and
    /// compression 65537 as none.
    #[test]
    fn a_value_too_large_for_its_tag_is_refused() {
        let plain = strip_page(&[], &[7, 9]).unwrap();
        assert_eq!(plain.decode_tile(0, 0).unwrap().as_slice(), [7, 9]);
        for (tag, value) in [
            (tags::BITS_PER_SAMPLE, 264),
            (tags::BITS_PER_SAMPLE, 65_544),
            (tags::COMPRESSION, 65_537),
            (tags::SAMPLE_FORMAT, 65_537),
            (tags::PHOTOMETRIC, 65_537),
            (tags::PLANAR_CONFIG, 65_537),
        ] {
            let read = strip_page(&[(tag, 1, value)], &[7, 9]);
            assert!(read.is_err(), "tag {tag} = {value} was read");
        }
        // The largest values the tags hold are read as themselves.
        let e = strip_page(&[(tags::COMPRESSION, 1, 65_535)], &[7, 9]).unwrap().decode_tile(0, 0).unwrap_err().to_string();
        assert!(e.contains("65535"), "{e}");
    }

    /// An image of no width or no height is refused, in strips or in tiles. It
    /// has no pixels, and a level of a pyramid is scaled by its width.
    #[test]
    fn an_image_of_no_size_is_refused() {
        let tiles = [(tags::TILE_WIDTH, 1, 16), (tags::TILE_LENGTH, 1, 16), (tags::TILE_OFFSETS, 1, 400), (tags::TILE_BYTE_COUNTS, 1, 2)];
        for size in [(tags::IMAGE_WIDTH, 1, 0), (tags::IMAGE_LENGTH, 1, 0)] {
            assert!(strip_page(&[size], &[7, 9]).is_err(), "strips, tag {}", size.0);
            let tiled = [&tiles[..], &[size]].concat();
            assert!(strip_page(&tiled, &[7, 9]).is_err(), "tiles, tag {}", size.0);
        }
        strip_page(&tiles, &[7, 9]).unwrap();
    }

    /// A page whose strip table cannot be read still opens, as the other pages
    /// of its file may be whole, and a read of it says what was wrong with the
    /// table.
    #[test]
    fn a_strip_table_that_cannot_be_read_is_the_error_of_the_read() {
        // Tables of 1000 values that would start past the end of the file.
        for tag in [tags::STRIP_OFFSETS, tags::STRIP_BYTE_COUNTS] {
            let level = strip_page(&[(tag, 1000, 1_000_000)], &[7, 9]).unwrap();
            for e in [level.decode_tile(0, 0).unwrap_err(), level.decode_region(0, 1, 0, 2).unwrap_err(), level.decode_whole().unwrap_err()] {
                let e = e.to_string();
                assert!(e.contains(&format!("tag {tag}")) && !e.contains("past the 0 stored"), "tag {tag}: {e}");
            }
        }
    }

    /// A JPEG 2000 codestream of `components` 8-bit components, 16 samples a
    /// side, whose one tile holds an empty packet for each, so that every
    /// sample is 128.
    fn jpeg2000(components: u8) -> Vec<u8> {
        let segment = |marker: u8, body: &[u8]| [&[0xFF, marker][..], &(body.len() as u16 + 2).to_be_bytes(), body].concat();
        let siz: Vec<u8> = [0, 0]
            .into_iter()
            .chain([16u32, 16, 0, 0, 16, 16, 0, 0].iter().flat_map(|v| v.to_be_bytes()))
            .chain([0, components])
            .chain((0..components).flat_map(|_| [7, 1, 1]))
            .collect();
        let cod = segment(0x52, &[0, 0, 0, 1, 0, 0, 4, 4, 0, 1]);
        let tile = [vec![0xFF, 0x93], vec![0; components.into()], vec![0xFF, 0xD9]].concat();
        [&[0xFF, 0x4F][..], &segment(0x51, &siz), &cod, &segment(0x5C, &[0x40, 9 << 3]), &segment(0x90, &[0, 0, 0, 0, 0, 0, 0, 1]), &tile].concat()
    }

    /// A JPEG 2000 tile that holds other samples than its page declares is an
    /// error and never other pixels. The decoder gives one or three components
    /// of one or two bytes, which no other count of samples of another width
    /// takes as many bytes as.
    #[test]
    fn a_jpeg_2000_tile_of_other_samples_than_its_page_is_an_error() {
        let page = |bits: u32, format: u32, samples: u32, components: u8| {
            let over = [
                (tags::BITS_PER_SAMPLE, 1, bits),
                (tags::SAMPLE_FORMAT, 1, format),
                (tags::SAMPLES_PER_PIXEL, 1, samples),
                (tags::COMPRESSION, 1, tags::COMP_JPEG_2000_STANDARD.into()),
                (tags::IMAGE_WIDTH, 1, 16),
                (tags::IMAGE_LENGTH, 1, 16),
                (tags::TILE_WIDTH, 1, 16),
                (tags::TILE_LENGTH, 1, 16),
                (tags::TILE_OFFSETS, 1, 400),
            ];
            let data = jpeg2000(components);
            let counts = (tags::TILE_BYTE_COUNTS, 1, data.len() as u32);
            strip_page(&[&over[..], &[counts]].concat(), &data).unwrap().decode_tile(0, 0)
        };
        assert_eq!(page(8, 1, 1, 1).unwrap().as_slice(), [128; 256]);
        assert_eq!(page(8, 1, 3, 3).unwrap().as_slice().len(), 768);
        assert_eq!(page(16, 1, 1, 1).unwrap().as_slice().len(), 512);
        for components in 1..=4 {
            for (bits, format) in [(8, 1), (16, 1), (32, 1), (32, 3), (64, 3)] {
                for samples in 1..=8 {
                    let wide = bits > 8;
                    let same = samples == u32::from(components) && bits <= 16 && matches!(components, 1 | 3);
                    assert_eq!(page(bits, format, samples, components).is_ok(), same, "{samples} of {bits} bits, {components} stored, wide {wide}");
                }
            }
        }
    }

    /// What a dialect sets on a palette page holds for the indices its tiles
    /// decode through too, so that a copy made from them keeps it.
    #[test]
    fn what_is_set_on_a_palette_page_is_set_on_its_indices() {
        let mut level = planar(&[1]);
        (level.planar_config, level.samples_per_pixel) = (1, 1);
        level.info.axes.c = AxisExtent::of(1);
        let colours = ColorMap::new(&(0..768).map(|i| i % 256).collect::<Vec<u32>>(), 8).unwrap();
        let mut level = level.coloured(Arc::new(colours));
        level.set_background(Some(9));
        level.set_dimensions(18, 15);
        level.set_downsample(4.0);
        level.set_jpeg_any_size(true);
        level.set_jpeg_unconverted(true);
        level.set_jpeg2000_ycc(true);
        let indices = &level.palette.as_ref().unwrap().indices;
        assert_eq!((indices.background, indices.info.width, indices.info.height, indices.info.downsample), (Some(9), 18, 15, 4.0));
        assert!(indices.jpeg_any_size && indices.jpeg_unconverted && indices.jpeg2000_ycc);
        // A copy of the page further into the file is made from its indices.
        let moved = level.shifted(0).unwrap();
        assert_eq!((moved.background, moved.info.width, moved.info.height, moved.info.downsample), (Some(9), 18, 15, 4.0));
        assert_eq!(moved.info.axes.c.size, 3);
        // The tile left out reads as the background, and the first as its colours.
        assert!(moved.decode_tile(1, 0).unwrap().as_slice().iter().all(|&b| b == 9));
        assert_eq!(moved.decode_tile(0, 0).unwrap().as_slice()[..3], [10, 10, 10]);
    }

    /// A page is described from its tags as its decoder describes it, and
    /// one whose tags are refused has neither.
    #[test]
    fn a_page_is_described_as_its_decoder_describes_it() {
        let pages: [&[(u16, u32, u32)]; 7] = [
            &[],
            &[(tags::BITS_PER_SAMPLE, 1, 16), (tags::STRIP_BYTE_COUNTS, 1, 4)],
            &[(tags::BITS_PER_SAMPLE, 1, 32), (tags::SAMPLE_FORMAT, 1, 3), (tags::STRIP_BYTE_COUNTS, 1, 8)],
            &[(tags::PHOTOMETRIC, 1, tags::PHOTO_MINISWHITE.into())],
            &[(tags::PHOTOMETRIC, 1, tags::PHOTO_PALETTE.into())],
            &[(tags::ROWS_PER_STRIP, 1, 7)],
            &[(tags::IMAGE_WIDTH, 1, 1), (tags::SAMPLES_PER_PIXEL, 1, 2), (tags::PLANAR_CONFIG, 1, 2)],
        ];
        let both = |over: &[(u16, u32, u32)]| {
            let source: Arc<dyn Source> = Arc::new(MemSource::new(strip_file(over, &[7, 9, 11, 13, 15, 17, 19, 21])));
            let (reader, ifds) = TiffReader::from_source(Arc::clone(&source)).unwrap();
            (InnerLevel::from_ifd_unmapped(source, &reader, &ifds[0]).map(|level| level.info), InnerLevel::describe(&reader, &ifds[0]))
        };
        for over in pages {
            let (decoded, described) = both(over);
            assert_eq!(format!("{:?}", described.unwrap()), format!("{:?}", decoded.unwrap()), "{over:?}");
        }
        let colour = planar(&[]);
        let (reader, ifds) = TiffReader::from_source(Arc::clone(&colour.source)).unwrap();
        assert_eq!(format!("{:?}", InnerLevel::describe(&reader, &ifds[0]).unwrap()), format!("{:?}", colour.info));
        // The same tags are refused, with the same words.
        for over in [&[(tags::IMAGE_WIDTH, 1, 0)][..], &[(tags::BITS_PER_SAMPLE, 1, 264)], &[(tags::ROWS_PER_STRIP, 1, 0)], &[(tags::SAMPLE_FORMAT, 1, 9)]] {
            let (decoded, described) = both(over);
            assert_eq!(described.err().unwrap().to_string(), decoded.err().unwrap().to_string(), "{over:?}");
        }
    }

    /// A region of more bytes than a buffer holds is an error, where the count
    /// wrapped.
    #[test]
    fn a_region_of_more_bytes_than_a_buffer_holds_is_an_error() {
        for planar_config in [1, 2] {
            let mut level = planar(&[]);
            level.planar_config = planar_config;
            (level.info.width, level.info.height) = (u32::MAX, u32::MAX);
            let all = LevelRect::new(0, 0, u32::MAX, u32::MAX);
            for layout in [ChannelStorage::Interleaved, ChannelStorage::Planar] {
                for samples in [(0, 3), (1, 2)] {
                    let e = level.read_region(all, samples, layout).unwrap_err().to_string();
                    assert!(e.contains("more bytes than a buffer holds"), "{e}");
                }
            }
        }
    }

    /// So is one gathered from several pages.
    #[test]
    fn pages_of_more_bytes_than_a_buffer_holds_are_an_error() {
        let page = || {
            let mut level = strip_page(&[], &[7, 9]).unwrap();
            (level.info.width, level.info.height) = (u32::MAX, i32::MAX as u32);
            level
        };
        let (a, b) = (page(), page());
        let all = LevelRect::new(0, 0, u32::MAX, i32::MAX as u32);
        for layout in [ChannelStorage::Interleaved, ChannelStorage::Planar] {
            let e = crate::pages::read_pages(&[&a, &b], 1, (0, 2), all, layout).unwrap_err().to_string();
            assert!(e.contains("more bytes than a buffer holds"), "{e}");
        }
    }

    /// A planar grid of more units than can be counted is an error, where the
    /// count wrapped, and a unit past the tables is one too.
    #[test]
    fn a_grid_of_more_units_than_can_be_counted_is_an_error() {
        let mut level = planar(&[]);
        (level.info.width, level.info.height) = (u32::MAX, u32::MAX);
        (level.info.tile_width, level.info.tile_height) = (1, 1);
        let e = level.decode_tile(0, 0).unwrap_err().to_string();
        assert!(e.contains("planar=2 expects"), "{e}");
        let e = level.read_region(LevelRect::new(5, 5, 6, 6), (0, 3), ChannelStorage::Planar).unwrap_err().to_string();
        assert!(e.contains("planar=2 expects"), "{e}");
        level.planar_config = 1;
        assert!(level.decode_tile(u32::MAX - 1, u32::MAX - 1).is_err());
        assert_eq!(unit_index(3, 2, 10), 23);
        assert_eq!(plane_index(2, 100, 3, 2, 10), 223);
        assert_eq!(plane_index(u32::MAX, u64::MAX, 3, 2, 10), usize::MAX);
    }

    /// The bytes of a page the header claims more of than 64 bits count are no
    /// span.
    #[test]
    fn a_page_of_more_bytes_than_can_be_counted_has_no_span() {
        let mut level = planar(&[]);
        level.stored = Stored::Strips { rows: 16 };
        level.planar_config = 1;
        level.offsets = OffsetTable::held(vec![1000]);
        level.byte_counts = OffsetTable::held(vec![20 * 16 * 3]);
        assert_eq!(level.contiguous_span(), Some((1000, 20 * 16 * 3)));
        (level.info.width, level.info.height) = (u32::MAX, u32::MAX);
        assert_eq!(level.contiguous_span(), None);
    }
}
