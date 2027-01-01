// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Author a tiled, pyramidal OME-TIFF from any [`petunia_core::Scan`].
//!
//! This is the one OME-family target whose standard metadata can carry the
//! objective magnification, and it lets a vendor slide reach a tool that speaks
//! TIFF without a Zarr round trip.
//!
//! # File layout
//!
//! One top-level IFD per image and plane in `XYZCT` order, Z fastest and T
//! slowest, with images laid out one after another and the OME-XML in the first
//! IFD's `ImageDescription`. That is exactly the layout [`crate::scan`] walks,
//! so the file this writes is the file this crate reads.
//!
//! Pyramid levels below level 0 hang off their plane's base IFD as SubIFDs
//! marked `NewSubfileType = 1`, rather than as reduced-resolution siblings in
//! the top-level chain. The reader accepts both, but SubIFDs keep the top-level
//! chain equal to the plane list, which makes a multi-image, multi-plane file
//! unambiguous rather than merely conventional.
//!
//! # Interleaving
//!
//! A TIFF tile is chunky, so a colour image is one IFD per plane holding three
//! interleaved samples and a fluorescence stack is one IFD per channel holding
//! one. That is what `SamplesPerPixel` means, and the reader recovers the
//! channel count from it.
//!
//! # Memory
//!
//! A level copy proceeds one tile at a time, reading each tile's pixels from
//! the source region backing it and encoding straight out, so peak use is a
//! tile plus its compressed copy whatever the slide's size. A rebuild is the
//! exception; see [`TiffEncodeOptions::compression`].

use std::path::Path;

use petunia_core::{Array, Downsample, Error, Filter, ImageRole, LevelShape, LevelSource, MetadataDetail, Photometric, Plane, Result, SampleType, WriteOptions, WriteReport, Writer};

mod ome_out;
mod tiff_out;

pub use ome_out::pixel_type_name;

use ome_out::XmlImage;
use tiff_out::{Field, TiffWriter, tags};

/// Tile compression for the OME-TIFF writer.
///
/// Lossless only. A conversion is a transcode, and a lossy re-encode of
/// already-lossy vendor JPEG compounds artefacts invisibly. A JPEG arm would
/// also need an encoder petunia does not have, since the vendored codec only
/// decodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum TiffCompression {
    /// Store tiles uncompressed.
    ///
    /// Fastest to write, largest on disk.
    None,
    /// TIFF LZW (tag 5).
    ///
    /// The classic TIFF codec, read by everything.
    Lzw,
    /// Deflate / zlib (tag 8).
    ///
    /// Better ratio than LZW on histology, and read by every current TIFF
    /// library.
    #[default]
    Deflate,
}

impl TiffCompression {
    fn tag(self) -> u16 {
        match self {
            TiffCompression::None => 1,
            TiffCompression::Lzw => 5,
            TiffCompression::Deflate => 8,
        }
    }

    fn encode<'a>(self, raw: &'a [u8], level: u8) -> Result<std::borrow::Cow<'a, [u8]>> {
        match self {
            TiffCompression::None => Ok(std::borrow::Cow::Borrowed(raw)),
            TiffCompression::Lzw => {
                petunia_codec::lzw::encode_tiff(raw).map(std::borrow::Cow::Owned)
            }
            TiffCompression::Deflate => Ok(std::borrow::Cow::Owned(
                petunia_codec::deflate::compress_zlib(raw, level),
            )),
        }
    }
}

/// TIFF-side encode knobs, the counterpart of the Zarr writer's
/// `EncodeOptions`.
///
/// A minor version may add a field, so end a literal with
/// `..Default::default()`.
#[derive(Debug, Clone, Copy)]
pub struct TiffEncodeOptions {
    /// Tile size as `(width, height)`.
    ///
    /// TIFF requires both to be multiples of 16; anything else is rounded up,
    /// because a file with a non-conforming tile size is one many readers
    /// reject rather than one that merely performs badly.
    ///
    /// A tile over 256 MiB of pixels has each side cut to the level it is
    /// written for, since a tile is stored whole and all of it past the level
    /// is padding. The levels of one image can then differ in tile size.
    pub tile: (u32, u32),
    /// Tile compression. Deflate by default.
    ///
    /// One note on the rebuild path, which is the writer's one unbounded
    /// operation. A synthesised level is downsampled from the level above, and
    /// a TIFF being written cannot be read back, so that level is held in
    /// memory for the single step it is needed. That is `level_0 / factor^2`
    /// for the first synthesised level and shrinks from there, so a rebuild is
    /// bounded but not tile-bounded. A level *copy*, which is the default,
    /// never materialises a plane.
    pub compression: TiffCompression,
    /// Deflate level, 0 to 9. Ignored by the other codecs.
    pub level: u8,
}

impl Default for TiffEncodeOptions {
    fn default() -> Self {
        TiffEncodeOptions {
            tile: (512, 512),
            compression: TiffCompression::default(),
            level: 6,
        }
    }
}

/// The [`Writer`] for `.ome.tif` / `.ome.tiff`.
#[derive(Debug, Clone, Default)]
pub struct OmeTiffWriter {
    encode: TiffEncodeOptions,
}

impl OmeTiffWriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// `Some` when `dst` names an OME-TIFF.
    ///
    /// Matched on `.ome.tif` or `.ome.tiff` rather than bare `.tif`, because a
    /// plain `.tiff` destination could as easily mean a generic TIFF, and
    /// claiming it here would make the dispatcher decide something the caller
    /// did not say.
    pub fn for_path(dst: &Path) -> Option<Self> {
        let s = dst.to_string_lossy().to_ascii_lowercase();
        if s.ends_with(".ome.tif") || s.ends_with(".ome.tiff") {
            Some(Self::default())
        } else {
            None
        }
    }

    #[must_use]
    pub fn with_encoding(mut self, encode: TiffEncodeOptions) -> Self {
        self.encode = encode;
        self
    }
}

/// The `(t, c, z)` plane an IFD holds, and the samples it interleaves.
#[derive(Debug, Clone, Copy)]
struct PlaneAddr {
    t: u32,
    /// Channel *plane* index, i.e. which channel group this IFD holds.
    ///
    /// An interleaved colour image has exactly one, holding every sample.
    c: u32,
    z: u32,
    samples: u32,
}

/// The tile size, the tile offsets and the byte counts of one written level.
struct WrittenLevel {
    shape: LevelShape,
    tile: (u32, u32),
    offsets: Vec<u64>,
    byte_counts: Vec<u64>,
}

impl Writer for OmeTiffWriter {
    fn name(&self) -> &'static str {
        "ome-tiff"
    }

    fn write(
        &self,
        src: &petunia_core::Scan,
        dst: &Path,
        opts: &WriteOptions,
    ) -> Result<WriteReport> {
        petunia_core::write_staged(dst, |staged| self.write_to(src, staged, opts))
    }
}

impl OmeTiffWriter {
    /// The write itself, into the staging path [`Writer::write`] hands it.
    fn write_to(
        &self,
        src: &petunia_core::Scan,
        dst: &Path,
        opts: &WriteOptions,
    ) -> Result<WriteReport> {
        let plans = petunia_core::plan(src, opts)?;
        let tile = (
            round_tile(self.encode.tile.0)?,
            round_tile(self.encode.tile.1)?,
        );

        let mut w = TiffWriter::create(dst)?;
        let mut xml_images: Vec<XmlImage> = Vec::with_capacity(plans.len());
        // (offset, entry placements) of every top-level IFD in write order, so
        // the chain can be linked and the first IFD's XML entry backpatched
        // once every image has been written.
        let mut chain: Vec<(u64, Vec<tiff_out::EntryPlacement>)> = Vec::new();
        let mut next_ifd_index: u32 = 0;

        for (pi, plan) in plans.iter().enumerate() {
            let pyramid = image_of(src, plan.index)?;
            let base = plan.level0().shape;
            let samples = samples_per_ifd(pyramid, base.channels);
            let eff_c = (base.channels / samples.max(1)).max(1);
            let plane_count = eff_c * base.depth * base.timepoints;

            xml_images.push(XmlImage {
                name: plan
                    .name
                    .clone()
                    .or_else(|| pyramid.desc().name.clone())
                    .or_else(|| default_name(plan.role)),
                size_x: base.width,
                size_y: base.height,
                size_z: base.depth,
                size_c: base.channels,
                size_t: base.timepoints,
                samples_per_pixel: samples,
                sample_type: base.sample_type,
                // Only the default image inherits the container's physical
                // scale; `Metadata` describes the main pyramid, and a macro
                // image's pixels are hundreds of times larger. Same rule the
                // OME-Zarr writer applies, for the same reason.
                physical_size_um: if pi == 0 { physical_size(src) } else { None },
                physical_size_z_um: if pi == 0 && base.depth > 1 {
                    src.metadata().mpp_z()
                } else {
                    None
                },
                channels: pyramid.channel_info().to_vec(),
                first_ifd: next_ifd_index,
                plane_count,
            });
            next_ifd_index += plane_count;

            // `XYZCT`: Z fastest, then C, then T. Matches the DimensionOrder
            // the XML declares and the index arithmetic the reader applies.
            for t in 0..base.timepoints {
                for c in 0..eff_c {
                    for z in 0..base.depth {
                        let addr = PlaneAddr { t, c, z, samples };
                        let is_first = chain.is_empty();
                        let base_um = if pi == 0 { physical_size(src) } else { None };
                        let ifd =
                            self.write_plane(&mut w, pyramid, plan, addr, tile, is_first, base_um)?;
                        chain.push(ifd);
                    }
                }
            }
        }

        let (first_at, first_entries) = chain
            .first()
            .cloned()
            .ok_or_else(|| Error::InvalidFormat("ome-tiff write: nothing to write".into()))?;

        // The document describes every image, so it can only be built now -
        // long after the first IFD was written. Append it and repoint that
        // IFD's `ImageDescription` entry at it.
        let xml = ome_out::build(
            &xml_images,
            opts.detail,
            objective_power(src, opts.detail),
        );
        let mut xml_bytes = xml.into_bytes();
        xml_bytes.push(0);
        let xml_at = w.write_block(&xml_bytes)?;
        let entry = first_entries
            .iter()
            .find(|p| p.tag == tags::IMAGE_DESCRIPTION)
            .ok_or_else(|| {
                Error::InvalidFormat(
                    "ome-tiff write: first IFD has no ImageDescription slot".into(),
                )
            })?;
        w.patch_entry(first_at, entry.index, xml_bytes.len() as u64, xml_at)?;

        for i in 0..chain.len().saturating_sub(1) {
            let (at, entries) = &chain[i];
            w.patch_next(*at, entries.len() as u64, chain[i + 1].0)?;
        }
        w.finish(first_at)?;
        Ok(WriteReport::default())
    }
}

impl OmeTiffWriter {
    /// Write one plane, meaning every level's tiles, then the reduced levels'
    /// IFDs, then the base IFD that names them.
    ///
    /// Returns the base IFD's `(offset, entry placements)`.
    #[allow(clippy::too_many_arguments)]
    fn write_plane(
        &self,
        w: &mut TiffWriter,
        pyramid: &petunia_core::Image,
        plan: &petunia_core::ImagePlan,
        addr: PlaneAddr,
        tile: (u32, u32),
        first_ifd: bool,
        base_um: Option<[f64; 2]>,
    ) -> Result<(u64, Vec<tiff_out::EntryPlacement>)> {
        let samples = addr.samples.max(1);
        let mut written: Vec<WrittenLevel> = plan
            .levels
            .iter()
            .map(|level| WrittenLevel {
                shape: level.shape,
                tile: level_tile(tile, level.shape, samples),
                offsets: Vec::new(),
                byte_counts: Vec::new(),
            })
            .collect();

        // A level read from the source, and the levels downsampled from it
        // one after another, are written together a band of rows at a time:
        // the band's tiles are encoded, and the band goes down through a
        // stage a level that turns it into rows of the level below. So what
        // is held is a band and the few rows each stage is waiting on, not a
        // level, however large the slide. A TIFF's tiles may lie in any
        // order, so the levels' tiles interleave in the file as they are made.
        let mut li = 0;
        while li < plan.levels.len() {
            let LevelSource::Source(k) = plan.levels[li].from else {
                return Err(Error::InvalidFormat("ome-tiff write: a downsampled level has no level above it".into()));
            };
            let head = plan.levels[li].shape;
            let mut stages = Vec::new();
            let mut above = (head.width, head.height);
            let mut end = li + 1;
            while let Some(LevelSource::Downsample { factors, method }) = plan.levels.get(end).map(|l| l.from) {
                let stage = Stage::new(above, factors, method, samples, head.sample_type, written[end].tile.1)?;
                above = (stage.out_w, stage.out_h);
                stages.push(stage);
                end += 1;
            }
            let band = band_rows(head, samples, written[li].tile.1);
            let mut y0 = 0;
            while y0 < head.height {
                let y1 = (y0 + band).min(head.height);
                let mut strips = vec![read_rows(pyramid, k, addr, head, y0, y1)?];
                self.encode_strip(w, &strips[0], &mut written[li])?;
                for (s, stage) in stages.iter_mut().enumerate() {
                    let mut made = Vec::new();
                    for strip in strips {
                        made.extend(stage.push(strip)?);
                    }
                    for strip in &made {
                        self.encode_strip(w, strip, &mut written[li + 1 + s])?;
                    }
                    strips = made;
                }
                y0 = y1;
            }
            li = end;
        }

        // Reduced levels first: the base IFD's SubIFDs array has to name them.
        let base_width = written[0].shape.width as f64;
        let mut sub_offsets = Vec::with_capacity(written.len().saturating_sub(1));
        for lv in written.iter().skip(1) {
            let um = level_um(base_um, base_width, lv.shape.width);
            let mut fields = self.level_fields(lv, addr, pyramid, true, um);
            let (at, _) = w.write_ifd(&mut fields, 0)?;
            sub_offsets.push(at);
        }

        let base = &written[0];
        let mut fields = self.level_fields(base, addr, pyramid, false, base_um);
        if !sub_offsets.is_empty() {
            fields.push(Field::ifd8(tags::SUB_IFDS, &sub_offsets));
        }
        if let Some(icc) = pyramid.icc_profile() {
            fields.push(Field::undefined(tags::INTER_COLOR_PROFILE, icc));
        }
        if first_ifd {
            // A placeholder: the real document is appended and this entry
            // repointed once every image's geometry is known.
            fields.push(Field::ascii(tags::IMAGE_DESCRIPTION, ""));
            fields.push(Field::ascii(tags::SOFTWARE, "petunia"));
        }
        w.write_ifd(&mut fields, 0)
    }

    /// The tags shared by every level IFD.
    fn level_fields(
        &self,
        lv: &WrittenLevel,
        addr: PlaneAddr,
        pyramid: &petunia_core::Image,
        reduced: bool,
        um: Option<[f64; 2]>,
    ) -> Vec<Field> {
        let s = lv.shape.sample_type;
        let bits = (s.bytes() * 8) as u16;
        let samples = addr.samples.max(1);
        let photometric = match pyramid.desc().photometric {
            Photometric::Rgb | Photometric::Rgba if samples >= 3 => 2,
            // Everything else is a single-sample plane: min-is-black, which is
            // what a fluorescence or grayscale channel means.
            _ => 1,
        };
        let mut fields = vec![
            Field::long(tags::NEW_SUBFILE_TYPE, &[if reduced { 1 } else { 0 }]),
            Field::long(tags::IMAGE_WIDTH, &[lv.shape.width]),
            Field::long(tags::IMAGE_LENGTH, &[lv.shape.height]),
            Field::short(tags::BITS_PER_SAMPLE, &vec![bits; samples as usize]),
            Field::short(tags::COMPRESSION, &[self.encode.compression.tag()]),
            Field::short(tags::PHOTOMETRIC, &[photometric]),
            Field::short(tags::SAMPLES_PER_PIXEL, &[samples as u16]),
            Field::short(tags::PLANAR_CONFIGURATION, &[1]),
            Field::long(tags::TILE_WIDTH, &[lv.tile.0]),
            Field::long(tags::TILE_LENGTH, &[lv.tile.1]),
            Field::long8(tags::TILE_OFFSETS, &lv.offsets),
            Field::long8(tags::TILE_BYTE_COUNTS, &lv.byte_counts),
            Field::short(
                tags::SAMPLE_FORMAT,
                &vec![sample_format(s); samples as usize],
            ),
        ];
        // A page says what each sample past those of its colour is. The
        // fourth of a colour image is its alpha, which is not multiplied
        // into the colour, and any after it are unspecified.
        if photometric == 2 && samples > 3 {
            let mut extra = vec![0u16; samples as usize - 3];
            if pyramid.desc().photometric == Photometric::Rgba {
                extra[0] = 2;
            }
            fields.push(Field::short(tags::EXTRA_SAMPLES, &extra));
        }
        // Baseline TIFF resolution tags alongside the OME-XML physical size.
        // Redundant for a reader that parses the XML, but they are what a plain
        // TIFF viewer or an image-analysis tool with no OME support reads, and
        // a converted slide that measures nothing in those tools is a
        // conversion that lost something.
        if let Some([y_um, x_um]) = um
            && let (Some(x), Some(y)) = (px_per_cm(x_um), px_per_cm(y_um))
        {
            fields.push(Field::rational(tags::X_RESOLUTION, x.0, x.1));
            fields.push(Field::rational(tags::Y_RESOLUTION, y.0, y.1));
            // 3 = centimeter. Micrometers have no TIFF unit code, so
            // pixels-per-cm is the standard way to say a microscopy scale.
            fields.push(Field::short(tags::RESOLUTION_UNIT, &[3]));
        }
        fields
    }

    /// Encode the tiles of `strip`, whole rows of a level starting on a tile
    /// row, and append them to `level` in row-major order.
    ///
    /// The tiles are cut and compressed on every thread the caller has, and
    /// written in order after. TIFF tiles are always full-size, so one at the
    /// right or bottom edge is padded with zeros.
    fn encode_strip(&self, w: &mut TiffWriter, strip: &Array, level: &mut WrittenLevel) -> Result<()> {
        let (tw, th) = (level.tile.0 as usize, level.tile.1 as usize);
        let (width, height) = (strip.width() as usize, strip.height() as usize);
        let cols = width.div_ceil(tw);
        let px = strip.channels() as usize * strip.sample_type().bytes();
        // A tile is one buffer, so its bytes must be a size a buffer can have.
        if tw.checked_mul(th).and_then(|n| n.checked_mul(px)).is_none_or(|n| n > isize::MAX as usize) {
            return Err(too_large(level.tile));
        }
        let pixels = strip.as_slice();
        let threads = petunia_core::concurrency::inner_parallelism();
        let encoded = petunia_kernels::pool::map_units(cols * height.div_ceil(th), threads, |i| {
            let buf = cut_tile(pixels, (width, height), px, ((i % cols) * tw, (i / cols) * th), (tw, th));
            // The tiles share the threads; each is compressed on one. A
            // tile stored as it is comes back borrowed, and is `buf` itself.
            let packed = petunia_core::concurrency::pin(1, || {
                self.encode.compression.encode(&buf, self.encode.level).map(|tile| match tile {
                    std::borrow::Cow::Owned(tile) => Some(tile),
                    std::borrow::Cow::Borrowed(_) => None,
                })
            });
            packed.map(|tile| tile.unwrap_or(buf))
        });
        for tile in encoded {
            let tile = tile?;
            level.offsets.push(w.write_block(&tile)?);
            level.byte_counts.push(tile.len() as u64);
        }
        Ok(())
    }
}

/// The full-size tile at `(x0, y0)` of `width` x `height` pixels of `px`
/// bytes each: the pixels of them it covers, and zeros where it runs past
/// their right or bottom edge.
fn cut_tile(pixels: &[u8], (width, height): (usize, usize), px: usize, (x0, y0): (usize, usize), (tw, th): (usize, usize)) -> Vec<u8> {
    let run = (width - x0).min(tw) * px;
    let mut tile = vec![0u8; tw * th * px];
    for (row, y) in (y0..(y0 + th).min(height)).enumerate() {
        let at = (y * width + x0) * px;
        tile[row * tw * px..][..run].copy_from_slice(&pixels[at..at + run]);
    }
    tile
}

/// A tile side as TIFF wants it, a multiple of 16 and at least 16. A side
/// with no multiple of 16 at or above it in 32 bits is an error.
fn round_tile(n: u32) -> Result<u32> {
    n.max(16).checked_next_multiple_of(16).ok_or_else(|| too_large((n, n)))
}

/// The pixels of one tile a level is given whatever its size, 256 MiB, which
/// is a tile of 8192 x 8192 pixels of four bytes.
const TILE_BYTES: u64 = 256 << 20;

/// The tile size a level is written with. That is the one `asked` for, already
/// rounded to multiples of 16. For a tile over [`TILE_BYTES`] each side of it
/// is no longer than the level needs.
fn level_tile(asked: (u32, u32), level: LevelShape, samples: u32) -> (u32, u32) {
    let pixel = u64::from(samples) * level.sample_type.bytes() as u64;
    if (u64::from(asked.0) * u64::from(asked.1)).saturating_mul(pixel) <= TILE_BYTES {
        return asked;
    }
    let cut = |side: u32, level: u32| round_tile(level).map_or(side, |all| side.min(all));
    (cut(asked.0, level.width), cut(asked.1, level.height))
}

fn too_large(tile: (u32, u32)) -> Error {
    Error::InvalidOperation {
        operation: "ome-tiff write",
        reason: format!("a tile of {}x{} pixels is larger than a TIFF tile can be", tile.0, tile.1),
    }
}

fn image_of(src: &petunia_core::Scan, idx: usize) -> Result<&petunia_core::Image> {
    src.image(idx).ok_or(Error::OutOfBounds {
        axis: "image",
        index: idx as u32,
        bound: src.images().len() as u32,
    })
}


/// Samples packed into one IFD, which is every channel for an interleaved
/// colour image and one for planar channels.
fn samples_per_ifd(pyramid: &petunia_core::Image, total_c: u32) -> u32 {
    match pyramid.desc().photometric {
        Photometric::Rgb | Photometric::Rgba => total_c.max(1),
        _ => 1,
    }
}

/// A name for an image the source did not name.
///
/// OME-XML has no role attribute, so the name is the only place the fact
/// survives at all, and it survives as a name. [`crate::scan`] tags every
/// series `Pyramid`, so a role written here does not read back as one.
fn default_name(role: ImageRole) -> Option<String> {
    match role {
        ImageRole::Pyramid => None,
        ImageRole::Label => Some("label".into()),
        ImageRole::Macro => Some("macro".into()),
        ImageRole::Thumbnail => Some("thumbnail".into()),
    }
}

fn physical_size(src: &petunia_core::Scan) -> Option<[f64; 2]> {
    let p = src.metadata();
    match (p.mpp_y(), p.mpp_x()) {
        (Some(y), Some(x)) => Some([y, x]),
        (Some(y), None) => Some([y, y]),
        (None, Some(x)) => Some([x, x]),
        (None, None) => None,
    }
}

fn objective_power(src: &petunia_core::Scan, detail: MetadataDetail) -> Option<f64> {
    if detail == MetadataDetail::Minimal {
        return None;
    }
    src.metadata().objective_power()
}

/// The rows of a level read and encoded at a time: whole tile rows, about
/// [`BAND_BYTES`] of pixels, and at least one tile row.
fn band_rows(shape: LevelShape, samples: u32, tile_h: u32) -> u32 {
    let row = u64::from(shape.width) * u64::from(samples) * shape.sample_type.bytes() as u64;
    let tile_rows = (BAND_BYTES / (row * u64::from(tile_h)).max(1)).clamp(1, u64::from(u32::MAX / tile_h.max(1)));
    tile_rows as u32 * tile_h
}

/// The pixels a band holds, about: 64 MiB, which keeps a write's memory in
/// the low hundreds of megabytes whatever the slide's size.
const BAND_BYTES: u64 = 64 << 20;

/// One downsampled level being made from the rows of the level above, as
/// they arrive.
///
/// The rows come out exactly as a resample of the whole level would give
/// them, since the weights are the whole level's. Only the rows of the level
/// above that a row still to come needs are held.
struct Stage {
    plan: petunia_core::ResamplePlan,
    scratch: petunia_core::Scratch,
    /// The rows held of the level above, from row `held_from` on.
    held: Vec<u8>,
    held_from: u32,
    /// The rows of the level above pushed so far.
    pushed: u32,
    /// The next row of this level to make.
    next: u32,
    in_w: u32,
    out_w: u32,
    out_h: u32,
    samples: u32,
    sample_type: SampleType,
    /// The rows made at a time: a tile row, or what is left at the bottom.
    tile_h: u32,
}

impl Stage {
    fn new(above: (u32, u32), factors: (u32, u32), method: Downsample, samples: u32, sample_type: SampleType, tile_h: u32) -> Result<Self> {
        let filter = match method {
            Downsample::Area => Filter::Box,
            Downsample::Point => Filter::Nearest,
        };
        let out_w = u64::from(above.0).div_ceil(u64::from(factors.1.max(1))).max(1) as u32;
        let out_h = u64::from(above.1).div_ceil(u64::from(factors.0.max(1))).max(1) as u32;
        Ok(Stage {
            plan: petunia_core::ResamplePlan::new(above, (out_w, out_h), filter)?,
            scratch: petunia_core::Scratch::new(),
            held: Vec::new(),
            held_from: 0,
            pushed: 0,
            next: 0,
            in_w: above.0,
            out_w,
            out_h,
            samples,
            sample_type,
            tile_h,
        })
    }

    /// The source rows the rows `d0..d1` of this level are made from.
    fn needs(&self, d0: u32, d1: u32) -> (u32, u32) {
        let src = self.plan.src_rect(petunia_core::LevelRect::new(0, d0, self.out_w, d1));
        (src.y0, src.y1)
    }

    /// Take `strip`, the next rows of the level above, and return the rows
    /// of this level they complete: whole tile rows, in strips, and at the
    /// last strip every row left.
    fn push(&mut self, strip: Array) -> Result<Vec<Array>> {
        self.pushed += strip.height();
        if self.held.is_empty() {
            self.held = strip.into_vec();
        } else {
            self.held.extend_from_slice(strip.as_slice());
        }
        let row = self.in_w as usize * self.samples as usize * self.sample_type.bytes();
        let mut made = Vec::new();
        while self.next < self.out_h {
            // As many tile rows as the rows pushed so far complete.
            let mut d1 = self.next;
            loop {
                let more = (d1 + self.tile_h).min(self.out_h);
                if more == d1 || self.needs(self.next, more).1 > self.pushed {
                    break;
                }
                d1 = more;
            }
            if d1 == self.next {
                break;
            }
            let shape = [1, 1, self.pushed - self.held_from, self.in_w, self.samples];
            let above = Array::from_raw(std::mem::take(&mut self.held), shape, petunia_core::ChannelStorage::Interleaved, self.sample_type)?;
            let dst = petunia_core::LevelRect::new(0, self.next, self.out_w, d1);
            let rows = self.plan.resample_rect(&above, (0, self.held_from), dst, &mut self.scratch);
            self.held = above.into_vec();
            made.push(rows?);
            self.next = d1;
            // The rows above that no row still to come needs go.
            let keep = if self.next < self.out_h { self.needs(self.next, self.next + 1).0 } else { self.pushed };
            let gone = keep.clamp(self.held_from, self.pushed) - self.held_from;
            self.held.drain(..gone as usize * row);
            self.held_from += gone;
        }
        Ok(made)
    }
}

/// Rows `y0..y1` of one plane of one level, the whole width, interleaved,
/// which is what the TIFF encoder wants.
///
/// The level's rows are projected back into slide space because `Region` is
/// level-0 by definition, and `level_to_base` is the exact inverse of the
/// mapping applied on the way in.
fn read_rows(image: &petunia_core::Image, level: usize, addr: PlaneAddr, shape: LevelShape, y0: u32, y1: u32) -> Result<Array> {
    let c0 = addr.c * addr.samples;
    let (bw, bh) = image.dimensions();
    image.read(
        petunia_core::Region::at(0, petunia_core::level_to_base(y0, shape.height, bh))
            .to(
                petunia_core::level_to_base(shape.width, shape.width, bw),
                petunia_core::level_to_base(y1, shape.height, bh),
            )
            .level(level)
            .plane(Plane { t: addr.t, z: addr.z })
            .c(c0..c0 + addr.samples)
            .interleaved(),
    )
}

/// The physical pixel size of a reduced level, scaled from level 0's by the
/// width ratio.
///
/// A pyramid downsamples in-plane, so a level-1 pixel really does cover twice
/// the tissue.
fn level_um(base: Option<[f64; 2]>, base_width: f64, width: u32) -> Option<[f64; 2]> {
    let [y, x] = base?;
    let ratio = base_width / (width.max(1) as f64);
    Some([y * ratio, x * ratio])
}

/// Micrometers per pixel as a TIFF `RATIONAL` of pixels per centimetre.
///
/// `None` for a scale that cannot be expressed, meaning zero, negative,
/// non-finite, or so fine that the numerator overflows `u32`. Emitting nothing
/// beats emitting
/// a wrapped number that reads as a confident wrong answer.
fn px_per_cm(um: f64) -> Option<(u32, u32)> {
    if !um.is_finite() || um <= 0.0 {
        return None;
    }
    const DEN: f64 = 1000.0;
    let num = (10_000.0 / um) * DEN;
    if !num.is_finite() || num < 1.0 || num > u32::MAX as f64 {
        return None;
    }
    Some((num.round() as u32, DEN as u32))
}

fn sample_format(t: SampleType) -> u16 {
    match t {
        SampleType::U8 | SampleType::U16 | SampleType::U32 => 1,
        SampleType::I8 | SampleType::I16 | SampleType::I32 => 2,
        SampleType::F32 | SampleType::F64 => 3,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_size_rounds_up_to_a_multiple_of_sixteen() {
        assert_eq!(round_tile(0).unwrap(), 16);
        assert_eq!(round_tile(500).unwrap(), 512);
        assert_eq!(round_tile(512).unwrap(), 512);
        assert_eq!(round_tile(513).unwrap(), 528);
    }

    #[test]
    fn a_tile_side_with_no_multiple_of_sixteen_above_it_is_an_error() {
        assert_eq!(round_tile(u32::MAX - 15).unwrap(), u32::MAX - 15);
        assert!(matches!(round_tile(u32::MAX - 14), Err(Error::InvalidOperation { .. })));
        assert!(matches!(round_tile(u32::MAX), Err(Error::InvalidOperation { .. })));
    }

    #[test]
    fn a_tile_of_a_usual_size_is_as_it_was_asked_for() {
        let level = |width, height, sample_type| LevelShape { timepoints: 1, channels: 3, depth: 1, height, width, sample_type };
        let small = level(40, 24, SampleType::U8);
        // 8192 x 8192 x 4 bytes is the bound itself.
        for (side, samples) in [(16, 3), (512, 3), (4096, 3), (8192, 3), (8192, 4)] {
            assert_eq!(level_tile((side, side), small, samples), (side, side), "{side} x {samples}");
        }
        assert_eq!(level_tile((8208, 8192), small, 4), (48, 32));
        assert_eq!(level_tile((8192, 8192), level(40, 24, SampleType::U16), 3), (48, 32));
        // A level the tile lies inside of keeps it, whatever it takes.
        assert_eq!(level_tile((20_000, 20_000), level(30_000, 25_000, SampleType::U8), 3), (20_000, 20_000));
        assert_eq!(level_tile((20_000, 20_000), level(30_000, 5_000, SampleType::U8), 3), (20_000, 5_008));
        // The largest level there can be has no multiple of 16 above it.
        assert_eq!(level_tile((u32::MAX - 15, 16), level(u32::MAX, 1, SampleType::F64), 4), (u32::MAX - 15, 16));
    }

    #[test]
    fn resolution_tags_convert_microns_to_pixels_per_centimetre() {
        // 0.5 um/px = 20000 px/cm.
        let (num, den) = px_per_cm(0.5).expect("expressible");
        assert_eq!(num as f64 / den as f64, 20_000.0);
        // A scale that cannot be expressed must produce no tag at all rather
        // than a wrapped one.
        assert_eq!(px_per_cm(0.0), None);
        assert_eq!(px_per_cm(-1.0), None);
        assert_eq!(px_per_cm(f64::NAN), None);
    }

    #[test]
    fn a_reduced_level_reports_a_coarser_pixel() {
        let um = level_um(Some([0.5, 0.25]), 1024.0, 256).expect("scaled");
        assert_eq!(um, [2.0, 1.0]);
    }

    #[test]
    fn sample_formats_match_the_tiff_vocabulary() {
        assert_eq!(sample_format(SampleType::U16), 1);
        assert_eq!(sample_format(SampleType::I16), 2);
        assert_eq!(sample_format(SampleType::F32), 3);
    }

    #[test]
    fn only_ome_tiff_extensions_are_claimed() {
        assert!(OmeTiffWriter::for_path(Path::new("a.ome.tiff")).is_some());
        assert!(OmeTiffWriter::for_path(Path::new("A.OME.TIF")).is_some());
        // A bare `.tiff` is ambiguous - it could mean a generic TIFF - so the
        // writer does not decide for the caller.
        assert!(OmeTiffWriter::for_path(Path::new("a.tiff")).is_none());
        assert!(OmeTiffWriter::for_path(Path::new("a.ome.zarr")).is_none());
    }

    /// An edge tile is padded to the full tile size, and the pad must be zero
    /// rather than whatever the previous tile left behind.
    #[test]
    fn an_edge_tile_is_padded_not_truncated() {
        // Three pixels by two, RGB, cut as a 4 x 4 tile.
        let buf = cut_tile(&[9u8; 3 * 2 * 3], (3, 2), 3, (0, 0), (4, 4));
        // Row 0 holds three real pixels then one padded one.
        assert_eq!(&buf[0..9], &[9u8; 9]);
        assert_eq!(&buf[9..12], &[0u8; 3]);
        // Rows 2 and 3 are entirely pad.
        assert!(buf[24..].iter().all(|&b| b == 0));
        // A tile further in takes its own pixels: 5 x 3 grey, the tile at (4, 2).
        let grey: Vec<u8> = (0..15).collect();
        assert_eq!(cut_tile(&grey, (5, 3), 1, (4, 2), (2, 2)), [14, 0, 0, 0]);
    }

    /// A level made a band at a time through a stage is the level a resample
    /// of the whole plane gives, for both methods, whatever rows the bands
    /// hold, and the stage keeps only the rows it still needs.
    #[test]
    fn a_stage_makes_the_rows_a_whole_resample_does() {
        let (w, h) = (53u32, 211u32);
        let pixels: Vec<u8> = (0..w * h * 3).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let whole = Array::from_raw(pixels.clone(), [1, 1, h, w, 3], petunia_core::ChannelStorage::Interleaved, SampleType::U8).unwrap();
        for method in [Downsample::Area, Downsample::Point] {
            for factors in [(2, 2), (3, 2), (4, 4)] {
                for band in [1u32, 7, 16, 64, 500] {
                    let mut stage = Stage::new((w, h), factors, method, 3, SampleType::U8, 16).unwrap();
                    let filter = if method == Downsample::Area { Filter::Box } else { Filter::Nearest };
                    let want = petunia_core::resize(&whole, (stage.out_w, stage.out_h), filter).unwrap();
                    let (mut got, mut most_held) = (Vec::new(), 0);
                    let mut y0 = 0;
                    while y0 < h {
                        let y1 = (y0 + band).min(h);
                        let rows = pixels[(y0 * w * 3) as usize..(y1 * w * 3) as usize].to_vec();
                        let strip = Array::from_raw(rows, [1, 1, y1 - y0, w, 3], petunia_core::ChannelStorage::Interleaved, SampleType::U8).unwrap();
                        for made in stage.push(strip).unwrap() {
                            assert_eq!(made.width(), stage.out_w);
                            got.extend_from_slice(made.as_slice());
                        }
                        most_held = most_held.max(stage.held.len());
                        y0 = y1;
                    }
                    assert_eq!(got, want.as_slice(), "{method:?} {factors:?} in bands of {band}");
                    // A band and the rows a tile row of output needs, at the most.
                    let bound = (band.min(h) + (16 + 2) * factors.0) * w * 3;
                    assert!(most_held <= bound as usize, "{method:?} {factors:?} band {band}: held {most_held} bytes");
                }
            }
        }
    }

    /// A page of colour with a fourth sample says what that sample is, as a
    /// page must of every sample past those its colour needs, and a page of
    /// three says nothing.
    #[test]
    fn a_page_says_what_its_fourth_sample_is() {
        let dir = std::env::temp_dir().join(format!("petunia-ome-tiff-extra-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (channels, extra) in [(4u32, Some(vec![2u64])), (3, None), (1, None)] {
            let pixels: Vec<u8> = (0..40 * 24 * channels).map(|i| (i * 7 + i / 5) as u8).collect();
            let array = Array::from_raw(pixels.clone(), [1, 1, 24, 40, channels], petunia_core::ChannelStorage::Interleaved, SampleType::U8).unwrap();
            let scan = petunia_core::Scan::from_array(array, petunia_core::Metadata::new());
            let path = dir.join(format!("{channels}.ome.tiff"));
            OmeTiffWriter::default().write(&scan, &path, &WriteOptions::default()).unwrap();

            let (reader, ifds) = crate::tiff::TiffReader::open(&path).unwrap();
            let mut pages = 0;
            for ifd in ifds.iter().filter(|ifd| ifd.get(256).is_some()) {
                let samples = reader.entry_scalar_u32(ifd.get(277).unwrap()).unwrap();
                assert_eq!(samples, channels);
                let said = ifd.get(338).map(|e| reader.entry_u64(e).unwrap());
                assert_eq!(said, extra, "{channels} samples");
                pages += 1;
            }
            assert!(pages > 0);
            // And the file reads back as what was written.
            let back = crate::Scan::open(&path).unwrap().to_scan();
            let image = back.default_image().unwrap();
            assert_eq!(image.level_info(0).unwrap().photometric, Photometric::from_samples(channels));
            let got = image.read(petunia_core::Region::all().level(0).interleaved()).unwrap();
            assert!(got.as_slice() == pixels, "{channels} samples");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A tile side with no multiple of 16 above it is refused, and nothing is
    /// left behind under the name asked for.
    #[test]
    fn a_tile_side_no_tiff_can_state_is_refused() {
        let dir = std::env::temp_dir().join(format!("petunia-ome-tiff-tile-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let array = Array::from_raw(vec![7u8; 40 * 24 * 3], [1, 1, 24, 40, 3], petunia_core::ChannelStorage::Interleaved, SampleType::U8).unwrap();
        let scan = petunia_core::Scan::from_array(array, petunia_core::Metadata::new());
        let path = dir.join("a.ome.tiff");
        let writer = OmeTiffWriter::default().with_encoding(TiffEncodeOptions { tile: (u32::MAX, u32::MAX), ..TiffEncodeOptions::default() });
        let refused = writer.write(&scan, &path, &WriteOptions::default());
        assert!(matches!(refused, Err(Error::InvalidOperation { .. })));
        assert!(!path.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A tile far larger than the image is cut to each level, so that it takes
    /// the memory of the level and not of the size asked for, and the levels
    /// read back as they were.
    #[test]
    fn a_tile_far_larger_than_the_image_is_cut_to_each_level() {
        let dir = std::env::temp_dir().join(format!("petunia-ome-tiff-cut-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (w, h) = (300u32, 200u32);
        let pixels: Vec<u8> = (0..w * h * 3).map(|i| (i * 7 + i / 5) as u8).collect();
        let array = Array::from_raw(pixels.clone(), [1, 1, h, w, 3], petunia_core::ChannelStorage::Interleaved, SampleType::U8).unwrap();
        let scan = petunia_core::Scan::from_array(array, petunia_core::Metadata::new());
        let levels = WriteOptions { levels: petunia_core::LevelPolicy::Rebuild(3), ..WriteOptions::default() };
        let write = |name: &str, tile| {
            let path = dir.join(name);
            let writer = OmeTiffWriter::default().with_encoding(TiffEncodeOptions { tile, ..TiffEncodeOptions::default() });
            writer.write(&scan, &path, &levels).unwrap();
            crate::Scan::open(&path).unwrap().to_scan()
        };
        let plain = write("plain.ome.tiff", (512, 512));
        for (name, tile, want) in [
            ("square", (20_000, 20_000), [(304, 208), (160, 112), (80, 64)]),
            ("huge", (100_000, 100_000), [(304, 208), (160, 112), (80, 64)]),
            ("largest", (u32::MAX - 15, u32::MAX - 15), [(304, 208), (160, 112), (80, 64)]),
            // A side that fits the level is as it was asked for.
            ("tall", (64, 10_000_000), [(64, 208), (64, 112), (64, 64)]),
        ] {
            let scan = write(&format!("{name}.ome.tiff"), tile);
            let (image, other) = (scan.default_image().unwrap(), plain.default_image().unwrap());
            for (k, want) in want.into_iter().enumerate() {
                let info = image.level_info(k).unwrap();
                assert_eq!((info.tile_width, info.tile_height), want, "{name}, level {k}");
                let read = |image: &petunia_core::Image| image.read(petunia_core::Region::all().level(k).interleaved()).unwrap();
                assert!(read(image).as_slice() == read(other).as_slice(), "{name}, level {k}");
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
