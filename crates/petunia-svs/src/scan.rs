// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! [`Scan`], the opened SVS file.
//!
//! It builds a [`petunia_core::Scan`] with one [`ImageRole::Pyramid`] entry for
//! the main tile pyramid, plus role-tagged single-level pyramids for any label,
//! macro or thumbnail associated images Aperio stored.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use petunia_core::{Array, Axes, ChannelStorage, Error, ImageDesc, ImageRole, Photometric, Metadata, Result, SampleType, Source, metadata};
use petunia_core::ImageParts;
use petunia_core::concurrency::{inner_parallelism, pin};

use crate::aperio::Parsed;
use crate::level::{AssociatedLevel, Level};
use crate::tiff::{Ifd, TiffReader, tags};

/// An opened Aperio SVS whole-slide image.
///
/// One opened SVS holding the main tile pyramid as `images()[0]` plus any
/// label / macro / thumbnail associated images as later entries with the
/// appropriate [`ImageRole`].
pub struct Scan {
    source: Arc<dyn Source>,
    main: MainPyramid,
    associated: Vec<AssociatedPyramid>,
    properties: Metadata,
    raw_description: String,
    total_ifds: usize,
    /// The slide's own path, beside which its annotations are.
    path: Option<PathBuf>,
}

struct MainPyramid {
    desc: ImageDesc,
    levels: Vec<Arc<Level>>,
    /// Embedded ICC profile from the base IFD (tag 34675), if present.
    icc: Option<petunia_core::IccProfile>,
}

struct AssociatedPyramid {
    desc: ImageDesc,
    level: Arc<AssociatedLevel>,
}

/// Everything the decode path needs to turn an associated IFD back into pixels,
/// meaning compression, samples and bits, strip geometry, and the `JPEGTables`
/// prefix with its trailing EOI stripped when present.
#[derive(Clone)]
struct AssociatedSource {
    compression: u16,
    samples_per_pixel: u8,
    bits_per_sample: u8,
    width: u32,
    height: u32,
    strip_offsets: Vec<u64>,
    strip_byte_counts: Vec<u64>,
    jpeg_tables_prefix: Vec<u8>,
    /// How its JPEG strips become RGB, from the IFD's photometric tag.
    jpeg_channels: petunia_codec::jpeg::Channels,
}

impl Scan {
    /// Open and parse an SVS file from disk.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        Ok(Self::from_source(petunia_core::source::open_file(path)?)?.at_path(path))
    }

    /// The same slide as the file at `path`, for one opened from a source.
    ///
    /// A slide's annotations are in a file beside it, named after it, so a
    /// slide without a path has none.
    pub fn at_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.path = Some(path.into());
        self
    }

    /// Parse an SVS slide over an already-open [`Source`], such as an in-memory
    /// buffer, a positioned-read file handle, or any other byte range provider.
    ///
    /// [`Scan::open`] is this over the file ([`petunia_core::source::open_file`]).
    pub fn from_source(source: Arc<dyn Source>) -> Result<Self> {
        let (reader, ifds) = TiffReader::from_source(Arc::clone(&source))?;

        let mut levels: Vec<Level> = Vec::new();
        let mut assoc_meta: Vec<(String, AssociatedSource)> = Vec::new();
        let mut raw_description = String::new();
        let mut icc: Option<petunia_core::IccProfile> = None;
        let mut seen_non_tiled = 0usize;

        for (idx, ifd) in ifds.iter().enumerate() {
            let description = ifd
                .get(tags::IMAGE_DESCRIPTION)
                .map(|e| reader.entry_ascii(e))
                .transpose()?
                .unwrap_or_default();
            if idx == 0 {
                raw_description = description.clone();
                // Aperio embeds the slide's ICC profile in the base IFD.
                icc = ifd
                    .get(tags::INTER_COLOR_PROFILE)
                    .map(|e| reader.entry_profile(e))
                    .transpose()?;
            }

            if ifd.get(tags::TILE_WIDTH).is_some() {
                let level = Level::from_ifd(Arc::clone(&source), &reader, ifd)?;
                levels.push(level);
            } else {
                let name = classify_associated(&description, seen_non_tiled);
                let assoc = parse_associated_source(&reader, ifd)?;
                assoc_meta.push((name, assoc));
                seen_non_tiled += 1;
            }
        }

        levels.sort_by_key(|l| std::cmp::Reverse(l.info().width));
        if let Some(base_w) = levels.first().map(|l| l.info().width as f64) {
            for l in &mut levels {
                l.set_downsample(base_w / l.info().width as f64);
            }
        }
        // Shared only once every level is final: `Scan::level_backend` hands
        // these out as `Arc<dyn LevelBackend>`, and the downsample fixup above
        // needs `&mut`.
        let levels: Vec<Arc<Level>> = levels.into_iter().map(Arc::new).collect();

        let properties = build_properties(&raw_description);

        // --- Build ImageDescs ---
        let mut image_descs: Vec<ImageDesc> = Vec::with_capacity(1 + assoc_meta.len());
        let main_desc = if let Some(top) = levels.first() {
            let info = top.info();
            ImageDesc {
                role: ImageRole::Pyramid,
                name: None,
                base_dimensions: (info.width, info.height),
                level_count: levels.len(),
                sample_type: info.sample_type,
                channel_storage: info.channel_storage,
                photometric: info.photometric,
                axes: info.axes,
            }
        } else {
            return Err(Error::InvalidFormat(
                "SVS file has no tiled pyramid IFDs".into(),
            ));
        };
        image_descs.push(main_desc.clone());

        // --- Build associated pyramids ---
        let mut associated: Vec<AssociatedPyramid> = Vec::with_capacity(assoc_meta.len());
        for (name, src) in &assoc_meta {
            let (sample_type, channels) = sample_layout(src.samples_per_pixel, src.bits_per_sample)?;
            let role = match name.as_str() {
                "label" => ImageRole::Label,
                "macro" => ImageRole::Macro,
                "thumbnail" => ImageRole::Thumbnail,
                _ => ImageRole::Thumbnail,
            };
            let desc = ImageDesc {
                role,
                name: Some(name.clone()),
                base_dimensions: (src.width, src.height),
                level_count: 1,
                sample_type,
                channel_storage: ChannelStorage::Interleaved,
                photometric: Photometric::from_samples(channels),
                axes: Axes { c: petunia_core::AxisExtent::of(channels), ..Axes::default() },
            };
            image_descs.push(desc.clone());

            let source_clone = Arc::clone(&source);
            let src_clone = src.clone();
            let width = src.width;
            let height = src.height;
            let decoder = Box::new(move || {
                decode_associated_source(&*source_clone, width, height, &src_clone)
            });
            let level = AssociatedLevel::new(width, height, sample_type, channels, decoder);
            associated.push(AssociatedPyramid { desc, level: Arc::new(level) });
        }

        let main = MainPyramid { desc: main_desc, levels, icc };

        Ok(Scan {
            source,
            total_ifds: ifds.len(),
            main,
            associated,
            properties,
            raw_description,
            path: None,
        })
    }

    /// Raw `ImageDescription` tag of the base-level IFD, as written by the scanner.
    pub fn raw_description(&self) -> &str {
        &self.raw_description
    }

    /// Total number of TIFF IFDs in the file (pyramid + associated).
    pub fn ifd_count(&self) -> usize {
        self.total_ifds
    }

    /// Size of the underlying source, in bytes.
    pub fn file_len(&self) -> u64 {
        self.source.len()
    }
}

impl Scan {
    /// This parse, as the user-facing [`petunia_core::Scan`].
    ///
    /// This borrows rather than consumes. Every level is an `Arc`, so the call
    /// is a handful of refcount bumps and the reader-specific accessors above
    /// stay usable afterwards.
    pub fn to_scan(&self) -> petunia_core::Scan {
        let mut images = Vec::with_capacity(1 + self.associated.len());
        images.push(ImageParts {
            desc: self.main.desc.clone(),
            levels: self
                .main
                .levels
                .iter()
                .map(|l| Arc::clone(l) as Arc<dyn petunia_core::LevelBackend>)
                .collect(),
            channels: Vec::new(),
            icc_profile: self.main.icc.clone(),
            default_plane: self.main.desc.middle_plane(),
        });
        for a in &self.associated {
            images.push(ImageParts {
                desc: a.desc.clone(),
                levels: vec![Arc::clone(&a.level) as Arc<dyn petunia_core::LevelBackend>],
                channels: Vec::new(),
                icc_profile: None,
                default_plane: a.desc.middle_plane(),
            });
        }
        let scan = petunia_core::Scan::from_parts(images, self.properties.clone(), 0);
        match self.path.clone() {
            Some(path) => scan.with_annotations(move || crate::annotations::beside(&path)),
            None => scan,
        }
    }
}

fn parse_associated_source(reader: &TiffReader, ifd: &Ifd) -> Result<AssociatedSource> {
    let width = reader.entry_scalar_u32(require(ifd, tags::IMAGE_WIDTH)?)?;
    let height = reader.entry_scalar_u32(require(ifd, tags::IMAGE_LENGTH)?)?;
    let compression = ifd
        .get(tags::COMPRESSION)
        .map(|e| reader.entry_scalar_u32(e))
        .transpose()?
        .unwrap_or(1) as u16;
    let photometric = ifd.get(tags::PHOTOMETRIC).map(|e| reader.entry_scalar_u32(e)).transpose()?.unwrap_or(2);
    let jpeg_channels = crate::level::jpeg_channels(photometric);
    let samples_per_pixel = ifd
        .get(tags::SAMPLES_PER_PIXEL)
        .map(|e| reader.entry_scalar_u32(e))
        .transpose()?
        .unwrap_or(1) as u8;
    let bits_per_sample = ifd
        .get(tags::BITS_PER_SAMPLE)
        .map(|e| reader.entry_scalar_u32(e))
        .transpose()?
        .unwrap_or(8) as u8;
    let strip_offsets = ifd
        .get(tags::STRIP_OFFSETS)
        .map(|e| reader.entry_u64(e))
        .transpose()?
        .unwrap_or_default();
    let strip_byte_counts = ifd
        .get(tags::STRIP_BYTE_COUNTS)
        .map(|e| reader.entry_u64(e))
        .transpose()?
        .unwrap_or_default();
    if strip_offsets.len() != strip_byte_counts.len() {
        return Err(Error::InvalidFormat(format!(
            "associated strip offset/count mismatch: {} offsets vs {} counts",
            strip_offsets.len(),
            strip_byte_counts.len(),
        )));
    }
    let jpeg_tables_prefix = ifd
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
    Ok(AssociatedSource {
        compression,
        samples_per_pixel,
        bits_per_sample,
        width,
        height,
        strip_offsets,
        strip_byte_counts,
        jpeg_tables_prefix,
        jpeg_channels,
    })
}

fn sample_layout(samples_per_pixel: u8, bits_per_sample: u8) -> Result<(SampleType, u32)> {
    match (samples_per_pixel, bits_per_sample) {
        (1, 8) => Ok((SampleType::U8, 1)),
        (1, 16) => Ok((SampleType::U16, 1)),
        (3, 8) => Ok((SampleType::U8, 3)),
        (4, 8) => Ok((SampleType::U8, 4)),
        (s, b) => Err(Error::UnsupportedFormat(format!(
            "associated image {s} samples x {b} bits per sample"
        ))),
    }
}

fn decode_associated_source(
    source: &dyn Source,
    width: u32,
    height: u32,
    src: &AssociatedSource,
) -> Result<Array> {
    match src.compression {
        tags::COMP_JPEG => decode_associated_jpeg(source, width, height, src),
        tags::COMP_NONE => decode_associated_uncompressed(source, width, height, src),
        tags::COMP_LZW => decode_associated_lzw(source, width, height, src),
        c => Err(Error::UnsupportedFormat(format!(
            "compression code {c} on associated image"
        ))),
    }
}

/// Each strip of an associated image as `decode` makes it, in order, decoded
/// on the threads the caller may use. The error is that of the first strip
/// that has one.
fn strips<T: Send>(source: &dyn Source, src: &AssociatedSource, decode: impl Fn(&[u8]) -> Result<T> + Sync) -> Result<Vec<T>> {
    let one = |i: usize| decode(&source.range(src.strip_offsets[i], src.strip_byte_counts[i] as usize)?);
    let n = src.strip_offsets.len();
    // One strip leaves its decode every thread.
    if n == 1 {
        return Ok(vec![one(0)?]);
    }
    petunia_kernels::pool::map_units(n, inner_parallelism(), |i| pin(1, || one(i))).into_iter().collect()
}

fn decode_associated_lzw(
    source: &dyn Source,
    width: u32,
    height: u32,
    src: &AssociatedSource,
) -> Result<Array> {
    let (sample_type, n_channels) = sample_layout(src.samples_per_pixel, src.bits_per_sample)?;
    let bpp = sample_type.bytes() * n_channels as usize;
    let expected = (width as usize * height as usize).saturating_mul(bpp);
    // Grown as the strips decode, since the header may claim any size.
    let mut out: Vec<u8> = Vec::new();
    for strip in strips(source, src, petunia_codec::lzw::decode_tiff)? {
        out.extend_from_slice(&strip);
    }
    if out.len() < expected {
        return Err(Error::InvalidFormat(format!(
            "LZW associated image decoded to {} bytes, expected at least {expected}",
            out.len()
        )));
    }
    out.truncate(expected);
    Array::from_raw(out, [1, 1, height, width, n_channels], ChannelStorage::Interleaved, sample_type)
}

fn decode_associated_jpeg(
    source: &dyn Source,
    _width: u32,
    height: u32,
    src: &AssociatedSource,
) -> Result<Array> {
    if src.strip_offsets.is_empty() {
        return Err(Error::InvalidFormat(
            "associated JPEG image has zero strips".into(),
        ));
    }
    let bands = strips(source, src, |strip| decode_strip_jpeg(strip, &src.jpeg_tables_prefix, src.jpeg_channels))?;
    let band_width = bands[0].width();
    let sample_type = bands[0].sample_type();
    let n_channels = bands[0].channels();
    let bpp = sample_type.bytes() * n_channels as usize;
    let mut total_height: u64 = 0;
    for (i, b) in bands.iter().enumerate() {
        if b.width() != band_width || b.sample_type() != sample_type || b.channels() != n_channels {
            return Err(Error::InvalidFormat(format!(
                "associated strip {i} dims {:?}/{}x{} don't match strip 0 {:?}/{}x{}",
                (b.width(), b.height()),
                b.channels(),
                b.sample_type().bytes() * 8,
                (band_width, bands[0].height()),
                n_channels,
                sample_type.bytes() * 8,
            )));
        }
        total_height += b.height() as u64;
    }
    if (total_height as u32) < height {
        return Err(Error::InvalidFormat(format!(
            "associated strips total height {total_height} < expected {height}",
        )));
    }

    let stride = band_width as usize * bpp;
    let mut out = Vec::with_capacity(height as usize * stride);
    let mut emitted: u32 = 0;
    for b in &bands {
        let band_stride = b.width() as usize * bpp;
        let take = b.height().min(height.saturating_sub(emitted));
        for row in 0..take as usize {
            let off = row * band_stride;
            out.extend_from_slice(&b.as_slice()[off..off + stride]);
        }
        emitted += take;
        if emitted >= height {
            break;
        }
    }

    Array::from_raw(out, [1, 1, height, band_width, n_channels], ChannelStorage::Interleaved, sample_type)
}

fn decode_strip_jpeg(strip: &[u8], jpeg_tables_prefix: &[u8], rgb: petunia_codec::jpeg::Channels) -> Result<Array> {
    petunia_codec::jpeg::Jpeg::new(strip, rgb, crate::level::JPEG_DIM_LIMIT).tables(jpeg_tables_prefix).decode()
}

fn decode_associated_uncompressed(
    source: &dyn Source,
    width: u32,
    height: u32,
    src: &AssociatedSource,
) -> Result<Array> {
    let (sample_type, n_channels) = sample_layout(src.samples_per_pixel, src.bits_per_sample)?;
    let bpp = sample_type.bytes() * n_channels as usize;
    let expected = (width as usize * height as usize).saturating_mul(bpp);
    let total: u64 = src.strip_byte_counts.iter().sum();
    if total as usize != expected {
        return Err(Error::InvalidFormat(format!(
            "uncompressed associated strips total {total} != expected {expected}",
        )));
    }
    let mut data = Vec::with_capacity(expected.min(source.len() as usize));
    for (&o, &n) in src.strip_offsets.iter().zip(&src.strip_byte_counts) {
        data.extend_from_slice(&source.range(o, n as usize)?);
    }
    Array::from_raw(data, [1, 1, height, width, n_channels], ChannelStorage::Interleaved, sample_type)
}

/// Classify a non-tiled IFD's role from its `ImageDescription`.
fn classify_associated(description: &str, seen: usize) -> String {
    let d = description.to_lowercase();
    if d.contains("label") {
        "label".into()
    } else if d.contains("macro") {
        "macro".into()
    } else if d.contains("thumbnail") {
        "thumbnail".into()
    } else {
        match seen {
            0 => "thumbnail".into(),
            _ => format!("associated_{seen}"),
        }
    }
}

/// Lift Aperio's `ImageDescription` payload into the shared [`Metadata`] bag.
fn build_properties(description: &str) -> Metadata {
    let parsed = Parsed::from_description(description);
    let mut p = Metadata::new();

    p.insert(metadata::VENDOR, "aperio");
    if let Some(v) = parsed.get("MPP").and_then(|s| s.parse::<f64>().ok()) {
        p.insert(metadata::MPP_X, v.to_string());
        p.insert(metadata::MPP_Y, v.to_string());
    }
    if let Some(v) = parsed.get("AppMag") {
        p.insert(metadata::OBJECTIVE_POWER, v.to_string());
    }
    if !parsed.comment.is_empty() {
        p.insert(metadata::COMMENT, &parsed.comment);
    }

    if !parsed.header.is_empty() {
        p.insert("aperio.header", &parsed.header);
    }
    for (k, v) in &parsed.fields {
        p.insert(format!("aperio.{k}"), v.clone());
    }

    p
}

fn require(ifd: &Ifd, tag: u16) -> Result<&crate::tiff::Entry> {
    ifd.get(tag)
        .ok_or_else(|| Error::MissingField(format!("tiff tag {tag}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use petunia_core::MemSource;

    /// A label's header may claim any size. One its strips do not fill is an
    /// error, with no memory set aside for the claim.
    #[test]
    fn an_associated_image_larger_than_its_strips_is_an_error() {
        let pixels: Vec<u8> = (0..12).collect();
        let decode = |compression, stored: &[u8], claimed, width, height| {
            let src = AssociatedSource {
                compression,
                samples_per_pixel: 3,
                bits_per_sample: 8,
                width,
                height,
                strip_offsets: vec![0],
                strip_byte_counts: vec![claimed],
                jpeg_tables_prefix: Vec::new(),
                jpeg_channels: petunia_codec::jpeg::Channels::Rgb,
            };
            decode_associated_source(&MemSource::new(stored.to_vec()), width, height, &src)
        };
        let lzw = petunia_codec::lzw::encode_tiff(&pixels).unwrap();
        for (compression, stored) in [(tags::COMP_LZW, &lzw), (tags::COMP_NONE, &pixels)] {
            let len = stored.len() as u64;
            assert_eq!(decode(compression, stored, len, 2, 2).unwrap().as_slice(), pixels);
            for (w, h) in [(2, 3), (1 << 20, 1 << 24), (u32::MAX, u32::MAX)] {
                assert!(decode(compression, stored, len, w, h).is_err(), "{w}x{h}");
            }
        }
        // A strip that claims every byte the size does, past the end of the file.
        assert!(decode(tags::COMP_NONE, &pixels, 3 << 44, 1 << 20, 1 << 24).is_err());
    }

    /// An image in strips is the same on any number of threads, and a strip
    /// that does not decode is an error on all of them.
    #[test]
    fn an_associated_image_in_strips_is_the_same_on_any_threads() {
        use petunia_codec::jpeg::Channels;
        let (w, rows, n) = (60u32, 16u32, 23u32);
        let strip = |i: u32| {
            let px: Vec<u8> = (0..w * rows * 3).map(|k| (k / 7 + i * 11) as u8).collect();
            Array::from_raw(px, [1, 1, rows, w, 3], ChannelStorage::Interleaved, SampleType::U8).unwrap()
        };
        for compression in [tags::COMP_LZW, tags::COMP_JPEG] {
            let (mut file, mut offsets, mut counts, mut want) = (vec![0u8; 5], Vec::new(), Vec::new(), Vec::new());
            for i in 0..n {
                let img = strip(i);
                let bytes = if compression == tags::COMP_LZW {
                    want.extend_from_slice(img.as_slice());
                    petunia_codec::lzw::encode_tiff(img.as_slice()).unwrap()
                } else {
                    let bytes = petunia_codec::jpeg::encode(&img, 90, None).unwrap();
                    want.extend_from_slice(decode_strip_jpeg(&bytes, &[], Channels::Rgb).unwrap().as_slice());
                    bytes
                };
                offsets.push(file.len() as u64);
                counts.push(bytes.len() as u64);
                file.extend_from_slice(&bytes);
            }
            let src = AssociatedSource {
                compression,
                samples_per_pixel: 3,
                bits_per_sample: 8,
                width: w,
                height: n * rows,
                strip_offsets: offsets,
                strip_byte_counts: counts,
                jpeg_tables_prefix: Vec::new(),
                jpeg_channels: Channels::Rgb,
            };
            let decode = |src: &AssociatedSource, threads| {
                pin(threads, || decode_associated_source(&MemSource::new(file.clone()), src.width, src.height, src))
            };
            let bad = AssociatedSource { strip_byte_counts: src.strip_byte_counts.iter().map(|_| 0).collect(), ..src.clone() };
            for threads in [1, 2, 8] {
                assert!(decode(&src, threads).unwrap().as_slice() == want, "compression {compression} on {threads}");
                assert!(decode(&bad, threads).is_err(), "compression {compression} on {threads}");
            }
        }
    }

    /// Every one of these is a byte sequence a corrupt or misnamed file could
    /// hand the reader, and none may panic.
    ///
    /// Doubles as the coverage for [`Scan::from_source`], which needs no
    /// fixture on disk.
    #[test]
    fn malformed_sources_error_rather_than_panic() {
        let cases: [(&str, Vec<u8>); 6] = [
            ("empty", Vec::new()),
            ("shorter than a tiff header", b"II*\0".to_vec()),
            ("bad byte order marker", b"XX*\0\0\0\0\x08".to_vec()),
            ("bad magic", b"II\x63\0\0\0\0\x08".to_vec()),
            // Classic TIFF whose first-IFD offset points past end of file.
            ("ifd offset past eof", b"II*\0\xff\xff\xff\x7f".to_vec()),
            // BigTIFF magic but the 16-byte header is truncated.
            ("bigtiff header truncated", b"II+\0\x08\0\0\0".to_vec()),
        ];
        for (name, bytes) in cases {
            let source = Arc::new(MemSource::new(bytes));
            assert!(
                Scan::from_source(source).is_err(),
                "{name} should be an error"
            );
        }
    }
}
