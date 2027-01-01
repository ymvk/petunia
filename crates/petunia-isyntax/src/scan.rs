// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! `Scan`, `IsyntaxImage` and `IsyntaxLevel`.
//!
//! # What reads
//!
//! All of it, on both header layouts. The macro and label are
//! base64-wrapped baseline JPEG; the WSI is reconstructed from wavelet
//! coefficients on demand, at any level and over any window.
//!
//! A slide whose block index will not parse still *declares* its WSI, with the
//! dimensions, pyramid depth, pixel size and colour model, and a pixel read
//! returns a typed [`Error::UnsupportedFormat`]. Refusing the whole file would
//! throw away metadata and two readable images, and hiding the WSI would make
//! `petunia info` report a slide-less slide.

use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;

use petunia_core::{Array, Axes, AxisExtent, ChannelStorage, DimensionOrder, Error, ImageDesc, ImageRole, LevelBackend, LevelInfo, MmapSource, Photometric, Metadata, Result, SampleType, Source, metadata};

use petunia_core::ImageParts;
use petunia_core::cache::{OnceValue, Releasable};
use crate::blocks::{self, BlockIndex};
use crate::header::{GeneralHeader, Header, ImageKind};
use crate::Version;
use crate::wsi::{self, BandOrder, Geometry};

const MAX_JPEG_DIM: usize = 1 << 16;

/// An opened iSyntax slide.
pub struct Scan {
    images: Vec<IsyntaxImage>,
    properties: Metadata,
    header: Header,
}

/// Codeblock bytes, read through the slide's own [`Source`].
pub struct SourceBlocks(Arc<dyn Source>);

impl wsi::Blocks for SourceBlocks {
    fn bytes(&self, offset: u64, len: u64) -> Result<Vec<u8>> {
        Ok(self.0.range(offset, addressed(len)?)?.into_owned())
    }

    fn with_bytes(&self, offset: u64, len: u64, f: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()> {
        petunia_core::source::with_range(&*self.0, offset, addressed(len)?, f)
    }
}

/// The length of a codeblock of `len` bytes, as the index states it.
///
/// # Errors
///
/// [`Error::InvalidFormat`] for more bytes than a buffer holds. A length cut
/// to 32 bits would read as another codeblock's.
fn addressed(len: u64) -> Result<usize> {
    isize::try_from(len)
        .map(isize::unsigned_abs)
        .map_err(|_| Error::InvalidFormat(format!("iSyntax: a codeblock of {len} bytes")))
}

/// What every level of one WSI shares, being the block index, the bytes and
/// the slide's white point.
///
/// The white point is measured once, on the first pixel read. It costs a
/// decode of every top-scale `LL` block, which is a handful, but doing it per
/// region read makes a 16 x 16 window as expensive as a 1024 x 1024 one. It is
/// not measured at open, because opening a slide to read its metadata should
/// not decode any coefficients at all.
///
/// Over a source resident in memory the block index is also built on the
/// first pixel read, since it holds every codeblock and opening a slide for
/// its metadata needs none of them, and released again with the levels. Over
/// any other source it is built at open, from the header bytes the open has
/// already fetched, and kept.
pub struct WsiSource {
    index: Releasable<BlockIndex>,
    /// Whether the index is built on first read, and so dropped on release.
    lazy: bool,
    /// Why the index does not parse, set once it fails to, so a read fails at
    /// once rather than parsing it again.
    failed: OnceValue<String>,
    version: Version,
    data_offset: u64,
    /// The message a pixel read fails with when the index does not parse.
    reason: String,
    blocks: SourceBlocks,
    white: OnceValue<i32>,
    /// The codeblocks the reads so far have decoded, up to its budget.
    decoded: wsi::BlockCache,
}

impl WsiSource {
    /// The block index, built on the first call after the open or a release.
    fn index(&self) -> Result<Arc<BlockIndex>> {
        let refused = |why: &str| Error::UnsupportedFormat(with_cause(&self.reason, why));
        if let Some(why) = self.failed.get() {
            return Err(refused(why));
        }
        self.index.get_or_try_init(|| {
            let source = &*self.blocks.0;
            let file_len = source.len();
            let built = read_header(source, file_len)
                .and_then(|head| index_prefix(source, head, self.data_offset, file_len))
                .and_then(|prefix| blocks::index(&prefix, self.version, file_len));
            built.map_err(|e| match e {
                // The file could not be read this time, which says nothing of
                // the index in it.
                Error::Io(_) => e,
                e => refused(self.failed.get_or_init(|| e.to_string())),
            })
        })
    }

    /// Drop the codeblocks kept between reads, and an index built on first
    /// read.
    fn release(&self) {
        self.decoded.clear();
        if self.lazy {
            self.index.release();
        }
    }

    fn white(&self) -> Result<i32> {
        if let Some(w) = self.white.get() {
            return Ok(*w);
        }
        let w = wsi::white_level(&self.blocks, &*self.index()?)?;
        Ok(*self.white.get_or_init(|| w))
    }
}

impl Scan {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let source: Arc<dyn Source> = Arc::new(MmapSource::open(path.as_ref())?);
        Self::from_source(source)
    }

    /// Parse an iSyntax over an already-open [`Source`].
    ///
    /// One self-contained file with no sidecars, so this works unchanged over
    /// a remote or in-memory source. Only the XML header is read here, and it
    /// sits at the start of the file, the largest in the corpus being 11.5 MB.
    pub fn from_source(source: Arc<dyn Source>) -> Result<Self> {
        let file_len = source.len();
        let (header, index, associated) = {
            let head = read_header(source.as_ref(), file_len)?;
            let (header, root, header_len) = Header::parse_with_tree(&head)?;
            let associated = associated_images(&header, &head, &source);
            let index = if source.as_contiguous().is_some() {
                Index::Lazy
            } else {
                // v1 keeps its block offsets at the head of the pixel data
                // rather than in the XML, so the prefix the index reads has to
                // stretch past the header to cover that sequence. v2 needs
                // only the header. Reuses the parsed XML root so the multi-MB
                // header is parsed once.
                let prefix = index_prefix(source.as_ref(), head, header.data_offset, file_len)?;
                Index::Built(blocks::index_from_root(&root, header_len, &prefix, header.version, file_len))
            };
            (header, index, associated)
        };
        build(header, index, associated, source)
    }

    /// The header exactly as the file states it.
    pub fn header(&self) -> &Header {
        &self.header
    }
}

fn axes_for(channels: u32) -> Axes {
    Axes {
        z: AxisExtent::ABSENT,
        c: if channels > 1 { AxisExtent::full(channels) } else { AxisExtent::ABSENT },
        t: AxisExtent::ABSENT,
        dimension_order: DimensionOrder::default(),
    }
}

/// The start of the file through the XML header's `0x04` terminator, read in
/// windows growing fourfold from 1 MiB, so an open reads about its header
/// rather than all of the 256 MiB a header may take. A mapped source lends
/// the bytes without a copy.
///
/// # Errors
///
/// [`Error::InvalidFormat`] for a file too large to address, plus the
/// source's read errors. A window that never shows the terminator is returned
/// whole, for [`Header::parse`] to refuse.
fn read_header(source: &dyn Source, file_len: u64) -> Result<Cow<'_, [u8]>> {
    let max = usize::try_from(file_len)
        .map_err(|_| Error::InvalidFormat("iSyntax: file too large to address".into()))?
        .min(crate::xml::MAX_HEADER_BYTES);
    let mut n = max.min(1 << 20);
    loop {
        let head = source.range(0, n)?;
        if n == max || crate::xml::header_len(&head).is_some() {
            return Ok(head);
        }
        n = n.saturating_mul(4).min(max);
    }
}

/// The bytes the block index needs, being `head` plus, on v1, the
/// `(301D,2015)` offset sequence that begins the pixel data.
fn index_prefix<'a>(source: &'a dyn Source, head: Cow<'a, [u8]>, data_offset: u64, file_len: u64) -> Result<Cow<'a, [u8]>> {
    let Ok(tag) = source.range(data_offset, 8) else { return Ok(head) };
    if tag[0..4] != [0x1D, 0x30, 0x15, 0x20] {
        return Ok(head);
    }
    let seq_len = u64::from(u32::from_le_bytes([tag[4], tag[5], tag[6], tag[7]]));
    let want = (data_offset + 8 + seq_len).min(file_len);
    if want <= head.len() as u64 {
        return Ok(head);
    }
    source.range(0, want as usize)
}

/// A WSI's block index as the open leaves it.
enum Index {
    /// Built on the first pixel read.
    Lazy,
    /// Built at open, or why it does not parse.
    Built(Result<BlockIndex>),
}

/// The macro and label, ordinary JPEG kept in the header as base64 and
/// decoded when read. One whose headers do not parse costs that image and
/// nothing else.
///
/// Over a source resident in memory each stays base64 in the file, decoded
/// again at each read; over any other source the open keeps its decoded bytes,
/// so a read fetches nothing more.
fn associated_images(header: &Header, head: &[u8], source: &Arc<dyn Source>) -> Vec<IsyntaxImage> {
    let mut out = Vec::new();
    for (kind, role, name) in [
        (ImageKind::Macro, ImageRole::Macro, "Macro"),
        (ImageKind::Label, ImageRole::Label, "Label"),
    ] {
        let Some(img) = header.image(kind) else { continue };
        let (Some(span), Some(jpeg)) = (img.data_span.clone(), img.data(head)) else { continue };
        let Ok((width, height)) = petunia_codec::jpeg::dimensions(&jpeg) else { continue };
        let stored = if source.as_contiguous().is_some() {
            Jpeg::Base64 { source: Arc::clone(source), span }
        } else {
            Jpeg::Held(jpeg)
        };
        out.push(IsyntaxImage::associated(role, name, stored, width, height).with_icc(img.icc_profile.clone()));
    }
    out
}

fn build(header: Header, index: Index, associated: Vec<IsyntaxImage>, source: Arc<dyn Source>) -> Result<Scan> {
    let mut images: Vec<IsyntaxImage> = Vec::new();

    if let Some(wsi) = header.image(ImageKind::Wsi) {
        let general = wsi.general.as_ref().ok_or_else(|| {
            Error::InvalidFormat("iSyntax: the WSI states no UFSImageGeneralHeader".into())
        })?;
        let (w, h) = general.dimensions().ok_or_else(|| {
            Error::InvalidFormat("iSyntax: the WSI states no x / y extent".into())
        })?;
        // Each scale halves the slide, so more scales than its extent holds
        // is a corrupt header, and past 28 the padding `3 << scales` no
        // longer fits a u32.
        let scales = general.levels();
        if scales > 28 || 1u64 << (scales - 1) > u64::from(w.max(h)) {
            return Err(Error::InvalidFormat(format!(
                "iSyntax: the WSI states {scales} scales for a {w} x {h} slide"
            )));
        }
        // The stated extent holds the margin twice on each axis, and what is
        // left is the slide. With nothing left, every read would be of
        // samples that no scale has.
        let margin = Geometry { padded_width: w, padded_height: h, scales }.padding();
        if 2 * u64::from(margin) >= u64::from(w.min(h)) {
            return Err(Error::InvalidFormat(format!(
                "iSyntax: the WSI states {scales} scales for a {w} x {h} slide, which is all margin: \
                 the scales put {margin} pixels of it on each side"
            )));
        }
        // A read rebuilds `Y`, `Co` and `Cg` and converts them to RGB.
        let components = general.components();
        if components > 3 {
            return Err(Error::UnsupportedFormat(format!(
                "iSyntax: the WSI states {components} colour components, and this reader rebuilds three"
            )));
        }
        images.push(wsi_image(
            general,
            (w, h),
            reason(wsi.compression_method, &wsi.derivation),
            (header.version, header.data_offset),
            index,
            &source,
        )
        .with_icc(wsi.icc_profile.clone()));
    }

    images.extend(associated);

    if images.is_empty() {
        return Err(Error::InvalidFormat(
            "iSyntax: the header names no readable image".into(),
        ));
    }
    let properties = build_properties(&header);
    Ok(Scan { images, properties, header })
}

/// The WSI, described from the header.
///
/// Levels halve from the base, one per value of the `scale` axis. The tile size
/// is the block template's own extent, `count * step` over its x range, which
/// is 256 in the corpus.
fn wsi_image(
    general: &GeneralHeader,
    (w, h): (u32, u32),
    reason: String,
    (version, data_offset): (Version, u64),
    index: Index,
    source: &Arc<dyn Source>,
) -> IsyntaxImage {
    let channels = general.components();
    let axes = axes_for(channels);
    let geom = Geometry { padded_width: w, padded_height: h, scales: general.levels() };
    let order = BandOrder::default();
    // Both layouts read. A slide whose index would not parse at all keeps the
    // typed refusal below rather than a panic.
    let shared = match index {
        Index::Built(Err(why)) => Err(with_cause(&reason, &why.to_string())),
        index => {
            let lazy = matches!(index, Index::Lazy);
            let built = Releasable::new();
            if let Index::Built(Ok(index)) = index {
                built.get_or_init(|| index);
            }
            Ok(Arc::new(WsiSource {
                index: built,
                lazy,
                failed: OnceValue::new(),
                version,
                data_offset,
                reason,
                blocks: SourceBlocks(Arc::clone(source)),
                white: OnceValue::new(),
                decoded: wsi::BlockCache::default(),
            }))
        }
    };

    let levels: Vec<IsyntaxLevel> = (0..general.levels())
        .map(|l| {
            // Dimensions come from the geometry, not from halving the declared
            // extent: the declared extent is padded and the padding does not
            // halve cleanly.
            let (lw, lh) = geom.size_at(l);
            let (bw, _) = geom.size_at(0);
            let info = LevelInfo {
                width: lw,
                height: lh,
                tile_width: 256,
                tile_height: 256,
                downsample: f64::from(bw) / f64::from(lw),
                sample_type: SampleType::U8,
                channel_storage: ChannelStorage::Interleaved,
                photometric: Photometric::from_samples(channels),
                axes,
            };
            match &shared {
                Ok(s) => IsyntaxLevel::Wsi {
                    info,
                    level: l,
                    geom,
                    order,
                    shared: Arc::clone(s),
                },
                Err(reason) => IsyntaxLevel::Undecoded { info, reason: reason.clone() },
            }
        })
        .collect();
    IsyntaxImage::new(
        ImageRole::Pyramid,
        "WSI",
        levels.into_iter().map(std::sync::Arc::new).collect(),
    )
}

/// The message a WSI pixel read fails with when the block index would not
/// parse.
///
/// It names what the *file* declares rather than what this reader lacks, so the
/// error is about the slide in hand.
fn reason(compression: Option<u32>, derivation: &Option<String>) -> String {
    let method = compression
        .map(|c| c.to_string())
        .unwrap_or_else(|| "unstated".to_string());
    let codec = derivation
        .as_deref()
        .and_then(|d| d.split('|').find(|p| p.trim().starts_with("Compressor=")))
        .map(|p| p.trim().to_string())
        .unwrap_or_else(|| "Compressor=unstated".to_string());
    format!(
        "iSyntax: this slide's block index does not parse \
         (UFS_IMAGE_BLOCK_COMPRESSION_METHOD {method}, {codec}), so there is no way to say which \
         codeblock holds which coefficients and the pixel read is refused rather than answered \
         with a wrong slide. Its macro and label images and every metadata property still read"
    )
}

/// That message, with the error the index failed to parse with.
fn with_cause(reason: &str, why: &str) -> String {
    format!("{reason}. What is wrong with the index: {why}")
}

fn build_properties(h: &Header) -> Metadata {
    let mut p = Metadata::new();
    p.insert(metadata::VENDOR, "philips-isyntax");
    p.insert(
        "isyntax.version",
        match h.version {
            crate::Version::V1 => "1",
            crate::Version::V2 => "2",
        },
    );
    p.insert("isyntax.interface_version", h.interface_version.clone());
    for (k, v) in [
        ("isyntax.manufacturer", &h.manufacturer),
        ("isyntax.model", &h.model),
        ("isyntax.serial", &h.serial),
        ("isyntax.acquisition_datetime", &h.acquisition_datetime),
        ("isyntax.software_versions", &h.software_versions),
        ("isyntax.barcode", &h.barcode),
    ] {
        if let Some(v) = v {
            p.insert(k, v.clone());
        }
    }
    if let Some(wsi) = h.image(ImageKind::Wsi) {
        if let Some(d) = &wsi.derivation {
            p.insert("isyntax.derivation", d.clone());
        }
        if let Some(c) = wsi.compression_method {
            p.insert("isyntax.compression_method", c.to_string());
        }
        // Every fixture in this tree is lossy. Published because it is a real
        // property of the slide and because it is *not* something the
        // reconstruction acts on: the encoder drops the low bitplanes and its
        // per-block bitmasks already say which, so a decoder that applied the
        // quantizer as well would scale every fine detail up by a further
        // factor of 8 or 16.
        if !wsi.quantizers.is_empty() {
            let lossy = wsi.quantizers.iter().flatten().any(|q| q.shift > 0);
            p.insert("isyntax.lossy", if lossy { "1" } else { "0" });
            let per_colour: Vec<String> = wsi
                .quantizers
                .iter()
                .map(|c| c.iter().map(|q| q.shift.to_string()).collect::<Vec<_>>().join(" "))
                .collect();
            p.insert("isyntax.wavelet_quantizers", per_colour.join(","));
        }
        if let Some(g) = &wsi.general {
            // One mpp per spatial axis, each from its own scale factor.
            if let Some((x, y)) = g.mpp() {
                p.insert(metadata::MPP_X, x.to_string());
                p.insert(metadata::MPP_Y, y.to_string());
            }
            p.insert("isyntax.levels", g.levels().to_string());
            p.insert("isyntax.blocks", g.number_of_blocks.to_string());
            let comps = g.dim("component").map(|d| d.values.join(",")).unwrap_or_default();
            if !comps.is_empty() {
                p.insert("isyntax.colour_components", comps);
            }
            // Published because it is *not* what the reconstruction uses: the
            // planes are multiplexed HL, LH, HH whatever this list says, and
            // on v1 it says otherwise. See `wsi::BandOrder`.
            let sub = g.subband_order().join(",");
            if !sub.is_empty() {
                p.insert("isyntax.subband_order", sub);
            }
            for axis in ["x", "y"] {
                if let Some(d) = g.dim(axis)
                    && d.range.start != 0
                {
                    p.insert(format!("isyntax.origin_{axis}"), d.range.start.to_string());
                }
            }
        }
    }
    p
}

impl Scan {
    /// This parse, as the user-facing [`petunia_core::Scan`].
    ///
    /// This borrows rather than consumes. Every level is an `Arc`, so the call
    /// is a handful of refcount bumps and the reader's own accessors stay
    /// usable.
    pub fn to_scan(&self) -> petunia_core::Scan {
        let images = self
            .images
            .iter()
            .map(|p| ImageParts {
                desc: p.desc.clone(),
                levels: p
                    .levels
                    .iter()
                    .map(|l| Arc::clone(l) as Arc<dyn petunia_core::LevelBackend>)
                    .collect(),
                channels: Vec::new(),
                icc_profile: p.icc.clone().map(Into::into),
                default_plane: p.desc.middle_plane(),
            })
            .collect();
        petunia_core::Scan::from_parts(images, self.properties.clone(), 0)
    }
}

/// One addressable image.
pub struct IsyntaxImage {
    desc: ImageDesc,
    levels: Vec<std::sync::Arc<IsyntaxLevel>>,
    icc: Option<Vec<u8>>,
}

impl IsyntaxImage {
    fn new(role: ImageRole, name: &str, levels: Vec<std::sync::Arc<IsyntaxLevel>>) -> Self {
        let base = levels[0].as_ref().level_info();
        let desc = ImageDesc {
            role,
            name: Some(name.to_string()),
            base_dimensions: (base.width, base.height),
            level_count: levels.len(),
            sample_type: base.sample_type,
            channel_storage: base.channel_storage,
            photometric: base.photometric,
            axes: base.axes,
        };
        IsyntaxImage { desc, levels, icc: None }
    }

    /// The same image carrying the ICC profile its header block names.
    fn with_icc(mut self, icc: Option<Vec<u8>>) -> Self {
        self.icc = icc;
        self
    }

    fn associated(role: ImageRole, name: &str, jpeg: Jpeg, width: u32, height: u32) -> Self {
        let channels = 3;
        let info = LevelInfo {
            width,
            height,
            tile_width: width,
            tile_height: height,
            downsample: 1.0,
            sample_type: SampleType::U8,
            channel_storage: ChannelStorage::Interleaved,
            photometric: Photometric::from_samples(channels),
            axes: axes_for(channels),
        };
        IsyntaxImage::new(role, name, vec![std::sync::Arc::new(IsyntaxLevel::Static { info, jpeg })])
    }
}

/// Where a macro or label JPEG is kept.
pub enum Jpeg {
    /// The file's base64, at `span` of `source`.
    Base64 { source: Arc<dyn Source>, span: std::ops::Range<usize> },
    /// The decoded bytes.
    Held(Vec<u8>),
}

impl Jpeg {
    /// The JPEG's bytes, decoded from the file when kept there.
    fn bytes(&self) -> Result<Cow<'_, [u8]>> {
        match self {
            Jpeg::Held(b) => Ok(Cow::Borrowed(b)),
            Jpeg::Base64 { source, span } => {
                let text = source.range(span.start as u64, span.len())?;
                crate::xml::base64(&text)
                    .map(Cow::Owned)
                    .ok_or_else(|| Error::InvalidFormat("iSyntax: an associated image's base64 does not decode".into()))
            }
        }
    }
}

/// One resolution.
pub enum IsyntaxLevel {
    /// A JPEG, either the macro or the label, decoded when it is read.
    Static { info: LevelInfo, jpeg: Jpeg },
    /// A level of the WSI, reconstructed on demand from wavelet coefficients.
    Wsi {
        info: LevelInfo,
        level: u32,
        geom: Geometry,
        order: BandOrder,
        /// The index, the bytes and the white point, shared by every level.
        shared: Arc<WsiSource>,
    },
    /// Described by the header but not readable, because the block index would
    /// not parse.
    ///
    /// `reason` is the message a read fails with.
    Undecoded { info: LevelInfo, reason: String },
}

/// Native `LevelBackend`.
///
/// `decode` *is* this reader's decode, and it carries no axis checks. Core runs
/// those once against `LevelInfo::axes` above the trait. The level is an
/// owned, shareable `Arc<dyn LevelBackend>`, so `Scan` holds it directly
/// instead of re-resolving it on every decode.
impl LevelBackend for IsyntaxLevel {
    fn info(&self) -> &LevelInfo {
        self.level_info()
    }

    fn decode(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
    ) -> petunia_core::Result<petunia_core::Array> {
        let c = sel.c;
        let (y, x) = ((rect.y0, rect.y1), (rect.x0, rect.x1));
        let info = self.level_info();
        info.check_region((y.0, y.1), (x.0, x.1))?;
        let image = match self {
            IsyntaxLevel::Undecoded { reason, .. } => {
                return Err(Error::UnsupportedFormat(reason.clone()));
            }
            IsyntaxLevel::Wsi { level, geom, order, shared, .. } => {
                let (w, h) = (x.1 - x.0, y.1 - y.0);
                let nc = c.1 - c.0;
                let len = wsi::read_len(w, h, nc)?;
                // Before the buffer, as the slide's first read parses these:
                // threads awake for the clearing would only wait through that.
                let (index, white) = (shared.index()?, shared.white()?);
                let mut out = petunia_core::array::zeroed_for(len, info.tiles_under(rect));
                wsi::read_region_into(
                    &shared.blocks,
                    &index,
                    *geom,
                    *order,
                    white,
                    &shared.decoded,
                    *level,
                    x.0,
                    y.0,
                    w,
                    h,
                    c,
                    layout,
                    &mut out,
                )?;
                return Array::from_raw(out, [1, 1, h, w, nc], layout, SampleType::U8);
            }
            IsyntaxLevel::Static { jpeg, .. } => {
                petunia_codec::jpeg::Jpeg::new(&jpeg.bytes()?, petunia_codec::jpeg::Channels::Rgb, MAX_JPEG_DIM).decode()?
            }
        };
        Ok(image.crop(x.0, y.0, x.1 - x.0, y.1 - y.0)?.select_channels(c.0, c.1)?.to_layout(layout))
    }

    fn decode_into(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
        out: &mut [u8],
    ) -> petunia_core::Result<()> {
        if let IsyntaxLevel::Wsi { level, geom, order, shared, .. } = self {
            let info = self.level_info();
            info.check_region((rect.y0, rect.y1), (rect.x0, rect.x1))?;
            return wsi::read_region_into(
                &shared.blocks,
                &*shared.index()?,
                *geom,
                *order,
                shared.white()?,
                &shared.decoded,
                *level,
                rect.x0,
                rect.y0,
                rect.width(),
                rect.height(),
                sel.c,
                layout,
                out,
            );
        }
        let decoded = self.decode(rect, sel, layout)?;
        petunia_core::backend::fill_from(out, decoded.as_slice())
    }

    /// Drops the codeblocks kept between reads, and the WSI's block index
    /// where its first read built it.
    fn release(&self) {
        if let IsyntaxLevel::Wsi { shared, .. } = self {
            shared.release();
        }
    }
}

impl IsyntaxLevel {
    pub(crate) fn level_info(&self) -> &LevelInfo {
        match self {
            IsyntaxLevel::Static { info, .. }
            | IsyntaxLevel::Wsi { info, .. }
            | IsyntaxLevel::Undecoded { info, .. } => info,
        }
    }

}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

    use super::*;

    /// The failure names the codec the *file* declares, so a user reading it
    /// learns what their slide is rather than what this crate lacks.
    #[test]
    fn the_wsi_refusal_names_the_files_own_codec() {
        let msg = reason(
            Some(19),
            &Some("PHILIPS UFS B300 | DWT=LeGall53 | Compressor=Hulsken2".into()),
        );
        assert!(msg.contains("19"), "{msg}");
        assert!(msg.contains("Compressor=Hulsken2"), "{msg}");
        // It must not claim the codec is missing - both compressors decode.
        assert!(msg.contains("block index"), "{msg}");
    }

    /// The index states a codeblock's length in 64 bits, and one of more
    /// bytes than the slide holds is an error. Cut to 32 bits it would be the
    /// four bytes at its start.
    #[test]
    fn a_codeblock_past_any_count_is_an_error() {
        let blocks = SourceBlocks(Arc::new(petunia_core::MemSource::new((0..16).collect::<Vec<u8>>())));
        assert_eq!(wsi::Blocks::bytes(&blocks, 2, 4).unwrap(), [2, 3, 4, 5]);
        for len in [15, (1 << 32) + 4, u64::MAX] {
            assert!(wsi::Blocks::bytes(&blocks, 2, len).is_err(), "{len} bytes");
            assert!(wsi::Blocks::with_bytes(&blocks, 2, len, &mut |_| Ok(())).is_err(), "{len} bytes");
        }
    }

    /// A slide whose bytes cannot be read while `down` is set.
    struct Flaky {
        bytes: Vec<u8>,
        mapped: bool,
        down: AtomicBool,
    }

    impl Source for Flaky {
        fn len(&self) -> u64 {
            self.bytes.len() as u64
        }

        fn range(&self, offset: u64, len: usize) -> Result<Cow<'_, [u8]>> {
            if self.down.load(Relaxed) {
                return Err(Error::Io(std::io::Error::other("the disk is away")));
            }
            petunia_core::MemSource::new(self.bytes.clone()).range(offset, len).map(|b| Cow::Owned(b.into_owned()))
        }

        fn as_contiguous(&self) -> Option<&[u8]> {
            self.mapped.then_some(&self.bytes)
        }
    }

    /// A pixel read says what is wrong with an index that does not parse, and
    /// a file that could not be read for a while is not such an index.
    #[test]
    fn a_refused_pixel_read_says_why() {
        let bytes = crate::header::tests::doc("100.4", "0 1 52761", "0 1 48279");
        for mapped in [true, false] {
            let source = Arc::new(Flaky { bytes: bytes.clone(), mapped, down: AtomicBool::new(false) });
            let scan = Scan::from_source(Arc::clone(&source) as Arc<dyn Source>).unwrap().to_scan();
            let read = || scan.read(petunia_core::Region::at(0, 0).size(8, 8)).unwrap_err();
            if mapped {
                // The index of a mapped slide is parsed by its first read.
                source.down.store(true, Relaxed);
                assert!(matches!(read(), Error::Io(_)));
                source.down.store(false, Relaxed);
            }
            for _ in 0..2 {
                let why = read();
                assert!(matches!(why, Error::UnsupportedFormat(_)), "{why}");
                assert!(why.to_string().contains("declares no block header templates"), "{why}");
            }
        }
    }

    fn open(ranges: [&str; 4]) -> Result<Scan> {
        let bytes = crate::header::tests::doc_of("100.4", ranges);
        Scan::from_source(Arc::new(petunia_core::MemSource::new(bytes)) as Arc<dyn Source>)
    }

    /// A header is refused where it states more scales than a slide has, more
    /// than its extent holds the margins of, or more colour components than the
    /// three a read rebuilds. Each of them once reached a read and stopped it
    /// on an index out of range or a subtraction below zero.
    #[test]
    fn a_header_no_read_could_serve_is_refused_at_open() {
        let (x, y) = ("0 1 52761", "0 1 48279");
        assert!(open([x, y, "0 1 2", "0 1 6"]).is_ok());
        for scales in ["0 1 4294967295", "0 1 4294967301", "0 1 28", "0 1 9223372036854775807"] {
            let why = open([x, y, "0 1 2", scales]).err().expect("too many scales").to_string();
            assert!(why.contains("scales"), "{scales}: {why}");
        }
        for components in ["0 1 3", "0 1 255", "0 1 4294967295"] {
            let why = open([x, y, components, "0 1 6"]).err().expect("too many components").to_string();
            assert!(why.contains("components"), "{components}: {why}");
        }
        // Seven scales put 381 pixels of margin on each side.
        for side in ["0 1 99", "0 1 761"] {
            for (x, y) in [(side, y), (x, side)] {
                let why = open([x, y, "0 1 2", "0 1 6"]).err().expect("all margin").to_string();
                assert!(why.contains("margin"), "{side}: {why}");
            }
        }
        let scan = open(["0 1 762", "0 1 762", "0 1 2", "0 1 6"]).unwrap().to_scan();
        assert_eq!(scan.default_image().unwrap().dimensions(), (1, 1));
    }

    #[test]
    fn a_file_that_states_no_codec_still_gives_a_usable_message() {
        let msg = reason(None, &None);
        assert!(msg.contains("unstated"), "{msg}");
    }
}
