// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The VSI scan, its images and its levels.
//!
//! # What a VSI contains
//!
//! The `.vsi` names a handful of image entries, each with a numeric stack id.
//! An entry with a `_<base>_/stack<id>/frame_t.ets` beside it is a pyramid
//! whose pixels live in that file; an entry without one is a single small image
//! stored inline in the `.vsi`'s own TIFF IFDs. A typical slide holds both.
//!
//! ```text
//! id      name            pixels                       exposed as
//! 1       Overview        stack1/frame_t.ets           ImageRole::Macro
//! 10000   Sample Mask     .vsi IFD                     ImageRole::Pyramid, named
//! 10001   20x             stack10001/frame_t.ets       ImageRole::Pyramid  <- the WSI
//! 10002   20x FocusMap    .vsi IFD                     ImageRole::Pyramid, named
//! 10003   FocusPoints     none - a point list          dropped
//! ```
//!
//! `Overview` is a real scan of the whole slide in its own right, with its own
//! pyramid, not a snapshot. It takes [`ImageRole::Macro`] because that is what
//! it is to the slide, and keeps its levels rather than being flattened to one.
//!
//! `Sample Mask` and `20x FocusMap` are acquisition by-products, a tissue mask
//! and a per-field focus map, so they are neither label nor macro nor
//! thumbnail. They take [`ImageRole::Pyramid`] under their own names.
//!
//! # Associating previews with entries
//!
//! Which IFD belongs to which entry is decided by containment. An entry's
//! metadata field spans a byte range of the `.vsi`, and a preview's strip
//! offset either falls inside it or does not, so nothing depends on IFD
//! ordering. A preview that falls outside every entry is the slide's own and
//! becomes [`ImageRole::Thumbnail`].
//!
//! A preview landing inside an entry that also has an `.ets` is not exposed,
//! because it is exactly that pyramid's coarsest level at its true size rather
//! than an extra image. That identity is what [`crate::ets::level_size`] is
//! built on.
//!
//! # Stitching
//!
//! There is none. `.ets` tiles butt-join on a regular grid with no overlap and
//! no per-tile offset, so a region read is a crop out of whole tiles. Edge
//! tiles are stored padded to the full tile size and the padding is never
//! copied, because the level's declared size stops the read short of it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use petunia_core::{Array, Axes, AxisExtent, ChannelStorage, DimensionOrder, Error, ImageDesc, ImageRole, LevelBackend, LevelInfo, MmapSource, Photometric, Metadata, Result, SampleType, Source, metadata};

use petunia_core::ImageParts;
use petunia_core::schedule::{self, Canvas, DstRows, Job};
use crate::ets::{self, Ets, level_size};
use crate::ifd::{self, Preview};
use crate::meta::Meta;
use crate::tags;


/// One image entry as the `.vsi` states it.
#[derive(Debug, Clone, Default)]
struct Entry {
    id: u32,
    name: Option<String>,
    /// `(width, height)` from the external-pyramid descriptor, present only
    /// for entries backed by an `.ets`.
    rect: Option<(u32, u32)>,
    mpp: Option<(f64, f64)>,
    origin: Option<(f64, f64)>,
    unit: Option<String>,
    timestamp: Option<u64>,
    /// Byte range of this entry inside the `.vsi`, used to claim previews.
    span: (usize, usize),
}

/// An opened VSI slide, holding the `.vsi` header and every `.ets` it names.
pub struct Scan {
    images: Vec<VsiImage>,
    properties: Metadata,
}

impl Scan {
    /// Open `path`, a `.vsi`.
    ///
    /// The sibling `_<basename>_` directory is resolved from the file name.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let source: Arc<dyn Source> = Arc::new(MmapSource::open(path)?);
        build(&Meta::open(&source)?, &source, path)
    }
}

/// The path of an image entry's `.ets`.
///
/// The `.vsi` does not name it. Neither fixture contains its own base name
/// in ASCII or UTF-16, so the path is reconstructed from the file name the way
/// the format's reference implementation does. Renaming a slide therefore means
/// renaming its directory to match, which the corpus fixtures do.
pub fn ets_dir(vsi: &Path, stack_id: u32) -> Option<PathBuf> {
    let stem = vsi.file_stem()?.to_str()?;
    Some(
        vsi.parent()?
            .join(format!("_{stem}_"))
            .join(format!("stack{stack_id}")),
    )
}

/// The `.ets` inside an image's stack directory.
///
/// The file name varies. The whole-slide fixtures call it `frame_t.ets`
/// and the Z-stack calls it `frame_t_0.ets`, so a hardcoded name finds one and
/// not the other. The rule is to take `frame_t.ets` if it is there, else the
/// single `.ets` in the directory, and to refuse rather than choose when there
/// are several. A stack directory with two `.ets` files means something this
/// corpus has not shown, and picking one would be a guess.
pub fn ets_path(vsi: &Path, stack_id: u32) -> Option<PathBuf> {
    let dir = ets_dir(vsi, stack_id)?;
    let preferred = dir.join("frame_t.ets");
    if preferred.exists() {
        return Some(preferred);
    }
    let Ok(listing) = std::fs::read_dir(&dir) else {
        // No such directory. Report the conventional name so the caller's
        // error names a path a person can go and look for.
        return Some(preferred);
    };
    let mut found: Vec<PathBuf> = listing
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension().and_then(|s| s.to_str()).is_some_and(|s| s.eq_ignore_ascii_case("ets"))
        })
        .collect();
    found.sort();
    match found.len() {
        1 => found.pop(),
        // Nothing there: report the conventional name, which is what the
        // caller needs to hear.
        0 => Some(preferred),
        _ => None,
    }
}

/// Read every image entry out of the metadata tree.
fn entries(meta: &Meta) -> Result<Vec<Entry>> {
    let root = meta.root()?;
    let end = meta.bytes().len();
    let mut out = Vec::new();
    for field in meta.fields(&root, end) {
        if field.tag != tags::IMAGE {
            continue;
        }
        let Some(id) = meta.child_id(&field) else { continue };
        let Some(block) = meta.child(&field) else { continue };
        let mut entry = Entry { id, span: (field.start, field.end), ..Entry::default() };

        for f in meta.fields(&block, field.end) {
            match f.tag {
                tags::IMAGE_META => {
                    let Some(mb) = meta.child(&f) else { continue };
                    for m in meta.fields(&mb, f.end) {
                        match m.tag {
                            tags::NAME => entry.name = meta.utf16(&m),
                            tags::UNIT => entry.unit = meta.utf16(&m),
                            tags::PIXEL_SIZE => entry.mpp = meta.f64_pair(&m),
                            tags::ORIGIN => entry.origin = meta.f64_pair(&m),
                            tags::TIMESTAMP => entry.timestamp = meta.u64_value(&m),
                            _ => {}
                        }
                    }
                }
                tags::IMAGE_DATA => {
                    let Some(db) = meta.child(&f) else { continue };
                    // The external-pyramid descriptor, present exactly when
                    // this entry has an `.ets`.
                    for d in meta.fields(&db, f.end) {
                        if d.tag != tags::EXTERNAL {
                            continue;
                        }
                        let Some(eb) = meta.child(&d) else { continue };
                        if let Some(rect) = meta.field(&eb, d.end, tags::RECT) {
                            let v = meta.i32s(&rect);
                            if v.len() == 4 && v[2] > 0 && v[3] > 0 {
                                entry.rect = Some((v[2] as u32, v[3] as u32));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        out.push(entry);
    }
    if out.is_empty() {
        return Err(Error::MissingField(
            "VSI: the .vsi metadata names no image entries".into(),
        ));
    }
    Ok(out)
}

/// Decode one `.vsi` preview strip-set into an [`Array`].
fn decode_preview(bytes: &[u8], p: &Preview) -> Result<Array> {
    let sample_type = p.sample_type()?;
    let channels = u32::from(p.samples.max(1));
    match p.compression {
        ifd::COMPRESSION_NONE => {
            let want = (p.width as usize)
                .checked_mul(p.height as usize)
                .and_then(|n| n.checked_mul(channels as usize * sample_type.bytes()))
                .ok_or_else(|| Error::InvalidFormat(format!("VSI: a {}x{} preview", p.width, p.height)))?;
            // The header may claim any size. Its samples are bytes of the
            // file, so an image of more bytes than the file is not whole,
            // however often its strips name the same ones.
            if want > bytes.len() {
                return Err(Error::InvalidFormat(format!(
                    "VSI: uncompressed preview needs {want} bytes, in a .vsi of {}",
                    bytes.len()
                )));
            }
            let mut data = Vec::with_capacity(want);
            for &strip in &p.strips {
                if data.len() >= want {
                    break;
                }
                let strip = strip_bytes(bytes, strip)?;
                data.extend_from_slice(&strip[..strip.len().min(want - data.len())]);
            }
            if data.len() < want {
                return Err(Error::InvalidFormat(format!(
                    "VSI: uncompressed preview holds {} bytes, needs {want}",
                    data.len()
                )));
            }
            data.truncate(want);
            to_native(&mut data, sample_type);
            Array::from_raw(
                data,
                [1, 1, p.height, p.width, channels],
                ChannelStorage::Interleaved,
                sample_type,
            )
        }
        ifd::COMPRESSION_J2K => {
            // Single-strip in every corpus file; a multi-strip J2K preview is
            // not a shape VSI writes and would need a fixture to get right.
            if p.strips.len() != 1 {
                return Err(Error::UnsupportedFormat(format!(
                    "VSI: JPEG 2000 preview in {} strips, expected 1",
                    p.strips.len()
                )));
            }
            decode_j2k(strip_bytes(bytes, p.strips[0])?, sample_type, channels, p.width, p.height)
        }
        c => Err(Error::UnsupportedFormat(format!(
            "VSI: .vsi preview compression {c}"
        ))),
    }
}

/// The bytes of a preview strip of `len` bytes at `off` of the `.vsi`.
///
/// # Errors
///
/// [`Error::InvalidFormat`] for a strip that does not lie inside the file.
/// Cut to the file's end, it would give other rows than the header states.
fn strip_bytes(bytes: &[u8], (off, len): (u64, u64)) -> Result<&[u8]> {
    usize::try_from(off)
        .ok()
        .zip(usize::try_from(len).ok())
        .and_then(|(off, len)| bytes.get(off..off.checked_add(len)?))
        .ok_or_else(|| Error::InvalidFormat(format!("VSI: preview strip of {len} bytes at {off} runs past the .vsi")))
}

/// Decode one `.ets` tile, by the compression its container declares.
///
/// Two shapes appear in the corpus, JPEG 2000 codestreams on the whole-slide
/// files and raw samples on the Z-stack. A code that is neither is refused by
/// number rather than guessed at, because the header states it, so an unknown
/// value is a fact about the file rather than a decode failure deeper down.
fn decode_tile(
    ets: &Ets,
    bytes: &[u8],
    sample_type: SampleType,
    channels: u32,
    w: u32,
    h: u32,
) -> Result<Array> {
    match ets.compression {
        ets::COMPRESSION_JPEG2000 => decode_j2k(bytes, sample_type, channels, w, h),
        ets::COMPRESSION_RAW => {
            let want = ets.raw_tile_bytes()?;
            if bytes.len() < want {
                return Err(Error::InvalidFormat(format!(
                    "VSI: raw .ets tile holds {} bytes, needs {want} for {w}x{h} x                      {channels} ch",
                    bytes.len()
                )));
            }
            let mut data = bytes[..want].to_vec();
            to_native(&mut data, sample_type);
            Array::from_raw(
                data,
                [1, 1, h, w, channels],
                ChannelStorage::Interleaved,
                sample_type,
            )
        }
        c => Err(Error::UnsupportedFormat(format!(
            "VSI: .ets compression {c}; this reader handles              {} (raw) and {} (JPEG 2000)",
            ets::COMPRESSION_RAW,
            ets::COMPRESSION_JPEG2000
        ))),
    }
}

/// Put uncompressed samples, which the file stores little-endian, in the order
/// of the machine, which is an [`Array`]'s.
fn to_native(samples: &mut [u8], sample_type: SampleType) {
    if cfg!(target_endian = "big") && sample_type.bytes() == 2 {
        samples.as_chunks_mut::<2>().0.iter_mut().for_each(|s| s.swap(0, 1));
    }
}

/// Decode one JPEG 2000 codestream, either an `.ets` tile or a `.vsi` preview.
///
/// The codestream is self-describing, so this checks it against what the
/// container said rather than trusting either alone: its size, and its
/// `channels` components, which is how many samples a pixel the caller copies
/// out of the result.
fn decode_j2k(bytes: &[u8], sample_type: SampleType, channels: u32, w: u32, h: u32) -> Result<Array> {
    let wide = sample_type != SampleType::U8;
    let mut tile = petunia_codec::jpeg2000::decode_tile(bytes, wide, w, h)?;
    if u32::from(tile.components) != channels {
        return Err(Error::InvalidFormat(format!(
            "VSI: a JPEG 2000 codestream of {} component(s) where the image has {channels}",
            tile.components
        )));
    }
    // The corpus encodes with `MCT = 1`, so the decoder has already run the
    // inverse ICT and the samples are RGB. A stream that left it off is
    // still valid JPEG 2000, so undo it here rather than return colour-
    // swapped pixels.
    if !wide && tile.components == 3 && !tile.mct_applied {
        petunia_codec::jpeg2000::color::ict_inverse_rgb8_inplace(&mut tile.data);
    }
    let (data, components) = (tile.data, tile.components);
    Array::from_raw(
        data,
        [1, 1, h, w, u32::from(components)],
        ChannelStorage::Interleaved,
        sample_type,
    )
}

/// The pixel model of an `.ets`, read from its first tile's codestream.
///
/// The ETS header's own type words are ambiguous, because all four fixtures
/// carry identical ones, so nothing in the corpus distinguishes a component
/// count from a compression code. The codestream is unambiguous, since `SIZ`
/// states the component count and bit depth outright. Asking the tile is the
/// answer the file supports, and it also means a fluorescence or 16-bit VSI
/// would be described correctly the first time one appeared.
fn ets_pixel_model(ets: &Ets) -> Result<(SampleType, u32)> {
    let declared = ets.pixel_model()?;
    // Raw tiles carry no header of their own, so the container's word is all
    // there is - and it is checked against the tile length instead.
    if ets.compression != ets::COMPRESSION_JPEG2000 {
        return Ok(declared);
    }
    let first = ets
        .any_tile(0)
        .ok_or_else(|| Error::InvalidFormat("VSI: .ets level 0 has no tile".into()))?;
    let header = ets.with_tile_bytes(&first, |bytes| {
        petunia_jpeg2000::codestream::parse_main_header(bytes).map_err(|e| {
            Error::InvalidFormat(format!("VSI: .ets tile is not a JPEG 2000 codestream: {e}"))
        })
    })?;
    let comps = header.siz.components.len();
    if comps == 0 {
        return Err(Error::InvalidFormat("VSI: .ets tile declares no components".into()));
    }
    let depth = header.siz.components[0].bit_depth();
    if header.siz.components.iter().any(|c| c.bit_depth() != depth) {
        return Err(Error::UnsupportedFormat(
            "VSI: .ets tile mixes component bit depths".into(),
        ));
    }
    let signed = header.siz.components[0].is_signed();
    if header.siz.components.iter().any(|c| c.is_signed() != signed) {
        return Err(Error::UnsupportedFormat("VSI: .ets tile mixes signed and unsigned components".into()));
    }
    let sample_type = match depth {
        1..=8 => SampleType::U8,
        9..=16 if signed => SampleType::I16,
        9..=16 => SampleType::U16,
        d => {
            return Err(Error::UnsupportedFormat(format!(
                "VSI: {d}-bit .ets tile"
            )));
        }
    };
    Ok((sample_type, comps as u32))
}

fn build(meta: &Meta, vsi: &Arc<dyn Source>, path: &Path) -> Result<Scan> {
    let entries = entries(meta)?;
    let previews = ifd::previews(meta.bytes()).unwrap_or_default();

    // Claim each preview for the entry whose byte span contains its first
    // strip. Ordering plays no part: a preview either sits inside an entry or
    // it does not.
    let mut claimed: BTreeMap<u32, &Preview> = BTreeMap::new();
    let mut slide_previews: Vec<&Preview> = Vec::new();
    for p in &previews {
        let at = p.strips.first().map(|s| s.0 as usize).unwrap_or(0);
        match entries.iter().find(|e| at >= e.span.0 && at < e.span.1) {
            Some(e) => {
                claimed.entry(e.id).or_insert(p);
            }
            None => slide_previews.push(p),
        }
    }

    let mut images: Vec<VsiImage> = Vec::new();
    let mut main: Option<usize> = None;
    for entry in &entries {
        let ets_file = ets_path(path, entry.id).filter(|p| p.exists());
        let image = match (&ets_file, entry.rect) {
            (Some(file), Some(base)) => {
                let source: Arc<dyn Source> = Arc::new(MmapSource::open(file)?);
                Some(pyramid_image(entry, Arc::new(Ets::open(source)?), base)?)
            }
            (Some(file), None) => {
                return Err(Error::InvalidFormat(format!(
                    "VSI: {} exists but the .vsi states no size for image {}",
                    file.display(),
                    entry.id
                )));
            }
            // The `.vsi` states an external pyramid and it is not there. This
            // has to be an error naming the file: every such entry *also*
            // carries a small inline preview, so falling back to it would open
            // the slide successfully at a few hundred pixels across - the exact
            // half-open this reader refuses a URL to avoid, arriving instead by
            // way of a `.vsi` copied without its directory.
            (None, Some((w, h))) => {
                let expected = ets_path(path, entry.id)
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| format!("stack{}/frame_t.ets", entry.id));
                return Err(Error::InvalidFormat(format!(
                    "VSI: {} is missing. Image {} ({}) is a {w}x{h} pyramid stored there, \
                     not in the .vsi - a .vsi without its _<basename>_ directory holds no \
                     slide pixels at all",
                    expected,
                    entry.id,
                    entry.name.as_deref().unwrap_or("unnamed"),
                )));
            }
            // No `.ets` and none declared: the entry's pixels, if it has any,
            // are its inline preview. `FocusPoints` has neither and drops out.
            (None, None) => claimed
                .get(&entry.id)
                .map(|p| static_image(entry, vsi, p))
                .transpose()?,
        };
        let Some(image) = image else { continue };
        if image.desc.role == ImageRole::Pyramid
            && ets_file.is_some()
            && main.is_none_or(|i| area(&images[i].desc) < area(&image.desc))
        {
            main = Some(images.len());
        }
        images.push(image);
    }

    // The main pyramid goes first so `default_image()` finds it without a
    // rule of its own; every other image keeps the file's order.
    if let Some(i) = main {
        let m = images.remove(i);
        images.insert(0, m);
    }
    if images.is_empty() {
        return Err(Error::InvalidFormat(
            "VSI: no image entry has any pixels - neither an .ets nor an inline preview".into(),
        ));
    }

    for p in slide_previews {
        // A slide-level preview that cannot be decoded is not worth failing the
        // whole slide for; the pyramid is already open.
        if let Ok(img) = preview_image(ImageRole::Thumbnail, "Thumbnail", vsi, p) {
            images.push(img);
        }
    }

    let properties = build_properties(&entries, &images, meta, path);
    Ok(Scan { images, properties })
}

fn area(d: &ImageDesc) -> u64 {
    u64::from(d.base_dimensions.0) * u64::from(d.base_dimensions.1)
}

fn axes_for(channels: u32) -> Axes {
    axes_for_zc(1, channels)
}

/// Axes for `planes` focal planes and `channels` samples.
///
/// Z is declared `Full` when the `.ets` carries more than one plane. The
/// container does not name that axis, as [`crate::ets`] explains, so the claim
/// that it is Z rather than T rests on the pixels. The corpus stack defocuses
/// symmetrically about its middle plane, which a time series does not do.
fn axes_for_zc(planes: u32, channels: u32) -> Axes {
    Axes {
        z: if planes > 1 { AxisExtent::full(planes) } else { AxisExtent::ABSENT },
        c: if channels > 1 { AxisExtent::full(channels) } else { AxisExtent::ABSENT },
        t: AxisExtent::ABSENT,
        dimension_order: DimensionOrder::default(),
    }
}

/// An `.ets`-backed pyramid.
fn pyramid_image(entry: &Entry, ets: Arc<Ets>, base: (u32, u32)) -> Result<VsiImage> {
    let (sample_type, channels) = ets_pixel_model(&ets)?;
    let axes = axes_for_zc(ets.planes, channels);
    let mut levels: Vec<VsiLevel> = Vec::new();
    for l in 0..ets.level_count() {
        let (w, h) = level_size(base, l);
        // A level whose declared size has collapsed to nothing is not
        // addressable; the pyramid simply ends there.
        if w == 0 || h == 0 {
            break;
        }
        let (cols, rows) = ets.grid(l).unwrap_or((0, 0));
        let need_cols = w.div_ceil(ets.tile_width);
        let need_rows = h.div_ceil(ets.tile_height);
        if cols < need_cols || rows < need_rows {
            return Err(Error::InvalidFormat(format!(
                "VSI: .ets level {l} stores a {cols}x{rows} tile grid but {w}x{h} needs \
                 {need_cols}x{need_rows}"
            )));
        }
        levels.push(VsiLevel::Ets {
            ets: Arc::clone(&ets),
            level: l,
            info: LevelInfo {
                width: w,
                height: h,
                tile_width: ets.tile_width,
                tile_height: ets.tile_height,
                downsample: f64::from(base.0) / f64::from(w.max(1)),
                sample_type,
                channel_storage: ChannelStorage::Interleaved,
                photometric: Photometric::from_samples(channels),
                axes,
            },
        });
    }
    let name = entry.name.clone().unwrap_or_else(|| format!("stack{}", entry.id));
    // `Overview` is the slide's macro image - a whole-slide scan at a tenth
    // the resolution - so it takes that role rather than reading as a second
    // main pyramid. Any other named pyramid keeps `Pyramid` and its name.
    let role = if name.eq_ignore_ascii_case("overview") {
        ImageRole::Macro
    } else {
        ImageRole::Pyramid
    };
    let facts = EtsFacts {
        quality: ets.quality,
        background: ets.background,
        dimension_count: ets.dimension_count,
        extra_extents: ets.extra_extents.clone(),
        pixel_type: ets.pixel_type,
        channels: ets.channels,
        compression: ets.compression,
    };
    Ok(VsiImage {
        desc: desc_for(role, &name, &levels, sample_type, channels),
        levels: levels.into_iter().map(std::sync::Arc::new).collect(),
        ets_facts: Some(facts),
    })
}

/// An entry whose only pixels are its inline `.vsi` preview.
fn static_image(entry: &Entry, vsi: &Arc<dyn Source>, preview: &Preview) -> Result<VsiImage> {
    let name = entry.name.clone().unwrap_or_else(|| format!("image{}", entry.id));
    preview_image(ImageRole::Pyramid, &name, vsi, preview)
}

/// The image of an inline preview, described from its IFD and decoded when it
/// is read.
///
/// # Errors
///
/// When the IFD states a sample width, compression or strip layout the
/// decode refuses, so such a preview is refused here as it was when it decoded
/// at open.
fn preview_image(role: ImageRole, name: &str, vsi: &Arc<dyn Source>, preview: &Preview) -> Result<VsiImage> {
    let sample_type = preview.sample_type()?;
    match preview.compression {
        ifd::COMPRESSION_NONE => {}
        ifd::COMPRESSION_J2K if preview.strips.len() == 1 => {}
        ifd::COMPRESSION_J2K => {
            return Err(Error::UnsupportedFormat(format!(
                "VSI: JPEG 2000 preview in {} strips, expected 1",
                preview.strips.len()
            )));
        }
        c => return Err(Error::UnsupportedFormat(format!("VSI: .vsi preview compression {c}"))),
    }
    let channels = u32::from(preview.samples.max(1));
    let levels = vec![VsiLevel::Static {
        info: LevelInfo {
            width: preview.width,
            height: preview.height,
            tile_width: preview.width,
            tile_height: preview.height,
            downsample: 1.0,
            sample_type,
            channel_storage: ChannelStorage::Interleaved,
            photometric: Photometric::from_samples(channels),
            axes: axes_for(channels),
        },
        vsi: Arc::clone(vsi),
        preview: preview.clone(),
    }];
    Ok(VsiImage {
        desc: desc_for(role, name, &levels, sample_type, channels),
        levels: levels.into_iter().map(std::sync::Arc::new).collect(),
        ets_facts: None,
    })
}

fn desc_for(
    role: ImageRole,
    name: &str,
    levels: &[VsiLevel],
    sample_type: SampleType,
    channels: u32,
) -> ImageDesc {
    let base = &levels[0].level_info();
    ImageDesc {
        role,
        name: Some(name.to_string()),
        base_dimensions: (base.width, base.height),
        level_count: levels.len(),
        sample_type,
        channel_storage: ChannelStorage::Interleaved,
        photometric: Photometric::from_samples(channels),
        // Mirrored from the level rather than rebuilt: the level knows how many
        // focal planes the `.ets` carries and this function does not.
        axes: base.axes,
    }
}

fn build_properties(
    entries: &[Entry],
    images: &[VsiImage],
    meta: &Meta,
    path: &Path,
) -> Metadata {
    let mut p = Metadata::new();
    p.insert(metadata::VENDOR, "olympus-vsi");

    // The slide's mpp is the *main pyramid's* mpp, not the first entry's. Each
    // entry carries its own - the overview's is ten times coarser and the focus
    // map's is three orders coarser - so picking by position would publish a
    // number belonging to a different image.
    let main = images.first().and_then(|i| i.desc.name.as_deref());
    let entry = entries
        .iter()
        .find(|e| e.name.as_deref() == main)
        .or_else(|| entries.iter().find(|e| e.rect.is_some()));
    if let Some(e) = entry {
        // Only publish an mpp when the file says what unit it is in and that
        // unit is microns. Every corpus image says `10^-6m^1`; an unrecognised
        // one means the number is not microns-per-pixel and must not be
        // presented as one.
        let micron = e.unit.as_deref() == Some(tags::UNIT_MICRON);
        if let (Some((x, y)), true) = (e.mpp, micron) {
            if x.is_finite() && x > 0.0 {
                p.insert(metadata::MPP_X, x.to_string());
            }
            if y.is_finite() && y > 0.0 {
                p.insert(metadata::MPP_Y, y.to_string());
            }
        }
        if let Some(u) = &e.unit {
            p.insert("vsi.unit", u.clone());
        }
        if let Some((x, y)) = e.origin {
            p.insert("vsi.origin_x", x.to_string());
            p.insert("vsi.origin_y", y.to_string());
        }
        if let Some(t) = e.timestamp {
            p.insert("vsi.acquisition_unix_time", t.to_string());
        }
        p.insert("vsi.stack_id", e.id.to_string());
    }

    // No objective power. The main image is named `20x` on both fixtures
    // and that is a name, not a stated magnification - the same field holds
    // `Overview` and `Sample Mask` on its siblings. Deriving one from the name
    // would be reading a label as a measurement, so none is published and the
    // name is surfaced as what it is.
    for (i, img) in images.iter().enumerate() {
        if let Some(n) = &img.desc.name {
            p.insert(format!("vsi.image{i}.name"), n.clone());
        }
    }
    for e in entries {
        if let (Some(n), Some((x, _))) = (&e.name, e.mpp) {
            p.insert(format!("vsi.image.{n}.mpp_x"), x.to_string());
        }
    }
    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
        p.insert("vsi.directory", format!("_{stem}_"));
    }
    p.insert("vsi.metadata_bytes", meta.bytes().len().to_string());

    // The main pyramid's `.ets` header. The pixel-type / channel / compression
    // words were unnameable while every fixture agreed on them; the Z-stack,
    // which is 1-channel 16-bit raw against the whole-slide files' 3-channel
    // 8-bit JPEG 2000, moved all three independently and settled them.
    if let Some(f) = images.first().and_then(|i| i.ets_facts.as_ref()) {
        p.insert("vsi.ets_quality", f.quality.to_string());
        p.insert(
            "vsi.ets_background",
            format!("#{:02x}{:02x}{:02x}", f.background[0], f.background[1], f.background[2]),
        );
        p.insert("vsi.ets_pixel_type", f.pixel_type.to_string());
        p.insert("vsi.ets_channels", f.channels.to_string());
        p.insert("vsi.ets_compression", f.compression.to_string());
        p.insert("vsi.ets_dimension_count", f.dimension_count.to_string());
        // Verbatim, because the container does not name these axes: the reader
        // reads the one populated slot as Z and a caller can see the rest.
        let dims: Vec<String> = f.extra_extents.iter().map(|v| v.to_string()).collect();
        p.insert("vsi.ets_dimensions", dims.join(","));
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
                icc_profile: None,
                default_plane: p.desc.middle_plane(),
            })
            .collect();
        petunia_core::Scan::from_parts(images, self.properties.clone(), 0)
    }
}

/// One addressable VSI image, either an `.ets` pyramid or one decoded preview.
pub struct VsiImage {
    desc: ImageDesc,
    levels: Vec<std::sync::Arc<VsiLevel>>,
    /// The `.ets` header words worth publishing, for a pyramid-backed image.
    ets_facts: Option<EtsFacts>,
}

/// The encoding an `.ets` header states for itself.
///
/// [`EtsFacts::unnamed`] is the part this reader will not interpret. All four
/// corpus files carry identical ETS headers, so nothing here could tell a
/// component count from a compression code. Publishing the words verbatim
/// means a future file that differs is one `petunia info` away from settling
/// it, without this reader having guessed in the meantime.
#[derive(Debug, Clone)]
struct EtsFacts {
    quality: u32,
    background: [u8; 3],
    dimension_count: u32,
    extra_extents: Vec<u32>,
    pixel_type: u32,
    channels: u32,
    compression: u32,
}

/// One resolution, either a level of an `.ets` or an inline `.vsi` preview,
/// decoded when it is read.
pub enum VsiLevel {
    Ets { ets: Arc<Ets>, level: usize, info: LevelInfo },
    Static { info: LevelInfo, vsi: Arc<dyn Source>, preview: Preview },
}

/// The bytes of a `w` by `h` region of `bpp` bytes a pixel.
///
/// # Errors
///
/// [`Error::InvalidOperation`] for more bytes than a buffer holds, which on a
/// 32-bit target is a read of 2 GiB.
fn read_len(w: u32, h: u32, bpp: usize) -> Result<usize> {
    (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(bpp))
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| Error::InvalidOperation {
            operation: "read",
            reason: format!("a region of {w} x {h} pixels of {bpp} bytes is more bytes than a buffer holds"),
        })
}

impl VsiLevel {
    fn bounds(&self, y: (u32, u32), x: (u32, u32)) -> Result<()> {
        let info = self.level_info();
        info.check_region((y.0, y.1), (x.0, x.1))
    }

    /// Decode the tiles covering `(y, x)` on `plane` and crop them into one
    /// HWC image.
    fn read_region(&self, plane: u32, y: (u32, u32), x: (u32, u32)) -> Result<Array> {
        let info = self.level_info();
        let channels = info.axes.c.size.max(1);
        let bpp = info.sample_type.bytes() * channels as usize;
        let (out_w, out_h) = (x.1 - x.0, y.1 - y.0);
        if out_w == 0 || out_h == 0 {
            return Ok(Array::new(
                [1, 1, out_h, out_w, channels],
                ChannelStorage::Interleaved,
                info.sample_type,
            ));
        }
        let mut out = petunia_core::array::zeroed_for(read_len(out_w, out_h, bpp)?, info.tiles_under(petunia_core::LevelRect::new(x.0, y.0, x.1, y.1)));
        self.read_region_into(plane, y, x, &mut out)?;
        Array::from_raw(
            out,
            [1, 1, out_h, out_w, channels],
            ChannelStorage::Interleaved,
            info.sample_type,
        )
    }

    /// Decode the tiles covering `(y, x)` on `plane` directly into `out`.
    fn read_region_into(&self, plane: u32, y: (u32, u32), x: (u32, u32), out: &mut [u8]) -> Result<()> {
        let info = self.level_info();
        let channels = info.axes.c.size.max(1);
        let bpp = info.sample_type.bytes() * channels as usize;
        let (out_w, out_h) = (x.1 - x.0, y.1 - y.0);
        if out_w == 0 || out_h == 0 {
            return Ok(());
        }
        let VsiLevel::Ets { ets, level, .. } = self else {
            unreachable!("static levels do not read tiles");
        };
        let (tw, th) = (ets.tile_width, ets.tile_height);
        let region = petunia_core::LevelRect::new(x.0, y.0, x.1, y.1);
        let jobs: Vec<Job<(u32, u32)>> = schedule::grid_jobs(region, (tw, th)).collect();

        // One pixel's worth of the container's background, for a tile the index
        // does not list. No corpus level has a gap - every grid is complete at
        // every level of all four files - but a sparse `.ets` is expressible,
        // and leaving a hole black would be a silent hole rather than the white
        // the file asks for. RGB takes the declared colour; anything else takes
        // full-scale, which is white for the grayscale the format also writes.
        let mut fill_buf = [0xffu8; 8];
        if info.sample_type == SampleType::U8 && channels == 3 {
            fill_buf[..3].copy_from_slice(&ets.background);
        }
        // A pixel of more samples than the buffer holds takes one of its own.
        let wide_fill;
        let fill: &[u8] = match fill_buf.get(..bpp) {
            Some(fill) => fill,
            None => {
                wide_fill = vec![0xffu8; bpp];
                &wide_fill
            }
        };
        let raw_want = if ets.compression == ets::COMPRESSION_RAW {
            ets.raw_tile_bytes()?
        } else {
            0
        };

        let fill_tile = |job: &Job<(u32, u32)>, dst: &mut DstRows| -> Result<()> {
            let (tx, ty) = job.unit;
            let Some(entry) = ets.tile(*level, tx, ty, plane) else {
                for row in dst.rows_mut() {
                    for px in row.chunks_exact_mut(bpp) {
                        px.copy_from_slice(fill);
                    }
                }
                return Ok(());
            };
            match ets.compression {
                ets::COMPRESSION_RAW => ets.with_tile_bytes(&entry, |bytes| {
                    if bytes.len() < raw_want {
                        return Err(Error::InvalidFormat(format!(
                            "VSI: raw .ets tile holds {} bytes, needs {raw_want} for {tw}x{th} x                              {channels} ch",
                            bytes.len()
                        )));
                    }
                    let src = job.src;
                    let had = petunia_core::LevelRect::new(
                        src.x0,
                        src.y0,
                        src.x1.min(tw),
                        src.y1.min(th),
                    );
                    schedule::copy_rect(&bytes[..raw_want], tw as usize * bpp, had, bpp, dst);
                    if cfg!(target_endian = "big") {
                        dst.rows_mut().for_each(|row| to_native(row, info.sample_type));
                    }
                    Ok(())
                }),
                ets::COMPRESSION_JPEG2000 => {
                    let tile = ets.with_tile_bytes(&entry, |bytes| {
                        decode_j2k(bytes, info.sample_type, channels, tw, th)
                    })?;
                    let src = job.src;
                    if src.x0 < tile.width() && src.y0 < tile.height() {
                        let had = petunia_core::LevelRect::new(
                            src.x0,
                            src.y0,
                            src.x1.min(tile.width()),
                            src.y1.min(tile.height()),
                        );
                        schedule::copy_rect(tile.as_slice(), tile.width() as usize * bpp, had, bpp, dst);
                    }
                    Ok(())
                }
                c => Err(Error::UnsupportedFormat(format!(
                    "VSI: .ets compression {c}; this reader handles                      {} (raw) and {} (JPEG 2000)",
                    ets::COMPRESSION_RAW,
                    ets::COMPRESSION_JPEG2000
                ))),
            }
        };
        // The tiles fill disjoint cells, so they decode on the read's threads
        // and paste directly into the destination buffer.
        schedule::run_into(Canvas::new(out, out_w, out_h, bpp)?, &jobs, fill_tile)
    }
}

/// Native `LevelBackend`.
///
/// `decode` *is* this reader's decode, and it carries no axis checks. Core runs
/// those once against `LevelInfo::axes` above the trait. The level is an
/// owned, shareable `Arc<dyn LevelBackend>`, so `Scan` holds it directly
/// instead of re-resolving it on every decode.
impl LevelBackend for VsiLevel {
    fn info(&self) -> &LevelInfo {
        self.level_info()
    }

    fn decode(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
    ) -> petunia_core::Result<petunia_core::Array> {
        let (plane, c) = (sel.plane, sel.c);
        let (y, x) = ((rect.y0, rect.y1), (rect.x0, rect.x1));
        self.bounds(y, x)?;
        let full = match self {
            VsiLevel::Static { vsi, preview, .. } => {
                let len = usize::try_from(vsi.len())
                    .map_err(|_| Error::InvalidFormat("VSI: the .vsi is too large to address".into()))?;
                decode_preview(&vsi.range(0, len)?, preview)?.crop(x.0, y.0, x.1 - x.0, y.1 - y.0)?
            }
            VsiLevel::Ets { .. } => self.read_region(plane.z, y, x)?,
        };
        // VSI stores interleaved samples, so a whole-image read is already the
        // answer and `select_channels` hands it straight back.
        Ok(full.select_channels(c.0, c.1)?.to_layout(layout))
    }

    fn decode_into(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
        out: &mut [u8],
    ) -> petunia_core::Result<()> {
        let info = self.level_info();
        let channels = info.axes.c.size.max(1);
        let bpp = info.sample_type.bytes() * channels as usize;
        let expected = read_len(rect.width(), rect.height(), bpp)?;
        if matches!(self, VsiLevel::Ets { .. })
            && sel.c == (0, channels)
            && layout == ChannelStorage::Interleaved
            && out.len() == expected
            && !rect.is_empty()
        {
            let (y, x) = ((rect.y0, rect.y1), (rect.x0, rect.x1));
            self.bounds(y, x)?;
            return self.read_region_into(sel.plane.z, y, x, out);
        }
        petunia_core::backend::fill_from(out, self.decode(rect, sel, layout)?.as_slice())
    }

    fn decode_tile(
        &self,
        col: u32,
        row: u32,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
    ) -> petunia_core::Result<petunia_core::Array> {
        if let VsiLevel::Ets { ets, level, info } = self {
            let (tw, th) = (ets.tile_width, ets.tile_height);
            let channels = info.axes.c.size.max(1);
            let x0 = col.saturating_mul(tw);
            let y0 = row.saturating_mul(th);
            if x0.saturating_add(tw) <= info.width
                && y0.saturating_add(th) <= info.height
                && let Some(entry) = ets.tile(*level, col, row, sel.plane.z)
            {
                let full = ets.with_tile_bytes(&entry, |bytes| {
                    decode_tile(ets, bytes, info.sample_type, channels, tw, th)
                })?;
                return Ok(full.select_channels(sel.c.0, sel.c.1)?.to_layout(layout));
            }
        }
        let info = self.level_info();
        let x0 = col * info.tile_width;
        let y0 = row * info.tile_height;
        let rect = petunia_core::LevelRect::new(
            x0,
            y0,
            (x0 + info.tile_width).min(info.width),
            (y0 + info.tile_height).min(info.height),
        );
        self.decode(rect, sel, layout)
    }
}

impl VsiLevel {
    pub(crate) fn level_info(&self) -> &LevelInfo {
        match self {
            VsiLevel::Ets { info, .. } | VsiLevel::Static { info, .. } => info,
        }
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    /// A preview may claim any size. One its strips do not fill is an error,
    /// with no memory set aside for the claim.
    #[test]
    fn a_preview_larger_than_its_strips_is_an_error() {
        let bytes: Vec<u8> = (0..12).collect();
        let preview = |width, height, strips| Preview {
            width,
            height,
            samples: 3,
            bits: 8,
            compression: ifd::COMPRESSION_NONE,
            photometric: 2,
            strips,
        };
        let whole = decode_preview(&bytes, &preview(2, 2, vec![(0, 6), (6, 6)])).unwrap();
        assert_eq!(whole.as_slice(), bytes);
        for (w, h) in [(2, 3), (1 << 20, 1 << 20), (u32::MAX, u32::MAX)] {
            assert!(decode_preview(&bytes, &preview(w, h, vec![(0, 12)])).is_err(), "{w}x{h}");
        }
    }

    /// A region is as many bytes as its samples, and one of more bytes than a
    /// buffer holds is an error. A product cut to the bits of a count would be
    /// a short buffer.
    #[test]
    fn a_region_larger_than_a_buffer_is_an_error() {
        for (w, h, bpp) in [(6753, 13196, 3), (0, 3, 3), (1 << 16, 1 << 15, 1), (1 << 16, 1 << 16, 3), (66_982, 76_963, 6)] {
            let bytes = u64::from(w) * u64::from(h) * bpp as u64;
            let len = isize::try_from(bytes).ok().map(isize::unsigned_abs);
            assert_eq!(read_len(w, h, bpp).ok(), len, "{w} x {h} pixels of {bpp} bytes");
        }
        // 2^64 bytes, which 64 bits wrap to none, and the largest there is.
        assert!(read_len(1 << 31, 1 << 31, 4).is_err());
        assert!(read_len(u32::MAX, u32::MAX, 6).is_err());
    }

    fn segment(marker: u8, body: &[u8]) -> Vec<u8> {
        [&[0xFF, marker][..], &(body.len() as u16 + 2).to_be_bytes(), body].concat()
    }

    /// A JPEG 2000 codestream of one grey component, 16 samples a side, whose
    /// one tile holds an empty packet.
    fn grey() -> Vec<u8> {
        codestream(1)
    }

    /// [`grey`] with a header that states `components` of them.
    fn codestream(components: u8) -> Vec<u8> {
        let siz: Vec<u8> = [0, 0]
            .into_iter()
            .chain([16u32, 16, 0, 0, 16, 16, 0, 0].iter().flat_map(|v| v.to_be_bytes()))
            .chain([0, components])
            .chain((0..components).flat_map(|_| [7, 1, 1]))
            .collect();
        [
            vec![0xFF, 0x4F],
            segment(0x51, &siz),
            segment(0x52, &[0, 0, 0, 1, 0, 0, 4, 4, 0, 1]),
            segment(0x5C, &[0x40, 9 << 3]),
            segment(0x90, &[0, 0, 0, 0, 0, 0, 0, 1]),
            vec![0xFF, 0x93, 0, 0xFF, 0xD9],
        ]
        .concat()
    }

    /// Level 0 of a container whose header and first tile say `channels`
    /// components, over `tiles` of 16 by 16 pixels side by side.
    fn level(channels: u32, tiles: &[&[u8]]) -> VsiLevel {
        let bytes = ets::container((16, 16), ets::PIXEL_U8, channels, ets::COMPRESSION_JPEG2000, tiles);
        let ets = Arc::new(Ets::open(Arc::new(petunia_core::MemSource::new(bytes))).unwrap());
        let info = LevelInfo {
            width: 16 * tiles.len() as u32,
            height: 16,
            tile_width: 16,
            tile_height: 16,
            downsample: 1.0,
            sample_type: SampleType::U8,
            channel_storage: ChannelStorage::Interleaved,
            photometric: Photometric::from_samples(channels),
            axes: axes_for_zc(1, channels),
        };
        VsiLevel::Ets { ets, level: 0, info }
    }

    /// A level's pixel model is its first tile's. A later tile of another
    /// component count is an error: it holds fewer bytes a pixel than the
    /// rows copied out of it are read at.
    #[test]
    fn a_tile_of_another_component_count_is_an_error() {
        let grey = grey();
        let whole = level(1, &[&grey, &grey]);
        assert_eq!(whole.read_region(0, (0, 16), (0, 32)).unwrap().as_slice(), [128u8; 512]);
        // The same tiles in a level of three components.
        let mixed = level(3, &[&grey, &grey]);
        let e = mixed.read_region(0, (0, 16), (0, 32)).unwrap_err().to_string();
        assert!(e.contains("1 component"), "{e}");
        let sel = petunia_core::Selection { plane: petunia_core::Plane::default(), c: (0, 3) };
        let e = LevelBackend::decode_tile(&mixed, 0, 0, sel, ChannelStorage::Interleaved).unwrap_err().to_string();
        assert!(e.contains("1 component"), "{e}");
    }

    /// Uncompressed samples are little-endian, as the file is, and an array's
    /// are in the order of the machine, whichever way they are read.
    #[test]
    fn uncompressed_samples_are_in_the_order_of_the_machine() {
        let samples: Vec<u16> = (0..256).map(|i| i * 0x0100 + 0x37).collect();
        let stored: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let bytes = ets::container((16, 16), ets::PIXEL_U16, 1, ets::COMPRESSION_RAW, &[&stored]);
        let VsiLevel::Ets { level, mut info, .. } = level(1, &[&grey()]) else { unreachable!() };
        info.sample_type = SampleType::U16;
        let ets = Arc::new(Ets::open(Arc::new(petunia_core::MemSource::new(bytes))).unwrap());
        let wide = VsiLevel::Ets { ets, level, info };
        let read = |a: Array| -> Vec<u16> { a.as_slice().as_chunks::<2>().0.iter().map(|&s| u16::from_ne_bytes(s)).collect() };
        assert_eq!(read(wide.read_region(0, (0, 16), (0, 16)).unwrap()), samples);
        let sel = petunia_core::Selection { plane: petunia_core::Plane::default(), c: (0, 1) };
        let tile = LevelBackend::decode_tile(&wide, 0, 0, sel, ChannelStorage::Interleaved).unwrap();
        assert_eq!(read(tile), samples);
        let mut of_file = preview(ifd::COMPRESSION_NONE, (16, 16), 1, vec![(0, 512)]);
        of_file.bits = 16;
        assert_eq!(read(decode_preview(&stored, &of_file).unwrap()), samples);
    }

    /// A level's pixel is as many samples as its first tile has components,
    /// and a read lays out one pixel of background for the cells without a
    /// tile, however many samples that is.
    #[test]
    fn a_level_of_many_components_reads_without_a_tile() {
        for components in [5u8, 9, 200] {
            let tile = codestream(components);
            let bytes = ets::container((16, 16), ets::PIXEL_U8, 3, ets::COMPRESSION_JPEG2000, &[&tile]);
            let ets = Ets::open(Arc::new(petunia_core::MemSource::new(bytes))).unwrap();
            assert_eq!(ets_pixel_model(&ets).unwrap(), (SampleType::U8, u32::from(components)));
            // A level twice as wide as its one tile: the second cell is empty.
            let VsiLevel::Ets { ets, level, mut info } = level(u32::from(components), &[&tile]) else { unreachable!() };
            info.width = 32;
            let wide = VsiLevel::Ets { ets, level, info };
            let empty = wide.read_region(0, (0, 16), (16, 32)).unwrap();
            assert_eq!(empty.as_slice(), vec![0xffu8; 256 * usize::from(components)]);
        }
    }

    fn preview(compression: u16, (width, height): (u32, u32), samples: u16, strips: Vec<(u64, u64)>) -> Preview {
        Preview { width, height, samples, bits: 8, compression, photometric: 2, strips }
    }

    /// An uncompressed preview is as many bytes of its file as it has
    /// samples. One that claims more than the file holds is refused, however
    /// often its strips name the same bytes: strips laid over each other
    /// would otherwise make an image many times the file.
    #[test]
    fn strips_over_the_same_bytes_do_not_make_a_larger_preview() {
        let bytes: Vec<u8> = (0..12).collect();
        let none = ifd::COMPRESSION_NONE;
        // 24 bytes of samples from 12 bytes of file, read twice.
        let e = decode_preview(&bytes, &preview(none, (2, 4), 3, vec![(0, 12), (0, 12)])).unwrap_err().to_string();
        assert!(e.contains("24 bytes"), "{e}");
        let many = vec![(0, 12); 1 << 16];
        assert!(decode_preview(&bytes, &preview(none, (512, 512), 3, many)).is_err());
        // Strips that overlap inside what the file holds still read.
        let twice = decode_preview(&bytes, &preview(none, (2, 2), 3, vec![(0, 6), (0, 6)])).unwrap();
        assert_eq!(twice.as_slice(), [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]);
        // A last strip longer than the rows left gives only those.
        let long = decode_preview(&bytes, &preview(none, (1, 3), 3, vec![(0, 6), (6, 6)])).unwrap();
        assert_eq!(long.as_slice(), &bytes[..9]);
    }

    /// A strip that ends past the file is an error. Cut to the file's end it
    /// would be an image of other rows than its header states, or a
    /// codestream that stops early.
    #[test]
    fn a_preview_strip_past_the_file_is_an_error() {
        let bytes: Vec<u8> = (0..12).collect();
        let none = ifd::COMPRESSION_NONE;
        for strips in [vec![(6, 100)], vec![(6, 12), (0, 6)], vec![(12, 6), (0, 6)], vec![(u64::MAX, 6), (0, 6)], vec![(0, u64::MAX)]] {
            let e = decode_preview(&bytes, &preview(none, (2, 1), 3, strips.clone())).err().unwrap_or_else(|| panic!("{strips:?}"));
            assert!(e.to_string().contains("past the .vsi"), "{strips:?}: {e}");
        }
        let grey = grey();
        let len = grey.len() as u64;
        let whole = decode_preview(&grey, &preview(ifd::COMPRESSION_J2K, (16, 16), 1, vec![(0, len)])).unwrap();
        assert_eq!(whole.as_slice(), [128u8; 256]);
        for strip in [(0, len + 1), (1, len), (len + 1, 0)] {
            let e = decode_preview(&grey, &preview(ifd::COMPRESSION_J2K, (16, 16), 1, vec![strip])).err().unwrap_or_else(|| panic!("{strip:?}"));
            assert!(e.to_string().contains("past the .vsi"), "{strip:?}: {e}");
        }
        // And one whose codestream is of another component count than its
        // header's samples.
        let e = decode_preview(&grey, &preview(ifd::COMPRESSION_J2K, (16, 16), 3, vec![(0, len)])).unwrap_err().to_string();
        assert!(e.contains("1 component"), "{e}");
    }

    #[test]
    fn ets_path_is_built_from_the_file_name() {
        let p = ets_path(Path::new("/data/vsi/test_001/test_001.vsi"), 10001).unwrap();
        assert_eq!(
            p,
            Path::new("/data/vsi/test_001/_test_001_/stack10001/frame_t.ets")
        );
    }

    /// The directory tracks the file name, not any name stored inside the file
    /// - neither fixture contains its own base name in ASCII or UTF-16.
    ///
    /// Renaming a slide therefore renames its directory too, which is what the
    /// corpus fixtures do.
    #[test]
    fn renaming_the_vsi_moves_the_expected_directory() {
        let p = ets_path(Path::new("renamed.vsi"), 1).unwrap();
        assert_eq!(p, Path::new("_renamed_/stack1/frame_t.ets"));
    }
}
