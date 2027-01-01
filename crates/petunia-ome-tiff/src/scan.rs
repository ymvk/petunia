// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! OME-TIFF `Scan`, `SeriesPyramid` and `Level`.
//!
//! `Scan::open` parses the TIFF + OME-XML once and exposes one
//! image per `<Image>` series. Each level dispatches reads
//! across the series's per-plane IFDs at one resolution, looking up the
//! right plane via the series's OME [`DimensionOrder`].
//!
//! The IFDs themselves decode through [`petunia_tiff`]'s engine. Each plane is
//! one [`InnerLevel`], and a read of several channels gathers them from their
//! planes with [`petunia_tiff::read_pages`]. What this module adds is which
//! IFD is which plane of which series, and what the OME-XML says about it.
//!
//! A file that stores its planes in dimension order has every page's decoder
//! made when it is opened. One whose metadata places them otherwise, or in the
//! other files of a set (`planes`), makes a page's when it is read.

use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use petunia_core::{
    metadata, Array, Axes, AxisExtent, ChannelDesc, ChannelStorage, DimensionOrder, Error, ImageDesc, ImageParts, ImageRole, LevelBackend,
    LevelInfo, LevelRect, Metadata, Note, Photometric, Plane, Result, Source,
};
use petunia_core::annotation::Annotations;
use petunia_tiff::ome::{holds_ome_element, is_ome_document};
use petunia_tiff::InnerLevel;

use crate::ome_xml::{self, OmeImage, OmeMetadata};
use crate::planes::{self, FileSet, Home, Layout, PlaneAt, PlaneMap, TiffFile};
use crate::roi::{self, Target};
use crate::tiff::{tags, Ifd, TiffReader};


/// An opened OME-TIFF container.
///
/// Holds the file's source plus all per-series pyramids the OME-XML
/// declares. Builds a [`petunia_core::Scan`]; each series is reachable via
/// its `images()` index.
pub struct Scan {
    /// Where the OME-XML is, for the regions drawn over the images.
    document: Document,
    /// What each series is in that document, in the scan's order.
    targets: Arc<[Target]>,
    pyramids: Vec<SeriesPyramid>,
    properties: Metadata,
    default_idx: usize,
    notes: Vec<Note>,
    mismatch: Option<String>,
}

/// The file whose OME-XML describes a scan.
#[derive(Clone)]
enum Document {
    /// The one opened.
    Here(Arc<dyn Source>),
    /// Another of its set.
    Beside(PathBuf),
}

impl Document {
    /// The OME-XML, read from the file, or `None` when it holds none.
    fn read(&self) -> Result<Option<String>> {
        let source = match self {
            Document::Here(source) => Arc::clone(source),
            Document::Beside(path) => petunia_core::source::open_file(path)?,
        };
        match metadata_alone(&*source)? {
            Some(text) => Ok(Some(text)),
            None => Ok(Some(TiffFile::new(source)?.description()?).filter(|text| holds_ome_element(text))),
        }
    }
}

impl Scan {
    /// Open the OME-TIFF at `path`, or the set of files it is one of.
    ///
    /// Any file of a set opens the whole set, whether it is one of its TIFFs or
    /// the `.companion.ome` or `.ome.xml` file that holds its metadata. The
    /// other files are looked for in the same folder.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] when the file cannot be opened, and
    /// [`Error::InvalidFormat`] or [`Error::UnsupportedFormat`] when it is not
    /// an OME-TIFF this reader can decode, or metadata alone with none of its
    /// TIFFs beside it.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        Self::parse(petunia_core::source::open_file(path)?, Some(path))
    }

    /// Parse an OME-TIFF over an already-open [`Source`], such as an in-memory
    /// buffer, positioned file reads, or another byte-range provider.
    ///
    /// [`Scan::open`] is this over the file ([`petunia_core::source::open_file`]).
    /// A source has no folder, so of a set this reads the planes that `source`
    /// itself holds.
    ///
    /// # Errors
    ///
    /// As [`Scan::open`].
    pub fn from_source(source: Arc<dyn Source>) -> Result<Self> {
        Self::parse(source, None)
    }

    /// [`Scan::open`] for a caller that has opened the file at `path` and
    /// walked its directories already. `reader` and `ifds` are what
    /// [`TiffReader::from_source`] returned for this `source`, and are not
    /// read again. Without a `path` it is [`Scan::from_source`].
    ///
    /// A caller that chose this reader by what the file holds
    /// ([`is_ome_tiff`](crate::is_ome_tiff)), with no name that says so, asks
    /// [`Scan::mismatch`] as well.
    ///
    /// # Errors
    ///
    /// As [`Scan::open`].
    pub fn from_parsed(source: Arc<dyn Source>, reader: TiffReader, ifds: Vec<Ifd>, path: Option<&Path>) -> Result<Self> {
        let file = TiffFile::from_parsed(Arc::clone(&source), reader, ifds);
        Self::build(source, Stored::Tiff(file), path)
    }

    /// What in the OME-XML does not fit the file opened, or `None` when it
    /// describes the file's pages.
    ///
    /// Software that crops, resizes or splits an OME-TIFF may keep the
    /// description it found, and the file then holds the metadata of another
    /// one. The scan reads what such metadata allows, as an OME-TIFF's name
    /// asks for. Where no name does, the file is better read without it.
    ///
    /// The metadata does not fit when it is cut off, describes no image, gives
    /// an image of the file another size than its pages have or more planes
    /// than the file has pages for, or places no plane in the file. Metadata
    /// that names a file which is not there is no mismatch, and is a note.
    pub fn mismatch(&self) -> Option<&str> {
        self.mismatch.as_deref()
    }

    fn parse(source: Arc<dyn Source>, path: Option<&Path>) -> Result<Self> {
        let stored = tiff_or_metadata(&source)?;
        Self::build(source, stored, path)
    }

    /// The scan of `source`, which holds `stored` and is the file at `path`.
    fn build(source: Arc<dyn Source>, stored: Stored, path: Option<&Path>) -> Result<Self> {
        let mut notes = Vec::new();
        let mut mismatch = None;
        // OME-XML lives in the first IFD's ImageDescription, or is the file.
        let (here, own) = match stored {
            Stored::Metadata(text) => (None, ome_xml::parse(&text)?),
            Stored::Tiff(file) => {
                let description = file.description()?;
                // A description that is not OME-XML makes one series.
                let own = if holds_ome_element(&description) { ome_xml::parse(&description)? } else { OmeMetadata::default() };
                if own.images.is_empty() && own.binary_only.is_none() {
                    mismatch = Some("it describes no image".to_owned());
                } else if !ends_whole(&description) {
                    mismatch = Some("it is cut off".to_owned());
                }
                (Some(file), own)
            }
        };
        let in_a_tiff = here.is_some();
        let own_uuid = own.uuid.clone();
        let mut document = Document::Here(Arc::clone(&source));
        let (mut ome, home) = match own.binary_only.as_ref().map(|b| b.metadata_file.as_deref().unwrap_or_default()) {
            Some(name) if own.images.is_empty() => match path.and_then(Path::parent).map(|dir| elsewhere(dir, name)) {
                Some(Ok((found, home, path))) => {
                    document = Document::Beside(path);
                    (found, home)
                }
                failed => {
                    let why = failed.and_then(Result::err).map_or_else(String::new, |e| format!(" ({e})"));
                    notes.push(Note::material(format!(
                        "This file's metadata is in {name}, which cannot be read from here{why}; reading its pages as one image without it"
                    )));
                    (own, Home::Here)
                }
            },
            _ if here.is_none() => (own, Home::MetadataOnly),
            _ => (own, Home::Here),
        };

        let declared = ome.images.len();
        let in_order = |file: &TiffFile| chains(file, &ome).into_iter().zip(&ome.images).map(|(chain, im)| (sizes_of(im, chain.len()), chain)).collect();
        let (here, layout) = planes::layout(&ome, home, here, own_uuid.as_deref(), path, in_order)?;
        let mut plans: Vec<SeriesPlan> = Vec::new();
        // The document's own number for each plan's image.
        let mut numbers: Vec<usize> = Vec::new();
        match layout {
            Layout::InOrder(note) => {
                notes.extend(note.map(Note::material));
                let file = here.ok_or_else(|| Error::InvalidFormat("OME-XML that names no TIFF".into()))?;
                plans.extend(chains(&file, &ome).into_iter().map(|chain| SeriesPlan::InOrder { file: Arc::clone(&file), chain }));
                numbers.extend(0..plans.len());
            }
            Layout::Mapped { set, maps, absent } => {
                if let Some(first) = absent.first() {
                    let files = if absent.len() == 1 { "a file that is".to_owned() } else { format!("{} files that are", absent.len()) };
                    notes.push(Note::material(format!("The metadata names {files} not there, such as {first}; the planes in them are left out")));
                }
                let mut kept = Vec::with_capacity(maps.len());
                for ((k, mut image), map) in std::mem::take(&mut ome.images).into_iter().enumerate().zip(maps) {
                    let Some(map) = map else {
                        notes.push(Note::material(format!("Image {k} is left out, as no page of it is there")));
                        continue;
                    };
                    if let Some(left_out) = map.left_out() {
                        notes.push(Note::material(format!("Image {k} has pages for {left_out}, and reads as those")));
                    }
                    let channels = &mut image.pixels.channels;
                    if channels.len() == map.declared[2] as usize {
                        *channels = map.kept[2].iter().map(|&c| channels[c as usize].clone()).collect();
                    }
                    kept.push(image);
                    numbers.push(k);
                    plans.push(SeriesPlan::Mapped { set: Arc::clone(&set), map: Arc::new(map) });
                }
                ome.images = kept;
                if plans.is_empty() {
                    let named = absent.first().map_or_else(String::new, |name| format!(", such as {name}"));
                    return Err(Error::InvalidFormat(format!("none of the pages this OME-XML names are there{named}")));
                }
            }
        }

        // One SeriesPyramid per series, the main one first.
        let mut series = Vec::with_capacity(plans.len());
        for (i, plan) in plans.iter().enumerate() {
            let (pyramid, rank) = SeriesPyramid::build(i, plan, ome.images.get(i))?;
            series.push((rank, i, pyramid));
        }
        series.sort_by_key(|(rank, i, _)| (*rank, *i));
        if in_a_tiff && mismatch.is_none() {
            mismatch = misfit(&series, &plans, &ome.images, &numbers);
        }
        // Of a set that holds an image per file, the one opened is meant.
        let default_idx = series.iter().position(|(_, i, _)| plans[*i].is_in_file_opened()).unwrap_or(0);
        let main = series.get(default_idx).and_then(|(_, i, _)| ome.images.get(*i));
        let properties = build_root_properties(&ome, main);
        let targets = series
            .iter()
            .filter(|(_, i, _)| numbers[*i] < declared)
            .map(|(_, i, pyramid)| Target { xml: numbers[*i], kept: plans[*i].kept().cloned(), channels: pyramid.channel_planes })
            .collect();
        let pyramids = series.into_iter().enumerate().map(|(k, (_, _, pyramid))| pyramid.at(k)).collect();

        Ok(Scan { document, targets, pyramids, properties, default_idx, notes, mismatch })
    }
}

/// Whether the OME-XML document `text` runs to the end tag of its `OME`
/// element. One that is cut off may still describe some of its images.
fn ends_whole(text: &str) -> bool {
    let last = text.rsplit_once("</").and_then(|(_, tag)| tag.split('>').next());
    last.and_then(|name| name.rsplit(':').next()).is_some_and(|name| name.trim_end() == "OME")
}

/// How the metadata does not fit the pages of the file opened.
///
/// `series` are the pyramids of the images, each with its place in `plans`,
/// the pages it has, in `images`, what the metadata says of it, and in
/// `numbers`, its number there.
fn misfit(series: &[(Rank, usize, SeriesPyramid)], plans: &[SeriesPlan], images: &[OmeImage], numbers: &[usize]) -> Option<String> {
    let mut ours = series.iter().filter(|(_, i, _)| plans[*i].is_in_file_opened()).peekable();
    if ours.peek().is_none() {
        return Some("it describes no page of this file".into());
    }
    ours.find_map(|(_, i, pyramid)| {
        // Pages whose metadata is not there are one image that it says
        // nothing of.
        let image = images.get(*i)?;
        let (stated, stored) = ((image.pixels.size_x, image.pixels.size_y), pyramid.desc.base_dimensions);
        if stated != stored {
            return Some(format!("its image {} is {} x {} pixels and the page {} x {}", numbers[*i], stated.0, stated.1, stored.0, stored.1));
        }
        let SeriesPlan::InOrder { chain, .. } = &plans[*i] else { return None };
        let planes = sizes_of(image, chain.len()).iter().fold(1, |n: u64, &size| n.saturating_mul(size.into()));
        (planes > chain.len() as u64).then(|| format!("its image {} has {planes} planes and the file {} pages for them", numbers[*i], chain.len()))
    })
}

/// What a file of a set is.
enum Stored {
    Tiff(TiffFile),
    /// An OME-XML file, with its text.
    Metadata(String),
}

/// Open `source` as a TIFF or, when it is none, as an OME-XML file.
fn tiff_or_metadata(source: &Arc<dyn Source>) -> Result<Stored> {
    TiffFile::new(Arc::clone(source)).map(Stored::Tiff).or_else(|e| match metadata_alone(&**source) {
        Ok(Some(text)) => Ok(Stored::Metadata(text)),
        _ => Err(e),
    })
}

/// The text of `source` when it is an OME-XML file.
fn metadata_alone(source: &dyn Source) -> Result<Option<String>> {
    let head = source.range(0, source.len().min(4096) as usize)?;
    let text = String::from_utf8_lossy(&head);
    if !is_ome_document(&text) {
        return Ok(None);
    }
    let len = usize::try_from(source.len()).map_err(|_| Error::InvalidFormat("an OME-XML file too large to read".into()))?;
    Ok(Some(String::from_utf8_lossy(&source.range(0, len)?).trim_start_matches('\u{feff}').to_owned()))
}

/// The metadata in the file `name` of `dir`, an OME-XML file or an OME-TIFF.
fn elsewhere(dir: &Path, name: &str) -> Result<(OmeMetadata, Home, PathBuf)> {
    let path: PathBuf = petunia_core::source::sibling(dir, name).ok_or_else(|| Error::InvalidFormat("it is not there".into()))?;
    let source = petunia_core::source::open_file(&path)?;
    let (ome, home) = match tiff_or_metadata(&source)? {
        Stored::Metadata(text) => (ome_xml::parse(&text)?, Home::MetadataOnly),
        Stored::Tiff(file) => {
            let ome = ome_xml::parse(&file.description()?)?;
            let uuid = ome.uuid.clone();
            (ome, Home::Sibling { path: path.clone(), uuid })
        }
    };
    if ome.images.is_empty() {
        return Err(Error::InvalidFormat("it describes no image".into()));
    }
    Ok((ome, home, path))
}

impl Scan {
    /// This parse, as the user-facing [`petunia_core::Scan`].
    ///
    /// This borrows rather than consumes. Every level is an `Arc`, so the call
    /// is a handful of refcount bumps and the reader's own accessors stay
    /// usable.
    pub fn to_scan(&self) -> petunia_core::Scan {
        let images = self
            .pyramids
            .iter()
            .map(|p| ImageParts {
                desc: p.desc.clone(),
                levels: p
                    .levels
                    .iter()
                    .map(|l| Arc::clone(l) as Arc<dyn petunia_core::LevelBackend>)
                    .collect(),
                channels: p.channels.clone(),
                icc_profile: p.icc.clone(),
                default_plane: p.plane_default(),
            })
            .collect();
        let scan = petunia_core::Scan::from_parts(images, self.properties.clone(), self.default_idx).with_notes(self.notes.clone());
        if self.targets.is_empty() {
            return scan;
        }
        let (document, targets) = (self.document.clone(), Arc::clone(&self.targets));
        scan.with_annotations(move || document.read()?.map_or_else(|| Ok(Annotations::default()), |xml| roi::read(&xml, &targets)))
    }
}

/// What the OME-XML's `<Channel>` elements say, in `petunia_core` terms.
///
/// Empty for an interleaved layout, where one `<Channel>` covers a whole RGB
/// triple and the samples inside it are red, green and blue by definition;
/// [`Photometric`] already states that. Empty too when the element count does
/// not match the stored channel count, because indexing a short list by channel
/// labels a fluorophore with its neighbour's name.
///
/// A channel with neither a name, a fluorophore nor a colour contributes an
/// entry with all three absent rather than being skipped, so the list stays
/// indexable. That entry says "the file states nothing about this channel",
/// which is what it means.
fn channel_descs(
    img_meta: Option<&OmeImage>,
    total_c: u32,
    storage: ChannelStorage,
) -> Vec<ChannelDesc> {
    if storage != ChannelStorage::Planar {
        return Vec::new();
    }
    let channels = match img_meta {
        Some(im) => &im.pixels.channels,
        None => return Vec::new(),
    };
    if channels.len() != total_c as usize {
        return Vec::new();
    }
    if channels
        .iter()
        .all(|c| c.name.is_none() && c.fluor.is_none() && c.color.is_none())
    {
        return Vec::new();
    }
    channels
        .iter()
        .map(|c| ChannelDesc {
            label: c.name.clone().or_else(|| c.fluor.clone()),
            color: c.color,
            window: None,
            active: true,
        })
        .collect()
}

/// One OME `<Image>` series, a pyramid of [`Level`]s with discoverable
/// `(Z, C, T)` axes.
pub struct SeriesPyramid {
    desc: ImageDesc,
    #[allow(dead_code)]
    series_idx: usize,
    levels: Vec<std::sync::Arc<Level>>,
    /// Raw embedded ICC profile from this series's base full-resolution IFD
    /// (TIFF tag 34675), if present.
    icc: Option<petunia_core::IccProfile>,
    /// What the OME-XML says about each channel, empty when it says nothing.
    /// See [`channel_descs`].
    channels: Vec<ChannelDesc>,
    /// Its channel planes, and the samples of each.
    channel_planes: (u32, u32),
    default_plane: Plane,
}

/// Where a series' planes are.
enum SeriesPlan {
    /// In the directories `chain` of `file`, in dimension order.
    InOrder { file: Arc<TiffFile>, chain: Vec<usize> },
    /// Where `map` says.
    Mapped { set: Arc<FileSet>, map: Arc<PlaneMap> },
}

impl SeriesPlan {
    /// The first page's file and directory, or `None` when there is none.
    fn first_page(&self) -> Result<Option<(Arc<TiffFile>, usize)>> {
        match self {
            SeriesPlan::InOrder { file, chain } => Ok(chain.first().map(|&i| (Arc::clone(file), i))),
            SeriesPlan::Mapped { set, map } => {
                let file = set.file(map.model.file)?;
                Ok(file.directory(map.model.page).map(|i| (file, i)))
            }
        }
    }

    /// The timepoints, focal planes and channel planes there are, where some
    /// are missing.
    fn kept(&self) -> Option<&[Vec<u32>; 3]> {
        match self {
            SeriesPlan::Mapped { map, .. } if map.sizes != map.declared => Some(&map.kept),
            _ => None,
        }
    }

    fn is_in_file_opened(&self) -> bool {
        match self {
            SeriesPlan::InOrder { .. } => true,
            SeriesPlan::Mapped { map, .. } => map.pages.iter().any(|(_, page)| page.file == planes::HERE),
        }
    }
}

impl SeriesPyramid {
    /// The plane a caller means by "the image".
    ///
    /// Multi-Z fluorescence (Xenium morphology etc.) wants the middle Z;
    /// single-plane series fall back to ZERO via integer division. Time starts
    /// at the first point, not the middle of the series. A series with planes
    /// missing gives the first plane it holds when that one is not whole.
    ///
    /// Inherent because `Scan::to_scan` needs it while building `ImageParts`.
    pub(crate) fn plane_default(&self) -> Plane {
        self.default_plane
    }

    /// The pyramid of `plan`, image `series_idx` of the metadata, and where it
    /// ranks among the scan's.
    fn build(series_idx: usize, plan: &SeriesPlan, img_meta: Option<&OmeImage>) -> Result<(Self, Rank)> {
        let Some((file, first)) = plan.first_page()? else {
            return Err(Error::InvalidFormat(format!(
                "series {series_idx} has no IFDs"
            )));
        };
        // The levels of each plane made now, and those every plane is like.
        let (per_plane, sizes): (Vec<Vec<InnerLevel>>, PlaneAt) = match plan {
            SeriesPlan::InOrder { file, chain } => {
                let sizes = img_meta.map_or([1, 1, chain.len() as u32], |im| sizes_of(im, chain.len()));
                (chain.iter().map(|&i| file.pyramid(i)).collect::<Result<_>>()?, sizes)
            }
            SeriesPlan::Mapped { set, map } => (vec![set.levels(map.model)?.to_vec()], map.sizes),
        };
        let [size_t, size_z, eff_c] = sizes;
        let dimension_order = parse_dim_order(img_meta.map_or("XYZCT", |im| im.pixels.dimension_order.as_str()));
        let plane_lookup = PlaneLookup {
            size_z,
            size_c: eff_c,
            size_t,
            dimension_order,
        };

        // Every plane has the same pyramid (the standard OME-TIFF convention).
        let n_resolutions = per_plane[0].len();
        for (p, levels) in per_plane.iter().enumerate() {
            if levels.len() != n_resolutions {
                return Err(Error::InvalidFormat(format!(
                    "series {series_idx} plane {p} has {} resolutions, expected {}",
                    levels.len(),
                    n_resolutions
                )));
            }
        }

        let channel_planes = (eff_c, per_plane[0][0].info.axes.c.size.max(1));
        // Compute downsamples from the base level (largest).
        let base_width = per_plane[0][0].info.width as f64;

        // Plane p's resolution r goes to level r's planes[p].
        let mut levels: Vec<Level> = Vec::with_capacity(n_resolutions);
        let mut per_plane: Vec<_> = per_plane.into_iter().map(Vec::into_iter).collect();
        for r in 0..n_resolutions {
            let planes: Vec<InnerLevel> = per_plane.iter_mut().filter_map(Iterator::next).collect();
            // Recompute downsample from this resolution's width.
            let mut info = planes[0].info.clone();
            info.downsample = base_width / info.width as f64;
            // Total logical channels = eff_c (OME-XML C planes, one IFD each)
            // times the inner chunky samples-per-pixel of one IFD.
            //   brightfield: eff_c=1, inner=3 -> 3 interleaved RGB channels
            //   fluorescence: eff_c=N, inner=1 -> N planar channels
            let inner_s = planes[0].info.axes.c.size.max(1);
            let total_c = eff_c.checked_mul(inner_s).ok_or_else(|| {
                Error::InvalidFormat(format!("series {series_idx} has {eff_c} channel planes of {inner_s} samples"))
            })?;
            let (channel_storage, photometric) = if eff_c == 1 && inner_s > 1 {
                (ChannelStorage::Interleaved, planes[0].info.photometric)
            } else if total_c == 1 {
                (ChannelStorage::Planar, Photometric::Grayscale)
            } else {
                (ChannelStorage::Planar, Photometric::Multichannel)
            };
            info.channel_storage = channel_storage;
            info.photometric = photometric;
            info.axes = build_axes(size_z, total_c, size_t, dimension_order);
            let pages = match plan {
                SeriesPlan::InOrder { .. } => Pages::InOrder(planes, plane_lookup),
                SeriesPlan::Mapped { set, map } => Pages::Mapped { set: Arc::clone(set), map: Arc::clone(map), resolution: r, resolutions: n_resolutions },
            };
            levels.push(Level {
                pages,
                info,
                samples: inner_s,
            });
        }

        // Embedded ICC color profile (TIFF tag 34675) lives in the base
        // full-resolution IFD. Scan this series's top-level plane IFDs and
        // take the first that carries it.
        let tops: &[usize] = match plan {
            SeriesPlan::InOrder { chain, .. } => chain,
            SeriesPlan::Mapped { .. } => &[first],
        };
        let icc = tops
            .iter()
            .find_map(|&top_idx| file.ifds[top_idx].get(tags::INTER_COLOR_PROFILE))
            .map(|e| file.reader.entry_profile(e))
            .transpose()?;

        let name = img_meta.and_then(|im| im.name.clone());
        let desc = ImageDesc {
            role: role_for(series_idx, name.as_deref()),
            name,
            base_dimensions: (levels[0].info.width, levels[0].info.height),
            level_count: levels.len(),
            sample_type: levels[0].info.sample_type,
            channel_storage: levels[0].info.channel_storage,
            photometric: levels[0].info.photometric,
            axes: levels[0].info.axes,
        };

        let channels = channel_descs(img_meta, desc.axes.c.size, desc.channel_storage);
        let middle = Plane { t: 0, z: desc.axes.z.size / 2 };
        let default_plane = match plan {
            SeriesPlan::Mapped { map, .. } if (0..eff_c).any(|c| map.page([0, middle.z, c]).is_none()) => {
                map.pages.first().map_or(middle, |([t, z, _], _)| Plane { t: *t, z: *z })
            }
            _ => middle,
        };

        // Shared only once every level is final.
        let levels = levels.into_iter().map(std::sync::Arc::new).collect();
        let pyramid = SeriesPyramid { desc, series_idx, levels, icc, channels, channel_planes, default_plane };
        Ok((pyramid, rank(&file.reader, &file.ifds[first])))
    }

    /// This pyramid as the scan's series `series_idx`.
    fn at(mut self, series_idx: usize) -> Self {
        self.series_idx = series_idx;
        self.desc.role = role_for(series_idx, self.desc.name.as_deref());
        self
    }
}

/// What puts one series before another. A full-size page comes before a reduced
/// one, then one with levels, then the wider one.
type Rank = (bool, bool, std::cmp::Reverse<u32>);

/// The rank of the series whose first page is `ifd`.
fn rank(reader: &TiffReader, ifd: &Ifd) -> Rank {
    let value = |tag| ifd.get(tag).and_then(|e| reader.entry_scalar_u32(e).ok()).unwrap_or(0);
    let is_reduced = (value(tags::NEW_SUBFILE_TYPE) & 0x1) != 0;
    (is_reduced, ifd.get(tags::SUB_IFDS).is_none(), std::cmp::Reverse(value(tags::IMAGE_WIDTH)))
}

/// One resolution of one series, dispatching per-plane decodes through the
/// series's [`DimensionOrder`].
pub struct Level {
    pages: Pages,
    /// Shared LevelInfo (geometry identical across planes; axes mirrored
    /// from the parent series).
    info: LevelInfo,
    /// Inner chunky samples-per-pixel of one IFD plane (3 for brightfield RGB,
    /// 1 for fluorescence).
    ///
    /// Total logical channels = `eff_c * samples`, and logical channel `k` is
    /// sample `k % samples` of IFD plane `k / samples`.
    samples: u32,
}

/// The pages of one resolution.
enum Pages {
    /// One [`InnerLevel`] per `(z, c, t)` plane at this resolution, indexed by
    /// [`PlaneLookup::index_for`].
    InOrder(Vec<InnerLevel>, PlaneLookup),
    /// Level `resolution` of the page that `map` gives for a plane, made when it
    /// is first read.
    Mapped { set: Arc<FileSet>, map: Arc<PlaneMap>, resolution: usize, resolutions: usize },
}

/// A plane's page, held by the level or shared with the file it is in.
enum Page<'a> {
    Held(&'a InnerLevel),
    Shared(Arc<Vec<InnerLevel>>, usize),
}

impl Deref for Page<'_> {
    type Target = InnerLevel;

    fn deref(&self) -> &InnerLevel {
        match self {
            Page::Held(level) => level,
            Page::Shared(levels, resolution) => &levels[*resolution],
        }
    }
}

/// Native `LevelBackend`.
///
/// There are no axis checks here. Core validates the `Selection` against
/// [`LevelInfo::axes`] once, above the trait, so a backend may assume it is in
/// range.
impl LevelBackend for Level {
    fn info(&self) -> &LevelInfo {
        self.level_info()
    }

    fn decode(
        &self,
        rect: LevelRect,
        sel: petunia_core::Selection,
        layout: ChannelStorage,
    ) -> Result<Array> {
        let (plane, c) = (sel.plane, sel.c);
        let s = self.samples;
        let (e0, e1) = (c.0 / s, c.1.saturating_sub(1) / s);
        let within = (c.0 - e0 * s, c.1 - e0 * s);
        // The whole requested channel range lives in a single IFD plane
        // (covers brightfield RGB `0..3` with s=3, and any single channel).
        if e0 == e1 {
            return self.page(plane, e0)?.read_region(rect, within, layout);
        }
        // Spans multiple IFD planes (multichannel fluorescence).
        let pages = self.pages(plane, e0, e1)?;
        petunia_tiff::read_pages(&pages.iter().map(Deref::deref).collect::<Vec<_>>(), s, within, rect, layout)
    }

    fn decode_into(
        &self,
        rect: LevelRect,
        sel: petunia_core::Selection,
        layout: ChannelStorage,
        out: &mut [u8],
    ) -> Result<()> {
        let (plane, c) = (sel.plane, sel.c);
        let s = self.samples;
        let (e0, e1) = (c.0 / s, c.1.saturating_sub(1) / s);
        let within = (c.0 - e0 * s, c.1 - e0 * s);
        if e0 == e1 {
            return self.page(plane, e0)?.read_region_into(rect, within, layout, out);
        }
        let pages = self.pages(plane, e0, e1)?;
        petunia_tiff::read_pages_into(&pages.iter().map(Deref::deref).collect::<Vec<_>>(), s, within, rect, layout, out)
    }

    fn prefetch(&self, tiles: &[(u32, u32)], sel: petunia_core::Selection) {
        for e in sel.c.0 / self.samples..sel.c.1.div_ceil(self.samples) {
            // A page that is not there is the read's error to give.
            if let Ok(page) = self.page(sel.plane, e) {
                page.prefetch_tiles(tiles);
            }
        }
    }
}

impl Level {
    pub(crate) fn level_info(&self) -> &LevelInfo {
        &self.info
    }

    /// The IFD plane that holds samples `e * samples..(e + 1) * samples` of
    /// `plane`, found through the series's dimension order or its plane map.
    fn page(&self, plane: Plane, e: u32) -> Result<Page<'_>> {
        match &self.pages {
            Pages::InOrder(planes, lookup) => {
                let plane_idx = lookup.index_for(plane.z, e, plane.t);
                planes.get(plane_idx).map(Page::Held).ok_or_else(|| {
                    Error::Parse(format!(
                        "plane_index {plane_idx} out of range for {} planes",
                        planes.len()
                    ))
                })
            }
            Pages::Mapped { set, map, resolution, resolutions } => {
                let what = || format!("channel plane {e} at timepoint {} and focal plane {}", plane.t, plane.z);
                let at = map
                    .page([plane.t, plane.z, e])
                    .ok_or_else(|| Error::InvalidFormat(format!("the OME-TIFF has no page for {}", what())))?;
                let levels = set.levels(at)?;
                let alike = levels.len() == *resolutions && {
                    let (page, level) = (&levels[*resolution].info, &self.info);
                    (page.width, page.height, page.sample_type, page.axes.c.size.max(1)) == (level.width, level.height, level.sample_type, self.samples)
                };
                if !alike {
                    return Err(Error::InvalidFormat(format!("the page of {} is not of the image's size, samples and levels", what())));
                }
                Ok(Page::Shared(levels, *resolution))
            }
        }
    }

    /// IFD planes `e0..=e1` of `plane`, in channel order.
    fn pages(&self, plane: Plane, e0: u32, e1: u32) -> Result<Vec<Page<'_>>> {
        (e0..=e1).map(|e| self.page(plane, e)).collect()
    }
}

#[derive(Debug, Clone, Copy)]
struct PlaneLookup {
    size_z: u32,
    /// Effective C (= OME size_c / samples_per_pixel).
    size_c: u32,
    size_t: u32,
    dimension_order: DimensionOrder,
}

impl PlaneLookup {
    fn index_for(&self, z: u32, c: u32, t: u32) -> usize {
        let z = (z as usize).min(self.size_z.saturating_sub(1) as usize);
        let c = (c as usize).min(self.size_c.saturating_sub(1) as usize);
        let t = (t as usize).min(self.size_t.saturating_sub(1) as usize);
        let zsz = self.size_z as usize;
        let csz = self.size_c as usize;
        let tsz = self.size_t as usize;
        match self.dimension_order {
            DimensionOrder::XYZCT => z + zsz * (c + csz * t),
            DimensionOrder::XYZTC => z + zsz * (t + tsz * c),
            DimensionOrder::XYCZT => c + csz * (z + zsz * t),
            DimensionOrder::XYCTZ => c + csz * (t + tsz * z),
            DimensionOrder::XYTZC => t + tsz * (z + zsz * c),
            DimensionOrder::XYTCZ => t + tsz * (c + csz * z),
        }
    }
}

fn build_axes(size_z: u32, size_c: u32, size_t: u32, order: DimensionOrder) -> Axes {
    Axes {
        z: AxisExtent::of(size_z),
        c: AxisExtent::of(size_c),
        t: AxisExtent::of(size_t),
        dimension_order: order,
    }
}

pub(crate) fn parse_dim_order(s: &str) -> DimensionOrder {
    match s {
        "XYZCT" => DimensionOrder::XYZCT,
        "XYZTC" => DimensionOrder::XYZTC,
        "XYCZT" => DimensionOrder::XYCZT,
        "XYCTZ" => DimensionOrder::XYCTZ,
        "XYTZC" => DimensionOrder::XYTZC,
        "XYTCZ" => DimensionOrder::XYTCZ,
        _ => DimensionOrder::XYZCT,
    }
}

/// The full-size pages of each image of `ome` in `file`, when the images' planes
/// are stored one after another. Without images, every page is one image's.
fn chains(file: &TiffFile, ome: &OmeMetadata) -> Vec<Vec<usize>> {
    let full = file.full_pages();
    if ome.images.is_empty() {
        // Reduced pages ahead of any full-size one are no copies of anything.
        let ahead = 0..full.first().copied().unwrap_or(file.ifds.len());
        return vec![ahead.chain(full).collect()];
    }
    let mut left = &full[..];
    let mut chains = Vec::with_capacity(ome.images.len());
    for img in &ome.images {
        // A `Channel` that leaves `SamplesPerPixel` out says nothing of how the
        // samples are stored, and the series' first IFD does: an RGB page
        // holds its three channels in one IFD. Taking one sample a plane for
        // it would count three IFDs for the series and take the next series'.
        let stored_samples = left
            .first()
            .and_then(|&i| file.ifds[i].get(tags::SAMPLES_PER_PIXEL))
            .and_then(|e| file.reader.entry_scalar_u32(e).ok());
        let samples_per_pixel = img
            .pixels
            .channels
            .first()
            .and_then(|c| c.samples_per_pixel)
            .or(stored_samples)
            .unwrap_or(1)
            .max(1);
        let size_c = img.pixels.size_c.max(1);
        let size_z = img.pixels.size_z.max(1);
        let size_t = img.pixels.size_t.max(1);
        let eff_c = (size_c / samples_per_pixel).max(1);
        // The XML's sizes are a file's own claim. No series holds more planes
        // than there are IFDs left, whatever it says.
        let plane_count = (eff_c as u64).saturating_mul(size_z as u64).saturating_mul(size_t as u64).min(left.len() as u64);
        let (chain, rest) = left.split_at(plane_count as usize);
        chains.push(chain.to_vec());
        left = rest;
    }
    chains
}

/// The timepoints, focal planes and channel planes of an image whose planes
/// are `pages` pages.
///
/// The channel planes are read from the pages rather than from the OME-XML's
/// `SizeC / SamplesPerPixel`. The two disagree for PlanarConfiguration=2 RGB
/// (`SizeC=3` stored as a single planar IFD with `SamplesPerPixel=3`), as the
/// channels live inside one IFD, so there is one channel plane and the inner
/// samples-per-pixel supply the 3 channels, not a double-counted 9. Sizes whose
/// product passes the number of pages (or a u32) describe more planes than the
/// file holds. The division is then 0, and one channel plane per (z, t) stands.
fn sizes_of(image: &OmeImage, pages: usize) -> PlaneAt {
    let (size_z, size_t) = (image.pixels.size_z.max(1), image.pixels.size_t.max(1));
    let per_stack = (size_z as u64).saturating_mul(size_t as u64);
    [size_t, size_z, ((pages as u64 / per_stack) as u32).max(1)]
}

/// The role a series carries.
///
/// OME-XML has no role attribute, so the *name* is the only place the
/// distinction can survive, and it is where every writer that records one puts
/// it. petunia's own OME-TIFF writer emits `Name="label"`, `"macro"` or
/// `"thumbnail"`, and the same words are what other tools use when they export
/// a slide's associated images.
///
/// Series 0 is always the pyramid, whatever it is called.
/// [`rank`] has already put the largest non-reduced image
/// there, so this is not a guess about ordering; it is what stops a file
/// whose only image happens to be named "macro" from coming back with no
/// pyramid at all.
fn role_for(series_idx: usize, name: Option<&str>) -> ImageRole {
    if series_idx == 0 {
        return ImageRole::Pyramid;
    }
    match name.map(|n| n.trim().to_ascii_lowercase()).as_deref() {
        Some("label") => ImageRole::Label,
        // "overview" is what several vendors call the macro image, and the
        // conversion from those readers writes the name through unchanged.
        Some("macro") | Some("overview") => ImageRole::Macro,
        Some("thumbnail") | Some("thumb") => ImageRole::Thumbnail,
        // A genuine multi-series file - scenes, wells, timepoints - has
        // names that mean something else entirely, and every one of those
        // series is a pyramid.
        _ => ImageRole::Pyramid,
    }
}

/// The scan's properties, those of an image being `main`'s.
fn build_root_properties(ome: &OmeMetadata, main: Option<&OmeImage>) -> Metadata {
    let mut p = Metadata::new();
    p.insert(metadata::VENDOR, "ome-tiff");
    // OME-XML carries an objective block, so unlike OME-Zarr this format can
    // answer a magnification target. Absent from plenty of real files.
    if let Some(mag) = ome.nominal_magnification {
        p.insert(metadata::OBJECTIVE_POWER, mag.to_string());
    }
    if let Some(img) = main {
        // Already converted to micrometers from each axis's own
        // `PhysicalSize*Unit` at parse time.
        if let Some(mpp) = img.pixels.physical_size_x {
            p.insert(metadata::MPP_X, mpp.to_string());
        }
        if let Some(mpp) = img.pixels.physical_size_y {
            p.insert(metadata::MPP_Y, mpp.to_string());
        }
        // Focal-plane spacing. Parsed (and unit-converted) all along, but never
        // surfaced, so an OME-TIFF Z-stack's step size was silently discarded.
        if let Some(spacing) = img.pixels.physical_size_z {
            p.insert(metadata::MPP_Z, spacing.to_string());
        }
        p.insert("ome.image_id", &img.id);
        if let Some(name) = &img.name {
            p.insert("ome.image_name", name);
        }
        p.insert("ome.size_x", img.pixels.size_x.to_string());
        p.insert("ome.size_y", img.pixels.size_y.to_string());
        p.insert("ome.size_z", img.pixels.size_z.to_string());
        p.insert("ome.size_c", img.pixels.size_c.to_string());
        p.insert("ome.size_t", img.pixels.size_t.to_string());
        p.insert("ome.dimension_order", &img.pixels.dimension_order);
        p.insert("ome.pixel_type", &img.pixels.pixel_type);
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_zero_is_always_the_pyramid() {
        assert_eq!(role_for(0, Some("label")), ImageRole::Pyramid);
        assert_eq!(role_for(0, None), ImageRole::Pyramid);
    }

    #[test]
    fn associated_names_route_to_roles() {
        assert_eq!(role_for(1, Some("label")), ImageRole::Label);
        assert_eq!(role_for(2, Some("macro")), ImageRole::Macro);
        assert_eq!(role_for(2, Some("overview")), ImageRole::Macro);
        assert_eq!(role_for(3, Some("thumbnail")), ImageRole::Thumbnail);
        // Names arrive from other tools' XML, so matching is forgiving about
        // case and surrounding space.
        assert_eq!(role_for(1, Some(" Label ")), ImageRole::Label);
        assert_eq!(role_for(1, Some("MACRO")), ImageRole::Macro);
    }

    #[test]
    fn other_series_stay_pyramids() {
        // A genuine multi-series file: scenes, wells, channels by name.
        assert_eq!(role_for(1, Some("Scene #2")), ImageRole::Pyramid);
        assert_eq!(role_for(1, None), ImageRole::Pyramid);
        assert_eq!(role_for(4, Some("A1 field 0")), ImageRole::Pyramid);
    }

    /// A source that is not local, and keeps the ranges it is told of.
    struct Far {
        bytes: Vec<u8>,
        told: std::sync::Mutex<Vec<std::ops::Range<u64>>>,
    }

    impl petunia_core::Source for Far {
        fn len(&self) -> u64 {
            self.bytes.len() as u64
        }

        fn range(&self, offset: u64, len: usize) -> Result<std::borrow::Cow<'_, [u8]>> {
            Ok(self.bytes[offset as usize..][..len].into())
        }

        fn is_local(&self) -> bool {
            false
        }

        fn prefetch(&self, ranges: &[std::ops::Range<u64>]) {
            self.told.lock().unwrap().extend_from_slice(ranges);
        }
    }

    /// `n` pages of 8 x 8 grey pixels in four tiles, those of page `p` from
    /// [`tile`]`(p, 0)` on.
    fn pages(n: u32) -> (Arc<Far>, Vec<InnerLevel>) {
        let mut bytes = b"II*\0\x08\0\0\0".to_vec();
        for p in 0..n {
            let at = 8 + 512 * p;
            let entries = [(256, 1, 8), (257, 1, 8), (258, 1, 8), (262, 1, 1), (322, 1, 4), (323, 1, 4), (324, 4, at + 128), (325, 4, at + 144)];
            bytes.extend(8u16.to_le_bytes());
            for (tag, count, value) in entries {
                bytes.extend([u16::to_le_bytes(tag), 4u16.to_le_bytes()].concat());
                bytes.extend([u32::to_le_bytes(count), value.to_le_bytes()].concat());
            }
            bytes.extend(if p + 1 < n { at + 512 } else { 0 }.to_le_bytes());
            bytes.resize(at as usize + 128, 0);
            bytes.extend((0..4).flat_map(|i| (tile(p, i).start as u32).to_le_bytes()));
            bytes.extend([16u32; 4].iter().flat_map(|v| v.to_le_bytes()));
            bytes.resize(at as usize + 512, 0);
        }
        let far = Arc::new(Far { bytes, told: Default::default() });
        let source: Arc<dyn petunia_core::Source> = Arc::clone(&far) as _;
        let (reader, ifds) = petunia_tiff::TiffReader::from_source(Arc::clone(&source)).unwrap();
        let levels = ifds.iter().map(|ifd| InnerLevel::from_ifd(Arc::clone(&source), &reader, ifd).unwrap()).collect();
        (far, levels)
    }

    /// Where tile `i` of page `p` is.
    fn tile(p: u32, i: u32) -> std::ops::Range<u64> {
        let at = u64::from(8 + 512 * p + 192 + 16 * i);
        at..at + 16
    }

    /// A walk over a slide that is far away says which tiles it will read, of
    /// the plane and the channels it reads.
    #[test]
    fn a_walk_says_which_tiles_of_its_pages_come_next() {
        let (far, planes) = pages(4);
        let axes = build_axes(2, 2, 1, DimensionOrder::XYZCT);
        let info = LevelInfo { axes, ..planes[0].info.clone() };
        let lookup = PlaneLookup { size_z: 2, size_c: 2, size_t: 1, dimension_order: DimensionOrder::XYZCT };
        let level = Level { pages: Pages::InOrder(planes, lookup), info, samples: 1 };
        for (z, c, on) in [(0, (0, 2), vec![0, 2]), (1, (0, 2), vec![1, 3]), (1, (1, 2), vec![3])] {
            level.prefetch(&[(1, 0), (0, 1)], petunia_core::Selection { plane: Plane { z, ..Plane::ZERO }, c });
            let want: Vec<_> = on.iter().flat_map(|&p| [tile(p, 1), tile(p, 2)]).collect();
            assert_eq!(std::mem::take(&mut *far.told.lock().unwrap()), want, "plane {z}, channels {c:?}");
        }
    }

    /// A TIFF of `n` grey pages of 8 x 6 pixels, the first with `description`.
    fn described(description: &str, n: u32) -> Arc<dyn Source> {
        let mut bytes = b"II*\0\x08\0\0\0".to_vec();
        for p in 0..n {
            let at = bytes.len() as u32;
            let text = if p == 0 { description } else { "no description" };
            let (text_at, pixels_at) = (at + 2 + 9 * 12 + 4, at + 2 + 9 * 12 + 4 + text.len() as u32);
            let entries = [
                (256, 4, 1, 8),
                (257, 4, 1, 6),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (270, 2, text.len() as u32, text_at),
                (273, 4, 1, pixels_at),
                (278, 4, 1, 6),
                (279, 4, 1, 48),
            ];
            bytes.extend(9u16.to_le_bytes());
            for (tag, ty, count, value) in entries {
                bytes.extend([u16::to_le_bytes(tag), u16::to_le_bytes(ty)].concat());
                bytes.extend([u32::to_le_bytes(count), u32::to_le_bytes(value)].concat());
            }
            bytes.extend(if p + 1 < n { pixels_at + 48 } else { 0 }.to_le_bytes());
            bytes.extend(text.as_bytes());
            bytes.extend([p as u8; 48]);
        }
        Arc::new(petunia_core::MemSource::new(bytes))
    }

    fn image(sizes: &str, tiff_data: &str) -> String {
        format!(r#"<Image ID="a"><Pixels DimensionOrder="XYZCT" Type="uint8" {sizes} SizeC="1" SizeT="1" PhysicalSizeX="0.5">{tiff_data}</Pixels></Image>"#)
    }

    /// The metadata of a file that was cropped, resized, split or cut short is
    /// told from that of the file it is in.
    #[test]
    fn metadata_of_other_pages_is_a_mismatch() {
        let three = r#"SizeX="8" SizeY="6" SizeZ="3""#;
        let single = image(&three.replace('3', "1"), "");
        let set = |file: &str| image(three, &format!(r#"<TiffData FirstZ="0" IFD="0"><UUID FileName="{file}">urn:uuid:{file}</UUID></TiffData>"#));
        let mismatch = |text: &str| Scan::from_source(described(text, 3)).unwrap().mismatch().map(str::to_owned);
        for fits in [
            format!("<OME>{}</OME>", image(three, "")),
            format!("<OME>{}</OME >\n<!-- written last -->\n", image(three, "<TiffData/>")),
            format!(r#"<?xml version="1.0"?><x:OME xmlns:x="o">{}</x:OME>"#, image(three, r#"<TiffData IFD="2"/><TiffData FirstZ="1" IFD="0"/><TiffData FirstZ="2" IFD="1"/>"#)),
            // A page no image names is no harm, and neither are planes that the
            // metadata places nowhere.
            format!("<OME>{single}</OME>"),
            format!("<OME>{}</OME>", image(three, r#"<TiffData FirstZ="1" IFD="0" PlaneCount="1"/>"#)),
            // The file under the name it had, and the metadata of a set that is
            // not there, which a note says.
            format!("<OME>{}</OME>", set("a")),
            r#"<OME><BinaryOnly MetadataFile="set.companion.ome"/></OME>"#.to_owned(),
        ] {
            assert_eq!(mismatch(&fits), None, "{fits}");
        }
        for (text, why) in [
            (String::new(), "it describes no image"),
            ("<OME></OME>".into(), "it describes no image"),
            (format!("<OME>{}", image(three, "@").split_once('@').unwrap().0), "it describes no image"),
            (format!("<OME>{single}"), "it is cut off"),
            (format!("<OME>{}</OME>", image(r#"SizeX="8" SizeY="7" SizeZ="3""#, "")), "its image 0 is 8 x 7 pixels and the page 8 x 6"),
            (format!("<OME>{}{}</OME>", single, image(r#"SizeX="4" SizeY="6" SizeZ="2""#, "")), "its image 1 is 4 x 6 pixels and the page 8 x 6"),
            (format!("<OME>{}</OME>", image(r#"SizeX="8" SizeY="6" SizeZ="4""#, "<TiffData/>")), "its image 0 has 4 planes and the file 3 pages for them"),
        ] {
            assert_eq!(mismatch(&text).as_deref(), Some(why), "{text}");
        }
    }

    /// Directories that were walked already give the scan that walking them
    /// again gives, with the folder that the other files of a set are in.
    #[test]
    fn a_parsed_file_is_the_file_opened() {
        let dir = std::env::temp_dir().join(format!("petunia-ome-tiff-parsed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let place = |z: u32, file: &str| format!(r#"<TiffData FirstZ="{z}" PlaneCount="1"><UUID FileName="{file}">urn:uuid:{file}</UUID></TiffData>"#);
        let text = format!(r#"<OME UUID="urn:uuid:a.tif">{}</OME>"#, image(r#"SizeX="8" SizeY="6" SizeZ="2""#, &(place(0, "a.tif") + &place(1, "b.tif"))));
        let source = described(&text, 1);
        for name in ["a.tif", "b.tif"] {
            std::fs::write(dir.join(name), source.range(0, source.len() as usize).unwrap()).unwrap();
        }
        let parsed = |path: Option<&Path>| {
            let (reader, ifds) = TiffReader::from_source(Arc::clone(&source)).unwrap();
            let scan = Scan::from_parsed(Arc::clone(&source), reader, ifds, path).unwrap();
            assert_eq!(scan.mismatch(), None);
            scan.to_scan()
        };
        let path = dir.join("a.tif");
        let planes = |scan: &petunia_core::Scan| (scan.image(0).unwrap().axes().z.size, scan.notes().to_vec());
        assert_eq!(planes(&parsed(Some(&path))), planes(&Scan::open(&path).unwrap().to_scan()));
        assert_eq!(planes(&parsed(Some(&path))), (2, Vec::new()));
        assert_eq!(planes(&parsed(None)), planes(&Scan::from_source(Arc::clone(&source)).unwrap().to_scan()));
        assert_eq!(planes(&parsed(None)).0, 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
