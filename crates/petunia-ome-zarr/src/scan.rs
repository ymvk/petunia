// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The OME-Zarr (NGFF) reader, built from [`Scan`], [`SeriesPyramid`] and
//! [`Level`].
//!
//! An `Image` carries only photometric samples per pixel, which is always 1
//! for OME-Zarr because every Zarr cell holds one scalar. The logical channel
//! axis is exposed through [`petunia_core::Axes::c`]. A
//! [`petunia_core::Region`] with no `c` range reads every channel, and one
//! channel is `.c(k..k + 1)`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use petunia_core::{ChannelStorage, Error, ImageDesc, ImageRole, Metadata, Note, Photometric, Plane, Result};
use petunia_core::ImageParts;
use petunia_zarr::DirStore;

use crate::metadata::{load_from_store, ImageLabel, Multiscale, StoreContents};

mod level;

pub use level::Level;
use level::{build_axes, open_all_levels};

/// Where a store's values are, in a directory, an `.ozx` archive or a
/// remote store.
type Storage = Arc<dyn petunia_zarr::Store>;

/// The error for what is wrong with the store at `url`. It names the address
/// without the password or the signature it may carry.
#[cfg(feature = "remote")]
fn at_url(url: &str, why: &str) -> Error {
    Error::InvalidFormat(format!("{}: {why}", petunia_remote::operator::shown(url)))
}

/// Whether a URL names a `.ozx` archive rather than a directory-backed store.
///
/// The test is the extension alone, on the path segment with any query string
/// or fragment stripped. Probing the object's magic bytes would cost a request
/// before the store is even built, and a presigned URL routinely carries a
/// query.
#[cfg(feature = "remote")]
fn url_names_ozx(url: &str) -> bool {
    let path = url.split(['?', '#']).next().unwrap_or(url);
    path.rsplit('/')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase()
        .ends_with(".ozx")
}

/// An opened OME-Zarr directory, holding the filesystem store, the parsed
/// multiscales metadata, and one [`SeriesPyramid`] per `multiscales` entry.
pub struct Scan {
    root: PathBuf,
    pyramids: Vec<SeriesPyramid>,
    labels: Vec<LabelSeries>,
    metadata: Metadata,
    /// The labels left out because they would not open.
    notes: Vec<Note>,
}

/// One label image from the store's `labels/` group, a readable pyramid plus
/// the `image-label` block saying what its integer samples mean.
///
/// It is kept off `Scan::images`. See [`crate::metadata::LabelledImage`] for
/// why a segmentation mask is not the same kind of thing as petunia's
/// `ImageRole::Label`.
pub struct LabelSeries {
    path: String,
    label: ImageLabel,
    pyramid: SeriesPyramid,
}

impl LabelSeries {
    /// Store-relative path of the label group, e.g. `"labels/0"`.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Colours, per-value properties and the source-image link.
    pub fn label(&self) -> &ImageLabel {
        &self.label
    }

    /// The label image itself, a full pyramid read like any other.
    pub fn pyramid(&self) -> &SeriesPyramid {
        &self.pyramid
    }
}

impl Scan {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        // `.ozx` (zipped OME-Zarr per RFC-9): single-file container with the
        // OME-Zarr root at the ZIP root. Detect by file extension.
        if path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("ozx"))
                .unwrap_or(false)
        {
            return Self::open_ozx(path);
        }
        let root = path.to_path_buf();
        let store: Storage = Arc::new(DirStore::new(&root));
        let contents = load_from_store(&root)?;
        if contents.images.is_empty() {
            return Err(Error::InvalidFormat(format!(
                "no multiscales defined in {root:?}"
            )));
        }
        Self::from_store(root, store, contents, true)
    }

    fn open_ozx(path: &Path) -> Result<Self> {
        Self::from_ozx(crate::ozx::OzxStore::open(path)?, path.to_path_buf())
    }

    /// Build a `Scan` over an already-opened `.ozx` archive.
    ///
    /// `label` is what the container reports as its root, a path locally and
    /// the URL remotely.
    fn from_ozx(store: crate::ozx::OzxStore, label: PathBuf) -> Result<Self> {
        let local = store.is_local();
        let store: Storage = Arc::new(store);
        let contents = load_from_store_via_get(store.as_ref())?;
        if contents.images.is_empty() {
            return Err(Error::InvalidFormat(format!(
                "no multiscales defined in {}",
                label.display()
            )));
        }
        Self::from_store(label, store, contents, local)
    }

    /// Open a remote OME-Zarr store (available behind the `remote` feature).
    #[cfg(feature = "remote")]
    pub fn open_remote(url: &str) -> Result<Self> {
        Self::open_remote_with(url, &petunia_remote::options::RemoteOptions::default())
    }

    /// [`Scan::open_remote`] with explicit credentials / retry / timeouts.
    ///
    /// Two shapes of store arrive here and they are read very differently. A
    /// `.zarr` / `.ome.zarr` URL names a *directory* of keys, and every read is
    /// a request for one key. A `.ozx` URL names a single ZIP object, so its
    /// central directory is fetched once and every later key lookup is answered
    /// from memory. That is why RFC-9's single-file packaging is the best
    /// remote format petunia has rather than merely a supported one.
    #[cfg(feature = "remote")]
    pub fn open_remote_with(
        url: &str,
        opts: &petunia_remote::options::RemoteOptions,
    ) -> Result<Self> {
        if url_names_ozx(url) {
            let store = crate::ozx::OzxStore::open_url_with(url, opts)?;
            return Self::from_ozx(store, PathBuf::from(url));
        }
        let store = crate::remote::build_store_with(url, opts)?;
        // Name the address in the error. Remotely it is the thing most likely
        // to be wrong, and a message that describes the *store* without saying
        // which store reads like a format complaint about a typo.
        let contents = load_from_store_via_get(store.as_ref()).map_err(|e| match e {
            Error::InvalidFormat(why) => at_url(url, &why),
            other => other,
        })?;
        if contents.images.is_empty() {
            return Err(at_url(url, "no multiscales defined"));
        }
        Self::from_store(PathBuf::from(url), store, contents, false)
    }

    /// Build the container from resolved metadata.
    ///
    /// Images and label images are opened in one [`open_all_levels`] call,
    /// then split apart. Two calls would be two waves of latency, and a store
    /// with a label per series would double what a remote open costs for no
    /// reason, since the concurrency bound exists so one flat job list can
    /// hold everything.
    ///
    /// An image that will not open fails the open. A label that will not is
    /// left out, and a note says which and why, so that it costs neither the
    /// slide nor the labels beside it.
    fn from_store(
        root: PathBuf,
        store: Storage,
        contents: StoreContents,
        local: bool,
    ) -> Result<Self> {
        let StoreContents { images, labels, labels_left_out } = contents;
        let n_images = images.len();
        let all: Vec<Multiscale> = images
            .iter()
            .cloned()
            .chain(labels.iter().map(|l| l.multiscale.clone()))
            .collect();
        let mut opened = open_all_levels(&store, &all, local);
        let label_levels = opened.split_off(n_images);

        let mut image_descs: Vec<ImageDesc> = Vec::with_capacity(n_images);
        let mut pyramids: Vec<SeriesPyramid> = Vec::with_capacity(n_images);
        for ((idx, ms), levels) in images.iter().enumerate().zip(opened) {
            let pyramid = SeriesPyramid::build(ms, idx, levels?)?;
            image_descs.push(pyramid.desc.clone());
            pyramids.push(pyramid);
        }
        let mut notes: Vec<Note> = labels_left_out
            .iter()
            .map(|path| Note::material(format!("Label `{path}` was left out: it has no metadata that can be read")))
            .collect();
        let mut label_series: Vec<LabelSeries> = Vec::with_capacity(labels.len());
        for (idx, (l, levels)) in labels.into_iter().zip(label_levels).enumerate() {
            match levels.and_then(|levels| SeriesPyramid::build(&l.multiscale, n_images + idx, levels)) {
                Ok(pyramid) => label_series.push(LabelSeries { pyramid, path: l.path, label: l.label }),
                Err(e) => notes.push(Note::material(format!("Label `{}` was left out: {e}", l.path))),
            }
        }

        let mut metadata = build_root_metadata(&root, images.first());
        // The declared sample type is not the stored one for a 64-bit integer
        // store, and a convert of it writes 32-bit out. Recording the stored
        // dtype is what keeps that visible to whoever converts the store on.
        if let Some(stored) = pyramids
            .iter()
            .chain(label_series.iter().map(|l| &l.pyramid))
            .flat_map(|p| p.levels.iter())
            .find_map(|l| l.narrow)
        {
            metadata.insert(STORED_DTYPE, stored.stored_name());
        }
        Ok(Scan {
            root,
            pyramids,
            labels: label_series,
            metadata,
            notes,
        })
    }

    pub fn series_count(&self) -> usize {
        self.pyramids.len()
    }

    /// The store's label images, from its NGFF `labels/` group.
    ///
    /// Empty when the store has no such group, which is the common case.
    ///
    /// ```no_run
    /// # use petunia_ome_zarr::Scan;
    /// let scan = Scan::open("slide.ome.zarr")?;
    /// for lab in scan.labels() {
    ///     println!("{} -> {} colours", lab.path(), lab.label().colors().len());
    /// }
    /// # Ok::<(), petunia_core::Error>(())
    /// ```
    pub fn labels(&self) -> &[LabelSeries] {
        &self.labels
    }

    /// This store's masks, ready to hand to a conversion's
    /// `ConvertOptions::labels`.
    ///
    /// The join between the reader, which finds `labels/`, and the writer,
    /// which can author it. [`petunia_core::Scan`] carries no label concept,
    /// so a conversion cannot pick them up from the handle it is given and a
    /// caller passes them across instead.
    ///
    /// Each spec's name is the label group's own last path component, so an
    /// ome-zarr to ome-zarr conversion reproduces the source's group names.
    ///
    /// Each spec's metadata states the pixel size of the mask itself, read
    /// from the mask's own `coordinateTransformations`, and no pixel size
    /// when the mask states none. A mask may be stored at another resolution
    /// than the image it belongs to, or without a unit.
    ///
    /// ```no_run
    /// # use petunia_ome_zarr::Scan;
    /// let src = Scan::open("slide.ome.zarr")?;
    /// let labels = src.label_specs();
    /// # Ok::<(), petunia_core::Error>(())
    /// ```
    #[cfg(feature = "write")]
    pub fn label_specs(&self) -> Vec<crate::write::LabelSpec> {
        self.labels
            .iter()
            .map(|l| crate::write::LabelSpec {
                name: l.path.rsplit('/').next().unwrap_or(&l.path).to_string(),
                source: l.pyramid.to_scan(self.label_metadata(&l.pyramid)),
                label: l.label.clone(),
            })
            .collect()
    }

    /// The store's metadata with the pixel size of `label` in place of the
    /// image's.
    ///
    /// A writer takes the pixel size of what it writes from the metadata, so
    /// the store's own would stamp the image's size on every mask.
    #[cfg(feature = "write")]
    fn label_metadata(&self, label: &SeriesPyramid) -> Metadata {
        use petunia_core::metadata::{MPP_X, MPP_Y, MPP_Z};

        let mut own = Metadata::new();
        for (k, v) in self.metadata.iter() {
            if ![MPP_X, MPP_Y, MPP_Z].contains(&k) {
                own.insert(k, v);
            }
        }
        for (key, um) in [(MPP_X, label.mpp_x()), (MPP_Y, label.mpp_y()), (MPP_Z, label.mpp_z())] {
            if let Some(um) = um {
                own.insert(key, format!("{um}"));
            }
        }
        own
    }

    /// Borrow the concrete [`SeriesPyramid`] at `idx`, which carries the
    /// OME-Zarr-specific helpers (`channels`, `render_defaults`,
    /// `physical_axes`, `mpp_x`/`mpp_y`/`mpp_z`) that a generic
    /// [`petunia_core::Image`] does not.
    pub fn pyramid(&self, idx: usize) -> Option<&SeriesPyramid> {
        self.pyramids.get(idx)
    }

    /// Filesystem path or URL the file was opened from.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Enable chunk caching on every level of every series and of every
    /// label.
    ///
    /// Caching is off until this is called. Reads then go through a
    /// size-limited LRU of the level's chunks, so overlapping or revisited
    /// regions (viewer panning, tiles sharing a chunk boundary) become hits
    /// instead of re-fetch-and-re-decode. Pick [`ChunkCacheMode::Encoded`] over
    /// a network and [`ChunkCacheMode::Decoded`] locally; the doc comments on
    /// each say why.
    ///
    /// This is reader-only. The streaming writer visits each chunk once, so a
    /// cache does nothing for it.
    ///
    /// ```no_run
    /// # use petunia_ome_zarr::{Scan, ChunkCacheOptions};
    /// let scan = Scan::open("slide.ome.zarr")?
    ///     .with_chunk_cache(ChunkCacheOptions::decoded(128 * 1024 * 1024));
    /// # Ok::<(), petunia_core::Error>(())
    /// ```
    #[must_use]
    pub fn with_chunk_cache(mut self, opts: ChunkCacheOptions) -> Self {
        let labels = self.labels.iter_mut().map(|l| &mut l.pyramid);
        for pyramid in self.pyramids.iter_mut().chain(labels) {
            for level in &mut pyramid.levels {
                Arc::make_mut(level).set_chunk_cache(opts);
            }
        }
        self
    }
}

impl Scan {
    /// This parse, as the user-facing [`petunia_core::Scan`].
    ///
    /// It borrows rather than consumes. Every level is an `Arc`, so this
    /// costs a handful of refcount bumps and the reader's own accessors stay
    /// usable.
    pub fn to_scan(&self) -> petunia_core::Scan {
        let images = self.pyramids.iter().map(SeriesPyramid::image_parts).collect();
        petunia_core::Scan::from_parts(images, self.metadata.clone(), 0).with_notes(self.notes.clone())
    }
}

/// Map the role petunia's converter recorded back onto an [`ImageRole`].
///
/// Anything unrecognised, and anything from a store petunia did not write,
/// falls back to [`ImageRole::Pyramid`]. NGFF has no role concept, so a plain
/// multiscales image *is* a pyramid as far as the format is
/// concerned; treating an unknown hint as a pyramid keeps that reading and
/// never makes a store fail to open over a metadata detail.
fn parse_role(role: Option<&str>) -> ImageRole {
    match role {
        Some("label") => ImageRole::Label,
        Some("macro") => ImageRole::Macro,
        Some("thumbnail") => ImageRole::Thumbnail,
        _ => ImageRole::Pyramid,
    }
}

/// One OME-Zarr `multiscales` entry, a pyramid of [`Level`]s with axes.
///
/// Smart `default_plane` honours `omero.rdefs.defaultZ` / `defaultT` when
/// present and falls back to middle-Z / middle-T otherwise (which is the
/// in-focus slice for typical Z-stacks).
pub struct SeriesPyramid {
    desc: ImageDesc,
    #[allow(dead_code)]
    series_idx: usize,
    levels: Vec<Arc<Level>>,
    channels: Vec<crate::metadata::ChannelInfo>,
    rdefs: Option<crate::metadata::RenderDefs>,
    physical_axes: Vec<PhysicalAxis>,
    /// ICC profile preserved from the source slide at convert time, if any.
    icc: Option<Vec<u8>>,
}

impl SeriesPyramid {
    /// Assemble one series from its already-opened levels (see
    /// [`open_all_levels`], which opens every series' levels in one pass).
    fn build(ms: &Multiscale, series_idx: usize, mut levels: Vec<Level>) -> Result<Self> {
        if ms.datasets.is_empty() || levels.is_empty() {
            return Err(Error::InvalidFormat(format!(
                "OME-Zarr series {series_idx} has no datasets"
            )));
        }

        levels.sort_by_key(|l| std::cmp::Reverse(l.info.width));

        let base_w = levels[0].info.width as f64;
        for l in &mut levels {
            l.info.downsample = base_w / l.info.width as f64;
        }

        let base = &levels[0];
        let axes = build_axes(&base.layout);
        // OME-Zarr stores each channel as its own array dimension (planar);
        // >1 channel is an independent multichannel stack (fluorescence), not
        // an sRGB colour triple.
        let photometric = if axes.c.size > 1 {
            Photometric::Multichannel
        } else {
            Photometric::Grayscale
        };
        let desc = ImageDesc {
            role: parse_role(ms.role.as_deref()),
            name: ms.name.clone(),
            base_dimensions: (base.info.width, base.info.height),
            level_count: levels.len(),
            sample_type: base.info.sample_type,
            channel_storage: ChannelStorage::Planar,
            photometric,
            axes,
        };

        // Inject axes/metadata into each level's LevelInfo, which is what
        // core reads geometry and axis extents from.
        for l in &mut levels {
            l.info.axes = axes;
            l.info.channel_storage = ChannelStorage::Planar;
            l.info.photometric = photometric;
        }

        let physical_axes = build_physical_axes(ms);

        // Shared only once every level's axes and photometric are final.
        let levels: Vec<Arc<Level>> = levels.into_iter().map(Arc::new).collect();

        Ok(SeriesPyramid {
            desc,
            series_idx,
            levels,
            channels: ms.omero_channels.clone(),
            rdefs: ms.omero_rdefs.clone(),
            physical_axes,
            icc: ms.icc_profile.clone(),
        })
    }

    /// Per-channel display metadata from the underlying NGFF `omero.channels`
    /// block.
    ///
    /// Empty when no `omero` block is present.
    pub fn channels(&self) -> &[crate::metadata::ChannelInfo] {
        &self.channels
    }

    /// `omero.rdefs` block (default-Z / default-T / display model).
    pub fn render_defaults(&self) -> Option<&crate::metadata::RenderDefs> {
        self.rdefs.as_ref()
    }

    /// Per-axis physical scale + translation for the base level.
    pub fn physical_axes(&self) -> &[PhysicalAxis] {
        &self.physical_axes
    }

    pub fn mpp_x(&self) -> Option<f64> {
        self.physical_axes
            .iter()
            .find(|a| matches!(a.name.as_str(), "x" | "X"))
            .and_then(|a| a.scale_um())
    }

    pub fn mpp_y(&self) -> Option<f64> {
        self.physical_axes
            .iter()
            .find(|a| matches!(a.name.as_str(), "y" | "Y"))
            .and_then(|a| a.scale_um())
    }

    pub fn mpp_z(&self) -> Option<f64> {
        self.physical_axes
            .iter()
            .find(|a| matches!(a.name.as_str(), "z" | "Z"))
            .and_then(|a| a.scale_um())
    }
}

impl SeriesPyramid {
    /// This series as a one-image [`petunia_core::Scan`].
    ///
    /// A label lives outside `Scan::images()`, since a segmentation mask is
    /// not the slide's barcode photo, so without this a caller could reach
    /// [`LabelSeries::pyramid`] and then have no way to read it.
    ///
    /// The metadata bag is the store's, so a label answers `vendor()` and
    /// `ome.root` the same way the images do; its own scale metadata stays on
    /// this type.
    pub fn to_scan(&self, metadata: Metadata) -> petunia_core::Scan {
        petunia_core::Scan::from_parts(vec![self.image_parts()], metadata, 0)
    }

    /// The `ImageParts` this series contributes to a `Scan`.
    fn image_parts(&self) -> ImageParts {
        ImageParts {
            desc: self.desc.clone(),
            levels: self
                .levels
                .iter()
                .map(|l| Arc::clone(l) as Arc<dyn petunia_core::LevelBackend>)
                .collect(),
            channels: self.channel_descs(),
            icc_profile: self.icc.clone().map(Into::into),
            default_plane: self.plane_default(),
        }
    }

    /// Per-channel display metadata, in `petunia_core` terms.
    ///
    /// Inherent because `Scan::to_scan` needs it while building `ImageParts`.
    pub(crate) fn channel_descs(&self) -> Vec<petunia_core::ChannelDesc> {
        self.channels
            .iter()
            .map(|c| petunia_core::ChannelDesc {
                label: c.label.clone(),
                color: c.color,
                window: c.window.map(|w| petunia_core::ChannelWindow {
                    start: w.start,
                    end: w.end,
                    min: w.min,
                    max: w.max,
                }),
                active: c.active,
            })
            .collect()
    }

    /// The plane a caller means by "the image", taken from NGFF's
    /// `omero.rdefs` when the store names one and otherwise from the middle Z
    /// of the stack and the first timepoint.
    pub(crate) fn plane_default(&self) -> Plane {
        let axes = &self.desc.axes;
        let z = self
            .rdefs
            .as_ref()
            .and_then(|r| r.default_z)
            .unwrap_or(axes.z.size / 2);
        // NGFF may name a default timepoint; absent that, start at the first
        // one rather than the middle of the series.
        let t = self.rdefs.as_ref().and_then(|r| r.default_t).unwrap_or(0);
        Plane { t, z }
    }
}

/// Physical-coordinate descriptor for one NGFF axis on the base level.
///
/// `scale` and `translation` are the *whole* transform chain reduced to one
/// per-axis `world = scale * index + translation`. That is every
/// `coordinateTransformations` entry on the dataset composed with every entry
/// on the multiscales object above it, in the order the spec applies them.
///
/// Both are `Option` because that reduction can fail. A `rotation`, an `affine`
/// or a 0.6 `byDimension` is not diagonal, and there is no per-axis
/// micrometers-per-pixel hiding inside one. When the chain contains something
/// like that, both fields are `None` for every axis rather than being filled in
/// from the legs that *were* representable. A partially-composed chain yields
/// a plausible number wrong by whatever was dropped, which is worse than no
/// number at all.
#[derive(Debug, Clone)]
pub struct PhysicalAxis {
    pub name: String,
    /// The axis's declared `type`, or `None` where the store declared none.
    ///
    /// 0.4 makes `type` optional, and an absent one is not the same fact as a
    /// declared `"space"` even though both read as spatial. Keeping them apart
    /// is what lets a validator say a 0.5 document is missing a required field
    /// while a 0.4 document with the same axes is fine. Use
    /// [`PhysicalAxis::is_spatial`] rather than comparing this to `"space"`.
    pub axis_type: Option<String>,
    pub unit: Option<String>,
    pub scale: Option<f64>,
    pub translation: Option<f64>,
}

impl PhysicalAxis {
    /// Whether this axis measures space, reading an absent `type` as spatial
    /// the way 0.4's prose does.
    pub fn is_spatial(&self) -> bool {
        matches!(self.axis_type.as_deref(), None | Some("space"))
    }

    /// Factor converting this axis's `scale` into micrometers, or `None` when
    /// the scale carries no physical meaning.
    ///
    /// An absent `unit` is not micrometers. In NGFF the unit is optional,
    /// and a space axis without one has a *dimensionless* scale, conventionally
    /// the relative downsample ratio, so level 0 is `1.0`. Treating that as
    /// "1 micrometer per pixel" fabricates a physical size the file never
    /// stated, and it is indistinguishable from a file that measures 1 um/px.
    /// Real OME-Zarr slides hit this. Reading a unitless axis as micrometers
    /// reports exactly 1.0 um/px for a slide that says nothing at all about
    /// its physical size.
    ///
    /// This agrees with petunia's own writer, which emits `unit: micrometer`
    /// only when it has a real physical size and otherwise leaves the axis
    /// unitless, because claiming micrometer without a physical scale is
    /// wrong.
    fn unit_to_um_factor(&self) -> Option<f64> {
        match self.unit.as_deref() {
            Some("nanometer") | Some("nm") => Some(1.0e-3),
            Some("micrometer") | Some("um") | Some("µm") => Some(1.0),
            Some("millimeter") | Some("mm") => Some(1.0e3),
            Some("centimeter") | Some("cm") => Some(1.0e4),
            Some("meter") | Some("m") => Some(1.0e6),
            _ => None,
        }
    }

    pub fn scale_um(&self) -> Option<f64> {
        Some(self.scale? * self.unit_to_um_factor()?)
    }

    pub fn translation_um(&self) -> Option<f64> {
        Some(self.translation? * self.unit_to_um_factor()?)
    }
}

/// The part of an already-fetched chunk a [`Level`] keeps.
///
/// Off by default. A cache only pays off when reads *revisit* chunks, as in
/// viewer panning, overlapping regions, or tiles sharing a chunk boundary. A
/// single full-slide sweep visits every chunk once and would just churn the
/// LRU, so the caller opts in when the access pattern warrants it. The
/// decoded-tile cache in core is off by default for the same reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChunkCacheMode {
    /// No caching. Every read re-fetches and re-decodes.
    #[default]
    Off,
    /// Cache chunks as stored, decoding on each hit.
    ///
    /// The right choice remotely, since it removes the round trip, which
    /// dominates, while holding compressed bytes so a given budget covers
    /// several times more of the array.
    Encoded,
    /// Cache decoded chunk bytes, skipping the codec on a hit.
    ///
    /// The right choice locally, where there is no round trip to save and
    /// decode is the whole cost, though it holds bytes at their uncompressed
    /// size, so the same budget covers proportionally less.
    Decoded,
}

/// Chunk-cache configuration for an OME-Zarr / `.ozx` read.
///
/// See [`Scan::with_chunk_cache`].
///
/// A minor version may add a field, so end a literal with
/// `..Default::default()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkCacheOptions {
    /// The part of a chunk to keep.
    ///
    /// [`ChunkCacheMode::Off`] disables caching entirely.
    pub mode: ChunkCacheMode,
    /// Byte budget per pyramid level, not per pyramid.
    ///
    /// A cache belongs to one zarr array, and a pyramid level is one array,
    /// so the budget is inherently per level. A pyramid holds N of
    /// them; size accordingly. In practice only the one or two levels a
    /// viewer is looking at ever fill up.
    pub capacity_bytes_per_level: u64,
}

impl Default for ChunkCacheOptions {
    fn default() -> Self {
        ChunkCacheOptions {
            mode: ChunkCacheMode::Off,
            // 64 MiB per level: a few dozen typical 512x512 chunks, enough for
            // a viewport's working set plus its immediate neighbours.
            capacity_bytes_per_level: 64 * 1024 * 1024,
        }
    }
}

impl ChunkCacheOptions {
    /// Encoded-chunk caching with the given per-level byte budget.
    ///
    /// The remote default. See [`ChunkCacheMode::Encoded`].
    pub fn encoded(capacity_bytes_per_level: u64) -> Self {
        ChunkCacheOptions { mode: ChunkCacheMode::Encoded, capacity_bytes_per_level }
    }

    /// Decoded-chunk caching with the given per-level byte budget.
    ///
    /// The local default. See [`ChunkCacheMode::Decoded`].
    pub fn decoded(capacity_bytes_per_level: u64) -> Self {
        ChunkCacheOptions { mode: ChunkCacheMode::Decoded, capacity_bytes_per_level }
    }
}

/// Metadata key naming the store's sample dtype when it is not the one
/// [`petunia_core::SampleType`] reports.
///
/// Present only for a store whose arrays are 64-bit integers, which this
/// reader serves as 32-bit. Absent otherwise, so its presence is the signal
/// rather than its value.
pub const STORED_DTYPE: &str = "ome.stored_dtype";

/// Build the container property bag from two sources, in a fixed order.
///
/// 1. `attributes.petunia`, petunia's private namespace, written by its own
///    converter. This is the only place metadata NGFF cannot express can live,
///    and the objective magnification is what needs it, since NGFF has no
///    instrument or objective block of any kind and a slide's "20x" would
///    otherwise be lost on conversion. Applied first, so anything canonical
///    overwrites it.
///
/// 2. The canonical NGFF `coordinateTransformations` scale plus the axis
///    `unit`. This is the sole source of physical pixel size. The `mpp_*`
///    keys are filtered out of the bag entirely, rather than merely overridden
///    or used as a fallback when NGFF is silent.
///
///    A tool that crops, rechunks or resamples a store updates the NGFF scale
///    and has no way to know a petunia-private bag exists. If the bag could
///    supply an mpp, a stale one would silently survive a correct edit, and
///    both numbers would look equally plausible. A Full-detail round-trip
///    therefore carries mpp home through the canonical NGFF scale, and the
///    copy sitting in the bag is ignored.
///
/// An axis with no `unit` yields no mpp at all, and does not mean micrometers.
/// See [`PhysicalAxis::unit_to_um_factor`].
fn build_root_metadata(root: &Path, base_ms: Option<&Multiscale>) -> Metadata {
    // Imported here rather than at the top of the file: this crate's own
    // `metadata` is the NGFF document module, and only this function wants the
    // core key constants.
    use petunia_core::metadata;

    let mut p = Metadata::new();
    p.insert(metadata::VENDOR, "ome-zarr");
    p.insert("ome.root", root.to_string_lossy());

    if let Some(ms) = base_ms {
        // A bare Zarr array has no `coordinateTransformations` and no axis
        // units, hence no canonical home for a physical scale. There the bag is
        // the *only* home and must supply mpp. On a real NGFF store the
        // canonical scale is authoritative and the bag's copy is ignored. Same
        // rule, applied to a format that lacks a canonical home.
        let ngff_owns_mpp = !ms.is_bare_array;

        // (1) Preserved source metadata, minus anything this backend owns.
        //
        // `petunia.vendor` in the bag is the *source* slide's vendor (e.g.
        // "aperio"). It must not overwrite this backend's own vendor: the file
        // in front of us is an OME-Zarr, and a caller asking what it is should
        // be told "ome-zarr", not "aperio". The source vendor is provenance, so
        // it is preserved under its own key rather than dropped.
        for (k, v) in &ms.petunia_properties {
            match k.as_str() {
                metadata::MPP_X | metadata::MPP_Y | metadata::MPP_Z if ngff_owns_mpp => continue,
                metadata::VENDOR => p.insert(metadata::SOURCE_VENDOR, v.as_str()),
                _ => p.insert(k.as_str(), v.as_str()),
            }
        }

        // (2) Canonical NGFF physical scale. Authoritative where it exists;
        // yields nothing for a bare array, leaving (1)'s values standing.
        for axis in build_physical_axes(ms) {
            if let Some(um) = axis.scale_um() {
                let key = match axis.name.as_str() {
                    "x" | "X" => Some("petunia.mpp_x"),
                    "y" | "Y" => Some("petunia.mpp_y"),
                    "z" | "Z" => Some("petunia.mpp_z"),
                    _ => None,
                };
                if let Some(k) = key {
                    p.insert(k, format!("{um}"));
                }
            }
        }
    }

    p
}

/// Reduce the base level's transform chain to one scale + translation per axis.
///
/// "Base level" is the *finest* one, chosen by composed scale magnitude rather
/// than by list position. NGFF asks writers to order datasets largest-first,
/// but nothing enforces it and the scale numbers are checkable where the order
/// is not.
///
/// The chain composed here is the full one, each dataset's own transforms
/// followed by the multiscales object's, which v0.4 and v0.5 apply to every
/// dataset alike. Reading only the first half would open a store whose pixel
/// size sits in one shared global `scale` with an mpp off by exactly that
/// factor.
fn build_physical_axes(ms: &Multiscale) -> Vec<PhysicalAxis> {
    let magnitude = |ds: &crate::metadata::Dataset| {
        ms.effective_transform(ds)
            .map(|t| t.iter().map(|a| a.scale.abs()).product::<f64>())
            // An irreducible chain sorts last, so a store that can express one
            // level and not another still resolves against the one it can.
            .unwrap_or(f64::INFINITY)
    };
    let base_dataset = ms
        .datasets
        .iter()
        .min_by(|a, b| {
            magnitude(a)
                .partial_cmp(&magnitude(b))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .or_else(|| ms.datasets.first());

    let composed = base_dataset.and_then(|d| ms.effective_transform(d));
    ms.axes
        .iter()
        .enumerate()
        .map(|(i, ax)| PhysicalAxis {
            name: ax.name.clone(),
            axis_type: ax.axis_type.clone(),
            unit: ax.unit.clone(),
            scale: composed.as_ref().and_then(|v| v.get(i)).map(|t| t.scale),
            translation: composed
                .as_ref()
                .and_then(|v| v.get(i))
                .map(|t| t.translation),
        })
        .collect()
}

/// Whether this reader can address an axis of that name.
///
/// The five NGFF conventionally uses, in either case. An axis outside the set
/// can only be read when it is degenerate, so this is the test
/// [`Level::open`] applies before deciding whether to ignore one or refuse it.
fn is_indexable_axis(name: &str) -> bool {
    matches!(
        name,
        "t" | "T" | "z" | "Z" | "c" | "C" | "y" | "Y" | "x" | "X"
    )
}

fn implicit_axis_names(rank: usize) -> Vec<String> {
    const FULL: &[&str] = &["t", "c", "z", "y", "x"];
    let n = FULL.len();
    if rank > n {
        return (0..rank).map(|i| format!("dim{i}")).collect();
    }
    FULL[n - rank..].iter().map(|s| s.to_string()).collect()
}

fn load_from_store_via_get(store: &dyn petunia_zarr::Store) -> Result<StoreContents> {
    // Same resolver the local path uses, over `store.get` instead of the
    // filesystem - so a multi-series collection, a v0.4 store and a bare
    // array read the same way remotely, in a `.ozx`, and on disk.
    let mut first_err: Option<String> = None;
    let resolved = {
        let mut fetch = |key: &str| -> Option<Vec<u8>> {
            match store.get(key.trim_start_matches('/')) {
                Ok(Some(bytes)) => Some(bytes),
                Ok(None) => None,
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(format!("{key}: {e}"));
                    }
                    None
                }
            }
        };
        crate::metadata::resolve_store(&mut fetch)
    };

    resolved.map_err(|why| {
        // A transport error is a different failure from a store that simply
        // isn't NGFF, and only this layer can tell them apart - so when one
        // happened, it is named alongside the structural reason rather than
        // being reported as an absent key.
        Error::InvalidFormat(match first_err {
            Some(detail) => format!(
                "not an OME-Zarr store: {why} (a read also failed -- {detail})"
            ),
            None => format!("not an OME-Zarr store: {why}"),
        })
    })
}

#[cfg(test)]
mod tests;
