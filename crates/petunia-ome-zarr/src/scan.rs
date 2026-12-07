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

use petunia_core::{Axes, AxisExtent, ChannelStorage, DimensionOrder, Error, ImageDesc, ImageRole, LevelBackend, LevelInfo, LevelRect, Photometric, Plane, Metadata, Result, SampleType, Selection};
// `Array` in this file is `petunia_zarr::Array`; petunia's pixel buffer is
// aliased rather than shadowing it.
use petunia_core::Array as Pixels;
use petunia_zarr::{Array, CacheMode, ChunkCache, DataType, DirStore};

use petunia_core::ImageParts;
use crate::metadata::{load_from_store, ImageLabel, Multiscale, StoreContents};

/// Where a store's values are, in a directory, an `.ozx` archive or a
/// remote store.
type Storage = Arc<dyn petunia_zarr::Store>;

/// Axis layout of one Zarr array, the positions of the canonical NGFF axes
/// `{t, c, z, y, x}` within the array's storage axis list.
#[derive(Debug, Clone)]
#[allow(dead_code)]
struct AxisLayout {
    t_pos: Option<usize>,
    c_pos: Option<usize>,
    z_pos: Option<usize>,
    y_pos: usize,
    x_pos: usize,
    /// Total channel axis size (>= 1).
    ///
    /// When the array has no C axis this is 1.
    size_c: u32,
    /// Z size (>= 1).
    size_z: u32,
    /// T size (>= 1).
    size_t: u32,
    shape: Vec<u64>,
    axis_names: Vec<String>,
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
            Error::InvalidFormat(why) => Error::InvalidFormat(format!("{url}: {why}")),
            other => other,
        })?;
        if contents.images.is_empty() {
            return Err(Error::InvalidFormat(format!(
                "no multiscales defined at {url:?}"
            )));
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
    /// A broken label must not make the slide unopenable. `open_all_levels`
    /// is all-or-nothing, so if the combined open fails it is retried with the
    /// images alone and the labels are dropped. The retry costs nothing in the
    /// common case because it only happens when something is already wrong, and
    /// it cannot hide a real failure. An image that will not open fails the
    /// second attempt too, and that is the error returned.
    fn from_store(
        root: PathBuf,
        store: Storage,
        contents: StoreContents,
        local: bool,
    ) -> Result<Self> {
        let StoreContents { images, mut labels } = contents;
        let n_images = images.len();
        let all: Vec<Multiscale> = images
            .iter()
            .cloned()
            .chain(labels.iter().map(|l| l.multiscale.clone()))
            .collect();
        let mut opened = match open_all_levels(&store, &all, local) {
            Ok(levels) => levels,
            Err(_) if !labels.is_empty() => {
                labels.clear();
                open_all_levels(&store, &images, local)?
            }
            Err(e) => return Err(e),
        };
        let label_levels = opened.split_off(n_images);

        let mut image_descs: Vec<ImageDesc> = Vec::with_capacity(n_images);
        let mut pyramids: Vec<SeriesPyramid> = Vec::with_capacity(n_images);
        for ((idx, ms), levels) in images.iter().enumerate().zip(opened) {
            let pyramid = SeriesPyramid::build(ms, idx, levels)?;
            image_descs.push(pyramid.desc.clone());
            pyramids.push(pyramid);
        }
        let label_series: Vec<LabelSeries> = labels
            .into_iter()
            .zip(label_levels)
            .enumerate()
            .map(|(idx, (l, levels))| {
                Ok(LabelSeries {
                    pyramid: SeriesPyramid::build(&l.multiscale, n_images + idx, levels)?,
                    path: l.path,
                    label: l.label,
                })
            })
            .collect::<Result<_>>()?;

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
                source: l.pyramid.to_scan(self.metadata.clone()),
                label: l.label.clone(),
            })
            .collect()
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

    /// Enable chunk caching on every level of every series.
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
        for pyramid in &mut self.pyramids {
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
        petunia_core::Scan::from_parts(images, self.metadata.clone(), 0)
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

/// One resolution of one [`SeriesPyramid`].
///
/// Each read is one region read of the level's zarr array. The
/// underlying Zarr array carries the full (T, C, Z, Y, X) hypercube; this
/// [`Level`] threads the caller's `(t, c, z)` selection into the subset's
/// start/size vectors based on the array's declared axis order.
/// `Clone` is cheap. Every field is an `Arc`, a `LevelInfo` or a scalar, so no
/// pixel data is copied. It exists so `with_chunk_cache` can use
/// `Arc::make_mut` (copy-on-write), since levels are shared as
/// `Arc<dyn LevelBackend>`. `Arc::get_mut` would cover the documented
/// `Scan::open(..)?.with_chunk_cache(..)` flow and would silently do nothing
/// if a caller had already taken a level backend out first.
#[derive(Clone)]
pub struct Level {
    /// The array, with its chunk cache when the caller opted into one. See
    /// [`ChunkCacheOptions`].
    array: Array,
    info: LevelInfo,
    layout: AxisLayout,
    bytes_per_sample: usize,
    /// Set when the stored dtype is 64-bit and the level declares 32.
    ///
    /// See [`Narrowing`].
    narrow: Option<Narrowing>,
}

/// A 64-bit integer dtype served as the 32-bit [`SampleType`] beside it.
///
/// [`SampleType`] has no 64-bit integer variant, and adding one reaches 530
/// call sites across the workspace for a value range no label image uses,
/// since a mask that overflows 32 bits names more than four billion objects.
/// numpy's
/// default integer is 64-bit, though, so a mask from `np.zeros(..., dtype=int)`
/// or a labelling function arrives as `int64` and refusing it would refuse
/// the commonest mask a Python user has.
///
/// So the level declares `I32` / `U32` at open and each retrieved buffer is
/// narrowed on the way out, with a read-time error on the first value that
/// does not fit. Late, and an error rather than a wrapped pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Narrowing {
    I64ToI32,
    U64ToU32,
}

impl Narrowing {
    /// The dtype as the store spells it, for the metadata bag and for errors.
    fn stored_name(self) -> &'static str {
        match self {
            Narrowing::I64ToI32 => "int64",
            Narrowing::U64ToU32 => "uint64",
        }
    }

    /// The type the level declares, for the error that names both.
    fn served_name(self) -> &'static str {
        match self {
            Narrowing::I64ToI32 => "int32",
            Narrowing::U64ToU32 => "uint32",
        }
    }
}

/// Narrow `buf` from 64-bit samples to 32-bit ones, in place.
///
/// One pass with an early exit on the first value that does not fit. This runs
/// per retrieved buffer on the read path, so it stays a single pass over the
/// bytes and reuses the caller's allocation rather than building a second one.
///
/// # Errors
///
/// [`Error::Decode`] naming `array`, the subset asked for and the offending
/// value.
fn narrow_samples(
    buf: &mut Vec<u8>,
    how: Narrowing,
    array: &str,
    start: &[u64],
    size: &[u64],
) -> Result<()> {
    if !buf.len().is_multiple_of(8) {
        return Err(Error::Decode(
            format!(
                "zarr retrieve {array}: {} bytes is not a whole number of \
                 {} samples",
                buf.len(),
                how.stored_name()
            )
            .into(),
        ));
    }
    let n = buf.len() / 8;
    for i in 0..n {
        let wide: [u8; 8] = buf[i * 8..i * 8 + 8]
            .try_into()
            .expect("an 8-byte window of an 8-aligned buffer");
        let narrow: [u8; 4] = match how {
            Narrowing::I64ToI32 => i32::try_from(i64::from_le_bytes(wide))
                .map_err(|_| out_of_range(array, start, size, how, i64::from_le_bytes(wide)))?
                .to_le_bytes(),
            Narrowing::U64ToU32 => u32::try_from(u64::from_le_bytes(wide))
                .map_err(|_| out_of_range(array, start, size, how, u64::from_le_bytes(wide) as i128))?
                .to_le_bytes(),
        };
        buf[i * 4..i * 4 + 4].copy_from_slice(&narrow);
    }
    buf.truncate(n * 4);
    Ok(())
}

/// The error a value too wide for the declared type produces.
fn out_of_range(
    array: &str,
    start: &[u64],
    size: &[u64],
    how: Narrowing,
    value: impl Into<i128>,
) -> Error {
    Error::Decode(
        format!(
            "zarr retrieve {array}: {} does not fit in {}; the array is stored as \
             {} and this reader serves it as {}. Subset start {:?}, shape {:?}",
            value.into(),
            how.served_name(),
            how.stored_name(),
            how.served_name(),
            start,
            size,
        )
        .into(),
    )
}

/// Upper bound on level opens in flight.
///
/// Each is one metadata read, so the useful number is set by round-trip latency
/// rather than by cores. A multi-series collection multiplies levels by series,
/// though, and an unbounded fan-out there would be a request storm rather than
/// a warm-up.
const MAX_CONCURRENT_LEVEL_OPENS: usize = 12;

/// The local level opens a thread takes on before it is worth starting.
///
/// With a thread for every level, the opens of two slides of eight levels
/// each took 0.52 to 0.76 times as long on eight threads, and the tile walk
/// that followed it took 1.12 to 1.66 times as long on two server processors,
/// though the walk made the same reads either way. The cause is not known,
/// so the opens of a slide of few levels stay on the thread that asked.
const LOCAL_OPENS_PER_THREAD: usize = 8;

/// Metadata key naming the store's sample dtype when it is not the one
/// [`petunia_core::SampleType`] reports.
///
/// Present only for a store whose arrays are 64-bit integers, which this
/// reader serves as 32-bit. Absent otherwise, so its presence is the signal
/// rather than its value.
pub const STORED_DTYPE: &str = "ome.stored_dtype";

/// Open every level of every series, concurrently, in declaration order.
///
/// Opening a level is one small metadata read, which is free off a mapped file
/// and a full network round trip off an object store. Serially, a 9-level
/// pyramid would pay nine round trips before the first pixel is requested, and
/// it is the latency that gets spent nine times over rather than the reads.
///
/// Every level of every series goes in one flat job list. The alternative of
/// each series opening its own levels concurrently nests two fan-outs, and a
/// multi-series collection multiplies them, so 100 series of 12 levels becomes
/// 1200 threads and 1200 simultaneous requests. One list under one bound
/// cannot do that, and it also parallelises *across* series, which the nested
/// form does not.
fn open_all_levels(
    store: &Storage,
    multiscales: &[Multiscale],
    local: bool,
) -> Result<Vec<Vec<Level>>> {
    let jobs: Vec<(usize, usize)> = multiscales
        .iter()
        .enumerate()
        .flat_map(|(series, ms)| (0..ms.datasets.len()).map(move |ds| (series, ds)))
        .collect();
    let mut out: Vec<Vec<Level>> = multiscales.iter().map(|_| Vec::new()).collect();
    if jobs.is_empty() {
        return Ok(out);
    }

    // Remotely each open waits on a round trip, which the fan-out overlaps.
    // A local level opens from the page cache, in about what starting a
    // thread costs, so a thread pays only for several levels, within the
    // caller's thread budget.
    let threads = if local {
        (jobs.len() / LOCAL_OPENS_PER_THREAD).min(petunia_core::concurrency::inner_parallelism())
    } else {
        jobs.len()
    }
    .min(MAX_CONCURRENT_LEVEL_OPENS);
    let open = |&(series, ds): &(usize, usize)| {
        let ms = &multiscales[series];
        (series, Level::open(Arc::clone(store), ms, &ms.datasets[ds]))
    };
    if threads <= 1 {
        for (series, level) in jobs.iter().map(open) {
            out[series].push(level?);
        }
        return Ok(out);
    }
    // The levels come back in the jobs' order. A panic in an open is raised
    // again here once the others have finished.
    let opened = petunia_kernels::pool::map_units(jobs.len(), threads, |i| open(&jobs[i]).1);
    for (&(series, _), level) in jobs.iter().zip(opened) {
        out[series].push(level?);
    }
    Ok(out)
}

/// Accept a byte order on the one-byte v2 data types.
///
/// A one-byte type has no byte order, so `>u1` and `<u1` mean `|u1`. Some
/// writers put their platform's order on every type, one-byte ones included,
/// and real stores carry those spellings. The zarr layer knows a one-byte type
/// only as `|u1` or `|i1`, so the other spellings join its names, once per
/// process.
#[cfg(test)]
pub(crate) fn accept_one_byte_orders() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        use zarrs::array::data_type::{Int8DataType, UInt8DataType};
        use zarrs::plugin::ExtensionAliasesV2;
        UInt8DataType::aliases_v2_mut().aliases_str.extend([">u1".into(), "<u1".into()]);
        Int8DataType::aliases_v2_mut().aliases_str.extend([">i1".into(), "<i1".into()]);
    });
}

impl Level {
    fn open(store: Storage, ms: &Multiscale, ds: &crate::metadata::Dataset) -> Result<Self> {
        let path = ds.path.trim_matches('/');
        let array = Array::open(store, path).map_err(|e| match e {
            Error::InvalidFormat(why) => Error::InvalidFormat(format!("open zarr array /{path}: {why}")),
            other => other,
        })?;

        let (sample_type, narrow) = sample_type_from_zarr(array.meta().data_type)?;
        let bits = sample_type.bytes();

        let shape: Vec<u64> = array.meta().shape.clone();
        let axis_names: Vec<String> = if ms.axes.is_empty() {
            implicit_axis_names(shape.len())
        } else {
            ms.axes.iter().map(|a| a.name.clone()).collect()
        };
        if shape.len() != axis_names.len() {
            return Err(Error::InvalidFormat(format!(
                "OME-Zarr: array rank {} != axes declared {}",
                shape.len(),
                axis_names.len()
            )));
        }

        let mut t_pos = None;
        let mut z_pos = None;
        let mut c_pos = None;
        let mut y_pos = None;
        let mut x_pos = None;
        for (i, name) in axis_names.iter().enumerate() {
            match name.as_str() {
                "t" | "T" => t_pos = Some(i),
                "z" | "Z" => z_pos = Some(i),
                "c" | "C" => c_pos = Some(i),
                "y" | "Y" => y_pos = Some(i),
                "x" | "X" => x_pos = Some(i),
                _ => {}
            }
        }
        let y_pos = y_pos.ok_or_else(|| Error::InvalidFormat("OME-Zarr: no Y axis declared".into()))?;
        let x_pos = x_pos.ok_or_else(|| Error::InvalidFormat("OME-Zarr: no X axis declared".into()))?;

        // A store may declare an axis this reader has no slot for - a custom
        // one, or a sixth beyond TCZYX. Reads pin every unnamed axis to index
        // 0, which is exact when the axis is degenerate and silently the wrong
        // plane when it is not. That is the failure this library least wants: a
        // plausible image rather than an error.
        //
        // So a non-degenerate unknown axis is refused by name. A size-1 one is
        // still ignored, because pinning it to its only index loses nothing.
        if let Some((i, name)) = axis_names
            .iter()
            .enumerate()
            .find(|(i, name)| !is_indexable_axis(name) && shape[*i] > 1)
        {
            return Err(Error::UnsupportedFormat(format!(
                "OME-Zarr: axis {name:?} has extent {} and is none of t/c/z/y/x, \
                 so this reader cannot address it; only a size-1 axis of another \
                 name can be ignored",
                shape[i]
            )));
        }

        let size_t = t_pos.map(|p| shape[p] as u32).unwrap_or(1);
        let size_z = z_pos.map(|p| shape[p] as u32).unwrap_or(1);
        let size_c = c_pos.map(|p| shape[p] as u32).unwrap_or(1);

        // tile_size = the unit one chunk decode yields, on Y / X, so iteration
        // aligns with it. For a sharded array that is the inner chunk, which
        // decodes on its own, not the shard: a shard-sized tile hands a
        // parallel walk one job per shard and copies whole shards to cut them.
        let chunk_shape = array.meta().read_chunk_shape();
        let tile_h = chunk_shape.get(y_pos).copied().unwrap_or(shape[y_pos]) as u32;
        let tile_w = chunk_shape.get(x_pos).copied().unwrap_or(shape[x_pos]) as u32;

        let layout = AxisLayout {
            t_pos,
            c_pos,
            z_pos,
            y_pos,
            x_pos,
            size_c,
            size_z,
            size_t,
            shape: shape.clone(),
            axis_names,
        };

        Ok(Level {
            array,
            info: LevelInfo {
                width: shape[x_pos] as u32,
                height: shape[y_pos] as u32,
                tile_width: tile_w,
                tile_height: tile_h,
                downsample: 1.0,
                sample_type,
                // channel_storage / photometric / axes overwritten in
                // SeriesPyramid::build once the channel count is known.
                channel_storage: ChannelStorage::Planar,
                photometric: Photometric::Grayscale,
                axes: Axes::default(),
            },
            layout,
            bytes_per_sample: bits,
            narrow,
        })
    }

    /// Retrieve `n_c` consecutive channels of one (t, z) plane, `(y, x)` bytes
    /// each, from the zarr array.
    ///
    /// The returned buffer is in C-order following the array's declared axis
    /// order. Every axis but C, Y and X has size 1 in the subset, so it
    /// collapses to `n_c` back-to-back planes, each YxX bytes when y is before
    /// x and XxY when reversed, which `decode` transposes.
    ///
    /// `n_c` above 1 is only meaningful when the C axis precedes both spatial
    /// ones, which is what [`Level::channels_are_planar_contiguous`] decides;
    /// otherwise the channels would not be the outermost varying index and the
    /// planes would interleave. `decode` checks before asking.
    #[allow(clippy::too_many_arguments)]
    fn subset_bounds(
        &self,
        t: u32, c: u32, n_c: u32, z: u32,
        y0: u32, y1: u32, x0: u32, x1: u32,
    ) -> (Vec<u64>, Vec<u64>) {
        let z = self.level_z(z);
        let mut starts: Vec<u64> = Vec::with_capacity(self.layout.shape.len());
        let mut sizes: Vec<u64> = Vec::with_capacity(self.layout.shape.len());
        for name in self.layout.axis_names.iter() {
            match name.as_str() {
                "y" | "Y" => { starts.push(y0 as u64); sizes.push((y1 - y0) as u64); }
                "x" | "X" => { starts.push(x0 as u64); sizes.push((x1 - x0) as u64); }
                "c" | "C" => { starts.push(c as u64); sizes.push(n_c as u64); }
                "z" | "Z" => { starts.push(z as u64); sizes.push(1); }
                "t" | "T" => { starts.push(t as u64); sizes.push(1); }
                _ => { starts.push(0); sizes.push(1); }
            }
        }
        (starts, sizes)
    }

    #[allow(clippy::too_many_arguments)]
    fn retrieve_channel_block(
        &self,
        t: u32, c: u32, n_c: u32, z: u32,
        y0: u32, y1: u32, x0: u32, x1: u32,
    ) -> Result<Vec<u8>> {
        let (starts, sizes) = self.subset_bounds(t, c, n_c, z, y0, y1, x0, x1);
        self.retrieve_subset(starts, sizes)
    }

    /// The plane of this level that holds plane `z` of the image.
    ///
    /// A plane is named by its index at level 0, as a pixel is by its place on
    /// the slide. A pyramid may halve its depth along with its width and
    /// height, and a level with fewer planes then holds plane `z` in the one
    /// that covers the same depth, which is `z` scaled by the two depths and
    /// rounded down. A level as deep as the image reads plane `z` itself.
    fn level_z(&self, z: u32) -> u32 {
        plane_at_depth(z, self.layout.size_z, self.info.axes.z.size)
    }

    /// Whether one subset spanning several channels comes back already in
    /// planar order.
    ///
    /// True when the C axis precedes both spatial axes. Everything between them
    /// (T, Z, and any axis this reader does not name) has size 1 in the subset,
    /// so C is the outermost varying index and the region's C-order buffer is exactly
    /// `n_c` whole planes back to back. That is the layout
    /// [`ChannelStorage::Planar`] wants, so the read buffer can be handed
    /// onward without assembling it plane by plane.
    ///
    /// False for a C axis sitting between or after Y and X, where the samples
    /// of one plane would be strided rather than contiguous.
    fn channels_are_planar_contiguous(&self) -> bool {
        match self.layout.c_pos {
            Some(cp) => cp < self.layout.y_pos && cp < self.layout.x_pos,
            None => false,
        }
    }

    fn retrieve_subset(&self, starts: Vec<u64>, sizes: Vec<u64>) -> Result<Vec<u8>> {
        // The read's chunks decode on the caller's thread budget.
        let budget = petunia_core::concurrency::inner_parallelism();
        let mut raw = self.array.read(&starts, &sizes, budget)?;
        // The one place bytes leave the zarr layer, so the one place a 64-bit
        // store has to become the 32-bit samples the level declared.
        if let Some(how) = self.narrow {
            narrow_samples(&mut raw, how, &format!("/{}", self.array.path()), &starts, &sizes)?;
        }
        Ok(raw)
    }

    /// Attach a chunk cache to this level, replacing any existing one.
    ///
    /// `None` mode removes it.
    fn set_chunk_cache(&mut self, opts: ChunkCacheOptions) {
        let cap = opts.capacity_bytes_per_level;
        let cache = match opts.mode {
            ChunkCacheMode::Off => None,
            ChunkCacheMode::Encoded => Some(Arc::new(ChunkCache::new(CacheMode::Encoded, cap))),
            ChunkCacheMode::Decoded => Some(Arc::new(ChunkCache::new(CacheMode::Decoded, cap))),
        };
        self.array = self.array.clone().with_cache(cache);
    }

    pub fn info(&self) -> &LevelInfo {
        &self.info
    }
}

impl LevelBackend for Level {
    fn info(&self) -> &LevelInfo {
        &self.info
    }

    fn decode(
        &self,
        rect: LevelRect,
        sel: Selection,
        layout: ChannelStorage,
    ) -> Result<Pixels> {
        let (y0, y1, x0, x1) = (rect.y0, rect.y1, rect.x0, rect.x1);
        let (out_h, out_w) = (rect.height(), rect.width());
        let n_c = sel.channel_count();
        let bps = self.bytes_per_sample;
        let plane_bytes = out_h as usize * out_w as usize * bps;
        let want = n_c as usize * plane_bytes;

        // One read for every channel at once, when the array's axis order puts
        // C outside both spatial axes - which is every TCZYX and CYX store, so
        // in practice all of them. The subset comes back already planar, so an
        // N-channel region costs one region read and no assembly rather than N
        // calls and N plane copies. A single-channel array with no C axis takes
        // the same path for the same reason: the read *is* the answer.
        //
        // The two paths return the same bytes by construction. The block read
        // differs from the per-channel one only in the C extent, and every
        // other axis is pinned to size 1 in both, so the block is the
        // concatenation of the planes the loop would have fetched.
        let data = if self.channels_are_planar_contiguous()
            || (self.layout.c_pos.is_none() && n_c == 1)
        {
            let mut block = self.retrieve_channel_block(
                sel.plane.t, sel.c.0, n_c, sel.plane.z, y0, y1, x0, x1,
            )?;
            if block.len() < want {
                return Err(Error::InvalidFormat(format!(
                    "OME-Zarr channel block is {} bytes, expected {want}",
                    block.len()
                )));
            }
            block.truncate(want);
            block
        } else {
            let mut data = petunia_core::array::zeroed(want);
            for ci in 0..n_c {
                let plane = self.retrieve_channel_block(
                    sel.plane.t, sel.c.0 + ci, 1, sel.plane.z, y0, y1, x0, x1,
                )?;
                if plane.len() < plane_bytes {
                    return Err(Error::InvalidFormat(format!(
                        "OME-Zarr plane is {} bytes, expected {plane_bytes}",
                        plane.len()
                    )));
                }
                let off = ci as usize * plane_bytes;
                data[off..off + plane_bytes].copy_from_slice(&plane[..plane_bytes]);
            }
            data
        };
        // The store's order is the array's: with x declared before y each
        // plane arrives as columns, so it is turned to rows here.
        let data = if self.layout.x_pos < self.layout.y_pos {
            transpose_planes(&data, n_c as usize, out_h as usize, out_w as usize, bps)
        } else {
            data
        };

        let arr = Pixels::from_raw(
            data,
            [1, 1, out_h, out_w, n_c],
            ChannelStorage::Planar,
            self.info.sample_type,
        )?;
        Ok(arr.to_layout(layout))
    }

    fn decode_into(
        &self,
        rect: LevelRect,
        sel: Selection,
        layout: ChannelStorage,
        out: &mut [u8],
    ) -> Result<()> {
        let (y0, y1, x0, x1) = (rect.y0, rect.y1, rect.x0, rect.x1);
        let (out_h, out_w) = (rect.height(), rect.width());
        let n_c = sel.channel_count();
        let plane_bytes = out_h as usize * out_w as usize * self.bytes_per_sample;
        let want = n_c as usize * plane_bytes;
        if out.len() != want {
            return Err(Error::InvalidOperation {
                operation: "read_into",
                reason: format!("the buffer is {} bytes but the region is {want}", out.len()),
            });
        }
        if want == 0 {
            return Ok(());
        }
        // Direct decode into `out` whenever the array's C-order bytes already
        // match the caller's layout and sample width.
        if (layout == ChannelStorage::Planar || n_c == 1)
            && self.layout.x_pos > self.layout.y_pos
            && self.narrow.is_none()
        {
            let budget = petunia_core::concurrency::inner_parallelism();
            if self.channels_are_planar_contiguous() || (self.layout.c_pos.is_none() && n_c == 1) {
                let (starts, sizes) = self.subset_bounds(
                    sel.plane.t, sel.c.0, n_c, sel.plane.z, y0, y1, x0, x1,
                );
                return self.array.read_into(&starts, &sizes, budget, out);
            }
            for ci in 0..n_c {
                let (starts, sizes) = self.subset_bounds(
                    sel.plane.t, sel.c.0 + ci, 1, sel.plane.z, y0, y1, x0, x1,
                );
                let off = ci as usize * plane_bytes;
                self.array.read_into(&starts, &sizes, budget, &mut out[off..off + plane_bytes])?;
            }
            return Ok(());
        }
        let decoded = self.decode(rect, sel, layout)?;
        petunia_core::backend::fill_from(out, decoded.as_slice())
    }

    /// Empties the level's chunk cache, when the caller opted into one, and
    /// drops the shard indexes its reads have kept.
    fn release(&self) {
        self.array.release();
    }
}

fn build_axes(layout: &AxisLayout) -> Axes {
    Axes {
        z: AxisExtent::of(layout.size_z),
        c: AxisExtent::of(layout.size_c),
        t: AxisExtent::of(layout.size_t),
        dimension_order: dimension_order(layout),
    }
}

/// The order the non-spatial axes vary in, as [`DimensionOrder`] spells it.
///
/// The enum lists dimensions fastest-varying first, and a zarr array is
/// C-ordered, so the store's axis list has to be read back to front. A store
/// declaring `[t, c, z, y, x]` varies x fastest and t slowest, which is
/// `XYZCT`. Reading the list front to back names the reverse, and reporting one
/// fixed value names it for stores that do not have it. This reader did both,
/// calling every store `XYCZT` whatever its axes said.
///
/// An axis the store never declares has no position to sort by. Its extent is 1
/// so it cannot affect a read either way, and it is appended after the declared
/// ones in Z, C, T order.
fn dimension_order(layout: &AxisLayout) -> DimensionOrder {
    let mut ranked = [('z', layout.z_pos), ('c', layout.c_pos), ('t', layout.t_pos)];
    // Declared axes first, innermost (so fastest-varying) first. `sort_by_key`
    // is stable, so the undeclared ones keep their listed order at the slow end.
    ranked.sort_by_key(|(_, pos)| match pos {
        Some(p) => (0isize, -(*p as isize)),
        None => (1isize, 0isize),
    });
    match (ranked[0].0, ranked[1].0, ranked[2].0) {
        ('z', 'c', 't') => DimensionOrder::XYZCT,
        ('z', 't', 'c') => DimensionOrder::XYZTC,
        ('c', 'z', 't') => DimensionOrder::XYCZT,
        ('c', 't', 'z') => DimensionOrder::XYCTZ,
        ('t', 'z', 'c') => DimensionOrder::XYTZC,
        _ => DimensionOrder::XYTCZ,
    }
}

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

/// Transpose raw bytes from the array's declared axis order into `(H, W, C)`
/// byte layout expected by `Image`. A region read returns bytes in
/// C-contiguous order following the declared axis order.
// Planar->interleaved transpose: the pixel/channel indices walk parallel
// `planes[ch][p]` slices against a running `dst` cursor, so explicit indexing
// is the natural form.
fn sample_type_from_zarr(dtype: DataType) -> Result<(SampleType, Option<Narrowing>)> {
    Ok(match dtype {
        DataType::UInt8 => (SampleType::U8, None),
        DataType::UInt16 => (SampleType::U16, None),
        DataType::UInt32 => (SampleType::U32, None),
        DataType::Int8 => (SampleType::I8, None),
        DataType::Int16 => (SampleType::I16, None),
        DataType::Int32 => (SampleType::I32, None),
        DataType::Float32 => (SampleType::F32, None),
        DataType::Float64 => (SampleType::F64, None),
        DataType::Int64 => (SampleType::I32, Some(Narrowing::I64ToI32)),
        DataType::UInt64 => (SampleType::U32, Some(Narrowing::U64ToU32)),
        _ => {
            return Err(Error::UnsupportedFormat(format!(
                "OME-Zarr dtype {} is not one this reader serves; it reads the \
                 8-, 16-, 32- and 64-bit signed and unsigned integers and the 32- and \
                 64-bit floats",
                dtype.v3_name()
            )));
        }
    })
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

/// Plane `z` of an image `image` planes deep, as an index into a level `own`
/// planes deep, which is the plane of the level that covers the same depth.
fn plane_at_depth(z: u32, own: u32, image: u32) -> u32 {
    if own >= image {
        return z;
    }
    (u64::from(z) * u64::from(own) / u64::from(image)) as u32
}

#[cfg(test)]
mod axis_tests {
    use super::{dimension_order, is_indexable_axis, plane_at_depth, AxisLayout, DimensionOrder};

    /// A level half as deep holds two of the image's planes in each of its
    /// own, and a level as deep as the image is read at the index asked for.
    #[test]
    fn a_plane_maps_to_the_level_plane_at_its_depth() {
        assert_eq!(plane_at_depth(157, 314, 314), 157);
        assert_eq!([0, 1, 156, 157, 313].map(|z| plane_at_depth(z, 157, 314)), [0, 0, 78, 78, 156]);
        // A depth that does not divide evenly still lands inside the level.
        assert_eq!(plane_at_depth(9, 3, 10), 2);
        assert_eq!(plane_at_depth(u32::MAX - 1, u32::MAX / 2, u32::MAX), u32::MAX / 2 - 1);
    }

    /// Build a layout from an axis name list, the way [`Level::open`] does.
    fn layout(names: &[&str]) -> AxisLayout {
        let mut l = AxisLayout {
            t_pos: None,
            c_pos: None,
            z_pos: None,
            y_pos: 0,
            x_pos: 0,
            size_c: 1,
            size_z: 1,
            size_t: 1,
            shape: vec![1; names.len()],
            axis_names: names.iter().map(|s| s.to_string()).collect(),
        };
        for (i, n) in names.iter().enumerate() {
            match *n {
                "t" => l.t_pos = Some(i),
                "c" => l.c_pos = Some(i),
                "z" => l.z_pos = Some(i),
                "y" => l.y_pos = i,
                "x" => l.x_pos = i,
                _ => {}
            }
        }
        l
    }

    /// The canonical NGFF store is `t, c, z, y, x`, which is C-ordered, so x
    /// varies fastest and t slowest.
    ///
    /// [`DimensionOrder`] lists fastest first, making that `XYZCT`. This reader
    /// reported `XYCZT` for it, and for every other axis list too.
    #[test]
    fn tczyx_is_xyzct_because_the_list_reads_back_to_front() {
        assert_eq!(dimension_order(&layout(&["t", "c", "z", "y", "x"])), DimensionOrder::XYZCT);
    }

    /// Swapping c and z in the store swaps them in the reported order.
    #[test]
    fn tzcyx_is_xycz_t() {
        assert_eq!(dimension_order(&layout(&["t", "z", "c", "y", "x"])), DimensionOrder::XYCZT);
    }

    /// An undeclared axis has extent 1 and cannot affect a read, so it sorts
    /// after every declared one rather than being given a made-up position.
    #[test]
    fn undeclared_axes_sort_after_the_declared_ones() {
        // Only c is declared, so it is fastest; z then t fill in behind it.
        assert_eq!(dimension_order(&layout(&["c", "y", "x"])), DimensionOrder::XYCZT);
        // Nothing declared at all: the fallback order, not a coin flip.
        assert_eq!(dimension_order(&layout(&["y", "x"])), DimensionOrder::XYZCT);
    }

    #[test]
    fn the_five_ngff_axis_names_are_indexable_in_either_case() {
        for n in ["t", "T", "c", "C", "z", "Z", "y", "Y", "x", "X"] {
            assert!(is_indexable_axis(n), "{n} should be indexable");
        }
        for n in ["b", "channel", "angle", "rotation", ""] {
            assert!(!is_indexable_axis(n), "{n} should not be indexable");
        }
    }
}

#[cfg(test)]
mod resolution_tests {
    use super::PhysicalAxis;

    fn axis(unit: Option<&str>, scale: f64) -> PhysicalAxis {
        PhysicalAxis {
            name: "x".into(),
            axis_type: Some("space".into()),
            unit: unit.map(|s| s.to_string()),
            scale: Some(scale),
            translation: Some(0.0),
        }
    }

    /// The other half of "absent stays absent", where a unit alone is not
    /// enough.
    ///
    /// A chain this reader cannot reduce, here an `affine` standing in for a
    /// rotation or a 0.6 `byDimension`, leaves `scale` `None`, and a declared
    /// `micrometer` must not conjure a size out of it.
    #[test]
    fn an_irreducible_chain_has_no_physical_size_even_with_a_unit() {
        let a = PhysicalAxis {
            name: "x".into(),
            axis_type: Some("space".into()),
            unit: Some("micrometer".into()),
            scale: None,
            translation: None,
        };
        assert_eq!(a.scale_um(), None);
        assert_eq!(a.translation_um(), None);
    }

    /// A space axis with no unit has a dimensionless scale, conventionally
    /// the relative downsample ratio, so level 0 is 1.0. It must yield no
    /// physical size at all.
    ///
    /// Reading it as micrometers reports exactly 1.0 um/px for a slide that
    /// says nothing whatever about its physical size, and unlike an absent
    /// pixel size a fabricated one lets an mpp target succeed and hand back
    /// tiles at a meaningless resolution.
    #[test]
    fn unitless_space_axis_has_no_physical_size() {
        assert_eq!(axis(None, 1.0).scale_um(), None);
        assert_eq!(axis(None, 4.0).scale_um(), None);
        // Some writers emit the literal placeholder "unit", meaning arbitrary.
        assert_eq!(axis(Some("unit"), 1.0).scale_um(), None);
    }

    /// A declared unit is honoured, and 1.0 um/px is a legitimate value when
    /// the file says so. The test above turns on the *absent* unit rather than
    /// on the number 1.0.
    #[test]
    fn declared_units_convert_to_micrometers() {
        assert_eq!(axis(Some("micrometer"), 1.0).scale_um(), Some(1.0));
        assert_eq!(axis(Some("micrometer"), 0.25).scale_um(), Some(0.25));
        assert_eq!(axis(Some("nanometer"), 250.0).scale_um(), Some(0.25));
        assert_eq!(axis(Some("millimeter"), 0.00025).scale_um(), Some(0.25));
    }
}

#[cfg(test)]
mod byte_order_tests {
    use super::Scan;
    use petunia_core::Region;

    /// A one-byte type written with a byte order (`>u1`, as some writers put
    /// on every type) is `|u1`, so the store opens and reads its bytes.
    #[test]
    fn a_one_byte_type_with_a_byte_order_reads() {
        let root = std::env::temp_dir().join(format!("petunia-u1-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("0")).unwrap();
        let write = |name: &str, bytes: &[u8]| std::fs::write(root.join(name), bytes).unwrap();
        write(".zgroup", br#"{"zarr_format":2}"#);
        write(
            ".zattrs",
            br#"{"multiscales":[{"version":"0.4","axes":[{"name":"y","type":"space"},{"name":"x","type":"space"}],
                "datasets":[{"path":"0","coordinateTransformations":[{"type":"scale","scale":[1,1]}]}]}]}"#,
        );
        write(
            "0/.zarray",
            br#"{"zarr_format":2,"shape":[2,3],"chunks":[2,3],"dtype":">u1","compressor":null,
                "fill_value":0,"order":"C","filters":null}"#,
        );
        write("0/0.0", &[1, 2, 3, 4, 5, 6]);
        let scan = Scan::open(&root).expect("a >u1 store opens").to_scan();
        let img = scan.default_image().expect("one image");
        let px = img.read(Region::all()).expect("reads");
        assert_eq!(px.as_slice(), &[1, 2, 3, 4, 5, 6]);
        let _ = std::fs::remove_dir_all(&root);
    }
}

/// `planes` planes of `w` columns of `h` samples each (x-major, as a store
/// that declares x before y holds them) as planes of `h` rows of `w` samples.
fn transpose_planes(data: &[u8], planes: usize, h: usize, w: usize, bps: usize) -> Vec<u8> {
    let plane = h * w * bps;
    let mut out = petunia_core::array::zeroed(planes * plane);
    for (src, dst) in data.chunks_exact(plane).zip(out.chunks_exact_mut(plane)) {
        for (y, row) in dst.chunks_exact_mut(w * bps).enumerate() {
            for (x, px) in row.chunks_exact_mut(bps).enumerate() {
                let at = (x * h + y) * bps;
                px.copy_from_slice(&src[at..at + bps]);
            }
        }
    }
    out
}

/// Needs the writer to make its stores, so it runs with `--features write`.
#[cfg(all(test, feature = "write"))]
mod lent_read_tests {
    use super::{ChunkCacheMode, ChunkCacheOptions, Scan};
    use crate::write::{write_ome_zarr, write_ozx, Codec, EncodeOptions, MultiscaleOptions};
    use petunia_core::{Array, ChannelStorage, Region, SampleType};

    /// Three 16-bit channels of `h x w` whose samples differ everywhere, with
    /// one 16 x 16 block of channel 1 at the fill value, so a sharded store
    /// leaves that inner chunk unstored.
    fn image(h: u32, w: u32) -> Array {
        let mut data = Vec::with_capacity(3 * h as usize * w as usize * 2);
        for c in 0..3u32 {
            for y in 0..h {
                for x in 0..w {
                    let blank = c == 1 && (16..32).contains(&y) && (32..48).contains(&x);
                    let v = if blank { 0 } else { (c * 7919 + y * 131 + x * 3 + 1) as u16 };
                    data.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        Array::from_raw(data, [1, 1, h, w, 3], ChannelStorage::Planar, SampleType::U16).unwrap()
    }

    /// Every chunk-aligned tile, the edge tiles cut short, a region inside one
    /// chunk and one across chunks, read through the lent path, against the
    /// same reads through a chunk cache, which reads the general way.
    fn reads_match_the_general_way(path: &std::path::Path, tile: u32, (h, w): (u32, u32)) {
        let lent = Scan::open(path).unwrap().to_scan();
        let cached = Scan::open(path)
            .unwrap()
            .with_chunk_cache(ChunkCacheOptions { mode: ChunkCacheMode::Decoded, capacity_bytes_per_level: 1 << 24 })
            .to_scan();
        let (lent, cached) = (lent.default_image().unwrap(), cached.default_image().unwrap());
        // Parts of chunks, inside one and across several, which take the lent
        // way for chunks read in part, then whole tiles.
        let mut regions = vec![
            Region::bbox(3, 5, 20, 9),
            Region::bbox(10, 10, tile + 7, tile + 3),
            Region::bbox(5, 7, 3 * tile, 2 * tile + 1),
            Region::bbox(tile + 1, 1, 3, h - 2),
            Region::bbox(0, 0, w, h - 1),
        ];
        for y in (0..h).step_by(tile as usize) {
            for x in (0..w).step_by(tile as usize) {
                regions.push(Region::bbox(x, y, tile.min(w - x), tile.min(h - y)));
            }
        }
        // A stack of channel chunks takes the lent way on one thread, as a
        // walk's tile reads have, and on several when it is small, as these are.
        for threads in [1, 2, 4] {
            for region in &regions {
                let a = petunia_core::concurrency::pin(threads, || lent.read(*region)).unwrap();
                let b = cached.read(*region).unwrap();
                assert_eq!(a.as_slice(), b.as_slice(), "{} {region:?} on {threads} threads", path.display());
            }
        }
    }

    /// A store that declares x before y reads as the image it describes: the
    /// array's first in-plane axis runs across, so the picture is the stored
    /// one transposed. Made here by swapping the two axes' names in a store
    /// the writer made.
    #[test]
    fn a_store_with_x_before_y_is_read_transposed() {
        let (h, w) = (40u32, 56u32);
        let img = image(h, w);
        let dir = std::env::temp_dir().join(format!("petunia-xy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("xy.ome.zarr");
        let opts = EncodeOptions { chunk_shape: Some(vec![16, 16]), codec: Codec::Zstd { level: 1 }, ..Default::default() };
        write_ome_zarr(&path, &img, &opts, &MultiscaleOptions::pyramid(1)).unwrap();
        let meta = path.join("zarr.json");
        let text = std::fs::read_to_string(&meta).unwrap();
        let mut swapped = text.clone();
        for sep in ["\":\"", "\": \""] {
            let name = |n: &str| format!("\"name{sep}{n}\"");
            swapped = swapped.replace(&name("y"), &name("@")).replace(&name("x"), &name("y")).replace(&name("@"), &name("x"));
        }
        assert_ne!(swapped, text, "the axes were found and renamed");
        std::fs::write(&meta, swapped).unwrap();

        let scan = Scan::open(&path).unwrap().to_scan();
        let got = scan.default_image().unwrap();
        // The stored array is h x w as (x, y), so the image is h wide and w high.
        assert_eq!(got.level_dimensions(0), Some((h, w)));
        let px = |a: &Array, c: u32, y: u32, x: u32, wd: u32, hg: u32| {
            let i = ((c * hg + y) * wd + x) as usize * 2;
            u16::from_le_bytes([a.as_slice()[i], a.as_slice()[i + 1]])
        };
        for (rx, ry, rw, rh) in [(0u32, 0u32, h, w), (3, 5, 20, 31), (17, 16, 16, 16)] {
            let part = got.read(Region::bbox(rx, ry, rw, rh).planar()).unwrap();
            assert_eq!((part.width(), part.height()), (rw, rh));
            for c in 0..3 {
                for y in 0..rh {
                    for x in 0..rw {
                        // Image (x, y) is the stored array's (row x, column y).
                        assert_eq!(px(&part, c, y, x, rw, rh), px(&img, c, rx + x, ry + y, w, h), "c {c} y {y} x {x}");
                    }
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn chunk_and_inner_chunk_reads_match_the_general_way() {
        let (h, w) = (72, 88);
        let img = image(h, w);
        let dir = std::env::temp_dir().join(format!("petunia-lent-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let plain = EncodeOptions { chunk_shape: Some(vec![16, 16]), codec: Codec::Zstd { level: 1 }, ..Default::default() };
        let sharded = EncodeOptions { inner_chunk_shape: Some(vec![16, 16]), chunk_shape: Some(vec![32, 64]), ..plain.clone() };
        // Shards that hold every channel's inner chunks, so a tile's stack is
        // in one shard.
        let channels = EncodeOptions {
            inner_chunk_shape: Some(vec![1, 16, 16]),
            chunk_shape: Some(vec![3, 32, 64]),
            ..plain.clone()
        };
        let one = MultiscaleOptions::pyramid(1);
        write_ome_zarr(&dir.join("plain.ome.zarr"), &img, &plain, &one).unwrap();
        let blosc = EncodeOptions {
            codec: Codec::Blosc {
                cname: crate::write::BloscCompressor::LZ4,
                clevel: 5u8.try_into().unwrap(),
                shuffle: crate::write::BloscShuffleMode::Shuffle,
            },
            ..plain.clone()
        };
        write_ome_zarr(&dir.join("blosc.ome.zarr"), &img, &blosc, &one).unwrap();
        write_ome_zarr(&dir.join("raw.ome.zarr"), &img, &EncodeOptions { codec: Codec::None, ..plain.clone() }, &one).unwrap();
        write_ome_zarr(&dir.join("sharded.ome.zarr"), &img, &sharded, &one).unwrap();
        write_ozx(&dir.join("sharded.ozx"), &img, &sharded, &one).unwrap();
        write_ome_zarr(&dir.join("channels.ome.zarr"), &img, &channels, &one).unwrap();
        write_ozx(&dir.join("channels.ozx"), &img, &channels, &one).unwrap();
        for name in [
            "plain.ome.zarr",
            "blosc.ome.zarr",
            "raw.ome.zarr",
            "sharded.ome.zarr",
            "sharded.ozx",
            "channels.ome.zarr",
            "channels.ozx",
        ] {
            reads_match_the_general_way(&dir.join(name), 16, (h, w));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
