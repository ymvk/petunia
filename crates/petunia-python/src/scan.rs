// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Unified `Scan` pyclass.
//!
//! `petunia.Scan(path, image=None)` opens any petunia-supported format. The
//! opened reader is erased behind a [`petunia_core::Scan`]; `image` picks
//! which image inside it to expose (the main pyramid by default). The plane
//! (`t`, `c`, `z`) is not a constructor argument, and is picked per read
//! through `level.read_plane(...)` or `level.read(...)`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use petunia_core::{AxisRead, Error, ImageRole, TileCache};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

use crate::annotation::AnnotationGroup;
use crate::level::Level;
use crate::to_pyerr;

/// An opened slide, and the image in it that reads address.
///
/// A slide holds one or more images, which `images` lists. `image_index` is
/// the one that `level`, `axes` and the other per-image members address, and
/// it is the main pyramid unless the constructor or `with_image` names another.
/// `slide[i]` is `slide.level(i)`, and `len(slide)` is `level_count`.
///
/// A path that is a URL opens remotely, as `Scan.open_remote` does.
///
/// Parameters
/// ----------
/// path : os.PathLike or str
///     The slide file, the directory of a DICOM series or an OME-Zarr store, or
///     an `s3://`, `gs://`, `azure://`, `http(s)://`, `webdav(s)://` or
///     `file://` URL.
/// image : int, optional
///     The index into `images` of the image to address. The default is the
///     slide's main image, `default_image`.
///
/// Raises
/// ------
/// UnsupportedFormatError
///     When no reader recognises the path.
/// PetuniaError
///     When `image` is out of range, or the path is a URL and the build has no
///     remote support.
///
/// See Also
/// --------
/// detect_backend : The backend a path resolves to, without opening it.
///
/// Examples
/// --------
/// >>> slide = petunia.Scan("slide.svs")
/// >>> slide.level_count
/// 4
/// >>> region = slide.level(0)[0:1024, 0:1024]
/// >>> region.shape
/// (1024, 1024, 3)
#[pyclass(module = "petunia", frozen)]
pub struct Scan {
    /// The opened scan.
    ///
    /// Cloning it is a handful of `Arc` clones, so an overlay or a `with_image()`
    /// hop never reopens the file.
    pub(crate) inner: petunia_core::Scan,
    pub(crate) image_idx: usize,
    /// Segmentation masks an OME-Zarr source carries in its `labels/` group.
    ///
    /// Kept from the open because `petunia_core::Scan` has no label concept,
    /// so `convert` could not otherwise carry them into its output and would
    /// drop them in silence. Empty for every other format.
    pub(crate) labels: Vec<petunia::convert::LabelSpec>,
    /// The decoded-tile cache `with_tile_cache` put in front of the slide, kept
    /// for `cache_stats`.
    pub(crate) cache: Option<Arc<TileCache>>,
}

use ::petunia::looks_like_url;

/// What `Scan.open_remote` takes beyond the URL, mirroring the facade's
/// `OpenOptions`. Credentials come from the environment, as they do in Rust.
#[cfg_attr(not(feature = "remote"), allow(dead_code))]
struct RemoteChoices {
    resilient: bool,
    anonymous: bool,
    s3_endpoint: Option<String>,
    s3_region: Option<String>,
    s3_credential_chain: bool,
    chunk_cache: Option<u64>,
}

/// An opened slide and the segmentation masks of its store, if it has any.
type Opened = (petunia_core::Scan, Vec<petunia::convert::LabelSpec>);

/// What `Scan(url)` opens with, which is what `Scan.open_remote(url)` does.
impl Default for RemoteChoices {
    fn default() -> Self {
        RemoteChoices {
            resilient: true,
            anonymous: false,
            s3_endpoint: None,
            s3_region: None,
            s3_credential_chain: false,
            chunk_cache: None,
        }
    }
}

#[cfg(feature = "remote")]
fn open_remote_shared(py: Python<'_>, url: &str, choices: RemoteChoices) -> PyResult<Opened> {
    let mut opts = if choices.resilient { petunia::OpenOptions::resilient() } else { petunia::OpenOptions::default() };
    opts.remote.s3.endpoint = choices.s3_endpoint;
    opts.remote.s3.region = choices.s3_region;
    opts.remote.s3.force_anonymous = choices.anonymous;
    opts.remote.s3.credential_chain = choices.s3_credential_chain;
    opts.remote.gcs.force_anonymous = choices.anonymous;
    if let Some(bytes) = choices.chunk_cache {
        opts.chunk_cache = petunia::ome_zarr::ChunkCacheOptions::encoded(bytes);
    }
    // An open is file or network reads and parsing, none of it Python's:
    // other threads run while it does.
    py.detach(|| petunia::open_remote_labelled(url, &opts)).map_err(to_pyerr)
}

#[cfg(not(feature = "remote"))]
fn open_remote_shared(_py: Python<'_>, url: &str, _choices: RemoteChoices) -> PyResult<Opened> {
    Err(crate::PetuniaError::new_err(format!(
        "{url}: this build has no remote support; install a wheel built with \
         `--features remote` to read {} URLs",
        ::petunia::REMOTE_SCHEMES.join(" / ")
    )))
}

impl Scan {
    /// Call `method` of the level `res` was resolved for, with `res` first.
    ///
    /// A resolution names its level, so a caller holding one need not fetch
    /// the level to use it.
    fn at_resolved_level<'py>(
        &self,
        py: Python<'py>,
        method: &str,
        res: Bound<'py, crate::resolution::Resolution>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let level = Bound::new(py, self.level(res.borrow().inner.level)?)?;
        let mut all = vec![res.into_any()];
        all.extend(args.iter());
        level.call_method(method, PyTuple::new(py, all)?, kwargs)
    }

    /// Wrap an opened container, validating `image` against it.
    ///
    /// Shared by the local and remote constructors so both report the same
    /// range error.
    fn from_scan(inner: petunia_core::Scan, image: Option<usize>) -> PyResult<Self> {
        Self::from_parts(inner, image, Vec::new())
    }

    /// As [`Scan::from_scan`], carrying the source store's segmentation masks.
    fn from_parts(
        inner: petunia_core::Scan,
        image: Option<usize>,
        labels: Vec<petunia::convert::LabelSpec>,
    ) -> PyResult<Self> {
        // Unnamed, the image is the slide's main one, which is not always
        // the first: a generic TIFF's is its largest page.
        let image = image.unwrap_or_else(|| inner.default_image().map(|i| i.index()).unwrap_or(0));
        let n = inner.images().len();
        if image >= n {
            return Err(crate::OutOfBoundsError::new_err(format!(
                "image {image} out of range (container has {n} images)"
            )));
        }
        // Every way of opening ends here, so the reader's notes are raised
        // once, after the image check, and only for a scan the caller gets.
        Python::attach(|py| crate::notes::warn_all(py, inner.notes()))?;
        Ok(Scan { inner, image_idx: image, labels, cache: None })
    }

    /// The selected image's handle.
    pub(crate) fn image(&self) -> PyResult<&petunia_core::Image> {
        self.inner.image(self.image_idx).ok_or_else(|| {
            crate::OutOfBoundsError::new_err(format!("no image {}", self.image_idx))
        })
    }

    /// The metadata in effect for this handle, being the caller overlay when
    /// one has been supplied and the reader's own otherwise.
    ///
    /// Used by `metadata` and by the resolution API so an asserted mpp
    /// reaches `resolve`.
    pub(crate) fn effective_metadata(&self) -> &petunia_core::Metadata {
        self.inner.metadata()
    }

    /// Build a new `Scan` sharing this container + image but with `meta` as
    /// its overlay.
    ///
    /// The backing pixels are never re-opened, and only the metadata bag
    /// changes.
    fn overlaid(&self, meta: petunia_core::Metadata) -> Scan {
        Scan {
            inner: self.inner.with_metadata(meta),
            image_idx: self.image_idx,
            labels: self.labels.clone(),
            cache: self.cache.clone(),
        }
    }
}

/// Whether the facade would open `path` as OME-Zarr, which it does for a
/// `.zarr` or `.ozx` name and for a folder carrying OME-Zarr metadata.
fn is_ome_zarr(path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).map(str::to_ascii_lowercase).unwrap_or_default();
    name.ends_with(".zarr")
        || name.ends_with(".ozx")
        || (path.is_dir() && (path.join(".zattrs").exists() || path.join("zarr.json").exists()))
}

#[pymethods]
impl Scan {
    /// Open a slide.
    ///
    /// Python shows the class docstring for the constructor, so the parameters
    /// are documented on [`Scan`].
    #[new]
    #[pyo3(signature = (path, image = None))]
    fn new(py: Python<'_>, path: PathBuf, image: Option<usize>) -> PyResult<Self> {
        // Facade dispatch: extension rules plus a magic-byte sniff across every
        // backend the extension was built with, including bare `.zarr`. The
        // `Scan` it hands back is ready to share across the GIL-released decode
        // threads.
        //
        // A URL survives the `PathBuf` round-trip intact, so accepting one here
        // costs nothing and keeps `Scan(...)` the single way in - while
        // `pathlib.Path` arguments still convert as they always did.
        if let Some(url) = path.to_str().filter(|s| looks_like_url(s)) {
            let (scan, labels) = open_remote_shared(py, url, RemoteChoices::default())?;
            return Self::from_parts(scan, image, labels);
        }
        // An OME-Zarr store is opened through its own reader so its `labels/`
        // survive into a later `convert`. One open either way; the facade
        // dispatcher would reach the same reader and then drop the masks. The
        // test is the name or the folder's metadata alone, because sniffing
        // the file would open it once per format it might be.
        // The open itself runs with the GIL released, as a read does, so a
        // thread opening a slide does not hold the others up.
        if is_ome_zarr(&path) {
            let src = py.detach(|| petunia::ome_zarr::Scan::open(&path)).map_err(to_pyerr)?;
            let labels = src.label_specs();
            return Self::from_parts(src.to_scan(), image, labels);
        }
        Self::from_scan(py.detach(|| petunia::open(&path)).map_err(to_pyerr)?, image)
    }

    /// Open a slide from a URL.
    ///
    /// Single-file formats such as SVS, NDPI, OME-TIFF, Philips, SCN and CZI
    /// read through ranged requests, and an OME-Zarr store reads by key. A
    /// format that spans several files, such as MIRAX, VMS or Trestle, and a
    /// DICOM folder cannot open from one URL. `Scan(url)` is the same call.
    /// Remote support is a build option, and the default build leaves it out.
    ///
    /// Parameters
    /// ----------
    /// url : str
    ///     An `s3://`, `gs://`, `azure://`, `http://`, `https://`, `webdav://`,
    ///     `webdavs://` or `file://` URL.
    /// image : int, optional
    ///     The index into `images` of the image to address. The default is the
    ///     slide's main image, `default_image`.
    /// resilient : bool, default True
    ///     Retry failed requests with jittered backoff, including those a
    ///     server refuses as too many, and time out each request. A read
    ///     issues thousands of requests, so `False` suits only a caller that
    ///     retries for itself.
    /// anonymous : bool, default False
    ///     Read an `s3://` or `gs://` bucket without credentials, even when the
    ///     environment holds some. Credentials otherwise come from the
    ///     environment, for `gs://` also from `gcloud` and the Google Cloud
    ///     machine this runs on, and a public bucket falls back to anonymous.
    /// s3_endpoint : str, optional
    ///     The endpoint of an S3-compatible store other than AWS, such as
    ///     `"http://localhost:9000"`.
    /// s3_region : str, optional
    ///     The bucket's region, where the environment does not say.
    /// s3_credential_chain : bool, default False
    ///     Look for a credential for a private `s3://` bucket in every place
    ///     AWS tools do, which are the environment, the files in `~/.aws` with
    ///     the profile `AWS_PROFILE` names, single sign-on, and the role of the
    ///     container or instance. Finding none is then an error. The region is
    ///     not taken from a profile. By default only the environment's
    ///     `AWS_ACCESS_KEY_ID` and the variables beside it are used.
    /// chunk_cache : int, optional
    ///     For an OME-Zarr store, keep up to this many bytes of fetched chunks
    ///     per pyramid level, still encoded, so a chunk read again is not
    ///     fetched again. Other formats ignore it; `with_tile_cache` caches
    ///     their decoded tiles.
    ///
    /// Returns
    /// -------
    /// Scan
    ///     The opened slide.
    ///
    /// Raises
    /// ------
    /// UnsupportedFormatError
    ///     When the URL's scheme or format cannot be read remotely.
    /// IoError
    ///     When a request fails.
    /// PetuniaError
    ///     When the build has no remote support, or `image` is out of range.
    ///
    /// Examples
    /// --------
    /// >>> slide = petunia.Scan.open_remote("s3://bucket/slide.svs")
    #[staticmethod]
    #[pyo3(signature = (url, image = None, *, resilient = true, anonymous = false, s3_endpoint = None, s3_region = None, s3_credential_chain = false, chunk_cache = None))]
    #[allow(clippy::too_many_arguments)]
    fn open_remote(
        py: Python<'_>,
        url: &str,
        image: Option<usize>,
        resilient: bool,
        anonymous: bool,
        s3_endpoint: Option<String>,
        s3_region: Option<String>,
        s3_credential_chain: bool,
        chunk_cache: Option<u64>,
    ) -> PyResult<Self> {
        let choices = RemoteChoices { resilient, anonymous, s3_endpoint, s3_region, s3_credential_chain, chunk_cache };
        let (scan, labels) = open_remote_shared(py, url, choices)?;
        Self::from_parts(scan, image, labels)
    }

    /// Drop what reading this slide has built up, so it holds about what it
    /// held when opened.
    ///
    /// Decoded associated images, tile and frame caches, and the tile indexes
    /// some formats build on their first read are dropped. The slide stays
    /// open, and the next read builds again what it needs, paying for that
    /// once more. Every handle on the slide shares that state, including those
    /// `with_image` and `level` return, so they are released too. A read in
    /// progress on another thread finishes with what it is using.
    ///
    /// For a program that keeps many slides open and returns to each, such as
    /// a training loop over a cohort, release a slide once done with it for
    /// now instead of closing and reopening it.
    ///
    /// Examples
    /// --------
    /// >>> for epoch in range(epochs):
    /// ...     for slide in slides:
    /// ...         batch = [slide.level(0)[y:y + 256, x:x + 256] for x, y in coords]
    /// ...         slide.release()
    fn release(&self, py: Python<'_>) {
        let inner = self.inner.clone();
        py.detach(move || inner.release());
    }

    /// `with petunia.Scan(path) as slide:` releases what the slide holds on
    /// the way out, as `release` does. The slide can still be read after,
    /// and reads what it needs again.
    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[pyo3(signature = (*_exc))]
    fn __exit__(&self, py: Python<'_>, _exc: &Bound<'_, pyo3::types::PyTuple>) -> bool {
        self.release(py);
        false
    }

    /// The same slide, reading through a cache of decoded tiles.
    ///
    /// A read of exactly one stored tile, as `native_tiles` walks make and as
    /// a read aligned to `Level.tile_dimensions` is, decodes the tile once and
    /// serves it from the cache after that, which is what a viewer that
    /// revisits tiles wants. Other reads pass through it. A single sweep over a
    /// slide gains nothing, since each tile is read once. The cache belongs to
    /// the handle this returns and to the handles made from it, and `release`
    /// empties it.
    ///
    /// Parameters
    /// ----------
    /// budget_bytes : int
    ///     The most decoded pixel data to keep, such as `256 * 2**20`. The
    ///     least recently used tiles go first.
    ///
    /// Returns
    /// -------
    /// Scan
    ///     A handle on the same slide, read through the cache.
    ///
    /// See Also
    /// --------
    /// cache_stats : The cache's hit, miss and size counters.
    fn with_tile_cache(&self, budget_bytes: usize) -> Scan {
        let cache = Arc::new(TileCache::new(budget_bytes));
        Scan {
            inner: petunia_core::cached(&self.inner, Arc::clone(&cache)),
            image_idx: self.image_idx,
            labels: self.labels.clone(),
            cache: Some(cache),
        }
    }

    /// What the reader noticed while opening the slide, short of failing.
    ///
    /// A list of dicts with the keys `impact` and `message`. `impact` is
    /// `"material"` for something that changes the result, such as an
    /// associated image left out because it would not decode, and `"minor"`
    /// for something that does not. The open raises the material ones as
    /// `PetuniaWarning`, and the minor ones only with `PETUNIA_VERBOSE` set.
    #[getter]
    fn notes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let items: Vec<Bound<'py, PyDict>> = self
            .inner
            .notes()
            .iter()
            .map(|n| {
                let d = PyDict::new(py);
                let impact = match n.impact {
                    petunia_core::Impact::Material => "material",
                    petunia_core::Impact::Minor => "minor",
                };
                d.set_item("impact", impact)?;
                d.set_item("message", &n.message)?;
                Ok(d)
            })
            .collect::<PyResult<_>>()?;
        PyList::new(py, items)
    }

    /// The counters of the cache `with_tile_cache` added, or `None` without
    /// one.
    ///
    /// The dict has the keys `hits`, `misses`, `entries`, `used_bytes`,
    /// `budget_bytes` and `hit_rate`, which is `None` before the first lookup.
    #[getter]
    fn cache_stats<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(cache) = &self.cache else { return Ok(None) };
        let s = cache.stats();
        let d = PyDict::new(py);
        d.set_item("hits", s.hits)?;
        d.set_item("misses", s.misses)?;
        d.set_item("entries", s.entries)?;
        d.set_item("used_bytes", s.used_bytes)?;
        d.set_item("budget_bytes", s.budget_bytes)?;
        d.set_item("hit_rate", s.hit_rate())?;
        Ok(Some(d))
    }

    /// The number of images in the slide, counting the main pyramid and any
    /// label, macro or thumbnail image.
    #[getter]
    fn image_count(&self) -> usize {
        self.inner.images().len()
    }

    /// The index into `images` of the image this handle addresses.
    ///
    /// It is the `image` given to the constructor or to `with_image`.
    #[getter]
    fn image_index(&self) -> usize {
        self.image_idx
    }

    /// The number of pyramid levels in the addressed image.
    #[getter]
    fn level_count(&self) -> usize {
        self.inner.image(self.image_idx).map(|p| p.level_count()).unwrap_or(0)
    }

    fn __len__(&self) -> usize {
        self.level_count()
    }

    /// The `(width, height)` of one pyramid level, in that level's pixels.
    ///
    /// Parameters
    /// ----------
    /// idx : int
    ///     The level index, where 0 is full resolution.
    ///
    /// Returns
    /// -------
    /// tuple[int, int]
    ///     The level's width and height.
    ///
    /// Raises
    /// ------
    /// PetuniaError
    ///     When the image has no level `idx`.
    fn level_dimensions(&self, idx: usize) -> PyResult<(u32, u32)> {
        self.image()?
            .level_dimensions(idx)
            .ok_or_else(|| crate::OutOfBoundsError::new_err(format!("no level {idx}")))
    }

    /// One pyramid level of the addressed image.
    ///
    /// Parameters
    /// ----------
    /// idx : int
    ///     The level index, where 0 is full resolution and each later level is
    ///     coarser.
    ///
    /// Returns
    /// -------
    /// Level
    ///     The level, which reads pixels by indexing and tile walks.
    ///
    /// Raises
    /// ------
    /// PetuniaError
    ///     When the image has no level `idx`.
    fn level(&self, idx: usize) -> PyResult<Level> {
        let img = self.image()?;
        if idx >= img.level_count() {
            return Err(crate::OutOfBoundsError::new_err(format!(
                "no level {idx} (the image has {} levels)",
                img.level_count()
            )));
        }
        Ok(Level { image: img.clone(), level_idx: idx })
    }

    /// Walk the addressed image at a resolved physical resolution, in tiles of
    /// a chosen size.
    ///
    /// It is `Level.tiles_at` on the level `res` was resolved for, and takes
    /// the arguments that takes.
    ///
    /// Examples
    /// --------
    /// >>> res = slide.resolve(mpp=0.5)
    /// >>> for tile in slide.tiles_at(res, (256, 256), "box"):
    /// ...     x0, y0 = res.to_base(tile.x, tile.y)
    #[pyo3(signature = (res, *args, **kwargs))]
    fn tiles_at<'py>(
        &self,
        py: Python<'py>,
        res: Bound<'py, crate::resolution::Resolution>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.at_resolved_level(py, "tiles_at", res, args, kwargs)
    }

    /// Walk the addressed image at a resolved physical resolution on several
    /// threads.
    ///
    /// It is `Level.par_tiles_at` on the level `res` was resolved for, and
    /// takes the arguments that takes.
    ///
    /// Examples
    /// --------
    /// >>> res = slide.resolve(mpp=0.5)
    /// >>> for batch, coords in slide.par_tiles_at(res, (256, 256), "box").batched(32):
    /// ...     predictions = model(batch)
    #[pyo3(signature = (res, *args, **kwargs))]
    fn par_tiles_at<'py>(
        &self,
        py: Python<'py>,
        res: Bound<'py, crate::resolution::Resolution>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.at_resolved_level(py, "par_tiles_at", res, args, kwargs)
    }

    /// Read one region of the addressed image at a resolved physical
    /// resolution.
    ///
    /// It is `Level.read_region_at` on the level `res` was resolved for, and
    /// takes the arguments that takes.
    ///
    /// Examples
    /// --------
    /// >>> res = slide.resolve(mpp=0.5)
    /// >>> crop = slide.read_region_at(res, "box", slice(0, 512), slice(0, 512))
    #[pyo3(signature = (res, *args, **kwargs))]
    fn read_region_at<'py>(
        &self,
        py: Python<'py>,
        res: Bound<'py, crate::resolution::Resolution>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.at_resolved_level(py, "read_region_at", res, args, kwargs)
    }

    /// The same slide, addressing another of its images.
    ///
    /// The file is not read again, because every handle shares one opened
    /// reader.
    ///
    /// Parameters
    /// ----------
    /// index : int
    ///     The index into `images` of the image to address.
    ///
    /// Returns
    /// -------
    /// Scan
    ///     A handle on the same slide.
    ///
    /// Raises
    /// ------
    /// PetuniaError
    ///     When `index` is out of range.
    fn with_image(&self, index: usize) -> PyResult<Scan> {
        let n = self.inner.images().len();
        if index >= n {
            return Err(crate::OutOfBoundsError::new_err(format!(
                "image {index} out of range (scan has {n} images)"
            )));
        }
        Ok(Scan {
            inner: self.inner.clone(),
            image_idx: index,
            labels: self.labels.clone(),
            cache: self.cache.clone(),
        })
    }

    /// `slide[i]` is `slide.level(i)`, counting from the last level for a
    /// negative `i`. An index past either end raises `IndexError`, which is
    /// what ends `for level in slide`.
    fn __getitem__(&self, idx: isize) -> PyResult<Level> {
        let n = self.image()?.level_count() as isize;
        let at = if idx < 0 { idx + n } else { idx };
        if at < 0 || at >= n {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!("level index {idx} out of range ({n} levels)")));
        }
        self.level(at as usize)
    }

    /// Every image in the slide, as a list of dicts.
    ///
    /// Each dict has the keys `role`, `name`, `width`, `height`, `level_count`,
    /// `sample_type`, `n_channels`, `photometric`, `channel_storage` and `axes`,
    /// the keys `petunia info --json` gives an image.
    /// `role` is `"pyramid"`, `"label"`, `"macro"` or `"thumbnail"`, and the
    /// other keys mean what the `Level` members of the same names mean at level
    /// 0. `default_image` is the index of the main pyramid.
    #[getter]
    fn images<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let items: Vec<Bound<'py, PyDict>> = self
            .inner
            .images()
            .iter()
            .map(|img| {
                let desc = img.desc();
                let d = PyDict::new(py);
                let role_str = desc.role.name();
                d.set_item("role", role_str)?;
                d.set_item("name", desc.name.clone())?;
                d.set_item("width", desc.base_dimensions.0)?;
                d.set_item("height", desc.base_dimensions.1)?;
                d.set_item("level_count", desc.level_count)?;
                d.set_item("sample_type", desc.sample_type.name())?;
                d.set_item("n_channels", desc.axes.c.size)?;
                // Lowercase names, matching `Level.photometric` /
                // `Level.channel_storage` and the C++ / R bindings. The Rust
                // `Debug` spelling ("Rgb") used to leak out here, which made the
                // same fact read two ways depending on where you asked.
                d.set_item("photometric", desc.photometric.name())?;
                d.set_item("channel_storage", desc.channel_storage.name())?;
                d.set_item("axes", axes_to_dict(py, &desc.axes)?)?;
                Ok(d)
            })
            .collect::<PyResult<_>>()?;
        PyList::new(py, items)
    }

    /// The index into `images` of the main pyramid.
    #[getter]
    fn default_image(&self) -> usize {
        self.inner.default_image().map(|i| i.index()).unwrap_or(0)
    }

    /// The `z`, `c` and `t` extents of the addressed image, and its dimension
    /// order.
    ///
    /// The dict has the keys `z`, `c` and `t`, each a dict with `size` and
    /// `readable`, and `dimension_order`, such as `"XYZCT"`. `readable` is
    /// `"full"` when every index reads, `"absent"` when the source has no such
    /// axis, and `"pinned"` when only the index under `pinned_at` reads.
    /// `Level.axes` has the same shape for one level.
    #[getter]
    fn axes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        axes_to_dict(py, &self.image()?.desc().axes)
    }

    /// The plane a caller means by the image, as a dict with keys `t` and `z`.
    ///
    /// It is the middle Z at timepoint 0, so a single-plane slide gives
    /// `{"t": 0, "z": 0}`.
    #[getter]
    fn default_plane<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let p = self.image()?.default_plane();
        let d = PyDict::new(py);
        d.set_item("t", p.t)?;
        d.set_item("z", p.z)?;
        Ok(d)
    }

    /// The slide's metadata, as a `Metadata` mapping.
    ///
    /// It includes any value supplied with `with_mpp`, `with_objective_power`
    /// or `with_property`.
    #[getter]
    fn metadata(&self) -> crate::metadata::Metadata {
        crate::metadata::Metadata::new(self.effective_metadata().clone())
    }

    /// What has been drawn over the slide, as a list of `AnnotationGroup`.
    ///
    /// Read from the slide's own file for OME-TIFF and CZI, from the
    /// annotation instances in the folder for DICOM, and for SVS from the
    /// `.xml` file of the slide's name beside it. The list is empty where
    /// there is nothing, and for the other formats.
    ///
    /// Each call reads the file again, and nothing is read before the first.
    /// A shape that cannot be read or placed is left out with a
    /// `PetuniaWarning`.
    ///
    /// Parameters
    /// ----------
    /// path : os.PathLike or str, optional
    ///     An Aperio annotation file to read instead, for one that is not
    ///     beside its slide.
    ///
    /// Returns
    /// -------
    /// list[AnnotationGroup]
    ///     The groups, each with its points in level 0 pixels of the image its
    ///     `image` names.
    ///
    /// Raises
    /// ------
    /// InvalidFormatError
    ///     When the annotations are damaged.
    ///
    /// Examples
    /// --------
    /// >>> for group in slide.annotations():
    /// ...     for annotation in group:
    /// ...         x0, y0, x1, y1 = map(round, annotation.bounds)
    /// ...         region = slide.level(0)[y0:y1, x0:x1]
    #[pyo3(signature = (path = None))]
    fn annotations(&self, py: Python<'_>, path: Option<PathBuf>) -> PyResult<Vec<AnnotationGroup>> {
        let found = py.detach(|| match path {
            Some(path) => petunia::svs::annotations::read(path),
            None => self.inner.annotations(),
        });
        let found = found.map_err(to_pyerr)?;
        crate::notes::warn_all(py, &found.notes)?;
        Ok(found.groups.into_iter().map(AnnotationGroup::new).collect())
    }

    /// The same slide, with a pixel size supplied by the caller.
    ///
    /// A slide that records no pixel size, such as a plain TIFF, a DICOM
    /// without `PixelSpacing` or an OME-Zarr with unitless axes, accepts `mpp`
    /// targets in `resolve` once it has one. The values are marked asserted, so
    /// `Metadata.is_asserted` tells them apart from measured values, and
    /// `convert` writes them into its output. The file is not read again.
    ///
    /// Parameters
    /// ----------
    /// x : float
    ///     Microns per pixel along x at level 0.
    /// y : float
    ///     Microns per pixel along y at level 0.
    ///
    /// Returns
    /// -------
    /// Scan
    ///     A handle on the same slide with the pixel size in its metadata.
    fn with_mpp(&self, x: f64, y: f64) -> Scan {
        let mut p = self.effective_metadata().clone();
        p.assert_value(petunia_core::metadata::MPP_X, x.to_string());
        p.assert_value(petunia_core::metadata::MPP_Y, y.to_string());
        self.overlaid(p)
    }

    /// The same slide, with an objective power supplied by the caller.
    ///
    /// A slide that records no objective power accepts `magnification` targets
    /// in `resolve` once it has one. The value is marked asserted.
    ///
    /// Parameters
    /// ----------
    /// power : float
    ///     The objective magnification of level 0, such as `40.0`.
    ///
    /// Returns
    /// -------
    /// Scan
    ///     A handle on the same slide with `petunia.objective_power` set.
    fn with_objective_power(&self, power: f64) -> Scan {
        let mut p = self.effective_metadata().clone();
        p.assert_value(petunia_core::metadata::OBJECTIVE_POWER, power.to_string());
        self.overlaid(p)
    }

    /// The same slide, with one metadata entry supplied by the caller.
    ///
    /// The argument is named `asserted` because `assert` is a Python keyword.
    ///
    /// Parameters
    /// ----------
    /// key : str
    ///     The metadata key, such as `"petunia.mpp_x"`.
    /// value : str
    ///     The value, as text.
    /// asserted : bool, default True
    ///     Whether the value is marked asserted. `False` suits a value read
    ///     from a sidecar file rather than supplied by hand.
    ///
    /// Returns
    /// -------
    /// Scan
    ///     A handle on the same slide with the entry in its metadata.
    #[pyo3(signature = (key, value, asserted = true))]
    fn with_property(&self, key: String, value: String, asserted: bool) -> Scan {
        let mut p = self.effective_metadata().clone();
        if asserted {
            p.assert_value(key, value);
        } else {
            p.insert(key, value);
        }
        self.overlaid(p)
    }

    /// The addressed image's embedded ICC profile.
    ///
    /// Pixels come back as device RGB with no colour management applied.
    /// `srgb_transform` builds a transform from this profile.
    ///
    /// Returns
    /// -------
    /// bytes or None
    ///     The raw profile, or `None` when the image carries none.
    fn icc_profile<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        let image = self.inner.image(self.image_idx)?;
        // The first call reads the profile from the file, which for a slide
        // behind a URL is a request to its server.
        let bytes = py.detach(|| image.icc_profile())?;
        Some(PyBytes::new(py, bytes))
    }

    /// A transform from the addressed image's device RGB to sRGB.
    ///
    /// It is built once and applied to each decoded RGB array with
    /// `SrgbTransform.apply`.
    ///
    /// Returns
    /// -------
    /// SrgbTransform or None
    ///     The transform, or `None` when the image has no usable ICC profile.
    fn srgb_transform(&self, py: Python<'_>) -> Option<crate::icc::SrgbTransform> {
        let image = self.inner.image(self.image_idx)?;
        // The profile is read as in `icc_profile`, and a transform takes
        // milliseconds to build.
        let inner = py.detach(|| petunia_core::SrgbTransform::from_icc(image.icc_profile()?))?;
        Some(crate::icc::SrgbTransform { inner })
    }

    /// The label, macro and thumbnail images, as a list of dicts.
    ///
    /// Each dict has the keys `name`, `width`, `height` and `role`, and
    /// `decode_associated` reads one by name. The list is `images` without the
    /// pyramids.
    #[getter]
    fn associated_images<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let items: Vec<Bound<'py, PyDict>> = self
            .inner
            .images()
            .iter()
            .map(|i| i.desc())
            .filter(|d| d.role != ImageRole::Pyramid)
            .map(|desc| {
                let d = PyDict::new(py);
                let name = desc.name.as_deref().unwrap_or(desc.role.name());
                d.set_item("name", name)?;
                d.set_item("width", desc.base_dimensions.0)?;
                d.set_item("height", desc.base_dimensions.1)?;
                d.set_item("role", desc.role.name())?;
                Ok(d)
            })
            .collect::<PyResult<_>>()?;
        PyList::new(py, items)
    }

    /// Decode one associated image in full.
    ///
    /// Parameters
    /// ----------
    /// name : str
    ///     `"label"`, `"macro"` (or `"overview"`), `"thumbnail"`, or the `name`
    ///     of an entry in `associated_images`.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     The image, shaped `(H, W)` for one channel and `(H, W, C)`
    ///     otherwise.
    ///
    /// Raises
    /// ------
    /// MissingFieldError
    ///     When the slide has no such image.
    fn decode_associated<'py>(
        &self,
        py: Python<'py>,
        name: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let scan = self.inner.clone();
        let arr = py
            .detach(move || -> petunia_core::Result<petunia_core::Array> {
                let role = match name.as_str() {
                    "label" => Some(ImageRole::Label),
                    "macro" | "overview" => Some(ImageRole::Macro),
                    "thumbnail" => Some(ImageRole::Thumbnail),
                    _ => None,
                };
                let img = scan
                    .images()
                    .iter()
                    .find(|i| {
                        if let Some(r) = role
                            && i.role() == r {
                                return true;
                            }
                        i.name() == Some(name.as_str())
                    })
                    .ok_or_else(|| {
                        Error::MissingField(format!("associated image {name:?}"))
                    })?;
                img.read(petunia_core::Region::all().level(0).interleaved())
            })
            .map_err(to_pyerr)?;
        crate::convert::array_to_numpy(py, arr)
    }

    /// Display settings for each channel of the addressed image, as a list of
    /// dicts.
    ///
    /// Each dict has the keys `label`, `color`, `window` and `active`. `color`
    /// is an `(r, g, b)` tuple or `None`, and `window` is a dict with `start`,
    /// `end`, `min` and `max`, or `None`. The list is in channel order, and
    /// empty when the source records no display settings.
    #[getter]
    fn channel_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let items: Vec<Bound<'py, PyDict>> = self
            .image()?
            .channel_info()
            .iter()
            .map(|ch| {
                let d = PyDict::new(py);
                d.set_item("label", ch.label.clone())?;
                d.set_item("color", ch.color.map(|[r, g, b]| (r, g, b)))?;
                match &ch.window {
                    Some(w) => {
                        let wd = PyDict::new(py);
                        wd.set_item("start", w.start)?;
                        wd.set_item("end", w.end)?;
                        wd.set_item("min", w.min)?;
                        wd.set_item("max", w.max)?;
                        d.set_item("window", wd)?;
                    }
                    None => d.set_item("window", py.None())?,
                }
                d.set_item("active", ch.active)?;
                Ok(d)
            })
            .collect::<PyResult<_>>()?;
        PyList::new(py, items)
    }

    /// An overview of the main pyramid whose longer edge is at most `max_edge`.
    ///
    /// The source is the stored thumbnail image when it is at least `max_edge`
    /// across and has the slide's shape, since it decodes fastest, and the
    /// coarsest large-enough pyramid level otherwise. A label or macro image is
    /// never used. A source larger than `max_edge` is downscaled by area
    /// averaging, keeping the aspect ratio, and a slide smaller than
    /// `max_edge` comes back at its own size. The main pyramid is read
    /// whatever `image_index` addresses. For
    /// another filter or an exact size, `Level.resize` reads a level and
    /// resamples it.
    ///
    /// Parameters
    /// ----------
    /// max_edge : int
    ///     The largest allowed width or height, in pixels, at least 1.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     The overview, shaped `(H, W)` for one channel and `(H, W, C)`
    ///     otherwise.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     When `max_edge` is 0.
    fn thumbnail<'py>(&self, py: Python<'py>, max_edge: u32) -> PyResult<Bound<'py, PyAny>> {
        if max_edge == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err("max_edge must be at least 1"));
        }
        let scan = self.inner.clone();
        let arr = py.detach(move || petunia::ops::thumbnail(&scan, max_edge)).map_err(to_pyerr)?;
        crate::convert::array_to_numpy(py, arr)
    }

    /// The coarsest level whose downsample is at most `target`.
    ///
    /// Level 0 is returned when no level qualifies.
    ///
    /// Parameters
    /// ----------
    /// target : float
    ///     A downsample factor relative to level 0.
    ///
    /// Returns
    /// -------
    /// int
    ///     The level index.
    ///
    /// See Also
    /// --------
    /// Scan.resolve : A level plus the residual rescale for a physical target.
    fn best_level_for_downsample(&self, target: f64) -> Option<usize> {
        let img = self.inner.image(self.image_idx)?;
        (0..img.level_count())
            .rev()
            .find(|&i| img.level_downsample(i).is_some_and(|d| d <= target))
            .or(Some(0))
    }

    /// Resolve a physical target to a pyramid level and a residual rescale.
    ///
    /// Exactly one target is given. The returned `Resolution` names the level
    /// to read and the scale from that level to the target, and
    /// `Level.tiles_at`, `Level.par_tiles_at` and `Level.read_region_at` read
    /// at it.
    ///
    /// Parameters
    /// ----------
    /// mpp : float, optional
    ///     Microns per pixel on both axes. Needs `petunia.mpp_x` and
    ///     `petunia.mpp_y` in the metadata.
    /// mpp_xy : tuple[float, float], optional
    ///     Microns per pixel as `(x, y)`, for unequal axes. Needs the same
    ///     metadata as `mpp`.
    /// magnification : float, optional
    ///     An objective magnification, such as `20.0`, resolved against the
    ///     slide's own `petunia.objective_power`.
    /// downsample : float, optional
    ///     A factor relative to level 0, which needs no metadata.
    /// allow_upsample : bool, default False
    ///     Whether a target finer than level 0 is allowed. Reaching one invents
    ///     pixels the scanner never recorded.
    ///
    /// Returns
    /// -------
    /// Resolution
    ///     The level to read and the rescale from it to the target.
    ///
    /// Raises
    /// ------
    /// MissingFieldError
    ///     When the slide lacks the metadata the target needs. `with_mpp` and
    ///     `with_objective_power` supply it.
    /// InvalidOperationError
    ///     When the target is not positive, or is finer than level 0 and
    ///     `allow_upsample` is false.
    /// PetuniaError
    ///     When no target or more than one is given.
    ///
    /// Examples
    /// --------
    /// >>> res = slide.resolve(mpp=0.5)
    /// >>> level = slide.level(res.level)
    /// >>> for tile in level.tiles_at(res, (256, 256), "box"):
    /// ...     x0, y0 = res.to_base(tile.x, tile.y)
    #[pyo3(signature = (mpp=None, mpp_xy=None, magnification=None, downsample=None, allow_upsample=false))]
    fn resolve(
        &self,
        mpp: Option<f64>,
        mpp_xy: Option<(f64, f64)>,
        magnification: Option<f64>,
        downsample: Option<f64>,
        allow_upsample: bool,
    ) -> PyResult<crate::resolution::Resolution> {
        use petunia_core::Target;
        let mut chosen: Option<Target> = None;
        let mut set = |t: Target| -> PyResult<()> {
            if chosen.is_some() {
                return Err(crate::InvalidOperationError::new_err(
                    "resolve: pass exactly one of mpp / mpp_xy / magnification / downsample",
                ));
            }
            chosen = Some(t);
            Ok(())
        };
        if let Some(v) = mpp {
            set(Target::Mpp(v))?;
        }
        if let Some((x, y)) = mpp_xy {
            set(Target::MppXy(x, y))?;
        }
        if let Some(v) = magnification {
            set(Target::Magnification(v))?;
        }
        if let Some(v) = downsample {
            set(Target::Downsample(v))?;
        }
        let target = chosen.ok_or_else(|| {
            crate::InvalidOperationError::new_err(
                "resolve: pass one of mpp / mpp_xy / magnification / downsample",
            )
        })?;

        let pyr = self.image()?;
        let inner =
            pyr.resolve_with(target, allow_upsample)
                .map_err(to_pyerr)?;
        Ok(crate::resolution::Resolution { inner })
    }

    fn __repr__(&self) -> String {
        let n = self.level_count();
        let dims = self.inner.image(self.image_idx).and_then(|p| p.level_dimensions(0));
        match dims {
            Some((w, h)) => format!("Scan(image={}, level_count={n}, base={w}x{h})", self.image_idx),
            None => format!("Scan(image={}, level_count={n})", self.image_idx),
        }
    }
}

pub(crate) fn axes_to_dict<'py>(
    py: Python<'py>,
    axes: &petunia_core::Axes,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("z", axis_extent_to_dict(py, axes.z)?)?;
    d.set_item("c", axis_extent_to_dict(py, axes.c)?)?;
    d.set_item("t", axis_extent_to_dict(py, axes.t)?)?;
    d.set_item("dimension_order", axes.dimension_order.name())?;
    Ok(d)
}

fn axis_extent_to_dict<'py>(
    py: Python<'py>,
    e: petunia_core::AxisExtent,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("size", e.size)?;
    d.set_item("readable", e.readable.name())?;
    if let AxisRead::Pinned(i) = e.readable {
        d.set_item("pinned_at", i)?;
    }
    Ok(d)
}
