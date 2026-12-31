// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Unified `Level` pyclass + tile iterators.
//!
//! Read methods mirror the Rust `Image` read family.
//!
//! - `__getitem__(y, x)` gives 2-D HWC at `Plane::ZERO` with every channel.
//! - `read_plane(plane, c, y, x)` gives 2-D HWC at the named plane, with
//!   channel selection.
//! - `read_cyx(c, y, x)` gives 2-D HWC at `Plane::ZERO` with channels
//!   interleaved, which is sugar for `read_plane(Plane::ZERO, c, y, x)`.
//! - `read_rgb(y, x)` is the typed brightfield shortcut.
//! - `read(t=, c=, z=, y=, x=)` is the N-D form, returning a planar-C numpy
//!   array of shape `(T, C, Z, Y, X)`, always 5-D.


use numpy::PyArrayMethods;
use petunia_core::{Array, ChannelStorage, LevelRect, Plane, Region, ResamplePlan, Scratch, Tiles};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyEllipsis, PySlice, PyTuple};

use crate::convert::{array_to_numpy, array_to_numpy_indexed, array_to_numpy_nd, out_bytes};
use crate::filter::parse_filter;
use crate::parallel::ParTileIterator;
use crate::resolution::Resolution;
use crate::tile::TileItem;
use crate::to_pyerr;

/// One pyramid level of an image, read like a numpy array.
///
/// Indexing reads a region at plane `t = 0, z = 0`, the way numpy basic
/// indexing reads an array shaped `(height, width)` for one channel and
/// `(height, width, C)` otherwise. `level[y0:y1, x0:x1]` returns every
/// channel, and `level[y0:y1, x0:x1, k]` returns channel `k` with that axis
/// dropped. An int drops its axis, a slice takes a step of 1, a negative index
/// counts from the end, `...` fills the axes it stands for, and an omitted
/// trailing axis reads in full. Coordinates are in this level's own pixels.
///
/// `read_plane` and `read` address other planes, and the tile walks cover the
/// level in pieces.
///
/// Examples
/// --------
/// >>> level = slide.level(0)
/// >>> level[0:512, 0:512].shape
/// (512, 512, 3)
/// >>> level[0:512, 0:512, 0].shape
/// (512, 512)
#[pyclass(module = "petunia", frozen)]
pub struct Level {
    /// The image handle this level belongs to.
    ///
    /// Cheap to clone (it is a bundle of `Arc`s), which is what lets every read
    /// hand an owned copy to `py.detach` instead of re-resolving a container by
    /// index inside the closure.
    pub(crate) image: petunia_core::Image,
    pub(crate) level_idx: usize,
}

impl Level {
    /// The [`petunia_core::LevelInfo`] this level declares about itself.
    fn info(&self) -> &petunia_core::LevelInfo {
        self.image.level_info(self.level_idx).expect("level index validated at Scan::level")
    }

    /// The layout a walk's `layout` argument names, where `"stored"` is the
    /// level's own and no argument is interleaved.
    fn layout(&self, layout: Option<&str>) -> PyResult<ChannelStorage> {
        match layout {
            None | Some("interleaved") => Ok(ChannelStorage::Interleaved),
            Some("planar") => Ok(ChannelStorage::Planar),
            Some("stored") => Ok(self.info().channel_storage),
            Some(other) => Err(PyValueError::new_err(format!(
                "layout must be \"interleaved\", \"planar\" or \"stored\", got {other:?}"
            ))),
        }
    }

    /// A `Tiles` request in `layout`.
    fn laid_out(spec: Tiles, layout: ChannelStorage) -> Tiles {
        match layout {
            ChannelStorage::Interleaved => spec.interleaved(),
            ChannelStorage::Planar => spec.planar(),
        }
    }

    /// A [`Tiles`] spec pinned to this level, with the tiles' channels held as
    /// `layout` says.
    fn spec_in(&self, tile: (u32, u32), plane: Plane, c: (u32, u32), layout: ChannelStorage) -> Tiles {
        Self::laid_out(Tiles::size(tile.0, tile.1).level(self.level_idx).plane(plane).c(c.0..c.1), layout)
    }

    /// A slide-space [`Region`] pinned to this level, from a rectangle in this
    /// level's own pixel grid.
    ///
    /// Python's `Level` is a numpy-style view of one level's array, so its
    /// coordinates are level-local, while `Region` is slide-space throughout.
    /// [`petunia_core::Image::slide_rect`] is the one place that crossing is
    /// implemented; `.level()` then pins the read so the round trip is exact
    /// rather than merely close.
    fn region(&self, y: std::ops::Range<u32>, x: std::ops::Range<u32>) -> Region {
        let rect = LevelRect::new(x.start, y.start, x.end, y.end);
        let slide = self.image.slide_rect(self.level_idx, rect).expect("level index validated");
        Region::rect(slide).level(self.level_idx)
    }
}

#[pymethods]
impl Level {
    /// This level's index in the pyramid, where 0 is full resolution.
    #[getter]
    fn index(&self) -> usize {
        self.level_idx
    }

    /// The `(width, height)` of this level, in pixels.
    #[getter]
    fn dimensions(&self) -> (u32, u32) {
        let i = self.info();
        (i.width, i.height)
    }

    /// The shape `level[...]` indexes, as a numpy array of the level would
    /// have it: `(height, width)` for one channel, which indexing returns
    /// without a channel axis, and `(height, width, channels)` otherwise.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        let i = self.info();
        if i.axes.c.size > 1 {
            pyo3::types::PyTuple::new(py, [i.height, i.width, i.axes.c.size])
        } else {
            pyo3::types::PyTuple::new(py, [i.height, i.width])
        }
    }

    /// The number of axes `level[...]` indexes: 2 for one channel, 3
    /// otherwise.
    #[getter]
    fn ndim(&self) -> usize {
        if self.info().axes.c.size > 1 { 3 } else { 2 }
    }

    /// The numpy dtype every read of this level returns.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArrayDescr> {
        crate::convert::dtype_of(py, self.info().sample_type)
    }

    /// The width of this level, in pixels.
    #[getter]
    fn width(&self) -> u32 {
        self.info().width
    }

    /// The height of this level, in pixels.
    #[getter]
    fn height(&self) -> u32 {
        self.info().height
    }

    /// The `(width, height)` of a stored tile at this level.
    ///
    /// A stored tile is the unit the codec decodes, and `native_tiles` walks
    /// them.
    #[getter]
    fn tile_dimensions(&self) -> (u32, u32) {
        let i = self.info();
        (i.tile_width, i.tile_height)
    }

    /// The `(cols, rows)` of the stored tile grid.
    #[getter]
    fn tile_grid(&self) -> (u32, u32) {
        self.info().tile_grid()
    }

    /// The number of stored tiles at this level, the product of `tile_grid`.
    #[getter]
    fn tile_count(&self) -> u64 {
        self.info().tile_count()
    }

    /// The scale of this level relative to level 0, a factor of at least 1.
    #[getter]
    fn downsample(&self) -> f64 {
        self.info().downsample
    }

    /// The sample dtype and channel count as one string, such as `"uint8 × 3"`.
    ///
    /// A single-channel level gives the dtype alone, such as `"uint16"`.
    #[getter]
    fn pixel_format(&self) -> String {
        let info = self.info();
        let channels = info.axes.c.size;
        if channels == 1 {
            info.sample_type.name().to_string()
        } else {
            format!("{} × {}", info.sample_type.name(), channels)
        }
    }

    /// The dtype of one sample, such as `"uint8"`, `"uint16"` or `"float32"`.
    ///
    /// Every read of this level returns arrays of this dtype.
    #[getter]
    fn sample_type(&self) -> String {
        self.info().sample_type.name().to_string()
    }

    /// The number of channels on the `c` axis.
    ///
    /// Every sample of a pixel is a channel, so a brightfield RGB level has 3.
    #[getter]
    fn n_channels(&self) -> u32 {
        self.info().axes.c.size
    }

    /// How the source stores channels, `"interleaved"` or `"planar"`.
    ///
    /// `"interleaved"` keeps a pixel's channels together, as brightfield RGB
    /// does, and `"planar"` stores each channel as a plane of its own. It never
    /// changes which channels a `c` selection returns, only how much decoding
    /// the selection costs.
    #[getter]
    fn channel_storage(&self) -> String {
        self.info().channel_storage.name().to_string()
    }

    /// What the channels represent, `"grayscale"`, `"rgb"`, `"rgba"` or
    /// `"multichannel"`.
    ///
    /// `"rgb"` is device RGB, which `Scan.srgb_transform` converts to sRGB.
    /// `"multichannel"` channels are independent measurements, such as
    /// fluorescence stains, rather than the parts of one colour.
    #[getter]
    fn photometric(&self) -> String {
        self.info().photometric.name().to_string()
    }

    /// This level's `z`, `c` and `t` extents and dimension order, shaped like
    /// `Scan.axes`.
    ///
    /// A plane request is checked against the level that serves it, so this is
    /// the dict to consult before reading another plane.
    #[getter]
    fn axes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        crate::scan::axes_to_dict(py, &self.info().axes)
    }

    /// Numpy basic indexing on the level as an `(H, W)` (single-channel) or
    /// `(H, W, C)` (multi-channel) image at `Plane::ZERO`.
    ///
    /// Accepts the standard numpy forms, being an int which drops the axis, a
    /// slice `y0:y1` whose step must be 1, `:` or an omitted trailing axis for
    /// the full extent, a negative index, and a single `...`. Channels default
    /// to the full set, so `level[y0:y1, x0:x1]` on a brightfield slide returns
    /// HWC RGB, and
    /// `level[y0:y1, x0:x1, k]` selects a single channel. Use `read_plane` /
    /// `read` to address a non-zero `(t, z)` plane.
    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let info = self.info().clone();
        let multichannel = info.axes.c.size > 1;
        let max_axes = if multichannel { 3 } else { 2 };
        let idx = normalize_key(&key, max_axes)?;

        let (y0, y1, y_int) = parse_index(idx[0].as_ref(), info.height, "y")?;
        let (x0, x1, x_int) = parse_index(idx[1].as_ref(), info.width, "x")?;
        let (c0, c1, c_int) = if multichannel {
            parse_index(idx[2].as_ref(), info.axes.c.size, "c")?
        } else {
            (0, 1, false)
        };

        let image = self.image.clone();
        let region = self.region(y0..y1, x0..x1).c(c0..c1).interleaved();
        let arr = py.detach(move || image.read(region)).map_err(to_pyerr)?;
        array_to_numpy_indexed(py, arr, multichannel, y_int, x_int, c_int)
    }

    /// Read a region at a chosen `(t, z)` plane, with a channel selection.
    ///
    /// Parameters
    /// ----------
    /// plane : dict, tuple or None
    ///     The plane as `{"t": t, "z": z}` or `(t, z)`, where an omitted key is
    ///     0. `None` is `t = 0, z = 0`.
    /// c : int, slice or None
    ///     One channel, a range of channels, or `None` for every channel.
    /// y : int, slice or None
    ///     Rows of this level, as a slice with step 1, one row, or `None` for
    ///     all. An int keeps the axis with length 1.
    /// x : int, slice or None
    ///     Columns of this level, in the same forms as `y`.
    /// threads : int, optional
    ///     The most threads the read decodes on. The default, which 0 also
    ///     asks for, is every core, or `PETUNIA_NUM_THREADS` when it is set.
    /// out : numpy.ndarray, optional
    ///     An array to read into instead of a new one. It must be C-contiguous
    ///     and writable, with the shape and dtype the read returns, and the
    ///     read returns it. As with numpy's own `out=`, no other thread may
    ///     read or write the array until the call returns.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     The region, shaped `(H, W)` for one channel and `(H, W, C)`
    ///     otherwise.
    ///
    /// Raises
    /// ------
    /// AxisOutOfRangeError
    ///     When the plane or channels lie outside `axes`.
    /// AxisUnreadableError
    ///     When the plane is one this reader cannot address.
    #[pyo3(signature = (plane, c, y, x, *, threads = None, out = None))]
    #[allow(clippy::too_many_arguments)]
    fn read_plane<'py>(
        &self,
        py: Python<'py>,
        plane: Bound<'py, PyAny>,
        c: Option<Bound<'py, PyAny>>,
        y: Bound<'py, PyAny>,
        x: Bound<'py, PyAny>,
        threads: Option<usize>,
        out: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let plane = parse_plane(&plane)?;
        self.read_2d(py, plane, c.as_ref(), &y, &x, threads, out)
    }

    /// Read a region at plane `t = 0, z = 0`, with a channel selection.
    ///
    /// It is `read_plane(None, c, y, x)`.
    ///
    /// Parameters
    /// ----------
    /// c : int, slice or None
    ///     One channel, a range of channels, or `None` for every channel.
    /// y : int, slice or None
    ///     Rows of this level, as a slice with step 1, one row, or `None` for
    ///     all.
    /// x : int, slice or None
    ///     Columns of this level, in the same forms as `y`.
    /// threads : int, optional
    ///     The most threads the read decodes on. The default, which 0 also
    ///     asks for, is every core, or `PETUNIA_NUM_THREADS` when it is set.
    /// out : numpy.ndarray, optional
    ///     An array to read into instead of a new one. It must be C-contiguous
    ///     and writable, with the shape and dtype the read returns, and the
    ///     read returns it. As with numpy's own `out=`, no other thread may
    ///     read or write the array until the call returns.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     The region, shaped `(H, W)` for one channel and `(H, W, C)`
    ///     otherwise.
    #[pyo3(signature = (c, y, x, *, threads = None, out = None))]
    fn read_cyx<'py>(
        &self,
        py: Python<'py>,
        c: Bound<'py, PyAny>,
        y: Bound<'py, PyAny>,
        x: Bound<'py, PyAny>,
        threads: Option<usize>,
        out: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.read_2d(py, Plane::ZERO, Some(&c), &y, &x, threads, out)
    }

    /// Read a region of an RGB level as an `(H, W, 3)` array.
    ///
    /// The level must be three-channel RGB, which `photometric` and
    /// `n_channels` report.
    ///
    /// Parameters
    /// ----------
    /// y : int, slice or None
    ///     Rows of this level, as a slice with step 1, one row, or `None` for
    ///     all.
    /// x : int, slice or None
    ///     Columns of this level, in the same forms as `y`.
    /// threads : int, optional
    ///     The most threads the read decodes on. The default, which 0 also
    ///     asks for, is every core, or `PETUNIA_NUM_THREADS` when it is set.
    /// out : numpy.ndarray, optional
    ///     An array to read into instead of a new one. It must be C-contiguous
    ///     and writable, with the shape and dtype the read returns, and the
    ///     read returns it. As with numpy's own `out=`, no other thread may
    ///     read or write the array until the call returns.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     The region, shaped `(H, W, 3)`.
    ///
    /// Raises
    /// ------
    /// PetuniaError
    ///     When the level is not three-channel RGB.
    #[pyo3(signature = (y, x, *, threads = None, out = None))]
    fn read_rgb<'py>(
        &self,
        py: Python<'py>,
        y: Bound<'py, PyAny>,
        x: Bound<'py, PyAny>,
        threads: Option<usize>,
        out: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let info = self.info().clone();
        if info.photometric != petunia_core::Photometric::Rgb || info.axes.c.size != 3 {
            return Err(crate::InvalidOperationError::new_err(format!(
                "read_rgb: level is not RGB (photometric {:?}, {} channels); \
                 use read_cyx or read",
                info.photometric, info.axes.c.size
            )));
        }
        let (y0, y1) = parse_bound(&y, info.height, "y")?;
        let (x0, x1) = parse_bound(&x, info.width, "x")?;
        let region = with_threads(self.region(y0..y1, x0..x1).interleaved(), threads);
        let shape = vec![(y1 - y0) as usize, (x1 - x0) as usize, 3];
        self.read_numpy(py, region, shape, out, array_to_numpy)
    }

    /// Read a block of any axes as a 5-D `(T, C, Z, Y, X)` array.
    ///
    /// Each axis takes a slice with step 1, an int, or `None` for the whole
    /// axis, and an int keeps its axis with length 1. The array always has five
    /// dimensions and one sample per element, so a brightfield read has
    /// `C == 3`.
    ///
    /// Parameters
    /// ----------
    /// t : int, slice or None, optional
    ///     Timepoints.
    /// c : int, slice or None, optional
    ///     Channels.
    /// z : int, slice or None, optional
    ///     Focal planes.
    /// y : int or slice
    ///     Rows of this level. Required.
    /// x : int or slice
    ///     Columns of this level. Required.
    /// threads : int, optional
    ///     The most threads the read decodes on. The default, which 0 also
    ///     asks for, is every core, or `PETUNIA_NUM_THREADS` when it is set.
    /// out : numpy.ndarray, optional
    ///     An array to read into instead of a new one. It must be C-contiguous
    ///     and writable, with the shape and dtype the read returns, and the
    ///     read returns it. As with numpy's own `out=`, no other thread may
    ///     read or write the array until the call returns.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     The block, shaped `(T, C, Z, Y, X)`.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     When `y` or `x` is missing.
    /// PetuniaError
    ///     When an int index lies outside its axis.
    /// AxisUnreadableError
    ///     When the selection includes an index this reader cannot address,
    ///     which `axes` reports as pinned.
    ///
    /// Examples
    /// --------
    /// >>> block = level.read(c=slice(0, 5), z=slice(0, 12),
    /// ...                    y=slice(0, 1024), x=slice(0, 1024))
    /// >>> block.shape
    /// (1, 5, 12, 1024, 1024)
    #[pyo3(signature = (t = None, c = None, z = None, y = None, x = None, *, threads = None, out = None))]
    #[allow(clippy::too_many_arguments)]
    fn read<'py>(
        &self,
        py: Python<'py>,
        t: Option<Bound<'py, PyAny>>,
        c: Option<Bound<'py, PyAny>>,
        z: Option<Bound<'py, PyAny>>,
        y: Option<Bound<'py, PyAny>>,
        x: Option<Bound<'py, PyAny>>,
        threads: Option<usize>,
        out: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let info = self.info().clone();
        let yb = y.ok_or_else(|| PyTypeError::new_err("read: missing y= argument"))?;
        let xb = x.ok_or_else(|| PyTypeError::new_err("read: missing x= argument"))?;
        let (y0, y1) = parse_bound(&yb, info.height, "y")?;
        let (x0, x1) = parse_bound(&xb, info.width, "x")?;
        let (t0, t1) = match &t {
            Some(b) => parse_bound(b, info.axes.t.size, "t")?,
            None => (0, info.axes.t.size),
        };
        let (c0, c1) = match &c {
            Some(b) => parse_bound(b, info.axes.c.size, "c")?,
            None => (0, info.axes.c.size),
        };
        let (z0, z1) = match &z {
            Some(b) => parse_bound(b, info.axes.z.size, "z")?,
            None => (0, info.axes.z.size),
        };
        let region =
            with_threads(self.region(y0..y1, x0..x1).t(t0..t1).z(z0..z1).c(c0..c1).planar(), threads);
        let shape = [t1 - t0, c1 - c0, z1 - z0, y1 - y0, x1 - x0].map(|n| n as usize).to_vec();
        self.read_numpy(py, region, shape, out, array_to_numpy_nd)
    }

    /// Walk this level in tiles of a chosen size.
    ///
    /// Tiles at the right and bottom edges are cropped to the level. Each step
    /// decodes one tile, and `par_tiles` is the parallel form.
    ///
    /// Parameters
    /// ----------
    /// tile_size : tuple[int, int]
    ///     The `(width, height)` of a tile, both non-zero.
    /// plane : dict, tuple or None, optional
    ///     The `(t, z)` plane, as in `read_plane`. `None` is `t = 0, z = 0`.
    /// c : int, slice or None, optional
    ///     One channel, a range of channels, or `None` for every channel.
    /// layout : str, optional
    ///     How a tile holds its channels, as in `par_tiles`.
    ///
    /// Returns
    /// -------
    /// TileIterator
    ///     An iterator of `TileItem`, each carrying its own position.
    ///
    /// Raises
    /// ------
    /// PetuniaError
    ///     When `tile_size` has a zero dimension.
    #[pyo3(signature = (tile_size, *, plane = None, c = None, layout = None))]
    fn tiles<'py>(
        slf: Py<Self>,
        py: Python<'py>,
        tile_size: (u32, u32),
        plane: Option<Bound<'py, PyAny>>,
        c: Option<Bound<'py, PyAny>>,
        layout: Option<&str>,
    ) -> PyResult<TileIterator> {
        let (tw, th) = tile_size;
        if tw == 0 || th == 0 {
            return Err(crate::InvalidOperationError::new_err(format!(
                "tiles: tile_size must be non-zero, got ({tw}, {th})"
            )));
        }
        let plane = parse_optional_plane(py, plane.as_ref())?;
        let c = resolve_tile_c(py, &slf, c.as_ref())?;
        let b = slf.bind(py).borrow();
        let i = b.info();
        let dims = (i.width, i.height);
        let inner = b.image.tiles(b.spec_in(tile_size, plane, c, b.layout(layout)?)).map_err(to_pyerr)?;
        Ok(TileIterator { inner, plane, c, dims })
    }

    /// Walk this level's stored tiles, one codec tile per step.
    ///
    /// Each tile decodes without resampling or re-tiling, which makes this the
    /// cheapest full pass over a level. An edge tile's array keeps the codec's
    /// padding, and `TileItem.width` and `TileItem.height` give the valid
    /// region. `par_native_tiles` is the parallel form.
    ///
    /// Parameters
    /// ----------
    /// plane : dict, tuple or None, optional
    ///     The `(t, z)` plane, as in `read_plane`. `None` is `t = 0, z = 0`.
    /// c : int, slice or None, optional
    ///     One channel, a range of channels, or `None` for every channel.
    /// layout : str, optional
    ///     How a tile holds its channels, as in `par_tiles`.
    ///
    /// Returns
    /// -------
    /// TileIterator
    ///     An iterator of `TileItem`, each carrying its own position.
    #[pyo3(signature = (*, plane = None, c = None, layout = None))]
    fn native_tiles<'py>(
        slf: Py<Self>,
        py: Python<'py>,
        plane: Option<Bound<'py, PyAny>>,
        c: Option<Bound<'py, PyAny>>,
        layout: Option<&str>,
    ) -> PyResult<TileIterator> {
        let plane = parse_optional_plane(py, plane.as_ref())?;
        let c = resolve_tile_c(py, &slf, c.as_ref())?;
        let b = slf.bind(py).borrow();
        let i = b.info();
        let dims = (i.width, i.height);
        let spec = Self::laid_out(Tiles::native().level(b.level_idx).plane(plane).c(c.0..c.1), b.layout(layout)?);
        let inner = b.image.tiles(spec).map_err(to_pyerr)?;
        Ok(TileIterator { inner, plane, c, dims })
    }

    /// Hint that these stored tiles are about to be read, in this order.
    ///
    /// A slide read over the network starts fetching their bytes, so later
    /// reads overlap the requests with the decode of the tiles before them. A
    /// local file ignores it. The hint returns at once and never fails, and the
    /// parallel tile iterators issue their own.
    ///
    /// Parameters
    /// ----------
    /// tiles : list[tuple[int, int]]
    ///     Stored tiles as `(col, row)`, within `tile_grid`.
    /// plane : dict, tuple or None, optional
    ///     The `(t, z)` plane, as in `read_plane`. `None` is `t = 0, z = 0`.
    /// c : int, slice or None, optional
    ///     One channel, a range of channels, or `None` for every channel.
    #[pyo3(signature = (tiles, *, plane = None, c = None))]
    fn prefetch<'py>(
        slf: Py<Self>,
        py: Python<'py>,
        tiles: Vec<(u32, u32)>,
        plane: Option<Bound<'py, PyAny>>,
        c: Option<Bound<'py, PyAny>>,
    ) -> PyResult<()> {
        let plane = parse_optional_plane(py, plane.as_ref())?;
        let c = resolve_tile_c(py, &slf, c.as_ref())?;
        let b = slf.bind(py).borrow();
        let sel = petunia_core::Selection::new(plane, c);
        // A forked process has yet to make its own connection to the slide's
        // server, with the credentials that may take, and the first hint
        // makes it. Everywhere else a hint starts requests and waits for
        // none, and giving up the interpreter lock for it would cost more
        // than the hint.
        if petunia_core::concurrency::forked() {
            let (image, level) = (b.image.clone(), b.level_idx);
            drop(b);
            py.detach(move || image.prefetch(level, &tiles, sel));
        } else {
            b.image.prefetch(b.level_idx, &tiles, sel);
        }
        Ok(())
    }

    /// This whole level reduced `2**shift` times in each direction, when its
    /// codec can decode at a reduced scale.
    ///
    /// The decode skips most of the work for the pixels it does not make, so
    /// it is the cheap way to a thumbnail or overview of a level. Each pixel is
    /// close to the mean of its `2**shift` square of the level, not equal to
    /// it, so it never stands in for a read of the level's own pixels. The size
    /// rounds up, and every channel comes back interleaved.
    ///
    /// Parameters
    /// ----------
    /// shift : int
    ///     1, 2 or 3, for a half, a quarter or an eighth of the level.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray or None
    ///     The reduced level, shaped as `__getitem__` shapes a read, or `None`
    ///     when the level's codec has no reduced decode, for the caller to read
    ///     the level and `resize` it instead.
    ///
    /// Raises
    /// ------
    /// InvalidOperationError
    ///     When `shift` is not 1, 2 or 3.
    ///
    /// See Also
    /// --------
    /// Scan.thumbnail : An overview bounded by its longer edge, from whichever
    ///     level or associated image serves it best.
    fn read_reduced<'py>(&self, py: Python<'py>, shift: u32) -> PyResult<Option<Bound<'py, PyAny>>> {
        let image = self.image.clone();
        let level = self.level_idx;
        let reduced = py.detach(move || image.read_reduced(level, shift)).map_err(to_pyerr)?;
        reduced.map(|a| array_to_numpy(py, a)).transpose()
    }

    /// Read this whole level and resample it to a new width and height.
    ///
    /// The level is decoded into memory first. For work at a physical
    /// resolution, `tiles_at` and `par_tiles_at` produce the same pixels tile
    /// by tile without holding the level.
    ///
    /// Parameters
    /// ----------
    /// size : tuple[int, int]
    ///     The output `(width, height)`, both non-zero.
    /// filter : Filter or str
    ///     The resampling kernel. It has no default, because area averaging a
    ///     label mask would invent label values.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     The resampled level, shaped `(height, width)` for one channel and
    ///     `(height, width, C)` otherwise.
    ///
    /// Raises
    /// ------
    /// PetuniaError
    ///     When `size` has a zero dimension or `filter` is not a known kernel.
    ///
    /// See Also
    /// --------
    /// resize : The same resample for an array already in memory.
    #[pyo3(signature = (size, filter))]
    fn resize<'py>(
        &self,
        py: Python<'py>,
        size: (u32, u32),
        filter: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let f = parse_filter(&filter)?;
        let (w, h) = size;
        if w == 0 || h == 0 {
            return Err(crate::InvalidOperationError::new_err(format!(
                "resize: target size must be non-zero, got {w}x{h}"
            )));
        }
        let image = self.image.clone();
        let info = self.info();
        let region = self.region(0..info.height, 0..info.width).interleaved();
        let img = py
            .detach(move || -> petunia_core::Result<Array> {
                let full = image.read(region)?;
                petunia_core::resize(&full, (w, h), f)
            })
            .map_err(to_pyerr)?;
        array_to_numpy(py, img)
    }

    /// Walk this level resampled to a new size, in tiles of a chosen size.
    ///
    /// Tile positions are in the resampled grid. The tiles join without seams,
    /// and the mosaic equals resampling the whole level at once. `tiles_at`
    /// takes the size from a `Resolution` instead.
    ///
    /// Parameters
    /// ----------
    /// tile_size : tuple[int, int]
    ///     The `(width, height)` of a tile in the resampled grid.
    /// size : tuple[int, int]
    ///     The `(width, height)` of the resampled level, both non-zero.
    /// filter : Filter or str
    ///     The resampling kernel. It has no default, because area averaging a
    ///     label mask would invent label values.
    /// plane : dict, tuple or None, optional
    ///     The `(t, z)` plane, as in `read_plane`. `None` is `t = 0, z = 0`.
    /// c : int, slice or None, optional
    ///     One channel, a range of channels, or `None` for every channel.
    /// layout : str, optional
    ///     How a tile holds its channels, as in `par_tiles`.
    ///
    /// Returns
    /// -------
    /// TileIterator
    ///     An iterator of `TileItem`, positioned in the resampled grid.
    ///
    /// Raises
    /// ------
    /// PetuniaError
    ///     When `size` has a zero dimension or `filter` is not a known kernel.
    #[pyo3(signature = (tile_size, size, filter, *, plane = None, c = None, layout = None))]
    #[allow(clippy::too_many_arguments)]
    fn tiles_scaled<'py>(
        slf: Py<Self>,
        py: Python<'py>,
        tile_size: (u32, u32),
        size: (u32, u32),
        filter: Bound<'py, PyAny>,
        plane: Option<Bound<'py, PyAny>>,
        c: Option<Bound<'py, PyAny>>,
        layout: Option<&str>,
    ) -> PyResult<TileIterator> {
        let f = parse_filter(&filter)?;
        if size.0 == 0 || size.1 == 0 {
            return Err(crate::InvalidOperationError::new_err(format!(
                "tiles_scaled: target dimensions must be non-zero, got {}x{}",
                size.0, size.1
            )));
        }
        let plane = parse_optional_plane(py, plane.as_ref())?;
        let c = resolve_tile_c(py, &slf, c.as_ref())?;
        let b = slf.bind(py).borrow();
        let spec = b.spec_in(tile_size, plane, c, b.layout(layout)?).extent(size.0, size.1).filter(f);
        let inner = b.image.tiles(spec).map_err(to_pyerr)?;
        Ok(TileIterator { inner, plane, c, dims: size })
    }

    /// Walk this level at a resolved physical resolution, in tiles of a chosen
    /// size.
    ///
    /// It is called on `slide.level(res.level)`. Tile positions are in the grid
    /// of `res.dimensions`, and `Resolution.to_base` maps them to level 0. The
    /// tiles join without seams.
    ///
    /// Parameters
    /// ----------
    /// res : Resolution
    ///     A target from `Scan.resolve`, resolved for this level.
    /// tile_size : tuple[int, int]
    ///     The `(width, height)` of a tile at the target resolution.
    /// filter : Filter or str
    ///     The resampling kernel. It has no default, because area averaging a
    ///     label mask would invent label values.
    /// plane : dict, tuple or None, optional
    ///     The `(t, z)` plane, as in `read_plane`. `None` is `t = 0, z = 0`.
    /// c : int, slice or None, optional
    ///     One channel, a range of channels, or `None` for every channel.
    /// layout : str, optional
    ///     How a tile holds its channels, as in `par_tiles`.
    ///
    /// Returns
    /// -------
    /// TileIterator
    ///     An iterator of `TileItem`, positioned in the grid of
    ///     `res.dimensions`.
    ///
    /// Raises
    /// ------
    /// PetuniaError
    ///     When `res` was resolved for another level.
    ///
    /// Examples
    /// --------
    /// >>> res = slide.resolve(mpp=0.5)
    /// >>> for tile in slide.level(res.level).tiles_at(res, (256, 256), "box"):
    /// ...     x0, y0 = res.to_base(tile.x, tile.y)
    #[pyo3(signature = (res, tile_size, filter, *, plane = None, c = None, layout = None))]
    #[allow(clippy::too_many_arguments)]
    fn tiles_at<'py>(
        slf: Py<Self>,
        py: Python<'py>,
        res: &Resolution,
        tile_size: (u32, u32),
        filter: Bound<'py, PyAny>,
        plane: Option<Bound<'py, PyAny>>,
        c: Option<Bound<'py, PyAny>>,
        layout: Option<&str>,
    ) -> PyResult<TileIterator> {
        let f = parse_filter(&filter)?;
        let plane = parse_optional_plane(py, plane.as_ref())?;
        let c = resolve_tile_c(py, &slf, c.as_ref())?;
        let level_dims = {
            let b = slf.bind(py).borrow();
            let i = b.info();
            (i.width, i.height)
        };
        if level_dims != res.inner.level_dimensions {
            return Err(crate::InvalidOperationError::new_err(format!(
                "resolution was resolved against level {} ({}x{}) but this level is {}x{}; \
                 call tiles_at on slide.level(res.level)",
                res.inner.level,
                res.inner.level_dimensions.0,
                res.inner.level_dimensions.1,
                level_dims.0,
                level_dims.1
            )));
        }
        let dst = res.inner.dimensions;
        let b = slf.bind(py).borrow();
        let spec = b.spec_in(tile_size, plane, c, b.layout(layout)?).extent(dst.0, dst.1).filter(f);
        let inner = b.image.tiles(spec).map_err(to_pyerr)?;
        Ok(TileIterator { inner, plane, c, dims: dst })
    }

    /// Read one region at a resolved physical resolution.
    ///
    /// `y` and `x` index the grid of `res.dimensions` rather than this level's
    /// pixels, and `Resolution.to_base` maps them to level 0. It is called on
    /// `slide.level(res.level)`. A sweep over many regions is cheaper with
    /// `tiles_at`, which builds its resampling weights once.
    ///
    /// Parameters
    /// ----------
    /// res : Resolution
    ///     A target from `Scan.resolve`, resolved for this level.
    /// filter : Filter or str
    ///     The resampling kernel. It has no default, because area averaging a
    ///     label mask would invent label values.
    /// y : int, slice or None
    ///     Rows of the target grid, as a slice with step 1, one row, or `None`
    ///     for all.
    /// x : int, slice or None
    ///     Columns of the target grid, in the same forms as `y`.
    /// plane : dict, tuple or None, optional
    ///     The `(t, z)` plane, as in `read_plane`. `None` is `t = 0, z = 0`.
    /// c : int, slice or None, optional
    ///     One channel, a range of channels, or `None` for every channel.
    /// threads : int, optional
    ///     The most threads the read decodes on. The default, which 0 also
    ///     asks for, is every core, or `PETUNIA_NUM_THREADS` when it is set.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     The region, shaped `(H, W)` for one channel and `(H, W, C)`
    ///     otherwise.
    ///
    /// Raises
    /// ------
    /// PetuniaError
    ///     When `res` was resolved for another level.
    ///
    /// Examples
    /// --------
    /// >>> res = slide.resolve(mpp=0.5)
    /// >>> level = slide.level(res.level)
    /// >>> crop = level.read_region_at(res, "box", slice(0, 512), slice(0, 512))
    #[pyo3(signature = (res, filter, y, x, *, plane = None, c = None, threads = None))]
    #[allow(clippy::too_many_arguments)]
    fn read_region_at<'py>(
        &self,
        py: Python<'py>,
        res: &Resolution,
        filter: Bound<'py, PyAny>,
        y: Bound<'py, PyAny>,
        x: Bound<'py, PyAny>,
        plane: Option<Bound<'py, PyAny>>,
        c: Option<Bound<'py, PyAny>>,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let f = parse_filter(&filter)?;
        let plane = parse_optional_plane(py, plane.as_ref())?;
        let info = self.info().clone();
        let level_dims = (info.width, info.height);
        if level_dims != res.inner.level_dimensions {
            return Err(crate::InvalidOperationError::new_err(format!(
                "resolution was resolved against level {} ({}x{}) but this level is {}x{}; \
                 call read_region_at on slide.level(res.level)",
                res.inner.level,
                res.inner.level_dimensions.0,
                res.inner.level_dimensions.1,
                level_dims.0,
                level_dims.1
            )));
        }
        let (dw, dh) = res.inner.dimensions;
        let (y0, y1) = parse_bound(&y, dh, "y")?;
        let (x0, x1) = parse_bound(&x, dw, "x")?;
        let (c0, c1) = match &c {
            Some(obj) => parse_bound(obj, info.axes.c.size, "c")?,
            None => (0, info.axes.c.size),
        };
        let passthrough = level_dims == res.inner.dimensions;
        // Both branches read level-local rectangles, so both cross into slide
        // space the same way; `plan.src_rect` is computed in level pixels and
        // projected by `region`.
        let (src_y, src_x, dst_rect) = if passthrough {
            (y0..y1, x0..x1, None)
        } else {
            let plan = ResamplePlan::new(level_dims, (dw, dh), f).map_err(to_pyerr)?;
            let dst = LevelRect::new(x0, y0, x1, y1);
            let from = plan.src_rect(dst);
            (from.y0..from.y1, from.x0..from.x1, Some((plan, (from.x0, from.y0), dst)))
        };
        let image = self.image.clone();
        let region = with_threads(self.region(src_y, src_x).plane(plane).c(c0..c1).interleaved(), threads);
        let img = py
            .detach(move || -> petunia_core::Result<Array> {
                let src = image.read(region)?;
                match dst_rect {
                    None => Ok(src),
                    Some((plan, origin, dst)) => {
                        let mut scratch = Scratch::new();
                        plan.resample_rect(&src, origin, dst, &mut scratch)
                    }
                }
            })
            .map_err(to_pyerr)?;
        array_to_numpy(py, img)
    }

    /// Walk this level resampled to a new size, decoding on several threads.
    ///
    /// It is the parallel form of `tiles_scaled`, with the threading and tile
    /// order of `par_tiles`.
    ///
    /// Parameters
    /// ----------
    /// tile_size : tuple[int, int]
    ///     The `(width, height)` of a tile in the resampled grid, both
    ///     non-zero.
    /// size : tuple[int, int]
    ///     The `(width, height)` of the resampled level, both non-zero.
    /// filter : Filter or str
    ///     The resampling kernel. It has no default, because area averaging a
    ///     label mask would invent label values.
    /// threads : int, optional
    ///     The number of decode threads. The default, which 0 also asks for,
    ///     is every core, or `PETUNIA_NUM_THREADS` when it is set.
    /// queue : int, optional
    ///     The most decoded tiles held ahead of the loop. The default is twice
    ///     `threads`.
    /// plane : dict, tuple or None, optional
    ///     The `(t, z)` plane, as in `read_plane`. `None` is `t = 0, z = 0`.
    /// c : int, slice or None, optional
    ///     One channel, a range of channels, or `None` for every channel.
    /// layout : str, optional
    ///     How a tile holds its channels, as in `par_tiles`.
    ///
    /// Returns
    /// -------
    /// ParTileIterator
    ///     An iterator of `TileItem` in completion order.
    ///
    /// Raises
    /// ------
    /// PetuniaError
    ///     When `tile_size` or `size` has a zero dimension, or `filter` is not a
    ///     known kernel.
    #[pyo3(signature = (tile_size, size, filter, *, threads = None, queue = None, plane = None, c = None, layout = None))]
    #[allow(clippy::too_many_arguments)]
    fn par_tiles_scaled<'py>(
        slf: Py<Self>,
        py: Python<'py>,
        tile_size: (u32, u32),
        size: (u32, u32),
        filter: Bound<'py, PyAny>,
        threads: Option<usize>,
        queue: Option<usize>,
        plane: Option<Bound<'py, PyAny>>,
        c: Option<Bound<'py, PyAny>>,
        layout: Option<&str>,
    ) -> PyResult<ParTileIterator> {
        let f = parse_filter(&filter)?;
        let (tw, th) = tile_size;
        if tw == 0 || th == 0 {
            return Err(crate::InvalidOperationError::new_err(format!(
                "par_tiles_scaled: tile_size must be non-zero, got ({tw}, {th})"
            )));
        }
        if size.0 == 0 || size.1 == 0 {
            return Err(crate::InvalidOperationError::new_err(format!(
                "par_tiles_scaled: target dimensions must be non-zero, got {}x{}",
                size.0, size.1
            )));
        }
        let plane = parse_optional_plane(py, plane.as_ref())?;
        let c = resolve_tile_c(py, &slf, c.as_ref())?;
        let (threads, queue) = par_defaults(threads, queue);
        let (image, spec) = {
            let b = slf.bind(py).borrow();
            (b.image.clone(), b.spec_in(tile_size, plane, c, b.layout(layout)?).extent(size.0, size.1).filter(f))
        };
        Ok(ParTileIterator::start(image, spec.threads(threads), queue, tile_size, c))
    }

    /// Walk this level in tiles of a chosen size, decoding on several threads.
    ///
    /// Decoding runs on native threads with the interpreter lock released, and
    /// at most `queue` decoded tiles wait ahead of the loop, which bounds
    /// memory. Tiles arrive in completion order rather than grid order, so each
    /// `TileItem` carries its own position. `ParTileIterator.batched` groups
    /// the tiles into stacked arrays.
    ///
    /// Parameters
    /// ----------
    /// tile_size : tuple[int, int]
    ///     The `(width, height)` of a tile, both non-zero.
    /// threads : int, optional
    ///     The number of decode threads. The default, which 0 also asks for,
    ///     is every core, or `PETUNIA_NUM_THREADS` when it is set.
    /// queue : int, optional
    ///     The most decoded tiles held ahead of the loop. The default is twice
    ///     `threads`.
    /// plane : dict, tuple or None, optional
    ///     The `(t, z)` plane, as in `read_plane`. `None` is `t = 0, z = 0`.
    /// c : int, slice or None, optional
    ///     One channel, a range of channels, or `None` for every channel.
    /// layout : str, optional
    ///     How a tile holds its channels. `"interleaved"`, the default, gives
    ///     `(H, W, C)`, `"planar"` gives `(C, H, W)`, and `"stored"` whichever
    ///     the level stores, which reads without rearranging samples. A tile of
    ///     one channel is `(H, W)` in any layout.
    ///
    /// Returns
    /// -------
    /// ParTileIterator
    ///     An iterator of `TileItem` in completion order.
    ///
    /// Raises
    /// ------
    /// PetuniaError
    ///     When `tile_size` has a zero dimension.
    /// ValueError
    ///     When `layout` is not one of the three names.
    #[pyo3(signature = (tile_size, *, threads = None, queue = None, plane = None, c = None, layout = None))]
    #[allow(clippy::too_many_arguments)]
    fn par_tiles<'py>(
        slf: Py<Self>,
        py: Python<'py>,
        tile_size: (u32, u32),
        threads: Option<usize>,
        queue: Option<usize>,
        plane: Option<Bound<'py, PyAny>>,
        c: Option<Bound<'py, PyAny>>,
        layout: Option<&str>,
    ) -> PyResult<ParTileIterator> {
        let (tw, th) = tile_size;
        if tw == 0 || th == 0 {
            return Err(crate::InvalidOperationError::new_err(format!(
                "par_tiles: tile_size must be non-zero, got ({tw}, {th})"
            )));
        }
        let plane = parse_optional_plane(py, plane.as_ref())?;
        let c = resolve_tile_c(py, &slf, c.as_ref())?;
        let (threads, queue) = par_defaults(threads, queue);
        let (image, spec) = {
            let b = slf.bind(py).borrow();
            (b.image.clone(), b.spec_in(tile_size, plane, c, b.layout(layout)?))
        };
        Ok(ParTileIterator::start(image, spec.threads(threads), queue, tile_size, c))
    }

    /// Walk this level's stored tiles, decoding on several threads.
    ///
    /// It is the parallel form of `native_tiles`, with the threading and tile
    /// order of `par_tiles`.
    ///
    /// Parameters
    /// ----------
    /// threads : int, optional
    ///     The number of decode threads. The default, which 0 also asks for,
    ///     is every core, or `PETUNIA_NUM_THREADS` when it is set.
    /// queue : int, optional
    ///     The most decoded tiles held ahead of the loop. The default is twice
    ///     `threads`.
    /// plane : dict, tuple or None, optional
    ///     The `(t, z)` plane, as in `read_plane`. `None` is `t = 0, z = 0`.
    /// c : int, slice or None, optional
    ///     One channel, a range of channels, or `None` for every channel.
    /// layout : str, optional
    ///     How a tile holds its channels, as in `par_tiles`.
    ///
    /// Returns
    /// -------
    /// ParTileIterator
    ///     An iterator of `TileItem` in completion order.
    #[pyo3(signature = (*, threads = None, queue = None, plane = None, c = None, layout = None))]
    fn par_native_tiles<'py>(
        slf: Py<Self>,
        py: Python<'py>,
        threads: Option<usize>,
        queue: Option<usize>,
        plane: Option<Bound<'py, PyAny>>,
        c: Option<Bound<'py, PyAny>>,
        layout: Option<&str>,
    ) -> PyResult<ParTileIterator> {
        let plane = parse_optional_plane(py, plane.as_ref())?;
        let c = resolve_tile_c(py, &slf, c.as_ref())?;
        let (threads, queue) = par_defaults(threads, queue);
        let (image, spec, tile_size) = {
            let b = slf.bind(py).borrow();
            let i = b.info();
            let tile = (i.tile_width, i.tile_height);
            (
                b.image.clone(),
                Self::laid_out(Tiles::native().level(b.level_idx).plane(plane).c(c.0..c.1), b.layout(layout)?),
                tile,
            )
        };
        Ok(ParTileIterator::start(image, spec.threads(threads), queue, tile_size, c))
    }

    /// Walk this level at a resolved physical resolution, decoding on several
    /// threads.
    ///
    /// It is the parallel form of `tiles_at`, with the threading and tile order
    /// of `par_tiles`, and the usual way to feed tiles at a physical scale to a
    /// model. It is called on `slide.level(res.level)`.
    ///
    /// Parameters
    /// ----------
    /// res : Resolution
    ///     A target from `Scan.resolve`, resolved for this level.
    /// tile_size : tuple[int, int]
    ///     The `(width, height)` of a tile at the target resolution, both
    ///     non-zero.
    /// filter : Filter or str
    ///     The resampling kernel. It has no default, because area averaging a
    ///     label mask would invent label values.
    /// threads : int, optional
    ///     The number of decode threads. The default, which 0 also asks for,
    ///     is every core, or `PETUNIA_NUM_THREADS` when it is set.
    /// queue : int, optional
    ///     The most decoded tiles held ahead of the loop. The default is twice
    ///     `threads`.
    /// plane : dict, tuple or None, optional
    ///     The `(t, z)` plane, as in `read_plane`. `None` is `t = 0, z = 0`.
    /// c : int, slice or None, optional
    ///     One channel, a range of channels, or `None` for every channel.
    /// layout : str, optional
    ///     How a tile holds its channels, as in `par_tiles`.
    ///
    /// Returns
    /// -------
    /// ParTileIterator
    ///     An iterator of `TileItem` in completion order.
    ///
    /// Raises
    /// ------
    /// PetuniaError
    ///     When `tile_size` has a zero dimension, or `res` was resolved for
    ///     another level.
    ///
    /// Examples
    /// --------
    /// >>> res = slide.resolve(mpp=0.5)
    /// >>> tiles = slide.level(res.level).par_tiles_at(res, (256, 256), "box")
    /// >>> for batch, coords in tiles.batched(32):
    /// ...     predictions = model(batch)
    #[pyo3(signature = (res, tile_size, filter, *, threads = None, queue = None, plane = None, c = None, layout = None))]
    #[allow(clippy::too_many_arguments)]
    fn par_tiles_at<'py>(
        slf: Py<Self>,
        py: Python<'py>,
        res: &Resolution,
        tile_size: (u32, u32),
        filter: Bound<'py, PyAny>,
        threads: Option<usize>,
        queue: Option<usize>,
        plane: Option<Bound<'py, PyAny>>,
        c: Option<Bound<'py, PyAny>>,
        layout: Option<&str>,
    ) -> PyResult<ParTileIterator> {
        let f = parse_filter(&filter)?;
        let (tw, th) = tile_size;
        if tw == 0 || th == 0 {
            return Err(crate::InvalidOperationError::new_err(format!(
                "par_tiles_at: tile_size must be non-zero, got ({tw}, {th})"
            )));
        }
        let plane = parse_optional_plane(py, plane.as_ref())?;
        let c = resolve_tile_c(py, &slf, c.as_ref())?;
        let (threads, queue) = par_defaults(threads, queue);
        let (image, level_idx, level_dims, layout) = {
            let b = slf.bind(py).borrow();
            let i = b.info();
            (b.image.clone(), b.level_idx, (i.width, i.height), b.layout(layout)?)
        };
        if level_dims != res.inner.level_dimensions {
            return Err(crate::InvalidOperationError::new_err(format!(
                "resolution was resolved against level {} ({}x{}) but this level is {}x{}; \
                 call par_tiles_at on slide.level(res.level)",
                res.inner.level,
                res.inner.level_dimensions.0,
                res.inner.level_dimensions.1,
                level_dims.0,
                level_dims.1
            )));
        }
        let spec = Self::laid_out(Tiles::size(tile_size.0, tile_size.1).level(level_idx).plane(plane).c(c.0..c.1), layout)
            .extent(res.inner.dimensions.0, res.inner.dimensions.1)
            .filter(f)
            .threads(threads);
        Ok(ParTileIterator::start(image, spec, queue, tile_size, c))
    }

    fn __repr__(&self) -> String {
        let i = self.info();
        format!(
            "Level(index={}, {}x{} ds={:.3} dtype={} channels={})",
            self.level_idx,
            i.width,
            i.height,
            i.downsample,
            i.sample_type.name(),
            i.axes.c.size,
        )
    }
}

impl Level {
    /// Shared implementation for `read_plane` / `read_cyx`.
    ///
    /// Routes to `Image::read` after resolving the `c` arg (None -> all
    /// channels, int -> c..c+1, slice -> arbitrary range).
    #[allow(clippy::too_many_arguments)]
    fn read_2d<'py>(
        &self,
        py: Python<'py>,
        plane: Plane,
        c_obj: Option<&Bound<'py, PyAny>>,
        y_obj: &Bound<'py, PyAny>,
        x_obj: &Bound<'py, PyAny>,
        threads: Option<usize>,
        out: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let info = self.info().clone();
        let (c0, c1) = match c_obj {
            Some(c) => parse_bound(c, info.axes.c.size, "c")?,
            None => (0, info.axes.c.size),
        };
        let (y0, y1) = parse_bound(y_obj, info.height, "y")?;
        let (x0, x1) = parse_bound(x_obj, info.width, "x")?;
        let region = with_threads(self.region(y0..y1, x0..x1).plane(plane).c(c0..c1).interleaved(), threads);
        let (h, w) = ((y1 - y0) as usize, (x1 - x0) as usize);
        let shape = if c1 - c0 == 1 { vec![h, w] } else { vec![h, w, (c1 - c0) as usize] };
        self.read_numpy(py, region, shape, out, array_to_numpy)
    }

    /// Read `region`, which numpy sees as `shape`, into `out` or a new array,
    /// and return that array.
    ///
    /// A read without `out` hands numpy the decoded buffer through `convert`,
    /// with no copy, so a read of one stored tile is that tile's own buffer.
    /// A read with `out` decodes into the caller's memory.
    fn read_numpy<'py>(
        &self,
        py: Python<'py>,
        region: Region,
        shape: Vec<usize>,
        out: Option<Bound<'py, PyAny>>,
        convert: fn(Python<'py>, Array) -> PyResult<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let st = self.info().sample_type;
        let image = self.image.clone();
        let Some(target) = out else {
            let arr = py.detach(move || image.read(region)).map_err(to_pyerr)?;
            return convert(py, arr);
        };
        let bytes = out_bytes(py, &target, st, &shape)?;
        let mut rw = bytes.try_readwrite().map_err(|e| PyValueError::new_err(format!("out: {e}")))?;
        let buf = rw.as_slice_mut().map_err(|e| PyValueError::new_err(format!("out: {e}")))?;
        py.detach(|| image.read_into(region, buf)).map_err(to_pyerr)?;
        drop(rw);
        Ok(target)
    }
}

/// `region` capped at `threads`, when the caller set a budget.
///
/// Zero is no budget, as it is for the parallel walks and for
/// `PETUNIA_NUM_THREADS`, so the read takes the default.
fn with_threads(region: Region, threads: Option<usize>) -> Region {
    match threads {
        Some(n) if n > 0 => region.threads(n),
        _ => region,
    }
}

fn parse_bound<'py>(
    obj: &Bound<'py, PyAny>,
    max: u32,
    axis: &'static str,
) -> PyResult<(u32, u32)> {
    if obj.is_none() {
        return Ok((0, max));
    }
    if let Ok(sl) = obj.cast::<PySlice>() {
        let ind = sl.indices(max as isize)?;
        if ind.step != 1 {
            return Err(PyTypeError::new_err(format!(
                "{axis}: step != 1 not supported (got {})",
                ind.step
            )));
        }
        if ind.start < 0 || ind.stop < 0 {
            return Err(PyTypeError::new_err(format!("{axis}: negative index")));
        }
        // An inverted slice is empty, as it is for a list.
        Ok((ind.start as u32, ind.stop.max(ind.start) as u32))
    } else if let Ok(i) = obj.extract::<i64>() {
        let i = if i < 0 { i + max as i64 } else { i };
        if i < 0 || i >= max as i64 {
            return Err(crate::OutOfBoundsError::new_err(format!(
                "{axis}: index {i} out of bounds (size {max})"
            )));
        }
        Ok((i as u32, i as u32 + 1))
    } else {
        Err(PyTypeError::new_err(format!(
            "{axis}: expected slice, int, or None"
        )))
    }
}

/// Resolve one numpy basic-index (int, slice, or `None`/`:` = full) against an
/// axis of length `max`.
///
/// Returns `(start, end, is_int)`; `is_int` is `true` for a plain int index,
/// which numpy drops from the result shape.
fn parse_index<'py>(
    obj: Option<&Bound<'py, PyAny>>,
    max: u32,
    axis: &'static str,
) -> PyResult<(u32, u32, bool)> {
    let obj = match obj {
        None => return Ok((0, max, false)),
        Some(o) => o,
    };
    if obj.is_none() {
        return Err(PyTypeError::new_err(format!(
            "{axis}: np.newaxis (None) is not supported"
        )));
    }
    if let Ok(sl) = obj.cast::<PySlice>() {
        let ind = sl.indices(max as isize)?;
        if ind.step != 1 {
            return Err(PyTypeError::new_err(format!(
                "{axis}: step != 1 not supported (got {})",
                ind.step
            )));
        }
        if ind.start < 0 || ind.stop < 0 {
            return Err(PyTypeError::new_err(format!("{axis}: negative slice bound")));
        }
        Ok((ind.start as u32, ind.stop.max(ind.start) as u32, false))
    } else if let Ok(i) = obj.extract::<i64>() {
        let i = if i < 0 { i + max as i64 } else { i };
        if i < 0 || i >= max as i64 {
            return Err(crate::OutOfBoundsError::new_err(format!(
                "{axis}: index {i} out of bounds (size {max})"
            )));
        }
        Ok((i as u32, i as u32 + 1, true))
    } else {
        Err(PyTypeError::new_err(format!(
            "{axis}: expected int, slice, or `:`"
        )))
    }
}

/// Expand a `__getitem__` key into exactly `max_axes` per-axis index objects.
///
/// A single (non-tuple) key indexes axis 0; a `...` expands to full slices for
/// the unspecified axes; trailing axes are filled with full slices. Rejects
/// more indices than axes and more than one `...`.
fn normalize_key<'py>(
    key: &Bound<'py, PyAny>,
    max_axes: usize,
) -> PyResult<Vec<Option<Bound<'py, PyAny>>>> {
    let raw: Vec<Bound<'py, PyAny>> = if let Ok(tup) = key.cast::<PyTuple>() {
        tup.iter().collect()
    } else {
        vec![key.clone()]
    };
    let ellipsis: Vec<bool> = raw.iter().map(|o| o.is_instance_of::<PyEllipsis>()).collect();
    let ell_count = ellipsis.iter().filter(|e| **e).count();
    if ell_count > 1 {
        return Err(PyTypeError::new_err("only one `...` (Ellipsis) is allowed"));
    }
    let n_real = raw.len() - ell_count;
    if n_real > max_axes {
        return Err(PyTypeError::new_err(format!(
            "too many indices: image has {max_axes} axes but got {n_real}"
        )));
    }
    let mut out: Vec<Option<Bound<'py, PyAny>>> = Vec::with_capacity(max_axes);
    for (o, is_ell) in raw.iter().zip(&ellipsis) {
        if *is_ell {
            for _ in 0..(max_axes - n_real) {
                out.push(None);
            }
        } else {
            out.push(Some(o.clone()));
        }
    }
    while out.len() < max_axes {
        out.push(None);
    }
    Ok(out)
}

/// Resolve a tile iterator's `c=` argument to a half-open `(c0, c1)` channel
/// range.
///
/// `None` means the full channel set (so brightfield tiles are RGB); an int or
/// slice is parsed like every other axis via [`parse_bound`].
fn resolve_tile_c<'py>(
    py: Python<'py>,
    level: &Py<Level>,
    c: Option<&Bound<'py, PyAny>>,
) -> PyResult<(u32, u32)> {
    let n = level.bind(py).borrow().info().axes.c.size;
    match c {
        Some(obj) => parse_bound(obj, n, "c"),
        None => Ok((0, n)),
    }
}

/// Parse a `plane` argument, which is `Plane::ZERO`, a dict `{t, z}`, or a
/// 2-tuple.
fn parse_plane<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Plane> {
    if obj.is_none() {
        return Ok(Plane::ZERO);
    }
    if let Ok(d) = obj.cast::<pyo3::types::PyDict>() {
        let mut p = Plane::ZERO;
        if let Some(v) = d.get_item("t")? {
            p.t = v.extract::<u32>()?;
        }
        if let Some(v) = d.get_item("z")? {
            p.z = v.extract::<u32>()?;
        }
        return Ok(p);
    }
    if let Ok(tup) = obj.cast::<PyTuple>()
        && tup.len() == 2 {
            let t: u32 = tup.get_item(0)?.extract()?;
            let z: u32 = tup.get_item(1)?.extract()?;
            return Ok(Plane { t, z });
        }
    Err(PyTypeError::new_err(
        "plane= must be a dict {'t', 'z'} or a 2-tuple (t, z)",
    ))
}

/// Parse `plane=` keyword on tile iterators.
///
/// Accepts `None`, a dict, or a 2-tuple.
fn parse_optional_plane<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
) -> PyResult<Plane> {
    let _ = py;
    match obj {
        None => Ok(Plane::ZERO),
        Some(o) if o.is_none() => Ok(Plane::ZERO),
        Some(o) => parse_plane(o),
    }
}

/// A walk over a level's tiles, yielding one `TileItem` per step.
///
/// `Level.tiles`, `Level.native_tiles`, `Level.tiles_scaled` and
/// `Level.tiles_at` return it. Each step decodes one tile with the interpreter
/// lock released.
#[pyclass(module = "petunia")]
pub struct TileIterator {
    inner: petunia_core::TileIter,
    plane: Plane,
    c: (u32, u32),
    /// The grid this walk covers, in its own pixels, which is the destination
    /// for a rescaled walk and the level otherwise.
    dims: (u32, u32),
}

#[pymethods]
impl TileIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// The tiles the walk has still to yield, which `list` and progress bars
    /// read.
    fn __length_hint__(&self) -> usize {
        self.inner.len()
    }

    /// The `(cols, rows)` of the grid this walk covers.
    #[getter]
    fn tile_grid(&self) -> (u32, u32) {
        self.inner.tile_grid()
    }

    /// The `(width, height)` of the grid this walk covers, in its own pixels.
    ///
    /// A resampled walk covers the destination size, and any other walk covers
    /// the level.
    #[getter]
    fn dimensions(&self) -> (u32, u32) {
        self.dims
    }

    fn __next__<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Option<TileItem>> {
        let (plane, c) = (slf.plane, slf.c);
        // The decode happens with the GIL released; only the numpy handoff
        // needs it back. Borrow the iterator field rather than the `PyRefMut`,
        // which is not `Send`.
        let inner = &mut slf.inner;
        let next = py.detach(move || inner.next());
        let Some(tile) = next else { return Ok(None) };
        let tile = tile.map_err(to_pyerr)?;
        let (col, row, x, y, width, height) =
            (tile.col, tile.row, tile.x, tile.y, tile.width, tile.height);
        let slide = (tile.slide_x, tile.slide_y);
        let image = crate::convert::array_to_numpy_as_held(py, tile.pixels)?.unbind();
        Ok(Some(TileItem::construct(col, row, x, y, width, height, slide, plane, c, image)))
    }
}

/// Resolve `threads` / `queue` defaults for the parallel iterators.
///
/// `threads` defaults to every core (or `PETUNIA_NUM_THREADS`) and `queue`
/// to `2 * threads`, which is double buffering, enough that a full queue never
/// starves the workers.
fn par_defaults(threads: Option<usize>, queue: Option<usize>) -> (usize, usize) {
    let threads = threads
        .filter(|&t| t > 0)
        .unwrap_or_else(petunia_core::concurrency::inner_parallelism);
    let queue = queue.filter(|&p| p > 0).unwrap_or(threads * 2);
    (threads, queue)
}
