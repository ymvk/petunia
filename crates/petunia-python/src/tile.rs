// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The shared `TileItem` type, which is the per-tile payload every tile
//! iterator yields.
//!
//! Every iterator in [`crate::level`] and [`crate::parallel`] builds values of
//! this struct, so the serial and parallel walks and the native, synthetic and
//! rescaled grids all yield one vocabulary.

use petunia_core::Plane;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

/// One decoded tile and its position.
///
/// `col` and `row` index the tile grid, and `x` and `y` place the tile's
/// top-left corner in the grid the walk covers. That grid is the resampled one
/// for `Level.tiles_scaled` and `Level.tiles_at`, and the level otherwise.
/// `width` and `height` give the valid region. On a walk of stored tiles the
/// array can be larger, because an edge tile keeps the codec's padding, and on
/// any other walk the array is exactly `height` by `width`.
///
/// `plane` and `c` repeat the plane and channels the walk read. They are the
/// same for every tile of one walk, and they identify tiles when several walks
/// are merged into one stream.
#[pyclass(module = "petunia", frozen)]
pub struct TileItem {
    /// The tile's column in the grid.
    #[pyo3(get)]
    pub col: u32,
    /// The tile's row in the grid.
    #[pyo3(get)]
    pub row: u32,
    /// The x position of the tile's left edge, in pixels of the walked grid.
    #[pyo3(get)]
    pub x: u32,
    /// The y position of the tile's top edge, in pixels of the walked grid.
    #[pyo3(get)]
    pub y: u32,
    /// The width of the tile's valid region, in pixels.
    #[pyo3(get)]
    pub width: u32,
    /// The height of the tile's valid region, in pixels.
    #[pyo3(get)]
    pub height: u32,
    /// The x position of the tile's left edge on the slide, in level-0
    /// pixels, which is where to place the tile whatever grid was walked.
    #[pyo3(get)]
    pub slide_x: u32,
    /// The y position of the tile's top edge on the slide, in level-0 pixels.
    #[pyo3(get)]
    pub slide_y: u32,
    t: u32,
    z: u32,
    c0: u32,
    c1: u32,
    image: Py<PyAny>,
}

impl TileItem {
    /// Build a `TileItem` from an already-materialised numpy image.
    ///
    /// `image` must be a `Py<PyAny>` produced by `convert::image_to_numpy`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn construct(
        col: u32,
        row: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        slide: (u32, u32),
        plane: Plane,
        c: (u32, u32),
        image: Py<PyAny>,
    ) -> Self {
        TileItem {
            col,
            row,
            x,
            y,
            width,
            height,
            slide_x: slide.0,
            slide_y: slide.1,
            t: plane.t,
            z: plane.z,
            c0: c.0,
            c1: c.1,
            image,
        }
    }
}

#[pymethods]
impl TileItem {
    /// The decoded pixels, shaped `(H, W)` for one channel and `(H, W, C)`
    /// otherwise, or `(C, H, W)` from a planar `par_tiles` walk.
    #[getter]
    fn image<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.image.bind(py).clone()
    }

    /// The `(t, z)` plane the tile was read at, as a dict with keys `t` and
    /// `z`.
    #[getter]
    fn plane<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("t", self.t)?;
        d.set_item("z", self.z)?;
        Ok(d)
    }

    /// The half-open channel range `(c0, c1)` the tile holds, such as `(0, 3)`
    /// for RGB.
    #[getter]
    fn c(&self) -> (u32, u32) {
        (self.c0, self.c1)
    }

    /// The tile's position, size and pixels as one tuple.
    ///
    /// Returns
    /// -------
    /// tuple
    ///     `(x, y, width, height, image)`.
    fn as_tuple<'py>(slf: PyRef<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let items: Vec<Bound<'py, PyAny>> = vec![
            slf.x.into_pyobject(py)?.into_any(),
            slf.y.into_pyobject(py)?.into_any(),
            slf.width.into_pyobject(py)?.into_any(),
            slf.height.into_pyobject(py)?.into_any(),
            slf.image.bind(py).clone(),
        ];
        Ok(PyTuple::new(py, items)?.into_any())
    }

    fn __repr__(&self) -> String {
        format!(
            "TileItem(col={}, row={}, x={}, y={}, w={}, h={})",
            self.col, self.row, self.x, self.y, self.width, self.height
        )
    }
}
