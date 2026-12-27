// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The annotations of a slide, `Scan.annotations`.
//!
//! A group's points stay in one column as they are in Rust, and reach numpy as
//! one array and the offsets that cut it, so a group of a million outlines is
//! two arrays rather than a million objects.

use std::sync::Arc;

use numpy::{Element, IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyUntypedArray};
use petunia_core::annotation::{Coordinates, Detail};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyTuple};

/// Annotations drawn together, such as a layer of a drawing program or the
/// output of one model.
///
/// `len(group)` counts its annotations, `group[i]` is one of them as an
/// `Annotation`, and `for annotation in group` goes through them. A group of
/// many is read faster as arrays. Annotation `i` is of the shape `shapes[i]`
/// and has the points `points[offsets[i]:offsets[i + 1]]`.
///
/// Points are level 0 pixels as `(x, y)`, from the top left corner of the
/// image's first pixel. `Scan.annotations` returns the groups.
#[pyclass(module = "petunia", frozen)]
pub struct AnnotationGroup {
    inner: Arc<petunia_core::AnnotationGroup>,
    points: PyOnceLock<Py<PyUntypedArray>>,
    offsets: PyOnceLock<Py<PyArray1<u64>>>,
}

impl AnnotationGroup {
    pub(crate) fn new(inner: petunia_core::AnnotationGroup) -> Self {
        AnnotationGroup { inner: Arc::new(inner), points: PyOnceLock::new(), offsets: PyOnceLock::new() }
    }
}

/// `points` as an `(n, 2)` array that is not to be written to, since every
/// caller is given the same one.
fn array_of<'py, T: Element + Copy>(py: Python<'py>, points: &[[T; 2]]) -> PyResult<Bound<'py, PyArray2<T>>> {
    let array = PyArray1::from_slice(py, points.as_flattened()).reshape([points.len(), 2])?;
    array.call_method1("setflags", (false,))?;
    Ok(array)
}

fn color_of<'py>(py: Python<'py>, color: Option<[u8; 4]>) -> PyResult<Option<Bound<'py, PyTuple>>> {
    color.map(|c| PyTuple::new(py, c.map(u32::from))).transpose()
}

#[pymethods]
impl AnnotationGroup {
    /// The group's name, such as its layer's, or `None`.
    #[getter]
    fn name(&self) -> Option<&str> {
        self.inner.name.as_deref()
    }

    /// The index into `Scan.images` of the image it is drawn over.
    ///
    /// `None` where the file does not say which that is, and the points are
    /// then as stored.
    #[getter]
    fn image(&self) -> Option<usize> {
        self.inner.image
    }

    /// The colour it is drawn in, as `(r, g, b, a)` from 0 to 255, or `None`.
    #[getter]
    fn color<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        color_of(py, self.inner.color)
    }

    /// What else the file states of the group, as a dict of strings.
    #[getter]
    fn properties<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (key, value) in &self.inner.properties {
            d.set_item(key, value)?;
        }
        Ok(d)
    }

    /// The shape of each annotation, as a list of `"point"`, `"polyline"`,
    /// `"polygon"`, `"rectangle"` or `"ellipse"`.
    #[getter]
    fn shapes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.inner.shapes().iter().map(|shape| pyo3::types::PyString::intern(py, shape.name())))
    }

    /// The points of every annotation, one after another, as a read-only array
    /// of shape `(n, 2)`.
    ///
    /// It is `float32` or `float64`, as the file stores them.
    #[getter]
    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyUntypedArray>> {
        let array = self.points.get_or_try_init(py, || {
            PyResult::Ok(match self.inner.coordinates() {
                Coordinates::F32(points) => array_of(py, points)?.as_untyped().clone().unbind(),
                Coordinates::F64(points) => array_of(py, points)?.as_untyped().clone().unbind(),
            })
        })?;
        Ok(array.bind(py).clone())
    }

    /// Where each annotation's points start in `points`, and then where those
    /// of the last end, as a read-only `uint64` array one longer than the group.
    #[getter]
    fn offsets<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u64>>> {
        let array = self.offsets.get_or_try_init(py, || {
            let array = PyArray1::from_slice(py, self.inner.offsets());
            array.call_method1("setflags", (false,))?;
            PyResult::Ok(array.unbind())
        })?;
        Ok(array.bind(py).clone())
    }

    /// Numbers measured of the annotations, such as their area.
    ///
    /// Each is a dict with the keys `name`, `unit`, which may be `None`, and
    /// `values`, a `float32` array with one value for each annotation and `nan`
    /// where the file has none.
    #[getter]
    fn measurements<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let all = self.inner.measurements.iter().map(|measured| {
            let d = PyDict::new(py);
            d.set_item("name", &measured.name)?;
            d.set_item("unit", &measured.unit)?;
            d.set_item("values", measured.values.clone().into_pyarray(py))?;
            Ok(d)
        });
        PyList::new(py, all.collect::<PyResult<Vec<_>>>()?)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// One annotation, counting from the last for a negative index.
    fn __getitem__(&self, idx: isize) -> PyResult<Annotation> {
        let n = self.inner.len();
        let at = if idx < 0 { idx.checked_add_unsigned(n) } else { Some(idx) };
        match at.and_then(|at| usize::try_from(at).ok()).filter(|&at| at < n) {
            Some(index) => Ok(Annotation { group: Arc::clone(&self.inner), index }),
            None => Err(pyo3::exceptions::PyIndexError::new_err(format!("annotation index {idx} out of range ({n} annotations)"))),
        }
    }

    fn __repr__(&self) -> String {
        let name = self.inner.name.as_ref().map_or("None".to_owned(), |name| format!("{name:?}"));
        format!("AnnotationGroup(name={name}, {} annotations)", self.inner.len())
    }
}

/// One annotation of an `AnnotationGroup`.
#[pyclass(module = "petunia", frozen)]
pub struct Annotation {
    group: Arc<petunia_core::AnnotationGroup>,
    index: usize,
}

impl Annotation {
    fn inner(&self) -> PyResult<petunia_core::Annotation<'_>> {
        self.group.get(self.index).ok_or_else(|| crate::OutOfBoundsError::new_err(format!("no annotation {}", self.index)))
    }

    fn detail(&self) -> Option<&Detail> {
        self.group.get(self.index)?.detail()
    }
}

#[pymethods]
impl Annotation {
    /// What it is, which says how to read `points`.
    ///
    /// `"point"` is one point and `"polyline"` an open line. `"polygon"` is the
    /// area inside its points, of which the last joins the first without
    /// repeating it. `"rectangle"` has its four corners, in order around it.
    /// `"ellipse"` has the ends of one diameter and then those of the other.
    #[getter]
    fn shape(&self) -> PyResult<&'static str> {
        Ok(self.inner()?.shape().name())
    }

    /// Its points as a new `(n, 2)` array of level 0 pixels, `x` then `y`.
    #[getter]
    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let points: Vec<f64> = self.inner()?.points().flatten().collect();
        let count = points.len() / 2;
        points.into_pyarray(py).reshape([count, 2])
    }

    /// The least box around it as `(x0, y0, x1, y1)`, or `None` without points.
    #[getter]
    fn bounds(&self) -> PyResult<Option<(f64, f64, f64, f64)>> {
        Ok(self.inner()?.bounds().map(|[x0, y0, x1, y1]| (x0, y0, x1, y1)))
    }

    /// The identifier the file gives it, which several may share, or `None`.
    #[getter]
    fn id(&self) -> Option<&str> {
        self.detail()?.id.as_deref()
    }

    /// Its label, or `None`.
    #[getter]
    fn label(&self) -> Option<&str> {
        self.detail()?.label.as_deref()
    }

    /// The colour it is drawn in, its own or its group's, as `(r, g, b, a)`
    /// from 0 to 255, or `None`.
    #[getter]
    fn color<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        color_of(py, self.inner()?.color())
    }

    /// The timepoint it is drawn on, or `None` for all of them.
    #[getter]
    fn t(&self) -> Option<u32> {
        self.detail()?.t
    }

    /// The focal plane it is drawn on, or `None` for all of them.
    #[getter]
    fn z(&self) -> Option<u32> {
        self.detail()?.z
    }

    /// The channel it is drawn on, or `None` for all of them.
    #[getter]
    fn c(&self) -> Option<u32> {
        self.detail()?.c
    }

    /// Whether it is a hole, an area left out of the others of its group.
    #[getter]
    fn excluded(&self) -> bool {
        self.detail().is_some_and(|d| d.excluded)
    }

    fn __repr__(&self) -> PyResult<String> {
        let inner = self.inner()?;
        let label = inner.label().map_or("None".to_owned(), |label| format!("{label:?}"));
        Ok(format!("Annotation({}, label={label}, {} points)", inner.shape().name(), inner.points().len()))
    }
}
