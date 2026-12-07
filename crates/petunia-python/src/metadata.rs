// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The `Metadata` pyclass, holding format-independent slide metadata.
//!
//! Behaves like a read-only `dict[str, str]` (`meta["petunia.vendor"]`,
//! `"petunia.mpp_x" in meta`, iteration over keys, `.get` / `.keys` /
//! `.items`) *and* exposes typed accessors for the well-known `petunia.*`
//! fields. The typed accessors return `None` when the slide doesn't carry the
//! field, and never a `0.0` a caller could mistake for a measurement.
//!
//! `is_asserted` recovers whether a value was supplied by a caller (via
//! `Scan.with_mpp` / `with_objective_power` / `with_property`) rather than read
//! from the file, which is the one bit that separates "a human typed this"
//! from "the scanner recorded this".

use petunia_core::Metadata as CoreMeta;
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// A slide's metadata, read like a dict of strings with typed accessors.
///
/// Keys under `petunia.` are the same across formats, such as `petunia.mpp_x`
/// and `petunia.vendor`, and the other keys are the format's own, under a
/// vendor prefix such as `aperio.`. `meta[key]`, `key in meta`, `len(meta)`
/// and iteration over the keys behave as for a read-only dict.
///
/// The typed properties return `None` when the slide does not carry the field,
/// never a placeholder such as `0.0`. `is_asserted` tells a value supplied with
/// `Scan.with_mpp`, `Scan.with_objective_power` or `Scan.with_property` from
/// one read from the file.
#[pyclass(module = "petunia", frozen)]
pub struct Metadata {
    pub(crate) inner: CoreMeta,
}

impl Metadata {
    pub(crate) fn new(inner: CoreMeta) -> Self {
        Metadata { inner }
    }
}

#[pymethods]
impl Metadata {
    fn __getitem__(&self, key: &str) -> PyResult<String> {
        self.inner
            .get(key)
            .map(str::to_string)
            .ok_or_else(|| PyKeyError::new_err(key.to_string()))
    }

    fn __contains__(&self, key: &str) -> bool {
        self.inner.contains(key)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Iterate keys (like a dict).
    fn __iter__(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let keys: Vec<String> = slf.inner.iter().map(|(k, _)| k.to_string()).collect();
        let list = PyList::new(py, keys)?;
        Ok(list.try_iter()?.into_any().unbind())
    }

    /// The value of `key`, or `default` when the key is absent.
    ///
    /// Parameters
    /// ----------
    /// key : str
    ///     The metadata key.
    /// default : str or None, optional
    ///     The value returned for an absent key.
    ///
    /// Returns
    /// -------
    /// str or None
    ///     The value, or `default`.
    #[pyo3(signature = (key, default = None))]
    fn get(&self, key: &str, default: Option<String>) -> Option<String> {
        self.inner.get(key).map(str::to_string).or(default)
    }

    /// Every key.
    ///
    /// Returns
    /// -------
    /// list[str]
    ///     The keys, in the order iteration gives them.
    fn keys(&self) -> Vec<String> {
        self.inner.iter().map(|(k, _)| k.to_string()).collect()
    }

    /// Every value.
    ///
    /// Returns
    /// -------
    /// list[str]
    ///     The values, in the order of `keys`.
    fn values(&self) -> Vec<String> {
        self.inner.iter().map(|(_, v)| v.to_string()).collect()
    }

    /// Every key and value.
    ///
    /// Returns
    /// -------
    /// list[tuple[str, str]]
    ///     The `(key, value)` pairs, in the order of `keys`.
    fn items(&self) -> Vec<(String, String)> {
        self.inner
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    /// A copy of the metadata as a plain `dict`.
    ///
    /// Returns
    /// -------
    /// dict[str, str]
    ///     A new dict, which can be changed without affecting the slide.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in self.inner.iter() {
            d.set_item(k, v)?;
        }
        Ok(d)
    }

    // ---- typed well-known accessors (None when absent) ----

    /// Microns per pixel along x at level 0, from `petunia.mpp_x`.
    #[getter]
    fn mpp_x(&self) -> Option<f64> {
        self.inner.mpp_x()
    }
    /// Microns per pixel along y at level 0, from `petunia.mpp_y`.
    #[getter]
    fn mpp_y(&self) -> Option<f64> {
        self.inner.mpp_y()
    }
    /// The focal-plane spacing in microns, from `petunia.mpp_z`.
    ///
    /// It is a stage step rather than a pixel pitch, and `None` for a
    /// single-plane slide.
    #[getter]
    fn mpp_z(&self) -> Option<f64> {
        self.inner.mpp_z()
    }
    /// The in-plane pixel size in microns, the mean of `mpp_x` and `mpp_y`.
    ///
    /// When only one of the two is present, it is that one.
    #[getter]
    fn mpp(&self) -> Option<f64> {
        self.inner.mpp()
    }
    /// The objective magnification of level 0, from `petunia.objective_power`.
    #[getter]
    fn objective_power(&self) -> Option<f64> {
        self.inner.objective_power()
    }
    /// The scanner vendor, from `petunia.vendor`.
    #[getter]
    fn vendor(&self) -> Option<String> {
        self.inner.vendor().map(str::to_string)
    }
    /// The vendor of the slide this file was converted from, from
    /// `petunia.source_vendor`.
    ///
    /// An OME-Zarr converted from an SVS slide gives `"aperio"`.
    #[getter]
    fn source_vendor(&self) -> Option<String> {
        self.inner.source_vendor().map(str::to_string)
    }
    /// The slide's free-text description, from `petunia.comment`.
    #[getter]
    fn comment(&self) -> Option<String> {
        self.inner.comment().map(str::to_string)
    }

    /// Whether the value of `key` was supplied by a caller rather than read
    /// from the file.
    ///
    /// It separates what the scanner recorded from what someone supplied.
    ///
    /// Parameters
    /// ----------
    /// key : str
    ///     The metadata key.
    ///
    /// Returns
    /// -------
    /// bool
    ///     `True` for a value supplied with `Scan.with_mpp`,
    ///     `Scan.with_objective_power` or `Scan.with_property`.
    fn is_asserted(&self, key: &str) -> bool {
        self.inner.is_asserted(key)
    }

    /// The keys whose values were supplied by a caller.
    ///
    /// Returns
    /// -------
    /// list[str]
    ///     The asserted keys.
    fn asserted_keys(&self) -> Vec<String> {
        self.inner.asserted_keys().map(str::to_string).collect()
    }

    fn __repr__(&self) -> String {
        let vendor = self.inner.vendor().unwrap_or("?");
        format!("Metadata(vendor={vendor:?}, {} keys)", self.inner.len())
    }
}
