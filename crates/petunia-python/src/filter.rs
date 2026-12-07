// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! `Filter`, the resampling kernel, exposed to Python.
//!
//! It is required everywhere it appears and never inferred. No metadata
//! distinguishes a fluorescence stack from a categorical label mask, since both
//! are multichannel integers, and area-averaging a label mask invents class IDs
//! that were never in the data. A binding that defaults the filter is a binding
//! that silently corrupts masks, so the caller always picks.
//!
//! Every method that resamples accepts either the `petunia.Filter` enum or a
//! string alias (`"nearest" "box" "bilinear" "bicubic" "lanczos3"`).

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

/// A resampling kernel.
///
/// Every method that resamples takes a `Filter` or its name as a string, and
/// none has a default. No metadata tells a label mask from an intensity image,
/// and averaging a mask invents labels, so the caller always chooses. Names are
/// case-insensitive. The kernel's support widens with the downscale factor,
/// and each output pixel's weights sum to one.
///
/// Attributes
/// ----------
/// Nearest
///     The nearest source sample. It invents no values, which makes it the
///     kernel for label masks, and it aliases on continuous images. Also
///     spelled `"nearest"`.
/// Box
///     The area average, which is alias-free and suits brightfield RGB. Also
///     spelled `"box"` or `"area"`.
/// Bilinear
///     A triangle kernel, cheap and free of ringing. Also spelled
///     `"bilinear"`, `"linear"` or `"triangle"`.
/// Bicubic
///     The Catmull-Rom cubic, sharper than bilinear, with its small overshoot
///     clamped. Also spelled `"bicubic"` or `"cubic"`.
/// Lanczos3
///     A three-lobe windowed sinc, the sharpest and the slowest. Also spelled
///     `"lanczos3"` or `"lanczos"`.
#[pyclass(module = "petunia", eq, eq_int, from_py_object)]
#[derive(Clone, PartialEq)]
pub enum Filter {
    /// Nearest source sample, which invents no new values and is the only
    /// correct choice for categorical data such as a label mask.
    ///
    /// Aliases on continuous data.
    Nearest,
    /// Box / area average.
    ///
    /// Alias-free, the sane default for brightfield RGB.
    Box,
    /// Triangle kernel. Cheap, no ringing.
    Bilinear,
    /// Catmull-Rom cubic. Sharper; small overshoot clamped.
    Bicubic,
    /// Windowed sinc. Sharpest and most expensive.
    Lanczos3,
}

impl Filter {
    pub fn to_core(&self) -> petunia_core::Filter {
        match self {
            Filter::Nearest => petunia_core::Filter::Nearest,
            Filter::Box => petunia_core::Filter::Box,
            Filter::Bilinear => petunia_core::Filter::Bilinear,
            Filter::Bicubic => petunia_core::Filter::Bicubic,
            Filter::Lanczos3 => petunia_core::Filter::Lanczos3,
        }
    }
}

/// Resolve a `filter=` argument to a core [`petunia_core::Filter`].
///
/// Accepts the `petunia.Filter` enum or a case-insensitive string alias.
///
/// There is no default, and an omitted or `None` filter is an error.
pub fn parse_filter(obj: &Bound<'_, PyAny>) -> PyResult<petunia_core::Filter> {
    if let Ok(f) = obj.extract::<Filter>() {
        return Ok(f.to_core());
    }
    if let Ok(s) = obj.extract::<String>() {
        return match s.to_ascii_lowercase().as_str() {
            "nearest" => Ok(petunia_core::Filter::Nearest),
            "box" | "area" => Ok(petunia_core::Filter::Box),
            "bilinear" | "linear" | "triangle" => Ok(petunia_core::Filter::Bilinear),
            "bicubic" | "cubic" => Ok(petunia_core::Filter::Bicubic),
            "lanczos3" | "lanczos" => Ok(petunia_core::Filter::Lanczos3),
            other => Err(crate::PetuniaError::new_err(format!(
                "unknown filter {other:?}; expected one of \
                 nearest / box / bilinear / bicubic / lanczos3 (or a petunia.Filter)"
            ))),
        };
    }
    Err(PyTypeError::new_err(
        "filter must be a petunia.Filter or a string \
         (nearest / box / bilinear / bicubic / lanczos3) - it is required, never inferred",
    ))
}
