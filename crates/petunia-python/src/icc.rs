// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Opt-in ICC -> sRGB colour management for the Python bindings.
//!
//! petunia returns raw decoded device RGB. `Scan.icc_profile()` exposes a
//! slide's embedded profile bytes; `Scan.srgb_transform()` builds an
//! [`SrgbTransform`] from it once, which converts decoded tiles to sRGB in
//! place, matching what colour-managed viewers display without a separate
//! colour-management pass.

use numpy::{PyReadwriteArray3, PyUntypedArrayMethods};
use pyo3::prelude::*;

/// A colour transform from a slide's device RGB to sRGB.
///
/// Pixels come back as device RGB. A transform is built once from an ICC
/// profile and applied in place to each decoded array.
///
/// Examples
/// --------
/// >>> transform = slide.srgb_transform()
/// >>> tile = slide.level(0)[0:512, 0:512]
/// >>> if transform is not None:
/// ...     transform.apply(tile)
#[pyclass(module = "petunia", frozen)]
pub struct SrgbTransform {
    pub(crate) inner: petunia_core::SrgbTransform,
}

#[pymethods]
impl SrgbTransform {
    /// Build a transform from raw ICC profile bytes.
    ///
    /// It serves pixels whose source carries no profile, such as an OME-Zarr
    /// converted from a slide, by taking the profile from elsewhere, typically
    /// the original slide's `Scan.icc_profile`.
    ///
    /// Parameters
    /// ----------
    /// profile : bytes
    ///     An ICC profile.
    ///
    /// Returns
    /// -------
    /// SrgbTransform or None
    ///     The transform, or `None` when the bytes are not a usable profile.
    #[staticmethod]
    fn from_icc(profile: &[u8]) -> Option<SrgbTransform> {
        petunia_core::SrgbTransform::from_icc(profile).map(|inner| SrgbTransform { inner })
    }

    /// Convert an RGB or RGBA array from device RGB to sRGB, in place.
    ///
    /// The array's own buffer is transformed, with no copy.
    ///
    /// Parameters
    /// ----------
    /// array : numpy.ndarray
    ///     A writable, C-contiguous `uint8` array shaped `(H, W, 3)` or
    ///     `(H, W, 4)`, the layout indexing and `Level.read_rgb` return for
    ///     brightfield.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     When the array is not a writable three-dimensional `uint8` array.
    /// PetuniaError
    ///     When the array is not C-contiguous or has another channel count.
    ///
    /// Notes
    /// -----
    /// The transform runs with the GIL released. As with numpy's own `out=`,
    /// no other thread may read or write the array until the call returns.
    fn apply(&self, py: Python<'_>, mut array: PyReadwriteArray3<'_, u8>) -> PyResult<()> {
        let across = array.shape().get(2).copied().unwrap_or(0);
        // More channels than the number holds are not three or four either.
        let channels = u32::try_from(across).unwrap_or(u32::MAX);
        // `as_slice_mut` also takes an array in Fortran order.
        let in_order = array.is_c_contiguous();
        let data = array.as_slice_mut().ok().filter(|_| in_order).ok_or_else(|| {
            crate::PetuniaError::new_err(
                "srgb apply expects a C-contiguous array (use numpy.ascontiguousarray)",
            )
        })?;
        let inner = &self.inner;
        if !py.detach(|| inner.apply_rgb8(data, channels)) {
            return Err(crate::PetuniaError::new_err(format!(
                "srgb apply expects a (H, W, 3) or (H, W, 4) uint8 array, got channel dim {across}"
            )));
        }
        Ok(())
    }
}
