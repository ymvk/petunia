// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! `Resolution`, a physical target resolved to a pyramid level plus a residual
//! rescale. Produced by `Scan.resolve(...)`; consumed by `Level.tiles_at(...)`
//! and `Level.par_tiles_at(...)`.
//!
//! `mpp` / `magnification` are `None` when the slide didn't carry the metadata
//! the target was resolved from (a downsample target needs none), so a caller
//! can always tell an achieved physical scale from an absent one.

use pyo3::prelude::*;

/// A physical target resolved to a pyramid level and a residual rescale.
///
/// `Scan.resolve` returns it, and `Level.tiles_at`, `Level.par_tiles_at` and
/// `Level.read_region_at` read at it on `slide.level(res.level)`. The target
/// is a pixel size, a magnification or a downsample factor. `mpp` and
/// `magnification` are `None` when the slide lacks the metadata to compute
/// them, so an achieved physical scale is never confused with an absent one.
#[pyclass(module = "petunia", frozen)]
pub struct Resolution {
    pub(crate) inner: petunia_core::Resolution,
}

#[pymethods]
impl Resolution {
    /// The pyramid level to read.
    #[getter]
    fn level(&self) -> usize {
        self.inner.level
    }
    /// The `(width, height)` of that level.
    #[getter]
    fn level_dimensions(&self) -> (u32, u32) {
        self.inner.level_dimensions
    }
    /// That level's downsample relative to level 0.
    #[getter]
    fn level_downsample(&self) -> f64 {
        self.inner.level_downsample
    }
    /// The `(width, height)` of the whole image at the target, which is the
    /// grid the tile walks cover.
    #[getter]
    fn dimensions(&self) -> (u32, u32) {
        self.inner.dimensions
    }
    /// Source pixels per target pixel at `level`, as `(x, y)`.
    ///
    /// Each is at least 1 unless the target upsamples, and `(1.0, 1.0)` means
    /// the level already sits at the target.
    #[getter]
    fn scale(&self) -> (f64, f64) {
        self.inner.scale
    }
    /// The achieved downsample from level 0, as `(x, y)`.
    #[getter]
    fn downsample(&self) -> (f64, f64) {
        self.inner.downsample
    }
    /// The achieved microns per pixel as `(x, y)`, or `None` when the slide
    /// records no pixel size.
    #[getter]
    fn mpp(&self) -> Option<(f64, f64)> {
        self.inner.mpp
    }
    /// The achieved magnification, or `None` when the slide records no
    /// objective power.
    #[getter]
    fn magnification(&self) -> Option<f64> {
        self.inner.magnification
    }
    /// Whether `level` already sits at the target, so no resampling is needed.
    #[getter]
    fn is_exact(&self) -> bool {
        self.inner.is_exact()
    }
    /// Whether reaching the target invents pixels, which `Scan.resolve` allows
    /// only with `allow_upsample`.
    #[getter]
    fn is_upsample(&self) -> bool {
        self.inner.is_upsample()
    }

    /// Map a point at the target resolution to level-0 pixels.
    ///
    /// It places tile positions and model outputs on the slide.
    ///
    /// Parameters
    /// ----------
    /// x : float
    ///     The x coordinate at the target resolution.
    /// y : float
    ///     The y coordinate at the target resolution.
    ///
    /// Returns
    /// -------
    /// tuple[float, float]
    ///     The point in level-0 pixels.
    fn to_base(&self, x: f64, y: f64) -> (f64, f64) {
        self.inner.to_base(x, y)
    }

    /// Map a point in level-0 pixels to the target resolution.
    ///
    /// Parameters
    /// ----------
    /// x : float
    ///     The x coordinate in level-0 pixels.
    /// y : float
    ///     The y coordinate in level-0 pixels.
    ///
    /// Returns
    /// -------
    /// tuple[float, float]
    ///     The point at the target resolution.
    // `from_base` mirrors the Rust `Resolution::from_base` API name; it reads
    // `self`, it doesn't construct one.
    #[allow(clippy::wrong_self_convention)]
    fn from_base(&self, x: f64, y: f64) -> (f64, f64) {
        self.inner.from_base(x, y)
    }

    fn __repr__(&self) -> String {
        let r = &self.inner;
        let mpp = match r.mpp {
            Some((x, y)) => format!("{x:.4}x{y:.4}"),
            None => "none".to_string(),
        };
        format!(
            "Resolution(level={}, dimensions={}x{}, scale={:.3}x{:.3}, mpp={mpp})",
            r.level, r.dimensions.0, r.dimensions.1, r.scale.0, r.scale.1
        )
    }
}
