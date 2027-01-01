// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Resolving a physical target to a pyramid level and a residual scale.
//!
//! This is metadata arithmetic and decodes nothing. A caller either invokes
//! [`crate::Image::resolve`] to pick the level and rescales by
//! [`Resolution::scale`], or names the [`Target`] on a [`crate::Tiles`] grid
//! and lets the walk resample.
//!
//! Microns per pixel is the primitive here and magnification is not. "40x" is a
//! label rather than a unit, since real 40x scanners land between roughly 0.23
//! and 0.275 um/px, so no magnification-to-mpp table is assumed anywhere.
//! [`Target::Magnification`] resolves against the slide's own
//! `petunia.objective_power` as `downsample = objective_power / requested`, and
//! fails cleanly when the file carries none, as OME-TIFF, OME-Zarr and DICOM
//! usually do.

use crate::error::Error;
use crate::metadata::Metadata;
use crate::Result;

/// A requested output resolution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Target {
    /// Microns per pixel, the same on both axes.
    ///
    /// Needs `petunia.mpp_x` and `petunia.mpp_y`.
    Mpp(f64),
    /// Microns per pixel per axis, as `(x, y)`.
    ///
    /// Needs `petunia.mpp_x` and `petunia.mpp_y`.
    MppXy(f64, f64),
    /// Objective magnification, such as `20.0` for 20x.
    ///
    /// Needs `petunia.objective_power` and is resolved relative to it.
    Magnification(f64),
    /// Downsample factor relative to level 0. Needs no metadata, so it is the
    /// one target that works on every format.
    Downsample(f64),
}

/// The level to read and the residual rescale needed to hit a [`Target`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Resolution {
    /// Pyramid level to decode from.
    pub level: usize,
    /// `(width, height)` of that level.
    pub level_dimensions: (u32, u32),
    /// That level's own downsample relative to level 0.
    pub level_downsample: f64,

    /// `(width, height)` of the whole image at the target resolution.
    ///
    /// This is the grid the tile iterators walk.
    pub dimensions: (u32, u32),
    /// Source pixels per destination pixel at `level`, per axis.
    ///
    /// `1.0` needs no resampling and above `1.0` is a downscale; below `1.0` is
    /// an upscale, reachable only through [`crate::Image::resolve_with`] with
    /// `allow_upsample`.
    pub scale: (f64, f64),
    /// Achieved downsample from level 0, per axis.
    ///
    /// Differs from the request by at most half a pixel, because `dimensions`
    /// must be integral.
    pub downsample: (f64, f64),

    /// Achieved microns per pixel, when the slide carried an mpp at all.
    pub mpp: Option<(f64, f64)>,
    /// Achieved magnification, when the slide carried an objective power.
    pub magnification: Option<f64>,
}

impl Resolution {
    /// True when the chosen level already sits at the target and the tile
    /// iterators can skip resampling entirely.
    pub fn is_exact(&self) -> bool {
        (self.scale.0 - 1.0).abs() < 1e-9 && (self.scale.1 - 1.0).abs() < 1e-9
    }

    /// True when hitting the target requires inventing pixels.
    pub fn is_upsample(&self) -> bool {
        self.scale.0 < 1.0 - 1e-9 || self.scale.1 < 1.0 - 1e-9
    }

    /// Map a point in this resolution's pixel space back to level-0 pixels.
    ///
    /// Use it to put tile coordinates, annotations and model outputs back into
    /// the slide's own frame.
    pub fn to_base(&self, x: f64, y: f64) -> (f64, f64) {
        (x * self.downsample.0, y * self.downsample.1)
    }

    /// Map a level-0 point into this resolution's pixel space.
    pub fn from_base(&self, x: f64, y: f64) -> (f64, f64) {
        (x / self.downsample.0, y / self.downsample.1)
    }
}

/// One level's geometry, which is all [`resolve_levels`] needs.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LevelGeometry {
    pub width: u32,
    pub height: u32,
    pub downsample: f64,
}

/// [`crate::Image::resolve_with`] against a plain list of level geometries.
///
/// This is the single implementation of level picking; every caller shares it
/// so the float tolerances cannot drift apart near exact powers of two.
///
/// # Errors
///
/// Returns [`Error::MissingField`] when the target needs metadata the slide
/// does not carry, and [`Error::InvalidOperation`] for a non-positive target,
/// an empty pyramid, or an upsample that was not opted into.
pub fn resolve_levels(
    levels: &[LevelGeometry],
    metadata: &Metadata,
    target: Target,
    allow_upsample: bool,
) -> Result<Resolution> {
    let base = levels.first().ok_or_else(|| Error::InvalidOperation {
        operation: "resolve",
        reason: "pyramid has no levels".into(),
    })?;
    let (base_w, base_h) = (base.width, base.height);

    // Several formats record one pixel size for both axes (Aperio writes a
    // single `MPP`), so fall back to the averaged accessor.
    let base_mpp_x = metadata.mpp_x().or_else(|| metadata.mpp());
    let base_mpp_y = metadata.mpp_y().or_else(|| metadata.mpp());
    let objective = metadata.objective_power();

    // Everything reduces to a per-axis downsample from level 0.
    let (want_x, want_y) = target_downsample(metadata, target)?;

    if !allow_upsample && (want_x < 1.0 - 1e-9 || want_y < 1.0 - 1e-9) {
        return Err(Error::InvalidOperation {
            operation: "resolve",
            reason: format!(
                "target is finer than level 0 (would upsample by {:.3}x, {:.3}x). Upsampling \
                 invents pixels that were never scanned, and this request does not allow it.",
                1.0 / want_x,
                1.0 / want_y
            ),
        });
    }

    // Pick off the finer of the two axes so neither axis has to upsample.
    let pick = want_x.min(want_y).max(1.0);
    // The coarsest level still at least as detailed as the target: the least
    // data to decode that reaches it by downscaling alone.
    let mut level = 0usize;
    let mut best_ds = base.downsample;
    for (i, g) in levels.iter().enumerate().skip(1) {
        if g.downsample <= pick + 1e-9 && g.downsample > best_ds {
            level = i;
            best_ds = g.downsample;
        }
    }
    let lvl = &levels[level];
    let (lvl_w, lvl_h, lvl_ds) = (lvl.width, lvl.height, lvl.downsample);

    // Anchor the output grid to the base dimensions, since that is what the
    // caller asked for. Rounding to an integral grid perturbs the resolution by
    // under half a pixel, and the fields below report what was achieved.
    let dst_w = ((base_w as f64 / want_x).round() as u32).max(1);
    let dst_h = ((base_h as f64 / want_y).round() as u32).max(1);

    let scale_x = lvl_w as f64 / dst_w as f64;
    let scale_y = lvl_h as f64 / dst_h as f64;
    let ds_x = base_w as f64 / dst_w as f64;
    let ds_y = base_h as f64 / dst_h as f64;

    Ok(Resolution {
        level,
        level_dimensions: (lvl_w, lvl_h),
        level_downsample: lvl_ds,
        dimensions: (dst_w, dst_h),
        scale: (scale_x, scale_y),
        downsample: (ds_x, ds_y),
        mpp: match (base_mpp_x, base_mpp_y) {
            (Some(mx), Some(my)) => Some((mx * ds_x, my * ds_y)),
            _ => None,
        },
        magnification: objective.map(|op| op / ((ds_x + ds_y) / 2.0)),
    })
}

/// The downsample from level 0 that `target` asks for, on each axis.
///
/// This is the one reading of a target. Level picking and a region's output
/// size both go through it, so they cannot disagree about what was asked.
///
/// # Errors
///
/// [`Error::MissingField`] when the target needs metadata the slide does not
/// carry, and [`Error::InvalidOperation`] for a target that is not a positive
/// number.
pub(crate) fn target_downsample(metadata: &Metadata, target: Target) -> Result<(f64, f64)> {
    // Several formats record one pixel size for both axes (Aperio writes a
    // single `MPP`), so fall back to the averaged accessor.
    let base_mpp_x = metadata.mpp_x().or_else(|| metadata.mpp());
    let base_mpp_y = metadata.mpp_y().or_else(|| metadata.mpp());
    let objective = metadata.objective_power();
    Ok(match target {
        Target::Downsample(d) => {
            if !(d.is_finite() && d > 0.0) {
                return Err(bad_target(format!("downsample must be > 0, got {d}")));
            }
            (d, d)
        }
        Target::Magnification(m) => {
            if !(m.is_finite() && m > 0.0) {
                return Err(bad_target(format!("magnification must be > 0, got {m}")));
            }
            let op = objective.ok_or_else(|| {
                Error::MissingField(
                    "petunia.objective_power: slide carries no objective magnification, so a \
                     magnification target cannot be resolved (OME-TIFF, OME-Zarr and DICOM \
                     typically have none). Ask for microns per pixel, a downsample or a level."
                        .into(),
                )
            })?;
            if !(op.is_finite() && op > 0.0) {
                return Err(bad_target(format!(
                    "slide reports a non-positive objective_power ({op})"
                )));
            }
            (op / m, op / m)
        }
        Target::Mpp(v) => {
            let (mx, my) = require_mpp(base_mpp_x, base_mpp_y)?;
            check_mpp(v)?;
            (v / mx, v / my)
        }
        Target::MppXy(vx, vy) => {
            let (mx, my) = require_mpp(base_mpp_x, base_mpp_y)?;
            check_mpp(vx)?;
            check_mpp(vy)?;
            (vx / mx, vy / my)
        }
    })
}

fn bad_target(reason: String) -> Error {
    Error::InvalidOperation { operation: "resolve", reason }
}

fn check_mpp(v: f64) -> Result<()> {
    if !(v.is_finite() && v > 0.0) {
        return Err(bad_target(format!("microns-per-pixel must be > 0, got {v}")));
    }
    Ok(())
}

fn require_mpp(x: Option<f64>, y: Option<f64>) -> Result<(f64, f64)> {
    match (x, y) {
        (Some(x), Some(y)) if x > 0.0 && y > 0.0 => Ok((x, y)),
        _ => Err(Error::MissingField(
            "petunia.mpp_x / petunia.mpp_y: slide carries no microns-per-pixel, so an mpp \
             target cannot be resolved. Ask for a downsample or a level."
                .into(),
        )),
    }
}
