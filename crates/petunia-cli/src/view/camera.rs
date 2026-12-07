// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Pan / zoom state, in slide (level-0) pixel space. Kept free of any
//! GPU types so it stays trivially testable.
//!
//! The camera is `centre_slide` (the level-0 slide point under the
//! viewport centre) + `scale` (screen pixels per level-0 slide pixel).
//! `scale == 1.0` is 100% and `< 1.0` zooms out. Screen to slide is
//! `slide = centre_slide + (screen - viewport_centre) / scale`.

#[derive(Debug, Clone, Copy)]
pub struct Camera {
    pub centre_slide: (f64, f64),
    pub scale: f64,
}

impl Camera {
    /// Centre on the slide midpoint with the scale chosen so the whole
    /// slide fits inside `viewport_size` (overview at open).
    pub fn fit(slide_size: (u32, u32), viewport_size: (u32, u32)) -> Self {
        let (sw, sh) = (slide_size.0 as f64, slide_size.1 as f64);
        let (vw, vh) = (viewport_size.0 as f64, viewport_size.1 as f64);
        let scale = if sw == 0.0 || sh == 0.0 {
            1.0
        } else {
            (vw / sw).min(vh / sh).max(f64::MIN_POSITIVE)
        };
        Self {
            centre_slide: (sw / 2.0, sh / 2.0),
            scale,
        }
    }

    /// Screen-pixel -> slide-pixel.
    ///
    /// `viewport_size` is the viewport's physical pixel size.
    pub fn screen_to_slide(&self, screen: (f64, f64), viewport_size: (u32, u32)) -> (f64, f64) {
        let (vw, vh) = (viewport_size.0 as f64, viewport_size.1 as f64);
        let dx = screen.0 - vw / 2.0;
        let dy = screen.1 - vh / 2.0;
        (
            self.centre_slide.0 + dx / self.scale,
            self.centre_slide.1 + dy / self.scale,
        )
    }

    /// Zoom by `factor`, where `> 1` zooms in, keeping the slide point under
    /// `anchor_screen` fixed, which is cursor-anchored wheel zoom.
    pub fn zoom_around(
        &mut self,
        factor: f64,
        anchor_screen: (f64, f64),
        viewport_size: (u32, u32),
    ) {
        let anchor_slide = self.screen_to_slide(anchor_screen, viewport_size);
        self.scale = (self.scale * factor).clamp(1e-6, 1024.0);
        let (vw, vh) = (viewport_size.0 as f64, viewport_size.1 as f64);
        let dx = anchor_screen.0 - vw / 2.0;
        let dy = anchor_screen.1 - vh / 2.0;
        let nx = anchor_slide.0 - dx / self.scale;
        let ny = anchor_slide.1 - dy / self.scale;
        self.centre_slide = (clamp_finite(nx), clamp_finite(ny));
    }

    /// Pan by a cursor delta in screen pixels.
    ///
    /// Clamps to a wide finite range so a freak delta against a tiny scale
    /// can't poison the downstream f64->f32->u32 tile-rect math.
    pub fn pan_by_screen(&mut self, dx_screen: f64, dy_screen: f64) {
        let nx = self.centre_slide.0 - dx_screen / self.scale;
        let ny = self.centre_slide.1 - dy_screen / self.scale;
        self.centre_slide = (clamp_finite(nx), clamp_finite(ny));
    }

    /// Downsample the camera is viewing at (`1 / scale`); feeds pyramid
    /// level selection.
    pub fn downsample(&self) -> f64 {
        1.0 / self.scale.max(f64::MIN_POSITIVE)
    }
}

fn clamp_finite(v: f64) -> f64 {
    const LIMIT: f64 = (1u64 << 30) as f64;
    if v.is_finite() {
        v.clamp(-LIMIT, LIMIT)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_centres_on_midpoint() {
        let c = Camera::fit((100, 200), (800, 600));
        assert_eq!(c.centre_slide, (50.0, 100.0));
    }

    #[test]
    fn zoom_around_fixes_anchor() {
        let mut c = Camera {
            centre_slide: (500.0, 300.0),
            scale: 1.0,
        };
        let a = (600.0, 400.0);
        let before = c.screen_to_slide(a, (800, 600));
        c.zoom_around(2.0, a, (800, 600));
        let after = c.screen_to_slide(a, (800, 600));
        assert!((before.0 - after.0).abs() < 1e-9);
        assert!((before.1 - after.1).abs() < 1e-9);
    }

    #[test]
    fn pan_inverse_of_scale() {
        let mut c = Camera {
            centre_slide: (500.0, 300.0),
            scale: 2.0,
        };
        c.pan_by_screen(100.0, 0.0);
        assert_eq!(c.centre_slide, (450.0, 300.0));
    }
}
