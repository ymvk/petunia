// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Opt-in ICC to sRGB colour management, behind the `icc` feature.
//!
//! Readers return raw device RGB, meaning the bytes the scanner wrote with
//! only the codec's YCbCr, RCT or ICT conversion applied. A slide that embeds
//! an ICC profile exposes it through [`crate::Image::icc_profile`], and
//! applying that profile converts the pixels to sRGB.
//!
//! Enable the feature when colour fidelity matters and leave it off otherwise;
//! the default read path then pays for no colour transform. Build one
//! [`SrgbTransform`] per image and reuse it across tiles.

use crate::array::Array;
use crate::pixel::{ChannelStorage, SampleType};
use qcms::{DataType, Intent, Profile, Transform};

/// A prebuilt device-ICC to sRGB colour transform.
///
/// Build it once per image (from [`crate::Image::icc_profile`]) and reuse it
/// across decoded tiles; the transform is applied in place, so no extra
/// full-buffer copy is made. It holds one transform per supported layout, so a
/// single value handles both 8-bit RGB and RGBA tiles.
///
/// Rendering intent is `Perceptual`, the right default for continuous-tone
/// brightfield imagery. `Send + Sync`, so one handle serves every `par_tiles`
/// decode thread.
pub struct SrgbTransform {
    rgb: Transform,
    rgba: Transform,
}

impl SrgbTransform {
    /// Build a transform from a slide's raw embedded ICC profile bytes.
    ///
    /// Returns `None` when the bytes are not a usable ICC profile.
    pub fn from_icc(profile: &[u8]) -> Option<Self> {
        let input = Profile::new_from_slice(profile, false)?;
        let srgb = Profile::new_sRGB();
        let rgb = Transform::new(&input, &srgb, DataType::RGB8, Intent::Perceptual)?;
        let rgba = Transform::new(&input, &srgb, DataType::RGBA8, Intent::Perceptual)?;
        Some(Self { rgb, rgba })
    }

    /// Build the transform from an image's embedded profile.
    ///
    /// Returns `None` when the image carries no usable profile.
    pub fn for_image(image: &crate::handle::Image) -> Option<Self> {
        Self::from_icc(image.icc_profile()?)
    }

    /// Apply the transform in place to a decoded tile.
    ///
    /// Transforms 8-bit interleaved RGB and RGBA buffers and returns `true`.
    /// Anything else (16-bit, grayscale, N-channel fluorescence, planar
    /// layouts) carries no device RGB to convert, so it is left untouched and
    /// the call returns `false`.
    #[must_use = "`false` means the pixels were left as they were"]
    pub fn apply(&self, image: &mut Array) -> bool {
        if image.sample_type() != SampleType::U8
            || image.layout() != ChannelStorage::Interleaved
        {
            return false;
        }
        let n_channels = image.channels();
        self.apply_rgb8(image.as_mut_slice(), n_channels)
    }

    /// Apply in place to a raw 8-bit interleaved buffer of `n_channels`.
    ///
    /// Handles 3 (RGB) and 4 (RGBA) channels; other counts, and a buffer that
    /// ends inside a pixel, are a no-op returning `false`. Callers holding
    /// loose bytes rather than an [`Array`] use this directly.
    #[must_use = "`false` means the bytes were left as they were"]
    pub fn apply_rgb8(&self, data: &mut [u8], n_channels: u32) -> bool {
        let (transform, step) = match n_channels {
            3 => (&self.rgb, 3usize),
            4 => (&self.rgba, 4usize),
            _ => return false,
        };
        if !data.len().is_multiple_of(step) {
            return false;
        }
        const PARALLEL_BYTES: usize = 256 * 1024;
        let budget = if data.len() >= PARALLEL_BYTES {
            crate::concurrency::inner_parallelism()
        } else {
            1
        };
        if budget > 1 {
            petunia_kernels::pool::for_range_into(
                data,
                0,
                step,
                petunia_kernels::pool::Grain { align: 4096, least: 16_384 },
                budget,
                |_, part| transform.apply(part),
            );
        } else {
            transform.apply(data);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::{DataType, Intent, Profile, SrgbTransform, Transform};

    /// A buffer that ends inside a pixel is left as it was, like one whose
    /// channel count has no colour to convert.
    #[test]
    fn a_buffer_that_ends_inside_a_pixel_is_refused() {
        let to = |kind| Transform::new(&Profile::new_sRGB(), &Profile::new_sRGB(), kind, Intent::Perceptual).unwrap();
        let transform = SrgbTransform { rgb: to(DataType::RGB8), rgba: to(DataType::RGBA8) };
        for (channels, len, whole) in [(3, 12, true), (3, 13, false), (4, 12, true), (4, 13, false), (3, 0, true), (5, 10, false)] {
            let mut data = vec![90u8; len];
            assert_eq!(transform.apply_rgb8(&mut data, channels), whole, "{len} bytes of {channels} channels");
            assert!(whole || data.iter().all(|&b| b == 90));
        }
    }

    /// The transform must be `Send + Sync` so one built handle can be
    /// shared across the `par_tiles` decode threads (`apply(&self, ..)`).
    #[test]
    fn transform_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SrgbTransform>();
    }
}
