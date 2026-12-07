// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Group a flat IFD list into images and their pyramid levels.
//!
//! Generic TIFF expresses a resolution pyramid two ways, and this walker
//! handles both at once.
//!
//! - As reduced-resolution siblings, where each level is a top-level IFD with
//!   bit 0 of `NewSubfileType` set, which folds into the most recent
//!   full-resolution IFD as a deeper level.
//! - As SubIFDs, where a full-resolution IFD points at child IFDs holding the
//!   deeper levels.
//!
//! A top-level IFD that is not reduced-resolution starts a new image, so a
//! plain multi-page TIFF with independent full-resolution pages surfaces as
//! several images. Without a dialect there is no way to know they are Z, T or
//! channel planes.

use petunia_core::{Error, Result};

use crate::tiff::{Ifd, TiffReader, tags};

/// The extent of a level `scale`x below `base`, if `stored` is that extent
/// padded on each axis to no more than its own tile grid.
///
/// Some writers round every level's `ImageWidth` and `ImageLength` up to a
/// whole tile and fill the remainder with background. The pixels are still the
/// base downsampled by `scale` and placed at the top left, so a downsample
/// derived from the stored size is wrong by an amount that grows with the
/// coordinate, and a slide-space read of such a level lands on the wrong
/// tissue. A dialect that knows a level's true scale uses this to report the
/// level at its real extent instead.
///
/// The check is that the extent needs exactly the tile columns and rows the
/// file stores, so the tile offsets still index the grid the level was written
/// with. A stored size that fails it returns `None`, and the caller keeps the
/// dimension-derived downsample rather than guessing.
pub fn unpadded_extent(
    stored: (u32, u32),
    tile: (u32, u32),
    base: (u32, u32),
    scale: u32,
) -> Option<(u32, u32)> {
    let scale = scale.max(1);
    let w = base.0.div_ceil(scale);
    let h = base.1.div_ceil(scale);
    let padded_within_grid = |extent: u32, stored: u32, tile: u32| {
        let tile = tile.max(1);
        extent <= stored && extent.div_ceil(tile) == stored.div_ceil(tile)
    };
    (padded_within_grid(w, stored.0, tile.0) && padded_within_grid(h, stored.1, tile.1))
        .then_some((w, h))
}

/// One image's level IFDs, largest resolution first is not guaranteed here
/// (the caller sorts once decoded dimensions are known).
pub(crate) type ImagePlan = Vec<Ifd>;

/// Partition the top-level IFD chain into per-image level lists.
pub(crate) fn group_images(reader: &TiffReader, ifds: &[Ifd]) -> Result<Vec<ImagePlan>> {
    let mut images: Vec<ImagePlan> = Vec::new();
    let mut current: Option<usize> = None;

    for ifd in ifds {
        if is_reduced_resolution(reader, ifd) {
            match current {
                Some(cur) => images[cur].push(ifd.clone()),
                None => {
                    // A reduced-resolution IFD with no preceding main - treat
                    // it as its own single-level image rather than dropping it.
                    images.push(vec![ifd.clone()]);
                    current = Some(images.len() - 1);
                }
            }
        } else {
            let mut levels = vec![ifd.clone()];
            if let Some(e) = ifd.get(tags::SUB_IFDS) {
                for off in reader.entry_u64(e)? {
                    if off == 0 {
                        continue;
                    }
                    let (sub, _) = reader.read_ifd(off)?;
                    levels.push(sub);
                }
            }
            images.push(levels);
            current = Some(images.len() - 1);
        }
    }

    if images.is_empty() {
        return Err(Error::InvalidFormat("TIFF has no image IFDs".into()));
    }
    Ok(images)
}

/// Whether a top-level IFD is a reduced-resolution pyramid sibling
/// (`NewSubfileType` bit 0).
///
/// `pub` so that a dialect which groups the IFDs itself, as OME-TIFF does
/// from its series, tells a level from an image the same way.
pub fn is_reduced_resolution(reader: &TiffReader, ifd: &Ifd) -> bool {
    ifd.get(tags::NEW_SUBFILE_TYPE)
        .and_then(|e| reader.entry_scalar_u32(e).ok())
        .map(|v| (v & 0x1) != 0)
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::unpadded_extent;

    #[test]
    fn a_tile_padded_level_reports_its_real_extent() {
        // Philips test_001: a 45056 x 35840 base, level 4 stored 3072 x 2560.
        assert_eq!(
            unpadded_extent((3072, 2560), (512, 512), (45056, 35840), 16),
            Some((2816, 2240))
        );
        // Philips test_001 level 7: a single tile holding 352 x 280.
        assert_eq!(
            unpadded_extent((512, 512), (512, 512), (45056, 35840), 128),
            Some((352, 280))
        );
    }

    #[test]
    fn an_exact_level_is_unchanged() {
        assert_eq!(
            unpadded_extent((22528, 17920), (512, 512), (45056, 35840), 2),
            Some((22528, 17920))
        );
        assert_eq!(unpadded_extent((100, 50), (16, 16), (100, 50), 1), Some((100, 50)));
    }

    #[test]
    fn a_size_that_is_not_that_scale_is_refused() {
        // Smaller than the extent: not a padded level of this base.
        assert_eq!(unpadded_extent((2500, 2240), (512, 512), (45056, 35840), 16), None);
        // Padded by more than a tile: a different tile grid.
        assert_eq!(unpadded_extent((3584, 2560), (512, 512), (45056, 35840), 16), None);
        // Exactly five tiles of content stored in six: the grid changed.
        assert_eq!(unpadded_extent((2600, 2560), (512, 512), (40960, 35840), 16), None);
    }
}
