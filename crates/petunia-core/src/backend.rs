// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The [`LevelBackend`] trait and the [`LevelInfo`] a level declares.
//!
//! A reader implements [`LevelBackend`] once per resolution. The trait is
//! internal to the read path. A caller passes a [`Region`](crate::Region), and
//! core lowers it to a [`LevelRect`] and a [`Selection`] before dispatch, so an
//! implementation receives level-local coordinates with every index validated
//! and every default expanded.
//!
//! [`LevelInfo`] carries the geometry, pixel layout and axis extents a level
//! reports about itself.
//!
//! # Addressing modes
//!
//! [`LevelBackend::decode`] takes a rectangle and [`LevelBackend::decode_tile`]
//! takes a tile index. Both return the same layout, and they differ only in
//! cost.
//!
//! Tile iteration calls `decode_tile` directly, so an implementation never
//! recovers a tile index from pixel ranges and never defines a tile-alignment
//! predicate. A native tile is a JPEG tile in one format, a chunk in another
//! and a whole-level strip in a third, so no single predicate would fit them.
//! A region read that happens to be tile-aligned therefore still takes the
//! general path.

use std::sync::Arc;

use crate::array::Array;
use crate::axes::Axes;
use crate::pixel::{ChannelStorage, Photometric, SampleType};
use crate::region::{LevelRect, Selection};
use crate::{Error, Result};

// ---------------------------------------------------------------------------
// LevelInfo
// ---------------------------------------------------------------------------

/// Geometry, pixel layout and axis extents of one pyramid level.
///
/// The pixel fields mirror the parent [`crate::ImageDesc`] so a level answers
/// for itself without a lookup.
#[derive(Debug, Clone)]
pub struct LevelInfo {
    pub width: u32,
    pub height: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub downsample: f64,
    pub sample_type: SampleType,
    /// The storage layout of the channels, interleaved or planar.
    pub channel_storage: ChannelStorage,
    /// The display interpretation of the channels.
    pub photometric: Photometric,
    /// Z, C and T extents and readability.
    ///
    /// `axes.c.size` is the total channel count.
    pub axes: Axes,
}

impl LevelInfo {
    /// Check that rows `y.0..y.1` and columns `x.0..x.1` lie in the level.
    ///
    /// Core checks a read against the level before a backend sees it. This is
    /// the same check for a backend's own entry points, which a caller can
    /// reach without going through an image.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] naming the axis whose end passes the level's,
    /// and [`Error::Parse`] for a range that ends before it starts.
    pub fn check_region(&self, y: (u32, u32), x: (u32, u32)) -> Result<()> {
        if y.1 > self.height {
            return Err(Error::OutOfBounds { axis: "y", index: y.1, bound: self.height });
        }
        if x.1 > self.width {
            return Err(Error::OutOfBounds { axis: "x", index: x.1, bound: self.width });
        }
        if y.0 > y.1 || x.0 > x.1 {
            return Err(Error::Parse(format!("invalid region y={}..{} x={}..{}", y.0, y.1, x.0, x.1)));
        }
        Ok(())
    }

    /// `(tile_width, tile_height)`.
    pub fn tile_dimensions(&self) -> (u32, u32) {
        (self.tile_width, self.tile_height)
    }

    /// Columns in the codec-native tile grid.
    pub fn tile_cols(&self) -> u32 {
        self.width.div_ceil(self.tile_width.max(1))
    }

    /// Rows in the codec-native tile grid.
    pub fn tile_rows(&self) -> u32 {
        self.height.div_ceil(self.tile_height.max(1))
    }

    /// `(cols, rows)` of the codec-native tile grid.
    pub fn tile_grid(&self) -> (u32, u32) {
        (self.tile_cols(), self.tile_rows())
    }

    /// The tiles of the codec-native grid that `rect` touches.
    pub fn tiles_under(&self, rect: LevelRect) -> usize {
        if rect.is_empty() {
            return 0;
        }
        let across = |from: u32, to: u32, tile: u32| (to.div_ceil(tile.max(1)) - from / tile.max(1)) as usize;
        across(rect.x0, rect.x1, self.tile_width) * across(rect.y0, rect.y1, self.tile_height)
    }

    /// Total tiles in the codec-native grid.
    pub fn tile_count(&self) -> u64 {
        self.tile_cols() as u64 * self.tile_rows() as u64
    }
}

// ---------------------------------------------------------------------------
// LevelBackend
// ---------------------------------------------------------------------------


/// One resolution of one image, as a reader implements it.
///
/// The bound is `'static` because handles hold `Arc<dyn LevelBackend>`, which
/// lets a level outlive the call that produced it and move into a worker pool
/// or an async task.
pub trait LevelBackend: Send + Sync + 'static {
    /// Geometry, dtype and axis extents.
    ///
    /// Cheap, and decodes nothing.
    fn info(&self) -> &LevelInfo;

    /// Decode a level-local rectangle.
    ///
    /// `rect` is in this level's own pixels and already clamped, and `sel` is
    /// already validated against [`LevelInfo::axes`], so an implementation may
    /// assume both are in range. Serve `layout` natively when
    /// [`LevelInfo::channel_storage`] matches, or build the native layout and
    /// call [`Array::to_layout`], which is a no-op when the two agree.
    ///
    /// # Errors
    ///
    /// Returns an error when the underlying bytes cannot be read or decoded.
    fn decode(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage) -> Result<Array>;

    /// [`LevelBackend::decode`] into `out`, which is exactly the region's size
    /// in bytes, `[1, 1, height, width, channels]` in `layout`.
    ///
    /// The default decodes and copies. A backend that stitches stored units
    /// into a canvas overrides it to paste straight into `out`, so a region
    /// over several units allocates no canvas and is copied once.
    ///
    /// # Errors
    ///
    /// As [`LevelBackend::decode`], plus [`Error::InvalidOperation`] when `out`
    /// is not the region's size.
    fn decode_into(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage, out: &mut [u8]) -> Result<()> {
        let decoded = self.decode(rect, sel, layout)?;
        fill_from(out, decoded.as_slice())
    }

    /// Decode native tile `(col, row)`.
    ///
    /// The default forwards to [`LevelBackend::decode`] over the tile's
    /// rectangle, which is correct everywhere and already optimal where a
    /// tile-aligned region read is itself a single stored unit. Override it
    /// where a codec-native single-tile path is cheaper than the general one.
    ///
    /// # Errors
    ///
    /// As [`LevelBackend::decode`].
    fn decode_tile(
        &self,
        col: u32,
        row: u32,
        sel: Selection,
        layout: ChannelStorage,
    ) -> Result<Array> {
        self.decode(tile_rect(self.info(), col, row), sel, layout)
    }

    /// Whether decoding part of a native tile costs about the part rather
    /// than the whole tile, as it does where the tile's restart intervals are
    /// indexed or its pixels are in memory.
    ///
    /// A walk whose tiles are smaller than native tiles and nest inside them
    /// otherwise decodes each native tile once and cuts its tiles out of it.
    /// Where this is `true` the walk decodes each of its tiles on its own
    /// instead. That keeps a level stored as one huge unit from being held
    /// whole, and lets the tiles of one unit decode in parallel. The default
    /// is `false`.
    fn decodes_parts(&self) -> bool {
        false
    }

    /// Decode a hypercube, with ranges on `t` and `z` as well as `c`.
    ///
    /// The default decodes each `(t, z)` plane through [`LevelBackend::decode`]
    /// and concatenates them, and most readers should leave it alone.
    /// Concatenation is only valid in interleaved order. Planar order is
    /// `[T, C, Z, Y, X]`, so joining planar planes would interleave the channel
    /// axis wrongly. The planes are therefore gathered interleaved and
    /// converted once at the end.
    ///
    /// Override it where the container stores a real hypercube and can serve
    /// one read instead of `t * z` of them.
    ///
    /// # Errors
    ///
    /// As [`LevelBackend::decode`], plus a shape error if the stacked planes do
    /// not form the requested hypercube.
    fn decode_nd(
        &self,
        rect: LevelRect,
        sel: crate::region::NdSelection,
        layout: ChannelStorage,
    ) -> Result<Array> {
        if let Some(plane) = sel.as_plane() {
            return self.decode(rect, plane, layout);
        }
        let (w, h) = (rect.width(), rect.height());
        let c = sel.c_len();
        let bps = self.info().sample_type.bytes();
        let plane_bytes = (w as usize)
            .saturating_mul(h as usize)
            .saturating_mul(c as usize)
            .saturating_mul(bps);
        let n_planes = (sel.t_len() as usize).saturating_mul(sel.z_len() as usize);
        let mut out = crate::array::zeroed(plane_bytes.saturating_mul(n_planes));
        for (idx, plane) in sel.planes().enumerate() {
            let start = idx * plane_bytes;
            self.decode_into(
                rect,
                Selection::new(plane, sel.c),
                ChannelStorage::Interleaved,
                &mut out[start..start + plane_bytes],
            )?;
        }
        Array::from_raw(
            out,
            [sel.t_len(), sel.z_len(), h, w, c],
            ChannelStorage::Interleaved,
            self.info().sample_type,
        )
        .map(|a| a.to_layout(layout))
    }

    /// The layout this level serves without transposing.
    ///
    /// Mirrors [`LevelInfo::channel_storage`]. The dispatch layer reads it to
    /// pick the free layout rather than guessing.
    fn native_layout(&self) -> ChannelStorage {
        self.info().channel_storage
    }

    /// Hint that these native tiles are about to be read, in this order.
    ///
    /// The hint is advisory, returns nothing and cannot fail. Only the backend
    /// knows where a tile's bytes live, so only the backend can turn
    /// `(col, row)` into byte ranges for [`Source::prefetch`](crate::Source)
    /// and let a remote read overlap round trips with the current tile's
    /// decode. A local mapping ignores it.
    fn prefetch(&self, _tiles: &[(u32, u32)], _sel: Selection) {}

    /// The whole level, the channels of `sel` interleaved, reduced `2^shift`
    /// times in each direction with its size rounded up, `shift` being 1 to
    /// 3, for a thumbnail or overview.
    ///
    /// Each pixel is close to the mean of its `2^shift` square of the level,
    /// not equal to it. A backend whose codec decodes at a reduced scale
    /// overrides this to skip most of the work for the pixels it does not
    /// make. The default, `None`, says the level has no such path, and the
    /// caller reads the level whole instead.
    ///
    /// # Errors
    ///
    /// As [`LevelBackend::decode`].
    fn decode_reduced(&self, _sel: Selection, _shift: u32) -> Result<Option<Array>> {
        Ok(None)
    }

    /// Drop what this level has built or cached while being read, such as
    /// decoded tiles, a decoded associated image or an index made on its
    /// first read, so it holds about what it held when opened. The next read
    /// builds again whatever it needs.
    ///
    /// A read in progress on another thread keeps what it is using and
    /// finishes. The default holds nothing to drop. A backend that keeps such
    /// state overrides this, usually through [`crate::cache::Releasable`] and
    /// [`crate::TileCache::clear`].
    fn release(&self) {}
}

/// Copy a decoded region into a caller's buffer of the same size.
///
/// # Errors
///
/// [`Error::InvalidOperation`] when the sizes differ.
pub fn fill_from(out: &mut [u8], decoded: &[u8]) -> Result<()> {
    if out.len() != decoded.len() {
        return Err(Error::InvalidOperation {
            operation: "read_into",
            reason: format!("the buffer is {} bytes but the region is {}", out.len(), decoded.len()),
        });
    }
    out.copy_from_slice(decoded);
    Ok(())
}

/// The level-local rectangle covered by native tile `(col, row)`.
///
/// Clamped to the level, so edge tiles come back short rather than padded, and
/// a tile past the grid comes back empty.
pub fn tile_rect(info: &LevelInfo, col: u32, row: u32) -> LevelRect {
    let (tw, th) = (info.tile_width.max(1), info.tile_height.max(1));
    let x0 = col.saturating_mul(tw).min(info.width);
    let y0 = row.saturating_mul(th).min(info.height);
    LevelRect {
        x0,
        y0,
        x1: x0.saturating_add(tw).min(info.width),
        y1: y0.saturating_add(th).min(info.height),
    }
}

/// Wrap a backend in the `Arc` the owned handles hold.
pub fn shared<B: LevelBackend>(backend: B) -> Arc<dyn LevelBackend> {
    Arc::new(backend)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::axes::{AxisExtent, Plane};

    fn info(w: u32, h: u32, tw: u32, th: u32, c: u32) -> LevelInfo {
        LevelInfo {
            width: w,
            height: h,
            tile_width: tw,
            tile_height: th,
            downsample: 1.0,
            sample_type: SampleType::U8,
            channel_storage: ChannelStorage::Interleaved,
            photometric: Photometric::Rgb,
            axes: Axes { c: AxisExtent::full(c), ..Axes::default() },
        }
    }

    #[test]
    fn a_region_is_checked_against_the_level() {
        let level = info(100, 60, 16, 16, 3);
        assert!(level.check_region((0, 60), (0, 100)).is_ok());
        assert!(level.check_region((10, 10), (5, 5)).is_ok(), "an empty region lies in the level");
        assert!(matches!(level.check_region((0, 61), (0, 100)), Err(Error::OutOfBounds { axis: "y", index: 61, bound: 60 })));
        assert!(matches!(level.check_region((0, 60), (0, 101)), Err(Error::OutOfBounds { axis: "x", index: 101, bound: 100 })));
        assert!(matches!(level.check_region((9, 8), (0, 1)), Err(Error::Parse(_))));
    }

    /// The reported grid must round up, because a level that is not a tile
    /// multiple still has a last, short column and row.
    #[test]
    fn the_tile_grid_rounds_up_to_cover_the_level() {
        let i = info(300, 200, 128, 128, 3);
        assert_eq!(i.tile_dimensions(), (128, 128));
        assert_eq!(i.tile_grid(), (3, 2), "300/128 and 200/128 both round up");
        assert_eq!((i.tile_cols(), i.tile_rows()), (3, 2));
        assert_eq!(i.tile_count(), 6);
        // An exact multiple must not gain a phantom trailing tile.
        assert_eq!(info(256, 128, 128, 128, 3).tile_grid(), (2, 1));
        // A whole-level strip is one tile, which is the Hamamatsu shape.
        assert_eq!(info(4096, 4096, 4096, 4096, 3).tile_count(), 1);
        // A zero tile size would divide by zero; it clamps to 1 instead.
        assert_eq!(info(4, 4, 0, 0, 1).tile_grid(), (4, 4));
    }

    #[test]
    fn tile_rects_tile_the_level_without_gaps_or_overlap() {
        // 300x200 in 128x128 tiles: 3 x 2, with short edge tiles.
        let i = info(300, 200, 128, 128, 3);
        let mut covered = 0u64;
        for row in 0..2 {
            for col in 0..3 {
                let r = tile_rect(&i, col, row);
                assert_eq!(r.x0, col * 128);
                assert_eq!(r.y0, row * 128);
                covered += r.width() as u64 * r.height() as u64;
            }
        }
        assert_eq!(covered, 300 * 200, "tiles must cover the level exactly once");
    }

    #[test]
    fn an_out_of_range_tile_collapses_rather_than_wrapping() {
        let i = info(300, 200, 128, 128, 3);
        let r = tile_rect(&i, 99, 99);
        assert!(r.is_empty(), "past the grid is empty, not a wrapped rect");
        assert!(r.x1 <= 300 && r.y1 <= 200);
    }

    /// A strip-based level reports one tile covering the whole level, and
    /// `tile_rect` must hand back the level rather than overflow.
    #[test]
    fn a_whole_level_strip_is_one_tile() {
        let i = info(4096, 4096, 4096, 4096, 3);
        let r = tile_rect(&i, 0, 0);
        assert_eq!((r.x0, r.y0, r.x1, r.y1), (0, 0, 4096, 4096));
        assert!(tile_rect(&i, 1, 0).is_empty());
    }

    #[test]
    fn selection_helpers_agree_with_their_names() {
        let s = Selection::all(3);
        assert_eq!(s.plane, Plane::ZERO);
        assert_eq!(s.channel_count(), 3);
        let s = Selection::new(Plane::at(1, 2), (1, 2));
        assert_eq!(s.channel_count(), 1);
    }

    #[test]
    fn a_rect_clamps_and_never_inverts() {
        let r = LevelRect::new(10, 10, 5, 5);
        assert!(r.is_empty(), "an inverted rect collapses");
        let r = LevelRect::new(0, 0, 999, 999).clamped_to(64, 32);
        assert_eq!((r.width(), r.height()), (64, 32));
    }
}
