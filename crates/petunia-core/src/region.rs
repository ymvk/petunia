// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Slide-space coordinates, and the exact mapping into a level's own space.
//!
//! Every user-facing coordinate is level-0, or slide space. Backends stay
//! level-local, so core converts once here before anything reaches a reader.
//!
//! # Why the mapping is integer arithmetic
//!
//! Pyramid downsamples are often not powers of two. Many formats ship levels
//! whose ratio to level 0 is an arbitrary rational, and the stated
//! `downsample` is a rounded `f64` summary of that ratio. A one-pixel drift in
//! a tile origin never crashes, so it surfaces as a faint seam at every tile
//! boundary instead. Two rules keep the mapping exact.
//!
//! 1. Use integer arithmetic against the level's own dimensions, never the
//!    reported float downsample. `(base * level_dim) / base_dim` in `u64` is
//!    exact, monotone, and independent of how a backend rounded its summary.
//! 2. Map the two edges independently and subtract; never map an origin and
//!    scale a width. Half-open intervals then tile perfectly, because one
//!    rectangle's `x1` is the next one's `x0` and both land on the same level
//!    column. Scaling widths instead gives lengths that are individually
//!    plausible and collectively wrong, and the seam appears where their
//!    accumulated rounding diverges from the mapped edge.

use crate::Result;

/// Map one level-0 coordinate into a level's own pixel space.
///
/// The product is computed in `u64`. Level-0 widths past 100 000 px are
/// ordinary, and `base * level_dim` leaves `u32` almost immediately. A zero
/// `base_dim` returns 0 rather than panicking, so a metadata quirk leaves a
/// degenerate slide readable.
#[inline]
pub fn base_to_level(base: u32, level_dim: u32, base_dim: u32) -> u32 {
    if base_dim == 0 {
        return 0;
    }
    ((base as u64 * level_dim as u64) / base_dim as u64) as u32
}

/// Map one level coordinate back to the first level-0 coordinate on it.
///
/// The division rounds up. [`base_to_level`] floors, so flooring here too would
/// return a coordinate just outside the preimage. On a 40000 to 13333 level,
/// `floor(7 * 40000 / 13333)` is 21, which maps back to level pixel 6, while
/// the slide coordinates that reach level pixel 7 begin at 22. Rounding up
/// makes `base_to_level(level_to_base(k)) == k` hold.
///
/// The mapping is lossy the other way. Many slide coordinates collapse onto one
/// level pixel, and only the first comes back.
#[inline]
pub fn level_to_base(level: u32, level_dim: u32, base_dim: u32) -> u32 {
    if level_dim == 0 {
        return 0;
    }
    let num = level as u64 * base_dim as u64;
    (num.div_ceil(level_dim as u64)) as u32
}

/// Project a half-open level-0 span `[x0, x1)` into a level's pixel space.
///
/// Returns `(start, len)`, mapping both edges independently and subtracting;
/// the module docs cover why scaling the length instead produces seams.
///
/// A span that is non-empty in slide space can collapse to zero length in a
/// coarse level, and the zero comes back rather than being rounded up to one.
/// At 64x downsample a 32 px feature occupies no whole pixel. A caller that
/// needs at least one pixel asks for it.
#[inline]
pub fn project_span(x0: u32, x1: u32, level_dim: u32, base_dim: u32) -> (u32, u32) {
    let a = base_to_level(x0, level_dim, base_dim);
    let b = base_to_level(x1, level_dim, base_dim);
    (a, b.saturating_sub(a))
}

// ---------------------------------------------------------------------------
// The lowered request
// ---------------------------------------------------------------------------

/// A half-open rectangle in slide space, which is level-0 pixels.
///
/// [`Region`] speaks in these. A rectangle of some level's own pixels is a
/// [`LevelRect`], and [`Image::slide_rect`](crate::Image::slide_rect) is the
/// one crossing from that to this, so the two cannot be handed to one another
/// by mistake.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlideRect {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl SlideRect {
    pub fn new(x0: u32, y0: u32, x1: u32, y1: u32) -> Self {
        SlideRect { x0, y0, x1: x1.max(x0), y1: y1.max(y0) }
    }

    /// The rectangle `width` by `height` whose first pixel is `(x, y)`, the
    /// shape annotations use.
    pub fn from_xywh(x: u32, y: u32, width: u32, height: u32) -> Self {
        SlideRect { x0: x, y0: y, x1: x.saturating_add(width), y1: y.saturating_add(height) }
    }

    /// The rectangle as `(x, y, width, height)`.
    pub fn xywh(&self) -> (u32, u32, u32, u32) {
        (self.x0, self.y0, self.width(), self.height())
    }

    pub fn width(&self) -> u32 {
        self.x1 - self.x0
    }
    pub fn height(&self) -> u32 {
        self.y1 - self.y0
    }
    pub fn is_empty(&self) -> bool {
        self.x1 == self.x0 || self.y1 == self.y0
    }
}

/// A half-open rectangle in a level's own pixel space.
///
/// This is what lowering a [`Region`] produces. Core resolves the requested
/// resolution to a level and maps the slide rectangle through
/// [`project_span`], so a backend never sees a slide coordinate or an
/// unresolved resolution target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LevelRect {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl LevelRect {
    pub fn new(x0: u32, y0: u32, x1: u32, y1: u32) -> Self {
        LevelRect { x0, y0, x1: x1.max(x0), y1: y1.max(y0) }
    }

    /// The rectangle `width` by `height` whose first pixel is `(x, y)`.
    pub fn from_xywh(x: u32, y: u32, width: u32, height: u32) -> Self {
        LevelRect { x0: x, y0: y, x1: x.saturating_add(width), y1: y.saturating_add(height) }
    }

    /// The rectangle as `(x, y, width, height)`.
    pub fn xywh(&self) -> (u32, u32, u32, u32) {
        (self.x0, self.y0, self.width(), self.height())
    }

    /// The whole of a level.
    pub fn full(width: u32, height: u32) -> Self {
        LevelRect { x0: 0, y0: 0, x1: width, y1: height }
    }

    pub fn width(&self) -> u32 {
        self.x1 - self.x0
    }
    pub fn height(&self) -> u32 {
        self.y1 - self.y0
    }
    pub fn is_empty(&self) -> bool {
        self.x1 == self.x0 || self.y1 == self.y0
    }

    /// Clamp to a level's extent.
    pub fn clamped_to(self, width: u32, height: u32) -> Self {
        LevelRect {
            x0: self.x0.min(width),
            y0: self.y0.min(height),
            x1: self.x1.min(width),
            y1: self.y1.min(height),
        }
    }
}

/// An N-D selection, with ranges on every non-spatial axis.
///
/// [`Selection`] names a single `(t, z)` plane, which is what a 2-D read wants
/// and what tile iteration produces. This expresses the hypercube instead, a
/// chunk spanning several timepoints or focal planes, which is what the
/// conversion stream writes and what an N-D read returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NdSelection {
    pub t: (u32, u32),
    pub c: (u32, u32),
    pub z: (u32, u32),
}

impl NdSelection {
    pub fn new(t: (u32, u32), c: (u32, u32), z: (u32, u32)) -> Self {
        NdSelection { t, c, z }
    }

    /// The single plane this selection names, if it names only one.
    pub fn as_plane(&self) -> Option<Selection> {
        (self.t_len() == 1 && self.z_len() == 1).then(|| {
            Selection::new(crate::axes::Plane::at(self.t.0, self.z.0), self.c)
        })
    }

    pub fn planes(&self) -> impl Iterator<Item = crate::axes::Plane> + '_ {
        let (t0, t1, z0, z1) = (self.t.0, self.t.1, self.z.0, self.z.1);
        (t0..t1).flat_map(move |t| (z0..z1).map(move |z| crate::axes::Plane::at(t, z)))
    }

    pub fn t_len(&self) -> u32 {
        self.t.1.saturating_sub(self.t.0)
    }
    pub fn z_len(&self) -> u32 {
        self.z.1.saturating_sub(self.z.0)
    }
    pub fn c_len(&self) -> u32 {
        self.c.1.saturating_sub(self.c.0)
    }

    /// Validate every axis against a level's declared extents.
    pub fn validate(&self, axes: &crate::axes::Axes, backend: &'static str) -> Result<()> {
        use crate::axes::check_axis;
        use crate::error::Axis;
        check_axis(axes.t, self.t, Axis::T, backend)?;
        check_axis(axes.c, self.c, Axis::C, backend)?;
        check_axis(axes.z, self.z, Axis::Z, backend)?;
        Ok(())
    }
}

/// The plane and the channels a decode should return.
///
/// Both already resolved to concrete indices. `..` and "every channel" are
/// expanded during lowering, so a backend has no defaults to interpret.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Selection {
    pub plane: crate::axes::Plane,
    /// Half-open channel range.
    pub c: (u32, u32),
}

impl Selection {
    pub fn new(plane: crate::axes::Plane, c: (u32, u32)) -> Self {
        Selection { plane, c }
    }

    /// Every channel of the origin plane.
    pub fn all(channels: u32) -> Self {
        Selection { plane: crate::axes::Plane::ZERO, c: (0, channels) }
    }

    pub fn channel_count(&self) -> u32 {
        self.c.1.saturating_sub(self.c.0)
    }

    /// Validate against a level's declared axes.
    ///
    /// Core runs this once during lowering, so a backend's `decode` can assume
    /// its inputs are in range.
    ///
    /// # Errors
    ///
    /// As [`check_axis`](crate::axes::check_axis), for the first axis that
    /// fails.
    pub fn validate(&self, axes: &crate::axes::Axes, backend: &'static str) -> Result<()> {
        use crate::axes::check_axis;
        use crate::error::Axis;
        check_axis(axes.t, (self.plane.t, self.plane.t.saturating_add(1)), Axis::T, backend)?;
        check_axis(axes.c, self.c, Axis::C, backend)?;
        check_axis(axes.z, (self.plane.z, self.plane.z.saturating_add(1)), Axis::Z, backend)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The request builder
// ---------------------------------------------------------------------------

/// The slide area a request covers, in level-0 pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Footprint {
    /// The whole image.
    All,
    /// A half-open slide rectangle, `[x0, x1) x [y0, y1)`.
    Rect { x0: u32, y0: u32, x1: u32, y1: u32 },
    /// An anchor with no far edge yet.
    ///
    /// The size or resolution supplies it.
    At { x: u32, y: u32 },
}

/// The pixel extent a request returns.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Output {
    /// Exactly this many, whatever resolution that implies.
    Size(u32, u32),
    /// At most this on the longest edge, aspect preserved.
    Fit(u32),
}

/// At what resolution a request is served.
///
/// One slot carries four spellings. They are alternative ways to name one
/// thing, so setting two of them is a contradiction rather than a composition.
/// `Level` additionally guarantees no resampling (the stored pixels come back
/// as stored) while the other three may resample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum At {
    Level(usize),
    Mpp(f64),
    Magnification(f64),
    Downsample(f64),
}

/// What an [`At`] asks for, as the two ways a request is served.
pub(crate) enum Asked {
    /// A stored level, by index, which is never resampled.
    Level(usize),
    /// A physical or relative target, which may be.
    Target(crate::resolution::Target),
}

impl At {
    /// The level this names, or the target it is read as.
    pub(crate) fn asked(self) -> Asked {
        use crate::resolution::Target;
        match self {
            At::Level(k) => Asked::Level(k),
            At::Mpp(v) => Asked::Target(Target::Mpp(v)),
            At::Magnification(m) => Asked::Target(Target::Magnification(m)),
            At::Downsample(d) => Asked::Target(Target::Downsample(d)),
        }
    }
}

/// The resolution slot of a request as its builder leaves it.
///
/// A builder method returns `Self` and has nowhere to put an error, so a
/// resolution named twice is kept as a state of its own and reported when
/// the request resolves.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) enum Scale {
    /// No resolution was named.
    #[default]
    Unset,
    /// One was named, once.
    Set(At),
    /// One was named more than once. The last is kept.
    Conflict(At),
}

impl Scale {
    /// The slot after `at` is named.
    pub(crate) fn name(self, at: At) -> Self {
        match self {
            Scale::Unset => Scale::Set(at),
            Scale::Set(_) | Scale::Conflict(_) => Scale::Conflict(at),
        }
    }

    /// The resolution last named, if any.
    pub(crate) fn at(self) -> Option<At> {
        match self {
            Scale::Unset => None,
            Scale::Set(at) | Scale::Conflict(at) => Some(at),
        }
    }

    /// Whether a resolution was named more than once.
    pub(crate) fn conflicts(self) -> bool {
        matches!(self, Scale::Conflict(_))
    }
}

/// A read request naming a place, a pixel count, a resolution and a selection.
///
/// [`Region::to`] is a place, [`Region::size`] is a count, and
/// [`Region::mpp`] is a scale. Anchor with [`Region::at`], [`Region::bbox`] or
/// [`Region::all`], then give a place or a count, or both, which fixes the
/// scale. The scale otherwise defaults to level 0.
///
/// The three quantities are linked by `footprint = output * downsample`, so
/// fixing any two determines the third. Fixing all three is a contradiction and
/// is refused when the request resolves, rather than silently reconciled.
///
/// ```
/// use petunia_core::{Filter, Region};
/// // 512x512 output at 0.5 um/px, anchored at slide (1000, 1000)
/// let r = Region::at(1000, 1000).size(512, 512).mpp(0.5).filter(Filter::Box);
/// // the same tissue, addressed as a slide rectangle
/// let r = Region::at(1000, 1000).to(3000, 3000).mpp(0.5).filter(Filter::Box);
/// // an annotation box, rendered to exactly 256x256 (the scale follows)
/// let r = Region::bbox(12000, 8000, 2000, 2000).size(256, 256).filter(Filter::Box);
/// // a thumbnail
/// let r = Region::all().fit(512).filter(Filter::Box);
/// ```
///
/// `Copy`, so it is free to pass around and to build inside a tight loop.
///
/// Anchors are always level-0, including alongside `.level(k)`.
/// `Region::at(512, 512).level(1)` anchors at slide (512, 512) rather than at
/// level-1 pixel (512, 512). In `.at(x, y).size(w, h).level(k)` the `w` and `h`
/// are that level's pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use = "a Region is a request, and reads nothing until it is given to `Image::read`"]
pub struct Region {
    footprint: Footprint,
    output: Option<Output>,
    scale: Scale,
    plane: crate::axes::Plane,
    t_range: Option<(u32, u32)>,
    z_range: Option<(u32, u32)>,
    channels: Option<(u32, u32)>,
    layout: Option<crate::pixel::ChannelStorage>,
    filter: Option<crate::resample::Filter>,
    threads: Option<std::num::NonZeroU32>,
}

impl Region {
    /// Anchor at a slide coordinate.
    ///
    /// Pair with [`Region::size`] or [`Region::to`].
    pub fn at(x: u32, y: u32) -> Self {
        Region::new(Footprint::At { x, y })
    }

    /// A slide-space bounding box `(x, y, w, h)`, the shape annotations use.
    ///
    /// Equivalent to `at(x, y).to(x + w, y + h)`. It is a constructor rather
    /// than a chained setter so it can never sit in the same call-site slot as
    /// [`Region::size`], which takes a count of output pixels instead.
    pub fn bbox(x: u32, y: u32, w: u32, h: u32) -> Self {
        Region::at(x, y).to(x.saturating_add(w), y.saturating_add(h))
    }

    /// A slide-space rectangle, as [`Image::slide_rect`](crate::Image::slide_rect)
    /// gives the one a level's rectangle covers.
    pub fn rect(rect: SlideRect) -> Self {
        Region::at(rect.x0, rect.y0).to(rect.x1, rect.y1)
    }

    /// The whole image.
    pub fn all() -> Self {
        Region::new(Footprint::All)
    }

    fn new(footprint: Footprint) -> Self {
        Region {
            footprint,
            output: None,
            scale: Scale::Unset,
            plane: crate::axes::Plane::ZERO,
            t_range: None,
            z_range: None,
            channels: None,
            layout: None,
            filter: None,
            threads: None,
        }
    }

    /// The far corner, in slide coordinates.
    ///
    /// A place, not a count.
    pub fn to(mut self, x1: u32, y1: u32) -> Self {
        let (x0, y0) = match self.footprint {
            Footprint::At { x, y } => (x, y),
            Footprint::Rect { x0, y0, .. } => (x0, y0),
            Footprint::All => (0, 0),
        };
        self.footprint = Footprint::Rect {
            x0,
            y0,
            x1: x1.max(x0),
            y1: y1.max(y0),
        };
        self
    }

    /// Set the pixel extent to return.
    ///
    /// A count, not a place.
    pub fn size(mut self, w: u32, h: u32) -> Self {
        self.output = Some(Output::Size(w, h));
        self
    }

    /// Longest output edge, aspect preserved.
    ///
    /// `Region::all().fit(512)` is a thumbnail.
    pub fn fit(mut self, max_edge: u32) -> Self {
        self.output = Some(Output::Fit(max_edge));
        self
    }

    /// Read this pyramid level, without resampling.
    pub fn level(self, level: usize) -> Self {
        self.set_at(At::Level(level))
    }

    /// Target microns per pixel.
    ///
    /// May resample.
    pub fn mpp(self, mpp: f64) -> Self {
        self.set_at(At::Mpp(mpp))
    }

    /// Target objective magnification.
    ///
    /// May resample.
    pub fn mag(self, mag: f64) -> Self {
        self.set_at(At::Magnification(mag))
    }

    /// Target downsample relative to level 0. May resample.
    pub fn downsample(self, d: f64) -> Self {
        self.set_at(At::Downsample(d))
    }

    fn set_at(mut self, at: At) -> Self {
        self.scale = self.scale.name(at);
        self
    }

    /// The `(t, z)` plane to read.
    ///
    /// Defaults to the origin.
    pub fn plane(mut self, plane: crate::axes::Plane) -> Self {
        self.plane = plane;
        self.t_range = None;
        self.z_range = None;
        self
    }

    /// A half-open range of timepoints.
    ///
    /// Widens the read to a hypercube.
    pub fn t(mut self, range: std::ops::Range<u32>) -> Self {
        self.t_range = Some((range.start, range.end));
        self
    }

    /// A half-open range of focal planes.
    ///
    /// Widens the read to a hypercube.
    pub fn z(mut self, range: std::ops::Range<u32>) -> Self {
        self.z_range = Some((range.start, range.end));
        self
    }

    /// The N-D selection this request names, given the image's channel count.
    ///
    /// Collapses to the single `(t, z)` plane when no range was given, so the
    /// common 2-D read still travels the plane path.
    pub fn nd_selection(&self, channels: u32) -> NdSelection {
        NdSelection {
            t: self.t_range.unwrap_or((self.plane.t, self.plane.t.saturating_add(1))),
            c: self.channels.unwrap_or((0, channels.max(1))),
            z: self.z_range.unwrap_or((self.plane.z, self.plane.z.saturating_add(1))),
        }
    }

    /// Whether this request spans more than one plane.
    pub fn is_hypercube(&self) -> bool {
        self.t_range.is_some_and(|(a, b)| b.saturating_sub(a) > 1)
            || self.z_range.is_some_and(|(a, b)| b.saturating_sub(a) > 1)
    }

    /// Half-open channel range.
    ///
    /// Defaults to every channel.
    pub fn c(mut self, range: std::ops::Range<u32>) -> Self {
        self.channels = Some((range.start, range.end));
        self
    }

    /// Return channels interleaved (samples innermost).
    pub fn interleaved(mut self) -> Self {
        self.layout = Some(crate::pixel::ChannelStorage::Interleaved);
        self
    }

    /// Return channels planar (each channel its own contiguous plane).
    pub fn planar(mut self) -> Self {
        self.layout = Some(crate::pixel::ChannelStorage::Planar);
        self
    }

    /// Resampling filter, for requests no stored level serves exactly.
    ///
    /// The filter is never inferred or defaulted. No metadata distinguishes a
    /// fluorescence stack from a categorical label mask, since both are
    /// [`Photometric::Multichannel`](crate::Photometric::Multichannel), and
    /// area-averaging a label mask invents class IDs. A request that would
    /// resample without a filter is refused. [`Region::level`] never resamples,
    /// so it never needs one.
    pub fn filter(mut self, filter: crate::resample::Filter) -> Self {
        self.filter = Some(filter);
        self
    }

    /// Thread budget for this read.
    ///
    /// Defaults to the ambient parallelism. A read decodes the stored units it
    /// covers concurrently, so a caller running several reads at once, such as
    /// one per loader process, can cap each one here.
    pub fn threads(mut self, n: usize) -> Self {
        self.threads = std::num::NonZeroU32::new(u32::try_from(n).unwrap_or(u32::MAX).max(1));
        self
    }

    /// The chosen thread budget, if any.
    pub fn thread_count(&self) -> Option<usize> {
        self.threads.map(|n| n.get() as usize)
    }

    /// The chosen resampling filter, if any.
    pub fn filter_of(&self) -> Option<crate::resample::Filter> {
        self.filter
    }

    // --- Accessors for the lowering layer -------------------------------

    /// The requested resolution, if any.
    pub fn resolution(&self) -> Option<At> {
        self.scale.at()
    }

    /// Refuse a `t` or `z` range that holds no plane.
    ///
    /// A range of one plane reads through [`Region::plane_of`], which takes
    /// the range's first plane; an empty or inverted one, `.t(2..2)` or
    /// `.z(3..1)`, would read that plane too, where it asked for none.
    ///
    /// # Errors
    ///
    /// [`Error::Parse`](crate::Error::Parse), as [`check_axis`](crate::axes::check_axis) words it.
    pub fn check_ranges(&self) -> crate::error::Result<()> {
        for (range, axis) in [(self.t_range, crate::error::Axis::T), (self.z_range, crate::error::Axis::Z)] {
            if let Some((a, b)) = range
                && a >= b
            {
                return Err(crate::error::Error::Parse(format!("axis {axis:?}: empty or inverted range {a}..{b}")));
            }
        }
        Ok(())
    }

    /// The `(t, z)` plane, the first of a range when one was given.
    ///
    /// A one-plane range such as `.t(4..5)` reads through the plane path, not
    /// the hypercube one, so this is where the range has to take effect; the
    /// plane it was set beside would otherwise be read in its place.
    pub fn plane_of(&self) -> crate::axes::Plane {
        crate::axes::Plane::at(
            self.t_range.map_or(self.plane.t, |(t, _)| t),
            self.z_range.map_or(self.plane.z, |(z, _)| z),
        )
    }

    /// The requested channel range, if narrowed.
    pub fn channels(&self) -> Option<(u32, u32)> {
        self.channels
    }

    /// The requested layout, if stated.
    pub fn layout(&self) -> Option<crate::pixel::ChannelStorage> {
        self.layout
    }

    /// Whether a resolution was named more than once.
    pub fn has_conflicting_resolution(&self) -> bool {
        self.scale.conflicts()
    }

    /// The three slots this request fills.
    ///
    /// `(footprint, output, resolution)`. Exactly two must be set for a request
    /// to be well-formed. All three over-determines it, and fewer than one
    /// leaves nothing to read. A bare footprint or a bare output is legal
    /// because the resolution then defaults to level 0.
    pub fn slots(&self) -> (bool, bool, bool) {
        let footprint = !matches!(self.footprint, Footprint::At { .. });
        (footprint, self.output.is_some(), self.scale.at().is_some())
    }

    /// The slide rectangle this request covers, given level-0 dimensions.
    ///
    /// `None` when the request names no footprint, in which case the caller
    /// derives one from the output size and the resolution.
    pub fn footprint_in(&self, base: (u32, u32)) -> Option<SlideRect> {
        match self.footprint {
            Footprint::All => Some(SlideRect::new(0, 0, base.0, base.1)),
            Footprint::Rect { x0, y0, x1, y1 } => Some(SlideRect::new(x0, y0, x1.min(base.0), y1.min(base.1))),
            Footprint::At { .. } => None,
        }
    }

    /// The anchor, in slide coordinates.
    pub fn anchor(&self) -> (u32, u32) {
        match self.footprint {
            Footprint::All => (0, 0),
            Footprint::Rect { x0, y0, .. } => (x0, y0),
            Footprint::At { x, y } => (x, y),
        }
    }

    /// The requested output size, if stated as an explicit count.
    pub fn output_size(&self) -> Option<(u32, u32)> {
        match self.output {
            Some(Output::Size(w, h)) => Some((w, h)),
            _ => None,
        }
    }

    /// The requested longest-edge budget, if stated as a fit.
    pub fn output_fit(&self) -> Option<u32> {
        match self.output {
            Some(Output::Fit(n)) => Some(n),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real pyramid shapes, including the awkward ones that ship.
    const RATIOS: &[(u32, u32)] = &[
        (40000, 40000), // 1:1
        (40000, 20000), // exactly 2x
        (40000, 10000), // exactly 4x
        (40000, 13333), // 3.00007x - not a power of two, not even rational-nice
        (11500, 2875),  // svs test_004 L1 -> a clean 4x
        (109240, 213),  // a MIRAX-scale collapse to a 213 px coarse level
        (431, 431),
        (1, 1),
    ];

    #[test]
    fn full_extent_maps_to_full_extent() {
        for &(base, level) in RATIOS {
            assert_eq!(base_to_level(0, level, base), 0, "{base}->{level} origin");
            assert_eq!(
                base_to_level(base, level, base),
                level,
                "{base}->{level} far edge"
            );
        }
    }

    /// The central property of the module. Adjacent half-open spans must share
    /// a boundary exactly at every offset, with no gap and no overlap.
    #[test]
    fn adjacent_spans_tile_exactly() {
        for &(base, level) in RATIOS {
            let step = (base / 97).max(1);
            let mut cursor = 0u32;
            let mut covered = 0u32;
            let mut prev_end = 0u32;
            while cursor < base {
                let next = (cursor + step).min(base);
                let (start, len) = project_span(cursor, next, level, base);
                assert_eq!(
                    start, prev_end,
                    "{base}->{level}: span [{cursor}, {next}) starts at {start}, \
                     but the previous span ended at {prev_end} - gap or overlap"
                );
                covered += len;
                prev_end = start + len;
                cursor = next;
            }
            assert_eq!(
                covered, level,
                "{base}->{level}: spans covered {covered} of {level} level pixels"
            );
        }
    }

    /// Scaling the length instead of mapping both edges diverges, which is what
    /// rule 2 in the module docs exists to prevent.
    #[test]
    fn scaling_the_length_would_drift() {
        let (base, level) = (40000u32, 13333u32);
        let step = 4096u32;
        let mut naive_end = 0u32;
        let mut drifted = false;
        let mut cursor = 0u32;
        while cursor < base {
            let next = (cursor + step).min(base);
            let (start, len) = project_span(cursor, next, level, base);
            // The tempting alternative: map the origin, scale the width.
            let naive_len =
                ((next - cursor) as u64 * level as u64 / base as u64) as u32;
            if start != naive_end {
                drifted = true;
            }
            naive_end += naive_len;
            let _ = len;
            cursor = next;
        }
        assert!(
            drifted,
            "expected the scale-the-width approach to drift against mapped edges"
        );
    }

    #[test]
    fn mapping_is_monotone() {
        let (base, level) = (109240u32, 213u32);
        let mut last = 0u32;
        for x in (0..=base).step_by(37) {
            let v = base_to_level(x, level, base);
            assert!(v >= last, "not monotone at {x}: {v} < {last}");
            assert!(v <= level, "escaped the level at {x}: {v} > {level}");
            last = v;
        }
    }

    #[test]
    fn no_overflow_at_realistic_slide_widths() {
        // 200 000 px wide slide, mapped into a 100 000 px level: the product is
        // 2e10, which leaves u32 an order of magnitude behind.
        assert_eq!(base_to_level(200_000, 100_000, 200_000), 100_000);
        assert_eq!(base_to_level(u32::MAX, 1, u32::MAX), 1);
        // And the inverse at the same scale.
        assert_eq!(level_to_base(100_000, 100_000, 200_000), 200_000);
    }

    #[test]
    fn degenerate_dimensions_do_not_panic() {
        assert_eq!(base_to_level(10, 5, 0), 0);
        assert_eq!(level_to_base(10, 0, 5), 0);
        assert_eq!(project_span(10, 20, 5, 0), (0, 0));
    }

    #[test]
    fn a_span_may_collapse_in_a_coarse_level() {
        // 32 slide pixels at ~512x downsample is genuinely no whole pixel.
        let (_, len) = project_span(0, 32, 213, 109_240);
        assert_eq!(len, 0);
    }

    /// `level_to_base` must land inside the preimage of the pixel it is asked
    /// about at every pixel of an awkward ratio, not one column over.
    #[test]
    fn level_to_base_round_trips_at_every_pixel() {
        for &(base, level) in RATIOS {
            for k in 0..=level {
                let b = level_to_base(k, level, base);
                assert_eq!(
                    base_to_level(b, level, base),
                    k,
                    "{base}->{level}: level {k} -> base {b} -> level {}",
                    base_to_level(b, level, base)
                );
            }
        }
    }

    // -- the builder ------------------------------------------------------

    /// The two-of-three rule, spelled out.
    ///
    /// `slots()` is `(footprint, output, resolution)`.
    #[test]
    fn the_slot_matrix_is_what_the_docs_claim() {
        use crate::axes::Plane;
        let _ = Plane::ZERO;
        // one slot: resolution defaults to level 0
        assert_eq!(Region::at(0, 0).size(512, 512).slots(), (false, true, false));
        assert_eq!(Region::at(0, 0).to(10, 10).slots(), (true, false, false));
        assert_eq!(Region::all().slots(), (true, false, false));
        // two slots: the third is derived
        assert_eq!(
            Region::at(0, 0).size(512, 512).mpp(0.5).slots(),
            (false, true, true),
            "output + resolution -> footprint derived (ML tiling)"
        );
        assert_eq!(
            Region::at(0, 0).to(10, 10).mpp(0.5).slots(),
            (true, false, true),
            "footprint + resolution -> output derived (ROI)"
        );
        assert_eq!(
            Region::at(0, 0).to(10, 10).size(256, 256).slots(),
            (true, true, false),
            "footprint + output -> resolution derived (fit-to-box)"
        );
        // all three: over-determined, for the resolver to refuse
        assert_eq!(
            Region::at(0, 0).to(10, 10).size(256, 256).mpp(0.5).slots(),
            (true, true, true)
        );
    }

    /// Naming a resolution twice is a contradiction, not a composition, and it
    /// has to survive to the resolver because a builder method returning `Self`
    /// cannot report it.
    #[test]
    fn naming_a_resolution_twice_is_flagged() {
        assert!(!Region::at(0, 0).level(1).has_conflicting_resolution());
        assert!(
            Region::at(0, 0).level(1).mpp(0.5).has_conflicting_resolution(),
            "the .level(1).mpp(0.5) case"
        );
        assert!(Region::all().mag(20.0).downsample(2.0).has_conflicting_resolution());
        // Re-stating the *same* kind is still two statements of one thing.
        assert!(Region::all().mpp(0.5).mpp(0.25).has_conflicting_resolution());
    }

    /// Anchors are slide coordinates, including next to `.level(k)`.
    ///
    /// This is the half people misread.
    #[test]
    fn anchors_are_slide_space_even_with_an_explicit_level() {
        let r = Region::at(512, 512).level(1);
        assert_eq!(r.anchor(), (512, 512));
        assert_eq!(r.resolution(), Some(At::Level(1)));
    }

    #[test]
    fn bbox_is_exactly_at_plus_to() {
        assert_eq!(
            Region::bbox(12000, 8000, 2000, 2000),
            Region::at(12000, 8000).to(14000, 10000)
        );
    }

    #[test]
    fn footprint_clamps_to_the_image() {
        let r = Region::at(10, 10).to(99_999, 99_999);
        assert_eq!(r.footprint_in((4096, 2048)), Some(SlideRect::new(10, 10, 4096, 2048)));
        assert_eq!(Region::all().footprint_in((4096, 2048)), Some(SlideRect::new(0, 0, 4096, 2048)));
        // An anchor alone names no footprint; the resolver derives one.
        assert_eq!(Region::at(10, 10).size(64, 64).footprint_in((4096, 2048)), None);
    }

    #[test]
    fn a_rectangle_goes_to_and_from_its_corner_and_size() {
        let slide = SlideRect::from_xywh(10, 20, 30, 40);
        assert_eq!(slide, SlideRect::new(10, 20, 40, 60));
        assert_eq!(slide.xywh(), (10, 20, 30, 40));
        assert_eq!(Region::rect(slide), Region::bbox(10, 20, 30, 40));
        let level = LevelRect::from_xywh(u32::MAX - 1, 0, 8, 8);
        assert_eq!((level.x1, level.width()), (u32::MAX, 1), "a size past the last pixel stops there");
        assert_eq!(LevelRect::new(1, 2, 4, 8).xywh(), (1, 2, 3, 6));
    }

    /// An inverted `to` is clamped rather than producing a negative extent.
    #[test]
    fn an_inverted_far_corner_collapses_instead_of_wrapping() {
        let r = Region::at(100, 100).to(50, 50);
        assert_eq!(r.footprint_in((4096, 4096)), Some(SlideRect::new(100, 100, 100, 100)));
    }

    #[test]
    fn builder_order_does_not_matter() {
        let a = Region::at(1, 2).size(3, 4).mpp(0.5).c(0..3).planar();
        let b = Region::at(1, 2).planar().c(0..3).mpp(0.5).size(3, 4);
        assert_eq!(a, b);
    }

    #[test]
    fn a_region_is_copy_and_cheap() {
        let r = Region::all().fit(512);
        let moved = r;
        // `r` is still usable: `Copy`, so a tight loop pays nothing.
        assert_eq!(r.output_fit(), Some(512));
        assert_eq!(moved.output_fit(), Some(512));
        // 112 bytes as laid out: Footprint 20 + Option<Output> 12 + the
        // resolution slot 24 (an `At` of 16, whose f64 forces 8-byte
        // alignment, and which of unset, set and named twice it is) +
        // Plane 8 + three Option<(u32, u32)> at 12 (channels, t range, z
        // range) + the thread budget's Option<NonZeroU32> 4 + two flag
        // bytes. Fourteen words, still `Copy`, still no allocation and no
        // vtable - which is what "free in a tight loop" actually means here.
        //
        // It was 80 until `Region::t()` / `Region::z()` were added for
        // hypercube reads, 96 until `Region::threads()`, and 104 while a
        // resolution named twice was a flag beside an `Option<At>`. This
        // assertion is what said so each time rather than letting it drift.
        // The bound is for catching a `String` or a `Vec`, not for chasing
        // bytes - but raise it deliberately, with the composition rewritten,
        // rather than bumping the number.
        assert!(
            std::mem::size_of::<Region>() <= 112,
            "Region grew to {} bytes - did a heap type get added?",
            std::mem::size_of::<Region>()
        );
    }

    /// Lossy in the other direction by construction. Many slide coordinates
    /// collapse onto one level pixel and only the first comes back.
    #[test]
    fn level_to_base_is_lossy_by_construction() {
        let (base, level) = (40000u32, 13333u32);
        assert_eq!(
            base_to_level(21001, level, base),
            base_to_level(21002, level, base)
        );
    }

    /// The last plane index there can be is refused as out of range, like any
    /// other index the level does not have.
    #[test]
    fn the_largest_plane_index_is_out_of_range() {
        use crate::axes::{Axes, Plane};
        use crate::error::{Axis, Error};
        for (plane, axis) in [(Plane::at(u32::MAX, 0), Axis::T), (Plane::at(0, u32::MAX), Axis::Z)] {
            let nd = Region::all().plane(plane).nd_selection(1);
            for refused in [Selection::new(plane, (0, 1)).validate(&Axes::default(), "test"), nd.validate(&Axes::default(), "test")] {
                assert!(
                    matches!(refused, Err(Error::AxisOutOfRange { axis: a, requested: u32::MAX, extent: 1 }) if a == axis),
                    "{refused:?}"
                );
            }
            assert!(nd.as_plane().is_none(), "a range that ends where it starts holds no plane");
        }
        assert!(!Region::all().z(u32::MAX..u32::MAX).is_hypercube());
    }

    #[test]
    fn a_one_plane_range_names_the_plane_it_reads() {
        use crate::axes::Plane;
        let r = Region::all().plane(Plane::at(1, 2)).t(4..5).z(3..4);
        assert!(!r.is_hypercube());
        assert_eq!(r.plane_of(), Plane::at(4, 3));
        assert_eq!(Region::all().plane(Plane::at(1, 2)).z(6..7).plane_of(), Plane::at(1, 6));
        assert_eq!(Region::all().plane(Plane::at(1, 2)).plane_of(), Plane::at(1, 2));
    }
}

