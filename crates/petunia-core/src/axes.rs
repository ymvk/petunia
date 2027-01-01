// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Axis, plane and dimension types for the non-spatial axes.
//!
//! Backends declare per-axis readability with [`AxisExtent`] and validate range
//! requests against it with [`check_axis`].

use std::ops::{Bound, RangeBounds};

use crate::Result;
use crate::error::{Axis, Error};

/// Dimension orders as OME-XML and OME-NGFF name them.
///
/// Letters run fastest to slowest. X and Y are implicit and innermost, so the
/// listed letters order the remaining three axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DimensionOrder {
    #[default]
    XYZCT,
    XYZTC,
    XYCZT,
    XYCTZ,
    XYTZC,
    XYTCZ,
}

impl DimensionOrder {
    /// The order's five letters, as OME-XML writes them.
    pub fn name(self) -> &'static str {
        match self {
            DimensionOrder::XYZCT => "XYZCT",
            DimensionOrder::XYZTC => "XYZTC",
            DimensionOrder::XYCZT => "XYCZT",
            DimensionOrder::XYCTZ => "XYCTZ",
            DimensionOrder::XYTZC => "XYTZC",
            DimensionOrder::XYTCZ => "XYTCZ",
        }
    }
}

impl std::fmt::Display for DimensionOrder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Per-axis read capability.
///
/// - `Absent` means the axis does not exist in the source, and
///   [`AxisExtent::size`] is always 1.
/// - `Full` means every index in `0..size` reads, as a scalar or a range.
/// - `Pinned(i)` means the source declares the axis but the backend returns
///   only index `i`. A backend that later gains full support declares `Full`
///   instead, and existing call sites start succeeding unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisRead {
    Absent,
    Full,
    Pinned(u32),
}

impl AxisRead {
    /// The capability's name, as every text surface spells it. A pinned axis
    /// is `"pinned"` whatever index it is pinned at.
    pub fn name(self) -> &'static str {
        match self {
            AxisRead::Absent => "absent",
            AxisRead::Full => "full",
            AxisRead::Pinned(_) => "pinned",
        }
    }
}

/// Size of one non-spatial axis together with how much of it reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct AxisExtent {
    pub size: u32,
    pub readable: AxisRead,
}

impl AxisExtent {
    pub const ABSENT: AxisExtent = AxisExtent {
        size: 1,
        readable: AxisRead::Absent,
    };

    pub fn full(size: u32) -> AxisExtent {
        AxisExtent {
            size: size.max(1),
            readable: AxisRead::Full,
        }
    }

    /// An axis of `size` positions, absent when that is one or none and
    /// fully readable otherwise, which is how a reader states an axis from
    /// the count its file gives.
    pub fn of(size: u32) -> AxisExtent {
        if size > 1 { AxisExtent::full(size) } else { AxisExtent::ABSENT }
    }

    pub fn pinned(size: u32, index: u32) -> AxisExtent {
        AxisExtent {
            size: size.max(1),
            readable: AxisRead::Pinned(index),
        }
    }

    pub fn is_absent(&self) -> bool {
        matches!(self.readable, AxisRead::Absent)
    }
}

/// The three non-spatial axes plus the file's declared dimension order.
///
/// `Default` is the all-absent case of a single 2-D plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Axes {
    pub z: AxisExtent,
    pub c: AxisExtent,
    pub t: AxisExtent,
    pub dimension_order: DimensionOrder,
}

impl Default for Axes {
    fn default() -> Self {
        Axes {
            z: AxisExtent::ABSENT,
            c: AxisExtent::ABSENT,
            t: AxisExtent::ABSENT,
            dimension_order: DimensionOrder::default(),
        }
    }
}

/// A 2-D slice coordinate in (T, Z), the plane the read methods address.
///
/// The channel axis is passed separately by readers that select it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Plane {
    pub t: u32,
    pub z: u32,
}

impl Plane {
    pub const ZERO: Plane = Plane { t: 0, z: 0 };

    pub fn at(t: u32, z: u32) -> Self {
        Plane { t, z }
    }
}

/// Resolve a range to a half-open `(start, end)` pair.
///
/// An unbounded end clamps to `extent`.
///
/// # Errors
///
/// Returns an error when the range ends past `extent` or is inverted.
pub fn resolve_range<R: RangeBounds<u32>>(r: R, extent: u32) -> Result<(u32, u32)> {
    let start = match r.start_bound() {
        Bound::Included(&n) => n,
        Bound::Excluded(&n) => n.saturating_add(1),
        Bound::Unbounded => 0,
    };
    let end = match r.end_bound() {
        Bound::Included(&n) => n.saturating_add(1),
        Bound::Excluded(&n) => n,
        Bound::Unbounded => extent,
    };
    if end > extent {
        return Err(Error::OutOfBounds {
            axis: "range",
            index: end,
            bound: extent,
        });
    }
    if start > end {
        return Err(Error::Parse(format!("invalid range {start}..{end}")));
    }
    Ok((start, end))
}

/// Validate a half-open axis range against a declared extent.
///
/// A `Full` axis accepts any in-range request, and a pinned axis accepts its
/// own scalar.
///
/// # Errors
///
/// [`Error::AxisOutOfRange`], naming the last index asked for, when the range
/// ends past `extent.size`, or when the axis is `Absent` and the request is not
/// `0..1`.
/// [`Error::AxisUnreadable`] when the axis is `Pinned(i)` and the request is
/// not exactly `i..i + 1`.
pub fn check_axis(
    extent: AxisExtent,
    range: (u32, u32),
    axis: Axis,
    backend: &'static str,
) -> Result<()> {
    let (a, b) = range;
    // An empty range has no last index, and answers with its start.
    let last = b.saturating_sub(1).max(a);
    if b > extent.size {
        return Err(Error::AxisOutOfRange {
            axis,
            requested: last,
            extent: extent.size,
        });
    }
    if a >= b {
        return Err(Error::Parse(format!(
            "axis {axis:?}: empty or inverted range {a}..{b}"
        )));
    }
    match extent.readable {
        AxisRead::Absent => {
            if !(a == 0 && b == 1) {
                return Err(Error::AxisOutOfRange {
                    axis,
                    requested: last,
                    extent: 1,
                });
            }
        }
        AxisRead::Full => {}
        AxisRead::Pinned(i) => {
            if !(a == i && b == i + 1) {
                return Err(Error::AxisUnreadable {
                    axis,
                    requested_range: range,
                    pinned_at: i,
                    backend,
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absent_accepts_only_0_to_1() {
        assert!(check_axis(AxisExtent::ABSENT, (0, 1), Axis::C, "test").is_ok());
        assert!(matches!(
            check_axis(AxisExtent::ABSENT, (0, 2), Axis::C, "test"),
            Err(Error::AxisOutOfRange { .. })
        ));
    }

    /// `ABSENT` is a size-1 axis. An image with no C axis still has exactly
    /// one channel to read.
    #[test]
    fn absent_is_one_and_says_so() {
        assert_eq!(AxisExtent::ABSENT.size, 1);
        assert!(AxisExtent::ABSENT.is_absent());
        let f = AxisExtent::full(5);
        assert_eq!(f.size, 5);
        assert!(!f.is_absent());
        assert!(!AxisExtent::full(1).is_absent(), "a declared 1-wide axis is present");
    }

    #[test]
    fn full_accepts_any_in_range() {
        let e = AxisExtent::full(5);
        assert!(check_axis(e, (0, 5), Axis::Z, "test").is_ok());
        assert!(check_axis(e, (2, 3), Axis::Z, "test").is_ok());
        assert!(matches!(
            check_axis(e, (0, 6), Axis::Z, "test"),
            Err(Error::AxisOutOfRange { .. })
        ));
    }

    /// The error names the index that was asked for, not the end of the range
    /// it became.
    #[test]
    fn an_index_out_of_range_is_named_as_it_was_asked_for() {
        for (extent, range, asked) in [
            (AxisExtent::ABSENT, (3, 4), 3),
            (AxisExtent::full(5), (2, 9), 8),
            (AxisExtent::full(5), (7, 7), 7),
            (AxisExtent::full(5), (u32::MAX, u32::MAX), u32::MAX),
        ] {
            match check_axis(extent, range, Axis::Z, "test") {
                Err(e @ Error::AxisOutOfRange { requested, .. }) => {
                    assert_eq!(requested, asked, "{range:?}");
                    assert_eq!(e.to_string(), format!("axis Z: index {asked} out of bounds (size {})", extent.size));
                }
                other => panic!("{range:?} gave {other:?}"),
            }
        }
    }

    #[test]
    fn pinned_accepts_only_the_pin() {
        let e = AxisExtent::pinned(4, 0);
        assert!(check_axis(e, (0, 1), Axis::C, "test").is_ok());
        assert!(matches!(
            check_axis(e, (0, 4), Axis::C, "test"),
            Err(Error::AxisUnreadable { pinned_at: 0, .. })
        ));
        assert!(matches!(
            check_axis(e, (1, 2), Axis::C, "test"),
            Err(Error::AxisUnreadable { pinned_at: 0, .. })
        ));
    }

    #[test]
    fn an_axis_of_one_position_is_absent() {
        assert_eq!(AxisExtent::of(0), AxisExtent::ABSENT);
        assert_eq!(AxisExtent::of(1), AxisExtent::ABSENT);
        assert_eq!(AxisExtent::of(3), AxisExtent::full(3));
    }

    #[test]
    fn resolve_range_handles_unbounded() {
        assert_eq!(resolve_range(.., 10).unwrap(), (0, 10));
        assert_eq!(resolve_range(2..5, 10).unwrap(), (2, 5));
        assert_eq!(resolve_range(2..=5, 10).unwrap(), (2, 6));
        assert!(resolve_range(0..11, 10).is_err());
    }
}
