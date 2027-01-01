// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The error type every petunia reader and writer returns.
//!
//! [`Error`] covers container parsing, codec failures and the axis contract a
//! backend declares; [`Result`] is the matching alias.

use std::fmt;
use std::io;

/// The three non-spatial axes a reader may expose.
///
/// Carried by [`Error::AxisOutOfRange`] and [`Error::AxisUnreadable`] so
/// callers can match on the offending axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Axis {
    Z,
    C,
    T,
}

/// Everything that can go wrong opening or reading a slide.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    Io(io::Error),
    OutOfBounds { axis: &'static str, index: u32, bound: u32 },
    InvalidFormat(String),
    UnsupportedFormat(String),
    MissingField(String),
    Decode(Box<dyn std::error::Error + Send + Sync>),
    Parse(String),

    /// A requested range falls outside an axis's declared extent.
    ///
    /// `requested` is the last index asked for, and `extent` the number of
    /// positions the axis has.
    ///
    /// The extent is published through `Axes` and `LevelInfo` before any read.
    AxisOutOfRange { axis: Axis, requested: u32, extent: u32 },

    /// The axis exists in the source, but this backend reads only `pinned_at`.
    ///
    /// A backend that later gains full support declares
    /// [`crate::AxisRead::Full`] instead, and the same call succeeds.
    AxisUnreadable {
        axis: Axis,
        requested_range: (u32, u32),
        pinned_at: u32,
        backend: &'static str,
    },

    /// A typed shortcut was called on data whose shape does not fit, such as
    /// `read_rgb` on a non-RGB level.
    ///
    /// Unlike [`Error::AxisUnreadable`], no backend capability could make it
    /// succeed.
    InvalidOperation { operation: &'static str, reason: String },
}

impl Error {
    /// Wrap a codec's own error as [`Error::Decode`].
    pub fn decode<E: std::error::Error + Send + Sync + 'static>(e: E) -> Self {
        Error::Decode(Box::new(e))
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "i/o error: {e}"),
            Error::OutOfBounds { axis, index, bound } => {
                write!(f, "{axis} index {index} out of bounds (size {bound})")
            }
            Error::InvalidFormat(s) => write!(f, "invalid format: {s}"),
            Error::UnsupportedFormat(s) => write!(f, "unsupported: {s}"),
            Error::MissingField(s) => write!(f, "missing field: {s}"),
            Error::Decode(e) => write!(f, "decode error: {e}"),
            Error::Parse(s) => write!(f, "parse error: {s}"),
            Error::AxisOutOfRange { axis, requested, extent } => {
                write!(
                    f,
                    "axis {axis:?}: index {requested} out of bounds (size {extent})"
                )
            }
            Error::AxisUnreadable { axis, requested_range, pinned_at, backend } => {
                write!(
                    f,
                    "axis {axis:?}: backend {backend:?} can only read index {pinned_at} today; \
                     requested range {}..{}",
                    requested_range.0, requested_range.1
                )
            }
            Error::InvalidOperation { operation, reason } => {
                write!(f, "invalid operation {operation:?}: {reason}")
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            Error::Decode(e) => Some(e.as_ref()),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}

/// `Result` with this crate's [`Error`] as the error type.
pub type Result<T> = std::result::Result<T, Error>;
