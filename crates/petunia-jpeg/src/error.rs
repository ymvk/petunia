// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The [`Error`] every decode returns.

use std::fmt;

/// Why a stream could not be decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The input does not start with an SOI marker.
    NotJpeg,
    /// The input ended inside the named structure.
    Truncated(&'static str),
    /// A coding process or layout this decoder does not implement.
    Unsupported(&'static str),
    /// Malformed data, with what was wrong.
    Corrupt(&'static str),
    /// The frame is wider or taller than the caller's limit.
    TooLarge {
        /// Frame width in pixels.
        width: u32,
        /// Frame height in pixels.
        height: u32,
        /// The caller's limit on either dimension.
        max: u32,
    },
    /// The requested output cannot be made from this stream's components.
    Color(&'static str),
    /// The output buffer or window does not fit the frame.
    Output(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotJpeg => write!(f, "jpeg: no SOI marker"),
            Error::Truncated(what) => write!(f, "jpeg: input ends inside the {what}"),
            Error::Unsupported(what) => write!(f, "jpeg: {what} is not supported"),
            Error::Corrupt(what) => write!(f, "jpeg: corrupt data ({what})"),
            Error::TooLarge { width, height, max } => {
                write!(f, "jpeg: frame {width}x{height} exceeds the limit of {max}")
            }
            Error::Color(what) => write!(f, "jpeg: {what}"),
            Error::Output(what) => write!(f, "jpeg: {what}"),
        }
    }
}

impl std::error::Error for Error {}
