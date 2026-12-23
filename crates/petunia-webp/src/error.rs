// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The [`Error`] every decode returns.

use std::fmt;

/// Why an image could not be decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The input is too short for any WebP layout, or is a RIFF file of
    /// another kind. Input without the RIFF header is read as a bare chunk or
    /// bitstream, so other data fails as an invalid bitstream instead.
    NotWebp,
    /// The input ended inside the named structure.
    Truncated(&'static str),
    /// The named structure holds a value the format does not allow.
    Invalid(&'static str),
    /// The file uses a feature this decoder does not take, such as animation.
    Unsupported(&'static str),
    /// The output slice does not hold the image.
    OutputSize {
        /// The bytes the image needs.
        needed: usize,
        /// The bytes the slice holds.
        given: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotWebp => f.write_str("not a WebP file"),
            Error::Truncated(what) => write!(f, "input ends inside the {what}"),
            Error::Invalid(what) => write!(f, "invalid {what}"),
            Error::Unsupported(what) => write!(f, "unsupported: {what}"),
            Error::OutputSize { needed, given } => {
                write!(f, "output holds {given} bytes, the image needs {needed}")
            }
        }
    }
}

impl std::error::Error for Error {}

/// A decode's result.
pub type Result<T> = std::result::Result<T, Error>;
