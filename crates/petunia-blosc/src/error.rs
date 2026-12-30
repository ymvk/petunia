// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The [`Error`] every decode returns.

use std::fmt;

/// Why a frame could not be decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The input ended inside the named structure.
    Truncated(&'static str),
    /// The header holds a value no frame can, named.
    Header(&'static str),
    /// A frame format version other than 2, the one Blosc frames carry.
    Version(u8),
    /// A block codec the format numbers but this crate does not know, or a
    /// codec version other than 1.
    Codec {
        /// The format code from the header flags.
        code: u8,
        /// The codec version byte.
        version: u8,
    },
    /// A block or split does not decode as its codec, named, says it should.
    Corrupt(&'static str),
    /// A block or split does not decode as the zlib or zstd stream it should
    /// be, with what that decoder says.
    Stream {
        /// The block codec, `zlib` or `zstd`.
        codec: &'static str,
        /// What is wrong with the stream.
        reason: String,
    },
    /// The output is shorter than the frame's decoded size.
    TargetTooSmall {
        /// The bytes the frame decodes to.
        needed: usize,
    },
    /// The frame decodes to more than the caller's limit.
    LimitExceeded {
        /// The bytes the frame decodes to.
        needed: usize,
        /// The caller's limit.
        limit: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Truncated(what) => write!(f, "blosc: input ends inside the {what}"),
            Error::Header(what) => write!(f, "blosc: bad header ({what})"),
            Error::Version(v) => write!(f, "blosc: frame format version {v}, expected 2"),
            Error::Codec { code, version } => write!(f, "blosc: unknown block codec {code} version {version}"),
            Error::Corrupt(what) => write!(f, "blosc: corrupt {what} block"),
            Error::Stream { codec, reason } => write!(f, "blosc: corrupt {codec} block ({reason})"),
            Error::TargetTooSmall { needed } => write!(f, "blosc: output too small for {needed} bytes"),
            Error::LimitExceeded { needed, limit } => {
                write!(f, "blosc: frame decodes to {needed} bytes, over the limit of {limit}")
            }
        }
    }
}

impl std::error::Error for Error {}
