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
    /// The first four bytes are neither a zstd nor a skippable frame magic.
    BadMagic(u32),
    /// The frame names a dictionary, which this decoder does not take.
    DictionaryUnsupported(u32),
    /// A block declares more than the frame's block maximum.
    BlockTooLarge {
        /// The size the block declares or produces.
        size: usize,
        /// `min(window size, 128 KiB)` for the frame.
        max: usize,
    },
    /// The output slice ran out before the frame did.
    TargetTooSmall,
    /// Decoding would append more than the caller's limit.
    LimitExceeded {
        /// The bytes the frame needs, when it declares its size.
        needed: u64,
        /// The caller's limit.
        limit: usize,
    },
    /// The frame produced a different number of bytes than its header
    /// declares.
    ContentSizeMismatch {
        /// `Frame_Content_Size` from the header.
        declared: u64,
        /// What the blocks produced, as far as decoding went.
        decoded: u64,
    },
    /// The content does not hash to the checksum stored after it.
    ChecksumMismatch {
        /// The low half of the content's XXH64, as the frame states it.
        stored: u32,
        /// What the decoded content gives.
        computed: u32,
    },
    /// Malformed data, with what was wrong.
    Corrupt(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Truncated(what) => write!(f, "zstd: input ends inside the {what}"),
            Error::BadMagic(m) => write!(f, "zstd: bad frame magic {m:#010x}"),
            Error::DictionaryUnsupported(id) => {
                write!(f, "zstd: the frame needs dictionary {id}, and dictionaries are not supported")
            }
            Error::BlockTooLarge { size, max } => {
                write!(f, "zstd: a block of {size} bytes exceeds the frame's block maximum of {max}")
            }
            Error::TargetTooSmall => write!(f, "zstd: the output buffer is too small for the frame"),
            Error::LimitExceeded { needed, limit } => {
                write!(f, "zstd: the frame needs {needed} bytes, over the limit of {limit}")
            }
            Error::ContentSizeMismatch { declared, decoded } => {
                write!(f, "zstd: the frame declares {declared} bytes but its blocks produce {decoded}")
            }
            Error::ChecksumMismatch { stored, computed } => {
                write!(f, "zstd: the content's checksum is {computed:#010x}, and the frame states {stored:#010x}")
            }
            Error::Corrupt(what) => write!(f, "zstd: corrupt data ({what})"),
        }
    }
}

impl std::error::Error for Error {}
