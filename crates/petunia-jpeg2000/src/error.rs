// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Decode error type.

use std::fmt;

#[derive(Debug)]
#[non_exhaustive]
pub enum DecodeError {
    /// Bitstream ended mid-parse.
    Truncated { at: &'static str, pos: usize },
    /// Unexpected marker or invalid magic.
    BadMarker { expected: &'static str, got: u16, pos: usize },
    /// Length field doesn't match the length computed from the
    /// marker's payload.
    LengthMismatch {
        marker: &'static str,
        declared: usize,
        actual: usize,
    },
    /// Feature not yet implemented.
    Unsupported(String),
    /// Value out of range per the spec (invalid enum code, etc.).
    OutOfRange(String),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated { at, pos } => {
                write!(f, "truncated bitstream at {at} (pos {pos})")
            }
            Self::BadMarker { expected, got, pos } => {
                write!(
                    f,
                    "bad marker at pos {pos}: expected {expected}, got 0x{got:04x}"
                )
            }
            Self::LengthMismatch { marker, declared, actual } => {
                write!(
                    f,
                    "{marker} length mismatch: declared {declared}, actual {actual}"
                )
            }
            Self::Unsupported(s) => write!(f, "unsupported: {s}"),
            Self::OutOfRange(s) => write!(f, "out of range: {s}"),
        }
    }
}

impl std::error::Error for DecodeError {}

pub type Result<T> = std::result::Result<T, DecodeError>;
