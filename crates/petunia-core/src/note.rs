// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! What an operation wants its caller to know, short of failing.
//!
//! A library that prints decides on its caller's behalf what belongs on their
//! terminal. These are returned instead, so the caller chooses. The command
//! line prints the material ones and keeps the rest behind `--verbose`, the
//! Python binding raises them as warnings, and a test asserts on them.

use std::fmt;

/// Whether a note changes what was read or written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Impact {
    /// Something the caller asked for did not happen, or happened
    /// differently. An image dropped, a pyramid cut to one level, metadata
    /// that contradicts itself.
    Material,
    /// Worth knowing, and changes nothing about the result.
    Minor,
}

/// One thing worth telling the caller.
///
/// `message` is one sentence that opens with a capital letter and has no
/// trailing period, written to stand alone after whatever prefix a caller puts
/// in front of it. A file format or identifier that is spelled in lower case
/// keeps its spelling, in backticks, and belongs later in the sentence where
/// it can.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Note {
    pub impact: Impact,
    pub message: String,
}

impl Note {
    /// A note about something that changed the result.
    pub fn material(message: impl Into<String>) -> Self {
        Note { impact: Impact::Material, message: message.into() }
    }

    /// A note that changes nothing about the result.
    pub fn minor(message: impl Into<String>) -> Self {
        Note { impact: Impact::Minor, message: message.into() }
    }

    pub fn is_material(&self) -> bool {
        self.impact == Impact::Material
    }
}

impl fmt::Display for Note {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}
