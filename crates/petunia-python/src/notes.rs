// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Notes from the library, raised as Python warnings.
//!
//! The Python counterpart of the command line's `report` module. A material
//! note becomes a `PetuniaWarning`, which Python shows once per call site and
//! a caller silences with the standard `warnings` filters. A minor note is
//! raised only when `PETUNIA_VERBOSE` is set, matching `petunia --verbose`.
//!
//! No `[petunia]` prefix here. Python's warning line already names the
//! category and the module it came from.

use std::ffi::CString;

use pyo3::prelude::*;

use petunia_core::{Impact, Note};

/// Raise each note that should be seen as a `PetuniaWarning`.
///
/// # Errors
///
/// When the caller's warning filters turn warnings into errors, as
/// `python -W error` does.
pub(crate) fn warn_all(py: Python<'_>, notes: &[Note]) -> PyResult<()> {
    let verbose = std::env::var("PETUNIA_VERBOSE").is_ok_and(|v| switched_on(&v));
    let category = py.get_type::<crate::PetuniaWarning>();
    for note in notes {
        if note.impact == Impact::Minor && !verbose {
            continue;
        }
        // A NUL cannot occur in a message petunia builds, but a lossy message
        // beats a panic if a vendor string ever smuggles one in.
        let message = CString::new(note.message.replace('\0', " "))
            .expect("NUL bytes were just replaced");
        PyErr::warn(py, &category, &message, 1)?;
    }
    Ok(())
}

/// The same reading of `PETUNIA_VERBOSE` as the command line's. Duplicated
/// rather than shared, because the only common dependency is `petunia-core`,
/// and a library has no business reading the environment.
fn switched_on(value: &str) -> bool {
    !matches!(value.trim().to_ascii_lowercase().as_str(), "" | "0" | "false" | "no")
}
