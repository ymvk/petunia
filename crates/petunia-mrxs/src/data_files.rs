// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Pool of the open `Data*.dat` files referenced by the
//! `[DATAFILE]` section.
//!
//! Each Data file starts with a fixed 296-byte header.
//!
//! - 5 ASCII version bytes
//! - 32 ASCII (or UTF-16LE-truncated) slide-id bytes
//! - 3 ASCII (or UTF-16LE-truncated) file-number bytes
//! - 256 bytes padding
//!
//! After the header, packed JPEG / PNG / BMP24 tile blobs sit at
//! the absolute offsets recorded in `Index.dat`. Each file is
//! opened as a [`Source`] and surfaced through a
//! [`DataFiles::range`] accessor, which reads just the tile asked for.

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use petunia_core::source::{open_file, sibling};
use petunia_core::Source;

use crate::error::{Error, Result};
use crate::manifest::Manifest;

/// 5 (version) + 32 (slide_id) + 3 (file_num) + 256 (padding).
pub const DATA_FILE_HEADER_LEN: usize = 5 + 32 + 3 + 256;

/// Description of one open data file.
pub struct DataFile {
    pub file_number: u32,
    pub path: PathBuf,
    pub version: String,
    pub slide_id: String,
    pub recorded_file_number: String,
    source: Arc<dyn Source>,
}

impl DataFile {
    /// Read `len` bytes starting at file-absolute offset `offset`.
    ///
    /// Returns `OutOfBounds` when the request lies past the file.
    ///
    /// `offset` is `u64` even though `Index.dat` records `u32`s. The index
    /// type is the format's and the source boundary is petunia's.
    pub fn range(&self, offset: u64, len: usize) -> Result<Cow<'_, [u8]>> {
        let end = offset.checked_add(len as u64).ok_or_else(|| {
            Error::InvalidFormat(format!(
                "MIRAX Data{:04}.dat: range offset+len overflow",
                self.file_number
            ))
        })?;
        if end > self.source.len() {
            return Err(Error::OutOfBounds {
                axis: "data",
                index: end.min(u32::MAX as u64) as u32,
                bound: self.source.len().min(u32::MAX as u64) as u32,
            });
        }
        self.source.range(offset, len)
    }
}

/// Pool of all opened Data files for one slide.
///
/// Looked up by file number from the `[DATAFILE]` section.
pub struct DataFiles {
    files: Vec<Option<DataFile>>,
}

impl DataFiles {
    /// Open every file declared by `manifest.data_files`, each looked for in
    /// `slide_dir` (the `<basename>/` folder next to the .mrxs) and nowhere
    /// else, whatever path its name spells.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] when one is not in the folder or is too short
    /// for its header, and [`Error::Io`] when it cannot be opened.
    pub fn open(manifest: &Manifest, slide_dir: &Path) -> Result<Self> {
        let max_idx = manifest
            .data_files
            .keys()
            .copied()
            .max()
            .map(|m| m as usize + 1)
            .unwrap_or(0);
        let mut files: Vec<Option<DataFile>> = (0..max_idx).map(|_| None).collect();
        for (&num, name) in &manifest.data_files {
            let path = located(slide_dir, name).ok_or_else(|| {
                Error::InvalidFormat(format!(
                    "MIRAX Slidedat.ini: FILE_{num} names {name:?}, which is not a file in {}",
                    slide_dir.display()
                ))
            })?;
            files[num as usize] = Some(open_one(num, path)?);
        }
        Ok(Self { files })
    }

    /// Look up `file_number` and read `(offset, len)` bytes out of it.
    ///
    /// The `u32`s are `Index.dat`'s own types, because MIRAX splits a slide
    /// across numbered Data files so each stays inside 4 GiB.
    pub fn range(&self, file_number: u32, offset: u32, len: u32) -> Result<Cow<'_, [u8]>> {
        let entry = self
            .files
            .get(file_number as usize)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| {
                Error::InvalidFormat(format!(
                    "MIRAX Data file number {file_number} not declared in [DATAFILE]"
                ))
            })?;
        entry.range(offset as u64, len as usize)
    }

    /// Number of declared files.
    pub fn len(&self) -> usize {
        self.files.iter().filter(|o| o.is_some()).count()
    }

    /// True when no files are declared.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Where the data file `name` is in `slide_dir`, if it is there.
///
/// A bare file name, which is what scanners write, is not looked for here,
/// since opening it says whether it is there.
fn located(slide_dir: &Path, name: &str) -> Option<PathBuf> {
    if Path::new(name).file_name() == Some(name.as_ref()) && !name.contains('\\') {
        return Some(slide_dir.join(name));
    }
    sibling(slide_dir, name)
}

fn open_one(num: u32, path: PathBuf) -> Result<DataFile> {
    let source = open_file(&path)?;
    if source.len() < DATA_FILE_HEADER_LEN as u64 {
        return Err(Error::InvalidFormat(format!(
            "MIRAX Data{:04}.dat: file too short for header ({} bytes)",
            num,
            source.len()
        )));
    }
    let header = source.range(0, DATA_FILE_HEADER_LEN)?;
    let version = decode_ascii(&header[0..5]);
    let slide_id = decode_id_or_utf16(&header[5..37]);
    let recorded = decode_id_or_utf16(&header[37..40]);
    Ok(DataFile {
        file_number: num,
        path,
        version,
        slide_id,
        recorded_file_number: recorded,
        source,
    })
}

fn decode_ascii(b: &[u8]) -> String {
    let trimmed = b.iter().take_while(|&&c| c != 0).copied().collect::<Vec<u8>>();
    String::from_utf8_lossy(&trimmed).into_owned()
}

/// Decode a 32-byte (or 3-byte) ID field that's either ASCII or
/// UTF-16LE-truncated (newer MIRAX).
///
/// Detection looks for interleaved zeros at odd indices, since UTF-16LE
/// encodes each ASCII char as `[char, 0]`.
fn decode_id_or_utf16(b: &[u8]) -> String {
    if b.len() >= 2 && b.iter().skip(1).step_by(2).all(|&c| c == 0)
        && b.iter().step_by(2).any(|&c| c != 0)
    {
        let chars: Vec<u16> = b
            .as_chunks::<2>().0.iter()
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .take_while(|&u| u != 0)
            .collect();
        String::from_utf16_lossy(&chars)
    } else {
        decode_ascii(b)
    }
}
