// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Writing a slide or an image to a path, in the format its extension names.
//!
//! [`writer_for`] is the write-side mirror of [`crate::open`]. It picks a
//! backend from the destination path and hands back a boxed [`Writer`], from
//! whichever writers this build has. [`write()`] is the one-liner over it, and
//! [`write_image`] writes one image already in memory.
//!
//! ```no_run
//! let slide = petunia::open("input.svs")?;
//! petunia::write(&slide, "output.ome.tiff".as_ref(), &petunia::WriteOptions::default())?;
//! # Ok::<(), petunia_core::Error>(())
//! ```

use std::path::Path;

use petunia_core::{Error, Result, WriteOptions, Writer};

/// Pick a writer for `dst` by extension, mirroring [`crate::open`].
///
/// `None` when nothing enabled in this build claims the path. Dispatch is
/// extension-driven rather than content-driven because a destination does not
/// exist yet.
pub fn writer_for(dst: &Path) -> Option<Box<dyn Writer>> {
    #[cfg(feature = "ome-tiff-write")]
    if let Some(w) = crate::ome_tiff::write::OmeTiffWriter::for_path(dst) {
        return Some(Box::new(w) as Box<dyn Writer>);
    }
    #[cfg(feature = "image-write")]
    if let Some(w) = crate::image_out::ImageWriter::for_path(dst) {
        return Some(Box::new(w) as Box<dyn Writer>);
    }
    #[cfg(feature = "ome-zarr-write")]
    if let Some(w) = crate::ome_zarr::write::OmeZarrWriter::for_path(dst) {
        return Some(Box::new(w) as Box<dyn Writer>);
    }
    None
}

/// Write `src` to `dst`, picking the backend from the destination extension.
///
/// The trait-level entry point, with no format enum and no per-backend encode
/// knobs; [`crate::convert::convert`] takes those for Zarr output.
///
/// # Errors
///
/// [`Error::InvalidFormat`] when no enabled writer claims `dst`, plus whatever
/// the writer returns.
pub fn write(
    src: &petunia_core::Scan,
    dst: &Path,
    opts: &WriteOptions,
) -> Result<petunia_core::WriteReport> {
    let writer = writer_for(dst).ok_or_else(|| {
        Error::InvalidFormat(format!(
            "write: cannot infer output format from {dst:?} \
             (expected .zarr / .ome.zarr / .ozx / .ome.tiff, or .png / .jpg / .tif)"
        ))
    })?;
    writer.write(src, dst, opts)
}

/// Write one in-memory image to `dst`, in the format its extension names, as
/// [`write()`] does with the default options.
///
/// It is for a region or thumbnail already read. A `.png`, `.jpg` or plain
/// `.tif` holds a picture, and an `.ome.tif`, `.ome.zarr`, `.ozx` or `.zarr`
/// keeps every channel, plane and sample type with the pixel size and channel
/// metadata.
///
/// # Errors
///
/// As [`write()`].
pub fn write_image(image: petunia_core::InMemoryImage, dst: &Path) -> Result<petunia_core::WriteReport> {
    write(&petunia_core::Scan::from_memory(image), dst, &WriteOptions::default())
}
