// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Format-agnostic conversion, and the writer dispatcher behind it.
//!
//! [`convert`] writes a slide as `.zarr`, `.ome.zarr` or `.ozx` with the Zarr
//! encode options, and as `.ome.tiff` with the TIFF ones where the build has
//! that writer. Writing to any format this build has a writer for, by the
//! destination's extension alone, is [`crate::write()`].
//!
//! ```no_run
//! use petunia::convert::convert_auto;
//!
//! let slide = petunia::open("input.svs")?;
//! convert_auto(&slide, "output.ome.zarr".as_ref())?;
//! # Ok::<(), petunia_core::Error>(())
//! ```
//!
//! By default this writes every image the source carries, meaning the main
//! pyramid plus label, macro, thumbnail and any extra pyramids. A conversion
//! that quietly kept one of them would be lossy in a way nothing in the output
//! records. Pass [`ImageSelection::Default`] for the main pyramid alone.

use std::path::Path;

use petunia_core::{Error, ImageSelection, Result, WriteOptions, Writer};

use crate::ome_zarr::write::{EncodeOptions, OmeZarrWriter, ZarrTarget};

/// One segmentation mask to author into the output's `labels/` group.
///
/// Re-exported from the OME-Zarr writer, which owns the shape.
pub use crate::ome_zarr::write::LabelSpec;

/// Which OME-NGFF revision `convert` stamps on `.ome.zarr` and `.ozx` output.
///
/// 0.5 by default; 0.6 is opt-in.
pub use crate::ome_zarr::write::NgffWriteVersion;

/// Output format for [`convert`].
///
/// [`convert_auto`] infers it from the destination path's extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum OutputFormat {
    Zarr,
    OmeZarr,
    Ozx,
    /// A pyramidal OME-TIFF, written with [`ConvertOptions::tiff`].
    #[cfg(feature = "ome-tiff-write")]
    OmeTiff,
}

impl OutputFormat {
    /// The format a destination's extension names. `.ome.tif` and `.ome.tiff`
    /// name an OME-TIFF. A bare `.tif` names none, since it could as easily
    /// mean a plain TIFF.
    pub fn infer_from_path(p: &Path) -> Option<Self> {
        if let Some(target) = ZarrTarget::infer_from_path(p) {
            return Some(target.into());
        }
        #[cfg(feature = "ome-tiff-write")]
        if crate::ome_tiff::write::OmeTiffWriter::for_path(p).is_some() {
            return Some(OutputFormat::OmeTiff);
        }
        None
    }

    /// The Zarr-family target, or `None` for a format the Zarr writer does
    /// not author.
    fn zarr(self) -> Option<ZarrTarget> {
        match self {
            OutputFormat::Zarr => Some(ZarrTarget::Zarr),
            OutputFormat::OmeZarr => Some(ZarrTarget::OmeZarr),
            OutputFormat::Ozx => Some(ZarrTarget::Ozx),
            #[cfg(feature = "ome-tiff-write")]
            OutputFormat::OmeTiff => None,
        }
    }
}

impl From<ZarrTarget> for OutputFormat {
    fn from(t: ZarrTarget) -> Self {
        match t {
            ZarrTarget::Zarr => OutputFormat::Zarr,
            ZarrTarget::OmeZarr => OutputFormat::OmeZarr,
            ZarrTarget::Ozx => OutputFormat::Ozx,
        }
    }
}

/// How the output pyramid relates to the source's.
///
/// Re-exported from core so every writer agrees what a rebuild means.
pub use petunia_core::LevelPolicy as ConvertLevels;

/// How much source metadata a conversion carries.
///
/// Re-exported from core, since it is a property of the conversion rather than
/// of the target format.
pub use petunia_core::MetadataDetail as MetadataLevel;

/// Everything [`convert`] needs beyond a source and a destination.
///
/// A minor version may add a field, so end a literal with
/// `..Default::default()`.
#[derive(Debug, Clone, Default)]
pub struct ConvertOptions {
    pub format: Option<OutputFormat>,
    /// Which of the source's images to author.
    ///
    /// Defaults to [`ImageSelection::All`].
    pub images: ImageSelection,
    pub levels: ConvertLevels,
    /// Zarr encode knobs, covering chunk shape, sharding, codec and checksum.
    ///
    /// [`EncodeOptions::default`] selects blosc with zstd and bitshuffle, the
    /// shared default across every entry point.
    pub write: EncodeOptions,
    /// OME-TIFF encode knobs, covering tile size, compression and its level.
    ///
    /// Read for an OME-TIFF target only, as [`ConvertOptions::write`] is for a
    /// Zarr one.
    #[cfg(feature = "ome-tiff-write")]
    pub tiff: crate::ome_tiff::write::TiffEncodeOptions,
    /// How much of the source metadata the output carries.
    pub detail: MetadataLevel,
    /// Which OME-NGFF revision to stamp on `.ome.zarr` and `.ozx` output.
    ///
    /// Defaults to 0.5, the current released version; see [`NgffWriteVersion`]
    /// for why 0.6 is opt-in. Ignored for a bare `.zarr`, which has
    /// no OME group to version.
    pub ngff_version: NgffWriteVersion,
    /// Segmentation masks to author into the output's `labels/` group.
    ///
    /// Named here rather than added afterwards so a mask can ride in a `.ozx`,
    /// which is written in one pass and cannot be appended to. Ignored for a
    /// bare `.zarr`, which has no group to hang a `labels/` index off, and
    /// which reports what it dropped. Refused for an OME-TIFF, which has no
    /// such group either, so a caller that passes a source's own masks on
    /// leaves them out for that target.
    ///
    /// A source store's own masks do not arrive here on their own, because
    /// [`petunia_core::Scan`] has no label concept. An OME-Zarr source's
    /// `labels/` reach a conversion through
    /// [`crate::ome_zarr::Scan::label_specs`], and from a URL through
    /// `open_remote_labelled`.
    pub labels: Vec<LabelSpec>,
    /// The threads the conversion may use. `None` is the ambient budget.
    pub threads: Option<usize>,
}

impl ConvertOptions {
    /// The format-independent half, as the [`Writer`] trait takes it.
    fn write_options(&self) -> WriteOptions {
        WriteOptions {
            images: self.images.clone(),
            levels: self.levels,
            detail: self.detail,
            threads: self.threads,
        }
    }
}

pub use crate::write::{write, write_image, writer_for};

/// Convert any [`Scan`](petunia_core::Scan) to `.zarr`, `.ome.zarr`, `.ozx`
/// or, where the build has that writer, `.ome.tiff`.
///
/// Writes every image the source carries unless [`ConvertOptions::images`]
/// narrows it. A bare `.zarr` is a single array holding one image at one level,
/// and what it could not keep comes back as a material note in the returned
/// report rather than being dropped silently.
///
/// An OME-TIFF takes its encoding from [`ConvertOptions::tiff`]. The Zarr-only
/// options have no TIFF form, so a conversion that sets one of them for an
/// OME-TIFF fails and writes nothing.
///
/// # Errors
///
/// [`Error::InvalidFormat`] when the output format cannot be inferred from
/// `dst`, [`Error::InvalidOperation`] when an OME-TIFF is given labels, a
/// shard shape or a checksum, plus whatever the writer returns.
pub fn convert(
    scan: &petunia_core::Scan,
    dst: &Path,
    opts: &ConvertOptions,
) -> Result<petunia_core::WriteReport> {
    let format = match opts.format {
        Some(f) => f,
        None => OutputFormat::infer_from_path(dst).ok_or_else(|| {
            Error::InvalidFormat(format!(
                "convert: cannot infer output format from {dst:?} \
                 (expected .zarr / .ome.zarr / .ozx / .ome.tiff); name the format \
                 to write under another extension"
            ))
        })?,
    };
    let Some(target) = format.zarr() else {
        return convert_ome_tiff(scan, dst, opts);
    };
    let writer = OmeZarrWriter::new(target)
        .with_encoding(opts.write.clone())
        .with_ngff_version(opts.ngff_version)
        .with_labels(opts.labels.clone());
    writer.write(scan, dst, &opts.write_options())
}

/// The OME-TIFF branch of [`convert`].
#[cfg(feature = "ome-tiff-write")]
fn convert_ome_tiff(scan: &petunia_core::Scan, dst: &Path, opts: &ConvertOptions) -> Result<petunia_core::WriteReport> {
    let zarr_only = [
        (!opts.labels.is_empty(), "labels"),
        (opts.write.inner_chunk_shape.is_some(), "a shard shape"),
        (opts.write.checksum, "a checksum"),
    ];
    if let Some((_, what)) = zarr_only.iter().find(|(set, _)| *set) {
        return Err(Error::InvalidOperation {
            operation: "convert",
            reason: format!("{what} is a Zarr option, and an OME-TIFF has no equivalent"),
        });
    }
    crate::ome_tiff::write::OmeTiffWriter::new().with_encoding(opts.tiff).write(scan, dst, &opts.write_options())
}

/// Every [`OutputFormat`] of a build without the OME-TIFF writer is a Zarr
/// one, so [`convert`] never reaches this.
#[cfg(not(feature = "ome-tiff-write"))]
fn convert_ome_tiff(_: &petunia_core::Scan, dst: &Path, _: &ConvertOptions) -> Result<petunia_core::WriteReport> {
    Err(Error::UnsupportedFormat(format!("convert: no writer for {dst:?} in this build")))
}

/// [`convert`] with the default [`ConvertOptions`].
///
/// # Errors
///
/// As [`convert`].
pub fn convert_auto(scan: &petunia_core::Scan, dst: &Path) -> Result<petunia_core::WriteReport> {
    convert(scan, dst, &ConvertOptions::default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use petunia_core::{LevelPolicy, MetadataDetail};

    #[test]
    fn output_format_inference() {
        assert_eq!(
            OutputFormat::infer_from_path(Path::new("foo.ozx")),
            Some(OutputFormat::Ozx)
        );
        assert_eq!(
            OutputFormat::infer_from_path(Path::new("foo.ome.zarr")),
            Some(OutputFormat::OmeZarr)
        );
        assert_eq!(
            OutputFormat::infer_from_path(Path::new("foo.zarr")),
            Some(OutputFormat::Zarr)
        );
        assert_eq!(
            OutputFormat::infer_from_path(Path::new("foo.zarr/")),
            Some(OutputFormat::Zarr)
        );
        assert_eq!(
            OutputFormat::infer_from_path(Path::new("FOO.OZX")),
            Some(OutputFormat::Ozx)
        );
        assert_eq!(OutputFormat::infer_from_path(Path::new("foo.svs")), None);
        assert_eq!(OutputFormat::infer_from_path(Path::new("foo")), None);
        // A bare `.tif` could mean a plain TIFF, so it names no format here.
        assert_eq!(OutputFormat::infer_from_path(Path::new("foo.tif")), None);
        #[cfg(feature = "ome-tiff-write")]
        for name in ["foo.ome.tiff", "FOO.OME.TIF"] {
            assert_eq!(OutputFormat::infer_from_path(Path::new(name)), Some(OutputFormat::OmeTiff), "{name}");
        }
    }

    #[test]
    fn ome_zarr_takes_precedence_over_zarr() {
        assert_eq!(
            OutputFormat::infer_from_path(Path::new("img.ome.zarr")),
            Some(OutputFormat::OmeZarr)
        );
    }

    /// The defaults are what `convert_auto` produces, so changing one changes
    /// every conversion that names no options.
    #[test]
    fn defaults_write_every_image_at_the_source_pyramid() {
        let o = ConvertOptions::default();
        assert_eq!(o.images, ImageSelection::All);
        assert_eq!(o.levels, LevelPolicy::SourcePyramid);
        assert_eq!(o.detail, MetadataDetail::Standard);
    }

    /// Labels a caller names are a request an OME-TIFF cannot meet, so the
    /// conversion fails and writes nothing. A caller that carries a source's
    /// own labels over decides what to do with them before it calls.
    #[cfg(feature = "ome-tiff-write")]
    #[test]
    fn an_ome_tiff_refuses_the_labels_a_caller_names() {
        use petunia_core::{Array, ChannelStorage, InMemoryImage, SampleType, Scan};

        let image = || Scan::from_memory(InMemoryImage::new(Array::new([1, 1, 1, 16, 16], ChannelStorage::Planar, SampleType::U8)));
        let dst = std::env::temp_dir().join(format!("petunia-convert-labels-{}.ome.tiff", std::process::id()));
        let _ = std::fs::remove_file(&dst);
        let labelled = ConvertOptions {
            labels: vec![LabelSpec { name: "nuclei".into(), source: image(), label: Default::default() }],
            ..Default::default()
        };
        let refused = convert(&image(), &dst, &labelled).expect_err("an OME-TIFF holds no labels");
        assert!(matches!(refused, Error::InvalidOperation { .. }), "{refused}");
        assert!(refused.to_string().contains("labels"), "{refused}");
        assert!(!dst.exists(), "a refused conversion writes nothing");

        // The same image with no labels named converts.
        convert(&image(), &dst, &ConvertOptions::default()).expect("an unlabelled image converts");
        assert!(dst.exists());
        let _ = std::fs::remove_file(&dst);
    }

    #[cfg(feature = "ome-tiff-write")]
    #[test]
    fn writer_for_reaches_the_ome_tiff_writer() {
        assert_eq!(
            writer_for(Path::new("a.ome.tiff")).unwrap().name(),
            "ome-tiff"
        );
        // `.ome.tiff` must win over the plain TIFF a bare `.tiff` names.
        #[cfg(feature = "image-write")]
        assert_eq!(writer_for(Path::new("a.tiff")).unwrap().name(), "tiff");
        #[cfg(not(feature = "image-write"))]
        assert!(writer_for(Path::new("a.tiff")).is_none());
    }

    #[test]
    fn writer_for_picks_a_backend_by_extension() {
        assert_eq!(
            writer_for(Path::new("a.ome.zarr")).unwrap().name(),
            "ome-zarr"
        );
        assert_eq!(writer_for(Path::new("a.ozx")).unwrap().name(), "ozx");
        assert_eq!(writer_for(Path::new("a.zarr")).unwrap().name(), "zarr");
        assert!(writer_for(Path::new("a.svs")).is_none());
        #[cfg(feature = "image-write")]
        for (name, writer) in [("a.png", "png"), ("a.JPG", "jpeg"), ("a.tif", "tiff")] {
            assert_eq!(writer_for(Path::new(name)).unwrap().name(), writer, "{name}");
        }
    }
}
