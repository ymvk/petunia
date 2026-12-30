// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! [`Scan`], the opened SVS file.
//!
//! It builds a [`petunia_core::Scan`] with one [`ImageRole::Pyramid`] entry for
//! the main tile pyramid, plus role-tagged single-level pyramids for any label,
//! macro or thumbnail associated images Aperio stored.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use petunia_core::{Error, ImageDesc, ImageRole, LevelInfo, Metadata, Result, Source, metadata};
use petunia_core::ImageParts;
use petunia_tiff::InnerLevel;

use crate::aperio::Parsed;
use crate::level::{decoder, AssociatedLevel, Level};
use crate::tiff::{TiffReader, tags};

/// An opened Aperio SVS whole-slide image.
///
/// One opened SVS holding the main tile pyramid as `images()[0]` plus any
/// label / macro / thumbnail associated images as later entries with the
/// appropriate [`ImageRole`].
pub struct Scan {
    source: Arc<dyn Source>,
    main: MainPyramid,
    associated: Vec<AssociatedPyramid>,
    properties: Metadata,
    raw_description: String,
    total_ifds: usize,
    /// The slide's own path, beside which its annotations are.
    path: Option<PathBuf>,
}

struct MainPyramid {
    desc: ImageDesc,
    levels: Vec<Arc<Level>>,
    /// Embedded ICC profile from the base IFD (tag 34675), if present.
    icc: Option<petunia_core::IccProfile>,
}

struct AssociatedPyramid {
    desc: ImageDesc,
    level: Arc<AssociatedLevel>,
}

impl Scan {
    /// Open and parse an SVS file from disk.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        Ok(Self::from_source(petunia_core::source::open_file(path)?)?.at_path(path))
    }

    /// The same slide as the file at `path`, for one opened from a source.
    ///
    /// A slide's annotations are in a file beside it, named after it, so a
    /// slide without a path has none.
    pub fn at_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.path = Some(path.into());
        self
    }

    /// Parse an SVS slide over an already-open [`Source`], such as an in-memory
    /// buffer, a positioned-read file handle, or any other byte range provider.
    ///
    /// [`Scan::open`] is this over the file ([`petunia_core::source::open_file`]).
    pub fn from_source(source: Arc<dyn Source>) -> Result<Self> {
        let (reader, ifds) = TiffReader::from_source(Arc::clone(&source))?;

        let mut levels: Vec<InnerLevel> = Vec::new();
        let mut associated: Vec<AssociatedPyramid> = Vec::new();
        let mut raw_description = String::new();
        let mut icc: Option<petunia_core::IccProfile> = None;

        for (idx, ifd) in ifds.iter().enumerate() {
            let description = ifd
                .get(tags::IMAGE_DESCRIPTION)
                .map(|e| reader.entry_ascii(e))
                .transpose()?
                .unwrap_or_default();
            if idx == 0 {
                raw_description = description.clone();
                // Aperio embeds the slide's ICC profile in the base IFD.
                icc = ifd
                    .get(tags::INTER_COLOR_PROFILE)
                    .map(|e| reader.entry_profile(e))
                    .transpose()?;
            }

            let inner = decoder(&source, &reader, ifd)?;
            if inner.tiled() {
                levels.push(inner);
            } else {
                let name = classify_associated(&description, associated.len());
                let role = match name.as_str() {
                    "label" => ImageRole::Label,
                    "macro" => ImageRole::Macro,
                    _ => ImageRole::Thumbnail,
                };
                let desc = desc(role, Some(name), &inner.info, 1);
                associated.push(AssociatedPyramid { desc, level: Arc::new(AssociatedLevel::new(inner)) });
            }
        }

        levels.sort_by_key(|l| std::cmp::Reverse(l.info.width));
        let Some(top) = levels.first().map(|l| l.info.clone()) else {
            return Err(Error::InvalidFormat("SVS file has no tiled pyramid IFDs".into()));
        };
        for l in &mut levels {
            l.set_downsample(top.width as f64 / l.info.width as f64);
        }
        let main = MainPyramid {
            desc: desc(ImageRole::Pyramid, None, &top, levels.len()),
            levels: levels.into_iter().map(|l| Arc::new(Level::new(l))).collect(),
            icc,
        };

        let properties = build_properties(&raw_description);

        Ok(Scan {
            source,
            total_ifds: ifds.len(),
            main,
            associated,
            properties,
            raw_description,
            path: None,
        })
    }

    /// Raw `ImageDescription` tag of the base-level IFD, as written by the scanner.
    pub fn raw_description(&self) -> &str {
        &self.raw_description
    }

    /// Total number of TIFF IFDs in the file (pyramid + associated).
    pub fn ifd_count(&self) -> usize {
        self.total_ifds
    }

    /// Size of the underlying source, in bytes.
    pub fn file_len(&self) -> u64 {
        self.source.len()
    }
}

impl Scan {
    /// This parse, as the user-facing [`petunia_core::Scan`].
    ///
    /// This borrows rather than consumes. Every level is an `Arc`, so the call
    /// is a handful of refcount bumps and the reader-specific accessors above
    /// stay usable afterwards.
    pub fn to_scan(&self) -> petunia_core::Scan {
        let mut images = Vec::with_capacity(1 + self.associated.len());
        images.push(ImageParts {
            desc: self.main.desc.clone(),
            levels: self
                .main
                .levels
                .iter()
                .map(|l| Arc::clone(l) as Arc<dyn petunia_core::LevelBackend>)
                .collect(),
            channels: Vec::new(),
            icc_profile: self.main.icc.clone(),
            default_plane: self.main.desc.middle_plane(),
        });
        for a in &self.associated {
            images.push(ImageParts {
                desc: a.desc.clone(),
                levels: vec![Arc::clone(&a.level) as Arc<dyn petunia_core::LevelBackend>],
                channels: Vec::new(),
                icc_profile: None,
                default_plane: a.desc.middle_plane(),
            });
        }
        let scan = petunia_core::Scan::from_parts(images, self.properties.clone(), 0);
        match self.path.clone() {
            Some(path) => scan.with_annotations(move || crate::annotations::beside(&path)),
            None => scan,
        }
    }
}

/// The image of `levels` levels whose first is `info`.
fn desc(role: ImageRole, name: Option<String>, info: &LevelInfo, levels: usize) -> ImageDesc {
    ImageDesc {
        role,
        name,
        base_dimensions: (info.width, info.height),
        level_count: levels,
        sample_type: info.sample_type,
        channel_storage: info.channel_storage,
        photometric: info.photometric,
        axes: info.axes,
    }
}

/// Classify a non-tiled IFD's role from its `ImageDescription`.
fn classify_associated(description: &str, seen: usize) -> String {
    let d = description.to_lowercase();
    if d.contains("label") {
        "label".into()
    } else if d.contains("macro") {
        "macro".into()
    } else if d.contains("thumbnail") {
        "thumbnail".into()
    } else {
        match seen {
            0 => "thumbnail".into(),
            _ => format!("associated_{seen}"),
        }
    }
}

/// Lift Aperio's `ImageDescription` payload into the shared [`Metadata`] bag.
fn build_properties(description: &str) -> Metadata {
    let parsed = Parsed::from_description(description);
    let mut p = Metadata::new();

    p.insert(metadata::VENDOR, "aperio");
    if let Some(v) = parsed.get("MPP").and_then(|s| s.parse::<f64>().ok()) {
        p.insert(metadata::MPP_X, v.to_string());
        p.insert(metadata::MPP_Y, v.to_string());
    }
    if let Some(v) = parsed.get("AppMag") {
        p.insert(metadata::OBJECTIVE_POWER, v.to_string());
    }
    if !parsed.comment.is_empty() {
        p.insert(metadata::COMMENT, &parsed.comment);
    }

    if !parsed.header.is_empty() {
        p.insert("aperio.header", &parsed.header);
    }
    for (k, v) in &parsed.fields {
        p.insert(format!("aperio.{k}"), v.clone());
    }

    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use petunia_core::MemSource;

    /// Every one of these is a byte sequence a corrupt or misnamed file could
    /// hand the reader, and none may panic.
    ///
    /// Doubles as the coverage for [`Scan::from_source`], which needs no
    /// fixture on disk.
    #[test]
    fn malformed_sources_error_rather_than_panic() {
        let cases: [(&str, Vec<u8>); 6] = [
            ("empty", Vec::new()),
            ("shorter than a tiff header", b"II*\0".to_vec()),
            ("bad byte order marker", b"XX*\0\0\0\0\x08".to_vec()),
            ("bad magic", b"II\x63\0\0\0\0\x08".to_vec()),
            // Classic TIFF whose first-IFD offset points past end of file.
            ("ifd offset past eof", b"II*\0\xff\xff\xff\x7f".to_vec()),
            // BigTIFF magic but the 16-byte header is truncated.
            ("bigtiff header truncated", b"II+\0\x08\0\0\0".to_vec()),
        ];
        for (name, bytes) in cases {
            let source = Arc::new(MemSource::new(bytes));
            assert!(
                Scan::from_source(source).is_err(),
                "{name} should be an error"
            );
        }
    }
}
