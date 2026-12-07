// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! [`Scan`], the opened NDPI whole-slide image.

use std::path::Path;
use std::sync::Arc;

use petunia_core::{
    ChannelStorage, Error, ImageDesc, ImageRole, Metadata, Note, Photometric, Result,
};

use petunia_core::source::open_file;
use petunia_core::Source;

use petunia_core::ImageParts;
use crate::hamamatsu;
use crate::level::Level;
use crate::tiff::{tags, Ifd, ParsedIfd, TiffReader};

/// An opened Hamamatsu NDPI whole-slide image.
///
/// One [`petunia_core::Scan`] holding the main JPEG-strip pyramid as `images()[0]`
/// plus role-tagged macro / map / label associated images.
pub struct Scan {
    source: Arc<dyn Source>,
    #[allow(dead_code)]
    reader: TiffReader,
    ifds: Vec<Ifd>,
    parsed: Vec<ParsedIfd>,
    main: MainPyramid,
    associated: Vec<AssociatedPyramid>,
    properties: Metadata,
    /// What opening did instead of failing, handed to the caller through
    /// [`petunia_core::Scan::notes`].
    notes: Vec<Note>,
}

struct MainPyramid {
    desc: ImageDesc,
    levels: Vec<Arc<Level>>,
    /// Embedded ICC colour profile (TIFF tag 34675), when the base IFD carries
    /// one.
    ///
    /// `None` for NDPI files that record no profile.
    icc: Option<Vec<u8>>,
}

struct AssociatedPyramid {
    desc: ImageDesc,
    level: Arc<Level>,
}

impl Scan {
    /// Open and parse an NDPI file from disk.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::from_source(open_file(path.as_ref())?)
    }

    /// Parse an NDPI slide over an already-open [`Source`], such as an
    /// in-memory buffer, positioned file reads, or another byte-range provider.
    ///
    /// [`Scan::open`] is this over the file ([`open_file`]).
    pub fn from_source(source: Arc<dyn Source>) -> Result<Self> {
        let (reader, ifds) = TiffReader::from_source(Arc::clone(&source))?;
        let parsed = reader.parse_ifds(&ifds)?;
        let mut properties = hamamatsu::build_properties(&parsed);

        let mut levels: Vec<Level> = Vec::new();
        let mut associated_meta: Vec<(String, &ParsedIfd)> = Vec::new();
        for (idx, p) in parsed.iter().enumerate() {
            if p.is_pyramid_level() {
                match Level::from_parsed(Arc::clone(&source), p) {
                    Ok(level) => levels.push(level),
                    Err(e) => {
                        // A pyramid IFD that won't parse into a Level is dropped
                        // so the rest of the pyramid stays usable, but record why
                        // under an inspectable property instead of printing to the
                        // process's stderr (a library must not write there).
                        properties.insert(
                            format!("petunia.ndpi.skipped_ifd{idx}"),
                            format!("{}x{}: {e}", p.width, p.height),
                        );
                    }
                }
            } else {
                let name = classify_associated(p);
                associated_meta.push((name, p));
            }
        }
        if levels.is_empty() {
            return Err(Error::InvalidFormat(
                "no readable pyramid levels in ndpi file".into(),
            ));
        }
        levels.sort_by_key(|l| std::cmp::Reverse(l.info().width));
        if let Some(base_w) = levels.first().map(|l| l.info().width as f64) {
            for l in &mut levels {
                l.set_downsample(base_w / l.info().width as f64);
            }
        }

        // Shared only once every level's downsample is final (see 5.1: this
        // fixup is why wrapping at push time does not work).
        let levels: Vec<Arc<Level>> = levels.into_iter().map(Arc::new).collect();
        let top = levels.first().expect("just checked non-empty");
        let main_desc = ImageDesc {
            role: ImageRole::Pyramid,
            name: None,
            base_dimensions: (top.info().width, top.info().height),
            level_count: levels.len(),
            sample_type: top.info().sample_type,
            channel_storage: top.info().channel_storage,
            photometric: top.info().photometric,
            axes: top.info().axes,
        };

        let mut image_descs: Vec<ImageDesc> = Vec::with_capacity(1 + associated_meta.len());
        image_descs.push(main_desc.clone());

        let mut associated: Vec<AssociatedPyramid> = Vec::with_capacity(associated_meta.len());
        let mut notes = Vec::new();
        for (name, parsed_ifd) in &associated_meta {
            let role = match name.as_str() {
                "label" => ImageRole::Label,
                "macro" => ImageRole::Macro,
                "thumbnail" => ImageRole::Thumbnail,
                "map" => ImageRole::Macro, // NDPI "map" is a macro-style overview
                _ => ImageRole::Thumbnail,
            };
            // An associated image that will not open is left out rather than
            // failing the slide, and the caller is told: the main pyramid is
            // still readable, and a missing macro is worth knowing about.
            let level = match Level::from_parsed(Arc::clone(&source), parsed_ifd) {
                Ok(l) => l,
                Err(e) => {
                    notes.push(Note::material(format!(
                        "Skipping the NDPI associated image {name:?} ({}x{}): {e}",
                        parsed_ifd.width, parsed_ifd.height
                    )));
                    continue;
                }
            };
            let desc = ImageDesc {
                role,
                name: Some(name.clone()),
                base_dimensions: (level.info().width, level.info().height),
                level_count: 1,
                sample_type: level.info().sample_type,
                channel_storage: ChannelStorage::Interleaved,
                photometric: Photometric::from_samples(level.info().axes.c.size),
                axes: level.info().axes,
            };
            image_descs.push(desc.clone());
            associated.push(AssociatedPyramid { desc, level: Arc::new(level) });
        }

        // Extract the embedded ICC colour profile (TIFF tag 34675,
        // InterColorProfile) from the base full-resolution IFD - the
        // pyramid level with the largest width. `parsed` and `ifds` share
        // an index, so the widest pyramid IFD gives the base level's tag
        // entry. NDPI's unusual layout (base strip in the low 4 GiB block
        // while its IFD sits high) is already handled by `entry_bytes`,
        // which follows the reconstructed out-of-line offset. Fall back to
        // the first IFD carrying the tag if the chosen base IFD lacks it.
        let base_ifd_idx = parsed
            .iter()
            .enumerate()
            .filter(|(_, p)| p.is_pyramid_level())
            .max_by_key(|(_, p)| p.width)
            .map(|(i, _)| i);
        let icc: Option<Vec<u8>> = base_ifd_idx
            .and_then(|i| ifds[i].get(tags::INTER_COLOR_PROFILE))
            .or_else(|| ifds.iter().find_map(|ifd| ifd.get(tags::INTER_COLOR_PROFILE)))
            .map(|e| reader.entry_bytes(e))
            .transpose()?;

        let main = MainPyramid { desc: main_desc, levels, icc };

        Ok(Scan {
            source,
            reader,
            ifds,
            parsed,
            main,
            associated,
            properties,
            notes,
        })
    }

    /// Total number of TIFF IFDs in the file (pyramid + associated).
    pub fn ifd_count(&self) -> usize {
        self.ifds.len()
    }

    /// Parsed per-IFD view, holding reconstructed strip offsets, geometry and
    /// Hamamatsu private tags in file order.
    pub fn parsed_ifds(&self) -> &[ParsedIfd] {
        &self.parsed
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
    /// is a handful of refcount bumps and the reader's own accessors stay
    /// usable.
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
            icc_profile: self.main.icc.clone().map(Into::into),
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
        petunia_core::Scan::from_parts(images, self.properties.clone(), 0)
            .with_notes(self.notes.clone())
    }
}

/// Classify a non-pyramid IFD into an associated-image name.
///
/// NDPI's `NDPI_SourceLens` value (tag 65421) settles it, where `-1.0` means
/// macro and `-2.0` means map. Anything else without a positive source lens
/// falls back to a description-string sniff for label and thumbnail hints,
/// defaulting to "label".
fn classify_associated(p: &ParsedIfd) -> String {
    match p.source_lens {
        Some(v) if (v + 1.0).abs() < 1e-6 => "macro".into(),
        Some(v) if (v + 2.0).abs() < 1e-6 => "map".into(),
        _ => {
            if let Some(desc) = p.image_description.as_deref() {
                let d = desc.to_lowercase();
                if d.contains("label") {
                    return "label".into();
                }
                if d.contains("thumbnail") {
                    return "thumbnail".into();
                }
                if d.contains("macro") {
                    return "macro".into();
                }
            }
            "label".into()
        }
    }
}
