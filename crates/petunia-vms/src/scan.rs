// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! [`Scan`] for VMS slides.
//!
//! It builds a two-level main pyramid, a `BaseLevel` plus an optional
//! `MapLevel`, and a role-tagged macro associated image.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use petunia_core::cache::Releasable;
use petunia_core::{Array, Axes, ChannelStorage, ImageDesc, ImageRole, LevelInfo, Photometric, Metadata, SampleType};

use crate::error::{Error, Result};
use crate::grid::TileGrid;
use crate::level::{decode_macro, BaseLevel, MapLevel};
use crate::manifest::{parse_manifest_file, Manifest};


/// Top-level handle to a Hamamatsu VMS slide.
///
/// Builds a [`petunia_core::Scan`].
pub struct Scan {
    main: MainPyramid,
    macro_assoc: Option<MacroPyramid>,
    properties: Metadata,
}

struct MainPyramid {
    desc: ImageDesc,
    levels: Vec<Arc<dyn petunia_core::LevelBackend>>,
    /// Embedded ICC color profile reassembled from the base tile JPEG's APP2
    /// `ICC_PROFILE` segments, if present.
    ///
    /// VMS has no container-level ICC tag.
    icc: Option<Vec<u8>>,
}

struct MacroPyramid {
    desc: ImageDesc,
    level: Arc<MacroLevel>,
}

/// Lazy-decoded macro image level.
///
/// The on-disk file is a single JPEG, which the first read decodes and keeps
/// until the level is released.
struct MacroLevel {
    info: LevelInfo,
    path: PathBuf,
    cached: Releasable<Array>,
}

impl MacroLevel {
    fn new(path: PathBuf, width: u32, height: u32) -> Self {
        Self {
            info: LevelInfo {
                width,
                height,
                tile_width: width,
                tile_height: height,
                downsample: 1.0,
                sample_type: SampleType::U8,
                channel_storage: ChannelStorage::Interleaved,
                photometric: Photometric::Rgb,
                axes: Axes { c: petunia_core::AxisExtent::of(3), ..Axes::default() },
            },
            path,
            cached: Releasable::new(),
        }
    }

    fn decoded(&self) -> Result<Arc<Array>> {
        self.cached.get_or_try_init(|| decode_macro(&self.path))
    }
}

/// Native `LevelBackend`.
///
/// `decode` *is* this reader's decode, and it carries no axis checks. Core runs
/// those once against `LevelInfo::axes` above the trait.
impl petunia_core::LevelBackend for MacroLevel {
    fn info(&self) -> &petunia_core::LevelInfo {
        self.level_info()
    }

    fn decode(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
    ) -> petunia_core::Result<petunia_core::Array> {
        let c = sel.c;
        let (y, x) = ((rect.y0, rect.y1), (rect.x0, rect.x1));
        self.info.check_region((y.0, y.1), (x.0, x.1))?;
        let full = self.decoded()?;
        Ok(full.crop(x.0, y.0, x.1 - x.0, y.1 - y.0)?.select_channels(c.0, c.1)?.to_layout(layout))
    }

    fn release(&self) {
        self.cached.release();
    }
}

impl MacroLevel {
    pub(crate) fn level_info(&self) -> &LevelInfo {
        &self.info
    }

}

impl Scan {
    /// Open a VMS slide given the `.vms` manifest path.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let manifest = parse_manifest_file(path)?;
        let dir = path
            .parent()
            .ok_or_else(|| {
                Error::InvalidFormat(format!(
                    "VMS: {} has no parent directory",
                    path.display()
                ))
            })?
            .to_path_buf();
        Self::open_with_manifest(path, &dir, manifest)
    }

    fn open_with_manifest(
        manifest_path: &Path,
        dir: &Path,
        manifest: Manifest,
    ) -> Result<Self> {
        let grid = Arc::new(TileGrid::open(&manifest, dir)?);
        let base_width = grid.total_width();
        let base_height = grid.total_height();
        // Extract the embedded ICC profile (if any) from the base,
        // full-resolution level-0 image. VMS carries no container ICC
        // tag; the profile lives in the base tile JPEG's APP2 markers.
        // Header-only + best-effort: a decode hiccup must not fail open.
        let icc = grid
            .tile(0, 0)
            .and_then(|t| t.head().ok())
            .and_then(|b| crate::decode::extract_icc(&b));
        let hints = manifest.optimisation_file.as_ref().map(|name| dir.join(name));
        let base = Arc::new(BaseLevel::new(grid, hints));

        let mut levels: Vec<Arc<dyn petunia_core::LevelBackend>> = vec![base];
        if let Some(map_name) = manifest.map_file.as_ref() {
            let map_path = dir.join(map_name);
            let map = MapLevel::open(map_path, base_width, base_height)?;
            levels.push(Arc::new(map));
        }

        let main_desc = ImageDesc {
            role: ImageRole::Pyramid,
            name: None,
            base_dimensions: (base_width, base_height),
            level_count: levels.len(),
            sample_type: SampleType::U8,
            channel_storage: ChannelStorage::Interleaved,
            photometric: Photometric::Rgb,
            axes: Axes { c: petunia_core::AxisExtent::of(3), ..Axes::default() },
        };

        let mut image_descs: Vec<ImageDesc> = Vec::with_capacity(2);
        image_descs.push(main_desc.clone());

        let mut macro_assoc: Option<MacroPyramid> = None;
        if let Some(macro_name) = manifest.macro_image.as_ref() {
            let p = dir.join(macro_name);
            // Header-scan through the source to learn dimensions without
            // decoding.
            let source = petunia_core::source::open_file(&p).map_err(|e| {
                Error::InvalidFormat(format!(
                    "VMS macro {}: open failed: {e}",
                    p.display()
                ))
            })?;
            let info = crate::grid::header(source.as_ref()).map_err(|e| {
                Error::InvalidFormat(format!(
                    "VMS macro {}: header parse failed: {e}",
                    p.display()
                ))
            })?;
            let width = info.width as u32;
            let height = info.height as u32;
            let macro_level = MacroLevel::new(p, width, height);
            let desc = ImageDesc {
                role: ImageRole::Macro,
                name: Some("macro".into()),
                base_dimensions: (width, height),
                level_count: 1,
                sample_type: SampleType::U8,
                channel_storage: ChannelStorage::Interleaved,
                photometric: Photometric::Rgb,
                axes: Axes { c: petunia_core::AxisExtent::of(3), ..Axes::default() },
            };
            image_descs.push(desc.clone());
            macro_assoc = Some(MacroPyramid { desc, level: Arc::new(macro_level) });
        }

        let properties = build_properties(manifest_path, &manifest, base_width, base_height);

        Ok(Self {
            main: MainPyramid { desc: main_desc, levels, icc },
            macro_assoc,
            properties,
        })
    }
}

fn build_properties(
    manifest_path: &Path,
    manifest: &Manifest,
    base_width: u32,
    base_height: u32,
) -> Metadata {
    let mut meta = Metadata::new();
    meta.insert(petunia_core::metadata::VENDOR, "hamamatsu");
    meta.insert("vms.path", manifest_path.display().to_string());

    if let (Some(pw), w) = (manifest.physical_width_nm, base_width)
        && w > 0 {
            let mpp_x = pw as f64 / (1000.0 * w as f64);
            meta.insert(petunia_core::metadata::MPP_X, format!("{mpp_x}"));
        }
    if let (Some(ph), h) = (manifest.physical_height_nm, base_height)
        && h > 0 {
            let mpp_y = ph as f64 / (1000.0 * h as f64);
            meta.insert(petunia_core::metadata::MPP_Y, format!("{mpp_y}"));
        }
    if let Some(power) = manifest.source_lens {
        meta.insert(
            petunia_core::metadata::OBJECTIVE_POWER,
            format!("{power}"),
        );
    }

    for (k, v) in &manifest.extra {
        meta.insert(format!("hamamatsu.{k}"), v.clone());
    }
    meta
}

impl Scan {
    /// This parse, as the user-facing [`petunia_core::Scan`].
    pub fn to_scan(&self) -> petunia_core::Scan {
        let mut images = Vec::with_capacity(1 + usize::from(self.macro_assoc.is_some()));
        images.push(petunia_core::ImageParts {
            desc: self.main.desc.clone(),
            levels: self.main.levels.iter().map(Arc::clone).collect(),
            channels: Vec::new(),
            icc_profile: self.main.icc.clone().map(Into::into),
            default_plane: self.main.desc.middle_plane(),
        });
        if let Some(m) = &self.macro_assoc {
            images.push(petunia_core::ImageParts {
                desc: m.desc.clone(),
                levels: vec![Arc::clone(&m.level) as Arc<dyn petunia_core::LevelBackend>],
                channels: Vec::new(),
                icc_profile: None,
                default_plane: m.desc.middle_plane(),
            });
        }
        petunia_core::Scan::from_parts(images, self.properties.clone(), 0)
    }
}
