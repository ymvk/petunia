// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The [`Writer`] implementation for `.zarr`, `.ome.zarr` and `.ozx`.
//!
//! This layer turns a whole [`petunia_core::Scan`] into a store. It sits on top
//! of [`super::stream`], which fills one array's chunk grid from a `produce`
//! closure and has no idea what an image or a role is.
//!
//! # Multiple images in one store
//!
//! A slide is rarely one image. Most carry a label and a macro, and some carry
//! several pyramids. Every planned image is written, because writing only the
//! default one drops the rest with no record anywhere that it did.
//!
//! The first planned image owns the store root and its levels keep the plain
//! dataset paths `0`, `1` and so on. Every other image lives under a slot
//! sub-path such as `label/0`, and the root group's `multiscales` list gains
//! one entry per image. So a single-image conversion produces the plain
//! single-image store, and a reader that consults only the first `multiscales`
//! entry reads the slide rather than its barcode.
//!
//! Each slot is also a group of its own, with no attributes. Zarr v3 has no
//! implicit groups, so a slot without its own `zarr.json` would hide its levels
//! from anything that walks the hierarchy rather than following `multiscales`.
//!
//! # What each image carries
//!
//! Name, channels, photometric interpretation and ICC profile are per-image and
//! come from that image's own [`petunia_core::Image`]. The physical pixel size
//! does not. Metadata are scan-level and describe the main pyramid, so
//! stamping them on a macro image, whose pixels are hundreds of times larger,
//! would be a confident lie. Non-default images therefore get relative level
//! scales and no unit, which is how NGFF expresses an unknown scale.

use std::path::Path;
use std::sync::Arc;

use petunia_core::{
    Error, LevelSource, MetadataDetail, Note, Result, WriteOptions, WriteReport, Writer,
};
use petunia_zarr::{ArrayWriter, DirStore, WritableStore};

use super::stream::{downsample_prev_region, open_fs_store, stream_into_array, tmp_store_dir};
use super::{
    DownsampleInfo, DownsampleMethod, EncodeOptions, NgffWriteVersion, OmeMeta, StreamShape,
    VolAxes, WrittenImage, build_level_array,
};

/// The Zarr-shaped output to author, of the three available.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZarrTarget {
    /// A single Zarr v3 array, no OME group.
    ///
    /// One image, one level.
    Zarr,
    /// An OME-NGFF v0.5 directory hierarchy.
    OmeZarr,
    /// The same content packed into a single ZIP archive per OME-NGFF RFC-9.
    Ozx,
}

impl ZarrTarget {
    /// Infer the target from a destination path's extension.
    ///
    /// `None` when the path names something this writer does not author.
    pub fn infer_from_path(p: &Path) -> Option<Self> {
        let s = p.to_string_lossy().to_ascii_lowercase();
        if s.ends_with(".ozx") {
            Some(ZarrTarget::Ozx)
        } else if s.ends_with(".ome.zarr") || s.ends_with(".ome.zarr/") {
            Some(ZarrTarget::OmeZarr)
        } else if s.ends_with(".zarr") || s.ends_with(".zarr/") {
            Some(ZarrTarget::Zarr)
        } else {
            None
        }
    }
}

/// The [`Writer`] for petunia's Zarr-family outputs.
///
/// Holds the [`EncodeOptions`] settings (chunk shape, sharding, codec and
/// checksum) because those have no meaning outside Zarr. The
/// format-independent half of a conversion arrives per call as
/// [`WriteOptions`].
#[derive(Debug, Clone)]
pub struct OmeZarrWriter {
    target: ZarrTarget,
    encode: EncodeOptions,
    version: NgffWriteVersion,
    labels: Vec<super::LabelSpec>,
}

impl OmeZarrWriter {
    pub fn new(target: ZarrTarget) -> Self {
        OmeZarrWriter {
            target,
            encode: EncodeOptions::default(),
            version: NgffWriteVersion::default(),
            labels: Vec::new(),
        }
    }

    /// Infer the target from `dst`'s extension.
    ///
    /// `None` when the path is not one of `.zarr` / `.ome.zarr` / `.ozx`.
    pub fn for_path(dst: &Path) -> Option<Self> {
        ZarrTarget::infer_from_path(dst).map(Self::new)
    }

    #[must_use]
    pub fn with_encoding(mut self, encode: EncodeOptions) -> Self {
        self.encode = encode;
        self
    }

    /// Author a specific OME-NGFF revision.
    ///
    /// Defaults to [`NgffWriteVersion::V05`]; see that type for why the 0.6
    /// draft is opt-in rather than the newest-wins default.
    #[must_use]
    pub fn with_ngff_version(mut self, version: NgffWriteVersion) -> Self {
        self.version = version;
        self
    }

    /// Author these segmentation masks into `labels/` in the same pass.
    ///
    /// Named up front rather than added afterwards, which is what lets a mask
    /// ride in a `.ozx`. An archive is written once through a write-only store
    /// and cannot be appended to, so [`super::write_labels`] refuses one. A
    /// label the writer knows about before the pass starts has no such
    /// problem, and `.ozx` is the format a mask most needs to travel with.
    ///
    /// Ignored for a bare `.zarr`, which is one array and has no group to hang
    /// a `labels/` index off.
    #[must_use]
    pub fn with_labels(mut self, labels: Vec<super::LabelSpec>) -> Self {
        self.labels = labels;
        self
    }

    pub fn target(&self) -> ZarrTarget {
        self.target
    }

    pub fn ngff_version(&self) -> NgffWriteVersion {
        self.version
    }
}

impl Writer for OmeZarrWriter {
    fn name(&self) -> &'static str {
        match self.target {
            ZarrTarget::Zarr => "zarr",
            ZarrTarget::OmeZarr => "ome-zarr",
            ZarrTarget::Ozx => "ozx",
        }
    }

    fn write(
        &self,
        src: &petunia_core::Scan,
        dst: &Path,
        opts: &WriteOptions,
    ) -> Result<WriteReport> {
        petunia_core::write_staged(dst, |staged| self.write_to(src, staged, opts))
    }
}

impl OmeZarrWriter {
    /// The write itself, into the staging path [`Writer::write`] hands it.
    fn write_to(
        &self,
        src: &petunia_core::Scan,
        dst: &Path,
        opts: &WriteOptions,
    ) -> Result<WriteReport> {
        let plans = petunia_core::plan(src, opts)?;
        let slots = petunia_core::slots(&plans);
        let threads = opts
            .threads
            .unwrap_or_else(petunia_core::concurrency::inner_parallelism)
            .max(1);

        let mut report = WriteReport::default();
        match self.target {
            ZarrTarget::Zarr => {
                if !self.labels.is_empty() {
                    report.notes.push(Note::material(format!(
                        "Dropping {}: a `.zarr` holds one array; write `.ome.zarr` or \
                         `.ozx` to keep them",
                        count(self.labels.len(), "label group", "label groups")
                    )));
                }
                report
                    .notes
                    .extend(self.write_bare_array(src, dst, &plans, opts, threads)?);
            }
            ZarrTarget::OmeZarr => {
                let store = open_fs_store(dst)?;
                report.notes.extend(write_container_into_store(
                    store.clone(),
                    "",
                    src,
                    &plans,
                    &slots,
                    &self.encode,
                    opts.detail,
                    self.version,
                    threads,
                    None,
                )?);
                report.notes.extend(self.write_labels_beside(store, opts)?);
            }
            ZarrTarget::Ozx => {
                report
                    .notes
                    .extend(self.write_ozx(src, dst, &plans, &slots, opts, threads)?);
            }
        }
        Ok(report)
    }
}

/// `n` and the noun that agrees with it.
fn count(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

impl OmeZarrWriter {
    /// A bare Zarr array holds exactly one array, so it holds exactly one image
    /// at one level.
    ///
    /// Anything else the request asked for comes back as a material note
    /// rather than being dropped in silence.
    fn write_bare_array(
        &self,
        src: &petunia_core::Scan,
        dst: &Path,
        plans: &[petunia_core::ImagePlan],
        opts: &WriteOptions,
        threads: usize,
    ) -> Result<Vec<Note>> {
        let mut notes = Vec::new();
        if plans.len() > 1 {
            notes.push(Note::material(format!(
                "Writing image {} only and dropping {}: a `.zarr` holds one array; \
                 write `.ome.zarr` or `.ozx` to keep them",
                plans[0].index,
                count(plans.len() - 1, "other image", "other images")
            )));
        }
        let plan = &plans[0];
        if plan.levels.len() > 1 {
            notes.push(Note::material(format!(
                "Writing level 0 only and dropping {}: a `.zarr` holds one array; \
                 write `.ome.zarr` or `.ozx` for a pyramid",
                count(plan.levels.len() - 1, "pyramid level", "pyramid levels")
            )));
        }
        let pyramid = image_of(src, plan.index)?;
        let meta = image_meta(src, pyramid, plan, opts.detail, self.version, true);
        let shape = StreamShape::from(plan.level0().shape);
        let source_level = match plan.level0().from {
            LevelSource::Source(k) => k,
            // Level 0 of any plan reads from the source; a rebuild only
            // synthesises levels below it.
            LevelSource::Downsample { .. } => 0,
        };
        let produce = |_l: usize,
                       t: (u32, u32),
                       c: (u32, u32),
                       z: (u32, u32),
                       y: (u32, u32),
                       x: (u32, u32)|
         -> Result<Vec<u8>> {
            read_chunk(pyramid, source_level, t, c, z, y, x)
        };
        super::stream::write_zarr_streaming(
            dst,
            &shape,
            produce,
            &self.encode,
            Some(&meta),
            threads,
        )?;
        Ok(notes)
    }

    /// Author [`OmeZarrWriter::with_labels`]'s masks into `store`, if any.
    ///
    /// Called once the image's own arrays and group document are in place, so
    /// the `labels/` subtree lands beside a store that is already complete.
    fn write_labels_beside(&self, store: Arc<dyn WritableStore>, opts: &WriteOptions) -> Result<Vec<Note>> {
        if self.labels.is_empty() {
            return Ok(Vec::new());
        }
        super::labels::write_labels_into_store(store, "", &self.labels, &self.encode, opts)
    }

    /// `.ozx` is written in a single pass when it can be, with a write-only
    /// ZIP store appending each chunk's compressed bytes as the codec emits
    /// them.
    ///
    /// A rebuild cascade cannot use that store, because it reads each level
    /// back to produce the next one, and a write-only archive has nothing to
    /// read. Those go through a temporary filesystem store and are repacked.
    /// The condition is whether any planned level downsamples, rather than
    /// whether the caller asked for Rebuild, because the plan is what knows.
    fn write_ozx(
        &self,
        src: &petunia_core::Scan,
        dst: &Path,
        plans: &[petunia_core::ImagePlan],
        slots: &[Option<String>],
        opts: &WriteOptions,
        threads: usize,
    ) -> Result<Vec<Note>> {
        let rebuilds = |plans: &[petunia_core::ImagePlan]| {
            plans.iter().any(|p| p.levels.iter().any(|l| matches!(l.from, LevelSource::Downsample { .. })))
        };
        // The labels are planned on their own, each from its source, and a
        // label level that is rebuilt reads the one above it back just as an
        // image level does: an image whose levels are all copied does not
        // spare them the store that can be read.
        let mut needs_readback = rebuilds(plans);
        for spec in &self.labels {
            needs_readback = needs_readback || rebuilds(&petunia_core::plan(&spec.source, opts)?);
        }
        if !needs_readback {
            let store = super::ozx_pack::ZipWritingStore::create(dst)?;
            let mut notes = write_container_into_store(
                store.clone(),
                "",
                src,
                plans,
                slots,
                &self.encode,
                opts.detail,
                self.version,
                threads,
                None,
            )?;
            notes.extend(self.write_labels_beside(store.clone(), opts)?);
            store.finalize()?;
            return Ok(notes);
        }

        let tmp_dir = tmp_store_dir(dst);
        std::fs::create_dir_all(&tmp_dir).map_err(|e| {
            Error::Io(std::io::Error::other(format!(
                "ozx: create temp store {}: {e}",
                tmp_dir.display()
            )))
        })?;
        let store = Arc::new(DirStore::new(&tmp_dir));
        let res = (|| {
            let mut notes = write_container_into_store(
                store.clone(),
                "",
                src,
                plans,
                slots,
                &self.encode,
                opts.detail,
                self.version,
                threads,
                None,
            )?;
            notes.extend(self.write_labels_beside(store.clone(), opts)?);
            super::pack_to_ozx(dst, store.as_ref())?;
            Ok(notes)
        })();
        let _ = std::fs::remove_dir_all(&tmp_dir);
        res
    }
}

/// Author every planned image into `store` under `root`, then write the group
/// metadata describing all of them.
///
/// `root` is `""` for a store whose root *is* the image group, and a path like
/// `"/A/1/0"` for one field of an HCS plate. Everything below is relative to
/// it, so the plate writer reuses this whole path rather than reimplementing
/// level streaming per field.
/// `label` is the `image-label` block when this group is a segmentation mask,
/// and is written into the same group document as the `multiscales` beside it.
/// It arrives here rather than being spliced in afterwards because `.ozx` is a
/// write-only store. An archive cannot be read back and rewritten, and a mask
/// named before the pass starts does not need to be.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_container_into_store(
    store: Arc<dyn WritableStore>,
    root: &str,
    src: &petunia_core::Scan,
    plans: &[petunia_core::ImagePlan],
    slots: &[Option<String>],
    encode: &EncodeOptions,
    detail: MetadataDetail,
    version: NgffWriteVersion,
    threads: usize,
    label: Option<&crate::model::label::ImageLabel>,
) -> Result<Vec<Note>> {
    let mut written: Vec<WrittenImage> = Vec::with_capacity(plans.len());
    for (pi, plan) in plans.iter().enumerate() {
        let pyramid = image_of(src, plan.index)?;
        let slot = slots.get(pi).and_then(Option::as_deref);
        if let Some(s) = slot {
            // The slot's own group node; see the module docs.
            super::write_group(store.clone(), &format!("{root}/{s}"), serde_json::Map::new())?;
        }
        let paths: Vec<String> = (0..plan.levels.len())
            .map(|j| match slot {
                Some(s) => format!("{s}/{j}"),
                None => j.to_string(),
            })
            .collect();
        let axes = write_image_levels(store.clone(), root, pyramid, plan, &paths, encode, threads)?;
        written.push(WrittenImage {
            axes,
            paths,
            meta: image_meta(src, pyramid, plan, detail, version, pi == 0),
            role: plan.role,
            sample_type: plan.level0().shape.sample_type,
        });
    }
    let head = image_of(src, plans[0].index)?;
    let root_meta = image_meta(src, head, &plans[0], detail, version, true);
    let group_path = if root.is_empty() { "/" } else { root };
    super::write_group_metadata(store, group_path, &written, &root_meta, label)
}

/// Stream every output level of one image, returning its per-level axes.
///
/// Levels are written in order because a synthesised level reads the one above
/// back out of the store, and the cascade is what keeps a rebuild's working
/// set at `factor x chunk` instead of `chunk x factor^i`.
#[allow(clippy::too_many_arguments)]
fn write_image_levels(
    store: Arc<dyn WritableStore>,
    root: &str,
    pyramid: &petunia_core::Image,
    plan: &petunia_core::ImagePlan,
    paths: &[String],
    encode: &EncodeOptions,
    threads: usize,
) -> Result<Vec<VolAxes>> {
    let sample_type = plan.level0().shape.sample_type;
    let mut axes: Vec<VolAxes> = Vec::with_capacity(plan.levels.len());
    let mut prev: Option<(ArrayWriter, VolAxes)> = None;

    for (j, level) in plan.levels.iter().enumerate() {
        let ax = VolAxes::from_stream(&StreamShape::from(level.shape));
        let (array, arr_shape, chunk_shape) = build_level_array(
            store.clone(),
            &format!("{root}/{}", paths[j]),
            ax,
            sample_type,
            encode,
            None,
        )?;
        match level.from {
            LevelSource::Source(k) => {
                let produce = |_l: usize,
                               t: (u32, u32),
                               c: (u32, u32),
                               z: (u32, u32),
                               y: (u32, u32),
                               x: (u32, u32)|
                 -> Result<Vec<u8>> {
                    read_chunk(pyramid, k, t, c, z, y, x)
                };
                stream_into_array(&array, &arr_shape, &chunk_shape, ax, j, &produce, threads)?;
            }
            LevelSource::Downsample { factors, method } => {
                let (prev_array, prev_ax) = prev.as_ref().ok_or_else(|| {
                    Error::InvalidFormat("write: a downsampled level has no level above it".into())
                })?;
                let prev_ax = *prev_ax;
                let method = to_downsample_method(method);
                let produce = |_l: usize,
                               t: (u32, u32),
                               c: (u32, u32),
                               z: (u32, u32),
                               y: (u32, u32),
                               x: (u32, u32)|
                 -> Result<Vec<u8>> {
                    downsample_prev_region(
                        prev_array,
                        prev_ax,
                        factors,
                        method,
                        sample_type,
                        t,
                        c,
                        z,
                        y,
                        x,
                    )
                };
                stream_into_array(&array, &arr_shape, &chunk_shape, ax, j, &produce, threads)?;
            }
        }
        axes.push(ax);
        prev = Some((array, ax));
    }
    Ok(axes)
}

fn to_downsample_method(m: petunia_core::Downsample) -> DownsampleMethod {
    match m {
        petunia_core::Downsample::Area => DownsampleMethod::Area,
        petunia_core::Downsample::Point => DownsampleMethod::Point,
    }
}

fn image_of(src: &petunia_core::Scan, idx: usize) -> Result<&petunia_core::Image> {
    src.image(idx).ok_or(Error::OutOfBounds {
        axis: "image",
        index: idx as u32,
        bound: src.images().len() as u32,
    })
}

/// One chunk of one level, planar, as the encoder wants it.
///
/// The streaming read the conversion path is built on. It is planar because
/// zarr chunks are planar, and `Array::to_layout` is a no-op when the level
/// already serves that, which is what keeps zarr-to-zarr at zero transposes
/// (perf guardrail 4). `NdSelection` is what makes the `t` / `z` ranges
/// expressible at all; before it, this could not be written against the new
/// surface.
fn read_chunk(
    image: &petunia_core::Image,
    level: usize,
    t: (u32, u32),
    c: (u32, u32),
    z: (u32, u32),
    y: (u32, u32),
    x: (u32, u32),
) -> Result<Vec<u8>> {
    // The writer walks the *source level's* own grid, so the level-local rect
    // is projected back into slide space for `Region`, which is level-0 by
    // definition. `level_to_base` is the exact integer inverse of the mapping
    // `Region` applies on the way in, so the round trip is lossless at the
    // edges that matter.
    let (lw, lh) = image.level_dimensions(level).ok_or(Error::OutOfBounds {
        axis: "level",
        index: level as u32,
        bound: image.level_count() as u32,
    })?;
    let (bw, bh) = image.dimensions();
    let sx0 = petunia_core::level_to_base(x.0, lw, bw);
    let sx1 = petunia_core::level_to_base(x.1, lw, bw);
    let sy0 = petunia_core::level_to_base(y.0, lh, bh);
    let sy1 = petunia_core::level_to_base(y.1, lh, bh);
    Ok(image
        .read(
            petunia_core::Region::at(sx0, sy0)
                .to(sx1, sy1)
                .level(level)
                .t(t.0..t.1)
                .z(z.0..z.1)
                .c(c.0..c.1)
                .planar(),
        )?
    .into_vec())
}

/// Assemble the NGFF metadata for one planned image.
///
/// `is_default` gates the physical pixel size; see the module docs for why a
/// macro image does not inherit the slide's.
fn image_meta(
    src: &petunia_core::Scan,
    pyramid: &petunia_core::Image,
    plan: &petunia_core::ImagePlan,
    detail: MetadataDetail,
    version: NgffWriteVersion,
    is_default: bool,
) -> OmeMeta {
    let meta = src.metadata();
    let desc = pyramid.desc();

    let physical_size_um = if is_default {
        // Fall back to whichever axis is known when only one mpp is reported.
        match (meta.mpp_y(), meta.mpp_x()) {
            (Some(y), Some(x)) => Some([y, x]),
            (Some(y), None) => Some([y, y]),
            (None, Some(x)) => Some([x, x]),
            (None, None) => None,
        }
    } else {
        None
    };
    // Focal-plane spacing, only meaningful when this image actually has a Z
    // axis. A single-plane image with a stray mpp_z would otherwise declare a
    // z scale on an axis the writer never emits.
    let physical_size_z_um = if is_default && desc.axes.z.size > 1 {
        meta.mpp_z()
    } else {
        None
    };
    // The property bag is the container's, so it belongs to the main image. On
    // an associated image it would claim the slide's vendor headers describe a
    // barcode photo.
    let source_properties: Vec<(String, String)> =
        if detail == MetadataDetail::Minimal || !is_default {
            Vec::new()
        } else {
            meta
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect()
        };

    OmeMeta {
        detail,
        ngff_version: version,
        downsample: Some(plan_downsample(plan)),
        name: plan.name.clone().or_else(|| desc.name.clone()),
        physical_size_um,
        physical_size_z_um,
        channels: pyramid.channel_info().to_vec(),
        photometric: Some(desc.photometric),
        source_properties,
        icc_profile: pyramid.icc_profile().map(<[u8]>::to_vec),
    }
}

/// Describe how *this plan* produces its levels, for the strict profile's
/// `type` / `metadata`.
///
/// Read off the plan rather than off the writer's options, because the plan is
/// what ran. There are three answers, and the first two are why this reports
/// more than the configured method.
///
/// * One level, where nothing was downsampled.
/// * Every lower level copied from the source's own pyramid, where petunia did
///   not compute those pixels and does not know what did.
/// * Levels petunia resampled, giving the method and the per-axis factors it
///   used.
///
/// A mixed plan (some levels copied, some synthesised) reports the resampler,
/// since that is the method that produced the levels the field is about. NGFF
/// has one `type` per multiscales, not one per dataset, so there is no shape in
/// which a mixed plan can be described exactly.
fn plan_downsample(plan: &petunia_core::ImagePlan) -> DownsampleInfo {
    if plan.levels.len() < 2 {
        return DownsampleInfo::none();
    }
    plan.levels
        .iter()
        .find_map(|l| match l.from {
            // `(fy, fx)` in the plan; the NGFF field records them as the
            // per-axis list the resampler was actually run with.
            LevelSource::Downsample { factors, method } => Some(DownsampleInfo::resampled(
                to_downsample_method(method),
                &[factors.0 as u64, factors.1 as u64],
            )),
            LevelSource::Source(_) => None,
        })
        .unwrap_or_else(DownsampleInfo::copied)
}

impl From<petunia_core::LevelShape> for StreamShape {
    fn from(s: petunia_core::LevelShape) -> Self {
        StreamShape {
            timepoints: s.timepoints,
            channels: s.channels,
            depth: s.depth,
            height: s.height,
            width: s.width,
            sample_type: s.sample_type,
        }
    }
}
