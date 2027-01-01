// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! [`Writer`], the write mirror of the [`Scan`](crate::Scan),
//! [`Image`](crate::Image) and [`LevelBackend`](crate::LevelBackend) read
//! stack.
//!
//! A reader turns a path into a `Scan`; a writer turns a `Scan` into a path.
//! The source of a conversion is therefore the value every reader already
//! produces. Any backend can write any other backend's output, and a synthetic
//! source is another `Scan`.
//!
//! Conversion pulls rather than pushes. Every output format here is chunked and
//! wants to choose its own chunk grid, so the writer walks that grid and asks
//! for exactly the region it is about to encode. A push-based sink would make
//! the caller guess the grid, and a wrong guess costs a full re-chunking pass
//! over the slide.
//!
//! This module owns four format-independent parts. They are which images to
//! author ([`ImageSelection`]), how the output pyramid relates to the source's
//! ([`LevelPolicy`]), how much metadata to carry ([`MetadataDetail`]), and the
//! [`ImagePlan`] those produce. [`plan`] computes it once, so no two backends
//! can disagree about what a policy means.
//!
//! Encoding knobs stay with the backend, because they do not generalise. A
//! compressor, shuffle mode and shard shape have no TIFF equivalent, and a
//! photometric tag and predictor have no chunked-array equivalent. A backend's
//! `Writer` impl holds its own encode options and takes only [`WriteOptions`]
//! per call.
//!
//! A write goes through [`write_staged`], so a destination only ever holds a
//! complete output.

use std::ffi::OsString;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::container::{ImageRole};
use crate::error::{Error, Result};
use crate::note::Note;
use crate::pixel::SampleType;

/// The images of a container a conversion authors.
///
/// The default is [`ImageSelection::All`], because a slide's label and macro
/// are part of the slide and dropping them makes a conversion lossy in a way
/// nothing in the output records. Backends that hold only one image resolve any
/// selection down to the default image and say so.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ImageSelection {
    /// Every image the container exposes, in container order, except that
    /// [`Scan::default_image`](crate::Scan::default_image) is authored first so it stays the output's
    /// own default.
    #[default]
    All,
    /// Only [`Scan::default_image`](crate::Scan::default_image), the main
    /// pyramid.
    Default,
    /// Only images whose [`ImageRole`] is in the list, in container order.
    Roles(Vec<ImageRole>),
    /// Explicit indices into [`Scan::images`](crate::Scan::images), in the order given.
    Indices(Vec<usize>),
}

/// The relation between the output pyramid and the source's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LevelPolicy {
    /// Copy the source's levels one for one.
    ///
    /// Preserves a vendor pyramid's own downsample factors, which are often not
    /// 2x.
    #[default]
    SourcePyramid,
    /// Discard the source pyramid and synthesise `n` levels, each a 2x in-plane
    /// downsample of the one above.
    ///
    /// `n` counts level 0.
    Rebuild(u32),
    /// Level 0 only.
    SingleScale,
}

/// The amount of source metadata a conversion carries into its output.
///
/// The tiers are format-independent, because every target has somewhere to put
/// a physical pixel size and a provenance bag, even when the spelling differs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MetadataDetail {
    /// Structural facts only, meaning geometry, axes and relative level scales.
    ///
    /// No physical units, no channels, no provenance.
    Minimal,
    /// Minimal plus the physical pixel size, the image name, per-channel
    /// display metadata, and the objective magnification.
    #[default]
    Standard,
    /// Standard plus the complete source property bag, for a lossless metadata
    /// round trip.
    Full,
}

/// The rule for computing a synthesised pyramid level from the level above.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Downsample {
    /// Block-average the source window.
    ///
    /// Right for continuous-tone pixels.
    Area,
    /// Take the window's top-left sample.
    ///
    /// Right for label and sentinel values, where an average is not a member of
    /// the value set.
    Point,
}

impl Downsample {
    /// The method a rebuild uses for `t`, chosen here so every backend agrees.
    ///
    /// Signed integers point-sample and everything else is area-averaged.
    /// Signedness is the only signal a [`SampleType`] carries for "labels, not
    /// light"; it is an imperfect proxy, but averaging label ids into ids that
    /// name different objects is the worse error.
    pub fn for_sample_type(t: SampleType) -> Self {
        if t.is_signed() {
            Downsample::Point
        } else {
            Downsample::Area
        }
    }
}

/// Format-independent conversion knobs, passed to every [`Writer::write`].
///
/// Encode settings are absent by design. See the module docs.
///
/// A minor version may add a field, so end a literal with
/// `..Default::default()`.
#[derive(Debug, Clone, Default)]
pub struct WriteOptions {
    pub images: ImageSelection,
    pub levels: LevelPolicy,
    /// How much of the source metadata the output carries.
    pub detail: MetadataDetail,
    /// Worker threads for the chunk grid.
    ///
    /// `None` uses [`crate::concurrency::inner_parallelism`].
    pub threads: Option<usize>,
}

/// Geometry and dtype of one output pyramid level, as axis extents.
///
/// A plan is made before anything is decoded, so it describes extents only. An
/// extent of `1` on `t`, `c` or `z` marks a degenerate axis a writer may
/// collapse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LevelShape {
    pub timepoints: u32,
    /// Total channels, i.e. photometric samples.
    pub channels: u32,
    /// Focal planes.
    pub depth: u32,
    pub height: u32,
    pub width: u32,
    pub sample_type: SampleType,
}

impl LevelShape {
    /// Bytes one full level would occupy uncompressed.
    ///
    /// Writers size buffers with it; callers check a plan against it before
    /// running one.
    pub fn byte_len(&self) -> u64 {
        self.timepoints as u64
            * self.channels as u64
            * self.depth as u64
            * self.height as u64
            * self.width as u64
            * self.sample_type.bytes() as u64
    }
}

/// The origin of one output level's pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LevelSource {
    /// Read the matching region of this source pyramid level.
    Source(usize),
    /// Downsample the *previous output level* by `factors`, in-plane only.
    ///
    /// Cascading from the level above rather than from level 0 is what keeps a
    /// rebuild's working set bounded. Producing one chunk of output level `i`
    /// straight from level 0 would need a `chunk * factor^i` source region,
    /// which for a deep level is most of the slide.
    Downsample {
        factors: (u32, u32),
        method: Downsample,
    },
}

/// One output level, holding its geometry and where its pixels come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutputLevel {
    pub shape: LevelShape,
    pub from: LevelSource,
}

/// One image a conversion will author, fully resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImagePlan {
    /// Index into [`Scan::images`](crate::Scan::images), i.e. the argument to
    /// [`Scan::image`](crate::Scan::image).
    pub index: usize,
    pub role: ImageRole,
    pub name: Option<String>,
    /// Output levels, level 0 first.
    ///
    /// Never empty.
    pub levels: Vec<OutputLevel>,
}

impl ImagePlan {
    pub fn level0(&self) -> &OutputLevel {
        &self.levels[0]
    }
}

/// Assign each plan the sub-path its data lives under in a multi-image output.
///
/// The first plan gets `None`, the output's own root, so a single-image
/// conversion writes the plain single-image layout and the main pyramid stays
/// where a reader that opens only the first image will find it.
///
/// Every other plan gets a self-describing slot, so the layout says what it
/// holds without consulting the metadata. Names are de-duplicated by appending
/// the source image index, since a container may carry two images of one role
/// and colliding keys would overwrite each other.
pub fn slots(plans: &[ImagePlan]) -> Vec<Option<String>> {
    let mut used: Vec<String> = Vec::with_capacity(plans.len());
    let mut out = Vec::with_capacity(plans.len());
    for (i, p) in plans.iter().enumerate() {
        if i == 0 {
            out.push(None);
            continue;
        }
        let base = match p.role {
            ImageRole::Label => "label".to_string(),
            ImageRole::Macro => "macro".to_string(),
            ImageRole::Thumbnail => "thumbnail".to_string(),
            ImageRole::Pyramid => format!("image-{}", p.index),
        };
        let name = if used.contains(&base) {
            format!("{base}-{}", p.index)
        } else {
            base
        };
        used.push(name.clone());
        out.push(Some(name));
    }
    out
}

/// Resolve `opts` against `src` into the images and levels a writer authors.
///
/// Computed once in core, so no two backends disagree about what a selection or
/// a level policy means.
///
/// # Errors
///
/// [`Error::InvalidFormat`] for a container with no images or a selection that
/// matches none, and [`Error::OutOfBounds`] for an index past the container.
/// Failing here reports a caller mistake before any byte is written.
pub fn plan(src: &crate::handle::Scan, opts: &WriteOptions) -> Result<Vec<ImagePlan>> {
    let images = src.images();
    if images.is_empty() {
        return Err(Error::InvalidFormat(
            "write: container has no images".into(),
        ));
    }
    let default_idx = src.default_image().map(|i| i.index()).unwrap_or(0);

    let indices: Vec<usize> = match &opts.images {
        ImageSelection::Default => vec![default_idx],
        ImageSelection::All => {
            // Default first, so the output's own `default_image` is the source's
            // main pyramid no matter where the reader happened to list it.
            let mut v = vec![default_idx];
            v.extend((0..images.len()).filter(|&i| i != default_idx));
            v
        }
        ImageSelection::Roles(roles) => {
            let v: Vec<usize> = (0..images.len())
                .filter(|&i| roles.contains(&images[i].role()))
                .collect();
            if v.is_empty() {
                return Err(Error::InvalidFormat(format!(
                    "write: no image matches roles {roles:?}"
                )));
            }
            v
        }
        ImageSelection::Indices(idx) => {
            if idx.is_empty() {
                return Err(Error::InvalidFormat("write: empty image selection".into()));
            }
            for &i in idx {
                if i >= images.len() {
                    return Err(Error::OutOfBounds {
                        axis: "image",
                        index: i as u32,
                        bound: images.len() as u32,
                    });
                }
            }
            idx.clone()
        }
    };

    let mut plans = Vec::with_capacity(indices.len());
    for &i in &indices {
        let image = src.image(i).ok_or(Error::OutOfBounds {
            axis: "image",
            index: i as u32,
            bound: images.len() as u32,
        })?;
        let levels = plan_levels(image, opts.levels, i)?;
        plans.push(ImagePlan {
            index: i,
            role: image.role(),
            name: image.name().map(str::to_string),
            levels,
        });
    }
    Ok(plans)
}

/// The level list for one image under `policy`.
fn plan_levels(
    image: &crate::handle::Image,
    policy: LevelPolicy,
    image_index: usize,
) -> Result<Vec<OutputLevel>> {
    let count = image.level_count();
    if count == 0 {
        return Err(Error::InvalidFormat(format!(
            "write: image {image_index} has zero levels"
        )));
    }
    let shape_of = |i: usize| -> Result<LevelShape> {
        let (width, height) = image.level_dimensions(i).ok_or(Error::OutOfBounds {
            axis: "level",
            index: i as u32,
            bound: count as u32,
        })?;
        // The non-spatial extents belong to the image, not to a level: pyramids
        // never downsample T, C or Z.
        let axes = image.axes();
        Ok(LevelShape {
            timepoints: axes.t.size.max(1),
            channels: axes.c.size.max(1),
            depth: axes.z.size.max(1),
            height,
            width,
            sample_type: image.sample_type(),
        })
    };

    match policy {
        LevelPolicy::SingleScale => Ok(vec![OutputLevel {
            shape: shape_of(0)?,
            from: LevelSource::Source(0),
        }]),
        LevelPolicy::SourcePyramid => (0..count)
            .map(|i| {
                Ok(OutputLevel {
                    shape: shape_of(i)?,
                    from: LevelSource::Source(i),
                })
            })
            .collect(),
        LevelPolicy::Rebuild(n) => {
            let base = shape_of(0)?;
            let method = Downsample::for_sample_type(base.sample_type);
            let factors = (2u32, 2u32);
            let mut out = vec![OutputLevel {
                shape: base,
                from: LevelSource::Source(0),
            }];
            for _ in 1..n.max(1) {
                let prev = out.last().expect("level 0 pushed above").shape;
                // Stop once an in-plane axis can no longer be halved; repeating
                // a 1x1 level would meet the requested count and mean nothing.
                if prev.height <= 1 || prev.width <= 1 {
                    break;
                }
                let shape = LevelShape {
                    height: (prev.height as u64).div_ceil(factors.0 as u64) as u32,
                    width: (prev.width as u64).div_ceil(factors.1 as u64) as u32,
                    ..prev
                };
                out.push(OutputLevel {
                    shape,
                    from: LevelSource::Downsample { factors, method },
                });
            }
            Ok(out)
        }
    }
}

/// What a write noticed along the way, short of failing.
///
/// Returned rather than printed, so the caller decides what reaches a
/// terminal. See [`crate::note`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WriteReport {
    pub notes: Vec<Note>,
}

/// A backend that authors containers.
///
/// Object-safe, so a dispatcher can pick one by destination path and hand back
/// a `Box<dyn Writer>`, mirroring how opening picks a reader. Implementations
/// must be `Send + Sync`, because [`Writer::write`] takes `&self` and drives
/// its own workers over the chunk grid.
pub trait Writer: Send + Sync {
    /// Stable short name, such as `"ome-zarr"`, used in error messages.
    fn name(&self) -> &'static str;

    /// Author `src` at `dst`.
    ///
    /// The writer creates `dst`, which is a directory for directory-shaped
    /// formats and a file for single-file ones, through [`write_staged`], so a
    /// failed write leaves `dst` as it was. A writer that cannot express
    /// part of the request must fail or say what it dropped, as a
    /// [`Impact::Material`](crate::Impact::Material) note in the returned
    /// report. Narrowing the request silently is the one thing it must not do.
    ///
    /// # Errors
    ///
    /// As [`plan`] for an unsatisfiable request, plus any I/O or encoding
    /// failure.
    fn write(
        &self,
        src: &crate::handle::Scan,
        dst: &Path,
        opts: &WriteOptions,
    ) -> Result<WriteReport>;
}

/// Run `write` against a staging path beside `dst`, then move its output to
/// `dst`.
///
/// A write that fails or panics partway leaves nothing at `dst`, and leaves
/// whatever was there before as it was, so a destination only ever holds a
/// complete output. Every [`Writer`] in petunia writes through it.
///
/// The staging path is `dst`'s own file name inside a hidden directory beside
/// `dst`. It is on the same filesystem, so the final move is a rename, and it
/// keeps the destination's name, which a writer may record. A finished output
/// replaces an existing file or directory at `dst`, so a store written over an
/// older one keeps none of the older one's chunks.
///
/// A process killed mid-write leaves the hidden directory behind, named
/// `.<file name>.partial-<pid>-<n>`, and never a partial `dst`.
///
/// # Errors
///
/// Whatever `write` returns, and [`Error::Io`] when the staging directory
/// cannot be created or the finished output cannot be moved to `dst`.
pub fn write_staged<T>(dst: &Path, write: impl FnOnce(&Path) -> Result<T>) -> Result<T> {
    let staging = Staging::create(dst)?;
    let out = write(&staging.output)?;
    staging.commit(dst)?;
    Ok(out)
}

/// The hidden directory a staged write fills, removed when dropped.
///
/// The drop on an error or a panic is what cleans up a failed write. After a
/// commit it removes the emptied directory and any output the commit replaced.
struct Staging {
    dir: PathBuf,
    output: PathBuf,
}

impl Staging {
    fn create(dst: &Path) -> Result<Staging> {
        // Two writes in one process to one destination still get two
        // directories, since the pid alone would collide.
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let name = dst.file_name().ok_or_else(|| {
            Error::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{} names no file to write", dst.display()),
            ))
        })?;
        let parent = match dst.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        std::fs::create_dir_all(parent)
            .map_err(|e| io_error(e, format!("create {}", parent.display())))?;
        loop {
            let mut hidden = OsString::from(".");
            hidden.push(name);
            hidden.push(format!(
                ".partial-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let dir = parent.join(hidden);
            match std::fs::create_dir(&dir) {
                Ok(()) => {
                    return Ok(Staging {
                        output: dir.join(name),
                        dir,
                    });
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(io_error(e, format!("create {}", dir.display()))),
            }
        }
    }

    /// Move the finished output to `dst`, replacing what is there.
    fn commit(&self, dst: &Path) -> Result<()> {
        let rename = |from: &Path, to: &Path| {
            std::fs::rename(from, to).map_err(|e| {
                io_error(e, format!("move {} to {}", from.display(), to.display()))
            })
        };
        match std::fs::symlink_metadata(dst) {
            // A file over a file is one atomic rename.
            Ok(old) if old.is_file() && self.output.is_file() => rename(&self.output, dst),
            // A rename cannot replace a directory, so the old output moves into
            // the staging directory first and goes when it is dropped. A failed
            // second move puts it back.
            Ok(_) => {
                let old = self.dir.join(".replaced");
                rename(dst, &old)?;
                rename(&self.output, dst).inspect_err(|_| {
                    let _ = std::fs::rename(&old, dst);
                })
            }
            Err(_) => rename(&self.output, dst),
        }
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// An I/O error that says what was being done when it happened.
fn io_error(e: io::Error, doing: String) -> Error {
    Error::Io(io::Error::new(e.kind(), format!("{doing}: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::axes::{Axes, AxisExtent};
    use crate::container::ImageDesc;
    use crate::pixel::{ChannelStorage, Photometric};
    use crate::backend::LevelInfo;

    /// A level that never decodes.
    ///
    /// `plan` reads only geometry, so leaving the decode side unimplemented
    /// makes the fixture panic if anything reaches for pixels.
    struct FakeLevel(LevelInfo);
    impl crate::LevelBackend for FakeLevel {
        fn info(&self) -> &LevelInfo {
            &self.0
        }
        fn decode(
            &self,
            _rect: crate::region::LevelRect,
            _sel: crate::region::Selection,
            _layout: ChannelStorage,
        ) -> Result<crate::Array> {
            unimplemented!("plan() never decodes")
        }
    }

    fn pyramid(role: ImageRole, dims: &[(u32, u32)]) -> crate::ImageParts {
        let axes = Axes {
            z: AxisExtent::ABSENT,
            c: AxisExtent::full(3),
            t: AxisExtent::ABSENT,
            dimension_order: Default::default(),
        };
        let desc = ImageDesc {
            role,
            name: None,
            base_dimensions: dims[0],
            level_count: dims.len(),
            sample_type: SampleType::U8,
            channel_storage: ChannelStorage::Interleaved,
            photometric: Photometric::Rgb,
            axes,
        };
        let levels: Vec<std::sync::Arc<dyn crate::LevelBackend>> = dims
            .iter()
            .map(|&(w, h)| {
                std::sync::Arc::new(FakeLevel(LevelInfo {
                    width: w,
                    height: h,
                    tile_width: 256,
                    tile_height: 256,
                    downsample: dims[0].0 as f64 / w as f64,
                    sample_type: SampleType::U8,
                    channel_storage: ChannelStorage::Interleaved,
                    photometric: Photometric::Rgb,
                    axes,
                })) as std::sync::Arc<dyn crate::LevelBackend>
            })
            .collect();
        crate::ImageParts {
            desc,
            levels,
            channels: Vec::new(),
            icc_profile: None,
            default_plane: crate::axes::Plane::ZERO,
        }
    }

    /// Main pyramid at index 1 and a label at 0, which is the layout a reader
    /// that lists associated images first would produce.
    fn scan() -> crate::handle::Scan {
        let parts: Vec<crate::ImageParts> = [
            pyramid(ImageRole::Label, &[(64, 48)]),
            pyramid(ImageRole::Pyramid, &[(1024, 800), (512, 400)]),
            pyramid(ImageRole::Macro, &[(128, 96)]),
        ]
        .into_iter()
        .collect();
        crate::handle::Scan::from_parts(parts, crate::metadata::Metadata::default(), 1)
    }

    #[test]
    fn all_authors_the_default_image_first() {
        let c = scan();
        let plans = plan(&c, &WriteOptions::default()).expect("plan");
        assert_eq!(plans.len(), 3);
        assert_eq!(plans[0].index, 1, "default image must lead");
        assert_eq!(plans[0].role, ImageRole::Pyramid);
        assert_eq!(
            plans.iter().map(|p| p.index).collect::<Vec<_>>(),
            vec![1, 0, 2]
        );
    }

    #[test]
    fn only_the_first_plan_owns_the_root_slot() {
        let c = scan();
        let plans = plan(&c, &WriteOptions::default()).expect("plan");
        assert_eq!(
            slots(&plans),
            vec![None, Some("label".into()), Some("macro".into())]
        );
    }

    /// Two images of the same role must not resolve to the same key, or the
    /// second would overwrite the first with no error anywhere.
    #[test]
    fn repeated_roles_get_distinct_slots() {
        let c = crate::handle::Scan::from_parts(
            vec![
                pyramid(ImageRole::Pyramid, &[(1024, 800)]),
                pyramid(ImageRole::Label, &[(64, 48)]),
                pyramid(ImageRole::Label, &[(64, 48)]),
            ],
            crate::metadata::Metadata::default(),
            0,
        );
        let plans = plan(&c, &WriteOptions::default()).expect("plan");
        assert_eq!(
            slots(&plans),
            vec![None, Some("label".into()), Some("label-2".into())]
        );
    }

    #[test]
    fn selection_by_role_and_index() {
        let c = scan();
        let by_role = plan(
            &c,
            &WriteOptions {
                images: ImageSelection::Roles(vec![ImageRole::Macro]),
                ..Default::default()
            },
        )
        .expect("plan");
        assert_eq!(by_role.len(), 1);
        assert_eq!(by_role[0].index, 2);

        let by_index = plan(
            &c,
            &WriteOptions {
                images: ImageSelection::Indices(vec![2, 0]),
                ..Default::default()
            },
        )
        .expect("plan");
        assert_eq!(
            by_index.iter().map(|p| p.index).collect::<Vec<_>>(),
            vec![2, 0]
        );
    }

    #[test]
    fn an_out_of_range_index_is_an_error_not_a_panic() {
        let c = scan();
        let err = plan(
            &c,
            &WriteOptions {
                images: ImageSelection::Indices(vec![9]),
                ..Default::default()
            },
        )
        .expect_err("index 9 does not exist");
        assert!(matches!(err, Error::OutOfBounds { axis: "image", .. }));
    }

    #[test]
    fn source_pyramid_copies_levels_and_single_scale_keeps_one() {
        let c = scan();
        let full = plan(
            &c,
            &WriteOptions {
                images: ImageSelection::Default,
                levels: LevelPolicy::SourcePyramid,
                ..Default::default()
            },
        )
        .expect("plan");
        assert_eq!(full[0].levels.len(), 2);
        assert_eq!(full[0].levels[1].from, LevelSource::Source(1));

        let one = plan(
            &c,
            &WriteOptions {
                images: ImageSelection::Default,
                levels: LevelPolicy::SingleScale,
                ..Default::default()
            },
        )
        .expect("plan");
        assert_eq!(one[0].levels.len(), 1);
    }

    #[test]
    fn rebuild_halves_in_plane_and_cascades_from_the_level_above() {
        let c = scan();
        let plans = plan(
            &c,
            &WriteOptions {
                images: ImageSelection::Default,
                levels: LevelPolicy::Rebuild(3),
                ..Default::default()
            },
        )
        .expect("plan");
        let lv = &plans[0].levels;
        assert_eq!(lv.len(), 3);
        assert_eq!((lv[0].shape.width, lv[0].shape.height), (1024, 800));
        assert_eq!((lv[1].shape.width, lv[1].shape.height), (512, 400));
        assert_eq!((lv[2].shape.width, lv[2].shape.height), (256, 200));
        assert_eq!(lv[0].from, LevelSource::Source(0));
        assert!(matches!(lv[1].from, LevelSource::Downsample { .. }));
    }

    /// A rebuild deeper than the image can be halved stops rather than emitting
    /// a run of 1x1 levels that would satisfy the count and mean nothing.
    #[test]
    fn rebuild_stops_when_an_axis_can_no_longer_be_halved() {
        let c = crate::handle::Scan::from_parts(
            vec![pyramid(ImageRole::Pyramid, &[(4, 3)])],
            crate::metadata::Metadata::default(),
            0,
        );
        let plans = plan(
            &c,
            &WriteOptions {
                levels: LevelPolicy::Rebuild(10),
                ..Default::default()
            },
        )
        .expect("plan");
        let dims: Vec<(u32, u32)> = plans[0]
            .levels
            .iter()
            .map(|l| (l.shape.width, l.shape.height))
            .collect();
        assert_eq!(dims, vec![(4, 3), (2, 2), (1, 1)]);
    }

    #[test]
    fn signed_pixels_point_sample_and_unsigned_average() {
        assert_eq!(
            Downsample::for_sample_type(SampleType::I16),
            Downsample::Point
        );
        assert_eq!(
            Downsample::for_sample_type(SampleType::U16),
            Downsample::Area
        );
        assert_eq!(
            Downsample::for_sample_type(SampleType::F32),
            Downsample::Area
        );
    }

    /// An empty directory of its own for one staged-write test.
    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("petunia-staged-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The names in `dir`, sorted, so a leftover staging directory shows up.
    fn names(dir: &Path) -> Vec<String> {
        let mut out: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        out.sort();
        out
    }

    #[test]
    fn staged_write_lands_at_dst_under_its_own_name() {
        let dir = scratch("ok");
        let dst = dir.join("slide.ozx");
        let seen = write_staged(&dst, |staged| {
            // The writer sees the destination's own file name, beside nothing.
            assert_eq!(staged.file_name(), dst.file_name());
            assert_ne!(staged, dst);
            assert!(!dst.exists(), "nothing reaches dst before the write completes");
            std::fs::write(staged, b"done")?;
            Ok(7)
        })
        .unwrap();
        assert_eq!(seen, 7);
        assert_eq!(std::fs::read(&dst).unwrap(), b"done");
        assert_eq!(names(&dir), ["slide.ozx"], "the staging directory is gone");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn failed_staged_write_leaves_nothing() {
        let dir = scratch("fail");
        let dst = dir.join("slide.ome.zarr");
        let res: Result<()> = write_staged(&dst, |staged| {
            std::fs::create_dir_all(staged.join("0"))?;
            std::fs::write(staged.join("0").join("c"), b"half")?;
            Err(Error::InvalidFormat("encoder gave up".into()))
        });
        assert!(matches!(res, Err(Error::InvalidFormat(_))), "the writer's own error comes back");
        assert!(names(&dir).is_empty(), "no partial store and no staging directory");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn failed_staged_write_keeps_the_previous_output() {
        let dir = scratch("keep");
        let dst = dir.join("slide.ome.tiff");
        std::fs::write(&dst, b"previous").unwrap();
        let res: Result<()> = write_staged(&dst, |staged| {
            std::fs::write(staged, b"partial")?;
            Err(Error::InvalidFormat("disk full".into()))
        });
        assert!(res.is_err());
        assert_eq!(std::fs::read(&dst).unwrap(), b"previous");
        assert_eq!(names(&dir), ["slide.ome.tiff"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn staged_store_replaces_an_older_store_whole() {
        // A store written over an older one must not keep the older one's
        // chunks, which a write straight into the directory would.
        let dir = scratch("replace");
        let dst = dir.join("slide.ome.zarr");
        std::fs::create_dir_all(dst.join("0")).unwrap();
        std::fs::write(dst.join("0").join("stale"), b"old chunk").unwrap();
        write_staged(&dst, |staged| {
            std::fs::create_dir_all(staged.join("0"))?;
            std::fs::write(staged.join("0").join("fresh"), b"new chunk")?;
            Ok(())
        })
        .unwrap();
        assert_eq!(names(&dst.join("0")), ["fresh"]);
        assert_eq!(names(&dir), ["slide.ome.zarr"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn panicking_staged_write_leaves_nothing() {
        let dir = scratch("panic");
        let dst = dir.join("slide.ozx");
        let caught = std::panic::catch_unwind(|| {
            let _ = write_staged(&dst, |staged| -> Result<()> {
                std::fs::write(staged, b"partial")?;
                panic!("writer bug");
            });
        });
        assert!(caught.is_err());
        assert!(names(&dir).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
