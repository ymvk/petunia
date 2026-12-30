// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The [`Scan`] and [`Image`] handles a caller holds.
//!
//! Both are concrete structs rather than traits, so calling a method imports
//! nothing, and both are `Clone + Send + Sync + 'static`, so a handle can be
//! stored in a struct, returned from a function, or moved into a worker.
//!
//! There is no public `Level` type. A level is addressed by index through
//! [`Region::level`], [`Image::level_dimensions`] and
//! [`Image::level_downsample`]. The performance-relevant object is an
//! `Arc<dyn LevelBackend>` beside its cached geometry, and it stays inside
//! [`Image`] so a tile loop never re-dispatches to ask how big a level is.
//!
//! Reading is one method, [`Image::read`], taking a [`Region`]. The request
//! carries where, how big, at what resolution, which plane and channels, and
//! in which layout.

use std::sync::Arc;

use crate::annotation::Annotations;
use crate::array::Array;
use crate::backend::LevelBackend;
use crate::cache::OnceValue;
use crate::container::{ImageDesc, ImageRole};
use crate::metadata::Metadata;
use crate::note::Note;
use crate::pixel::{ChannelStorage, SampleType};
use crate::region::{project_span, Asked, LevelRect, Region, Selection, SlideRect};
use crate::resample::Filter;
use crate::resolution::{resolve_levels, LevelGeometry, Resolution, Target};
use crate::tiles::{par_tiles, Serve, Tile, TileIter, TilePlan, Tiles};
use crate::{Axes, Error, Result};

/// The most pixels a level may be padded to past a smaller base. No scanner's
/// tiles are as wide.
const WIDEST_PADDING: u32 = 8192;

/// The lowered form of a [`Region`] against one [`Image`].
///
/// The plan names a stored level, a level-local rectangle, the pixel count to
/// return, and the resolved selection and layout.
///
/// Private, because which level served a read and whether the result was
/// resampled are decisions the caller delegated to the library.
#[derive(Debug, Clone, Copy)]
struct ReadPlan {
    level: usize,
    rect: LevelRect,
    output: (u32, u32),
    selection: Selection,
    layout: ChannelStorage,
}

/// One image's ingredients, as a reader supplies them to [`Scan::from_parts`].
pub struct ImageParts {
    pub desc: ImageDesc,
    /// One entry per pyramid level, coarsest last.
    pub levels: Vec<Arc<dyn LevelBackend>>,
    /// Per-channel display metadata, in channel order.
    ///
    /// Empty when the source carries none.
    pub channels: Vec<crate::container::ChannelDesc>,
    /// The image's embedded ICC profile, if the source carries one.
    pub icc_profile: Option<IccProfile>,
    /// The plane a caller means by "the image", the middle Z of a stack.
    pub default_plane: crate::axes::Plane,
}

/// An image's embedded ICC profile: its bytes, or where a source holds them.
///
/// A profile is a hundred kilobytes or more and nothing that reads pixels
/// needs it, so a reader that knows where the profile lies hands that over
/// with [`IccProfile::stored`], and the bytes are read when
/// [`Image::icc_profile`] is first asked for them, not at every open. A
/// reader that holds the bytes already converts them with `into()`.
#[derive(Clone)]
pub struct IccProfile(Arc<Profile>);

enum Profile {
    Held(Vec<u8>),
    Stored { source: Arc<dyn crate::Source>, offset: u64, len: usize, read: OnceValue<Option<Vec<u8>>> },
}

impl IccProfile {
    /// The profile in the `len` bytes at `offset` of `source`, read when
    /// first asked for. The caller has checked that the source holds them.
    pub fn stored(source: Arc<dyn crate::Source>, offset: u64, len: usize) -> Self {
        IccProfile(Arc::new(Profile::Stored { source, offset, len, read: OnceValue::new() }))
    }

    /// The profile's bytes, read from the source at the first call; `None`
    /// when that read fails.
    pub fn bytes(&self) -> Option<&[u8]> {
        match &*self.0 {
            Profile::Held(bytes) => Some(bytes),
            Profile::Stored { source, offset, len, read } => {
                read.get_or_init(|| source.range(*offset, *len).ok().map(std::borrow::Cow::into_owned)).as_deref()
            }
        }
    }
}

impl From<Vec<u8>> for IccProfile {
    fn from(bytes: Vec<u8>) -> Self {
        IccProfile(Arc::new(Profile::Held(bytes)))
    }
}

impl std::fmt::Debug for IccProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &*self.0 {
            Profile::Held(bytes) => write!(f, "IccProfile({} bytes)", bytes.len()),
            Profile::Stored { offset, len, .. } => write!(f, "IccProfile({len} bytes at {offset})"),
        }
    }
}

/// An opened file, directory or manifest.
#[derive(Clone)]
pub struct Scan {
    images: Arc<[Image]>,
    metadata: Arc<Metadata>,
    default: usize,
    notes: Arc<[Note]>,
    annotations: Option<Arc<ReadAnnotations>>,
}

/// How a reader reads the annotations of the file it opened.
pub(crate) type ReadAnnotations = dyn Fn() -> Result<Annotations> + Send + Sync;

impl Scan {
    /// Build a [`Scan`] directly from a reader's own parts.
    ///
    /// A `Scan` retains nothing of the file it came from beyond images,
    /// metadata and a default index, so a reader parses its file and hands
    /// over those parts rather than implementing a container-side trait. That
    /// is why [`LevelBackend`] is the only backend trait in the crate.
    pub fn from_parts(images: Vec<ImageParts>, metadata: Metadata, default: usize) -> Self {
        let metadata = Arc::new(metadata);
        let images: Vec<Image> = images
            .into_iter()
            .enumerate()
            .map(|(index, parts)| Image::assemble(parts, Arc::clone(&metadata), index))
            .collect();
        let default = if default < images.len() { default } else { 0 };
        Scan { images: images.into(), metadata, default, notes: Arc::new([]), annotations: None }
    }

    /// The same scan, carrying what its reader noticed while opening it.
    ///
    /// For something the reader did instead of failing, such as leaving out
    /// an associated image that would not decode. A reader that prints would
    /// decide for its caller what reaches a terminal; this hands the decision
    /// back.
    pub fn with_notes(mut self, notes: Vec<Note>) -> Scan {
        self.notes = notes.into();
        self
    }

    /// The same scan, whose [`annotations`](Scan::annotations) `read` reads.
    ///
    /// A reader hands over the reading rather than the annotations, so that
    /// opening a slide pays nothing for the ones it holds.
    pub fn with_annotations(mut self, read: impl Fn() -> Result<Annotations> + Send + Sync + 'static) -> Scan {
        self.annotations = Some(Arc::new(read));
        self
    }

    pub(crate) fn annotation_reader(&self) -> Option<Arc<ReadAnnotations>> {
        self.annotations.clone()
    }

    pub(crate) fn with_annotation_reader(mut self, read: Option<Arc<ReadAnnotations>>) -> Scan {
        self.annotations = read;
        self
    }

    /// Read what has been drawn over the scan's images, in its file or in one
    /// kept beside it.
    ///
    /// Empty where there is nothing, and for a format whose annotations petunia
    /// does not read. Each call reads them from the file again, and the scan
    /// keeps nothing of them.
    ///
    /// # Errors
    ///
    /// When the file cannot be read, or what it holds is damaged.
    pub fn annotations(&self) -> Result<Annotations> {
        self.annotations.as_ref().map_or_else(|| Ok(Annotations::default()), |read| read())
    }

    /// What the reader noticed while opening, short of failing.
    pub fn notes(&self) -> &[Note] {
        &self.notes
    }

    /// Every addressable image, meaning the main pyramids plus any label,
    /// macro and thumbnail.
    pub fn images(&self) -> &[Image] {
        &self.images
    }

    pub fn image(&self, index: usize) -> Option<&Image> {
        self.images.get(index)
    }

    /// The main pyramid, which is what "the slide" means.
    pub fn default_image(&self) -> Option<&Image> {
        self.images.get(self.default)
    }

    fn by_role(&self, role: ImageRole) -> Option<&Image> {
        self.images.iter().find(|i| i.role() == role)
    }

    pub fn label(&self) -> Option<&Image> {
        self.by_role(ImageRole::Label)
    }

    pub fn macro_image(&self) -> Option<&Image> {
        self.by_role(ImageRole::Macro)
    }

    pub fn thumbnail(&self) -> Option<&Image> {
        self.by_role(ImageRole::Thumbnail)
    }

    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// The same scan with `metadata` in place of its own.
    ///
    /// Every level backend is shared and only the metadata bag is replaced, so
    /// this costs a handful of `Arc` clones and never touches the file. It is
    /// how a caller-supplied pixel size or objective power reaches
    /// [`Image::resolve`], which cannot answer a physical target without them.
    pub fn with_metadata(&self, metadata: Metadata) -> Scan {
        let metadata = Arc::new(metadata);
        let images: Vec<Image> = self
            .images
            .iter()
            .map(|i| Image { metadata: Arc::clone(&metadata), ..i.clone() })
            .collect();
        Scan {
            images: images.into(),
            metadata,
            default: self.default,
            notes: Arc::clone(&self.notes),
            annotations: self.annotations.clone(),
        }
    }

    /// The same scan with a pixel size supplied by the caller, in microns per
    /// pixel along x and y at level 0.
    ///
    /// A slide that records none answers a micron target in
    /// [`Image::resolve`] once it has one. The values are marked as asserted,
    /// so they read apart from what the file said.
    pub fn with_mpp(&self, x: f64, y: f64) -> Scan {
        let mut metadata = (*self.metadata).clone();
        metadata.assert_value(crate::metadata::MPP_X, x.to_string());
        metadata.assert_value(crate::metadata::MPP_Y, y.to_string());
        self.with_metadata(metadata)
    }

    /// The same scan with an objective power supplied by the caller, such as
    /// `40.0` for level 0.
    ///
    /// A slide that records none answers a magnification target in
    /// [`Image::resolve`] once it has one. The value is marked as asserted.
    pub fn with_objective_power(&self, power: f64) -> Scan {
        let mut metadata = (*self.metadata).clone();
        metadata.assert_value(crate::metadata::OBJECTIVE_POWER, power.to_string());
        self.with_metadata(metadata)
    }

    /// Read from the default image.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] when the scan has no default image, otherwise
    /// as [`Image::read`].
    pub fn read(&self, region: Region) -> Result<Array> {
        self.default_image()
            .ok_or_else(|| Error::InvalidFormat("scan has no default image".into()))?
            .read(region)
    }

    /// [`Image::release`] every image, so the scan holds about what it held
    /// when opened while staying open.
    ///
    /// A caller that keeps many slides open and returns to each, such as a
    /// training loop over a cohort or a server, releases a slide once done
    /// with it for now, rather than closing and reopening it.
    pub fn release(&self) {
        for image in self.images.iter() {
            image.release();
        }
    }
}

impl std::fmt::Debug for Scan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Scan")
            .field("images", &self.images.len())
            .field("default", &self.default)
            .finish()
    }
}

/// One addressable image inside a [`Scan`], either a pyramid or a role-tagged
/// label, macro or thumbnail.
#[derive(Clone)]
pub struct Image {
    levels: Arc<[Arc<dyn LevelBackend>]>,
    /// Carried from the source rather than derived. The writers need it for
    /// channel metadata and names, and nothing downstream can reconstruct it.
    channel_info: Arc<[crate::container::ChannelDesc]>,
    icc: Option<IccProfile>,
    default_plane: crate::axes::Plane,
    /// Cached per level, so geometry is a field read rather than a virtual
    /// call through [`LevelBackend::info`].
    geometry: Arc<[LevelGeometry]>,
    desc: ImageDesc,
    metadata: Arc<Metadata>,
    index: usize,
}

impl Image {
    fn assemble(
        parts: ImageParts,
        metadata: Arc<Metadata>,
        index: usize,
    ) -> Self {
        let ImageParts { desc, levels, channels, icc_profile, default_plane } = parts;
        let geometry: Vec<LevelGeometry> = levels
            .iter()
            .map(|l| {
                let i = l.info();
                LevelGeometry { width: i.width, height: i.height, downsample: i.downsample }
            })
            .collect();
        Image {
            levels: levels.into(),
            geometry: geometry.into(),
            channel_info: channels.into(),
            icc: icc_profile,
            default_plane,
            desc,
            metadata,
            index,
        }
    }

    // --- identity and shape ---------------------------------------------

    pub fn index(&self) -> usize {
        self.index
    }
    pub fn role(&self) -> ImageRole {
        self.desc.role
    }
    pub fn name(&self) -> Option<&str> {
        self.desc.name.as_deref()
    }
    pub fn desc(&self) -> &ImageDesc {
        &self.desc
    }
    pub fn axes(&self) -> Axes {
        self.desc.axes
    }
    pub fn sample_type(&self) -> SampleType {
        self.desc.sample_type
    }
    /// Total channel count.
    pub fn channels(&self) -> u32 {
        self.desc.axes.c.size
    }
    /// Per-channel display metadata in channel order.
    ///
    /// Empty when the source carries none, leaving a consumer to synthesise a
    /// default.
    pub fn channel_info(&self) -> &[crate::container::ChannelDesc] {
        &self.channel_info
    }
    /// The image's embedded ICC profile, if the source carries one. A
    /// profile the reader left in the file is read at the first call, and is
    /// `None` when that read fails.
    ///
    /// Pixels are raw device RGB; a reader never applies this.
    pub fn icc_profile(&self) -> Option<&[u8]> {
        self.icc.as_ref().and_then(IccProfile::bytes)
    }
    /// The profile as the reader supplied it, to hand on to another image
    /// without reading its bytes.
    pub fn icc(&self) -> Option<&IccProfile> {
        self.icc.as_ref()
    }
    /// The plane a caller means by "the image", the middle Z at timepoint 0.
    pub fn default_plane(&self) -> crate::axes::Plane {
        self.default_plane
    }
    /// `(width, height)` at level 0, the slide's own coordinate space.
    pub fn dimensions(&self) -> (u32, u32) {
        self.desc.base_dimensions
    }
    pub fn level_count(&self) -> usize {
        self.levels.len()
    }
    pub fn level_dimensions(&self, level: usize) -> Option<(u32, u32)> {
        self.geometry.get(level).map(|g| (g.width, g.height))
    }
    pub fn level_downsample(&self, level: usize) -> Option<f64> {
        self.geometry.get(level).map(|g| g.downsample)
    }
    /// The layout `level` serves without transposing.
    pub fn native_layout(&self, level: usize) -> Option<ChannelStorage> {
        self.levels.get(level).map(|l| l.native_layout())
    }

    /// Hint that these native tiles of `level` are about to be read.
    ///
    /// The hint is advisory. It returns nothing, cannot fail, and a locally
    /// mapped level ignores it. Over a link it lets a source put fetches in
    /// flight before the decoder asks, which is how a viewer warms its overview
    /// levels.
    ///
    /// `tiles` are native tile indices, since only the backend can turn
    /// `(col, row)` into byte ranges;
    /// [`level_info`](Image::level_info)`(level).tile_grid()` gives their
    /// bounds.
    pub fn prefetch(&self, level: usize, tiles: &[(u32, u32)], sel: Selection) {
        if let Some(b) = self.levels.get(level) {
            b.prefetch(tiles, sel);
        }
    }

    /// Drop what reading this image has built up, such as decoded tiles and
    /// associated images, or a tile index a reader makes on first read, so it
    /// holds about what it held when opened.
    ///
    /// The image stays open and reads as before; the next read builds again
    /// what it needs, and pays for that. Clones of the image, and of the
    /// [`Scan`] it came from, share that state, so they are released too. A
    /// read in progress on another thread finishes with what it is using.
    pub fn release(&self) {
        for b in self.levels.iter() {
            b.release();
        }
    }

    /// The backend serving `level`.
    ///
    /// The one place a level's decoder escapes the handle, for wrappers that
    /// re-serve a level such as the tile cache. Reading goes through
    /// [`Image::read`] and [`Image::tiles`].
    pub fn backend(&self, level: usize) -> Option<Arc<dyn LevelBackend>> {
        self.levels.get(level).map(Arc::clone)
    }

    /// Everything `level` declares about itself, including its tile geometry.
    ///
    /// [`Image::dimensions`] and [`Image::level_dimensions`] answer the common
    /// questions from a cached table; this reaches the backend for the rest.
    /// Tile size and grid have no other route out of a handle.
    pub fn level_info(&self, level: usize) -> Option<&crate::backend::LevelInfo> {
        self.levels.get(level).map(|l| l.info())
    }
    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// Map a rectangle in `level`'s own pixel grid to the slide rectangle
    /// `(x, y, w, h)` that reads exactly those pixels back.
    ///
    /// [`Region`] is slide-space throughout, but some consumers are level-local
    /// instead, such as an array-style view of one level or a viewer addressing
    /// the level it is displaying. Crossing that boundary lives here alone
    /// because the inverse map has to round up. Flooring lands on a slide
    /// coordinate that projects back to the previous level pixel, which reads
    /// neighbouring tissue and never errors.
    ///
    /// The mapping round-trips exactly, so
    /// `read(Region::rect(slide_rect(k, r)?).level(k))` returns the pixels of
    /// `r`.
    pub fn slide_rect(&self, level: usize, rect: LevelRect) -> Option<SlideRect> {
        let g = self.geometry.get(level)?;
        let base = self.desc.base_dimensions;
        let x0 = crate::region::level_to_base(rect.x0, g.width, base.0);
        let x1 = crate::region::level_to_base(rect.x1, g.width, base.0);
        let y0 = crate::region::level_to_base(rect.y0, g.height, base.1);
        let y1 = crate::region::level_to_base(rect.y1, g.height, base.1);
        Some(SlideRect::new(x0, y0, x1, y1))
    }

    /// Resolve a physical target to a level plus a residual scale.
    ///
    /// # Errors
    ///
    /// As [`resolve_levels`], with upsampling refused.
    pub fn resolve(&self, target: Target) -> Result<Resolution> {
        resolve_levels(&self.geometry, &self.metadata, target, false)
    }

    /// [`Image::resolve`], with an explicit opt-in to upsampling.
    ///
    /// Upsampling invents pixels that were never scanned, so it is off by
    /// default rather than something a pipeline discovers later in its data.
    ///
    /// # Errors
    ///
    /// As [`resolve_levels`].
    pub fn resolve_with(&self, target: Target, allow_upsample: bool) -> Result<Resolution> {
        resolve_levels(&self.geometry, &self.metadata, target, allow_upsample)
    }

    // --- reading ---------------------------------------------------------

    /// Read pixels.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`] when the request is contradictory, or would
    /// resample with no [`filter`](Region::filter); [`Error::AxisOutOfRange`]
    /// or [`Error::AxisUnreadable`] when the selection leaves what the level
    /// declares; and whatever the backend returns for a failed decode.
    pub fn read(&self, region: Region) -> Result<Array> {
        match region.thread_count() {
            Some(n) => crate::concurrency::pin(n, || self.read_planned(&region)),
            None => self.read_planned(&region),
        }
    }

    /// All of `level`, every channel interleaved, reduced `2^shift` times in
    /// each direction with its size rounded up, `shift` being 1 to 3, when its
    /// backend decodes at a reduced scale; `None` when it does not, and the
    /// caller reads the level whole instead.
    ///
    /// Each pixel is close to the mean of its `2^shift` square of the level,
    /// which makes this a thumbnail's source rather than a read. It never
    /// takes the place of [`Image::read`], whose pixels are the level's own.
    ///
    /// # Errors
    ///
    /// As [`Image::read`], plus [`Error::InvalidOperation`] for a `shift`
    /// outside 1 to 3, or when the backend returns another size.
    pub fn read_reduced(&self, level: usize, shift: u32) -> Result<Option<Array>> {
        if !(1..=3).contains(&shift) {
            return Err(Error::InvalidOperation {
                operation: "Image::read_reduced",
                reason: format!("a reduction of 2^{shift}; it takes 1 to 3"),
            });
        }
        let plan = self.plan(&Region::all().level(level).interleaved())?;
        plan.selection.validate(&self.desc.axes, "petunia")?;
        let Some(img) = self.levels[plan.level].decode_reduced(plan.selection, shift)? else {
            return Ok(None);
        };
        let (w, h) = (plan.rect.width().div_ceil(1 << shift), plan.rect.height().div_ceil(1 << shift));
        let want = [1, 1, h, w, plan.selection.c.1 - plan.selection.c.0];
        if img.shape() != want || img.layout() != ChannelStorage::Interleaved {
            return Err(Error::InvalidOperation {
                operation: "Image::read_reduced",
                reason: format!("level {level} reduced to {:?}, not {want:?} interleaved", img.shape()),
            });
        }
        Ok(Some(img))
    }

    /// Read `region` into `buf`, a buffer the caller owns, and return the
    /// shape `[t, z, height, width, channels]` and layout it wrote.
    ///
    /// `buf` must be exactly the region's size in bytes. One plane at a
    /// level's own resolution decodes straight into `buf` on readers that
    /// stitch stored units, with no region allocated. A read of exactly one
    /// stored unit copies it once, where [`Image::read`] returns the decoded
    /// unit itself. A resampled or multi-plane read decodes as
    /// [`Image::read`] does and copies once.
    ///
    /// # Errors
    ///
    /// As [`Image::read`], plus [`Error::InvalidOperation`] naming the size the
    /// region needs when `buf` is not that size.
    pub fn read_into(&self, region: Region, buf: &mut [u8]) -> Result<([u32; 5], ChannelStorage)> {
        match region.thread_count() {
            Some(n) => crate::concurrency::pin(n, || self.read_into_planned(&region, buf)),
            None => self.read_into_planned(&region, buf),
        }
    }

    fn read_into_planned(&self, region: &Region, buf: &mut [u8]) -> Result<([u32; 5], ChannelStorage)> {
        let plan = self.plan(region)?;
        let (w, h) = (plan.rect.width(), plan.rect.height());
        if !region.is_hypercube() && plan.output == (w, h) {
            let sel = plan.selection;
            sel.validate(&self.desc.axes, "petunia")?;
            let backend = &self.levels[plan.level];
            let shape = [1, 1, h, w, sel.c.1 - sel.c.0];
            let need = shape.iter().map(|&n| n as usize).product::<usize>() * backend.info().sample_type.bytes();
            if buf.len() != need {
                return Err(Error::InvalidOperation {
                    operation: "Image::read_into",
                    reason: format!("the buffer is {} bytes but this region needs {need}", buf.len()),
                });
            }
            backend.decode_into(plan.rect, sel, plan.layout, buf)?;
            return Ok((shape, plan.layout));
        }
        let array = self.read_planned(region)?;
        if buf.len() != array.as_slice().len() {
            return Err(Error::InvalidOperation {
                operation: "Image::read_into",
                reason: format!("the buffer is {} bytes but this region needs {}", buf.len(), array.as_slice().len()),
            });
        }
        buf.copy_from_slice(array.as_slice());
        Ok((array.shape(), array.layout()))
    }

    fn read_planned(&self, region: &Region) -> Result<Array> {
        let plan = self.plan(region)?;
        let sel = plan.selection;
        let backend = &self.levels[plan.level];
        sel.validate(&self.desc.axes, "petunia")?;

        let needs_resample = plan.output != (plan.rect.width(), plan.rect.height());
        let filter = if needs_resample {
            Some(region.filter_of().ok_or_else(|| Error::InvalidOperation {
                operation: "Image::read",
                reason: format!(
                    "this request needs resampling ({}x{} -> {}x{}) and no filter was given. \
                     No metadata distinguishes a fluorescence channel from a categorical label \
                     mask, and area-averaging a mask invents class IDs, so the filter is never \
                     guessed. Name a filter, or read a stored level, which never resamples.",
                    plan.rect.width(),
                    plan.rect.height(),
                    plan.output.0,
                    plan.output.1
                ),
            })?)
        } else {
            None
        };

        // Resampling always operates on 2-D interleaved pixels. Decode straight
        // to Interleaved when resampling so planar requests do not transpose
        // Interleaved -> Planar -> Interleaved -> Planar.
        let decode_layout = if needs_resample { ChannelStorage::Interleaved } else { plan.layout };

        // A hypercube request goes through `decode_nd`; a single plane keeps
        // the 2-D path, which is what every tile walk and every ordinary region
        // read produces.
        let decoded = if region.is_hypercube() {
            let nd = region.nd_selection(self.channels());
            nd.validate(&self.desc.axes, "petunia")?;
            if needs_resample && (nd.t_len() != 1 || nd.z_len() != 1) {
                let shape = [nd.t_len(), nd.z_len(), plan.rect.height(), plan.rect.width(), nd.c_len()];
                return Err(Error::InvalidOperation {
                    operation: "Image::read",
                    reason: format!(
                        "resampling a multi-plane read is not supported (shape {shape:?}); read one \
                         plane at a time"
                    ),
                });
            }
            backend.decode_nd(plan.rect, nd, decode_layout)?
        } else {
            backend.decode(plan.rect, sel, decode_layout)?
        };
        match filter {
            None => Ok(decoded),
            Some(filter) => resample(decoded, plan.output, filter, plan.layout),
        }
    }

    // --- tile iteration --------------------------------------------------

    /// Resolve a [`Tiles`] spec against this image.
    ///
    /// Returns a plan rather than an iterator so the serial and parallel
    /// drivers share one definition of what the grid is and cannot drift.
    pub fn tile_plan(&self, spec: Tiles) -> Result<TilePlan> {
        if spec.has_conflicting_resolution() {
            return Err(Error::InvalidOperation {
                operation: "Image::tiles",
                reason: "resolution specified twice; use one of .level / .mpp / .mag / \
                         .downsample"
                    .into(),
            });
        }
        if self.levels.is_empty() {
            return Err(Error::InvalidFormat("image has no levels".into()));
        }
        // The destination grid, when the request names one either way.
        let mut want: Option<(u32, u32)> = None;
        let level = match spec.resolution().map(crate::region::At::asked) {
            Some(Asked::Level(k)) => {
                if k >= self.levels.len() {
                    return Err(Error::OutOfBounds {
                        axis: "level",
                        index: k as u32,
                        bound: self.levels.len() as u32,
                    });
                }
                k
            }
            None => 0,
            Some(Asked::Target(target)) => {
                let res = self.resolve(target)?;
                // A physical target names a pixel size the pyramid rarely holds
                // exactly. `res.dimensions` is that size; walking the stored
                // level instead would answer a different question.
                want = Some(res.dimensions);
                res.level
            }
        };
        self.check_level(level)?;
        let backend = Arc::clone(&self.levels[level]);
        let info = backend.info();
        let (lw, lh) = (info.width, info.height);
        // An explicit extent wins over one implied by a resolution: the caller
        // who states a grid has already decided.
        let want = spec.extent_of().or(want);
        // A native grid walks whatever the level stores; a sized grid walks the
        // requested tile in grid pixels.
        let tile = spec.tile_size().unwrap_or((info.tile_width, info.tile_height));
        if tile.0 == 0 || tile.1 == 0 {
            return Err(Error::InvalidOperation {
                operation: "Image::tiles",
                reason: format!("tile size must be non-zero, got {}x{}", tile.0, tile.1),
            });
        }
        let selection = Selection::new(
            spec.plane_of(),
            spec.channels().unwrap_or((0, self.channels().max(1))),
        );
        selection.validate(&self.desc.axes, "petunia")?;
        let layout = spec.layout().unwrap_or_else(|| self.levels[level].native_layout());

        // A destination equal to the level is not a rescale, however it was
        // named - so `.mpp()` that lands exactly on a stored level still takes
        // the plain path and never allocates a resampler.
        let serve = match want {
            Some(dst) if dst != (lw, lh) => {
                let filter = spec.filter_of().ok_or_else(|| Error::InvalidOperation {
                    operation: "Image::tiles",
                    reason: format!(
                        "this grid needs resampling ({lw}x{lh} -> {}x{}) and no filter was \
                         given. No metadata distinguishes a fluorescence channel from a \
                         categorical label mask, and area-averaging a mask invents class IDs, \
                         so the filter is never guessed. Name a filter, or walk a stored level, \
                         which never resamples.",
                        dst.0, dst.1
                    ),
                })?;
                Serve::Rescaled(crate::tiles::Rescale {
                    plan: crate::resample::ResamplePlan::new((lw, lh), dst, filter)?,
                    dst,
                    layout,
                })
            }
            _ => Serve::Stored { layout },
        };
        // The grid tiles the destination when rescaling, the level otherwise.
        let (gw, gh) = match &serve {
            Serve::Rescaled(r) => r.dst,
            Serve::Stored { .. } => (lw, lh),
        };
        Ok(TilePlan {
            backend,
            selection,
            tile,
            cols: gw.div_ceil(tile.0),
            rows: gh.div_ceil(tile.1),
            level_dims: (lw, lh),
            base_dims: self.dimensions(),
            serve,
            threads: spec.thread_count(),
        })
    }

    /// Walk tiles serially.
    ///
    /// The returned iterator owns its backend, so it is `'static` and can move
    /// into a task.
    ///
    /// A grid no stored level serves exactly, such as a pixel size between
    /// levels or an explicit [`Tiles::extent`], is walked as a seam-free
    /// rescale of the nearest level. Each tile is resampled through whole-axis
    /// weight tables, so the mosaic is byte-identical to resampling the level
    /// in one piece.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`] for a contradictory grid, a zero tile size,
    /// or a rescale with no [`filter`](Tiles::filter);
    /// [`Error::OutOfBounds`] for a level past the pyramid.
    pub fn tiles(&self, spec: Tiles) -> Result<TileIter> {
        Ok(TileIter::new(self.tile_plan(spec)?))
    }

    /// Walk tiles in parallel, calling `f` once per tile.
    ///
    /// # Errors
    ///
    /// As [`Image::tiles`], plus the first error any worker or `f` returns.
    pub fn par_tiles<F>(&self, spec: Tiles, f: F) -> Result<()>
    where
        F: Fn(Tile) -> Result<()> + Sync,
    {
        let threads = spec
            .thread_count()
            .unwrap_or_else(crate::concurrency::inner_parallelism);
        let plan = self.tile_plan(spec)?;
        par_tiles(&plan, threads, f)
    }

    /// An error where `level` is far larger than its base, which only a damaged
    /// header claims. One row of the base would be millions of rows of such a
    /// level, so a small read of it would set aside gigabytes.
    ///
    /// A level is its base or smaller, except that a small one may be padded to
    /// whole tiles, so one is refused past four times the base and
    /// [`WIDEST_PADDING`].
    fn check_level(&self, level: usize) -> Result<()> {
        let (g, base) = (&self.geometry[level], self.dimensions());
        let larger = |level: u32, base: u32| level > WIDEST_PADDING && u64::from(level) > 4 * u64::from(base);
        if larger(g.width, base.0) || larger(g.height, base.1) {
            return Err(Error::InvalidFormat(format!(
                "level {level} is {}x{}, larger than its {}x{} base",
                g.width, g.height, base.0, base.1
            )));
        }
        Ok(())
    }

    /// The [`ReadPlan`] a request lowers to.
    ///
    /// Private, so a caller never has to reason about how a [`Region`]
    /// resolves.
    fn plan(&self, region: &Region) -> Result<ReadPlan> {
        if region.has_conflicting_resolution() {
            return Err(Error::InvalidOperation {
                operation: "Image::read",
                reason: "resolution specified twice - .level / .mpp / .mag / .downsample are \
                         alternative ways to name one thing; use one"
                    .into(),
            });
        }
        if self.levels.is_empty() {
            return Err(Error::InvalidFormat("image has no levels".into()));
        }
        region.check_ranges()?;
        let base = self.dimensions();
        let (has_f, has_o, has_r) = region.slots();
        if has_f && has_o && has_r {
            return Err(Error::InvalidOperation {
                operation: "Image::read",
                reason: "over-determined: a footprint, an output size and a resolution fix \
                         each other, so give exactly two"
                    .into(),
            });
        }
        if !has_f && !has_o {
            return Err(Error::InvalidOperation {
                operation: "Image::read",
                reason: "nothing to read: give a footprint (.to / bbox / all) or an output \
                         size (.size / .fit)"
                    .into(),
            });
        }

        // ---- the slide rectangle, and how many pixels come back ----
        let (slide, output) = self.footprint_and_output(region, base)?;
        if slide.is_empty() || output.0 == 0 || output.1 == 0 {
            return Err(Error::InvalidOperation {
                operation: "Image::read",
                reason: format!(
                    "empty request: slide rect {}x{} -> output {}x{}",
                    slide.width(), slide.height(), output.0, output.1
                ),
            });
        }

        // ---- which stored level serves it ----
        let level = match region.resolution() {
            Some(crate::region::At::Level(k)) => {
                if k >= self.levels.len() {
                    return Err(Error::OutOfBounds {
                        axis: "level",
                        index: k as u32,
                        bound: self.levels.len() as u32,
                    });
                }
                k
            }
            // Every other spelling, and the size-derived case, reduce to a
            // downsample; pick the coarsest level that still reaches it.
            _ => {
                let want = (slide.width() as f64 / output.0 as f64)
                    .min(slide.height() as f64 / output.1 as f64)
                    .max(1.0);
                resolve_levels(
                    &self.geometry,
                    &self.metadata,
                    Target::Downsample(want),
                    true,
                )?
                .level
            }
        };

        self.check_level(level)?;
        let g = self.geometry[level];
        let (x0, w) = project_span(slide.x0, slide.x1, g.width, base.0);
        let (y0, h) = project_span(slide.y0, slide.y1, g.height, base.1);
        let rect = LevelRect::new(x0, y0, x0 + w, y0 + h).clamped_to(g.width, g.height);

        // `.level(k)` promises the stored pixels: the output is whatever the
        // projection yields, never a resample.
        let output = match region.resolution() {
            Some(crate::region::At::Level(_)) => (rect.width(), rect.height()),
            _ => output,
        };

        let channels = region.channels().unwrap_or((0, self.channels().max(1)));
        Ok(ReadPlan {
            level,
            rect,
            output,
            selection: Selection::new(region.plane_of(), channels),
            // Default to whatever this level serves for free.
            layout: region
                .layout()
                .unwrap_or_else(|| self.levels[level].native_layout()),
        })
    }

    /// Resolve the two of `{footprint, output, resolution}` that were given
    /// into a slide rectangle and an output size.
    fn footprint_and_output(
        &self,
        region: &Region,
        base: (u32, u32),
    ) -> Result<(SlideRect, (u32, u32))> {
        let anchor = region.anchor();
        match region.footprint_in(base) {
            // A footprint is present: the output follows from the resolution,
            // or from an explicit size / fit.
            Some(footprint) => {
                let (fw, fh) = (footprint.width(), footprint.height());
                let out = if let Some((w, h)) = region.output_size() {
                    (w, h)
                } else if let Some(edge) = region.output_fit() {
                    fit(fw, fh, edge)
                } else {
                    let (dx, dy) = self.downsample_for(region)?;
                    (
                        ((fw as f64 / dx).round() as u32).max(1),
                        ((fh as f64 / dy).round() as u32).max(1),
                    )
                };
                Ok((footprint, out))
            }
            // Anchor only: the output size and the resolution imply the
            // footprint.
            None => {
                let (w, h) = region.output_size().ok_or_else(|| Error::InvalidOperation {
                    operation: "Image::read",
                    reason: "an anchor alone needs .size(w, h); .fit() has no footprint to \
                             fit into"
                        .into(),
                })?;
                let (dx, dy) = self.downsample_for(region)?;
                // A footprint the image's edge cuts short returns the pixels
                // of the part inside, at the resolution asked, as a rectangle
                // cut by the edge does, and not that part stretched to the
                // size asked.
                let span = |count: u32, d: f64, room: u32| {
                    let want = ((count as f64 * d).round() as u32).max(1);
                    let got = want.min(room);
                    let out = if got < want { ((got as f64 / d).round() as u32).max(1).min(count.max(1)) } else { count };
                    (got, out)
                };
                let (fw, ow) = span(w, dx, base.0.saturating_sub(anchor.0));
                let (fh, oh) = span(h, dy, base.1.saturating_sub(anchor.1));
                Ok((SlideRect::from_xywh(anchor.0, anchor.1, fw, fh), (ow, oh)))
            }
        }
    }

    /// The level-0 downsample a request implies.
    ///
    /// Level 0 when unstated.
    fn downsample_for(&self, region: &Region) -> Result<(f64, f64)> {
        Ok(match region.resolution().map(crate::region::At::asked) {
            None => (1.0, 1.0),
            Some(Asked::Level(k)) => {
                let d = self.level_downsample(k).ok_or_else(|| Error::OutOfBounds {
                    axis: "level",
                    index: k as u32,
                    bound: self.levels.len() as u32,
                })?;
                (d, d)
            }
            Some(Asked::Target(target)) => crate::resolution::target_downsample(&self.metadata, target)?,
        })
    }
}

impl std::fmt::Debug for Image {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (w, h) = self.dimensions();
        f.debug_struct("Image")
            .field("index", &self.index)
            .field("role", &self.desc.role)
            .field("dimensions", &(w, h))
            .field("levels", &self.levels.len())
            .finish()
    }
}

/// Aspect-preserving fit into a longest-edge budget.
fn fit(w: u32, h: u32, max_edge: u32) -> (u32, u32) {
    let edge = w.max(h);
    if edge == 0 || edge <= max_edge {
        return (w.max(1), h.max(1));
    }
    let s = max_edge as f64 / edge as f64;
    (
        ((w as f64 * s).round() as u32).max(1),
        ((h as f64 * s).round() as u32).max(1),
    )
}

/// Resample a decoded array to `output`.
///
/// Goes through the 2-D interleaved resampler, converting layout around it
/// where needed. Multi-plane arrays are refused rather than resampled per plane
/// in a way the caller did not ask for.
fn resample(
    src: Array,
    output: (u32, u32),
    filter: Filter,
    want: ChannelStorage,
) -> Result<Array> {
    let shape = src.shape();
    if shape[crate::array::T] != 1 || shape[crate::array::Z] != 1 {
        return Err(Error::InvalidOperation {
            operation: "Image::read",
            reason: format!(
                "resampling a multi-plane read is not supported (shape {shape:?}); read one \
                 plane at a time"
            ),
        });
    }
    let inter = src.to_layout(ChannelStorage::Interleaved);
    Ok(crate::resample::resize(&inter, output, filter)?.to_layout(want))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A source that counts the ranges read from it, and refuses any that
    /// runs past its end.
    struct Counted(Vec<u8>, std::sync::atomic::AtomicUsize);

    impl crate::Source for Counted {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }
        fn range(&self, offset: u64, len: usize) -> Result<std::borrow::Cow<'_, [u8]>> {
            self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let at = offset as usize;
            self.0.get(at..at + len).map(std::borrow::Cow::Borrowed).ok_or_else(|| Error::InvalidFormat("past the end".into()))
        }
    }

    /// A profile left in the file is read when it is first asked for, once,
    /// whoever holds a copy of the handle; one that cannot be read is no
    /// profile; and bytes a reader holds are handed back as they are.
    #[test]
    fn a_stored_profile_is_read_once_when_asked_for() {
        let bytes: Vec<u8> = (0..200u8).collect();
        let source = Arc::new(Counted(bytes.clone(), Default::default()));
        let reads = || source.1.load(std::sync::atomic::Ordering::Relaxed);
        let profile = IccProfile::stored(source.clone(), 40, 100);
        let shared = profile.clone();
        assert_eq!(reads(), 0, "nothing is read to make or copy it");
        assert_eq!(profile.bytes(), Some(&bytes[40..140]));
        assert_eq!(shared.bytes(), Some(&bytes[40..140]));
        assert_eq!(profile.bytes(), Some(&bytes[40..140]));
        assert_eq!(reads(), 1, "one read serves every copy and every call");
        assert_eq!(format!("{profile:?}"), "IccProfile(100 bytes at 40)");

        let lost = IccProfile::stored(source.clone(), 150, 100);
        assert_eq!(lost.bytes(), None);
        assert_eq!(lost.bytes(), None);
        assert_eq!(reads(), 2, "a read that failed is not tried again");

        let held = IccProfile::from(vec![1u8, 2, 3]);
        assert_eq!(held.bytes(), Some(&[1u8, 2, 3][..]));
        assert_eq!(reads(), 2);
    }

    /// A reader's notes reach the caller, and survive the one operation that
    /// rebuilds a scan around new metadata.
    #[test]
    fn notes_ride_along_with_the_scan() {
        let scan = Scan::from_parts(Vec::new(), Metadata::default(), 0);
        assert!(scan.notes().is_empty());

        let scan = scan.with_notes(vec![Note::material("Skipping the macro image")]);
        assert_eq!(scan.notes().len(), 1);

        let overlaid = scan.with_metadata(Metadata::default());
        assert_eq!(overlaid.notes(), scan.notes());
    }

    /// A one-channel level whose every pixel is the thread budget its decode
    /// ran under.
    struct BudgetLevel(crate::LevelInfo);

    impl LevelBackend for BudgetLevel {
        fn info(&self) -> &crate::LevelInfo {
            &self.0
        }

        fn decode(&self, rect: crate::LevelRect, _: crate::Selection, layout: ChannelStorage) -> Result<Array> {
            let n = crate::concurrency::inner_parallelism().min(255) as u8;
            let len = rect.width() as usize * rect.height() as usize;
            Array::from_raw(vec![n; len], [1, 1, rect.height(), rect.width(), 1], layout, crate::SampleType::U8)
        }
    }

    #[test]
    fn a_serial_walk_gives_each_read_the_budget_it_named() {
        let scan = budget_scan(16, 8);
        let image = scan.default_image().unwrap();
        let budgets = |spec: Tiles| -> Vec<usize> {
            image.tiles(spec).unwrap().map(|t| t.unwrap().pixels.as_slice()[0] as usize).collect()
        };
        assert_eq!(budgets(Tiles::size(8, 8).level(0).threads(3)), vec![3; 4]);
        let ambient = crate::concurrency::inner_parallelism().min(255);
        assert_eq!(budgets(Tiles::size(8, 8).level(0)), vec![ambient; 4]);
        assert_eq!(crate::concurrency::inner_parallelism().min(255), ambient, "the budget ends with each read");
    }

    /// A level far larger than its base is a damaged header. A small read or a
    /// tile walk of it is an error before its pixels are asked for, and the
    /// base still reads, as does a small level padded past a smaller base.
    #[test]
    fn a_level_far_larger_than_its_base_is_an_error() {
        let scan = |level: (u32, u32)| scan_of(&[(64, 64), level], 8);
        let tall = scan((16, 799_606_288));
        let image = tall.default_image().unwrap();
        let row = Region::bbox(0, 0, 64, 1);
        let refused = |e: Option<Error>| {
            let e = e.expect("an error").to_string();
            assert!(e.contains("larger than its 64x64 base"), "{e}");
        };
        refused(image.read(row.level(1)).err());
        refused(image.read_into(row.level(1), &mut [0; 64]).err());
        refused(image.read_reduced(1, 1).err());
        refused(image.tiles(Tiles::size(8, 8).level(1)).err());
        refused(image.tiles(Tiles::size(8, 8).downsample(4.0).filter(crate::resample::Filter::Box)).err());
        assert_eq!(image.read(row.level(0)).unwrap().shape(), [1, 1, 1, 64, 1]);

        let padded = scan((32, 512));
        assert_eq!(padded.default_image().unwrap().read(row.level(1)).unwrap().shape(), [1, 1, 8, 32, 1]);
    }

    /// A slide whose pixels are not square is asked for one pixel size. A
    /// region and a tile grid read that target the same way, each axis by
    /// its own pixel size.
    #[test]
    fn a_region_and_a_tile_grid_read_a_target_alike() {
        let mut metadata = Metadata::default();
        metadata.insert(crate::metadata::MPP_X, "0.25");
        metadata.insert(crate::metadata::MPP_Y, "0.5");
        let scan = budget_scan(64, 8).with_metadata(metadata);
        // The overlay by name asserts the same two values.
        let named = budget_scan(64, 8).with_mpp(0.25, 0.5);
        assert_eq!(named.default_image().unwrap().resolve(Target::Mpp(1.0)).unwrap().dimensions, (16, 32));
        let powered = named.with_objective_power(40.0);
        assert_eq!(powered.metadata().get(crate::metadata::OBJECTIVE_POWER), Some("40"));
        assert_eq!(powered.metadata().get(crate::metadata::MPP_Y), Some("0.5"));
        let image = scan.default_image().unwrap();
        let filter = crate::resample::Filter::Nearest;
        // 1 micron a pixel is a quarter of the width and half the height.
        let want = image.resolve(Target::Mpp(1.0)).unwrap().dimensions;
        assert_eq!(want, (16, 32));
        let region = scan.read(Region::all().mpp(1.0).filter(filter)).unwrap();
        assert_eq!((region.width(), region.height()), want);
        let tiles = image.tiles(Tiles::size(16, 16).mpp(1.0).filter(filter)).unwrap();
        assert_eq!(tiles.tile_grid(), (1, 2));
        // And both refuse the same targets with the same error.
        for bad in [0.0, f64::NAN] {
            assert!(matches!(scan.read(Region::all().mpp(bad).filter(filter)), Err(Error::InvalidOperation { .. })));
            assert!(matches!(image.tiles(Tiles::size(16, 16).mpp(bad).filter(filter)), Err(Error::InvalidOperation { .. })));
        }
    }

    /// A `t` or `z` range that holds no plane is an error, and not a read of
    /// the plane it starts at.
    #[test]
    #[allow(clippy::reversed_empty_ranges)] // an inverted range is what is asked for
    fn a_range_of_no_planes_is_an_error() {
        let scan = budget_scan(8, 8);
        for region in [Region::all().level(0).t(0..0), Region::all().level(0).z(0..0), Region::all().level(0).z(1..0)] {
            assert!(matches!(scan.read(region), Err(Error::Parse(_))));
        }
        let mut buf = [0u8; 64];
        assert!(matches!(scan.default_image().unwrap().read_into(Region::all().level(0).t(0..0), &mut buf), Err(Error::Parse(_))));
        assert!(scan.read(Region::all().level(0).t(0..1).z(0..1)).is_ok(), "a range of one plane reads it");
    }

    /// An anchored read the image's edge cuts short returns the part inside
    /// at the resolution asked, as the same rectangle given by its corners
    /// does, and one wholly outside is an error.
    #[test]
    fn an_anchored_read_at_an_edge_returns_the_part_inside() {
        let scan = budget_scan(64, 8);
        let size = |r: Region| scan.read(r).map(|a| (a.width(), a.height()));
        // Inside the image: exactly the size asked.
        assert_eq!(size(Region::at(8, 8).size(16, 16)).unwrap(), (16, 16));
        // 8 pixels left of the right edge, 4 above the bottom.
        assert_eq!(size(Region::at(56, 60).size(16, 16)).unwrap(), (8, 4));
        assert_eq!(size(Region::at(56, 60).to(72, 76)).unwrap(), (8, 4), "the same rectangle by its corners");
        // At a downsample of 2, the 8 x 4 slide pixels inside are 4 x 2.
        let half = Region::at(56, 60).size(16, 16).downsample(2.0).filter(crate::resample::Filter::Box);
        assert_eq!(size(half).unwrap(), (4, 2));
        // An anchor past the image has nothing to return.
        assert!(matches!(size(Region::at(64, 0).size(16, 16)), Err(Error::InvalidOperation { .. })));
    }

    #[test]
    fn a_region_refuses_a_downsample_that_is_not_a_positive_number() {
        let scan = budget_scan(8, 8);
        for d in [0.0, -2.0, f64::NAN, f64::INFINITY] {
            let got = scan.read(Region::all().downsample(d));
            assert!(matches!(got, Err(Error::InvalidOperation { .. })), "downsample {d}");
        }
        assert!(scan.read(Region::all().downsample(1.0)).is_ok());
    }

    /// A scan of one [`BudgetLevel`] of `size` pixels square stored in `tile`-pixel tiles.
    fn budget_scan(size: u32, tile: u32) -> Scan {
        scan_of(&[(size, size)], tile)
    }

    /// A scan of one [`BudgetLevel`] for each of `dims`, the first the base.
    fn scan_of(dims: &[(u32, u32)], tile: u32) -> Scan {
        let axes = crate::Axes { c: crate::AxisExtent::full(1), ..crate::Axes::default() };
        let photometric = crate::Photometric::from_samples(1);
        let info = |&(width, height): &(u32, u32)| crate::LevelInfo {
            width,
            height,
            tile_width: tile,
            tile_height: tile,
            downsample: f64::from(dims[0].0) / f64::from(width),
            sample_type: crate::SampleType::U8,
            channel_storage: ChannelStorage::Interleaved,
            photometric,
            axes,
        };
        let desc = crate::ImageDesc {
            role: crate::ImageRole::Pyramid,
            name: None,
            base_dimensions: dims[0],
            level_count: dims.len(),
            sample_type: crate::SampleType::U8,
            channel_storage: ChannelStorage::Interleaved,
            photometric,
            axes,
        };
        let parts = ImageParts {
            desc,
            levels: dims.iter().map(|d| Arc::new(BudgetLevel(info(d))) as Arc<dyn LevelBackend>).collect(),
            channels: Vec::new(),
            icc_profile: None,
            default_plane: crate::axes::Plane::ZERO,
        };
        Scan::from_parts(vec![parts], Metadata::default(), 0)
    }

    #[test]
    fn a_region_thread_budget_holds_for_its_read_only() {
        let scan = budget_scan(8, 8);
        let budget = |r: Region| scan.read(r.level(0)).unwrap().as_slice()[0] as usize;
        assert_eq!(budget(Region::all().threads(3)), 3);
        assert_eq!(budget(Region::all().threads(0)), 1, "a zero budget means one thread");
        let ambient = crate::concurrency::inner_parallelism().min(255);
        assert_eq!(budget(Region::all()), ambient, "the budget ends with its read");
    }

    /// A level with no reduced path answers `None`, and a reduction outside
    /// 1 to 3 is refused before the backend is asked.
    #[test]
    fn a_reduced_read_falls_back_or_refuses() {
        let scan = budget_scan(16, 8);
        let image = scan.default_image().unwrap();
        assert!(image.read_reduced(0, 1).unwrap().is_none());
        for shift in [0, 4] {
            assert!(matches!(image.read_reduced(0, shift), Err(Error::InvalidOperation { .. })), "shift {shift}");
        }
    }

    /// A parallel walk gives a decode all of its threads once fewer jobs are
    /// left to start than there are threads, whether they are chunks or tiles.
    #[test]
    fn a_tile_walk_gives_its_last_jobs_every_thread() {
        let walk = |size: u32, tile: u32, threads: usize| {
            let scan = budget_scan(size, tile);
            let seen = std::sync::Mutex::new(Vec::new());
            let spec = crate::Tiles::size(4, 4).level(0).threads(threads);
            let image = scan.default_image().unwrap();
            image
                .par_tiles(spec, |t| {
                    seen.lock().unwrap().push(t.pixels.as_slice()[0] as usize);
                    Ok(())
                })
                .unwrap();
            let mut seen = seen.into_inner().unwrap();
            seen.sort_unstable();
            seen
        };
        // One 8-px chunk cropped into four tiles, so one worker with all six threads.
        assert_eq!(walk(8, 8, 6), [6; 4]);
        // Four 4-px stored tiles, so four of the eight threads have none.
        assert_eq!(walk(8, 4, 8), [8; 4]);
        // Sixteen tiles on eight threads. The last seven start with a thread
        // left over, and the nine before them on one thread each.
        assert_eq!(walk(16, 4, 8), [[1; 9].as_slice(), &[8; 7]].concat());
    }

    #[test]
    fn fit_preserves_aspect_and_never_returns_zero() {
        assert_eq!(fit(4000, 2000, 512), (512, 256));
        assert_eq!(fit(2000, 4000, 512), (256, 512));
        assert_eq!(fit(100, 50, 512), (100, 50), "already under budget");
        assert_eq!(fit(1, 10_000, 512), (1, 512), "a sliver keeps one pixel");
        assert_eq!(fit(0, 0, 512), (1, 1));
    }

    /// Every level pixel must survive the level to slide to level round trip.
    ///
    /// This is the property `slide_rect` exists to hold, and the one that
    /// breaks if the inverse map floors. A flooring version returns a slide x
    /// that projects back to `x - 1`, so a level-local read silently takes the
    /// neighbouring pixel. The awkward ratios here are ones that ship.
    #[test]
    fn a_level_rect_round_trips_through_slide_space() {
        for &(base, lvl) in &[
            (4000u32, 4000u32),
            (4000, 2000),
            (4000, 1000),
            (4000, 125),
            (2220, 555),
            (1024, 341),
            (1000, 333),
            (999, 37),
            (65535, 7),
        ] {
            for x in 0..lvl {
                let slide = crate::region::level_to_base(x, lvl, base);
                let back = crate::region::base_to_level(slide, lvl, base);
                assert_eq!(
                    back, x,
                    "level {lvl}/{base}: pixel {x} -> slide {slide} -> {back}"
                );
                assert!(slide < base, "level {lvl}/{base}: pixel {x} left the slide");
            }
        }
    }
}
