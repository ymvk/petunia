// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! One rendered pyramid level.
//!
//! MIRAX has no fixed-pitch tile grid. Each tile is a sub-tile of a camera
//! frame, and its placement in level pixel space comes from a per-camera record
//! in the slide-position buffer plus a constant offset within that frame. A
//! level's placements are computed from its record in `Index.dat` a band of
//! camera rows at a time, each band when a read first reaches it, and a decode
//! iterates the intersecting placements and pastes each into the output.
//!
//! A sub-tile's position is the position of the camera frame that captured it,
//! plus its offset within that frame.
//!
//! ```text
//! xp = xx / divisions             # camera column
//! yp = yy / divisions             # camera row
//! cp = yp * (images_x / divisions) + xp
//! pos0_x = positions[cp].x + image_w0 * (xx - xp * divisions)
//! pos0_y = positions[cp].y + image_h0 * (yy - yp * divisions)
//! pos_x  = pos0_x / image_concat[level]
//! pos_y  = pos0_y / image_concat[level]
//! ```
//!
//! `image_w0` and `image_h0` are the level-0 sub-tile size from the digitizer
//! dimensions, and `xx` and `yy` are the sub-tile coordinates at this level.
//! Camera positions are in camera-image pixels, as the position buffer hands
//! them over even for a slide re-saved at a reduced resolution, so the final
//! division brings them into this level's pixel space.
//!
//! Adjacent tiles within a camera frame paste edge to edge. At camera-frame
//! boundaries the decoded tiles overlap by `OVERLAP_X` and `OVERLAP_Y`. Each
//! placement owns only the slot from its camera position to the next camera's
//! position, and a decode pastes the source at 1:1 and crops the redundant
//! overlap tail, which the next frame's tile covers. Later tiles win the shared
//! pixels.
//!
//! Below the base level a position falls between pixels, and so can the start
//! of a cut once an image is cut a fraction of a pixel wide, so a decode
//! samples the source there through two taps on each axis. Those taps stay in
//! the placement's cut, except on an axis where the level's frames overlap by
//! under a pixel, where the next frame beyond the cut is the better sample.
//!
//! Empty grid cells, where no image entry exists or the position record carries
//! the ghost origin, are filled with the level's `IMAGE_FILL_COLOR_BGR`.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

thread_local! {
    /// Per-thread scratch buffers reused across shifted placement paints.
    static PAINT_SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

use petunia_core::cache::{OnceValue, Releasable};
use petunia_core::{Array, MmapSource};
use petunia_core::schedule::{self, Canvas, Job, Paste};
use petunia_core::{Axes, AxisExtent, ChannelStorage, Error, LevelInfo, LevelRect, Photometric, Plane, Result, SampleType, TileCache, TileKey};

mod paint;
mod placer;

use paint::{paint, Scratch};
use placer::Placer;

/// Budget for a slide's decoded MIRAX source images, which its levels share.
///
/// A region read touches the handful of source blobs its placements land in,
/// so the working set is small; 32 MiB matches the DICOM frame cache and the
/// conventional tile-cache size of mature slide readers, and is the most a
/// slide's decoded images hold however many of its levels are read.
pub(crate) const DEFAULT_IMAGE_CACHE_BYTES: usize = 32 * 1024 * 1024;

/// How many placements a level keeps on the word of the manifest alone.
///
/// They take an eighth of what the slide keeps in decoded images, 4 MiB, which
/// is some 100,000 placements. Each comes from one camera, and at 40x frames of
/// 1360 x 1024 pixels cover the 25 x 50 mm of a slide beside its label in some
/// 77,000, so a scan without position records has its placements kept as well.
const KEPT_UNPROVEN: usize = DEFAULT_IMAGE_CACHE_BYTES / 8 / size_of::<(u64, Placement)>();

use crate::codec::{decode_tile, TileCodec};
use crate::data_files::DataFiles;
use crate::index::{self, HierEntry, HierRecord};
use crate::positions::PositionBuffer;
use crate::pyramid::{Pyramid, PyramidLevel};

/// One rendered tile placement, 32 bytes.
///
/// Many placements may share the same underlying image blob (when
/// `tiles_per_image > 1`). A level holds one per stored sub-tile, tens of
/// thousands at level 0, and a read of a freshly opened level builds them
/// all, so positions are 32-bit and the data file's number and the sizes
/// within a source image 16-bit, which [`Placement::new`] checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Placement {
    /// Data file index.
    file: u16,
    /// Byte offset of the codec-encoded blob inside the file.
    offset: u32,
    /// Byte length of the blob.
    length: u32,
    /// Top-left in level pixel coords (signed because positions can
    /// be slightly negative when the scanned region starts past the
    /// origin).
    pos_x: i32,
    pos_y: i32,
    /// Top-left in the decoded source image's pixel grid.
    src_x: u16,
    src_y: u16,
    /// Source crop dimensions (round-formula partition of the
    /// decoded image).
    src_width: u16,
    src_height: u16,
    /// Destination dimensions in level pixels = the level-pixel distance to the
    /// next camera position (rounded).
    ///
    /// Adjacent placements butt-edge by construction. This is normally SMALLER
    /// than `src_width` and `src_height` by the camera-frame overlap, meaning
    /// `OVERLAP_X` and `OVERLAP_Y` at this level, so `decode` crops the source
    /// to this slot at 1:1 and drops the overlap tail.
    dst_width: u16,
    dst_height: u16,
    /// How far the source's true top-left lies past `pos_x` and `pos_y`, in
    /// 128ths of a pixel, less than a pixel either way. A level below the base
    /// divides the base's camera positions, so the true position falls between
    /// pixels, and so can the true start of the cut, and [`paint`] samples the
    /// source there.
    shift_x: i8,
    shift_y: i8,
}

const _: () = assert!(std::mem::size_of::<Placement>() == 32);

impl Placement {
    /// The placement of `entry`'s image at `pos`, `shift` past it, cut to `src`
    /// (`x`, `y`, width, height) and owning a `dst` slot.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] for a position or a size past what a
    /// placement stores, which no level of a real slide reaches.
    fn new(
        entry: &HierEntry,
        (x, y): (i64, i64),
        (shift_x, shift_y): (i8, i8),
        src: (u32, u32, u32, u32),
        (dst_w, dst_h): (u32, u32),
    ) -> Result<Placement> {
        let too_large = || {
            Error::InvalidFormat(format!(
                "MIRAX: a tile at ({x}, {y}), {}x{} px of its image into a {dst_w}x{dst_h} slot, \
                 in data file {}, is past what a placement holds",
                src.2, src.3, entry.file
            ))
        };
        let short = |v: u32| u16::try_from(v).map_err(|_| too_large());
        Ok(Placement {
            file: short(entry.file)?,
            offset: entry.offset,
            length: entry.length,
            pos_x: i32::try_from(x).map_err(|_| too_large())?,
            pos_y: i32::try_from(y).map_err(|_| too_large())?,
            src_x: short(src.0)?,
            src_y: short(src.1)?,
            src_width: short(src.2)?,
            src_height: short(src.3)?,
            dst_width: short(dst_w)?,
            dst_height: short(dst_h)?,
            shift_x,
            shift_y,
        })
    }

    /// Whether `other` is cut from the same stored image.
    fn shares_source(&self, other: &Placement) -> bool {
        (self.file, self.offset) == (other.file, other.offset)
    }

    /// Whether the placement paints any of `rect` (`x0`, `y0`, `x1`, `y1`).
    fn meets(&self, (x0, y0, x1, y1): (i64, i64, i64, i64)) -> bool {
        let (px, py) = (i64::from(self.pos_x), i64::from(self.pos_y));
        let (w, h) = (i64::from(self.dst_width), i64::from(self.dst_height));
        x0.max(px) < x1.min(px + w) && y0.max(py) < y1.min(py + h) && self.src_width != 0 && self.src_height != 0
    }
}

/// One MIRAX pyramid level.
///
/// Serves `LevelBackend::decode` via the painter's-algorithm placement walk
/// described in this module's docs.
pub struct MrxsLevel {
    info: LevelInfo,
    fill_rgb: u32,
    codec: TileCodec,
    /// Decoded source image dimensions (`DIGITIZER_WIDTH` / `_HEIGHT`
    /// at this level).
    image_w: u32,
    image_h: u32,
    tiles_per_image: u32,
    /// What places the level's tiles, kept until its first read.
    plan: Plan,
    placements: Releasable<Placements>,
    data_files: Arc<DataFiles>,
    /// Cache of decoded source images keyed by `(file, offset)`, which every
    /// level of the slide shares, since no two stored images sit at the same
    /// place.
    ///
    /// Only useful when `tiles_per_image > 1` (i.e. one decoded image produces
    /// multiple placements that overlap a region read).
    ///
    /// The shared `petunia-core` LRU rather than a local map, because it is
    /// bounded by *bytes* rather than entry count. That matters here because
    /// MIRAX source-image sizes vary with `CameraImageDivisionsPerSide`, and
    /// it evicts least-recently-used instead of dropping everything at a
    /// threshold.
    image_cache: Arc<TileCache>,
    /// The stored images read whole and not kept, built at the first such
    /// read.
    seen: Releasable<Seen>,
}

/// How many stored images [`Seen`] tells apart.
const SEEN: usize = 1024;

/// The stored image each slot last saw read whole without being kept, so that
/// a second request for one is told from a first. Two images that share a slot
/// and are read in turn are each taken for a first request, which costs their
/// decode again and nothing else.
struct Seen(Box<[AtomicU64]>);

impl Seen {
    fn new() -> Self {
        Seen((0..SEEN).map(|_| AtomicU64::new(0)).collect())
    }

    /// Whether `unit` is the image its slot saw last, noting it either way.
    fn again(&self, unit: u64) -> bool {
        // Zero is an empty slot, so the unit is noted one up.
        let mark = unit.wrapping_add(1);
        let slot = (unit.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize % SEEN;
        self.0[slot].swap(mark, Ordering::Relaxed) == mark
    }
}

impl std::fmt::Debug for MrxsLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MrxsLevel")
            .field("info", &self.info)
            .field("codec", &self.codec)
            .field("image", &(self.image_w, self.image_h))
            .field("entries", &self.placements.get().map(|p| p.entries.len()))
            .finish()
    }
}

/// What a level's placements are computed from, being its record's pages in
/// `Index.dat` and the camera positions.
struct Plan {
    pyramid: Arc<Pyramid>,
    level: usize,
    index: Arc<MmapSource>,
    head: u32,
    positions: Option<Arc<PositionBuffer>>,
}

impl Plan {
    /// What cuts this level's stored images into placements.
    fn placer(&self) -> Placer<'_> {
        let level0 = self.pyramid.level0();
        Placer::new(
            &self.pyramid,
            &self.pyramid.levels[self.level],
            level0.image_width,
            level0.image_height,
            self.positions.as_deref(),
        )
    }
}

impl MrxsLevel {
    /// Build a level from the parsed pyramid + index record + position buffer.
    ///
    /// `record` is the `HIER_0_VAL_<level_idx>` record of `index`, the mapped
    /// `Index.dat`. The caller is responsible for ensuring `record` matches
    /// `level_idx`.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        pyramid: &Arc<Pyramid>,
        level_idx: u32,
        record: &HierRecord,
        index: &Arc<MmapSource>,
        positions: Option<&Arc<PositionBuffer>>,
        data_files: Arc<DataFiles>,
        image_cache: &Arc<TileCache>,
        photometric: Photometric,
    ) -> Result<Self> {
        let level = pyramid
            .levels
            .get(level_idx as usize)
            .ok_or_else(|| Error::InvalidFormat(format!("MIRAX level {level_idx} not in pyramid")))?;
        let codec = TileCodec::parse(&level.image_format)?;
        let plan = Plan {
            pyramid: Arc::clone(pyramid),
            level: level_idx as usize,
            index: Arc::clone(index),
            head: record.head,
            positions: positions.cloned(),
        };

        // Hint a sensible per-axis tile size for `LevelInfo`. We use
        // the rounded sub-tile dimensions; a `Tiles::size(tw, th)` walk uses
        // a synthetic grid and doesn't need to match the placements' exact
        // f64 size.
        let info_tile_w = (level.tile_w.round() as u32).max(1);
        let info_tile_h = (level.tile_h.round() as u32).max(1);

        let channels: u32 = 3;
        // Storage is always three interleaved 8-bit samples. What those
        // samples *mean* is the caller's business and comes in from the
        // scan: an ordinary slide's are red, green and blue, while a
        // fluorescence slide's are one fluorophore each. See
        // `Scan::photometric_for`.
        let info = LevelInfo {
            width: level.width as u32,
            height: level.height as u32,
            tile_width: info_tile_w,
            tile_height: info_tile_h,
            downsample: level.downsample,
            sample_type: SampleType::U8,
            channel_storage: ChannelStorage::Interleaved,
            photometric,
            axes: Axes { c: AxisExtent::of(channels), ..Axes::default() },
        };

        Ok(Self {
            info,
            fill_rgb: level.fill_rgb,
            codec,
            image_w: level.image_width,
            image_h: level.image_height,
            tiles_per_image: level.tiles_per_image,
            plan,
            placements: Releasable::new(),
            data_files,
            image_cache: Arc::clone(image_cache),
            seen: Releasable::new(),
        })
    }

    /// Number of tile placements at this level, for diagnostics and tests.
    ///
    /// A level keeps no placements when it is cut into more pieces than the slide
    /// has records for, and into more than some 100,000. There the pieces of
    /// cameras that took nothing count too.
    pub fn placement_count(&self) -> usize {
        self.placements().and_then(|p| p.count(&self.plan.placer())).unwrap_or(0)
    }

    /// The level's placements by band, grouped on the first call after it
    /// opens or is released.
    fn placements(&self) -> Result<Arc<Placements>> {
        self.placements.get_or_try_init(|| {
            let entries = index::hier_entries(self.plan.index.as_slice(), self.plan.head)?;
            Ok(Placements::new(&self.plan.placer(), &entries))
        })
    }

    /// Extract the embedded ICC color profile from this level's first tile, if
    /// the tiles are JPEG-encoded and carry an APP2 `ICC_PROFILE`.
    ///
    /// MIRAX has no container-level ICC tag, so the profile (when present)
    /// lives in the JPEG tile APP2 segments; PNG and BMP24 tiles are treated as
    /// profile-less here.
    ///
    /// Header-only parse of a single tile, returning `None` on any error so a
    /// missing or undecodable tile can never fail slide open.
    pub(crate) fn first_tile_icc(&self) -> Option<Vec<u8>> {
        if self.codec != TileCodec::Jpeg {
            return None;
        }
        // The first entry that places anything, without walking the rest. An
        // index may list one image over and over, so the ones that turned out
        // to place nothing are not looked at again.
        let placer = self.plan.placer();
        let (mut first, mut blank) = (None, BTreeSet::new());
        index::visit_hier_entries(self.plan.index.as_slice(), self.plan.head, |entry| {
            if !blank.contains(&entry.image) {
                let _ = placer.place(&entry, |p| {
                    first = Some(p);
                    false
                });
                if first.is_none() {
                    blank.insert(entry.image);
                }
            }
            first.is_none()
        })
        .ok()?;
        let p = first?;
        let bytes = self.data_files.range(u32::from(p.file), p.offset, p.length).ok()?;
        crate::codec::jpeg_icc_profile(&bytes)
    }

    /// Decode the source image that `blob` names by its data file, offset and
    /// length, going through the slide's cache when `cache` is true
    /// (`tiles_per_image > 1` or partial reads), and otherwise from the second
    /// time the image is asked for.
    fn decode_source(&self, blob: (u32, u32, u32), cache: bool) -> Result<Arc<Array>> {
        let (file, offset, length) = blob;
        let unit = (u64::from(file) << 32) | u64::from(offset);
        let key = TileKey::new(0, 0, Plane::ZERO, (0, 3), unit);
        if !cache {
            if let Some(hit) = self.image_cache.get(&key) {
                return Ok(hit);
            }
            // A first request decodes and keeps nothing, which is all a walk
            // over the level pays. A second is a reader coming back to the
            // same place, so that one is kept.
            if !self.seen.get_or_init(Seen::new).again(unit) {
                let bytes = self.data_files.range(file, offset, length)?;
                return Ok(Arc::new(decode_tile(&bytes, self.codec)?));
            }
        }
        self.image_cache.get_or_insert_with(key, || {
            let bytes = self.data_files.range(file, offset, length)?;
            decode_tile(&bytes, self.codec)
        })
    }
}

impl MrxsLevel {
    fn decode_region(&self, y0: u32, y1: u32, x0: u32, x1: u32) -> Result<Array> {
        self.check(y0, y1, x0, x1)?;
        let out_w = x1 - x0;
        let out_h = y1 - y0;
        if out_w == 0 || out_h == 0 {
            return Ok(Array::new([1, 1, out_h, out_w, 3], ChannelStorage::Interleaved, SampleType::U8));
        }

        // The level's fill colour, under whatever the placements paint.
        let painting = self.painting(y0, y1, x0, x1)?;
        let mut out = petunia_core::array::filled_for(out_w as usize * out_h as usize * 3, &self.fill(), painting.jobs.len());
        self.paint_region(&painting, &mut out)?;
        Array::from_raw(out, [1, 1, out_h, out_w, 3], ChannelStorage::Interleaved, SampleType::U8)
    }

    /// The level's fill colour as RGB.
    fn fill(&self) -> [u8; 3] {
        [(self.fill_rgb >> 16) as u8, (self.fill_rgb >> 8) as u8, self.fill_rgb as u8]
    }

    /// Decode the non-empty region `[y0..y1) x [x0..x1)` into `out`, which
    /// holds exactly its RGB pixels, whatever `out` held before.
    fn paste_region(&self, y0: u32, y1: u32, x0: u32, x1: u32, out: &mut [u8]) -> Result<()> {
        let painting = self.painting(y0, y1, x0, x1)?;
        petunia_core::array::fill_for(out, &self.fill(), painting.jobs.len());
        self.paint_region(&painting, out)
    }

    fn check(&self, y0: u32, y1: u32, x0: u32, x1: u32) -> Result<()> {
        if y1 > self.info.height {
            return Err(Error::OutOfBounds {
                axis: "y",
                index: y1,
                bound: self.info.height,
            });
        }
        if x1 > self.info.width {
            return Err(Error::OutOfBounds {
                axis: "x",
                index: x1,
                bound: self.info.width,
            });
        }
        if y0 > y1 || x0 > x1 {
            return Err(Error::Parse(format!(
                "MIRAX invalid region y={y0}..{y1} x={x0}..{x1}"
            )));
        }
        Ok(())
    }

    /// What a read of the region `[y0..y1) x [x0..x1)` paints.
    fn painting(&self, y0: u32, y1: u32, x0: u32, x1: u32) -> Result<Painting<'_>> {
        let rect = (x0 as i64, y0 as i64, x1 as i64, y1 as i64);
        let placements = self.placements()?;
        let placer = self.plan.placer();
        let (pieces, jobs) = placements.pieces(&placer, rect)?;
        Ok(Painting { rect, placer, pieces, crosses: placements.crosses, jobs })
    }

    /// Paint into `out`, the region's RGB pixels already holding the fill
    /// colour.
    fn paint_region(&self, painting: &Painting, out: &mut [u8]) -> Result<()> {
        let Painting { rect, ref placer, ref pieces, crosses, ref jobs } = *painting;
        let (out_w, out_h) = ((rect.2 - rect.0) as u32, (rect.3 - rect.1) as u32);
        let paste_mode = if jobs_overlap(jobs) { Paste::InOrder } else { Paste::Disjoint };
        let cache_all = self.tiles_per_image > 1;
        schedule::run(
            Canvas::new(out, out_w, out_h, 3)?,
            jobs,
            paste_mode,
            |job| {
                let src = match pieces {
                    Pieces::Placed(list) => {
                        let p = &list[job.unit.start];
                        let whole_slot = job.unit.len() == 1
                            && job.dst.width() == u32::from(p.dst_width)
                            && job.dst.height() == u32::from(p.dst_height);
                        self.decode_source((u32::from(p.file), p.offset, p.length), cache_all || !whole_slot)?
                    }
                    Pieces::Images(images) => {
                        let image = &images[job.unit.start];
                        self.decode_source((image.file, image.offset, image.length), true)?
                    }
                };
                if src.width() != self.image_w || src.height() != self.image_h {
                    return Err(Error::InvalidFormat(format!(
                        "MIRAX decoded source image is {}x{}, expected {}x{}",
                        src.width(), src.height(), self.image_w, self.image_h
                    )));
                }
                Ok(src)
            },
            |job, src, dst| {
                let rows = dst.as_mut_slices();
                // The rows of the region this paste is for, which may be a
                // part of the job's.
                let part = (rect.0, rect.1 + i64::from(job.dst.y0), rect.2, rect.1 + i64::from(job.dst.y1));
                PAINT_SCRATCH.with(|cell| {
                    let mut scratch = cell.borrow_mut();
                    let mut paint = |p: &Placement| {
                        paint(p, src, part, (job.dst.x0 as i64, 0), crosses, rows, &mut scratch);
                    };
                    match pieces {
                        Pieces::Placed(list) => list[job.unit.clone()].iter().for_each(paint),
                        Pieces::Images(images) => {
                            // The same pieces were placed to find the job, so
                            // none is past what a placement holds.
                            let _ = placer.place_within(&images[job.unit.start], part, |p| paint(&p));
                        }
                    }
                });
            },
        )
    }
}

/// The placements a read paints, and the images they come from.
struct Painting<'a> {
    /// The region, as its left, top, right and bottom.
    rect: (i64, i64, i64, i64),
    placer: Placer<'a>,
    pieces: Pieces,
    /// Whether a placement may sample across, and down, past its own cut.
    crosses: (bool, bool),
    /// One for each image, whose unit is its run of `pieces`.
    jobs: Vec<Job<Range<usize>>>,
}

/// What a read paints, in the order it paints.
enum Pieces {
    /// The placements that show in the read.
    Placed(Vec<Placement>),
    /// The stored images of a level that keeps no placements. Each is placed
    /// as it is painted.
    Images(Vec<HierEntry>),
}

/// A level's placements, built a band of camera rows at a time.
///
/// A level holds tens of thousands of placements, and a read of a freshly
/// opened level would otherwise build them all, several times the work of a
/// small read. The level's index entries are grouped by the camera row their
/// image starts in, and a band's placements are built on the first read whose
/// rows its slots can reach, which the camera positions bound without placing
/// anything.
///
/// A manifest may state any number of camera rows, far more than the index
/// has entries. The bands are then only the rows that hold an entry, so what
/// a level keeps and what a read looks through grow with the entries the
/// index holds and not with the rows the manifest states.
///
/// # What is kept
///
/// Each piece an image is cut into comes from a camera of its own. The index
/// lists an image once and a slide records where each of its cameras was, so
/// a level has no more placements than the slide has position records, or
/// than the level has entries where its images are placed whole. A slide
/// without records may have as many as [`KEPT_UNPROVEN`]. A manifest may
/// state more, up to a piece for every pixel of every stored image, by
/// numbering cameras that no record stands for or listing an image over and
/// over. Such a level keeps none, and each read places the pieces that show
/// in it ([`Placer::place_within`]).
struct Placements {
    /// The level's index entries grouped by band, each with its position in
    /// the index, which orders the placements as they paint.
    entries: Vec<(u32, HierEntry)>,
    /// Where each band starts in `entries`, and one more entry for the end.
    band_start: Vec<u32>,
    /// The level rows each band's slots lie within, from the first to past the
    /// last.
    reach: Vec<(i64, i64)>,
    /// Each band's placements once a read has met it, each keyed by the order
    /// it paints in, or why they could not be built.
    built: Vec<OnceValue<Band>>,
    /// Whether the bands' placements are kept, or placed anew by each read.
    kept: bool,
    /// Whether a placement may sample past its cut, across and down, as
    /// [`Placer::survey`] decides.
    crosses: (bool, bool),
}

/// One band's placements, each keyed by the order it paints in, or why they
/// could not be built.
type Band = std::result::Result<Vec<(u64, Placement)>, String>;

impl Placements {
    /// Group the level's index `entries`, in the index's order, into bands.
    fn new(placer: &Placer, entries: &[HierEntry]) -> Placements {
        let (across, down) = (placer.pyramid.images_across, placer.pyramid.images_down);
        let divisions = placer.pyramid.image_divisions.max(1);
        // An entry past the grid places nothing, so it joins no band. A band
        // is a camera row, `divisions` image rows of `across` images.
        let (grid, per_band) = (u64::from(across) * u64::from(down), u64::from(across) * u64::from(divisions));
        let band_of: Vec<u32> = entries
            .iter()
            .map(|e| if u64::from(e.image) < grid { (u64::from(e.image) / per_band) as u32 } else { u32::MAX })
            .collect();
        let bands = band_of.iter().filter(|&&b| b != u32::MAX).max().map_or(0, |&b| b as usize + 1);
        let blank = HierEntry { image: 0, offset: 0, length: 0, file: 0 };
        // The camera rows that are bands, ascending, and where each starts
        // in the grouped entries, with one more start for the end.
        let (rows, band_start, grouped) = if bands <= entries.len() {
            // Every camera row down to the last with an entry is a band. A
            // counting sort, one pass to count each band and one to place.
            let mut band_start = vec![0u32; bands + 1];
            for &b in band_of.iter().filter(|&&b| b != u32::MAX) {
                band_start[b as usize + 1] += 1;
            }
            for b in 0..bands {
                band_start[b + 1] += band_start[b];
            }
            let mut next = band_start.clone();
            let mut grouped = vec![(0, blank); band_start[bands] as usize];
            for (i, (e, &b)) in entries.iter().zip(&band_of).enumerate() {
                if b != u32::MAX {
                    grouped[next[b as usize] as usize] = (i as u32, *e);
                    next[b as usize] += 1;
                }
            }
            ((0..bands as u32).collect::<Vec<u32>>(), band_start, grouped)
        } else {
            // The manifest states more camera rows than the index has
            // entries, as many as it likes, so only the rows that hold an
            // entry are bands. The sort keeps the entries of a row in the
            // index's order.
            let mut order: Vec<u32> = (0..entries.len() as u32).filter(|&i| band_of[i as usize] != u32::MAX).collect();
            order.sort_by_key(|&i| band_of[i as usize]);
            let (mut rows, mut band_start) = (Vec::new(), Vec::new());
            let mut grouped = Vec::with_capacity(order.len());
            for i in order {
                let band = band_of[i as usize];
                if rows.last() != Some(&band) {
                    rows.push(band);
                    band_start.push(grouped.len() as u32);
                }
                grouped.push((i, entries[i as usize]));
            }
            band_start.push(grouped.len() as u32);
            (rows, band_start, grouped)
        };
        let (reach, crosses) = placer.survey(&rows);
        let built = rows.iter().map(|_| OnceValue::new()).collect();
        // Only a level with more pieces than its entries could have without
        // running off the grid needs each looked at.
        let room = (placer.recorded() + grouped.len()).max(KEPT_UNPROVEN) as u64;
        let kept = placer.most_pieces().saturating_mul(grouped.len() as u64) <= room
            || grouped.iter().map(|(_, entry)| placer.pieces(entry)).fold(0, u64::saturating_add) <= room;
        Placements { entries: grouped, band_start, reach, built, kept, crosses }
    }

    /// Band `band`'s placements, built on the first call.
    fn band(&self, placer: &Placer, band: usize) -> Result<&[(u64, Placement)]> {
        let built = self.built[band].get_or_init(|| {
            let mut out = Vec::new();
            let span = self.band_start[band] as usize..self.band_start[band + 1] as usize;
            for &(order, ref entry) in &self.entries[span] {
                // An entry's placements paint in the order `place` hands them
                // over, so they are numbered as they come.
                let first = out.len();
                placer
                    .place(entry, |p| {
                        out.push(((u64::from(order) << 32) | (out.len() - first) as u64, p));
                        true
                    })
                    .map_err(|e| match e {
                        Error::InvalidFormat(why) => why,
                        e => e.to_string(),
                    })?;
            }
            Ok(out)
        });
        built.as_deref().map_err(|why| Error::InvalidFormat(why.clone()))
    }

    /// What a read of `rect` paints, with a job for each image.
    fn pieces(&self, placer: &Placer, rect: (i64, i64, i64, i64)) -> Result<(Pieces, Vec<Job<Range<usize>>>)> {
        if self.kept {
            let list = self.meeting(placer, rect)?;
            let jobs = jobs(&list, rect);
            return Ok((Pieces::Placed(list), jobs));
        }
        let images = self.images(rect);
        let jobs = image_jobs(placer, &images, rect)?;
        Ok((Pieces::Images(images), jobs))
    }

    /// The bands whose slots can reach `rect`.
    fn reached(&self, (_, y0, _, y1): (i64, i64, i64, i64)) -> impl Iterator<Item = usize> {
        self.reach.iter().enumerate().filter(move |&(_, &(top, bottom))| top < y1 && y0 < bottom).map(|(band, _)| band)
    }

    /// The placements whose slots meet `rect`, in the order they paint, on a
    /// level that keeps them.
    fn meeting(&self, placer: &Placer, rect: (i64, i64, i64, i64)) -> Result<Vec<Placement>> {
        let mut found = Vec::new();
        for band in self.reached(rect) {
            found.extend(self.band(placer, band)?.iter().filter(|(_, p)| p.meets(rect)));
        }
        found.sort_unstable_by_key(|&(order, _)| order);
        Ok(found.into_iter().map(|(_, p)| p).collect())
    }

    /// The stored images that can show in `rect`, in the order they paint.
    ///
    /// Two entries for one image place the same pieces, and the later one
    /// paints over the other whole, so an image the index lists over and over
    /// is here once.
    fn images(&self, rect: (i64, i64, i64, i64)) -> Vec<HierEntry> {
        let mut found: Vec<(u32, HierEntry)> = Vec::new();
        for band in self.reached(rect) {
            found.extend(&self.entries[self.band_start[band] as usize..self.band_start[band + 1] as usize]);
        }
        found.sort_unstable_by_key(|&(order, entry)| (entry.image, Reverse(order)));
        found.dedup_by_key(|&mut (_, entry)| entry.image);
        found.sort_unstable_by_key(|&(order, _)| order);
        found.into_iter().map(|(_, entry)| entry).collect()
    }

    /// How many placements the level holds, building every band it keeps.
    fn count(&self, placer: &Placer) -> Result<usize> {
        if !self.kept {
            let pieces = self.entries.iter().map(|(_, entry)| placer.pieces(entry)).fold(0, u64::saturating_add);
            return Ok(usize::try_from(pieces).unwrap_or(usize::MAX));
        }
        (0..self.built.len()).map(|band| Ok(self.band(placer, band)?.len())).sum()
    }
}

/// The part of the canvas of `rect` that the slot of `p` covers, which is
/// empty where it paints nothing there.
///
/// A level of few pixels is mostly this, once a piece. An `Option` of the
/// rectangle goes through memory, which made such reads 5% slower on a Xeon.
fn slot_on(p: &Placement, (x0, y0, x1, y1): (i64, i64, i64, i64)) -> LevelRect {
    let (px, py) = (i64::from(p.pos_x), i64::from(p.pos_y));
    let (ix0, iy0) = (x0.max(px), y0.max(py));
    let (ix1, iy1) = (x1.min(px + i64::from(p.dst_width)), y1.min(py + i64::from(p.dst_height)));
    if ix1 <= ix0 || iy1 <= iy0 || p.src_width == 0 || p.src_height == 0 {
        return LevelRect::new(0, 0, 0, 0);
    }
    LevelRect::new((ix0 - x0) as u32, (iy0 - y0) as u32, (ix1 - x0) as u32, (iy1 - y0) as u32)
}

/// The smallest rectangle that holds both `a` and `b`.
fn both(a: LevelRect, b: LevelRect) -> LevelRect {
    LevelRect::new(a.x0.min(b.x0), a.y0.min(b.y0), a.x1.max(b.x1), a.y1.max(b.y1))
}

/// One job per stored image of `images` that shows in `rect`, whose `dst`
/// bounds its pieces on the canvas.
///
/// # Errors
///
/// As [`Placer::place_within`].
fn image_jobs(placer: &Placer, images: &[HierEntry], rect: (i64, i64, i64, i64)) -> Result<Vec<Job<Range<usize>>>> {
    let mut jobs = Vec::new();
    for (i, image) in images.iter().enumerate() {
        let mut dst: Option<LevelRect> = None;
        placer.place_within(image, rect, |p| {
            let slot = slot_on(&p, rect);
            if !slot.is_empty() {
                dst = Some(dst.map_or(slot, |dst| both(dst, slot)));
            }
        })?;
        if let Some(dst) = dst {
            jobs.push(Job { unit: i..i + 1, src: dst, dst });
        }
    }
    Ok(jobs)
}

/// One job per run of consecutive placements under `rect` that share a
/// decoded source image, in placement order, whose `dst` bounds the run's
/// slots on the canvas.
///
/// Several placements cut one stored image, and they are consecutive, so a
/// run decodes its image once. Slots can meet and a later placement wins, so
/// the runs paste in placement order.
fn jobs(list: &[Placement], rect: (i64, i64, i64, i64)) -> Vec<Job<Range<usize>>> {
    let mut jobs: Vec<Job<Range<usize>>> = Vec::new();
    for (i, p) in list.iter().enumerate() {
        let slot = slot_on(p, rect);
        if slot.is_empty() {
            continue;
        }
        match jobs.last_mut() {
            Some(job) if list[job.unit.end - 1].shares_source(p) && job.unit.end == i => {
                job.unit.end = i + 1;
                job.dst = both(job.dst, slot);
            }
            _ => jobs.push(Job { unit: i..i + 1, src: slot, dst: slot }),
        }
    }
    jobs
}

/// Whether any two jobs have overlapping destination rectangles.
fn jobs_overlap<T>(jobs: &[Job<T>]) -> bool {
    if jobs.len() <= 1 {
        return false;
    }
    let mut dst: Vec<LevelRect> = jobs.iter().map(|j| j.dst).filter(|d| !d.is_empty()).collect();
    if dst.len() <= 1 {
        return false;
    }
    dst.sort_by_key(|d| (d.y0, d.x0));
    dst.iter().enumerate().any(|(i, a)| {
        dst[i + 1..].iter().take_while(|b| b.y0 < a.y1).any(|b| b.x0 < a.x1 && a.x0 < b.x1)
    })
}

/// Native `LevelBackend`.
///
/// Core validates the `Selection` against `LevelInfo::axes` above the trait,
/// so this implementation repeats no axis checks.
impl petunia_core::LevelBackend for MrxsLevel {
    fn info(&self) -> &petunia_core::LevelInfo {
        self.level_info()
    }

    fn decode(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
    ) -> petunia_core::Result<petunia_core::Array> {
        let img = self.decode_region(rect.y0, rect.y1, rect.x0, rect.x1)?;
        Ok(img.select_channels(sel.c.0, sel.c.1)?.to_layout(layout))
    }

    fn decode_into(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
        out: &mut [u8],
    ) -> petunia_core::Result<()> {
        if sel.c == (0, 3) && self.info.axes.c.size == 3 && layout == ChannelStorage::Interleaved && !rect.is_empty() {
            self.check(rect.y0, rect.y1, rect.x0, rect.x1)?;
            return self.paste_region(rect.y0, rect.y1, rect.x0, rect.x1, out);
        }
        petunia_core::backend::fill_from(out, self.decode(rect, sel, layout)?.as_slice())
    }

    /// Drops the level's placements and its decoded source images.
    fn release(&self) {
        self.placements.release();
        self.seen.release();
        self.image_cache.clear();
    }
}

impl MrxsLevel {
    pub(crate) fn level_info(&self) -> &LevelInfo {
        &self.info
    }

}

#[cfg(test)]
mod tests;
