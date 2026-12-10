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
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

thread_local! {
    /// Per-thread scratch buffers reused across shifted placement paints.
    static PAINT_SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

use petunia_core::cache::Releasable;
use petunia_core::{Array, MmapSource};
use petunia_core::schedule::{self, Canvas, Job, Paste};
use petunia_core::{Axes, AxisExtent, ChannelStorage, Error, LevelInfo, LevelRect, Photometric, Plane, Result, SampleType, TileCache, TileKey};


/// Budget for a slide's decoded MIRAX source images, which its levels share.
///
/// A region read touches the handful of source blobs its placements land in,
/// so the working set is small; 32 MiB matches the DICOM frame cache and the
/// conventional tile-cache size of mature slide readers, and is the most a
/// slide's decoded images hold however many of its levels are read.
pub(crate) const DEFAULT_IMAGE_CACHE_BYTES: usize = 32 * 1024 * 1024;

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
        // The first entry that places anything, without walking the rest.
        let placer = self.plan.placer();
        let mut first = None;
        index::visit_hier_entries(self.plan.index.as_slice(), self.plan.head, |entry| {
            let _ = placer.place(&entry, |_, _, p| {
                first.get_or_insert(p);
            });
            first.is_none()
        })
        .ok()?;
        let p = first?;
        let bytes = self.data_files.range(u32::from(p.file), p.offset, p.length).ok()?;
        crate::codec::jpeg_icc_profile(&bytes)
    }

    /// Decode the source image for a placement, going through the slide's
    /// cache when `cache` is true (`tiles_per_image > 1` or partial reads),
    /// and otherwise from the second time the image is asked for.
    fn decode_source(&self, p: &Placement, cache: bool) -> Result<Arc<Array>> {
        let unit = (u64::from(p.file) << 32) | p.offset as u64;
        let key = TileKey::new(0, 0, Plane::ZERO, (0, 3), unit);
        if !cache {
            if let Some(hit) = self.image_cache.get(&key) {
                return Ok(hit);
            }
            // A first request decodes and keeps nothing, which is all a walk
            // over the level pays. A second is a reader coming back to the
            // same place, so that one is kept.
            if !self.seen.get_or_init(Seen::new).again(unit) {
                let bytes = self.data_files.range(u32::from(p.file), p.offset, p.length)?;
                return Ok(Arc::new(decode_tile(&bytes, self.codec)?));
            }
        }
        self.image_cache.get_or_insert_with(key, || {
            let bytes = self.data_files.range(u32::from(p.file), p.offset, p.length)?;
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

        // Pre-fill with IMAGE_FILL_COLOR_BGR (already swapped to RGB
        // at pyramid construction time). Both branches avoid zero-initialising
        // the buffer first and then overwriting every byte of it.
        let [r, g, b] = self.fill();
        let total = out_w as usize * out_h as usize * 3;
        let mut out = if r == g && g == b {
            // Grey (usually white) fill: one memset.
            vec![r; total]
        } else {
            // Otherwise seed one pixel and keep doubling the filled prefix,
            // which costs log2(total) memcpys instead of `total / 3` stores.
            let mut v = Vec::with_capacity(total);
            v.extend_from_slice(&[r, g, b]);
            while v.len() < total {
                let take = (total - v.len()).min(v.len());
                v.extend_from_within(..take);
            }
            v
        };
        self.paint_region(y0, y1, x0, x1, &mut out)?;
        Array::from_raw(out, [1, 1, out_h, out_w, 3], ChannelStorage::Interleaved, SampleType::U8)
    }

    /// The level's fill colour as RGB.
    fn fill(&self) -> [u8; 3] {
        [(self.fill_rgb >> 16) as u8, (self.fill_rgb >> 8) as u8, self.fill_rgb as u8]
    }

    /// Decode the non-empty region `[y0..y1) x [x0..x1)` into `out`, which
    /// holds exactly its RGB pixels, whatever `out` held before.
    fn paste_region(&self, y0: u32, y1: u32, x0: u32, x1: u32, out: &mut [u8]) -> Result<()> {
        let [r, g, b] = self.fill();
        if r == g && g == b {
            out.fill(r);
        } else if out.len() >= 3 {
            // Seed one pixel and keep doubling the filled prefix.
            out[..3].copy_from_slice(&[r, g, b]);
            let mut done = 3;
            while done < out.len() {
                let take = (out.len() - done).min(done);
                out.copy_within(..take, done);
                done += take;
            }
        }
        self.paint_region(y0, y1, x0, x1, out)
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

    /// Paint every placement under the region `[y0..y1) x [x0..x1)` into
    /// `out`, its RGB pixels already holding the fill colour.
    fn paint_region(&self, y0: u32, y1: u32, x0: u32, x1: u32, out: &mut [u8]) -> Result<()> {
        let (out_w, out_h) = (x1 - x0, y1 - y0);
        let rect = (x0 as i64, y0 as i64, x1 as i64, y1 as i64);
        let placements = self.placements()?;
        let list = placements.meeting(&self.plan.placer(), rect)?;
        let crosses = placements.crosses;
        let jobs = jobs(&list, rect);
        let paste_mode = if jobs_overlap(&jobs) { Paste::InOrder } else { Paste::Disjoint };
        let cache_all = self.tiles_per_image > 1;
        schedule::run(
            Canvas::new(out, out_w, out_h, 3)?,
            &jobs,
            paste_mode,
            |job| {
                let p = &list[job.unit.start];
                let whole_slot = job.unit.len() == 1
                    && job.dst.width() == u32::from(p.dst_width)
                    && job.dst.height() == u32::from(p.dst_height);
                let src = self.decode_source(p, cache_all || !whole_slot)?;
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
                PAINT_SCRATCH.with(|cell| {
                    let mut scratch = cell.borrow_mut();
                    for p in &list[job.unit.clone()] {
                        paint(p, src, rect, (job.dst.x0 as i64, job.dst.y0 as i64), crosses, rows, &mut scratch);
                    }
                });
            },
        )
    }

    fn decode_tile_inner(&self, col: u32, row: u32) -> Result<Array> {
        let tw = self.info.tile_width;
        let th = self.info.tile_height;
        let x0 = col.checked_mul(tw).ok_or_else(|| Error::OutOfBounds {
            axis: "tile col",
            index: col,
            bound: self.info.width / tw.max(1),
        })?;
        let y0 = row.checked_mul(th).ok_or_else(|| Error::OutOfBounds {
            axis: "tile row",
            index: row,
            bound: self.info.height / th.max(1),
        })?;
        let x1 = (x0 + tw).min(self.info.width);
        let y1 = (y0 + th).min(self.info.height);
        self.decode_region(y0, y1, x0, x1)
    }
}

/// A level's placements, built a band of camera rows at a time.
///
/// A level holds tens of thousands of placements, and a read of a freshly
/// opened level would otherwise build them all, several times the work of a
/// small read. The level's index entries are grouped by the camera row their
/// image starts in, and a band's placements are built on the first read whose
/// rows its slots can reach, which the camera positions bound without placing
/// anything.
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
    built: Vec<OnceLock<Band>>,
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
        // A counting sort, one pass to count each band and one to place.
        let mut band_start = vec![0u32; bands + 1];
        for &b in band_of.iter().filter(|&&b| b != u32::MAX) {
            band_start[b as usize + 1] += 1;
        }
        for b in 0..bands {
            band_start[b + 1] += band_start[b];
        }
        let mut next = band_start.clone();
        let blank = HierEntry { image: 0, offset: 0, length: 0, file: 0 };
        let mut grouped = vec![(0, blank); band_start[bands] as usize];
        for (i, (e, &b)) in entries.iter().zip(&band_of).enumerate() {
            if b != u32::MAX {
                grouped[next[b as usize] as usize] = (i as u32, *e);
                next[b as usize] += 1;
            }
        }
        let (reach, crosses) = placer.survey(bands as u32);
        let built = (0..bands).map(|_| OnceLock::new()).collect();
        Placements { entries: grouped, band_start, reach, built, crosses }
    }

    /// Band `band`'s placements, built on the first call.
    fn band(&self, placer: &Placer, band: usize) -> Result<&[(u64, Placement)]> {
        let built = self.built[band].get_or_init(|| {
            let mut out = Vec::new();
            let span = self.band_start[band] as usize..self.band_start[band + 1] as usize;
            for &(order, ref entry) in &self.entries[span] {
                // An entry's placements paint in its row-major order, which
                // `place` keeps; `tiles_per_image` stays far below 2^16.
                placer
                    .place(entry, |yi, xi, p| out.push(((u64::from(order) << 32) | u64::from(yi << 16 | xi), p)))
                    .map_err(|e| match e {
                        Error::InvalidFormat(why) => why,
                        e => e.to_string(),
                    })?;
            }
            Ok(out)
        });
        built.as_deref().map_err(|why| Error::InvalidFormat(why.clone()))
    }

    /// The placements whose slots meet `rect`, in the order they paint.
    fn meeting(&self, placer: &Placer, rect: (i64, i64, i64, i64)) -> Result<Vec<Placement>> {
        let (_, y0, _, y1) = rect;
        let mut found = Vec::new();
        for (band, &(top, bottom)) in self.reach.iter().enumerate() {
            if top < y1 && y0 < bottom {
                found.extend(self.band(placer, band)?.iter().filter(|(_, p)| p.meets(rect)));
            }
        }
        found.sort_unstable_by_key(|&(order, _)| order);
        Ok(found.into_iter().map(|(_, p)| p).collect())
    }

    /// How many placements the level holds, building every band.
    fn count(&self, placer: &Placer) -> Result<usize> {
        (0..self.built.len()).map(|band| Ok(self.band(placer, band)?.len())).sum()
    }
}

/// One job per run of consecutive placements under `rect` that share a
/// decoded source image, in placement order, whose `dst` bounds the run's
/// slots on the canvas.
///
/// Several placements cut one stored image, and they are consecutive, so a
/// run decodes its image once. Slots can meet and a later placement wins, so
/// the runs paste in placement order.
fn jobs(list: &[Placement], (x0, y0, x1, y1): (i64, i64, i64, i64)) -> Vec<Job<std::ops::Range<usize>>> {
    let mut jobs: Vec<Job<std::ops::Range<usize>>> = Vec::new();
    for (i, p) in list.iter().enumerate() {
        let (px, py) = (i64::from(p.pos_x), i64::from(p.pos_y));
        let (ix0, iy0) = (x0.max(px), y0.max(py));
        let (ix1, iy1) = (x1.min(px + i64::from(p.dst_width)), y1.min(py + i64::from(p.dst_height)));
        if ix1 <= ix0 || iy1 <= iy0 || p.src_width == 0 || p.src_height == 0 {
            continue;
        }
        let slot = LevelRect::new((ix0 - x0) as u32, (iy0 - y0) as u32, (ix1 - x0) as u32, (iy1 - y0) as u32);
        match jobs.last_mut() {
            Some(job) if list[job.unit.end - 1].shares_source(p) && job.unit.end == i => {
                job.unit.end = i + 1;
                let d = job.dst;
                job.dst = LevelRect::new(d.x0.min(slot.x0), d.y0.min(slot.y0), d.x1.max(slot.x1), d.y1.max(slot.y1));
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

/// Paint placement `p`, cropped to its slot and to the read `rect`, from its
/// decoded source image `src` into `canvas_rows`, the canvas rows of a job
/// whose top-left is `origin` on the canvas. It samples only its own cut,
/// except across or down where `crosses` lets it sample the rest of `src`.
fn paint(
    p: &Placement,
    src: &Array,
    rect: (i64, i64, i64, i64),
    origin: (i64, i64),
    crosses: (bool, bool),
    canvas_rows: &mut [&mut [u8]],
    scratch: &mut Scratch,
) {
    let (region_x0, region_y0, region_x1, region_y1) = rect;
    let (src_x, src_y) = (u32::from(p.src_x), u32::from(p.src_y));
    let (src_width, src_height) = (u32::from(p.src_width), u32::from(p.src_height));
    // The source columns and rows the placement may sample, from the first to
    // past the last.
    let (lo_x, hi_x) = if crosses.0 { (0, src.width()) } else { (src_x, src_x + src_width) };
    let (lo_y, hi_y) = if crosses.1 { (0, src.height()) } else { (src_y, src_y + src_height) };
    let tile_x0 = i64::from(p.pos_x);
    let tile_y0 = i64::from(p.pos_y);
    let tile_x1 = tile_x0 + i64::from(p.dst_width);
    let tile_y1 = tile_y0 + i64::from(p.dst_height);
    let ix0 = region_x0.max(tile_x0);
    let iy0 = region_y0.max(tile_y0);
    let ix1 = region_x1.min(tile_x1);
    let iy1 = region_y1.min(tile_y1);
    if ix1 <= ix0 || iy1 <= iy0 {
        return;
    }
    let src_stride = src.width() as usize * 3;
    let dst_top = (iy0 - region_y0 - origin.1) as usize;
    let dst_left = (ix0 - region_x0 - origin.0) as usize;
    let copy_w = (ix1 - ix0) as usize;
    let copy_h = (iy1 - iy0) as usize;

    // Paste the source sub-tile at native 1:1 scale. MIRAX camera
    // frames OVERLAP by OVERLAP_X/OVERLAP_Y px, so a boundary
    // sub-tile's `dst_width`/`dst_height` (the camera-to-camera
    // spacing it owns in level space) is *smaller* than its decoded
    // `src_width`/`src_height` by that overlap. We CROP - keep the
    // source's leading dst-many pixels and drop the redundant
    // overlap tail, which the next camera's tile covers, so the
    // later right/lower tile wins the shared pixels.
    //
    // Do NOT scale the full source into the smaller slot instead:
    // that compresses every boundary tile by the overlap fraction
    // and produces periodic squished bands across the slide.
    //
    // Where a slot is *wider* or *taller* than its source, the tail
    // repeats the source's edge pixel rather than keeping the
    // background.
    //
    // This is not the rare case the code used to assume. `dst_width`
    // is `round(next_camera_pos) - round(this_camera_pos)` while
    // `src_width` is a round-formula partition of the decoded frame:
    // two correct roundings of different quantities, which may
    // disagree by a pixel. At level 0 a pixel out of 338 is nothing
    // and the two never diverge - measured 0% of placements down to a
    // 21 px tile. But MIRAX pyramids shrink the *tile* rather than the
    // grid, so the coarsest levels have a 3x2 px tile, where one pixel
    // is a third of it: 12.5-18.5% of placements at that size, which
    // painted a white lattice across every coarse-level read. It was
    // invisible in the viewer, which never asks for those levels, and
    // plain in the fixture thumbnails, which are built from exactly
    // the level it ruins.
    //
    // Clamp-to-edge rather than scaling: the shortfall is a pixel, and
    // repeating an edge sample cannot invent structure the way
    // resampling a 3 px tile into a 4 px slot would. Where the placement
    // may sample past its cut, the trailing pixels come from the image
    // beyond it, and only the image's own edge repeats.
    let dst_within_x_start = (ix0 - tile_x0) as u32;
    let dst_within_y_start = (iy0 - tile_y0) as u32;
    // A placement with no source at all has nothing to clamp to.
    if src_width == 0 || src_height == 0 {
        return;
    }
    // Below the base level the true position falls between pixels, so the
    // source is sampled there: each pixel weighs the two source pixels
    // nearest it on each shifted axis by distance, which lands the tile where
    // the camera put it rather than up to a pixel off. Its slot keeps
    // the bounds above, and the source's edge repeats past what it may
    // sample, as the copy below repeats it. The base level's positions are
    // whole pixels.
    if p.shift_x != 0 || p.shift_y != 0 {
        let cut = Cut {
            at: (i64::from(src_x) + (ix0 - tile_x0), i64::from(src_y) + (iy0 - tile_y0)),
            size: (copy_w, copy_h),
            dst: (dst_left, dst_top),
            within: (i64::from(lo_x), i64::from(lo_y), i64::from(hi_x), i64::from(hi_y)),
        };
        match (p.shift_x, p.shift_y) {
            (0, y) => paint_shifted(src, cut, STILL, linear(y), canvas_rows, scratch),
            (x, 0) => paint_shifted(src, cut, linear(x), STILL, canvas_rows, scratch),
            (x, y) => paint_shifted(src, cut, linear(x), linear(y), canvas_rows, scratch),
        }
        return;
    }
    // Clamp the *start* into the source, not just the extent.
    //
    // This is what makes a sub-region read agree with a whole-level
    // read. The slot a placement owns can be wider or taller than its
    // decoded source by a pixel (see the rounding note above), and
    // those trailing pixels are painted by repeating the source's edge.
    // Computing availability as `src_width - dst_within_x_start` and
    // bailing when it hits zero made that repeat conditional on *where
    // the read started*: a whole-level read reaches the trailing column
    // with `dst_within_x_start = 0` and repeats correctly, while a
    // sub-rect whose left edge lands exactly on that column arrives
    // with `dst_within_x_start == src_width`, took the `continue`, and
    // left the background fill showing through.
    //
    // So the same pixel came back as tissue or as white depending on
    // the rectangle it was requested in - a seam that only appears once
    // something reads the level in pieces. `tiles_scaled` does, which
    // is why `scaled_tiles_are_seam_free` caught it on the coarse
    // levels where slot and source actually diverge.
    let (reach_w, reach_h) = (hi_x - src_x, hi_y - src_y);
    let src_col_start = dst_within_x_start.min(reach_w - 1);
    let src_row_start = dst_within_y_start.min(reach_h - 1);
    let avail_w = (reach_w - src_col_start) as usize;
    let avail_h = (reach_h - src_row_start) as usize;
    // Both are >= 1 by construction now, and `copy_w` / `copy_h` are
    // >= 1 from the intersection test above, so the `min`s cannot be 0.
    let cols = copy_w.min(avail_w);
    let rows = copy_h.min(avail_h);
    for row in 0..copy_h {
        // Rows past the source repeat its last row.
        let src_row = src_y + src_row_start + row.min(rows - 1) as u32;
        let out = &mut *canvas_rows[dst_top + row];
        let src_off =
            src_row as usize * src_stride + (src_x + src_col_start) as usize * 3;
        let dst_off = dst_left * 3;
        out[dst_off..dst_off + cols * 3]
            .copy_from_slice(&src.as_slice()[src_off..src_off + cols * 3]);
        // Columns past the source repeat its last column.
        if copy_w > cols {
            let s = src.as_slice();
            let base = src_off + (cols - 1) * 3;
            let last = [s[base], s[base + 1], s[base + 2]];
            for k in cols..copy_w {
                out[dst_off + k * 3..dst_off + k * 3 + 3].copy_from_slice(&last);
            }
        }
    }
}

/// Buffers [`paint_shifted`] reuses from one placement to the next.
#[derive(Default)]
struct Scratch {
    /// One source row's span, its columns clamped to the source's cut.
    span: Vec<u8>,
    /// The last few source rows filtered across, one per vertical tap.
    rows: Vec<u16>,
    /// One output row, before its padding is dropped.
    out: Vec<u8>,
}

/// The part of a source a placement paints. It paints `size` pixels whose
/// unshifted samples start at source column and row `at` onto the canvas at
/// `dst`, sampling only the source's cut `within` (`x0`, `y0`, `x1`, `y1`).
#[derive(Clone, Copy)]
struct Cut {
    at: (i64, i64),
    size: (usize, usize),
    dst: (usize, usize),
    within: (i64, i64, i64, i64),
}

/// The taps that sample a source a fraction of a pixel off each pixel. They
/// hold the first tap's offset from that pixel and weights summing to 128.
#[derive(Clone, Copy)]
struct Taps<const N: usize> {
    first: i64,
    w: [u8; N],
}

/// One tap, for an axis the source already sits whole pixels on.
const STILL: Taps<1> = Taps { first: 0, w: [128] };

/// The two taps that sample a source `shift` 128ths of a pixel before each
/// pixel, `shift` within a pixel either way. They are the source pixels either
/// side of the sampled point, weighed by how near it they are.
fn linear(shift: i8) -> Taps<2> {
    let s = -i16::from(shift);
    let first = if s < 0 { -1 } else { 0 };
    let t = s - first * 128;
    Taps { first: i64::from(first), w: [(128 - t) as u8, t as u8] }
}

/// Paint `cut` of `src` sampled through taps `x` across and `y` down.
fn paint_shifted<const X: usize, const Y: usize>(
    src: &Array,
    cut: Cut,
    x: Taps<X>,
    y: Taps<Y>,
    canvas_rows: &mut [&mut [u8]],
    scratch: &mut Scratch,
) {
    let pixels = src.as_slice();
    let stride = src.width() as usize * 3;
    let (x0, y0, x1, y1) = cut.within;
    let (cols, rows) = cut.size;
    let line = cols * 3;
    // Rows are filtered whole vectors at a time, so a slot a few pixels wide
    // runs no scalar remainder. The padding's samples are dropped, so they may
    // come from anywhere in the row; the samples kept come from the cut.
    let padded = line.next_multiple_of(16);
    let span = padded.div_ceil(3) + X - 1;
    let (first_col, first_row) = (cut.at.0 + x.first, cut.at.1 + y.first);
    let inside_cut = first_col >= x0 && first_col + (cols + X - 1) as i64 <= x1;
    let inside_row = first_col + span as i64 <= i64::from(src.width());
    let Scratch { span: buf, rows: ring, out } = scratch;
    ring.clear();
    ring.resize(Y * padded, 0);
    out.clear();
    out.resize(padded, 0);
    for r in 0..rows + Y - 1 {
        let v = (first_row + r as i64).clamp(y0, y1 - 1) as usize;
        let row = &pixels[v * stride..(v + 1) * stride];
        let lane: &[u8] = if inside_cut && inside_row {
            &row[first_col as usize * 3..(first_col as usize + span) * 3]
        } else {
            // Columns before the cut repeat its first, columns past it its
            // last, and the ones between are copied in one piece.
            let before = (x0 - first_col).clamp(0, span as i64) as usize;
            let past = (first_col + span as i64 - x1).clamp(0, (span - before) as i64) as usize;
            let from = first_col.clamp(x0, x1) as usize * 3;
            buf.clear();
            for _ in 0..before {
                buf.extend_from_slice(&row[x0 as usize * 3..x0 as usize * 3 + 3]);
            }
            buf.extend_from_slice(&row[from..from + (span - before - past) * 3]);
            for _ in 0..past {
                buf.extend_from_slice(&row[x1 as usize * 3 - 3..x1 as usize * 3]);
            }
            buf
        };
        across(lane, x, &mut ring[(r % Y) * padded..(r % Y + 1) * padded]);
        if let Some(out_row) = (r + 1).checked_sub(Y) {
            let taps: [&[u16]; Y] = std::array::from_fn(|k| {
                let slot = (out_row + k) % Y;
                &ring[slot * padded..(slot + 1) * padded]
            });
            let at = cut.dst.0 * 3;
            let dst = &mut canvas_rows[cut.dst.1 + out_row][at..at + line];
            if line >= 16 {
                down(&taps, y, dst);
            } else {
                down(&taps, y, out);
                dst.copy_from_slice(&out[..line]);
            }
        }
    }
}

/// Filter one row across. Each of `out`'s samples is the weighted sum of `N`
/// samples of `lane` a pixel apart, starting at its own. The weights sum to
/// 128, so the sum fits 16 bits.
fn across<const N: usize>(lane: &[u8], taps: Taps<N>, out: &mut [u16]) {
    let line = out.len();
    let lanes: [&[u8]; N] = std::array::from_fn(|k| &lane[k * 3..k * 3 + line]);
    for (i, o) in out.iter_mut().enumerate() {
        let mut sum = 0;
        for (lane, &w) in lanes.iter().zip(&taps.w) {
            sum += u16::from(lane[i]) * u16::from(w);
        }
        *o = sum;
    }
}

/// Filter `N` rows filtered [`across`] down into `out`, at least 16 samples,
/// rounding off both passes' scale of 128.
///
/// Runs 16 samples at a time, the last 16 ending at `out`'s end, so a row of
/// any width is written whole vectors at a time without a scalar remainder.
fn down<const N: usize>(rows: &[&[u16]; N], taps: Taps<N>, out: &mut [u8]) {
    let n = out.len();
    let mut at = 0;
    loop {
        let at_ = at.min(n - 16);
        let rows: [&[u16; 16]; N] = std::array::from_fn(|k| rows[k][at_..at_ + 16].try_into().unwrap());
        let block: &mut [u8; 16] = (&mut out[at_..at_ + 16]).try_into().unwrap();
        for (i, o) in block.iter_mut().enumerate() {
            let mut sum = 1 << 13;
            for (row, &w) in rows.iter().zip(&taps.w) {
                sum += u32::from(w) * u32::from(row[i]);
            }
            // At most 255 * 128 * 128 plus the rounding, under 256 << 14.
            *o = (sum >> 14) as u8;
        }
        if at_ + 16 == n {
            break;
        }
        at += 16;
    }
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
        let c = sel.c;
        let (y, x) = ((rect.y0, rect.y1), (rect.x0, rect.x1));
        let (tw, th) = (self.info.tile_width, self.info.tile_height);
        let width = x.1 - x.0;
        let height = y.1 - y.0;
        if tw > 0 && th > 0
            && x.0.is_multiple_of(tw) && y.0.is_multiple_of(th)
            && width <= tw && height <= th
        {
            let col = x.0 / tw;
            let row = y.0 / th;
            let tile = self.decode_tile_inner(col, row)?;
            let tile = if tile.width() == width && tile.height() == height {
                tile
            } else {
                tile.crop(0, 0, width, height)?
            };
            return Ok(tile.select_channels(c.0, c.1)?.to_layout(layout));
        }
        let img = self.decode_region(y.0, y.1, x.0, x.1)?;
        Ok(img.select_channels(c.0, c.1)?.to_layout(layout))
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

/// What cuts one level's stored images into placements, from the level's
/// geometry and the slide's camera positions.
struct Placer<'a> {
    pyramid: &'a Pyramid,
    level: &'a PyramidLevel,
    positions: Option<&'a PositionBuffer>,
    image_w0: u32,
    image_h0: u32,
    /// Where each placement's cut starts across and down its stored image,
    /// and one more for the end. The round formula makes adjacent cuts within
    /// one image butt-edge and cover it without gap or overlap.
    x_breaks: Vec<u32>,
    y_breaks: Vec<u32>,
    /// Step in level-0 sub-tile coords (xx) between adjacent placements,
    /// `image_concat / tiles_per_image`, since a stored image starts at every
    /// `image_concat`-th sub-tile and is cut into `tiles_per_image` placements
    /// across. It comes to one of two values.
    ///   - `divisions` where an image spans several camera frames and is cut
    ///     per frame (`image_concat > divisions` on the sub-tile path);
    ///   - `image_concat` where an image is placed whole, which is every
    ///     level of a regular grid and the levels below `divisions` otherwise.
    xx_step: u32,
}

impl<'a> Placer<'a> {
    fn new(
        pyramid: &'a Pyramid,
        level: &'a PyramidLevel,
        image_w0: u32,
        image_h0: u32,
        positions: Option<&'a PositionBuffer>,
    ) -> Placer<'a> {
        let tiles_per_image = level.tiles_per_image.max(1);
        let breaks = |size: f64, bound: u32| {
            (0..=tiles_per_image).map(|i| ((i as f64) * size).round() as u32).map(|p| p.min(bound)).collect()
        };
        Placer {
            pyramid,
            level,
            positions,
            image_w0,
            image_h0,
            x_breaks: breaks(level.tile_w, level.image_width),
            y_breaks: breaks(level.tile_h, level.image_height),
            xx_step: (level.image_concat.max(1) / tiles_per_image).max(1),
        }
    }

    /// Hand `emit` each placement `entry`'s stored image paints, with its row
    /// and column in the image's cut, row by row.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] as [`Placement::new`].
    fn place(&self, entry: &HierEntry, mut emit: impl FnMut(u32, u32, Placement)) -> Result<()> {
        let (pyramid, level, positions) = (self.pyramid, self.level, self.positions);
        let (image_w0, image_h0) = (self.image_w0, self.image_h0);
        let (x_breaks, y_breaks, xx_step) = (&self.x_breaks, &self.y_breaks, self.xx_step);
        let images_x = pyramid.images_across;
        let images_y = pyramid.images_down;
        let divisions = pyramid.image_divisions;
        let cameras_x = images_x / divisions.max(1);
        let cameras_y = images_y / divisions.max(1);
        let image_concat_f = (level.image_concat.max(1)) as f64;
        let tiles_per_image = level.tiles_per_image.max(1);
        let image_w0_f = image_w0 as f64;
        let image_h0_f = image_h0 as f64;

        if images_x == 0 {
            return Ok(());
        }
        let x = entry.image % images_x;
        let y = entry.image / images_x;
        if y >= images_y {
            return Ok(());
        }
        // At a concat level, only every `image_concat`-th camera frame
        // starts a tile. Non-multiples are malformed; skip them.
        if level.image_concat > 1 && (!x.is_multiple_of(level.image_concat) || !y.is_multiple_of(level.image_concat)) {
            return Ok(());
        }
        for yi in 0..tiles_per_image {
            let yy = y + yi * divisions;
            if yy >= images_y {
                break;
            }
            let src_y = y_breaks[yi as usize];
            let src_h = y_breaks[yi as usize + 1].saturating_sub(src_y);
            if src_h == 0 {
                continue;
            }
            for xi in 0..tiles_per_image {
                let xx = x + xi * divisions;
                if xx >= images_x {
                    break;
                }
                let src_x = x_breaks[xi as usize];
                let src_w = x_breaks[xi as usize + 1].saturating_sub(src_x);
                if src_w == 0 {
                    continue;
                }
                let xp = xx / divisions;
                let yp = yy / divisions;
                let cp = (yp as usize) * (cameras_x as usize) + xp as usize;

                let (cam_x, cam_y) = match camera_position(
                    positions, cp, xp, yp, image_w0, image_h0, divisions, cameras_x,
                ) {
                    Some(p) => p,
                    None => continue,
                };

                let sub_col = xx - xp * divisions;
                let sub_row = yy - yp * divisions;
                let this_pos_x_f = (cam_x + image_w0_f * sub_col as f64) / image_concat_f;
                let this_pos_y_f = (cam_y + image_h0_f * sub_row as f64) / image_concat_f;

                // Camera-aligned dst width: distance to the next
                // placement's level-pixel position. For Option B,
                // each tile owns the level-pixel slot from this
                // camera's position to the next camera's position;
                // any source pixels past that boundary belong to
                // the next camera's tile and get clipped here.
                let next_pos_x_f = next_x_position(
                    positions, xx, xx_step, divisions, cameras_x, yp, image_w0_f,
                    image_h0, image_concat_f, this_pos_x_f, src_w,
                );
                let next_pos_y_f = next_y_position(
                    positions, yy, xx_step, divisions, cameras_x, cameras_y, xp,
                    image_w0, image_h0_f, image_concat_f, this_pos_y_f, src_h,
                );

                let pos_x = this_pos_x_f.round() as i64;
                let pos_y = this_pos_y_f.round() as i64;
                let dst_w_i = (next_pos_x_f.round() as i64 - pos_x).max(1);
                let dst_h_i = (next_pos_y_f.round() as i64 - pos_y).max(1);
                let dst_w = dst_w_i as u32;
                let dst_h = dst_h_i as u32;
                // The true position's distance past the rounded one, less the
                // true cut's distance past its rounded start. A cut a fraction
                // of a pixel wide starts between source pixels, so a slot that
                // starts at its rounded start would show the source up to half
                // a pixel off. Each rounding stays within half a pixel, so the
                // two stay within one. A level that divides no positions has
                // neither.
                let shift = |at: f64, rounded: i64, cut: f64, start: u32| {
                    (((at - rounded as f64) - (cut - f64::from(start))) * 128.0).round().clamp(-128.0, 127.0) as i8
                };
                let shift = if level.image_concat > 1 {
                    (
                        shift(this_pos_x_f, pos_x, f64::from(xi) * level.tile_w, src_x),
                        shift(this_pos_y_f, pos_y, f64::from(yi) * level.tile_h, src_y),
                    )
                } else {
                    (0, 0)
                };

                emit(yi, xi, Placement::new(entry, (pos_x, pos_y), shift, (src_x, src_y, src_w, src_h), (dst_w, dst_h))?);
            }
        }
        Ok(())
    }

    /// The level rows the slots of each of the first `bands` bands lie
    /// within, from the first to past the last, or an empty span for a band
    /// with no camera, and whether a placement may sample past its cut,
    /// across and down. One pass over the camera rows finds both.
    ///
    /// Band `b` holds the entries whose image starts in camera row `b`. Its
    /// placements sit in camera rows `b` to `b + tiles_per_image - 1`, at a
    /// camera's position down to a frame below it, and each slot ends where
    /// the next placement down starts, at most a few camera rows further, or
    /// a cut's height on. Each camera row's highest and lowest camera bound
    /// all of that, rounded outwards.
    ///
    /// A placement samples past its cut on an axis where the level cuts its
    /// images per camera frame and the frames overlap by under a pixel at its
    /// scale. A cut's neighbour in its image is the next frame, which the
    /// camera put the frames' overlap further on. Past the cut's edge, that
    /// neighbour is then nearer what belongs there than a repeat of the edge a
    /// pixel back, as long as the overlap stays under a pixel, which it does a
    /// few levels below the frame's own. Higher up, the edge repeats. The
    /// overlap is the frame's size less the mean step between recorded
    /// cameras. Each camera row's first and last recorded camera lie as many
    /// steps apart as their columns, whichever cameras between took nothing,
    /// and likewise down each column. A slide without positions lays its
    /// frames edge to edge.
    fn survey(&self, bands: u32) -> (Vec<(i64, i64)>, (bool, bool)) {
        let pyramid = self.pyramid;
        let divisions = pyramid.image_divisions.max(1);
        let cameras_x = pyramid.images_across / divisions;
        let tiles = self.level.tiles_per_image.max(1);
        let beyond = tiles - 1 + self.xx_step.div_ceil(divisions);
        let rows = bands + beyond;
        let cols = cameras_x.max(pyramid.images_across.div_ceil(divisions));
        // Each camera row's highest and lowest camera, in level-0 pixels.
        let mut extent = vec![(f64::INFINITY, f64::NEG_INFINITY); rows as usize];
        // How far apart the first and last recorded camera of each row lie,
        // and how many steps, summed over the rows; and down each column, the
        // row and position of its first recorded camera and its last so far.
        // The first and last recorded camera of a run, each as its index
        // along the run and its position.
        type Ends = ((u32, i32), (u32, i32));
        let (mut across, mut down) = ((0i64, 0i64), (0i64, 0i64));
        let mut columns: Vec<Option<Ends>> = vec![None; cameras_x as usize];
        for (yp, (top, bottom)) in extent.iter_mut().enumerate() {
            let yp = yp as u32;
            // The cameras the position records hold, read as they are: a
            // (0, 0) away from the origin is a camera that took nothing. The
            // rest as `camera_position` places them.
            let row = yp as usize * cameras_x as usize;
            let held = self.positions.and_then(|buf| buf.positions.get(row..)).map_or(&[][..], |rest| {
                &rest[..rest.len().min(cols as usize)]
            });
            let (mut lo, mut hi) = (i32::MAX, i32::MIN);
            let mut ends: Option<Ends> = None;
            for (xp, p) in held.iter().enumerate() {
                if p.x != 0 || p.y != 0 || (xp == 0 && yp == 0) {
                    lo = lo.min(p.y);
                    hi = hi.max(p.y);
                    // A camera past the grid's last column is the next row's
                    // first, so it spans neither this row nor a column.
                    if let Some(column) = columns.get_mut(xp) {
                        let here = (xp as u32, p.x);
                        ends = Some((ends.map_or(here, |e| e.0), here));
                        let here = (yp, p.y);
                        *column = Some((column.map_or(here, |e| e.0), here));
                    }
                }
            }
            if lo <= hi {
                *top = top.min(f64::from(lo));
                *bottom = bottom.max(f64::from(hi));
            }
            if let Some(((a, xa), (b, xb))) = ends {
                across.0 += i64::from(xb) - i64::from(xa);
                across.1 += i64::from(b - a);
            }
            for xp in held.len() as u32..cols {
                let cp = (yp as usize) * (cameras_x as usize) + xp as usize;
                let at = camera_position(
                    self.positions, cp, xp, yp, self.image_w0, self.image_h0, pyramid.image_divisions, cameras_x,
                );
                if let Some((_, y)) = at {
                    *top = top.min(y);
                    *bottom = bottom.max(y);
                }
            }
        }
        for ((a, ya), (b, yb)) in columns.into_iter().flatten() {
            down.0 += i64::from(yb) - i64::from(ya);
            down.1 += i64::from(b - a);
        }
        let concat = f64::from(self.level.image_concat.max(1));
        let frame = (f64::from(self.image_w0) * f64::from(divisions), f64::from(self.image_h0) * f64::from(divisions));
        let reach = (0..bands as usize)
            .map(|b| {
                let top = extent[b..b + tiles as usize].iter().map(|e| e.0).fold(f64::INFINITY, f64::min);
                let bottom = extent[b..=b + beyond as usize].iter().map(|e| e.1).fold(f64::NEG_INFINITY, f64::max);
                if top.is_finite() {
                    let first = (top / concat).floor() as i64 - 2;
                    let past = ((bottom + frame.1) / concat).ceil() as i64 + i64::from(self.level.image_height) + 2;
                    (first, past)
                } else {
                    (0, 0)
                }
            })
            .collect();
        // Where the images are placed whole, their cut is all there is.
        let cut = tiles > 1;
        let crosses = |(span, steps): (i64, i64), frame: f64| {
            let overlap = if steps == 0 { 0.0 } else { frame - span as f64 / steps as f64 };
            cut && (overlap / concat).abs() < 1.0
        };
        (reach, (crosses(across, frame.0), crosses(down, frame.1)))
    }
}

/// Look up a camera's position record.
///
/// A (0, 0) coordinate recorded for any camera other than the one at the origin
/// marks an inactive ("ghost") camera, and yields `None`. When the position
/// buffer is absent, synthesizes a grid position from the level-0 camera-frame
/// size.
#[allow(clippy::too_many_arguments)]
fn camera_position(
    positions: Option<&PositionBuffer>,
    cp: usize,
    xp: u32,
    yp: u32,
    image_w0: u32,
    image_h0: u32,
    divisions: u32,
    cameras_x: u32,
) -> Option<(f64, f64)> {
    match positions {
        Some(buf) if cp < buf.positions.len() => {
            let p = &buf.positions[cp];
            if p.x == 0 && p.y == 0 && (xp != 0 || yp != 0) {
                return None;
            }
            Some((p.x as f64, p.y as f64))
        }
        _ => {
            // No position buffer: fall back to a regular, non-overlapping
            // grid of camera frames. Slides without recorded positions were
            // captured on such a grid, so this reconstructs it exactly.
            let positions_x = cameras_x as f64;
            let frame_w = (image_w0 as f64) * divisions as f64;
            let frame_h = (image_h0 as f64) * divisions as f64;
            let cp_f = cp as f64;
            Some((
                (cp_f % positions_x.max(1.0)) * frame_w,
                (cp_f / positions_x.max(1.0)).floor() * frame_h,
            ))
        }
    }
}

/// Compute the level-pixel x-coordinate of the placement immediately to the
/// right of this one, used for camera-aligned dst widths.
///
/// Falls back to `this_pos + src_w` when no real next camera exists (right edge
/// of slide, or next camera is a ghost).
#[allow(clippy::too_many_arguments)]
fn next_x_position(
    positions: Option<&PositionBuffer>,
    xx: u32,
    xx_step: u32,
    divisions: u32,
    cameras_x: u32,
    yp: u32,
    image_w0_f: f64,
    image_h0: u32,
    image_concat_f: f64,
    this_pos_x_f: f64,
    src_w: u32,
) -> f64 {
    let next_xx = xx + xx_step;
    let next_xp = next_xx / divisions;
    let next_sub_col = next_xx - next_xp * divisions;
    if next_xp >= cameras_x {
        return this_pos_x_f + src_w as f64;
    }
    let cp_next = (yp as usize) * (cameras_x as usize) + next_xp as usize;
    match camera_position(
        positions, cp_next, next_xp, yp, image_w0_f as u32, image_h0,
        divisions, cameras_x,
    ) {
        Some((nx, _ny)) => (nx + image_w0_f * next_sub_col as f64) / image_concat_f,
        None => this_pos_x_f + src_w as f64,
    }
}

/// Compute the level-pixel y-coordinate of the placement immediately below this
/// one.
///
/// Same fallback rule as `next_x_position`.
#[allow(clippy::too_many_arguments)]
fn next_y_position(
    positions: Option<&PositionBuffer>,
    yy: u32,
    yy_step: u32,
    divisions: u32,
    cameras_x: u32,
    cameras_y: u32,
    xp: u32,
    image_w0: u32,
    image_h0_f: f64,
    image_concat_f: f64,
    this_pos_y_f: f64,
    src_h: u32,
) -> f64 {
    let next_yy = yy + yy_step;
    let next_yp = next_yy / divisions;
    let next_sub_row = next_yy - next_yp * divisions;
    if next_yp >= cameras_y {
        return this_pos_y_f + src_h as f64;
    }
    let cp_next = (next_yp as usize) * (cameras_x as usize) + xp as usize;
    match camera_position(
        positions, cp_next, xp, next_yp, image_w0, image_h0_f as u32,
        divisions, cameras_x,
    ) {
        Some((_nx, ny)) => (ny + image_h0_f * next_sub_row as f64) / image_concat_f,
        None => this_pos_y_f + src_h as f64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::HierEntry;
    use crate::manifest;
    use crate::positions::Position;

    /// A regular-grid slide with no overlap, of `images` x `images` stored
    /// images of `side` px and `levels` halving levels, whose camera frame is
    /// `divisions` x `divisions` images. A `positioned` slide declares camera
    /// positions, so a level's images that span several camera frames are cut
    /// into one placement per frame; otherwise each image is placed whole.
    fn grid(divisions: u32, images: u32, side: u32, levels: u32, positioned: bool) -> Pyramid {
        let nonhier = if positioned {
            "NONHIER_COUNT = 1\nNONHIER_0_NAME = VIMSLIDE_POSITION_BUFFER\nNONHIER_0_COUNT = 1\n\
             NONHIER_0_SECTION = NONHIER_0_SECTION\nNONHIER_0_VAL_0 = default\n\
             NONHIER_0_VAL_0_SECTION = NONHIER_0_VAL_0_SECTION\n"
        } else {
            "NONHIER_COUNT = 0\n"
        };
        let mut ini = format!(
            "[GENERAL]\nIMAGENUMBER_X = {images}\nIMAGENUMBER_Y = {images}\n\
             CameraImageDivisionsPerSide = {divisions}\n\n\
             [HIERARCHICAL]\nINDEXFILE = Index.dat\nPAGEELEMENTCOUNT = 128\nPAGELENGTH = 2048\n\
             HIER_COUNT = 1\n{nonhier}HIER_0_NAME = Slide zoom level\n\
             HIER_0_COUNT = {levels}\nHIER_0_SECTION = LAYER_0_SECTION\n"
        );
        for k in 0..levels {
            ini += &format!("HIER_0_VAL_{k}_SECTION = LAYER_0_LEVEL_{k}_SECTION\n");
        }
        ini += "\n[DATAFILE]\nFILE_COUNT = 1\nFILE_0 = Data0000.dat\n";
        for k in 0..levels {
            ini += &format!(
                "\n[LAYER_0_LEVEL_{k}_SECTION]\nDIGITIZER_WIDTH = {side}\nDIGITIZER_HEIGHT = {side}\n\
                 IMAGE_FORMAT = JPEG\nIMAGE_CONCAT_FACTOR = {}\n",
                u32::from(k > 0)
            );
        }
        Pyramid::from_manifest(&manifest::parse(&ini).expect("parse")).expect("pyramid")
    }

    /// The level's stored images, one per `image_concat`-th level-0 image.
    fn record(pyramid: &Pyramid, level: &PyramidLevel) -> Vec<HierEntry> {
        let (n, c) = (pyramid.images_across, level.image_concat);
        (0..n)
            .step_by(c as usize)
            .flat_map(|y| (0..n).step_by(c as usize).map(move |x| (x, y)))
            .map(|(x, y)| HierEntry { image: y * n + x, offset: 0, length: 0, file: 0 })
            .collect()
    }

    /// Every placement of a level's `entries`, in the order they paint.
    fn build_placements(
        pyramid: &Pyramid,
        level: &PyramidLevel,
        side: u32,
        entries: &[HierEntry],
        positions: Option<&PositionBuffer>,
    ) -> Result<Vec<Placement>> {
        let placer = Placer::new(pyramid, level, side, side, positions);
        let mut out = Vec::new();
        for entry in entries {
            placer.place(entry, |_, _, p| out.push(p))?;
        }
        Ok(out)
    }

    /// On a regular grid every stored image is placed whole and side by side,
    /// at every level, whatever the camera frame's division count. No image
    /// is cropped and nothing is left for the fill colour.
    #[test]
    fn a_regular_grid_tiles_every_level_for_any_division_count() {
        for divisions in [1, 2, 4] {
            let (images, side) = (8, 64);
            let pyramid = grid(divisions, images, side, 4, false);
            for level in &pyramid.levels {
                let entries = record(&pyramid, level);
                let placed = build_placements(&pyramid, level, side, &entries, None).expect("placements");
                let per_side = images / level.image_concat;
                assert_eq!(placed.len() as u32, per_side * per_side, "divisions {divisions}");
                assert_eq!(level.width, u64::from(per_side * side));
                for p in &placed {
                    assert_eq!((u32::from(p.src_width), u32::from(p.src_height)), (side, side));
                    assert_eq!((u32::from(p.dst_width), u32::from(p.dst_height)), (side, side), "divisions {divisions}");
                    assert_eq!(i64::from(p.pos_x) % i64::from(side), 0);
                    assert_eq!(i64::from(p.pos_y) % i64::from(side), 0);
                }
                let mut cells: Vec<(i64, i64)> = placed.iter().map(|p| (i64::from(p.pos_x), i64::from(p.pos_y))).collect();
                cells.sort_unstable();
                cells.dedup();
                assert_eq!(cells.len(), placed.len(), "divisions {divisions}: placements overlap");
            }
        }
    }

    /// Cut per camera frame, a regular grid's images are cut a fraction of a
    /// pixel wide below a few levels, yet each still paints exactly as stored.
    /// A cut's start rounds the same way as its position, and sampling from
    /// the cut's true start takes back both roundings.
    #[test]
    fn cuts_a_fraction_of_a_pixel_wide_paint_their_image_whole() {
        let (images, side) = (16, 30);
        let src = source(side, side, |x, y| [(x * 8) as u8, (y * 8) as u8, ((x * 3 + y * 5) * 7) as u8]);
        for divisions in [1, 2, 4] {
            let pyramid = grid(divisions, images, side, 5, true);
            for level in &pyramid.levels {
                let entries = record(&pyramid, level);
                let placed = build_placements(&pyramid, level, side, &entries, None).expect("placements");
                let (w, h) = (level.width as usize, level.height as usize);
                let mut canvas = vec![0; w * h * 3];
                let mut rows: Vec<&mut [u8]> = canvas.chunks_mut(w * 3).collect();
                let mut scratch = Scratch::default();
                let (_, crosses) = Placer::new(&pyramid, level, side, side, None).survey(images / divisions);
                for p in &placed {
                    paint(p, &src, (0, 0, w as i64, h as i64), (0, 0), crosses, &mut rows, &mut scratch);
                }
                let fractional = level.tile_w.fract() != 0.0;
                for y in 0..h {
                    for x in 0..w {
                        let at = ((y % side as usize) * side as usize + x % side as usize) * 3;
                        assert_eq!(
                            canvas[(y * w + x) * 3..][..3],
                            src.as_slice()[at..at + 3],
                            "divisions {divisions}, level {} (cut {}, fractional {fractional}) at ({x}, {y})",
                            level.level,
                            level.tile_w,
                        );
                    }
                }
            }
        }
    }

    /// A read finds band by band exactly the placements, in exactly the order,
    /// that placing the whole level and keeping those under the read finds.
    /// The cameras sit off their grid and overlap, some took nothing, the
    /// position records stop short of the last cameras, which fall back to
    /// the grid, and the index lists entries out of order. Images are placed
    /// whole or cut per camera frame.
    #[test]
    fn bands_find_what_a_whole_level_places() {
        for (divisions, positioned) in [1, 2, 4].into_iter().flat_map(|d| [(d, false), (d, true)]) {
            let (images, side) = (32, 64);
            let pyramid = grid(divisions, images, side, 5, positioned);
            let (cameras, step) = (images / divisions, (side * divisions - 10) as i32);
            let off = |k: u32| (k * 7919 % 23) as i32 - 11;
            let mut positions: Vec<Position> = (0..cameras * cameras)
                .map(|cp| Position { flag: 1, x: (cp % cameras) as i32 * step + off(cp), y: (cp / cameras) as i32 * step + off(cp + 5) })
                .collect();
            for cp in (3..positions.len()).step_by(17) {
                positions[cp] = Position { flag: 0, x: 0, y: 0 };
            }
            positions.truncate(positions.len() - (cameras as usize).div_ceil(2));
            let buf = PositionBuffer { positions, compressed: false, has_meaningful_flags: true };
            for level in &pyramid.levels {
                let mut entries = record(&pyramid, level);
                for i in (0..entries.len().saturating_sub(5)).step_by(13) {
                    entries.swap(i, i + 5);
                }
                let whole = build_placements(&pyramid, level, side, &entries, Some(&buf)).expect("placements");
                let placer = Placer::new(&pyramid, level, side, side, Some(&buf));
                let bands = Placements::new(&placer, &entries);
                let (w, h) = (level.width as i64, level.height as i64);
                let mut rects = vec![(0, 0, w, h), (0, 0, 1, 1), (w - 1, h - 1, w, h), (-9, -9, 4, 4), (w / 3, h / 3, w / 3 + 37, h / 3 + 29)];
                rects.extend((-8..h + 8).step_by(7).map(|y| (0, y, w, y + 5)));
                for rect in rects {
                    let want: Vec<Placement> = whole.iter().filter(|p| p.meets(rect)).copied().collect();
                    let got = bands.meeting(&placer, rect).expect("meeting");
                    assert_eq!(got, want, "divisions {divisions}, positioned {positioned}, level {}, {rect:?}", level.level);
                }
                assert_eq!(bands.count(&placer).expect("count"), whole.len());
            }
        }
    }

    /// A `w` x `h` RGB source whose pixel at column `x`, row `y` is `px(x, y)`.
    fn source(w: u32, h: u32, px: impl Fn(u32, u32) -> [u8; 3]) -> Array {
        let data = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).flat_map(|(x, y)| px(x, y)).collect();
        Array::from_raw(data, [1, 1, h, w, 3], ChannelStorage::Interleaved, SampleType::U8).expect("source")
    }

    /// A placement at (`x`, `y`), `shift` past it, cut to `src` and owning a
    /// `dst` slot.
    fn placed(pos: (i32, i32), shift: (i8, i8), src: (u16, u16, u16, u16), dst: (u16, u16)) -> Placement {
        Placement {
            file: 0,
            offset: 0,
            length: 0,
            pos_x: pos.0,
            pos_y: pos.1,
            src_x: src.0,
            src_y: src.1,
            src_width: src.2,
            src_height: src.3,
            dst_width: dst.0,
            dst_height: dst.1,
            shift_x: shift.0,
            shift_y: shift.1,
        }
    }

    #[test]
    fn a_second_request_is_told_from_a_first() {
        let seen = Seen::new();
        // Unit 0 is not the empty slot.
        assert!(!seen.again(0));
        assert!(seen.again(0));
        let unit = (3u64 << 32) | 4096;
        assert!(!seen.again(unit));
        assert!(seen.again(unit));
        assert!(seen.again(unit));
        // A walk meets each image once, and none of them is taken for a
        // second request.
        let fresh = Seen::new();
        assert!((0..10_000u64).all(|k| !fresh.again(k << 13)));
    }

    /// The RGB pixels `p` paints into a canvas of the region `rect`, zeroes
    /// where it paints nothing.
    fn painted(p: &Placement, src: &Array, rect: (i64, i64, i64, i64)) -> Vec<u8> {
        let w = (rect.2 - rect.0) as usize * 3;
        let mut canvas = vec![0; w * (rect.3 - rect.1) as usize];
        let mut rows: Vec<&mut [u8]> = canvas.chunks_mut(w).collect();
        paint(p, src, rect, (0, 0), (false, false), &mut rows, &mut Scratch::default());
        canvas
    }

    /// Every shift's two taps weigh 128 in all and sample the point `shift`
    /// 128ths of a pixel before the pixel.
    #[test]
    fn linear_taps_sample_the_shifted_point() {
        for shift in i8::MIN..=i8::MAX {
            let taps = linear(shift);
            assert_eq!(taps.w.iter().map(|&w| u32::from(w)).sum::<u32>(), 128, "shift {shift}");
            assert_eq!(taps.first * 128 + i64::from(taps.w[1]), -i64::from(shift), "shift {shift}");
        }
    }

    /// A flat cut paints flat at any shift, though the pixels around it in
    /// its image differ, because a placement samples only its own cut.
    #[test]
    fn a_shifted_placement_samples_only_its_cut() {
        let src = source(24, 20, |x, y| if (3..17).contains(&x) && (2..15).contains(&y) { [200, 90, 30] } else { [0, 255, 0] });
        for shift in [(64, 0), (0, -64), (-64, 64), (37, -51), (-1, 1), (127, -128), (-100, 90)] {
            let p = placed((5, 7), shift, (3, 2, 14, 13), (15, 14));
            let canvas = painted(&p, &src, (0, 0, 30, 30));
            for y in 0..30 {
                for x in 0..30 {
                    let inside = (5..20).contains(&x) && (7..21).contains(&y);
                    let want = if inside { [200, 90, 30] } else { [0, 0, 0] };
                    assert_eq!(canvas[(y * 30 + x) * 3..][..3], want, "shift {shift:?} at ({x}, {y})");
                }
            }
        }
    }

    /// On a ramp, a half-pixel shift paints the midpoints and a quarter-pixel
    /// one the points a quarter of the way along, exactly; the first pixel's
    /// left tap repeats the cut's edge.
    #[test]
    fn a_shift_samples_between_source_pixels() {
        let src = source(30, 4, |x, _| [4 * x as u8, 2 * x as u8, 0]);
        let half = painted(&placed((0, 0), (-64, 0), (0, 0, 30, 4), (28, 4)), &src, (0, 0, 28, 4));
        let quarter = painted(&placed((0, 0), (32, 0), (0, 0, 30, 4), (28, 4)), &src, (0, 0, 28, 4));
        for y in 0..4 {
            for x in 0..28 {
                assert_eq!(half[(y * 28 + x) * 3..][..2], [4 * x as u8 + 2, 2 * x as u8 + 1], "({x}, {y})");
                // A quarter of 2 per pixel is a half, which rounds up.
                let want = if x == 0 { [0, 0] } else { [4 * x as u8 - 1, 2 * x as u8] };
                assert_eq!(quarter[(y * 28 + x) * 3..][..2], want, "({x}, {y})");
            }
        }
    }

    /// A placement that crosses samples its image past its cut, shifted or
    /// not, where one that does not repeats the cut's edge.
    #[test]
    fn a_crossing_placement_samples_past_its_cut() {
        let src = source(30, 4, |x, _| [4 * x as u8, 0, 0]);
        let paint_with = |p: &Placement, crosses| {
            let mut canvas = [0; 12 * 3];
            let mut rows: Vec<&mut [u8]> = canvas.chunks_mut(12 * 3).collect();
            paint(p, &src, (0, 0, 12, 1), (0, 0), crosses, &mut rows, &mut Scratch::default());
            canvas.chunks(3).map(|px| px[0]).collect::<Vec<u8>>()
        };
        // Half a pixel back from a cut starting at column 10: the first pixel
        // falls between columns 9 and 10.
        let shifted = placed((0, 0), (64, 0), (10, 0, 8, 4), (8, 1));
        assert_eq!(paint_with(&shifted, (true, false))[0], 38);
        assert_eq!(paint_with(&shifted, (false, false))[0], 40);
        // A slot a pixel wider than its cut ends on column 18 or repeats 17.
        let wide = placed((0, 0), (0, 0), (10, 0, 8, 4), (9, 1));
        assert_eq!(paint_with(&wide, (true, false))[8], 72);
        assert_eq!(paint_with(&wide, (false, false))[8], 68);
    }

    /// A level cut per camera frame crosses on each axis where the frames
    /// overlap by under a pixel at its scale, and on both without positions.
    /// Cameras that took nothing do not count towards the step.
    #[test]
    fn frames_cross_where_they_overlap_by_under_a_pixel() {
        let (divisions, images, side) = (2, 64, 64);
        let pyramid = grid(divisions, images, side, 7, true);
        let cameras = images / divisions;
        let frame = (side * divisions) as i32;
        let mut positions: Vec<Position> = (0..cameras * cameras)
            .map(|cp| Position { flag: 1, x: (cp % cameras) as i32 * (frame - 10), y: (cp / cameras) as i32 * (frame - 40) })
            .collect();
        for cp in (5..positions.len()).step_by(11) {
            positions[cp] = Position { flag: 0, x: 0, y: 0 };
        }
        let buf = PositionBuffer { positions, compressed: false, has_meaningful_flags: true };
        for level in &pyramid.levels {
            let (_, crosses) = Placer::new(&pyramid, level, side, side, Some(&buf)).survey(cameras);
            let cut = level.tiles_per_image > 1;
            let concat = f64::from(level.image_concat);
            assert_eq!(crosses, (cut && 10.0 / concat < 1.0, cut && 40.0 / concat < 1.0), "level {}", level.level);
            let (_, crosses) = Placer::new(&pyramid, level, side, side, None).survey(cameras);
            assert_eq!(crosses, (cut, cut), "level {}", level.level);
        }
    }

    /// A shifted placement paints the same pixels read in pieces as read
    /// whole, since what it paints depends on the canvas position alone.
    #[test]
    fn a_shifted_placement_reads_the_same_in_pieces() {
        let src = source(40, 36, |x, y| [(x * 7 + y * 3) as u8, (x * x + y) as u8, ((x ^ y) * 9) as u8]);
        for shift in [(37, -51), (-64, 0), (0, 64), (1, -1), (-128, 127), (100, -90)] {
            let p = placed((6, 4), shift, (4, 5, 31, 28), (29, 26));
            let whole = painted(&p, &src, (0, 0, 40, 36));
            for rect in [(0, 0, 40, 17), (0, 17, 40, 36), (0, 0, 13, 36), (13, 0, 40, 36), (9, 11, 21, 23), (34, 29, 35, 30)] {
                let part = painted(&p, &src, rect);
                let w = (rect.2 - rect.0) as usize;
                for y in 0..(rect.3 - rect.1) as usize {
                    for x in 0..w {
                        let at = ((y + rect.1 as usize) * 40 + x + rect.0 as usize) * 3;
                        assert_eq!(part[(y * w + x) * 3..][..3], whole[at..at + 3], "shift {shift:?}, {rect:?} at ({x}, {y})");
                    }
                }
            }
        }
    }
}
