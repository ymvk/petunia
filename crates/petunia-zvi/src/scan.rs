// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The ZVI scan, its series and its levels.
//!
//! # The plane table
//!
//! A ZVI is a flat list of `Image/Item(n)` planes with no ordering guarantee
//! worth relying on. Each plane's `Tags` stream carries its own coordinates in
//! [`tags::INDEX_Z`], [`tags::INDEX_C`] and [`tags::INDEX_TILE`], so the axes
//! are built from the tags rather than from the item numbering.
//!
//! # Mosaics
//!
//! A mosaic ZVI stores one full-size plane per tile and channel, and places
//! them by stage position, taking [`tags::STAGE_X`] and [`tags::STAGE_Y`] in
//! microns and dividing by the pixel size. That model reproduces the
//! file's own declared [`tags::WIDTH`] and height to the pixel.
//!
//! Adjacent tiles overlap by around a hundred pixels. This reader paints whole
//! tiles in ascending tile index and lets later tiles win the shared pixels. It
//! does not derive a per-tile slot and crop to it. A slot that rounds wider
//! than its source tile leaves the tail unpainted, giving a white lattice that
//! is easy to ship unnoticed. Painting the full tile makes that
//! unrepresentable, since a pixel inside any tile's rectangle is always
//! written, and the only way to leave a gap is for the tiles themselves not to
//! cover the plane.
//!
//! They nearly always do. The exception is a one-pixel ragged edge. The level's
//! origin is the minimum stage position over every tile, and the stage jitters
//! by a fraction of a pixel, so a row's leftmost tile may begin one pixel in.
//! Those
//! pixels were never imaged, and this reader leaves them zero rather than
//! extending a neighbouring tile over them, because ZVI declares no fill colour
//! and shifting tiles off their measured positions would trade a true edge for
//! a false interior. The invariant that any such hole is one pixel wide and
//! touches an edge is tested, so an interior hole fails loudly.
//!
//! Tile brightness is not equalised either. Adjacent fields can differ by
//! several percent where no shading correction was applied, and that banding is
//! in the file; blending it away would be inventing pixels.
//!
//! # Axes
//!
//! Z and C come from the index tags, and T is declared absent. Three more
//! per-plane index tags exist and are zero in every file seen; one is plausibly
//! time, but guessing which would put an axis in the public API on no evidence.
//! Instead the plane table is keyed by `(z, c, tile)` and a duplicate key is a
//! hard error, so a file that does carry a fourth axis fails loudly rather than
//! dropping planes into the same slot.
//!
//! Both axes are numbered from zero without gaps, in the order of the positions
//! the file states. Planes saved at Z positions 0, 2 and 5 are a stack of three
//! focal planes. A plane that one channel has and another lacks reads as zeros
//! in the channel that lacks it.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use petunia_core::concurrency::{inner_parallelism, pin};

use petunia_core::{Array, Axes, AxisExtent, ChannelDesc, ChannelStorage, DimensionOrder, Error, ImageDesc, ImageRole, LevelBackend, LevelInfo, Photometric, Metadata, Result, SampleType, Source, metadata};

use petunia_core::ImageParts;
use crate::cfb::{Cfb, Plan};
use crate::plane::{PixelFormat, PlaneHeader};
use crate::tags::{self, UNIT_MICRON};
use crate::{thumbnail, variant::TagTable};


/// One placed plane, holding where its pixels live and where they go.
struct Placement {
    plan: Plan,
    header: PlaneHeader,
    z: u32,
    c: u32,
    /// Top-left in level pixels.
    px: u32,
    py: u32,
}

/// An opened ZVI file.
pub struct Scan {
    series: Vec<Series>,
    properties: Metadata,
}

impl Scan {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let source: Arc<dyn Source> = petunia_core::source::open_file(path.as_ref())?;
        Self::from_source(source)
    }

    /// Parse a ZVI over an already-open [`Source`].
    ///
    /// ZVI is a single self-contained file with no sidecars and no tile
    /// directory, so unlike MIRAX or VMS this reader works unchanged over a
    /// remote or in-memory source.
    pub fn from_source(source: Arc<dyn Source>) -> Result<Self> {
        let cfb = Arc::new(Cfb::open(source)?);
        build(cfb)
    }
}

/// The place one plane sits in the level, in level pixels.
///
/// See [`Scan::tile_layout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub z: u32,
    pub c: u32,
}

impl Scan {
    /// The placement of every stored plane in the main image.
    ///
    /// A mosaic ZVI is a set of overlapping camera fields positioned by stage
    /// coordinate, and that geometry is not recoverable from the stitched
    /// pixels afterwards. Exposing it lets a caller reason about the
    /// acquisition, meaning which fields exist, where they overlap and which
    /// part of a region came from one exposure. It also lets the test suite
    /// check coverage *exactly* rather than by looking for holes in the output.
    ///
    /// The order is the paint order, ascending by tile index, so later entries
    /// win the pixels they share with earlier ones. A non-mosaic file returns
    /// one rect per (z, c) at the origin.
    ///
    /// `z` and `c` index the image's axes, which have no gaps where the
    /// positions the file states do.
    pub fn tile_layout(&self) -> Vec<TileRect> {
        let Some(Series { levels, .. }) = self.series.first() else {
            return Vec::new();
        };
        match levels.first().map(|l| l.as_ref()) {
            Some(ZviLevel::Planes { placements, .. }) => placements
                .iter()
                .map(|p| TileRect {
                    x: p.px,
                    y: p.py,
                    width: p.header.width,
                    height: p.header.height,
                    z: p.z,
                    c: p.c,
                })
                .collect(),
            _ => Vec::new(),
        }
    }
}

impl Scan {
    /// This parse, as the user-facing [`petunia_core::Scan`].
    ///
    /// This borrows rather than consumes. Every level is an `Arc`, so the call
    /// is a handful of refcount bumps and the reader's own accessors stay
    /// usable.
    pub fn to_scan(&self) -> petunia_core::Scan {
        let images = self
            .series
            .iter()
            .map(|p| ImageParts {
                desc: p.desc.clone(),
                levels: p
                    .levels
                    .iter()
                    .map(|l| Arc::clone(l) as Arc<dyn petunia_core::LevelBackend>)
                    .collect(),
                channels: p.channels.clone(),
                icc_profile: None,
                default_plane: p.desc.middle_plane(),
            })
            .collect();
        petunia_core::Scan::from_parts(images, self.properties.clone(), 0)
    }
}

/// One addressable image, either the plane stack or the saved thumbnail.
pub struct Series {
    desc: ImageDesc,
    levels: Vec<std::sync::Arc<ZviLevel>>,
    channels: Vec<ChannelDesc>,
}

/// ZVI stores exactly one resolution, so a "level" is either the placed plane
/// stack or the already-decoded thumbnail bitmap.
enum ZviLevel {
    Planes {
        cfb: Arc<Cfb>,
        info: LevelInfo,
        placements: Vec<Placement>,
    },
    /// A decoded image held in memory, which is the thumbnail at tens of KB.
    Static { info: LevelInfo, image: Array },
}

impl ZviLevel {
    fn bounds(&self, y: (u32, u32), x: (u32, u32)) -> Result<()> {
        let info = self.level_info();
        info.check_region((y.0, y.1), (x.0, x.1))
    }

    /// Paint every placement of `(z, c)` that intersects the region into
    /// `dst`, which is one `Y*X` planar slab.
    fn paint(
        &self,
        z: u32,
        c: u32,
        y: (u32, u32),
        x: (u32, u32),
        dst: &mut [u8],
    ) -> Result<()> {
        let (cfb, placements) = match self {
            ZviLevel::Planes { cfb, placements, .. } => (cfb, placements),
            ZviLevel::Static { .. } => unreachable!("static levels do not paint"),
        };
        petunia_core::source::with_scratch(|span| self.paint_with(cfb, placements, z, c, y, x, dst, span))
    }

    /// [`ZviLevel::paint`] with `span`, a band buffer the thread keeps, so
    /// region after region allocates it only when it grows.
    #[allow(clippy::too_many_arguments)]
    fn paint_with(
        &self,
        cfb: &Cfb,
        placements: &[Placement],
        z: u32,
        c: u32,
        y: (u32, u32),
        x: (u32, u32),
        dst: &mut [u8],
        span: &mut Vec<u8>,
    ) -> Result<()> {
        let out_w = (x.1 - x.0) as usize;
        // Placements are stored in ascending tile index, so a later tile
        // overwrites the overlap it shares with an earlier one.
        for p in placements.iter().filter(|p| p.z == z && p.c == c) {
            let bpp = p.header.bytes_per_pixel() as usize;
            let tx1 = p.px.saturating_add(p.header.width);
            let ty1 = p.py.saturating_add(p.header.height);
            let ix0 = x.0.max(p.px);
            let iy0 = y.0.max(p.py);
            let ix1 = x.1.min(tx1);
            let iy1 = y.1.min(ty1);
            if ix1 <= ix0 || iy1 <= iy0 {
                continue;
            }
            let src_row_bytes = p.header.row_bytes();
            let copy_w = (ix1 - ix0) as usize;
            let copy_h = (iy1 - iy0) as usize;
            let src_x = (ix0 - p.px) as usize;
            let src_y = (iy0 - p.py) as usize;
            let dst_x = (ix0 - x.0) as usize;
            let dst_y = (iy0 - y.0) as usize;

            if copy_w == p.header.width as usize && copy_w == out_w {
                // Full-width slice of both source and destination: the rows
                // are contiguous on each side, so this is one read.
                let off = p.header.offset_of(src_y, 0);
                let start = dst_y * out_w * bpp;
                cfb.read_plan(&p.plan, off, &mut dst[start..start + copy_h * src_row_bytes])?;
                continue;
            }
            let row_bytes = copy_w * bpp;
            if src_row_bytes <= SPAN_RATIO * row_bytes {
                // Rows not much wider than the region: read bands of whole
                // spans, from the region's first byte in a row to its last in
                // a later one, in one call each, since a call per row costs
                // more than the bytes between them.
                let band = (SPAN_BYTES / src_row_bytes).max(1);
                for r0 in (0..copy_h).step_by(band) {
                    let rows = band.min(copy_h - r0);
                    let off = p.header.offset_of(src_y + r0, src_x);
                    span.resize((rows - 1) * src_row_bytes + row_bytes, 0);
                    cfb.read_plan(&p.plan, off, span)?;
                    for r in 0..rows {
                        let start = ((dst_y + r0 + r) * out_w + dst_x) * bpp;
                        dst[start..start + row_bytes].copy_from_slice(&span[r * src_row_bytes..r * src_row_bytes + row_bytes]);
                    }
                }
                continue;
            }
            // One read per row of a region much narrower than its rows,
            // straight into the destination.
            for r in 0..copy_h {
                let off = p.header.offset_of(src_y + r, src_x);
                let start = ((dst_y + r) * out_w + dst_x) * bpp;
                cfb.read_plan(&p.plan, off, &mut dst[start..start + row_bytes])?;
            }
        }
        Ok(())
    }
}

/// How much wider than a region its stored rows may be for a read to take the
/// bytes between the region's rows too, rather than call once per row.
///
/// The bar is high because a call per row is the dearer side even for narrow
/// regions. A tile that overlaps a mosaic field by a few dozen pixels takes
/// rows of a hundred bytes, and small reads of one file do not run in
/// parallel, so ten workers each reading hundreds of rows a field went no
/// faster than one. Copying the bytes between them costs only bandwidth.
const SPAN_RATIO: usize = 64;

/// The most bytes such a read takes at once.
const SPAN_BYTES: usize = 1 << 20;

/// The fewest bytes a band of a read holds, so a small read stays on one
/// thread, where handing work to others would cost more than it saves.
const BAND_BYTES: usize = 1 << 20;

/// The bytes of `planes` planes of `w` by `h` samples of `bytes` bytes each.
///
/// # Errors
///
/// [`Error::InvalidOperation`] for more bytes than a buffer holds, which on a
/// 32-bit target is a read of 2 GiB.
fn read_len(planes: [u32; 3], w: u32, h: u32, bytes: usize) -> Result<usize> {
    let [t, c, z] = planes;
    [w, h, t, c, z]
        .iter()
        .try_fold(bytes, |n, &k| n.checked_mul(k as usize))
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| Error::InvalidOperation {
            operation: "read",
            reason: format!("{t} x {c} x {z} planes of {w} x {h} samples are more bytes than a buffer holds"),
        })
}

/// The rows of each band that a read of `planes` planes of `rows` rows of
/// `row_bytes` bytes is cut into, so the bands about fill `budget` threads
/// and each holds at least [`BAND_BYTES`].
fn band_rows(rows: usize, row_bytes: usize, planes: usize, budget: usize) -> usize {
    let per_plane = budget.div_ceil(planes.max(1)).max(1);
    let least = BAND_BYTES.div_ceil(row_bytes.max(1));
    rows.div_ceil(per_plane).max(least).clamp(1, rows.max(1))
}

/// Run `f` on each of `items` on up to `budget` threads, and return an error
/// one of them returned, after which no further item starts.
fn each<T: Send>(items: Vec<T>, budget: usize, f: impl Fn(T) -> Result<()> + Sync) -> Result<()> {
    let workers = budget.min(items.len());
    if workers <= 1 {
        return items.into_iter().try_for_each(f);
    }
    // The items are the pool's units, each taken out of its place by the
    // thread that claims it.
    let items: Vec<Mutex<Option<T>>> = items.into_iter().map(|item| Mutex::new(Some(item))).collect();
    let stop = AtomicBool::new(false);
    let failed: Mutex<Option<Error>> = Mutex::new(None);
    petunia_kernels::pool::for_units(items.len(), workers, |i| {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        let Some(item) = items[i].lock().unwrap().take() else {
            return;
        };
        if let Err(e) = pin(1, || f(item)) {
            stop.store(true, Ordering::Relaxed);
            failed.lock().unwrap().get_or_insert(e);
        }
    });
    failed.into_inner().unwrap().map_or(Ok(()), Err)
}

/// Native `LevelBackend`.
///
/// `decode` *is* this reader's decode, and it carries no axis checks. Core runs
/// those once against `LevelInfo::axes` above the trait. The level is an
/// owned, shareable `Arc<dyn LevelBackend>`, so `Scan` holds it directly
/// instead of re-resolving it on every decode.
impl LevelBackend for ZviLevel {
    fn info(&self) -> &LevelInfo {
        self.level_info()
    }

    fn decode(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
    ) -> petunia_core::Result<petunia_core::Array> {
        let (plane, c) = (sel.plane, sel.c);
        let (y, x) = ((rect.y0, rect.y1), (rect.x0, rect.x1));
        // The thumbnail is already interleaved; routing it through the planar
        // path and back cost two transposes for the common full-RGB read.
        if let ZviLevel::Static { image, .. } = self {
            self.bounds(y, x)?;
            return Ok(image
                .crop(x.0, y.0, x.1 - x.0, y.1 - y.0)?
                .select_channels(c.0, c.1)?
                .to_layout(layout));
        }
        Ok(self
            .read((plane.t, plane.t + 1), c, (plane.z, plane.z + 1), y, x)?
            .to_layout(layout))
    }

    fn decode_into(
        &self,
        rect: petunia_core::LevelRect,
        sel: petunia_core::Selection,
        layout: petunia_core::ChannelStorage,
        out: &mut [u8],
    ) -> petunia_core::Result<()> {
        let info = self.level_info();
        let n_c = sel.c.1 - sel.c.0;
        let expected = read_len([1, n_c, 1], rect.width(), rect.height(), info.sample_type.bytes())?;
        if matches!(self, ZviLevel::Planes { .. })
            && (layout == ChannelStorage::Planar || n_c == 1)
            && out.len() == expected
        {
            let (y, x) = ((rect.y0, rect.y1), (rect.x0, rect.x1));
            self.bounds(y, x)?;
            if !rect.is_empty() && n_c > 0 {
                self.paint_bands(sel.c, (sel.plane.z, sel.plane.z + 1), y, x, out, true)?;
            }
            return Ok(());
        }
        petunia_core::backend::fill_from(out, self.decode(rect, sel, layout)?.as_slice())
    }
}

impl ZviLevel {
    pub(crate) fn level_info(&self) -> &LevelInfo {
        match self {
            ZviLevel::Planes { info, .. } | ZviLevel::Static { info, .. } => info,
        }
    }

    /// Paint `[C, Z, Y, X]` planar slabs directly into `data` in parallel bands.
    ///
    /// The file's samples are little-endian, and an array's are in the order of
    /// the machine.
    fn paint_bands(
        &self,
        c: (u32, u32),
        z: (u32, u32),
        y: (u32, u32),
        x: (u32, u32),
        data: &mut [u8],
        zero_bands: bool,
    ) -> Result<()> {
        let info = self.level_info();
        let out_h = y.1 - y.0;
        let out_w = x.1 - x.0;
        let (n_c, n_z) = (c.1 - c.0, z.1 - z.0);
        if out_h == 0 || out_w == 0 || n_c == 0 || n_z == 0 {
            return Ok(());
        }
        let bps = info.sample_type.bytes();
        let plane_bytes = out_h as usize * out_w as usize * bps;
        let row_bytes = out_w as usize * bps;
        let budget = inner_parallelism();
        let band = band_rows(out_h as usize, row_bytes, n_c as usize * n_z as usize, budget);
        let mut bands = Vec::new();
        for (slab, rows) in data.chunks_exact_mut(plane_bytes.max(1)).enumerate() {
            let (ci, zi) = (slab as u32 / n_z, slab as u32 % n_z);
            for (k, part) in rows.chunks_mut(band * row_bytes.max(1)).enumerate() {
                let y0 = y.0 + (k * band) as u32;
                let y1 = y0 + (part.len() / row_bytes.max(1)) as u32;
                bands.push((z.0 + zi, c.0 + ci, (y0, y1), part));
            }
        }
        each(bands, budget, |(zz, cc, yy, part)| {
            if zero_bands {
                part.fill(0);
            }
            self.paint(zz, cc, yy, x, part)?;
            if cfg!(target_endian = "big") && bps == 2 {
                part.as_chunks_mut::<2>().0.iter_mut().for_each(|s| s.swap(0, 1));
            }
            Ok(())
        })
    }

    pub(crate) fn read(
        &self,
        t: (u32, u32),
        c: (u32, u32),
        z: (u32, u32),
        y: (u32, u32),
        x: (u32, u32),
    ) -> Result<Array> {
        let info = self.level_info();
        self.bounds(y, x)?;

        let out_h = y.1 - y.0;
        let out_w = x.1 - x.0;
        let (n_t, n_c, n_z) = (t.1 - t.0, c.1 - c.0, z.1 - z.0);
        let bps = info.sample_type.bytes();
        let len = read_len([n_t, n_c, n_z], out_w, out_h, bps)?;
        let planes = n_t as usize * n_c as usize * n_z as usize;
        let tiles = info.tiles_under(petunia_core::LevelRect::new(x.0, y.0, x.1, y.1)).saturating_mul(planes);
        let mut data = petunia_core::array::zeroed_for(len, tiles);

        match self {
            ZviLevel::Static { image, .. } => {
                // One in-memory HWC image; de-interleave the requested
                // channels into planar slabs. T and Z are absent here, so the
                // axis checks above have already pinned them to 0..1.
                let vol = image
                    .crop(x.0, y.0, out_w, out_h)?
                    .select_channels(c.0, c.1)?
                    .to_layout(ChannelStorage::Planar);
                data.copy_from_slice(vol.as_slice());
            }
            ZviLevel::Planes { .. } => {
                // [T, C, Z, Y, X] with T pinned to one entry, so plane
                // (c, z) is slab c * n_z + z, and a band of a slab's rows is
                // one run of it.
                self.paint_bands(c, z, y, x, &mut data, false)?;
            }
        }
        let _ = n_t;
        Array::from_raw(
            data,
            [t.1 - t.0, n_z, out_h, out_w, n_c],
            ChannelStorage::Planar,
            info.sample_type,
        )
    }

}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

/// A plane's coordinates, read from its own tag table.
struct PlaneEntry {
    stream: String,
    z: u32,
    c: u32,
    tile: u32,
    stage_x: Option<f64>,
    stage_y: Option<f64>,
    name: Option<String>,
    color: Option<u32>,
}

fn build(cfb: Arc<Cfb>) -> Result<Scan> {
    let global = TagTable::parse(&cfb.read_all("/Image/Tags/Contents")?)?;

    // ---- gather the planes -------------------------------------------
    let mut entries = Vec::new();
    for n in 0.. {
        let stream = format!("/Image/Item({n})/Contents");
        if !cfb.exists(&stream) {
            break;
        }
        let tag_path = format!("/Image/Item({n})/Tags/Contents");
        let t = if cfb.exists(&tag_path) {
            TagTable::parse(&cfb.read_all(&tag_path)?)?
        } else {
            TagTable::default()
        };
        entries.push(PlaneEntry {
            stream,
            z: t.u32(tags::INDEX_Z).unwrap_or(0),
            c: t.u32(tags::INDEX_C).unwrap_or(0),
            tile: t.u32(tags::INDEX_TILE).unwrap_or(0),
            stage_x: t.float(tags::STAGE_X),
            stage_y: t.float(tags::STAGE_Y),
            name: t.text(tags::CHANNEL_NAME).map(str::to_string),
            color: t.u32(tags::CHANNEL_COLOR),
        });
    }
    if entries.is_empty() {
        return Err(Error::InvalidFormat(
            "ZVI has no /Image/Item(n) planes".into(),
        ));
    }

    // A (z, c, tile) key must identify exactly one plane. If it doesn't, the
    // file carries an axis this reader doesn't model, and quietly keeping one
    // of the two planes would be the silent-data-loss version of that bug.
    let mut seen: HashMap<(u32, u32, u32), &str> = HashMap::new();
    for e in &entries {
        if let Some(prev) = seen.insert((e.z, e.c, e.tile), &e.stream) {
            return Err(Error::UnsupportedFormat(format!(
                "ZVI planes {prev} and {} share (z={}, c={}, tile={}). The file has a \
                 dimension this reader does not model (petunia-zvi exposes Z, C and \
                 mosaic tiles); refusing rather than dropping a plane.",
                e.stream, e.z, e.c, e.tile
            )));
        }
    }

    // The spacing the file states is that of neighbouring Z positions, so a
    // stack that skips some has no one spacing between its planes.
    let stack = close_gaps(&mut entries, |e| &mut e.z);
    let (n_z, n_c) = (stack.count, close_gaps(&mut entries, |e| &mut e.c).count);
    let n_tiles = tile_count(&entries)?;

    // ---- physical scaling ---------------------------------------------
    // Every value is gated on its own unit tag: the mosaic ships a Z spacing
    // of 1.0 with unit 0, which is "unset", and reporting it would be exactly
    // the fabricated mpp the read contracts forbid.
    let micron = |value: i32, unit: i32| -> Option<f64> {
        let v = global.float(value)?;
        (global.int(unit) == Some(UNIT_MICRON) && v.is_finite() && v > 0.0).then_some(v)
    };
    let mpp_x = micron(tags::MPP_X, tags::UNIT_X);
    let mpp_y = micron(tags::MPP_Y, tags::UNIT_Y);
    let mpp_z = micron(tags::SPACING_Z, tags::UNIT_Z).filter(|_| !stack.gaps);

    // ---- placement ------------------------------------------------------
    let mut headers = Vec::with_capacity(entries.len());
    for e in &entries {
        let plan = cfb.plan(&e.stream)?;
        // The header sits at the end of a variable-length preamble; 4 KiB is
        // far more than any observed preamble (the corpus uses 0x128 bytes)
        // and is bounded by the stream itself for tiny planes.
        let head_len = plan.size.min(4096) as usize;
        let mut head = vec![0u8; head_len];
        cfb.read_plan(&plan, 0, &mut head)?;
        let header = PlaneHeader::parse(&head, plan.size)?;
        headers.push((plan, header));
    }
    let format = headers[0].1.format;
    if let Some((_, h)) = headers.iter().find(|(_, h)| h.format != format) {
        return Err(Error::UnsupportedFormat(format!(
            "ZVI mixes pixel formats ({:?} and {:?}) across planes",
            format, h.format
        )));
    }

    // Tiles are placed by stage position. With one tile there is nothing to
    // place, so the offsets are zero and no mpp is needed - which matters,
    // because a plain ZVI with no scaling tags must still open.
    let mosaic = n_tiles > 1;
    let (origin_x, origin_y) = if mosaic {
        let min_of = |f: fn(&PlaneEntry) -> Option<f64>| {
            entries.iter().filter_map(f).fold(f64::INFINITY, f64::min)
        };
        (min_of(|e| e.stage_x), min_of(|e| e.stage_y))
    } else {
        (0.0, 0.0)
    };
    if mosaic && !(origin_x.is_finite() && origin_y.is_finite() && mpp_x.is_some() && mpp_y.is_some())
    {
        return Err(Error::InvalidFormat(format!(
            "ZVI mosaic has {n_tiles} tiles but no stage positions and/or no \
             microns-per-pixel to place them with"
        )));
    }

    let mut placements = Vec::with_capacity(entries.len());
    let mut order: Vec<usize> = (0..entries.len()).collect();
    // Ascending tile index is the paint order: later tiles win the overlap.
    order.sort_by_key(|&i| entries[i].tile);
    for i in order {
        let e = &entries[i];
        let (plan, header) = headers[i].clone_pair();
        let (px, py) = if mosaic {
            let sx = e.stage_x.unwrap_or(origin_x);
            let sy = e.stage_y.unwrap_or(origin_y);
            (
                stage_to_pixel(sx - origin_x, mpp_x.unwrap()),
                stage_to_pixel(sy - origin_y, mpp_y.unwrap()),
            )
        } else {
            (0, 0)
        };
        placements.push(Placement { plan, header, z: e.z, c: e.c, px, py });
    }

    // ---- level geometry ---------------------------------------------
    // The declared size is authoritative. On the corpus mosaic it agrees with
    // the placements to the pixel; painting clips to it either way, so a file
    // that disagreed would be cropped rather than scribbled outside its buffer.
    let width = match global.u32(tags::WIDTH).filter(|&w| w > 0) {
        Some(w) => w,
        None => far_edge(placements.iter().map(|p| (p.px, p.header.width)))?,
    };
    let height = match global.u32(tags::HEIGHT).filter(|&h| h > 0) {
        Some(h) => h,
        None => far_edge(placements.iter().map(|p| (p.py, p.header.height)))?,
    };

    let total_c = n_c
        .checked_mul(format.channels())
        .ok_or_else(|| Error::InvalidFormat(format!("ZVI: {n_c} channels of {} samples", format.channels())))?;
    let (channel_storage, photometric) = if total_c == 1 {
        (ChannelStorage::Planar, Photometric::Grayscale)
    } else if n_c == 1 {
        (ChannelStorage::Interleaved, Photometric::from_samples(total_c))
    } else {
        // One stream per channel: a single-channel read decodes only that
        // channel's bytes, which is what `Planar` promises.
        (ChannelStorage::Planar, Photometric::Multichannel)
    };
    let axes = Axes {
        z: AxisExtent::of(n_z),
        c: AxisExtent::of(total_c),
        // Deliberately absent - see the module docs.
        t: AxisExtent::ABSENT,
        dimension_order: DimensionOrder::default(),
    };
    let tile_w = placements[0].header.width.min(width);
    let tile_h = placements[0].header.height.min(height);
    let info = LevelInfo {
        width,
        height,
        tile_width: tile_w,
        tile_height: tile_h,
        downsample: 1.0,
        sample_type: format.sample_type(),
        channel_storage,
        photometric,
        axes,
    };
    let desc = ImageDesc {
        role: ImageRole::Pyramid,
        name: None,
        base_dimensions: (width, height),
        level_count: 1,
        sample_type: format.sample_type(),
        channel_storage,
        photometric,
        axes,
    };

    // ---- channel metadata -----------------------------------------------
    let mut channels = vec![
        ChannelDesc { label: None, color: None, window: None, active: true };
        total_c as usize
    ];
    if format.channels() == 1 {
        for e in &entries {
            if let Some(ch) = channels.get_mut(e.c as usize) {
                if ch.label.is_none() {
                    ch.label = e.name.clone();
                }
                if ch.color.is_none() {
                    ch.color = e.color.map(colorref_to_rgb);
                }
            }
        }
    }

    let mut series = vec![Series {
        desc: desc.clone(),
        levels: vec![std::sync::Arc::new(ZviLevel::Planes { cfb: Arc::clone(&cfb), info, placements })],
        channels: channels.clone(),
    }];
    let mut image_descs = vec![desc];

    // ---- the saved thumbnail, when there is one -------------------------
    if cfb.exists("/Thumbnail")
        && let Ok(bytes) = cfb.read_all("/Thumbnail")
        && let Ok(image) = thumbnail::decode(&bytes)
    {
        let taxes = Axes {
            c: AxisExtent::full(image.channels()),
            ..Default::default()
        };
        let tdesc = ImageDesc {
            role: ImageRole::Thumbnail,
            name: Some("thumbnail".into()),
            base_dimensions: (image.width(), image.height()),
            level_count: 1,
            sample_type: SampleType::U8,
            channel_storage: ChannelStorage::Interleaved,
            photometric: Photometric::Rgb,
            axes: taxes,
        };
        let tinfo = LevelInfo {
            width: image.width(),
            height: image.height(),
            tile_width: image.width(),
            tile_height: image.height(),
            downsample: 1.0,
            sample_type: SampleType::U8,
            channel_storage: ChannelStorage::Interleaved,
            photometric: Photometric::Rgb,
            axes: taxes,
        };
        image_descs.push(tdesc.clone());
        series.push(Series {
            desc: tdesc,
            levels: vec![std::sync::Arc::new(ZviLevel::Static { info: tinfo, image })],
            channels: Vec::new(),
        });
    }

    let properties = build_properties(&global, &entries, format, n_tiles, mpp_x, mpp_y, mpp_z, n_z);
    Ok(Scan { series, properties })
}

/// The positions the planes of a file hold on one axis.
struct Held {
    count: u32,
    /// Whether some position between the first and the last holds no plane.
    gaps: bool,
}

/// Number the positions `at` finds in `entries` from zero, in their order, and
/// return how many there are.
///
/// A file whose positions skip some then has the focal planes and channels it
/// holds and none that is empty. An axis is also no longer than the planes of
/// the file, whatever position a plane states, since every channel is described
/// when the file opens and every plane takes its share of a read.
fn close_gaps(entries: &mut [PlaneEntry], at: fn(&mut PlaneEntry) -> &mut u32) -> Held {
    let mut held: Vec<u32> = entries.iter_mut().map(|e| *at(e)).collect();
    held.sort_unstable();
    held.dedup();
    let gaps = held.windows(2).any(|w| w[1] - w[0] > 1);
    let place: HashMap<u32, u32> = held.into_iter().zip(0u32..).collect();
    for e in entries {
        let e = at(e);
        *e = place[e];
    }
    Held { count: place.len() as u32, gaps }
}

/// The length of the tile axis, one more than the largest index a plane states.
///
/// # Errors
///
/// [`Error::InvalidFormat`] for an index with none after it.
fn tile_count(entries: &[PlaneEntry]) -> Result<u32> {
    let last = entries.iter().map(|e| e.tile).max().unwrap_or(0);
    last.checked_add(1).ok_or_else(|| Error::InvalidFormat(format!("ZVI: a plane is at tile {last}, past any mosaic")))
}

/// The far edge of the planes that start at `at` and are `size` long, each
/// given as `(at, size)`: the size of an image that states none.
fn far_edge(planes: impl Iterator<Item = (u32, u32)>) -> Result<u32> {
    let mut far = None;
    for (at, size) in planes {
        let edge = at.checked_add(size).ok_or_else(|| {
            Error::InvalidFormat(format!("ZVI: a plane of {size} pixels is placed at {at}, past any image"))
        })?;
        far = far.max(Some(edge));
    }
    Ok(far.unwrap_or(1))
}

/// `Plan` is cheap to clone (a `Vec<u32>` of sector numbers) and `PlaneHeader`
/// is `Copy`; this only exists to keep the move out of the loop readable.
trait ClonePair {
    fn clone_pair(&self) -> (Plan, PlaneHeader);
}
impl ClonePair for (Plan, PlaneHeader) {
    fn clone_pair(&self) -> (Plan, PlaneHeader) {
        (self.0.clone(), self.1)
    }
}

/// Stage offset in microns to a level pixel column/row.
///
/// Stage positions carry sub-pixel jitter, with the corpus mosaic's columns
/// landing on x.62 offsets, so this rounds rather than truncates. Truncating
/// would bias every tile up and left by up to a pixel and open a one-pixel seam
/// wherever the jitter crossed an integer.
fn stage_to_pixel(offset_microns: f64, mpp: f64) -> u32 {
    let px = (offset_microns / mpp).round();
    if px.is_finite() && px > 0.0 { px as u32 } else { 0 }
}

/// Windows `COLORREF` (`0x00BBGGRR`) to `[R, G, B]`.
fn colorref_to_rgb(v: u32) -> [u8; 3] {
    [(v & 0xFF) as u8, ((v >> 8) & 0xFF) as u8, ((v >> 16) & 0xFF) as u8]
}

#[allow(clippy::too_many_arguments)]
fn build_properties(
    global: &TagTable,
    entries: &[PlaneEntry],
    format: PixelFormat,
    n_tiles: u32,
    mpp_x: Option<f64>,
    mpp_y: Option<f64>,
    mpp_z: Option<f64>,
    n_z: u32,
) -> Metadata {
    let mut p = Metadata::new();
    p.insert(metadata::VENDOR, "zeiss-zvi");
    if let Some(v) = mpp_x {
        p.insert(metadata::MPP_X, v.to_string());
    }
    if let Some(v) = mpp_y {
        p.insert(metadata::MPP_Y, v.to_string());
    }
    // A focus step is not a Z pitch unless there is more than one Z. Every
    // corpus file states a spacing; only the stacks have planes for it to be
    // the spacing *of*, and the single-plane files would otherwise advertise a
    // Z resolution for an axis they don't have.
    if let Some(v) = mpp_z
        && n_z > 1
    {
        p.insert(metadata::MPP_Z, v.to_string());
    }
    if let Some(name) = global.text(tags::FILE_NAME) {
        p.insert("zvi.file_name", name);
    }
    p.insert("zvi.pixel_format", format.code().to_string());
    p.insert("zvi.plane_count", entries.len().to_string());
    p.insert("zvi.tile_count", n_tiles.to_string());
    // Channel names in channel order, one key each, matching how the CZI
    // reader surfaces its own.
    let mut named: Vec<(u32, &str)> = entries
        .iter()
        .filter_map(|e| e.name.as_deref().map(|n| (e.c, n)))
        .collect();
    named.sort_by_key(|&(c, _)| c);
    named.dedup_by_key(|&mut (c, _)| c);
    for (c, name) in named {
        p.insert(format!("zvi.channel_{c}"), name);
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane(z: u32, c: u32, tile: u32) -> PlaneEntry {
        PlaneEntry { stream: String::new(), z, c, tile, stage_x: None, stage_y: None, name: None, color: None }
    }

    /// A file is as many channels as its planes hold, and each channel is
    /// described and takes its share of a read. So the channels are numbered
    /// from zero in the order of their positions. A file whose positions skip
    /// some opens with the channels it has, and one tag cannot set aside
    /// gigabytes for the channels of a small file.
    #[test]
    fn channels_are_numbered_without_gaps() {
        let lengths = |mut planes: Vec<PlaneEntry>| {
            let z = close_gaps(&mut planes, |e| &mut e.z).count;
            let c = close_gaps(&mut planes, |e| &mut e.c).count;
            ((z, c, tile_count(&planes).unwrap()), planes.iter().map(|e| e.c).collect::<Vec<_>>())
        };
        let dense: Vec<PlaneEntry> = (0..6).map(|i| plane(i / 3, i % 3, 0)).collect();
        assert_eq!(lengths(dense), ((2, 3, 1), vec![0, 1, 2, 0, 1, 2]));
        let mosaic: Vec<PlaneEntry> = (0..6).map(|i| plane(0, i % 2, i / 2)).collect();
        assert_eq!(lengths(mosaic), ((1, 2, 3), vec![0, 1, 0, 1, 0, 1]));
        for c in [3, 5, 1_000_000_000, u32::MAX] {
            let gap = vec![plane(0, c, 0), plane(0, 0, 0), plane(0, 1, 0), plane(1, c, 0)];
            assert_eq!(lengths(gap), ((2, 3, 1), vec![2, 0, 1, 2]), "channel {c}");
        }
        assert_eq!(lengths(vec![plane(0, 7, 0)]), ((1, 1, 1), vec![0]));
    }

    /// The bytes of `streams`, each at its path, in a compound file of 512-byte
    /// sectors.
    fn compound(streams: &[(String, Vec<u8>)]) -> Vec<u8> {
        const SECTOR: usize = 512;
        const NONE: u32 = u32::MAX;
        const END: u32 = 0xFFFF_FFFE;
        // The directory holds the root, every storage on a path, and the
        // streams. An entry names its first child and its next sibling.
        let mut nodes: Vec<(&str, Option<&[u8]>)> = vec![("", None)];
        for (path, data) in streams {
            for (at, _) in path.match_indices('/').skip(1) {
                if !nodes.iter().any(|n| n.0 == &path[..at]) {
                    nodes.push((&path[..at], None));
                }
            }
            nodes.push((path, Some(data)));
        }
        let parent = |i: usize| nodes[i].0.rsplit_once('/').map(|p| p.0);
        let after = |from: usize, of: Option<&str>| (from..nodes.len()).find(|&i| parent(i) == of).map_or(NONE, |i| i as u32);

        let dir_sectors = (nodes.len() * 128).div_ceil(SECTOR);
        let data_sectors: usize = streams.iter().map(|s| s.1.len().div_ceil(SECTOR)).sum();
        let fat_sectors = (1..).find(|f| f * SECTOR / 4 >= f + dir_sectors + data_sectors).unwrap();
        let mut fat = vec![0xFFFF_FFFD_u32; fat_sectors];
        // Adds a chain of `n` sectors to the FAT and returns its first.
        let mut chain = |n: usize| {
            let first = fat.len() as u32;
            fat.extend((1..=n as u32).map(|k| if k == n as u32 { END } else { first + k }));
            if n == 0 { END } else { first }
        };
        let dir_at = chain(dir_sectors);
        let (mut dir, mut body) = (Vec::new(), Vec::new());
        for (i, (path, data)) in nodes.iter().enumerate() {
            let mut e = [0u8; 128];
            let name: Vec<u8> = path.rsplit('/').next().unwrap().encode_utf16().chain([0]).flat_map(u16::to_le_bytes).collect();
            e[..name.len()].copy_from_slice(&name);
            e[64..66].copy_from_slice(&(name.len() as u16).to_le_bytes());
            e[66] = if i == 0 { 5 } else if data.is_some() { 2 } else { 1 };
            let bytes = data.unwrap_or_default();
            let next = if i == 0 { NONE } else { after(i + 1, parent(i)) };
            for (at, v) in [(68, NONE), (72, next), (76, after(1, Some(path))), (116, chain(bytes.len().div_ceil(SECTOR))), (120, bytes.len() as u32)] {
                e[at..at + 4].copy_from_slice(&v.to_le_bytes());
            }
            dir.extend(e);
            body.extend_from_slice(bytes);
            body.resize(body.len().next_multiple_of(SECTOR), 0);
        }
        dir.resize(dir_sectors * SECTOR, 0);
        fat.resize(fat_sectors * SECTOR / 4, NONE);

        let mut out = vec![0u8; SECTOR];
        out[..8].copy_from_slice(&crate::cfb::MAGIC);
        out[30] = 9;
        out[32] = 6;
        let header = [(44, fat_sectors as u32), (48, dir_at), (60, END), (68, END)];
        let listed = (0..109).map(|i| (76 + 4 * i, if i < fat_sectors { i as u32 } else { NONE }));
        for (at, v) in header.into_iter().chain(listed) {
            out[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        out.extend(fat.iter().flat_map(|v| v.to_le_bytes()));
        out.extend(dir);
        out.extend(body);
        out
    }

    /// A tag table of whole numbers and lengths in microns.
    fn table(ints: &[(i32, i32)], floats: &[(i32, f64)]) -> Vec<u8> {
        let int = |v: i32| [&[3, 0], &v.to_le_bytes()[..]].concat();
        let mut out = [int(0x2000_1000), int((ints.len() + floats.len()) as i32)].concat();
        for &(id, v) in ints {
            out.extend([int(v), int(id), int(0)].concat());
        }
        for &(id, v) in floats {
            out.extend([&[5, 0], &v.to_le_bytes()[..]].concat());
            out.extend([int(id), int(0)].concat());
        }
        out
    }

    /// A ZVI of 4 by 3 pixel planes a quarter of a micron apart, one for each
    /// `(z, c)` of `planes`, where every sample of plane `i` is `256 * i + 7`.
    fn made(planes: &[(i32, i32)]) -> petunia_core::Scan {
        let global = table(&[(tags::WIDTH, 4), (tags::HEIGHT, 3), (tags::UNIT_Z, 76)], &[(tags::SPACING_Z, 0.25)]);
        let mut streams = vec![("/Image/Tags/Contents".to_string(), global)];
        for (i, &(z, c)) in planes.iter().enumerate() {
            let mut plane: Vec<u8> = [0x1000_2000, 4, 3, 1, 2, 4, 16].iter().flat_map(|v: &i32| v.to_le_bytes()).collect();
            plane.extend([7, i as u8].repeat(12));
            streams.push((format!("/Image/Item({i})/Contents"), plane));
            streams.push((format!("/Image/Item({i})/Tags/Contents"), table(&[(tags::INDEX_Z, z), (tags::INDEX_C, c)], &[])));
        }
        Scan::from_source(Arc::new(petunia_core::MemSource::new(compound(&streams)))).unwrap().to_scan()
    }

    /// The first sample of plane `(z, c)`, once every sample is known to be it.
    fn sample(slide: &petunia_core::Scan, z: u32, c: u32) -> u16 {
        let sel = petunia_core::Selection { plane: petunia_core::Plane { t: 0, z }, c: (c, c + 1) };
        let level = slide.default_image().unwrap().backend(0).unwrap();
        let read = level.decode(petunia_core::LevelRect::new(0, 0, 4, 3), sel, ChannelStorage::Planar).unwrap();
        let samples: Vec<u16> = read.as_slice().as_chunks::<2>().0.iter().map(|&s| u16::from_ne_bytes(s)).collect();
        assert_eq!(samples, [samples[0]; 12]);
        samples[0]
    }

    /// A stack has the focal planes its file holds, in the order of the
    /// positions the file gives them. A position without a plane is no empty
    /// focal plane, and one tag cannot make a stack of three planes a billion
    /// long. The spacing the file states is that of neighbouring positions, so
    /// it is left out where planes that are now neighbours are further apart.
    #[test]
    fn focal_planes_are_numbered_without_gaps() {
        for (at, spacing) in [
            ([0, 1, 2], Some(0.25)),
            ([7, 8, 9], Some(0.25)),
            ([0, 2, 5], None),
            ([0, 2, 4], None),
            ([0, 1, i32::MAX], None),
        ] {
            // Two channels, and the file lists the planes from the last to the first.
            let planes: Vec<(i32, i32)> = at.iter().rev().flat_map(|&z| [(z, 0), (z, 1)]).collect();
            let slide = made(&planes);
            let image = slide.default_image().unwrap();
            assert_eq!((image.axes().z.size, image.axes().c.size), (3, 2), "{at:?}");
            assert_eq!(image.default_plane().z, 1, "{at:?}");
            assert_eq!(slide.metadata().mpp_z(), spacing, "{at:?}");
            for z in 0..3 {
                for c in 0..2 {
                    assert_eq!(sample(&slide, z, c), (256 * ((2 - z) * 2 + c) + 7) as u16, "{at:?}: z {z}, channel {c}");
                }
            }
        }
        // A focal plane that one channel lacks reads as zeros in that channel.
        let slide = made(&[(0, 0), (0, 1), (4, 1), (6, 0), (6, 1)]);
        let read = |c| (0..3).map(|z| sample(&slide, z, c)).collect::<Vec<_>>();
        assert_eq!((read(0), read(1)), (vec![7, 0, 775], vec![263, 519, 1031]));
        // One focal plane is no stack, wherever the file puts it.
        let slide = made(&[(3, 0), (3, 1)]);
        assert!(slide.default_image().unwrap().axes().z.is_absent());
        assert_eq!((slide.metadata().mpp_z(), sample(&slide, 0, 1)), (None, 263));
    }

    /// A tile index one short of what an index holds has no mosaic to be in.
    #[test]
    fn a_tile_past_any_mosaic_is_refused() {
        assert!(tile_count(&[plane(0, 0, u32::MAX)]).is_err());
        assert_eq!(tile_count(&[plane(0, 0, u32::MAX - 1)]).unwrap(), u32::MAX);
    }

    /// An image that states no size is as large as its planes reach, and a
    /// plane placed where its far edge has no position is an error.
    #[test]
    fn a_plane_placed_past_any_image_is_refused() {
        assert_eq!(far_edge([(0, 100), (90, 100), (40, 20)].into_iter()).unwrap(), 190);
        assert_eq!(far_edge([(u32::MAX - 100, 100)].into_iter()).unwrap(), u32::MAX);
        assert_eq!(far_edge(std::iter::empty()).unwrap(), 1);
        assert!(far_edge([(0, 100), (u32::MAX, 100)].into_iter()).is_err());
    }

    /// A read is as many bytes as its samples, and one of more bytes than a
    /// buffer holds is an error. A product cut to the bits of a count would be
    /// a short buffer that the rows then run past.
    #[test]
    fn a_read_larger_than_a_buffer_is_an_error() {
        for (planes, w, h, bytes) in [([1, 3, 15], 1388, 1040, 2), ([1, 1, 1], 1 << 16, 1 << 15, 2), ([1, 2, 1], 1 << 16, 1 << 16, 2)] {
            let samples: u64 = planes.iter().chain([&w, &h]).map(|&n| u64::from(n)).product();
            let len = usize::try_from(samples * bytes as u64).ok().filter(|&n| isize::try_from(n).is_ok());
            assert_eq!(read_len(planes, w, h, bytes).ok(), len, "{planes:?} planes of {w} x {h}");
        }
        assert_eq!(read_len([1, 2, 0], 5, 5, 2).unwrap(), 0);
        // 2^64 bytes, and one more channel than 2^63.
        assert!(read_len([1, 2, 1], 1 << 31, 1 << 31, 2).is_err());
        assert!(read_len([1, 1, 1], u32::MAX, u32::MAX, 2).is_err());
    }

    /// Bands cover the rows, fill the budget where the rows allow, and hold
    /// at least [`BAND_BYTES`] unless the rows hold less.
    #[test]
    fn bands_fill_the_budget_but_stay_large() {
        // 4096 rows of 8 KiB in one plane on 8 threads: 8 bands of 512.
        assert_eq!(band_rows(4096, 8192, 1, 8), 512);
        // 8 planes on 8 threads: one band a plane.
        assert_eq!(band_rows(4096, 8192, 8, 8), 4096);
        // A band of 1 MiB is 128 rows of 8 KiB, so 512 rows make 4 bands.
        assert_eq!(band_rows(512, 8192, 1, 8), 128);
        // Rows holding less than a band are one band.
        assert_eq!(band_rows(100, 1024, 1, 8), 100);
        assert_eq!(band_rows(0, 1024, 1, 8), 1);
        // One thread reads one band a plane.
        assert_eq!(band_rows(4096, 8192, 3, 1), 4096);
    }

    /// Verified against the corpus, where Hoechst is stored as 16711680 and
    /// must come out blue, and Cy3 as 255 and must come out red.
    ///
    /// Reading the COLORREF in the other byte order swaps exactly those two.
    #[test]
    fn colorref_decodes_bgr_order() {
        assert_eq!(colorref_to_rgb(16_711_680), [0, 0, 255]); // Hoechst -> blue
        assert_eq!(colorref_to_rgb(255), [255, 0, 0]); // Cy3 -> red
        assert_eq!(colorref_to_rgb(65_280), [0, 255, 0]); // FITC -> green
    }

    #[test]
    fn stage_offsets_round_to_the_nearest_pixel() {
        // 0.2 um at 0.3225 um/px is 0.62 px -> 1, not 0.
        assert_eq!(stage_to_pixel(0.2, 0.3225), 1);
        assert_eq!(stage_to_pixel(0.0, 0.3225), 0);
        // 402.8 um at 0.3225 -> 1249.0
        assert_eq!(stage_to_pixel(402.8, 0.3225), 1249);
        // Negative or non-finite offsets clamp rather than wrapping to a huge
        // u32, which would place a tile off the end of the level.
        assert_eq!(stage_to_pixel(-5.0, 0.3225), 0);
        assert_eq!(stage_to_pixel(f64::NAN, 0.3225), 0);
    }

    #[test]
    fn absent_axes_collapse_to_one() {
        assert!(AxisExtent::of(1).is_absent());
        assert!(AxisExtent::of(0).is_absent());
        assert_eq!(AxisExtent::of(13).size, 13);
    }
}
