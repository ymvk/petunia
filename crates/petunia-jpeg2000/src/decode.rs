// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! End-to-end decode pipeline.
//!
//! [`decode_any`] is the public entry point, and it dispatches between JP2
//! container and raw codestream, then drives the full Part 1 pipeline
//! tile-by-tile.
//!
//! 1. Resolve effective marker state per tile (main-header values
//!    overridden by any per-tile-part COD / COC / QCD / QCC / RGN /
//!    POC / PPT segments).
//! 2. Build per-component geometry: tile-component box, per-resolution
//!    subband boxes, precinct grid (honouring COC precinct exponents
//!    and per-component NL overrides), and per-precinct-per-band
//!    tag trees plus code-block sub-grids.
//! 3. Walk packets in the effective progression order. LRCP / RLCP
//!    use nested loops; RPCL / PCRL / CPRL use a sort-based spatial
//!    walker keyed on absolute reference-grid offset, with the first
//!    precinct per axis clipped to the tile origin, per the tile-start
//!    special case of Annex B.12.1.
//! 4. For each packet: parse header (from PPM / PPT when present,
//!    else inline), peel per-block byte segments off the body, and
//!    append to each code-block's byte stream.
//! 5. Run EBCOT Tier-1 per block to recover sign-magnitude
//!    coefficients, dequantize + apply RGN MAXSHIFT, invert the DWT
//!    (5-3 or 9-7 per component), apply the inverse MCT (RCT / ICT)
//!    if signalled, then DC level-shift and clamp to the declared
//!    bit-depth.
//!
//! Output is an [`Image`] with one [`ImageComponent`] per channel.
//! Components stay at their native subsampled grid; upsampling is the
//! caller's responsibility (the histology wrappers in `petunia-svs` and
//! `petunia-ome-tiff` nearest-neighbour upsample to full-tile size).
//!
//! Unsupported features surface as [`DecodeError::Unsupported`] with a
//! message identifying which feature tripped the guard.

x86_v3_items! {
use crate::bit_reader::BitReader;
use crate::codestream::{self, CocOverride, CodSegment, CodestreamHeader, PocEntry, QcdSegment, QuantStyle};
use crate::color;
use crate::dwt;
use crate::ebcot::{self, Subband};
use crate::error::{DecodeError, Result};
use crate::geometry::{self, ComponentTileBox, Orientation, ResolutionBox};
use crate::packet::{self, CodeblockLayerState};
use crate::precinct;
use crate::quant::StepParams;
use crate::tag_tree::TagTree;
use crate::tilepart;

pub use crate::image::{Image, ImageComponent, TileU16, TileU8, with_threads};
use crate::image::t1_threads;

/// The most samples of one component [`decode`] holds: 2^28, a 16384 x 16384
/// image, where a slide's tile is at most a few thousand pixels a side. All
/// components together may hold four times as many.
pub const MAX_IMAGE_SAMPLES: u64 = 1 << 28;

/// Decode a full codestream byte slice (starts with `SOC`).
pub fn decode(codestream_bytes: &[u8]) -> Result<Image> {
    Ok(decode_with(codestream_bytes, false, false, false, None)?.0)
}

/// What [`decode_with`] left for the caller to do to the samples, in this
/// order: each component's last 5-3 level, when `last` holds them (then no
/// component has samples yet), the inverse RCT over components 0-2, then each
/// component's DC level shift and clamp (ISO/IEC 15444-1 G.1.2), as [`Level`]
/// gives them.
#[derive(Default)]
struct Deferred<'b> {
    rct: bool,
    level: bool,
    last: Vec<dwt::LevelRows53<'b>>,
    /// Each component's samples before rounding, when [`decode_with`] left
    /// the rounding too: a single tile of irreversible components, each the
    /// whole of its component (then no component has samples yet).
    planes: Vec<Vec<f32>>,
    /// A sink was given and the decode stopped without handing it every
    /// tile: the codestream is not one it takes, or a tile could not leave
    /// its last levels.
    refused: bool,
}

/// One tile of a codestream of several, as [`decode_with`] hands it to a
/// sink: its place on the image grid, and its components' last 5-3 levels
/// with whether the inverse RCT follows them. A tile the codestream holds no
/// data for comes with no levels.
struct Placed<'b> {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    rct: bool,
    last: Vec<dwt::LevelRows53<'b>>,
}

/// Where [`decode_with`] sends the tiles of a codestream of several, with
/// the image's components (sized, without samples). It answers whether it
/// took the tile.
type Sink<'s, 'b> = &'s mut dyn FnMut(&[ImageComponent], Placed<'b>) -> Result<bool>;

/// [`decode`], which with `defer` leaves the inverse RCT and the DC level shift
/// and clamp of a single-tile codestream to the caller, who can fold them into
/// its own pass over the samples, and with `planes` too the rounding of a single
/// tile of irreversible components ([`Deferred::planes`]). Returns what it left.
///
/// With a `sink`, a codestream of several tiles, of one or three components
/// on the image grid, hands the sink each tile's last levels as the tile is
/// decoded, and no component is ever held whole: the image comes back without
/// samples. A codestream it doesn't take, or a tile it can't hand on, stops
/// the decode with `refused` set.
fn decode_with<'b>(
    codestream_bytes: &'b [u8],
    defer: bool,
    lazy: bool,
    planes: bool,
    mut sink: Option<Sink<'_, 'b>>,
) -> Result<(Image, Deferred<'b>)> {
    let header = codestream::parse_main_header(codestream_bytes)?;
    // A sink takes a codestream of several tiles, of one or three components
    // on the image grid, coded with the 5-3 wavelet and at least one level, as
    // its main header says; anything else is refused before any tile is read.
    if sink.is_some() && !sink_takes(&header) {
        let none = Image { width: 0, height: 0, components: Vec::new(), mct_applied: false };
        return Ok((none, Deferred { refused: true, ..Deferred::default() }));
    }
    let tileparts = tilepart::walk_tile_parts(codestream_bytes, &header)?;
    check_supported(&header)?;

    let cod = header
        .cod
        .as_ref()
        .ok_or_else(|| DecodeError::Unsupported("missing COD segment".into()))?;
    let qcd = header
        .qcd
        .as_ref()
        .ok_or_else(|| DecodeError::Unsupported("missing QCD segment".into()))?;

    let siz = &header.siz;
    let w = siz.width();
    let h = siz.height();
    let ncomp = siz.components.len();
    // The size is the file's own word, and the decode holds every sample of
    // the image at once. One past [`MAX_IMAGE_SAMPLES`] is refused before a
    // buffer is made for it: a damaged header would otherwise ask for
    // gigabytes.
    let plane = u64::from(w) * u64::from(h);
    if plane > MAX_IMAGE_SAMPLES || plane.saturating_mul(ncomp as u64) > 4 * MAX_IMAGE_SAMPLES {
        return Err(DecodeError::Unsupported(format!(
            "an image of {w} x {h} in {ncomp} components: more than the {MAX_IMAGE_SAMPLES} samples a \
             component, or four times that in all, this decoder holds at once"
        )));
    }

    // Track whether the inverse colour transform (RCT for
    // reversible / ICT for irreversible) was applied. This is
    // determined by the main-header COD `mct` bit (per Annex A
    // every tile must agree on the transform when MCT is in
    // effect). Receivers like petunia-dicom that know the
    // codestream is supposed to be RGB but find the codec didn't
    // transform (mct = 0) apply the inverse transform externally
    // -- see the YBR_ICT path in petunia-dicom's codec dispatch.
    let mct_applied = cod.mct == 1 && ncomp >= 3;

    // Size the component output grids. Their sample buffers start empty, and
    // the first tile written into a component allocates it, or hands over its
    // own buffer when the tile covers the whole component.
    // Per Annex A.5.1: component c has dims
    //   cw = ceil(xsiz / xrsiz) - ceil(xosiz / xrsiz)
    //   ch = ceil(ysiz / yrsiz) - ceil(yosiz / yrsiz)
    // We must use xsiz/xosiz separately rather than their difference,
    // otherwise files with non-zero xosiz round off by one.
    let mut comps: Vec<ImageComponent> = siz
        .components
        .iter()
        .map(|c| {
            let xr = c.xrsiz as u32;
            let yr = c.yrsiz as u32;
            let cw = siz.xsiz.div_ceil(xr) - siz.xosiz.div_ceil(xr);
            let ch = siz.ysiz.div_ceil(yr) - siz.yosiz.div_ceil(yr);
            ImageComponent {
                bit_depth: c.bit_depth(),
                is_signed: c.is_signed(),
                samples: Vec::new(),
                width: cw,
                height: ch,
            }
        })
        .collect();

    // Group tile-parts by tile index. Single-tile-part tiles (the common case)
    // borrow their body directly from `codestream_bytes` with zero copy;
    // multi-tile-part tiles concatenate their bodies into an owned buffer.
    let mut tile_bodies: std::collections::BTreeMap<u16, std::borrow::Cow<'_, [u8]>> =
        std::collections::BTreeMap::new();
    // Scan every tile-part header for override markers (COD / COC /
    // QCD / QCC / RGN / POC). Per Annex A.4.3, an override marker in
    // one tile-part of a tile applies to all later tile-parts of the
    // same tile until superseded. We collect them per tile index by
    // walking tile-parts in input order (tile-part 0 first).
    let mut tile_overrides: std::collections::BTreeMap<u16, TileOverrides> =
        std::collections::BTreeMap::new();
    for tp in &tileparts {
        let slice = &codestream_bytes[tp.body_offset..tp.body_end];
        match tile_bodies.entry(tp.tile_index) {
            std::collections::btree_map::Entry::Vacant(e) => {
                e.insert(std::borrow::Cow::Borrowed(slice));
            }
            std::collections::btree_map::Entry::Occupied(mut e) => {
                e.get_mut().to_mut().extend_from_slice(slice);
            }
        }
        // Tile-part header starts at sot_offset + 12 (SOT marker +
        // Lsot + Isot + Psot + TPsot + TNsot = 2 + 2 + 2 + 4 + 1 + 1).
        // The SOD marker lives at body_offset - 2.
        let hdr_start = tp.sot_offset + 12;
        let hdr_end = tp.body_offset.saturating_sub(2);
        if hdr_end > hdr_start {
            let ov = tile_overrides.entry(tp.tile_index).or_default();
            scan_tilepart_overrides(&codestream_bytes[hdr_start..hdr_end], ncomp, ov)?;
        }
    }
    // Scratch vec for the PCRL/RPCL/CPRL spatial walker. Reused across
    // every tile so only the first tile pays the allocation. Entry
    // count scales with ncomp * num_res * precincts-per-resolution.
    let mut walker_scratch: Vec<PackProgEntry> = Vec::new();
    // Only a codestream of one tile, which the tile's samples are the whole
    // of, and whose depths a shift of `bit_depth - 1` serves, hands its last
    // steps on.
    let tiles = num_tiles_x(siz) as u64 * siz_tiles_y(siz) as u64;
    let depths = comps.iter().all(|c| (1..=31).contains(&c.bit_depth));
    let defer = defer && tiles == 1 && depths;
    let mut deferred = Deferred { rct: false, level: defer, last: Vec::new(), planes: Vec::new(), refused: false };
    // Report image dims as the first component's dims, regardless of
    // subsampling: callers expect the reference grid of component 0.
    let image = |components: Vec<ImageComponent>| Image {
        width: components.first().map(|c| c.width).unwrap_or(w),
        height: components.first().map(|c| c.height).unwrap_or(h),
        components,
        mct_applied,
    };
    // A sink is handed the tiles with data, in order, then those without.
    let held: Vec<u64> = if sink.is_some() { tile_bodies.keys().map(|&t| u64::from(t)).collect() } else { Vec::new() };
    for (tile_index, body) in tile_bodies {
        let tx = (tile_index as u32) % num_tiles_x(siz);
        let ty = (tile_index as u32) / num_tiles_x(siz);
        if ty >= (siz.ysiz - siz.ytosiz).div_ceil(siz.ytsiz) {
            return Err(DecodeError::OutOfRange(format!("tile index {tile_index} is past the image's tiles")));
        }
        let ov = tile_overrides.get(&tile_index);
        // PPT (per tile-part) takes precedence over PPM (main header)
        // per Annex A.7.5 - they must not both apply to the same
        // tile, but if both are parsed we pick the tile-part one.
        let ppt_assembled: Option<Vec<u8>> = ov.and_then(|o| o.assemble_ppt());
        let ppm_hdr: Option<&[u8]> = if let Some(ref p) = ppt_assembled {
            Some(p.as_slice())
        } else {
            header.ppm.get(tile_index as usize).map(|v| v.as_slice())
        };
        let eff_cod = ov.and_then(|o| o.cod.as_ref()).unwrap_or(cod);
        let eff_qcd = ov.and_then(|o| o.qcd.as_ref()).unwrap_or(qcd);
        // A tile's body borrowed from the codestream outlives the decode, so
        // its bands can be decoded later, as the caller's output reaches them.
        let lazy_body = match &body {
            std::borrow::Cow::Borrowed(b) if lazy => Some(*b),
            _ => None,
        };
        let (rct, last, planes) = decode_tile(
            &body,
            &header,
            eff_cod,
            eff_qcd,
            tx,
            ty,
            &mut comps,
            ov,
            ppm_hdr,
            &mut walker_scratch,
            defer || sink.is_some(),
            defer && planes,
            lazy_body,
            sink.is_some(),
        )?;
        match sink.as_mut() {
            Some(sink) => {
                let at = tile_place(siz, tx, ty);
                if last.is_empty() || !sink(&comps, Placed { rct, last, ..at })? {
                    deferred.refused = true;
                    return Ok((image(comps), deferred));
                }
            }
            None => (deferred.rct, deferred.last, deferred.planes) = (rct, last, planes),
        }
    }

    if let Some(sink) = sink.as_mut() {
        // A tile the codestream holds no data for is zero, as in a component
        // no tile wrote to.
        // (Each tile holds a pixel of the image, so there are no more tiles
        // than samples.)
        let across = u64::from(num_tiles_x(siz));
        let mut held = held.into_iter().peekable();
        for t in 0..tiles {
            if held.next_if_eq(&t).is_none()
                && !sink(&comps, tile_place(siz, (t % across) as u32, (t / across) as u32))?
            {
                deferred.refused = true;
                break;
            }
        }
        return Ok((image(comps), deferred));
    }

    // A component no tile wrote to stays zero; one whose last level is
    // deferred has its samples made from it.
    for c in comps.iter_mut().filter(|_| deferred.last.is_empty() && deferred.planes.is_empty()) {
        if c.samples.is_empty() {
            c.samples = vec![0i32; c.width as usize * c.height as usize];
        }
    }

    // MCT is applied per-tile inside `decode_tile` so the 9-7 ICT path
    // can feed directly to a single `lrintf` write-back, so each sample is
    // rounded exactly once.

    // DC level shift + clamp (ISO/IEC 15444-1 G.1.2):
    //   - unsigned: `sample += 2^(prec-1)`; clamp to `[0, 2^prec - 1]`.
    //   - signed: no DC shift; clamp to `[-2^(prec-1), 2^(prec-1) - 1]`.
    // We previously skipped the signed branch entirely; that left
    // p0_07's 12-bit signed samples unclamped and non-conformant.
    if !deferred.level {
        for c in comps.iter_mut() {
            // A signed depth of 32 is the whole of an `i32`.
            if c.bit_depth < 32 {
                let level = Level::of(c);
                for s in c.samples.iter_mut() {
                    *s = level.apply(*s);
                }
            }
        }
    }

    Ok((image(comps), deferred))
}

/// Whether [`decode_with`]'s sink takes the codestream `header` heads, as far
/// as its main header tells: several tiles, one or three components of 1 to 31
/// bits on the image grid, and HT code-blocks under the 5-3 wavelet with at
/// least one level for every component. HT blocks write their 16-bit stripes
/// directly, where other blocks go through 32-bit blocks of their own, which
/// costs small tiles more than streaming saves. A tile whose own markers say
/// otherwise refuses later.
fn sink_takes(header: &CodestreamHeader) -> bool {
    let siz = &header.siz;
    let tiles = u64::from(num_tiles_x(siz)) * u64::from(siz_tiles_y(siz));
    let comps = &siz.components;
    let ht_five_three = |transform: u8, levels: u8, style: u8| {
        transform == 1 && levels >= 1 && written_by_blocks(u32::from(style))
    };
    tiles >= 2
        && (comps.len() == 1 || comps.len() == 3)
        && comps.iter().all(|c| c.xrsiz == 1 && c.yrsiz == 1 && (1..=31).contains(&c.bit_depth()))
        && header
            .cod
            .as_ref()
            .is_some_and(|c| ht_five_three(c.transform, c.num_decomposition_levels, c.code_block_style))
        && header.coc.values().all(|c| ht_five_three(c.transform, c.num_decomposition_levels, c.code_block_style))
}

/// Tile `(tx, ty)`'s place on the grid of a component that is not
/// subsampled, with no levels yet.
fn tile_place<'b>(siz: &codestream::SizSegment, tx: u32, ty: u32) -> Placed<'b> {
    let b = geometry::tile_component_box(siz, 0, tx, ty);
    Placed {
        x: (b.tcx0 - siz.xosiz) as usize,
        y: (b.tcy0 - siz.yosiz) as usize,
        w: b.width() as usize,
        h: b.height() as usize,
        rct: false,
        last: Vec::new(),
    }
}

/// Do to `img` what [`decode_with`] left undone, as its own passes did.
fn finish(img: &mut Image, deferred: Deferred) -> Result<()> {
    for (c, level) in img.components.iter_mut().zip(deferred.last) {
        c.samples = level.into_level()?;
    }
    for (c, plane) in img.components.iter_mut().zip(deferred.planes) {
        let mut out = crate::recycle::overwritten(plane.len());
        round_all(&plane, &mut out);
        c.samples = out;
        crate::recycle::give(plane);
    }
    if deferred.rct {
        let (a, rest) = img.components.split_first_mut().unwrap();
        let (b, rest) = rest.split_first_mut().unwrap();
        color::rct_inverse_planar(&mut a.samples, &mut b.samples, &mut rest[0].samples);
    }
    if deferred.level {
        for c in &mut img.components {
            let level = Level::of(c);
            for s in c.samples.iter_mut() {
                *s = level.apply(*s);
            }
        }
    }
    Ok(())
}

/// A component's DC level shift and clamp (ISO/IEC 15444-1 G.1.2) as one
/// step, `clamp(sample + offset, lo, hi)`: for an unsigned component the shift
/// by `2^(depth-1)` and the clamp to `[0, 2^depth - 1]`, for a signed one the
/// clamp to `[-2^(depth-1), 2^(depth-1) - 1]` alone. Depths 1 to 31.
#[derive(Clone, Copy)]
struct Level {
    offset: i32,
    lo: i32,
    hi: i32,
}

impl Level {
    fn of(c: &ImageComponent) -> Level {
        let bd = u32::from(c.bit_depth);
        let half = 1i32 << (bd - 1);
        if c.is_signed {
            Level { offset: 0, lo: -half, hi: half - 1 }
        } else {
            Level { offset: half, lo: 0, hi: if bd >= 31 { i32::MAX } else { (1i32 << bd) - 1 } }
        }
    }

    #[inline(always)]
    fn apply(self, s: i32) -> i32 {
        // The clamp before the shift, so that the sum cannot overflow.
        s.clamp(self.lo - self.offset, self.hi - self.offset) + self.offset
    }

    /// The level step followed by the clamp to a byte, as one clamp: both
    /// ranges hold 0, so they meet.
    fn to_byte(self) -> Level {
        Level { offset: self.offset, lo: self.lo.max(0), hi: self.hi.min(255) }
    }
}

/// The codestream inside `bytes`, raw or JP2, decoded with what can be left
/// to the caller left: only a codestream whose container does nothing after
/// the decode defers, `plain` being what [`plain_codestream`] found.
fn decode_any_deferring<'b>(
    bytes: &'b [u8],
    plain: Option<&'b [u8]>,
    lazy: bool,
    planes: bool,
) -> Result<(Image, Deferred<'b>)> {
    match plain {
        Some(cs) => decode_with(cs, true, lazy, planes, None),
        None => Ok((decode_any(bytes)?, Deferred::default())),
    }
}

/// Whether [`tiles_u8`] or [`tiles_u16`] may take the codestream `cs`: one
/// Tier-1 thread, bands decoded as the output reaches them, and more than one
/// tile, as its SIZ says before anything is parsed.
fn by_tiles(cs: Option<&[u8]>, lazy: bool) -> Option<&[u8]> {
    cs.filter(|cs| lazy && t1_threads() == 1 && codestream::peek_tiles(cs).is_some_and(|n| n > 1))
}

/// The codestream in `bytes` when [`decode_any`] makes of `bytes` just what
/// [`decode`] makes of it: a raw codestream, or a JP2 file that doesn't put
/// its colour channels in another order.
fn plain_codestream(bytes: &[u8]) -> Result<Option<&[u8]>> {
    match crate::container::sniff(bytes)? {
        crate::container::ContainerKind::RawCodestream => Ok(Some(bytes)),
        crate::container::ContainerKind::Jp2 => {
            let cs = crate::container::find_codestream(bytes)?;
            Ok(jp2_channel_order(bytes).is_none().then_some(cs))
        }
    }
}

/// The components a JP2 file's `cdef` puts in its red, green and blue slots,
/// when that is another order than the codestream's first three and names
/// only those. An unreadable `cdef` names none.
fn jp2_channel_order(bytes: &[u8]) -> Option<[usize; 3]> {
    let Ok(Some(cd)) = crate::container::find_channel_def(bytes) else {
        return None;
    };
    cd.srgb_permutation().filter(|&[r, g, b]| r < 3 && g < 3 && b < 3 && (r != 0 || g != 1 || b != 2))
}

/// Decode a JPEG 2000 codestream (raw or JP2) and materialise an 8-bit
/// interleaved tile.
///
/// Subsampled components are nearest-neighbour upsampled to the full image
/// grid; samples are clamped to `[0, 255]`. This is the shape every histology
/// reader in this workspace wants from a J2K tile. A caller that needs 16-bit
/// output or per-component i32 samples should use [`decode_any`] directly.
pub fn decode_tile_u8(bytes: &[u8]) -> Result<TileU8> {
    decode_tile_u8_as(bytes, false)
}

/// [`decode_tile_u8`] of a codestream whose container calls its three components YCbCr: the tile in RGB, as
/// [`color::ict_inverse_rgb8_inplace`] makes it.
pub fn decode_tile_u8_ycc(bytes: &[u8]) -> Result<TileU8> {
    decode_tile_u8_as(bytes, true)
}

fn decode_tile_u8_as(bytes: &[u8], ycc: bool) -> Result<TileU8> {
    // Bands decoded as the output reaches them meet a broken block late and
    // in their own order: a decode with such bands that fails runs again with
    // every block decoded first, so that it fails as that decode does.
    match tile_u8_deferring(bytes, crate::recycle::lazy_bands(), ycc) {
        Err((e, true)) => retry(e, || tile_u8_deferring(bytes, false, ycc).map_err(|(e, _)| e)),
        other => other.map_err(|(e, _)| e),
    }
}

/// The eager run after a decode failed with `e`, counted for the tests.
fn retry<T>(e: DecodeError, eager: impl FnOnce() -> Result<T>) -> Result<T> {
    let _ = &e;
    #[cfg(test)]
    crate::recycle::EAGER_RETRIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let r = eager();
    #[cfg(test)]
    if r.is_ok() {
        crate::recycle::RECOVERED.lock().unwrap().push(e.to_string());
    }
    r
}

/// [`decode_tile_u8`] with its last steps deferred into the output, and with
/// `lazy` its bands decoded as the output reaches them. An error comes with
/// whether lazy bands were in play.
fn tile_u8_deferring(bytes: &[u8], lazy: bool, ycc: bool) -> std::result::Result<TileU8, (DecodeError, bool)> {
    let plain = plain_codestream(bytes).map_err(|e| (e, false))?;
    if let Some(cs) = by_tiles(plain, lazy)
        && let Some(tile) = tiles_u8(cs)
    {
        return tile.map(|t| in_rgb(t, ycc)).map_err(|e| (e, true));
    }
    let (mut img, mut deferred) = decode_any_deferring(bytes, plain, lazy, true).map_err(|e| (e, false))?;
    let lazy = deferred.last.iter().any(|l| l.is_lazy());
    let tile = match planes_u8(&img, &mut deferred, ycc) {
        Some(tile) => tile,
        None => match fused_u8(&img, &mut deferred) {
            Some(tile) => tile,
            None => finish(&mut img, deferred).and_then(|()| tile_u8(&img)),
        }
        .map(|t| in_rgb(t, ycc)),
    };
    recycle_samples(img);
    tile.map_err(|e| (e, lazy))
}

fn in_rgb(mut t: TileU8, ycc: bool) -> TileU8 {
    if ycc && t.components == 3 {
        color::ict_inverse_rgb8_inplace(&mut t.data);
    }
    t
}

/// Where a fused output reads a component's rows: its samples, or a cursor
/// over its last transform level. (A cursor is large, but a decode makes one
/// source a component a strip.)
#[allow(clippy::large_enum_variant)]
enum RowSource<'a> {
    Plane(&'a [i32]),
    Level(dwt::LevelCursor<'a>),
}

impl RowSource<'_> {
    /// Row `y` of `w` samples; a cursor hands its rows out in order.
    fn row(&mut self, y: usize, w: usize) -> Result<&[i32]> {
        match self {
            RowSource::Plane(p) => Ok(&p[y * w..(y + 1) * w]),
            RowSource::Level(l) => l.next_row(),
        }
    }
}

/// Whether every component of `img` is `w x h`, with its samples there or,
/// when `last` holds levels, a `w x h` last level for each.
fn rows_fit(img: &Image, last: &[dwt::LevelRows53<'_>], w: usize, h: usize) -> bool {
    img.components.iter().all(|c| c.width as usize == w && c.height as usize == h)
        && if last.is_empty() {
            img.components.iter().all(|c| c.samples.len() >= w * h)
        } else {
            last.len() == img.components.len() && last.iter().all(|l| l.w == w && l.h == h)
        }
}

/// The components' row sources, from row `from`, over what [`rows_fit`]
/// found.
fn row_sources<'a>(
    img: &'a Image,
    last: &'a [dwt::LevelRows53<'a>],
    w: usize,
    h: usize,
    from: usize,
) -> Vec<RowSource<'a>> {
    if last.is_empty() {
        img.components.iter().map(|c| RowSource::Plane(&c.samples[..w * h])).collect()
    } else {
        last.iter().map(|l| RowSource::Level(l.rows(from))).collect()
    }
}

/// Make a fused tile's `out` (`w * ncomp * bytes` a row) a strip of rows at a
/// time, the strips on as many threads as decode the tile's blocks: `put`
/// writes rows from `from` into its strip from the sources that start there.
/// A row of a cursor needs the two above it, so a strip of at least 16 rows
/// repeats at most an eighth of its work.
fn by_strips(
    out: &mut [u8],
    row_bytes: usize,
    h: usize,
    put: impl Fn(usize, &mut [u8]) -> Result<()> + Sync,
) -> Result<()> {
    let strips = crate::image::t1_threads().min(h.div_ceil(16)).max(1);
    let per = h.div_ceil(strips);
    let chunks: Vec<_> = out.chunks_mut(per * row_bytes).map(std::sync::Mutex::new).collect();
    let failed = std::sync::Mutex::new(None);
    petunia_kernels::pool::for_units(chunks.len(), strips, |i| {
        let mut chunk = chunks[i].lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Err(e) = put(i * per, &mut chunk) {
            failed.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get_or_insert(e);
        }
    });
    failed.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner).map_or(Ok(()), Err)
}

/// The magnitude below which a 16-bit output row takes the inverse RCT, the
/// level shift and the clamp in 16 bits: every sum on the way stays below
/// `2^15`.
const NARROW_OUTPUT: u32 = 1 << 13;

/// [`fused_u8`]'s rows from `from` on, for components of at most 14 bits
/// whose levels are all 16-bit stripes: their 16-bit cursors' rows into
/// `rows`, of `w` pixels each, through the inverse RCT, level shift and clamp
/// in 16-bit lanes. A row too wide for that stops it with
/// [`dwt::Halt::TooWide`].
fn narrow_rows_u8<'o>(
    last: &[dwt::LevelRows53<'_>],
    level: &[Level],
    rct: bool,
    w: usize,
    from: usize,
    rows: impl Iterator<Item = &'o mut [u8]>,
) -> std::result::Result<(), dwt::Halt> {
    let mut cursors: Vec<dwt::LevelCursor16> = last.iter().map(|l| l.rows16(from)).collect();
    // A level step's offset and bounds, all within 16 bits for a byte.
    let narrow = |k: Level| (k.offset as i16, k.lo as i16, k.hi as i16);
    if let [c0] = cursors.as_mut_slice() {
        let (off, lo, hi) = narrow(level[0]);
        for out in rows {
            let (r, b) = c0.next_row()?;
            #[cfg(test)]
            crate::recycle::NARROW_PEAK.fetch_max(b, std::sync::atomic::Ordering::Relaxed);
            if b >= NARROW_OUTPUT {
                return Err(dwt::Halt::TooWide);
            }
            for (px, &v) in out.iter_mut().zip(r) {
                *px = v.wrapping_add(off).clamp(lo, hi) as u8;
            }
        }
    } else if let [c0, c1, c2] = cursors.as_mut_slice() {
        let [k0, k1, k2] = [narrow(level[0]), narrow(level[1]), narrow(level[2])];
        let mut planes = vec![0u8; 3 * w];
        let (p0, rest) = planes.split_at_mut(w);
        let (p1, p2) = rest.split_at_mut(w);
        for out in rows {
            let ((r0, b0), (r1, b1), (r2, b2)) = (c0.next_row()?, c1.next_row()?, c2.next_row()?);
            #[cfg(test)]
            crate::recycle::NARROW_PEAK.fetch_max(b0.max(b1).max(b2), std::sync::atomic::Ordering::Relaxed);
            if b0.max(b1).max(b2) >= NARROW_OUTPUT {
                return Err(dwt::Halt::TooWide);
            }
            let px = p0.iter_mut().zip(p1.iter_mut()).zip(p2.iter_mut()).zip(r0.iter().zip(r1).zip(r2));
            let byte = |v: i16, (off, lo, hi): (i16, i16, i16)| v.wrapping_add(off).clamp(lo, hi) as u8;
            if rct {
                for (((r, g), b), ((&y, &cb), &cr)) in px {
                    let gg = y.wrapping_sub(cb.wrapping_add(cr) >> 2);
                    (*r, *g, *b) = (byte(cr.wrapping_add(gg), k0), byte(gg, k1), byte(cb.wrapping_add(gg), k2));
                }
            } else {
                for (((r, g), b), ((&a, &bb), &c)) in px {
                    (*r, *g, *b) = (byte(a, k0), byte(bb, k1), byte(c, k2));
                }
            }
            petunia_kernels::planar::interleave_u8_3(p0, p1, p2, out);
        }
    }
    Ok(())
}

/// [`tile_u8`] with what [`decode_with`] deferred folded into the same pass,
/// for one or three components on the full grid; `None` otherwise.
fn fused_u8(img: &Image, deferred: &mut Deferred) -> Option<Result<TileU8>> {
    let w = img.width as usize;
    let h = img.height as usize;
    let ncomp = img.components.len();
    if w == 0 || h == 0 || !(ncomp == 1 || ncomp == 3) || !deferred.level || !rows_fit(img, &deferred.last, w, h) {
        return None;
    }
    let level: Vec<Level> = img.components.iter().map(|c| Level::of(c).to_byte()).collect();
    let (rct, last) = (deferred.rct, std::mem::take(&mut deferred.last));
    let mut data = vec![0u8; w * h * ncomp];
    // Components of at most 14 bits whose levels are all 16-bit stripes take
    // the 16-bit transform; rows too wide for it are made in 32 bits below,
    // over the same levels.
    let shallow = img.components.iter().all(|c| c.bit_depth <= 14);
    if shallow && !last.is_empty() && last.iter().all(|l| l.is_narrow()) {
        let wide = std::sync::atomic::AtomicBool::new(false);
        let made = by_strips(&mut data, w * ncomp, h, |from, out| {
            match narrow_rows_u8(&last, &level, rct, w, from, out.chunks_exact_mut(w * ncomp)) {
                Ok(()) => Ok(()),
                Err(dwt::Halt::Broken(e)) => Err(e),
                Err(dwt::Halt::TooWide) => {
                    wide.store(true, std::sync::atomic::Ordering::Relaxed);
                    Ok(())
                }
            }
        });
        #[cfg(test)]
        if wide.load(std::sync::atomic::Ordering::Relaxed) {
            crate::recycle::NARROW_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if !wide.load(std::sync::atomic::Ordering::Relaxed) {
            for l in last {
                l.recycle();
            }
            let (width, height, components, mct_applied) = (img.width, img.height, ncomp as u8, img.mct_applied);
            return Some(made.map(|()| TileU8 { width, height, components, data, mct_applied }));
        }
    }
    let made = by_strips(&mut data, w * ncomp, h, |from, out| {
        let mut sources = row_sources(img, &last, w, h, from);
        wide_rows_u8(&mut sources, &level, rct, w, from, out.chunks_exact_mut(w * ncomp))
    });
    for l in last {
        l.recycle();
    }
    let (width, height, components, mct_applied) = (img.width, img.height, ncomp as u8, img.mct_applied);
    let tile = TileU8 { width, height, components, data, mct_applied };
    Some(made.map(|()| tile))
}

/// [`tile_u8`] from the unrounded samples [`decode_with`] left, rounding,
/// level shifting, clamping, upsampling and interleaving a row at a time, for
/// one or three components; `None` otherwise.
fn planes_u8(img: &Image, deferred: &mut Deferred, ycc: bool) -> Option<Result<TileU8>> {
    let w = img.width as usize;
    let h = img.height as usize;
    let ncomp = img.components.len();
    let fits = deferred.planes.len() == ncomp
        && img.components.iter().zip(&deferred.planes).all(|(c, p)| {
            c.width != 0 && c.height != 0 && p.len() == c.width as usize * c.height as usize
        });
    if w == 0 || h == 0 || !(ncomp == 1 || ncomp == 3) || !deferred.level || deferred.rct || !fits {
        return None;
    }
    let maps: Vec<Nearest> = img.components.iter().map(|c| Nearest::new(c.width, c.height, w, h)).collect();
    let level: Vec<Level> = img.components.iter().map(|c| Level::of(c).to_byte()).collect();
    let planes = std::mem::take(&mut deferred.planes);
    let mut data = vec![0u8; w * h * ncomp];
    let made = by_strips(&mut data, w * ncomp, h, |from, out| {
        plane_rows_u8(&planes, &maps, &level, w, from, ycc && ncomp == 3, out.chunks_exact_mut(w * ncomp));
        Ok(())
    });
    for p in planes {
        crate::recycle::give(p);
    }
    let (width, height, components, mct_applied) = (img.width, img.height, ncomp as u8, img.mct_applied);
    Some(made.map(|()| TileU8 { width, height, components, data, mct_applied }))
}

/// [`planes_u8`]'s rows from `from` on: each component's source row rounded
/// into 32 bits, level shifted and clamped into bytes, those widened to `w`
/// through its map, a half-width row by doubling each byte, and the three
/// interleaved.
fn plane_rows_u8<'o>(
    planes: &[Vec<f32>],
    maps: &[Nearest],
    level: &[Level],
    w: usize,
    from: usize,
    ycc: bool,
    rows: impl Iterator<Item = &'o mut [u8]>,
) {
    let widest = maps.iter().map(|m| m.cw).max().unwrap_or(0);
    let mut whole = vec![0i32; widest];
    let mut narrow = vec![0u8; widest];
    let mut wide = vec![0u8; 3 * w];
    let halves: Vec<bool> = maps.iter().map(|m| m.cols.iter().enumerate().all(|(x, &s)| s == x / 2)).collect();
    let fused = ycc
        && maps[0].cw == w
        && halves[1]
        && halves[2]
        && maps[1].cw == w.div_ceil(2)
        && maps[2].cw == w.div_ceil(2)
        && level.iter().all(|k| (k.offset, k.lo, k.hi) == (128, 0, 255));
    for (y, out) in (from..).zip(rows) {
        if fused {
            let at = |c: usize| {
                let (m, p) = (&maps[c], &planes[c]);
                m.rows.get(y).map(|&sy| &p[sy * m.cw..(sy + 1) * m.cw])
            };
            if let (Some(a), Some(b), Some(c)) = (at(0), at(1), at(2))
                && petunia_kernels::ycc::halves_to_rgb8(a, b, c, out)
            {
                continue;
            }
        }
        for (c, (map, plane)) in maps.iter().zip(planes).enumerate() {
            let Some(&sy) = map.rows.get(y) else { continue };
            let src = &plane[sy * map.cw..(sy + 1) * map.cw];
            let row = &mut whole[..map.cw];
            round_all(src, row);
            let k = level[c];
            let dst = if planes.len() == 1 { &mut *out } else { &mut wide[c * w..(c + 1) * w] };
            if map.cw == w {
                for (d, &s) in dst.iter_mut().zip(row.iter()) {
                    *d = k.apply(s) as u8;
                }
            } else {
                let bytes = &mut narrow[..map.cw];
                for (d, &s) in bytes.iter_mut().zip(row.iter()) {
                    *d = k.apply(s) as u8;
                }
                if halves[c] {
                    let (pairs, odd) = dst.as_chunks_mut::<2>();
                    for (d, &b) in pairs.iter_mut().zip(bytes.iter()) {
                        *d = [b, b];
                    }
                    if let [last] = odd {
                        *last = bytes[w / 2];
                    }
                } else {
                    for (d, &x) in dst.iter_mut().zip(&map.cols) {
                        *d = bytes[x];
                    }
                }
            }
        }
        if planes.len() == 3 {
            let (p0, rest) = wide.split_at(w);
            let (p1, p2) = rest.split_at(w);
            petunia_kernels::planar::interleave_u8_3(p0, p1, p2, out);
            if ycc {
                color::ict_inverse_rgb8_inplace(out);
            }
        }
    }
}

/// [`fused_u8`]'s rows from `from` on in 32 bits: `sources`' rows into
/// `rows`, of `w` pixels each, through the inverse RCT, level shift and clamp.
fn wide_rows_u8<'o>(
    sources: &mut [RowSource<'_>],
    level: &[Level],
    rct: bool,
    w: usize,
    from: usize,
    rows: impl Iterator<Item = &'o mut [u8]>,
) -> Result<()> {
    if let [c0] = sources {
        let k = level[0];
        for (y, out) in (from..).zip(rows) {
            for (px, &s) in out.iter_mut().zip(c0.row(y, w)?) {
                *px = k.apply(s) as u8;
            }
        }
    } else if let [c0, c1, c2] = sources {
        // A row at a time: the three bytes of each pixel into three
        // planes, which vectorises, then interleaved by the kernel.
        let [k0, k1, k2] = [level[0], level[1], level[2]];
        let mut planes = vec![0u8; 3 * w];
        let (p0, rest) = planes.split_at_mut(w);
        let (p1, p2) = rest.split_at_mut(w);
        for (y, out) in (from..).zip(rows) {
            let (r0, r1, r2) = (c0.row(y, w)?, c1.row(y, w)?, c2.row(y, w)?);
            let px = p0.iter_mut().zip(p1.iter_mut()).zip(p2.iter_mut()).zip(r0.iter().zip(r1).zip(r2));
            if rct {
                for (((r, g), b), ((&y, &cb), &cr)) in px {
                    let (vr, vg, vb) = color::rct_inverse(y, cb, cr);
                    (*r, *g, *b) = (k0.apply(vr) as u8, k1.apply(vg) as u8, k2.apply(vb) as u8);
                }
            } else {
                for (((r, g), b), ((&a, &bb), &c)) in px {
                    (*r, *g, *b) = (k0.apply(a) as u8, k1.apply(bb) as u8, k2.apply(c) as u8);
                }
            }
            petunia_kernels::planar::interleave_u8_3(p0, p1, p2, out);
        }
    }
    Ok(())
}

/// The output rows of a tile at `t` in an image whose rows are `stride`
/// bytes of `n` components a pixel: `t.h` rows of `t.w` pixels each.
fn tile_rows<'o>(data: &'o mut [u8], stride: usize, n: usize, t: &Placed) -> impl Iterator<Item = &'o mut [u8]> {
    let (x0, x1) = (t.x * n, (t.x + t.w) * n);
    data[t.y * stride..].chunks_exact_mut(stride).take(t.h).map(move |r| &mut r[x0..x1])
}

/// Whether a tile at `t` lies in a `w x h` image, each of its `n` levels the
/// tile's size.
fn tile_fits(t: &Placed, w: usize, h: usize, n: usize) -> bool {
    t.x + t.w <= w
        && t.y + t.h <= h
        && t.w > 0
        && n > 0
        && (t.last.is_empty() || (t.last.len() == n && t.last.iter().all(|l| l.w == t.w && l.h == t.h)))
}

/// [`decode_tile_u8`] of the codestream `cs` of several tiles, one thread
/// decoding: each tile's levels go into its place in the output as the tile is
/// decoded, so neither a component nor a band is ever held whole. `None` for a
/// codestream [`decode_with`]'s sink doesn't take.
fn tiles_u8(cs: &[u8]) -> Option<Result<TileU8>> {
    // The output, the image's size, each component's level step and clamp,
    // and whether every component is shallow enough for 16-bit rows, made
    // when the first tile arrives.
    type Made = (Vec<u8>, (usize, usize), Vec<Level>, bool);
    let mut made: Option<Made> = None;
    let mut sink = |comps: &[ImageComponent], t: Placed| -> Result<bool> {
        let (data, (w, h), level, shallow) = made.get_or_insert_with(|| {
            let (w, h) = (comps[0].width as usize, comps[0].height as usize);
            let level = comps.iter().map(|c| Level::of(c).to_byte()).collect();
            let shallow = comps.iter().all(|c| c.bit_depth <= 14);
            (vec![0u8; w * h * comps.len()], (w, h), level, shallow)
        });
        let n = level.len();
        if !tile_fits(&t, *w, *h, n) {
            return Ok(false);
        }
        let stride = *w * n;
        if t.last.is_empty() {
            // Zero, through the level step.
            let px: Vec<u8> = level.iter().map(|k| k.apply(0) as u8).collect();
            for row in tile_rows(data, stride, n, &t) {
                for out in row.chunks_exact_mut(n) {
                    out.copy_from_slice(&px);
                }
            }
            return Ok(true);
        }
        if *shallow && t.last.iter().all(|l| l.is_narrow()) {
            match narrow_rows_u8(&t.last, level, t.rct, t.w, 0, tile_rows(data, stride, n, &t)) {
                Ok(()) => {
                    for l in t.last {
                        l.recycle();
                    }
                    return Ok(true);
                }
                Err(dwt::Halt::Broken(e)) => return Err(e),
                Err(dwt::Halt::TooWide) => {
                    #[cfg(test)]
                    crate::recycle::NARROW_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        let mut sources: Vec<RowSource> = t.last.iter().map(|l| RowSource::Level(l.rows(0))).collect();
        wide_rows_u8(&mut sources, level, t.rct, t.w, 0, tile_rows(data, stride, n, &t))?;
        drop(sources);
        for l in t.last {
            l.recycle();
        }
        Ok(true)
    };
    let (img, deferred) = match decode_with(cs, true, true, false, Some(&mut sink)) {
        Ok(d) => d,
        Err(e) => return Some(Err(e)),
    };
    if deferred.refused {
        return None;
    }
    let (data, ..) = made?;
    let (width, height, components, mct_applied) = (img.width, img.height, img.components.len() as u8, img.mct_applied);
    Some(Ok(TileU8 { width, height, components, data, mct_applied }))
}

/// Give a decoded image's sample planes back to [`crate::recycle`] once a tile
/// has been made from them.
fn recycle_samples(img: Image) {
    for c in img.components {
        crate::recycle::give(c.samples);
    }
}

/// The body of [`decode_tile_u8`].
fn tile_u8(img: &Image) -> Result<TileU8> {
    let ncomp = img.components.len();
    if ncomp == 0 || (ncomp != 1 && ncomp != 3) {
        return Err(DecodeError::Unsupported(format!(
            "jpeg2000 tile with {ncomp} components - only 1 (gray) or 3 (RGB) are handled here"
        )));
    }
    let w = img.width as usize;
    let h = img.height as usize;

    // Fast path: every component already covers the full image grid
    // (the common case for OME-TIFF / Xenium morphology / brightfield
    // codestreams that don't sub-sample chroma). Skip the per-pixel
    // `(x * cw / w).min(cw - 1)` division entirely and walk the
    // planar component buffers in lockstep. The compiler vectorises
    // the tight `clamp(0, 255) as u8` inner loop on aarch64 / x86-64
    // without explicit SIMD; profiling on test_006.ome.tiff showed
    // the division-removal alone cut decode_tile_u8 by ~30%.
    let no_subsample = img
        .components
        .iter()
        .all(|c| c.width as usize == w && c.height as usize == h);
    let pixels = w * h;
    let mut data = Vec::with_capacity(pixels * ncomp);
    if no_subsample {
        let byte = |s: i32| s.clamp(0, 255) as u8;
        if ncomp == 1 {
            let c0 = &img.components[0].samples;
            data.extend(c0.iter().map(|&s| byte(s)));
        } else {
            let c0 = &img.components[0].samples[..pixels];
            let c1 = &img.components[1].samples[..pixels];
            let c2 = &img.components[2].samples[..pixels];
            data.resize(pixels * 3, 0);
            for (px, ((&a, &b), &c)) in data.as_chunks_mut::<3>().0.iter_mut().zip(c0.iter().zip(c1).zip(c2)) {
                *px = [byte(a), byte(b), byte(c)];
            }
        }
        return Ok(TileU8 {
            width: img.width,
            height: img.height,
            components: ncomp as u8,
            data,
            mct_applied: img.mct_applied,
        });
    }

    // Subsampled fallback: nearest-neighbour upsample, each component's
    // column and row mapping tabled once rather than divided out per pixel.
    let maps: Vec<Nearest> = img.components.iter().map(|c| Nearest::new(c.width, c.height, w, h)).collect();
    data.resize(pixels * ncomp, 0);
    upsample_rows(&img.components, &maps, w, h, &mut data, |c, s, px| px[c] = s.clamp(0, 255) as u8);
    Ok(TileU8 {
        width: img.width,
        height: img.height,
        components: ncomp as u8,
        data,
        mct_applied: img.mct_applied,
    })
}

/// Decode a JPEG 2000 codestream into a 16-bit interleaved tile.
///
/// Mirrors [`decode_tile_u8`] but gives every sample the value the codestream
/// stores, whatever its depth: a 12-bit sample is 0 to 4095, not stretched to
/// 16 bits. A signed sample is its 16-bit two's complement. Subsampled
/// components are nearest-neighbour upsampled.
///
/// # Errors
///
/// As [`decode_any`], and [`DecodeError::Unsupported`] for a component of more
/// than 16 bits.
pub fn decode_tile_u16(bytes: &[u8]) -> Result<TileU16> {
    // Bands decoded as the output reaches them meet a broken block late and
    // in their own order: a decode with such bands that fails runs again with
    // every block decoded first, so that it fails as that decode does.
    match tile_u16_deferring(bytes, crate::recycle::lazy_bands()) {
        Err((e, true)) => retry(e, || tile_u16_deferring(bytes, false).map_err(|(e, _)| e)),
        other => other.map_err(|(e, _)| e),
    }
}

/// [`decode_tile_u16`] with its last steps deferred into the output, and with
/// `lazy` its bands decoded as the output reaches them. An error comes with
/// whether lazy bands were in play.
fn tile_u16_deferring(bytes: &[u8], lazy: bool) -> std::result::Result<TileU16, (DecodeError, bool)> {
    let plain = plain_codestream(bytes).map_err(|e| (e, false))?;
    if let Some(cs) = by_tiles(plain, lazy)
        && let Some(tile) = tiles_u16(cs)
    {
        return tile.map_err(|e| (e, true));
    }
    let (mut img, mut deferred) = decode_any_deferring(bytes, plain, lazy, false).map_err(|e| (e, false))?;
    let lazy = deferred.last.iter().any(|l| l.is_lazy());
    let tile = match fused_u16(&img, &mut deferred) {
        Some(tile) => tile,
        None => finish(&mut img, deferred).and_then(|()| tile_u16(&img)),
    };
    recycle_samples(img);
    tile.map_err(|e| (e, lazy))
}

/// [`tile_u16`] with what [`decode_with`] deferred folded into the same pass,
/// for one or three components of at most 16 bits on the full grid; `None`
/// otherwise.
fn fused_u16(img: &Image, deferred: &mut Deferred) -> Option<Result<TileU16>> {
    let w = img.width as usize;
    let h = img.height as usize;
    let ncomp = img.components.len();
    if w == 0 || h == 0 || !(ncomp == 1 || ncomp == 3) || !deferred.level || !rows_fit(img, &deferred.last, w, h) {
        return None;
    }
    let level = Level16::of(&img.components)?;
    let (rct, last) = (deferred.rct, std::mem::take(&mut deferred.last));
    let mut data = vec![0u8; w * h * ncomp * 2];
    let made = by_strips(&mut data, 2 * w * ncomp, h, |from, out| {
        let mut sources = row_sources(img, &last, w, h, from);
        wide_rows_u16(&mut sources, &level, rct, w, from, out.chunks_exact_mut(2 * w * ncomp))
    });
    for l in last {
        l.recycle();
    }
    let (width, height, components, mct_applied) = (img.width, img.height, ncomp as u8, img.mct_applied);
    let tile = TileU16 { width, height, components, data, mct_applied };
    Some(made.map(|()| tile))
}

/// The step from samples as the transforms leave them, centred on zero, to
/// their stored values in 16 bits.
enum Level16 {
    /// Unsigned 16-bit components, whose step is [`centred16`].
    Full,
    /// Any others: each component's own.
    Own(Vec<Level>),
}

impl Level16 {
    /// `None` when a component has more than 16 bits.
    fn of(comps: &[ImageComponent]) -> Option<Level16> {
        if comps.iter().all(|c| c.bit_depth == 16 && !c.is_signed) {
            return Some(Level16::Full);
        }
        // A closure, not `Level::of` itself: in the x86-64-v3 copy that carries
        // the target features, and such a function is no `Fn`.
        #[allow(clippy::redundant_closure)]
        comps.iter().all(|c| c.bit_depth <= 16).then(|| Level16::Own(comps.iter().map(|c| Level::of(c)).collect()))
    }
}

/// [`fused_u16`]'s rows from `from` on: `sources`' rows into `rows`, of `w`
/// pixels each, through the inverse RCT and `level`.
fn wide_rows_u16<'o>(
    sources: &mut [RowSource<'_>],
    level: &Level16,
    rct: bool,
    w: usize,
    from: usize,
    rows: impl Iterator<Item = &'o mut [u8]>,
) -> Result<()> {
    match level {
        Level16::Full => put_rows_u16(sources, |_| centred16, rct, w, from, rows),
        Level16::Own(own) => put_rows_u16(sources, |c| { let k = own[c]; move |s| k.apply(s) as u16 }, rct, w, from, rows),
    }
}

/// [`wide_rows_u16`] with component `c`'s step `step(c)`.
fn put_rows_u16<'o, F: Fn(i32) -> u16>(
    sources: &mut [RowSource<'_>],
    step: impl Fn(usize) -> F,
    rct: bool,
    w: usize,
    from: usize,
    rows: impl Iterator<Item = &'o mut [u8]>,
) -> Result<()> {
    if let [c0] = sources {
        let k0 = step(0);
        for (y, out) in (from..).zip(rows) {
            for (px, &s) in out.as_chunks_mut::<2>().0.iter_mut().zip(c0.row(y, w)?) {
                *px = k0(s).to_le_bytes();
            }
        }
    } else if let [c0, c1, c2] = sources {
        let (k0, k1, k2) = (step(0), step(1), step(2));
        for (y, out) in (from..).zip(rows) {
            let (r0, r1, r2) = (c0.row(y, w)?, c1.row(y, w)?, c2.row(y, w)?);
            for (px, ((&a, &b), &c)) in out.as_chunks_mut::<6>().0.iter_mut().zip(r0.iter().zip(r1).zip(r2)) {
                let (a, b, c) = if rct { color::rct_inverse(a, b, c) } else { (a, b, c) };
                let [a0, a1] = k0(a).to_le_bytes();
                let [b0, b1] = k1(b).to_le_bytes();
                let [c0, c1] = k2(c).to_le_bytes();
                *px = [a0, a1, b0, b1, c0, c1];
            }
        }
    }
    Ok(())
}

/// A sample of an unsigned 16-bit component as the transforms leave it, centred
/// on zero, as its value. The level step adds 2^15, which after a clamp to the
/// 16 signed bits is a flip of the top one.
#[inline(always)]
fn centred16(s: i32) -> u16 {
    s.clamp(-0x8000, 0x7FFF) as i16 as u16 ^ 0x8000
}

/// [`decode_tile_u16`] of the codestream `cs` of several tiles of components
/// of at most 16 bits, as [`tiles_u8`] makes 8-bit ones.
fn tiles_u16(cs: &[u8]) -> Option<Result<TileU16>> {
    // The output, the image's size and its components' steps, made when the
    // first tile arrives; none when a component has more than 16 bits.
    type Made = (Vec<u8>, (usize, usize), Level16);
    let mut made: Option<Option<Made>> = None;
    let mut sink = |comps: &[ImageComponent], t: Placed| -> Result<bool> {
        let made = made.get_or_insert_with(|| {
            let (w, h) = (comps[0].width as usize, comps[0].height as usize);
            Level16::of(comps).map(|level| (vec![0u8; w * h * comps.len() * 2], (w, h), level))
        });
        let Some((data, (w, h), level)) = made else {
            return Ok(false);
        };
        let n = comps.len();
        if !tile_fits(&t, *w, *h, n) {
            return Ok(false);
        }
        let stride = *w * n * 2;
        if t.last.is_empty() {
            let grey: Vec<[u8; 2]> = comps.iter().map(|c| (Level::of(c).apply(0) as u16).to_le_bytes()).collect();
            for row in tile_rows(data, stride, 2 * n, &t) {
                for px in row.chunks_exact_mut(2 * n) {
                    px.copy_from_slice(grey.as_flattened());
                }
            }
            return Ok(true);
        }
        let mut sources: Vec<RowSource> = t.last.iter().map(|l| RowSource::Level(l.rows(0))).collect();
        wide_rows_u16(&mut sources, level, t.rct, t.w, 0, tile_rows(data, stride, 2 * n, &t))?;
        drop(sources);
        for l in t.last {
            l.recycle();
        }
        Ok(true)
    };
    let (img, deferred) = match decode_with(cs, true, true, false, Some(&mut sink)) {
        Ok(d) => d,
        Err(e) => return Some(Err(e)),
    };
    if deferred.refused {
        return None;
    }
    let (data, ..) = made??;
    let (width, height, components, mct_applied) = (img.width, img.height, img.components.len() as u8, img.mct_applied);
    Some(Ok(TileU16 { width, height, components, data, mct_applied }))
}

/// The body of [`decode_tile_u16`]: `img`'s samples, which their level step
/// has left at their stored values, in 16 bits.
fn tile_u16(img: &Image) -> Result<TileU16> {
    let ncomp = img.components.len();
    if ncomp == 0 || (ncomp != 1 && ncomp != 3) {
        return Err(DecodeError::Unsupported(format!(
            "jpeg2000 tile with {ncomp} components - only 1 (gray) or 3 (RGB) are handled here"
        )));
    }
    if let Some(c) = img.components.iter().find(|c| c.bit_depth > 16) {
        return Err(DecodeError::Unsupported(format!("jpeg2000 samples of {} bits as 16-bit ones", c.bit_depth)));
    }
    let w = img.width as usize;
    let h = img.height as usize;
    let pixels = w * h;
    let mut data = vec![0u8; pixels * ncomp * 2];
    let on_grid = img.components.iter().all(|c| c.width as usize == w && c.height as usize == h);
    match img.components.as_slice() {
        [c0] if on_grid => {
            for (px, &s) in data.as_chunks_mut::<2>().0.iter_mut().zip(&c0.samples[..pixels]) {
                *px = (s as u16).to_le_bytes();
            }
        }
        [c0, c1, c2] if on_grid => {
            let (c0, c1, c2) = (&c0.samples[..pixels], &c1.samples[..pixels], &c2.samples[..pixels]);
            for (px, ((&a, &b), &c)) in data.as_chunks_mut::<6>().0.iter_mut().zip(c0.iter().zip(c1).zip(c2)) {
                let [a0, a1] = (a as u16).to_le_bytes();
                let [b0, b1] = (b as u16).to_le_bytes();
                let [c0, c1] = (c as u16).to_le_bytes();
                *px = [a0, a1, b0, b1, c0, c1];
            }
        }
        comps => {
            // Nearest-neighbour upsample, each component's column and row
            // mapping tabled once rather than divided out per pixel.
            let maps: Vec<Nearest> = comps.iter().map(|c| Nearest::new(c.width, c.height, w, h)).collect();
            upsample_rows(comps, &maps, w, h, &mut data, |c, s, px| {
                px[2 * c..2 * c + 2].copy_from_slice(&(s as u16).to_le_bytes())
            });
        }
    }
    Ok(TileU16 {
        width: img.width,
        height: img.height,
        components: ncomp as u8,
        data,
        mct_applied: img.mct_applied,
    })
}

/// Nearest-neighbour addressing of a `cw x ch` component on the `w x h` image
/// grid, sample `(x * cw / w, y * ch / h)`, the columns and rows tabled.
struct Nearest {
    cw: usize,
    cols: Vec<usize>,
    rows: Vec<usize>,
}

impl Nearest {
    fn new(cw: u32, ch: u32, w: usize, h: usize) -> Self {
        let (cw, ch) = (cw as usize, ch as usize);
        let axis = |n: usize, full: usize| -> Vec<usize> {
            if n == 0 { Vec::new() } else { (0..full).map(|i| (i * n / full).min(n - 1)).collect() }
        };
        Nearest { cw, cols: axis(cw, w), rows: axis(ch, h) }
    }

    /// The source row of image row `y`, or `None` for an empty component.
    fn row<'s>(&self, samples: &'s [i32], y: usize) -> Option<&'s [i32]> {
        let start = self.rows.get(y)? * self.cw;
        samples.get(start..start + self.cw)
    }
}

/// Write each pixel of a `w x h` image, upsampled from `comps` through
/// `maps`, into `data`, where `put(c, sample, pixel)` places component `c`'s
/// sample in its pixel's bytes. A pixel of an empty component keeps its bytes.
fn upsample_rows(
    comps: &[ImageComponent],
    maps: &[Nearest],
    w: usize,
    h: usize,
    data: &mut [u8],
    put: impl Fn(usize, i32, &mut [u8]),
) {
    if w == 0 || h == 0 {
        return;
    }
    let pixel = data.len() / (w * h);
    for (y, out_row) in data.chunks_exact_mut(w * pixel).enumerate() {
        for (c, (comp, map)) in comps.iter().zip(maps).enumerate() {
            let Some(src) = map.row(&comp.samples, y) else { continue };
            for (px, &x) in out_row.chunks_exact_mut(pixel).zip(&map.cols) {
                put(c, src[x], px);
            }
        }
    }
}

pub fn decode_any(bytes: &[u8]) -> Result<Image> {
    match crate::container::sniff(bytes)? {
        crate::container::ContainerKind::RawCodestream => decode(bytes),
        crate::container::ContainerKind::Jp2 => {
            let cs = crate::container::find_codestream(bytes)?;
            let mut img = decode(cs)?;
            // Apply cdef channel permutation (sRGB R/G/B slots) if
            // present. Anything other than the 3-component sRGB
            // case - opacity channels, CMYK, >3 colors - we pass
            // through unchanged; callers can inspect the cdef
            // themselves via `container::find_channel_def`.
            if img.components.len() == 3
                && let Some([r_src, g_src, b_src]) = jp2_channel_order(bytes)
                        {
                            let mut old = std::mem::take(&mut img.components);
                            let take_or_clone = |old: &mut [ImageComponent], i: usize, used: &mut [bool; 3]| {
                                if !used[i] {
                                    used[i] = true;
                                    ImageComponent {
                                        bit_depth: old[i].bit_depth,
                                        is_signed: old[i].is_signed,
                                        samples: std::mem::take(&mut old[i].samples),
                                        width: old[i].width,
                                        height: old[i].height,
                                    }
                                } else {
                                    old[i].clone()
                                }
                            };
                            let mut used = [false; 3];
                            // If a channel is referenced more than once, clone it
                            // before moving out its samples.
                            if r_src == g_src || r_src == b_src || g_src == b_src {
                                img.components = vec![
                                    old[r_src].clone(),
                                    old[g_src].clone(),
                                    old[b_src].clone(),
                                ];
                            } else {
                                img.components = vec![
                                    take_or_clone(&mut old, r_src, &mut used),
                                    take_or_clone(&mut old, g_src, &mut used),
                                    take_or_clone(&mut old, b_src, &mut used),
                                ];
                            }
                        }
            Ok(img)
        }
    }
}

fn num_tiles_x(siz: &codestream::SizSegment) -> u32 {
    (siz.xsiz - siz.xtosiz).div_ceil(siz.xtsiz)
}

fn siz_tiles_y(siz: &codestream::SizSegment) -> u32 {
    (siz.ysiz - siz.ytosiz).div_ceil(siz.ytsiz)
}

/// Per-tile override state accumulated from tile-part headers.
///
/// Populated by `scan_tilepart_overrides` across every tile-part of a tile, in
/// tile-part-index order. Fields here take precedence over the main-header
/// equivalents during decode of this tile.
#[derive(Clone, Default, Debug)]
struct TileOverrides {
    cod: Option<CodSegment>,
    qcd: Option<QcdSegment>,
    /// Per-component COC overrides.
    ///
    /// Looked up by component index.
    coc: std::collections::HashMap<u16, CocOverride>,
    /// Per-component QCC overrides.
    qcc: std::collections::HashMap<u16, QcdSegment>,
    /// Per-component RGN maxshift values.
    rgn: std::collections::HashMap<u16, u8>,
    /// POC progression-order-change entries (see Annex A.6.4).
    poc: Vec<PocEntry>,
    /// PPT, the per-tile-part packed packet headers of Annex A.7.5.
    ///
    /// Each entry is `(Zppt, payload)`. When one or more PPT segments appear
    /// for a tile, packet headers come from the concatenation of all of them in
    /// Zppt order and the tile body contains only raw code-block bytes, so the
    /// same routing as main-header PPM but scoped per tile-part. Spec forbids
    /// mixing PPM and PPT for the same tile, and PPT wins here when present.
    ppt_chunks: Vec<(u8, Vec<u8>)>,
}

impl TileOverrides {
    /// Assemble the per-tile PPT buffer from accumulated chunks.
    ///
    /// Chunks are sorted by Zppt and concatenated. Returns `None` when no PPT
    /// has been seen for this tile.
    fn assemble_ppt(&self) -> Option<Vec<u8>> {
        if self.ppt_chunks.is_empty() {
            return None;
        }
        let mut sorted: Vec<&(u8, Vec<u8>)> = self.ppt_chunks.iter().collect();
        sorted.sort_by_key(|(z, _)| *z);
        let mut out = Vec::new();
        for (_, bytes) in sorted {
            out.extend_from_slice(bytes);
        }
        Some(out)
    }
}

/// Walk every marker segment in a tile-part header and fold any override
/// markers into `out`.
///
/// Segments this walk does not use are skipped by their declared length.
///
/// The `hdr` slice must span exactly the bytes strictly between the
/// SOT segment and the SOD marker, excluding the SOT and the SOD themselves.
fn scan_tilepart_overrides(hdr: &[u8], ncomp: usize, out: &mut TileOverrides) -> Result<()> {
    let wide_comp = ncomp >= 257;
    let mut i = 0usize;
    while i + 4 <= hdr.len() {
        let marker = u16::from_be_bytes([hdr[i], hdr[i + 1]]);
        let lmar = u16::from_be_bytes([hdr[i + 2], hdr[i + 3]]) as usize;
        if lmar < 2 || i + 2 + lmar > hdr.len() {
            break;
        }
        let content = &hdr[i + 4..i + 2 + lmar];
        match marker {
            crate::markers::COD => {
                out.cod = Some(codestream::parse_cod(content)?);
            }
            crate::markers::COC => {
                // Annex A.6.2: Ccoc is 1 or 2 bytes depending on ncomp.
                let (ccoc, rest) = if !wide_comp {
                    if content.is_empty() {
                        i += 2 + lmar;
                        continue;
                    }
                    (content[0] as u16, &content[1..])
                } else {
                    if content.len() < 2 {
                        i += 2 + lmar;
                        continue;
                    }
                    (u16::from_be_bytes([content[0], content[1]]), &content[2..])
                };
                out.coc.insert(ccoc, codestream::parse_coc(rest)?);
            }
            crate::markers::QCD => {
                out.qcd = Some(codestream::parse_qcd(content)?);
            }
            crate::markers::QCC => {
                // Annex A.6.5: Cqcc is 1 or 2 bytes depending on ncomp.
                let (cqcc, rest) = if !wide_comp {
                    if content.is_empty() {
                        i += 2 + lmar;
                        continue;
                    }
                    (content[0] as u16, &content[1..])
                } else {
                    if content.len() < 2 {
                        i += 2 + lmar;
                        continue;
                    }
                    (u16::from_be_bytes([content[0], content[1]]), &content[2..])
                };
                out.qcc.insert(cqcc, codestream::parse_qcd(rest)?);
            }
            crate::markers::RGN => {
                if !wide_comp && content.len() >= 3 {
                    let crgn = content[0] as u16;
                    let sprgn = content[2];
                    out.rgn.insert(crgn, sprgn);
                } else if wide_comp && content.len() >= 4 {
                    let crgn = u16::from_be_bytes([content[0], content[1]]);
                    let sprgn = content[3];
                    out.rgn.insert(crgn, sprgn);
                }
            }
            crate::markers::POC => {
                let entry_len: usize = if !wide_comp { 7 } else { 9 };
                let mut off = 0usize;
                while off + entry_len <= content.len() {
                    let e = codestream::parse_poc_entry(&content[off..off + entry_len], wide_comp);
                    out.poc.push(e);
                    off += entry_len;
                }
            }
            crate::markers::PPT if !content.is_empty() => {
                // Annex A.7.5: Zppt (1 byte) + Ippt payload.
                // Ippt is the concatenated packet-header byte stream
                // for this tile-part's portion of the tile's packets.
                let zppt = content[0];
                out.ppt_chunks.push((zppt, content[1..].to_vec()));
            }
            _ => {
                // PLT / COM / etc. - ignored here.
            }
        }
        i += 2 + lmar;
    }
    Ok(())
}

fn check_supported(header: &CodestreamHeader) -> Result<()> {
    let cod = header
        .cod
        .as_ref()
        .ok_or_else(|| DecodeError::Unsupported("missing COD segment".into()))?;
    if cod.progression_order > 4 {
        return Err(DecodeError::Unsupported(format!(
            "progression order {} (0=LRCP, 1=RLCP, 2=RPCL, 3=PCRL, 4=CPRL supported)",
            cod.progression_order
        )));
    }
    // All Part-1 code-block style bits are now supported:
    //   VSC (0x08), RESET (0x02), SEGSYM (0x20),
    //   LAZY (0x01), TERMALL (0x04), PTERM (0x10).
    // LAZY / TERMALL split the byte stream into per-pass segments;
    // the packet parser yields one `SegmentPart` per segment per
    // packet, and ebcot::decode_codeblock_segmented reinits the MQ
    // (or switches to RAW bit reads) at each boundary. PTERM is
    // advisory at decode time - the decoder silently accepts the
    // predictable-termination fill bits.
    let _ = cod.code_block_style;
    Ok(())
}

/// Decode one tile into the component sample grids.
///
/// `body` must be the concatenation of every tile-part body that belongs to
/// this tile (in tile-part order).
///
/// `cod` and `qcd` are the *effective* main segments for this tile
/// (main-header defaults, already replaced by tile-part overrides
/// when present). Tile-part per-component COC / QCC / RGN overrides
/// and POC entries arrive in `tile_overrides`.
///
/// With `defer_rct`, a tile that is the whole of its components returns
/// their last levels instead of writing them; with `part` too, a tile that
/// is a part of them does. With `planes`, a tile of irreversible components,
/// each the whole of its component, returns their samples unrounded.
#[allow(clippy::too_many_arguments)]
fn decode_tile<'b>(
    body: &[u8],
    header: &CodestreamHeader,
    cod: &CodSegment,
    qcd: &QcdSegment,
    tile_x: u32,
    tile_y: u32,
    comps: &mut [ImageComponent],
    tile_overrides: Option<&TileOverrides>,
    ppm_hdr: Option<&[u8]>,
    walker_scratch: &mut Vec<PackProgEntry>,
    defer_rct: bool,
    planes: bool,
    lazy_body: Option<&'b [u8]>,
    part: bool,
) -> Result<(bool, Vec<dwt::LevelRows53<'b>>, Vec<Vec<f32>>)> {
    let nl = cod.num_decomposition_levels as u32;
    let num_res = nl + 1;

    // Per-component coding-style overrides from COC. Precinct
    // geometry, code-block dims, and (later) style bits are taken
    // from COC if present - else fall back to COD. Tile-part COC
    // overrides (collected from this tile's tile-parts) take
    // precedence over main-header COC.
    let ncomp = header.siz.components.len();
    // One scratch struct reused across every codeblock in this tile.
    // The flag/mag vectors grow to the largest codeblock dimension
    // seen and then stay - subsequent blocks pay only a clear() +
    // resize().
    let mut tile_scratch = ebcot::TileScratch::take_pooled();
    // Scratch for materializing multi-part segments into a contiguous
    // slice when a LAZY / TERMALL segment spans multiple packets.
    // Single-part segments (the common case) reference `body` directly
    // with zero copy. Reused across every band / codeblock in the tile.
    let mut merge_scratch: Vec<u8> = Vec::new();
    let mut per_component: Vec<ComponentState> = Vec::with_capacity(ncomp);
    for c_idx in 0..ncomp {
        let tp_coc = tile_overrides.and_then(|o| o.coc.get(&(c_idx as u16)));
        let main_coc = header.coc.get(&(c_idx as u16));
        let comp_coc = tp_coc.or(main_coc);
        // Per-component NL and transform. COC's SPcoc may override
        // either. p0_05 exercises both: comp 1 has NL=3 (half the tile
        // default of 6) and comp 3 uses 5-3 reversible while the tile
        // default is 9-7 irreversible.
        let comp_nl: u32 = comp_coc
            .map(|c| c.num_decomposition_levels as u32)
            .unwrap_or(nl);
        let comp_num_res = comp_nl + 1;
        let comp_reversible: bool = comp_coc
            .map(|c| c.transform == 1)
            .unwrap_or(cod.reversible());
        let cblk_w_exp_cod = comp_coc
            .map(|c| c.code_block_width_exp as u32 + 2)
            .unwrap_or(cod.code_block_width_exp as u32 + 2);
        let cblk_h_exp_cod = comp_coc
            .map(|c| c.code_block_height_exp as u32 + 2)
            .unwrap_or(cod.code_block_height_exp as u32 + 2);
        let comp_cblksty: u32 = comp_coc
            .map(|c| c.code_block_style as u32)
            .unwrap_or(cod.code_block_style as u32);
        let precinct_exps_src: Option<&[u8]> = match comp_coc {
            Some(c) => c.precinct_sizes.as_deref(),
            None => cod.precinct_sizes.as_deref(),
        };
        let precinct_exps = precinct::precinct_exponents(precinct_exps_src, comp_num_res);
        let ctb = geometry::tile_component_box(&header.siz, c_idx, tile_x, tile_y);
        let mut res_states: Vec<ResolutionState> = Vec::with_capacity(comp_num_res as usize);
        for r in 0..comp_num_res {
            let subbands: &[Orientation] =
                if r == 0 { &[Orientation::Ll] } else { &[Orientation::Hl, Orientation::Lh, Orientation::Hh] };
            let res_box = geometry::resolution_box(ctb, comp_nl, r);
            let prec = precinct::resolution_precincts(
                res_box,
                r,
                precinct_exps[r as usize],
                cblk_w_exp_cod,
                cblk_h_exp_cod,
            );
            // Build per-band state (full-band code-block grid and
            // flat state arrays).
            let mut bands: Vec<BandState> = Vec::with_capacity(subbands.len());
            for o in subbands {
                let sb_box = geometry::subband_box(ctb, comp_nl, r, *o);
                let (nbx_total, nby_total) =
                    precinct::band_codeblock_grid(sb_box, prec.cblk_x_exp, prec.cblk_y_exp);
                let total_blocks = (nbx_total * nby_total) as usize;
                bands.push(BandState {
                    orientation: *o,
                    sb_box,
                    nbx_total,
                    nby_total,
                    blocks: vec![BlockEntry::default(); total_blocks],
                    // Made for the blocks to be written into when the tile's
                    // blocks are decoded together; a band decoded a row of
                    // blocks at a time never has one.
                    coeffs: Vec::new(),
                });
            }
            // Build per-precinct per-band sub-grids + tag trees.
            let total_precincts = (prec.pw * prec.ph) as usize;
            let mut precincts: Vec<PrecinctState> = Vec::with_capacity(total_precincts);
            for pidx in 0..total_precincts as u32 {
                let px = pidx % prec.pw;
                let py = pidx / prec.pw;
                let mut prec_bands: smallvec::SmallVec<[PrecinctBandState; 3]> = smallvec::SmallVec::new();
                for band in &bands {
                    let ext = precinct::precinct_band_extent(prec, px, py, band.sb_box);
                    let inclusion_tree = TagTree::new(ext.cw.max(1), ext.ch.max(1));
                    let zerobp_tree = TagTree::new(ext.cw.max(1), ext.ch.max(1));
                    prec_bands.push(PrecinctBandState {
                        cblk_bx_start: ext.cblk_bx_start,
                        cblk_by_start: ext.cblk_by_start,
                        cw: ext.cw,
                        ch: ext.ch,
                        inclusion_tree,
                        zerobp_tree,
                    });
                }
                precincts.push(PrecinctState { bands: prec_bands });
            }
            res_states.push(ResolutionState {
                bands,
                precincts,
                pw: prec.pw,
                ph: prec.ph,
                cblk_x_exp: prec.cblk_x_exp,
                cblk_y_exp: prec.cblk_y_exp,
                cblksty: comp_cblksty,
                ppx: prec.exp.ppx as u32,
                ppy: prec.exp.ppy as u32,
                tl_prc_x: prec.tl_prc_x,
                tl_prc_y: prec.tl_prc_y,
            });
        }
        per_component.push(ComponentState {
            ctb,
            resolutions: res_states,
            nl: comp_nl,
            reversible: comp_reversible,
        });
    }

    // ---------- Packet iteration (progression orders LRCP..CPRL) --
    let num_layers = cod.num_layers as usize;
    let mut br = BitReader::new(body);
    // For each progression we iterate the 4-tuple (layer, res,
    // comp, precinct) in a different canonical order. The inner
    // call always `decode_one_packet(&mut br, body, layer, p_idx,
    // &mut per_component[c_idx].resolutions[r])`.
    //
    // Precincts are indexed as `py * pw + px` within a resolution;
    // for RPCL / PCRL / CPRL the spec (Annex B.12) walks them in
    // position order on the reference grid rather than flat index.
    // This implementation flattens them per-resolution, which is
    // correct whenever the precinct grid matches across components
    // (always the case when components are not chroma-subsampled).
    let use_sop = (cod.scod & 0x02) != 0;
    let use_eph = (cod.scod & 0x04) != 0;
    // POC override: tile-part POC entries take precedence over
    // main-header POC. If multiple entries exist they define a
    // SEQUENCE of sub-progressions; `decode_all_packets` walks each
    // in turn, deduping against already-emitted packets so the same
    // (layer, res, comp, precno) is never decoded twice.
    //
    // This covers the multi-tile-part tile where each tile-part
    // carries its own POC describing its share of the packet space
    // (e.g. p0_07 tile 0: part 0 POC R[0,3), part 1 POC R[0,4) - the
    // union partitions into R[0,3) for part 0 and R[3,4) for part 1).
    let effective_pocs: Vec<PocEntry> = if let Some(ov) = tile_overrides {
        if !ov.poc.is_empty() {
            ov.poc.clone()
        } else {
            header.poc.clone()
        }
    } else {
        header.poc.clone()
    };
    // Separate header/body readers when PPM supplies out-of-band
    // packet headers. Without PPM both readers alias the same stream
    // via the single `br` cursor - dispatched via the `None` arm.
    let ppm_bytes = ppm_hdr.unwrap_or(&[]);
    let mut ppm_br_storage = if ppm_hdr.is_some() {
        Some(BitReader::new(ppm_bytes))
    } else {
        None
    };
    decode_all_packets(
        &mut br,
        body,
        ppm_br_storage.as_mut(),
        ppm_bytes,
        cod.progression_order,
        num_layers,
        num_res as usize,
        ncomp,
        &mut per_component,
        use_sop,
        use_eph,
        &header.siz,
        &effective_pocs,
        tile_x,
        tile_y,
        walker_scratch,
    )?;

    // ---------- Tier-1 decode per code-block ----------------------
    // Each band's bit-plane count, in decode order. The walk stops at the
    // first invalid component or band; the bands before it still decode, and
    // the error is returned after them.
    let mut plan: Vec<BandPlan> = Vec::new();
    let mut invalid: Option<DecodeError> = None;
    'plan: for c_idx in 0..ncomp {
        // Per-component QCC: tile-part override first, then main
        // header QCC, then main / tile-part QCD.
        let comp_qcd = tile_overrides
            .and_then(|o| o.qcc.get(&(c_idx as u16)))
            .or_else(|| header.qcc.get(&(c_idx as u16)))
            .unwrap_or(qcd);
        let guard_bits = ((comp_qcd.sqcd >> 5) & 0x07) as u32;
        // Per-component RGN maxshift: tile-part override first, then
        // main header, else 0 (no ROI).
        let roishift = tile_overrides
            .and_then(|o| o.rgn.get(&(c_idx as u16)).copied())
            .or_else(|| header.rgn.get(&(c_idx as u16)).copied())
            .unwrap_or(0) as u32;
        // `SPrgn` is a byte, so a crafted RGN can ask for a shift of up to 255.
        // It is used below both as `1u32 << roishift` and as a right-shift
        // amount; either overflows 32 bits past 31, which panics in debug and
        // silently wraps the shift amount in release.
        if roishift > 31 {
            invalid = Some(DecodeError::OutOfRange(format!(
                "component {c_idx}: RGN ROI shift {roishift} exceeds 31"
            )));
            break 'plan;
        }
        for (r, res) in per_component[c_idx].resolutions.iter().enumerate() {
            for (b, band) in res.bands.iter().enumerate() {
                let sb_num = subband_index(r, band.orientation);
                let step_packed = step_packed(comp_qcd, sb_num);
                let epsilon = StepParams::from_packed(step_packed).epsilon as u32;
                let sb_mb = guard_bits + epsilon.saturating_sub(1) + roishift;
                // Tier-1 forms bit-plane masks as `1u32 << bit_plane` for
                // `bit_plane < sb_mb`. Guard bits (<= 7) plus epsilon (<= 31)
                // plus the ROI shift can exceed the width of that mask; the
                // coefficients are i32, so 31 planes is the most that can ever
                // carry information, and 30 on the irreversible path, whose
                // coefficients carry a half step below the last plane.
                let reversible = per_component[c_idx].reversible;
                let limit = if reversible { 31 } else { 30 };
                if sb_mb > limit {
                    invalid = Some(DecodeError::OutOfRange(format!(
                        "component {c_idx} resolution {r}: {sb_mb} magnitude bit-planes \
                         (guard {guard_bits} + epsilon {epsilon} + ROI shift {roishift}) \
                         exceed the {limit} an i32 coefficient can hold"
                    )));
                    break 'plan;
                }
                plan.push(BandPlan { c_idx, r, b, sb_mb, roishift, reversible });
            }
        }
    }
    // With the RCT and level shift deferred, a single tile of one or three
    // 5-3 components, each the whole of its component, leaves each
    // component's last level for the caller to run a row at a time into its
    // output, so no component's samples are ever held whole. (A component of
    // no samples, which subsampling can leave a thin image, has no level.)
    let to_last = defer_rct
        && (ncomp == 1 || ncomp == 3)
        && per_component.iter().zip(comps.iter()).enumerate().all(|(c_idx, (state, comp))| {
            let xorig = header.siz.xosiz.div_ceil(header.siz.components[c_idx].xrsiz as u32);
            let yorig = header.siz.yosiz.div_ceil(header.siz.components[c_idx].yrsiz as u32);
            let whole = state.ctb.tcx0 == xorig
                && state.ctb.tcy0 == yorig
                && state.ctb.width() == comp.width
                && state.ctb.height() == comp.height;
            state.reversible
                && state.nl >= 1
                && state.ctb.width() > 0
                && state.ctb.height() > 0
                && comp.samples.is_empty()
                && (whole || part)
                && (1..=state.nl).all(|r| level_shape(state.ctb, state.nl, r).is_some())
        });
    // A part of its components that cannot leave its levels is handed back
    // before any block is decoded: the caller decodes the codestream the
    // other way, from the start.
    if part && !to_last {
        tile_scratch.return_pooled();
        return Ok((false, Vec::new(), Vec::new()));
    }
    // With one thread, and the tile's body borrowed for as long as the levels
    // live, every band is decoded a row of code-blocks at a time as the
    // output reaches it, so no band is held whole either.
    if let Some(body) = lazy_body
        && to_last
        && invalid.is_none()
        && t1_threads() == 1
        && plan_is_every_band_once(&per_component, &plan)
    {
        let mct = cod.mct == 1 && ncomp >= 3;
        let levels: Option<Vec<dwt::LevelRows53>> = per_component
            .into_iter()
            .enumerate()
            .map(|(c_idx, comp)| lazy_levels(comp, c_idx, &plan, body))
            .collect();
        if let Some(levels) = levels {
            let same = |f: fn(&dwt::LevelRows53) -> usize| levels.iter().all(|l| f(l) == f(&levels[0]));
            if !mct || (same(|l| l.w) && same(|l| l.h)) {
                tile_scratch.return_pooled();
                #[cfg(test)]
                crate::recycle::LAZY_BUILT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // The RCT, as the transform below would choose it.
                return Ok((mct, levels, Vec::new()));
            }
        }
        tile_scratch.return_pooled();
        return Err(DecodeError::Unsupported(
            "a multiple component transform over components of different sizes or wavelets".into(),
        ));
    }
    // Each band gets its buffer, which the blocks are written into: zeroed,
    // or for an HT band, whose blocks write every sample, as it comes.
    for comp in per_component.iter_mut() {
        for res in comp.resolutions.iter_mut() {
            for band in res.bands.iter_mut() {
                let n = (band.sb_box.width() * band.sb_box.height()) as usize;
                band.coeffs = band_buffer(res.cblksty, n);
            }
        }
    }
    // Each planned band's zeroed coefficients become the buffer its blocks
    // are written into, so they are zeroed once.
    let outs: Vec<Vec<i32>> = plan
        .iter()
        .map(|p| std::mem::take(&mut per_component[p.c_idx].resolutions[p.r].bands[p.b].coeffs))
        .collect();
    let decoded = decode_tile_blocks(
        &per_component,
        &plan,
        body,
        &mut tile_scratch,
        &mut merge_scratch,
        outs,
    );
    tile_scratch.return_pooled();
    let decoded = decoded?;
    for (p, coeffs) in plan.iter().zip(decoded) {
        per_component[p.c_idx].resolutions[p.r].bands[p.b].coeffs = coeffs;
    }
    if let Some(e) = invalid {
        return Err(e);
    }


    // ---------- Dequantize + inverse DWT synthesis ----------------
    // We materialise each component's reconstructed tile region as an
    // owned buffer (f32 for 9-7, i32 for 5-3) before any write-back.
    // This lets us apply the per-tile MCT (RCT / ICT) in the native
    // precision, with `lrintf` running exactly once, after ICT. Rounding
    // per component *before* the MCT as well would double-round the lossy
    // MCT=1 path and shift results by 1 ULP.
    let mut comp_f32: Vec<Vec<f32>> = vec![Vec::new(); ncomp];
    let mut comp_i32: Vec<Vec<i32>> = vec![Vec::new(); ncomp];
    let mut comp_last: Vec<Option<dwt::LevelRows53>> = (0..ncomp).map(|_| None).collect();
    // A component's subbands and its samples are its own, so the components
    // are synthesised on whichever threads take them.
    let synthesis: Vec<_> = per_component
        .iter_mut()
        .zip(comp_f32.iter_mut().zip(comp_i32.iter_mut()).zip(comp_last.iter_mut()))
        .map(std::sync::Mutex::new)
        .collect();
    let depths: Vec<u32> = comps.iter().map(|c| u32::from(c.bit_depth)).collect();
    petunia_kernels::pool::for_units(ncomp, t1_threads(), |c_idx| {
        let mut own = synthesis[c_idx].lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (comp_state, ((out_f32, out_i32), out_last)) = &mut *own;
        let ctb = comp_state.ctb;
        let comp_nl = comp_state.nl;
        let comp_reversible = comp_state.reversible;
        let bit_depth = depths[c_idx];
        let comp_qcd = tile_overrides
            .and_then(|o| o.qcc.get(&(c_idx as u16)))
            .or_else(|| header.qcc.get(&(c_idx as u16)))
            .unwrap_or(qcd);
        if comp_reversible && to_last {
            match reversible_to_last(&mut comp_state.resolutions, comp_nl, ctb) {
                Ok(rows) => **out_last = Some(rows),
                Err(samples) => **out_i32 = samples,
            }
        } else if comp_reversible {
            **out_i32 = reconstruct_reversible(&mut comp_state.resolutions, comp_nl, ctb);
        } else {
            // HT code-blocks place their own reconstruction mid-points in whole
            // steps, where MQ code-blocks arrive in half steps. (HTONLY
            // codestreams signal this in the main-header COD code-block style
            // bit 6.)
            let ht = comp_state.resolutions.first().is_some_and(|r| r.cblksty & 0x40 != 0);
            **out_f32 = reconstruct_irreversible(
                &mut comp_state.resolutions,
                comp_nl,
                ctb,
                comp_qcd,
                bit_depth,
                c_idx,
                ht,
            );
        }
    });
    drop(synthesis);
    if to_last {
        let same = |a: usize, b: usize, c: usize| a == b && a == c;
        let fits = |l: &[Option<dwt::LevelRows53>]| match l {
            [Some(a), Some(b), Some(c)] => same(a.w, b.w, c.w) && same(a.h, b.h, c.h),
            _ => false,
        };
        let mct = cod.mct == 1 && ncomp >= 3;
        if comp_last.iter().all(Option::is_some) && (!mct || fits(&comp_last)) {
            for comp in per_component {
                for res in comp.resolutions {
                    for band in res.bands {
                        crate::recycle::give(band.coeffs);
                    }
                }
            }
            // The RCT, as the transform below would choose it.
            return Ok((mct, comp_last.into_iter().flatten().collect(), Vec::new()));
        }
        // A component left whole after all: every one is finished here.
        for (last, out) in comp_last.iter_mut().zip(comp_i32.iter_mut()) {
            if let Some(rows) = last.take() {
                *out = rows.into_level()?;
            }
        }
    }

    // Per-tile MCT. Standard requires components 0, 1, 2 to share tile
    // dimensions AND transform when MCT is in effect. `COD.mct` says that
    // there is one, and the wavelet those components take, from the COD or
    // each from a COC of its own, says which: the RCT with the 5-3 and the ICT
    // with the 9-7 (Annex G.2).
    let tile_reversible = per_component[0].reversible;
    let mct_applied = cod.mct == 1 && ncomp >= 3;
    if mct_applied {
        // The transform takes its three components sample by sample. A
        // codestream that subsamples one of them, or gives one another
        // wavelet through a COC, has none to take.
        let same = |a: usize, b: usize, c: usize| a == b && a == c;
        let one_wavelet = per_component[..3].iter().all(|c| c.reversible == tile_reversible);
        let one_size = if tile_reversible {
            same(comp_i32[0].len(), comp_i32[1].len(), comp_i32[2].len())
        } else {
            same(comp_f32[0].len(), comp_f32[1].len(), comp_f32[2].len())
        };
        if !(one_wavelet && one_size) {
            return Err(DecodeError::Unsupported(
                "a multiple component transform over components of different sizes or wavelets".into(),
            ));
        }
        if tile_reversible {
            if !defer_rct {
                let (a, rest) = comp_i32.split_first_mut().unwrap();
                let (b, rest) = rest.split_first_mut().unwrap();
                let (c, _) = rest.split_first_mut().unwrap();
                color::rct_inverse_planar(a, b, c);
            }
        } else {
            let (a, rest) = comp_f32.split_first_mut().unwrap();
            let (b, rest) = rest.split_first_mut().unwrap();
            let (c, _) = rest.split_first_mut().unwrap();
            color::ict_inverse_planar(a, b, c);
        }
    }

    // With the level shift deferred, a single tile of irreversible components,
    // each the whole of its component, leaves its samples unrounded for the
    // caller to round in its own pass.
    let keep_planes = planes
        && !part
        && (ncomp == 1 || ncomp == 3)
        && comps.iter().enumerate().all(|(c_idx, comp)| {
            let xorig = header.siz.xosiz.div_ceil(header.siz.components[c_idx].xrsiz as u32);
            let yorig = header.siz.yosiz.div_ceil(header.siz.components[c_idx].yrsiz as u32);
            let ctb = per_component[c_idx].ctb;
            !per_component[c_idx].reversible
                && tile_is_component(
                    comp,
                    ctb.tcx0.saturating_sub(xorig) as usize,
                    ctb.tcy0.saturating_sub(yorig) as usize,
                    ctb.width() as usize,
                    ctb.height() as usize,
                    comp_f32[c_idx].len(),
                )
        });
    if keep_planes {
        let planes = comp_f32.iter_mut().map(std::mem::take).collect();
        for comp in per_component {
            for res in comp.resolutions {
                for band in res.bands {
                    crate::recycle::give(band.coeffs);
                }
            }
        }
        return Ok((false, Vec::new(), planes));
    }

    // Each component rounds and writes its own samples.
    let written: Vec<_> = comps
        .iter_mut()
        .zip(comp_f32.iter_mut().zip(comp_i32.iter_mut()))
        .map(std::sync::Mutex::new)
        .collect();
    petunia_kernels::pool::for_units(ncomp.min(written.len()), t1_threads(), |c_idx| {
        let mut own = written[c_idx].lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (comp, (from_f32, from_i32)) = &mut *own;
        let ctb = per_component[c_idx].ctb;
        let comp_reversible = per_component[c_idx].reversible;
        let xorig = header
            .siz
            .xosiz
            .div_ceil(header.siz.components[c_idx].xrsiz as u32);
        let yorig = header
            .siz
            .yosiz
            .div_ceil(header.siz.components[c_idx].yrsiz as u32);
        if comp_reversible {
            let samples = std::mem::take(&mut **from_i32);
            write_back_to_component(comp, ctb, xorig, yorig, samples);
        } else {
            let samples = std::mem::take(&mut **from_f32);
            write_back_to_component_f32(comp, ctb, xorig, yorig, samples);
        }
    });
    drop(written);
    for comp in per_component {
        for res in comp.resolutions {
            for band in res.bands {
                crate::recycle::give(band.coeffs);
            }
        }
    }

    Ok((defer_rct && mct_applied && tile_reversible, Vec::new(), Vec::new()))
}

// -------- Per-tile state -------------------------------------------

struct ComponentState {
    ctb: ComponentTileBox,
    resolutions: Vec<ResolutionState>,
    /// Number of decomposition levels for this component.
    ///
    /// Usually equals the tile's COD `num_decomposition_levels`, but a COC
    /// override (main-header or tile-part) can reduce it per-component.
    /// `resolutions.len() == nl + 1` always.
    nl: u32,
    /// `true` if this component uses the 5-3 reversible wavelet, `false` for
    /// 9-7 irreversible.
    ///
    /// Default from tile COD; overridable per-component via COC (seen on p0_05
    /// where component 3 uses 5-3 while the tile default is 9-7).
    reversible: bool,
}

struct ResolutionState {
    bands: Vec<BandState>,
    precincts: Vec<PrecinctState>,
    pw: u32,
    ph: u32,
    cblk_x_exp: u32,
    cblk_y_exp: u32,
    /// Code-block style bits in effect for this (component, resolution).
    ///
    /// Normally inherited from COD; may be overridden per-component via COC.
    /// Governs LAZY / TERMALL / PTERM segment handling during packet parsing +
    /// Tier-1 decode.
    cblksty: u32,
    /// Precinct exponents (`PPx`, `PPy`) in effect at this resolution.
    ///
    /// Needed by the PCRL / RPCL / CPRL walkers to compute each precinct's
    /// reference-grid top-left for the spatial sort.
    ppx: u32,
    ppy: u32,
    /// Top-left of the precinct grid in resolution-r coordinates (Annex B.6).
    tl_prc_x: i64,
    tl_prc_y: i64,
}

struct BandState {
    orientation: Orientation,
    sb_box: ResolutionBox,
    /// Total code-block grid width / height for the whole band.
    nbx_total: u32,
    nby_total: u32,
    /// Flat per-block state keyed by (by_total * nbx_total + bx_total).
    blocks: Vec<BlockEntry>,
    coeffs: Vec<i32>,
}

/// One code-block's packet-header state and its segments, kept together so
/// that a band makes one allocation for its blocks.
#[derive(Clone, Default)]
struct BlockEntry {
    state: CodeblockLayerState,
    /// The block's segment entries.
    ///
    /// Each segment references its raw bytes directly by body offset ranges (no
    /// copy); see `SegInfo::parts`. For default-style blocks (no LAZY /
    /// TERMALL) this is always length 1, one segment covering all accumulated
    /// passes. For LAZY / TERMALL, each entry covers one MQ / RAW segment with
    /// its own byte length and pass count.
    segs: smallvec::SmallVec<[SegInfo; 1]>,
}

#[derive(Clone, Default, Debug)]
struct SegInfo {
    /// Non-overlapping half-open byte ranges into the current tile body that
    /// together form this segment.
    ///
    /// The common case is one part. Multi-part occurs when a LAZY or TERMALL
/// segment
    /// is continued across packets, since those contributions are at different
/// body
    /// offsets but belong to the same MQ / RAW segment.
    parts: smallvec::SmallVec<[(u32, u32); 2]>,
    /// Total bytes in this segment, summed across every `parts` entry.
    byte_len: u32,
    /// Total passes in this segment.
    passes: u32,
    /// `true` when this segment is raw-coded (LAZY bypass).
    is_raw: bool,
}

struct PrecinctState {
    /// One entry per band at this resolution.
    ///
    /// For `r == 0` length is 1 (LL), and for `r > 0` length is 3 (HL, LH,
    /// HH), matching the subband order the packet header expects. Held in
    /// place, as there are at most three.
    bands: smallvec::SmallVec<[PrecinctBandState; 3]>,
}

struct PrecinctBandState {
    /// Origin of the precinct's code-block sub-grid inside the band's
    /// flat code-block array.
    cblk_bx_start: u32,
    cblk_by_start: u32,
    /// Size of that sub-grid.
    cw: u32,
    ch: u32,
    /// Tag trees are scoped to THIS precinct's code-block sub-grid.
    inclusion_tree: TagTree,
    zerobp_tree: TagTree,
}

// -------- Packet decode ---------------------------------------------

/// Drive the progression-order loop.
///
/// The packet order in the codestream must match the loop order below exactly,
/// because any mismatch desyncs the bit reader. One entry is one packet's
/// emission point for the spatial progression orders (RPCL / PCRL / CPRL).
/// `offset_x` and `offset_y` are the precinct's top-left offset from the tile
/// origin in reference-grid units.
#[derive(Debug, Clone, Copy)]
struct PackProgEntry {
    offset_x: u64,
    offset_y: u64,
    c_idx: usize,
    r: usize,
    precno: usize,
}

#[allow(clippy::too_many_arguments)]
/// One sub-progression to walk.
///
/// For codestreams without POC markers, this is a synthetic entry covering the
/// entire (L, R, C) space with the COD progression order. With POC, one entry
/// per POC line, each carrying its own (RS, RE, CS, CE, LS, LE) bounds and
/// Ppoc.
///
/// Semantics across multiple entries hold that each (layer, res, comp, precno)
/// packet is decoded EXACTLY ONCE. Later entries whose iteration
/// covers an already-emitted tuple silently skip it. The bit reader
/// advances only on actual decode, so the sequence matches encoder
/// output where each tile-part's body contains only its share.
#[derive(Clone, Debug)]
struct SubProg {
    rs: usize,
    re: usize,
    cs: usize,
    ce: usize,
    ls: usize,
    le: usize,
    prog: u8,
}

#[allow(clippy::too_many_arguments)]
fn decode_all_packets(
    br: &mut BitReader<'_>,
    body: &[u8],
    mut ppm_br: Option<&mut BitReader<'_>>,
    ppm_bytes: &[u8],
    default_progression: u8,
    num_layers: usize,
    num_res: usize,
    ncomp: usize,
    per_component: &mut [ComponentState],
    use_sop: bool,
    use_eph: bool,
    siz: &codestream::SizSegment,
    poc_entries: &[PocEntry],
    tile_x: u32,
    tile_y: u32,
    walker_scratch: &mut Vec<PackProgEntry>,
) -> Result<()> {
    let subs: Vec<SubProg> = if poc_entries.is_empty() {
        vec![SubProg {
            rs: 0,
            re: num_res,
            cs: 0,
            ce: ncomp,
            ls: 0,
            le: num_layers,
            prog: default_progression,
        }]
    } else {
        poc_entries
            .iter()
            .map(|p| SubProg {
                rs: p.rs as usize,
                re: (p.re as usize).min(num_res),
                cs: p.cs as usize,
                ce: (p.ce as usize).min(ncomp),
                ls: 0,
                le: (p.lye as usize).min(num_layers),
                prog: p.ppoc,
            })
            .collect()
    };

    // Only allocate the packet dedup set when multiple POC sub-progressions
    // can overlap; single-progression tiles visit every packet once by
    // construction.
    let mut decoded_storage: Option<std::collections::HashSet<(u32, u32, u32, u32)>> =
        (subs.len() > 1).then(std::collections::HashSet::new);
    let mut part_scratch: Vec<(usize, usize, packet::SegmentPart)> = Vec::new();

    for sub in &subs {
        walk_sub(
            br,
            body,
            ppm_br.as_deref_mut(),
            ppm_bytes,
            sub,
            per_component,
            use_sop,
            use_eph,
            siz,
            decoded_storage.as_mut(),
            tile_x,
            tile_y,
            walker_scratch,
            &mut part_scratch,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn walk_sub(
    br: &mut BitReader<'_>,
    body: &[u8],
    mut ppm_br: Option<&mut BitReader<'_>>,
    ppm_bytes: &[u8],
    sub: &SubProg,
    per_component: &mut [ComponentState],
    use_sop: bool,
    use_eph: bool,
    siz: &codestream::SizSegment,
    mut decoded: Option<&mut std::collections::HashSet<(u32, u32, u32, u32)>>,
    tile_x: u32,
    tile_y: u32,
    entries: &mut Vec<PackProgEntry>,
    part_scratch: &mut Vec<(usize, usize, packet::SegmentPart)>,
) -> Result<()> {
    match sub.prog {
        0 => {
            // LRCP. Per-component resolution count (comp.resolutions.len())
            // may be smaller than sub.re when a COC shrinks a component's
            // NL - skip out-of-range r for that component only.
            for layer in sub.ls..sub.le {
                for r in sub.rs..sub.re {
                    for c_idx in sub.cs..sub.ce {
                        if r >= per_component[c_idx].resolutions.len() {
                            continue;
                        }
                        walk_precincts(
                            br,
                            body,
                            ppm_br.as_deref_mut(),
                            ppm_bytes,
                            layer,
                            c_idx,
                            r,
                            per_component,
                            use_sop,
                            use_eph,
                            decoded.as_deref_mut(),
                            part_scratch,
                        )?;
                    }
                }
            }
        }
        1 => {
            // RLCP
            for r in sub.rs..sub.re {
                for layer in sub.ls..sub.le {
                    for c_idx in sub.cs..sub.ce {
                        if r >= per_component[c_idx].resolutions.len() {
                            continue;
                        }
                        walk_precincts(
                            br,
                            body,
                            ppm_br.as_deref_mut(),
                            ppm_bytes,
                            layer,
                            c_idx,
                            r,
                            per_component,
                            use_sop,
                            use_eph,
                            decoded.as_deref_mut(),
                            part_scratch,
                        )?;
                    }
                }
            }
        }
        2..=4 => {
            // RPCL / PCRL / CPRL - sort-based spatial walker. Use
            // per-component NL (may differ from `nl` via COC override)
            // for the levelno that scales precincts onto the reference
            // grid.
            // Reference-grid top-left of this tile. Used to clip the
            // first precinct's emit position back to the tile origin
            // when the precinct grid falls before `tx0_ref` (the Annex
            // B.12.1 tile-start special case).
            // Must match `tile_component_box`'s clipping against the
            // image origin (xosiz / yosiz) - tiles whose nominal
            // XTOsiz+k*XTsiz falls before the image box use the image
            // origin as their effective tile origin.
            let tx0_ref =
                ((siz.xtosiz as u64) + (tile_x as u64) * (siz.xtsiz as u64)).max(siz.xosiz as u64);
            let ty0_ref =
                ((siz.ytosiz as u64) + (tile_y as u64) * (siz.ytsiz as u64)).max(siz.yosiz as u64);

            entries.clear();
            for c_idx in sub.cs..sub.ce {
                let comp = &per_component[c_idx];
                let xrsiz = siz.components[c_idx].xrsiz as u64;
                let yrsiz = siz.components[c_idx].yrsiz as u64;
                let comp_nl = comp.nl;
                for r in sub.rs..sub.re {
                    if r >= comp.resolutions.len() {
                        continue;
                    }
                    let res = &comp.resolutions[r];
                    if res.pw == 0 || res.ph == 0 {
                        continue;
                    }
                    let levelno = comp_nl - r as u32;
                    // Reference-grid position of precinct (px, py) of
                    // this (c, r). For px=0 (first precinct), clip to
                    // `tx0_ref` because the precinct grid may start
                    // BEFORE the tile origin (tile not aligned to the
                    // precinct grid). Likewise py=0 vs `ty0_ref`.
                    // Annex B.12.1 emits the first precinct at the tile
                    // origin even when it is not grid-aligned, so the sort
                    // order must apply the same clipping.
                    let step_x_ref = xrsiz * (1u64 << (res.ppx + levelno));
                    let step_y_ref = yrsiz * (1u64 << (res.ppy + levelno));
                    let grid_tl_x_ref = (res.tl_prc_x as u64) * xrsiz * (1u64 << levelno);
                    let grid_tl_y_ref = (res.tl_prc_y as u64) * yrsiz * (1u64 << levelno);
                    for py in 0..res.ph {
                        for px in 0..res.pw {
                            let precno = (py * res.pw + px) as usize;
                            let grid_x = grid_tl_x_ref + (px as u64) * step_x_ref;
                            let grid_y = grid_tl_y_ref + (py as u64) * step_y_ref;
                            let offset_x = if px == 0 { grid_x.max(tx0_ref) } else { grid_x };
                            let offset_y = if py == 0 { grid_y.max(ty0_ref) } else { grid_y };
                            entries.push(PackProgEntry {
                                offset_x,
                                offset_y,
                                c_idx,
                                r,
                                precno,
                            });
                        }
                    }
                }
            }
            match sub.prog {
                2 => entries.sort_by_key(|e| (e.r, e.offset_y, e.offset_x, e.c_idx)),
                3 => entries.sort_by_key(|e| (e.offset_y, e.offset_x, e.c_idx, e.r)),
                4 => entries.sort_by_key(|e| (e.c_idx, e.offset_y, e.offset_x, e.r)),
                _ => unreachable!(),
            }
            for entry in entries.iter().copied() {
                for layer in sub.ls..sub.le {
                    if let Some(ref mut set) = decoded {
                        let key = (
                            layer as u32,
                            entry.r as u32,
                            entry.c_idx as u32,
                            entry.precno as u32,
                        );
                        if !set.insert(key) {
                            continue;
                        }
                    }
                    let res = &mut per_component[entry.c_idx].resolutions[entry.r];
                    decode_one_packet(
                        br,
                        body,
                        ppm_br.as_deref_mut(),
                        ppm_bytes,
                        layer,
                        entry.precno,
                        res,
                        use_sop,
                        use_eph,
                        part_scratch,
                    )?;
                }
            }
        }
        _ => {
            return Err(DecodeError::Unsupported(format!(
                "progression order {} not handled",
                sub.prog
            )));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn walk_precincts(
    br: &mut BitReader<'_>,
    body: &[u8],
    mut ppm_br: Option<&mut BitReader<'_>>,
    ppm_bytes: &[u8],
    layer: usize,
    c_idx: usize,
    r: usize,
    per_component: &mut [ComponentState],
    use_sop: bool,
    use_eph: bool,
    mut decoded: Option<&mut std::collections::HashSet<(u32, u32, u32, u32)>>,
    part_scratch: &mut Vec<(usize, usize, packet::SegmentPart)>,
) -> Result<()> {
    let total = {
        let res = &per_component[c_idx].resolutions[r];
        (res.pw * res.ph) as usize
    };
    for p_idx in 0..total {
        if let Some(ref mut set) = decoded {
            let key = (layer as u32, r as u32, c_idx as u32, p_idx as u32);
            if !set.insert(key) {
                continue;
            }
        }
        let res = &mut per_component[c_idx].resolutions[r];
        decode_one_packet(
            br,
            body,
            ppm_br.as_deref_mut(),
            ppm_bytes,
            layer,
            p_idx,
            res,
            use_sop,
            use_eph,
            part_scratch,
        )?;
    }
    Ok(())
}

/// Skip over an optional SOP marker at the current byte position.
///
/// Per spec B.10.5, SOP is `0xFF91` plus `Lsop` (4, 2 bytes) plus `Nsop`
/// (2 bytes), total 6
/// bytes. Always emitted by encoder when scod bit 1 is set.
fn maybe_skip_sop(br: &mut BitReader<'_>, body: &[u8]) {
    let pos = br.byte_pos();
    if pos + 2 <= body.len() && body[pos] == 0xFF && body[pos + 1] == 0x91 {
        // Skip the full 6 bytes of SOP segment.
        let _ = br.advance_bytes(6);
    }
}

/// Skip over an optional EPH marker at the current byte position.
///
/// Per spec B.10.5, EPH is `0xFF92` with no length. It is emitted after each
/// packet header when
/// scod bit 2 is set.
fn maybe_skip_eph(br: &mut BitReader<'_>, body: &[u8]) {
    let pos = br.byte_pos();
    if pos + 2 <= body.len() && body[pos] == 0xFF && body[pos + 1] == 0x92 {
        let _ = br.advance_bytes(2);
    }
}

#[allow(clippy::too_many_arguments)]
fn read_packet_header_in_place(
    hdr_br: &mut BitReader<'_>,
    layer: usize,
    precinct_idx: usize,
    res: &mut ResolutionState,
    part_scratch: &mut Vec<(usize, usize, packet::SegmentPart)>,
) -> Result<bool> {
    let empty_flag = hdr_br.read_bit()?;
    if empty_flag == 0 {
        hdr_br.align_to_byte();
        return Ok(true);
    }
    let cblksty = res.cblksty;
    let precinct = &mut res.precincts[precinct_idx];
    for (band_idx, (band, pb)) in
        res.bands.iter_mut().zip(precinct.bands.iter_mut()).enumerate()
    {
        let nbx = band.nbx_total;
        let bx0 = pb.cblk_bx_start;
        let by0 = pb.cblk_by_start;
        let cw = pb.cw;
        let ch = pb.ch;
        for by in 0..ch {
            let row_base = (by0 + by) * nbx + bx0;
            for bx in 0..cw {
                let g_idx = (row_base + bx) as usize;
                packet::decode_block_header_in_place(
                    hdr_br,
                    &mut band.blocks[g_idx].state,
                    &mut pb.inclusion_tree,
                    &mut pb.zerobp_tree,
                    bx,
                    by,
                    layer,
                    cblksty,
                    |part| part_scratch.push((band_idx, g_idx, part)),
                )?;
            }
        }
    }
    hdr_br.align_to_byte();
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
fn decode_one_packet(
    br: &mut BitReader<'_>,
    body: &[u8],
    mut ppm_br: Option<&mut BitReader<'_>>,
    ppm_bytes: &[u8],
    layer: usize,
    precinct_idx: usize,
    res: &mut ResolutionState,
    use_sop: bool,
    use_eph: bool,
    part_scratch: &mut Vec<(usize, usize, packet::SegmentPart)>,
) -> Result<()> {
    // SOP always lives in the tile body between packet data units,
    // regardless of whether headers are inline or routed through
    // PPM / PPT (Annex A.7.4 - SOP is a codestream marker, PPM/PPT
    // only carry packet headers).
    if use_sop {
        maybe_skip_sop(br, body);
    }

    part_scratch.clear();
    let empty = match ppm_br.as_deref_mut() {
        Some(b) => read_packet_header_in_place(b, layer, precinct_idx, res, part_scratch)?,
        None => read_packet_header_in_place(br, layer, precinct_idx, res, part_scratch)?,
    };

    // EPH marker (if enabled) sits between the packet header and its
    // body. Skip it in whichever stream carried the header.
    if use_eph {
        match ppm_br {
            Some(b) => maybe_skip_eph(b, ppm_bytes),
            None => maybe_skip_eph(br, body),
        }
    }

    if empty {
        return Ok(());
    }

    // Peel raw bytes off the packet body for each decoded segment part and
    // append to the corresponding code-block segment.
    for &(band_idx, g_idx, ref part) in part_scratch.iter() {
        let band = &mut res.bands[band_idx];
        let seg_list = &mut band.blocks[g_idx].segs;
        if part.starts_segment || seg_list.is_empty() {
            seg_list.push(SegInfo {
                parts: smallvec::SmallVec::new(),
                byte_len: part.byte_length,
                passes: part.passes,
                is_raw: part.is_raw,
            });
        } else {
            let last = seg_list.last_mut().unwrap();
            last.byte_len += part.byte_length;
            last.passes += part.passes;
        }
        if part.byte_length == 0 {
            continue;
        }
        let start = br.byte_pos();
        let end = start + part.byte_length as usize;
        if end > body.len() {
            return Err(DecodeError::Truncated {
                at: "code-block segment body",
                pos: start,
            });
        }
        seg_list
            .last_mut()
            .unwrap()
            .parts
            .push((start as u32, end as u32));
        br.advance_bytes(part.byte_length as usize)?;
    }
    Ok(())
}

// -------- Tier-1 ---------------------------------------------------

/// One band to decode, by its place in the tile, with its bit-plane count and
/// ROI shift.
struct BandPlan {
    c_idx: usize,
    r: usize,
    b: usize,
    sb_mb: u32,
    roishift: u32,
    /// The component's transform is the reversible 5-3, so its coefficients
    /// stay in whole quantiser steps.
    reversible: bool,
}

/// Whether `plan` names every band of every component once.
fn plan_is_every_band_once(per_component: &[ComponentState], plan: &[BandPlan]) -> bool {
    let bands: usize = per_component.iter().flat_map(|c| &c.resolutions).map(|r| r.bands.len()).sum();
    let mut named: Vec<(usize, usize, usize)> = plan.iter().map(|p| (p.c_idx, p.r, p.b)).collect();
    named.sort_unstable();
    named.dedup();
    plan.len() == bands && named.len() == bands
}

/// A component's 5-3 levels over bands decoded a row of code-blocks at a
/// time; `None` when a level's shape is not one [`dwt::LevelRows53`] takes.
fn lazy_levels<'b>(
    comp: ComponentState,
    c_idx: usize,
    plan: &[BandPlan],
    body: &'b [u8],
) -> Option<dwt::LevelRows53<'b>> {
    let ComponentState { ctb, resolutions, nl, .. } = comp;
    // Each resolution's bands, by orientation, as lazy bands.
    let mut by_res: Vec<Vec<(Orientation, dwt::Band<'b>)>> = Vec::with_capacity(resolutions.len());
    for (r, res) in resolutions.into_iter().enumerate() {
        let ResolutionState { bands, cblk_x_exp, cblk_y_exp, cblksty, .. } = res;
        let mut lazy = Vec::with_capacity(bands.len());
        for (b, state) in bands.into_iter().enumerate() {
            let p = plan.iter().find(|p| (p.c_idx, p.r, p.b) == (c_idx, r, b))?;
            let orientation = state.orientation;
            let band = LazyBand {
                narrow: p.sb_mb <= 15,
                subband: ebcot_subband(orientation),
                state,
                cbw_exp: cblk_x_exp,
                cbh_exp: cblk_y_exp,
                sb_mb: p.sb_mb,
                roishift: p.roishift,
                reversible: p.reversible,
                cblksty,
                body,
            };
            lazy.push((orientation, dwt::Band::Lazy(band)));
        }
        by_res.push(lazy);
    }
    let mut take = |r: usize, o: Orientation| -> Option<dwt::Band<'b>> {
        let at = by_res.get(r)?.iter().position(|(bo, _)| *bo == o)?;
        Some(by_res[r].swap_remove(at).1)
    };
    let mut ll0 = Some(take(0, Orientation::Ll)?);
    let mut level: Option<dwt::LevelRows53<'b>> = None;
    for r in 1..=nl {
        let (w, h, px, py) = level_shape(ctb, nl, r)?;
        let ru = r as usize;
        let [hl, lh, hh] = [take(ru, Orientation::Hl)?, take(ru, Orientation::Lh)?, take(ru, Orientation::Hh)?];
        // The coarsest levels of a thin tile can be empty, and every level
        // below an empty one is: the first level with samples starts from an
        // empty LL.
        if w == 0 || h == 0 {
            if level.is_some() {
                return None;
            }
            continue;
        }
        level = Some(match level {
            None => dwt::LevelRows53::new([ll0.take()?, hl, lh, hh], w, h, px, py).ok()?,
            Some(below) => dwt::LevelRows53::above(below, [hl, lh, hh], w, h, px, py).ok()?,
        });
    }
    level
}

/// A band decoded a row of code-blocks at a time, as a level's cursor reaches
/// its rows: the blocks of each row decoded as the single-thread path of
/// [`decode_tile_blocks`] decodes them into a whole band.
pub(crate) struct LazyBand<'b> {
    /// Whether every coefficient of a valid stream fits 16 bits: the band's
    /// magnitude bit-planes number at most 15.
    narrow: bool,
    state: BandState,
    cbw_exp: u32,
    cbh_exp: u32,
    sb_mb: u32,
    roishift: u32,
    reversible: bool,
    subband: Subband,
    cblksty: u32,
    body: &'b [u8],
}

impl LazyBand<'_> {
    /// Whether the band's stripes are 16-bit.
    pub(crate) fn is_narrow(&self) -> bool {
        self.narrow
    }

    /// The stripe a reader of this band keeps.
    pub(crate) fn stripe(&self) -> Stripe {
        if self.narrow { Stripe::Narrow(Vec::new()) } else { Stripe::Wide(Vec::new()) }
    }

    /// Decode the row of code-blocks that holds band row `y` into `stripe`,
    /// the band's width a row: returns the first band row it holds and how
    /// many. A 16-bit stripe takes each block through a 32-bit block of its
    /// own; a coefficient that does not fit is an error, which only a broken
    /// stream can make.
    pub(crate) fn rows_at(&self, y: usize, stripe: &mut Stripe) -> Result<(usize, usize)> {
        let Some(row) = self.block_row(y, stripe) else { return Ok((0, usize::MAX)) };
        let mut merge = Vec::new();
        let mut scratch = ebcot::TileScratch::take_pooled();
        let decoded = self.decode_jobs(&row.jobs, row.by, row.top, row.band_w, stripe, &mut merge, &mut scratch);
        scratch.return_pooled();
        decoded.map(|()| (row.top, row.h))
    }

    /// [`Self::rows_at`] for two bands of one level whose rows of code-blocks
    /// come together, as LH and HH do: their blocks are decoded in pairs
    /// across the two bands, so that a band of one block a row still has its
    /// quad scan run beside another's.
    pub(crate) fn rows_at_two(
        a: &LazyBand,
        stripe_a: &mut Stripe,
        b: &LazyBand,
        stripe_b: &mut Stripe,
        y: usize,
    ) -> Result<[(usize, usize); 2]> {
        let (Some(ra), Some(rb)) = (a.block_row(y, stripe_a), b.block_row(y, stripe_b)) else {
            return Ok([a.rows_at(y, stripe_a)?, b.rows_at(y, stripe_b)?]);
        };
        let mut merge = Vec::new();
        let mut scratch = ebcot::TileScratch::take_pooled();
        let mut decode = || -> Result<()> {
            for k in 0..ra.jobs.len().max(rb.jobs.len()) {
                let (ja, jb) = (ra.jobs.get(k).copied(), rb.jobs.get(k).copied());
                let pa = ja.and_then(|j| a.pair_of(j, ra.by, ra.top));
                let pb = jb.and_then(|j| b.pair_of(j, rb.by, rb.top));
                if let (Some(pa), Some(pb)) = (&pa, &pb) {
                    crate::ht::decode_ht_pair_two(pa, &mut stripe_a.out(), ra.band_w, pb, &mut stripe_b.out(), rb.band_w)?;
                    continue;
                }
                if let Some(j) = ja {
                    a.decode_jobs(&[j], ra.by, ra.top, ra.band_w, stripe_a, &mut merge, &mut scratch)?;
                }
                if let Some(j) = jb {
                    b.decode_jobs(&[j], rb.by, rb.top, rb.band_w, stripe_b, &mut merge, &mut scratch)?;
                }
            }
            Ok(())
        };
        let decoded = decode();
        scratch.return_pooled();
        decoded.map(|()| [(ra.top, ra.h), (rb.top, rb.h)])
    }

    /// The row of code-blocks holding band row `y`, `stripe` sized for it and
    /// its blocks no layer included zeroed: the blocks left to decode. `None`
    /// for a band with no samples, as a thin tile's coarse levels have, whose
    /// rows are all empty: it has no code-blocks to place them in.
    fn block_row(&self, y: usize, stripe: &mut Stripe) -> Option<BlockRow> {
        let (sb, cbw_exp, cbh_exp) = (self.state.sb_box, self.cbw_exp, self.cbh_exp);
        if sb.width() == 0 || sb.height() == 0 {
            stripe.size(0, false);
            return None;
        }
        // The row of code-blocks holding band row `y`: the partition starts
        // on a multiple of the code-block height, at or above the band.
        let by = ((sb.try0 as usize % (1 << cbh_exp) + y) >> cbh_exp) as u32;
        let (_, top) = precinct::codeblock_origin_in_band(sb, cbw_exp, cbh_exp, 0, by);
        let (_, h) = precinct::codeblock_size_in_band(sb, cbw_exp, cbh_exp, 0, by);
        let (top, h, band_w) = (top as usize, h as usize, sb.width() as usize);
        // An HT band's blocks write every sample, and a block no layer
        // included is zeroed below; other bands start from zeros.
        let written = written_by_blocks(self.cblksty);
        stripe.size(h * band_w, !written);
        let nbx = self.state.nbx_total;
        let mut jobs: smallvec::SmallVec<[(usize, u32); 16]> = smallvec::SmallVec::new();
        for bx in 0..nbx {
            let bidx = (by * nbx + bx) as usize;
            let included = self.state.blocks[bidx].state.first_layer_included.is_some();
            let (bw, bh) = precinct::codeblock_size_in_band(sb, cbw_exp, cbh_exp, bx, by);
            if !included && written {
                stripe.zero_block(band_w, top, sb, cbw_exp, cbh_exp, bx, by);
            }
            if included && bw > 0 && bh > 0 {
                jobs.push((bidx, bx));
            }
        }
        Some(BlockRow { by, top, h, band_w, jobs })
    }

    /// Block `(bidx, bx)` of row `by`, whose stripe starts at band row `top`,
    /// as [`ht_pair_block`] takes it.
    fn pair_of(&self, (bidx, bx): (usize, u32), by: u32, top: usize) -> Option<crate::ht_cleanup::PairBlock<'_>> {
        let s = self;
        ht_pair_block(&s.state, bidx, bx, by, s.cbw_exp, s.cbh_exp, s.sb_mb, s.roishift, s.cblksty, s.body, top)
    }

    /// The blocks `jobs` of row `by` into `stripe`, which starts at band row
    /// `top`, two cleanup-only HT blocks of one size at a time where they come
    /// together, as [`decode_tile_blocks`] takes them.
    #[allow(clippy::too_many_arguments)]
    fn decode_jobs(
        &self,
        jobs: &[(usize, u32)],
        by: u32,
        top: usize,
        band_w: usize,
        stripe: &mut Stripe,
        merge: &mut Vec<u8>,
        scratch: &mut ebcot::TileScratch,
    ) -> Result<()> {
        let s = self;
        let pair_block =
            |i, x| ht_pair_block(&s.state, i, x, by, s.cbw_exp, s.cbh_exp, s.sb_mb, s.roishift, s.cblksty, s.body, top);
        let written = written_by_blocks(s.cblksty);
        let mut next = 0;
        while next < jobs.len() {
            let (bidx, bx) = jobs[next];
            if let Some(pa) = pair_block(bidx, bx) {
                match jobs.get(next + 1).and_then(|&(bidx2, bx2)| pair_block(bidx2, bx2)) {
                    Some(pb) => {
                        crate::ht::decode_ht_pair_into_band(&pa, &pb, &mut stripe.out(), band_w)?;
                        next += 2;
                    }
                    None => {
                        crate::ht::decode_ht_one_into_band(&pa, &mut stripe.out(), band_w)?;
                        next += 1;
                    }
                }
                continue;
            }
            next += 1;
            let one = |out: &mut [i32], out_w, at, merge: &mut Vec<u8>, scratch: &mut ebcot::TileScratch| {
                decode_one_block_into_band(
                    &s.state, bidx, bx, by, s.cbw_exp, s.cbh_exp, s.sb_mb, s.roishift, s.reversible, s.subband,
                    s.cblksty, s.body, merge, scratch, out, out_w, at,
                )
            };
            match stripe {
                Stripe::Wide(rows) => one(rows, band_w, (0, top), merge, scratch)?,
                Stripe::Narrow(rows) => {
                    let (x0, y0) = precinct::codeblock_origin_in_band(s.state.sb_box, s.cbw_exp, s.cbh_exp, bx, by);
                    let (bw, bh) = precinct::codeblock_size_in_band(s.state.sb_box, s.cbw_exp, s.cbh_exp, bx, by);
                    let (x0, y0, bw, bh) = (x0 as usize, y0 as usize, bw as usize, bh as usize);
                    let mut block =
                        if written { crate::recycle::overwritten(bw * bh) } else { crate::recycle::zeroed(bw * bh) };
                    let decoded = one(&mut block, bw, (x0, y0), merge, scratch);
                    let fits = decoded.is_ok()
                        && crate::ht_cleanup::narrow_into(rows, band_w, (x0, y0 - top), &block, bw, (bw, bh));
                    crate::recycle::give(block);
                    decoded?;
                    if !fits {
                        return Err(DecodeError::OutOfRange(
                            "a coefficient wider than its band's magnitude bit-planes".into(),
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

/// A lazy band's row of code-blocks as [`LazyBand::rows_at`] sets it up: its
/// index, the first band row it holds and how many, the band's width, and the
/// blocks to decode as `(block index, bx)`.
struct BlockRow {
    by: u32,
    top: usize,
    h: usize,
    band_w: usize,
    jobs: smallvec::SmallVec<[(usize, u32); 16]>,
}

/// A lazy band's current row of code-blocks, the band's width a row: 32-bit
/// coefficients, or 16-bit ones, each block decoded through a 32-bit block of
/// [`crate::recycle`]'s.
pub(crate) enum Stripe {
    Wide(Vec<i32>),
    Narrow(Vec<i16>),
}

impl Stripe {
    /// Where HT blocks write into this stripe.
    fn out(&mut self) -> crate::ht_cleanup::Out<'_> {
        match self {
            Stripe::Wide(rows) => crate::ht_cleanup::Out::Wide(rows),
            Stripe::Narrow(rows) => crate::ht_cleanup::Out::Narrow(rows),
        }
    }

    /// Make room for at least `n` coefficients, the first `n` zeroed with
    /// `zero`, else as they were: the stripe only grows, so a stripe whose
    /// blocks write every sample is not filled again for each row of blocks.
    fn size(&mut self, n: usize, zero: bool) {
        fn sized<T: Copy + Default>(rows: &mut Vec<T>, n: usize, zero: bool, _mark: T) {
            if rows.len() < n {
                rows.resize(n, T::default());
            }
            if zero {
                rows[..n].fill(T::default());
            } else {
                // With debug assertions or `--cfg petunia_poison_reuse` a kept
                // stripe is filled with a mark first, as kept buffers are, so a
                // sample its blocks fail to write shows as one.
                #[cfg(any(debug_assertions, petunia_poison_reuse))]
                rows[..n].fill(_mark);
            }
        }
        match self {
            Stripe::Wide(rows) => sized(rows, n, zero, 0x5A5A_5A5A),
            Stripe::Narrow(rows) => sized(rows, n, zero, 0x5A5A),
        }
    }

    /// Zero the rectangle of block `(bx, by)` in a stripe starting at band row
    /// `top`.
    #[allow(clippy::too_many_arguments)]
    fn zero_block(
        &mut self,
        band_w: usize,
        top: usize,
        sb: ResolutionBox,
        cbw_exp: u32,
        cbh_exp: u32,
        bx: u32,
        by: u32,
    ) {
        match self {
            Stripe::Wide(rows) => zero_block(rows, band_w, (0, top), sb, cbw_exp, cbh_exp, bx, by),
            Stripe::Narrow(rows) => {
                let (bw, bh) = precinct::codeblock_size_in_band(sb, cbw_exp, cbh_exp, bx, by);
                let (x0, y0) = precinct::codeblock_origin_in_band(sb, cbw_exp, cbh_exp, bx, by);
                for y in 0..bh as usize {
                    let at = (y0 as usize - top + y) * band_w + x0 as usize;
                    rows[at..at + bw as usize].fill(0);
                }
            }
        }
    }

    /// Row `k` of a 16-bit stripe whose rows are `w` samples.
    pub(crate) fn row16(&self, k: usize, w: usize) -> &[i16] {
        match self {
            Stripe::Narrow(rows) => &rows[k * w..(k + 1) * w],
            Stripe::Wide(_) => unreachable!("a 16-bit cursor reads 16-bit stripes"),
        }
    }

    /// Row `k` of the stripe into `out`, which holds the band's width.
    pub(crate) fn read(&self, k: usize, out: &mut [i32]) {
        let w = out.len();
        match self {
            Stripe::Wide(rows) => out.copy_from_slice(&rows[k * w..(k + 1) * w]),
            Stripe::Narrow(rows) => {
                for (o, &v) in out.iter_mut().zip(&rows[k * w..(k + 1) * w]) {
                    *o = i32::from(v);
                }
            }
        }
    }
}

/// The transmitted code-blocks of `band`, as `(block index, bx, by)`.
fn band_blocks(band: &BandState, cbw_exp: u32, cbh_exp: u32) -> Vec<(usize, u32, u32)> {
    let mut blocks = Vec::new();
    for by in 0..band.nby_total {
        for bx in 0..band.nbx_total {
            let bidx = (by * band.nbx_total + bx) as usize;
            if band.blocks[bidx].state.first_layer_included.is_none() {
                continue;
            }
            let (bw, bh) = precinct::codeblock_size_in_band(band.sb_box, cbw_exp, cbh_exp, bx, by);
            if bw == 0 || bh == 0 {
                continue;
            }
            blocks.push((bidx, bx, by));
        }
    }
    blocks
}

fn ebcot_subband(o: Orientation) -> Subband {
    match o {
        Orientation::Ll => Subband::LL,
        Orientation::Lh => Subband::LH,
        Orientation::Hl => Subband::HL,
        Orientation::Hh => Subband::HH,
    }
}

/// Decode every code-block of the planned bands and return each band's
/// coefficients, in plan order.
///
/// On one thread the bands decode in order and the first failing block's
/// error is returned. On more, every block of the tile goes on one job list
/// that a single set of workers drains, so no thread waits at the end of a
/// band; the error returned is then the first failing block in that same
/// order, and the coefficients do not depend on the thread count.
fn decode_tile_blocks(
    per_component: &[ComponentState],
    plan: &[BandPlan],
    body: &[u8],
    scratch: &mut ebcot::TileScratch,
    merge_scratch: &mut Vec<u8>,
    mut outs: Vec<Vec<i32>>,
) -> Result<Vec<Vec<i32>>> {
    struct Band<'a> {
        state: &'a BandState,
        cbw_exp: u32,
        cbh_exp: u32,
        sb_mb: u32,
        roishift: u32,
        reversible: bool,
        subband: Subband,
        /// The component's code-block style, which a COC may set apart from
        /// the tile's COD.
        cblksty: u32,
    }
    let bands: Vec<Band> = plan
        .iter()
        .map(|p| {
            let res = &per_component[p.c_idx].resolutions[p.r];
            let state = &res.bands[p.b];
            Band {
                state,
                cbw_exp: res.cblk_x_exp,
                cbh_exp: res.cblk_y_exp,
                sb_mb: p.sb_mb,
                roishift: p.roishift,
                reversible: p.reversible,
                subband: ebcot_subband(state.orientation),
                cblksty: res.cblksty,
            }
        })
        .collect();
    // `outs` holds each band's coefficients as the tile's state made them, a
    // buffer of the band's size from [`band_buffer`]; a band planned twice or
    // not at all gets zeros. An HT band's buffer is left as it was, since its
    // blocks write every sample: `unwritten[k]` says which bands those are.
    outs.resize_with(bands.len(), Vec::new);
    let mut unwritten = vec![false; bands.len()];
    for ((out, b), unwritten) in outs.iter_mut().zip(&bands).zip(unwritten.iter_mut()) {
        let n = (b.state.sb_box.width() * b.state.sb_box.height()) as usize;
        if out.len() != n {
            *out = crate::recycle::zeroed(n);
        } else {
            *unwritten = written_by_blocks(b.cblksty);
        }
    }
    // Every block, as `(band, block index, bx, by)`, in band order.
    let jobs: Vec<(usize, usize, u32, u32)> = bands
        .iter()
        .enumerate()
        .flat_map(|(k, b)| {
            band_blocks(b.state, b.cbw_exp, b.cbh_exp).into_iter().map(move |(i, x, y)| (k, i, x, y))
        })
        .collect();
    let decode = |&(k, bidx, bx, by): &(usize, usize, u32, u32),
                  merge: &mut Vec<u8>,
                  scratch: &mut ebcot::TileScratch| {
        let b = &bands[k];
        decode_one_block(
            b.state, bidx, bx, by, b.cbw_exp, b.cbh_exp, b.sb_mb, b.roishift, b.reversible, b.subband,
            b.cblksty, body, merge, scratch,
        )
    };

    let threads = t1_threads().min(jobs.len());
    if threads <= 1 {
        // A block no layer included writes nothing, so in a band its blocks
        // fill, its rectangle is zeroed here.
        for (k, b) in bands.iter().enumerate().filter(|(k, _)| unwritten[*k]) {
            let band_w = b.state.sb_box.width() as usize;
            for by in 0..b.state.nby_total {
                for bx in 0..b.state.nbx_total {
                    let bidx = (by * b.state.nbx_total + bx) as usize;
                    if b.state.blocks[bidx].state.first_layer_included.is_none() {
                        zero_block(&mut outs[k], band_w, (0, 0), b.state.sb_box, b.cbw_exp, b.cbh_exp, bx, by);
                    }
                }
            }
        }
        let mut next = 0;
        while next < jobs.len() {
            let (k, bidx, bx, by) = jobs[next];
            let b = &bands[k];
            let band_w = b.state.sb_box.width() as usize;
            // Two cleanup-only HT blocks next to each other in a band go
            // together: their quad scans run side by side.
            if let Some(&(_, bidx2, bx2, by2)) = jobs.get(next + 1).filter(|j| j.0 == k) {
                let pair = [(bidx, bx, by), (bidx2, bx2, by2)].map(|(i, x, y)| {
                    ht_pair_block(b.state, i, x, y, b.cbw_exp, b.cbh_exp, b.sb_mb, b.roishift, b.cblksty, body, 0)
                });
                if let [Some(pa), Some(pb)] = pair {
                    let out = &mut crate::ht_cleanup::Out::Wide(&mut outs[k]);
                    crate::ht::decode_ht_pair_into_band(&pa, &pb, out, band_w)?;
                    next += 2;
                    continue;
                }
            }
            next += 1;
            decode_one_block_into_band(
                b.state,
                bidx,
                bx,
                by,
                b.cbw_exp,
                b.cbh_exp,
                b.sb_mb,
                b.roishift,
                b.reversible,
                b.subband,
                b.cblksty,
                body,
                merge_scratch,
                scratch,
                &mut outs[k],
                band_w,
                (0, 0),
            )?;
        }
        return Ok(outs);
    }

    // The code-blocks are the pool's units. Each thread at the call keeps a
    // scratch and a merge buffer of its own between blocks, with the
    // rectangles it decoded. The first error stops new blocks, and the
    // earliest failing block is reported.
    use std::sync::atomic::{AtomicBool, Ordering};
    let failed = AtomicBool::new(false);
    let first_err: std::sync::Mutex<Option<(usize, DecodeError)>> = std::sync::Mutex::new(None);
    type Own = (ebcot::TileScratch, Vec<u8>, Vec<(usize, DecodedBlock)>);
    let own = || -> Own { (ebcot::TileScratch::new(), Vec::new(), Vec::new()) };
    // A unit is two jobs: two cleanup-only HT blocks of one size in one band
    // are decoded together, their quad scans side by side, into one buffer
    // that holds the first above the second.
    let pair = |i: usize| -> Option<[crate::ht_cleanup::PairBlock; 2]> {
        let (&(k, ia, xa, ya), &(kb, ib, xb, yb)) = (jobs.get(i)?, jobs.get(i + 1)?);
        // Two blocks of one band: the second job's index is into its own band.
        if k != kb {
            return None;
        }
        let b = &bands[k];
        let at = |i, x, y| {
            ht_pair_block(b.state, i, x, y, b.cbw_exp, b.cbh_exp, b.sb_mb, b.roishift, b.cblksty, body, 0)
        };
        match (at(ia, xa, ya)?, at(ib, xb, yb)?) {
            (pa, pb) if (pa.w, pa.h) == (pb.w, pb.h) => Some([pa, pb]),
            _ => None,
        }
    };
    let fail = |i: usize, e: DecodeError| {
        failed.store(true, Ordering::Relaxed);
        let mut slot = first_err.lock().unwrap();
        if slot.as_ref().is_none_or(|(j, _)| i < *j) {
            *slot = Some((i, e));
        }
    };
    let units = jobs.len().div_ceil(2);
    let results = petunia_kernels::pool::for_units_with(units, threads, own, |(scratch, merge, out), u| {
        if failed.load(Ordering::Relaxed) {
            return;
        }
        let i = 2 * u;
        if let Some([pa, pb]) = pair(i) {
            let (w, h) = (pa.w, pa.h);
            let mut both = vec![0i32; 2 * w * h];
            let first = crate::ht_cleanup::PairBlock { bx0: 0, by0: 0, ..pa };
            let second = crate::ht_cleanup::PairBlock { bx0: 0, by0: h, ..pb };
            let into = &mut crate::ht_cleanup::Out::Wide(&mut both);
            match crate::ht::decode_ht_pair_into_band(&first, &second, into, w) {
                Ok(()) => {
                    let second = both.split_off(w * h);
                    for (p, coeffs) in [(pa, both), (pb, second)] {
                        out.push((jobs[i].0, DecodedBlock { bx0: p.bx0, by0: p.by0, block_w: w, block_h: h, coeffs }));
                    }
                }
                // Each block alone, which reports the first of them that fails.
                Err(_) => {
                    for j in [i, i + 1] {
                        if let Err(e) = decode(&jobs[j], merge, scratch) {
                            fail(j, e);
                            return;
                        }
                    }
                }
            }
            return;
        }
        for j in (i..i + 2).filter(|&j| j < jobs.len()) {
            match decode(&jobs[j], merge, scratch) {
                Ok(d) => out.push((jobs[j].0, d)),
                Err(e) => {
                    fail(j, e);
                    return;
                }
            }
        }
    });
    if let Some((_, e)) = first_err.into_inner().unwrap() {
        return Err(e);
    }
    for (out, _) in outs.iter_mut().zip(&unwritten).filter(|(_, u)| **u) {
        out.fill(0);
    }
    for (k, decoded) in results.into_iter().flat_map(|(_, _, out)| out) {
        scatter_block(&mut outs[k], bands[k].state.sb_box.width() as usize, &decoded);
    }
    Ok(outs)
}

/// Whether a band of code-block style `cblksty` gets every sample from its
/// blocks: an HT-only band, whose decoder writes each block's whole rectangle.
fn written_by_blocks(cblksty: u32) -> bool {
    cblksty & 0xC0 == 0x40
}

/// A band's coefficient buffer of `n` samples: zeroed, unless its blocks
/// write every sample ([`written_by_blocks`]).
fn band_buffer(cblksty: u32, n: usize) -> Vec<i32> {
    if written_by_blocks(cblksty) { crate::recycle::overwritten(n) } else { crate::recycle::zeroed(n) }
}

/// Zero the rectangle of code-block `(bx, by)` in a band of row stride
/// `band_w`.
#[allow(clippy::too_many_arguments)]
fn zero_block(
    out: &mut [i32],
    band_w: usize,
    (left, top): (usize, usize),
    sb_box: ResolutionBox,
    cbw_exp: u32,
    cbh_exp: u32,
    bx: u32,
    by: u32,
) {
    let (bw, bh) = precinct::codeblock_size_in_band(sb_box, cbw_exp, cbh_exp, bx, by);
    let (x0, y0) = precinct::codeblock_origin_in_band(sb_box, cbw_exp, cbh_exp, bx, by);
    for y in 0..bh as usize {
        let at = (y0 as usize - top + y) * band_w + x0 as usize - left;
        out[at..at + bw as usize].fill(0);
    }
}

/// A decoded code-block plus where it belongs in the band's sample grid.
struct DecodedBlock {
    bx0: usize,
    by0: usize,
    block_w: usize,
    block_h: usize,
    coeffs: Vec<i32>,
}

/// Copy a decoded block into its disjoint rectangle of the band buffer.
fn scatter_block(out: &mut [i32], w: usize, d: &DecodedBlock) {
    for dy in 0..d.block_h {
        let dst = (d.by0 + dy) * w + d.bx0;
        let src = dy * d.block_w;
        out[dst..dst + d.block_w].copy_from_slice(&d.coeffs[src..src + d.block_w]);
    }
}

/// Decode a single code-block `(bx, by)` of `band` directly into the zeroed
/// subband buffer `band_out` (row stride `band_w`), avoiding a per-block
/// `Vec<i32>` allocation and `scatter_block` copy on the single-threaded path.
#[allow(clippy::too_many_arguments)]
fn decode_one_block_into_band(
    band: &BandState,
    bidx: usize,
    bx: u32,
    by: u32,
    cbw_exp: u32,
    cbh_exp: u32,
    subband_mb: u32,
    roishift: u32,
    reversible: bool,
    subband_for_ebcot: Subband,
    cblksty: u32,
    body: &[u8],
    merge_scratch: &mut Vec<u8>,
    scratch: &mut ebcot::TileScratch,
    band_out: &mut [i32],
    band_w: usize,
    (left, top): (usize, usize),
) -> Result<()> {
    if (cblksty & 0xC0) == 0xC0 {
        return Err(DecodeError::Unsupported(
            "HTJ2K HT-mixed code-blocks (COD/COC style bit 7) are not supported".into(),
        ));
    }

    let state = &band.blocks[bidx].state;
    let (block_w, block_h) =
        precinct::codeblock_size_in_band(band.sb_box, cbw_exp, cbh_exp, bx, by);
    let block_mb = subband_mb.saturating_sub(state.zero_bit_planes);
    let seg_list = &band.blocks[bidx].segs;

    merge_scratch.clear();
    let mut merge_ranges: smallvec::SmallVec<[(usize, usize); 4]> = smallvec::SmallVec::new();
    for info in seg_list {
        if info.parts.len() > 1 {
            let start = merge_scratch.len();
            for &(s, e) in info.parts.iter() {
                merge_scratch.extend_from_slice(&body[s as usize..e as usize]);
            }
            merge_ranges.push((start, merge_scratch.len()));
        } else {
            merge_ranges.push((0, 0));
        }
    }
    let mut segs: smallvec::SmallVec<[ebcot::SegmentIn; 4]> =
        smallvec::SmallVec::with_capacity(seg_list.len());
    for (seg_idx, info) in seg_list.iter().enumerate() {
        let bytes: &[u8] = match info.parts.as_slice() {
            [] => &[],
            [(s, e)] => &body[*s as usize..*e as usize],
            _ => {
                let (ms, me) = merge_ranges[seg_idx];
                &merge_scratch[ms..me]
            }
        };
        segs.push(ebcot::SegmentIn {
            bytes,
            passes: info.passes,
            is_raw: info.is_raw,
        });
    }
    let (bx0, by0) =
        precinct::codeblock_origin_in_band(band.sb_box, cbw_exp, cbh_exp, bx, by);
    // `band_out` starts at band column `left` of band row `top`.
    let (bx0, by0) = (bx0 - left as u32, by0 - top as u32);
    if (cblksty & 0xC0) == 0x40 {
        let z_blk: u32 = segs.iter().map(|s| s.passes).sum();
        let cleanup: &[u8] = segs.first().map(|s| s.bytes).unwrap_or(&[]);
        if cleanup.len() < 2 {
            zero_block(band_out, band_w, (left, top), band.sb_box, cbw_exp, cbh_exp, bx, by);
            return Ok(());
        }
        let refine: Option<&[u8]> = segs.get(1).map(|s| s.bytes);
        let p_shift = block_mb.saturating_sub(1);
        let vsc = (cblksty & ebcot::CBLKSTY_VSC) != 0;
        return crate::ht::decode_ht_into_band(
            cleanup,
            refine,
            block_w as usize,
            block_h as usize,
            p_shift,
            z_blk,
            vsc,
            roishift,
            band_out,
            band_w,
            bx0 as usize,
            by0 as usize,
        );
    }
    ebcot::decode_codeblock_into_band(
        &segs,
        block_w as usize,
        block_h as usize,
        subband_for_ebcot,
        block_mb,
        cblksty,
        roishift,
        !reversible,
        scratch,
        band_out,
        band_w,
        bx0 as usize,
        by0 as usize,
    )
}

/// A block that [`crate::ht::decode_ht_pair_into_band`] can take: an HT block
/// of the cleanup pass alone, without an ROI shift, whose segments lie whole
/// in `body`. Its cleanup segment, `p_shift` and place in the band, and its
/// size.
#[allow(clippy::too_many_arguments)]
fn ht_pair_block<'a>(
    band: &BandState,
    bidx: usize,
    bx: u32,
    by: u32,
    cbw_exp: u32,
    cbh_exp: u32,
    subband_mb: u32,
    roishift: u32,
    cblksty: u32,
    body: &'a [u8],
    top: usize,
) -> Option<crate::ht_cleanup::PairBlock<'a>> {
    let segs = &band.blocks[bidx].segs;
    let passes: u32 = segs.iter().map(|s| s.passes).sum();
    if cblksty & 0xC0 != 0x40 || roishift != 0 || passes >= 2 || segs.iter().any(|s| s.parts.len() > 1) {
        return None;
    }
    let &[(s, e)] = segs.first()?.parts.as_slice() else { return None };
    let dcup = body.get(s as usize..e as usize)?;
    if dcup.len() < 2 || !crate::recycle::two_scan_cleanup() {
        return None;
    }
    let (w, h) = precinct::codeblock_size_in_band(band.sb_box, cbw_exp, cbh_exp, bx, by);
    let (bx0, by0) = precinct::codeblock_origin_in_band(band.sb_box, cbw_exp, cbh_exp, bx, by);
    let p_shift = subband_mb.saturating_sub(band.blocks[bidx].state.zero_bit_planes).saturating_sub(1);
    let (bx0, by0, w, h) = (bx0 as usize, by0 as usize - top, w as usize, h as usize);
    Some(crate::ht_cleanup::PairBlock { dcup, p_shift, bx0, by0, w, h })
}

/// Decode a single code-block `(bx, by)` of `band` to its sample rectangle.
///
/// Pure with respect to `band` and `body` (immutable reads); the two scratch
/// buffers are the only mutable state and belong to the calling worker.
#[allow(clippy::too_many_arguments)]
fn decode_one_block(
    band: &BandState,
    bidx: usize,
    bx: u32,
    by: u32,
    cbw_exp: u32,
    cbh_exp: u32,
    subband_mb: u32,
    roishift: u32,
    reversible: bool,
    subband_for_ebcot: Subband,
    cblksty: u32,
    body: &[u8],
    merge_scratch: &mut Vec<u8>,
    scratch: &mut ebcot::TileScratch,
) -> Result<DecodedBlock> {
    let state = &band.blocks[bidx].state;
    let (block_w, block_h) =
        precinct::codeblock_size_in_band(band.sb_box, cbw_exp, cbh_exp, bx, by);
    let block_mb = subband_mb.saturating_sub(state.zero_bit_planes);
    let seg_list = &band.blocks[bidx].segs;

    // Build segment slices over `body`. Single-part segments (the common case)
    // reference the body bytes directly with zero copy. Multi-part segments -
    // a LAZY / TERMALL segment continued across packets - are flattened into
    // `merge_scratch`, one contiguous range per multi-part segment.
    merge_scratch.clear();
    let mut merge_ranges: smallvec::SmallVec<[(usize, usize); 4]> = smallvec::SmallVec::new();
    for info in seg_list {
        if info.parts.len() > 1 {
            let start = merge_scratch.len();
            for &(s, e) in info.parts.iter() {
                merge_scratch.extend_from_slice(&body[s as usize..e as usize]);
            }
            merge_ranges.push((start, merge_scratch.len()));
        } else {
            merge_ranges.push((0, 0));
        }
    }
    let mut segs: smallvec::SmallVec<[ebcot::SegmentIn; 4]> =
        smallvec::SmallVec::with_capacity(seg_list.len());
    for (seg_idx, info) in seg_list.iter().enumerate() {
        let bytes: &[u8] = match info.parts.as_slice() {
            [] => &[],
            [(s, e)] => &body[*s as usize..*e as usize],
            _ => {
                let (ms, me) = merge_ranges[seg_idx];
                &merge_scratch[ms..me]
            }
        };
        segs.push(ebcot::SegmentIn {
            bytes,
            passes: info.passes,
            is_raw: info.is_raw,
        });
    }
    // HT-mixed tile-component (code-block-style bits 6 and 7 both set): each
    // code-block is independently HT or MQ, determined from its HT-set
    // structure. Not supported yet -- error cleanly rather than MQ-decode HT
    // bytes into garbage.
    if (cblksty & 0xC0) == 0xC0 {
        return Err(DecodeError::Unsupported(
            "HTJ2K HT-mixed code-blocks (COD/COC style bit 7) are not supported".into(),
        ));
    }

    // HTONLY tile-component (code-block-style bit 6 set, bit 7 clear): the
    // code-blocks are HT-coded, so route through the HT cleanup decoder rather
    // than the MQ Tier-1 path.
    if (cblksty & 0xC0) == 0x40 {
        // HT code-block. `packet::seg_maxpasses` splits the passes into codeword
        // segments so that seg 0 is the HT cleanup segment and seg 1 (when
        // present) is the HT refinement segment (SigProp + optional MagRef).
        // `z_blk` (total passes) selects which refinement passes ran; `p_shift`
        // aligns the cleanup magnitude onto the block's bit-plane-0 frame.
        let z_blk: u32 = segs.iter().map(|s| s.passes).sum();
        let cleanup: &[u8] = segs.first().map(|s| s.bytes).unwrap_or(&[]);
        let refine: Option<&[u8]> = segs.get(1).map(|s| s.bytes);
        let p_shift = block_mb.saturating_sub(1);
        let vsc = (cblksty & ebcot::CBLKSTY_VSC) != 0;
        let mut coeffs = if cleanup.len() >= 2 {
            crate::ht::decode_ht(
                cleanup,
                refine,
                block_w as usize,
                block_h as usize,
                p_shift,
                z_blk,
                vsc,
            )?
        } else {
            vec![0i32; block_w as usize * block_h as usize]
        };
        if roishift > 0 {
            for v in coeffs.iter_mut() {
                *v = crate::ht::unshift_roi(*v, roishift);
            }
        }
        let (bx0, by0) =
            precinct::codeblock_origin_in_band(band.sb_box, cbw_exp, cbh_exp, bx, by);
        return Ok(DecodedBlock {
            bx0: bx0 as usize,
            by0: by0 as usize,
            block_w: block_w as usize,
            block_h: block_h as usize,
            coeffs,
        });
    }

    let coeffs = ebcot::decode_codeblock_reconstructed(
        &segs,
        block_w as usize,
        block_h as usize,
        subband_for_ebcot,
        block_mb,
        cblksty,
        roishift,
        !reversible,
        scratch,
    )?;
    let (bx0, by0) =
        precinct::codeblock_origin_in_band(band.sb_box, cbw_exp, cbh_exp, bx, by);
    Ok(DecodedBlock {
        bx0: bx0 as usize,
        by0: by0 as usize,
        block_w: block_w as usize,
        block_h: block_h as usize,
        coeffs,
    })
}

fn subband_index(r: usize, o: Orientation) -> usize {
    if r == 0 {
        0
    } else {
        1 + 3 * (r - 1)
            + match o {
                Orientation::Hl => 0,
                Orientation::Lh => 1,
                Orientation::Hh => 2,
                Orientation::Ll => 0,
            }
    }
}

/// The packed step (exponent and mantissa) of subband `sb_num`, in the order
/// of [`subband_index`].
///
/// Derived quantisation signals one step, the LL band's, and gives a band of
/// decomposition level `n_b` that mantissa with the exponent `e_0 - N_L + n_b`
/// (T.800 E.1.1.1, equation E-5). The bands of resolution `r` are of level
/// `N_L - r + 1`, so the exponent is the LL band's for the first resolution
/// and one less for each after it.
///
/// Giving every band the LL exponent decodes the same samples, as long as no
/// band's bit-plane count passes what a coefficient holds: an exponent too
/// large by `k` counts `k` more bit-planes, which places every magnitude `k`
/// bits higher, against a step `2^k` smaller. The exponent the standard gives
/// keeps the count true, and with it the limit this decoder checks.
fn step_packed(qcd: &QcdSegment, sb_num: usize) -> u16 {
    if qcd.quant_style() == QuantStyle::ScalarDerived {
        let base = qcd.step_sizes.first().copied().unwrap_or(0);
        let fall = (sb_num.saturating_sub(1) / 3) as u16;
        return (base >> 11).saturating_sub(fall) << 11 | (base & 0x7FF);
    }
    if sb_num < qcd.step_sizes.len() {
        qcd.step_sizes[sb_num]
    } else {
        qcd.step_sizes[0]
    }
}

// -------- DWT synthesis --------------------------------------------

fn reconstruct_reversible(res: &mut [ResolutionState], nl: u32, ctb: ComponentTileBox) -> Vec<i32> {
    reversible_levels(res, nl, ctb, nl).0
}

/// [`reconstruct_reversible`] as a chain of [`dwt::LevelRows53`], each level
/// on the one below, for the caller to run a row at a time; or, when a
/// level's subbands do not fit one, the whole component.
fn reversible_to_last(
    res: &mut [ResolutionState],
    nl: u32,
    ctb: ComponentTileBox,
) -> std::result::Result<dwt::LevelRows53<'static>, Vec<i32>> {
    use dwt::Band::Whole;
    let whole = |b: dwt::Band| match b {
        Whole(v) => v,
        dwt::Band::Lazy(_) => unreachable!("only whole bands are made here"),
    };
    let ll0 = std::mem::take(&mut res[0].bands[0].coeffs);
    let mut low: std::result::Result<dwt::LevelRows53, Vec<i32>> = Err(ll0);
    for r in 1..=nl as usize {
        // An empty level below every level with samples is passed over, as
        // the levels decoded a row at a time pass it.
        if low.is_err() && level_shape(ctb, nl, r as u32).is_some_and(|(w, h, ..)| w == 0 || h == 0) {
            continue;
        }
        let bands = [Orientation::Hl, Orientation::Lh, Orientation::Hh].map(|o| take_coeffs(&mut res[r], o));
        let built = match (level_shape(ctb, nl, r as u32), low) {
            (Some((w, h, px, py)), Err(ll)) => {
                let [hl, lh, hh] = bands;
                dwt::LevelRows53::new([ll, hl, lh, hh].map(Whole), w, h, px, py)
                    .map_err(|[ll, hl, lh, hh]| (Err(whole(ll)), [hl, lh, hh].map(whole)))
            }
            (Some((w, h, px, py)), Ok(below)) => dwt::LevelRows53::above(below, bands.map(Whole), w, h, px, py)
                .map_err(|(below, bands)| (Ok(below), bands.map(whole))),
            (None, below) => Err((below, bands)),
        };
        match built {
            Ok(level) => low = Ok(level),
            Err((below, bands)) => {
                // This level and those above it run whole, the subbands back
                // where the plain path takes them.
                for (o, coeffs) in [Orientation::Hl, Orientation::Lh, Orientation::Hh].into_iter().zip(bands) {
                    if let Some(band) = res[r].bands.iter_mut().find(|b| b.orientation == o) {
                        band.coeffs = coeffs;
                    }
                }
                let (mut ll, mut dims) = match below {
                    Ok(level) => {
                        let dims = (level.w, level.h);
                        // Whole bands make every row.
                        (level.into_level().unwrap_or_default(), dims)
                    }
                    Err(ll) => {
                        let b = geometry::subband_box(ctb, nl, 0, Orientation::Ll);
                        (ll, (b.width() as usize, b.height() as usize))
                    }
                };
                for r in r..=nl as usize {
                    (ll, dims) = reversible_level(res, nl, ctb, r, ll, dims);
                }
                return Err(ll);
            }
        }
    }
    low
}

/// The size and origin parities of level `r` (1 to `nl`) of a component's
/// 5-3 transform, when its LL and subbands tile it as [`dwt::Subbands`] lays
/// them out.
fn level_shape(ctb: ComponentTileBox, nl: u32, r: u32) -> Option<(usize, usize, usize, usize)> {
    let prev = if r == 1 {
        geometry::subband_box(ctb, nl, 0, Orientation::Ll)
    } else {
        geometry::resolution_box(ctb, nl, r - 1)
    };
    let next = geometry::resolution_box(ctb, nl, r);
    let dims = |o| {
        let b = geometry::subband_box(ctb, nl, r, o);
        (b.width() as usize, b.height() as usize)
    };
    let (w, h) = (next.width() as usize, next.height() as usize);
    let (px, py) = ((next.trx0 & 1) as usize, (next.try0 & 1) as usize);
    let ll = (prev.width() as usize, prev.height() as usize);
    level_is_tiled(ll, [Orientation::Hl, Orientation::Lh, Orientation::Hh].map(dims), (w, h), (px, py))
        .then_some((w, h, px, py))
}

/// Levels `1..=levels` of the inverse 5-3 transform of a component: its
/// samples at resolution `levels`, and their width and height.
fn reversible_levels(
    res: &mut [ResolutionState],
    nl: u32,
    ctb: ComponentTileBox,
    levels: u32,
) -> (Vec<i32>, (usize, usize)) {
    let mut ll = std::mem::take(&mut res[0].bands[0].coeffs);
    let mut dims = {
        let r0 = geometry::subband_box(ctb, nl, 0, Orientation::Ll);
        (r0.width() as usize, r0.height() as usize)
    };
    for r in 1..=levels as usize {
        (ll, dims) = reversible_level(res, nl, ctb, r, ll, dims);
    }
    (ll, dims)
}

/// Level `r` of the inverse 5-3 transform of a component, from the samples
/// `ll` of resolution `r - 1` (`ll_w x ll_h`) and level `r`'s three subbands,
/// taken from `res`: the samples of resolution `r`, and their size.
fn reversible_level(
    res: &mut [ResolutionState],
    nl: u32,
    ctb: ComponentTileBox,
    r: usize,
    ll: Vec<i32>,
    (ll_w, ll_h): (usize, usize),
) -> (Vec<i32>, (usize, usize)) {
    let hl = take_coeffs(&mut res[r], Orientation::Hl);
    let lh = take_coeffs(&mut res[r], Orientation::Lh);
    let hh = take_coeffs(&mut res[r], Orientation::Hh);
    let hl_box = geometry::subband_box(ctb, nl, r as u32, Orientation::Hl);
    let lh_box = geometry::subband_box(ctb, nl, r as u32, Orientation::Lh);
    let hh_box = geometry::subband_box(ctb, nl, r as u32, Orientation::Hh);
    let next = geometry::resolution_box(ctb, nl, r as u32);
    let next_w = next.width() as usize;
    let next_h = next.height() as usize;
    // Per Annex B.5: the interleaved signal's parity at position
    // p depends on `(p + tbx0) mod 2` for the reconstructed
    // signal X. Concretely, LL goes at even X positions globally;
    // expressed in LOCAL positions within the next-resolution
    // box this maps to a parity offset of `next.trx0 mod 2` for
    // LL, and `1 - that` for HL. Tile origins at odd
    // reference-grid positions (common in multi-tile images)
    // swap the parity of LL / HL assignment.
    let px = (next.trx0 & 1) as usize;
    let py = (next.try0 & 1) as usize;
    let tiles_level = level_is_tiled(
        (ll_w, ll_h),
        [hl_box, lh_box, hh_box].map(|b| (b.width() as usize, b.height() as usize)),
        (next_w, next_h),
        (px, py),
    );
    let bands = dwt::Subbands { ll: &ll, hl: &hl, lh: &lh, hh: &hh };
    let fused = if tiles_level { dwt::inverse_level_53(&bands, next_w, next_h, px, py) } else { None };
    let buf = match fused {
        Some(buf) => buf,
        None => {
            let mut buf = interleave_subbands_i32(
                &ll,
                ll_w,
                ll_h,
                &hl,
                hl_box.width() as usize,
                hl_box.height() as usize,
                &lh,
                lh_box.width() as usize,
                lh_box.height() as usize,
                &hh,
                hh_box.width() as usize,
                hh_box.height() as usize,
                next_w,
                next_h,
                px,
                py,
            );
            dwt::inverse_2d_53(&mut buf, next_w, next_h, px as u32, py as u32);
            buf
        }
    };
    for done in [ll, hl, lh, hh] {
        crate::recycle::give(done);
    }
    (buf, (next_w, next_h))
}

fn reconstruct_irreversible(
    res: &mut [ResolutionState],
    nl: u32,
    ctb: ComponentTileBox,
    qcd: &QcdSegment,
    bit_depth: u32,
    _c_idx: usize,
    ht: bool,
) -> Vec<f32> {
    // MQ code-blocks come out of `ebcot::reconstruct` in half quantiser steps,
    // each at the middle of its decoded interval. HT code-blocks place their
    // own mid-points in whole steps (see `ht::decode_ht`).
    let half = !ht;
    let scale_for = |r: usize, o: Orientation| -> f32 {
        let sp = StepParams::from_packed(step_packed(qcd, subband_index(r, o)));
        // Gain is deliberately 0 for detail bands (see `dwt::TWO_INV_K`).
        let step = sp.step_size(bit_depth as i32);
        if half { 0.5f32 * step } else { step }
    };

    // Recycle LL's i32 buffer as soon as it is dequantised into f32.
    let ll0_i32 = std::mem::take(&mut res[0].bands[0].coeffs);
    let mut ll_f = dequantize_f32(
        &ll0_i32,
        step_packed(qcd, subband_index(0, Orientation::Ll)),
        subband_gain(Orientation::Ll),
        bit_depth,
        half,
    );
    crate::recycle::give(ll0_i32);
    let (mut ll_w, mut ll_h) = {
        let r0 = geometry::subband_box(ctb, nl, 0, Orientation::Ll);
        (r0.width() as usize, r0.height() as usize)
    };
    for r in 1..=nl as usize {
        let hl_box = geometry::subband_box(ctb, nl, r as u32, Orientation::Hl);
        let lh_box = geometry::subband_box(ctb, nl, r as u32, Orientation::Lh);
        let hh_box = geometry::subband_box(ctb, nl, r as u32, Orientation::Hh);
        let next = geometry::resolution_box(ctb, nl, r as u32);
        let next_w = next.width() as usize;
        let next_h = next.height() as usize;
        let px = (next.trx0 & 1) as usize;
        let py = (next.try0 & 1) as usize;
        let tiles_level = level_is_tiled(
            (ll_w, ll_h),
            [hl_box, lh_box, hh_box].map(|b| (b.width() as usize, b.height() as usize)),
            (next_w, next_h),
            (px, py),
        );
        let hl_i32 = take_coeffs(&mut res[r], Orientation::Hl);
        let lh_i32 = take_coeffs(&mut res[r], Orientation::Lh);
        let hh_i32 = take_coeffs(&mut res[r], Orientation::Hh);
        if tiles_level {
            let scales = [
                scale_for(r, Orientation::Hl),
                scale_for(r, Orientation::Lh),
                scale_for(r, Orientation::Hh),
            ];
            if let Some(buf) = dwt::inverse_level_97_dequant(
                &ll_f, &hl_i32, &lh_i32, &hh_i32, scales, next_w, next_h, px, py,
            ) {
                crate::recycle::give(std::mem::replace(&mut ll_f, buf));
                for done in [hl_i32, lh_i32, hh_i32] {
                    crate::recycle::give(done);
                }
                ll_w = next_w;
                ll_h = next_h;
                continue;
            }
        }
        let hl = dequantize_f32(&hl_i32, step_packed(qcd, subband_index(r, Orientation::Hl)), 0, bit_depth, half);
        let lh = dequantize_f32(&lh_i32, step_packed(qcd, subband_index(r, Orientation::Lh)), 0, bit_depth, half);
        let hh = dequantize_f32(&hh_i32, step_packed(qcd, subband_index(r, Orientation::Hh)), 0, bit_depth, half);
        for done in [hl_i32, lh_i32, hh_i32] {
            crate::recycle::give(done);
        }
        let mut buf = interleave_subbands_f32(
            &ll_f,
            ll_w,
            ll_h,
            &hl,
            hl_box.width() as usize,
            hl_box.height() as usize,
            &lh,
            lh_box.width() as usize,
            lh_box.height() as usize,
            &hh,
            hh_box.width() as usize,
            hh_box.height() as usize,
            next_w,
            next_h,
            px,
            py,
        );
        dwt::inverse_2d_97(&mut buf, next_w, next_h, px as u32, py as u32);
        for done in [std::mem::replace(&mut ll_f, buf), hl, lh, hh] {
            crate::recycle::give(done);
        }
        ll_w = next_w;
        ll_h = next_h;
    }
    ll_f
}

/// Whether `LL` and the `HL`, `LH` and `HH` boxes tile a `w x h` level the
/// way its origin parities say, which the fused level transforms need;
/// anything else takes the interleaved path.
fn level_is_tiled(
    (ll_w, ll_h): (usize, usize),
    [hl, lh, hh]: [(usize, usize); 3],
    (w, h): (usize, usize),
    (px, py): (usize, usize),
) -> bool {
    let (hw, hh_rows) = (w - ll_w.min(w), h - ll_h.min(h));
    ll_w == dwt::low_count(w, px)
        && ll_h == dwt::low_count(h, py)
        && hl == (hw, ll_h)
        && lh == (ll_w, hh_rows)
        && hh == (hw, hh_rows)
}

fn take_coeffs(res: &mut ResolutionState, o: Orientation) -> Vec<i32> {
    for band in res.bands.iter_mut() {
        if band.orientation == o {
            return std::mem::take(&mut band.coeffs);
        }
    }
    Vec::new()
}

/// Coefficients times their band's quantiser step, which is half a step per
/// unit when `half` (the MQ path's half-step counts, see
/// [`ebcot::reconstruct`]) and a whole one otherwise. The sign rides on the
/// coefficient, and zero stays zero.
fn dequantize_f32(
    coeffs: &[i32],
    step_packed: u16,
    gain: i32,
    bit_depth: u32,
    half: bool,
) -> Vec<f32> {
    let sp = StepParams::from_packed(step_packed);
    let r_b = bit_depth as i32 + gain;
    let step = sp.step_size(r_b);
    let scale = if half { 0.5f32 * step } else { step };
    let n = coeffs.len();
    let mut out = crate::recycle::overwritten(n);
    let vec_end = n - (n % 8);
    if vec_end > 0 {
        dequantize_f32_simd(&coeffs[..vec_end], &mut out[..vec_end], scale);
    }
    for i in vec_end..n {
        out[i] = coeffs[i] as f32 * scale;
    }
    out
}

/// Inner dequant loop, consuming one block of 8 i32 coefficients per iteration,
/// emits 8 f32 samples.
///
/// Runtime-dispatched via `multiversion`. The 8-way i32->f32 convert and
/// multiply is the hot sequence, `cvtdq2ps` + `mulps` on x86-64 and `scvtf` +
/// `fmul` on aarch64 NEON.
#[multiversion::multiversion(targets(
    "x86_64+avx2+fma",
    "x86_64+avx",
    "x86_64+sse2",
    "aarch64+neon"
))]
fn dequantize_f32_simd(coeffs: &[i32], out: &mut [f32], scale: f32) {
    use wide::f32x8;

    let n = coeffs.len();
    debug_assert_eq!(n, out.len());
    debug_assert_eq!(n % 8, 0);

    let scale_v = f32x8::splat(scale);
    let mut i = 0;
    while i < n {
        // i32 -> f32 conversion. Going via `as f32` per lane is recognised by
        // the codegen as one vector convert.
        let q = &coeffs[i..i + 8];
        let q_f = f32x8::new([
            q[0] as f32,
            q[1] as f32,
            q[2] as f32,
            q[3] as f32,
            q[4] as f32,
            q[5] as f32,
            q[6] as f32,
            q[7] as f32,
        ]);
        out[i..i + 8].copy_from_slice(&(q_f * scale_v).to_array());
        i += 8;
    }
}

fn subband_gain(o: Orientation) -> i32 {
    match o {
        Orientation::Ll => 0,
        Orientation::Lh | Orientation::Hl => 1,
        Orientation::Hh => 2,
    }
}

#[allow(clippy::too_many_arguments)]
fn interleave_subbands_i32(
    ll: &[i32],
    ll_w: usize,
    ll_h: usize,
    hl: &[i32],
    hl_w: usize,
    hl_h: usize,
    lh: &[i32],
    lh_w: usize,
    lh_h: usize,
    hh: &[i32],
    hh_w: usize,
    hh_h: usize,
    out_w: usize,
    out_h: usize,
    parity_x: usize,
    parity_y: usize,
) -> Vec<i32> {
    let mut out = crate::recycle::zeroed(out_w * out_h);
    // LL takes the (parity_x, parity_y) slot; HL takes (1-px, py);
    // LH takes (px, 1-py); HH takes (1-px, 1-py).
    scatter_i32(&mut out, out_w, out_h, ll, ll_w, ll_h, parity_x, parity_y);
    scatter_i32(
        &mut out,
        out_w,
        out_h,
        hl,
        hl_w,
        hl_h,
        1 - parity_x,
        parity_y,
    );
    scatter_i32(
        &mut out,
        out_w,
        out_h,
        lh,
        lh_w,
        lh_h,
        parity_x,
        1 - parity_y,
    );
    scatter_i32(
        &mut out,
        out_w,
        out_h,
        hh,
        hh_w,
        hh_h,
        1 - parity_x,
        1 - parity_y,
    );
    out
}

#[allow(clippy::too_many_arguments)]
fn scatter_i32(
    out: &mut [i32],
    out_w: usize,
    out_h: usize,
    src: &[i32],
    src_w: usize,
    src_h: usize,
    parity_x: usize,
    parity_y: usize,
) {
    if src_w == 0 || src_h == 0 || src.is_empty() {
        return;
    }
    for y in 0..src_h {
        for x in 0..src_w {
            let ox = 2 * x + parity_x;
            let oy = 2 * y + parity_y;
            if ox < out_w && oy < out_h {
                let idx = y * src_w + x;
                if idx < src.len() {
                    out[oy * out_w + ox] = src[idx];
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn interleave_subbands_f32(
    ll: &[f32],
    ll_w: usize,
    ll_h: usize,
    hl: &[f32],
    hl_w: usize,
    hl_h: usize,
    lh: &[f32],
    lh_w: usize,
    lh_h: usize,
    hh: &[f32],
    hh_w: usize,
    hh_h: usize,
    out_w: usize,
    out_h: usize,
    parity_x: usize,
    parity_y: usize,
) -> Vec<f32> {
    let mut out = crate::recycle::zeroed(out_w * out_h);
    scatter_f32(&mut out, out_w, out_h, ll, ll_w, ll_h, parity_x, parity_y);
    scatter_f32(
        &mut out,
        out_w,
        out_h,
        hl,
        hl_w,
        hl_h,
        1 - parity_x,
        parity_y,
    );
    scatter_f32(
        &mut out,
        out_w,
        out_h,
        lh,
        lh_w,
        lh_h,
        parity_x,
        1 - parity_y,
    );
    scatter_f32(
        &mut out,
        out_w,
        out_h,
        hh,
        hh_w,
        hh_h,
        1 - parity_x,
        1 - parity_y,
    );
    out
}

#[allow(clippy::too_many_arguments)]
fn scatter_f32(
    out: &mut [f32],
    out_w: usize,
    out_h: usize,
    src: &[f32],
    src_w: usize,
    src_h: usize,
    parity_x: usize,
    parity_y: usize,
) {
    if src_w == 0 || src_h == 0 || src.is_empty() {
        return;
    }
    for y in 0..src_h {
        for x in 0..src_w {
            let ox = 2 * x + parity_x;
            let oy = 2 * y + parity_y;
            if ox < out_w && oy < out_h {
                let idx = y * src_w + x;
                if idx < src.len() {
                    out[oy * out_w + ox] = src[idx];
                }
            }
        }
    }
}

/// Whether a `tw x th` tile at `(x0, y0)` with `n` samples is exactly the
/// whole of `comp`, so its buffer can become the component's.
fn tile_is_component(comp: &ImageComponent, x0: usize, y0: usize, tw: usize, th: usize, n: usize) -> bool {
    comp.samples.is_empty()
        && x0 == 0
        && y0 == 0
        && tw == comp.width as usize
        && th == comp.height as usize
        && n == tw * th
}

/// Copy a decoded tile into its component, or move it there when the tile is
/// the whole component.
fn write_back_to_component(
    comp: &mut ImageComponent,
    ctb: ComponentTileBox,
    component_origin_x: u32,
    component_origin_y: u32,
    samples: Vec<i32>,
) {
    let cw = comp.width as usize;
    let tw = ctb.width() as usize;
    let th = ctb.height() as usize;
    let x0 = ctb.tcx0.saturating_sub(component_origin_x) as usize;
    let y0 = ctb.tcy0.saturating_sub(component_origin_y) as usize;
    if tile_is_component(comp, x0, y0, tw, th, samples.len()) {
        comp.samples = samples;
        return;
    }
    if comp.samples.is_empty() {
        comp.samples = crate::recycle::zeroed(cw * comp.height as usize);
    }
    for y in 0..th {
        for x in 0..tw {
            let src = y * tw + x;
            if src < samples.len() {
                let dst_x = x0 + x;
                let dst_y = y0 + y;
                if dst_y < comp.height as usize && dst_x < cw {
                    comp.samples[dst_y * cw + dst_x] = samples[src];
                }
            }
        }
    }
    crate::recycle::give(samples);
}

/// [`write_back_to_component`] for 9-7 samples, rounding each with [`lrintf`].
///
/// A tile that is the whole component is rounded into a buffer of its own,
/// and its `f32` buffer goes back to [`crate::recycle`].
fn write_back_to_component_f32(
    comp: &mut ImageComponent,
    ctb: ComponentTileBox,
    component_origin_x: u32,
    component_origin_y: u32,
    samples: Vec<f32>,
) {
    let cw = comp.width as usize;
    let tw = ctb.width() as usize;
    let th = ctb.height() as usize;
    let x0 = ctb.tcx0.saturating_sub(component_origin_x) as usize;
    let y0 = ctb.tcy0.saturating_sub(component_origin_y) as usize;
    if tile_is_component(comp, x0, y0, tw, th, samples.len()) {
        let mut out = crate::recycle::overwritten(samples.len());
        round_all(&samples, &mut out);
        comp.samples = out;
        crate::recycle::give(samples);
        return;
    }
    if comp.samples.is_empty() {
        comp.samples = crate::recycle::zeroed(cw * comp.height as usize);
    }
    let w = tw.min(cw.saturating_sub(x0));
    for y in 0..th {
        let (dst_y, start) = (y0 + y, y * tw);
        if dst_y >= comp.height as usize || start >= samples.len() {
            break;
        }
        let n = w.min(samples.len() - start);
        let at = dst_y * cw + x0;
        round_all(&samples[start..start + n], &mut comp.samples[at..at + n]);
    }
    crate::recycle::give(samples);
}

/// [`lrintf`] of every sample of `samples` into `out`, in a loop that
/// vectorises.
///
/// `f32::round_ties_even` and the saturating `as i32` each keep a loop of them
/// scalar on x86-64, and on its baseline the first is a call to a software
/// `rintf`, which took 15-28% of a JPEG 2000 decode on a Xeon. Below 2^23,
/// adding 2^23 to a magnitude rounds it to an integer, halves to even, in the
/// default rounding mode, and that integer is the sum's bits less those of
/// 2^23; the sign then goes on as integers. A sample of 2^23 or more, or not
/// finite, takes [`lrintf`] in a second pass, which a buffer without one skips.
fn round_all(samples: &[f32], out: &mut [i32]) {
    const INTEGRAL: f32 = 8_388_608.0;
    let mut wide = false;
    for (o, &v) in out.iter_mut().zip(samples) {
        let a = v.abs();
        let small = a < INTEGRAL;
        let n = (a + INTEGRAL).to_bits().wrapping_sub(INTEGRAL.to_bits()) as i32;
        let sign = (v.to_bits() as i32) >> 31;
        *o = if small { (n ^ sign) - sign } else { 0 };
        wide |= !small;
    }
    if wide {
        for (o, &v) in out.iter_mut().zip(samples) {
            if v.abs() >= INTEGRAL || v.is_nan() {
                *o = lrintf(v);
            }
        }
    }
}

/// Round to nearest, ties to even, which is the default IEEE-754 rounding mode,
/// which is what the standard's `lrintf`-style write-back assumes. A value
/// past the `i32` range saturates and a non-finite one is 0.
///
/// Rust's `f32::round()` rounds halves away from zero instead, so using it
/// here would shift every exact-.5 sample by one integer step.
#[inline]
fn lrintf(v: f32) -> i32 {
    if v.is_finite() { v.round_ties_even() as i32 } else { 0 }
}

/// [`lrintf`] spelled out step by step, the twin it is tested against.
#[cfg(test)]
fn lrintf_by_steps(v: f32) -> i32 {
    if !v.is_finite() {
        return 0;
    }
    let t = v.trunc();
    let frac = v - t;
    let abs_frac = frac.abs();
    if abs_frac < 0.5 {
        t as i32
    } else if abs_frac > 0.5 {
        (t + frac.signum()) as i32
    } else {
        // tie: round to even
        let ti = t as i32;
        if ti % 2 == 0 {
            ti
        } else {
            ti + frac.signum() as i32
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derived_quantisation_lowers_the_exponent_by_one_a_resolution() {
        // One signalled step: exponent 14, mantissa 1824 (E-5).
        let qcd = QcdSegment { sqcd: 2 << 5 | 1, step_sizes: vec![14 << 11 | 1824] };
        let exp = |r, o| step_packed(&qcd, subband_index(r, o)) >> 11;
        assert_eq!(exp(0, Orientation::Ll), 14);
        for (r, want) in [(1usize, 14u16), (2, 13), (3, 12), (5, 10)] {
            for o in [Orientation::Hl, Orientation::Lh, Orientation::Hh] {
                assert_eq!(exp(r, o), want, "resolution {r}");
                assert_eq!(step_packed(&qcd, subband_index(r, o)) & 0x7FF, 1824, "the LL mantissa");
            }
        }
        // The exponent stops at zero.
        let low = QcdSegment { sqcd: 1, step_sizes: vec![2 << 11] };
        assert_eq!(step_packed(&low, subband_index(6, Orientation::Hh)) >> 11, 0);
        // Expounded quantisation reads each band's own step.
        let each = QcdSegment { sqcd: 2, step_sizes: vec![14 << 11, 13 << 11 | 5, 13 << 11 | 6, 12 << 11 | 7] };
        assert_eq!(step_packed(&each, subband_index(1, Orientation::Hh)), 12 << 11 | 7);
    }

    #[test]
    fn rounding_a_buffer_matches_lrintf() {
        // The same sweep as lrintf's twin test, in one buffer (so the second
        // pass runs), and a buffer of small samples only (so it does not).
        let mut every: Vec<f32> = (0..=u32::MAX).step_by(65_521).map(f32::from_bits).collect();
        every.extend([f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 8_388_607.5, -8_388_607.5, 8_388_608.0, 3e9, -3e9]);
        for k in -(1i32 << 20)..(1 << 20) {
            let v = k as f32 + 0.5;
            every.extend([v, v.next_up(), v.next_down()]);
        }
        let small: Vec<f32> = (0..100_000).map(|i| i as f32 * 0.37 - 12_345.5).collect();
        for samples in [every, small] {
            let mut out = vec![0i32; samples.len()];
            round_all(&samples, &mut out);
            for (&v, &o) in samples.iter().zip(&out) {
                assert_eq!(o, lrintf(v), "{v:e} ({:#010x})", v.to_bits());
            }
        }
    }

    #[test]
    fn lrintf_matches_its_step_by_step_twin() {
        // A sweep of bit patterns covers every exponent, both signs, the
        // subnormals, the saturating range and the non-finite values.
        for bits in (0..=u32::MAX).step_by(65_521).chain([0x7F80_0000, 0xFF80_0000, 0x7FC0_0000]) {
            let v = f32::from_bits(bits);
            assert_eq!(lrintf(v), lrintf_by_steps(v), "{v:e} ({bits:#010x})");
        }
        // Every half-integer tie up to 2^20 either side, and its neighbours.
        for k in -(1i32 << 20)..(1 << 20) {
            for v in [k as f32 + 0.5, (k as f32 + 0.5).next_up(), (k as f32 + 0.5).next_down()] {
                assert_eq!(lrintf(v), lrintf_by_steps(v), "{v}");
            }
        }
    }

    #[test]
    fn nearest_addressing_matches_the_division() {
        for (cw, ch, w, h) in [(4u32, 3u32, 7usize, 5usize), (1, 1, 3, 3), (8, 8, 8, 8), (5, 2, 10, 4), (0, 4, 4, 4)] {
            let map = Nearest::new(cw, ch, w, h);
            let samples: Vec<i32> = (0..(cw * ch) as i32).collect();
            for y in 0..h {
                for x in 0..w {
                    let want = (cw > 0 && ch > 0).then(|| {
                        let (cw, ch) = (cw as usize, ch as usize);
                        samples[(y * ch / h).min(ch - 1) * cw + (x * cw / w).min(cw - 1)]
                    });
                    let got = map.row(&samples, y).and_then(|r| map.cols.get(x).map(|&c| r[c]));
                    assert_eq!(got, want);
                }
            }
        }
    }

    #[test]
    fn upsampled_rows_match_pixel_by_pixel() {
        let comp = |cw: u32, ch: u32| ImageComponent {
            bit_depth: 8,
            is_signed: false,
            samples: (0..(cw * ch) as i32).map(|v| v * 7 - 40).collect(),
            width: cw,
            height: ch,
        };
        let (w, h) = (9usize, 6usize);
        let comps = [comp(9, 6), comp(5, 3), comp(0, 6), comp(4, 6)];
        let maps: Vec<Nearest> = comps.iter().map(|c| Nearest::new(c.width, c.height, w, h)).collect();
        let mut got = vec![0u8; w * h * comps.len()];
        upsample_rows(&comps, &maps, w, h, &mut got, |c, s, px| px[c] = s.clamp(0, 255) as u8);
        let mut want = Vec::new();
        for y in 0..h {
            for x in 0..w {
                for (c, map) in comps.iter().zip(&maps) {
                    let s = map.row(&c.samples, y).and_then(|r| map.cols.get(x).map(|&i| r[i]));
                    want.push(s.map_or(0, |s| s.clamp(0, 255) as u8));
                }
            }
        }
        assert_eq!(got, want);
    }

    /// A tile made in one pass from the unrounded planes is the tile of the
    /// planes rounded first, level shifted and upsampled: one and three
    /// components, full size, half width at even and odd widths, half both
    /// ways and a third of the width, unsigned 8 and 12 bits and signed 8, ties,
    /// samples too large for the quick rounding and NaN, on one thread and three.
    #[test]
    fn a_tile_from_unrounded_planes_is_the_tile_of_rounded_samples() {
        let mut seed = 0x6A09_E667_F3BC_C908u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // Forty rows split into three strips on three threads.
        for (w, h) in [(16u32, 9u32), (17, 8), (5, 3), (1, 4), (13, 40)] {
            let (half, third, half_h) = (w.div_ceil(2), w.div_ceil(3), h.div_ceil(2));
            let layouts: [&[(u32, u32)]; 6] = [
                &[(w, h)],
                &[(w, h), (w, h), (w, h)],
                &[(w, h), (half, h), (half, h)],
                &[(w, h), (half, half_h), (half, half_h)],
                &[(w, h), (third, h), (third, h)],
                &[(half, h)],
            ];
            for dims in layouts {
                for (bit_depth, is_signed) in [(8u8, false), (12, false), (8, true)] {
                    for threads in [1, 3] {
                        let comps: Vec<ImageComponent> = dims
                            .iter()
                            .map(|&(width, height)| ImageComponent {
                                bit_depth,
                                is_signed,
                                samples: Vec::new(),
                                width,
                                height,
                            })
                            .collect();
                        let mut sample = || match next() % 40 {
                            0 => f32::NAN,
                            1 => 9.0e6,
                            2 => -3.0e7,
                            3 => (next() % 600) as f32 - 300.5,
                            _ => (next() % 9_000) as f32 / 7.0 - 650.0,
                        };
                        let planes: Vec<Vec<f32>> =
                            dims.iter().map(|&(cw, ch)| (0..cw * ch).map(|_| sample()).collect()).collect();
                        let image = || Image { width: dims[0].0, height: dims[0].1, components: comps.clone(), mct_applied: false };
                        let deferred = |planes: Vec<Vec<f32>>| Deferred { level: true, planes, ..Deferred::default() };
                        let img = image();
                        let mut fused = deferred(planes.clone());
                        let got = crate::with_threads(threads, || planes_u8(&img, &mut fused, false)).unwrap().unwrap();
                        let mut img = image();
                        finish(&mut img, deferred(planes)).unwrap();
                        let want = tile_u8(&img).unwrap();
                        assert_eq!(got.data, want.data, "{w} x {h}, {dims:?}, {bit_depth} bits, signed {is_signed}");
                    }
                }
            }
        }
    }
    use crate::codestream::{SizComponent, SizSegment};

    fn tiny_header() -> CodestreamHeader {
        CodestreamHeader {
            siz: SizSegment {
                rsiz: 0,
                xsiz: 16,
                ysiz: 16,
                xosiz: 0,
                yosiz: 0,
                xtsiz: 16,
                ytsiz: 16,
                xtosiz: 0,
                ytosiz: 0,
                components: vec![SizComponent {
                    ssiz: 7,
                    xrsiz: 1,
                    yrsiz: 1,
                }],
            },
            cod: None,
            qcd: None,
            qcc: std::collections::HashMap::new(),
            rgn: std::collections::HashMap::new(),
            coc: std::collections::HashMap::new(),
            ppm: vec![],
            poc: vec![],
            comments: vec![],
            after_main_header: 0,
        }
    }

    #[test]
    fn unsupported_progression_order_rejected() {
        let mut header = tiny_header();
        header.cod = Some(CodSegment {
            scod: 0,
            progression_order: 7, // > 4 -> rejected
            num_layers: 1,
            mct: 0,
            num_decomposition_levels: 0,
            code_block_width_exp: 4,
            code_block_height_exp: 4,
            code_block_style: 0,
            transform: 1,
            precinct_sizes: None,
        });
        let err = check_supported(&header).unwrap_err();
        assert!(matches!(err, DecodeError::Unsupported(_)));
    }

    #[test]
    fn subband_index_layout() {
        assert_eq!(subband_index(0, Orientation::Ll), 0);
        assert_eq!(subband_index(1, Orientation::Hl), 1);
        assert_eq!(subband_index(1, Orientation::Lh), 2);
        assert_eq!(subband_index(1, Orientation::Hh), 3);
        assert_eq!(subband_index(2, Orientation::Hl), 4);
        assert_eq!(subband_index(2, Orientation::Lh), 5);
        assert_eq!(subband_index(2, Orientation::Hh), 6);
    }

    /// Data-free reject test, where a buffer that does not open with a
    /// JPEG-2000 SOC
    /// marker (or a valid JP2 box) must surface as `DecodeError`, never a
    /// panic.
    ///
    /// Lives in-source so it runs without any fixture data.
    #[test]
    fn invalid_bytes_rejected_cleanly() {
        let bytes = [0u8; 32];
        assert!(decode_any(&bytes).is_err());
    }

    /// A codestream of one tile whose packets are all empty, so that every
    /// sample is the middle of its range.
    struct Flat {
        /// Xsiz to YTOsiz, in the order of the SIZ segment.
        grid: [u32; 8],
        /// Ssiz, XRsiz and YRsiz of each component.
        comps: Vec<[u8; 3]>,
        mct: u8,
        levels: u8,
        /// The code-block exponents, two less than the powers.
        cblk: [u8; 2],
        qcd: Vec<u8>,
        /// Whole segments for the main header and the tile-part's.
        main: Vec<u8>,
        tile: Vec<u8>,
    }

    impl Default for Flat {
        fn default() -> Flat {
            Flat {
                grid: [64, 64, 0, 0, 64, 64, 0, 0],
                comps: vec![[7, 1, 1]],
                mct: 0,
                levels: 2,
                cblk: [4, 4],
                qcd: [vec![0x40], vec![9 << 3; 7]].concat(),
                main: vec![],
                tile: vec![],
            }
        }
    }

    fn segment(marker: u16, body: &[u8]) -> Vec<u8> {
        [&marker.to_be_bytes()[..], &(body.len() as u16 + 2).to_be_bytes(), body].concat()
    }

    impl Flat {
        fn bytes(&self) -> Vec<u8> {
            let grid = self.grid.iter().flat_map(|v| v.to_be_bytes());
            let siz: Vec<u8> = [0, 0]
                .into_iter()
                .chain(grid)
                .chain((self.comps.len() as u16).to_be_bytes())
                .chain(self.comps.iter().copied().flatten())
                .collect();
            let cod = [0, 0, 0, 1, self.mct, self.levels, self.cblk[0], self.cblk[1], 0, 1];
            let body = 4096;
            let psot = (12 + self.tile.len() + 2 + body) as u32;
            let sot = [&[0, 0][..], &psot.to_be_bytes(), &[0, 1]].concat();
            [
                &[0xFF, 0x4F][..],
                &segment(crate::markers::SIZ, &siz),
                &segment(crate::markers::COD, &cod),
                &segment(crate::markers::QCD, &self.qcd),
                &self.main,
                &segment(crate::markers::SOT, &sot),
                &self.tile,
                &[0xFF, 0x93],
                &vec![0; body],
                &[0xFF, 0xD9],
            ]
            .concat()
        }

        /// The stream decodes, on one thread and on several, to grey components
        /// of the sizes `sizes`.
        fn is_grey(&self, what: &str, sizes: &[(u32, u32)]) {
            let bytes = self.bytes();
            for threads in [1, 4] {
                let img = crate::with_threads(threads, || decode_any(&bytes))
                    .unwrap_or_else(|e| panic!("{what}, {threads} threads: {e}"));
                assert_eq!(img.components.iter().map(|c| (c.width, c.height)).collect::<Vec<_>>(), sizes, "{what}");
                for c in &img.components {
                    assert_eq!(c.samples.len(), c.width as usize * c.height as usize, "{what}");
                    assert!(c.samples.iter().all(|&s| s == 128), "{what}");
                }
                let tile = crate::with_threads(threads, || decode_tile_u8(&bytes))
                    .unwrap_or_else(|e| panic!("{what}, 8 bits, {threads} threads: {e}"));
                assert_eq!((tile.width, tile.height), sizes[0], "{what}");
                assert!(tile.data.iter().all(|&s| s == 128), "{what}");
            }
        }

        fn is_refused(&self, what: &str) {
            let bytes = self.bytes();
            for threads in [1, 4] {
                assert!(crate::with_threads(threads, || decode_any(&bytes)).is_err(), "{what}");
                assert!(crate::with_threads(threads, || decode_tile_u8(&bytes)).is_err(), "{what}, 8 bits");
            }
        }
    }

    #[test]
    fn a_coding_style_out_of_range_is_refused_in_every_header() {
        // The style of component 0: Scoc, the levels, the exponents, the
        // style, the transform and the precincts.
        let coc = |rest: &[u8]| segment(crate::markers::COC, &[&[0], rest].concat());
        let grey = [(64, 64)];
        Flat::default().is_grey("no COC", &grey);
        for (what, rest, good) in [
            ("one level", &[0u8, 1, 4, 4, 0, 1][..], true),
            ("precincts", &[1, 2, 4, 4, 0, 1, 0x77, 0x88, 0x99], true),
            ("40 levels", &[0, 40, 4, 4, 0, 1], false),
            ("a precinct of no width", &[1, 2, 4, 4, 0, 1, 0x88, 0x80, 0x88], false),
            ("a code-block of 8,192 samples", &[0, 1, 5, 4, 0, 1], false),
            ("a segment cut short", &[0, 1, 4, 4, 0], false),
        ] {
            for (place, main, tile) in [("main", coc(rest), vec![]), ("tile", vec![], coc(rest))] {
                let stream = Flat { main, tile, ..Flat::default() };
                let what = format!("{what} in the {place} header");
                if good { stream.is_grey(&what, &grey) } else { stream.is_refused(&what) }
            }
        }
    }

    #[test]
    fn code_blocks_past_the_standards_sizes_are_refused() {
        for (w, h, good) in [(4, 4, true), (0, 8, true), (8, 0, true), (0, 0, true), (9, 0, false), (0, 9, false), (5, 4, false), (13, 13, false), (255, 255, false), (4, 255, false)] {
            let stream = Flat { cblk: [w, h], ..Flat::default() };
            let what = format!("code-block exponents {w} and {h}");
            if good { stream.is_grey(&what, &[(64, 64)]) } else { stream.is_refused(&what) }
        }
    }

    #[test]
    fn a_grid_that_reaches_the_end_of_32_bits_decodes() {
        const MAX: u32 = u32::MAX;
        for (what, grid, size) in [
            ("a tile past the end", [101, 65, 1, 1, MAX, MAX, 1, 1], (100, 64)),
            ("an image at the end", [MAX, MAX, MAX - 70, MAX - 33, 100, 100, MAX - 90, MAX - 40], (70, 33)),
            ("a tile at the end", [MAX, 64, MAX - 64, 0, 64, 64, MAX - 64, 0], (64, 64)),
        ] {
            Flat { grid, ..Flat::default() }.is_grey(what, &[size]);
        }
    }

    #[test]
    fn quantisation_without_a_step_is_refused() {
        let qcc = |rest: &[u8]| segment(crate::markers::QCC, &[&[0], rest].concat());
        for style in [0x40u8, 0x41, 0x42] {
            Flat { qcd: vec![style], ..Flat::default() }.is_refused("QCD");
            Flat { main: qcc(&[style]), ..Flat::default() }.is_refused("QCC");
            Flat { tile: qcc(&[style]), ..Flat::default() }.is_refused("QCC of a tile");
            Flat { tile: segment(crate::markers::QCD, &[style]), ..Flat::default() }.is_refused("QCD of a tile");
        }
    }

    #[test]
    fn a_component_that_subsampling_leaves_no_samples_is_decoded_as_empty() {
        let comps = vec![[7, 1, 1], [7, 2, 1], [7, 2, 1]];
        // One column at an odd place, which every second one passes over.
        let bytes = Flat { grid: [2, 9, 1, 0, 2, 9, 0, 0], comps: comps.clone(), levels: 1, ..Flat::default() }.bytes();
        for threads in [1, 4] {
            let img = crate::with_threads(threads, || decode_any(&bytes)).unwrap();
            let sizes: Vec<_> = img.components.iter().map(|c| (c.width, c.height, c.samples.len())).collect();
            assert_eq!(sizes, [(1, 9, 9), (0, 9, 0), (0, 9, 0)], "{threads} threads");
        }
        // At an even place each has one.
        Flat { grid: [1, 9, 0, 0, 2, 9, 0, 0], comps, levels: 1, ..Flat::default() }.is_grey("even", &[(1, 9); 3]);
    }

    #[test]
    fn samples_of_32_bits_are_taken_signed_alone() {
        let of = |ssiz| Flat { comps: vec![[ssiz, 1, 1]], ..Flat::default() }.bytes();
        assert!(decode_any(&of(31)).is_err());
        assert!(decode_any(&of(30)).unwrap().components[0].samples.iter().all(|&s| s == 1 << 30));
        assert!(decode_any(&of(0x80 | 31)).unwrap().components[0].samples.iter().all(|&s| s == 0));
    }

    #[test]
    fn wide_tiles_hold_the_stored_values_at_every_depth() {
        for (bits, signed) in (1..=16u8).flat_map(|b| [(b, false), (b, true)]) {
            let ssiz = if signed { 0x80 | (bits - 1) } else { bits - 1 };
            let middle = if signed { 0 } else { 1u16 << (bits - 1) };
            for (comps, tile) in [(1, 64), (3, 64), (1, 24), (3, 24)] {
                let grid = [64, 64, 0, 0, tile, tile, 0, 0];
                let bytes = Flat { grid, comps: vec![[ssiz, 1, 1]; comps], ..Flat::default() }.bytes();
                for threads in [1, 4] {
                    let got = crate::with_threads(threads, || decode_tile_u16(&bytes)).unwrap();
                    let what = format!("{bits} bits, signed {signed}, {comps} components, tiles of {tile}, {threads} threads");
                    assert_eq!(got.data.len(), 64 * 64 * comps * 2, "{what}");
                    assert!(got.data.as_chunks::<2>().0.iter().all(|&s| u16::from_le_bytes(s) == middle), "{what}");
                }
            }
        }
        for ssiz in [16u8, 0x80 | 16, 30] {
            let bytes = Flat { comps: vec![[ssiz, 1, 1]], ..Flat::default() }.bytes();
            assert!(matches!(decode_tile_u16(&bytes), Err(DecodeError::Unsupported(_))), "{ssiz:#x}");
        }
    }

    #[test]
    fn an_image_of_no_components_is_refused() {
        Flat { comps: vec![], ..Flat::default() }.is_refused("no components");
        Flat { comps: vec![], mct: 1, ..Flat::default() }.is_refused("no components and a transform");
    }

    #[test]
    fn a_grid_of_more_tiles_than_an_index_counts_is_refused() {
        Flat { grid: [300, 300, 0, 0, 1, 1, 0, 0], ..Flat::default() }.is_refused("90,000 tiles");
    }

    #[test]
    fn the_level_step_holds_at_the_ends_of_32_bits() {
        let samples = [i32::MIN, i32::MIN + 1, -70_000, -129, -1, 0, 1, 127, 128, 70_000, i32::MAX - 1, i32::MAX];
        for bit_depth in 1..=31u8 {
            for is_signed in [false, true] {
                let c = ImageComponent { bit_depth, is_signed, samples: vec![], width: 0, height: 0 };
                let half = 1i64 << (bit_depth - 1);
                let (rise, lo, hi) = if is_signed { (0, -half, half - 1) } else { (half, 0, 2 * half - 1) };
                for s in samples {
                    let want = (i64::from(s) + rise).clamp(lo, hi);
                    assert_eq!(i64::from(Level::of(&c).apply(s)), want, "{s} at {bit_depth} bits, signed {is_signed}");
                    let byte = Level::of(&c).to_byte().apply(s);
                    assert_eq!(i64::from(byte), want.clamp(0, 255), "{s} at {bit_depth} bits, signed {is_signed}");
                    if bit_depth == 16 && !is_signed {
                        assert_eq!(i64::from(centred16(s)), want, "{s}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_region_of_interest_is_shifted_down_at_every_shift() {
        for shift in 0..=31u32 {
            for v in [0, 1, 5, 1 << 14, (1 << 30) - 1, 1 << 30, i32::MAX, i32::MIN + 1, i32::MIN] {
                for v in [v, v.wrapping_neg()] {
                    let mag = i64::from(v).abs();
                    let want = if shift > 0 && mag >= 1 << shift { i64::from(v.signum()) * (mag >> shift) } else { i64::from(v) };
                    assert_eq!(i64::from(crate::ht::unshift_roi(v, shift)), want, "{v} by {shift}");
                }
            }
        }
    }
}
}
