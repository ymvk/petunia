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
//! This module drives the steps. The markers of step 1 are read in
//! `overrides`, the packets of steps 3 and 4 in `packet_walk`, the blocks of
//! step 5 are decoded in `blocks` and turned into samples in `synthesis`, and
//! `tile_out` writes the 8 and 16-bit tiles.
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
use crate::blocks::{BandPlan, band_buffer, decode_tile_blocks, lazy_levels, plan_is_every_band_once, written_by_blocks};
use crate::codestream::{self, CodSegment, CodestreamHeader, QcdSegment};
use crate::color;
use crate::dwt;
use crate::ebcot;
use crate::error::{DecodeError, Result};
use crate::geometry::{self, Orientation};
use crate::overrides::{TileOverrides, check_supported, scan_tilepart_overrides};
use crate::packet_walk::{
    BandState, ComponentState, PackProgEntry, PrecinctBandState, PrecinctState, ResolutionState,
    decode_all_packets, sub_progressions,
};
use crate::precinct;
use crate::quant::StepParams;
use crate::synthesis::{
    level_shape, reconstruct_irreversible, reconstruct_reversible, reversible_to_last, round_all, step_packed,
    subband_index, tile_is_component, write_back_to_component, write_back_to_component_f32,
};
use crate::tag_tree::TagTree;
use crate::tile_out::{Level, fused_u16, fused_u8, planes_u8, tile_u16, tile_u8, tiles_u16, tiles_u8};
use crate::tilepart;

pub(crate) use crate::blocks::{LazyBand, Stripe};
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
pub(crate) struct Deferred<'b> {
    pub(crate) rct: bool,
    pub(crate) level: bool,
    pub(crate) last: Vec<dwt::LevelRows53<'b>>,
    /// Each component's samples before rounding, when [`decode_with`] left
    /// the rounding too: a single tile of irreversible components, each the
    /// whole of its component (then no component has samples yet).
    pub(crate) planes: Vec<Vec<f32>>,
    /// A sink was given and the decode stopped without handing it every
    /// tile: the codestream is not one it takes, or a tile could not leave
    /// its last levels.
    pub(crate) refused: bool,
}

/// One tile of a codestream of several, as [`decode_with`] hands it to a
/// sink: its place on the image grid, and its components' last 5-3 levels
/// with whether the inverse RCT follows them. A tile the codestream holds no
/// data for comes with no levels.
pub(crate) struct Placed<'b> {
    pub(crate) x: usize,
    pub(crate) y: usize,
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) rct: bool,
    pub(crate) last: Vec<dwt::LevelRows53<'b>>,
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
pub(crate) fn decode_with<'b>(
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
            scan_tilepart_overrides(&codestream_bytes[hdr_start..hdr_end], hdr_start, ncomp, ov)?;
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

/// Give a decoded image's sample planes back to [`crate::recycle`] once a tile
/// has been made from them.
fn recycle_samples(img: Image) {
    for c in img.components {
        crate::recycle::give(c.samples);
    }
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

/// Refuse a tile whose data is 4 GiB or more: the bytes of a code-block's
/// segments are kept as 32-bit offsets into it. A tile-part is under 4 GiB by
/// its 32-bit length, and only the parts of one tile together can pass it.
fn offsets_fit(body: usize) -> Result<()> {
    if u32::try_from(body).is_err() {
        return Err(DecodeError::Unsupported(format!("a tile of {body} bytes of data, where under 4 GiB are read")));
    }
    Ok(())
}

fn num_tiles_x(siz: &codestream::SizSegment) -> u32 {
    (siz.xsiz - siz.xtosiz).div_ceil(siz.xtsiz)
}

fn siz_tiles_y(siz: &codestream::SizSegment) -> u32 {
    (siz.ysiz - siz.ytosiz).div_ceil(siz.ytsiz)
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
    // A segment's bytes are kept as 32-bit offsets into the body.
    offsets_fit(body.len())?;
    let nl = cod.num_decomposition_levels as u32;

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
    let pocs = tile_overrides.map(|o| &o.poc).filter(|p| !p.is_empty()).unwrap_or(&header.poc);
    // The coding style of component `c_idx`, where it has one of its own: the
    // tile-part's before the main header's.
    let coc_of = |c_idx: usize| {
        let tp_coc = tile_overrides.and_then(|o| o.coc.get(&(c_idx as u16)));
        tp_coc.or(header.coc.get(&(c_idx as u16)))
    };
    // The packets run over as many resolutions as the component of the most
    // decomposition levels has (T.800 B.12.1, where the loops end at the
    // largest NL of the tile's components), which a COC can raise above
    // the COD's.
    let most_res = (0..ncomp).map(|c| coc_of(c).map_or(nl, |c| u32::from(c.num_decomposition_levels)) + 1).max().unwrap_or(nl + 1);
    let subs = sub_progressions(pocs, cod.progression_order, cod.num_layers as usize, most_res as usize, ncomp);
    // The bytes the packet headers are read from, and the precincts that have
    // packets there.
    let header_bytes = ppm_hdr.unwrap_or(body).len();
    let mut precincts_read = 0u64;
    let mut per_component: Vec<ComponentState> = Vec::with_capacity(ncomp);
    for c_idx in 0..ncomp {
        let comp_coc = coc_of(c_idx);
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
            // A resolution without packets, which a POC can leave out, is
            // blank whatever its precincts are, so it is given the largest.
            let has_packets = subs.iter().any(|s| s.reads(c_idx, r as usize));
            let exp = if has_packets { precinct_exps[r as usize] } else { precinct::PrecinctExp::default_max() };
            let prec = precinct::resolution_precincts(res_box, r, exp, cblk_w_exp_cod, cblk_h_exp_cod);
            // Every precinct has a packet, and every packet a header of one
            // byte or more. Data with fewer bytes than precincts ends before
            // the last packet, so no state is made for the precincts: their
            // number is the file's own word, and each takes some kilobytes.
            if has_packets {
                precincts_read += u64::from(prec.pw) * u64::from(prec.ph);
                if precincts_read > header_bytes as u64 {
                    return Err(DecodeError::Truncated {
                        at: "packet headers, which have fewer bytes than the tile has precincts",
                        pos: header_bytes,
                    });
                }
            }
            // Build per-band state (the full-band code-block grid). The
            // number of blocks is the header's word, so the state of a
            // band's blocks, like the tag trees of a precinct below, is made
            // by the first packet with data to reach it.
            let mut bands: Vec<BandState> = Vec::with_capacity(subbands.len());
            for o in subbands {
                let sb_box = geometry::subband_box(ctb, comp_nl, r, *o);
                let (nbx_total, nby_total) =
                    precinct::band_codeblock_grid(sb_box, prec.cblk_x_exp, prec.cblk_y_exp);
                bands.push(BandState {
                    orientation: *o,
                    sb_box,
                    nbx_total,
                    nby_total,
                    blocks: Vec::new(),
                    // Made for the blocks to be written into when the tile's
                    // blocks are decoded together; a band decoded a row of
                    // blocks at a time never has one.
                    coeffs: Vec::new(),
                });
            }
            // Build per-precinct per-band sub-grids.
            let total_precincts = (prec.pw * prec.ph) as usize;
            let mut precincts: Vec<PrecinctState> = Vec::with_capacity(total_precincts);
            for pidx in 0..total_precincts as u32 {
                let px = pidx % prec.pw;
                let py = pidx / prec.pw;
                let mut prec_bands: smallvec::SmallVec<[PrecinctBandState; 3]> = smallvec::SmallVec::new();
                for band in &bands {
                    let ext = precinct::precinct_band_extent(prec, px, py, band.sb_box);
                    prec_bands.push(PrecinctBandState {
                        cblk_bx_start: ext.cblk_bx_start,
                        cblk_by_start: ext.cblk_by_start,
                        cw: ext.cw,
                        ch: ext.ch,
                        inclusion_tree: TagTree::default(),
                        zerobp_tree: TagTree::default(),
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
        &subs,
        &mut per_component,
        use_sop,
        use_eph,
        &header.siz,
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

#[cfg(test)]
mod tests;
}
