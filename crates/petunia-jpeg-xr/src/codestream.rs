// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The decode of one codestream, from its band packets to its samples.
//!
//! On x86_64 this module and the ones it calls are compiled a second time for
//! x86-64-v3, and the crate root's `decode_codestream` runs that copy where the
//! CPU has it.


x86_v3_items! {
use crate::error::DecodeError;
use crate::header::{CodedImage, InternalClrFmt};
use crate::{decode, reconstruct, tile};

/// Run one codestream through the whole coefficient and reconstruction
/// pipeline, returning its samples and component count.
pub fn decode_codestream(
    codestream: &[u8],
    rect: Option<crate::output::Rect>,
    le16: bool,
) -> crate::error::Result<(crate::output::Formatted, usize)> {
    let ci = CodedImage::parse(codestream)?;
    if !ci.image.frequency_mode {
        return Err(DecodeError::Unsupported("spatial-mode codestream (TILE_SPATIAL)".into()));
    }
    has_room(&ci, codestream.len())?;

    let window = match rect {
        Some(rect) => reconstruct::Window::around(&ci, rect)?,
        None => reconstruct::Window::whole(&ci),
    };
    // Every band of a tile is coded and predicted within the tile, so the
    // tiles under the window decode as they would in the whole image, and
    // each by itself, on whichever thread takes it.
    let mut packets = tile::parse_band_packets(&ci, codestream)?;
    packets.retain(|p| window.needs_tile(&ci, p.tile));
    // On one thread a soft-tiled image is read and reconstructed a few
    // macroblock rows at a time, and holds coefficients for those rows alone.
    if crate::output::threads() == 1 && !ci.image.hard_tiling {
        let parser = decode::RowParser::new(&ci, &packets, codestream, true);
        let samples = reconstruct::stream_window(&ci, parser, &window, le16)?;
        return Ok((samples, ci.primary.num_components));
    }
    // On more, each tile is on whichever thread takes it. An image whose
    // tiles are filtered apart, and one tile alone, are read whole.
    packets.sort_by_key(|p| p.tile);
    let several = packets.first().zip(packets.last()).is_some_and(|(a, b)| a.tile != b.tile);
    if several && !ci.image.hard_tiling {
        let samples = reconstruct::stream_tiles(&ci, &packets, codestream, &window)?;
        return Ok((samples, ci.primary.num_components));
    }
    let coeffs = decode_tiles(&ci, &packets, codestream)?;

    let samples = reconstruct::reconstruct_and_format_window(&ci, &coeffs, &window, le16)?;
    drop(coeffs);
    Ok((samples, ci.primary.num_components))
}

/// Refuse an image whose macroblocks a codestream of `bytes` bytes cannot
/// hold, before room is made for them. The DC band alone codes each in a bit
/// or more for every component, or in two or more jointly for the three of a
/// YUV image (Table 48).
fn has_room(ci: &CodedImage, bytes: usize) -> crate::error::Result<()> {
    let macroblocks = u64::from(ci.image.mb_width) * u64::from(ci.image.mb_height);
    let bits = match ci.primary.internal_clr_fmt {
        InternalClrFmt::YOnly | InternalClrFmt::Yuvk | InternalClrFmt::NComponent => ci.primary.num_components as u64,
        InternalClrFmt::Yuv420 | InternalClrFmt::Yuv422 | InternalClrFmt::Yuv444 => 2,
    };
    if macroblocks.saturating_mul(bits) / 8 > bytes as u64 {
        return Err(DecodeError::Truncated { at: "coded tiles, too few bytes for the image's size", pos: bytes });
    }
    // Their samples, 256 a component in 32 bits, take what `usize` counts.
    if macroblocks.saturating_mul(256 * 4 * ci.primary.num_components as u64) > isize::MAX as u64 {
        return Err(DecodeError::Unsupported(format!("an image of {macroblocks} macroblocks")));
    }
    Ok(())
}

/// The coefficients of every tile `packets` holds, in planes that lie on the
/// tiles' grid.
///
/// On a budget of several threads each tile is parsed into a plane of its
/// own, on whichever thread takes it. On one thread, or for a single tile,
/// the tiles are parsed into one plane a few macroblock rows at a time
/// ([`decode::parse_by_rows`]), which is what a hard-tiled image, reconstructed
/// whole, takes on one thread. A plane a tile there took a fifth longer on a
/// server processor, for the same coefficients.
///
/// # Errors
///
/// The error of the first tile, in raster order, that fails to parse.
fn decode_tiles(ci: &CodedImage, packets: &[tile::BandPacket], codestream: &[u8]) -> crate::error::Result<Vec<decode::CoeffPlane>> {
    let mut tiles: Vec<usize> = packets.iter().map(|p| p.tile).collect();
    tiles.sort_unstable();
    tiles.dedup();
    let parse = |own: &[tile::BandPacket]| {
        let mut band = decode::decode_dc_band(ci, own, codestream)?;
        decode::parse_lp_band(ci, own, codestream, &mut band.plane)?;
        decode::finish_lp_band(ci, own, &mut band.plane)?;
        decode::parse_hp_band(ci, own, codestream, &mut band.plane)?;
        decode::parse_flexbits_band(ci, own, codestream, &mut band.plane)?;
        decode::propagate_hp_predictions(ci, &mut band.plane);
        decode::dequantize(ci, own, &mut band.plane)?;
        Ok(band.plane)
    };
    if crate::output::threads() == 1 || tiles.len() <= 1 {
        return Ok(vec![decode::parse_by_rows(ci, packets, codestream)?]);
    }
    let one = |tile: usize| {
        let own: Vec<tile::BandPacket> = packets.iter().filter(|p| p.tile == tile).cloned().collect();
        parse(&own)
    };
    petunia_kernels::pool::map_units(tiles.len(), crate::output::threads(), |k| one(tiles[k])).into_iter().collect()
}
}
