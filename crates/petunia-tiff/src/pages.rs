// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Channels stored a page apart.
//!
//! Some TIFFs store each channel, or each few, as a page of its own. Page `p`
//! of such a run holds channels `p * samples..(p + 1) * samples`, and a read of
//! several channels gathers them from their pages. Pages of one channel each
//! stitch straight into one canvas, and pages of several are copied in turn.

use petunia_core::schedule::Canvas;
use petunia_core::{Array, ChannelStorage, Error, LevelRect, Result};

use crate::decode::{region_bytes, stack_jobs, stitch, InnerLevel, TilePlane};

/// Channels `c` of `rect` in `layout`, where `pages[p]` holds channels
/// `p * samples..(p + 1) * samples` and `c` counts from the first page's
/// first channel.
///
/// The pages share one size and sample type. Only the pages `c` touches are
/// decoded.
///
/// # Errors
///
/// [`Error::OutOfBounds`] when `rect` leaves the pages, and
/// [`Error::InvalidOperation`] when `c` is empty, runs past the pages, or the
/// region overflows.
pub fn read_pages(pages: &[&InnerLevel], samples: u32, c: (u32, u32), rect: LevelRect, layout: ChannelStorage) -> Result<Array> {
    let (first, last) = touched(pages, samples, c)?;
    if first == last {
        let base = first * samples;
        return pages[first as usize].read_region(rect, (c.0 - base, c.1 - base), layout);
    }
    let st = pages[0].info.sample_type;
    let (w, h, n) = (rect.width(), rect.height(), c.1 - c.0);
    let tiles = pages[0].info.tiles_under(rect).saturating_mul((last - first + 1) as usize);
    rows(n, h)?;
    let mut data = petunia_core::array::zeroed_for(region_bytes(w, h, n, st.bytes())?, tiles);
    match paste(pages, samples, c, rect, layout, &mut data)? {
        Some(ChannelStorage::Interleaved) => return Array::from_raw(data, [1, 1, h, w, n], ChannelStorage::Interleaved, st),
        Some(ChannelStorage::Planar) => {
            return Ok(Array::from_raw(data, [1, 1, h, w, n], ChannelStorage::Planar, st)?.to_layout(layout));
        }
        None => {}
    }
    // Pages of several samples: one gather per page, of the samples the
    // request touches, which form one run.
    let plane_bytes = w as usize * h as usize * st.bytes();
    for p in first..=last {
        let base = p * samples;
        let (s0, s1) = (c.0.saturating_sub(base), (c.1 - base).min(samples));
        let slab = pages[p as usize].read_region(rect, (s0, s1), ChannelStorage::Planar)?;
        let at = (base + s0 - c.0) as usize * plane_bytes;
        data[at..at + slab.as_slice().len()].copy_from_slice(slab.as_slice());
    }
    Ok(Array::from_raw(data, [1, 1, h, w, n], ChannelStorage::Planar, st)?.to_layout(layout))
}

/// [`read_pages`] into `out`, which holds exactly
/// `[1, 1, height, width, c.1 - c.0]` in `layout`.
///
/// # Errors
///
/// As [`read_pages`], plus [`Error::InvalidOperation`] when `out` is not the
/// region's size.
pub fn read_pages_into(
    pages: &[&InnerLevel],
    samples: u32,
    c: (u32, u32),
    rect: LevelRect,
    layout: ChannelStorage,
    out: &mut [u8],
) -> Result<()> {
    let (first, last) = touched(pages, samples, c)?;
    if first == last {
        let base = first * samples;
        return pages[first as usize].read_region_into(rect, (c.0 - base, c.1 - base), layout, out);
    }
    // Stitch directly into `out` only when the stitch yields `layout` so an
    // interleaved request over mismatched-grid pages never decodes twice.
    if samples == 1 {
        let picked = &pages[c.0 as usize..c.1 as usize];
        let bytes = picked[0].info.sample_type.bytes();
        let (w, h, n) = (rect.width(), rect.height(), c.1 - c.0);
        if layout == ChannelStorage::Interleaved {
            let planes: Vec<TilePlane> = picked.iter().map(|page| TilePlane::new(page, None)).collect();
            if let Some(jobs) = stack_jobs(&planes, rect)? {
                let bpp = n as usize * bytes;
                return stitch(Canvas::new(out, w, h, bpp)?, &jobs, bpp);
            }
        } else {
            let mut jobs = Vec::new();
            for (k, page) in (0u32..).zip(picked) {
                jobs.extend(page.region_jobs(rect, (0, 1), k * h, ChannelStorage::Planar)?);
            }
            return stitch(Canvas::new(out, w, rows(n, h)?, bytes)?, &jobs, bytes);
        }
    }
    petunia_core::backend::fill_from(out, read_pages(pages, samples, c, rect, layout)?.as_slice())
}

/// The first and last page channels `c` touch.
fn touched(pages: &[&InnerLevel], samples: u32, (c0, c1): (u32, u32)) -> Result<(u32, u32)> {
    let held = samples.saturating_mul(pages.len() as u32);
    if samples == 0 || c0 >= c1 || c1 > held {
        return Err(Error::InvalidOperation {
            operation: "read",
            reason: format!("channels {c0}..{c1} are outside the {held} these pages hold"),
        });
    }
    Ok((c0 / samples, (c1 - 1) / samples))
}

/// `n` planes of `h` rows, as one canvas's rows.
fn rows(n: u32, h: u32) -> Result<u32> {
    n.checked_mul(h).ok_or_else(|| Error::InvalidOperation {
        operation: "read",
        reason: format!("{n} planes of {h} rows overflow u32"),
    })
}

/// Stitch channels `c` of `rect` into `out`, which holds exactly their
/// samples, when every page is one channel. Returns the layout `out` then
/// holds, which is interleaved when that was asked and the pages share a
/// grid, and planar otherwise. `None`, with `out` untouched, for pages of
/// several samples.
fn paste(
    pages: &[&InnerLevel],
    samples: u32,
    c: (u32, u32),
    rect: LevelRect,
    layout: ChannelStorage,
    out: &mut [u8],
) -> Result<Option<ChannelStorage>> {
    if samples != 1 {
        return Ok(None);
    }
    let picked = &pages[c.0 as usize..c.1 as usize];
    let bytes = picked[0].info.sample_type.bytes();
    let (w, h, n) = (rect.width(), rect.height(), c.1 - c.0);
    if layout == ChannelStorage::Interleaved {
        // Each job is one tile of every channel's page, interleaved as it
        // pastes, so no pass over the whole region converts the layout.
        let planes: Vec<TilePlane> = picked.iter().map(|page| TilePlane::new(page, None)).collect();
        if let Some(jobs) = stack_jobs(&planes, rect)? {
            let bpp = n as usize * bytes;
            stitch(Canvas::new(out, w, h, bpp)?, &jobs, bpp)?;
            return Ok(Some(ChannelStorage::Interleaved));
        }
    }
    // One channel per page, so each page's tiles fill its own rows of one
    // canvas, and every page's tiles share one run.
    let mut jobs = Vec::new();
    for (k, page) in (0u32..).zip(picked) {
        jobs.extend(page.region_jobs(rect, (0, 1), k * h, ChannelStorage::Planar)?);
    }
    stitch(Canvas::new(out, w, rows(n, h)?, bytes)?, &jobs, bytes)?;
    Ok(Some(ChannelStorage::Planar))
}
