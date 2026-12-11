// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The pixel loops of [`crate::resample`], which hold its plans, filters and
//! scratch buffers.
//!
//! On x86_64 this module is compiled a second time for x86-64-v3 (see the
//! crate root), and the crate root's `resample_rows` runs that copy where the
//! CPU has it.

x86_v3_items! {
use crate::pixel::SampleType;
use crate::resample::{Acc, AxisPlan, Sample, Scratch};

/// Run `$body` with `S` bound to the concrete Rust type of `$st`.
macro_rules! dispatch_sample {
    ($st:expr, $s:ident => $body:block) => {
        match $st {
            SampleType::U8 => {
                type $s = u8;
                $body
            }
            SampleType::U16 => {
                type $s = u16;
                $body
            }
            SampleType::U32 => {
                type $s = u32;
                $body
            }
            SampleType::I8 => {
                type $s = i8;
                $body
            }
            SampleType::I16 => {
                type $s = i16;
                $body
            }
            SampleType::I32 => {
                type $s = i32;
                $body
            }
            SampleType::F32 => {
                type $s = f32;
                $body
            }
            SampleType::F64 => {
                type $s = f64;
                $body
            }
        }
    };
}

/// Resample the destination rectangle `rect`, `(x0, y0, w, h)`, out of `src`,
/// which starts at `src_origin`, through the axis tables `x` and `y`, into
/// `out_bytes` (`w * h * src.channels() * bps` bytes). `nearest` takes the
/// copy path rather than the two filter passes.
#[allow(clippy::too_many_arguments)]
pub fn resample_rows(
    src: &crate::array::Array,
    src_origin: (u32, u32),
    x: &crate::resample::AxisPlan,
    y: &crate::resample::AxisPlan,
    nearest: bool,
    rect: (u32, u32, usize, usize),
    scratch: &mut crate::resample::Scratch,
    out_bytes: &mut [u8],
) {
    let nc = src.channels() as usize;
    let src_w = src.width() as usize;
    dispatch_sample!(src.sample_type(), S => {
        let s: &[S] = bytemuck::cast_slice(src.as_slice());
        let d: &mut [S] = bytemuck::cast_slice_mut(out_bytes);
        if nearest {
            match nc {
                1 => nearest_copy_fixed::<S, 1>(s, src_w, src_origin, x, y, rect, d),
                2 => nearest_copy_fixed::<S, 2>(s, src_w, src_origin, x, y, rect, d),
                3 => nearest_copy_fixed::<S, 3>(s, src_w, src_origin, x, y, rect, d),
                4 => nearest_copy_fixed::<S, 4>(s, src_w, src_origin, x, y, rect, d),
                _ => nearest_copy::<S>(s, src_w, src_origin, x, y, rect, nc, d),
            }
        } else {
            match nc {
                1 => two_pass::<S, 1>(s, src_w, x, y, src_origin, rect, scratch, d),
                2 => two_pass::<S, 2>(s, src_w, x, y, src_origin, rect, scratch, d),
                3 => two_pass::<S, 3>(s, src_w, x, y, src_origin, rect, scratch, d),
                4 => two_pass::<S, 4>(s, src_w, x, y, src_origin, rect, scratch, d),
                _ => two_pass_dyn::<S>(s, src_w, x, y, src_origin, rect, nc, scratch, d),
            }
        }
    });
}

/// The number of destination rows to resample per band.
///
/// The two passes communicate through an intermediate of `src_w * rows * C`
/// accumulators. Sized to the whole destination that intermediate is enormous,
/// since a 4096 to 2048 RGB resample would write 100 MB and read it straight
/// back, leaving both passes memory-bound. Strip-mining into bands keeps the
/// intermediate hot in L2 between passes and drops the scratch high-water mark
/// to O(1).
///
/// The 256 KiB target is conservative because a parallel walk runs one of these
/// per worker and they share the last-level cache.
fn band_rows<A>(row_len: usize, dst_h: usize) -> usize {
    const TARGET_BYTES: usize = 256 * 1024;
    let per_row = (row_len * size_of::<A>()).max(1);
    let raw = (TARGET_BYTES / per_row).clamp(1, dst_h);
    if raw >= 4 && raw < dst_h { raw & !3 } else { raw }
}

/// Vertical then horizontal, strip-mined over destination row bands, with the
/// channel count known at compile time.
#[inline]
#[allow(clippy::too_many_arguments)]
fn two_pass<S: Sample, const C: usize>(
    src: &[S],
    src_w: usize,
    x: &AxisPlan,
    y: &AxisPlan,
    src_origin: (u32, u32),
    dst_rect: (u32, u32, usize, usize),
    scratch: &mut Scratch,
    dst: &mut [S],
) {
    let (dx0, dy0, dw, dh) = dst_rect;
    let row_len = src_w * C;
    let band = band_rows::<S::Acc>(row_len, dh);
    let acc_rows = band.min(4);
    // One allocation for both: the band intermediate, then the horizontal
    // pass's output-row accumulators (up to 4 rows at once).
    let buf = scratch.acc::<<S as Sample>::Acc>(row_len * band + dw * C * acc_rows);
    let (tmp, accrow) = buf.split_at_mut(row_len * band);

    let mut j = 0;
    while j < dh {
        let bh = band.min(dh - j);
        vpass::<S>(src, row_len, y, src_origin.1, dy0 + j as u32, bh, tmp);
        hpass::<S, C>(
            tmp, src_w, x, src_origin.0, dx0, dw, bh, accrow,
            &mut dst[j * dw * C..(j + bh) * dw * C],
        );
        j += bh;
    }
}

/// [`two_pass`] for a channel count only known at run time.
#[allow(clippy::too_many_arguments)]
fn two_pass_dyn<S: Sample>(
    src: &[S],
    src_w: usize,
    x: &AxisPlan,
    y: &AxisPlan,
    src_origin: (u32, u32),
    dst_rect: (u32, u32, usize, usize),
    nc: usize,
    scratch: &mut Scratch,
    dst: &mut [S],
) {
    let (dx0, dy0, dw, dh) = dst_rect;
    let row_len = src_w * nc;
    let band = band_rows::<S::Acc>(row_len, dh);
    let buf = scratch.acc::<<S as Sample>::Acc>(row_len * band + dw * nc);
    let (tmp, accrow) = buf.split_at_mut(row_len * band);

    let mut j = 0;
    while j < dh {
        let bh = band.min(dh - j);
        vpass::<S>(src, row_len, y, src_origin.1, dy0 + j as u32, bh, tmp);
        hpass_dyn::<S>(
            tmp, src_w, x, src_origin.0, dx0, dw, bh, nc, accrow,
            &mut dst[j * dw * nc..(j + bh) * dw * nc],
        );
        j += bh;
    }
}

/// Vertical pass, taking `src` (HWC, `row_len = src_w * C`) to `tmp`
/// (`src_w x rows`, in accumulator precision).
///
/// Tiled along `x` in 512-sample chunks so the accumulator run stays hot in L1
/// across all vertical taps even for wide images.
fn vpass<S: Sample>(
    src: &[S],
    row_len: usize,
    plan: &AxisPlan,
    src_y0: u32,
    dy0: u32,
    dh: usize,
    tmp: &mut [S::Acc],
) {
    const TILE: usize = 512;
    for j in 0..dh {
        let (start, w) = plan.taps(dy0 as usize + j);
        debug_assert!(start >= src_y0 as usize);
        let base = start - src_y0 as usize;
        let out = &mut tmp[j * row_len..(j + 1) * row_len];
        let w0 = <S::Acc as Acc>::from_weight(w[0]);

        let mut x0 = 0;
        while x0 < row_len {
            let x1 = (x0 + TILE).min(row_len);
            let out_chunk = &mut out[x0..x1];
            // First tap assigns, the rest accumulate: saves zeroing `out`.
            let row0 = &src[base * row_len + x0..base * row_len + x1];
            for (o, &v) in out_chunk.iter_mut().zip(row0.iter()) {
                *o = w0 * v.widen();
            }
            for (k, &wk) in w.iter().enumerate().skip(1) {
                let wk = <S::Acc as Acc>::from_weight(wk);
                let rowk = &src[(base + k) * row_len + x0..(base + k) * row_len + x1];
                for (o, &v) in out_chunk.iter_mut().zip(rowk.iter()) {
                    *o = *o + wk * v.widen();
                }
            }
            x0 = x1;
        }
    }
}

/// Horizontal pass with the channel count known at compile time, taking `tmp`
/// (`src_w x dh`, accumulators) to `dst` (`dw x dh`, samples).
///
/// Processes four rows at a time so tap lookups and weights are shared across
/// rows and the CPU's FMA pipelines stay full.
#[inline]
#[allow(clippy::too_many_arguments)]
fn hpass<S: Sample, const C: usize>(
    tmp: &[S::Acc],
    src_w: usize,
    plan: &AxisPlan,
    src_x0: u32,
    dx0: u32,
    dw: usize,
    dh: usize,
    accrow: &mut [S::Acc],
    dst: &mut [S],
) {
    let row_len = src_w * C;
    let out_stride = dw * C;
    let mut j = 0;
    while j + 4 <= dh {
        let r0 = &tmp[j * row_len..(j + 1) * row_len];
        let r1 = &tmp[(j + 1) * row_len..(j + 2) * row_len];
        let r2 = &tmp[(j + 2) * row_len..(j + 3) * row_len];
        let r3 = &tmp[(j + 3) * row_len..(j + 4) * row_len];
        let (a0, rest) = accrow.split_at_mut(out_stride);
        let (a1, rest) = rest.split_at_mut(out_stride);
        let (a2, rest) = rest.split_at_mut(out_stride);
        let a3 = &mut rest[..out_stride];

        for i in 0..dw {
            let (start, w) = plan.taps(dx0 as usize + i);
            debug_assert!(start >= src_x0 as usize);
            let base = (start - src_x0 as usize) * C;

            let mut acc0 = [<S::Acc as Acc>::ZERO; C];
            let mut acc1 = [<S::Acc as Acc>::ZERO; C];
            let mut acc2 = [<S::Acc as Acc>::ZERO; C];
            let mut acc3 = [<S::Acc as Acc>::ZERO; C];
            for (k, &wk) in w.iter().enumerate() {
                let wk = <S::Acc as Acc>::from_weight(wk);
                let off = base + k * C;
                let p0 = &r0[off..off + C];
                let p1 = &r1[off..off + C];
                let p2 = &r2[off..off + C];
                let p3 = &r3[off..off + C];
                for ch in 0..C {
                    acc0[ch] = acc0[ch] + wk * p0[ch];
                    acc1[ch] = acc1[ch] + wk * p1[ch];
                    acc2[ch] = acc2[ch] + wk * p2[ch];
                    acc3[ch] = acc3[ch] + wk * p3[ch];
                }
            }
            let at = i * C;
            a0[at..at + C].copy_from_slice(&acc0);
            a1[at..at + C].copy_from_slice(&acc1);
            a2[at..at + C].copy_from_slice(&acc2);
            a3[at..at + C].copy_from_slice(&acc3);
        }

        let dst4 = &mut dst[j * out_stride..(j + 4) * out_stride];
        for (o, &a) in dst4.iter_mut().zip(accrow[..4 * out_stride].iter()) {
            *o = S::narrow(a);
        }
        j += 4;
    }

    while j < dh {
        let row = &tmp[j * row_len..(j + 1) * row_len];

        // Gather-accumulate the whole output row in accumulator precision.
        for i in 0..dw {
            let (start, w) = plan.taps(dx0 as usize + i);
            debug_assert!(start >= src_x0 as usize);
            let base = (start - src_x0 as usize) * C;

            let mut acc = [<S::Acc as Acc>::ZERO; C];
            for (k, &wk) in w.iter().enumerate() {
                let wk = <S::Acc as Acc>::from_weight(wk);
                let px = &row[base + k * C..base + k * C + C];
                for ch in 0..C {
                    acc[ch] = acc[ch] + wk * px[ch];
                }
            }
            accrow[i * C..i * C + C].copy_from_slice(&acc);
        }

        // Round, clamp and narrow the row in one contiguous sweep. Doing this
        // per pixel instead - `C` samples at a time, with C often 3 - leaves it
        // scalar, and the conversion then costs more than the filter does.
        let orow = &mut dst[j * out_stride..(j + 1) * out_stride];
        for (o, &a) in orow.iter_mut().zip(accrow[..out_stride].iter()) {
            *o = S::narrow(a);
        }
        j += 1;
    }
}

/// Horizontal pass for a channel count only known at run time (fluorescence
/// stacks with more than 4 channels).
///
/// Same arithmetic as [`hpass`]; the accumulator moves to a heap buffer,
/// hoisted out of the pixel loop.
#[allow(clippy::too_many_arguments)]
fn hpass_dyn<S: Sample>(
    tmp: &[S::Acc],
    src_w: usize,
    plan: &AxisPlan,
    src_x0: u32,
    dx0: u32,
    dw: usize,
    dh: usize,
    nc: usize,
    accrow: &mut [S::Acc],
    dst: &mut [S],
) {
    let row_len = src_w * nc;
    for j in 0..dh {
        let row = &tmp[j * row_len..(j + 1) * row_len];

        for i in 0..dw {
            let (start, w) = plan.taps(dx0 as usize + i);
            let base = (start - src_x0 as usize) * nc;
            let acc = &mut accrow[i * nc..i * nc + nc];

            // With many channels the per-pixel accumulator is itself a long
            // contiguous run, so seeding it from the first tap (rather than
            // zeroing then accumulating) saves a full pass over it.
            let w0 = <S::Acc as Acc>::from_weight(w[0]);
            for (a, &v) in acc.iter_mut().zip(row[base..base + nc].iter()) {
                *a = w0 * v;
            }
            for (k, &wk) in w.iter().enumerate().skip(1) {
                let wk = <S::Acc as Acc>::from_weight(wk);
                let px = &row[base + k * nc..base + k * nc + nc];
                for (a, &v) in acc.iter_mut().zip(px.iter()) {
                    *a = *a + wk * v;
                }
            }
        }

        let orow = &mut dst[j * dw * nc..(j + 1) * dw * nc];
        for (o, &a) in orow.iter_mut().zip(accrow[..dw * nc].iter()) {
            *o = S::narrow(a);
        }
    }
}

/// Nearest-neighbour gather with compile-time channel count `C`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn nearest_copy_fixed<S: Sample, const C: usize>(
    src: &[S],
    src_w: usize,
    src_origin: (u32, u32),
    x: &AxisPlan,
    y: &AxisPlan,
    dst_rect: (u32, u32, usize, usize),
    dst: &mut [S],
) {
    let (dx0, dy0, dw, dh) = dst_rect;
    let src_x0 = src_origin.0 as usize;
    let src_y0 = src_origin.1 as usize;
    let x_starts = &x.starts[dx0 as usize..dx0 as usize + dw];
    for j in 0..dh {
        let sy = y.starts[dy0 as usize + j] as usize - src_y0;
        let srow = &src[sy * src_w * C..(sy + 1) * src_w * C];
        let orow = &mut dst[j * dw * C..(j + 1) * dw * C];
        for (out_px, &sx_raw) in orow.as_chunks_mut::<C>().0.iter_mut().zip(x_starts.iter()) {
            let sx = (sx_raw as usize - src_x0) * C;
            out_px.copy_from_slice(&srow[sx..sx + C]);
        }
    }
}

/// Nearest-neighbour as a pure gather, with no arithmetic and no float
/// round-trip.
///
/// Kept off the two-pass path so the output is byte-exact. Nearest exists so
/// that a label mask's class IDs survive untouched, and widening a u32 label
/// through an f32 accumulator would not guarantee that.
#[allow(clippy::too_many_arguments)]
fn nearest_copy<S: Sample>(
    src: &[S],
    src_w: usize,
    src_origin: (u32, u32),
    x: &AxisPlan,
    y: &AxisPlan,
    dst_rect: (u32, u32, usize, usize),
    nc: usize,
    dst: &mut [S],
) {
    let (dx0, dy0, dw, dh) = dst_rect;
    for j in 0..dh {
        let sy = y.starts[dy0 as usize + j] as usize - src_origin.1 as usize;
        let srow = &src[sy * src_w * nc..(sy + 1) * src_w * nc];
        let orow = &mut dst[j * dw * nc..(j + 1) * dw * nc];
        for i in 0..dw {
            let sx = x.starts[dx0 as usize + i] as usize - src_origin.0 as usize;
            orow[i * nc..i * nc + nc].copy_from_slice(&srow[sx * nc..sx * nc + nc]);
        }
    }
}
}
