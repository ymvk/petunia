// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Turning decoded blocks into output rows, and sequential decoding of one
//! interleaved scan a row of MCUs at a time.
//!
//! Each component's samples land in a plane one MCU row tall, padded to whole
//! MCUs. An output row is made once every component row it needs exists. That
//! is at once without vertical chroma upsampling; with it, the last chroma row
//! of an MCU row needs the first one of the next, so the output rows it covers
//! wait for the next MCU row, and the planes are kept for two MCU rows. The
//! padded planes are upsampled whole, edge samples standing in for missing
//! neighbours, and the sink takes the window of the frame it was asked for.

use std::cell::RefCell;

use std::mem::MaybeUninit;

use crate::bits::{Bits, Window};
use crate::huffman::{HuffTable, LOOKAHEAD, extend};
use crate::markers::{Frame, Scan, State, UNZIGZAG};
use crate::unstuffed::{self, ReadHead, Interval, Tables};
use crate::simd::Quantiser;
use crate::{Error, idct, reduce, simd, upsample};

/// Maximum capacity of one recycled MCU-strip buffer kept per thread.
const POOL_MAX_BUF: usize = 1 << 20;
/// Maximum number of MCU-strip buffers kept per thread.
const POOL_MAX_COUNT: usize = 16;

thread_local! {
    static PLANE_POOL: RefCell<Vec<Vec<u8>>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn take_buf(n: usize) -> Vec<u8> {
    PLANE_POOL.with(|pool| {
        let mut pool = pool.borrow_mut();
        if let Some(pos) = pool.iter().position(|b| b.capacity() >= n) {
            let mut b = pool.swap_remove(pos);
            b.clear();
            b.resize(n, 0);
            return b;
        }
        if let Some(mut b) = pool.pop() {
            b.clear();
            b.resize(n, 0);
            return b;
        }
        vec![0u8; n]
    })
}

pub(crate) fn give_buf(b: Vec<u8>) {
    if b.capacity() == 0 || b.capacity() > POOL_MAX_BUF {
        return;
    }
    PLANE_POOL.with(|pool| {
        let mut pool = pool.borrow_mut();
        if pool.len() < POOL_MAX_COUNT {
            pool.push(b);
        }
    });
}

/// How a pixel is made from the component rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Convert {
    /// Three components, YCbCr to RGB.
    YccToRgb,
    /// Three components, interleaved unchanged.
    Interleave,
    /// The first component alone.
    Gray,
    /// The first component in all three channels.
    GrayToRgb,
}

impl Convert {
    pub(crate) fn channels(self) -> usize {
        match self {
            Convert::Gray => 1,
            _ => 3,
        }
    }
}

/// Where decoded pixels go. Rows `[y0, y1)` and columns `[x0, x1)` of the
/// frame reduced `2^shift` times in each direction land in `rows`, row `y0`
/// first.
pub(crate) struct Sink<'o> {
    pub rows: Rows<'o>,
    pub x0: usize,
    pub x1: usize,
    pub y0: usize,
    pub y1: usize,
    pub shift: u32,
}

/// The output rows of a [`Sink`]. Their bytes need not be written yet, as
/// the decode writes every byte of every row in the window, and only bytes of
/// a value, before it returns `Ok`.
pub(crate) enum Rows<'o> {
    /// One buffer, the first row at `out[0]` and rows `stride` bytes apart.
    Strided { out: &'o mut [MaybeUninit<u8>], stride: usize },
    /// One slice per row.
    Each(Vec<&'o mut [MaybeUninit<u8>]>),
}

/// `bytes` as bytes to be written, for a sink over a caller's buffer.
///
/// # Safety
///
/// Every write through the view must store a value, never
/// `MaybeUninit::uninit()`, so that `bytes` stays initialised; the decoders
/// write nothing else.
#[allow(unsafe_code)]
pub(crate) unsafe fn as_uninit(bytes: &mut [u8]) -> &mut [MaybeUninit<u8>] {
    // SAFETY: `MaybeUninit<u8>` has the layout of `u8`, and the caller keeps
    // the bytes initialised.
    unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast(), bytes.len()) }
}

impl Sink<'_> {
    /// The first `len` bytes of the output row for frame row `y`.
    pub(crate) fn row(&mut self, y: usize, len: usize) -> &mut [MaybeUninit<u8>] {
        let i = y - self.y0;
        match &mut self.rows {
            Rows::Strided { out, stride } => &mut out[i * *stride..][..len],
            Rows::Each(rows) => &mut rows[i][..len],
        }
    }

    /// Fill rows `[from, y1)` of the window with mid-grey, the lenient answer
    /// to a stream that stops early.
    pub(crate) fn gray_from(&mut self, from: usize, nch: usize) {
        let w = (self.x1 - self.x0) * nch;
        for y in from.max(self.y0)..self.y1 {
            self.row(y, w).fill(MaybeUninit::new(128));
        }
    }
}

/// The sampling layout of a frame, with a single component coded block by
/// block whatever its factors.
pub(crate) struct Geometry {
    /// Per component, its sampling factors.
    pub factors: Vec<(usize, usize)>,
    pub hmax: usize,
    pub vmax: usize,
    pub mcux: usize,
    pub mcuy: usize,
}

impl Geometry {
    pub(crate) fn new(frame: &Frame) -> Result<Self, Error> {
        let factors: Vec<(usize, usize)> = if frame.comps.len() == 1 {
            vec![(1, 1)]
        } else {
            frame.comps.iter().map(|c| (usize::from(c.h), usize::from(c.v))).collect()
        };
        let hmax = factors.iter().map(|f| f.0).max().unwrap_or(1);
        let vmax = factors.iter().map(|f| f.1).max().unwrap_or(1);
        if factors.iter().any(|&(h, v)| hmax % h != 0 || vmax % v != 0) {
            return Err(Error::Unsupported("sampling factors that do not divide the largest"));
        }
        let mcux = (frame.width as usize).div_ceil(8 * hmax);
        let mcuy = (frame.height as usize).div_ceil(8 * vmax);
        Ok(Geometry { factors, hmax, vmax, mcux, mcuy })
    }
}

struct PlaneComp {
    /// The samples across and down each block makes, 8 unless the decode is
    /// scaled.
    bw: usize,
    bh: usize,
    /// The upsampling the plane still needs to reach the output, which is the
    /// ratio of the largest sampling factors to this component's, less what a
    /// scaled decode's smaller blocks absorb.
    hs: usize,
    vs: usize,
    /// The plane's width in samples, which is what it holds of each row,
    /// the bytes from one plane row to the next, and plane rows per MCU row.
    /// The stride is the width rounded up to an odd number of 64-byte lines,
    /// so that a block's eight rows fall in different cache sets, where rows
    /// of a power-of-two width would all share one.
    width: usize,
    stride: usize,
    rows: usize,
    /// The component's column the plane starts at, and how many columns
    /// the component has. A window's plane holds only the blocks its columns
    /// read, so a narrow window of a wide frame does not pay for the frame's
    /// width. The whole frame's starts at 0 and holds every column.
    base: usize,
    span: usize,
    /// Whether the output reads this component.
    needed: bool,
    /// Plane columns `[lo, hi)` the window's output columns read, and the
    /// blocks `[lo, hi)` across that cover them.
    cols: (usize, usize),
    blocks: (usize, usize),
    /// One plane per kept MCU row.
    planes: [Vec<u8>; 2],
    /// Upsampled output row, and the vertically filtered row before it.
    scratch: Vec<u8>,
    tmp: Vec<u8>,
}

/// The output stage, holding component planes for the latest MCU rows and
/// making output rows from them. A plane is indexed from its component's
/// `base` column, so sample `k` of a row is at `k - base` in the plane's.
pub(crate) struct Planes {
    comps: Vec<PlaneComp>,
    height: usize,
    mcuy: usize,
    mcu_h: usize,
    /// Output rows that wait for the next MCU row, being 2 with vertical
    /// triangle upsampling and 0 otherwise.
    defer: usize,
    /// Planes kept per component, 1 or 2, so `my & (slots - 1)` is MCU row
    /// `my`'s slot without a division.
    slots: usize,
    convert: Convert,
    /// The window's output columns, and whether they are the whole frame.
    x0: usize,
    x1: usize,
    full: bool,
    /// The next output row to make.
    next: usize,
    /// Whether a lenient decode finds each block's place from where its
    /// block position's row starts ([`Planes::block_targets`]), as a
    /// whole-frame, unscaled decode whose every component has a plane does.
    direct: bool,
}

impl Drop for Planes {
    fn drop(&mut self) {
        for c in &mut self.comps {
            give_buf(std::mem::take(&mut c.planes[0]));
            give_buf(std::mem::take(&mut c.planes[1]));
            give_buf(std::mem::take(&mut c.scratch));
            give_buf(std::mem::take(&mut c.tmp));
        }
    }
}

impl Planes {
    /// The output stage for output columns `[x0, x1)` of the frame reduced
    /// `2^shift` times.
    ///
    /// A block of the reduced decode makes `8 >> shift` samples across, times
    /// the component's upsampling ratio up to 8, so a subsampled component
    /// decodes straight to the output's resolution where it can and is
    /// upsampled only by what is left.
    pub(crate) fn new(frame: &Frame, g: &Geometry, convert: Convert, x0: usize, x1: usize, shift: u32) -> Self {
        let bs = 8 >> shift;
        // A block makes the largest power of two up to 8 that divides the
        // samples its share of the output needs, so the upsampling left over
        // is a whole ratio: `min(n, 8)` for the ratios of 1, 2 and 4, and
        // `bs` for a ratio of 3.
        let block = |n: usize| 1usize << n.trailing_zeros().min(3);
        let sizes: Vec<(usize, usize)> =
            g.factors.iter().map(|&(h, v)| (block(bs * (g.hmax / h)), block(bs * (g.vmax / v)))).collect();
        let ratios: Vec<(usize, usize)> = g
            .factors
            .iter()
            .zip(&sizes)
            .map(|(&(h, v), &(bw, bh))| (bs * (g.hmax / h) / bw, bs * (g.vmax / v) / bh))
            .collect();
        let defer = if ratios.iter().any(|r| matches!(r, (1, 2) | (2, 2))) { 2 } else { 0 };
        let slots = if defer > 0 { 2 } else { 1 };
        let out_width = g.mcux * bs * g.hmax;
        let full = x0 == 0 && x1 == reduced(frame.width, shift);
        let comps: Vec<PlaneComp> = g
            .factors
            .iter()
            .enumerate()
            .map(|(i, &(h, v))| {
                let ((bw, bh), (hs, vs)) = (sizes[i], ratios[i]);
                let span = g.mcux * bw * h;
                // The triangle filter also reads one neighbour each side.
                let cols = match hs {
                    1 => (x0, x1),
                    2 if vs <= 2 => ((x0 / 2).saturating_sub(1), ((x1 - 1) / 2 + 2).min(span)),
                    _ => (x0 / hs, (x1 - 1) / hs + 1),
                };
                let blocks = (cols.0 / bw, cols.1.div_ceil(bw));
                let (base, width) = if full { (0, span) } else { (blocks.0 * bw, (blocks.1 - blocks.0) * bw) };
                let stride = 64 * (width.div_ceil(64).max(1) | 1);
                let plane = stride * bh * v;
                // Buffers only for what the output reads: [`comp_row`] fills
                // `tmp` when it filters vertically and `scratch` when the row
                // it returns is wider than the plane's.
                let needed = i == 0 || !matches!(convert, Convert::Gray | Convert::GrayToRgb);
                let buf = |used: bool, n: usize| if needed && used { take_buf(n) } else { Vec::new() };
                PlaneComp {
                    bw,
                    bh,
                    hs,
                    vs,
                    width,
                    stride,
                    rows: bh * v,
                    base,
                    span,
                    needed,
                    cols,
                    blocks,
                    planes: [buf(true, plane), buf(slots == 2, plane)],
                    // The whole frame's rows are doubled whole, to the padded
                    // width. A window's hold its own columns.
                    scratch: buf(!matches!((hs, vs), (1, 1) | (1, 2)), if full { out_width } else { x1 - x0 }),
                    tmp: buf(matches!((hs, vs), (1, 2) | (2, 2)), width),
                }
            })
            .collect();
        let direct = full && sizes.iter().all(|&s| s == (8, 8)) && comps.iter().all(|c| c.needed);
        Planes {
            comps,
            height: reduced(frame.height, shift),
            mcuy: g.mcuy,
            mcu_h: bs * g.vmax,
            defer,
            slots,
            convert,
            x0,
            x1,
            full,
            next: 0,
            direct,
        }
    }

    /// Whether block column `bx` of component `c` feeds the output.
    pub(crate) fn wants(&self, c: usize, bx: usize) -> bool {
        let p = &self.comps[c];
        p.needed && bx >= p.blocks.0 && bx < p.blocks.1
    }

    /// The MCU columns `[lo, hi)` holding every block the output reads.
    pub(crate) fn mcu_cols(&self, factors: &[(usize, usize)]) -> (usize, usize) {
        let mut lo = usize::MAX;
        let mut hi = 0;
        for (p, &(h, _)) in self.comps.iter().zip(factors) {
            if p.needed {
                lo = lo.min(p.blocks.0 / h);
                hi = hi.max(p.blocks.1.div_ceil(h));
            }
        }
        (lo, hi)
    }

    /// The first MCU row the window's rows read, one above the window's first
    /// MCU row when vertical filtering reaches into it.
    pub(crate) fn first_mcu_row(&self, y0: usize) -> usize {
        (y0 / self.mcu_h).saturating_sub(usize::from(self.defer > 0))
    }

    /// Start making rows at MCU row `my`, the rows above it never decoded.
    pub(crate) fn start_at(&mut self, my: usize) {
        self.next = my * self.mcu_h;
    }

    /// The last MCU row a window ending at frame row `y1` needs.
    pub(crate) fn mcu_rows_for(&self, y1: usize) -> usize {
        (y1.div_ceil(self.mcu_h) + usize::from(self.defer > 0)).min(self.mcuy)
    }

    /// For each block position of the MCU `places`, where block column 0 of MCU
    /// row `my` goes and the plane's stride, having checked that every block
    /// column of the row, `mcux` MCUs across, fits its plane.
    fn block_targets(&mut self, my: usize, places: &[BlockPlace], mcux: usize, out: &mut Vec<(*mut u8, usize)>) {
        out.clear();
        let slot = my & (self.slots - 1);
        for &BlockPlace { comp, h, by, .. } in places {
            let p = &mut self.comps[usize::from(comp)];
            let first = usize::from(by) * p.bh * p.stride;
            let last = first + (mcux * usize::from(h) - 1) * p.bw + 7 * p.stride + 8;
            let plane = &mut p.planes[slot];
            assert!(p.base == 0 && last <= plane.len(), "a block past its plane");
            // From the buffer's own pointer, which takes no reference to the
            // samples, so the starts of a plane's block rows stay valid side by
            // side.
            out.push((plane.as_mut_ptr().wrapping_add(first), p.stride));
        }
    }

    /// Transform block `(bx, by)` of component `c` in MCU row `my` into its
    /// place in the plane using the non-zero coefficient index bitmask `used`.
    /// The block's DC coefficient comes dequantised and its AC coefficients as
    /// coded, which `q` dequantises.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn transform_masked(&mut self, c: usize, my: usize, bx: usize, by: usize, coef: &mut [i32; 64], used: usize, q: &Quantiser) {
        let p = &mut self.comps[c];
        let (bw, bh, width) = (p.bw, p.bh, p.stride);
        let out = &mut p.planes[my & (self.slots - 1)][by * bh * width + bx * bw - p.base..];
        match ((bw, bh) == (8, 8), used != 0) {
            (true, true) => simd::idct_masked(coef, used, q, out, width),
            (true, false) => idct::dc_only(coef[0], out, width),
            (false, _) => {
                simd::dequantise(coef, q);
                reduce::block(coef, used != 0, bw, bh, out, width)
            }
        }
    }

    /// [`Planes::transform_coded`] of block row `by` of component `c` in MCU
    /// row `my`, from its coded blocks `row` (the frame's columns, block 0
    /// first) and their fills. The blocks the window reads go to a vector
    /// kernel a row at a time where there is one.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn transform_row_coded(&mut self, c: usize, my: usize, by: usize, row: &[[i16; 64]], fills: &[u64], q: &Quantiser, coef: &mut [i32; 64]) {
        let sparse = c > 0 && self.convert == Convert::YccToRgb;
        let slot = my & (self.slots - 1);
        let p = &mut self.comps[c];
        if !p.needed {
            return;
        }
        let (b0, b1) = (p.blocks.0, p.blocks.1.min(row.len()));
        if b0 >= b1 {
            return;
        }
        if (p.bw, p.bh) == (8, 8) {
            let start = by * 8 * p.stride + b0 * 8 - p.base;
            if simd::idct_row_coded(&row[b0..b1], &fills[b0..b1], q, sparse, &mut p.planes[slot][start..], p.stride) {
                return;
            }
        }
        for bx in b0..b1 {
            self.transform_coded(c, my, bx, by, &row[bx], q, fills[bx] != 0, coef);
        }
    }

    /// Transform block `(bx, by)` of component `c` in MCU row `my` into its
    /// place in the plane, from its coded coefficients `blk`, which `q`
    /// (made by [`Quantiser::coded`]) dequantises, for a block
    /// [`Planes::transform_row_coded`] leaves to it.
    /// `has_ac` says whether any AC coefficient was coded, and `coef` is
    /// scratch.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn transform_coded(&mut self, c: usize, my: usize, bx: usize, by: usize, blk: &[i16; 64], q: &Quantiser, has_ac: bool, coef: &mut [i32; 64]) {
        let sparse = c > 0 && self.convert == Convert::YccToRgb;
        let p = &mut self.comps[c];
        let (bw, bh, width) = (p.bw, p.bh, p.stride);
        let out = &mut p.planes[my & (self.slots - 1)][by * bh * width + bx * bw - p.base..];
        for ((o, &x), &m) in coef.iter_mut().zip(blk).zip(&q.ac) {
            *o = i32::from(x).wrapping_mul(m);
        }
        match ((bw, bh) == (8, 8), has_ac) {
            (true, true) if sparse => simd::idct_chroma(coef, out, width),
            (true, true) => simd::idct(coef, out, width),
            (true, false) => idct::dc_only(coef[0], out, width),
            (false, _) => reduce::block(coef, has_ac, bw, bh, out, width),
        }
    }

    /// Make every output row that MCU row `my` completes.
    pub(crate) fn finish_mcu_row(&mut self, my: usize, sink: &mut Sink<'_>) {
        let h = self.mcu_h;
        let to = if self.defer == 0 || my + 1 == self.mcuy { (my + 1) * h } else { (my + 1) * h - self.defer };
        for y in self.next..to.min(self.height).min(sink.y1) {
            if y >= sink.y0 {
                self.emit(y, sink);
            }
            self.next = y + 1;
        }
    }

    /// Fill the rows not yet made with mid-grey.
    pub(crate) fn gray_rest(&self, sink: &mut Sink<'_>) {
        sink.gray_from(self.next, self.convert.channels());
    }

    /// Make output row `y` (inside the frame and the sink's rows).
    fn emit(&mut self, y: usize, sink: &mut Sink<'_>) {
        let (x0, x1) = (self.x0, self.x1);
        let out = sink.row(y, (x1 - x0) * self.convert.channels());
        let row = RowCtx { slots: self.slots, mcuy: self.mcuy, x0, x1, full: self.full };
        match self.convert {
            Convert::Gray | Convert::GrayToRgb => {
                let r0 = comp_row(&mut self.comps[0], y, row);
                if self.convert == Convert::Gray {
                    crate::color::copy(r0, out);
                } else {
                    simd::gray_to_rgb(r0, out);
                }
            }
            Convert::YccToRgb | Convert::Interleave => {
                let [a, b, c] = &mut self.comps[..] else { unreachable!("three components") };
                let r0 = comp_row(a, y, row);
                let r1 = comp_row(b, y, row);
                let r2 = comp_row(c, y, row);
                if self.convert == Convert::YccToRgb {
                    simd::ycc_to_rgb(r0, r1, r2, out);
                } else {
                    simd::interleave3(r0, r1, r2, out);
                }
            }
        }
    }
}

/// A frame size reduced `2^shift` times, rounding up.
pub(crate) fn reduced(n: u32, shift: u32) -> usize {
    (n as usize).div_ceil(1 << shift)
}

/// Plane row `g` of a component (counting from the top of the frame), from
/// the slot its MCU row lives in.
fn plane_row(planes: &[Vec<u8>; 2], rows: usize, width: usize, stride: usize, g: usize, slots: usize) -> &[u8] {
    let slot = (g / rows) % slots;
    let local = g % rows;
    &planes[slot][local * stride..local * stride + width]
}

/// What making a component row needs from the output stage.
#[derive(Clone, Copy)]
struct RowCtx {
    slots: usize,
    mcuy: usize,
    x0: usize,
    x1: usize,
    full: bool,
}

/// The window's columns of the row of component `c` for output row `y`.
/// Ratios of 2 use the triangle filters; any other ratio repeats the nearest
/// sample.
fn comp_row(c: &mut PlaneComp, y: usize, r: RowCtx) -> &[u8] {
    let PlaneComp { hs, vs, rows, width, stride, base, span, cols, planes, scratch, tmp, .. } = c;
    let (hs, vs, rows, width, stride, base, span, (lo, hi)) = (*hs, *vs, *rows, *width, *stride, *base, *span, *cols);
    let row = |g: usize| plane_row(planes, rows, width, stride, g, r.slots);
    let (x0, x1) = (r.x0, r.x1);
    match (hs, vs) {
        (1, 1) => &row(y)[x0 - base..x1 - base],
        (2, 1) => {
            if r.full {
                upsample::h2(row(y), scratch);
                return &scratch[x0..x1];
            }
            upsample::h2_window(row(y), base, span, x0, x1, scratch);
            scratch
        }
        (1, 2) | (2, 2) => {
            let g = y / 2;
            let last = r.mcuy * rows - 1;
            let near = if y.is_multiple_of(2) { g.saturating_sub(1) } else { (g + 1).min(last) };
            let (lo, hi) = (lo - base, hi - base);
            upsample::v2(&row(g)[lo..hi], &row(near)[lo..hi], &mut tmp[lo..hi]);
            if hs == 1 {
                return &tmp[x0 - base..x1 - base];
            }
            if r.full {
                upsample::h2(tmp, scratch);
                return &scratch[x0..x1];
            }
            upsample::h2_window(tmp, base, span, x0, x1, scratch);
            scratch
        }
        _ => {
            let src = row(y / vs);
            for (o, x) in scratch.iter_mut().zip(x0..x1) {
                *o = src[x / hs - base];
            }
            &scratch[..x1 - x0]
        }
    }
}

/// Per component, what an interleaved sequential scan decodes it with.
struct SeqComp<'a> {
    /// The quantisation table in natural order, then 0 for the spare slot of
    /// [`unstuffed::block`].
    qt: [i32; 65],
    dc: &'a HuffTable,
    ac: &'a HuffTable,
    fast_ac: &'a [i32; 1 << LOOKAHEAD],
    tables: Tables<'a>,
    pred: i32,
}

/// One interleaved sequential scan holding every component.
///
/// A strict decode reads through [`Bits`], a lenient one through
/// [`unstuffed`]; both make the same pixels from the same data.
pub(crate) struct Sequential<'a> {
    data: &'a [u8],
    /// Where the scan's coded data starts.
    entropy: usize,
    bits: Bits<'a>,
    comps: Vec<SeqComp<'a>>,
    /// Per component, its quantisation table as the transforms take it; kept
    /// beside `comps`, whose fields the entropy loop reads.
    quant: Vec<Quantiser>,
    /// Scan order, as indices into `comps`.
    order: Vec<usize>,
    /// The blocks of an MCU in scan order, for [`Sequential::mcu_lenient`].
    places: Vec<BlockPlace>,
    factors: Vec<(usize, usize)>,
    /// Blocks per MCU.
    blocks: usize,
    mcux: usize,
    mcuy: usize,
    restart: usize,
    planes: Planes,
    strict: bool,
}

impl<'a> Sequential<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        data: &'a [u8],
        entropy: usize,
        st: &'a State,
        frame: &Frame,
        scan: &Scan,
        convert: Convert,
        strict: bool,
        sink: &Sink<'_>,
    ) -> Result<Self, Error> {
        let g = Geometry::new(frame)?;
        let mut comps = Vec::with_capacity(frame.comps.len());
        for (i, c) in frame.comps.iter().enumerate() {
            let sc = scan.comps.iter().find(|s| s.comp == i).ok_or(Error::Corrupt("scan component"))?;
            let q = st.qt[usize::from(c.tq)].ok_or(Error::Corrupt("missing quantisation table"))?;
            let dc = st.dc[sc.td].as_deref().ok_or(Error::Corrupt("missing DC Huffman table"))?;
            let ac = st.ac[sc.ta].as_deref().ok_or(Error::Corrupt("missing AC Huffman table"))?;
            let fast_ac = ac.fast_ac.as_deref().ok_or(Error::Corrupt("AC table without its fast lookup"))?;
            let mut qt = [0i32; 65];
            for (d, &s) in qt.iter_mut().zip(&q) {
                *d = i32::from(s);
            }
            let (dc_parts, ac_parts) = (dc.sequential(), ac.sequential());
            let ac_spans = ac_parts.spans.as_deref().ok_or(Error::Corrupt("AC table without its spans"))?;
            let tables = Tables { dc, ac, dc_codes: &dc_parts.codes, ac_codes: &ac_parts.codes, ac_spans, ac_long: &ac_parts.long };
            comps.push(SeqComp { qt, dc, ac, fast_ac, tables, pred: 0 });
        }
        let planes = Planes::new(frame, &g, convert, sink.x0, sink.x1, sink.shift);
        let mut bits = Bits::new(data, entropy);
        if !sequential_scan(scan) {
            bits.fault();
        }
        let quant = comps.iter().map(|c| Quantiser::new(c.qt.first_chunk().expect("65 entries"))).collect();
        Ok(Sequential {
            data,
            entropy,
            bits,
            comps,
            quant,
            order: scan.comps.iter().map(|s| s.comp).collect(),
            places: scan
                .comps
                .iter()
                .flat_map(|s| {
                    let (h, v) = g.factors[s.comp];
                    // At most four components, and factors of at most 4.
                    (0..v).flat_map(move |by| {
                        (0..h).map(move |bx| BlockPlace { comp: s.comp as u8, h: h as u8, bx: bx as u8, by: by as u8 })
                    })
                })
                .collect(),
            blocks: g.factors.iter().map(|&(h, v)| h * v).sum(),
            factors: g.factors,
            mcux: g.mcux,
            mcuy: g.mcuy,
            restart: usize::from(st.restart),
            planes,
            strict,
        })
    }

    /// Decode the frame into `sink`. A lenient decode that meets corrupt or
    /// missing data fills the rows it could not make with mid-grey.
    ///
    /// Every MCU row up to the window's last is entropy-decoded, since the
    /// stream offers no way past one, but only the rows and blocks the window
    /// reads are transformed.
    pub(crate) fn run(&mut self, sink: &mut Sink<'_>) -> Result<(), Error> {
        if self.strict {
            return crate::simd::entropy(self, sink, Self::run_rows);
        }
        crate::simd::entropy(self, sink, Self::run_rows_lenient)
    }

    /// [`Sequential::run_rows`] for a lenient decode, which never looks at
    /// what a restart interval leaves unread.
    #[inline(always)]
    fn run_rows_lenient(&mut self, sink: &mut Sink<'_>) -> Result<(), Error> {
        let mut coef = [0i32; 65];
        let first = self.planes.first_mcu_row(sink.y0);
        let (mut iv, mut cur) = Interval::new(self.data, self.entropy, self.blocks, take_buf(0));
        // MCUs before the next restart marker.
        let mut left = self.restart;
        let mut outcome = Ok(());
        let mut starts = Vec::with_capacity(self.places.len());
        for my in 0..self.planes.mcu_rows_for(sink.y1) {
            let mut result = Ok(());
            if self.planes.direct && my >= first {
                self.planes.block_targets(my, &self.places, self.mcux, &mut starts);
            } else {
                starts.clear();
            }
            for mx in 0..self.mcux {
                if self.restart > 0 {
                    if left == 0 {
                        let Some(next) = iv.restart() else {
                            result = Err(Error::Corrupt("missing restart marker"));
                            break;
                        };
                        cur = next;
                        for c in &mut self.comps {
                            c.pred = 0;
                        }
                        left = self.restart;
                    }
                    left -= 1;
                }
                cur = iv.ready(cur);
                result = self.mcu_lenient(&mut cur, iv.bytes(), my, mx, my >= first, &mut coef, &starts);
                if result.is_err() {
                    break;
                }
            }
            if result.is_ok() && iv.ran_out(&cur) {
                result = Err(Error::Truncated("entropy-coded data"));
            }
            if let Err(e) = result {
                outcome = self.fail(e, sink);
                break;
            }
            self.planes.finish_mcu_row(my, sink);
        }
        give_buf(iv.into_bytes());
        outcome
    }

    #[inline(always)]
    fn run_rows(&mut self, sink: &mut Sink<'_>) -> Result<(), Error> {
        let mut coef = [0i32; 64];
        let mut done = 0usize;
        let first = self.planes.first_mcu_row(sink.y0);
        for my in 0..self.planes.mcu_rows_for(sink.y1) {
            let mut result = Ok(());
            for mx in 0..self.mcux {
                if self.restart > 0 && done > 0 && done.is_multiple_of(self.restart) {
                    result = self.restart_interval();
                }
                if result.is_ok() {
                    result = self.mcu(my, mx, my >= first, &mut coef);
                }
                if result.is_err() {
                    break;
                }
                done += 1;
            }
            if my + 1 == self.mcuy {
                self.bits.finish();
            }
            if result.is_ok() && self.bits.ran_out() {
                result = Err(Error::Truncated("entropy-coded data"));
            } else if result.is_ok() && self.strict && self.bits.faulted() {
                result = Err(Error::Corrupt("entropy-coded data"));
            }
            if let Err(e) = result {
                return self.fail(e, sink);
            }
            self.planes.finish_mcu_row(my, sink);
        }
        Ok(())
    }

    /// Decode the window from restart intervals that start at `starts`, the
    /// offset into the data of each interval's first entropy-coded byte, in
    /// frame order. Only the intervals the window overlaps are read, so the
    /// restart interval must divide a row of MCUs.
    pub(crate) fn run_segments(&mut self, starts: &dyn crate::Segments, sink: &mut Sink<'_>) -> Result<(), Error> {
        crate::simd::entropy(self, (starts, sink), Self::run_segments_inner)
    }

    /// [`Sequential::run_segments`] in the body [`crate::simd::entropy`]
    /// compiles.
    #[inline(always)]
    fn run_segments_inner(&mut self, (starts, sink): (&dyn crate::Segments, &mut Sink<'_>)) -> Result<(), Error> {
        let ri = self.restart;
        if ri == 0 || !self.mcux.is_multiple_of(ri) {
            return Err(Error::Unsupported("segments whose restart interval does not divide a row of MCUs"));
        }
        let per_row = self.mcux / ri;
        if starts.count() != per_row * self.mcuy {
            return Err(Error::Corrupt("the segment table does not match the frame"));
        }
        let (lo, hi) = self.planes.mcu_cols(&self.factors);
        let (k0, k1) = (lo / ri, hi.div_ceil(ri));
        let mut coef = [0i32; 64];
        let mut lenient_coef = [0i32; 65];
        let mut spare = Vec::new();
        let first = self.planes.first_mcu_row(sink.y0);
        self.planes.start_at(first);
        for my in first..self.planes.mcu_rows_for(sink.y1) {
            for k in k0..k1 {
                let at = starts
                    .start(my * per_row + k)
                    .and_then(|at| usize::try_from(at).ok())
                    .ok_or(Error::Corrupt("segment offset"))?;
                if at > self.data.len() {
                    return self.fail(Error::Corrupt("segment offset past the data"), sink);
                }
                if !self.strict {
                    let (mut iv, mut cur) = Interval::new(self.data, at, self.blocks, std::mem::take(&mut spare));
                    for c in &mut self.comps {
                        c.pred = 0;
                    }
                    for mx in k * ri..(k + 1) * ri {
                        cur = iv.ready(cur);
                        if let Err(e) = self.mcu_lenient(&mut cur, iv.bytes(), my, mx, true, &mut lenient_coef, &[]) {
                            return self.fail(e, sink);
                        }
                    }
                    if iv.ran_out(&cur) {
                        return self.fail(Error::Truncated("a restart interval"), sink);
                    }
                    spare = iv.into_bytes();
                    continue;
                }
                self.bits = Bits::new(self.data, at);
                for c in &mut self.comps {
                    c.pred = 0;
                }
                for mx in k * ri..(k + 1) * ri {
                    if let Err(e) = self.mcu(my, mx, true, &mut coef) {
                        return self.fail(e, sink);
                    }
                }
                self.bits.finish();
                if self.bits.ran_out() {
                    return self.fail(Error::Truncated("a restart interval"), sink);
                }
                if self.strict && self.bits.faulted() {
                    return self.fail(Error::Corrupt("a restart interval"), sink);
                }
            }
            self.planes.finish_mcu_row(my, sink);
        }
        Ok(())
    }

    fn fail(&self, e: Error, sink: &mut Sink<'_>) -> Result<(), Error> {
        if self.strict {
            return Err(e);
        }
        self.planes.gray_rest(sink);
        Ok(())
    }

    fn restart_interval(&mut self) -> Result<(), Error> {
        if !self.bits.restart()? {
            return Err(Error::Corrupt("missing restart marker"));
        }
        for c in &mut self.comps {
            c.pred = 0;
        }
        Ok(())
    }

    /// Decode MCU `(mx, my)`, transforming the blocks the output reads when
    /// `transform` is set.
    #[inline(always)]
    fn mcu(&mut self, my: usize, mx: usize, transform: bool, coef: &mut [i32; 64]) -> Result<(), Error> {
        for &ci in &self.order {
            let (h, v) = self.factors[ci];
            let c = &mut self.comps[ci];
            for by in 0..v {
                for bx in 0..h {
                    let used = self.bits.with_window(|bits, w| {
                        let qt = c.qt.first_chunk().expect("65 entries");
                        coefficients(bits, w, c.dc, c.ac, c.fast_ac, qt, &mut c.pred, coef)
                    })?;
                    let bx = mx * h + bx;
                    if transform && self.planes.wants(ci, bx) {
                        self.planes.transform_masked(ci, my, bx, by, coef, used, &self.quant[ci]);
                    }
                    // A block with no AC coefficient wrote only its DC one, which
                    // the transform reads and leaves, so resetting it resets the
                    // block. Background is mostly such blocks.
                    if used == 0 {
                        coef[0] = 0;
                    } else {
                        *coef = [0; 64];
                    }
                }
            }
        }
        Ok(())
    }

    /// [`Sequential::mcu`] for a lenient decode, reading with `cur` from
    /// `bytes`. `coef` is all zero on entry, the spare slot aside, and left so.
    /// `starts` is empty, or holds [`Planes::block_targets`] for row `my`,
    /// where the blocks go.
    #[inline(always)]
    #[allow(unsafe_code, clippy::too_many_arguments)]
    fn mcu_lenient(
        &mut self,
        cur: &mut ReadHead,
        bytes: &[u8],
        my: usize,
        mx: usize,
        transform: bool,
        coef: &mut [i32; 65],
        starts: &[(*mut u8, usize)],
    ) -> Result<(), Error> {
        // One loop over the MCU's blocks rather than one per component and
        // row of blocks, whose short exits a predictor misses.
        for (j, &BlockPlace { comp, h, bx, by }) in self.places.iter().enumerate() {
            let (comp, by) = (usize::from(comp), usize::from(by));
            let c = &mut self.comps[comp];
            let used = unstuffed::block(cur, bytes, &c.tables, &c.qt, &mut c.pred, coef)?;
            let bx = mx * usize::from(h) + usize::from(bx);
            let block = coef.first_chunk_mut::<64>().expect("65 entries");
            if let Some(&(row, stride)) = starts.get(j) {
                // SAFETY: `block_targets` took `row` from the plane buffer's
                // own pointer, which takes no reference to its samples, and
                // checked that every block column's eight rows lie in that
                // buffer. No slice of the plane is made until the MCU row
                // ends, so this one is the only reference to those bytes while
                // the block is written.
                let out = unsafe { std::slice::from_raw_parts_mut(row.add(bx * 8), 7 * stride + 8) };
                if used != 0 {
                    simd::idct_masked(block, used, &self.quant[comp], out, stride);
                } else {
                    idct::dc_only(block[0], out, stride);
                }
            } else if transform && self.planes.wants(comp, bx) {
                self.planes.transform_masked(comp, my, bx, by, block, used, &self.quant[comp]);
            }
            // Only what the block can have set, which is rows 0 to 3 when it
            // coded nothing below them, and of those columns 0 to 3 when it
            // coded nothing right of them either. The transforms write no
            // more of it than dequantising its coded coefficients in place.
            if used & 32 != 0 {
                *block = [0; 64];
            } else if used & 4 != 0 {
                block[..32].fill(0);
            } else {
                for row in block[..32].as_chunks_mut::<8>().0 {
                    row[..4].fill(0);
                }
            }
        }
        Ok(())
    }
}

/// A block of an MCU. It names the block's component, the component's
/// horizontal sampling factor, and the block's column and row within the
/// component's part of the MCU, a byte each, so the MCU loop keeps one word of
/// it across a block's decode.
#[derive(Clone, Copy)]
struct BlockPlace {
    comp: u8,
    h: u8,
    bx: u8,
    by: u8,
}

/// Whether a scan of a sequential frame has the spectral selection and
/// successive approximation fields T.81 fixes for it (0 to 63, and 0).
pub(crate) fn sequential_scan(scan: &Scan) -> bool {
    scan.ss == 0 && scan.se == 63 && scan.ah == 0 && scan.al == 0
}

/// Decode one block's coefficients into `c` (all zero on entry) in natural
/// order, the DC coefficient dequantised by `qt[0]` and the AC coefficients as
/// coded. Returns whether any AC coefficient was coded.
#[inline(always)]
pub(crate) fn decode_block(
    bits: &mut Bits<'_>,
    dc: &HuffTable,
    ac: &HuffTable,
    qt: &[i32; 64],
    pred: &mut i32,
    c: &mut [i32; 64],
) -> Result<bool, Error> {
    let fast = ac.fast_ac.as_deref().ok_or(Error::Corrupt("AC table without its fast lookup"))?;
    // The buffered bits stay in registers for the block, going back to the
    // reader only around a refill and at the end.
    bits.with_window(|bits, w| coefficients(bits, w, dc, ac, fast, qt, pred, c)).map(|used| used != 0)
}

/// [`decode_block`] with the reader's bits taken out as `w`. Returns the
/// bitwise OR of the natural indices of all coded AC coefficients (0 when none
/// was coded; bit 5 marks rows 4..7, bit 2 marks columns 4..7).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn coefficients(
    bits: &mut Bits<'_>,
    w: &mut Window,
    dc: &HuffTable,
    ac: &HuffTable,
    fast: &[i32; 1 << LOOKAHEAD],
    qt: &[i32; 64],
    pred: &mut i32,
    c: &mut [i32; 64],
) -> Result<usize, Error> {
    *w = bits.refill_window(*w);
    let s = u32::from(dc.decode_window(w)?);
    if s > 16 {
        return Err(Error::Corrupt("DC magnitude category"));
    }
    *pred = pred.wrapping_add(extend(w.get(s), s));
    c[0] = pred.wrapping_mul(qt[0]);
    let mut k = 1usize;
    let mut used = 0usize;
    while k < 64 {
        *w = bits.refill_window(*w);
        let f = fast[w.peek(LOOKAHEAD) as usize];
        // A coefficient's entry; an end of block goes the long way.
        if f >> 16 != 0 {
            k += ((f >> 8) & 15) as usize;
            let z = UNZIGZAG[k.min(63)] & 63;
            c[z] = f >> 16;
            w.consume_low(f as u32);
            k += 1;
            used |= z;
            // A fast entry takes at most LOOKAHEAD of the 32 or more bits the
            // refill left, so a second lookup needs no refill. A code it does
            // not answer goes to the long path below after one.
            if k >= 64 {
                break;
            }
            let f = fast[w.peek(LOOKAHEAD) as usize];
            if f >> 16 != 0 {
                k += ((f >> 8) & 15) as usize;
                let z = UNZIGZAG[k.min(63)] & 63;
                c[z] = f >> 16;
                w.consume_low(f as u32);
                k += 1;
                used |= z;
                continue;
            }
            *w = bits.refill_window(*w);
        }
        let sym = ac.decode_window(w)?;
        let (r, s) = (usize::from(sym >> 4), u32::from(sym & 15));
        if s != 0 {
            k += r;
            let z = UNZIGZAG[k & 63] & 63;
            c[z] = extend(w.get(s), s);
            k += 1;
            used |= z;
        } else if r == 15 {
            k += 16;
        } else {
            break;
        }
    }
    // A run or zero run past the last coefficient lands on the last one.
    if k > 64 {
        bits.fault();
    }
    Ok(used)
}
