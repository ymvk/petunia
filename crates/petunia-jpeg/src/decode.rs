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
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
use crate::lanes::{Lanes, Pair};
use crate::unstuffed::{self, ReadHead, Interval, Tables};
use crate::simd::Quantiser;
use crate::{Error, idct, reduce, simd, upsample};

/// Room on the stack for a block of coefficients that starts a cache line.
///
/// Vector loads that straddle two lines cost a few percent of a decode. Where
/// a plain local lies depends on the depth of the stack, and on a thread of a
/// pool also on the size of the program's thread-local storage. A local of an
/// aligned type would have the whole frame realigned, which costs the decode
/// loop a register.
pub(crate) struct Room([i32; 65 + 15]);

impl Room {
    pub(crate) fn new() -> Self {
        Room([0; 65 + 15])
    }

    /// The block, of up to 65 coefficients, all zero at first.
    pub(crate) fn block<const N: usize>(&mut self) -> &mut [i32; N] {
        let at = self.0.as_ptr().align_offset(64).min(15);
        self.0[at..].first_chunk_mut().expect("65 entries past any offset")
    }
}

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

    /// The part of the sink that takes rows `[y0, y1)`, which are among its own.
    pub(crate) fn between(&mut self, y0: usize, y1: usize) -> Sink<'_> {
        let rows = y0 - self.y0..y1 - self.y0;
        let rows = match &mut self.rows {
            Rows::Strided { out, stride } => {
                let end = (rows.end * *stride).min(out.len());
                Rows::Strided { out: &mut out[rows.start * *stride..end], stride: *stride }
            }
            Rows::Each(each) => Rows::Each(each[rows].iter_mut().map(|r| &mut **r).collect()),
        };
        Sink { rows, x0: self.x0, x1: self.x1, y0, y1, shift: self.shift }
    }

    /// The sink cut before each of the rows `cuts`, which are among its own and
    /// in order.
    pub(crate) fn split(&mut self, cuts: &[usize]) -> Vec<Sink<'_>> {
        let (x0, x1, shift, first) = (self.x0, self.x1, self.shift, self.y0);
        let ends = cuts.iter().copied().chain([self.y1]);
        let mut y0 = first;
        let mut bands = Vec::with_capacity(cuts.len() + 1);
        match &mut self.rows {
            Rows::Strided { out, stride } => {
                let mut rest = &mut **out;
                for y1 in ends {
                    let n = ((y1 - y0) * *stride).min(rest.len());
                    let (out, more) = std::mem::take(&mut rest).split_at_mut(n);
                    rest = more;
                    bands.push(Sink { rows: Rows::Strided { out, stride: *stride }, x0, x1, y0, y1, shift });
                    y0 = y1;
                }
            }
            Rows::Each(each) => {
                let mut rest = &mut each[..];
                for y1 in ends {
                    let (rows, more) = std::mem::take(&mut rest).split_at_mut(y1 - y0);
                    rest = more;
                    let rows = Rows::Each(rows.iter_mut().map(|r| &mut **r).collect());
                    bands.push(Sink { rows, x0, x1, y0, y1, shift });
                    y0 = y1;
                }
            }
        }
        bands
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

    /// The output rows an MCU row makes.
    pub(crate) fn mcu_h(&self) -> usize {
        self.mcu_h
    }

    /// Whether output rows read the MCU rows beside their own, being smoothed
    /// down the frame.
    pub(crate) fn smoothed(&self) -> bool {
        self.defer > 0
    }

    /// The block columns `[first, last)` of component `c` that the output reads
    /// of an MCU row, or none. One `outside` the output's rows gives it only
    /// what is smoothed.
    pub(crate) fn wanted(&self, c: usize, outside: bool) -> (usize, usize) {
        let p = &self.comps[c];
        if !p.needed || (outside && p.vs != 2) { (0, 0) } else { p.blocks }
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

    /// Where block `(bx, by)` of component `c` in MCU row `my` goes and the
    /// plane's stride, for a component whose blocks make 8 by 8 samples.
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    #[inline(always)]
    fn whole_block(&mut self, c: usize, my: usize, bx: usize, by: usize) -> Option<(&mut [u8], usize)> {
        let p = &mut self.comps[c];
        let at = by * 8 * p.stride + bx * 8 - p.base;
        ((p.bw, p.bh) == (8, 8)).then(|| (&mut p.planes[my & (self.slots - 1)][at..], p.stride))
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
pub(crate) struct SeqComp<'a> {
    /// The quantisation table in natural order, then 0 for the spare slot of
    /// [`unstuffed::block`].
    qt: [i32; 65],
    dc: &'a HuffTable,
    ac: &'a HuffTable,
    fast_ac: &'a [i32; 1 << LOOKAHEAD],
    pub(crate) tables: Tables<'a>,
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    pair: (&'a std::sync::Arc<HuffTable>, &'a std::sync::Arc<HuffTable>),
    pred: i32,
}

/// What `scan` decodes component `i` of `frame` with.
pub(crate) fn component<'a>(st: &'a State, frame: &Frame, scan: &Scan, i: usize) -> Result<SeqComp<'a>, Error> {
    let sc = scan.comps.iter().find(|s| s.comp == i).ok_or(Error::Corrupt("scan component"))?;
    let q = st.qt[usize::from(frame.comps[i].tq)].ok_or(Error::Corrupt("missing quantisation table"))?;
    let dc = st.dc[sc.td].as_ref().ok_or(Error::Corrupt("missing DC Huffman table"))?;
    let ac = st.ac[sc.ta].as_ref().ok_or(Error::Corrupt("missing AC Huffman table"))?;
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    let pair = (dc, ac);
    let fast_ac = ac.fast_ac.as_deref().ok_or(Error::Corrupt("AC table without its fast lookup"))?;
    let mut qt = [0i32; 65];
    for (d, &s) in qt.iter_mut().zip(&q) {
        *d = i32::from(s);
    }
    let (dc_parts, ac_parts) = (dc.sequential(), ac.sequential());
    let ac_spans = ac_parts.spans.as_deref().ok_or(Error::Corrupt("AC table without its spans"))?;
    let tables = Tables { dc, ac, dc_codes: &dc_parts.codes, ac_codes: &ac_parts.codes, ac_spans, ac_long: &ac_parts.long };
    Ok(SeqComp {
        qt,
        dc,
        ac,
        fast_ac,
        tables,
        #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
        pair,
        pred: 0,
    })
}

/// The blocks of an MCU in scan order.
pub(crate) fn places(scan: &Scan, g: &Geometry) -> Vec<BlockPlace> {
    scan.comps
        .iter()
        .flat_map(|s| {
            let (h, v) = g.factors[s.comp];
            // At most four components, and factors of at most 4.
            (0..v).flat_map(move |by| (0..h).map(move |bx| BlockPlace { comp: s.comp as u8, h: h as u8, bx: bx as u8, by: by as u8 }))
        })
        .collect()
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
        let comps = (0..frame.comps.len()).map(|i| component(st, frame, scan, i)).collect::<Result<Vec<_>, _>>()?;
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
            places: places(scan, &g),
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
            #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
            if crate::simd::bits_available() {
                // SAFETY: the CPU has the features, checked just above.
                #[allow(unsafe_code)]
                return unsafe { self.run_rows_bits::<true>(sink) };
            }
            return self.run_rows(sink);
        }
        #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
        if let Some(mut ready) = self.lanes(
            self.planes.mcu_rows_for(sink.y1) * self.mcux,
            (8 * (self.data.len() - self.entropy.min(self.data.len()))) as f32 / (self.mcux * self.mcuy * self.blocks) as f32,
        ) {
            let outcome = self.run_rows_lanes(&mut ready, sink);
            ready.lanes.give();
            return outcome;
        }
        #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
        if crate::simd::bits_available() {
            // SAFETY: the CPU has the features, checked just above.
            #[allow(unsafe_code)]
            return unsafe { self.run_rows_bits::<false>(sink) };
        }
        self.run_rows_lenient(sink)
    }

    /// [`Sequential::run_rows`] when `STRICT` and
    /// [`Sequential::run_rows_lenient`] when not, compiled with AVX2, BMI1,
    /// BMI2, LZCNT and POPCNT.
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    fn run_rows_bits<const STRICT: bool>(&mut self, sink: &mut Sink<'_>) -> Result<(), Error> {
        if STRICT { self.run_rows(sink) } else { self.run_rows_lenient(sink) }
    }

    /// [`Sequential::run_rows`] for a lenient decode, which never looks at
    /// what a restart interval leaves unread.
    #[inline(always)]
    fn run_rows_lenient(&mut self, sink: &mut Sink<'_>) -> Result<(), Error> {
        let mut coef_room = Room::new();
        let coef = coef_room.block::<65>();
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
                result = self.mcu_lenient(&mut cur, iv.bytes(), my, mx, my >= first, coef, &starts);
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
        let mut coef_room = Room::new();
        let coef = coef_room.block::<64>();
        let mut done = 0usize;
        let first = self.planes.first_mcu_row(sink.y0);
        for my in 0..self.planes.mcu_rows_for(sink.y1) {
            let mut result = Ok(());
            for mx in 0..self.mcux {
                if self.restart > 0 && done > 0 && done.is_multiple_of(self.restart) {
                    result = self.restart_interval();
                }
                if result.is_ok() {
                    result = self.mcu(my, mx, my >= first, coef);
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
        #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
        if crate::simd::bits_available() {
            // SAFETY: the CPU has the features, checked just above.
            #[allow(unsafe_code)]
            return unsafe { self.run_segments_bits(starts, sink) };
        }
        self.run_segments_inner(starts, sink)
    }

    /// [`Sequential::run_segments_inner`] compiled with AVX2, BMI1, BMI2,
    /// LZCNT and POPCNT.
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    fn run_segments_bits(&mut self, starts: &dyn crate::Segments, sink: &mut Sink<'_>) -> Result<(), Error> {
        self.run_segments_inner(starts, sink)
    }

    /// The body of [`Sequential::run_segments`].
    #[inline(always)]
    fn run_segments_inner(&mut self, starts: &dyn crate::Segments, sink: &mut Sink<'_>) -> Result<(), Error> {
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
        let mut coef_room = Room::new();
        let coef = coef_room.block::<64>();
        let mut lenient_coef_room = Room::new();
        let lenient_coef = lenient_coef_room.block::<65>();
        let mut spare = Vec::new();
        let first = self.planes.first_mcu_row(sink.y0);
        self.planes.start_at(first);
        let last = self.planes.mcu_rows_for(sink.y1);
        #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
        let mut wait = 0;
        #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
        let mut ready = if !self.strict && Lanes::fits(ri * self.blocks) { self.lanes((last - first) * (k1 - k0) * ri, 60.) } else { None };
        for my in first..last {
            for k in k0..k1 {
                #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
                if let Some(ready) = &mut ready {
                    if !ready.lanes.ready() && wait > 0 {
                        wait -= 1;
                    } else if !ready.lanes.ready() {
                        let across = k1 - k0;
                        let n = ri * self.blocks;
                        let got = ready.lanes.intervals(self.data, n, ((last - my) * across - (k - k0)) * n, |j, _| {
                            let j = k - k0 + j;
                            usize::try_from(starts.start((my + j / across) * per_row + k0 + j % across)?).ok()
                        });
                        wait = if got.is_none() { 3 } else { 0 };
                    }
                    if ready.lanes.ready() {
                        for c in &mut self.comps {
                            c.pred = 0;
                        }
                        for mx in k * ri..(k + 1) * ri {
                            self.mcu_ready(ready, my, mx, true, lenient_coef, &[]);
                        }
                        continue;
                    }
                }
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
                        if let Err(e) = self.mcu_lenient(&mut cur, iv.bytes(), my, mx, true, lenient_coef, &[]) {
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
                    if let Err(e) = self.mcu(my, mx, true, coef) {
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
        #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
        if let Some(ready) = ready {
            ready.lanes.give();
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

/// MCUs decoded before a sparse stretch is looked at again.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
const SPARSE_MCUS: usize = 32;

/// What a decode from [`Lanes`] keeps beside them.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
struct Ready {
    lanes: Box<Lanes>,
    /// Per component, its quantisation table.
    quant: Vec<simd::Coded>,
}

#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
impl Sequential<'_> {
    /// Lanes for a decode of `mcus` MCUs whose blocks take about `bits` each,
    /// where they pay.
    fn lanes(&self, mcus: usize, bits: f32) -> Option<Ready> {
        if self.restart > 0 && !Lanes::suit(self.restart * self.blocks) {
            return None;
        }
        let quant = self.comps.iter().map(|c| simd::Coded::new(&Quantiser::coded(c.qt.first_chunk()?))).collect::<Option<_>>()?;
        let pairs: Vec<Pair> = self
            .places
            .iter()
            .map(|p| {
                let (dc, ac) = self.comps[usize::from(p.comp)].pair;
                (dc.clone(), ac.clone())
            })
            .collect();
        Some(Ready { lanes: Lanes::take(pairs, mcus * self.blocks, bits)?, quant })
    }

    /// [`Sequential::run_rows_lenient`] with its blocks from `ready`, but for
    /// those the lanes leave.
    fn run_rows_lanes(&mut self, ready: &mut Ready, sink: &mut Sink<'_>) -> Result<(), Error> {
        let mut coef_room = Room::new();
        let coef = coef_room.block::<65>();
        let first = self.planes.first_mcu_row(sink.y0);
        let rows = self.planes.mcu_rows_for(sink.y1);
        let (mut iv, mut cur) = Interval::new(self.data, self.entropy, self.blocks, take_buf(0));
        let mut mcus = rows * self.mcux;
        // MCUs before the next restart marker, none before the first interval.
        let mut left = 0;
        // The next interval's start, where it is known.
        let mut next = Some(Some(self.entropy));
        let n = self.restart * self.blocks;
        let short = self.restart > 0 && Lanes::fits(n);
        // MCUs, or intervals when they are short, to decode before the lanes
        // are tried again, and how often they had nothing.
        let (mut wait, mut misses) = (0usize, 0u32);
        // The MCUs of a stretch too sparse for the lanes, and the bits before it.
        let mut since = (0, 0);
        let mut outcome = Ok(());
        let mut starts = Vec::with_capacity(self.places.len());
        for my in 0..rows {
            let mut result = Ok(());
            if self.planes.direct && my >= first {
                self.planes.block_targets(my, &self.places, self.mcux, &mut starts);
            } else {
                starts.clear();
            }
            for mx in 0..self.mcux {
                if self.restart > 0 && left == 0 {
                    if !ready.lanes.ready() {
                        let Some(at) = next.take().unwrap_or_else(|| iv.next_start()) else {
                            result = Err(Error::Corrupt("missing restart marker"));
                            break;
                        };
                        if short && wait == 0 {
                            match ready.lanes.intervals(self.data, n, mcus * self.blocks, |_, end| end.map_or(Some(at), |e| e.next_interval())) {
                                Some((_, end)) => {
                                    next = Some(end.next_interval());
                                    misses = 0;
                                }
                                None if ready.lanes.sparse() => wait = 4,
                                None => {
                                    misses += 1;
                                    wait = 1 << misses.min(8);
                                }
                            }
                        }
                        if !ready.lanes.ready() {
                            cur = iv.start(at);
                            wait = if short { wait.saturating_sub(1) } else { 0 };
                        }
                    }
                    for c in &mut self.comps {
                        c.pred = 0;
                    }
                    left = self.restart;
                }
                if !short && !ready.lanes.ready() {
                    if wait == 0 && since.0 > 0 {
                        // A read head moves back over the zeros past the end.
                        let bits = iv.passed(&cur).saturating_sub(since.1);
                        ready.lanes.note(bits as f32 / (since.0 * self.blocks) as f32);
                        since.0 = 0;
                    }
                    if wait == 0 && ready.lanes.sparse() {
                        // Longer each time in a row the lanes did not pay.
                        let mcus = SPARSE_MCUS << ready.lanes.poor;
                        wait = mcus - 1;
                        since = (mcus, iv.passed(&cur));
                    } else if wait == 0 {
                        cur = iv.ahead(cur, ready.lanes.reach());
                        let most = if self.restart > 0 { left.min(mcus) } else { mcus } * self.blocks;
                        if ready.lanes.guess(&iv, cur.pos(), most) {
                            misses = 0;
                        } else {
                            misses += 1;
                            wait = 8 << misses.min(8);
                        }
                    } else {
                        wait -= 1;
                    }
                }
                left = left.saturating_sub(1);
                mcus -= 1;
                if ready.lanes.ready() {
                    self.mcu_ready(ready, my, mx, my >= first, coef, &starts);
                    if !short && !ready.lanes.ready() {
                        cur = ReadHead::at(iv.bytes(), ready.lanes.end());
                    }
                    continue;
                }
                cur = iv.ready(cur);
                result = self.mcu_lenient(&mut cur, iv.bytes(), my, mx, my >= first, coef, &starts);
                if result.is_err() {
                    break;
                }
            }
            if result.is_ok() && !ready.lanes.ready() && iv.ran_out(&cur) {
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

    /// [`Sequential::mcu_lenient`] of an MCU whose blocks are ready.
    #[inline(always)]
    #[allow(unsafe_code)]
    fn mcu_ready(&mut self, ready: &mut Ready, my: usize, mx: usize, transform: bool, coef: &mut [i32; 65], starts: &[(*mut u8, usize)]) {
        for (j, &BlockPlace { comp, h, bx, by }) in self.places.iter().enumerate() {
            let (comp, by) = (usize::from(comp), usize::from(by));
            let Some(r) = ready.lanes.next() else { return };
            let c = &mut self.comps[comp];
            c.pred = c.pred.wrapping_add(i32::from(r.c[0]));
            let dc = c.pred.wrapping_mul(c.qt[0]);
            let bx = mx * usize::from(h) + usize::from(bx);
            let dc_only = r.dc_only();
            let place = if let Some(&(row, stride)) = starts.get(j) {
                // SAFETY: as in `mcu_lenient`.
                Some((unsafe { std::slice::from_raw_parts_mut(row.add(bx * 8), 7 * stride + 8) }, stride))
            } else if transform && self.planes.wants(comp, bx) {
                self.planes.whole_block(comp, my, bx, by)
            } else {
                r.clear();
                continue;
            };
            // Past 16 bits a DC coefficient can overflow the transform, which a
            // block with no other then has to go without.
            match (place, i16::try_from(c.pred), i16::try_from(dc)) {
                (Some((out, stride)), ..) if dc_only => {
                    idct::dc_only(dc, out, stride);
                    r.c[0] = 0;
                    continue;
                }
                (Some((out, stride)), Ok(pred), Ok(_)) => {
                    r.c[0] = pred;
                    simd::idct_coded(&r.c, &ready.quant[comp], out, stride);
                }
                (place, ..) => {
                    let flat = r.c[1..].iter().fold(0, |any, &x| any | x) == 0;
                    for (o, &x) in coef.iter_mut().zip(&r.c) {
                        *o = i32::from(x);
                    }
                    coef[0] = dc;
                    let block = coef.first_chunk_mut::<64>().expect("65 entries");
                    match place {
                        Some((out, stride)) if flat => idct::dc_only(dc, out, stride),
                        Some((out, stride)) => simd::idct_masked(block, 63, &self.quant[comp], out, stride),
                        None => self.planes.transform_masked(comp, my, bx, by, block, if flat { 0 } else { 63 }, &self.quant[comp]),
                    }
                    *coef = [0; 65];
                }
            }
            r.clear();
        }
    }
}

/// A block of an MCU. It names the block's component, the component's
/// horizontal sampling factor, and the block's column and row within the
/// component's part of the MCU, a byte each, so the MCU loop keeps one word of
/// it across a block's decode.
#[derive(Clone, Copy)]
pub(crate) struct BlockPlace {
    pub(crate) comp: u8,
    pub(crate) h: u8,
    pub(crate) bx: u8,
    pub(crate) by: u8,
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

// Miri lacks an instruction of the transforms.
#[cfg(all(test, target_arch = "aarch64", not(petunia_force_scalar), not(miri)))]
mod tests {
    use super::{Sink, *};
    use crate::drawn::{self, Rng, seeds};
    use crate::{Window, sink};

    #[test]
    fn the_lanes_make_the_pixels_the_plain_path_makes() {
        let (mut whole, mut parts) = (0, 0);
        for seed in seeds(400, 0) {
            let mut r = Rng::new(seed);
            let blocks = 200 + r.below(1200);
            let restart = [0, 0, 60, 120, 180, 1000][r.below(6)];
            let sound = r.one_in(3);
            let mut d = drawn::sequential(&mut r, blocks, restart, sound);
            if !sound && !r.one_in(4) {
                d.damage(&mut r);
            }
            let (st, frame, scan, at) = drawn::open(&d.data);
            let shift = if r.one_in(3) { r.below(4) as u32 } else { 0 };
            let (w, h) = (frame.width.div_ceil(1 << shift), frame.height.div_ceil(1 << shift));
            let mut win = Window { x0: 0, y0: 0, x1: w, y1: h };
            if r.one_in(2) {
                (win.x0, win.y0) = (r.below(w as usize) as u32, r.below(h as usize) as u32);
                win.x1 = win.x0 + 1 + r.below((w - win.x0) as usize) as u32;
                win.y1 = win.y0 + 1 + r.below((h - win.y0) as usize) as u32;
            }
            let convert = if frame.comps.len() == 1 { Convert::Gray } else { Convert::Interleave };
            let row = (win.x1 - win.x0) as usize * convert.channels();
            let decoded = |f: &dyn Fn(&mut Sequential<'_>, &mut Sink<'_>) -> Result<(), Error>| {
                let mut out = vec![0x5A; row * (win.y1 - win.y0) as usize];
                let mut s = sink(&mut out, row, win, w, h, convert, shift).unwrap();
                let mut q = Sequential::new(&d.data, at, &st, &frame, &scan, convert, false, &s).unwrap();
                let done = f(&mut q, &mut s);
                drop(q);
                (format!("{done:?}"), out)
            };
            let plain = decoded(&|q, s| q.run_rows_lenient(s));
            // The first decode of a small frame with its tables has no lanes.
            let ready = decoded(&|q, _| {
                q.lanes(q.mcux * q.mcuy, 100.);
                match q.lanes(q.mcux * q.mcuy, 100.) {
                    Some(l) => l.lanes.give(),
                    None => return Err(Error::Unsupported("no lanes")),
                }
                Ok(())
            });
            whole += usize::from(ready.0 == "Ok(())");
            assert!(decoded(&|q, s| q.run(s)) == plain, "seed {seed}");
            let Ok(starts) = crate::restart_starts(&d.data) else { continue };
            // Without lanes, on a thread of its own, and with them.
            let part = |lanes: bool| {
                decoded(&|q, s| {
                    if lanes {
                        q.lanes(q.mcux * q.mcuy, 60.);
                    }
                    q.run_segments(&starts, s)
                })
            };
            let alone = std::thread::scope(|s| s.spawn(|| part(false)).join().unwrap());
            assert!(part(true) == alone, "segments of seed {seed}");
            parts += usize::from(alone.0 == "Ok(())" && restart > 0);
        }
        assert!(whole > 150 && parts > 10, "{whole} {parts}");
    }
}
