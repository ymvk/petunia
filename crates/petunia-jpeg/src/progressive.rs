// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Frames coded over several scans (T.81 G.1.2), progressive or sequential.
//!
//! Every scan adds to a store of each block's quantised coefficients, kept as
//! `i16` in natural order over the frame's grid of whole MCUs, and to each
//! block's fill, a mask of the zigzag positions whose coefficient is not zero.
//! A scan holding several components is interleaved and runs over MCUs; a scan
//! of one component runs over that component's own blocks. Once the last scan
//! is read, the blocks are dequantised and transformed a row of MCUs at a time
//! into the same output stage sequential decoding uses.
//!
//! A lenient decode of a progressive frame first tries all its scans side by
//! side ([`abreast`]), which holds the coefficients of a few MCU rows only. The
//! store of the whole frame is for what that leaves: a frame with an error in
//! a scan, a strict decode, and several sequential scans.
//!
//! A lenient decode reads a progressive frame's scans from a copy of their
//! data with the stuffed bytes taken out ([`crate::unstuffed`]), with a loop of
//! its own for each kind of scan. A refinement goes from one nonzero
//! coefficient to the next by the fill, gathers a block's correction bits as
//! it passes them, and applies them once the block is done. A strict decode,
//! and a frame of several sequential scans, read through [`crate::bits`],
//! which also judges what a strict decode refuses.

mod abreast;

use crate::bits::{Bits, Window};
use crate::decode::{Convert, Geometry, Planes, Sink, decode_block, give_buf, sequential_scan, take_buf};
use crate::unstuffed::{Interval, ReadHead};
use crate::huffman::{HuffTable, LOOKAHEAD, extend};
use crate::markers::{Coding, Frame, Scan, State, Stop, UNZIGZAG, walk};
use crate::Error;

/// Quantisation table of all ones, so a sequential block decodes to its raw
/// coefficients.
const ONES: [i32; 64] = [1; 64];

struct Store {
    /// Per component, 64 coefficients per block, blocks in rows of `stride`.
    blocks: Vec<Vec<i16>>,
    /// Per component and block, the block's fill, a mask of the zigzag
    /// positions 1 to 63 whose coefficient is not zero.
    fill: Vec<Vec<u64>>,
    stride: Vec<usize>,
    preds: Vec<i32>,
    eobrun: u32,
}

thread_local! {
    /// Coefficient buffers of finished frames, each with its fills, kept for
    /// the next frame on this thread. A fresh buffer of that size costs more
    /// to map and first touch than a kept one costs to zero.
    static KEPT: std::cell::RefCell<Vec<(Vec<i16>, Vec<u64>)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The most coefficients a kept buffer holds, and the most buffers kept.
const KEEP_COEFFICIENTS: usize = 1 << 19;
const KEEP_COUNT: usize = 3;

/// A zeroed buffer of `n` coefficients and its zeroed fills, kept ones first.
/// A fresh buffer large enough asks for large pages, which its first touches,
/// the first scan's block by block, then fault in far fewer times.
fn take_store(n: usize) -> (Vec<i16>, Vec<u64>) {
    let kept = KEPT.with(|k| {
        let mut k = k.borrow_mut();
        k.iter().position(|(b, _)| b.capacity() >= n).map(|i| k.swap_remove(i))
    });
    match kept {
        Some((mut b, mut z)) => {
            b.clear();
            b.resize(n, 0);
            z.clear();
            z.resize(n / 64, 0);
            (b, z)
        }
        None => {
            let b = vec![0i16; n];
            petunia_kernels::mem::prefer_large_pages(&b);
            (b, vec![0u64; n / 64])
        }
    }
}

impl Store {
    /// Zeroed coefficients for `rows` MCU rows.
    fn new(frame: &Frame, g: &Geometry, rows: usize) -> Result<Store, Error> {
        let mut store = Store { blocks: Vec::new(), fill: Vec::new(), stride: Vec::new(), preds: vec![0; frame.comps.len()], eobrun: 0 };
        for &(h, v) in &g.factors {
            let stride = g.mcux * h;
            let n = stride.checked_mul(rows * v).and_then(|b| b.checked_mul(64));
            let n = n.ok_or(Error::Output("frame too large to allocate"))?;
            let (b, z) = take_store(n);
            store.blocks.push(b);
            store.fill.push(z);
            store.stride.push(stride);
        }
        Ok(store)
    }

    /// Zero the first `rows` MCU rows.
    fn clear(&mut self, g: &Geometry, rows: usize) {
        for (c, &(_, v)) in g.factors.iter().enumerate() {
            let n = rows * v * self.stride[c];
            self.blocks[c][..64 * n].fill(0);
            self.fill[c][..n].fill(0);
        }
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        let parts = std::mem::take(&mut self.blocks).into_iter().zip(std::mem::take(&mut self.fill));
        KEPT.with(|k| {
            let mut k = k.borrow_mut();
            for (b, z) in parts {
                // A scan that failed may have kept a buffer.
                if (1..=KEEP_COEFFICIENTS).contains(&b.capacity()) && k.len() < KEEP_COUNT {
                    k.push((b, z));
                }
            }
        });
    }
}

/// Decode every scan of a frame from the first one, at `entropy`, and make the
/// output rows into `sink`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode(
    data: &[u8],
    st: &mut State,
    frame: &Frame,
    first: crate::markers::Scan,
    entropy: usize,
    convert: Convert,
    strict: bool,
    sink: &mut Sink<'_>,
) -> Result<(), Error> {
    let g = Geometry::new(frame)?;
    // The quantisation tables in force at the first scan.
    let mut qts = Vec::with_capacity(frame.comps.len());
    for c in &frame.comps {
        let q = st.qt[usize::from(c.tq)].ok_or(Error::Corrupt("missing quantisation table"))?;
        qts.push(crate::simd::Quantiser::coded(&q.map(i32::from)));
    }
    if frame.coding == Coding::Progressive && !strict && abreast::decode(data, st.clone(), frame, &g, &first, entropy, &qts, convert, sink) {
        return Ok(());
    }
    let store = scan_after_scan(data, st, frame, &g, first, entropy, strict)?;
    let mut planes = Planes::new(frame, &g, convert, sink.x0, sink.x1, sink.shift);
    let mut coef = [0i32; 64];
    let first = planes.first_mcu_row(sink.y0);
    planes.start_at(first);
    for my in first..planes.mcu_rows_for(sink.y1) {
        planes.transform_store_row(&store, my, my, &g, &qts, &mut coef);
        planes.finish_mcu_row(my, sink);
    }
    Ok(())
}

/// The coefficients of a whole frame, from one scan after another. Leniently,
/// they are what the scans gave up to an error.
fn scan_after_scan(
    data: &[u8],
    st: &mut State,
    frame: &Frame,
    g: &Geometry,
    first: Scan,
    entropy: usize,
    strict: bool,
) -> Result<Store, Error> {
    let progressive = frame.coding == Coding::Progressive;
    let mut store = Store::new(frame, g, g.mcuy)?;
    let mut scan = first;
    let mut pos = entropy;
    let mut copy = take_buf(0);
    // Per component, whether a scan has coded its DC coefficients, and per
    // coefficient the bit position successive approximation has reached, or
    // -1 before any scan codes it.
    let mut coded = vec![false; frame.comps.len()];
    let mut reached = vec![[-1i8; 64]; frame.comps.len()];
    loop {
        if progressive && strict && !in_order(&scan, &mut reached) {
            return Err(Error::Corrupt("progressive scans out of order"));
        }
        let (result, marker) = if progressive && !strict {
            scan_unstuffed(data, pos, st, frame, g, &scan, &mut store, &mut copy)
        } else {
            let mut bits = Bits::new(data, pos);
            let mut result = decode_scan(&mut bits, st, frame, g, &scan, &mut store, progressive);
            if result.is_ok() && bits.ran_out() {
                result = Err(Error::Truncated("entropy-coded data"));
            } else if result.is_ok() && strict && bits.faulted() {
                result = Err(Error::Corrupt("entropy-coded data"));
            }
            let marker = if result.is_ok() { bits.marker_start() } else { 0 };
            (result, marker)
        };
        if let Err(e) = result {
            if strict {
                return Err(e);
            }
            // Leniently, the image is what the scans read so far.
            break;
        }
        if scan.ss == 0 && scan.ah == 0 {
            for s in &scan.comps {
                coded[s.comp] = true;
            }
        }
        match walk(data, marker, st) {
            Ok(_) if strict && st.irregular => {
                return Err(Error::Corrupt("bytes or markers a well-formed stream lacks"));
            }
            Ok(Stop::Scan(next, at)) => {
                scan = next;
                pos = at;
            }
            Ok(Stop::End) => break,
            Err(e) if strict => return Err(e),
            Err(_) => break,
        }
    }
    give_buf(copy);
    if strict && coded.contains(&false) {
        return Err(Error::Corrupt("a component that no scan codes"));
    }
    Ok(store)
}

impl Planes {
    /// Transform the blocks of MCU row `my`, which is row `at` of `store`.
    fn transform_store_row(&mut self, store: &Store, my: usize, at: usize, g: &Geometry, qts: &[crate::simd::Quantiser], coef: &mut [i32; 64]) {
        for (c, &(h, v)) in g.factors.iter().enumerate() {
            let stride = store.stride[c];
            let (blocks, fills) = (store.blocks[c].as_chunks::<64>().0, &store.fill[c]);
            for by in 0..v {
                let first = (at * v + by) * stride;
                let row = first..first + g.mcux * h;
                self.transform_row_coded(c, my, by, &blocks[row.clone()], &fills[row], &qts[c], coef);
            }
        }
    }
}

/// Whether a progressive scan follows the scans before it (T.81 G.1.1.1.1).
/// A component's DC coefficient comes first, a first scan codes coefficients
/// no scan has coded yet, and a refinement adds the one bit below where the
/// last scan of each coefficient stopped. Records the scan in `reached`.
fn in_order(scan: &Scan, reached: &mut [[i8; 64]]) -> bool {
    let (ss, se) = (usize::from(scan.ss), usize::from(scan.se).min(63));
    let mut ok = scan.ah == 0 || scan.al + 1 == scan.ah;
    for s in &scan.comps {
        let r = &mut reached[s.comp];
        if ss > 0 && r[0] < 0 {
            ok = false;
        }
        for k in r.iter_mut().take(se + 1).skip(ss) {
            let expect = if scan.ah == 0 { -1 } else { scan.ah as i8 };
            ok &= *k == expect;
            *k = scan.al as i8;
        }
    }
    ok
}

fn decode_scan(
    bits: &mut Bits<'_>,
    st: &State,
    frame: &Frame,
    g: &Geometry,
    scan: &Scan,
    store: &mut Store,
    progressive: bool,
) -> Result<(), Error> {
    let (ss, se, ah, al) = (usize::from(scan.ss), usize::from(scan.se), scan.ah, scan.al);
    if progressive {
        if ss > se || se > 63 || al > 13 || (ss == 0 && se != 0) {
            return Err(Error::Corrupt("progressive scan parameters"));
        }
        if ss > 0 && scan.comps.len() != 1 {
            return Err(Error::Corrupt("an AC scan of several components"));
        }
    } else if !sequential_scan(scan) {
        bits.fault();
    }
    let tables: Vec<(Option<&HuffTable>, Option<&HuffTable>)> =
        scan.comps.iter().map(|s| (st.dc[s.td].as_deref(), st.ac[s.ta].as_deref())).collect();
    let need_dc = !progressive || (ss == 0 && ah == 0);
    let need_ac = !progressive || ss > 0;
    for &(dc, ac) in &tables {
        if (need_dc && dc.is_none()) || (need_ac && ac.is_none()) {
            return Err(Error::Corrupt("missing Huffman table"));
        }
    }
    for s in &scan.comps {
        store.preds[s.comp] = 0;
    }
    store.eobrun = 0;
    let restart = usize::from(st.restart);
    let mut coef = [0i32; 64];
    let mut done = 0usize;
    let mut step = |bits: &mut Bits<'_>, store: &mut Store| -> Result<(), Error> {
        if restart > 0 && done > 0 && done.is_multiple_of(restart) {
            // An end-of-band run may not reach past its interval.
            if store.eobrun > 0 {
                bits.fault();
            }
            if !bits.restart()? {
                return Err(Error::Corrupt("missing restart marker"));
            }
            for s in &scan.comps {
                store.preds[s.comp] = 0;
            }
            store.eobrun = 0;
        }
        done += 1;
        Ok(())
    };

    if scan.comps.len() > 1 {
        // Interleaved, over whole MCUs.
        for my in 0..g.mcuy {
            for mx in 0..g.mcux {
                step(bits, store)?;
                for (s, &(dc, ac)) in scan.comps.iter().zip(&tables) {
                    let (h, v) = g.factors[s.comp];
                    let stride = store.stride[s.comp];
                    for by in 0..v {
                        for bx in 0..h {
                            let at = ((my * v + by) * stride + mx * h + bx) * 64;
                            let pred = &mut store.preds[s.comp];
                            let blk: &mut [i16; 64] =
                                (&mut store.blocks[s.comp][at..at + 64]).try_into().unwrap();
                            if !progressive {
                                full_block(bits, dc.unwrap(), ac.unwrap(), pred, blk, &mut coef)?;
                                store.fill[s.comp][at / 64] = fill_of(blk);
                            } else if ah == 0 {
                                dc_first(bits, dc.unwrap(), pred, blk, al)?;
                            } else {
                                dc_refine(bits, blk, al);
                            }
                        }
                    }
                }
            }
        }
        bits.finish();
        return Ok(());
    }

    // One component, over its own blocks.
    let s = scan.comps[0];
    let (dc, ac) = tables[0];
    let (h, v) = g.factors[s.comp];
    let (width, height) = (frame.width as usize, frame.height as usize);
    let bw = (width * h).div_ceil(g.hmax * 8);
    let bh = (height * v).div_ceil(g.vmax * 8);
    let stride = store.stride[s.comp];
    for by in 0..bh {
        for bx in 0..bw {
            step(bits, store)?;
            let at = (by * stride + bx) * 64;
            let Store { blocks, fill: fills, preds, eobrun, .. } = store;
            let blk: &mut [i16; 64] = (&mut blocks[s.comp][at..at + 64]).try_into().unwrap();
            let fill = &mut fills[s.comp][at / 64];
            if !progressive {
                full_block(bits, dc.unwrap(), ac.unwrap(), &mut preds[s.comp], blk, &mut coef)?;
                *fill = fill_of(blk);
            } else if ss == 0 {
                if ah == 0 {
                    dc_first(bits, dc.unwrap(), &mut preds[s.comp], blk, al)?;
                } else {
                    dc_refine(bits, blk, al);
                }
            } else if ah == 0 {
                if *eobrun > 0 {
                    *eobrun -= 1;
                } else {
                    ac_first(bits, ac.unwrap(), blk, fill, ss, se, al, eobrun)?;
                }
            } else {
                ac_refine(bits, ac.unwrap(), blk, fill, ss, se, al, eobrun)?;
            }
        }
    }
    // Nor past its scan.
    if store.eobrun > 0 {
        bits.fault();
    }
    bits.finish();
    Ok(())
}

/// A whole sequential block, stored as raw coefficients.
fn full_block(
    bits: &mut Bits<'_>,
    dc: &HuffTable,
    ac: &HuffTable,
    pred: &mut i32,
    blk: &mut [i16; 64],
    coef: &mut [i32; 64],
) -> Result<(), Error> {
    *coef = [0; 64];
    decode_block(bits, dc, ac, &ONES, pred, coef)?;
    for (o, &x) in blk.iter_mut().zip(coef.iter()) {
        *o = x as i16;
    }
    Ok(())
}

/// The fill of a block, its nonzero AC coefficients, from the block.
fn fill_of(blk: &[i16; 64]) -> u64 {
    (1..64).filter(|&k| blk[UNZIGZAG[k]] != 0).fold(0, |m, k| m | 1 << k)
}

/// Per zigzag position, the coefficient's index in natural order, a byte each
/// so the table takes one cache line.
const NATURAL_AT: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut k = 0;
    while k < 64 {
        t[k] = UNZIGZAG[k] as u8;
        k += 1;
    }
    t
};

/// The natural index of zigzag position `k & 63`. The masks tell the compiler
/// both indices are in bounds, which spares the hot loops their checks.
#[inline(always)]
fn natural(k: usize) -> usize {
    usize::from(NATURAL_AT[k & 63]) & 63
}

/// Write `v` at zigzag position `k` of `blk` and keep `fill` in step with it.
/// Position 0 is the DC coefficient, which the fill leaves out.
#[inline(always)]
fn put(blk: &mut [i16; 64], fill: &mut u64, k: usize, v: i16) {
    blk[natural(k)] = v;
    if k != 0 {
        let b = 1u64 << k;
        *fill = if v != 0 { *fill | b } else { *fill & !b };
    }
}

/// Per byte value and `n` below 8, the position of its `n`th set bit (from
/// 0), or 8 when it has `n` or fewer.
const NTH_IN_BYTE: [[u8; 8]; 256] = {
    let mut t = [[8u8; 8]; 256];
    let mut b = 0;
    while b < 256 {
        let (mut seen, mut i) = (0, 0);
        while i < 8 {
            if b >> i & 1 == 1 {
                t[b][seen] = i as u8;
                seen += 1;
            }
            i += 1;
        }
        b += 1;
    }
    t
};

/// The position of the `n`th set bit of `x` (from 0, `n` below 64), or 64 when
/// `x` has `n` or fewer, found by byte counts instead of a loop over the bits.
#[inline(always)]
fn nth_bit(x: u64, n: u32) -> usize {
    const ONES: u64 = 0x0101_0101_0101_0101;
    // Set bits per byte, then their running sums: byte j holds the count in
    // bytes 0 to j.
    let pairs = x - ((x >> 1) & 0x5555_5555_5555_5555);
    let quads = (pairs & 0x3333_3333_3333_3333) + ((pairs >> 2) & 0x3333_3333_3333_3333);
    let bytes = (quads + (quads >> 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    let sums = bytes.wrapping_mul(ONES);
    // The first byte whose running sum passes `n`: each sum is at most 64, so
    // adding 127 - n to it sets its top bit exactly when it passes `n`.
    let past = (sums + ONES * u64::from(127 - n)) & (ONES << 7);
    let j = (past.trailing_zeros() as usize / 8).min(7);
    // The count in the bytes below `j`; shifting a byte up first makes it 0
    // for `j` = 0 without a branch.
    let before = (((sums << 8) >> (8 * j)) & 0xFF) as u32;
    let within = NTH_IN_BYTE[((x >> (8 * j)) & 0xFF) as usize][(n.wrapping_sub(before) & 7) as usize];
    let pos = 8 * j + usize::from(within);
    if past == 0 { 64 } else { pos }
}

/// Zigzag positions `lo` to `hi` as a mask, both included (`lo <= hi <= 63`),
/// being those up to `hi` less those below `lo`.
#[inline(always)]
fn zigzag_span(lo: usize, hi: usize) -> u64 {
    (u64::MAX >> (63 - hi)) ^ ((1u64 << lo) - 1)
}

/// The first scan of a DC coefficient, its value shifted up by `al`.
fn dc_first(bits: &mut Bits<'_>, dc: &HuffTable, pred: &mut i32, blk: &mut [i16; 64], al: u8) -> Result<(), Error> {
    bits.with_window(|bits, w| {
        *w = bits.refill_window(*w);
        let s = u32::from(dc.decode_window(w)?);
        if s > 16 {
            return Err(Error::Corrupt("DC magnitude category"));
        }
        *pred = pred.wrapping_add(extend(w.get(s), s));
        blk[0] = (*pred as i16).wrapping_mul(1 << al);
        Ok(())
    })
}

/// One more bit of a DC coefficient.
fn dc_refine(bits: &mut Bits<'_>, blk: &mut [i16; 64], al: u8) {
    bits.refill();
    if bits.get(1) == 1 {
        blk[0] = blk[0].wrapping_add(1 << al);
    }
}

/// The first scan of a band of AC coefficients, values shifted up by `al`.
#[allow(clippy::too_many_arguments)]
fn ac_first(
    bits: &mut Bits<'_>,
    ac: &HuffTable,
    blk: &mut [i16; 64],
    fill: &mut u64,
    ss: usize,
    se: usize,
    al: u8,
    eobrun: &mut u32,
) -> Result<(), Error> {
    bits.with_window(|bits, w| {
        let fast = ac.fast_ac.as_deref().ok_or(Error::Corrupt("AC table without its fast lookup"))?;
        let bit: i16 = 1 << al;
        let mut k = ss;
        loop {
            *w = bits.refill_window(*w);
            let f = fast[w.peek(LOOKAHEAD) as usize];
            // A coefficient's entry; an end-of-band run goes the long way.
            if f >> 16 != 0 {
                k += ((f >> 8) & 15) as usize;
                put(blk, fill, k.min(63), ((f >> 16) as i16).wrapping_mul(bit));
                w.consume_low(f as u32);
                k += 1;
            } else {
                let sym = ac.decode_window(w)?;
                let (r, s) = (u32::from(sym >> 4), u32::from(sym & 15));
                if s != 0 {
                    k += r as usize;
                    put(blk, fill, k & 63, (extend(w.get(s), s) as i16).wrapping_mul(bit));
                    k += 1;
                } else if r != 15 {
                    // An end-of-band run, this block counted.
                    *eobrun = (1u32 << r) + w.get(r) - 1;
                    return Ok(());
                } else {
                    k += 16;
                }
            }
            if k > se {
                // A run or zero run past the band lands on the coefficient it
                // wraps to.
                if k > se + 1 {
                    bits.fault();
                }
                return Ok(());
            }
        }
    })
}

/// A refinement scan of a band of AC coefficients (T.81 G.1.2.3). It codes
/// new coefficients of magnitude `1 << al`, and a correction bit for each one
/// already non-zero that the scan passes. The block's fill marks its nonzero
/// coefficients, so the scan goes from one of them to the next, and finds where
/// a run of zeros ends without stepping over the zeros one by one.
#[allow(clippy::too_many_arguments)]
fn ac_refine(
    bits: &mut Bits<'_>,
    ac: &HuffTable,
    blk: &mut [i16; 64],
    fill: &mut u64,
    ss: usize,
    se: usize,
    al: u8,
    eobrun: &mut u32,
) -> Result<(), Error> {
    bits.with_window(|bits, w| {
        let bit: i16 = 1 << al;
        // Raise the magnitude of each coefficient in `prior` by `bit` where its
        // correction bit says so, in zigzag order.
        let correct = |bits: &mut Bits<'_>, w: &mut Window, blk: &mut [i16; 64], mut prior: u64, eager: bool| {
            while prior != 0 {
                let c = &mut blk[UNZIGZAG[prior.trailing_zeros() as usize]];
                if !eager && w.count() == 0 {
                    *w = bits.refill_window(*w);
                }
                let raise = (w.get(1) as i16) & i16::from(*c & bit == 0);
                // `bit` for a positive coefficient, `-bit` for a negative one.
                let away = bit - ((*c >> 15) & (bit << 1));
                *c = c.wrapping_add(away & raise.wrapping_neg());
                if eager && w.count() == 0 {
                    *w = bits.refill_window(*w);
                }
                prior &= prior - 1;
            }
        };
        let mut k = ss;
        // Whether the band ended before a run of zeros did, or a new
        // coefficient was coded with other than one bit, recorded after the
        // loop so the fault stays out of it.
        let mut broken = false;
        if *eobrun == 0 {
            loop {
                *w = bits.refill_window(*w);
                let sym = ac.decode_window(w)?;
                let r = u32::from(sym >> 4);
                let s = sym & 15;
                let mut value: i16 = 0;
                if s == 0 {
                    if r != 15 {
                        *eobrun = (1u32 << r) + w.get(r);
                        break;
                    }
                } else {
                    broken |= s > 1;
                    value = if w.get(1) == 1 { bit } else { bit.wrapping_neg() };
                }
                // The run ends on the zero after `r` more zeros, or at the
                // band's end when the band holds too few.
                let span = zigzag_span(k, se);
                let found = nth_bit(!*fill & span, r);
                broken |= found == 64;
                let stop = if found == 64 { se } else { found };
                let passed = if found == 64 { span } else { span & !(u64::MAX << stop) };
                correct(bits, w, blk, *fill & passed, false);
                k = stop;
                if value != 0 {
                    put(blk, fill, k, value);
                }
                k += 1;
                if k > se {
                    break;
                }
            }
        }
        if *eobrun > 0 {
            // The rest of a block in an end-of-band run: correction bits only.
            if *fill != 0 {
                *w = bits.refill_window(*w);
                if k <= se {
                    correct(bits, w, blk, *fill & zigzag_span(k, se), true);
                }
            }
            *eobrun -= 1;
        }
        if broken {
            bits.fault();
        }
        Ok(())
    })
}

/// Bits a step may move on and leave the 16 a lookup needs.
const STEP_MAX: u32 = 41;

/// The top `n` bits of `x` (0 to 63) as a value.
#[inline(always)]
fn top_bits(x: u64, n: u32) -> u64 {
    (x >> 1) >> (63 - n)
}

/// A progressive scan decoded leniently over a copy of its coded data with
/// the stuffed bytes taken out, as [`decode_scan`] and the checks after it
/// decode it. Returns the outcome and the index of the marker after the
/// scan's data.
#[allow(clippy::too_many_arguments)]
fn scan_unstuffed(
    data: &[u8],
    at: usize,
    st: &State,
    frame: &Frame,
    g: &Geometry,
    scan: &Scan,
    store: &mut Store,
    copy: &mut Vec<u8>,
) -> (Result<(), Error>, usize) {
    if let Err(e) = check_scan(scan, st) {
        return (Err(e), 0);
    }
    let tables: Vec<_> = scan.comps.iter().map(|s| (st.dc[s.td].as_deref(), st.ac[s.ta].as_deref())).collect();
    for s in &scan.comps {
        store.preds[s.comp] = 0;
    }
    store.eobrun = 0;
    let (mut iv, mut head) = Interval::new(data, at, mcu_blocks(scan, g), std::mem::take(copy));
    let restart = usize::from(st.restart);
    let result = scan_rows(&mut iv, &mut head, scan, &tables, frame, g, store, restart, &mut { restart }, 0..g.mcuy);
    let result = match result {
        Ok(()) if iv.ran_out(&head) => Err(Error::Truncated("entropy-coded data")),
        r => r,
    };
    let marker = if result.is_ok() { iv.marker_start() } else { 0 };
    *copy = iv.into_bytes();
    (result, marker)
}

/// Whether a progressive scan's parameters are in range and its tables there.
fn check_scan(scan: &Scan, st: &State) -> Result<(), Error> {
    let (ss, se) = (scan.ss, scan.se);
    if ss > se || se > 63 || scan.al > 13 || (ss == 0 && se != 0) {
        return Err(Error::Corrupt("progressive scan parameters"));
    }
    if ss > 0 && scan.comps.len() != 1 {
        return Err(Error::Corrupt("an AC scan of several components"));
    }
    for s in &scan.comps {
        if (ss == 0 && scan.ah == 0 && st.dc[s.td].is_none()) || (ss > 0 && st.ac[s.ta].is_none()) {
            return Err(Error::Corrupt("missing Huffman table"));
        }
    }
    Ok(())
}

/// The blocks of a scan's MCU, whose worst case the copy keeps ahead of the
/// read head: a block for a scan of one component. No block of a progressive
/// scan takes more than a sequential one (see `BLOCK_BYTES`).
fn mcu_blocks(scan: &Scan, g: &Geometry) -> usize {
    if scan.comps.len() > 1 { scan.comps.iter().map(|s| g.factors[s.comp].0 * g.factors[s.comp].1).sum() } else { 1 }
}

/// Decode a scan's MCU rows `rows` into `store`, whose first MCU row is the
/// first of them.
#[allow(clippy::too_many_arguments)]
fn scan_rows(
    iv: &mut Interval<'_>,
    head: &mut ReadHead,
    scan: &Scan,
    tables: &[(Option<&HuffTable>, Option<&HuffTable>)],
    frame: &Frame,
    g: &Geometry,
    store: &mut Store,
    restart: usize,
    left: &mut usize,
    rows: std::ops::Range<usize>,
) -> Result<(), Error> {
    if scan.comps.len() > 1 {
        dc_mcus(iv, head, scan, tables, g, store, restart, left, rows.len())
    } else {
        one_component(iv, head, scan, tables[0], frame, g, store, restart, left, rows)
    }
}

/// The blocks across component `c` and its rows of them in MCU rows `rows`,
/// those of a scan of it alone, which leaves out the blocks that only fill up
/// the last MCUs.
fn own_blocks(c: usize, frame: &Frame, g: &Geometry, rows: &std::ops::Range<usize>) -> (usize, usize) {
    let (h, v) = g.factors[c];
    let bw = (frame.width as usize * h).div_ceil(g.hmax * 8);
    let bh = (frame.height as usize * v).div_ceil(g.vmax * 8);
    (bw, bh.min(rows.end * v).saturating_sub(rows.start * v))
}

/// Before each MCU, step past the restart marker that ends an interval, and
/// keep the copy an MCU ahead of the read head.
#[inline(always)]
fn next_mcu(
    iv: &mut Interval<'_>,
    head: &mut ReadHead,
    left: &mut usize,
    restart: usize,
    preds: &mut [i32],
    eobrun: &mut u32,
    scan: &Scan,
) -> Result<(), Error> {
    if restart > 0 {
        if *left == 0 {
            *head = iv.restart().ok_or(Error::Corrupt("missing restart marker"))?;
            for s in &scan.comps {
                preds[s.comp] = 0;
            }
            *eobrun = 0;
            *left = restart;
        }
        *left -= 1;
    }
    *head = iv.ready(*head);
    Ok(())
}

/// [`dc_mcus_inline`] out of line, as [`ac_scan`].
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn dc_mcus(
    iv: &mut Interval<'_>,
    head: &mut ReadHead,
    scan: &Scan,
    tables: &[(Option<&HuffTable>, Option<&HuffTable>)],
    g: &Geometry,
    store: &mut Store,
    restart: usize,
    left: &mut usize,
    rows: usize,
) -> Result<(), Error> {
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    if crate::simd::bits_available() {
        // SAFETY: the CPU has the features, checked just above.
        #[allow(unsafe_code)]
        return unsafe { dc_mcus_bits(iv, head, scan, tables, g, store, restart, left, rows) };
    }
    dc_mcus_inline(iv, head, scan, tables, g, store, restart, left, rows)
}

/// [`dc_mcus_inline`] compiled with BMI1, BMI2 and LZCNT.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
#[allow(clippy::too_many_arguments)]
fn dc_mcus_bits(
    iv: &mut Interval<'_>,
    head: &mut ReadHead,
    scan: &Scan,
    tables: &[(Option<&HuffTable>, Option<&HuffTable>)],
    g: &Geometry,
    store: &mut Store,
    restart: usize,
    left: &mut usize,
    rows: usize,
) -> Result<(), Error> {
    dc_mcus_inline(iv, head, scan, tables, g, store, restart, left, rows)
}

/// An interleaved scan, which in a progressive frame codes DC coefficients,
/// with the read head in a local, as [`ac_blocks`].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dc_mcus_inline(
    iv: &mut Interval<'_>,
    head: &mut ReadHead,
    scan: &Scan,
    tables: &[(Option<&HuffTable>, Option<&HuffTable>)],
    g: &Geometry,
    store: &mut Store,
    restart: usize,
    left: &mut usize,
    rows: usize,
) -> Result<(), Error> {
    // Per block of an MCU: its component, its table, the rows of blocks its
    // component has per MCU row, and where it lies from the MCU's first block
    // of that component.
    let mut places = Vec::new();
    for (s, &(dc, _)) in scan.comps.iter().zip(tables) {
        let (h, v) = g.factors[s.comp];
        for by in 0..v {
            for bx in 0..h {
                places.push((s.comp, dc, v * store.stride[s.comp], h, by * store.stride[s.comp] + bx));
            }
        }
    }
    let al = scan.al;
    let Store { blocks, preds, eobrun, .. } = store;
    let mut h = *head;
    let result = dc_rows(iv, &mut h, scan, &places, (g.mcux, rows), blocks, preds, eobrun, restart, left, al);
    *head = h;
    result
}

/// The loop of [`dc_mcus_inline`] over the MCUs, on its locals.
#[inline(always)]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn dc_rows(
    iv: &mut Interval<'_>,
    h: &mut ReadHead,
    scan: &Scan,
    places: &[(usize, Option<&HuffTable>, usize, usize, usize)],
    (mcux, mcuy): (usize, usize),
    blocks: &mut [Vec<i16>],
    preds: &mut [i32],
    eobrun: &mut u32,
    restart: usize,
    left: &mut usize,
    al: u8,
) -> Result<(), Error> {
    for my in 0..mcuy {
        for mx in 0..mcux {
            next_mcu(iv, h, left, restart, preds, eobrun, scan)?;
            let bytes = iv.bytes();
            if scan.ah == 0 {
                for &(c, dc, rows, wide, off) in places {
                    let at = (my * rows + mx * wide + off) * 64;
                    let dc = dc.expect("checked at the scan's start");
                    dc_first_unstuffed(h, bytes, dc, &mut preds[c], &mut blocks[c][at], al)?;
                }
            } else {
                // A bit per block, up to 32 from a load: an MCU may hold 64.
                for chunk in places.chunks(32) {
                    let w = h.ahead(bytes);
                    for (j, &(c, _, rows, wide, off)) in chunk.iter().enumerate() {
                        let b = &mut blocks[c][(my * rows + mx * wide + off) * 64];
                        *b = b.wrapping_add((((w << j) >> 63) as i16) << al);
                    }
                    h.step(w, chunk.len() as u32);
                }
            }
        }
    }
    Ok(())
}

/// A scan of one component, over its own blocks. Each kind of AC scan has a
/// loop of its own, which keeps its settings in registers.
#[allow(clippy::too_many_arguments)]
fn one_component(
    iv: &mut Interval<'_>,
    head: &mut ReadHead,
    scan: &Scan,
    (dc, ac): (Option<&HuffTable>, Option<&HuffTable>),
    frame: &Frame,
    g: &Geometry,
    store: &mut Store,
    restart: usize,
    left: &mut usize,
    rows: std::ops::Range<usize>,
) -> Result<(), Error> {
    let s = scan.comps[0];
    let (bw, bh) = own_blocks(s.comp, frame, g, &rows);
    let grid = Grid { comp: s.comp, bw, bh, stride: store.stride[s.comp] };
    let (ss, ah, al) = (scan.ss, scan.ah, scan.al);
    match (ss == 0, ah == 0, ac) {
        (true, ..) => dc_blocks(iv, head, scan, dc, grid, store, restart, left),
        (false, true, Some(ac)) if al <= 6 => ac_scan::<FIRST>(iv, head, scan, ac, grid, store, restart, left),
        (false, true, Some(ac)) => ac_scan::<FIRST_GENERAL>(iv, head, scan, ac, grid, store, restart, left),
        (false, false, Some(ac)) => ac_scan::<REFINE>(iv, head, scan, ac, grid, store, restart, left),
        (false, _, None) => Err(Error::Corrupt("missing Huffman table")),
    }
}

/// A component's blocks that a scan of it alone covers.
#[derive(Clone, Copy)]
struct Grid {
    comp: usize,
    bw: usize,
    bh: usize,
    stride: usize,
}

/// The kinds of AC scan, for [`ac_blocks`].
const FIRST: u8 = 0;
const FIRST_GENERAL: u8 = 1;
const REFINE: u8 = 2;

/// The DC scan of one component.
#[allow(clippy::too_many_arguments)]
fn dc_blocks(
    iv: &mut Interval<'_>,
    head: &mut ReadHead,
    scan: &Scan,
    dc: Option<&HuffTable>,
    grid: Grid,
    store: &mut Store,
    restart: usize,
    left: &mut usize,
) -> Result<(), Error> {
    let al = scan.al;
    let Store { blocks, preds, eobrun, .. } = store;
    for by in 0..grid.bh {
        for bx in 0..grid.bw {
            next_mcu(iv, head, left, restart, preds, eobrun, scan)?;
            let bytes = iv.bytes();
            let at = (by * grid.stride + bx) * 64;
            let coef = &mut blocks[grid.comp][at];
            if scan.ah == 0 {
                dc_first_unstuffed(head, bytes, dc.expect("checked"), &mut preds[grid.comp], coef, al)?;
            } else {
                let w = head.ahead(bytes);
                *coef = coef.wrapping_add(((w >> 63) as i16) << al);
                head.step(w, 1);
            }
        }
    }
    Ok(())
}

/// [`ac_blocks`] out of line, in a body compiled with BMI1, BMI2 and LZCNT
/// where the CPU has them, which a build for the x86-64 baseline otherwise
/// lacks for its shifts and bit scans.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn ac_scan<const KIND: u8>(
    iv: &mut Interval<'_>,
    head: &mut ReadHead,
    scan: &Scan,
    ac: &HuffTable,
    grid: Grid,
    store: &mut Store,
    restart: usize,
    left: &mut usize,
) -> Result<(), Error> {
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    if crate::simd::bits_available() {
        // SAFETY: the CPU has the features, checked just above.
        #[allow(unsafe_code)]
        return unsafe { ac_scan_bits::<KIND>(iv, head, scan, ac, grid, store, restart, left) };
    }
    ac_blocks::<KIND>(iv, head, scan, ac, grid, store, restart, left)
}

/// [`ac_blocks`] compiled with BMI1, BMI2 and LZCNT.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
#[allow(clippy::too_many_arguments)]
fn ac_scan_bits<const KIND: u8>(
    iv: &mut Interval<'_>,
    head: &mut ReadHead,
    scan: &Scan,
    ac: &HuffTable,
    grid: Grid,
    store: &mut Store,
    restart: usize,
    left: &mut usize,
) -> Result<(), Error> {
    ac_blocks::<KIND>(iv, head, scan, ac, grid, store, restart, left)
}

/// An AC scan of one component, of kind `KIND`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn ac_blocks<const KIND: u8>(
    iv: &mut Interval<'_>,
    head: &mut ReadHead,
    scan: &Scan,
    ac: &HuffTable,
    grid: Grid,
    store: &mut Store,
    restart: usize,
    left: &mut usize,
) -> Result<(), Error> {
    let (ss, se, al) = (usize::from(scan.ss), usize::from(scan.se), scan.al);
    let fast = ac.fast_ac.as_deref();
    let Store { blocks, fill: fills, preds, eobrun, .. } = store;
    let (blocks, fills) = (&mut blocks[grid.comp], &mut fills[grid.comp]);
    // The read head and the run as locals, which the loops keep in registers,
    // put back however the scan ends.
    let (mut h, mut run) = (*head, *eobrun);
    let result = ac_rows::<KIND>(iv, &mut h, &mut run, scan, ac, fast, grid, blocks, fills, preds, restart, left, (ss, se, al));
    (*head, *eobrun) = (h, run);
    result
}

/// The loop of [`ac_blocks`] over the grid, on its locals.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn ac_rows<const KIND: u8>(
    iv: &mut Interval<'_>,
    h: &mut ReadHead,
    run: &mut u32,
    scan: &Scan,
    ac: &HuffTable,
    fast: Option<&[i32; 1 << LOOKAHEAD]>,
    grid: Grid,
    blocks: &mut [i16],
    fills: &mut [u64],
    preds: &mut [i32],
    restart: usize,
    left: &mut usize,
    (ss, se, al): (usize, usize, u8),
) -> Result<(), Error> {
    for by in 0..grid.bh {
        for bx in 0..grid.bw {
            next_mcu(iv, h, left, restart, preds, run, scan)?;
            let bytes = iv.bytes();
            let at = by * grid.stride + bx;
            let blk: &mut [i16; 64] = (&mut blocks[at * 64..at * 64 + 64]).try_into().unwrap();
            let fill = &mut fills[at];
            if KIND == REFINE {
                ac_refine_unstuffed(h, bytes, ac, blk, fill, ss as u32, se as u32, al, run)?;
            } else if *run > 0 {
                *run -= 1;
            } else {
                let fast = fast.ok_or(Error::Corrupt("AC table without its fast lookup"))?;
                if KIND == FIRST_GENERAL {
                    ac_first_unstuffed::<true>(h, bytes, ac, fast, blk, fill, ss, se, al, run)?;
                } else {
                    ac_first_unstuffed::<false>(h, bytes, ac, fast, blk, fill, ss, se, al, run)?;
                }
            }
        }
    }
    Ok(())
}

/// [`dc_first`] over the copy.
#[inline(always)]
fn dc_first_unstuffed(head: &mut ReadHead, bytes: &[u8], dc: &HuffTable, pred: &mut i32, coef: &mut i16, al: u8) -> Result<(), Error> {
    let w = head.ahead(bytes);
    let e = dc.lut[(head.top() >> (64 - LOOKAHEAD)) as usize];
    let (len, s) = if e != 0 {
        (u32::from(e & 63), u32::from(e >> 8))
    } else {
        let (len, sym) = dc.code((head.top() >> 48) as u32)?;
        (len, u32::from(sym))
    };
    if s > 16 {
        return Err(Error::Corrupt("DC magnitude category"));
    }
    // EXTEND without a branch: a difference whose first magnitude bit is 0 is
    // negative, and lies `2^s - 1` below its bits.
    let after = w << len;
    let span = (1i32 << s) - 1;
    let negative = ((after >> 63) as i32 ^ 1).wrapping_neg();
    *pred = pred.wrapping_add(top_bits(after, s) as i32 - (span & negative));
    *coef = (*pred as i16).wrapping_mul(1 << al);
    head.step(w, len + s);
    Ok(())
}

/// [`ac_first`] over the copy. `GENERAL` keeps the fill exact for a value
/// that the shift by `al` wraps to 0, which only an `al` past 6 can do to a
/// value of the fast lookup.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn ac_first_unstuffed<const GENERAL: bool>(
    head: &mut ReadHead,
    bytes: &[u8],
    ac: &HuffTable,
    fast: &[i32; 1 << LOOKAHEAD],
    blk: &mut [i16; 64],
    fill: &mut u64,
    ss: usize,
    se: usize,
    al: u8,
    eobrun: &mut u32,
) -> Result<(), Error> {
    let bit: i16 = 1 << al;
    // The fill, in a register until the block is done.
    let mut mask = *fill;
    let mut k = ss;
    let result = loop {
        let w = head.ahead(bytes);
        let f = fast[(head.top() >> (64 - LOOKAHEAD)) as usize];
        if f >> 16 != 0 {
            k += ((f >> 8) & 15) as usize;
            let at = k.min(63);
            let v = ((f >> 16) as i16).wrapping_mul(bit);
            if GENERAL {
                put(blk, &mut mask, at, v);
            } else {
                blk[natural(at)] = v;
                mask |= 1 << at;
            }
            k += 1;
            head.step(w, (f & 63) as u32);
        } else if f != 0 {
            // An end-of-band run whose code the fast table holds, this block
            // counted. The entry gives the run's size `r` and the length with
            // its `r` bits.
            let (r, len) = (((f >> 8) & 15) as u32, (f & 63) as u32);
            *eobrun = (1u32 << r) + top_bits(w << (len - r), r) as u32 - 1;
            head.step(w, len);
            break Ok(());
        } else {
            let (len, sym) = match ac.code((head.top() >> 48) as u32) {
                Ok(code) => code,
                Err(e) => break Err(e),
            };
            let (r, s) = (u32::from(sym >> 4), u32::from(sym & 15));
            if s != 0 {
                k += r as usize;
                put(blk, &mut mask, k & 63, (extend(top_bits(w << len, s) as u32, s) as i16).wrapping_mul(bit));
                k += 1;
                head.step(w, len + s);
            } else if r != 15 {
                // An end-of-band run, this block counted.
                *eobrun = (1u32 << r) + top_bits(w << len, r) as u32 - 1;
                head.step(w, len + r);
                break Ok(());
            } else {
                k += 16;
                head.step(w, len);
            }
        }
        if k > se {
            break Ok(());
        }
    };
    *fill = mask;
    result
}

/// Where the next four set bits of `zeros` lie, a byte each from the lowest,
/// 64 for each it lacks.
#[inline(always)]
fn next_four(gaps: u64) -> u32 {
    let z1 = gaps & gaps.wrapping_sub(1);
    let z2 = z1 & z1.wrapping_sub(1);
    let z3 = z2 & z2.wrapping_sub(1);
    gaps.trailing_zeros() | z1.trailing_zeros() << 8 | z2.trailing_zeros() << 16 | z3.trailing_zeros() << 24
}

/// Take `count` more correction bits after the first `after` bits at the read
/// head, onto the low end of `gathered`, for counts a step cannot cover.
#[cold]
#[inline(never)]
fn gather_far(head: &mut ReadHead, bytes: &[u8], after: u32, mut count: u32, gathered: &mut u64) {
    head.jump(bytes, after);
    while count > 0 {
        let n = count.min(32);
        let w = head.ahead(bytes);
        *gathered = (*gathered << n) | top_bits(w, n);
        head.jump(bytes, n);
        count -= n;
    }
}

/// Raise each of the first `taken` coefficients of `prior` (in zigzag order)
/// by `bit` away from zero where its correction bit, in `gathered` with the
/// last at the low end, is 1 and that bit of the coefficient is not yet set.
#[inline(always)]
fn settle(blk: &mut [i16; 64], prior: u64, gathered: u64, taken: u32, bit: i16) {
    if taken == 0 || crate::simd::settle(blk, &crate::simd::Corrections::new(prior, gathered, taken, bit)) {
        return;
    }
    settle_each(blk, prior, gathered, taken, bit);
}

/// [`settle`] a coefficient at a time, the scalar twin of the vector kernels.
fn settle_each(blk: &mut [i16; 64], mut prior: u64, gathered: u64, taken: u32, bit: i16) {
    let mut bits = gathered << (64 - taken);
    for _ in 0..taken {
        let c = &mut blk[natural(prior.trailing_zeros() as usize)];
        prior &= prior - 1;
        let raise = ((bits >> 63) as i16) & i16::from(*c & bit == 0);
        // `bit` for a positive coefficient, `-bit` for a negative one.
        let away = bit - ((*c >> 15) & (bit << 1));
        *c = c.wrapping_add(away & raise.wrapping_neg());
        bits <<= 1;
    }
}

/// [`ac_refine`] over the copy. The correction bits of a block are gathered as
/// the scan passes its prior coefficients, those earlier scans made nonzero,
/// and applied once the block is done. A correction makes no coefficient zero
/// or nonzero, so nothing the scan reads depends on it. The bits before a new
/// coefficient number the positions passed less the zeros its run counts.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn ac_refine_unstuffed(
    head: &mut ReadHead,
    bytes: &[u8],
    ac: &HuffTable,
    blk: &mut [i16; 64],
    fill: &mut u64,
    ss: u32,
    se: u32,
    al: u8,
    eobrun: &mut u32,
) -> Result<(), Error> {
    let bit: i16 = 1 << al;
    let span = zigzag_span(ss as usize, se as usize);
    let mut mask = *fill;
    let prior = mask & span;
    let (mut gathered, mut taken) = (0u64, 0u32);
    let mut from = ss;
    if *eobrun == 0 {
        let mut gaps = span & !mask;
        loop {
            let w = head.ahead(bytes);
            let e = ac.lut[(head.top() >> (64 - LOOKAHEAD)) as usize];
            let (len, sym) = if e != 0 {
                (u32::from(e & 63), (e >> 8) as u8)
            } else {
                match ac.code((head.top() >> 48) as u32) {
                    Ok(code) => code,
                    Err(err) => {
                        *fill = mask;
                        settle(blk, prior, gathered, taken, bit);
                        return Err(err);
                    }
                }
            };
            let r = u32::from(sym >> 4);
            let coded = sym & 15 != 0;
            if !coded && r != 15 {
                *eobrun = (1u32 << r) + top_bits(w << len, r) as u32;
                head.step(w, len + r);
                break;
            }
            // The code, then the new coefficient's sign bit.
            let after = len + u32::from(coded);
            let positive = (w << len) >> 63 == 1;
            let four = next_four(gaps);
            let k = if r < 4 { (four >> (8 * r)) & 0xFF } else { nth_bit(gaps, r) as u32 };
            if k == 64 {
                // The band ends before the run does. Every prior coefficient
                // left takes a bit, and a new one lands on the last position.
                let count = (prior & zigzag_span(from as usize, se as usize)).count_ones();
                gather_far(head, bytes, after, count, &mut gathered);
                taken += count;
                if coded {
                    put(blk, &mut mask, se as usize, if positive { bit } else { bit.wrapping_neg() });
                }
                break;
            }
            let count = k - from - r;
            let n = after + count;
            if n <= STEP_MAX {
                gathered = (gathered << count) | top_bits(w << after, count);
                head.step(w, n);
            } else {
                gather_far(head, bytes, after, count, &mut gathered);
            }
            taken += count;
            if coded {
                blk[natural(k as usize)] = if positive { bit } else { bit.wrapping_neg() };
                mask |= 1 << k;
            }
            gaps &= !(u64::MAX >> (63 - k));
            from = k + 1;
            if from > se {
                break;
            }
        }
    }
    if *eobrun > 0 {
        // The rest of a block in an end-of-band run takes correction bits only.
        let rest = prior & zigzag_span(from as usize, se as usize);
        let count = rest.count_ones();
        if count <= STEP_MAX {
            let w = head.ahead(bytes);
            gathered = (gathered << count) | top_bits(w, count);
            head.step(w, count);
        } else {
            gather_far(head, bytes, 0, count, &mut gathered);
        }
        taken += count;
        *eobrun -= 1;
    }
    *fill = mask;
    settle(blk, prior, gathered, taken, bit);
    Ok(())
}

#[cfg(test)]
mod twins {
    use super::*;
    use crate::encode::{AC_CHROMA_BITS, AC_CHROMA_VALS, AC_LUMA_BITS, AC_LUMA_VALS};
    use crate::markers::{Component, ScanComp};

    /// [`ac_first`] a coefficient at a time with no fill, kept as its twin.
    #[allow(clippy::too_many_arguments)]
    fn walked_ac_first(
    bits: &mut Bits<'_>,
    ac: &HuffTable,
    blk: &mut [i16; 64],
    ss: usize,
    se: usize,
    al: u8,
    eobrun: &mut u32,
) -> Result<(), Error> {
    bits.with_window(|bits, w| {
        let fast = ac.fast_ac.as_deref().ok_or(Error::Corrupt("AC table without its fast lookup"))?;
        let bit: i16 = 1 << al;
        let mut k = ss;
        loop {
            *w = bits.refill_window(*w);
            let f = fast[w.peek(LOOKAHEAD) as usize];
            if f >> 16 != 0 {
                k += ((f >> 8) & 15) as usize;
                blk[UNZIGZAG[k.min(63)]] = ((f >> 16) as i16).wrapping_mul(bit);
                w.consume_low(f as u32);
                k += 1;
            } else {
                let sym = ac.decode_window(w)?;
                let (r, s) = (u32::from(sym >> 4), u32::from(sym & 15));
                if s != 0 {
                    k += r as usize;
                    blk[UNZIGZAG[k & 63]] = (extend(w.get(s), s) as i16).wrapping_mul(bit);
                    k += 1;
                } else if r != 15 {
                    // An end-of-band run, this block counted.
                    *eobrun = (1u32 << r) + w.get(r) - 1;
                    return Ok(());
                } else {
                    k += 16;
                }
            }
            if k > se {
                // A run or zero run past the band lands on the coefficient it
                // wraps to.
                if k > se + 1 {
                    bits.fault();
                }
                return Ok(());
            }
        }
    })
}

    /// [`ac_refine`] stepping over every position of the band with no fill,
    /// kept as its twin.
    #[allow(clippy::too_many_arguments)]
    fn walked_ac_refine(
    bits: &mut Bits<'_>,
    ac: &HuffTable,
    blk: &mut [i16; 64],
    ss: usize,
    se: usize,
    al: u8,
    eobrun: &mut u32,
) -> Result<(), Error> {
    bits.with_window(|bits, w| {
        let bit: i16 = 1 << al;
        let mut k = ss;
        // Whether the band ended before a run of zeros did, or a new
        // coefficient was coded with other than one bit.
        let mut broken = false;
        if *eobrun == 0 {
            loop {
                *w = bits.refill_window(*w);
                let sym = ac.decode_window(w)?;
                let mut r = i32::from(sym >> 4);
                let s = sym & 15;
                let mut value: i16 = 0;
                if s == 0 {
                    if r != 15 {
                        *eobrun = (1u32 << r) + w.get(r as u32);
                        break;
                    }
                } else {
                    broken |= s > 1;
                    value = if w.get(1) == 1 { bit } else { bit.wrapping_neg() };
                }
                if k <= se {
                    loop {
                        let c = &mut blk[UNZIGZAG[k & 63]];
                        if *c != 0 {
                            if w.count() == 0 {
                                *w = bits.refill_window(*w);
                            }
                            if w.get(1) == 1 && *c & bit == 0 {
                                *c = if *c > 0 { c.wrapping_add(bit) } else { c.wrapping_sub(bit) };
                            }
                        } else {
                            r -= 1;
                            if r < 0 {
                                break;
                            }
                        }
                        if k == se {
                            broken = true;
                            break;
                        }
                        k += 1;
                    }
                }
                if value != 0 {
                    blk[UNZIGZAG[k & 63]] = value;
                }
                k += 1;
                if k > se {
                    break;
                }
            }
        }
        if *eobrun > 0 {
            // The rest of a block in an end-of-band run: correction bits only.
            if blk[1..].iter().any(|&x| x != 0) {
                *w = bits.refill_window(*w);
                while k <= se {
                    let c = &mut blk[UNZIGZAG[k & 63]];
                    if *c != 0 && w.get(1) == 1 && *c & bit == 0 {
                        *c = if *c >= 0 { c.wrapping_add(bit) } else { c.wrapping_sub(bit) };
                    }
                    if w.count() == 0 {
                        *w = bits.refill_window(*w);
                    }
                    k += 1;
                }
            }
            *eobrun -= 1;
        }
        if broken {
            bits.fault();
        }
        Ok(())
    })
}

    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    fn state(b: &mut Bits<'_>) -> (bool, bool, usize, [u32; 4]) {
        let (r, f) = (b.ran_out(), b.faulted());
        let m = b.marker_start();
        let mut next = [0u32; 4];
        for v in &mut next {
            b.refill();
            *v = b.get(16);
        }
        (r, f, m, next)
    }

    #[test]
    fn nth_bit_matches_a_walk_over_the_bits() {
        let mut next = rng(99);
        for _ in 0..if cfg!(miri) { 2_000 } else { 200_000 } {
            let x = next() & next() | if next().is_multiple_of(7) { 0 } else { next() & next() & next() };
            for n in 0..64u32 {
                let mut y = x;
                for _ in 0..n {
                    y &= y.wrapping_sub(1);
                }
                let want = if y == 0 { 64 } else { y.trailing_zeros() as usize };
                assert_eq!(nth_bit(x, n), want, "{x:#x} {n}");
            }
        }
    }

    #[test]
    fn the_fill_driven_scans_match_the_coefficient_walks() {
        let tables = [HuffTable::new(&AC_LUMA_BITS, &AC_LUMA_VALS, true).unwrap(), HuffTable::new(&AC_CHROMA_BITS, &AC_CHROMA_VALS, true).unwrap()];
        for seed in 0..if cfg!(miri) { 200 } else { 200_000u64 } {
            let mut next = rng(seed);
            let table = &tables[(next() & 1) as usize];
            let len = (next() % 96) as usize;
            let data: Vec<u8> = (0..len).map(|_| {
                let x = next();
                match x % 16 { 0 => 0xFF, 1 => 0x00, _ => (x >> 8) as u8 }
            }).collect();
            let ss = 1 + (next() % 63) as usize;
            let se = ss + (next() % (64 - ss as u64)) as usize;
            let al = (next() % 14) as u8;
            let refine = next() & 1 == 1;
            let (mut b_old, mut b_new) = (Bits::new(&data, 0), Bits::new(&data, 0));
            let (mut run_old, mut run_new) = (0u32, 0u32);
            if next().is_multiple_of(4) {
                run_old = (next() % 5) as u32;
                run_new = run_old;
            }
            for blkno in 0..8 {
                let mut blk = [0i16; 64];
                for v in &mut blk {
                    if next().is_multiple_of(3) {
                        *v = (next() >> 40) as i16 >> (next() % 14);
                    }
                }
                let mut blk_old = blk;
                let mut blk_new = blk;
                let mut fill = fill_of(&blk);
                let (r_old, r_new) = if refine {
                    (walked_ac_refine(&mut b_old, table, &mut blk_old, ss, se, al, &mut run_old),
                     ac_refine(&mut b_new, table, &mut blk_new, &mut fill, ss, se, al, &mut run_new))
                } else {
                    let o = if run_old > 0 { run_old -= 1; Ok(()) } else { walked_ac_first(&mut b_old, table, &mut blk_old, ss, se, al, &mut run_old) };
                    let n = if run_new > 0 { run_new -= 1; Ok(()) } else { ac_first(&mut b_new, table, &mut blk_new, &mut fill, ss, se, al, &mut run_new) };
                    (o, n)
                };
                let ctx = format!("seed {seed} block {blkno} refine {refine} ss {ss} se {se} al {al}");
                assert_eq!(format!("{r_old:?}"), format!("{r_new:?}"), "{ctx}");
                assert_eq!(blk_old, blk_new, "{ctx}");
                assert_eq!(run_old, run_new, "{ctx}");
                assert_eq!(fill, fill_of(&blk_new), "mask {ctx}");
                if r_old.is_err() {
                    break;
                }
            }
            assert_eq!(state(&mut b_old), state(&mut b_new), "reader seed {seed}");
        }
    }

    /// A random progressive scan of a small frame, as the bytes the copy reads
    /// and the scan header.
    fn random_scan(next: &mut impl FnMut() -> u64, ncomp: usize) -> (Vec<u8>, Scan) {
        let len = (next() % 400) as usize;
        let mut data = Vec::with_capacity(len + 8);
        while data.len() < len {
            let x = next();
            match x % 40 {
                0 => data.extend([0xFF, 0x00]),
                1 => data.extend([0xFF, 0xD0 + (x >> 8) as u8 % 8]),
                2 if x.is_multiple_of(7) => data.extend([0xFF, 0xFF, 0xD0 + (x >> 8) as u8 % 8]),
                3 if x.is_multiple_of(5) => data.extend([0xFF, [0xD9, 0xC4, 0xDA, 0x01][(x >> 8) as usize % 4]]),
                4 => data.push(0xFF),
                _ => data.push((x >> 16) as u8),
            }
        }
        let kind = next() % 6;
        let al = (next() % 14) as u8;
        let (ss, se, ah) = match kind {
            0 | 1 => (0, 0, if kind == 1 { al + 1 } else { 0 }),
            2 | 3 => {
                let ss = 1 + (next() % 63) as u8;
                (ss, ss + (next() % (64 - u64::from(ss))) as u8, if kind == 3 { al + 1 } else { 0 })
            }
            4 => (1, 63, al + 1),
            _ => ((next() % 70) as u8, (next() % 70) as u8, (next() % 3) as u8),
        };
        let interleave = ss == 0 && ncomp > 1 && !next().is_multiple_of(3);
        let comps = if interleave {
            (0..ncomp).map(|c| ScanComp { comp: c, td: c.min(1), ta: c.min(1) }).collect()
        } else {
            let c = (next() % ncomp as u64) as usize;
            vec![ScanComp { comp: c, td: (next() % 2) as usize, ta: (next() % 2) as usize }]
        };
        (data, Scan { comps, ss, se, ah, al })
    }

    #[test]
    fn the_unstuffed_scans_match_the_reader_scans() {
        // A DC table with categories past 16, and an AC table with runs of
        // ends of band, beside the standard ones.
        let mut dc_bits = [0u8; 16];
        dc_bits[1] = 1;
        dc_bits[2] = 2;
        dc_bits[3] = 4;
        dc_bits[4] = 5;
        dc_bits[5] = 5;
        dc_bits[6] = 1;
        let dc_vals: Vec<u8> = (0..18).collect();
        let mut runs_vals = AC_LUMA_VALS;
        for (i, v) in runs_vals.iter_mut().enumerate() {
            if [2, 4, 6, 9, 13, 17].contains(&i) {
                *v = [0x10, 0x20, 0x30, 0x40, 0xE0, 0x70][[2, 4, 6, 9, 13, 17].iter().position(|&j| j == i).unwrap()];
            }
        }
        let dc = std::sync::Arc::new(HuffTable::new(&dc_bits, &dc_vals, false).unwrap());
        let luma = std::sync::Arc::new(HuffTable::new(&AC_LUMA_BITS, &AC_LUMA_VALS, true).unwrap());
        let runs = std::sync::Arc::new(HuffTable::new(&AC_LUMA_BITS, &runs_vals, true).unwrap());
        let chroma = std::sync::Arc::new(HuffTable::new(&AC_CHROMA_BITS, &AC_CHROMA_VALS, true).unwrap());
        let mut copy = Vec::new();
        for seed in 0..if cfg!(miri) { 300 } else { 300_000u64 } {
            let mut next = rng(seed);
            let ncomp = [1, 3, 3, 4][(next() % 4) as usize];
            let (h0, v0) = [(1, 1), (2, 2), (2, 1), (1, 2), (4, 4), (4, 2)][(next() % 6) as usize];
            // Sometimes every component alike, up to 4 x 4 blocks each.
            let alike = next().is_multiple_of(4);
            let comps: Vec<Component> = (0..ncomp)
                .map(|c| {
                    let (h, v) = if c == 0 || alike { (h0, v0) } else { (1, 1) };
                    Component { id: c as u8, h, v, tq: 0 }
                })
                .collect();
            let frame = Frame { coding: Coding::Progressive, width: 1 + (next() % 48) as u32, height: 1 + (next() % 40) as u32, comps };
            let g = Geometry::new(&frame).unwrap();
            let mut st = State::default();
            st.dc[0] = Some(dc.clone());
            st.dc[1] = Some(dc.clone());
            st.ac[0] = Some(if next().is_multiple_of(2) { luma.clone() } else { runs.clone() });
            st.ac[1] = Some(if next().is_multiple_of(2) { chroma.clone() } else { runs.clone() });
            st.restart = if next().is_multiple_of(3) { 1 + (next() % 4) as u16 } else { 0 };
            let (data, scan) = random_scan(&mut next, ncomp);
            let mut old = Store { blocks: Vec::new(), fill: Vec::new(), stride: Vec::new(), preds: vec![0; ncomp], eobrun: 0 };
            for &(h, v) in &g.factors {
                let stride = g.mcux * h;
                let n = stride * g.mcuy * v;
                let mut blocks = vec![0i16; n * 64];
                for b in blocks.chunks_mut(64) {
                    let fill = next() % 4;
                    for c in b.iter_mut() {
                        if next() % 4 < fill {
                            *c = (next() >> 40) as i16 >> (next() % 15);
                        }
                    }
                }
                let fills = blocks.chunks(64).map(|b| fill_of(b.try_into().unwrap())).collect();
                old.blocks.push(blocks);
                old.fill.push(fills);
                old.stride.push(stride);
            }
            old.eobrun = (next() % 3) as u32;
            let mut new = Store { blocks: old.blocks.clone(), fill: old.fill.clone(), stride: old.stride.clone(), preds: old.preds.clone(), eobrun: old.eobrun };
            let mut bits = Bits::new(&data, 0);
            let mut r_old = decode_scan(&mut bits, &st, &frame, &g, &scan, &mut old, true);
            if r_old.is_ok() && bits.ran_out() {
                r_old = Err(Error::Truncated("entropy-coded data"));
            }
            let m_old = if r_old.is_ok() { bits.marker_start() } else { 0 };
            let (r_new, m_new) = scan_unstuffed(&data, 0, &st, &frame, &g, &scan, &mut new, &mut copy);
            let ctx = format!("seed {seed} scan {:?} {}x{} restart {}", (scan.ss, scan.se, scan.ah, scan.al, scan.comps.len()), frame.width, frame.height, st.restart);
            assert_eq!(format!("{r_old:?}"), format!("{r_new:?}"), "{ctx}");
            assert_eq!(m_old, m_new, "marker {ctx}");
            assert_eq!(old.preds, new.preds, "{ctx}");
            assert_eq!(old.eobrun, new.eobrun, "{ctx}");
            for c in 0..ncomp {
                assert!(old.blocks[c] == new.blocks[c], "blocks of {c} {ctx}");
                assert!(old.fill[c] == new.fill[c], "mask of {c} {ctx}");
            }
        }
    }

    #[test]
    fn the_vector_settle_matches_the_scalar_one() {
        for seed in 0..if cfg!(miri) { 200 } else { 200_000u64 } {
            let mut next = rng(seed);
            let prior = next() & !1 & if next().is_multiple_of(2) { next() } else { u64::MAX };
            let n = prior.count_ones();
            if n == 0 {
                continue;
            }
            let taken = 1 + (next() % u64::from(n)) as u32;
            let gathered = next() & (u64::MAX >> (64 - taken));
            let bit = 1i16 << (next() % 14);
            let mut blk = [0i16; 64];
            for (k, &i) in UNZIGZAG.iter().enumerate() {
                if next().is_multiple_of(3) || prior >> k & 1 == 1 {
                    let mut v = (next() >> 40) as i16 >> (next() % 15);
                    if v == 0 {
                        v = if next().is_multiple_of(2) { bit } else { -1 };
                    }
                    blk[i] = v;
                }
            }
            let mut want = blk;
            settle_each(&mut want, prior, gathered, taken, bit);
            if crate::simd::settle(&mut blk, &crate::simd::Corrections::new(prior, gathered, taken, bit)) {
                assert_eq!(blk, want, "seed {seed} prior {prior:x} taken {taken} bit {bit}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::markers::ScanComp;

    #[test]
    fn a_refinement_adds_one_bit_to_those_before() {
        let scan = |ss, ah, al| Scan { comps: vec![ScanComp { comp: 0, td: 0, ta: 0 }], ss, se: if ss == 0 { 0 } else { 63 }, ah, al };
        let order = |scans: &[Scan]| {
            let mut reached = vec![[-1i8; 64]; 1];
            scans.iter().all(|s| in_order(s, &mut reached))
        };
        assert!(order(&[scan(0, 0, 2), scan(1, 0, 2), scan(1, 2, 1), scan(0, 2, 1), scan(1, 1, 0), scan(0, 1, 0)]));
        // A bit left out, none added, and one taken back.
        for al in [0, 2, 3] {
            assert!(!order(&[scan(0, 0, 2), scan(0, 2, al)]), "from 2 to {al}");
        }
    }

    #[test]
    fn a_refinement_codes_a_new_coefficient_with_one_bit() {
        // The codes 0, 10 and 110, for a size of 1, a size of 2 and the end of
        // the block.
        let mut counts = [0u8; 16];
        counts[..3].fill(1);
        let table = HuffTable::shared(&counts, &[0x01, 0x02, 0x00], true).unwrap();
        // One coefficient, its sign bit, the end of the block and padding.
        for (data, broken) in [([0b0111_0111u8, 0xFE], false), ([0b1011_1011, 0xFE], true)] {
            let mut bits = Bits::new(&data, 0);
            let (mut blk, mut fill, mut eobrun) = ([0i16; 64], 0u64, 0u32);
            ac_refine(&mut bits, &table, &mut blk, &mut fill, 1, 63, 0, &mut eobrun).unwrap();
            assert_eq!((blk[UNZIGZAG[1]], fill, eobrun), (1, 2, 0));
            assert_eq!(bits.faulted(), broken);
        }
    }
}
