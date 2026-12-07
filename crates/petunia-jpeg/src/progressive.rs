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
//! `i16` in natural order over the frame's grid of whole MCUs. A scan holding
//! several components is interleaved and runs over MCUs; a scan of one
//! component runs over that component's own blocks. Once the last scan is
//! read, the blocks are dequantised and transformed a row of MCUs at a time
//! into the same output stage sequential decoding uses.

use crate::bits::Bits;
use crate::decode::{Convert, Geometry, Planes, Sink, decode_block, sequential_scan};
use crate::huffman::{HuffTable, LOOKAHEAD, extend};
use crate::markers::{Coding, Frame, Scan, State, Stop, UNZIGZAG, walk};
use crate::Error;

/// Quantisation table of all ones, so a sequential block decodes to its raw
/// coefficients.
const ONES: [i32; 64] = [1; 64];

struct Store {
    /// Per component, 64 coefficients per block, blocks in rows of `stride`.
    blocks: Vec<Vec<i16>>,
    stride: Vec<usize>,
    preds: Vec<i32>,
    eobrun: u32,
}

/// Decode every scan of a frame from the first one, at `entropy`, then make
/// the output rows into `sink`.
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
    let progressive = frame.coding == Coding::Progressive;
    // The quantisation tables in force at the first scan.
    let mut qts = Vec::with_capacity(frame.comps.len());
    for c in &frame.comps {
        let q = st.qt[usize::from(c.tq)].ok_or(Error::Corrupt("missing quantisation table"))?;
        qts.push(q.map(i32::from));
    }
    let mut store = Store { blocks: Vec::new(), stride: Vec::new(), preds: vec![0; frame.comps.len()], eobrun: 0 };
    for &(h, v) in &g.factors {
        let stride = g.mcux * h;
        let n = stride.checked_mul(g.mcuy * v).and_then(|b| b.checked_mul(64));
        store.blocks.push(vec![0i16; n.ok_or(Error::Output("frame too large to allocate"))?]);
        store.stride.push(stride);
    }

    let mut scan = first;
    let mut pos = entropy;
    // Per component, whether a scan has coded its DC coefficients, and per
    // coefficient the bit position successive approximation has reached, or
    // -1 before any scan codes it.
    let mut coded = vec![false; frame.comps.len()];
    let mut reached = vec![[-1i8; 64]; frame.comps.len()];
    loop {
        if progressive && strict && !in_order(&scan, &mut reached) {
            return Err(Error::Corrupt("progressive scans out of order"));
        }
        let mut bits = Bits::new(data, pos);
        let mut result = decode_scan(&mut bits, st, frame, &g, &scan, &mut store, progressive);
        if result.is_ok() && bits.ran_out() {
            result = Err(Error::Truncated("entropy-coded data"));
        } else if result.is_ok() && strict && bits.faulted() {
            result = Err(Error::Corrupt("entropy-coded data"));
        }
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
        match walk(data, bits.marker_start(), st) {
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
    if strict && coded.contains(&false) {
        return Err(Error::Corrupt("a component that no scan codes"));
    }

    let mut planes = Planes::new(frame, &g, convert, sink.x0, sink.x1, sink.shift);
    let mut coef = [0i32; 64];
    let first = planes.first_mcu_row(sink.y0);
    planes.start_at(first);
    for my in first..planes.mcu_rows_for(sink.y1) {
        for (c, &(h, v)) in g.factors.iter().enumerate() {
            let stride = store.stride[c];
            for by in 0..v {
                for bx in 0..g.mcux * h {
                    if !planes.wants(c, bx) {
                        continue;
                    }
                    let at = ((my * v + by) * stride + bx) * 64;
                    let blk = &store.blocks[c][at..at + 64];
                    let mut has_ac = false;
                    for (k, (o, &x)) in coef.iter_mut().zip(blk).enumerate() {
                        *o = i32::from(x).wrapping_mul(qts[c][k]);
                        has_ac |= k > 0 && x != 0;
                    }
                    planes.transform(c, my, bx, by, &mut coef, has_ac);
                }
            }
        }
        planes.finish_mcu_row(my, sink);
    }
    Ok(())
}

/// Whether a progressive scan follows the scans before it (T.81 G.1.1.1.1).
/// A component's DC coefficient comes first, a first scan codes coefficients
/// no scan has coded yet, and a refinement picks up at the bit the last scan
/// of each coefficient stopped at. Records the scan in `reached`.
fn in_order(scan: &Scan, reached: &mut [[i8; 64]]) -> bool {
    let (ss, se) = (usize::from(scan.ss), usize::from(scan.se).min(63));
    let mut ok = true;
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
            let Store { blocks, preds, eobrun, .. } = store;
            let blk: &mut [i16; 64] = (&mut blocks[s.comp][at..at + 64]).try_into().unwrap();
            if !progressive {
                full_block(bits, dc.unwrap(), ac.unwrap(), &mut preds[s.comp], blk, &mut coef)?;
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
                    ac_first(bits, ac.unwrap(), blk, ss, se, al, eobrun)?;
                }
            } else {
                ac_refine(bits, ac.unwrap(), blk, ss, se, al, eobrun)?;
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
fn ac_first(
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
            if f != 0 {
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

/// A refinement scan of a band of AC coefficients (T.81 G.1.2.3). It codes
/// new coefficients of magnitude `1 << al`, and a correction bit for each one
/// already non-zero that the scan passes.
fn ac_refine(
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
        // Whether the band ended before a run of zeros did, recorded after
        // the loop so the fault stays out of it.
        let mut overrun = false;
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
                            overrun = true;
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
        if overrun {
            bits.fault();
        }
        Ok(())
    })
}
