// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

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
