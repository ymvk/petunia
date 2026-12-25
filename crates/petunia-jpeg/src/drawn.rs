// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Streams of drawn symbols, for the tests.
//!
//! The codes an encoder makes of an image are mostly a few short ones. Here the
//! tables are drawn, and the symbols from all a table has, so the longest codes
//! and the widest magnitudes come up as often as any, and a block often ends
//! where only a rare one of an image does.

use std::cell::Cell;

use crate::encode::{Bits, Codes};
use crate::huffman::{HuffTable, extend};
use crate::markers::{Frame, Scan, State, Stop, walk};

/// Drawn numbers, the same for the same seed.
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub(crate) fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 20) % n as u64) as usize
    }

    pub(crate) fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }

    pub(crate) fn of<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }

    /// `n` bits.
    fn bits(&mut self, n: u32) -> u32 {
        (self.next() >> 20) as u32 & ((1u32 << n) - 1)
    }
}

/// The seeds of a test, `n` of them or `miri`, others with a `PETUNIA_SEED`.
pub(crate) fn seeds(n: u64, miri: u64) -> impl Iterator<Item = u64> {
    let from = std::env::var("PETUNIA_SEED").ok().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
    (0..if cfg!(miri) { miri } else { n }).map(move |i| from.wrapping_mul(1 << 32).wrapping_add(i))
}

/// A Huffman table and its codes.
pub(crate) struct Table {
    pub(crate) counts: [u8; 16],
    /// In code order, so the shortest codes first.
    pub(crate) symbols: Vec<u8>,
    codes: Codes,
}

impl Table {
    /// A table of `symbols`, up to 255 of them. The codes past ten bits share
    /// `long` 64ths of all patterns, and without any no code is that long.
    pub(crate) fn draw(r: &mut Rng, symbols: &[u8], long: usize) -> Table {
        let mut drawn = symbols.to_vec();
        for i in (1..drawn.len()).rev() {
            drawn.swap(i, r.below(i + 1));
        }
        let short = if long == 0 { drawn.len() } else { 1 + r.below(drawn.len().min(40)) };
        let mut lens = vec![0u32; drawn.len()];
        // Of the 65536 patterns of 16 bits, one stays free, as no code is all
        // ones.
        let tail = long << 10;
        let mut fit = |lens: &mut [u32], least: u32, most: u32, room: usize| {
            for l in lens.iter_mut() {
                *l = least + r.below((most - least + 1) as usize) as u32;
            }
            while lens.iter().map(|&l| 1usize << (16 - l)).sum::<usize>() > room {
                let i = r.below(lens.len());
                lens[i] = (lens[i] + 1).min(most);
            }
        };
        fit(&mut lens[..short], 1, 10, 65535 - tail);
        fit(&mut lens[short..], 11, 16, tail);
        let mut order: Vec<usize> = (0..drawn.len()).collect();
        order.sort_by_key(|&i| lens[i]);
        let mut counts = [0u8; 16];
        for &l in &lens {
            counts[l as usize - 1] += 1;
        }
        let symbols: Vec<u8> = order.iter().map(|&i| drawn[i]).collect();
        let codes = Codes::new(&counts, &symbols);
        Table { counts, symbols, codes }
    }

    /// A symbol, in one of two draws among those of the shortest codes.
    fn symbol(&self, r: &mut Rng) -> u8 {
        let n = if r.one_in(2) { self.symbols.len().min(6) } else { self.symbols.len() };
        self.symbols[r.below(n)]
    }

    pub(crate) fn huff(&self, ac: bool) -> HuffTable {
        HuffTable::new(&self.counts, &self.symbols, ac).expect("a drawn table is a table")
    }

    fn segment(&self, class: u8, slot: u8, out: &mut Vec<u8>) {
        out.extend([0xFF, 0xC4]);
        out.extend((19 + self.symbols.len() as u16).to_be_bytes());
        out.push(class << 4 | slot);
        out.extend(self.counts);
        out.extend(&self.symbols);
    }
}

/// The symbols of runs up to 15 and sizes up to `sizes`.
pub(crate) fn runs_and_sizes(sizes: u8) -> Vec<u8> {
    let all = (0..16u8).flat_map(|run| (0..=sizes).map(move |size| run << 4 | size));
    // A table holds one less than all the symbols there are.
    all.take(255).collect()
}

/// A frame of drawn blocks.
pub(crate) struct Drawn {
    pub(crate) data: Vec<u8>,
    /// Where the first scan's coded data starts.
    pub(crate) coded: usize,
    /// Of a sequential frame, the coefficients of every block in the order they
    /// are coded and by natural index, the DC one a difference.
    pub(crate) blocks: Vec<[i16; 64]>,
    /// Of a progressive frame, whether a run in a first scan passes its band.
    pub(crate) strayed: bool,
}

impl Drawn {
    /// Cut the coded data short, or write over bytes of it.
    pub(crate) fn damage(&mut self, r: &mut Rng) {
        let n = self.data.len() - self.coded;
        if r.one_in(4) {
            self.data.truncate(self.coded + r.below(n));
            return;
        }
        for _ in 0..1 + r.below(3) {
            let at = self.coded + r.below(n);
            self.data[at] = match r.below(4) {
                0 => 0xFF,
                1 => 0xD0 + r.below(8) as u8,
                _ => r.next() as u8,
            };
        }
    }
}

/// What a decode of `data` starts from.
pub(crate) fn open(data: &[u8]) -> (State, Frame, Scan, usize) {
    let mut st = State::default();
    let Ok(Stop::Scan(scan, at)) = walk(data, 0, &mut st) else { panic!("a drawn stream has a scan") };
    let frame = st.frame.clone().expect("a drawn stream has a frame");
    (st, frame, scan, at)
}

/// The sampling factors of a frame's components, and its MCUs across and down.
struct Shape {
    factors: Vec<(usize, usize)>,
    mcux: usize,
    mcuy: usize,
    width: usize,
    height: usize,
}

impl Shape {
    /// About `blocks` blocks.
    fn draw(r: &mut Rng, blocks: usize) -> Shape {
        let factors = r.of::<&[(usize, usize)]>(&[&[(1, 1)], &[(1, 1); 3], &[(1, 1); 3], &[(2, 1), (1, 1), (1, 1)], &[(2, 2), (1, 1), (1, 1)], &[(1, 2), (1, 1), (1, 1)]]).to_vec();
        let mcus = blocks.div_ceil(factors.iter().map(|&(h, v)| h * v).sum());
        let mcux = 1 + r.below(mcus.min(40));
        Shape::across(r, factors, mcux, mcus)
    }

    /// `mcus` MCUs or a few more, `mcux` across.
    fn across(r: &mut Rng, factors: Vec<(usize, usize)>, mcux: usize, mcus: usize) -> Shape {
        let mcuy = mcus.div_ceil(mcux);
        let (h, v) = factors[0];
        let (width, height) = (8 * h * mcux - r.below(8 * h), 8 * v * mcuy - r.below(8 * v));
        Shape { factors, mcux, mcuy, width, height }
    }

    fn header(&self, r: &mut Rng, progressive: bool) -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8];
        for slot in 0..2 {
            // Now and then a table past what 16 bits hold with a sign.
            let wide = r.one_in(8);
            out.extend([0xFF, 0xDB, 0, if wide { 131 } else { 67 }, if wide { 0x10 | slot } else { slot }]);
            for _ in 0..64 {
                if wide {
                    out.extend((r.next() as u16).to_be_bytes());
                } else {
                    let most = r.of(&[2, 20, 255]);
                    out.push(1 + r.below(most) as u8);
                }
            }
        }
        let n = self.factors.len() as u8;
        out.extend([0xFF, if progressive { 0xC2 } else { 0xC1 }, 0, 8 + 3 * n, 8]);
        out.extend((self.height as u16).to_be_bytes());
        out.extend((self.width as u16).to_be_bytes());
        out.push(n);
        for (c, &(h, v)) in self.factors.iter().enumerate() {
            out.extend([c as u8 + 1, (h << 4 | v) as u8, u8::from(c > 0)]);
        }
        out
    }
}

fn restart_interval(n: usize, out: &mut Vec<u8>) {
    out.extend([0xFF, 0xDD, 0, 4]);
    out.extend((n as u16).to_be_bytes());
}

fn scan_header(comps: &[usize], ss: usize, se: usize, ah: u8, al: u8, out: &mut Vec<u8>) {
    out.extend([0xFF, 0xDA, 0, 6 + 2 * comps.len() as u8, comps.len() as u8]);
    for &c in comps {
        let slot = u8::from(c > 0);
        out.extend([c as u8 + 1, slot << 4 | slot]);
    }
    out.extend([ss as u8, se as u8, ah << 4 | al]);
}

/// Scan data with a restart marker between intervals.
struct Coded {
    out: Vec<u8>,
    bits: Bits,
    restart: usize,
    mcus: usize,
}

impl Coded {
    fn new(restart: usize) -> Coded {
        Coded { out: Vec::new(), bits: Bits::default(), restart, mcus: 0 }
    }

    /// Start an MCU, and say whether an interval starts with it.
    fn mcu(&mut self) -> bool {
        let first = self.restart > 0 && self.mcus > 0 && self.mcus.is_multiple_of(self.restart);
        if first {
            self.out.extend(std::mem::take(&mut self.bits).finish());
            self.out.extend([0xFF, 0xD0 + (self.mcus / self.restart - 1) as u8 % 8]);
        }
        self.mcus += 1;
        first
    }

    fn finish(mut self) -> Vec<u8> {
        self.out.extend(self.bits.finish());
        self.out
    }
}

/// A drawn sequential frame of about `blocks` blocks, with restart intervals of
/// `restart` blocks, or about that, unless it is 0. A `sound` one holds only
/// blocks the format allows.
pub(crate) fn sequential(r: &mut Rng, blocks: usize, restart: usize, sound: bool) -> Drawn {
    let mut shape = Shape::draw(r, blocks);
    let per_mcu: usize = shape.factors.iter().map(|&(h, v)| h * v).sum();
    let restart = restart.div_ceil(per_mcu);
    if (1..200).contains(&restart) && r.one_in(2) {
        // Whole intervals to a row, as decoding them alone needs.
        let across = restart * (1 + r.below(2));
        let mcus = shape.mcux * shape.mcuy;
        shape = Shape::across(r, shape.factors, across, mcus);
    }
    let mut data = shape.header(r, false);
    // Sizes past 11 are only for 12-bit samples.
    let sizes = if sound { 11 } else { 13 };
    let tables: Vec<(Table, Table)> = (0..2u8)
        .map(|slot| {
            let long = r.below(3);
            let dc = Table::draw(r, &(0..=sizes).collect::<Vec<_>>(), usize::from(long == 2));
            let ac = Table::draw(r, &runs_and_sizes(sizes), 1);
            dc.segment(0, slot, &mut data);
            ac.segment(1, slot, &mut data);
            (dc, ac)
        })
        .collect();
    if restart > 0 {
        restart_interval(restart, &mut data);
    }
    scan_header(&(0..shape.factors.len()).collect::<Vec<_>>(), 0, 63, 0, 0, &mut data);
    let coded = data.len();
    let mut out = Coded::new(restart);
    let mut drawn = Vec::new();
    // About how many symbols a block has, for some MCUs in a row.
    let mut symbols = 8;
    for _ in 0..shape.mcux * shape.mcuy {
        if r.one_in(60) {
            symbols = r.of(&[1, 4, 8, 12, 30, 200]);
        }
        out.mcu();
        for (c, &(h, v)) in shape.factors.iter().enumerate() {
            for _ in 0..h * v {
                let (dc, ac) = &tables[usize::from(c > 0)];
                drawn.push(sequential_block(r, dc, ac, symbols, sound, &mut out.bits));
            }
        }
    }
    data.extend(out.finish());
    data.extend([0xFF, 0xD9]);
    Drawn { data, coded, blocks: drawn, strayed: false }
}

fn sequential_block(r: &mut Rng, dc: &Table, ac: &Table, symbols: usize, sound: bool, bits: &mut Bits) -> [i16; 64] {
    let mut block = [0i16; 64];
    let magnitude = |r: &mut Rng, bits: &mut Bits, size: u32| {
        let raw = r.bits(size);
        bits.put(raw, size);
        extend(raw, size) as i16
    };
    let size = dc.symbol(r);
    bits.symbol(&dc.codes, size);
    block[0] = magnitude(r, bits, u32::from(size));
    if r.one_in(30) {
        // A block with runs of zeros and no coefficient after them.
        for _ in 0..r.below(4) {
            bits.symbol(&ac.codes, 0xF0);
        }
        bits.symbol(&ac.codes, 0);
        return block;
    }
    let mut k = 1;
    while k < 64 {
        let end = r.one_in(symbols);
        let symbol = if end { r.of(&[0, 0, 0, 0x10, 0xE0]) } else { ac.symbol(r) };
        let (run, size) = (usize::from(symbol >> 4), u32::from(symbol & 15));
        if size == 0 && run < 15 {
            // Any of these ends a sequential block.
            if end {
                bits.symbol(&ac.codes, symbol);
                break;
            }
            continue;
        }
        if k + run > 63 && (sound || !r.one_in(200)) {
            continue;
        }
        bits.symbol(&ac.codes, symbol);
        let v = magnitude(r, bits, size);
        k += run;
        if k < 64 {
            block[crate::markers::UNZIGZAG[k]] = v;
        }
        k += 1;
    }
    block
}

/// A drawn progressive frame of about `blocks` blocks. Its scans come in any
/// order over any bands, or in the order encoders write them. A `sound` one
/// holds no run past the end of a band.
pub(crate) fn progressive(r: &mut Rng, blocks: usize, sound: bool) -> Drawn {
    let shape = Shape::draw(r, blocks);
    let mut data = shape.header(r, true);
    let n = shape.factors.len();
    let mut frame = Coefficients {
        values: shape.factors.iter().map(|&(h, v)| vec![[0; 64]; shape.mcux * h * shape.mcuy * v]).collect(),
        shape,
    };
    let all: Vec<usize> = (0..n).collect();
    // Whether the scans of one component stray into each other's bands.
    let clash = !sound && r.one_in(2);
    let stray = if sound { 0 } else { r.of(&[2, 8, 200]) };
    let mut scans: Vec<(Vec<usize>, usize, usize, u8, u8)> = Vec::new();
    if clash {
        let split = 8 + r.below(48);
        let shift = r.of(&[1, 8]);
        scans = vec![(vec![0], 0, 0, 0, 1), (vec![0], split, 63, 0, shift), (vec![0], 1, split - 1, 0, 0), (vec![0], 0, 0, 0, 0)];
        for i in (1..scans.len()).rev() {
            scans.swap(i, r.below(i + 1));
        }
    } else if r.one_in(2) {
        let split = 1 + r.below(62);
        scans.push((all.clone(), 0, 0, 0, 1));
        scans.extend((0..n).flat_map(|c| [(vec![c], 1, split, 0, 2), (vec![c], split + 1, 63, 0, 2)]));
        scans.extend((0..n).map(|c| (vec![c], 1, 63, 2, 1)));
        scans.push((all, 0, 0, 1, 0));
        scans.extend((0..n).map(|c| (vec![c], 1, 63, 1, 0)));
    } else {
        // Now and then more than are decoded side by side.
        let most = if r.one_in(20) { 30 } else { 12 };
        for _ in 0..1 + r.below(most) {
            let shifts = if r.one_in(6) { 14 } else { 4 };
            let al = r.below(shifts) as u8;
            let ah = if r.one_in(2) { 0 } else { al + 1 };
            let c = vec![r.below(n)];
            if r.one_in(4) {
                scans.push((if r.one_in(3) { c } else { all.clone() }, 0, 0, ah, al));
            } else {
                let ss = 1 + r.below(63);
                let se = if r.one_in(2) { 63 } else { ss + r.below(64 - ss) };
                scans.push((c, ss, se, ah, al));
            }
        }
    }
    let mut coded = 0;
    let mut restart = 0;
    let mut strayed = false;
    for (comps, ss, se, ah, al) in scans {
        if r.one_in(4) {
            restart = if r.one_in(3) { 0 } else { 1 + r.below(70) };
            restart_interval(restart, &mut data);
        }
        let symbols = match (ss, ah) {
            (0, _) => (0..=15).collect(),
            // Small ones, two to a lookup, where runs stray.
            (_, 0) if clash => {
                let most = r.of(&[2, 15]);
                runs_and_sizes(3).into_iter().filter(|s| s & 15 == 0 || s >> 4 <= most).collect()
            }
            (_, 0) => runs_and_sizes(15),
            _ => runs_and_sizes(1),
        };
        let mut tables = Vec::new();
        for slot in 0..2 {
            let long = r.of(&[0, 1, 4, 20]);
            let t = Table::draw(r, &symbols, long);
            t.segment(u8::from(ss > 0), slot, &mut data);
            tables.push(t);
        }
        scan_header(&comps, ss, se, ah, al, &mut data);
        if coded == 0 {
            coded = data.len();
        }
        // One stray alone shows how that kind is met, where many hide it.
        let most = if clash { r.of(&[1, 1, 4, usize::MAX]) } else { usize::MAX };
        let strays = Cell::new(most);
        let band = Band { ss, se, ah, al, stray, strays, clash };
        data.extend(frame.scan(r, &comps, &band, &tables, restart));
        // Scans of wider shifts decode by the plain code, which takes strays.
        strayed |= al <= 6 && band.strays.get() < most;
    }
    data.extend([0xFF, 0xD9]);
    Drawn { data, coded, blocks: Vec::new(), strayed }
}

struct Band {
    ss: usize,
    se: usize,
    ah: u8,
    al: u8,
    /// One in how many runs past the band's end stays, or 0 for none.
    stray: usize,
    /// How many may still stay.
    strays: Cell<usize>,
    /// Whether to keep strays inside the block, where another scan's band is.
    clash: bool,
}

/// A progressive frame's coefficients so far, by zigzag position, which say how
/// many corrections a refinement holds.
struct Coefficients {
    values: Vec<Vec<[i16; 64]>>,
    shape: Shape,
}

impl Coefficients {
    fn scan(&mut self, r: &mut Rng, comps: &[usize], band: &Band, tables: &[Table], restart: usize) -> Vec<u8> {
        let mut out = Coded::new(restart);
        let Shape { factors, mcux, mcuy, width, height } = &self.shape;
        if comps.len() > 1 {
            for _ in 0..mcux * mcuy {
                out.mcu();
                for &c in comps {
                    for _ in 0..factors[c].0 * factors[c].1 {
                        dc(r, band, &tables[usize::from(c > 0)], &mut out.bits);
                    }
                }
            }
            return out.finish();
        }
        let c = comps[0];
        let (h, v) = factors[c];
        let (bw, bh) = ((width * h).div_ceil(8 * factors[0].0), (height * v).div_ceil(8 * factors[0].1));
        let table = &tables[usize::from(c > 0)];
        // How often a block is over at any symbol.
        let often = r.of(&[2, 5, 20]);
        let mut run = 0;
        for by in 0..bh {
            for bx in 0..bw {
                if out.mcu() {
                    run = 0;
                }
                let block = &mut self.values[c][by * mcux * h + bx];
                match (band.ss, band.ah) {
                    (0, _) => dc(r, band, table, &mut out.bits),
                    (_, 0) => first(r, band, table, often, block, &mut run, &mut out.bits),
                    _ => refine(r, band, table, often, block, &mut run, &mut out.bits),
                }
            }
        }
        out.finish()
    }
}

fn dc(r: &mut Rng, band: &Band, table: &Table, bits: &mut Bits) {
    if band.ah > 0 {
        bits.put(r.bits(1), 1);
        return;
    }
    let size = table.symbol(r);
    bits.symbol(&table.codes, size);
    bits.put(r.bits(u32::from(size)), u32::from(size));
}

/// An end-of-band run's symbol and length, with this block.
fn band_run(r: &mut Rng, table: &Table, bits: &mut Bits) -> u32 {
    let size = if r.one_in(10) { r.below(15) as u32 } else { r.below(4) as u32 };
    let extra = r.bits(size);
    bits.symbol(&table.codes, (size << 4) as u8);
    bits.put(extra, size);
    (1 << size) + extra
}

fn first(r: &mut Rng, band: &Band, table: &Table, often: usize, block: &mut [i16; 64], run: &mut u32, bits: &mut Bits) {
    if *run > 0 {
        *run -= 1;
        return;
    }
    let mut k = band.ss;
    while k <= band.se {
        if r.one_in(often) {
            *run = band_run(r, table, bits) - 1;
            return;
        }
        let symbol = table.symbol(r);
        let (zeros, size) = (usize::from(symbol >> 4), u32::from(symbol & 15));
        // A run past the band but inside the block may write what another scan
        // does, and only shows in which of them wrote last.
        let past = k + zeros > band.se;
        // One past the block ends the decode that would show it.
        let far = k + zeros > 63 && band.al <= 6 && (band.clash || !r.one_in(50));
        if size == 0 && zeros < 15 || past && (far || band.stray == 0 || band.strays.get() == 0 || !r.one_in(band.stray)) {
            continue;
        }
        if past {
            band.strays.set(band.strays.get() - 1);
        }
        let mut raw = r.bits(size);
        let value = |raw: u32| (extend(raw, size) as i16).wrapping_shl(u32::from(band.al));
        // No encoder shifts a whole coefficient out of 16 bits.
        while band.stray == 0 && size > 0 && value(raw) == 0 {
            raw = r.bits(size);
        }
        bits.symbol(&table.codes, symbol);
        bits.put(raw, size);
        k += zeros;
        if size > 0 && k < 64 {
            block[k] = value(raw);
        }
        k += 1;
    }
}

fn refine(r: &mut Rng, band: &Band, table: &Table, often: usize, block: &mut [i16; 64], run: &mut u32, bits: &mut Bits) {
    let bit = 1i16 << band.al;
    let correct = |r: &mut Rng, v: &mut i16, bits: &mut Bits| {
        let one = r.bits(1);
        bits.put(one, 1);
        if one == 1 && *v & bit == 0 {
            *v = if *v > 0 { v.wrapping_add(bit) } else { v.wrapping_sub(bit) };
        }
    };
    let mut k = band.ss;
    while *run == 0 && k <= band.se {
        if r.one_in(often) {
            *run = band_run(r, table, bits);
            break;
        }
        let symbol = table.symbol(r);
        let (zeros, size) = (usize::from(symbol >> 4), symbol & 15);
        let left = block[k..=band.se].iter().filter(|&&v| v == 0).count();
        if size == 0 && zeros < 15 {
            continue;
        }
        if zeros >= left && (band.stray == 0 || !r.one_in(100)) {
            // Too few zeros are left for most symbols, and maybe for any.
            if left < 4 {
                *run = band_run(r, table, bits);
            }
            continue;
        }
        bits.symbol(&table.codes, symbol);
        let positive = r.bits(1);
        if size > 0 {
            bits.put(positive, 1);
        }
        let mut zeros = zeros;
        while k <= band.se && (block[k] != 0 || zeros > 0) {
            if block[k] == 0 {
                zeros -= 1;
            } else {
                correct(r, &mut block[k], bits);
            }
            k += 1;
        }
        if size > 0 && k <= band.se {
            block[k] = if positive == 1 { bit } else { bit.wrapping_neg() };
        }
        k += 1;
    }
    if *run > 0 {
        for v in block.iter_mut().take(band.se + 1).skip(k).filter(|v| **v != 0) {
            correct(r, v, bits);
        }
        *run -= 1;
    }
}
