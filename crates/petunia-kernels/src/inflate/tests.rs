// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use super::*;

/// The base and the extra bits of the length symbols from 257 on and of the
/// distance symbols, worked out from their pattern (RFC 1951, 3.2.5).
fn length_of(sym: usize) -> (usize, u32) {
    match sym - 257 {
        s @ 0..8 => (3 + s, 0),
        28 => (258, 0),
        s => {
            let extra = s / 4 - 1;
            (3 + ((4 + s % 4) << extra), extra as u32)
        }
    }
}

fn distance_of(sym: usize) -> (usize, u32) {
    match sym {
        0..4 => (1 + sym, 0),
        _ => {
            let extra = sym / 2 - 1;
            (1 + ((2 + sym % 2) << extra), extra as u32)
        }
    }
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as usize % n
    }
}

/// The first code of each length and the canonical codes, `(code, length)`
/// with the code's first bit on top.
fn codes(lens: &[u8]) -> Vec<(u32, u32)> {
    let mut out = vec![(0, 0); lens.len()];
    let mut code = 0;
    for len in 1..=15u8 {
        code <<= 1;
        for (sym, _) in lens.iter().enumerate().filter(|&(_, &l)| l == len) {
            out[sym] = (code, u32::from(len));
            code += 1;
        }
        assert!(code <= 1 << len, "the code fits");
    }
    out
}

/// A writer of the stream's bits.
#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    n: usize,
}

impl Bits {
    fn put(&mut self, value: usize, n: u32) {
        for i in 0..n {
            if self.n.is_multiple_of(8) {
                self.bytes.push(0);
            }
            *self.bytes.last_mut().unwrap() |= ((value >> i & 1) as u8) << (self.n % 8);
            self.n += 1;
        }
    }

    fn code(&mut self, (code, len): (u32, u32)) {
        self.put((code.reverse_bits() >> (32 - len)) as usize, len);
    }
}

/// What a block is, one bit and one symbol at a time.
fn model(
    lits: &[u8],
    dists: &[u8],
    src: &[u8],
    mut at: usize,
    room: usize,
    before: &[u8],
) -> Result<(usize, Vec<u8>), Fail> {
    let bit = |at: usize| src.get(at / 8).is_some_and(|b| b >> (at % 8) & 1 == 1);
    let bits = |at: usize, n: u32| (0..n as usize).map(|i| usize::from(bit(at + i)) << i).sum::<usize>();
    // The symbols by length, and the codes of each length from its first on.
    let by_length = |lens: &[u8]| {
        let of = |len: u8| (0..lens.len()).filter(|&s| lens[s] == len).collect::<Vec<_>>();
        (1..=15).map(of).collect::<Vec<_>>()
    };
    let (lits, dists) = (by_length(lits), by_length(dists));
    let symbol = |at: usize, by_length: &[Vec<usize>]| {
        let (mut code, mut first) = (0, 0);
        for (i, syms) in by_length.iter().enumerate() {
            code = code << 1 | usize::from(bit(at + i));
            first <<= 1;
            if code - first < syms.len() {
                return Some((syms[code - first], i + 1));
            }
            first += syms.len();
        }
        None
    };
    let mut out = before.to_vec();
    let end = 8 * src.len();
    loop {
        // The fixed codes have two lengths and two distances that mean
        // nothing.
        let (sym, len) = symbol(at, &lits).filter(|&(sym, _)| sym < 286).ok_or(Fail::Literal)?;
        at += len;
        if sym <= 256 {
            if at > end {
                return Err(Fail::Short);
            }
            if sym == 256 {
                return Ok((at, out));
            }
            if out.len() == room {
                return Err(Fail::Full);
            }
            out.push(sym as u8);
            continue;
        }
        let (base, extra) = length_of(sym);
        let match_len = base + bits(at, extra);
        at += extra as usize;
        let (sym, len) = symbol(at, &dists).filter(|&(sym, _)| sym < 30).ok_or(Fail::Distance)?;
        at += len;
        let (base, extra) = distance_of(sym);
        let dist = base + bits(at, extra);
        at += extra as usize;
        if at > end {
            return Err(Fail::Short);
        }
        if dist > out.len() {
            return Err(Fail::Far);
        }
        if room - out.len() < match_len {
            return Err(Fail::Full);
        }
        for _ in 0..match_len {
            out.push(out[out.len() - dist]);
        }
    }
}

/// Code lengths for the symbols of which `used` is true: the leaves of a tree
/// drawn at random, which are one side deep or level by `lopsided`. With
/// `holes` some are left out, which leaves an incomplete code.
fn drawn_code(r: &mut Rng, used: &[bool], lopsided: bool, holes: bool) -> Vec<u8> {
    let mut syms: Vec<usize> = (0..used.len()).filter(|&s| used[s]).collect();
    for i in (1..syms.len()).rev() {
        syms.swap(i, r.below(i + 1));
    }
    let spare = if holes { 1 + r.below(4) } else { 0 };
    let mut leaves = vec![0u8];
    while leaves.len() < syms.len() + spare {
        let mut i = if lopsided { leaves.len() - 1 - r.below(leaves.len().min(3)) } else { r.below(leaves.len()) };
        if leaves[i] == 15 {
            i = (0..leaves.len()).min_by_key(|&i| leaves[i]).unwrap();
        }
        leaves[i] += 1;
        leaves.push(leaves[i]);
    }
    let mut lens = vec![0; used.len()];
    for (sym, len) in syms.into_iter().zip(leaves) {
        lens[sym] = len.max(1);
    }
    lens
}

/// A block of drawn symbols: its code lengths, its stream, which starts at bit
/// `at`, and the output before and after it.
struct Block {
    lits: Vec<u8>,
    dists: Vec<u8>,
    src: Vec<u8>,
    at: usize,
    before: Vec<u8>,
    out: Vec<u8>,
}

/// `n` symbols, about `matches` percent of them matches, up to `far` back.
fn drawn_block(r: &mut Rng, n: usize, matches: usize, far: usize, fixed: bool) -> Block {
    let before: Vec<u8> = (0..r.below(40)).map(|_| r.below(256) as u8).collect();
    let mut out = before.clone();
    let alphabet = 1 + r.below(256);
    // `(symbol, extra, distance symbol, its extra)`
    let mut symbols = Vec::new();
    for _ in 0..n {
        if r.below(100) < matches && !out.is_empty() {
            let (len_sym, dist_sym) = (257 + r.below(29), r.below(30));
            let ((base, x), (dist_base, dist_x)) = (length_of(len_sym), distance_of(dist_sym));
            // The code of 258 is not to be written with extra bits.
            let more = if len_sym == 284 { r.below(31) } else { r.below(1 << x) };
            let (len, dist_more) = (base + more, r.below(1 << dist_x));
            let dist = dist_base + dist_more;
            if dist <= out.len().min(far) {
                symbols.push((len_sym, more, dist_sym, dist_more));
                for _ in 0..len {
                    out.push(out[out.len() - dist]);
                }
                continue;
            }
        }
        // Low values more often.
        let sym = r.below(alphabet).min(r.below(alphabet));
        symbols.push((sym, 0, 0, 0));
        out.push(sym as u8);
    }
    let (lits, dists) = if fixed {
        let mut lits = vec![8; 288];
        lits[144..256].fill(9);
        lits[256..280].fill(7);
        (lits, vec![5; 32])
    } else {
        let (mut lits, mut dists) = (vec![false; 286], vec![false; 30]);
        lits[256] = true;
        for &(sym, _, dist, _) in &symbols {
            lits[sym] = true;
            dists[dist] |= sym > 256;
        }
        let (a, b, holes) = (r.below(2) == 0, r.below(2) == 0, r.below(2) == 0);
        (drawn_code(r, &lits, a, holes), drawn_code(r, &dists, b, holes))
    };
    let mut bits = Bits::default();
    let at = r.below(20);
    bits.put(0x5A5A5, at as u32);
    let (lit_codes, dist_codes) = (codes(&lits), codes(&dists));
    for (sym, more, dist, dist_more) in symbols {
        bits.code(lit_codes[sym]);
        if sym > 256 {
            bits.put(more, length_of(sym).1);
            bits.code(dist_codes[dist]);
            bits.put(dist_more, distance_of(dist).1);
        }
    }
    bits.code(lit_codes[256]);
    Block { lits, dists, src: bits.bytes, at, before, out }
}

impl Block {
    /// The block through a decoder, with `room` bytes of output, against the
    /// model.
    fn check(&self, d: &mut Decoder, fixed: bool, src: &[u8], room: usize, what: &str) {
        if fixed {
            d.fixed_codes();
        } else {
            d.dynamic_codes(&self.lits, &self.dists, src.len()).unwrap();
        }
        // What lies past the output must stay as it is.
        let mut out = vec![0xA5; room + 400];
        out[..self.before.len()].copy_from_slice(&self.before);
        let got = d.decode(src, self.at, &mut out[..room], self.before.len());
        let want = model(&self.lits, &self.dists, src, self.at, room, &self.before);
        match (got, want) {
            (Ok((at, op)), Ok((want_at, want))) => {
                assert_eq!((at, op), (want_at, want.len()), "{what}");
                assert!(out[..op] == want, "{what}: bytes");
            }
            // A literal that does not fit may share its entry with a match,
            // whose fault then comes first. Such a block fails in any room.
            (Err(got), Err(want)) if got != want => {
                assert_eq!(want, Fail::Full, "{what}: {got:?}");
                let roomy = model(&self.lits, &self.dists, src, self.at, usize::MAX, &self.before);
                assert_eq!(Err(got), roomy.map(|_| ()), "{what}");
            }
            (Err(_), Err(_)) => {}
            (got, want) => panic!("{what}: {got:?}, not {:?}", want.map(|(at, out)| (at, out.len()))),
        }
        assert!(out[room..].iter().all(|&b| b == 0xA5), "{what}: writes past the output");
    }
}

/// Fewer rounds without optimisation, where the model is slow, and under Miri.
const ROUNDS: usize = if cfg!(miri) {
    1
} else if cfg!(debug_assertions) {
    30
} else {
    300
};

#[test]
fn blocks_decode_as_the_model_does() {
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let mut d = Decoder::new();
    let (mut lanes, mut dense) = (0, 0);
    for round in 0..ROUNDS {
        for matches in [0, 2, 20, 60, 95] {
            for fixed in [false, true] {
                let n = [20, 400, 4000, 12_000][r.below(4)] / if cfg!(miri) { 10 } else { 1 };
                let far = [8, 40, 40_000][r.below(3)];
                let b = drawn_block(&mut r, n, matches, far, fixed);
                let what = format!("round {round}, {matches}% matches, fixed {fixed}");
                b.check(&mut d, fixed, &b.src, b.out.len(), &what);
                lanes += usize::from(d.kind == Kind::Lanes);
                dense += usize::from(d.kind == Kind::Dense);
                // Too little room, and more than enough.
                let short = b.before.len() + r.below(b.out.len() - b.before.len() + 1);
                b.check(&mut d, fixed, &b.src, short, &what);
                b.check(&mut d, fixed, &b.src, b.out.len() + 1000, &what);
                // Less input, and more.
                let cut = b.at.div_ceil(8) + r.below(b.src.len() - b.at.div_ceil(8) + 1);
                b.check(&mut d, fixed, &b.src[..cut], b.out.len(), &what);
                let mut src = b.src.clone();
                src.extend([0xFF; 700]);
                b.check(&mut d, fixed, &src, b.out.len(), &what);
                // Wrong bits.
                for _ in 0..3 {
                    let mut src = b.src.clone();
                    for _ in 0..=r.below(3) {
                        let i = r.below(src.len());
                        src[i] ^= 1 << r.below(8);
                    }
                    b.check(&mut d, fixed, &src, b.out.len() + 600, &what);
                }
                if r.below(8) == 0 {
                    d.start_stream();
                }
            }
        }
    }
    if !cfg!(miri) {
        assert!(dense > ROUNDS && (lanes > ROUNDS / 4 || !vectors()), "{lanes} blocks in lanes, {dense} dense");
    }
}

/// A lane may stop at the second half of a symbol of more than 11 bits, where
/// the output runs out or a match is wrong. The symbol is then decoded from
/// its start.
#[test]
fn long_codes_near_the_end_of_the_output() {
    // Most literals and the matches' length have 13 bits. The code is
    // complete, so that lanes stay in step.
    let mut lits = vec![0u8; 286];
    lits[..5].copy_from_slice(&[1, 2, 3, 4, 5]);
    lits[5..12].fill(10);
    lits[12..210].fill(13);
    (lits[256], lits[270]) = (13, 13);
    let mut dists = vec![0u8; 30];
    (dists[3], dists[29]) = (1, 1);
    let (lit_codes, dist_codes) = (codes(&lits), codes(&dists));
    let mut r = Rng(77);
    let mut bits = Bits::default();
    let mut out = Vec::new();
    for i in 0..6000 {
        if i % 50 == 49 {
            bits.code(lit_codes[270]);
            bits.put(1, length_of(270).1);
            bits.code(dist_codes[3]);
            for _ in 0..length_of(270).0 + 1 {
                out.push(out[out.len() - 4]);
            }
        } else {
            let sym = if r.below(3) == 0 { r.below(210) } else { r.below(2) };
            bits.code(lit_codes[sym]);
            out.push(sym as u8);
        }
    }
    bits.code(lit_codes[256]);
    let b = Block { lits, dists, src: bits.bytes, at: 0, before: vec![], out };
    let mut d = Decoder::new();
    let step = if cfg!(miri) { 1500 } else { 17 };
    let mut lanes = 0;
    for room in (0..=b.out.len()).step_by(step) {
        d.start_stream();
        b.check(&mut d, false, &b.src, room, &format!("room {room}"));
        lanes += usize::from(d.kind == Kind::Lanes);
    }
    assert!(lanes > 100 / step.min(100) || !vectors(), "{lanes} blocks stayed in lanes");
}

#[test]
fn a_code_that_no_symbol_has_is_an_error() {
    // One literal and the end, at two bits each: half of the codes are free.
    let mut lits = vec![0u8; 257];
    (lits[65], lits[256]) = (2, 2);
    let mut d = Decoder::new();
    for (src, want) in [(0b1000_0000u8, Ok((8, 3))), (0b0100_0000, Err(Fail::Literal))] {
        d.dynamic_codes(&lits, &[0], 1).unwrap();
        assert_eq!(d.decode(&[src], 0, &mut [0; 8], 0), want);
    }
    // A match without any distance code.
    lits.extend([2]);
    d.dynamic_codes(&lits, &[0], 1).unwrap();
    assert_eq!(d.decode(&[0b0000_0001], 0, &mut [0; 8], 0), Err(Fail::Distance));
    // Three codes of one bit.
    assert_eq!(d.dynamic_codes(&[1, 1, 1], &[0], 1), Err(Fail::Codes));
    assert_eq!(d.dynamic_codes(&[1, 1], &[1, 1, 1], 1), Err(Fail::Codes));
}

#[test]
#[should_panic(expected = "a block needs its codes first")]
fn a_block_without_tables_panics() {
    let _ = Decoder::new().decode(&[0; 8], 0, &mut [0; 8], 0);
}

/// Codes that need the most table entries of any that a block may send, the
/// first two incomplete, found by a search of every count of codes of each
/// length past the primary index.
#[test]
fn the_tables_hold_the_codes_that_need_the_most() {
    let code = |parts: &[(u8, usize)]| parts.iter().flat_map(|&(len, n)| vec![len; n]).collect::<Vec<u8>>();
    let lits = code(&[(12, 281), (13, 1), (14, 1), (15, 3)]);
    let dists = code(&[(10, 7), (11, 1), (12, 17), (13, 1), (14, 1), (15, 3)]);
    let mut d = Decoder::new();
    d.dynamic_codes(&lits, &dists, 0).unwrap();
    assert!(d.kind == Kind::Dense);
    d.dynamic_codes(&lits, &dists, 1 << 20).unwrap();
    d.change_to_dense();
}
