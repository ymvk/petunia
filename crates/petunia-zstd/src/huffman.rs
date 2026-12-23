// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Huffman literals (RFC 8878 section 4.2).
//!
//! Every lookup peeks [`PEEK`] bits, the format's longest code, so the table
//! has one entry per 11-bit pattern whatever the tree's depth, and a shorter
//! code fills every entry that starts with it. An entry packs the symbol in its
//! high byte and the code length in its low byte.
//!
//! Streams decode in rounds of [`PER_RELOAD`] lookups per container reload,
//! and the four streams of a block advance together so their lookups overlap.
//! A second table, built from the first, gives two symbols per lookup where
//! both codes fit in the peeked bits, which is most lookups on literals with
//! short codes; a stream's last symbols decode one at a time.

use crate::Error;
use crate::bits::Backward;
use crate::fse::{self, Cell};

/// The longest code the format allows, and the bits every lookup peeks.
pub(crate) const PEEK: u32 = 11;

/// One entry per [`PEEK`]-bit pattern.
pub(crate) const TABLE: usize = 1 << PEEK;

/// Symbols per stream between reloads. Five 11-bit codes use at most 55 of the
/// 57 bits a reload guarantees and move the stream back at most 7 bytes.
const PER_RELOAD: usize = 5;

/// The literal table of a frame, which a treeless literals block reuses.
pub(crate) struct Huffman {
    pub table: Box<[u16; TABLE]>,
    /// The symbols one lookup decodes. The first is in byte 0 and the second,
    /// if both codes fit in [`PEEK`] bits, in byte 1, with their total length
    /// in byte 2 and the count, 1 or 2, in byte 3. Bytes, which Arm's lookups
    /// take apart as an array, a sixth faster on two-symbol literals than
    /// shifting the fields out of a word; x86-64 still loads one word.
    pub pair: Box<[[u8; 4]; TABLE]>,
    /// Whether the two-symbol table pays for this tree. Each entry stands for
    /// one equally likely [`PEEK`]-bit pattern, so the share of entries with
    /// two symbols is the share of lookups that decode two.
    pub pairs_pay: bool,
    /// The entries of `pair` that hold two symbols, of [`TABLE`].
    pub doubles: usize,
    /// Whether `pair` has been built for the current `table`.
    pub pairs_built: bool,
    /// Whether a tree has been read in this frame.
    pub valid: bool,
    /// Each symbol's code length, for the two-lane streams.
    pub code_len: [u8; 256],
    weights: [u8; 256],
    fse: Vec<Cell>,
}

impl Huffman {
    pub(crate) fn new() -> Self {
        Huffman {
            table: Box::new([0; TABLE]),
            pair: Box::new([[0; 4]; TABLE]),
            pairs_pay: false,
            doubles: 0,
            pairs_built: false,
            valid: false,
            code_len: [0; 256],
            weights: [0; 256],
            fse: Vec::new(),
        }
    }

    /// Read the tree description at the start of `src` and rebuild the table,
    /// returning the bytes the description took.
    pub(crate) fn read_tree(&mut self, src: &[u8]) -> Result<usize, Error> {
        self.valid = false;
        self.pairs_built = false;
        let (count, used) = read_weights(src, &mut self.weights, &mut self.fse)?;
        let lens = build_table(&self.weights[..count], &mut self.table)?;
        self.doubles = pair_share(&lens);
        self.pairs_pay = self.doubles >= PAIRS_PAY;
        code_lengths(&self.table, &mut self.code_len);
        self.valid = true;
        Ok(used)
    }

    /// Ensure the two-symbol table is built when it pays for `regen` literals.
    #[inline]
    pub(crate) fn use_pairs(&mut self, regen: usize) -> bool {
        if !self.pairs_pay || regen < 128 {
            return false;
        }
        if !self.pairs_built {
            build_pairs(&self.table, &mut self.pair);
            self.pairs_built = true;
        }
        true
    }
}

/// Read the weights of every symbol but the last, returning their count and
/// the bytes the description took.
fn read_weights(src: &[u8], weights: &mut [u8; 256], cells: &mut Vec<Cell>) -> Result<(usize, usize), Error> {
    let &head = src.first().ok_or(Error::Truncated("Huffman tree description"))?;
    if head >= 128 {
        // Direct 4-bit weights, two to a byte, high nibble first.
        let count = usize::from(head) - 127;
        let bytes = src.get(1..1 + count.div_ceil(2)).ok_or(Error::Truncated("Huffman tree description"))?;
        for (i, w) in weights[..count].iter_mut().enumerate() {
            let b = bytes[i / 2];
            *w = if i % 2 == 0 { b >> 4 } else { b & 0x0F };
        }
        return Ok((count, 1 + bytes.len()));
    }
    // FSE-coded weights: a distribution, then one backward stream decoded by
    // two interleaved states that share the table.
    let len = usize::from(head);
    let data = src.get(1..1 + len).ok_or(Error::Truncated("Huffman tree description"))?;
    let (dist, used) = fse::read_distribution(data, 6, 12)?;
    fse::build(&dist.probs[..dist.symbols], dist.log, cells)?;
    let stream = data.get(used..).ok_or(Error::Truncated("Huffman weights"))?;
    let mut pad = [0u8; 8];
    let mut br = Backward::new(stream, &mut pad)?;
    let log = u32::from(dist.log);
    let mask = cells.len() - 1;
    let mut s1 = br.read(log) as usize & mask;
    let mut s2 = br.read(log) as usize & mask;
    let mut count = 0usize;
    // Each state emits its symbol and steps. When a step reads past the start
    // of the stream, the other state emits its last symbol and decoding ends.
    loop {
        for turn in 0..2 {
            let (state, other) = if turn == 0 { (&mut s1, s2) } else { (&mut s2, s1) };
            if count >= 255 {
                return Err(Error::Corrupt("too many Huffman weights"));
            }
            let c = cells[*state];
            weights[count] = c.symbol;
            count += 1;
            if br.consumed >= 48 {
                br.reload();
            }
            *state = (usize::from(c.base) + br.read(u32::from(c.nb)) as usize) & mask;
            if br.bits_left() < 0 {
                if count >= 255 {
                    return Err(Error::Corrupt("too many Huffman weights"));
                }
                weights[count] = cells[other].symbol;
                return Ok((count + 1, 1 + len));
            }
        }
    }
}

/// The entries of a two-symbol table that hold two symbols, from the count of
/// codes of each length (`lens[l]` codes of `l` bits).
///
/// Codes of at most `k` bits cover `Σ lens[l] 2^(k - l)` of the `2^k`
/// patterns of `k` bits. An entry holds two symbols when the code after its
/// first, of `l1` bits, is at most `PEEK - l1` bits, so the count is
/// `Σ lens[l1] 2^(PEEK - l1)` times that share at `k = PEEK - l1`. That is
/// what [`build_pairs`] counts, without building the table.
fn pair_share(lens: &[u32; 13]) -> usize {
    let mut doubles = 0u64;
    for l1 in 1..=PEEK as usize {
        let k = PEEK as usize - l1;
        let covered: u64 = (1..=k).map(|l| u64::from(lens[l]) << (k - l)).sum();
        doubles += u64::from(lens[l1]) * covered;
    }
    doubles as usize
}

/// Build the 11-bit table from the weights of every symbol but the last,
/// whose weight completes the total to a power of two, returning the count of
/// codes of each length.
fn build_table(weights: &[u8], table: &mut [u16; TABLE]) -> Result<[u32; 13], Error> {
    let mut total = 0u32;
    for &w in weights {
        if w > PEEK as u8 {
            return Err(Error::Corrupt("Huffman weight over 11"));
        }
        if w > 0 {
            total += 1 << (w - 1);
        }
    }
    if total == 0 {
        return Err(Error::Corrupt("Huffman tree with no weights"));
    }
    let max_bits = 32 - total.leading_zeros();
    if max_bits > PEEK {
        return Err(Error::Corrupt("Huffman tree deeper than 11 bits"));
    }
    let rest = (1u32 << max_bits) - total;
    if !rest.is_power_of_two() {
        return Err(Error::Corrupt("Huffman weights do not complete a tree"));
    }
    let last = rest.trailing_zeros() as u8 + 1;
    let symbols = weights.len() + 1;
    // Codes go out from the lowest weight up, symbols in natural order within a
    // weight; weight w covers 2^(w-1) patterns at the tree's depth.
    let mut start = [0usize; 13];
    let weight_of = |s: usize| if s < weights.len() { weights[s] } else { last };
    let mut slots = [0usize; 13];
    for s in 0..symbols {
        slots[usize::from(weight_of(s))] += 1;
    }
    let shift = PEEK - max_bits;
    let mut at = 0usize;
    for w in 1..=max_bits as usize {
        start[w] = at;
        at += slots[w] << (w - 1 + shift as usize);
    }
    debug_assert_eq!(at, TABLE);
    let mut lens = [0u32; 13];
    for w in 1..=max_bits as usize {
        lens[max_bits as usize + 1 - w] = slots[w] as u32;
    }
    for s in 0..symbols {
        let w = usize::from(weight_of(s));
        if w == 0 {
            continue;
        }
        let n = 1usize << (w - 1 + shift as usize);
        let entry = ((s as u16) << 8) | (max_bits as u16 + 1 - w as u16);
        table[start[w]..start[w] + n].fill(entry);
        start[w] += n;
    }
    Ok(lens)
}

/// Each symbol's code length, read off a built table, where a symbol's
/// entries are one run of `1 << (PEEK - length)`.
fn code_lengths(table: &[u16; TABLE], lens: &mut [u8; 256]) {
    let mut at = 0;
    while at < TABLE {
        let e = table[at];
        let len = e & 0xFF;
        lens[usize::from(e >> 8)] = len as u8;
        at += 1 << (PEEK - u32::from(len));
    }
}

/// The entries of [`TABLE`] that must hold two symbols for the two-symbol
/// table to decode a stream faster than the one-symbol table. A two-symbol
/// lookup costs more than a one-symbol one, and noisy 8-bit samples, whose
/// codes are long, measured slower through it.
const PAIRS_PAY: usize = TABLE / 4;

/// The two-symbol table from the one-symbol `table`, returning how many
/// entries hold two symbols. After a first code of `l1` bits the peeked
/// pattern holds `PEEK - l1` known bits of the next code, and the one-symbol
/// entry at those bits is the next symbol whenever its code is no longer than
/// that.
fn build_pairs(table: &[u16; TABLE], pair: &mut [[u8; 4]; TABLE]) -> usize {
    let mut doubles = 0;
    for (idx, slot) in pair.iter_mut().enumerate() {
        let e1 = u32::from(table[idx]);
        let l1 = e1 & 0xFF;
        let e2 = u32::from(table[(idx << l1) & (TABLE - 1)]);
        let l2 = e2 & 0xFF;
        *slot = if l1 + l2 <= PEEK {
            doubles += 1;
            [(e1 >> 8) as u8, (e2 >> 8) as u8, (l1 + l2) as u8, 2]
        } else {
            [(e1 >> 8) as u8, 0, l1 as u8, 1]
        };
    }
    doubles
}

/// One stream into `out`, which is exactly the stream's symbol count.
pub(crate) fn decode_1(huf: &mut Huffman, stream: &[u8], out: &mut [u8]) -> Result<(), Error> {
    let mut pad = [0u8; 8];
    let mut s = Backward::new(stream, &mut pad)?;
    let mut done = 0;
    if huf.use_pairs(out.len()) {
        let src = s.src();
        let mut lane = Lane::of(&s, 0);
        loop {
            let rounds = (lane.pos / 7).min((out.len() - done) / (2 * PER_RELOAD));
            if rounds == 0 {
                break;
            }
            for _ in 0..rounds {
                for _ in 0..PER_RELOAD {
                    lane.pair(&huf.pair, out, &mut done);
                }
                lane.reload(src);
            }
        }
        lane.put_back(&mut s, 0);
    }
    done += decode_fast(&huf.table, &mut s, &mut out[done..]);
    decode_tail(&huf.table, &mut s, &mut out[done..])?;
    finish(&s)
}

/// A stream in the rounds. The container's unused bits sit at the top of
/// `bits`, so a lookup is one shift and a step another, with the bits `used`
/// of the word at `pos` counted beside them for the next reload. The count
/// stays off the chain from one lookup to the next, which is the loop's
/// bound.
#[derive(Clone, Copy)]
struct Lane {
    bits: u64,
    used: u32,
    pos: usize,
}

impl Lane {
    /// The lane of `s`, a stream that starts `start` bytes into the bytes the
    /// lane reads.
    fn of(s: &Backward<'_>, start: usize) -> Lane {
        Lane { bits: s.left_aligned(), used: s.consumed, pos: start + s.pos }
    }

    fn put_back(self, s: &mut Backward<'_>, start: usize) {
        s.seek(self.pos - start, self.used);
    }

    /// One symbol. Needs `used <= 53`, so the 11-bit lookup stays in the
    /// word.
    #[inline(always)]
    fn symbol(&mut self, table: &[u16; TABLE]) -> u8 {
        let e = table[(self.bits >> (64 - PEEK)) as usize];
        // The length is the low byte, at most 11, so masking to the shift
        // range keeps it whole.
        self.bits <<= e & 63;
        self.used += u32::from(e & 63);
        (e >> 8) as u8
    }

    /// One or two symbols into `out` at `*at`, which has two bytes free,
    /// moving `*at` past them. Needs `used <= 53`.
    #[inline(always)]
    fn pair(&mut self, table: &[[u8; 4]; TABLE], out: &mut [u8], at: &mut usize) {
        let [first, second, len, count] = table[(self.bits >> (64 - PEEK)) as usize];
        out[*at..*at + 2].copy_from_slice(&[first, second]);
        let len = u32::from(len & 63);
        self.bits <<= len;
        self.used += len;
        *at += usize::from(count);
    }

    /// Move back over the whole bytes used; needs `pos >= used / 8`.
    #[inline(always)]
    fn reload(&mut self, src: &[u8]) {
        self.pos -= (self.used >> 3) as usize;
        self.used &= 7;
        self.bits = crate::bits::le64(src, self.pos) << self.used;
    }

    /// [`Lane::reload`] without a slice bounds check.
    ///
    /// # Safety
    ///
    /// `self.pos - (self.used >> 3)` must be at most `src_len - 8`.
    #[cfg(not(target_arch = "x86_64"))]
    #[allow(unsafe_code)]
    #[inline(always)]
    unsafe fn reload_unchecked(&mut self, src: *const u8) {
        self.pos -= (self.used >> 3) as usize;
        self.used &= 7;
        // SAFETY: caller guarantees `self.pos + 8 <= src_len`.
        self.bits = unsafe { crate::bits::le64_unchecked(src.add(self.pos)) } << self.used;
    }
}

/// Four streams into the four segments of `out`. The streams lie one after
/// another in `data`, the first three `lens` bytes long, which the caller has
/// checked fit. The first three segments take `(len + 3) / 4` symbols and the
/// last the rest.
pub(crate) fn decode_4(huf: &mut Huffman, data: &[u8], lens: [usize; 3], out: &mut [u8]) -> Result<(), Error> {
    let use_pairs = huf.use_pairs(out.len());
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    if std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("bmi2") {
        // SAFETY: the CPU has BMI1 and BMI2, checked above.
        #[allow(unsafe_code)]
        return unsafe { decode_4_bmi(huf, use_pairs, data, lens, out) };
    }
    decode_4_body(huf, use_pairs, data, lens, out)
}

/// [`decode_4`] compiled for BMI1 and BMI2, whose shifts take their count
/// from any register and leave the flags alone, as the rounds want.
///
/// # Safety
///
/// The CPU must support BMI1 and BMI2.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "bmi1,bmi2")]
#[allow(unsafe_code)]
unsafe fn decode_4_bmi(huf: &Huffman, use_pairs: bool, data: &[u8], lens: [usize; 3], out: &mut [u8]) -> Result<(), Error> {
    decode_4_body(huf, use_pairs, data, lens, out)
}

#[inline(always)]
fn decode_4_body(huf: &Huffman, use_pairs: bool, data: &[u8], lens: [usize; 3], out: &mut [u8]) -> Result<(), Error> {
    if out.len() < 6 {
        return Err(Error::Corrupt("four literal streams need six literals"));
    }
    let [a, b, c] = lens;
    let starts = [0, a, a + b, a + b + c];
    let seg = out.len().div_ceil(4);
    let (o0, rest) = out.split_at_mut(seg);
    let (o1, rest) = rest.split_at_mut(seg);
    let (o2, o3) = rest.split_at_mut(seg);
    let mut o = [o0, o1, o2, o3];
    let mut pads = [[0u8; 8]; 4];
    let [p0, p1, p2, p3] = &mut pads;
    let mut s = [
        Backward::new(&data[..a], p0)?,
        Backward::new(&data[a..a + b], p1)?,
        Backward::new(&data[a + b..a + b + c], p2)?,
        Backward::new(&data[a + b + c..], p3)?,
    ];
    // Long segments go to the eight-lane legs first, and what they leave to
    // the four-lane rounds and the tails.
    let led = if crate::relay::pays(o[3].len(), use_pairs) { crate::relay::run(huf, use_pairs, &mut s, &mut o) } else { [0; 4] };
    let [o0, o1, o2, o3] = o;
    let mut o = [&mut o0[led[0]..], &mut o1[led[1]..], &mut o2[led[2]..], &mut o3[led[3]..]];
    let done = if use_pairs {
        pairs_4(&huf.pair, data, starts, &mut s, &mut o)
    } else {
        rounds_4(&huf.table, data, starts, &mut s, &mut o)
    };
    for ((s, o), n) in s.iter_mut().zip(o).zip(done) {
        let o = &mut o[n..];
        let d = decode_fast(&huf.table, s, o);
        decode_tail(&huf.table, s, &mut o[d..])?;
        finish(s)?;
    }
    Ok(())
}

/// Whole rounds of five symbols from each of the four streams, returning the
/// symbols each stream wrote. Symbol-major, so the four lookups of a step are
/// independent, while every stream has a round's input and every segment a
/// round's room (after the eight-lane legs the last segment need not be the
/// shortest); the input bound is retaken after each batch,
/// as in `decode_fast`. The rounds run on lanes that nothing else borrows, so
/// they stay in registers.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn rounds_4(table: &[u16; TABLE], data: &[u8], starts: [usize; 4], s: &mut [Backward<'_>; 4], o: &mut [&mut [u8]; 4]) -> [usize; 4] {
    // A stream too short for a round, which may be one padded to a word,
    // leaves every stream to the one-symbol tails, untouched.
    if s.iter().any(|s| s.pos < 7) {
        return [0; 4];
    }
    let [o0, o1, o2, o3] = o;
    let mut n = 0;
    let mut r = [0, 1, 2, 3].map(|k| Lane::of(&s[k], starts[k]));
    let [r0, r1, r2, r3] = &mut r;
    let src_ptr = data.as_ptr();
    assert!(r0.pos + 8 <= data.len() && r1.pos + 8 <= data.len() && r2.pos + 8 <= data.len() && r3.pos + 8 <= data.len());
    loop {
        let input = (r0.pos - starts[0]).min(r1.pos - starts[1]).min(r2.pos - starts[2]).min(r3.pos - starts[3]) / 7;
        let rounds = input.min((o0.len().min(o1.len()).min(o2.len()).min(o3.len()) - n) / PER_RELOAD);
        if rounds == 0 {
            break;
        }
        let end = n + rounds * PER_RELOAD;
        let chunks = o0[n..end]
            .as_chunks_mut::<PER_RELOAD>()
            .0
            .iter_mut()
            .zip(o1[n..end].as_chunks_mut::<PER_RELOAD>().0)
            .zip(o2[n..end].as_chunks_mut::<PER_RELOAD>().0)
            .zip(o3[n..end].as_chunks_mut::<PER_RELOAD>().0);
        for (((d0, d1), d2), d3) in chunks {
            for k in 0..PER_RELOAD {
                d0[k] = r0.symbol(table);
                d1[k] = r1.symbol(table);
                d2[k] = r2.symbol(table);
                d3[k] = r3.symbol(table);
            }
            // SAFETY: each lane started with `pos + 8 <= data.len()` and at
            // least `7 * rounds` bytes above `starts[k]`, and each round moves
            // `pos` back by at most 7 bytes.
            #[allow(unsafe_code)]
            unsafe {
                r0.reload_unchecked(src_ptr);
                r1.reload_unchecked(src_ptr);
                r2.reload_unchecked(src_ptr);
                r3.reload_unchecked(src_ptr);
            }
        }
        n = end;
    }
    for k in 0..4 {
        r[k].put_back(&mut s[k], starts[k]);
    }
    [n; 4]
}

/// [`rounds_4`] for x86-64, whose 16 registers cannot hold four lanes, so
/// each stream keeps only its bits and a pointer into its bytes. The bits sit
/// above a marker bit, whose trailing zeros count the bits used since the
/// last load, and the reads go through the pointers unchecked, since the
/// rounds' input bound is what keeps them in the streams.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn rounds_4(table: &[u16; TABLE], data: &[u8], starts: [usize; 4], s: &mut [Backward<'_>; 4], o: &mut [&mut [u8]; 4]) -> [usize; 4] {
    // A stream too short for a round, which may be one padded to a word,
    // leaves every stream to the one-symbol tails, untouched.
    if s.iter().any(|s| s.pos < 7) {
        return [0; 4];
    }
    let [o0, o1, o2, o3] = o;
    let mut n = 0;
    let (mut b0, mut b1, mut b2, mut b3) = (marked(&s[0]), marked(&s[1]), marked(&s[2]), marked(&s[3]));
    let mut at = [0, 1, 2, 3].map(|k| starts[k] + s[k].pos);
    loop {
        let input = (0..4).map(|k| at[k] - starts[k]).min().unwrap_or(0) / 7;
        let rounds = input.min((o0.len().min(o1.len()).min(o2.len()).min(o3.len()) - n) / PER_RELOAD);
        if rounds == 0 {
            break;
        }
        let end = n + rounds * PER_RELOAD;
        let chunks = o0[n..end]
            .as_chunks_mut::<PER_RELOAD>()
            .0
            .iter_mut()
            .zip(o1[n..end].as_chunks_mut::<PER_RELOAD>().0)
            .zip(o2[n..end].as_chunks_mut::<PER_RELOAD>().0)
            .zip(o3[n..end].as_chunks_mut::<PER_RELOAD>().0);
        let [mut i0, mut i1, mut i2, mut i3] = at.map(|a| word_at(data, a));
        for (((d0, d1), d2), d3) in chunks {
            for k in 0..PER_RELOAD {
                d0[k] = marked_symbol(table, &mut b0);
                d1[k] = marked_symbol(table, &mut b1);
                d2[k] = marked_symbol(table, &mut b2);
                d3[k] = marked_symbol(table, &mut b3);
            }
            // SAFETY: each stream had the input for `rounds` rounds when the
            // batch began, at least 7 bytes a round past its start, and a
            // round moves its pointer back at most 7 bytes; so every word
            // read starts at or after the stream's start, and at or before
            // the word the batch began on.
            #[allow(unsafe_code)]
            unsafe {
                marked_reload(&mut i0, &mut b0);
                marked_reload(&mut i1, &mut b1);
                marked_reload(&mut i2, &mut b2);
                marked_reload(&mut i3, &mut b3);
            }
        }
        for (a, i) in at.iter_mut().zip([i0, i1, i2, i3]) {
            *a = i as usize - data.as_ptr() as usize;
        }
        n = end;
    }
    for (k, b) in [b0, b1, b2, b3].into_iter().enumerate() {
        s[k].seek(at[k] - starts[k], b.trailing_zeros());
    }
    [n; 4]
}

/// [`rounds_4`] through the two-symbol table. Each stream advances by what
/// its lookups decode, so the streams keep their own positions, and a round
/// runs while every stream has the input for one and room for ten symbols.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn pairs_4(table: &[[u8; 4]; TABLE], data: &[u8], starts: [usize; 4], s: &mut [Backward<'_>; 4], o: &mut [&mut [u8]; 4]) -> [usize; 4] {
    // A stream too short for a round, which may be one padded to a word,
    // leaves every stream to the one-symbol tails, untouched.
    if s.iter().any(|s| s.pos < 7) {
        return [0; 4];
    }
    let [o0, o1, o2, o3] = o;
    let (mut n0, mut n1, mut n2, mut n3) = (0usize, 0usize, 0usize, 0usize);
    let mut r = [0, 1, 2, 3].map(|k| Lane::of(&s[k], starts[k]));
    let [r0, r1, r2, r3] = &mut r;
    let src_ptr = data.as_ptr();
    assert!(r0.pos + 8 <= data.len() && r1.pos + 8 <= data.len() && r2.pos + 8 <= data.len() && r3.pos + 8 <= data.len());
    loop {
        let input = (r0.pos - starts[0]).min(r1.pos - starts[1]).min(r2.pos - starts[2]).min(r3.pos - starts[3]) / 7;
        let room = (o0.len() - n0).min(o1.len() - n1).min(o2.len() - n2).min(o3.len() - n3) / (2 * PER_RELOAD);
        let rounds = input.min(room);
        if rounds == 0 {
            break;
        }
        for _ in 0..rounds {
            for _ in 0..PER_RELOAD {
                r0.pair(table, o0, &mut n0);
                r1.pair(table, o1, &mut n1);
                r2.pair(table, o2, &mut n2);
                r3.pair(table, o3, &mut n3);
            }
            // SAFETY: each lane started with `pos + 8 <= data.len()` and at
            // least `7 * rounds` bytes above `starts[k]`, and each round moves
            // `pos` back by at most 7 bytes.
            #[allow(unsafe_code)]
            unsafe {
                r0.reload_unchecked(src_ptr);
                r1.reload_unchecked(src_ptr);
                r2.reload_unchecked(src_ptr);
                r3.reload_unchecked(src_ptr);
            }
        }
    }
    for k in 0..4 {
        r[k].put_back(&mut s[k], starts[k]);
    }
    [n0, n1, n2, n3]
}

/// [`pairs_4`] for x86-64, on marked bits and pointers as [`rounds_4`]
/// there. The output moves through a pointer per segment too, since four
/// slices and their positions on top of the streams spilled out of the 16
/// registers, and each pair's bound is the batch's room check.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn pairs_4(table: &[[u8; 4]; TABLE], data: &[u8], starts: [usize; 4], s: &mut [Backward<'_>; 4], o: &mut [&mut [u8]; 4]) -> [usize; 4] {
    // A stream too short for a round, which may be one padded to a word,
    // leaves every stream to the one-symbol tails, untouched.
    if s.iter().any(|s| s.pos < 7) {
        return [0; 4];
    }
    let len = [0, 1, 2, 3].map(|k| o[k].len());
    let base = [0, 1, 2, 3].map(|k| o[k].as_mut_ptr());
    let [mut p0, mut p1, mut p2, mut p3] = base;
    let (mut b0, mut b1, mut b2, mut b3) = (marked(&s[0]), marked(&s[1]), marked(&s[2]), marked(&s[3]));
    let mut at = [0, 1, 2, 3].map(|k| starts[k] + s[k].pos);
    let written = |p: [*mut u8; 4]| [0, 1, 2, 3].map(|k| p[k].addr() - base[k].addr());
    loop {
        let input = (0..4).map(|k| at[k] - starts[k]).min().unwrap_or(0) / 7;
        let n = written([p0, p1, p2, p3]);
        let room = (0..4).map(|k| len[k] - n[k]).min().unwrap_or(0) / (3 * PER_RELOAD);
        let rounds = input.min(room);
        if rounds == 0 {
            break;
        }
        let [mut i0, mut i1, mut i2, mut i3] = at.map(|a| word_at(data, a));
        for _ in 0..rounds {
            // SAFETY: a lookup writes two bytes at its segment's pointer and
            // moves it on at most three, so a round moves each pointer at
            // most `3 * PER_RELOAD` and writes no further; every segment had
            // room for `rounds` rounds when the batch began. The reloads are
            // as in `rounds_4`.
            #[allow(unsafe_code)]
            unsafe {
                for _ in 0..PER_RELOAD {
                    marked_pair(table, &mut b0, &mut p0);
                    marked_pair(table, &mut b1, &mut p1);
                    marked_pair(table, &mut b2, &mut p2);
                    marked_pair(table, &mut b3, &mut p3);
                }
                marked_reload(&mut i0, &mut b0);
                marked_reload(&mut i1, &mut b1);
                marked_reload(&mut i2, &mut b2);
                marked_reload(&mut i3, &mut b3);
            }
        }
        for (a, i) in at.iter_mut().zip([i0, i1, i2, i3]) {
            *a = i as usize - data.as_ptr() as usize;
        }
    }
    for (k, b) in [b0, b1, b2, b3].into_iter().enumerate() {
        s[k].seek(at[k] - starts[k], b.trailing_zeros());
    }
    written([p0, p1, p2, p3])
}

/// The container's unused bits moved to the top, above a marker bit at the
/// count of bits used. Needs `consumed < 64`.
#[cfg(target_arch = "x86_64")]
fn marked(s: &Backward<'_>) -> u64 {
    s.left_aligned() | 1 << s.consumed
}

/// One symbol from marked bits. Needs at most 53 bits used since the load.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn marked_symbol(table: &[u16; TABLE], bits: &mut u64) -> u8 {
    let e = table[(*bits >> (64 - PEEK)) as usize];
    *bits <<= e & 63;
    (e >> 8) as u8
}

/// One or two symbols from marked bits, as [`Lane::pair`], written at `op`,
/// which moves past them. The entry is loaded as one word. Its fields loaded
/// as bytes each needed a register of their own, and with four streams'
/// state in the 16 that spilled the streams' bits. The step is the count
/// masked to two bits, one shift; one plus the count's high bit took a bit
/// test and an add with carry, and on Intel cores before Ice Lake shifts,
/// bit tests and adds with carry share two ports, which bound this loop.
///
/// # Safety
///
/// The two bytes at `op` are writable.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn marked_pair(table: &[[u8; 4]; TABLE], bits: &mut u64, op: &mut *mut u8) {
    let e = u32::from_le_bytes(table[(*bits >> (64 - PEEK)) as usize]);
    // SAFETY: the caller's. An entry's count is 1 or 2, and masked to two
    // bits `op` moves at most 3 whatever the entry holds.
    unsafe {
        op.cast::<[u8; 2]>().write_unaligned((e as u16).to_le_bytes());
        *op = op.add((e >> 24 & 3) as usize);
    }
    *bits <<= (e >> 16) & 63;
}

/// A pointer to the word at `data[at..]`, which must be in `data`, carrying
/// all of `data`, since the rounds move it back toward the stream's start.
#[cfg(target_arch = "x86_64")]
fn word_at(data: &[u8], at: usize) -> *const u8 {
    assert!(at + 8 <= data.len(), "the word is in the streams");
    data.as_ptr().wrapping_add(at)
}

/// Move marked bits back over the whole bytes used. At most 63 bits are
/// used, so the marker is still in the word, and the pointer moves back at
/// most 7 bytes. The word's lowest bit gives way to the marker; a round never
/// reaches it.
///
/// # Safety
///
/// The 8 bytes at the pointer, once moved back, are readable.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn marked_reload(ip: &mut *const u8, bits: &mut u64) {
    let used = bits.trailing_zeros();
    // SAFETY: the caller's.
    unsafe {
        *ip = ip.sub((used >> 3) as usize);
        *bits = (u64::from_le_bytes(ip.cast::<[u8; 8]>().read_unaligned()) | 1) << (used & 7);
    }
}

/// One symbol. Needs `consumed <= 53`, so the 11-bit peek stays in the
/// container.
#[inline(always)]
fn symbol(table: &[u16; TABLE], s: &mut Backward<'_>) -> u8 {
    let e = table[s.peek(PEEK) as usize];
    s.consume(u32::from(e as u8));
    (e >> 8) as u8
}

/// Whole rounds of one stream while its container can reload without a bounds
/// concern, returning the symbols written. A round moves the stream back at
/// most 7 bytes, so `pos / 7` rounds are always safe; most move less, so the
/// bound is retaken after each batch.
#[inline(always)]
fn decode_fast(table: &[u16; TABLE], s: &mut Backward<'_>, out: &mut [u8]) -> usize {
    let mut done = 0;
    loop {
        let rounds = (s.pos / 7).min((out.len() - done) / PER_RELOAD);
        if rounds == 0 {
            return done;
        }
        let n = rounds * PER_RELOAD;
        let src = s.src();
        let mut lane = Lane::of(s, 0);
        for chunk in out[done..done + n].as_chunks_mut::<PER_RELOAD>().0 {
            for o in chunk {
                *o = lane.symbol(table);
            }
            lane.reload(src);
        }
        lane.put_back(s, 0);
        done += n;
    }
}

/// The rest of one stream, a symbol at a time, reading zeros past its start.
fn decode_tail(table: &[u16; TABLE], s: &mut Backward<'_>, out: &mut [u8]) -> Result<(), Error> {
    for o in out {
        if s.consumed > 64 - PEEK {
            s.reload();
            if s.consumed >= 64 {
                return Err(Error::Corrupt("literal stream too short"));
            }
        }
        *o = symbol(table, s);
    }
    Ok(())
}

/// A stream must be used exactly, every bit and no more.
fn finish(s: &Backward<'_>) -> Result<(), Error> {
    if s.bits_left() != 0 {
        return Err(Error::Corrupt("literal stream not consumed exactly"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_tree_and_stream() {
        // RFC 8878 section 4.2.1.3: weights 4, 3, 2, 0, 1 and a deduced 1 for
        // symbol 5 give codes 1, 01, 001, -, 0000, 0001 (table 25). The
        // example stream of section 4.2.2 was written with the two 4-bit codes
        // swapped, so under table 25 it reads "0154".
        let mut huf = Huffman::new();
        build_table(&[4, 3, 2, 0, 1], &mut huf.table).unwrap();
        huf.pairs_pay = build_pairs(&huf.table, &mut huf.pair) >= PAIRS_PAY;
        let table = &huf.table;
        let len_of = |s: u16| table.iter().find(|&&e| e >> 8 == s).map(|e| e & 0xFF);
        assert_eq!(len_of(0), Some(1));
        assert_eq!(len_of(1), Some(2));
        assert_eq!(len_of(2), Some(3));
        assert_eq!(len_of(3), None);
        assert_eq!(len_of(4), Some(4));
        assert_eq!(len_of(5), Some(4));
        let mut out = [0u8; 4];
        decode_1(&mut huf, &[0b0001_0000, 0b0000_1101], &mut out).unwrap();
        assert_eq!(out, [0, 1, 5, 4]);
        // One symbol too many runs past the stream.
        let mut out = [0u8; 5];
        assert!(decode_1(&mut huf, &[0b0001_0000, 0b0000_1101], &mut out).is_err());
    }

    #[test]
    fn pair_entries_hold_both_codes_where_they_fit() {
        // Codes 1, 01, 001, 0000, 0001 for symbols 0, 1, 2, 4, 5 (table 25).
        let mut huf = Huffman::new();
        build_table(&[4, 3, 2, 0, 1], &mut huf.table).unwrap();
        let doubles = build_pairs(&huf.table, &mut huf.pair);
        assert!(doubles >= PAIRS_PAY, "short codes pair often");
        assert_eq!(pair_share(&build_table(&[4, 3, 2, 0, 1], &mut huf.table).unwrap()), doubles);
        for idx in 0..TABLE {
            let ([first, second, l2_total, count], one) = (huf.pair[idx].map(u32::from), u32::from(huf.table[idx]));
            let l1 = one & 0xFF;
            assert_eq!(first, one >> 8, "first symbol at {idx:#b}");
            let next = u32::from(huf.table[(idx << l1) & (TABLE - 1)]);
            if l1 + (next & 0xFF) <= PEEK {
                assert_eq!((count, second, l2_total), (2, next >> 8, l1 + (next & 0xFF)));
            } else {
                assert_eq!((count, l2_total), (1, l1));
            }
        }
        // "1" then "01" at the top of the pattern: symbols 0 and 1, 3 bits.
        assert_eq!(huf.pair[0b101 << (PEEK - 3)], [0, 1, 3, 2]);
    }

    #[test]
    fn the_pair_share_counts_what_the_table_holds() {
        // Every complete tree of a few dozen random weight sets.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut tried = 0;
        for _ in 0..5000 {
            let n = 2 + (state % 60) as usize;
            let weights: Vec<u8> = (0..n)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state % 9) as u8
                })
                .collect();
            let mut table = Box::new([0u16; TABLE]);
            let Ok(lens) = build_table(&weights, &mut table) else { continue };
            let mut pair = Box::new([[0u8; 4]; TABLE]);
            assert_eq!(pair_share(&lens), build_pairs(&table, &mut pair), "weights {weights:?}");
            tried += 1;
        }
        assert!(tried > 100, "only {tried} weight sets made a tree");
    }

    #[test]
    fn incomplete_trees_are_refused() {
        let mut table = Box::new([0u16; TABLE]);
        // Total 1 + 2 = 3; the rest to 4 is 1, a power of two: fine.
        assert!(build_table(&[1, 2], &mut table).is_ok());
        // Total 1 + 4 = 5; the rest to 8 is 3: not a tree.
        assert!(build_table(&[1, 3], &mut table).is_err());
        assert!(build_table(&[0, 0], &mut table).is_err());
        assert!(build_table(&[12], &mut table).is_err());
    }

    #[test]
    fn direct_weights() {
        // Header 127 + 3 symbols, weights 2, 1, 1 in two bytes; the last
        // symbol's weight completes 2 + 1 + 1 = 4 to 8 with weight 3.
        let mut h = Huffman::new();
        assert_eq!(h.read_tree(&[130, 0x21, 0x10]).unwrap(), 3);
        let len_of = |s: u16| h.table.iter().find(|&&e| e >> 8 == s).map(|e| e & 0xFF);
        assert_eq!((len_of(0), len_of(1), len_of(2), len_of(3)), (Some(2), Some(3), Some(3), Some(1)));
    }
}
