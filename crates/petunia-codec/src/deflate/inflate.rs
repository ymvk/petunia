// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! DEFLATE decoding (RFC 1951) of a whole stream into a buffer of known size.
//!
//! A tile arrives whole and its decoded size is known, so the decoder takes
//! all of its input and output at once and keeps no state between calls. It
//! needs no window of its own either, since a match copies from the output
//! already written.
//!
//! Huffman codes decode through tables indexed by the next input bits. A
//! primary table resolves every code up to its index width in one lookup, and
//! a longer code's entry points to a subtable for the remaining bits. An entry
//! packs what the loop needs to act on the symbol, which is the bits to consume
//! and, for a length or distance, its base and where its extra bits start. A
//! match then costs two lookups, with no branching on the symbol's value. Where
//! two literal codes fit in the primary index together, one entry holds both,
//! which halves the lookups for the short codes of 8-bit image data. Pairing
//! takes a pass over the primary part, so a block pays for it only once it has
//! written [`PAIR_AFTER`] bytes, and only when its code lengths say pairs will
//! be common.
//!
//! The main loop runs while at least `FAST_INPUT` bytes of input and
//! `FAST_ROOM` bytes of output remain. It refills the bit buffer with one
//! eight-byte load, decodes up to three literal entries per refill, and copies
//! a match 16 bytes at a time, letting the last copy run past the match. Near
//! either end a careful loop checks every read and write instead. The loop's
//! values fill the 16 registers of x86-64, so its input is a slice that
//! shrinks, holding its position and end in two registers, and the main loop
//! has a copy built for BMI2, whose shifts by a register need no particular
//! one.

/// Why a stream did not decode.
#[derive(Debug, PartialEq)]
pub enum Fail {
    /// The stream holds more bytes than the output has room for.
    Full,
    /// The stream is malformed or stops before its end.
    Malformed(&'static str),
}

type Result<T> = std::result::Result<T, Fail>;

/// Index width of the literal/length table's primary part.
const LIT_BITS: u32 = 12;
/// Index width of the distance table's primary part.
const DIST_BITS: u32 = 8;
/// Index width of the code-length code table. Those codes are at most 7 bits,
/// so the table needs no subtables.
const PRE_BITS: u32 = 7;
/// The longest Huffman code DEFLATE allows.
const MAX_LEN: usize = 15;

/// The entries a table needs, its primary part plus the subtables of the
/// code that asks for the most. Only a code longer than the primary index
/// takes a subtable. The shorter codes come first and each fills whole
/// primary entries, so the long ones start on a fresh entry and their table
/// depends only on how many there are of each length. Over every such count,
/// complete codes and incomplete ones, the most is 4,392 entries for the at
/// most 286 literal/length codes of a block and 532 for its at most 30
/// distance codes (`the_table_sizes_are_the_most_any_code_needs`).
const LIT_SIZE: usize = 4392;
const DIST_SIZE: usize = 532;
const PRE_SIZE: usize = 1 << PRE_BITS;

// A table entry is a `u32`. Bits 0 to 7 are the bits to consume, the code
// plus its extra bits (for a subtable pointer, the primary index width). The
// main loop shifts its buffer by a whole entry, which reads the low six bits,
// and subtracts a whole entry from its bit count, whose low byte stays exact
// while the entry's other fields borrow into the bits above it. Bits 8 to 11
// are the code's own length, where its extra bits start; a literal entry holds
// its number of literals there instead, and a subtable pointer the subtable's
// index width. Bits 12 to 15 are the flags below, all clear for a length or
// distance. Bits 16 to 31 are the literal byte (two literal bytes, the first
// low, for an entry of two), the length or distance base, the code-length
// symbol, or the subtable's first index.
const LITERAL: u32 = 1 << 12;
const SUBTABLE: u32 = 1 << 13;
const END: u32 = 1 << 14;
const INVALID: u32 = 1 << 15;
/// Any entry the loop cannot act on as a length or distance.
const SPECIAL: u32 = SUBTABLE | END | INVALID;

const fn entry(value: u32, flags: u32, code_len: u32, extra: u32) -> u32 {
    let field = if flags & LITERAL != 0 { 1 } else { code_len };
    value << 16 | flags | field << 8 | (code_len + extra)
}

/// The bits entry `e` consumes.
#[inline(always)]
const fn bit_count(e: u32) -> u32 {
    e & 0xFF
}

/// The literals literal entry `e` holds, one or two. The mask tells the
/// compiler it is at most three.
#[inline(always)]
const fn literals(e: u32) -> usize {
    ((e >> 8) & 3) as usize
}

/// The width of the subtable that pointer `e` points to.
#[inline(always)]
const fn sub_width(e: u32) -> u32 {
    (e >> 8) & 15
}

/// The base and extra-bit count of the length symbols 257 to 285.
const LEN_BASE: [u16; 29] =
    [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
/// The base and extra-bit count of the distance symbols 0 to 29.
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
    8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
/// The order the code-length code's lengths are sent in.
const PRE_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/// Literal/length symbol `sym` as `(value, flags, extra bits)`.
fn lit_payload(sym: usize) -> (u32, u32, u32) {
    match sym {
        0..=255 => (sym as u32, LITERAL, 0),
        256 => (0, END, 0),
        257..=285 => (u32::from(LEN_BASE[sym - 257]), 0, u32::from(LEN_EXTRA[sym - 257])),
        _ => (0, INVALID, 0),
    }
}

/// Distance symbol `sym` as `(value, flags, extra bits)`.
fn dist_payload(sym: usize) -> (u32, u32, u32) {
    match sym {
        0..=29 => (u32::from(DIST_BASE[sym]), 0, u32::from(DIST_EXTRA[sym])),
        _ => (0, INVALID, 0),
    }
}

/// Output room the main loop keeps for a pass. A pass may write two literal
/// entries, four bytes, before a match of up to 258 bytes, whose copy writes
/// less than one more 16-byte step past it.
const FAST_ROOM: usize = 4 + 258 + 16;
/// Input the main loop keeps for a pass, for its two refills. The second
/// loads a word at most seven bytes past the first.
const FAST_INPUT: usize = 16;

/// The decode tables of one block, pooled per thread so `inflate` neither
/// allocates nor zeroes 36 KiB on every call.
struct Tables {
    lit: [u32; LIT_SIZE],
    dist: [u32; DIST_SIZE],
    pre: [u32; PRE_SIZE],
    /// Scratch copy of the literal primary table used by `pair_literals`.
    pair_tmp: [u32; 1 << LIT_BITS],
}

impl Tables {
    fn boxed() -> Box<Self> {
        Box::new(Self { lit: [0; LIT_SIZE], dist: [0; DIST_SIZE], pre: [0; PRE_SIZE], pair_tmp: [0; 1 << LIT_BITS] })
    }
}

thread_local! {
    static TABLES: std::cell::RefCell<Option<Box<Tables>>> = const { std::cell::RefCell::new(None) };
}

/// Borrow the thread's table scratch for one `inflate` call, creating it on
/// first use on that thread.
fn with_tables<R>(f: impl FnOnce(&mut Tables) -> R) -> R {
    let mut t = TABLES.with(|cell| cell.borrow_mut().take()).unwrap_or_else(Tables::boxed);
    let out = f(&mut t);
    TABLES.with(|cell| *cell.borrow_mut() = Some(t));
    out
}

/// Fill `table` for the code whose lengths per symbol are `lens` (0 for an
/// unused symbol), with a primary part `bits` wide. `payload(sym)` is the
/// symbol's `(value, flags, extra bits)`.
///
/// Codes are assigned canonically, shortest first and in symbol order within
/// a length. DEFLATE packs a code from its first bit down into the low bits of
/// the stream, so a table index is the code bit-reversed, and the walk below
/// counts in reversed order. An incomplete code leaves entries no stream may
/// reach, and they decode as an error.
///
/// A code of `len` bits fills every index whose low `len` bits are its
/// reversed code. So the primary part is built by doubling. The codes of each
/// length go into the first `2^len` entries, each once, and before the codes
/// of the next length the filled part is copied above itself. Every write is
/// one entry or one contiguous copy.
fn build(table: &mut [u32], lens: &[u8], bits: u32, payload: impl Fn(usize) -> (u32, u32, u32)) -> Result<()> {
    let mut count = [0u16; MAX_LEN + 1];
    for &len in lens {
        count[usize::from(len)] += 1;
    }
    count[0] = 0;
    let mut room = 1i32;
    for &n in &count[1..] {
        room = (room << 1) - i32::from(n);
        if room < 0 {
            return Err(Fail::Malformed("a Huffman code has more codes than fit"));
        }
    }
    // The symbols ordered by code length, then by value.
    let mut start = [0u16; MAX_LEN + 2];
    for len in 1..=MAX_LEN {
        start[len + 1] = start[len] + count[len];
    }
    let used = usize::from(start[MAX_LEN + 1]);
    let mut sorted = [0u16; 288];
    for (sym, &len) in lens.iter().enumerate() {
        if len != 0 {
            sorted[usize::from(start[usize::from(len)])] = sym as u16;
            start[usize::from(len)] += 1;
        }
    }

    let primary = 1usize << bits;
    let mut filled = 1usize;
    table[0] = INVALID;
    let (mut code, mut next_free) = (0usize, primary);
    let (mut sub_prefix, mut sub_start, mut sub_bits) = (usize::MAX, 0usize, 0usize);
    let mut left = count;
    for &sym in &sorted[..used] {
        let sym = usize::from(sym);
        let len = usize::from(lens[sym]);
        let (value, flags, extra) = payload(sym);
        if len <= bits as usize {
            while filled < 1 << len {
                table.copy_within(..filled, filled);
                filled <<= 1;
            }
            table[code] = entry(value, flags, len as u32, extra);
        } else {
            // The primary part is complete before the first long code writes
            // a subtable pointer into it.
            while filled < primary {
                table.copy_within(..filled, filled);
                filled <<= 1;
            }
            let prefix = code & (primary - 1);
            if prefix != sub_prefix {
                // A subtable as wide as the codes still to come under this
                // prefix need.
                let mut width = len - bits as usize;
                let mut free = 1i32 << width;
                while width + (bits as usize) < MAX_LEN {
                    free -= i32::from(left[width + bits as usize]);
                    if free <= 0 {
                        break;
                    }
                    width += 1;
                    free <<= 1;
                }
                sub_prefix = prefix;
                sub_start = next_free;
                sub_bits = width;
                next_free += 1 << width;
                table
                    .get_mut(sub_start..next_free)
                    .ok_or(Fail::Malformed("a Huffman code needs more table than it may"))?
                    .fill(INVALID);
                table[prefix] = (sub_start as u32) << 16 | SUBTABLE | (width as u32) << 8 | bits;
            }
            let rest = len - bits as usize;
            let e = entry(value, flags, rest as u32, extra);
            let sub = &mut table[sub_start..sub_start + (1 << sub_bits)];
            for slot in sub[code >> bits..].iter_mut().step_by(1 << rest) {
                *slot = e;
            }
        }
        left[len] -= 1;
        // The next code of this length, counted in reversed bit order.
        let mut step = 1usize << (len - 1);
        while code & step != 0 {
            step >>= 1;
        }
        code = if step == 0 { 0 } else { (code & (step - 1)) + step };
    }
    while filled < primary {
        table.copy_within(..filled, filled);
        filled <<= 1;
    }
    Ok(())
}

/// Merge two literals into one entry of the literal/length table's primary
/// part wherever the second code also fits in the index after the first.
///
/// The entry after a code of `n` bits sits at the index shifted down by `n`,
/// which leaves the second code's bits at the bottom. Every entry reads its
/// second from `single`, a copy of the part as built, so the pass runs forward
/// with no entry it reads changed under it, and picks each entry with no
/// branch. Done in place, from the top down, the pass costs more than the copy
/// saves, because each entry's read may be of one the pass has just written,
/// which keeps the loop to one entry at a time.
fn pair_literals(lit: &mut [u32], single: &mut [u32; 1 << LIT_BITS]) {
    const N: usize = 1 << LIT_BITS;
    single.copy_from_slice(&lit[..N]);
    for (i, slot) in lit[..N].iter_mut().enumerate() {
        let e = single[i];
        let next = single[i >> bit_count(e)];
        let both = bit_count(e) + bit_count(next);
        let pair = (e >> 16 | (next >> 16) << 8) << 16 | LITERAL | 2 << 8 | both;
        *slot = if e & next & LITERAL != 0 && both <= LIT_BITS { pair } else { e };
    }
}

/// Output a block writes before its literal table is paired, so that a short
/// block never pays for the pass.
const PAIR_AFTER: usize = 4096;

/// Whether pairing a block's literal codes is likely to pay. It does when two
/// literals in a row fit the primary index together at least one time in ten,
/// taking a code of `n` bits to come with chance `2^-n`.
fn pairs_pay(lit_lens: &[u8]) -> bool {
    let mut count = [0u64; MAX_LEN + 1];
    for &len in lit_lens {
        count[usize::from(len)] += 1;
    }
    // In units of 2^-24.
    let mut chance = 0u64;
    for a in 1..LIT_BITS as usize {
        for b in 1..=LIT_BITS as usize - a {
            chance += (count[a] * count[b]) << (24 - a - b);
        }
    }
    chance * 10 >= 1 << 24
}

/// The tables of the fixed codes, built once.
fn fixed() -> &'static Tables {
    static FIXED: std::sync::OnceLock<Box<Tables>> = std::sync::OnceLock::new();
    FIXED.get_or_init(|| {
        let mut t = Tables::boxed();
        fixed_tables(&mut t).expect("the fixed codes are complete");
        t
    })
}

/// The fixed literal/length and distance codes of a type-1 block.
fn fixed_tables(t: &mut Tables) -> Result<()> {
    let mut lens = [0u8; 288];
    lens[..144].fill(8);
    lens[144..256].fill(9);
    lens[256..280].fill(7);
    lens[280..].fill(8);
    build(&mut t.lit, &lens, LIT_BITS, lit_payload)?;
    pair_literals(&mut t.lit, &mut t.pair_tmp);
    build(&mut t.dist, &[5; 32], DIST_BITS, dist_payload)
}

/// A reader of the stream's bits, least significant first.
struct Bits<'a> {
    src: &'a [u8],
    /// The next input byte not yet in `buf`.
    pos: usize,
    /// Unread bits from the bottom. Bits past the first `left` are the next
    /// input bits or zero.
    buf: u64,
    left: u32,
    /// Zero bytes loaded past the end of the input.
    past: u32,
}

impl Bits<'_> {
    /// Top the buffer up to at least 56 bits with one word load. Needs eight
    /// bytes of input past `pos`.
    #[inline(always)]
    fn refill_word(&mut self) {
        let word: [u8; 8] = self.src[self.pos..self.pos + 8].try_into().expect("eight bytes");
        self.buf |= u64::from_le_bytes(word) << self.left;
        self.pos += ((63 - self.left) >> 3) as usize;
        self.left |= 56;
    }

    /// Top the buffer up to at least 56 bits anywhere in the stream, with zero
    /// bytes past its end.
    ///
    /// # Errors
    ///
    /// When bits already consumed lay past the end of the input.
    #[inline]
    fn refill(&mut self) -> Result<()> {
        if self.pos + 8 <= self.src.len() {
            self.refill_word();
            return Ok(());
        }
        self.check_end()?;
        while self.left < 56 {
            match self.src.get(self.pos) {
                Some(&byte) => {
                    self.buf |= u64::from(byte) << self.left;
                    self.pos += 1;
                }
                None => self.past += 1,
            }
            self.left += 8;
        }
        Ok(())
    }

    /// An error once the consumed bits reach into the zero bytes past the end
    /// of the input.
    fn check_end(&self) -> Result<()> {
        if self.left < 8 * self.past {
            return Err(Fail::Malformed("the stream stops before its end"));
        }
        Ok(())
    }

    #[inline(always)]
    fn consume(&mut self, n: u32) {
        self.buf >>= n;
        self.left -= n;
    }

    /// The next `n` bits, `n` at most 32.
    fn take(&mut self, n: u32) -> Result<u32> {
        if self.left < n {
            self.refill()?;
        }
        let v = (self.buf & ((1u64 << n) - 1)) as u32;
        self.consume(n);
        Ok(v)
    }

    /// Skip to the next byte boundary and return the position of the first
    /// byte not yet consumed, emptying the buffer.
    fn align(&mut self) -> Result<usize> {
        self.consume(self.left % 8);
        self.check_end()?;
        let at = self.pos - (self.left / 8 - self.past) as usize;
        (self.pos, self.buf, self.left, self.past) = (at, 0, 0, 0);
        Ok(at)
    }
}

/// The extra bits of a length or distance entry `e`, from the buffer `saved`
/// as it stood before the entry's bits were consumed.
#[inline(always)]
fn extra(saved: u64, e: u32) -> usize {
    ((saved & ((1u64 << bit_count(e)) - 1)) >> ((e >> 8) & 15)) as usize
}

/// The entry under the buffer's next bits when `e`, its primary entry, points
/// to a subtable, consuming the primary bits.
#[inline(always)]
fn resolve(bits: &mut Bits<'_>, table: &[u32], e: u32) -> u32 {
    bits.consume(bit_count(e));
    let index = (e >> 16) as usize + (bits.buf & ((1u64 << sub_width(e)) - 1)) as usize;
    table[index]
}

/// Copy the `len`-byte match `dist` back to `op`, 16 bytes a step. Writes up
/// to 15 bytes past the match, which the caller leaves room for.
///
/// A match at least 16 bytes back reads each block from before the block it
/// writes, so the two sit on either side of a split and move as a whole. A
/// match 8 to 15 back moves two words a step, each from before itself. A byte
/// repeated (`dist` 1) stores the byte's block. A shorter distance copies a
/// word and moves on by `dist`. The word's first `dist` bytes are the match's,
/// and the next word overwrites the rest.
#[inline(always)]
fn copy_match(out: &mut [u8], op: usize, dist: usize, len: usize) {
    let end = op + len;
    if dist >= 16 {
        let (done, ahead) = out.split_at_mut(op);
        ahead[..16].copy_from_slice(&done[op - dist..][..16]);
        if len > 16 {
            let mut d = op + 16;
            while d < end {
                let (done, ahead) = out.split_at_mut(d);
                ahead[..16].copy_from_slice(&done[d - dist..][..16]);
                d += 16;
            }
        }
    } else if dist >= 8 {
        let mut d = op;
        loop {
            let (done, ahead) = out.split_at_mut(d);
            ahead[..8].copy_from_slice(&done[d - dist..][..8]);
            let (done, ahead) = out.split_at_mut(d + 8);
            ahead[..8].copy_from_slice(&done[d + 8 - dist..][..8]);
            d += 16;
            if d >= end {
                break;
            }
        }
    } else if dist == 1 {
        let block = [out[op - 1]; 16];
        let mut d = op;
        loop {
            out[d..][..16].copy_from_slice(&block);
            d += 16;
            if d >= end {
                break;
            }
        }
    } else if dist == 2 {
        let (a, b) = (out[op - 2], out[op - 1]);
        let block = [a, b, a, b, a, b, a, b, a, b, a, b, a, b, a, b];
        let mut d = op;
        loop {
            out[d..][..16].copy_from_slice(&block);
            d += 16;
            if d >= end {
                break;
            }
        }
    } else if dist == 4 {
        let (a, b, c, e) = (out[op - 4], out[op - 3], out[op - 2], out[op - 1]);
        let block = [a, b, c, e, a, b, c, e, a, b, c, e, a, b, c, e];
        let mut d = op;
        loop {
            out[d..][..16].copy_from_slice(&block);
            d += 16;
            if d >= end {
                break;
            }
        }
    } else {
        let mut d = op;
        loop {
            let word: [u8; 8] = out[d - dist..][..8].try_into().expect("eight bytes");
            out[d..][..8].copy_from_slice(&word);
            d += dist;
            if d >= end {
                break;
            }
        }
    }
}

/// Decode a whole raw DEFLATE stream from the start of `src` into `out`.
/// Returns where in `src` the stream ends, rounded up to a whole byte, and the
/// bytes written.
///
/// # Errors
///
/// [`Fail::Full`] when the stream holds more than `out.len()` bytes, and
/// [`Fail::Malformed`] when it is malformed or stops before its final block
/// ends.
pub fn inflate(src: &[u8], out: &mut [u8]) -> Result<(usize, usize)> {
    with_tables(|t| {
        let mut bits = Bits { src, pos: 0, buf: 0, left: 0, past: 0 };
        let mut op = 0;
        loop {
            let header = bits.take(3)?;
            match header >> 1 {
                0 => op = stored(&mut bits, out, op)?,
                1 => op = huffman(&mut bits, fixed(), out, op, usize::MAX, true)?.0,
                2 => {
                    let pair = dynamic_tables(&mut bits, t)?;
                    let limit = if pair { op + PAIR_AFTER } else { usize::MAX };
                    let (end, ended) = huffman(&mut bits, t, out, op, limit, false)?;
                    op = end;
                    if !ended {
                        pair_literals(&mut t.lit, &mut t.pair_tmp);
                        op = huffman(&mut bits, t, out, op, usize::MAX, true)?.0;
                    }
                }
                _ => return Err(Fail::Malformed("a block has the reserved type 3")),
            }
            if header & 1 != 0 {
                break;
            }
        }
        Ok((bits.align()?, op))
    })
}

/// Copy a stored block's bytes to `out` at `op`, returning the new end.
fn stored(bits: &mut Bits<'_>, out: &mut [u8], op: usize) -> Result<usize> {
    let at = bits.align()?;
    let header = bits.src.get(at..at + 4).ok_or(Fail::Malformed("the stream stops before its end"))?;
    let len = u16::from_le_bytes([header[0], header[1]]);
    if len != !u16::from_le_bytes([header[2], header[3]]) {
        return Err(Fail::Malformed("a stored block's length fails its check"));
    }
    let len = usize::from(len);
    let data = bits.src.get(at + 4..at + 4 + len).ok_or(Fail::Malformed("the stream stops before its end"))?;
    out.get_mut(op..op + len).ok_or(Fail::Full)?.copy_from_slice(data);
    bits.pos = at + 4 + len;
    Ok(op + len)
}

/// Read a type-2 block's code definitions and build its tables, unpaired.
/// Returns whether pairing its literals is likely to pay.
fn dynamic_tables(bits: &mut Bits<'_>, t: &mut Tables) -> Result<bool> {
    let n_lit = bits.take(5)? as usize + 257;
    let n_dist = bits.take(5)? as usize + 1;
    let n_pre = bits.take(4)? as usize + 4;
    if n_lit > 286 || n_dist > 30 {
        return Err(Fail::Malformed("a block declares too many codes"));
    }
    let mut pre_lens = [0u8; 19];
    for &sym in &PRE_ORDER[..n_pre] {
        pre_lens[sym] = bits.take(3)? as u8;
    }
    build(&mut t.pre, &pre_lens, PRE_BITS, |sym| (sym as u32, 0, 0))?;

    let n = n_lit + n_dist;
    let mut lens = [0u8; 286 + 30];
    let mut i = 0;
    while i < n {
        if bits.left < PRE_BITS {
            bits.refill()?;
        }
        let e = t.pre[(bits.buf & ((1 << PRE_BITS) - 1)) as usize];
        if e & INVALID != 0 {
            return Err(Fail::Malformed("a code length uses an unassigned code"));
        }
        bits.consume(bit_count(e));
        let sym = e >> 16;
        let (len, repeat) = match sym {
            0..=15 => (sym as u8, 1),
            16 => {
                let prev = *lens[..i].last().ok_or(Fail::Malformed("a code length repeats with none before it"))?;
                (prev, 3 + bits.take(2)? as usize)
            }
            17 => (0, 3 + bits.take(3)? as usize),
            _ => (0, 11 + bits.take(7)? as usize),
        };
        lens[..n].get_mut(i..i + repeat).ok_or(Fail::Malformed("code lengths run past the declared codes"))?.fill(len);
        i += repeat;
    }
    if lens[256] == 0 {
        return Err(Fail::Malformed("a block has no end-of-block code"));
    }
    build(&mut t.lit, &lens[..n_lit], LIT_BITS, lit_payload)?;
    build(&mut t.dist, &lens[n_lit..n], DIST_BITS, dist_payload)?;
    Ok(pairs_pay(&lens[..256]))
}

/// The main loop of [`huffman`], while the input and output have room for a
/// whole pass. Returns the new end and whether the block ended.
///
/// The bit buffer lives in locals here and goes back into `bits` on the way
/// out, so the loop never stores it.
///
/// A pass starts on a refilled buffer, at least 56 bits, with the next entry
/// already looked up. It consumes that entry and, while they are literals, up
/// to two more, each consumed before the test of whether it is one. An entry
/// that is not goes on to the length below, already consumed, with `saved` the
/// buffer before its bits. Three literal entries and the lookup of a fourth
/// read 48 bits; two literals and a length through a subtable consume 44, and
/// such a run refills before going on. A length straight after a refill
/// consumes at most 20 bits, its distance 28, and the next lookup reads 12.
///
/// The distance entry is looked up from the bits after the length's first
/// entry, before that refill. Two literal entries and a length's first entry
/// with its extra bits consume at most 41 bits, which leaves the 8 the lookup
/// reads. A length through a subtable looks its distance up again after it.
#[inline(always)]
fn fast<const PAIRED: bool>(bits: &mut Bits<'_>, t: &Tables, out: &mut [u8], mut op: usize, limit: usize) -> Result<(usize, bool)> {
    const LIT_MASK: u64 = (1 << LIT_BITS) - 1;
    const DIST_MASK: u64 = (1 << DIST_BITS) - 1;
    let src = bits.src;
    // Only the low byte of `left` counts the buffer's bits. An entry comes
    // off it whole, so the bits above take its other fields' borrows, and
    // nothing reads them.
    let (mut buf, mut left) = (bits.buf, bits.left);
    // The input not yet in the buffer. A slice holds its start and length in
    // two registers, which the loop needs every one of.
    let mut rest = &src[bits.pos..];
    macro_rules! refill {
        () => {{
            let word: [u8; 8] = rest[..8].try_into().expect("eight bytes");
            buf |= u64::from_le_bytes(word).wrapping_shl(left);
            rest = &rest[7 - ((left >> 3) & 7) as usize..];
            left |= 56;
        }};
    }
    // Consume the bits of entry `e`. The shift reads the low six bits of the
    // entry, and the subtraction takes the whole entry.
    macro_rules! consume {
        ($e:expr) => {{
            let e = $e;
            buf = buf.wrapping_shr(e);
            left = left.wrapping_sub(e);
        }};
    }
    // Write the literals of entry `e` at `at` in the run's window `w`. Where
    // the table is paired an entry holds one or two: both bytes are stored,
    // and the second is overwritten next when the entry holds one, so three
    // entries end at most 3 + 3 + 2 bytes in. Elsewhere an entry holds one
    // literal, and one byte is stored.
    macro_rules! literal {
        ($w:expr, $at:expr, $e:expr) => {{
            let e = $e;
            if PAIRED {
                $w[$at..$at + 2].copy_from_slice(&((e >> 16) as u16).to_le_bytes());
                $at += literals(e);
            } else {
                $w[$at] = (e >> 16) as u8;
                $at += 1;
            }
        }};
    }
    if src.len() < FAST_INPUT || out.len() < FAST_ROOM {
        return Ok((op, false));
    }
    // The last output position a pass may start from.
    let out_end = (out.len() - FAST_ROOM).min(limit);
    let room = |rest: &[u8], op: usize| rest.len() >= FAST_INPUT && op <= out_end;
    let mut ended = false;
    if !room(rest, op) {
        return Ok((op, false));
    }
    refill!();
    // The entry under the buffer's next bits, looked up as soon as the bits
    // before it are consumed. After a word refill all 64 bits of the buffer
    // are input, so the 12 a lookup reads are, too.
    let mut e = t.lit[(buf & LIT_MASK) as usize];
    loop {
        let mut saved = buf;
        consume!(e);
        // The distance entry under the bits after `e`, should `e` be a whole
        // length. Looked up before a refill, which adds bits only above the
        // ones the lookup reads, so the lookup waits on no refill.
        let mut d;
        if e & LITERAL != 0 {
            let w: &mut [u8; 8] = (&mut out[op..op + 8]).try_into().expect("eight bytes");
            let mut at = 0;
            literal!(w, at, e);
            e = t.lit[(buf & LIT_MASK) as usize];
            saved = buf;
            consume!(e);
            if e & LITERAL != 0 {
                literal!(w, at, e);
                e = t.lit[(buf & LIT_MASK) as usize];
                saved = buf;
                consume!(e);
                if e & LITERAL != 0 {
                    literal!(w, at, e);
                    op += at;
                    e = t.lit[(buf & LIT_MASK) as usize];
                    if !room(rest, op) {
                        break;
                    }
                    refill!();
                    continue;
                }
            }
            op += at;
            d = t.dist[(buf & DIST_MASK) as usize];
            refill!();
        } else {
            d = t.dist[(buf & DIST_MASK) as usize];
        }
        if e & SPECIAL != 0 {
            if e & SUBTABLE != 0 {
                e = t.lit[(e >> 16) as usize + (buf & ((1u64 << sub_width(e)) - 1)) as usize];
                saved = buf;
                consume!(e);
                if e & LITERAL != 0 {
                    out[op] = (e >> 16) as u8;
                    op += 1;
                    e = t.lit[(buf & LIT_MASK) as usize];
                    if !room(rest, op) {
                        break;
                    }
                    refill!();
                    continue;
                }
                // The length took more bits than its first entry.
                d = t.dist[(buf & DIST_MASK) as usize];
            }
            if e & END != 0 {
                ended = true;
                break;
            }
            if e & INVALID != 0 {
                return Err(Fail::Malformed("a literal/length uses an unassigned code"));
            }
        }
        let len = (e >> 16) as usize + extra(saved, e);
        saved = buf;
        consume!(d);
        if d & SPECIAL != 0 {
            if d & SUBTABLE != 0 {
                d = t.dist[(d >> 16) as usize + (buf & ((1u64 << sub_width(d)) - 1)) as usize];
                saved = buf;
                consume!(d);
            }
            if d & INVALID != 0 {
                return Err(Fail::Malformed("a distance uses an unassigned code"));
            }
        }
        let dist = (d >> 16) as usize + extra(saved, d);
        if dist > op {
            return Err(Fail::Malformed("a match reaches back before the start of the output"));
        }
        e = t.lit[(buf & LIT_MASK) as usize];
        copy_match(out, op, dist, len);
        op += len;
        if !room(rest, op) {
            break;
        }
        refill!();
    }
    (bits.pos, bits.buf, bits.left) = (src.len() - rest.len(), buf, left & 0xFF);
    Ok((op, ended))
}

/// Decode one Huffman-coded block into `out` from `op`. Returns the new end
/// and whether the block ended, which it has unless the main loop stopped
/// past `limit` with room to go on.
///
/// `paired` says whether `t`'s literal entries may hold two literals. Pass
/// `false` only for a table not yet paired, for which the main loop writes
/// one byte a literal entry and would drop the second literal of a pair.
///
/// On x86-64 a copy built for BMI2 runs where the processor has it. Its
/// shifts by a register take one instruction and leave the flags alone.
#[multiversion::multiversion(targets("x86_64+bmi1+bmi2"))]
fn huffman<'a>(bits: &mut Bits<'a>, t: &Tables, out: &mut [u8], op: usize, limit: usize, paired: bool) -> Result<(usize, bool)> {
    const LIT_MASK: u64 = (1 << LIT_BITS) - 1;
    const DIST_MASK: u64 = (1 << DIST_BITS) - 1;
    let (mut op, ended) = if paired { fast::<true>(bits, t, out, op, limit)? } else { fast::<false>(bits, t, out, op, limit)? };
    if ended {
        return Ok((op, true));
    }
    if op > limit {
        return Ok((op, false));
    }
    // Near the end of the input or the output: one symbol per refill, every
    // read and write checked.
    loop {
        bits.refill()?;
        let mut e = t.lit[(bits.buf & LIT_MASK) as usize];
        if e & SUBTABLE != 0 {
            e = resolve(bits, &t.lit, e);
        }
        if e & LITERAL != 0 {
            bits.consume(bit_count(e));
            let n = literals(e);
            out.get_mut(op..op + n).ok_or(Fail::Full)?.copy_from_slice(&[(e >> 16) as u8, (e >> 24) as u8][..n]);
            op += n;
            continue;
        }
        if e & END != 0 {
            bits.consume(bit_count(e));
            return Ok((op, true));
        }
        if e & INVALID != 0 {
            return Err(Fail::Malformed("a literal/length uses an unassigned code"));
        }
        let saved = bits.buf;
        bits.consume(bit_count(e));
        let len = (e >> 16) as usize + extra(saved, e);
        let mut d = t.dist[(bits.buf & DIST_MASK) as usize];
        if d & SUBTABLE != 0 {
            d = resolve(bits, &t.dist, d);
        }
        if d & INVALID != 0 {
            return Err(Fail::Malformed("a distance uses an unassigned code"));
        }
        let saved = bits.buf;
        bits.consume(bit_count(d));
        let dist = (d >> 16) as usize + extra(saved, d);
        if dist > op {
            return Err(Fail::Malformed("a match reaches back before the start of the output"));
        }
        if out.len() - op < len {
            return Err(Fail::Full);
        }
        if dist == 1 {
            let b = out[op - 1];
            out[op..op + len].fill(b);
        } else if dist >= len {
            let (done, ahead) = out.split_at_mut(op);
            ahead[..len].copy_from_slice(&done[op - dist..op - dist + len]);
        } else {
            let mut copied = dist;
            let (done, ahead) = out.split_at_mut(op);
            ahead[..copied].copy_from_slice(&done[op - dist..op]);
            while copied < len {
                let step = copied.min(len - copied);
                out.copy_within(op..op + step, op + copied);
                copied += step;
            }
        }
        op += len;
    }
}

/// The Adler-32 checksum of `data` (RFC 1950), through the platform kernel
/// where there is one.
pub fn adler32(data: &[u8]) -> u32 {
    petunia_kernels::adler32::adler32(1, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table's primary part plus room for one subtable per symbol, more
    /// than any code needs, for building into before measuring.
    const fn table_size(bits: u32, symbols: usize) -> usize {
        (1 << bits) + symbols * (1 << (MAX_LEN - bits as usize))
    }

    /// Build the code `lens` over a primary part `bits` wide into a roomy
    /// table and return the entries it used, or `None` when it fails.
    fn entries_used(lens: &[u8], bits: u32) -> Option<usize> {
        const UNTOUCHED: u32 = 0x7777_7777;
        let mut table = vec![UNTOUCHED; table_size(bits, lens.len()).max(1 << bits)];
        let payload = |sym: usize| match lens.len() {
            288 | 286 => lit_payload(sym),
            32 | 30 => dist_payload(sym),
            _ => (sym as u32, 0, 0),
        };
        build(&mut table, lens, bits, payload).ok()?;
        Some(table.iter().rposition(|&e| e != UNTOUCHED).map_or(0, |i| i + 1))
    }

    /// The lengths of a code with `long` codes of each length past a short
    /// part, the short part one code each of lengths 1 up to `short`, the
    /// rest unused, `symbols` in all.
    fn code_with(symbols: usize, short: u8, long: &[(u8, usize)]) -> Vec<u8> {
        let mut lens: Vec<u8> = (1..=short).collect();
        for &(len, n) in long {
            lens.extend(std::iter::repeat_n(len, n));
        }
        assert!(lens.len() <= symbols);
        lens.resize(symbols, 0);
        lens
    }

    /// Every count of each long code length, complete or not, for both
    /// tables. The most entries any of them takes is the table's size. Slow,
    /// so run by hand when the index widths change.
    #[test]
    #[ignore]
    fn the_table_sizes_are_the_most_any_code_needs() {
        let mut most = 0;
        for n13 in 0..=286usize {
            for n14 in 0..=286 - n13 {
                for n15 in 0..=286 - n13 - n14 {
                    let lens = code_with(286, 0, &[(13, n13), (14, n14), (15, n15)]);
                    most = most.max(entries_used(&lens, LIT_BITS).unwrap_or(0));
                }
            }
        }
        assert_eq!(most, LIT_SIZE);
        fn walk(len: u8, room: usize, long: &mut Vec<(u8, usize)>, most: &mut usize) {
            if len > MAX_LEN as u8 {
                *most = (*most).max(entries_used(&code_with(30, 0, long), DIST_BITS).unwrap_or(0));
                return;
            }
            for n in 0..=room {
                long.push((len, n));
                walk(len + 1, room - n, long, most);
                long.pop();
            }
        }
        let mut most = 0;
        walk(DIST_BITS as u8 + 1, 30, &mut Vec::new(), &mut most);
        assert_eq!(most, DIST_SIZE);
    }

    #[test]
    fn the_tables_hold_the_codes_that_need_the_most() {
        // The codes that need the most, both incomplete: nothing but long
        // codes, as many as a block may send.
        let lit = code_with(286, 0, &[(14, 3), (15, 283)]);
        assert_eq!(entries_used(&lit, LIT_BITS), Some(LIT_SIZE));
        let dist = code_with(30, 0, &[(10, 7), (11, 1), (12, 17), (13, 1), (14, 1), (15, 3)]);
        assert_eq!(entries_used(&dist, DIST_BITS), Some(DIST_SIZE));
        // Two complete codes that need the most a complete code can: their
        // long codes, under a short part that takes the rest of the space.
        let lit = code_with(288, 6, &[(13, 3), (14, 221), (15, 58)]);
        assert_eq!(entries_used(&lit, LIT_BITS), Some(4382));
        let dist = code_with(32, 5, &[(9, 11), (10, 9), (11, 1), (12, 1), (14, 3), (15, 2)]);
        assert_eq!(entries_used(&dist, DIST_BITS), Some(402));
        // Random codes, complete and not, long codes many and few.
        let mut state = 0x6a09_e667_f3bc_c909u64;
        let mut next = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let (mut most_lit, mut most_dist) = (0, 0);
        for round in 0..40_000 {
            let (n_sym, bits) = if round % 2 == 0 { (288, LIT_BITS) } else { (32, DIST_BITS) };
            let mut lens = vec![0u8; n_sym];
            // A random tree, cut short at random so the code is incomplete
            // about half the time.
            let mut depth = vec![0u8];
            let mut leaves = 0;
            let deep = 1 + next(6);
            while let Some(d) = depth.pop() {
                if leaves + depth.len() + 1 >= n_sym || d >= 15 || (d > 0 && next(deep + u64::from(d) / 4) == 0) {
                    lens[leaves] = d.max(1);
                    leaves += 1;
                } else {
                    depth.push(d + 1);
                    depth.push(d + 1);
                }
            }
            if round % 4 < 2 {
                let cut = next(leaves as u64 / 2 + 1) as usize;
                for l in lens.iter_mut().take(cut) {
                    *l = 0;
                }
            }
            for i in (1..n_sym).rev() {
                lens.swap(i, next(i as u64 + 1) as usize);
            }
            if let Some(used) = entries_used(&lens, bits) {
                if bits == LIT_BITS {
                    most_lit = most_lit.max(used);
                } else {
                    most_dist = most_dist.max(used);
                }
            }
        }
        assert!(most_lit <= LIT_SIZE && most_dist <= DIST_SIZE, "{most_lit} {most_dist}");
        assert!(most_lit > 1 << LIT_BITS && most_dist > 1 << DIST_BITS, "{most_lit} {most_dist}");
    }

    /// The builder before doubling, every code filling its entries with strided
    /// writes. It is the oracle [`build`] is checked against.
    ///
    /// Fill `table` for the code whose lengths per symbol are `lens` (0 for an
    /// unused symbol), with a primary part `bits` wide. `payload(sym)` is the
    /// symbol's `(value, flags, extra bits)`.
    ///
    /// Codes are assigned canonically, shortest first and in symbol order within
    /// a length. DEFLATE packs a code from its first bit down into the low bits of
    /// the stream, so a table index is the code bit-reversed, and the walk below
    /// counts in reversed order. An incomplete code leaves entries no stream may
    /// reach, and they decode as an error.
    fn build_strided(table: &mut [u32], lens: &[u8], bits: u32, payload: impl Fn(usize) -> (u32, u32, u32)) -> Result<()> {
        let mut count = [0u16; MAX_LEN + 1];
        for &len in lens {
            count[usize::from(len)] += 1;
        }
        count[0] = 0;
        let mut room = 1i32;
        for &n in &count[1..] {
            room = (room << 1) - i32::from(n);
            if room < 0 {
                return Err(Fail::Malformed("a Huffman code has more codes than fit"));
            }
        }
        // The symbols ordered by code length, then by value.
        let mut start = [0u16; MAX_LEN + 2];
        for len in 1..=MAX_LEN {
            start[len + 1] = start[len] + count[len];
        }
        let used = usize::from(start[MAX_LEN + 1]);
        let mut sorted = [0u16; 288];
        for (sym, &len) in lens.iter().enumerate() {
            if len != 0 {
                sorted[usize::from(start[usize::from(len)])] = sym as u16;
                start[usize::from(len)] += 1;
            }
        }

        let primary = 1usize << bits;
        table[..primary].fill(INVALID);
        let (mut code, mut next_free) = (0usize, primary);
        let (mut sub_prefix, mut sub_start, mut sub_bits) = (usize::MAX, 0usize, 0usize);
        let mut left = count;
        for &sym in &sorted[..used] {
            let sym = usize::from(sym);
            let len = usize::from(lens[sym]);
            let (value, flags, extra) = payload(sym);
            if len <= bits as usize {
                let e = entry(value, flags, len as u32, extra);
                for slot in table[code..primary].iter_mut().step_by(1 << len) {
                    *slot = e;
                }
            } else {
                let prefix = code & (primary - 1);
                if prefix != sub_prefix {
                    // A subtable as wide as the codes still to come under this
                    // prefix need.
                    let mut width = len - bits as usize;
                    let mut free = 1i32 << width;
                    while width + (bits as usize) < MAX_LEN {
                        free -= i32::from(left[width + bits as usize]);
                        if free <= 0 {
                            break;
                        }
                        width += 1;
                        free <<= 1;
                    }
                    sub_prefix = prefix;
                    sub_start = next_free;
                    sub_bits = width;
                    next_free += 1 << width;
                    table
                        .get_mut(sub_start..next_free)
                        .ok_or(Fail::Malformed("a Huffman code needs more table than it may"))?
                        .fill(INVALID);
                    table[prefix] = (sub_start as u32) << 16 | SUBTABLE | (width as u32) << 8 | bits;
                }
                let rest = len - bits as usize;
                let e = entry(value, flags, rest as u32, extra);
                let sub = &mut table[sub_start..sub_start + (1 << sub_bits)];
                for slot in sub[code >> bits..].iter_mut().step_by(1 << rest) {
                    *slot = e;
                }
            }
            left[len] -= 1;
            // The next code of this length, counted in reversed bit order.
            let mut step = 1usize << (len - 1);
            while code & step != 0 {
                step >>= 1;
            }
            code = if step == 0 { 0 } else { (code & (step - 1)) + step };
        }
        Ok(())
    }

    /// The payload of symbol `sym` in an `n_sym`-symbol table.
    fn payload_of(n_sym: usize) -> impl Fn(usize) -> (u32, u32, u32) {
        move |sym| match n_sym {
            288 => lit_payload(sym),
            32 => dist_payload(sym),
            _ => (sym as u32, 0, 0),
        }
    }

    #[test]
    fn doubling_builds_the_strided_tables() {
        // Random length sets, complete and not, short codes and long, for the
        // literal/length, distance and code-length tables.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let mut compared = 0;
        for round in 0..20_000 {
            let (n_sym, bits, max) = match round % 3 {
                0 => (288, LIT_BITS, 15),
                1 => (32, DIST_BITS, 15),
                _ => (19, PRE_BITS, 7),
            };
            let mut lens = vec![0u8; n_sym];
            let used = 1 + next(n_sym as u64) as usize;
            for l in lens.iter_mut().take(used) {
                *l = 1 + next(max) as u8;
            }
            for i in (1..n_sym).rev() {
                lens.swap(i, next(i as u64 + 1) as usize);
            }
            // Mostly near-complete codes, as real streams send: lengths
            // from a random tree rather than independent draws.
            if round % 2 == 0 {
                let mut tree = vec![0u8; n_sym];
                let mut depth = vec![(0usize, 0u8)];
                let mut leaves = 0;
                while let Some((_, d)) = depth.pop() {
                    if leaves + depth.len() + 1 >= n_sym || d as u64 >= max || (d > 0 && next(3) == 0) {
                        tree[leaves] = d.max(1);
                        leaves += 1;
                    } else {
                        depth.push((0, d + 1));
                        depth.push((0, d + 1));
                    }
                }
                lens = tree;
            }
            let size = table_size(bits, n_sym).max(1 << bits);
            let (mut a, mut b) = (vec![7u32; size], vec![7u32; size]);
            let ra = build(&mut a, &lens, bits, payload_of(n_sym));
            let rb = build_strided(&mut b, &lens, bits, payload_of(n_sym));
            assert_eq!(ra.is_ok(), rb.is_ok(), "round {round}: lengths {lens:?}");
            if ra.is_ok() {
                assert_eq!(a, b, "round {round}: lengths {lens:?}");
                compared += 1;
            }
        }
        assert!(compared > 9_000, "only {compared} length sets built a table");
    }

    /// The pairing walk with a branch for every entry that is not a literal
    /// and every pair that does not fit, which the branch-free walk of
    /// [`pair_literals`] is checked against.
    fn pair_literals_in_place(lit: &mut [u32]) {
        for i in (0..1usize << LIT_BITS).rev() {
            let e = lit[i];
            if e & LITERAL == 0 {
                continue;
            }
            let first = bit_count(e);
            let next = lit[i >> first];
            let both = first + bit_count(next);
            if next & LITERAL != 0 && literals(next) == 1 && both <= LIT_BITS {
                lit[i] = (e >> 16 | (next >> 16) << 8) << 16 | LITERAL | 2 << 8 | both;
            }
        }
    }

    #[test]
    fn pairing_matches_the_walk_down() {
        // Literal/length codes from random trees, shallow and deep, so that
        // some tables pair most of their entries and some none.
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let (mut tables, mut paired) = (0, 0);
        for round in 0..2_000 {
            let mut lens = vec![0u8; 288];
            let mut depth = vec![0u8];
            let mut leaves = 0;
            let stop = 1 + next(4);
            while let Some(d) = depth.pop() {
                if leaves + depth.len() + 1 >= 286 || d >= 15 || (d > 0 && next(stop) == 0) {
                    lens[leaves] = d.max(1);
                    leaves += 1;
                } else {
                    depth.push(d + 1);
                    depth.push(d + 1);
                }
            }
            for i in (1..286).rev() {
                lens.swap(i, next(i as u64 + 1) as usize);
            }
            lens[256] = lens[256].max(1);
            let mut a = vec![0u32; LIT_SIZE];
            if build(&mut a, &lens, LIT_BITS, lit_payload).is_err() {
                continue;
            }
            let mut b = a.clone();
            pair_literals(&mut a, &mut [0; 1 << LIT_BITS]);
            pair_literals_in_place(&mut b);
            assert_eq!(a, b, "round {round}: lengths {lens:?}");
            tables += 1;
            paired += a[..1 << LIT_BITS].iter().filter(|&&e| e & LITERAL != 0 && literals(e) == 2).count();
        }
        assert!(tables > 500 && paired > 100_000, "{tables} tables, {paired} pairs");
    }

    #[test]
    fn pairs_pay_for_short_literal_codes() {
        // Literals of eight bits: no two fit the primary index together.
        assert!(!pairs_pay(&[8; 256]));
        // Literal k of k + 1 bits, the rest long: the short ones pair often.
        let mut lens = [15u8; 256];
        for (k, len) in lens.iter_mut().enumerate().take(8) {
            *len = k as u8 + 1;
        }
        assert!(pairs_pay(&lens));
    }
}
