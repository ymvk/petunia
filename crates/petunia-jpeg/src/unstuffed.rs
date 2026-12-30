// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Entropy decoding over a copy of the coded data with its stuffed bytes taken
//! out (T.81 F.2.2.5), for lenient sequential scans and the scans of a
//! progressive frame ([`crate::progressive`]).
//!
//! An [`Interval`] copies a restart interval's coded bytes a chunk at a time,
//! a `0xFF 0x00` pair becoming one `0xFF` byte, and stops at the marker that
//! ends the interval or at the end of the data. Zero bytes follow the copy,
//! being the zero bits a decoder reads past a marker. A [`ReadHead`] reads the
//! copy most significant bit first, topping its buffer up with one load at
//! every lookup, so neither a marker nor the buffer's level is ever tested
//! inside a block. The copy is kept a whole MCU ahead of the read head, and
//! [`Interval::ready`] checks that once per MCU.
//!
//! [`block`] decodes a block's AC codes from [`Sequential::spans`], whose
//! entries describe every span alike. A span looks its pattern up, takes the
//! magnitude bits from the buffer, and writes two coefficients, with no
//! branch on what it decoded, a span of one code writing its first to a
//! spare slot past the block's 64 as an end of block or a run of zeros does. A
//! block's last coefficient and its end of block often share one span, and
//! so do two small coefficients. The few blocks that break the rules, a run
//! past the last coefficient, decode again through [`exact_block`], which
//! keeps every detail of the reader in [`crate::bits`].
//!
//! A lenient decode only asks whether bits past the end of the data were
//! read, which a bit position answers. A strict decode also judges what is
//! left in the reader's buffer at a marker, so it keeps that reader.
//!
//! [`Sequential::spans`]: crate::huffman::Sequential::spans

use crate::Error;
use crate::huffman::{CODE_BITS, HuffTable, LAST_MOVE, LOOKAHEAD, RUN16, SPAN_BITS, SPANS, extend};
use crate::markers::UNZIGZAG;

/// Bytes copied at a time, at the least.
const CHUNK: usize = 16 << 10;

/// The most bytes one block can consume, being a DC code and magnitude of
/// 32 bits, then 63 AC ones of 31 bits and an end of block of 16. A block of
/// a progressive scan takes less. A first AC scan has at most 64 codes of 31
/// bits. A refinement has at most 63 codes of 17 bits with their sign bits,
/// a correction bit for each of up to 63 coefficients and an end of band of 30.
pub(crate) const BLOCK_BYTES: usize = (32 + 63 * 31 + 16usize).div_ceil(8);

/// Per zig-zag position just past a coefficient, the natural position of
/// that coefficient, and the same again [`LAST_MOVE`] on for a last
/// coefficient taken with its end of block. Elsewhere past 64 there is no
/// coefficient, the block having ended or run past its last, or a span of
/// one code placing its first (a move of 255 from below 64), and the spare
/// slot 64 takes the write.
pub(crate) const NATURAL: [u8; 512] = {
    let mut t = [64u8; 512];
    let mut k = 1;
    while k <= 64 {
        t[k] = UNZIGZAG[k - 1] as u8;
        t[k + LAST_MOVE as usize] = UNZIGZAG[k - 1] as u8;
        k += 1;
    }
    t
};

/// How an interval's coded data ended.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum End {
    /// At a marker with this code, its last byte just before the index.
    Marker(u8, usize),
    /// With the data, no marker following.
    Data,
}

impl End {
    /// Where the next restart interval starts, when a restart marker ends this
    /// one.
    pub(crate) fn next_interval(self) -> Option<usize> {
        match self {
            End::Marker(m, after) if (0xD0..=0xD7).contains(&m) => Some(after),
            _ => None,
        }
    }
}

/// The bit reader's state, kept as a value so a hot loop holds it in
/// registers. `buf` holds the copy's bits from bit `pos` on, most significant
/// first. A load of the eight bytes from byte `pos / 8`, shifted past the bits
/// of that byte already read, holds at least 57 of them. A call of
/// [`ReadHead::take`] makes the next `buf` from a load at its own first bit,
/// shifted past the at most [`FAST_BITS`] it consumes, which leaves at least 34.
/// So the next lookup waits on the entry alone, not on a load it addresses.
///
/// [`FAST_BITS`]: crate::huffman::FAST_BITS
#[derive(Clone, Copy)]
pub(crate) struct ReadHead {
    buf: u64,
    pos: usize,
}

impl ReadHead {
    /// A read head at bit `pos` of `bytes`, which has to hold the eight bytes
    /// from there on.
    #[inline(always)]
    pub(crate) fn at(bytes: &[u8], pos: usize) -> ReadHead {
        assert!((pos >> 3) + 8 <= bytes.len(), "a read head past the copy");
        let mut c = ReadHead { buf: 0, pos };
        c.load(bytes);
        c
    }

    /// Load `buf` for the read head's position.
    #[inline(always)]
    fn load(&mut self, bytes: &[u8]) {
        self.buf = self.fresh(bytes);
    }

    /// The bit of the copy it is at.
    #[inline(always)]
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// The copy's bits from the read head's position on, at least 57 of them.
    #[inline(always)]
    #[allow(unsafe_code)]
    fn fresh(&self, bytes: &[u8]) -> u64 {
        let at = self.pos >> 3;
        assert!(cfg!(not(debug_assertions)) || at + 8 <= bytes.len(), "a load past the copy");
        // SAFETY: the read head starts at 0 in a copy of at least 8 bytes, and
        // [`Interval::ready`] leaves room in `bytes` for every load of the
        // MCU that follows (see [`Interval::copy`]). [`exact_block`] decodes
        // again bits its block already read.
        let x = u64::from_be_bytes(unsafe { bytes.as_ptr().add(at).cast::<[u8; 8]>().read_unaligned() });
        x << (self.pos & 7)
    }

    /// The index in a [`Sequential::codes`] table of the code at the read head.
    ///
    /// [`Sequential::codes`]: crate::huffman::Sequential::codes
    #[inline(always)]
    fn index(&self) -> usize {
        (self.buf >> (64 - CODE_BITS)) as usize
    }

    /// The index in a [`Sequential::spans`] table of the span at the read head.
    ///
    /// [`Sequential::spans`]: crate::huffman::Sequential::spans
    #[inline(always)]
    fn span_index(&self) -> usize {
        (self.buf >> (64 - SPAN_BITS)) as usize
    }

    /// Consume the code and magnitude bits DC entry `e` describes, at most
    /// [`FAST_BITS`] after a lookup and 32 after a load. Returns the difference's
    /// value (T.81 F.2.2.1, EXTEND), 0 for a category of 0, and the
    /// [`Sequential::spans`] index of the code after it, from this buffer
    /// shifted past both, which holds the code only for a span of at most
    /// [`FAST_BITS`].
    ///
    /// [`FAST_BITS`]: crate::huffman::FAST_BITS
    ///
    /// [`Sequential::spans`]: crate::huffman::Sequential::spans
    #[inline(always)]
    fn take(&mut self, bytes: &[u8], e: u32) -> (i32, usize) {
        let after = self.buf.wrapping_shl(e >> 8);
        let shift = e >> 16;
        let raw = (after >> 1).wrapping_shr(shift);
        let mask = (u64::MAX >> 1).wrapping_shr(shift);
        // A magnitude whose first bit is 0 is negative.
        let negative = !(((after as i64) >> 63) as u64);
        let next = (self.buf.wrapping_shl(e) >> (64 - SPAN_BITS)) as usize;
        self.buf = self.fresh(bytes).wrapping_shl(e);
        self.pos += (e & 63) as usize;
        (raw.wrapping_sub(mask & negative) as i32, next)
    }

    /// [`ReadHead::take`] for AC entry `e`, whose value is of no use for a
    /// category of 0.
    #[inline(always)]
    fn take_ac(&mut self, bytes: &[u8], e: u32) -> (i32, usize) {
        let after = self.buf.wrapping_shl(e >> 8);
        let shift = e >> 16;
        let raw = after.wrapping_shr(shift);
        let mask = u64::MAX.wrapping_shr(shift);
        let positive = ((after as i64) >> 63) as u64;
        let next = (self.buf.wrapping_shl(e) >> (64 - SPAN_BITS)) as usize;
        self.buf = self.fresh(bytes).wrapping_shl(e);
        self.pos += (e & 63) as usize;
        (raw.wrapping_sub(mask & !positive) as i32, next)
    }

    /// Consume the span of [`Sequential::spans`] entry `f`, whose first byte is
    /// not 0. Returns its last coefficient's value and the index of the span
    /// after it, as [`ReadHead::take_ac`] does.
    ///
    /// [`Sequential::spans`]: crate::huffman::Sequential::spans
    #[inline(always)]
    fn span(&mut self, bytes: &[u8], f: &[u8; 8]) -> (i32, usize) {
        let s = Span::of(f);
        let raw = self.buf.wrapping_shr(s.shift) & ((1u64 << s.size) - 1);
        let next = (self.buf.wrapping_shl(s.total) >> (64 - SPAN_BITS)) as usize;
        self.buf = self.fresh(bytes).wrapping_shl(s.total);
        self.pos += s.total as usize;
        ((raw as i32).wrapping_add(i32::from(s.bias)), next)
    }

    /// The copy's bits from the read head on, at least 57 of them, for the
    /// progressive scans, which load them at the start of a step.
    #[inline(always)]
    pub(crate) fn ahead(&self, bytes: &[u8]) -> u64 {
        self.fresh(bytes)
    }

    /// The buffered bits from the read head on, at least 16 of them after a
    /// [`ReadHead::step`] by 41 or fewer, a load or a [`ReadHead::jump`].
    #[inline(always)]
    pub(crate) fn top(&self) -> u64 {
        self.buf
    }

    /// Move on `n` bits, at most 57, from `ahead`, which [`ReadHead::ahead`]
    /// gave at the read head. The next lookup reads the shifted bits, so it
    /// does not wait for a load.
    #[inline(always)]
    pub(crate) fn step(&mut self, ahead: u64, n: u32) {
        self.buf = ahead.wrapping_shl(n);
        self.pos += n as usize;
    }

    /// Move on `n` bits, any number, and load the bits there.
    #[inline(always)]
    pub(crate) fn jump(&mut self, bytes: &[u8], n: u32) {
        self.pos += n as usize;
        self.load(bytes);
    }

    /// The next `n` bits (0 to 16), for [`exact_block`].
    fn bits(&mut self, bytes: &[u8], n: u32) -> u32 {
        let v = ((self.buf >> 1) >> (63 - n)) as u32;
        self.skip(bytes, n);
        v
    }

    /// Move past `n` bits (at most 32).
    fn skip(&mut self, bytes: &[u8], n: u32) {
        self.pos += n as usize;
        self.load(bytes);
    }
}

/// The fields of a [`Sequential::spans`] entry. An x86 core reads each as a
/// byte load, which spares the shift ports a span leans on; other cores take
/// the entry in one load and the fields out of the register.
///
/// [`Sequential::spans`]: crate::huffman::Sequential::spans
#[derive(Clone, Copy)]
struct Span {
    total: u32,
    shift: u32,
    size: u32,
    moves: usize,
    bias: i16,
    first_moves: usize,
    first: i8,
}

impl Span {
    #[inline(always)]
    fn of(f: &[u8; 8]) -> Span {
        #[cfg(target_arch = "x86_64")]
        let s = Span {
            total: u32::from(f[0]),
            shift: u32::from(f[1]),
            size: u32::from(f[2]),
            moves: usize::from(f[3]),
            bias: i16::from_le_bytes([f[4], f[5]]),
            first_moves: usize::from(f[6]),
            first: f[7] as i8,
        };
        #[cfg(not(target_arch = "x86_64"))]
        let s = {
            let e = u64::from_le_bytes(*f);
            Span {
                total: u32::from(e as u8),
                shift: u32::from((e >> 8) as u8),
                size: u32::from((e >> 16) as u8),
                moves: usize::from((e >> 24) as u8),
                bias: (e >> 32) as i16,
                first_moves: usize::from((e >> 48) as u8),
                first: (e >> 56) as i8,
            }
        };
        s
    }
}

/// One restart interval's coded data, copied without its stuffed bytes as a
/// decode reaches it.
pub(crate) struct Interval<'a> {
    data: &'a [u8],
    /// The next byte of `data` to copy.
    next: usize,
    /// How the data ended, once the copy reached that point.
    end: Option<End>,
    /// The copy, `[0, filled)`, then zero bytes once the end is reached.
    bytes: Vec<u8>,
    filled: usize,
    /// The most bytes an MCU's blocks consume.
    mcu: usize,
    /// The last byte the read head's position may be in when an MCU starts, for
    /// the MCU to read only copied bytes, or zeros past the end.
    limit: usize,
    /// Whether the read head was moved back over zero bytes past the end, which
    /// happens only once it has read past the end.
    beyond: bool,
    /// Bytes dropped from the front of the copy and of the intervals before.
    #[cfg_attr(not(all(target_arch = "aarch64", not(petunia_force_scalar))), allow(dead_code, reason = "only the lanes ask"))]
    dropped: usize,
}

impl<'a> Interval<'a> {
    /// The interval whose coded data starts at `at` in `data`, for MCUs of
    /// `blocks` blocks each, and a read head at its start.
    pub(crate) fn new(data: &'a [u8], at: usize, blocks: usize, bytes: Vec<u8>) -> (Self, ReadHead) {
        let mcu = blocks.max(1) * BLOCK_BYTES;
        let mut iv = Interval { data, next: at, end: None, bytes, filled: 0, mcu, limit: 0, beyond: false, dropped: 0 };
        let c = iv.start(at);
        (iv, c)
    }

    /// The copied bytes, for the read head's loads.
    #[inline(always)]
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The buffer, for reuse.
    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// Start over at `at`, returning a read head at the start.
    pub(crate) fn start(&mut self, at: usize) -> ReadHead {
        self.next = at.min(self.data.len());
        self.end = None;
        self.dropped += self.filled;
        self.filled = 0;
        self.beyond = false;
        self.copy();
        ReadHead::at(&self.bytes, 0)
    }

    /// `c`, with the copy holding a whole MCU past it.
    #[inline(always)]
    pub(crate) fn ready(&mut self, c: ReadHead) -> ReadHead {
        if c.pos >> 3 <= self.limit { c } else { self.top_up(c) }
    }

    #[cold]
    #[inline(never)]
    fn top_up(&mut self, mut c: ReadHead) -> ReadHead {
        let at = c.pos >> 3;
        if self.end.is_none() {
            // Drop the bytes before the read head's, then copy on. The buffer
            // holds the same bits, now further forward.
            self.bytes.copy_within(at..self.filled, 0);
            self.filled -= at;
            self.dropped += at;
            c.pos -= 8 * at;
            self.copy();
            c.load(&self.bytes);
            return c;
        }
        // The read head is in the zeros past the end, which any position in
        // them reads alike.
        self.beyond = true;
        ReadHead::at(&self.bytes, 8 * (self.filled + 8))
    }

    /// Copy a chunk more, stopping at the end of the coded data, and set
    /// `limit`.
    ///
    /// An MCU starting in byte `b` consumes at most `mcu` bytes, so its loads
    /// start at or before byte `b + mcu + 1` and read 8 bytes, of which a span
    /// uses at most the first six. Before the end, those must be copied bytes,
    /// which `b + mcu + 8 <= filled` keeps; the bytes after `filled` may be
    /// left from an earlier interval, and reach only bits no span uses. Past
    /// the end, the loads must stay inside the `mcu + 24` zero bytes written
    /// after the copy, which any `b` up to `filled + 8` does.
    fn copy(&mut self) {
        let want = self.filled + CHUNK.max(4 * self.mcu);
        // The buffer only grows, so each interval of a stream with many
        // restart markers writes only its own bytes and its zeros.
        if self.bytes.len() < want + self.mcu + 24 {
            self.bytes.resize(want + self.mcu + 24, 0);
        }
        self.end = unstuff(self.data, &mut self.next, &mut self.bytes, &mut self.filled, want);
        if self.end.is_some() {
            self.bytes[self.filled..self.filled + self.mcu + 24].fill(0);
            self.limit = self.filled + 8;
        } else {
            self.limit = self.filled - self.mcu - 8;
        }
    }

    /// Whether `c` has read bits past the end of the data with no marker
    /// there, which a lenient decode reports as running out.
    pub(crate) fn ran_out(&self, c: &ReadHead) -> bool {
        self.end == Some(End::Data) && (self.beyond || c.pos > self.filled * 8)
    }

    /// Move past the marker that ends this interval and start the next one.
    /// Returns `None` when that marker is not a restart marker, or the data
    /// ends first (T.81 F.2.2.5 and E.2.4).
    pub(crate) fn restart(&mut self) -> Option<ReadHead> {
        self.next_start().map(|at| self.start(at))
    }

    /// Where the interval after the restart marker that ends this one starts,
    /// or `None` as for [`Interval::restart`].
    pub(crate) fn next_start(&mut self) -> Option<usize> {
        match self.end {
            Some(end) => end,
            None => self.find_end(),
        }
        .next_interval()
    }

    /// The bytes copied, up to the end or as far as the copy got.
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    pub(crate) fn filled(&self) -> usize {
        self.filled
    }

    /// How many bits come before `c`, in this interval and those before it.
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    pub(crate) fn passed(&self, c: &ReadHead) -> usize {
        8 * self.dropped + c.pos
    }

    /// `c`, with the copy holding `bits` past it or all there are.
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    pub(crate) fn ahead(&mut self, c: ReadHead, bits: usize) -> ReadHead {
        if self.end.is_none() && 8 * self.filled < c.pos + bits { self.top_up(c) } else { c }
    }

    /// The index of the `0xFF` that starts the marker ending this interval's
    /// data, or the data's length when no marker follows.
    pub(crate) fn marker_start(&mut self) -> usize {
        let end = match self.end {
            Some(end) => end,
            None => self.find_end(),
        };
        match end {
            End::Marker(_, after) => after - 2,
            End::Data => self.data.len(),
        }
    }

    /// The marker after the copy's position, skipping stuffed bytes.
    fn find_end(&mut self) -> End {
        let data = self.data;
        let mut i = self.next;
        while i + 1 < data.len() {
            if data[i] == 0xFF {
                let mut q = i + 1;
                while q < data.len() && data[q] == 0xFF {
                    q += 1;
                }
                match data.get(q) {
                    Some(0x00) => i = q + 1,
                    Some(&m) => return End::Marker(m, q + 1),
                    None => return End::Data,
                }
            } else {
                i += 1;
            }
        }
        End::Data
    }
}

/// The index of the `0xFF` that starts the first marker from `at` on that no
/// entropy-coded data holds, one other than a restart marker, or the data's
/// length without one.
pub(crate) fn coded_end(data: &[u8], at: usize) -> usize {
    let mut i = at;
    loop {
        i = next_ff(data, i);
        let mut q = i + 1;
        while q < data.len() && data[q] == 0xFF {
            q += 1;
        }
        match data.get(q) {
            Some(0x00 | 0xD0..=0xD7) => i = q + 1,
            Some(_) => return i,
            None => return data.len(),
        }
    }
}

/// Copy coded data from `data[*next..]` to `out[*filled..want]` without its
/// stuffed bytes, moving both on, until `out` is filled to `want` or the data
/// ends, which returns how.
pub(crate) fn unstuff(data: &[u8], next: &mut usize, out: &mut [u8], filled: &mut usize, want: usize) -> Option<End> {
    while *filled < want {
        let rest = &data[*next..];
        let run = copy_clean(&rest[..rest.len().min(want - *filled)], &mut out[*filled..]);
        *filled += run;
        *next += run;
        if *filled == want {
            break;
        }
        if *next == data.len() {
            return Some(End::Data);
        }
        // A 0xFF byte: after any fill bytes, a stuffed zero or a marker.
        let mut q = *next + 1;
        while q < data.len() && data[q] == 0xFF {
            q += 1;
        }
        match data.get(q) {
            Some(0x00) => {
                out[*filled] = 0xFF;
                *filled += 1;
                *next = q + 1;
            }
            Some(&m) => return Some(End::Marker(m, q + 1)),
            None => {
                *next = data.len();
                return Some(End::Data);
            }
        }
    }
    None
}

/// Copy the prefix of `src` holding no 0xFF byte to the start of `dst`, which
/// is at least as long, and return its length. Whole 32-byte chunks go across
/// as they are scanned, so `dst` also takes the bytes after the prefix up to
/// the end of the chunk holding the 0xFF byte, for the caller to write over.
#[inline]
fn copy_clean(src: &[u8], dst: &mut [u8]) -> usize {
    let dst = &mut dst[..src.len()];
    let (chunks, tail) = src.as_chunks::<32>();
    let (out, out_tail) = dst.as_chunks_mut::<32>();
    for (n, (c, o)) in chunks.iter().zip(out).enumerate() {
        *o = *c;
        if c.iter().fold(false, |any, &b| any | (b == 0xFF)) {
            return 32 * n + first_ff(c);
        }
    }
    let run = tail.iter().position(|&b| b == 0xFF).unwrap_or(tail.len());
    out_tail[..run].copy_from_slice(&tail[..run]);
    32 * chunks.len() + run
}

/// Where the next 0xFF byte of `data` lies, looking from `from` on, or
/// `data.len()` when there is none; it tests 32 bytes at a time as
/// [`copy_clean`] does.
pub(crate) fn next_ff(data: &[u8], from: usize) -> usize {
    let rest = &data[from..];
    let (chunks, tail) = rest.as_chunks::<32>();
    for (n, c) in chunks.iter().enumerate() {
        if c.iter().fold(false, |any, &b| any | (b == 0xFF)) {
            return from + 32 * n + first_ff(c);
        }
    }
    from + 32 * chunks.len() + tail.iter().position(|&b| b == 0xFF).unwrap_or(tail.len())
}

/// The index of the first 0xFF byte of `c`, which holds one, with no branch on
/// where it is.
#[inline(always)]
fn first_ff(c: &[u8; 32]) -> usize {
    // In `t = !x` a 0xFF byte of `x` is 0. Taking one from each byte of `t`
    // sets the high bit of a byte that was 0, above 0x80, or borrowed from
    // below, and `& !t` drops those whose own high bit was set. A borrow only
    // comes from a 0 byte lower down, so the lowest bit left marks the first
    // 0xFF byte of `x`, read little-endian.
    let marks = |w: &[u8; 8]| {
        let t = !u64::from_le_bytes(*w);
        t.wrapping_sub(0x0101_0101_0101_0101) & !t & 0x8080_8080_8080_8080
    };
    let (w, _) = c.as_chunks::<8>();
    let low = u128::from(marks(&w[0])) | u128::from(marks(&w[1])) << 64;
    let high = u128::from(marks(&w[2])) | u128::from(marks(&w[3])) << 64;
    let bit = if low != 0 { low.trailing_zeros() } else { 128 + high.trailing_zeros() };
    (bit / 8) as usize
}

/// The Huffman tables a component's blocks decode with.
#[derive(Clone, Copy)]
pub(crate) struct Tables<'a> {
    pub dc: &'a HuffTable,
    pub ac: &'a HuffTable,
    pub dc_codes: &'a [u32; 1 << CODE_BITS],
    pub ac_codes: &'a [u32; 1 << CODE_BITS],
    pub ac_spans: &'a [[u8; 8]; SPANS],
    pub ac_long: &'a [u32],
}

/// Decode one block into `c` in natural order, its DC coefficient dequantised
/// by `qt[0]` and its AC coefficients as coded, which the transform
/// dequantises (see [`crate::simd::Quantiser`]). `c` is all zero on entry, the
/// spare slot 64 aside. Returns the
/// bitwise OR of the natural indices of the coded AC coefficients, with 64
/// for one that [`exact_block`] wraps onto the DC position, as
/// [`crate::decode`](mod@crate::decode) reads it.
#[inline(always)]
pub(crate) fn block(
    cur: &mut ReadHead,
    bytes: &[u8],
    t: &Tables<'_>,
    qt: &[i32; 65],
    pred: &mut i32,
    c: &mut [i32; 65],
) -> Result<usize, Error> {
    let (start, before) = (*cur, *pred);
    let e = t.dc_codes[cur.index()];
    let (diff, mut i) = if e != 0 {
        cur.take(bytes, e)
    } else {
        // A code this path answers may take up to 32 bits, past what the
        // window holds for the next lookup: the window after it comes from
        // a load of its own.
        let (diff, _) = cur.take(bytes, t.dc.long_code(cur.buf)?);
        cur.load(bytes);
        (diff, cur.span_index())
    };
    *pred = pred.wrapping_add(diff);
    c[0] = pred.wrapping_mul(qt[0]);
    let mut k = 1usize;
    let mut used = 0usize;
    loop {
        let f = &t.ac_spans[i];
        if f[0] != 0 {
            let s = Span::of(f);
            // A span of two coefficients places its first, one of one code
            // writes 0 to the spare slot.
            let z = usize::from(NATURAL[(k + s.first_moves) & 511]);
            c[z] = i32::from(s.first);
            used |= z;
            let v;
            (v, i) = cur.span(bytes, f);
            k += s.moves;
            let z = usize::from(NATURAL[k & 511]);
            c[z] = v;
            used |= z;
            if k >= 64 {
                break;
            }
            continue;
        }
        // A code the spans leave out, through `codes`.
        let mut e = t.ac_codes[i >> (SPAN_BITS - CODE_BITS)];
        let v;
        if e & 63 == 0 {
            // A longer code, through its prefix's second-level table.
            if e != 0 {
                let next = (cur.buf >> 48) as usize & ((1 << (16 - CODE_BITS)) - 1);
                e = t.ac_long[(e >> 8) as usize + next];
            }
            if e == 0 {
                e = t.ac.long_code(cur.buf)?;
            }
            if e & RUN16 != 0 {
                cur.skip(bytes, e & 63);
                i = cur.span_index();
                k += 16;
                if k >= 64 {
                    break;
                }
                continue;
            }
            // As for a DC code from the slow path.
            (v, _) = cur.take_ac(bytes, e);
            cur.load(bytes);
            i = cur.span_index();
        } else {
            (v, i) = cur.take_ac(bytes, e);
        }
        k += (e >> 24) as usize;
        let z = usize::from(NATURAL[k & 511]);
        c[z] = v;
        used |= z;
        if k >= 64 {
            break;
        }
    }
    // An end of block moves past 208, a last coefficient taken with its end
    // of block to 130 to 191. A run past the last coefficient lands from 65
    // to 79, a span of two whose first fills or passes the last position
    // from 65 to 95 (its second belongs to the next block), and a last
    // coefficient run past with its end of block from 193 to 207; at 192 is
    // a coefficient at the last position followed by an end of block, which
    // belongs to the next block's DC code.
    if matches!(k, 65..128 | 192..209) {
        let (after, pred_after, used) = exact_block(start, bytes, t, qt, before, c)?;
        *cur = after;
        *pred = pred_after;
        return Ok(used);
    }
    Ok(used & 63)
}

/// [`block`] for a block whose run passes the last coefficient, placing it as
/// the reader of [`crate::bits`] does. A coefficient its fast lookup decodes
/// (code and magnitude within [`LOOKAHEAD`] bits) lands on the last position;
/// one decoded by the canonical walk wraps around the block.
#[cold]
#[inline(never)]
fn exact_block(
    mut cur: ReadHead,
    bytes: &[u8],
    t: &Tables<'_>,
    qt: &[i32; 65],
    pred: i32,
    c: &mut [i32; 65],
) -> Result<(ReadHead, i32, usize), Error> {
    *c = [0; 65];
    let (len, s) = t.dc.code((cur.buf >> 48) as u32)?;
    cur.skip(bytes, len);
    let s = u32::from(s);
    if s > 16 {
        return Err(Error::Corrupt("DC magnitude category"));
    }
    let pred = pred.wrapping_add(extend(cur.bits(bytes, s), s));
    c[0] = pred.wrapping_mul(qt[0]);
    let mut k = 1usize;
    let mut used = 0usize;
    while k < 64 {
        let (len, sym) = t.ac.code((cur.buf >> 48) as u32)?;
        cur.skip(bytes, len);
        let (r, s) = (usize::from(sym >> 4), u32::from(sym & 15));
        if s != 0 {
            k += r;
            let z = if len + s <= LOOKAHEAD { UNZIGZAG[k.min(63)] } else { UNZIGZAG[k & 63] };
            // One wrapped onto the DC position takes the DC's place, which
            // the transform reads as dequantised, so it is dequantised here.
            let v = extend(cur.bits(bytes, s), s);
            c[z] = if z == 0 { v.wrapping_mul(qt[0]) } else { v };
            k += 1;
            // It is still an AC coefficient, so the block takes the whole
            // transform, not the DC-only one. Bit 6 marks it.
            used |= if z == 0 { 64 } else { z };
        } else if r == 15 {
            k += 16;
        } else {
            break;
        }
    }
    Ok((cur, pred, used))
}

/// Decode one block's coefficients as coded into `c` in natural order, which is
/// all zero on entry, the spare slot 64 aside. Returns its DC difference, which
/// `c` does not take, and the bitwise OR of the natural indices of its AC
/// coefficients, or `None` for a block that [`block`] leaves to [`exact_block`]
/// or refuses.
#[inline(always)]
pub(crate) fn coded_block(cur: &mut ReadHead, bytes: &[u8], t: &Tables<'_>, c: &mut [i16; 65]) -> Option<(i32, usize)> {
    let start = *cur;
    let e = t.dc_codes[cur.index()];
    let (diff, mut i) = if e != 0 {
        cur.take(bytes, e)
    } else {
        let (diff, _) = cur.take(bytes, t.dc.long_code(cur.buf).ok()?);
        cur.load(bytes);
        (diff, cur.span_index())
    };
    let mut k = 1usize;
    let mut used = 0usize;
    loop {
        let f = &t.ac_spans[i];
        if f[0] != 0 {
            let s = Span::of(f);
            let z = usize::from(NATURAL[(k + s.first_moves) & 511]);
            c[z] = i16::from(s.first);
            used |= z;
            let v;
            (v, i) = cur.span(bytes, f);
            k += s.moves;
            let z = usize::from(NATURAL[k & 511]);
            c[z] = v as i16;
            used |= z;
            if k >= 64 {
                break;
            }
            continue;
        }
        let mut e = t.ac_codes[i >> (SPAN_BITS - CODE_BITS)];
        let v;
        if e & 63 == 0 {
            if e != 0 {
                let next = (cur.buf >> 48) as usize & ((1 << (16 - CODE_BITS)) - 1);
                e = t.ac_long[(e >> 8) as usize + next];
            }
            if e == 0 {
                e = t.ac.long_code(cur.buf).ok()?;
            }
            if e & RUN16 != 0 {
                cur.skip(bytes, e & 63);
                i = cur.span_index();
                k += 16;
                if k >= 64 {
                    break;
                }
                continue;
            }
            (v, _) = cur.take_ac(bytes, e);
            cur.load(bytes);
            i = cur.span_index();
        } else {
            (v, i) = cur.take_ac(bytes, e);
        }
        k += (e >> 24) as usize;
        let z = usize::from(NATURAL[k & 511]);
        c[z] = v as i16;
        used |= z;
        if k >= 64 {
            break;
        }
    }
    if matches!(k, 65..128 | 192..209) {
        return coded_exactly(cur, start, bytes, t, c);
    }
    Some((diff, used & 63))
}

/// [`coded_block`] through [`exact_block`], from `start`.
#[cold]
#[inline(never)]
fn coded_exactly(cur: &mut ReadHead, start: ReadHead, bytes: &[u8], t: &Tables<'_>, c: &mut [i16; 65]) -> Option<(i32, usize)> {
    let mut wide = [0; 65];
    let (after, diff, used) = exact_block(start, bytes, t, &[1; 65], 0, &mut wide).ok()?;
    if used & 64 != 0 {
        return None;
    }
    *cur = after;
    wide[0] = 0;
    for (to, &x) in c.iter_mut().zip(&wide) {
        *to = x as i16;
    }
    Some((diff, used))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drawn::{self, Rng, seeds};

    /// The copy of `data` from 0, to the end, and how it ended.
    fn copy_all(data: &[u8]) -> (Vec<u8>, Option<End>) {
        let (mut iv, _) = Interval::new(data, 0, 1, Vec::new());
        let mut out = Vec::new();
        while iv.end.is_none() {
            out.extend_from_slice(&iv.bytes[..iv.filled]);
            // A read head at the end of the copy, so all of it is dropped.
            iv.top_up(ReadHead { buf: 0, pos: 8 * iv.filled });
        }
        out.extend_from_slice(&iv.bytes[..iv.filled]);
        (out, iv.end)
    }

    #[test]
    fn stuffed_bytes_fill_bytes_and_markers() {
        let (b, end) = copy_all(&[0xAB, 0xFF, 0x00, 0x12, 0xFF, 0xFF, 0x00, 0x34, 0xFF, 0xFF, 0xD3, 0x77]);
        assert_eq!(b, [0xAB, 0xFF, 0x12, 0xFF, 0x34]);
        assert!(end == Some(End::Marker(0xD3, 11)));
        // A run of 0xFF reaching the end is the end of the data.
        let (b, end) = copy_all(&[0x01, 0xFF, 0xFF]);
        assert_eq!(b, [0x01]);
        assert!(end == Some(End::Data));
    }

    #[test]
    fn long_runs_copy_in_chunks() {
        let data: Vec<u8> = (0..3 * CHUNK + 77).map(|i| (i * 7 % 255) as u8).collect();
        let (b, end) = copy_all(&data);
        assert_eq!(b, data);
        assert!(end == Some(End::Data));
    }

    #[test]
    fn copy_clean_stops_at_the_first_ff_byte() {
        let mut src = vec![0x5Au8; 100];
        let mut dst = vec![0u8; 100];
        for len in [0, 1, 31, 32, 33, 64, 95, 100] {
            assert_eq!(copy_clean(&src[..len], &mut dst), len);
            assert_eq!(dst[..len], src[..len]);
        }
        for at in 0..100 {
            for second in [None, Some(at + 1), Some(at + 9), Some(99)] {
                src.fill(0x5A);
                src[at] = 0xFF;
                if let Some(j) = second.filter(|&j| j < 100) {
                    src[j] = 0xFF;
                }
                // Bytes around the 0xFF that the bit tricks could misread.
                if at > 0 {
                    src[at - 1] = 0xFE;
                }
                dst.fill(0);
                assert_eq!(copy_clean(&src, &mut dst), at, "0xFF at {at}");
                assert_eq!(dst[..at], src[..at]);
            }
        }
        for b in 0..=255u8 {
            let mut c = [b; 32];
            c[17] = 0xFF;
            assert_eq!(first_ff(&c), if b == 0xFF { 0 } else { 17 });
        }
    }

    #[test]
    fn next_ff_finds_the_first_ff_byte_from_any_start() {
        let mut data = vec![0x5Au8; 100];
        let first = |data: &[u8], from: usize| data[from..].iter().position(|&b| b == 0xFF).map_or(data.len(), |i| from + i);
        for from in 0..=100 {
            assert_eq!(next_ff(&data, from), 100);
        }
        for at in [0, 1, 30, 31, 32, 33, 63, 64, 65, 95, 96, 99] {
            for second in [None, Some(at + 1), Some(at + 32), Some(99)] {
                data.fill(0x5A);
                data[at] = 0xFF;
                if let Some(j) = second.filter(|&j| j < 100) {
                    data[j] = 0xFF;
                }
                if at > 0 {
                    data[at - 1] = 0xFE;
                }
                for from in 0..=100 {
                    assert_eq!(next_ff(&data, from), first(&data, from), "0xFF at {at}, from {from}");
                }
            }
        }
    }

    #[test]
    fn the_read_head_reads_the_copy_bit_by_bit() {
        let data: Vec<u8> = (0..200u32).map(|i| (i * 37 + 5) as u8 % 0xF0).collect();
        let (iv, mut c) = Interval::new(&data, 0, 1, Vec::new());
        let mut got = Vec::new();
        for _ in 0..data.len() * 8 / 13 {
            got.push(c.bits(iv.bytes(), 13));
        }
        let mut want = Vec::new();
        let (mut acc, mut n) = (0u64, 0);
        for &x in &data {
            acc = acc << 8 | u64::from(x);
            n += 8;
            while n >= 13 {
                want.push(((acc >> (n - 13)) & 0x1FFF) as u32);
                n -= 13;
            }
        }
        assert_eq!(got, want[..got.len()]);
        // Then zeros, which count as running out at the end of the data.
        assert!(!iv.ran_out(&c));
        assert_eq!(c.bits(iv.bytes(), 16), 0);
        assert!(iv.ran_out(&c));
    }

    #[test]
    fn a_top_up_that_drops_buffered_bytes_then_meets_the_end_has_not_run_out() {
        let data: Vec<u8> = (0..CHUNK + 100).map(|i| (i % 251) as u8).collect();
        let (mut iv, _) = Interval::new(&data, 0, 1, Vec::new());
        assert!(iv.end.is_none());
        // A read head three bits into the byte just past the limit: the top-up
        // drops the bytes before that one and meets the end.
        let at = iv.limit + 1;
        let c = iv.ready(ReadHead::at(iv.bytes(), 8 * at + 3));
        assert_eq!(c.pos, 3);
        assert_eq!(c.buf >> 56, u64::from(data[at] << 3 | data[at + 1] >> 5));
        assert!(iv.end == Some(End::Data));
        assert!(!iv.ran_out(&c));
        // Reading every copied bit, and then one more, runs out.
        let mut c = c;
        while c.pos <= iv.filled * 8 {
            c.skip(iv.bytes(), 32);
        }
        assert!(iv.ran_out(&c));
    }

    #[test]
    fn drawn_blocks_decode_to_their_coefficients() {
        for seed in seeds(300, 3) {
            let mut r = Rng::new(seed);
            let blocks = 1 + r.below(if cfg!(miri) { 60 } else { 600 });
            let d = drawn::sequential(&mut r, blocks, 0, true);
            let (st, frame, scan, at) = drawn::open(&d.data);
            // Per block of an MCU, its component and tables.
            let mut order = Vec::new();
            for s in &scan.comps {
                let (dc, ac) = (st.dc[s.td].as_deref().unwrap(), st.ac[s.ta].as_deref().unwrap());
                let (d, a) = (dc.sequential(), ac.sequential());
                let c = &frame.comps[s.comp];
                for _ in 0..c.h * c.v {
                    order.push((s.comp, Tables { dc, ac, dc_codes: &d.codes, ac_codes: &a.codes, ac_spans: a.spans.as_deref().unwrap(), ac_long: &a.long }));
                }
            }
            let (mut iv, mut cur) = Interval::new(&d.data, at, order.len(), Vec::new());
            let mut preds = [0i32; 4];
            for (mcu, want) in d.blocks.chunks(order.len()).enumerate() {
                cur = iv.ready(cur);
                for ((c, tables), want) in order.iter().zip(want) {
                    let mut coef = [0i32; 65];
                    let before = preds[*c];
                    block(&mut cur, iv.bytes(), tables, &[1; 65], &mut preds[*c], &mut coef).unwrap();
                    assert_eq!(coef[0], before + i32::from(want[0]), "seed {seed} MCU {mcu}");
                    assert!(coef[1..64].iter().zip(&want[1..]).all(|(&a, &b)| a == i32::from(b)), "seed {seed} MCU {mcu}");
                }
            }
            assert!(!iv.ran_out(&cur), "seed {seed}");
        }
    }

    #[test]
    fn take_ac_extends_every_category() {
        for size in 1..=15u32 {
            for raw in 0..(1u32 << size) {
                let e = crate::huffman::packed_ac(5, (3 << 4) as u8 | size as u8);
                let mut c = ReadHead { buf: (0b10110u64 << 59) | (u64::from(raw) << (59 - size)), pos: 0 };
                assert_eq!(c.take_ac(&[0; 16], e).0, extend(raw, size), "size {size} raw {raw}");
                assert_eq!(c.pos, 5 + size as usize);
                assert_eq!(e >> 24, 4);
            }
        }
    }

    #[test]
    fn take_extends_every_category() {
        for size in 0..=16u32 {
            for raw in 0..(1u32 << size) {
                let e = (5 + size) | 5 << 8 | (63 - size) << 16;
                let mut c = ReadHead { buf: (0b10110u64 << 59) | (u64::from(raw) << (59 - size)), pos: 0 };
                let (v, _) = c.take(&[0; 16], e);
                assert_eq!(v, extend(raw, size), "size {size} raw {raw}");
                assert_eq!(c.pos, 5 + size as usize);
            }
        }
    }
}
