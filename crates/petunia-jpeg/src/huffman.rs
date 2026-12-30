// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Huffman tables (ITU-T T.81 Annex C) and the lookups that decode with them.
//!
//! A table answers a code of up to [`LOOKAHEAD`] bits with one lookup in
//! [`HuffTable::lut`]. An AC table also has [`HuffTable::fast_ac`], which for a
//! code whose magnitude bits fit the same window gives the run, the signed
//! value and the total bit count at once. Longer codes take the canonical
//! `maxcode` walk.
//!
//! [`Sequential::spans`] serves the sequential decoder of
//! [`crate::unstuffed`]. An entry describes one span, being a code and its
//! magnitude bits, a block's last coefficient and the end of block after it,
//! or two coefficients, and every entry the same way, so a span runs the same
//! instructions whatever it meets. [`Sequential::codes`] answers the codes the
//! spans leave out.

use std::cell::RefCell;
use std::sync::Arc;

use petunia_kernels::wait::OnceValue;

use crate::Error;
use crate::bits::Window;

/// Bits every lookup peeks.
pub(crate) const LOOKAHEAD: u32 = 11;

const LUT: usize = 1 << LOOKAHEAD;

/// Bits a lookup in [`Sequential::codes`] peeks. A shorter lookup than
/// [`LOOKAHEAD`] keeps a stream's tables in the first-level data cache, and
/// the rare longer codes take a slower path.
pub(crate) const CODE_BITS: u32 = 10;

const CODES: usize = 1 << CODE_BITS;

const _: () = assert!(CODE_BITS <= LOOKAHEAD);

/// The most bits, code and magnitude together, of an entry of
/// [`Sequential::codes`]. The sequential decoder reads a code from a load made
/// at the code before, at most this many bits back, which holds 57, so the
/// code and the next lookup fit what is left.
pub(crate) const FAST_BITS: u32 = 23;

const _: () = assert!(57 - FAST_BITS >= FAST_BITS + CODE_BITS);

/// Bits a lookup in [`Sequential::spans`] peeks, as many as [`LOOKAHEAD`]. A
/// coefficient code of up to `SPAN_BITS - 1` bits has its first magnitude bit
/// inside the pattern, which fixes the value's sign.
pub(crate) const SPAN_BITS: u32 = 11;

pub(crate) const SPANS: usize = 1 << SPAN_BITS;

const _: () = assert!(SPAN_BITS == LOOKAHEAD && 57 - FAST_BITS >= FAST_BITS + SPAN_BITS);

/// How many recent table definitions [`HuffTable::shared`] keeps per thread,
/// the four a stream may hold and room for a second stream's.
const RECENT_TABLES: usize = 8;

/// A DHT table's definition, being its class, its counts per length and its
/// symbols, the first `len` of `symbols`.
struct Definition {
    ac: bool,
    counts: [u8; 16],
    len: u16,
    symbols: [u8; 256],
}

thread_local! {
    static RECENT: RefCell<Vec<(Definition, Arc<HuffTable>)>> = const { RefCell::new(Vec::new()) };
}

/// One DHT table, ready to decode.
pub(crate) struct HuffTable {
    /// Per [`LOOKAHEAD`]-bit pattern, `symbol << 8 | code length`, or 0 when
    /// the pattern starts a longer code. The length sits in the low six bits,
    /// so [`Window::consume_low`] takes the entry as it is.
    pub(crate) lut: Box<[u16; LUT]>,
    /// For AC tables, per pattern, `value << 16 | run << 8 | total bits` when
    /// the code and its magnitude bits fit the window and the size is not 0,
    /// otherwise 0. The total sits in the low six bits, as in `lut`.
    pub(crate) fast_ac: Option<Box<[i32; LUT]>>,
    /// The lookups only the sequential decoder reads, built the first time it
    /// asks for them (see [`HuffTable::sequential`]). A progressive frame
    /// brings a table for almost every scan and never reads them.
    sequential: OnceValue<Sequential>,
    /// Whether this is an AC table.
    ac: bool,
    /// Largest code of each length, or -1 when the length has none.
    maxcode: [i32; 17],
    /// Per length, the index into `values` of a code minus the code.
    offset: [i32; 17],
    values: [u8; 256],
}

/// The parts of a [`HuffTable`] the sequential decoder reads.
pub(crate) struct Sequential {
    /// Per [`CODE_BITS`]-bit pattern, the code it starts as [`packed_dc`] or
    /// [`packed_ac`] lays it out. In an AC table, a pattern that starts longer
    /// codes holds `offset << 8 | 128` instead, its low six bits 0, where the
    /// table at `long[offset..]` answers them by the bits up to the 16th. A run of
    /// sixteen zeros, a DC magnitude category past 16, a code whose magnitude
    /// takes it past [`FAST_BITS`], or a code neither answers is 0, for
    /// [`HuffTable::long_code`].
    pub(crate) codes: Box<[u32; CODES]>,
    /// The second-level tables of an AC table's longer codes, one entry per
    /// pattern of the `16 - CODE_BITS` bits after the prefix, laid out as
    /// [`packed_ac`] does or 0 as in `codes`.
    pub(crate) long: Vec<u32>,
    /// For AC tables, per [`SPAN_BITS`]-bit pattern, the span that starts
    /// there (see [`span_entries`]).
    pub(crate) spans: Option<Box<[[u8; 8]; SPANS]>>,
}

impl HuffTable {
    /// Build a table from the 16 counts of codes per length and the symbols in
    /// code order. `ac` adds the fast AC lookup.
    pub(crate) fn new(counts: &[u8; 16], symbols: &[u8], ac: bool) -> Result<Self, Error> {
        let total: usize = counts.iter().map(|&c| usize::from(c)).sum();
        if total > 256 || total != symbols.len() {
            return Err(Error::Corrupt("Huffman table symbol count"));
        }
        let mut values = [0u8; 256];
        values[..total].copy_from_slice(symbols);
        let mut maxcode = [-1i32; 17];
        let mut offset = [0i32; 17];
        let mut lut = Box::new([0u16; LUT]);
        let mut code = 0u32;
        let mut k = 0usize;
        for len in 1..=16u32 {
            let n = u32::from(counts[len as usize - 1]);
            if n > 0 {
                offset[len as usize] = k as i32 - code as i32;
                for _ in 0..n {
                    // Codes of one length must fit in that many bits.
                    if code >= 1 << len {
                        return Err(Error::Corrupt("Huffman table oversubscribed"));
                    }
                    if len <= LOOKAHEAD {
                        let shift = LOOKAHEAD - len;
                        let start = (code << shift) as usize;
                        let entry = u16::from(values[k]) << 8 | len as u16;
                        lut[start..start + (1 << shift)].fill(entry);
                    }
                    code += 1;
                    k += 1;
                }
                maxcode[len as usize] = code as i32 - 1;
            }
            code <<= 1;
        }
        let fast_ac = ac.then(|| fast_entries(counts, &values));
        Ok(HuffTable { lut, fast_ac, sequential: OnceValue::new(), ac, maxcode, offset, values })
    }

    /// The sequential decoder's lookups, built on the first call.
    pub(crate) fn sequential(&self) -> &Sequential {
        self.sequential.get_or_init(|| self.build_sequential())
    }

    fn build_sequential(&self) -> Sequential {
        let (lut, ac) = (&self.lut, self.ac);
        let mut codes = Box::new([0u32; CODES]);
        for (pattern, c) in codes.iter_mut().enumerate() {
            let e = lut[pattern << (LOOKAHEAD - CODE_BITS)];
            let len = u32::from(e & 63);
            let sym = (e >> 8) as u8;
            if len == 0 || len > CODE_BITS {
                continue;
            }
            *c = match ac {
                true if sym != RUN16_SYMBOL => packed_ac(len, sym),
                false if sym <= 16 => packed_dc(len, sym),
                _ => 0,
            };
            if *c & 63 > FAST_BITS {
                *c = 0;
            }
        }
        let spans = ac.then(|| span_entries(lut));
        let mut parts = Sequential { codes, long: Vec::new(), spans };
        if ac {
            self.add_long_codes(&mut parts);
        }
        parts
    }


    /// Give each [`CODE_BITS`]-bit prefix that starts AC codes longer than
    /// that a second-level table, indexed by the bits up to the 16th.
    fn add_long_codes(&self, parts: &mut Sequential) {
        let spare = 16 - CODE_BITS;
        for prefix in 0..CODES {
            if parts.codes[prefix] != 0 {
                continue;
            }
            let mut next = [0u32; 1 << (16 - CODE_BITS)];
            for (j, e) in next.iter_mut().enumerate() {
                if let Ok((len, sym)) = self.code((prefix << spare | j) as u32)
                    && len > CODE_BITS
                    && sym != RUN16_SYMBOL
                {
                    *e = packed_ac(len, sym);
                }
            }
            if next.iter().any(|&e| e != 0) {
                parts.codes[prefix] = (parts.long.len() as u32) << 8 | 128;
                parts.long.extend_from_slice(&next);
            }
        }
    }

    /// The table a DHT segment defines, built once per thread for each of the
    /// last [`RECENT_TABLES`] definitions it met. A level stored as strips one
    /// row tall, each its own stream with its own tables, would otherwise
    /// build the same four tables for every row, and their lookups take longer
    /// to fill than such a strip takes to decode.
    pub(crate) fn shared(counts: &[u8; 16], symbols: &[u8], ac: bool) -> Result<Arc<Self>, Error> {
        let same = |d: &Definition| d.ac == ac && d.counts == *counts && d.symbols[..usize::from(d.len)] == *symbols;
        let hit = RECENT.with(|r| r.borrow().iter().find(|(d, _)| same(d)).map(|(_, t)| Arc::clone(t)));
        if let Some(table) = hit {
            return Ok(table);
        }
        let table = Arc::new(HuffTable::new(counts, symbols, ac)?);
        let mut def = Definition { ac, counts: *counts, len: symbols.len() as u16, symbols: [0; 256] };
        def.symbols[..symbols.len()].copy_from_slice(symbols);
        RECENT.with(|r| {
            let mut r = r.borrow_mut();
            r.insert(0, (def, Arc::clone(&table)));
            r.truncate(RECENT_TABLES);
        });
        Ok(table)
    }

    /// Decode one symbol from bits taken out of the reader. Needs at least 16.
    #[inline(always)]
    pub(crate) fn decode_window(&self, w: &mut Window) -> Result<u8, Error> {
        let e = self.lut[w.peek(LOOKAHEAD) as usize];
        if e != 0 {
            w.consume_low(u32::from(e));
            return Ok((e >> 8) as u8);
        }
        let (len, sym) = self.decode_long(w.peek(16))?;
        w.consume(len);
        Ok(sym)
    }

    /// The entry of [`Sequential::codes`] for the code at the top of `buf`, for
    /// a code the table leaves at 0. `buf` holds at least 16 bits. A run of
    /// sixteen zeros comes back as [`RUN16`] and the code length.
    ///
    /// # Errors
    ///
    /// [`Error::Corrupt`] for a code the table does not define, or a DC
    /// magnitude category past 16.
    #[cold]
    #[inline(never)]
    pub(crate) fn long_code(&self, buf: u64) -> Result<u32, Error> {
        let (len, sym) = self.code((buf >> 48) as u32)?;
        match self.ac {
            true if sym == RUN16_SYMBOL => Ok(RUN16 | len),
            true => Ok(packed_ac(len, sym)),
            false if sym <= 16 => Ok(packed_dc(len, sym)),
            false => Err(Error::Corrupt("DC magnitude category")),
        }
    }

    /// The length and symbol of the code at the top of the 16 bits `window`.
    pub(crate) fn code(&self, window: u32) -> Result<(u32, u8), Error> {
        let e = self.lut[(window >> (16 - LOOKAHEAD)) as usize];
        if e != 0 {
            return Ok((u32::from(e & 63), (e >> 8) as u8));
        }
        self.decode_long(window)
    }

    /// A code longer than the lookahead, by the canonical `maxcode` walk over
    /// the next 16 bits. Returns the code length and the symbol.
    #[cold]
    #[inline(never)]
    fn decode_long(&self, window: u32) -> Result<(u32, u8), Error> {
        let window = window as i32;
        for len in LOOKAHEAD + 1..=16 {
            let code = window >> (16 - len);
            if code <= self.maxcode[len as usize] {
                let index = (code + self.offset[len as usize]) as usize;
                return Ok((len, self.values[index & 255]));
            }
        }
        Err(Error::Corrupt("invalid Huffman code"))
    }
}

/// [`HuffTable::fast_ac`] of a table, built code by code. A code of `len`
/// bits and magnitude size `size` that fit [`LOOKAHEAD`] bits together owns
/// `2^size` runs of patterns, one per magnitude, each filled with that
/// magnitude's entry. A code of an end-of-band run (size 0, run below 15)
/// owns its patterns with an entry whose value is 0, its run's size where a
/// coefficient's run goes, and its length with the run's bits. Every other
/// pattern is 0. A coefficient's value is never 0, so the value tells the two
/// kinds of entry apart.
fn fast_entries(counts: &[u8; 16], values: &[u8; 256]) -> Box<[i32; LUT]> {
    let mut fast = Box::new([0i32; LUT]);
    let (mut code, mut k) = (0u32, 0usize);
    for len in 1..=LOOKAHEAD {
        for _ in 0..counts[len as usize - 1] {
            let sym = values[k];
            let (run, size) = (u32::from(sym >> 4), u32::from(sym & 15));
            if size != 0 && len + size <= LOOKAHEAD {
                let free = LOOKAHEAD - len - size;
                for raw in 0..1u32 << size {
                    let start = ((code << size | raw) << free) as usize;
                    let entry = extend(raw, size) << 16 | (run << 8) as i32 | (len + size) as i32;
                    fast[start..start + (1 << free)].fill(entry);
                }
            } else if size == 0 && run < 15 {
                let free = LOOKAHEAD - len;
                let start = (code << free) as usize;
                fast[start..start + (1 << free)].fill((run << 8 | (len + run)) as i32);
            }
            code += 1;
            k += 1;
        }
        code <<= 1;
    }
    fast
}

/// How far an end of block moves along the zig-zag order. It passes every
/// coefficient, and every last coefficient taken with its end of block (see
/// [`LAST_MOVE`]), even one that runs past the last position.
pub(crate) const EOB_MOVE: u32 = 208;

/// What a block's last coefficient, taken with the end of block after it,
/// adds to its move, the run and one, so the block is done after that span.
pub(crate) const LAST_MOVE: u32 = 128;

/// The AC symbol of a run of sixteen zeros (T.81 F.1.2.2.1).
const RUN16_SYMBOL: u8 = 0xF0;

/// What [`HuffTable::long_code`] returns for a run of sixteen zeros, with the
/// code length in the low six bits.
pub(crate) const RUN16: u32 = 1 << 6;

/// The [`Sequential::codes`] entry of a DC code of `len` bits for magnitude
/// category `size` (at most 16). The fields are
///
/// - bits 0 to 5, the bits the code consumes, magnitude included;
/// - bits 8 to 13, the code length;
/// - bits 16 to 21, 63 less the magnitude category.
///
/// A shift takes the low six bits of its count, so each count field goes to
/// a shift as it stands, with no mask.
pub(crate) fn packed_dc(len: u32, size: u8) -> u32 {
    let size = u32::from(size);
    (len + size) | len << 8 | (63 - size) << 16
}

/// The [`Sequential::codes`] entry of an AC code of `len` bits for symbol
/// `sym`, other than a run of sixteen zeros. The fields are those of
/// [`packed_dc`] but for
///
/// - bits 16 to 21, 64 less the magnitude category, or 0 for an end of
///   block, whose value goes unused;
/// - bits 24 to 31, how far the code moves along the zig-zag order. That is
///   the run and one for a coefficient, and [`EOB_MOVE`] for an end of block (or
///   any other symbol of category 0), which ends the block from any
///   position.
pub(crate) fn packed_ac(len: u32, sym: u8) -> u32 {
    let (run, size) = (u32::from(sym >> 4), u32::from(sym & 15));
    if size == 0 {
        return len | len << 8 | EOB_MOVE << 24;
    }
    (len + size) | len << 8 | (64 - size) << 16 | (run + 1) << 24
}

/// The [`Sequential::spans`] of an AC table whose [`HuffTable::lut`] is `lut`.
/// Each entry holds eight bytes, as follows.
///
/// - 0: the bits the span consumes, or 0 for a pattern the span does not
///   answer (a run of sixteen zeros, a code of [`SPAN_BITS`] bits or more,
///   one past [`FAST_BITS`]);
/// - 1 and 2: the right shift that brings the span's last coefficient's
///   magnitude bits to the bottom of the window, and its category;
/// - 3: how far the span moves along the zig-zag order;
/// - 4 and 5: a little-endian `i16` added to the magnitude bits to make the
///   value (T.81 F.2.2.1, EXTEND), known from the first magnitude bit;
/// - 6 and 7: for a span of two coefficients, how far the first moves and its
///   value as an `i8`; otherwise 255, which no position reaches, and 0.
///
/// A coefficient whose pattern also holds the end of block after it takes
/// that code too and moves [`LAST_MOVE`] further. A coefficient of at most
/// category 7 whose pattern also holds the next coefficient's code and first
/// magnitude bit takes that coefficient too.
fn span_entries(lut: &[u16; LUT]) -> Box<[[u8; 8]; SPANS]> {
    let mut spans = Box::new([[0u8; 8]; SPANS]);
    for (pattern, s) in spans.iter_mut().enumerate() {
        let e = lut[pattern];
        let (len, sym) = (u32::from(e & 63), (e >> 8) as u8);
        if len == 0 || sym == RUN16_SYMBOL {
            continue;
        }
        let (run, size) = (u32::from(sym >> 4), u32::from(sym & 15));
        if size == 0 {
            *s = [len as u8, (64 - len) as u8, 0, EOB_MOVE as u8, 0, 0, 255, 0];
            continue;
        }
        if len + 1 > SPAN_BITS || len + size > FAST_BITS {
            continue;
        }
        // The pattern's bit `at` places from its first.
        let bit = |at: u32| (pattern as u32 >> (SPAN_BITS - at - 1)) & 1;
        let bias = |first: u32, size: u32| if first == 1 { 0 } else { 1 - (1i32 << size) };
        let [b0, b1] = (bias(bit(len), size) as i16).to_le_bytes();
        *s = [(len + size) as u8, (64 - len - size) as u8, size as u8, (run + 1) as u8, b0, b1, 255, 0];
        let used = len + size;
        if used >= SPAN_BITS {
            continue;
        }
        let left = SPAN_BITS - used;
        let rest = (pattern as u32) & ((1 << left) - 1);
        let e = lut[(rest << (LOOKAHEAD - left)) as usize];
        let (len2, sym2) = (u32::from(e & 63), (e >> 8) as u8);
        if len2 == 0 || len2 > left || sym2 == RUN16_SYMBOL {
            continue;
        }
        let (run2, size2) = (u32::from(sym2 >> 4), u32::from(sym2 & 15));
        if size2 == 0 {
            // Any symbol of category 0 but a run of sixteen ends the block.
            s[0] = (used + len2) as u8;
            s[3] = (LAST_MOVE + run + 1) as u8;
            continue;
        }
        if len2 + 1 > left || size > 7 || used + len2 + size2 > FAST_BITS {
            continue;
        }
        let first = extend((pattern as u32 >> (SPAN_BITS - used)) & ((1 << size) - 1), size);
        let [c0, c1] = (bias(bit(used + len2), size2) as i16).to_le_bytes();
        let all = used + len2 + size2;
        *s = [all as u8, (64 - all) as u8, size2 as u8, (run + run2 + 2) as u8, c0, c1, (run + 1) as u8, first as i8 as u8];
    }
    spans
}

/// The signed value of `size` magnitude bits `raw` (T.81 F.2.2.1, EXTEND).
#[inline(always)]
pub(crate) fn extend(raw: u32, size: u32) -> i32 {
    if size == 0 {
        return 0;
    }
    if raw < 1 << (size - 1) { raw as i32 - (1 << size) + 1 } else { raw as i32 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The standard luminance DC table of T.81 K.3.
    const DC_COUNTS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
    const DC_VALUES: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

    #[test]
    fn standard_dc_table_codes() {
        let t = HuffTable::new(&DC_COUNTS, &DC_VALUES, false).unwrap();
        // Symbol 0 is the 2-bit code 00; symbol 1 the 3-bit code 010.
        assert_eq!(t.lut[0], 2);
        assert_eq!(t.lut[0b010 << (LOOKAHEAD - 3)], 1 << 8 | 3);
        // Symbol 11 is the 9-bit code 111111110.
        assert_eq!(t.lut[0b1_1111_1110 << (LOOKAHEAD - 9)], 11 << 8 | 9);
        assert!(t.fast_ac.is_none());
    }

    #[test]
    fn oversubscribed_tables_are_refused() {
        let mut counts = [0u8; 16];
        counts[0] = 3; // three 1-bit codes
        assert!(HuffTable::new(&counts, &[1, 2, 3], false).is_err());
        assert!(HuffTable::new(&DC_COUNTS, &DC_VALUES[..11], false).is_err());
    }

    #[test]
    fn a_definition_met_again_reuses_its_table() {
        let a = HuffTable::shared(&DC_COUNTS, &DC_VALUES, false).unwrap();
        let b = HuffTable::shared(&DC_COUNTS, &DC_VALUES, false).unwrap();
        assert!(Arc::ptr_eq(&a, &b));
        // Another class, or other symbols, is another table.
        let ac = HuffTable::shared(&DC_COUNTS, &DC_VALUES, true).unwrap();
        assert!(!Arc::ptr_eq(&a, &ac) && ac.fast_ac.is_some());
        let mut other = DC_VALUES;
        other.swap(0, 1);
        let c = HuffTable::shared(&DC_COUNTS, &other, false).unwrap();
        assert!(!Arc::ptr_eq(&a, &c));
        assert_eq!(c.lut[0], 1 << 8 | 2);
        // A table pushed out of the recent ones is built again, the same.
        for i in 0..RECENT_TABLES as u8 {
            let mut v = DC_VALUES;
            v[11] = 100 + i;
            HuffTable::shared(&DC_COUNTS, &v, false).unwrap();
        }
        let d = HuffTable::shared(&DC_COUNTS, &DC_VALUES, false).unwrap();
        assert!(!Arc::ptr_eq(&a, &d));
        assert_eq!(a.lut[..], d.lut[..]);
        assert!(HuffTable::shared(&DC_COUNTS, &DC_VALUES[..11], false).is_err());
    }

    #[test]
    fn a_span_is_its_codes_taken_one_by_one() {
        use crate::encode::{AC_CHROMA_BITS, AC_CHROMA_VALS, AC_LUMA_BITS, AC_LUMA_VALS};
        // Every category up to 15 on a code of 4 bits, and an end of block.
        let mut wide_bits = [0u8; 16];
        wide_bits[3] = 16;
        let wide_vals: Vec<u8> = (0..16).collect();
        let tables = [(&AC_LUMA_BITS, &AC_LUMA_VALS[..]), (&AC_CHROMA_BITS, &AC_CHROMA_VALS[..]), (&wide_bits, &wide_vals[..])];
        for (bits, vals) in tables {
            let t = HuffTable::new(bits, vals, true).unwrap();
            let spans = t.sequential().spans.as_deref().unwrap();
            let (mut pairs, mut ends) = (0, 0);
            for (pattern, s) in spans.iter().enumerate() {
                for tail in [0u64, u64::MAX, 0x5A5A_5A5A_5A5A_5A5A] {
                    let buf = (pattern as u64) << (64 - SPAN_BITS) | tail >> SPAN_BITS;
                    // The code at `at` bits in, as T.81 reads it.
                    let code = |at: u32| {
                        let (len, sym) = t.code(((buf << at) >> 48) as u32).ok()?;
                        let size = u32::from(sym & 15);
                        let raw = if size == 0 { 0 } else { ((buf << (at + len)) >> (64 - size)) as u32 };
                        Some((len, u32::from(sym >> 4), size, extend(raw, size), sym))
                    };
                    let Some((len, run, size, value, sym)) = code(0) else {
                        // A pattern no code starts.
                        assert_eq!(s[0], 0, "{pattern:#013b}");
                        continue;
                    };
                    if s[0] == 0 {
                        assert!(sym == RUN16_SYMBOL || len + 1 > SPAN_BITS || len + size > FAST_BITS, "{pattern:#013b}");
                        continue;
                    }
                    let last = ((buf >> s[1]) & ((1u64 << s[2]) - 1)) as i32 + i32::from(i16::from_le_bytes([s[4], s[5]]));
                    if size == 0 {
                        assert_eq!((u32::from(s[0]), u32::from(s[3]), s[6]), (len, EOB_MOVE, 255));
                        continue;
                    }
                    let used = len + size;
                    if s[6] != 255 {
                        let (len2, run2, size2, value2, _) = code(used).unwrap();
                        assert_eq!((u32::from(s[6]), i32::from(s[7] as i8)), (run + 1, value), "{pattern:#013b}");
                        assert_eq!((u32::from(s[0]), u32::from(s[3]), last), (used + len2 + size2, run + run2 + 2, value2));
                        pairs += 1;
                    } else if u32::from(s[3]) >= LAST_MOVE {
                        let (len2, _, size2, _, sym2) = code(used).unwrap();
                        assert!(size2 == 0 && sym2 != RUN16_SYMBOL, "{pattern:#013b}");
                        assert_eq!((u32::from(s[0]), u32::from(s[3]), last), (used + len2, LAST_MOVE + run + 1, value));
                        ends += 1;
                    } else {
                        assert_eq!((u32::from(s[0]), u32::from(s[3]), last), (used, run + 1, value), "{pattern:#013b}");
                    }
                }
            }
            assert!(pairs > 100 && ends > 20, "{pairs} pairs, {ends} ends");
        }
    }

    #[test]
    fn extend_matches_the_spec() {
        assert_eq!(extend(0, 1), -1);
        assert_eq!(extend(1, 1), 1);
        assert_eq!(extend(0b011, 3), -4);
        assert_eq!(extend(0b100, 3), 4);
        assert_eq!(extend(0, 0), 0);
    }
    #[test]
    fn fast_entries_match_a_walk_over_the_patterns() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let (tables, mut built) = (if cfg!(miri) { 20 } else { 3000 }, 0);
        for _ in 0..tables {
            // A random table: per length, a count the codes of that length
            // leave room for, keeping one code free so no code is all ones.
            let mut counts = [0u8; 16];
            let (mut room, mut total) = (2u64, 0usize);
            for count in counts.iter_mut() {
                let most = (room - 1).min(255 - total as u64).min(40);
                let n = if most == 0 { 0 } else { next() % (most + 1) };
                *count = n as u8;
                total += n as usize;
                room = (room - n) * 2;
            }
            if total == 0 {
                continue;
            }
            let symbols: Vec<u8> = (0..total).map(|_| next() as u8).collect();
            let t = HuffTable::new(&counts, &symbols, true).unwrap();
            built += 1;
            let fast = t.fast_ac.as_deref().unwrap();
            for (pattern, &e) in t.lut.iter().enumerate() {
                let len = u32::from(e & 63);
                let sym = (e >> 8) as u8;
                let (run, size) = (u32::from(sym >> 4), u32::from(sym & 15));
                let want = if len != 0 && size == 0 && run < 15 {
                    (run << 8 | (len + run)) as i32
                } else if len == 0 || size == 0 || len + size > LOOKAHEAD {
                    0
                } else {
                    let raw = (pattern as u32 >> (LOOKAHEAD - len - size)) & ((1 << size) - 1);
                    extend(raw, size) << 16 | (run << 8) as i32 | (len + size) as i32
                };
                assert_eq!(fast[pattern], want, "pattern {pattern:b} counts {counts:?}");
            }
        }
        assert!(3 * built > 2 * tables, "{built} of {tables} tables");
    }

}
