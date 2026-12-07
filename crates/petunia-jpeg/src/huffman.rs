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

use std::cell::RefCell;
use std::sync::Arc;

use crate::Error;
use crate::bits::Window;

/// Bits every lookup peeks.
pub(crate) const LOOKAHEAD: u32 = 11;

const LUT: usize = 1 << LOOKAHEAD;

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
    /// Largest code of each length, or -1 when the length has none.
    maxcode: [i32; 17],
    /// Per length, the index into `values` of a code minus the code.
    offset: [i32; 17],
    values: [u8; 256],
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
        let fast_ac = ac.then(|| {
            let mut fast = Box::new([0i32; LUT]);
            for (pattern, &e) in lut.iter().enumerate() {
                let len = u32::from(e & 63);
                if len == 0 {
                    continue;
                }
                let sym = (e >> 8) as u8;
                let (run, size) = (u32::from(sym >> 4), u32::from(sym & 15));
                if size == 0 || len + size > LOOKAHEAD {
                    continue;
                }
                let raw = (pattern as u32 >> (LOOKAHEAD - len - size)) & ((1 << size) - 1);
                let value = extend(raw, size);
                fast[pattern] = value << 16 | (run << 8) as i32 | (len + size) as i32;
            }
            fast
        });
        Ok(HuffTable { lut, fast_ac, maxcode, offset, values })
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
    fn extend_matches_the_spec() {
        assert_eq!(extend(0, 1), -1);
        assert_eq!(extend(1, 1), 1);
        assert_eq!(extend(0b011, 3), -4);
        assert_eq!(extend(0b100, 3), 4);
        assert_eq!(extend(0, 0), 0);
    }
}
