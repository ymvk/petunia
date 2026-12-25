// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! FSE distributions and decoding tables (RFC 8878 section 4.1).

use crate::Error;
use crate::bits::Forward;

/// One decoding-table cell. The cell decodes `symbol`; the next state is
/// `base` plus `nb` bits from the stream.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct Cell {
    pub symbol: u8,
    pub nb: u8,
    pub base: u16,
}

/// A normalised distribution, being `probs[..symbols]` on a scale of
/// `1 << log`, with -1 for a "less than 1" probability.
pub(crate) struct Distribution {
    pub probs: [i16; 64],
    pub symbols: usize,
    pub log: u8,
}

/// Read a distribution from the start of `src`, returning it and the bytes it
/// took.
///
/// `max_log` and `max_symbol` are the context's limits on the accuracy log and
/// on the largest symbol.
pub(crate) fn read_distribution(src: &[u8], max_log: u8, max_symbol: usize) -> Result<(Distribution, usize), Error> {
    let mut br = Forward::new(src);
    let log = br.read(4) as u8 + 5;
    if log > max_log {
        return Err(Error::Corrupt("FSE accuracy log over the context's limit"));
    }
    let mut d = Distribution { probs: [0; 64], symbols: 0, log };
    // The points still to hand out. A field holds a probability plus one, so
    // one of `points + 2` values.
    let mut points = 1i32 << log;
    let mut sym = 0usize;
    while points > 0 {
        if sym > max_symbol {
            return Err(Error::Corrupt("FSE distribution has too many symbols"));
        }
        // `bits` bits tell more values apart than there are. As many of the
        // lowest as that is too many do without the top bit, and the values
        // whose top bit is set come after a gap as wide.
        let bits = (points + 1).ilog2() + 1;
        let top = 1i32 << (bits - 1);
        let gap = (1i32 << bits) - (points + 2);
        let word = br.word();
        let v = word as i32 & ((1i32 << bits) - 1);
        let low = v & (top - 1);
        let short = low < gap;
        let long = v - if v >= top { gap } else { 0 };
        let value = core::hint::select_unpredictable(short, low, long);
        let taken = bits - u32::from(short);
        br.skip(taken);
        let prob = value - 1;
        d.probs[sym & 63] = prob as i16;
        sym += 1;
        points -= prob.abs();
        if prob == 0 {
            // Each 2-bit flag adds that many zero probabilities; 3 means
            // another flag follows.
            loop {
                let more = br.read(2) as usize;
                if sym + more > max_symbol + 1 {
                    return Err(Error::Corrupt("FSE distribution has too many symbols"));
                }
                sym += more;
                if more != 3 {
                    break;
                }
            }
        }
        if points < 0 {
            return Err(Error::Corrupt("FSE probabilities exceed the table"));
        }
    }
    let used = br.bytes_used();
    if used > src.len() {
        return Err(Error::Truncated("FSE table description"));
    }
    d.symbols = sym;
    Ok((d, used))
}

/// Build the decoding table of `probs` (summing to `1 << log`, a -1 counting
/// as 1) into `table`.
pub(crate) fn build(probs: &[i16], log: u8, table: &mut Vec<Cell>) -> Result<(), Error> {
    let size = 1usize << log;
    table.clear();
    table.resize(size, Cell::default());
    // Per symbol, the next state number its cells take, in natural order.
    let mut next = [0u16; 256];
    // "Less than 1" symbols take one cell each from the top down.
    let mut high = size - 1;
    for (s, &p) in probs.iter().enumerate() {
        if p == -1 {
            table[high].symbol = s as u8;
            high = high.wrapping_sub(1);
            next[s] = 1;
        } else {
            next[s] = p.max(0) as u16;
        }
    }
    let step = (size >> 1) + (size >> 3) + 3;
    let mask = size - 1;
    let mut pos = 0usize;
    for (s, &p) in probs.iter().enumerate() {
        for _ in 0..p.max(0) {
            table[pos].symbol = s as u8;
            pos = (pos + step) & mask;
            while pos > high {
                pos = (pos + step) & mask;
            }
        }
    }
    if pos != 0 {
        return Err(Error::Corrupt("FSE distribution does not spread over the table"));
    }
    for cell in table.iter_mut() {
        let state = next[usize::from(cell.symbol)];
        next[usize::from(cell.symbol)] += 1;
        let nb = u32::from(log) - (15 - state.leading_zeros());
        cell.nb = nb as u8;
        cell.base = ((u32::from(state) << nb) - size as u32) as u16;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// RFC 8878 Appendix A, as (symbol, bits, base) per state.
    pub(crate) const LL_APPENDIX: [(u8, u8, u16); 64] = [
        (0, 4, 0), (0, 4, 16), (1, 5, 32), (3, 5, 0), (4, 5, 0), (6, 5, 0), (7, 5, 0), (9, 5, 0),
        (10, 5, 0), (12, 5, 0), (14, 6, 0), (16, 5, 0), (18, 5, 0), (19, 5, 0), (21, 5, 0), (22, 5, 0),
        (24, 5, 0), (25, 5, 32), (26, 5, 0), (27, 6, 0), (29, 6, 0), (31, 6, 0), (0, 4, 32), (1, 4, 0),
        (2, 5, 0), (4, 5, 32), (5, 5, 0), (7, 5, 32), (8, 5, 0), (10, 5, 32), (11, 5, 0), (13, 6, 0),
        (16, 5, 32), (17, 5, 0), (19, 5, 32), (20, 5, 0), (22, 5, 32), (23, 5, 0), (25, 4, 0), (25, 4, 16),
        (26, 5, 32), (28, 6, 0), (30, 6, 0), (0, 4, 48), (1, 4, 16), (2, 5, 32), (3, 5, 32), (5, 5, 32),
        (6, 5, 32), (8, 5, 32), (9, 5, 32), (11, 5, 32), (12, 5, 32), (15, 6, 0), (17, 5, 32), (18, 5, 32),
        (20, 5, 32), (21, 5, 32), (23, 5, 32), (24, 5, 32), (35, 6, 0), (34, 6, 0), (33, 6, 0), (32, 6, 0),
    ];
    pub(crate) const ML_APPENDIX: [(u8, u8, u16); 64] = [
        (0, 6, 0), (1, 4, 0), (2, 5, 32), (3, 5, 0), (5, 5, 0), (6, 5, 0), (8, 5, 0), (10, 6, 0),
        (13, 6, 0), (16, 6, 0), (19, 6, 0), (22, 6, 0), (25, 6, 0), (28, 6, 0), (31, 6, 0), (33, 6, 0),
        (35, 6, 0), (37, 6, 0), (39, 6, 0), (41, 6, 0), (43, 6, 0), (45, 6, 0), (1, 4, 16), (2, 4, 0),
        (3, 5, 32), (4, 5, 0), (6, 5, 32), (7, 5, 0), (9, 6, 0), (12, 6, 0), (15, 6, 0), (18, 6, 0),
        (21, 6, 0), (24, 6, 0), (27, 6, 0), (30, 6, 0), (32, 6, 0), (34, 6, 0), (36, 6, 0), (38, 6, 0),
        (40, 6, 0), (42, 6, 0), (44, 6, 0), (1, 4, 32), (1, 4, 48), (2, 4, 16), (4, 5, 32), (5, 5, 32),
        (7, 5, 32), (8, 5, 32), (11, 6, 0), (14, 6, 0), (17, 6, 0), (20, 6, 0), (23, 6, 0), (26, 6, 0),
        (29, 6, 0), (52, 6, 0), (51, 6, 0), (50, 6, 0), (49, 6, 0), (48, 6, 0), (47, 6, 0), (46, 6, 0),
    ];
    pub(crate) const OF_APPENDIX: [(u8, u8, u16); 32] = [
        (0, 5, 0), (6, 4, 0), (9, 5, 0), (15, 5, 0), (21, 5, 0), (3, 5, 0), (7, 4, 0), (12, 5, 0),
        (18, 5, 0), (23, 5, 0), (5, 5, 0), (8, 4, 0), (14, 5, 0), (20, 5, 0), (2, 5, 0), (7, 4, 16),
        (11, 5, 0), (17, 5, 0), (22, 5, 0), (4, 5, 0), (8, 4, 16), (13, 5, 0), (19, 5, 0), (1, 5, 0),
        (6, 4, 16), (10, 5, 0), (16, 5, 0), (28, 5, 0), (27, 5, 0), (26, 5, 0), (25, 5, 0), (24, 5, 0),
    ];

    fn check(probs: &[i16], log: u8, want: &[(u8, u8, u16)]) {
        let mut t = Vec::new();
        build(probs, log, &mut t).unwrap();
        let got: Vec<(u8, u8, u16)> = t.iter().map(|c| (c.symbol, c.nb, c.base)).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn predefined_tables_match_appendix_a() {
        check(&crate::tables::LL_DEFAULT, 6, &LL_APPENDIX);
        check(&crate::tables::ML_DEFAULT, 6, &ML_APPENDIX);
        check(&crate::tables::OF_DEFAULT, 5, &OF_APPENDIX);
    }

    #[test]
    fn baselines_match_the_section_4_1_1_example() {
        // A probability of 5 at accuracy log 7: its states, in natural order,
        // take 5, 5, 5, 4, 4 bits from baselines 32, 64, 96, 0, 16.
        let mut probs = [0i16; 2];
        probs[0] = 5;
        probs[1] = 123;
        let mut t = Vec::new();
        build(&probs, 7, &mut t).unwrap();
        let cells: Vec<(u8, u16)> = t.iter().filter(|c| c.symbol == 0).map(|c| (c.nb, c.base)).collect();
        assert_eq!(cells, [(5, 32), (5, 64), (5, 96), (4, 0), (4, 16)]);
    }

    #[test]
    fn reads_a_distribution_back() {
        // Accuracy log 5 (low nibble 0), then probabilities 31 and 1, written
        // as values 32 and 2. With 33 points remaining the field is 6 bits and
        // values from 30 up take all 6, a value at or above 32 stored as
        // value + 30, so 32 is written as 62. That leaves 2 points, a 2-bit
        // field whose values from 1 up take both bits and are stored as
        // value + 1, so 2 is written as 3.
        let bits: u64 = (62 << 4) | (3 << 10);
        let src = bits.to_le_bytes();
        let (d, used) = read_distribution(&src, 9, 35).unwrap();
        assert_eq!((d.log, d.symbols, used), (5, 2, 2));
        assert_eq!(&d.probs[..2], &[31, 1]);
    }
}
