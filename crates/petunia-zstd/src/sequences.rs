// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The sequences section of a compressed block and its execution (RFC 8878
//! sections 3.1.1.3.2 to 3.1.1.5).
//!
//! Each decoding table stores, per state, the FSE transition together with
//! what the state's code means (a baseline and a count of extra bits), so a
//! sequence takes no separate code lookup. Sequences are executed as soon as
//! they are decoded, straight into the output.

use crate::Error;
use crate::bits::Backward;
use crate::copy::{self, Output};
use crate::fse::{self, Cell};

/// The literal length distribution of predefined mode, at accuracy log 6.
pub(crate) const LL_DEFAULT: [i16; 36] = [
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1,
];

/// The match length distribution of predefined mode, at accuracy log 6.
pub(crate) const ML_DEFAULT: [i16; 53] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];

/// The offset code distribution of predefined mode, at accuracy log 5.
pub(crate) const OF_DEFAULT: [i16; 29] = [
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
];

/// Literal length codes 16 to 35, as (baseline, extra bits).
const LL_CODES: [(u32, u8); 20] = [
    (16, 1), (18, 1), (20, 1), (22, 1), (24, 2), (28, 2), (32, 3), (40, 3), (48, 4), (64, 6),
    (128, 7), (256, 8), (512, 9), (1024, 10), (2048, 11), (4096, 12), (8192, 13), (16384, 14), (32768, 15),
    (65536, 16),
];

/// Match length codes 32 to 52, as (baseline, extra bits).
const ML_CODES: [(u32, u8); 21] = [
    (35, 1), (37, 1), (39, 1), (41, 1), (43, 2), (47, 2), (51, 3), (59, 3), (67, 4), (83, 4),
    (99, 5), (131, 7), (259, 8), (515, 9), (1027, 10), (2051, 11), (4099, 12), (8195, 13), (16387, 14),
    (32771, 15), (65539, 16),
];

fn ll_code(c: u8) -> (u32, u8) {
    if c < 16 { (u32::from(c), 0) } else { LL_CODES[usize::from(c) - 16] }
}

fn ml_code(c: u8) -> (u32, u8) {
    if c < 32 { (u32::from(c) + 3, 0) } else { ML_CODES[usize::from(c) - 32] }
}

/// An offset code is `1 << code` plus `code` extra bits.
fn of_code(c: u8) -> (u32, u8) {
    (1u32 << c, c)
}

/// One of the three symbol types.
#[derive(Clone, Copy)]
struct Kind {
    max_log: u8,
    max_symbol: usize,
    code: fn(u8) -> (u32, u8),
}

const LL: Kind = Kind { max_log: 9, max_symbol: 35, code: ll_code };
// The format allows offset codes up to 31, which the reference decoder takes.
const OF: Kind = Kind { max_log: 8, max_symbol: 31, code: of_code };
const ML: Kind = Kind { max_log: 9, max_symbol: 52, code: ml_code };

/// One state, holding the transition (`next` plus `nb` bits gives the next
/// state) and the meaning (`base` plus `add` extra bits gives the value).
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Entry {
    base: u32,
    next: u16,
    nb: u8,
    add: u8,
}

/// The most states a table has, at accuracy log 9.
const STATES: usize = 512;

/// The mask that bounds a state number to the arrays.
const MASK: usize = STATES - 1;

/// The literal length, offset and match length tables, in that order, in one
/// allocation, so the decode loop reaches all three from one base address.
///
/// Where the tables are [`WHOLE`], a table of `1 << log` states is repeated
/// through its whole array, so a state number masked to the array reads what
/// masking it to the table would. An RLE table is one state that repeats its
/// code and reads no bits.
type Tables = [[Entry; STATES]; 3];

/// Whether a table is repeated through its whole array and its states are
/// looked up checked, as everywhere but x86-64, which writes a table's own
/// `1 << log` states alone and looks them up unchecked. Each form measured
/// the faster where it is used: by 3 to 13% on an Arm core, and by 2 to 8%
/// on x86-64. `--cfg petunia_force_scalar` takes the whole form there too, so
/// both run on one machine.
const WHOLE: bool = cfg!(any(not(target_arch = "x86_64"), petunia_force_scalar));

/// Fill `t` from the FSE cells of a table of `1 << log` states.
fn build(t: &mut [Entry; STATES], cells: &[Cell], log: u8, code: fn(u8) -> (u32, u8)) {
    for (e, c) in t.iter_mut().zip(cells) {
        let (base, add) = code(c.symbol);
        *e = Entry { base, next: c.base, nb: c.nb, add };
    }
    if WHOLE {
        repeat(t, log);
    }
}

/// Repeat the first `1 << log` states through the whole array.
fn repeat(t: &mut [Entry; STATES], log: u8) {
    let mut done = 1usize << log;
    while done < STATES {
        t.copy_within(..done, done);
        done *= 2;
    }
}

/// The sequence decoding state a frame carries from block to block.
pub(crate) struct Sequences {
    tables: Box<Tables>,
    logs: [u8; 3],
    defined: [bool; 3],
    cells: Vec<Cell>,
    /// The three most recent offsets, most recent first.
    pub rep: [usize; 3],
}

/// The predefined distributions' accuracy logs.
const PREDEFINED_LOGS: [u8; 3] = [6, 5, 6];

/// The predefined sequence tables, built once per process.
fn predefined_tables() -> &'static Tables {
    static PREDEFINED: std::sync::OnceLock<Box<Tables>> = std::sync::OnceLock::new();
    PREDEFINED.get_or_init(|| {
        let mut cells = Vec::new();
        let mut predefined = Box::new([[Entry::default(); STATES]; 3]);
        let sources = [(&LL_DEFAULT[..], LL), (&OF_DEFAULT[..], OF), (&ML_DEFAULT[..], ML)];
        for ((t, (probs, kind)), log) in predefined.iter_mut().zip(sources).zip(PREDEFINED_LOGS) {
            fse::build(probs, log, &mut cells).expect("the predefined distributions are valid");
            build(t, &cells, log, kind.code);
        }
        predefined
    })
}

impl Sequences {
    pub(crate) fn new() -> Self {
        Sequences {
            tables: Box::new([[Entry::default(); STATES]; 3]),
            logs: [0; 3],
            defined: [false; 3],
            cells: Vec::new(),
            rep: [1, 4, 8],
        }
    }

    /// Forget the previous frame's tables and offsets.
    pub(crate) fn reset(&mut self) {
        self.defined = [false; 3];
        self.rep = [1, 4, 8];
    }

    /// Update one table for its mode from the start of `src`, returning the
    /// bytes its description took.
    fn update(&mut self, which: usize, mode: u8, src: &[u8]) -> Result<usize, Error> {
        let kind = [LL, OF, ML][which];
        let table = &mut self.tables[which];
        let used = match mode {
            0 => {
                let log = PREDEFINED_LOGS[which];
                // The states the table has: all of the array where it is
                // repeated.
                let n = if WHOLE { STATES } else { 1usize << log };
                table[..n].copy_from_slice(&predefined_tables()[which][..n]);
                self.logs[which] = log;
                0
            }
            1 => {
                let &s = src.first().ok_or(Error::Truncated("RLE sequence table"))?;
                if usize::from(s) > kind.max_symbol {
                    return Err(Error::Corrupt("RLE sequence code out of range"));
                }
                let (base, add) = (kind.code)(s);
                table[0] = Entry { base, add, ..Entry::default() };
                if WHOLE {
                    repeat(table, 0);
                }
                self.logs[which] = 0;
                1
            }
            2 => {
                let (dist, used) = fse::read_distribution(src, kind.max_log, kind.max_symbol)?;
                fse::build(&dist.probs[..dist.symbols], dist.log, &mut self.cells)?;
                build(table, &self.cells, dist.log, kind.code);
                self.logs[which] = dist.log;
                used
            }
            _ => {
                if !self.defined[which] {
                    return Err(Error::Corrupt("repeat mode with no earlier sequence table in the frame"));
                }
                0
            }
        };
        self.defined[which] = true;
        Ok(used)
    }

    /// Decode the sequences section in `src` and execute it, writing the block
    /// to `out[*pos..]` and advancing `*pos`. `lits` holds `lit_len` literals
    /// and the copy slack.
    pub(crate) fn execute<T: Copy>(
        &mut self,
        src: &[u8],
        lits: &[u8],
        lit_len: usize,
        out: &mut [T],
        pos: &mut usize,
    ) -> Result<(), Error>
    where
        [T]: Output,
    {
        let &b0 = src.first().ok_or(Error::Truncated("sequences section header"))?;
        let (count, head) = match b0 {
            0 => {
                // No sequences: the block is its literals, the tables stay.
                if src.len() != 1 {
                    return Err(Error::Corrupt("bytes after an empty sequences section"));
                }
                return put_rest(out, pos, lits, 0, lit_len);
            }
            1..=127 => (usize::from(b0), 1),
            128..=254 => {
                let &b1 = src.get(1).ok_or(Error::Truncated("sequences section header"))?;
                (((usize::from(b0) - 128) << 8) + usize::from(b1), 2)
            }
            255 => {
                let b = src.get(1..3).ok_or(Error::Truncated("sequences section header"))?;
                (usize::from(b[0]) + (usize::from(b[1]) << 8) + 0x7F00, 3)
            }
        };
        let &modes = src.get(head).ok_or(Error::Truncated("sequences section header"))?;
        if modes & 3 != 0 {
            return Err(Error::Corrupt("reserved sequence mode bits set"));
        }
        let mut at = head + 1;
        for (which, shift) in [(0, 6), (1, 4), (2, 2)] {
            at += self.update(which, (modes >> shift) & 3, &src[at..])?;
        }
        let stream = src.get(at..).ok_or(Error::Truncated("sequence bitstream"))?;
        let mut pad = [0u8; 8];
        let mut br = Backward::new(stream, &mut pad)?;
        self.run(&mut br, count, lits, lit_len, out, pos)
    }

    /// Decode `count` sequences from `br` and execute each as it comes.
    ///
    /// The bitstream is checked once, at the end. A corrupt one reads zeros
    /// or unspecified bits until then, and every length and offset it yields
    /// is checked before it is used.
    #[inline(always)]
    fn run<T: Copy>(
        &mut self,
        br: &mut Backward<'_>,
        count: usize,
        lits: &[u8],
        lit_len: usize,
        out: &mut [T],
        pos: &mut usize,
    ) -> Result<(), Error>
    where
        [T]: Output,
    {
        #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
        if std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("bmi2") {
            // SAFETY: the CPU has BMI1 and BMI2, checked above.
            #[allow(unsafe_code)]
            return unsafe { self.run_bmi(br, count, lits, lit_len, out, pos) };
        }
        self.run_body(br, count, lits, lit_len, out, pos)
    }

    /// [`Sequences::run`] compiled for BMI1 and BMI2, whose shifts take their
    /// count from any register and leave the flags alone, as the bit reads
    /// want.
    ///
    /// # Safety
    ///
    /// The CPU must support BMI1 and BMI2.
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    #[target_feature(enable = "bmi1,bmi2")]
    #[allow(unsafe_code)]
    unsafe fn run_bmi<T: Copy>(
        &mut self,
        br: &mut Backward<'_>,
        count: usize,
        lits: &[u8],
        lit_len: usize,
        out: &mut [T],
        pos: &mut usize,
    ) -> Result<(), Error>
    where
        [T]: Output,
    {
        self.run_body(br, count, lits, lit_len, out, pos)
    }

    #[inline(always)]
    fn run_body<T: Copy>(
        &mut self,
        br: &mut Backward<'_>,
        count: usize,
        lits: &[u8],
        lit_len: usize,
        out: &mut [T],
        pos: &mut usize,
    ) -> Result<(), Error>
    where
        [T]: Output,
    {
        let t: &Tables = &self.tables;
        let [ll_log, of_log, ml_log] = self.logs;
        // The reader and the recent offsets live in locals for the loop, so
        // they stay in registers rather than going back to memory every
        // sequence; they are written back once at the end.
        let mut reader = *br;
        let br = &mut reader;
        let mut rep = self.rep;
        // Each state is carried as its number, and its entry loaded where it
        // is used: three entries kept whole would hold twelve values across
        // the copies.
        let mut ll_state = br.read(u32::from(ll_log)) as usize & MASK;
        let mut of_state = br.read(u32::from(of_log)) as usize & MASK;
        let mut ml_state = br.read(u32::from(ml_log)) as usize & MASK;
        let mut lit_pos = 0usize;
        let mut at = *pos;
        // A sequence that ends this far before the end of `out` copies in
        // whole words.
        let fast_end = out.len().saturating_sub(copy::ROOM);
        assert!(lit_len + copy::LITERAL_ROOM <= lits.len(), "the literal buffer has its slack");
        for left in (0..count).rev() {
            // A reload leaves at least 57 bits: enough for the offset (up to
            // 31 extra bits) and the match length (up to 16).
            br.reload();
            let (ll_e, of_e, ml_e) = if WHOLE {
                (t[0][ll_state], t[1][of_state], t[2][ml_state])
            } else {
                // SAFETY: every state starts from `br.read(log)`, below
                // `1 << log` and so `STATES`, and `step` gives
                // `e.next + br.read(e.nb)`, below `1 << log` too by
                // `fse::build` (and 0 in an RLE table).
                #[allow(unsafe_code)]
                unsafe {
                    (*t[0].get_unchecked(ll_state), *t[1].get_unchecked(of_state), *t[2].get_unchecked(ml_state))
                }
            };
            let ov = of_e.base as usize + br.read(u32::from(of_e.add)) as usize;
            let mut mlen = ml_e.base as usize;
            if ml_e.add != 0 {
                mlen += br.read(u32::from(ml_e.add)) as usize;
            }
            // The literal length (up to 16) and the three state steps (at most
            // 26) still fit unless the extra bits so far were long.
            if u32::from(of_e.add) + u32::from(ml_e.add) + u32::from(ll_e.add) >= 31 {
                br.reload();
            }
            let mut llen = ll_e.base as usize;
            if ll_e.add != 0 {
                llen += br.read(u32::from(ll_e.add)) as usize;
            }
            if left != 0 {
                ll_state = step(br, ll_e);
                ml_state = step(br, ml_e);
                of_state = step(br, of_e);
            }
            #[cfg(not(target_arch = "x86_64"))]
            let offset = resolve(&mut rep, ov, llen);
            #[cfg(target_arch = "x86_64")]
            let offset = resolve_in_memory(&mut rep, ov, llen);

            let lit_end = lit_pos + llen;
            let mat = at + llen;
            let end = mat + mlen;
            if lit_end > lit_len {
                return Err(Error::Corrupt("sequence takes more literals than the block holds"));
            }
            if offset.wrapping_sub(1) >= mat {
                return Err(Error::Corrupt("match offset before the start of the frame"));
            }
            if end <= fast_end {
                // SAFETY: `end` leaves ROOM before the end of `out`, the
                // literals end LITERAL_ROOM before the end of `lits`, the
                // offset reaches no further back than the frame's start, a
                // match length is at least 3, and the frame has written
                // everything before `at`.
                #[allow(unsafe_code)]
                unsafe {
                    copy::sequence(out, at, lits, lit_pos, llen, offset, mlen);
                }
            } else {
                if end > out.len() {
                    return Err(Error::TargetTooSmall);
                }
                out[at..mat].put(&lits[lit_pos..lit_end]);
                copy::matched_exact(out, mat, offset, mlen);
            }
            lit_pos = lit_end;
            at = end;
        }
        if br.bits_left() != 0 {
            return Err(Error::Corrupt("sequence bitstream not consumed exactly"));
        }
        self.rep = rep;
        *pos = at;
        put_rest(out, pos, lits, lit_pos, lit_len)
    }
}

/// The number of the state after `e`, below the table's size since the
/// tables are built from valid distributions.
#[inline(always)]
fn step(br: &mut Backward<'_>, e: Entry) -> usize {
    usize::from(e.next) + br.read(u32::from(e.nb)) as usize
}

/// The offset of a sequence, updating the recent offsets.
///
/// Values above 3 are new offsets. Values 1 to 3 pick a recent offset, shifted
/// by one when the literal length is 0, where the last choice is the most
/// recent offset minus one and counts as a new offset. A 0 result is corrupt
/// and left for the caller to refuse. Each case names its slots, so the
/// offsets stay in registers.
#[cfg(any(test, not(target_arch = "x86_64")))]
#[inline(always)]
fn resolve(rep: &mut [usize; 3], ov: usize, llen: usize) -> usize {
    let [r0, r1, r2] = *rep;
    let (o, next) = if ov > 3 {
        (ov - 3, [ov - 3, r0, r1])
    } else {
        match ov - 1 + usize::from(llen == 0) {
            0 => (r0, [r0, r1, r2]),
            1 => (r1, [r1, r0, r2]),
            2 => (r2, [r2, r0, r1]),
            _ => (r0.wrapping_sub(1), [r0.wrapping_sub(1), r0, r1]),
        }
    };
    *rep = next;
    o
}

/// [`resolve`] for x86-64, whose registers the decode loop needs for more
/// than the recent offsets. Picking one by its index keeps them in memory.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn resolve_in_memory(rep: &mut [usize; 3], ov: usize, llen: usize) -> usize {
    if ov > 3 {
        let o = ov - 3;
        *rep = [o, rep[0], rep[1]];
        return o;
    }
    let idx = ov - 1 + usize::from(llen == 0);
    let o = if idx == 3 { rep[0].wrapping_sub(1) } else { rep[idx] };
    match idx {
        0 => {}
        1 => *rep = [o, rep[0], rep[2]],
        _ => *rep = [o, rep[0], rep[1]],
    }
    o
}

/// Append the literals the sequences left, exactly, since a block's last
/// write bounds how far past the content a frame may write.
fn put_rest<T: Copy>(out: &mut [T], pos: &mut usize, lits: &[u8], from: usize, lit_len: usize) -> Result<(), Error>
where
    [T]: Output,
{
    let n = lit_len - from;
    out.get_mut(*pos..*pos + n).ok_or(Error::TargetTooSmall)?.put(&lits[from..lit_len]);
    *pos += n;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    type Resolve = fn(&mut [usize; 3], usize, usize) -> usize;

    /// Both ways of resolving an offset, where both are built.
    fn resolvers() -> Vec<Resolve> {
        #[cfg(target_arch = "x86_64")]
        return vec![resolve, resolve_in_memory];
        #[cfg(not(target_arch = "x86_64"))]
        vec![resolve]
    }

    #[test]
    fn repeat_offsets_follow_the_first_rows_of_table_18() {
        for resolve in resolvers() {
            // The rows of RFC 8878 table 18 up to its first literal length of
            // 0; the later rows of that table are not consistent with the text.
            let mut rep = [1, 4, 8];
            for (ov, llen, o, want) in [
                (1114, 11, 1111, [1111, 1, 4]),
                (1, 22, 1111, [1111, 1, 4]),
                (2225, 22, 2222, [2222, 1111, 1]),
                (1114, 111, 1111, [1111, 2222, 1111]),
                (3336, 33, 3333, [3333, 1111, 2222]),
                (2, 22, 1111, [1111, 3333, 2222]),
                (3, 33, 2222, [2222, 1111, 3333]),
            ] {
                assert_eq!(resolve(&mut rep, ov, llen), o);
                assert_eq!(rep, want);
            }
            // Literal length 0: 1 picks the second, 3 the first minus one.
            let mut rep = [2222, 1111, 3333];
            assert_eq!(resolve(&mut rep, 1, 0), 1111);
            assert_eq!(rep, [1111, 2222, 3333]);
            assert_eq!(resolve(&mut rep, 3, 0), 1110);
            assert_eq!(rep, [1110, 1111, 2222]);
        }
    }

    #[test]
    fn code_tables_reach_the_documented_ranges() {
        assert_eq!(ll_code(35), (65536, 16));
        assert_eq!(ml_code(0), (3, 0));
        assert_eq!(ml_code(52), (65539, 16));
        assert_eq!(of_code(0), (1, 0));
        assert_eq!(of_code(22), (1 << 22, 22));
    }
}
