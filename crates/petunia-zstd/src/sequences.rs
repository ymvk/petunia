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
//! Sequences are executed as soon as they are decoded, straight into the
//! output. The tables they are decoded through are those of [`crate::tables`].

use crate::Error;
use crate::bits::Backward;
use crate::copy::{self, Output};
use crate::fse;
use crate::tables::{
    self, Aligned, FIRST_LONG, LL, LL_DEFAULT, ML, ML_DEFAULT, OF, OF_DEFAULT, ROWS, Row, START, Tables,
};

/// The sequence decoding state a frame carries from block to block.
pub(crate) struct Sequences {
    tables: Box<Aligned<Tables>>,
    logs: [u8; 3],
    /// Which tables have few codes from [`FIRST_LONG`] on: a table of lengths
    /// is then better plain, and few matches reach far back.
    few: [bool; 3],
    /// Which tables of lengths are plain, as [`tables::build`] says.
    plain: [bool; 3],
    /// Whether an offset may take 31 extra bits.
    huge: bool,
    defined: [bool; 3],
    /// The three most recent offsets, most recent first.
    pub rep: [usize; 3],
}

/// How a block describes a table.
enum Table {
    Predefined,
    One(u8),
    Read(fse::Distribution),
    Kept,
}

/// The predefined distributions, and their accuracy logs.
const PREDEFINED: [&[i16]; 3] = [&LL_DEFAULT, &OF_DEFAULT, &ML_DEFAULT];
const PREDEFINED_LOGS: [u8; 3] = [6, 5, 6];

impl Sequences {
    pub(crate) fn new() -> Self {
        Sequences {
            tables: Box::new(Aligned([0; ROWS])),
            logs: [0; 3],
            few: [false; 3],
            plain: [false; 3],
            huge: false,
            defined: [false; 3],
            rep: [1, 4, 8],
        }
    }

    /// Forget the previous frame's tables and offsets.
    pub(crate) fn reset(&mut self) {
        self.defined = [false; 3];
        self.rep = [1, 4, 8];
    }

    /// Read one table's description from the start of `src`, and the bytes it
    /// took.
    fn describe(&self, which: usize, mode: u8, src: &[u8]) -> Result<(Table, usize), Error> {
        let kind = [LL, OF, ML][which];
        Ok(match mode {
            0 => (Table::Predefined, 0),
            1 => {
                let &code = src.first().ok_or(Error::Truncated("RLE sequence table"))?;
                if usize::from(code) > kind.max_symbol {
                    return Err(Error::Corrupt("RLE sequence code out of range"));
                }
                (Table::One(code), 1)
            }
            2 => {
                let (dist, used) = fse::read_distribution(src, kind.max_log, kind.max_symbol)?;
                (Table::Read(dist), used)
            }
            _ => {
                if !self.defined[which] {
                    return Err(Error::Corrupt("repeat mode with no earlier sequence table in the frame"));
                }
                (Table::Kept, 0)
            }
        })
    }

    /// Whether few states of a table have codes from [`FIRST_LONG`] on.
    fn few(&self, which: usize, table: &Table) -> bool {
        match table {
            Table::Predefined => tables::few_long(which, PREDEFINED[which], PREDEFINED_LOGS[which]),
            &Table::One(code) => usize::from(code) < FIRST_LONG[which],
            Table::Read(d) => tables::few_long(which, &d.probs[..d.symbols], d.log),
            Table::Kept => self.few[which],
        }
    }

    /// Fill one table as described.
    fn set(&mut self, which: usize, table: &Table, plain: bool) -> Result<(), Error> {
        let t = &mut self.tables.0;
        match table {
            Table::Predefined => {
                tables::build(t, which, PREDEFINED[which], PREDEFINED_LOGS[which], plain)?;
                self.logs[which] = PREDEFINED_LOGS[which];
                self.huge = self.huge && which != 1;
            }
            &Table::One(code) => {
                t[START[which]] = tables::single(which, plain, code);
                self.logs[which] = 0;
                if which == 1 {
                    self.huge = code == 31;
                }
            }
            Table::Read(d) => {
                tables::build(t, which, &d.probs[..d.symbols], d.log, plain)?;
                self.logs[which] = d.log;
                if which == 1 {
                    self.huge = d.symbols == 32;
                }
            }
            Table::Kept => {
                if self.plain[which] != plain {
                    tables::recast(&mut t[START[which]..][..1 << self.logs[which]], which, plain);
                }
            }
        }
        self.plain[which] = plain;
        self.defined[which] = true;
        Ok(())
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
        let (ll, used) = self.describe(0, modes >> 6, &src[at..])?;
        at += used;
        let (of, used) = self.describe(1, modes >> 4 & 3, &src[at..])?;
        at += used;
        let (ml, used) = self.describe(2, modes >> 2 & 3, &src[at..])?;
        at += used;
        self.few = [self.few(0, &ll), self.few(1, &of), self.few(2, &ml)];
        let both = self.few[0] && self.few[2];
        let plain = |few: bool| if tables::TOGETHER { both } else { few };
        let (plain_ll, plain_ml) = (plain(self.few[0]), plain(self.few[2]));
        self.set(1, &of, false)?;
        self.set(0, &ll, plain_ll)?;
        self.set(2, &ml, plain_ml)?;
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
            return unsafe {
                if std::is_x86_feature_detected!("avx2") {
                    self.run_body::<T, true>(br, count, lits, lit_len, out, pos)
                } else {
                    self.run_bmi(br, count, lits, lit_len, out, pos)
                }
            };
        }
        self.run_body::<T, false>(br, count, lits, lit_len, out, pos)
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
        self.run_body::<T, false>(br, count, lits, lit_len, out, pos)
    }

    #[inline(always)]
    fn run_body<T: Copy, const KERNEL: bool>(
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
        let t: &Tables = &self.tables.0;
        assert!(lit_len + copy::LITERAL_ROOM <= lits.len(), "the literal buffer has its slack");
        let mut l = Loop {
            i: [0; 3],
            left: count,
            rep: self.rep,
            lit_pos: 0,
            at: *pos,
            // A sequence that ends this far before the end of `out` copies in
            // whole words.
            fast_end: out.len().saturating_sub(copy::ROOM),
        };
        let mut reader = *br;
        let br = &mut reader;
        for ((row, start), &log) in l.i.iter_mut().zip(START).zip(&self.logs) {
            *row = start + br.read(u32::from(log)) as usize;
        }
        br.reload();
        let plain = self.plain[0] && self.plain[2];
        while l.left != 0 {
            #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
            if KERNEL && crate::kernel::fours(br, &l, out.as_ptr().cast(), out.len(), plain) != 0 {
                let far = !self.few[1] && l.at >> FIRST_LONG[1] != 0;
                // SAFETY: the CPU has what the kernel needs, and `fours` is not
                // 0. The reader is reloaded here and by everything in this loop,
                // the literals have their room by the assert above, and the
                // tables' rows and `l` are as [`rows`] wants.
                #[allow(unsafe_code)]
                let more = unsafe { crate::kernel::run(t, br, &mut l, lits, lit_len, out, plain, far)? };
                if !more {
                    one(t, plain, br, &mut l, lits, lit_len, out)?;
                }
                continue;
            }
            #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar), not(miri)))]
            if !self.huge && crate::kernel::fours(br, &l, out.as_ptr().cast(), out.len(), plain) != 0 {
                // SAFETY: `fours` is not 0, and no offset takes 31 extra bits.
                // The reader is reloaded here and by everything in this loop,
                // the literals have their room by the assert above, and the
                // tables' rows and `l` are as [`rows`] wants.
                #[allow(unsafe_code)]
                if let Some(cold) = unsafe { crate::kernel::run(t, br, &mut l, lits, lit_len, out, plain)? } {
                    one_of(cold, plain, br, &mut l, lits, lit_len, out)?;
                }
                continue;
            }
            if l.left > 1 && br.pos >= 7 && br.consumed != 0 {
                // SAFETY: [`rows`]'s contract is what this loop keeps.
                #[allow(unsafe_code)]
                unsafe {
                    if plain {
                        rows::<T, true>(t, br, &mut l, lits, lit_len, out)?;
                    } else {
                        rows::<T, false>(t, br, &mut l, lits, lit_len, out)?;
                    }
                }
            }
            one(t, plain, br, &mut l, lits, lit_len, out)?;
        }
        if br.bits_left() != 0 {
            return Err(Error::Corrupt("sequence bitstream not consumed exactly"));
        }
        self.rep = l.rep;
        *pos = l.at;
        put_rest(out, pos, lits, l.lit_pos, lit_len)
    }
}

/// What the sequence loop carries: the states' rows, the sequences left, the
/// recent offsets, and the positions in the literals and the output.
pub(crate) struct Loop {
    pub i: [usize; 3],
    pub left: usize,
    pub rep: [usize; 3],
    pub lit_pos: usize,
    pub at: usize,
    fast_end: usize,
}

/// The low `n` bits of `v`, `n` taken modulo 64.
#[inline(always)]
fn low(v: u64, n: u64) -> u64 {
    v & !(u64::MAX.wrapping_shl(n as u32))
}

/// Decode and execute sequences while the stream has 8 bytes to load behind
/// it, all but the last, stopping before one with a cold row or more bits
/// than the window holds.
///
/// A sequence's bits end with its three state steps, so the window shifted
/// down by what stays unread has the offset's next state at its low end, then
/// the match length's and the literal length's, then the extra bits. `PLAIN`
/// says no length outside a cold row has extra bits.
///
/// # Safety
///
/// `l.i` are rows of their tables, `br.pos >= 7`, `br.consumed` is 1 to 8.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn rows<T: Copy, const PLAIN: bool>(
    t: &Tables,
    br: &mut Backward<'_>,
    l: &mut Loop,
    lits: &[u8],
    lit_len: usize,
    out: &mut [T],
) -> Result<(), Error>
where
    [T]: Output,
{
    let base = br.src().as_ptr();
    let mut sp = br.pos;
    let mut w = br.container();
    let mut unread = 64 - u64::from(br.consumed);
    let [mut ll, mut of, mut ml] = l.i;
    let (mut left, mut rep, mut lit_pos, mut at) = (l.left, l.rep, l.lit_pos, l.at);
    let fast_end = l.fast_end;
    let done = loop {
        // SAFETY: a row's next states are rows of its table, as
        // [`tables::build`] makes them.
        let (rl, ro, rm) = unsafe { (*t.get_unchecked(ll), *t.get_unchecked(of), *t.get_unchecked(ml)) };
        let taken = tables::taken(rl, ro, rm, PLAIN);
        if taken > unread {
            break Ok(());
        }
        let rem = unread - taken;
        let v = w >> (rem & 63);
        sp = sp - 7 + (rem >> 3) as usize;
        // SAFETY: `sp` was at least 7, so it stays within the stream, and it
        // only falls.
        w = unsafe { crate::bits::le64_unchecked(base.add(sp)) };
        unread = rem | 56;
        let bits = |r, which| tables::state_bits(r, which, PLAIN);
        let (bo, bm, bl) = (bits(ro, 1), bits(rm, 2), bits(rl, 0));
        of = tables::next(ro, 1) + low(v, bo) as usize;
        let v = v.wrapping_shr(bo as u32);
        ml = tables::next(rm, 2) + low(v, bm) as usize;
        let v = v.wrapping_shr(bm as u32);
        ll = tables::next(rl, 0) + low(v, bl) as usize;
        let mut v = v.wrapping_shr(bl as u32);
        let mut llen = tables::length(rl, 0, PLAIN);
        let mut mlen = tables::length(rm, 2, PLAIN);
        if !PLAIN {
            let (el, em) = (tables::extra_bits(rl, 0), tables::extra_bits(rm, 2));
            llen += low(v, el) as usize;
            v = v.wrapping_shr(el as u32);
            mlen += low(v, em) as usize;
            v = v.wrapping_shr(em as u32);
        }
        let eo = tables::extra_bits(ro, 1);
        let ov = (low(v, eo) | 1u64.wrapping_shl(eo as u32)) as usize;
        #[cfg(not(target_arch = "x86_64"))]
        let offset = resolve(&mut rep, ov, llen);
        #[cfg(target_arch = "x86_64")]
        let offset = resolve_in_memory(&mut rep, ov, llen);
        if let Err(e) = place::<T, PLAIN>(out, &mut at, lits, &mut lit_pos, lit_len, fast_end, llen, mlen, offset) {
            break Err(e);
        }
        left -= 1;
        if left == 1 || sp < 7 {
            break Ok(());
        }
    };
    br.restore(sp, w, 64 - unread as u32);
    *l = Loop { i: [ll, of, ml], left, rep, lit_pos, at, fast_end };
    done
}

/// Decode and execute one sequence of any shape, a field at a time.
#[inline(never)]
fn one<T: Copy>(
    t: &Tables,
    plain: bool,
    br: &mut Backward<'_>,
    l: &mut Loop,
    lits: &[u8],
    lit_len: usize,
    out: &mut [T],
) -> Result<(), Error>
where
    [T]: Output,
{
    one_of(l.i.map(|i| t[i]), plain, br, l, lits, lit_len, out)
}

/// [`one`] on its literal length, offset and match length rows.
fn one_of<T: Copy>(
    [rl, ro, rm]: [Row; 3],
    plain: bool,
    br: &mut Backward<'_>,
    l: &mut Loop,
    lits: &[u8],
    lit_len: usize,
    out: &mut [T],
) -> Result<(), Error>
where
    [T]: Output,
{
    let length = |r: Row, which: usize, br: &mut Backward<'_>| {
        let (base, extra) = tables::any_length(r, which, plain);
        base + br.read(extra) as usize
    };
    br.reload();
    let eo = tables::extra_bits(ro, 1) as u32 & 63;
    let ov = (1usize << eo) + br.read(eo) as usize;
    let mlen = length(rm, 2, br);
    br.reload();
    let llen = length(rl, 0, br);
    l.left -= 1;
    if l.left != 0 {
        let mut step = |r: Row, which: usize| {
            tables::next(r, which) + br.read(tables::state_bits(r, which, plain) as u32 & 63) as usize
        };
        l.i[0] = step(rl, 0);
        l.i[2] = step(rm, 2);
        l.i[1] = step(ro, 1);
        br.reload();
    }
    let offset = resolve_in_memory(&mut l.rep, ov, llen);
    place::<T, false>(out, &mut l.at, lits, &mut l.lit_pos, lit_len, l.fast_end, llen, mlen, offset)
}

/// Check one sequence against the literals and the output, and write it.
/// `SHORT` says it has at most 16 literals.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn place<T: Copy, const SHORT: bool>(
    out: &mut [T],
    at: &mut usize,
    lits: &[u8],
    lit_pos: &mut usize,
    lit_len: usize,
    fast_end: usize,
    llen: usize,
    mlen: usize,
    offset: usize,
) -> Result<(), Error>
where
    [T]: Output,
{
    let lit_end = *lit_pos + llen;
    let mat = *at + llen;
    let end = mat + mlen;
    if lit_end > lit_len {
        return Err(Error::Corrupt("sequence takes more literals than the block holds"));
    }
    if offset.wrapping_sub(1) >= mat {
        return Err(Error::Corrupt("match offset before the start of the frame"));
    }
    if end <= fast_end {
        // SAFETY: `end` leaves ROOM before the end of `out`, the literals end
        // LITERAL_ROOM before the end of `lits`, the offset reaches no further
        // back than the frame's start, a match length is at least 3, and the
        // frame has written everything before `at`.
        #[allow(unsafe_code)]
        unsafe {
            copy::sequence::<T, SHORT>(out, *at, lits, *lit_pos, llen, offset, mlen);
        }
    } else {
        if end > out.len() {
            return Err(Error::TargetTooSmall);
        }
        out[*at..mat].put(&lits[*lit_pos..lit_end]);
        copy::matched_exact(out, mat, offset, mlen);
    }
    *lit_pos = lit_end;
    *at = end;
    Ok(())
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

    /// Sequences drawn over every length code, in blocks of a frame, decode to
    /// what the format says they make, byte for byte, and nothing past the
    /// output is written.
    ///
    /// Most lengths are short ones without extra bits, and some are of any
    /// code, so that the tables come in every kind and the long codes in every
    /// place of a round, also shortly before the end of the output.
    #[test]
    fn sequences_of_every_length_make_what_they_say() {
        use crate::encode::{block::compress, matcher::Seq};

        /// More than the longest match, so a wrong one shows here.
        const PAST: usize = 140_000;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut below = |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as usize % n
        };
        let mut decoder = crate::Decoder::new();
        let mut buffer = Vec::new();
        let mut long = [[0usize; 4]; 2];
        for round in 0..if cfg!(miri) { 2 } else { 250 } {
            let mut frame = vec![0x28, 0xB5, 0x2F, 0xFD, 0xA0, 0, 0, 0, 0];
            let mut want: Vec<u8> = Vec::new();
            let mut rep = [1usize, 4, 8];
            let blocks = 1 + below(3);
            for block in 0..blocks {
                let any = [4, 12, 40, 300][below(4)];
                let reach = [20, 300, 5000, 1 << 30][below(4)];
                let symbols = [1, 5, 40, 256][below(4)];
                let count = 1 + below(if cfg!(miri) { 40 } else { 900 });
                let end = want.len() + (128 << 10) - 64;
                let (mut seqs, mut lits) = (Vec::new(), Vec::new());
                for _ in 0..count {
                    // A code's lengths start at a baseline and have extra bits.
                    let ll = if below(any) != 0 {
                        below(16)
                    } else {
                        let extra = below(17);
                        (1 << extra) + below(1 << extra)
                    };
                    let ml = if below(any) != 0 {
                        3 + below(32)
                    } else {
                        let extra = below(17);
                        let last = (1usize << extra) - 1;
                        3 + (1 << extra) + [0, last, below(last + 1)][below(3)]
                    };
                    if want.len() + ll + ml > end || lits.len() + ll > 100_000 {
                        continue;
                    }
                    long[0][seqs.len() % 4] += usize::from(ll >= 1 << 16);
                    long[1][seqs.len() % 4] += usize::from(ml >= 65_539);
                    for _ in 0..ll {
                        let byte = below(symbols) as u8;
                        want.push(byte);
                        lits.push(byte);
                    }
                    // A recent offset, where that is one, or a new one.
                    let mut value = 1 + below(3);
                    let mut recent = rep;
                    let mut offset = resolve(&mut recent, value, ll);
                    if below(4) != 0 || offset == 0 || offset > want.len() {
                        if want.is_empty() {
                            want.push(7);
                            lits.push(7);
                            seqs.push(Seq { lit_len: 1, match_len: 3, off_value: 4 });
                            want.extend([7; 3]);
                            rep = [1, 1, 4];
                            continue;
                        }
                        offset = 1 + below(reach.min(want.len()));
                        value = offset + 3;
                        recent = [offset, rep[0], rep[1]];
                    }
                    rep = recent;
                    seqs.push(Seq { lit_len: ll as u32, match_len: ml as u32, off_value: value as u32 });
                    for _ in 0..ml {
                        want.push(want[want.len() - offset]);
                    }
                }
                for _ in 0..below(40) {
                    want.push(9);
                    lits.push(9);
                }
                let at = frame.len();
                frame.extend([0; 3]);
                let header = if compress(&seqs, &lits, &mut frame) {
                    2 << 1 | (frame.len() - at - 3) << 3
                } else {
                    frame.extend(&lits);
                    lits.len() << 3
                };
                let last = usize::from(block + 1 == blocks);
                frame[at..at + 3].copy_from_slice(&((header | last) as u32).to_le_bytes()[..3]);
            }
            let size = want.len();
            frame[5..9].copy_from_slice(&(size as u32).to_le_bytes());
            buffer.clear();
            buffer.resize(size + PAST, 0xA5);
            let (out, past) = buffer.split_at_mut(size);
            let got = decoder.decode_frame(&frame, out).unwrap_or_else(|e| panic!("frame {round}: {e}"));
            assert_eq!((got.consumed, got.written), (frame.len(), size), "frame {round}");
            let wrong = out.iter().zip(&want).position(|(a, b)| a != b);
            assert_eq!(wrong, None, "frame {round} of {size} bytes, the first wrong one");
            assert!(past.iter().all(|&b| b == 0xA5), "frame {round} writes past the output");
        }
        assert!(cfg!(miri) || long.as_flattened().iter().all(|&n| n > 0), "the longest codes by place: {long:?}");
    }
}
