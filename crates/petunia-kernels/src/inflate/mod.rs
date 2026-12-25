// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The body of a DEFLATE block (RFC 1951): its symbols, decoded to bytes.
//!
//! The decoder in the codec crate reads a block's header and its code lengths,
//! and hands them to a [`Decoder`], which builds the tables and decodes the
//! symbols. There are two loops, picked for each block by its code lengths,
//! since a code of `n` bits comes with a chance of about `2^-n`:
//!
//! - Blocks of mostly literals decode in *lanes*. A Huffman stream has no
//!   index, but a decoder that starts at a wrong bit soon falls in step with
//!   the right one. So several lanes start at guessed places a few hundred
//!   symbols apart, each a chain of lookups that the CPU overlaps with the
//!   others, and each lane is then joined to the one before it at the first
//!   symbol that both have. The lanes write tokens, which a second pass turns
//!   into bytes, many literals at a time.
//! - Blocks of many matches decode in the *dense* loop, one symbol after
//!   another. A match's copy waits on the copies before it, so lanes would
//!   gain little there.
//!
//! Both stop near the end of the input or the output, where a careful loop
//! takes one symbol at a time and checks every read and write. Only that loop
//! and the dense one report errors; the lanes stop before what they cannot
//! decode.
//!
//! The lanes need the shifts of BMI2 and the vectors of AVX2 on x86-64, and
//! every block takes the dense loop on a CPU without them.

#![allow(unsafe_code)]

mod copy;
mod dense;
mod lanes;
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
mod lanes_x86;
mod tables;
mod tokens;
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
mod tokens_x86;

use lanes::Memory;
use tables::Order;

/// The symbols of the literal/length code, with the two that no block may
/// use.
const LITS: usize = 288;

/// Why a block did not decode. Of a block with more than one fault, any may be
/// the one reported.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fail {
    /// The code lengths give more codes than fit.
    Codes,
    /// The output has no room for the block.
    Full,
    /// The input stops before the block does.
    Short,
    /// A literal/length uses a code that no symbol has.
    Literal,
    /// A distance uses a code that no symbol has.
    Distance,
    /// A match reaches back before the start of the output.
    Far,
}

/// What the tables hold.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// No whole tables.
    Nothing,
    Lanes,
    Dense,
    /// The dense tables of the fixed codes.
    Fixed,
}

/// Where a loop stopped, between two symbols.
struct Stop {
    /// The next bit of the input.
    at: usize,
    /// The bytes of the output so far.
    op: usize,
    /// Whether the last symbol was the end of the block.
    ended: bool,
}

/// One symbol, or two that share an entry.
enum Symbol {
    Literal(u8),
    /// The literal before the match, where the entry has one, and the match's
    /// length and distance.
    Match(Option<u8>, usize, usize),
    End,
}

/// A block's tables and the buffers that decode it, about 60 KB. One decoder
/// serves any number of streams.
pub struct Decoder {
    memory: Box<Memory>,
    kind: Kind,
    /// Whether the CPU has what [`vectors`] asks for.
    vectors: bool,
    /// The bits that a token of the lanes took lately, in 1/16 bits.
    token_bits: usize,
    /// Whether the stream's last block was long enough for lanes. The first
    /// is taken to be.
    long: bool,
    /// The dense entries that hold a literal and no length.
    alone: usize,
    /// The code lengths of the block, for a change from lanes to dense tables.
    lit_lens: [u8; LITS],
    dist_lens: [u8; 32],
}

/// Below this chance of a length, in percent, lanes are the faster loop.
const LANES_BELOW: u32 = if cfg!(target_arch = "aarch64") { 62 } else { 45 };
/// The longest input, in bytes: its bits, and some past them, fit a `usize`.
pub const MOST_INPUT: usize = usize::MAX >> 4;
/// Input left, in bytes, from which it pays to build tables that take longer.
const WORTH: usize = 1024;
/// The bits of a token before any is decoded, in 1/16 bits.
const FIRST_TOKEN_BITS: usize = 8 * 16;

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    /// A decoder without tables.
    #[must_use]
    pub fn new() -> Self {
        Self {
            memory: Memory::boxed(),
            kind: Kind::Nothing,
            vectors: vectors(),
            token_bits: FIRST_TOKEN_BITS,
            long: true,
            alone: 0,
            lit_lens: [0; LITS],
            dist_lens: [0; 32],
        }
    }

    /// Forget what the last stream's blocks were like.
    pub fn start_stream(&mut self) {
        self.token_bits = FIRST_TOKEN_BITS;
        self.long = true;
    }

    /// Build the tables of a block whose code lengths per symbol are `lits`,
    /// at most 286, and `dists`, at most 30. A length is at most 15, and 0 for
    /// a symbol without a code. `left` is how many bytes of input are left.
    ///
    /// # Errors
    ///
    /// [`Fail::Codes`] when either has more codes than fit.
    ///
    /// # Panics
    ///
    /// On more lengths than that.
    pub fn dynamic_codes(&mut self, lits: &[u8], dists: &[u8], left: usize) -> Result<(), Fail> {
        assert!(lits.len() <= 286 && dists.len() <= 30, "a block has no more symbols");
        self.kind = Kind::Nothing;
        let (lit_order, dist_order) = (Order::of(lits)?, Order::of(dists)?);
        // The chance of a length, in 2^-15.
        let lengths: u32 = lits.iter().skip(257).map(|&n| if n == 0 { 0 } else { 1 << (15 - (n & 15)) }).sum();
        self.lit_lens = [0; LITS];
        self.lit_lens[..lits.len()].copy_from_slice(lits);
        self.dist_lens = [0; 32];
        self.dist_lens[..dists.len()].copy_from_slice(dists);
        let worth = self.long && left > WORTH;
        let lanes = self.vectors && worth && lengths < (LANES_BELOW << 15) / 100;
        self.kind = if lanes && tables::for_lanes(&mut self.memory.tab, &lit_order, &dist_order) {
            Kind::Lanes
        } else {
            self.alone = tables::for_dense(&mut self.memory.tab, &lit_order, &dist_order, lits, worth);
            Kind::Dense
        };
        Ok(())
    }

    /// Take the tables of the fixed codes.
    pub fn fixed_codes(&mut self) {
        if self.kind != Kind::Fixed {
            self.kind = Kind::Nothing;
            let mut lits = [8u8; LITS];
            lits[144..256].fill(9);
            lits[256..280].fill(7);
            let (Ok(lit_order), Ok(dist_order)) = (Order::of(&lits), Order::of(&[5; 32])) else {
                unreachable!("the fixed codes fit");
            };
            tables::for_dense(&mut self.memory.tab, &lit_order, &dist_order, &lits, true);
            self.kind = Kind::Fixed;
        }
    }

    /// Decode a block, whose first symbol starts at bit `at` of `src`, to
    /// `out[op..]`. The tables must be those of the block. Returns the bit
    /// after the block and the output's new end. Matches may reach back to
    /// `out[0]`, and what lies past the new end may be overwritten.
    ///
    /// # Errors
    ///
    /// Any [`Fail`] but [`Fail::Codes`].
    ///
    /// # Panics
    ///
    /// Without tables, when `at` or `op` lies past its end, or on an input of
    /// more than a sixteenth of the address space, whose bits a `usize` may not
    /// count.
    pub fn decode(&mut self, src: &[u8], at: usize, out: &mut [u8], op: usize) -> Result<(usize, usize), Fail> {
        assert!(at.div_ceil(8) <= src.len() && op <= out.len(), "the block starts inside its buffers");
        assert!(src.len() <= MOST_INPUT, "the input's bits can be counted");
        let mut stop = match self.kind {
            Kind::Nothing => panic!("a block needs its codes first"),
            Kind::Lanes => {
                // SAFETY: the tables are of this kind, and `vectors` is from
                // the function.
                let (stop, give_up) =
                    unsafe { lanes::run(&mut self.memory, &mut self.token_bits, self.vectors, src, at, out, op) };
                if give_up {
                    self.change_to_dense();
                    self.dense(src, stop.at, out, stop.op)?
                } else {
                    stop
                }
            }
            Kind::Dense | Kind::Fixed => self.dense(src, at, out, op)?,
        };
        if !stop.ended {
            stop = self.careful(src, stop.at, out, stop.op)?;
        }
        self.long = stop.at - at > lanes::LONG;
        Ok((stop.at, stop.op))
    }

    /// Build the dense tables for a block that lanes do not suit.
    #[cold]
    fn change_to_dense(&mut self) {
        let (Ok(lits), Ok(dists)) = (Order::of(&self.lit_lens), Order::of(&self.dist_lens)) else {
            unreachable!("the lanes' tables came from these codes");
        };
        self.kind = Kind::Nothing;
        self.alone = tables::for_dense(&mut self.memory.tab, &lits, &dists, &self.lit_lens, true);
        self.kind = Kind::Dense;
    }

    /// The dense loop for the block's mix of symbols and the CPU.
    fn dense(&self, src: &[u8], at: usize, out: &mut [u8], op: usize) -> Result<Stop, Fail> {
        use dense::{ALONE, FIXED, MIXED, run};
        assert!(matches!(self.kind, Kind::Dense | Kind::Fixed));
        // On AArch64 the branch between literals and matches costs less than
        // the copy of no bytes that `MIXED` puts in its place.
        let percent = (100 * self.alone) >> tables::LIT_BITS;
        let mode = match self.kind {
            Kind::Fixed => FIXED,
            _ if !cfg!(target_arch = "aarch64") && (20..90).contains(&percent) => MIXED,
            _ => ALONE,
        };
        let tab = &self.memory.tab;
        #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
        {
            /// # Safety
            ///
            /// As [`run`], for the features here.
            #[target_feature(enable = "avx2,bmi1,bmi2")]
            unsafe fn avx2<const MODE: u8>(
                tab: &tables::Buffer,
                src: &[u8],
                at: usize,
                out: &mut [u8],
                op: usize,
            ) -> Result<Stop, Fail> {
                // SAFETY: the caller's.
                unsafe { run::<copy::Avx2, MODE>(tab, src, at, out, op) }
            }
            if self.vectors {
                // SAFETY: the tables are of this kind, and `vectors` says that
                // the CPU has the features.
                return unsafe {
                    match mode {
                        ALONE => avx2::<ALONE>(tab, src, at, out, op),
                        MIXED => avx2::<MIXED>(tab, src, at, out, op),
                        _ => avx2::<FIXED>(tab, src, at, out, op),
                    }
                };
            }
        }
        // SAFETY: the tables are of this kind, and every CPU of the target has
        // what `Here` needs.
        unsafe {
            match mode {
                ALONE => run::<copy::Here, ALONE>(tab, src, at, out, op),
                MIXED => run::<copy::Here, MIXED>(tab, src, at, out, op),
                _ => run::<copy::Here, FIXED>(tab, src, at, out, op),
            }
        }
    }

    /// Decode one symbol at a time, every read and write checked, to the end
    /// of the block.
    fn careful(&self, src: &[u8], mut at: usize, out: &mut [u8], mut op: usize) -> Result<Stop, Fail> {
        loop {
            let (symbol, bits) = self.symbol(peek(src, at));
            at += bits;
            if at > 8 * src.len() {
                return Err(Fail::Short);
            }
            let (literal, len, dist) = match symbol? {
                Symbol::Literal(literal) => (Some(literal), 0, 0),
                Symbol::Match(literal, len, dist) => (literal, len, dist),
                Symbol::End => return Ok(Stop { at, op, ended: true }),
            };
            if let Some(literal) = literal {
                *out.get_mut(op).ok_or(Fail::Full)? = literal;
                op += 1;
            }
            if len == 0 {
                continue;
            }
            if dist > op {
                return Err(Fail::Far);
            }
            if out.len() - op < len {
                return Err(Fail::Full);
            }
            for i in op..op + len {
                out[i] = out[i - dist];
            }
            op += len;
        }
    }

    /// The symbol at the low end of `bits` and how many of them it takes, at
    /// most 48.
    #[inline(always)]
    fn symbol(&self, bits: u64) -> (Result<Symbol, Fail>, usize) {
        if self.kind == Kind::Lanes {
            tokens::symbol(&self.memory.tab, bits)
        } else {
            dense::symbol(&self.memory.tab, bits)
        }
    }
}

/// Whether the CPU has what the lanes and the vector copies need: always so
/// on AArch64, and in a build without vectors, whose plain lanes serve to test
/// the rest.
fn vectors() -> bool {
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    return is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("bmi1")
        && is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("lzcnt")
        && is_x86_feature_detected!("popcnt");
    #[cfg(not(all(target_arch = "x86_64", not(petunia_force_scalar))))]
    return cfg!(any(target_arch = "aarch64", petunia_force_scalar));
}

/// The low `n` bits of `v`, for `n` under 64.
#[inline(always)]
fn low(v: u64, n: u32) -> u64 {
    v & ((1u64 << (n & 63)) - 1)
}

/// The 57 or more bits of `src` from bit `at` on, zeros past its end.
#[inline(always)]
fn peek(src: &[u8], at: usize) -> u64 {
    let rest = src.get(at >> 3..).unwrap_or(&[]);
    let word = match rest.first_chunk() {
        Some(word) => *word,
        None => {
            let mut word = [0; 8];
            word[..rest.len()].copy_from_slice(rest);
            word
        }
    };
    u64::from_le_bytes(word) >> (at & 7)
}

#[cfg(test)]
mod tests;
