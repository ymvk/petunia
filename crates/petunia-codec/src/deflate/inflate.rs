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
//! all of its input and output at once. It needs no window of its own, since a
//! match copies from the output already written.
//!
//! This module reads what is around the symbols: the blocks' headers, their
//! code lengths, and the bytes of stored blocks. The symbols themselves decode
//! in [`petunia_kernels::inflate`], several places of a block at once where
//! that is faster.

use petunia_kernels::inflate::{Decoder, Fail as BlockFail, MOST_INPUT};

/// Why a stream did not decode.
#[derive(Debug, PartialEq)]
pub enum Fail {
    /// The stream holds more bytes than the output has room for.
    Full,
    /// The stream is malformed or stops before its end.
    Malformed(&'static str),
}

type Result<T> = std::result::Result<T, Fail>;

const SHORT: Fail = Fail::Malformed("the stream stops before its end");
const TOO_MANY_CODES: Fail = Fail::Malformed("a Huffman code has more codes than fit");

impl From<BlockFail> for Fail {
    fn from(fail: BlockFail) -> Self {
        match fail {
            BlockFail::Full => Fail::Full,
            BlockFail::Short => SHORT,
            BlockFail::Codes => TOO_MANY_CODES,
            BlockFail::Literal => Fail::Malformed("a literal/length uses an unassigned code"),
            BlockFail::Distance => Fail::Malformed("a distance uses an unassigned code"),
            BlockFail::Far => Fail::Malformed("a match reaches back before the start of the output"),
        }
    }
}

/// The order the code-length code's lengths are sent in.
const PRE_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
/// The longest code of the code-length code, and so its table's index width.
const PRE_BITS: usize = 7;

thread_local! {
    /// The thread's decoder, kept so that a tile neither allocates nor zeroes
    /// its tables and buffers, about 60 KB.
    static DECODER: std::cell::RefCell<Option<Decoder>> = const { std::cell::RefCell::new(None) };
}

/// A reader of the stream's bits, least significant first.
struct Bits<'a> {
    src: &'a [u8],
    /// The next bit.
    at: usize,
}

impl Bits<'_> {
    /// The next 57 or more bits, zeros past the end of the input.
    #[inline(always)]
    fn peek(&self) -> u64 {
        let rest = self.src.get(self.at >> 3..).unwrap_or(&[]);
        let word = match rest.first_chunk() {
            Some(word) => *word,
            None => {
                let mut word = [0; 8];
                word[..rest.len()].copy_from_slice(rest);
                word
            }
        };
        u64::from_le_bytes(word) >> (self.at & 7)
    }

    /// An error once the bits taken reach past the end of the input.
    fn check_end(&self) -> Result<()> {
        if self.at > 8 * self.src.len() { Err(SHORT) } else { Ok(()) }
    }

    /// The next `n` bits, `n` at most 32.
    fn take(&mut self, n: usize) -> Result<usize> {
        let v = self.peek() & ((1 << n) - 1);
        self.at += n;
        self.check_end()?;
        Ok(v as usize)
    }
}

/// Decode a whole raw DEFLATE stream from the start of `src` into `out`.
/// Returns where in `src` the stream ends, rounded up to a whole byte, and the
/// bytes written. What lies in `out` past them may be overwritten.
///
/// # Errors
///
/// [`Fail::Full`] when the stream holds more than `out.len()` bytes, and
/// [`Fail::Malformed`] when it is malformed or stops before its final block
/// ends.
pub fn inflate(src: &[u8], out: &mut [u8]) -> Result<(usize, usize)> {
    if src.len() > MOST_INPUT {
        return Err(Fail::Malformed("the stream is too long to count its bits"));
    }
    let mut decoder = DECODER.with(|cell| cell.borrow_mut().take()).unwrap_or_default();
    decoder.start_stream();
    let ends = blocks(&mut decoder, src, out);
    DECODER.with(|cell| *cell.borrow_mut() = Some(decoder));
    ends
}

fn blocks(decoder: &mut Decoder, src: &[u8], out: &mut [u8]) -> Result<(usize, usize)> {
    let mut bits = Bits { src, at: 0 };
    let mut op = 0;
    loop {
        let header = bits.take(3)?;
        match header >> 1 {
            0 => op = stored(&mut bits, out, op)?,
            1 => {
                decoder.fixed_codes();
                (bits.at, op) = decoder.decode(src, bits.at, out, op)?;
            }
            2 => {
                dynamic_codes(&mut bits, decoder)?;
                (bits.at, op) = decoder.decode(src, bits.at, out, op)?;
            }
            _ => return Err(Fail::Malformed("a block has the reserved type 3")),
        }
        if header & 1 != 0 {
            return Ok((bits.at.div_ceil(8), op));
        }
    }
}

/// Copy a stored block's bytes to `out` at `op`, returning the new end.
fn stored(bits: &mut Bits<'_>, out: &mut [u8], op: usize) -> Result<usize> {
    let at = bits.at.div_ceil(8);
    let header = bits.src.get(at..at + 4).ok_or(SHORT)?;
    let len = u16::from_le_bytes([header[0], header[1]]);
    if len != !u16::from_le_bytes([header[2], header[3]]) {
        return Err(Fail::Malformed("a stored block's length fails its check"));
    }
    let len = usize::from(len);
    let data = bits.src.get(at + 4..at + 4 + len).ok_or(SHORT)?;
    out.get_mut(op..op + len).ok_or(Fail::Full)?.copy_from_slice(data);
    bits.at = 8 * (at + 4 + len);
    Ok(op + len)
}

/// Read a type-2 block's code lengths and build its tables.
fn dynamic_codes(bits: &mut Bits<'_>, decoder: &mut Decoder) -> Result<()> {
    let lits = bits.take(5)? + 257;
    let dists = bits.take(5)? + 1;
    let pres = bits.take(4)? + 4;
    if lits > 286 || dists > 30 {
        return Err(Fail::Malformed("a block declares too many codes"));
    }
    let mut pre_lens = [0u8; 19];
    for &sym in &PRE_ORDER[..pres] {
        pre_lens[sym] = bits.take(3)? as u8;
    }
    let pre = pre_table(&pre_lens)?;

    let n = lits + dists;
    // With room for the longest repeat to start at the last of them.
    let mut lens = [0u8; 286 + 30 + 138];
    let mut i = 0;
    while i < n {
        // A code and its extra bits are at most 14.
        let next = bits.peek();
        let e = pre[(next & ((1 << PRE_BITS) - 1)) as usize];
        if e == 0 {
            return Err(Fail::Malformed("a code length uses an unassigned code"));
        }
        let (len, sym) = (usize::from(e & 7), e >> 3);
        bits.at += len;
        if sym < 16 {
            lens[i] = sym as u8;
            i += 1;
            continue;
        }
        let (value, least, extra) = match sym {
            16 if i == 0 => return Err(Fail::Malformed("a code length repeats with none before it")),
            16 => (lens[i - 1], 3, 2),
            17 => (0, 3, 3),
            _ => (0, 11, 7),
        };
        let repeat = least + (next >> len & ((1 << extra) - 1)) as usize;
        lens[i..i + repeat].fill(value);
        i += repeat;
        bits.at += extra;
    }
    bits.check_end()?;
    if i > n {
        return Err(Fail::Malformed("code lengths run past the declared codes"));
    }
    if lens[256] == 0 {
        return Err(Fail::Malformed("a block has no end-of-block code"));
    }
    decoder.dynamic_codes(&lens[..lits], &lens[lits..n], bits.src.len() - bits.at / 8)?;
    Ok(())
}

/// The table of the code-length code whose lengths per symbol are `lens`, 0
/// for an unused symbol: under each value of the next bits the code's length,
/// in the low three bits, and its symbol, or 0 where there is no code.
fn pre_table(lens: &[u8; 19]) -> Result<[u16; 1 << PRE_BITS]> {
    let mut count = [0u32; PRE_BITS + 1];
    for &len in lens {
        count[usize::from(len)] += 1;
    }
    count[0] = 0;
    // The first code of each length.
    let (mut code, mut next) = (0u32, [0u32; PRE_BITS + 1]);
    for len in 1..=PRE_BITS {
        code = (code + count[len - 1]) << 1;
        next[len] = code;
        if code + count[len] > 1 << len {
            return Err(TOO_MANY_CODES);
        }
    }
    let mut table = [0u16; 1 << PRE_BITS];
    for (sym, &len) in lens.iter().enumerate().filter(|&(_, &len)| len != 0) {
        let code = &mut next[usize::from(len)];
        // The stream has a code's first bit lowest.
        let first = code.reverse_bits() >> (32 - u32::from(len));
        *code += 1;
        for e in table[first as usize..].iter_mut().step_by(1 << len) {
            *e = (sym as u16) << 3 | u16::from(len);
        }
    }
    Ok(table)
}

/// The Adler-32 checksum of `data` (RFC 1950), through the platform kernel
/// where there is one.
pub fn adler32(data: &[u8]) -> u32 {
    petunia_kernels::adler32::adler32(1, data)
}
