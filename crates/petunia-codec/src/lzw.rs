// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! TIFF-variant LZW.
//!
//! TIFF LZW (compression `5`) is MSB-first with the early-change code-size
//! switch and 8-bit symbols.
//!
//! # Streams that run past the end of their tile
//!
//! [`decode_tiff`] drives the decoder incrementally rather than decoding
//! all at once, because the all-at-once path insists a stream end with an
//! explicit end-of-information code and real files do not oblige. Two shapes
//! occur in practice, and both decode correctly up to the size of the tile. One
//! consumes all its input, emits the whole tile and then runs out with no EOI.
//! The other emits the whole tile and then hits a bad code, trailing junk after
//! the image data.
//!
//! So the loop stops at the end of the input, and stops at an error that
//! arrives after real output, returning what it decoded. That is safe because
//! the caller knows the expected size and this function does not. Every caller
//! compares the byte count against the size its tile should be, so a truncated
//! stream still fails, with a better message than the codec could give, while a
//! stream that merely says too much is accepted. An error before any output is
//! propagated, because there is nothing to adjudicate.
//!
//! # Threads
//!
//! An encoder clears the string table each time it is full, about every 5 KB
//! of codes, and nothing after a Clear code refers to what came before it. So a
//! decode into a buffer of a known size starts at several of them at once, on
//! the threads its caller may use. A Clear code is not marked in the stream,
//! and other codes can hold the same bits, so a part counts only when the
//! decode of the part before it reads a Clear code at that very bit. A stream
//! whose parts do not meet so is decoded in one.

use petunia_core::concurrency::inner_parallelism_at_cost;
use petunia_core::{Error, Result};
use petunia_kernels::pool::{Grain, for_range_into};

/// Decode one TIFF-LZW strip or tile into raw bytes.
///
/// Tolerates a stream that ends by running out of input, or that carries junk
/// after the data, leaving the size judgement to the caller.
///
/// The result is as long as the stream says, which can be over two thousand
/// times the length of `input`. A caller that knows how many bytes it can use
/// says so to [`decode_tiff_up_to`].
///
/// # Errors
///
/// [`Error::Decode`] when the stream fails before producing any output.
pub fn decode_tiff(input: &[u8]) -> Result<Vec<u8>> {
    decode(input, None)
}

/// [`decode_tiff`] for a caller that uses at most `most` bytes.
///
/// Decodes no more than those, in memory that grows as they come, so a stream
/// that stands for far more than its image takes no more than the image does.
///
/// # Errors
///
/// [`Error::Decode`] when the stream fails before producing any output.
pub fn decode_tiff_up_to(input: &[u8], most: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    match decode_growing(input, 0, None, most, &mut out) {
        End::Bad if out.is_empty() => Err(Error::Decode("LZW: a code past the end of the table".into())),
        _ => {
            out.truncate(most);
            Ok(out)
        }
    }
}

/// Decode one TIFF-LZW strip or tile whose decoded length is known.
///
/// Decodes straight into a `len`-byte buffer and stops once it is full, so the
/// result carries no spare capacity and no intermediate copy. Codes past `len`
/// are the bytes a caller of [`decode_tiff`] truncates away, and a stream that
/// ends early comes back short for the caller's size check, as there.
///
/// # Errors
///
/// [`Error::Decode`] when the stream fails before producing any output.
pub fn decode_tiff_sized(input: &[u8], len: usize) -> Result<Vec<u8>> {
    // Every code is at least 9 bits and stands for at most MAX_STRING bytes,
    // so no stream holds more than MAX_STRING times its own length. A size
    // past that, which a damaged file may state, is not set aside; the result
    // comes back short for the caller's size check, as a short stream does.
    let possible = input.len().saturating_mul(MAX_STRING).saturating_add(MAX_STRING);
    let mut out = petunia_kernels::mem::zeroed(len.min(possible));
    let n = decode_tiff_into(input, &mut out)?;
    out.truncate(n);
    Ok(out)
}

/// Decode one TIFF-LZW strip or tile straight into `out`, stopping once `out`
/// is full, and return the bytes written (at most `out.len()`).
///
/// # Errors
///
/// [`Error::Decode`] when the stream fails before producing any output.
pub fn decode_tiff_into(input: &[u8], out: &mut [u8]) -> Result<usize> {
    if input.len() >= 2 * LEAST_BYTES {
        let threads = inner_parallelism_at_cost(PARTS_COST);
        if threads > 1
            && let Some(n) = decode_in_parts(input, out, threads, LEAST_BYTES)
        {
            return Ok(n);
        }
    }
    decode_loop_slice(input, out)
}

/// The fewest coded bytes of a part, a few times what lies between two Clear
/// codes, so that the parts differ little in length. A fuzzer's streams are
/// shorter.
const LEAST_BYTES: usize = if cfg!(fuzzing) { 2 << 10 } else { 24 << 10 };

/// What a decode in parts takes over one in whole, for the copy of each part
/// to its place, which is known once those before it are decoded.
const PARTS_COST: f32 = 1.2;

/// The width of a Clear code that follows a full table.
const CLEAR_BITS: usize = 12;

/// The most bytes a thread keeps of the parts' buffers for its next decode.
const KEPT_BYTES: usize = 4 << 20;

thread_local! {
    static KEPT: std::cell::RefCell<Vec<Vec<u8>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// [`decode_loop_slice`] in parts of at least `least` coded bytes on up to
/// `threads` threads, or `None` when they do not meet.
fn decode_in_parts(input: &[u8], out: &mut [u8], threads: usize, least: usize) -> Option<usize> {
    let n = (input.len() / least).min(threads);
    if n < 2 || out.is_empty() {
        return None;
    }
    // The bit of the first Clear code of part `i`. Each part finds its own and
    // that of the next.
    let start = |i: usize| match i {
        0 => Some(0),
        _ => find_clear(input, 8 * (input.len() / n * i)),
    };
    let spare = || KEPT.with(|k| k.borrow_mut().pop()).unwrap_or_default();
    let mut parts: Vec<(Vec<u8>, bool)> = (0..n).map(|_| (spare(), false)).collect();
    let limit = out.len();
    for_range_into(&mut parts, 0, 1, Grain::ONE, threads, |units, parts| {
        for (i, (buf, met)) in units.zip(parts) {
            let last = i + 1 == n;
            let (Some(from), to) = (start(i), if last { None } else { start(i + 1) }) else { continue };
            // The table starts afresh after the Clear code, at 9 bits a code.
            let first = if i == 0 { 0 } else { from + CLEAR_BITS };
            // The next part's Clear code is the same one, or seems to start
            // inside this one: no decode from after this one could reach it,
            // and it would run to the end of the buffer for nothing.
            if !last && to.is_none_or(|to| to < first) {
                continue;
            }
            let end = decode_growing(input, first, to, limit, buf);
            *met = if last { end != End::Bad || !buf.is_empty() } else { end == End::Met };
        }
    });
    let all_met = parts.iter().all(|(_, met)| *met);
    let mut total = 0;
    if all_met {
        let mut rest = &mut *out;
        let mut copies: Vec<(&[u8], &mut [u8])> = Vec::with_capacity(n);
        for (buf, _) in &parts {
            let len = buf.len().min(rest.len());
            let (to, more) = std::mem::take(&mut rest).split_at_mut(len);
            copies.push((&buf[..len], to));
            rest = more;
            total += len;
        }
        for_range_into(&mut copies, 0, 1, Grain::ONE, threads, |_, copies| {
            for (from, to) in copies {
                to.copy_from_slice(from);
            }
        });
    }
    KEPT.with(|kept| {
        let mut kept = kept.borrow_mut();
        let mut held: usize = kept.iter().map(Vec::capacity).sum();
        for (buf, _) in parts {
            held += buf.capacity();
            if held > KEPT_BYTES {
                break;
            }
            kept.push(buf);
        }
    });
    all_met.then_some(total)
}

/// The first bit from bit `from` on where a Clear code of [`CLEAR_BITS`] seems
/// to be, going by whether valid codes follow it.
fn find_clear(input: &[u8], from: usize) -> Option<usize> {
    /// Bits looked at for a code's start at a time, of the 64 loaded.
    const STEP: usize = 48;
    let mut at = from / 8;
    while let Some(word) = input.get(at..at + 8) {
        let x = u64::from_be_bytes(word.try_into().expect("eight bytes"));
        // Bit 63 - i says whether the code 0001 0000 0000 starts at bit i, from
        // where eight zeros in a row start.
        let y = !x;
        let mut zeros = y & y << 1;
        zeros &= zeros << 2;
        zeros &= zeros << 4;
        let mut found = y & y << 1 & y << 2 & x << 3 & zeros << 4 & !0 << (64 - STEP);
        while found != 0 {
            let i = found.leading_zeros() as usize;
            if 8 * at + i >= from && starts_a_table(input, 8 * at + i + CLEAR_BITS) {
                return Some(8 * at + i);
            }
            found &= !(1 << (63 - i));
        }
        at += STEP / 8;
    }
    None
}

/// Whether the codes from bit `at` on are ones a decode could read after a
/// Clear code. At random bits, about half of the codes are.
fn starts_a_table(input: &[u8], at: usize) -> bool {
    let code = |k: usize| {
        let bit = at + 9 * k;
        let word = input.get(bit / 8..bit / 8 + 2)?;
        Some(usize::from(u16::from_be_bytes([word[0], word[1]]) << (bit % 8) >> 7))
    };
    code(0).is_some_and(|c| c < CLEAR) && (1..64).all(|k| code(k).is_some_and(|c| c < CLEAR || (c >= FIRST && c < FIRST + k)))
}

/// Codes 0 to 255 are literals, then come Clear and end-of-information.
const CLEAR: usize = 256;
const EOI: usize = 257;
const FIRST: usize = 258;
/// Codes are at most 12 bits wide.
const MAX_CODES: usize = 4096;
/// The longest string a table of [`MAX_CODES`] entries can hold.
const MAX_STRING: usize = MAX_CODES;
/// Spare bytes past the output, so that a short string copies as one block of
/// fixed size whatever its length.
const SLACK: usize = 16;

/// Top an MSB-first bit buffer up to at least 56 bits from `input` at `pos`, or
/// to the end of the input: `(pos, buf, count)` in and out. `buf` holds its
/// `count` unread bits left-aligned, and the bits past them are the next bytes
/// of the input or zero.
///
/// The buffer is taken and returned by value, so the decoder keeps it in
/// registers: a reader that the refill borrowed would sit in memory, and every
/// code would wait on its store and reload.
#[inline(always)]
fn refill(input: &[u8], pos: usize, buf: u64, count: u32) -> (usize, u64, u32) {
    if let Some(word) = input.get(pos..pos + 8) {
        let word = u64::from_be_bytes(word.try_into().expect("eight bytes"));
        let take = (63 - count) / 8;
        (pos + take as usize, buf | word >> count, count + take * 8)
    } else {
        refill_tail(input, pos, buf, count)
    }
}

/// [`refill`] within eight bytes of the end of the input.
#[cold]
#[inline(never)]
fn refill_tail(input: &[u8], mut pos: usize, mut buf: u64, mut count: u32) -> (usize, u64, u32) {
    while count <= 56 && pos < input.len() {
        buf |= u64::from(input[pos]) << (56 - count);
        pos += 1;
        count += 8;
    }
    (pos, buf, count)
}

/// Copy the `len`-byte string at `src` to `dst`, where the whole string lies
/// before `dst` (`src + len <= dst`) and `out` holds [`SLACK`] bytes past what
/// is written.
///
/// A short string moves as one block, read whole into a register and then
/// written: its first `len` bytes all come from before `dst`, so they are
/// right however far the block reaches into `dst`, and the bytes after them
/// are overwritten by what is decoded next. The block goes through a
/// fixed-size array, which compiles to a register load and store wherever the
/// crate's code lands, where a slice copy can become a call.
#[inline(always)]
fn copy_string(out: &mut [u8], src: usize, dst: usize, len: usize) {
    if len <= 8 {
        let word: [u8; 8] = out[src..src + 8].try_into().expect("eight bytes");
        out[dst..dst + 8].copy_from_slice(&word);
    } else if len <= SLACK {
        let block: [u8; SLACK] = out[src..src + SLACK].try_into().expect("SLACK bytes");
        out[dst..dst + SLACK].copy_from_slice(&block);
    } else {
        let (done, ahead) = out.split_at_mut(dst);
        ahead[..len].copy_from_slice(&done[src..src + len]);
    }
}

thread_local! {
    /// Per-thread LZW string table, avoiding a 32 KiB heap allocation and
    /// zero-fill on every tile.
    static TABLE: std::cell::RefCell<Option<Box<[u64; MAX_CODES]>>> = const { std::cell::RefCell::new(None) };
}

/// Decode `input`, stopping once `len` bytes are out when it is given.
///
/// Each table entry names where its string already sits in the output, its
/// first occurrence, so emitting a code copies one run of bytes instead of
/// walking a chain of prefixes. A new entry is the previous string plus the
/// first byte of the current one, and since the current string follows the
/// previous one in the output, that is the previous string's run made one
/// byte longer.
fn decode(input: &[u8], len: Option<usize>) -> Result<Vec<u8>> {
    match len {
        Some(len) => decode_tiff_sized(input, len),
        None => decode_tiff_up_to(input, usize::MAX),
    }
}

/// Double `out`, for a decode whose size is not known, or give it what a
/// decode of `most` bytes needs when that is less.
#[cold]
#[inline(never)]
fn grow(out: &mut Vec<u8>, most: usize) {
    let len = (out.len() * 2).min(most.saturating_add(MAX_STRING + SLACK));
    out.reserve_exact(len - out.len());
    out.resize(len, 0);
}

/// Decode directly into a fixed-length output slice. Uses the unguarded fast
/// path while `MAX_STRING + SLACK` bytes remain, then a clamped tail loop for
/// the final bytes so no extra padding or scratch copy is needed.
fn decode_loop_slice(input: &[u8], out: &mut [u8]) -> Result<usize> {
    let limit = out.len();
    if limit == 0 {
        return Ok(0);
    }
    let fast_limit = limit.saturating_sub(MAX_STRING + SLACK);
    let mut table = TABLE
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_else(|| Box::new([0u64; MAX_CODES]));
    let (mut pos, mut buf, mut count) = (0usize, 0u64, 0u32);
    let (mut width, mut next) = (9u32, FIRST);
    let (mut prev, mut prev_len) = (0usize, 0usize);
    let mut p = 0usize;
    let mut bad = false;
    let mut ended = false;

    while p < fast_limit {
        if count < width {
            (pos, buf, count) = refill(input, pos, buf, count);
            if count < width {
                ended = true;
                break;
            }
        }
        let code = (buf >> (64 - width)) as usize;
        buf <<= width;
        count -= width;
        let n = if code < CLEAR {
            out[p] = code as u8;
            1
        } else if code >= FIRST && code < next {
            let entry = table[code];
            let n = (entry & 0xffff) as usize;
            copy_string(out, (entry >> 16) as usize, p, n);
            n
        } else if code == CLEAR {
            (width, next, prev_len) = (9, FIRST, 0);
            continue;
        } else if code == EOI {
            ended = true;
            break;
        } else if code == next && prev_len > 0 {
            copy_string(out, prev, p, prev_len);
            out[p + prev_len] = out[prev];
            prev_len + 1
        } else {
            bad = true;
            ended = true;
            break;
        };
        if prev_len > 0 && next < MAX_CODES {
            table[next] = ((prev as u64) << 16) | (prev_len + 1) as u64;
            next += 1;
            if next + 1 == 1 << width && width < 12 {
                width += 1;
            }
        }
        (prev, prev_len) = (p, n);
        p += n;
    }

    if !ended {
        while p < limit {
            if count < width {
                (pos, buf, count) = refill(input, pos, buf, count);
                if count < width {
                    break;
                }
            }
            let code = (buf >> (64 - width)) as usize;
            buf <<= width;
            count -= width;
            let rem = limit - p;
            let n = if code < CLEAR {
                out[p] = code as u8;
                1
            } else if code >= FIRST && code < next {
                let entry = table[code];
                let n = (entry & 0xffff) as usize;
                let src = (entry >> 16) as usize;
                // Most strings are short, and all of a strip of a few rows is
                // decoded here.
                if n <= SLACK && rem >= SLACK {
                    copy_string(out, src, p, n);
                } else {
                    let take = n.min(rem);
                    let (done, ahead) = out.split_at_mut(p);
                    ahead[..take].copy_from_slice(&done[src..src + take]);
                }
                n
            } else if code == CLEAR {
                (width, next, prev_len) = (9, FIRST, 0);
                continue;
            } else if code == EOI {
                break;
            } else if code == next && prev_len > 0 {
                let take = prev_len.min(rem);
                let (done, ahead) = out.split_at_mut(p);
                ahead[..take].copy_from_slice(&done[prev..prev + take]);
                if prev_len < rem {
                    out[p + prev_len] = out[prev];
                }
                prev_len + 1
            } else {
                bad = true;
                break;
            };
            if prev_len > 0 && next < MAX_CODES {
                table[next] = ((prev as u64) << 16) | (prev_len + 1) as u64;
                next += 1;
                if next + 1 == 1 << width && width < 12 {
                    width += 1;
                }
            }
            (prev, prev_len) = (p, n);
            p = p.saturating_add(n);
        }
    }

    TABLE.with(|cell| *cell.borrow_mut() = Some(table));
    if bad && p == 0 {
        return Err(Error::Decode("LZW: a code past the end of the table".into()));
    }
    Ok(p.min(limit))
}

/// How a decode into a growing buffer ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    /// At the Clear code it was to end at.
    Met,
    /// At an end-of-information code, the end of the input, or enough bytes.
    Done,
    /// At a code that is not in the table.
    Bad,
}

/// Decode `input` from bit `from` on into `out`, whose contents and length do
/// not matter, up to a Clear code at bit `to`, the end of the stream, or at
/// least `most` bytes.
fn decode_growing(input: &[u8], from: usize, to: Option<usize>, most: usize, out: &mut Vec<u8>) -> End {
    let mut table = TABLE
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_else(|| Box::new([0u64; MAX_CODES]));
    let coded = to.map_or(input.len(), |to| to.div_ceil(8)) - from / 8;
    out.resize(out.capacity().max(coded.saturating_mul(2) + MAX_STRING + SLACK), 0);
    let (mut pos, mut buf, mut count) = refill(input, from / 8, 0, 0);
    let skip = (from % 8) as u32;
    (buf, count) = (buf << skip, count.saturating_sub(skip));
    let (mut width, mut next) = (9u32, FIRST);
    let (mut prev, mut prev_len) = (0usize, 0usize);
    let mut p = 0usize;
    let end = loop {
        if count < width {
            (pos, buf, count) = refill(input, pos, buf, count);
            if count < width {
                break End::Done;
            }
        }
        let code = (buf >> (64 - width)) as usize;
        buf <<= width;
        count -= width;
        if p + MAX_STRING + SLACK > out.len() {
            if p >= most {
                break End::Done;
            }
            grow(out, most);
        }
        let n = if code < CLEAR {
            out[p] = code as u8;
            1
        } else if code >= FIRST && code < next {
            let entry = table[code];
            let n = (entry & 0xffff) as usize;
            copy_string(out, (entry >> 16) as usize, p, n);
            n
        } else if code == CLEAR {
            if to == Some(8 * pos - (count + width) as usize) {
                break End::Met;
            }
            (width, next, prev_len) = (9, FIRST, 0);
            continue;
        } else if code == EOI {
            break End::Done;
        } else if code == next && prev_len > 0 {
            copy_string(out, prev, p, prev_len);
            out[p + prev_len] = out[prev];
            prev_len + 1
        } else {
            break End::Bad;
        };
        if prev_len > 0 && next < MAX_CODES {
            table[next] = ((prev as u64) << 16) | (prev_len + 1) as u64;
            next += 1;
            if next + 1 == 1 << width && width < 12 {
                width += 1;
            }
        }
        (prev, prev_len) = (p, n);
        p += n;
    };
    TABLE.with(|cell| *cell.borrow_mut() = Some(table));
    out.truncate(p);
    end
}

/// Encode one TIFF-LZW strip or tile from raw bytes.
///
/// The mirror of [`decode_tiff`], in the same dialect, so the two are exact
/// inverses.
///
/// # Errors
///
/// [`Error::Decode`] when encoding fails.
pub fn encode_tiff(input: &[u8]) -> Result<Vec<u8>> {
    weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
        .encode(input)
        .map_err(|e| Error::Decode(format!("LZW encode: {e}").into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_tiff_lzw() {
        let data: Vec<u8> = (0..=255u8).cycle().take(4096).collect();
        let encoded = encode_tiff(&data).expect("encode");
        let decoded = decode_tiff(&encoded).expect("decode");
        assert_eq!(decoded, data);
    }

    #[test]
    fn sized_decode_matches_the_truncated_full_decode() {
        let data: Vec<u8> = (0u32..50_000).map(|i| ((i / 3) ^ (i >> 7)) as u8).collect();
        let encoded = encode_tiff(&data).expect("encode");
        assert_eq!(decode_tiff_sized(&encoded, data.len()).unwrap(), data);
        // A shorter declared size keeps the head; a longer one comes back short.
        assert_eq!(decode_tiff_sized(&encoded, 1000).unwrap(), data[..1000]);
        assert_eq!(decode_tiff_sized(&encoded, data.len() + 64).unwrap(), data);
        // Trailing junk after the data is accepted, as by decode_tiff.
        let mut junk = encoded.clone();
        junk.extend_from_slice(&[0xFF; 16]);
        assert_eq!(decode_tiff_sized(&junk, data.len()).unwrap(), data);
    }

    /// A strip of a few rows is decoded without the room the fast loop needs,
    /// and stops at its last byte wherever in a string that is.
    #[test]
    fn a_short_output_is_the_start_of_the_full_decode() {
        let mut state = 0x9e37_79b9_u32;
        let mut next = |n: usize| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as usize % n
        };
        for round in 0..if cfg!(miri) { 6 } else { 400 } {
            let len = 1 + next(6000);
            let mut data = Vec::with_capacity(len);
            while data.len() < len {
                let (value, step, run) = (next(256), next(3), 1 + next(60));
                data.extend((0..run).map(|i| (value + i * step) as u8));
            }
            data.truncate(len);
            let coded = encode_tiff(&data).unwrap();
            for size in [len, len.saturating_sub(1), len + 1 + next(40), next(len + 1), next(len + 1).min(40)] {
                let mut out = vec![7; size];
                let n = decode_loop_slice(&coded, &mut out).unwrap();
                assert_eq!(n, size.min(len), "round {round}: {size} of {len} bytes");
                assert!(out[..n] == data[..n], "round {round}: {size} of {len} bytes");
            }
        }
    }

    /// A stream that stands for far more than its caller can use gives the
    /// head of it, in memory for the head alone.
    #[test]
    fn a_decode_up_to_a_size_neither_goes_past_it_nor_grows_past_it() {
        let data: Vec<u8> = (0..4u32 << 20).map(|i| (i >> 16) as u8).collect();
        let encoded = encode_tiff(&data).expect("encode");
        assert!(encoded.len() < data.len() / 100);
        for most in [0, 1, 5000, 65_536, 1_000_003, data.len() - 1, data.len(), data.len() + 9, usize::MAX] {
            let got = decode_tiff_up_to(&encoded, most).expect("decode");
            assert!(got == data[..most.min(data.len())], "{most}");
            if most < data.len() {
                let room = most + 2 * encoded.len() + MAX_STRING + SLACK;
                assert!(got.capacity() <= room, "{} bytes set aside for {most}", got.capacity());
            }
        }
        // As with no size given, junk after the data ends it and junk before
        // it is an error.
        assert_eq!(decode_tiff_up_to(&[&encode_tiff(&data[..100]).unwrap()[..], &[0xFF; 8]].concat(), 200).unwrap(), data[..100]);
        assert!(decode_tiff_up_to(&[0xFF; 8], 200).is_err());
    }

    /// Incompressible input must still round-trip, because LZW can expand and
    /// a writer that assumed otherwise would truncate.
    #[test]
    fn roundtrip_survives_incompressible_input() {
        let data: Vec<u8> = (0u32..3000).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let encoded = encode_tiff(&data).expect("encode");
        assert_eq!(decode_tiff(&encoded).expect("decode"), data);
    }

    /// Whether a decode in parts is the decode in one, for streams as an
    /// encoder makes them, longer or shorter than the buffer, and damaged.
    /// Most have to decode in parts for that to say anything.
    #[test]
    fn a_decode_in_parts_is_the_decode_in_one() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 16) as usize % n
        };
        let (mut done, mut whole) = (0, 0);
        for round in 0..200u32 {
            // Runs of steps and of noise, so that strings are short and long.
            let len = 60_000 + next(200_000);
            let mut data = Vec::with_capacity(len);
            while data.len() < len {
                let (step, noise, from) = (next(4), 1 + next(40), next(256));
                data.extend((0..1 + next(20_000)).map(|i| (from + i * step + next(noise)) as u8));
            }
            data.truncate(len);
            let mut coded = encode_tiff(&data).unwrap();
            let sound = !round.is_multiple_of(4);
            if !sound {
                for _ in 0..1 + next(3) {
                    let at = next(coded.len());
                    coded[at] = next(256) as u8;
                }
                if next(3) == 0 {
                    coded.truncate(next(coded.len()));
                }
            }
            let size = [len, len / 2 + next(len / 2), len + next(5000)][next(3)];
            let (mut one, mut apart) = (vec![1; size], vec![2; size]);
            let n = decode_loop_slice(&coded, &mut one);
            let threads = [2, 3, 8][next(3)];
            whole += u32::from(sound);
            if let Some(m) = decode_in_parts(&coded, &mut apart, threads, 9000) {
                done += u32::from(sound);
                assert_eq!(n.unwrap(), m, "round {round}");
                assert!(one[..m] == apart[..m], "round {round}: {threads} threads, {size} of {len} bytes");
            }
        }
        assert!(10 * done >= 9 * whole, "{done} of {whole} sound streams decoded in parts");
    }

    /// Two Clear codes that seem to start ten bits apart, each with valid
    /// codes after it, the first where a part starts and the second where the
    /// next one does. The second lies inside the first, so no decode from
    /// after the first can end at it, and the part between them is not
    /// decoded at all: its buffer is never given any memory.
    #[test]
    fn a_clear_code_inside_another_ends_no_part() {
        // Three parts of `least` bytes. Ones up to two bits before the third
        // part, then 0001 0000 0000 twice, the second from bit 10 of the
        // first, then zeros, which are literals at any width.
        let least = 40_000;
        let mut input = vec![0xFFu8; 3 * least];
        let first = 8 * 2 * least - 2;
        input[first / 8] = 0xFC;
        input[2 * least..].fill(0);
        for bit in [first + 3, first + 13] {
            input[bit / 8] |= 0x80 >> (bit % 8);
        }
        assert_eq!(find_clear(&input, 8 * least), Some(first));
        assert_eq!(find_clear(&input, 8 * 2 * least), Some(first + 10));

        KEPT.with(|k| k.borrow_mut().clear());
        let mut out = vec![0u8; 1 << 20];
        // The first part's ones are no codes, so the parts do not meet.
        assert_eq!(decode_in_parts(&input, &mut out, 3, least), None);
        let untouched = KEPT.with(|k| k.borrow().iter().filter(|b| b.capacity() == 0).count());
        assert_eq!(untouched, 1, "the part between the two codes was decoded");
    }

    /// Pack `codes` MSB-first at `width` bits each, as a minimal TIFF-LZW
    /// writer that is enough to build a stream by hand.
    fn pack(codes: &[u16], width: u32) -> Vec<u8> {
        let mut out = Vec::new();
        let (mut acc, mut n) = (0u32, 0u32);
        for &c in codes {
            acc = (acc << width) | u32::from(c);
            n += width;
            while n >= 8 {
                out.push((acc >> (n - 8)) as u8);
                n -= 8;
            }
        }
        if n > 0 {
            out.push((acc << (8 - n)) as u8);
        }
        out
    }

    /// A stream that ends by running out of input, with no end-of-information
    /// code, must still decode.
    ///
    /// The all-at-once path rejects this shape, which is why `decode_tiff`
    /// drives the decoder incrementally.
    #[test]
    fn a_stream_without_an_eoi_code_still_decodes() {
        // Clear, then three literals, and nothing else. 256 is Clear, 257 EOI.
        let with_eoi = pack(&[256, 65, 66, 67, 257], 9);
        let without = pack(&[256, 65, 66, 67], 9);
        assert_eq!(decode_tiff(&with_eoi).expect("with EOI"), b"ABC");
        assert_eq!(decode_tiff(&without).expect("without EOI"), b"ABC");
    }

    /// Trailing junk after the data must not lose the data. The stream here is
    /// a complete tile followed by a bad code.
    #[test]
    fn a_bad_code_after_real_output_keeps_the_output() {
        // Clear, three literals, then a code no table can contain.
        let stream = pack(&[256, 65, 66, 67, 300], 9);
        assert_eq!(decode_tiff(&stream).expect("keeps what decoded"), b"ABC");
    }

    /// The incremental weezl decode this module used before, as the oracle.
    fn weezl_decode(input: &[u8]) -> Option<Vec<u8>> {
        use weezl::LzwStatus;
        let mut decoder = weezl::decode::Decoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8);
        let (mut out, mut chunk, mut pos) = (Vec::new(), vec![0u8; 1 << 16], 0usize);
        loop {
            let r = decoder.decode_bytes(&input[pos.min(input.len())..], &mut chunk);
            pos += r.consumed_in;
            out.extend_from_slice(&chunk[..r.consumed_out]);
            match r.status {
                Ok(LzwStatus::Done) | Ok(LzwStatus::NoProgress) => return Some(out),
                Ok(LzwStatus::Ok) if r.consumed_in == 0 && r.consumed_out == 0 => return Some(out),
                Ok(LzwStatus::Ok) => {}
                Err(_) => return (!out.is_empty()).then_some(out),
            }
        }
    }

    /// A deterministic generator of byte strings from flat noise to long
    /// runs, so the table fills, widens through every code size and clears.
    fn samples() -> Vec<Vec<u8>> {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rand = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut out = vec![Vec::new(), vec![0], vec![7; 100_000]];
        for (n, alphabet) in [(1000usize, 256u64), (70_000, 4), (200_000, 16), (300_000, 256), (65_536, 2)] {
            out.push((0..n).map(|_| (rand() % alphabet) as u8).collect());
        }
        // 16-bit samples drifting slowly, as fluorescence planes look.
        let mut v = 1000i32;
        out.push(
            (0..150_000)
                .flat_map(|_| {
                    v = (v + (rand() % 7) as i32 - 3).clamp(0, 65535);
                    (v as u16).to_le_bytes()
                })
                .collect(),
        );
        out
    }

    #[test]
    fn decodes_every_stream_as_weezl_does() {
        for data in samples() {
            let encoded = encode_tiff(&data).expect("encode");
            assert_eq!(decode_tiff(&encoded).unwrap(), data, "{} bytes", data.len());
            assert_eq!(decode_tiff_sized(&encoded, data.len()).unwrap(), data);
            // Cut anywhere, the stream decodes to what weezl makes of it.
            for cut in [1, 2, 3, 17, encoded.len() / 3, encoded.len().saturating_sub(1)] {
                let part = &encoded[..cut.min(encoded.len())];
                assert_eq!(decode_tiff(part).ok(), weezl_decode(part), "cut at {cut} of {}", encoded.len());
            }
        }
    }

    #[test]
    fn garbage_decodes_as_weezl_does() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for n in 0..2000usize {
            let bytes: Vec<u8> = (0..(n % 300) + 1)
                .map(|_| {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    (seed >> 56) as u8
                })
                .collect();
            assert_eq!(decode_tiff(&bytes).ok(), weezl_decode(&bytes), "stream {n}: {bytes:02x?}");
        }
    }

    /// Valid codes at TIFF's early-switching widths, never clearing, so the
    /// table fills and the stream runs on past it, with now and then the code
    /// being defined.
    #[test]
    fn a_full_table_without_a_clear_decodes_as_weezl_does() {
        let mut seed = 0x1234_5678_9abc_def1u64;
        for run in 0..20u64 {
            let (mut out, mut acc, mut n) = (Vec::new(), 0u64, 0u32);
            let (mut next, mut width, mut first) = (FIRST as u64, 9u32, true);
            for _ in 0..6000 + run * 37 {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let r = seed >> 33;
                let code = if first || r.is_multiple_of(5) {
                    r % 256
                } else if r.is_multiple_of(11) && next < MAX_CODES as u64 {
                    next
                } else {
                    FIRST as u64 + r % (next - FIRST as u64).max(1)
                };
                let code = if code >= next && !(code == next && !first) { r % 256 } else { code };
                acc = (acc << width) | code;
                n += width;
                while n >= 8 {
                    out.push((acc >> (n - 8)) as u8);
                    n -= 8;
                }
                if !first && next < MAX_CODES as u64 {
                    next += 1;
                    if next + 1 == 1 << width && width < 12 {
                        width += 1;
                    }
                }
                first = false;
            }
            let got = decode_tiff(&out).unwrap();
            assert!(got.len() >= 6000, "run {run} stopped after {} bytes", got.len());
            assert_eq!(Some(got), weezl_decode(&out), "run {run}");
        }
    }

    /// Leniency has a floor. A stream that produces nothing is still an error,
    /// because there is no output for a caller's size check to reject.
    #[test]
    fn corruption_before_any_output_is_still_an_error() {
        assert!(decode_tiff(&pack(&[300, 65], 9)).is_err());
    }
}

