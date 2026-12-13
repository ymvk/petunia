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

use petunia_core::{Error, Result};

/// Decode one TIFF-LZW strip or tile into raw bytes.
///
/// Tolerates a stream that ends by running out of input, or that carries junk
/// after the data, leaving the size judgement to the caller.
///
/// # Errors
///
/// [`Error::Decode`] when the stream fails before producing any output.
pub fn decode_tiff(input: &[u8]) -> Result<Vec<u8>> {
    decode(input, None)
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
    decode_loop_slice(input, out)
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
        None => decode_loop_growing(input),
    }
}

/// Double `out`, for a decode whose size is not known.
#[cold]
#[inline(never)]
fn grow(out: &mut Vec<u8>) {
    out.resize(out.len() * 2, 0);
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
                let take = n.min(rem);
                let (done, ahead) = out.split_at_mut(p);
                ahead[..take].copy_from_slice(&done[src..src + take]);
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

/// Unsized TIFF-LZW decode into a growing buffer.
fn decode_loop_growing(input: &[u8]) -> Result<Vec<u8>> {
    let mut table = TABLE
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_else(|| Box::new([0u64; MAX_CODES]));
    let mut out = vec![0u8; input.len().saturating_mul(2) + MAX_STRING + SLACK];
    let (mut pos, mut buf, mut count) = (0usize, 0u64, 0u32);
    let (mut width, mut next) = (9u32, FIRST);
    let (mut prev, mut prev_len) = (0usize, 0usize);
    let mut p = 0usize;
    let mut bad = false;
    loop {
        if count < width {
            (pos, buf, count) = refill(input, pos, buf, count);
            if count < width {
                break;
            }
        }
        let code = (buf >> (64 - width)) as usize;
        buf <<= width;
        count -= width;
        if p + MAX_STRING + SLACK > out.len() {
            grow(&mut out);
        }
        let n = if code < CLEAR {
            out[p] = code as u8;
            1
        } else if code >= FIRST && code < next {
            let entry = table[code];
            let n = (entry & 0xffff) as usize;
            copy_string(&mut out, (entry >> 16) as usize, p, n);
            n
        } else if code == CLEAR {
            (width, next, prev_len) = (9, FIRST, 0);
            continue;
        } else if code == EOI {
            break;
        } else if code == next && prev_len > 0 {
            copy_string(&mut out, prev, p, prev_len);
            out[p + prev_len] = out[prev];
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
        p += n;
    }
    TABLE.with(|cell| *cell.borrow_mut() = Some(table));
    if bad && p == 0 {
        return Err(Error::Decode("LZW: a code past the end of the table".into()));
    }
    out.truncate(p);
    Ok(out)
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

    /// Incompressible input must still round-trip, because LZW can expand and
    /// a writer that assumed otherwise would truncate.
    #[test]
    fn roundtrip_survives_incompressible_input() {
        let data: Vec<u8> = (0u32..3000).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let encoded = encode_tiff(&data).expect("encode");
        assert_eq!(decode_tiff(&encoded).expect("decode"), data);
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

