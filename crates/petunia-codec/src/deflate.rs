// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! DEFLATE, zlib and gzip inflate, plus the one place petunia deflates.
//!
//! Covers TIFF Deflate (compression `8`) and Adobe Deflate (`32946`), both
//! zlib-wrapped, and the raw headerless variant some producers emit. Both
//! decode whole, with the stream and a buffer for its output in hand at once.
//! That suits tiles and strips, whose decoded size is known before they are
//! read.

use petunia_core::{Error, Result};

mod inflate;
use inflate::Fail;

/// How a DEFLATE stream is wrapped.
#[derive(Clone, Copy)]
enum Wrap {
    /// A two-byte zlib header before the stream and its Adler-32 checksum
    /// after (RFC 1950).
    Zlib,
    /// A gzip header before the stream, and the CRC-32 and length of what it
    /// holds after (RFC 1952).
    Gzip,
    /// The bare stream.
    Raw,
}

/// Decode the `wrap` stream `input` into `out`, returning the bytes written.
fn decode(input: &[u8], out: &mut [u8], wrap: Wrap) -> std::result::Result<usize, Fail> {
    match wrap {
        Wrap::Zlib => decode_zlib(input, out),
        Wrap::Gzip => decode_gzip(input, out),
        Wrap::Raw => Ok(inflate::inflate(input, out)?.1),
    }
}

/// [`decode`] of every member of a gzip value, one after another (RFC 1952,
/// 2.2). Most values are one, and a writer on several threads makes more.
/// Bytes after the last that do not start another are left, as padding is.
fn decode_gzip(mut input: &[u8], out: &mut [u8]) -> std::result::Result<usize, Fail> {
    let mut written = 0;
    loop {
        let (taken, n) = decode_member(input, &mut out[written..])?;
        written += n;
        input = &input[taken..];
        if !input.starts_with(&[0x1f, 0x8b]) {
            return Ok(written);
        }
    }
}

/// Decode the gzip member `input` starts with, returning the bytes it takes
/// and those it holds.
fn decode_member(input: &[u8], out: &mut [u8]) -> std::result::Result<(usize, usize), Fail> {
    let start = gzip_header(input)?;
    let (end, n) = inflate::inflate(&input[start..], out)?;
    let trailer = input.get(start + end..).and_then(|t| t.first_chunk::<8>()).ok_or(Fail::Malformed("the stream stops before its checksum"))?;
    let (crc, len) = trailer.split_at(4);
    // Of the length, the member states the low 32 bits.
    if len != (n as u32).to_le_bytes() || crc != petunia_kernels::crc::crc32(&out[..n]).to_le_bytes() {
        return Err(Fail::Malformed("the checksum does not match"));
    }
    Ok((start + end + 8, n))
}

/// The length of the gzip header `input` starts with.
fn gzip_header(input: &[u8]) -> std::result::Result<usize, Fail> {
    const SHORT: Fail = Fail::Malformed("the gzip header is cut short");
    let &[0x1f, 0x8b, 8, flags, ..] = input else {
        return Err(Fail::Malformed("no gzip header"));
    };
    // They may say that the header has fields this does not know to pass over.
    if flags & 0xE0 != 0 {
        return Err(Fail::Malformed("the gzip header sets reserved flags"));
    }
    let mut at = 10;
    // An extra field, a name, a comment and the header's own checksum.
    if flags & 4 != 0 {
        let len = input.get(at..).and_then(|h| h.first_chunk::<2>()).ok_or(SHORT)?;
        at += 2 + usize::from(u16::from_le_bytes(*len));
    }
    for text in [8, 16] {
        if flags & text != 0 {
            at += 1 + input.get(at..).and_then(|h| h.iter().position(|&b| b == 0)).ok_or(SHORT)?;
        }
    }
    let header = input.get(..at).ok_or(SHORT)?;
    if flags & 2 != 0 {
        let sum = input[at..].first_chunk::<2>().ok_or(SHORT)?;
        if u16::from_le_bytes(*sum) != petunia_kernels::crc::crc32(header) as u16 {
            return Err(Fail::Malformed("the gzip header's checksum does not match"));
        }
        at += 2;
    }
    Ok(at)
}

/// [`decode`] of a zlib stream.
fn decode_zlib(input: &[u8], out: &mut [u8]) -> std::result::Result<usize, Fail> {
    let &[cmf, flg, ..] = input else {
        return Err(Fail::Malformed("no zlib header"));
    };
    if cmf & 0x0f != 8 || cmf >> 4 > 7 || (u16::from(cmf) << 8 | u16::from(flg)) % 31 != 0 {
        return Err(Fail::Malformed("not a zlib header"));
    }
    if flg & 0x20 != 0 {
        return Err(Fail::Malformed("the stream needs a preset dictionary"));
    }
    let (end, n) = inflate::inflate(&input[2..], out)?;
    let check = input.get(2 + end..2 + end + 4).ok_or(Fail::Malformed("the stream stops before its checksum"))?;
    if u32::from_be_bytes(check.try_into().expect("four bytes")) != inflate::adler32(&out[..n]) {
        return Err(Fail::Malformed("the checksum does not match"));
    }
    Ok(n)
}

/// The error for `fail`, with `room` the bytes the output had.
fn error(wrap: Wrap, fail: Fail, room: usize) -> Error {
    let kind = match wrap {
        Wrap::Zlib => "zlib",
        Wrap::Gzip => "gzip",
        Wrap::Raw => "raw",
    };
    let what = match fail {
        Fail::Full => format!("the stream holds more than {room} bytes"),
        Fail::Malformed(what) => what.to_string(),
    };
    Error::Decode(format!("deflate ({kind}): {what}").into())
}

/// The most a decode grows its buffer to past the size it was asked for,
/// 1 GiB. A stream that holds more is refused: a few megabytes of DEFLATE can
/// claim a thousand times as many, and a caller with a use for that much
/// knows the size and asks for it.
const GROWTH_LIMIT: usize = 1 << 30;

/// Decode `input` into a buffer of `size` bytes, doubling it while the stream
/// holds more, and trimmed to what it held.
fn decode_vec(input: &[u8], size: usize, wrap: Wrap) -> Result<Vec<u8>> {
    decode_vec_within(input, size, wrap, GROWTH_LIMIT)
}

/// [`decode_vec`], growing to no more than `limit` bytes, or `size` where
/// that is more.
fn decode_vec_within(input: &[u8], size: usize, wrap: Wrap, limit: usize) -> Result<Vec<u8>> {
    // No DEFLATE stream holds more than 1032 times its own length: its
    // longest match is 258 bytes, and takes two bits at the least. So a
    // size past that, which a damaged file may state, is not set aside.
    let possible = input.len().saturating_mul(1032).saturating_add(4096);
    let most = possible.min(limit.max(size));
    let mut size = size.min(possible);
    loop {
        let mut out = petunia_kernels::mem::zeroed(size);
        match decode(input, &mut out, wrap) {
            Ok(n) => {
                out.truncate(n);
                return Ok(out);
            }
            Err(Fail::Full) if size < most => size = size.saturating_mul(2).max(4096).min(most),
            Err(fail) => return Err(error(wrap, fail, size)),
        }
    }
}

/// Inflate a zlib-wrapped DEFLATE stream, verifying its Adler-32 checksum.
///
/// # Errors
///
/// [`Error::Decode`] when the stream is malformed or fails its checksum.
pub fn inflate_zlib(input: &[u8]) -> Result<Vec<u8>> {
    decode_vec(input, input.len().saturating_mul(4), Wrap::Zlib)
}

/// [`inflate_zlib`], refusing a stream that holds more than `limit` bytes, for
/// a value whose size a file does not state but no real one passes.
///
/// # Errors
///
/// [`Error::Decode`] when the stream is malformed, fails its checksum or holds
/// more than `limit` bytes.
pub fn inflate_zlib_within(input: &[u8], limit: usize) -> Result<Vec<u8>> {
    decode_vec_within(input, input.len().saturating_mul(4).min(limit), Wrap::Zlib, limit)
}

/// Inflate a raw, headerless DEFLATE stream.
///
/// # Errors
///
/// [`Error::Decode`] when the stream is malformed.
pub fn inflate_raw(input: &[u8]) -> Result<Vec<u8>> {
    decode_vec(input, input.len().saturating_mul(4), Wrap::Raw)
}

/// Inflate a zlib-wrapped DEFLATE stream whose decoded length is known.
///
/// Decodes into a buffer of exactly `len` bytes, so a stream of the expected
/// length needs one pass and the result carries no spare capacity. A stream
/// that decodes to more or fewer bytes comes back at its own length, as from
/// [`inflate_zlib`], for the caller's size check.
///
/// # Errors
///
/// [`Error::Decode`] when the stream is malformed or fails its checksum.
pub fn inflate_zlib_sized(input: &[u8], len: usize) -> Result<Vec<u8>> {
    decode_vec(input, len, Wrap::Zlib)
}

/// Inflate a raw, headerless DEFLATE stream whose decoded length is known.
///
/// The sized counterpart of [`inflate_raw`], with the contract of
/// [`inflate_zlib_sized`].
///
/// # Errors
///
/// [`Error::Decode`] when the stream is malformed.
pub fn inflate_raw_sized(input: &[u8], len: usize) -> Result<Vec<u8>> {
    decode_vec(input, len, Wrap::Raw)
}

/// Inflate a zlib-wrapped DEFLATE stream into `out`, verifying its Adler-32
/// checksum, and return the bytes written. What lies in `out` past them may be
/// overwritten.
///
/// # Errors
///
/// [`Error::Decode`] when the stream is malformed, fails its checksum, or
/// holds more than `out.len()` bytes.
pub fn inflate_zlib_into(input: &[u8], out: &mut [u8]) -> Result<usize> {
    decode(input, out, Wrap::Zlib).map_err(|fail| error(Wrap::Zlib, fail, out.len()))
}

/// Inflate every member of a gzip value into `out`, one after another, each
/// held to its CRC-32 and length, and return the bytes written. What lies in
/// `out` past them may be overwritten.
///
/// # Errors
///
/// [`Error::Decode`] when the header or the stream is malformed, the checksum
/// or a length differs, or the members hold more than `out.len()` bytes.
pub fn inflate_gzip_into(input: &[u8], out: &mut [u8]) -> Result<usize> {
    decode(input, out, Wrap::Gzip).map_err(|fail| error(Wrap::Gzip, fail, out.len()))
}

/// Inflate a raw, headerless DEFLATE stream into `out` and return the bytes
/// written. What lies in `out` past them may be overwritten.
///
/// # Errors
///
/// [`Error::Decode`] when the stream is malformed or holds more than
/// `out.len()` bytes.
pub fn inflate_raw_into(input: &[u8], out: &mut [u8]) -> Result<usize> {
    decode(input, out, Wrap::Raw).map_err(|fail| error(Wrap::Raw, fail, out.len()))
}

/// Deflate into a zlib-wrapped stream, with `level` in `0..=10`.
///
/// The only compressing primitive here. A PNG `IDAT` chunk is exactly a zlib
/// stream, so this lets petunia write a PNG without an image-encoding
/// dependency.
pub fn compress_zlib(input: &[u8], level: u8) -> Vec<u8> {
    miniz_oxide::deflate::compress_to_vec_zlib(input, level.min(10))
}

/// Deflate into a zlib-wrapped stream appended directly onto `out`, with
/// `level` in `0..=10`.
pub fn compress_zlib_into(input: &[u8], level: u8, out: &mut Vec<u8>) {
    compress_zlib_to(input, level, |piece| out.extend_from_slice(piece));
}

/// Deflate into a zlib-wrapped stream handed to `put` piece by piece, with
/// `level` in `0..=10`.
pub(crate) fn compress_zlib_to(input: &[u8], level: u8, mut put: impl FnMut(&[u8])) {
    use miniz_oxide::deflate::core::{
        CompressorOxide, TDEFLFlush, compress_to_output, create_comp_flags_from_zip_params,
        deflate_flags::TDEFL_WRITE_ZLIB_HEADER,
    };
    let flags = create_comp_flags_from_zip_params(i32::from(level.min(10)), 15, 0) | TDEFL_WRITE_ZLIB_HEADER;
    let mut c = CompressorOxide::new(flags);
    compress_to_output(&mut c, input, TDEFLFlush::Finish, |piece| {
        put(piece);
        true
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_zlib() {
        let data: Vec<u8> = (0..4096u32).map(|x| (x * 31) as u8).collect();
        let comp = miniz_oxide::deflate::compress_to_vec_zlib(&data, 6);
        assert_eq!(inflate_zlib(&comp).unwrap(), data);
    }

    /// A stream that holds far more than it is long is decoded while it fits
    /// the growth limit and refused past it, and a size no stream of its
    /// length could hold is not set aside.
    #[test]
    fn growth_stops_at_the_limit() {
        let data = vec![0u8; 3 << 20];
        let comp = compress_zlib(&data, 6);
        assert!(comp.len() < 8192, "three megabytes of zeros deflate to {} bytes", comp.len());
        assert_eq!(decode_vec_within(&comp, 16, Wrap::Zlib, 4 << 20).unwrap().len(), data.len());
        assert_eq!(decode_vec_within(&comp, 16, Wrap::Zlib, 3 << 20).unwrap().len(), data.len(), "exactly the limit");
        let refused = decode_vec_within(&comp, 16, Wrap::Zlib, 1 << 20);
        assert!(matches!(refused, Err(Error::Decode(_))), "past the limit");
        // A size asked for outright is honoured past the limit.
        assert_eq!(decode_vec_within(&comp, data.len(), Wrap::Zlib, 1 << 20).unwrap().len(), data.len());
        // A stated size of exabytes is cut to what the stream could hold.
        assert_eq!(inflate_zlib_sized(&comp, usize::MAX >> 1).unwrap().len(), data.len());
        // The public form holds to its limit from the first buffer on.
        assert_eq!(inflate_zlib_within(&comp, data.len()).unwrap().len(), data.len());
        assert!(inflate_zlib_within(&comp, data.len() - 1).is_err());
        assert!(inflate_zlib_within(&comp, comp.len()).is_err(), "a limit under the starting size");
        // Every stream is within the 1032-fold bound the cut relies on.
        assert!(data.len() <= comp.len() * 1032 + 4096);
    }

    #[test]
    fn sized_matches_unsized() {
        let data: Vec<u8> = (0..70_000u32).map(|x| (x / 7 * 13) as u8).collect();
        let z = miniz_oxide::deflate::compress_to_vec_zlib(&data, 6);
        let r = miniz_oxide::deflate::compress_to_vec(&data, 6);
        assert_eq!(inflate_zlib_sized(&z, data.len()).unwrap(), data);
        assert_eq!(inflate_raw_sized(&r, data.len()).unwrap(), data);
        // A declared length that is too small still decodes the whole stream.
        assert_eq!(inflate_zlib_sized(&z, 100).unwrap(), data);
        // One that is too large comes back short.
        let long = inflate_zlib_sized(&z, data.len() + 9).unwrap();
        assert_eq!(long, data);
        assert!(inflate_zlib_sized(b"not deflate", 64).is_err());
    }

    /// `data` as a gzip member with the header fields `flags` names.
    fn gzip(data: &[u8], flags: u8) -> Vec<u8> {
        let mut out = vec![0x1f, 0x8b, 8, flags, 1, 2, 3, 4, 0, 255];
        if flags & 4 != 0 {
            out.extend_from_slice(&[5, 0, b'e', b'x', b't', 0, b'a']);
        }
        if flags & 8 != 0 {
            out.extend_from_slice(b"name\0");
        }
        if flags & 16 != 0 {
            out.extend_from_slice(b"a comment\0");
        }
        if flags & 2 != 0 {
            let sum = petunia_kernels::crc::crc32(&out) as u16;
            out.extend_from_slice(&sum.to_le_bytes());
        }
        let zlib = compress_zlib(data, 6);
        out.extend_from_slice(&zlib[2..zlib.len() - 4]);
        out.extend_from_slice(&petunia_kernels::crc::crc32(data).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out
    }

    /// Every header a member can have reads, no flipped bit changes the bytes
    /// that come out, and a member cut short anywhere is an error.
    #[test]
    fn a_gzip_member_is_held_to_its_checksum() {
        let data: Vec<u8> = (0..3000u32).map(|i| ((i * i) >> 7) as u8 ^ (i % 11) as u8).collect();
        let mut out = vec![0; data.len() + 9];
        for flags in (0..32).filter(|f| f & 1 == 0) {
            let good = gzip(&data, flags);
            assert_eq!(inflate_gzip_into(&good, &mut out).unwrap(), data.len(), "flags {flags}");
            assert!(out[..data.len()] == data);
            let padded = [&good[..], &[0; 20]].concat();
            assert_eq!(inflate_gzip_into(&padded, &mut out).unwrap(), data.len(), "what follows a member is not read");
            for cut in 0..good.len() {
                assert!(inflate_gzip_into(&good[..cut], &mut out).is_err(), "flags {flags}, cut at {cut}");
            }
        }
        let good = gzip(&data, 0);
        for at in 0..good.len() {
            for bit in 0..8 {
                let mut bad = good.clone();
                bad[at] ^= 1 << bit;
                if let Ok(n) = inflate_gzip_into(&bad, &mut out) {
                    assert!(out[..n] == data, "byte {at} bit {bit}");
                }
            }
        }
        for at in [good.len() - 8, good.len() - 1] {
            let mut bad = good.clone();
            bad[at] ^= 1;
            let err = inflate_gzip_into(&bad, &mut out).unwrap_err().to_string();
            assert!(err.contains("gzip") && err.contains("checksum does not match"), "{err}");
        }
        let mut named = gzip(&data, 2 | 8);
        named[12] ^= 1;
        assert!(inflate_gzip_into(&named, &mut out).unwrap_err().to_string().contains("header's checksum"));
        assert!(inflate_gzip_into(&good, &mut out[..100]).unwrap_err().to_string().contains("more than 100"));
    }

    #[test]
    fn a_gzip_value_is_all_of_its_members() {
        let parts: [&[u8]; 4] = [b"one", b"", &[7; 5000], b"last"];
        let value: Vec<u8> = parts.iter().zip([0, 4, 8, 2]).flat_map(|(part, flags)| gzip(part, flags)).collect();
        let want = parts.concat();
        let mut out = vec![0; want.len()];
        for tail in [&[][..], &[0; 9], b"\x1f"] {
            assert_eq!(inflate_gzip_into(&[&value, tail].concat(), &mut out).unwrap(), want.len());
            assert!(out == want);
        }
        // A member after the first is held to its checksum and its room too.
        let mut bad = value.clone();
        *bad.last_mut().unwrap() ^= 1;
        assert!(inflate_gzip_into(&bad, &mut out).is_err());
        assert!(inflate_gzip_into(&value, &mut out[..want.len() - 1]).is_err());
        assert!(inflate_gzip_into(&value[..value.len() - 1], &mut out).is_err());
    }

    #[test]
    fn reserved_gzip_flags_are_refused() {
        for flag in [0x20, 0x40, 0x80] {
            let err = inflate_gzip_into(&gzip(b"some bytes", flag), &mut [0; 64]).unwrap_err().to_string();
            assert!(err.contains("reserved flags"), "{err}");
        }
    }

    /// A stream cut short, or whose checksum does not match, is an error, as
    /// is a declared length far below what the stream holds a reason to grow.
    #[test]
    fn zlib_errors_and_growth() {
        let data: Vec<u8> = (0..300_000u32).map(|x| (x.wrapping_mul(2_654_435_761) >> 20) as u8).collect();
        let z = miniz_oxide::deflate::compress_to_vec_zlib(&data, 6);
        assert_eq!(inflate_zlib_sized(&z, 10).unwrap(), data);
        assert_eq!(inflate_zlib(&z).unwrap(), data);
        assert!(inflate_zlib(&z[..z.len() / 2]).is_err(), "truncated");
        let mut bad = z.clone();
        let last = bad.len() - 1;
        bad[last] ^= 1;
        assert!(inflate_zlib(&bad).is_err(), "checksum");
        // Bytes after the stream's end are not part of it.
        let mut junk = z.clone();
        junk.extend_from_slice(&[0xAB; 32]);
        assert_eq!(inflate_zlib_sized(&junk, data.len()).unwrap(), data);
        // An empty payload.
        let empty = miniz_oxide::deflate::compress_to_vec_zlib(&[], 6);
        assert_eq!(inflate_zlib_sized(&empty, 0).unwrap(), Vec::<u8>::new());
    }

    #[test]
    fn roundtrip_raw() {
        let data: Vec<u8> = (0..4096u32).map(|x| (x * 17) as u8).collect();
        let comp = miniz_oxide::deflate::compress_to_vec(&data, 6);
        assert_eq!(inflate_raw(&comp).unwrap(), data);
    }

    /// A deterministic byte source for the test inputs.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// Inputs that reach every kind of block and match. They are noise, runs,
    /// short periods (matches that overlap their own output), text-like words,
    /// the longest matches, far and near distances, and skewed symbol
    /// frequencies whose codes run past the tables' primary width.
    fn inputs() -> Vec<(String, Vec<u8>)> {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut out = Vec::new();
        for len in [0usize, 1, 7, 100, 4095, 70_000, 300_000] {
            out.push((format!("noise {len}"), (0..len).map(|_| rng.next() as u8).collect()));
        }
        out.push(("zeros".into(), vec![0; 100_000]));
        for period in 1..=17usize {
            let pattern: Vec<u8> = (0..period).map(|_| rng.next() as u8).collect();
            out.push((format!("period {period}"), (0..20_000).map(|i| pattern[i % period]).collect()));
        }
        let words = ["slide", "tile", "level", "plane", "the", "a", "of", "pyramid", "channel"];
        let text: Vec<u8> =
            (0..40_000).flat_map(|_| [words[rng.below(words.len() as u64) as usize].as_bytes(), b" "].concat()).collect();
        out.push(("text".into(), text));
        let mut far = Vec::new();
        while far.len() < 200_000 {
            if far.len() > 40_000 && rng.below(3) == 0 {
                let back = 1 + rng.below(32_768.min(far.len() as u64)) as usize;
                let n = 3 + rng.below(300) as usize;
                for _ in 0..n {
                    far.push(far[far.len() - back]);
                }
            } else {
                far.push(rng.next() as u8);
            }
        }
        out.push(("far and near matches".into(), far));
        // Symbol k about twice as rare as k - 1, so the rarest codes are long.
        let skewed: Vec<u8> = (0..300_000).map(|_| (rng.next() | 1 << 40).trailing_zeros() as u8).collect();
        out.push(("skewed".into(), skewed));
        let mut mixed = Vec::new();
        for _ in 0..200 {
            let n = 1 + rng.below(3000) as usize;
            match rng.below(3) {
                0 => mixed.extend((0..n).map(|_| rng.next() as u8)),
                1 => mixed.extend(std::iter::repeat_n(rng.next() as u8, n)),
                _ => mixed.extend((0..n).map(|i| (i % 7) as u8)),
            }
        }
        out.push(("mixed".into(), mixed));
        out
    }

    /// `data` deflated with compressor `flags`, flushing every `flush_every`
    /// bytes with `flush` when given.
    fn deflate_with(data: &[u8], flags: u32, flush_every: Option<(usize, TDEFLFlush)>) -> Vec<u8> {
        let mut c = CompressorOxide::new(flags);
        let mut out = Vec::new();
        let step = flush_every.map_or(data.len().max(1), |(n, _)| n);
        let mut chunks = data.chunks(step).peekable();
        if chunks.peek().is_none() {
            let (status, _) = compress_to_output(&mut c, &[], TDEFLFlush::Finish, |b| {
                out.extend_from_slice(b);
                true
            });
            assert_eq!(status, TDEFLStatus::Done);
            return out;
        }
        while let Some(chunk) = chunks.next() {
            let flush = if chunks.peek().is_none() { TDEFLFlush::Finish } else { flush_every.map_or(TDEFLFlush::None, |(_, f)| f) };
            let (status, used) = compress_to_output(&mut c, chunk, flush, |b| {
                out.extend_from_slice(b);
                true
            });
            assert!(matches!(status, TDEFLStatus::Okay | TDEFLStatus::Done), "{status:?}");
            assert_eq!(used, chunk.len());
        }
        out
    }

    use miniz_oxide::deflate::core::deflate_flags::{TDEFL_FORCE_ALL_STATIC_BLOCKS, TDEFL_WRITE_ZLIB_HEADER};
    use miniz_oxide::deflate::core::{
        CompressorOxide, TDEFLFlush, TDEFLStatus, compress_to_output, create_comp_flags_from_zip_params,
    };

    /// Every input, at every level, with fixed codes only, with sync and full
    /// flushes (empty stored blocks and a reset window mid-stream), zlib and
    /// raw, decodes to itself through every entry point.
    #[test]
    fn decodes_every_encoding() {
        for (name, data) in inputs() {
            let mut encodings = Vec::new();
            for level in 0..=10 {
                encodings.push((format!("level {level}"), create_comp_flags_from_zip_params(level, -15, 0), None));
            }
            let base = create_comp_flags_from_zip_params(6, -15, 0);
            encodings.push(("fixed codes".into(), base | TDEFL_FORCE_ALL_STATIC_BLOCKS, None));
            encodings.push(("rle".into(), create_comp_flags_from_zip_params(6, -15, 3), None));
            encodings.push(("sync flushes".into(), base, Some((997, TDEFLFlush::Sync))));
            encodings.push(("full flushes".into(), base, Some((5000, TDEFLFlush::Full))));
            for (how, flags, flush) in encodings {
                let raw = deflate_with(&data, flags, flush);
                let zlib = deflate_with(&data, flags | TDEFL_WRITE_ZLIB_HEADER, flush);
                let what = format!("{name}, {how}");
                assert_eq!(miniz_oxide::inflate::decompress_to_vec(&raw).unwrap(), data, "oracle: {what}");
                assert_eq!(inflate_raw_sized(&raw, data.len()).unwrap(), data, "raw sized: {what}");
                assert_eq!(inflate_raw(&raw).unwrap(), data, "raw: {what}");
                assert_eq!(inflate_zlib_sized(&zlib, data.len()).unwrap(), data, "zlib sized: {what}");
                assert_eq!(inflate_zlib(&zlib).unwrap(), data, "zlib: {what}");
                let mut out = vec![0u8; data.len()];
                assert_eq!(inflate_zlib_into(&zlib, &mut out).unwrap(), data.len(), "into: {what}");
                assert_eq!(out, data, "into: {what}");
                if !data.is_empty() {
                    let short = &mut out[..data.len() - 1];
                    assert!(inflate_zlib_into(&zlib, short).is_err(), "into a short buffer: {what}");
                }
            }
        }
    }

    /// Every prefix of a stream short of the whole fails, and so does every
    /// stream with a byte changed, or decodes to what the oracle decodes it to,
    /// without a panic.
    #[test]
    fn truncated_and_corrupt_streams_fail_cleanly() {
        let mut rng = Rng(7);
        for (name, data) in inputs().into_iter().filter(|(_, d)| d.len() <= 70_000) {
            for level in [1, 6, 9] {
                let flags = create_comp_flags_from_zip_params(level, -15, 0);
                let raw = deflate_with(&data, flags, Some((3001, TDEFLFlush::Sync)));
                let zlib = deflate_with(&data, flags | TDEFL_WRITE_ZLIB_HEADER, None);
                let step = (raw.len() / 200).max(1);
                for cut in (0..raw.len()).step_by(step).chain(raw.len().saturating_sub(9)..raw.len()) {
                    assert!(inflate_raw_sized(&raw[..cut], data.len()).is_err(), "{name} cut at {cut}");
                }
                for cut in zlib.len().saturating_sub(9)..zlib.len() {
                    assert!(inflate_zlib_sized(&zlib[..cut], data.len()).is_err(), "{name} zlib cut at {cut}");
                }
                for _ in 0..60 {
                    let mut bad = raw.clone();
                    if bad.is_empty() {
                        break;
                    }
                    for _ in 0..1 + rng.below(3) {
                        let at = rng.below(bad.len() as u64) as usize;
                        bad[at] ^= 1 << rng.below(8);
                    }
                    let ours = inflate_raw_sized(&bad, data.len());
                    if let (Ok(ours), Ok(theirs)) = (&ours, miniz_oxide::inflate::decompress_to_vec(&bad)) {
                        assert_eq!(*ours, theirs, "{name}: a corrupt stream both decode");
                    }
                    let mut small = vec![0u8; data.len() / 2];
                    let _ = inflate_raw_into(&bad, &mut small);
                }
            }
        }
    }

    /// Bits written least significant first, and Huffman codes most
    /// significant first, as DEFLATE packs them.
    #[derive(Default)]
    struct BitWriter {
        bytes: Vec<u8>,
        bits: u32,
    }

    impl BitWriter {
        fn bits(&mut self, value: u32, n: u32) -> &mut Self {
            for i in 0..n {
                if self.bits.is_multiple_of(8) {
                    self.bytes.push(0);
                }
                let last = self.bytes.last_mut().unwrap();
                *last |= (((value >> i) & 1) as u8) << (self.bits % 8);
                self.bits += 1;
            }
            self
        }

        fn code(&mut self, code: u32, len: u32) -> &mut Self {
            for i in (0..len).rev() {
                self.bits((code >> i) & 1, 1);
            }
            self
        }

        /// A literal/length symbol of the fixed code.
        fn fixed(&mut self, sym: u32) -> &mut Self {
            match sym {
                0..=143 => self.code(0x30 + sym, 8),
                144..=255 => self.code(0x190 + sym - 144, 9),
                256..=279 => self.code(sym - 256, 7),
                _ => self.code(0xc0 + sym - 280, 8),
            }
        }
    }

    /// Hand-built streams for the cases an encoder never writes.
    #[test]
    fn hand_built_streams() {
        let raw = |w: &BitWriter| inflate_raw_sized(&w.bytes, 1024);
        let fails = |r: Result<Vec<u8>>, why: &str| match r {
            Err(Error::Decode(e)) => assert!(e.to_string().contains(why), "{e} is not: {why}"),
            other => panic!("{other:?} is not: {why}"),
        };
        // An empty final stored block.
        assert_eq!(inflate_raw(&[0x01, 0x00, 0x00, 0xff, 0xff]).unwrap(), Vec::<u8>::new());
        // A stored block whose length fails its check.
        fails(inflate_raw(&[0x01, 0x01, 0x00, 0xff, 0xff, 0x41]), "length fails its check");
        // The reserved block type.
        fails(raw(BitWriter::default().bits(1, 1).bits(3, 2)), "reserved type");
        // One literal, then a length-258 match one back, in fixed codes.
        let mut w = BitWriter::default();
        w.bits(1, 1).bits(1, 2).fixed(65).fixed(285).code(0, 5).fixed(256);
        assert_eq!(raw(&w).unwrap(), vec![65; 259]);
        // A match before any output.
        let mut w = BitWriter::default();
        w.bits(1, 1).bits(1, 2).fixed(257).code(0, 5).fixed(256);
        fails(raw(&w), "before the start of the output");
        // The fixed code's two unused length symbols and two unused distances.
        for sym in [286, 287] {
            let mut w = BitWriter::default();
            w.bits(1, 1).bits(1, 2).fixed(65).fixed(sym).fixed(256);
            fails(raw(&w), "literal/length uses an unassigned code");
        }
        for dist in [30, 31] {
            let mut w = BitWriter::default();
            w.bits(1, 1).bits(1, 2).fixed(65).fixed(257).code(dist, 5).fixed(256);
            fails(raw(&w), "distance uses an unassigned code");
        }
        // Dynamic headers: too many codes declared, no end-of-block code, a
        // repeat with nothing before it, and over-subscribed lengths.
        let dynamic = |n_lit: u32, n_dist: u32, pre: &[u32], lens: &dyn Fn(&mut BitWriter)| {
            let mut w = BitWriter::default();
            w.bits(1, 1).bits(2, 2).bits(n_lit - 257, 5).bits(n_dist - 1, 5).bits(pre.len() as u32 - 4, 4);
            for &l in pre {
                w.bits(l, 3);
            }
            lens(&mut w);
            raw(&w)
        };
        // Code-length code lengths in the order sent (16, 17, 18, 0, 8): 2 bits
        // each for 0, 8, 16 and 18, which take the codes 00, 01, 10 and 11.
        let pre = [2, 0, 2, 2, 2];
        fails(dynamic(287, 1, &pre, &|_| {}), "too many codes");
        fails(dynamic(257, 31, &pre, &|_| {}), "too many codes");
        // All 258 lengths zero, as two runs of code 18.
        let no_end = |w: &mut BitWriter| {
            w.code(3, 2).bits(138 - 11, 7).code(3, 2).bits(258 - 138 - 11, 7);
        };
        fails(dynamic(257, 1, &pre, &no_end), "no end-of-block code");
        fails(
            dynamic(257, 1, &pre, &|w| {
                w.code(2, 2).bits(0, 2);
            }),
            "repeats with none before it",
        );
        // A run of zeros past the declared codes.
        let too_long = |w: &mut BitWriter| {
            w.code(3, 2).bits(138 - 11, 7).code(3, 2).bits(138 - 11, 7);
        };
        fails(dynamic(257, 1, &pre, &too_long), "run past the declared codes");
        // Three code-length codes of length 1.
        fails(dynamic(257, 1, &[1, 1, 1, 0], &|_| {}), "more codes than fit");
    }

    /// Three literals and a longest match, again and again, decoded into
    /// buffers too short for them, fail cleanly wherever the end of the buffer
    /// falls. A pass of the main loop writes the literals, two in one entry,
    /// before it copies the match.
    #[test]
    fn literals_then_a_match_stop_at_any_buffer_end() {
        // One dynamic block: 'a', 'b' and 'c' of two bits (00, 01, 10), the
        // end and length 258 of three (110, 111), and distance 1 of one bit.
        let mut w = BitWriter::default();
        w.bits(1, 1).bits(2, 2).bits(286 - 257, 5).bits(0, 5).bits(18 - 4, 4);
        // Code-length code lengths in the order sent, two bits each for 18, 3,
        // 2 and 1, which take the codes 11, 10, 01 and 00.
        for len in [0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 2] {
            w.bits(len, 3);
        }
        w.code(3, 2).bits(97 - 11, 7); // 97 zeros up to 'a'
        w.code(1, 2).code(1, 2).code(1, 2); // 'a', 'b', 'c'
        w.code(3, 2).bits(138 - 11, 7).code(3, 2).bits(18 - 11, 7); // 156 zeros
        w.code(2, 2); // end of block
        w.code(3, 2).bits(28 - 11, 7); // 28 zeros up to length 258
        w.code(2, 2).code(0, 2); // length 258, and distance 1
        // Past the point where the block pairs its literals, then the groups.
        let mut data = vec![b'a'; 1 + 16 * 258];
        w.code(0, 2);
        for _ in 0..16 {
            w.code(7, 3).code(0, 1);
        }
        for _ in 0..40 {
            w.code(0, 2).code(1, 2).code(2, 2).code(7, 3).code(0, 1);
            data.extend_from_slice(b"abc");
            data.extend_from_slice(&[b'c'; 258]);
        }
        w.code(6, 3);
        assert_eq!(inflate_raw_sized(&w.bytes, data.len()).unwrap(), data);
        for len in 4_000..6_000 {
            assert!(inflate_raw_into(&w.bytes, &mut vec![0; len]).is_err(), "a buffer of {len}");
        }
    }

    /// The canonical codes DEFLATE gives the code lengths `lens`.
    fn canonical(lens: &[u32]) -> Vec<u32> {
        let mut count = [0u32; 16];
        for &len in lens.iter().filter(|&&len| len > 0) {
            count[len as usize] += 1;
        }
        let mut next = [0u32; 16];
        for len in 1..16 {
            next[len] = (next[len - 1] + count[len - 1]) << 1;
        }
        lens.iter()
            .map(|&len| {
                let code = next[len as usize];
                next[len as usize] += 1;
                code
            })
            .collect()
    }

    /// Lengths and distances whose codes are longer than the tables' primary
    /// indexes, so they resolve through subtables, sent after none, one, two
    /// and more literals, in a block long enough to pair its literals.
    #[test]
    fn long_length_and_distance_codes() {
        // Literal/length code: 'a', 'b' and the end in two bits, then length
        // symbols 258 to 271 in 3 to 15 bits, 268 to 271 longer than 12 bits
        // and with extra bits.
        // Each length symbol's base and extra-bit count, from RFC 1951.
        let lengths: [(usize, u32, u32); 14] = [
            (258, 4, 0),
            (259, 5, 0),
            (260, 6, 0),
            (261, 7, 0),
            (262, 8, 0),
            (263, 9, 0),
            (264, 10, 0),
            (265, 11, 1),
            (266, 13, 1),
            (267, 15, 1),
            (268, 17, 1),
            (269, 19, 2),
            (270, 23, 2),
            (271, 27, 2),
        ];
        let mut lit = vec![0u32; 286];
        lit[usize::from(b'a')] = 2;
        lit[usize::from(b'b')] = 2;
        lit[256] = 2;
        for (&(sym, ..), len) in lengths.iter().zip([3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15]) {
            lit[sym] = len;
        }
        // Distance code: ten symbols in 1 to 9 bits, 14 and 15 longer than 8
        // bits, with six extra bits. Each with its base and extra-bit count.
        let distances: [(usize, u32, u32); 10] =
            [(0, 1, 0), (3, 4, 0), (4, 5, 1), (6, 9, 2), (8, 17, 3), (10, 33, 4), (12, 65, 5), (13, 97, 5), (14, 129, 6), (15, 193, 6)];
        let mut dist = vec![0u32; 30];
        for (&(sym, ..), len) in distances.iter().zip([1, 2, 3, 4, 5, 6, 7, 8, 9, 9]) {
            dist[sym] = len;
        }
        let (lit_code, dist_code) = (canonical(&lit), canonical(&dist));
        let mut w = BitWriter::default();
        w.bits(1, 1).bits(2, 2).bits(286 - 257, 5).bits(30 - 1, 5).bits(19 - 4, 4);
        // Code-length codes 0 to 15 in four bits each, so length `n` is sent
        // as the code `n`; 16, 17 and 18 unused.
        for sym in [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15] {
            w.bits(if sym < 16 { 4 } else { 0 }, 3);
        }
        for &len in lit.iter().chain(&dist) {
            w.code(len, 4);
        }
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n) as u32
        };
        let mut data = Vec::new();
        let literal = |w: &mut BitWriter, data: &mut Vec<u8>, byte: u8| {
            w.code(lit_code[usize::from(byte)], lit[usize::from(byte)]);
            data.push(byte);
        };
        for _ in 0..300 {
            literal(&mut w, &mut data, if next(2) == 0 { b'a' } else { b'b' });
        }
        for _ in 0..4000 {
            let literals = [0, 1, 2, 3, 5][next(5) as usize];
            for _ in 0..literals {
                literal(&mut w, &mut data, if next(2) == 0 { b'a' } else { b'b' });
            }
            let (sym, base, extra) = lengths[next(14) as usize];
            let add = next(1 << extra);
            w.code(lit_code[sym], lit[sym]).bits(add, extra);
            let (d, d_base, d_extra) = distances[next(10) as usize];
            let d_add = next(1 << d_extra);
            w.code(dist_code[d], dist[d]).bits(d_add, d_extra);
            let (len, back) = ((base + add) as usize, (d_base + d_add) as usize);
            for _ in 0..len {
                data.push(data[data.len() - back]);
            }
        }
        w.code(lit_code[256], lit[256]);
        assert_eq!(miniz_oxide::inflate::decompress_to_vec(&w.bytes).unwrap(), data);
        assert_eq!(inflate_raw_sized(&w.bytes, data.len()).unwrap(), data);
        let mut out = vec![0; data.len()];
        assert_eq!(inflate_raw_into(&w.bytes, &mut out).unwrap(), data.len());
        assert_eq!(out, data);
        assert!(inflate_raw_into(&w.bytes, &mut vec![0; data.len() - 1]).is_err());
    }

    /// The checksum against its definition, across chunk boundaries and with
    /// every byte at its largest.
    #[test]
    fn adler32_matches_its_definition() {
        let naive = |data: &[u8]| {
            let (mut a, mut b) = (1u32, 0u32);
            for &x in data {
                a = (a + u32::from(x)) % 65521;
                b = (b + a) % 65521;
            }
            b << 16 | a
        };
        let mut rng = Rng(3);
        let noise: Vec<u8> = (0..20_000).map(|_| rng.next() as u8).collect();
        for len in [0, 1, 15, 16, 17, 255, 256, 4095, 4096, 4097, 5552, 5553, 12_000, 20_000] {
            assert_eq!(inflate::adler32(&noise[..len]), naive(&noise[..len]), "noise {len}");
            let full = vec![0xff; len];
            assert_eq!(inflate::adler32(&full), naive(&full), "0xff {len}");
        }
    }
}
