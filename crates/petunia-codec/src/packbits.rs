// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! PackBits run-length decode.
//!
//! Used by TIFF compression `32773` and, per byte segment, by the DICOM RLE
//! transfer syntax `1.2.840.10008.1.2.5`. It is a plain byte-oriented RLE, so
//! it lives here rather than in a format reader.

use petunia_core::{Error, Result};

/// Decode a PackBits stream into exactly `expected_len` bytes.
///
/// Each control byte `n` is read as signed, giving three cases.
///
/// - `0..=127` copies the next `n + 1` literal bytes,
/// - `-1..=-127` repeats the next byte `1 - n` times,
/// - `-128` is a no-op.
///
/// Decoding stops once `expected_len` bytes exist, truncating a final run that
/// overshoots.
///
/// # Errors
///
/// [`Error::InvalidFormat`] when the stream ends mid-run or cannot reach
/// `expected_len`.
pub fn decode(input: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    // Two bytes of input repeat one byte at most 128 times, so a stream cannot
    // fill more than 64 times its own length. A size past that, which a
    // damaged file may state, is refused before it is set aside.
    let possible = input.len().saturating_mul(64).saturating_add(128);
    if expected_len > possible {
        return Err(Error::InvalidFormat(format!(
            "packbits: {} bytes of input cannot decode to {expected_len}",
            input.len()
        )));
    }
    let mut out = petunia_kernels::mem::zeroed(expected_len);
    decode_into(input, &mut out)?;
    Ok(out)
}

/// Decode a PackBits stream directly into `out`, filling every byte.
///
/// # Errors
///
/// [`Error::InvalidFormat`] when the stream ends mid-run or cannot fill `out`.
pub fn decode_into(input: &[u8], out: &mut [u8]) -> Result<()> {
    let expected_len = out.len();
    let mut i = 0;
    let mut pos = 0;
    while i < input.len() && pos < expected_len {
        let n = input[i] as i8;
        i += 1;
        if n >= 0 {
            // Literal run of n + 1 bytes.
            let count = n as usize + 1;
            let end = i + count;
            if end > input.len() {
                return Err(Error::InvalidFormat(format!(
                    "packbits: literal run of {count} exceeds remaining input ({} bytes)",
                    input.len() - i
                )));
            }
            let take = count.min(expected_len - pos);
            out[pos..pos + take].copy_from_slice(&input[i..i + take]);
            pos += take;
            i = end;
        } else if n != -128 {
            // Repeat run: output the next byte (1 - n) times.
            let count = (1 - n as isize) as usize;
            if i >= input.len() {
                return Err(Error::InvalidFormat(
                    "packbits: repeat run with no following byte".into(),
                ));
            }
            let b = input[i];
            i += 1;
            let take = count.min(expected_len - pos);
            out[pos..pos + take].fill(b);
            pos += take;
        }
        // n == -128 (0x80): no-op, per the spec.
    }
    if pos != expected_len {
        return Err(Error::InvalidFormat(format!(
            "packbits: decoded {pos} bytes, expected {expected_len}",
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literal_then_repeat() {
        // "AAAAAAA BBBBBBB" style: literal [1,2,3] then 4x 0xFF.
        // literal run of 3: control = 2 (n+1=3), bytes 1,2,3
        // repeat run of 4: control = -3 (1 - (-3) = 4), byte 0xFF
        let input = [0x02, 1, 2, 3, 0xFDu8, 0xFF];
        let out = decode(&input, 7).unwrap();
        assert_eq!(out, [1, 2, 3, 0xFF, 0xFF, 0xFF, 0xFF]);
    }

    #[test]
    fn noop_byte_is_skipped() {
        let input = [0x80u8, 0x00, 0xAA]; // no-op, then literal run of 1
        let out = decode(&input, 1).unwrap();
        assert_eq!(out, [0xAA]);
    }

    #[test]
    fn overshoot_is_truncated() {
        let input = [0xFEu8, 0xAB]; // repeat 0xAB 3 times
        let out = decode(&input, 2).unwrap();
        assert_eq!(out, [0xAB, 0xAB]);
    }

    #[test]
    fn short_input_errors() {
        let input = [0x05u8, 1, 2]; // claims 6 literal bytes, only 2 present
        assert!(decode(&input, 6).is_err());
    }
}
