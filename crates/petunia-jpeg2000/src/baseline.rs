// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Readers for baseline reference images used by the conformance
//! harness.
//!
//! Three formats cover the ISO/IEC 15444-4 baselines.
//!
//! - PGM (P5) is single-channel `u8` or `u16` in network byte order.
//! - PPM (P6) is three-channel `u8` or `u16` triples, interleaved.
//! - PGX is the single-component reference format defined by the JPEG
//!   2000 conformance suite (ISO/IEC 15444-4). Header line
//!   `PG {LM|ML} {[-]+} {bit_depth} {width} {height}`
//!   followed by raw pixel samples at `ceil(bit_depth / 8)` bytes each.
//!   Byte order is `ML` (big-endian) or `LM` (little-endian).
//!
//! Only the minimum needed to diff against this decoder's output is parsed,
//! and the ASCII variants `P2` and `P3` are not.

use std::path::Path;

use crate::error::{DecodeError, Result};

#[derive(Debug, Clone)]
pub struct BaselineImage {
    pub width: u32,
    pub height: u32,
    /// One entry per component.
    ///
    /// Each vector is row-major samples.
    pub components: Vec<Vec<i32>>,
    pub bit_depth: u8,
    pub is_signed: bool,
}

pub fn read(path: &Path) -> Result<BaselineImage> {
    let bytes = std::fs::read(path).map_err(|e| {
        DecodeError::OutOfRange(format!("cannot open baseline {path:?}: {e}"))
    })?;
    if bytes.len() >= 2 && &bytes[..2] == b"PG" {
        parse_pgx(&bytes)
    } else if bytes.len() >= 2 && (&bytes[..2] == b"P5" || &bytes[..2] == b"P6") {
        parse_netpbm(&bytes)
    } else if bytes.len() >= 2 && (&bytes[..2] == b"P2" || &bytes[..2] == b"P3") {
        parse_netpbm_ascii(&bytes)
    } else {
        Err(DecodeError::OutOfRange(format!(
            "unrecognised baseline magic in {path:?}"
        )))
    }
}

fn parse_netpbm(bytes: &[u8]) -> Result<BaselineImage> {
    let is_color = &bytes[..2] == b"P6";
    let mut cursor = 2usize;
    // Netpbm headers: magic, then whitespace/comments, then width,
    // height, maxval, then ONE whitespace byte, then raw data.
    let width = read_token(bytes, &mut cursor)?;
    let height = read_token(bytes, &mut cursor)?;
    let maxval = read_token(bytes, &mut cursor)?;
    // Skip exactly one whitespace byte that terminates maxval.
    if cursor >= bytes.len() {
        return Err(DecodeError::Truncated {
            at: "netpbm header",
            pos: cursor,
        });
    }
    if bytes[cursor].is_ascii_whitespace() {
        cursor += 1;
    }
    let channels = if is_color { 3 } else { 1 };
    let bit_depth = if maxval <= 255 { 8u8 } else { 16u8 };
    let bytes_per_sample = if bit_depth == 8 { 1 } else { 2 };
    let expected = (width as usize) * (height as usize) * channels * bytes_per_sample;
    if cursor + expected > bytes.len() {
        return Err(DecodeError::Truncated {
            at: "netpbm payload",
            pos: cursor,
        });
    }
    let mut comps: Vec<Vec<i32>> = (0..channels)
        .map(|_| Vec::with_capacity((width * height) as usize))
        .collect();
    let raw = &bytes[cursor..cursor + expected];
    let mut i = 0usize;
    while i < expected {
        for c in 0..channels {
            let v = if bit_depth == 8 {
                raw[i] as i32
            } else {
                let hi = raw[i] as i32;
                let lo = raw[i + 1] as i32;
                (hi << 8) | lo
            };
            comps[c].push(v);
            i += bytes_per_sample;
        }
    }
    Ok(BaselineImage {
        width,
        height,
        components: comps,
        bit_depth,
        is_signed: false,
    })
}

fn parse_netpbm_ascii(bytes: &[u8]) -> Result<BaselineImage> {
    let is_color = &bytes[..2] == b"P3";
    let mut cursor = 2usize;
    let width = read_token(bytes, &mut cursor)?;
    let height = read_token(bytes, &mut cursor)?;
    let maxval = read_token(bytes, &mut cursor)?;
    let channels = if is_color { 3 } else { 1 };
    let bit_depth = if maxval <= 255 { 8u8 } else { 16u8 };
    let mut comps: Vec<Vec<i32>> = (0..channels)
        .map(|_| Vec::with_capacity((width * height) as usize))
        .collect();
    let total = (width as usize) * (height as usize) * channels;
    for _ in 0..total / channels {
        for c in 0..channels {
            let v = read_token(bytes, &mut cursor)? as i32;
            comps[c].push(v);
        }
    }
    Ok(BaselineImage {
        width,
        height,
        components: comps,
        bit_depth,
        is_signed: false,
    })
}

fn read_token(bytes: &[u8], cursor: &mut usize) -> Result<u32> {
    // Skip whitespace and comments (`# ...\n`).
    loop {
        if *cursor >= bytes.len() {
            return Err(DecodeError::Truncated {
                at: "netpbm token",
                pos: *cursor,
            });
        }
        let b = bytes[*cursor];
        if b.is_ascii_whitespace() {
            *cursor += 1;
        } else if b == b'#' {
            while *cursor < bytes.len() && bytes[*cursor] != b'\n' {
                *cursor += 1;
            }
        } else {
            break;
        }
    }
    let start = *cursor;
    while *cursor < bytes.len() && bytes[*cursor].is_ascii_digit() {
        *cursor += 1;
    }
    let s = std::str::from_utf8(&bytes[start..*cursor])
        .map_err(|_| DecodeError::OutOfRange("non-ascii netpbm token".into()))?;
    s.parse::<u32>()
        .map_err(|_| DecodeError::OutOfRange(format!("invalid netpbm integer {s:?}")))
}

fn parse_pgx(bytes: &[u8]) -> Result<BaselineImage> {
    // Header ends at the first `\n`. Example: "PG ML + 8 303 179\n".
    let nl = bytes
        .iter()
        .position(|&b| b == b'\n')
        .ok_or(DecodeError::Truncated {
            at: "pgx header",
            pos: 0,
        })?;
    let header = std::str::from_utf8(&bytes[..nl])
        .map_err(|_| DecodeError::OutOfRange("pgx header not utf8".into()))?;
    let tokens: Vec<&str> = header.split_ascii_whitespace().collect();
    if tokens.len() < 5 {
        return Err(DecodeError::OutOfRange(format!(
            "pgx header too short: {header:?}"
        )));
    }
    // tokens[0] = "PG", tokens[1] = byte order.
    let byte_order = tokens[1];
    let big_endian = match byte_order {
        "ML" => true,
        "LM" => false,
        _ => {
            return Err(DecodeError::OutOfRange(format!(
                "unknown pgx byte-order {byte_order:?}"
            )))
        }
    };
    // Sign may appear as a standalone token ("+" or "-") or merged
    // into the bit-depth field (e.g. "-4", "+8", "-12"). The bit-depth
    // itself is always unsigned magnitude; the sign only flags whether
    // samples are signed two's-complement.
    let (is_signed, bit_tok): (bool, &str) = match tokens[2] {
        "+" => (false, tokens[3]),
        "-" => (true, tokens[3]),
        t if t.starts_with('-') => (true, &t[1..]),
        t if t.starts_with('+') => (false, &t[1..]),
        t => (false, t),
    };
    let bit_idx = if tokens[2] == "+" || tokens[2] == "-" { 3 } else { 2 };
    let bit_depth: u8 = bit_tok
        .parse()
        .map_err(|_| DecodeError::OutOfRange(format!("pgx bit_depth {bit_tok:?}")))?;
    let width: u32 = tokens[bit_idx + 1]
        .parse()
        .map_err(|_| DecodeError::OutOfRange(format!("pgx width {:?}", tokens[bit_idx + 1])))?;
    let height: u32 = tokens[bit_idx + 2]
        .parse()
        .map_err(|_| DecodeError::OutOfRange(format!("pgx height {:?}", tokens[bit_idx + 2])))?;
    let bytes_per_sample = (bit_depth as usize).div_ceil(8);
    let data_start = nl + 1;
    let expected = (width as usize) * (height as usize) * bytes_per_sample;
    if data_start + expected > bytes.len() {
        return Err(DecodeError::Truncated {
            at: "pgx payload",
            pos: data_start,
        });
    }
    let mut samples: Vec<i32> = Vec::with_capacity((width * height) as usize);
    let raw = &bytes[data_start..data_start + expected];
    let mut i = 0usize;
    while i < expected {
        let v: i32 = match bytes_per_sample {
            1 => {
                if is_signed {
                    raw[i] as i8 as i32
                } else {
                    raw[i] as i32
                }
            }
            2 => {
                let val = if big_endian {
                    u16::from_be_bytes([raw[i], raw[i + 1]])
                } else {
                    u16::from_le_bytes([raw[i], raw[i + 1]])
                };
                if is_signed {
                    val as i16 as i32
                } else {
                    val as i32
                }
            }
            _ => {
                return Err(DecodeError::OutOfRange(format!(
                    "pgx bit_depth {bit_depth} not 8 or 16"
                )));
            }
        };
        samples.push(v);
        i += bytes_per_sample;
    }
    Ok(BaselineImage {
        width,
        height,
        components: vec![samples],
        bit_depth,
        is_signed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_tiny_pgm() {
        // 2x2 mono, maxval 255, pixels 0 / 63 / 127 / 255.
        let mut v = b"P5\n2 2\n255\n".to_vec();
        v.extend_from_slice(&[0, 63, 127, 255]);
        let path = std::env::temp_dir().join("pg2k_tiny.pgm");
        std::fs::write(&path, &v).unwrap();
        let img = read(&path).unwrap();
        assert_eq!(img.width, 2);
        assert_eq!(img.height, 2);
        assert_eq!(img.components[0], vec![0, 63, 127, 255]);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn parse_tiny_pgx_big_endian_8bit_unsigned() {
        let mut v = b"PG ML + 8 2 2\n".to_vec();
        v.extend_from_slice(&[1, 2, 3, 4]);
        let path = std::env::temp_dir().join("pg2k_tiny.pgx");
        std::fs::write(&path, &v).unwrap();
        let img = read(&path).unwrap();
        assert_eq!(img.bit_depth, 8);
        assert!(!img.is_signed);
        assert_eq!(img.components[0], vec![1, 2, 3, 4]);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn parse_tiny_pgx_signed_16bit() {
        let mut v = b"PG ML - 12 1 2\n".to_vec();
        // Two samples: 0x00_01 (1) and 0xFF_FF (-1 since signed 16-bit).
        v.extend_from_slice(&[0x00, 0x01, 0xFF, 0xFF]);
        let path = std::env::temp_dir().join("pg2k_signed.pgx");
        std::fs::write(&path, &v).unwrap();
        let img = read(&path).unwrap();
        assert_eq!(img.bit_depth, 12);
        assert!(img.is_signed);
        assert_eq!(img.components[0], vec![1, -1]);
        std::fs::remove_file(&path).ok();
    }
}
