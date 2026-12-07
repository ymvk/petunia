// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Hardware-accelerated CRC-32C (Castagnoli) and IEEE CRC-32 checksums.
//!
//! Uses SSE4.2 (`_mm_crc32_u64`) on x86_64 for CRC-32C, ARMv8 `crc`
//! (`__crc32cd` / `__crc32d`) on aarch64 for both CRC-32C and IEEE CRC-32, and
//! slicing-by-8 tables everywhere else (and under `--cfg petunia_force_scalar`).

#![allow(unsafe_code)]

/// Reflected Castagnoli polynomial (CRC-32C).
const POLY_C: u32 = 0x82f6_3b78;
/// Reflected IEEE 802.3 polynomial (gzip CRC-32).
const POLY_IEEE: u32 = 0xedb8_8320;

const fn make_tables(poly: u32) -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ poly } else { c >> 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut j = 1;
    while j < 8 {
        let mut i = 0;
        while i < 256 {
            let prev = t[j - 1][i];
            t[j][i] = (prev >> 8) ^ t[0][(prev & 0xff) as usize];
            i += 1;
        }
        j += 1;
    }
    t
}

static TABLES_C: [[u32; 256]; 8] = make_tables(POLY_C);
static TABLES_IEEE: [[u32; 256]; 8] = make_tables(POLY_IEEE);

/// Compute the CRC-32C (Castagnoli) checksum of `data`.
pub fn crc32c(data: &[u8]) -> u32 {
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    if std::is_x86_feature_detected!("sse4.2") {
        // SAFETY: SSE4.2 support was checked at run time.
        return unsafe { x86::crc32c_sse42(data) };
    }
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    if std::arch::is_aarch64_feature_detected!("crc") {
        // SAFETY: ARMv8 CRC support was checked at run time.
        return unsafe { arm::crc32c_hw(data) };
    }
    slice8(&TABLES_C, data)
}

/// Compute the IEEE CRC-32 checksum of `data`, as used in gzip trailers.
pub fn crc32(data: &[u8]) -> u32 {
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    if std::arch::is_aarch64_feature_detected!("crc") {
        // SAFETY: ARMv8 CRC support was checked at run time.
        return unsafe { arm::crc32_hw(data) };
    }
    slice8(&TABLES_IEEE, data)
}

/// Portable slicing-by-8 CRC loop shared by both polynomials.
fn slice8(t: &[[u32; 256]; 8], data: &[u8]) -> u32 {
    let mut c = !0u32;
    let (blocks, rest) = data.as_chunks::<8>();
    for b in blocks {
        let lo = c ^ u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        c = t[7][(lo & 0xff) as usize]
            ^ t[6][((lo >> 8) & 0xff) as usize]
            ^ t[5][((lo >> 16) & 0xff) as usize]
            ^ t[4][(lo >> 24) as usize]
            ^ t[3][b[4] as usize]
            ^ t[2][b[5] as usize]
            ^ t[1][b[6] as usize]
            ^ t[0][b[7] as usize];
    }
    for &b in rest {
        c = (c >> 8) ^ t[0][((c ^ u32::from(b)) & 0xff) as usize];
    }
    !c
}

#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
mod x86 {
    use std::arch::x86_64::{_mm_crc32_u64, _mm_crc32_u8};

    #[target_feature(enable = "sse4.2")]
    pub(super) unsafe fn crc32c_sse42(data: &[u8]) -> u32 {
        let mut c = u64::from(!0u32);
        let (chunks, rest) = data.as_chunks::<8>();
        for ch in chunks {
            c = _mm_crc32_u64(c, u64::from_le_bytes(*ch));
        }
        let mut c32 = c as u32;
        for &b in rest {
            c32 = _mm_crc32_u8(c32, b);
        }
        !c32
    }
}

#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
mod arm {
    use std::arch::aarch64::{__crc32b, __crc32cb, __crc32cd, __crc32d};

    #[target_feature(enable = "crc")]
    pub(super) unsafe fn crc32c_hw(data: &[u8]) -> u32 {
        let mut c = !0u32;
        let (chunks, rest) = data.as_chunks::<8>();
        for ch in chunks {
            c = __crc32cd(c, u64::from_le_bytes(*ch));
        }
        for &b in rest {
            c = __crc32cb(c, b);
        }
        !c
    }

    #[target_feature(enable = "crc")]
    pub(super) unsafe fn crc32_hw(data: &[u8]) -> u32 {
        let mut c = !0u32;
        let (chunks, rest) = data.as_chunks::<8>();
        for ch in chunks {
            c = __crc32d(c, u64::from_le_bytes(*ch));
        }
        for &b in rest {
            c = __crc32b(c, b);
        }
        !c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_vectors_and_scalar_parity() {
        assert_eq!(crc32c(&[0u8; 32]), 0x8a91_36aa);
        assert_eq!(crc32c(&[0xffu8; 32]), 0x62a8_ab43);
        let up: Vec<u8> = (0..32u8).collect();
        assert_eq!(crc32c(&up), 0x46dd_794e);
        assert_eq!(crc32c(b"123456789"), 0xe306_9283);
        assert_eq!(crc32c(b""), 0);
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32(b""), 0);

        for len in [0usize, 1, 7, 8, 9, 15, 31, 64, 127, 1025] {
            let buf: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(131) ^ (i >> 3)) as u8).collect();
            assert_eq!(crc32c(&buf), slice8(&TABLES_C, &buf), "crc32c len={len}");
            assert_eq!(crc32(&buf), slice8(&TABLES_IEEE, &buf), "crc32 len={len}");
        }
    }
}
