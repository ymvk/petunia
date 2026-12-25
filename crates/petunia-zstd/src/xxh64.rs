// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! XXH64 with seed 0, whose low 32 bits are a frame's content checksum.

const P1: u64 = 0x9E37_79B1_85EB_CA87;
const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const P3: u64 = 0x1656_67B1_9E37_79F9;
const P4: u64 = 0x85EB_CA77_C2B2_AE63;
const P5: u64 = 0x27D4_EB2F_1656_67C5;

/// `lane * P2`, low half.
#[cfg(any(not(target_arch = "aarch64"), petunia_force_scalar, miri))]
#[inline(always)]
fn spread(lane: u64) -> u64 {
    lane.wrapping_mul(P2)
}

/// `lane * P2`, low half, kept out of the addition that follows. Fused into
/// one multiply-add, a round waits for the whole multiply, and the hash runs
/// at 7 cycles a stripe instead of 5.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar), not(miri)))]
#[inline(always)]
#[allow(unsafe_code)]
fn spread(lane: u64) -> u64 {
    let product: u64;
    // SAFETY: one multiply of two registers into a third.
    unsafe {
        std::arch::asm!(
            "mul {product}, {lane}, {p2}",
            product = lateout(reg) product,
            lane = in(reg) lane,
            p2 = in(reg) P2,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    product
}

#[inline(always)]
fn round(acc: u64, lane: u64) -> u64 {
    acc.wrapping_add(spread(lane)).rotate_left(31).wrapping_mul(P1)
}

fn merge(acc: u64, v: u64) -> u64 {
    (acc ^ round(0, v)).wrapping_mul(P1).wrapping_add(P4)
}

/// The hash of a buffer that is still being written, front to back.
///
/// Each [`Hasher::advance`] hashes what was written since the last while it is
/// still in the cache. The buffer keeps the bytes a stripe is short of, so
/// the hasher holds none.
pub(crate) struct Hasher {
    lanes: [u64; 4],
    /// Bytes hashed, a multiple of 32.
    done: usize,
}

impl Hasher {
    pub(crate) fn new() -> Self {
        Hasher { lanes: [P1.wrapping_add(P2), P2, 0, 0u64.wrapping_sub(P1)], done: 0 }
    }

    /// Hash the whole 32-byte stripes of `written` not hashed yet. `written`
    /// starts with what the last call was given.
    pub(crate) fn advance(&mut self, written: &[u8]) {
        let [mut a, mut b, mut c, mut d] = self.lanes;
        let (stripes, _) = written[self.done..].as_chunks::<32>();
        for stripe in stripes {
            let (lane, _) = stripe.as_chunks::<8>();
            a = round(a, u64::from_le_bytes(lane[0]));
            b = round(b, u64::from_le_bytes(lane[1]));
            c = round(c, u64::from_le_bytes(lane[2]));
            d = round(d, u64::from_le_bytes(lane[3]));
        }
        self.lanes = [a, b, c, d];
        self.done += 32 * stripes.len();
    }

    /// The hash of `all`, which starts with what the last call was given.
    pub(crate) fn finish(mut self, all: &[u8]) -> u64 {
        self.advance(all);
        let v = self.lanes;
        let mut h = if self.done > 0 {
            let h = v[0].rotate_left(1).wrapping_add(v[1].rotate_left(7)).wrapping_add(v[2].rotate_left(12)).wrapping_add(v[3].rotate_left(18));
            v.into_iter().fold(h, merge)
        } else {
            P5
        };
        h = h.wrapping_add(all.len() as u64);
        let (words, rest) = all[self.done..].as_chunks::<8>();
        for w in words {
            h = (h ^ round(0, u64::from_le_bytes(*w))).rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
        }
        let (half, rest) = rest.as_chunks::<4>();
        for w in half {
            h = (h ^ u64::from(u32::from_le_bytes(*w)).wrapping_mul(P1)).rotate_left(23).wrapping_mul(P2).wrapping_add(P3);
        }
        for &b in rest {
            h = (h ^ u64::from(b).wrapping_mul(P5)).rotate_left(11).wrapping_mul(P1);
        }
        h ^= h >> 33;
        h = h.wrapping_mul(P2);
        h ^= h >> 29;
        h = h.wrapping_mul(P3);
        h ^ (h >> 32)
    }
}

/// The XXH64 hash of `data` with seed 0.
pub(crate) fn xxh64(data: &[u8]) -> u64 {
    Hasher::new().finish(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_hashes() {
        // Published XXH64 values for seed 0.
        assert_eq!(xxh64(b""), 0xEF46_DB37_51D8_E999);
        assert_eq!(xxh64(b"a"), 0xD24E_C4F1_A98C_6E5B);
        assert_eq!(xxh64(b"abc"), 0x44BC_2CF5_AD77_0999);
        // From the reference implementation, at every kind of length: whole
        // stripes, and each tail of words, a half word and bytes.
        let data: Vec<u8> = (0..200u32).map(|i| (i * 7 + 3) as u8).collect();
        for (len, want) in KNOWN {
            assert_eq!(xxh64(&data[..len]), want, "{len} bytes");
        }
    }

    #[test]
    fn hashing_as_it_is_written_is_hashing_it_whole() {
        let data: Vec<u8> = (0..700u32).map(|i| ((i * i) >> 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 64, 100, 255, 700] {
            for step in [1, 7, 31, 32, 33, 64, 97, 700] {
                let mut h = Hasher::new();
                for end in (0..len).step_by(step) {
                    h.advance(&data[..end]);
                }
                assert_eq!(h.finish(&data[..len]), xxh64(&data[..len]), "{len} bytes by {step}");
            }
        }
    }

    #[rustfmt::skip]
    const KNOWN: [(usize, u64); 17] = [
        (3, 0x31D2_363F_52E5_64C9),
        (4, 0x9BB6_4B7D_66EE_9FDA),
        (7, 0x9A7B_1499_59CE_60D8),
        (8, 0xDAB9_9D95_C6F9_0092),
        (12, 0xD52E_4078_33AF_5133),
        (15, 0x1B47_CB82_43CC_8E32),
        (31, 0xA2AA_5F33_CC4A_6119),
        (32, 0x23C3_C17E_F790_FD97),
        (33, 0x50A7_CFC7_BA58_8784),
        (36, 0xC0B5_2B0D_CC5E_3F7F),
        (40, 0xB620_306B_253D_76B6),
        (45, 0x86FA_EE00_897C_4B41),
        (63, 0x5E3E_54B4_31C7_493C),
        (64, 0x0EB6_4B3E_F6EE_B01F),
        (100, 0xA61F_8D4C_170F_E531),
        (127, 0x0C2B_3713_C3ED_BEB3),
        (200, 0xA6CB_3C09_BC82_9B24),
    ];
}
