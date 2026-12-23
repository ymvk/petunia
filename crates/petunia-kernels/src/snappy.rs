// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The elements of a Snappy block, decoded through raw pointers.
//!
//! After its decoded length, a Snappy block is a run of elements, each led
//! by a tag byte whose low two bits name it. A literal (0) holds its length
//! less one in the tag's upper six bits, or for 60 to 63 in the next one to
//! four bytes. A copy holds a length and a distance back. It is 4 to 11
//! bytes within 2047, with a distance byte after the tag (1), or 1 to 64
//! bytes with two distance bytes (2) or four (3).
//!
//! [`decode_body`] decodes elements from the positions it is given for as
//! long as each lies well inside both buffers and checks out, and returns
//! where it stopped, so a checked decoder can take the element there and the
//! last ones, and report any fault. Literals and copies move in whole words,
//! which may write past the element's end; what follows overwrites those
//! bytes before anything reads them.

#![allow(unsafe_code)]

use crate::lzcopy::{Words, copy};

/// The input bytes at least that an element must start before the end. They
/// hold its tag and the 64 bytes after it that a literal of up to 60 moves as.
const IN_ROOM: usize = 65;

/// The output bytes at least that an element must start before the end. They
/// hold the 64 a literal moves as, or a copy of up to 64 bytes and the 15
/// past it that its last word may write.
const OUT_ROOM: usize = 80;

/// Decode the elements of the Snappy block `src` into `dst` from input
/// position `i` and output position `o`, for as long as each starts at least
/// 65 bytes before the end of the input and 80 before the end of the output,
/// is no literal of over 60 bytes, and has a copy's distance inside what is
/// decoded. Return the positions of the first element not decoded.
///
/// `i` must be where an element starts and `dst[..o]` the block's first `o`
/// bytes; then so are the positions returned. Bytes from the output position
/// on may have been overwritten.
pub fn decode_body(src: &[u8], dst: &mut [u8], i: usize, o: usize) -> (usize, usize) {
    if i > src.len() || o > dst.len() || src.len() - i < IN_ROOM || dst.len() - o < OUT_ROOM {
        return (i, o);
    }
    // Every aarch64 CPU has NEON's shuffle; elsewhere plain words, unless
    // the CPU reports SSSE3.
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    type W = crate::lzcopy::Neon;
    #[cfg(not(all(target_arch = "aarch64", not(petunia_force_scalar))))]
    type W = crate::lzcopy::Plain;
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    if std::is_x86_feature_detected!("ssse3") {
        // SAFETY: the positions and room are checked above, and SSSE3
        // support was checked at run time.
        return unsafe { run_ssse3(src, dst, i, o) };
    }
    // SAFETY: the positions and room are checked above, and `W` needs no
    // feature the CPU may lack.
    unsafe { run::<W>(src, dst, i, o) }
}

/// [`run`] with SSSE3's shuffle.
///
/// # Safety
///
/// The CPU has SSSE3.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "ssse3")]
unsafe fn run_ssse3(src: &[u8], dst: &mut [u8], i: usize, o: usize) -> (usize, usize) {
    // SAFETY: the caller's.
    unsafe { run::<crate::lzcopy::Ssse3>(src, dst, i, o) }
}

/// [`decode_body`] past its checks of the positions and room, its matches
/// copied by `W`.
///
/// # Safety
///
/// The CPU has `W`'s features, and `i`, `o` and the room are as
/// [`decode_body`] checks.
#[inline(always)]
unsafe fn run<W: Words>(src: &[u8], dst: &mut [u8], i: usize, o: usize) -> (usize, usize) {
    let begin = src.as_ptr();
    let out = dst.as_mut_ptr();
    // SAFETY: the loop moves `ip` through `src` and `op` through `dst`, and
    // each step says why its reads and writes stay inside them. Every pointer
    // it forms is inside its buffer or one past the end.
    unsafe {
        // An element starts no later than `ilimit` in the input and
        // `olimit` in the output.
        let ilimit = begin.add(src.len() - IN_ROOM);
        let olimit = out.add(dst.len() - OUT_ROOM);
        let mut ip = begin.add(i);
        let mut op = out.add(o);
        while ip <= ilimit && op <= olimit {
            let tag = *ip;
            if tag & 3 == 0 {
                let lit = usize::from(tag >> 2) + 1;
                if lit > 60 {
                    break;
                }
                // `ip + 65 <= iend` and `op + 64 <= olimit + 64`, and the two
                // buffers are apart.
                copy::<64>(ip.add(1), op);
                ip = ip.add(1 + lit);
                op = op.add(lit);
                continue;
            }
            // The distance bytes lie within the 64 after the tag.
            let (len, dist, size) = if tag & 2 == 0 {
                (4 + usize::from((tag >> 2) & 7), usize::from(tag >> 5) << 8 | usize::from(*ip.add(1)), 2)
            } else if tag & 1 == 0 {
                (1 + usize::from(tag >> 2), usize::from(u16::from_le(ip.add(1).cast::<u16>().read_unaligned())), 3)
            } else {
                (1 + usize::from(tag >> 2), u32::from_le(ip.add(1).cast::<u32>().read_unaligned()) as usize, 5)
            };
            // The copy starts in what is decoded: `dist` is 1 or more and at
            // most the bytes before `op`. A distance of 0 wraps to the
            // largest.
            if dist.wrapping_sub(1) >= op.addr() - out.addr() {
                break;
            }
            // A copy is at most 64 bytes, so its words end within 79 of `op`.
            W::copy_match(op, dist, len);
            ip = ip.add(size);
            op = op.add(len);
        }
        (ip.addr() - begin.addr(), op.addr() - out.addr())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lzcopy::Words;

    /// [`decode_body`] with `W`'s words, whichever the CPU would take.
    fn body<W: Words>(src: &[u8], dst: &mut [u8], i: usize, o: usize) -> (usize, usize) {
        if i > src.len() || o > dst.len() || src.len() - i < IN_ROOM || dst.len() - o < OUT_ROOM {
            return (i, o);
        }
        // SAFETY: the positions and room are checked above, and the callers
        // pass a `W` the CPU has.
        unsafe { run::<W>(src, dst, i, o) }
    }

    /// Each kind of words this CPU has.
    fn each_words(mut f: impl FnMut(&dyn Fn(&[u8], &mut [u8], usize, usize) -> (usize, usize))) {
        f(&body::<crate::lzcopy::Plain>);
        #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
        f(&body::<crate::lzcopy::Neon>);
        #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
        if std::is_x86_feature_detected!("ssse3") {
            f(&body::<crate::lzcopy::Ssse3>);
        }
    }

    /// Rounds of generated blocks, fewer under Miri.
    const ROUNDS: usize = if cfg!(miri) { 6 } else { 400 };

    /// A plain Snappy element decoder from `(i, o)` on, with every access
    /// checked. It returns `None` where the block is malformed.
    fn plain(src: &[u8], dst: &mut [u8], (mut i, mut o): (usize, usize)) -> Option<()> {
        while i < src.len() {
            let tag = src[i];
            i += 1;
            let (len, dist) = match tag & 3 {
                0 => {
                    let mut lit = usize::from(tag >> 2);
                    if lit >= 60 {
                        let n = lit - 59;
                        lit = src.get(i..i + n)?.iter().rev().fold(0, |a, &b| a << 8 | usize::from(b));
                        i += n;
                    }
                    let lit = lit + 1;
                    dst.get_mut(o..o.checked_add(lit)?)?.copy_from_slice(src.get(i..i.checked_add(lit)?)?);
                    i += lit;
                    o += lit;
                    continue;
                }
                1 => {
                    let b = *src.get(i)?;
                    i += 1;
                    (4 + usize::from((tag >> 2) & 7), usize::from(tag >> 5) << 8 | usize::from(b))
                }
                2 => {
                    let b = src.get(i..i + 2)?;
                    i += 2;
                    (1 + usize::from(tag >> 2), usize::from(u16::from_le_bytes([b[0], b[1]])))
                }
                _ => {
                    let b = src.get(i..i + 4)?;
                    i += 4;
                    (1 + usize::from(tag >> 2), u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
                }
            };
            if dist == 0 || dist > o || len > dst.len() - o {
                return None;
            }
            for k in 0..len {
                dst[o + k] = dst[o + k - dist];
            }
            o += len;
        }
        (o == dst.len()).then_some(())
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// A valid run of elements of every kind decoding to about `n` bytes, and
    /// the length it decodes to. Literals take their length from the tag or
    /// from one to four bytes after it, and copies of each size come at short
    /// and long distances.
    fn elements(r: &mut Rng, n: usize) -> (Vec<u8>, usize) {
        let mut s = Vec::new();
        let mut o = 0usize;
        while o < n {
            let kind = if o == 0 { 0 } else { r.below(8) };
            match kind {
                0 | 1 => {
                    let lit = if r.below(8) == 0 { 61 + r.below(300) } else { 1 + r.below(60) };
                    if lit <= 60 {
                        s.push(((lit - 1) << 2) as u8);
                    } else {
                        let bytes = 1 + r.below(4);
                        s.push(((59 + bytes) << 2) as u8);
                        s.extend_from_slice(&((lit - 1) as u32).to_le_bytes()[..bytes]);
                    }
                    for _ in 0..lit {
                        s.push(r.next() as u8);
                    }
                    o += lit;
                }
                2 | 3 => {
                    let len = 4 + r.below(8);
                    let dist = 1 + r.below(o.min(2047));
                    s.push(((dist >> 8) << 5 | (len - 4) << 2 | 1) as u8);
                    s.push(dist as u8);
                    o += len;
                }
                k => {
                    let len = 1 + r.below(64);
                    let dist = if r.below(3) == 0 { 1 + r.below(o.min(15)) } else { 1 + r.below(o.min(65535)) };
                    if k == 7 {
                        s.push(((len - 1) << 2 | 3) as u8);
                        s.extend_from_slice(&(dist as u32).to_le_bytes());
                    } else {
                        s.push(((len - 1) << 2 | 2) as u8);
                        s.extend_from_slice(&(dist as u16).to_le_bytes());
                    }
                    o += len;
                }
            }
        }
        (s, o)
    }

    /// The kernel from the start, then the plain decoder from where it
    /// stopped, against the plain decoder alone.
    fn agrees(src: &[u8], n: usize) {
        let mut want = vec![0u8; n];
        let ok = plain(src, &mut want, (0, 0));
        each_words(|decode| {
            let mut got = vec![0xEEu8; n];
            let at = decode(src, &mut got, 0, 0);
            assert!(at.0 <= src.len() && at.1 <= n);
            assert_eq!(plain(src, &mut got, at), ok);
            if ok.is_some() {
                assert_eq!(got, want);
            }
        });
    }

    #[test]
    fn the_kernel_decodes_as_the_plain_decoder() {
        let mut r = Rng(0x9e37_79b9_7f4a_7c15);
        for round in 0..ROUNDS {
            let size = 200 + r.below(30_000);
            let (s, n) = elements(&mut r, size);
            agrees(&s, n);
            // Corrupted: a byte changed, or the block cut short.
            let mut bad = s.clone();
            let k = r.below(bad.len());
            bad[k] ^= 1 << r.below(8);
            agrees(&bad, n);
            agrees(&s[..s.len() - 1 - r.below(s.len().min(100))], n);
            if round % 50 == 0 {
                agrees(&s, n + 1);
                agrees(&s, n - 1);
            }
        }
    }

    #[test]
    fn the_kernel_stops_where_it_must() {
        // A copy from before the start.
        let mut s = vec![0u8 << 2, 7];
        s.extend([(3 << 2 | 2) as u8, 2, 0]);
        s.resize(200, 0);
        let mut d = vec![0u8; 300];
        assert_eq!(decode_body(&s, &mut d, 0, 0), (2, 1));
        // A literal over 60 bytes.
        let mut s = vec![(60 << 2) as u8, 99];
        s.resize(300, 1);
        assert_eq!(decode_body(&s, &mut d, 0, 0), (0, 0));
        // Too close to either end, or positions past them.
        assert_eq!(decode_body(&s[..64], &mut d, 0, 0), (0, 0));
        assert_eq!(decode_body(&s, &mut d[..79], 0, 0), (0, 0));
        assert_eq!(decode_body(&s, &mut d, 400, 0), (400, 0));
        assert_eq!(decode_body(&s, &mut d, 0, 400), (0, 400));
        assert_eq!(decode_body(&s, &mut d, usize::MAX, usize::MAX), (usize::MAX, usize::MAX));
    }
}
