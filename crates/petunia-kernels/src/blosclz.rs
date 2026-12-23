// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The instructions of a BloscLZ block, decoded through raw pointers.
//!
//! A BloscLZ block is a run of instructions, each led by a control byte; the
//! first control byte keeps only its low five bits. Below 32 it is a literal
//! run of `ctrl + 1` bytes. From 32 up it is a match. Its top three bits are
//! the length less 2 (7 continues in bytes that add up until one is below
//! 255), and its low five bits, with the byte after any length bytes, the
//! distance less 1. A distance byte of 255 under the highest five bits
//! instead takes a two-byte big-endian distance beyond the short range. A
//! match is copied only when another control byte follows it.
//!
//! [`decode_body`] decodes instructions from the positions it is given for as
//! long as each lies well inside both buffers and checks out, and returns
//! where it stopped, so a checked decoder can take the instruction there and
//! the last ones, and report any fault. Literal runs and matches move in whole
//! words, which may write past the instruction's end; what follows overwrites
//! those bytes before anything reads them.

#![allow(unsafe_code)]

use crate::lzcopy::{Words, copy};

/// The longest short distance, less 1.
const NEAR: usize = 8191;

/// The input bytes at least that an instruction must start before the end.
/// They hold its control byte, the 32 bytes after it that a literal run moves
/// as, and the next control byte.
const IN_ROOM: usize = 34;

/// The output bytes at least that an instruction must start before the end.
/// They are the 32 a literal run moves as, which also take a match of up to 8
/// bytes and the 15 past it that its last word may write.
const OUT_ROOM: usize = 32;

/// Decode the instructions of the BloscLZ block `src` into `dst` from input
/// position `i`, which holds a control byte other than the first, and output
/// position `o`, for as long as each starts at least 34 bytes before the end
/// of the input and 32 before the end of the output, has a match's distance
/// inside what is decoded and its words inside the output, and is followed by
/// another control byte. Return the positions of the first instruction not
/// decoded.
///
/// `dst[..o]` must be the block's first `o` bytes; then so is the output
/// position returned, and the input position returned holds a control byte.
/// Bytes from the output position on may have been overwritten.
pub fn decode_body(src: &[u8], dst: &mut [u8], i: usize, o: usize) -> (usize, usize) {
    if i == 0 || i > src.len() || o > dst.len() || src.len() - i < IN_ROOM || dst.len() - o < OUT_ROOM {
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
        let iend = begin.add(src.len());
        let oend = out.add(dst.len());
        // An instruction starts no later than `ilimit` in the input and
        // `olimit` in the output.
        let ilimit = iend.sub(IN_ROOM);
        let olimit = oend.sub(OUT_ROOM);
        let mut ip = begin.add(i);
        let mut op = out.add(o);
        while ip <= ilimit && op <= olimit {
            let ctrl = usize::from(*ip);
            let mut p = ip.add(1);
            if ctrl < 32 {
                // `p + 32 < iend` and `op + 32 <= oend`, and the two buffers
                // are apart. The next control byte is at most 32 bytes on.
                copy::<32>(p, op);
                ip = p.add(ctrl + 1);
                op = op.add(ctrl + 1);
                continue;
            }
            let mut len = (ctrl >> 5) + 2;
            let high = (ctrl & 31) << 8;
            if len == 9 {
                // Each length byte is read only below `iend`.
                loop {
                    if p >= iend {
                        return position(begin, ip, out, op);
                    }
                    let b = *p;
                    p = p.add(1);
                    len = len.saturating_add(usize::from(b));
                    if b != 255 {
                        break;
                    }
                }
            }
            // The distance byte, two far-distance bytes and the next control
            // byte lie below `iend`: without length bytes, `p` is `ip + 1`.
            if iend.addr() - p.addr() < 4 {
                return position(begin, ip, out, op);
            }
            let low = usize::from(*p);
            p = p.add(1);
            let mut dist = high + low + 1;
            if low == 255 && high == 31 << 8 {
                dist = (usize::from(*p) << 8 | usize::from(*p.add(1))) + NEAR + 1;
                p = p.add(2);
            }
            // The match starts in what is decoded, and its words end inside
            // the output: up to 8 bytes within `olimit + 32`, longer ones as
            // checked.
            if dist > op.addr() - out.addr() || (len > 8 && len.saturating_add(15) > oend.addr() - op.addr()) {
                return position(begin, ip, out, op);
            }
            W::copy_match(op, dist, len);
            ip = p;
            op = op.add(len);
        }
        position(begin, ip, out, op)
    }
}

/// The positions of `ip` and `op` in their buffers.
#[inline(always)]
fn position(begin: *const u8, ip: *const u8, out: *mut u8, op: *mut u8) -> (usize, usize) {
    (ip.addr() - begin.addr(), op.addr() - out.addr())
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

    /// A plain BloscLZ decoder from `(i, o)` on, `i` at a control byte other
    /// than the first, with every access checked. It returns `None` where the
    /// block is malformed.
    fn plain(src: &[u8], dst: &mut [u8], (mut i, mut o): (usize, usize)) -> Option<()> {
        loop {
            let ctrl = usize::from(*src.get(i)?) & if i == 0 { 31 } else { 255 };
            i += 1;
            if ctrl < 32 {
                let n = ctrl + 1;
                dst.get_mut(o..o + n)?.copy_from_slice(src.get(i..i + n)?);
                i += n;
                o += n;
            } else {
                let mut len = (ctrl >> 5) + 2;
                if len == 9 {
                    loop {
                        let b = *src.get(i)?;
                        i += 1;
                        len += usize::from(b);
                        if b != 255 {
                            break;
                        }
                    }
                }
                let low = usize::from(*src.get(i)?);
                i += 1;
                let high = (ctrl & 31) << 8;
                let mut dist = high + low + 1;
                if low == 255 && high == 31 << 8 {
                    let b = src.get(i..i + 2)?;
                    dist = (usize::from(b[0]) << 8 | usize::from(b[1])) + NEAR + 1;
                    i += 2;
                }
                if dist > o || len > dst.len() - o || i >= src.len() {
                    return None;
                }
                for k in 0..len {
                    dst[o + k] = dst[o + k - dist];
                }
                o += len;
            }
            if i >= src.len() {
                return (o == dst.len()).then_some(());
            }
        }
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

    /// A valid block of literal runs and of short and long matches at short,
    /// near and far distances, decoding to about `n` bytes, and the length it
    /// decodes to. It ends in literals and has the codec mark in the first
    /// control byte's top bits.
    fn block(r: &mut Rng, n: usize) -> (Vec<u8>, usize) {
        let mut s = Vec::new();
        let mut o = 0usize;
        loop {
            let last = o >= n;
            if o == 0 || last || r.below(3) == 0 {
                let k = 1 + r.below(32);
                s.push((k - 1) as u8 | if o == 0 { 1 << 5 } else { 0 });
                for _ in 0..k {
                    s.push(r.next() as u8);
                }
                o += k;
                if last {
                    return (s, o);
                }
                continue;
            }
            let len = if r.below(3) == 0 { 9 + r.below(700) } else { 3 + r.below(6) };
            let dist = match r.below(4) {
                0 => 1 + r.below(o.min(15)),
                1 if o > NEAR + 1 => NEAR + 2 + r.below((o - NEAR - 1).min(65535)),
                _ => 1 + r.below(o.min(NEAR)),
            };
            let code = (len - 2).min(7);
            let d = if dist > NEAR + 1 { 31 << 8 | 255 } else { dist - 1 };
            s.push((code << 5 | d >> 8) as u8);
            if code == 7 {
                let mut rest = len - 9;
                while rest >= 255 {
                    s.push(255);
                    rest -= 255;
                }
                s.push(rest as u8);
            }
            s.push(d as u8);
            if dist > NEAR + 1 {
                s.extend_from_slice(&((dist - NEAR - 1) as u16).to_be_bytes());
            }
            o += len;
        }
    }

    /// The plain decoder's first instruction, the kernel from there, then
    /// the plain decoder from where it stopped, against the plain decoder
    /// alone.
    fn agrees(src: &[u8], n: usize) {
        let mut want = vec![0u8; n];
        let ok = plain(src, &mut want, (0, 0));
        let k = usize::from(src[0] & 31) + 1;
        if src.len() <= 1 + k || n < k {
            return;
        }
        each_words(|decode| {
            let mut got = vec![0xEEu8; n];
            got[..k].copy_from_slice(&src[1..1 + k]);
            let at = decode(src, &mut got, 1 + k, k);
            assert!(at.0 <= src.len() && at.1 <= n);
            assert_eq!(plain(src, &mut got, at), ok);
            if ok.is_some() {
                assert_eq!(got, want);
            }
        });
    }

    #[test]
    fn the_kernel_decodes_as_the_plain_decoder() {
        let mut r = Rng(0x2545_f491_4f6c_dd1d);
        for round in 0..ROUNDS {
            let size = 200 + r.below(40_000);
            let (s, n) = block(&mut r, size);
            agrees(&s, n);
            let mut bad = s.clone();
            let k = 1 + r.below(bad.len() - 1);
            bad[k] ^= 1 << r.below(8);
            agrees(&bad, n);
            agrees(&s[..s.len() - 1 - r.below(s.len().min(100) - 1)], n);
            if round % 50 == 0 {
                agrees(&s, n + 1);
                agrees(&s, n - 1);
            }
        }
    }

    #[test]
    fn the_kernel_stops_where_it_must() {
        let mut d = vec![0u8; 300];
        // A match from before the start.
        let mut s = vec![0x20 | 2, 1, 2, 3, 1 << 5, 9];
        s.resize(100, 0);
        assert_eq!(decode_body(&s, &mut d, 4, 3), (4, 3));
        // Length bytes running to the end.
        let mut s = vec![0x22, 1, 2, 3, 0xE0];
        s.extend([255; 40]);
        assert_eq!(decode_body(&s, &mut d, 4, 3), (4, 3));
        // The first control byte, positions past the ends, too little room.
        assert_eq!(decode_body(&s, &mut d, 0, 0), (0, 0));
        assert_eq!(decode_body(&s, &mut d, 99, 0), (99, 0));
        assert_eq!(decode_body(&s, &mut d, 4, 301), (4, 301));
        assert_eq!(decode_body(&s, &mut d, usize::MAX, usize::MAX), (usize::MAX, usize::MAX));
        assert_eq!(decode_body(&s, &mut d, 4, 299), (4, 299));
    }
}
