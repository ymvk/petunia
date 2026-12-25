// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The HT cleanup pass in two scans (T.814 §7.2, §7.3 and §7.6), for blocks
//! that carry the cleanup pass alone.
//!
//! Two of the cleanup pass's three bit-streams, VLC and MEL, say for every quad
//! which samples are significant and how many magnitude bits each one has. The
//! third, MagSgn, holds those bits back to back. The first two never depend on
//! a decoded magnitude: only the exponent predictor does, and it adds to a
//! quad's bit counts without changing what VLC and MEL read. So a block is
//! decoded in two scans.
//!
//! 1. The quad scan reads context, MEL, CxtVLC and U-VLC for every quad of the
//!    block, giving each quad its significance, its exponent flags and its
//!    residual `u`. It is one chain of table lookups, each waiting on the one
//!    before, so two blocks of one size scan side by side when the caller has
//!    them ([`decode_cleanup_pair`]).
//! 2. The sample scan, [`petunia_kernels::htj2k::block`], goes line-pair by
//!    line-pair. It forms the predictor from the row above, then each sample's
//!    bit count, its place in MagSgn by a running sum, and its value, which it
//!    writes into the band.
//!
//! Both scans read streams that were unstuffed first into plain bit buffers,
//! so neither tests for stuffing or for the end of a segment. Each unstuffed
//! stream records how far a reader may go before the one-scan decoder in
//! [`crate::ht`] would call the block broken. A block that goes further, needs
//! a count wider than [`WIDEST`], or has an ROI shift or refinement passes is
//! left to that decoder, which is the reference for every value this one
//! writes.

x86_v3_items! {
use crate::ht::{has_byte, CleanupSegment, MelBits, MEL_E};
use crate::ht_tables;

/// Bytes of `0xFF` after an unstuffed stream, so that an eight-byte load at
/// any place a reader reaches before it is known to have overrun stays inside.
const PAD: usize = 16;

/// The widest count the sample kernel reads: a block with a wider bound goes
/// to the one-scan decoder.
use petunia_kernels::htj2k::WIDEST;

/// A CxtVLC entry as the quad scan uses it: the codeword's length in bits
/// 0-2, the west half of the next quad's context in bit 8, where it falls in
/// a row offset of [`ROWS`], and from bit 16 the quad's `rho | u_off << 4 |
/// e_k << 5 | e_1 << 9`. A window no codeword prefixes takes seven bits and
/// gives all zeros, as in the one-scan decoder.
const fn scan_entry(hit: u16) -> u32 {
    let hit = hit as u32;
    let len = if hit >> 13 == 0 { 7 } else { hit >> 13 };
    let rho = hit & 15;
    let west = ((rho >> 2) | (rho >> 3)) & 1;
    len | west << 8 | (hit & 0x1FFF) << 16
}

/// The CxtVLC lookups (Annex C) as rows of 128 [`scan_entry`]s, one per
/// seven-bit window: table 0's eight contexts, then table 1's, 2048 entries,
/// so that an index masked to 11 bits needs no check.
static ROWS: [u32; 2048] = rows();
/// Where table 1 starts in [`ROWS`].
const TABLE_1: usize = 8 * 128;

const fn rows() -> [u32; 2048] {
    let luts = [
        ht_tables::build_cxt_vlc_lut(ht_tables::CXT_VLC_TABLE_0),
        ht_tables::build_cxt_vlc_lut(ht_tables::CXT_VLC_TABLE_1),
    ];
    let mut rows = [0u32; 2048];
    let mut t = 0;
    while t < 2 {
        let mut c = 0;
        while c < 8 {
            let mut v = 0;
            while v < 128 {
                rows[(t * 8 + c) * 128 + v] = scan_entry(luts[t][c][v]);
                v += 1;
            }
            c += 1;
        }
        t += 1;
    }
    rows
}

/// The U-VLC of a quad pair (§7.3.6) as far as its prefixes decide it,
/// indexed by `present << 6` plus the next six VLC bits, where bit 0 of
/// `present` is the first quad's `u_off` and bit 1 the second's.
///
/// An entry holds in bits 0-4 the bits both prefixes and both suffixes take,
/// so that a shift by the entry skips them; in bits 8-10 and 11-13 each
/// quad's prefix value (0 for a quad without an offset); in bits 16-18 where
/// the first suffix starts; and in 19-21 and 22-24 each suffix's length. The
/// four-bit extensions after a suffix of 28 or more are left to the reader.
static U_PAIRS: [u32; 256] = u_pairs();

/// The U-VLC of a quad pair whole, when neither present quad has a prefix of 5,
/// indexed by `present << 8` plus the next eight VLC bits (`present` as in
/// [`U_PAIRS`]). Without a prefix of 5 a code is at most eight bits: two
/// prefixes of up to three and two one-bit suffixes. An entry holds in bits
/// 0-3 the bits the code takes, so that a shift by the entry skips them, the
/// first residual in bits 16-22 and the second in bits 24-30, where a quad's
/// entry and one shift away; [`SLOW`] marks a window where a present quad's
/// prefix is 5.
static U_FAST: [u32; 1024] = u_fast();

/// In [`U_FAST`], a window [`U_PAIRS`] has to take.
const SLOW: u32 = 1 << 31;

const fn u_fast() -> [u32; 1024] {
    let mut table = [0u32; 1024];
    let mut i = 0;
    while i < 1024 {
        let present = i >> 8;
        let mut bits = (i & 255) as u32;
        let (mut u1, mut u2, mut taken, mut slow) = (0, 0, 0, false);
        let (mut p1, mut p2) = (0, 0);
        if present & 1 != 0 {
            let (p, n) = u_prefix(bits);
            p1 = p;
            taken += n;
            bits >>= n;
        }
        if present & 2 != 0 {
            let (p, n) = u_prefix(bits);
            p2 = p;
            taken += n;
            bits >>= n;
        }
        if p1 == 5 || p2 == 5 {
            slow = true;
        } else {
            // Suffixes in order, one bit after a prefix of 3.
            u1 = p1;
            u2 = p2;
            if p1 == 3 {
                u1 += bits & 1;
                bits >>= 1;
                taken += 1;
            }
            if p2 == 3 {
                u2 += bits & 1;
                taken += 1;
            }
        }
        table[i] = if slow { SLOW } else { taken | u1 << 16 | u2 << 24 };
        i += 1;
    }
    table
}

/// One U-VLC prefix from the low bits of `bits`: its value and length.
const fn u_prefix(bits: u32) -> (u32, u32) {
    if bits & 1 != 0 {
        (1, 1)
    } else if bits & 2 != 0 {
        (2, 2)
    } else if bits & 4 != 0 {
        (3, 3)
    } else {
        (5, 3)
    }
}

/// Suffix bits after a U-VLC prefix value: one after 3, five after 5.
const fn suffix_bits(p: u32) -> u32 {
    match p {
        3 => 1,
        5 => 5,
        _ => 0,
    }
}

const fn u_pairs() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let present = i >> 6;
        let mut bits = (i & 63) as u32;
        let (mut p1, mut p2, mut taken) = (0, 0, 0);
        if present & 1 != 0 {
            let (p, n) = u_prefix(bits);
            p1 = p;
            taken += n;
            bits >>= n;
        }
        if present & 2 != 0 {
            let (p, n) = u_prefix(bits);
            p2 = p;
            taken += n;
        }
        let (n1, n2) = (suffix_bits(p1), suffix_bits(p2));
        table[i] = (taken + n1 + n2) | p1 << 8 | p2 << 11 | taken << 16 | n1 << 19 | n2 << 22;
        i += 1;
    }
    table
}

/// Appends bits to a byte buffer, first bit lowest, holding fewer than eight
/// between calls. The buffer is sized for the whole stream first, so a write
/// is a store at an index.
struct Packer<'a> {
    out: &'a mut [u8],
    /// The next byte to write.
    at: usize,
    acc: u64,
    n: u32,
}

impl<'a> Packer<'a> {
    /// A packer over `buf`, grown first to `need` bytes if it is shorter; the
    /// buffer keeps its length between blocks, so it grows (and is zeroed)
    /// only to the largest stream seen.
    fn new(buf: &'a mut Vec<u8>, need: usize) -> Self {
        if buf.len() < need {
            buf.resize(need, 0);
        }
        Packer { out: buf, at: 0, acc: 0, n: 0 }
    }

    /// One byte's worth of `bits` bits, at most eight.
    #[inline(always)]
    fn put(&mut self, v: u32, bits: u32) {
        self.acc |= u64::from(v) << self.n;
        self.n += bits;
        if self.n >= 8 {
            self.out[self.at] = self.acc as u8;
            self.at += 1;
            self.acc >>= 8;
            self.n -= 8;
        }
    }

    /// Sixty-four bits at once.
    #[inline(always)]
    fn put64(&mut self, v: u64) {
        self.out[self.at..self.at + 8].copy_from_slice(&(self.acc | v << self.n).to_le_bytes());
        self.at += 8;
        self.acc = if self.n == 0 { 0 } else { v >> (64 - self.n) };
    }

    /// The `bits` bits of `v`, 1 to 64, with none set above them.
    #[inline(always)]
    fn put_long(&mut self, v: u64, bits: u32) {
        self.out[self.at..self.at + 8].copy_from_slice(&(self.acc | v << self.n).to_le_bytes());
        let n = self.n + bits;
        // What the store left out when all 64 bits of it are full, else the byte it stopped in.
        self.acc = if n >= 64 { v >> 1 >> (63 - self.n) } else { (self.acc | v << self.n) >> (n & 56) };
        self.at += n as usize / 8;
        self.n = n % 8;
    }

    /// Whole bytes of `src` from `pos` on, sixteen at a time up to the first sixteen that hold an 0xFF; returns how many.
    /// The eight bytes before `pos` were the last put, so each output byte is two neighbouring input bytes, shifted.
    #[inline(always)]
    fn put_run(&mut self, src: &[u8], pos: usize) -> usize {
        let n = self.n;
        let (now, before) = (&src[pos..], &src[pos - 8..]);
        let out = &mut self.out[self.at..];
        let mut done = 0;
        for ((a, b), o) in
            now.as_chunks::<16>().0.iter().zip(before[..].as_chunks::<16>().0).zip(out.as_chunks_mut::<16>().0)
        {
            if a.iter().fold(0, |m, &v| v.max(m)) == 0xFF {
                break;
            }
            let word = |s: &[u8; 16], k: usize| u64::from_le_bytes(s[k..k + 8].try_into().unwrap());
            let (w0, w1, z) = (word(a, 0), word(a, 8), word(b, 0));
            let r = [w0 << n | z >> 1 >> (63 - n), w1 << n | w0 >> 1 >> (63 - n)];
            o[..8].copy_from_slice(&r[0].to_le_bytes());
            o[8..].copy_from_slice(&r[1].to_le_bytes());
            done += 16;
        }
        if done > 0 {
            self.at += done;
            self.acc = u64::from(now[done - 1]) << n >> 8;
        }
        done
    }

    fn bits(&self) -> u64 {
        self.at as u64 * 8 + u64::from(self.n)
    }

    /// Ones from here on, for [`PAD`] bytes past the last bit put. Returns how
    /// many bytes the stream takes in the buffer, padding included.
    fn end_with_ones(self) -> usize {
        self.out[self.at] = (self.acc | !0u64 << self.n) as u8;
        self.out[self.at + 1..self.at + 1 + PAD].fill(0xFF);
        self.at + 1 + PAD
    }
}

/// Unstuff the MagSgn stream (§7.1.2): the first `pcup` bytes, then the
/// `0xFF` that follows them. Returns how many bits a reader may consume, which
/// stops before the first byte that breaks the stuffing rule, or after that
/// `0xFF`, and how many bytes of `out` the stream takes.
#[inline(never)]
fn unstuff_magsgn(dcup: &[u8], pcup: usize, out: &mut Vec<u8>) -> (u64, usize) {
    let mut p = Packer::new(out, pcup + PAD + 16);
    let src = &dcup[..pcup];
    let mut pos = 0;
    // Whether the last byte was 0xFF, after which a byte holds seven bits.
    let mut short = false;
    let readable = loop {
        let Some(word) = src.get(pos..pos + 8) else {
            // The last bytes one at a time, then the 0xFF past them.
            let bits = if short { 7 } else { 8 };
            let Some(&byte) = src.get(pos) else {
                p.put((1 << bits) - 1, bits);
                break p.bits();
            };
            if u32::from(byte) >> bits != 0 {
                break p.bits();
            }
            p.put(u32::from(byte), bits);
            short = byte == 0xFF;
            pos += 1;
            continue;
        };
        let word = u64::from_le_bytes(word.try_into().unwrap());
        if short && word & 0x80 != 0 {
            break p.bits();
        }
        // The bytes up to the word's first 0xFF, that one included, less the stuffed bit.
        let ff = (!word).wrapping_sub(0x0101_0101_0101_0101) & word & 0x8080_8080_8080_8080;
        let (v, gone) = if short { (word & 0x7F | word >> 8 << 7, 1) } else { (word, 0) };
        if ff == 0 {
            p.put_long(v, 64 - gone);
            pos += 8;
            short = false;
            pos += p.put_run(src, pos);
        } else {
            let n = ff.trailing_zeros() + 1;
            p.put_long(v & (u64::MAX >> (64 - n) >> gone), n - gone);
            pos += n as usize / 8;
            short = true;
        }
    };
    (readable, p.end_with_ones())
}

/// Unstuff the VLC stream (§7.1.4), which runs backward from the high nibble
/// of the second-last byte down to byte `pcup`, into forward order. Returns
/// how many bits a reader may consume and how many bytes of `out` the stream
/// takes.
#[inline(never)]
fn unstuff_vlc(dcup: &[u8], pcup: usize, out: &mut Vec<u8>) -> (u64, usize) {
    let lcup = dcup.len();
    let mut p = Packer::new(out, VLC_BYTES);
    let mut last = u32::from(dcup[lcup - 2]) | 0x0F;
    let nibble = last >> 4;
    let bits = if nibble & 7 < 7 { 4 } else { 3 };
    p.put(nibble & ((1 << bits) - 1), bits);
    // `end` is one past the next byte to read, walking down to `pcup`.
    let mut end = lcup - 2;
    while end > pcup {
        if end >= pcup + 8 {
            let word = u64::from_be_bytes(dcup[end - 8..end].try_into().unwrap());
            if !has_byte(word | 0x8080_8080_8080_8080, 0xFF) {
                p.put64(word);
                last = u32::from(dcup[end - 8]);
                end -= 8;
                continue;
            }
        }
        let byte = u32::from(dcup[end - 1]);
        let bits = if last > 0x8F && byte & 0x7F == 0x7F { 7 } else { 8 };
        p.put(byte & ((1 << bits) - 1), bits);
        last = byte;
        end -= 1;
    }
    let readable = p.bits();
    (readable, p.end_with_ones())
}


/// Bytes of the unstuffed VLC buffer: what a VLC stream can take, at most
/// `Scup` (4079) bytes less the two that hold `Scup`, and [`PAD`], so that the
/// window reads it at an index held below its end without a check.
const VLC_BYTES: usize = 4096;

/// A reader over an unstuffed VLC stream that holds 56 to 63 bits after each
/// [`Self::fill`], first bit lowest. Past its stream and padding the buffer
/// holds whatever an earlier block left, which only a stream already beyond
/// its readable bits reaches.
#[derive(Clone, Copy)]
struct Window<'a> {
    buf: &'a [u8; VLC_BYTES],
    /// The next byte not yet wholly in `acc`.
    next: usize,
    acc: u64,
    n: u32,
}

impl<'a> Window<'a> {
    fn new(buf: &'a [u8; VLC_BYTES]) -> Self {
        let mut w = Window { buf, next: 0, acc: 0, n: 0 };
        w.fill();
        w
    }

    /// Top up to at least 56 bits.
    #[inline(always)]
    fn fill(&mut self) {
        let at = self.next.min(VLC_BYTES - 8);
        let word = u64::from_le_bytes(self.buf[at..at + 8].try_into().unwrap());
        self.acc |= word << self.n;
        self.next += ((63 - self.n) >> 3) as usize;
        self.n |= 56;
    }

    #[inline(always)]
    fn skip(&mut self, bits: u32) {
        self.acc >>= bits;
        self.n -= bits;
    }

    fn consumed(&self) -> u64 {
        self.next as u64 * 8 - u64::from(self.n)
    }
}

/// The MEL decoder (§7.3.3), which yields symbols a run at a time. The
/// symbols decoded ahead live with the caller, as `syms` and `held`: bit 0 of
/// `syms` is the next one, `held` of them are there, and the bits above are
/// zero.
#[derive(Clone, Copy)]
struct MelSource<'s, 'a> {
    seg: &'s CleanupSegment<'a>,
    bits: MelBits,
    k: usize,
    /// Symbols decoded ahead: bit 0 is the next, `held` of them are there,
    /// and the bits above are zero.
    syms: u64,
    held: u32,
}

impl<'s, 'a> MelSource<'s, 'a> {
    fn new(seg: &'s CleanupSegment<'a>) -> Self {
        MelSource { seg, bits: MelBits::new(seg), k: 0, syms: 0, held: 0 }
    }

    /// Decode codewords until at least 32 symbols are held. A codeword adds at
    /// most 32, so `held` stays below 64.
    #[cold]
    #[inline(never)]
    fn top_up(&mut self, mut syms: u64, mut held: u32) -> (u64, u32) {
        while held < 32 {
            // A codeword takes at most six bits.
            if self.bits.held() < 6 {
                self.bits.fill(self.seg);
            }
            let e = MEL_E[self.k];
            // A 1 is a run of `2^e` symbols; a 0 and `e` bits are a shorter
            // run and the symbol that ends it.
            if self.bits.next_is_one() {
                self.bits.take(1);
                held += 1 << e;
                self.k = (self.k + 1).min(12);
            } else {
                // The 0 is the word's top bit, so the word is the run.
                let run = self.bits.take(e + 1);
                syms |= 1 << (held + run);
                held += run + 1;
                self.k = self.k.saturating_sub(1);
            }
        }
        (syms, held)
    }
}

/// The state the quad scan carries from quad to quad, copied into a local
/// while a line-pair runs so that it stays in registers. The MEL decoder's
/// own state stays behind a reference: only its cold top-up touches it.
#[derive(Clone, Copy)]
struct QuadScan<'a> {
    vlc: Window<'a>,
}

impl QuadScan<'_> {
    /// Make sure `n` MEL symbols are held. (Plain `inline`, not `always`: in
    /// the x86-64-v3 copy it then carries the copy's features, as the
    /// out-of-line top-up it calls does.)
    #[inline]
    fn need_mel(&mut self, mel: &mut MelSource, n: u32) {
        if mel.held < n {
            (mel.syms, mel.held) = mel.top_up(mel.syms, mel.held);
        }
    }

    /// Read the codeword at `row` (a row of [`ROWS`]) and return its entry.
    #[inline(always)]
    fn codeword(&mut self, row: usize) -> u32 {
        let e = ROWS[(row + (self.vlc.acc & 127) as usize) & 2047];
        self.vlc.acc = self.vlc.acc.wrapping_shr(e);
        self.vlc.n -= e & 7;
        e
    }

    /// `decodeSigEMB` (§7.3.5) on a later line-pair, for a quad whose context
    /// has `north_row`, its north half as a row offset, and whose west
    /// neighbour's entry is `west`. An all-zero context, rare in a block
    /// with any detail, takes a MEL symbol first, out of line. (Plain
    /// `inline`, as [`Self::need_mel`].)
    #[inline]
    fn later(&mut self, mel: &mut MelSource, north_row: usize, west: u32) -> u32 {
        let row = north_row | (west & 0x100) as usize;
        if row == 0 {
            return self.all_zero(mel, TABLE_1);
        }
        self.codeword(TABLE_1 + row)
    }

    /// [`Self::later`] without taking the codeword's bits: the entry, read
    /// from the bits held now. A pair's first codeword fits in what the pair
    /// before it left, so its lookup need not wait for a refill.
    #[inline]
    fn later_entry(&mut self, mel: &mut MelSource, north_row: usize, west: u32) -> u32 {
        let row = north_row | (west & 0x100) as usize;
        if row == 0 {
            return mel_quad(mel, self.vlc.acc, TABLE_1);
        }
        ROWS[(TABLE_1 + row + (self.vlc.acc & 127) as usize) & 2047]
    }

    /// Take the bits of the codeword whose entry is `e`.
    #[inline(always)]
    fn take(&mut self, e: u32) {
        self.vlc.acc = self.vlc.acc.wrapping_shr(e);
        self.vlc.n -= e & 7;
    }

    /// A quad with an all-zero context in the table starting at `table`: a MEL
    /// symbol, then its codeword when the symbol is 1, or nothing.
    #[inline]
    fn all_zero(&mut self, mel: &mut MelSource, table: usize) -> u32 {
        let e = mel_quad(mel, self.vlc.acc, table);
        self.vlc.acc = self.vlc.acc.wrapping_shr(e);
        self.vlc.n -= e & 7;
        e
    }

    /// `decodeSigEMB` on the first line-pair, whose context (Formula 1) comes
    /// from the west neighbour's significance `west_rho` alone.
    #[inline]
    fn first(&mut self, mel: &mut MelSource, west_rho: u32) -> u32 {
        let c = ((west_rho | west_rho >> 1) & 1) + 2 * ((west_rho >> 2) & 1) + 4 * ((west_rho >> 3) & 1);
        if c == 0 {
            return self.all_zero(mel, 0);
        }
        self.codeword((c as usize) * 128)
    }

    /// The residuals `u` of a quad pair whose entries are `e1` and `e2`
    /// (§7.3.6, Formula 3): both prefixes, both suffixes, then both
    /// extensions, as §7.3.4 orders them. A quad without an offset reads
    /// nothing and gets 0. One lookup takes the whole code unless a prefix is
    /// 5, which goes out of line. The residuals come back shifted to bit 16,
    /// where a quad's entry keeps them. (Plain `inline`, as
    /// [`Self::need_mel`].)
    #[inline]
    fn residuals(&mut self, e1: u32, e2: u32) -> (u32, u32) {
        let present = ((e1 >> 20) & 1) | ((e2 >> 19) & 2);
        let u = U_FAST[(present << 8 | (self.vlc.acc & 255) as u32) as usize];
        if u & SLOW != 0 {
            let (acc, n, u1, u2) = residuals_wide(self.vlc.acc, self.vlc.n, present);
            (self.vlc.acc, self.vlc.n) = (acc, n);
            return (u1 << 16, u2 << 16);
        }
        self.vlc.acc = self.vlc.acc.wrapping_shr(u);
        self.vlc.n -= u & 15;
        (u & 0x7F_0000, (u >> 8) & 0x7F_0000)
    }

    /// One U-VLC residual alone (Formula 3).
    #[inline]
    fn residual(&mut self) -> u32 {
        self.residuals(1 << 20, 0).0 >> 16
    }
}

/// [`QuadScan::all_zero`]'s work: take a MEL symbol (a top-up first if none is
/// held), and when it is 1 the codeword for context 0 of the table starting at
/// `table`, from the VLC bits `acc`. Returns the codeword's entry, 0 when there
/// is none.
#[inline(never)]
fn mel_quad(mel: &mut MelSource, acc: u64, table: usize) -> u32 {
    if mel.held == 0 {
        (mel.syms, mel.held) = mel.top_up(mel.syms, mel.held);
    }
    let sym = mel.syms & 1;
    mel.syms >>= 1;
    mel.held -= 1;
    if sym != 0 { ROWS[(table + (acc & 127) as usize) & 2047] } else { 0 }
}

/// The U-VLC of a quad pair with a prefix of 5, from the bits `acc` holding
/// `n`: as [`QuadScan::residuals`], with the suffixes and extensions read
/// through [`U_PAIRS`]. Returns the bits and count left and the two residuals.
#[cold]
#[inline(never)]
fn residuals_wide(acc: u64, n: u32, present: u32) -> (u64, u32, u32, u32) {
    let u = U_PAIRS[(present << 6 | (acc & 63) as u32) as usize];
    let at = (u >> 16) & 7;
    let (n1, n2) = ((u >> 19) & 7, (u >> 22) & 7);
    let s1 = (acc >> at) as u32 & ((1 << n1) - 1);
    let s2 = (acc >> (at + n1)) as u32 & ((1 << n2) - 1);
    let mut u1 = ((u >> 8) & 7) + s1;
    let mut u2 = ((u >> 11) & 7) + s2;
    let mut rest = acc.wrapping_shr(u);
    let mut n = n - (u & 31);
    if s1 >= 28 {
        u1 += 4 * (rest & 15) as u32;
        rest >>= 4;
        n -= 4;
    }
    if s2 >= 28 {
        u2 += 4 * (rest & 15) as u32;
        rest >>= 4;
        n -= 4;
    }
    (rest, n, u1, u2)
}

/// The quad scan of the first line-pair: contexts from the west alone, table
/// 0, and the residual coupling of §7.3.6 when both quads of a pair have an
/// offset and the second is not all-zero context.
#[inline(never)]
fn scan_first_line(scan_in: &mut QuadScan, mel: &mut MelSource, quads: &mut [u32]) {
    let mut scan = *scan_in;
    let qw = quads.len();
    let mut west = 0u32;
    let mut qx = 0;
    while qx < qw {
        scan.vlc.fill();
        scan.need_mel(mel, 3);
        let e1 = scan.first(mel, west);
        west = (e1 >> 16) & 15;
        let pair = qx + 1 < qw;
        let (e2, coupled) = if pair {
            // The second quad's context is all-zero exactly when it takes a
            // MEL symbol of its own.
            let all_zero = west == 0;
            let e2 = scan.first(mel, west);
            west = (e2 >> 16) & 15;
            (e2, !all_zero)
        } else {
            (0, false)
        };
        let both = (e1 >> 20) & (e2 >> 20) & 1 == 1;
        let (u1, u2) = if both && coupled {
            let sym = (mel.syms & 1) as u32;
            mel.syms >>= 1;
            mel.held -= 1;
            if sym == 1 {
                let (a, b) = scan.residuals(e1, e2);
                (a + (2 << 16), b + (2 << 16))
            } else {
                // At most one of the two exceeds 2. The first quad's prefix
                // comes first; past 2 it leaves the second quad one bit, read
                // straight after that prefix and before the first quad's
                // suffix.
                let (p1, n) = u_prefix(scan.vlc.acc as u32);
                scan.vlc.skip(n);
                if p1 > 2 {
                    let u2 = (scan.vlc.acc & 1) as u32 + 1;
                    scan.vlc.skip(1);
                    let n1 = suffix_bits(p1);
                    let s1 = scan.vlc.acc as u32 & ((1 << n1) - 1);
                    scan.vlc.skip(n1);
                    let x1n = u32::from(s1 >= 28) * 4;
                    let x1 = scan.vlc.acc as u32 & ((1 << x1n) - 1);
                    scan.vlc.skip(x1n);
                    ((p1 + s1 + 4 * x1) << 16, u2 << 16)
                } else {
                    (p1 << 16, scan.residual() << 16)
                }
            }
        } else {
            scan.residuals(e1, e2)
        };
        quads[qx] = (e1 >> 16) | u1;
        if pair {
            quads[qx + 1] = (e2 >> 16) | u2;
        }
        qx += 2;
    }
    *scan_in = scan;
}

/// The north half of a quad's context (Formula 2) as a row offset of
/// [`ROWS`]: from the significance of the quads above it, to the north-west
/// `nw`, north `n` and north-east `ne`.
#[inline(always)]
fn north_row(nw: u32, n: u32, ne: u32) -> usize {
    ((((nw >> 3) | (n >> 1)) & 1 | (((n >> 3) | (ne >> 1)) & 1) << 2) << 7) as usize
}

/// The north half of the context of each quad below the line-pair `above`
/// (its quads, with an entry of 0 before and after them), as row offsets of
/// [`ROWS`]: one pass over the row, so the quad scan loads one value a quad.
fn north_rows(above: &[u32], out: &mut [u16]) {
    for (o, a) in out.iter_mut().zip(above.windows(3)) {
        *o = north_row(a[0], a[1], a[2]) as u16;
    }
}

/// The quad pairs of one line-pair: as [`scan_line`]'s loop, the entry of the
/// quad to the west in `$west`.
macro_rules! quad_pair {
    ($scan:expr, $mel:expr, $n:expr, $q:expr, $west:expr) => {{
        let e1 = $scan.later_entry($mel, usize::from($n[0]), $west);
        $scan.vlc.fill();
        $scan.take(e1);
        let e2 = $scan.later($mel, usize::from($n[1]), e1);
        $west = e2;
        let (u1, u2) = $scan.residuals(e1, e2);
        $q[0] = (e1 >> 16) | u1;
        $q[1] = (e2 >> 16) | u2;
    }};
}

/// The quad scan of a later line-pair, `north` holding each quad's north
/// context from [`north_rows`].
///
/// The scan's state is copied in and out, so that inside the loop it lives in
/// registers: state behind a reference would be stored back before every check
/// that could panic.
#[inline(never)]
fn scan_line(scan_in: &mut QuadScan, mel: &mut MelSource, north: &[u16], quads: &mut [u32]) {
    let mut scan = *scan_in;
    let qw = quads.len();
    // The entry of the quad to the west; none for the first.
    let mut west = 0u32;
    // The pair before left at least 18 bits, so each pair's first codeword is
    // read before the refill and its lookup runs alongside the refill's load.
    // A pair takes at most 38 bits of the 56 a refill holds.
    for (q, n) in quads.as_chunks_mut::<2>().0.iter_mut().zip(north.as_chunks::<2>().0) {
        quad_pair!(scan, mel, n, q, west);
    }
    if qw % 2 == 1 {
        odd_quad(&mut scan, mel, north, quads, west);
    }
    *scan_in = scan;
}

/// The last quad of a line-pair of odd width, alone in its pair; `west` is
/// the entry of the quad before it.
#[inline]
fn odd_quad(scan: &mut QuadScan, mel: &mut MelSource, north: &[u16], quads: &mut [u32], west: u32) {
    let qx = quads.len() - 1;
    let e1 = scan.later_entry(mel, usize::from(north[qx]), west);
    scan.vlc.fill();
    scan.take(e1);
    let (u1, _) = scan.residuals(e1, 0);
    quads[qx] = (e1 >> 16) | u1;
}

/// [`scan_line`] for one line-pair of each of two blocks of one width, their
/// quad pairs taken in turn.
#[inline(never)]
fn scan_two_lines(
    [scan_a, scan_b]: [&mut QuadScan; 2],
    [mel_a, mel_b]: [&mut MelSource; 2],
    [north_a, north_b]: [&[u16]; 2],
    [quads_a, quads_b]: [&mut [u32]; 2],
) {
    let (mut a, mut b) = (*scan_a, *scan_b);
    let qw = quads_a.len();
    let (mut west_a, mut west_b) = (0u32, 0u32);
    let pairs_a = quads_a.as_chunks_mut::<2>().0.iter_mut().zip(north_a.as_chunks::<2>().0);
    let pairs_b = quads_b.as_chunks_mut::<2>().0.iter_mut().zip(north_b.as_chunks::<2>().0);
    for ((qa, na), (qb, nb)) in pairs_a.zip(pairs_b) {
        quad_pair!(a, mel_a, na, qa, west_a);
        quad_pair!(b, mel_b, nb, qb, west_b);
    }
    if qw % 2 == 1 {
        odd_quad(&mut a, mel_a, north_a, quads_a, west_a);
        odd_quad(&mut b, mel_b, north_b, quads_b, west_b);
    }
    (*scan_a, *scan_b) = (a, b);
}

/// [`scan_two_lines`] for lines of two widths: the quad pairs in turn while
/// both have them, and the wider line's after alone.
#[inline(never)]
fn scan_two_lines_any(
    [scan_a, scan_b]: [&mut QuadScan; 2],
    [mel_a, mel_b]: [&mut MelSource; 2],
    [north_a, north_b]: [&[u16]; 2],
    [quads_a, quads_b]: [&mut [u32]; 2],
) {
    let (mut a, mut b) = (*scan_a, *scan_b);
    let (qwa, qwb) = (quads_a.len(), quads_b.len());
    let (mut west_a, mut west_b) = (0u32, 0u32);
    {
        let mut pairs_a = quads_a.as_chunks_mut::<2>().0.iter_mut().zip(north_a.as_chunks::<2>().0);
        let mut pairs_b = quads_b.as_chunks_mut::<2>().0.iter_mut().zip(north_b.as_chunks::<2>().0);
        let both = qwa.min(qwb) / 2;
        for ((qa, na), (qb, nb)) in (&mut pairs_a).take(both).zip((&mut pairs_b).take(both)) {
            quad_pair!(a, mel_a, na, qa, west_a);
            quad_pair!(b, mel_b, nb, qb, west_b);
        }
        for (qa, na) in pairs_a {
            quad_pair!(a, mel_a, na, qa, west_a);
        }
        for (qb, nb) in pairs_b {
            quad_pair!(b, mel_b, nb, qb, west_b);
        }
    }
    if qwa % 2 == 1 {
        odd_quad(&mut a, mel_a, north_a, quads_a, west_a);
    }
    if qwb % 2 == 1 {
        odd_quad(&mut b, mel_b, north_b, quads_b, west_b);
    }
    (*scan_a, *scan_b) = (a, b);
}

/// A cleanup-only block whose two streams are unstuffed into its scratch, ready
/// for its quad scan.
struct Ready<'a> {
    seg: CleanupSegment<'a>,
    w: usize,
    h: usize,
    qw: usize,
    qh: usize,
    p_shift: u32,
    vlc_readable: u64,
    mag_readable: u64,
    mag_len: usize,
}

/// Frame the cleanup segment `dcup` of a `w` x `h` block and unstuff its
/// streams into `s`; `None` for a block the one-scan decoder must take.
fn ready<'a>(
    dcup: &'a [u8],
    w: usize,
    h: usize,
    p_shift: u32,
    s: &mut crate::recycle::HtCleanupScratch,
) -> crate::error::Result<Option<Ready<'a>>> {
    #[cfg(test)]
    crate::recycle::TWO_SCAN_BLOCKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let seg = CleanupSegment::new(dcup)?;
    if p_shift > 31 || w == 0 || h == 0 {
        return Ok(None);
    }
    let (vlc_readable, _) = unstuff_vlc(dcup, seg.pcup(), &mut s.vlc);
    let (mag_readable, mag_len) = unstuff_magsgn(dcup, seg.pcup(), &mut s.mag);
    let (qw, qh) = (w.div_ceil(2), h.div_ceil(2));
    // Each line-pair's quads, with an entry of 0 before and after them for
    // the context of the line-pair below.
    s.quads.resize((qw + 2) * qh, 0);
    s.north.resize(qw, 0);
    Ok(Some(Ready { seg, w, h, qw, qh, p_shift, vlc_readable, mag_readable, mag_len }))
}

/// The quad scan of every line-pair of `b` into `s.quads`: it needs nothing
/// from the samples, which then take the whole block in one call. Returns the
/// VLC bits it consumed.
fn scan_block(b: &Ready, s: &mut crate::recycle::HtCleanupScratch) -> u64 {
    let qw = b.qw;
    let vlc: &[u8; VLC_BYTES] = s.vlc[..VLC_BYTES].try_into().unwrap();
    let mut scan = QuadScan { vlc: Window::new(vlc) };
    let mut mel = MelSource::new(&b.seg);
    s.quads[0] = 0;
    scan_first_line(&mut scan, &mut mel, &mut s.quads[1..qw + 1]);
    s.quads[qw + 1] = 0;
    scan_lines(b, &mut s.quads, &mut s.north, &mut scan, &mut mel, 1);
    scan.vlc.consumed()
}

/// The quad scan of `b`'s line-pairs from `from` on, each alone.
fn scan_lines(b: &Ready, quads: &mut [u32], north: &mut [u16], scan: &mut QuadScan, mel: &mut MelSource, from: usize) {
    let (qw, stride) = (b.qw, b.qw + 2);
    for qy in from..b.qh {
        let (done, rest) = quads.split_at_mut(qy * stride);
        let line = &mut rest[..stride];
        line[0] = 0;
        line[qw + 1] = 0;
        north_rows(&done[(qy - 1) * stride..qy * stride], &mut north[..qw]);
        scan_line(scan, mel, &north[..qw], &mut line[1..qw + 1]);
    }
}

/// [`scan_block`] for two blocks at once, line-pair by line-pair with their
/// quad pairs taken in turn: each scan is one chain of lookups, each waiting
/// on the one before, and two chains side by side give the core work for the
/// waits. The taller block's line-pairs past the other's go alone.
fn scan_two(
    a: &Ready,
    sa: &mut crate::recycle::HtCleanupScratch,
    b: &Ready,
    sb: &mut crate::recycle::HtCleanupScratch,
) -> (u64, u64) {
    let (qwa, sta, qwb, stb) = (a.qw, a.qw + 2, b.qw, b.qw + 2);
    let va: &[u8; VLC_BYTES] = sa.vlc[..VLC_BYTES].try_into().unwrap();
    let vb: &[u8; VLC_BYTES] = sb.vlc[..VLC_BYTES].try_into().unwrap();
    let (mut scan_a, mut scan_b) = (QuadScan { vlc: Window::new(va) }, QuadScan { vlc: Window::new(vb) });
    let (mut mel_a, mut mel_b) = (MelSource::new(&a.seg), MelSource::new(&b.seg));
    for (scan, mel, quads, qw) in
        [(&mut scan_a, &mut mel_a, &mut sa.quads, qwa), (&mut scan_b, &mut mel_b, &mut sb.quads, qwb)]
    {
        quads[0] = 0;
        scan_first_line(scan, mel, &mut quads[1..qw + 1]);
        quads[qw + 1] = 0;
    }
    let both = a.qh.min(b.qh);
    for qy in 1..both {
        let (done_a, rest_a) = sa.quads.split_at_mut(qy * sta);
        let (done_b, rest_b) = sb.quads.split_at_mut(qy * stb);
        let (line_a, line_b) = (&mut rest_a[..sta], &mut rest_b[..stb]);
        (line_a[0], line_a[qwa + 1], line_b[0], line_b[qwb + 1]) = (0, 0, 0, 0);
        north_rows(&done_a[(qy - 1) * sta..qy * sta], &mut sa.north[..qwa]);
        north_rows(&done_b[(qy - 1) * stb..qy * stb], &mut sb.north[..qwb]);
        let lines = if qwa == qwb { scan_two_lines } else { scan_two_lines_any };
        lines(
            [&mut scan_a, &mut scan_b],
            [&mut mel_a, &mut mel_b],
            [&sa.north[..qwa], &sb.north[..qwb]],
            [&mut line_a[1..qwa + 1], &mut line_b[1..qwb + 1]],
        );
    }
    let from = both.max(1);
    scan_lines(a, &mut sa.quads, &mut sa.north, &mut scan_a, &mut mel_a, from);
    scan_lines(b, &mut sb.quads, &mut sb.north, &mut scan_b, &mut mel_b, from);
    (scan_a.vlc.consumed(), scan_b.vlc.consumed())
}

/// Where blocks write their samples: a band of 32-bit coefficients, or of
/// 16-bit ones for a band whose coefficients fit them.
pub(crate) enum Out<'a> {
    Wide(&'a mut [i32]),
    Narrow(&'a mut [i16]),
}

/// The `w x h` samples of `rows` (rows `stride` apart) into the 16-bit band
/// `band` at `(x0, y0)`: `false`, with nothing written, when one of them does
/// not fit 16 bits.
pub(crate) fn narrow_into(
    band: &mut [i16],
    band_w: usize,
    (x0, y0): (usize, usize),
    rows: &[i32],
    stride: usize,
    (w, h): (usize, usize),
) -> bool {
    // The range first and the copy after, each row a plain run of lanes.
    let (mut lo, mut hi) = (0i32, 0i32);
    for k in 0..h {
        for &v in &rows[k * stride..k * stride + w] {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if lo < i32::from(i16::MIN) || hi > i32::from(i16::MAX) {
        return false;
    }
    for k in 0..h {
        let at = (y0 + k) * band_w + x0;
        for (d, &v) in band[at..at + w].iter_mut().zip(&rows[k * stride..k * stride + w]) {
            *d = v as i16;
        }
    }
    true
}

/// The samples of `b` after its scan, which consumed `consumed` VLC bits,
/// into `out` at `(bx0, by0)`: `true` when the block is done, `false`, with
/// its rectangle zeroed, when the one-scan decoder must take it. A 16-bit
/// band takes a whole block's samples as 16 bits when its bounds show they
/// fit, and other blocks' through 32-bit rows of their own; a block whose
/// samples may not fit is left too.
#[allow(clippy::too_many_arguments)]
fn samples(
    b: &Ready,
    s: &mut crate::recycle::HtCleanupScratch,
    consumed: u64,
    out: &mut Out,
    band_w: usize,
    bx0: usize,
    by0: usize,
) -> bool {
    let (w, h, qw, qh, p_shift) = (b.w, b.h, b.qw, b.qh, b.p_shift);
    let half = if p_shift >= 1 { 1u64 << (p_shift - 1) } else { 0 };
    let one = ((1u64 << p_shift) + half) as u32;
    let stride = qw + 2;
    // The samples go straight into the band when the block's rows and columns
    // come in whole pairs, else through a block of their own.
    // With the room past each row, a line's last quads are read in place.
    s.exps.resize(4 * qw + 4 + petunia_kernels::htj2k::EXPS_ROOM, 0);
    let mag = &s.mag[..b.mag_len];
    let mut fits = true;
    let whole = 2 * qw == w && 2 * qh == h;
    let (at, widest) = match &mut *out {
        Out::Wide(band_out) if whole => {
            let out = &mut band_out[by0 * band_w + bx0..];
            petunia_kernels::htj2k::block(mag, &s.quads, stride, qw, qh, p_shift, one, out, band_w, &mut s.exps)
        }
        Out::Narrow(band) if whole => {
            // Every magnitude is below 2^15 when the widest bound plus the
            // shift is at most 14, and then the 16-bit samples are the block's.
            let out = &mut band[by0 * band_w + bx0..];
            let (quads, exps) = (&s.quads, &mut s.exps);
            let r = petunia_kernels::htj2k::block_i16(mag, quads, stride, qw, qh, p_shift, one, out, band_w, exps);
            fits = r.1 + p_shift <= 14;
            r
        }
        // A block of an odd width or height through rows of its own, cut to
        // its size.
        Out::Wide(band_out) => {
            s.rows.resize(4 * qw * qh, 0);
            let rows = &mut s.rows;
            let (quads, exps) = (&s.quads, &mut s.exps);
            let r = petunia_kernels::htj2k::block(mag, quads, stride, qw, qh, p_shift, one, rows, 2 * qw, exps);
            for (y, row) in s.rows.chunks_exact(2 * qw).take(h).enumerate() {
                let dst = (by0 + y) * band_w + bx0;
                band_out[dst..dst + w].copy_from_slice(&row[..w]);
            }
            r
        }
        Out::Narrow(band) => {
            s.rows16.resize(4 * qw * qh, 0);
            let rows = &mut s.rows16;
            let (quads, exps) = (&s.quads, &mut s.exps);
            let r = petunia_kernels::htj2k::block_i16(mag, quads, stride, qw, qh, p_shift, one, rows, 2 * qw, exps);
            fits = r.1 + p_shift <= 14;
            for (y, row) in s.rows16.chunks_exact(2 * qw).take(h).enumerate() {
                let dst = (by0 + y) * band_w + bx0;
                band[dst..dst + w].copy_from_slice(&row[..w]);
            }
            r
        }
    };
    if consumed > b.vlc_readable || widest > WIDEST || at > b.mag_readable || !fits {
        for y in 0..h {
            let dst = (by0 + y) * band_w + bx0;
            match &mut *out {
                Out::Wide(band_out) => band_out[dst..dst + w].fill(0),
                Out::Narrow(band) => band[dst..dst + w].fill(0),
            }
        }
        return false;
    }
    true
}

/// Decode a cleanup-only HT block (`Z_blk == 1`, no ROI shift) of `w` x `h`
/// samples into `band_out` at `(bx0, by0)`, writing every sample of the block.
///
/// Returns `Ok(false)`, with the block's rectangle zeroed, when the block is
/// one the one-scan decoder must take, and the segment errors as that decoder
/// does.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_cleanup_block(
    dcup: &[u8],
    w: usize,
    h: usize,
    p_shift: u32,
    band_out: &mut [i32],
    band_w: usize,
    bx0: usize,
    by0: usize,
    scratch: &mut crate::recycle::HtCleanupScratch,
) -> crate::error::Result<bool> {
    let Some(b) = ready(dcup, w, h, p_shift, scratch)? else { return Ok(false) };
    let consumed = scan_block(&b, scratch);
    Ok(samples(&b, scratch, consumed, &mut Out::Wide(band_out), band_w, bx0, by0))
}

/// A block for [`decode_cleanup_pair`] or [`decode_cleanup_one`]: its cleanup
/// segment, its `p_shift`, its place in the band and its size.
pub(crate) struct PairBlock<'a> {
    pub dcup: &'a [u8],
    pub p_shift: u32,
    pub bx0: usize,
    pub by0: usize,
    pub w: usize,
    pub h: usize,
}

/// [`decode_cleanup_block`] of one block into `out`, a band of 32-bit or
/// 16-bit coefficients.
pub(crate) fn decode_cleanup_one(
    a: &PairBlock,
    out: &mut Out,
    band_w: usize,
    s: &mut crate::recycle::HtCleanupScratch,
) -> crate::error::Result<bool> {
    let Some(r) = ready(a.dcup, a.w, a.h, a.p_shift, s)? else { return Ok(false) };
    let consumed = scan_block(&r, s);
    Ok(samples(&r, s, consumed, out, band_w, a.bx0, a.by0))
}

/// [`decode_cleanup_block`] for two blocks of one band, their quad scans run
/// side by side. Returns, for each, what that function would: the first
/// block's error comes before anything is done to the second.
pub(crate) fn decode_cleanup_pair(
    a: &PairBlock,
    b: &PairBlock,
    out: &mut Out,
    band_w: usize,
    sa: &mut crate::recycle::HtCleanupScratch,
    sb: &mut crate::recycle::HtCleanupScratch,
) -> [crate::error::Result<bool>; 2] {
    pair_with(a, b, sa, sb, |second, r, s, consumed| {
        let at = if second { b } else { a };
        samples(r, s, consumed, out, band_w, at.bx0, at.by0)
    })
}

/// [`decode_cleanup_pair`] for two blocks each with a band of its own: `a`
/// into `out_a`, `b` into `out_b`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_cleanup_pair_two(
    a: &PairBlock,
    out_a: &mut Out,
    band_w_a: usize,
    b: &PairBlock,
    out_b: &mut Out,
    band_w_b: usize,
    sa: &mut crate::recycle::HtCleanupScratch,
    sb: &mut crate::recycle::HtCleanupScratch,
) -> [crate::error::Result<bool>; 2] {
    pair_with(a, b, sa, sb, |second, r, s, consumed| match second {
        false => samples(r, s, consumed, out_a, band_w_a, a.bx0, a.by0),
        true => samples(r, s, consumed, out_b, band_w_b, b.bx0, b.by0),
    })
}

/// The two blocks' streams made ready and their quad scans run side by side,
/// each block's samples then made by `put(second, block, scratch, consumed)`.
fn pair_with(
    a: &PairBlock,
    b: &PairBlock,
    sa: &mut crate::recycle::HtCleanupScratch,
    sb: &mut crate::recycle::HtCleanupScratch,
    mut put: impl FnMut(bool, &Ready, &mut crate::recycle::HtCleanupScratch, u64) -> bool,
) -> [crate::error::Result<bool>; 2] {
    let ra = match ready(a.dcup, a.w, a.h, a.p_shift, sa) {
        Ok(r) => r,
        Err(e) => return [Err(e), Ok(false)],
    };
    let rb = ready(b.dcup, b.w, b.h, b.p_shift, sb);
    match (ra, rb) {
        (Some(ra), Ok(Some(rb))) => {
            let (ca, cb) = scan_two(&ra, sa, &rb, sb);
            [Ok(put(false, &ra, sa, ca)), Ok(put(true, &rb, sb, cb))]
        }
        (ra, rb) => {
            let first = match ra {
                Some(ra) => {
                    let ca = scan_block(&ra, sa);
                    put(false, &ra, sa, ca)
                }
                None => false,
            };
            let second = match rb {
                Ok(Some(rb)) => {
                    let cb = scan_block(&rb, sb);
                    Ok(put(true, &rb, sb, cb))
                }
                Ok(None) => Ok(false),
                Err(e) => Err(e),
            };
            [Ok(first), second]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unstuff_magsgn_by_bytes(dcup: &[u8], pcup: usize, out: &mut Vec<u8>) -> (u64, usize) {
        let mut p = Packer::new(out, pcup + PAD + 16);
        let mut last = 0u32;
        let mut pos = 0;
        let readable = loop {
            if last != 0xFF && pos + 8 <= pcup {
                let word = u64::from_le_bytes(dcup[pos..pos + 8].try_into().unwrap());
                if !has_byte(word, 0xFF) {
                    p.put64(word);
                    last = u32::from(dcup[pos + 7]);
                    pos += 8;
                    continue;
                }
            }
            let bits = if last == 0xFF { 7 } else { 8 };
            if pos == pcup {
                p.put((1 << bits) - 1, bits);
                break p.bits();
            }
            let byte = u32::from(dcup[pos]);
            if byte >> bits != 0 {
                break p.bits();
            }
            p.put(byte, bits);
            last = byte;
            pos += 1;
        };
        (readable, p.end_with_ones())
    }

    #[test]
    fn unstuffing_by_runs_is_unstuffing_by_bytes() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for round in 0..200_000 {
            let len = (next() % if round % 8 == 0 { 400 } else { 60 }) as usize;
            // Streams thick with the bytes the stuffing turns on, most of them legal: no byte over 0x7F after an 0xFF.
            let few = next() % 4;
            let legal = next() % 8 != 0;
            let mut d: Vec<u8> = (0..len)
                .map(|_| {
                    let r = next();
                    if few != 0 && r % (4 << few) == 0 {
                        [0xFF, 0x7F, 0xFE, 0x80][(r >> 32) as usize % 4]
                    } else {
                        (r >> 40) as u8
                    }
                })
                .collect();
            if legal {
                for i in 1..len {
                    if d[i - 1] == 0xFF {
                        d[i] &= 0x7F;
                    }
                }
            }
            let (mut a, mut b) = (vec![0xAA; 7], vec![0x55; 3]);
            let (ra, rb) = (unstuff_magsgn(&d, len, &mut a), unstuff_magsgn_by_bytes(&d, len, &mut b));
            assert_eq!((ra, &a[..ra.1]), (rb, &b[..rb.1]), "{d:02x?}");
        }
    }
}
}
