// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Byte and bit shuffles of fixed-width elements, as the Blosc format applies
//! them before compressing a block.
//!
//! A byte shuffle of `n` elements `t` bytes wide stores `t` planes of `n`
//! bytes, first byte 0 of every element, then byte 1 of every element, and so
//! on. Similar bytes of neighbouring elements then sit together, which is what
//! an LZ compressor finds.
//!
//! A bit shuffle goes on to split each plane into its eight bit rows, so the
//! `n * t` bytes become `8 * t` rows of `n / 8` bytes. Row `8 * j + k` holds
//! bit `k` of byte `j` of every element, eight elements to a byte with the
//! first element in the lowest bit.
//!
//! The functions here take whole elements, and the bit shuffles whole groups
//! of eight; what a format does with the bytes left over is its own rule.
//!
//! The vector kernels move sixteen bytes at a time with lane zips and unzips,
//! and swap bits between registers in three masked steps, which is an 8 x 8
//! bit transpose across eight registers at once. They run on NEON on aarch64
//! and on SSE2 on x86_64, both part of those targets' baselines, for the byte
//! shuffle of 2, 4 and 8-byte elements, the unshuffle of 8-byte ones, and the
//! bit shuffles. The unshuffle of 2 and 4-byte elements is a plain loop the
//! compiler vectorises as well as a kernel would. Other widths, and the
//! elements after the last whole group of sixteen, go through plain Rust,
//! which the tests check every kernel against.

#![allow(unsafe_code)]

/// Store the elements of `src` byte-shuffled in `dst`. Byte `j` of element
/// `i` of `typesize`-byte elements goes to `dst[j * n + i]` for `n` elements.
///
/// # Panics
///
/// When `typesize` is 0, the two slices differ in length, or the length is not
/// a whole number of elements.
pub fn shuffle(typesize: usize, src: &[u8], dst: &mut [u8]) {
    check(typesize, 1, src, dst);
    if src.is_empty() {
        return;
    }
    if typesize == 1 {
        dst.copy_from_slice(src);
        return;
    }
    let done = vector::shuffle(typesize, src, dst);
    shuffle_portable(typesize, src, dst, done);
}

/// Undo [`shuffle`], so element `i` of `dst` takes byte `j` from
/// `src[j * n + i]`.
///
/// # Panics
///
/// As [`shuffle`].
pub fn unshuffle(typesize: usize, src: &[u8], dst: &mut [u8]) {
    check(typesize, 1, src, dst);
    if src.is_empty() {
        return;
    }
    if typesize == 1 {
        dst.copy_from_slice(src);
        return;
    }
    let done = vector::unshuffle(typesize, src, dst);
    unshuffle_portable(typesize, src, dst, done);
}

/// Undo a big-endian byte shuffle of 4- or 8-byte elements into host byte
/// order, where plane 0 holds the most-significant byte of every element.
///
/// # Panics
///
/// When `typesize` is not 4 or 8, the slices differ in length, or the length
/// is not a whole number of elements.
pub fn unshuffle_be_to_host(typesize: usize, src: &[u8], dst: &mut [u8]) {
    assert!(matches!(typesize, 4 | 8), "unshuffle_be_to_host: expected 4 or 8, got {typesize}");
    check(typesize, 1, src, dst);
    if src.is_empty() {
        return;
    }
    if cfg!(target_endian = "big") {
        unshuffle(typesize, src, dst);
        return;
    }
    let n = src.len() / typesize;
    match typesize {
        4 => {
            let (p3, rest) = src.split_at(n);
            let (p2, rest) = rest.split_at(n);
            let (p1, p0) = rest.split_at(n);
            let planes = p0.iter().zip(p1).zip(p2).zip(p3);
            for (e, (((&a, &b), &c), &d)) in dst.as_chunks_mut::<4>().0.iter_mut().zip(planes) {
                e[0] = a;
                e[1] = b;
                e[2] = c;
                e[3] = d;
            }
        }
        _ => {
            let done = vector::unshuffle8_rev(src, dst);
            for (j, plane) in src.chunks_exact(n).enumerate() {
                let host = 7 - j;
                for (e, &b) in dst[done * 8..].as_chunks_mut::<8>().0.iter_mut().zip(&plane[done..]) {
                    e[host] = b;
                }
            }
        }
    }
}

/// Store the elements of `src` bit-shuffled in `dst`, using `tmp` for the
/// byte planes of elements wider than a byte.
///
/// # Panics
///
/// When `typesize` is 0, the two slices differ in length, the length is not a
/// whole number of groups of eight elements, or `tmp` is shorter than `src`
/// for elements wider than a byte.
pub fn bitshuffle(typesize: usize, src: &[u8], dst: &mut [u8], tmp: &mut [u8]) {
    check(typesize, 8, src, dst);
    if typesize > 1 {
        assert!(tmp.len() >= src.len(), "bitshuffle: scratch shorter than input");
    }
    if src.is_empty() {
        return;
    }
    if typesize == 1 {
        bits_of_planes(src, dst, 1);
    } else if typesize <= 16 {
        bitshuffle_fused(typesize, src, dst);
    } else {
        let planes = &mut tmp[..src.len()];
        shuffle(typesize, src, planes);
        bits_of_planes(planes, dst, typesize);
    }
}

/// Store the elements of `src` bit-shuffled in `dst` without a full-block
/// scratch buffer when `typesize <= 16` (falling back to a single allocation
/// only for wider elements).
///
/// # Panics
///
/// When `typesize` is 0, the two slices differ in length, or the length is not
/// a whole number of groups of eight elements.
pub fn bitshuffle_direct(typesize: usize, src: &[u8], dst: &mut [u8]) {
    check(typesize, 8, src, dst);
    if src.is_empty() {
        return;
    }
    if typesize == 1 {
        bits_of_planes(src, dst, 1);
    } else if typesize <= 16 {
        bitshuffle_fused(typesize, src, dst);
    } else {
        let mut tmp = vec![0u8; src.len()];
        shuffle(typesize, src, &mut tmp);
        bits_of_planes(&tmp, dst, typesize);
    }
}

/// Undo [`bitshuffle`], using `tmp` for the byte planes of elements wider than
/// a byte.
///
/// # Panics
///
/// As [`bitshuffle`].
pub fn bitunshuffle(typesize: usize, src: &[u8], dst: &mut [u8], tmp: &mut [u8]) {
    check(typesize, 8, src, dst);
    if typesize > 1 {
        assert!(tmp.len() >= src.len(), "bitunshuffle: scratch shorter than input");
    }
    if src.is_empty() {
        return;
    }
    if typesize == 1 {
        planes_of_bits(src, dst, 1);
    } else if typesize <= 16 {
        bitunshuffle_fused(typesize, src, dst);
    } else {
        let planes = &mut tmp[..src.len()];
        planes_of_bits(src, planes, typesize);
        unshuffle(typesize, planes, dst);
    }
}

/// Undo [`bitshuffle`] without a full-block scratch buffer when
/// `typesize <= 16`.
///
/// # Panics
///
/// When `typesize` is 0, the two slices differ in length, or the length is not
/// a whole number of groups of eight elements.
pub fn bitunshuffle_direct(typesize: usize, src: &[u8], dst: &mut [u8]) {
    check(typesize, 8, src, dst);
    if src.is_empty() {
        return;
    }
    if typesize == 1 {
        planes_of_bits(src, dst, 1);
    } else if typesize <= 16 {
        bitunshuffle_fused(typesize, src, dst);
    } else {
        let mut tmp = vec![0u8; src.len()];
        planes_of_bits(src, &mut tmp, typesize);
        unshuffle(typesize, &tmp, dst);
    }
}

/// Fuse byte-shuffle and bit-transpose in 128-element L1-resident tiles for
/// `2 <= t <= 16`.
fn bitshuffle_fused(t: usize, src: &[u8], dst: &mut [u8]) {
    let n = src.len() / t;
    let row = n / 8;
    let mut tile = [0u8; 128 * 16];
    let tile_bytes = 128 * t;
    let mut elem = 0;
    while elem + 128 <= n {
        let planes = &mut tile[..tile_bytes];
        shuffle(t, &src[elem * t..][..tile_bytes], planes);
        let m = elem / 8;
        for j in 0..t {
            let plane = &planes[j * 128..][..128];
            let out = &mut dst[8 * j * row..][..8 * row];
            if !vector::bits_one_block(plane.try_into().unwrap(), out, row, m) {
                for dm in 0..16 {
                    let x = transpose8(u64::from_le_bytes(plane[8 * dm..][..8].try_into().unwrap()));
                    for (k, b) in x.to_le_bytes().into_iter().enumerate() {
                        out[k * row + m + dm] = b;
                    }
                }
            }
        }
        elem += 128;
    }
    if elem < n {
        let rem = n - elem;
        let rem_bytes = rem * t;
        let planes = &mut tile[..rem_bytes];
        shuffle(t, &src[elem * t..], planes);
        let m0 = elem / 8;
        let rem_rows = rem / 8;
        for j in 0..t {
            let plane = &planes[j * rem..][..rem];
            let out = &mut dst[8 * j * row..][..8 * row];
            for dm in 0..rem_rows {
                let x = transpose8(u64::from_le_bytes(plane[8 * dm..][..8].try_into().unwrap()));
                for (k, b) in x.to_le_bytes().into_iter().enumerate() {
                    out[k * row + m0 + dm] = b;
                }
            }
        }
    }
}

/// Fuse bit-untranspose and byte-unshuffle in 128-element L1-resident tiles
/// for `2 <= t <= 16`.
fn bitunshuffle_fused(t: usize, src: &[u8], dst: &mut [u8]) {
    let n = src.len() / t;
    let row = n / 8;
    let mut tile = [0u8; 128 * 16];
    let tile_bytes = 128 * t;
    let mut elem = 0;
    while elem + 128 <= n {
        let planes = &mut tile[..tile_bytes];
        let m = elem / 8;
        for j in 0..t {
            let rows = &src[8 * j * row..][..8 * row];
            let plane = &mut planes[j * 128..][..128];
            if !vector::plane_one_block(rows, plane.try_into().unwrap(), row, m) {
                for dm in 0..16 {
                    let mut x = [0u8; 8];
                    for (k, b) in x.iter_mut().enumerate() {
                        *b = rows[k * row + m + dm];
                    }
                    plane[8 * dm..][..8].copy_from_slice(&transpose8(u64::from_le_bytes(x)).to_le_bytes());
                }
            }
        }
        unshuffle(t, planes, &mut dst[elem * t..][..tile_bytes]);
        elem += 128;
    }
    if elem < n {
        let rem = n - elem;
        let rem_bytes = rem * t;
        let planes = &mut tile[..rem_bytes];
        let m0 = elem / 8;
        let rem_rows = rem / 8;
        for j in 0..t {
            let rows = &src[8 * j * row..][..8 * row];
            let plane = &mut planes[j * rem..][..rem];
            for dm in 0..rem_rows {
                let mut x = [0u8; 8];
                for (k, b) in x.iter_mut().enumerate() {
                    *b = rows[k * row + m0 + dm];
                }
                plane[8 * dm..][..8].copy_from_slice(&transpose8(u64::from_le_bytes(x)).to_le_bytes());
            }
        }
        unshuffle(t, planes, &mut dst[elem * t..]);
    }
}

/// Check the preconditions every shuffle shares, equal lengths and a whole
/// number of groups of `group` elements.
fn check(typesize: usize, group: usize, src: &[u8], dst: &[u8]) {
    assert!(typesize > 0, "shuffle: element width 0");
    assert_eq!(src.len(), dst.len(), "shuffle: source and destination differ in length");
    assert_eq!(src.len() % (typesize * group), 0, "shuffle: not whole groups of {group} elements of {typesize} bytes");
}

/// Elements `from..` of `src` into their planes in `dst`.
fn shuffle_portable(t: usize, src: &[u8], dst: &mut [u8], from: usize) {
    let n = src.len() / t;
    let src = &src[from * t..];
    match t {
        2 => {
            let (p0, p1) = dst.split_at_mut(n);
            for ((e, a), b) in src.as_chunks::<2>().0.iter().zip(&mut p0[from..]).zip(&mut p1[from..]) {
                (*a, *b) = (e[0], e[1]);
            }
        }
        4 => {
            let (p0, rest) = dst.split_at_mut(n);
            let (p1, rest) = rest.split_at_mut(n);
            let (p2, p3) = rest.split_at_mut(n);
            let planes = p0[from..].iter_mut().zip(&mut p1[from..]).zip(p2[from..].iter_mut().zip(&mut p3[from..]));
            for (e, ((a, b), (c, d))) in src.as_chunks::<4>().0.iter().zip(planes) {
                (*a, *b, *c, *d) = (e[0], e[1], e[2], e[3]);
            }
        }
        _ => {
            for (j, plane) in dst.chunks_exact_mut(n).enumerate() {
                for (b, e) in plane[from..].iter_mut().zip(src.chunks_exact(t)) {
                    *b = e[j];
                }
            }
        }
    }
}

/// Elements `from..` of `dst` from their planes in `src`.
fn unshuffle_portable(t: usize, src: &[u8], dst: &mut [u8], from: usize) {
    let n = src.len() / t;
    let dst = &mut dst[from * t..];
    match t {
        2 => {
            let (p0, p1) = src.split_at(n);
            for ((e, &a), &b) in dst.as_chunks_mut::<2>().0.iter_mut().zip(&p0[from..]).zip(&p1[from..]) {
                e[0] = a;
                e[1] = b;
            }
        }
        4 => {
            let (p0, rest) = src.split_at(n);
            let (p1, rest) = rest.split_at(n);
            let (p2, p3) = rest.split_at(n);
            let planes = p0[from..].iter().zip(&p1[from..]).zip(&p2[from..]).zip(&p3[from..]);
            for (e, (((&a, &b), &c), &d)) in dst.as_chunks_mut::<4>().0.iter_mut().zip(planes) {
                e[0] = a;
                e[1] = b;
                e[2] = c;
                e[3] = d;
            }
        }
        _ => {
            for (j, plane) in src.chunks_exact(n).enumerate() {
                for (e, &b) in dst.chunks_exact_mut(t).zip(&plane[from..]) {
                    e[j] = b;
                }
            }
        }
    }
}

/// Transpose the 8 x 8 bit matrix held in a word, row `r` in byte `r` and
/// column `c` in bit `c`, so bit `8 r + c` moves to bit `8 c + r`. It is its
/// own inverse.
fn transpose8(mut x: u64) -> u64 {
    let t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x ^= t ^ (t << 7);
    let t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x ^= t ^ (t << 14);
    let t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x ^ t ^ (t << 28)
}

/// The bit rows of `t` byte planes, plane `j` of `planes` becoming rows
/// `8 j .. 8 j + 8` of `rows`.
fn bits_of_planes(planes: &[u8], rows: &mut [u8], t: usize) {
    let n = planes.len() / t;
    let row = n / 8;
    for j in 0..t {
        let plane = &planes[j * n..][..n];
        let out = &mut rows[8 * j * row..][..8 * row];
        let done = vector::bits_of_plane(plane, out, row);
        for m in done..row {
            let x = transpose8(u64::from_le_bytes(plane[8 * m..][..8].try_into().unwrap()));
            for (k, b) in x.to_le_bytes().into_iter().enumerate() {
                out[k * row + m] = b;
            }
        }
    }
}

/// The `t` byte planes of bit rows, the inverse of [`bits_of_planes`].
fn planes_of_bits(rows: &[u8], planes: &mut [u8], t: usize) {
    let n = rows.len() / t;
    let row = n / 8;
    for j in 0..t {
        let src = &rows[8 * j * row..][..8 * row];
        let plane = &mut planes[j * n..][..n];
        let done = vector::plane_of_bits(src, plane, row);
        for m in done..row {
            let mut x = [0u8; 8];
            for (k, b) in x.iter_mut().enumerate() {
                *b = src[k * row + m];
            }
            plane[8 * m..][..8].copy_from_slice(&transpose8(u64::from_le_bytes(x)).to_le_bytes());
        }
    }
}

/// Sixteen bytes in a vector register, and the lane moves the kernels are
/// built from.
trait Lanes: Copy {
    fn load(p: &[u8; 16]) -> Self;
    fn store(self, p: &mut [u8; 16]);
    /// Interleave the bytes, then the 16-bit and 32-bit lanes, of two
    /// registers, the low halves into the first and the high into the
    /// second.
    fn zip8(self, b: Self) -> (Self, Self);
    fn zip16(self, b: Self) -> (Self, Self);
    fn zip32(self, b: Self) -> (Self, Self);
    /// The even bytes of two registers, then the odd ones.
    fn unzip8(self, b: Self) -> (Self, Self);
    /// Swap the bit blocks `S` wide, at the positions `MASK` selects in `b`
    /// and `S` above them in `self`, between the two registers in every byte.
    fn swap<const S: i32>(self, b: Self, mask: Self) -> (Self, Self);
    fn splat(v: u8) -> Self;
}

/// The 8 x 8 bit transpose across eight registers, byte lane by byte lane.
/// Afterwards register `c` bit `r` is what register `r` bit `c` was.
#[inline(always)]
fn transpose_bits<V: Lanes>(r: &mut [V; 8]) {
    let (m1, m2, m4) = (V::splat(0x55), V::splat(0x33), V::splat(0x0F));
    for a in [0, 2, 4, 6] {
        (r[a], r[a + 1]) = r[a].swap::<1>(r[a + 1], m1);
    }
    for a in [0, 1, 4, 5] {
        (r[a], r[a + 2]) = r[a].swap::<2>(r[a + 2], m2);
    }
    for a in 0..4 {
        (r[a], r[a + 4]) = r[a].swap::<4>(r[a + 4], m4);
    }
}

/// Interleave eight registers byte by byte, so byte `i` of register `s` goes
/// to byte `8 i + s` of the 128 bytes returned in order.
#[inline(always)]
fn interleave8<V: Lanes>(e: [V; 8]) -> [V; 8] {
    let (p0, p1) = e[0].zip8(e[1]);
    let (q0, q1) = e[2].zip8(e[3]);
    let (s0, s1) = e[4].zip8(e[5]);
    let (u0, u1) = e[6].zip8(e[7]);
    let (v0, v1) = p0.zip16(q0);
    let (v2, v3) = p1.zip16(q1);
    let (w0, w1) = s0.zip16(u0);
    let (w2, w3) = s1.zip16(u1);
    let (o0, o1) = v0.zip32(w0);
    let (o2, o3) = v1.zip32(w1);
    let (o4, o5) = v2.zip32(w2);
    let (o6, o7) = v3.zip32(w3);
    [o0, o1, o2, o3, o4, o5, o6, o7]
}

/// Undo [`interleave8`], so register `s` of the result takes every eighth
/// byte from byte `s` on.
#[inline(always)]
fn deinterleave8<V: Lanes>(x: [V; 8]) -> [V; 8] {
    // Each unzip halves the stride: the even bytes of a pair hold the even
    // byte positions of eight-byte groups, the odd ones the odd positions.
    let (a0, b0) = x[0].unzip8(x[1]);
    let (a1, b1) = x[2].unzip8(x[3]);
    let (a2, b2) = x[4].unzip8(x[5]);
    let (a3, b3) = x[6].unzip8(x[7]);
    // a: bytes 0, 2, 4, 6; b: bytes 1, 3, 5, 7.
    let (c0, d0) = a0.unzip8(a1);
    let (c1, d1) = a2.unzip8(a3);
    let (e0, f0) = b0.unzip8(b1);
    let (e1, f1) = b2.unzip8(b3);
    // c: 0, 4; d: 2, 6; e: 1, 5; f: 3, 7.
    let (s0, s4) = c0.unzip8(c1);
    let (s2, s6) = d0.unzip8(d1);
    let (s1, s5) = e0.unzip8(e1);
    let (s3, s7) = f0.unzip8(f1);
    [s0, s1, s2, s3, s4, s5, s6, s7]
}

/// Sixteen groups of eight elements of a plane into their eight bit rows. The
/// 128 plane bytes at `8 m` become 16 bytes at `m` in each row.
#[inline(always)]
fn bits_block<V: Lanes>(plane: &[u8; 128], rows: &mut [u8], row: usize, m: usize) {
    let x: [V; 8] = std::array::from_fn(|i| V::load(plane[16 * i..][..16].try_into().unwrap()));
    let mut r = deinterleave8(x);
    transpose_bits(&mut r);
    for (k, v) in r.into_iter().enumerate() {
        v.store((&mut rows[k * row + m..][..16]).try_into().unwrap());
    }
}

/// The inverse of [`bits_block`].
#[inline(always)]
fn plane_block<V: Lanes>(rows: &[u8], plane: &mut [u8; 128], row: usize, m: usize) {
    let mut r: [V; 8] = std::array::from_fn(|k| V::load(rows[k * row + m..][..16].try_into().unwrap()));
    transpose_bits(&mut r);
    for (i, v) in interleave8(r).into_iter().enumerate() {
        v.store((&mut plane[16 * i..][..16]).try_into().unwrap());
    }
}

/// The `T`-byte elements of `src`, `T` of 2, 4 or 8, into their planes,
/// sixteen at a time; returns the elements done.
#[inline(always)]
fn shuffle_blocks<V: Lanes, const T: usize>(src: &[u8], dst: &mut [u8]) -> usize {
    let n = src.len() / T;
    let whole = n / 16 * 16;
    let mut planes: [&mut [u8]; 8] = Default::default();
    let mut rest = dst;
    for p in planes.iter_mut().take(T) {
        let (head, tail) = rest.split_at_mut(n);
        *p = &mut head[..whole];
        rest = tail;
    }
    let load = |c: &[u8], k: usize| V::load(c[16 * k..][..16].try_into().unwrap());
    let store = |v: V, p: &mut [u8], i: usize| v.store((&mut p[i..i + 16]).try_into().unwrap());
    #[allow(clippy::chunks_exact_to_as_chunks)]
    for (b, c) in src.chunks_exact(16 * T).take(whole / 16).enumerate() {
        let i = 16 * b;
        match T {
            2 => {
                let (p0, p1) = load(c, 0).unzip8(load(c, 1));
                store(p0, planes[0], i);
                store(p1, planes[1], i);
            }
            4 => {
                let (a0, b0) = load(c, 0).unzip8(load(c, 1));
                let (a1, b1) = load(c, 2).unzip8(load(c, 3));
                let (p0, p2) = a0.unzip8(a1);
                let (p1, p3) = b0.unzip8(b1);
                for (j, v) in [p0, p1, p2, p3].into_iter().enumerate() {
                    store(v, planes[j], i);
                }
            }
            _ => {
                let x = deinterleave8(std::array::from_fn(|k| load(c, k)));
                for (j, v) in x.into_iter().enumerate() {
                    store(v, planes[j], i);
                }
            }
        }
    }
    whole
}

/// The planes of eight-byte elements in `src` into the elements, sixteen at a
/// time; returns the elements done. When `REV` is set, plane `j` supplies byte
/// `7 - j` of each element.
#[inline(always)]
fn unshuffle8_blocks<V: Lanes, const REV: bool>(src: &[u8], dst: &mut [u8]) -> usize {
    let n = src.len() / 8;
    let whole = n / 16 * 16;
    let planes: [&[u8]; 8] = std::array::from_fn(|j| {
        let p = if REV { 7 - j } else { j };
        &src[p * n..p * n + whole]
    });
    for (b, out) in dst.as_chunks_mut::<128>().0.iter_mut().take(whole / 16).enumerate() {
        let i = 16 * b;
        let e = interleave8(std::array::from_fn(|j| V::load(planes[j][i..i + 16].try_into().unwrap())));
        for (k, v) in e.into_iter().enumerate() {
            v.store((&mut out[16 * k..16 * k + 16]).try_into().unwrap());
        }
    }
    whole
}

#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
mod neon {
    use std::arch::aarch64::*;

    // SAFETY (every block in this impl): NEON is part of the aarch64 baseline,
    // and each load and store moves the 16 bytes of the array it is given.
    impl super::Lanes for uint8x16_t {
        #[inline(always)]
        fn load(p: &[u8; 16]) -> Self {
            unsafe { vld1q_u8(p.as_ptr()) }
        }
        #[inline(always)]
        fn store(self, p: &mut [u8; 16]) {
            unsafe { vst1q_u8(p.as_mut_ptr(), self) }
        }
        #[inline(always)]
        fn zip8(self, b: Self) -> (Self, Self) {
            unsafe { (vzip1q_u8(self, b), vzip2q_u8(self, b)) }
        }
        #[inline(always)]
        fn zip16(self, b: Self) -> (Self, Self) {
            unsafe {
                let (a, b) = (vreinterpretq_u16_u8(self), vreinterpretq_u16_u8(b));
                (vreinterpretq_u8_u16(vzip1q_u16(a, b)), vreinterpretq_u8_u16(vzip2q_u16(a, b)))
            }
        }
        #[inline(always)]
        fn zip32(self, b: Self) -> (Self, Self) {
            unsafe {
                let (a, b) = (vreinterpretq_u32_u8(self), vreinterpretq_u32_u8(b));
                (vreinterpretq_u8_u32(vzip1q_u32(a, b)), vreinterpretq_u8_u32(vzip2q_u32(a, b)))
            }
        }
        #[inline(always)]
        fn unzip8(self, b: Self) -> (Self, Self) {
            unsafe { (vuzp1q_u8(self, b), vuzp2q_u8(self, b)) }
        }
        #[inline(always)]
        fn swap<const S: i32>(self, b: Self, mask: Self) -> (Self, Self) {
            unsafe {
                let t = vandq_u8(veorq_u8(vshrq_n_u8::<S>(self), b), mask);
                (veorq_u8(self, vshlq_n_u8::<S>(t)), veorq_u8(b, t))
            }
        }
        #[inline(always)]
        fn splat(v: u8) -> Self {
            unsafe { vdupq_n_u8(v) }
        }
    }

    pub(super) type V = uint8x16_t;
}

#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
mod sse2 {
    use std::arch::x86_64::*;

    // SAFETY (every block in this impl): SSE2 is part of the x86_64 baseline,
    // and each load and store moves the 16 bytes of the array it is given.
    impl super::Lanes for __m128i {
        #[inline(always)]
        fn load(p: &[u8; 16]) -> Self {
            unsafe { _mm_loadu_si128(p.as_ptr().cast()) }
        }
        #[inline(always)]
        fn store(self, p: &mut [u8; 16]) {
            unsafe { _mm_storeu_si128(p.as_mut_ptr().cast(), self) }
        }
        #[inline(always)]
        fn zip8(self, b: Self) -> (Self, Self) {
            unsafe { (_mm_unpacklo_epi8(self, b), _mm_unpackhi_epi8(self, b)) }
        }
        #[inline(always)]
        fn zip16(self, b: Self) -> (Self, Self) {
            unsafe { (_mm_unpacklo_epi16(self, b), _mm_unpackhi_epi16(self, b)) }
        }
        #[inline(always)]
        fn zip32(self, b: Self) -> (Self, Self) {
            unsafe { (_mm_unpacklo_epi32(self, b), _mm_unpackhi_epi32(self, b)) }
        }
        #[inline(always)]
        fn unzip8(self, b: Self) -> (Self, Self) {
            // The low byte of every 16-bit lane, then the high one, each
            // narrowed back to bytes; neither exceeds 255, so the saturating
            // pack keeps it as it is.
            unsafe {
                let low = _mm_set1_epi16(0x00FF);
                let even = _mm_packus_epi16(_mm_and_si128(self, low), _mm_and_si128(b, low));
                let odd = _mm_packus_epi16(_mm_srli_epi16::<8>(self), _mm_srli_epi16::<8>(b));
                (even, odd)
            }
        }
        #[inline(always)]
        fn swap<const S: i32>(self, b: Self, mask: Self) -> (Self, Self) {
            // The shifts work on 16-bit lanes. A bit shifted across a byte
            // boundary lands where the mask, or the masked `t`, has a zero.
            unsafe {
                let t = _mm_and_si128(_mm_xor_si128(_mm_srli_epi16::<S>(self), b), mask);
                (_mm_xor_si128(self, _mm_slli_epi16::<S>(t)), _mm_xor_si128(b, t))
            }
        }
        #[inline(always)]
        fn splat(v: u8) -> Self {
            unsafe { _mm_set1_epi8(v as i8) }
        }
    }

    pub(super) type V = __m128i;
}

/// The vector kernels, each returning how far it got, in elements for the
/// byte shuffles and bytes of a bit row for the bit shuffles. Without a kernel they
/// return 0 and plain Rust does it all.
mod vector {
    #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
    use super::neon::V;
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    use super::sse2::V;

    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar)))]
    pub(super) fn shuffle(t: usize, src: &[u8], dst: &mut [u8]) -> usize {
        match t {
            2 => super::shuffle_blocks::<V, 2>(src, dst),
            4 => super::shuffle_blocks::<V, 4>(src, dst),
            8 => super::shuffle_blocks::<V, 8>(src, dst),
            _ => 0,
        }
    }

    /// Two- and four-byte elements are left to the plain loops, which the
    /// compiler turns into interleaving stores at least as fast.
    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar)))]
    pub(super) fn unshuffle(t: usize, src: &[u8], dst: &mut [u8]) -> usize {
        if t == 8 { super::unshuffle8_blocks::<V, false>(src, dst) } else { 0 }
    }

    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar)))]
    pub(super) fn unshuffle8_rev(src: &[u8], dst: &mut [u8]) -> usize {
        super::unshuffle8_blocks::<V, true>(src, dst)
    }

    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar)))]
    pub(super) fn bits_one_block(plane: &[u8; 128], rows: &mut [u8], row: usize, m: usize) -> bool {
        super::bits_block::<V>(plane, rows, row, m);
        true
    }

    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar)))]
    pub(super) fn plane_one_block(rows: &[u8], plane: &mut [u8; 128], row: usize, m: usize) -> bool {
        super::plane_block::<V>(rows, plane, row, m);
        true
    }

    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar)))]
    pub(super) fn bits_of_plane(plane: &[u8], rows: &mut [u8], row: usize) -> usize {
        let whole = row / 16 * 16;
        for m in (0..whole).step_by(16) {
            super::bits_block::<V>(plane[8 * m..][..128].try_into().unwrap(), rows, row, m);
        }
        whole
    }

    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar)))]
    pub(super) fn plane_of_bits(rows: &[u8], plane: &mut [u8], row: usize) -> usize {
        let whole = row / 16 * 16;
        for m in (0..whole).step_by(16) {
            super::plane_block::<V>(rows, (&mut plane[8 * m..][..128]).try_into().unwrap(), row, m);
        }
        whole
    }

    #[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar))))]
    pub(super) fn shuffle(_: usize, _: &[u8], _: &mut [u8]) -> usize {
        0
    }

    #[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar))))]
    pub(super) fn unshuffle(_: usize, _: &[u8], _: &mut [u8]) -> usize {
        0
    }

    #[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar))))]
    pub(super) fn unshuffle8_rev(_: &[u8], _: &mut [u8]) -> usize {
        0
    }

    #[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar))))]
    pub(super) fn bits_one_block(_: &[u8; 128], _: &mut [u8], _: usize, _: usize) -> bool {
        false
    }

    #[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar))))]
    pub(super) fn plane_one_block(_: &[u8], _: &mut [u8; 128], _: usize, _: usize) -> bool {
        false
    }

    #[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar))))]
    pub(super) fn bits_of_plane(_: &[u8], _: &mut [u8], _: usize) -> usize {
        0
    }

    #[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar))))]
    pub(super) fn plane_of_bits(_: &[u8], _: &mut [u8], _: usize) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reproducible byte stream.
    fn bytes(seed: u64, n: usize) -> Vec<u8> {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 24) as u8
            })
            .collect()
    }

    /// The bit shuffle straight from its definition, in which row `8 j + k`,
    /// byte `m`, bit `b` is bit `k` of byte `j` of element `8 m + b`.
    fn bitshuffle_by_definition(t: usize, src: &[u8]) -> Vec<u8> {
        let n = src.len() / t;
        let row = n / 8;
        let mut out = vec![0u8; src.len()];
        for e in 0..n {
            for j in 0..t {
                for k in 0..8 {
                    let bit = (src[e * t + j] >> k) & 1;
                    out[(8 * j + k) * row + e / 8] |= bit << (e % 8);
                }
            }
        }
        out
    }

    #[test]
    fn byte_shuffles_match_their_definition_and_invert() {
        for t in [1, 2, 3, 4, 5, 8, 16] {
            for n in [0, 1, 15, 16, 17, 31, 32, 33, 100, 1000] {
                let src = bytes((t * 1000 + n) as u64, t * n);
                let mut planes = vec![0u8; src.len()];
                shuffle(t, &src, &mut planes);
                for i in 0..n {
                    for j in 0..t {
                        assert_eq!(planes[j * n + i], src[i * t + j], "t {t} n {n} ({i}, {j})");
                    }
                }
                let mut back = vec![0u8; src.len()];
                unshuffle(t, &planes, &mut back);
                assert_eq!(back, src, "t {t} n {n}");
            }
        }
    }

    #[test]
    fn bit_shuffles_match_their_definition_and_invert() {
        for t in [1, 2, 3, 4, 8, 16] {
            for groups in [0, 1, 2, 15, 16, 17, 33, 300] {
                let n = 8 * groups;
                let src = bytes((t * 7919 + n) as u64, t * n);
                let mut rows = vec![0u8; src.len()];
                let mut tmp = vec![0u8; src.len()];
                bitshuffle(t, &src, &mut rows, &mut tmp);
                assert_eq!(rows, bitshuffle_by_definition(t, &src), "t {t} n {n}");
                let mut back = vec![0u8; src.len()];
                bitunshuffle(t, &rows, &mut back, &mut tmp);
                assert_eq!(back, src, "t {t} n {n}");
            }
        }
    }

    /// The vector kernels against the plain-Rust paths on the same input, so
    /// a kernel and its fallback cannot drift apart.
    #[test]
    fn kernels_match_the_portable_paths() {
        for t in [2, 4, 8] {
            let n = 16 * 37;
            let src = bytes(t as u64, t * n);
            let (mut a, mut b) = (vec![0u8; src.len()], vec![0u8; src.len()]);
            shuffle(t, &src, &mut a);
            shuffle_portable(t, &src, &mut b, 0);
            assert_eq!(a, b, "shuffle t {t}");
            unshuffle(t, &src, &mut a);
            unshuffle_portable(t, &src, &mut b, 0);
            assert_eq!(a, b, "unshuffle t {t}");
        }
        let src = bytes(99, 8 * 16 * 21);
        let row = src.len() / 8;
        let (mut a, mut b) = (vec![0u8; src.len()], vec![0u8; src.len()]);
        bits_of_planes(&src, &mut a, 1);
        for m in 0..row {
            let x = transpose8(u64::from_le_bytes(src[8 * m..][..8].try_into().unwrap()));
            for (k, v) in x.to_le_bytes().into_iter().enumerate() {
                b[k * row + m] = v;
            }
        }
        assert_eq!(a, b, "bit rows");
        let mut back = vec![0u8; src.len()];
        planes_of_bits(&a, &mut back, 1);
        assert_eq!(back, src, "planes of bit rows");
    }

    #[test]
    #[should_panic(expected = "whole groups")]
    fn a_partial_group_is_refused() {
        bitshuffle(2, &[0; 18], &mut [0; 18], &mut [0; 18]);
    }
}
