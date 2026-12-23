// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The inverse photo core transform and the overlap filters (9.9).
//!
//! Everything here is exact integer lifting, where each step reads a handful of
//! values, updates them in place, and is individually invertible, so the whole
//! transform is reversible without rounding loss. That is what makes JPEG XR's
//! lossless mode work, and it means these routines must match the reference
//! bit-for-bit. An "equivalent" reformulation that reassociates a shift is
//! not equivalent.
//!
//! Positions are passed as index arrays into a caller-owned buffer rather than
//! as separate references, because the overlap filters straddle block and
//! macroblock boundaries by design, so their sixteen inputs scatter across the
//! sample plane rather than sitting contiguous.
//!
//! The arithmetic wraps, through [`Wrapping`]. A conforming stream keeps
//! every value far inside the 32-bit range, but a crafted one can carry
//! coefficients whose lifting steps leave it. The specification gives no
//! result for that case, so the decoder produces wrapped, deterministic
//! samples rather than panicking, and does so the same way in every build.

// Each lifting step is written once, as a function of the values it reads
// (`*_v`), and applied two ways: to positions of one buffer (the indexed
// form, for the edge filters and single blocks) and to `L` windows or blocks
// side by side ([`Lanes`]), value `n` of lane `l` at `x[n][l]`. The lanes are
// independent, so the second form computes exactly what the first computes on
// each of them, and its loop over lanes is one the compiler turns into vector
// instructions.

x86_v3_items! {
use std::num::Wrapping;

/// Shorthand for the wrapping arithmetic every lifting step uses.
use Wrapping as W;

/// `L` windows or blocks of sixteen values each, transformed side by side;
/// value `n` of lane `l` is `x[n][l]`.
pub type Lanes<const L: usize> = [[i32; L]; 16];

/// Apply a four-value step at `[ia, ib, ic, id]` of every lane.
#[inline(always)]
#[allow(clippy::needless_range_loop, reason = "one lane index reads four rows of `x`")]
fn lanes4<const L: usize>(
    x: &mut Lanes<L>,
    [ia, ib, ic, id]: [usize; 4],
    f: impl Fn(i32, i32, i32, i32) -> (i32, i32, i32, i32),
) {
    for l in 0..L {
        let (a, b, c, d) = f(x[ia][l], x[ib][l], x[ic][l], x[id][l]);
        (x[ia][l], x[ib][l], x[ic][l], x[id][l]) = (a, b, c, d);
    }
}

/// Apply a two-value step at `[ia, ib]` of every lane.
#[inline(always)]
#[allow(clippy::needless_range_loop, reason = "one lane index reads two rows of `x`")]
fn lanes2<const L: usize>(x: &mut Lanes<L>, [ia, ib]: [usize; 2], f: impl Fn(i32, i32) -> (i32, i32)) {
    for l in 0..L {
        let (a, b) = f(x[ia][l], x[ib][l]);
        (x[ia][l], x[ib][l]) = (a, b);
    }
}

/// Apply a four-value step at positions `[ia, ib, ic, id]` of `v`.
#[inline(always)]
fn at4(v: &mut [i32], [ia, ib, ic, id]: [usize; 4], f: impl Fn(i32, i32, i32, i32) -> (i32, i32, i32, i32)) {
    (v[ia], v[ib], v[ic], v[id]) = f(v[ia], v[ib], v[ic], v[id]);
}

/// Apply a two-value step at positions `[ia, ib]` of `v`.
#[inline(always)]
fn at2(v: &mut [i32], [ia, ib]: [usize; 2], f: impl Fn(i32, i32) -> (i32, i32)) {
    (v[ia], v[ib]) = f(v[ia], v[ib]);
}

/// The 2x2 lifting butterfly `2x2T_h()`, shared by the inverse transform and
/// the overlap filters.
///
/// `round` is the rounding term; only the first stage of [`ipct_4x4`] uses 1.
#[inline(always)]
fn t2x2h_v(a: i32, b: i32, c: i32, d: i32, round: i32) -> (i32, i32, i32, i32) {
    let (mut a, mut b, c, d) = (W(a), W(b), W(c), W(d));
    a += d;
    b -= c;
    let t1 = (a - b + W(round)) >> 1;
    let (nc, nd) = (t1 - d, t1 - c);
    a -= nd;
    b += nc;
    (a.0, b.0, nc.0, nd.0)
}

#[inline]
fn t2x2h(v: &mut [i32], idx: [usize; 4], round: i32) {
    at4(v, idx, |a, b, c, d| t2x2h_v(a, b, c, d, round));
}

/// The post-filtering variant of the 2x2 butterfly, `2x2T_h_POST()`.
#[inline(always)]
fn t2x2h_post_v(a: i32, b: i32, c: i32, d: i32) -> (i32, i32, i32, i32) {
    let (mut a, mut b, c, mut d) = (W(a), W(b), W(c), W(d));
    b -= c;
    a += (d * W(3) + W(4)) >> 3;
    d -= b >> 1;
    let t1 = ((a - b) >> 1) - c;
    let (nc, nd) = (d, t1);
    a -= nd;
    b += nc;
    (a.0, b.0, nc.0, nd.0)
}

/// The inverse of the odd-frequency rotation, `InvT_odd()`.
#[inline(always)]
fn inv_t_odd_v(a: i32, b: i32, c: i32, d: i32) -> (i32, i32, i32, i32) {
    let (mut a, mut b, mut c, mut d) = (W(a), W(b), W(c), W(d));
    b += d;
    a -= c;
    d -= b >> 1;
    c += (a + W(1)) >> 1;

    a -= (b * W(3) + W(4)) >> 3;
    b += (a * W(3) + W(4)) >> 3;
    c -= (d * W(3) + W(4)) >> 3;
    d += (c * W(3) + W(4)) >> 3;

    c -= (b + W(1)) >> 1;
    d = ((a + W(1)) >> 1) - d;
    b += c;
    a -= d;
    (a.0, b.0, c.0, d.0)
}

/// The inverse of the odd-odd rotation, `InvT_odd_odd()`.
///
/// Note the final sign flips on `b` and `c`, which the `_POST` variant does not
/// have.
#[inline(always)]
fn inv_t_odd_odd_v(a: i32, b: i32, c: i32, d: i32) -> (i32, i32, i32, i32) {
    let (mut a, mut b, mut c, mut d) = (W(a), W(b), W(c), W(d));
    d += a;
    c -= b;
    let t1 = d >> 1;
    let t2 = c >> 1;
    a -= t1;
    b += t2;

    a -= (b * W(3) + W(3)) >> 3;
    b += (a * W(3) + W(3)) >> 2;
    a -= (b * W(3) + W(4)) >> 3;

    b -= t2;
    a += t1;
    c += b;
    d -= a;
    (a.0, (-b).0, (-c).0, d.0)
}

/// The post-filtering variant, `InvT_odd_odd_POST()`.
///
/// Beyond dropping the sign flips, its three lifting constants round
/// differently (`+6`, `+2`, `+4` against `+3`, `+3`, `+4`).
#[inline(always)]
fn inv_t_odd_odd_post_v(a: i32, b: i32, c: i32, d: i32) -> (i32, i32, i32, i32) {
    let (mut a, mut b, mut c, mut d) = (W(a), W(b), W(c), W(d));
    d += a;
    c -= b;
    let t1 = d >> 1;
    let t2 = c >> 1;
    a -= t1;
    b += t2;

    a -= (b * W(3) + W(6)) >> 3;
    b += (a * W(3) + W(2)) >> 2;
    a -= (b * W(3) + W(4)) >> 3;

    b -= t2;
    a += t1;
    c += b;
    d -= a;
    (a.0, b.0, c.0, d.0)
}

/// `InvRotate()`.
#[inline(always)]
fn inv_rotate_v(a: i32, b: i32) -> (i32, i32) {
    let (a, b) = inv_rotate_w(W(a), W(b));
    (a.0, b.0)
}

#[inline(always)]
fn inv_rotate_w(mut a: W<i32>, mut b: W<i32>) -> (W<i32>, W<i32>) {
    a -= (b + W(1)) >> 1;
    b += (a + W(1)) >> 1;
    (a, b)
}

/// The overlap filters' scaling step, `InvScale()`.
///
/// The three successive shifts of `a` approximate an irrational scale factor;
/// they are not a single shift in disguise.
#[inline(always)]
fn inv_scale_v(a: i32, b: i32) -> (i32, i32) {
    let (a, b) = inv_scale_w(W(a), W(b));
    (a.0, b.0)
}

#[inline(always)]
fn inv_scale_w(mut a: W<i32>, mut b: W<i32>) -> (W<i32>, W<i32>) {
    a += b;
    b = (a >> 1) - b;
    a += (b * W(3)) >> 3;
    b -= a >> 10;
    b += a >> 7;
    b += (a * W(3)) >> 4;
    (a, b)
}

/// The two-point lifting transform subsampled chroma uses, `2ptT()`.
#[inline]
pub fn t2pt(v: &mut [i32], [ia, ib]: [usize; 2]) {
    let (mut a, mut b) = (W(v[ia]), W(v[ib]));
    a -= (b + W(1)) >> 1;
    b += a;
    (v[ia], v[ib]) = (a.0, b.0);
}

/// The two-point inverse permutation `InvPermute2pt()`, which is a plain swap.
#[inline]
pub fn inv_permute_2pt(v: &mut [i32], a: usize, b: usize) {
    v.swap(a, b);
}

/// The inverse permutation applied before the 4x4 inverse transform, from
/// Table 152.
///
/// Entry `n` is where input `n` lands.
pub const INV_PERMUTE: [usize; 16] = [0, 8, 4, 13, 2, 15, 3, 14, 1, 12, 5, 9, 7, 11, 6, 10];

/// Scatter a block's sixteen coefficients into transform order, `InvPermute()`.
#[inline]
fn inv_permute(v: &mut [i32]) {
    let mut t = [0i32; 16];
    for (idx, &dst) in INV_PERMUTE.iter().enumerate() {
        t[dst] = v[idx];
    }
    v[..16].copy_from_slice(&t);
}

/// The inverse 4x4 photo core transform `ICT4x4()` (9.9.4), in place over the
/// first sixteen entries of `v`.
#[inline]
pub fn ipct_4x4(v: &mut [i32]) {
    inv_permute(v);

    at4(v, [0, 1, 4, 5], |a, b, c, d| t2x2h_v(a, b, c, d, 1));
    at4(v, [2, 3, 6, 7], inv_t_odd_v);
    at4(v, [8, 12, 9, 13], inv_t_odd_v);
    at4(v, [10, 11, 14, 15], inv_t_odd_odd_v);

    at4(v, [0, 3, 12, 15], |a, b, c, d| t2x2h_v(a, b, c, d, 0));
    at4(v, [5, 6, 9, 10], |a, b, c, d| t2x2h_v(a, b, c, d, 0));
    at4(v, [1, 2, 13, 14], |a, b, c, d| t2x2h_v(a, b, c, d, 0));
    at4(v, [4, 7, 8, 11], |a, b, c, d| t2x2h_v(a, b, c, d, 0));
}

/// [`ipct_4x4`] of `L` blocks side by side, whose coefficients are already in
/// transform order. Coefficient `n` of a block, in stored order, is at
/// `x[INV_PERMUTE[n]]`.
#[inline(always)]
pub fn ipct_4x4_lanes<const L: usize>(x: &mut Lanes<L>) {
    lanes4(x, [0, 1, 4, 5], |a, b, c, d| t2x2h_v(a, b, c, d, 1));
    lanes4(x, [2, 3, 6, 7], inv_t_odd_v);
    lanes4(x, [8, 12, 9, 13], inv_t_odd_v);
    lanes4(x, [10, 11, 14, 15], inv_t_odd_odd_v);

    lanes4(x, [0, 3, 12, 15], |a, b, c, d| t2x2h_v(a, b, c, d, 0));
    lanes4(x, [5, 6, 9, 10], |a, b, c, d| t2x2h_v(a, b, c, d, 0));
    lanes4(x, [1, 2, 13, 14], |a, b, c, d| t2x2h_v(a, b, c, d, 0));
    lanes4(x, [4, 7, 8, 11], |a, b, c, d| t2x2h_v(a, b, c, d, 0));
}

/// The inverse 2x2 transform `T2x2h()` (9.9.5), used for subsampled chroma's
/// first level.
#[inline]
pub fn ipct_2x2(v: &mut [i32]) {
    t2x2h(v, [0, 1, 2, 3], 0);
}

/// The interior overlap filter `OverlapFilter4x4()` (9.9.7), applied across a
/// 4x4 window of samples straddling a block boundary.
///
/// `idx` lists the sixteen sample positions in raster order within the window.
#[inline]
pub fn overlap_filter_4x4(v: &mut [i32], idx: [usize; 16]) {
    let [a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p] = idx;

    at4(v, [a, d, m, p], |a, b, c, d| t2x2h_v(a, b, c, d, 0));
    at4(v, [b, c, n, o], |a, b, c, d| t2x2h_v(a, b, c, d, 0));
    at4(v, [e, h, i, l], |a, b, c, d| t2x2h_v(a, b, c, d, 0));
    at4(v, [f, g, j, k], |a, b, c, d| t2x2h_v(a, b, c, d, 0));

    at2(v, [n, m], inv_rotate_v);
    at2(v, [j, i], inv_rotate_v);
    at2(v, [h, d], inv_rotate_v);
    at2(v, [g, c], inv_rotate_v);
    at4(v, [k, l, o, p], inv_t_odd_odd_post_v);

    at2(v, [a, p], inv_scale_v);
    at2(v, [b, o], inv_scale_v);
    at2(v, [e, l], inv_scale_v);
    at2(v, [f, k], inv_scale_v);

    at4(v, [a, d, m, p], t2x2h_post_v);
    at4(v, [b, c, n, o], t2x2h_post_v);
    at4(v, [e, h, i, l], t2x2h_post_v);
    at4(v, [f, g, j, k], t2x2h_post_v);
}

/// [`overlap_filter_4x4`] of `L` windows side by side, each window's sixteen
/// samples in raster order.
#[inline(always)]
pub fn overlap_filter_4x4_lanes<const L: usize>(x: &mut Lanes<L>) {
    // The positions of [`overlap_filter_4x4`]'s `a` to `p`, which here are
    // the window's raster order itself.
    lanes4(x, [0, 3, 12, 15], |a, b, c, d| t2x2h_v(a, b, c, d, 0));
    lanes4(x, [1, 2, 13, 14], |a, b, c, d| t2x2h_v(a, b, c, d, 0));
    lanes4(x, [4, 7, 8, 11], |a, b, c, d| t2x2h_v(a, b, c, d, 0));
    lanes4(x, [5, 6, 9, 10], |a, b, c, d| t2x2h_v(a, b, c, d, 0));

    lanes2(x, [13, 12], inv_rotate_v);
    lanes2(x, [9, 8], inv_rotate_v);
    lanes2(x, [7, 3], inv_rotate_v);
    lanes2(x, [6, 2], inv_rotate_v);
    lanes4(x, [10, 11, 14, 15], inv_t_odd_odd_post_v);

    lanes2(x, [0, 15], inv_scale_v);
    lanes2(x, [1, 14], inv_scale_v);
    lanes2(x, [4, 11], inv_scale_v);
    lanes2(x, [5, 10], inv_scale_v);

    lanes4(x, [0, 3, 12, 15], t2x2h_post_v);
    lanes4(x, [1, 2, 13, 14], t2x2h_post_v);
    lanes4(x, [4, 7, 8, 11], t2x2h_post_v);
    lanes4(x, [5, 6, 9, 10], t2x2h_post_v);
}

/// The edge overlap filter `OverlapFilter4()` (9.9.7), applied across four
/// samples along an image boundary where the 4x4 window would fall outside.
#[inline]
pub fn overlap_filter_4(v: &mut [i32], [ia, ib, ic, id]: [usize; 4]) {
    let (mut a, mut b, mut c, mut d) = (W(v[ia]), W(v[ib]), W(v[ic]), W(v[id]));
    a += d;
    b += c;
    d -= (a + W(1)) >> 1;
    c -= (b + W(1)) >> 1;

    (a, d) = inv_scale_w(a, d);
    (b, c) = inv_scale_w(b, c);

    a += (d * W(3) + W(4)) >> 3;
    b += (c * W(3) + W(4)) >> 3;
    d -= a >> 1;
    c -= b >> 1;
    a += d;
    b += c;
    d = -d;
    c = -c;

    (c, d) = inv_rotate_w(c, d);

    d += (a + W(1)) >> 1;
    c += (b + W(1)) >> 1;
    a -= d;
    b -= c;
    (v[ia], v[ib], v[ic], v[id]) = (a.0, b.0, c.0, d.0);
}

/// The corner overlap filter, `OverlapFilter2x2()` (9.9.7).
#[inline]
pub fn overlap_filter_2x2(v: &mut [i32], [ia, ib, ic, id]: [usize; 4]) {
    let (mut a, mut b, mut c, mut d) = (W(v[ia]), W(v[ib]), W(v[ic]), W(v[id]));
    a += d;
    b += c;
    d -= (a + W(1)) >> 1;
    c -= (b + W(1)) >> 1;

    b += (a + W(2)) >> 2;
    a += (b + W(1)) >> 1;
    // Three descending shifts, not one: together they approximate the scale
    // factor the 2-point filter needs.
    a += b >> 5;
    a += b >> 9;
    a += b >> 13;
    b += (a + W(2)) >> 2;

    d += (a + W(1)) >> 1;
    c += (b + W(1)) >> 1;
    a -= d;
    b -= c;
    (v[ia], v[ib], v[ic], v[id]) = (a.0, b.0, c.0, d.0);
}

/// The two-sample edge filter, `OverlapFilter2()` (9.9.7).
#[inline]
pub fn overlap_filter_2(v: &mut [i32], [ia, ib]: [usize; 2]) {
    let (mut a, mut b) = (W(v[ia]), W(v[ib]));
    b += (a + W(2)) >> 2;
    a += (b + W(1)) >> 1;
    a += b >> 5;
    a += b >> 9;
    a += b >> 13;
    b += (a + W(2)) >> 2;
    (v[ia], v[ib]) = (a.0, b.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The forward primitives, transcribed only so the tests can prove the
    /// inverse ones are exactly invertible.
    ///
    /// Nothing outside this module uses them. The decoder never runs the
    /// forward transform.
    mod forward {
        use super::t2x2h;

        /// `2x2T_h_Enc()`.
        fn t2x2h_enc(v: &mut [i32], [ia, ib, ic, id]: [usize; 4]) {
            let (mut a, mut b, c, d) = (v[ia], v[ib], v[ic], v[id]);
            a += d;
            b -= c;
            let (nc, nd) = (((a - b) >> 1) - d, c + (b >> 1));
            b += nc;
            a -= (nd * 3 + 4) >> 3;
            (v[ia], v[ib], v[ic], v[id]) = (a, b, nc, nd);
        }

        /// `T_odd()`.
        fn t_odd(v: &mut [i32], [ia, ib, ic, id]: [usize; 4]) {
            let (mut a, mut b, mut c, mut d) = (v[ia], v[ib], v[ic], v[id]);
            b -= c;
            a += d;
            c += (b + 1) >> 1;
            d = ((a + 1) >> 1) - d;

            b -= (a * 3 + 4) >> 3;
            a += (b * 3 + 4) >> 3;
            d -= (c * 3 + 4) >> 3;
            c += (d * 3 + 4) >> 3;

            d += b >> 1;
            c -= (a + 1) >> 1;
            b -= d;
            a += c;
            (v[ia], v[ib], v[ic], v[id]) = (a, b, c, d);
        }

        /// `T_odd_odd()`.
        fn t_odd_odd(v: &mut [i32], [ia, ib, ic, id]: [usize; 4]) {
            let (mut a, mut b, mut c, mut d) = (v[ia], -v[ib], -v[ic], v[id]);
            d += a;
            c -= b;
            let t1 = d >> 1;
            let t2 = c >> 1;
            a -= t1;
            b += t2;

            a += (b * 3 + 4) >> 3;
            b -= (a * 3 + 3) >> 2;
            a += (b * 3 + 3) >> 3;

            b -= t2;
            a += t1;
            c += b;
            d -= a;
            (v[ia], v[ib], v[ic], v[id]) = (a, b, c, d);
        }

        /// The inverse of `InvPermute()`, spelled `FwdPermute()`.
        fn fwd_permute(v: &mut [i32]) {
            let mut t = [0i32; 16];
            for (idx, &src) in super::INV_PERMUTE.iter().enumerate() {
                t[idx] = v[src];
            }
            v[..16].copy_from_slice(&t);
        }

        /// `4x4PCT()`. Note it uses the plain `2x2T_h`, not the `_Enc`
        /// variant, since `2x2T_h` is an involution for either rounding term,
        /// so the forward and inverse transforms share it.
        pub fn pct_4x4(v: &mut [i32]) {
            t2x2h(v, [0, 3, 12, 15], 0);
            t2x2h(v, [5, 6, 9, 10], 0);
            t2x2h(v, [1, 2, 13, 14], 0);
            t2x2h(v, [4, 7, 8, 11], 0);

            t2x2h(v, [0, 1, 4, 5], 1);
            t_odd(v, [2, 3, 6, 7]);
            t_odd(v, [8, 12, 9, 13]);
            t_odd_odd(v, [10, 11, 14, 15]);

            fwd_permute(v);
        }

        /// The inverse of `InvScale()`, spelled `fwdScale()`, with the steps
        /// reversed.
        fn fwd_scale(v: &mut [i32], [ia, ib]: [usize; 2]) {
            let (mut a, mut b) = (v[ia], v[ib]);
            b -= (a * 3) >> 4;
            b -= a >> 7;
            b += a >> 10;
            a -= (b * 3) >> 3;
            b = (a >> 1) - b;
            a -= b;
            (v[ia], v[ib]) = (a, b);
        }

        /// The inverse of `InvRotate()`, spelled `fwdRotate()`.
        fn fwd_rotate(v: &mut [i32], [ia, ib]: [usize; 2]) {
            let (mut a, mut b) = (v[ia], v[ib]);
            b -= (a + 1) >> 1;
            a += (b + 1) >> 1;
            (v[ia], v[ib]) = (a, b);
        }

        /// The inverse of `InvT_odd_odd_POST()`, spelled `fwdT_Odd_Odd_PRE()`.
        fn fwd_t_odd_odd_pre(v: &mut [i32], [ia, ib, ic, id]: [usize; 4]) {
            let (mut a, mut b, mut c, mut d) = (v[ia], v[ib], v[ic], v[id]);
            d += a;
            c -= b;
            let t1 = d >> 1;
            let t2 = c >> 1;
            a -= t1;
            b += t2;

            a += (b * 3 + 4) >> 3;
            b -= (a * 3 + 2) >> 2;
            a += (b * 3 + 6) >> 3;

            b -= t2;
            a += t1;
            c += b;
            d -= a;
            (v[ia], v[ib], v[ic], v[id]) = (a, b, c, d);
        }

        /// `4x4PreFilter()`.
        pub fn pre_filter_4x4(v: &mut [i32], idx: [usize; 16]) {
            let [a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p] = idx;
            t2x2h_enc(v, [a, d, m, p]);
            t2x2h_enc(v, [b, c, n, o]);
            t2x2h_enc(v, [e, h, i, l]);
            t2x2h_enc(v, [f, g, j, k]);

            fwd_scale(v, [a, p]);
            fwd_scale(v, [b, o]);
            fwd_scale(v, [e, l]);
            fwd_scale(v, [f, k]);

            fwd_rotate(v, [n, m]);
            fwd_rotate(v, [j, i]);
            fwd_rotate(v, [h, d]);
            fwd_rotate(v, [g, c]);
            fwd_t_odd_odd_pre(v, [k, l, o, p]);

            t2x2h(v, [a, d, m, p], 0);
            t2x2h(v, [b, c, n, o], 0);
            t2x2h(v, [e, h, i, l], 0);
            t2x2h(v, [f, g, j, k], 0);
        }

        /// `4PreFilter()`.
        pub fn pre_filter_4(v: &mut [i32], [a, b, c, d]: [usize; 4]) {
            v[a] += v[d];
            v[b] += v[c];
            v[d] -= (v[a] + 1) >> 1;
            v[c] -= (v[b] + 1) >> 1;
            fwd_rotate(v, [c, d]);
            v[d] = -v[d];
            v[c] = -v[c];
            v[a] -= v[d];
            v[b] -= v[c];
            v[d] += v[a] >> 1;
            v[c] += v[b] >> 1;
            v[a] -= (v[d] * 3 + 4) >> 3;
            v[b] -= (v[c] * 3 + 4) >> 3;
            fwd_scale(v, [a, d]);
            fwd_scale(v, [b, c]);
            v[d] += (v[a] + 1) >> 1;
            v[c] += (v[b] + 1) >> 1;
            v[a] -= v[d];
            v[b] -= v[c];
        }

        /// `2x2PreFilter()`.
        pub fn pre_filter_2x2(v: &mut [i32], [a, b, c, d]: [usize; 4]) {
            v[a] += v[d];
            v[b] += v[c];
            v[d] -= (v[a] + 1) >> 1;
            v[c] -= (v[b] + 1) >> 1;
            v[b] -= (v[a] + 2) >> 2;
            v[a] -= v[b] >> 5;
            v[a] -= v[b] >> 9;
            v[a] -= v[b] >> 13;
            v[a] -= (v[b] + 1) >> 1;
            v[b] -= (v[a] + 2) >> 2;
            v[d] += (v[a] + 1) >> 1;
            v[c] += (v[b] + 1) >> 1;
            v[a] -= v[d];
            v[b] -= v[c];
        }

        /// `2PreFilter()`.
        pub fn pre_filter_2(v: &mut [i32], [a, b]: [usize; 2]) {
            v[b] -= (v[a] + 2) >> 2;
            v[a] -= v[b] >> 13;
            v[a] -= v[b] >> 9;
            v[a] -= v[b] >> 5;
            v[a] -= (v[b] + 1) >> 1;
            v[b] -= (v[a] + 2) >> 2;
        }
    }

    /// A tiny deterministic generator; the tests only need spread, not
    /// statistical quality.
    fn lcg(seed: &mut u32) -> i32 {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        // Keep magnitudes small enough that no lifting step can overflow.
        ((*seed >> 16) as i32 & 0x7ff) - 0x400
    }

    #[test]
    fn ipct_4x4_inverts_the_forward_transform() {
        // The whole point of a lifting formulation is exact invertibility, so
        // this is the strongest available check on all six primitives at once:
        // a single mistyped rounding constant breaks the round trip.
        let mut seed = 12345u32;
        for _ in 0..2000 {
            let original: Vec<i32> = (0..16).map(|_| lcg(&mut seed)).collect();
            let mut v = original.clone();
            forward::pct_4x4(&mut v);
            assert_ne!(v, original, "forward transform is not the identity");
            ipct_4x4(&mut v);
            assert_eq!(v, original, "round trip failed");
        }
    }

    #[test]
    fn ipct_dc_gain_is_exactly_a_quarter() {
        // A block carrying only DC reconstructs flat, and the transform's DC
        // gain is 1/4 for the 4x4 and 1/2 for the 2x2. Testing the exact value
        // rather than just flatness pins the gain, which the round-trip test
        // cannot see: an error present in both directions cancels there.
        //
        // Only multiples of the gain denominator land exactly. The lifting
        // steps floor, so an odd DC legitimately spreads by one.
        for dc in [-2048, -16, 0, 4, 64, 2044] {
            let mut v = [0i32; 16];
            v[0] = dc;
            ipct_4x4(&mut v);
            assert_eq!(v, [dc / 4; 16], "4x4 DC {dc}");
        }
        for dc in [-2048, -2, 0, 6, 2046] {
            let mut v = [dc, 0, 0, 0];
            ipct_2x2(&mut v);
            assert_eq!(v, [dc / 2; 4], "2x2 DC {dc}");
        }
    }

    #[test]
    fn overlap_filters_invert_the_prefilters() {
        // The encoder's prefilter and the decoder's overlap filter are an exact
        // lifting pair. That is what lets lossless mode survive overlap
        // processing at all. So the round trip must be the identity for every
        // window size, and any mistyped rounding constant breaks it.
        //
        // (The post-filter alone is *not* gain-1: it scales a flat signal by
        // about 1.46. Only the pair is neutral, which is why "flat stays flat"
        // is the wrong invariant to check here.)
        let mut seed = 987_654_321u32;
        for _ in 0..2000 {
            let original: Vec<i32> = (0..16).map(|_| lcg(&mut seed)).collect();

            let mut v = original.clone();
            forward::pre_filter_4x4(&mut v, std::array::from_fn(|i| i));
            overlap_filter_4x4(&mut v, std::array::from_fn(|i| i));
            assert_eq!(v, original, "4x4 overlap round trip");

            let mut v = original[..4].to_vec();
            forward::pre_filter_4(&mut v, [0, 1, 2, 3]);
            overlap_filter_4(&mut v, [0, 1, 2, 3]);
            assert_eq!(v, original[..4], "4 overlap round trip");

            let mut v = original[..4].to_vec();
            forward::pre_filter_2x2(&mut v, [0, 1, 2, 3]);
            overlap_filter_2x2(&mut v, [0, 1, 2, 3]);
            assert_eq!(v, original[..4], "2x2 overlap round trip");

            let mut v = original[..2].to_vec();
            forward::pre_filter_2(&mut v, [0, 1]);
            overlap_filter_2(&mut v, [0, 1]);
            assert_eq!(v, original[..2], "2 overlap round trip");
        }
    }

    #[test]
    fn t2pt_and_inv_permute_2pt() {
        let mut v = [7i32, -3];
        t2pt(&mut v, [0, 1]);
        // a -= (b + 1) >> 1  ->  7 - (-1) = 8 ; b += a  ->  -3 + 8 = 5
        assert_eq!(v, [8, 5]);
        inv_permute_2pt(&mut v, 0, 1);
        assert_eq!(v, [5, 8]);
    }
}
}
