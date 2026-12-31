// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The match copy of the LZ77 block decoders here, and the match search of
//! their encoders.

/// Copy `len` bytes to `dst[at..]` from `dist` bytes back, where the copy may
/// overlap its own output and so repeat a pattern `dist` bytes long. The
/// caller has checked that `dist` is in `1..=at` and the copy fits.
///
/// It is the body of every match of the three decoders and goes into each of
/// them. Left to the compiler, it became a call of its own in two of them
/// after a change elsewhere in the crate.
#[inline(always)]
pub(crate) fn copy_match(dst: &mut [u8], at: usize, dist: usize, len: usize) {
    if dist >= len {
        let (done, ahead) = dst.split_at_mut(at);
        ahead[..len].copy_from_slice(&done[at - dist..at - dist + len]);
    } else if dist == 1 {
        let b = dst[at - 1];
        dst[at..at + len].fill(b);
    } else {
        // The pattern is periodic in `dist`, so a copy from `dist` bytes
        // before the match start of everything written so far, plus the
        // pattern itself, stays in phase while the copied length is a
        // multiple of `dist`: it goes `dist`, `3 dist`, `7 dist`, ...
        let mut done = 0;
        while done < len {
            let n = (done + dist).min(len - done);
            dst.copy_within(at - dist..at - dist + n, at + done);
            done += n;
        }
    }
}

/// How hard an encoder looks for matches. A hash of `hash_log` bits over
/// four bytes, or five with `hash5`, leads to `depth` earlier positions with
/// that hash (1 keeps no chain). Through data that does not match the search
/// steps `accel` positions at first, one more every 64 misses.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Effort {
    pub hash_log: u32,
    pub depth: u32,
    pub accel: u32,
    pub hash5: bool,
}

/// No position.
const NONE: u32 = u32::MAX;

/// A greedy LZ77 match search over one buffer, finding for each position the
/// longest earlier match the effort allows.
pub(crate) struct Search {
    e: Effort,
    head: Vec<u32>,
    prev: Vec<u32>,
}

impl Default for Search {
    fn default() -> Self {
        Self {
            e: Effort { hash_log: 8, depth: 1, accel: 1, hash5: false },
            head: Vec::new(),
            prev: Vec::new(),
        }
    }
}

impl Search {
    /// Re-initialize this search table for a new buffer of `len` bytes without
    /// reallocating when capacity already suffices.
    pub(crate) fn reset(&mut self, e: Effort, len: usize) {
        let bits = (usize::BITS - len.max(1).leading_zeros()).max(8);
        let e = Effort { hash_log: e.hash_log.min(bits + 1), ..e };
        self.e = e;
        let empty = if e.depth > 1 { NONE } else { 0 };
        let head_len = 1usize << e.hash_log;
        if self.head.len() < head_len {
            self.head.resize(head_len, empty);
        }
        self.head[..head_len].fill(empty);
        if e.depth > 1 {
            if self.prev.len() < len {
                self.prev.resize(len, NONE);
            }
            self.prev[..len].fill(NONE);
        } else {
            self.prev.clear();
        }
    }

    /// The hash at `at`, which needs four bytes after it, or eight with
    /// `hash5`.
    #[inline(always)]
    fn hash(&self, src: &[u8], at: usize) -> usize {
        if self.e.hash5 {
            let v = u64::from_le_bytes(src[at..at + 8].try_into().unwrap()) << 24;
            return (v.wrapping_mul(889_523_592_379) >> (64 - self.e.hash_log)) as usize;
        }
        (read32(src, at).wrapping_mul(0x9E37_79B1) >> (32 - self.e.hash_log)) as usize
    }

    /// Record `at`, which needs eight bytes after it.
    #[inline(always)]
    pub(crate) fn insert(&mut self, src: &[u8], at: usize) {
        let h = self.hash(src, at);
        if !self.prev.is_empty() {
            self.prev[at] = self.head[h];
        }
        self.head[h] = at as u32;
    }

    /// The longest match at `at` within `max_dist` back, of at least `min`
    /// (4 or less) bytes and ending by `end`, as (length, distance); records
    /// `at`. Needs four bytes before `end` at `at`.
    #[inline(always)]
    pub(crate) fn find(&mut self, src: &[u8], at: usize, end: usize, min: usize, max_dist: usize) -> (usize, usize) {
        if self.prev.is_empty() {
            return self.find_one(src, at, end, min, max_dist);
        }
        let h = self.hash(src, at);
        let mut cand = self.head[h];
        self.prev[at] = cand;
        self.head[h] = at as u32;
        let mut best = (0, 0);
        let mut tries = self.e.depth;
        let max_len = end - at;
        let target4 = read32(src, at);
        let min_mask = if min <= 3 { 0xFF_FFFF } else { u32::MAX };
        while cand != NONE && tries > 0 {
            let c = cand as usize;
            if at - c > max_dist {
                break;
            }
            let check_at = best.0.min(max_len - 1);
            if src[c + check_at] == src[at + check_at] && ((read32(src, c) ^ target4) & min_mask) == 0 {
                let len = common(src, c, at, end);
                if len > best.0 {
                    best = (len, at - c);
                    if len == max_len {
                        break;
                    }
                }
            }
            cand = self.prev[c];
            tries -= 1;
        }
        if best.0 >= min { best } else { (0, 0) }
    }

    /// [`Search::find`] with no chain, so of the one earlier position with
    /// the hash, whose first `min` bytes must match. Every position recorded is
    /// before `at`, so the candidate is too, and one test decides.
    #[inline(always)]
    fn find_one(&mut self, src: &[u8], at: usize, end: usize, min: usize, max_dist: usize) -> (usize, usize) {
        let h = self.hash(src, at);
        let c = self.head[h] as usize;
        self.head[h] = at as u32;
        let dist = at.wrapping_sub(c);
        let mask = if min <= 3 { 0xFF_FFFF } else { u32::MAX };
        let differ = read32(src, c.min(at)) ^ read32(src, at);
        if dist.wrapping_sub(1) >= max_dist || differ & mask != 0 {
            return (0, 0);
        }
        if differ == 0 { (4 + common(src, c + 4, at + 4, end), dist) } else { (3, dist) }
    }

    /// Record the positions of a match from `at` to `end` that later data
    /// should find, those before `limit`. With chains that is every one, else
    /// the one two before its end, as the reference LZ4 encoder does, since a
    /// match found there continues this one's data.
    #[inline]
    pub(crate) fn index_match(&mut self, src: &[u8], at: usize, end: usize, limit: usize) {
        if self.prev.is_empty() {
            if end >= 2 && end - 2 > at && end - 2 < limit {
                self.insert(src, end - 2);
            }
            return;
        }
        for k in at + 1..end.min(limit) {
            self.insert(src, k);
        }
    }

    /// The step after `misses` positions without a match.
    #[inline]
    pub(crate) fn step(&self, misses: u32) -> usize {
        self.e.accel.max(1) as usize + (misses >> 6) as usize
    }
}

/// The four bytes at `at`.
#[inline(always)]
fn read32(src: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(src[at..at + 4].try_into().unwrap())
}

/// The bytes `src[a..]` and `src[b..]` share, `a < b`, up to `end`.
#[inline]
pub(crate) fn common(src: &[u8], a: usize, b: usize, end: usize) -> usize {
    let max = end - b;
    let (sa, sb) = (&src[a..a + max], &src[b..b + max]);
    let (ca, ta) = sa.as_chunks::<8>();
    let (cb, tb) = sb.as_chunks::<8>();
    let mut n = 0;
    for (xa, xb) in ca.iter().zip(cb.iter()) {
        let d = u64::from_le_bytes(*xa) ^ u64::from_le_bytes(*xb);
        if d != 0 {
            return n + (d.trailing_zeros() / 8) as usize;
        }
        n += 8;
    }
    for (&xa, &xb) in ta.iter().zip(tb.iter()) {
        if xa != xb {
            break;
        }
        n += 1;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlapping_copies_repeat_their_pattern() {
        for dist in 1..20 {
            for len in 0..70 {
                let mut dst: Vec<u8> = (0..dist as u8).map(|b| b + 1).collect();
                dst.resize(dist + len, 0);
                copy_match(&mut dst, dist, dist, len);
                for (k, &b) in dst.iter().enumerate() {
                    assert_eq!(b, (k % dist) as u8 + 1, "dist {dist} len {len} at {k}");
                }
            }
        }
    }
}
