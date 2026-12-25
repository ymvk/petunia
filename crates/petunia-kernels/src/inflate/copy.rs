// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Match copies in whole vectors, by CPU.
//!
//! The first 32 bytes of a match go without a branch on its length, and the
//! rest [`AT_ONCE`] times 32 bytes a turn, so that the end of the loop is one
//! guess for most lengths. A match under 16 back repeats its distance: one
//! shuffle lays the period out over 32 bytes, and the copy stores them at every
//! multiple of the period.

/// Copies of 32 bytes a turn past a match's first 32.
const AT_ONCE: usize = 4;
/// Bytes that a match's copy may write past its end.
pub(super) const PAST: usize = 32 * AT_ONCE + 32;

/// What the loops do in a way of each CPU's own.
pub(super) trait Cpu {
    /// The low bits of `v`, as many as the low byte of `n` says, under 64.
    fn low(v: u64, n: u32) -> u64;

    /// An index width, hidden from the compiler where knowing it makes a
    /// lookup's index two instructions instead of one.
    #[inline(always)]
    fn width(n: u32) -> u32 {
        n
    }

    /// Take a literal of the fixed code from `buf`, 8 bits, or 9 if `nines`
    /// has the bit that its low six bits number, and count them off `left`.
    #[inline(always)]
    fn take_fixed(buf: &mut u64, left: &mut u32, nines: u64) {
        let nine = nines >> (*buf & 63) & 1;
        *buf = *buf >> 8 >> nine;
        *left = left.wrapping_sub(8 + nine as u32);
    }

    /// Copy the match of `len` bytes, 1 to 258, that starts `dist` bytes back
    /// from `o`, `dist` from 1 to 15.
    ///
    /// # Safety
    ///
    /// The `dist` bytes before `o` and the `len + PAST` from `o` on lie in one
    /// live, initialised allocation, writable from `o`, and the CPU has the
    /// type's features.
    unsafe fn near(o: *mut u8, dist: usize, len: usize);

    /// Copy the rest of a match of 33 to 258 bytes from `dist` back, at least
    /// 16, past its first 32 bytes.
    ///
    /// # Safety
    ///
    /// As [`Cpu::near`].
    unsafe fn far(o: *mut u8, dist: usize, len: usize);
}

/// Copy 16 bytes. The two ranges may overlap.
///
/// # Safety
///
/// `from` can be read and `to` written for 16 bytes.
#[inline(always)]
pub(super) unsafe fn copy16(from: *const u8, to: *mut u8) {
    // SAFETY: the caller's.
    unsafe { to.cast::<[u8; 16]>().write_unaligned(from.cast::<[u8; 16]>().read_unaligned()) }
}

/// Copy `n` bytes in steps of 32: at least 32, and up to 31 past `n`.
///
/// # Safety
///
/// `from` can be read and `to` written for `n + 32` bytes, which do not
/// overlap.
#[inline(always)]
pub(super) unsafe fn copy_run(from: *const u8, to: *mut u8, n: usize) {
    let mut i = 0;
    loop {
        // SAFETY: `i` is 0 or less than `n`, so the step ends by `n + 32`.
        unsafe {
            copy16(from.add(i), to.add(i));
            copy16(from.add(i + 16), to.add(i + 16));
        }
        i += 32;
        if i >= n {
            return;
        }
    }
}

/// Copy the match of `len` bytes, 1 to 258, that starts `dist` bytes back from
/// `o`. Writes 32 bytes, or up to [`PAST`] past the match.
///
/// # Safety
///
/// As [`Cpu::near`], with `dist` 1 or more, 16 and over included.
#[inline(always)]
pub(super) unsafe fn copy_match<C: Cpu>(o: *mut u8, dist: usize, len: usize) {
    // SAFETY: the caller's. A step of 16 bytes from 16 back or more reads
    // only bytes before those it writes.
    unsafe {
        if dist >= 16 {
            let from = o.sub(dist).cast_const();
            copy16(from, o);
            copy16(from.add(16), o.add(16));
            if len > 32 {
                C::far(o, dist, len);
            }
        } else {
            C::near(o, dist, len);
        }
    }
}

/// [`copy_match`] for blocks whose matches are mostly short and far back: 16
/// bytes first, and the rest behind a guess. Takes a `len` of 0 as well.
///
/// # Safety
///
/// As [`copy_match`], with 16 bytes writable from `o` for a `len` of 0.
#[inline(always)]
pub(super) unsafe fn copy_short<C: Cpu>(o: *mut u8, dist: usize, len: usize) {
    // SAFETY: the caller's. The first 16 bytes hold the match, or are read
    // from before those they write.
    unsafe {
        if dist >= len.min(16) {
            let from = o.sub(dist).cast_const();
            copy16(from, o);
            if len > 16 {
                copy16(from.add(16), o.add(16));
                if len > 32 {
                    C::far(o, dist, len);
                }
            }
        } else {
            C::near(o, dist, len);
        }
    }
}

/// [`Cpu::far`] in steps of 16 bytes.
///
/// # Safety
///
/// As [`Cpu::far`].
#[inline(always)]
unsafe fn far_by_16(o: *mut u8, dist: usize, len: usize) {
    let mut i = 32;
    loop {
        for h in 0..2 * AT_ONCE {
            let at = i + 16 * h;
            // SAFETY: `i` is less than `len`, so a turn ends by `len + PAST`,
            // and a step reads only bytes before those it writes.
            unsafe { copy16(o.sub(dist).add(at), o.add(at)) };
        }
        i += 32 * AT_ONCE;
        if i >= len {
            return;
        }
    }
}

/// The shuffles that lay a period of 1 to 15 bytes out over 32.
#[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar)))]
static REPEAT: [[u8; 32]; 16] = {
    let mut t = [[0; 32]; 16];
    let mut dist = 1;
    while dist < 16 {
        let mut i = 0;
        while i < 32 {
            t[dist][i] = (i % dist) as u8;
            i += 1;
        }
        dist += 1;
    }
    t
};

/// The bytes that whole periods of 1 to 15 take of 32.
#[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(petunia_force_scalar)))]
static WHOLE: [u8; 16] = {
    let mut t = [0; 16];
    let mut dist = 1;
    while dist < 16 {
        t[dist] = (32 / dist * dist) as u8;
        dist += 1;
    }
    t
};

/// The type of any CPU of this target.
#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
pub(super) type Here = Neon;
#[cfg(not(all(target_arch = "aarch64", not(petunia_force_scalar))))]
pub(super) type Here = Plain;

/// Plain Rust, for any CPU.
#[cfg(any(test, petunia_force_scalar, not(target_arch = "aarch64")))]
pub(super) struct Plain;

#[cfg(any(test, petunia_force_scalar, not(target_arch = "aarch64")))]
impl Cpu for Plain {
    #[inline(always)]
    fn low(v: u64, n: u32) -> u64 {
        super::low(v, n)
    }

    #[inline(never)]
    unsafe fn near(o: *mut u8, dist: usize, len: usize) {
        for i in 0..len {
            // SAFETY: the caller's.
            unsafe { *o.add(i) = *o.add(i).sub(dist) };
        }
    }

    #[inline(never)]
    unsafe fn far(o: *mut u8, dist: usize, len: usize) {
        // SAFETY: the caller's.
        unsafe { far_by_16(o, dist, len) }
    }
}

#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
pub(super) struct Neon;

#[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
impl Cpu for Neon {
    #[inline(always)]
    fn low(v: u64, n: u32) -> u64 {
        super::low(v, n)
    }

    #[inline(never)]
    unsafe fn near(o: *mut u8, dist: usize, len: usize) {
        use std::arch::aarch64::*;
        // SAFETY: the 16 bytes read start in the `dist` before `o` and end
        // among those that may be written. A turn of the loop starts at `i`
        // under `len`, and its last store at most `3 * 32` past that, so it
        // ends by `len + PAST`.
        unsafe {
            let period = vld1q_u8(o.sub(dist));
            let by = vld1q_u8_x2(REPEAT[dist & 15].as_ptr());
            let v = uint8x16x2_t(vqtbl1q_u8(period, by.0), vqtbl1q_u8(period, by.1));
            vst1q_u8_x2(o, v);
            let whole = usize::from(WHOLE[dist & 15]);
            let mut i = whole;
            while i < len {
                for h in 0..AT_ONCE {
                    vst1q_u8_x2(o.add(i + h * whole), v);
                }
                i += AT_ONCE * whole;
            }
        }
    }

    #[inline(never)]
    unsafe fn far(o: *mut u8, dist: usize, len: usize) {
        // SAFETY: the caller's.
        unsafe { far_by_16(o, dist, len) }
    }
}

/// AVX2, BMI1 and BMI2.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
pub(super) struct Avx2;

#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
impl Cpu for Avx2 {
    #[inline(always)]
    fn low(v: u64, n: u32) -> u64 {
        // SAFETY: only functions with BMI2 use this type.
        unsafe { std::arch::x86_64::_bzhi_u64(v, n) }
    }

    #[inline(always)]
    fn width(n: u32) -> u32 {
        std::hint::black_box(n)
    }

    /// The bit test leaves the ninth bit in the carry flag, which picks the
    /// shifted buffer and joins the subtraction.
    #[inline(always)]
    fn take_fixed(buf: &mut u64, left: &mut u32, nines: u64) {
        // SAFETY: the instructions touch these registers and the flags only.
        unsafe {
            std::arch::asm!(
                "bt {nines}, {bits}",
                "cmovc {eight}, {nine}",
                "sbb {left:e}, 8",
                nines = in(reg) nines,
                bits = in(reg) *buf,
                eight = inout(reg) *buf >> 8 => *buf,
                nine = in(reg) *buf >> 9,
                left = inout(reg) *left,
                options(pure, nomem, nostack),
            );
        }
    }

    #[inline(always)]
    unsafe fn near(o: *mut u8, dist: usize, len: usize) {
        // SAFETY: the caller's.
        unsafe { near_avx2(o, dist, len) }
    }

    #[inline(always)]
    unsafe fn far(o: *mut u8, dist: usize, len: usize) {
        // SAFETY: the caller's.
        unsafe { far_avx2(o, dist, len) }
    }
}

/// # Safety
///
/// As [`Cpu::near`]. The CPU must support AVX2.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn near_avx2(o: *mut u8, dist: usize, len: usize) {
    use std::arch::x86_64::*;
    // SAFETY: as in the NEON form.
    unsafe {
        let period = _mm256_broadcastsi128_si256(_mm_loadu_si128(o.sub(dist).cast_const().cast()));
        let v = _mm256_shuffle_epi8(period, _mm256_loadu_si256(REPEAT[dist & 15].as_ptr().cast()));
        _mm256_storeu_si256(o.cast(), v);
        let whole = usize::from(WHOLE[dist & 15]);
        let mut i = whole;
        while i < len {
            for h in 0..AT_ONCE {
                _mm256_storeu_si256(o.add(i + h * whole).cast(), v);
            }
            i += AT_ONCE * whole;
        }
    }
}

/// # Safety
///
/// As [`Cpu::far`]. The CPU must support AVX2.
#[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn far_avx2(o: *mut u8, dist: usize, len: usize) {
    use std::arch::x86_64::*;
    if dist < 32 {
        // SAFETY: the caller's.
        return unsafe { far_by_16(o, dist, len) };
    }
    let mut i = 32;
    loop {
        for h in 0..AT_ONCE {
            let at = i + 32 * h;
            // SAFETY: `i` is less than `len`, so a turn ends by `len + PAST`,
            // and a step reads only bytes before those it writes.
            unsafe {
                let v = _mm256_loadu_si256(o.sub(dist).add(at).cast_const().cast());
                _mm256_storeu_si256(o.add(at).cast(), v);
            }
        }
        i += 32 * AT_ONCE;
        if i >= len {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every distance and length, against the definition, with the bytes past
    /// [`PAST`] checked to be left alone.
    fn check<C: Cpu>() {
        // Miri takes too long over all of them.
        let step = if cfg!(miri) { 23 } else { 1 };
        for dist in (1..=70).filter(|d| d % step < 8) {
            for len in (0..=258).step_by(step) {
                let start = 300;
                let before: Vec<u8> = (0..start + 258 + PAST + 40).map(|i| (i * 7 + i / 5) as u8).collect();
                let mut want = before.clone();
                for i in start..start + len {
                    want[i] = want[i - dist];
                }
                for short in [false, true] {
                    if len == 0 && !short {
                        continue;
                    }
                    let mut got = before.clone();
                    // SAFETY: `start` bytes lie before the match and
                    // `258 + PAST` after its start; the caller checked the CPU.
                    unsafe {
                        let o = got.as_mut_ptr().add(start);
                        if short { copy_short::<C>(o, dist, len) } else { copy_match::<C>(o, dist, len) }
                    }
                    assert_eq!(got[..start + len], want[..start + len], "distance {dist} length {len} short {short}");
                    let end = start + len + PAST;
                    assert_eq!(got[end..], before[end..], "past distance {dist} length {len} short {short}");
                }
            }
        }
    }

    #[test]
    fn matches_copy_as_the_definition_says() {
        check::<Plain>();
        #[cfg(all(target_arch = "aarch64", not(petunia_force_scalar)))]
        check::<Neon>();
        #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
        if super::super::vectors() {
            check::<Avx2>();
        }
    }
}
