// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Large zeroed buffers that ask the system for large pages.
//!
//! A read of a whole level fills hundreds of megabytes it has just been
//! given, and the system hands that memory over a page at a time, each first
//! touch a trap into the kernel. That is fifty thousand traps for 200 MB at
//! 4 KiB a page. Linux backs a range with 2 MiB pages instead when the
//! process asks (`madvise`, where transparent huge pages are set to answer
//! it, as they are by default on most distributions), which makes that a
//! hundred traps. Any other system, and a Linux that has the feature off or
//! always on, gets an ordinary zeroed buffer.
//!
//! A buffer too small for that comes from memory the process has used before,
//! which has to be cleared. One thread clearing it is the longest part of some
//! reads that no other thread can help with, so [`zeroed_on`] and [`filled_on`]
//! share it out.

#![allow(unsafe_code)]

use std::mem::MaybeUninit;

use crate::pool::{Grain, for_range_into};

/// The length from which a buffer asks for large pages. At 4 MiB it spans two
/// of them.
pub const LARGE: usize = 4 << 20;

/// A buffer of `len` zeros, backed by large pages where the system grants
/// them on request and `len` is at least [`LARGE`].
///
/// ```
/// let buf = petunia_kernels::mem::zeroed(5 << 20);
/// assert!(buf.len() == 5 << 20 && buf.iter().all(|&b| b == 0));
/// ```
pub fn zeroed(len: usize) -> Vec<u8> {
    let buf = vec![0u8; len];
    #[cfg(all(target_os = "linux", not(miri)))]
    if len >= LARGE {
        imp::ask_for_large_pages(buf.as_ptr() as usize, len);
    }
    buf
}

/// A buffer of `len` zeros in ordinary pages, or `None` when there is no room
/// for them.
///
/// It suits a length that a file states, which a damaged one may state as
/// anything. The memory is asked for once, and memory fresh from the system
/// takes no room until it is written.
///
/// ```
/// let buf = petunia_kernels::mem::try_zeroed(5 << 20).expect("5 MiB");
/// assert!(buf.len() == 5 << 20 && buf.iter().all(|&b| b == 0));
/// assert!(petunia_kernels::mem::try_zeroed(usize::MAX).is_none());
/// ```
pub fn try_zeroed(len: usize) -> Option<Vec<u8>> {
    if len == 0 {
        return Some(Vec::new());
    }
    let layout = std::alloc::Layout::array::<u8>(len).ok()?;
    // SAFETY: the layout is of `len` bytes, which are more than none.
    let start = unsafe { std::alloc::alloc_zeroed(layout) };
    if start.is_null() {
        return None;
    }
    // SAFETY: `start` is what the global allocator gave for the layout of
    // `len` bytes, which is that of a `Vec<u8>` with room for `len`, and all of
    // them are zeros.
    Some(unsafe { Vec::from_raw_parts(start, len, len) })
}

/// The length from which an allocator hands out memory fresh from the system,
/// which is zeros already. The common one on Linux may recycle anything
/// shorter.
const FRESH: usize = 32 << 20;

/// The fewest bytes a thread is asked in to write. Miri is too slow for as
/// many.
const LEAST: usize = if cfg!(miri) { 4 << 10 } else { 256 << 10 };

/// [`zeroed`], where up to `threads` threads clear memory that was used before.
///
/// Memory the allocator has since given back to the system comes back as
/// zeros. [`zeroed`] can know that and skip the clearing, and this cannot, so
/// a caller whose buffers are given back after every use is better off there.
///
/// ```
/// let buf = petunia_kernels::mem::zeroed_on(3 << 20, 4);
/// assert!(buf.len() == 3 << 20 && buf.iter().all(|&b| b == 0));
/// ```
pub fn zeroed_on(len: usize, threads: usize) -> Vec<u8> {
    if threads <= 1 || !(2 * LEAST..FRESH).contains(&len) {
        return zeroed(len);
    }
    painted(len, &[0], threads)
}

/// A buffer of `len` bytes that repeat `pixel`, written on up to `threads`
/// threads. An empty `pixel` counts as a zero.
///
/// ```
/// let buf = petunia_kernels::mem::filled_on(7, &[1, 2, 3], 4);
/// assert_eq!(buf, [1, 2, 3, 1, 2, 3, 1]);
/// ```
pub fn filled_on(len: usize, pixel: &[u8], threads: usize) -> Vec<u8> {
    match flat(pixel) {
        [] | [0] => zeroed_on(len, threads),
        pixel => painted(len, pixel, threads),
    }
}

/// Fill `out` with copies of `pixel` on up to `threads` threads. An empty
/// `pixel` leaves it as it is.
///
/// ```
/// let mut out = [0u8; 8];
/// petunia_kernels::mem::fill_on(&mut out, &[1, 2, 3], 4);
/// assert_eq!(out, [1, 2, 3, 1, 2, 3, 1, 2]);
/// ```
pub fn fill_on(out: &mut [u8], pixel: &[u8], threads: usize) {
    paint(out, flat(pixel), threads);
}

/// `pixel`, or one byte of it when all are the same.
fn flat(pixel: &[u8]) -> &[u8] {
    match pixel {
        [first, rest @ ..] if rest.iter().all(|b| b == first) => &pixel[..1],
        _ => pixel,
    }
}

/// A new buffer of `len` bytes that repeat `pixel`, which is not empty.
fn painted(len: usize, pixel: &[u8], threads: usize) -> Vec<u8> {
    let mut buf = reserved(len);
    let pixel: Vec<MaybeUninit<u8>> = pixel.iter().map(|&b| MaybeUninit::new(b)).collect();
    assert!(!pixel.is_empty(), "a pixel to paint");
    paint(&mut buf.spare_capacity_mut()[..len], &pixel, threads);
    // SAFETY: the buffer has room for `len` bytes, and `paint` wrote each of
    // them, since `pixel` is not empty. It returns once every piece is done,
    // and panics if one was not.
    unsafe { buf.set_len(len) };
    buf
}

/// Write copies of `pixel` over all of `out`, unless `pixel` is empty.
fn paint<T: Copy + Send + Sync>(out: &mut [T], pixel: &[T], threads: usize) {
    /// The pixels a piece is a multiple of.
    const RUN: usize = 1 << 12;
    if pixel.is_empty() {
        return;
    }
    // One piece for a pixel so long that a run of them has no length, which
    // only an address space of four gigabytes is small enough for.
    let step = RUN.saturating_mul(pixel.len());
    let grain = Grain { align: 1, least: LEAST.div_ceil(step) };
    for_range_into(out, 0, step, grain, threads, |_, part| {
        if let &[one] = pixel {
            return part.fill(one);
        }
        // Seed a pixel and keep doubling what is written.
        let mut done = pixel.len().min(part.len());
        part[..done].copy_from_slice(&pixel[..done]);
        while done < part.len() {
            let take = (part.len() - done).min(done);
            part.copy_within(..take, done);
            done += take;
        }
    });
}

/// An empty buffer with room for `len` bytes, the room on large pages as in
/// [`zeroed`], for a writer that fills it before giving it a length, so
/// nothing is written to it first.
///
/// ```
/// let buf = petunia_kernels::mem::reserved(5 << 20);
/// assert!(buf.is_empty() && buf.capacity() >= 5 << 20);
/// ```
pub fn reserved(len: usize) -> Vec<u8> {
    let buf = Vec::with_capacity(len);
    #[cfg(all(target_os = "linux", not(miri)))]
    if len >= LARGE {
        imp::ask_for_large_pages(buf.as_ptr() as usize, len);
    }
    buf
}

/// Ask for large pages under `buf`, as [`zeroed`] does, for a buffer of any
/// element type that is at least [`LARGE`] bytes long. It suits a buffer the
/// caller has just made and not written, whose pages the system has yet to
/// hand over; pages already handed over stay as they are.
///
/// ```
/// let buf = vec![0u16; 3 << 20];
/// petunia_kernels::mem::prefer_large_pages(&buf);
/// assert!(buf.iter().all(|&v| v == 0));
/// ```
pub fn prefer_large_pages<T>(buf: &[T]) {
    #[cfg(all(target_os = "linux", not(miri)))]
    if std::mem::size_of_val(buf) >= LARGE {
        imp::ask_for_large_pages(buf.as_ptr() as usize, std::mem::size_of_val(buf));
    }
    #[cfg(not(all(target_os = "linux", not(miri))))]
    let _ = buf;
}

#[cfg(all(target_os = "linux", not(miri)))]
mod imp {
    unsafe extern "C" {
        /// POSIX `madvise`.
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }

    /// `MADV_HUGEPAGE`, the same number on every Linux architecture.
    const HUGEPAGE: i32 = 14;
    /// The large page of x86-64 and of 64-bit Arm at its usual granule.
    const PAGE: usize = 2 << 20;

    /// Ask for large pages under the `len` bytes from `start`, an allocation
    /// this thread holds.
    pub(super) fn ask_for_large_pages(start: usize, len: usize) {
        // An allocation ends inside the address space, so neither sum passes
        // its end, and a range that is none asks for nothing.
        let (Some(first), Some(end)) = (start.checked_next_multiple_of(PAGE), start.checked_add(len)) else {
            return;
        };
        let end = end & !(PAGE - 1);
        if end > first {
            // SAFETY: `first..end` lies inside the allocation, which this
            // thread holds for the call. The advice changes how the kernel
            // backs pages of the range it has not handed out yet, and neither
            // their contents nor the mapping. A refusal is ignored.
            unsafe { madvise(first as *mut std::ffi::c_void, end - first, HUGEPAGE) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserved_room_is_empty_and_fills() {
        for len in [0, 1, 4095, LARGE - 1, LARGE, LARGE + 12345] {
            let mut buf = reserved(len);
            assert!(buf.is_empty() && buf.capacity() >= len, "{len}");
            buf.resize(len, 3);
            assert!(buf.iter().all(|&b| b == 3), "{len}");
        }
    }

    #[test]
    fn a_buffer_painted_on_any_threads_repeats_its_pixel() {
        let lens = [0, 1, 2, 12_289, 2 * LEAST - 1, 2 * LEAST, 40_000, (3 << 20) + 5, LARGE + 1];
        for &len in &lens[..if cfg!(miri) { 7 } else { lens.len() }] {
            for threads in [1, 2, 8] {
                for pixel in [&[0u8][..], &[7], &[0, 0, 0], &[1, 2, 3], &[9, 9, 9], &[1, 2, 3, 4, 5]] {
                    // Memory another buffer has just left dirty.
                    drop(vec![0xA5u8; len]);
                    let right = |buf: &[u8]| buf.len() == len && buf.chunks(pixel.len()).all(|p| *p == pixel[..p.len()]);
                    assert!(right(&filled_on(len, pixel, threads)), "{len} bytes of {pixel:?} on {threads}");
                    let mut buf = vec![0xA5; len];
                    fill_on(&mut buf, pixel, threads);
                    assert!(right(&buf), "{len} bytes over with {pixel:?} on {threads}");
                }
                drop(vec![0xA5u8; len]);
                let buf = zeroed_on(len, threads);
                assert!(buf.len() == len && buf.iter().all(|&b| b == 0), "{len} on {threads}");
            }
        }
        assert_eq!(filled_on(3, &[], 2), [0; 3]);
    }

    #[test]
    fn a_length_there_is_no_room_for_is_none() {
        for len in [0, 1, 4096, 100_000] {
            let mut buf = try_zeroed(len).expect("room");
            assert!(buf.len() == len && buf.iter().all(|&b| b == 0));
            buf.push(7);
            assert_eq!(buf.pop(), Some(7));
        }
        for len in [isize::MAX as usize + 1, usize::MAX] {
            assert!(try_zeroed(len).is_none(), "{len}");
        }
        // The allocator is asked for this one. Miri ends the program there.
        if !cfg!(miri) {
            assert!(try_zeroed(isize::MAX as usize).is_none());
        }
    }

    #[test]
    fn a_buffer_of_any_length_is_zeros_and_writable() {
        for len in [0, 1, 4095, LARGE - 1, LARGE, LARGE + 12345, 3 * LARGE + 7] {
            let mut buf = zeroed(len);
            assert_eq!(buf.len(), len);
            assert!(buf.iter().all(|&b| b == 0), "{len}");
            if let Some(last) = buf.last_mut() {
                *last = 9;
            }
            for chunk in buf.chunks_mut(4096) {
                chunk[0] = 7;
            }
            assert!(len == 0 || buf[0] == 7);
        }
    }
}
