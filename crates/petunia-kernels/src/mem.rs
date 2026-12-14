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

#![allow(unsafe_code)]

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
        let first = start.next_multiple_of(PAGE);
        let end = (start + len) & !(PAGE - 1);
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
