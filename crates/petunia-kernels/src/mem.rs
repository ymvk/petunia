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
//! touch a trap into the kernel: fifty thousand of them for 200 MB at 4 KiB a
//! page. Linux backs a range with 2 MiB pages instead when the process asks
//! (`madvise`, where transparent huge pages are set to answer it, as they are
//! by default on most distributions), which makes that a hundred traps. Any
//! other system, and a Linux that has the feature off or always on, gets an
//! ordinary zeroed buffer.

#![allow(unsafe_code)]

/// The length from which a buffer asks for large pages: 4 MiB, two of them.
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
        imp::ask_for_large_pages(&buf);
    }
    buf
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

    pub(super) fn ask_for_large_pages(buf: &[u8]) {
        let start = buf.as_ptr() as usize;
        let first = start.next_multiple_of(PAGE);
        let end = (start + buf.len()) & !(PAGE - 1);
        if end > first {
            // SAFETY: `first..end` lies inside `buf`, which this thread holds
            // for the call. The advice changes how the kernel backs pages of
            // the range it has not handed out yet, and neither their contents
            // (zeros either way) nor the mapping. A refusal is ignored.
            unsafe { madvise(first as *mut std::ffi::c_void, end - first, HUGEPAGE) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
