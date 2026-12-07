// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Positioned reads that append to a buffer without clearing it first.
//!
//! A safe read needs initialised memory, so a buffer for it is filled with
//! zeros and then overwritten. On 64-bit Unix the read goes straight into the
//! vector's spare capacity through `pread`, and the length is set once the
//! bytes are there. Any other target clears and reads as usual.

#![allow(unsafe_code)]

use std::fs::File;
use std::io;

/// Append the `len` bytes at `offset` of `file` to `buf`.
///
/// # Errors
///
/// The read's error, or [`io::ErrorKind::UnexpectedEof`] when the file ends
/// first. On an error `buf` keeps its length.
pub fn read_at_append(file: &File, offset: u64, buf: &mut Vec<u8>, len: usize) -> io::Result<()> {
    imp::read_at_append(file, offset, buf, len)
}

#[cfg(all(unix, target_pointer_width = "64"))]
mod imp {
    use std::fs::File;
    use std::io;
    use std::os::fd::AsRawFd;

    unsafe extern "C" {
        /// POSIX `pread`; `off_t` is 64 bits on every 64-bit Unix.
        fn pread(fd: i32, buf: *mut std::ffi::c_void, count: usize, offset: i64) -> isize;
    }

    pub(super) fn read_at_append(file: &File, offset: u64, buf: &mut Vec<u8>, len: usize) -> io::Result<()> {
        let end = offset
            .checked_add(len as u64)
            .filter(|&e| i64::try_from(e).is_ok())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "read range overflows a file offset"))?;
        let _ = end;
        buf.reserve(len);
        let spare = &mut buf.spare_capacity_mut()[..len];
        // One call reads at most 1 GiB: macOS refuses a count past `i32::MAX`
        // outright (`EINVAL`), where Linux reads short.
        const MOST: usize = 1 << 30;
        let mut done = 0usize;
        while done < len {
            // SAFETY: `spare[done..]` is writable memory of `len - done` bytes
            // the vector owns, and `pread` writes at most that many. The fd is
            // open for as long as `file` is borrowed.
            let n = unsafe {
                pread(
                    file.as_raw_fd(),
                    spare[done..].as_mut_ptr().cast(),
                    (len - done).min(MOST),
                    (offset + done as u64) as i64,
                )
            };
            match n {
                0 => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the file ends before the read")),
                n if n > 0 => done += n as usize,
                _ => {
                    let e = io::Error::last_os_error();
                    if e.kind() != io::ErrorKind::Interrupted {
                        return Err(e);
                    }
                }
            }
        }
        let new_len = buf.len() + len;
        // SAFETY: the `len` bytes after the old length were all written above.
        unsafe { buf.set_len(new_len) };
        Ok(())
    }
}

#[cfg(not(all(unix, target_pointer_width = "64")))]
mod imp {
    use std::fs::File;
    use std::io;

    pub(super) fn read_at_append(file: &File, offset: u64, buf: &mut Vec<u8>, len: usize) -> io::Result<()> {
        let old = buf.len();
        buf.resize(old + len, 0);
        let r = read_exact_at(file, &mut buf[old..], offset);
        if r.is_err() {
            buf.truncate(old);
        }
        r
    }

    #[cfg(unix)]
    fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }

    /// Windows' positioned read is short-read-prone, so loop until `buf` is
    /// full or the file ends.
    #[cfg(windows)]
    fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
        use std::os::windows::fs::FileExt;
        let mut filled = 0;
        while filled < buf.len() {
            match file.seek_read(&mut buf[filled..], offset + filled as u64) {
                Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the file ends before the read")),
                Ok(n) => filled += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    #[cfg(not(any(unix, windows)))]
    fn read_exact_at(_: &File, _: &mut [u8], _: u64) -> io::Result<()> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "positioned reads are not available on this target"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg_attr(miri, ignore = "calls pread through FFI")]
    fn appends_exactly_and_refuses_reads_past_the_end() {
        let path = std::env::temp_dir().join(format!("petunia-kernels-io-{}.bin", std::process::id()));
        let data: Vec<u8> = (0..10_000u32).map(|i| (i * 7 % 251) as u8).collect();
        std::fs::write(&path, &data).expect("write");
        let file = File::open(&path).expect("open");
        let mut buf = vec![9u8, 9];
        read_at_append(&file, 100, &mut buf, 5000).expect("read");
        assert_eq!(&buf[..2], &[9, 9]);
        assert_eq!(&buf[2..], &data[100..5100]);
        read_at_append(&file, 0, &mut buf, 0).expect("empty read");
        assert_eq!(buf.len(), 5002);
        assert!(read_at_append(&file, 9_000, &mut buf, 2_000).is_err(), "past the end");
        assert_eq!(buf.len(), 5002, "a failed read leaves the length");
        assert!(read_at_append(&file, u64::MAX - 1, &mut buf, 8).is_err(), "offset overflow");
        let _ = std::fs::remove_file(&path);
    }

    /// One read of more than 2 GiB, which macOS refuses as a single call.
    /// The file is sparse, and the read holds its 2 GiB in memory, so the
    /// test runs only when asked for.
    #[test]
    #[ignore = "holds 2 GiB"]
    fn reads_more_than_two_gibibytes_in_one_request() {
        use std::io::{Seek, SeekFrom, Write};
        let path = std::env::temp_dir().join(format!("petunia-kernels-io-big-{}.bin", std::process::id()));
        let len = (1usize << 31) + 4096;
        let mut file = File::create(&path).expect("create");
        file.set_len(len as u64 + 16).expect("size");
        // A mark on each side of the 1 GiB steps and at the end.
        let marks = [(0u64, 0xA1u8), ((1 << 30) - 1, 0xB2), (1 << 30, 0xC3), (1 << 31, 0xD4), (len as u64 - 1, 0xE5)];
        for (at, mark) in marks {
            file.seek(SeekFrom::Start(at)).expect("seek");
            file.write_all(&[mark]).expect("mark");
        }
        drop(file);
        let file = File::open(&path).expect("open");
        let mut buf = Vec::new();
        let read = read_at_append(&file, 0, &mut buf, len);
        let _ = std::fs::remove_file(&path);
        read.expect("a read of more than 2 GiB");
        assert_eq!(buf.len(), len);
        for (at, mark) in marks {
            assert_eq!(buf[at as usize], mark, "byte {at}");
        }
    }
}
