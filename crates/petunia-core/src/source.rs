// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The byte-range interface every reader reads a file through.
//!
//! A reader never touches `File`, `Mmap` or a socket directly. It asks a
//! [`Source`] for `(offset, len)` byte ranges and decodes what comes back.
//! Swapping the implementation swaps where the bytes live without touching a
//! reader. They can be a local mapping ([`MmapSource`]), an in-memory buffer
//! ([`MemSource`]), positioned reads on an open file ([`FileSource`]), or a
//! range request over the network.
//!
//! [`Source::range`] returns `Cow<'_, [u8]>` so one signature serves both
//! kinds. A borrowing source hands back [`Cow::Borrowed`] pointing into its own
//! storage, and a fetching source hands back [`Cow::Owned`]. Readers get a
//! single path that derefs to `&[u8]`, with no fast path to keep in sync with a
//! slow one. Only a benchmark would notice a borrowing source that regressed to
//! `Cow::Owned`, so each one has a unit test asserting the variant.
//!
//! Offsets are `u64` throughout, since a 32-bit `usize` would cap reads at
//! 4 GiB, which real slides exceed. Reads are positioned rather than run off a
//! shared cursor, so any number of tile workers can read different ranges of
//! one source concurrently.

use std::borrow::Cow;
use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use crate::error::{Error, Result};

/// A read-only, randomly addressable sequence of bytes.
///
/// Implementations must be `Send + Sync`, because readers share one source
/// across tile workers through `Arc<dyn Source>` and read from all of them at
/// once.
///
/// # Errors
///
/// Every method returns [`Error::Io`] with [`io::ErrorKind::UnexpectedEof`]
/// when the requested range extends past [`Source::len`], and [`Error::Parse`]
/// when the range's arithmetic overflows. Malformed offsets from a corrupt
/// file are errors, never panics.
pub trait Source: Send + Sync {
    /// Total size of the source in bytes.
    fn len(&self) -> u64;

    /// `true` when the source holds no bytes at all (an empty file).
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return `len` bytes starting at `offset`.
    ///
    /// A borrowing implementation returns [`Cow::Borrowed`] pointing into its
    /// own storage, and a fetching one returns [`Cow::Owned`].
    fn range(&self, offset: u64, len: usize) -> Result<Cow<'_, [u8]>>;

    /// Fill `buf` with the bytes at `offset`.
    ///
    /// The default goes through [`Source::range`]. Implementations that can
    /// read straight into `buf` override it to skip the intermediate
    /// allocation.
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let bytes = self.range(offset, buf.len())?;
        buf.copy_from_slice(&bytes);
        Ok(())
    }

    /// Append the `len` bytes at `offset` to `buf`.
    ///
    /// The default grows `buf` with zeros and reads over them. A local file
    /// reads straight into the spare capacity where the platform allows, so
    /// the bytes are written once. On an error `buf` keeps its length.
    ///
    /// A range past the end is refused before `buf` grows. A length a damaged
    /// file states can be far larger than the source, and growing first would
    /// write that many zeros only to fail the read.
    fn read_append(&self, offset: u64, len: usize, buf: &mut Vec<u8>) -> Result<()> {
        checked_span(offset, len, self.len())?;
        let old = buf.len();
        buf.resize(old + len, 0);
        let r = self.read_at(offset, &mut buf[old..]);
        if r.is_err() {
            buf.truncate(old);
        }
        r
    }

    /// The whole source as one slice, when it is already resident in memory.
    ///
    /// [`Source::range`] hands back a `Cow` whose borrow ends with the call,
    /// which is all a decoder needs but not enough for a consumer that wants an
    /// owned handle to the bytes without copying them. A resident source can
    /// give one out. The consumer holds an `Arc<dyn Source>` alongside a byte
    /// span and re-derives the slice through this method for as long as the
    /// `Arc` lives. That is what lets `.ozx` serve a stored chunk to a caller
    /// demanding ownership without duplicating the mapping.
    ///
    /// The default is `None`, which is the accurate answer for a fetching
    /// source. Its bytes are not anywhere until asked for, and materialising
    /// the whole object to satisfy this would be the opposite of the point.
    ///
    /// # Contract
    ///
    /// An implementation that ever returns `Some` must return `Some` for its
    /// whole lifetime, over the same bytes. Callers may check once and rely on
    /// it afterwards.
    fn as_contiguous(&self) -> Option<&[u8]> {
        None
    }

    /// Whether the bytes are on this machine, so a small read costs a system
    /// call at most rather than a round trip.
    ///
    /// A reader uses it to choose between reading an index where it lies at
    /// each lookup and reading it whole once. The default is true exactly for
    /// a resident source.
    fn is_local(&self) -> bool {
        self.as_contiguous().is_some()
    }

    /// Hint that these ranges are about to be read.
    ///
    /// The hint is advisory and non-blocking. It returns nothing, cannot fail,
    /// and a caller must issue the real [`Source::range`] regardless. The
    /// default is therefore a no-op, since the local sources already have the
    /// bytes or leave readahead to the kernel.
    ///
    /// A fetching source uses it to put many round trips in flight at once
    /// instead of discovering them one blocking read at a time. Latency hiding
    /// lives behind the `Source` for that reason, rather than in an `async fn`
    /// every decode would have to be spelled around.
    ///
    /// Ranges may arrive in any order and may overlap, and an implementation
    /// may coalesce, reorder, cap or ignore them.
    fn prefetch(&self, _ranges: &[Range<u64>]) {}
}

/// Bounds-check `offset .. offset + len` against a source of `total` bytes and
/// return the range as `usize` indices into contiguous storage.
///
/// Shared by the two borrowing impls so they report identical errors.
fn checked_span(offset: u64, len: usize, total: u64) -> Result<(usize, usize)> {
    let end = offset
        .checked_add(len as u64)
        .ok_or_else(|| Error::Parse(format!("offset {offset} + {len} overflows")))?;
    if end > total {
        return Err(Error::Io(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("read [{offset}..{end}) past end of file (len {total})"),
        )));
    }
    // Only meaningful on 32-bit targets (wasm32): a range inside a >4 GiB
    // source can't be indexed into a slice there, so say so rather than wrap.
    let start: usize = offset
        .try_into()
        .map_err(|_| Error::Parse(format!("offset {offset} overflows usize")))?;
    let end: usize = end
        .try_into()
        .map_err(|_| Error::Parse(format!("offset {end} overflows usize")))?;
    Ok((start, end))
}

/// A slide held entirely in memory.
///
/// For tests, bytes that arrived some other way, and builds with no
/// filesystem. [`Source::range`] borrows the buffer, so reads are zero-copy.
pub struct MemSource {
    bytes: Vec<u8>,
}

impl MemSource {
    /// Take ownership of `bytes` as the whole source.
    pub fn new(bytes: impl Into<Vec<u8>>) -> Self {
        MemSource { bytes: bytes.into() }
    }

    /// Borrow the whole buffer.
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes
    }
}

impl From<Vec<u8>> for MemSource {
    fn from(bytes: Vec<u8>) -> Self {
        MemSource { bytes }
    }
}

impl Source for MemSource {
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn range(&self, offset: u64, len: usize) -> Result<Cow<'_, [u8]>> {
        let (start, end) = checked_span(offset, len, self.len())?;
        Ok(Cow::Borrowed(&self.bytes[start..end]))
    }

    fn as_contiguous(&self) -> Option<&[u8]> {
        Some(&self.bytes)
    }
}

/// A memory-mapped local file.
///
/// One mapping per opened slide, shared through `Arc` so tile reads from any
/// number of threads index the same pages. [`Source::range`] is a bounds check
/// and a slice, with no syscall and no copy. Readers that look things up in
/// place over a whole file, rather than reading tiles, open their files this
/// way; the others read through [`open_file`].
#[cfg(feature = "mmap")]
pub struct MmapSource {
    mmap: memmap2::Mmap,
    len: u64,
}

#[cfg(feature = "mmap")]
impl MmapSource {
    /// Open `path` read-only and install a memory mapping over it.
    ///
    /// The file handle is released once the mapping takes its own kernel
    /// reference, and the mapping is torn down when this value drops.
    ///
    /// # Safety
    ///
    /// Mapping is only safe while no other process modifies the file.
    /// Truncating or overwriting it from outside while an `MmapSource` is alive
    /// is undefined behaviour.
    ///
    /// # Errors
    ///
    /// [`Error::Io`], naming `path`, when the file cannot be opened or mapped.
    pub fn open(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path).map_err(|e| at_path(path, e))?;
        // SAFETY: see the doc comment above - standard mmap caveat.
        let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| at_path(path, e))?;
        let len = mmap.len() as u64;
        Ok(MmapSource { mmap, len })
    }

    /// Borrow the whole mapping.
    ///
    /// Only possible because the file is mapped in full. Fetching sources have
    /// no equivalent, so source-agnostic reader code uses [`Source::range`].
    pub fn as_slice(&self) -> &[u8] {
        &self.mmap
    }
}

#[cfg(feature = "mmap")]
impl Source for MmapSource {
    fn len(&self) -> u64 {
        self.len
    }

    fn range(&self, offset: u64, len: usize) -> Result<Cow<'_, [u8]>> {
        let (start, end) = checked_span(offset, len, self.len)?;
        Ok(Cow::Borrowed(&self.mmap[start..end]))
    }

    fn as_contiguous(&self) -> Option<&[u8]> {
        Some(&self.mmap)
    }
}

/// Small reads far apart across a local file, through a window of a memory
/// map that moves along with them.
///
/// A walk that reads a few bytes at each of many places, such as the item
/// headers of a fragment stream, costs a call per read through
/// [`FileSource`]. Through a map the system maps a run of pages at each fault
/// instead. The window is unmapped as it moves on, so the process never holds
/// more of the file in its resident memory than one window, as
/// [`open_file`] explains it must not.
#[cfg(feature = "mmap")]
pub struct MappedWalk {
    file: std::fs::File,
    len: u64,
    /// The mapped window and the file offset it starts at.
    window: Option<(u64, memmap2::Mmap)>,
}

#[cfg(feature = "mmap")]
impl MappedWalk {
    /// The bytes a window maps, or the rest of the file when that is less.
    const WINDOW: u64 = 4 << 20;

    /// Open `path` for a walk.
    ///
    /// # Errors
    ///
    /// [`Error::Io`], naming `path`, when the file cannot be opened or measured.
    pub fn open(path: &Path) -> Result<Self> {
        let (file, len) = open_measured(path)?;
        Ok(MappedWalk { file, len, window: None })
    }

    /// The file's length.
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether the file is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Fill `buf` with the bytes at `offset`, moving the window there first
    /// when it does not hold them.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] for a range past the end of the file, or when the window
    /// cannot be mapped.
    pub fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let end = offset.checked_add(buf.len() as u64).filter(|&end| end <= self.len).ok_or_else(|| {
            Error::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("read of {} bytes at {offset} past end of file (len {})", buf.len(), self.len),
            ))
        })?;
        let held = |w: &(u64, memmap2::Mmap)| offset >= w.0 && end <= w.0 + w.1.len() as u64;
        if !self.window.as_ref().is_some_and(held) {
            // The old window goes before the new one comes.
            self.window = None;
            let len = Self::WINDOW.max(end - offset).min(self.len - offset);
            // SAFETY: as for `MmapSource::open`, the mapping is sound while no
            // other process changes the file, and it lives only for the walk.
            let map = unsafe { memmap2::MmapOptions::new().offset(offset).len(len as usize).map(&self.file)? };
            self.window = Some((offset, map));
        }
        let (at, map) = self.window.as_ref().expect("a window was just mapped");
        let from = (offset - at) as usize;
        buf.copy_from_slice(&map[from..from + buf.len()]);
        Ok(())
    }
}

/// Small reads at rising offsets of a local file, as a walk of item headers
/// makes, each taken the way its distance from the last makes cheaper.
///
/// A read comes through a [`MappedWalk`] when it and the read before it each
/// fell no farther than [`HeaderWalk::NEAR`] from the one before, which is to
/// say inside a run of small items, where one fault maps a run of pages that
/// the next headers fall in too. Any other read is a positioned read of the
/// source, since through the map it would fault for itself alone, and a fault
/// costs several reads. Each read chooses for itself, so a stream of large
/// frames with runs of small ones in it takes each stretch the cheaper way.
///
/// Over 26,496 headers 4.4 KB apart the map took 14.6 ms where reads took
/// 24.9 ms, and over 3,304 headers 82 KB apart the map took 13.4 ms where
/// reads took 3.2 ms. On a second machine, with pages four times the size,
/// the same four were 4.4, 8.9, 1.7 and 1.2 ms. Reading ahead of each header
/// into a buffer copied the whole of the first stream, and took as long as a
/// read for each header did.
#[cfg(feature = "mmap")]
pub struct HeaderWalk<'a> {
    source: &'a dyn Source,
    path: Option<&'a Path>,
    mapped: Mapped,
    /// Where the last read began, and how many reads up to it each fell
    /// near the one before.
    last: Option<u64>,
    run: u32,
}

/// The map a [`HeaderWalk`] reads near headers through.
#[cfg(feature = "mmap")]
enum Mapped {
    /// No near read has asked for it yet.
    Untried,
    /// The file could not be opened for one, or is not the source's length.
    Unavailable,
    /// It is open.
    Open(MappedWalk),
}

#[cfg(feature = "mmap")]
impl<'a> HeaderWalk<'a> {
    /// The farthest a read may be from the last and still come through the
    /// map. It is a quarter of the 64 KiB a fault maps, since a fault was
    /// measured at four to six reads' time.
    pub const NEAR: u64 = 16 << 10;

    /// A walk of `source`, which is the local file at `path` when it has one.
    pub fn new(source: &'a dyn Source, path: Option<&'a Path>) -> Self {
        HeaderWalk { source, path, mapped: Mapped::Untried, last: None, run: 0 }
    }

    /// Whether several threads, each with a walk of its own, read the headers
    /// of one file sooner than one does, for headers about `stride` bytes
    /// apart.
    ///
    /// macOS lets the small reads of one file through one at a time, and
    /// eight threads took nearly twice as long as one over 3,304 headers 82 KB
    /// apart. Headers near each other come through the map, whose faults don't
    /// wait for each other.
    pub fn splits(stride: u64) -> bool {
        !cfg!(target_os = "macos") || stride <= Self::NEAR
    }

    /// Fill `buf` with the bytes at `offset`.
    ///
    /// # Errors
    ///
    /// As [`Source::read_at`] and [`MappedWalk::read_at`].
    pub fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let near = self.last.is_some_and(|last| offset.abs_diff(last) <= Self::NEAR);
        self.last = Some(offset);
        self.run = if near { self.run.saturating_add(1) } else { 0 };
        if self.run >= 2 {
            if let Mapped::Untried = self.mapped {
                let walk = self.path.and_then(|p| MappedWalk::open(p).ok()).filter(|w| w.len() == self.source.len());
                self.mapped = walk.map_or(Mapped::Unavailable, Mapped::Open);
            }
            if let Mapped::Open(walk) = &mut self.mapped {
                return walk.read_at(offset, buf);
            }
        }
        self.source.read_at(offset, buf)
    }
}

/// The file called `name` in `dir`, when it is there, for a name that a
/// slide's own metadata gives.
///
/// Metadata written on another computer can hold a path of that computer, so a
/// name that is not a plain relative path is looked for by its last part. Only
/// `dir` and folders within it are looked in, so a slide cannot name a file
/// that is not its own. A `\` separates folders on every system.
///
/// A link in `dir` is followed to wherever it leads, since the files of a
/// slide are often links to where they are kept. So the names in a slide's
/// metadata are not trusted, and the folder the slide lies in is: whoever can
/// put a link there decides what is read through it.
pub fn sibling(dir: &Path, name: &str) -> Option<PathBuf> {
    let folders = name.replace('\\', "/");
    let last = folders.rsplit('/').next().unwrap_or_default();
    [name, &folders, last].into_iter().filter(|n| stays_within(n, cfg!(windows))).map(|n| dir.join(n)).find(|p| p.is_file())
}

/// Whether `name`, joined to a folder, names something in that folder or in
/// one within it.
///
/// `drives` says that the system reads a `\` as a separator and a letter with
/// a colon at the start as a drive, as Windows does. A name that starts there
/// with a separator or a drive replaces the folder it is joined to.
fn stays_within(name: &str, drives: bool) -> bool {
    let separates = |c: char| c == '/' || (drives && c == '\\');
    let on_a_drive = drives && matches!(name.as_bytes(), [letter, b':', ..] if letter.is_ascii_alphabetic());
    if name.is_empty() || name.starts_with(separates) || on_a_drive {
        return false;
    }
    // A `.` past the first part stands for nothing.
    let mut parts = name.split(separates);
    parts.next() != Some(".") && name.split(separates).all(|part| part != "..")
}

/// Whether `name` is the name of a file and holds no folder, on any system.
///
/// A name that a slide's own metadata gives need not be looked for with
/// [`sibling`] when it is one, since opening it says whether it is there. A
/// `\` separates folders on every system.
pub fn is_file_name(name: &str) -> bool {
    is_file_name_on(name, cfg!(windows))
}

fn is_file_name_on(name: &str, drives: bool) -> bool {
    !name.contains(['/', '\\']) && name != "." && stays_within(name, drives)
}

/// The system's reason why the file at `path` could not be opened, which does
/// not say which file that was.
///
/// The message is written only when it is asked for. A sparse Zarr array stores
/// no file for an empty chunk, and its reads learn that from this error.
#[derive(Debug)]
struct Unopened {
    path: PathBuf,
    why: io::Error,
}

impl std::fmt::Display for Unopened {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.path.display(), self.why)
    }
}

impl std::error::Error for Unopened {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.why)
    }
}

/// A failure to open `path`, which its message names. The kind is kept, since
/// callers tell a missing file by it.
fn at_path(path: &Path, why: io::Error) -> Error {
    Error::Io(io::Error::new(why.kind(), Unopened { path: path.to_path_buf(), why }))
}

/// The file at `path` opened read-only, and its length.
fn open_measured(path: &Path) -> Result<(std::fs::File, u64)> {
    let open = || {
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len();
        Ok((file, len))
    };
    open().map_err(|e| at_path(path, e))
}

/// Open the local file at `path` as the source a reader reads it through.
///
/// The file is read through positioned reads ([`FileSource`]). A mapping
/// would count every page a read touches in the process's resident memory
/// until the mapping goes, so a walk over a whole level would hold the level's
/// compressed bytes on top of its pixels. A positioned read copies only what
/// was asked for, into memory the read frees.
///
/// # Errors
///
/// [`Error::Io`], naming `path`, when the file cannot be opened.
pub fn open_file(path: &Path) -> Result<Arc<dyn Source>> {
    Ok(Arc::new(FileSource::open(path)?))
}

/// Call `f` with the `len` bytes at `offset` of `source`.
///
/// A resident source lends them, and a fetching one hands over the copy it
/// fetched. A local file reads them into a buffer the calling thread keeps for
/// its next call, so a walk over a file's tiles neither allocates nor clears a
/// buffer per tile. A buffer grown past [`SCRATCH_KEEP`] is let go after the
/// call, and a call made from inside `f` reads into a buffer of its own.
///
/// # Errors
///
/// The errors of the read, and whatever `f` returns.
pub fn with_range<R>(source: &dyn Source, offset: u64, len: usize, f: impl FnOnce(&[u8]) -> Result<R>) -> Result<R> {
    thread_local! {
        static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    if source.as_contiguous().is_some() || !source.is_local() {
        return f(&source.range(offset, len)?);
    }
    SCRATCH.with(|cell| {
        let Ok(mut buf) = cell.try_borrow_mut() else {
            return f(&source.range(offset, len)?);
        };
        buf.clear();
        source.read_append(offset, len, &mut buf)?;
        let out = f(&buf);
        if buf.capacity() > SCRATCH_KEEP {
            *buf = Vec::new();
        }
        out
    })
}

/// Call `f` with an empty buffer the calling thread keeps for its next call.
///
/// For bytes a reader gathers from several reads, such as a header followed by
/// the runs a region needs, where [`with_range`] takes one read. A walk then
/// neither allocates nor clears a buffer per tile; on macOS a large buffer
/// allocated and freed per tile maps and unmaps memory each time. A buffer
/// grown past [`SCRATCH_KEEP`] is let go after the call, and a call made from
/// inside `f` gets a buffer of its own.
pub fn with_scratch<R>(f: impl FnOnce(&mut Vec<u8>) -> R) -> R {
    thread_local! {
        static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    SCRATCH.with(|cell| {
        let Ok(mut buf) = cell.try_borrow_mut() else {
            return f(&mut Vec::new());
        };
        buf.clear();
        let out = f(&mut buf);
        if buf.capacity() > SCRATCH_KEEP {
            *buf = Vec::new();
        }
        out
    })
}

/// The largest buffer [`with_range`] and [`with_scratch`] keep on a thread
/// between calls.
///
/// Every decode thread keeps one, so the cap bounds what a walk on all
/// cores holds between tiles. A stored tile or subblock is rarely larger.
pub const SCRATCH_KEEP: usize = 4 << 20;

/// A local file read through positioned reads.
///
/// Readers open local files this way ([`open_file`]). [`Source::range`] returns
/// [`Cow::Owned`], and positioned reads keep it thread-safe without a shared
/// cursor, so concurrent tile reads still work.
pub struct FileSource {
    file: std::fs::File,
    len: u64,
}

impl FileSource {
    /// Open `path` read-only for positioned reads.
    ///
    /// # Errors
    ///
    /// [`Error::Io`], naming `path`, when the file cannot be opened or measured.
    pub fn open(path: &Path) -> Result<Self> {
        let (file, len) = open_measured(path)?;
        Ok(FileSource { file, len })
    }

    /// `pread` at `offset`, filling `buf` completely.
    #[cfg(unix)]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        self.file.read_exact_at(buf, offset)
    }

    /// Windows' positioned read is short-read-prone, so loop until `buf` is
    /// full or the file ends.
    #[cfg(windows)]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        use std::os::windows::fs::FileExt;
        let mut filled = 0;
        while filled < buf.len() {
            match self.file.seek_read(&mut buf[filled..], offset + filled as u64) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "positioned read returned 0 bytes before filling the buffer",
                    ));
                }
                Ok(n) => filled += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// Reject a range that runs past the end before touching the file, so the
    /// error matches the other impls rather than surfacing as a short read.
    fn check_bounds(&self, offset: u64, len: usize) -> Result<()> {
        let end = offset
            .checked_add(len as u64)
            .ok_or_else(|| Error::Parse(format!("offset {offset} + {len} overflows")))?;
        if end > self.len {
            return Err(Error::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("read [{offset}..{end}) past end of file (len {})", self.len),
            )));
        }
        Ok(())
    }
}

impl Source for FileSource {
    fn len(&self) -> u64 {
        self.len
    }

    fn range(&self, offset: u64, len: usize) -> Result<Cow<'_, [u8]>> {
        let mut buf = Vec::new();
        self.read_append(offset, len, &mut buf)?;
        Ok(Cow::Owned(buf))
    }

    fn read_append(&self, offset: u64, len: usize, buf: &mut Vec<u8>) -> Result<()> {
        self.check_bounds(offset, len)?;
        petunia_kernels::io::read_at_append(&self.file, offset, buf, len)?;
        Ok(())
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.check_bounds(offset, buf.len())?;
        if buf.is_empty() {
            return Ok(());
        }
        self.read_exact_at(offset, buf)?;
        Ok(())
    }

    fn is_local(&self) -> bool {
        true
    }
}

/// A table of unsigned integers stored in a [`Source`], such as the tile
/// offsets or byte counts of a TIFF directory.
///
/// Over a local source ([`Source::is_local`]), entries are read from the
/// source when they are first asked for, a block of [`TABLE_BLOCK`] at a time,
/// and kept. An open slide holds none of its tables, and a walk holds the
/// blocks it used, eight bytes an entry. Reading entry by entry instead would
/// cost a system call per lookup, and small reads of one file do not run in
/// parallel, so ten threads looking up offsets would go no faster than one.
/// Over any other source, such as a remote one, the whole table is read when
/// it is built, so that source is read when and as it was before.
#[derive(Clone)]
pub struct OffsetTable {
    len: usize,
    repr: Repr,
}

#[derive(Clone)]
enum Repr {
    /// Read from the source's bytes at each lookup.
    InPlace { source: Arc<dyn Source>, offset: usize, width: u8, big_endian: bool },
    /// Read from the local source a block at a time, at the first lookup in
    /// the block.
    Read(Arc<ReadTable>),
    /// Held in memory.
    Held(Arc<[u64]>),
}

/// Where a table read on demand lives, and the blocks of it read so far. One
/// allocation behind the table, so cloning or holding a table stays small.
struct ReadTable {
    source: Arc<dyn Source>,
    offset: u64,
    width: u8,
    big_endian: bool,
    blocks: Box<[OnceLock<Box<[u64]>>]>,
    load_lock: Mutex<()>,
}

impl OffsetTable {
    /// The `len` entries of `width` bytes (1, 2, 4 or 8) at `offset` of
    /// `source`, in the byte order `big_endian` names.
    ///
    /// # Errors
    ///
    /// [`Error::Parse`] for another width or a table whose size overflows, and
    /// the errors of [`Source::range`] when it runs past the source's end.
    pub fn in_source(source: &Arc<dyn Source>, offset: u64, len: usize, width: u8, big_endian: bool) -> Result<Self> {
        if !matches!(width, 1 | 2 | 4 | 8) {
            return Err(Error::Parse(format!("a table of {width}-byte entries")));
        }
        let bytes = len
            .checked_mul(usize::from(width))
            .ok_or_else(|| Error::Parse(format!("a table of {len} {width}-byte entries overflows")))?;
        if let Some(all) = source.as_contiguous() {
            let (start, _) = checked_span(offset, bytes, all.len() as u64)?;
            return Ok(OffsetTable { len, repr: Repr::InPlace { source: Arc::clone(source), offset: start, width, big_endian } });
        }
        if source.is_local() {
            checked_span(offset, bytes, source.len())?;
            let blocks = (0..len.div_ceil(TABLE_BLOCK)).map(|_| OnceLock::new()).collect();
            let table = ReadTable {
                source: Arc::clone(source),
                offset,
                width,
                big_endian,
                blocks,
                load_lock: Mutex::new(()),
            };
            return Ok(OffsetTable { len, repr: Repr::Read(Arc::new(table)) });
        }
        let raw = source.range(offset, bytes)?;
        Ok(Self::held(raw.chunks_exact(usize::from(width)).map(|b| entry(b, big_endian)).collect()))
    }

    /// A table whose values are already in memory, such as values stored
    /// inline in a directory entry or computed by the reader.
    pub fn held(values: Vec<u64>) -> Self {
        OffsetTable { len: values.len(), repr: Repr::Held(values.into()) }
    }

    /// The number of entries.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the table has no entries.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Entry `i`, or `None` past the end.
    #[inline]
    pub fn get(&self, i: usize) -> Option<u64> {
        if i >= self.len {
            return None;
        }
        match &self.repr {
            Repr::Held(values) => values.get(i).copied(),
            Repr::InPlace { source, offset, width, big_endian } => {
                let w = usize::from(*width);
                let at = offset + i * w;
                source.as_contiguous()?.get(at..at + w).map(|b| entry(b, *big_endian))
            }
            Repr::Read(t) => {
                let ReadTable { source, offset, width, big_endian, blocks, load_lock } = &**t;
                let cell = &blocks[i / TABLE_BLOCK];
                if let Some(block) = cell.get() {
                    return block.get(i % TABLE_BLOCK).copied();
                }
                // Serialize cold block loads so concurrent threads do not stampede
                // redundant reads, while leaving `cell` empty on transient errors.
                let _guard = load_lock.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(block) = cell.get() {
                    return block.get(i % TABLE_BLOCK).copied();
                }
                let first = i / TABLE_BLOCK * TABLE_BLOCK;
                let n = TABLE_BLOCK.min(self.len - first);
                let w = usize::from(*width);
                let mut raw = [0u8; TABLE_BLOCK * 8];
                let slice = &mut raw[..n * w];
                source.read_at(offset + (first * w) as u64, slice).ok()?;
                let values: Box<[u64]> = slice.chunks_exact(w).map(|b| entry(b, *big_endian)).collect();
                let block = cell.get_or_init(|| values);
                block.get(i % TABLE_BLOCK).copied()
            }
        }
    }

    /// Entries `i .. i + n`, read in one call, or `None` when they run past
    /// the end.
    pub fn range(&self, i: usize, n: usize) -> Option<Vec<u64>> {
        if i.checked_add(n)? > self.len {
            return None;
        }
        match &self.repr {
            Repr::Held(values) => Some(values[i..i + n].to_vec()),
            Repr::InPlace { source, offset, width, big_endian } => {
                let w = usize::from(*width);
                let bytes = source.as_contiguous()?.get(offset + i * w..offset + (i + n) * w)?;
                Some(bytes.chunks_exact(w).map(|b| entry(b, *big_endian)).collect())
            }
            Repr::Read(t) => {
                let ReadTable { source, offset, width, big_endian, .. } = &**t;
                let w = usize::from(*width);
                let bytes = source.range(offset + (i * w) as u64, n * w).ok()?;
                Some(bytes.chunks_exact(w).map(|b| entry(b, *big_endian)).collect())
            }
        }
    }

    /// Every entry, in order.
    pub fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        // The bytes are looked up once rather than per entry, since a walk
        // over a whole table is how a reader checks one at open.
        // A table read from a local source is read in one call here.
        let (held, in_place, read) = match &self.repr {
            Repr::Held(values) => (Some(values.iter().copied()), None, None),
            Repr::InPlace { source, offset, width, big_endian } => {
                let w = usize::from(*width);
                let bytes = source.as_contiguous().and_then(|all| all.get(*offset..offset + self.len * w)).unwrap_or(&[]);
                (None, Some(bytes.chunks_exact(w).map(move |b| entry(b, *big_endian))), None)
            }
            Repr::Read(t) => {
                let ReadTable { source, offset, width, big_endian, .. } = &**t;
                let w = usize::from(*width);
                let bytes = source.range(*offset, self.len * w).map(Cow::into_owned).unwrap_or_default();
                let values: Vec<u64> = bytes.chunks_exact(w).map(|b| entry(b, *big_endian)).collect();
                (None, None, Some(values.into_iter()))
            }
        };
        held.into_iter().flatten().chain(in_place.into_iter().flatten()).chain(read.into_iter().flatten())
    }

    /// Whether the entries are held in memory rather than read from the
    /// source at each lookup.
    pub fn is_held(&self) -> bool {
        matches!(self.repr, Repr::Held(_))
    }
}

impl std::fmt::Debug for OffsetTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OffsetTable").field("len", &self.len).field("held", &self.is_held()).finish()
    }
}

/// The entries an [`OffsetTable`] over a local source reads, and then keeps,
/// at its first lookup among them, which hold 8 KiB once decoded.
pub const TABLE_BLOCK: usize = 1024;

/// One table entry from its bytes.
#[inline]
fn entry(b: &[u8], big_endian: bool) -> u64 {
    macro_rules! read {
        ($ty:ty, $n:expr) => {{
            let a: [u8; $n] = b.try_into().expect("entry width");
            if big_endian { <$ty>::from_be_bytes(a) as u64 } else { <$ty>::from_le_bytes(a) as u64 }
        }};
    }
    match b.len() {
        1 => u64::from(b[0]),
        2 => read!(u16, 2),
        4 => read!(u32, 4),
        _ => read!(u64, 8),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BYTES: &[u8] = b"petunia source abstraction test bytes";

    fn temp_file(tag: &str) -> std::path::PathBuf {
        let path =
            std::env::temp_dir().join(format!("petunia-source-{tag}-{}.bin", std::process::id()));
        std::fs::write(&path, BYTES).expect("write temp fixture");
        path
    }

    #[cfg(feature = "mmap")]
    #[test]
    fn a_header_walk_gives_the_bytes_a_read_of_the_source_gives() {
        let bytes: Vec<u8> = (0..300_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        let path = std::env::temp_dir().join(format!("petunia-source-walk-{}.bin", std::process::id()));
        std::fs::write(&path, &bytes).expect("write temp fixture");
        let src = FileSource::open(&path).expect("open");
        // Near strides, far strides, a step back, and reads up to the last
        // byte, with the file to map and without it.
        let mut at = 0u64;
        let mut seed = 7u64;
        let mut asks = vec![(299_990u64, 10usize), (299_992, 8), (100, 70_000), (120, 16), (90, 16)];
        for i in 0..400 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let stride = if i % 50 < 35 { seed >> 52 } else { seed >> 47 };
            at = (at + stride) % 299_000;
            asks.push((at, 8 + (seed >> 60) as usize));
        }
        for with_path in [Some(path.as_path()), None] {
            let mut walk = HeaderWalk::new(&src, with_path);
            for &(at, n) in &asks {
                let mut got = vec![0u8; n];
                walk.read_at(at, &mut got).expect("read");
                assert_eq!(got, bytes[at as usize..at as usize + n], "{n} bytes at {at}");
            }
            let mut past = [0u8; 16];
            assert!(walk.read_at(299_990, &mut past).is_err(), "a read past the end is refused");
            assert!(walk.read_at(299_995, &mut past).is_err(), "and so is a near one after it");
        }
        std::fs::remove_file(&path).ok();
    }

    /// A file that is not there is named in the error, once, whichever way it
    /// was to be opened, and the error is still a missing file.
    #[test]
    fn a_missing_file_is_named_in_the_error() {
        let path = std::env::temp_dir().join(format!("petunia-source-missing-{}.svs", std::process::id()));
        let mut failed = vec![FileSource::open(&path).err(), open_file(&path).err()];
        #[cfg(feature = "mmap")]
        failed.extend([MmapSource::open(&path).err(), MappedWalk::open(&path).err()]);
        for e in failed {
            let Some(Error::Io(e)) = e else { panic!("{e:?}") };
            assert_eq!(e.kind(), io::ErrorKind::NotFound);
            let (text, name) = (e.to_string(), path.display().to_string());
            assert_eq!(text.matches(&name).count(), 1, "{text}");
            assert!(text.len() > name.len() + 2, "the system's own words are kept: {text}");
        }
    }

    #[test]
    fn mem_range_borrows() {
        let src = MemSource::new(BYTES.to_vec());
        let got = src.range(8, 6).expect("range");
        assert!(
            matches!(got, Cow::Borrowed(_)),
            "MemSource must not copy on range()"
        );
        assert_eq!(&*got, b"source");
        assert_eq!(src.len(), BYTES.len() as u64);
        assert!(!src.is_empty());
    }

    #[cfg(feature = "mmap")]
    #[test]
    fn mmap_range_borrows() {
        let path = temp_file("mmap-borrow");
        let src = MmapSource::open(&path).expect("open");
        let got = src.range(8, 6).expect("range");
        // The whole point of `Cow`: an `Owned` here would still be correct,
        // and would silently copy the file on every tile read.
        assert!(
            matches!(got, Cow::Borrowed(_)),
            "MmapSource must stay zero-copy on range()"
        );
        assert_eq!(&*got, b"source");
        assert_eq!(src.len(), BYTES.len() as u64);
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(feature = "mmap")]
    #[test]
    fn mmap_range_points_into_the_mapping() {
        let path = temp_file("mmap-identity");
        let src = MmapSource::open(&path).expect("open");
        let whole = src.as_slice().as_ptr() as usize;
        let got = src.range(4, 4).expect("range");
        assert_eq!(got.as_ptr() as usize, whole + 4, "range() must not copy");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn file_range_owns_and_matches() {
        let path = temp_file("file-owned");
        let src = FileSource::open(&path).expect("open");
        let got = src.range(8, 6).expect("range");
        assert!(matches!(got, Cow::Owned(_)));
        assert_eq!(&*got, b"source");
        assert_eq!(src.len(), BYTES.len() as u64);

        let mut buf = [0u8; 6];
        src.read_at(8, &mut buf).expect("read_at");
        assert_eq!(&buf, b"source");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn with_range_lends_reads_and_nests() {
        let path = temp_file("with-range");
        let file = FileSource::open(&path).expect("open");
        let mem = MemSource::new(BYTES.to_vec());
        for src in [&file as &dyn Source, &mem] {
            let got = with_range(src, 8, 6, |b| Ok(b.to_vec())).expect("read");
            assert_eq!(got, b"source");
            let nested = with_range(src, 0, 7, |outer| {
                let inner = with_range(src, 8, 6, |b| Ok(b.to_vec()))?;
                Ok((outer.to_vec(), inner))
            });
            assert_eq!(nested.expect("nested"), (b"petunia".to_vec(), b"source".to_vec()));
            assert!(with_range(src, BYTES.len() as u64 - 2, 4, |_| Ok(())).is_err(), "past the end");
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn past_eof_is_an_error_not_a_panic() {
        let src = MemSource::new(BYTES.to_vec());
        let err = src.range(BYTES.len() as u64 - 2, 4).expect_err("past eof");
        assert!(matches!(err, Error::Io(_)), "got {err:?}");

        let path = temp_file("file-eof");
        let file = FileSource::open(&path).expect("open");
        assert!(file.range(BYTES.len() as u64 - 2, 4).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn overflowing_range_is_an_error() {
        let src = MemSource::new(BYTES.to_vec());
        assert!(matches!(src.range(u64::MAX - 1, 8), Err(Error::Parse(_))));
    }

    #[test]
    fn empty_range_at_eof_is_ok() {
        let src = MemSource::new(BYTES.to_vec());
        let got = src.range(BYTES.len() as u64, 0).expect("empty range");
        assert!(got.is_empty());
    }

    #[test]
    fn empty_source_reports_empty() {
        let src = MemSource::new(Vec::new());
        assert!(src.is_empty());
        assert_eq!(src.len(), 0);
    }

    #[test]
    fn usable_as_a_trait_object() {
        let src: std::sync::Arc<dyn Source> = std::sync::Arc::new(MemSource::new(BYTES.to_vec()));
        assert_eq!(&*src.range(0, 7).expect("range"), b"petunia");
    }

    /// A local source that counts its reads, and can be made to fail them.
    struct Counting(MemSource, std::sync::atomic::AtomicUsize, std::sync::atomic::AtomicBool);

    impl Source for Counting {
        fn len(&self) -> u64 {
            self.0.len()
        }
        fn range(&self, offset: u64, len: usize) -> Result<Cow<'_, [u8]>> {
            self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if self.2.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(Error::Io(io::Error::other("refused")));
            }
            Ok(Cow::Owned(self.0.range(offset, len)?.into_owned()))
        }
        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
            buf.copy_from_slice(&self.range(offset, buf.len())?);
            Ok(())
        }
        fn is_local(&self) -> bool {
            true
        }
    }

    #[test]
    fn offset_tables_read_a_block_once_and_keep_it() {
        use std::sync::atomic::Ordering;
        let n = TABLE_BLOCK * 2 + 300;
        let bytes: Vec<u8> = (0..n as u32).flat_map(|v| (v * 7 + 1).to_le_bytes()).collect();
        let src = Arc::new(Counting(MemSource::new(bytes), Default::default(), Default::default()));
        let dyn_src: Arc<dyn Source> = src.clone();
        let t = OffsetTable::in_source(&dyn_src, 0, n, 4, false).expect("table");
        assert_eq!(src.1.load(Ordering::Relaxed), 0, "nothing is read at open");
        src.2.store(true, Ordering::Relaxed);
        assert_eq!(t.get(5), None, "a failed read answers nothing");
        src.2.store(false, Ordering::Relaxed);
        assert_eq!(t.get(5), Some(36), "and is tried again, not cached");
        let reads = src.1.load(Ordering::Relaxed);
        for i in [0, 6, TABLE_BLOCK - 1] {
            assert_eq!(t.get(i), Some(i as u64 * 7 + 1));
        }
        assert_eq!(src.1.load(Ordering::Relaxed), reads, "a block is read once");
        for i in (0..n).step_by(97).chain([TABLE_BLOCK, n - 1]) {
            assert_eq!(t.get(i), Some(i as u64 * 7 + 1), "entry {i}");
        }
        assert_eq!(src.1.load(Ordering::Relaxed), reads + 2, "one read for each other block");
        assert_eq!(t.get(n), None);
    }

    #[test]
    fn offset_tables_read_in_place_or_held() {
        let mut bytes = vec![0u8; 3];
        for v in [1u32, 70_000, 0xdead_beef] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for v in [5u16, 600] {
            bytes.extend_from_slice(&v.to_be_bytes());
        }
        let mem: Arc<dyn Source> = Arc::new(MemSource::new(bytes.clone()));
        let t = OffsetTable::in_source(&mem, 3, 3, 4, false).expect("table");
        assert!(!t.is_held(), "a resident source is read in place");
        assert_eq!(t.iter().collect::<Vec<_>>(), vec![1, 70_000, 0xdead_beef]);
        assert_eq!(t.get(3), None);
        let be = OffsetTable::in_source(&mem, 15, 2, 2, true).expect("table");
        assert_eq!(be.iter().collect::<Vec<_>>(), vec![5, 600]);
        assert!(OffsetTable::in_source(&mem, 15, 3, 2, true).is_err(), "past the end");
        assert!(OffsetTable::in_source(&mem, 0, 1, 3, false).is_err(), "width 3");

        let path = std::env::temp_dir().join(format!("petunia-offset-table-{}.bin", std::process::id()));
        std::fs::write(&path, &bytes).expect("write");
        let file: Arc<dyn Source> = Arc::new(FileSource::open(&path).expect("open"));
        let read = OffsetTable::in_source(&file, 3, 3, 4, false).expect("table");
        assert!(!read.is_held(), "a local file is read at its first lookup, not at open");
        assert_eq!(read.iter().collect::<Vec<_>>(), vec![1, 70_000, 0xdead_beef]);
        assert_eq!((read.get(1), read.get(3)), (Some(70_000), None));
        assert_eq!((read.range(1, 2), read.range(2, 2)), (Some(vec![70_000, 0xdead_beef]), None));
        assert_eq!(t.range(0, 3), Some(vec![1, 70_000, 0xdead_beef]));
        assert_eq!(OffsetTable::held(vec![9, 8, 7]).range(1, 2), Some(vec![8, 7]));
        let be = OffsetTable::in_source(&file, 15, 2, 2, true).expect("table");
        assert_eq!(be.iter().collect::<Vec<_>>(), vec![5, 600]);
        assert!(OffsetTable::in_source(&file, 15, 3, 2, true).is_err(), "past the end");
        let _ = std::fs::remove_file(&path);

        /// A source that fetches, as a remote one does.
        struct Fetching(MemSource);
        impl Source for Fetching {
            fn len(&self) -> u64 {
                self.0.len()
            }
            fn range(&self, offset: u64, len: usize) -> Result<Cow<'_, [u8]>> {
                Ok(Cow::Owned(self.0.range(offset, len)?.into_owned()))
            }
        }
        let fetching: Arc<dyn Source> = Arc::new(Fetching(MemSource::new(bytes.clone())));
        let held = OffsetTable::in_source(&fetching, 3, 3, 4, false).expect("table");
        assert!(held.is_held(), "a fetching source is read once, when built");
        assert_eq!(held.iter().collect::<Vec<_>>(), vec![1, 70_000, 0xdead_beef]);
        assert_eq!(OffsetTable::held(vec![9, 8]).iter().collect::<Vec<_>>(), vec![9, 8]);
    }

    #[test]
    fn a_sibling_is_looked_for_in_its_folder_alone() {
        let dir = std::env::temp_dir().join(format!("petunia-sibling-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("set/more")).unwrap();
        for file in ["outside.tif", "set/a b.tif", "set/more/c.tif"] {
            std::fs::write(dir.join(file), b"x").unwrap();
        }
        let set = dir.join("set");
        let found = |name: &str| sibling(&set, name).map(|p| p.strip_prefix(&dir).unwrap().to_path_buf());
        assert_eq!(found("a b.tif").as_deref(), Some(Path::new("set/a b.tif")));
        assert_eq!(found("more/c.tif").as_deref(), Some(Path::new("set/more/c.tif")));
        assert_eq!(found("more\\c.tif").as_deref(), Some(Path::new("set/more/c.tif")));
        for elsewhere in ["C:\\scans\\a b.tif", "/data/scans/a b.tif", "../set/a b.tif"] {
            assert_eq!(found(elsewhere).as_deref(), Some(Path::new("set/a b.tif")), "{elsewhere}");
        }
        for none in ["../outside.tif", "outside.tif", "more", "", ".", "..", "/"] {
            assert_eq!(found(none), None, "{none:?}");
        }
        assert_eq!(sibling(&set, dir.join("outside.tif").to_str().unwrap()), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The rules of a system with drives hold whatever system the test is on,
    /// and those of the system it is on agree with its own idea of a path.
    #[test]
    fn a_name_stays_within_its_folder_on_every_system() {
        for (name, unix, windows) in [
            ("a b.tif", true, true),
            ("more/c.tif", true, true),
            ("more//./c.tif", true, true),
            (r"more\c.tif", true, true),
            ("more/", true, true),
            ("", false, false),
            (".", false, false),
            ("./a.tif", false, false),
            ("..", false, false),
            ("more/../../a.tif", false, false),
            ("/a.tif", false, false),
            (r"..\a.tif", true, false),
            (r"more\..\..\a.tif", true, false),
            (r"\a.tif", true, false),
            (r"\\host\share\a.tif", true, false),
            (r"\\?\C:\a.tif", true, false),
            (r"C:\a.tif", true, false),
            ("C:a.tif", true, false),
            ("c:", true, false),
            // No drive has two letters or a digit for a name.
            ("ab:c.tif", true, true),
            ("1:c.tif", true, true),
        ] {
            assert_eq!(stays_within(name, false), unix, "{name}");
            assert_eq!(stays_within(name, true), windows, "{name} on a system with drives");
            let mut parts = Path::new(name).components().peekable();
            let own = parts.peek().is_some() && parts.all(|part| matches!(part, std::path::Component::Normal(_)));
            assert_eq!(stays_within(name, cfg!(windows)), own, "{name} on this system");
        }
    }

    #[test]
    fn a_file_name_holds_no_folder_and_no_drive() {
        for name in ["Data0001.dat", "a b.tif", "a.b", "...", "ab:c.tif"] {
            assert!(is_file_name_on(name, false) && is_file_name_on(name, true), "{name}");
        }
        for name in ["", ".", "..", "/", "a/", "a/b.tif", r"a\b.tif", r"\\host\share\b.tif", "/b.tif"] {
            assert!(!is_file_name_on(name, false) && !is_file_name_on(name, true), "{name}");
        }
        assert!(is_file_name_on("C:b.tif", false) && !is_file_name_on("C:b.tif", true));
        assert_eq!(is_file_name("C:b.tif"), !cfg!(windows));
    }
}
