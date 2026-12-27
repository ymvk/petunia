// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! `.ozx` (zipped OME-Zarr) storage backend.
//!
//! OME-NGFF RFC-9 standardises packaging an OME-Zarr hierarchy inside a ZIP
//! archive with a `.ozx` extension. The RFC sets five constraints.
//!
//! - The ZIP root coincides with the OME-Zarr root, so the root-level
//!   `zarr.json` sits at the top of the archive.
//! - ZIP-level compression SHOULD be disabled, since Zarr codecs have already
//!   compressed the chunks.
//! - The sharding codec SHOULD be used to keep the central directory small.
//! - ZIP64 SHOULD be used unconditionally, the spec defaulting to modern
//!   tooling.
//! - The archive comment MAY carry the `jsonFirst` hint, an `ome` object whose
//!   `zipFile.centralDirectory.jsonFirst` is `true`, signalling that
//!   `zarr.json` files are at the front of the directory and the rest of it
//!   can be skipped during metadata-only scans.
//!
//! # Reading through a [`Source`]
//!
//! [`OzxStore`] never touches a file directly. It asks a [`Source`] for byte
//! ranges, so one parser serves a local file and a remote object alike.
//! That is what makes `.ozx` the best remote shape here, being one file,
//! range-addressable, with a central directory that answers every key lookup
//! without a per-key request.
//!
//! Opening reads the archive back to front. The trailing 64 KiB, the most an
//! archive comment can push the record back, locates the end-of-central-
//! directory record; that gives the directory's extent; and the directory is
//! pulled in 256 KiB windows as the walk advances. Nothing else
//! is read, so opening a large archive costs a handful of ranged reads rather
//! than a download.
//!
//! One cost is not obvious. Resolving an entry's data offset needs its local
//! file header, and those sit next to the payloads, scattered through the
//! archive rather than clustered like the directory. The header-skip probe
//! keeps that from being one read per entry. Once five entries agree on their
//! header geometry, the rest are computed from the central
//! directory alone. Any archive whose writer uses a constant extra field then
//! costs a few small reads in total, however many entries it holds.
//!
//! # Stored and deflated entries
//!
//! A stored entry's compressed bytes are its uncompressed bytes. A local file
//! reads just the byte ranges the zarr layer asks of a stored entry, which
//! for a sharded array is the chunks a read needs rather than the whole
//! shard. Over a resident source the read path stays zero-copy all the way
//! out to the caller. [`Source::range`] hands back a borrow for this crate's
//! own reads, and the zarr layer, which demands owned bytes, gets a refcount
//! on the source instead of a copy of the chunk. A
//! deflated entry is inflated into owned bytes on each read.
//! The RFC recommends against deflate and the writer here never emits it, but
//! ordinary zip tooling does, and rejecting those archives buys nothing once
//! the return type is a [`Cow`].
//!
//! A partial read of a deflated entry inflates the whole entry, because a
//! deflate stream cannot be entered part-way. Several ranges out of one entry
//! share a single inflate, so the sharding codec's many partial reads of one
//! shard cost one; what is still wasteful is *revisiting* a shard, which
//! re-inflates it. Nothing written here is in that shape, and the fix would be
//! a small cache of inflated entries rather than a different read path.
//!
//! # Checksums
//!
//! The directory holds the CRC-32 of each entry's value. Every read that has
//! the whole value checks it. That covers metadata documents, chunks that are
//! entries of their own, and anything from a deflated entry. A range of a
//! stored entry, as of the inner chunks of a shard, cannot be checked against
//! it. A shard's index and chunks have checksums of their own where they were
//! written with the `crc32c` codec.
//!
//! Both the ZIP64 end-of-central-directory record and its locator are
//! recognised, which archives whose directory size, offset or entry count
//! overflows the original 32-bit fields require. The scanner falls back to the
//! classic 22-byte record when those fields are not sentinel values.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, RwLock};

use petunia_core::Source;
use petunia_core::source::open_file;

use crate::error::Error;

/// Thread-safe view of a `.ozx` archive.
///
/// A [`petunia_zarr::Store`], so the rest of petunia-ome-zarr reads it through
/// the same levels as a directory-backed Zarr store.
pub struct OzxStore {
    src: Arc<dyn Source>,
    /// Eager + lazy CD walk state.
    ///
    /// The `RwLock` lets concurrent reads share the cached
    /// entry map; only the first chunk-key lookup that triggers the lazy phase
    /// holds the write lock.
    state: RwLock<ParseState>,
}

/// The location of one entry's bytes and the way they are stored.
#[derive(Clone, Copy)]
struct Entry {
    /// Absolute file offset of the payload, past its local file header.
    offset: u64,
    /// Bytes as they sit in the archive, the deflated length for a DEFLATE
    /// entry and the same as `size` for a STORED one.
    stored: u64,
    /// Bytes the key's value has once decompressed.
    size: u64,
    /// The CRC-32 of the key's value.
    crc: u32,
    /// Compression method 8 (DEFLATE) rather than 0 (STORED).
    deflated: bool,
}

impl Entry {
    /// `value` held to the CRC-32 the directory gives for `key`.
    fn check<T: AsRef<[u8]>>(&self, key: &str, value: T) -> Result<T, Error> {
        let crc = petunia_zarr::crc::crc32(value.as_ref());
        if crc != self.crc {
            return Err(Error::InvalidFormat(format!("ozx: the CRC-32 of {key:?} is {crc:#010x}, directory says {:#010x}", self.crc)));
        }
        Ok(value)
    }
}

/// Resolved entry table plus the walker that drives the lazy phase.
///
/// Splitting these into a single struct keeps the lock scope tight.
struct ParseState {
    /// Resolved Zarr-key -> [`Entry`] map.
    ///
    /// Populated eagerly with `zarr.json` entries when the archive declares
    /// `jsonFirst`; lazily augmented with chunk entries on first miss. For
    /// non-jsonFirst archives the map is fully populated at open time and
    /// `walker` is `None`.
    entries: HashMap<String, Entry>,
    /// `Some(walker)` while there are still CD entries to consume.
    ///
    /// `None` once the CD has been fully walked (either at open time for
    /// non-jsonFirst archives, or on the first lookup miss after open for
    /// jsonFirst archives).
    ///
    /// Boxed: it is there only until the walk ends, and the store is no
    /// larger for carrying it.
    walker: Option<Box<CdWalker>>,
}

/// Resumable position inside the central directory.
///
/// Carries the LFH-skip probe state across the eager/lazy phase boundary so the
/// optimisation continues to apply during the lazy walk without re-running the
/// probe, and carries the fetched directory window so the lazy phase resumes
/// without re-reading what the eager phase already has.
struct CdWalker {
    /// Absolute file offset of the next central-directory file header.
    pos: u64,
    /// Absolute file offset one past the last central-directory byte.
    cd_end: u64,
    remaining: u64,
    probed: usize,
    probed_lfh_extra: Option<usize>,
    trust_cdfh: bool,
    /// Bytes between one entry's data and the next entry's local header, as
    /// the probed entries had them (0 without data descriptors). `None`
    /// until two probed entries in a row have shown one.
    gap: Option<u64>,
    /// The entry before the one being resolved: what a computed offset is
    /// checked against, and what is read again when the check fails.
    prev: Option<PrevEntry>,
    /// Absolute file offset of the central directory's first header, where
    /// the last entry's data (and gap) must end.
    cd_start: u64,
    cd: CdWindow,
}

/// The last entry a walk resolved.
struct PrevEntry {
    name: String,
    /// Its local header's offset.
    lfh: u64,
    /// One past its data.
    end: u64,
    /// Whether its data offset was computed from the directory, not read.
    computed: bool,
}

impl OzxStore {
    /// Open a local `.ozx` file and parse its central directory.
    ///
    /// A convenience over [`OzxStore::from_source`] with the file read through
    /// positioned reads; see there for what parsing the central directory
    /// reads.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] if the file cannot be opened,
    /// [`Error::InvalidFormat`] if it is not a well-formed ZIP archive.
    pub fn open(path: &Path) -> Result<Self, Error> {
        let src = open_file(path).map_err(|e| {
            Error::Io(std::io::Error::other(format!(
                "ozx open {}: {e}",
                path.display()
            )))
        })?;
        Self::from_source(src)
    }

    /// Open a `.ozx` archive over any [`Source`], be it a local file, an
    /// HTTP range source, or bytes already in memory.
    ///
    /// When the archive's EOCD comment declares `jsonFirst: true` (per
    /// OME-NGFF RFC-9), only the front of the central directory (`zarr.json`
    /// entries and directory placeholders) is walked eagerly; the remainder is
    /// parsed lazily on the first chunk-key lookup. Otherwise the whole CD is
    /// walked up front.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] when the bytes are not a well-formed ZIP
    /// archive, or when a range read fails.
    pub fn from_source(src: Arc<dyn Source>) -> Result<Self, Error> {
        let state = open_state(src.as_ref()).map_err(Error::InvalidFormat)?;
        Ok(Self {
            src,
            state: RwLock::new(state),
        })
    }

    /// Open a `.ozx` archive addressed by URL - `http(s)`, `s3`, `gs`,
    /// `azure`, `webdav(s)`, `ftp(s)`, or `file`.
    ///
    /// # Errors
    ///
    /// As [`OzxStore::from_source`], plus [`Error::UnsupportedFormat`] for an
    /// unknown scheme and [`Error::Io`] when the object can't be reached.
    #[cfg(feature = "remote")]
    pub fn open_url(url: &str) -> Result<Self, Error> {
        Self::open_url_with(url, &petunia_remote::options::RemoteOptions::default())
    }

    /// [`OzxStore::open_url`] with explicit credentials / retry / timeouts.
    ///
    /// # Errors
    ///
    /// As [`OzxStore::open_url`].
    #[cfg(feature = "remote")]
    pub fn open_url_with(
        url: &str,
        opts: &petunia_remote::options::RemoteOptions,
    ) -> Result<Self, Error> {
        let src = petunia_remote::HttpRangeSource::open_with(url, opts)?;
        Self::from_source(Arc::new(src))
    }

    /// Number of entries currently resolved in the cache.
    ///
    /// With a jsonFirst archive this initially counts only zarr.json entries;
    /// growing to the full archive once the lazy walk has been triggered.
    #[allow(dead_code)]
    pub fn entry_count(&self) -> usize {
        self.state
            .read()
            .expect("ozx state lock poisoned")
            .entries
            .len()
    }

    /// Whether the archive is a local file, whose entries a read lends
    /// straight from the file, rather than a remote object.
    pub(crate) fn is_local(&self) -> bool {
        self.src.is_local()
    }

    /// Look up an entry, advancing the lazy walker on the first miss when one
    /// is still pending.
    ///
    /// Returns `Ok(None)` only after the CD is fully walked and the key is
    /// confirmed absent.
    ///
    /// # Errors
    ///
    /// When the walk cannot go on, for a directory that does not parse or a
    /// read that fails. A key not yet reached is then neither present nor
    /// absent, and reporting it absent would have a reader fill the chunk
    /// with the array's fill value: a blank tile where there are pixels. The
    /// walk stays where it stopped, so a later lookup tries again, which a
    /// read that failed in passing then gets through.
    fn entry(&self, key: &str) -> Result<Option<Entry>, Error> {
        {
            let s = self.state.read().expect("ozx state lock poisoned");
            if let Some(&e) = s.entries.get(key) {
                return Ok(Some(e));
            }
            if s.walker.is_none() {
                return Ok(None);
            }
        }
        // Promote to a write lock and finish the walk. Re-check the map first
        // - a concurrent reader may have already completed the walk while we
        // waited on the lock.
        let mut s = self.state.write().expect("ozx state lock poisoned");
        if let Some(&e) = s.entries.get(key) {
            return Ok(Some(e));
        }
        if let Some(mut walker) = s.walker.take() {
            loop {
                match parse_cd_step(self.src.as_ref(), &mut walker, &mut s.entries, false) {
                    Ok(StepResult::Advanced) => continue,
                    Ok(StepResult::Done) => break,
                    Ok(StepResult::Pause) => {
                        debug_assert!(false, "Pause only returned in metadata-only mode");
                        break;
                    }
                    Err(e) => {
                        s.walker = Some(walker);
                        if let Some(&found) = s.entries.get(key) {
                            return Ok(Some(found));
                        }
                        return Err(Error::InvalidFormat(format!(
                            "{e} (the central directory could not be read to its end, so {key:?} \
                             is neither found nor known to be absent)"
                        )));
                    }
                }
            }
        }
        Ok(s.entries.get(key).copied())
    }

    /// Every key in the archive, sorted.
    ///
    /// Forces the lazy central-directory walk to completion first. A
    /// `jsonFirst` archive resolves only its metadata entries at open, so
    /// listing before that finishes would report a fraction of the archive as
    /// if it were all of it. `ls` is the one caller that wants the whole
    /// directory, so it pays for it explicitly.
    ///
    /// # Errors
    ///
    /// When the central directory cannot be read to its end: a listing of the
    /// part before would pass for the whole archive.
    pub fn keys(&self) -> Result<Vec<String>, Error> {
        // A lookup that must miss drives the walker to the end; the key is
        // chosen to be one no Zarr store can contain.
        self.entry("\u{0}petunia::force-full-walk")?;
        let s = self.state.read().expect("ozx state lock poisoned");
        let mut keys: Vec<String> = s.entries.keys().cloned().collect();
        keys.sort();
        Ok(keys)
    }

    /// Whether the archive holds `key`.
    ///
    /// Drives the lazy central-directory walk as far as it has to, so a miss on
    /// a `jsonFirst` archive is a real miss rather than a not-yet-walked one.
    ///
    /// # Errors
    ///
    /// When the key is not among the entries read and the central directory
    /// cannot be read to its end.
    pub fn contains_key(&self, key: &str) -> Result<bool, Error> {
        Ok(self.entry(key)?.is_some())
    }

    /// The whole of one entry, or `None` when the archive has no such key.
    ///
    /// Owned, and the whole entry rather than a range, which is what a metadata
    /// reader wants. It reads documents, where the chunk path reads ranges and
    /// borrows.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] if the range read fails, and [`Error::Decode`] or
    /// [`Error::InvalidFormat`] if a DEFLATE entry does not inflate, or the
    /// value has not the length or the CRC-32 its directory record claims.
    pub fn read_key(&self, key: &str) -> Result<Option<Vec<u8>>, Error> {
        Ok(self.entry_bytes(key)?.map(|b| b.to_vec()))
    }

    /// The bytes of an entry, decompressed if the archive stored them that way.
    ///
    /// `Ok(None)` when the key isn't in the directory.
    ///
    /// A STORED entry over a borrowing source is returned as
    /// [`Cow::Borrowed`], which is what keeps a local `.ozx` read as cheap as
    /// a directory-backed one.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] if the range read fails, and [`Error::Decode`] or
    /// [`Error::InvalidFormat`] if a DEFLATE entry does not inflate, or the
    /// value has not the length or the CRC-32 its directory record claims.
    fn entry_bytes(&self, key: &str) -> Result<Option<Cow<'_, [u8]>>, Error> {
        let Some(e) = self.entry(key)? else {
            return Ok(None);
        };
        let stored = usize::try_from(e.stored)
            .map_err(|_| Error::Parse(format!("ozx: entry {key:?} is larger than usize")))?;
        let raw = self.src.range(e.offset, stored)?;
        if !e.deflated {
            return e.check(key, raw).map(Some);
        }
        // Sized by the directory's word, which the decode holds to what
        // `stored` bytes of DEFLATE can make.
        let size = usize::try_from(e.size)
            .map_err(|_| Error::Parse(format!("ozx: entry {key:?} is larger than usize")))?;
        let out = petunia_codec::deflate::inflate_raw_sized(&raw, size)?;
        // The directory says how long the value is, and the zarr layer sizes
        // its reads from `size`; a stream that inflates to something else is
        // a corrupt archive, not a short read to paper over.
        if out.len() as u64 != e.size {
            return Err(Error::InvalidFormat(format!(
                "ozx: DEFLATE entry {key:?} inflated to {} bytes, directory says {}",
                out.len(),
                e.size
            )));
        }
        Ok(Some(Cow::Owned(e.check(key, out)?)))
    }
}

impl petunia_zarr::Store for OzxStore {
    fn get(&self, key: &str) -> Result<Option<Vec<u8>>, Error> {
        Ok(self.entry_bytes(key)?.map(Cow::into_owned))
    }

    fn size(&self, key: &str) -> Result<Option<u64>, Error> {
        // The value's length, which for a DEFLATE entry is not what the
        // archive holds.
        Ok(self.entry(key)?.map(|e| e.size))
    }

    /// A STORED entry lends its bytes straight from the archive, a range of a
    /// shard reading only that range; a DEFLATE entry inflates whole first.
    /// A value read whole is checked against its CRC-32.
    fn read(
        &self,
        key: &str,
        range: Option<(u64, u64)>,
        f: &mut dyn FnMut(&[u8]) -> Result<(), Error>,
    ) -> Result<bool, Error> {
        let Some(e) = self.entry(key)? else {
            return Ok(false);
        };
        if !e.deflated {
            let (start, len) = range.unwrap_or((0, e.stored));
            if start.checked_add(len).is_none_or(|end| end > e.stored) {
                return Err(Error::InvalidFormat(format!(
                    "ozx: bytes {start}..+{len} of {key:?} run past its {} bytes",
                    e.stored
                )));
            }
            let n = usize::try_from(len).map_err(|_| Error::Parse(format!("ozx: {len} bytes of {key:?}")))?;
            let whole = len == e.stored;
            petunia_core::source::with_range(self.src.as_ref(), e.offset + start, n, |b| f(if whole { e.check(key, b)? } else { b }))?;
            return Ok(true);
        }
        let Some(v) = self.entry_bytes(key)? else {
            return Ok(false);
        };
        f(petunia_zarr::store::slice(&v, range, key)?)?;
        Ok(true)
    }
}


// ----------------------------- ZIP parsing ------------------------------
//
// PKZIP / APPNOTE 6.3.10 record signatures and field layout. We scan the
// trailing 64 KiB of the file backwards for the EOCD signature; if any of
// EOCD's 32-bit size / offset / count fields are 0xFFFFFFFF (or 0xFFFF for the
// entry count), we look for the ZIP64 EOCD locator immediately preceding the
// EOCD and use the larger ZIP64 EOCD record it points to.
//
// The central directory itself is a sequence of file headers; for each entry
// we resolve the local-file-header offset, read the LFH (signature
// `PK\x03\x04`), and use its filename / extra-field lengths to compute the
// data offset. The stored content is `compressed_size` bytes, which equals
// `uncompressed_size` for STORED.

const SIG_LFH: u32 = 0x0403_4b50;
const SIG_CDFH: u32 = 0x0201_4b50;
const SIG_EOCD: u32 = 0x0605_4b50;
const SIG_EOCD64_LOCATOR: u32 = 0x0706_4b50;
const SIG_EOCD64: u32 = 0x0606_4b50;

/// Compression method 0, where the payload is the value.
const METHOD_STORED: u16 = 0;
/// Compression method 8, raw DEFLATE with no zlib header.
const METHOD_DEFLATE: u16 = 8;

/// `PK\x06\x06` ZIP64 end-of-central-directory record fixed prefix length,
/// before the variable-length comment.
const EOCD64_FIXED_LEN: usize = 56;

/// EOCD record fixed prefix size (no comment).
const EOCD_FIXED_LEN: usize = 22;

/// How far back from EOF the EOCD record can start, being the fixed record
/// plus the longest archive comment a 16-bit length field can describe.
const EOCD_SEARCH_LEN: usize = 65_535 + EOCD_FIXED_LEN;

/// First guess at how far back the EOCD is.
///
/// Comfortably past any real archive comment (RFC-9's `jsonFirst` blob is 75
/// bytes) and one page on every target.
const EOCD_PROBE_LEN: usize = 4096;

/// The span of the central directory pulled per read.
///
/// Sized to match `petunia-remote`'s coalescing block, so one window is one
/// request over the network and one `memcpy` over a local mapping. Windows
/// rather than the whole directory because a non-sharded archive's CD can run
/// to hundreds of megabytes, and a metadata-only open must not pay for the
/// part it will never walk.
const CD_WINDOW: usize = 256 * 1024;

fn read_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}
fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}
fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

/// A run of archive bytes held in memory, tagged with where it came from.
///
/// Both the EOCD search window and the central-directory walk are "a slice of
/// the file at a known absolute offset", and both have to answer
/// `get(absolute offset)`. The ZIP format addresses everything absolutely, so
/// a buffer that forgot its base would silently mis-index.
struct Span {
    base: u64,
    bytes: Vec<u8>,
}

impl Span {
    /// The bytes at absolute offset `off`, if this span holds all of them.
    fn get(&self, off: u64, len: usize) -> Option<&[u8]> {
        let start = usize::try_from(off.checked_sub(self.base)?).ok()?;
        self.bytes.get(start..start.checked_add(len)?)
    }

    /// Guarantee `[off, off + len)` is resident, refetching from `off` when it
    /// is not.
    ///
    /// Reads never run past `limit`, so a header claiming a length the central
    /// directory cannot hold is an error rather than an over-read.
    fn ensure(&mut self, src: &dyn Source, limit: u64, off: u64, len: usize) -> Result<(), String> {
        if self.get(off, len).is_some() {
            return Ok(());
        }
        let need = off
            .checked_add(len as u64)
            .ok_or_else(|| "ozx: central directory offset overflows".to_string())?;
        let stop = need.max(off.saturating_add(CD_WINDOW as u64)).min(limit);
        if stop < need {
            return Err("ozx: central directory entry runs past CD end".into());
        }
        let take = usize::try_from(stop - off)
            .map_err(|_| "ozx: central directory window overflows usize".to_string())?;
        let bytes = src
            .range(off, take)
            .map_err(|e| format!("ozx: reading the central directory at {off}: {e}"))?;
        self.base = off;
        self.bytes = bytes.into_owned();
        Ok(())
    }
}

/// The trailing bytes of the archive, where the EOCD records live.
type Tail = Span;

/// Read enough of the archive's end to find the EOCD, and its position.
///
/// Two attempts, small first. An EOCD sits in the last 22 bytes unless the
/// archive carries a comment, and real comments are tens of bytes, RFC-9's
/// `jsonFirst` blob being 75, so [`EOCD_PROBE_LEN`] answers every archive
/// anyone writes while touching one page of the mapping. Only a long comment
/// falls back to the full [`EOCD_SEARCH_LEN`] window that the 16-bit
/// comment-length field allows.
///
/// The small first read is what keeps the local path cheap. The maximal window
/// means faulting in 64 KiB at the far end of a mapping nothing else has
/// touched, where 4 KiB is a fraction of that against a directory parse
/// measured in microseconds. Remotely it costs the same either way, because
/// `petunia-remote` widens any read below its block size to the same block, so
/// both probes are one request.
fn read_eocd_span(src: &dyn Source) -> Result<(Tail, u64), String> {
    let total = src.len();
    if total < EOCD_FIXED_LEN as u64 {
        return Err("ozx: file shorter than minimum ZIP EOCD".into());
    }
    let mut last = String::new();
    for probe in [EOCD_PROBE_LEN, EOCD_SEARCH_LEN] {
        let want = (probe as u64).min(total);
        let base = total - want;
        let bytes = src
            .range(base, want as usize)
            .map_err(|e| format!("ozx: reading the archive tail: {e}"))?
            .into_owned();
        let tail = Span { base, bytes };
        match find_eocd(&tail, total) {
            Ok(pos) => return Ok((tail, pos)),
            Err(e) => last = e,
        }
        if want == total {
            break;
        }
    }
    Err(last)
}

/// Bytes at `off`, from the tail window when it covers them and from the source
/// otherwise.
///
/// The EOCD64 record is the only thing that can legitimately sit outside the
/// window.
fn near_end<'a>(
    src: &'a dyn Source,
    tail: &'a Tail,
    off: u64,
    len: usize,
) -> Result<Cow<'a, [u8]>, String> {
    if let Some(b) = tail.get(off, len) {
        return Ok(Cow::Borrowed(b));
    }
    src.range(off, len)
        .map_err(|e| format!("ozx: read of {len} bytes at {off}: {e}"))
}

/// The slice of the central directory currently in hand, refilled as the walk
/// advances.
type CdWindow = Span;

/// Outcome of parsing one CDFH entry.
///
/// `Pause` is only returned in metadata-only mode when the parser hits a
/// chunk-like entry, and the walker is left positioned at the chunk's CDFH so
/// the lazy phase can resume from there.
enum StepResult {
    Advanced,
    Pause,
    Done,
}

/// How many entries must agree on their local-file-header geometry before the
/// rest are computed from the central directory alone.
///
/// See the module docs.
const PROBE_THRESHOLD: usize = 5;

/// Build a fresh `ParseState` for a freshly-opened archive.
///
/// When the archive's EOCD comment declares `jsonFirst: true`, the eager walk
/// stops at the first chunk-like entry and the remainder is left for the lazy
/// phase.
fn open_state(src: &dyn Source) -> Result<ParseState, String> {
    let (tail, eocd_pos) = read_eocd_span(src)?;
    let (cd_offset, cd_end, total_entries) = locate_central_directory(src, &tail, eocd_pos)?;
    let json_first = read_json_first_hint(&tail, eocd_pos);
    let mut walker = CdWalker {
        pos: cd_offset,
        cd_end,
        remaining: total_entries,
        probed: 0,
        probed_lfh_extra: None,
        trust_cdfh: false,
        gap: None,
        prev: None,
        cd_start: cd_offset,
        cd: Span {
            base: 0,
            bytes: Vec::new(),
        },
    };
    // For non-jsonFirst archives we'll fully populate. For jsonFirst archives
    // the eager phase walks just the metadata prefix, so start with a
    // conservative capacity rather than the full entry count (which can be in
    // the millions for sharded archives without a metadata-only hint).
    let initial_capacity = if json_first {
        64
    } else {
        total_entries.min(1_048_576) as usize
    };
    let mut entries: HashMap<String, Entry> = HashMap::with_capacity(initial_capacity);
    let metadata_only = json_first;
    while let StepResult::Advanced = parse_cd_step(src, &mut walker, &mut entries, metadata_only)? {
    }
    let walker = if walker.remaining == 0 {
        None
    } else {
        Some(Box::new(walker))
    };
    Ok(ParseState { entries, walker })
}

/// Locate the central directory, resolving ZIP64 EOCD when any 32-bit field is
/// the sentinel.
///
/// Returns `(cd_offset, cd_end, total_entries)`.
fn locate_central_directory(
    src: &dyn Source,
    tail: &Tail,
    eocd_pos: u64,
) -> Result<(u64, u64, u64), String> {
    let total = src.len();
    let eocd = tail
        .get(eocd_pos, EOCD_FIXED_LEN)
        .ok_or_else(|| "ozx: EOCD outside the tail window".to_string())?;
    let mut total_entries = read_u16(eocd, 10) as u64;
    let mut cd_size = read_u32(eocd, 12) as u64;
    let mut cd_offset = read_u32(eocd, 16) as u64;
    let zip64_threshold_u16 = 0xFFFF;
    let zip64_threshold_u32 = 0xFFFF_FFFF;
    let needs_zip64 = total_entries == zip64_threshold_u16
        || cd_size == zip64_threshold_u32
        || cd_offset == zip64_threshold_u32;
    if needs_zip64 {
        match find_eocd64(src, tail, eocd_pos)? {
            Some(off) => {
                if off + EOCD64_FIXED_LEN as u64 > total {
                    return Err("ozx: EOCD64 truncated".into());
                }
                let rec = near_end(src, tail, off, EOCD64_FIXED_LEN)?;
                total_entries = read_u64(&rec, 32);
                cd_size = read_u64(&rec, 40);
                cd_offset = read_u64(&rec, 48);
            }
            None => {
                return Err("ozx: 32-bit EOCD has sentinel value but no ZIP64 \
                     locator/EOCD64 found"
                    .into());
            }
        }
    }
    let cd_end = cd_offset
        .checked_add(cd_size)
        .ok_or_else(|| "ozx: central directory bounds overflow".to_string())?;
    if cd_end > total {
        return Err(format!(
            "ozx: central directory [{cd_offset}..{cd_end}) past EOF ({total})"
        ));
    }
    Ok((cd_offset, cd_end, total_entries))
}

/// Locate the End-of-Central-Directory record by scanning backwards from the
/// file end.
///
/// The comment is at most 65535 bytes, so the search window is the tail read at
/// open.
fn find_eocd(tail: &Tail, total: u64) -> Result<u64, String> {
    let n = tail.bytes.len();
    if n < EOCD_FIXED_LEN {
        return Err("ozx: file shorter than minimum ZIP EOCD".into());
    }
    // Scan backwards from the latest possible EOCD position.
    let mut i = n - EOCD_FIXED_LEN;
    loop {
        if read_u32(&tail.bytes, i) == SIG_EOCD {
            // Validate that the comment length matches what's left in the file
            // after the fixed prefix. Mismatches mean we hit a false-positive
            // 0x06054b50 inside the archive comment (unlikely but possible).
            let comment_len = read_u16(&tail.bytes, i + 20) as usize;
            if tail.base + (i + EOCD_FIXED_LEN + comment_len) as u64 == total {
                return Ok(tail.base + i as u64);
            }
        }
        if i == 0 {
            return Err("ozx: no EOCD signature found".into());
        }
        i -= 1;
    }
}

/// Locate the ZIP64 EOCD record.
///
/// The locator (`PK\x06\x07`) sits immediately before the regular EOCD; it
/// points at the ZIP64 EOCD record (`PK\x06\x06`) which can sit anywhere
/// earlier.
fn find_eocd64(src: &dyn Source, tail: &Tail, eocd_pos: u64) -> Result<Option<u64>, String> {
    // ZIP64 locator is 20 bytes immediately before the EOCD.
    if eocd_pos < 20 {
        return Ok(None);
    }
    let loc_at = eocd_pos - 20;
    let loc = near_end(src, tail, loc_at, 20)?;
    if read_u32(&loc, 0) != SIG_EOCD64_LOCATOR {
        return Ok(None);
    }
    let eocd64_off = read_u64(&loc, 8);
    if eocd64_off.saturating_add(4) > src.len() {
        return Err("ozx: ZIP64 locator points to invalid EOCD64".into());
    }
    let sig = near_end(src, tail, eocd64_off, 4)?;
    if read_u32(&sig, 0) != SIG_EOCD64 {
        return Err("ozx: ZIP64 locator points to invalid EOCD64".into());
    }
    Ok(Some(eocd64_off))
}

/// Treat an entry as Zarr metadata if it's the root or a nested `zarr.json`.
///
/// The OME-NGFF RFC-9 jsonFirst hint guarantees all such entries are clustered
/// at the front of the central directory, so the eager walk can stop on the
/// first non-metadata non-placeholder entry without missing any metadata.
fn is_metadata_key(name: &str) -> bool {
    name == "zarr.json" || name.ends_with("/zarr.json")
}

/// Parse the EOCD archive comment as JSON and check whether the OME-NGFF
/// jsonFirst hint is set.
///
/// Any parse failure or absent hint returns `false`, so callers fall back to a
/// full eager walk, which is always correct.
fn read_json_first_hint(tail: &Tail, eocd_pos: u64) -> bool {
    let Some(eocd) = tail.get(eocd_pos, EOCD_FIXED_LEN) else {
        return false;
    };
    let comment_len = read_u16(eocd, 20) as usize;
    if comment_len == 0 {
        return false;
    }
    let Some(comment) = tail.get(eocd_pos + EOCD_FIXED_LEN as u64, comment_len) else {
        return false;
    };
    let v: serde_json::Value = match serde_json::from_slice(comment) {
        Ok(v) => v,
        Err(_) => return false,
    };
    v.pointer("/ome/zipFile/centralDirectory/jsonFirst")
        .and_then(|x| x.as_bool())
        .unwrap_or(false)
}

/// The fields one central-directory file header carries, lifted out of the
/// window so the borrow ends before the walker is mutated.
struct CdHeader {
    name: String,
    method: u16,
    crc: u32,
    compressed_size: u64,
    uncompressed_size: u64,
    local_header_offset: u64,
    name_len: usize,
    /// Absolute file offset of the next header.
    next: u64,
}

/// Process a single CDFH entry, which means a bounds check, ZIP64-aware size
/// and offset resolution, an optional LFH probe or trust-path data offset
/// resolution, then an insert into `map`.
///
/// Returns `Pause` (only in `metadata_only` mode when a chunk entry is reached,
/// leaving the walker positioned at that CDFH), `Done` (no remaining entries),
/// or `Advanced` (entry consumed, walker advanced).
///
/// Splitting the per-entry work out of a `for` loop is what lets open / lazy
/// walks share the same parser without duplicating the ZIP64 + LFH probe
/// logic, and what keeps the LFH-skip probe state coherent across the
/// eager/lazy boundary.
fn parse_cd_step(
    src: &dyn Source,
    walker: &mut CdWalker,
    map: &mut HashMap<String, Entry>,
    metadata_only: bool,
) -> Result<StepResult, String> {
    if walker.remaining == 0 {
        return Ok(StepResult::Done);
    }
    let pos = walker.pos;
    if pos + 46 > walker.cd_end {
        return Err("ozx: central directory header truncated".into());
    }
    let cd_end = walker.cd_end;
    walker.cd.ensure(src, cd_end, pos, 46)?;

    let header = read_cd_header(&walker.cd, pos)?;
    let entry_len = 46 + header.name_len + header.extra_len + header.comment_len;
    if pos + entry_len as u64 > cd_end {
        return Err("ozx: central directory entry runs past CD end".into());
    }
    walker.cd.ensure(src, cd_end, pos, entry_len)?;
    let header = resolve_cd_header(&walker.cd, pos, header)?;

    // A computed offset stands only while the archive goes on as its probed
    // entries did: this header, of a file or a directory, must start where the
    // entry before ended, plus the gap they showed. When it does not, the entry
    // before may have been computed wrong too, so its header is read after all.
    // Before the pause below, which leaves that entry ready to be read.
    if walker.trust_cdfh && !follows(walker, header.local_header_offset) {
        reread_prev(src, walker, map)?;
        distrust(walker);
    }

    // jsonFirst optimisation: pause without advancing on the first chunk-like
    // entry. Directory placeholders and zarr.json entries are always processed
    // in the eager phase.
    let is_dir_placeholder = header.name.ends_with('/');
    if metadata_only && !is_dir_placeholder && !is_metadata_key(&header.name) {
        return Ok(StepResult::Pause);
    }

    if !is_dir_placeholder {
        let deflated = match header.method {
            METHOD_STORED => false,
            METHOD_DEFLATE => true,
            other => {
                return Err(format!(
                    "ozx: entry {:?} uses compression method {other}; only STORED (0) \
                     and DEFLATE (8) are defined for a ZIP store",
                    header.name
                ));
            }
        };
        if !deflated && header.compressed_size != header.uncompressed_size {
            return Err(format!(
                "ozx: STORED entry {:?} has compressed_size != uncompressed_size",
                header.name
            ));
        }
        let lfh = header.local_header_offset;
        let mut computed = walker.trust_cdfh;
        let mut data_off = resolve_data_offset(src, walker, &header)?;
        let ends = |data_off: u64| data_off.checked_add(header.compressed_size).filter(|&end| end <= src.len());
        if computed && ends(data_off).is_none() {
            // An extra field shorter than the probed ones: the header says.
            distrust(walker);
            computed = false;
            data_off = resolve_data_offset(src, walker, &header)?;
        }
        let data_end = ends(data_off).ok_or_else(|| {
            format!("ozx: data for {:?} past EOF ({} bytes at {data_off} of {})", header.name, header.compressed_size, src.len())
        })?;
        if !computed {
            // A header that was read says where its data is, so two in a row
            // show the gap between entries.
            match (walker.prev.as_ref().filter(|p| !p.computed).and_then(|p| lfh.checked_sub(p.end)), walker.gap) {
                (Some(g), None) => walker.gap = Some(g),
                (Some(g), Some(known)) if g != known => distrust(walker),
                _ => {}
            }
        }
        set_prev(walker, &header.name, lfh, data_end, computed);
        map.insert(
            header.name.clone(),
            Entry {
                offset: data_off,
                stored: header.compressed_size,
                size: header.uncompressed_size,
                crc: header.crc,
                deflated,
            },
        );
    }

    if is_dir_placeholder {
        // A directory entry's header takes room too. While offsets are
        // computed its length is as well, and the next header checks it as it
        // checks a file's. Until then the header is not read, and the next
        // entry has nothing to be checked against.
        let lfh = header.local_header_offset;
        let end = match walker.trust_cdfh {
            true => resolve_data_offset(src, walker, &header)?.checked_add(header.compressed_size),
            false => None,
        };
        match end.filter(|&end| end <= src.len()) {
            Some(end) => set_prev(walker, &header.name, lfh, end, true),
            None => {
                walker.prev = None;
                if walker.trust_cdfh {
                    distrust(walker);
                }
            }
        }
    }
    walker.pos = header.next;
    walker.remaining -= 1;
    // The last entry has no header after it to be checked against. Its data
    // ends where the central directory starts.
    if walker.remaining == 0 && walker.prev.as_ref().is_some_and(|p| p.computed) && !follows(walker, walker.cd_start) {
        reread_prev(src, walker, map)?;
    }
    Ok(StepResult::Advanced)
}

/// Keep what the check of the entry after `name` needs, in the string of the
/// one before.
fn set_prev(walker: &mut CdWalker, name: &str, lfh: u64, end: u64, computed: bool) {
    let prev = walker.prev.get_or_insert_with(|| PrevEntry { name: String::new(), lfh: 0, end: 0, computed: false });
    prev.name.clear();
    prev.name.push_str(name);
    (prev.lfh, prev.end, prev.computed) = (lfh, end, computed);
}

/// Whether something at `at` (the next local header, or the central directory)
/// starts where the previous entry's data ended, plus the probed gap.
fn follows(walker: &CdWalker, at: u64) -> bool {
    match (&walker.prev, walker.gap) {
        (Some(p), Some(gap)) => p.end.checked_add(gap) == Some(at),
        _ => false,
    }
}

/// Stop computing offsets from the directory, until [`PROBE_THRESHOLD`]
/// entries agree again.
fn distrust(walker: &mut CdWalker) {
    walker.trust_cdfh = false;
    walker.probed = 0;
    walker.probed_lfh_extra = None;
    walker.gap = None;
}

/// Read the previous entry's local header, when its offset was computed, and
/// put its data where the header says.
fn reread_prev(src: &dyn Source, walker: &mut CdWalker, map: &mut HashMap<String, Entry>) -> Result<(), String> {
    let Some(prev) = walker.prev.as_mut().filter(|p| p.computed) else { return Ok(()) };
    let (name_len, extra_len) = read_lfh_lengths(src, prev.lfh, &prev.name)?;
    let offset = prev.lfh + 30 + name_len as u64 + extra_len as u64;
    if let Some(e) = map.get_mut(&prev.name) {
        let end = offset
            .checked_add(e.stored)
            .filter(|&end| end <= src.len())
            .ok_or_else(|| format!("ozx: data for {:?} past EOF", prev.name))?;
        e.offset = offset;
        prev.end = end;
    }
    prev.computed = false;
    Ok(())
}

/// The name and extra-field lengths of the local file header at `lfh`.
fn read_lfh_lengths(src: &dyn Source, lfh: u64, name: &str) -> Result<(usize, usize), String> {
    // The offset is the file's own 64 bits.
    if lfh.checked_add(30).is_none_or(|end| end > src.len()) {
        return Err(format!("ozx: LFH for {name:?} past EOF"));
    }
    let head = src
        .range(lfh, 30)
        .map_err(|e| format!("ozx: reading the local file header for {name:?}: {e}"))?;
    if read_u32(&head, 0) != SIG_LFH {
        return Err(format!("ozx: bad local file header signature for {name:?}"));
    }
    Ok((read_u16(&head, 26) as usize, read_u16(&head, 28) as usize))
}

/// The fixed 46-byte prefix of a central-directory file header, before the
/// variable-length name / extra / comment are known to be resident.
struct CdFixed {
    method: u16,
    crc: u32,
    compressed_size: u64,
    uncompressed_size: u64,
    local_header_offset: u64,
    name_len: usize,
    extra_len: usize,
    comment_len: usize,
}

/// Read the fixed prefix, validating the signature.
fn read_cd_header(cd: &CdWindow, pos: u64) -> Result<CdFixed, String> {
    let h = cd
        .get(pos, 46)
        .ok_or_else(|| "ozx: central directory header not resident".to_string())?;
    if read_u32(h, 0) != SIG_CDFH {
        return Err(format!(
            "ozx: bad central directory header signature at {pos:#x}"
        ));
    }
    Ok(CdFixed {
        method: read_u16(h, 10),
        crc: read_u32(h, 16),
        compressed_size: read_u32(h, 20) as u64,
        uncompressed_size: read_u32(h, 24) as u64,
        local_header_offset: read_u32(h, 42) as u64,
        name_len: read_u16(h, 28) as usize,
        extra_len: read_u16(h, 30) as usize,
        comment_len: read_u16(h, 32) as usize,
    })
}

/// Resolve the name and any ZIP64 extra-field overrides, given the whole entry
/// is resident.
fn resolve_cd_header(cd: &CdWindow, pos: u64, fixed: CdFixed) -> Result<CdHeader, String> {
    let CdFixed {
        method,
        crc,
        mut compressed_size,
        mut uncompressed_size,
        mut local_header_offset,
        name_len,
        extra_len,
        comment_len,
    } = fixed;
    let name_bytes = cd
        .get(pos + 46, name_len)
        .ok_or_else(|| "ozx: central directory entry name not resident".to_string())?;
    let name = std::str::from_utf8(name_bytes)
        .map_err(|_| {
            "ozx: non-UTF-8 entry name (RFC requires the OME-Zarr key namespace, \
             which is ASCII)"
                .to_string()
        })?
        .to_string();

    // Walk the ZIP64 extra-field block when any 32-bit size / offset field is
    // the 0xFFFF_FFFF sentinel. Fields appear in order: uncompressed_size,
    // compressed_size, local_header_offset, disk_start; each is present only
    // when its 32-bit counterpart was the sentinel.
    if compressed_size == 0xFFFF_FFFF
        || uncompressed_size == 0xFFFF_FFFF
        || local_header_offset == 0xFFFF_FFFF
    {
        let extra = cd
            .get(pos + 46 + name_len as u64, extra_len)
            .ok_or_else(|| "ozx: central directory extra field not resident".to_string())?;
        let mut e = 0;
        while e + 4 <= extra.len() {
            let id = read_u16(extra, e);
            let size = read_u16(extra, e + 2) as usize;
            if id == 0x0001 {
                let mut f = 0;
                let block = &extra[e + 4..e + 4 + size.min(extra.len() - e - 4)];
                if uncompressed_size == 0xFFFF_FFFF && f + 8 <= block.len() {
                    uncompressed_size = read_u64(block, f);
                    f += 8;
                }
                if compressed_size == 0xFFFF_FFFF && f + 8 <= block.len() {
                    compressed_size = read_u64(block, f);
                    f += 8;
                }
                if local_header_offset == 0xFFFF_FFFF && f + 8 <= block.len() {
                    local_header_offset = read_u64(block, f);
                }
                break;
            }
            e += 4 + size;
        }
    }

    Ok(CdHeader {
        name,
        method,
        crc,
        compressed_size,
        uncompressed_size,
        local_header_offset,
        name_len,
        next: pos + (46 + name_len + extra_len + comment_len) as u64,
    })
}

/// Where an entry's payload starts, which the central directory does not say
/// directly. It gives the local file header's offset, and the payload follows
/// that header's own variable-length name and extra field.
///
/// Reading every local file header is one small scattered read per entry,
/// tolerable on a mapping and expensive over a network. So the first
/// [`PROBE_THRESHOLD`] entries are read and checked for a *constant* extra
/// length; once they agree, the rest are computed from the central directory
/// alone. Any disagreement resets the probe, so an archive whose writer varies
/// its LFH extras falls back to reading every header and stays correct.
///
/// A computed offset is checked, at no read, by the caller
/// ([`parse_cd_step`]): each entry's local header must start where the entry
/// before ended, plus the gap the probed entries showed. An archive that
/// changes its extras after the probe (a ZIP64 extra on later entries, say)
/// breaks that, the entry before is read after all, and the probe starts
/// again.
fn resolve_data_offset(
    src: &dyn Source,
    walker: &mut CdWalker,
    header: &CdHeader,
) -> Result<u64, String> {
    let lfh = header.local_header_offset;
    if walker.trust_cdfh {
        let k = walker
            .probed_lfh_extra
            .expect("trust_cdfh implies probed_lfh_extra is set");
        return Ok(lfh.saturating_add(30 + header.name_len as u64 + k as u64));
    }
    let (lfh_name_len, lfh_extra_len) = read_lfh_lengths(src, lfh, &header.name)?;
    let name_matches = lfh_name_len == header.name_len;
    let extra_constant = match walker.probed_lfh_extra {
        Some(prev) => prev == lfh_extra_len,
        None => true,
    };
    if name_matches && extra_constant {
        walker.probed_lfh_extra = Some(lfh_extra_len);
        walker.probed += 1;
        // Trusted only with a gap to check each computed offset against.
        if walker.probed >= PROBE_THRESHOLD && walker.gap.is_some() {
            walker.trust_cdfh = true;
        }
    } else {
        walker.probed = 0;
        walker.probed_lfh_extra = None;
    }
    Ok(lfh + 30 + lfh_name_len as u64 + lfh_extra_len as u64)
}

#[cfg(test)]
mod tests {
    // Test fixtures pass ad-hoc tuple slices (name, payload, extras); a
    // production-grade type alias would only obscure the test setup.
    #![allow(clippy::type_complexity)]
    use petunia_core::MemSource;
    use petunia_zarr::Store as _;

    use super::*;

    /// Parse an archive held in memory, the way every test here wants it.
    fn parse(data: &[u8]) -> Result<ParseState, String> {
        open_state(&MemSource::new(data.to_vec()))
    }

    /// A STORED entry lent to the zarr layer must be the source's own bytes,
    /// not a copy of them.
    ///
    /// The obvious way to hand bytes over is to copy them out, which
    /// duplicates every chunk on every read. This store lends a slice of the
    /// source instead, so the bytes the zarr layer decodes are at the same
    /// address as the bytes in the archive. Comparing addresses is the only way
    /// to tell the two apart, because the contents are equal either way, which
    /// is exactly how a reintroduced copy would go unnoticed.
    #[test]
    fn a_stored_entry_reaches_the_zarr_layer_without_being_copied() {
        use petunia_zarr::Store as _;
        let spec: Vec<(&str, &[u8], usize, u16, &[u8], &[u8])> =
            vec![("c/0", b"stored bytes", 12, METHOD_STORED, b"", b"")];
        let (data, _) = build_archive_methods(&spec);
        let store = store_of(&data);

        let e = store.entry("c/0").unwrap().expect("entry");
        let resident = store.src.as_contiguous().expect("a MemSource is resident");
        let held = store
            .read("c/0", None, &mut |got| {
                assert_eq!(got, b"stored bytes");
                assert!(
                    std::ptr::eq(got.as_ptr(), resident[e.offset as usize..].as_ptr()),
                    "a STORED entry must be served out of the source's own memory"
                );
                Ok(())
            })
            .expect("read");
        assert!(held);
    }

    /// Ranges of one entry are lent from the archive too, as the sharding
    /// codec asks for an index and then the inner chunks it points at.
    #[test]
    fn ranges_of_one_entry_are_lent_from_the_archive() {
        use petunia_zarr::Store as _;
        let spec: Vec<(&str, &[u8], usize, u16, &[u8], &[u8])> =
            vec![("c/0", b"0123456789", 10, METHOD_STORED, b"", b"")];
        let (data, _) = build_archive_methods(&spec);
        let store = store_of(&data);

        let resident = store.src.as_contiguous().expect("a MemSource is resident");
        let base = store.entry("c/0").unwrap().expect("entry").offset as usize;
        for (start, len, want) in [(0u64, 4u64, &b"0123"[..]), (7, 3, &b"789"[..])] {
            store
                .read("c/0", Some((start, len)), &mut |got| {
                    assert_eq!(got, want);
                    assert!(std::ptr::eq(got.as_ptr(), resident[base + start as usize..].as_ptr()));
                    Ok(())
                })
                .expect("read");
        }
        assert!(store.read("c/0", Some((8, 3)), &mut |_| Ok(())).is_err(), "a range past the entry");
        assert!(!store.read("c/none", None, &mut |_| Ok(())).expect("read"));
    }

    fn store_of(data: &[u8]) -> OzxStore {
        OzxStore::from_source(Arc::new(MemSource::new(data.to_vec()))).expect("open")
    }

    /// Synthesise the smallest possible STORED ZIP archive, one file named
    /// `zarr.json` containing the bytes `{"v":1}`.
    ///
    /// Verifies the EOCD walk + LFH offset resolution produce the right data
    /// range.
    ///
    /// Hand-built so the test doesn't depend on the `zip` crate or external
    /// tooling.
    #[test]
    fn roundtrip_minimal_stored_archive() {
        let payload = br#"{"v":1}"#;
        let mut data = Vec::new();
        // Local file header for "zarr.json".
        let name = b"zarr.json";
        data.extend_from_slice(&SIG_LFH.to_le_bytes());
        data.extend_from_slice(&20u16.to_le_bytes()); // version needed
        data.extend_from_slice(&0u16.to_le_bytes()); // flags
        data.extend_from_slice(&0u16.to_le_bytes()); // method (STORED)
        data.extend_from_slice(&0u16.to_le_bytes()); // mod time
        data.extend_from_slice(&0u16.to_le_bytes()); // mod date
        data.extend_from_slice(&petunia_zarr::crc::crc32(payload).to_le_bytes());
        data.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        data.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        data.extend_from_slice(&(name.len() as u16).to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes()); // extra len
        data.extend_from_slice(name);
        let data_offset = data.len();
        data.extend_from_slice(payload);

        // Central directory file header.
        let cd_offset = data.len();
        data.extend_from_slice(&SIG_CDFH.to_le_bytes());
        data.extend_from_slice(&20u16.to_le_bytes()); // version made by
        data.extend_from_slice(&20u16.to_le_bytes()); // version needed
        data.extend_from_slice(&0u16.to_le_bytes()); // flags
        data.extend_from_slice(&0u16.to_le_bytes()); // method
        data.extend_from_slice(&0u16.to_le_bytes()); // mod time
        data.extend_from_slice(&0u16.to_le_bytes()); // mod date
        data.extend_from_slice(&petunia_zarr::crc::crc32(payload).to_le_bytes());
        data.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        data.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        data.extend_from_slice(&(name.len() as u16).to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes()); // extra len
        data.extend_from_slice(&0u16.to_le_bytes()); // comment len
        data.extend_from_slice(&0u16.to_le_bytes()); // disk start
        data.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        data.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        data.extend_from_slice(&0u32.to_le_bytes()); // local header offset
        data.extend_from_slice(name);
        let cd_size = data.len() - cd_offset;

        // EOCD.
        data.extend_from_slice(&SIG_EOCD.to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes()); // disk number
        data.extend_from_slice(&0u16.to_le_bytes()); // disk with CD
        data.extend_from_slice(&1u16.to_le_bytes()); // entries this disk
        data.extend_from_slice(&1u16.to_le_bytes()); // total entries
        data.extend_from_slice(&(cd_size as u32).to_le_bytes());
        data.extend_from_slice(&(cd_offset as u32).to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes()); // comment length

        let entries = parse(&data).expect("parse").entries;
        assert_eq!(entries.len(), 1);
        let e = entries.get("zarr.json").expect("entry present");
        assert_eq!(e.offset as usize, data_offset);
        assert_eq!(e.size as usize, payload.len());
        assert!(!e.deflated);
        assert_eq!(e.crc, petunia_zarr::crc::crc32(payload));
        assert_eq!(
            &data[e.offset as usize..e.offset as usize + e.size as usize],
            payload
        );
    }

    /// The CRC-32 of the value `payload` holds, or 0 where it holds none.
    fn crc_of(payload: &[u8], method: u16) -> u32 {
        match method {
            METHOD_STORED => petunia_zarr::crc::crc32(payload),
            _ => petunia_codec::deflate::inflate_raw(payload).map_or(0, |v| petunia_zarr::crc::crc32(&v)),
        }
    }

    /// Build a ZIP archive with explicit per-entry LFH and CDFH `extra` blobs
    /// and per-entry compression methods.
    ///
    /// Returns the archive bytes plus the actual data offsets so tests can
    /// compare against whatever the parser reported. Hand-rolled so the tests
    /// exercise the same parser without dragging in the `zip` crate.
    ///
    /// Each entry is `(name, stored_payload, uncompressed_len, method,
    /// lfh_extra, cdfh_extra)`.
    fn build_archive_methods(
        entries: &[(&str, &[u8], usize, u16, &[u8], &[u8])],
    ) -> (Vec<u8>, Vec<usize>) {
        let mut data = Vec::new();
        let mut lfh_offsets = Vec::with_capacity(entries.len());
        let mut data_offsets = Vec::with_capacity(entries.len());
        for (name, payload, usize_len, method, lfh_extra, _cdfh_extra) in entries {
            lfh_offsets.push(data.len());
            data.extend_from_slice(&SIG_LFH.to_le_bytes());
            data.extend_from_slice(&20u16.to_le_bytes());
            data.extend_from_slice(&0u16.to_le_bytes());
            data.extend_from_slice(&method.to_le_bytes());
            data.extend_from_slice(&0u16.to_le_bytes());
            data.extend_from_slice(&0u16.to_le_bytes());
            data.extend_from_slice(&crc_of(payload, *method).to_le_bytes());
            data.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            data.extend_from_slice(&(*usize_len as u32).to_le_bytes());
            data.extend_from_slice(&(name.len() as u16).to_le_bytes());
            data.extend_from_slice(&(lfh_extra.len() as u16).to_le_bytes());
            data.extend_from_slice(name.as_bytes());
            data.extend_from_slice(lfh_extra);
            data_offsets.push(data.len());
            data.extend_from_slice(payload);
        }
        let cd_offset = data.len();
        for (i, (name, payload, usize_len, method, _lfh_extra, cdfh_extra)) in
            entries.iter().enumerate()
        {
            data.extend_from_slice(&SIG_CDFH.to_le_bytes());
            data.extend_from_slice(&20u16.to_le_bytes());
            data.extend_from_slice(&20u16.to_le_bytes());
            data.extend_from_slice(&0u16.to_le_bytes());
            data.extend_from_slice(&method.to_le_bytes());
            data.extend_from_slice(&0u16.to_le_bytes());
            data.extend_from_slice(&0u16.to_le_bytes());
            data.extend_from_slice(&crc_of(payload, *method).to_le_bytes());
            data.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            data.extend_from_slice(&(*usize_len as u32).to_le_bytes());
            data.extend_from_slice(&(name.len() as u16).to_le_bytes());
            data.extend_from_slice(&(cdfh_extra.len() as u16).to_le_bytes());
            data.extend_from_slice(&0u16.to_le_bytes());
            data.extend_from_slice(&0u16.to_le_bytes());
            data.extend_from_slice(&0u16.to_le_bytes());
            data.extend_from_slice(&0u32.to_le_bytes());
            data.extend_from_slice(&(lfh_offsets[i] as u32).to_le_bytes());
            data.extend_from_slice(name.as_bytes());
            data.extend_from_slice(cdfh_extra);
        }
        let cd_size = data.len() - cd_offset;
        data.extend_from_slice(&SIG_EOCD.to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        data.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        data.extend_from_slice(&(cd_size as u32).to_le_bytes());
        data.extend_from_slice(&(cd_offset as u32).to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes());
        (data, data_offsets)
    }

    /// STORED-only shorthand over [`build_archive_methods`], taking
    /// `(name, payload, lfh_extra, cdfh_extra)`.
    fn build_archive(entries: &[(&str, &[u8], &[u8], &[u8])]) -> (Vec<u8>, Vec<usize>) {
        let spec: Vec<(&str, &[u8], usize, u16, &[u8], &[u8])> = entries
            .iter()
            .map(|(n, p, l, c)| (*n, *p, p.len(), METHOD_STORED, *l, *c))
            .collect();
        build_archive_methods(&spec)
    }

    /// Same as `build_archive` but appends an archive comment (e.g. the
    /// OME-NGFF `jsonFirst` JSON blob) and patches the EOCD comment-length
    /// field so `find_eocd` resolves the same EOCD record.
    fn build_archive_with_comment(
        entries: &[(&str, &[u8], &[u8], &[u8])],
        comment: &[u8],
    ) -> (Vec<u8>, Vec<usize>) {
        let (mut data, offsets) = build_archive(entries);
        let eocd_pos = data.len() - EOCD_FIXED_LEN;
        assert_eq!(read_u32(&data, eocd_pos), SIG_EOCD);
        let comment_len_field = eocd_pos + 20;
        data[comment_len_field..comment_len_field + 2]
            .copy_from_slice(&(comment.len() as u16).to_le_bytes());
        data.extend_from_slice(comment);
        (data, offsets)
    }

    /// `count` chunks `c/0..` after a `zarr.json`, each with a payload of its
    /// own and the local-header extra `extra(i)` gives it, as a jsonFirst
    /// archive when `lazy`. Returns the archive and each chunk's payload.
    fn chunks_with_extras(count: u32, lazy: bool, extra: impl Fn(u32) -> Vec<u8>) -> (Vec<u8>, Vec<Vec<u8>>) {
        let mut owned: Vec<(String, Vec<u8>, Vec<u8>)> = vec![("zarr.json".to_string(), b"{}".to_vec(), Vec::new())];
        for i in 0..count {
            let payload: Vec<u8> = (0..5 + i % 7).map(|k| (i * 31 + k) as u8).collect();
            owned.push((format!("c/{i}"), payload, extra(i)));
        }
        let spec: Vec<(&str, &[u8], &[u8], &[u8])> =
            owned.iter().map(|(n, p, x)| (n.as_str(), p.as_slice(), x.as_slice(), b"".as_slice())).collect();
        let comment = br#"{"ome":{"version":"0.5","zipFile":{"centralDirectory":{"jsonFirst":true}}}}"#;
        let data = if lazy { build_archive_with_comment(&spec, comment).0 } else { build_archive(&spec).0 };
        (data, owned.into_iter().skip(1).map(|(_, p, _)| p).collect())
    }

    /// An archive whose local headers change their extra field after the
    /// entries that are probed, as a writer does that adds a ZIP64 extra past
    /// 4 GiB: every chunk still reads as its own bytes. Offsets computed from
    /// the first entries' extra length alone would land inside the extras.
    #[test]
    fn extras_that_change_after_the_probe_are_found() {
        let zip64 = |n: usize| -> Vec<u8> {
            let mut x = vec![0x01, 0x00, n as u8, 0x00];
            x.extend(std::iter::repeat_n(0xEEu8, n));
            x
        };
        let shapes: [(&str, Box<dyn Fn(u32) -> Vec<u8>>); 5] = [
            ("constant", Box::new(|_| Vec::new())),
            ("longer from entry 20", Box::new(move |i| if i >= 20 { zip64(16) } else { Vec::new() })),
            ("one entry in the middle", Box::new(move |i| if i == 33 { zip64(8) } else { Vec::new() })),
            ("the last entry only", Box::new(move |i| if i == 59 { zip64(16) } else { Vec::new() })),
            ("every third", Box::new(move |i| if i % 3 == 0 { zip64(8) } else { Vec::new() })),
        ];
        for (what, extra) in &shapes {
            for lazy in [false, true] {
                let (data, payloads) = chunks_with_extras(60, lazy, extra);
                let store = store_of(&data);
                for (i, want) in payloads.iter().enumerate() {
                    let got = store.read_key(&format!("c/{i}")).unwrap().unwrap_or_else(|| panic!("{what}: c/{i} missing"));
                    assert_eq!(&got, want, "{what} (lazy {lazy}): c/{i}");
                }
            }
        }
    }

    /// The entry before the one the open pauses on, and the one before a
    /// directory, have no file after them to show that their offset was
    /// computed wrong.
    #[test]
    fn an_extra_that_changes_before_a_pause_or_a_directory_is_found() {
        let comment = br#"{"ome":{"version":"0.5","zipFile":{"centralDirectory":{"jsonFirst":true}}}}"#;
        let extra = [0x55u8, 0x54, 5, 0, 1, 2, 3, 4, 5];
        let check = |entries: &[(String, Vec<u8>, bool)], json_first: bool, what: &str| {
            let spec: Vec<(&str, &[u8], &[u8], &[u8])> = entries
                .iter()
                .map(|(name, data, odd)| (name.as_str(), data.as_slice(), if *odd { &extra[..] } else { &[] }, &b""[..]))
                .collect();
            let data = if json_first { build_archive_with_comment(&spec, comment).0 } else { build_archive(&spec).0 };
            let store = store_of(&data);
            for (name, data, _) in entries.iter().filter(|e| !e.0.ends_with('/')) {
                let got = store.read_key(name).unwrap_or_else(|e| panic!("{what}: {name}: {e}"));
                assert_eq!(got.as_ref(), Some(data), "{what}: {name}");
            }
        };
        for json_first in [true, false] {
            for (count, odd) in (1..9).flat_map(|n| (0..n).map(move |odd| (n, odd))) {
                let meta = (0..count).map(|i| {
                    let name = if i == 0 { "zarr.json".into() } else { format!("{i}/zarr.json") };
                    (name, format!("{{\"i\":{i}}}").into_bytes(), i == odd)
                });
                let chunks = (0..4u8).map(|i| (format!("c/{i}"), vec![i; 9], false));
                let entries: Vec<_> = meta.chain(chunks).collect();
                check(&entries, json_first, &format!("{count} of metadata, extra on {odd}, json first {json_first}"));
            }
            // One of the files before the directory, or the directory itself.
            for (at, odd) in (1..12).flat_map(|at| (0..=at).map(move |odd| (at, odd))) {
                let mut entries: Vec<_> = (0..12u8)
                    .map(|i| (if i == 0 { "zarr.json".into() } else { format!("c/{i}") }, vec![i + 1; 7], usize::from(i) == odd && odd < at))
                    .collect();
                entries.insert(at, ("c/".into(), vec![], odd == at));
                check(&entries, json_first, &format!("directory at {at}, extra on {odd}, json first {json_first}"));
            }
        }
    }

    #[test]
    fn an_offset_computed_past_the_end_is_read_from_its_header() {
        let long = vec![0u8; 60_000];
        let names: Vec<String> = (0..9).map(|i| format!("c/{i}")).collect();
        let spec: Vec<(&str, &[u8], &[u8], &[u8])> = names
            .iter()
            .enumerate()
            .map(|(i, name)| (name.as_str(), &b"payload"[..], if i < 8 { long.as_slice() } else { &[] }, &b""[..]))
            .collect();
        let store = store_of(&build_archive(&spec).0);
        for name in &names {
            assert_eq!(store.read_key(name).unwrap().as_deref(), Some(&b"payload"[..]), "{name}");
        }
    }

    #[test]
    fn a_local_header_at_the_end_of_64_bits_is_refused() {
        for offset in [u64::MAX, u64::MAX - 10, u64::MAX - 40, 1 << 63] {
            // A ZIP64 extra field of the one offset, which its 32-bit field
            // leaves to it.
            let extra = [&[1, 0, 8, 0][..], &offset.to_le_bytes()].concat();
            let (mut data, _) = build_archive(&[("zarr.json", b"{}", b"", &extra)]);
            let header = data.windows(4).position(|w| w == SIG_CDFH.to_le_bytes()).unwrap();
            data[header + 42..header + 46].fill(0xFF);
            let err = parse(&data).err().expect("refused");
            assert!(err.contains("past EOF"), "{offset:#x}: {err}");
        }
    }

    /// An archive of constant extras is still resolved from the directory
    /// alone once probed: the check that guards it reads nothing.
    #[test]
    fn a_regular_archive_reads_only_the_probed_headers() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Counting(MemSource, AtomicUsize);
        impl Source for Counting {
            fn len(&self) -> u64 {
                self.0.len()
            }
            fn range(&self, offset: u64, len: usize) -> petunia_core::Result<Cow<'_, [u8]>> {
                if len == 30 {
                    self.1.fetch_add(1, Ordering::Relaxed);
                }
                self.0.range(offset, len)
            }
        }
        let read = |data: Vec<u8>, count: usize| {
            let src = Arc::new(Counting(MemSource::new(data), AtomicUsize::new(0)));
            let store = OzxStore::from_source(src.clone()).expect("open");
            assert_eq!(store.entry_count(), count);
            let headers = src.1.load(Ordering::Relaxed);
            assert!(headers <= PROBE_THRESHOLD + 2, "{headers} local headers read for {count} entries");
        };
        read(chunks_with_extras(200, false, |_| Vec::new()).0, 201);
        // The same with a directory entry before every fourth file.
        let names: Vec<String> = (0..200).map(|i| if i % 5 == 0 { format!("{i}/") } else { format!("{i}") }).collect();
        let entries: Vec<(&str, &[u8], &[u8], &[u8])> =
            names.iter().map(|n| (n.as_str(), if n.ends_with('/') { &b""[..] } else { b"payload" }, &b"\x55\x54\x01\0\x07"[..], &b""[..])).collect();
        read(build_archive(&entries).0, 160);
    }

    /// A central directory that stops parsing part-way is an error for the
    /// keys past the break, on every lookup, and not a key reported absent,
    /// which a zarr reader would fill with blank pixels. Keys before the
    /// break still resolve.
    #[test]
    fn a_directory_that_breaks_is_an_error_for_what_follows() {
        let (mut data, payloads) = chunks_with_extras(40, true, |_| Vec::new());
        // Break the signature of the 26th directory header (zarr.json + 25 chunks before it).
        let sig = SIG_CDFH.to_le_bytes();
        let at = data.windows(4).enumerate().filter(|(_, w)| *w == sig).map(|(i, _)| i).nth(26).expect("a header");
        data[at] ^= 0xFF;
        let store = store_of(&data);
        assert_eq!(store.read_key("c/3").unwrap().as_deref(), Some(payloads[3].as_slice()));
        for _ in 0..2 {
            assert!(store.read_key("c/30").is_err(), "a key past the break is not absent");
            assert!(store.contains_key("c/30").is_err());
            assert!(store.keys().is_err(), "a partial listing is not the archive");
        }
        assert_eq!(store.read_key("c/20").unwrap().as_deref(), Some(payloads[20].as_slice()));
    }

    /// A jsonFirst archive of one `zarr.json` entry followed by 99 chunk
    /// entries `c/0..c/98`.
    ///
    /// Eager open should resolve only `zarr.json`; the first chunk-key lookup
    /// forces the lazy walk that fills the rest.
    ///
    /// Non-jsonFirst archives walk everything eagerly (verified separately).
    #[test]
    fn json_first_archive_defers_chunk_walk_until_lookup() {
        let mut owned: Vec<(String, Vec<u8>)> = Vec::new();
        owned.push(("zarr.json".to_string(), b"{}".to_vec()));
        for i in 0..99u32 {
            owned.push((format!("c/{i}"), b"x".to_vec()));
        }
        let spec: Vec<(&str, &[u8], &[u8], &[u8])> = owned
            .iter()
            .map(|(n, p)| (n.as_str(), p.as_slice(), b"".as_slice(), b"".as_slice()))
            .collect();
        let comment =
            br#"{"ome":{"version":"0.5","zipFile":{"centralDirectory":{"jsonFirst":true}}}}"#;
        let (data, _) = build_archive_with_comment(&spec, comment);
        let store = store_of(&data);

        // Eager phase resolved only the zarr.json key.
        assert_eq!(
            store.entry_count(),
            1,
            "eager phase should resolve only zarr.json under jsonFirst"
        );
        // The walker is still pending.
        {
            let s = store.state.read().unwrap();
            assert!(s.walker.is_some(), "walker should be pending after open");
        }

        // First chunk lookup forces the lazy walk to completion.
        assert!(
            store.entry("c/50").unwrap().is_some(),
            "chunk c/50 must resolve via lazy walk"
        );
        assert_eq!(
            store.entry_count(),
            1 + 99,
            "lazy walk fills in all 100 entries"
        );
        {
            let s = store.state.read().unwrap();
            assert!(
                s.walker.is_none(),
                "walker should be exhausted after lazy walk"
            );
        }
        // Subsequent lookups are pure cache hits.
        assert!(store.entry("c/3").unwrap().is_some());
        assert!(store.entry("c/98").unwrap().is_some());
    }

    /// Without the jsonFirst archive comment the parser must fall back to a
    /// full eager walk on open.
    ///
    /// Validates that the archive-comment hint is the only signal activating
    /// the lazy phase, since the parser does not guess from key shape.
    #[test]
    fn non_json_first_archive_walks_eagerly_at_open() {
        let mut owned: Vec<(String, Vec<u8>)> = Vec::new();
        owned.push(("zarr.json".to_string(), b"{}".to_vec()));
        for i in 0..99u32 {
            owned.push((format!("c/{i}"), b"x".to_vec()));
        }
        let spec: Vec<(&str, &[u8], &[u8], &[u8])> = owned
            .iter()
            .map(|(n, p)| (n.as_str(), p.as_slice(), b"".as_slice(), b"".as_slice()))
            .collect();
        let (data, _) = build_archive(&spec);
        let store = store_of(&data);

        assert_eq!(store.entry_count(), 100);
        let s = store.state.read().unwrap();
        assert!(
            s.walker.is_none(),
            "non-jsonFirst archive must be fully walked at open time"
        );
    }

    /// Trust path activates after 5 well-formed entries with a constant LFH
    /// extra length.
    ///
    /// The 6th entry misreports its LFH `extra_len` field, claiming 99 bytes
    /// of extras while having 0. If the parser still re-read the LFH for
    /// entry 6 it would compute a data_off 99 bytes too far and either trip the
    /// past-EOF guard or capture a wrong slice. With the trust path, parse uses
    /// the observed K=0 from entries 1-5 and correctly resolves entry 6.
    #[test]
    fn trust_path_skips_lying_lfh_after_probe() {
        let names: Vec<String> = (0..6).map(|i| format!("k{i:02}")).collect();
        let payload = b"hello".as_slice();
        let mut spec: Vec<(&str, &[u8], &[u8], &[u8])> = Vec::new();
        for n in &names {
            spec.push((n.as_str(), payload, b"", b""));
        }
        let (mut data, data_offsets) = build_archive(&spec);
        // Patch entry 5's LFH `extra_len` field to lie. LFH layout before the
        // name: 4-byte signature + 22 bytes of fields + 2-byte name_len +
        // 2-byte extra_len, then the name. So extra_len lives at `lfh_off +
        // 28` and the LFH starts at `data_off - name.len() - lfh_extra.len() -
        // 30`.
        let lfh_off_5 = data_offsets[5] - names[5].len() - 30;
        assert_eq!(read_u32(&data, lfh_off_5), SIG_LFH);
        let extra_len_field = lfh_off_5 + 28;
        data[extra_len_field..extra_len_field + 2].copy_from_slice(&99u16.to_le_bytes());

        let map = parse(&data).expect("parse").entries;
        assert_eq!(map.len(), 6);
        for (i, n) in names.iter().enumerate() {
            let e = *map.get(n).expect("entry");
            assert_eq!(
                e.offset as usize, data_offsets[i],
                "entry {n} data offset (trust-path expected to ignore lying LFH)"
            );
            assert_eq!(e.size as usize, payload.len());
            assert_eq!(
                &data[e.offset as usize..e.offset as usize + e.size as usize],
                payload
            );
        }
    }

    /// The strict-fallback path, where LFH `extra_len` varies across entries,
    /// the probe never reaches PROBE_THRESHOLD consecutive matches, and trust
    /// mode never activates.
    ///
    /// Every entry uses the per-entry LFH read, which produces correct data
    /// offsets regardless of how the extras vary. This is the safety net for
    /// archives written by tools that don't keep LFH extras constant.
    #[test]
    fn strict_fallback_handles_varying_lfh_extras() {
        // Six entries with alternating LFH extra blobs of length 0 and 4. CDFH
        // extras are all empty. With probe state reset on every mismatch,
        // trust mode never activates.
        let names: Vec<String> = (0..6).map(|i| format!("k{i:02}")).collect();
        let payload = b"data".as_slice();
        let extra4 = &[0xAAu8, 0xBB, 0xCC, 0xDD][..];
        let mut spec: Vec<(&str, &[u8], &[u8], &[u8])> = Vec::new();
        for (i, n) in names.iter().enumerate() {
            let lfh_extra: &[u8] = if i % 2 == 0 { b"" } else { extra4 };
            spec.push((n.as_str(), payload, lfh_extra, b""));
        }
        let (data, data_offsets) = build_archive(&spec);

        let map = parse(&data).expect("parse").entries;
        assert_eq!(map.len(), 6);
        for (i, n) in names.iter().enumerate() {
            let e = *map.get(n).expect("entry");
            assert_eq!(
                e.offset as usize, data_offsets[i],
                "entry {n} data offset (strict-fallback path)"
            );
            assert_eq!(e.size as usize, payload.len());
            assert_eq!(
                &data[e.offset as usize..e.offset as usize + e.size as usize],
                payload
            );
        }
    }

    /// A DEFLATE entry must inflate to the value the directory promises, while
    /// a STORED entry in the same archive stays a borrow.
    ///
    /// The deflated bytes come from `petunia_codec`'s own compressor stripped
    /// of its zlib wrapper, so this pins the framing petunia expects.
    #[test]
    fn deflate_entries_inflate_and_stored_entries_still_borrow() {
        let plain = b"{\"zarr_format\":3,\"node_type\":\"group\"}".repeat(8);
        let zlib = petunia_codec::deflate::compress_zlib(&plain, 6);
        // Strip the 2-byte zlib header and 4-byte Adler-32 trailer: a ZIP
        // DEFLATE member is the raw stream.
        let raw = &zlib[2..zlib.len() - 4];
        let spec: Vec<(&str, &[u8], usize, u16, &[u8], &[u8])> = vec![
            ("zarr.json", raw, plain.len(), METHOD_DEFLATE, b"", b""),
            ("c/0", b"stored bytes", 12, METHOD_STORED, b"", b""),
        ];
        let (data, _) = build_archive_methods(&spec);
        let store = store_of(&data);

        let got = store
            .entry_bytes("zarr.json")
            .expect("read")
            .expect("present");
        assert_eq!(&*got, &plain[..], "DEFLATE entry must inflate to its value");
        assert!(
            matches!(got, Cow::Owned(_)),
            "inflating must own its output"
        );
        assert_eq!(
            store.entry("zarr.json").unwrap().expect("entry").size,
            plain.len() as u64
        );

        let stored = store.entry_bytes("c/0").expect("read").expect("present");
        assert_eq!(&*stored, b"stored bytes");
        assert!(
            matches!(stored, Cow::Borrowed(_)),
            "a STORED entry over a borrowing source must stay zero-copy"
        );
    }

    /// A value read whole is held to its CRC-32, through every way to read one;
    /// a range of a stored one is lent as it is.
    #[test]
    fn a_value_that_does_not_match_its_crc_is_refused() {
        let plain = b"0123456789abcdef".repeat(40);
        let zlib = petunia_codec::deflate::compress_zlib(&plain, 6);
        let spec: Vec<(&str, &[u8], usize, u16, &[u8], &[u8])> = vec![
            ("zarr.json", b"{}", 2, METHOD_STORED, b"", b""),
            ("c/0", &plain, plain.len(), METHOD_STORED, b"", b""),
            ("c/1", &zlib[2..zlib.len() - 4], plain.len(), METHOD_DEFLATE, b"", b""),
        ];
        let (good, offsets) = build_archive_methods(&spec);
        let read = |store: &OzxStore, key: &str, range| {
            let mut got = Vec::new();
            store.read(key, range, &mut |b| { got.extend_from_slice(b); Ok(()) }).map(|_| got)
        };
        let whole = plain.len() as u64;
        // One bit of the payload, and the CRC-32 of the directory itself.
        for (key, payload) in [("c/0", offsets[1]), ("c/1", offsets[2])] {
            let name = (0..good.len()).rfind(|&i| good[i..].starts_with(key.as_bytes())).unwrap();
            for at in [payload + 5, name - 46 + 16] {
                let mut bad = good.clone();
                bad[at] ^= 0x10;
                let store = store_of(&bad);
                assert!(store.read_key(key).is_err(), "{key}, byte {at}");
                assert!(store.get(key).is_err());
                assert!(read(&store, key, None).is_err());
                assert!(read(&store, key, Some((0, whole))).is_err());
                assert!(store.read_key("zarr.json").is_ok(), "the other entries still read");
            }
        }
        let store = store_of(&good);
        for key in ["c/0", "c/1"] {
            assert_eq!(read(&store, key, None).unwrap(), plain);
            assert_eq!(read(&store, key, Some((0, whole))).unwrap(), plain);
            assert_eq!(read(&store, key, Some((3, 7))).unwrap(), plain[3..10]);
        }
        let mut bad = good.clone();
        bad[offsets[1] + 100] ^= 1;
        let store = store_of(&bad);
        assert_eq!(read(&store, "c/0", Some((0, 50))).unwrap(), plain[..50]);
        assert!(store.read_key("c/0").unwrap_err().to_string().contains("CRC-32"));
    }

    /// A DEFLATE member whose stream does not produce the length the directory
    /// claims is a corrupt archive.
    ///
    /// Reporting it beats handing the zarr layer a short chunk buffer, which
    /// would surface as wrong pixels several layers away.
    #[test]
    fn a_deflate_entry_that_inflates_to_the_wrong_length_is_rejected() {
        let plain = b"0123456789".repeat(4);
        let zlib = petunia_codec::deflate::compress_zlib(&plain, 6);
        let raw = &zlib[2..zlib.len() - 4];
        // Claim one byte more than the stream actually produces.
        let spec: Vec<(&str, &[u8], usize, u16, &[u8], &[u8])> =
            vec![("zarr.json", raw, plain.len() + 1, METHOD_DEFLATE, b"", b"")];
        let (data, _) = build_archive_methods(&spec);
        let store = store_of(&data);
        let err = store.entry_bytes("zarr.json").expect_err("length mismatch");
        assert!(
            err.to_string().contains("inflated to"),
            "expected a length-mismatch report, got: {err}"
        );
    }

    /// An unknown compression method is refused by name rather than silently
    /// treated as STORED. Method 12 (bzip2) and 93 (zstd) are real things a
    /// zip tool can emit, and reading their bytes as pixels would be garbage.
    #[test]
    fn an_unsupported_compression_method_is_named_in_the_error() {
        let spec: Vec<(&str, &[u8], usize, u16, &[u8], &[u8])> =
            vec![("zarr.json", b"junk", 4, 93, b"", b"")];
        let (data, _) = build_archive_methods(&spec);
        let Err(err) = parse(&data) else {
            panic!("method 93 must not be read as STORED");
        };
        assert!(err.contains("method 93"), "got: {err}");
    }

    /// A truncated or otherwise non-ZIP source must error rather than panic.
    /// The backwards EOCD scan indexes a buffer and is the obvious place to
    /// get that wrong.
    #[test]
    fn malformed_archives_error_rather_than_panic() {
        assert!(parse(b"").is_err());
        assert!(parse(b"PK").is_err());
        assert!(parse(&[0u8; 64]).is_err());
        // A valid archive with its EOCD's CD offset pointing past EOF.
        let (mut data, _) = build_archive(&[("zarr.json", b"{}", b"", b"")]);
        let eocd = data.len() - EOCD_FIXED_LEN;
        data[eocd + 16..eocd + 20].copy_from_slice(&0xFFFF_FFF0u32.to_le_bytes());
        assert!(parse(&data).is_err());
    }

    /// An archive comment longer than the first tail probe pushes the EOCD out
    /// of that window, and the parser must widen its search rather than report
    /// a valid archive as headerless.
    ///
    /// The comment is padded JSON that still carries the `jsonFirst` hint, so
    /// this also pins that the hint survives the wider read.
    #[test]
    fn a_comment_longer_than_the_first_tail_probe_still_finds_the_eocd() {
        let pad = "p".repeat(EOCD_PROBE_LEN * 2);
        let comment = format!(
            r#"{{"ome":{{"version":"0.5","zipFile":{{"centralDirectory":{{"jsonFirst":true}}}}}},"pad":"{pad}"}}"#
        );
        assert!(
            comment.len() > EOCD_PROBE_LEN,
            "comment must clear the probe"
        );
        assert!(comment.len() < 65_535, "comment must fit the 16-bit field");
        let (data, offsets) = build_archive_with_comment(
            &[("zarr.json", b"{}", b"", b""), ("c/0", b"chunk", b"", b"")],
            comment.as_bytes(),
        );
        let state = parse(&data).expect("parse past a long comment");
        // jsonFirst was read, so only the metadata entry resolved eagerly.
        assert_eq!(state.entries.len(), 1);
        assert_eq!(
            state.entries.get("zarr.json").expect("entry").offset as usize,
            offsets[0]
        );
    }

    /// The central-directory window is refilled as the walk advances, so an
    /// archive whose directory is larger than one window must parse the same as
    /// one that fits.
    ///
    /// Shrinking the window is not possible from a test, so this goes the
    /// other way, with enough entries that the directory crosses
    /// [`CD_WINDOW`].
    #[test]
    fn a_central_directory_larger_than_one_window_walks_completely() {
        // ~64 bytes of CDFH per entry, so 8192 entries is ~0.5 MiB of CD -
        // two windows and a bit.
        let count = 8192usize;
        let owned: Vec<String> = (0..count).map(|i| format!("c/{i:06}")).collect();
        let spec: Vec<(&str, &[u8], &[u8], &[u8])> = owned
            .iter()
            .map(|n| (n.as_str(), b"xy".as_slice(), b"".as_slice(), b"".as_slice()))
            .collect();
        let (data, data_offsets) = build_archive(&spec);
        assert!(
            data.len() > CD_WINDOW,
            "fixture must be big enough to cross a window"
        );
        let map = parse(&data).expect("parse").entries;
        assert_eq!(map.len(), count);
        for (i, n) in owned.iter().enumerate() {
            assert_eq!(map.get(n).expect("entry").offset as usize, data_offsets[i]);
        }
    }

    /// Round-trip a real `.ozx` from the directory `PETUNIA_TEST_DATA` names,
    /// skipping when the variable is unset or the file is missing.
    #[test]
    fn opens_fixture_if_present() {
        let Some(dir) = std::env::var_os("PETUNIA_TEST_DATA") else { return };
        let path = std::path::Path::new(&dir).join("ome-ozx/test_001.ozx");
        if !path.exists() {
            return;
        }
        let store = OzxStore::open(&path).expect("open ozx");
        assert!(store.entry_count() > 0);
        // Per RFC, the root zarr.json must be present.
        let root_meta = store
            .entry_bytes("zarr.json")
            .expect("read root zarr.json")
            .expect("root zarr.json entry");
        assert!(root_meta.starts_with(b"{"));
        // A STORED entry over a mapping must not be copied; over the file it
        // is read.
        assert!(matches!(root_meta, Cow::Owned(_)), "a local file is read, not lent");
        let mapped = petunia_core::MmapSource::open(&path).expect("map ozx");
        let mapped = OzxStore::from_source(Arc::new(mapped)).expect("open mapped ozx");
        assert!(
            matches!(mapped.entry_bytes("zarr.json"), Ok(Some(Cow::Borrowed(_)))),
            "a STORED entry over a mapping must stay zero-copy"
        );
        // And per `jsonFirst`, it should appear before any chunk entry -
        // entry_count() doesn't expose that directly, but the entry must parse
        // as JSON.
        let _: serde_json::Value =
            serde_json::from_slice(&root_meta).expect("root zarr.json is JSON");
    }
}
