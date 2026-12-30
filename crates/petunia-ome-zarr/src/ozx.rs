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
use std::path::Path;
use std::sync::{Arc, Mutex};

use petunia_core::Source;
use petunia_core::source::open_file;

use crate::error::Error;

mod directory;

use directory::{Entry, ParseState, StepResult, open_state, parse_cd_step};

/// Thread-safe view of a `.ozx` archive.
///
/// A [`petunia_zarr::Store`], so the rest of petunia-ome-zarr reads it through
/// the same levels as a directory-backed Zarr store.
pub struct OzxStore {
    src: Arc<dyn Source>,
    /// Eager + lazy CD walk state.
    ///
    /// A lookup holds the lock for one probe of the entry map, and only the
    /// first chunk-key lookup, which triggers the lazy phase, holds it longer.
    /// It is no `RwLock` because a thread that waits in one on macOS does so
    /// with a semaphore of its own, and a child forked by it ends at its next
    /// wait.
    state: Mutex<ParseState>,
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
        Self::from_source(open_file(path)?)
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
            state: Mutex::new(state),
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
            .lock()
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
        let mut s = self.state.lock().expect("ozx state lock poisoned");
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
        let s = self.state.lock().expect("ozx state lock poisoned");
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

#[cfg(test)]
mod tests;
