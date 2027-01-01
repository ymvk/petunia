// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! [`HttpRangeSource`], a [`Source`] that satisfies byte ranges with HTTP range
//! requests, or the S3 / GCS / Azure / WebDAV equivalent.
//!
//! Every petunia reader reads through [`petunia_core::Source`], so a slide
//! served over the network opens with the same code path as one on disk.
//!
//! ```no_run
//! use std::sync::Arc;
//! use petunia_core::Source;
//! use petunia_remote::HttpRangeSource;
//!
//! let source: Arc<dyn Source> =
//!     Arc::new(HttpRangeSource::open("https://example.org/slides/a.svs")?);
//! // Hand it to any reader's `from_source`, e.g.
//! // `petunia_svs::Scan::from_source(source)` or
//! // `petunia_ndpi::Scan::from_source(source)`.
//! # Ok::<(), petunia_core::Error>(())
//! ```
//!
//! Unlike a memory-mapped file, this source is not zero-copy. Every
//! [`Source::range`] is a request returning [`std::borrow::Cow::Owned`] bytes.
//! The trait exists to hide that difference, since readers ask for the ranges
//! they need and never learn where the bytes came from.
//!
//! # Readahead
//!
//! [`Source::prefetch`] is honoured. Hinted ranges are fetched concurrently on
//! the shared runtime and served from a byte-bounded buffer when the real read
//! arrives. That is how a tile walk over the network overlaps round trips
//! instead of paying them one at a time. It costs nothing until something
//! hints, because the buffer starts empty and the read path checks that first.
//!
//! Unhinted reads are not one request each either. A read smaller than the
//! coalesce block is widened to an aligned block and kept, so a reader walking
//! an IFD chain field by field pays one round trip per block rather than per
//! read, and a metadata-heavy open costs a handful of requests rather than
//! hundreds. Both paths go through the same widening; see
//! `HttpRangeSource::coalesced`.
//!
//! # Forked processes
//!
//! A source opened before a fork reads in the child too, as when a Python
//! program loads tiles in worker processes. The child makes connections, a
//! readahead buffer and a request window of its own at its first read, and the
//! parent's go on as they were. See [`process::PerProcess`].
//!
//! On macOS this holds for `file`, `http`, `webdav` and `ftp`. The system
//! checks a server's certificate through services that a forked process cannot
//! use, so an encrypted scheme is an error in the child of a process that has
//! read a slide on several threads or from a URL, and a program whose workers
//! read over `https` there starts them another way, as Python does by default.
//!
//! A server may send a request on to another address. In such a child that
//! is followed to an address that is not encrypted and to no other.
//!
//! One thing is not made anew in a child. The storage layer builds a client
//! for the whole process the first time anything is opened from a URL. A
//! process forked from one thread while another is in that first open has the
//! client half built for good, and its own opens from a URL never return.
//! Opening one URL before the fork avoids it, as does starting the workers
//! another way than by a fork.
//!
//! # URL schemes
//!
//! `file`, `http`, `https`, `s3`, `gs`, `azure`, `webdav`, `webdavs`, `ftp` and
//! `ftps`. [`operator`] owns the scheme dispatch for every remote consumer in
//! the workspace, so there is one set of rules and one storage backend.
//!
//! A link that carries its own signature or token in its query, as a
//! presigned one does, opens as any other `http` or `https` URL. Errors and
//! `Debug` show a URL without the values of its query and without the
//! password of its user.

pub mod operator;
pub mod options;
pub mod process;
#[cfg(test)]
mod testing;
mod throttle;

use std::borrow::Cow;
use std::collections::VecDeque;
use std::hash::BuildHasher;
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use petunia_core::concurrency::blocked;
use petunia_core::{Error, Result, Source};

/// Re-exported so consumers can name the storage backend's types without
/// declaring their own dependency, which keeps exactly one version of it, with
/// one service-feature set, in the workspace graph.
pub use opendal;

use opendal::blocking;
use operator::io_err;
use options::RetryPolicy;
use process::PerProcess;
use throttle::Throttle;

/// Default readahead budget, in bytes of hinted ranges held at once.
///
/// It costs nothing until something calls [`Source::prefetch`], since the
/// buffer stays empty and the read path only checks that. 32 MiB is several
/// dozen tiles of compressed bytes, more than a viewport's lookahead and small
/// beside the decoded pixels.
const DEFAULT_READAHEAD_BYTES: usize = 32 * 1024 * 1024;

/// The number of hinted ranges that may be in flight at once.
///
/// The useful number follows the bandwidth-delay product rather than the core
/// count. Each outstanding request is one idle socket, so this can exceed the
/// runtime's worker threads without oversubscribing anything. Eight keeps a
/// typical link busy without burying a small object store in parallel reads.
const MAX_INFLIGHT: usize = 8;

/// The longest a read waits for a fetch already on its way to bring its
/// bytes, before it asks for them itself.
const INFLIGHT_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// Reads smaller than this are widened to an aligned block of this size, and
/// the block is kept.
///
/// This is what makes remote metadata usable. A TIFF IFD walk asks for a
/// handful of bytes at a time, hundreds of times, all within a few tens of
/// kilobytes, and a DICOM element walk or a marker scan does the same. One
/// request each is one round trip each. Fetching 256 KiB once and answering all
/// of them from it turns that into a single request.
///
/// The size balances two costs. It is large enough that a whole IFD chain
/// usually lands in one or two blocks, and small enough that widening a stray
/// small read wastes a fraction of a megabyte rather than pulling a slide. Tile
/// reads are larger than this and take the direct path untouched.
const DEFAULT_COALESCE_BLOCK: usize = 256 * 1024;

/// A range the caller said it was about to read, and the bytes if they have
/// arrived.
struct Fetched {
    start: u64,
    bytes: Arc<Vec<u8>>,
}

/// Completed readahead, oldest-first, bounded by bytes.
///
/// Scanned linearly rather than kept in an interval tree, because it holds at
/// most a few dozen entries and a linear scan of those is nothing beside the
/// round trip it avoids. It is only consulted after an emptiness check, so a
/// source
/// nobody hints to pays nothing.
#[derive(Default)]
struct Readahead {
    done: VecDeque<Fetched>,
    used_bytes: usize,
    /// Ranges a spawned task is currently fetching, so a second hint for the
    /// same range does not start a second request.
    inflight: Vec<Range<u64>>,
}

impl Readahead {
    /// The bytes for `[offset, offset + len)` when one completed fetch covers
    /// the whole request.
    ///
    /// Partial coverage counts as a miss, because stitching across entries
    /// would cost more than the read it replaces.
    fn covering(&self, offset: u64, len: usize) -> Option<Vec<u8>> {
        let end = offset.checked_add(len as u64)?;
        self.done.iter().find_map(|f| {
            let f_end = f.start + f.bytes.len() as u64;
            (f.start <= offset && end <= f_end).then(|| {
                let lo = (offset - f.start) as usize;
                f.bytes[lo..lo + len].to_vec()
            })
        })
    }

    /// Whether one completed fetch covers `[offset, offset + len)`, without
    /// copying the bytes out as [`Readahead::covering`] does.
    fn covers(&self, offset: u64, len: usize) -> bool {
        let Some(end) = offset.checked_add(len as u64) else { return false };
        self.done.iter().any(|f| f.start <= offset && end <= f.start + f.bytes.len() as u64)
    }

    /// Whether a fetch on its way will cover `[offset, end)`.
    fn awaited(&self, offset: u64, end: u64) -> bool {
        self.inflight.iter().any(|f| f.start <= offset && end <= f.end)
    }

    /// Take `start..end` off the fetches on their way.
    fn landed(&mut self, start: u64, end: u64) {
        if let Some(i) = self.inflight.iter().position(|f| f.start == start && f.end == end) {
            self.inflight.swap_remove(i);
        }
    }

    fn insert(&mut self, start: u64, bytes: Arc<Vec<u8>>, budget: usize) {
        let n = bytes.len();
        // Two fetches of one block can land; the second has nothing to add.
        if n > budget || self.covers(start, n) {
            return;
        }
        while self.used_bytes + n > budget {
            match self.done.pop_front() {
                Some(old) => self.used_bytes = self.used_bytes.saturating_sub(old.bytes.len()),
                None => break,
            }
        }
        self.used_bytes += n;
        self.done.push_back(Fetched { start, bytes });
    }
}

/// What a thread finds of the readahead, whatever a thread that panicked
/// with it did. Nothing is done under the lock that a panic can leave half
/// done.
fn held(readahead: &Mutex<Readahead>) -> MutexGuard<'_, Readahead> {
    readahead.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A fetch on its way, listed in the readahead until it lands or this is
/// dropped. A fetch that panics, or whose task is dropped unrun, is thus not
/// waited for by the reads that come after.
struct OnItsWay {
    readahead: Arc<(Mutex<Readahead>, Condvar)>,
    range: Range<u64>,
    landed: bool,
}

impl OnItsWay {
    /// List `range` in `listed`, which the caller holds locked and which is
    /// the readahead of `readahead`.
    fn listed(listed: &mut Readahead, readahead: &Arc<(Mutex<Readahead>, Condvar)>, range: Range<u64>) -> Self {
        listed.inflight.push(range.clone());
        OnItsWay { readahead: Arc::clone(readahead), range, landed: false }
    }

    /// Take the fetch off the list, keep `bytes` if it brought them, and wake
    /// the reads that waited for it.
    fn land(mut self, bytes: Option<Arc<Vec<u8>>>, budget: usize) {
        self.end(bytes, budget);
    }

    fn end(&mut self, bytes: Option<Arc<Vec<u8>>>, budget: usize) {
        if std::mem::replace(&mut self.landed, true) {
            return;
        }
        let (readahead, landed) = &*self.readahead;
        {
            let mut ra = held(readahead);
            ra.landed(self.range.start, self.range.end);
            if let Some(bytes) = bytes {
                ra.insert(self.range.start, bytes, budget);
            }
        }
        landed.notify_all();
    }
}

impl Drop for OnItsWay {
    fn drop(&mut self) {
        self.end(None, 0);
    }
}

/// A slide addressed by URL, read through ranged requests.
///
/// `Send + Sync`, so the readers' `par_tiles` workers can fetch different
/// ranges concurrently exactly as they index a local mapping.
pub struct HttpRangeSource {
    link: PerProcess<Link>,
    /// What a forked child builds its own link from.
    opts: options::RemoteOptions,
    /// Content length, resolved once at open so `len()` costs nothing.
    len: u64,
    url: String,
    /// The URL as errors and `Debug` show it. See [`operator::shown`].
    shown: String,
    readahead_budget: usize,
    coalesce_block: usize,
}

/// One process's connection to a source's object, and what it has fetched and
/// asked for over it.
struct Link {
    op: blocking::Operator,
    /// Async handle for spawned readahead, sharing the blocking handle's
    /// configuration and connection pool, since both wrap one built operator.
    async_op: opendal::Operator,
    /// Object key relative to the operator's root (the URL's last segment).
    key: String,
    /// What has been fetched ahead and what is on its way, with the signal
    /// a fetch gives when it lands, for a read waiting on it.
    readahead: Arc<(Mutex<Readahead>, Condvar)>,
    /// The adaptive cap on requests in flight, `None` for no cap.
    throttle: Option<Arc<Throttle>>,
}

impl Link {
    fn new(url: &str, opts: &options::RemoteOptions) -> Result<Self> {
        // The object's own name is the key; the operator is rooted at its
        // parent directory. `operator` owns that split so this source and the
        // zarr store agree on every service's `root` semantics. The source
        // limits and retries its own requests, so that each refusal reaches
        // the window, and the operator does neither.
        let bare = options::RemoteOptions { retry: None, max_requests: None, ..opts.clone() };
        let access = operator::object_operator_with(url, &bare)?;
        Ok(Link {
            op: access.blocking,
            async_op: access.asynchronous,
            key: access.key,
            readahead: Arc::default(),
            throttle: opts.max_requests.map(Throttle::new),
        })
    }
}

impl HttpRangeSource {
    /// Open the object `url` points at and stat it for its size.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] for an unparseable URL or one with no object
    /// name, [`Error::UnsupportedFormat`] for an unknown scheme, and
    /// [`Error::Io`] when the object can't be reached or stat'd, of the kind
    /// [`NotFound`](std::io::ErrorKind::NotFound) when it is not there.
    pub fn open(url: &str) -> Result<Self> {
        Self::open_with(url, &options::RemoteOptions::default())
    }

    /// [`HttpRangeSource::open`] with explicit credentials / retry / timeouts.
    ///
    /// `max_requests` is the start and the ceiling of an adaptive window. A
    /// request the server refuses as more than it takes halves the window,
    /// and is retried after a backoff when `retry` allows, so the source slows
    /// to the rate the server serves instead of failing at it.
    ///
    /// # Errors
    ///
    /// As [`HttpRangeSource::open`].
    pub fn open_with(url: &str, opts: &options::RemoteOptions) -> Result<Self> {
        let link = Link::new(url, opts)?;
        let shown = operator::shown(url);
        // The thread only waits for the answer here, as it does in a read.
        let len = process::waiting(|| throttled(link.throttle.as_ref(), opts.retry, || link.op.stat(&link.key)))
            .map_err(|e| {
                // A missing object is told by its kind, as a missing file is.
                let kind = match e.kind() {
                    opendal::ErrorKind::NotFound => std::io::ErrorKind::NotFound,
                    _ => std::io::ErrorKind::Other,
                };
                Error::Io(std::io::Error::new(kind, format!("cannot stat {shown}: {}", told(&e))))
            })?
            .content_length();

        Ok(HttpRangeSource {
            link: PerProcess::with(link),
            opts: opts.clone(),
            len,
            url: url.to_string(),
            shown,
            readahead_budget: DEFAULT_READAHEAD_BYTES,
            coalesce_block: DEFAULT_COALESCE_BLOCK,
        })
    }

    /// This process's link, built at the first read of a forked child.
    fn link(&self) -> Result<&Link> {
        self.link.get_or_try_init(|| Link::new(&self.url, &self.opts))
    }

    /// The URL this source was opened from, as it was given, with any
    /// password or signature in it.
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Set how many bytes of hinted readahead this source may hold.
    ///
    /// `0` disables readahead, so [`Source::prefetch`] becomes a no-op and
    /// every read is its own request. Raising it only matters when something
    /// calls `prefetch`.
    #[must_use]
    pub fn with_readahead_budget(mut self, bytes: usize) -> Self {
        self.readahead_budget = bytes;
        self
    }

    /// Set the block size small reads are widened to.
    ///
    /// `0` disables coalescing, so every read is exactly the range asked for.
    #[must_use]
    pub fn with_coalesce_block(mut self, bytes: usize) -> Self {
        self.coalesce_block = bytes;
        self
    }

    /// Bytes currently held as completed readahead.
    pub fn readahead_bytes(&self) -> usize {
        let Some(link) = self.link.get() else { return 0 };
        held(&link.readahead.0).used_bytes
    }

    /// The aligned block a read of `[offset, end)` fetches, or `None` when the
    /// read is big enough to stand on its own.
    ///
    /// Both the read path and the hint path go through this, which is what
    /// makes them agree. If `range` widened a small read to an aligned block
    /// while `prefetch` fetched the caller's exact range, a hint could not serve
    /// the read that followed it. The read would look for a block the hint had
    /// never fetched, fetch it itself, and leave the hint's request paid for
    /// nothing, so hinting would issue more requests than not hinting.
    fn coalesced(&self, offset: u64, end: u64) -> Option<(u64, u64)> {
        let len = end.saturating_sub(offset);
        if self.coalesce_block == 0 || len >= self.coalesce_block as u64 {
            return None;
        }
        let block = self.coalesce_block as u64;
        let start = offset - (offset % block);
        // Round the *end* up too, not just the start down. A read that begins
        // late in one block can finish inside the next, and a single
        // `start + block` window would then be short.
        let stop = end.div_ceil(block).saturating_mul(block).min(self.len);
        (stop >= end && stop > start).then_some((start, stop))
    }

    /// The block [`HttpRangeSource::coalesced`] gives a read of
    /// `[offset, end)`, when the readahead can keep it. A block over the
    /// budget would be fetched for one read and thrown away, and the next
    /// read beside it would fetch it again.
    fn kept_block(&self, offset: u64, end: u64) -> Option<(u64, u64)> {
        self.coalesced(offset, end).filter(|(start, stop)| stop - start <= self.readahead_budget as u64)
    }

    /// Fetch `[start, end)` synchronously, with no widening or buffering.
    fn fetch(&self, link: &Link, start: u64, end: u64) -> Result<Vec<u8>> {
        let opts = opendal::options::ReadOptions {
            range: (start..end).into(),
            ..Default::default()
        };
        let request = || link.op.read_options(&link.key, opts.clone());
        let buf = blocked(|| throttled(link.throttle.as_ref(), self.opts.retry, request))
            .map_err(|e| io_err(format!("range [{start}..{end}) of {}: {}", self.shown, told(&e))))?;
        let bytes = buf.to_vec();
        let want = (end - start) as usize;
        if bytes.len() != want {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!(
                    "range [{start}..{end}) of {} returned {} bytes, expected {want} \
                     (server may not honour Range requests)",
                    self.shown,
                    bytes.len()
                ),
            )));
        }
        Ok(bytes)
    }
}

/// `error` in words, with what it came from in the end where its own words
/// leave that out, as they do for a connection that was refused or a server
/// that sent the request somewhere it may not go.
fn told(error: &opendal::Error) -> String {
    let text = error.to_string();
    match operator::root_cause(error) {
        Some(cause) if !text.contains(&cause) => format!("{text}: {cause}"),
        _ => text,
    }
}

/// Run `request` in a place in `throttle`'s window, and retry a refusal or
/// another temporary failure after a backoff as `retry` allows.
fn throttled<T>(
    throttle: Option<&Arc<Throttle>>,
    retry: Option<RetryPolicy>,
    mut request: impl FnMut() -> opendal::Result<T>,
) -> opendal::Result<T> {
    let mut attempt = 0;
    loop {
        let slot = throttle.map(Throttle::acquire);
        let error = match request() {
            Ok(value) => {
                if let Some(slot) = slot {
                    slot.served();
                }
                return Ok(value);
            }
            Err(e) => e,
        };
        let temporary = error.is_temporary();
        if let Some(slot) = slot
            && temporary
        {
            slot.refused();
        }
        match retry {
            Some(policy) if temporary && attempt < policy.max_times => {
                std::thread::sleep(backoff(&policy, attempt));
                attempt += 1;
            }
            _ => return Err(error),
        }
    }
}

/// The wait before retry `attempt`, doubling from the policy's floor to its
/// ceiling. With jitter it is between half and all of that, so requests
/// refused together do not all ask again together.
fn backoff(policy: &RetryPolicy, attempt: usize) -> Duration {
    let delay = policy.min_delay.saturating_mul(1 << attempt.min(16)).min(policy.max_delay);
    if !policy.jitter {
        return delay;
    }
    let unit = std::collections::hash_map::RandomState::new().hash_one(attempt) as f64 / u64::MAX as f64;
    delay.mul_f64(0.5 + 0.5 * unit)
}

impl std::fmt::Debug for HttpRangeSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpRangeSource")
            .field("url", &self.shown)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl Source for HttpRangeSource {
    fn len(&self) -> u64 {
        self.len
    }

    fn range(&self, offset: u64, len: usize) -> Result<Cow<'_, [u8]>> {
        let end = offset
            .checked_add(len as u64)
            .ok_or_else(|| Error::Parse(format!("offset {offset} + {len} overflows")))?;
        if end > self.len {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!(
                    "read [{offset}..{end}) past end of {} (len {})",
                    self.shown, self.len
                ),
            )));
        }
        if len == 0 {
            // A zero-length range request is meaningless over HTTP, and
            // servers disagree about what to return for one.
            return Ok(Cow::Owned(Vec::new()));
        }
        // A small read is widened to an aligned block and kept, so the burst
        // of neighbouring small reads that always follows costs nothing.
        let block = self.kept_block(offset, end);
        let link = self.link()?;
        let (readahead, landed) = &*link.readahead;
        let on_its_way = {
            let mut ra = held(readahead);
            // Guarded so a source nobody hints to pays one branch, not a scan.
            if !ra.done.is_empty() || !ra.inflight.is_empty() {
                // A fetch that will cover these bytes may be on its way, a
                // hint's or another thread's read of the same block: wait
                // for it, where asking again would fetch the bytes twice.
                // The wait is bounded, so a fetch that never lands costs
                // this read a delay and not its answer.
                let deadline = std::time::Instant::now() + INFLIGHT_WAIT;
                loop {
                    if let Some(bytes) = ra.covering(offset, len) {
                        return Ok(Cow::Owned(bytes));
                    }
                    let left = deadline.saturating_duration_since(std::time::Instant::now());
                    if !ra.awaited(offset, end) || left.is_zero() {
                        break;
                    }
                    ra = blocked(|| landed.wait_timeout(ra, left)).unwrap_or_else(PoisonError::into_inner).0;
                }
            }
            // This read's own block is now on its way, for the next reader.
            block.map(|(start, stop)| OnItsWay::listed(&mut ra, &link.readahead, start..stop))
        };
        if let (Some((start, stop)), Some(on_its_way)) = (block, on_its_way) {
            let fetched = self.fetch(link, start, stop).map(Arc::new);
            on_its_way.land(fetched.as_ref().ok().map(Arc::clone), self.readahead_budget);
            let lo = (offset - start) as usize;
            return Ok(Cow::Owned(fetched?[lo..lo + len].to_vec()));
        }
        Ok(Cow::Owned(self.fetch(link, offset, end)?))
    }

    /// Start the hinted ranges fetching concurrently, so the reads that follow
    /// find them already in hand.
    ///
    /// This is where petunia hides network latency without any `async` in the
    /// reader. Each range becomes a task on the shared runtime, so N round
    /// trips overlap instead of running one at a time behind N blocking `range`
    /// calls. Nothing here blocks and nothing here can fail, and a hint that
    /// never lands means the read pays what it would have anyway.
    ///
    /// Ranges already held, already in flight, past EOF, or larger than the
    /// whole budget are skipped, and at most eight are started per call.
    fn prefetch(&self, ranges: &[Range<u64>]) {
        if self.readahead_budget == 0 || ranges.is_empty() {
            return;
        }
        // A link that cannot be built is the next read's error to report.
        let Ok(link) = self.link() else { return };
        let handle = operator::runtime_handle();
        let mut started = 0usize;
        for r in ranges {
            if started >= MAX_INFLIGHT {
                break;
            }
            let (start, end) = (r.start, r.end.min(self.len));
            if start >= end {
                continue;
            }
            // Fetch the same block the read will ask for, not the caller's
            // exact range - see `coalesced`.
            let (start, end) = self.coalesced(start, end).unwrap_or((start, end));
            let len = (end - start) as usize;
            if len > self.readahead_budget {
                continue;
            }
            let (slot, on_its_way) = {
                let mut ra = held(&link.readahead.0);
                if ra.covers(start, len) || ra.awaited(start, end) {
                    continue;
                }
                // A hint never waits for the window; one that finds it full
                // is dropped, and the read it stood for pays its own way.
                let slot = match &link.throttle {
                    Some(throttle) => match throttle.try_acquire() {
                        Some(slot) => Some(slot),
                        None => break,
                    },
                    None => None,
                };
                (slot, OnItsWay::listed(&mut ra, &link.readahead, start..end))
            };

            let op = link.async_op.clone();
            let key = link.key.clone();
            let permit = slot;
            let budget = self.readahead_budget;
            handle.spawn(async move {
                let opts = opendal::options::ReadOptions {
                    range: (start..end).into(),
                    ..Default::default()
                };
                let fetched = op.read_options(&key, opts).await;
                match (permit, &fetched) {
                    (Some(permit), Ok(_)) => permit.served(),
                    (Some(permit), Err(e)) if e.is_temporary() => permit.refused(),
                    _ => {}
                }
                // A failed hint is dropped silently: the caller is required
                // to issue the real read regardless, and that read reports
                // the error with the context this task doesn't have.
                let bytes = fetched.ok().map(|buf| buf.to_vec()).filter(|bytes| bytes.len() == (end - start) as usize);
                // Landed or failed, a read waiting on this fetch goes on.
                on_its_way.land(bytes.map(Arc::new), budget);
            });
            started += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unknown_scheme() {
        // `sftp` is deliberately *not* ftp: ftp is supported, and a scheme one
        // character away from a supported one is the case most likely to be
        // mis-dispatched.
        let err = HttpRangeSource::open("sftp://example.org/a.svs").expect_err("scheme");
        assert!(matches!(err, Error::UnsupportedFormat(_)), "got {err:?}");
    }

    #[test]
    fn rejects_url_without_an_object_name() {
        let err = HttpRangeSource::open("https://example.org/slides/").expect_err("no object");
        assert!(matches!(err, Error::InvalidFormat(_)), "got {err:?}");
    }

    #[test]
    fn rejects_unparseable_url() {
        assert!(HttpRangeSource::open("not a url").is_err());
    }

    /// The `file` scheme needs no network, so the whole open -> stat -> range
    /// path is exercisable in a unit test.
    ///
    /// It also pins the headline property, that this source hands back owned
    /// bytes where `MmapSource` borrows.
    #[test]
    fn file_scheme_round_trips_and_returns_owned_bytes() {
        let path = std::env::temp_dir().join(format!("petunia-remote-{}.bin", std::process::id()));
        std::fs::write(&path, b"petunia remote range source").expect("write fixture");

        let url = url::Url::from_file_path(&path).expect("absolute path").to_string();
        let src = HttpRangeSource::open(&url).expect("open");
        assert_eq!(src.len(), 27);
        assert_eq!(src.url(), url);

        let got = src.range(8, 6).expect("range");
        assert!(
            matches!(got, Cow::Owned(_)),
            "a fetching source owns its bytes"
        );
        assert_eq!(&*got, b"remote");

        // Same error contract as the local sources: past EOF is an error.
        assert!(src.range(24, 8).is_err());
        assert!(src.range(u64::MAX - 1, 8).is_err());
        assert!(src.range(27, 0).expect("empty range at eof").is_empty());

        let mut buf = [0u8; 6];
        src.read_at(8, &mut buf).expect("read_at");
        assert_eq!(&buf, b"remote");

        let _ = std::fs::remove_file(&path);
    }

    /// An open asks for what is there and makes nothing, neither the file nor
    /// the folder it would lie in.
    #[test]
    fn a_missing_file_is_not_found_and_not_made() {
        let folder = std::env::temp_dir().join(format!("petunia-remote-open-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        for path in [folder.join("a.svs"), folder.join("deep").join("a.svs"), folder.with_extension("svs")] {
            let url = url::Url::from_file_path(&path).expect("absolute path").to_string();
            match HttpRangeSource::open(&url) {
                Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => {}
                other => panic!("{url} is not a missing file: {other:?}"),
            }
            assert!(!folder.exists(), "opening {url} made its folder");
        }
    }
}

#[cfg(test)]
// `prefetch` takes a *slice of ranges*, so `&[1000..2000]` - one range - is
// exactly right. clippy's `single_range_in_vec_init` assumes the `vec![0..n]`
// "did you mean a collected range?" mistake, which does not apply here.
#[allow(clippy::single_range_in_vec_init)]
mod readahead_tests {
    use super::*;

    /// Write a fixture and return `(path, file:// url)`.
    fn fixture(tag: &str, bytes: &[u8]) -> (std::path::PathBuf, String) {
        let path = std::env::temp_dir().join(format!(
            "petunia-readahead-{tag}-{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, bytes).expect("write fixture");
        let url = url::Url::from_file_path(&path).expect("absolute path").to_string();
        (path, url)
    }

    /// Block until `f` holds or the deadline passes.
    ///
    /// The hint is asynchronous by design, so a test that asserts on its effect
    /// has to wait for it, though it must not wait forever, or a regression
    /// becomes a hang.
    fn wait_for(mut f: impl FnMut() -> bool) -> bool {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            if f() {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        false
    }

    /// The request for the size at open is a wait for the network, and the
    /// thread says so as it does for a read.
    #[test]
    fn an_open_says_that_it_waits_for_the_size() {
        use crate::process::WAITS;
        let (path, url) = fixture("open-waits", &[7u8; 64]);
        // The client and the runtime are made first: a thread also says so
        // when it waits for another test to make them.
        HttpRangeSource::open(&url).expect("open");
        let before = WAITS.with(std::cell::Cell::get);
        let src = HttpRangeSource::open(&url).expect("open");
        assert_eq!(src.len(), 64);
        assert_eq!(WAITS.with(std::cell::Cell::get) - before, 1);
        std::fs::remove_file(path).ok();
    }

    /// A hinted range must land in the readahead buffer and then satisfy the
    /// real read with the same bytes the uncached path would return.
    ///
    /// The hint buffers a whole aligned block rather than the caller's exact
    /// range, and the next test pins why. A hint that fetched only what was
    /// asked for could never serve the read that followed, which widens the
    /// same way.
    #[test]
    fn a_hinted_range_is_fetched_and_then_served() {
        let data: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
        let (path, url) = fixture("hit", &data);
        let src = HttpRangeSource::open(&url)
            .expect("open")
            .with_coalesce_block(1024);

        assert_eq!(src.readahead_bytes(), 0, "nothing buffered before a hint");
        src.prefetch(&[1000..2000]);
        // 1000..2000 widens to the aligned blocks 0..1024 and 1024..2048.
        assert!(
            wait_for(|| src.readahead_bytes() == 2048),
            "hinted range never landed (buffered {} bytes)",
            src.readahead_bytes()
        );

        // Served from the buffer, and identical to the file.
        let got = src.range(1200, 300).expect("range");
        assert_eq!(&*got, &data[1200..1500]);

        let _ = std::fs::remove_file(&path);
    }

    /// The hint and the read must agree on the range, not just the offset.
    ///
    /// If `range` widened a small read to an aligned block while `prefetch`
    /// fetched the caller's exact range, the read would look for a block the
    /// hint had never fetched and go to the network anyway, paying for both.
    /// Nothing local observes that, and over HTTP a hinted pan then costs
    /// *more* requests than an unhinted one.
    #[test]
    fn a_hint_covers_the_block_the_read_will_ask_for() {
        let data: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
        let (path, url) = fixture("agree", &data);
        let src = HttpRangeSource::open(&url)
            .expect("open")
            .with_coalesce_block(1024);

        // A tile-sized hint well inside one block.
        src.prefetch(&[1100..1200]);
        assert!(
            wait_for(|| src.readahead_bytes() == 1024),
            "hint did not widen to the block a read would use (buffered {})",
            src.readahead_bytes()
        );

        // The read finds it, and - the actual point - reading a *different*
        // offset in the same block finds it too. That neighbour reuse is what
        // makes a walk cost one request per block instead of one per tile.
        assert_eq!(&*src.range(1100, 100).expect("hinted"), &data[1100..1200]);
        assert_eq!(&*src.range(1500, 64).expect("neighbour"), &data[1500..1564]);
        assert_eq!(
            src.readahead_bytes(),
            1024,
            "a read inside a hinted block fetched again"
        );

        let _ = std::fs::remove_file(&path);
    }

    /// Everything the hint cannot help with must fall through to a real read
    /// rather than return wrong bytes. Two shapes qualify, a request the buffer
    /// only partly covers and one outside it entirely.
    #[test]
    fn partial_and_uncovered_requests_fall_through_correctly() {
        let data: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
        let (path, url) = fixture("miss", &data);
        // Coalescing off, so the hint buffers exactly 1000..2000 and the
        // partial-coverage rule is what is under test rather than block
        // alignment.
        let src = HttpRangeSource::open(&url)
            .expect("open")
            .with_coalesce_block(0);
        src.prefetch(&[1000..2000]);
        assert!(wait_for(|| src.readahead_bytes() == 1000));

        // Straddles the end of the buffered range.
        assert_eq!(&*src.range(1900, 300).expect("straddle"), &data[1900..2200]);
        // Nowhere near it.
        assert_eq!(&*src.range(0, 64).expect("before"), &data[0..64]);
        // Exactly the buffered range.
        assert_eq!(&*src.range(1000, 1000).expect("exact"), &data[1000..2000]);

        let _ = std::fs::remove_file(&path);
    }

    /// The hint is advisory, so nonsense ranges must be dropped quietly, never
    /// panic, and never poison later reads.
    #[test]
    fn out_of_range_and_oversized_hints_are_ignored() {
        let data = vec![9u8; 512];
        let (path, url) = fixture("bad", &data);
        let src = HttpRangeSource::open(&url)
            .expect("open")
            .with_readahead_budget(256);

        src.prefetch(&[]);
        src.prefetch(&[600..700]); // wholly past EOF
        src.prefetch(&[400..u64::MAX]); // clamped to EOF, then too big for the budget
        src.prefetch(&[100..100]); // empty
        src.prefetch(&[0..400]); // larger than the 256-byte budget

        assert_eq!(&*src.range(0, 512).expect("read still works"), &data[..]);

        let _ = std::fs::remove_file(&path);
    }

    /// A zero budget makes hints do nothing while reads still work.
    #[test]
    fn a_zero_budget_disables_readahead() {
        let data = vec![3u8; 256];
        let (path, url) = fixture("off", &data);
        let src = HttpRangeSource::open(&url)
            .expect("open")
            .with_readahead_budget(0);
        src.prefetch(&[0..128]);
        // Nothing to wait for - assert it stays empty rather than racing.
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(src.readahead_bytes(), 0);
        assert_eq!(&*src.range(0, 128).expect("range"), &data[0..128]);
        let _ = std::fs::remove_file(&path);
    }

    /// Many threads reading small ranges of one block at once all get their
    /// bytes, and the block is kept once, however their fetches fall.
    #[test]
    fn concurrent_reads_of_one_block_keep_one_copy() {
        let data: Vec<u8> = (0..8192u32).map(|i| (i * 7 % 253) as u8).collect();
        let (path, url) = fixture("flight", &data);
        for _ in 0..20 {
            let src = Arc::new(HttpRangeSource::open(&url).expect("open").with_coalesce_block(1024));
            let readers: Vec<_> = (0..8u64)
                .map(|t| {
                    let (src, data) = (Arc::clone(&src), data.clone());
                    std::thread::spawn(move || {
                        for k in 0..16u64 {
                            let at = 2048 + (t * 37 + k * 11) % 1000;
                            assert_eq!(&*src.range(at, 16).expect("range"), &data[at as usize..at as usize + 16]);
                        }
                    })
                })
                .collect();
            for r in readers {
                r.join().expect("a reader");
            }
            assert_eq!(src.readahead_bytes(), 1024, "one copy of the one block read");
            let ra = src.link().unwrap().readahead.0.lock().unwrap();
            assert!(ra.inflight.is_empty(), "nothing left on its way");
        }
        let _ = std::fs::remove_file(&path);
    }

    /// A source reads on in a forked child, whose copy of the parent's state
    /// has a lock that is never released and a fetch that never lands, and in
    /// a child of that one.
    #[test]
    fn a_source_reads_in_a_child_of_the_process_that_opened_it() {
        let data: Vec<u8> = (0..8192u32).map(|i| (i * 11 % 251) as u8).collect();
        let (path, url) = fixture("fork", &data);
        let src = HttpRangeSource::open(&url).expect("open").with_coalesce_block(1024);
        for _ in 0..3 {
            assert_eq!(&*src.range(100, 50).expect("read"), &data[100..150]);
            assert_eq!(src.readahead_bytes(), 1024);
            let mut held = src.link().unwrap().readahead.0.lock().unwrap();
            held.inflight.push(4096..5120);
            src.link.fork();
            assert_eq!(src.readahead_bytes(), 0, "the parent's buffer is not the child's");
            assert_eq!(&*src.range(4100, 50).expect("read"), &data[4100..4150]);
            src.prefetch(&[7000..7100]);
            assert!(wait_for(|| src.readahead_bytes() == 2048), "a hint lands in the child");
            drop(held);
            src.link.fork();
        }
        let _ = std::fs::remove_file(&path);
    }

    /// A small read is widened to a block only when the block can be kept.
    /// One over the budget would be fetched whole for every small read in
    /// it, and thrown away each time.
    #[test]
    fn a_block_that_cannot_be_kept_is_not_fetched() {
        let data: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
        let (path, url) = fixture("budget", &data);
        let open = |block, budget| HttpRangeSource::open(&url).expect("open").with_coalesce_block(block).with_readahead_budget(budget);
        assert_eq!(open(1024, 1024).kept_block(100, 150), Some((0, 1024)));
        assert_eq!(open(1024, 2048).kept_block(1000, 1100), Some((0, 2048)));
        assert_eq!(open(1024, 1023).kept_block(100, 150), None);
        assert_eq!(open(1024, 1024).kept_block(1000, 1100), None, "two blocks are over a budget of one");
        assert_eq!(open(1024, 0).kept_block(100, 150), None);
        assert_eq!(open(0, 1024).kept_block(100, 150), None);

        let small = open(1024, 512);
        for _ in 0..3 {
            assert_eq!(&*small.range(100, 50).expect("range"), &data[100..150]);
        }
        assert_eq!(small.readahead_bytes(), 0);
        let _ = std::fs::remove_file(&path);
    }

    /// The same over a server, which sees what is asked of it. That is the
    /// bytes of the read and no more when the block cannot be kept, and the
    /// block once when it can.
    #[test]
    fn a_read_asks_a_server_for_no_more_than_it_keeps() {
        use crate::testing::{Answer, Server};
        let data: &'static [u8] = Box::leak((0..4096u32).map(|i| (i % 251) as u8).collect::<Vec<u8>>().into_boxed_slice());
        let Some(server) = Server::start(move |asked| Answer::of(data, asked)) else { return };
        let ranges = |server: &Server| -> Vec<String> {
            server.asked().iter().filter_map(|asked| asked.header("range").map(str::to_string)).collect()
        };
        let small = HttpRangeSource::open(&server.url("/slide.bin")).expect("open").with_coalesce_block(1024).with_readahead_budget(512);
        assert_eq!(&*small.range(100, 50).expect("range"), &data[100..150]);
        assert_eq!(&*small.range(200, 50).expect("range"), &data[200..250]);
        assert_eq!(ranges(&server), ["bytes=100-149", "bytes=200-249"]);

        let kept = HttpRangeSource::open(&server.url("/slide.bin")).expect("open").with_coalesce_block(1024).with_readahead_budget(1024);
        assert_eq!(&*kept.range(1100, 50).expect("range"), &data[1100..1150]);
        assert_eq!(&*kept.range(1200, 50).expect("range"), &data[1200..1250]);
        assert_eq!(ranges(&server)[2..], ["bytes=1024-2047"]);
    }

    /// A source shows its URL, in `Debug` and in its errors, without the
    /// password in it, and still opens what its forked children open by.
    #[test]
    fn a_source_shows_its_url_without_the_password() {
        use crate::testing::{Answer, Server};
        let Some(server) = Server::start(|asked| Answer::of(b"sixteen bytes it is", asked)) else { return };
        let url = format!("http://ada:hunter2@127.0.0.1:{}/slides/a.svs", server.port);
        let source = HttpRangeSource::open(&url).expect("open");
        assert_eq!(source.url(), url);
        let shown = format!("ada:<redacted>@127.0.0.1:{}/slides/a.svs", server.port);
        let debug = format!("{source:?}");
        assert!(debug.contains(&shown) && !debug.contains("hunter2"), "{debug}");
        let past = source.range(10, 100).expect_err("past the end").to_string();
        assert!(past.contains(&shown) && !past.contains("hunter2"), "{past}");

        let missing = format!("http://ada:hunter2@127.0.0.1:{}/missing/", server.port);
        let refused = HttpRangeSource::open(&missing).expect_err("no object").to_string();
        assert!(!refused.contains("hunter2"), "{refused}");
    }

    /// A fetch that panics is taken off the list of those on their way, so
    /// that the reads after it do not wait for bytes nobody is bringing.
    #[test]
    fn a_fetch_that_panics_is_not_waited_for() {
        let data: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
        let (path, url) = fixture("panic", &data);
        let src = HttpRangeSource::open(&url).expect("open").with_coalesce_block(1024);
        // A read from inside the runtime panics where it would have to
        // block the thread that drives its own request.
        let read = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            operator::runtime_handle().block_on(async { src.range(100, 50).map(|bytes| bytes.len()) })
        }));
        assert!(read.is_err(), "the read is expected to panic there, and gave {read:?}");
        assert!(held(&src.link().unwrap().readahead.0).inflight.is_empty(), "the fetch is still listed");
        let asked = std::time::Instant::now();
        assert_eq!(&*src.range(100, 50).expect("range"), &data[100..150]);
        assert!(asked.elapsed() < INFLIGHT_WAIT / 2, "the read waited for the fetch that panicked");
        let _ = std::fs::remove_file(&path);
    }

    /// A thread that panics while it holds the readahead takes no later read
    /// down with it.
    #[test]
    fn the_readahead_outlives_a_thread_that_panicked_with_it() {
        let data: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
        let (path, url) = fixture("poison", &data);
        let src = Arc::new(HttpRangeSource::open(&url).expect("open").with_coalesce_block(1024));
        assert_eq!(&*src.range(100, 50).expect("range"), &data[100..150]);
        let panicked = {
            let src = Arc::clone(&src);
            std::thread::spawn(move || {
                let _held = src.link().unwrap().readahead.0.lock().unwrap();
                panic!("with the readahead locked");
            })
        };
        assert!(panicked.join().is_err());
        assert!(src.link().unwrap().readahead.0.is_poisoned());
        assert_eq!(src.readahead_bytes(), 1024);
        assert_eq!(&*src.range(120, 50).expect("a kept block"), &data[120..170]);
        assert_eq!(&*src.range(2100, 50).expect("a new block"), &data[2100..2150]);
        src.prefetch(&[3100..3200]);
        assert!(wait_for(|| src.readahead_bytes() == 3072), "a hint lands");
        let _ = std::fs::remove_file(&path);
    }

    /// A fetch that lands twice is kept once.
    #[test]
    fn a_block_inserted_twice_is_counted_once() {
        let mut ra = Readahead::default();
        ra.insert(1024, Arc::new(vec![1u8; 1024]), 1 << 20);
        ra.insert(1024, Arc::new(vec![1u8; 1024]), 1 << 20);
        ra.insert(1100, Arc::new(vec![1u8; 100]), 1 << 20);
        assert_eq!((ra.done.len(), ra.used_bytes), (1, 1024));
        assert!(ra.covers(1500, 500) && !ra.covers(1500, 600) && !ra.covers(1000, 100));
        ra.inflight.push(4096..8192);
        assert!(ra.awaited(5000, 6000) && !ra.awaited(4000, 5000));
        ra.landed(4096, 8192);
        assert!(!ra.awaited(5000, 6000));
    }

    /// Hinting the same range repeatedly must not stack up requests or grow
    /// the buffer past one copy.
    #[test]
    fn repeated_hints_for_one_range_are_deduplicated() {
        let data = vec![5u8; 4096];
        let (path, url) = fixture("dedup", &data);
        let src = HttpRangeSource::open(&url)
            .expect("open")
            .with_coalesce_block(0);
        for _ in 0..10 {
            src.prefetch(&[0..1024]);
        }
        assert!(wait_for(|| src.readahead_bytes() == 1024));
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(
            src.readahead_bytes(),
            1024,
            "the same range was buffered more than once"
        );
        let _ = std::fs::remove_file(&path);
    }
}
