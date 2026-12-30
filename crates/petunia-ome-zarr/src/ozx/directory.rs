// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The central directory of a `.ozx` archive, which is read from its end and
//! may be walked in parts.

use std::borrow::Cow;
use std::collections::HashMap;

use petunia_core::Source;

use crate::error::Error;

/// The location of one entry's bytes and the way they are stored.
#[derive(Clone, Copy)]
pub(super) struct Entry {
    /// Absolute file offset of the payload, past its local file header.
    pub(super) offset: u64,
    /// Bytes as they sit in the archive, the deflated length for a DEFLATE
    /// entry and the same as `size` for a STORED one.
    pub(super) stored: u64,
    /// Bytes the key's value has once decompressed.
    pub(super) size: u64,
    /// The CRC-32 of the key's value.
    pub(super) crc: u32,
    /// Compression method 8 (DEFLATE) rather than 0 (STORED).
    pub(super) deflated: bool,
}

impl Entry {
    /// `value` held to the CRC-32 the directory gives for `key`.
    pub(super) fn check<T: AsRef<[u8]>>(&self, key: &str, value: T) -> Result<T, Error> {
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
pub(super) struct ParseState {
    /// Resolved Zarr-key -> [`Entry`] map.
    ///
    /// Populated eagerly with `zarr.json` entries when the archive declares
    /// `jsonFirst`; lazily augmented with chunk entries on first miss. For
    /// non-jsonFirst archives the map is fully populated at open time and
    /// `walker` is `None`.
    pub(super) entries: HashMap<String, Entry>,
    /// `Some(walker)` while there are still CD entries to consume.
    ///
    /// `None` once the CD has been fully walked (either at open time for
    /// non-jsonFirst archives, or on the first lookup miss after open for
    /// jsonFirst archives).
    ///
    /// Boxed: it is there only until the walk ends, and the store is no
    /// larger for carrying it.
    pub(super) walker: Option<Box<CdWalker>>,
}

/// Resumable position inside the central directory.
///
/// Carries the LFH-skip probe state across the eager/lazy phase boundary so the
/// optimisation continues to apply during the lazy walk without re-running the
/// probe, and carries the fetched directory window so the lazy phase resumes
/// without re-reading what the eager phase already has.
pub(super) struct CdWalker {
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

pub(super) const SIG_LFH: u32 = 0x0403_4b50;

pub(super) const SIG_CDFH: u32 = 0x0201_4b50;

pub(super) const SIG_EOCD: u32 = 0x0605_4b50;

const SIG_EOCD64_LOCATOR: u32 = 0x0706_4b50;

const SIG_EOCD64: u32 = 0x0606_4b50;

/// Compression method 0, where the payload is the value.
pub(super) const METHOD_STORED: u16 = 0;

/// Compression method 8, raw DEFLATE with no zlib header.
pub(super) const METHOD_DEFLATE: u16 = 8;

/// `PK\x06\x06` ZIP64 end-of-central-directory record fixed prefix length,
/// before the variable-length comment.
const EOCD64_FIXED_LEN: usize = 56;

/// EOCD record fixed prefix size (no comment).
pub(super) const EOCD_FIXED_LEN: usize = 22;

/// How far back from EOF the EOCD record can start, being the fixed record
/// plus the longest archive comment a 16-bit length field can describe.
const EOCD_SEARCH_LEN: usize = 65_535 + EOCD_FIXED_LEN;

/// First guess at how far back the EOCD is.
///
/// Comfortably past any real archive comment (RFC-9's `jsonFirst` blob is 75
/// bytes) and one page on every target.
pub(super) const EOCD_PROBE_LEN: usize = 4096;

/// The span of the central directory pulled per read.
///
/// Sized to match `petunia-remote`'s coalescing block, so one window is one
/// request over the network and one `memcpy` over a local mapping. Windows
/// rather than the whole directory because a non-sharded archive's CD can run
/// to hundreds of megabytes, and a metadata-only open must not pay for the
/// part it will never walk.
pub(super) const CD_WINDOW: usize = 256 * 1024;

fn read_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

pub(super) fn read_u32(buf: &[u8], off: usize) -> u32 {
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
pub(super) enum StepResult {
    Advanced,
    Pause,
    Done,
}

/// How many entries must agree on their local-file-header geometry before the
/// rest are computed from the central directory alone.
///
/// See the module docs.
pub(super) const PROBE_THRESHOLD: usize = 5;

/// Build a fresh `ParseState` for a freshly-opened archive.
///
/// When the archive's EOCD comment declares `jsonFirst: true`, the eager walk
/// stops at the first chunk-like entry and the remainder is left for the lazy
/// phase.
pub(super) fn open_state(src: &dyn Source) -> Result<ParseState, String> {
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
pub(super) fn parse_cd_step(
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
