// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! OLE2 Compound File Binary walker, the container ZVI is stored in.
//!
//! CFB is structured storage, meaning a filesystem in a file, with named
//! storages holding named streams. A ZVI is one of these, and this module
//! resolves a path like `/Image/Item(3)/Contents` to bytes.
//!
//! Three structures matter.
//!
//! - The FAT, a flat array of `u32` next-sector links. A stream's bytes are
//!   the concatenation of its sector chain, and sectors need not be contiguous
//!   or ordered. Sector `n` starts at file offset `(n + 1) * sector_size`,
//!   because sector numbering excludes the 512-byte header.
//! - The miniFAT, the same idea at 64-byte granularity for streams under the
//!   header's `mini_cutoff`. Mini sectors are addressed inside the root entry's
//!   own stream, itself a normal FAT chain, so a small stream costs two levels
//!   of indirection. ZVI keeps its tag tables there and its pixel planes in the
//!   FAT.
//! - The directory, a stream of 128-byte entries forming a red-black tree of
//!   siblings per storage. This only walks it, never balances it.
//!
//! Both container versions occur in practice, with 512-byte and 4096-byte
//! sectors. Nothing here hard-codes a sector size; the stride comes from the
//! header's sector shift.
//!
//! Everything is bounds-checked and cycle-guarded, so a corrupt chain produces
//! [`Error::InvalidFormat`] rather than a hang or a panic. A FAT is a linked
//! list read straight out of the file, so a single bad `u32` is an infinite
//! loop unless someone counts.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use petunia_core::{Error, Result, Source};

/// `D0 CF 11 E0 A1 B1 1A E1`, the "docfile" CFB magic.
pub const MAGIC: [u8; 8] = [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];

const ENDOFCHAIN: u32 = 0xFFFF_FFFE;
const FREESECT: u32 = 0xFFFF_FFFF;
/// Entries per DIFAT sector are `sector_size/4 - 1`; the last `u32` is the
/// link to the next DIFAT sector.
const DIFAT_IN_HEADER: usize = 109;
const DIR_ENTRY_SIZE: usize = 128;

/// Object type of a directory entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryKind {
    Storage,
    Stream,
    Root,
}

/// One directory entry, either a named storage or a named stream.
#[derive(Debug, Clone)]
pub struct Entry {
    pub name: String,
    pub kind: EntryKind,
    left: i32,
    right: i32,
    child: i32,
    /// First sector of this stream's chain (FAT or miniFAT, per `size`).
    start: u32,
    pub size: u64,
}

fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn i32_at(b: &[u8], o: usize) -> i32 {
    i32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn u64_at(b: &[u8], o: usize) -> u64 {
    let mut v = [0u8; 8];
    v.copy_from_slice(&b[o..o + 8]);
    u64::from_le_bytes(v)
}

fn bad(msg: impl Into<String>) -> Error {
    Error::InvalidFormat(format!("ZVI compound file: {}", msg.into()))
}

/// The FAT, the next-sector link of every sector.
enum Fat {
    /// Read from the FAT's own sectors, at these file offsets, `per` links a
    /// sector.
    InPlace { sectors: Vec<u64>, per: usize },
    /// Read once and held.
    Held(Vec<u32>),
}

impl Fat {
    fn len(&self) -> usize {
        match self {
            Fat::InPlace { sectors, per } => sectors.len() * per,
            Fat::Held(fat) => fat.len(),
        }
    }
}

/// A walk's view of the FAT, holding the run of FAT sectors it last read.
///
/// Chains run through the FAT mostly in order, and a file's FAT sectors mostly
/// sit side by side, so one read of up to [`FAT_WINDOW`] bytes serves many
/// links.
struct FatCursor<'a> {
    fat: &'a Fat,
    source: &'a dyn Source,
    /// The first FAT sector the window holds, how many, and their bytes.
    window: Option<(usize, usize, Cow<'a, [u8]>)>,
}

/// The most a [`FatCursor`] reads at a time.
const FAT_WINDOW: usize = 64 << 10;

impl<'a> FatCursor<'a> {
    fn new(fat: &'a Fat, source: &'a dyn Source) -> Self {
        FatCursor { fat, source, window: None }
    }

    /// The link of sector `i`, or `None` past the end of the FAT.
    fn get(&mut self, i: usize) -> Result<Option<u32>> {
        let (sectors, per) = match self.fat {
            Fat::Held(fat) => return Ok(fat.get(i).copied()),
            Fat::InPlace { sectors, per } => (sectors, *per),
        };
        let s = i / per;
        if s >= sectors.len() {
            return Ok(None);
        }
        let held = self.window.as_ref().is_some_and(|(first, n, _)| (*first..first + n).contains(&s));
        if !held {
            // The run of FAT sectors from `s` that lie next to each other.
            let size = per * 4;
            let max = (FAT_WINDOW / size).max(1);
            let n = 1 + sectors[s + 1..].iter().take(max - 1).zip(1u64..).take_while(|&(&at, k)| at == sectors[s] + k * size as u64).count();
            self.window = Some((s, n, self.source.range(sectors[s], n * size)?));
        }
        let (first, _, bytes) = self.window.as_ref().expect("window was just filled");
        Ok(Some(u32_at(bytes, ((s - first) * per + i % per) * 4)))
    }
}

/// An opened compound file, holding the header, FAT, miniFAT and directory.
pub struct Cfb {
    source: Arc<dyn Source>,
    sector_size: usize,
    mini_sector_size: usize,
    mini_cutoff: u64,
    fat: Fat,
    minifat: Vec<u32>,
    entries: Vec<Entry>,
    /// Full path (`/Image/Item(0)/Contents`) to directory-entry index.
    paths: HashMap<String, usize>,
    /// Sector chain of the root entry's stream, the mini-sector container.
    mini_chain: Chain,
    /// How many sectors the file holds, which no chain can outnumber.
    sectors: usize,
}

impl Cfb {
    /// True when `head` starts with the CFB magic.
    ///
    /// Cheap enough to run on any candidate file; says nothing about whether
    /// the contents are a ZVI.
    pub fn has_magic(head: &[u8]) -> bool {
        head.len() >= 8 && head[..8] == MAGIC
    }

    pub fn open(source: Arc<dyn Source>) -> Result<Self> {
        let header = source.range(0, 512)?.into_owned();
        if !Cfb::has_magic(&header) {
            return Err(bad("bad magic (not a compound file)"));
        }
        let sector_shift = u16_at(&header, 30);
        let mini_shift = u16_at(&header, 32);
        // v3 uses 512-byte sectors, v4 uses 4096. Anything else is corrupt:
        // the shift is an exponent, so a wrong value is a wildly wrong stride.
        if !(7..=24).contains(&sector_shift) || !(2..=sector_shift).contains(&mini_shift) {
            return Err(bad(format!(
                "implausible sector shifts (sector 2^{sector_shift}, mini 2^{mini_shift})"
            )));
        }
        let sector_size = 1usize << sector_shift;
        let mini_sector_size = 1usize << mini_shift;

        let n_fat_sectors = u32_at(&header, 44) as usize;
        let first_dir = u32_at(&header, 48);
        let mini_cutoff = u32_at(&header, 56) as u64;
        let first_minifat = u32_at(&header, 60);
        let n_minifat = u32_at(&header, 64) as usize;
        let first_difat = u32_at(&header, 68);
        let n_difat = u32_at(&header, 72) as usize;

        // Total sectors in the file, the bound every chain walk is checked
        // against. Sector n lives at (n+1)*sector_size, so the count is
        // (len - header) / sector_size rounded down.
        let whole = source.len().saturating_sub(sector_size.max(512) as u64) / sector_size as u64;
        let total_sectors = usize::try_from(whole).unwrap_or(usize::MAX).saturating_add(1);

        let mut cfb = Cfb {
            source,
            sector_size,
            mini_sector_size,
            mini_cutoff,
            fat: Fat::Held(Vec::new()),
            minifat: Vec::new(),
            entries: Vec::new(),
            paths: HashMap::new(),
            mini_chain: Chain::default(),
            sectors: total_sectors,
        };

        // ---- DIFAT: the list of sectors that hold the FAT ----------------
        let mut difat: Vec<u32> = (0..DIFAT_IN_HEADER)
            .map(|i| u32_at(&header, 76 + i * 4))
            .collect();
        let per_difat = sector_size / 4 - 1;
        let mut next = first_difat;
        let mut guard = 0usize;
        while next != ENDOFCHAIN && next != FREESECT && guard <= n_difat && guard < total_sectors {
            let s = cfb.read_sector(next)?;
            for i in 0..per_difat {
                difat.push(u32_at(&s, i * 4));
            }
            next = u32_at(&s, per_difat * 4);
            guard += 1;
        }
        difat.retain(|&d| d != FREESECT && d != ENDOFCHAIN);
        difat.truncate(n_fat_sectors);

        // ---- FAT ---------------------------------------------------------
        // Over a source resident in memory the FAT stays in its sectors and
        // each link is read where it is; any other source reads it here.
        if difat.is_empty() {
            return Err(bad("no FAT sectors"));
        }
        // The FAT's sectors are among the file's, so a longer list names
        // some of them again, and the FAT read from it would be larger than
        // the file.
        if difat.len() > total_sectors {
            return Err(bad(format!(
                "{} FAT sectors listed in a file of {total_sectors} sectors",
                difat.len()
            )));
        }
        let mut sectors = Vec::with_capacity(difat.len());
        for &fs in &difat {
            let at = (fs as u64 + 1)
                .checked_mul(sector_size as u64)
                .ok_or_else(|| bad("sector offset overflow"))?;
            if at.saturating_add(sector_size as u64) > cfb.source.len() {
                return Err(bad(format!("FAT sector {fs} past the end of the file")));
            }
            sectors.push(at);
        }
        cfb.fat = if cfb.source.is_local() {
            Fat::InPlace { sectors, per: sector_size / 4 }
        } else {
            let mut fat = Vec::with_capacity(difat.len() * (sector_size / 4));
            for &at in &sectors {
                let s = cfb.source.range(at, sector_size)?;
                fat.extend((0..sector_size / 4).map(|i| u32_at(&s, i * 4)));
            }
            Fat::Held(fat)
        };

        // ---- miniFAT -----------------------------------------------------
        let minifat_chain = cfb.chain(first_minifat, n_minifat.max(1))?;
        cfb.minifat = Vec::with_capacity(minifat_chain.len() * (sector_size / 4));
        for &ms in &minifat_chain {
            let s = cfb.read_sector(ms)?;
            for i in 0..sector_size / 4 {
                cfb.minifat.push(u32_at(&s, i * 4));
            }
        }

        // ---- directory ---------------------------------------------------
        let dir_chain = cfb.chain(first_dir, cfb.fat.len())?;
        let mut dir = Vec::with_capacity(dir_chain.len() * sector_size);
        for &ds in &dir_chain {
            dir.extend_from_slice(&cfb.read_sector(ds)?);
        }
        cfb.entries = parse_directory(&dir)?;
        // A version 3 file (512-byte sectors) states a stream's size in 32
        // bits, and writers leave anything in the 32 above them.
        if sector_shift == 9 {
            for e in &mut cfb.entries {
                e.size &= 0xFFFF_FFFF;
            }
        }
        if cfb.entries.is_empty() {
            return Err(bad("empty directory"));
        }
        // The root entry's own chain is the mini-stream container.
        let root_start = cfb.entries[0].start;
        cfb.mini_chain = Chain::new(&cfb.chain(root_start, cfb.fat.len())?);
        cfb.paths = build_paths(&cfb.entries);
        Ok(cfb)
    }

    fn read_sector(&self, n: u32) -> Result<Vec<u8>> {
        let off = (n as u64 + 1)
            .checked_mul(self.sector_size as u64)
            .ok_or_else(|| bad("sector offset overflow"))?;
        Ok(self.source.range(off, self.sector_size)?.into_owned())
    }

    /// Follow a FAT chain from `start`, refusing to exceed `limit` links, or
    /// the file's sector count where that is fewer.
    ///
    /// The limit is what makes a corrupt file terminate. A chain can visit at
    /// most every sector once, so anything longer is a cycle. The FAT's own
    /// length is no bound. A DIFAT can list one FAT sector many times, which
    /// makes the FAT look far longer than the file it describes.
    fn chain(&self, start: u32, limit: usize) -> Result<Vec<u32>> {
        let limit = limit.min(self.sectors);
        let mut out = Vec::new();
        let mut fat = FatCursor::new(&self.fat, &*self.source);
        let mut n = start;
        while n != ENDOFCHAIN && n != FREESECT {
            let idx = n as usize;
            let Some(link) = fat.get(idx)? else {
                return Err(bad(format!(
                    "sector {n} past end of FAT ({} entries)",
                    self.fat.len()
                )));
            };
            out.push(n);
            if out.len() > limit {
                return Err(bad("cyclic or over-long sector chain"));
            }
            n = link;
        }
        Ok(out)
    }

    fn mini_chain_of(&self, start: u32) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        let mut n = start;
        while n != ENDOFCHAIN && n != FREESECT {
            let idx = n as usize;
            if idx >= self.minifat.len() {
                return Err(bad(format!(
                    "mini sector {n} past end of miniFAT ({} entries)",
                    self.minifat.len()
                )));
            }
            out.push(n);
            if out.len() > self.minifat.len() {
                return Err(bad("cyclic mini-sector chain"));
            }
            n = self.minifat[idx];
        }
        Ok(out)
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// Every resolved path in the file, e.g. `/Image/Item(0)/Contents`.
    pub fn paths(&self) -> impl Iterator<Item = &str> {
        self.paths.keys().map(String::as_str)
    }

    pub fn entry(&self, path: &str) -> Option<&Entry> {
        self.paths.get(path).map(|&i| &self.entries[i])
    }

    pub fn exists(&self, path: &str) -> bool {
        self.paths.contains_key(path)
    }

    /// Whole contents of a stream.
    ///
    /// Used for the tag tables and headers, which are kilobytes. Pixel planes
    /// go through [`Plan`] + [`Cfb::read_plan`] instead, so a region read
    /// copies the rows it wants and not the whole plane.
    pub fn read_all(&self, path: &str) -> Result<Vec<u8>> {
        let e = self
            .entry(path)
            .ok_or_else(|| Error::MissingField(format!("ZVI stream {path:?}")))?;
        let size = e.size;
        // A stream is held in the file's sectors, so one longer than the file
        // is a damaged entry, and no buffer is made for it.
        if size > self.source.len() {
            return Err(bad(format!("stream {path:?} of {size} bytes in a file of {}", self.source.len())));
        }
        let mut out = vec![0u8; addressed(path, size)?];
        self.read_into(e, 0, &mut out)?;
        Ok(out)
    }

    /// Pre-resolved sector chain for a stream, so later range reads are index
    /// lookups rather than repeated chain walks.
    ///
    /// Worth it because a mosaic plane is ~5600 sectors and a region read
    /// touches several planes many times over; re-walking per read would make
    /// tile iteration quadratic in the plane size.
    pub fn plan(&self, path: &str) -> Result<Plan> {
        let e = self
            .entry(path)
            .ok_or_else(|| Error::MissingField(format!("ZVI stream {path:?}")))?;
        let mini = e.size < self.mini_cutoff;
        let chain = if mini {
            self.mini_chain_of(e.start)?
        } else {
            self.chain(e.start, self.fat.len())?
        };
        Ok(Plan { chain: Chain::new(&chain), size: e.size, mini })
    }

    /// Read `buf.len()` bytes at `offset` within a planned stream.
    ///
    /// Sectors that happen to be consecutive in the file are fetched as one
    /// range. A ZVI plane is stored uncompressed, so a full-plane read is
    /// megabytes, and at 512 bytes a sector a per-sector loop issues thousands
    /// of [`Source::range`] calls for bytes that are already adjacent. CFB
    /// writers allocate sequentially in the common case, so the runs are
    /// usually the whole stream, and on a remote source that is the difference
    /// between thousands of requests and one.
    pub fn read_plan(&self, plan: &Plan, offset: u64, buf: &mut [u8]) -> Result<()> {
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or_else(|| bad("read offset overflow"))?;
        if end > plan.size {
            return Err(bad(format!(
                "read of {} bytes at {offset} past stream end {}",
                buf.len(),
                plan.size
            )));
        }
        let unit = if plan.mini { self.mini_sector_size } else { self.sector_size };
        let mut done = 0usize;
        let mut pos = offset;
        while done < buf.len() {
            let idx = usize::try_from(pos / unit as u64).map_err(|_| bad(format!("a read at {pos}, past any chain")))?;
            let within = (pos % unit as u64) as usize;
            let sector = plan
                .chain
                .get(idx)
                .ok_or_else(|| bad(format!("sector index {idx} past end of chain")))?;
            let base = self.unit_offset(plan, sector)?;

            // Extend across as many following sectors as are physically
            // adjacent to this one.
            let mut run = unit - within;
            let mut prev = sector;
            let mut k = idx + 1;
            while run < buf.len() - done
                && let Some(next) = plan.chain.get(k)
                && next == prev + 1
                && self.unit_offset(plan, next)? == base + (run + within) as u64
            {
                run += unit;
                prev = next;
                k += 1;
            }
            let take = run.min(buf.len() - done);
            self.source.read_at(base + within as u64, &mut buf[done..done + take])?;
            done += take;
            pos += take as u64;
        }
        Ok(())
    }

    /// File offset of one addressing unit, either a FAT sector or a mini sector
    /// resolved through the root entry's stream.
    fn unit_offset(&self, plan: &Plan, unit: u32) -> Result<u64> {
        if plan.mini {
            self.mini_sector_offset(unit)
        } else {
            Ok((unit as u64 + 1) * self.sector_size as u64)
        }
    }

    /// File offset of a mini sector, indexed into the root entry's stream,
    /// which is itself a FAT chain.
    fn mini_sector_offset(&self, mini: u32) -> Result<u64> {
        let byte = mini as u64 * self.mini_sector_size as u64;
        let idx = (byte / self.sector_size as u64) as usize;
        let within = byte % self.sector_size as u64;
        let sector = self
            .mini_chain
            .get(idx)
            .ok_or_else(|| bad(format!("mini sector {mini} past end of mini stream")))?;
        Ok((sector as u64 + 1) * self.sector_size as u64 + within)
    }

    fn read_into(&self, e: &Entry, offset: u64, buf: &mut [u8]) -> Result<()> {
        let mini = e.size < self.mini_cutoff;
        let chain = if mini {
            self.mini_chain_of(e.start)?
        } else {
            self.chain(e.start, self.fat.len())?
        };
        let plan = Plan { chain: Chain::new(&chain), size: e.size, mini };
        self.read_plan(&plan, offset, buf)
    }
}

/// The length of a stream of `size` bytes that is read whole.
///
/// # Errors
///
/// [`Error::InvalidFormat`] for more bytes than a buffer holds, which on a
/// 32-bit target is a stream of 2 GiB.
fn addressed(path: &str, size: u64) -> Result<usize> {
    isize::try_from(size).map(isize::unsigned_abs).map_err(|_| bad(format!("stream {path:?} of {size} bytes is more than a buffer holds")))
}

/// A stream's resolved sector chain.
///
/// See [`Cfb::plan`].
#[derive(Debug, Clone)]
pub struct Plan {
    chain: Chain,
    pub size: u64,
    mini: bool,
}

/// A sector chain, kept as its runs of consecutive sectors.
///
/// CFB writers allocate sequentially in the common case, so the thousands of
/// sectors of a plane's stream are usually a single run.
#[derive(Debug, Clone, Default)]
struct Chain {
    /// `(position in the chain, sector)` where each run starts.
    runs: Vec<(u32, u32)>,
    len: usize,
}

impl Chain {
    fn new(sectors: &[u32]) -> Chain {
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for (i, &s) in sectors.iter().enumerate() {
            match runs.last() {
                Some(&(at, first)) if u64::from(first) + (i - at as usize) as u64 == u64::from(s) => {}
                _ => runs.push((i as u32, s)),
            }
        }
        Chain { runs, len: sectors.len() }
    }

    /// The chain's `i`th sector.
    #[inline]
    fn get(&self, i: usize) -> Option<u32> {
        if i >= self.len {
            return None;
        }
        let (at, first) = match self.runs.as_slice() {
            [only] => *only,
            runs => runs[runs.partition_point(|&(at, _)| at as usize <= i) - 1],
        };
        Some(first + (i - at as usize) as u32)
    }
}

fn parse_directory(dir: &[u8]) -> Result<Vec<Entry>> {
    let n = dir.len() / DIR_ENTRY_SIZE;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let e = &dir[i * DIR_ENTRY_SIZE..(i + 1) * DIR_ENTRY_SIZE];
        let kind = match e[66] {
            1 => EntryKind::Storage,
            2 => EntryKind::Stream,
            5 => EntryKind::Root,
            // 0 is an unallocated slot; anything else is corrupt. Both are
            // "not a node", and the tree walk skips them by name being empty.
            _ => {
                out.push(Entry {
                    name: String::new(),
                    kind: EntryKind::Storage,
                    left: -1,
                    right: -1,
                    child: -1,
                    start: FREESECT,
                    size: 0,
                });
                continue;
            }
        };
        // Name is UTF-16LE including a trailing NUL, length in *bytes*.
        let name_len = u16_at(e, 64) as usize;
        let name_len = name_len.min(64).saturating_sub(2);
        let units: Vec<u16> = (0..name_len / 2).map(|k| u16_at(e, k * 2)).collect();
        let name = String::from_utf16_lossy(&units);
        out.push(Entry {
            name,
            kind,
            left: i32_at(e, 68),
            right: i32_at(e, 72),
            child: i32_at(e, 76),
            start: u32_at(e, 116),
            size: u64_at(e, 120),
        });
    }
    Ok(out)
}

/// Resolve every entry to a `/`-separated path by walking the per-storage
/// red-black sibling trees from the root's child.
///
/// `visited` guards against a cycle. Sibling links are raw indices out of the
/// file, and a cycle in them would otherwise recurse forever.
fn build_paths(entries: &[Entry]) -> HashMap<String, usize> {
    let mut out = HashMap::new();
    let mut visited = vec![false; entries.len()];

    // Iterative to keep a deep or malformed tree off the call stack.
    let mut stack: Vec<(i32, String)> = Vec::new();
    if !entries.is_empty() && entries[0].child >= 0 {
        stack.push((entries[0].child, String::new()));
    }
    while let Some((id, prefix)) = stack.pop() {
        if id < 0 {
            continue;
        }
        let idx = id as usize;
        if idx >= entries.len() || visited[idx] {
            continue;
        }
        visited[idx] = true;
        let e = &entries[idx];
        // Siblings share the parent's prefix; the child subtree nests under
        // this entry's own path.
        stack.push((e.left, prefix.clone()));
        stack.push((e.right, prefix.clone()));
        if e.name.is_empty() {
            continue;
        }
        let path = format!("{prefix}/{}", e.name);
        if e.child >= 0 {
            stack.push((e.child, path.clone()));
        }
        out.insert(path, idx);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magic_matches_only_the_docfile_signature() {
        assert!(Cfb::has_magic(&MAGIC));
        assert!(!Cfb::has_magic(b"II*\0\0\0\0\0"));
        assert!(!Cfb::has_magic(b"short"));
    }

    /// A truncated / non-CFB buffer must be a typed error, not a panic.
    ///
    /// The header read itself is the first thing that can fail.
    #[test]
    fn open_rejects_non_compound_files() {
        let src: Arc<dyn Source> = Arc::new(petunia_core::MemSource::new(vec![0u8; 512]));
        assert!(matches!(Cfb::open(src), Err(Error::InvalidFormat(_))));
    }

    #[test]
    fn open_rejects_implausible_sector_shift() {
        let mut buf = vec![0u8; 512];
        buf[..8].copy_from_slice(&MAGIC);
        buf[30..32].copy_from_slice(&0u16.to_le_bytes()); // 2^0 byte sectors
        let src: Arc<dyn Source> = Arc::new(petunia_core::MemSource::new(buf));
        assert!(matches!(Cfb::open(src), Err(Error::InvalidFormat(_))));
    }

    /// A source that is not held in memory, and counts the bytes it serves.
    struct Served(Vec<u8>, std::sync::atomic::AtomicUsize);

    impl Source for Served {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }
        fn range(&self, offset: u64, len: usize) -> Result<Cow<'_, [u8]>> {
            self.1.fetch_add(len, std::sync::atomic::Ordering::Relaxed);
            let at = offset as usize;
            self.0.get(at..at + len).map(|b| Cow::Owned(b.to_vec())).ok_or_else(|| bad("a read past the end"))
        }
    }

    /// The FAT's sectors are sectors of the file, so a list of more of them
    /// than the file has repeats itself. It is refused before the FAT is
    /// read: a source that is not in memory holds the FAT whole, a sector's
    /// worth for every entry of the list, and a list that names one sector
    /// over and over made that many times the file.
    #[test]
    fn more_fat_sectors_than_the_file_has_are_refused() {
        const SECTOR: usize = 512;
        let mut file = vec![0u8; SECTOR * 5];
        let put = |file: &mut [u8], at: usize, v: u32| file[at..at + 4].copy_from_slice(&v.to_le_bytes());
        file[..8].copy_from_slice(&MAGIC);
        file[30..32].copy_from_slice(&9u16.to_le_bytes());
        file[32..34].copy_from_slice(&6u16.to_le_bytes());
        put(&mut file, 44, 1_000_000); // FAT sectors
        put(&mut file, 48, ENDOFCHAIN); // directory
        put(&mut file, 60, ENDOFCHAIN); // miniFAT
        put(&mut file, 68, 0); // the first DIFAT sector
        put(&mut file, 72, 1_000_000); // DIFAT sectors
        // The header's list and the DIFAT sector name sector 1 in every
        // entry, and the DIFAT sector names itself as the next.
        for i in 0..DIFAT_IN_HEADER {
            put(&mut file, 76 + i * 4, 1);
        }
        for i in 0..SECTOR / 4 - 1 {
            put(&mut file, SECTOR + i * 4, 1);
        }
        put(&mut file, 2 * SECTOR - 4, 0);
        let len = file.len();
        let served = Arc::new(Served(file, 0.into()));
        let e = Cfb::open(served.clone()).err().expect("a FAT of one sector listed 744 times").to_string();
        assert!(e.contains("FAT sectors"), "{e}");
        let read = served.1.load(std::sync::atomic::Ordering::Relaxed);
        assert!(read <= 2 * len, "{read} bytes read of a file of {len}");
    }

    /// A stream read whole is as long as its entry says, or an error where no
    /// buffer is that long. Cut to the bits of a count, 4 GiB and 100 bytes
    /// would be a stream of 100.
    #[test]
    fn a_stream_larger_than_a_buffer_is_an_error() {
        assert_eq!(addressed("/Image/Tags/Contents", 1234).unwrap(), 1234);
        for size in [(1u64 << 31) + 5, (1 << 32) + 100] {
            assert_eq!(addressed("/Thumbnail", size).ok(), isize::try_from(size).ok().map(isize::unsigned_abs));
        }
        assert!(addressed("/Thumbnail", 1 << 63).is_err());
    }

    /// Unallocated directory slots (`type == 0`) become empty placeholders
    /// rather than shifting every later index by one.
    #[test]
    fn directory_keeps_unallocated_slots_in_place() {
        let mut dir = vec![0u8; DIR_ENTRY_SIZE * 2];
        dir[66] = 5; // root
        dir[DIR_ENTRY_SIZE + 66] = 0; // unallocated
        let entries = parse_directory(&dir).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].kind, EntryKind::Root);
        assert!(entries[1].name.is_empty());
    }

    /// The sibling walk must terminate even when the file claims a node is
    /// its own sibling.
    #[test]
    fn path_walk_survives_a_cyclic_sibling_link() {
        let e = |name: &str, left: i32, right: i32, child: i32| Entry {
            name: name.to_string(),
            kind: EntryKind::Storage,
            left,
            right,
            child,
            start: 0,
            size: 0,
        };
        let entries = vec![
            e("Root", -1, -1, 1),
            e("Image", 1, 1, -1), // points at itself both ways
        ];
        let paths = build_paths(&entries);
        assert_eq!(paths.len(), 1);
        assert!(paths.contains_key("/Image"));
    }

    #[test]
    fn path_walk_nests_children_under_their_storage() {
        let e = |name: &str, left: i32, right: i32, child: i32| Entry {
            name: name.to_string(),
            kind: EntryKind::Storage,
            left,
            right,
            child,
            start: 0,
            size: 0,
        };
        let entries = vec![
            e("Root", -1, -1, 1),
            e("Image", -1, -1, 2),
            e("Contents", -1, -1, -1),
        ];
        let paths = build_paths(&entries);
        assert!(paths.contains_key("/Image"));
        assert!(paths.contains_key("/Image/Contents"));
    }
}
