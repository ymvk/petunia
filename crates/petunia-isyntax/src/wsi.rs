// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Coefficients to pixels, through the inverse wavelet, the colour transform
//! and the padding the file does not mention.
//!
//! # The pyramid is a wavelet, not a set of images
//!
//! An iSyntax stores one `LL` band at the top of its pyramid and, at every
//! scale below it, the three high-pass bands `HL`, `LH` and `HH`. Nothing else.
//! Every level is *computed*. Level `s` is the inverse 5/3 transform of level
//! `s + 1` used as `LL` together with scale `s`'s high-pass bands, all the way
//! down. Reading a region at a fine level therefore means reconstructing it at
//! every coarser level first.
//!
//! That is also why a region read needs a halo. Each inverse step reads two
//! samples either side of what it writes, so a window at level `s` needs a
//! slightly wider window at level `s + 1`, and the widening compounds. The
//! windows here grow by 2 samples per level.
//!
//! # Where the low-pass sits, which is the whole thing
//!
//! At scale `s` the high-pass coefficient with index `i` sits at level-`s`
//! position `2i + 1`, and the low-pass, which is level `s + 1`, at `2i + 2`,
//! not `2i`. The file states both in its block coordinates, and getting it
//! wrong offsets the low-pass by one sample against the detail at every scale,
//! compounding down the pyramid. The result has the right colours, shape and
//! brightness but is soft and mottled at the pixel scale, which is
//! indistinguishable by eye from heavy lossy compression. The test
//! `the_low_pass_sits_on_the_odd_samples_of_its_level` derives the relation
//! from the file rather than from how the render looks.
//!
//! # The declared size includes padding
//!
//! The axis ranges give a padded extent. The encoder adds three pixels per
//! scale so the wavelet has context at the slide edge, making
//! `padding = (3 << scales) - 3` at full resolution. The file says so twice,
//! since the first `UFS_IMAGE_VALID_DATA_ENVELOPE` vertex carries the same
//! offset.
//!
//! Coarser levels carry that up by the coordinate relation above, halving as
//! `(pad - 1) / 2` rather than reapplying `(3 << scales) - 3`. The two differ
//! by one pixel at every level, which leaves the pyramid a coarse pixel adrift
//! from itself while every level on its own looks perfect.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use petunia_core::{ChannelStorage, Error, Result};

use crate::blocks::{BlockIndex, Codeblock};
use crate::codec::{Compressor, FlatCoefficients, decode_block_flat};
use crate::color::Scale;
use crate::scratch::{self, Plane};

/// Pixels of margin the encoder adds per scale.
const PER_SCALE_PADDING: u32 = 3;

/// Samples of context one inverse 5/3 step reads either side of its output.
const HALO: i64 = 2;

/// The geometry of one slide's wavelet pyramid.
#[derive(Debug, Clone, Copy)]
pub struct Geometry {
    /// Extent the axis ranges declare, padding included.
    pub padded_width: u32,
    pub padded_height: u32,
    /// Number of scales the `scale` axis declares.
    pub scales: u32,
}

impl Geometry {
    /// Padding at full resolution, in pixels, on each side of each axis.
    pub fn padding(&self) -> u32 {
        (PER_SCALE_PADDING << self.scales) - PER_SCALE_PADDING
    }

    /// Padding at `level`, on each side.
    ///
    /// Level 0 is the anchored one, stated by the file in
    /// `UFS_IMAGE_VALID_DATA_ENVELOPE`, whose first vertex on `test_002` is at
    /// `381 30011` for a slide whose 7 scales give `(3 << 7) - 3 = 381`. Every
    /// coarser level is that one carried up by the same coordinate relation the
    /// reconstruction uses, where a level-`l+1` sample sits at level-`l`
    /// position `2i + 2`, so the padding halves as `(pad - 1) / 2`.
    ///
    /// Carrying it up as `(3 << scales) - 3` per level instead is off by one at
    /// every level but the first, and the levels then sit one coarse pixel
    /// apart from each other however good the pixels are. That is invisible
    /// in a thumbnail, invisible in any per-level statistic, and visible the
    /// moment one level is slid over another. See
    /// `a_fine_level_registers_against_a_coarse_one_with_no_drift`.
    pub fn padding_at(&self, level: u32) -> u32 {
        let mut pad = (PER_SCALE_PADDING << self.scales).saturating_sub(PER_SCALE_PADDING);
        for _ in 0..level.min(self.scales) {
            pad = pad.saturating_sub(1) / 2;
        }
        pad
    }

    /// Padded extent at `level`, which is what the coefficients cover.
    pub fn padded_at(&self, level: u32) -> (u32, u32) {
        (
            self.padded_width.div_ceil(1 << level).max(1),
            self.padded_height.div_ceil(1 << level).max(1),
        )
    }

    /// Real extent at `level`, with the padding removed.
    ///
    /// This is what a caller sees, and it is smaller than the file's own axis
    /// ranges.
    pub fn size_at(&self, level: u32) -> (u32, u32) {
        let (pw, ph) = self.padded_at(level);
        let pad = 2 * self.padding_at(level);
        (pw.saturating_sub(pad).max(1), ph.saturating_sub(pad).max(1))
    }
}

/// The band each of the three multiplexed planes of a high-pass block holds.
///
/// The order is positional on both versions, being `HL`, `LH`, `HH`, and the
/// file's own name list does not say so. The `waveletcoef` axis's
/// `UFS_IMAGE_DIMENSION_DISCRETE_VALUES_STRING` is the axis's *vocabulary*
/// rather than the order the planes are multiplexed in. v2 lists
/// `HL LH HH LL`, which happens to agree, and v1 lists `LL LH HL HH`, which
/// does not. Believing v1's list puts the vertically high-pass band where the
/// horizontally high-pass one belongs, which dissolves the detail rather than
/// breaking the picture. Read that way, a level-1 field of tissue comes back as
/// coloured mottle with no nuclei in it.
///
/// Kept as a struct rather than folded into the reconstruction because the two
/// spellings have to be compared against a real render to settle them. That
/// comparison needs a field with individual nuclei in it, and it needs the
/// low-pass parity to be right already, because a render that is wrong in both
/// respects can still make the wrong order look correct.
#[derive(Debug, Clone, Copy)]
pub struct BandOrder {
    /// Plane index of the horizontally high-pass band.
    pub hl: usize,
    /// Plane index of the vertically high-pass band.
    pub lh: usize,
    pub hh: usize,
}

impl Default for BandOrder {
    fn default() -> BandOrder {
        BandOrder { hl: 0, lh: 1, hh: 2 }
    }
}

impl BandOrder {
    /// Does a slide's declared `waveletcoef` vocabulary happen to agree with
    /// the order its blocks really use? True on v2 and false on v1, which is
    /// the whole reason this is not read from the file.
    pub fn names_agree(names: &[String]) -> bool {
        let stored: Vec<&str> =
            names.iter().map(|s| s.as_str()).filter(|n| !n.eq_ignore_ascii_case("LL")).collect();
        stored == ["HL", "LH", "HH"]
    }
}

/// A half-open window of sample indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    pub x0: i64,
    pub x1: i64,
    pub y0: i64,
    pub y1: i64,
}

impl Window {
    pub fn width(&self) -> usize {
        (self.x1 - self.x0).max(0) as usize
    }
    pub fn height(&self) -> usize {
        (self.y1 - self.y0).max(0) as usize
    }

    /// The window one level coarser that this one needs.
    ///
    /// A parent sample `i` lands at child position `2i + 2`, as the interleave
    /// in [`component_at`] shows, so the parent index a child position `p`
    /// belongs to is `(p - 2) / 2` rather than `p / 2`. Two samples of halo
    /// either side on top of that, because that is what one inverse 5/3 step
    /// reads beyond what it writes.
    fn parent(&self, parent_w: i64, parent_h: i64) -> Window {
        let grow = |lo: i64, hi: i64, bound: i64| {
            let lo = ((lo - 2).div_euclid(2) - HALO).max(0);
            let hi = ((hi - 1).div_euclid(2) + HALO).min(bound);
            (lo, hi.max(lo))
        };
        let (x0, x1) = grow(self.x0, self.x1, parent_w);
        let (y0, y1) = grow(self.y0, self.y1, parent_h);
        Window { x0, x1, y0, y1 }
    }
}

/// Somewhere to read codeblock bytes from.
///
/// `Sync` because the three colour components are reconstructed on separate
/// threads and all three read through the same source.
pub trait Blocks: Sync {
    fn bytes(&self, offset: u64, len: u64) -> Result<Vec<u8>>;

    /// Call `f` with the codeblock's bytes without copying when the backing
    /// source is resident in memory.
    fn with_bytes(&self, offset: u64, len: u64, f: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()> {
        let data = self.bytes(offset, len)?;
        f(&data)
    }
}

/// A codeblock's coefficient planes, decoded as one contiguous allocation.
type Planes = Arc<FlatCoefficients>;

/// Number of independent shards in [`BlockCache`].
const CACHE_SHARDS: usize = 16;

/// Sentinel index for the intrusive doubly-linked LRU list.
const NIL: u32 = u32::MAX;

/// Fast non-cryptographic hasher for `u64` block offsets.
#[derive(Default, Clone, Copy)]
struct BuildU64Hasher;

struct U64Hasher(u64);

impl BuildHasher for BuildU64Hasher {
    type Hasher = U64Hasher;
    #[inline]
    fn build_hasher(&self) -> U64Hasher {
        U64Hasher(0)
    }
}

impl Hasher for U64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        self.0 = h;
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        let mut x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        self.0 = x ^ (x >> 27);
    }
}

#[inline]
fn shard_index(offset: u64) -> usize {
    (offset.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 60) as usize
}

enum FlightState {
    Pending,
    Ready(Planes),
    Failed,
}

struct Flight {
    state: Mutex<FlightState>,
    done: Condvar,
}

impl Flight {
    fn new() -> Self {
        Flight { state: Mutex::new(FlightState::Pending), done: Condvar::new() }
    }

    fn wait(&self) -> Option<Planes> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if matches!(*state, FlightState::Pending) {
            // Another thread is decoding the block. This one only waits for
            // it, so a thread of the pool may do its share of the read
            // meanwhile.
            state = petunia_core::concurrency::blocked(|| {
                self.done
                    .wait_while(state, |s| matches!(s, FlightState::Pending))
                    .unwrap_or_else(PoisonError::into_inner)
            });
        }
        match &*state {
            FlightState::Ready(p) => Some(Arc::clone(p)),
            _ => None,
        }
    }

    fn finish(&self, outcome: Option<Planes>) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        *state = match outcome {
            Some(p) => FlightState::Ready(p),
            None => FlightState::Failed,
        };
        self.done.notify_all();
    }
}

struct Slot {
    offset: u64,
    planes: Option<Planes>,
    bytes: usize,
    stamp: u64,
    prev: u32,
    next: u32,
}

struct ShardInner {
    map: HashMap<u64, u32, BuildU64Hasher>,
    slots: Vec<Slot>,
    free: Vec<u32>,
    head: u32,
    tail: u32,
    flights: HashMap<u64, Arc<Flight>, BuildU64Hasher>,
}

impl Default for ShardInner {
    fn default() -> Self {
        ShardInner {
            map: HashMap::with_hasher(BuildU64Hasher),
            slots: Vec::new(),
            free: Vec::new(),
            head: NIL,
            tail: NIL,
            flights: HashMap::with_hasher(BuildU64Hasher),
        }
    }
}

impl ShardInner {
    #[inline]
    fn unlink(&mut self, idx: u32) {
        let (prev, next) = {
            let s = &self.slots[idx as usize];
            (s.prev, s.next)
        };
        if prev != NIL {
            self.slots[prev as usize].next = next;
        } else {
            self.head = next;
        }
        if next != NIL {
            self.slots[next as usize].prev = prev;
        } else {
            self.tail = prev;
        }
        let s = &mut self.slots[idx as usize];
        s.prev = NIL;
        s.next = NIL;
    }

    #[inline]
    fn push_front(&mut self, idx: u32) {
        let old_head = self.head;
        {
            let s = &mut self.slots[idx as usize];
            s.prev = NIL;
            s.next = old_head;
        }
        if old_head != NIL {
            self.slots[old_head as usize].prev = idx;
        } else {
            self.tail = idx;
        }
        self.head = idx;
    }

    #[inline]
    fn oldest_stamp(&self) -> u64 {
        if self.tail == NIL { u64::MAX } else { self.slots[self.tail as usize].stamp }
    }

    fn insert_new(&mut self, offset: u64, planes: Planes, bytes: usize, stamp: u64) -> bool {
        if self.map.contains_key(&offset) {
            return false;
        }
        let idx = match self.free.pop() {
            Some(idx) => {
                let s = &mut self.slots[idx as usize];
                s.offset = offset;
                s.planes = Some(planes);
                s.bytes = bytes;
                s.stamp = stamp;
                s.prev = NIL;
                s.next = NIL;
                idx
            }
            None => {
                self.slots.push(Slot {
                    offset,
                    planes: Some(planes),
                    bytes,
                    stamp,
                    prev: NIL,
                    next: NIL,
                });
                (self.slots.len() - 1) as u32
            }
        };
        self.push_front(idx);
        self.map.insert(offset, idx);
        true
    }

    fn pop_tail(&mut self) -> Option<(Planes, usize)> {
        let victim = self.tail;
        if victim == NIL {
            return None;
        }
        self.unlink(victim);
        let s = &mut self.slots[victim as usize];
        let offset = s.offset;
        let bytes = s.bytes;
        let planes = s.planes.take();
        s.bytes = 0;
        self.map.remove(&offset);
        self.free.push(victim);
        planes.map(|p| (p, bytes))
    }
}

#[repr(align(128))]
struct CacheShard {
    inner: Mutex<ShardInner>,
    oldest: AtomicU64,
}

impl Default for CacheShard {
    fn default() -> Self {
        CacheShard {
            inner: Mutex::new(ShardInner::default()),
            oldest: AtomicU64::new(u64::MAX),
        }
    }
}

#[repr(align(128))]
struct PaddedAtomicUsize(AtomicUsize);

#[repr(align(128))]
struct PaddedAtomicU64(AtomicU64);

/// The codeblocks a handle's reads have decoded, kept for the reads after.
///
/// A region is rebuilt from the top of the pyramid down, so two reads near
/// each other decode the same coarse codeblocks, and a walk over a level
/// decodes each of them once for every tile under it. Keeping them turns
/// that walk's cost from the depth of the pyramid a tile into about one
/// scale's blocks a tile.
///
/// Sharded across 16 buckets with lock-free global LRU eviction up to
/// [`BlockCache::BUDGET`] bytes and singleflight deduplication so concurrent
/// workers sharing a coarse codeblock decode it once.
pub struct BlockCache {
    shards: [CacheShard; CACHE_SHARDS],
    used_bytes: PaddedAtomicUsize,
    clock: PaddedAtomicU64,
}

impl Default for BlockCache {
    fn default() -> Self {
        BlockCache {
            shards: std::array::from_fn(|_| CacheShard::default()),
            used_bytes: PaddedAtomicUsize(AtomicUsize::new(0)),
            clock: PaddedAtomicU64(AtomicU64::new(0)),
        }
    }
}

impl BlockCache {
    /// The most bytes of decoded coefficients one handle keeps: 32 MiB,
    /// some three hundred codeblocks of 128 x 128.
    pub const BUDGET: usize = 32 << 20;

    fn size(planes: &Planes) -> usize {
        planes.byte_len()
    }

    fn next_stamp(&self) -> u64 {
        self.clock.0.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn get(&self, offset: u64) -> Option<Planes> {
        let shard = &self.shards[shard_index(offset)];
        let mut inner = shard.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let &idx = inner.map.get(&offset)?;
        let stamp = self.next_stamp();
        inner.unlink(idx);
        inner.slots[idx as usize].stamp = stamp;
        inner.push_front(idx);
        shard.oldest.store(inner.oldest_stamp(), Ordering::Relaxed);
        inner.slots[idx as usize].planes.as_ref().map(Arc::clone)
    }

    #[cfg(test)]
    fn put(&self, offset: u64, planes: &Planes) {
        let size = Self::size(planes);
        if size > Self::BUDGET {
            return;
        }
        let shard = &self.shards[shard_index(offset)];
        let used = {
            let mut inner = shard.inner.lock().unwrap_or_else(PoisonError::into_inner);
            self.insert(shard, &mut inner, offset, planes, size)
        };
        if used > Self::BUDGET {
            self.shrink();
        }
    }

    /// Keep `planes` in `shard`, whose lock `inner` is, and return the bytes
    /// the cache then holds.
    ///
    /// The bytes are counted in and out under the lock of the shard they are
    /// in, so the count never takes away what it has not added yet.
    fn insert(&self, shard: &CacheShard, inner: &mut ShardInner, offset: u64, planes: &Planes, size: usize) -> usize {
        let stamp = self.next_stamp();
        if !inner.insert_new(offset, Arc::clone(planes), size, stamp) {
            return 0;
        }
        shard.oldest.store(inner.oldest_stamp(), Ordering::Relaxed);
        self.used_bytes.0.fetch_add(size, Ordering::Relaxed) + size
    }

    /// Return the decoded codeblock at `offset`, deduplicating concurrent
    /// misses for the same offset so only one worker decodes it.
    fn get_or_decode<F>(&self, offset: u64, decode: F) -> Result<Planes>
    where
        F: FnOnce() -> Result<FlatCoefficients>,
    {
        let mut decode = Some(decode);
        loop {
            let shard = &self.shards[shard_index(offset)];
            enum Action {
                Hit(Planes),
                Wait(Arc<Flight>),
                Lead(Arc<Flight>),
            }
            let action = {
                let mut inner = shard.inner.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(&idx) = inner.map.get(&offset) {
                    let stamp = self.next_stamp();
                    inner.unlink(idx);
                    inner.slots[idx as usize].stamp = stamp;
                    inner.push_front(idx);
                    shard.oldest.store(inner.oldest_stamp(), Ordering::Relaxed);
                    Action::Hit(Arc::clone(inner.slots[idx as usize].planes.as_ref().expect("slot occupied")))
                } else if let Some(flight) = inner.flights.get(&offset) {
                    Action::Wait(Arc::clone(flight))
                } else {
                    let flight = Arc::new(Flight::new());
                    inner.flights.insert(offset, Arc::clone(&flight));
                    Action::Lead(flight)
                }
            };
            match action {
                Action::Hit(p) => return Ok(p),
                Action::Wait(flight) => {
                    if let Some(p) = flight.wait() {
                        return Ok(p);
                    }
                    // Leader failed or panicked; retry so we attempt decode ourselves.
                }
                Action::Lead(flight) => {
                    struct FlightGuard<'a> {
                        shard: &'a CacheShard,
                        offset: u64,
                        flight: Option<Arc<Flight>>,
                    }
                    impl Drop for FlightGuard<'_> {
                        fn drop(&mut self) {
                            if let Some(flight) = self.flight.take() {
                                {
                                    let mut inner = self.shard.inner.lock().unwrap_or_else(PoisonError::into_inner);
                                    inner.flights.remove(&self.offset);
                                }
                                flight.finish(None);
                            }
                        }
                    }
                    let mut guard = FlightGuard { shard, offset, flight: Some(flight) };
                    let f = decode.take().expect("leader runs decode once");
                    let flat = f()?;
                    let planes = Arc::new(flat);
                    let size = Self::size(&planes);
                    let used = {
                        let mut inner = shard.inner.lock().unwrap_or_else(PoisonError::into_inner);
                        inner.flights.remove(&offset);
                        if size <= Self::BUDGET { self.insert(shard, &mut inner, offset, &planes, size) } else { 0 }
                    };
                    if let Some(flight) = guard.flight.take() {
                        flight.finish(Some(Arc::clone(&planes)));
                    }
                    if used > Self::BUDGET {
                        self.shrink();
                    }
                    return Ok(planes);
                }
            }
        }
    }

    fn shrink(&self) {
        let mut evicted: Vec<Planes> = Vec::new();
        while self.used_bytes.0.load(Ordering::Relaxed) > Self::BUDGET {
            let mut victim_shard = None;
            let mut min_stamp = u64::MAX;
            for (i, shard) in self.shards.iter().enumerate() {
                let s = shard.oldest.load(Ordering::Relaxed);
                if s < min_stamp {
                    min_stamp = s;
                    victim_shard = Some(i);
                }
            }
            let Some(si) = victim_shard else {
                break;
            };
            let shard = &self.shards[si];
            let popped = {
                let mut inner = shard.inner.lock().unwrap_or_else(PoisonError::into_inner);
                let p = inner.pop_tail();
                shard.oldest.store(inner.oldest_stamp(), Ordering::Relaxed);
                if let Some((_, bytes)) = &p {
                    self.used_bytes.0.fetch_sub(*bytes, Ordering::Relaxed);
                }
                p
            };
            evicted.extend(popped.map(|(planes, _)| planes));
        }
        drop(evicted);
    }

    /// Drop every codeblock held.
    pub fn clear(&self) {
        let mut dropped: Vec<Vec<Slot>> = Vec::with_capacity(CACHE_SHARDS);
        for shard in &self.shards {
            let mut inner = shard.inner.lock().unwrap_or_else(PoisonError::into_inner);
            inner.map.clear();
            inner.free.clear();
            inner.head = NIL;
            inner.tail = NIL;
            let slots = std::mem::take(&mut inner.slots);
            // A slot freed before holds none.
            let bytes: usize = slots.iter().map(|s| s.bytes).sum();
            self.used_bytes.0.fetch_sub(bytes, Ordering::Relaxed);
            dropped.push(slots);
            shard.oldest.store(u64::MAX, Ordering::Relaxed);
        }
        drop(dropped);
    }

    /// The bytes of coefficients held.
    pub fn bytes(&self) -> usize {
        self.used_bytes.0.load(Ordering::Relaxed)
    }
}

/// The codeblocks one component's walk has used, and the handle's cache they
/// came from or go to. The walk's own map keeps a block it is still using
/// from leaving, and saves a lock on each band it is read for.
struct Decoded<'a> {
    mine: HashMap<u64, Planes, BuildU64Hasher>,
    kept: &'a BlockCache,
}

impl<'a> Decoded<'a> {
    fn new(kept: &'a BlockCache) -> Self {
        Decoded { mine: HashMap::with_hasher(BuildU64Hasher), kept }
    }

    fn fetch(
        &mut self,
        src: &dyn Blocks,
        index: &BlockIndex,
        b: &Codeblock,
    ) -> Result<Planes> {
        if let Some(p) = self.mine.get(&b.offset) {
            return Ok(Arc::clone(p));
        }
        let t = &index.templates[b.template];
        let planes = self.kept.get_or_decode(b.offset, || {
            let mut decoded: Option<FlatCoefficients> = None;
            src.with_bytes(b.offset, b.length, &mut |data| {
                decoded = Some(decode_block_flat(data, b.types(), index.version, t.width, t.height)?);
                Ok(())
            })?;
            Ok(decoded.expect("with_bytes invoked closure"))
        })?;
        self.mine.insert(b.offset, Arc::clone(&planes));
        Ok(planes)
    }
}

/// Pre-decode uncached intersecting blocks in parallel when `spare > 1`.
fn prefetch_blocks(
    src: &dyn Blocks,
    index: &BlockIndex,
    blocks: &[(i64, i64, Codeblock)],
    cache: &mut Decoded<'_>,
    spare: usize,
) -> Result<()> {
    if spare <= 1 || blocks.len() <= 1 {
        return Ok(());
    }
    let mut missing: Vec<Codeblock> = Vec::new();
    for &(_, _, b) in blocks {
        if cache.mine.contains_key(&b.offset) {
            continue;
        }
        if let Some(planes) = cache.kept.get(b.offset) {
            cache.mine.insert(b.offset, planes);
        } else {
            missing.push(b);
        }
    }
    if missing.len() <= 1 {
        return Ok(());
    }
    let results: Vec<Result<(u64, Planes)>> = petunia_kernels::pool::map_units(missing.len(), spare, |i| {
        let b = missing[i];
        let t = &index.templates[b.template];
        let planes = cache.kept.get_or_decode(b.offset, || {
            let mut decoded: Option<FlatCoefficients> = None;
            src.with_bytes(b.offset, b.length, &mut |data| {
                decoded = Some(decode_block_flat(data, b.types(), index.version, t.width, t.height)?);
                Ok(())
            })?;
            Ok(decoded.expect("with_bytes invoked closure"))
        })?;
        Ok((b.offset, planes))
    });
    for r in results {
        let (offset, planes) = r?;
        cache.mine.insert(offset, planes);
    }
    Ok(())
}

/// Gather the top-scale `LL` band of one component into `out`, the window's
/// `w * h` samples row-major, with `fill` where no block is stored.
#[allow(clippy::too_many_arguments)]
fn scatter_ll(
    src: &dyn Blocks,
    index: &BlockIndex,
    component: u32,
    scale: u32,
    win: Window,
    fill: i32,
    cache: &mut Decoded<'_>,
    spare: usize,
    out: &mut [i32],
) -> Result<()> {
    let w = win.width();
    out.fill(fill);
    let mut hits: Vec<(i64, i64, Codeblock)> = Vec::new();
    for (by, bx, b) in index.band_rows(component, scale, true, win.y0) {
        if by >= win.y1 {
            break;
        }
        let t = &index.templates[b.template];
        let (bw, bh) = (t.width as i64, t.height as i64);
        if bx + bw <= win.x0 || bx >= win.x1 || by + bh <= win.y0 {
            continue;
        }
        hits.push((by, bx, b));
    }
    prefetch_blocks(src, index, &hits, cache, spare)?;
    for (by, bx, b) in hits {
        let t = &index.templates[b.template];
        let (bw, bh) = (t.width as i64, t.height as i64);
        let planes = cache.fetch(src, index, &b)?;
        let Some(p) = planes.plane(0) else { continue };
        let x_from = (win.x0 - bx).max(0) as usize;
        let x_to = (win.x1 - bx).min(bw) as usize;
        let y_from = (win.y0 - by).max(0) as usize;
        let y_to = (win.y1 - by).min(bh) as usize;
        let bw_u = bw as usize;
        let dst_x0 = (bx + x_from as i64 - win.x0) as usize;
        let span = x_to - x_from;
        for y in y_from..y_to {
            let dst_y = (by + y as i64 - win.y0) as usize;
            let src_slice = &p[y * bw_u + x_from..y * bw_u + x_from + span];
            let dst_slice = &mut out[dst_y * w + dst_x0..dst_y * w + dst_x0 + span];
            for (d, &s) in dst_slice.iter_mut().zip(src_slice) {
                *d = i32::from(s);
            }
        }
    }
    Ok(())
}

/// Fill `row` with row `y` of band `which` across window `win`, from the decoded
/// `blocks` of one scale, each `(by, bx, width, height, planes)` and sorted by
/// `by`. A sample no block stores is zero.
fn band_row(blocks: &[(i64, i64, i64, i64, Planes)], which: usize, y: i64, win: Window, row: &mut [i32]) {
    row.fill(0);
    for (by, bx, bw, bh, planes) in blocks {
        if *by > y {
            break;
        }
        if y >= by + bh {
            continue;
        }
        let Some(p) = planes.plane(which) else { continue };
        let x_from = (win.x0 - bx).max(0) as usize;
        let x_to = (win.x1 - bx).min(*bw) as usize;
        let at = (y - by) as usize * *bw as usize;
        let dst_x0 = (bx + x_from as i64 - win.x0) as usize;
        let to = &mut row[dst_x0..dst_x0 + x_to - x_from];
        for (d, &v) in to.iter_mut().zip(&p[at + x_from..at + x_to]) {
            *d = i32::from(v);
        }
    }
}

/// Reconstruct one colour component over `want` at `level`.
///
/// The component is the first `want.width() * want.height()` samples of the
/// returned buffer, row-major. With `reuse`, the buffers come from
/// [`scratch::take`], and the caller gives the returned one back. Without it
/// they are new.
///
/// Walks up to the top of the pyramid collecting the window each scale needs,
/// then back down. At each scale one level of the inverse transform rebuilds
/// the window, taking each row's `LL` half from the scale above and its
/// high-pass halves straight from the decoded blocks, and the next scale's
/// window is cut from it.
#[allow(clippy::too_many_arguments)]
fn component_at(
    src: &dyn Blocks,
    index: &BlockIndex,
    geom: Geometry,
    order: BandOrder,
    component: u32,
    level: u32,
    want: Window,
    white: i32,
    cache: &mut Decoded<'_>,
    spare: usize,
    reuse: bool,
) -> Result<Plane> {
    let top = index.top_scale();
    // The levels are the header's word, and the scales the codeblocks'.
    if level > top {
        return Err(Error::InvalidFormat(format!(
            "iSyntax: level {level} has no codeblocks, whose coarsest scale is {top}"
        )));
    }
    let mut windows = Vec::with_capacity((top - level + 2) as usize);
    windows.push(want);
    for s in level..=top {
        let (pw, ph) = geom.padded_at(s + 1);
        let parent = windows[windows.len() - 1].parent(i64::from(pw), i64::from(ph));
        // A region of the level has samples at every scale. One that has none
        // lies outside the level, or the header's extent or scales are not
        // those of the codeblocks, and there is nothing to rebuild it from.
        if parent.x1 <= parent.x0 || parent.y1 <= parent.y0 {
            return Err(Error::InvalidFormat(format!(
                "iSyntax: a region at ({}, {}) of level {level} lies outside scale {} of the slide",
                want.x0,
                want.y0,
                s + 1
            )));
        }
        windows.push(parent);
    }
    let ll_win = windows[windows.len() - 1];

    // Each buffer is taken once, at the size of the largest scale it serves.
    // Every later product of a window's sides is at most one of these.
    let (mut grid_len, mut ll_len) = (0, plane_samples(ll_win, 1)?);
    let mut cur = ll_win;
    for s in (level..=top).rev() {
        let out_win = windows[(s - level) as usize];
        grid_len = grid_len.max(plane_samples(cur, 4)?);
        ll_len = ll_len.max(plane_samples(out_win, 1)?);
        cur = out_win;
    }
    let take = |n: usize| if reuse { scratch::take(n) } else { Plane::zeroed(n) };
    let mut ll = take(ll_len);
    let mut grid = take(grid_len);

    let mut hits: Vec<(i64, i64, Codeblock)> = Vec::new();
    let mut blocks: Vec<(i64, i64, i64, i64, Planes)> = Vec::new();
    let top_len = ll_win.width() * ll_win.height();
    scatter_ll(src, index, component, top, ll_win, white, cache, spare, &mut ll[..top_len])?;
    let mut cur = ll_win;

    for s in (level..=top).rev() {
        let out_win = windows[(s - level) as usize];
        let (lw, lh) = (cur.width(), cur.height());
        let (gw, gh) = (2 * lw, 2 * lh);

        hits.clear();
        for (by, bx, b) in index.band_rows(component, s, false, cur.y0) {
            if by >= cur.y1 {
                break;
            }
            let t = &index.templates[b.template];
            let (bw, bh) = (t.width as i64, t.height as i64);
            if bx + bw <= cur.x0 || bx >= cur.x1 || by + bh <= cur.y0 {
                continue;
            }
            hits.push((by, bx, b));
        }
        prefetch_blocks(src, index, &hits, cache, spare)?;
        blocks.clear();
        for &(by, bx, b) in &hits {
            let t = &index.templates[b.template];
            blocks.push((by, bx, t.width as i64, t.height as i64, cache.fetch(src, index, &b)?));
        }

        // The low-pass half of each axis sits on odd samples of the level, so
        // both origins have parity 1. An odd row is `LL` and `HL`, an even one
        // `LH` and `HH`, each at band row `y / 2`.
        let ll_rows = &ll[..lw * lh];
        let mut halves = |y: usize, lo: &mut [i32], hi: &mut [i32]| {
            let i = y / 2;
            let band_y = cur.y0 + i as i64;
            if y & 1 == 1 {
                lo.copy_from_slice(&ll_rows[i * lw..(i + 1) * lw]);
                band_row(&blocks, order.hl, band_y, cur, hi);
            } else {
                band_row(&blocks, order.lh, band_y, cur, lo);
                band_row(&blocks, order.hh, band_y, cur, hi);
            }
        };
        if !petunia_jpeg2000::inverse_level_53_rows(gw, gh, 1, 1, &mut grid[..gw * gh], &mut halves) {
            return Err(Error::InvalidFormat("iSyntax: wavelet level does not fit its buffer".into()));
        }

        // Grid sample `g` is level-`s` coordinate `2 * cur.x0 + 1 + g`.
        let g_x0 = cur.x0 * 2 + 1;
        let g_x1 = g_x0 + gw as i64;
        let g_y0 = cur.y0 * 2 + 1;
        let g_y1 = g_y0 + gh as i64;

        let cw = out_win.width();
        let ch = out_win.height();
        let dst = &mut ll[..cw * ch];
        if out_win.x0 >= g_x0 && out_win.x1 <= g_x1 && out_win.y0 >= g_y0 && out_win.y1 <= g_y1 {
            let ox = (out_win.x0 - g_x0) as usize;
            let oy = (out_win.y0 - g_y0) as usize;
            for y in 0..ch {
                let src_start = (oy + y) * gw + ox;
                dst[y * cw..(y + 1) * cw].copy_from_slice(&grid[src_start..src_start + cw]);
            }
        } else {
            for y in 0..ch {
                let sy = (out_win.y0 + y as i64 - g_y0).clamp(0, gh as i64 - 1) as usize;
                let src_row = &grid[sy * gw..(sy + 1) * gw];
                let dst_row = &mut dst[y * cw..(y + 1) * cw];
                for (x, d) in dst_row.iter_mut().enumerate().take(cw) {
                    let sx = (out_win.x0 + x as i64 - g_x0).clamp(0, gw as i64 - 1) as usize;
                    *d = src_row[sx];
                }
            }
        }
        cur = out_win;
    }
    if reuse {
        scratch::give(grid);
    }
    Ok(ll)
}

/// The luminance of the slide's glass, which is what 255 means.
///
/// Two things need this value. The block index is sparse, and a missing
/// high-pass block really is zero while a missing `LL` block is not, because
/// zero luminance is black and a slide's background is white. Reading a sparse
/// slide with a zero fill gives a picture that is right everywhere data exists
/// and pitch black everywhere else. The reconstruction is also not 8-bit, so
/// something has to say what maps to 255.
///
/// It is measured, and it is a percentile rather than the maximum. The
/// brightest `Y` in any stored `LL` block overshoots, since `test_003`'s
/// brightest is 451 where its glass is 404, which would leave every slide about
/// 12% dark. The corpus is unambiguous about where the glass is, because each
/// of the six has a tight spike at 400-415 on v2 or 255 on v1 with a thin tail
/// above it, so the 99th percentile lands on the spike and the tail is clamped.
///
/// Two other candidates are wrong. `DICOM_BITS_STORED` says 9 on v2 and 16 on
/// v1, and neither is a white point. The commonest value is 254 on every v2
/// fixture, which is a flat filler covering the unscanned majority of the
/// slide, brighter-looking than tissue but darker than the glass the scanner
/// imaged around it.
pub fn white_level(src: &dyn Blocks, index: &BlockIndex) -> Result<i32> {
    let top = index.top_scale();
    // Coefficients are i16, so one bin per non-negative value fits in 128 KB
    // and needs no second pass to find the range.
    let mut hist = vec![0u32; 1 << 15];
    let mut total = 0u64;
    for (_, _, b) in index.band_rows(0, top, true, i64::MIN / 2) {
        let t = &index.templates[b.template];
        let mut decoded: Option<FlatCoefficients> = None;
        src.with_bytes(b.offset, b.length, &mut |data| {
            decoded = Some(decode_block_flat(data, b.types(), index.version, t.width, t.height)?);
            Ok(())
        })?;
        if let Some(plane) = decoded.as_ref().and_then(|c| c.plane(0)) {
            for &v in plane {
                if v > 0 {
                    hist[v as usize] += 1;
                    total += 1;
                }
            }
        }
    }
    Ok(percentile(&hist, total, 0.99))
}

/// The value at `p` of a histogram of counts, or 0 if it is empty.
fn percentile(hist: &[u32], total: u64, p: f64) -> i32 {
    if total == 0 {
        return 0;
    }
    let want = (total as f64 * p) as u64;
    let mut acc = 0u64;
    for (v, &n) in hist.iter().enumerate() {
        acc += u64::from(n);
        if acc >= want {
            return v as i32;
        }
    }
    (hist.len() - 1) as i32
}

/// Inverse YCoCg, the lifting form iSyntax uses.
///
/// `Y` is unsigned and `Co` and `Cg` are signed, which the bitmasks confirm,
/// since a `Y` block has no sign plane and a chroma block does. The halving
/// truncates toward zero, as integer division does and an arithmetic shift does
/// not.
#[inline(always)]
pub fn ycocg_to_rgb(y: i32, co: i32, cg: i32) -> (i32, i32, i32) {
    let tmp = y - cg / 2;
    let g = tmp + cg;
    let b = tmp - co / 2;
    (b + co, g, b)
}

/// Read an RGB region of the WSI.
///
/// `x`, `y`, `w`, `h` are in level pixels with the padding already removed,
/// i.e. in the coordinates [`Geometry::size_at`] reports.
#[allow(clippy::too_many_arguments)]
pub fn read_region(
    src: &dyn Blocks,
    index: &BlockIndex,
    geom: Geometry,
    order: BandOrder,
    white: i32,
    level: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
) -> Result<Vec<u8>> {
    read_region_keeping(src, index, geom, order, white, &BlockCache::default(), level, x, y, w, h)
}

/// [`read_region`], taking the codeblocks it needs from `kept` where a read
/// before it decoded them, and leaving there the ones it decodes.
#[allow(clippy::too_many_arguments)]
pub fn read_region_keeping(
    src: &dyn Blocks,
    index: &BlockIndex,
    geom: Geometry,
    order: BandOrder,
    white: i32,
    kept: &BlockCache,
    level: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
) -> Result<Vec<u8>> {
    let mut out = petunia_core::array::zeroed(read_len(w, h, 3)?);
    read_region_into(
        src,
        index,
        geom,
        order,
        white,
        kept,
        level,
        x,
        y,
        w,
        h,
        (0, 3),
        ChannelStorage::Interleaved,
        &mut out,
    )?;
    Ok(out)
}

/// Reconstruct channels `channels.0..channels.1` of `(x, y, w, h)` directly
/// into `out` in the requested `layout`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_region_into(
    src: &dyn Blocks,
    index: &BlockIndex,
    geom: Geometry,
    order: BandOrder,
    white: i32,
    kept: &BlockCache,
    level: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    channels: (u32, u32),
    layout: ChannelStorage,
    out: &mut [u8],
) -> Result<()> {
    if index.version != Compressor::V1 && index.version != Compressor::V2 {
        return Err(Error::UnsupportedFormat("iSyntax: unknown compressor".into()));
    }
    let expected = read_len(w, h, channels.1 - channels.0)?;
    if out.len() != expected {
        return Err(Error::InvalidOperation {
            operation: "read_into",
            reason: format!("the buffer is {} bytes but the region is {expected}", out.len()),
        });
    }
    if expected == 0 {
        return Ok(());
    }
    let n = w as usize * h as usize;
    let pad = i64::from(geom.padding_at(level));
    let want = Window {
        x0: i64::from(x) + pad,
        x1: i64::from(x) + i64::from(w) + pad,
        y0: i64::from(y) + pad,
        y1: i64::from(y) + i64::from(h) + pad,
    };
    let budget = petunia_core::concurrency::inner_parallelism().max(1);
    let comp_threads = budget.min(3);
    let spare = budget.div_ceil(3);
    // A read whose components run on this thread reuses the buffers the thread
    // keeps between reads. One that spreads them over threads allocates afresh
    // and keeps nothing: its planes end up here, so a worker would keep buffers
    // it seldom gets back, and holding them was measured slower as well as
    // larger.
    let reuse = comp_threads == 1;
    let one = |component: u32| {
        let fill = if component == 0 { white } else { 0 };
        let mut cache = Decoded::new(kept);
        component_at(src, index, geom, order, component, level, want, fill, &mut cache, spare, reuse)
    };
    let planes: Vec<Plane> = if comp_threads > 1 {
        petunia_kernels::pool::map_units(3, comp_threads, |c| one(c as u32))
            .into_iter()
            .collect::<Result<_>>()?
    } else {
        (0..3u32).map(one).collect::<Result<_>>()?
    };

    let done = write_rgb([&planes[0][..n], &planes[1][..n], &planes[2][..n]], white, budget, channels, layout, out);
    if reuse {
        for p in planes {
            scratch::give(p);
        }
    }
    done
}

/// The bytes of `channels` channels of a `w` by `h` region.
///
/// # Errors
///
/// [`Error::InvalidOperation`] for more bytes than a buffer holds, which on a
/// 32-bit target is a read of 2 GiB.
pub(crate) fn read_len(w: u32, h: u32, channels: u32) -> Result<usize> {
    (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(channels as usize))
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| too_large(u64::from(w), u64::from(h)))
}

/// The samples of `times` windows of the size of `win`, as many as a [`Plane`]
/// can be made of.
///
/// # Errors
///
/// [`Error::InvalidOperation`] for more, which on a 32-bit target is a window
/// of 2 GiB of coefficients.
fn plane_samples(win: Window, times: usize) -> Result<usize> {
    let (w, h) = (win.width(), win.height());
    w.checked_mul(h)
        .and_then(|n| n.checked_mul(times))
        .filter(|&n| n <= Plane::MOST)
        .ok_or_else(|| too_large(w as u64, h as u64))
}

fn too_large(w: u64, h: u64) -> Error {
    Error::InvalidOperation {
        operation: "read",
        reason: format!("a region of {w} x {h} pixels needs more bytes than a buffer holds"),
    }
}

/// Convert the `Y`, `Co` and `Cg` planes of `n` samples each to channels
/// `channels.0..channels.1` of RGB, into `out` in `layout`.
fn write_rgb(
    [yp, cop, cgp]: [&[i32]; 3],
    white: i32,
    budget: usize,
    channels: (u32, u32),
    layout: ChannelStorage,
    out: &mut [u8],
) -> Result<()> {
    let n = yp.len();
    let nc = (channels.1 - channels.0) as usize;
    let color_threads = if n >= 32_768 { budget } else { 1 };

    let grain = petunia_kernels::pool::Grain { align: 1, least: 4096 };
    if channels == (0, 3) && layout == ChannelStorage::Interleaved {
        if color_threads > 1 {
            petunia_kernels::pool::for_range_into(out, 0, 3, grain, color_threads, |range, chunk| {
                crate::ycocg_rgb_interleaved(&yp[range.clone()], &cop[range.clone()], &cgp[range], white, chunk);
            });
        } else {
            crate::ycocg_rgb_interleaved(yp, cop, cgp, white, out);
        }
        return Ok(());
    }

    if channels == (0, 3) && layout == ChannelStorage::Planar {
        let (rp, rest) = out.split_at_mut(n);
        let (gp, bp) = rest.split_at_mut(n);
        if color_threads > 1 {
            let mut dsts: [&mut [u8]; 3] = [rp, gp, bp];
            petunia_kernels::pool::for_range_into_each(&mut dsts, 0, 1, grain, color_threads, |range, chunks| {
                let [r, g, b] = chunks else { unreachable!("three planes") };
                crate::ycocg_rgb_planar(&yp[range.clone()], &cop[range.clone()], &cgp[range], white, r, g, b);
            });
        } else {
            crate::ycocg_rgb_planar(yp, cop, cgp, white, rp, gp, bp);
        }
        return Ok(());
    }

    let scale = Scale::new(white);
    // Channel subset (1 or 2 channels) in either layout.
    let (c0, c1) = (channels.0 as usize, channels.1 as usize);
    match layout {
        ChannelStorage::Interleaved => {
            for i in 0..n {
                let (r, g, b) = ycocg_to_rgb(yp[i], cop[i], cgp[i]);
                let rgb = [scale.map(r), scale.map(g), scale.map(b)];
                out[i * nc..(i + 1) * nc].copy_from_slice(&rgb[c0..c1]);
            }
        }
        ChannelStorage::Planar => {
            for i in 0..n {
                let (r, g, b) = ycocg_to_rgb(yp[i], cop[i], cgp[i]);
                let rgb = [scale.map(r), scale.map(g), scale.map(b)];
                for (j, ch) in (c0..c1).enumerate() {
                    out[j * n + i] = rgb[ch];
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A region is as many bytes as its samples, and its planes hold as many
    /// coefficients as its windows. More than a buffer holds of either is an
    /// error, where a product cut to a count's bits would be a short buffer.
    #[test]
    fn a_region_larger_than_a_buffer_is_an_error() {
        let fits = |n: u64| isize::try_from(n).ok().map(isize::unsigned_abs);
        for (w, h, c) in [(300, 200, 3), (0, 7, 3), (1 << 16, 1 << 15, 1), (1 << 16, 1 << 16, 3), (150_000, 90_000, 3)] {
            let bytes = u64::from(w) * u64::from(h) * u64::from(c);
            assert_eq!(read_len(w, h, c).ok(), fits(bytes), "{c} channels of {w} x {h}");
        }
        assert!(read_len(u32::MAX, u32::MAX, 3).is_err());
        let window = |w: i64, h: i64| Window { x0: 3, x1: 3 + w, y0: 5, y1: 5 + h };
        for (w, h) in [(300, 200), (1 << 15, 1 << 14), (1 << 16, 1 << 14), (1 << 17, 1 << 16)] {
            // A line more than the samples, so that the plane starts on one.
            let bytes = (w * h * 4 + 16) as u64 * 4;
            let samples = fits(bytes).map(|_| (w * h * 4) as usize);
            assert_eq!(plane_samples(window(w, h), 4).ok(), samples, "{w} x {h}");
        }
        assert!(plane_samples(window(1 << 31, 1 << 31), 4).is_err());
    }

    /// A region outside what a level's coefficients cover is an error. Its
    /// windows at the coarser scales are empty, and the rebuild once looked for
    /// the last sample of an empty row.
    #[test]
    fn a_region_outside_the_levels_coefficients_is_an_error() {
        struct Empty;
        impl Blocks for Empty {
            fn bytes(&self, _: u64, _: u64) -> Result<Vec<u8>> {
                Ok(vec![0; 6])
            }
        }
        let block = |is_ll| crate::blocks::Codeblock { offset: 16 + u64::from(is_ll), length: 6, x: 0, y: 0, component: 0, scale: 6, is_ll, template: 0 };
        let template = crate::blocks::BlockTemplate { width: 128, height: 128, component: 0, scale: 6, is_ll: false };
        let index = BlockIndex::new(vec![block(false), block(true)], vec![template], Compressor::V2, 0).unwrap();
        let read = |geom: Geometry, x: u32, y: u32| {
            let mut out = [0u8; 3 * 16];
            read_region_into(
                &Empty, &index, geom, BandOrder::default(), 255, &BlockCache::default(), 0, x, y, 4, 4, (0, 3), ChannelStorage::Interleaved, &mut out,
            )
        };
        // A slide of 100 x 100 with seven scales is all margin.
        let narrow = Geometry { padded_width: 100, padded_height: 100, scales: 7 };
        // One whose header states one scale and whose blocks are of seven.
        let shallow = Geometry { padded_width: 4096, padded_height: 4096, scales: 1 };
        for (geom, x, y) in [(narrow, 0, 0), (shallow, 5000, 0), (shallow, 0, 5000), (shallow, 1 << 30, 1 << 30)] {
            let got = read(geom, x, y);
            assert!(matches!(got, Err(Error::InvalidFormat(_))), "{geom:?} at ({x}, {y}): {got:?}");
        }
        assert!(read(shallow, 0, 0).is_ok());
        assert!(read(Geometry { padded_width: 4096, padded_height: 4096, scales: 7 }, 100, 100).is_ok());
    }

    /// The cache keeps blocks up to its budget, the oldest leaving first,
    /// and a block it has is not counted twice.
    #[test]
    fn the_block_cache_holds_its_budget_and_no_more() {
        let cache = BlockCache::default();
        // Three planes of 128 x 128, as a high-pass codeblock decodes.
        let block = || -> Planes {
            Arc::new(FlatCoefficients {
                data: vec![0i16; 3 * 128 * 128].into_boxed_slice(),
                plane_len: 128 * 128,
                types: 3,
            })
        };
        let size = BlockCache::size(&block());
        let fits = BlockCache::BUDGET / size;
        for offset in 0..fits as u64 + 10 {
            cache.put(offset, &block());
            cache.put(offset, &block());
            assert!(cache.bytes() <= BlockCache::BUDGET);
        }
        assert_eq!(cache.bytes(), fits * size);
        assert!(cache.get(0).is_none() && cache.get(9).is_none(), "the oldest left");
        assert!(cache.get(10).is_some() && cache.get(fits as u64 + 9).is_some());
        cache.clear();
        assert_eq!(cache.bytes(), 0);
        assert!(cache.get(fits as u64 + 9).is_none());
    }

    /// The bytes a cache counts are those of the blocks it holds, whichever
    /// threads put blocks in, push others out and empty it at once.
    #[test]
    fn the_block_cache_counts_what_it_holds() {
        let cache = BlockCache::default();
        let block = || FlatCoefficients { data: vec![0; 3 << 14].into_boxed_slice(), plane_len: 1 << 14, types: 3 };
        let working = AtomicUsize::new(8);
        std::thread::scope(|s| {
            for seed in 0..8u64 {
                let (cache, working) = (&cache, &working);
                s.spawn(move || {
                    let mut x = 0x9E37_79B9_7F4A_7C15 ^ seed;
                    for _ in 0..4000 {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        cache.get_or_decode(x % 1000, || Ok(block())).unwrap();
                    }
                    working.fetch_sub(1, Ordering::Relaxed);
                });
            }
            while working.load(Ordering::Relaxed) > 0 {
                cache.clear();
                // A count that went below zero wraps to far more than this.
                assert!(cache.bytes() <= 2 * BlockCache::BUDGET, "{} bytes", cache.bytes());
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        });
        let held: usize = cache.shards.iter().flat_map(|s| s.inner.lock().unwrap().slots.iter().map(|s| s.bytes).collect::<Vec<_>>()).sum();
        assert_eq!(cache.bytes(), held);
        cache.clear();
        assert_eq!(cache.bytes(), 0);
    }

    fn geom() -> Geometry {
        // test_002: 7 scales, axis ranges 0..52761 and 0..48279.
        Geometry { padded_width: 52762, padded_height: 48280, scales: 7 }
    }

    /// The padding the axis ranges hide, and how it carries up the pyramid.
    ///
    /// Level 0's value is the file's, since `test_002`'s first valid-data
    /// envelope vertex sits at x = 381, which is `(3 << 7) - 3` exactly. Every
    /// level above it follows the coordinate relation the reconstruction uses,
    /// where a parent sample sits at child position `2i + 2`. Reapplying the
    /// `3 << scales` formula instead is one pixel out at every level and leaves
    /// the pyramid a coarse pixel adrift from itself.
    #[test]
    fn padding_carries_up_the_pyramid_the_way_the_coordinates_do() {
        let g = geom();
        assert_eq!(g.padding(), 381, "the file's own envelope vertex");
        assert_eq!(g.size_at(0), (52000, 47518));
        assert_eq!(g.padding_at(1), 190, "not 189, which is (3 << 6) - 3");
        assert_eq!(g.padding_at(2), 94);
        for l in 0..g.scales - 1 {
            assert_eq!(
                g.padding_at(l + 1),
                g.padding_at(l).saturating_sub(1) / 2,
                "level {l}'s padding must halve the way its coordinates do"
            );
        }
    }

    /// A slide with no pyramid has no padding to remove.
    #[test]
    fn a_single_scale_slide_has_no_padding() {
        let g = Geometry { padded_width: 100, padded_height: 80, scales: 0 };
        assert_eq!(g.padding(), 0);
        assert_eq!(g.size_at(0), (100, 80));
    }

    #[test]
    fn levels_halve_the_padded_extent() {
        let g = geom();
        assert_eq!(g.padded_at(0), (52762, 48280));
        assert_eq!(g.padded_at(1), (26381, 24140));
        assert_eq!(g.padded_at(6), (825, 755));
    }

    /// A window's parent must cover it with halo to spare and stay inside the
    /// level above. The part that matters is that the grid it implies must
    /// start at or before the child window does.
    ///
    /// A parent sample `i` lands at child position `2i + 2`, so the grid built
    /// from a parent window starts at child coordinate `2 * p.x0 + 1`. If that
    /// is greater than the child window's own origin the reconstruction has
    /// nowhere to read its first column from.
    #[test]
    fn a_parent_window_covers_its_child_with_halo() {
        for (x0, x1) in [(100i64, 228i64), (1, 9), (7, 8), (1533, 1833)] {
            let w = Window { x0, x1, y0: x0, y1: x1 };
            let p = w.parent(10_000, 10_000);
            let grid_starts = 2 * p.x0 + 1;
            assert!(grid_starts <= w.x0, "grid starts at {grid_starts} but the child at {x0}");
            assert!(2 * p.x1 + 1 >= w.x1, "parent must reach past the child's end");
            assert_eq!(
                p.x0,
                ((w.x0 - 2).div_euclid(2) - HALO).max(0),
                "the low side is the child's own parent index, less the halo"
            );
        }
        // Clamped at the edges rather than running negative.
        let edge = Window { x0: 0, x1: 8, y0: 0, y1: 8 }.parent(4, 4);
        assert_eq!((edge.x0, edge.y0), (0, 0));
        assert!(edge.x1 <= 4 && edge.y1 <= 4);
    }

    /// The band order is positional on both versions, and only one version's
    /// declared vocabulary happens to agree with it.
    ///
    /// This test records the disagreement. The obvious reading of v1's list,
    /// `LL LH HL HH` with `LH` stored first, is wrong, and being wrong about it
    /// weaves a comb through the picture rather than breaking it.
    #[test]
    fn the_declared_band_names_agree_on_v2_and_not_on_v1() {
        let o = BandOrder::default();
        assert_eq!((o.hl, o.lh, o.hh), (0, 1, 2));
        let names = |v: [&str; 4]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(BandOrder::names_agree(&names(["HL", "LH", "HH", "LL"])), "v2 agrees");
        assert!(!BandOrder::names_agree(&names(["LL", "LH", "HL", "HH"])), "v1 does not");
    }

    /// The interleave, derived from the file's own block coordinates.
    ///
    /// The reconstruction has to know where a low-pass sample sits relative to
    /// the high-pass samples around it. The obvious answer of low-pass on the
    /// even positions, as JPEG 2000 has it, is wrong here and does not look
    /// wrong. It gives a slide with the right colours, shape and
    /// brightness that is soft and mottled at the pixel scale, which reads as
    /// lossy compression.
    ///
    /// The file settles it without any reference to how it looks. Both
    /// coordinates below are checked against real blocks by
    /// `blocks::tests::block_coordinates_land_on_subband_indices`. A scale-`s`
    /// high-pass coefficient `i` sits at full-resolution position
    /// `subband_origin(s) + i * subband_step(s)`, and the `LL` for that scale
    /// sits half a step further on at `+ 2^s`, which is exactly the shift
    /// `blocks::v1_blocks` folds out of v1's `LL` coordinates. Convert both into
    /// the coordinates of the level they reconstruct and the answer is forced.
    #[test]
    fn the_low_pass_sits_on_the_odd_samples_of_its_level() {
        use crate::blocks::{subband_origin, subband_step};

        for s in 0..8u32 {
            // Level-`s` sample `j` is at full-resolution position
            // `2^(s+1) - 2 + j * 2^s`; invert that to read a position back.
            let level_coord = |full: i64| (full - ((2 << s) - 2)) / (1 << s);
            for i in 0..4i64 {
                let hp = subband_origin(s) + i * subband_step(s);
                let ll = hp + (1 << s);
                assert_eq!(
                    level_coord(hp),
                    2 * i + 1,
                    "scale {s}: high-pass {i} must land on an odd sample of level {s}"
                );
                assert_eq!(
                    level_coord(ll),
                    2 * i + 2,
                    "scale {s}: the low-pass for high-pass {i} must land on the *next* even \
                     sample, not the one before it"
                );
            }
        }
    }

    /// The colour transform must invert its forward direction exactly. It is
    /// the reversible lifting form, so this holds for every value rather than
    /// on average.
    #[test]
    fn ycocg_inverts_the_forward_transform() {
        for r in (0..256).step_by(17) {
            for g in (0..256).step_by(23) {
                for b in (0..256).step_by(29) {
                    let co = r - b;
                    let t = b + co / 2;
                    let cg = g - t;
                    let y = t + cg / 2;
                    assert_eq!(ycocg_to_rgb(y, co, cg), (r, g, b), "rgb {r} {g} {b}");
                }
            }
        }
    }

    #[test]
    fn ycocg_halves_toward_zero_not_downward() {
        // -1 / 2 is 0, not -1. An arithmetic shift would give -1 and tint every
        // dark pixel.
        assert_eq!(ycocg_to_rgb(100, -1, 0), (99, 100, 100));
    }
}
