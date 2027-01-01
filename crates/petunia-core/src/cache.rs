// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A shared, thread-safe LRU of decoded tiles, and the decorators that put it
//! in front of any backend.
//!
//! This layer caches decoded pixels only, keyed by native tile. Raw file bytes
//! belong to another layer, since the OS page cache handles a local mapping and
//! a [`crate::Source`] that fetches knows which ranges are already in flight.
//! The cost worth avoiding here is the decode, which runs to milliseconds per
//! tile against microseconds to re-read its compressed bytes.
//!
//! A cache pays off when reads revisit a tile, as they do when a viewer pans,
//! when regions overlap, and when a walk steps off the native grid. It is a
//! pure loss on one sequential sweep of a slide, where each tile is visited
//! once and inserting it only evicts something more useful. Nothing here is on
//! by default, and [`CachedLevel::sequential`] opts a streaming pass back out.
//!
//! [`TileCache`] is sharded, because `par_tiles` runs one worker per core and a
//! single mutex around a hot LRU would serialise them. Each shard is an LRU
//! with O(1) get and insert, built as an intrusive list over a slab so a touch
//! never scans. The byte budget is the cache's, not each shard's. A shard's
//! share of it could be smaller than one large tile, such as a 1024 x 1024
//! frame, so eviction takes the least recently used tile of any shard.
//!
//! [`CachedLevel`], and [`cached`] which re-serves a whole [`crate::Scan`]
//! through one, wrap an opened slide so a consumer gets caching over a backend
//! that has none. Backends that cache natively use [`TileCache`] directly,
//! keyed in their own units.
//!
//! An evicted tile that no reader still holds keeps its buffer in the cache, so
//! that the next decode fills it ([`TileCache::buffer`]). A new buffer is
//! memory the system maps a page at a time as the decode first writes it, and
//! on a walk that evicts a tile for each one it decodes, that cost a tenth of
//! the decode.
//!
//! [`Releasable`] holds what a backend builds on its first read, such as a
//! decoded associated image or an index, until
//! [`LevelBackend::release`] drops it.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, TryLockError};

pub use petunia_kernels::wait::{OnceValue, Shared};

use crate::Result;
use crate::axes::Plane;
use crate::backend::{tile_rect, LevelBackend};
use crate::array::Array;
use crate::pixel::ChannelStorage;
use crate::backend::LevelInfo;
use crate::region::{LevelRect, Selection};

/// Identity of one decoded tile across every image and level of a container.
///
/// `unit` is whatever the producer treats as its indivisible decode unit. That
/// is a `row * cols + col` tile index for a tiled backend, a frame index for
/// DICOM, and a blob id elsewhere. Two producers must not share a [`TileCache`]
/// unless
/// they agree on that meaning, which in practice means one cache per container.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileKey {
    /// Index into [`crate::Scan::images`].
    pub image: u32,
    /// Pyramid level.
    pub level: u32,
    /// Timepoint.
    pub t: u32,
    /// Focal plane.
    pub z: u32,
    /// First channel of the decoded range.
    pub c0: u32,
    /// Number of channels interleaved in the decoded tile.
    pub c_len: u32,
    /// Producer-defined decode-unit index. See the struct docs.
    pub unit: u64,
}

impl TileKey {
    /// Key for a tile of `(image, level)` at `plane`, covering channels
    /// `c.0..c.1`, at native tile index `unit`.
    pub fn new(image: u32, level: u32, plane: Plane, c: (u32, u32), unit: u64) -> Self {
        TileKey {
            image,
            level,
            t: plane.t,
            z: plane.z,
            c0: c.0,
            c_len: c.1.saturating_sub(c.0),
            unit,
        }
    }

    /// A 64-bit avalanche of the whole key, used to pick a shard.
    ///
    /// `DefaultHasher` is avoided here because this runs on every lookup, and
    /// SipHash of a 32-byte key is real work next to a hash-map probe. The
    /// multiply-xor below costs a few cycles and balances shards well enough.
    fn mix(&self) -> u64 {
        // splitmix64's finalizer, fed a cheap fold of the fields.
        let mut x = self.unit
            ^ ((self.image as u64) << 56)
            ^ ((self.level as u64) << 48)
            ^ ((self.t as u64) << 40)
            ^ ((self.z as u64) << 32)
            ^ ((self.c0 as u64) << 24)
            ^ ((self.c_len as u64) << 16);
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }
}

/// Fast non-cryptographic hasher for [`TileKey`] shard maps, avoiding SipHash
/// overhead on every tile lookup.
#[derive(Default, Clone, Copy)]
struct TileKeyBuildHasher;

struct TileKeyHasher(u64);

impl BuildHasher for TileKeyBuildHasher {
    type Hasher = TileKeyHasher;

    #[inline]
    fn build_hasher(&self) -> TileKeyHasher {
        TileKeyHasher(0)
    }
}

impl Hasher for TileKeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut x = self.0;
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^ (x >> 31)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

/// Cache-line padding isolating hot atomics and shard locks.
#[repr(align(128))]
struct CachePadded<T>(T);

/// One shard and its lock-free published oldest-entry stamp.
#[repr(align(128))]
struct ShardSlot {
    /// Stamp of this shard's least recently used entry, or `u64::MAX` when empty.
    oldest: AtomicU64,
    shard: Mutex<Shard>,
}

impl ShardSlot {
    fn new() -> Self {
        ShardSlot { oldest: AtomicU64::new(u64::MAX), shard: Mutex::new(Shard::new()) }
    }

    #[inline]
    fn publish_oldest(&self, s: &Shard) {
        self.oldest.store(s.oldest().unwrap_or(u64::MAX), Ordering::Relaxed);
    }
}

/// Sentinel for "no slot" in the intrusive LRU list.
const NIL: u32 = u32::MAX;

struct Slot {
    key: TileKey,
    /// `None` once the slot is free.
    img: Option<Arc<Array>>,
    bytes: usize,
    /// The cache's clock at the tile's last use, which orders tiles by
    /// recency across shards.
    stamp: u64,
    prev: u32,
    next: u32,
}

/// What a decode in flight has come to.
enum Outcome {
    Running,
    Done(Arc<Array>),
    Failed,
}

/// One decode in flight, which the threads that miss on its key while it runs
/// wait for instead of decoding the tile again.
struct Flight {
    outcome: Mutex<Outcome>,
    ready: Condvar,
}

/// One shard, an LRU with O(1) get, insert and evict, which the cache evicts
/// from to keep every shard together within its budget.
///
/// `slots` is a slab; `head` is the most-recently-used end. Entries are
/// unlinked and relinked by index, so a touch never scans.
///
/// Nothing here drops a tile. Removal hands the payload back to the caller,
/// which drops it once the shard is unlocked, because freeing a large tile
/// can unmap memory and every other thread on the shard would wait for it.
struct Shard {
    map: HashMap<TileKey, u32, TileKeyBuildHasher>,
    /// The decodes [`TileCache::get_or_insert_with`] has in flight.
    flights: HashMap<TileKey, Arc<Flight>, TileKeyBuildHasher>,
    slots: Vec<Slot>,
    free: Vec<u32>,
    head: u32,
    tail: u32,
    used_bytes: usize,
    hits: u64,
    misses: u64,
}

impl Shard {
    fn new() -> Self {
        Shard {
            map: HashMap::with_hasher(TileKeyBuildHasher),
            flights: HashMap::with_hasher(TileKeyBuildHasher),
            slots: Vec::new(),
            free: Vec::new(),
            head: NIL,
            tail: NIL,
            used_bytes: 0,
            hits: 0,
            misses: 0,
        }
    }

    fn unlink(&mut self, idx: u32) {
        let (prev, next) = {
            let s = &self.slots[idx as usize];
            (s.prev, s.next)
        };
        if prev == NIL {
            self.head = next;
        } else {
            self.slots[prev as usize].next = next;
        }
        if next == NIL {
            self.tail = prev;
        } else {
            self.slots[next as usize].prev = prev;
        }
    }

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

    /// The resident tile for `key`, made the most recently used as of
    /// `stamp`, without counting the lookup.
    fn touch(&mut self, key: &TileKey, stamp: u64) -> Option<Arc<Array>> {
        let idx = self.map.get(key).copied()?;
        self.unlink(idx);
        self.push_front(idx);
        let slot = &mut self.slots[idx as usize];
        slot.stamp = slot.stamp.max(stamp);
        slot.img.clone()
    }

    fn get(&mut self, key: &TileKey, stamp: u64) -> Option<Arc<Array>> {
        let img = self.touch(key, stamp);
        match img {
            Some(_) => self.hits += 1,
            None => self.misses += 1,
        }
        img
    }

    /// Unlink `key`, keeping its slot for reuse, and hand back its payload.
    fn remove(&mut self, key: &TileKey) -> Option<Arc<Array>> {
        let idx = self.map.remove(key)?;
        self.unlink(idx);
        let slot = &mut self.slots[idx as usize];
        self.used_bytes = self.used_bytes.saturating_sub(slot.bytes);
        slot.bytes = 0;
        self.free.push(idx);
        slot.img.take()
    }

    /// The least recently used tile's stamp, or `None` when the shard is
    /// empty.
    fn oldest(&self) -> Option<u64> {
        (self.tail != NIL).then(|| self.slots[self.tail as usize].stamp)
    }

    /// Evict the least recently used tile, when its stamp is still `stamp`,
    /// adding its payload to `evicted`. Whether it did.
    fn evict_oldest(&mut self, stamp: u64, evicted: &mut Vec<Arc<Array>>) -> bool {
        if self.oldest() != Some(stamp) {
            return false;
        }
        let victim = self.slots[self.tail as usize].key;
        evicted.extend(self.remove(&victim));
        true
    }

    /// Store `img` under `key`, used as of `stamp`, adding the payload it
    /// displaces to `evicted`. Keeping within the budget is the cache's job.
    fn insert(&mut self, key: TileKey, img: Arc<Array>, stamp: u64, evicted: &mut Vec<Arc<Array>>) {
        let bytes = img.as_slice().len();
        evicted.extend(self.remove(&key));
        let img = Some(img);
        let idx = match self.free.pop() {
            Some(idx) => {
                let slot = &mut self.slots[idx as usize];
                slot.key = key;
                slot.img = img;
                slot.bytes = bytes;
                slot.stamp = stamp;
                idx
            }
            None => {
                self.slots.push(Slot {
                    key,
                    img,
                    bytes,
                    stamp,
                    prev: NIL,
                    next: NIL,
                });
                (self.slots.len() - 1) as u32
            }
        };
        self.push_front(idx);
        self.map.insert(key, idx);
        self.used_bytes += bytes;
    }

    /// Empty the shard, handing back every payload.
    fn clear(&mut self) -> Vec<Slot> {
        self.map.clear();
        self.free.clear();
        self.head = NIL;
        self.tail = NIL;
        self.used_bytes = 0;
        std::mem::take(&mut self.slots)
    }
}

/// Hit / miss / occupancy counters, summed across shards.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub entries: usize,
    pub used_bytes: usize,
    pub budget_bytes: usize,
}

impl CacheStats {
    /// Hit rate in `0.0..=1.0`, or `None` before any lookup.
    pub fn hit_rate(&self) -> Option<f64> {
        let total = self.hits + self.misses;
        (total > 0).then_some(self.hits as f64 / total as f64)
    }
}

/// Lock a part of the cache, whatever a thread that panicked with it did.
/// The cache runs none of its callers' code with a lock held, so such a panic
/// is one of its own and leaves at worst a count off, where refusing the lock
/// would fail every read that uses the cache from then on.
fn locked<T>(part: &Mutex<T>) -> MutexGuard<'_, T> {
    part.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A sharded, byte-bounded LRU of decoded tiles.
///
/// Cheap to clone through an [`Arc`] and safe to share across the threads
/// `par_tiles` spawns. See the [module docs](self) for what belongs in it.
///
/// ```
/// use std::sync::Arc;
/// use petunia_core::{Array, ChannelStorage, SampleType, TileCache, TileKey, Plane};
///
/// let cache = TileCache::new(8 * 1024 * 1024);
/// let key = TileKey::new(0, 0, Plane::ZERO, (0, 3), 17);
/// assert!(cache.get(&key).is_none());
///
/// let tile = Array::new([1, 1, 256, 256, 3], ChannelStorage::Interleaved, SampleType::U8);
/// cache.insert(key, Arc::new(tile));
/// assert!(cache.get(&key).is_some());
/// assert_eq!(cache.stats().hits, 1);
/// ```
pub struct TileCache {
    shards: Box<[ShardSlot]>,
    /// Always a power of two, so shard selection is a mask.
    mask: u64,
    /// Maximum evicted buffers retained in `spares`.
    max_spares: usize,
    /// Atomic so [`TileCache::set_budget_bytes`] can re-budget a cache that is
    /// already shared with reader threads.
    budget_bytes: CachePadded<AtomicUsize>,
    /// The bytes stored across every shard.
    used_bytes: CachePadded<AtomicUsize>,
    /// Counts lookups and inserts, stamping each tile with its last use.
    clock: CachePadded<AtomicU64>,
    /// Buffers of evicted tiles that no reader still held, for
    /// [`TileCache::buffer`] to hand out.
    spares: Mutex<Option<Vec<Vec<u8>>>>,
}

/// The evicted tiles' buffers a single-shard cache keeps. A walk decodes a
/// tile for each it evicts, so it needs one, and a second covers two decodes
/// in flight. Multi-shard caches scale this with shard count.
const SPARES: usize = 2;

impl TileCache {
    /// A cache holding at most `budget_bytes` of decoded pixels, with a shard
    /// count chosen from the machine's parallelism.
    ///
    /// A budget of `0` disables storage, so lookups always miss and inserts are
    /// dropped. That is the cheapest way for a caller to turn caching off
    /// without branching at every call site.
    pub fn new(budget_bytes: usize) -> Self {
        // One shard per two cores, clamped: enough to keep `par_tiles` workers
        // off each other's locks. The budget is shared, so the count does not
        // limit the size of a tile.
        let shards = crate::concurrency::cores().div_ceil(2).clamp(1, 16);
        Self::with_shards(budget_bytes, shards)
    }

    /// As [`TileCache::new`], with an explicit shard count.
    ///
    /// The count is rounded up to a power of two. Mostly for tests that want
    /// deterministic placement.
    pub fn with_shards(budget_bytes: usize, shards: usize) -> Self {
        let shards = shards.max(1).next_power_of_two();
        let vec: Vec<ShardSlot> = (0..shards).map(|_| ShardSlot::new()).collect();
        TileCache {
            shards: vec.into_boxed_slice(),
            mask: (shards - 1) as u64,
            max_spares: SPARES.max(shards * 2),
            budget_bytes: CachePadded(AtomicUsize::new(budget_bytes)),
            used_bytes: CachePadded(AtomicUsize::new(0)),
            clock: CachePadded(AtomicU64::new(0)),
            spares: Mutex::new(None),
        }
    }

    /// A buffer of `len` bytes to decode a tile into, which reuses the buffer
    /// of a tile the cache evicted when it keeps one of about that size. Its
    /// bytes are whatever they were, so the decode must write every one.
    ///
    /// The cache keeps evicted buffers from the first call on. One whose
    /// decodes never ask would only hold memory beyond its budget.
    pub fn buffer(&self, len: usize) -> Vec<u8> {
        let spare = self.spares.lock().ok().and_then(|mut spares| {
            let spares = spares.get_or_insert_default();
            let at = spares.iter().position(|v| (len..=len.saturating_mul(2)).contains(&v.capacity()))?;
            Some(spares.swap_remove(at))
        });
        match spare {
            Some(mut v) => {
                v.resize(len, 0);
                v
            }
            None => petunia_kernels::mem::zeroed(len),
        }
    }

    /// Keep the buffers of `evicted` tiles that no reader still holds, up to
    /// `max_spares` beyond the budget, and drop the rest once the lock is free.
    /// None are kept before [`TileCache::buffer`] has asked for one.
    fn keep_spares(&self, evicted: Vec<Arc<Array>>) {
        if evicted.is_empty() {
            return;
        }
        let mut evicted = evicted.into_iter();
        if let Ok(mut spares) = self.spares.lock()
            && let Some(spares) = spares.as_mut()
        {
            while spares.len() < self.max_spares {
                let Some(img) = evicted.next() else { break };
                if let Ok(img) = Arc::try_unwrap(img) {
                    spares.push(img.into_vec());
                }
            }
        }
        drop(evicted);
    }

    /// Drop the buffers kept for reuse.
    fn drop_spares(&self) {
        if let Ok(mut spares) = self.spares.lock()
            && let Some(spares) = spares.as_mut()
        {
            *spares = Vec::new();
        }
    }

    /// The next stamp of the cache's clock.
    fn tick(&self) -> u64 {
        self.clock.0.fetch_add(1, Ordering::Relaxed)
    }

    /// Store `img` under `key` in its shard, which is locked as `s`, keeping
    /// [`TileCache::used_bytes`] and the shard's published oldest stamp in step.
    /// Its displaced payload goes to `evicted`.
    fn store(
        &self,
        slot: &ShardSlot,
        s: &mut Shard,
        key: TileKey,
        img: Arc<Array>,
        evicted: &mut Vec<Arc<Array>>,
    ) {
        let before = s.used_bytes;
        s.insert(key, img, self.tick(), evicted);
        slot.publish_oldest(s);
        self.account(before, s.used_bytes);
    }

    /// Move [`TileCache::used_bytes`] by a shard's change from `before` to
    /// `after`.
    fn account(&self, before: usize, after: usize) {
        if after >= before {
            self.used_bytes.0.fetch_add(after - before, Ordering::Relaxed);
        } else {
            self.used_bytes.0.fetch_sub(before - after, Ordering::Relaxed);
        }
    }

    /// Evict the least recently used tiles, of whichever shards hold them,
    /// until the cache is within its budget, adding their payloads to
    /// `evicted`.
    ///
    /// Scans each shard's published atomic `oldest` stamp without locking,
    /// then locks only the victim shard. If the victim moved before the lock
    /// was acquired, the stamp is refreshed and the loop retries.
    fn shrink(&self, evicted: &mut Vec<Arc<Array>>) {
        while self.used_bytes.0.load(Ordering::Relaxed) > self.budget_bytes() {
            let mut best_stamp = u64::MAX;
            let mut best_idx = None;
            for (i, slot) in self.shards.iter().enumerate() {
                let stamp = slot.oldest.load(Ordering::Relaxed);
                if stamp < best_stamp {
                    best_stamp = stamp;
                    best_idx = Some(i);
                }
            }
            let Some(i) = best_idx else { return };
            let slot = &self.shards[i];
            let mut s = locked(&slot.shard);
            let before = s.used_bytes;
            if s.evict_oldest(best_stamp, evicted) {
                slot.publish_oldest(&s);
                self.account(before, s.used_bytes);
            } else {
                slot.publish_oldest(&s);
            }
        }
    }

    fn shard(&self, key: &TileKey) -> &ShardSlot {
        &self.shards[(key.mix() & self.mask) as usize]
    }

    /// The decoded tile for `key`, if it is still resident.
    ///
    /// Counts as a hit or a miss either way.
    pub fn get(&self, key: &TileKey) -> Option<Arc<Array>> {
        let slot = self.shard(key);
        let stamp = self.tick();
        let mut s = locked(&slot.shard);
        let img = s.get(key, stamp);
        if img.is_some() {
            slot.publish_oldest(&s);
        }
        img
    }

    /// Store `img` under `key`, evicting the least recently used tiles until
    /// the cache is within its budget.
    ///
    /// A tile larger than the whole budget is served but never stored, so a
    /// zero or tiny budget degrades to no cache instead of thrashing.
    pub fn insert(&self, key: TileKey, img: Arc<Array>) {
        if img.as_slice().len() > self.budget_bytes() {
            return;
        }
        let mut evicted = Vec::new();
        {
            let slot = self.shard(&key);
            let mut s = locked(&slot.shard);
            self.store(slot, &mut s, key, img, &mut evicted);
        }
        self.shrink(&mut evicted);
        self.keep_spares(evicted);
    }

    /// Fetch `key`, or produce it with `decode` and store it.
    ///
    /// The first thread to miss on a key decodes it outside the lock, and the
    /// threads that miss on it meanwhile wait for that decode rather than
    /// running their own, so a burst of readers on neighbouring regions pays
    /// one decode per tile. A waiter counts as a hit, so [`CacheStats::misses`]
    /// counts decodes. If the decode fails or panics, each waiter tries again
    /// as if it had just missed.
    ///
    /// # Errors
    ///
    /// Whatever `decode` returns.
    pub fn get_or_insert_with<F>(&self, key: TileKey, decode: F) -> Result<Arc<Array>>
    where
        F: FnOnce() -> Result<Array>,
    {
        let slot = self.shard(&key);
        // Once more for each decode this thread waited for that failed.
        loop {
            if self.budget_bytes() == 0 {
                return Ok(Arc::new(decode()?));
            }
            let stamp = self.tick();
            let flight = {
                let mut s = locked(&slot.shard);
                if let Some(img) = s.touch(&key, stamp) {
                    s.hits += 1;
                    slot.publish_oldest(&s);
                    return Ok(img);
                }
                match s.flights.get(&key) {
                    Some(flight) => Err(Arc::clone(flight)),
                    None => {
                        s.misses += 1;
                        let flight = Arc::new(Flight { outcome: Mutex::new(Outcome::Running), ready: Condvar::new() });
                        s.flights.insert(key, Arc::clone(&flight));
                        Ok(flight)
                    }
                }
            };
            let flight = match flight {
                Ok(flight) => {
                    let mut landing = Landing { cache: self, key, flight, img: None };
                    let img = Arc::new(decode()?);
                    landing.img = Some(Arc::clone(&img));
                    return Ok(img);
                }
                Err(flight) => flight,
            };
            let mut outcome = locked(&flight.outcome);
            if matches!(*outcome, Outcome::Running) {
                outcome = crate::concurrency::blocked(|| {
                    flight.ready.wait_while(outcome, |o| matches!(o, Outcome::Running)).unwrap_or_else(PoisonError::into_inner)
                });
            }
            let img = match &*outcome {
                Outcome::Done(img) => Some(Arc::clone(img)),
                _ => None,
            };
            drop(outcome);
            if let Some(img) = img {
                locked(&slot.shard).hits += 1;
                return Ok(img);
            }
        }
    }

    /// Drop everything, the buffers kept for reuse too. Counters are
    /// preserved.
    pub fn clear(&self) {
        self.drop_spares();
        for slot in self.shards.iter() {
            let slots = {
                let mut s = locked(&slot.shard);
                let before = s.used_bytes;
                let slots = s.clear();
                slot.oldest.store(u64::MAX, Ordering::Relaxed);
                self.account(before, 0);
                slots
            };
            drop(slots);
        }
    }

    /// The configured byte budget across all shards.
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes.0.load(Ordering::Relaxed)
    }

    /// Re-budget in place, evicting immediately down to the new size and
    /// dropping the buffers kept for reuse.
    ///
    /// Takes `&self`, so a consumer running its own output cache can shrink
    /// this one, or set it to `0`, without rebuilding the reader. Under
    /// concurrent traffic the footprint can pass the budget by the tiles being
    /// stored at that moment, until their inserts evict.
    pub fn set_budget_bytes(&self, bytes: usize) {
        self.budget_bytes.0.store(bytes, Ordering::Relaxed);
        let mut evicted = Vec::new();
        self.shrink(&mut evicted);
        drop(evicted);
        self.drop_spares();
    }

    /// Hit, miss and occupancy counters summed across shards.
    ///
    /// Each shard is locked in turn rather than all at once, so under
    /// concurrent traffic this is a close approximation, not a snapshot.
    pub fn stats(&self) -> CacheStats {
        let mut out = CacheStats {
            budget_bytes: self.budget_bytes(),
            ..Default::default()
        };
        for slot in self.shards.iter() {
            let s = locked(&slot.shard);
            out.hits += s.hits;
            out.misses += s.misses;
            out.entries += s.map.len();
            out.used_bytes += s.used_bytes;
        }
        out
    }
}

/// The end of a decode [`TileCache::get_or_insert_with`] runs. On drop it
/// stores the tile when there is one, retires the flight and wakes its
/// waiters, on success, on error and on a panic alike.
struct Landing<'a> {
    cache: &'a TileCache,
    key: TileKey,
    flight: Arc<Flight>,
    img: Option<Arc<Array>>,
}

impl Drop for Landing<'_> {
    fn drop(&mut self) {
        let mut evicted = Vec::new();
        let fits = self.img.as_ref().is_some_and(|img| img.as_slice().len() <= self.cache.budget_bytes());
        let slot = self.cache.shard(&self.key);
        {
            // The flight is always taken off the shard. One left there with
            // its outcome set would send every later miss on the key round
            // again for good.
            let mut s = locked(&slot.shard);
            s.flights.remove(&self.key);
            if let Some(img) = self.img.as_ref().filter(|_| fits) {
                self.cache.store(slot, &mut s, self.key, Arc::clone(img), &mut evicted);
            }
        }
        *locked(&self.flight.outcome) = match self.img.take() {
            Some(img) => Outcome::Done(img),
            None => Outcome::Failed,
        };
        self.flight.ready.notify_all();
        // Room is made once the waiters are woken, so they need not wait on
        // it, and not while a decode's panic unwinds through here.
        if !std::thread::panicking() {
            self.cache.shrink(&mut evicted);
        }
        self.cache.keep_spares(evicted);
    }
}

impl std::fmt::Debug for TileCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let stats = self.stats();
        f.debug_struct("TileCache")
            .field("shards", &self.shards.len())
            .field("entries", &stats.entries)
            .field("used_bytes", &stats.used_bytes)
            .field("budget_bytes", &self.budget_bytes())
            .finish()
    }
}

// ---------------------------------------------------------------------------
// Decorators
// ---------------------------------------------------------------------------

/// A [`LevelBackend`] serving codec-native tiles from a shared [`TileCache`].
///
/// A hit requires the request to be exactly one stored tile. Anything else
/// would have to split a region into tiles and re-stitch them, duplicating the
/// backend's own region reader, which knows its format's layout better.
/// Tile-aligned reads are also where the reuse is, because panning and tile
/// iteration ask for the same native tiles repeatedly.
///
/// A read still copies the pixels out of the shared `Arc`, into the array
/// [`LevelBackend::decode`] returns or the buffer [`LevelBackend::decode_into`]
/// fills. That memcpy beats a saved decode by orders of magnitude but is not
/// free, which is why a sequential sweep should use
/// [`CachedLevel::sequential`]. Threads that miss on the same tile at once
/// share one decode, as [`TileCache::get_or_insert_with`] describes.
pub struct CachedLevel {
    inner: Arc<dyn LevelBackend>,
    /// The image and level these tiles belong to.
    ///
    /// A shared cache holds every level of every image, so both indices are
    /// part of the key.
    image: u32,
    level: u32,
    cache: Arc<TileCache>,
    /// When set, reads bypass the cache entirely. See
    /// [`CachedLevel::sequential`].
    bypass: bool,
}

impl CachedLevel {
    pub fn new(
        inner: Arc<dyn LevelBackend>,
        image: u32,
        level: u32,
        cache: Arc<TileCache>,
    ) -> Self {
        CachedLevel { inner, image, level, cache, bypass: false }
    }

    /// A handle to the same level that neither reads nor writes the cache.
    ///
    /// A full sequential sweep touches every tile once, so caching them only
    /// pays the insert cost and evicts whatever the viewer wanted to keep.
    pub fn sequential(&self) -> CachedLevel {
        CachedLevel {
            inner: Arc::clone(&self.inner),
            image: self.image,
            level: self.level,
            cache: Arc::clone(&self.cache),
            bypass: true,
        }
    }

    pub fn cache(&self) -> &Arc<TileCache> {
        &self.cache
    }

    /// The cache key for a read, or `None` when the cache does not serve it.
    /// It does not when the handle bypasses it, when `rect` is not exactly a
    /// stored tile, or when the layout is not the one the level stores, since
    /// a transposed copy is a different buffer and keying on the layout too
    /// would store the same pixels twice.
    fn cache_key(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage) -> Option<TileKey> {
        if self.bypass || layout != self.inner.native_layout() {
            return None;
        }
        self.key_for(rect, sel)
    }

    /// The tile `key` names, from the cache or decoded into it.
    fn tile(&self, key: TileKey, rect: LevelRect, sel: Selection, layout: ChannelStorage) -> Result<Arc<Array>> {
        self.cache.get_or_insert_with(key, || self.inner.decode(rect, sel, layout))
    }

    /// The cache key for one native tile of this level, or `None` when `rect`
    /// is not exactly a stored tile.
    fn key_for(&self, rect: LevelRect, sel: Selection) -> Option<TileKey> {
        let info = self.inner.info();
        let (tw, th) = (info.tile_width, info.tile_height);
        if tw == 0 || th == 0 {
            return None;
        }
        if !rect.x0.is_multiple_of(tw) || !rect.y0.is_multiple_of(th) {
            return None;
        }
        let col = rect.x0 / tw;
        let row = rect.y0 / th;
        let want = tile_rect(info, col, row);
        if want != rect {
            return None;
        }
        Some(TileKey {
            image: self.image,
            level: self.level,
            t: sel.plane.t,
            z: sel.plane.z,
            c0: sel.c.0,
            c_len: sel.c.1.saturating_sub(sel.c.0),
            unit: row as u64 * info.tile_cols().max(1) as u64 + col as u64,
        })
    }
}

impl LevelBackend for CachedLevel {
    fn info(&self) -> &LevelInfo {
        self.inner.info()
    }

    fn decode(
        &self,
        rect: LevelRect,
        sel: Selection,
        layout: ChannelStorage,
    ) -> Result<crate::Array> {
        match self.cache_key(rect, sel, layout) {
            Some(key) => Ok((*self.tile(key, rect, sel, layout)?).clone()),
            None => self.inner.decode(rect, sel, layout),
        }
    }

    fn decode_into(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage, out: &mut [u8]) -> Result<()> {
        match self.cache_key(rect, sel, layout) {
            Some(key) => crate::backend::fill_from(out, self.tile(key, rect, sel, layout)?.as_slice()),
            None => self.inner.decode_into(rect, sel, layout, out),
        }
    }

    fn decode_tile(
        &self,
        col: u32,
        row: u32,
        sel: Selection,
        layout: ChannelStorage,
    ) -> Result<crate::Array> {
        if self.bypass || layout != self.inner.native_layout() {
            return self.inner.decode_tile(col, row, sel, layout);
        }
        let info = self.inner.info();
        if info.tile_width == 0 || info.tile_height == 0 {
            return self.inner.decode_tile(col, row, sel, layout);
        }
        let key = TileKey {
            image: self.image,
            level: self.level,
            t: sel.plane.t,
            z: sel.plane.z,
            c0: sel.c.0,
            c_len: sel.c.1.saturating_sub(sel.c.0),
            unit: row as u64 * info.tile_cols().max(1) as u64 + col as u64,
        };
        Ok((*self.cache.get_or_insert_with(key, || self.inner.decode_tile(col, row, sel, layout))?).clone())
    }

    fn native_layout(&self) -> ChannelStorage {
        self.inner.native_layout()
    }

    fn decodes_parts(&self) -> bool {
        self.inner.decodes_parts()
    }

    fn prefetch(&self, tiles: &[(u32, u32)], sel: Selection) {
        self.inner.prefetch(tiles, sel);
    }

    fn decode_reduced(&self, sel: Selection, shift: u32) -> Result<Option<crate::Array>> {
        self.inner.decode_reduced(sel, shift)
    }

    /// Empties the cache, which every level of the scan shares, and releases
    /// the level underneath.
    fn release(&self) {
        self.cache.clear();
        self.inner.release();
    }
}

/// Every level of `scan`, served through `cache`.
///
/// Rebuilds the scan with each level wrapped, which is cheap because the
/// wrapper only holds an `Arc` to the original backend.
pub fn cached(scan: &crate::Scan, cache: Arc<TileCache>) -> crate::Scan {
    let images = scan
        .images()
        .iter()
        .map(|img| {
            crate::ImageParts {
                desc: img.desc().clone(),
                levels: (0..img.level_count())
                    .map(|l| {
                        let inner = img.backend(l).expect("level in range");
                        Arc::new(CachedLevel::new(
                            inner,
                            img.index() as u32,
                            l as u32,
                            Arc::clone(&cache),
                        )) as Arc<dyn LevelBackend>
                    })
                    .collect(),
                channels: img.channel_info().to_vec(),
                icc_profile: img.icc().cloned(),
                default_plane: img.default_plane(),
            }
        })
        .collect();
    crate::Scan::from_parts(
        images,
        scan.metadata().clone(),
        scan.default_image().map(|i| i.index()).unwrap_or(0),
    )
    .with_notes(scan.notes().to_vec())
    .with_annotation_reader(scan.annotation_reader())
}

/// A value a backend builds on first use and keeps, until
/// [`Releasable::release`] drops it for the next use to build again.
///
/// It is what [`OnceValue`] is to a value built once for good, for the state
/// [`LevelBackend::release`] promises to drop. One build runs at a time, and a
/// caller that finds the value being built waits for it rather than building a
/// second. A build runs on the threads of everyone waiting
/// ([`crate::concurrency::shared_parallelism`]), so in a `par_tiles` walk it
/// gets the walk's whole budget, not one worker's share. A caller holding the
/// value when it is released keeps its own `Arc`.
pub struct Releasable<T> {
    value: Shared<Option<Arc<T>>>,
    building: Mutex<()>,
}

impl<T> Default for Releasable<T> {
    fn default() -> Self {
        Releasable { value: Shared::new(None), building: Mutex::new(()) }
    }
}

/// The lock on building a [`Releasable`]'s value. A thread that finds another
/// at it waits as [`blocked`](crate::concurrency::blocked).
///
/// It is not generic, so the crates that keep values of their own types
/// compile none of it.
#[cold]
#[inline(never)]
fn turn_to_build(building: &Mutex<()>) -> MutexGuard<'_, ()> {
    match building.try_lock() {
        Ok(one) => one,
        Err(TryLockError::Poisoned(p)) => p.into_inner(),
        Err(TryLockError::WouldBlock) => {
            crate::concurrency::blocked(|| building.lock().unwrap_or_else(PoisonError::into_inner))
        }
    }
}

impl<T> Releasable<T> {
    pub fn new() -> Self {
        Self::default()
    }

    /// The value, if it is built.
    pub fn get(&self) -> Option<Arc<T>> {
        self.value.read().clone()
    }

    /// The value, built by `build` when it is not.
    pub fn get_or_init(&self, build: impl FnOnce() -> T) -> Arc<T> {
        match self.get_or_try_init(|| Ok(build())) {
            Ok(v) => v,
            Err(_) => unreachable!("the build cannot fail"),
        }
    }

    /// The value, built by `build` when it is not.
    ///
    /// # Errors
    ///
    /// What `build` returns, in which case nothing is kept and the next call
    /// builds again.
    pub fn get_or_try_init(&self, build: impl FnOnce() -> Result<T>) -> Result<Arc<T>> {
        if let Some(v) = self.get() {
            return Ok(v);
        }
        let _one = turn_to_build(&self.building);
        if let Some(v) = self.get() {
            return Ok(v);
        }
        let v = Arc::new(crate::concurrency::pin(crate::concurrency::shared_parallelism(), build)?);
        *self.value.write() = Some(Arc::clone(&v));
        Ok(v)
    }

    /// Drop the value, so the next use builds it again.
    pub fn release(&self) {
        let dropped = self.value.write().take();
        drop(dropped);
    }
}

impl<T> std::fmt::Debug for Releasable<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Releasable").field("built", &self.get().is_some()).finish()
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixel::SampleType;

    fn img(bytes: usize) -> Arc<Array> {
        Arc::new(
            Array::from_raw(
                vec![7u8; bytes],
                [1, 1, 1, bytes as u32, 1],
                ChannelStorage::Interleaved,
                SampleType::U8,
            )
            .expect("shape matches the buffer"),
        )
    }

    fn key(unit: u64) -> TileKey {
        TileKey::new(0, 0, Plane::ZERO, (0, 1), unit)
    }

    #[test]
    fn an_evicted_tile_lends_its_buffer_to_the_next_decode() {
        let cache = TileCache::with_shards(3 * 4096, 1);
        let kept = |cache: &TileCache| cache.spares.lock().unwrap().as_ref().map_or(0, Vec::len);
        assert_eq!(cache.buffer(4096).len(), 4096, "nothing is evicted yet");
        let first = img(4096);
        let at = first.as_slice().as_ptr();
        cache.insert(key(0), first);
        for unit in 1..4 {
            cache.insert(key(unit), img(4096));
        }
        assert!(cache.get(&key(0)).is_none(), "the oldest tile is evicted");
        let buf = cache.buffer(4000);
        assert_eq!((buf.as_ptr(), buf.len()), (at, 4000), "the decode gets its buffer");
        let other = cache.buffer(4096);
        assert!(other.as_ptr() != at, "and nothing else does");

        // A tile a reader still holds keeps its buffer, and is not lent out.
        // Reading it makes it the newest, so three more tiles evict it.
        let held = cache.get(&key(1)).expect("still cached");
        for unit in 4..7 {
            cache.insert(key(unit), img(4096));
        }
        assert!(cache.get(&key(1)).is_none());
        assert_eq!(kept(&cache), SPARES, "the two evicted tiles no reader held");
        let lent = cache.buffer(4096);
        assert!(lent.as_ptr() != held.as_slice().as_ptr());
        // A buffer far larger than the tile wanted stays for a tile its size.
        assert_eq!(cache.buffer(100).len(), 100);
        assert_eq!(kept(&cache), 1);
        cache.clear();
        assert_eq!(kept(&cache), 0, "clearing drops the spares");

        // So does a new budget, which counts none of them.
        for unit in 7..12 {
            cache.insert(key(unit), img(4096));
        }
        assert_eq!(kept(&cache), SPARES);
        cache.set_budget_bytes(4096);
        assert_eq!((kept(&cache), cache.stats().used_bytes), (0, 4096));
    }

    /// A cache whose decodes never ask for a buffer frees what it evicts, so
    /// it holds its budget and no more.
    #[test]
    fn a_cache_nobody_takes_buffers_from_keeps_none() {
        let cache = TileCache::with_shards(3 * 4096, 1);
        for unit in 0..6 {
            cache.insert(key(unit), img(4096));
        }
        assert_eq!(cache.stats().entries, 3);
        assert!(cache.spares.lock().unwrap().is_none(), "nothing asked for a spare");
    }

    #[test]
    fn round_trips_and_counts_hits_and_misses() {
        let cache = TileCache::with_shards(1024, 1);
        assert!(cache.get(&key(1)).is_none());
        cache.insert(key(1), img(64));
        assert_eq!(cache.get(&key(1)).unwrap().as_slice().len(), 64);

        let stats = cache.stats();
        assert_eq!((stats.hits, stats.misses), (1, 1));
        assert_eq!(stats.entries, 1);
        assert_eq!(stats.used_bytes, 64);
    }

    #[test]
    fn evicts_least_recently_used_first() {
        // Three 64-byte tiles into a 150-byte shard - room for two - so the
        // third insert must evict exactly one, and it must not be the one just
        // touched.
        let cache = TileCache::with_shards(150, 1);
        cache.insert(key(1), img(64));
        cache.insert(key(2), img(64));
        assert!(cache.get(&key(1)).is_some(), "1 is now the most recent");
        cache.insert(key(3), img(64));

        assert!(cache.get(&key(2)).is_none(), "2 was least recently used");
        assert!(cache.get(&key(1)).is_some());
        assert!(cache.get(&key(3)).is_some());
        assert!(cache.stats().used_bytes <= 150);
    }

    #[test]
    fn reinserting_the_same_key_does_not_double_count_bytes() {
        let cache = TileCache::with_shards(1024, 1);
        cache.insert(key(1), img(64));
        cache.insert(key(1), img(96));
        let stats = cache.stats();
        assert_eq!(stats.entries, 1);
        assert_eq!(stats.used_bytes, 96);
    }

    #[test]
    fn a_tile_larger_than_the_budget_is_never_stored() {
        // The degenerate case that would otherwise thrash: every insert evicts
        // everything and still does not fit.
        let cache = TileCache::with_shards(64, 1);
        cache.insert(key(1), img(4096));
        assert!(cache.get(&key(1)).is_none());
        assert_eq!(cache.stats().used_bytes, 0);
    }

    #[test]
    fn a_zero_budget_disables_storage_without_erroring() {
        let cache = TileCache::new(0);
        cache.insert(key(1), img(16));
        assert!(cache.get(&key(1)).is_none());
        assert_eq!(cache.stats().entries, 0);
    }

    #[test]
    fn keys_differing_in_any_field_do_not_collide() {
        let cache = TileCache::with_shards(4096, 1);
        let a = TileKey::new(0, 0, Plane::ZERO, (0, 1), 5);
        let variants = [
            TileKey { image: 1, ..a },
            TileKey { level: 1, ..a },
            TileKey { t: 1, ..a },
            TileKey { z: 1, ..a },
            TileKey { c0: 1, ..a },
            TileKey { c_len: 2, ..a },
            TileKey { unit: 6, ..a },
        ];
        cache.insert(a, img(8));
        for (i, v) in variants.iter().enumerate() {
            assert!(cache.get(v).is_none(), "variant {i} aliased the base key");
        }
    }

    #[test]
    fn clear_drops_everything_but_keeps_the_cache_usable() {
        let cache = TileCache::with_shards(1024, 1);
        cache.insert(key(1), img(64));
        cache.clear();
        assert_eq!(cache.stats().used_bytes, 0);
        assert_eq!(cache.stats().entries, 0);
        cache.insert(key(2), img(64));
        assert!(cache.get(&key(2)).is_some());
    }

    #[test]
    fn get_or_insert_with_decodes_once_then_hits() {
        let cache = TileCache::with_shards(1024, 1);
        let mut calls = 0;
        for _ in 0..3 {
            cache
                .get_or_insert_with(key(1), || {
                    calls += 1;
                    Ok(Array::from_raw(
                        vec![1u8; 32],
                        [1, 1, 1, 32, 1],
                        ChannelStorage::Interleaved,
                        SampleType::U8,
                    )
                    .expect("shape matches the buffer"))
                })
                .unwrap();
        }
        assert_eq!(calls, 1, "cached tile was decoded more than once");
    }

    #[test]
    fn shards_stay_consistent_under_one_budget() {
        let cache = TileCache::with_shards(1024, 4);
        assert_eq!(cache.budget_bytes(), 1024);
        // Every key must land in some shard and be findable again - a broken
        // mask would send get and insert to different shards.
        for unit in 0..64 {
            cache.insert(key(unit), img(8));
        }
        let found = (0..64).filter(|&u| cache.get(&key(u)).is_some()).count();
        assert_eq!(found, 64, "a tile within the budget was lost; shard selection is inconsistent");
        assert_eq!(cache.stats().used_bytes, 512);
    }

    /// A shard's share of the budget can be smaller than one tile, as a 32 MiB
    /// budget over 16 shards is for a 3 MB frame. The tile is stored all the
    /// same, since the budget is the cache's.
    #[test]
    fn a_tile_larger_than_a_shards_share_is_stored() {
        let cache = TileCache::with_shards(1024, 4);
        cache.insert(key(0), img(600));
        assert!(cache.get(&key(0)).is_some(), "a 600-byte tile was dropped from a 1024-byte cache");
    }

    /// Eviction takes the least recently used tile whichever shard holds it, so
    /// a tile in use survives one that is not, though they sit in different
    /// shards.
    #[test]
    fn eviction_takes_the_least_recently_used_tile_of_any_shard() {
        let cache = TileCache::with_shards(1000, 4);
        for unit in 0..3 {
            cache.insert(key(unit), img(300));
        }
        assert!(cache.get(&key(0)).is_some());
        cache.insert(key(3), img(300));
        assert!(cache.get(&key(1)).is_none(), "the least recently used tile was kept");
        for unit in [0, 2, 3] {
            assert!(cache.get(&key(unit)).is_some(), "tile {unit} was evicted out of order");
        }
        assert_eq!(cache.stats().used_bytes, 900);
    }

    /// A tile of `bytes` bytes, after holding the caller for `ms` milliseconds
    /// so that other threads miss on its key meanwhile.
    fn slow_tile(ms: u64, bytes: usize) -> Result<Array> {
        std::thread::sleep(std::time::Duration::from_millis(ms));
        Ok(Array::from_raw(vec![7u8; bytes], [1, 1, 1, bytes as u32, 1], ChannelStorage::Interleaved, SampleType::U8)
            .expect("shape matches the buffer"))
    }

    #[test]
    fn concurrent_misses_on_one_tile_decode_it_once() {
        let cache = TileCache::with_shards(1024, 1);
        let calls = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    let got = cache
                        .get_or_insert_with(key(1), || {
                            calls.fetch_add(1, Ordering::Relaxed);
                            slow_tile(50, 32)
                        })
                        .unwrap();
                    assert_eq!(got.as_slice(), &[7u8; 32]);
                });
            }
        });
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        let stats = cache.stats();
        assert_eq!((stats.hits, stats.misses), (7, 1), "a waiter counts as a hit, the decode as the miss");
    }

    #[test]
    fn a_failed_decode_wakes_its_waiters_to_try_again() {
        let cache = TileCache::with_shards(1024, 1);
        let calls = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    let got = cache.get_or_insert_with(key(1), || match calls.fetch_add(1, Ordering::Relaxed) {
                        0 => {
                            std::thread::sleep(std::time::Duration::from_millis(50));
                            Err(crate::Error::InvalidFormat("the first decode fails".into()))
                        }
                        _ => slow_tile(20, 32),
                    });
                    // Only the thread that ran the failing decode sees its error.
                    if let Ok(img) = got {
                        assert_eq!(img.as_slice(), &[7u8; 32]);
                    }
                });
            }
        });
        assert_eq!(calls.load(Ordering::Relaxed), 2, "one failed decode, then one for every waiter");
        assert!(cache.get(&key(1)).is_some());
    }

    #[test]
    fn a_panicking_decode_still_releases_its_waiters() {
        let cache = TileCache::with_shards(1024, 1);
        let calls = AtomicUsize::new(0);
        std::thread::scope(|s| {
            let leader = s.spawn(|| {
                cache.get_or_insert_with(key(1), || -> Result<Array> {
                    calls.fetch_add(1, Ordering::Relaxed);
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    panic!("decode panicked");
                })
            });
            std::thread::sleep(std::time::Duration::from_millis(10));
            let waiter = s.spawn(|| {
                cache.get_or_insert_with(key(1), || {
                    calls.fetch_add(1, Ordering::Relaxed);
                    slow_tile(0, 32)
                })
            });
            assert!(leader.join().is_err());
            assert_eq!(waiter.join().unwrap().unwrap().as_slice(), &[7u8; 32]);
        });
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    /// A panic in a thread that holds part of the cache spoils nothing the
    /// cache keeps, so the other threads go on using it.
    #[test]
    fn a_cache_outlives_a_panic_that_held_part_of_it() {
        let cache = TileCache::with_shards(1 << 20, 1);
        cache.insert(key(1), img(64));
        let broken = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _held = cache.shards[0].shard.lock().unwrap();
            panic!("with a shard held");
        }));
        assert!(broken.is_err());
        assert!(cache.get(&key(1)).is_some());
        cache.insert(key(2), img(64));
        assert_eq!(cache.get_or_insert_with(key(3), || slow_tile(0, 32)).unwrap().as_slice().len(), 32);
        assert_eq!(cache.stats().entries, 3);
        cache.set_budget_bytes(64);
        assert_eq!(cache.stats().entries, 1);
        cache.clear();
        assert_eq!(cache.stats().entries, 0);
    }

    #[test]
    fn the_cache_lets_go_of_what_it_evicts_or_clears() {
        let cache = TileCache::with_shards(100, 1);
        let first = img(64);
        cache.insert(key(1), Arc::clone(&first));
        cache.insert(key(2), img(64));
        assert_eq!(Arc::strong_count(&first), 1, "the cache still holds the evicted tile");
        cache.set_budget_bytes(0);
        cache.clear();
        assert_eq!(cache.stats().entries, 0);
    }

    /// A one-channel level of 4x4 tiles counting its decodes, every pixel
    /// its row.
    struct Counting(LevelInfo, AtomicUsize);

    impl LevelBackend for Counting {
        fn info(&self) -> &LevelInfo {
            &self.0
        }

        fn decode(&self, rect: LevelRect, _: Selection, layout: ChannelStorage) -> Result<Array> {
            self.1.fetch_add(1, Ordering::Relaxed);
            std::thread::sleep(std::time::Duration::from_millis(20));
            let px = (rect.y0..rect.y1).flat_map(|y| std::iter::repeat_n(y as u8, rect.width() as usize)).collect();
            Array::from_raw(px, [1, 1, rect.height(), rect.width(), 1], layout, SampleType::U8)
        }
    }

    #[test]
    fn a_cached_level_serves_decode_and_decode_into_alike_with_one_decode() {
        let info = LevelInfo {
            width: 8,
            height: 8,
            tile_width: 4,
            tile_height: 4,
            downsample: 1.0,
            sample_type: SampleType::U8,
            channel_storage: ChannelStorage::Interleaved,
            photometric: crate::Photometric::from_samples(1),
            axes: crate::Axes { c: crate::AxisExtent::full(1), ..crate::Axes::default() },
        };
        let inner = Arc::new(Counting(info, AtomicUsize::new(0)));
        let level = CachedLevel::new(Arc::clone(&inner) as Arc<dyn LevelBackend>, 0, 0, Arc::new(TileCache::with_shards(1 << 16, 1)));
        let (tile, sel) = (LevelRect::new(4, 4, 8, 8), Selection::all(1));
        let want = level.decode(tile, sel, ChannelStorage::Interleaved).unwrap();
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let mut out = vec![0u8; 16];
                    level.decode_into(tile, sel, ChannelStorage::Interleaved, &mut out).unwrap();
                    assert_eq!(out, want.as_slice());
                });
            }
        });
        assert_eq!(inner.1.load(Ordering::Relaxed), 1);
        // Concurrent misses on a tile not yet cached share one decode too.
        let other = LevelRect::new(0, 4, 4, 8);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let mut out = vec![0u8; 16];
                    level.decode_into(other, sel, ChannelStorage::Interleaved, &mut out).unwrap();
                    assert_eq!(&out[..4], &[4, 4, 4, 4]);
                });
            }
        });
        assert_eq!(inner.1.load(Ordering::Relaxed), 2);
        // A rectangle that is not a stored tile passes through.
        let mut out = vec![0u8; 4];
        level.decode_into(LevelRect::new(1, 1, 3, 3), sel, ChannelStorage::Interleaved, &mut out).unwrap();
        assert_eq!(out, [1, 1, 2, 2]);
        assert_eq!(inner.1.load(Ordering::Relaxed), 3);
    }

    /// Concurrent traffic must not deadlock, lose the invariant that
    /// `used_bytes <= budget`, or hand back a torn entry.
    #[test]
    fn is_safe_under_concurrent_access() {
        let cache = Arc::new(TileCache::new(64 * 1024));
        std::thread::scope(|s| {
            for t in 0..8u64 {
                let cache = Arc::clone(&cache);
                s.spawn(move || {
                    for i in 0..500u64 {
                        let k = key(t * 500 + i % 100);
                        if let Some(got) = cache.get(&k) {
                            assert!(got.as_slice().iter().all(|&b| b == 7));
                        }
                        cache.insert(k, img(128));
                    }
                });
            }
        });
        let stats = cache.stats();
        assert!(stats.used_bytes <= stats.budget_bytes, "budget overrun: {stats:?}");
        assert_eq!(stats.used_bytes, cache.used_bytes.0.load(Ordering::Relaxed), "the cache's count drifted from its shards'");
    }
}
