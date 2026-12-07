// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A chunk cache for an [`Array`](crate::Array), which keeps the least
//! recently used chunks within a byte budget, as stored or decoded.

use std::borrow::Borrow;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, PoisonError};

/// The part of a chunk a [`ChunkCache`] keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheMode {
    /// The stored bytes, decoded again on each hit. A budget holds the most
    /// chunks this way, and a hit saves the round trip to a remote store.
    Encoded,
    /// The decoded elements, so a hit skips the codecs.
    Decoded,
}

/// A chunk's place, its key and, for an inner chunk, its bytes in the shard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ChunkId {
    pub(crate) key: String,
    pub(crate) range: Option<(u64, u64)>,
}

/// Borrowed lookup view for [`ChunkId`] avoiding `String` allocation on cache
/// probes.
trait ChunkKeyRef {
    fn key(&self) -> &str;
    fn range(&self) -> Option<(u64, u64)>;
}

impl ChunkKeyRef for ChunkId {
    fn key(&self) -> &str {
        &self.key
    }
    fn range(&self) -> Option<(u64, u64)> {
        self.range
    }
}

struct BorrowedKey<'a>(&'a str, Option<(u64, u64)>);

impl ChunkKeyRef for BorrowedKey<'_> {
    fn key(&self) -> &str {
        self.0
    }
    fn range(&self) -> Option<(u64, u64)> {
        self.1
    }
}

impl PartialEq for dyn ChunkKeyRef + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.range() == other.range() && self.key() == other.key()
    }
}

impl Eq for dyn ChunkKeyRef + '_ {}

impl Hash for dyn ChunkKeyRef + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.key().hash(state);
        self.range().hash(state);
    }
}

impl Hash for ChunkId {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self as &dyn ChunkKeyRef).hash(state);
    }
}

impl<'a> Borrow<dyn ChunkKeyRef + 'a> for ChunkId {
    fn borrow(&self) -> &(dyn ChunkKeyRef + 'a) {
        self
    }
}

const NIL: u32 = u32::MAX;

struct Slot {
    id: ChunkId,
    val: Option<Arc<Vec<u8>>>,
    bytes: u64,
    prev: u32,
    next: u32,
}

struct Lru {
    map: HashMap<ChunkId, u32>,
    slots: Vec<Slot>,
    free: Vec<u32>,
    head: u32,
    tail: u32,
    bytes: u64,
}

impl Default for Lru {
    fn default() -> Self {
        Lru {
            map: HashMap::new(),
            slots: Vec::new(),
            free: Vec::new(),
            head: NIL,
            tail: NIL,
            bytes: 0,
        }
    }
}

impl Lru {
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
        let old = self.head;
        {
            let s = &mut self.slots[idx as usize];
            s.prev = NIL;
            s.next = old;
        }
        if old != NIL {
            self.slots[old as usize].prev = idx;
        } else {
            self.tail = idx;
        }
        self.head = idx;
    }

    fn remove_slot(&mut self, idx: u32) -> Option<Arc<Vec<u8>>> {
        self.unlink(idx);
        let s = &mut self.slots[idx as usize];
        self.bytes -= s.bytes;
        s.bytes = 0;
        self.free.push(idx);
        s.val.take()
    }
}

/// The least recently used chunks of one array within a byte budget.
pub struct ChunkCache {
    mode: CacheMode,
    budget: u64,
    lru: Mutex<Lru>,
}

impl std::fmt::Debug for ChunkCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChunkCache").field("mode", &self.mode).field("budget", &self.budget).finish_non_exhaustive()
    }
}

impl ChunkCache {
    /// An empty cache of chunks kept as `mode` says, up to `budget` bytes.
    pub fn new(mode: CacheMode, budget: u64) -> Self {
        ChunkCache { mode, budget, lru: Mutex::new(Lru::default()) }
    }

    /// The part of a chunk the cache keeps.
    pub fn mode(&self) -> CacheMode {
        self.mode
    }

    /// The byte budget.
    pub fn budget(&self) -> u64 {
        self.budget
    }

    /// The bytes the cache holds now.
    pub fn bytes(&self) -> u64 {
        self.lru.lock().unwrap_or_else(PoisonError::into_inner).bytes
    }

    /// Drop every chunk.
    pub fn clear(&self) {
        let old = std::mem::take(&mut *self.lru.lock().unwrap_or_else(PoisonError::into_inner));
        drop(old);
    }

    pub(crate) fn get(&self, key: &str, range: Option<(u64, u64)>) -> Option<Arc<Vec<u8>>> {
        let mut l = self.lru.lock().unwrap_or_else(PoisonError::into_inner);
        let probe = BorrowedKey(key, range);
        let idx = *l.map.get(&probe as &dyn ChunkKeyRef)?;
        l.unlink(idx);
        l.push_front(idx);
        l.slots[idx as usize].val.clone()
    }

    pub(crate) fn insert(&self, key: &str, range: Option<(u64, u64)>, v: Arc<Vec<u8>>) {
        let n = v.len() as u64;
        if n > self.budget {
            return;
        }
        let mut evicted: Vec<Arc<Vec<u8>>> = Vec::new();
        {
            let mut l = self.lru.lock().unwrap_or_else(PoisonError::into_inner);
            let probe = BorrowedKey(key, range);
            if let Some(&idx) = l.map.get(&probe as &dyn ChunkKeyRef) {
                l.unlink(idx);
                let old_bytes = {
                    let s = &mut l.slots[idx as usize];
                    let prev_bytes = s.bytes;
                    if let Some(old) = s.val.replace(v) {
                        evicted.push(old);
                    }
                    s.bytes = n;
                    prev_bytes
                };
                l.bytes = l.bytes - old_bytes + n;
                l.push_front(idx);
            } else {
                let id = ChunkId { key: key.to_string(), range };
                let idx = match l.free.pop() {
                    Some(idx) => {
                        let s = &mut l.slots[idx as usize];
                        s.id = id.clone();
                        s.val = Some(v);
                        s.bytes = n;
                        idx
                    }
                    None => {
                        l.slots.push(Slot { id: id.clone(), val: Some(v), bytes: n, prev: NIL, next: NIL });
                        (l.slots.len() - 1) as u32
                    }
                };
                l.push_front(idx);
                l.map.insert(id, idx);
                l.bytes += n;
            }
            while l.bytes > self.budget {
                let victim = l.tail;
                if victim == NIL {
                    break;
                }
                let victim_key = l.slots[victim as usize].id.clone();
                l.map.remove(&victim_key);
                if let Some(old) = l.remove_slot(victim) {
                    evicted.push(old);
                }
            }
        }
        drop(evicted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_least_recently_used_chunk_goes_first() {
        let c = ChunkCache::new(CacheMode::Decoded, 10);
        c.insert("a", None, Arc::new(vec![0; 4]));
        c.insert("b", None, Arc::new(vec![0; 4]));
        assert!(c.get("a", None).is_some());
        c.insert("c", None, Arc::new(vec![0; 4]));
        assert!(c.get("b", None).is_none(), "b was the least recently used");
        assert!(c.get("a", None).is_some() && c.get("c", None).is_some());
        assert_eq!(c.bytes(), 8);
        c.insert("big", None, Arc::new(vec![0; 11]));
        assert!(c.get("big", None).is_none());
        c.insert("a", None, Arc::new(vec![0; 2]));
        assert_eq!(c.bytes(), 6);
        c.clear();
        assert_eq!(c.bytes(), 0);
        assert!(c.get("a", None).is_none());
    }
}
