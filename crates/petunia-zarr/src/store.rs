// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Where an array's values live. A [`Store`] maps keys such as `0/c/1/2` to
//! byte values, and [`DirStore`] is one directory of files.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};

use petunia_core::{Error, FileSource, Result, Source};

/// Values by key. A key is a `/`-separated path relative to the store's root.
pub trait Store: Send + Sync {
    /// The whole value of `key`, or `None` when the store has no such value.
    ///
    /// # Errors
    ///
    /// A value that exists and cannot be read.
    fn get(&self, key: &str) -> Result<Option<Vec<u8>>>;

    /// The length of `key`'s value, or `None` when there is none.
    ///
    /// # Errors
    ///
    /// As [`Store::get`].
    fn size(&self, key: &str) -> Result<Option<u64>> {
        Ok(self.get(key)?.map(|v| v.len() as u64))
    }

    /// Lend `f` the bytes of `key`'s value, all of them or the `(start, len)`
    /// range, returning `false` without calling it when there is no value. A
    /// store that can read in place lends the bytes without copying them into
    /// a buffer of the caller's.
    ///
    /// # Errors
    ///
    /// A range past the value's end, the errors of the read, and whatever `f`
    /// returns.
    fn read(&self, key: &str, range: Option<(u64, u64)>, f: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<bool> {
        let Some(v) = self.get(key)? else {
            return Ok(false);
        };
        f(slice(&v, range, key)?)?;
        Ok(true)
    }

    /// Every key the store holds, in order.
    ///
    /// # Errors
    ///
    /// A store that cannot list its keys, and the errors of the listing.
    fn list(&self) -> Result<Vec<String>> {
        Err(Error::UnsupportedFormat("listing the keys of this zarr store".into()))
    }
}

/// A store that takes values as well as giving them.
pub trait WritableStore: Store {
    /// Store `value` under `key`, replacing any value there.
    ///
    /// # Errors
    ///
    /// A key that leaves the store, and the errors of the write.
    fn set(&self, key: &str, value: &[u8]) -> Result<()>;

    /// Remove any value under `key`. A store that only ever starts empty may
    /// keep the default, which does nothing.
    ///
    /// # Errors
    ///
    /// A key that leaves the store, and the errors of the removal.
    fn erase(&self, key: &str) -> Result<()> {
        let _ = key;
        Ok(())
    }
}

/// A store held in memory, its values kept in key order.
#[derive(Debug, Default)]
pub struct MemStore {
    values: std::sync::Mutex<std::collections::BTreeMap<String, Vec<u8>>>,
}

impl MemStore {
    /// An empty store.
    pub fn new() -> Self {
        MemStore::default()
    }

    /// Every key, in order.
    pub fn keys(&self) -> Vec<String> {
        self.values.lock().unwrap_or_else(std::sync::PoisonError::into_inner).keys().cloned().collect()
    }

    /// Call `f` with every key and value, in key order.
    ///
    /// # Errors
    ///
    /// Whatever `f` returns.
    pub fn for_each(&self, mut f: impl FnMut(&str, &[u8]) -> Result<()>) -> Result<()> {
        let values = self.values.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for (k, v) in values.iter() {
            f(k, v)?;
        }
        Ok(())
    }
}

impl Store for MemStore {
    fn get(&self, key: &str) -> Result<Option<Vec<u8>>> {
        Ok(self.values.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(key).cloned())
    }

    fn size(&self, key: &str) -> Result<Option<u64>> {
        Ok(self.values.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(key).map(|v| v.len() as u64))
    }

    fn read(&self, key: &str, range: Option<(u64, u64)>, f: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<bool> {
        let values = self.values.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(v) = values.get(key) else {
            return Ok(false);
        };
        f(slice(v, range, key)?)?;
        Ok(true)
    }

    fn list(&self) -> Result<Vec<String>> {
        Ok(self.keys())
    }
}

impl WritableStore for MemStore {
    fn set(&self, key: &str, value: &[u8]) -> Result<()> {
        if !key_is_safe(key) {
            return Err(Error::InvalidFormat(format!("zarr key {key:?} leaves the store")));
        }
        self.values.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(key.to_string(), value.to_vec());
        Ok(())
    }

    fn erase(&self, key: &str) -> Result<()> {
        self.values.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(key);
        Ok(())
    }
}

/// The `range` of a whole value `v`.
///
/// # Errors
///
/// A range past the value's end.
pub fn slice<'a>(v: &'a [u8], range: Option<(u64, u64)>, key: &str) -> Result<&'a [u8]> {
    let Some((start, len)) = range else {
        return Ok(v);
    };
    let past = || Error::InvalidFormat(format!("zarr value {key}: bytes {start}..+{len} run past its {} bytes", v.len()));
    let s = usize::try_from(start).map_err(|_| past())?;
    let n = usize::try_from(len).map_err(|_| past())?;
    v.get(s..s.checked_add(n).ok_or_else(past)?).ok_or_else(past)
}

/// Whether `key` names a value under the store's root, with no empty, `.` or
/// `..` segment and no leading `/`.
pub fn key_is_safe(key: &str) -> bool {
    !key.starts_with('/') && !key.contains('\\') && key.split('/').all(|s| !s.is_empty() && s != "." && s != "..")
}

/// Bounded cache of open shard `FileSource` handles so range reads into the
/// same shard file do not repeat `open`/`fstat`/`close` on every inner chunk.
#[derive(Default)]
struct OpenFiles {
    map: HashMap<String, Arc<FileSource>>,
    order: VecDeque<String>,
}

const OPEN_FILES_CAP: usize = 64;

/// A store over one directory, each key a file below it.
#[derive(Clone)]
pub struct DirStore {
    root: PathBuf,
    /// Not in an `RwLock` because a thread that waits in one on macOS does so
    /// with a semaphore of its own, and a child forked by it ends at its next
    /// wait.
    open_files: Arc<Mutex<OpenFiles>>,
}

impl std::fmt::Debug for DirStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirStore").field("root", &self.root).finish_non_exhaustive()
    }
}

impl DirStore {
    /// The store whose keys are files below `root`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        DirStore { root: root.into(), open_files: Arc::default() }
    }

    /// The directory the keys are under.
    pub fn root(&self) -> &Path {
        &self.root
    }

    fn path(&self, key: &str) -> Result<PathBuf> {
        if !key_is_safe(key) {
            return Err(Error::InvalidFormat(format!("zarr key {key:?} leaves the store")));
        }
        Ok(self.root.join(key))
    }

    /// The open files. The lock is held for a lookup, so a thread that finds
    /// it taken tries again a few times before it sleeps.
    fn open_files(&self) -> MutexGuard<'_, OpenFiles> {
        for _ in 0..100 {
            match self.open_files.try_lock() {
                Ok(files) => return files,
                Err(TryLockError::Poisoned(files)) => return files.into_inner(),
                Err(TryLockError::WouldBlock) => std::hint::spin_loop(),
            }
        }
        self.open_files.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn open_cached(&self, key: &str) -> Result<Option<Arc<FileSource>>> {
        if let Some(f) = self.open_files().map.get(key) {
            return Ok(Some(Arc::clone(f)));
        }
        let file = match FileSource::open(&self.path(key)?) {
            Ok(file) => Arc::new(file),
            Err(e) if missing(&e) => return Ok(None),
            Err(e) => return Err(e),
        };
        let mut cache = self.open_files();
        if !cache.map.contains_key(key) {
            while cache.map.len() >= OPEN_FILES_CAP {
                let Some(old) = cache.order.pop_front() else { break };
                cache.map.remove(&old);
            }
            let owned = key.to_string();
            cache.order.push_back(owned.clone());
            cache.map.insert(owned, Arc::clone(&file));
        }
        Ok(Some(file))
    }

    fn evict_cached(&self, key: &str) {
        let mut cache = self.open_files();
        cache.map.remove(key);
    }
}

fn missing(e: &Error) -> bool {
    matches!(e, Error::Io(e) if matches!(e.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory))
}

impl Store for DirStore {
    fn get(&self, key: &str) -> Result<Option<Vec<u8>>> {
        match std::fs::read(self.path(key)?) {
            Ok(v) => Ok(Some(v)),
            Err(e) if matches!(e.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory) => Ok(None),
            Err(e) => Err(Error::Io(e)),
        }
    }

    fn size(&self, key: &str) -> Result<Option<u64>> {
        match std::fs::metadata(self.path(key)?) {
            Ok(m) if m.is_file() => Ok(Some(m.len())),
            Ok(_) => Ok(None),
            Err(e) if matches!(e.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory) => Ok(None),
            Err(e) => Err(Error::Io(e)),
        }
    }

    fn read(&self, key: &str, range: Option<(u64, u64)>, f: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<bool> {
        let file = if range.is_some() {
            let Some(file) = self.open_cached(key)? else {
                return Ok(false);
            };
            file
        } else {
            match FileSource::open(&self.path(key)?) {
                Ok(file) => Arc::new(file),
                Err(e) if missing(&e) => return Ok(false),
                Err(e) => return Err(e),
            }
        };
        let total = file.len();
        let (start, len) = range.unwrap_or((0, total));
        if start.checked_add(len).is_none_or(|end| end > total) {
            return Err(Error::InvalidFormat(format!("zarr value {key}: bytes {start}..+{len} run past its {total} bytes")));
        }
        let n = usize::try_from(len).map_err(|_| Error::InvalidFormat(format!("zarr value {key}: {len} bytes")))?;
        crate::array::pool::with(n, |buf| {
            file.read_at(start, buf)?;
            f(buf)
        })?;
        Ok(true)
    }

    fn list(&self) -> Result<Vec<String>> {
        let mut keys = Vec::new();
        let mut dirs = vec![(self.root.clone(), String::new())];
        while let Some((dir, prefix)) = dirs.pop() {
            for entry in std::fs::read_dir(&dir)? {
                let entry = entry?;
                let Ok(name) = entry.file_name().into_string() else {
                    continue;
                };
                let key = format!("{prefix}{name}");
                let kind = entry.file_type()?;
                if kind.is_dir() {
                    dirs.push((entry.path(), format!("{key}/")));
                } else if kind.is_file() {
                    keys.push(key);
                }
            }
        }
        keys.sort();
        Ok(keys)
    }
}

impl WritableStore for DirStore {
    fn set(&self, key: &str, value: &[u8]) -> Result<()> {
        let path = self.path(key)?;
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, value)?;
        self.evict_cached(key);
        Ok(())
    }

    fn erase(&self, key: &str) -> Result<()> {
        self.evict_cached(key);
        match std::fs::remove_file(self.path(key)?) {
            Err(e) if !matches!(e.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory) => Err(Error::Io(e)),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsafe_keys_are_refused() {
        assert!(key_is_safe("0/c/1/2"));
        assert!(key_is_safe(".zarray"));
        for k in ["../x", "a/../b", "/abs", "a//b", "", "a/./b", "a\\b"] {
            assert!(!key_is_safe(k), "{k}");
        }
    }

    #[test]
    fn a_directory_lends_ranges_and_misses_quietly() {
        let dir = std::env::temp_dir().join(format!("petunia-zarr-store-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("a")).unwrap();
        std::fs::write(dir.join("a/v"), b"0123456789").unwrap();
        let s = DirStore::new(&dir);
        assert_eq!(s.get("a/v").unwrap().unwrap(), b"0123456789");
        assert_eq!(s.size("a/v").unwrap(), Some(10));
        assert_eq!(s.get("a/none").unwrap(), None);
        assert_eq!(s.get("a/v/deeper").unwrap(), None);
        let mut got = Vec::new();
        assert!(s.read("a/v", Some((2, 3)), &mut |b| {
            got.extend_from_slice(b);
            Ok(())
        })
        .unwrap());
        assert_eq!(got, b"234");
        assert!(!s.read("b", None, &mut |_| Ok(())).unwrap());
        assert!(s.read("a/v", Some((8, 3)), &mut |_| Ok(())).is_err());
        assert!(s.get("../x").is_err());
        s.set("top", b"x").unwrap();
        assert_eq!(s.list().unwrap(), ["a/v", "top"]);
        std::fs::remove_file(dir.join("top")).unwrap();
        std::fs::remove_file(dir.join("a/v")).unwrap();
    }
}
