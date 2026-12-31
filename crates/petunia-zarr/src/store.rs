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
/// `..` segment and no leading `/`. On Windows a key with a `:` is refused as
/// well, since one that starts with a drive, as `C:/x` does, would be read in
/// place of the root, and no file name there holds a colon.
pub fn key_is_safe(key: &str) -> bool {
    key_is_safe_on(key, cfg!(windows))
}

/// [`key_is_safe`] for a system whose paths may start with a drive, or for
/// one whose paths may not.
fn key_is_safe_on(key: &str, drives: bool) -> bool {
    !key.starts_with('/')
        && !key.contains('\\')
        && !(drives && key.contains(':'))
        && key.split('/').all(|s| !s.is_empty() && s != "." && s != "..")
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
///
/// A key cannot leave the directory by how it is spelled (see
/// [`key_is_safe`]). A link below the directory is followed to wherever it
/// leads, in reads and in the list of keys alike, since stores, groups and
/// chunks are often links to where they are kept. So the directory is
/// trusted: whoever can put a link there decides what is read through it.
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
    matches!(e, Error::Io(e) if absent(e))
}

/// Whether `e` says that there is no such file.
fn absent(e: &std::io::Error) -> bool {
    matches!(e.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory)
}

/// The error `why` of a call on `path`, which its message names. The kind is
/// kept.
fn at(path: &Path, why: std::io::Error) -> Error {
    Error::Io(std::io::Error::new(why.kind(), format!("{}: {why}", path.display())))
}

impl Store for DirStore {
    fn get(&self, key: &str) -> Result<Option<Vec<u8>>> {
        let path = self.path(key)?;
        match std::fs::read(&path) {
            Ok(v) => Ok(Some(v)),
            Err(e) if absent(&e) => Ok(None),
            Err(e) => Err(at(&path, e)),
        }
    }

    fn size(&self, key: &str) -> Result<Option<u64>> {
        let path = self.path(key)?;
        match std::fs::metadata(&path) {
            Ok(m) if m.is_file() => Ok(Some(m.len())),
            Ok(_) => Ok(None),
            Err(e) if absent(&e) => Ok(None),
            Err(e) => Err(at(&path, e)),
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
            file.read_at(start, buf).map_err(|e| match e {
                Error::Io(why) => at(&self.root.join(key), why),
                other => other,
            })?;
            f(buf)
        })?;
        Ok(true)
    }

    fn list(&self) -> Result<Vec<String>> {
        let mut keys = Vec::new();
        let real = std::fs::canonicalize(&self.root).map_err(|e| at(&self.root, e))?;
        list_dir(&self.root, "", &mut vec![real], &mut keys)?;
        keys.sort();
        Ok(keys)
    }
}

/// Add a key to `keys` for every file under `dir`, each key after `prefix`.
///
/// A link is listed as what it leads to, since a read follows it: a store
/// whose groups or values are links has the keys a read finds. `within` holds
/// the directories that `dir` lies in, itself last, with their links resolved.
/// A link back to one of them is left out, as the keys under it would never
/// end, and so is a link that leads nowhere, where a read finds no value.
fn list_dir(dir: &Path, prefix: &str, within: &mut Vec<PathBuf>, keys: &mut Vec<String>) -> Result<()> {
    for entry in std::fs::read_dir(dir).map_err(|e| at(dir, e))? {
        let entry = entry.map_err(|e| at(dir, e))?;
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        let path = entry.path();
        let mut kind = entry.file_type().map_err(|e| at(&path, e))?;
        // Only a link costs a second look, as any other entry says what it is.
        let linked = kind.is_symlink();
        if linked {
            let Ok(to) = std::fs::metadata(&path) else { continue };
            kind = to.file_type();
        }
        let key = format!("{prefix}{name}");
        if kind.is_file() {
            keys.push(key);
        } else if kind.is_dir() {
            let real = if linked {
                let Ok(real) = std::fs::canonicalize(&path) else { continue };
                real
            } else {
                within.last().map(|parent| parent.join(&name)).unwrap_or_default()
            };
            if within.contains(&real) {
                continue;
            }
            within.push(real);
            list_dir(&path, &format!("{key}/"), within, keys)?;
            within.pop();
        }
    }
    Ok(())
}

impl WritableStore for DirStore {
    fn set(&self, key: &str, value: &[u8]) -> Result<()> {
        let path = self.path(key)?;
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| at(dir, e))?;
        }
        std::fs::write(&path, value).map_err(|e| at(&path, e))?;
        self.evict_cached(key);
        Ok(())
    }

    fn erase(&self, key: &str) -> Result<()> {
        self.evict_cached(key);
        let path = self.path(key)?;
        match std::fs::remove_file(&path) {
            Err(e) if !absent(&e) => Err(at(&path, e)),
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

    /// Where a path may start with a drive, a key that names one would be
    /// read in place of the store's root, so a colon is refused there. Other
    /// systems keep such names, which are ordinary file names to them.
    #[test]
    fn a_key_with_a_drive_is_refused_where_paths_have_drives() {
        for k in ["C:/Windows/win.ini", "c:x", "a/D:/b", "0/zarr.json:other"] {
            assert!(!key_is_safe_on(k, true), "{k}");
            assert!(key_is_safe_on(k, false), "{k}");
        }
        assert!(key_is_safe_on("0/c/1/2", true));
        assert_eq!(key_is_safe("a:b/c"), !cfg!(windows));
    }

    /// A store, a group of it and a value may each be a link to where it is
    /// kept, and are read through the link.
    #[cfg(unix)]
    #[test]
    fn links_in_a_directory_are_followed() {
        use std::os::unix::fs::symlink;

        let dir = std::env::temp_dir().join(format!("petunia-zarr-store-links-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("kept/group")).unwrap();
        std::fs::create_dir_all(dir.join("store")).unwrap();
        std::fs::write(dir.join("kept/group/v"), b"0123456789").unwrap();
        std::fs::write(dir.join("kept/value"), b"abc").unwrap();
        symlink(dir.join("kept/group"), dir.join("store/group")).unwrap();
        symlink("../kept/value", dir.join("store/value")).unwrap();
        symlink(dir.join("store"), dir.join("alias")).unwrap();

        let s = DirStore::new(dir.join("alias"));
        let whole = (s.get("group/v"), s.get("value"), s.size("group/v"), s.size("value"));
        let mut part = Vec::new();
        let read = s.read("group/v", Some((3, 4)), &mut |b| {
            part.extend_from_slice(b);
            Ok(())
        });
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(whole.0.unwrap().unwrap(), b"0123456789");
        assert_eq!(whole.1.unwrap().unwrap(), b"abc");
        assert_eq!((whole.2.unwrap(), whole.3.unwrap()), (Some(10), Some(3)));
        assert!(read.unwrap());
        assert_eq!(part, b"3456");
    }

    /// The keys of a store are those a read finds: a group or a value behind
    /// a link is listed, so that a copy of the store holds it. A link back to
    /// a directory it lies in, and one that leads nowhere, add no keys.
    #[cfg(unix)]
    #[test]
    fn links_in_a_directory_are_listed() {
        use std::os::unix::fs::symlink;

        let dir = std::env::temp_dir().join(format!("petunia-zarr-store-list-links-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("kept/group/c")).unwrap();
        std::fs::create_dir_all(dir.join("store/own")).unwrap();
        std::fs::write(dir.join("kept/group/c/0"), b"0123456789").unwrap();
        std::fs::write(dir.join("kept/value"), b"abc").unwrap();
        std::fs::write(dir.join("store/own/v"), b"x").unwrap();
        symlink(dir.join("kept/group"), dir.join("store/group")).unwrap();
        symlink("../kept/value", dir.join("store/value")).unwrap();
        symlink("..", dir.join("store/own/back")).unwrap();
        symlink(dir.join("store"), dir.join("store/own/top")).unwrap();
        symlink(dir.join("gone"), dir.join("store/gone")).unwrap();
        symlink(dir.join("store"), dir.join("alias")).unwrap();

        let listed = (DirStore::new(dir.join("store")).list(), DirStore::new(dir.join("alias")).list());
        std::fs::remove_dir_all(&dir).unwrap();
        let keys = ["group/c/0", "own/v", "value"].map(String::from).to_vec();
        assert_eq!(listed.0.unwrap(), keys);
        assert_eq!(listed.1.unwrap(), keys);
    }

    /// An error of the file system names the file or the directory it is of.
    #[cfg(unix)]
    #[test]
    fn an_error_of_the_directory_names_the_path() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!("petunia-zarr-store-errors-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("shut")).unwrap();
        std::fs::write(dir.join("shut/v"), b"x").unwrap();
        std::fs::write(dir.join("locked"), b"x").unwrap();
        let s = DirStore::new(&dir);
        let shut = |mode| {
            std::fs::set_permissions(dir.join("shut"), std::fs::Permissions::from_mode(mode)).unwrap();
            std::fs::set_permissions(dir.join("locked"), std::fs::Permissions::from_mode(mode & 0o600)).unwrap();
        };
        shut(0o000);
        // A process that may read anything, as root's may, has no such error.
        let errors = std::fs::read(dir.join("locked")).is_err().then(|| {
            let said = |e: Error| e.to_string();
            [
                ("locked", said(s.get("locked").unwrap_err())),
                ("shut", said(s.get("shut/v").unwrap_err())),
                ("shut", said(s.size("shut/v").unwrap_err())),
                ("shut", said(s.list().unwrap_err())),
                ("shut", said(s.set("shut/w", b"x").unwrap_err())),
                ("shut", said(s.erase("shut/v").unwrap_err())),
            ]
        });
        shut(0o700);
        std::fs::remove_dir_all(&dir).unwrap();
        for (name, said) in errors.into_iter().flatten() {
            assert!(said.contains(name), "{said}");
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
