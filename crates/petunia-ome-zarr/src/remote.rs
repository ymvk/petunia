// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Remote OME-Zarr storage backend behind the `remote` feature.
//!
//! This module is thin by design. URL parsing, scheme dispatch, credentials
//! and the shared runtime all live once in [`petunia_remote::operator`], the
//! same code that backs the vendor readers' byte-range source, so there is one
//! set of rules and one storage backend in the workspace. What stays here is
//! the zarr-specific half, which is the sync storage adapter, whose shape the
//! zarr layer dictates.
//!
//! The supported URL schemes and their per-service conventions are documented
//! on [`petunia_remote::operator`]. The convention that matters here is
//! rooting. This store uses
//! [`petunia_remote::operator::directory_operator`], which roots the operator
//! at the URL's path, so opening a level by key resolves exactly as it does on
//! a local filesystem and no per-call key rewriting is needed downstream.
//!
//! ## Sync-from-async adapter
//!
//! Only an async store ships upstream, so rather than thread async storage
//! traits through the reader, this module implements the sync traits directly
//! on top of the blocking operator. Each call delegates to one or more
//! read or stat calls, and the blocking operator is itself a thin wrapper that
//! blocks on the shared runtime, so the adapter adds no latency.

use std::sync::Arc;

use petunia_core::{Error, Result};
use petunia_core::concurrency::blocked;
use petunia_remote::opendal;
use petunia_remote::options::RemoteOptions;
use petunia_remote::process::PerProcess;

/// A store rooted *inside* the URL's path, so every key the reader asks for
/// is relative to the OME-Zarr root.
pub(crate) fn build_store_with(
    url: &str,
    opts: &RemoteOptions,
) -> Result<Arc<dyn petunia_zarr::Store>> {
    let op = petunia_remote::operator::directory_operator_with(url, opts)?;
    Ok(Arc::new(OpendalSyncStore { url: url.to_string(), opts: opts.clone(), op: PerProcess::with(op) }))
}

fn map_opendal(key: &str, e: opendal::Error) -> Error {
    // `NotFound` is answered as no value at each call site, so reaching here
    // means it is a real failure either way.
    Error::Io(std::io::Error::other(format!("opendal {key}: {e}")))
}

/// The URL and options are what a forked child builds an operator of its own
/// from, at its first read of a store its parent opened.
struct OpendalSyncStore {
    url: String,
    opts: RemoteOptions,
    op: PerProcess<opendal::blocking::Operator>,
}

impl OpendalSyncStore {
    fn op(&self) -> Result<&opendal::blocking::Operator> {
        self.op.get_or_try_init(|| petunia_remote::operator::directory_operator_with(&self.url, &self.opts))
    }
}

impl petunia_zarr::Store for OpendalSyncStore {
    fn get(&self, key: &str) -> Result<Option<Vec<u8>>> {
        let op = self.op()?;
        match blocked(|| op.read(key)) {
            Ok(buf) => Ok(Some(buf.to_vec())),
            Err(e) if e.kind() == opendal::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(map_opendal(key, e)),
        }
    }

    fn size(&self, key: &str) -> Result<Option<u64>> {
        let op = self.op()?;
        match blocked(|| op.stat(key)) {
            Ok(meta) => Ok(Some(meta.content_length())),
            Err(e) if e.kind() == opendal::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(map_opendal(key, e)),
        }
    }

    /// One request per call, for the whole value or only the range, as a read
    /// of a shard's index or of one of its inner chunks asks for.
    fn read(&self, key: &str, range: Option<(u64, u64)>, f: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<bool> {
        let Some((start, len)) = range else {
            return match self.get(key)? {
                Some(v) => f(&v).map(|()| true),
                None => Ok(false),
            };
        };
        // The range may be a shard index's, which a damaged shard fills
        // with any numbers.
        let Some(end) = start.checked_add(len) else {
            return Err(Error::InvalidFormat(format!("{key}: bytes {start}..+{len} run past any value's end")));
        };
        let opts = opendal::options::ReadOptions { range: (start..end).into(), ..Default::default() };
        let op = self.op()?;
        match blocked(|| op.read_options(key, opts)) {
            Ok(buf) => {
                let bytes = buf.to_vec();
                if bytes.len() as u64 != len {
                    return Err(Error::InvalidFormat(format!(
                        "{key}: {} bytes came back for a range of {len}",
                        bytes.len()
                    )));
                }
                f(&bytes)?;
                Ok(true)
            }
            Err(e) if e.kind() == opendal::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(map_opendal(key, e)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A shard's index gives each inner chunk an offset and a length, and a
    /// damaged one may give any. A range whose end is past what an offset can
    /// be is an error, and a range inside the value still reads.
    #[test]
    fn a_range_that_ends_past_any_offset_is_an_error() {
        let dir = std::env::temp_dir().join(format!("petunia-remote-range-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("v"), b"0123456789").unwrap();
        let store = build_store_with(&format!("file://{}", dir.display()), &RemoteOptions::default()).unwrap();
        let mut got = Vec::new();
        let mut keep = |b: &[u8]| {
            got.extend_from_slice(b);
            Ok(())
        };
        assert!(store.read("v", Some((2, 3)), &mut keep).unwrap());
        let past = store.read("v", Some((u64::MAX - 1, 16)), &mut keep);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(matches!(past, Err(Error::InvalidFormat(_))), "{past:?}");
        assert_eq!(got, b"234");
    }
}
