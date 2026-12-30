// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! OME-NGFF RFC-9 `.ozx` (zipped OME-Zarr) packer.
//!
//! Iterates a store the OME-Zarr writer filled and emits a ZIP archive under
//! four rules.
//!
//! - Uses STORED (compression method 0) for every entry. The
//!   chunk bytes are already compressed by the codec stack;
//!   wrapping in DEFLATE on top would be wasted CPU.
//! - Always emits ZIP64 records (EOCD64 + locator) regardless of
//!   archive size. Per RFC-9, ZIP64 SHOULD be used unconditionally.
//! - Places `zarr.json` files at the front of the central
//!   directory and stamps the archive comment with the
//!   `jsonFirst: true` hint so readers can do
//!   metadata-only opens without scanning the full CD.
//! - Uses CRC32 for each entry, since the ZIP spec has even
//!   STORED entries carry a CRC.
//!
//! The byte layout matches what [`crate::ozx::OzxStore`] reads by
//! construction, because the `SIG_*` constants and the structure
//! are shared with the reader.

use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};

use petunia_core::Result;
use petunia_zarr::crc::crc32;
use petunia_zarr::{Store, WritableStore};

const SIG_LFH: u32 = 0x0403_4b50;
const SIG_CDFH: u32 = 0x0201_4b50;
const SIG_EOCD: u32 = 0x0605_4b50;
const SIG_EOCD64_LOCATOR: u32 = 0x0706_4b50;
const SIG_EOCD64: u32 = 0x0606_4b50;

const VERSION_NEEDED_ZIP64: u16 = 45;

/// Pack every key in `store` into a `.ozx` archive at `path`.
///
/// The archive is written in two passes. Pass 1 collects entries in
/// `jsonFirst` order, zarr.json files first and then everything else. Pass 2
/// writes the LFH, payload, CDFH, EOCD64, locator and EOCD with the OME-NGFF
/// archive comment.
pub fn pack_to_ozx(path: &Path, store: &dyn Store) -> Result<()> {
    let mut keys = store.list()?;
    keys.sort_by(|a, b| {
        let a_meta = is_metadata_key(a);
        let b_meta = is_metadata_key(b);
        match (a_meta, b_meta) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            _ => a.cmp(b),
        }
    });

    let mut out = fs::File::create(path).map_err(|e| {
        crate::error::Error::Io(std::io::Error::other(format!(
            "ozx pack: create {}: {e}",
            path.display()
        )))
    })?;
    let mut written: u64 = 0;
    let mut entries: Vec<CdEntry> = Vec::with_capacity(keys.len());

    for name in &keys {
        let payload = store
            .get(name)?
            .ok_or_else(|| {
                crate::error::Error::Io(std::io::Error::other(format!(
                    "ozx pack: missing key {name:?}"
                )))
            })?;
        let crc = crc32(&payload);
        let lfh_offset = written;
        written += write_lfh(&mut out, name, &payload, crc)? as u64;
        entries.push(CdEntry {
            name: name.clone(),
            crc,
            size: payload.len() as u64,
            lfh_offset,
        });
    }

    let cd_offset = written;
    let mut cd_size: u64 = 0;
    for e in &entries {
        let n = write_cdfh(&mut out, e)?;
        cd_size += n as u64;
        written += n as u64;
    }

    // ZIP64 EOCD record + locator.
    let eocd64_offset = written;
    write_eocd64(&mut out, entries.len() as u64, cd_size, cd_offset)?;
    write_eocd64_locator(&mut out, eocd64_offset)?;

    // Classic 22-byte EOCD with sentinel values pointing at ZIP64.
    let version = store
        .get("zarr.json")
        .ok()
        .flatten()
        .and_then(|b| root_ome_version(&b))
        .unwrap_or_else(|| DEFAULT_OZX_VERSION.to_string());
    let comment = json_first_comment(&version);
    write_eocd(&mut out, entries.len() as u64, cd_size, cd_offset, &comment)?;
    out.flush().map_err(|e| {
        crate::error::Error::Io(std::io::Error::other(format!(
            "ozx pack: flush: {e}"
        )))
    })?;
    Ok(())
}

/// True for `zarr.json` keys (root and per-level).
///
/// These cluster at the front of the central directory so the reader's
/// jsonFirst optimisation can skip the chunk-key suffix on metadata-only opens.
fn is_metadata_key(name: &str) -> bool {
    name == "zarr.json" || name.ends_with("/zarr.json")
}

struct CdEntry {
    name: String,
    crc: u32,
    size: u64,
    lfh_offset: u64,
}

/// Write an entry, its local file header and then its bytes, and return how
/// many bytes that took.
fn write_lfh(out: &mut fs::File, name: &str, payload: &[u8], crc: u32) -> Result<usize> {
    let mut buf = Vec::with_capacity(30 + name.len() + ZIP64_SIZES + payload.len());
    push_lfh(&mut buf, name, payload.len() as u64, crc);
    buf.extend_from_slice(payload);
    out.write_all(&buf).map_err(|e| {
        crate::error::Error::Io(std::io::Error::other(format!("ozx pack: lfh write: {e}")))
    })?;
    Ok(buf.len())
}

/// The bytes the sizes take in a local header's ZIP64 extra field.
const ZIP64_SIZES: usize = 20;

/// Append the local file header of an entry of `size` bytes to `buf`.
fn push_lfh(buf: &mut Vec<u8>, name: &str, size: u64, crc: u32) {
    buf.extend_from_slice(&SIG_LFH.to_le_bytes());
    buf.extend_from_slice(&VERSION_NEEDED_ZIP64.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes()); // flags
    buf.extend_from_slice(&0u16.to_le_bytes()); // method (STORED)
    buf.extend_from_slice(&0u16.to_le_bytes()); // mtime
    buf.extend_from_slice(&0u16.to_le_bytes()); // mdate
    buf.extend_from_slice(&crc.to_le_bytes());
    // An entry of 4 GiB or more has sentinels for its sizes and the sizes
    // themselves in a ZIP64 extra field, both of them, which a local header
    // must give even though the two are equal.
    let zip64 = size >= u32::MAX as u64;
    let csize = if zip64 { u32::MAX } else { size as u32 };
    buf.extend_from_slice(&csize.to_le_bytes());
    buf.extend_from_slice(&csize.to_le_bytes());
    buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
    let extra_len = if zip64 { ZIP64_SIZES as u16 } else { 0 };
    buf.extend_from_slice(&extra_len.to_le_bytes());
    buf.extend_from_slice(name.as_bytes());
    if zip64 {
        buf.extend_from_slice(&0x0001u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(&size.to_le_bytes()); // uncompressed
        buf.extend_from_slice(&size.to_le_bytes()); // compressed
    }
}

fn write_cdfh(out: &mut fs::File, e: &CdEntry) -> Result<usize> {
    let mut buf: Vec<u8> = Vec::with_capacity(46 + e.name.len() + 32);
    buf.extend_from_slice(&SIG_CDFH.to_le_bytes());
    buf.extend_from_slice(&VERSION_NEEDED_ZIP64.to_le_bytes()); // version made by
    buf.extend_from_slice(&VERSION_NEEDED_ZIP64.to_le_bytes()); // version needed
    buf.extend_from_slice(&0u16.to_le_bytes()); // flags
    buf.extend_from_slice(&0u16.to_le_bytes()); // method
    buf.extend_from_slice(&0u16.to_le_bytes()); // mtime
    buf.extend_from_slice(&0u16.to_le_bytes()); // mdate
    buf.extend_from_slice(&e.crc.to_le_bytes());

    // Determine which fields need ZIP64 sentinels.
    let need_csize_zip64 = e.size >= u32::MAX as u64;
    let need_offset_zip64 = e.lfh_offset >= u32::MAX as u64;

    let csize_field = if need_csize_zip64 { u32::MAX } else { e.size as u32 };
    let usize_field = csize_field; // STORED: csize == usize
    let offset_field = if need_offset_zip64 {
        u32::MAX
    } else {
        e.lfh_offset as u32
    };

    buf.extend_from_slice(&csize_field.to_le_bytes());
    buf.extend_from_slice(&usize_field.to_le_bytes());
    buf.extend_from_slice(&(e.name.len() as u16).to_le_bytes());

    // Build the ZIP64 extra field if needed.
    let mut extra: Vec<u8> = Vec::new();
    if need_csize_zip64 || need_offset_zip64 {
        // ZIP64 extra field: header id 0x0001, fields appear in
        // order (uncompressed_size, compressed_size, offset) only
        // when the matching CDFH field is the sentinel.
        let mut block: Vec<u8> = Vec::new();
        if need_csize_zip64 {
            block.extend_from_slice(&e.size.to_le_bytes()); // uncompressed
            block.extend_from_slice(&e.size.to_le_bytes()); // compressed
        }
        if need_offset_zip64 {
            block.extend_from_slice(&e.lfh_offset.to_le_bytes());
        }
        extra.extend_from_slice(&0x0001u16.to_le_bytes());
        extra.extend_from_slice(&(block.len() as u16).to_le_bytes());
        extra.extend_from_slice(&block);
    }
    buf.extend_from_slice(&(extra.len() as u16).to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes()); // comment len
    buf.extend_from_slice(&0u16.to_le_bytes()); // disk start
    buf.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
    buf.extend_from_slice(&0u32.to_le_bytes()); // external attrs
    buf.extend_from_slice(&offset_field.to_le_bytes());

    buf.extend_from_slice(e.name.as_bytes());
    buf.extend_from_slice(&extra);

    out.write_all(&buf).map_err(|err| {
        crate::error::Error::Io(std::io::Error::other(format!("ozx pack: cdfh write: {err}")))
    })?;
    Ok(buf.len())
}

fn write_eocd64(out: &mut fs::File, total_entries: u64, cd_size: u64, cd_offset: u64) -> Result<()> {
    let mut buf: Vec<u8> = Vec::with_capacity(56);
    buf.extend_from_slice(&SIG_EOCD64.to_le_bytes());
    // Size of EOCD64 record minus 12 bytes (size-of-this-field +
    // signature) per spec.
    buf.extend_from_slice(&(56u64 - 12).to_le_bytes());
    buf.extend_from_slice(&VERSION_NEEDED_ZIP64.to_le_bytes()); // version made by
    buf.extend_from_slice(&VERSION_NEEDED_ZIP64.to_le_bytes()); // version needed
    buf.extend_from_slice(&0u32.to_le_bytes()); // disk number
    buf.extend_from_slice(&0u32.to_le_bytes()); // disk with CD
    buf.extend_from_slice(&total_entries.to_le_bytes()); // entries on this disk
    buf.extend_from_slice(&total_entries.to_le_bytes()); // entries total
    buf.extend_from_slice(&cd_size.to_le_bytes());
    buf.extend_from_slice(&cd_offset.to_le_bytes());
    out.write_all(&buf).map_err(|e| {
        crate::error::Error::Io(std::io::Error::other(format!("ozx pack: eocd64: {e}")))
    })?;
    Ok(())
}

fn write_eocd64_locator(out: &mut fs::File, eocd64_offset: u64) -> Result<()> {
    let mut buf: Vec<u8> = Vec::with_capacity(20);
    buf.extend_from_slice(&SIG_EOCD64_LOCATOR.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // disk with EOCD64
    buf.extend_from_slice(&eocd64_offset.to_le_bytes());
    buf.extend_from_slice(&1u32.to_le_bytes()); // total disks
    out.write_all(&buf).map_err(|e| {
        crate::error::Error::Io(std::io::Error::other(format!("ozx pack: locator: {e}")))
    })?;
    Ok(())
}

fn write_eocd(
    out: &mut fs::File,
    total_entries: u64,
    cd_size: u64,
    cd_offset: u64,
    comment: &[u8],
) -> Result<()> {
    let mut buf: Vec<u8> = Vec::with_capacity(22 + comment.len());
    buf.extend_from_slice(&SIG_EOCD.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes()); // disk number
    buf.extend_from_slice(&0u16.to_le_bytes()); // disk with CD
    let entries_u16 = if total_entries > u16::MAX as u64 {
        u16::MAX
    } else {
        total_entries as u16
    };
    buf.extend_from_slice(&entries_u16.to_le_bytes());
    buf.extend_from_slice(&entries_u16.to_le_bytes());
    let cd_size_u32 = if cd_size > u32::MAX as u64 {
        u32::MAX
    } else {
        cd_size as u32
    };
    let cd_offset_u32 = if cd_offset > u32::MAX as u64 {
        u32::MAX
    } else {
        cd_offset as u32
    };
    buf.extend_from_slice(&cd_size_u32.to_le_bytes());
    buf.extend_from_slice(&cd_offset_u32.to_le_bytes());
    buf.extend_from_slice(&(comment.len() as u16).to_le_bytes());
    buf.extend_from_slice(comment);
    out.write_all(&buf).map_err(|e| {
        crate::error::Error::Io(std::io::Error::other(format!("ozx pack: eocd: {e}")))
    })?;
    Ok(())
}

/// RFC-9's archive comment, carrying the store's *own* NGFF version.
///
/// The version is read back out of the root `zarr.json` rather than assumed,
/// because a hard-coded one is wrong the moment the writer can emit more than a
/// single revision. A `--ngff-version 0.6` archive whose comment claims 0.5
/// would tell a reader the wrong thing before it opened a single key, and it is
/// the one piece of metadata a reader sees *first*.
fn json_first_comment(version: &str) -> Vec<u8> {
    format!(
        r#"{{"ome":{{"version":"{version}","zipFile":{{"centralDirectory":{{"jsonFirst":true}}}}}}}}"#
    )
    .into_bytes()
}

/// Fallback when the root group carries no readable version, as for a bare
/// `.zarr` packed into an archive. 0.5 is what petunia writes by default.
const DEFAULT_OZX_VERSION: &str = "0.5";

/// `attributes.ome.version` of a root `zarr.json`.
fn root_ome_version(zarr_json: &[u8]) -> Option<String> {
    serde_json::from_slice::<serde_json::Value>(zarr_json)
        .ok()?
        .pointer("/attributes/ome/version")?
        .as_str()
        .map(str::to_string)
}

// ===================================================================
// ZipWritingStore - single-pass `.ozx`: a store sink that
// streams each `set` straight into the archive instead of buffering
// the whole store (the `MemoryStore` + `pack_to_ozx` route holds the
// entire compressed output in RAM; the temp-filesystem route stages
// it on disk and re-reads it). Here every chunk's compressed bytes go
// to the zip the moment the codec produces them, and the central
// directory (one small record per key) is written at `finalize`.
// ===================================================================

/// A write-only store that appends each stored key to a ZIP archive as a
/// STORED entry and accumulates central-directory records.
///
/// Reads always report "absent" (`None`). The streaming writer only ever
/// writes whole chunks, and a read-modify-write of a chunk covered in part
/// takes a missing chunk as fill, which is correct for a fresh archive. It is
/// not suitable for the Rebuild cascade, which must read prior levels back, so
/// use a filesystem store there.
pub(crate) struct ZipWritingStore {
    state: Mutex<ZipState>,
}

struct ZipState {
    out: fs::File,
    /// Running byte offset into the archive (next local-file-header position).
    offset: u64,
    entries: Vec<CdEntry>,
    /// `attributes.ome.version` of the root group, captured as it streams past.
    ///
    /// This sink cannot read back what it wrote, since every `get` answers
    /// `None`, so the version has to be noticed on the way in or not at all.
    ome_version: Option<String>,
}

impl ZipWritingStore {
    /// Create the archive file at `path` and an empty sink.
    pub fn create(path: &Path) -> Result<Arc<Self>> {
        let out = fs::File::create(path).map_err(|e| {
            crate::error::Error::Io(std::io::Error::other(format!(
                "ozx stream: create {}: {e}",
                path.display()
            )))
        })?;
        Ok(Arc::new(ZipWritingStore {
            state: Mutex::new(ZipState {
                out,
                offset: 0,
                entries: Vec::new(),
                ome_version: None,
            }),
        }))
    }

    /// Write the central directory (metadata keys first, per the `jsonFirst`
    /// hint) + ZIP64 EOCD records + comment, closing the archive.
    ///
    /// Called once, after all `set`s have completed.
    pub fn finalize(&self) -> Result<()> {
        let mut st = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // The payload order in the file is whatever order the parallel writers
        // finished in; the central directory is what readers index by, so sort
        // *it* into jsonFirst order. Offsets were captured at write time and are
        // unaffected by this reordering.
        let mut entries = std::mem::take(&mut st.entries);
        entries.sort_by(|a, b| match (is_metadata_key(&a.name), is_metadata_key(&b.name)) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            _ => a.name.cmp(&b.name),
        });

        let cd_offset = st.offset;
        let mut cd_size: u64 = 0;
        for e in &entries {
            let n = write_cdfh(&mut st.out, e)?;
            cd_size += n as u64;
            st.offset += n as u64;
        }
        let eocd64_offset = st.offset;
        write_eocd64(&mut st.out, entries.len() as u64, cd_size, cd_offset)?;
        write_eocd64_locator(&mut st.out, eocd64_offset)?;
        let version = st
            .ome_version
            .clone()
            .unwrap_or_else(|| DEFAULT_OZX_VERSION.to_string());
        let comment = json_first_comment(&version);
        write_eocd(&mut st.out, entries.len() as u64, cd_size, cd_offset, &comment)?;
        st.out.flush().map_err(|e| {
            crate::error::Error::Io(std::io::Error::other(format!("ozx stream: flush: {e}")))
        })?;
        Ok(())
    }
}

impl WritableStore for ZipWritingStore {
    fn set(&self, name: &str, payload: &[u8]) -> Result<()> {
        if !petunia_zarr::store::key_is_safe(name) {
            return Err(crate::error::Error::InvalidFormat(format!(
                "ozx stream: key {name:?} leaves the archive"
            )));
        }
        let crc = crc32(payload);
        let mut st = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if name == "zarr.json" {
            st.ome_version = root_ome_version(payload);
        }
        let lfh_offset = st.offset;
        st.offset += write_lfh(&mut st.out, name, payload, crc)? as u64;
        st.entries.push(CdEntry {
            name: name.to_string(),
            crc,
            size: payload.len() as u64,
            lfh_offset,
        });
        Ok(())
    }
}

impl Store for ZipWritingStore {
    fn get(&self, _key: &str) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An entry of 4 GiB or more says its size in a ZIP64 field of its local
    /// header, which nothing but its size tells apart from a smaller one's.
    #[test]
    fn a_large_entry_has_its_size_in_the_local_header() {
        let header = |size: u64| {
            let mut buf = Vec::new();
            push_lfh(&mut buf, "0/c/0", size, 0xCAFE);
            buf
        };
        let small = header(u32::MAX as u64 - 1);
        assert_eq!(small.len(), 30 + 5);
        assert_eq!(small[18..30], [0xFE, 0xFF, 0xFF, 0xFF, 0xFE, 0xFF, 0xFF, 0xFF, 5, 0, 0, 0]);
        for size in [u32::MAX as u64, u32::MAX as u64 + 1, 5 << 32] {
            let large = header(size);
            assert_eq!(large[..18], small[..18]);
            assert_eq!(large[18..30], [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 5, 0, 20, 0]);
            assert_eq!(large[30..39], *b"0/c/0\x01\0\x10\0");
            assert_eq!(large[39..], [size.to_le_bytes(), size.to_le_bytes()].concat());
        }
    }

    #[test]
    fn metadata_keys_sort_first() {
        let mut keys = ["scale0/c/0/0".to_string(),
            "zarr.json".to_string(),
            "scale0/zarr.json".to_string(),
            "scale0/c/0/1".to_string()];
        keys.sort_by(|a, b| {
            let am = is_metadata_key(a);
            let bm = is_metadata_key(b);
            match (am, bm) {
                (true, false) => std::cmp::Ordering::Less,
                (false, true) => std::cmp::Ordering::Greater,
                _ => a.cmp(b),
            }
        });
        assert_eq!(keys[0], "scale0/zarr.json");
        assert_eq!(keys[1], "zarr.json");
        assert_eq!(keys[2], "scale0/c/0/0");
        assert_eq!(keys[3], "scale0/c/0/1");
    }
}
