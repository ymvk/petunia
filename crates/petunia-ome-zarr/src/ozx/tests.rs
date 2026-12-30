// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// Test fixtures pass ad-hoc tuple slices (name, payload, extras); a
// production-grade type alias would only obscure the test setup.
#![allow(clippy::type_complexity)]
use petunia_core::MemSource;
use petunia_zarr::Store as _;

use super::*;
use super::directory::{
    CD_WINDOW, EOCD_FIXED_LEN, EOCD_PROBE_LEN, METHOD_DEFLATE, METHOD_STORED, PROBE_THRESHOLD,
    SIG_CDFH, SIG_EOCD, SIG_LFH, read_u32,
};

/// Parse an archive held in memory, the way every test here wants it.
fn parse(data: &[u8]) -> Result<ParseState, String> {
    open_state(&MemSource::new(data.to_vec()))
}

/// A STORED entry lent to the zarr layer must be the source's own bytes,
/// not a copy of them.
///
/// The obvious way to hand bytes over is to copy them out, which
/// duplicates every chunk on every read. This store lends a slice of the
/// source instead, so the bytes the zarr layer decodes are at the same
/// address as the bytes in the archive. Comparing addresses is the only way
/// to tell the two apart, because the contents are equal either way, which
/// is exactly how a reintroduced copy would go unnoticed.
#[test]
fn a_stored_entry_reaches_the_zarr_layer_without_being_copied() {
    use petunia_zarr::Store as _;
    let spec: Vec<(&str, &[u8], usize, u16, &[u8], &[u8])> =
        vec![("c/0", b"stored bytes", 12, METHOD_STORED, b"", b"")];
    let (data, _) = build_archive_methods(&spec);
    let store = store_of(&data);

    let e = store.entry("c/0").unwrap().expect("entry");
    let resident = store.src.as_contiguous().expect("a MemSource is resident");
    let held = store
        .read("c/0", None, &mut |got| {
            assert_eq!(got, b"stored bytes");
            assert!(
                std::ptr::eq(got.as_ptr(), resident[e.offset as usize..].as_ptr()),
                "a STORED entry must be served out of the source's own memory"
            );
            Ok(())
        })
        .expect("read");
    assert!(held);
}

/// Ranges of one entry are lent from the archive too, as the sharding
/// codec asks for an index and then the inner chunks it points at.
#[test]
fn ranges_of_one_entry_are_lent_from_the_archive() {
    use petunia_zarr::Store as _;
    let spec: Vec<(&str, &[u8], usize, u16, &[u8], &[u8])> =
        vec![("c/0", b"0123456789", 10, METHOD_STORED, b"", b"")];
    let (data, _) = build_archive_methods(&spec);
    let store = store_of(&data);

    let resident = store.src.as_contiguous().expect("a MemSource is resident");
    let base = store.entry("c/0").unwrap().expect("entry").offset as usize;
    for (start, len, want) in [(0u64, 4u64, &b"0123"[..]), (7, 3, &b"789"[..])] {
        store
            .read("c/0", Some((start, len)), &mut |got| {
                assert_eq!(got, want);
                assert!(std::ptr::eq(got.as_ptr(), resident[base + start as usize..].as_ptr()));
                Ok(())
            })
            .expect("read");
    }
    assert!(store.read("c/0", Some((8, 3)), &mut |_| Ok(())).is_err(), "a range past the entry");
    assert!(!store.read("c/none", None, &mut |_| Ok(())).expect("read"));
}

fn store_of(data: &[u8]) -> OzxStore {
    OzxStore::from_source(Arc::new(MemSource::new(data.to_vec()))).expect("open")
}

/// Synthesise the smallest possible STORED ZIP archive, one file named
/// `zarr.json` containing the bytes `{"v":1}`.
///
/// Verifies the EOCD walk + LFH offset resolution produce the right data
/// range.
///
/// Hand-built so the test doesn't depend on the `zip` crate or external
/// tooling.
#[test]
fn roundtrip_minimal_stored_archive() {
    let payload = br#"{"v":1}"#;
    let mut data = Vec::new();
    // Local file header for "zarr.json".
    let name = b"zarr.json";
    data.extend_from_slice(&SIG_LFH.to_le_bytes());
    data.extend_from_slice(&20u16.to_le_bytes()); // version needed
    data.extend_from_slice(&0u16.to_le_bytes()); // flags
    data.extend_from_slice(&0u16.to_le_bytes()); // method (STORED)
    data.extend_from_slice(&0u16.to_le_bytes()); // mod time
    data.extend_from_slice(&0u16.to_le_bytes()); // mod date
    data.extend_from_slice(&petunia_zarr::crc::crc32(payload).to_le_bytes());
    data.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    data.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    data.extend_from_slice(&(name.len() as u16).to_le_bytes());
    data.extend_from_slice(&0u16.to_le_bytes()); // extra len
    data.extend_from_slice(name);
    let data_offset = data.len();
    data.extend_from_slice(payload);

    // Central directory file header.
    let cd_offset = data.len();
    data.extend_from_slice(&SIG_CDFH.to_le_bytes());
    data.extend_from_slice(&20u16.to_le_bytes()); // version made by
    data.extend_from_slice(&20u16.to_le_bytes()); // version needed
    data.extend_from_slice(&0u16.to_le_bytes()); // flags
    data.extend_from_slice(&0u16.to_le_bytes()); // method
    data.extend_from_slice(&0u16.to_le_bytes()); // mod time
    data.extend_from_slice(&0u16.to_le_bytes()); // mod date
    data.extend_from_slice(&petunia_zarr::crc::crc32(payload).to_le_bytes());
    data.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    data.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    data.extend_from_slice(&(name.len() as u16).to_le_bytes());
    data.extend_from_slice(&0u16.to_le_bytes()); // extra len
    data.extend_from_slice(&0u16.to_le_bytes()); // comment len
    data.extend_from_slice(&0u16.to_le_bytes()); // disk start
    data.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
    data.extend_from_slice(&0u32.to_le_bytes()); // external attrs
    data.extend_from_slice(&0u32.to_le_bytes()); // local header offset
    data.extend_from_slice(name);
    let cd_size = data.len() - cd_offset;

    // EOCD.
    data.extend_from_slice(&SIG_EOCD.to_le_bytes());
    data.extend_from_slice(&0u16.to_le_bytes()); // disk number
    data.extend_from_slice(&0u16.to_le_bytes()); // disk with CD
    data.extend_from_slice(&1u16.to_le_bytes()); // entries this disk
    data.extend_from_slice(&1u16.to_le_bytes()); // total entries
    data.extend_from_slice(&(cd_size as u32).to_le_bytes());
    data.extend_from_slice(&(cd_offset as u32).to_le_bytes());
    data.extend_from_slice(&0u16.to_le_bytes()); // comment length

    let entries = parse(&data).expect("parse").entries;
    assert_eq!(entries.len(), 1);
    let e = entries.get("zarr.json").expect("entry present");
    assert_eq!(e.offset as usize, data_offset);
    assert_eq!(e.size as usize, payload.len());
    assert!(!e.deflated);
    assert_eq!(e.crc, petunia_zarr::crc::crc32(payload));
    assert_eq!(
        &data[e.offset as usize..e.offset as usize + e.size as usize],
        payload
    );
}

/// The CRC-32 of the value `payload` holds, or 0 where it holds none.
fn crc_of(payload: &[u8], method: u16) -> u32 {
    match method {
        METHOD_STORED => petunia_zarr::crc::crc32(payload),
        _ => petunia_codec::deflate::inflate_raw(payload).map_or(0, |v| petunia_zarr::crc::crc32(&v)),
    }
}

/// Build a ZIP archive with explicit per-entry LFH and CDFH `extra` blobs
/// and per-entry compression methods.
///
/// Returns the archive bytes plus the actual data offsets so tests can
/// compare against whatever the parser reported. Hand-rolled so the tests
/// exercise the same parser without dragging in the `zip` crate.
///
/// Each entry is `(name, stored_payload, uncompressed_len, method,
/// lfh_extra, cdfh_extra)`.
fn build_archive_methods(
    entries: &[(&str, &[u8], usize, u16, &[u8], &[u8])],
) -> (Vec<u8>, Vec<usize>) {
    let mut data = Vec::new();
    let mut lfh_offsets = Vec::with_capacity(entries.len());
    let mut data_offsets = Vec::with_capacity(entries.len());
    for (name, payload, usize_len, method, lfh_extra, _cdfh_extra) in entries {
        lfh_offsets.push(data.len());
        data.extend_from_slice(&SIG_LFH.to_le_bytes());
        data.extend_from_slice(&20u16.to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&method.to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&crc_of(payload, *method).to_le_bytes());
        data.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        data.extend_from_slice(&(*usize_len as u32).to_le_bytes());
        data.extend_from_slice(&(name.len() as u16).to_le_bytes());
        data.extend_from_slice(&(lfh_extra.len() as u16).to_le_bytes());
        data.extend_from_slice(name.as_bytes());
        data.extend_from_slice(lfh_extra);
        data_offsets.push(data.len());
        data.extend_from_slice(payload);
    }
    let cd_offset = data.len();
    for (i, (name, payload, usize_len, method, _lfh_extra, cdfh_extra)) in
        entries.iter().enumerate()
    {
        data.extend_from_slice(&SIG_CDFH.to_le_bytes());
        data.extend_from_slice(&20u16.to_le_bytes());
        data.extend_from_slice(&20u16.to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&method.to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&crc_of(payload, *method).to_le_bytes());
        data.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        data.extend_from_slice(&(*usize_len as u32).to_le_bytes());
        data.extend_from_slice(&(name.len() as u16).to_le_bytes());
        data.extend_from_slice(&(cdfh_extra.len() as u16).to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&0u32.to_le_bytes());
        data.extend_from_slice(&(lfh_offsets[i] as u32).to_le_bytes());
        data.extend_from_slice(name.as_bytes());
        data.extend_from_slice(cdfh_extra);
    }
    let cd_size = data.len() - cd_offset;
    data.extend_from_slice(&SIG_EOCD.to_le_bytes());
    data.extend_from_slice(&0u16.to_le_bytes());
    data.extend_from_slice(&0u16.to_le_bytes());
    data.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    data.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    data.extend_from_slice(&(cd_size as u32).to_le_bytes());
    data.extend_from_slice(&(cd_offset as u32).to_le_bytes());
    data.extend_from_slice(&0u16.to_le_bytes());
    (data, data_offsets)
}

/// STORED-only shorthand over [`build_archive_methods`], taking
/// `(name, payload, lfh_extra, cdfh_extra)`.
fn build_archive(entries: &[(&str, &[u8], &[u8], &[u8])]) -> (Vec<u8>, Vec<usize>) {
    let spec: Vec<(&str, &[u8], usize, u16, &[u8], &[u8])> = entries
        .iter()
        .map(|(n, p, l, c)| (*n, *p, p.len(), METHOD_STORED, *l, *c))
        .collect();
    build_archive_methods(&spec)
}

/// Same as `build_archive` but appends an archive comment (e.g. the
/// OME-NGFF `jsonFirst` JSON blob) and patches the EOCD comment-length
/// field so `find_eocd` resolves the same EOCD record.
fn build_archive_with_comment(
    entries: &[(&str, &[u8], &[u8], &[u8])],
    comment: &[u8],
) -> (Vec<u8>, Vec<usize>) {
    let (mut data, offsets) = build_archive(entries);
    let eocd_pos = data.len() - EOCD_FIXED_LEN;
    assert_eq!(read_u32(&data, eocd_pos), SIG_EOCD);
    let comment_len_field = eocd_pos + 20;
    data[comment_len_field..comment_len_field + 2]
        .copy_from_slice(&(comment.len() as u16).to_le_bytes());
    data.extend_from_slice(comment);
    (data, offsets)
}

/// `count` chunks `c/0..` after a `zarr.json`, each with a payload of its
/// own and the local-header extra `extra(i)` gives it, as a jsonFirst
/// archive when `lazy`. Returns the archive and each chunk's payload.
fn chunks_with_extras(count: u32, lazy: bool, extra: impl Fn(u32) -> Vec<u8>) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut owned: Vec<(String, Vec<u8>, Vec<u8>)> = vec![("zarr.json".to_string(), b"{}".to_vec(), Vec::new())];
    for i in 0..count {
        let payload: Vec<u8> = (0..5 + i % 7).map(|k| (i * 31 + k) as u8).collect();
        owned.push((format!("c/{i}"), payload, extra(i)));
    }
    let spec: Vec<(&str, &[u8], &[u8], &[u8])> =
        owned.iter().map(|(n, p, x)| (n.as_str(), p.as_slice(), x.as_slice(), b"".as_slice())).collect();
    let comment = br#"{"ome":{"version":"0.5","zipFile":{"centralDirectory":{"jsonFirst":true}}}}"#;
    let data = if lazy { build_archive_with_comment(&spec, comment).0 } else { build_archive(&spec).0 };
    (data, owned.into_iter().skip(1).map(|(_, p, _)| p).collect())
}

/// An archive whose local headers change their extra field after the
/// entries that are probed, as a writer does that adds a ZIP64 extra past
/// 4 GiB: every chunk still reads as its own bytes. Offsets computed from
/// the first entries' extra length alone would land inside the extras.
#[test]
fn extras_that_change_after_the_probe_are_found() {
    let zip64 = |n: usize| -> Vec<u8> {
        let mut x = vec![0x01, 0x00, n as u8, 0x00];
        x.extend(std::iter::repeat_n(0xEEu8, n));
        x
    };
    let shapes: [(&str, Box<dyn Fn(u32) -> Vec<u8>>); 5] = [
        ("constant", Box::new(|_| Vec::new())),
        ("longer from entry 20", Box::new(move |i| if i >= 20 { zip64(16) } else { Vec::new() })),
        ("one entry in the middle", Box::new(move |i| if i == 33 { zip64(8) } else { Vec::new() })),
        ("the last entry only", Box::new(move |i| if i == 59 { zip64(16) } else { Vec::new() })),
        ("every third", Box::new(move |i| if i % 3 == 0 { zip64(8) } else { Vec::new() })),
    ];
    for (what, extra) in &shapes {
        for lazy in [false, true] {
            let (data, payloads) = chunks_with_extras(60, lazy, extra);
            let store = store_of(&data);
            for (i, want) in payloads.iter().enumerate() {
                let got = store.read_key(&format!("c/{i}")).unwrap().unwrap_or_else(|| panic!("{what}: c/{i} missing"));
                assert_eq!(&got, want, "{what} (lazy {lazy}): c/{i}");
            }
        }
    }
}

/// The entry before the one the open pauses on, and the one before a
/// directory, have no file after them to show that their offset was
/// computed wrong.
#[test]
fn an_extra_that_changes_before_a_pause_or_a_directory_is_found() {
    let comment = br#"{"ome":{"version":"0.5","zipFile":{"centralDirectory":{"jsonFirst":true}}}}"#;
    let extra = [0x55u8, 0x54, 5, 0, 1, 2, 3, 4, 5];
    let check = |entries: &[(String, Vec<u8>, bool)], json_first: bool, what: &str| {
        let spec: Vec<(&str, &[u8], &[u8], &[u8])> = entries
            .iter()
            .map(|(name, data, odd)| (name.as_str(), data.as_slice(), if *odd { &extra[..] } else { &[] }, &b""[..]))
            .collect();
        let data = if json_first { build_archive_with_comment(&spec, comment).0 } else { build_archive(&spec).0 };
        let store = store_of(&data);
        for (name, data, _) in entries.iter().filter(|e| !e.0.ends_with('/')) {
            let got = store.read_key(name).unwrap_or_else(|e| panic!("{what}: {name}: {e}"));
            assert_eq!(got.as_ref(), Some(data), "{what}: {name}");
        }
    };
    for json_first in [true, false] {
        for (count, odd) in (1..9).flat_map(|n| (0..n).map(move |odd| (n, odd))) {
            let meta = (0..count).map(|i| {
                let name = if i == 0 { "zarr.json".into() } else { format!("{i}/zarr.json") };
                (name, format!("{{\"i\":{i}}}").into_bytes(), i == odd)
            });
            let chunks = (0..4u8).map(|i| (format!("c/{i}"), vec![i; 9], false));
            let entries: Vec<_> = meta.chain(chunks).collect();
            check(&entries, json_first, &format!("{count} of metadata, extra on {odd}, json first {json_first}"));
        }
        // One of the files before the directory, or the directory itself.
        for (at, odd) in (1..12).flat_map(|at| (0..=at).map(move |odd| (at, odd))) {
            let mut entries: Vec<_> = (0..12u8)
                .map(|i| (if i == 0 { "zarr.json".into() } else { format!("c/{i}") }, vec![i + 1; 7], usize::from(i) == odd && odd < at))
                .collect();
            entries.insert(at, ("c/".into(), vec![], odd == at));
            check(&entries, json_first, &format!("directory at {at}, extra on {odd}, json first {json_first}"));
        }
    }
}

#[test]
fn an_offset_computed_past_the_end_is_read_from_its_header() {
    let long = vec![0u8; 60_000];
    let names: Vec<String> = (0..9).map(|i| format!("c/{i}")).collect();
    let spec: Vec<(&str, &[u8], &[u8], &[u8])> = names
        .iter()
        .enumerate()
        .map(|(i, name)| (name.as_str(), &b"payload"[..], if i < 8 { long.as_slice() } else { &[] }, &b""[..]))
        .collect();
    let store = store_of(&build_archive(&spec).0);
    for name in &names {
        assert_eq!(store.read_key(name).unwrap().as_deref(), Some(&b"payload"[..]), "{name}");
    }
}

#[test]
fn a_local_header_at_the_end_of_64_bits_is_refused() {
    for offset in [u64::MAX, u64::MAX - 10, u64::MAX - 40, 1 << 63] {
        // A ZIP64 extra field of the one offset, which its 32-bit field
        // leaves to it.
        let extra = [&[1, 0, 8, 0][..], &offset.to_le_bytes()].concat();
        let (mut data, _) = build_archive(&[("zarr.json", b"{}", b"", &extra)]);
        let header = data.windows(4).position(|w| w == SIG_CDFH.to_le_bytes()).unwrap();
        data[header + 42..header + 46].fill(0xFF);
        let err = parse(&data).err().expect("refused");
        assert!(err.contains("past EOF"), "{offset:#x}: {err}");
    }
}

/// An archive of constant extras is still resolved from the directory
/// alone once probed: the check that guards it reads nothing.
#[test]
fn a_regular_archive_reads_only_the_probed_headers() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Counting(MemSource, AtomicUsize);
    impl Source for Counting {
        fn len(&self) -> u64 {
            self.0.len()
        }
        fn range(&self, offset: u64, len: usize) -> petunia_core::Result<Cow<'_, [u8]>> {
            if len == 30 {
                self.1.fetch_add(1, Ordering::Relaxed);
            }
            self.0.range(offset, len)
        }
    }
    let read = |data: Vec<u8>, count: usize| {
        let src = Arc::new(Counting(MemSource::new(data), AtomicUsize::new(0)));
        let store = OzxStore::from_source(src.clone()).expect("open");
        assert_eq!(store.entry_count(), count);
        let headers = src.1.load(Ordering::Relaxed);
        assert!(headers <= PROBE_THRESHOLD + 2, "{headers} local headers read for {count} entries");
    };
    read(chunks_with_extras(200, false, |_| Vec::new()).0, 201);
    // The same with a directory entry before every fourth file.
    let names: Vec<String> = (0..200).map(|i| if i % 5 == 0 { format!("{i}/") } else { format!("{i}") }).collect();
    let entries: Vec<(&str, &[u8], &[u8], &[u8])> =
        names.iter().map(|n| (n.as_str(), if n.ends_with('/') { &b""[..] } else { b"payload" }, &b"\x55\x54\x01\0\x07"[..], &b""[..])).collect();
    read(build_archive(&entries).0, 160);
}

/// A central directory that stops parsing part-way is an error for the
/// keys past the break, on every lookup, and not a key reported absent,
/// which a zarr reader would fill with blank pixels. Keys before the
/// break still resolve.
#[test]
fn a_directory_that_breaks_is_an_error_for_what_follows() {
    let (mut data, payloads) = chunks_with_extras(40, true, |_| Vec::new());
    // Break the signature of the 26th directory header (zarr.json + 25 chunks before it).
    let sig = SIG_CDFH.to_le_bytes();
    let at = data.windows(4).enumerate().filter(|(_, w)| *w == sig).map(|(i, _)| i).nth(26).expect("a header");
    data[at] ^= 0xFF;
    let store = store_of(&data);
    assert_eq!(store.read_key("c/3").unwrap().as_deref(), Some(payloads[3].as_slice()));
    for _ in 0..2 {
        assert!(store.read_key("c/30").is_err(), "a key past the break is not absent");
        assert!(store.contains_key("c/30").is_err());
        assert!(store.keys().is_err(), "a partial listing is not the archive");
    }
    assert_eq!(store.read_key("c/20").unwrap().as_deref(), Some(payloads[20].as_slice()));
}

/// A jsonFirst archive of one `zarr.json` entry followed by 99 chunk
/// entries `c/0..c/98`.
///
/// Eager open should resolve only `zarr.json`; the first chunk-key lookup
/// forces the lazy walk that fills the rest.
///
/// Non-jsonFirst archives walk everything eagerly (verified separately).
#[test]
fn json_first_archive_defers_chunk_walk_until_lookup() {
    let mut owned: Vec<(String, Vec<u8>)> = Vec::new();
    owned.push(("zarr.json".to_string(), b"{}".to_vec()));
    for i in 0..99u32 {
        owned.push((format!("c/{i}"), b"x".to_vec()));
    }
    let spec: Vec<(&str, &[u8], &[u8], &[u8])> = owned
        .iter()
        .map(|(n, p)| (n.as_str(), p.as_slice(), b"".as_slice(), b"".as_slice()))
        .collect();
    let comment =
        br#"{"ome":{"version":"0.5","zipFile":{"centralDirectory":{"jsonFirst":true}}}}"#;
    let (data, _) = build_archive_with_comment(&spec, comment);
    let store = store_of(&data);

    // Eager phase resolved only the zarr.json key.
    assert_eq!(
        store.entry_count(),
        1,
        "eager phase should resolve only zarr.json under jsonFirst"
    );
    // The walker is still pending.
    {
        let s = store.state.lock().unwrap();
        assert!(s.walker.is_some(), "walker should be pending after open");
    }

    // First chunk lookup forces the lazy walk to completion.
    assert!(
        store.entry("c/50").unwrap().is_some(),
        "chunk c/50 must resolve via lazy walk"
    );
    assert_eq!(
        store.entry_count(),
        1 + 99,
        "lazy walk fills in all 100 entries"
    );
    {
        let s = store.state.lock().unwrap();
        assert!(
            s.walker.is_none(),
            "walker should be exhausted after lazy walk"
        );
    }
    // Subsequent lookups are pure cache hits.
    assert!(store.entry("c/3").unwrap().is_some());
    assert!(store.entry("c/98").unwrap().is_some());
}

/// Without the jsonFirst archive comment the parser must fall back to a
/// full eager walk on open.
///
/// Validates that the archive-comment hint is the only signal activating
/// the lazy phase, since the parser does not guess from key shape.
#[test]
fn non_json_first_archive_walks_eagerly_at_open() {
    let mut owned: Vec<(String, Vec<u8>)> = Vec::new();
    owned.push(("zarr.json".to_string(), b"{}".to_vec()));
    for i in 0..99u32 {
        owned.push((format!("c/{i}"), b"x".to_vec()));
    }
    let spec: Vec<(&str, &[u8], &[u8], &[u8])> = owned
        .iter()
        .map(|(n, p)| (n.as_str(), p.as_slice(), b"".as_slice(), b"".as_slice()))
        .collect();
    let (data, _) = build_archive(&spec);
    let store = store_of(&data);

    assert_eq!(store.entry_count(), 100);
    let s = store.state.lock().unwrap();
    assert!(
        s.walker.is_none(),
        "non-jsonFirst archive must be fully walked at open time"
    );
}

/// Trust path activates after 5 well-formed entries with a constant LFH
/// extra length.
///
/// The 6th entry misreports its LFH `extra_len` field, claiming 99 bytes
/// of extras while having 0. If the parser still re-read the LFH for
/// entry 6 it would compute a data_off 99 bytes too far and either trip the
/// past-EOF guard or capture a wrong slice. With the trust path, parse uses
/// the observed K=0 from entries 1-5 and correctly resolves entry 6.
#[test]
fn trust_path_skips_lying_lfh_after_probe() {
    let names: Vec<String> = (0..6).map(|i| format!("k{i:02}")).collect();
    let payload = b"hello".as_slice();
    let mut spec: Vec<(&str, &[u8], &[u8], &[u8])> = Vec::new();
    for n in &names {
        spec.push((n.as_str(), payload, b"", b""));
    }
    let (mut data, data_offsets) = build_archive(&spec);
    // Patch entry 5's LFH `extra_len` field to lie. LFH layout before the
    // name: 4-byte signature + 22 bytes of fields + 2-byte name_len +
    // 2-byte extra_len, then the name. So extra_len lives at `lfh_off +
    // 28` and the LFH starts at `data_off - name.len() - lfh_extra.len() -
    // 30`.
    let lfh_off_5 = data_offsets[5] - names[5].len() - 30;
    assert_eq!(read_u32(&data, lfh_off_5), SIG_LFH);
    let extra_len_field = lfh_off_5 + 28;
    data[extra_len_field..extra_len_field + 2].copy_from_slice(&99u16.to_le_bytes());

    let map = parse(&data).expect("parse").entries;
    assert_eq!(map.len(), 6);
    for (i, n) in names.iter().enumerate() {
        let e = *map.get(n).expect("entry");
        assert_eq!(
            e.offset as usize, data_offsets[i],
            "entry {n} data offset (trust-path expected to ignore lying LFH)"
        );
        assert_eq!(e.size as usize, payload.len());
        assert_eq!(
            &data[e.offset as usize..e.offset as usize + e.size as usize],
            payload
        );
    }
}

/// The strict-fallback path, where LFH `extra_len` varies across entries,
/// the probe never reaches PROBE_THRESHOLD consecutive matches, and trust
/// mode never activates.
///
/// Every entry uses the per-entry LFH read, which produces correct data
/// offsets regardless of how the extras vary. This is the safety net for
/// archives written by tools that don't keep LFH extras constant.
#[test]
fn strict_fallback_handles_varying_lfh_extras() {
    // Six entries with alternating LFH extra blobs of length 0 and 4. CDFH
    // extras are all empty. With probe state reset on every mismatch,
    // trust mode never activates.
    let names: Vec<String> = (0..6).map(|i| format!("k{i:02}")).collect();
    let payload = b"data".as_slice();
    let extra4 = &[0xAAu8, 0xBB, 0xCC, 0xDD][..];
    let mut spec: Vec<(&str, &[u8], &[u8], &[u8])> = Vec::new();
    for (i, n) in names.iter().enumerate() {
        let lfh_extra: &[u8] = if i % 2 == 0 { b"" } else { extra4 };
        spec.push((n.as_str(), payload, lfh_extra, b""));
    }
    let (data, data_offsets) = build_archive(&spec);

    let map = parse(&data).expect("parse").entries;
    assert_eq!(map.len(), 6);
    for (i, n) in names.iter().enumerate() {
        let e = *map.get(n).expect("entry");
        assert_eq!(
            e.offset as usize, data_offsets[i],
            "entry {n} data offset (strict-fallback path)"
        );
        assert_eq!(e.size as usize, payload.len());
        assert_eq!(
            &data[e.offset as usize..e.offset as usize + e.size as usize],
            payload
        );
    }
}

/// A DEFLATE entry must inflate to the value the directory promises, while
/// a STORED entry in the same archive stays a borrow.
///
/// The deflated bytes come from `petunia_codec`'s own compressor stripped
/// of its zlib wrapper, so this pins the framing petunia expects.
#[test]
fn deflate_entries_inflate_and_stored_entries_still_borrow() {
    let plain = b"{\"zarr_format\":3,\"node_type\":\"group\"}".repeat(8);
    let zlib = petunia_codec::deflate::compress_zlib(&plain, 6);
    // Strip the 2-byte zlib header and 4-byte Adler-32 trailer: a ZIP
    // DEFLATE member is the raw stream.
    let raw = &zlib[2..zlib.len() - 4];
    let spec: Vec<(&str, &[u8], usize, u16, &[u8], &[u8])> = vec![
        ("zarr.json", raw, plain.len(), METHOD_DEFLATE, b"", b""),
        ("c/0", b"stored bytes", 12, METHOD_STORED, b"", b""),
    ];
    let (data, _) = build_archive_methods(&spec);
    let store = store_of(&data);

    let got = store
        .entry_bytes("zarr.json")
        .expect("read")
        .expect("present");
    assert_eq!(&*got, &plain[..], "DEFLATE entry must inflate to its value");
    assert!(
        matches!(got, Cow::Owned(_)),
        "inflating must own its output"
    );
    assert_eq!(
        store.entry("zarr.json").unwrap().expect("entry").size,
        plain.len() as u64
    );

    let stored = store.entry_bytes("c/0").expect("read").expect("present");
    assert_eq!(&*stored, b"stored bytes");
    assert!(
        matches!(stored, Cow::Borrowed(_)),
        "a STORED entry over a borrowing source must stay zero-copy"
    );
}

/// A value read whole is held to its CRC-32, through every way to read one;
/// a range of a stored one is lent as it is.
#[test]
fn a_value_that_does_not_match_its_crc_is_refused() {
    let plain = b"0123456789abcdef".repeat(40);
    let zlib = petunia_codec::deflate::compress_zlib(&plain, 6);
    let spec: Vec<(&str, &[u8], usize, u16, &[u8], &[u8])> = vec![
        ("zarr.json", b"{}", 2, METHOD_STORED, b"", b""),
        ("c/0", &plain, plain.len(), METHOD_STORED, b"", b""),
        ("c/1", &zlib[2..zlib.len() - 4], plain.len(), METHOD_DEFLATE, b"", b""),
    ];
    let (good, offsets) = build_archive_methods(&spec);
    let read = |store: &OzxStore, key: &str, range| {
        let mut got = Vec::new();
        store.read(key, range, &mut |b| { got.extend_from_slice(b); Ok(()) }).map(|_| got)
    };
    let whole = plain.len() as u64;
    // One bit of the payload, and the CRC-32 of the directory itself.
    for (key, payload) in [("c/0", offsets[1]), ("c/1", offsets[2])] {
        let name = (0..good.len()).rfind(|&i| good[i..].starts_with(key.as_bytes())).unwrap();
        for at in [payload + 5, name - 46 + 16] {
            let mut bad = good.clone();
            bad[at] ^= 0x10;
            let store = store_of(&bad);
            assert!(store.read_key(key).is_err(), "{key}, byte {at}");
            assert!(store.get(key).is_err());
            assert!(read(&store, key, None).is_err());
            assert!(read(&store, key, Some((0, whole))).is_err());
            assert!(store.read_key("zarr.json").is_ok(), "the other entries still read");
        }
    }
    let store = store_of(&good);
    for key in ["c/0", "c/1"] {
        assert_eq!(read(&store, key, None).unwrap(), plain);
        assert_eq!(read(&store, key, Some((0, whole))).unwrap(), plain);
        assert_eq!(read(&store, key, Some((3, 7))).unwrap(), plain[3..10]);
    }
    let mut bad = good.clone();
    bad[offsets[1] + 100] ^= 1;
    let store = store_of(&bad);
    assert_eq!(read(&store, "c/0", Some((0, 50))).unwrap(), plain[..50]);
    assert!(store.read_key("c/0").unwrap_err().to_string().contains("CRC-32"));
}

/// A DEFLATE member whose stream does not produce the length the directory
/// claims is a corrupt archive.
///
/// Reporting it beats handing the zarr layer a short chunk buffer, which
/// would surface as wrong pixels several layers away.
#[test]
fn a_deflate_entry_that_inflates_to_the_wrong_length_is_rejected() {
    let plain = b"0123456789".repeat(4);
    let zlib = petunia_codec::deflate::compress_zlib(&plain, 6);
    let raw = &zlib[2..zlib.len() - 4];
    // Claim one byte more than the stream actually produces.
    let spec: Vec<(&str, &[u8], usize, u16, &[u8], &[u8])> =
        vec![("zarr.json", raw, plain.len() + 1, METHOD_DEFLATE, b"", b"")];
    let (data, _) = build_archive_methods(&spec);
    let store = store_of(&data);
    let err = store.entry_bytes("zarr.json").expect_err("length mismatch");
    assert!(
        err.to_string().contains("inflated to"),
        "expected a length-mismatch report, got: {err}"
    );
}

/// An unknown compression method is refused by name rather than silently
/// treated as STORED. Method 12 (bzip2) and 93 (zstd) are real things a
/// zip tool can emit, and reading their bytes as pixels would be garbage.
#[test]
fn an_unsupported_compression_method_is_named_in_the_error() {
    let spec: Vec<(&str, &[u8], usize, u16, &[u8], &[u8])> =
        vec![("zarr.json", b"junk", 4, 93, b"", b"")];
    let (data, _) = build_archive_methods(&spec);
    let Err(err) = parse(&data) else {
        panic!("method 93 must not be read as STORED");
    };
    assert!(err.contains("method 93"), "got: {err}");
}

/// A truncated or otherwise non-ZIP source must error rather than panic.
/// The backwards EOCD scan indexes a buffer and is the obvious place to
/// get that wrong.
#[test]
fn malformed_archives_error_rather_than_panic() {
    assert!(parse(b"").is_err());
    assert!(parse(b"PK").is_err());
    assert!(parse(&[0u8; 64]).is_err());
    // A valid archive with its EOCD's CD offset pointing past EOF.
    let (mut data, _) = build_archive(&[("zarr.json", b"{}", b"", b"")]);
    let eocd = data.len() - EOCD_FIXED_LEN;
    data[eocd + 16..eocd + 20].copy_from_slice(&0xFFFF_FFF0u32.to_le_bytes());
    assert!(parse(&data).is_err());
}

/// An archive comment longer than the first tail probe pushes the EOCD out
/// of that window, and the parser must widen its search rather than report
/// a valid archive as headerless.
///
/// The comment is padded JSON that still carries the `jsonFirst` hint, so
/// this also pins that the hint survives the wider read.
#[test]
fn a_comment_longer_than_the_first_tail_probe_still_finds_the_eocd() {
    let pad = "p".repeat(EOCD_PROBE_LEN * 2);
    let comment = format!(
        r#"{{"ome":{{"version":"0.5","zipFile":{{"centralDirectory":{{"jsonFirst":true}}}}}},"pad":"{pad}"}}"#
    );
    assert!(
        comment.len() > EOCD_PROBE_LEN,
        "comment must clear the probe"
    );
    assert!(comment.len() < 65_535, "comment must fit the 16-bit field");
    let (data, offsets) = build_archive_with_comment(
        &[("zarr.json", b"{}", b"", b""), ("c/0", b"chunk", b"", b"")],
        comment.as_bytes(),
    );
    let state = parse(&data).expect("parse past a long comment");
    // jsonFirst was read, so only the metadata entry resolved eagerly.
    assert_eq!(state.entries.len(), 1);
    assert_eq!(
        state.entries.get("zarr.json").expect("entry").offset as usize,
        offsets[0]
    );
}

/// The central-directory window is refilled as the walk advances, so an
/// archive whose directory is larger than one window must parse the same as
/// one that fits.
///
/// Shrinking the window is not possible from a test, so this goes the
/// other way, with enough entries that the directory crosses
/// [`CD_WINDOW`].
#[test]
fn a_central_directory_larger_than_one_window_walks_completely() {
    // ~64 bytes of CDFH per entry, so 8192 entries is ~0.5 MiB of CD -
    // two windows and a bit.
    let count = 8192usize;
    let owned: Vec<String> = (0..count).map(|i| format!("c/{i:06}")).collect();
    let spec: Vec<(&str, &[u8], &[u8], &[u8])> = owned
        .iter()
        .map(|n| (n.as_str(), b"xy".as_slice(), b"".as_slice(), b"".as_slice()))
        .collect();
    let (data, data_offsets) = build_archive(&spec);
    assert!(
        data.len() > CD_WINDOW,
        "fixture must be big enough to cross a window"
    );
    let map = parse(&data).expect("parse").entries;
    assert_eq!(map.len(), count);
    for (i, n) in owned.iter().enumerate() {
        assert_eq!(map.get(n).expect("entry").offset as usize, data_offsets[i]);
    }
}

/// Round-trip a real `.ozx` from the directory `PETUNIA_TEST_DATA` names,
/// skipping when the variable is unset or the file is missing.
#[test]
fn opens_fixture_if_present() {
    let Some(dir) = std::env::var_os("PETUNIA_TEST_DATA") else { return };
    let path = std::path::Path::new(&dir).join("ome-ozx/test_001.ozx");
    if !path.exists() {
        return;
    }
    let store = OzxStore::open(&path).expect("open ozx");
    assert!(store.entry_count() > 0);
    // Per RFC, the root zarr.json must be present.
    let root_meta = store
        .entry_bytes("zarr.json")
        .expect("read root zarr.json")
        .expect("root zarr.json entry");
    assert!(root_meta.starts_with(b"{"));
    // A STORED entry over a mapping must not be copied; over the file it
    // is read.
    assert!(matches!(root_meta, Cow::Owned(_)), "a local file is read, not lent");
    let mapped = petunia_core::MmapSource::open(&path).expect("map ozx");
    let mapped = OzxStore::from_source(Arc::new(mapped)).expect("open mapped ozx");
    assert!(
        matches!(mapped.entry_bytes("zarr.json"), Ok(Some(Cow::Borrowed(_)))),
        "a STORED entry over a mapping must stay zero-copy"
    );
    // And per `jsonFirst`, it should appear before any chunk entry -
    // entry_count() doesn't expose that directly, but the entry must parse
    // as JSON.
    let _: serde_json::Value =
        serde_json::from_slice(&root_meta).expect("root zarr.json is JSON");
}
