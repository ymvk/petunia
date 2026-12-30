// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The in-house zarr layer against the general one, on every array of the
//! test stores. Random regions read on one thread and on four give the same
//! bytes.
//!
//! Stores are found below `$PETUNIA_TEST_DATA/ome-zarr` and under each path of
//! `$PETUNIA_ZARR_ORACLE_DIRS` (separated by `:`); the test passes vacuously
//! when neither is set.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use zarrs::array::{Array as ZArray, ArraySubset};
use zarrs::filesystem::FilesystemStore;

/// Accept a byte order on the one-byte v2 data types.
///
/// A one-byte type has no byte order, so `>u1` and `<u1` mean `|u1`. Some
/// writers put their platform's order on every type, one-byte ones included,
/// and real stores carry those spellings. The zarr layer knows a one-byte type
/// only as `|u1` or `|i1`, so the other spellings join its names, once per
/// process.
fn accept_one_byte_orders() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        use zarrs::array::data_type::{Int8DataType, UInt8DataType};
        use zarrs::plugin::ExtensionAliasesV2;
        UInt8DataType::aliases_v2_mut().aliases_str.extend([">u1".into(), "<u1".into()]);
        Int8DataType::aliases_v2_mut().aliases_str.extend([">i1".into(), "<i1".into()]);
    });
}

/// Every directory below `root` holding a `zarr.json` of an array or a
/// `.zarray`, with the store root it is under (the top `*.zarr` directory).
fn arrays(root: &Path, out: &mut Vec<(PathBuf, String)>) {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            let name = e.file_name();
            let is_array = name == ".zarray"
                || (name == "zarr.json"
                    && std::fs::read_to_string(&p).is_ok_and(|s| s.contains("\"node_type\"") && s.contains("\"array\"")));
            if is_array {
                let array_dir = p.parent().unwrap().to_path_buf();
                // The store root: the outermost ancestor below `root` named *.zarr, or `root`.
                let mut store = root.to_path_buf();
                for anc in array_dir.ancestors() {
                    if anc == root {
                        break;
                    }
                    if anc.extension().is_some_and(|x| x == "zarr") {
                        store = anc.to_path_buf();
                    }
                }
                let rel = array_dir.strip_prefix(&store).unwrap().to_string_lossy().replace('\\', "/");
                out.push((store, rel));
            }
        }
    }
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        if n == 0 { 0 } else { self.0 % n }
    }
}

#[test]
fn region_reads_match_the_general_layer() {
    accept_one_byte_orders();
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(d) = std::env::var_os("PETUNIA_TEST_DATA") {
        roots.push(PathBuf::from(d).join("ome-zarr"));
    }
    if let Some(dirs) = std::env::var_os("PETUNIA_ZARR_ORACLE_DIRS") {
        roots.extend(std::env::split_paths(&dirs));
    }
    let mut found = Vec::new();
    for r in &roots {
        arrays(r, &mut found);
    }
    let mut checked = 0;
    for (store_root, rel) in found {
        let zstore = Arc::new(FilesystemStore::new(&store_root).unwrap());
        let zpath = format!("/{rel}");
        let Ok(z) = ZArray::open(zstore, &zpath) else {
            continue;
        };
        let ours = match petunia_zarr::Array::open(Arc::new(petunia_zarr::DirStore::new(&store_root)), &rel) {
            Ok(a) => a,
            Err(e) => panic!("{}/{rel}: opens in the general layer but not ours: {e}", store_root.display()),
        };
        let shape = z.shape().to_vec();
        assert_eq!(ours.meta().shape, shape, "{rel}");
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ shape.iter().sum::<u64>());
        let chunk = ours.meta().read_chunk_shape().to_vec();
        for round in 0..12 {
            // Whole chunks on even rounds, any region on odd ones; never more than ~4 Mi elements.
            let mut start = Vec::new();
            let mut size = Vec::new();
            for (a, &n) in shape.iter().enumerate() {
                let cap = if a + 2 >= shape.len() { 2048 } else { 3 };
                let (s, w) = if round % 2 == 0 {
                    let c = chunk[a].min(n.max(1));
                    let i = rng.below(n.div_ceil(c.max(1)));
                    let s = i * c;
                    (s, (c * (1 + rng.below(2))).min(n - s).min(cap.max(c)))
                } else {
                    let s = rng.below(n);
                    (s, (1 + rng.below((n - s).min(cap))).min(n - s))
                };
                start.push(s);
                size.push(w);
            }
            let subset = ArraySubset::new_with_start_shape(start.clone(), size.clone()).unwrap();
            let want = z.retrieve_array_subset_opt::<zarrs::array::ArrayBytes<'static>>(&subset, &zarrs::array::CodecOptions::default())
                .unwrap()
                .into_fixed()
                .unwrap()
                .into_owned();
            for threads in [1, 4] {
                let got = ours.read(&start, &size, threads).unwrap();
                assert!(got == want, "{}/{rel} {start:?}+{size:?} on {threads} threads differs", store_root.display());
            }
            checked += 1;
        }
    }
    assert!(roots.is_empty() || checked > 0 || !roots.iter().any(|r| r.exists()), "no zarr array was found to check");
}
