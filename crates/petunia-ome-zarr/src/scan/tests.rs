// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use super::*;
use petunia_core::{DimensionOrder};
use super::level::{AxisLayout, dimension_order, plane_at_depth};

mod axis_tests {
    use super::{dimension_order, is_indexable_axis, plane_at_depth, AxisLayout, DimensionOrder};

    /// A level half as deep holds two of the image's planes in each of its
    /// own, and a level as deep as the image is read at the index asked for.
    #[test]
    fn a_plane_maps_to_the_level_plane_at_its_depth() {
        assert_eq!(plane_at_depth(157, 314, 314), 157);
        assert_eq!([0, 1, 156, 157, 313].map(|z| plane_at_depth(z, 157, 314)), [0, 0, 78, 78, 156]);
        // A depth that does not divide evenly still lands inside the level.
        assert_eq!(plane_at_depth(9, 3, 10), 2);
        assert_eq!(plane_at_depth(u32::MAX - 1, u32::MAX / 2, u32::MAX), u32::MAX / 2 - 1);
    }

    /// Build a layout from an axis name list, the way [`Level::open`] does.
    fn layout(names: &[&str]) -> AxisLayout {
        let mut l = AxisLayout {
            t_pos: None,
            c_pos: None,
            z_pos: None,
            y_pos: 0,
            x_pos: 0,
            size_c: 1,
            size_z: 1,
            size_t: 1,
            shape: vec![1; names.len()],
            axis_names: names.iter().map(|s| s.to_string()).collect(),
        };
        for (i, n) in names.iter().enumerate() {
            match *n {
                "t" => l.t_pos = Some(i),
                "c" => l.c_pos = Some(i),
                "z" => l.z_pos = Some(i),
                "y" => l.y_pos = i,
                "x" => l.x_pos = i,
                _ => {}
            }
        }
        l
    }

    /// The canonical NGFF store is `t, c, z, y, x`, which is C-ordered, so x
    /// varies fastest and t slowest.
    ///
    /// [`DimensionOrder`] lists fastest first, making that `XYZCT`. This reader
    /// reported `XYCZT` for it, and for every other axis list too.
    #[test]
    fn tczyx_is_xyzct_because_the_list_reads_back_to_front() {
        assert_eq!(dimension_order(&layout(&["t", "c", "z", "y", "x"])), DimensionOrder::XYZCT);
    }

    /// Swapping c and z in the store swaps them in the reported order.
    #[test]
    fn tzcyx_is_xycz_t() {
        assert_eq!(dimension_order(&layout(&["t", "z", "c", "y", "x"])), DimensionOrder::XYCZT);
    }

    /// An undeclared axis has extent 1 and cannot affect a read, so it sorts
    /// after every declared one rather than being given a made-up position.
    #[test]
    fn undeclared_axes_sort_after_the_declared_ones() {
        // Only c is declared, so it is fastest; z then t fill in behind it.
        assert_eq!(dimension_order(&layout(&["c", "y", "x"])), DimensionOrder::XYCZT);
        // Nothing declared at all: the fallback order, not a coin flip.
        assert_eq!(dimension_order(&layout(&["y", "x"])), DimensionOrder::XYZCT);
    }

    #[test]
    fn the_five_ngff_axis_names_are_indexable_in_either_case() {
        for n in ["t", "T", "c", "C", "z", "Z", "y", "Y", "x", "X"] {
            assert!(is_indexable_axis(n), "{n} should be indexable");
        }
        for n in ["b", "channel", "angle", "rotation", ""] {
            assert!(!is_indexable_axis(n), "{n} should not be indexable");
        }
    }
}

mod resolution_tests {
    use super::PhysicalAxis;

    fn axis(unit: Option<&str>, scale: f64) -> PhysicalAxis {
        PhysicalAxis {
            name: "x".into(),
            axis_type: Some("space".into()),
            unit: unit.map(|s| s.to_string()),
            scale: Some(scale),
            translation: Some(0.0),
        }
    }

    /// The other half of "absent stays absent", where a unit alone is not
    /// enough.
    ///
    /// A chain this reader cannot reduce, here an `affine` standing in for a
    /// rotation or a 0.6 `byDimension`, leaves `scale` `None`, and a declared
    /// `micrometer` must not conjure a size out of it.
    #[test]
    fn an_irreducible_chain_has_no_physical_size_even_with_a_unit() {
        let a = PhysicalAxis {
            name: "x".into(),
            axis_type: Some("space".into()),
            unit: Some("micrometer".into()),
            scale: None,
            translation: None,
        };
        assert_eq!(a.scale_um(), None);
        assert_eq!(a.translation_um(), None);
    }

    /// A space axis with no unit has a dimensionless scale, conventionally
    /// the relative downsample ratio, so level 0 is 1.0. It must yield no
    /// physical size at all.
    ///
    /// Reading it as micrometers reports exactly 1.0 um/px for a slide that
    /// says nothing whatever about its physical size, and unlike an absent
    /// pixel size a fabricated one lets an mpp target succeed and hand back
    /// tiles at a meaningless resolution.
    #[test]
    fn unitless_space_axis_has_no_physical_size() {
        assert_eq!(axis(None, 1.0).scale_um(), None);
        assert_eq!(axis(None, 4.0).scale_um(), None);
        // Some writers emit the literal placeholder "unit", meaning arbitrary.
        assert_eq!(axis(Some("unit"), 1.0).scale_um(), None);
    }

    /// A declared unit is honoured, and 1.0 um/px is a legitimate value when
    /// the file says so. The test above turns on the *absent* unit rather than
    /// on the number 1.0.
    #[test]
    fn declared_units_convert_to_micrometers() {
        assert_eq!(axis(Some("micrometer"), 1.0).scale_um(), Some(1.0));
        assert_eq!(axis(Some("micrometer"), 0.25).scale_um(), Some(0.25));
        assert_eq!(axis(Some("nanometer"), 250.0).scale_um(), Some(0.25));
        assert_eq!(axis(Some("millimeter"), 0.00025).scale_um(), Some(0.25));
    }
}

mod byte_order_tests {
    use super::Scan;
    use petunia_core::Region;

    /// A one-byte type written with a byte order (`>u1`, as some writers put
    /// on every type) is `|u1`, so the store opens and reads its bytes.
    #[test]
    fn a_one_byte_type_with_a_byte_order_reads() {
        let root = std::env::temp_dir().join(format!("petunia-u1-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("0")).unwrap();
        let write = |name: &str, bytes: &[u8]| std::fs::write(root.join(name), bytes).unwrap();
        write(".zgroup", br#"{"zarr_format":2}"#);
        write(
            ".zattrs",
            br#"{"multiscales":[{"version":"0.4","axes":[{"name":"y","type":"space"},{"name":"x","type":"space"}],
                "datasets":[{"path":"0","coordinateTransformations":[{"type":"scale","scale":[1,1]}]}]}]}"#,
        );
        write(
            "0/.zarray",
            br#"{"zarr_format":2,"shape":[2,3],"chunks":[2,3],"dtype":">u1","compressor":null,
                "fill_value":0,"order":"C","filters":null}"#,
        );
        write("0/0.0", &[1, 2, 3, 4, 5, 6]);
        let scan = Scan::open(&root).expect("a >u1 store opens").to_scan();
        let img = scan.default_image().expect("one image");
        let px = img.read(Region::all()).expect("reads");
        assert_eq!(px.as_slice(), &[1, 2, 3, 4, 5, 6]);
        let _ = std::fs::remove_dir_all(&root);
    }
}


/// Needs the writer to make its stores, so it runs with `--features write`.
#[cfg(all(test, feature = "write"))]
mod lent_read_tests {
    use super::{ChunkCacheMode, ChunkCacheOptions, Scan};
    use crate::write::{write_ome_zarr, write_ozx, Codec, EncodeOptions, MultiscaleOptions};
    use petunia_core::{Array, ChannelStorage, Region, SampleType};

    /// Three 16-bit channels of `h x w` whose samples differ everywhere, with
    /// one 16 x 16 block of channel 1 at the fill value, so a sharded store
    /// leaves that inner chunk unstored.
    fn image(h: u32, w: u32) -> Array {
        let mut data = Vec::with_capacity(3 * h as usize * w as usize * 2);
        for c in 0..3u32 {
            for y in 0..h {
                for x in 0..w {
                    let blank = c == 1 && (16..32).contains(&y) && (32..48).contains(&x);
                    let v = if blank { 0 } else { (c * 7919 + y * 131 + x * 3 + 1) as u16 };
                    data.extend_from_slice(&v.to_ne_bytes());
                }
            }
        }
        Array::from_raw(data, [1, 1, h, w, 3], ChannelStorage::Planar, SampleType::U16).unwrap()
    }

    /// Every chunk-aligned tile, the edge tiles cut short, a region inside one
    /// chunk and one across chunks, read through the lent path, against the
    /// same reads through a chunk cache, which reads the general way.
    fn reads_match_the_general_way(path: &std::path::Path, tile: u32, (h, w): (u32, u32)) {
        let lent = Scan::open(path).unwrap().to_scan();
        let cached = Scan::open(path)
            .unwrap()
            .with_chunk_cache(ChunkCacheOptions { mode: ChunkCacheMode::Decoded, capacity_bytes_per_level: 1 << 24 })
            .to_scan();
        let (lent, cached) = (lent.default_image().unwrap(), cached.default_image().unwrap());
        // Parts of chunks, inside one and across several, which take the lent
        // way for chunks read in part, then whole tiles.
        let mut regions = vec![
            Region::bbox(3, 5, 20, 9),
            Region::bbox(10, 10, tile + 7, tile + 3),
            Region::bbox(5, 7, 3 * tile, 2 * tile + 1),
            Region::bbox(tile + 1, 1, 3, h - 2),
            Region::bbox(0, 0, w, h - 1),
        ];
        for y in (0..h).step_by(tile as usize) {
            for x in (0..w).step_by(tile as usize) {
                regions.push(Region::bbox(x, y, tile.min(w - x), tile.min(h - y)));
            }
        }
        // A stack of channel chunks takes the lent way on one thread, as a
        // walk's tile reads have, and on several when it is small, as these are.
        for threads in [1, 2, 4] {
            for region in &regions {
                let a = petunia_core::concurrency::pin(threads, || lent.read(*region)).unwrap();
                let b = cached.read(*region).unwrap();
                assert_eq!(a.as_slice(), b.as_slice(), "{} {region:?} on {threads} threads", path.display());
            }
        }
    }

    /// A store holds little-endian samples and an image those of the machine,
    /// on every way in and out. Those are the whole-image and the streaming
    /// writer, with the levels they make, and the reads by plane, by pixel and
    /// into a buffer of the caller's.
    #[test]
    fn samples_are_stored_little_endian_and_read_as_the_machine_has_them() {
        use crate::write::{write_ome_zarr_rebuild_streaming, DownsampleMethod, OmeMeta, StreamShape};
        let (h, w) = (4u32, 6u32);
        let value = |c: u32, y: u32, x: u32| (0x0102 + c * 0x1001 + y * 0x0210 + x * 0x0102) as u16;
        let samples: Vec<u16> = (0..3).flat_map(|c| (0..h).flat_map(move |y| (0..w).map(move |x| value(c, y, x)))).collect();
        let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let img = Array::from_raw(bytes.clone(), [1, 1, h, w, 3], ChannelStorage::Planar, SampleType::U16).unwrap();
        let dir = std::env::temp_dir().join(format!("petunia-order-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let opts = EncodeOptions { chunk_shape: Some(vec![h as u64, w as u64]), codec: Codec::None, ..Default::default() };
        let (whole, streamed) = (dir.join("whole.ome.zarr"), dir.join("streamed.ome.zarr"));
        // Miri hands out byte buffers that no wider sample is aligned in,
        // which a change of layout casts, so nothing changes layout there.
        let aligned = !cfg!(miri);
        let img = if aligned { img.to_layout(ChannelStorage::Interleaved) } else { img };
        let levels = MultiscaleOptions { method: Some(DownsampleMethod::Point), ..MultiscaleOptions::pyramid(1 + u32::from(aligned)) };
        write_ome_zarr(&whole, &img, &opts, &levels).unwrap();
        let plane = (h * w * 2) as usize;
        write_ome_zarr_rebuild_streaming(
            &streamed,
            &StreamShape { timepoints: 1, channels: 3, depth: 1, height: h, width: w, sample_type: SampleType::U16 },
            2,
            (2, 2),
            DownsampleMethod::Point,
            |_, _, c: (u32, u32), _, _, _| Ok(bytes[c.0 as usize * plane..c.1 as usize * plane].to_vec()),
            &opts,
            &OmeMeta::default(),
            1,
        )
        .unwrap();
        for path in [&whole, &streamed] {
            let what = path.display();
            let stored: Vec<u8> = (0..3).flat_map(|c| std::fs::read(path.join(format!("0/c/{c}/0/0"))).unwrap()).collect();
            assert_eq!(stored, samples.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), "{what}");
            let scan = Scan::open(path).unwrap().to_scan();
            let got = scan.default_image().unwrap();
            let numbers = |bytes: &[u8]| -> Vec<u16> { bytes.as_chunks::<2>().0.iter().map(|s| u16::from_ne_bytes(*s)).collect() };
            assert_eq!(numbers(got.read(Region::bbox(0, 0, w, h).planar()).unwrap().as_slice()), samples, "{what}");
            if aligned {
                let by_pixel: Vec<u16> = (0..h).flat_map(|y| (0..w).flat_map(move |x| (0..3).map(move |c| value(c, y, x)))).collect();
                assert_eq!(numbers(got.read(Region::bbox(0, 0, w, h).interleaved()).unwrap().as_slice()), by_pixel, "{what}");
            }
            let mut lent = vec![0u8; bytes.len()];
            got.read_into(Region::bbox(0, 0, w, h).planar(), &mut lent).unwrap();
            assert_eq!(numbers(&lent), samples, "{what}");
            if got.level_count() == 1 {
                continue;
            }
            // The second level holds every other sample of every other row.
            let half: Vec<u16> = (0..3).flat_map(|c| (0..h / 2).flat_map(move |y| (0..w / 2).map(move |x| value(c, 2 * y, 2 * x)))).collect();
            let level = got.read(Region::bbox(0, 0, w, h).level(1).planar()).unwrap();
            assert_eq!(numbers(level.as_slice()), half, "{what}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A store that declares x before y reads as the image it describes: the
    /// array's first in-plane axis runs across, so the picture is the stored
    /// one transposed. Made here by swapping the two axes' names in a store
    /// the writer made.
    #[test]
    fn a_store_with_x_before_y_is_read_transposed() {
        let (h, w) = (40u32, 56u32);
        let img = image(h, w);
        let dir = std::env::temp_dir().join(format!("petunia-xy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("xy.ome.zarr");
        let opts = EncodeOptions { chunk_shape: Some(vec![16, 16]), codec: Codec::Zstd { level: 1 }, ..Default::default() };
        write_ome_zarr(&path, &img, &opts, &MultiscaleOptions::pyramid(1)).unwrap();
        let meta = path.join("zarr.json");
        let text = std::fs::read_to_string(&meta).unwrap();
        let mut swapped = text.clone();
        for sep in ["\":\"", "\": \""] {
            let name = |n: &str| format!("\"name{sep}{n}\"");
            swapped = swapped.replace(&name("y"), &name("@")).replace(&name("x"), &name("y")).replace(&name("@"), &name("x"));
        }
        assert_ne!(swapped, text, "the axes were found and renamed");
        std::fs::write(&meta, swapped).unwrap();

        let scan = Scan::open(&path).unwrap().to_scan();
        let got = scan.default_image().unwrap();
        // The stored array is h x w as (x, y), so the image is h wide and w high.
        assert_eq!(got.level_dimensions(0), Some((h, w)));
        let px = |a: &Array, c: u32, y: u32, x: u32, wd: u32, hg: u32| {
            let i = ((c * hg + y) * wd + x) as usize * 2;
            u16::from_ne_bytes([a.as_slice()[i], a.as_slice()[i + 1]])
        };
        for (rx, ry, rw, rh) in [(0u32, 0u32, h, w), (3, 5, 20, 31), (17, 16, 16, 16)] {
            let part = got.read(Region::bbox(rx, ry, rw, rh).planar()).unwrap();
            assert_eq!((part.width(), part.height()), (rw, rh));
            for c in 0..3 {
                for y in 0..rh {
                    for x in 0..rw {
                        // Image (x, y) is the stored array's (row x, column y).
                        assert_eq!(px(&part, c, y, x, rw, rh), px(&img, c, rx + x, ry + y, w, h), "c {c} y {y} x {x}");
                    }
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn chunk_and_inner_chunk_reads_match_the_general_way() {
        let (h, w) = (72, 88);
        let img = image(h, w);
        let dir = std::env::temp_dir().join(format!("petunia-lent-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let plain = EncodeOptions { chunk_shape: Some(vec![16, 16]), codec: Codec::Zstd { level: 1 }, ..Default::default() };
        let sharded = EncodeOptions { inner_chunk_shape: Some(vec![16, 16]), chunk_shape: Some(vec![32, 64]), ..plain.clone() };
        // Shards that hold every channel's inner chunks, so a tile's stack is
        // in one shard.
        let channels = EncodeOptions {
            inner_chunk_shape: Some(vec![1, 16, 16]),
            chunk_shape: Some(vec![3, 32, 64]),
            ..plain.clone()
        };
        let one = MultiscaleOptions::pyramid(1);
        write_ome_zarr(&dir.join("plain.ome.zarr"), &img, &plain, &one).unwrap();
        let blosc = EncodeOptions {
            codec: Codec::Blosc {
                cname: crate::write::BloscCompressor::LZ4,
                clevel: 5u8.try_into().unwrap(),
                shuffle: crate::write::BloscShuffleMode::Shuffle,
            },
            ..plain.clone()
        };
        write_ome_zarr(&dir.join("blosc.ome.zarr"), &img, &blosc, &one).unwrap();
        write_ome_zarr(&dir.join("raw.ome.zarr"), &img, &EncodeOptions { codec: Codec::None, ..plain.clone() }, &one).unwrap();
        write_ome_zarr(&dir.join("sharded.ome.zarr"), &img, &sharded, &one).unwrap();
        write_ozx(&dir.join("sharded.ozx"), &img, &sharded, &one).unwrap();
        write_ome_zarr(&dir.join("channels.ome.zarr"), &img, &channels, &one).unwrap();
        write_ozx(&dir.join("channels.ozx"), &img, &channels, &one).unwrap();
        for name in [
            "plain.ome.zarr",
            "blosc.ome.zarr",
            "raw.ome.zarr",
            "sharded.ome.zarr",
            "sharded.ozx",
            "channels.ome.zarr",
            "channels.ozx",
        ] {
            reads_match_the_general_way(&dir.join(name), 16, (h, w));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

mod label_tests {
    use super::*;

    /// Write a store of an 8 x 8 image and of the labels `names`, each of the
    /// same shape. `nuclei` and `tissue` are whole, `cells` names an array
    /// that is not there, `vessels` has one of a type that cannot be read, and
    /// `ducts` is listed and has no metadata at all.
    fn store(dir: &Path, names: &[&str]) {
        let put = |at: &str, doc: serde_json::Value| {
            std::fs::create_dir_all(dir.join(at)).unwrap();
            std::fs::write(dir.join(at).join("zarr.json"), doc.to_string()).unwrap();
        };
        let image = |at: &str, data_type: Option<&str>| {
            let axis = |name: &str| serde_json::json!({"name": name, "type": "space"});
            let level = serde_json::json!({"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1]}]});
            put(at, serde_json::json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {
                "version": "0.5", "multiscales": [{"axes": [axis("y"), axis("x")], "datasets": [level]}],
            }}}));
            if let Some(data_type) = data_type {
                put(format!("{at}/0").trim_start_matches('/'), serde_json::json!({
                    "zarr_format": 3, "node_type": "array", "shape": [8, 8], "data_type": data_type,
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
                    "chunk_key_encoding": {"name": "default"}, "fill_value": 3, "codecs": [{"name": "bytes"}],
                }));
            }
        };
        image("", Some("uint8"));
        put("labels", serde_json::json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {"version": "0.5", "labels": names}}}));
        for name in names {
            let at = format!("labels/{name}");
            match *name {
                "cells" => image(&at, None),
                "vessels" => image(&at, Some("complex64")),
                "ducts" => {}
                _ => image(&at, Some("uint8")),
            }
        }
    }

    #[test]
    fn a_label_that_does_not_open_costs_only_itself() {
        let dir = std::env::temp_dir().join(format!("petunia-bad-labels-{}", std::process::id()));
        store(&dir, &["nuclei", "cells", "vessels", "ducts", "tissue"]);
        let scan = Scan::open(&dir).unwrap();
        let held: Vec<&str> = scan.labels().iter().map(|l| l.path.as_str()).collect();
        assert_eq!(held, ["labels/nuclei", "labels/tissue"]);
        let handle = scan.to_scan();
        let notes: Vec<&str> = handle.notes().iter().map(|n| n.message.as_str()).collect();
        assert_eq!(notes.len(), 3, "{notes:?}");
        for name in ["cells", "vessels", "ducts"] {
            let said = format!("Label `labels/{name}` was left out: ");
            assert!(notes.iter().any(|n| n.starts_with(&said)), "{name}: {notes:?}");
        }
        assert_eq!(handle.image(0).unwrap().level_count(), 1);

        // An image that does not open still fails the open, with its reason.
        std::fs::remove_dir_all(dir.join("0")).unwrap();
        assert!(Scan::open(&dir).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Write a store whose image has pixels of 0.25 um, with a mask `nuclei`
    /// at half its resolution and a mask `tissue` whose axes have no unit.
    #[cfg(feature = "write")]
    fn store_of_scaled_labels(dir: &Path) {
        let put = |at: &str, doc: serde_json::Value| {
            std::fs::create_dir_all(dir.join(at)).unwrap();
            std::fs::write(dir.join(at).join("zarr.json"), doc.to_string()).unwrap();
        };
        let image = |at: &str, unit: Option<&str>, scale: f64, side: u32, data_type: &str| {
            let axis = |name: &str| match unit {
                Some(unit) => serde_json::json!({"name": name, "type": "space", "unit": unit}),
                None => serde_json::json!({"name": name, "type": "space"}),
            };
            let level = serde_json::json!({"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [scale, scale]}]});
            let mut ome = serde_json::json!({"version": "0.5", "multiscales": [{"axes": [axis("y"), axis("x")], "datasets": [level]}]});
            if at.starts_with("labels/") {
                ome["image-label"] = serde_json::json!({"source": {"image": "../../"}});
            }
            put(at, serde_json::json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": ome}}));
            put(format!("{at}/0").trim_start_matches('/'), serde_json::json!({
                "zarr_format": 3, "node_type": "array", "shape": [side, side], "data_type": data_type,
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [side, side]}},
                "chunk_key_encoding": {"name": "default"}, "fill_value": 3, "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            }));
        };
        image("", Some("micrometer"), 0.25, 8, "uint8");
        put("labels", serde_json::json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {"version": "0.5", "labels": ["nuclei", "tissue"]}}}));
        image("labels/nuclei", Some("micrometer"), 0.5, 4, "uint16");
        image("labels/tissue", None, 1.0, 8, "uint16");
    }

    /// The units of the space axes and the scale of the finest level, as a
    /// group's own document states them.
    #[cfg(feature = "write")]
    fn stated_scale(group: &Path) -> (Vec<Option<String>>, Vec<f64>) {
        let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(group.join("zarr.json")).unwrap()).unwrap();
        let multiscale = &doc["attributes"]["ome"]["multiscales"][0];
        let units = multiscale["axes"].as_array().unwrap().iter().map(|a| a["unit"].as_str().map(str::to_string)).collect();
        let scale = multiscale["datasets"][0]["coordinateTransformations"][0]["scale"].as_array().unwrap();
        (units, scale.iter().map(|v| v.as_f64().unwrap()).collect())
    }

    /// A mask keeps its own pixel size when its store is written out again.
    /// The specification gives a label image its own `multiscales`, whose
    /// `coordinateTransformations` say how large its pixels are, so the copy
    /// must state what the source states for that mask and not what it states
    /// for the image the mask belongs to.
    #[cfg(feature = "write")]
    #[test]
    fn a_converted_label_keeps_its_own_pixel_size() {
        use crate::write::{OmeZarrWriter, ZarrTarget};
        use petunia_core::Writer;

        let dir = std::env::temp_dir().join(format!("petunia-scaled-labels-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (src, dst) = (dir.join("src.ome.zarr"), dir.join("dst.ome.zarr"));
        store_of_scaled_labels(&src);
        let scan = Scan::open(&src).unwrap();
        assert_eq!(scan.labels().len(), 2, "{:?}", scan.to_scan().notes());

        let specs = scan.label_specs();
        OmeZarrWriter::new(ZarrTarget::OmeZarr)
            .with_labels(specs.clone())
            .write(&scan.to_scan(), &dst, &petunia_core::WriteOptions::default())
            .unwrap();
        for group in ["", "labels/nuclei", "labels/tissue"] {
            assert_eq!(stated_scale(&dst.join(group)), stated_scale(&src.join(group)), "group {group:?}");
        }

        // What the reader hands on for each mask is the mask's own size, and
        // the rest of the store's metadata still answers for a mask.
        let sizes: Vec<_> = specs.iter().map(|s| (s.name.as_str(), s.source.metadata().mpp_x(), s.source.metadata().mpp_y())).collect();
        assert_eq!(sizes, [("nuclei", Some(0.5), Some(0.5)), ("tissue", None, None)]);
        assert_eq!(scan.to_scan().metadata().mpp_x(), Some(0.25));
        assert_eq!(specs[0].source.metadata().vendor(), Some("ome-zarr"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A store opens through a link to it, and with a label and an array
    /// that are links to where they are kept.
    #[cfg(unix)]
    #[test]
    fn a_store_behind_links_opens() {
        use std::os::unix::fs::symlink;

        let dir = std::env::temp_dir().join(format!("petunia-linked-store-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let kept = dir.join("kept.ome.zarr");
        store(&kept, &["nuclei"]);
        std::fs::create_dir_all(kept.join("0/c/0")).unwrap();
        std::fs::write(kept.join("0/c/0/0"), [9u8; 64]).unwrap();
        // The array and the label move out of the store, which keeps links
        // to them, and the store is opened by a link of its own.
        std::fs::rename(kept.join("0"), dir.join("array")).unwrap();
        std::fs::rename(kept.join("labels/nuclei"), dir.join("mask")).unwrap();
        symlink(dir.join("array"), kept.join("0")).unwrap();
        symlink("../../mask", kept.join("labels/nuclei")).unwrap();
        symlink(&kept, dir.join("alias.ome.zarr")).unwrap();

        let opened = Scan::open(dir.join("alias.ome.zarr")).map(|scan| {
            let image = scan.to_scan();
            let read = image.image(0).unwrap().read(petunia_core::Region::at(0, 0).size(8, 8).level(0));
            (scan.labels().len(), image.notes().len(), read.map(|pixels| pixels.into_vec()))
        });
        std::fs::remove_dir_all(&dir).unwrap();
        let (labels, notes, pixels) = opened.unwrap();
        assert_eq!((labels, notes), (1, 0));
        assert_eq!(pixels.unwrap(), [9; 64]);
    }

    /// A chunk cache asked for on the store is on its labels too, which are
    /// read through the same kind of level.
    #[test]
    fn a_chunk_cache_covers_the_labels() {
        let dir = std::env::temp_dir().join(format!("petunia-cached-labels-{}", std::process::id()));
        store(&dir, &["nuclei", "tissue"]);
        let scan = Scan::open(&dir).unwrap();
        let cached = |scan: &Scan| -> Vec<bool> {
            let pyramids = scan.pyramids.iter().chain(scan.labels.iter().map(|l| &l.pyramid));
            pyramids.flat_map(|p| p.levels.iter()).map(|l| l.has_chunk_cache()).collect()
        };
        assert_eq!(cached(&scan), [false; 3]);
        let scan = scan.with_chunk_cache(ChunkCacheOptions::decoded(1 << 20));
        assert_eq!(cached(&scan), [true; 3]);
        // A read through the cache gives the label's values, twice.
        let mask = scan.labels()[0].pyramid().to_scan(Metadata::new());
        for _ in 0..2 {
            let read = mask.image(0).unwrap().read(petunia_core::Region::at(0, 0).size(8, 8).level(0)).unwrap();
            assert_eq!(read.into_vec(), [3; 64]);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_store_of_good_labels_has_no_notes() {
        let dir = std::env::temp_dir().join(format!("petunia-good-labels-{}", std::process::id()));
        store(&dir, &["nuclei", "tissue"]);
        let scan = Scan::open(&dir).unwrap();
        assert_eq!(scan.labels().len(), 2);
        assert!(scan.to_scan().notes().is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

mod extent_tests {
    use super::*;

    /// A store of one level whose array is `shape`, in chunks of `chunks`.
    fn store(tag: &str, shape: [u64; 2], chunks: [u64; 2]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("petunia-extent-{tag}-{}", std::process::id()));
        let put = |at: &str, doc: serde_json::Value| {
            std::fs::create_dir_all(dir.join(at)).unwrap();
            std::fs::write(dir.join(at).join("zarr.json"), doc.to_string()).unwrap();
        };
        let axis = |name: &str| serde_json::json!({"name": name, "type": "space"});
        let level = serde_json::json!({"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1]}]});
        put("", serde_json::json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {
            "version": "0.5", "multiscales": [{"axes": [axis("y"), axis("x")], "datasets": [level]}],
        }}}));
        put("0", serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": shape, "data_type": "uint8",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunks}},
            "chunk_key_encoding": {"name": "default"}, "fill_value": 3, "codecs": [{"name": "bytes"}],
        }));
        dir
    }

    /// A level is addressed in 32 bits. An array longer than that along an
    /// axis is refused by the axis's name, and not opened at the length its
    /// low 32 bits spell.
    #[test]
    fn an_axis_longer_than_a_level_can_address_is_refused() {
        for (tag, shape, axis) in [("tall", [(1u64 << 32) + 5, 8], "y"), ("wide", [8, (1 << 32) + 7], "x")] {
            let dir = store(tag, shape, [8, 8]);
            let opened = Scan::open(&dir);
            std::fs::remove_dir_all(&dir).unwrap();
            let said = opened.err().unwrap_or_else(|| panic!("{tag}: opened")).to_string();
            assert!(said.contains(&format!("axis {axis:?}")), "{said}");
        }
    }

    /// A chunk longer than the level along an axis is one tile there, however
    /// long the chunk is.
    #[test]
    fn a_chunk_longer_than_32_bits_is_one_tile() {
        let dir = store("chunk", [8, 16], [1 << 33, 16]);
        let opened = Scan::open(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        let scan = opened.unwrap();
        let info = &scan.pyramid(0).unwrap().levels[0].info;
        assert_eq!((info.width, info.height, info.tile_width, info.tile_height), (16, 8, 16, 8));
    }
}

#[cfg(feature = "remote")]
mod remote_error_tests {
    use super::super::at_url;

    /// A store that fails to open is named by its address, and the address
    /// is shown without what gives access to it.
    #[test]
    fn an_error_names_the_store_without_its_secrets() {
        for url in ["https://ada:hunter2@example.org/a.zarr", "https://example.org/a.zarr?sig=hunter2"] {
            let why = at_url(url, "no multiscales defined").to_string();
            assert!(why.contains("example.org/a.zarr") && why.contains("no multiscales defined"), "{why}");
            assert!(!why.contains("hunter2"), "{why}");
        }
    }
}
