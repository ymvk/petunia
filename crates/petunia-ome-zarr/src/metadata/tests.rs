// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use super::*;
use super::parse::{extract_multiscales_from_root, parse_hex_color};
use super::store::resolve_root;

mod root_tests {
    use super::*;
    use std::collections::HashMap;

    /// A colour is six hex digits. Six bytes that are fewer characters are
    /// no colour, and are not cut between the bytes of one.
    #[test]
    fn a_colour_that_is_not_six_hex_digits_is_no_colour() {
        assert_eq!(parse_hex_color("FF8000"), Some([255, 128, 0]));
        assert_eq!(parse_hex_color("#00ff7F"), Some([0, 255, 127]));
        for bad in ["\u{e9}\u{e9}\u{e9}", "F\u{20ac}00", "\u{1F600}00", "GG0000", "FFF", ""] {
            assert_eq!(parse_hex_color(bad), None, "{bad:?}");
        }
    }

    /// A store as a key -> bytes map, which is all `resolve_root` asks for.
    fn store(entries: &[(&str, &str)]) -> HashMap<String, Vec<u8>> {
        entries
            .iter()
            .map(|(k, v)| (k.to_string(), v.as_bytes().to_vec()))
            .collect()
    }

    fn resolve(map: &HashMap<String, Vec<u8>>) -> std::result::Result<Vec<Multiscale>, String> {
        let mut fetch = |key: &str| map.get(key).cloned();
        resolve_root(&mut fetch)
    }

    const SERIES_ATTRS: &str = r#"{"multiscales":[{"axes":[{"name":"y","type":"space"},
        {"name":"x","type":"space"}],"datasets":[{"path":"0"},{"path":"1"}]}]}"#;

    /// A root that is a *collection*, with its images one level down, which
    /// is the shape an IDR store takes.
    #[test]
    fn a_bioformats2raw_root_resolves_its_series() {
        let map = store(&[
            (".zattrs", r#"{"bioformats2raw.layout":3}"#),
            ("0/.zattrs", SERIES_ATTRS),
            ("1/.zattrs", SERIES_ATTRS),
        ]);
        let ms = resolve(&map).expect("collection resolves");
        assert_eq!(ms.len(), 2, "one multiscale per series group");
    }

    /// A series names its levels relative to itself, so without the rewrite
    /// every series would open series 0's arrays.
    #[test]
    fn series_dataset_paths_are_rewritten_to_be_root_relative() {
        let map = store(&[
            (".zattrs", r#"{"bioformats2raw.layout":3}"#),
            ("0/.zattrs", SERIES_ATTRS),
            ("1/.zattrs", SERIES_ATTRS),
        ]);
        let ms = resolve(&map).unwrap();
        let paths: Vec<&str> = ms
            .iter()
            .flat_map(|m| m.datasets.iter().map(|d| d.path.as_str()))
            .collect();
        assert_eq!(paths, vec!["0/0", "0/1", "1/0", "1/1"]);
    }

    /// Series stop at the first gap, and the OME-XML supplies the names.
    #[test]
    fn series_names_come_from_the_ome_xml_and_probing_stops_at_a_gap() {
        let map = store(&[
            (".zattrs", r#"{"bioformats2raw.layout":3}"#),
            (
                "OME/METADATA.ome.xml",
                r#"<OME><Image ID="Image:0" Name="first.ome.zarr"></Image>
                   <Image ID="Image:1" Name="second.ome.zarr"></Image></OME>"#,
            ),
            ("0/.zattrs", SERIES_ATTRS),
            // No `1/.zattrs`: the XML claims two, the store has one.
        ]);
        let ms = resolve(&map).unwrap();
        assert_eq!(ms.len(), 1, "a missing series ends the walk, it is not faked");
        assert_eq!(ms[0].name.as_deref(), Some("first.ome.zarr"));
    }

    /// A bare Zarr v2 array, which is readable without being an OME store.
    #[test]
    fn a_bare_zarr_v2_array_at_the_root_is_one_level() {
        let map = store(&[(
            ".zarray",
            r#"{"zarr_format":2,"shape":[8,8],"chunks":[4,4],"dtype":"|u1"}"#,
        )]);
        let ms = resolve(&map).expect("bare v2 array resolves");
        assert_eq!(ms.len(), 1);
        assert!(ms[0].is_bare_array);
        assert_eq!(ms[0].datasets[0].path, "", "the array is the store root");
    }

    /// `ome.series` names the series groups outright, so a collection whose
    /// groups are *not* `0..n-1` resolves. Neither the OME-XML count nor the
    /// probe can do that, since both assume consecutive integers.
    #[test]
    fn ome_series_names_the_series_groups() {
        let map = store(&[
            (
                "zarr.json",
                r#"{"attributes":{"ome":{"version":"0.5","bioformats2raw.layout":3}}}"#,
            ),
            (
                "OME/zarr.json",
                r#"{"attributes":{"ome":{"version":"0.5","series":["A","B"]}}}"#,
            ),
            ("A/.zattrs", SERIES_ATTRS),
            ("B/.zattrs", SERIES_ATTRS),
        ]);
        let ms = resolve(&map).expect("collection resolves off ome.series");
        assert_eq!(ms.len(), 2);
        let paths: Vec<&str> = ms
            .iter()
            .flat_map(|m| m.datasets.iter().map(|d| d.path.as_str()))
            .collect();
        assert_eq!(paths, vec!["A/0", "A/1", "B/0", "B/1"]);
    }

    /// A 0.4 collection has no `OME/zarr.json`, so the XML-and-probe path has
    /// to keep working unchanged.
    #[test]
    fn a_collection_without_ome_series_still_probes() {
        let map = store(&[
            (".zattrs", r#"{"bioformats2raw.layout":3}"#),
            ("0/.zattrs", SERIES_ATTRS),
            ("1/.zattrs", SERIES_ATTRS),
        ]);
        assert_eq!(resolve(&map).unwrap().len(), 2);
    }

    /// The error has to say which of the two failures happened, because the
    /// message it replaced said "absent" for a root that was present and fine.
    #[test]
    fn the_error_distinguishes_an_absent_root_from_an_unusable_one() {
        let empty = store(&[]);
        assert!(
            resolve(&empty).unwrap_err().contains("no zarr.json"),
            "nothing at the root"
        );

        let present = store(&[(".zattrs", r#"{"omero":{"channels":[]}}"#)]);
        let err = resolve(&present).unwrap_err();
        assert!(
            err.contains("present but declares no `multiscales`"),
            "a root that exists and simply is not an image: {err}"
        );
    }
}

mod version_tests {
    use super::*;

    /// 0.6 is spelled three ways by the authorities that model it,
    /// and a store written against either is the same store.
    ///
    /// Reading one and rejecting the other would split the draft in half.
    #[test]
    fn the_contested_0_6_spellings_are_one_draft() {
        for s in ["0.6", "0.6rc0", "0.6rc1", "0.6.dev4", "0.6.dev12"] {
            assert!(
                NgffVersion::parse(s).is_v06(),
                "{s} should read as 0.6"
            );
        }
        assert_eq!(NgffVersion::parse("0.6rc0").as_str(), Some("0.6rc0"));
        assert_eq!(NgffVersion::parse("0.6.dev4").as_str(), Some("0.6.dev4"));
    }

    /// An unknown version stays unknown.
    ///
    /// Rounding a future 0.7 up to "the newest model I know" is how a reader
    /// silently misparses the next revision instead of saying it cannot read
    /// it.
    #[test]
    fn released_versions_map_exactly_and_unknown_ones_stay_unknown() {
        assert_eq!(NgffVersion::parse("0.4"), NgffVersion::V04("0.4".into()));
        assert_eq!(NgffVersion::parse("0.1"), NgffVersion::V04("0.1".into()));
        assert_eq!(NgffVersion::parse("0.5"), NgffVersion::V05);
        assert!(matches!(NgffVersion::parse("0.7"), NgffVersion::Unknown(_)));
        assert!(!NgffVersion::parse("0.7").is_v06());
    }

    /// 0.4 has no single home for the version, which rides inside each
    /// multiscales item, so detection has to look there too.
    #[test]
    fn the_version_is_found_wherever_its_revision_put_it() {
        let v05: Value =
            serde_json::from_str(r#"{"attributes":{"ome":{"version":"0.5"}}}"#).unwrap();
        assert_eq!(detect_version(&v05), NgffVersion::V05);

        let v04: Value =
            serde_json::from_str(r#"{"multiscales":[{"version":"0.4"}]}"#).unwrap();
        assert_eq!(detect_version(&v04), NgffVersion::V04("0.4".into()));

        let none: Value = serde_json::from_str(r#"{"multiscales":[{}]}"#).unwrap();
        assert_eq!(detect_version(&none), NgffVersion::Unknown(None));
    }
}

mod transform_tests {
    use super::*;

    fn parse_one(json: &str) -> Multiscale {
        let v: Value = serde_json::from_str(json).unwrap();
        let mut ms = extract_multiscales_from_root(&v).expect("parses");
        assert_eq!(ms.len(), 1);
        ms.remove(0)
    }

    const AXES: &str = r#"[{"name":"y","type":"space","unit":"micrometer"},
                           {"name":"x","type":"space","unit":"micrometer"}]"#;

    /// A store that factors its pixel size out into the multiscales-level
    /// `coordinateTransformations`.
    ///
    /// Reading the per-dataset scale alone would report 1 um/px for a slide
    /// that says 0.5.
    #[test]
    fn a_global_scale_composes_with_the_per_dataset_one() {
        let ms = parse_one(&format!(
            r#"{{"attributes":{{"ome":{{"version":"0.5","multiscales":[{{
                "axes":{AXES},
                "datasets":[
                  {{"path":"0","coordinateTransformations":[{{"type":"scale","scale":[1,1]}}]}},
                  {{"path":"1","coordinateTransformations":[{{"type":"scale","scale":[2,2]}}]}}
                ],
                "coordinateTransformations":[{{"type":"scale","scale":[0.5,0.5]}}]
            }}]}}}}}}"#
        ));
        let l0 = ms.effective_transform(&ms.datasets[0]).unwrap();
        assert_eq!(l0[0].scale, 0.5);
        assert_eq!(l0[1].scale, 0.5);
        // The global leg applies to every level in the same manner.
        let l1 = ms.effective_transform(&ms.datasets[1]).unwrap();
        assert_eq!(l1[0].scale, 1.0);
    }

    /// Order stops being a detail once a translation is involved. The spec
    /// applies the multiscales-level list *after* the dataset's, so a global
    /// scale scales the dataset's offset too.
    ///
    /// Composing the other way round would put the level's origin in the wrong
    /// place.
    #[test]
    fn a_global_scale_also_scales_a_per_dataset_translation() {
        let ms = parse_one(&format!(
            r#"{{"attributes":{{"ome":{{"version":"0.5","multiscales":[{{
                "axes":{AXES},
                "datasets":[{{"path":"0","coordinateTransformations":[
                    {{"type":"scale","scale":[1,1]}},
                    {{"type":"translation","translation":[10,20]}}
                ]}}],
                "coordinateTransformations":[{{"type":"scale","scale":[0.5,0.5]}}]
            }}]}}}}}}"#
        ));
        let t = ms.effective_transform(&ms.datasets[0]).unwrap();
        assert_eq!(t[0].translation, 5.0, "0.5 * 10");
        assert_eq!(t[1].translation, 10.0, "0.5 * 20");
    }

    /// An `affine` that mixes axes cannot be reduced to a per-axis scale, and
    /// the legs beside it must go down with it.
    ///
    /// Reporting the representable half would leave a plausible pixel size that
    /// is wrong by whatever the affine did.
    #[test]
    fn an_irreducible_transform_poisons_the_whole_chain() {
        let ms = parse_one(&format!(
            r#"{{"attributes":{{"ome":{{"version":"0.5","multiscales":[{{
                "axes":{AXES},
                "datasets":[{{"path":"0","coordinateTransformations":[
                    {{"type":"scale","scale":[0.25,0.25]}}
                ]}}],
                "coordinateTransformations":[{{"type":"affine","affine":[[1,0.3,0],[0,1,0]]}}]
            }}]}}}}}}"#
        ));
        assert_eq!(
            ms.datasets[0].scale_vector(),
            Some(&[0.25, 0.25][..]),
            "the dataset's own leg is still parsed"
        );
        assert!(
            ms.effective_transform(&ms.datasets[0]).is_none(),
            "but the chain as a whole yields no physical scale"
        );
    }

    /// Whether an `affine` reduces is decided by its numbers, not its type.
    ///
    /// A diagonal one is a legal spelling of a scale plus a translation, and
    /// refusing it by type (which is what this reader used to do to every
    /// affine alike) threw away a pixel size that was written down. The
    /// matrix here is the identity, so the dataset's own 0.25 must come
    /// through untouched.
    #[test]
    fn a_diagonal_affine_leaves_the_rest_of_the_chain_intact() {
        let ms = parse_one(&format!(
            r#"{{"attributes":{{"ome":{{"version":"0.5","multiscales":[{{
                "axes":{AXES},
                "datasets":[{{"path":"0","coordinateTransformations":[
                    {{"type":"scale","scale":[0.25,0.25]}}
                ]}}],
                "coordinateTransformations":[{{"type":"affine","affine":[[1,0,0],[0,1,0]]}}]
            }}]}}}}}}"#
        ));
        let t = ms
            .effective_transform(&ms.datasets[0])
            .expect("a diagonal affine composes like a scale");
        assert_eq!(t[0].scale, 0.25);
        assert_eq!(t[1].scale, 0.25);
    }

    /// A rank mismatch is a malformed store rather than a partial answer,
    /// since a 3-vector against 2 axes has no correct truncation.
    #[test]
    fn a_wrong_rank_scale_is_refused() {
        let ms = parse_one(&format!(
            r#"{{"attributes":{{"ome":{{"version":"0.5","multiscales":[{{
                "axes":{AXES},
                "datasets":[{{"path":"0","coordinateTransformations":[
                    {{"type":"scale","scale":[1,2,3]}}
                ]}}]
            }}]}}}}}}"#
        ));
        assert!(ms.effective_transform(&ms.datasets[0]).is_none());
    }
}

mod v06_tests {
    use super::*;

    /// The spec's own strict example, trimmed to its structure. Axes arrive
    /// through a named coordinate system, and a level's scale + translation
    /// arrive wrapped in a `sequence` because 0.6 allows a dataset exactly one
    /// transformation.
    const V06: &str = r#"{"attributes":{"ome":{"version":"0.6rc0","multiscales":[{
        "name":"example",
        "coordinateSystems":[
          {"name":"intrinsic","axes":[
            {"name":"y","type":"space","unit":"micrometer"},
            {"name":"x","type":"space","unit":"micrometer"}]},
          {"name":"other","axes":[
            {"name":"j","type":"space"},{"name":"i","type":"space"}]}
        ],
        "datasets":[
          {"path":"s0","coordinateTransformations":[
            {"type":"scale","scale":[0.5,0.5],
             "input":{"path":"s0"},"output":{"name":"intrinsic"}}]},
          {"path":"s1","coordinateTransformations":[
            {"type":"sequence","input":{"path":"s1"},"output":{"name":"intrinsic"},
             "transformations":[
               {"type":"scale","scale":[1.0,1.0]},
               {"type":"translation","translation":[0.25,0.25]}]}]}
        ],
        "type":"gaussian","metadata":{"method":"gaussian"}
    }]}}}"#;

    fn parsed() -> Multiscale {
        let v: Value = serde_json::from_str(V06).unwrap();
        extract_multiscales_from_root(&v).expect("0.6 parses").remove(0)
    }

    /// 0.6 has no `axes` key at all.
    ///
    /// They come from whichever coordinate system the datasets name as their
    /// `output`, which is not necessarily the first one declared. That is why
    /// the resolution goes by name rather than by position.
    #[test]
    fn axes_come_from_the_intrinsic_coordinate_system() {
        let ms = parsed();
        assert!(ms.version.is_v06());
        assert_eq!(ms.systems.len(), 2);
        let names: Vec<&str> = ms.axes.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, vec!["y", "x"], "not the 'other' system's j/i");
        assert_eq!(ms.axes[0].unit.as_deref(), Some("micrometer"));
        assert_eq!(ms.datasets[0].output_system.as_deref(), Some("intrinsic"));
    }

    /// `sequence` is the only way 0.6 can put a scale and a translation on one
    /// dataset, so a reader that treats it as an unknown type loses the pixel
    /// size of every level below the first.
    #[test]
    fn a_sequence_reduces_to_scale_plus_translation() {
        let ms = parsed();
        let s0 = ms.effective_transform(&ms.datasets[0]).unwrap();
        assert_eq!(s0[0].scale, 0.5);
        assert_eq!(s0[0].translation, 0.0);

        let s1 = ms.effective_transform(&ms.datasets[1]).unwrap();
        assert_eq!(s1[0].scale, 1.0);
        assert_eq!(s1[0].translation, 0.25);
    }

    /// The multiscales-level list means something different in 0.6, mapping
    /// one *named* system to another rather than array to world.
    ///
    /// Composing it into the dataset chain would apply a registration as if it
    /// were a pixel size.
    #[test]
    fn the_multiscales_level_list_is_not_folded_into_the_dataset_chain() {
        let with_extra = V06.replace(
            r#""type":"gaussian""#,
            r#""coordinateTransformations":[{"type":"scale","scale":[1000,1000],
                "input":{"name":"intrinsic"},"output":{"name":"other"}}],
               "type":"gaussian""#,
        );
        let v: Value = serde_json::from_str(&with_extra).unwrap();
        let ms = extract_multiscales_from_root(&v).unwrap().remove(0);
        assert!(ms.transforms.is_empty());
        let s0 = ms.effective_transform(&ms.datasets[0]).unwrap();
        assert_eq!(s0[0].scale, 0.5, "still the dataset's own scale, not 500");
    }

    /// Structure decides, not the version string.
    ///
    /// A store carrying the 0.6 shape under a stale or absent version still has
    /// to read as 0.6, or one missing key becomes "this image has no axes".
    #[test]
    fn the_0_6_shape_is_recognised_without_a_0_6_version_string() {
        let v: Value = serde_json::from_str(&V06.replace(r#""0.6rc0""#, r#""0.5""#)).unwrap();
        let ms = extract_multiscales_from_root(&v).unwrap().remove(0);
        let names: Vec<&str> = ms.axes.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, vec!["y", "x"]);
    }

    /// When the intrinsic system cannot be identified, the image is refused
    /// rather than given the first system's axes.
    ///
    /// An axis list decides which array dimension is `c` and which is `z`;
    /// guessing one is not a smaller error than declining to.
    #[test]
    fn an_unresolvable_intrinsic_system_is_refused() {
        let broken = V06.replace(
            r#""output":{"name":"intrinsic"}"#,
            r#""output":{"name":"nowhere"}"#,
        );
        let v: Value = serde_json::from_str(&broken).unwrap();
        let ms = extract_multiscales_from_root(&v);
        assert!(
            ms.is_none() || ms.as_ref().unwrap().is_empty(),
            "two systems and neither is named by the datasets"
        );
    }

    /// ...but a lone declared system *is* the intrinsic one, since the spec
    /// requires the datasets to reference it and there is nothing else it
    /// could be.
    #[test]
    fn a_single_declared_system_is_taken_as_intrinsic() {
        let one_system = V06
            .replace(
                r#"{"name":"other","axes":[
            {"name":"j","type":"space"},{"name":"i","type":"space"}]}"#,
                "",
            )
            .replace("},\n          \n        ]", "}\n        ]")
            .replace(r#""output":{"name":"intrinsic"}"#, r#""output":{"name":"typo"}"#);
        let v: Value = serde_json::from_str(&one_system).expect("still valid json");
        let ms = extract_multiscales_from_root(&v).unwrap().remove(0);
        let names: Vec<&str> = ms.axes.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, vec!["y", "x"]);
    }
}

mod url_tests {
    use super::super::{load_from_store, names_a_url};
    use std::path::Path;

    #[test]
    fn a_drive_is_no_scheme() {
        for url in ["s3://bucket/a.ome.zarr", "https://example.org/a.zarr", "FILE:///a.zarr", "s3+x://a"] {
            assert!(names_a_url(url), "{url}");
        }
        for path in ["C://slides/a.ome.zarr", "/slides/a.ome.zarr", r"C:\slides\a.zarr", r"\\host\share\a.zarr", "://a", "a b://c", "x/s3://a"] {
            assert!(!names_a_url(path), "{path}");
        }
    }

    /// A URL handed to the open of a local store is sent to the remote one,
    /// and a path that is not there is not.
    #[test]
    fn only_a_url_is_sent_to_the_remote_open() {
        let told = |path: &str| load_from_store(Path::new(path)).unwrap_err().to_string();
        assert!(told("s3://no-such-bucket/a.ome.zarr").contains("open_remote"));
        assert!(!told("C://no-such-folder/a.ome.zarr").contains("open_remote"));
    }
}

mod containment_tests {
    use super::super::load_from_store;
    use serde_json::json;
    use std::path::Path;

    fn put(at: &Path, doc: serde_json::Value) {
        std::fs::create_dir_all(at).unwrap();
        std::fs::write(at.join("zarr.json"), doc.to_string()).unwrap();
    }

    fn image() -> serde_json::Value {
        let axis = |name: &str| json!({"name": name, "type": "space"});
        let level = json!({"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1]}]});
        json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {
            "version": "0.5", "multiscales": [{"axes": [axis("y"), axis("x")], "datasets": [level]}],
        }}})
    }

    /// A store's documents name its series and its labels by path, and a
    /// path that leads out of the store is not followed. A label there is
    /// left out, and a collection whose series are all there has no image.
    #[test]
    fn a_path_out_of_the_store_is_not_read() {
        let dir = std::env::temp_dir().join(format!("petunia-loader-escape-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        put(&dir.join("outside"), image());

        let labelled = dir.join("labelled.ome.zarr");
        put(&labelled, image());
        let listed = json!(["../../outside", "nuclei"]);
        put(&labelled.join("labels"), json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {"version": "0.5", "labels": listed}}}));
        put(&labelled.join("labels/nuclei"), image());
        let held = load_from_store(&labelled).unwrap();

        let series = dir.join("series.ome.zarr");
        put(&series, json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {"version": "0.5", "bioformats2raw.layout": 3}}}));
        for names in [json!(["../outside"]), json!([""]), json!([dir.join("outside").to_string_lossy()])] {
            put(&series.join("OME"), json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {"version": "0.5", "series": names}}}));
            let found = load_from_store(&series);
            assert!(found.is_err(), "{names}: {:?}", found.map(|c| c.images.len()));
        }
        std::fs::remove_dir_all(&dir).unwrap();

        let paths: Vec<&str> = held.labels.iter().map(|l| l.path.as_str()).collect();
        assert_eq!(paths, ["labels/nuclei"]);
        assert_eq!(held.labels_left_out, ["labels/../../outside"]);
    }
}
