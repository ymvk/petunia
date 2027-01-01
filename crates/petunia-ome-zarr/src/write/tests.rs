// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use super::*;
use crate::model::omero::Omero;
use super::documents::dtype_display_range;
use petunia_core::{ChannelDesc, ChannelWindow};

const V05: crate::metadata::NgffVersion = crate::metadata::NgffVersion::V05;

fn meta(photometric: Photometric, channels: Vec<ChannelDesc>) -> OmeMeta {
    OmeMeta {
        detail: MetadataDetail::Standard,
        photometric: Some(photometric),
        channels,
        ..OmeMeta::default()
    }
}

fn labels(o: &Omero) -> Vec<Option<String>> {
    o.channels()
        .iter()
        .map(|c| c.label.as_ref().and_then(|v| v.as_str()).map(str::to_string))
        .collect()
}

/// The tag defines sample 0 as red, so naming the triple is derivation
/// rather than invention.
#[test]
fn an_rgb_source_gets_a_derived_red_green_blue_block() {
    let o = build_omero(&meta(Photometric::Rgb, Vec::new()), 3, SampleType::U8, &V05, &mut Vec::new())
        .expect("RGB keeps its block");
    assert_eq!(
        labels(&o),
        [Some("Red".into()), Some("Green".into()), Some("Blue".into())]
    );
    assert_eq!(o.rdefs.as_ref().and_then(|r| r.model.as_deref()), Some("color"));
}

/// One white channel over the dtype range is what any viewer does unasked,
/// and `greyscale` comes from the layout.
#[test]
fn a_grayscale_source_gets_one_white_channel() {
    let o = build_omero(&meta(Photometric::Grayscale, Vec::new()), 1, SampleType::U16, &V05, &mut Vec::new())
        .expect("grayscale keeps its block");
    assert_eq!(o.channels().len(), 1);
    assert_eq!(
        o.channels()[0].color.as_ref().and_then(|v| v.as_str()),
        Some("FFFFFF")
    );
    let w = o.channels()[0].window.as_ref().expect("window");
    assert_eq!(w.max.as_ref().and_then(|v| v.as_f64()), Some(65535.0));
    assert_eq!(o.rdefs.as_ref().and_then(|r| r.model.as_deref()), Some("greyscale"));
}

/// The line this tier draws. A multiplex source nobody named the channels
/// of gets no block, because `channel-0` in white is display metadata the
/// source never had and a second conversion would carry it on as fact.
#[test]
fn an_unnamed_multichannel_source_gets_no_block_at_all() {
    assert!(
        build_omero(&meta(Photometric::Multichannel, Vec::new()), 4, SampleType::U16, &V05, &mut Vec::new())
            .is_none()
    );
}

/// The same source once it states one channel keeps its block, and the
/// entries are the source's rather than derived.
#[test]
fn a_stated_channel_list_is_carried_through() {
    let stated = vec![
        ChannelDesc {
            label: Some("DAPI".into()),
            color: Some([0x00, 0x00, 0xFF]),
            window: None,
            active: true,
        },
        ChannelDesc { label: None, color: None, window: None, active: false },
    ];
    let o = build_omero(&meta(Photometric::Multichannel, stated), 2, SampleType::U16, &V05, &mut Vec::new())
        .expect("a stated list is a block");
    assert_eq!(labels(&o), [Some("DAPI".into()), None]);
    assert_eq!(
        o.channels()[0].color.as_ref().and_then(|v| v.as_str()),
        Some("0000FF")
    );
    // An unstated colour falls back to white, which is a display default
    // rather than a claim about the channel; the label stays absent.
    assert_eq!(
        o.channels()[1].color.as_ref().and_then(|v| v.as_str()),
        Some("FFFFFF")
    );
    assert_eq!(o.channels()[1].active.as_ref().and_then(|v| v.as_bool()), Some(false));
}

/// A display window no renderer can use is replaced by the full range of
/// the data type, with a material note, rather than written as stated or
/// failing the conversion.
#[test]
fn an_unusable_source_window_is_replaced_by_the_full_range() {
    let (lo, hi) = dtype_display_range(SampleType::U8);
    for (what, w) in [
        ("start above end", ChannelWindow { start: 200.0, end: 100.0, min: 0.0, max: 255.0 }),
        ("min above max", ChannelWindow { start: 0.0, end: 255.0, min: 255.0, max: 0.0 }),
        ("not a number", ChannelWindow { start: f64::NAN, end: 255.0, min: 0.0, max: 255.0 }),
    ] {
        let stated = vec![ChannelDesc {
            label: Some("DAPI".into()),
            color: None,
            window: Some(w),
            active: true,
        }];
        let mut notes = Vec::new();
        let o = build_omero(
            &meta(Photometric::Multichannel, stated),
            1,
            SampleType::U8,
            &V05,
            &mut notes,
        )
        .expect("a stated list is a block");
        let window = o.channels()[0].window.as_ref().expect("a window");
        assert_eq!((&window.start, &window.end), (&Some(json!(lo)), &Some(json!(hi))), "{what}");
        assert_eq!((&window.min, &window.max), (&Some(json!(lo)), &Some(json!(hi))), "{what}");
        assert!(o.report(&V05).is_sound(), "{what}: {:?}", o.report(&V05));
        assert_eq!(notes.len(), 1, "{what}: {notes:?}");
        assert!(notes[0].is_material(), "{what}");
        assert!(notes[0].message.contains("channel 0"), "{what}: {}", notes[0]);
    }
}

/// A usable window is written as the source states it, with no note.
#[test]
fn a_usable_source_window_is_carried_through() {
    let w = ChannelWindow { start: 10.0, end: 200.0, min: 0.0, max: 255.0 };
    let stated =
        vec![ChannelDesc { label: Some("DAPI".into()), color: None, window: Some(w), active: true }];
    let mut notes = Vec::new();
    let o = build_omero(&meta(Photometric::Multichannel, stated), 1, SampleType::U8, &V05, &mut notes)
        .expect("a stated list is a block");
    let window = o.channels()[0].window.as_ref().expect("a window");
    assert_eq!((&window.start, &window.end), (&Some(json!(10.0)), &Some(json!(200.0))));
    assert!(notes.is_empty(), "{notes:?}");
}

/// Whatever is emitted has to satisfy the validator that judges it on the
/// way back in.
#[test]
fn every_derived_block_validates() {
    for (photometric, n) in [
        (Photometric::Rgb, 3),
        (Photometric::Rgba, 4),
        (Photometric::Grayscale, 1),
    ] {
        let o = build_omero(&meta(photometric, Vec::new()), n, SampleType::U8, &V05, &mut Vec::new())
            .expect("a block");
        let report = o.report(&crate::metadata::NgffVersion::V05);
        assert!(report.is_sound(), "{photometric:?}: {report:?}");
    }
}

/// The writer can no longer emit a document its own validator rejects.
///
/// Nothing the writer builds today reaches an `Error`, and the check is
/// what keeps that true. It is exercised on a hand-made document instead,
/// because a writer bug that produced one would otherwise ship in silence.
#[test]
fn a_document_the_validator_rejects_fails_the_write() {
    let empty = ImageDocument { multiscales: Some(Vec::new()), omero: None };
    let err = check_before_writing(&empty, NgffWriteVersion::V05, "/")
        .expect_err("an empty multiscales list is invalid");
    assert!(err.to_string().contains("does not validate"), "{err}");
    assert!(err.to_string().contains("multiscales-non-empty"), "{err}");
}

/// A finding the schema blesses must not fail the write. The specification
/// ships a document with a two-entry scale for three axes as *valid*, but
/// no reader can apply that scale, so petunia does not write one.
#[test]
fn a_semantic_finding_fails_the_write() {
    let doc: ImageDocument = serde_json::from_str(
        r#"{"multiscales":[{"axes":[{"name":"z","type":"space"},
                 {"name":"y","type":"space"},{"name":"x","type":"space"}],
               "datasets":[{"path":"0","coordinateTransformations":[
                 {"type":"scale","scale":[1.0,1.0]}]}]}]}"#,
    )
    .expect("parse");
    let report = doc.report(&crate::metadata::NgffVersion::V05);
    assert!(report.is_valid() && !report.is_sound(), "{report:?}");
    let err = check_before_writing(&doc, NgffWriteVersion::V05, "/")
        .expect_err("a scale no reader can apply must not be written");
    assert!(err.to_string().contains("the root group does not validate"), "{err}");
    assert!(err.to_string().contains("transform-length-matches-axes"), "{err}");
}

#[test]
fn an_inner_chunk_of_a_usual_size_is_as_it_was_asked_for() {
    let fit = |asked: &[u64], sample_type| super::array::array_inner_chunk(asked.to_vec(), &[3, 60, 40], sample_type);
    // 8192 x 8192 x 4 bytes is the bound itself.
    for asked in [[1, 256, 256], [1, 4096, 4096], [1, 8192, 8192], [4, 8192, 8192]] {
        assert_eq!(fit(&asked, SampleType::U8), asked);
    }
    assert_eq!(fit(&[1, 8192, 8192], SampleType::F32), [1, 8192, 8192]);
    assert_eq!(fit(&[1, 8193, 8192], SampleType::F32), [1, 60, 40]);
    assert_eq!(fit(&[4, 30, u64::MAX], SampleType::U8), [3, 30, 40]);
}

/// An inner chunk far larger than an array is cut to it, so that a write takes
/// the memory of the array and not of the size asked for, and the array reads
/// back as it was.
#[test]
fn an_inner_chunk_far_larger_than_the_array_is_cut_to_it() {
    let dir = std::env::temp_dir().join(format!("petunia-inner-cut-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (w, h) = (40u32, 60u32);
    let pixels: Vec<u8> = (0..w * h * 3).map(|i| (i * 7 + i / 5) as u8).collect();
    let image = Array::from_raw(pixels, [1, 1, h, w, 3], petunia_core::ChannelStorage::Interleaved, SampleType::U8).unwrap();
    for side in [20_000, 100_000, u64::from(u32::MAX)] {
        let store = dir.join(format!("{side}.ome.zarr"));
        let shape = Some(vec![side, side]);
        let opts = EncodeOptions { chunk_shape: shape.clone(), inner_chunk_shape: shape, ..Default::default() };
        write_ome_zarr(&store, &image, &opts, &MultiscaleOptions::pyramid(2)).unwrap();
        for (level, want) in [("0", [1, 60, 40]), ("1", [1, 30, 20])] {
            let meta = std::fs::read_to_string(store.join(level).join("zarr.json")).unwrap();
            let meta: serde_json::Value = serde_json::from_str(&meta).unwrap();
            assert_eq!(meta["chunk_grid"]["configuration"]["chunk_shape"], serde_json::json!(want), "{side}");
            assert_eq!(meta["codecs"][0]["configuration"]["chunk_shape"], serde_json::json!(want), "{side}");
        }
        let back = crate::Scan::open(&store).unwrap().to_scan();
        let got = back.default_image().unwrap().read(petunia_core::Region::all().level(0).interleaved()).unwrap();
        assert!(got.as_slice() == image.as_slice(), "{side}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
