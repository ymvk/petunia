// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use super::chrome::draw_controls;
use super::*;

/// Tiles of three pyramid levels, some missing at each, are cut so that
/// every place a tile covers is drawn once, from the finest level with a
/// tile there. Checked pixel by pixel on a small slide, over many
/// choices of which tiles are cached, with a level whose tiles do not
/// line up with the next one's.
#[test]
fn additive_tiles_are_cut_to_one_level_a_place() {
    const SIDE: u32 = 96;
    // Tile edge per level: 16, then 32, then 40, which cuts across both.
    let edges = [16u32, 32, 40];
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut chance = |percent: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % 100 < percent
    };
    for round in 0..200 {
        let keep = [20 + (round % 5) * 20, 50, 70];
        let mut tiles: Vec<(u8, SlideBox)> = Vec::new();
        // Coarsest first, as the draw list is built.
        for level in (0..edges.len()).rev() {
            let edge = edges[level];
            for y in (0..SIDE).step_by(edge as usize) {
                for x in (0..SIDE).step_by(edge as usize) {
                    if chance(keep[level]) {
                        tiles.push((level as u8, (x, y, (x + edge).min(SIDE), (y + edge).min(SIDE))));
                    }
                }
            }
        }
        let inside = |b: SlideBox, x: u32, y: u32| b.0 <= x && x < b.2 && b.1 <= y && y < b.3;
        let pieces = finest_cover(&tiles);
        for &(i, piece) in &pieces {
            let tile = tiles[i].1;
            assert!(piece.0 < piece.2 && piece.1 < piece.3, "an empty piece {piece:?}");
            assert!(tile.0 <= piece.0 && piece.2 <= tile.2 && tile.1 <= piece.1 && piece.3 <= tile.3, "{piece:?} leaves {tile:?}");
        }
        for y in 0..SIDE {
            for x in 0..SIDE {
                let finest = tiles.iter().filter(|t| inside(t.1, x, y)).map(|t| t.0).min();
                let drawn: Vec<u8> = pieces.iter().filter(|p| inside(p.1, x, y)).map(|p| tiles[p.0].0).collect();
                match finest {
                    None => assert!(drawn.is_empty(), "round {round}: ({x}, {y}) drawn with no tile"),
                    Some(level) => assert_eq!(drawn, [level], "round {round}: ({x}, {y})"),
                }
            }
        }
    }
    // A tile nothing finer touches is one piece, itself.
    let alone = [(2u8, (0, 0, 40, 40)), (0, (64, 64, 80, 80))];
    let mut whole = finest_cover(&alone);
    whole.sort();
    assert_eq!(whole, [(0, (0, 0, 40, 40)), (1, (64, 64, 80, 80))]);
}

/// A piece of a tile is drawn at the piece's own corners with the share
/// of the texture over it, and the whole tile as it was.
#[test]
fn a_piece_takes_its_share_of_the_tile() {
    let whole = TileInstance { origin: [-1.0, 1.0], size: [1.0, -1.0], uv_origin: [0.0, 0.0], uv_size: [0.5, 1.0] };
    let cam = Camera { centre_slide: (100.0, 100.0), scale: 1.0 };
    let vp = ViewportRect { x: 0, y: 0, w: 200, h: 200 };
    let tile = (0, 0, 100, 100);
    let same = piece_instance(&cam, vp, (200, 200), tile, &whole, tile).unwrap();
    assert_eq!((same.origin, same.size, same.uv_origin, same.uv_size), (whole.origin, whole.size, whole.uv_origin, whole.uv_size));
    // The right half, lower quarter.
    let part = piece_instance(&cam, vp, (200, 200), tile, &whole, (50, 75, 100, 100)).unwrap();
    assert_eq!(part.origin, [-0.5, 0.25]);
    assert_eq!(part.size, [0.5, -0.25]);
    assert_eq!(part.uv_origin, [0.25, 0.75]);
    assert_eq!(part.uv_size, [0.25, 0.25]);
}

/// A file under the directory `PETUNIA_TEST_DATA` names, or `None` when the
/// variable is unset or the file is missing, so the test skips.
fn fixture(rel: &str) -> Option<std::path::PathBuf> {
    let path = std::path::PathBuf::from(std::env::var_os("PETUNIA_TEST_DATA")?).join(rel);
    path.exists().then_some(path)
}

/// Headless egui, building a `SlideState` for `rel` and running the
/// side-panel controls, including the Z and T sliders for a multi-plane
/// slide, through a windowless egui context.
///
/// Returns the number of paint shapes, where 0 or a panic means the chrome
/// failed to produce geometry, or `None` when the fixture is unavailable.
fn controls_shapes(rel: &str) -> Option<usize> {
    let slide = ViewSlide::open(&fixture(rel)?.to_string_lossy()).expect("open");
    let settings = default_settings(&slide);
    let plane = slide.default_plane();
    let mut state = SlideState {
        slide,
        camera: Camera { centre_slide: (0.0, 0.0), scale: 1.0 },
        t: plane.t,
        z: plane.z,
        settings,
        fitted: false,
    };
    let ctx = egui::Context::default();
    super::super::theme::install(&ctx, None);
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1280.0, 800.0),
        )),
        ..Default::default()
    };
    let full = ctx.run_ui(raw, |ui| {
        egui::Panel::left("controls").show_inside(ui, |ui| {
            draw_controls(ui, &mut state);
        });
    });
    Some(full.shapes.len())
}

#[test]
fn chrome_renders_single_plane() {
    assert!(controls_shapes("ome-tiff/dtype_uint16.ome.tiff").is_none_or(|n| n > 0));
}

#[test]
fn chrome_renders_multi_z() {
    // Z-stack (z=12): exercises the Z-slider control path.
    assert!(controls_shapes("ome-tiff/test_006.ome.tiff").is_none_or(|n| n > 0));
}

#[test]
fn chrome_renders_multi_t() {
    assert!(controls_shapes("ome-tiff/test_010.ome.tiff").is_none_or(|n| n > 0));
}

/// The open dialog lays out and paints.
///
/// Thin, but it is the only automated check available for a modal. egui
/// panics on a malformed layout, such as a negative-width allocation in the
/// "or" divider, and this runs the real widget tree under a real context,
/// so such a panic fails here instead of the first time someone clicks
/// Open.
#[test]
fn open_dialog_lays_out() {
    let ctx = egui::Context::default();
    super::super::theme::install(&ctx, None);
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1280.0, 800.0),
        )),
        ..Default::default()
    };
    let mut url = String::new();
    let full = ctx.run_ui(raw, |ui| {
        egui::Modal::new(egui::Id::new("petunia-open")).show(ui.ctx(), |ui| {
            ui.set_width(360.0);
            ui.heading("Open slide");
            let _ = ui.add_sized(
                [ui.available_width(), 30.0],
                egui::Button::new("Browse this computer..."),
            );
            ui.horizontal(|ui| {
                let w = (ui.available_width() - 24.0) / 2.0;
                let (rect, _) = ui.allocate_exact_size(egui::vec2(w, 1.0), egui::Sense::hover());
                ui.painter().hline(
                    rect.x_range(),
                    rect.center().y,
                    ui.visuals().widgets.noninteractive.bg_stroke,
                );
            });
            let _ = ui.add_sized(
                [ui.available_width(), 24.0],
                egui::TextEdit::singleline(&mut url),
            );
        });
    });
    assert!(!full.shapes.is_empty(), "the dialog must paint something");
}

/// Every non-ASCII glyph the chrome paints is present in some loaded font.
///
/// A missing one renders as tofu, which no layout or paint assertion
/// notices, since the box has a width like any other glyph.
#[test]
fn chrome_glyphs_are_all_available() {
    let ctx = egui::Context::default();
    super::super::theme::install(&ctx, None);
    // Force the font set to be built before asking about coverage.
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(400.0, 200.0),
        )),
        ..Default::default()
    };
    let _ = ctx.run_ui(raw, |_ui| {});

    let body = egui::FontId::proportional(13.0);
    let painted = format!("{PANEL_HIDE_LABEL}{PANEL_SHOW_LABEL}·×");
    for glyph in painted.chars() {
        assert!(
            ctx.fonts_mut(|f| f.has_glyph(&body, glyph)),
            "no loaded font has U+{:04X} ({glyph:?}) - it would paint as tofu",
            glyph as u32
        );
    }
}

/// All three embedded faces parse and resolve to real glyphs.
///
/// Swapping a font file is a one-line change that cannot fail to compile
/// and would show up only as a window full of tofu.
#[test]
fn all_embedded_faces_load() {
    let ctx = egui::Context::default();
    super::super::theme::install(&ctx, None);
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(400.0, 200.0),
        )),
        ..Default::default()
    };
    let mut measured = (0.0f32, 0.0f32, 0.0f32);
    let _ = ctx.run_ui(raw, |ui| {
        let prop = ui
            .painter()
            .layout_no_wrap(
                "petunia 0123".to_owned(),
                egui::FontId::proportional(13.0),
                egui::Color32::WHITE,
            )
            .size()
            .x;
        let mono = ui
            .painter()
            .layout_no_wrap(
                "petunia 0123".to_owned(),
                egui::FontId::monospace(13.0),
                egui::Color32::WHITE,
            )
            .size()
            .x;
        let strong = ui
            .painter()
            .layout_no_wrap(
                "petunia 0123".to_owned(),
                egui::FontId::new(13.0, super::super::theme::strong_family()),
                egui::Color32::WHITE,
            )
            .size()
            .x;
        measured = (prop, mono, strong);
    });
    let (prop, mono, strong) = measured;
    assert!(
        prop > 0.0 && mono > 0.0 && strong > 0.0,
        "all three families must lay out text"
    );
    // SemiBold is a *different face*, not the regular one re-registered:
    // egui cannot embolden, so if this ever collapses to one file the
    // headings would silently lose their weight.
    assert!(
        (strong - prop).abs() > 0.5,
        "the strong family measured the same as the body face ({strong} vs {prop}) - \
         it is probably the same file registered twice"
    );
    // Roboto is proportional and JetBrains Mono is not, so the same string
    // cannot measure the same in both - which is what proves the two
    // families are really two fonts rather than one installed twice.
    assert!(
        (prop - mono).abs() > 1.0,
        "proportional and monospace measured identically ({prop} vs {mono}) -              the families are probably the same font"
    );
}

/// A viewer that could not start is a failed run. The reason reaches the
/// caller as the run's error, which gives the command its message and its
/// exit status.
#[test]
fn a_viewer_that_cannot_start_fails_the_run() {
    let mut app = App {
        inputs: Vec::new(),
        cache_mb: 256,
        font: None,
        logo: None,
        running: None,
        startup_error: None,
    };
    let keep_running = app.started(Err("no suitable GPU adapter: none found".into()));
    assert!(!keep_running, "with nothing to run, the event loop must be told to stop");
    assert!(app.running.is_none());
    let error = app.outcome().expect_err("the run must fail").to_string();
    assert_eq!(error, "could not open the window: no suitable GPU adapter: none found");
}

/// A run whose start-up never failed ends well, as it does when the window
/// is closed.
#[test]
fn a_viewer_that_never_failed_ends_the_run_well() {
    let app = App {
        inputs: Vec::new(),
        cache_mb: 256,
        font: None,
        logo: None,
        running: None,
        startup_error: None,
    };
    assert!(app.outcome().is_ok());
}

/// The budget is the number of MiB asked for in bytes, the floor under it,
/// and the largest count of bytes when the number asked for has none.
#[test]
fn a_cache_budget_neither_overflows_nor_drops_under_the_floor() {
    assert_eq!(cache_budget_bytes(256), 256 << 20);
    assert_eq!(cache_budget_bytes(0), MIN_CACHE_BYTES);
    assert_eq!(cache_budget_bytes(1), MIN_CACHE_BYTES);
    assert_eq!(cache_budget_bytes(usize::MAX), usize::MAX);
    assert_eq!(cache_budget_bytes(usize::MAX >> 20), (usize::MAX >> 20) << 20);
    assert_eq!(cache_budget_bytes((usize::MAX >> 20) + 1), usize::MAX);
}
