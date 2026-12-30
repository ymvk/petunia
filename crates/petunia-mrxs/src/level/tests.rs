// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use super::paint::linear;
use super::*;
use crate::index::HierEntry;
use crate::manifest;
use crate::positions::Position;

/// A regular-grid slide with no overlap, of `images` x `images` stored
/// images of `side` px and `levels` halving levels, whose camera frame is
/// `divisions` x `divisions` images. A `positioned` slide declares camera
/// positions, so a level's images that span several camera frames are cut
/// into one placement per frame; otherwise each image is placed whole.
fn grid(divisions: u32, images: u32, side: u32, levels: u32, positioned: bool) -> Pyramid {
    let nonhier = if positioned {
        "NONHIER_COUNT = 1\nNONHIER_0_NAME = VIMSLIDE_POSITION_BUFFER\nNONHIER_0_COUNT = 1\n\
         NONHIER_0_SECTION = NONHIER_0_SECTION\nNONHIER_0_VAL_0 = default\n\
         NONHIER_0_VAL_0_SECTION = NONHIER_0_VAL_0_SECTION\n"
    } else {
        "NONHIER_COUNT = 0\n"
    };
    let mut ini = format!(
        "[GENERAL]\nIMAGENUMBER_X = {images}\nIMAGENUMBER_Y = {images}\n\
         CameraImageDivisionsPerSide = {divisions}\n\n\
         [HIERARCHICAL]\nINDEXFILE = Index.dat\nPAGEELEMENTCOUNT = 128\nPAGELENGTH = 2048\n\
         HIER_COUNT = 1\n{nonhier}HIER_0_NAME = Slide zoom level\n\
         HIER_0_COUNT = {levels}\nHIER_0_SECTION = LAYER_0_SECTION\n"
    );
    for k in 0..levels {
        ini += &format!("HIER_0_VAL_{k}_SECTION = LAYER_0_LEVEL_{k}_SECTION\n");
    }
    ini += "\n[DATAFILE]\nFILE_COUNT = 1\nFILE_0 = Data0000.dat\n";
    for k in 0..levels {
        ini += &format!(
            "\n[LAYER_0_LEVEL_{k}_SECTION]\nDIGITIZER_WIDTH = {side}\nDIGITIZER_HEIGHT = {side}\n\
             IMAGE_FORMAT = JPEG\nIMAGE_CONCAT_FACTOR = {}\n",
            u32::from(k > 0)
        );
    }
    Pyramid::from_manifest(&manifest::parse(&ini).expect("parse")).expect("pyramid")
}

/// The level's stored images, one per `image_concat`-th level-0 image.
fn record(pyramid: &Pyramid, level: &PyramidLevel) -> Vec<HierEntry> {
    let (n, c) = (pyramid.images_across, level.image_concat);
    (0..n)
        .step_by(c as usize)
        .flat_map(|y| (0..n).step_by(c as usize).map(move |x| (x, y)))
        .map(|(x, y)| HierEntry { image: y * n + x, offset: 0, length: 0, file: 0 })
        .collect()
}

/// Every placement of a level's `entries`, in the order they paint.
fn build_placements(
    pyramid: &Pyramid,
    level: &PyramidLevel,
    side: u32,
    entries: &[HierEntry],
    positions: Option<&PositionBuffer>,
) -> Result<Vec<Placement>> {
    let placer = Placer::new(pyramid, level, side, side, positions);
    let mut out = Vec::new();
    for entry in entries {
        placer.place(entry, |_, _, p| out.push(p))?;
    }
    Ok(out)
}

/// On a regular grid every stored image is placed whole and side by side,
/// at every level, whatever the camera frame's division count. No image
/// is cropped and nothing is left for the fill colour.
#[test]
fn a_regular_grid_tiles_every_level_for_any_division_count() {
    for divisions in [1, 2, 4] {
        let (images, side) = (8, 64);
        let pyramid = grid(divisions, images, side, 4, false);
        for level in &pyramid.levels {
            let entries = record(&pyramid, level);
            let placed = build_placements(&pyramid, level, side, &entries, None).expect("placements");
            let per_side = images / level.image_concat;
            assert_eq!(placed.len() as u32, per_side * per_side, "divisions {divisions}");
            assert_eq!(level.width, u64::from(per_side * side));
            for p in &placed {
                assert_eq!((u32::from(p.src_width), u32::from(p.src_height)), (side, side));
                assert_eq!((u32::from(p.dst_width), u32::from(p.dst_height)), (side, side), "divisions {divisions}");
                assert_eq!(i64::from(p.pos_x) % i64::from(side), 0);
                assert_eq!(i64::from(p.pos_y) % i64::from(side), 0);
            }
            let mut cells: Vec<(i64, i64)> = placed.iter().map(|p| (i64::from(p.pos_x), i64::from(p.pos_y))).collect();
            cells.sort_unstable();
            cells.dedup();
            assert_eq!(cells.len(), placed.len(), "divisions {divisions}: placements overlap");
        }
    }
}

/// Cut per camera frame, a regular grid's images are cut a fraction of a
/// pixel wide below a few levels, yet each still paints exactly as stored.
/// A cut's start rounds the same way as its position, and sampling from
/// the cut's true start takes back both roundings.
#[test]
fn cuts_a_fraction_of_a_pixel_wide_paint_their_image_whole() {
    let (images, side) = (16, 30);
    let src = source(side, side, |x, y| [(x * 8) as u8, (y * 8) as u8, ((x * 3 + y * 5) * 7) as u8]);
    for divisions in [1, 2, 4] {
        let pyramid = grid(divisions, images, side, 5, true);
        for level in &pyramid.levels {
            let entries = record(&pyramid, level);
            let placed = build_placements(&pyramid, level, side, &entries, None).expect("placements");
            let (w, h) = (level.width as usize, level.height as usize);
            let mut canvas = vec![0; w * h * 3];
            let mut rows: Vec<&mut [u8]> = canvas.chunks_mut(w * 3).collect();
            let mut scratch = Scratch::default();
            let (_, crosses) = Placer::new(&pyramid, level, side, side, None).survey(images / divisions);
            for p in &placed {
                paint(p, &src, (0, 0, w as i64, h as i64), (0, 0), crosses, &mut rows, &mut scratch);
            }
            let fractional = level.tile_w.fract() != 0.0;
            for y in 0..h {
                for x in 0..w {
                    let at = ((y % side as usize) * side as usize + x % side as usize) * 3;
                    assert_eq!(
                        canvas[(y * w + x) * 3..][..3],
                        src.as_slice()[at..at + 3],
                        "divisions {divisions}, level {} (cut {}, fractional {fractional}) at ({x}, {y})",
                        level.level,
                        level.tile_w,
                    );
                }
            }
        }
    }
}

/// A read finds band by band exactly the placements, in exactly the order,
/// that placing the whole level and keeping those under the read finds.
/// The cameras sit off their grid and overlap, some took nothing, the
/// position records stop short of the last cameras, which fall back to
/// the grid, and the index lists entries out of order. Images are placed
/// whole or cut per camera frame.
#[test]
fn bands_find_what_a_whole_level_places() {
    for (divisions, positioned) in [1, 2, 4].into_iter().flat_map(|d| [(d, false), (d, true)]) {
        let (images, side) = (32, 64);
        let pyramid = grid(divisions, images, side, 5, positioned);
        let (cameras, step) = (images / divisions, (side * divisions - 10) as i32);
        let off = |k: u32| (k * 7919 % 23) as i32 - 11;
        let mut positions: Vec<Position> = (0..cameras * cameras)
            .map(|cp| Position { flag: 1, x: (cp % cameras) as i32 * step + off(cp), y: (cp / cameras) as i32 * step + off(cp + 5) })
            .collect();
        for cp in (3..positions.len()).step_by(17) {
            positions[cp] = Position { flag: 0, x: 0, y: 0 };
        }
        positions.truncate(positions.len() - (cameras as usize).div_ceil(2));
        let buf = PositionBuffer { positions, compressed: false, has_meaningful_flags: true };
        for level in &pyramid.levels {
            let mut entries = record(&pyramid, level);
            for i in (0..entries.len().saturating_sub(5)).step_by(13) {
                entries.swap(i, i + 5);
            }
            let whole = build_placements(&pyramid, level, side, &entries, Some(&buf)).expect("placements");
            let placer = Placer::new(&pyramid, level, side, side, Some(&buf));
            let bands = Placements::new(&placer, &entries);
            let (w, h) = (level.width as i64, level.height as i64);
            let mut rects = vec![(0, 0, w, h), (0, 0, 1, 1), (w - 1, h - 1, w, h), (-9, -9, 4, 4), (w / 3, h / 3, w / 3 + 37, h / 3 + 29)];
            rects.extend((-8..h + 8).step_by(7).map(|y| (0, y, w, y + 5)));
            for rect in rects {
                let want: Vec<Placement> = whole.iter().filter(|p| p.meets(rect)).copied().collect();
                let got = bands.meeting(&placer, rect).expect("meeting");
                assert_eq!(got, want, "divisions {divisions}, positioned {positioned}, level {}, {rect:?}", level.level);
            }
            assert_eq!(bands.count(&placer).expect("count"), whole.len());
        }
    }
}

/// A `w` x `h` RGB source whose pixel at column `x`, row `y` is `px(x, y)`.
fn source(w: u32, h: u32, px: impl Fn(u32, u32) -> [u8; 3]) -> Array {
    let data = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).flat_map(|(x, y)| px(x, y)).collect();
    Array::from_raw(data, [1, 1, h, w, 3], ChannelStorage::Interleaved, SampleType::U8).expect("source")
}

/// A placement at (`x`, `y`), `shift` past it, cut to `src` and owning a
/// `dst` slot.
fn placed(pos: (i32, i32), shift: (i8, i8), src: (u16, u16, u16, u16), dst: (u16, u16)) -> Placement {
    Placement {
        file: 0,
        offset: 0,
        length: 0,
        pos_x: pos.0,
        pos_y: pos.1,
        src_x: src.0,
        src_y: src.1,
        src_width: src.2,
        src_height: src.3,
        dst_width: dst.0,
        dst_height: dst.1,
        shift_x: shift.0,
        shift_y: shift.1,
    }
}

#[test]
fn a_second_request_is_told_from_a_first() {
    let seen = Seen::new();
    // Unit 0 is not the empty slot.
    assert!(!seen.again(0));
    assert!(seen.again(0));
    let unit = (3u64 << 32) | 4096;
    assert!(!seen.again(unit));
    assert!(seen.again(unit));
    assert!(seen.again(unit));
    // A walk meets each image once, and none of them is taken for a
    // second request.
    let fresh = Seen::new();
    assert!((0..10_000u64).all(|k| !fresh.again(k << 13)));
}

/// The RGB pixels `p` paints into a canvas of the region `rect`, zeroes
/// where it paints nothing.
fn painted(p: &Placement, src: &Array, rect: (i64, i64, i64, i64)) -> Vec<u8> {
    let w = (rect.2 - rect.0) as usize * 3;
    let mut canvas = vec![0; w * (rect.3 - rect.1) as usize];
    let mut rows: Vec<&mut [u8]> = canvas.chunks_mut(w).collect();
    paint(p, src, rect, (0, 0), (false, false), &mut rows, &mut Scratch::default());
    canvas
}

/// Every shift's two taps weigh 128 in all and sample the point `shift`
/// 128ths of a pixel before the pixel.
#[test]
fn linear_taps_sample_the_shifted_point() {
    for shift in i8::MIN..=i8::MAX {
        let taps = linear(shift);
        assert_eq!(taps.w.iter().map(|&w| u32::from(w)).sum::<u32>(), 128, "shift {shift}");
        assert_eq!(taps.first * 128 + i64::from(taps.w[1]), -i64::from(shift), "shift {shift}");
    }
}

/// A flat cut paints flat at any shift, though the pixels around it in
/// its image differ, because a placement samples only its own cut.
#[test]
fn a_shifted_placement_samples_only_its_cut() {
    let src = source(24, 20, |x, y| if (3..17).contains(&x) && (2..15).contains(&y) { [200, 90, 30] } else { [0, 255, 0] });
    for shift in [(64, 0), (0, -64), (-64, 64), (37, -51), (-1, 1), (127, -128), (-100, 90)] {
        let p = placed((5, 7), shift, (3, 2, 14, 13), (15, 14));
        let canvas = painted(&p, &src, (0, 0, 30, 30));
        for y in 0..30 {
            for x in 0..30 {
                let inside = (5..20).contains(&x) && (7..21).contains(&y);
                let want = if inside { [200, 90, 30] } else { [0, 0, 0] };
                assert_eq!(canvas[(y * 30 + x) * 3..][..3], want, "shift {shift:?} at ({x}, {y})");
            }
        }
    }
}

/// On a ramp, a half-pixel shift paints the midpoints and a quarter-pixel
/// one the points a quarter of the way along, exactly; the first pixel's
/// left tap repeats the cut's edge.
#[test]
fn a_shift_samples_between_source_pixels() {
    let src = source(30, 4, |x, _| [4 * x as u8, 2 * x as u8, 0]);
    let half = painted(&placed((0, 0), (-64, 0), (0, 0, 30, 4), (28, 4)), &src, (0, 0, 28, 4));
    let quarter = painted(&placed((0, 0), (32, 0), (0, 0, 30, 4), (28, 4)), &src, (0, 0, 28, 4));
    for y in 0..4 {
        for x in 0..28 {
            assert_eq!(half[(y * 28 + x) * 3..][..2], [4 * x as u8 + 2, 2 * x as u8 + 1], "({x}, {y})");
            // A quarter of 2 per pixel is a half, which rounds up.
            let want = if x == 0 { [0, 0] } else { [4 * x as u8 - 1, 2 * x as u8] };
            assert_eq!(quarter[(y * 28 + x) * 3..][..2], want, "({x}, {y})");
        }
    }
}

/// A placement that crosses samples its image past its cut, shifted or
/// not, where one that does not repeats the cut's edge.
#[test]
fn a_crossing_placement_samples_past_its_cut() {
    let src = source(30, 4, |x, _| [4 * x as u8, 0, 0]);
    let paint_with = |p: &Placement, crosses| {
        let mut canvas = [0; 12 * 3];
        let mut rows: Vec<&mut [u8]> = canvas.chunks_mut(12 * 3).collect();
        paint(p, &src, (0, 0, 12, 1), (0, 0), crosses, &mut rows, &mut Scratch::default());
        canvas.chunks(3).map(|px| px[0]).collect::<Vec<u8>>()
    };
    // Half a pixel back from a cut starting at column 10: the first pixel
    // falls between columns 9 and 10.
    let shifted = placed((0, 0), (64, 0), (10, 0, 8, 4), (8, 1));
    assert_eq!(paint_with(&shifted, (true, false))[0], 38);
    assert_eq!(paint_with(&shifted, (false, false))[0], 40);
    // A slot a pixel wider than its cut ends on column 18 or repeats 17.
    let wide = placed((0, 0), (0, 0), (10, 0, 8, 4), (9, 1));
    assert_eq!(paint_with(&wide, (true, false))[8], 72);
    assert_eq!(paint_with(&wide, (false, false))[8], 68);
}

/// A level cut per camera frame crosses on each axis where the frames
/// overlap by under a pixel at its scale, and on both without positions.
/// Cameras that took nothing do not count towards the step.
#[test]
fn frames_cross_where_they_overlap_by_under_a_pixel() {
    let (divisions, images, side) = (2, 64, 64);
    let pyramid = grid(divisions, images, side, 7, true);
    let cameras = images / divisions;
    let frame = (side * divisions) as i32;
    let mut positions: Vec<Position> = (0..cameras * cameras)
        .map(|cp| Position { flag: 1, x: (cp % cameras) as i32 * (frame - 10), y: (cp / cameras) as i32 * (frame - 40) })
        .collect();
    for cp in (5..positions.len()).step_by(11) {
        positions[cp] = Position { flag: 0, x: 0, y: 0 };
    }
    let buf = PositionBuffer { positions, compressed: false, has_meaningful_flags: true };
    for level in &pyramid.levels {
        let (_, crosses) = Placer::new(&pyramid, level, side, side, Some(&buf)).survey(cameras);
        let cut = level.tiles_per_image > 1;
        let concat = f64::from(level.image_concat);
        assert_eq!(crosses, (cut && 10.0 / concat < 1.0, cut && 40.0 / concat < 1.0), "level {}", level.level);
        let (_, crosses) = Placer::new(&pyramid, level, side, side, None).survey(cameras);
        assert_eq!(crosses, (cut, cut), "level {}", level.level);
    }
}

/// A shifted placement paints the same pixels read in pieces as read
/// whole, since what it paints depends on the canvas position alone.
#[test]
fn a_shifted_placement_reads_the_same_in_pieces() {
    let src = source(40, 36, |x, y| [(x * 7 + y * 3) as u8, (x * x + y) as u8, ((x ^ y) * 9) as u8]);
    for shift in [(37, -51), (-64, 0), (0, 64), (1, -1), (-128, 127), (100, -90)] {
        let p = placed((6, 4), shift, (4, 5, 31, 28), (29, 26));
        let whole = painted(&p, &src, (0, 0, 40, 36));
        for rect in [(0, 0, 40, 17), (0, 17, 40, 36), (0, 0, 13, 36), (13, 0, 40, 36), (9, 11, 21, 23), (34, 29, 35, 30)] {
            let part = painted(&p, &src, rect);
            let w = (rect.2 - rect.0) as usize;
            for y in 0..(rect.3 - rect.1) as usize {
                for x in 0..w {
                    let at = ((y + rect.1 as usize) * 40 + x + rect.0 as usize) * 3;
                    assert_eq!(part[(y * w + x) * 3..][..3], whole[at..at + 3], "shift {shift:?}, {rect:?} at ({x}, {y})");
                }
            }
        }
    }
}
