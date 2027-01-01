// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Tests of the decode pipeline, most over small codestreams made here.

use super::*;
use crate::codestream::{SizComponent, SizSegment};

/// A tile made in one pass from the unrounded planes is the tile of the
/// planes rounded first, level shifted and upsampled: one and three
/// components, full size, half width at even and odd widths, half both
/// ways and a third of the width, unsigned 8 and 12 bits and signed 8, ties,
/// samples too large for the quick rounding and NaN, on one thread and three.
#[test]
fn a_tile_from_unrounded_planes_is_the_tile_of_rounded_samples() {
    let mut seed = 0x6A09_E667_F3BC_C908u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // Forty rows split into three strips on three threads.
    for (w, h) in [(16u32, 9u32), (17, 8), (5, 3), (1, 4), (13, 40)] {
        let (half, third, half_h) = (w.div_ceil(2), w.div_ceil(3), h.div_ceil(2));
        let layouts: [&[(u32, u32)]; 6] = [
            &[(w, h)],
            &[(w, h), (w, h), (w, h)],
            &[(w, h), (half, h), (half, h)],
            &[(w, h), (half, half_h), (half, half_h)],
            &[(w, h), (third, h), (third, h)],
            &[(half, h)],
        ];
        for dims in layouts {
            for (bit_depth, is_signed) in [(8u8, false), (12, false), (8, true)] {
                for threads in [1, 3] {
                    let comps: Vec<ImageComponent> = dims
                        .iter()
                        .map(|&(width, height)| ImageComponent {
                            bit_depth,
                            is_signed,
                            samples: Vec::new(),
                            width,
                            height,
                        })
                        .collect();
                    let mut sample = || match next() % 40 {
                        0 => f32::NAN,
                        1 => 9.0e6,
                        2 => -3.0e7,
                        3 => (next() % 600) as f32 - 300.5,
                        _ => (next() % 9_000) as f32 / 7.0 - 650.0,
                    };
                    let planes: Vec<Vec<f32>> =
                        dims.iter().map(|&(cw, ch)| (0..cw * ch).map(|_| sample()).collect()).collect();
                    let image = || Image { width: dims[0].0, height: dims[0].1, components: comps.clone(), mct_applied: false };
                    let deferred = |planes: Vec<Vec<f32>>| Deferred { level: true, planes, ..Deferred::default() };
                    let img = image();
                    let mut fused = deferred(planes.clone());
                    let got = crate::with_threads(threads, || planes_u8(&img, &mut fused, false)).unwrap().unwrap();
                    let mut img = image();
                    finish(&mut img, deferred(planes)).unwrap();
                    let want = tile_u8(&img).unwrap();
                    assert_eq!(got.data, want.data, "{w} x {h}, {dims:?}, {bit_depth} bits, signed {is_signed}");
                }
            }
        }
    }
}

fn tiny_header() -> CodestreamHeader {
    CodestreamHeader {
        siz: SizSegment {
            rsiz: 0,
            xsiz: 16,
            ysiz: 16,
            xosiz: 0,
            yosiz: 0,
            xtsiz: 16,
            ytsiz: 16,
            xtosiz: 0,
            ytosiz: 0,
            components: vec![SizComponent {
                ssiz: 7,
                xrsiz: 1,
                yrsiz: 1,
            }],
        },
        cod: None,
        qcd: None,
        qcc: std::collections::HashMap::new(),
        rgn: std::collections::HashMap::new(),
        coc: std::collections::HashMap::new(),
        ppm: vec![],
        poc: vec![],
        comments: vec![],
        after_main_header: 0,
    }
}

#[test]
fn unsupported_progression_order_rejected() {
    let mut header = tiny_header();
    header.cod = Some(CodSegment {
        scod: 0,
        progression_order: 7, // > 4 -> rejected
        num_layers: 1,
        mct: 0,
        num_decomposition_levels: 0,
        code_block_width_exp: 4,
        code_block_height_exp: 4,
        code_block_style: 0,
        transform: 1,
        precinct_sizes: None,
    });
    let err = check_supported(&header).unwrap_err();
    assert!(matches!(err, DecodeError::Unsupported(_)));
}

/// Data-free reject test, where a buffer that does not open with a
/// JPEG-2000 SOC
/// marker (or a valid JP2 box) must surface as `DecodeError`, never a
/// panic.
///
/// Lives in-source so it runs without any fixture data.
#[test]
fn invalid_bytes_rejected_cleanly() {
    let bytes = [0u8; 32];
    assert!(decode_any(&bytes).is_err());
}

/// A codestream of one tile whose packets are all empty, so that every
/// sample is the middle of its range.
struct Flat {
    /// Xsiz to YTOsiz, in the order of the SIZ segment.
    grid: [u32; 8],
    /// Ssiz, XRsiz and YRsiz of each component.
    comps: Vec<[u8; 3]>,
    mct: u8,
    levels: u8,
    /// The code-block exponents, two less than the powers.
    cblk: [u8; 2],
    qcd: Vec<u8>,
    order: u8,
    layers: u16,
    /// The precinct exponents of each resolution, or none for the largest.
    precincts: Vec<u8>,
    /// Whole segments for the main header and the tile-part's.
    main: Vec<u8>,
    tile: Vec<u8>,
    /// The packets, more than enough empty ones as it comes.
    body: Vec<u8>,
}

impl Default for Flat {
    fn default() -> Flat {
        Flat {
            grid: [64, 64, 0, 0, 64, 64, 0, 0],
            comps: vec![[7, 1, 1]],
            mct: 0,
            levels: 2,
            cblk: [4, 4],
            qcd: [vec![0x40], vec![9 << 3; 7]].concat(),
            order: 0,
            layers: 1,
            precincts: vec![],
            main: vec![],
            tile: vec![],
            body: vec![0; 4096],
        }
    }
}

fn segment(marker: u16, body: &[u8]) -> Vec<u8> {
    [&marker.to_be_bytes()[..], &(body.len() as u16 + 2).to_be_bytes(), body].concat()
}

impl Flat {
    fn bytes(&self) -> Vec<u8> {
        let grid = self.grid.iter().flat_map(|v| v.to_be_bytes());
        let siz: Vec<u8> = [0, 0]
            .into_iter()
            .chain(grid)
            .chain((self.comps.len() as u16).to_be_bytes())
            .chain(self.comps.iter().copied().flatten())
            .collect();
        let [high, low] = self.layers.to_be_bytes();
        let style = u8::from(!self.precincts.is_empty());
        let cod = [style, self.order, high, low, self.mct, self.levels, self.cblk[0], self.cblk[1], 0, 1];
        let cod = [&cod[..], &self.precincts].concat();
        let psot = (12 + self.tile.len() + 2 + self.body.len()) as u32;
        let sot = [&[0, 0][..], &psot.to_be_bytes(), &[0, 1]].concat();
        [
            &[0xFF, 0x4F][..],
            &segment(crate::markers::SIZ, &siz),
            &segment(crate::markers::COD, &cod),
            &segment(crate::markers::QCD, &self.qcd),
            &self.main,
            &segment(crate::markers::SOT, &sot),
            &self.tile,
            &[0xFF, 0x93],
            &self.body,
            &[0xFF, 0xD9],
        ]
        .concat()
    }

    /// The stream decodes, on one thread and on several, to grey components
    /// of the sizes `sizes`.
    fn is_grey(&self, what: &str, sizes: &[(u32, u32)]) {
        let bytes = self.bytes();
        for threads in [1, 4] {
            let img = crate::with_threads(threads, || decode_any(&bytes))
                .unwrap_or_else(|e| panic!("{what}, {threads} threads: {e}"));
            assert_eq!(img.components.iter().map(|c| (c.width, c.height)).collect::<Vec<_>>(), sizes, "{what}");
            for c in &img.components {
                assert_eq!(c.samples.len(), c.width as usize * c.height as usize, "{what}");
                assert!(c.samples.iter().all(|&s| s == 128), "{what}");
            }
            let tile = crate::with_threads(threads, || decode_tile_u8(&bytes))
                .unwrap_or_else(|e| panic!("{what}, 8 bits, {threads} threads: {e}"));
            assert_eq!((tile.width, tile.height), sizes[0], "{what}");
            assert!(tile.data.iter().all(|&s| s == 128), "{what}");
        }
    }

    fn is_refused(&self, what: &str) {
        let bytes = self.bytes();
        for threads in [1, 4] {
            assert!(crate::with_threads(threads, || decode_any(&bytes)).is_err(), "{what}");
            assert!(crate::with_threads(threads, || decode_tile_u8(&bytes)).is_err(), "{what}, 8 bits");
        }
    }
}

#[test]
fn a_coding_style_out_of_range_is_refused_in_every_header() {
    // The style of component 0: Scoc, the levels, the exponents, the
    // style, the transform and the precincts.
    let coc = |rest: &[u8]| segment(crate::markers::COC, &[&[0], rest].concat());
    let grey = [(64, 64)];
    Flat::default().is_grey("no COC", &grey);
    for (what, rest, good) in [
        ("one level", &[0u8, 1, 4, 4, 0, 1][..], true),
        ("precincts", &[1, 2, 4, 4, 0, 1, 0x77, 0x88, 0x99], true),
        ("40 levels", &[0, 40, 4, 4, 0, 1], false),
        ("a precinct of no width", &[1, 2, 4, 4, 0, 1, 0x88, 0x80, 0x88], false),
        ("a code-block of 8,192 samples", &[0, 1, 5, 4, 0, 1], false),
        ("a segment cut short", &[0, 1, 4, 4, 0], false),
    ] {
        for (place, main, tile) in [("main", coc(rest), vec![]), ("tile", vec![], coc(rest))] {
            let stream = Flat { main, tile, ..Flat::default() };
            let what = format!("{what} in the {place} header");
            if good { stream.is_grey(&what, &grey) } else { stream.is_refused(&what) }
        }
    }
}

/// The precincts of 64 by 64 samples in two levels, of one sample each in
/// the lowest resolution and of two by two above it. The lower resolutions
/// have 256 each and the last 1,024.
const SMALLEST: [u8; 3] = [0x00, 0x11, 0x11];

/// Every packet has a header of a byte or more, so that data of fewer bytes
/// than precincts is refused, before any state is made for them.
#[test]
fn more_precincts_than_the_packet_headers_have_bytes_are_refused() {
    let ppt = |n: usize| segment(crate::markers::PPT, &vec![0; n + 1]);
    let ppm = |n: usize| {
        let headers = [&[0][..], &(n as u32).to_be_bytes(), &vec![0; n]].concat();
        segment(crate::markers::PPM, &headers)
    };
    for (order, threads) in (0..=4u8).flat_map(|o| [(o, 1), (o, 4)]) {
        let base = || Flat { order, precincts: SMALLEST.to_vec(), ..Flat::default() };
        let kinds: [(&str, &dyn Fn(usize) -> Flat); 3] = [
            ("in the body", &|n| Flat { body: vec![0; n], ..base() }),
            ("in the tile-part's header", &|n| Flat { tile: ppt(n), ..base() }),
            ("in the main header", &|n| Flat { main: ppm(n), ..base() }),
        ];
        for (what, stream) in kinds {
            let what = format!("packet headers {what}, order {order}, {threads} threads");
            let of = |n| crate::with_threads(threads, || decode_any(&stream(n).bytes()));
            let img = of(1536).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(img.components[0].samples.iter().all(|&s| s == 128), "{what}");
            let refused = of(1535).unwrap_err().to_string();
            assert!(refused.contains("fewer bytes than the tile has precincts"), "{what}: {refused}");
        }
    }
    // The packets of a second layer come after, and are found missing there.
    let of = |n| decode_any(&Flat { layers: 2, precincts: SMALLEST.to_vec(), body: vec![0; n], ..Flat::default() }.bytes());
    assert!(of(3072).is_ok());
    assert!(of(3071).unwrap_err().to_string().contains("packet-header bit read"));
}

/// Resolutions the packets leave out decode as blank, however many precincts
/// the header gives them and however little data there is.
#[test]
fn resolutions_without_packets_need_no_data() {
    let grey = [(64, 64)];
    let small = |body| Flat { precincts: SMALLEST.to_vec(), body: vec![0; body], ..Flat::default() };
    // RS, CS, LYE, RE, CE and the order: the lowest resolution alone.
    let poc = |order| segment(crate::markers::POC, &[0, 0, 0, 1, 1, 1, order]);
    for order in 0..=4 {
        let what = format!("a progression of one resolution, order {order}");
        Flat { main: poc(order), ..small(256) }.is_grey(&what, &grey);
        Flat { tile: poc(order), ..small(256) }.is_grey(&what, &grey);
        Flat { main: poc(order), ..small(255) }.is_refused(&what);
    }
}

/// An image of `comps` components of 8 by 8 samples in two layers, each
/// component of one block that both layers add a byte to. `packets` names the
/// component and the layer of each packet, in the order they come.
fn two_layers(comps: usize, packets: impl Iterator<Item = (usize, usize)>) -> Flat {
    let body = packets
        .flat_map(|(c, layer)| {
            // Not empty, included, no zero bit-planes, one pass, and a length of
            // one in three bits. Then included again, and the same.
            let header = packet_header(["11100001", "1100001"][layer]);
            [header, vec![(c * 37 % 64 + layer) as u8]].concat()
        })
        .collect();
    Flat { grid: [8, 8, 0, 0, 8, 8, 0, 0], comps: vec![[7, 1, 1]; comps], levels: 0, layers: 2, body, ..Flat::default() }
}

/// The samples of each component of `stream`, on one thread and on four, and
/// none of them flat.
fn read_through(stream: &Flat, what: &str) -> Vec<Vec<i32>> {
    let bytes = stream.bytes();
    let [one, four] = [1, 4].map(|threads| {
        let img = crate::with_threads(threads, || decode_any(&bytes)).unwrap_or_else(|e| panic!("{what}, {threads} threads: {e}"));
        img.components.into_iter().map(|c| c.samples).collect::<Vec<_>>()
    });
    assert_eq!(one, four, "{what}");
    for (c, samples) in one.iter().enumerate() {
        assert!(samples.iter().any(|&s| s != 128), "{what}: component {c} was not read");
    }
    one
}

/// A progression whose end component is 0 runs to component 256 (Table A.32),
/// which is all of them in an image whose component numbers take a byte, in the
/// main header and in a tile-part's.
#[test]
fn a_progression_that_ends_at_component_zero_reads_to_the_last() {
    // RS, CS, LYE, RE, CE and the order.
    let poc = |volumes: &[[u8; 7]]| segment(crate::markers::POC, &volumes.concat());
    for order in 0..=4 {
        // With one block a component, the last three orders take both layers of
        // a component together.
        let by_component = order > 1;
        let packets = |comps: usize| -> Vec<(usize, usize)> {
            let all = (0..2).flat_map(move |l| (0..comps).map(move |c| (c, l)));
            let mut all: Vec<_> = all.collect();
            if by_component {
                all.sort();
            }
            all
        };
        let plain = Flat { order, ..two_layers(3, packets(3).into_iter()) };
        let want = read_through(&plain, "no progression change");
        let tile = decode_tile_u8(&plain.bytes()).unwrap().data;
        for (what, volumes) in [
            ("the end stated", vec![[0, 0, 0, 2, 1, 3, order]]),
            ("an end of 255", vec![[0, 0, 0, 2, 1, 255, order]]),
            ("an end of 0", vec![[0, 0, 0, 2, 1, 0, order]]),
            // A volume that starts past the last component holds no packets.
            ("a start past the last", vec![[0, 3, 0, 2, 1, 0, order], [0, 200, 0, 2, 1, 0, order], [0, 0, 0, 2, 1, 0, order]]),
        ] {
            // The COD's own order, which the POC overrides, takes them otherwise.
            let cod = if by_component { 0 } else { 4 };
            let of = |main: Vec<u8>, in_tile: Vec<u8>| Flat { order: cod, main, tile: in_tile, ..two_layers(3, packets(3).into_iter()) };
            let other = poc(&[[0, 0, 0, 1, 1, 1, order]]);
            for (place, stream) in [
                ("main header", of(poc(&volumes), vec![])),
                ("tile-part header", of(vec![], poc(&volumes))),
                ("tile-part header over the main one", of(other, poc(&volumes))),
            ] {
                let what = format!("{what} in the {place}, order {order}");
                assert_eq!(read_through(&stream, &what), want, "{what}");
                assert_eq!(decode_tile_u8(&stream.bytes()).unwrap().data, tile, "{what}, 8 bits");
            }
        }
        // 256 components, the most whose numbers take a byte. Their end has no
        // other code.
        let plain = Flat { order, ..two_layers(256, packets(256).into_iter()) };
        let changed = Flat { main: poc(&[[0, 0, 0, 2, 1, 0, order]]), ..two_layers(256, packets(256).into_iter()) };
        assert_eq!(read_through(&changed, "256 components"), read_through(&plain, "256 components, no change"), "order {order}");
    }
}

/// Where component numbers take two bytes, an end component of 0 is still 256.
#[test]
fn a_wide_end_component_of_zero_is_component_256() {
    let poc = |volumes: &[(u16, u16, u16, u8)]| {
        // RS, CS, LYE, RE, CE and the order.
        let entry = |&(cs, lye, ce, order): &(u16, u16, u16, u8)| {
            [&[0][..], &cs.to_be_bytes(), &lye.to_be_bytes(), &[1], &ce.to_be_bytes(), &[order]].concat()
        };
        segment(crate::markers::POC, &volumes.iter().flat_map(entry).collect::<Vec<_>>())
    };
    // The first layer of the first 256 components, and then all that is left
    // one component after the other, both layers of the last 44 among it.
    let first = (0..256).map(|c| (c, 0));
    let rest = (0..256).map(|c| (c, 1)).chain((256..300).flat_map(|c| [(c, 0), (c, 1)]));
    let of = |ce: u16| Flat { main: poc(&[(0, 1, ce, 0), (0, 2, 16_384, 4)]), ..two_layers(300, first.clone().chain(rest.clone())) };
    let plain = two_layers(300, (0..2).flat_map(|l| (0..300).map(move |c| (c, l))));
    let want = read_through(&plain, "no progression change");
    assert_eq!(read_through(&of(256), "an end of 256"), want);
    assert_eq!(read_through(&of(0), "an end of 0"), want);
    // To the last component it is another stream.
    let other = decode_any(&of(300).bytes()).map(|img| img.components.into_iter().map(|c| c.samples).collect::<Vec<_>>());
    assert!(other.is_err() || other.is_ok_and(|other| other != want));
}

/// A tile has one layer or more, in the main header and in a tile-part's.
#[test]
fn a_coding_style_of_no_layers_is_refused() {
    let cod = |layers: u16| segment(crate::markers::COD, &[&[0, 0][..], &layers.to_be_bytes(), &[0, 2, 4, 4, 0, 1]].concat());
    Flat { layers: 0, ..Flat::default() }.is_refused("no layers");
    Flat { layers: 0, body: vec![], ..Flat::default() }.is_refused("no layers and no data");
    Flat { tile: cod(0), ..Flat::default() }.is_refused("no layers in a tile-part");
    Flat { tile: cod(1), ..Flat::default() }.is_grey("one layer in a tile-part", &[(64, 64)]);
}

/// The packets run over the resolutions of the component with the most
/// levels, which a component's own coding style can give more of than the
/// tile's.
#[test]
fn packets_are_read_for_the_resolutions_a_component_adds() {
    let grey = [(64, 64)];
    // One level in the tile and two in its component: 256, 256 and 1,024
    // precincts.
    let coc = [&[0, 1, 2, 4, 4, 0, 1][..], &SMALLEST].concat();
    let stream = |body| Flat {
        levels: 1,
        precincts: vec![0xFF; 2],
        main: segment(crate::markers::COC, &coc),
        body: vec![0; body],
        ..Flat::default()
    };
    stream(1536).is_grey("a component of more levels", &grey);
    stream(1535).is_refused("a component of more levels");
    // No level in the tile and one in its component, in each order: an empty
    // packet for the lowest resolution, and one for the next whose first
    // band has a block of one pass in one byte.
    let coc = segment(crate::markers::COC, &[0, 0, 1, 4, 4, 0, 1]);
    let packets = [vec![0], packet_header("1110000100"), vec![0x55]].concat();
    for order in 0..=4 {
        let of = |main: Vec<u8>, body: &[u8]| {
            let stream = Flat { grid: [16, 16, 0, 0, 16, 16, 0, 0], levels: 0, order, main, body: body.to_vec(), ..Flat::default() };
            decode_any(&stream.bytes())
        };
        let flat = of(vec![], &packets).unwrap();
        assert!(flat.components[0].samples.iter().all(|&s| s == 128), "order {order}");
        let img = of(coc.clone(), &packets).unwrap();
        assert!(img.components[0].samples.iter().any(|&s| s != 128), "order {order}: the block's samples are missing");
        // The packet that holds the block is read to its end.
        let cut = of(coc.clone(), &packets[..packets.len() - 1]).unwrap_err().to_string();
        assert!(cut.contains("code-block segment body"), "order {order}: {cut}");
    }
}

/// A tile's data of 4 GiB or more is refused, since its segments are kept
/// as 32-bit offsets.
#[test]
fn a_tile_of_more_bytes_than_an_offset_counts_is_refused() {
    assert!(offsets_fit(0).is_ok());
    assert!(offsets_fit(u32::MAX as usize).is_ok());
    #[cfg(target_pointer_width = "64")]
    for body in [1usize << 32, usize::MAX] {
        assert!(matches!(offsets_fit(body), Err(DecodeError::Unsupported(_))), "{body}");
    }
}

/// The bytes of a packet header of `bits`, with a zero stuffed after each
/// byte of ones.
fn packet_header(bits: &str) -> Vec<u8> {
    let mut out = vec![0u8];
    let mut left = 8;
    for bit in bits.bytes() {
        if left == 0 {
            left = if out.last() == Some(&0xFF) { 7 } else { 8 };
            out.push(0);
        }
        left -= 1;
        *out.last_mut().unwrap() |= (bit - b'0') << left;
    }
    out
}

/// A block's length in a second layer is up to 32 bits, which added to the
/// first layer's overflow 32.
#[test]
fn a_length_past_the_data_is_refused_in_a_later_layer() {
    // Not empty, included, no zero bit-planes, one pass, and a length of
    // one in three bits; then its byte.
    let first = [packet_header("11100001"), vec![0x55]].concat();
    // Included again, one pass, and 29 bits more for the length.
    let second = |len: u32| packet_header(&format!("110{}0{len:032b}", "1".repeat(29)));
    let stream = |len, more: usize| {
        let body = [first.clone(), second(len), vec![0x55; more]].concat();
        Flat { grid: [16, 16, 0, 0, 16, 16, 0, 0], levels: 0, layers: 2, body, ..Flat::default() }.bytes()
    };
    for threads in [1, 4] {
        let of = |len, more| crate::with_threads(threads, || decode_any(&stream(len, more)));
        assert!(of(3, 3).is_ok(), "{threads} threads");
        for (len, more) in [(4, 3), (u32::MAX, 0), (u32::MAX, 3)] {
            let e = of(len, more).unwrap_err().to_string();
            assert!(e.contains("code-block segment body"), "{len} bytes, {threads} threads: {e}");
        }
    }
}

#[test]
fn a_segment_cut_short_is_named_with_its_place() {
    let at = |bytes: &[u8]| match decode_any(bytes) {
        Err(DecodeError::Truncated { at, pos }) => (at, pos),
        other => panic!("{:?}", other.map(|i| i.width)),
    };
    // Past SOC and SIZ is the COD, whose contents start at its fifth byte.
    let good = Flat::default().bytes();
    let cod = 2 + 2 + 41;
    assert_eq!(good[cod..cod + 2], crate::markers::COD.to_be_bytes());
    let short = [&good[..cod], &segment(crate::markers::COD, &[0; 9])].concat();
    assert_eq!(at(&[&short[..], &good[cod + 14..]].concat()), ("COD", cod + 4));
    // The tile-part's header follows the 12 bytes of its SOT.
    let header = good.windows(2).position(|w| w == [0xFF, 0x90]).unwrap() + 12;
    for (marker, body, want) in [
        (crate::markers::COD, &[0; 9][..], ("COD", header + 4)),
        (crate::markers::COC, &[0, 0, 1], ("COC", header + 5)),
        (crate::markers::QCD, &[], ("QCD", header + 4)),
        (crate::markers::QCD, &[0x40], ("QCD step sizes", header + 4)),
        (crate::markers::QCC, &[0, 0x40], ("QCD step sizes", header + 5)),
    ] {
        assert_eq!(at(&Flat { tile: segment(marker, body), ..Flat::default() }.bytes()), want);
        let after = [segment(crate::markers::COM, &[0; 6]), segment(marker, body)].concat();
        assert_eq!(at(&Flat { tile: after, ..Flat::default() }.bytes()), (want.0, want.1 + 10));
    }
}

#[test]
fn code_blocks_past_the_standards_sizes_are_refused() {
    for (w, h, good) in [(4, 4, true), (0, 8, true), (8, 0, true), (0, 0, true), (9, 0, false), (0, 9, false), (5, 4, false), (13, 13, false), (255, 255, false), (4, 255, false)] {
        let stream = Flat { cblk: [w, h], ..Flat::default() };
        let what = format!("code-block exponents {w} and {h}");
        if good { stream.is_grey(&what, &[(64, 64)]) } else { stream.is_refused(&what) }
    }
}

#[test]
fn a_grid_that_reaches_the_end_of_32_bits_decodes() {
    const MAX: u32 = u32::MAX;
    for (what, grid, size) in [
        ("a tile past the end", [101, 65, 1, 1, MAX, MAX, 1, 1], (100, 64)),
        ("an image at the end", [MAX, MAX, MAX - 70, MAX - 33, 100, 100, MAX - 90, MAX - 40], (70, 33)),
        ("a tile at the end", [MAX, 64, MAX - 64, 0, 64, 64, MAX - 64, 0], (64, 64)),
    ] {
        Flat { grid, ..Flat::default() }.is_grey(what, &[size]);
    }
}

#[test]
fn quantisation_without_a_step_is_refused() {
    let qcc = |rest: &[u8]| segment(crate::markers::QCC, &[&[0], rest].concat());
    for style in [0x40u8, 0x41, 0x42] {
        Flat { qcd: vec![style], ..Flat::default() }.is_refused("QCD");
        Flat { main: qcc(&[style]), ..Flat::default() }.is_refused("QCC");
        Flat { tile: qcc(&[style]), ..Flat::default() }.is_refused("QCC of a tile");
        Flat { tile: segment(crate::markers::QCD, &[style]), ..Flat::default() }.is_refused("QCD of a tile");
    }
}

#[test]
fn a_component_that_subsampling_leaves_no_samples_is_decoded_as_empty() {
    let comps = vec![[7, 1, 1], [7, 2, 1], [7, 2, 1]];
    // One column at an odd place, which every second one passes over.
    let bytes = Flat { grid: [2, 9, 1, 0, 2, 9, 0, 0], comps: comps.clone(), levels: 1, ..Flat::default() }.bytes();
    for threads in [1, 4] {
        let img = crate::with_threads(threads, || decode_any(&bytes)).unwrap();
        let sizes: Vec<_> = img.components.iter().map(|c| (c.width, c.height, c.samples.len())).collect();
        assert_eq!(sizes, [(1, 9, 9), (0, 9, 0), (0, 9, 0)], "{threads} threads");
    }
    // At an even place each has one.
    Flat { grid: [1, 9, 0, 0, 2, 9, 0, 0], comps, levels: 1, ..Flat::default() }.is_grey("even", &[(1, 9); 3]);
}

#[test]
fn samples_of_32_bits_are_taken_signed_alone() {
    let of = |ssiz| Flat { comps: vec![[ssiz, 1, 1]], ..Flat::default() }.bytes();
    assert!(decode_any(&of(31)).is_err());
    assert!(decode_any(&of(30)).unwrap().components[0].samples.iter().all(|&s| s == 1 << 30));
    assert!(decode_any(&of(0x80 | 31)).unwrap().components[0].samples.iter().all(|&s| s == 0));
}

#[test]
fn wide_tiles_hold_the_stored_values_at_every_depth() {
    for (bits, signed) in (1..=16u8).flat_map(|b| [(b, false), (b, true)]) {
        let ssiz = if signed { 0x80 | (bits - 1) } else { bits - 1 };
        let middle = if signed { 0 } else { 1u16 << (bits - 1) };
        for (comps, tile) in [(1, 64), (3, 64), (1, 24), (3, 24)] {
            let grid = [64, 64, 0, 0, tile, tile, 0, 0];
            let bytes = Flat { grid, comps: vec![[ssiz, 1, 1]; comps], ..Flat::default() }.bytes();
            for threads in [1, 4] {
                let got = crate::with_threads(threads, || decode_tile_u16(&bytes)).unwrap();
                let what = format!("{bits} bits, signed {signed}, {comps} components, tiles of {tile}, {threads} threads");
                assert_eq!(got.data.len(), 64 * 64 * comps * 2, "{what}");
                assert!(got.data.as_chunks::<2>().0.iter().all(|&s| u16::from_le_bytes(s) == middle), "{what}");
            }
        }
    }
    for ssiz in [16u8, 0x80 | 16, 30] {
        let bytes = Flat { comps: vec![[ssiz, 1, 1]], ..Flat::default() }.bytes();
        assert!(matches!(decode_tile_u16(&bytes), Err(DecodeError::Unsupported(_))), "{ssiz:#x}");
    }
}

#[test]
fn an_image_of_no_components_is_refused() {
    Flat { comps: vec![], ..Flat::default() }.is_refused("no components");
    Flat { comps: vec![], mct: 1, ..Flat::default() }.is_refused("no components and a transform");
}

/// A tile is of one component or of three, which its header tells before its
/// data is read.
#[test]
fn components_that_make_no_tile_are_refused_before_the_data() {
    for n in [2, 4, 200] {
        let of = |body| Flat { comps: vec![[7, 1, 1]; n], levels: 0, body, ..Flat::default() }.bytes();
        assert_eq!(decode_any(&of(vec![0; n])).unwrap().components.len(), n);
        for bytes in [of(vec![]), of(vec![0; n])] {
            for refused in [decode_tile_u8(&bytes).err(), decode_tile_u8_ycc(&bytes).err(), decode_tile_u16(&bytes).err()] {
                assert!(matches!(&refused, Some(DecodeError::Unsupported(e)) if e.contains(&format!("{n} components"))), "{refused:?}");
            }
        }
    }
}

#[test]
fn a_grid_of_more_tiles_than_an_index_counts_is_refused() {
    Flat { grid: [300, 300, 0, 0, 1, 1, 0, 0], ..Flat::default() }.is_refused("90,000 tiles");
}

#[test]
fn a_region_of_interest_is_shifted_down_at_every_shift() {
    for shift in 0..=31u32 {
        for v in [0, 1, 5, 1 << 14, (1 << 30) - 1, 1 << 30, i32::MAX, i32::MIN + 1, i32::MIN] {
            for v in [v, v.wrapping_neg()] {
                let mag = i64::from(v).abs();
                let want = if shift > 0 && mag >= 1 << shift { i64::from(v.signum()) * (mag >> shift) } else { i64::from(v) };
                assert_eq!(i64::from(crate::ht::unshift_roi(v, shift)), want, "{v} by {shift}");
            }
        }
    }
}
