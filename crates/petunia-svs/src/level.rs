// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The levels of an SVS slide, over the tile and strip decoder of
//! [`petunia_tiff`].
//!
//! The rules of Aperio's own files are set in `decoder`. An associated image
//! is an [`AssociatedLevel`], decoded whole and kept.

use std::sync::Arc;

use petunia_core::cache::Releasable;
use petunia_core::{Array, ChannelStorage, LevelBackend, LevelInfo, LevelRect, Result, Selection, Source};
use petunia_tiff::InnerLevel;

use crate::tiff::{Ifd, TiffReader, tags};

/// One resolution of a tiled SVS pyramid.
///
/// Decodes tiles straight out of the [`Source`] the slide was opened over. SVS
/// has no Z/C/T axes, so every call must pass [`petunia_core::Plane::ZERO`],
/// which the [`petunia_core::LevelInfo::axes`] declaration states explicitly.
pub use petunia_tiff::Level;

/// The decoder of `ifd`, a level in tiles or an associated image in strips.
pub(crate) fn decoder(source: &Arc<dyn Source>, reader: &TiffReader, ifd: &Ifd) -> Result<InnerLevel> {
    let mut inner = InnerLevel::from_ifd(Arc::clone(source), reader, ifd)?;
    // Aperio tags its JPEG data RGB and means it: the three components are the
    // pixels as they are, whatever the JPEG stream itself would suggest. An IFD
    // tagged YCbCr asks for the standard transform, which is what a TIFF
    // library gives it.
    let photometric = ifd.get(tags::PHOTOMETRIC).map(|e| reader.entry_scalar_u32(e)).transpose()?;
    inner.set_jpeg_unconverted(photometric != Some(tags::PHOTO_YCBCR.into()));
    inner.set_jpeg_any_size(true);
    // The YCbCr code stores its components transformed and leaves the
    // transform to the reader.
    inner.set_jpeg2000_ycc(inner.compression() == tags::COMP_APERIO_J2K_YCBCR);
    // A tile of no bytes was not scanned.
    inner.set_background(inner.tiled().then_some(0));
    Ok(inner)
}

/// Single-plane level wrapping an associated image (label / macro / thumbnail).
///
/// Associated images come back as `1 x 1` tile grids and are decoded lazily on
/// first access, and kept until released. Sub-region reads are supported via
/// crop.
pub struct AssociatedLevel {
    info: LevelInfo,
    cached: Releasable<Array>,
    inner: InnerLevel,
}

impl AssociatedLevel {
    pub(crate) fn new(inner: InnerLevel) -> Self {
        let info = LevelInfo { tile_width: inner.info.width, tile_height: inner.info.height, ..inner.info.clone() };
        AssociatedLevel { info, cached: Releasable::new(), inner }
    }

    fn decoded(&self) -> Result<Arc<Array>> {
        self.cached.get_or_try_init(|| self.inner.decode_whole())
    }
}

impl LevelBackend for AssociatedLevel {
    fn info(&self) -> &LevelInfo {
        &self.info
    }

    fn decode(
        &self,
        rect: LevelRect,
        sel: Selection,
        layout: ChannelStorage,
    ) -> Result<Array> {
        let full = self.decoded()?;
        let cropped = full.crop(rect.x0, rect.y0, rect.width(), rect.height())?;
        Ok(cropped.select_channels(sel.c.0, sel.c.1)?.to_layout(layout))
    }

    fn release(&self) {
        self.cached.release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Scan;
    use petunia_core::concurrency::pin;
    use petunia_core::{Image, MemSource, Region, SampleType, TileCache, Tiles, cached};

    /// The tags of a page, of one number each, the tags that hold the offsets
    /// and byte counts of its tiles or strips, and those.
    type Page = (Vec<(u16, u32)>, [u16; 2], Vec<Vec<u8>>);

    /// A TIFF of `pages`.
    fn tiff(big: bool, pages: &[Page]) -> Vec<u8> {
        let two = |v: u16| if big { v.to_be_bytes() } else { v.to_le_bytes() };
        let four = |v: u32| if big { v.to_be_bytes() } else { v.to_le_bytes() };
        let mut out = [&(if big { *b"MM" } else { *b"II" })[..], &two(42), &four(0)].concat();
        let mut link = 4;
        for (tags, [offsets, counts], units) in pages {
            let at = |out: &mut Vec<u8>, values: &[u32]| {
                let at = out.len() as u32;
                values.iter().for_each(|&v| out.extend_from_slice(&four(v)));
                at
            };
            let starts: Vec<u32> = units
                .iter()
                .map(|unit| {
                    let at = out.len() as u32;
                    out.extend_from_slice(unit);
                    at
                })
                .collect();
            let lens: Vec<u32> = units.iter().map(|unit| unit.len() as u32).collect();
            let mut entries: Vec<(u16, u32, u32)> = tags.iter().map(|&(tag, v)| (tag, 1, v)).collect();
            for (tag, values) in [(*offsets, &starts), (*counts, &lens)] {
                let value = if let [one] = values[..] { one } else { at(&mut out, values) };
                entries.push((tag, values.len() as u32, value));
            }
            entries.sort_unstable();
            let ifd = four(out.len() as u32);
            out[link..link + 4].copy_from_slice(&ifd);
            out.extend_from_slice(&two(entries.len() as u16));
            for (tag, count, value) in entries {
                out.extend_from_slice(&[&two(tag)[..], &two(4), &four(count), &four(value)].concat());
            }
            link = out.len();
            out.extend_from_slice(&four(0));
        }
        out
    }

    /// How a test stores its samples.
    #[derive(Debug, Clone, Copy)]
    struct Store {
        big: bool,
        compression: u16,
        photometric: u32,
        predictor: u32,
        channels: u32,
        bits: u32,
    }

    impl Store {
        /// The samples `px`, `width` pixels a row, as the file holds them.
        fn put(&self, px: &[u16], width: usize) -> Vec<u8> {
            let max = if self.bits == 8 { 0xFF } else { 0xFFFF };
            let mut px: Vec<u16> = px.iter().map(|&v| if self.photometric == 0 { max - v } else { v }).collect();
            let n = self.channels as usize;
            if self.predictor == 2 {
                for row in px.chunks_mut(width * n) {
                    for i in (n..row.len()).rev() {
                        row[i] = row[i].wrapping_sub(row[i - n]) & max;
                    }
                }
            }
            let bytes: Vec<u8> = match (self.bits, self.big) {
                (8, _) => px.iter().map(|&v| v as u8).collect(),
                (_, true) => px.iter().flat_map(|v| v.to_be_bytes()).collect(),
                (_, false) => px.iter().flat_map(|v| v.to_le_bytes()).collect(),
            };
            if self.compression == tags::COMP_LZW { petunia_codec::lzw::encode_tiff(&bytes).unwrap() } else { bytes }
        }

        fn tags(&self, width: u32, height: u32) -> Vec<(u16, u32)> {
            vec![
                (tags::IMAGE_WIDTH, width),
                (tags::IMAGE_LENGTH, height),
                (tags::BITS_PER_SAMPLE, self.bits),
                (tags::COMPRESSION, self.compression.into()),
                (tags::PHOTOMETRIC, self.photometric),
                (tags::SAMPLES_PER_PIXEL, self.channels),
                (tags::PREDICTOR, self.predictor),
            ]
        }

        /// A slide of one level in tiles of 4 x 4 and a label in strips of 2
        /// rows, both the picture `sample`, with `more` tags in each.
        fn slide(&self, width: u32, height: u32, more: [&[(u16, u32)]; 2]) -> Result<petunia_core::Scan> {
            let rows = |x: std::ops::Range<u32>, y: std::ops::Range<u32>| -> Vec<u16> {
                y.flat_map(|y| x.clone().flat_map(move |x| (0..self.channels).map(move |c| self.sample(x, y, c)))).collect()
            };
            let mut level = self.tags(width, height);
            level.extend([(tags::TILE_WIDTH, 4), (tags::TILE_LENGTH, 4)]);
            level.extend(more[0]);
            let tiles = (0..height.div_ceil(4))
                .flat_map(|r| (0..width.div_ceil(4)).map(move |c| (c * 4, r * 4)))
                .map(|(x, y)| self.put(&rows(x..x + 4, y..y + 4), 4))
                .collect();
            let mut label = self.tags(width, height);
            label.push((tags::ROWS_PER_STRIP, 2));
            label.extend(more[1]);
            let strips = (0..height).step_by(2).map(|y| self.put(&rows(0..width, y..height.min(y + 2)), width as usize)).collect();
            let file = tiff(self.big, &[
                (level, [tags::TILE_OFFSETS, tags::TILE_BYTE_COUNTS], tiles),
                (label, [tags::STRIP_OFFSETS, tags::STRIP_BYTE_COUNTS], strips),
            ]);
            Ok(Scan::from_source(Arc::new(MemSource::new(file)))?.to_scan())
        }

        /// A picture whose samples rise along a row, with both bytes in use.
        fn sample(&self, x: u32, y: u32, c: u32) -> u16 {
            let v = 1000 + 700 * x + 90 * y + 13 * c;
            if self.bits == 8 { (v / 64) as u8 as u16 } else { v as u16 }
        }

        /// The pixels of a region, in this machine's byte order.
        fn want(&self, r: LevelRect) -> Vec<u8> {
            let mut out = Vec::new();
            for (y, x, c) in (r.y0..r.y1).flat_map(|y| (r.x0..r.x1).flat_map(move |x| (0..self.channels).map(move |c| (y, x, c)))) {
                let v = self.sample(x, y, c);
                if self.bits == 8 { out.push(v as u8) } else { out.extend_from_slice(&v.to_ne_bytes()) }
            }
            out
        }
    }

    fn read(image: &Image, r: LevelRect) -> Array {
        image.read(Region::at(r.x0, r.y0).size(r.width(), r.height()).interleaved()).unwrap()
    }

    const RGB8: Store = Store { big: false, compression: tags::COMP_LZW, photometric: 2, predictor: 1, channels: 3, bits: 8 };

    /// Samples stored as differences, in either byte order or with zero as
    /// white come back as the pixels they stand for, from the level and from
    /// the label. Aperio stores its LZW labels as differences.
    #[test]
    fn stored_samples_come_back_as_pixels() {
        let (width, height) = (11, 7);
        let mut seen = 0;
        for (channels, bits, photometric) in [(3, 8, 2), (4, 8, 2), (1, 8, 1), (1, 8, 0), (1, 16, 1), (1, 16, 0)] {
            for (big, predictor, compression) in [(false, 1), (false, 2), (true, 1), (true, 2)]
                .into_iter()
                .flat_map(|(big, predictor)| [tags::COMP_NONE, tags::COMP_LZW].map(|c| (big, predictor, c)))
            {
                let store = Store { big, compression, photometric, predictor, channels, bits };
                let scan = store.slide(width, height, [&[]; 2]).unwrap();
                assert_eq!(scan.images().len(), 2);
                for (i, image) in scan.images().iter().enumerate() {
                    for r in [LevelRect::new(0, 0, width, height), LevelRect::new(3, 1, 10, 6), LevelRect::new(8, 4, 11, 7)] {
                        assert!(read(image, r).as_slice() == store.want(r), "image {i}, {r:?} of {store:?}");
                    }
                    for tile in image.tiles(Tiles::native().interleaved()).unwrap() {
                        let tile = tile.unwrap();
                        let r = LevelRect::new(tile.x, tile.y, tile.x + tile.width, tile.y + tile.height);
                        assert!(tile.pixels.as_slice() == store.want(r), "tile {r:?} of image {i} of {store:?}");
                    }
                }
                seen += 1;
            }
        }
        assert_eq!(seen, 48);
    }

    /// Eight-bit pixels of a JPEG frame, and the frame.
    fn jpeg(width: u32, height: u32) -> (Array, Vec<u8>) {
        let px = (0..width * height * 3).map(|k| (k / 7 * (1 + k % 3)) as u8).collect();
        let img = Array::from_raw(px, [1, 1, height, width, 3], ChannelStorage::Interleaved, SampleType::U8).unwrap();
        let bytes = petunia_codec::jpeg::encode(&img, 90, None).unwrap();
        (img, bytes)
    }

    /// The tags of a `width x height` page of RGB samples.
    fn rgb(width: u32, height: u32, compression: u16, photometric: u32) -> Vec<(u16, u32)> {
        Store { compression, photometric, ..RGB8 }.tags(width, height)
    }

    /// A JPEG tile tagged RGB holds the pixels themselves, and one tagged
    /// YCbCr is converted.
    #[test]
    fn a_jpeg_tile_is_converted_when_its_tag_says_ycbcr() {
        use petunia_codec::jpeg::{Channels, Jpeg};
        let (_, frame) = jpeg(16, 16);
        for (photometric, channels) in [(2, Channels::RgbNoConvert), (6, Channels::Rgb)] {
            let want = Jpeg::new(&frame, channels, 16).decode().unwrap();
            let mut level = rgb(16, 16, tags::COMP_JPEG, photometric);
            level.extend([(tags::TILE_WIDTH, 16), (tags::TILE_LENGTH, 16)]);
            let file = tiff(false, &[(level, [tags::TILE_OFFSETS, tags::TILE_BYTE_COUNTS], vec![frame.clone()])]);
            let scan = Scan::from_source(Arc::new(MemSource::new(file))).unwrap().to_scan();
            assert!(read(&scan.images()[0], LevelRect::new(0, 0, 16, 16)) == want, "photometric {photometric}");
            assert!(read(&scan.images()[0], LevelRect::new(2, 3, 9, 11)) == want.crop(2, 3, 7, 8).unwrap(), "photometric {photometric}");
        }
    }

    /// A JPEG frame of another size than its tile fills the pixels they share,
    /// and the rest of the tile is zero, as a tile of no bytes is.
    #[test]
    fn a_jpeg_frame_of_another_size_fills_what_it_shares_with_its_tile() {
        use petunia_codec::jpeg::{Channels, Jpeg};
        for (w, h) in [(16, 16), (9, 16), (16, 5), (24, 7), (0, 0)] {
            let (tw, th) = (24u32, 16u32);
            let frame = if w == 0 { Vec::new() } else { jpeg(w, h).1 };
            let mut want = vec![0; (tw * th * 3) as usize];
            if w > 0 {
                let img = Jpeg::new(&frame, Channels::RgbNoConvert, 24).decode().unwrap();
                for (to, from) in want.chunks_mut(tw as usize * 3).zip(img.as_slice().chunks(w as usize * 3)) {
                    to[..from.len()].copy_from_slice(from);
                }
            }
            let mut level = rgb(tw, th, tags::COMP_JPEG, 2);
            level.extend([(tags::TILE_WIDTH, tw), (tags::TILE_LENGTH, th)]);
            let file = tiff(false, &[(level, [tags::TILE_OFFSETS, tags::TILE_BYTE_COUNTS], vec![frame])]);
            let scan = Scan::from_source(Arc::new(MemSource::new(file))).unwrap().to_scan();
            let image = &scan.images()[0];
            for (x, y) in [(0, 0), (2, 3), (12, 0), (0, 9), (20, 14)] {
                let rows = want.chunks(tw as usize * 3).skip(y as usize);
                let want: Vec<u8> = rows.flat_map(|row| &row[x as usize * 3..]).copied().collect();
                let r = LevelRect::new(x, y, tw, th);
                assert!(read(image, r).as_slice() == want, "{r:?} of a frame of {w}x{h}");
                // A caller's buffer may hold other pixels.
                let mut out = vec![7; want.len()];
                image.read_into(Region::at(x, y).size(r.width(), r.height()).interleaved(), &mut out).unwrap();
                assert!(out == want, "{r:?} of a frame of {w}x{h} into a buffer");
            }
        }
    }

    /// The associated image of the page `tags`, whose strips are `strips`,
    /// decoded on `threads`.
    fn label(tags: Vec<(u16, u32)>, strips: Vec<Vec<u8>>, threads: usize) -> Result<Arc<Array>> {
        let file = tiff(false, &[(tags, [tags::STRIP_OFFSETS, tags::STRIP_BYTE_COUNTS], strips)]);
        let source: Arc<dyn Source> = Arc::new(MemSource::new(file));
        let (reader, ifds) = TiffReader::from_source(Arc::clone(&source))?;
        let level = AssociatedLevel::new(decoder(&source, &reader, &ifds[0])?);
        pin(threads, || level.decoded())
    }

    /// A label's header may claim any size. One its strips do not fill is an
    /// error, with no memory set aside for the claim.
    #[test]
    fn an_associated_image_larger_than_its_strips_is_an_error() {
        let pixels: Vec<u8> = (0..12).collect();
        let lzw = petunia_codec::lzw::encode_tiff(&pixels).unwrap();
        for (compression, stored) in [(tags::COMP_LZW, &lzw), (tags::COMP_NONE, &pixels)] {
            let decode = |w, h| label(rgb(w, h, compression, 2), vec![stored.clone()], 1);
            assert_eq!(decode(2, 2).unwrap().as_slice(), pixels);
            for (w, h) in [(2, 3), (1 << 15, 1 << 15), (1 << 20, 1 << 24), (u32::MAX, u32::MAX)] {
                assert!(decode(w, h).is_err(), "{w}x{h}");
            }
        }
    }

    /// An image in strips is the same on any number of threads, and a strip
    /// that does not decode is an error on all of them.
    #[test]
    fn an_associated_image_in_strips_is_the_same_on_any_threads() {
        use petunia_codec::jpeg::{Channels, Jpeg};
        let (w, rows, n) = (60u32, 16u32, 23u32);
        for compression in [tags::COMP_LZW, tags::COMP_JPEG] {
            let (mut strips, mut want) = (Vec::new(), Vec::new());
            for i in 0..n {
                // The last strip has the rows left, or in some files a frame of
                // all a strip's rows, whose surplus is not in the image.
                let (img, frame) = jpeg(w, if i + 1 == n && compression == tags::COMP_LZW { 5 } else { rows });
                strips.push(if compression == tags::COMP_LZW {
                    want.extend_from_slice(img.as_slice());
                    petunia_codec::lzw::encode_tiff(img.as_slice()).unwrap()
                } else {
                    want.extend_from_slice(Jpeg::new(&frame, Channels::Rgb, 60).decode().unwrap().as_slice());
                    frame
                });
            }
            let height = (n - 1) * rows + 5;
            want.truncate((w * height * 3) as usize);
            let mut page = rgb(w, height, compression, 6);
            if compression == tags::COMP_LZW {
                page = rgb(w, height, compression, 2);
            }
            page.push((tags::ROWS_PER_STRIP, rows));
            let mut bad = strips.clone();
            bad[7].clear();
            for threads in [1, 2, 8] {
                assert!(label(page.clone(), strips.clone(), threads).unwrap().as_slice() == want, "compression {compression} on {threads}");
                assert!(label(page.clone(), bad.clone(), threads).is_err(), "compression {compression} on {threads}");
            }
        }
    }

    /// A strip that holds more than its rows is cut after them.
    #[test]
    fn a_strip_of_too_many_rows_is_cut() {
        let rows: Vec<u8> = (0..5 * 6).collect();
        let strips = rows.chunks(12).map(|strip| {
            let long = [strip, &vec![9; if strip.len() == 12 { 3 << 20 } else { 0 }]].concat();
            petunia_codec::lzw::encode_tiff(&long).unwrap()
        });
        let mut page = Store { channels: 1, photometric: 1, ..RGB8 }.tags(6, 5);
        page.push((tags::ROWS_PER_STRIP, 2));
        assert_eq!(label(page, strips.collect(), 1).unwrap().as_slice(), rows);
    }

    /// The tile at the edge of a level has the part inside the level, so one a
    /// walk leaves in the tile cache is the one a read then asks for.
    #[test]
    fn an_edge_tile_in_the_cache_has_the_size_of_its_region() {
        for (compression, predictor) in [(tags::COMP_NONE, 1), (tags::COMP_LZW, 2)] {
            let store = Store { compression, predictor, ..RGB8 };
            let (width, height) = (11, 7);
            let scan = cached(&store.slide(width, height, [&[]; 2]).unwrap(), Arc::new(TileCache::new(1 << 20)));
            let image = &scan.images()[0];
            assert_eq!(image.tiles(Tiles::size(2, 2).interleaved()).unwrap().filter(Result::is_ok).count(), 24);
            for r in [LevelRect::new(8, 4, 11, 7), LevelRect::new(8, 0, 11, 4), LevelRect::new(0, 4, 4, 7)] {
                let got = read(image, r);
                assert_eq!((got.width(), got.height()), (r.width(), r.height()));
                assert!(got.as_slice() == store.want(r), "{r:?}");
            }
            let last = image.tiles(Tiles::native().interleaved()).unwrap().last().unwrap().unwrap();
            assert_eq!((last.pixels.width(), last.pixels.height()), (3, 3));
            let padded = image.backend(0).unwrap().decode_tile(2, 1, petunia_core::Selection::all(3), ChannelStorage::Interleaved).unwrap();
            assert_eq!((padded.width(), padded.height()), (3, 3));
        }
    }
}
