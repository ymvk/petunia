// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Writing one in-memory [`Array`] as a plain, classic TIFF.
//!
//! It is for an exported region or thumbnail that should open anywhere. The
//! file holds one level in little-endian, deflate-compressed strips, with the
//! pixel size as resolution tags in pixels per centimetre.
//!
//! One plane of grey, RGB or RGBA is one page with interleaved samples. Any
//! other image, several channels that are not a colour triple or several
//! focal planes or timepoints, is one grey page per channel, plane and
//! timepoint, channels fastest, then planes, then timepoints, with an ImageJ
//! hyperstack description in the first page. That description is how a plain
//! TIFF says which page is which, and image viewers that read it recover the
//! axes. A pyramid, or a file past the 4 GiB a classic TIFF can address, is an
//! OME-TIFF's job.

use std::io::{Seek, SeekFrom, Write};

use petunia_core::{Array, ChannelStorage, Error, Photometric, Result};

/// What a TIFF records beside the pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TiffInfo {
    /// Micrometres per pixel along x and y.
    pub mpp: Option<(f64, f64)>,
    /// Micrometres between focal planes.
    pub mpp_z: Option<f64>,
    /// How the channels display; three channels form one RGB page only when
    /// this says [`Photometric::Rgb`], and four when it says
    /// [`Photometric::Rgba`].
    pub photometric: Photometric,
    /// Deflate-compress the strips.
    pub deflate: bool,
}

impl TiffInfo {
    /// What `img` implies, with no pixel size and deflate on.
    pub fn of(img: &Array) -> TiffInfo {
        TiffInfo { mpp: None, mpp_z: None, photometric: Photometric::from_samples(img.channels()), deflate: true }
    }
}

/// Uncompressed bytes per strip, the size most readers handle comfortably.
const STRIP_BYTES: usize = 64 << 10;

/// One IFD entry, with its tag, field type, count and value bytes.
struct Entry(u16, u16, u32, Vec<u8>);

fn short(tag: u16, values: &[u16]) -> Entry {
    Entry(tag, 3, values.len() as u32, values.iter().flat_map(|v| v.to_le_bytes()).collect())
}

fn long(tag: u16, values: &[u32]) -> Entry {
    Entry(tag, 4, values.len() as u32, values.iter().flat_map(|v| v.to_le_bytes()).collect())
}

fn rational(tag: u16, num: u32, den: u32) -> Entry {
    Entry(tag, 5, 1, [num.to_le_bytes(), den.to_le_bytes()].concat())
}

/// Write `img` as a classic TIFF to `out`, as the module docs describe.
///
/// # Errors
///
/// [`Error::InvalidOperation`] when the image has no pixels or the file would
/// pass 4 GiB, plus any I/O error from `out`.
pub fn write<W: Write + Seek>(img: &Array, info: &TiffInfo, out: &mut W) -> Result<()> {
    let img = img.clone().to_layout(ChannelStorage::Interleaved);
    let [t, z, h, w, c] = img.shape();
    if img.as_slice().is_empty() {
        return Err(Error::InvalidOperation {
            operation: "tiff::write",
            reason: format!("the image of {w}x{h} pixels and {c} channels has no samples"),
        });
    }
    let st = img.sample_type();
    let bps = st.bytes();
    let chunky = t == 1
        && z == 1
        && (c == 1
            || (c == 3 && info.photometric == Photometric::Rgb)
            || (c == 4 && info.photometric == Photometric::Rgba));
    let spp = if chunky { c } else { 1 };
    let pages = if chunky { 1 } else { t * z * c };
    let row = w as usize * spp as usize * bps;
    let rows_per_strip = (STRIP_BYTES / row.max(1)).clamp(1, h as usize);
    let too_big = || Error::InvalidOperation {
        operation: "tiff::write",
        reason: "the file would pass the 4 GiB a classic TIFF can address; write an OME-TIFF instead".into(),
    };

    out.write_all(b"II*\0")?;
    out.write_all(&0u32.to_le_bytes())?;
    let mut pos: u64 = 8;
    let mut strips: Vec<(Vec<u32>, Vec<u32>)> = Vec::with_capacity(pages as usize);
    let samples = img.as_slice();
    let plane = (h as usize) * (w as usize) * (c as usize) * bps;
    let mut page_buf = Vec::new();
    for page in 0..pages as usize {
        // A grey page gathers one channel of one plane out of the
        // interleaved samples; the one chunky page is the buffer itself.
        let data: &[u8] = if chunky {
            samples
        } else {
            let (ch, p) = (page % c as usize, page / c as usize);
            let base = p * plane;
            page_buf.clear();
            for px in 0..(h as usize * w as usize) {
                let at = base + (px * c as usize + ch) * bps;
                page_buf.extend_from_slice(&samples[at..at + bps]);
            }
            &page_buf
        };
        let (mut offsets, mut counts) = (Vec::new(), Vec::new());
        for strip in data.chunks(rows_per_strip * row) {
            let le;
            let strip = if cfg!(target_endian = "big") && bps > 1 {
                le = strip.chunks_exact(bps).flat_map(|s| s.iter().rev().copied()).collect::<Vec<u8>>();
                &le[..]
            } else {
                strip
            };
            let bytes = if info.deflate { petunia_codec::deflate::compress_zlib(strip, 6) } else { strip.to_vec() };
            offsets.push(u32::try_from(pos).map_err(|_| too_big())?);
            counts.push(bytes.len() as u32);
            out.write_all(&bytes)?;
            pos += bytes.len() as u64;
        }
        strips.push((offsets, counts));
    }

    let format = if st.is_float() { 3 } else if st.is_signed() { 2 } else { 1 };
    let (unit, res) = match info.mpp {
        Some((x, y)) if x > 0.0 && y > 0.0 => (3, [x, y].map(|m| ((1e7 / m).round().min(f64::from(u32::MAX)) as u32, 1000))),
        _ => (1, [(1, 1); 2]),
    };
    let description = (pages > 1).then(|| {
        let mut d = format!("ImageJ=1.11a\nimages={pages}\nchannels={c}\nslices={z}\nframes={t}\nhyperstack=true\n");
        d += if c > 1 { "mode=composite\n" } else { "mode=grayscale\n" };
        if info.mpp.is_some() {
            d += "unit=micron\n";
        }
        if let Some(dz) = info.mpp_z.filter(|_| z > 1) {
            d += &format!("spacing={dz}\n");
        }
        d + "loop=false\n"
    });
    let photometric = if chunky && c >= 3 { 2 } else { 1 };
    let mut first_ifd = 0u64;
    for (k, (offsets, counts)) in strips.iter().enumerate() {
        // IFDs start on a word boundary, and the byte before one that would
        // not is written, as not every sink fills a gap that a seek leaves.
        if pos & 1 == 1 {
            out.write_all(&[0])?;
            pos += 1;
        }
        if k == 0 {
            first_ifd = pos;
        }
        let mut entries = vec![
            long(256, &[w]),
            long(257, &[h]),
            short(258, &vec![(bps * 8) as u16; spp as usize]),
            short(259, &[if info.deflate { 8 } else { 1 }]),
            short(262, &[photometric]),
        ];
        if let (0, Some(d)) = (k, &description) {
            entries.push(Entry(270, 2, d.len() as u32 + 1, [d.as_bytes(), &[0]].concat()));
        }
        entries.extend([
            long(273, offsets),
            short(277, &[spp as u16]),
            long(278, &[rows_per_strip as u32]),
            long(279, counts),
            rational(282, res[0].0, res[0].1),
            rational(283, res[1].0, res[1].1),
            short(284, &[1]),
            short(296, &[unit]),
        ]);
        if chunky && c == 4 {
            entries.push(short(338, &[2])); // unassociated alpha
        }
        entries.push(short(339, &vec![format; spp as usize]));
        let last = k + 1 == strips.len();
        let ifd = ifd_bytes(pos, &entries, |len| if last { Ok(0) } else { u32::try_from(pos + len + ((pos + len) & 1)).map_err(|_| too_big()) })?;
        out.write_all(&ifd)?;
        pos += ifd.len() as u64;
        u32::try_from(pos).map_err(|_| too_big())?;
    }
    out.seek(SeekFrom::Start(4))?;
    out.write_all(&(first_ifd as u32).to_le_bytes())?;
    out.seek(SeekFrom::End(0))?;
    Ok(())
}

/// The bytes of one IFD written at `start`. They are its entries and the next
/// IFD's offset, which `next` computes from this IFD's length, followed by
/// every value too long to sit in its entry.
fn ifd_bytes(start: u64, entries: &[Entry], next: impl Fn(u64) -> Result<u32>) -> Result<Vec<u8>> {
    let head = 2 + 12 * entries.len() + 4;
    let mut extra: Vec<u8> = Vec::new();
    let mut table = Vec::with_capacity(head);
    table.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for Entry(tag, kind, count, data) in entries {
        table.extend_from_slice(&tag.to_le_bytes());
        table.extend_from_slice(&kind.to_le_bytes());
        table.extend_from_slice(&count.to_le_bytes());
        if data.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..data.len()].copy_from_slice(data);
            table.extend_from_slice(&inline);
        } else {
            extra.extend(std::iter::repeat_n(0, extra.len() & 1));
            let at = start + head as u64 + extra.len() as u64;
            table.extend_from_slice(&u32::try_from(at).unwrap_or(u32::MAX).to_le_bytes());
            extra.extend_from_slice(data);
        }
    }
    let len = (head + extra.len()) as u64;
    table.extend_from_slice(&next(len)?.to_le_bytes());
    table.extend_from_slice(&extra);
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;
    use petunia_core::SampleType;
    use std::io::Cursor;

    fn numbered(shape: [u32; 5], st: SampleType) -> Array {
        let mut a = Array::new(shape, ChannelStorage::Interleaved, st);
        for (i, b) in a.as_mut_slice().iter_mut().enumerate() {
            *b = (i * 7 % 251) as u8;
        }
        a
    }

    fn written(img: &Array, info: &TiffInfo) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        write(img, info, &mut out).unwrap();
        out.into_inner()
    }

    #[test]
    fn an_image_without_pixels_is_an_error() {
        for (h, w) in [(0, 10), (10, 0), (0, 0)] {
            for c in [1, 3] {
                let img = Array::new([1, 1, h, w, c], ChannelStorage::Interleaved, SampleType::U8);
                let mut out = Cursor::new(Vec::new());
                let err = write(&img, &TiffInfo::of(&img), &mut out).unwrap_err();
                assert!(matches!(&err, Error::InvalidOperation { reason, .. } if reason.contains(&format!("{w}x{h}"))), "{err}");
                assert!(out.into_inner().is_empty());
            }
        }
    }

    /// One page as the tests check it.
    struct Page {
        width: u32,
        height: u32,
        samples: u32,
        /// The inflated samples of every strip.
        pixels: Vec<u8>,
        /// The first value of every tag.
        tags: std::collections::HashMap<u16, f64>,
    }

    /// Every page, read by walking the IFD chain as the TIFF specification
    /// lays it out.
    fn pages(bytes: &[u8]) -> Vec<Page> {
        let u16_at = |o: usize| u16::from_le_bytes([bytes[o], bytes[o + 1]]);
        let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        assert_eq!(&bytes[..4], b"II*\0");
        let mut out = Vec::new();
        let mut ifd = u32_at(4) as usize;
        while ifd != 0 {
            let n = u16_at(ifd) as usize;
            let mut first = std::collections::HashMap::new();
            let mut lists: std::collections::HashMap<u16, Vec<u32>> = Default::default();
            for e in 0..n {
                let at = ifd + 2 + 12 * e;
                let (tag, kind, count) = (u16_at(at), u16_at(at + 2), u32_at(at + 4) as usize);
                let size = match kind { 3 => 2, 4 => 4, 5 => 8, _ => 1 } * count;
                let data = if size <= 4 { at + 8 } else { u32_at(at + 8) as usize };
                let values: Vec<u32> = (0..count)
                    .map(|i| match kind { 3 => u32::from(u16_at(data + 2 * i)), 4 => u32_at(data + 4 * i), _ => 0 })
                    .collect();
                let v = match kind { 5 => f64::from(u32_at(data)) / f64::from(u32_at(data + 4)), _ => f64::from(*values.first().unwrap_or(&0)) };
                first.insert(tag, v);
                lists.insert(tag, values);
            }
            let mut px = Vec::new();
            for (&o, &c) in lists[&273].iter().zip(&lists[&279]) {
                let strip = &bytes[o as usize..(o + c) as usize];
                px.extend(if first[&259] == 8.0 { petunia_codec::deflate::inflate_zlib(strip).unwrap() } else { strip.to_vec() });
            }
            out.push(Page {
                width: first[&256] as u32,
                height: first[&257] as u32,
                samples: first[&277] as u32,
                pixels: px,
                tags: first,
            });
            ifd = u32_at(ifd + 2 + 12 * n) as usize;
        }
        out
    }

    #[test]
    fn one_rgb_plane_is_one_interleaved_page() {
        let img = numbered([1, 1, 37, 53, 3], SampleType::U8);
        let info = TiffInfo { photometric: Photometric::Rgb, ..TiffInfo::of(&img) };
        let got = pages(&written(&img, &info));
        assert_eq!(got.len(), 1);
        assert_eq!((got[0].width, got[0].height, got[0].samples), (53, 37, 3));
        assert_eq!(got[0].pixels, img.as_slice());
        assert_eq!(got[0].tags[&262], 2.0, "RGB");
    }

    #[test]
    fn a_hyperstack_is_one_grey_page_per_channel_plane_and_timepoint() {
        let img = numbered([2, 3, 9, 11, 2], SampleType::U16);
        let bytes = written(&img, &TiffInfo { mpp: Some((0.5, 0.5)), mpp_z: Some(2.0), ..TiffInfo::of(&img) });
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("images=12\nchannels=2\nslices=3\nframes=2\n"), "ImageJ header");
        assert!(text.contains("spacing=2\n") && text.contains("unit=micron\n"));
        let got = pages(&bytes);
        assert_eq!(got.len(), 12);
        let bps = 2;
        for (k, page) in got.iter().enumerate() {
            assert_eq!((page.width, page.height, page.samples), (11, 9, 1));
            let (ch, plane) = (k % 2, k / 2);
            let want: Vec<u8> = (0..99)
                .flat_map(|p| {
                    let at = plane * 99 * 2 * bps + (p * 2 + ch) * bps;
                    img.as_slice()[at..at + bps].to_vec()
                })
                .collect();
            assert_eq!(page.pixels, want, "page {k}");
        }
    }

    #[test]
    fn the_pixel_size_is_written_in_pixels_per_centimetre() {
        let img = numbered([1, 1, 4, 4, 1], SampleType::U8);
        let bytes = written(&img, &TiffInfo { mpp: Some((0.25, 0.5)), ..TiffInfo::of(&img) });
        let tags = &pages(&bytes)[0].tags;
        assert_eq!((tags[&282], tags[&283], tags[&296]), (40_000.0, 20_000.0, 3.0));
    }

    /// A sink that does not move past its end, as a pipe or a socket behind
    /// a buffer does not.
    struct NoGaps(Cursor<Vec<u8>>);

    impl Write for NoGaps {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.write(buf)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Seek for NoGaps {
        fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
            let len = self.0.get_ref().len() as u64;
            match to {
                SeekFrom::Start(at) if at > len => Err(std::io::Error::other(format!("a seek to {at}, past the {len} bytes written"))),
                to => self.0.seek(to),
            }
        }
    }

    /// The byte that puts a directory on a word boundary is written, and not
    /// left to a seek past the end of the file, after strips of an odd and
    /// of an even count of bytes, and so are the files the same in either.
    #[test]
    fn the_byte_before_a_directory_is_written() {
        for shape in [[1, 1, 3, 5, 1], [1, 1, 4, 5, 1], [1, 3, 3, 3, 1], [2, 1, 5, 7, 3], [1, 1, 3, 3, 3]] {
            let img = numbered(shape, SampleType::U8);
            let info = TiffInfo::of(&img);
            let mut out = NoGaps(Cursor::new(Vec::new()));
            write(&img, &info, &mut out).unwrap_or_else(|e| panic!("{shape:?}: {e}"));
            let bytes = out.0.into_inner();
            assert!(bytes == written(&img, &info), "{shape:?}");
            let first = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
            assert_eq!(first % 2, 0, "{shape:?}");
            // Every page is there, with all of its samples.
            let held: usize = pages(&bytes).iter().map(|p| p.pixels.len()).sum();
            assert_eq!(held, img.as_slice().len(), "{shape:?}");
        }
    }
}
