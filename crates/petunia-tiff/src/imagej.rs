// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! ImageJ hyperstacks, one page per channel, focal plane and timepoint.
//!
//! A TIFF whose first `ImageDescription` begins `ImageJ=` describes its pages
//! in `key=value` lines. `images` counts them, and `channels`, `slices` and
//! `frames` say how many channels, focal planes and timepoints they make,
//! with the channel varying fastest, then the plane, then the timepoint. A
//! stack that names none of the three is a stack of focal planes. The pages
//! then read as one image with C, Z and T axes, where a page of several
//! samples, such as RGB, contributes that many channels.
//!
//! A stack too large for a classic TIFF's 32-bit offsets keeps only its first
//! IFD, and the other pages follow its uncompressed samples back to back. Each
//! of those pages is the first one moved on by a whole page.
//!
//! `unit` names the length the resolution tags count pixels in when
//! `ResolutionUnit` names none, and `spacing` is the focal step in that unit.
//!
//! Each channel's colour and display range sit in two private tags. The
//! first holds the byte count of each item and the second the items, behind
//! a header of `(type, count)` pairs whose magic, `IJIJ` or `JIJI`, gives
//! their byte order. A colour table is 256 reds, greens and blues, whose
//! brightest entry is the channel's colour, and a range item holds a
//! `(min, max)` pair of doubles per channel. A single-channel stack may give
//! its range as `min` and `max` in the description instead.

use std::borrow::Cow;
use std::sync::Arc;

use petunia_core::{
    Array, Axes, AxisExtent, ChannelDesc, ChannelStorage, ChannelWindow, DimensionOrder, Error, ImageDesc, ImageRole,
    LevelBackend, LevelInfo, LevelRect, Note, Photometric, Plane, Result, SampleType, Selection, Source,
};

use crate::decode::InnerLevel;
use crate::pages::{read_pages, read_pages_into};
use crate::photometric::ColorMap;
use crate::tiff::{Ifd, TiffReader, tags};

/// What an ImageJ description says about its stack.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Description {
    pub images: u32,
    pub channels: u32,
    pub slices: u32,
    pub frames: u32,
    /// The length unit, as written.
    pub unit: Option<String>,
    /// The focal step, in `unit`.
    pub spacing: Option<f64>,
    /// The display range of a single channel, from `min` and `max`.
    pub range: Option<(f64, f64)>,
    /// Every `key=value` line, in order.
    pub entries: Vec<(String, String)>,
}

impl Description {
    /// The description in `ifd`'s `ImageDescription`, when it is ImageJ's.
    pub(crate) fn of(reader: &TiffReader, ifd: &Ifd) -> Option<Description> {
        let bytes = reader.entry_bytes(ifd.get(tags::IMAGE_DESCRIPTION)?).ok()?;
        let end = bytes.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
        parse(&String::from_utf8_lossy(&bytes[..end]))
    }

    /// Whether the channel, plane and timepoint counts account for every
    /// image.
    pub(crate) fn planes_agree(&self) -> bool {
        [self.slices, self.frames].into_iter().try_fold(self.channels, u32::checked_mul) == Some(self.images)
    }

    /// Micrometres per `unit`, when `unit` is a length.
    pub(crate) fn micrometres_per_unit(&self) -> Option<f64> {
        micrometres_per(self.unit.as_deref()?)
    }
}

/// Parse an ImageJ description, `None` when `text` is not one.
fn parse(text: &str) -> Option<Description> {
    if !text.starts_with("ImageJ=") {
        return None;
    }
    let entries: Vec<(String, String)> = text
        .lines()
        .filter_map(|line| line.split_once('='))
        .map(|(key, value)| (key.trim().to_owned(), value.trim().to_owned()))
        .collect();
    let get = |key: &str| entries.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str());
    let count = |key: &str| get(key).and_then(|v| v.parse::<u32>().ok()).filter(|&n| n > 0);
    let images = count("images").unwrap_or(1);
    let (channels, slices, frames) = match (count("channels"), count("slices"), count("frames")) {
        (None, None, None) => (1, images, 1),
        (c, z, t) => (c.unwrap_or(1), z.unwrap_or(1), t.unwrap_or(1)),
    };
    let real = |key: &str| get(key).and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite());
    let spacing = real("spacing").filter(|v| *v > 0.0);
    let range = real("min").zip(real("max"));
    let unit = get("unit").map(str::to_owned);
    Some(Description { images, channels, slices, frames, unit, spacing, range, entries })
}

/// Each channel's colour and display window, from ImageJ's private tags in
/// `ifd` and from `desc`, for `channels` channels of `st` samples. Empty when
/// neither says anything.
pub(crate) fn channel_descs(reader: &TiffReader, ifd: &Ifd, desc: &Description, channels: u32, st: SampleType) -> Vec<ChannelDesc> {
    let mut display = Display::of(reader, ifd).unwrap_or_default();
    if display.ranges.is_empty()
        && channels == 1
        && let Some(range) = desc.range
    {
        display.ranges.push(range);
    }
    if display.colours.is_empty()
        && channels == 1
        && let Some(colour) = display_colour(reader, ifd)
    {
        display.colours.push(colour);
    }
    if display.colours.is_empty() && display.ranges.is_empty() {
        return Vec::new();
    }
    (0..channels as usize)
        .map(|k| ChannelDesc {
            label: None,
            color: display.colours.get(k).copied(),
            window: display.ranges.get(k).map(|&(start, end)| {
                let (min, max) = bounds(st, (start, end));
                ChannelWindow { start, end, min, max }
            }),
            active: true,
        })
        .collect()
}

/// The colour `ifd`'s grey samples are shown in, when it is a palette page
/// that [`page`] reads as its samples.
fn display_colour(reader: &TiffReader, ifd: &Ifd) -> Option<[u8; 3]> {
    let scalar = |tag, default| ifd.get(tag).map_or(Some(default), |e| reader.entry_scalar_u32(e).ok());
    if scalar(tags::PHOTOMETRIC, 1)? != u32::from(tags::PHOTO_PALETTE) {
        return None;
    }
    let bits = u8::try_from(scalar(tags::BITS_PER_SAMPLE, 8)?).ok().filter(|b| matches!(b, 8 | 16))?;
    ColorMap::new(&reader.entry_u32(ifd.get(tags::COLOR_MAP)?).ok()?, bits).ok()?.ramp()
}

/// The decoder of page `ifd` of an ImageJ file.
///
/// ImageJ stores a grey 8-bit image shown in a colour as a palette page. Where
/// the map is a straight ramp from black, the indices are the image and the
/// colour is only how it is shown, so the page reads as its samples. Any other
/// palette page reads as RGB.
pub(crate) fn page(source: &Arc<dyn Source>, reader: &TiffReader, ifd: &Ifd) -> Result<InnerLevel> {
    let level = InnerLevel::from_ifd(Arc::clone(source), reader, ifd)?;
    Ok(if level.palette_ramp().is_some() { level.unmapped() } else { level })
}

/// The hard bounds of `st` samples, or of the display range itself for
/// floating-point samples, which have none.
fn bounds(st: SampleType, (start, end): (f64, f64)) -> (f64, f64) {
    match st {
        SampleType::U8 => (0.0, f64::from(u8::MAX)),
        SampleType::U16 => (0.0, f64::from(u16::MAX)),
        SampleType::U32 => (0.0, f64::from(u32::MAX)),
        SampleType::I8 => (f64::from(i8::MIN), f64::from(i8::MAX)),
        SampleType::I16 => (f64::from(i16::MIN), f64::from(i16::MAX)),
        SampleType::I32 => (f64::from(i32::MIN), f64::from(i32::MAX)),
        _ => (start.min(end), start.max(end)),
    }
}

/// The colour tables and display ranges in ImageJ's private tags.
#[derive(Debug, Default, PartialEq)]
struct Display {
    /// Each table's brightest entry.
    colours: Vec<[u8; 3]>,
    ranges: Vec<(f64, f64)>,
}

impl Display {
    /// `None` when the tags are absent or do not parse.
    fn of(reader: &TiffReader, ifd: &Ifd) -> Option<Display> {
        let counts = reader.entry_u64(ifd.get(tags::IJ_METADATA_BYTE_COUNTS)?).ok()?;
        let data = reader.entry_bytes(ifd.get(tags::IJ_METADATA)?).ok()?;
        Display::parse(&counts, &data)
    }

    /// `counts[0]` is the header's length and each later count one item's.
    fn parse(counts: &[u64], data: &[u8]) -> Option<Display> {
        let head = usize::try_from(*counts.first()?).ok()?;
        let header = data.get(..head)?;
        let big = match header.get(..4)? {
            b"IJIJ" => true,
            b"JIJI" => false,
            _ => return None,
        };
        let word = |b: &[u8; 4]| if big { u32::from_be_bytes(*b) } else { u32::from_le_bytes(*b) };
        let double = |b: &[u8; 8]| f64::from_bits(if big { u64::from_be_bytes(*b) } else { u64::from_le_bytes(*b) });
        let mut out = Display::default();
        let (mut at, mut lengths) = (head, counts[1..].iter());
        for pair in header[4..].as_chunks::<4>().0.as_chunks::<2>().0 {
            // The type is four ASCII letters, read as a word in file order.
            let kind = word(&pair[0]).to_be_bytes();
            for _ in 0..word(&pair[1]) {
                let len = usize::try_from(*lengths.next()?).ok()?;
                let item = data.get(at..at.checked_add(len)?)?;
                at += len;
                match &kind {
                    b"luts" if len == 768 => out.colours.push([item[255], item[511], item[767]]),
                    b"rang" => out
                        .ranges
                        .extend(item.as_chunks::<8>().0.as_chunks::<2>().0.iter().map(|[min, max]| (double(min), double(max)))),
                    _ => {}
                }
            }
        }
        Some(out)
    }
}

/// Micrometres in one `unit`. ImageJ writes a non-ASCII unit as a `\uXXXX`
/// escape, so both spellings are known.
fn micrometres_per(unit: &str) -> Option<f64> {
    match unit {
        "micron" | "microns" | "um" | "µm" | "μm" | "\\u00B5m" | "\\u03BCm" | "micrometer" | "micrometre" => Some(1.0),
        "nm" | "nanometer" | "nanometre" => Some(1e-3),
        "Å" | "\\u00C5" | "angstrom" => Some(1e-4),
        "mm" | "millimeter" | "millimetre" => Some(1e3),
        "cm" | "centimeter" | "centimetre" => Some(1e4),
        "m" | "meter" | "metre" => Some(1e6),
        "inch" | "inches" | "in" => Some(25_400.0),
        _ => None,
    }
}

/// The pages of a stack.
enum Pages {
    /// One IFD per page.
    Ifds(Vec<InnerLevel>),
    /// The first page's IFD, with page `k` its samples `k * stride` bytes on.
    Contiguous { first: Box<InnerLevel>, stride: u64 },
}

impl Pages {
    fn page(&self, k: u64) -> Result<Cow<'_, InnerLevel>> {
        match self {
            Pages::Ifds(pages) => pages
                .get(k as usize)
                .map(Cow::Borrowed)
                .ok_or_else(|| Error::InvalidFormat(format!("page {k} is past the stack's {} pages", pages.len()))),
            Pages::Contiguous { first, stride } => {
                let by = k
                    .checked_mul(*stride)
                    .ok_or_else(|| Error::InvalidFormat(format!("page {k} of {stride} bytes overflows")))?;
                Ok(Cow::Owned(first.shifted(by)?))
            }
        }
    }
}

/// An ImageJ stack read as one level whose planes are its pages.
pub(crate) struct StackLevel {
    info: LevelInfo,
    pages: Pages,
    /// Samples per page, which is the channels each page holds.
    samples: u32,
    /// Pages per plane, the description's `channels`.
    channels: u32,
    slices: u32,
}

/// The pages a read touches, and its channels counted from the first of them.
struct Picked<'a> {
    pages: Vec<Cow<'a, InnerLevel>>,
    c: (u32, u32),
}

impl Picked<'_> {
    fn refs(&self) -> Vec<&InnerLevel> {
        self.pages.iter().map(AsRef::as_ref).collect()
    }
}

impl StackLevel {
    /// The pages holding channels `c` of `plane`.
    fn pick(&self, plane: Plane, (c0, c1): (u32, u32)) -> Result<Picked<'_>> {
        let (first, last) = (c0 / self.samples, c1.saturating_sub(1) / self.samples);
        let at = u64::from(self.channels) * (u64::from(plane.z) + u64::from(self.slices) * u64::from(plane.t));
        let pages = (first..=last).map(|p| self.pages.page(at + u64::from(p))).collect::<Result<Vec<_>>>()?;
        let base = first * self.samples;
        Ok(Picked { pages, c: (c0 - base, c1 - base) })
    }
}

impl LevelBackend for StackLevel {
    fn info(&self) -> &LevelInfo {
        &self.info
    }

    fn decode(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage) -> Result<Array> {
        let picked = self.pick(sel.plane, sel.c)?;
        read_pages(&picked.refs(), self.samples, picked.c, rect, layout)
    }

    fn decode_into(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage, out: &mut [u8]) -> Result<()> {
        let picked = self.pick(sel.plane, sel.c)?;
        read_pages_into(&picked.refs(), self.samples, picked.c, rect, layout, out)
    }
}

/// The stack `desc` describes over `ifds`, as one image and its one level.
///
/// `Err` holds the note that says why the pages cannot be laid out as the
/// description says, so that they read as separate images instead.
pub(crate) fn stack(
    source: &Arc<dyn Source>,
    reader: &TiffReader,
    ifds: &[Ifd],
    desc: &Description,
) -> Result<std::result::Result<(ImageDesc, StackLevel), Note>> {
    let (c, z, t, n) = (desc.channels, desc.slices, desc.frames, desc.images);
    if !desc.planes_agree() {
        let made = u64::from(c) * u64::from(z) * u64::from(t);
        return Ok(Err(Note::material(format!(
            "The ImageJ description's channels={c}, slices={z} and frames={t} make {made} images, not the {n} it names; reading each page as its own image"
        ))));
    }
    let first = page(source, reader, &ifds[0])?;
    let pages = if ifds.len() as u64 == u64::from(n) {
        let pages = ifds
            .iter()
            .map(|ifd| page(source, reader, ifd))
            .collect::<Result<Vec<_>>>()?;
        if let Some(k) = pages.iter().position(|p| !same_kind(p, &first)) {
            return Ok(Err(Note::material(format!(
                "Page {k} of the ImageJ stack differs in size or samples from the first; reading each page as its own image"
            ))));
        }
        Pages::Ifds(pages)
    } else if ifds.len() == 1
        && let Some((start, stride)) = first.contiguous_span()
        && stride.checked_mul(u64::from(n)).and_then(|all| all.checked_add(start)).is_some_and(|end| end <= source.len())
    {
        Pages::Contiguous { first: Box::new(first.clone()), stride }
    } else {
        return Ok(Err(Note::material(format!(
            "The ImageJ description names {n} images, but the file holds {} page(s) and the rest are not stored after the first; reading each page as its own image",
            ifds.len()
        ))));
    };

    let samples = first.info.axes.c.size.max(1);
    let total = c.checked_mul(samples).ok_or_else(|| Error::InvalidFormat(format!("{c} channels of {samples} samples overflow")))?;
    let extent = |n: u32| if n > 1 { AxisExtent::full(n) } else { AxisExtent::ABSENT };
    let axes = Axes { c: extent(total), z: extent(z), t: extent(t), dimension_order: DimensionOrder::XYCZT };
    let (channel_storage, photometric) = if c == 1 {
        (first.info.channel_storage, first.info.photometric)
    } else if samples == 1 {
        (ChannelStorage::Planar, Photometric::Multichannel)
    } else {
        (ChannelStorage::Interleaved, Photometric::Multichannel)
    };
    let info = LevelInfo { channel_storage, photometric, axes, downsample: 1.0, ..first.info.clone() };
    let image = ImageDesc {
        role: ImageRole::Pyramid,
        name: None,
        base_dimensions: (info.width, info.height),
        level_count: 1,
        sample_type: info.sample_type,
        channel_storage,
        photometric,
        axes,
    };
    Ok(Ok((image, StackLevel { info, pages, samples, channels: c, slices: z })))
}

/// Whether two pages share a size, sample type and sample count, so they
/// stack as planes of one image.
fn same_kind(a: &InnerLevel, b: &InnerLevel) -> bool {
    let (a, b) = (&a.info, &b.info);
    (a.width, a.height, a.sample_type, a.axes.c, a.photometric) == (b.width, b.height, b.sample_type, b.axes.c, b.photometric)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hyperstack_description_names_its_axes_and_unit() {
        let d = parse("ImageJ=1.11a\nimages=24\nchannels=4\nslices=3\nframes=2\nhyperstack=true\nspacing=1.5\nunit=um\n").unwrap();
        assert_eq!((d.images, d.channels, d.slices, d.frames), (24, 4, 3, 2));
        assert!(d.planes_agree());
        assert_eq!((d.unit.as_deref(), d.spacing), (Some("um"), Some(1.5)));
        assert_eq!(d.micrometres_per_unit(), Some(1.0));
        assert_eq!(d.entries[0], ("ImageJ".to_owned(), "1.11a".to_owned()));
    }

    #[test]
    fn a_plain_stack_is_focal_planes() {
        let d = parse("ImageJ=1.54f\nimages=6\nunit=\\u00B5m\n").unwrap();
        assert_eq!((d.channels, d.slices, d.frames), (1, 6, 1));
        assert_eq!(d.micrometres_per_unit(), Some(1.0));
        let single = parse("ImageJ=1.54f\nunit=nm\n").unwrap();
        assert_eq!((single.images, single.slices), (1, 1));
        assert_eq!(single.micrometres_per_unit(), Some(1e-3));
    }

    /// A header of `luts` x2 and `rang` x1, then two colour tables, green and
    /// magenta, and the two channels' ranges, in either byte order.
    fn metadata(big: bool) -> (Vec<u64>, Vec<u8>) {
        let word = |v: u32| if big { v.to_be_bytes() } else { v.to_le_bytes() };
        let mut data = if big { b"IJIJ".to_vec() } else { b"JIJI".to_vec() };
        for (kind, n) in [(b"luts", 2u32), (b"rang", 1)] {
            data.extend(word(u32::from_be_bytes(*kind)));
            data.extend(word(n));
        }
        for (r, g, b) in [(0u8, 1u8, 0u8), (1, 0, 1)] {
            for scale in [r, g, b] {
                data.extend((0..=255u8).map(|v| v * scale));
            }
        }
        for v in [10.0f64, 900.0, 0.5, 4095.0] {
            data.extend(if big { v.to_be_bytes() } else { v.to_le_bytes() });
        }
        (vec![20, 768, 768, 32], data)
    }

    #[test]
    fn colour_tables_and_ranges_read_in_either_byte_order() {
        for big in [true, false] {
            let (counts, data) = metadata(big);
            let display = Display::parse(&counts, &data).unwrap();
            assert_eq!(display.colours, vec![[0, 255, 0], [255, 0, 255]], "big-endian {big}");
            assert_eq!(display.ranges, vec![(10.0, 900.0), (0.5, 4095.0)], "big-endian {big}");
        }
        let (counts, mut data) = metadata(true);
        data[..4].copy_from_slice(b"XXXX");
        assert_eq!(Display::parse(&counts, &data), None, "another magic");
        let (_, data) = metadata(false);
        assert_eq!(Display::parse(&[20, 768, 768, 64], &data), None, "a count past the data");
    }

    #[test]
    fn counts_that_miss_the_images_or_another_description_are_refused() {
        assert!(!parse("ImageJ=1.11a\nimages=24\nchannels=4\nslices=3\n").unwrap().planes_agree());
        assert!(parse("Aperio Image Library v12\n").is_none());
        assert_eq!(parse("ImageJ=1.11a\nimages=2\nunit=pixel\n").unwrap().micrometres_per_unit(), None);
    }
}
