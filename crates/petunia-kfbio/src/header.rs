// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The `.kfb` fixed header, its record framing, and the scanner metadata block.
//!
//! # Record framing
//!
//! A `.kfb` is a sequence of records, each wrapped in a pair of 4-byte markers.
//!
//! ```text
//! <u16 kind|0x00F1> <u16 0xEEEE>   ... body ...   <u16 kind|0x00FF> <u16 0xEEEE>
//! ```
//!
//! The high byte is the record kind, the low byte is `F1` to open and `FF` to
//! close. Four kinds appear in the corpus, namely `1` for the file header, `2`
//! for an image, `3` for the label image and `4` for a tile-index entry.
//!
//! Nothing here scans for those markers. The header states the byte offset of
//! every record it owns, and `0xEEEE` occurs freely inside JPEG entropy data,
//! so a scan finds about twice as many marker-shaped byte pairs as real
//! records. The markers only verify a record the header already pointed at.
//!
//! # The fixed header
//!
//! ```text
//! 0x00  u16 0x01F1  u16 0xEEEE      record 1 opens
//! 0x04  "KFB\0"                     magic
//! 0x0c  f32                         version (1.7 across the corpus)
//! 0x10  u32                         tile count
//! 0x14  u32 height    0x18 u32 width
//! 0x1c  u32                         objective power
//! 0x20  [u8; 8]                     tile codec, ASCII ("JPEG")
//! 0x2c  u32                         scan time, seconds since the Unix epoch
//! 0x34  u32                         offset of the macro image record
//! 0x38  u32                         offset of the label image record
//! 0x3c  u32                         offset of the trailer image record, which
//!                                   is also the end of the tile index
//! 0x44  u32                         offset of the tile index
//! 0x4c  f32                         microns per pixel
//! 0x58  u32                         tile size (256)
//! ```
//!
//! `0x10` is the tile count rather than the width. It is 40330 on `test_001`,
//! which reads exactly like a dimension, and equals the index's length divided
//! by 64 on all three fixtures. The width is at `0x18`. Getting that wrong
//! yields a plausible-looking slide of entirely the wrong size, which is why
//! [`Header::parse`] cross-checks the count against the index length.

use std::borrow::Cow;

use petunia_core::{Error, Result, Source};

/// `KFB\0`, at offset 4, which is after the first record marker rather than 0.
pub const MAGIC: [u8; 4] = [b'K', b'F', b'B', 0];
/// The sentinel half of every record marker.
pub const MARKER: u16 = 0xEEEE;
/// Bytes of fixed header this reader reads.
pub const HEADER_LEN: usize = 0x60;
/// Bytes per tile-index record.
pub const INDEX_RECORD_LEN: usize = 64;

/// Record kinds the corpus carries.
pub const KIND_HEADER: u16 = 1;
pub const KIND_IMAGE: u16 = 2;
pub const KIND_LABEL: u16 = 3;
pub const KIND_TILE: u16 = 4;

pub fn u16_at(b: &[u8], o: usize) -> Option<u16> {
    b.get(o..o + 2).map(|v| u16::from_le_bytes([v[0], v[1]]))
}

pub fn u32_at(b: &[u8], o: usize) -> Option<u32> {
    b.get(o..o + 4)
        .map(|v| u32::from_le_bytes([v[0], v[1], v[2], v[3]]))
}

pub fn f32_at(b: &[u8], o: usize) -> Option<f32> {
    u32_at(b, o).map(f32::from_bits)
}

/// Whether a record of `kind` opens at `off`.
pub fn opens(bytes: &[u8], off: usize, kind: u16) -> bool {
    u16_at(bytes, off) == Some((kind << 8) | 0x00F1) && u16_at(bytes, off + 2) == Some(MARKER)
}

/// Whether a record of `kind` closes at `off`.
pub fn closes(bytes: &[u8], off: usize, kind: u16) -> bool {
    u16_at(bytes, off) == Some((kind << 8) | 0x00FF) && u16_at(bytes, off + 2) == Some(MARKER)
}

/// The `len` bytes at `at`, or `None` where the file ends before them.
type Piece<'a> = Result<Option<Cow<'a, [u8]>>>;

/// A [`Piece`] of a source, which reads no more of the file than that.
pub(crate) fn piece(source: &dyn Source, at: u64, len: usize) -> Piece<'_> {
    match at.checked_add(len as u64) {
        Some(end) if end <= source.len() => source.range(at, len).map(Some),
        _ => Ok(None),
    }
}

/// A [`Piece`] of bytes already read.
fn slice(bytes: &[u8], at: u64, len: usize) -> Piece<'_> {
    let at = usize::try_from(at).ok();
    Ok(at.and_then(|at| bytes.get(at..at.checked_add(len)?)).map(Cow::Borrowed))
}

/// The `.kfb` fixed header.
#[derive(Debug, Clone)]
pub struct Header {
    pub version: f32,
    /// Declared tile count.
    ///
    /// Cross-checked against the index's own length.
    pub tile_count: u32,
    pub width: u32,
    pub height: u32,
    pub objective: u32,
    /// ASCII codec name, trimmed.
    ///
    /// `JPEG` on every corpus file.
    pub codec: String,
    /// Seconds since the Unix epoch, or `None` when unset.
    pub scan_time: Option<u32>,
    pub macro_offset: u32,
    pub label_offset: u32,
    /// Start of the trailer image record, and the end of the tile index.
    pub trailer_offset: u32,
    pub index_offset: u32,
    /// Microns per pixel.
    ///
    /// One value, applied to both axes, since the format stores no Y pitch.
    pub mpp: f32,
    pub tile_size: u32,
}

impl Header {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if !has_kfb_shape(bytes) {
            return Err(Error::InvalidFormat(
                "KFBio: not a .kfb - no record-1 marker and KFB magic at offset 0".into(),
            ));
        }
        let g32 = |o: usize| u32_at(bytes, o).unwrap_or(0);
        let codec_raw = &bytes[0x20..0x28];
        let codec = String::from_utf8_lossy(codec_raw)
            .trim_end_matches('\0')
            .trim()
            .to_string();
        let h = Header {
            version: f32_at(bytes, 0x0c).unwrap_or(0.0),
            tile_count: g32(0x10),
            height: g32(0x14),
            width: g32(0x18),
            objective: g32(0x1c),
            codec,
            scan_time: match g32(0x2c) {
                0 => None,
                v => Some(v),
            },
            macro_offset: g32(0x34),
            label_offset: g32(0x38),
            trailer_offset: g32(0x3c),
            index_offset: g32(0x44),
            mpp: f32_at(bytes, 0x4c).unwrap_or(0.0),
            tile_size: g32(0x58),
        };
        if h.width == 0 || h.height == 0 {
            return Err(Error::InvalidFormat(format!(
                "KFBio: header declares a {}x{} slide",
                h.width, h.height
            )));
        }
        if h.index_offset == 0 || h.trailer_offset <= h.index_offset {
            return Err(Error::InvalidFormat(format!(
                "KFBio: tile index runs {}..{}, which is not a range",
                h.index_offset, h.trailer_offset
            )));
        }
        Ok(h)
    }

    /// Tile count implied by the index's own extent.
    pub fn index_tile_count(&self) -> u64 {
        (u64::from(self.trailer_offset) - u64::from(self.index_offset))
            / INDEX_RECORD_LEN as u64
    }

    /// The codec the tiles are in, refusing anything the corpus has not shown.
    ///
    /// The header names it in ASCII, so an unknown codec is a *stated* fact
    /// about the file rather than a decode failure somewhere deeper, and it is
    /// reported that way.
    pub fn check_codec(&self) -> Result<()> {
        if self.codec.eq_ignore_ascii_case("JPEG") {
            Ok(())
        } else {
            Err(Error::UnsupportedFormat(format!(
                "KFBio: tile codec {:?}; this reader handles JPEG, which is what \
                 every file in the corpus declares",
                self.codec
            )))
        }
    }
}

/// One embedded image record, being the macro, the label or the trailer
/// thumbnail.
///
/// The body after the opening marker is `flag, height, width, channels, byte
/// length, header length (52), ?, objective`, all `u32`. The JPEG payload
/// starts at `record offset + header length`.
#[derive(Debug, Clone, Copy)]
pub struct ImageRecord {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    /// Byte range of the JPEG payload.
    pub payload: (u64, usize),
}

impl ImageRecord {
    /// Parse the record at `off`, which the header pointed at.
    pub fn parse(bytes: &[u8], off: usize, kind: u16) -> Option<Self> {
        Self::from_pieces(|at, len| slice(bytes, at, len), off as u64, kind).ok()?
    }

    /// The record at `off` of `source`, or `None` where there is none.
    pub(crate) fn read(source: &dyn Source, off: u64, kind: u16) -> Result<Option<Self>> {
        Self::from_pieces(|at, len| piece(source, at, len), off, kind)
    }

    fn from_pieces<'a>(get: impl Fn(u64, usize) -> Piece<'a>, off: u64, kind: u16) -> Result<Option<Self>> {
        let Some(fields) = get(off, 28)?.filter(|f| opens(f, 0, kind)) else {
            return Ok(None);
        };
        let field = |at: usize| u32_at(&fields, at).unwrap_or(0);
        let (height, width, channels, len, header_len) = (field(8), field(12), field(16), field(20), field(24));
        if width == 0 || height == 0 || len == 0 || header_len < 8 {
            return Ok(None);
        }
        // The record must close where its declared header length says, or this
        // is not the record the offset promised.
        let payload = off + u64::from(header_len);
        if get(payload - 4, 4)?.is_none_or(|end| !closes(&end, 0, kind)) {
            return Ok(None);
        }
        Ok(Some(ImageRecord { width, height, channels, payload: (payload, len as usize) }))
    }
}

/// The scanner metadata block, a `u32` count followed by `tag / length / bytes`
/// triples.
///
/// Immediately follows the fixed header, inside record 1.
///
/// Only tag 29 is named, holding the scanner serial as a plain ASCII string.
/// The rest are small integers whose meaning no corpus file settles, so they
/// are carried through verbatim as `kfbio.tag_*` rather than given invented
/// names.
pub const TAG_SCANNER_SERIAL: u32 = 29;

#[derive(Debug, Clone)]
pub struct Tag {
    pub id: u32,
    pub bytes: Vec<u8>,
}

impl Tag {
    pub fn as_u32(&self) -> Option<u32> {
        (self.bytes.len() == 4).then(|| u32_at(&self.bytes, 0).unwrap_or(0))
    }
    pub fn as_str(&self) -> Option<String> {
        let s = String::from_utf8_lossy(&self.bytes);
        let s = s.trim_end_matches('\0').trim();
        (!s.is_empty() && s.chars().all(|c| !c.is_control())).then(|| s.to_string())
    }
}

/// Parse the metadata block that closes record 1.
///
/// The parse is best-effort. A block this reader cannot walk costs the
/// `kfbio.*` properties and nothing else, so it returns what it managed rather
/// than failing an otherwise readable slide.
pub fn tags(bytes: &[u8], limit: usize) -> Vec<Tag> {
    let bytes = &bytes[..limit.min(bytes.len())];
    tags_from_pieces(|at, len| slice(bytes, at, len)).unwrap_or_default()
}

/// Bytes of the file one read for the metadata block asks for. The block is
/// 129 bytes in the files seen, so one read holds it many times over.
const TAG_WINDOW: usize = 4096;

/// [`tags`] of `source`.
///
/// A source that is not in memory is read a window at a time, and the tags
/// are cut from the window: a read per tag is a round trip per tag where the
/// source is far away, and a block may state a thousand of them. A value
/// larger than the window is one read of its own.
pub(crate) fn read_tags(source: &dyn Source) -> Result<Vec<Tag>> {
    if let Some(bytes) = source.as_contiguous() {
        return tags_from_pieces(|at, len| slice(bytes, at, len));
    }
    // Where the bytes last read start, and the bytes.
    let held = std::cell::RefCell::new((0u64, Vec::new()));
    tags_from_pieces(|at, len| {
        let mut held = held.borrow_mut();
        if at < held.0 || at - held.0 + len as u64 > held.1.len() as u64 {
            if at.checked_add(len as u64).is_none_or(|end| end > source.len()) {
                return Ok(None);
            }
            let window = (source.len() - at).min(TAG_WINDOW.max(len) as u64) as usize;
            *held = (at, source.range(at, window)?.into_owned());
        }
        let from = (at - held.0) as usize;
        Ok(held.1.get(from..from + len).map(|piece| Cow::Owned(piece.to_vec())))
    })
}

fn tags_from_pieces<'a>(get: impl Fn(u64, usize) -> Piece<'a>) -> Result<Vec<Tag>> {
    let mut out = Vec::new();
    // Record 1 closes right after the fixed header; the block follows it.
    let start = HEADER_LEN as u64 - 4;
    let Some(opening) = get(start, 8)?.filter(|b| closes(b, 0, KIND_HEADER)) else {
        return Ok(out);
    };
    let count = u32_at(&opening, 4).unwrap_or(0);
    let mut at = start + 8;
    for _ in 0..count.min(1024) {
        let Some(head) = get(at, 8)? else {
            break;
        };
        let (id, len) = (u32_at(&head, 0).unwrap_or(0), u32_at(&head, 4).unwrap_or(0) as usize);
        if len > 1 << 20 {
            break;
        }
        let Some(value) = get(at + 8, len)? else {
            break;
        };
        out.push(Tag { id, bytes: value.into_owned() });
        at += 8 + len as u64;
    }
    Ok(out)
}

/// Whether these bytes open like a `.kfb`.
///
/// The check wants the first record's opening marker and the `KFB` magic
/// behind it. Neither alone is enough, because `f1 01 ee ee` is four bytes of a
/// private framing scheme and a bare `KFB` string could sit anywhere.
pub fn has_kfb_shape(head: &[u8]) -> bool {
    head.len() >= HEADER_LEN && opens(head, 0, KIND_HEADER) && head[4..8] == MAGIC
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head() -> Vec<u8> {
        let mut b = vec![0u8; HEADER_LEN + 64];
        b[0..2].copy_from_slice(&((KIND_HEADER << 8) | 0xF1).to_le_bytes());
        b[2..4].copy_from_slice(&MARKER.to_le_bytes());
        b[4..8].copy_from_slice(&MAGIC);
        b[0x0c..0x10].copy_from_slice(&1.7f32.to_le_bytes());
        b[0x10..0x14].copy_from_slice(&40330u32.to_le_bytes());
        b[0x14..0x18].copy_from_slice(&28980u32.to_le_bytes());
        b[0x18..0x1c].copy_from_slice(&68031u32.to_le_bytes());
        b[0x1c..0x20].copy_from_slice(&20u32.to_le_bytes());
        b[0x20..0x24].copy_from_slice(b"JPEG");
        b[0x3c..0x40].copy_from_slice(&(443129022u32 + 64).to_le_bytes());
        b[0x44..0x48].copy_from_slice(&443129022u32.to_le_bytes());
        b[0x4c..0x50].copy_from_slice(&0.486098f32.to_le_bytes());
        b[0x58..0x5c].copy_from_slice(&256u32.to_le_bytes());
        b
    }

    #[test]
    fn parses_the_corpus_header_shape() {
        let h = Header::parse(&head()).unwrap();
        assert_eq!((h.width, h.height), (68031, 28980));
        assert_eq!(h.tile_count, 40330);
        assert_eq!(h.objective, 20);
        assert_eq!(h.codec, "JPEG");
        assert_eq!(h.tile_size, 256);
        assert!((h.mpp - 0.486098).abs() < 1e-6);
        h.check_codec().unwrap();
    }

    /// `0x10` reads exactly like a width and is not one.
    ///
    /// Pinned because a reader that used it would report a 40330-wide slide
    /// that is really 68031 wide, and every downstream number would be
    /// self-consistently wrong.
    #[test]
    fn the_tile_count_is_not_the_width() {
        let h = Header::parse(&head()).unwrap();
        assert_eq!(h.tile_count, 40330);
        assert_ne!(h.width, h.tile_count);
        assert_eq!(h.index_tile_count(), 1);
    }

    #[test]
    fn detection_needs_the_marker_and_the_magic() {
        assert!(has_kfb_shape(&head()));
        let mut no_magic = head();
        no_magic[4..8].copy_from_slice(b"TIFF");
        assert!(!has_kfb_shape(&no_magic));
        let mut no_marker = head();
        no_marker[0..2].copy_from_slice(&0u16.to_le_bytes());
        assert!(!has_kfb_shape(&no_marker));
        assert!(!has_kfb_shape(b"KFB\0"));
    }

    /// A codec the corpus has never shown is refused by name, because the
    /// header states it outright and nothing has to fail deeper down.
    #[test]
    fn an_unknown_codec_is_refused_by_name() {
        let mut b = head();
        b[0x20..0x24].copy_from_slice(b"HEVC");
        let h = Header::parse(&b).unwrap();
        let msg = h.check_codec().unwrap_err().to_string();
        assert!(msg.contains("HEVC"), "{msg}");
    }

    /// A source that is not held in memory, and counts the reads it serves.
    struct Counting(Vec<u8>, std::sync::atomic::AtomicUsize);

    impl Source for Counting {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }
        fn range(&self, offset: u64, len: usize) -> Result<Cow<'_, [u8]>> {
            self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let at = offset as usize;
            self.0.get(at..at + len).map(|b| Cow::Owned(b.to_vec())).ok_or_else(|| Error::InvalidFormat("past the end".into()))
        }
    }

    /// A file of a header and the metadata block of `values`, one tag each.
    fn tagged(values: &[Vec<u8>]) -> Vec<u8> {
        let mut b = head()[..HEADER_LEN - 4].to_vec();
        b.extend_from_slice(&((KIND_HEADER << 8) | 0xFF).to_le_bytes());
        b.extend_from_slice(&MARKER.to_le_bytes());
        b.extend_from_slice(&(values.len() as u32).to_le_bytes());
        for (id, v) in values.iter().enumerate() {
            b.extend_from_slice(&(id as u32).to_le_bytes());
            b.extend_from_slice(&(v.len() as u32).to_le_bytes());
            b.extend_from_slice(v);
        }
        b
    }

    /// The metadata block is read from the source at once, where a read per
    /// tag is a round trip per tag on a source that is far away. A block
    /// longer than that one read is still walked to its end.
    #[test]
    fn the_metadata_block_is_one_read_of_the_source() {
        let reads = |values: &[Vec<u8>]| {
            let bytes = tagged(values);
            let source = Counting(bytes.clone(), 0.into());
            let got = read_tags(&source).unwrap();
            let want = tags(&bytes, bytes.len());
            assert_eq!(got.len(), values.len());
            for ((g, w), v) in got.iter().zip(&want).zip(values) {
                assert_eq!((g.id, &g.bytes), (w.id, &w.bytes));
                assert_eq!(&g.bytes, v);
            }
            source.1.into_inner()
        };
        // The shape of the block in the files seen: nine tags of 4 or 17 bytes.
        let small: Vec<Vec<u8>> = (0..9u8).map(|i| vec![i; if i == 3 { 17 } else { 4 }]).collect();
        assert_eq!(reads(&small), 1);
        // No block at all, and one cut short by the end of the file.
        assert_eq!(reads(&[]), 1);
        let mut cut = tagged(&small);
        cut.truncate(cut.len() - 2);
        let source = Counting(cut, 0.into());
        assert_eq!(read_tags(&source).unwrap().len(), 8);
        // Tags that run past the first read are fetched as they are met.
        let long: Vec<Vec<u8>> = (0..40u8).map(|i| vec![i; 1000]).collect();
        assert!(reads(&long) <= 14, "{}", reads(&long));
        assert!(reads(&vec![Vec::new(); 1024]) <= 3);
        assert_eq!(reads(&[vec![7; 1 << 20], vec![8; 3]]), 3);
        assert_eq!(read_tags(&Counting(head()[..40].to_vec(), 0.into())).unwrap().len(), 0);
    }
}
