// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Hand-rolled DICOM parser scoped to whole-slide imaging.
//!
//! Covers the Part 5 transfer syntaxes real WSI scanners emit.
//!
//! - Explicit VR little-endian, the default for the file-meta block and most
//!   non-encapsulated datasets.
//! - Implicit VR little-endian, which falls back to a small built-in
//!   tag-to-VR table for the tags this reader consumes and treats anything
//!   else as a raw byte run.
//! - The encapsulated syntaxes, where the dataset is explicit VR little-endian
//!   and only `PixelData` is a fragmented item stream, walked into per-frame
//!   byte ranges without copying, or, for an open ([`parse_source`]), read up
//!   to its offset table.
//!
//! Four things are out of scope. Big-endian is deprecated and not emitted by
//! modern WSI, and encrypted or signed datasets, networking and write paths are
//! all absent.

use std::collections::BTreeMap;

use petunia_core::Source;

use crate::error::{Error, Result};

/// 32-bit DICOM tag in `(group << 16) | element` form. Reading a
/// tag like `(0028, 0010)` (Rows) is `0x00280010_u32`.
pub type Tag = u32;

/// DICOM Value Representation, the 2-byte type code that prefixes each
/// Explicit-VR element.
///
/// It is carried through to consumers so they can pick the right typed
/// accessor. For an Implicit-VR stream the parser fills it in from a small
/// built-in dictionary covering the WSI tags this reader consumes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(clippy::upper_case_acronyms)]
pub enum Vr {
    AE, AS, AT, CS, DA, DS, DT, FL, FD, IS, LO, LT, OB, OD, OF, OL,
    OV, OW, PN, SH, SL, SQ, SS, ST, SV, TM, UC, UI, UL, UN, UR, US,
    UT, UV,
}

impl Vr {
    fn from_bytes(b: [u8; 2]) -> Option<Self> {
        Some(match &b {
            b"AE" => Vr::AE, b"AS" => Vr::AS, b"AT" => Vr::AT,
            b"CS" => Vr::CS, b"DA" => Vr::DA, b"DS" => Vr::DS,
            b"DT" => Vr::DT, b"FL" => Vr::FL, b"FD" => Vr::FD,
            b"IS" => Vr::IS, b"LO" => Vr::LO, b"LT" => Vr::LT,
            b"OB" => Vr::OB, b"OD" => Vr::OD, b"OF" => Vr::OF,
            b"OL" => Vr::OL, b"OV" => Vr::OV, b"OW" => Vr::OW,
            b"PN" => Vr::PN, b"SH" => Vr::SH, b"SL" => Vr::SL,
            b"SQ" => Vr::SQ, b"SS" => Vr::SS, b"ST" => Vr::ST,
            b"SV" => Vr::SV, b"TM" => Vr::TM, b"UC" => Vr::UC,
            b"UI" => Vr::UI, b"UL" => Vr::UL, b"UN" => Vr::UN,
            b"UR" => Vr::UR, b"US" => Vr::US, b"UT" => Vr::UT,
            b"UV" => Vr::UV,
            _ => return None,
        })
    }

    /// Per Part 5 §7.1.2, a long-form VR uses a 4-byte length prefixed by 2
    /// reserved bytes, and a short-form VR uses a single 2-byte length.
    fn is_long_form(self) -> bool {
        matches!(
            self,
            Vr::OB | Vr::OD | Vr::OF | Vr::OL | Vr::OV | Vr::OW
                | Vr::SQ | Vr::SV | Vr::UC | Vr::UN | Vr::UR
                | Vr::UT | Vr::UV
        )
    }
}

/// One parsed DICOM element.
///
/// The `data` payload takes one of three shapes depending on the element kind.
/// It is scalar bytes, nested sequence items, or a list of frame fragments for
/// encapsulated PixelData.
#[derive(Debug, Clone)]
pub struct Element {
    pub tag: Tag,
    pub vr: Vr,
    pub data: ElementData,
}

#[derive(Debug, Clone)]
pub enum ElementData {
    /// Scalar bytes (every non-SQ, non-encapsulated element).
    Bytes(Vec<u8>),
    /// SQ items, each a fully-parsed nested dataset.
    ///
    /// A sequence with undefined length is still resolved to a `Vec` of items,
    /// and the Item and SequenceDelimiter markers are consumed at parse time.
    Sequence(Vec<Dataset>),
    /// Encapsulated PixelData. `fragments[i]` is the byte range of the i-th
    /// `(FFFE,E000)` item after the basic offset table, inside the source
    /// buffer. That is a *fragment*, which is a whole frame only when the
    /// encoder emitted one item per frame.
    ///
    /// The bytes are not copied, and a caller slices the source by
    /// `(offset, length)`.
    ///
    /// Grouping fragments into frames needs `NumberOfFrames`, which
    /// belongs to the dataset rather than to this element, so it
    /// happens one layer up (see `frames::resolve_fragments`). What
    /// the parser preserves for it is the basic offset table, where
    /// `basic_offset_table[f]` is the offset of frame `f`'s first fragment
    /// item, counted from `fragments_base`. It is empty when the BOT item is
    /// absent or zero-length, which is the common case, because real encoders
    /// frequently omit it. It is a hint to be checked rather than a structure
    /// to be trusted.
    ///
    /// `fragments` is `None` when only the head of the file was parsed
    /// ([`parse_source`]). The stream is then walked only if the basic offset
    /// table cannot place the frames.
    Encapsulated {
        fragments: Option<Vec<FrameRange>>,
        basic_offset_table: Vec<u32>,
        /// Absolute offset of the first fragment item's tag, which is
        /// the origin the basic offset table counts from (PS3.5 A.4).
        fragments_base: usize,
    },
    /// Native (uncompressed) PixelData stored as a length-prefixed byte run.
    ///
    /// The source byte range is recorded rather than copied, so a multi-GB
    /// native PixelData does not double the memory footprint. Per-frame slicing
    /// happens at decode time, where frame `i` lives at
    /// `offset + i * (rows * cols * bpp)`.
    Native(FrameRange),
}

/// Byte range of one encapsulated frame inside the source buffer.
///
/// A frame is the concatenation of its constituent items. DICOM allows more
/// than one fragment per frame, and they are coalesced at decode time by
/// reading the contiguous byte range.
#[derive(Debug, Clone, Copy)]
pub struct FrameRange {
    pub offset: usize,
    pub length: usize,
}

/// A flat key-value bag of elements at one nesting level.
///
/// Top-level datasets are returned by [`parse`]; nested datasets appear inside
/// [`ElementData::Sequence`] for SQ elements.
pub type Dataset = BTreeMap<Tag, Element>;

const TAG_PIXEL_DATA: Tag = 0x7FE0_0010;
const TAG_ITEM: Tag = 0xFFFE_E000;
const TAG_ITEM_DELIMITATION: Tag = 0xFFFE_E00D;
const TAG_SEQ_DELIMITATION: Tag = 0xFFFE_E0DD;
const UNDEFINED_LENGTH: u32 = 0xFFFF_FFFF;

/// The most sequences read one inside another. A slide nests a handful, and a
/// file may claim any number, each of them a call deeper on the stack.
const MAX_NESTING: u32 = 64;

/// One parsed DICOM file, holding its file-meta block, the main dataset, and a
/// borrowed view of the source bytes so encapsulated frame ranges slice
/// cheaply.
#[derive(Debug)]
pub struct DicomFile<'a> {
    pub meta: Dataset,
    pub dataset: Dataset,
    /// Transfer syntax UID from the file-meta block.
    ///
    /// Drives the dataset's encoding, which is explicit-VR LE, implicit-VR LE
    /// or encapsulated.
    pub transfer_syntax: String,
    /// Backing source buffer.
    ///
    /// Encapsulated PixelData `FrameRange` offsets index into this slice.
    pub source: &'a [u8],
}

impl<'a> DicomFile<'a> {
    /// Slice the source bytes for one encapsulated *fragment*.
    ///
    /// Returns `None` if the dataset doesn't have an encapsulated PixelData
    /// element or `idx` is out of range.
    ///
    /// A fragment is a whole frame only when the encoder emitted one
    /// item per frame, which is the common case but not a rule. Use
    /// [`crate::frames::FrameTable`] when a frame that spans several
    /// fragments has to come back as one buffer. That path can concatenate,
    /// and this one, returning a borrow of the source, cannot.
    pub fn fragment_bytes(&self, idx: usize) -> Option<&'a [u8]> {
        let pixel = self.dataset.get(&TAG_PIXEL_DATA)?;
        let fragments = match &pixel.data {
            ElementData::Encapsulated { fragments: Some(fragments), .. } => fragments,
            _ => return None,
        };
        let f = fragments.get(idx)?;
        self.source.get(f.offset..f.offset + f.length)
    }

    /// Number of encapsulated PixelData fragments in this dataset, or 0 if
    /// PixelData is missing or non-encapsulated.
    ///
    /// This is a frame count only for one-fragment-per-frame encoders; see
    /// [`Self::fragment_bytes`].
    pub fn fragment_count(&self) -> usize {
        self.dataset
            .get(&TAG_PIXEL_DATA)
            .and_then(|el| match &el.data {
                ElementData::Encapsulated { fragments, .. } => fragments.as_ref().map(Vec::len),
                _ => None,
            })
            .unwrap_or(0)
    }
}

/// Parse a DICOM file from a contiguous byte buffer.
///
/// The returned `DicomFile` borrows from the input so encapsulated frame ranges
/// stay zero-copy.
pub fn parse(bytes: &[u8]) -> Result<DicomFile<'_>> {
    Ok(parse_from(Cursor::new(bytes), &mut 0)?.0)
}

/// [`parse`], leaving the coordinates and measurements of annotations in
/// `bytes`, each an [`ElementData::Native`] range of them.
pub(crate) fn parse_in_place(bytes: &[u8]) -> Result<DicomFile<'_>> {
    let mut cursor = Cursor::new(bytes);
    cursor.in_place = true;
    Ok(parse_from(cursor, &mut 0)?.0)
}

/// Whether `source` has the bytes every DICOM file has after its preamble.
///
/// # Errors
///
/// When the source fails to read them.
pub(crate) fn has_magic(source: &dyn Source) -> Result<bool> {
    let mut magic = [0; 4];
    if source.len() < 132 {
        return Ok(false);
    }
    source.read_at(128, &mut magic)?;
    Ok(magic == *b"DICM")
}

/// The SOP class of the DICOM file in `source`, from its file-meta block, or
/// `None` when it is not a DICOM file or its block is not at its start.
pub(crate) fn media_storage_class(source: &dyn Source) -> Option<String> {
    let head = source.range(0, source.len().min(4096) as usize).ok()?;
    let mut cursor = Cursor::new(&head);
    cursor.expect_preamble().ok()?;
    parse_file_meta(&mut cursor).ok()?.0.get(&0x0002_0002)?.as_string()
}

/// Parse the head of the DICOM file in `source`, up to and including the
/// basic offset table of its `PixelData`.
///
/// A file's elements sit before its pixels, so an open reads a prefix rather
/// than the file, growing it fourfold until the parse reaches `PixelData` or
/// the file ends. The fragment stream is left unwalked (`fragments` is
/// `None`), and the returned file borrows nothing.
pub fn parse_source(source: &dyn Source) -> Result<DicomFile<'static>> {
    Ok(parse_head(source, None, 0)?.0)
}

/// [`parse_source`], keeping only the sequences tagged in `sequences`, at any
/// depth. Every other sequence is stepped over, unbuilt.
///
/// A slide reads a few sequences of each instance's head, and an instance may
/// carry others far larger, such as a navigation sequence of thousands of
/// items.
pub(crate) fn parse_source_keeping(source: &dyn Source, sequences: &'static [Tag]) -> Result<DicomFile<'static>> {
    Ok(parse_head(source, Some(sequences), 0)?.0)
}

/// [`parse_source_keeping`], reading `first` bytes to begin with where that
/// is more than the usual prefix, and returning with the file the bytes it
/// read. The instances of one slide have heads of nearly one size, so the
/// size one took tells how much of the next to read at once, where the usual
/// prefix would fall short and the head be read and parsed twice.
pub(crate) fn parse_source_keeping_from(
    source: &dyn Source,
    sequences: &'static [Tag],
    first: usize,
) -> Result<(DicomFile<'static>, usize)> {
    parse_head(source, Some(sequences), first)
}

fn parse_head(source: &dyn Source, keep: Option<&'static [Tag]>, first: usize) -> Result<(DicomFile<'static>, usize)> {
    let len = usize::try_from(source.len())
        .map_err(|_| Error::UnsupportedFormat("DICOM: a file larger than this target can address".into()))?;
    let mut n = len.min(HEAD_PREFIX.max(first));
    // The prefix read so far. A longer one is the same bytes and more, so
    // only what is past the last read is read again.
    let mut head: Vec<u8> = Vec::new();
    loop {
        source.read_append(head.len() as u64, n - head.len(), &mut head)?;
        let mut cursor = Cursor::new(&head);
        cursor.head_only = true;
        cursor.keep = keep;
        let mut need = 0;
        match parse_from(cursor, &mut need) {
            Ok((f, true)) => {
                return Ok((DicomFile { meta: f.meta, dataset: f.dataset, transfer_syntax: f.transfer_syntax, source: &[] }, n));
            }
            Ok((f, false)) if n == len => {
                return Ok((DicomFile { meta: f.meta, dataset: f.dataset, transfer_syntax: f.transfer_syntax, source: &[] }, n));
            }
            // Only a parse that ran out of bytes gets further with more of
            // them. Any other error is the file's, as when it is not DICOM,
            // and reading on would hold all of it to say the same.
            Err(e) if n == len || need <= head.len() => return Err(e),
            // At least the value the parse ran out in, such as a profile
            // larger than the prefix, and some of what follows it.
            _ => n = need.saturating_add(HEAD_PREFIX).max(n.saturating_mul(4)).min(len),
        }
    }
}

/// The first prefix [`parse_source`] reads, which holds the elements and the
/// offset table of a typical tiled instance.
const HEAD_PREFIX: usize = 16 << 10;

/// [`parse`] from `cursor`, and whether the parse stopped at `PixelData`
/// because the cursor reads the head only. A parse that runs out of bytes
/// sets `need` to the file offset it needed to read up to.
fn parse_from<'a>(mut cursor: Cursor<'a>, need: &mut usize) -> Result<(DicomFile<'a>, bool)> {
    let bytes = cursor.bytes;
    cursor.expect_preamble()?;

    // File meta info is always Explicit VR Little Endian per Part
    // 10. The first element (0002,0000) carries the file-meta
    // block length so we know exactly where to switch to the
    // dataset's transfer syntax.
    let meta = parse_file_meta(&mut cursor);
    *need = cursor.need;
    let (meta, meta_end) = meta?;

    let transfer_syntax = meta
        .get(&0x0002_0010)
        .and_then(|el| match &el.data {
            ElementData::Bytes(b) => Some(decode_string(b)),
            _ => None,
        })
        .ok_or_else(|| {
            Error::InvalidFormat(
                "DICOM file missing TransferSyntaxUID (0002,0010)".into(),
            )
        })?;

    let dataset_bytes = bytes.get(meta_end..).ok_or_else(|| {
        Error::InvalidFormat(
            "DICOM file truncated immediately after file-meta block".into(),
        )
    })?;
    let mut dataset_cursor = Cursor::new(dataset_bytes);
    dataset_cursor.absolute_offset = meta_end;
    dataset_cursor.head_only = cursor.head_only;
    dataset_cursor.keep = cursor.keep;
    dataset_cursor.in_place = cursor.in_place;

    let encoding = encoding_for(&transfer_syntax)?;
    let dataset = parse_dataset(&mut dataset_cursor, encoding, None);
    *need = dataset_cursor.need;
    let dataset = dataset?;

    let file = DicomFile { meta, dataset, transfer_syntax, source: bytes };
    Ok((file, dataset_cursor.stopped))
}

#[derive(Debug, Clone, Copy)]
struct Encoding {
    /// `true` for Explicit VR Little Endian, `false` for Implicit.
    explicit_vr: bool,
    /// `true` if PixelData is fragmented into encapsulated items
    /// (every transfer syntax other than Explicit/Implicit VR LE).
    encapsulated: bool,
}

fn encoding_for(uid: &str) -> Result<Encoding> {
    match uid {
        "1.2.840.10008.1.2" => Ok(Encoding {
            explicit_vr: false,
            encapsulated: false,
        }),
        "1.2.840.10008.1.2.1" => Ok(Encoding {
            explicit_vr: true,
            encapsulated: false,
        }),
        // Encapsulated transfer syntaxes -- dataset itself is
        // Explicit VR LE; only the PixelData blob is fragmented.
        // We list the ones DICOM WSI actually uses; other
        // encapsulated syntaxes (MPEG and the video codecs) fall
        // through.
        "1.2.840.10008.1.2.5"      // RLE Lossless
        | "1.2.840.10008.1.2.4.50" // JPEG Baseline (Process 1)
        | "1.2.840.10008.1.2.4.51" // JPEG Extended (2 & 4)
        | "1.2.840.10008.1.2.4.57" // JPEG Lossless 14
        | "1.2.840.10008.1.2.4.70" // JPEG Lossless 14-1
        | "1.2.840.10008.1.2.4.80" // JPEG-LS Lossless
        | "1.2.840.10008.1.2.4.81" // JPEG-LS Lossy
        | "1.2.840.10008.1.2.4.90" // JPEG 2000 Lossless Only
        | "1.2.840.10008.1.2.4.91" // JPEG 2000
        | "1.2.840.10008.1.2.4.201" // HTJ2K Lossless Only
        | "1.2.840.10008.1.2.4.202" // HTJ2K Lossless Only, RPCL
        | "1.2.840.10008.1.2.4.203" // HTJ2K
        => Ok(Encoding {
            explicit_vr: true,
            encapsulated: true,
        }),
        other => Err(Error::UnsupportedFormat(format!(
            "DICOM transfer syntax {other:?} not supported \
             (WSI scope is Explicit/Implicit VR LE + JPEG/JPEG-2000 \
             encapsulated frames)"
        ))),
    }
}

fn parse_file_meta(cursor: &mut Cursor<'_>) -> Result<(Dataset, usize)> {
    // First element is (0002,0000) FileMetaInformationGroupLength,
    // VR=UL, length=4. Read it explicitly to find the meta block's
    // end without trial-walking past it.
    let header_start = cursor.pos();
    let group = cursor.u16_le()?;
    let element = cursor.u16_le()?;
    if (group, element) != (0x0002, 0x0000) {
        return Err(Error::InvalidFormat(format!(
            "DICOM file: expected (0002,0000) FileMetaInformationGroupLength, \
             got ({group:04X},{element:04X})"
        )));
    }
    // File meta is always Explicit VR LE. (0002,0000) is UL with
    // length=4; the encoding rule is short-form so length is 2 bytes.
    let _vr = cursor.read_n(2)?;
    let length = cursor.u16_le()?;
    if length != 4 {
        return Err(Error::InvalidFormat(format!(
            "DICOM (0002,0000) length {length} != 4"
        )));
    }
    let meta_block_length = cursor.u32_le()?;
    let meta_block_end = cursor.pos() + meta_block_length as usize;
    let _ = header_start;

    // Walk remaining elements in the meta block. All Explicit VR LE.
    let mut meta = Dataset::new();
    while cursor.pos() < meta_block_end {
        let el = parse_element(
            cursor,
            Encoding {
                explicit_vr: true,
                encapsulated: false,
            },
            None,
        )?;
        if let Some(el) = el {
            meta.insert(el.tag, el);
        }
    }
    let absolute_end = cursor.absolute_offset + cursor.pos();
    Ok((meta, absolute_end))
}

fn parse_dataset(
    cursor: &mut Cursor<'_>,
    enc: Encoding,
    end: Option<usize>,
) -> Result<Dataset> {
    let mut out = Dataset::new();
    while !cursor.stopped && cursor.pos() < end.unwrap_or(cursor.len()) {
        // Item / sequence delimiters bubble up to the caller --
        // they end the enclosing item or sequence rather than
        // landing in the dataset.
        if cursor.peek_tag()? == TAG_ITEM_DELIMITATION
            || cursor.peek_tag()? == TAG_SEQ_DELIMITATION
        {
            // Consume the delimiter.
            let _ = cursor.u16_le()?;
            let _ = cursor.u16_le()?;
            let _ = cursor.u32_le()?;
            return Ok(out);
        }
        let Some(el) = parse_element(cursor, enc, None)? else {
            continue;
        };
        out.insert(el.tag, el);
    }
    Ok(out)
}

fn parse_element(
    cursor: &mut Cursor<'_>,
    enc: Encoding,
    item_terminator: Option<u32>,
) -> Result<Option<Element>> {
    let tag = cursor.tag()?;

    if let Some(term) = item_terminator
        && tag == term {
            // Caller-provided sentinel; consume the trailing 4-byte
            // length and return None so the caller's loop ends.
            let _ = cursor.u32_le()?;
            return Ok(None);
        }

    let (vr, length) = element_header(cursor, enc, tag)?;
    read_value(cursor, tag, vr, length, enc)
}

/// The VR and value length of the element whose tag the cursor has just read.
fn element_header(cursor: &mut Cursor<'_>, enc: Encoding, tag: Tag) -> Result<(Vr, u32)> {
    if enc.explicit_vr && !is_item_marker(tag) {
        // Explicit VR: 2-byte VR string, then either a 2-byte
        // length (short form) or [2 reserved + 4-byte length]
        // (long form).
        let vr_bytes = cursor.read_n(2)?;
        let vr = Vr::from_bytes([vr_bytes[0], vr_bytes[1]]).ok_or_else(
            || {
                Error::InvalidFormat(format!(
                    "DICOM element ({:04X},{:04X}) has unrecognised VR {:?}",
                    (tag >> 16) as u16,
                    tag as u16,
                    std::str::from_utf8(vr_bytes).unwrap_or("?")
                ))
            },
        )?;
        let length = if vr.is_long_form() {
            let _reserved = cursor.read_n(2)?;
            cursor.u32_le()?
        } else {
            cursor.u16_le()? as u32
        };
        Ok((vr, length))
    } else {
        // Implicit VR LE (or item marker, which is encoded the
        // same way): 4-byte length, no VR.
        let length = cursor.u32_le()?;
        let vr = match guess_implicit_vr(tag) {
            // Without a VR written, a length left undefined is what says an
            // element is a sequence: nothing else but encapsulated pixel data
            // may leave it so. A sequence the table below does not list is
            // then walked as one, and not refused as a value with no length.
            Vr::UN if length == UNDEFINED_LENGTH && !is_item_marker(tag) && tag != TAG_PIXEL_DATA => Vr::SQ,
            vr => vr,
        };
        Ok((vr, length))
    }
}

fn is_item_marker(tag: Tag) -> bool {
    matches!(tag, TAG_ITEM | TAG_ITEM_DELIMITATION | TAG_SEQ_DELIMITATION)
}

/// Resolve a VR for Implicit-VR-LE elements by tag.
///
/// The table covers the sequences the WSI reader looks inside and the tags
/// whose VR shapes how they are parsed, and anything else lands as `UN` raw
/// bytes. That is safe because the accessors read a value's bytes by the type
/// the caller asks for, not by its VR, and because a sequence of undefined
/// length is recognised by that length (see the caller).
fn guess_implicit_vr(tag: Tag) -> Vr {
    match tag {
        // Pixel-shape tags.
        0x0028_0002 => Vr::US, // SamplesPerPixel
        0x0028_0004 => Vr::CS, // PhotometricInterpretation
        0x0028_0006 => Vr::US, // PlanarConfiguration
        0x0028_0008 => Vr::IS, // NumberOfFrames
        0x0028_0010 => Vr::US, // Rows
        0x0028_0011 => Vr::US, // Columns
        0x0028_0100 => Vr::US, // BitsAllocated
        0x0028_0101 => Vr::US, // BitsStored
        0x0028_0102 => Vr::US, // HighBit
        0x0028_0103 => Vr::US, // PixelRepresentation
        // WSI tile / pixel-matrix tags.
        0x0048_0006 => Vr::UL, // TotalPixelMatrixColumns
        0x0048_0007 => Vr::UL, // TotalPixelMatrixRows
        0x0048_0008 => Vr::SQ, // TotalPixelMatrixOriginSequence
        // Sequences the reader looks inside, for the pixel size and the
        // channels. Their values are read by tag whatever the VR, so the
        // elements inside them need no entry.
        0x0028_9110 => Vr::SQ, // PixelMeasuresSequence
        0x0048_0105 => Vr::SQ, // OpticalPathSequence
        0x0048_0207 => Vr::SQ, // OpticalPathIdentificationSequence
        0x0048_0102 => Vr::DS, // ImageOrientationSlide
        // Annotations, and the images they refer to.
        0x0008_1140 => Vr::SQ, // ReferencedImageSequence
        0x006A_0002 => Vr::SQ, // AnnotationGroupSequence
        0x006A_0009 => Vr::SQ, // AnnotationPropertyCategoryCodeSequence
        0x006A_000A => Vr::SQ, // AnnotationPropertyTypeCodeSequence
        0x0066_0121 => Vr::SQ, // MeasurementsSequence
        0x0066_0132 => Vr::SQ, // MeasurementValuesSequence
        0x0040_A043 => Vr::SQ, // ConceptNameCodeSequence
        0x0040_08EA => Vr::SQ, // MeasurementUnitsCodeSequence
        // Per-frame plane position (TILED_SPARSE).
        0x0048_021A => Vr::SQ, // PlanePositionSlideSequence
        0x0048_021E => Vr::SL, // ColumnPositionInTotalImagePixelMatrix
        0x0048_021F => Vr::SL, // RowPositionInTotalImagePixelMatrix
        // Identity / SOP class.
        0x0008_0008 => Vr::CS, // ImageType
        0x0008_0016 => Vr::UI, // SOPClassUID
        0x0008_0018 => Vr::UI, // SOPInstanceUID
        0x0008_0050 => Vr::SH, // AccessionNumber
        0x0008_0060 => Vr::CS, // Modality
        0x0008_103E => Vr::LO, // SeriesDescription
        // Frame organization.
        0x0020_9311 => Vr::CS, // DimensionOrganizationType
        0x0020_9221 => Vr::SQ, // DimensionOrganizationSequence
        0x0020_9222 => Vr::SQ, // DimensionIndexSequence
        0x5200_9229 => Vr::SQ, // SharedFunctionalGroupsSequence
        0x5200_9230 => Vr::SQ, // PerFrameFunctionalGroupsSequence
        // PixelData (encapsulated under encapsulated transfer
        // syntaxes; native otherwise).
        0x7FE0_0010 => Vr::OB,
        // Item markers (handled separately, but giving them a VR
        // keeps the long-form-length path consistent).
        TAG_ITEM | TAG_ITEM_DELIMITATION | TAG_SEQ_DELIMITATION => Vr::UN,
        _ => Vr::UN,
    }
}

fn read_value(
    cursor: &mut Cursor<'_>,
    tag: Tag,
    vr: Vr,
    length: u32,
    enc: Encoding,
) -> Result<Option<Element>> {
    // SQ -- recurse into nested datasets, or step over one the parse does
    // not keep.
    if vr == Vr::SQ {
        if cursor.keep.is_some_and(|keep| !keep.contains(&tag)) {
            nested(cursor, tag, |cursor| skip_sq(cursor, enc, length))?;
            return Ok(None);
        }
        let items = nested(cursor, tag, |cursor| parse_sq_items(cursor, enc, length))?;
        return Ok(Some(Element {
            tag,
            vr,
            data: ElementData::Sequence(items),
        }));
    }

    // PixelData under an encapsulated transfer syntax: walk the
    // (FFFE,E000) item stream and capture per-frame byte ranges.
    if tag == TAG_PIXEL_DATA && length == UNDEFINED_LENGTH && enc.encapsulated {
        let (basic_offset_table, fragments_base) = parse_offset_table(cursor)?;
        let fragments = if cursor.head_only {
            cursor.stopped = true;
            None
        } else {
            Some(walk_fragments(cursor)?)
        };
        return Ok(Some(Element {
            tag,
            vr,
            data: ElementData::Encapsulated {
                fragments,
                basic_offset_table,
                fragments_base,
            },
        }));
    }

    // Generic length-prefixed value. Undefined-length non-SQ /
    // non-encapsulated elements aren't legal for our scope; reject
    // loudly so the caller knows the file is in an unsupported
    // shape (some legacy private elements use this; not seen in WSI).
    if length == UNDEFINED_LENGTH {
        return Err(Error::UnsupportedFormat(format!(
            "DICOM element ({:04X},{:04X}) VR={vr:?} has undefined length \
             outside of SQ / encapsulated PixelData",
            (tag >> 16) as u16,
            tag as u16
        )));
    }

    // Native PixelData under a non-encapsulated transfer syntax:
    // record the byte range into the source rather than copying.
    // This keeps the parser O(1) on a multi-MB native PixelData
    // blob; per-frame slicing happens later in slide.rs.
    if tag == TAG_PIXEL_DATA && !enc.encapsulated {
        let abs_offset = cursor.absolute_offset + cursor.pos();
        let len = length as usize;
        if cursor.head_only {
            cursor.stopped = true;
        } else {
            cursor.read_n(len)?;
        }
        return Ok(Some(Element {
            tag,
            vr,
            data: ElementData::Native(FrameRange { offset: abs_offset, length: len }),
        }));
    }

    if cursor.in_place && crate::annotations::BULK.contains(&tag) {
        let range = FrameRange { offset: cursor.absolute_offset + cursor.pos(), length: length as usize };
        cursor.read_n(range.length)?;
        return Ok(Some(Element { tag, vr, data: ElementData::Native(range) }));
    }

    let bytes = cursor.read_n(length as usize)?.to_vec();
    Ok(Some(Element {
        tag,
        vr,
        data: ElementData::Bytes(bytes),
    }))
}

/// Read the value of sequence `tag` with `read`, one sequence deeper than the
/// cursor was, or refuse it past [`MAX_NESTING`].
fn nested<T>(cursor: &mut Cursor<'_>, tag: Tag, read: impl FnOnce(&mut Cursor<'_>) -> Result<T>) -> Result<T> {
    if cursor.depth == MAX_NESTING {
        return Err(Error::InvalidFormat(format!(
            "DICOM sequence ({:04X},{:04X}) lies inside {MAX_NESTING} others, more than a slide nests",
            (tag >> 16) as u16,
            tag as u16
        )));
    }
    cursor.depth += 1;
    let value = read(cursor);
    cursor.depth -= 1;
    value
}

fn parse_sq_items(
    cursor: &mut Cursor<'_>,
    enc: Encoding,
    length: u32,
) -> Result<Vec<Dataset>> {
    let mut items = Vec::new();
    if length == UNDEFINED_LENGTH {
        // Walk items until we hit the (FFFE,E0DD) sequence
        // delimiter.
        loop {
            let group = cursor.u16_le()?;
            let element = cursor.u16_le()?;
            let item_length = cursor.u32_le()?;
            let tag = ((group as u32) << 16) | element as u32;
            match tag {
                TAG_SEQ_DELIMITATION => break,
                TAG_ITEM => {
                    let item = parse_item(cursor, enc, item_length)?;
                    items.push(item);
                }
                _ => {
                    return Err(Error::InvalidFormat(format!(
                        "expected Item / SequenceDelimitation, got \
                         ({:04X},{:04X})",
                        group, element
                    )));
                }
            }
        }
    } else {
        let end = cursor.pos() + length as usize;
        while cursor.pos() < end {
            let group = cursor.u16_le()?;
            let element = cursor.u16_le()?;
            let item_length = cursor.u32_le()?;
            let tag = ((group as u32) << 16) | element as u32;
            if tag != TAG_ITEM {
                return Err(Error::InvalidFormat(format!(
                    "SQ item expected (FFFE,E000), got ({:04X},{:04X})",
                    group, element
                )));
            }
            let item = parse_item(cursor, enc, item_length)?;
            items.push(item);
        }
    }
    Ok(items)
}

/// Step over a sequence's value, of `length` bytes or up to its delimiter,
/// building nothing.
fn skip_sq(cursor: &mut Cursor<'_>, enc: Encoding, length: u32) -> Result<()> {
    if length != UNDEFINED_LENGTH {
        cursor.read_n(length as usize)?;
        return Ok(());
    }
    loop {
        let tag = cursor.tag()?;
        let item_length = cursor.u32_le()?;
        match tag {
            TAG_SEQ_DELIMITATION => return Ok(()),
            TAG_ITEM if item_length != UNDEFINED_LENGTH => {
                cursor.read_n(item_length as usize)?;
            }
            TAG_ITEM => skip_item(cursor, enc)?,
            _ => {
                return Err(Error::InvalidFormat(format!(
                    "expected Item / SequenceDelimitation, got ({:04X},{:04X})",
                    (tag >> 16) as u16,
                    tag as u16
                )));
            }
        }
    }
}

/// Step over the elements of an undefined-length item, and its delimiter.
/// An undefined-length element in it is a sequence, the only other kind
/// there is outside `PixelData`.
fn skip_item(cursor: &mut Cursor<'_>, enc: Encoding) -> Result<()> {
    loop {
        let tag = cursor.tag()?;
        if tag == TAG_ITEM_DELIMITATION {
            cursor.u32_le()?;
            return Ok(());
        }
        let (vr, length) = element_header(cursor, enc, tag)?;
        if vr == Vr::SQ || length == UNDEFINED_LENGTH {
            nested(cursor, tag, |cursor| skip_sq(cursor, enc, length))?;
        } else {
            cursor.read_n(length as usize)?;
        }
    }
}

fn parse_item(
    cursor: &mut Cursor<'_>,
    enc: Encoding,
    item_length: u32,
) -> Result<Dataset> {
    if item_length == UNDEFINED_LENGTH {
        // Walk until (FFFE,E00D) item delimitation.
        parse_dataset(cursor, enc, None)
    } else {
        let item_end = cursor.pos() + item_length as usize;
        parse_dataset(cursor, enc, Some(item_end))
    }
}

/// Read the first item of an encapsulated `PixelData` (PS3.5 A.4), the basic
/// offset table (BOT), and the absolute offset the table counts from.
///
/// The BOT is a run of `u32` offsets, one per frame, counted from the first
/// byte of the first fragment item's tag. Real-world encoders routinely emit it
/// empty or zero-filled, so it is a hint for `frames` to check, not a
/// structure to trust.
fn parse_offset_table(cursor: &mut Cursor<'_>) -> Result<(Vec<u32>, usize)> {
    let group = cursor.u16_le()?;
    let element = cursor.u16_le()?;
    let length = cursor.u32_le()?;
    let tag = ((group as u32) << 16) | element as u32;
    if tag == TAG_SEQ_DELIMITATION {
        // No items at all. The walk starts again at the delimiter and ends
        // there.
        cursor.pos -= 8;
        return Ok((Vec::new(), cursor.absolute_offset + cursor.pos()));
    }
    if tag != TAG_ITEM {
        return Err(Error::InvalidFormat(format!(
            "encapsulated PixelData expected the offset table item, got ({group:04X},{element:04X})"
        )));
    }
    let value = cursor.read_n(length as usize)?;
    let table = value.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    // The cursor now stands on the first fragment's item tag.
    Ok((table, cursor.absolute_offset + cursor.pos()))
}

/// Walk the fragment items that follow the offset table, up to the sequence
/// delimiter, into their byte ranges.
///
/// Neither the fragments nor the offset table alone determine the frame
/// boundaries; grouping happens in `frames`, which has `NumberOfFrames`.
fn walk_fragments(cursor: &mut Cursor<'_>) -> Result<Vec<FrameRange>> {
    let mut fragments = Vec::new();
    loop {
        let group = cursor.u16_le()?;
        let element = cursor.u16_le()?;
        let length = cursor.u32_le()?;
        let tag = ((group as u32) << 16) | element as u32;
        match tag {
            TAG_SEQ_DELIMITATION => break,
            TAG_ITEM => {
                let offset = cursor.absolute_offset + cursor.pos();
                let len = length as usize;
                cursor.read_n(len)?;
                fragments.push(FrameRange { offset, length: len });
            }
            _ => {
                return Err(Error::InvalidFormat(format!(
                    "encapsulated PixelData expected Item / Delim, \
                     got ({:04X},{:04X})",
                    group, element
                )));
            }
        }
    }
    Ok(fragments)
}

/// The items that fill `bytes` exactly, which start at absolute offset `base`
/// in the file. They are the fragments of one frame, between two offset-table
/// entries.
pub(crate) fn items_filling(bytes: &[u8], base: usize) -> Result<Vec<FrameRange>> {
    let mut cursor = Cursor::new(bytes);
    cursor.absolute_offset = base;
    let mut fragments = Vec::new();
    while cursor.pos() < cursor.len() {
        let group = cursor.u16_le()?;
        let element = cursor.u16_le()?;
        let length = cursor.u32_le()?;
        if ((group as u32) << 16) | element as u32 != TAG_ITEM {
            return Err(Error::InvalidFormat(format!(
                "DICOM: a frame's fragments hold ({group:04X},{element:04X}) where an item belongs"
            )));
        }
        let offset = cursor.absolute_offset + cursor.pos();
        cursor.read_n(length as usize)?;
        fragments.push(FrameRange { offset, length: length as usize });
    }
    Ok(fragments)
}

/// [`walk_fragments`] over `bytes`, the stream from its first fragment item's
/// tag, which sits at absolute offset `base` in the file.
pub(crate) fn fragments_at(bytes: &[u8], base: usize) -> Result<Vec<FrameRange>> {
    let mut cursor = Cursor::new(bytes);
    cursor.absolute_offset = base;
    walk_fragments(&mut cursor)
}

/// [`walk_fragments`] over a file of `len` bytes from absolute offset `base`,
/// reading only each item's 8-byte header with `read_at`.
///
/// The stream is nearly all frame data, so a copy of it, which is what reading
/// it whole costs a file read through positioned reads, would cost as much as
/// reading every frame. One item header per fragment is all the walk needs.
pub(crate) fn fragments_in(
    len: u64,
    base: u64,
    mut read_at: impl FnMut(u64, &mut [u8]) -> Result<()>,
) -> Result<Vec<FrameRange>> {
    let mut fragments = Vec::new();
    walk_headers(len, base, u64::MAX, &mut fragments, &mut read_at)?;
    Ok(fragments)
}

/// Walk item headers from `pos` until one starts at `until` or past it, or
/// the sequence delimiter, and add their values' ranges to `fragments`.
/// Returns where the walk stands, or `None` past the delimiter.
fn walk_headers(
    len: u64,
    mut pos: u64,
    until: u64,
    fragments: &mut Vec<FrameRange>,
    read_at: &mut impl FnMut(u64, &mut [u8]) -> Result<()>,
) -> Result<Option<u64>> {
    let truncated = |at: u64, n: u64| {
        Error::InvalidFormat(format!("DICOM truncated: tried to read {n} bytes at {at} of {len} bytes total"))
    };
    while pos < until {
        if pos.checked_add(8).is_none_or(|end| end > len) {
            return Err(truncated(pos, 8));
        }
        let mut head = [0u8; 8];
        read_at(pos, &mut head)?;
        let (tag, length) = item_head(head);
        match tag {
            TAG_SEQ_DELIMITATION => return Ok(None),
            TAG_ITEM => {
                let offset = pos + 8;
                if offset + length > len {
                    return Err(truncated(offset, length));
                }
                fragments.push(FrameRange { offset: offset as usize, length: length as usize });
                pos = offset + length;
            }
            _ => {
                return Err(Error::InvalidFormat(format!(
                    "encapsulated PixelData expected Item / Delim, \
                     got ({:04X},{:04X})",
                    tag >> 16,
                    tag & 0xFFFF
                )));
            }
        }
    }
    Ok(Some(pos))
}

/// The tag and the value length an item's 8-byte header holds.
fn item_head(head: [u8; 8]) -> (Tag, u64) {
    let [g0, g1, e0, e1, l0, l1, l2, l3] = head;
    let tag = u32::from(u16::from_le_bytes([g0, g1])) << 16 | u32::from(u16::from_le_bytes([e0, e1]));
    (tag, u64::from(u32::from_le_bytes([l0, l1, l2, l3])))
}

/// The fewest items a part of [`fragments_in_parts`] is made for. Finding a
/// part's first item reads about half an item's value, which takes as long as
/// ten or so headers, and a sleeping thread takes some fifty to wake.
const ITEMS_PER_PART: usize = 64;

/// How far into a part its first item is looked for, in items of the stream's
/// average length, and in bytes at least. A stream that holds fewer items than
/// its file claims would otherwise be read whole for nothing.
const SEARCH_ITEMS: u64 = 16;
const SEARCH_BYTES: u64 = 64 << 10;

/// [`fragments_in`] on up to `budget` threads, for a stream of about `items`
/// items. `reader` makes a `read_at` for one thread, and `search` reads the
/// longer runs of bytes that a part's first item is looked for in.
///
/// Each header only says where the next one is, so the stream is cut into
/// parts of equal length, and each part's thread looks for the first item that
/// starts in it and walks from there to the next part. Bytes inside a value
/// may look like an item. So a part counts only when the walk of the part
/// before it, which began at the first item of the stream, ended where the
/// part begins. From the first place where that fails, the stream is walked on
/// this thread, and the fragments and the errors are those of the one walk.
pub(crate) fn fragments_in_parts<R: FnMut(u64, &mut [u8]) -> Result<()>>(
    len: u64,
    base: u64,
    items: usize,
    budget: usize,
    reader: impl Fn() -> R + Sync,
    search: impl Fn(u64, &mut [u8]) -> Result<()> + Sync,
) -> Result<Vec<FrameRange>> {
    let parts = budget.min(items / ITEMS_PER_PART);
    if parts < 2 || base >= len {
        return fragments_in(len, base, reader());
    }
    let bound = |i: usize| if i == parts { len } else { base + (len - base) / parts as u64 * i as u64 };
    let far = ((len - base) / items as u64 * SEARCH_ITEMS).max(SEARCH_BYTES);
    let walks = petunia_kernels::pool::map_units(parts, budget, |i| {
        let (from, until) = (bound(i), bound(i + 1));
        let start = if i == 0 { base } else { first_item(len, from, until.min(from + far), &search)? };
        let mut fragments = Vec::new();
        let end = walk_headers(len, start, until, &mut fragments, &mut reader()).ok()?;
        Some((start, end, fragments))
    });
    let mut fragments = Vec::with_capacity(walks.iter().flatten().map(|w| w.2.len()).sum());
    let mut pos = base;
    for (start, end, part) in walks.into_iter().flatten() {
        // A value longer than a part may hold what looked like items of it.
        if start < pos {
            continue;
        }
        if start > pos {
            break;
        }
        fragments.extend_from_slice(&part);
        match end {
            Some(at) => pos = at,
            None => return Ok(fragments),
        }
    }
    walk_headers(len, pos, u64::MAX, &mut fragments, &mut reader())?;
    Ok(fragments)
}

/// Where the first item that starts in `from..until` seems to be. Its header
/// has to hold a length that ends at another item or at the delimiter.
fn first_item(
    len: u64,
    from: u64,
    until: u64,
    read_at: &impl Fn(u64, &mut [u8]) -> Result<()>,
) -> Option<u64> {
    const MARK: [u8; 4] = [0xFE, 0xFF, 0x00, 0xE0];
    let mut buf = [0u8; 16 << 10];
    let mut at = from;
    while at < until {
        let n = (len - at).min(buf.len() as u64) as usize;
        if n < 8 {
            return None;
        }
        let bytes = &mut buf[..n];
        read_at(at, bytes).ok()?;
        // The last seven bytes are too few for a header and are read again.
        let mut i = 0;
        while i + 8 <= n {
            // Values rarely hold the mark's first byte, so a run without one
            // is stepped over whole.
            if let Some(run) = bytes[i..].first_chunk::<32>()
                && !run.iter().fold(false, |any, &b| any | (b == MARK[0]))
            {
                i += 32;
                continue;
            }
            let stop = (i + 32).min(n - 7);
            while i < stop {
                if bytes[i..i + 4] == MARK && at + (i as u64) < until {
                    let head: [u8; 8] = bytes[i..i + 8].try_into().expect("eight bytes");
                    let next = at + i as u64 + 8 + item_head(head).1;
                    let mut after = [0u8; 8];
                    if next + 8 <= len
                        && read_at(next, &mut after).is_ok()
                        && matches!(item_head(after).0, TAG_ITEM | TAG_SEQ_DELIMITATION)
                    {
                        return Some(at + i as u64);
                    }
                }
                i += 1;
            }
        }
        if at + n as u64 == len {
            return None;
        }
        at += (n - 7) as u64;
    }
    None
}

// ---------- Cursor + value decoders -------------------------------

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
    /// Stop at `PixelData` rather than walk it ([`parse_source`]).
    head_only: bool,
    /// Set once a head-only parse has reached `PixelData`.
    stopped: bool,
    /// Byte offset of `bytes[0]` inside the file.
    ///
    /// Used so encapsulated PixelData FrameRanges resolve to the original
    /// buffer rather than this slice.
    absolute_offset: usize,
    /// The sequences to build, or `None` for all of them; any other is
    /// stepped over ([`parse_source_keeping`]).
    keep: Option<&'static [Tag]>,
    /// Leave the values of the elements in [`crate::annotations::BULK`] where
    /// they are, as the range they take ([`parse_in_place`]).
    in_place: bool,
    /// The file offset a read that ran past the bytes needed to reach.
    need: usize,
    /// How many sequences the cursor is inside of ([`nested`]).
    depth: u32,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            pos: 0,
            head_only: false,
            stopped: false,
            absolute_offset: 0,
            keep: None,
            in_place: false,
            need: 0,
            depth: 0,
        }
    }

    fn pos(&self) -> usize {
        self.pos
    }
    fn len(&self) -> usize {
        self.bytes.len()
    }

    fn read_n(&mut self, n: usize) -> Result<&'a [u8]> {
        let start = self.pos;
        let end = start
            .checked_add(n)
            .ok_or_else(|| Error::InvalidFormat("DICOM cursor overflow".into()))?;
        if end > self.bytes.len() {
            self.need = self.absolute_offset.saturating_add(end);
            return Err(truncated(n, start, self.bytes.len()));
        }
        let slice = &self.bytes[start..end];
        self.pos = end;
        Ok(slice)
    }

    fn u16_le(&mut self) -> Result<u16> {
        let b = self.read_n(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32_le(&mut self) -> Result<u32> {
        let b = self.read_n(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// A `(group, element)` tag.
    fn tag(&mut self) -> Result<Tag> {
        let group = self.u16_le()?;
        let element = self.u16_le()?;
        Ok(((group as u32) << 16) | element as u32)
    }

    fn peek_tag(&mut self) -> Result<Tag> {
        if self.pos + 4 > self.bytes.len() {
            self.need = self.absolute_offset.saturating_add(self.pos + 4);
            return Err(truncated(4, self.pos, self.bytes.len()));
        }
        let group = u16::from_le_bytes([self.bytes[self.pos], self.bytes[self.pos + 1]]);
        let element = u16::from_le_bytes([self.bytes[self.pos + 2], self.bytes[self.pos + 3]]);
        Ok(((group as u32) << 16) | element as u32)
    }

    fn expect_preamble(&mut self) -> Result<()> {
        // 128-byte preamble + "DICM" magic.
        if self.bytes.len() < 132 {
            return Err(Error::InvalidFormat(format!(
                "DICOM file too small ({} bytes); needs at least 132 \
                 for preamble + magic",
                self.bytes.len()
            )));
        }
        self.pos = 128;
        let magic = self.read_n(4)?;
        if magic != b"DICM" {
            return Err(Error::InvalidFormat(format!(
                "DICOM magic missing: expected 'DICM' at byte 128, got {:?}",
                magic
            )));
        }
        Ok(())
    }
}

/// The error of a read of `n` bytes at `at` that runs past the `len` there
/// are, built out of line so the reads that never fail stay small.
#[cold]
#[inline(never)]
fn truncated(n: usize, at: usize, len: usize) -> Error {
    Error::InvalidFormat(format!("DICOM truncated: tried to read {n} bytes at {at} of {len} bytes total"))
}

/// Decode an ASCII-string DICOM value (LO / SH / UI / CS / etc).
///
/// DICOM pads multi-byte string values with NUL or trailing space; strip both
/// so callers don't have to.
pub fn decode_string(b: &[u8]) -> String {
    let trimmed = b
        .iter()
        .rposition(|&c| c != 0 && c != b' ')
        .map(|p| &b[..=p])
        .unwrap_or(&[]);
    String::from_utf8_lossy(trimmed).into_owned()
}

impl Element {
    /// Convenience accessor for ASCII-string VRs.
    ///
    /// `None` if the element isn't a Bytes-shaped scalar.
    pub fn as_string(&self) -> Option<String> {
        match &self.data {
            ElementData::Bytes(b) => Some(decode_string(b)),
            _ => None,
        }
    }

    /// Borrow the raw value bytes of a scalar element, meaning OB, UN or
    /// another byte-array VR, with no string trimming or numeric decoding. The
    /// ICC Profile (0028,2000) `.icc` blob is read this way.
    ///
    /// `None` if the element isn't a `Bytes`-shaped scalar (SQ or encapsulated
    /// / native PixelData).
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match &self.data {
            ElementData::Bytes(b) => Some(b),
            _ => None,
        }
    }

    /// First u16 value (US, plus a few SS / OW / OB shapes).
    pub fn as_u16(&self) -> Option<u16> {
        match &self.data {
            ElementData::Bytes(b) if b.len() >= 2 => {
                Some(u16::from_le_bytes([b[0], b[1]]))
            }
            _ => None,
        }
    }

    /// First u32 value (UL).
    pub fn as_u32(&self) -> Option<u32> {
        match &self.data {
            ElementData::Bytes(b) if b.len() >= 4 => {
                Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
            _ => None,
        }
    }

    /// First i32 value (SL).
    pub fn as_i32(&self) -> Option<i32> {
        match &self.data {
            ElementData::Bytes(b) if b.len() >= 4 => {
                Some(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
            _ => None,
        }
    }

    /// First IS-VR integer (decimal text).
    pub fn as_int(&self) -> Option<i64> {
        let s = self.as_string()?;
        s.split('\\').next()?.trim().parse::<i64>().ok()
    }

    /// `\\`-separated string-form values (CS, IS, DS, UI multi-valued
    /// elements).
    ///
    /// Preserves order, drops empty trailing values (DICOM padding).
    pub fn as_string_list(&self) -> Option<Vec<String>> {
        let s = self.as_string()?;
        Some(s.split('\\').map(|t| t.trim().to_string()).collect())
    }

    /// Borrow the nested datasets of a SQ element.
    pub fn as_sequence(&self) -> Option<&[Dataset]> {
        match &self.data {
            ElementData::Sequence(items) => Some(items),
            _ => None,
        }
    }
}

// ---------- Tests -------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn htj2k_frames_are_encapsulated() {
        for uid in ["1.2.840.10008.1.2.4.201", "1.2.840.10008.1.2.4.202", "1.2.840.10008.1.2.4.203"] {
            let encoding = encoding_for(uid).expect(uid);
            assert!(encoding.explicit_vr && encoding.encapsulated, "{uid}");
        }
        // The file names a server that holds the frames, and has none itself.
        assert!(matches!(encoding_for("1.2.840.10008.1.2.4.204"), Err(Error::UnsupportedFormat(_))));
    }

    /// Build a minimal DICOM file with file-meta + a tiny dataset
    /// in Explicit VR LE so the parser has something to chew on
    /// without depending on the multi-hundred-MB WSI fixtures.
    fn synthetic_min() -> Vec<u8> {
        let mut buf = vec![0u8; 128];
        buf.extend_from_slice(b"DICM");

        // File meta. Build the body first to know its length, then
        // prefix (0002,0000) UL 4 <length>.
        let mut meta_body = Vec::new();
        // (0002,0001) FileMetaInformationVersion OB length 2
        meta_body.extend_from_slice(&[0x02, 0x00, 0x01, 0x00, b'O', b'B', 0, 0]);
        meta_body.extend_from_slice(&2u32.to_le_bytes());
        meta_body.extend_from_slice(&[0x00, 0x01]);
        // (0002,0010) TransferSyntaxUID UI = "1.2.840.10008.1.2.1" + nul
        let ts = b"1.2.840.10008.1.2.1\0";
        meta_body.extend_from_slice(&[0x02, 0x00, 0x10, 0x00, b'U', b'I']);
        meta_body.extend_from_slice(&(ts.len() as u16).to_le_bytes());
        meta_body.extend_from_slice(ts);

        // (0002,0000) UL 4 <meta length>
        buf.extend_from_slice(&[0x02, 0x00, 0x00, 0x00, b'U', b'L']);
        buf.extend_from_slice(&4u16.to_le_bytes());
        buf.extend_from_slice(&(meta_body.len() as u32).to_le_bytes());
        buf.extend_from_slice(&meta_body);

        // Dataset (Explicit VR LE):
        // (0028,0010) Rows US 2 -> 167
        buf.extend_from_slice(&[0x28, 0x00, 0x10, 0x00, b'U', b'S']);
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&167u16.to_le_bytes());
        // (0028,0011) Columns US 2 -> 439
        buf.extend_from_slice(&[0x28, 0x00, 0x11, 0x00, b'U', b'S']);
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&439u16.to_le_bytes());
        // (0048,0006) TotalPixelMatrixColumns UL 4 -> 1024.
        // UL is short-form: 2-byte length, NO reserved bytes.
        buf.extend_from_slice(&[0x48, 0x00, 0x06, 0x00, b'U', b'L']);
        buf.extend_from_slice(&4u16.to_le_bytes());
        buf.extend_from_slice(&1024u32.to_le_bytes());
        buf
    }

    /// The file meta of [`synthetic_min`] under Implicit VR Little Endian,
    /// followed by `dataset`, whose elements are `tag, u32 length, value`.
    fn implicit(dataset: &[u8]) -> Vec<u8> {
        let mut buf = vec![0u8; 128];
        buf.extend_from_slice(b"DICM");
        let ts = b"1.2.840.10008.1.2\0";
        let mut meta = vec![0x02, 0x00, 0x10, 0x00, b'U', b'I'];
        meta.extend_from_slice(&(ts.len() as u16).to_le_bytes());
        meta.extend_from_slice(ts);
        buf.extend_from_slice(&[0x02, 0x00, 0x00, 0x00, b'U', b'L']);
        buf.extend_from_slice(&4u16.to_le_bytes());
        buf.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        buf.extend_from_slice(&meta);
        buf.extend_from_slice(dataset);
        buf
    }

    /// One implicit-VR element.
    fn el(group: u16, element: u16, length: u32, value: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&group.to_le_bytes());
        v.extend_from_slice(&element.to_le_bytes());
        v.extend_from_slice(&length.to_le_bytes());
        v.extend_from_slice(value);
        v
    }

    /// Under Implicit VR the pixel-size and optical-path sequences are walked
    /// as sequences, by their tags when their length is written and by the
    /// undefined length when it is not, which also carries a sequence the
    /// reader has no entry for.
    #[test]
    fn implicit_vr_sequences_are_walked() {
        let spacing = el(0x0028, 0x0030, 8, b"0.25\\0.5");
        // PixelMeasuresSequence with its length written, one item.
        let item = el(0xFFFE, 0xE000, spacing.len() as u32, &spacing);
        let measures = el(0x0028, 0x9110, item.len() as u32, &item);
        // OpticalPathSequence of undefined length, one item of undefined length.
        let id = el(0x0048, 0x0106, 2, b"1 ");
        let mut open_item = el(0xFFFE, 0xE000, UNDEFINED_LENGTH, &id);
        open_item.extend(el(0xFFFE, 0xE00D, 0, &[]));
        let mut paths = el(0x0048, 0x0105, UNDEFINED_LENGTH, &open_item);
        paths.extend(el(0xFFFE, 0xE0DD, 0, &[]));
        // A private sequence the table has no entry for, of undefined length.
        let mut private = el(0x0009, 0x1010, UNDEFINED_LENGTH, &open_item);
        private.extend(el(0xFFFE, 0xE0DD, 0, &[]));
        let rows = el(0x0028, 0x0010, 2, &167u16.to_le_bytes());

        let bytes = implicit(&[private, rows, measures, paths].concat());
        let f = parse(&bytes).expect("an implicit-VR file with sequences");
        assert_eq!(f.dataset.get(&0x0028_0010).and_then(|e| e.as_u16()), Some(167));
        let measures = f.dataset.get(&0x0028_9110).and_then(|e| e.as_sequence()).expect("PixelMeasuresSequence");
        assert_eq!(
            measures[0].get(&0x0028_0030).and_then(|e| e.as_string_list()),
            Some(vec!["0.25".to_string(), "0.5".to_string()])
        );
        let paths = f.dataset.get(&0x0048_0105).and_then(|e| e.as_sequence()).expect("OpticalPathSequence");
        assert_eq!(paths[0].get(&0x0048_0106).and_then(|e| e.as_string()).as_deref(), Some("1"));
        assert!(f.dataset.get(&0x0009_1010).and_then(|e| e.as_sequence()).is_some(), "an unlisted sequence");
    }

    #[test]
    fn parses_minimal_explicit_vr_le() {
        let bytes = synthetic_min();
        let f = parse(&bytes).expect("parse");
        assert_eq!(f.transfer_syntax, "1.2.840.10008.1.2.1");
        assert_eq!(f.dataset.get(&0x0028_0010).and_then(|e| e.as_u16()), Some(167));
        assert_eq!(f.dataset.get(&0x0028_0011).and_then(|e| e.as_u16()), Some(439));
        assert_eq!(
            f.dataset.get(&0x0048_0006).and_then(|e| e.as_u32()),
            Some(1024)
        );
        assert_eq!(f.fragment_count(), 0);
    }

    #[test]
    fn rejects_missing_magic() {
        let mut bad = vec![0u8; 132];
        bad[128..132].copy_from_slice(b"NOPE");
        assert!(parse(&bad).is_err());
    }

    /// Counts the bytes read of it.
    struct Counted(Vec<u8>, std::sync::atomic::AtomicUsize);

    impl Source for Counted {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }
        fn range(&self, offset: u64, len: usize) -> petunia_core::Result<std::borrow::Cow<'_, [u8]>> {
            self.1.fetch_add(len, std::sync::atomic::Ordering::Relaxed);
            let at = offset as usize;
            Ok(self.0[at..at + len].into())
        }
    }

    /// A file that is refused is not read to its end first.
    #[test]
    fn a_file_that_is_not_read_further_is_refused_from_its_head() {
        const LONG: usize = 4 << 20;
        let mut video = synthetic_min();
        // The last digits of the transfer syntax, `...1.2.1\0`.
        let syntax = video.windows(20).position(|w| w == b"1.2.840.10008.1.2.1\0").unwrap();
        video[syntax + 18] = b'9';
        let mut unknown_vr = synthetic_min();
        let rows = unknown_vr.windows(6).position(|w| w == [0x28, 0, 0x10, 0, b'U', b'S']).unwrap();
        unknown_vr[rows + 4] = b'?';
        for (name, mut bytes) in [("no magic", vec![0; 132]), ("another syntax", video), ("an unknown VR", unknown_vr)] {
            bytes.resize(LONG, 0);
            let source = Counted(bytes, 0.into());
            assert!(parse_source(&source).is_err(), "{name}");
            let read = source.1.load(std::sync::atomic::Ordering::Relaxed);
            assert!(read <= HEAD_PREFIX, "{name}: {read} bytes read");
        }
        // One whose head is longer than the first read is read on.
        let mut long = synthetic_min();
        long.extend([0x28, 0, 0, 0x20, b'O', b'B', 0, 0]);
        long.extend((LONG as u32).to_le_bytes());
        long.resize(long.len() + LONG, 7);
        let profile = parse_source(&Counted(long, 0.into())).unwrap().dataset.remove(&0x0028_2000).unwrap();
        assert_eq!(profile.as_bytes().map(<[u8]>::len), Some(LONG));
    }

    /// `depth` sequences `tag`, each in an item of the one before, all closed.
    fn nest(tag: Tag, depth: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for _ in 0..depth {
            out.extend(el((tag >> 16) as u16, tag as u16, UNDEFINED_LENGTH, &[]));
            out.extend(el(0xFFFE, 0xE000, UNDEFINED_LENGTH, &[]));
        }
        for _ in 0..depth {
            out.extend(el(0xFFFE, 0xE00D, 0, &[]));
            out.extend(el(0xFFFE, 0xE0DD, 0, &[]));
        }
        out
    }

    /// A file may nest its sequences as deep as it likes, and each one is a
    /// call deeper, so past a depth no slide has it is refused, whether the
    /// sequences are built, stepped over or left in place.
    #[test]
    fn sequences_nested_past_any_slide_are_refused() {
        const BUILT: Tag = 0x0048_0105;
        let read = |depth: usize, kept: &'static [Tag]| {
            let bytes = implicit(&nest(BUILT, depth));
            let source = petunia_core::source::MemSource::new(bytes.clone());
            [
                parse(&bytes).map(|f| f.dataset.len()),
                parse_in_place(&bytes).map(|f| f.dataset.len()),
                parse_source_keeping(&source, kept).map(|f| f.dataset.len()),
            ]
        };
        let most = MAX_NESTING as usize;
        assert_eq!(read(most, &[BUILT]).map(|r| r.unwrap()), [1, 1, 1]);
        assert_eq!(read(most, &[]).map(|r| r.unwrap()), [1, 1, 0]);
        for depth in [most + 1, 200_000] {
            for kept in [&[BUILT][..], &[]] {
                for refused in read(depth, kept) {
                    let why = refused.unwrap_err().to_string();
                    assert!(why.contains("(0048,0105)") && why.contains("64"), "{depth}: {why}");
                }
            }
        }
    }

    #[test]
    fn rejects_truncated() {
        let bad = vec![0u8; 100];
        assert!(parse(&bad).is_err());
    }

    #[test]
    fn decode_string_strips_padding() {
        assert_eq!(decode_string(b"FOO\0\0\0"), "FOO");
        assert_eq!(decode_string(b"FOO  "), "FOO");
        assert_eq!(decode_string(b""), "");
    }

    #[test]
    fn vr_long_form_classification() {
        assert!(Vr::OB.is_long_form());
        assert!(Vr::SQ.is_long_form());
        assert!(!Vr::US.is_long_form());
        assert!(!Vr::CS.is_long_form());
    }

    /// Items of the given lengths (and odd fill bytes) after `base` bytes of
    /// padding, then a sequence delimiter when `delimited`.
    fn fragment_stream(base: usize, lengths: &[u32], delimited: bool) -> Vec<u8> {
        let mut bytes = vec![0xAB; base];
        for (i, &n) in lengths.iter().enumerate() {
            bytes.extend_from_slice(&[0xFE, 0xFF, 0x00, 0xE0]);
            bytes.extend_from_slice(&n.to_le_bytes());
            bytes.extend((0..n).map(|k| (k as u8).wrapping_add(i as u8)));
        }
        if delimited {
            bytes.extend_from_slice(&[0xFE, 0xFF, 0xDD, 0xE0, 0, 0, 0, 0]);
        }
        bytes
    }

    fn walked_from_source(bytes: &[u8], base: usize) -> Result<Vec<FrameRange>> {
        let source = petunia_core::source::MemSource::new(bytes.to_vec());
        fragments_in(source.len(), base as u64, |at, buf| source.read_at(at, buf))
    }

    #[test]
    fn walking_by_item_headers_finds_what_the_stream_walk_finds() {
        for (base, lengths) in [(0, vec![]), (100, vec![10]), (37, vec![1, 0, 4096, 7, 65_536])] {
            let bytes = fragment_stream(base, &lengths, true);
            let want = fragments_at(&bytes[base..], base).unwrap();
            let got = walked_from_source(&bytes, base).unwrap();
            assert_eq!(got.len(), lengths.len());
            assert_eq!(
                got.iter().map(|f| (f.offset, f.length)).collect::<Vec<_>>(),
                want.iter().map(|f| (f.offset, f.length)).collect::<Vec<_>>(),
                "base {base}, lengths {lengths:?}"
            );
        }
    }

    #[test]
    fn walking_by_item_headers_refuses_what_the_stream_walk_refuses() {
        // No delimiter: the walk runs off the end.
        let open_ended = fragment_stream(16, &[10, 20], false);
        // The last item claims more bytes than the stream has left.
        let mut short = fragment_stream(16, &[10, 20], false);
        short.truncate(short.len() - 5);
        // A tag that is neither an item nor the delimiter.
        let mut wrong_tag = fragment_stream(16, &[10], true);
        wrong_tag[16 + 18] = 0x11;
        for bytes in [open_ended, short, wrong_tag] {
            assert!(fragments_at(&bytes[16..], 16).is_err());
            assert!(walked_from_source(&bytes, 16).is_err());
        }
    }

    /// Streams drawn at random, whose values are full of bytes that look like
    /// items, delimiters and whole runs of both, some cut short or damaged,
    /// give the same fragments and the same errors in parts as in one walk.
    #[test]
    fn a_stream_walked_in_parts_is_the_stream_walked_once() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut draw = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let rounds = 1500;
        let (mut walked, mut refused, mut split) = (0, 0, 0);
        for round in 0..rounds {
            let mut bytes = vec![0xAA; draw(40) as usize];
            let base = bytes.len() as u64;
            let items = draw(60) as usize;
            for _ in 0..items {
                let mut value = Vec::new();
                let size = [draw(8), draw(60), draw(900), draw(40_000)][draw(4) as usize] as usize;
                while value.len() < size {
                    match draw(6) {
                        0 => value.extend(el(0xFFFE, 0xE000, draw(300) as u32, &[])),
                        1 => value.extend(el(0xFFFE, 0xE0DD, 0, &[])),
                        2 => {
                            // A run of items that hold together.
                            for _ in 0..draw(6) {
                                let n = draw(50) as usize;
                                value.extend(el(0xFFFE, 0xE000, n as u32, &vec![1; n]));
                            }
                        }
                        3 => value.extend([0xFE; 5]),
                        _ => value.extend((0..draw(200)).map(|k| k as u8)),
                    }
                }
                bytes.extend(el(0xFFFE, 0xE000, value.len() as u32, &value));
            }
            match draw(8) {
                0 => {}
                1 => bytes.extend(el(0xFFFE, 0xE00D, 0, &[])),
                _ => bytes.extend(el(0xFFFE, 0xE0DD, 0, &[])),
            }
            match draw(8) {
                0 => bytes.truncate(bytes.len() - draw(bytes.len() as u64 + 1) as usize),
                1 if !bytes.is_empty() => {
                    let at = draw(bytes.len() as u64) as usize;
                    bytes[at] ^= 1 << draw(8);
                }
                2 => bytes.extend(el(0xFFFE, 0xE000, 4, &[1; 4])),
                _ => {}
            }
            let read = |at: u64, buf: &mut [u8]| {
                buf.copy_from_slice(&bytes[at as usize..at as usize + buf.len()]);
                Ok(())
            };
            let len = bytes.len() as u64;
            let base = base.min(len);
            let want = fragments_in(len, base, read);
            // The count a file claims may be anything.
            let claimed = [10_000, usize::MAX][draw(2) as usize];
            for budget in [2, 3, 8, 31] {
                let got = fragments_in_parts(len, base, claimed, budget, || read, read);
                match (&want, &got) {
                    (Ok(want), Ok(got)) => {
                        let ranges = |f: &[FrameRange]| f.iter().map(|r| (r.offset, r.length)).collect::<Vec<_>>();
                        assert_eq!(ranges(got), ranges(want), "round {round} budget {budget}");
                        walked += 1;
                        split += usize::from(want.len() > 1);
                    }
                    (Err(want), Err(got)) => {
                        assert_eq!(got.to_string(), want.to_string(), "round {round} budget {budget}");
                        refused += 1;
                    }
                    _ => panic!("round {round} budget {budget}: {want:?} and {got:?}"),
                }
            }
        }
        assert!(walked > rounds && refused > rounds / 4 && split > rounds, "{walked} {refused} {split}");
    }
}
