// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A minimal BigTIFF container writer, enough to emit tiled, pyramidal,
//! multi-page files and nothing more.
//!
//! # BigTIFF unconditionally
//!
//! Classic TIFF stores every offset in 32 bits, so a file stops being writable
//! at 4 GiB, and it stops without warning because the offsets wrap. A
//! whole-slide level 0 plus its label and macro passes that mark routinely, and
//! silently truncating a large input is worse than always emitting a format
//! every OME-TIFF consumer reads. So there is no classic-TIFF mode and no flag
//! that would let a caller ask for one by accident.
//!
//! # Shape of the file
//!
//! ```text
//! header (16 bytes, little-endian, version 43)
//! tile data for every IFD, in write order
//! sub-IFDs (the reduced-resolution levels)
//! sub-IFD offset arrays
//! top-level IFDs, chained
//! ```
//!
//! Pixel bytes come first because their offsets have to be known before the
//! IFD that points at them can be written, and a tile is streamed the moment
//! it is encoded. Everything after the pixels is small.
//!
//! The writer is append-only apart from one backpatch pass over the
//! next-IFD links, which is why it needs a seekable file rather than a
//! `Write` sink.

use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use petunia_core::{Error, Result};

/// TIFF field types this writer emits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FieldType {
    Ascii = 2,
    Short = 3,
    Long = 4,
    Rational = 5,
    Undefined = 7,
    Long8 = 16,
    Ifd8 = 18,
}

impl FieldType {
    fn size(self) -> u64 {
        match self {
            FieldType::Ascii | FieldType::Undefined => 1,
            FieldType::Short => 2,
            FieldType::Long => 4,
            FieldType::Rational | FieldType::Long8 | FieldType::Ifd8 => 8,
        }
    }
}

/// One IFD field, already reduced to its wire bytes.
#[derive(Debug, Clone)]
pub struct Field {
    tag: u16,
    ty: FieldType,
    count: u64,
    /// Concatenated little-endian values.
    ///
    /// `count * ty.size()` bytes.
    data: Vec<u8>,
}

/// A field's on-disk placement, as reported back by [`TiffWriter::write_ifd`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntryPlacement {
    pub tag: u16,
    /// Position of this entry within the directory, which is what
    /// [`TiffWriter::patch_entry`] addresses.
    pub index: u64,
}

impl Field {
    pub fn short(tag: u16, values: &[u16]) -> Field {
        let mut data = Vec::with_capacity(values.len() * 2);
        for v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Field {
            tag,
            ty: FieldType::Short,
            count: values.len() as u64,
            data,
        }
    }

    pub fn long(tag: u16, values: &[u32]) -> Field {
        let mut data = Vec::with_capacity(values.len() * 4);
        for v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Field {
            tag,
            ty: FieldType::Long,
            count: values.len() as u64,
            data,
        }
    }

    pub fn long8(tag: u16, values: &[u64]) -> Field {
        let mut data = Vec::with_capacity(values.len() * 8);
        for v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Field {
            tag,
            ty: FieldType::Long8,
            count: values.len() as u64,
            data,
        }
    }

    /// A `SubIFDs` (330) pointer array.
    ///
    /// Type `IFD8` rather than `LONG8` so a reader that walks types knows these
    /// offsets are IFDs, not data.
    pub fn ifd8(tag: u16, values: &[u64]) -> Field {
        let mut f = Field::long8(tag, values);
        f.ty = FieldType::Ifd8;
        f
    }

    /// A `RATIONAL` (numerator, denominator) pair.
    pub fn rational(tag: u16, num: u32, den: u32) -> Field {
        let mut data = Vec::with_capacity(8);
        data.extend_from_slice(&num.to_le_bytes());
        data.extend_from_slice(&den.to_le_bytes());
        Field {
            tag,
            ty: FieldType::Rational,
            count: 1,
            data,
        }
    }

    /// A NUL-terminated ASCII string, as TIFF requires.
    pub fn ascii(tag: u16, s: &str) -> Field {
        let mut data = s.as_bytes().to_vec();
        data.push(0);
        Field {
            tag,
            ty: FieldType::Ascii,
            count: data.len() as u64,
            data,
        }
    }

    pub fn undefined(tag: u16, bytes: &[u8]) -> Field {
        Field {
            tag,
            ty: FieldType::Undefined,
            count: bytes.len() as u64,
            data: bytes.to_vec(),
        }
    }

    fn byte_len(&self) -> u64 {
        self.count * self.ty.size()
    }
}

/// A BigTIFF being written.
pub struct TiffWriter {
    out: BufWriter<File>,
    pos: u64,
}

/// Bytes in one BigTIFF IFD entry, being tag 2, type 2, count 8 and value 8.
const ENTRY_LEN: u64 = 20;
/// A BigTIFF entry holds its value inline when it fits in 8 bytes.
const INLINE_LEN: u64 = 8;

impl TiffWriter {
    /// Create `path` and write the BigTIFF header, leaving the first-IFD
    /// offset as a placeholder for [`Self::finish`].
    pub fn create(path: &Path) -> Result<Self> {
        let file = File::create(path).map_err(|e| {
            Error::Io(std::io::Error::other(format!(
                "create {}: {e}",
                path.display()
            )))
        })?;
        let mut w = TiffWriter {
            out: BufWriter::new(file),
            pos: 0,
        };
        // "II" little-endian, version 43, offset size 8, reserved 0, then the
        // first-IFD offset, patched at the end.
        w.write_all(b"II")?;
        w.write_all(&43u16.to_le_bytes())?;
        w.write_all(&8u16.to_le_bytes())?;
        w.write_all(&0u16.to_le_bytes())?;
        w.write_all(&0u64.to_le_bytes())?;
        Ok(w)
    }

    fn write_all(&mut self, bytes: &[u8]) -> Result<()> {
        self.out
            .write_all(bytes)
            .map_err(|e| Error::Io(std::io::Error::other(format!("tiff write: {e}"))))?;
        self.pos += bytes.len() as u64;
        Ok(())
    }

    /// TIFF requires every offset to be word-aligned.
    ///
    /// Pixel data has no such requirement, but keeping one rule for every
    /// block removes a class of "works until a tile happens to be odd-length"
    /// bugs.
    fn align(&mut self) -> Result<()> {
        if self.pos % 2 == 1 {
            self.write_all(&[0u8])?;
        }
        Ok(())
    }

    /// Append a block and return the offset it landed at.
    pub fn write_block(&mut self, bytes: &[u8]) -> Result<u64> {
        self.align()?;
        let at = self.pos;
        self.write_all(bytes)?;
        Ok(at)
    }

    /// Write one IFD, returning its offset and where each field landed.
    ///
    /// Out-of-line field values are emitted immediately before the directory,
    /// so an IFD is one contiguous run and a reader that fetches it plus a
    /// kilobyte gets the whole thing in one request. `next` links to the
    /// following top-level IFD; `0` terminates the chain.
    ///
    /// The placements come back because entries are sorted by tag here, so the
    /// caller cannot know an entry's index in advance. It needs one to
    /// backpatch the OME-XML, whose length is not known until every image has
    /// been written.
    pub fn write_ifd(
        &mut self,
        fields: &mut [Field],
        next: u64,
    ) -> Result<(u64, Vec<EntryPlacement>)> {
        // TIFF requires entries in ascending tag order. Callers build fields in
        // whatever order reads well; sorting here means they cannot get it
        // wrong.
        fields.sort_by_key(|f| f.tag);

        // Spill the values that do not fit inline first, recording where each
        // landed.
        let mut value_offsets: Vec<Option<u64>> = Vec::with_capacity(fields.len());
        for f in fields.iter() {
            if f.byte_len() > INLINE_LEN {
                let at = self.write_block(&f.data)?;
                value_offsets.push(Some(at));
            } else {
                value_offsets.push(None);
            }
        }

        self.align()?;
        let ifd_at = self.pos;
        self.write_all(&(fields.len() as u64).to_le_bytes())?;
        for (f, off) in fields.iter().zip(value_offsets.iter()) {
            self.write_all(&f.tag.to_le_bytes())?;
            self.write_all(&(f.ty as u16).to_le_bytes())?;
            self.write_all(&f.count.to_le_bytes())?;
            match off {
                Some(at) => self.write_all(&at.to_le_bytes())?,
                None => {
                    let mut inline = [0u8; 8];
                    inline[..f.data.len()].copy_from_slice(&f.data);
                    self.write_all(&inline)?;
                }
            }
        }
        self.write_all(&next.to_le_bytes())?;
        let placements = fields
            .iter()
            .enumerate()
            .map(|(i, f)| EntryPlacement {
                tag: f.tag,
                index: i as u64,
            })
            .collect();
        Ok((ifd_at, placements))
    }

    /// Rewrite one entry's `count` and value-offset fields.
    ///
    /// Used for the OME-XML. The document describes every image, so it cannot
    /// be built until every image is written, yet it has to live in the *first*
    /// IFD. Reserving a fixed-size slot would work but would pad every file
    /// with dead bytes and cap the document at whatever size was guessed.
    /// Patching the pointer costs two `u64` writes and has no cap.
    pub fn patch_entry(
        &mut self,
        ifd_offset: u64,
        entry_index: u64,
        count: u64,
        value_offset: u64,
    ) -> Result<()> {
        let entry = ifd_offset + 8 + entry_index * ENTRY_LEN;
        self.patch_u64(entry + 4, count)?;
        self.patch_u64(entry + 12, value_offset)
    }

    /// Overwrite the 8-byte next-IFD link that follows the directory at
    /// `ifd_offset`.
    ///
    /// Needed because a top-level IFD must point at the *next* one, which does
    /// not exist yet when it is written. Buffering every IFD in memory until
    /// the chain is known would hold the whole directory structure of a deep
    /// pyramid for no benefit.
    pub fn patch_next(&mut self, ifd_offset: u64, entry_count: u64, next: u64) -> Result<()> {
        let at = ifd_offset + 8 + entry_count * ENTRY_LEN;
        self.patch_u64(at, next)
    }

    fn patch_u64(&mut self, at: u64, value: u64) -> Result<()> {
        let end = self.pos;
        self.out
            .seek(SeekFrom::Start(at))
            .map_err(|e| Error::Io(std::io::Error::other(format!("tiff seek: {e}"))))?;
        self.out
            .write_all(&value.to_le_bytes())
            .map_err(|e| Error::Io(std::io::Error::other(format!("tiff patch: {e}"))))?;
        self.out
            .seek(SeekFrom::Start(end))
            .map_err(|e| Error::Io(std::io::Error::other(format!("tiff seek back: {e}"))))?;
        Ok(())
    }

    /// Point the header at `first_ifd` and flush.
    pub fn finish(mut self, first_ifd: u64) -> Result<()> {
        self.patch_u64(8, first_ifd)?;
        self.out
            .flush()
            .map_err(|e| Error::Io(std::io::Error::other(format!("tiff flush: {e}"))))?;
        Ok(())
    }
}

/// TIFF tag numbers this writer emits.
pub mod tags {
    pub const NEW_SUBFILE_TYPE: u16 = 254;
    pub const IMAGE_WIDTH: u16 = 256;
    pub const IMAGE_LENGTH: u16 = 257;
    pub const BITS_PER_SAMPLE: u16 = 258;
    pub const COMPRESSION: u16 = 259;
    pub const PHOTOMETRIC: u16 = 262;
    pub const IMAGE_DESCRIPTION: u16 = 270;
    pub const SOFTWARE: u16 = 305;
    pub const SAMPLES_PER_PIXEL: u16 = 277;
    pub const X_RESOLUTION: u16 = 282;
    pub const Y_RESOLUTION: u16 = 283;
    pub const PLANAR_CONFIGURATION: u16 = 284;
    pub const RESOLUTION_UNIT: u16 = 296;
    pub const TILE_WIDTH: u16 = 322;
    pub const TILE_LENGTH: u16 = 323;
    pub const TILE_OFFSETS: u16 = 324;
    pub const TILE_BYTE_COUNTS: u16 = 325;
    pub const SUB_IFDS: u16 = 330;
    pub const EXTRA_SAMPLES: u16 = 338;
    pub const SAMPLE_FORMAT: u16 = 339;
    pub const INTER_COLOR_PROFILE: u16 = 34675;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> std::path::PathBuf {
        let pid = std::process::id();
        std::env::temp_dir().join(format!("petunia-tiffout-{name}-{pid}"))
    }

    /// The header must be exactly the 16 bytes every BigTIFF reader sniffs,
    /// with the first-IFD offset patched in at the end.
    #[test]
    fn header_and_ifd_link_are_written_where_readers_look() {
        let path = tmp("header");
        let mut w = TiffWriter::create(&path).expect("create");
        let data_at = w.write_block(&[1, 2, 3, 4, 5]).expect("data");
        let mut fields = vec![
            Field::long(tags::IMAGE_WIDTH, &[7]),
            Field::long8(tags::TILE_OFFSETS, &[data_at]),
        ];
        let (ifd, _) = w.write_ifd(&mut fields, 0).expect("ifd");
        w.finish(ifd).expect("finish");

        let raw = std::fs::read(&path).expect("read back");
        assert_eq!(&raw[0..2], b"II");
        assert_eq!(u16::from_le_bytes([raw[2], raw[3]]), 43);
        assert_eq!(u16::from_le_bytes([raw[4], raw[5]]), 8);
        let first = u64::from_le_bytes(raw[8..16].try_into().unwrap());
        assert_eq!(first, ifd);
        let n = u64::from_le_bytes(raw[ifd as usize..ifd as usize + 8].try_into().unwrap());
        assert_eq!(n, 2);
        let _ = std::fs::remove_file(&path);
    }

    /// Entries must come out in ascending tag order however the caller built
    /// them, and a value longer than 8 bytes must spill to its own block.
    #[test]
    fn entries_sort_by_tag_and_long_values_spill() {
        let path = tmp("sort");
        let mut w = TiffWriter::create(&path).expect("create");
        let mut fields = vec![
            Field::long8(tags::TILE_OFFSETS, &[10, 20, 30]),
            Field::short(tags::COMPRESSION, &[8]),
            Field::long(tags::IMAGE_WIDTH, &[7]),
        ];
        let (ifd, placements) = w.write_ifd(&mut fields, 0).expect("ifd");
        w.finish(ifd).expect("finish");
        assert_eq!(
            placements.iter().map(|p| p.tag).collect::<Vec<_>>(),
            vec![tags::IMAGE_WIDTH, tags::COMPRESSION, tags::TILE_OFFSETS]
        );

        let raw = std::fs::read(&path).expect("read back");
        let base = ifd as usize + 8;
        let tag_at = |i: usize| {
            u16::from_le_bytes(raw[base + i * 20..base + i * 20 + 2].try_into().unwrap())
        };
        assert_eq!(tag_at(0), tags::IMAGE_WIDTH);
        assert_eq!(tag_at(1), tags::COMPRESSION);
        assert_eq!(tag_at(2), tags::TILE_OFFSETS);

        // The 24-byte offsets array cannot be inline, so entry 2's value field
        // is a pointer to it.
        let ptr = u64::from_le_bytes(
            raw[base + 2 * 20 + 12..base + 2 * 20 + 20]
                .try_into()
                .unwrap(),
        );
        assert_eq!(
            u64::from_le_bytes(raw[ptr as usize..ptr as usize + 8].try_into().unwrap()),
            10
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn patch_next_lands_on_the_link_field() {
        let path = tmp("patch");
        let mut w = TiffWriter::create(&path).expect("create");
        let mut a = vec![Field::long(tags::IMAGE_WIDTH, &[1])];
        let (ifd_a, _) = w.write_ifd(&mut a, 0).expect("a");
        let mut b = vec![Field::long(tags::IMAGE_WIDTH, &[2])];
        let (ifd_b, _) = w.write_ifd(&mut b, 0).expect("b");
        w.patch_next(ifd_a, 1, ifd_b).expect("patch");
        w.finish(ifd_a).expect("finish");

        let raw = std::fs::read(&path).expect("read back");
        let link = ifd_a as usize + 8 + 20;
        assert_eq!(
            u64::from_le_bytes(raw[link..link + 8].try_into().unwrap()),
            ifd_b
        );
        let _ = std::fs::remove_file(&path);
    }
}
