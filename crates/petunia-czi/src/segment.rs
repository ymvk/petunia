// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! CZI segmented-container parser.
//!
//! A CZI file is a sequence of segments, each `SID[16] + AllocatedSize(i64) +
//! UsedSize(i64)` (32-byte header) followed by data. The `ZISRAWFILE` header
//! segment points at the `ZISRAWMETADATA` (XML) and `ZISRAWDIRECTORY` (subblock
//! directory) segments. Each directory entry (`DirectoryEntryDV`) carries the
//! subblock's pixel type, compression, file position, and its `X/Y/Z/C/T/S/M`
//! dimension coordinates; the pixel bytes live in a `ZISRAWSUBBLOCK` segment at
//! that position. All integers are little-endian.

use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;

use petunia_core::source::open_file;
use petunia_core::{Error, Result, Source};

const SEG_HEADER: usize = 32; // SID[16] + AllocatedSize[8] + UsedSize[8]

fn i32_at(b: &[u8], o: usize) -> i32 {
    i32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes([
        b[o],
        b[o + 1],
        b[o + 2],
        b[o + 3],
        b[o + 4],
        b[o + 5],
        b[o + 6],
        b[o + 7],
    ])
}
fn f32_at(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// One `X/Y/Z/C/T/S/M/...` coordinate of a subblock.
#[derive(Debug, Clone, Copy)]
pub struct DimEntry {
    pub dim: u8, // 'X','Y','Z','C','T','S','M','B','H',...
    pub start: i32,
    pub size: i32,
    pub start_coord: f32,
    pub stored_size: i32,
}

/// One subblock's directory entry.
#[derive(Debug, Clone)]
pub struct DirEntry {
    pub pixel_type: i32,
    pub file_position: u64,
    pub compression: i32,
    pub pyramid_type: u8,
    pub dims: Vec<DimEntry>,
}

impl DirEntry {
    pub fn dim(&self, d: u8) -> Option<&DimEntry> {
        self.dims.iter().find(|e| e.dim == d)
    }
    /// Logical start index of dimension `d` (0 if absent).
    pub fn start(&self, d: u8) -> i32 {
        self.dim(d).map_or(0, |e| e.start)
    }
    /// Logical size of dimension `d` (1 if absent).
    pub fn size(&self, d: u8) -> i32 {
        self.dim(d).map_or(1, |e| e.size)
    }
    /// Stored (on-disk) size of dimension `d`.
    ///
    /// Differs from `size` when the subblock is a downsampled pyramid tile (0
    /// if absent).
    pub fn stored_size(&self, d: u8) -> i32 {
        self.dim(d).map_or(0, |e| e.stored_size)
    }
}

/// A parsed CZI container, holding the metadata XML and subblock directory.
///
/// Pixel bytes are fetched lazily from the [`Source`] via
/// [`Czi::subblock_data`].
pub struct Czi {
    source: Arc<dyn Source>,
    /// Where the metadata segment is. Its XML is read when asked for, since
    /// the reader parses it once while opening and it can run to megabytes.
    meta_pos: u64,
    directory: Vec<DirEntry>,
}

impl Czi {
    pub fn open(path: &Path) -> Result<Self> {
        let source: Arc<dyn Source> = open_file(path)?;
        Self::from_source(source)
    }

    pub fn from_source(source: Arc<dyn Source>) -> Result<Self> {
        Self::from_source_with_xml(source).map(|(czi, _)| czi)
    }

    /// Open a CZI over `source` and also return the metadata XML read during
    /// validation so callers do not read and decode the XML segment twice.
    pub(crate) fn from_source_with_xml(source: Arc<dyn Source>) -> Result<(Self, String)> {
        // --- ZISRAWFILE header ---
        let head = source.range(0, SEG_HEADER + 80)?;
        if &head[..10] != b"ZISRAWFILE" {
            return Err(Error::InvalidFormat(
                "not a CZI file (missing ZISRAWFILE)".into(),
            ));
        }
        let hd = &head[SEG_HEADER..];
        let dir_pos = u64_at(hd, 52);
        let meta_pos = u64_at(hd, 60);

        // Checked here, so a file without a readable metadata segment is
        // refused when it opens.
        let xml = read_metadata(&*source, meta_pos)?;
        let directory = read_directory(&*source, dir_pos)?;
        Ok((
            Czi {
                source,
                meta_pos,
                directory,
            },
            xml,
        ))
    }

    /// The metadata segment's XML, read from the file.
    ///
    /// # Errors
    ///
    /// When the source fails to read it.
    pub fn metadata_xml(&self) -> Result<String> {
        read_metadata(&*self.source, self.meta_pos)
    }

    pub fn directory(&self) -> &[DirEntry] {
        &self.directory
    }

    /// Decode one subblock into a chunky `stored_x x stored_y`
    /// [`petunia_core::Array`]
    /// (dispatches on its compression + pixel type).
    pub fn decode_entry(&self, entry: &DirEntry) -> Result<petunia_core::Array> {
        let (pt, comp, w, h) = entry_layout(entry)?;
        let (off, len) = self.subblock_span(entry)?;
        if comp == crate::decode::Compression::Uncompressed {
            return crate::decode::uncompressed(self.stored(off, len, pt, w, h)?, pt, w, h);
        }
        petunia_core::source::with_range(&*self.source, off, len, |data| crate::decode::decode_subblock(data, comp, pt, w, h))
    }

    /// Decode one subblock for pasting `part` of it, in its stored pixels,
    /// into a canvas; see [`crate::decode::ForPaste`].
    pub fn decode_entry_for_paste(
        &self,
        entry: &DirEntry,
        part: petunia_core::LevelRect,
    ) -> Result<crate::decode::ForPaste> {
        let (pt, comp, w, h) = entry_layout(entry)?;
        let (off, len) = self.subblock_span(entry)?;
        if comp == crate::decode::Compression::Uncompressed {
            let pixels = crate::decode::uncompressed(self.stored(off, len, pt, w, h)?, pt, w, h)?;
            return Ok(crate::decode::ForPaste::Pixels(pixels));
        }
        petunia_core::source::with_range(&*self.source, off, len, |data| {
            crate::decode::decode_subblock_for_paste(data, comp, pt, w, h, part)
        })
    }

    /// Decode one subblock and paste `src` directly into `dst`, reusing
    /// thread-local scratch for Zstd and skipping full-subblock allocation and
    /// BGR swaps for uncompressed subblocks.
    pub(crate) fn paste_entry_into(
        &self,
        entry: &DirEntry,
        src: petunia_core::LevelRect,
        bpp: usize,
        dst: &mut petunia_core::schedule::DstRows,
    ) -> Result<()> {
        let (pt, comp, w, h) = entry_layout(entry)?;
        let (off, len) = self.subblock_span(entry)?;
        let read_len = if comp == crate::decode::Compression::Uncompressed {
            len.min(crate::decode::subblock_bytes(pt, w, h)?)
        } else {
            len
        };
        petunia_core::source::with_range(&*self.source, off, read_len, |data| {
            crate::decode::paste_subblock_into(data, comp, pt, w, h, src, bpp, dst)
        })
    }

    /// The bytes of an uncompressed `w x h` subblock of `pt` samples, whose
    /// `len` stored bytes start at `off`, read straight into the buffer that
    /// becomes its pixels. A subblock storing more than its pixels is cut to
    /// them.
    fn stored(&self, off: u64, len: usize, pt: crate::decode::PixelType, w: u32, h: u32) -> Result<Vec<u8>> {
        let expected = crate::decode::subblock_bytes(pt, w, h)?;
        let mut bytes = Vec::new();
        self.source.read_append(off, len.min(expected), &mut bytes)?;
        Ok(bytes)
    }

    /// Where the subblock's raw (still-compressed) pixel bytes lie, as an
    /// offset and a length.
    pub fn subblock_span(&self, entry: &DirEntry) -> Result<(u64, usize)> {
        // ZISRAWSUBBLOCK fixed part (after the 32-byte segment header):
        //   MetadataSize(i32) AttachmentSize(i32) DataSize(i64) union[240]
        // -> 256-byte fixed part, then Metadata[MetadataSize], Data[DataSize].
        let past = || Error::InvalidFormat("CZI subblock lies past the end of any file".into());
        let base = entry.file_position.checked_add(SEG_HEADER as u64).ok_or_else(past)?;
        let mut fixed = [0u8; 16];
        self.source.read_at(base, &mut fixed)?;
        let metadata_size = i32_at(&fixed, 0).max(0) as u64;
        let data_size = usize::try_from(u64_at(&fixed, 8))
            .map_err(|_| Error::InvalidFormat("CZI subblock larger than this target can address".into()))?;
        let data = base.checked_add(256 + metadata_size).ok_or_else(past)?;
        Ok((data, data_size))
    }

    /// The subblock's raw (still-compressed) pixel bytes.
    ///
    /// Borrowed from a resident [`Source`]; owned when the source reads or
    /// fetches.
    pub fn subblock_data(&self, entry: &DirEntry) -> Result<Cow<'_, [u8]>> {
        let (off, len) = self.subblock_span(entry)?;
        self.source.range(off, len)
    }
}

/// An entry's pixel type, compression, and stored width and height.
fn entry_layout(entry: &DirEntry) -> Result<(crate::decode::PixelType, crate::decode::Compression, u32, u32)> {
    let pt = crate::decode::PixelType::from_i32(entry.pixel_type)?;
    let comp = crate::decode::Compression::from_i32(entry.compression);
    let sx = entry.stored_size(b'X');
    let sy = entry.stored_size(b'Y');
    let w = if sx > 0 { sx } else { entry.size(b'X') } as u32;
    let h = if sy > 0 { sy } else { entry.size(b'Y') } as u32;
    Ok((pt, comp, w, h))
}

fn read_metadata(source: &dyn Source, pos: u64) -> Result<String> {
    // ZISRAWMETADATA: XmlSize(i32) AttachmentSize(i32) spare[248] -> 256 fixed,
    // then XML[XmlSize].
    let past = || Error::InvalidFormat("CZI metadata segment lies past the end of any file".into());
    let at = pos.checked_add(SEG_HEADER as u64).ok_or_else(past)?;
    let hdr = source.range(at, 8)?;
    let xml_size = i32_at(&hdr, 0).max(0) as usize;
    let xml = source.range(at.checked_add(256).ok_or_else(past)?, xml_size)?;
    // The strict check reads plain text many bytes at a time.
    Ok(std::str::from_utf8(&xml).map_or_else(|_| String::from_utf8_lossy(&xml).into_owned(), str::to_owned))
}

fn read_directory(source: &dyn Source, pos: u64) -> Result<Vec<DirEntry>> {
    // ZISRAWDIRECTORY: EntryCount(i32) spare[124] -> 128 fixed, then entries.
    // The segment header's UsedSize covers them all, so they are read in one
    // call, the header reading the whole rest of the file when it declares
    // less.
    let head = source.range(pos, SEG_HEADER + 4)?;
    let count = i32_at(&head, SEG_HEADER).max(0) as usize;
    let used = u64_at(&head, 24);
    let start = pos + SEG_HEADER as u64 + 128;
    let declared = (pos + SEG_HEADER as u64).saturating_add(used).min(source.len());
    let end = if declared > start { declared } else { source.len() };
    let all = source.range(start, (end - start) as usize)?;
    let mut entries = Vec::with_capacity(count.min(all.len() / 32));
    let mut off = 0usize;
    let short = || Error::InvalidFormat("CZI directory runs past its segment".into());
    for _ in 0..count {
        // DirectoryEntryDV fixed part = 32 bytes, then DimensionCount * 20.
        let fixed = all.get(off..off + 32).ok_or_else(short)?;
        if &fixed[..2] != b"DV" {
            return Err(Error::InvalidFormat("CZI directory entry not 'DV'".into()));
        }
        let pixel_type = i32_at(fixed, 2);
        let file_position = u64_at(fixed, 6);
        let compression = i32_at(fixed, 18);
        let pyramid_type = fixed[22];
        let dim_count = i32_at(fixed, 28).max(0) as usize;
        let dims_bytes = all.get(off + 32..off + 32 + dim_count * 20).ok_or_else(short)?;
        let mut dims = Vec::with_capacity(dim_count);
        for k in 0..dim_count {
            let d = &dims_bytes[k * 20..k * 20 + 20];
            dims.push(DimEntry {
                dim: d[0],
                start: i32_at(d, 4),
                size: i32_at(d, 8),
                start_coord: f32_at(d, 12),
                stored_size: i32_at(d, 16),
            });
        }
        entries.push(DirEntry {
            pixel_type,
            file_position,
            compression,
            pyramid_type,
            dims,
        });
        off += 32 + dim_count * 20;
    }
    Ok(entries)
}
