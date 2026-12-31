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
    let w = stored_extent(entry.stored_size(b'X'), entry.size(b'X'))?;
    let h = stored_extent(entry.stored_size(b'Y'), entry.size(b'Y'))?;
    Ok((pt, comp, w, h))
}

/// How many pixels a subblock stores along an axis, which is its stored size
/// where the directory gives one and its size otherwise.
///
/// # Errors
///
/// When the size that counts is negative. Cast to an unsigned number it would
/// claim four thousand million pixels.
pub(crate) fn stored_extent(stored: i32, size: i32) -> Result<u32> {
    let extent = if stored > 0 { stored } else { size };
    u32::try_from(extent).map_err(|_| Error::InvalidFormat(format!("CZI subblock with a size of {extent} pixels")))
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
    // call. A header that leaves UsedSize zero means its AllocatedSize, and
    // one whose size does not reach the entries has them read to the end of
    // the file.
    let past = || Error::InvalidFormat("CZI directory segment lies past the end of the file".into());
    let head = source.range(pos, SEG_HEADER + 4)?;
    let count = i32_at(&head, SEG_HEADER).max(0) as usize;
    let (allocated, used) = (u64_at(&head, 16), u64_at(&head, 24));
    let data = pos.checked_add(SEG_HEADER as u64).ok_or_else(past)?;
    let start = data.checked_add(128).filter(|start| *start <= source.len()).ok_or_else(past)?;
    let size = if used > 0 { used } else { allocated };
    let declared = data.saturating_add(size).min(source.len());
    let end = if declared > start { declared } else { source.len() };
    let len = usize::try_from(end - start)
        .map_err(|_| Error::InvalidFormat("CZI directory larger than this target can address".into()))?;
    let all = source.range(start, len)?;
    let mut entries = Vec::with_capacity(count.min(all.len() / 32));
    let mut off = 0usize;
    let short = || Error::InvalidFormat("CZI directory runs past its segment".into());
    for _ in 0..count {
        // DirectoryEntryDV fixed part = 32 bytes, then DimensionCount * 20.
        let fixed = all.get(off..).and_then(|rest| rest.get(..32)).ok_or_else(short)?;
        if &fixed[..2] != b"DV" {
            return Err(Error::InvalidFormat("CZI directory entry not 'DV'".into()));
        }
        let pixel_type = i32_at(fixed, 2);
        let file_position = u64_at(fixed, 6);
        let compression = i32_at(fixed, 18);
        let pyramid_type = fixed[22];
        let dim_count = i32_at(fixed, 28).max(0) as usize;
        // The count is the file's claim, and twenty times it may pass what
        // the target counts to.
        let dims_len = dim_count.checked_mul(20).ok_or_else(short)?;
        let dims_bytes = all.get(off + 32..).and_then(|rest| rest.get(..dims_len)).ok_or_else(short)?;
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
        off += 32 + dims_len;
    }
    Ok(entries)
}

/// Made-up CZI files for tests, as bytes.
#[cfg(test)]
pub(crate) mod testing {
    use super::SEG_HEADER;

    /// One subblock, as its directory entry and its stored bytes.
    pub(crate) struct Block {
        pub pixel_type: i32,
        pub compression: i32,
        /// Each dimension's letter, start, size and stored size.
        pub dims: Vec<(u8, i32, i32, i32)>,
        pub data: Vec<u8>,
    }

    /// A segment of `id` holding `data`, with the sizes its header declares.
    fn segment(id: &[u8], allocated: u64, used: u64, data: &[u8]) -> Vec<u8> {
        let mut seg = vec![0u8; SEG_HEADER];
        seg[..id.len()].copy_from_slice(id);
        seg[16..24].copy_from_slice(&allocated.to_le_bytes());
        seg[24..32].copy_from_slice(&used.to_le_bytes());
        seg.extend_from_slice(data);
        seg
    }

    /// The directory entry of `block`, whose subblock segment is at `at`.
    fn entry(block: &Block, at: u64) -> Vec<u8> {
        let mut e = vec![0u8; 32];
        e[..2].copy_from_slice(b"DV");
        e[2..6].copy_from_slice(&block.pixel_type.to_le_bytes());
        e[6..14].copy_from_slice(&at.to_le_bytes());
        e[18..22].copy_from_slice(&block.compression.to_le_bytes());
        e[28..32].copy_from_slice(&(block.dims.len() as i32).to_le_bytes());
        for &(dim, start, size, stored) in &block.dims {
            let mut d = [0u8; 20];
            d[0] = dim;
            d[4..8].copy_from_slice(&start.to_le_bytes());
            d[8..12].copy_from_slice(&size.to_le_bytes());
            d[16..20].copy_from_slice(&stored.to_le_bytes());
            e.extend_from_slice(&d);
        }
        e
    }

    /// The file's parts in order, which are the header, the metadata, the
    /// directory and the subblocks, and where the directory segment starts.
    ///
    /// `sizes` gives the allocated and used size the directory's header
    /// declares, from the size its data has.
    pub(crate) fn file_with(xml: &str, blocks: &[Block], sizes: impl Fn(u64) -> (u64, u64)) -> (Vec<u8>, u64) {
        let mut meta = vec![0u8; 256];
        meta[..4].copy_from_slice(&(xml.len() as i32).to_le_bytes());
        meta.extend_from_slice(xml.as_bytes());
        let meta_pos = (SEG_HEADER + 512) as u64;
        let dir_pos = meta_pos + (SEG_HEADER + meta.len()) as u64;
        let dir_len: usize = 128 + blocks.iter().map(|b| 32 + 20 * b.dims.len()).sum::<usize>();

        let mut at = dir_pos + (SEG_HEADER + dir_len) as u64;
        let mut dir = vec![0u8; 128];
        dir[..4].copy_from_slice(&(blocks.len() as i32).to_le_bytes());
        let mut subblocks = Vec::new();
        for block in blocks {
            dir.extend_from_slice(&entry(block, at));
            let mut data = vec![0u8; 256];
            data[8..16].copy_from_slice(&(block.data.len() as u64).to_le_bytes());
            data.extend_from_slice(&block.data);
            let seg = segment(b"ZISRAWSUBBLOCK", data.len() as u64, data.len() as u64, &data);
            at += seg.len() as u64;
            subblocks.extend_from_slice(&seg);
        }

        let mut head = vec![0u8; 512];
        head[52..60].copy_from_slice(&dir_pos.to_le_bytes());
        head[60..68].copy_from_slice(&meta_pos.to_le_bytes());
        let mut file = segment(b"ZISRAWFILE", 512, 512, &head);
        file.extend_from_slice(&segment(b"ZISRAWMETADATA", meta.len() as u64, meta.len() as u64, &meta));
        let (allocated, used) = sizes(dir.len() as u64);
        file.extend_from_slice(&segment(b"ZISRAWDIRECTORY", allocated, used, &dir));
        file.extend_from_slice(&subblocks);
        (file, dir_pos)
    }

    /// [`file_with`] with a directory whose header declares its true size.
    pub(crate) fn file(xml: &str, blocks: &[Block]) -> Vec<u8> {
        file_with(xml, blocks, |n| (n, n)).0
    }

    /// An uncompressed 8-bit gray subblock of `w x h` pixels at `(x, y)`.
    pub(crate) fn gray8(x: i32, y: i32, w: i32, h: i32) -> Block {
        Block {
            pixel_type: 0,
            compression: 0,
            dims: vec![(b'X', x, w, w), (b'Y', y, h, h)],
            data: (0..w.max(0) as usize * h.max(0) as usize).map(|i| i as u8).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use petunia_core::source::MemSource;

    use super::testing::{file, file_with, gray8};
    use super::*;

    fn open(bytes: Vec<u8>) -> Result<Czi> {
        Czi::from_source(Arc::new(MemSource::new(bytes)))
    }

    #[test]
    fn a_made_up_file_opens_and_decodes() {
        let czi = open(file("<x/>", &[gray8(0, 0, 4, 3), gray8(4, 0, 2, 3)])).unwrap();
        assert_eq!(czi.directory().len(), 2);
        let img = czi.decode_entry(&czi.directory()[1]).unwrap();
        assert_eq!((img.width(), img.height()), (2, 3));
        assert_eq!(img.as_slice(), [0, 1, 2, 3, 4, 5]);
    }

    /// A file that ends inside its directory segment, wherever it ends, is an
    /// error. The cuts below end it inside the fixed part, before any entry.
    #[test]
    fn a_file_cut_inside_its_directory_is_an_error() {
        let (bytes, dir_pos) = file_with("<x/>", &[gray8(0, 0, 4, 3)], |n| (n, n));
        let dir_pos = dir_pos as usize;
        for cut in [36, 37, 100, 159, 160, 161, 191] {
            let short = bytes[..dir_pos + cut].to_vec();
            assert!(open(short).is_err(), "cut {cut} bytes into the directory segment");
        }
    }

    /// A source that notes the longest range asked of it.
    struct Longest(MemSource, AtomicUsize);

    impl Source for Longest {
        fn len(&self) -> u64 {
            self.0.len()
        }
        fn range(&self, offset: u64, len: usize) -> Result<Cow<'_, [u8]>> {
            self.1.fetch_max(len, Ordering::Relaxed);
            self.0.range(offset, len)
        }
    }

    /// A segment header may leave its used size zero, and then the allocated
    /// size is the size. The directory is read by it, and the megabyte of
    /// pixels after the directory is not.
    #[test]
    fn a_directory_with_no_used_size_is_read_by_its_allocated_size() {
        let blocks = [gray8(0, 0, 1024, 1024)];
        let (bytes, _) = file_with("<x/>", &blocks, |n| (n + 64, 0));
        let source = Arc::new(Longest(MemSource::new(bytes), AtomicUsize::new(0)));
        let czi = Czi::from_source(Arc::clone(&source) as Arc<dyn Source>).unwrap();
        assert_eq!(czi.directory().len(), 1);
        assert_eq!(czi.directory()[0].size(b'X'), 1024);
        let longest = source.1.load(Ordering::Relaxed);
        assert!(longest < 4096, "a read of {longest} bytes");
    }

    /// A header that declares no size at all still has its entries found,
    /// which then lie somewhere before the end of the file.
    #[test]
    fn a_directory_with_no_size_at_all_is_read_to_the_end() {
        let (bytes, _) = file_with("<x/>", &[gray8(0, 0, 4, 3)], |_| (0, 0));
        assert_eq!(open(bytes).unwrap().directory().len(), 1);
    }

    /// An entry that claims more dimensions than the directory has bytes for
    /// is an error, whatever the product of the count comes to.
    #[test]
    fn an_entry_with_more_dimensions_than_bytes_is_an_error() {
        for count in [3i32, 1 << 20, i32::MAX] {
            let (mut bytes, dir_pos) = file_with("<x/>", &[gray8(0, 0, 4, 3)], |n| (n, n));
            let at = dir_pos as usize + SEG_HEADER + 128 + 28;
            bytes[at..at + 4].copy_from_slice(&count.to_le_bytes());
            assert!(open(bytes).is_err(), "{count} dimensions");
        }
    }

    /// A subblock whose size is negative has no pixels to decode, and is not
    /// one of four thousand million.
    #[test]
    fn a_subblock_of_negative_size_is_an_error() {
        let mut block = gray8(0, 0, 4, 3);
        block.dims[0] = (b'X', 0, -4, 0);
        let czi = open(file("<x/>", &[block])).unwrap();
        let err = czi.decode_entry(&czi.directory()[0]).unwrap_err().to_string();
        assert!(err.contains("-4"), "{err}");
    }
}
