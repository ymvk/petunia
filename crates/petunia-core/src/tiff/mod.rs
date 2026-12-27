// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The TIFF container parser that the TIFF-based readers open a file with.
//!
//! It reads the header, walks the directory chain and offers typed accessors
//! for the values of an entry. Classic TIFF (32-bit offsets, magic `42`) and
//! BigTIFF (64-bit offsets, magic `43`) are both handled, in either byte
//! order. It writes and edits nothing, and it decodes no pixels.
//!
//! There is one parser, and it lives here in the core. Each TIFF-based reader
//! re-exports it as its own `tiff` module instead of carrying a copy. The
//! readers stay self-contained that way, because the core has no codec
//! dependencies and every reader already depends on it, so sharing the parser
//! makes no reader pull in another reader or a codec it does not use.
//!
//! The baseline tag numbers are in [`tags`]. A vendor's tag vocabulary stays
//! in the crate that owns it, in a `tags` module that re-exports the baseline
//! ones and adds its own.
//!
//! A classic file whose directories address past 4 GiB is outside this
//! parser, and the one reader of such files keeps a parser of its own.

use std::borrow::Cow;
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use crate::source::OffsetTable;
use crate::source::open_file;
use crate::{Error, Result, Source};

pub mod tags;

/// TIFF byte order - `II` (little-endian) or `MM` (big-endian).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ByteOrder {
    Little,
    Big,
}

/// TIFF variant, either classic (32-bit offsets) or BigTIFF (64-bit offsets).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TiffKind {
    Classic,
    Big,
}

/// TIFF field type code (spec §2 type field).
///
/// `Other(u16)` carries any value outside the standard range, so an
/// unsupported-type error can report the raw code rather than the parser
/// silently misinterpreting it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldType {
    Byte,
    Ascii,
    Short,
    Long,
    Rational,
    SByte,
    Undefined,
    SShort,
    SLong,
    SRational,
    Float,
    Double,
    /// A classic-TIFF directory offset, four bytes wide (type 13). Read as `Long`.
    Ifd,
    Long8,
    SLong8,
    Ifd8,
    Other(u16),
}

impl FieldType {
    fn from_code(code: u16) -> Self {
        match code {
            1 => Self::Byte,
            2 => Self::Ascii,
            3 => Self::Short,
            4 => Self::Long,
            5 => Self::Rational,
            6 => Self::SByte,
            7 => Self::Undefined,
            8 => Self::SShort,
            9 => Self::SLong,
            10 => Self::SRational,
            11 => Self::Float,
            12 => Self::Double,
            13 => Self::Ifd,
            16 => Self::Long8,
            17 => Self::SLong8,
            18 => Self::Ifd8,
            c => Self::Other(c),
        }
    }

    fn byte_size(self) -> usize {
        match self {
            Self::Byte | Self::Ascii | Self::SByte | Self::Undefined => 1,
            Self::Short | Self::SShort => 2,
            Self::Long | Self::SLong | Self::Float | Self::Ifd => 4,
            Self::Rational
            | Self::SRational
            | Self::Double
            | Self::Long8
            | Self::SLong8
            | Self::Ifd8 => 8,
            Self::Other(_) => 0,
        }
    }
}

/// One entry from an IFD (tag + type + count + inline value / offset).
#[derive(Debug, Clone)]
pub struct Entry {
    /// The TIFF tag number. See [`tags`] for the baseline ones.
    pub tag: u16,
    /// Declared field type.
    pub ty: FieldType,
    /// Number of values this entry holds (e.g. `ImageWidth` has count 1;
    /// `TileOffsets` has count equal to the number of tiles).
    pub count: u64,
    value_bytes: [u8; 8],
    value_len: u8,
}

/// An IFD (Image File Directory), the list of tag entries describing one image
/// inside a TIFF file.
#[derive(Debug, Clone, Default)]
pub struct Ifd {
    /// All entries, in file order.
    pub entries: Vec<Entry>,
}

impl Ifd {
    /// Look up an entry by tag number.
    ///
    /// Returns the first entry in file order that carries the tag, or `None`
    /// when the directory has none. A directory holds a few dozen entries, so
    /// the scan is as quick as a bisection, and it gives one answer for a
    /// directory that repeats a tag or stores its tags out of order, which a
    /// bisection would not.
    pub fn get(&self, tag: u16) -> Option<&Entry> {
        self.entries.iter().find(|e| e.tag == tag)
    }
}

/// Reader over a TIFF file, reached through a [`Source`].
///
/// Parses IFDs up front and offers typed accessors for pulling the values of
/// individual entries.
pub struct TiffReader {
    source: Arc<dyn Source>,
    byte_order: ByteOrder,
    kind: TiffKind,
}

impl TiffReader {
    /// Convenience wrapper around [`open_file`] + [`TiffReader::from_source`].
    pub fn open<P: AsRef<Path>>(path: P) -> Result<(Self, Vec<Ifd>)> {
        let source: Arc<dyn Source> = open_file(path.as_ref())?;
        Self::from_source(source)
    }

    /// Parse the TIFF header over an existing [`Source`] and walk every IFD,
    /// returning the reader and the list of IFDs in file order.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] for non-TIFF files, malformed BigTIFF
    /// headers, cycles in the IFD chain, or a directory whose entry count is
    /// too large to measure.
    pub fn from_source(source: Arc<dyn Source>) -> Result<(Self, Vec<Ifd>)> {
        if source.len() < 8 {
            return Err(Error::InvalidFormat("file too short for tiff header".into()));
        }
        // One read covers both header shapes (classic is 8 bytes, BigTIFF 16),
        // so a source that has to fetch bytes pays a single round trip.
        let head = source.range(0, if source.len() >= 16 { 16 } else { 8 })?;
        let byte_order = match &head[..2] {
            b"II" => ByteOrder::Little,
            b"MM" => ByteOrder::Big,
            _ => return Err(Error::InvalidFormat("bad byte order marker".into())),
        };
        let magic = u16_from(byte_order, &head[2..4]);
        let kind = match magic {
            42 => TiffKind::Classic,
            43 => TiffKind::Big,
            m => return Err(Error::InvalidFormat(format!("bad tiff magic {m}"))),
        };
        let first_ifd = match kind {
            TiffKind::Classic => u32_from(byte_order, &head[4..8]) as u64,
            TiffKind::Big => {
                if head.len() < 16 {
                    return Err(Error::InvalidFormat("bigtiff header truncated".into()));
                }
                if u16_from(byte_order, &head[4..6]) != 8
                    || u16_from(byte_order, &head[6..8]) != 0
                {
                    return Err(Error::InvalidFormat("bad bigtiff header constant".into()));
                }
                u64_from(byte_order, &head[8..16])
            }
        };

        let reader = TiffReader { source, byte_order, kind };
        let ifds = reader.walk_ifds(first_ifd)?;
        Ok((reader, ifds))
    }

    /// Shared handle on the underlying byte source, for forwarding a slide's
    /// source to another tool.
    pub fn source(&self) -> &Arc<dyn Source> {
        &self.source
    }

    /// Byte order detected from the TIFF header.
    pub fn byte_order(&self) -> ByteOrder {
        self.byte_order
    }

    /// TIFF variant detected from the TIFF header.
    pub fn kind(&self) -> TiffKind {
        self.kind
    }

    fn walk_ifds(&self, mut offset: u64) -> Result<Vec<Ifd>> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        while offset != 0 {
            if !seen.insert(offset) {
                return Err(Error::InvalidFormat("ifd loop".into()));
            }
            let (ifd, next) = self.read_ifd(offset)?;
            out.push(ifd);
            offset = next;
        }
        Ok(out)
    }

    /// Read an IFD by walking its entries, returning it with the offset of
    /// the next IFD in the chain.
    ///
    /// Exposed publicly so higher layers (e.g. the SubIFDs-based pyramid
    /// walker) can read sub-directory IFDs by absolute offset without also
    /// chasing a next-IFD chain.
    pub fn read_ifd(&self, offset: u64) -> Result<(Ifd, u64)> {
        let (entry_size, count_size, next_size): (usize, usize, usize) = match self.kind {
            TiffKind::Classic => (12, 2, 4),
            TiffKind::Big => (20, 8, 8),
        };

        // Speculatively read up to 512 bytes in one shot so the count and body
        // of typical IFDs arrive together (one pread / HTTP range request
        // instead of two).
        const SPEC_BYTES: usize = 512;
        let avail = self.source.len().saturating_sub(offset).min(SPEC_BYTES as u64) as usize;
        let mut stack_buf = [0u8; SPEC_BYTES];
        let spec_cow: Option<Cow<'_, [u8]>> = if avail >= count_size {
            if self.source.is_local() && self.source.as_contiguous().is_none() {
                self.source.read_at(offset, &mut stack_buf[..avail])?;
                None
            } else {
                Some(self.source.range(offset, avail)?)
            }
        } else {
            Some(self.source.range(offset, count_size)?)
        };
        let spec: &[u8] = match spec_cow.as_deref() {
            Some(s) => s,
            None => &stack_buf[..avail],
        };

        let entry_count = match self.kind {
            TiffKind::Classic => u16_from(self.byte_order, &spec[..count_size]) as u64,
            TiffKind::Big => u64_from(self.byte_order, &spec[..count_size]),
        };

        let body_offset = offset + count_size as u64;
        // The count is the file's, so the table's length is checked before
        // it is read or its entries are given room.
        let body_len = usize::try_from(entry_count)
            .ok()
            .and_then(|n| n.checked_mul(entry_size))
            .and_then(|n| n.checked_add(next_size))
            .ok_or_else(|| Error::InvalidFormat(format!("tiff: an IFD at {offset} of {entry_count} entries")))?;
        let fetched_body: Option<Cow<'_, [u8]>> = if count_size + body_len <= spec.len() {
            None
        } else {
            Some(self.source.range(body_offset, body_len)?)
        };
        let body: &[u8] = match fetched_body.as_deref() {
            Some(b) => b,
            None => &spec[count_size..count_size + body_len],
        };

        let mut entries = Vec::with_capacity(entry_count as usize);
        for i in 0..entry_count as usize {
            let base = i * entry_size;
            let tag = u16_from(self.byte_order, &body[base..base + 2]);
            let ty = FieldType::from_code(u16_from(self.byte_order, &body[base + 2..base + 4]));
            let (count, val_slice): (u64, &[u8]) = match self.kind {
                TiffKind::Classic => (
                    u32_from(self.byte_order, &body[base + 4..base + 8]) as u64,
                    &body[base + 8..base + 12],
                ),
                TiffKind::Big => (
                    u64_from(self.byte_order, &body[base + 4..base + 12]),
                    &body[base + 12..base + 20],
                ),
            };
            let mut vb = [0u8; 8];
            vb[..val_slice.len()].copy_from_slice(val_slice);
            entries.push(Entry {
                tag,
                ty,
                count,
                value_bytes: vb,
                value_len: val_slice.len() as u8,
            });
        }

        let next_base = entry_count as usize * entry_size;
        let next = match self.kind {
            TiffKind::Classic => {
                u32_from(self.byte_order, &body[next_base..next_base + 4]) as u64
            }
            TiffKind::Big => u64_from(self.byte_order, &body[next_base..next_base + 8]),
        };

        Ok((Ifd { entries }, next))
    }

    /// Read `len` bytes at `offset` from the source.
    ///
    /// Useful for fetching tile data that lives out-of-line from the IFD.
    /// Borrowed for a local source, owned for one that has to fetch. See
    /// [`Source::range`].
    pub fn range(&self, offset: u64, len: usize) -> Result<Cow<'_, [u8]>> {
        self.source.range(offset, len)
    }

    /// Borrow an entry's raw bytes without allocating, following
    /// the inline / out-of-line distinction transparently.
    ///
    /// Inline values (<=8 bytes) borrow the `Entry`'s embedded
    /// `value_bytes`; out-of-line values come from the source, borrowed where
    /// the source is resident. The typed accessors read through this to skip
    /// the `to_vec()` copy on every IFD walk at open, where the cumulative
    /// cost of copying strip-offset and strip-byte-count arrays across every
    /// pyramid IFD is an open-time hit on a multi-level slide.
    fn entry_bytes_view<'a>(&'a self, entry: &'a Entry) -> Result<Cow<'a, [u8]>> {
        let bsize = entry.ty.byte_size();
        if bsize == 0 {
            return Err(Error::UnsupportedFormat(format!(
                "unknown tiff field type for tag {}",
                entry.tag
            )));
        }
        let total = usize::try_from(entry.count)
            .ok()
            .and_then(|n| n.checked_mul(bsize))
            .ok_or_else(|| Error::InvalidFormat(format!("tiff: tag {} holds {} values", entry.tag, entry.count)))?;
        if total <= entry.value_len as usize {
            return Ok(Cow::Borrowed(&entry.value_bytes[..total]));
        }
        self.source.range(self.value_offset(entry), total)
    }

    /// An entry holding an ICC profile, as a profile read when it is first
    /// asked for: a profile is large, and an open needs none of it.
    ///
    /// # Errors
    ///
    /// As [`TiffReader::entry_bytes`], and [`Error::InvalidFormat`] when the
    /// value lies past the end of the file.
    pub fn entry_profile(&self, entry: &Entry) -> Result<crate::IccProfile> {
        let total = usize::try_from(entry.count)
            .ok()
            .and_then(|n| n.checked_mul(entry.ty.byte_size()))
            .filter(|_| entry.ty.byte_size() != 0)
            .ok_or_else(|| Error::InvalidFormat(format!("tiff: tag {} holds {} values", entry.tag, entry.count)))?;
        if total <= entry.value_len as usize {
            return Ok(self.entry_bytes(entry)?.into());
        }
        let offset = self.value_offset(entry);
        if offset.checked_add(total as u64).is_none_or(|end| end > self.source.len()) {
            return Err(Error::InvalidFormat(format!("tiff: tag {} of {total} bytes at {offset} lies past the file's end", entry.tag)));
        }
        Ok(crate::IccProfile::stored(Arc::clone(&self.source), offset, total))
    }

    /// Where an entry's out-of-line value starts.
    fn value_offset(&self, entry: &Entry) -> u64 {
        match self.kind {
            TiffKind::Classic => u32_from(self.byte_order, &entry.value_bytes[..4]) as u64,
            TiffKind::Big => u64_from(self.byte_order, &entry.value_bytes[..8]),
        }
    }

    /// An unsigned integer array entry, such as `TileOffsets`, as a table
    /// that reads each value from the file when it is asked for. Values stored
    /// inline in the directory are held.
    ///
    /// # Errors
    ///
    /// As [`TiffReader::entry_u64`].
    pub fn entry_table(&self, entry: &Entry) -> Result<OffsetTable> {
        let width: u8 = match entry.ty {
            FieldType::Byte | FieldType::Undefined => 1,
            FieldType::Short => 2,
            FieldType::Long | FieldType::Ifd => 4,
            FieldType::Long8 | FieldType::Ifd8 => 8,
            t => {
                return Err(Error::UnsupportedFormat(format!(
                    "can't read tag {} ({:?}) as u64",
                    entry.tag, t
                )));
            }
        };
        let count = usize::try_from(entry.count)
            .map_err(|_| Error::InvalidFormat(format!("tag {} holds {} values", entry.tag, entry.count)))?;
        if count.saturating_mul(usize::from(width)) <= entry.value_len as usize {
            return Ok(OffsetTable::held(self.entry_u64(entry)?));
        }
        OffsetTable::in_source(&self.source, self.value_offset(entry), count, width, self.byte_order == ByteOrder::Big)
    }

    /// Read an entry's raw bytes, following the inline / out-of-line
    /// distinction transparently.
    ///
    /// Returns an owned `Vec<u8>`. The typed accessors borrow the bytes
    /// instead when they only iterate them, which skips the allocation.
    ///
    /// # Errors
    ///
    /// [`Error::UnsupportedFormat`] for a field type of unknown width, and
    /// [`Error::InvalidFormat`] for a count too large to measure in bytes.
    pub fn entry_bytes(&self, entry: &Entry) -> Result<Vec<u8>> {
        Ok(self.entry_bytes_view(entry)?.into_owned())
    }

    /// Read an entry as a `Vec<u32>`, widening shorter integer types.
    ///
    /// The 64-bit types `Long8` and `Ifd8` are narrowed, and a value past
    /// `u32::MAX` is an [`Error::InvalidFormat`]. Errors on entry types that
    /// can't be read as unsigned integers.
    pub fn entry_u32(&self, entry: &Entry) -> Result<Vec<u32>> {
        let bytes = self.entry_bytes_view(entry)?;
        let bytes: &[u8] = &bytes;
        let mut out = Vec::with_capacity(entry.count as usize);
        match entry.ty {
            FieldType::Byte | FieldType::Undefined => {
                out.extend(bytes.iter().map(|&b| b as u32));
            }
            FieldType::Short => {
                for c in bytes.as_chunks::<2>().0 {
                    out.push(u16_from(self.byte_order, c) as u32);
                }
            }
            FieldType::Long | FieldType::Ifd => {
                for c in bytes.as_chunks::<4>().0 {
                    out.push(u32_from(self.byte_order, c));
                }
            }
            FieldType::Long8 | FieldType::Ifd8 => {
                // BigTIFF commonly stores dimensions, strip offsets etc.
                // as Long8. We narrow back to u32 with a range check so
                // genuinely-huge values (>4 Gi pixels) can't silently
                // truncate.
                for c in bytes.as_chunks::<8>().0 {
                    let v = u64_from(self.byte_order, c);
                    if v > u32::MAX as u64 {
                        return Err(Error::InvalidFormat(format!(
                            "tag {} value {v} doesn't fit in u32",
                            entry.tag
                        )));
                    }
                    out.push(v as u32);
                }
            }
            t => {
                return Err(Error::UnsupportedFormat(format!(
                    "can't read tag {} ({:?}) as u32",
                    entry.tag, t
                )));
            }
        }
        Ok(out)
    }

    /// Read an entry as a `Vec<u64>`, widening shorter integer types
    /// (including 64-bit BigTIFF-only types `Long8` and `Ifd8`).
    pub fn entry_u64(&self, entry: &Entry) -> Result<Vec<u64>> {
        let bytes = self.entry_bytes_view(entry)?;
        let bytes: &[u8] = &bytes;
        let mut out = Vec::with_capacity(entry.count as usize);
        match entry.ty {
            FieldType::Byte | FieldType::Undefined => {
                out.extend(bytes.iter().map(|&b| b as u64));
            }
            FieldType::Short => {
                for c in bytes.as_chunks::<2>().0 {
                    out.push(u16_from(self.byte_order, c) as u64);
                }
            }
            FieldType::Long | FieldType::Ifd => {
                for c in bytes.as_chunks::<4>().0 {
                    out.push(u32_from(self.byte_order, c) as u64);
                }
            }
            FieldType::Long8 | FieldType::Ifd8 => {
                for c in bytes.as_chunks::<8>().0 {
                    out.push(u64_from(self.byte_order, c));
                }
            }
            t => {
                return Err(Error::UnsupportedFormat(format!(
                    "can't read tag {} ({:?}) as u64",
                    entry.tag, t
                )));
            }
        }
        Ok(out)
    }

    /// Read an `ASCII`-type entry as a `String`, stopping at the first
    /// NUL byte (TIFF ASCII strings are NUL-terminated).
    pub fn entry_ascii(&self, entry: &Entry) -> Result<String> {
        let bytes = self.entry_bytes_view(entry)?;
        let first = bytes.split(|&b| b == 0).next().unwrap_or(&[]);
        // The strict check reads plain text many bytes at a time.
        Ok(std::str::from_utf8(first).map_or_else(|_| String::from_utf8_lossy(first).into_owned(), str::to_owned))
    }

    /// The first `u32` of an entry, for the single-value case.
    ///
    /// Errors when the entry is empty.
    pub fn entry_scalar_u32(&self, entry: &Entry) -> Result<u32> {
        let bytes = self.entry_bytes_view(entry)?;
        let bytes: &[u8] = &bytes;
        let empty = || Error::Parse(format!("tag {} has no value", entry.tag));
        match entry.ty {
            FieldType::Byte | FieldType::Undefined => {
                bytes.first().map(|&b| u32::from(b)).ok_or_else(empty)
            }
            FieldType::Short => bytes
                .get(..2)
                .map(|c| u32::from(u16_from(self.byte_order, c)))
                .ok_or_else(empty),
            FieldType::Long | FieldType::Ifd => bytes
                .get(..4)
                .map(|c| u32_from(self.byte_order, c))
                .ok_or_else(empty),
            FieldType::Long8 | FieldType::Ifd8 => {
                let Some(c) = bytes.get(..8) else {
                    return Err(empty());
                };
                let v = u64_from(self.byte_order, c);
                u32::try_from(v).map_err(|_| {
                    Error::InvalidFormat(format!("tag {} value {v} doesn't fit in u32", entry.tag))
                })
            }
            t => Err(Error::UnsupportedFormat(format!(
                "can't read tag {} ({:?}) as u32",
                entry.tag, t
            ))),
        }
    }

    /// The first RATIONAL of an entry as a quotient.
    ///
    /// # Errors
    ///
    /// As [`TiffReader::entry_rational`].
    pub fn entry_rational_f64(&self, entry: &Entry) -> Result<f64> {
        let (num, den) = self.entry_rational(entry)?;
        Ok(f64::from(num) / f64::from(den))
    }

    /// A RATIONAL's numerator and denominator, the denominator never zero.
    ///
    /// # Errors
    ///
    /// [`Error::UnsupportedFormat`] for any type but RATIONAL, and
    /// [`Error::Parse`] for an entry with no value or a zero denominator.
    pub fn entry_rational(&self, entry: &Entry) -> Result<(u32, u32)> {
        if entry.ty != FieldType::Rational {
            return Err(Error::UnsupportedFormat(format!(
                "tag {} ({:?}) is not a RATIONAL",
                entry.tag, entry.ty
            )));
        }
        let bytes = self.entry_bytes_view(entry)?;
        if bytes.len() < 8 {
            return Err(Error::Parse(format!("tag {} rational truncated", entry.tag)));
        }
        let num = u32_from(self.byte_order, &bytes[..4]);
        let den = u32_from(self.byte_order, &bytes[4..8]);
        if den == 0 {
            return Err(Error::Parse(format!("tag {} rational /0", entry.tag)));
        }
        Ok((num, den))
    }
}

fn u16_from(order: ByteOrder, b: &[u8]) -> u16 {
    let a = [b[0], b[1]];
    match order {
        ByteOrder::Little => u16::from_le_bytes(a),
        ByteOrder::Big => u16::from_be_bytes(a),
    }
}

fn u32_from(order: ByteOrder, b: &[u8]) -> u32 {
    let a = [b[0], b[1], b[2], b[3]];
    match order {
        ByteOrder::Little => u32::from_le_bytes(a),
        ByteOrder::Big => u32::from_be_bytes(a),
    }
}

fn u64_from(order: ByteOrder, b: &[u8]) -> u64 {
    let a = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
    match order {
        ByteOrder::Little => u64::from_le_bytes(a),
        ByteOrder::Big => u64::from_be_bytes(a),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemSource;

    /// A little-endian classic TIFF with one IFD of the given
    /// `(tag, type, count, value)` entries, followed by `tail`, which is
    /// where out-of-line values go.
    fn classic(entries: &[(u16, u16, u32, u32)], tail: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"II");
        b.extend_from_slice(&42u16.to_le_bytes());
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for &(tag, ty, count, value) in entries {
            b.extend_from_slice(&tag.to_le_bytes());
            b.extend_from_slice(&ty.to_le_bytes());
            b.extend_from_slice(&count.to_le_bytes());
            b.extend_from_slice(&value.to_le_bytes());
        }
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(tail);
        b
    }

    /// Where the bytes after a classic IFD of `entries` entries start.
    fn tail_offset(entries: u32) -> u32 {
        8 + 2 + entries * 12 + 4
    }

    fn open(bytes: Vec<u8>) -> (TiffReader, Vec<Ifd>) {
        TiffReader::from_source(Arc::new(MemSource::new(bytes))).unwrap()
    }

    /// A little-endian classic TIFF with one IFD whose two entries are typed
    /// `IFD` (13). One is SubIFDs with its one offset held inline, and the
    /// other is a private tag whose two offsets are held out of line.
    fn classic_with_ifd_typed_entries() -> Vec<u8> {
        let mut tail = Vec::new();
        for v in [2000u32, 3000] {
            tail.extend_from_slice(&v.to_le_bytes());
        }
        // The IFD ends at 8 + 2 + 2 * 12 + 4 = 38, where the out-of-line values start.
        classic(&[(330, 13, 1, 1000), (65000, 13, 2, tail_offset(2))], &tail)
    }

    /// A BigTIFF whose one IFD declares more entries than a table of them
    /// can be measured in, and a classic TIFF whose one tag declares more
    /// values than its bytes can be.
    #[test]
    fn counts_too_large_to_measure_are_refused() {
        let mut big = Vec::new();
        big.extend_from_slice(b"II");
        big.extend_from_slice(&43u16.to_le_bytes());
        big.extend_from_slice(&8u16.to_le_bytes());
        big.extend_from_slice(&0u16.to_le_bytes());
        big.extend_from_slice(&16u64.to_le_bytes());
        // 2^64 / 20 entries and a few more: the table's length wraps to a
        // small number where it is not checked.
        big.extend_from_slice(&(u64::MAX / 20 + 2).to_le_bytes());
        big.resize(4096, 0);
        assert!(TiffReader::from_source(Arc::new(MemSource::new(big))).is_err());

        let (reader, ifds) = open(classic_with_ifd_typed_entries());
        let mut entry = ifds[0].get(65000).unwrap().clone();
        entry.ty = FieldType::Long8;
        entry.count = u64::MAX / 8 + 2;
        assert!(reader.entry_bytes(&entry).is_err());
    }

    #[test]
    fn ifd_typed_entries_read_as_four_byte_offsets() {
        let (reader, ifds) = open(classic_with_ifd_typed_entries());
        let inline = ifds[0].get(330).unwrap();
        assert_eq!(inline.ty, FieldType::Ifd);
        assert_eq!(reader.entry_u64(inline).unwrap(), vec![1000]);
        let out_of_line = ifds[0].get(65000).unwrap();
        assert_eq!(reader.entry_u64(out_of_line).unwrap(), vec![2000, 3000]);
        assert_eq!(reader.entry_u32(out_of_line).unwrap(), vec![2000, 3000]);
    }

    /// A lookup finds a tag wherever it sits in the directory, and the first
    /// in file order where a directory repeats one.
    #[test]
    fn a_lookup_returns_the_first_entry_in_file_order() {
        // SHORT entries, so each value is held inline and names its entry.
        let (reader, ifds) = open(classic(&[(300, 3, 1, 1), (256, 3, 1, 2), (257, 3, 1, 3)], &[]));
        let value = |e: Option<&Entry>| e.map(|e| reader.entry_scalar_u32(e).unwrap());
        assert_eq!(value(ifds[0].get(300)), Some(1));
        assert_eq!(value(ifds[0].get(256)), Some(2));
        assert_eq!(value(ifds[0].get(999)), None);

        let (reader, ifds) = open(classic(&[(256, 3, 1, 1), (256, 3, 1, 2), (256, 3, 1, 3)], &[]));
        let value = |e: Option<&Entry>| e.map(|e| reader.entry_scalar_u32(e).unwrap());
        assert_eq!(value(ifds[0].get(256)), Some(1));
    }

    /// `Long8` values narrow to `u32` while they fit, and are refused once
    /// one does not.
    #[test]
    fn long8_narrows_to_u32_with_a_range_check() {
        let mut tail = Vec::new();
        for v in [7u64, u64::from(u32::MAX), u64::from(u32::MAX) + 1] {
            tail.extend_from_slice(&v.to_le_bytes());
        }
        let at = tail_offset(2);
        let (reader, ifds) = open(classic(&[(256, 16, 2, at), (257, 16, 3, at)], &tail));
        assert_eq!(reader.entry_u32(ifds[0].get(256).unwrap()).unwrap(), vec![7, u32::MAX]);
        assert!(matches!(reader.entry_u32(ifds[0].get(257).unwrap()), Err(Error::InvalidFormat(_))));
        assert_eq!(reader.entry_u64(ifds[0].get(257).unwrap()).unwrap().len(), 3);
    }

    /// A RATIONAL reads as its first value, and a zero denominator or a
    /// signed rational is refused.
    #[test]
    fn a_rational_is_read_strictly() {
        let mut tail = Vec::new();
        for (num, den) in [(1u32, 4u32), (5, 0)] {
            tail.extend_from_slice(&num.to_le_bytes());
            tail.extend_from_slice(&den.to_le_bytes());
        }
        tail.extend_from_slice(&(-3i32).to_le_bytes());
        tail.extend_from_slice(&2i32.to_le_bytes());
        let at = tail_offset(3);
        let (reader, ifds) = open(classic(&[(282, 5, 2, at), (283, 5, 1, at + 8), (400, 10, 1, at + 16)], &tail));
        let (x, zero, signed) = (ifds[0].get(282).unwrap(), ifds[0].get(283).unwrap(), ifds[0].get(400).unwrap());

        assert_eq!(reader.entry_rational(x).unwrap(), (1, 4));
        assert_eq!(reader.entry_rational_f64(x).unwrap(), 0.25);
        assert!(matches!(reader.entry_rational(zero), Err(Error::Parse(_))));
        assert!(matches!(reader.entry_rational(signed), Err(Error::UnsupportedFormat(_))));
    }
}
