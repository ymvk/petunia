// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! TIFF parser specialised for NDPI.
//!
//! NDPI files are always little-endian classic TIFF, so this parser is leaner
//! than a general one in three ways.
//!
//! - No BigTIFF. The magic for it is rejected explicitly, so the narrowing is
//!   visible rather than accidental.
//! - Byte order is fixed to little-endian, and the big-endian marker is
//!   rejected.
//! - Strip offsets past 4 GiB are reconstructed. NDPI stores them as 32-bit
//!   values even for multi-gigabyte files, and
//!   [`TiffReader::reconstruct_offsets`] recovers the true 64-bit offsets by
//!   watching for monotonically decreasing wrapped values, before any payload
//!   read.

use std::borrow::Cow;
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use petunia_core::source::OffsetTable;
use petunia_core::{Error, Result};

use petunia_core::source::open_file;
use petunia_core::Source;

pub mod tags;

/// A level's `McuStarts`, the offset into its strip of each restart
/// interval's first entropy-coded byte, in frame order.
///
/// The entries stay in the file and are read at each lookup (see
/// [`OffsetTable`]). A strip past 4 GiB stores them as 32-bit values that
/// wrap, so the indices where an entry falls below the one before are found
/// once, and an entry's high bits count the wraps at or before it.
#[derive(Debug, Clone)]
pub struct McuStarts {
    raw: OffsetTable,
    wraps: Vec<usize>,
}

impl McuStarts {
    /// The table `raw` of a file `file_len` bytes long, with every wrap found
    /// and every entry checked as [`TiffReader::reconstruct_offsets`] checks.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] when an entry reaches past the file or falls
    /// below the one before once its wraps are counted.
    pub fn new(raw: OffsetTable, file_len: u64) -> Result<Self> {
        let mut wraps = Vec::new();
        let (mut high, mut last_raw, mut prev) = (0u64, 0u64, None::<u64>);
        for (i, r) in raw.iter().enumerate() {
            if i > 0 && r < last_raw {
                high = high.checked_add(1u64 << 32).ok_or_else(|| {
                    Error::InvalidFormat(format!("offset reconstruction overflowed at index {i}"))
                })?;
                wraps.push(i);
            }
            let recon = high + r;
            if recon >= file_len {
                return Err(Error::InvalidFormat(format!(
                    "reconstructed offset {recon} at index {i} past file end {file_len}"
                )));
            }
            if let Some(p) = prev
                && recon < p
            {
                return Err(Error::InvalidFormat(format!(
                    "reconstructed offsets not monotonic at index {i}: {recon} < {p}"
                )));
            }
            (prev, last_raw) = (Some(recon), r);
        }
        Ok(McuStarts { raw, wraps })
    }

    /// The number of entries.
    pub fn len(&self) -> usize {
        self.raw.len()
    }

    /// Whether the table has no entries.
    pub fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }

    /// Entry `i`, its wraps counted, or `None` past the end.
    pub fn get(&self, i: usize) -> Option<u64> {
        let high = self.wraps.partition_point(|&w| w <= i) as u64;
        Some(self.raw.get(i)? + (high << 32))
    }

    /// Entries `i .. i + n`, their wraps counted and read in one call, or
    /// `None` when they run past the end.
    pub fn range(&self, i: usize, n: usize) -> Option<Vec<u64>> {
        let mut values = self.raw.range(i, n)?;
        let mut high = self.wraps.partition_point(|&w| w <= i);
        for (k, v) in values.iter_mut().enumerate() {
            while self.wraps.get(high).is_some_and(|&w| w <= i + k) {
                high += 1;
            }
            *v += (high as u64) << 32;
        }
        Some(values)
    }

    /// Every entry, in order.
    pub fn to_vec(&self) -> Vec<u64> {
        self.range(0, self.len()).unwrap_or_default()
    }
}

impl petunia_codec::jpeg::Segments for McuStarts {
    fn count(&self) -> usize {
        self.len()
    }

    fn start(&self, i: usize) -> Option<u64> {
        self.get(i)
    }
}

/// A single IFD parsed into the fields the rest of the crate cares about.
///
/// The scan layer walks these to classify each IFD as a pyramid level or an
/// associated image, and to construct [`crate::Level`]s without touching raw
/// tag entries.
///
/// Every byte offset on this struct is the reconstructed 64-bit file
/// offset produced by [`TiffReader::reconstruct_offsets`]. Raw 32-bit
/// `LONG` values that wrapped past 4 GiB are already corrected.
#[derive(Debug, Clone)]
pub struct ParsedIfd {
    /// `ImageWidth` (tag 256).
    pub width: u32,
    /// `ImageLength` (tag 257).
    pub height: u32,
    /// `SamplesPerPixel` (tag 277).
    ///
    /// Defaults to `1` if absent.
    pub samples_per_pixel: u8,
    /// `BitsPerSample` (tag 258), one entry per sample.
    ///
    /// `[8]` / `[8,8,8]` in practice for NDPI. Defaults to `[8]` if absent.
    pub bits_per_sample: Vec<u8>,
    /// `Compression` (tag 259).
    ///
    /// `7` (JPEG) for NDPI pyramid levels, macro and map; `1` (uncompressed) in
    /// some label IFDs.
    pub compression: u16,
    /// `PhotometricInterpretation` (tag 262).
    ///
    /// Typically `6` (YCbCr) for NDPI JPEG IFDs, occasionally `2` (RGB) for
    /// uncompressed ones.
    pub photometric: u16,
    /// Reconstructed byte offsets of every strip in this IFD, in file order.
    ///
    /// NDPI levels normally have a single strip that spans the whole level;
    /// associated images follow the same pattern.
    pub strip_offsets: Vec<u64>,
    /// Byte length of each corresponding strip.
    ///
    /// Widened to `u64`; NDPI writes these as `LONG` or `LONG8` depending on
    /// whether a level's JPEG exceeds 4 GiB.
    pub strip_byte_counts: Vec<u64>,
    /// `McuStarts` (tag 65426) when present, giving the byte offset of each
    /// MCU row inside this IFD's first strip.
    ///
    /// Used for partial-region decode. Reconstructed within-array using the
    /// same monotonic-wrap logic as strip offsets.
    pub mcu_starts: Option<McuStarts>,
    /// `NDPI_SourceLens` (tag 65421).
    ///
    /// Positive values are pyramid levels at the given objective power (e.g.
    /// `20.0`); `-1.0` marks the macro image, `-2.0` the map / slide-overview.
    /// `None` when the IFD doesn't carry the tag (e.g. a standalone label).
    pub source_lens: Option<f64>,
    /// `XResolution` (tag 282), widened to `f64`.
    ///
    /// `None` when absent.
    pub x_resolution: Option<f64>,
    /// `YResolution` (tag 283), widened to `f64`.
    ///
    /// `None` when absent.
    pub y_resolution: Option<f64>,
    /// `ResolutionUnit` (tag 296).
    ///
    /// `1` none, `2` inch, `3` cm.
    pub resolution_unit: Option<u16>,
    /// `ImageDescription` (tag 270), when present.
    pub image_description: Option<String>,
    /// `NDPI_Version` (tag 65420), when present.
    ///
    /// Hamamatsu software version string, e.g. `"NDP.scan"`.
    pub ndpi_version: Option<String>,
    /// `NDPI_SlideLabel` (tag 65427), when present.
    pub ndpi_slide_label: Option<String>,
    /// `NDPI_Reference` (tag 65432), when present.
    pub ndpi_reference: Option<String>,
    /// `NDPI_AuthCode` (tag 65439), when present.
    pub ndpi_auth_code: Option<String>,
    /// `NDPI_ScannerSerialNumber` (tag 65440), when present.
    pub ndpi_scanner_serial: Option<String>,
    /// `NDPI_XOffsetFromSlideCenter` (tag 65422), nanometres.
    pub ndpi_x_offset_nm: Option<i64>,
    /// `NDPI_YOffsetFromSlideCenter` (tag 65423), nanometres.
    pub ndpi_y_offset_nm: Option<i64>,
    /// `NDPI_ZOffsetFromSlideCenter` (tag 65424), nanometres.
    pub ndpi_z_offset_nm: Option<i64>,
}

impl ParsedIfd {
    /// `true` when `SourceLens > 0`, meaning this IFD is a pyramid level.
    pub fn is_pyramid_level(&self) -> bool {
        matches!(self.source_lens, Some(v) if v > 0.0)
    }

    /// `true` when `SourceLens == -1.0`, meaning the macro image.
    pub fn is_macro(&self) -> bool {
        matches!(self.source_lens, Some(v) if (v + 1.0).abs() < 1e-6)
    }

    /// `true` when `SourceLens == -2.0`, meaning the map or overview image.
    pub fn is_map(&self) -> bool {
        matches!(self.source_lens, Some(v) if (v + 2.0).abs() < 1e-6)
    }
}

/// TIFF field type (tag 6 spec).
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
///
/// For inline entries (total-bytes <= 4) `value_bytes` holds the actual
/// data. For out-of-line entries `value_offset_abs` is the
/// *reconstructed* absolute file offset, already corrected for >4 GiB
/// wraparound using the parent IFD's high 32 bits at parse time.
///
/// `value_offset_alt_low` carries the alternative reconstruction where
/// the raw 32-bit offset is treated as an *absolute* low-4 GiB offset
/// (no high-bit OR). Needed for NDPI files where the IFD lives above
/// 4 GiB but some payloads (header-pool entries like `BITS_PER_SAMPLE`,
/// `XResolution`, short ASCII tags) sit in the low-4 GiB shared block.
/// `entry_bytes` falls back to this candidate when the primary read
/// produces bytes that fail a tag-type plausibility check. Equal to
/// `value_offset_abs` when no alt exists (IFDs below 4 GiB).
#[derive(Debug, Clone)]
pub struct Entry {
    pub tag: u16,
    pub ty: FieldType,
    pub count: u64,
    value_bytes: [u8; 4],
    value_len: u8,
    /// Primary absolute file offset for out-of-line value data.
    ///
    /// `0` when the entry is inline; real out-of-line offsets are always `> 0`
    /// (they can't point into the TIFF header).
    value_offset_abs: u64,
    /// Alternative low-4 GiB candidate for disambiguating >4 GiB NDPI offset
    /// reconstructions (see struct-level docstring).
    ///
    /// Equal to `value_offset_abs` when there is no alt.
    value_offset_alt_low: u64,
}

/// An IFD (Image File Directory), the list of tag entries describing one image
/// inside the TIFF file.
///
/// `offset` is the IFD's own absolute file offset, already 64-bit reconstructed
/// for a >4 GiB NDPI file. It is kept because per-IFD strip-offset
/// reconstruction needs it as the `diroff` argument to `fix_offset_ndpi`.
/// Without it, a single-strip IFD above 4 GiB cannot recover its strip's high
/// 32 bits from monotonicity alone.
#[derive(Debug, Clone, Default)]
pub struct Ifd {
    pub entries: Vec<Entry>,
    pub offset: u64,
}

impl Ifd {
    /// Look up an entry by tag number.
    ///
    /// Returns `None` if the IFD doesn't carry that tag.
    pub fn get(&self, tag: u16) -> Option<&Entry> {
        self.entries.iter().find(|e| e.tag == tag)
    }
}

/// Reader over an NDPI file, reached through a [`Source`].
///
/// Parses IFDs up front and offers typed accessors for pulling the values of
/// individual entries.
///
/// Always little-endian, always classic TIFF.
pub struct TiffReader {
    source: Arc<dyn Source>,
}

impl TiffReader {
    /// Convenience wrapper around [`open_file`] + [`TiffReader::from_source`].
    pub fn open<P: AsRef<Path>>(path: P) -> Result<(Self, Vec<Ifd>)> {
        let source: Arc<dyn Source> = open_file(path.as_ref())?;
        Self::from_source(source)
    }

    /// Parse the NDPI/TIFF header over an existing [`Source`] and
    /// walk every IFD, returning the reader and the list of IFDs in file
    /// order.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] for non-TIFF files, big-endian input, or
    /// BigTIFF input (NDPI is little-endian classic TIFF only).
    pub fn from_source(source: Arc<dyn Source>) -> Result<(Self, Vec<Ifd>)> {
        if source.len() < 8 {
            return Err(Error::InvalidFormat("file too short for tiff header".into()));
        }
        let data = source.range(0, 8)?;
        match &data[..2] {
            b"II" => {}
            b"MM" => {
                return Err(Error::InvalidFormat(
                    "big-endian TIFF - NDPI files are always little-endian".into(),
                ));
            }
            _ => return Err(Error::InvalidFormat("bad byte order marker".into())),
        }
        let magic = u16_le(&data[2..4]);
        match magic {
            42 => {}
            43 => {
                return Err(Error::InvalidFormat(
                    "BigTIFF (magic 43) - NDPI uses classic TIFF".into(),
                ));
            }
            m => return Err(Error::InvalidFormat(format!("bad tiff magic {m}"))),
        }
        let raw_first_ifd = u32_le(&data[4..8]) as u64;

        let reader = TiffReader { source };
        // In classic-TIFF-but-actually-big-NDPI files the first IFD
        // offset stored in the header has wrapped past 2^32 and needs
        // reconstruction too. Try increasing k * 2^32 offsets until we
        // find one that parses as a plausible IFD and lives inside the
        // file.
        let first_ifd = reader.find_first_ifd(raw_first_ifd)?;
        let ifds = reader.walk_ifds(first_ifd)?;
        Ok((reader, ifds))
    }

    /// Locate the first IFD by trying `raw + k * 2^32` for increasing `k`.
    ///
    /// NDPI writes IFDs at the *end* of the file, so the raw u32 stored in the
    /// header has wrapped for any file >= 4 GiB.
    ///
    /// The first candidate whose bytes parse as a structurally valid IFD wins.
    fn find_first_ifd(&self, raw: u64) -> Result<u64> {
        let file_len = self.file_len();
        // Entries pulled through `looks_like_ifd` are 2 + 12*N + 4 bytes;
        // the smallest possible IFD has one entry - 18 bytes.
        let min_ifd_bytes = 2u64 + 12 + 4;
        let mut high: u64 = 0;
        loop {
            let candidate = raw + high;
            if candidate + min_ifd_bytes > file_len {
                break;
            }
            if self.looks_like_ifd(candidate) {
                return Ok(candidate);
            }
            high = match high.checked_add(1u64 << 32) {
                Some(h) => h,
                None => break,
            };
        }
        Err(Error::InvalidFormat(format!(
            "first IFD not found near raw offset {raw} in a {file_len}-byte file"
        )))
    }

    /// Cheap structural check that reads the entry count, confirms the
    /// declared body fits in the file, and checks the first entry's tag number.
    fn looks_like_ifd(&self, offset: u64) -> bool {
        let Ok(header) = self.source.range(offset, 2) else {
            return false;
        };
        let entry_count = u16_le(&header) as u64;
        // A real NDPI IFD has at least a handful of entries (Width,
        // Length, Compression, ...) and rarely more than a few dozen.
        if entry_count == 0 || entry_count > 1024 {
            return false;
        }
        let body_len = entry_count as usize * 12 + 4;
        let Ok(body) = self.source.range(offset + 2, body_len) else {
            return false;
        };
        // First entry: tag must be a plausible value. NDPI uses tags
        // from 254..=65442; anything less than the smallest seen
        // (NewSubfileType = 254) is very unlikely in a real IFD.
        if body.len() < 4 {
            return false;
        }
        let first_tag = u16_le(&body[..2]);
        if first_tag == 0 {
            return false;
        }
        // Field type must be in the ISO-registered set.
        let first_ty = u16_le(&body[2..4]);
        (1..=18).contains(&first_ty)
    }

    /// Shared reference to the underlying byte source.
    pub fn source(&self) -> &Arc<dyn Source> {
        &self.source
    }

    /// Walk the IFD chain starting at `first`.
    ///
    /// Handles NDPI's 32-bit wraparound by tracking the running 64-bit high
    /// bits. Whenever the raw `next` field stored in an IFD is numerically
    /// smaller than the previous one, 2^32 is added to recover the true
    /// absolute offset.
    fn walk_ifds(&self, first: u64) -> Result<Vec<Ifd>> {
        let file_len = self.file_len();
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let mut high: u64 = first & !0xFFFF_FFFFu64;
        let mut last_raw: u64 = first & 0xFFFF_FFFF;
        let mut current = first;
        while current != 0 {
            if !seen.insert(current) {
                return Err(Error::InvalidFormat(format!(
                    "ifd loop at offset {current}"
                )));
            }
            if current + 6 > file_len {
                return Err(Error::InvalidFormat(format!(
                    "ifd offset {current} past file end {file_len}"
                )));
            }
            let (ifd, raw_next) = self.read_ifd(current, high)?;
            out.push(ifd);
            if raw_next == 0 {
                break;
            }
            if raw_next < last_raw {
                high = high.checked_add(1u64 << 32).ok_or_else(|| {
                    Error::InvalidFormat("ifd next-offset reconstruction overflowed".into())
                })?;
            }
            last_raw = raw_next;
            current = high + raw_next;
        }
        Ok(out)
    }

    /// Read one IFD at `offset`.
    ///
    /// `ifd_high` is the absolute high 32 bits of the IFD's own offset, and
    /// the same high bits apply to each entry's out-of-line value payload.
    /// NDPI writes tag payloads such as `ImageDescription`, `JPEGTables` and
    /// `McuStarts` in the same 4 GiB block as the IFD that references them.
    fn read_ifd(&self, offset: u64, ifd_high: u64) -> Result<(Ifd, u64)> {
        let header = self.source.range(offset, 2)?;
        let entry_count = u16_le(&header) as u64;
        let body_offset = offset + 2;
        let body_len = entry_count as usize * 12 + 4;
        let body = self.source.range(body_offset, body_len)?;

        let mut entries = Vec::with_capacity(entry_count as usize);
        for i in 0..entry_count as usize {
            let base = i * 12;
            let tag = u16_le(&body[base..base + 2]);
            let ty = FieldType::from_code(u16_le(&body[base + 2..base + 4]));
            let count = u32_le(&body[base + 4..base + 8]) as u64;
            let val_slice = &body[base + 8..base + 12];
            let mut vb = [0u8; 4];
            vb.copy_from_slice(val_slice);
            // Reconstructed absolute offset for an out-of-line payload:
            // merge the IFD's high 32 bits with the stored raw 32-bit
            // offset, falling back to the previous 4 GiB block when the
            // result would land past the IFD itself. See
            // `fix_offset_ndpi`. Only meaningful when total > 4; callers
            // gate on `total <= value_len` to decide inline vs
            // out-of-line.
            let raw_offset_u32 = u32_le(val_slice) as u64;
            let value_offset_abs = fix_offset_ndpi(offset, ifd_high | raw_offset_u32);
            // Low-4 GiB candidate: raw offset as absolute, no high-bit
            // OR. Meaningful only when `ifd_high != 0` (otherwise it
            // equals the primary). `entry_bytes` reaches for this when
            // the primary read's bytes look wrong for the tag type.
            let value_offset_alt_low = if ifd_high != 0 {
                raw_offset_u32
            } else {
                value_offset_abs
            };
            entries.push(Entry {
                tag,
                ty,
                count,
                value_bytes: vb,
                value_len: 4,
                value_offset_abs,
                value_offset_alt_low,
            });
        }

        let next_base = entry_count as usize * 12;
        let next = u32_le(&body[next_base..next_base + 4]) as u64;

        Ok((
            Ifd {
                entries,
                offset,
            },
            next,
        ))
    }

    /// Read `len` bytes at `offset` from the source.
    ///
    /// Useful for fetching strip data that lives out-of-line from the IFD.
    pub fn range(&self, offset: u64, len: usize) -> Result<Cow<'_, [u8]>> {
        self.source.range(offset, len)
    }

    /// Read an entry's raw bytes, following the inline / out-of-line
    /// distinction transparently.
    ///
    /// Allocates because inline values live in the `Entry` and can't be
    /// borrowed past it.
    ///
    /// Out-of-line payloads use the pre-reconstructed
    /// `entry.value_offset_abs`, computed at parse time via
    /// `fix_offset_ndpi` on the owning IFD's offset plus the raw
    /// stored u32.
    pub fn entry_bytes(&self, entry: &Entry) -> Result<Vec<u8>> {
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
            return Ok(entry.value_bytes[..total].to_vec());
        }
        // Primary candidate - the high-4 GiB reconstruction chosen by
        // `fix_offset_ndpi` at parse time. Correct for nearly every
        // NDPI tag including the strip-offset / strip-byte-count
        // arrays. If the primary read succeeds and its bytes look
        // plausible for this entry's TIFF type, we're done.
        let primary = self.source.range(entry.value_offset_abs, total);
        if let Ok(bytes) = &primary
            && bytes_plausible_for_tag(entry, bytes) {
                return Ok(bytes.to_vec());
            }
        // Alt candidate - raw 32-bit offset treated as absolute
        // low-4 GiB. Needed for IFDs that live above 4 GiB but point
        // at header-pool payloads (BITS_PER_SAMPLE, short ASCII, a
        // handful of RATIONAL tags) stored near the start of the
        // file. Only tried when it differs from the primary and the
        // primary's bytes failed the plausibility check.
        if entry.value_offset_alt_low != entry.value_offset_abs
            && let Ok(bytes) = self
                .source
                .range(entry.value_offset_alt_low, total)
                && bytes_plausible_for_tag(entry, &bytes) {
                    return Ok(bytes.into_owned());
                }
        // Both failed the plausibility check (or the alt was
        // out-of-bounds). Return the primary as the original behaviour
        // - downstream error messages stay the same in the common case
        // where nothing was actually broken.
        Ok(primary?.into_owned())
    }

    /// An unsigned integer array entry as a table that reads each value from
    /// the file when it is asked for, at the offset [`TiffReader::entry_bytes`]
    /// would read. That is the primary one, or the low alternative when only
    /// that one lies inside the file. Values stored inline are held.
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
        let total = count.saturating_mul(usize::from(width));
        if total <= entry.value_len as usize {
            return Ok(OffsetTable::held(self.entry_u64(entry)?));
        }
        // Integer arrays pass `bytes_plausible_for_tag` whatever they hold,
        // so the candidate is the first that fits in the file.
        let fits = |at: u64| at.checked_add(total as u64).is_some_and(|end| end <= self.source.len());
        let at = if !fits(entry.value_offset_abs) && fits(entry.value_offset_alt_low) {
            entry.value_offset_alt_low
        } else {
            entry.value_offset_abs
        };
        OffsetTable::in_source(&self.source, at, count, width, false)
    }

    /// Read an entry as a `Vec<u32>`, widening shorter integer types.
    pub fn entry_u32(&self, entry: &Entry) -> Result<Vec<u32>> {
        let bytes = self.entry_bytes(entry)?;
        let mut out = Vec::with_capacity(entry.count as usize);
        match entry.ty {
            FieldType::Byte | FieldType::Undefined => {
                out.extend(bytes.iter().map(|&b| b as u32));
            }
            FieldType::Short => {
                for c in bytes.as_chunks::<2>().0 {
                    out.push(u16_le(c) as u32);
                }
            }
            FieldType::Long | FieldType::Ifd => {
                for c in bytes.as_chunks::<4>().0 {
                    out.push(u32_le(c));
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

    /// Read an entry as a `Vec<u64>`, widening shorter integer types. That
    /// includes 64-bit `Long8` and `Ifd8`, since NDPI occasionally stores
    /// `McuStarts` and similar arrays as 64-bit even in classic TIFF.
    pub fn entry_u64(&self, entry: &Entry) -> Result<Vec<u64>> {
        let bytes = self.entry_bytes(entry)?;
        let mut out = Vec::with_capacity(entry.count as usize);
        match entry.ty {
            FieldType::Byte | FieldType::Undefined => {
                out.extend(bytes.iter().map(|&b| b as u64));
            }
            FieldType::Short => {
                for c in bytes.as_chunks::<2>().0 {
                    out.push(u16_le(c) as u64);
                }
            }
            FieldType::Long | FieldType::Ifd => {
                for c in bytes.as_chunks::<4>().0 {
                    out.push(u32_le(c) as u64);
                }
            }
            FieldType::Long8 | FieldType::Ifd8 => {
                for c in bytes.as_chunks::<8>().0 {
                    out.push(u64_le(c));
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
        let bytes = self.entry_bytes(entry)?;
        let first = bytes.split(|&b| b == 0).next().unwrap_or(&[]);
        Ok(String::from_utf8_lossy(first).into_owned())
    }

    /// The first `u32` of an entry, for the single-value case.
    pub fn entry_scalar_u32(&self, entry: &Entry) -> Result<u32> {
        self.entry_u32(entry)?
            .first()
            .copied()
            .ok_or_else(|| Error::Parse(format!("tag {} has no value", entry.tag)))
    }

    /// Read a `RATIONAL`, two `u32` numerator and denominator, as an `f64`.
    ///
    /// Used for `XResolution` / `YResolution`, which NDPI writes in
    /// pixels-per-`ResolutionUnit`.
    pub fn entry_rational_f64(&self, entry: &Entry) -> Result<f64> {
        if entry.ty != FieldType::Rational {
            return Err(Error::UnsupportedFormat(format!(
                "tag {} ({:?}) is not a RATIONAL",
                entry.tag, entry.ty
            )));
        }
        let bytes = self.entry_bytes(entry)?;
        if bytes.len() < 8 {
            return Err(Error::Parse(format!("tag {} rational truncated", entry.tag)));
        }
        let num = u32_le(&bytes[..4]) as f64;
        let den = u32_le(&bytes[4..8]) as f64;
        if den == 0.0 {
            return Err(Error::Parse(format!("tag {} rational /0", entry.tag)));
        }
        Ok(num / den)
    }

    /// Read an entry as `Vec<f64>`; widens `FLOAT` and `DOUBLE` cleanly and
    /// also accepts `RATIONAL` / `SRATIONAL` as num/denom pairs.
    pub fn entry_f64(&self, entry: &Entry) -> Result<Vec<f64>> {
        let bytes = self.entry_bytes(entry)?;
        let mut out = Vec::with_capacity(entry.count as usize);
        match entry.ty {
            FieldType::Float => {
                for c in bytes.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64);
                }
            }
            FieldType::Double => {
                for c in bytes.as_chunks::<8>().0 {
                    out.push(f64::from_le_bytes([
                        c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                    ]));
                }
            }
            FieldType::Rational => {
                for c in bytes.as_chunks::<8>().0 {
                    let n = u32_le(&c[..4]) as f64;
                    let d = u32_le(&c[4..8]) as f64;
                    out.push(if d == 0.0 { 0.0 } else { n / d });
                }
            }
            FieldType::SRational => {
                for c in bytes.as_chunks::<8>().0 {
                    let n = i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64;
                    let d = i32::from_le_bytes([c[4], c[5], c[6], c[7]]) as f64;
                    out.push(if d == 0.0 { 0.0 } else { n / d });
                }
            }
            t => {
                return Err(Error::UnsupportedFormat(format!(
                    "can't read tag {} ({:?}) as f64",
                    entry.tag, t
                )));
            }
        }
        Ok(out)
    }

    /// Size of the underlying source, used by [`Self::reconstruct_offsets`]
    /// to validate reconstructed offsets.
    pub fn file_len(&self) -> u64 {
        self.source.len()
    }

    /// Resolve a strip's absolute offset from its stored 32-bit form by
    /// testing each 4 GiB block and checking whether the bytes there begin a
    /// codestream.
    ///
    /// Returns `None` when the codec has no magic prefix to test, when
    /// nothing validates, or when two different blocks both validate. In every
    /// one of those cases the caller falls back to the positional guess in
    /// [`fix_offset_ndpi`], so this can only ever improve on it.
    fn resolve_strip_offset(
        &self,
        raw: u64,
        byte_count: u64,
        compression: u16,
        file_len: u64,
    ) -> Option<u64> {
        let magic = strip_magic(compression)?;
        let low = raw & 0xFFFF_FFFF;
        let mut found: Option<u64> = None;
        for block in 0.. {
            let cand = low.checked_add(block * (1u64 << 32))?;
            if cand >= file_len {
                break;
            }
            // The strip has to fit in the file alongside its declared length.
            if byte_count > 0 && cand.saturating_add(byte_count) > file_len {
                continue;
            }
            if self.source.range(cand, magic.len()).is_ok_and(|b| &*b == magic) {
                if found.is_some() {
                    // Two blocks both look like a codestream; no basis to choose.
                    return None;
                }
                found = Some(cand);
            }
        }
        found
    }

    /// Resolve a strip's length from its stored 32-bit form.
    ///
    /// `StripByteCounts` is a classic-TIFF LONG, so a strip past 4 GiB keeps
    /// only the low 32 bits of its length, exactly as its offset does. The
    /// offset is settled by looking for the codestream's *head* in each 4 GiB
    /// block, and the length is settled the same way by looking for its
    /// *tail*, which is the smallest lift by whole blocks that puts the strip's
    /// last bytes on the codec's trailer, inside the file. A JPEG strip's
    /// entropy data can never contain the trailer (`FF D9` is not a stuffed
    /// byte pair), so a candidate end in the middle of the stream cannot match
    /// by accident.
    ///
    /// Returns the stored value when the codec has no fixed trailer or no
    /// candidate matches, which is the pre-existing behaviour and is right for
    /// every strip under 4 GiB.
    fn resolve_strip_byte_count(
        &self,
        offset: u64,
        raw: u64,
        compression: u16,
        file_len: u64,
    ) -> u64 {
        let Some(trailer) = strip_trailer(compression) else {
            return raw;
        };
        let tail = trailer.len() as u64;
        for block in 0.. {
            let Some(count) = raw.checked_add(block * (1u64 << 32)) else {
                break;
            };
            let Some(end) = offset.checked_add(count) else {
                break;
            };
            if end > file_len {
                break;
            }
            if count >= tail
                && self
                    .source
                    .range(end - tail, trailer.len())
                    .is_ok_and(|b| &*b == trailer)
            {
                return count;
            }
        }
        raw
    }

    /// Parse every IFD into a [`ParsedIfd`], reconstructing strip offsets
    /// across the entire slide so 32-bit offsets that wrap past 4 GiB
    /// recover their true 64-bit values.
    ///
    /// NDPI writes strips to the file in IFD order, so concatenating each
    /// IFD's raw strip offsets into one sequence and running
    /// [`Self::reconstruct_offsets`] on the whole thing yields a valid
    /// globally-monotonic sequence. The results are then sliced back per
    /// IFD. `McuStarts` arrays are reconstructed independently inside each
    /// IFD because their monotonicity is within-array.
    ///
    /// # Errors
    ///
    /// Inherits [`Self::reconstruct_offsets`]'s errors for malformed input
    /// (non-monotonic strip chains, or reconstructed offsets past EOF).
    /// Missing `ImageWidth` / `ImageLength` produces [`Error::MissingField`].
    pub fn parse_ifds(&self, ifds: &[Ifd]) -> Result<Vec<ParsedIfd>> {
        let file_len = self.file_len();
        let mut raw_strip_offsets: Vec<u64> = Vec::new();
        let mut strip_count_per_ifd: Vec<usize> = Vec::with_capacity(ifds.len());
        let mut raw_byte_counts_per_ifd: Vec<Vec<u64>> = Vec::with_capacity(ifds.len());

        for ifd in ifds {
            let raw_offsets = match ifd.get(tags::STRIP_OFFSETS) {
                Some(e) => self.entry_u64(e)?,
                None => Vec::new(),
            };
            let counts = match ifd.get(tags::STRIP_BYTE_COUNTS) {
                Some(e) => self.entry_u64(e)?,
                None => Vec::new(),
            };
            if !raw_offsets.is_empty() && raw_offsets.len() != counts.len() {
                return Err(Error::InvalidFormat(format!(
                    "strip offset/count mismatch: {} offsets vs {} counts",
                    raw_offsets.len(),
                    counts.len()
                )));
            }
            // Recover each strip's high 32 bits. The stored value only carries
            // the low 32, so a strip in a file larger than 4 GiB is ambiguous
            // between `raw`, `raw + 2^32`, `raw + 2*2^32`, ...
            //
            // `fix_offset_ndpi` guesses by borrowing the owning IFD's high
            // bits. That holds for most levels, but not universally: NDPI
            // writes the base level's strip at the top of the file and its
            // IFDs at the end, so a base IFD above 4 GiB owns a strip in the
            // low block. The guess would then be exactly 2^32 too large.
            //
            // When the strip's codec has a fixed magic prefix we can settle it
            // outright: try each candidate and keep the one whose bytes
            // actually begin a codestream. Fall back to the guess when no
            // candidate can be validated (an unrecognised codec, say).
            let compression = ifd
                .get(tags::COMPRESSION)
                .map(|e| self.entry_scalar_u32(e))
                .transpose()?
                .unwrap_or(1) as u16;
            let lifted: Vec<u64> = if ifd.offset > 0 {
                raw_offsets
                    .iter()
                    .zip(counts.iter().copied().chain(std::iter::repeat(0)))
                    .map(|(&r, count)| {
                        let guess = fix_offset_ndpi(
                            ifd.offset,
                            (ifd.offset & !0xFFFF_FFFFu64) | (r & 0xFFFF_FFFFu64),
                        );
                        self.resolve_strip_offset(r, count, compression, file_len)
                            .unwrap_or(guess)
                    })
                    .collect()
            } else {
                raw_offsets
            };
            // Sanity: dropped-to-zero candidates past file_len at this
            // point are a real corruption, not a salvageable quirk.
            for &o in &lifted {
                if o >= file_len {
                    return Err(Error::InvalidFormat(format!(
                        "strip offset {o} (per-ifd reconstruction) past file end {file_len}"
                    )));
                }
            }
            strip_count_per_ifd.push(lifted.len());
            raw_byte_counts_per_ifd.push(counts);
            raw_strip_offsets.extend(lifted);
        }

        // Apply the cross-IFD monotonic-drop pass as a second-pass
        // safety net for files where the per-IFD lift wasn't enough
        // (shouldn't happen in practice, but keeps the original
        // >4 GiB recovery heuristic available for legacy fixtures).
        // Fast path: when the lifted offsets are already strictly
        // monotonic and inside the file, the reconstruct call would
        // be a no-op clone - skip the alloc.
        let reconstructed = if is_strictly_monotonic_in_bounds(&raw_strip_offsets, file_len) {
            raw_strip_offsets
        } else {
            self.reconstruct_offsets(&raw_strip_offsets)?
        };

        let mut out = Vec::with_capacity(ifds.len());
        let mut cursor = 0usize;
        for (idx, ifd) in ifds.iter().enumerate() {
            let count = strip_count_per_ifd[idx];
            let strip_offsets = reconstructed[cursor..cursor + count].to_vec();
            cursor += count;

            let compression = ifd
                .get(tags::COMPRESSION)
                .map(|e| self.entry_scalar_u32(e))
                .transpose()?
                .unwrap_or(1) as u16;

            // The byte count is as truncated as the offset was: a base strip
            // of 4.8 GB is stored as 0.5 GB, and every chunk past the first
            // half-gigabyte then reads as lying outside its own strip.
            let strip_byte_counts: Vec<u64> = raw_byte_counts_per_ifd[idx]
                .iter()
                .zip(strip_offsets.iter())
                .map(|(&raw, &offset)| {
                    self.resolve_strip_byte_count(offset, raw, compression, file_len)
                })
                .collect();

            let width = ifd
                .get(tags::IMAGE_WIDTH)
                .ok_or_else(|| Error::MissingField(format!("ifd {idx}: ImageWidth (256)")))
                .and_then(|e| self.entry_scalar_u32(e))?;
            let height = ifd
                .get(tags::IMAGE_LENGTH)
                .ok_or_else(|| Error::MissingField(format!("ifd {idx}: ImageLength (257)")))
                .and_then(|e| self.entry_scalar_u32(e))?;

            let samples_per_pixel = ifd
                .get(tags::SAMPLES_PER_PIXEL)
                .map(|e| self.entry_scalar_u32(e))
                .transpose()?
                .unwrap_or(1) as u8;

            let bits_per_sample = match ifd.get(tags::BITS_PER_SAMPLE) {
                Some(e) => self.entry_u32(e)?.into_iter().map(|v| v as u8).collect(),
                None => vec![8u8; samples_per_pixel as usize],
            };

            let photometric = ifd
                .get(tags::PHOTOMETRIC)
                .map(|e| self.entry_scalar_u32(e))
                .transpose()?
                .unwrap_or(2) as u16;

            // McuStarts arrays hold hundreds of thousands of entries on a
            // large level, so they stay in the file.
            let mcu_starts = match ifd.get(tags::NDPI_MCU_STARTS) {
                Some(e) => Some(McuStarts::new(self.entry_table(e)?, file_len)?),
                None => None,
            };

            let source_lens = match ifd.get(tags::NDPI_SOURCELENS) {
                Some(e) => self.entry_f64(e)?.first().copied(),
                None => None,
            };

            let x_resolution = match ifd.get(tags::X_RESOLUTION) {
                Some(e) => Some(self.entry_rational_f64(e)?),
                None => None,
            };
            let y_resolution = match ifd.get(tags::Y_RESOLUTION) {
                Some(e) => Some(self.entry_rational_f64(e)?),
                None => None,
            };
            let resolution_unit = match ifd.get(tags::RESOLUTION_UNIT) {
                Some(e) => Some(self.entry_scalar_u32(e)? as u16),
                None => None,
            };

            let image_description = match ifd.get(tags::IMAGE_DESCRIPTION) {
                Some(e) => Some(self.entry_ascii(e)?),
                None => None,
            };

            let ndpi_version = ascii_opt(self, ifd, tags::NDPI_VERSION)?;
            let ndpi_slide_label = ascii_opt(self, ifd, tags::NDPI_SLIDE_LABEL)?;
            let ndpi_reference = ascii_opt(self, ifd, tags::NDPI_REFERENCE)?;
            let ndpi_auth_code = ascii_opt(self, ifd, tags::NDPI_AUTH_CODE)?;
            let ndpi_scanner_serial = ascii_opt(self, ifd, tags::NDPI_SCANNER_SERIAL)?;
            let ndpi_x_offset_nm = signed_scalar_opt(self, ifd, tags::NDPI_X_OFFSET_FROM_CENTER)?;
            let ndpi_y_offset_nm = signed_scalar_opt(self, ifd, tags::NDPI_Y_OFFSET_FROM_CENTER)?;
            let ndpi_z_offset_nm = signed_scalar_opt(self, ifd, tags::NDPI_Z_OFFSET_FROM_CENTER)?;

            out.push(ParsedIfd {
                width,
                height,
                samples_per_pixel,
                bits_per_sample,
                compression,
                photometric,
                strip_offsets,
                strip_byte_counts,
                mcu_starts,
                source_lens,
                x_resolution,
                y_resolution,
                resolution_unit,
                image_description,
                ndpi_version,
                ndpi_slide_label,
                ndpi_reference,
                ndpi_auth_code,
                ndpi_scanner_serial,
                ndpi_x_offset_nm,
                ndpi_y_offset_nm,
                ndpi_z_offset_nm,
            });
        }

        Ok(out)
    }

    /// Reconstruct 64-bit strip/MCU offsets from NDPI's 32-bit `LONG`
    /// values by detecting wraparound.
    ///
    /// NDPI stores strip offsets as vanilla TIFF `LONG`s, but the true
    /// offsets can be `>= 2^32` in slides larger than 4 GiB. Hamamatsu
    /// writes strips in ascending file order, so a successive offset that
    /// appears to *decrease* is read as a 32-bit wrap and gains `2^32`. The
    /// reconstructed series is validated to be strictly
    /// monotonically non-decreasing and to fit inside the file.
    ///
    /// Returns `Error::InvalidFormat` on both invariants.
    pub fn reconstruct_offsets(&self, raw: &[u64]) -> Result<Vec<u64>> {
        let file_len = self.file_len();
        let mut out = Vec::with_capacity(raw.len());
        let mut high: u64 = 0;
        let mut last_raw: u64 = 0;
        for (i, &r) in raw.iter().enumerate() {
            if i > 0 && r < last_raw {
                high = high.checked_add(1u64 << 32).ok_or_else(|| {
                    Error::InvalidFormat(format!(
                        "offset reconstruction overflowed at index {i}"
                    ))
                })?;
            }
            let recon = high + r;
            if recon >= file_len {
                return Err(Error::InvalidFormat(format!(
                    "reconstructed offset {recon} at index {i} past file end {file_len}"
                )));
            }
            if let Some(&prev) = out.last()
                && recon < prev {
                    return Err(Error::InvalidFormat(format!(
                        "reconstructed offsets not monotonic at index {i}: {recon} < {prev}"
                    )));
                }
            out.push(recon);
            last_raw = r;
        }
        Ok(out)
    }
}

/// Quick monotonicity check used by `parse_ifds` to skip the second
/// `reconstruct_offsets` pass on modern NDPI files.
///
/// Returns true iff every offset is strictly greater than its predecessor and
/// every offset lies inside the file. When this returns true,
/// `reconstruct_offsets` would clone the input unchanged, so skipping it saves
/// an allocation across every strip-offset and per-level `mcu_starts` array,
/// and the latter can hold tens of thousands of entries each.
fn is_strictly_monotonic_in_bounds(offsets: &[u64], file_len: u64) -> bool {
    let mut prev: Option<u64> = None;
    for &o in offsets {
        if o >= file_len {
            return false;
        }
        if let Some(p) = prev
            && o <= p {
                return false;
            }
        prev = Some(o);
    }
    true
}

fn ascii_opt(reader: &TiffReader, ifd: &Ifd, tag: u16) -> Result<Option<String>> {
    match ifd.get(tag) {
        Some(e) => {
            let s = reader.entry_ascii(e)?;
            Ok(if s.is_empty() { None } else { Some(s) })
        }
        None => Ok(None),
    }
}

/// Read a single signed 32/64-bit integer from an IFD tag.
///
/// Used for the NDPI stage offset tags, which are documented as `SLONG` but
/// Hamamatsu has shipped them as `LONG` with a sign-bit convention in older
/// files.
fn signed_scalar_opt(reader: &TiffReader, ifd: &Ifd, tag: u16) -> Result<Option<i64>> {
    let Some(entry) = ifd.get(tag) else {
        return Ok(None);
    };
    let bytes = reader.entry_bytes(entry)?;
    let v = match entry.ty {
        FieldType::SLong | FieldType::Long => {
            if bytes.len() < 4 {
                return Ok(None);
            }
            i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as i64
        }
        FieldType::SShort | FieldType::Short => {
            if bytes.len() < 2 {
                return Ok(None);
            }
            i16::from_le_bytes([bytes[0], bytes[1]]) as i64
        }
        FieldType::SLong8 | FieldType::Long8 => {
            if bytes.len() < 8 {
                return Ok(None);
            }
            i64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ])
        }
        _ => return Ok(None),
    };
    Ok(Some(v))
}

/// The byte prefix every strip of a given compression must start with, or
/// `None` when the codec has no fixed magic to test.
///
/// This disambiguates a truncated strip offset. Only one 4 GiB block can hold
/// the real codestream, and it is the one that starts with these bytes.
fn strip_magic(compression: u16) -> Option<&'static [u8]> {
    match compression {
        // TechNote 2 JPEG: every NDPI strip is a complete JPEG stream, so it
        // opens with SOI.
        tags::COMP_JPEG => Some(&[0xFF, 0xD8]),
        _ => None,
    }
}

/// The byte suffix every strip of a given compression must end with, or `None`
/// when the codec has no fixed trailer.
///
/// The counterpart of [`strip_magic`] for settling a truncated strip *length*.
fn strip_trailer(compression: u16) -> Option<&'static [u8]> {
    match compression {
        // A complete JPEG stream closes with EOI.
        tags::COMP_JPEG => Some(&[0xFF, 0xD9]),
        _ => None,
    }
}

/// Reconstruct a 64-bit absolute file offset from the truncated 32-bit
/// form NDPI stores.
///
/// NDPI is a TIFF whose files routinely exceed 4 GiB, but whose IFD
/// entries keep classic TIFF's 32-bit `value_offset` field. Only the low
/// 32 bits of a payload offset survive, so the high bits must be
/// recovered from context. They come from the offset of the IFD that owns the
/// entry, on the assumption that an entry's payload lives in the same 4 GiB
/// block as its IFD. When that assumption would place the payload *after* its
/// own IFD, the payload must instead belong to the previous block, so the
/// result drops back by `2^32`. No writer emits a payload after its own IFD,
/// since payloads precede the IFD that references them.
///
/// The assumption is not universal. NDPI writes the base level's strip at the
/// top of the file and its IFDs at the end, so a base IFD sitting above 4 GiB
/// owns a strip in the low block and this guess lands exactly `2^32` too high.
/// Strip offsets therefore go through [`TiffReader::resolve_strip_offset`]
/// first, which settles the block by inspecting the bytes, and this function is
/// the fallback when that cannot decide.
///
/// The rule is one-sided. It cannot recover the case where the IFD lives above
/// 4 GiB but the payload sits in the low-4 GiB header pool, which real files
/// do. For that, each `Entry` carries an alternative candidate at
/// `value_offset_alt_low`, and `entry_bytes` chooses between the two through
/// `bytes_plausible_for_tag`.
fn fix_offset_ndpi(diroff: u64, reconstructed: u64) -> u64 {
    let mut result = (diroff & !0xFFFF_FFFFu64) | (reconstructed & 0xFFFF_FFFFu64);
    if result >= diroff {
        result = result.saturating_sub(1u64 << 32);
    }
    result
}

/// Lightweight plausibility check on an entry's bytes.
///
/// Returns `false` when the bytes clearly can't be the intended payload for
/// `entry.ty` (+ a handful of known tag-shape rules). Used in `entry_bytes` to
/// pick between the primary and low-4 GiB alt-candidate offsets on >4 GiB NDPI
/// files.
///
/// The check is conservative. Returning `true` means the bytes are not
/// obviously wrong rather than that they are the right ones. The primary
/// candidate is preferred when both pass, and the alternative is used only when
/// the primary fails.
fn bytes_plausible_for_tag(entry: &Entry, bytes: &[u8]) -> bool {
    match entry.ty {
        FieldType::Ascii => {
            // ASCII must terminate within `count` bytes with a NUL
            // and contain only printable / whitespace otherwise.
            let nul_pos = bytes.iter().position(|&b| b == 0);
            let prefix = match nul_pos {
                Some(p) => &bytes[..p],
                // ASCII-like buffer without a NUL but single-char
                // count=1 is still technically valid.
                None if entry.count <= 1 => bytes,
                None => return false,
            };
            prefix
                .iter()
                .all(|&b| (0x20..0x7f).contains(&b) || b == b'\t' || b == b'\r' || b == b'\n')
        }
        FieldType::Short | FieldType::SShort => match entry.tag {
            // BITS_PER_SAMPLE - no real histology TIFF has bit depths
            // outside 1..=64. Reject the candidate if any value is
            // outside that range.
            tags::BITS_PER_SAMPLE => bytes.as_chunks::<2>().0.iter().all(|c| {
                let v = u16_le(c);
                (1..=64).contains(&v)
            }),
            _ => true,
        },
        FieldType::Rational | FieldType::SRational => {
            // RATIONAL is a pair of u32s (numerator, denominator).
            // Denominator 0 is invalid - but on its own that rejects
            // essentially nothing, since random bytes have a
            // ~1-in-4-billion chance of a zero denominator. Eight bytes of
            // JPEG payload sail straight through.
            //
            // That mattered: on a >4 GiB NDPI whose IFD sits in the high
            // block, `fix_offset_ndpi` had added 4 GiB to XResolution's
            // *value* offset, so the read landed in the middle of the pixel
            // data. The garbage passed, the alt-low candidate below was never
            // tried, and the slide reported 15.7 um/px on X and 6382 um/px on
            // Y - for a 40x scan that is really 0.23. The real value was
            // sitting at the raw 32-bit offset all along, in the header pool
            // this function's alt path exists to reach.
            //
            // So for the resolution tags, check the value physically. They are
            // pixels-per-ResolutionUnit, and a whole-slide scanner's is bounded:
            // 10 um/px is ~1e3 pixels/cm, 0.01 um/px is ~1e6. Allowing 1e3..1e7
            // spans every real slide with room to spare while rejecting the
            // near-zero and near-random ratios that garbage produces.
            //
            // Tightening this cannot regress a working file: when *both*
            // candidates fail the check, `entry_bytes` returns the primary
            // regardless, which is exactly the old behaviour.
            let physical = matches!(entry.tag, tags::X_RESOLUTION | tags::Y_RESOLUTION);
            bytes.as_chunks::<8>().0.iter().all(|c| {
                let num = u32_le(&c[..4]);
                let denom = u32_le(&c[4..8]);
                if denom == 0 {
                    return false;
                }
                if !physical {
                    return true;
                }
                let v = num as f64 / denom as f64;
                (1.0e3..=1.0e7).contains(&v)
            })
        }
        _ => true,
    }
}

fn u16_le(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

fn u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn u64_le(b: &[u8]) -> u64 {
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

#[cfg(test)]
mod tests {
    use super::*;
    use petunia_core::MemSource;

    /// A little-endian classic TIFF with one IFD whose two entries are typed
    /// `IFD` (13). One is SubIFDs with its one offset held inline, and the
    /// other is a private tag whose two offsets are held out of line. The
    /// payload precedes the IFD, as NDPI lays its files out.
    fn classic_with_ifd_typed_entries() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"II");
        b.extend_from_slice(&42u16.to_le_bytes());
        b.extend_from_slice(&16u32.to_le_bytes());
        for v in [2000u32, 3000] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&2u16.to_le_bytes());
        for (tag, count, value) in [(330u16, 1u32, 1000u32), (65000, 2, 8)] {
            b.extend_from_slice(&tag.to_le_bytes());
            b.extend_from_slice(&13u16.to_le_bytes());
            b.extend_from_slice(&count.to_le_bytes());
            b.extend_from_slice(&value.to_le_bytes());
        }
        b.extend_from_slice(&0u32.to_le_bytes());
        b
    }

    #[test]
    fn ifd_typed_entries_read_as_four_byte_offsets() {
        let source = Arc::new(MemSource::new(classic_with_ifd_typed_entries()));
        let (reader, ifds) = TiffReader::from_source(source).unwrap();
        let inline = ifds[0].get(330).unwrap();
        assert_eq!(inline.ty, FieldType::Ifd);
        assert_eq!(reader.entry_u64(inline).unwrap(), vec![1000]);
        let out_of_line = ifds[0].get(65000).unwrap();
        assert_eq!(reader.entry_u64(out_of_line).unwrap(), vec![2000, 3000]);
        assert_eq!(reader.entry_u32(out_of_line).unwrap(), vec![2000, 3000]);
    }


    fn rational_entry(tag: u16, num: u32, den: u32) -> (Entry, Vec<u8>) {
        let e = Entry {
            tag,
            ty: FieldType::Rational,
            count: 1,
            value_bytes: [0; 4],
            value_len: 4,
            value_offset_abs: 0,
            value_offset_alt_low: 0,
        };
        let mut bytes = num.to_le_bytes().to_vec();
        bytes.extend_from_slice(&den.to_le_bytes());
        (e, bytes)
    }

    /// Regression guard for the >4 GiB fixture.
    ///
    /// `fix_offset_ndpi` can add 4 GiB to `XResolution`'s *value* offset, which
    /// lands the read inside the pixel data. A check that rejected only a zero
    /// denominator would accept that garbage, since eight bytes of JPEG payload
    /// virtually never trip it, and the alt-low candidate pointing at the
    /// correct value in the header pool would never be tried. The slide would
    /// report 15.7 um/px on X and 6382 um/px on Y for a 40x scan that is really
    /// 0.23.
    ///
    /// A resolution is pixels-per-unit and physically bounded. Garbage is not.
    #[test]
    fn resolution_rationals_reject_physically_impossible_values() {
        // The actual bytes read from the mis-fixed offset on test_004.
        let (e, bytes) = rational_entry(tags::X_RESOLUTION, 635, 1);
        assert!(!bytes_plausible_for_tag(&e, &bytes), "635 px/cm = 15.7 um/px is not a slide");
        let (e, bytes) = rational_entry(tags::Y_RESOLUTION, 47, 30);
        assert!(!bytes_plausible_for_tag(&e, &bytes), "1.57 px/cm = 6382 um/px is not a slide");

        // The real values, at the alt-low offset: ~0.23 um/px at 40x.
        let (e, bytes) = rational_entry(tags::X_RESOLUTION, 43429, 1);
        assert!(bytes_plausible_for_tag(&e, &bytes), "43429 px/cm = 0.23 um/px is a real 40x slide");
        let (e, bytes) = rational_entry(tags::Y_RESOLUTION, 43422, 1);
        assert!(bytes_plausible_for_tag(&e, &bytes));

        // A zero denominator is still rejected, and non-resolution RATIONALs are
        // still only checked for that - the physical bound is not theirs to meet.
        let (e, bytes) = rational_entry(tags::X_RESOLUTION, 43429, 0);
        assert!(!bytes_plausible_for_tag(&e, &bytes));
        let (e, bytes) = rational_entry(999, 1, 1);
        assert!(bytes_plausible_for_tag(&e, &bytes));
    }

    /// A source that reports a size and holds no bytes.
    ///
    /// `reconstruct_offsets` consults `file_len()` and nothing else, so the old
    /// version of this helper mapped 8 GiB of anonymous memory to supply a
    /// number; behind the `Source` trait it costs nothing.
    struct LenOnlySource(u64);

    impl Source for LenOnlySource {
        fn len(&self) -> u64 {
            self.0
        }

        fn range(&self, offset: u64, len: usize) -> Result<Cow<'_, [u8]>> {
            Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!("test source holds no bytes (asked {len} at {offset})"),
            )))
        }
    }

    fn reader_with_len(len: u64) -> TiffReader {
        TiffReader { source: Arc::new(LenOnlySource(len)) }
    }

    /// A source of a given length whose only bytes are a JPEG EOI at one
    /// position; everything else reads as zeros.
    struct TrailerSource {
        len: u64,
        eoi_at: u64,
    }

    impl Source for TrailerSource {
        fn len(&self) -> u64 {
            self.len
        }

        fn range(&self, offset: u64, len: usize) -> Result<Cow<'_, [u8]>> {
            let bytes: Vec<u8> = (0..len as u64)
                .map(|i| match (offset + i).checked_sub(self.eoi_at) {
                    Some(0) => 0xFF,
                    Some(1) => 0xD9,
                    _ => 0,
                })
                .collect();
            Ok(Cow::Owned(bytes))
        }
    }

    /// Regression guard for the >4 GiB fixture's base strip, whose 4.8 GB
    /// length is stored as 0.5 GB.
    ///
    /// Reads past the first half-gigabyte of the level failed with the chunk
    /// reported as lying outside the strip.
    #[test]
    fn strip_byte_count_is_lifted_to_the_block_whose_end_is_eoi() {
        let offset = 1_000u64;
        let raw = 506_102_801u64;
        let real = raw + (1u64 << 32);
        let r = TiffReader {
            source: Arc::new(TrailerSource { len: 7_000_000_000, eoi_at: offset + real - 2 }),
        };
        assert_eq!(
            r.resolve_strip_byte_count(offset, raw, tags::COMP_JPEG, 7_000_000_000),
            real
        );

        // A strip whose stored length already ends on EOI is left alone,
        // even though a later block would also fit in the file.
        let r = TiffReader {
            source: Arc::new(TrailerSource { len: 7_000_000_000, eoi_at: offset + raw - 2 }),
        };
        assert_eq!(r.resolve_strip_byte_count(offset, raw, tags::COMP_JPEG, 7_000_000_000), raw);

        // No candidate ends on EOI: the stored value stands.
        let r = TiffReader { source: Arc::new(TrailerSource { len: 7_000_000_000, eoi_at: 7 }) };
        assert_eq!(r.resolve_strip_byte_count(offset, raw, tags::COMP_JPEG, 7_000_000_000), raw);

        // A codec with no fixed trailer is never second-guessed.
        assert_eq!(r.resolve_strip_byte_count(offset, raw, 1, 7_000_000_000), raw);
    }

    #[test]
    fn offsets_monotonic_no_wrap() {
        let r = reader_with_len(1 << 33);
        let out = r
            .reconstruct_offsets(&[100, 2_000, 40_000, 800_000])
            .unwrap();
        assert_eq!(out, vec![100, 2_000, 40_000, 800_000]);
    }

    #[test]
    fn single_wrap_adds_four_gib() {
        let r = reader_with_len(1 << 33);
        // 3.5 GiB, then 3.9 GiB, then wrap to 0.1 GiB - true offset 4.1 GiB.
        let raw = &[
            3_500_000_000u64,
            3_900_000_000u64,
            100_000_000u64,
        ];
        let out = r.reconstruct_offsets(raw).unwrap();
        assert_eq!(out[0], 3_500_000_000);
        assert_eq!(out[1], 3_900_000_000);
        assert_eq!(out[2], (1u64 << 32) + 100_000_000);
        // Every reconstructed offset must lie below the 8 GiB mapped len.
        for &o in &out {
            assert!(o < r.file_len());
        }
    }

    #[test]
    fn detects_past_eof() {
        let r = reader_with_len(1_000);
        assert!(r.reconstruct_offsets(&[2_000]).is_err());
    }
}
