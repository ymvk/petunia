// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Frame addressing for DICOM WSI, covering which frame holds a given tile and
//! where that frame's bytes live.
//!
//! Two independent maps are kept apart.
//!
//! - [`FrameGrid`] answers *which frame index* holds the tile at
//!   `(col, row)` of focal plane `z` and optical path `path`.
//! - [`FrameTable`] answers *which bytes* frame `i` is made of, across
//!   however many SOP instances and encapsulation fragments it takes
//!   to store it.
//!
//! # Frame order
//!
//! A WSI instance's frames are a 4-D sequence over (column, row, focal plane,
//! optical path) rather than a 2-D tile grid. PS3.3 C.7.6.17.3 fixes the order
//! for `TILED_FULL`, with column varying fastest, then row, then depth from the
//! glass slide toward the coverslip, then optical path in the order of
//! `OpticalPathSequence (0048,0105)`, so
//!
//! ```text
//! frame = col + cols * row + z * (cols * rows)
//!             + path * focal_planes * (cols * rows)
//! ```
//!
//! Collapsing that to `row * cols + col` silently returns focal plane 0 of
//! optical path 0 for every request, rather than merely hiding the extra
//! planes. `TILED_SPARSE` is worse, because there the
//! frames carry their own coordinates and a `(col, row)`-only index
//! lets frames from different focal planes overwrite each other.
//!
//! # Fragments, and why the offset table is only a hint
//!
//! Encapsulated PixelData is a stream of `(FFFE,E000)` items. One item
//! per frame is the common case rather than a rule, per PS3.5 A.4. A frame may
//! span several fragments, and then the frame boundaries come from the basic
//! offset table. An open reads only that table. When it has one increasing
//! entry per frame, frames are placed by it and each frame's items are
//! checked when the frame is read, so the open walks none of the stream. Real
//! encoders routinely write the table empty or zero-filled, and then the
//! stream is walked once, on the threads of the first read of one of its
//! frames. The table is checked against the fragments rather than trusted, and
//! the fragment count against `NumberOfFrames` is the fallback.
//!
//! # Concatenation
//!
//! One image may also be split across several SOP instances sharing a
//! `ConcatenationUID (0020,9161)`, each carrying
//! `ConcatenationFrameOffsetNumber (0020,9228)`, the index its first
//! frame occupies in the combined sequence. [`FrameTable`] stitches
//! those parts back into one frame index space, so `FrameGrid` never
//! has to know how many files the image arrived in.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use petunia_core::Source;
use petunia_core::concurrency::shared_parallelism;
use petunia_core::source::{HeaderWalk, OffsetTable};

use crate::error::{Error, Result};
use crate::parser::{self, Dataset, ElementData, FrameRange};

// Per-frame functional groups and the sequences inside them.
const TAG_PER_FRAME_FUNCTIONAL_GROUPS: u32 = 0x5200_9230;
const TAG_PLANE_POSITION_SLIDE: u32 = 0x0048_021A;
const TAG_COLUMN_POSITION: u32 = 0x0048_021E;
const TAG_ROW_POSITION: u32 = 0x0048_021F;
const TAG_Z_OFFSET_IN_SLIDE: u32 = 0x0040_074A;
const TAG_OPTICAL_PATH_IDENTIFICATION: u32 = 0x0048_0207;
const TAG_OPTICAL_PATH_SEQUENCE: u32 = 0x0048_0105;
const TAG_OPTICAL_PATH_IDENTIFIER: u32 = 0x0048_0106;

/// One frame's fragments inside a part's fragment vector, spanning
/// `fragments[start .. start + count]`.
#[derive(Debug, Clone, Copy)]
struct FrameSpan {
    start: u32,
    count: u32,
}

/// The frame storage layout of one SOP instance.
#[derive(Debug)]
enum PartLayout {
    /// Encapsulated, holding a fragment stream and the frame-to-fragment map.
    Encapsulated {
        fragments: Vec<FrameRange>,
        frames: Vec<FrameSpan>,
    },
    /// Encapsulated, with each frame placed by the basic offset table, which
    /// is read where it lies. A frame's items are read and checked when the
    /// frame is, so an open walks none of the stream.
    Indexed {
        /// Frame `f`'s first item starts at `base + table[f]`.
        table: OffsetTable,
        base: u64,
    },
    /// Native, holding one contiguous blob cut into equal frames.
    Native {
        range: FrameRange,
        frame_size: usize,
    },
}

/// A part's layout, known at open or waiting on a walk of its fragment
/// stream.
enum Layout {
    Known(PartLayout),
    /// Encapsulated with no usable offset table, so the frames come from the
    /// fragment stream. The first frame read walks it, so an open, and a read
    /// of other levels, walks none of it.
    Unwalked {
        /// The basic offset table as the file has it, which the walk checks
        /// against the fragments it finds ([`resolve_fragments`]).
        table: Vec<u32>,
        /// The absolute offset of the first fragment item.
        base: usize,
        /// The part's file, when it is a local one, for the walk to map.
        path: Option<PathBuf>,
        /// Held while the stream is walked, so threads that read the part's
        /// first frames together walk it once.
        walking: Mutex<()>,
        /// The walked layout. A walk that fails stores nothing, and the next
        /// read walks again.
        walked: OnceLock<PartLayout>,
    },
}

/// One SOP instance's contribution to an image's frame sequence.
///
/// A non-concatenated image has exactly one part with `first_frame = 0`.
struct FramePart {
    source: Arc<dyn Source>,
    layout: Layout,
    /// Index this part's frame 0 occupies in the combined sequence
    /// (`ConcatenationFrameOffsetNumber`, 0 when not concatenated).
    first_frame: usize,
    n_frames: usize,
}

impl FramePart {
    /// The part's layout, walking its fragment stream first if no read has.
    fn layout(&self) -> Result<&PartLayout> {
        let (table, base, path, walking, walked) = match &self.layout {
            Layout::Known(layout) => return Ok(layout),
            Layout::Unwalked { table, base, path, walking, walked } => (table, *base, path, walking, walked),
        };
        if let Some(layout) = walked.get() {
            return Ok(layout);
        }
        let _walking = walking.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(layout) = walked.get() {
            return Ok(layout);
        }
        // A local file read through positioned reads gives up its item
        // headers one at a time, since copying the stream would read every
        // frame. Headers of small frames, close together, come through a
        // window of a memory map and the rest through positioned reads
        // ([`HeaderWalk`]). The threads of the read share the stream, since
        // none of them has anything else to do before the frames are placed.
        // In a walk over a level the threads that come later only wait. More
        // threads in their place made that walk no faster and took memory.
        let fragments = if self.source.is_local() && self.source.as_contiguous().is_none() {
            let (len, base) = (self.source.len(), base as u64);
            let reader = || {
                let mut headers = HeaderWalk::new(&*self.source, path.as_deref());
                move |at: u64, buf: &mut [u8]| headers.read_at(at, buf)
            };
            let search = |at: u64, buf: &mut [u8]| self.source.read_at(at, buf);
            let stride = len.saturating_sub(base) / self.n_frames.max(1) as u64;
            let threads = if HeaderWalk::splits(stride) { shared_parallelism() } else { 1 };
            parser::fragments_in_parts(len, base, self.n_frames, threads, reader, search)?
        } else {
            let at = base as u64;
            let stream = self.source.range(at, self.source.len().saturating_sub(at) as usize)?;
            parser::fragments_at(&stream, base)?
        };
        let frames = resolve_fragments(&fragments, table, base, self.n_frames)?;
        Ok(walked.get_or_init(|| PartLayout::Encapsulated { fragments, frames }))
    }

    /// Pass the bytes of local frame `local` to `f`, borrowing directly from a
    /// resident source or reusing thread-local scratch on file/remote sources
    /// and coalescing the item header + payload into one read for indexed frames.
    fn with_bytes<R>(&self, local: usize, f: impl FnOnce(&[u8]) -> Result<R>) -> Result<R> {
        match self.layout()? {
            PartLayout::Encapsulated { fragments, frames } => {
                let span = frames.get(local).ok_or(Error::OutOfBounds {
                    axis: "frame",
                    index: local as u32,
                    bound: frames.len() as u32,
                })?;
                let parts =
                    &fragments[span.start as usize..span.start as usize + span.count as usize];
                if let [only] = parts {
                    return self.with_range(only.offset, only.length, f);
                }
                let total: usize = parts.iter().map(|p| p.length).sum();
                let mut buf = Vec::with_capacity(total);
                for p in parts {
                    buf.extend_from_slice(&self.range(p.offset, p.length)?);
                }
                f(&buf)
            }
            PartLayout::Indexed { table, base } => self.with_indexed_bytes(table, *base, local, f),
            PartLayout::Native { range, frame_size } => {
                if local >= self.n_frames {
                    return Err(Error::OutOfBounds {
                        axis: "frame",
                        index: local as u32,
                        bound: self.n_frames as u32,
                    });
                }
                let offset = range.offset + local * *frame_size;
                self.with_range(offset, *frame_size, f)
            }
        }
    }

    fn with_indexed_bytes<R>(
        &self,
        table: &OffsetTable,
        base: u64,
        local: usize,
        f: impl FnOnce(&[u8]) -> Result<R>,
    ) -> Result<R> {
        let entry = |i: usize| {
            table.get(i).map(|o| base + o).ok_or(Error::OutOfBounds {
                axis: "frame",
                index: i as u32,
                bound: table.len() as u32,
            })
        };
        let start = entry(local)?;
        if local + 1 < self.n_frames {
            let next = entry(local + 1)?;
            if next < start.saturating_add(8) {
                return Err(Error::InvalidFormat(format!(
                    "DICOM: the offset table places frame {local} where no item fits"
                )));
            }
            let span_len = (next - start) as usize;
            return self.with_range(start as usize, span_len, |span| {
                let [g0, g1, e0, e1, l0, l1, l2, l3] = [
                    span[0], span[1], span[2], span[3], span[4], span[5], span[6], span[7],
                ];
                if (u16::from_le_bytes([g0, g1]), u16::from_le_bytes([e0, e1])) != (0xFFFE, 0xE000) {
                    return Err(Error::InvalidFormat(format!(
                        "DICOM: the offset table places frame {local} where no item starts"
                    )));
                }
                let len = u64::from(u32::from_le_bytes([l0, l1, l2, l3]));
                let value_end = start + 8 + len;
                if value_end == next {
                    return f(&span[8..8 + len as usize]);
                }
                if value_end > next {
                    return Err(Error::InvalidFormat(format!(
                        "DICOM: frame {local}'s item runs past the offset table's start of frame {}",
                        local + 1
                    )));
                }
                let fragments = parser::items_filling(span, start as usize)?;
                let joined = concat(span, start as usize, &fragments);
                f(&joined)
            });
        }
        let bytes = self.indexed_bytes(table, base, local)?;
        f(&bytes)
    }

    fn with_range<R>(&self, offset: usize, length: usize, f: impl FnOnce(&[u8]) -> Result<R>) -> Result<R> {
        let end = offset
            .checked_add(length)
            .ok_or_else(|| Error::InvalidFormat("DICOM: frame range arithmetic overflow".into()))?;
        if end as u64 > self.source.len() {
            return Err(Error::InvalidFormat(format!(
                "DICOM: frame byte range {offset}..{end} outside SOP"
            )));
        }
        petunia_core::source::with_range(&*self.source, offset as u64, length, f)
    }

    /// Bytes of this part's local frame `local`, borrowed from the
    /// source where the frame is one contiguous run and owned where it
    /// had to be reassembled from several fragments.
    fn bytes(&self, local: usize) -> Result<Cow<'_, [u8]>> {
        match self.layout()? {
            PartLayout::Encapsulated { fragments, frames } => {
                let span = frames.get(local).ok_or(Error::OutOfBounds {
                    axis: "frame",
                    index: local as u32,
                    bound: frames.len() as u32,
                })?;
                let parts =
                    &fragments[span.start as usize..span.start as usize + span.count as usize];
                if let [only] = parts {
                    return self.range(only.offset, only.length);
                }
                // Multi-fragment frame: the codestream is the
                // concatenation, so it has to be materialised.
                let total: usize = parts.iter().map(|f| f.length).sum();
                let mut buf = Vec::with_capacity(total);
                for f in parts {
                    buf.extend_from_slice(&self.range(f.offset, f.length)?);
                }
                Ok(Cow::Owned(buf))
            }
            PartLayout::Indexed { table, base } => self.indexed_bytes(table, *base, local),
            PartLayout::Native { range, frame_size } => {
                if local >= self.n_frames {
                    return Err(Error::OutOfBounds {
                        axis: "frame",
                        index: local as u32,
                        bound: self.n_frames as u32,
                    });
                }
                let offset = range.offset + local * *frame_size;
                self.range(offset, *frame_size)
            }
        }
    }

    /// Frame `local` of an [`PartLayout::Indexed`] part. It is the items from
    /// its offset-table entry up to the next frame's, or, for the last frame,
    /// up to the item stream's end.
    fn indexed_bytes(&self, table: &OffsetTable, base: u64, local: usize) -> Result<Cow<'_, [u8]>> {
        let entry = |i: usize| {
            table.get(i).map(|o| base + o).ok_or(Error::OutOfBounds {
                axis: "frame",
                index: i as u32,
                bound: table.len() as u32,
            })
        };
        let start = entry(local)?;
        let len = self.item_len(start)?.ok_or_else(|| {
            Error::InvalidFormat(format!("DICOM: the offset table places frame {local} where no item starts"))
        })?;
        let value_end = start + 8 + len;
        if local + 1 < self.n_frames {
            let next = entry(local + 1)?;
            if value_end == next {
                return self.range(start as usize + 8, len as usize);
            }
            if value_end > next {
                return Err(Error::InvalidFormat(format!(
                    "DICOM: frame {local}'s item runs past the offset table's start of frame {}",
                    local + 1
                )));
            }
            // Several fragments make this frame: they are the items that
            // tile the span up to the next frame.
            let span = self.range(start as usize, (next - start) as usize)?;
            let fragments = parser::items_filling(&span, start as usize)?;
            return Ok(Cow::Owned(concat(&span, start as usize, &fragments)));
        }
        // The last frame runs until something other than an item follows.
        let mut fragments = vec![FrameRange { offset: start as usize + 8, length: len as usize }];
        let mut at = value_end;
        while let Some(len) = self.item_len(at)? {
            fragments.push(FrameRange { offset: at as usize + 8, length: len as usize });
            at += 8 + len;
        }
        if let [only] = fragments[..] {
            return self.range(only.offset, only.length);
        }
        let mut buf = Vec::with_capacity(fragments.iter().map(|f| f.length).sum());
        for f in &fragments {
            buf.extend_from_slice(&self.range(f.offset, f.length)?);
        }
        Ok(Cow::Owned(buf))
    }

    /// The value length of the item whose tag is at `at`, or `None` when
    /// something other than an item is there, or nothing is.
    fn item_len(&self, at: u64) -> Result<Option<u64>> {
        if at.saturating_add(8) > self.source.len() {
            return Ok(None);
        }
        let mut head = [0u8; 8];
        self.source.read_at(at, &mut head)?;
        let [g0, g1, e0, e1, l0, l1, l2, l3] = head;
        if (u16::from_le_bytes([g0, g1]), u16::from_le_bytes([e0, e1])) != (0xFFFE, 0xE000) {
            return Ok(None);
        }
        let len = u64::from(u32::from_le_bytes([l0, l1, l2, l3]));
        if at + 8 + len > self.source.len() {
            return Err(Error::InvalidFormat(format!("DICOM: the item at {at} runs past the end of its SOP")));
        }
        Ok(Some(len))
    }

    fn range(&self, offset: usize, length: usize) -> Result<Cow<'_, [u8]>> {
        let end = offset
            .checked_add(length)
            .ok_or_else(|| Error::InvalidFormat("DICOM: frame range arithmetic overflow".into()))?;
        if end as u64 > self.source.len() {
            return Err(Error::InvalidFormat(format!(
                "DICOM: frame byte range {offset}..{end} outside SOP"
            )));
        }
        self.source.range(offset as u64, length)
    }
}

/// The frame byte-range table of one image, spanning every SOP
/// instance of a concatenation.
pub struct FrameTable {
    /// Sorted by `first_frame`, covering `0..total` without gaps.
    parts: Vec<FramePart>,
    total: usize,
}

/// One instance's frames, as handed to [`FrameTable::build`].
pub struct PartSpec<'a> {
    pub source: Arc<dyn Source>,
    /// The instance's file, when it is a local one.
    pub path: Option<PathBuf>,
    /// This instance's `PixelData` element data.
    pub pixel_data: &'a ElementData,
    /// Index this instance's frame 0 occupies in the combined sequence.
    pub first_frame: usize,
    /// The instance's `NumberOfFrames`, which is what decides how the
    /// fragment stream's items group into frames.
    pub n_frames: usize,
    /// Bytes per frame, for native (unencapsulated) PixelData only.
    pub frame_size: usize,
}

impl FrameTable {
    /// Build the table for one image from its parts.
    pub fn build(parts: Vec<PartSpec<'_>>) -> Result<Self> {
        let mut built = Vec::with_capacity(parts.len());
        for PartSpec {
            source,
            path,
            pixel_data,
            first_frame,
            n_frames,
            frame_size,
        } in parts
        {
            let layout = 'layout: { match pixel_data {
                ElementData::Encapsulated {
                    fragments,
                    basic_offset_table,
                    fragments_base,
                } => {
                    let Some(fragments) = fragments else {
                        if let Some(table) = offset_table(&source, basic_offset_table, *fragments_base, n_frames)? {
                            break 'layout Layout::Known(PartLayout::Indexed { table, base: *fragments_base as u64 });
                        }
                        break 'layout Layout::Unwalked {
                            table: basic_offset_table.clone(),
                            base: *fragments_base,
                            path,
                            walking: Mutex::new(()),
                            walked: OnceLock::new(),
                        };
                    };
                    let frames = resolve_fragments(
                        fragments,
                        basic_offset_table,
                        *fragments_base,
                        n_frames,
                    )?;
                    Layout::Known(PartLayout::Encapsulated {
                        fragments: fragments.clone(),
                        frames,
                    })
                }
                ElementData::Native(range) => {
                    // Frames of more bytes together than a number holds are
                    // more than any element holds.
                    let needed = frame_size.checked_mul(n_frames);
                    if frame_size > 0 && needed.is_none_or(|needed| range.length < needed) {
                        return Err(Error::InvalidFormat(format!(
                            "DICOM: native PixelData {} bytes < {} frames * {} \
                             bytes/frame",
                            range.length, n_frames, frame_size
                        )));
                    }
                    Layout::Known(PartLayout::Native {
                        range: *range,
                        frame_size,
                    })
                }
                _ => {
                    return Err(Error::UnsupportedFormat(
                        "DICOM: PixelData is neither encapsulated nor native".into(),
                    ));
                }
            } };
            built.push(FramePart {
                source,
                layout,
                first_frame,
                n_frames,
            });
        }

        built.sort_by_key(|p| p.first_frame);
        // Concatenation parts must tile the frame index space exactly.
        // A gap would read the wrong tile; an overlap means two
        // instances claim the same frames, and neither is recoverable
        // by guessing.
        let mut expected = 0usize;
        for part in &built {
            if part.first_frame != expected {
                return Err(Error::InvalidFormat(format!(
                    "DICOM concatenation: part starts at frame {} but {} frames \
                     have been accounted for; the parts do not tile the frame \
                     sequence (missing or duplicated instance?)",
                    part.first_frame, expected
                )));
            }
            expected += part.n_frames;
        }
        Ok(Self {
            parts: built,
            total: expected,
        })
    }

    /// Total number of frames across every part.
    pub fn total_frames(&self) -> usize {
        self.total
    }

    /// Bytes of frame `idx` in the combined sequence.
    pub fn bytes(&self, idx: usize) -> Result<Cow<'_, [u8]>> {
        let part = self.part_for(idx)?;
        part.bytes(idx - part.first_frame)
    }

    /// Pass the bytes of frame `idx` to `f` using zero-copy borrowing on
    /// resident sources and thread-local scratch on file/remote sources.
    pub fn with_bytes<R>(&self, idx: usize, f: impl FnOnce(&[u8]) -> Result<R>) -> Result<R> {
        let part = self.part_for(idx)?;
        part.with_bytes(idx - part.first_frame, f)
    }

    /// Walk the fragment streams that place `frames`, those that no read has
    /// walked yet.
    ///
    /// A read of several frames calls it before it hands them out. The threads
    /// that take one would otherwise sleep while the first of them walks, and
    /// then start to decode on processors that have slowed down meanwhile.
    ///
    /// # Errors
    ///
    /// The error [`FrameTable::with_bytes`] gives for the first frame that
    /// cannot be placed.
    pub fn place(&self, frames: impl IntoIterator<Item = usize>) -> Result<()> {
        for idx in frames {
            self.part_for(idx)?.layout()?;
        }
        Ok(())
    }

    fn part_for(&self, idx: usize) -> Result<&FramePart> {
        let at = self.parts.partition_point(|p| p.first_frame <= idx);
        at.checked_sub(1)
            .and_then(|i| self.parts.get(i))
            .filter(|p| idx < p.first_frame + p.n_frames)
            .ok_or(Error::OutOfBounds {
                axis: "frame",
                index: idx as u32,
                bound: self.total as u32,
            })
    }
}

/// The basic offset table of a part, read where it lies, when it places
/// every frame. That takes one entry per frame, the first 0 and each later one
/// larger, all inside the file. `None` sends the part to the fragment walk.
fn offset_table(source: &Arc<dyn Source>, table: &[u32], base: usize, n_frames: usize) -> Result<Option<OffsetTable>> {
    let usable = n_frames > 0
        && table.len() == n_frames
        && table[0] == 0
        && table.windows(2).all(|w| w[0] < w[1])
        && (base as u64).saturating_add(u64::from(table[n_frames - 1])) < source.len();
    if !usable {
        return Ok(None);
    }
    // The table's value ends where the first fragment item begins, and is read
    // there only when its item holds exactly the entries.
    let len = 4 * n_frames as u64;
    let Some(at) = (base as u64).checked_sub(len + 8) else {
        return Ok(None);
    };
    let mut head = [0u8; 8];
    source.read_at(at, &mut head)?;
    let [g0, g1, e0, e1, l0, l1, l2, l3] = head;
    let item = (u16::from_le_bytes([g0, g1]), u16::from_le_bytes([e0, e1])) == (0xFFFE, 0xE000);
    if !item || u64::from(u32::from_le_bytes([l0, l1, l2, l3])) != len {
        return Ok(None);
    }
    Ok(Some(OffsetTable::in_source(source, at + 8, n_frames, 4, false)?))
}

/// The values of `fragments`, which lie in `span`, a buffer starting at
/// absolute offset `start`, joined into one.
fn concat(span: &[u8], start: usize, fragments: &[FrameRange]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(fragments.iter().map(|f| f.length).sum());
    for f in fragments {
        buf.extend_from_slice(&span[f.offset - start..f.offset - start + f.length]);
    }
    buf
}

/// Group an encapsulated fragment stream into frames.
///
/// Three cases are tried, in the order they are trusted.
///
/// 1. `fragments.len() == n_frames` gives one fragment per frame. This is what
///    every fixture in the tree does, and it needs no offset table at all.
/// 2. A usable basic offset table has `n_frames` entries whose offsets match
///    real fragment boundaries. The match is *checked*, and a table that points
///    into the middle of a fragment is treated as absent, because a
///    plausible-but-wrong table would slice codestreams at arbitrary bytes.
/// 3. `n_frames == 1` puts every fragment in the single frame.
///
/// Several frames across several fragments with no usable table is refused
/// rather than guessed, because the fragment-to-frame assignment is not
/// recoverable from the stream without decoding it.
fn resolve_fragments(
    fragments: &[FrameRange],
    basic_offset_table: &[u32],
    fragments_base: usize,
    n_frames: usize,
) -> Result<Vec<FrameSpan>> {
    if n_frames == 0 {
        return Ok(Vec::new());
    }
    if fragments.len() == n_frames {
        return Ok((0..n_frames)
            .map(|i| FrameSpan {
                start: i as u32,
                count: 1,
            })
            .collect());
    }
    if fragments.is_empty() {
        return Err(Error::InvalidFormat(format!(
            "DICOM: encapsulated PixelData has no fragments but declares \
             {n_frames} frames"
        )));
    }

    // A fragment's item *tag* starts 8 bytes before its value: 4 for
    // the (FFFE,E000) tag and 4 for the length. The offset table
    // counts tags, so that is what the entries are matched against.
    if basic_offset_table.len() == n_frames {
        let starts: HashMap<u64, u32> = fragments
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let tag = f.offset.saturating_sub(8).saturating_sub(fragments_base);
                (tag as u64, i as u32)
            })
            .collect();
        let mut resolved = Vec::with_capacity(n_frames);
        let mut ok = true;
        for &entry in basic_offset_table {
            // Each entry names the first fragment of one frame; that
            // frame then runs up to the next entry's fragment, or to
            // the end of the stream.
            match starts.get(&(entry as u64)) {
                Some(&start) => resolved.push(start),
                None => {
                    ok = false;
                    break;
                }
            }
        }
        // Entries must be strictly increasing, or the spans below would
        // be empty or inverted.
        if ok && resolved.windows(2).all(|w| w[0] < w[1]) {
            let mut spans = Vec::with_capacity(n_frames);
            for (i, &start) in resolved.iter().enumerate() {
                let end = resolved
                    .get(i + 1)
                    .copied()
                    .unwrap_or(fragments.len() as u32);
                spans.push(FrameSpan {
                    start,
                    count: end - start,
                });
            }
            return Ok(spans);
        }
    }

    if n_frames == 1 {
        return Ok(vec![FrameSpan {
            start: 0,
            count: fragments.len() as u32,
        }]);
    }

    Err(Error::UnsupportedFormat(format!(
        "DICOM: {} encapsulated fragments for {n_frames} frames, and the basic \
         offset table is {} - the fragment-to-frame split cannot be recovered \
         without decoding the codestreams",
        fragments.len(),
        if basic_offset_table.is_empty() {
            "absent".to_string()
        } else {
            format!(
                "{} entries that do not line up with fragment starts",
                basic_offset_table.len()
            )
        }
    )))
}

/// The frame index for a given `(col, row, z, path)` tile.
#[derive(Debug)]
pub struct FrameGrid {
    cols: u32,
    rows: u32,
    focal_planes: u32,
    optical_paths: u32,
    /// The explicit `(col, row, z, path)` map, for `TILED_SPARSE` only.
    ///
    /// `TILED_FULL` computes the index instead.
    sparse: Option<HashMap<(u32, u32, u32, u32), usize>>,
}

impl FrameGrid {
    /// A `TILED_FULL` grid, whose frame index is computed.
    pub fn tiled_full(cols: u32, rows: u32, focal_planes: u32, optical_paths: u32) -> Self {
        Self {
            cols,
            rows,
            focal_planes: focal_planes.max(1),
            optical_paths: optical_paths.max(1),
            sparse: None,
        }
    }

    /// A `TILED_SPARSE` grid built from the per-frame functional groups.
    pub fn tiled_sparse(cols: u32, rows: u32, index: SparseIndex) -> Self {
        Self {
            cols,
            rows,
            focal_planes: index.focal_planes.max(1),
            optical_paths: index.optical_paths.max(1),
            sparse: Some(index.map),
        }
    }

    pub fn focal_planes(&self) -> u32 {
        self.focal_planes
    }

    pub fn optical_paths(&self) -> u32 {
        self.optical_paths
    }

    /// Frame index for one tile, or `None` when the tile is absent, which
    /// only `TILED_SPARSE` can be and which means "blank" rather than
    /// "error".
    ///
    /// Callers are expected to have range-checked `col` / `row` against
    /// the level's tile grid and `z` / `path` against the axis extents.
    pub fn frame_index(&self, col: u32, row: u32, z: u32, path: u32) -> Option<usize> {
        match &self.sparse {
            Some(map) => map.get(&(col, row, z, path)).copied(),
            None => {
                // PS3.3 C.7.6.17.3: column fastest, then row, then focal
                // plane, then optical path.
                let area = (self.cols as usize) * (self.rows as usize);
                let tile = (row as usize) * (self.cols as usize) + col as usize;
                let plane = (path as usize) * (self.focal_planes as usize) + z as usize;
                Some(plane * area + tile)
            }
        }
    }

    /// Frames this grid addresses, for the open-time check against
    /// `NumberOfFrames`.
    ///
    /// `None` for a sparse grid, where the frame count is whatever the
    /// per-frame groups enumerate.
    pub fn addressed_frames(&self) -> Option<usize> {
        self.sparse.is_none().then(|| {
            (self.cols as usize)
                * (self.rows as usize)
                * (self.focal_planes as usize)
                * (self.optical_paths as usize)
        })
    }
}

/// The `(col, row, z, path) -> frame` map recovered from a
/// `TILED_SPARSE` instance's per-frame functional groups, plus the
/// focal-plane and optical-path counts those frames imply.
pub struct SparseIndex {
    pub map: HashMap<(u32, u32, u32, u32), usize>,
    pub focal_planes: u32,
    pub optical_paths: u32,
}

/// One frame's coordinates as read out of its functional group.
struct SparseFrameCoords {
    col: u32,
    row: u32,
    /// `ZOffsetInSlideCoordinateSystem` in nanometres.
    ///
    /// The attribute is a decimal string of micrometres; frames of one focal
    /// plane repeat the same value, so it is quantised to an integer to be
    /// usable as a map key at all.
    z_nm: i64,
    path: String,
}

/// Walk `(5200,9230) PerFrameFunctionalGroupsSequence` of every part of
/// an image and build the sparse tile index.
///
/// `parts` pairs each instance's dataset with the frame offset its
/// frames occupy in the combined sequence, so a concatenated sparse
/// image indexes into one frame space.
///
/// Focal planes are *derived* here rather than read from
/// `TotalPixelMatrixFocalPlanes`, because a sparse instance need not declare
/// it and none of the sparse fixtures in the tree does, while the frames
/// themselves settle it. Ordering is by increasing Z offset, which is the
/// direction PS3.3 C.7.6.17.3 gives for `TILED_FULL`, from the glass slide
/// toward the coverslip, so the two organisations agree on what `z = 0` means.
pub fn build_sparse_index(
    parts: &[(&Dataset, usize)],
    tile_w: u32,
    tile_h: u32,
) -> Result<SparseIndex> {
    if tile_w == 0 || tile_h == 0 {
        return Err(Error::InvalidFormat(
            "DICOM TILED_SPARSE: tile dimensions are zero".into(),
        ));
    }
    let mut coords: Vec<(usize, SparseFrameCoords)> = Vec::new();
    // Optical paths are ordered by the instance's OpticalPathSequence,
    // per C.7.6.17.3. Frames naming a path outside that sequence are
    // appended in order of first appearance rather than rejected.
    let mut path_ids: Vec<String> = Vec::new();
    for (dataset, _) in parts {
        for id in optical_path_identifiers(dataset) {
            if !path_ids.contains(&id) {
                path_ids.push(id);
            }
        }
    }

    for (dataset, frame_offset) in parts {
        let per_frame = dataset
            .get(&TAG_PER_FRAME_FUNCTIONAL_GROUPS)
            .ok_or_else(|| {
                Error::InvalidFormat(
                    "DICOM TILED_SPARSE: missing PerFrameFunctionalGroupsSequence \
                     (5200,9230)"
                        .into(),
                )
            })?
            .as_sequence()
            .ok_or_else(|| {
                Error::InvalidFormat(
                    "DICOM (5200,9230) PerFrameFunctionalGroupsSequence is not a \
                     sequence"
                        .into(),
                )
            })?;
        let instance_path = optical_path_identifiers(dataset).first().cloned();
        for (local_idx, frame_group) in per_frame.iter().enumerate() {
            let c = frame_coords(frame_group, local_idx, tile_w, tile_h, &instance_path)?;
            if !path_ids.contains(&c.path) {
                path_ids.push(c.path.clone());
            }
            coords.push((frame_offset + local_idx, c));
        }
    }

    let mut z_values: Vec<i64> = coords.iter().map(|(_, c)| c.z_nm).collect();
    z_values.sort_unstable();
    z_values.dedup();

    let mut map = HashMap::with_capacity(coords.len());
    for (frame_idx, c) in &coords {
        let z = z_values.partition_point(|v| *v < c.z_nm) as u32;
        let path = path_ids.iter().position(|p| *p == c.path).unwrap_or(0) as u32;
        map.insert((c.col, c.row, z, path), *frame_idx);
    }

    Ok(SparseIndex {
        map,
        focal_planes: z_values.len().max(1) as u32,
        optical_paths: path_ids.len().max(1) as u32,
    })
}

/// Optical path identifiers of one instance, in `OpticalPathSequence` order.
///
/// Empty when the sequence is absent.
fn optical_path_identifiers(dataset: &Dataset) -> Vec<String> {
    dataset
        .get(&TAG_OPTICAL_PATH_SEQUENCE)
        .and_then(|el| el.as_sequence())
        .map(|items| {
            items
                .iter()
                .enumerate()
                .map(|(i, item)| {
                    item.get(&TAG_OPTICAL_PATH_IDENTIFIER)
                        .and_then(|e| e.as_string())
                        .map(|s| s.trim().to_string())
                        // An item without an identifier still occupies
                        // its position in the sequence, so it gets a
                        // placeholder that cannot collide with a real
                        // identifier's text.
                        .unwrap_or_else(|| format!("\u{0}unnamed{i}"))
                })
                .collect()
        })
        .unwrap_or_default()
}

fn frame_coords(
    frame_group: &Dataset,
    local_idx: usize,
    tile_w: u32,
    tile_h: u32,
    instance_path: &Option<String>,
) -> Result<SparseFrameCoords> {
    let plane_pos = frame_group
        .get(&TAG_PLANE_POSITION_SLIDE)
        .and_then(|el| el.as_sequence())
        .and_then(|s| s.first())
        .ok_or_else(|| {
            Error::InvalidFormat(format!(
                "DICOM TILED_SPARSE frame {local_idx}: missing \
                 PlanePositionSlideSequence (0048,021A)"
            ))
        })?;
    let col_pos = plane_pos
        .get(&TAG_COLUMN_POSITION)
        .and_then(|el| el.as_i32())
        .ok_or_else(|| {
            Error::InvalidFormat(format!(
                "DICOM TILED_SPARSE frame {local_idx}: missing \
                 ColumnPositionInTotalImagePixelMatrix (0048,021E)"
            ))
        })?;
    let row_pos = plane_pos
        .get(&TAG_ROW_POSITION)
        .and_then(|el| el.as_i32())
        .ok_or_else(|| {
            Error::InvalidFormat(format!(
                "DICOM TILED_SPARSE frame {local_idx}: missing \
                 RowPositionInTotalImagePixelMatrix (0048,021F)"
            ))
        })?;
    if col_pos < 1 || row_pos < 1 {
        return Err(Error::InvalidFormat(format!(
            "DICOM TILED_SPARSE frame {local_idx}: (col, row) position \
             ({col_pos}, {row_pos}) below 1"
        )));
    }
    // The Z offset is optional; a single-plane sparse image often omits
    // it, and then every frame shares plane 0.
    let z_um = plane_pos
        .get(&TAG_Z_OFFSET_IN_SLIDE)
        .and_then(|el| el.as_string())
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    let path = frame_group
        .get(&TAG_OPTICAL_PATH_IDENTIFICATION)
        .and_then(|el| el.as_sequence())
        .and_then(|s| s.first())
        .and_then(|item| item.get(&TAG_OPTICAL_PATH_IDENTIFIER))
        .and_then(|el| el.as_string())
        .map(|s| s.trim().to_string())
        .or_else(|| instance_path.clone())
        .unwrap_or_else(|| "0".to_string());
    Ok(SparseFrameCoords {
        col: ((col_pos - 1) as u32) / tile_w,
        row: ((row_pos - 1) as u32) / tile_h,
        z_nm: (z_um * 1000.0).round() as i64,
        path,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frag(offset: usize, length: usize) -> FrameRange {
        FrameRange { offset, length }
    }

    #[test]
    fn one_fragment_per_frame_needs_no_offset_table() {
        let fragments = vec![frag(108, 10), frag(126, 10), frag(144, 10)];
        let spans = resolve_fragments(&fragments, &[], 100, 3).unwrap();
        assert_eq!(spans.len(), 3);
        for (i, s) in spans.iter().enumerate() {
            assert_eq!((s.start, s.count), (i as u32, 1));
        }
    }

    #[test]
    fn offset_table_groups_fragments_into_frames() {
        // Two frames of two fragments each. Item values sit 8 bytes
        // past their tags, and the table counts tags from `base`.
        let base = 100;
        let fragments = vec![
            frag(base + 8, 10),
            frag(base + 26, 10),
            frag(base + 44, 10),
            frag(base + 62, 10),
        ];
        let bot = vec![0, 36];
        let spans = resolve_fragments(&fragments, &bot, base, 2).unwrap();
        assert_eq!((spans[0].start, spans[0].count), (0, 2));
        assert_eq!((spans[1].start, spans[1].count), (2, 2));
    }

    #[test]
    fn single_frame_absorbs_every_fragment() {
        let fragments = vec![frag(108, 10), frag(126, 10), frag(144, 10)];
        let spans = resolve_fragments(&fragments, &[], 100, 1).unwrap();
        assert_eq!(spans.len(), 1);
        assert_eq!((spans[0].start, spans[0].count), (0, 3));
    }

    #[test]
    fn bogus_offset_table_is_refused_not_guessed() {
        // Three fragments, two frames, and a table pointing into the
        // middle of a fragment: unrecoverable, and slicing there would
        // hand the codec a truncated codestream.
        let base = 100;
        let fragments = vec![frag(base + 8, 10), frag(base + 26, 10), frag(base + 44, 10)];
        let bot = vec![0, 5];
        let err = resolve_fragments(&fragments, &bot, base, 2).unwrap_err();
        assert!(
            matches!(err, Error::UnsupportedFormat(_)),
            "expected a clean refusal, got {err:?}"
        );
    }

    /// A file of `n` frames of one item each and no offset table, the bytes
    /// of the frames, and the part that describes it.
    fn untabled(n: usize, tag: &str) -> (PathBuf, Vec<Vec<u8>>, ElementData) {
        let mut bytes = vec![7u8; 50];
        let frames: Vec<Vec<u8>> = (0..n).map(|i| (0..20 + i * 37 % 900).map(|k| (k * 31 + i) as u8).collect()).collect();
        for frame in &frames {
            bytes.extend([0xFE, 0xFF, 0x00, 0xE0]);
            bytes.extend((frame.len() as u32).to_le_bytes());
            bytes.extend(frame);
        }
        bytes.extend([0xFE, 0xFF, 0xDD, 0xE0, 0, 0, 0, 0]);
        let path = std::env::temp_dir().join(format!("petunia-dicom-{tag}-{}.bin", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let data = ElementData::Encapsulated { fragments: None, basic_offset_table: Vec::new(), fragments_base: 50 };
        (path, frames, data)
    }

    fn table(path: &std::path::Path, data: &ElementData, n_frames: usize) -> FrameTable {
        let source = petunia_core::source::open_file(path).unwrap();
        let spec = PartSpec { source, path: Some(path.into()), pixel_data: data, first_frame: 0, n_frames, frame_size: 0 };
        FrameTable::build(vec![spec]).unwrap()
    }

    #[test]
    fn frames_without_a_table_are_placed_alike_on_any_threads() {
        use petunia_core::concurrency::{as_walk_worker, pin};
        let (path, frames, data) = untabled(1000, "placed");
        for threads in [1, 2, 8] {
            // Placed for a read, before its frames are handed out.
            let read = table(&path, &data, frames.len());
            pin(threads, || read.place([3, 999, 4])).unwrap();
            // Placed by whichever thread of a walk comes first.
            let walk = table(&path, &data, frames.len());
            petunia_kernels::pool::for_units(frames.len(), threads, |i| {
                as_walk_worker(1, threads, || assert_eq!(&*walk.bytes(i).unwrap(), frames[i], "frame {i}"));
            });
            for (i, frame) in frames.iter().enumerate() {
                let same = read.with_bytes(i, |bytes| Ok(bytes == &frame[..])).unwrap();
                assert!(same, "frame {i} on {threads} threads");
            }
            assert!(read.place([1000]).is_err(), "a frame past the last is refused");
        }
        // The stream holds another count of items than the frames declared.
        for threads in [1, 8] {
            let wrong = table(&path, &data, frames.len() - 1);
            let place = pin(threads, || wrong.place([0]).unwrap_err().to_string());
            assert_eq!(place, wrong.bytes(0).unwrap_err().to_string());
        }
        std::fs::remove_file(&path).ok();
    }

    /// Uncompressed frames that state more bytes together than a number holds
    /// are refused as any that state more than their element holds.
    #[test]
    fn native_frames_of_more_bytes_than_a_number_holds_are_refused() {
        let source: Arc<dyn Source> = Arc::new(petunia_core::MemSource::new(vec![0; 64]));
        let data = ElementData::Native(FrameRange { offset: 0, length: 64 });
        let built = |n_frames, frame_size| {
            let spec = PartSpec { source: source.clone(), path: None, pixel_data: &data, first_frame: 0, n_frames, frame_size };
            FrameTable::build(vec![spec]).map(|_| ())
        };
        built(4, 16).expect("four frames of 16 bytes fill 64");
        assert!(matches!(built(5, 16), Err(Error::InvalidFormat(_))));
        // The product comes round to 32, which the element does hold.
        let frame_size = (usize::MAX / 4 + 1) | 8;
        assert_eq!(frame_size.wrapping_mul(4), 32);
        assert!(matches!(built(4, frame_size), Err(Error::InvalidFormat(_))));
    }

    #[test]
    fn tiled_full_index_matches_the_standard_order() {
        // 2x3 tiles, 2 focal planes, 2 optical paths.
        let grid = FrameGrid::tiled_full(2, 3, 2, 2);
        let area = 6;
        // Column fastest, then row.
        assert_eq!(grid.frame_index(0, 0, 0, 0), Some(0));
        assert_eq!(grid.frame_index(1, 0, 0, 0), Some(1));
        assert_eq!(grid.frame_index(0, 1, 0, 0), Some(2));
        assert_eq!(grid.frame_index(1, 2, 0, 0), Some(5));
        // Then focal plane.
        assert_eq!(grid.frame_index(0, 0, 1, 0), Some(area));
        assert_eq!(grid.frame_index(1, 2, 1, 0), Some(area + 5));
        // Then optical path, which strides over every focal plane.
        assert_eq!(grid.frame_index(0, 0, 0, 1), Some(2 * area));
        assert_eq!(grid.frame_index(0, 0, 1, 1), Some(3 * area));
        assert_eq!(grid.addressed_frames(), Some(4 * area));
    }

    #[test]
    fn single_plane_grid_is_the_plain_tile_grid() {
        let grid = FrameGrid::tiled_full(4, 2, 1, 1);
        assert_eq!(grid.frame_index(0, 0, 0, 0), Some(0));
        assert_eq!(grid.frame_index(3, 0, 0, 0), Some(3));
        assert_eq!(grid.frame_index(0, 1, 0, 0), Some(4));
        assert_eq!(grid.frame_index(3, 1, 0, 0), Some(7));
    }
}
