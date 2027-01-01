// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The `.vsi` metadata tree.
//!
//! A `.vsi` opens with a classic little-endian TIFF header, and everything
//! between that header and the first IFD is a second, unrelated container,
//! the vendor's own tag tree. TIFF is only the wrapper that lets the small
//! preview images be found by an ordinary TIFF reader, and none of the slide
//! metadata is in TIFF tags.
//!
//! # Shape
//!
//! The tree is a linked list of blocks, each block a run of variable-length
//! fields.
//!
//! ```text
//! block   u16 header_size (always 24)   u16 magic 'IS'
//!         u32 version
//!         u64 field_offset              relative to the block start
//!         u64 field_count
//!
//! field   u32 field_type                flags in the high byte, value type low
//!         u32 tag
//!         u32 next                      offset of the next field, relative to
//!                                       the *block* start; 0 ends the run
//!         .. payload, running to `next`
//! ```
//!
//! A field's payload length is stated by the following field's offset rather
//! than by the field itself, which is why the walk has to run forward and why
//! the last field in a block has no self-declared end. Every field this reader
//! reads is also length-prefixed internally, so that costs nothing.
//!
//! # The payload
//!
//! The flags byte selects one of three shapes.
//!
//! - `0x80` means the payload embeds a nested block, preceded by one `u32` per
//!   flag bit `0x10` / `0x08` that is set. The `0x08` word is the block's id,
//!   which for [`tags::IMAGE`](crate::tags::IMAGE) is the stack number naming
//!   the sibling `.ets` directory.
//! - `0x40` means the value is the payload's first four bytes.
//! - Anything else means a `u32` byte length followed by that many bytes.
//!
//! The low 16 bits of `field_type` name the element type, with `0x0100` and
//! `0x2000` marking two spellings of the same array shape. It is trusted for
//! strings and integers but not for floats, because the pixel-size field
//! declares `f32` and holds two `f64`, so [`Meta::f64_pair`] goes by payload
//! length instead.
//! Every published value is cross-checked against something else the file
//! states; see [`crate::tags`].

use std::sync::Arc;

use petunia_core::{Error, Result, Source};

/// `u16` header size + `u16` magic, at the start of every block.
pub const BLOCK_MAGIC: [u8; 4] = [0x18, 0x00, b'I', b'S'];

/// Every block declares this header size.
///
/// A different one means this is not a block, which is how [`Meta::block_at`]
/// rejects a coincidental `IS`.
pub const BLOCK_HEADER_LEN: usize = 24;

/// A field's type, its tag and where the next one is.
const FIELD_HEADER_LEN: usize = 12;

/// The `.vsi` metadata tree, with the bytes it points into.
///
/// A `.vsi` is a header file whose pixels live in the sibling `.ets`, so it is
/// read whole rather than range-served. The corpus files are 1.1-1.3 MB.
pub struct Meta {
    bytes: Vec<u8>,
}

/// One field of one block, holding its type word, its tag and where its
/// payload sits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Field {
    pub field_type: u32,
    pub tag: u32,
    /// Byte range of the payload within [`Meta::bytes`].
    pub start: usize,
    pub end: usize,
}

impl Field {
    /// The flags byte, where `0x80` means a nested block, `0x40` an inline
    /// value, and `0x10` or `0x08` each prepend a `u32` to the payload.
    pub fn flags(&self) -> u32 {
        self.field_type >> 24
    }

    /// The prefix length before the value or the nested block, in bytes.
    fn prefix(&self) -> usize {
        let f = self.flags();
        usize::from(f & 0x10 != 0) * 4 + usize::from(f & 0x08 != 0) * 4
    }

    pub fn has_child(&self) -> bool {
        self.flags() & 0x80 != 0
    }
}

impl Meta {
    /// Read a whole `.vsi` and check it is one.
    pub fn open(source: &Arc<dyn Source>) -> Result<Self> {
        let len = usize::try_from(source.len())
            .map_err(|_| Error::InvalidFormat("VSI: .vsi header file too large".into()))?;
        let bytes = source.range(0, len)?.into_owned();
        if !has_vsi_shape(&bytes) {
            return Err(Error::InvalidFormat(
                "VSI: not a .vsi - no Olympus metadata block after the TIFF header".into(),
            ));
        }
        Ok(Meta { bytes })
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    fn u32_at(&self, off: usize) -> Option<u32> {
        self.bytes.get(off..)?.first_chunk().map(|b| u32::from_le_bytes(*b))
    }

    fn u64_at(&self, off: usize) -> Option<u64> {
        self.bytes.get(off..)?.first_chunk().map(|b| u64::from_le_bytes(*b))
    }

    /// The block starting at `off`, if one really does.
    pub fn block_at(&self, off: usize) -> Option<Block> {
        if self.bytes.get(off..off + BLOCK_HEADER_LEN)?[..4] != BLOCK_MAGIC {
            return None;
        }
        let field_offset = usize::try_from(self.u64_at(off + 8)?).ok()?;
        let field_count = usize::try_from(self.u64_at(off + 16)?).ok()?;
        Some(Block { off, field_offset, field_count })
    }

    /// The document root, being the single
    /// [`tags::ROOT`](crate::tags::ROOT) field of the block that sits
    /// immediately after the TIFF header.
    pub fn root(&self) -> Result<Block> {
        let outer = self
            .block_at(8)
            .ok_or_else(|| Error::InvalidFormat("VSI: no metadata block at offset 8".into()))?;
        let field = self
            .field(&outer, self.bytes.len(), crate::tags::ROOT)
            .ok_or_else(|| Error::MissingField("VSI: no root collection (tag 2000)".into()))?;
        self.child(&field)
            .ok_or_else(|| Error::InvalidFormat("VSI: root collection has no block".into()))
    }

    /// Walk a block's fields.
    ///
    /// `limit` is the end of what holds the block, which the format does not
    /// state for the last field; pass the parent payload's end. No field
    /// starts past it, so the fields of a whole tree are no more than its
    /// bytes, wherever its blocks say that theirs are.
    pub fn fields(&self, block: &Block, limit: usize) -> Fields<'_> {
        Fields {
            meta: self,
            block_off: block.off,
            at: block.off.saturating_add(block.field_offset),
            remaining: block.field_count,
            limit: limit.min(self.bytes.len()),
        }
    }

    /// The first field with `tag`, if the block has one.
    pub fn field(&self, block: &Block, limit: usize, tag: u32) -> Option<Field> {
        self.fields(block, limit).find(|f| f.tag == tag)
    }

    /// The block nested inside a field's payload.
    pub fn child(&self, field: &Field) -> Option<Block> {
        if !field.has_child() {
            return None;
        }
        self.block_at(field.start.checked_add(field.prefix())?)
    }

    /// The `u32` a `0x08`-flagged field carries ahead of its nested block,
    /// which is the stack id for an image entry.
    pub fn child_id(&self, field: &Field) -> Option<u32> {
        if field.flags() & 0x08 == 0 {
            return None;
        }
        self.u32_at(field.start + 4)
    }

    /// A field's value bytes, being the inline four for a `0x40` field and
    /// otherwise the length-prefixed run.
    pub fn value(&self, field: &Field) -> &[u8] {
        let start = field.start + field.prefix();
        if field.flags() & 0x40 != 0 {
            return self.bytes.get(start..start + 4).unwrap_or(&[]);
        }
        let Some(len) = self.u32_at(start) else {
            return &[];
        };
        let from = start + 4;
        let to = from.saturating_add(len as usize).min(field.end);
        self.bytes.get(from..to).unwrap_or(&[])
    }

    /// A field's value as a UTF-16 string.
    ///
    /// VSI writes every name and unit as UTF-16LE with no terminator.
    pub fn utf16(&self, field: &Field) -> Option<String> {
        let raw = self.value(field);
        if raw.is_empty() || !raw.len().is_multiple_of(2) {
            return None;
        }
        let units: Vec<u16> =
            raw.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
        let s = String::from_utf16(&units).ok()?;
        let s = s.trim_end_matches('\0').to_string();
        (!s.is_empty()).then_some(s)
    }

    /// A field's value as `i32`s.
    pub fn i32s(&self, field: &Field) -> Vec<i32> {
        self.value(field).as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect()
    }

    /// A field's value as exactly two `f64`.
    ///
    /// Keyed on the 16-byte length rather than the declared element type,
    /// because the pixel-size field says `f32` and holds a pair of doubles.
    /// Reading it as four floats gives numbers like `1.37e-16` and `2.186`
    /// where the true values are `3.4888` and `3.4892`, which is
    /// plausible-looking nonsense and the failure this is written to avoid.
    pub fn f64_pair(&self, field: &Field) -> Option<(f64, f64)> {
        let raw = self.value(field);
        if raw.len() != 16 {
            return None;
        }
        let f = |o: usize| {
            f64::from_le_bytes([
                raw[o], raw[o + 1], raw[o + 2], raw[o + 3], raw[o + 4], raw[o + 5], raw[o + 6],
                raw[o + 7],
            ])
        };
        Some((f(0), f(8)))
    }

    /// A field's value as a `u64`, for the acquisition timestamp.
    pub fn u64_value(&self, field: &Field) -> Option<u64> {
        let raw = self.value(field);
        (raw.len() == 8).then(|| {
            u64::from_le_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ])
        })
    }
}

/// A block header, giving where its fields start and how many there are.
#[derive(Debug, Clone, Copy)]
pub struct Block {
    pub off: usize,
    pub field_offset: usize,
    pub field_count: usize,
}

/// Forward walk over one block's fields.
pub struct Fields<'a> {
    meta: &'a Meta,
    block_off: usize,
    at: usize,
    remaining: usize,
    limit: usize,
}

impl Iterator for Fields<'_> {
    type Item = Field;

    fn next(&mut self) -> Option<Field> {
        if self.remaining == 0 || self.at.saturating_add(FIELD_HEADER_LEN) > self.limit {
            return None;
        }
        self.remaining -= 1;
        let field_type = self.meta.u32_at(self.at)?;
        let tag = self.meta.u32_at(self.at + 4)?;
        let next = self.meta.u32_at(self.at + 8)? as usize;
        let start = self.at + FIELD_HEADER_LEN;
        let end = if next == 0 {
            self.limit
        } else {
            self.block_off.saturating_add(next).min(self.limit)
        };
        let field = Field { field_type, tag, start, end: end.max(start) };
        // A `next` that does not move forward would loop for as long as the
        // declared field count, so stop the walk instead of trusting it.
        self.at = match next {
            0 => usize::MAX,
            n => {
                let to = self.block_off.saturating_add(n);
                if to > self.at { to } else { usize::MAX }
            }
        };
        Some(field)
    }
}

/// Whether these bytes open like a `.vsi`.
///
/// A classic little-endian TIFF header and an Olympus metadata block
/// immediately after it. The TIFF header alone is shared with every other TIFF
/// dialect in the tree, and the block magic alone is two bytes; together they
/// are specific, and they are also the only two things a `.vsi` guarantees
/// before its first IFD.
pub fn has_vsi_shape(head: &[u8]) -> bool {
    head.len() >= 8 + BLOCK_HEADER_LEN
        && head[..4] == [0x49, 0x49, 0x2a, 0x00]
        && head[8..12] == BLOCK_MAGIC
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(magic: &[u8], block: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(magic);
        v.extend_from_slice(&[0u8; 4]); // first-IFD offset
        v.extend_from_slice(block);
        v.resize(64, 0);
        v
    }

    #[test]
    fn shape_needs_both_the_tiff_header_and_the_block() {
        assert!(has_vsi_shape(&head(b"II*\0", &BLOCK_MAGIC)));
        // A plain classic TIFF - the Philips / Trestle / generic case.
        assert!(!has_vsi_shape(&head(b"II*\0", b"\0\0\0\0")));
        // BigTIFF, and big-endian classic: neither is a VSI.
        assert!(!has_vsi_shape(&head(b"II+\0", &BLOCK_MAGIC)));
        assert!(!has_vsi_shape(&head(b"MM\0*", &BLOCK_MAGIC)));
        assert!(!has_vsi_shape(b"II*\0"));
    }

    /// A `next` offset that points backwards, or at itself, would spin for as
    /// long as the declared field count.
    ///
    /// The walk stops instead.
    #[test]
    fn a_non_advancing_next_offset_ends_the_walk() {
        let mut bytes = vec![0u8; 128];
        bytes[..4].copy_from_slice(&[0x49, 0x49, 0x2a, 0x00]);
        // Block at 8: fields start at +24, and it claims a million of them.
        bytes[8..12].copy_from_slice(&BLOCK_MAGIC);
        bytes[16..24].copy_from_slice(&24u64.to_le_bytes());
        bytes[24..32].copy_from_slice(&1_000_000u64.to_le_bytes());
        // The one field at 32 says the next field is at block+24 == itself.
        bytes[32..36].copy_from_slice(&0u32.to_le_bytes());
        bytes[36..40].copy_from_slice(&7u32.to_le_bytes());
        bytes[40..44].copy_from_slice(&24u32.to_le_bytes());
        let meta = Meta { bytes };
        let block = meta.block_at(8).unwrap();
        let seen: Vec<Field> = meta.fields(&block, 128).collect();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].tag, 7);
    }

    /// A block may state any offset for its first field. One at the end of
    /// what a count holds is past the file, and the block has no fields.
    #[test]
    fn a_first_field_past_the_file_ends_the_walk() {
        let mut bytes = vec![0u8; 64];
        bytes[8..12].copy_from_slice(&BLOCK_MAGIC);
        bytes[24..32].copy_from_slice(&3u64.to_le_bytes());
        for back in [8, 9, 10, 11, 60] {
            bytes[16..24].copy_from_slice(&(usize::MAX as u64 - back).to_le_bytes());
            let meta = Meta { bytes: bytes.clone() };
            let block = meta.block_at(8).unwrap();
            assert_eq!(meta.fields(&block, 64).count(), 0, "{back} from the last offset");
        }
    }

    /// A block's fields lie in the payload that holds it. One that says they
    /// are elsewhere has none. Every image could lead to the same long list
    /// otherwise, which would be walked, and its name kept, once for each.
    #[test]
    fn fields_outside_what_holds_their_block_are_none_of_its() {
        let mut bytes = vec![0u8; 128];
        bytes[8..12].copy_from_slice(&BLOCK_MAGIC);
        bytes[24..32].copy_from_slice(&1u64.to_le_bytes());
        for (offset, limit, count) in [(24u64, 44, 1), (24, 43, 0), (80, 44, 0), (80, 128, 1)] {
            bytes[16..24].copy_from_slice(&offset.to_le_bytes());
            let meta = Meta { bytes: bytes.clone() };
            let block = meta.block_at(8).unwrap();
            assert_eq!(meta.fields(&block, limit).count(), count, "fields at 8 + {offset} in a payload up to {limit}");
        }
    }

    /// The pixel size is a pair of doubles behind a type word that says `f32`.
    ///
    /// Reading it by the declared type gives four plausible-looking floats and
    /// a wrong mpp, so `f64_pair` goes by length.
    #[test]
    fn f64_pair_ignores_the_declared_element_type() {
        let mut bytes = vec![0u8; 96];
        bytes[..4].copy_from_slice(&[0x49, 0x49, 0x2a, 0x00]);
        bytes[8..12].copy_from_slice(&BLOCK_MAGIC);
        bytes[16..24].copy_from_slice(&24u64.to_le_bytes());
        bytes[24..32].copy_from_slice(&1u64.to_le_bytes());
        // field_type 0x00000104 is the corpus's own spelling: "array of f32".
        bytes[32..36].copy_from_slice(&0x0000_0104u32.to_le_bytes());
        bytes[36..40].copy_from_slice(&crate::tags::PIXEL_SIZE.to_le_bytes());
        bytes[40..44].copy_from_slice(&0u32.to_le_bytes());
        bytes[44..48].copy_from_slice(&16u32.to_le_bytes());
        bytes[48..56].copy_from_slice(&3.4887564563687983f64.to_le_bytes());
        bytes[56..64].copy_from_slice(&3.4892279303264564f64.to_le_bytes());
        let meta = Meta { bytes };
        let block = meta.block_at(8).unwrap();
        let f = meta.field(&block, 96, crate::tags::PIXEL_SIZE).unwrap();
        let (x, y) = meta.f64_pair(&f).unwrap();
        assert!((x - 3.4887564563687983).abs() < 1e-12);
        assert!((y - 3.4892279303264564).abs() < 1e-12);
    }
}
