// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The OLE `VARIANT` serialisation ZVI writes its metadata in, and the tag
//! table built on top of it.
//!
//! Every ZVI metadata stream is a flat sequence of `u16` type code followed by
//! that type's payload, with no lengths, no offsets and no framing. Parsing is
//! therefore *positional*, so getting one type's width wrong makes everything
//! after it garbage. That is why [`Cursor::variant`] refuses unknown type codes
//! outright rather than trying to skip them. A stream that trips it is a stream
//! the reader cannot claim to have read.
//!
//! A tag table (`.../Tags/Contents`) is a version, a count, and then that many
//! `(value, id, attribute)` triples, with the value first. That reads backwards
//! and is what the files do. The ids are in [`crate::tags`].

use petunia_core::{Error, Result};

/// A decoded `VARIANT`.
///
/// Only the shapes ZVI stores are represented, and everything else is a parse
/// error by construction.
#[derive(Debug, Clone, PartialEq)]
pub enum Variant {
    /// `VT_EMPTY` or `VT_NULL`, a present-but-unset field.
    ///
    /// Common in ZVI, because the writer emits the tag with no value rather
    /// than omitting it.
    Empty,
    Int(i64),
    Float(f64),
    Text(String),
    /// `VT_BLOB`, `VT_DISPATCH` or `VT_UNKNOWN`, opaque and kept only so the
    /// cursor advances correctly.
    Opaque,
}

impl Variant {
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Variant::Int(v) => Some(*v),
            Variant::Float(v) => Some(*v as i64),
            _ => None,
        }
    }

    pub fn as_i32(&self) -> Option<i32> {
        self.as_i64().and_then(|v| i32::try_from(v).ok())
    }

    pub fn as_u32(&self) -> Option<u32> {
        self.as_i64().and_then(|v| u32::try_from(v).ok())
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Variant::Float(v) => Some(*v),
            Variant::Int(v) => Some(*v as f64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Variant::Text(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// A positional cursor over a metadata stream.
pub struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

fn bad(msg: impl Into<String>) -> Error {
    Error::InvalidFormat(format!("ZVI metadata: {}", msg.into()))
}

impl<'a> Cursor<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Cursor { data, pos: 0 }
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| bad("offset overflow"))?;
        if end > self.data.len() {
            return Err(bad(format!(
                "stream ends at {} but {n} more bytes were needed at {}",
                self.data.len(),
                self.pos
            )));
        }
        let out = &self.data[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Read one `VARIANT`.
    ///
    /// An unknown type code is an error rather than a skip. The stream carries
    /// no length prefix, so stepping over a type of unknown width silently
    /// desynchronises everything after it.
    pub fn variant(&mut self) -> Result<Variant> {
        let vt = self.u16()?;
        Ok(match vt {
            // VT_EMPTY / VT_NULL
            0x0000 | 0x0001 => Variant::Empty,
            // VT_I2 / VT_BOOL / VT_UI2
            0x0002 | 0x000B | 0x0012 => {
                let b = self.take(2)?;
                Variant::Int(i16::from_le_bytes([b[0], b[1]]) as i64)
            }
            // VT_I4 / VT_ERROR / VT_UI4 / VT_INT / VT_UINT
            0x0003 | 0x000A | 0x0013 | 0x0016 | 0x0017 => {
                let b = self.take(4)?;
                Variant::Int(i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64)
            }
            // VT_R4
            0x0004 => {
                let b = self.take(4)?;
                Variant::Float(f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64)
            }
            // VT_R8 / VT_CY / VT_DATE - all 8 bytes; only R8 is read as a
            // number, the other two only ever appear here holding zero.
            0x0005..=0x0007 => {
                let b = self.take(8)?;
                let mut v = [0u8; 8];
                v.copy_from_slice(b);
                Variant::Float(f64::from_le_bytes(v))
            }
            // VT_BSTR - u32 byte length, then UTF-16LE with a trailing NUL.
            0x0008 => {
                let n = self.u32()? as usize;
                let b = self.take(n)?;
                let units: Vec<u16> =
                    b.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
                Variant::Text(String::from_utf16_lossy(&units).trim_end_matches('\0').to_string())
            }
            // VT_DISPATCH / VT_UNKNOWN - a 16-byte interface placeholder.
            0x0009 | 0x000D => {
                self.take(16)?;
                Variant::Opaque
            }
            // VT_I1 / VT_UI1
            0x0010 | 0x0011 => {
                let b = self.take(1)?;
                Variant::Int(b[0] as i64)
            }
            // VT_I8 / VT_UI8
            0x0014 | 0x0015 => {
                let b = self.take(8)?;
                let mut v = [0u8; 8];
                v.copy_from_slice(b);
                Variant::Int(i64::from_le_bytes(v))
            }
            // VT_BLOB / VT_STREAM / VT_STORED_OBJECT / VT_BLOB_OBJECT - all
            // u32-length-prefixed. STORED_OBJECT names a child storage, which
            // is how `/Image/Contents` lists `Item(0)`, `Tags`, `Scaling`...
            0x0041 | 0x0042 | 0x0045 | 0x0046 => {
                let n = self.u32()? as usize;
                self.take(n)?;
                Variant::Opaque
            }
            other => {
                return Err(bad(format!(
                    "unknown VARIANT type 0x{other:04x} at offset {}",
                    self.pos - 2
                )));
            }
        })
    }
}

/// One `(id, value)` pair from a tag table.
///
/// The attribute word is parsed but dropped, because nothing in the format's
/// behaviour has been observed to depend on it and inventing a meaning would
/// be a guess.
#[derive(Debug, Clone)]
pub struct Tag {
    pub id: i32,
    pub value: Variant,
}

/// A parsed `.../Tags/Contents` stream.
#[derive(Debug, Clone, Default)]
pub struct TagTable {
    tags: Vec<Tag>,
}

impl TagTable {
    /// Parse a tag stream of version, count, then `count` (value, id, attr).
    pub fn parse(data: &[u8]) -> Result<Self> {
        let mut cur = Cursor::new(data);
        let _version = cur.variant()?;
        let count = cur
            .variant()?
            .as_i64()
            .ok_or_else(|| bad("tag table has no count"))?;
        if !(0..=1_000_000).contains(&count) {
            return Err(bad(format!("implausible tag count {count}")));
        }
        let mut tags = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let value = cur.variant()?;
            let id = cur
                .variant()?
                .as_i32()
                .ok_or_else(|| bad("tag id is not an integer"))?;
            let _attr = cur.variant()?;
            tags.push(Tag { id, value });
        }
        Ok(TagTable { tags })
    }

    pub fn iter(&self) -> impl Iterator<Item = &Tag> {
        self.tags.iter()
    }

    pub fn len(&self) -> usize {
        self.tags.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tags.is_empty()
    }

    pub fn get(&self, id: i32) -> Option<&Variant> {
        self.tags.iter().find(|t| t.id == id).map(|t| &t.value)
    }

    pub fn int(&self, id: i32) -> Option<i64> {
        self.get(id).and_then(Variant::as_i64)
    }

    pub fn u32(&self, id: i32) -> Option<u32> {
        self.get(id).and_then(Variant::as_u32)
    }

    pub fn float(&self, id: i32) -> Option<f64> {
        self.get(id).and_then(Variant::as_f64)
    }

    /// A non-empty string tag.
    ///
    /// ZVI writes plenty of `VT_BSTR`s of length zero; those are absent values,
    /// not names, so they come back as `None`.
    pub fn text(&self, id: i32) -> Option<&str> {
        self.get(id)
            .and_then(Variant::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enc_i4(v: i32) -> Vec<u8> {
        let mut b = vec![0x03, 0x00];
        b.extend_from_slice(&v.to_le_bytes());
        b
    }
    fn enc_r8(v: f64) -> Vec<u8> {
        let mut b = vec![0x05, 0x00];
        b.extend_from_slice(&v.to_le_bytes());
        b
    }
    fn enc_bstr(s: &str) -> Vec<u8> {
        let units: Vec<u16> = s.encode_utf16().chain(std::iter::once(0)).collect();
        let bytes: Vec<u8> = units.iter().flat_map(|u| u.to_le_bytes()).collect();
        let mut b = vec![0x08, 0x00];
        b.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        b.extend_from_slice(&bytes);
        b
    }

    #[test]
    fn reads_the_scalar_types() {
        let mut b = enc_i4(-7);
        b.extend(enc_r8(0.0645));
        b.extend(enc_bstr("FITC"));
        b.extend([0x00, 0x00]); // VT_EMPTY
        let mut c = Cursor::new(&b);
        assert_eq!(c.variant().unwrap(), Variant::Int(-7));
        assert_eq!(c.variant().unwrap(), Variant::Float(0.0645));
        assert_eq!(c.variant().unwrap(), Variant::Text("FITC".into()));
        assert_eq!(c.variant().unwrap(), Variant::Empty);
        assert_eq!(c.remaining(), 0);
    }

    /// Unknown types are fatal because the stream has no framing, so skipping
    /// one desynchronises every value after it.
    #[test]
    fn unknown_type_is_an_error_not_a_skip() {
        let b = vec![0x9E, 0x75, 0x00, 0x00];
        let mut c = Cursor::new(&b);
        assert!(matches!(c.variant(), Err(Error::InvalidFormat(_))));
    }

    #[test]
    fn truncated_payload_is_an_error() {
        let b = vec![0x05, 0x00, 0x01, 0x02]; // VT_R8 with 2 of 8 bytes
        let mut c = Cursor::new(&b);
        assert!(matches!(c.variant(), Err(Error::InvalidFormat(_))));
    }

    #[test]
    fn parses_a_tag_table() {
        let mut b = enc_i4(0x2000_1000); // version
        b.extend(enc_i4(2)); // count
        b.extend(enc_i4(1480)); // value
        b.extend(enc_i4(0x0203)); // id
        b.extend(enc_i4(136)); // attr
        b.extend(enc_bstr("Cy3"));
        b.extend(enc_i4(0x0504));
        b.extend(enc_i4(0));
        let t = TagTable::parse(&b).unwrap();
        assert_eq!(t.len(), 2);
        assert_eq!(t.u32(0x0203), Some(1480));
        assert_eq!(t.text(0x0504), Some("Cy3"));
        assert_eq!(t.u32(0x9999), None);
    }

    #[test]
    fn empty_string_tags_read_as_absent() {
        let mut b = enc_i4(0);
        b.extend(enc_i4(1));
        b.extend(enc_bstr(""));
        b.extend(enc_i4(0x0504));
        b.extend(enc_i4(0));
        let t = TagTable::parse(&b).unwrap();
        assert_eq!(t.text(0x0504), None);
    }

    #[test]
    fn implausible_count_is_rejected() {
        let mut b = enc_i4(0);
        b.extend(enc_i4(i32::MAX));
        assert!(matches!(TagTable::parse(&b), Err(Error::InvalidFormat(_))));
    }
}
