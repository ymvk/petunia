// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The handful of TIFF IFDs a `.vsi` carries.
//!
//! A `.vsi` really is a classic little-endian TIFF, and its IFDs hold the
//! small images, meaning a slide preview and one preview per image entry. The
//! pyramids live in the `.ets` files instead, so this reads a few hundred KB of
//! single-strip images rather than a pyramid.
//!
//! Why not `petunia-tiff`. Two reasons, and the second is decisive. The
//! images are single-strip and uncompressed or JPEG 2000, so nothing the
//! generic reader does beyond `ImageWidth` / `StripOffsets` would be used; and
//! `petunia-tiff` returns a clean `UnsupportedFormat` for JPEG 2000 tiles,
//! which is every compressed preview in the corpus. Layering the dialect on a
//! reader that cannot decode it would buy a dependency and no pixels.
//!
//! Only the tags this reader uses are parsed, and an IFD missing any of them is
//! skipped rather than guessed at.

use petunia_core::{Error, Result, SampleType};

const TAG_IMAGE_WIDTH: u16 = 256;
const TAG_IMAGE_LENGTH: u16 = 257;
const TAG_BITS_PER_SAMPLE: u16 = 258;
const TAG_COMPRESSION: u16 = 259;
const TAG_PHOTOMETRIC: u16 = 262;
const TAG_STRIP_OFFSETS: u16 = 273;
const TAG_SAMPLES_PER_PIXEL: u16 = 277;
const TAG_STRIP_BYTE_COUNTS: u16 = 279;

/// The tags a [`Preview`] is made of.
const WANTED: [u16; 8] = [
    TAG_IMAGE_WIDTH,
    TAG_IMAGE_LENGTH,
    TAG_BITS_PER_SAMPLE,
    TAG_COMPRESSION,
    TAG_PHOTOMETRIC,
    TAG_STRIP_OFFSETS,
    TAG_SAMPLES_PER_PIXEL,
    TAG_STRIP_BYTE_COUNTS,
];

/// Uncompressed, which is the slide preview.
pub const COMPRESSION_NONE: u16 = 1;
/// JPEG 2000, the code written for every compressed preview.
///
/// It is the standard TIFF J2K compression value, and the codestream has the
/// same shape as an `.ets` tile.
pub const COMPRESSION_J2K: u16 = 34712;

/// One `.vsi` IFD, reduced to what a preview needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Preview {
    pub width: u32,
    pub height: u32,
    pub samples: u16,
    pub bits: u16,
    pub compression: u16,
    pub photometric: u16,
    /// Byte ranges of the strips, in order.
    pub strips: Vec<(u64, u64)>,
}

impl Preview {
    pub fn sample_type(&self) -> Result<SampleType> {
        match self.bits {
            8 => Ok(SampleType::U8),
            16 => Ok(SampleType::U16),
            b => Err(Error::UnsupportedFormat(format!(
                "VSI: {b}-bit .vsi preview image"
            ))),
        }
    }
}

fn u16_at(b: &[u8], o: usize) -> Option<u16> {
    b.get(o..)?.first_chunk().map(|v| u16::from_le_bytes(*v))
}

fn u32_at(b: &[u8], o: usize) -> Option<u32> {
    b.get(o..)?.first_chunk().map(|v| u32::from_le_bytes(*v))
}

/// Byte width of a TIFF field type, or `None` for one this reader never meets.
fn type_size(t: u16) -> Option<usize> {
    match t {
        1 | 2 | 6 | 7 => Some(1),
        3 | 8 => Some(2),
        4 | 9 | 11 => Some(4),
        5 | 10 | 12 => Some(8),
        _ => None,
    }
}

/// Every value of one IFD entry that a preview needs, widened to `u64`.
///
/// `left` is how many values the directories may still have. The values of a
/// file are bytes of it, and crafted entries could all name the same ones, so
/// an entry of more than are left is skipped.
fn values(bytes: &[u8], entry: usize, left: &mut usize) -> Option<(u16, Vec<u64>)> {
    let tag = u16_at(bytes, entry)?;
    if !WANTED.contains(&tag) {
        return None;
    }
    let typ = u16_at(bytes, entry + 2)?;
    let count = u32_at(bytes, entry + 4)? as usize;
    let size = type_size(typ)?;
    // Guard the multiply before it is used as a length: a corrupt count would
    // otherwise wrap and slice somewhere unrelated.
    let total = count.checked_mul(size)?;
    let base = if total <= 4 {
        entry + 8
    } else {
        u32_at(bytes, entry + 8)? as usize
    };
    let count = count.min(1 << 16);
    *left = left.checked_sub(count)?;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = base.checked_add(i.checked_mul(size)?)?;
        out.push(match size {
            1 => *bytes.get(o)? as u64,
            2 => u16_at(bytes, o)? as u64,
            4 => u32_at(bytes, o)? as u64,
            _ => return None,
        });
    }
    Some((tag, out))
}

/// Walk the `.vsi` IFD chain and return the previews it can describe.
///
/// An IFD that does not state width, height and a strip is skipped. This is a
/// best-effort read of side images, and a `.vsi` whose previews are unreadable
/// still has a working pyramid in its `.ets`.
pub fn previews(bytes: &[u8]) -> Result<Vec<Preview>> {
    if bytes.len() < 8 || bytes[..4] != [0x49, 0x49, 0x2a, 0x00] {
        return Err(Error::InvalidFormat(
            "VSI: .vsi is not a classic little-endian TIFF".into(),
        ));
    }
    let mut at = u32_at(bytes, 4).unwrap_or(0) as usize;
    let mut out = Vec::new();
    let mut seen = 0usize;
    let mut left = bytes.len();
    while at != 0 && seen < 64 {
        seen += 1;
        let Some(count) = u16_at(bytes, at) else { break };
        let mut width = None;
        let mut height = None;
        let mut samples = 1u16;
        let mut bits = 8u16;
        let mut compression = COMPRESSION_NONE;
        let mut photometric = 1u16;
        let mut offsets: Vec<u64> = Vec::new();
        let mut counts: Vec<u64> = Vec::new();
        for i in 0..count as usize {
            let entry = at + 2 + i * 12;
            let Some((tag, v)) = values(bytes, entry, &mut left) else { continue };
            match tag {
                TAG_IMAGE_WIDTH => width = v.first().copied(),
                TAG_IMAGE_LENGTH => height = v.first().copied(),
                TAG_BITS_PER_SAMPLE => bits = v.first().copied().unwrap_or(8) as u16,
                TAG_COMPRESSION => compression = v.first().copied().unwrap_or(1) as u16,
                TAG_PHOTOMETRIC => photometric = v.first().copied().unwrap_or(1) as u16,
                TAG_SAMPLES_PER_PIXEL => samples = v.first().copied().unwrap_or(1) as u16,
                TAG_STRIP_OFFSETS => offsets = v,
                TAG_STRIP_BYTE_COUNTS => counts = v,
                _ => {}
            }
        }
        let next = u32_at(bytes, at + 2 + count as usize * 12).unwrap_or(0) as usize;
        if let (Some(w), Some(h)) = (width, height)
            && !offsets.is_empty()
            && offsets.len() == counts.len()
            && w > 0
            && h > 0
        {
            out.push(Preview {
                width: w as u32,
                height: h as u32,
                samples,
                bits,
                compression,
                photometric,
                strips: offsets.into_iter().zip(counts).collect(),
            });
        }
        // The chain must move forward; a self- or back-reference ends it.
        if next <= at {
            break;
        }
        at = next;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Directories may all name the same bytes for their strips. They hold no
    /// more values between them than the file has bytes.
    #[test]
    fn directories_hold_no_more_values_than_the_file_has_bytes() {
        let strips = 1u32 << 16;
        let (first, size) = (8 + strips, 2 + 4 * 12 + 4);
        let mut b = b"II*\0".to_vec();
        b.extend(first.to_le_bytes());
        b.resize(first as usize, 0);
        for k in 1..=64u32 {
            b.extend(4u16.to_le_bytes());
            // Each strip and its length is one byte of the same run of bytes.
            for (tag, typ, count, value) in
                [(TAG_IMAGE_WIDTH, 4u16, 1, 4), (TAG_IMAGE_LENGTH, 4, 1, 2), (TAG_STRIP_OFFSETS, 1, strips, 8), (TAG_STRIP_BYTE_COUNTS, 1, strips, 8)]
            {
                b.extend([tag.to_le_bytes(), typ.to_le_bytes()].concat());
                b.extend([u32::to_le_bytes(count), u32::to_le_bytes(value)].concat());
            }
            b.extend((if k < 64 { first + k * size } else { 0 }).to_le_bytes());
        }
        let values: usize = previews(&b).unwrap().iter().map(|p| 2 * p.strips.len()).sum();
        assert!(values <= b.len(), "{values} values from {} bytes", b.len());
        // One directory of that many strips that has them for itself.
        b.resize(1 << 20, 0);
        b[first as usize + size as usize - 4..][..4].fill(0);
        assert_eq!(previews(&b).unwrap()[0].strips.len(), strips as usize);
    }

    /// A minimal one-IFD classic TIFF of 4x2, with one uncompressed 8-bit
    /// strip.
    fn tiny_tiff() -> Vec<u8> {
        let mut b = vec![0u8; 256];
        b[..4].copy_from_slice(&[0x49, 0x49, 0x2a, 0x00]);
        b[4..8].copy_from_slice(&64u32.to_le_bytes());
        let entries: [(u16, u16, u32, u32); 5] = [
            (TAG_IMAGE_WIDTH, 4, 1, 4),
            (TAG_IMAGE_LENGTH, 4, 1, 2),
            (TAG_STRIP_OFFSETS, 4, 1, 200),
            (TAG_SAMPLES_PER_PIXEL, 3, 1, 1),
            (TAG_STRIP_BYTE_COUNTS, 4, 1, 8),
        ];
        b[64..66].copy_from_slice(&(entries.len() as u16).to_le_bytes());
        for (i, (tag, typ, count, value)) in entries.iter().enumerate() {
            let o = 66 + i * 12;
            b[o..o + 2].copy_from_slice(&tag.to_le_bytes());
            b[o + 2..o + 4].copy_from_slice(&typ.to_le_bytes());
            b[o + 4..o + 8].copy_from_slice(&count.to_le_bytes());
            b[o + 8..o + 12].copy_from_slice(&value.to_le_bytes());
        }
        b
    }

    #[test]
    fn reads_one_ifd() {
        let p = previews(&tiny_tiff()).unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!((p[0].width, p[0].height), (4, 2));
        assert_eq!(p[0].strips, vec![(200, 8)]);
    }

    #[test]
    fn rejects_a_non_classic_tiff() {
        assert!(previews(b"II+\0\0\0\0\0").is_err());
    }

    /// An IFD chain that points at itself would spin forever.
    ///
    /// It ends instead.
    #[test]
    fn a_self_referencing_chain_terminates() {
        let mut b = tiny_tiff();
        let next = 64 + 2 + 5 * 12;
        b[next..next + 4].copy_from_slice(&64u32.to_le_bytes());
        assert_eq!(previews(&b).unwrap().len(), 1);
    }

    /// An offset past the file is read as nothing, up to the last one that 32
    /// bits hold.
    #[test]
    fn an_offset_past_the_file_ends_the_walk() {
        for past in [256, u32::MAX - 3, u32::MAX - 1, u32::MAX] {
            let mut b = tiny_tiff();
            b[4..8].copy_from_slice(&past.to_le_bytes());
            assert_eq!(previews(&b).unwrap(), [], "a directory at {past}");
            // Eight strips, whose offsets are not in their entry.
            let mut b = tiny_tiff();
            let strips = 66 + 2 * 12;
            b[strips + 4..strips + 8].copy_from_slice(&8u32.to_le_bytes());
            b[strips + 8..strips + 12].copy_from_slice(&past.to_le_bytes());
            assert_eq!(previews(&b).unwrap(), [], "strip offsets at {past}");
        }
    }

    /// An IFD with no strip is described by nothing this reader can decode, so
    /// it is dropped rather than reported as a zero-byte image.
    #[test]
    fn an_ifd_without_strips_is_skipped() {
        let mut b = tiny_tiff();
        // Rewrite the StripOffsets entry's tag to something unread.
        let o = 66 + 2 * 12;
        b[o..o + 2].copy_from_slice(&700u16.to_le_bytes());
        assert!(previews(&b).unwrap().is_empty());
    }
}
