// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The marker segments of a stream (T.81 B.2) up to a scan.

use std::sync::Arc;

use crate::Error;
use crate::huffman::HuffTable;

/// Zigzag position to natural (row-major) index.
pub(crate) const UNZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21,
    28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61,
    54, 47, 55, 62, 63,
];

/// The coding process a frame names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Coding {
    /// SOF0.
    Baseline,
    /// SOF1, extended sequential with Huffman coding.
    Extended,
    /// SOF2, progressive with Huffman coding.
    Progressive,
}

/// One component of a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Component {
    /// The component identifier.
    pub id: u8,
    /// Horizontal sampling factor, 1 to 4.
    pub h: u8,
    /// Vertical sampling factor, 1 to 4.
    pub v: u8,
    /// Quantisation table selector, 0 to 3.
    pub tq: u8,
}

/// A frame header (SOF).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Frame {
    pub coding: Coding,
    pub width: u32,
    pub height: u32,
    pub comps: Vec<Component>,
}

/// One component of a scan, as its index in the frame and its table selectors.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScanComp {
    pub comp: usize,
    pub td: usize,
    pub ta: usize,
}

/// A scan header (SOS).
#[derive(Debug, Clone)]
pub(crate) struct Scan {
    pub comps: Vec<ScanComp>,
    pub ss: u8,
    pub se: u8,
    pub ah: u8,
    pub al: u8,
}

/// The tables and settings a stream has defined so far.
#[derive(Clone, Default)]
pub(crate) struct State {
    /// Quantisation tables in natural order.
    pub qt: [Option<[u16; 64]>; 4],
    pub dc: [Option<Arc<HuffTable>>; 4],
    pub ac: [Option<Arc<HuffTable>>; 4],
    pub restart: u16,
    pub adobe: Option<u8>,
    pub frame: Option<Frame>,
    /// ICC chunks as (sequence number, chunk count, byte range).
    pub icc: Vec<(u8, u8, std::ops::Range<usize>)>,
    /// Whether a walk stepped over something a well-formed stream lacks, such
    /// as bytes between segments, a second SOI, a restart or TEM marker outside
    /// the entropy-coded data, or a reserved marker. A strict decode refuses
    /// such a stream; a lenient one skips them.
    pub irregular: bool,
}

/// Where a walk over the segments stopped.
pub(crate) enum Stop {
    /// At a scan, with the index of its first entropy-coded byte.
    Scan(Scan, usize),
    /// At EOI, or the end of the input.
    End,
}

/// Walk the segments of `data` from `pos` until a scan or EOI, recording
/// tables, the frame and settings in `st`.
pub(crate) fn walk(data: &[u8], mut pos: usize, st: &mut State) -> Result<Stop, Error> {
    loop {
        // Skip to the next 0xFF, then over fill bytes.
        let from = pos;
        while pos < data.len() && data[pos] != 0xFF {
            pos += 1;
        }
        st.irregular |= pos > from;
        while pos < data.len() && data[pos] == 0xFF {
            pos += 1;
        }
        let Some(&m) = data.get(pos) else { return Ok(Stop::End) };
        pos += 1;
        match m {
            // The stream's own SOI, at its start.
            0xD8 if pos == 2 => continue,
            0xD8 | 0x01 | 0xD0..=0xD7 | 0x00 => {
                st.irregular = true;
                continue;
            }
            0xD9 => return Ok(Stop::End),
            0x02..=0xBF | 0xC8 | 0xDE | 0xDF | 0xF0..=0xFD => st.irregular = true,
            _ => {}
        }
        let len = data.get(pos..pos + 2).ok_or(Error::Truncated("marker segment"))?;
        let len = usize::from(u16::from_be_bytes([len[0], len[1]]));
        if len < 2 {
            return Err(Error::Corrupt("marker segment length"));
        }
        let body = data.get(pos + 2..pos + len).ok_or(Error::Truncated("marker segment"))?;
        let body_start = pos + 2;
        pos += len;
        match m {
            0xC0 => frame(body, Coding::Baseline, st)?,
            0xC1 => frame(body, Coding::Extended, st)?,
            0xC2 => frame(body, Coding::Progressive, st)?,
            0xC3 | 0xC7 | 0xCB | 0xCF => return Err(Error::Unsupported("lossless JPEG")),
            0xC5 | 0xC6 | 0xCD | 0xCE => return Err(Error::Unsupported("hierarchical JPEG")),
            0xC9 | 0xCA | 0xCC => return Err(Error::Unsupported("arithmetic coding")),
            0xC4 => dht(body, st)?,
            0xDB => dqt(body, st)?,
            0xDD => {
                let b = body.get(..2).ok_or(Error::Truncated("DRI"))?;
                st.restart = u16::from_be_bytes([b[0], b[1]]);
            }
            0xDA => return Ok(Stop::Scan(scan(body, st)?, pos)),
            0xEE => {
                if body.len() >= 12 && &body[..5] == b"Adobe" {
                    st.adobe = Some(body[11]);
                }
            }
            0xE2 => {
                if body.len() >= 14 && &body[..12] == b"ICC_PROFILE\0" {
                    st.icc.push((body[12], body[13], body_start + 14..body_start + body.len()));
                }
            }
            0xDC => return Err(Error::Unsupported("a DNL marker")),
            _ => {}
        }
    }
}

fn frame(b: &[u8], coding: Coding, st: &mut State) -> Result<(), Error> {
    if st.frame.is_some() {
        return Err(Error::Corrupt("a second SOF"));
    }
    let head = b.get(..6).ok_or(Error::Truncated("SOF"))?;
    match head[0] {
        8 => {}
        12 => return Err(Error::Unsupported("12-bit precision")),
        16 => return Err(Error::Unsupported("16-bit precision")),
        _ => return Err(Error::Corrupt("SOF sample precision")),
    }
    let height = u32::from(u16::from_be_bytes([head[1], head[2]]));
    let width = u32::from(u16::from_be_bytes([head[3], head[4]]));
    let n = usize::from(head[5]);
    if n == 0 {
        return Err(Error::Corrupt("SOF with no components"));
    }
    if n > 4 {
        return Err(Error::Unsupported("more than four components"));
    }
    let specs = b.get(6..6 + 3 * n).ok_or(Error::Truncated("SOF"))?;
    let mut comps = Vec::with_capacity(n);
    for s in specs.as_chunks::<3>().0 {
        let (h, v, tq) = (s[1] >> 4, s[1] & 15, s[2]);
        if !(1..=4).contains(&h) || !(1..=4).contains(&v) {
            return Err(Error::Corrupt("SOF sampling factor"));
        }
        if tq > 3 {
            return Err(Error::Corrupt("SOF quantisation table selector"));
        }
        comps.push(Component { id: s[0], h, v, tq });
    }
    st.frame = Some(Frame { coding, width, height, comps });
    Ok(())
}

fn dht(mut b: &[u8], st: &mut State) -> Result<(), Error> {
    while !b.is_empty() {
        let head = b.get(..17).ok_or(Error::Truncated("DHT"))?;
        let (class, slot) = (head[0] >> 4, usize::from(head[0] & 15));
        if class > 1 || slot > 3 {
            return Err(Error::Corrupt("DHT table class or slot"));
        }
        let counts: [u8; 16] = head[1..17].try_into().unwrap();
        let n: usize = counts.iter().map(|&c| usize::from(c)).sum();
        let symbols = b.get(17..17 + n).ok_or(Error::Truncated("DHT"))?;
        let table = HuffTable::shared(&counts, symbols, class == 1)?;
        if class == 0 {
            st.dc[slot] = Some(table);
        } else {
            st.ac[slot] = Some(table);
        }
        b = &b[17 + n..];
    }
    Ok(())
}

fn dqt(mut b: &[u8], st: &mut State) -> Result<(), Error> {
    while !b.is_empty() {
        let (precision, slot) = (b[0] >> 4, usize::from(b[0] & 15));
        if slot > 3 {
            return Err(Error::Corrupt("DQT table slot"));
        }
        let mut table = [0u16; 64];
        match precision {
            0 => {
                let v = b.get(1..65).ok_or(Error::Truncated("DQT"))?;
                for (k, &q) in v.iter().enumerate() {
                    table[UNZIGZAG[k]] = u16::from(q);
                }
                b = &b[65..];
            }
            1 => {
                let v = b.get(1..129).ok_or(Error::Truncated("DQT"))?;
                for (k, q) in v.as_chunks::<2>().0.iter().enumerate() {
                    table[UNZIGZAG[k]] = u16::from_be_bytes([q[0], q[1]]);
                }
                b = &b[129..];
            }
            _ => return Err(Error::Corrupt("DQT precision")),
        }
        st.qt[slot] = Some(table);
    }
    Ok(())
}

fn scan(b: &[u8], st: &State) -> Result<Scan, Error> {
    let frame = st.frame.as_ref().ok_or(Error::Corrupt("SOS before SOF"))?;
    let &n = b.first().ok_or(Error::Truncated("SOS"))?;
    let n = usize::from(n);
    if n == 0 || n > 4 {
        return Err(Error::Corrupt("SOS component count"));
    }
    let specs = b.get(1..1 + 2 * n).ok_or(Error::Truncated("SOS"))?;
    let tail = b.get(1 + 2 * n..4 + 2 * n).ok_or(Error::Truncated("SOS"))?;
    let mut comps = Vec::with_capacity(n);
    for s in specs.as_chunks::<2>().0 {
        let comp = frame
            .comps
            .iter()
            .position(|c| c.id == s[0])
            .ok_or(Error::Corrupt("SOS names a component the frame lacks"))?;
        let (td, ta) = (usize::from(s[1] >> 4), usize::from(s[1] & 15));
        if td > 3 || ta > 3 {
            return Err(Error::Corrupt("SOS table selector"));
        }
        comps.push(ScanComp { comp, td, ta });
    }
    Ok(Scan { comps, ss: tail[0], se: tail[1], ah: tail[2] >> 4, al: tail[2] & 15 })
}

/// Reassemble an ICC profile from its APP2 chunks. Every chunk must agree on
/// the count, and each sequence number from 1 to the count must appear once.
pub(crate) fn icc(data: &[u8], chunks: &[(u8, u8, std::ops::Range<usize>)]) -> Option<Vec<u8>> {
    let count = chunks.len();
    // The count is a byte, and the sequence numbers run from 1 to it.
    if count == 0 || count > 255 {
        return None;
    }
    let mut ordered: Vec<Option<&std::ops::Range<usize>>> = vec![None; count + 1];
    for (seq, n, range) in chunks {
        let seq = usize::from(*seq);
        if usize::from(*n) != count || seq == 0 || seq > count || ordered[seq].is_some() {
            return None;
        }
        ordered[seq] = Some(range);
    }
    let mut out = Vec::new();
    for range in ordered.into_iter().skip(1) {
        out.extend_from_slice(&data[range?.clone()]);
    }
    Some(out)
}
