// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Restart-marker scanner.
//!
//! VMS tile JPEGs are usually encoded with restart markers, RST0 through RST7,
//! emitted every `DRI` MCUs. Random access into the entropy data needs the byte
//! offset of each one, because a restart marker resets the DC predictors and
//! makes the chunks between adjacent markers independently decodable.
//!
//! [`find_markers`] returns every restart-marker offset of a JPEG held in
//! memory, in stream order. `Markers` walks a JPEG in a source from a given
//! offset on, a window at a time, which is how the base level finds the
//! markers of the MCU rows a read covers (the crate's `index` module).

use petunia_core::Source;

use crate::error::{Error, Result};
use petunia_codec::jpeg::partial::{self as jpeg, JpegInfo};

/// Scan a tile JPEG byte buffer for every RST marker offset.
///
/// Offsets point at the `0xFF` byte of each RST marker (so a caller can read
/// `bytes[off..off+2]` to get the marker pair `[0xFF, 0xD0..0xD7]`).
///
/// `info` must come from [`petunia_codec::jpeg::partial::parse`] on the same
/// byte buffer. The scan starts at `info.entropy_offset` and stops at the EOI
/// marker, or at the end of the buffer.
///
/// Returns an error if the JPEG was declared without a restart interval,
/// because partial decode needs RSTs.
pub fn find_markers(bytes: &[u8], info: &JpegInfo) -> Result<Vec<usize>> {
    if info.restart_interval == 0 {
        return Err(Error::UnsupportedFormat(
            "VMS partial decode: tile JPEG has no DRI; \
             entropy data isn't restart-marker delimited"
                .into(),
        ));
    }
    let end = jpeg::entropy_end(bytes);
    let start = info.entropy_offset;
    if start >= end {
        return Err(Error::InvalidFormat(format!(
            "VMS partial decode: entropy_offset {start} >= EOI {end}"
        )));
    }
    let mut markers = Vec::new();
    let mut pos = start;
    while let Found::Marker(at, code) = next_marker(&bytes[pos..end]) {
        if !is_restart(code) {
            break;
        }
        markers.push(pos + at);
        pos += at + 2;
    }
    Ok(markers)
}

/// Whether marker code `code` is a restart marker, RST0 through RST7.
pub(crate) fn is_restart(code: u8) -> bool {
    (0xD0..=0xD7).contains(&code)
}

/// What a search of entropy-coded bytes for the next marker found.
#[derive(Debug, PartialEq)]
enum Found {
    /// A marker, as the offset of its 0xFF byte and its code. Fill bytes
    /// before it are skipped, so the 0xFF is the one right before the code.
    Marker(usize, u8),
    /// A run of 0xFF bytes from this offset to the end, whose code lies past
    /// the bytes searched.
    Cut(usize),
    /// No marker.
    None,
}

/// The first marker in `bytes`, skipping each stuffed `FF 00` pair, which is a
/// data byte.
fn next_marker(bytes: &[u8]) -> Found {
    let mut from = 0;
    loop {
        let Some(ff) = find_ff(&bytes[from..]).map(|i| from + i) else {
            return Found::None;
        };
        let mut code = ff + 1;
        while code < bytes.len() && bytes[code] == 0xFF {
            code += 1;
        }
        match bytes.get(code) {
            None => return Found::Cut(ff),
            Some(0x00) => from = code + 1,
            Some(&c) => return Found::Marker(code - 1, c),
        }
    }
}

/// The offset of the first 0xFF byte in `bytes`.
fn find_ff(bytes: &[u8]) -> Option<usize> {
    memchr::memchr(0xFF, bytes)
}

/// The markers of a JPEG in a source from an offset on, read a window at a
/// time into a buffer the caller lends.
pub(crate) struct Markers<'a> {
    source: &'a dyn Source,
    buf: &'a mut Vec<u8>,
    /// The file offset of `buf[0]`.
    base: u64,
    /// Where in `buf` the search resumes.
    pos: usize,
    /// How many bytes the next read takes.
    window: usize,
}

/// The most bytes [`Markers`] reads at a time.
const WINDOW: usize = 4 << 20;

impl<'a> Markers<'a> {
    /// Search `source` from offset `from`, first reading `first` bytes, as
    /// many as the caller expects to search, and then up to 4 MiB at a time.
    pub(crate) fn new(source: &'a dyn Source, buf: &'a mut Vec<u8>, from: u64, first: usize) -> Self {
        buf.clear();
        Markers { source, buf, base: from, pos: 0, window: first.clamp(2, WINDOW) }
    }

    /// The next marker, as the file offset of its 0xFF byte and its code, or
    /// `None` when the file ends first.
    ///
    /// # Errors
    ///
    /// The errors of the reads.
    pub(crate) fn next(&mut self) -> Result<Option<(u64, u8)>> {
        loop {
            let keep = match next_marker(&self.buf[self.pos..]) {
                Found::Marker(at, code) => {
                    let at = self.pos + at;
                    self.pos = at + 2;
                    return Ok(Some((self.base + at as u64, code)));
                }
                Found::Cut(at) => self.pos + at,
                Found::None => self.buf.len(),
            };
            if !self.refill(keep)? {
                return Ok(None);
            }
        }
    }

    /// Drop the bytes before `keep` and read the next window after the rest.
    /// `false` when the file has no more bytes.
    fn refill(&mut self, keep: usize) -> Result<bool> {
        self.buf.drain(..keep);
        self.base += keep as u64;
        self.pos = 0;
        let at = self.base + self.buf.len() as u64;
        let n = self.source.len().saturating_sub(at).min(self.window as u64) as usize;
        if n == 0 {
            return Ok(false);
        }
        self.source.read_append(at, n, self.buf)?;
        self.window = WINDOW;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use petunia_core::source::MemSource;

    /// Build a synthetic JPEG-shaped buffer.
    ///
    /// The layout is `SOI + tiny header + SOS + entropy(stuffed + RST0 +
    /// entropy + RST1 + entropy) + EOI`.
    fn synth_jpeg_with_rsts() -> Vec<u8> {
        let mut j = vec![0xFF, 0xD8]; // SOI
        j.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x03, 0x00]); // tiny DQT
        // SOF0 1-component 16x16.
        j.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x10, 0x00, 0x10, 0x01, 0x01, 0x11, 0x00,
        ]);
        // DRI=2 so partial decode is allowed.
        j.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04, 0x00, 0x02]);
        // SOS length=8.
        j.extend_from_slice(&[
            0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00,
        ]);
        // Entropy: a few stuffed bytes (0xFF 0x00) interleaved with two RSTs.
        j.extend_from_slice(&[0x12, 0xFF, 0x00, 0x34]); // stuffed 0xFF
        let rst0 = j.len();
        j.extend_from_slice(&[0xFF, 0xD0]); // RST_0
        j.extend_from_slice(&[0x56, 0xFF, 0x00, 0x78]);
        let rst1 = j.len();
        j.extend_from_slice(&[0xFF, 0xD1]); // RST_1
        j.extend_from_slice(&[0x9A]);
        j.extend_from_slice(&[0xFF, 0xD9]); // EOI

        // Validate construction so the test fails loudly if we got
        // the layout wrong.
        assert_eq!(&j[rst0..rst0 + 2], &[0xFF, 0xD0]);
        assert_eq!(&j[rst1..rst1 + 2], &[0xFF, 0xD1]);
        j
    }

    #[test]
    fn finds_two_rst_markers() {
        let j = synth_jpeg_with_rsts();
        let info = jpeg::parse(&j).unwrap();
        let markers = find_markers(&j, &info).unwrap();
        assert_eq!(markers.len(), 2, "expected 2 RST markers");
        for &m in &markers {
            assert_eq!(j[m], 0xFF);
            assert!(matches!(j[m + 1], 0xD0..=0xD7));
        }
    }

    #[test]
    fn rejects_jpeg_without_dri() {
        // Build a tiny JPEG with NO DRI segment.
        let mut j = vec![0xFF, 0xD8];
        j.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x03, 0x00]);
        j.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x10, 0x00, 0x10, 0x01, 0x01, 0x11, 0x00,
        ]);
        j.extend_from_slice(&[
            0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00,
        ]);
        j.extend_from_slice(&[0x12, 0x34]);
        j.extend_from_slice(&[0xFF, 0xD9]);

        let info = jpeg::parse(&j).unwrap();
        let err = find_markers(&j, &info).unwrap_err();
        match err {
            Error::UnsupportedFormat(s) => assert!(s.contains("DRI")),
            other => panic!("expected UnsupportedFormat, got {other:?}"),
        }
    }

    #[test]
    fn skips_stuffed_ff_00() {
        // Build entropy: 0xFF 0x00 (stuffed) + a few bytes + RST0.
        let mut j = vec![0xFF, 0xD8];
        j.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x03, 0x00]);
        j.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x10, 0x00, 0x10, 0x01, 0x01, 0x11, 0x00,
        ]);
        j.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04, 0x00, 0x02]);
        j.extend_from_slice(&[
            0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00,
        ]);
        j.extend_from_slice(&[0xFF, 0x00]); // stuffed
        j.extend_from_slice(&[0xFF, 0x00]); // stuffed
        j.extend_from_slice(&[0xAB]);
        j.extend_from_slice(&[0xFF, 0xD0]); // RST0
        j.extend_from_slice(&[0xFF, 0xD9]);
        let info = jpeg::parse(&j).unwrap();
        let markers = find_markers(&j, &info).unwrap();
        assert_eq!(markers.len(), 1);
    }

    /// The markers of a byte string, found one byte at a time.
    fn slow_markers(bytes: &[u8]) -> Vec<(u64, u8)> {
        let mut out = Vec::new();
        let mut i = 0;
        while i + 1 < bytes.len() {
            if bytes[i] != 0xFF {
                i += 1;
                continue;
            }
            let mut q = i + 1;
            while q < bytes.len() && bytes[q] == 0xFF {
                q += 1;
            }
            match bytes.get(q) {
                Some(0x00) => i = q + 1,
                Some(&c) => {
                    out.push(((q - 1) as u64, c));
                    i = q + 1;
                }
                None => break,
            }
        }
        out
    }

    /// Entropy-like bytes, dense with 0xFF, fill runs, stuffing and markers,
    /// so windows and blocks cut through every kind of run.
    fn dense(n: usize) -> Vec<u8> {
        let mut s = 0x9e37_79b9u32;
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            match s % 23 {
                0 => out.extend_from_slice(&[0xFF, 0x00]),
                1 => out.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xD0 + (s >> 8) as u8 % 8]),
                2 => out.extend_from_slice(&[0xFF, 0xD0 + (s >> 8) as u8 % 8]),
                _ => out.push((s >> 16) as u8 & 0x7F),
            }
        }
        out
    }

    #[test]
    fn the_search_finds_the_first_ff_wherever_it_is() {
        for len in [0, 1, 7, 8, 31, 32, 33, 64, 100] {
            assert_eq!(find_ff(&vec![0x7F; len]), None, "{len} bytes without one");
            for at in 0..len {
                // A 0xFE right after the 0xFF is what makes a borrow flag the
                // byte above, and a second 0xFF later must not win.
                let mut bytes = vec![0x7F; len];
                bytes[at] = 0xFF;
                if at + 1 < len {
                    bytes[at + 1] = 0xFE;
                }
                if at + 3 < len {
                    bytes[at + 3] = 0xFF;
                }
                assert_eq!(find_ff(&bytes), Some(at), "{len} bytes, 0xFF at {at}");
            }
        }
    }

    #[test]
    fn the_windowed_search_finds_what_a_byte_at_a_time_search_finds() {
        let bytes = dense(50_000);
        let want = slow_markers(&bytes);
        assert!(want.len() > 1000);
        let source = MemSource::new(bytes.clone());
        for first in [2, 3, 31, 32, 33, 1000, 1 << 20] {
            let mut buf = Vec::new();
            let mut markers = Markers::new(&source, &mut buf, 0, first);
            let mut got = Vec::new();
            while let Some(m) = markers.next().unwrap() {
                got.push(m);
            }
            assert_eq!(got, want, "first window {first}");
        }
        // From an offset inside the data, the search sees only what follows.
        let mut buf = Vec::new();
        let mut markers = Markers::new(&source, &mut buf, 25_000, 100);
        let first = markers.next().unwrap().unwrap();
        assert_eq!(Some(&first), want.iter().find(|(at, _)| *at >= 25_000));
    }
}
