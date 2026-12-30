// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! TIFF Predictor (tag 317) undo passes.
//!
//! A predictor is a reversible pre-filter an encoder applies before the
//! byte-stream codec so the residuals compress better. Two forms exist, and
//! both undo per pixel row.
//!
//! - Horizontal, predictor 2: each integer sample was stored as its difference
//!   from the same channel's previous pixel, so undoing it is a running sum
//!   left to right, per channel. [`undo_horizontal`] leaves the buffer in the
//!   file's byte order for the caller's swab afterwards, and
//!   [`undo_horizontal_to_host`] writes host order in the same pass.
//! - Floating-point, predictor 3: the encoder de-interleaves each sample's
//!   bytes into most-significant-first byte planes, then differences them
//!   byte-wise across the row. Undoing it accumulates the bytes and
//!   re-interleaves the planes into host byte order, so the caller must not
//!   swab afterwards.
//!
//! Both follow the TIFF 6.0 specification and Technical Note 3. Mapping the
//! tag's value to one of these is the reader's job.

use petunia_core::{Error, Result, SampleType};

/// Undo the horizontal differencing predictor (tag 317 = 2) in place.
///
/// `buf` holds `rows` rows of `cols * spp` samples, each `W` bytes, in the
/// file's byte order (big-endian when `big_endian` is set), and keeps that
/// order. Differencing is per channel, so sample `i` was stored as
/// `sample[i] - sample[i - spp]` and the undo accumulates left to right with a
/// wrapping add, which is correct for both unsigned and two's-complement
/// signed. Integer samples only, since the float form uses [`undo_float`].
///
/// # Errors
///
/// [`Error::UnsupportedFormat`] for float samples or a sample width other than
/// 1, 2 or 4 bytes, and [`Error::InvalidFormat`] for `spp` 0 or a `buf` shorter
/// than the rows.
pub fn undo_horizontal(
    buf: &mut [u8],
    cols: u32,
    rows: u32,
    spp: u8,
    sample_type: SampleType,
    big_endian: bool,
) -> Result<()> {
    undo(buf, cols, rows, spp, sample_type, big_endian, big_endian)
}

/// [`undo_horizontal`], writing the samples in host byte order, so a
/// big-endian file needs no swab afterwards.
///
/// # Errors
///
/// As [`undo_horizontal`].
pub fn undo_horizontal_to_host(
    buf: &mut [u8],
    cols: u32,
    rows: u32,
    spp: u8,
    sample_type: SampleType,
    big_endian: bool,
) -> Result<()> {
    undo(buf, cols, rows, spp, sample_type, big_endian, cfg!(target_endian = "big"))
}

/// The bytes a row of `cols * spp` samples of `w` bytes takes and those `rows`
/// of them do, which `buf` has to hold.
fn rows_of(buf: &[u8], cols: u32, rows: u32, spp: u8, w: usize) -> Result<(usize, usize)> {
    let row = (cols as usize).checked_mul(usize::from(spp)).and_then(|n| n.checked_mul(w));
    let sizes = row.and_then(|row| Some((row, row.checked_mul(rows as usize)?)));
    sizes.filter(|&(_, all)| all <= buf.len()).ok_or_else(|| {
        Error::InvalidFormat(format!(
            "predictor on {} bytes, where {rows} rows of {cols} pixels of {spp} {w}-byte samples take more",
            buf.len()
        ))
    })
}

/// The horizontal undo, reading samples in one byte order and writing them in
/// another.
fn undo(buf: &mut [u8], cols: u32, rows: u32, spp: u8, sample_type: SampleType, load_big: bool, store_big: bool) -> Result<()> {
    if sample_type.is_float() {
        return Err(Error::UnsupportedFormat(
            "horizontal predictor (2) on float samples; expected float predictor (3)".into(),
        ));
    }
    let w = sample_type.bytes();
    if spp == 0 {
        return Err(Error::InvalidFormat("predictor with SamplesPerPixel=0".into()));
    }
    let (row_bytes, bytes) = rows_of(buf, cols, rows, spp, w)?;
    let spp = spp as usize;
    if bytes == 0 {
        return Ok(());
    }
    if !matches!(w, 1 | 2 | 4) {
        return Err(Error::UnsupportedFormat(format!(
            "horizontal predictor on {w}-byte integer samples"
        )));
    }
    let rows = buf[..bytes].chunks_exact_mut(row_bytes);
    if w == 1 && matches!(spp, 1..=4) {
        for row in rows {
            petunia_kernels::filter::prefix_sum_u8(spp, row);
        }
        return Ok(());
    }
    if w == 2 && matches!(spp, 1..=4) && load_big == store_big && load_big == cfg!(target_endian = "big") {
        for row in rows {
            petunia_kernels::filter::prefix_sum_u16_ne(spp, row);
        }
        return Ok(());
    }
    // Both byte orders are fixed per tile, so the loop is chosen once with
    // them compiled in. Testing them per sample costs nearly three times the
    // undo itself.
    macro_rules! pick {
        ($load:literal, $store:literal) => {
            match (w, spp) {
                (2, 1) => Some(accumulate::<u16, 2, 1, $load, $store> as fn(&mut [u8])),
                (2, 2) => Some(accumulate::<u16, 2, 2, $load, $store>),
                (2, 3) => Some(accumulate::<u16, 2, 3, $load, $store>),
                (2, 4) => Some(accumulate::<u16, 2, 4, $load, $store>),
                (4, 1) => Some(accumulate::<u32, 4, 1, $load, $store>),
                (4, 2) => Some(accumulate::<u32, 4, 2, $load, $store>),
                (4, 3) => Some(accumulate::<u32, 4, 3, $load, $store>),
                (4, 4) => Some(accumulate::<u32, 4, 4, $load, $store>),
                _ => None,
            }
        };
    }
    let fast: Option<fn(&mut [u8])> = match (load_big, store_big) {
        (false, false) => pick!(false, false),
        (false, true) => pick!(false, true),
        (true, false) => pick!(true, false),
        (true, true) => pick!(true, true),
    };
    match fast {
        Some(f) => rows.for_each(f),
        None => rows.for_each(|row| accumulate_any(row, w, spp, load_big, store_big)),
    }
    Ok(())
}

/// One integer sample type the horizontal predictor accumulates.
trait Sample<const W: usize>: Copy {
    fn load<const BIG: bool>(b: [u8; W]) -> Self;
    fn store<const BIG: bool>(self) -> [u8; W];
    fn add(self, other: Self) -> Self;
}

macro_rules! impl_sample {
    ($t:ty, $w:literal) => {
        impl Sample<$w> for $t {
            #[inline(always)]
            fn load<const BIG: bool>(b: [u8; $w]) -> Self {
                if BIG { <$t>::from_be_bytes(b) } else { <$t>::from_le_bytes(b) }
            }
            #[inline(always)]
            fn store<const BIG: bool>(self) -> [u8; $w] {
                if BIG { self.to_be_bytes() } else { self.to_le_bytes() }
            }
            #[inline(always)]
            fn add(self, other: Self) -> Self {
                self.wrapping_add(other)
            }
        }
    };
}

impl_sample!(u16, 2);
impl_sample!(u32, 4);

/// Running sum along one row of `N`-channel pixels of `W`-byte samples, read
/// big-endian when `LOAD` is set and written big-endian when `STORE` is.
///
/// The `N` per-channel sums stay in registers across the row, so each sample
/// costs one add rather than a reload of the sample just written.
fn accumulate<T: Sample<W>, const W: usize, const N: usize, const LOAD: bool, const STORE: bool>(row: &mut [u8]) {
    let (samples, _) = row.as_chunks_mut::<W>();
    let (pixels, _) = samples.as_chunks_mut::<N>();
    let Some((first, rest)) = pixels.split_first_mut() else { return };
    let mut sum = first.map(|b| T::load::<LOAD>(b));
    if LOAD != STORE {
        for (s, cell) in sum.iter().zip(first.iter_mut()) {
            *cell = s.store::<STORE>();
        }
    }
    for px in rest {
        for (s, cell) in sum.iter_mut().zip(px.iter_mut()) {
            *s = s.add(T::load::<LOAD>(*cell));
            *cell = s.store::<STORE>();
        }
    }
}

/// [`accumulate`] for any sample width and channel count, one sample at a
/// time.
fn accumulate_any(row: &mut [u8], w: usize, spp: usize, big: bool, store_big: bool) {
    if big != store_big && w > 1 {
        // Accumulate in the file's order, then reorder the whole row.
        accumulate_any(row, w, spp, big, big);
        for sample in row.chunks_exact_mut(w) {
            sample.reverse();
        }
        return;
    }
    let row_samples = row.len() / w;
    match w {
        1 => {
            for i in spp..row_samples {
                row[i] = row[i].wrapping_add(row[i - spp]);
            }
        }
        2 => {
            for i in spp..row_samples {
                let prev = read_u16(&row[(i - spp) * 2..], big);
                let cur = read_u16(&row[i * 2..], big);
                write_u16(&mut row[i * 2..], cur.wrapping_add(prev), big);
            }
        }
        _ => {
            for i in spp..row_samples {
                let prev = read_u32(&row[(i - spp) * 4..], big);
                let cur = read_u32(&row[i * 4..], big);
                write_u32(&mut row[i * 4..], cur.wrapping_add(prev), big);
            }
        }
    }
}

/// Undo the floating-point predictor (tag 317 = 3) in place.
///
/// Each row takes two passes. The first undoes the byte-wise horizontal
/// difference at a stride of `spp` bytes, and the second re-interleaves the
/// most-significant-first byte planes into host byte order. `w` is the sample
/// byte width, 4 for f32 and 8 for f64.
/// Emits host-order bytes, so the caller must not byte-swap afterwards.
///
/// # Errors
///
/// [`Error::UnsupportedFormat`] for any other width, and
/// [`Error::InvalidFormat`] for `spp` 0 or a `buf` shorter than the rows.
pub fn undo_float(
    buf: &mut [u8],
    cols: u32,
    rows: u32,
    spp: u8,
    w: usize,
) -> Result<()> {
    if w != 4 && w != 8 {
        return Err(Error::UnsupportedFormat(format!(
            "float predictor on {w}-byte samples (expected 4 or 8)"
        )));
    }
    if spp == 0 {
        return Err(Error::InvalidFormat("predictor with SamplesPerPixel=0".into()));
    }
    let (row_bytes, bytes) = rows_of(buf, cols, rows, spp, w)?;
    let spp = spp as usize;
    if bytes == 0 {
        return Ok(());
    }
    thread_local! {
        static FLOAT_TMP: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    FLOAT_TMP.with(|cell| {
        let mut scratch = cell.borrow_mut();
        if scratch.len() < row_bytes {
            scratch.resize(row_bytes, 0);
        }
        let tmp = &mut scratch[..row_bytes];
        for row in buf[..bytes].chunks_exact_mut(row_bytes) {
            // (A) horizontal byte accumulate across the whole row, stride = spp.
            petunia_kernels::filter::prefix_sum_u8(spp, row);
            // (B) de-planarize: plane 0 holds the most-significant byte of every
            // sample; unshuffle into host byte order.
            tmp.copy_from_slice(row);
            petunia_kernels::shuffle::unshuffle_be_to_host(w, tmp, row);
        }
        if scratch.capacity() > 1 << 20 {
            *scratch = Vec::new();
        }
    });
    Ok(())
}

#[inline]
fn read_u16(b: &[u8], big: bool) -> u16 {
    let a = [b[0], b[1]];
    if big { u16::from_be_bytes(a) } else { u16::from_le_bytes(a) }
}

#[inline]
fn write_u16(b: &mut [u8], v: u16, big: bool) {
    b[..2].copy_from_slice(&if big { v.to_be_bytes() } else { v.to_le_bytes() });
}

#[inline]
fn read_u32(b: &[u8], big: bool) -> u32 {
    let a = [b[0], b[1], b[2], b[3]];
    if big { u32::from_be_bytes(a) } else { u32::from_le_bytes(a) }
}

#[inline]
fn write_u32(b: &mut [u8], v: u32, big: bool) {
    b[..4].copy_from_slice(&if big { v.to_be_bytes() } else { v.to_le_bytes() });
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- Horizontal, encode a known row then assert undo recovers it. ---

    #[test]
    fn horizontal_specialised_paths_match_the_generic_walk() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u8
        };
        for (st, w) in [(SampleType::U8, 1), (SampleType::U16, 2), (SampleType::U32, 4)] {
            for spp in 1..=6usize {
                for big in [false, true] {
                    let (cols, rows) = (37usize, 3usize);
                    let data: Vec<u8> = (0..cols * rows * spp * w).map(|_| next()).collect();
                    let mut fast = data.clone();
                    undo_horizontal(&mut fast, cols as u32, rows as u32, spp as u8, st, big)
                        .unwrap();
                    let mut slow = data.clone();
                    for row in slow.chunks_exact_mut(cols * spp * w) {
                        accumulate_any(row, w, spp, big, big);
                    }
                    assert_eq!(fast, slow, "w={w} spp={spp} big={big}");
                    // The host-order form is the file-order one, swabbed.
                    let mut host = data.clone();
                    undo_horizontal_to_host(&mut host, cols as u32, rows as u32, spp as u8, st, big).unwrap();
                    if big != cfg!(target_endian = "big") {
                        slow.chunks_exact_mut(w).for_each(<[u8]>::reverse);
                    }
                    assert_eq!(host, slow, "to host: w={w} spp={spp} big={big}");
                    let mut any = data.clone();
                    for row in any.chunks_exact_mut(cols * spp * w) {
                        accumulate_any(row, w, spp, big, cfg!(target_endian = "big"));
                    }
                    assert_eq!(any, slow, "generic to host: w={w} spp={spp} big={big}");
                }
            }
        }
    }

    fn diff_horizontal_u8(orig: &[u8], cols: usize, rows: usize, spp: usize) -> Vec<u8> {
        let mut out = orig.to_vec();
        let row_samples = cols * spp;
        for r in 0..rows {
            let row = &mut out[r * row_samples..(r + 1) * row_samples];
            // Difference right-to-left so we read original neighbours.
            for i in (spp..row_samples).rev() {
                row[i] = row[i].wrapping_sub(row[i - spp]);
            }
        }
        out
    }

    #[test]
    fn horizontal_u8_single_channel_roundtrip() {
        let cols = 5;
        let rows = 2;
        let orig: Vec<u8> = (0..(cols * rows) as u8).map(|v| v.wrapping_mul(7)).collect();
        let mut enc = diff_horizontal_u8(&orig, cols, rows, 1);
        undo_horizontal(&mut enc, cols as u32, rows as u32, 1, SampleType::U8, false)
            .unwrap();
        assert_eq!(enc, orig);
    }

    #[test]
    fn horizontal_u8_two_channels_is_per_channel() {
        // spp=2: differencing must couple sample i with sample i-2, not i-1.
        let cols = 4;
        let rows = 1;
        let spp = 2;
        let orig: Vec<u8> = vec![10, 200, 12, 190, 14, 180, 16, 170];
        let mut enc = diff_horizontal_u8(&orig, cols, rows, spp);
        undo_horizontal(
            &mut enc,
            cols as u32,
            rows as u32,
            spp as u8,
            SampleType::U8,
            false,
        )
        .unwrap();
        assert_eq!(enc, orig);
    }

    #[test]
    fn horizontal_u16_roundtrip_both_orders() {
        let cols = 6;
        let rows = 2;
        let orig: Vec<u16> = (0..(cols * rows) as u16).map(|v| v.wrapping_mul(1234)).collect();
        for big in [false, true] {
            // Encode: horizontal difference in that byte order, packed to bytes.
            let mut samples = orig.clone();
            for r in 0..rows {
                let row = &mut samples[r * cols..(r + 1) * cols];
                for i in (1..cols).rev() {
                    row[i] = row[i].wrapping_sub(row[i - 1]);
                }
            }
            let mut enc = Vec::new();
            for &v in &samples {
                enc.extend_from_slice(&if big { v.to_be_bytes() } else { v.to_le_bytes() });
            }
            undo_horizontal(&mut enc, cols as u32, rows as u32, 1, SampleType::U16, big)
                .unwrap();
            let decoded: Vec<u16> = enc
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| if big { u16::from_be_bytes(*c) } else { u16::from_le_bytes(*c) })
                .collect();
            assert_eq!(decoded, orig, "big={big}");
        }
    }

    #[test]
    fn horizontal_u32_roundtrip() {
        let cols = 3;
        let rows = 2;
        let orig: Vec<u32> = vec![7, 700_000, 42, 3, 1_000_000, 9];
        let mut samples = orig.clone();
        for r in 0..rows {
            let row = &mut samples[r * cols..(r + 1) * cols];
            for i in (1..cols).rev() {
                row[i] = row[i].wrapping_sub(row[i - 1]);
            }
        }
        let mut enc: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        undo_horizontal(&mut enc, cols as u32, rows as u32, 1, SampleType::U32, false)
            .unwrap();
        let decoded: Vec<u32> =
            enc.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        assert_eq!(decoded, orig);
    }

    /// A buffer a byte short of its rows is an error that leaves it alone, as
    /// are dimensions no buffer holds. Bytes past the rows are not touched.
    #[test]
    fn a_buffer_shorter_than_its_rows_is_refused() {
        let undo = |buf: &mut [u8], cols, rows, st: SampleType| match st {
            SampleType::F32 | SampleType::F64 => undo_float(buf, cols, rows, 3, st.bytes()),
            _ => undo_horizontal(buf, cols, rows, 3, st, true)
                .and_then(|()| undo_horizontal_to_host(buf, cols, rows, 3, st, true)),
        };
        for st in [SampleType::U8, SampleType::U16, SampleType::U32, SampleType::F32, SampleType::F64] {
            let need = 5 * 3 * st.bytes() * 4;
            for len in [0, 1, need / 2, need - 1] {
                let mut buf = vec![3u8; len];
                let e = undo(&mut buf, 5, 4, st).unwrap_err();
                assert!(matches!(&e, Error::InvalidFormat(m) if m.contains("4 rows of 5 pixels")), "{st:?}, {len} bytes: {e}");
                assert!(buf.iter().all(|&b| b == 3));
            }
            assert!(undo(&mut [0; 64], u32::MAX, u32::MAX, st).is_err());
            assert!(undo(&mut [], 5, 0, st).is_ok() && undo(&mut [], 0, 5, st).is_ok(), "no pixels need no bytes");
            let mut long = vec![3u8; need + 7];
            undo(&mut long, 5, 4, st).unwrap();
            assert_eq!(long[need..], [3; 7]);
        }
    }

    #[test]
    fn horizontal_rejects_float() {
        let mut buf = vec![0u8; 16];
        assert!(
            undo_horizontal(&mut buf, 2, 1, 2, SampleType::F32, false).is_err()
        );
    }

    // --- Float predictor: encode with the inverse of the undo, roundtrip. ---

    fn encode_float(orig_bytes: &[u8], cols: usize, rows: usize, spp: usize, w: usize) -> Vec<u8> {
        let row_samples = cols * spp;
        let row_bytes = row_samples * w;
        let mut out = vec![0u8; orig_bytes.len()];
        for r in 0..rows {
            let src = &orig_bytes[r * row_bytes..(r + 1) * row_bytes];
            let dst = &mut out[r * row_bytes..(r + 1) * row_bytes];
            // (B') planarize: most-significant byte plane first.
            for s in 0..row_samples {
                for b in 0..w {
                    let host = if cfg!(target_endian = "big") { b } else { w - 1 - b };
                    dst[b * row_samples + s] = src[s * w + host];
                }
            }
            // (A') byte-wise horizontal difference, stride = spp.
            for i in (spp..row_bytes).rev() {
                dst[i] = dst[i].wrapping_sub(dst[i - spp]);
            }
        }
        out
    }

    #[test]
    fn float_f32_roundtrip() {
        let cols = 4;
        let rows = 2;
        let spp = 3;
        let vals: Vec<f32> = (0..(cols * rows * spp))
            .map(|i| (i as f32) * 1.5 - 3.25)
            .collect();
        let orig: Vec<u8> = vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let mut enc = encode_float(&orig, cols, rows, spp, 4);
        undo_float(&mut enc, cols as u32, rows as u32, spp as u8, 4).unwrap();
        assert_eq!(enc, orig);
    }

    #[test]
    fn float_f64_roundtrip() {
        let cols = 3;
        let rows = 2;
        let spp = 1;
        let vals: Vec<f64> = (0..(cols * rows)).map(|i| (i as f64) * 0.5 + 1.0).collect();
        let orig: Vec<u8> = vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let mut enc = encode_float(&orig, cols, rows, spp, 8);
        undo_float(&mut enc, cols as u32, rows as u32, spp as u8, 8).unwrap();
        assert_eq!(enc, orig);
    }
}
