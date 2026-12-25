// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Baseline JPEG encoding, for exporting an image. It follows the sequential
//! DCT process of T.81, with the example quantization and Huffman tables of
//! its Annex K.
//!
//! Grayscale is one component; colour is converted to Y'CbCr as JFIF defines
//! it, with chroma halved in both directions (4:2:0) or kept whole (4:4:4).
//! The quality scales the quantization tables the way most encoders read the
//! number, so 90 is near-transparent for tissue and 75 a typical web image.
//! The image is encoded one row of MCUs at a time, so the working memory is a
//! band of the image, not a copy of it.

use crate::error::Error;
use crate::markers::UNZIGZAG;

/// How to encode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeOptions {
    /// 1 to 100; higher keeps more detail in a larger file.
    pub quality: u8,
    /// Halve the chroma resolution in both directions (4:2:0), which most
    /// photographic JPEG does; otherwise keep it whole (4:4:4).
    pub subsample: bool,
    /// The pixel density to record in the JFIF segment, in dots per
    /// centimetre along x and y; `None` records an aspect ratio of 1:1.
    pub density: Option<(u16, u16)>,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        EncodeOptions { quality: 90, subsample: true, density: None }
    }
}

const LUMA_Q: [u16; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69,
    56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104,
    113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];
const CHROMA_Q: [u16; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99,
    99, 47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

const DC_LUMA_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const DC_CHROMA_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const DC_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
pub(crate) const AC_LUMA_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D];
pub(crate) const AC_LUMA_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61,
    0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52,
    0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25,
    0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45,
    0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64,
    0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83,
    0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
    0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6,
    0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3,
    0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8,
    0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
];
pub(crate) const AC_CHROMA_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
pub(crate) const AC_CHROMA_VALS: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61,
    0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33,
    0x52, 0xF0, 0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18,
    0x19, 0x1A, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44,
    0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63,
    0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A,
    0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97,
    0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4,
    0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA,
    0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7,
    0xE8, 0xE9, 0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
];

/// A Huffman table as codes and code lengths, indexed by symbol.
pub(crate) struct Codes {
    code: [u16; 256],
    size: [u8; 256],
}

impl Codes {
    /// The canonical codes T.81 C.2 assigns a table's code-length counts.
    pub(crate) fn new(bits: &[u8; 16], vals: &[u8]) -> Codes {
        let mut out = Codes { code: [0; 256], size: [0; 256] };
        let (mut code, mut k) = (0u16, 0usize);
        for (len, &count) in bits.iter().enumerate() {
            for _ in 0..count {
                out.code[vals[k] as usize] = code;
                out.size[vals[k] as usize] = len as u8 + 1;
                code += 1;
                k += 1;
            }
            code <<= 1;
        }
        out
    }
}

/// Entropy-coded output, with a 0x00 stuffed after every 0xFF byte.
#[derive(Default)]
pub(crate) struct Bits {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl Bits {
    pub(crate) fn put(&mut self, value: u32, size: u32) {
        self.acc = (self.acc << size) | u64::from(value & ((1u32 << size) - 1));
        self.n += size;
        while self.n >= 8 {
            self.n -= 8;
            let byte = (self.acc >> self.n) as u8;
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0);
            }
        }
    }

    pub(crate) fn symbol(&mut self, codes: &Codes, symbol: u8) {
        self.put(u32::from(codes.code[symbol as usize]), u32::from(codes.size[symbol as usize]));
    }

    /// Pad the last byte with 1 bits, as T.81 F.1.2.3 has it.
    pub(crate) fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            let pad = 8 - self.n;
            self.put((1 << pad) - 1, pad);
        }
        self.out
    }
}

/// One component's tables and the DC value its last block coded.
struct Component<'a> {
    quant: [f32; 64],
    dc: &'a Codes,
    ac: &'a Codes,
    prev: i32,
}

/// The quantization table `base` scaled to `quality`, in natural order.
fn quant(base: &[u16; 64], quality: u8) -> [u16; 64] {
    let q = u32::from(quality.clamp(1, 100));
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    base.map(|b| ((u32::from(b) * scale + 50) / 100).clamp(1, 255) as u16)
}

/// The DCT basis, where `cos[u][x]` is `C(u) cos((2x + 1) u pi / 16) / 2`.
fn basis() -> [[f32; 8]; 8] {
    let mut out = [[0f32; 8]; 8];
    for (u, row) in out.iter_mut().enumerate() {
        let c = if u == 0 { std::f32::consts::FRAC_1_SQRT_2 } else { 1.0 };
        for (x, v) in row.iter_mut().enumerate() {
            *v = 0.5 * c * (((2 * x + 1) as f32 * u as f32 * std::f32::consts::PI) / 16.0).cos();
        }
    }
    out
}

/// The magnitude category of a coefficient, and its bits as T.81 F.1.2.1
/// writes them. Those are the low bits of the value, or of the value less one
/// when it is negative.
fn category(v: i32) -> (u32, u32) {
    let cat = 32 - v.unsigned_abs().leading_zeros();
    let bits = if v < 0 { (v - 1) as u32 } else { v as u32 };
    (cat, bits & ((1u32 << cat) - 1))
}

/// Transform, quantize and code one 8x8 block of level-shifted samples.
fn block(samples: &[f32; 64], cos: &[[f32; 8]; 8], comp: &mut Component<'_>, out: &mut Bits) {
    let mut rows = [0f32; 64];
    for y in 0..8 {
        for u in 0..8 {
            rows[y * 8 + u] = (0..8).map(|x| cos[u][x] * samples[y * 8 + x]).sum();
        }
    }
    let mut zz = [0i32; 64];
    for (k, z) in zz.iter_mut().enumerate() {
        let n = UNZIGZAG[k];
        let (v, u) = (n / 8, n % 8);
        let f: f32 = (0..8).map(|y| cos[v][y] * rows[y * 8 + u]).sum();
        // Baseline AC coefficients are at most ten bits.
        *z = ((f / comp.quant[n]).round() as i32).clamp(-1023, 1023);
    }
    let dc = (zz[0] as f32).round() as i32;
    let (cat, bits) = category(dc - comp.prev);
    comp.prev = dc;
    out.symbol(comp.dc, cat as u8);
    if cat > 0 {
        out.put(bits, cat);
    }
    let mut run = 0u8;
    for &v in &zz[1..] {
        if v == 0 {
            run += 1;
            continue;
        }
        while run > 15 {
            out.symbol(comp.ac, 0xF0);
            run -= 16;
        }
        let (cat, bits) = category(v);
        out.symbol(comp.ac, (run << 4) | cat as u8);
        out.put(bits, cat);
        run = 0;
    }
    if run > 0 {
        out.symbol(comp.ac, 0x00);
    }
}

/// Encode `width x height` 8-bit pixels of `channels` interleaved samples, 1
/// for grayscale or 3 for RGB, as a baseline JPEG.
///
/// # Errors
///
/// [`Error::Output`] for a channel count other than 1 or 3, a buffer that does
/// not hold the image, or a side of 0 or past 65,535.
pub fn encode(
    pixels: &[u8],
    width: u32,
    height: u32,
    channels: u32,
    opts: &EncodeOptions,
) -> Result<Vec<u8>, Error> {
    if channels != 1 && channels != 3 {
        return Err(Error::Output("a JPEG holds one or three channels"));
    }
    if width == 0 || height == 0 || width > 65535 || height > 65535 {
        return Err(Error::Output("a JPEG side is 1 to 65,535 pixels"));
    }
    let (w, h, n) = (width as usize, height as usize, channels as usize);
    if pixels.len() != w * h * n {
        return Err(Error::Output("the buffer does not hold width x height x channels samples"));
    }
    let colour = channels == 3;
    let sub = colour && opts.subsample;
    let luma = quant(&LUMA_Q, opts.quality);
    let chroma = quant(&CHROMA_Q, opts.quality);

    let mut out = vec![0xFF, 0xD8];
    // JFIF 1.01, with the density in dots per centimetre when there is one.
    let (units, dx, dy) = match opts.density {
        Some((x, y)) if x > 0 && y > 0 => (2u8, x, y),
        _ => (0, 1, 1),
    };
    out.extend_from_slice(&[0xFF, 0xE0, 0, 16, b'J', b'F', b'I', b'F', 0, 1, 1, units]);
    out.extend_from_slice(&dx.to_be_bytes());
    out.extend_from_slice(&dy.to_be_bytes());
    out.extend_from_slice(&[0, 0]);
    let tables: &[&[u16; 64]] = if colour { &[&luma, &chroma] } else { &[&luma] };
    out.extend_from_slice(&[0xFF, 0xDB]);
    out.extend_from_slice(&((2 + 65 * tables.len()) as u16).to_be_bytes());
    for (id, t) in tables.iter().enumerate() {
        out.push(id as u8);
        out.extend((0..64).map(|k| t[UNZIGZAG[k]] as u8));
    }
    let comps: &[(u8, u8, u8)] = match (colour, sub) {
        (false, _) => &[(1, 0x11, 0)],
        (true, true) => &[(1, 0x22, 0), (2, 0x11, 1), (3, 0x11, 1)],
        (true, false) => &[(1, 0x11, 0), (2, 0x11, 1), (3, 0x11, 1)],
    };
    out.extend_from_slice(&[0xFF, 0xC0]);
    out.extend_from_slice(&((8 + 3 * comps.len()) as u16).to_be_bytes());
    out.push(8);
    out.extend_from_slice(&(height as u16).to_be_bytes());
    out.extend_from_slice(&(width as u16).to_be_bytes());
    out.push(comps.len() as u8);
    for &(id, hv, tq) in comps {
        out.extend_from_slice(&[id, hv, tq]);
    }
    let mut dht: Vec<(u8, &[u8; 16], &[u8])> =
        vec![(0x00, &DC_LUMA_BITS, &DC_VALS), (0x10, &AC_LUMA_BITS, &AC_LUMA_VALS)];
    if colour {
        dht.extend([(0x01, &DC_CHROMA_BITS, &DC_VALS[..]), (0x11, &AC_CHROMA_BITS, &AC_CHROMA_VALS[..])]);
    }
    for (class, bits, vals) in dht {
        out.extend_from_slice(&[0xFF, 0xC4]);
        out.extend_from_slice(&((3 + 16 + vals.len()) as u16).to_be_bytes());
        out.push(class);
        out.extend_from_slice(bits);
        out.extend_from_slice(vals);
    }
    out.extend_from_slice(&[0xFF, 0xDA]);
    out.extend_from_slice(&((6 + 2 * comps.len()) as u16).to_be_bytes());
    out.push(comps.len() as u8);
    for &(id, _, tq) in comps {
        out.extend_from_slice(&[id, (tq << 4) | tq]);
    }
    out.extend_from_slice(&[0, 63, 0]);

    let (dc_l, ac_l) = (Codes::new(&DC_LUMA_BITS, &DC_VALS), Codes::new(&AC_LUMA_BITS, &AC_LUMA_VALS));
    let (dc_c, ac_c) =
        (Codes::new(&DC_CHROMA_BITS, &DC_VALS), Codes::new(&AC_CHROMA_BITS, &AC_CHROMA_VALS));
    let fq = |t: &[u16; 64]| t.map(f32::from);
    let mut y = Component { quant: fq(&luma), dc: &dc_l, ac: &ac_l, prev: 0 };
    let mut cb = Component { quant: fq(&chroma), dc: &dc_c, ac: &ac_c, prev: 0 };
    let mut cr = Component { quant: fq(&chroma), dc: &dc_c, ac: &ac_c, prev: 0 };
    let cos = basis();
    let mcu = if sub { 16 } else { 8 };
    let padded = w.div_ceil(mcu) * mcu;
    let mut bits = Bits { out: Vec::with_capacity(w * h * n / 8), acc: 0, n: 0 };
    // One band of MCU rows at a time, its edges repeating the last real row
    // and column so the padding codes cheaply and decodes away.
    let mut planes = vec![[0f32; 3]; padded * mcu];
    for band in (0..h).step_by(mcu) {
        for (r, row) in planes.chunks_exact_mut(padded).enumerate() {
            let sy = (band + r).min(h - 1);
            for (x, px) in row.iter_mut().enumerate() {
                let at = (sy * w + x.min(w - 1)) * n;
                *px = if colour {
                    let (r, g, b) = (f32::from(pixels[at]), f32::from(pixels[at + 1]), f32::from(pixels[at + 2]));
                    [
                        0.299 * r + 0.587 * g + 0.114 * b,
                        -0.168_736 * r - 0.331_264 * g + 0.5 * b + 128.0,
                        0.5 * r - 0.418_688 * g - 0.081_312 * b + 128.0,
                    ]
                } else {
                    [f32::from(pixels[at]), 128.0, 128.0]
                };
            }
        }
        // `step` is how many band pixels one block sample covers: 2 for
        // subsampled chroma, whose sample is the mean of a 2x2 square.
        let fill = |x0: usize, y0: usize, ch: usize, step: usize, dst: &mut [f32; 64]| {
            for by in 0..8 {
                for bx in 0..8 {
                    let mut sum = 0.0;
                    for dy in 0..step {
                        for dx in 0..step {
                            sum += planes[(y0 + by * step + dy) * padded + x0 + bx * step + dx][ch];
                        }
                    }
                    dst[by * 8 + bx] = sum / (step * step) as f32 - 128.0;
                }
            }
        };
        let mut samples = [0f32; 64];
        for x0 in (0..padded).step_by(mcu) {
            if sub {
                for (bx, by) in [(0, 0), (8, 0), (0, 8), (8, 8)] {
                    fill(x0 + bx, by, 0, 1, &mut samples);
                    block(&samples, &cos, &mut y, &mut bits);
                }
                fill(x0, 0, 1, 2, &mut samples);
                block(&samples, &cos, &mut cb, &mut bits);
                fill(x0, 0, 2, 2, &mut samples);
                block(&samples, &cos, &mut cr, &mut bits);
            } else {
                fill(x0, 0, 0, 1, &mut samples);
                block(&samples, &cos, &mut y, &mut bits);
                if colour {
                    fill(x0, 0, 1, 1, &mut samples);
                    block(&samples, &cos, &mut cb, &mut bits);
                    fill(x0, 0, 2, 1, &mut samples);
                    block(&samples, &cos, &mut cr, &mut bits);
                }
            }
        }
    }
    out.extend_from_slice(&bits.finish());
    out.extend_from_slice(&[0xFF, 0xD9]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Color, Options};

    /// Smooth colour gradients under a checkerboard of brightness, sized off
    /// the MCU grid. The edges are in brightness, as in tissue, since halved
    /// chroma cannot hold an edge of colour alone.
    fn picture(w: usize, h: usize, n: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(w * h * n);
        for y in 0..h {
            for x in 0..w {
                let edge = ((x / 7 + y / 5) % 2) * 50;
                let base = [x * 200 / w + edge, y * 200 / h + edge, 100 + edge];
                out.extend(base.iter().take(n).map(|&v| v as u8));
            }
        }
        out
    }

    fn psnr(a: &[u8], b: &[u8]) -> f64 {
        let mse = a.iter().zip(b).map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2)).sum::<f64>() / a.len() as f64;
        10.0 * (255.0f64 * 255.0 / mse.max(1e-12)).log10()
    }

    #[test]
    fn what_it_encodes_decodes_close_to_the_source() {
        for (n, subsample, color) in [(3, true, Color::Rgb), (3, false, Color::Rgb), (1, false, Color::Luma)] {
            let (w, h) = (77, 45);
            let src = picture(w, h, n);
            let opts = EncodeOptions { quality: 92, subsample, density: None };
            let jpeg = encode(&src, w as u32, h as u32, n as u32, &opts).unwrap();
            let img = crate::decode(&jpeg, &Options { color, max_dim: 1 << 16, strict: true }).unwrap();
            assert_eq!((img.width, img.height, img.channels), (w as u32, h as u32, n as u32));
            let db = psnr(&src, &img.pixels);
            assert!(db > 30.0, "{n} channels, subsample {subsample}: {db:.1} dB");
        }
    }

    #[test]
    fn a_higher_quality_is_larger_and_closer() {
        let (w, h) = (64, 48);
        let src = picture(w, h, 3);
        let at = |q| {
            let jpeg = encode(&src, w as u32, h as u32, 3, &EncodeOptions { quality: q, ..Default::default() }).unwrap();
            let img = crate::decode(&jpeg, &Options { color: Color::Rgb, max_dim: 1 << 16, strict: true }).unwrap();
            (jpeg.len(), psnr(&src, &img.pixels))
        };
        let (low, high) = (at(30), at(95));
        assert!(high.0 > low.0 && high.1 > low.1, "q30 {low:?} vs q95 {high:?}");
    }

    #[test]
    fn the_density_is_recorded_in_dots_per_centimetre() {
        let jpeg = encode(&[0; 8 * 8], 8, 8, 1, &EncodeOptions { density: Some((40000, 40000)), ..Default::default() }).unwrap();
        assert_eq!(&jpeg[6..11], b"JFIF\0");
        assert_eq!(jpeg[13], 2);
        assert_eq!(u16::from_be_bytes([jpeg[14], jpeg[15]]), 40000);
    }

    #[test]
    fn bad_inputs_are_refused() {
        let opts = EncodeOptions::default();
        assert!(encode(&[0; 8], 2, 2, 2, &opts).is_err());
        assert!(encode(&[0; 3], 2, 2, 1, &opts).is_err());
        assert!(encode(&[], 0, 2, 1, &opts).is_err());
    }
}
