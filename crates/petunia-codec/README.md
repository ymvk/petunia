# petunia-codec

Stateless JPEG, WebP, PNG, LZW, DEFLATE, PackBits and TIFF predictor primitives for the petunia readers and writers.

## Usage

Each codec is a Cargo feature, and none is on by default.

```rust
use petunia_codec::jpeg::{self, Channels};
use petunia_core::SampleType;

// Decode a JPEG to 8-bit RGB; the last argument caps width and height
let bytes = std::fs::read("tile.jpg")?;
let tile = jpeg::decode(&bytes, Channels::Rgb, 65535)?;

// Decode a TIFF tile with a separate `JPEGTables` prefix; Aperio's YCbCr-tagged RGB needs `RgbNoConvert`
let tables = std::fs::read("jpegtables.bin")?;
let body = std::fs::read("tile-body.bin")?;
let tile = jpeg::decode_with_tables(&tables, &body, Channels::RgbNoConvert, 65535)?;

// Decode a WebP tile to RGB or RGBA
let webp = petunia_codec::webp::decode(&std::fs::read("tile.webp")?)?;

// Decode TIFF-variant LZW, zlib-wrapped DEFLATE and bare DEFLATE to bytes
let strip = std::fs::read("strip.bin")?;
let a = petunia_codec::lzw::decode_tiff(&strip)?;
let b = petunia_codec::deflate::inflate_zlib(&strip)?;
let c = petunia_codec::deflate::inflate_raw(&strip)?;

// Decode PackBits, which carries no end marker, to a known output length
let mut d = petunia_codec::packbits::decode(&strip, 256 * 256 * 3)?;

// Undo TIFF Predictor 2 in place on 256x256 RGB u8 samples in file byte order
petunia_codec::predictor::undo_horizontal(&mut d, 256, 256, 3, SampleType::U8, false)?;

// Encode LZW and zlib, for the writers
let lzw = petunia_codec::lzw::encode_tiff(&d)?;
let zlib = petunia_codec::deflate::compress_zlib(&d, 6);

// Encode an `Array` as a JPEG at quality 90 or as a PNG, each with a 0.25 µm pixel size
let jpg = jpeg::encode(&tile, 90, Some((0.25, 0.25)))?;
let png = petunia_codec::png::encode(&tile, Some((0.25, 0.25)))?;
```

`predictor::undo_float` undoes Predictor 3 and leaves the samples in host byte order.

## Coverage

| Feature | Supported |
| --- | --- |
| `jpeg` | Baseline, extended and progressive JPEG; RGB, RGB without colour transform, and luma output; `JPEGTables` prefixes; a rectangle decoded into a region's rows; ICC profiles; baseline encode of grey or RGB |
| `png` | Encode of 1 to 4 channels at 8 or 16 bits, with the pixel size |
| `jpeg2000` | JPEG 2000 and HTJ2K tiles, with the colour transforms their containers leave to the reader |
| `webp` | Lossy and lossless WebP, for TIFF compression 50001 |
| `lzw` | TIFF-variant LZW decode and encode |
| `deflate` | zlib and raw DEFLATE inflate, zlib compression |
| `packbits` | PackBits, for TIFF 32773 and DICOM RLE segments |
| `predictor` | TIFF Predictor 2 (horizontal) and 3 (floating point) undo |

## Dependencies

`petunia-core` and `petunia-kernels`, plus `petunia-jpeg` (`jpeg`), `petunia-jpeg2000` (`jpeg2000`), `weezl` (`lzw`), `miniz_oxide` (`deflate`, for compression only), and `petunia-webp` (`webp`).
