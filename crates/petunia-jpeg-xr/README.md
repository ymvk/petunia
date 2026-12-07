# petunia-jpeg-xr

A pure-Rust JPEG XR (ITU-T T.832) decoder for the compression-4 subblocks of Zeiss CZI files.

## Usage

```rust
use petunia_jpeg_xr::{decode, decode_headers, decode_tile_u16, decode_tile_u8};

// Decode a bare codestream or Annex A file to interleaved 8-bit RGB; 16-bit samples keep their high byte
let bytes = std::fs::read("subblock.jxr")?;
let tile = decode_tile_u8(&bytes)?;
println!("{}x{} {} components", tile.width, tile.height, tile.components);

// Keep the full range of a `BD16` codestream as little-endian u16 samples
let wide = decode_tile_u16(&bytes)?;

// Parse only the headers, down to the tile index table
let (coded, codestream) = decode_headers(&bytes)?;
println!("{}x{}", coded.image.width, coded.image.height);

// Decode in the codestream's own channel order, with no output width chosen
let (header, components, samples) = decode(&bytes)?;
```

The channel order comes from the Annex A pixel-format GUID, and a bare codestream reads as RGB.

## Coverage

| Area | Supported |
| --- | --- |
| Container | Bare codestream (`WMPHOTO`), Annex A tag-based file, a separate alpha codestream as a trailing channel, RGB or BGR order from the pixel-format GUID |
| Codestream | Frequency mode with an index table, overlap modes 0 and 1 |
| Internal colour | `YONLY`, `YUV444`, `YUVK`, `NCOMPONENT` |
| Output depth | `BD5`, `BD8`, `BD10`, `BD16` |
| Entropy | Adaptive VLC tables and context models; DC, lowpass, highpass and flexbits bands |

## Dependencies

`petunia-macros`.
