# petunia-jpeg2000

A pure-Rust JPEG 2000 Part 1 decoder for the tiles whole-slide readers pull from SVS, OME-TIFF, DICOM and VSI files.

## Usage

```rust
use petunia_jpeg2000::{decode_any, decode_tile_u16, decode_tile_u8, with_threads};

// Decode a raw codestream or JP2 file to interleaved 8-bit gray or RGB, upsampling subsampled components
let bytes = std::fs::read("tile.j2k")?;
let tile = decode_tile_u8(&bytes)?;
println!("{}x{} {} components", tile.width, tile.height, tile.components);

// Keep depths above 8 bits as little-endian u16 samples, scaled to the full 16-bit range
let wide = decode_tile_u16(&bytes)?;

// Decode one tile's code-blocks on up to 8 threads; pass 1 inside a parallel tile walk
let tile = with_threads(8, || decode_tile_u8(&bytes))?;

// Get raw i32 samples per component, at each component's own subsampled grid
let image = decode_any(&bytes)?;
for c in &image.components {
    println!("{}x{} {}-bit signed={}", c.width, c.height, c.bit_depth, c.is_signed);
}
```

A tile whose `mct_applied` is false still holds the codestream's own colour space, such as YCbCr.

## Coverage

| Area | Supported |
| --- | --- |
| Container | Raw codestream, JP2 (`ftyp`, `jp2h`, `ihdr`, `colr`, `cdef`, `jp2c`) |
| Main header | `SIZ`, `COD`, `COC`, `QCD`, `QCC`, `RGN`, `POC`, `COM`, `PPM`, `TLM`, `PLM`, `CRG`, `CAP` |
| Tile parts | `SOT`, `SOD`, `EOC`, per-tile `COD`, `COC`, `QCD`, `QCC`, `RGN`, `POC`, `PPT`, `PLT`, `SOP`, `EPH` |
| Block coding | MQ and raw bypass, the `LAZY`, `RESET`, `TERMALL`, `VSC`, `SEGSYM` and `PTERM` style bits, HTJ2K (T.814) code-blocks |
| Transforms | Reversible 5-3 and irreversible 9-7 DWT, RCT, ICT, DC level shift, `RGN` MAXSHIFT ROI |
| Samples | Bit depths 1 to 16, signed and unsigned, arbitrary component subsampling, per-component `COC` overrides |
| Progression | LRCP, RLCP, RPCL, PCRL, CPRL, multi-entry `POC` |
| Performance | SIMD hot paths (AVX2, SSE2, NEON), code-block-parallel Tier-1 |

## Dependencies

`petunia-macros`, `wide`, `multiversion` and `smallvec`.
