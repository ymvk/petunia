# petunia-webp

A pure-Rust WebP (RFC 9649) decoder for still images held in memory, as TIFF WebP tiles (compression 50001) store them.

## Usage

```rust
use petunia_webp::{decode, decode_into, info, Channels};

let file = std::fs::read("tile.webp")?;

// The headers alone
let i = info(&file)?;
println!("{}x{}, alpha flag {}, lossy {}", i.width, i.height, i.alpha, i.lossy);

// Decode into a new RGB buffer
let (i, rgb) = decode(&file, Channels::Rgb)?;
assert_eq!(rgb.len(), i.width as usize * i.height as usize * 3);

// Decode into a buffer of your own, four bytes a pixel
let mut rgba = vec![0u8; i.width as usize * i.height as usize * 4];
decode_into(&file, Channels::Rgba, &mut rgba)?;
```

## Coverage

| Area | Supported |
| --- | --- |
| Container | Simple lossy and lossless files, extended (`VP8X`) files with metadata chunks |
| Lossless | Every transform, colour cache, group map; RGBA output keeps the alpha the pixels store |
| Lossy | Key frames with segments, both loop filters and up to eight token partitions |
| Alpha | `ALPH` raw or lossless, with any of its prediction filters |
| Output | Interleaved RGB or RGBA, upsampled and converted as the format's reference decoder does by default |

## Dependencies

`petunia-kernels`, for the vector inverse transform, loop filter and colour
conversion of lossy images and the gradient predictors of lossless ones, and
`petunia-macros`, for the copy of the decoding modules built for x86-64-v3.
