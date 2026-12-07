# petunia-blosc

A pure-Rust reader and writer of Blosc frames, the chunks Zarr stores under the `blosc` codec.

## Usage

```rust
use petunia_blosc::{Compressor, Options, Shuffle, decode_range, decode_to_vec, encode, header};

// Write 16-bit pixels as zstd blocks over their bit shuffle
let pixels: Vec<u8> = (0..1u32 << 16).flat_map(|v| (v as u16).to_le_bytes()).collect();
let options = Options { compressor: Compressor::Zstd, level: 5, shuffle: Shuffle::Bit, typesize: 2, block_size: 0 };
let frame = encode(&pixels, &options);

// Read the frame back whole, at most 64 MiB
let back = decode_to_vec(&frame, 64 << 20)?;
assert_eq!(back, pixels);

// Read bytes 1000 to 2000 of it, decoding only the blocks they lie in
let mut part = vec![0u8; 1000];
decode_range(&frame, 1000, &mut part)?;

// The header alone
let h = header(&frame)?;
println!("{} bytes in blocks of {}", h.decoded_len, h.block_size);
```

## Coverage

| Area | Supported |
| --- | --- |
| Frames | Format version 2, stored frames, split and unsplit blocks |
| Shuffles | Byte and bit shuffle of any element width |
| Block codecs | BloscLZ, LZ4 and LZ4HC, Snappy, zlib, zstd, read and written |

## Dependencies

petunia-kernels, petunia-zstd, petunia-codec.
