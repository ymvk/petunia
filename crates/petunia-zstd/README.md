# petunia-zstd

A pure-Rust Zstandard (RFC 8878) decoder and encoder for whole frames held in memory, as Zeiss CZI subblocks and Zarr chunks store them.

## Usage

```rust
use petunia_zstd::{decode_frame, decode_to_vec, header, Decoder, Header};

// Decode one frame into a buffer of its known size
let frame = std::fs::read("subblock.zst")?;
let mut out = vec![0u8; 4096];
let done = decode_frame(&frame, &mut out)?;
println!("{} bytes from {} bytes of input", done.written, done.consumed);

// Reuse one decoder's tables across many frames, appending to a vector
let mut decoder = Decoder::new();
let mut pixels = Vec::with_capacity(4096);
decoder.decode_frame_to_vec(&frame, &mut pixels, 1 << 20)?;

// Every frame of a stream, skippable frames stepped over, at most 64 MiB
let all = decode_to_vec(&frame, 64 << 20)?;

// The frame header alone
if let Header::Frame(h) = header(&frame)? {
    println!("content size {:?}, window {}", h.content_size, h.window_size);
}

// Compress a buffer into one frame at level 3, without a checksum
let packed = petunia_zstd::encode(&all, 3, false);
```

## Coverage

| Area | Supported |
| --- | --- |
| Frames | Zstandard frames, skippable frames, several frames in one input, content checksums |
| Blocks | Raw, RLE, compressed |
| Literals | Raw, RLE, Huffman and treeless, one or four streams, FSE-coded or direct weights |
| Sequences | Predefined, RLE, FSE-compressed and repeat tables; repeat offsets |
| Encoding | Levels -7 to 22, Huffman literals, predefined, RLE or own sequence tables, content checksum |

## Dependencies

None.
