# petunia-jpeg

A pure-Rust JPEG decoder for the baseline, extended and progressive streams whole-slide formats store, with window and restart-segment decoding, and a baseline encoder.

## Usage

```rust
use petunia_jpeg::{decode, encode, icc_profile, restart_starts, Color, Decoder, EncodeOptions, Options, Tables, Window};

// Decode a whole stream to interleaved RGB
let data = std::fs::read("tile.jpg")?;
let img = decode(&data, &Options::default())?;
println!("{}x{} x {}", img.width, img.height, img.channels);

// Return three stored components unconverted, for RGB kept in a YCbCr-tagged stream
let opts = Options { color: Color::Components, ..Options::default() };
let raw = decode(&data, &opts)?;

// Decode an abbreviated tile against tables parsed once from a JPEGTables tag
let tables = Tables::parse(&std::fs::read("tables.jpg")?)?;
let tile = Decoder::new(&std::fs::read("tile.bin")?).with_tables(&tables).decode(&Options::default())?;

// Decode one window into a caller's buffer, rows 3 * 256 bytes apart
let win = Window { x0: 512, y0: 512, x1: 768, y1: 768 };
let mut out = vec![0u8; 256 * 256 * 3];
Decoder::new(&data).decode_window(&Options::default(), win, &mut out, 256 * 3)?;

// The same window from the restart intervals that cover it
let starts = restart_starts(&data)?;
Decoder::new(&data).decode_segments(&Options::default(), &starts, win, &mut out, 256 * 3)?;

// The embedded ICC profile, from the headers alone
let icc = icc_profile(&data);

// Encode interleaved RGB as a baseline JPEG at quality 85, with 4:2:0 chroma
let jpg = encode(&img.pixels, img.width, img.height, 3, &EncodeOptions { quality: 85, ..EncodeOptions::default() })?;
```

## Coverage

| Area | Supported |
| --- | --- |
| Coding | Baseline and extended sequential (8-bit Huffman), progressive (spectral selection, successive approximation), several sequential scans |
| Layout | Any sampling factors that divide the largest, restart intervals, abbreviated streams with shared tables |
| Output | Interleaved RGB, components as stored, luma; whole frame, a window, or restart segments |
| Metadata | Frame header, Adobe APP14 transform, ICC profile |
| Encoding | Baseline sequential, grey or Y'CbCr at 4:2:0 or 4:4:4, quality 1 to 100, pixel density |

## Dependencies

`petunia-kernels`.
