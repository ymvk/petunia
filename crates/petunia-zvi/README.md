# petunia-zvi

A self-contained reader for Zeiss ZVI images.

## Usage

```rust
use petunia_core::{Filter, Region, Tiles};
use petunia_zvi::Scan;

// Open a file; plane pixels stay on disk until a read asks for them
let file = Scan::open("image.zvi")?;
let slide = file.to_scan();

// Read the pixel size, and the Z spacing when the file is a Z-stack
let meta = slide.metadata();
println!("{:?} {:?}", meta.mpp_x(), meta.mpp_z());

// Read the channel and Z counts; a ZVI has one level, so coarser views are resampled
let image = slide.default_image().unwrap();
let axes = image.axes();
println!("{:?} c={} z={}", image.dimensions(), axes.c.size, axes.z.size);

// List the channel names and display colours
for channel in image.channel_info() {
    println!("{:?} {:?}", channel.label, channel.color);
}

// Read channel 0 of every Z plane as a [T, Z, Y, X, C] stack
let stack = image.read(Region::bbox(0, 0, 256, 256).level(0).z(0..axes.z.size).c(0..1))?;

// Read the whole image as a thumbnail whose longest edge is 512
let thumb = image.read(Region::all().fit(512).filter(Filter::Box))?;

// Get the display bitmap the acquisition software saved, when the file has one
let saved = slide.thumbnail();

// List where each mosaic tile sits; later tiles win the pixels they overlap
for rect in file.tile_layout() {
    println!("z={} c={} at ({}, {}) {}x{}", rect.z, rect.c, rect.x, rect.y, rect.width, rect.height);
}

// Decode 512x512 tiles of the stitched plane in parallel
image.par_tiles(Tiles::size(512, 512).level(0), |tile| {
    let pixels = &tile.pixels;
    Ok(())
})?;
```

`Scan::from_source` opens a file from any `petunia_core::Source`, such as an in-memory buffer.

## Coverage

| Area | Supported |
| --- | --- |
| Container | OLE2 Compound File Binary (FAT, miniFAT, directory tree), OLE `VARIANT` tag tables, saved `/Thumbnail` bitmap |
| Pixels | Uncompressed 16-bit grayscale (ZVI pixel format 4) |
| Shapes | Merged multi-channel, Z-stacks, mosaics placed by stage position and stitched on read |
| Axes | Z and C from per-plane index tags |
| Metadata | Pixel size in X, Y and Z, channel names and display colours, mosaic tile placement |

## Dependencies

`petunia-core` only; the compound-file parser is part of this crate.
