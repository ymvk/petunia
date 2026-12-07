# petunia-ndpi

A self-contained reader for Hamamatsu NDPI whole-slide images.

## Usage

```rust
use petunia_core::{Filter, Region, Tiles};
use petunia_ndpi::Scan;

// Open a slide; files over 4 GiB open the same way, and nothing is decoded yet
let slide = Scan::open("slide.ndpi")?.to_scan();

// Read the pixel size, magnification and any raw Hamamatsu tag, such as a level's focal offset
let meta = slide.metadata();
println!("{:?} {:?} {:?}", meta.mpp_x(), meta.objective_power(), meta.get("hamamatsu.ifd0.z_offset_nm"));

// List the main pyramid, macro, map and label with their sizes
for image in slide.images() {
    println!("{:?} {:?} {} levels", image.role(), image.dimensions(), image.level_count());
}

// Read a 1024x1024 region at full resolution
let image = slide.default_image().unwrap();
let region = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;

// Read the whole slide as a thumbnail whose longest edge is 512
let thumb = image.read(Region::all().fit(512).filter(Filter::Box))?;

// Get the embedded ICC profile; pixels come back as stored, with no colour conversion
let icc = image.icc_profile();

// Decode 512x512 tiles in parallel; each level is one strip, so name a tile size
image.par_tiles(Tiles::size(512, 512).level(0), |tile| {
    let pixels = &tile.pixels;
    Ok(())
})?;
```

`Scan::from_source` opens a slide from any `petunia_core::Source`, such as an in-memory buffer.

## Coverage

| Area | Supported |
| --- | --- |
| Container | Classic TIFF, little-endian, one strip per pyramid level, files over 4 GiB |
| Strip codecs | Uncompressed, JPEG with partial decode through `McuStarts` (tag 65426) |
| Pixels | 8-bit RGB (JPEG), 8-bit gray, RGB and RGBA and 16-bit gray (uncompressed), chunky layout |
| Metadata | Pixel size, `SourceLens` magnification, raw `hamamatsu.*` tags, per-IFD stage offsets, ICC profile |
| Associated images | Macro, map and label |

## Dependencies

`petunia-core` and `petunia-codec` (JPEG).
