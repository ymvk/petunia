# petunia-kfbio

A self-contained reader for KFBio (`.kfb`, `.kfbf`) whole-slide images.

## Usage

```rust
use petunia_core::{Filter, Region, Tiles};
use petunia_kfbio::Scan;

// Open a slide; the header and tile index are parsed and no tile is decoded yet
let slide = Scan::open("slide.kfb")?.to_scan();

// Read the pixel size, magnification and any raw KFBio field
let meta = slide.metadata();
println!("{:?} {:?} {:?}", meta.mpp_x(), meta.objective_power(), meta.get("kfbio.scanner_serial"));

// List the slide, macro, label and thumbnail with their sizes
for image in slide.images() {
    println!("{:?} {:?} {} levels", image.role(), image.dimensions(), image.level_count());
}

// Read a 1024x1024 region at full resolution; tiles the file leaves out read as white
let image = slide.default_image().unwrap();
let region = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;

// Read the same tissue at 0.5 µm/px
let scaled = image.read(Region::bbox(0, 0, 1024, 1024).mpp(0.5).filter(Filter::Box))?;

// Read the whole slide as a thumbnail whose longest edge is 512
let thumb = image.read(Region::all().fit(512).filter(Filter::Box))?;

// Decode 256x256 tiles in parallel
image.par_tiles(Tiles::size(256, 256).level(0), |tile| {
    let pixels = &tile.pixels;
    Ok(())
})?;
```

`Scan::from_source` opens a slide from any `petunia_core::Source`, such as an in-memory buffer.

## Coverage

| Area | Supported |
| --- | --- |
| Container | `.kfb` and `.kfbf`, fixed header, 64-byte-per-tile index, sparse levels, cropped edge tiles |
| Tile codecs | Baseline JPEG |
| Pixels | 8-bit RGB, channel count from each JPEG's frame header |
| Metadata | Pixel size, objective power, scan time, scanner serial, raw `kfbio.*` fields |
| Associated images | Macro, label and thumbnail |

## Dependencies

`petunia-core` and `petunia-codec` (JPEG).
