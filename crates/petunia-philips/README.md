# petunia-philips

A self-contained reader for Philips single-file TIFF whole-slide images; `.isyntax` slides are read by `petunia-isyntax`.

## Usage

```rust
use petunia_core::{Filter, Region, Tiles};
use petunia_philips::{is_philips, Scan};

// Check for a Philips TIFF, whose `Software` starts with `Philips` and whose description is `DPUfsImport` XML
let philips = is_philips("slide.tiff".as_ref());

// Open a slide; the file is memory-mapped and nothing is decoded yet
let slide = Scan::open("slide.tiff")?.to_scan();

// Read the pixel spacing and barcode from the `DPUfsImport` XML
let meta = slide.metadata();
println!("{:?} {:?}", meta.mpp_x(), meta.get("philips.barcode"));

// List the pyramid, macro and label; each level is reported at its real extent, without tile padding
for image in slide.images() {
    println!("{:?} {:?} {} levels", image.role(), image.dimensions(), image.level_count());
}

// Read a 1024x1024 region at full resolution; background tiles the file omits read as white
let image = slide.default_image().unwrap();
let region = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;

// Read the same tissue at 0.5 µm/px
let scaled = image.read(Region::bbox(0, 0, 1024, 1024).mpp(0.5).filter(Filter::Box))?;

// Read the whole slide as a thumbnail whose longest edge is 512
let thumb = image.read(Region::all().fit(512).filter(Filter::Box))?;

// Decode 512x512 tiles in parallel
image.par_tiles(Tiles::size(512, 512).level(0), |tile| {
    let pixels = &tile.pixels;
    Ok(())
})?;
```

`Scan::from_source` opens a slide from any `petunia_core::Source`, and `is_philips_source` checks one.

## Coverage

| Area | Supported |
| --- | --- |
| Container | Tiled BigTIFF, `level=N` pyramid, sparse tiles read as white, tile-padded levels cropped to their real extent |
| Tile codecs | JPEG |
| Pixels | 8-bit RGB |
| Metadata | Pixel spacing, barcode and manufacturer from the `DPUfsImport` XML |
| Associated images | Macro and label, from their own IFDs |

## Dependencies

`petunia-core` and `petunia-tiff`.
