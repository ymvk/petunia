# petunia-raster

A reader for plain JPEG and PNG images, read as one-level petunia images.

## Usage

```rust
use petunia_core::{Filter, Region, Tiles};
use petunia_raster::Scan;

// Open a JPEG or PNG; the format comes from the file's signature and only the headers are read
let image_file = Scan::open("patch.png")?.to_scan();

// Read the pixel size, when the file states a plausible one, and the raw density
let meta = image_file.metadata();
println!("{:?} {:?}", meta.mpp_x(), meta.get("png.pixels_per_unit_x"));

// Read a 256x256 region; the first read decodes the pixels
let image = image_file.default_image().unwrap();
let region = image.read(Region::bbox(0, 0, 256, 256))?;

// Read the whole image as a thumbnail whose longest edge is 512
let thumb = image.read(Region::all().fit(512).filter(Filter::Box))?;

// Decode 256x256 tiles in parallel
image.par_tiles(Tiles::size(256, 256).level(0), |tile| {
    let pixels = &tile.pixels;
    Ok(())
})?;

// Drop the decoded pixels, keeping the handle open
image_file.release();
```

`Scan::from_source` opens an image from any `petunia_core::Source`, such as a remote object.

## Coverage

| Area | Supported |
| --- | --- |
| JPEG | Baseline, extended and progressive; grayscale and three-component colour; restart intervals read by interval |
| PNG | Every colour type, 1 to 16 bits, palette and `tRNS` expansion, Adam7 interlacing |
| Metadata | JFIF and EXIF density, PNG `pHYs`, ICC profile |

## Dependencies

`petunia-core`, `petunia-codec` and, for PNG, `zune-png`.
