# petunia-trestle

A self-contained reader for Trestle (MedScan) multi-file TIFF whole-slide images.

## Usage

```rust
use petunia_core::{Filter, Region, Tiles};
use petunia_trestle::{is_trestle, Scan};

// Check for a Trestle TIFF, whose `Software` starts with `MedScan` or whose description has `OverlapsXY`
let trestle = is_trestle("slide.tif".as_ref());

// Open the main `.tif`; the macro comes from the `slide.Full` JPEG beside it
let slide = Scan::open("slide.tif")?.to_scan();

// Read the pixel size, objective power and any raw `ImageDescription` field
let meta = slide.metadata();
println!("{:?} {:?} {:?}", meta.mpp_x(), meta.objective_power(), meta.get("trestle.OverlapsXY"));

// List the pyramid and macro; level sizes have the tile overlaps taken out
for image in slide.images() {
    println!("{:?} {:?} {} levels", image.role(), image.dimensions(), image.level_count());
}

// Read a 1024x1024 region at full resolution; overlapping tiles are stitched into one continuous image
let image = slide.default_image().unwrap();
let region = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;

// Read the same tissue at 0.5 µm/px
let scaled = image.read(Region::bbox(0, 0, 1024, 1024).mpp(0.5).filter(Filter::Box))?;

// Read the whole slide as a thumbnail whose longest edge is 512
let thumb = image.read(Region::all().fit(512).filter(Filter::Box))?;

// Decode 512x512 tiles of the stitched level in parallel
image.par_tiles(Tiles::size(512, 512).level(0), |tile| {
    let pixels = &tile.pixels;
    Ok(())
})?;
```

A slide whose folder has no `.Full` file opens without a macro.

## Coverage

| Area | Supported |
| --- | --- |
| Container | Classic multi-page tiled TIFF, sibling `.Full` macro JPEG |
| Tile codecs | JPEG |
| Geometry | Per-level tile overlaps from `OverlapsXY`, overlap-adjusted level sizes, stitched reads |
| Metadata | Microns per pixel from `XResolution` and `YResolution`, objective power, raw `trestle.*` fields |
| Associated images | Macro, from the `.Full` sidecar |

## Dependencies

`petunia-core`, `petunia-tiff` and `petunia-codec` (JPEG).
