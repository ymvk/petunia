# petunia-vsi

A self-contained reader for Olympus VSI whole-slide images.

## Usage

```rust
use petunia_core::{Filter, Region, Tiles};
use petunia_vsi::Scan;

// Open the .vsi; its pixels are in the `_slide_` folder of .ets files beside it
let slide = Scan::open("slide.vsi")?.to_scan();

// Read the pixel size and any raw VSI field
let meta = slide.metadata();
println!("{:?} {:?}", meta.mpp_x(), meta.get("vsi.directory"));

// List the slide, the overview macro, the thumbnail and any named extras
for image in slide.images() {
    println!("{:?} {:?} {:?} {} levels", image.role(), image.name(), image.dimensions(), image.level_count());
}

// Read a 1024x1024 region at full resolution
let image = slide.default_image().unwrap();
let region = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;

// Read every focal plane of a Z-stack as a [T, Z, Y, X, C] stack
let stack = image.read(Region::bbox(0, 0, 512, 512).level(0).z(0..image.axes().z.size))?;

// Read the whole slide as a thumbnail whose longest edge is 512
let thumb = image.read(Region::all().fit(512).filter(Filter::Box))?;

// Walk the stored tiles; they do not overlap, so each decodes once
for tile in image.tiles(Tiles::native().level(0))? {
    let pixels = tile?.pixels;
}
```

A slide is the `.vsi` plus its `_<name>_` folder, which holds one `.ets` pyramid per image, and both must be present.

## Coverage

| Area | Supported |
| --- | --- |
| Container | `.vsi` header with Olympus tag tree, `_<name>_` folder of `.ets` pyramids, `.vsi` TIFF previews |
| Tile codecs | JPEG 2000 (ICT, 9/7 wavelet), raw samples |
| Pixels | 8-bit RGB, 16-bit gray |
| Axes | Z from a populated extra `.ets` index dimension |
| Metadata | Pixel size, image names, stage origin, acquisition time, raw `.ets` header fields |
| Associated images | Overview as macro, slide preview as thumbnail, sample mask and focus map by name |

## Dependencies

`petunia-core` and `petunia-jpeg2000`.
