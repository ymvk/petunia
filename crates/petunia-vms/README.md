# petunia-vms

A self-contained reader for Hamamatsu VMS (Virtual Microscope Specimen) whole-slide images.

## Usage

```rust
use petunia_core::{Filter, Region, Tiles};
use petunia_vms::Scan;

// Open the .vms manifest; the JPEG files it names must sit beside it
let slide = Scan::open("slide.vms")?.to_scan();

// Read the pixel size, magnification and any raw manifest key
let meta = slide.metadata();
println!("{:?} {:?} {:?}", meta.mpp_x(), meta.objective_power(), meta.get("hamamatsu.NoJpegColumns"));

// List the main pyramid and the macro with their sizes
for image in slide.images() {
    println!("{:?} {:?} {} levels", image.role(), image.dimensions(), image.level_count());
}

// Read a 1024x1024 region at full resolution
let image = slide.default_image().unwrap();
let region = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;

// Read the whole slide as a thumbnail whose longest edge is 512
let thumb = image.read(Region::all().fit(512).filter(Filter::Box))?;

// Get the ICC profile from the base JPEG tiles; pixels come back as stored, with no colour conversion
let icc = image.icc_profile();

// Decode 512x512 tiles in parallel
image.par_tiles(Tiles::size(512, 512).level(0), |tile| {
    let pixels = &tile.pixels;
    Ok(())
})?;
```

The main pyramid has at most two levels, the JPEG grid and the `MapFile` overview, since no levels between them are synthesised.

## Coverage

| Area | Supported |
| --- | --- |
| Container | `.vms` manifest, `NoJpegColumns` by `NoJpegRows` grid of base JPEGs, `MapFile` overview level |
| Tile codecs | Baseline JPEG, with partial decode at restart markers |
| Pixels | 8-bit RGB, interleaved |
| Metadata | Pixel size and magnification from the manifest, every manifest key as `hamamatsu.*`, ICC profile |
| Associated images | Macro |

## Dependencies

`petunia-core` and `petunia-codec` (JPEG and its ICC profiles).
