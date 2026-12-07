# petunia-mrxs

A self-contained reader for 3DHistech MIRAX (`.mrxs`) whole-slide images.

## Usage

```rust
use petunia_core::{Filter, Region, Tiles};
use petunia_mrxs::Scan;

// Open the .mrxs file; the folder of the same name holding its data files must sit beside it
let slide = Scan::open("slide.mrxs")?.to_scan();

// Read the pixel size, magnification, scan mode and any raw manifest field
let meta = slide.metadata();
println!("{:?} {:?} {:?}", meta.mpp_x(), meta.objective_power(), meta.get("mirax.slide-mode"));

// List the main pyramid, label, macro and thumbnail with their sizes
for image in slide.images() {
    println!("{:?} {:?} {} levels", image.role(), image.dimensions(), image.level_count());
}

// Read a 1024x1024 region at full resolution, stitched across overlapping camera frames
let image = slide.default_image().unwrap();
let region = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;

// Read the whole slide as a thumbnail whose longest edge is 512
let thumb = image.read(Region::all().fit(512).filter(Filter::Box))?;

// Tell brightfield RGB from fluorescence, and get each fluorophore's name and colour
println!("{:?}", image.desc().photometric);
for channel in image.channel_info() {
    println!("{:?} {:?}", channel.label, channel.color);
}

// Get the ICC profile from the base JPEG tiles; pixels come back as stored, with no colour conversion
let icc = image.icc_profile();

// Decode 512x512 tiles in parallel
image.par_tiles(Tiles::size(512, 512).level(0), |tile| {
    let pixels = &tile.pixels;
    Ok(())
})?;
```

A fluorescence slide stores one fluorophore per sample and reads as `Photometric::Multichannel`, with each filter's exposure time under `mirax.filter<i>.exposure-time`.

## Coverage

| Area | Supported |
| --- | --- |
| Container | `.mrxs` file with its companion folder, `Slidedat.ini`, `Index.dat`, `Data*.dat` files |
| Tile codecs | JPEG, PNG, BMP24 |
| Geometry | Camera tiles placed from raw or DEFLATE-compressed position buffers, overlapping frames stitched on read |
| Pixels | 8-bit, three samples, brightfield RGB or three fluorescence channels |
| Metadata | Pixel size, magnification, scan mode, filter names, colours and exposure times, raw `mirax.*` fields, ICC profile |
| Associated images | Label, macro and thumbnail |

## Dependencies

`petunia-core`, `petunia-codec` (JPEG and its ICC profiles, Deflate) and `zune-png` (PNG).
