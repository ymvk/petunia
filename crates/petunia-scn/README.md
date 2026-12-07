# petunia-scn

A self-contained reader for Leica SCN whole-slide images.

## Usage

```rust
use petunia_core::{Filter, Region, Tiles};
use petunia_scn::Scan;

// Open a slide; the file is memory-mapped and nothing is decoded yet
let store = Scan::open("slide.scn")?;
let slide = store.to_scan();

// Read the pixel size, magnification and any raw Leica field; mpp_z is set only on a focal stack
let meta = slide.metadata();
println!("{:?} {:?} {:?}", meta.mpp_x(), meta.objective_power(), meta.mpp_z());
println!("{:?}", meta.get("leica.barcode"));

// List the scanned regions, which come before the macros, with their channels and focal planes
for i in 0..store.main_image_count() {
    let image = slide.image(i).unwrap();
    println!("{:?} c={} z={}", image.dimensions(), image.axes().c.size, image.axes().z.size);
}

// Read 1024x1024 pixels of the first scanned region at full resolution
let image = slide.default_image().unwrap();
let region = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;

// Read the first channel of the default focal plane; fluorescence comes back planar
let plane = image.read(Region::bbox(0, 0, 512, 512).level(0).plane(image.default_plane()).c(0..1))?;

// Get each fluorescence channel's name and colour
for channel in image.channel_info() {
    println!("{:?} {:?}", channel.label, channel.color);
}

// Read the whole scanned region as a thumbnail whose longest edge is 512
let thumb = image.read(Region::all().fit(512).filter(Filter::Box))?;

// Get the embedded ICC profile; pixels come back as stored, with no colour conversion
let icc = image.icc_profile();

// Decode the file's own tiles in parallel
image.par_tiles(Tiles::native().level(0), |tile| {
    let pixels = &tile.pixels;
    Ok(())
})?;
```

`Scan::from_source` opens a slide from any `petunia_core::Source`, such as an in-memory buffer.

## Coverage

| Area | Supported |
| --- | --- |
| Container | Single-file BigTIFF, Leica XML descriptor (2010/03/10 and 2010/10/01 namespaces), several scanned regions per slide |
| Tile codecs | JPEG, LZW, Deflate, uncompressed |
| Pixels | 8-bit brightfield RGB (interleaved), 8- and 16-bit fluorescence with one IFD per channel (planar) |
| Axes | Channels from per-channel IFDs, focal planes from the `z` attribute on `<dimension>` |
| Metadata | Pixel size, magnification, `mpp_z` on focal stacks, channel names and colours, barcode, raw `leica.*` fields, ICC profile |
| Associated images | Macro overviews |

## Dependencies

`petunia-core`, `petunia-codec` (JPEG, LZW, Deflate), `quick-xml` (descriptor) and `base64` (barcode).
