# petunia-svs

A self-contained reader for Aperio SVS whole-slide images.

## Usage

```rust
use petunia_core::{Filter, Region, Tiles};
use petunia_svs::Scan;

// Open a slide; the file is memory-mapped and nothing is decoded yet
let slide = Scan::open("slide.svs")?.to_scan();

// Read the pixel size, magnification and any raw Aperio field
let meta = slide.metadata();
println!("{:?} {:?} {:?}", meta.mpp_x(), meta.objective_power(), meta.get("aperio.AppMag"));

// Read the annotations of `slide.xml` beside the slide; none when there is no such file
for group in &slide.annotations()?.groups {
    for annotation in group.iter() {
        println!("{:?} {:?} {:?}", annotation.shape(), annotation.label(), annotation.bounds());
    }
}

// List the main pyramid, label, macro and thumbnail with their sizes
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

// Decode 256x256 tiles in parallel
image.par_tiles(Tiles::size(256, 256).level(0), |tile| {
    let pixels = &tile.pixels;
    Ok(())
})?;
```

`Scan::from_source` opens a slide from any `petunia_core::Source`, such as an in-memory buffer. `annotations::read`
reads an annotation file kept elsewhere.

## Coverage

| Area | Supported |
| --- | --- |
| Container | Classic TIFF and BigTIFF, both byte orders, tiled pyramid, strip associated images, shared `JPEGTables` |
| Tile codecs | Uncompressed, LZW, Deflate, JPEG, Aperio JPEG 2000 (33003 YCbCr, 33005 RGB), TIFF JPEG 2000 (34712) |
| Pixels | 8-bit gray, RGB and RGBA, 16-bit gray, palette pages as RGB, chunky and planar layout |
| Metadata | Aperio `ImageDescription` (MPP, AppMag, header, comment), ICC profile |
| Associated images | Label, macro and thumbnail, as JPEG, LZW or uncompressed strips |
| Annotations | Layers of the `.xml` file beside the slide, with their regions, colours, labels and excluded areas |

## Dependencies

`petunia-core`, `petunia-tiff` (tiles and strips) and `quick-xml` (annotations).
