# petunia-czi

A self-contained reader for Zeiss CZI whole-slide and multi-dimensional microscopy images.

## Usage

```rust
use petunia_core::{Filter, Plane, Region, Tiles};
use petunia_czi::Scan;

// Open a file; each scene is one image, and its mosaic tiles read as one stitched plane
let file = Scan::open("image.czi")?.to_scan();

// Read the pixel size and the spacing between Z planes
let meta = file.metadata();
println!("{:?} {:?}", meta.mpp_x(), meta.mpp_z());

// List each scene with its size, levels and channel, Z and T counts
for image in file.images() {
    let axes = image.axes();
    println!("{:?} {:?} {} levels, c={} z={} t={}", image.name(), image.dimensions(), image.level_count(), axes.c.size, axes.z.size, axes.t.size);
}

// List the channel names and display colours
let image = file.default_image().unwrap();
for channel in image.channel_info() {
    println!("{:?} {:?}", channel.label, channel.color);
}

// Read the graphics drawn over each scene, in its level 0 pixels
for group in &file.annotations()?.groups {
    for annotation in group.iter() {
        println!("{:?} {:?} {:?}", annotation.shape(), annotation.label(), annotation.bounds());
    }
}

// Read channel 0 of a 1024x1024 region at timepoint 0, Z plane 2
let region = image.read(Region::bbox(0, 0, 1024, 1024).level(0).plane(Plane::at(0, 2)).c(0..1))?;

// Read every Z plane of the same region as a [T, Z, Y, X, C] stack
let stack = image.read(Region::bbox(0, 0, 1024, 1024).level(0).z(0..image.axes().z.size))?;

// Read the whole scene as a thumbnail whose longest edge is 512
let thumb = image.read(Region::all().fit(512).filter(Filter::Box))?;

// Decode 512x512 tiles of the stitched plane in parallel
image.par_tiles(Tiles::size(512, 512).level(0), |tile| {
    let pixels = &tile.pixels;
    Ok(())
})?;
```

`Scan::from_source` opens a file from any `petunia_core::Source`, such as an in-memory buffer.

## Coverage

| Area | Supported |
| --- | --- |
| Container | Segmented CZI with subblock directory, `ImageDocument` metadata XML, scenes (`S`) as separate images, mosaic tiles (`M`) stitched by stage position, pyramid levels by subblock downsample |
| Subblock codecs | Uncompressed, JPEG, JPEG-XR, Zstd0, Zstd1 with hi-lo byte framing |
| Pixel types | `Gray8`, `Gray16`, `Gray32`, `Gray32Float`, `Bgr24`, `Bgr48`, `Bgr96Float`, `Bgra32` |
| Pixel layout | Gray fluorescence as planar multichannel, `Bgr` brightfield as interleaved RGB |
| Axes | Z, C and T from subblock coordinates |
| Metadata | Pixel spacing in X, Y and Z, channel names, dyes and display colours |
| Annotations | Graphics of the metadata's layers, with their names, colours and holes |

## Dependencies

`petunia-core`, `petunia-codec` (JPEG), `petunia-jpeg-xr` (JPEG-XR), `petunia-zstd` (Zstd) and `quick-xml` (annotations).
