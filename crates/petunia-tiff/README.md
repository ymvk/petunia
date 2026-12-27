# petunia-tiff

A self-contained reader for generic tiled and pyramidal TIFF and BigTIFF images and ImageJ hyperstacks, and a writer of plain TIFFs.

## Usage

```rust
use petunia_core::{Filter, Region, Tiles};
use petunia_tiff::Scan;

// Open a TIFF or BigTIFF; the file is memory-mapped and nothing is decoded yet
let file = Scan::open("image.tiff")?.to_scan();

// Read the pixel size, present only when the resolution tags give a plausible one
let meta = file.metadata();
println!("{:?} {:?}", meta.mpp_x(), meta.get("tiff.x_resolution"));

// List the images; each independent full-resolution page is its own image
for image in file.images() {
    println!("{:?} {} levels", image.dimensions(), image.level_count());
}

// Get the largest image, and check its sample type and channel count instead of assuming 8-bit RGB
let image = file.default_image().unwrap();
println!("{:?} x{}", image.sample_type(), image.channels());

// Read a 1024x1024 region at full resolution
let region = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;

// Read only the first channel of an N-channel raster
let band = image.read(Region::bbox(0, 0, 1024, 1024).level(0).c(0..1))?;

// Read the whole image as a thumbnail whose longest edge is 512
let thumb = image.read(Region::all().fit(512).filter(Filter::Box))?;

// Get the base page's embedded ICC profile; pixels come back as stored
let icc = image.icc_profile();

// Walk the file's own tile grid in parallel, so each stored tile decodes once
image.par_tiles(Tiles::native().level(0), |tile| {
    let pixels = &tile.pixels;
    Ok(())
})?;
```

`Scan::from_source` opens an image from any `petunia_core::Source`, such as an in-memory buffer.

With the `write` feature, `write::write` saves one `Array` as a classic TIFF.

```rust
use petunia_core::{Array, ChannelStorage, SampleType};
use petunia_tiff::write::{write, TiffInfo};

// A 512x512 RGB image, shaped [T, Z, Y, X, C]
let image = Array::new([1, 1, 512, 512, 3], ChannelStorage::Interleaved, SampleType::U8);

// Write it with deflate strips and a 0.25 µm pixel size; a stack becomes ImageJ hyperstack pages
let info = TiffInfo { mpp: Some((0.25, 0.25)), ..TiffInfo::of(&image) };
write(&image, &info, &mut std::io::BufWriter::new(std::fs::File::create("image.tif")?))?;
```

## Coverage

| Area | Supported |
| --- | --- |
| Container | Classic TIFF and BigTIFF, both byte orders, tiled and strip layouts, sibling-IFD (`NewSubfileType`) and SubIFD pyramids, independent pages as separate images |
| Tile codecs | Uncompressed, LZW, Deflate, PackBits, JPEG with shared `JPEGTables`, JPEG 2000, WebP |
| Predictors | Horizontal, floating-point |
| Pixels | u8, u16, u32, i8, i16, i32, f32 and f64, chunky and planar layout, channels from `SamplesPerPixel`, unsigned min-is-white gray returned as min-is-black, 8- and 16-bit palettes returned as RGB |
| ImageJ | Hyperstack pages as C, Z and T; a pixel size in the description's unit and its focal step; each channel's colour and display range; stacks whose pages follow one IFD |
| Metadata | Pixel size and raw values from the resolution tags, ICC profile |
| Writing | One level of any channel count, sample type, focal planes and timepoints, deflate strips, up to 4 GiB |

## Dependencies

`petunia-core`, `petunia-codec` (JPEG, LZW, Deflate, PackBits, WebP, predictors) and `petunia-jpeg2000`.
