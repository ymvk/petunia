# petunia-ome-tiff

A self-contained reader and writer for OME-TIFF whole-slide and microscopy images.

## Usage

```rust
use petunia_core::{Filter, Region, Tiles};
use petunia_ome_tiff::Scan;

// Open a file, with one image per OME-XML <Image> series and the largest as the default
let slide = Scan::open("slide.ome.tiff")?.to_scan();

// Read the pixel size and objective magnification from the OME-XML
let meta = slide.metadata();
println!("{:?} {:?}", meta.mpp_x(), meta.objective_power());

// List each series with its size and Z, C and T extents
for image in slide.images() {
    let axes = image.axes();
    println!("{:?} {:?} c={} z={} t={}", image.role(), image.dimensions(), axes.c.size, axes.z.size, axes.t.size);
}

// Read channel names and colours, where the OME-XML has them
let image = slide.default_image().unwrap();
for ch in image.channel_info() {
    println!("{:?} {:?}", ch.label, ch.color);
}

// Read a 1024x1024 region at full resolution
let region = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;

// Read channel 0 of the default plane, which is the middle Z of a Z-stack
let plane = image.read(Region::bbox(0, 0, 512, 512).level(0).plane(image.default_plane()).c(0..1))?;

// Read the whole image as a thumbnail whose longest edge is 512
let thumb = image.read(Region::all().fit(512).filter(Filter::Box))?;

// Get the embedded ICC profile; pixels come back as stored, with no colour conversion
let icc = image.icc_profile();

// Decode the file's own tiles in parallel
image.par_tiles(Tiles::native().level(0), |tile| {
    let pixels = &tile.pixels;
    Ok(())
})?;
```

A set split over several files opens from any of them, or from its `.companion.ome`, and reads as one. Its files are
looked for in the folder of the one opened, and opened as they are read. `slide.annotations()` reads the document's
regions of interest.

`Scan::from_source` opens a file from any `petunia_core::Source`, such as an in-memory buffer.

## Writing

Writing needs the `write` feature and produces a tiled, pyramidal BigTIFF with the reduced levels as SubIFDs.

```rust
use petunia_core::{LevelPolicy, MetadataDetail, WriteOptions, Writer};
use petunia_ome_tiff::write::{OmeTiffWriter, TiffCompression, TiffEncodeOptions};
use petunia_ome_tiff::Scan;

// Open the source
let slide = Scan::open("slide.ome.tiff")?.to_scan();

// Write every image as 512x512 Deflate tiles with the source pyramid
OmeTiffWriter::new().write(&slide, "out.ome.tiff".as_ref(), &WriteOptions::default())?;

// Use 256x256 LZW tiles; tile sizes round up to a multiple of 16
let writer = OmeTiffWriter::new().with_encoding(TiffEncodeOptions {
    tile: (256, 256),
    compression: TiffCompression::Lzw,
    level: 6,
});

// Write a rebuilt five-level pyramid and every source property
let opts = WriteOptions { levels: LevelPolicy::Rebuild(5), detail: MetadataDetail::Full, ..Default::default() };
writer.write(&slide, "rebuilt.ome.tiff".as_ref(), &opts)?;
```

## Coverage

| Area | Supported |
| --- | --- |
| Container | Classic TIFF and BigTIFF, both byte orders, tiled and strip layouts, SubIFD and sibling-IFD pyramids |
| Files | Planes placed by `<TiffData>`, in any order and over several files, metadata in one TIFF of the set or in a companion file |
| Tile codecs | Uncompressed, LZW, Deflate, PackBits, JPEG, JPEG 2000, WebP, horizontal and floating-point predictors |
| Pixels | u8, u16, u32, i8, i16, i32, f32, f64, chunky and planar layout |
| Metadata | OME-XML series, dimension order, physical pixel size, objective magnification, channel names and colours, ICC profile |
| Axes | Z, C and T per series |
| Annotations | `<ROI>` points, labels, lines, polylines, polygons, rectangles and ellipses, with transforms, colours and planes |
| Writing | Tiled BigTIFF with SubIFD levels, uncompressed, LZW and Deflate tiles, copied, rebuilt or single-level pyramids, three metadata tiers, channel names and colours |

## Dependencies

`petunia-core`, `petunia-tiff` and `quick-xml`, and `petunia-codec` for writing.
