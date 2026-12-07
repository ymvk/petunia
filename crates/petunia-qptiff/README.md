# petunia-qptiff

A self-contained reader for Akoya and PerkinElmer qptiff whole-slide images, in fluorescence and brightfield.

## Usage

```rust
use petunia_core::{Filter, Region, Tiles};
use petunia_qptiff::{is_qptiff, Scan};

// Check for a qptiff, whose description is `<PerkinElmer-QPI-ImageDescription>` XML whatever its extension
let qptiff = is_qptiff("slide.qptiff".as_ref());

// Open a slide; a fluorescence slide opens as one pyramid with a channel axis, not one image per band
let slide = Scan::open("slide.qptiff")?.to_scan();

// Read the pixel size, objective power and acquisition mode
let meta = slide.metadata();
println!("{:?} {:?} {:?}", meta.mpp_x(), meta.objective_power(), meta.get("qptiff.mode"));

// List each fluorescence channel's name and display colour
let image = slide.default_image().unwrap();
for ch in image.channel_info() {
    println!("{:?} {:?}", ch.label, ch.color);
}

// Read one channel; only that channel's IFD is decoded
let band = image.read(Region::bbox(0, 0, 1024, 1024).level(0).c(0..1))?;

// Read every channel, planar for fluorescence and interleaved RGB for brightfield
let all = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;

// Read the whole slide as a thumbnail whose longest edge is 512
let thumb = image.read(Region::all().fit(512).filter(Filter::Box))?;

// Decode 512x512 tiles of the first channel in parallel
image.par_tiles(Tiles::size(512, 512).level(0).c(0..1), |tile| {
    let pixels = &tile.pixels;
    Ok(())
})?;
```

`Scan::from_source` opens a slide from any `petunia_core::Source`, and `is_qptiff_source` checks one.

## Coverage

| Area | Supported |
| --- | --- |
| Container | Tiled TIFF with QPI XML in every IFD, IFDs sorted by their `<ImageType>` into a level-by-channel grid |
| Tile codecs | Every codec `petunia-tiff` decodes |
| Acquisition | Fluorescence (one IFD per channel per level), brightfield (one RGB IFD per level) |
| Metadata | Channel names and display colours, microns per pixel, objective power, raw `qptiff.*` fields |
| Associated images | Overview (as the macro), label and thumbnail |

## Dependencies

`petunia-core` and `petunia-tiff`.
