# petunia-core

The types every petunia reader returns, and the `LevelBackend` trait a reader implements.

## Types

| Type | What it is |
| --- | --- |
| `Scan` | An opened file, directory or manifest, holding the main pyramid plus any label, macro and thumbnail `Image` |
| `Image` | One image and its pyramid levels; `read` takes a `Region`, `tiles` and `par_tiles` take a `Tiles` |
| `Region` | Where to read in level-0 coordinates, at what resolution, how many pixels back, and which planes and channels |
| `Tiles` | A tile grid to walk, built like a `Region` |
| `Array` | A pixel buffer shaped `[T, Z, Y, X, C]`, interleaved or planar |
| `Annotations` | What is drawn over a scan, as groups of points, lines, polygons, rectangles and ellipses |
| `Metadata` | Standard keys under `petunia.*` and raw vendor fields under `<vendor>.*` |
| `Source` | Where a reader's bytes come from, as `(offset, len)` ranges |
| `LevelBackend` | The trait a reader implements once per pyramid level |

## Usage

```rust
use petunia_core::{Filter, Plane, Region, Target, Tiles};

// Get a `Scan` from any reader crate, here `petunia-svs`
let slide = petunia_svs::Scan::open("slide.svs")?.to_scan();
let image = slide.default_image().unwrap();

// List each image's role, size, levels, sample type and axis extents before any decode
for img in slide.images() {
    let axes = img.axes();
    println!(
        "{:?} {:?} {} {:?} c={} z={} t={}",
        img.role(), img.dimensions(), img.level_count(), img.sample_type(),
        axes.c.size, axes.z.size, axes.t.size,
    );
}

// Read a rectangle of level 0; anchors stay level 0 even with `.level(k)`
let a = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;

// Read 512x512 pixels at 0.5 µm/px anchored at (1000, 1000); a read that resamples needs a filter
let b = image.read(Region::at(1000, 1000).size(512, 512).mpp(0.5).filter(Filter::Box))?;

// Render an annotation box to exactly 256x256, so the scale follows
let c = image.read(Region::bbox(12000, 8000, 2000, 2000).size(256, 256).filter(Filter::Box))?;

// Read channel 0 of the (t=0, z=0) plane in planar order
let d = image.read(Region::bbox(0, 0, 512, 512).level(0).plane(Plane::at(0, 0)).c(0..1).planar())?;

// Walk the stored tiles, each decoded once
for tile in image.tiles(Tiles::native().level(0))? {
    let tile = tile?;
    println!("{} {} {}", tile.col, tile.row, tile.pixels.width());
}

// Walk 256x256 tiles at 0.5 µm/px in parallel, seam-free across tiles
image.par_tiles(Tiles::size(256, 256).mpp(0.5).filter(Filter::Box), |tile| {
    let (x, y) = (tile.slide_x, tile.slide_y);
    Ok(())
})?;

// Find the level and residual scale that serve 0.5 µm/px
let res = image.resolve(Target::Mpp(0.5))?;
println!("level {} scale {:?}", res.level, res.scale);
```

`.mag()` resolves against the slide's own objective power, and `.downsample()` needs no metadata.

### Metadata

```rust
use petunia_core::metadata;

let slide = petunia_svs::Scan::open("slide.svs")?.to_scan();

// Read typed values, or any raw vendor key; a value the slide lacks is None
let meta = slide.metadata();
println!("{:?} {:?} {:?}", meta.mpp_x(), meta.objective_power(), meta.get("aperio.AppMag"));

// Supply a pixel size the slide lacks; the value is marked as asserted
let mut meta = slide.metadata().clone();
meta.assert_value(metadata::MPP_X, "0.25");
meta.assert_value(metadata::MPP_Y, "0.25");
let slide = slide.with_metadata(meta);
assert!(slide.metadata().is_asserted(metadata::MPP_X));
```

### Annotations

```rust
use petunia_core::{Region, Shape};

let slide = petunia_svs::Scan::open("slide.svs")?.to_scan();

// Read what is drawn over the slide; opening it reads none of this
let drawn = slide.annotations()?;
for group in &drawn.groups {
    // Take the image the group is drawn over, whose level 0 pixels its points are in
    let Some(image) = group.image.and_then(|i| slide.image(i)) else { continue };
    for polygon in group.iter().filter(|a| a.shape() == Shape::Polygon && !a.is_excluded()) {
        // Read the box around each polygon
        let Some([x0, y0, x1, y1]) = polygon.bounds() else { continue };
        let region = Region::bbox(x0 as u32, y0 as u32, (x1 - x0).ceil() as u32, (y1 - y0).ceil() as u32);
        let pixels = image.read(region.level(0))?;
        println!("{:?} {}x{}", polygon.label(), pixels.width(), pixels.height());
    }
}

// Print what was left out, such as a shape on a plane the slide does not have
for note in &drawn.notes {
    eprintln!("{note}");
}
```

### Byte sources

```rust
use std::path::Path;
use std::sync::Arc;

use petunia_core::{FileSource, MemSource, MmapSource, Source};

// Map a local file without copying (`mmap` feature, on by default)
let mapped: Arc<dyn Source> = Arc::new(MmapSource::open(Path::new("slide.svs"))?);

// Read a local file through positioned reads
let file: Arc<dyn Source> = Arc::new(FileSource::open(Path::new("slide.svs"))?);

// Wrap bytes already in memory
let mem: Arc<dyn Source> = Arc::new(MemSource::new(std::fs::read("slide.svs")?));

// Hand any of them to a reader's `from_source`
let slide = petunia_svs::Scan::from_source(mem)?.to_scan();
```

### Implementing a reader

```rust
use std::sync::Arc;

use petunia_core::{
    Array, Axes, AxisExtent, ChannelStorage, ImageDesc, ImageParts, ImageRole, LevelBackend,
    LevelInfo, LevelRect, Metadata, Photometric, Plane, Result, SampleType, Scan, Selection,
};

// One pyramid level that decodes to white
struct WhiteLevel { info: LevelInfo }

impl LevelBackend for WhiteLevel {
    fn info(&self) -> &LevelInfo {
        &self.info
    }

    // `rect` is level-local and clamped, and `sel` is already validated against the axes
    fn decode(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage) -> Result<Array> {
        let shape = [1, 1, rect.height(), rect.width(), sel.channel_count()];
        let mut pixels = Array::new(shape, layout, SampleType::U8);
        pixels.as_mut_slice().fill(255);
        Ok(pixels)
    }
}

// Describe one 8-bit RGB level
let axes = Axes { c: AxisExtent::full(3), ..Axes::default() };
let info = LevelInfo {
    width: 4096, height: 4096, tile_width: 256, tile_height: 256, downsample: 1.0,
    sample_type: SampleType::U8, channel_storage: ChannelStorage::Interleaved,
    photometric: Photometric::Rgb, axes,
};

// Assemble the image, with levels ordered coarsest last
let parts = ImageParts {
    desc: ImageDesc {
        role: ImageRole::Pyramid, name: None, base_dimensions: (4096, 4096), level_count: 1,
        sample_type: SampleType::U8, channel_storage: ChannelStorage::Interleaved,
        photometric: Photometric::Rgb, axes,
    },
    levels: vec![Arc::new(WhiteLevel { info })],
    channels: Vec::new(),
    icc_profile: None,
    default_plane: Plane::ZERO,
};

// Build the `Scan`, with image 0 as the default
let scan = Scan::from_parts(vec![parts], Metadata::new(), 0);
```

Override `decode_tile` only where a stored tile decodes faster than the general rectangle path,
and `release` where a level keeps what its reads build, such as a cache or an index made on the
first read, so that `Scan::release` drops it; `cache::Releasable` holds such a value.

## Features

`mmap` (on by default) enables `MmapSource`, and `icc` enables `SrgbTransform`, a device ICC to sRGB transform.

## Dependencies

`bytemuck`, plus `memmap2` (`mmap`) and `qcms` (`icc`).
