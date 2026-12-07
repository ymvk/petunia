# petunia-ventana

A self-contained reader for Ventana and Roche BIF whole-slide images.

## Usage

```rust
use petunia_core::{Filter, Region, Tiles};
use petunia_ventana::{is_ventana, Scan};

// Check for a BIF, which has an `<iScan>` element in its XMP packet (tag 700) whatever its extension
let bif = is_ventana("slide.bif".as_ref());

// Open a slide; the file is memory-mapped and nothing is decoded yet
let store = Scan::open("slide.bif")?;

// Report whether the stored tiles are pre-stitched or raw camera frames, which are un-overlapped on read
println!("{:?}", store.dialect());

// Read the pixel size, objective power and any raw `<iScan>` attribute
let slide = store.to_scan();
let meta = slide.metadata();
println!("{:?} {:?} {:?}", meta.mpp_x(), meta.objective_power(), meta.get("ventana.ScannerModel"));

// List the pyramid, the probability map, the macro and the thumbnail
for image in slide.images() {
    println!("{:?} {:?} {} levels", image.role(), image.dimensions(), image.level_count());
}

// Read a 1024x1024 region at full resolution; every scanned area sits in the one stitched level
let image = slide.default_image().unwrap();
let region = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;

// Read the whole slide as a thumbnail whose longest edge is 512
let thumb = image.read(Region::all().fit(512).filter(Filter::Box))?;

// Decode 512x512 tiles of the stitched level in parallel
image.par_tiles(Tiles::size(512, 512).level(0), |tile| {
    let pixels = &tile.pixels;
    Ok(())
})?;
```

`Scan::from_source` opens a slide from any `petunia_core::Source`, and `is_ventana_source` checks one.

## Coverage

| Area | Supported |
| --- | --- |
| Container | Pyramidal tiled BigTIFF, `<iScan>` XMP packet, per-level index and magnification from `ImageDescription` |
| Tile codecs | Every codec `petunia-tiff` decodes |
| Geometry | Pre-stitched tiles, overlapping camera frames placed from `<TileJointInfo>` overlaps, multi-area slides |
| Metadata | Microns per pixel and objective power, detected dialect, raw `ventana.*` fields |
| Associated images | Probability map as a second image, macro and thumbnail |

## Dependencies

`petunia-core` and `petunia-tiff`.
