# petunia-huron

A self-contained reader for Huron TissueScope and MACROscan whole-slide images.

## Usage

```rust
use petunia_core::{Filter, Region, Tiles};
use petunia_huron::{is_huron, Scan};

// Check for a Huron TIFF, whose `Make` starts with `Huron` or whose `Software` starts with `MACROscan`
let huron = is_huron("slide.tif".as_ref());

// Open a slide; the file is memory-mapped and nothing is decoded yet
let slide = Scan::open("slide.tif")?.to_scan();

// Read the pixel size and any raw `ImageDescription` field
let meta = slide.metadata();
println!("{:?} {:?}", meta.mpp_x(), meta.get("huron.imageid"));

// List the pyramid, label, macro and thumbnail with their sizes
for image in slide.images() {
    println!("{:?} {:?} {} levels", image.role(), image.dimensions(), image.level_count());
}

// Read a 1024x1024 region at full resolution
let image = slide.default_image().unwrap();
let region = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;

// Read 64x64 pixels of the coarsest level; levels step by 4, so downsamples are 1, 4 and 16
let coarsest = image.level_count() - 1;
let coarse = image.read(Region::at(0, 0).size(64, 64).level(coarsest))?;

// Read the whole slide as a thumbnail whose longest edge is 512
let thumb = image.read(Region::all().fit(512).filter(Filter::Box))?;

// Decode 512x512 tiles in parallel
image.par_tiles(Tiles::size(512, 512).level(0), |tile| {
    let pixels = &tile.pixels;
    Ok(())
})?;
```

`Scan::from_source` opens a slide from any `petunia_core::Source`, and `is_huron_source` checks one.

## Coverage

| Area | Supported |
| --- | --- |
| Container | Single BigTIFF, pyramid levels recovered from IFDs that carry no `NewSubfileType` |
| Tile codecs | Every codec `petunia-tiff` decodes |
| Metadata | Microns per pixel from `ImageDescription` (resolution tags as fallback), raw `huron.*` fields including `ImageID` |
| Associated images | Label, macro, and the uncompressed thumbnail that duplicates the coarsest level |

## Dependencies

`petunia-core` and `petunia-tiff`.
