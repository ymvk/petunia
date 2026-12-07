# petunia-isyntax

A self-contained reader for Philips iSyntax (`.isyntax`, `.i2syntax`) whole-slide images.

## Usage

```rust
use petunia_core::{Filter, Region, Tiles};
use petunia_isyntax::Scan;

// Open a slide; v1 and v2 both read, whatever the extension says
let file = Scan::open("slide.isyntax")?;

// Read the detected version, scanner and barcode from the parsed header
let header = file.header();
println!("{:?} {:?} {:?} {:?}", header.version, header.manufacturer, header.model, header.barcode);

// Read the pixel size, and whether the slide is lossy, which most are
let slide = file.to_scan();
let meta = slide.metadata();
println!("{:?} {:?}", meta.mpp_x(), meta.get("isyntax.lossy"));

// List the slide, macro and label with their sizes
for image in slide.images() {
    println!("{:?} {:?} {} levels", image.role(), image.dimensions(), image.level_count());
}

// Reconstruct a 1024x1024 region at full resolution; the wavelet padding is already removed
let image = slide.default_image().unwrap();
let region = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;

// Read the same tissue at 0.5 µm/px
let scaled = image.read(Region::bbox(0, 0, 1024, 1024).mpp(0.5).filter(Filter::Box))?;

// Read the whole slide as a thumbnail whose longest edge is 512
let thumb = image.read(Region::all().fit(512).filter(Filter::Box))?;

// Decode 512x512 tiles in parallel
image.par_tiles(Tiles::size(512, 512).level(0), |tile| {
    let pixels = &tile.pixels;
    Ok(())
})?;
```

`Scan::from_source` opens a slide from any `petunia_core::Source`, such as an in-memory buffer.

## Coverage

| Area | Supported |
| --- | --- |
| Container | v1 (`PIM_DP_UFS_INTERFACE_VERSION` 5.0) and v2 (100.x) layouts detected from the header, `.isyntax` and `.i2syntax` |
| Codec | Inverse LeGall 5/3 wavelet, Hulsken entropy stage (compressors 16 and 19), lossy bitplane masks, inverse YCoCg |
| Reading | Any window at any level, with the wavelet padding cropped |
| Metadata | Dimensions, pyramid depth, pixel size, scanner manufacturer, model, serial and software versions, acquisition time, barcode, raw `isyntax.*` fields |
| Associated images | Macro and label, as base64 baseline JPEG |

## Dependencies

`petunia-core`, `petunia-codec` (JPEG), `petunia-jpeg2000` (the 5/3 wavelet) and `base64`.
