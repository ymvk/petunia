<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/petunia-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/petunia-light.svg">
    <img src="assets/petunia-light.svg" width="200" alt="petunia - whole slide digital image i/o">
  </picture>
</p>

<p align="center">
Performant, self-contained whole-slide digital image I/O in Rust (and Python)
</p>

## Setup

#### Library

```toml
[dependencies]
# Every reader and writer; a smaller build names its formats
petunia = "0.1.3"
```

#### Command-line tools

```bash
# Command-line tools for inspecting and converting slides
cargo install petunia-cli

# The same, plus the slide viewer
cargo install petunia-cli --features viewer
```

#### Python

```bash
# Install from PyPI; the wheels also read http(s), s3, gs, azure and webdav URLs
pip install petunia

# Or build from source; add `--features remote` to read URLs
pip install maturin numpy && cd crates/petunia-python && maturin develop --release
```

## Formats

`petunia` supports reading brightfield, fluorescence, _N_-channel and _XYZCT_
images all through the same API. Annotations are read from SVS, OME-TIFF, CZI
and DICOM slides. Remote reads need the `remote` feature.
All formats can be written to `ome.zarr`, `zarr`, or `ome-tiff`.

| Format          | Extensions                                        | Feature    | Read | Write | Remote |
| ---             | ---                                               | ---        | ---  | ---   | ---    |
| OME-Zarr        | `.ome.zarr`, `.ozx`                               | `ome-zarr` | Yes  | Yes   | Yes    |
| Zarr v3         | `.zarr`                                           | `ome-zarr` | Yes  | Yes   | Yes    |
| OME-TIFF        | `.ome.tif`, `.ome.tiff`, `.tif`, `.companion.ome` | `ome-tiff` | Yes  | Yes   | Yes    |
| ImageJ TIFF     | `.tif`, `.tiff`                                   | `tiff`     | Yes  | Yes   | Yes    |
| Philips TIFF    | `.tif`, `.tiff`                                   | `philips`  | Yes  | No    | Yes    |
| Trestle TIFF    | `.tif`, `.tiff`                                   | `trestle`  | Yes  | No    | No     |
| Huron TIFF      | `.tif`, `.tiff`                                   | `huron`    | Yes  | No    | Yes    |
| Ventana BIF     | `.bif`, `.tif`                                    | `ventana`  | Yes  | No    | Yes    |
| Akoya qptiff    | `.qptiff`, `.tif`                                 | `qptiff`   | Yes  | No    | Yes    |
| Aperio SVS      | `.svs`                                            | `svs`      | Yes  | No    | Yes    |
| Hamamatsu NDPI  | `.ndpi`                                           | `ndpi`     | Yes  | No    | Yes    |
| Hamamatsu VMS   | `.vms`                                            | `vms`      | Yes  | No    | No     |
| Leica SCN       | `.scn`                                            | `scn`      | Yes  | No    | Yes    |
| 3DHistech MIRAX | `.mrxs`                                           | `mrxs`     | Yes  | No    | No     |
| DICOM WSI       | `.dcm`, folder of `.dcm`                          | `dicom`    | Yes  | No    | No     |
| Zeiss CZI       | `.czi`                                            | `czi`      | Yes  | No    | Yes    |
| Zeiss ZVI       | `.zvi`                                            | `zvi`      | Yes  | No    | Yes    |
| Olympus VSI     | `.vsi`                                            | `vsi`      | Yes  | No    | No     |
| KFBio           | `.kfb`, `.kfbf`                                   | `kfbio`    | Yes  | No    | Yes    |
| Philips iSyntax | `.isyntax`, `.i2syntax`                           | `isyntax`  | Yes  | No    | Yes    |
| TIFF            | `.tif`, `.tiff`                                   | `tiff`     | Yes  | Yes   | Yes    |
| JPEG            | `.jpg`, `.jpeg`                                   | `jpeg`     | Yes  | Yes   | Yes    |
| PNG             | `.png`                                            | `png`      | Yes  | Yes   | Yes    |

## Usage

### Opening slides

```rust
use petunia::open;

// Open any supported format, detected from the file itself
let slide = open("slide.svs")?;

// Open a slide over http(s), s3, gs, azure or webdav (`remote` feature)
let remote = petunia::open_remote("s3://bucket/slide.ome.zarr")?;

// Get the main image, or another image by index
let image = slide.default_image().unwrap();
let second = slide.image(1);

// Get the label and macro images, when the slide has them
let (label, macro_image) = (slide.label(), slide.macro_image());

// List every image with its role, size and number of levels
for image in slide.images() {
    let (w, h) = image.dimensions();
    println!("{:?} {w}x{h} {} levels", image.role(), image.level_count());
}

// Read typed metadata, or any raw vendor key
let meta = slide.metadata();
println!("{:?} {:?} {:?}", meta.mpp_x(), meta.objective_power(), meta.get("aperio.AppMag"));

// Read what is drawn over the slide, in level 0 pixels of the image each group names
for group in &slide.annotations()?.groups {
    for annotation in group.iter() {
        println!("{:?} {:?} {:?}", annotation.shape(), annotation.label(), annotation.bounds());
    }
}

// Supply a pixel size the slide lacks; it is marked as asserted, not measured
let mut meta = slide.metadata().clone();
meta.assert_value(petunia::metadata::MPP_X, "0.25");
meta.assert_value(petunia::metadata::MPP_Y, "0.25");
let slide = slide.with_metadata(meta);
```

### Reading pixels

```rust
use petunia::{open, Filter, Plane, Region};

let slide = open("slide.svs")?;
let image = slide.default_image().unwrap();

// Read 1024x1024 pixels at full resolution (coordinates are always level 0)
let region = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;

// Read the same tissue at 0.5 µm/px, or at 20x
let at_mpp = image.read(Region::bbox(0, 0, 1024, 1024).mpp(0.5).filter(Filter::Box))?;
let at_20x = image.read(Region::bbox(0, 0, 1024, 1024).mag(20.0).filter(Filter::Box))?;

// Read a 512x512 patch at 0.5 µm/px, anchored at a point
let patch = image.read(Region::at(1000, 1000).size(512, 512).mpp(0.5).filter(Filter::Box))?;

// Read the whole slide as a thumbnail whose longest edge is 1024
let thumb = image.read(Region::all().fit(1024).filter(Filter::Box))?;

// Read one channel, or all channels in planar (C, H, W) order
let green = image.read(Region::bbox(0, 0, 1024, 1024).level(0).c(1..2))?;
let chw = image.read(Region::bbox(0, 0, 1024, 1024).level(0).planar())?;

// Read one (t, z) plane, or a [T, Z, Y, X, C] hypercube
let plane = image.read(Region::bbox(0, 0, 1024, 1024).level(0).plane(Plane::at(0, 6)))?;
let cube = image.read(Region::bbox(0, 0, 1024, 1024).level(0).t(0..1).z(0..12).c(0..5))?;

// Drop what the reads built up, such as caches and first-read indexes, keeping the slide open
slide.release();
```

### Iterating tiles

```rust
use petunia::{open, Filter, Tiles};

let slide = open("slide.svs")?;
let image = slide.default_image().unwrap();

// Walk 256x256 tiles at full resolution; edge tiles are trimmed, not padded
for tile in image.tiles(Tiles::size(256, 256).level(0))? {
    let tile = tile?;
    println!("{} {}", tile.slide_x, tile.slide_y);
}

// Walk the tiles exactly as the file stores them
for tile in image.tiles(Tiles::native().level(0))? {
    let pixels = tile?.pixels;
}

// Decode 256x256 tiles at 0.5 µm/px on 8 threads, seam-free across tiles
image.par_tiles(Tiles::size(256, 256).mpp(0.5).filter(Filter::Box).threads(8), |tile| {
    let pixels = &tile.pixels;
    Ok(())
})?;
```

### Writing outputs

| Output | Contents |
| --- | --- |
| `.ome.zarr` | Every image, its pyramid and metadata, as OME-Zarr (NGFF 0.5, or 0.6) |
| `.ozx` | The same as `.ome.zarr`, zipped into one file |
| `.zarr` | One image at one level, as a plain Zarr v3 array |
| `.ome.tiff` | Every image as a pyramidal OME-TIFF (BigTIFF) |

```rust
use petunia::convert::{self, ConvertOptions};
use petunia::{open, LevelPolicy, MetadataDetail, WriteOptions};

let slide = open("slide.svs")?;

// Write an OME-Zarr store, with the format taken from the extension
convert::convert_auto(&slide, "slide.ome.zarr".as_ref())?;

// Write a single-file .ozx with a rebuilt six-level pyramid and every source property
let opts = ConvertOptions {
    levels: LevelPolicy::Rebuild(6),
    detail: MetadataDetail::Full,
    ..Default::default()
};
convert::convert(&slide, "slide.ozx".as_ref(), &opts)?;

// Write a pyramidal OME-TIFF
let report = convert::write(&slide, "slide.ome.tiff".as_ref(), &WriteOptions::default())?;

// Print what the output could not keep, such as images a format has no room for
for note in &report.notes {
    eprintln!("{note}");
}
```

## Command-line tools

```bash
# Print a slide's images, levels, axes and metadata
petunia info slide.svs

# Convert any slide; the output format follows the extension
petunia convert slide.svs slide.ome.zarr

# Convert to a single-file .ozx with a rebuilt six-level pyramid
petunia convert slide.ndpi slide.ozx --levels rebuild=6

# Save a PNG overview whose longest edge is 1024
petunia thumbnail slide.svs overview.png --max-edge 1024

# Save one region of level 0 as a JPEG; the extension picks the format
petunia extract slide.svs roi.jpg --region 12000,8000,2048,2048 --level 0

# Check an OME-Zarr store against the specification
petunia validate slide.ome.zarr

# Open a slide in the viewer (needs the `viewer` feature)
petunia view slide.svs
```

<p align="center">
  <img src="assets/viewer.png" width="640" alt="petunia view showing a whole-slide image">
</p>

## Python

```python
import petunia

# Open any supported slide
slide = petunia.Scan("slide.svs")

# Read a 1024x1024 region of level 0 as a NumPy (H, W, C) array
region = slide.level(0)[0:1024, 0:1024]

# Iterate 256x256 tiles at 0.5 µm/px, decoded in parallel
res = slide.resolve(mpp=0.5)
for tile in slide.level(res.level).par_tiles_at(res, (256, 256), "box", threads=8):
    arr = tile.image

# Write an OME-Zarr store
petunia.convert(slide, "slide.ome.zarr")
```

See [petunia-python](crates/petunia-python) for the full Python API.

## Development

petunia is a Cargo workspace with one crate per format, plus the shared core,
codecs, CLI and Python bindings, and each crate has its own README. It is
tested by 2,318 tests across a set of real and synthetic images covering
every supported format, along with many hours of fuzzing. The unsafe code, the
SIMD kernels, and codec inner loops in petunia-kernels, petunia-jpeg,
petunia-jpeg2000 and petunia-zstd, are also checked under Miri on both the
scalar and x86 vector paths. Miri can't run inline assembly, so that is tested
and fuzzed against plain Rust and other decoders instead. Due to its size, the
test suite remains independent of the repo for now.

## Contributing

Bug fixes, measured performance improvements and new formats are welcome, in
pure, preferably safe, Rust with no C or C++ dependencies. While AI-generated
contributions are fine, please ensure any proposed changes or fixes are
supported by evidence, e.g. via tests and explicit human review. Issues with
massive blocks of prose will likely be closed, and excessive, unproductive spam
from agents will be blocked.

## License

Mozilla Public License 2.0; see [LICENSE.md](LICENSE.md).
