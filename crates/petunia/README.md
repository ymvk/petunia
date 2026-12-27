# petunia

One API over every petunia whole-slide reader and writer, with the format detected from the file.

## Usage

```rust
use petunia::{open, Backend, Filter, Region, Tiles};

// Name the backend a path resolves to, and the Cargo feature it needs
let backend = Backend::detect("slide.ome.tiff")?;
println!("{backend:?} needs feature {}", backend.feature_name());

// Open any enabled format; nothing is decoded yet
let slide = open("slide.svs")?;
let image = slide.default_image().unwrap();

// Read the pixel size and magnification, or None when the slide states none
let meta = slide.metadata();
println!("{:?} {:?} {:?}", meta.mpp_x(), meta.objective_power(), meta.get("aperio.AppMag"));

// Read what is drawn over the slide, in level 0 pixels of the image each group names
for group in &slide.annotations()?.groups {
    for annotation in group.iter() {
        println!("{:?} {:?} {:?}", annotation.shape(), annotation.label(), annotation.bounds());
    }
}

// List every image with its role, size and number of levels
for img in slide.images() {
    println!("{:?} {:?} {} levels", img.role(), img.dimensions(), img.level_count());
}

// Read 1024x1024 pixels of level 0; coordinates are level 0 at every resolution
let region = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;

// Read the same tissue at 0.5 µm/px; a read that resamples needs a filter
let scaled = image.read(Region::bbox(0, 0, 1024, 1024).mpp(0.5).filter(Filter::Box))?;

// Read the first channel of the image's default (t, z) plane
let channel = image.read(Region::bbox(0, 0, 512, 512).level(0).plane(image.default_plane()).c(0..1))?;

// Decode 256x256 tiles at 0.5 µm/px in parallel; edge tiles are trimmed
image.par_tiles(Tiles::size(256, 256).mpp(0.5).filter(Filter::Box), |tile| {
    let (x, y, pixels) = (tile.slide_x, tile.slide_y, &tile.pixels);
    Ok(())
})?;

// Read a thumbnail whose longest edge is at most 512
let thumb = petunia::ops::thumbnail(&slide, 512)?;

// Supply a pixel size the slide lacks; the value is marked as asserted
let slide = slide.with_mpp(0.25, 0.25);

// Use a reader's own API through its submodule
let aperio = petunia::svs::Scan::open("slide.svs")?;
```

### Converting

```rust
use petunia::convert::{self, ConvertOptions};
use petunia::{open, LevelPolicy, WriteOptions};

let slide = open("slide.svs")?;

// Write OME-Zarr, with the format taken from the extension (`ome-zarr-write`)
convert::convert_auto(&slide, "slide.ome.zarr".as_ref())?;

// Write a single-file .ozx with a rebuilt six-level pyramid
let opts = ConvertOptions { levels: LevelPolicy::Rebuild(6), ..Default::default() };
convert::convert(&slide, "slide.ozx".as_ref(), &opts)?;

// Write a pyramidal OME-TIFF (`ome-tiff-write`)
let report = petunia::write(&slide, "slide.ome.tiff".as_ref(), &WriteOptions::default())?;

// Print what the output could not keep
for note in &report.notes {
    eprintln!("{note}");
}
```

### Remote slides

```rust
use petunia::{open_remote, open_remote_with, OpenOptions};

// Open a slide by URL; the format comes from the URL's extension (`remote`).
// `petunia::open` takes the same URL. Failed requests retry and stalled ones time out
let slide = open_remote("https://example.org/slide.svs")?;

// The same retries and timeouts, against a custom S3 endpoint
let mut opts = OpenOptions::resilient();
opts.remote.s3.endpoint = Some("http://localhost:9000".into());
let slide = open_remote_with("s3://bucket/slide.svs", &opts)?;
```

Multi-file formats (MIRAX, VMS, Trestle, VSI) and DICOM folders open only from a local path.

### Colour

```rust
use petunia::{open, Region, SrgbTransform};

let slide = open("slide.svs")?;
let image = slide.default_image().unwrap();
// Read a region, then convert its device RGB to sRGB with the embedded profile (`icc`)
let mut region = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;
if let Some(transform) = SrgbTransform::for_image(image) {
    // `false` when the pixels are not 8-bit RGB, which are then left as they were
    let _converted = transform.apply(&mut region);
}
```

## Features

Every feature but `remote` is on by default, and `all` names the same set.

| Area | Features |
| --- | --- |
| Readers | `svs` (Aperio SVS), `ndpi` (Hamamatsu NDPI), `ome-tiff` (`.ome.tif`, `.companion.ome`), `ome-zarr` (`.ome.zarr`, `.zarr`, `.ozx`), `tiff` (generic and ImageJ), `philips`, `trestle`, `huron`, `ventana` (BIF), `qptiff`, `czi`, `zvi`, `vsi`, `kfbio`, `isyntax`, `dicom` (WSI folders), `vms`, `scn`, `mrxs`, `jpeg`, `png` |
| Writers | `ome-zarr-write` (OME-Zarr, `.zarr`, `.ozx`, HCS plates), `ome-tiff-write` (pyramidal OME-TIFF), `image-write` (PNG, JPEG, plain TIFF) |
| Extras | `icc` (ICC to sRGB), `remote` (http, https, s3, gs, azure, webdav; off by default) |

```toml
[dependencies]
# Every format, and remote reads
petunia = { version = "0.1", features = ["remote"] }
```

A smaller build turns the default off and names its formats, as in `default-features = false, features = ["svs", "ndpi"]`. Leaving out `ome-zarr` also leaves out the C compression libraries its codecs build.

## Dependencies

`petunia-core`, `petunia-remote` (`remote`), and one reader crate per enabled format.
