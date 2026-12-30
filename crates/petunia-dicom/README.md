# petunia-dicom

A self-contained reader for DICOM whole-slide images (VL Whole Slide Microscopy Image).

## Usage

```rust
use petunia_core::{Filter, Region, Tiles};
use petunia_dicom::Scan;

// Open the folder holding one slide's .dcm instances
let store = Scan::open("study/series")?;

// Hold up to 128 MiB of decoded frames for the whole slide (32 MiB by default, 0 turns it off)
store.set_frame_cache_budget(128 * 1024 * 1024);
let slide = store.to_scan();

// Read the pixel size, magnification, focal-plane spacing and slice thickness
let meta = slide.metadata();
println!("{:?} {:?} {:?}", meta.mpp_x(), meta.objective_power(), meta.mpp_z());
println!("{:?}", meta.get("dicom.slice_thickness_um"));

// Read the annotation instances beside the slide's own, in its level 0 pixels
for group in &slide.annotations()?.groups {
    for annotation in group.iter() {
        println!("{:?} {:?} {:?}", annotation.shape(), annotation.label(), annotation.bounds());
    }
}

// List the main pyramid, label, overview and thumbnail with their sizes
for image in slide.images() {
    println!("{:?} {:?} {} levels", image.role(), image.dimensions(), image.level_count());
}

// Read a 1024x1024 region at full resolution
let image = slide.default_image().unwrap();
let region = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;

// Read one optical path at the default focal plane; each path is a channel
let plane = image.read(Region::bbox(0, 0, 512, 512).level(0).plane(image.default_plane()).c(0..1))?;

// Read the whole slide as a thumbnail whose longest edge is 512
let thumb = image.read(Region::all().fit(512).filter(Filter::Box))?;

// Get the embedded ICC profile; pixels come back as stored, with no colour conversion
let icc = image.icc_profile();

// Decode the file's own frames in parallel
image.par_tiles(Tiles::native().level(0), |tile| {
    let pixels = &tile.pixels;
    Ok(())
})?;
```

A level with several optical paths reads planar, one channel per path, and an RGB level reads interleaved.

## Coverage

| Area | Supported |
| --- | --- |
| Container | Folder of SOP instances, where files that are not DICOM are left out with a note, explicit and implicit VR little-endian, images joined across instances by `ConcatenationUID` |
| Frame addressing | `TILED_FULL` per PS3.3 C.7.6.17.3, `TILED_SPARSE`, frames spread over several fragments |
| Transfer syntaxes | JPEG Baseline and Extended, JPEG 2000 and HTJ2K (lossless and lossy), native uncompressed, RLE |
| Axes | Focal planes, optical paths as channels |
| Metadata | Pixel size, magnification, `mpp_z` from `SpacingBetweenSlices`, slice thickness, optical path names, ICC profile |
| Associated images | Label, overview and thumbnail |
| Annotations | Microscopy Bulk Simple Annotations, as pixels of any level or frame or as places on the slide, with measurements |

## Dependencies

`petunia-core`, `petunia-codec` (JPEG, RLE) and `petunia-jpeg2000`.
