# petunia-ome-zarr

A self-contained reader and writer for OME-Zarr (OME-NGFF) stores, `.ozx` archives and bare Zarr v3 arrays.

## Usage

```rust
use petunia_core::{Filter, Region, Tiles};
use petunia_ome_zarr::{detect, ChunkCacheOptions, Scan};

// Tell an image from an HCS plate or a single well
println!("{:?}", detect("store.ome.zarr")?);

// Open a directory store or a .ozx archive, caching up to 128 MiB of decoded chunks per level
let store = Scan::open("store.ome.zarr")?.with_chunk_cache(ChunkCacheOptions::decoded(128 << 20));
let slide = store.to_scan();

// Read the pixel size, present only when the axes declare a unit
println!("{:?}", slide.metadata().mpp_x());

// List each multiscales image with its size and axis extents
for image in slide.images() {
    let axes = image.axes();
    println!("{:?} {:?} c={} z={} t={}", image.role(), image.dimensions(), axes.c.size, axes.z.size, axes.t.size);
}

// Read channel names, colours and display windows from the omero block
let image = slide.default_image().unwrap();
for ch in image.channel_info() {
    println!("{:?} {:?} {:?}", ch.label, ch.color, ch.window);
}

// Read a 1024x1024 region at full resolution
let region = image.read(Region::bbox(0, 0, 1024, 1024).level(0))?;

// Read channel 0 of the default (t, z) plane
let plane = image.read(Region::bbox(0, 0, 512, 512).level(0).plane(image.default_plane()).c(0..1))?;

// Read the whole image as a thumbnail whose longest edge is 512
let thumb = image.read(Region::all().fit(512).filter(Filter::Box))?;

// Decode the store's own chunks in parallel
image.par_tiles(Tiles::native().level(0), |tile| {
    let pixels = &tile.pixels;
    Ok(())
})?;

// List the segmentation masks in the store's labels/ group
for label in store.labels() {
    println!("{} {:?}", label.path(), label.label().colors);
}
```

`Scan::open_remote` opens a store over http(s), s3, gs, azure or webdav behind the `remote` feature.

### HCS plates

```rust
use petunia_core::Region;
use petunia_ome_zarr::Plate;

// Open a plate and print its layout
let plate = Plate::open("plate.ome.zarr")?;
println!("{} rows, {} columns", plate.rows().len(), plate.columns().len());

// Read a 256x256 corner of every field of view in every well
for entry in plate.wells() {
    for field in plate.well(&entry.path)?.fields_iter() {
        let tile = field?.to_scan().default_image().unwrap().read(Region::bbox(0, 0, 256, 256).level(0))?;
    }
}
```

## Writing (`write` feature)

```rust
use petunia_core::{LevelPolicy, WriteOptions, Writer};
use petunia_ome_zarr::write::{
    write_labels, write_plate, Codec, EncodeOptions, LabelSpec, NgffWriteVersion, OmeZarrWriter,
    PlateField, PlateSpec, PlateWell, ZarrTarget,
};
use petunia_ome_zarr::{ImageLabel, Scan};

// Open the source
let slide = Scan::open("in.ome.zarr")?.to_scan();

// Write every image as a single-file .ozx with blosc chunks and the source pyramid
OmeZarrWriter::new(ZarrTarget::Ozx).write(&slide, "out.ozx".as_ref(), &WriteOptions::default())?;

// Write an NGFF 0.6 directory store with zstd chunks and a rebuilt five-level pyramid
OmeZarrWriter::new(ZarrTarget::OmeZarr)
    .with_encoding(EncodeOptions { codec: Codec::Zstd { level: 5 }, ..Default::default() })
    .with_ngff_version(NgffWriteVersion::V06)
    .write(&slide, "out.ome.zarr".as_ref(), &WriteOptions { levels: LevelPolicy::Rebuild(5), ..Default::default() })?;

// Describe a segmentation mask; any scan can be one
let nuclei = LabelSpec { name: "nuclei".into(), source: Scan::open("mask.ome.zarr")?.to_scan(), label: ImageLabel::default() };

// Add a labels/ group to an existing directory store
write_labels("out.ome.zarr".as_ref(), &[nuclei.clone()], &EncodeOptions::default(), &WriteOptions::default())?;

// Name masks up front to write them inside a .ozx, which is written in one pass
OmeZarrWriter::new(ZarrTarget::Ozx)
    .with_labels(vec![nuclei])
    .write(&slide, "labelled.ozx".as_ref(), &WriteOptions::default())?;

// Write a one-well plate directory from one scan per field of view
let well = PlateWell { row: "A".into(), column: "1".into(), fields: vec![PlateField { source: &slide, acquisition: None }] };
let spec = PlateSpec { wells: vec![well], ..Default::default() };
write_plate("plate.ome.zarr".as_ref(), &spec, &EncodeOptions::default(), &WriteOptions::default())?;
```

`ZarrTarget::Zarr` writes one image at one level as a bare array, and `EncodeOptions` also sets the chunk shape, sharding and per-chunk checksums.

## Coverage

| Area | Supported |
| --- | --- |
| NGFF versions | 0.4 (Zarr v2), 0.5 and 0.6 (Zarr v3), unitless axes |
| Containers | Directory store, `.ozx` (RFC-9), bare Zarr v3 array, HCS plate and well, `labels/` |
| Chunk codecs | blosc, zstd, gzip, zlib, sharding |
| Pixels | u8, u16, u32, i8, i16, i32, f32, f64, any TCZYX axis order |
| Metadata | Unit-aware pixel size, `omero` channels and render defaults, magnification, ICC profile and image roles under `attributes.petunia` |
| Reading | Encoded and decoded chunk caches, remote stores with coalesced range requests |
| Writing | `.zarr`, `.ome.zarr`, `.ozx`, every image streamed by chunk, copied, rebuilt or single-level pyramids, three metadata tiers, plates, point-sampled label pyramids |
| Validation | Typed NGFF model, levels 2 and 3, base and strict profiles, RFC-4 and RFC-5, `scene` documents |
