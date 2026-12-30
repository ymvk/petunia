# petunia (Python)

Python bindings that read every slide format petunia supports into NumPy arrays, write arrays to image files and convert slides to OME-Zarr.

## Install

```bash
# Install from PyPI; the wheels also read http(s), s3, gs, azure and webdav URLs
pip install petunia

# Or build from source; add `--features remote` to read URLs
pip install maturin numpy && cd crates/petunia-python && maturin develop --release
```

## Quickstart

```python
import petunia

# Open any supported slide, detected from the file itself
slide = petunia.Scan("slide.svs")

# List every image with its role, size and channel count
for image in slide.images:
    print(image["role"], image["width"], image["height"], image["n_channels"])

# Read typed metadata, which is None when absent, or any raw key
meta = slide.metadata
print(meta.mpp_x, meta.objective_power, meta.get("aperio.AppMag"))

# Supply a pixel size the slide lacks; it is marked as asserted, not measured
slide = slide.with_mpp(0.25, 0.25)

# See what the reader noticed while opening, such as an image it left out
print(slide.notes)

# Read a 1024x1024 region of level 0 as a NumPy (H, W, C) array
level = slide.level(0)
region = level[0:1024, 0:1024]
```

## Reading pixels

| Method | Returns |
| --- | --- |
| `level[y0:y1, x0:x1]`, `level[y0:y1, x0:x1, c]` | `(H, W, C)` at the first plane, where an int index drops its axis |
| `level.read_plane(plane, c, y, x)` | `(H, W, C)` at any `(t, z)` plane |
| `level.read_cyx(c, y, x)` | `(H, W, C)` for a channel selection at the first plane |
| `level.read_rgb(y, x)` | `(H, W, 3)` from an RGB level |
| `level.read(t=, c=, z=, y=, x=)` | `(T, C, Z, Y, X)`, always 5-D |
| `level.resize(size, filter)` | The whole level resampled to `(width, height)` |
| `level.read_reduced(shift)` | The whole level at 1/2, 1/4 or 1/8 where its codec decodes reduced, else `None` |
| `level.read_region_at(res, filter, y, x)` | A crop at a resolved physical resolution |

```python
# Read five channels of a twelve-plane Z-stack as a (1, 5, 12, 1024, 1024) array
cube = level.read(c=slice(0, 5), z=slice(0, 12), y=slice(0, 1024), x=slice(0, 1024))
```

Every decode releases the GIL, so a thread pool over `level[...]` scales.

## Physical resolution

```python
# Resolve 0.5 µm/px to a level plus a residual rescale (or magnification=20, downsample=4)
res = slide.resolve(mpp=0.5)

# Walk seam-free 256x256 tiles at that resolution and map each back to level-0 coordinates
for tile in slide.tiles_at(res, (256, 256), filter="box"):
    x0, y0 = res.to_base(tile.x, tile.y)
```

A filter is required, as `"nearest"`, `"box"`, `"bilinear"`, `"bicubic"`, `"lanczos3"` or a `petunia.Filter`.

## Parallel tiling

```python
# Decode tiles on 8 threads, at most 16 ahead of the loop; they arrive in completion order
for tile in slide.par_tiles_at(res, (256, 256), "box", threads=8, queue=16):
    arr, col, row = tile.image, tile.col, tile.row

# Group the tiles into (N, H, W, C) batches with their coordinates
for batch, coords in slide.level(res.level).par_tiles_at(res, (256, 256), "box", threads=8).batched(32):
    preds = model(batch)

# Decode every native tile of a level into one (N, H, W, C) array
stack, coords = slide.level(2).par_native_tiles(threads=8).to_numpy_stack()
```

`par_tiles(tile_size)` and `par_tiles_scaled(tile_size, size, filter)` take the same `threads` and `queue`.

In a program that runs several processes, such as a data loader, give each one a share of the cores.

```python
# Every read and walk in this process now uses 4 threads unless it is given a number
petunia.set_num_threads(4)
```

## Many slides

```python
# Keep up to 256 MiB of decoded stored tiles, for walks that revisit them
slide = petunia.Scan("slide.svs").with_tile_cache(256 * 2**20)
for tile in slide.level(0).native_tiles():
    pixels = tile.image
print(slide.cache_stats["hit_rate"])

# Drop what reading built up, such as caches and tile indexes, while keeping each slide open
for epoch in range(epochs):
    for slide in slides:
        batch = [slide.level(0)[y:y + 256, x:x + 256] for x, y in coords]
        slide.release()
```

An open slide holds well under 1 MB until it is read, and `release()` returns it to about that.

## Colour

```python
# Convert a uint8 RGB region to sRGB in place, when the slide has an ICC profile
cm = slide.srgb_transform()
if cm is not None:
    cm.apply(region)

# Show a 16-bit fluorescence channel as uint8 through its recorded display window
tile = level.read_cyx(1, slice(0, 512), slice(0, 512))
shown = petunia.apply_window(tile, slide.channel_info[1]["window"])

# Stretch a channel that records no window over its own range instead
shown = petunia.normalize(tile)
```

`convert_sample_type(array, dtype)` and `to_u8(array)` change dtype without windowing.

## Remote slides

```python
# Open a slide in a bucket; failed requests retry, and credentials come from the environment
slide = petunia.Scan.open_remote("s3://bucket/slide.svs")

# Also look for credentials in ~/.aws, the profile AWS_PROFILE names and the instance's role
private = petunia.Scan.open_remote("s3://bucket/private.svs", s3_credential_chain=True)

# Read an S3-compatible store anonymously, keeping up to 64 MiB of fetched OME-Zarr chunks per level
store = petunia.Scan.open_remote(
    "s3://bucket/slide.ome.zarr", anonymous=True, s3_endpoint="http://localhost:9000", chunk_cache=64 * 2**20
)
```

`petunia.Scan(url)` opens the same URLs with the defaults, and `level.prefetch([(col, row), ...])` starts fetching stored tiles before they are read.

## Convert

```python
import warnings

# Write an OME-Zarr store, with the format taken from the extension
petunia.convert(slide, "slide.ome.zarr")

# Write a single-file .ozx with a rebuilt six-level pyramid, zstd chunks and every source property
petunia.convert(slide, "slide.ozx", levels=6, codec="zstd", metadata="full")

# Write a segmentation mask into the output's labels/nuclei group
petunia.convert(slide, "slide.ozx", labels={"nuclei": petunia.Scan("mask.tif")})

# Write a pyramidal OME-TIFF with LZW tiles of 1024x1024
petunia.convert(slide, "slide.ome.tiff", codec="lzw", chunk="1024x1024")

# Silence the warnings a conversion raises for what it could not keep
warnings.filterwarnings("ignore", category=petunia.PetuniaWarning)
```

`convert` writes `.ome.zarr`, `.ozx`, `.zarr` and `.ome.tiff`, and takes `format`, `images`, `chunk`, `shard`, `checksum`, `clevel`, `blosc_compressor`, `blosc_shuffle` and `ngff_version` as the CLI flags of those names.

## Write an array

```python
# Write a region as a JPEG at quality 85, with the slide's pixel size
petunia.write(level[0:1024, 0:1024], "roi.jpg", mpp=slide.metadata.mpp, quality=85)

# Write a (T, C, Z, Y, X) block as an OME-TIFF with its channel names
petunia.write(cube, "cube.ome.tiff", mpp=0.5, mpp_z=2.0, channel_names=["DAPI", "CD3", "CD8", "PanCK", "AF"])
```

`write` takes the shapes `Level` reads return. The extension picks the format, one of `.png`, `.jpg`, `.tif`, `.ome.tif`, `.ome.zarr`, `.ozx` or `.zarr`.

## Annotations

```python
# Go through what is drawn over the slide, in level 0 pixels of the image each group names
for group in slide.annotations():
    for annotation in group:
        print(group.name, annotation.shape, annotation.label, annotation.bounds)

# Take a large group as arrays; shape i has the points points[offsets[i]:offsets[i + 1]]
for group in slide.annotations():
    points, offsets = group.points, group.offsets

# Read an Aperio annotation file that is not beside its slide
groups = slide.annotations("annotations/slide.xml")
```

Annotations are read from OME-TIFF and CZI files, from the annotation instances in a DICOM folder, and for SVS from the `.xml` file beside the slide.

## Associated images

```python
# List the label, macro and thumbnail images
print(slide.associated_images)

# Decode the label image
label = slide.decode_associated("label")

# Get an overview whose longest edge is at most 1024
thumb = slide.thumbnail(1024)
```
