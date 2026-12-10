# petunia-cli

The `petunia` command, which inspects and converts every slide format the `petunia` library reads.

## Install

```bash
# Install the `petunia` binary
cargo install petunia-cli

# Add reading slides from http(s), s3, gs, azure or webdav URLs
cargo install petunia-cli --features remote

# Add the slide viewer
cargo install petunia-cli --features viewer
```

## Commands

```bash
# Print a slide's images, levels, axes and metadata
petunia info slide.svs

# Print the same summary as JSON
petunia info slide.svs --json

# Convert any slide; the output format follows the extension (.zarr, .ome.zarr, .ozx, .ome.tiff)
petunia convert slide.svs slide.ome.zarr

# Convert to a single-file .ozx with a rebuilt six-level pyramid and every source property
petunia convert slide.ndpi slide.ozx --levels rebuild=6 --metadata full

# Convert with a segmentation mask written to labels/nuclei
petunia convert slide.svs slide.ome.zarr --labels nuclei.tif

# List the keys inside an OME-Zarr, .zarr or .ozx store, or a .ozx URL
petunia ls slide.ozx

# Check an OME-Zarr store against the specification
petunia validate slide.ome.zarr

# Save a PNG overview whose longest edge is 1024
petunia thumbnail slide.svs overview.png --max-edge 1024

# Save one region of level 0 as a JPEG
petunia extract slide.svs roi.jpg --region 12000,8000,2048,2048 --level 0

# Save focal planes 0 to 3 of a fluorescence stack as a TIFF hyperstack
petunia extract stack.czi stack.tif --z 0..4

# Open one or more slides in the viewer (needs the `viewer` feature)
petunia view slide.svs
```

`thumbnail` and `extract` pick the output format from the extension, one of `.png`, `.jpg`, `.tif`, `.ome.tif`, `.ome.zarr`, `.ozx` or `.zarr`.

With the `remote` feature, `info`, `convert`, `thumbnail`, `extract` and `view` take a URL in place of a path.

### Convert flags

| Flag | Values | Description |
| --- | --- | --- |
| `--format` | `zarr`, `ome-zarr`, `ozx`, `ome-tiff` | Output format, overriding the extension |
| `--levels` | `source` (default), `single`, `rebuild=N` | Copy the source pyramid, write level 0 only, or rebuild N levels at 2x steps |
| `--images` | `all` (default), `main` | Every image including label and macro, or the main pyramid only |
| `--metadata` | `minimal`, `standard` (default), `full` | Structure only, plus pixel size and channels, or plus every source property |
| `--ngff-version` | `0.5` (default), `0.6` | NGFF revision of `.ome.zarr` and `.ozx` output |
| `--codec` | `blosc` (default), `zstd`, `gzip`, `deflate`, `lzw`, `none` | Compression; OME-TIFF takes `deflate`, `lzw` or `none` and maps `blosc` to `deflate` |
| `--clevel` | `1` to `9` (default `6` for `gzip` and `deflate`, `5` for `zstd` and `blosc`) | Compression level |
| `--blosc-compressor` | `zstd` (default), `lz4`, `lz4hc`, `blosclz`, `snappy`, `zlib` | Inner compressor for `blosc` |
| `--blosc-shuffle` | `bit` (default), `byte`, `none` | Pre-shuffle for `blosc` |
| `--chunk` | `WxH` | Chunk shape (default `512x512`), or the tile size for OME-TIFF |
| `--shard` | `WxH` | Zarr inner chunk shape, which turns `--chunk` into the shard and must divide it |
| `--checksum` | flag | Append a crc32c checksum to each Zarr chunk |
| `--labels` | `PATH` or `PATH:NAME` | Segmentation mask for the OME-Zarr `labels/` group, repeatable |

### Extract flags

| Flag | Values | Description |
| --- | --- | --- |
| `--region` | `X,Y,WIDTH,HEIGHT` | Rectangle in the chosen level's own pixels rather than level 0 (default whole level) |
| `--level` | integer (default `0`) | Pyramid level, where `0` is full resolution |
| `--image` | integer | Image index as `petunia info` lists it (default main pyramid) |
| `--channels` | `N` or `START..END` | One channel or a half-open range, 1 to 4 channels for a PNG (default all) |
| `--z` | `N` or `START..END` (default `0`) | Focal plane, or a range for a TIFF, OME-TIFF or Zarr output |
| `--t` | `N` or `START..END` (default `0`) | Timepoint, or a range for a TIFF, OME-TIFF or Zarr output |
| `--quality` | 1 to 100 (default `90`) | JPEG quality, also taken by `thumbnail` |

### Validate

```bash
# Check a store or a .ozx; stdout is one JSON object with `valid` and `message`
# A store fails on anything that makes it unreadable, such as a dataset path naming no array
petunia validate slide.ozx

# Ask only whether the documents satisfy the schema, as the specification's own verdict does
petunia validate slide.ome.zarr --schema-only

# Judge one attributes document against the strict schema profile and print each finding to stderr
petunia validate attrs.json --profile strict --explain
```

The exit status is 0 when `valid` is true and 1 when it is false. Input holding no OME-Zarr
document, such as a plain `.zarr` or an empty directory, is not valid. `--schema-only` exits 0
every time and calls a document of a kind petunia does not read valid, which is what the
specification's own conformance runner expects.

## Output

```bash
# Print errors only
petunia -q convert slide.svs slide.ome.zarr

# Also print notes that change nothing about the result; PETUNIA_VERBOSE=1 does the same
petunia -v convert slide.svs slide.ome.zarr
```

Listings, summaries and JSON go to stdout, and status lines, notes and errors go to stderr.
