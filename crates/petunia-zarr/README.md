# petunia-zarr

Zarr v2 and v3 arrays in pure Rust, with their metadata, chunk keys and codecs, and reads of any region from a store.

## Usage

```rust
use std::sync::Arc;
use petunia_zarr::{Array, CacheMode, ChunkCache, DirStore};

// The array under `0` of a store on disk, its zarr.json or .zarray
let store = Arc::new(DirStore::new("image.ome.zarr"));
let array = Array::open(store, "0")?;
println!("{:?} of {:?} in chunks of {:?}", array.meta().shape, array.meta().data_type, array.meta().chunk_shape);

// A region, in C order and little-endian bytes, decoded on up to 4 threads
let bytes = array.read(&[0, 0, 0, 1024, 1024], &[1, 3, 1, 512, 512], 4)?;

// Keep up to 64 MiB of decoded chunks for reads that revisit them
let array = array.with_cache(Some(Arc::new(ChunkCache::new(CacheMode::Decoded, 64 << 20))));
```

## Coverage

| Area | Supported |
| --- | --- |
| Metadata | v3 `zarr.json`, v2 `.zarray`, regular chunk grids |
| Chunk keys | v3 `default` and `v2`, either separator |
| Element types | `bool`, signed and unsigned integers of 8 to 64 bits, `float16`, `float32`, `float64` |
| Codecs | `bytes` in either byte order, `transpose`, `sharding_indexed`, `blosc`, `zstd`, `gzip`, `zlib`, `crc32c` |
| v2 | C and F order, the blosc, zstd, zlib and gzip compressors |
| Reading | Whole chunks decoded in place, inner chunks through shard indexes, fill values, encoded and decoded chunk caches |

## Dependencies

petunia-core, petunia-kernels, petunia-blosc, petunia-zstd, petunia-codec, serde_json.
