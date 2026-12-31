# petunia-remote

A `petunia_core::Source` that reads a slide's byte ranges over HTTP, S3, GCS, Azure, WebDAV or FTP.

## Usage

```rust
use std::sync::Arc;

use petunia_remote::options::{RemoteOptions, S3Options};
use petunia_remote::HttpRangeSource;

// Open an object by URL; credentials come from the environment, else access is anonymous
let source = HttpRangeSource::open("https://example.org/slides/a.svs")?;

// Hand it to any reader's `from_source`
let slide = petunia_svs::Scan::from_source(Arc::new(source))?.to_scan();

// Set the S3 region and endpoint, and retry and time out transient failures
let opts = RemoteOptions {
    s3: S3Options {
        region: Some("eu-west-2".into()),
        endpoint: Some("https://s3.example.org".into()),
        ..Default::default()
    },
    ..RemoteOptions::resilient()
};
let source = HttpRangeSource::open_with("s3://bucket/slides/a.svs", &opts)?;

// Widen small reads to 1 MiB blocks, and hold up to 64 MiB of prefetched ranges
let source = source.with_coalesce_block(1 << 20).with_readahead_budget(64 << 20);
```

`petunia::open_remote` wraps this source and picks the reader from the URL.

## Coverage

| Area | Supported |
| --- | --- |
| Schemes | `file`, `http`, `https`, `s3`, `gs`, `azure`, `webdav`, `webdavs`, `ftp`, `ftps` |
| S3 | Access key, secret, session token, region, endpoint, forced anonymous, the `AWS_*` environment variables, and `credential_chain` for profiles, `~/.aws` and instance roles |
| Signed links | `http` and `https` URLs with a signature or token in the query, also those signed for reading alone |
| GCS | Inline credential, credential path, Application Default Credentials, forced anonymous |
| Azure | `azure://account/container/key`, account key, SAS token, endpoint override |
| WebDAV, FTP | Basic auth, or `ftp://user:password@host` userinfo |
| Resilience | Retry with jittered backoff, per-request timeouts |
| Forked processes | A source opened before a fork reads in the child; on macOS not over an encrypted scheme |
| Reads | Aligned block coalescing, concurrent readahead through `Source::prefetch` |

## Dependencies

`petunia-core`, `opendal`, `reqwest`, `http`, `tokio`, `url` and `percent-encoding`.
