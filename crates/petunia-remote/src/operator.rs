// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Turning a URL into a storage operator, for every remote consumer here.
//!
//! Two rooting conventions share one implementation.
//!
//! - [`object_operator`] roots at the parent of the object the URL names and
//!   hands back that object's key, which is the single-object addressing
//!   [`crate::HttpRangeSource`] and therefore every vendor reader wants.
//! - [`directory_operator`] roots at the URL's path treated as a container,
//!   which is the keyed access under a prefix a zarr store wants, so opening an
//!   array by key resolves as it does on a local filesystem.
//!
//! Scheme dispatch, bucket and endpoint extraction, the S3 anonymous-access
//! rules and the shared runtime the blocking operator parks on are identical
//! between them, which is why they live here rather than once per consumer.
//!
//! # URL schemes
//!
//! `file`, `http`, `https`, `s3`, `gs`, `azure`, `webdav`, `webdavs`, `ftp` and
//! `ftps`. S3 reads its region from `AWS_REGION`, defaulting to `us-east-1`, an
//! endpoint override from `AWS_ENDPOINT_URL`, and falls back to anonymous
//! access when `AWS_ACCESS_KEY_ID` is unset, unless
//! [`S3Options::credential_chain`](crate::options::S3Options::credential_chain)
//! asks for the other places a credential may be. GCS falls back to it when it
//! finds no credential, and Azure always needs one.

use std::sync::{Arc, Condvar, Mutex, PoisonError};

use opendal::{Operator, blocking};
use petunia_core::{Error, Result};
use reqwest::header::HeaderValue;
use tokio::runtime::Runtime;
use url::Url;

use crate::options::RemoteOptions;
use crate::process::PerProcess;

static RT: PerProcess<Runtime> = PerProcess::new();

/// Shared multi-thread runtime driving the blocking operator's async core.
///
/// Two workers is enough for network-bound range fetches. It is built once and
/// kept for the process, so repeat opens do not re-pay the spin-up. A forked
/// child builds its own, as its parent's has no threads there.
fn shared_runtime() -> &'static Runtime {
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .worker_threads(2)
            .thread_name("petunia-remote")
            .build()
            .expect("petunia-remote runtime: build failed")
    })
}

/// The point in the URL's path the operator is rooted at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Root {
    /// Root at the path itself, for a URL that names a container.
    Dir,
    /// Root at the path's parent, for a URL that names an object.
    Parent,
}

/// Everything needed to read one object, meaning the blocking handle that
/// satisfies synchronous reads, the async handle a readahead task drives, and
/// the object's key relative to the operator's root.
///
/// Both handles wrap the *same* built operator, since `blocking::Operator::new`
/// takes the async one, so they share its configuration and connection pool
/// rather than being two independent clients.
///
/// They work in the process that built them. In a child forked from it their
/// requests are never answered, so a child builds its own.
#[derive(Debug)]
pub struct ObjectAccess {
    /// Handle for synchronous reads.
    ///
    /// Parks on the shared runtime internally.
    pub blocking: blocking::Operator,
    /// Handle for work spawned onto the runtime, e.g. concurrent readahead.
    pub asynchronous: Operator,
    /// The object's key, relative to the operator's root.
    pub key: String,
}

/// Build an operator rooted at the parent of the object `url` names, together
/// with that object's key.
///
/// # Errors
///
/// [`Error::InvalidFormat`] for an unparseable URL or one whose path has no
/// final segment, and [`Error::UnsupportedFormat`] for an unknown scheme.
pub fn object_operator(url: &str) -> Result<ObjectAccess> {
    object_operator_with(url, &RemoteOptions::default())
}

/// As [`object_operator`], with explicit credentials / retry / timeouts.
///
/// # Errors
///
/// As [`object_operator`].
pub fn object_operator_with(url: &str, opts: &RemoteOptions) -> Result<ObjectAccess> {
    let parsed = parse(url)?;
    // Decoded for the same reason the root is: the key goes to OpenDAL, which
    // encodes it again. A slide called `a b.svs` is `a%20b.svs` in the URL and
    // must be handed over as `a b.svs`.
    let key = match decoded_path(&parsed).rsplit_once('/') {
        Some((_, name)) if !name.is_empty() => name.to_string(),
        _ => {
            return Err(Error::InvalidFormat(format!(
                "URL {url:?} does not name an object (no final path segment)"
            )));
        }
    };
    let rt = shared_runtime();
    let _enter = rt.enter();
    let asynchronous = build(&parsed, Root::Parent, opts)?;
    let blocking = blocking::Operator::new(asynchronous.clone())
        .map_err(|e| io_err(format!("OpenDAL blocking::Operator::new failed: {e}")))?;
    Ok(ObjectAccess {
        blocking,
        asynchronous,
        key,
    })
}

/// The runtime the blocking handles of this process park on, for callers that need to spawn
/// their own async work against an [`ObjectAccess::asynchronous`] handle.
pub fn runtime_handle() -> tokio::runtime::Handle {
    shared_runtime().handle().clone()
}

/// Build a blocking operator rooted at `url`'s path, treated as a container.
///
/// Keys handed to the operator afterwards resolve relative to it. As with
/// [`ObjectAccess`], a forked child builds its own.
///
/// # Errors
///
/// [`Error::InvalidFormat`] for an unparseable URL, and
/// [`Error::UnsupportedFormat`] for an unknown scheme.
pub fn directory_operator(url: &str) -> Result<blocking::Operator> {
    directory_operator_with(url, &RemoteOptions::default())
}

/// As [`directory_operator`], with explicit credentials / retry / timeouts.
///
/// # Errors
///
/// As [`directory_operator`].
pub fn directory_operator_with(url: &str, opts: &RemoteOptions) -> Result<blocking::Operator> {
    let parsed = parse(url)?;
    blocking_operator(&parsed, Root::Dir, opts)
}

fn parse(url: &str) -> Result<Url> {
    Url::parse(url).map_err(|e| Error::InvalidFormat(format!("invalid URL {url:?}: {e}")))
}

fn blocking_operator(url: &Url, root: Root, opts: &RemoteOptions) -> Result<blocking::Operator> {
    // Build under a runtime guard: `blocking::Operator::new()` calls
    // `Handle::try_current()`, and the per-request blocking path needs that
    // same handle alive for the process.
    let rt = shared_runtime();
    let _enter = rt.enter();
    let async_op = build(url, root, opts)?;
    blocking::Operator::new(async_op)
        .map_err(|e| io_err(format!("OpenDAL blocking::Operator::new failed: {e}")))
}

/// Whether requests to `url` are encrypted, and the server's certificate thus
/// checked.
fn checks_certificates(url: &Url, opts: &RemoteOptions) -> bool {
    let endpoint = match url.scheme() {
        "file" | "http" | "webdav" | "ftp" => return false,
        "s3" => opts.s3.endpoint.clone().or_else(|| std::env::var("AWS_ENDPOINT_URL").ok()),
        "azure" => opts.azure.endpoint.clone(),
        _ => None,
    };
    !endpoint.is_some_and(|at| at.starts_with("http://"))
}

/// Scheme dispatch. The caller is responsible for holding a runtime guard when
/// the result will be wrapped in a `blocking::Operator`.
fn build(url: &Url, root: Root, opts: &RemoteOptions) -> Result<Operator> {
    if cfg!(target_os = "macos") && (RT.inherited() || petunia_core::concurrency::forked()) && checks_certificates(url, opts) {
        return Err(Error::InvalidOperation {
            operation: "open",
            reason: format!(
                "{}:// is out of reach in a process forked from one that has read a slide, as macOS checks certificates \
                 through services that a forked process cannot use; start the process another way, such as `spawn` in Python",
                url.scheme()
            ),
        });
    }
    // Before a service, as building one waits for a client of the storage
    // layer's own that this makes sure is there. See `PerProcess` on waiting.
    let client = http_client();
    let async_op = match url.scheme() {
        "file" => build_fs(url, root)?,
        "http" | "https" => build_http(url, root)?,
        "s3" => build_s3(url, root, opts)?,
        "gs" => build_gcs(url, root, opts)?,
        "azure" => build_azure(url, root, opts)?,
        "webdav" | "webdavs" => build_webdav(url, root, opts)?,
        "ftp" | "ftps" => build_ftp(url, root, opts)?,
        other => {
            return Err(Error::UnsupportedFormat(format!(
                "URL scheme {other:?} not recognised; supported: \
                 file / http / https / s3 / gs / azure / webdav / webdavs / ftp / ftps"
            )));
        }
    };
    Ok(with_layers(async_op, client, opts))
}

/// What every request names its client as.
///
/// Some public hosts refuse a request that names none, with a 403 that reads
/// like a permissions problem rather than a missing header.
const USER_AGENT: &str = concat!("petunia/", env!("CARGO_PKG_VERSION"), " (+https://github.com/ymvk/petunia)");

/// The client every operator sends through, built once in a process so that
/// every open there shares one connection pool. It is the storage layer's default client with
/// [`USER_AGENT`] set, and the default itself if that cannot be built.
fn http_client() -> opendal::raw::HttpClient {
    static CLIENT: PerProcess<opendal::raw::HttpClient> = PerProcess::new();
    CLIENT
        .get_or_init(|| {
            let default = opendal::raw::HttpClient::default();
            match reqwest::Client::builder().user_agent(USER_AGENT).build() {
                Ok(client) => opendal::raw::HttpClient::with(client),
                Err(_) => default,
            }
        })
        .clone()
}

/// Name petunia as the client, and wrap the operator in the resilience layers
/// the caller asked for.
///
/// Both resilience layers are opt-in and off by default, so an unconfigured open behaves exactly
/// as an unconfigured open always has. Retry sits *outside* timeout, which is
/// the order that makes a stalled request recoverable. The timeout turns a hang
/// into an error, and the retry then gets a fresh attempt. The other order
/// would time out the retries collectively.
///
/// The request limit sits between the two, so a request waiting for a slot is
/// not timed, and one backing off before its retry holds no slot.
fn with_layers(op: Operator, client: opendal::raw::HttpClient, opts: &RemoteOptions) -> Operator {
    let mut op = op.layer(opendal::layers::HttpClientLayer::new(client));
    if let Some(t) = opts.timeout {
        op = op.layer(
            opendal::layers::TimeoutLayer::new()
                .with_timeout(t.timeout)
                .with_io_timeout(t.io_timeout),
        );
    }
    if let Some(n) = opts.max_requests {
        op = op.layer(opendal::layers::ConcurrentLimitLayer::new(n.max(1)));
    }
    if let Some(r) = opts.retry {
        let mut layer = opendal::layers::RetryLayer::new()
            .with_max_times(r.max_times)
            .with_min_delay(r.min_delay)
            .with_max_delay(r.max_delay);
        if r.jitter {
            layer = layer.with_jitter();
        }
        op = op.layer(layer);
    }
    op
}

pub(crate) fn io_err(msg: String) -> Error {
    Error::Io(std::io::Error::other(msg))
}

fn opendal_err(e: opendal::Error) -> Error {
    io_err(format!("OpenDAL operator build failed: {e}"))
}

/// The URL's path with percent-escapes resolved.
///
/// Always use this instead of `Url::path()` when the result is going to
/// OpenDAL. `Url::path()` hands back the *encoded* form (`a%20b`), OpenDAL
/// encodes again when it builds a request, and the server is then asked for
/// `a%2520b`, which is not a key any store has. The symptom is a store that
/// reads perfectly in a browser and reports "nothing at the root" here, so the
/// failure looks like an unsupported layout rather than a mangled address.
///
/// Real addresses hit this constantly. IDR publishes collections under names
/// like `Asterella gracilis SWE/IMG_1033-1112 ... (Mannia gracilis) stature`,
/// and any URL for one is necessarily escaped.
///
/// Lossy decoding is the right choice here. A store key is text by the time
/// OpenDAL re-encodes it, and a non-UTF-8 escape sequence in a URL addresses no
/// key at all.
fn decoded_path(url: &Url) -> String {
    percent_encoding::percent_decode_str(url.path())
        .decode_utf8_lossy()
        .into_owned()
}

/// The operator's `root`, from a service-relative path and the rooting mode.
///
/// Always ends in `/` so OpenDAL's per-service `root()` treats it as a
/// directory.
fn root_of(path: &str, root: Root) -> String {
    let dir = match root {
        Root::Dir => path,
        Root::Parent => path.rsplit_once('/').map(|(dir, _)| dir).unwrap_or(""),
    };
    if dir.is_empty() {
        "/".to_string()
    } else if dir.ends_with('/') {
        dir.to_string()
    } else {
        format!("{dir}/")
    }
}

fn build_fs(url: &Url, root: Root) -> Result<Operator> {
    // A file URL names a path on this machine, which is not the URL's path:
    // `file:///C:/slides/a.svs` is `/C:/slides/a.svs` as a URL path and
    // `C:\slides\a.svs` on Windows, where the first is no directory at all.
    // `to_file_path` gives the native form, escapes decoded.
    let path = url.to_file_path().map_err(|()| {
        Error::InvalidFormat(format!("URL {url} names no path on this machine"))
    })?;
    let dir = match root {
        Root::Dir => path.as_path(),
        Root::Parent => path.parent().unwrap_or(&path),
    };
    let builder = opendal::services::Fs::default().root(&dir.to_string_lossy());
    Ok(Operator::new(builder).map_err(opendal_err)?.finish())
}

fn endpoint_of(url: &Url, scheme: &str) -> Result<String> {
    let host = url
        .host_str()
        .ok_or_else(|| Error::InvalidFormat(format!("URL {url} has no host")))?;
    let port = url.port().map(|p| format!(":{p}")).unwrap_or_default();
    Ok(format!("{scheme}://{host}{port}"))
}

fn build_http(url: &Url, root: Root) -> Result<Operator> {
    let endpoint = endpoint_of(url, url.scheme())?;
    let builder = opendal::services::Http::default()
        .endpoint(&endpoint)
        .root(&root_of(&decoded_path(url), root));
    Ok(Operator::new(builder).map_err(opendal_err)?.finish())
}

fn build_s3(url: &Url, root: Root, opts: &RemoteOptions) -> Result<Operator> {
    // `s3://bucket/key/path` - host is the bucket, path is the key prefix.
    //
    // OpenDAL's S3 service requires a region even for S3-compatible endpoints
    // (MinIO, Ceph, EBI-IDR, R2). Default to `us-east-1` so the URL form alone
    // works against public buckets; callers point at non-AWS providers via
    // `AWS_ENDPOINT_URL` + (optionally) `AWS_REGION`.
    let bucket = url
        .host_str()
        .ok_or_else(|| Error::InvalidFormat(format!("S3 URL {url} missing bucket")))?;
    let cfg = &opts.s3;
    let region = cfg
        .region
        .clone()
        .or_else(|| std::env::var("AWS_REGION").ok())
        .unwrap_or_else(|| "us-east-1".to_string());
    let mut builder = opendal::services::S3::default()
        .bucket(bucket)
        .region(&region)
        .root(&root_of(&decoded_path(url), root));
    if let Some(endpoint) = cfg
        .endpoint
        .clone()
        .or_else(|| std::env::var("AWS_ENDPOINT_URL").ok())
    {
        builder = builder.endpoint(&endpoint);
    }
    if let Some(k) = &cfg.access_key_id {
        builder = builder.access_key_id(k);
    }
    if let Some(k) = &cfg.secret_access_key {
        builder = builder.secret_access_key(k);
    }
    if let Some(t) = &cfg.session_token {
        builder = builder.session_token(t);
    }
    let named = cfg.access_key_id.is_some() || std::env::var("AWS_ACCESS_KEY_ID").is_ok();
    let anonymous = cfg.force_anonymous || !(named || cfg.credential_chain);
    if anonymous {
        // No keys -> public bucket. `allow_anonymous` lets OpenDAL skip
        // signing, but the credential chain still probes the EC2 instance
        // metadata service by default; on a non-EC2 host that stalls the first
        // request for seconds before timing out. Disable the IMDS +
        // config-file loaders explicitly so anonymous mode is predictable.
        builder = builder
            .allow_anonymous()
            .disable_ec2_metadata()
            .disable_config_load();
    }
    Ok(Operator::new(builder).map_err(opendal_err)?.finish())
}

fn build_gcs(url: &Url, root: Root, opts: &RemoteOptions) -> Result<Operator> {
    let bucket = url
        .host_str()
        .ok_or_else(|| Error::InvalidFormat(format!("GCS URL {url} missing bucket")))?;
    let mut builder = opendal::services::Gcs::default()
        .bucket(bucket)
        .root(&root_of(&decoded_path(url), root));
    let cfg = &opts.gcs;
    if cfg.force_anonymous {
        // `allow_anonymous` alone still signs with a credential it finds, so
        // every place it would look in is closed.
        builder = builder.allow_anonymous().disable_config_load().disable_vm_metadata();
        return Ok(Operator::new(builder).map_err(opendal_err)?.finish());
    }
    if let Some(c) = &cfg.credential {
        builder = builder.credential(c);
    }
    if let Some(p) = &cfg.credential_path {
        builder = builder.credential_path(p);
    }
    let named = cfg.credential.is_some()
        || cfg.credential_path.is_some()
        || std::env::var("GOOGLE_APPLICATION_CREDENTIALS").is_ok_and(|p| !p.is_empty());
    // A credential the caller named and that does not load stays an error. One
    // that might be in the user's configuration or come from the machine may
    // not be there, and the bucket is then read as a public one.
    if !named {
        builder = builder.allow_anonymous();
        if !on_google_cloud() {
            builder = builder.disable_vm_metadata();
        }
    }
    Ok(Operator::new(builder).map_err(opendal_err)?.finish())
}

/// Whether this machine is one of Google's, which gives it a credential
/// through a metadata service. Asked once in a process.
///
/// Without a credential every request would ask the service for one anew, and
/// away from Google's machines that is a failed lookup a request, or a wait
/// where the network drops it.
fn on_google_cloud() -> bool {
    static ANSWER: PerProcess<bool> = PerProcess::new();
    *ANSWER.get_or_init(|| {
        let host = std::env::var("GCE_METADATA_HOST").unwrap_or_else(|_| "metadata.google.internal".to_string());
        let answer = Arc::new((Mutex::new(None), Condvar::new()));
        let asker = Arc::clone(&answer);
        shared_runtime().spawn(async move {
            let asked = reqwest::Client::new().get(format!("http://{host}/")).header("Metadata-Flavor", "Google").send().await;
            // A proxy or a captive network may answer for a host that is not
            // there. The service signs its answers with this header.
            let flavor = asked.ok().and_then(|a| a.headers().get("Metadata-Flavor").cloned());
            let (found, told) = &*asker;
            *found.lock().unwrap_or_else(PoisonError::into_inner) = Some(flavor == Some(HeaderValue::from_static("Google")));
            told.notify_all();
        });
        let (found, told) = &*answer;
        let found = found.lock().unwrap_or_else(PoisonError::into_inner);
        let (found, _) =
            told.wait_timeout_while(found, METADATA_WAIT, |found| found.is_none()).unwrap_or_else(PoisonError::into_inner);
        found.unwrap_or(false)
    })
}

/// The longest an open waits for Google's metadata service to answer. On a
/// machine that has it, it is a hop away.
const METADATA_WAIT: std::time::Duration = std::time::Duration::from_secs(3);

fn build_azure(url: &Url, root: Root, opts: &RemoteOptions) -> Result<Operator> {
    // `azure://account/container/key/path` - account is the host, the first
    // path segment is the container, and the rest is the key namespace the
    // operator roots inside.
    let account = url
        .host_str()
        .ok_or_else(|| Error::InvalidFormat(format!("Azure URL {url} missing account")))?;
    let decoded = decoded_path(url);
    let path = decoded.trim_start_matches('/');
    let (container, rest) = match path.split_once('/') {
        Some((c, rest)) => (c, rest),
        None => (path, ""),
    };
    if container.is_empty() {
        return Err(Error::InvalidFormat(format!(
            "Azure URL {url} missing container (azure://account/container/...)"
        )));
    }
    // OpenDAL's Azblob builder has no default endpoint and fails to build
    // without one ("endpoint is empty"), so an `azure://` URL alone never
    // worked before this. The public-cloud form is derived from the account
    // name, which is exactly what the URL's host carries.
    let endpoint = opts
        .azure
        .endpoint
        .clone()
        .unwrap_or_else(|| format!("https://{account}.blob.core.windows.net"));
    let mut builder = opendal::services::Azblob::default()
        .account_name(account)
        .endpoint(&endpoint)
        .container(container)
        .root(&root_of(&format!("/{rest}"), root));
    if let Some(k) = &opts.azure.account_key {
        builder = builder.account_key(k);
    }
    if let Some(t) = &opts.azure.sas_token {
        builder = builder.sas_token(t);
    }
    Ok(Operator::new(builder).map_err(opendal_err)?.finish())
}

fn build_webdav(url: &Url, root: Root, opts: &RemoteOptions) -> Result<Operator> {
    let scheme = if url.scheme() == "webdavs" {
        "https"
    } else {
        "http"
    };
    let endpoint = endpoint_of(url, scheme)?;
    let mut builder = opendal::services::Webdav::default()
        .endpoint(&endpoint)
        .root(&root_of(&decoded_path(url), root));
    if let Some(auth) = &opts.basic_auth {
        builder = builder.username(&auth.username).password(&auth.password);
    }
    Ok(Operator::new(builder).map_err(opendal_err)?.finish())
}

/// The FTP endpoint for `url`, under the URL's own scheme: the service takes
/// `ftps` as the word to wrap the connection in TLS, so an `ftps://` URL
/// handed on as `ftp://` would send its password and data in the clear.
fn ftp_endpoint(url: &Url) -> Result<String> {
    endpoint_of(url, url.scheme())
}

/// FTP / FTPS.
///
/// Listed for completeness rather than because a slide store uses it. The cost
/// is one OpenDAL feature and this arm.
fn build_ftp(url: &Url, root: Root, opts: &RemoteOptions) -> Result<Operator> {
    let endpoint = ftp_endpoint(url)?;
    let mut builder = opendal::services::Ftp::default()
        .endpoint(&endpoint)
        .root(&root_of(&decoded_path(url), root));
    // The URL's own userinfo wins over the options, matching how every FTP
    // client behaves: `ftp://user:pw@host/...` is the explicit form.
    let (user, pass) = match (url.username(), url.password()) {
        ("", _) => match &opts.basic_auth {
            Some(a) => (a.username.clone(), a.password.clone()),
            None => (String::new(), String::new()),
        },
        (u, p) => (u.to_string(), p.unwrap_or("").to_string()),
    };
    if !user.is_empty() {
        builder = builder.user(&user).password(&pass);
    }
    Ok(Operator::new(builder).map_err(opendal_err)?.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_encrypted_endpoint_checks_certificates() {
        let mut opts = RemoteOptions::default();
        let checks = |url: &str, opts: &RemoteOptions| checks_certificates(&Url::parse(url).unwrap(), opts);
        for url in ["https://h/a.svs", "gs://b/a.svs", "azure://a/c/a.svs", "webdavs://h/a.svs", "ftps://h/a.svs"] {
            assert!(checks(url, &opts), "{url}");
        }
        for url in ["file:///a.svs", "http://h/a.svs", "webdav://h/a.svs", "ftp://h/a.svs"] {
            assert!(!checks(url, &opts), "{url}");
        }
        opts.s3.endpoint = Some("https://minio.example".into());
        assert!(checks("s3://b/a.svs", &opts));
        opts.s3.endpoint = Some("http://127.0.0.1:9000".into());
        opts.azure.endpoint = Some("http://127.0.0.1:10000".into());
        assert!(!checks("s3://b/a.svs", &opts) && !checks("azure://a/c/a.svs", &opts));
    }

    #[test]
    fn parent_rooting_strips_the_object_name() {
        assert_eq!(root_of("/slides/a.svs", Root::Parent), "/slides/");
        assert_eq!(root_of("/a.svs", Root::Parent), "/");
        assert_eq!(root_of("/a/b/c.svs", Root::Parent), "/a/b/");
    }

    #[test]
    fn directory_rooting_keeps_the_whole_path() {
        assert_eq!(root_of("/slides/x.zarr", Root::Dir), "/slides/x.zarr/");
        assert_eq!(root_of("/slides/x.zarr/", Root::Dir), "/slides/x.zarr/");
        assert_eq!(root_of("", Root::Dir), "/");
    }

    /// A file URL for a path in the temporary directory, built as callers
    /// should: a pasted Windows path is no file URL.
    fn temp_file_url(name: &str) -> String {
        Url::from_file_path(std::env::temp_dir().join(name))
            .expect("the temporary directory is absolute")
            .to_string()
    }

    /// The `fs` service creates its root at build time, so this points at a
    /// directory that exists rather than inventing one.
    #[test]
    fn object_operator_splits_url_into_root_and_key() {
        let access = object_operator(&temp_file_url("a.svs")).expect("build");
        assert_eq!(access.key, "a.svs");
    }

    /// The root is the native directory, drive letter and all on Windows,
    /// not the URL's path (`/C:/...`), and a file URL naming another machine
    /// is refused rather than read from this one.
    #[test]
    fn a_file_url_roots_at_the_native_directory() {
        let url = parse(&temp_file_url("a.svs")).unwrap();
        let path = url.to_file_path().unwrap();
        assert_eq!(path.parent().unwrap(), std::env::temp_dir());
        assert!(build_fs(&url, Root::Parent).is_ok());
        let remote = parse("file://elsewhere.example/share/a.svs").unwrap();
        if cfg!(windows) {
            // A UNC share: a native path, though not one this test can reach.
            assert!(remote.to_file_path().is_ok());
        } else {
            assert!(matches!(build_fs(&remote, Root::Parent), Err(Error::InvalidFormat(_))));
        }
    }

    /// A path with escapes must reach OpenDAL *decoded*, or OpenDAL encodes it
    /// again and the store is asked for `%2520`.
    ///
    /// Real archives publish names with spaces and parentheses, so this is the
    /// common case rather than a corner one. Its symptom is "nothing at the
    /// root", which reads like an unsupported store rather than a mangled
    /// address.
    #[test]
    fn a_percent_encoded_path_is_decoded_before_it_becomes_a_root() {
        let url = parse("https://host/idr/Asterella%20gracilis%20SWE/a%20(b).ome.zarr").unwrap();
        assert_eq!(
            root_of(&decoded_path(&url), Root::Dir),
            "/idr/Asterella gracilis SWE/a (b).ome.zarr/"
        );
        assert_eq!(
            root_of(&decoded_path(&url), Root::Parent),
            "/idr/Asterella gracilis SWE/"
        );
    }

    /// Same rule on the single-object path every vendor reader uses, so an
    /// `.svs` with a space in its name is addressable too.
    #[test]
    fn an_object_key_is_decoded_too() {
        let url = temp_file_url("a slide (1).svs");
        assert!(url.ends_with("/a%20slide%20(1).svs"), "{url}");
        let access = object_operator(&url).expect("build");
        assert_eq!(access.key, "a slide (1).svs");
    }

    #[test]
    fn object_operator_rejects_a_url_naming_no_object() {
        let err = object_operator("https://example.org/slides/").expect_err("no object");
        assert!(matches!(err, Error::InvalidFormat(_)), "got {err:?}");
    }

    #[test]
    fn unknown_schemes_are_rejected_by_both_entry_points() {
        assert!(matches!(
            object_operator("sftp://example.org/a.svs"),
            Err(Error::UnsupportedFormat(_))
        ));
        assert!(matches!(
            directory_operator("sftp://example.org/x.zarr"),
            Err(Error::UnsupportedFormat(_))
        ));
    }

    /// Every scheme the error message advertises must build, or the message
    /// names a scheme the crate cannot open.
    ///
    /// `file` is covered elsewhere, and the rest need no network to construct
    /// an operator. `gs` asks for a metadata service, and builds without one.
    #[test]
    fn an_ftps_url_keeps_its_scheme() {
        let endpoint = |u: &str| ftp_endpoint(&Url::parse(u).unwrap()).unwrap();
        assert_eq!(endpoint("ftps://user:pw@example.org/slides/a.svs"), "ftps://example.org");
        assert_eq!(endpoint("ftps://example.org:990/a.svs"), "ftps://example.org:990");
        assert_eq!(endpoint("ftp://example.org/a.svs"), "ftp://example.org");
    }

    /// Every scheme the crate advertises builds
    /// an operator.
    #[test]
    fn every_advertised_scheme_builds_an_operator() {
        for url in [
            "https://example.org/slides/a.svs",
            "http://example.org/slides/a.svs",
            "s3://bucket/slides/a.svs",
            "gs://bucket/slides/a.svs",
            "azure://account/container/slides/a.svs",
            "webdav://example.org/slides/a.svs",
            "webdavs://example.org/slides/a.svs",
            "ftp://example.org/slides/a.svs",
            "ftps://example.org/slides/a.svs",
        ] {
            assert!(object_operator(url).is_ok(), "{url} failed to build");
        }
    }
}
