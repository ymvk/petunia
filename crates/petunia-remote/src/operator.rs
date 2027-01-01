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
//! access when `AWS_ACCESS_KEY_ID` is unset or empty, unless
//! [`S3Options::credential_chain`](crate::options::S3Options::credential_chain)
//! asks for the other places a credential may be. GCS falls back to it when it
//! finds no credential, and Azure always needs one.
//!
//! The query of an `http`, `https`, `webdav` or `webdavs` URL goes out with
//! every request, so a link that carries its own signature or token reads as
//! any other. The other schemes have no use for a query, and a URL of theirs
//! with one is an error.
//!
//! Errors show a URL without the password of its user and without the values
//! of its query. See [`shown`].

use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use opendal::raw::{HttpBody, HttpClient, HttpFetch};
use opendal::{Buffer, Operator, blocking};
use petunia_core::{Error, Result};
use reqwest::header::{self, HeaderValue};
use reqwest::{Method, StatusCode};
use tokio::runtime::Runtime;
use url::Url;

use crate::options::{RemoteOptions, S3Options};
use crate::process::{PerProcess, waiting};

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
#[non_exhaustive]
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
/// [`Error::InvalidFormat`] for an unparseable URL, one whose path has no
/// final segment or one with a query its scheme has no use for,
/// [`Error::UnsupportedFormat`] for an unknown scheme,
/// [`Error::InvalidOperation`] for an S3 access key without its secret key, or
/// on macOS for an encrypted scheme in a forked process, and [`Error::Io`] for
/// a `file` URL in a folder that is not there, which is not made.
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
    let path = decoded_path(&parsed);
    let Some(key) = object_name(&path, cfg!(windows) && parsed.scheme() == "file") else {
        return Err(Error::InvalidFormat(format!(
            "URL {:?} does not name an object (no final path segment)",
            shown(url)
        )));
    };
    // Before the runtime, which a process that may not open the URL would
    // start for nothing.
    reachable(&parsed, opts)?;
    let rt = shared_runtime();
    let _enter = rt.enter();
    let asynchronous = build(&parsed, Root::Parent, opts)?;
    let blocking = blocking::Operator::new(asynchronous.clone())
        .map_err(|e| io_err(format!("OpenDAL blocking::Operator::new failed: {e}")))?;
    Ok(ObjectAccess {
        blocking,
        asynchronous,
        key: key.to_string(),
    })
}

/// The object's own name, which is the last part of its URL's decoded `path`.
///
/// `backslash_separates` is set for a file on Windows, where the folder that
/// is opened ends at a `\` too, and one written `%5C` in the URL is still in
/// `path`.
fn object_name(path: &str, backslash_separates: bool) -> Option<&str> {
    let before = path.rfind(|c| c == '/' || (backslash_separates && c == '\\'))?;
    Some(&path[before + 1..]).filter(|name| !name.is_empty())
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
/// [`Error::InvalidFormat`] for an unparseable URL or one with a query its
/// scheme has no use for, [`Error::UnsupportedFormat`] for an unknown scheme,
/// [`Error::InvalidOperation`] as [`object_operator`] has it, and
/// [`Error::Io`] for a `file` URL whose folder is not there, which is not made.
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
    Url::parse(url).map_err(|e| Error::InvalidFormat(format!("invalid URL {:?}: {e}", shown(url))))
}

/// What stands in an error for a part of a URL that is not shown.
const HIDDEN: &str = "<redacted>";

/// `url` as an error or a log may show it. The host and the path stay. The
/// password of its user and the values of its query do not, as either may be
/// all it takes to read the object.
///
/// ```
/// use petunia_remote::operator::shown;
///
/// assert_eq!(shown("ftp://ada:secret@example.org/slides/a.svs"), "ftp://ada:<redacted>@example.org/slides/a.svs");
/// assert_eq!(shown("https://example.org/a.svs?expires=9&sig=k"), "https://example.org/a.svs?expires=<redacted>&sig=<redacted>");
/// assert_eq!(shown("s3://bucket/slides/a.svs"), "s3://bucket/slides/a.svs");
/// ```
pub fn shown(url: &str) -> String {
    let mut out = String::with_capacity(url.len() + 2 * HIDDEN.len());
    let mut rest = url;
    if let Some((scheme, after)) = url.split_once("://") {
        // The user and password end at the last `@` before the host ends.
        // In a URL that does not parse, the password may be the reason, with
        // a `?` or a `#` of its own, so only a `/` is taken to end the host.
        let ends: &[char] = if Url::parse(url).is_ok() { &['/', '\\', '?', '#'] } else { &['/', '\\'] };
        let host = &after[..after.find(ends).unwrap_or(after.len())];
        out.push_str(scheme);
        out.push_str("://");
        rest = after;
        if let Some((user, _)) = host.rsplit_once('@') {
            match user.split_once(':') {
                Some((name, _)) => {
                    out.push_str(name);
                    out.push(':');
                    out.push_str(HIDDEN);
                }
                None => out.push_str(user),
            }
            rest = &after[user.len()..];
        }
    }
    let (rest, fragment) = match rest.split_once('#') {
        Some((rest, fragment)) => (rest, Some(fragment)),
        None => (rest, None),
    };
    match rest.split_once('?') {
        Some((plain, query)) => {
            out.push_str(plain);
            out.push('?');
            out.push_str(&hidden_query(query));
        }
        None => out.push_str(rest),
    }
    if let Some(fragment) = fragment {
        out.push('#');
        out.push_str(fragment);
    }
    out
}

/// `query` with the names of its pairs and none of their values.
fn hidden_query(query: &str) -> String {
    let pairs = query.split('&').map(|pair| match pair.split_once('=') {
        Some((name, _)) => format!("{name}={HIDDEN}"),
        None => pair.to_string(),
    });
    pairs.collect::<Vec<_>>().join("&")
}

fn blocking_operator(url: &Url, root: Root, opts: &RemoteOptions) -> Result<blocking::Operator> {
    reachable(url, opts)?;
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
    match url.scheme() {
        "file" | "http" | "webdav" | "ftp" => false,
        // The storage layer takes an S3 endpoint as it is only when it begins
        // with these letters in lower case, and puts `https://` before any
        // other.
        "s3" => {
            let endpoint = opts.s3.endpoint.clone().or_else(|| std::env::var("AWS_ENDPOINT_URL").ok());
            !endpoint.is_some_and(|at| at.starts_with("http://"))
        }
        // An Azure endpoint is a URL, whose scheme is the same in either case.
        "azure" => !opts.azure.endpoint.as_deref().is_some_and(|at| {
            at.split_once("://").is_some_and(|(scheme, _)| scheme.eq_ignore_ascii_case("http"))
        }),
        _ => true,
    }
}

/// Whether this process cannot check a server's certificate. On macOS that is
/// a process forked from one that has read a slide on several threads or from
/// a URL, as the system checks certificates through services that a forked
/// process cannot use.
fn without_certificates() -> bool {
    cfg!(target_os = "macos") && (RT.inherited() || petunia_core::concurrency::forked())
}

/// Why an encrypted address is refused where [`without_certificates`] holds.
const OUT_OF_REACH: &str = "out of reach in a process forked from one that has read a slide, as macOS checks certificates \
                            through services that a forked process cannot use; start the process another way, such as `spawn` in Python";

/// Refuse a URL this process cannot open, before anything is made for it.
fn reachable(url: &Url, opts: &RemoteOptions) -> Result<()> {
    if without_certificates() && checks_certificates(url, opts) {
        return Err(Error::InvalidOperation { operation: "open", reason: format!("{}:// is {OUT_OF_REACH}", url.scheme()) });
    }
    Ok(())
}

/// Whether a process follows a server that sends it on to an address of
/// `scheme`. One that cannot check certificates follows to an address that
/// is not encrypted and to no other, or a server could send it where the
/// address it was given could not.
fn follows(scheme: &str, without_certificates: bool) -> bool {
    !without_certificates || scheme == "http"
}

/// What a request does when the server sends it on to another address,
/// which is what the HTTP client does by default wherever [`follows`] allows
/// it.
fn redirected(attempt: reqwest::redirect::Attempt<'_>) -> reqwest::redirect::Action {
    let scheme = attempt.url().scheme();
    if !follows(scheme, without_certificates()) {
        let reason = format!("the server sends on to {scheme}://, which is {OUT_OF_REACH}");
        return attempt.error(std::io::Error::other(reason));
    }
    reqwest::redirect::Policy::default().redirect(attempt)
}

/// Scheme dispatch. The caller is responsible for holding a runtime guard when
/// the result will be wrapped in a `blocking::Operator`, and for asking
/// [`reachable`] first.
fn build(url: &Url, root: Root, opts: &RemoteOptions) -> Result<Operator> {
    // Before a service, as building one waits for a client of the storage
    // layer's own that this makes sure is there. See `PerProcess` on waiting.
    let client = clients()?.1.clone();
    let client = match url.query().filter(|query| !query.is_empty()) {
        None => client,
        Some(query) => match url.scheme() {
            "http" | "https" | "webdav" | "webdavs" => HttpClient::with(WithQuery { client, query: query.to_string() }),
            scheme => {
                return Err(Error::InvalidFormat(format!(
                    "URL {} has a query, for which {scheme}:// has no use; a key or a token goes in the options of the open",
                    shown(url.as_str())
                )));
            }
        },
    };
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

/// The client every request of this process goes through, and the storage
/// layer's handle to it. It is built once in a process, so that every open
/// there shares one connection pool, and sends [`USER_AGENT`] and follows
/// redirects as [`redirected`] says.
///
/// # Errors
///
/// [`Error::Io`] when the client cannot be built. The storage layer's own
/// default is no substitute, as a forked process has its parent's, whose
/// connections belong to a runtime that does not run there.
fn clients() -> Result<&'static (reqwest::Client, HttpClient)> {
    static CLIENT: PerProcess<(reqwest::Client, HttpClient)> = PerProcess::new();
    CLIENT.get_or_try_init(|| {
        // Every service asks for the storage layer's default client as it is
        // built, though none sends through it. Asking here, where one thread
        // at a time is, keeps threads from waiting for it in the standard
        // library. See `PerProcess` on waiting.
        drop(HttpClient::default());
        let client = reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .redirect(reqwest::redirect::Policy::custom(redirected))
            .build()
            .map_err(|e| io_err(format!("cannot build an HTTP client: {e}")))?;
        Ok((client.clone(), HttpClient::with(client)))
    })
}

/// A client that sends every request with the query of the URL that was
/// opened, as a link that is signed, or carries a token, needs.
struct WithQuery {
    client: HttpClient,
    /// As the URL has it, escapes and all, and never empty.
    query: String,
}

impl WithQuery {
    /// `plain`, the address the storage layer asks for, with the query.
    fn asked(&self, plain: &http::Uri) -> opendal::Result<http::Uri> {
        let joint = if plain.query().is_some() { '&' } else { '?' };
        format!("{plain}{joint}{}", self.query)
            .parse()
            .map_err(|e| opendal::Error::new(opendal::ErrorKind::Unexpected, format!("the query of the URL is not one a request can carry: {e}")))
    }

    /// `error` without the address it names, which has the query in it.
    fn hide(&self, error: opendal::Error) -> opendal::Error {
        let reason = match root_cause(&error) {
            Some(cause) => format!("{}: {cause}", error.message()),
            None => error.message().to_string(),
        };
        opendal::Error::new(error.kind(), reason.replace(&self.query, HIDDEN)).with_temporary(error.is_temporary())
    }

    /// The answer to a request for the size of the object, from a request
    /// for its first byte. A signed link is signed for one method, which for
    /// a link that reads is the one that fetches bytes, and a server refuses
    /// the request for the size that the storage layer opens with.
    ///
    /// `None` when that answer does not give the size either.
    async fn size_by_reading(&self, asked: &http::request::Parts) -> Option<http::response::Parts> {
        let mut first = asked.clone();
        first.method = Method::GET;
        first.headers.insert(header::RANGE, HeaderValue::from_static("bytes=0-0"));
        let answer = self.client.fetch(http::Request::from_parts(first, Buffer::new())).await.ok()?;
        // The byte itself is not read, and the connection goes with it.
        let (mut parts, _) = answer.into_parts();
        let size = match parts.status {
            // `bytes 0-0/SIZE`
            StatusCode::PARTIAL_CONTENT => {
                let range = parts.headers.get(header::CONTENT_RANGE)?.to_str().ok()?;
                range.rsplit_once('/')?.1.trim().parse::<u64>().ok()?
            }
            // A server that sends the whole object whatever is asked for.
            StatusCode::OK => parts.headers.get(header::CONTENT_LENGTH)?.to_str().ok()?.trim().parse::<u64>().ok()?,
            _ => return None,
        };
        parts.status = StatusCode::OK;
        parts.headers.remove(header::CONTENT_RANGE);
        parts.headers.insert(header::CONTENT_LENGTH, HeaderValue::from(size));
        Some(parts)
    }
}

impl HttpFetch for WithQuery {
    async fn fetch(&self, request: http::Request<Buffer>) -> opendal::Result<http::Response<HttpBody>> {
        let (mut parts, body) = request.into_parts();
        let plain = parts.uri.clone();
        parts.uri = self.asked(&plain)?;
        let sizes = parts.method == Method::HEAD;
        let asked = sizes.then(|| parts.clone());
        let mut answer = self.client.fetch(http::Request::from_parts(parts, body)).await.map_err(|e| self.hide(e))?;
        if let Some(asked) = asked
            && matches!(answer.status(), StatusCode::FORBIDDEN | StatusCode::METHOD_NOT_ALLOWED)
            && let Some(sized) = self.size_by_reading(&asked).await
        {
            // The first answer had no body, as the answer to this one has
            // none.
            answer = http::Response::from_parts(sized, answer.into_body());
        }
        // The storage layer names this address in its errors.
        answer.extensions_mut().insert(plain);
        Ok(answer)
    }
}

/// What `error` came from in the end, when it came from another error.
pub(crate) fn root_cause(error: &(dyn std::error::Error + 'static)) -> Option<String> {
    let mut cause = error.source()?;
    while let Some(deeper) = cause.source() {
        cause = deeper;
    }
    Some(cause.to_string())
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
fn with_layers(op: Operator, client: HttpClient, opts: &RemoteOptions) -> Operator {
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
        Error::InvalidFormat(format!("URL {} names no path on this machine", shown(url.as_str())))
    })?;
    let dir = match root {
        Root::Dir => path.as_path(),
        Root::Parent => path.parent().unwrap_or(&path),
    };
    // The storage layer takes the root as text and makes the folder when it is
    // not there, so a name that is no text would become another folder, and an
    // open of a missing file would leave the folders of its path behind.
    let Some(name) = dir.to_str() else {
        return Err(Error::InvalidFormat(format!("URL {} names a folder whose name is not UTF-8", shown(url.as_str()))));
    };
    if let Err(e) = std::fs::metadata(dir) {
        return Err(Error::Io(std::io::Error::new(e.kind(), format!("{}: {e}", path.display()))));
    }
    let builder = opendal::services::Fs::default().root(name);
    Ok(Operator::new(builder).map_err(opendal_err)?.finish())
}

fn endpoint_of(url: &Url, scheme: &str) -> Result<String> {
    let host = url
        .host_str()
        .ok_or_else(|| Error::InvalidFormat(format!("URL {} has no host", shown(url.as_str()))))?;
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
        .ok_or_else(|| Error::InvalidFormat(format!("S3 URL {} missing bucket", shown(url.as_str()))))?;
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
    builder = match s3_credential(cfg, |name| std::env::var(name).ok())? {
        // No keys -> public bucket. `allow_anonymous` lets OpenDAL skip
        // signing, but the credential chain still probes the EC2 instance
        // metadata service by default; on a non-EC2 host that stalls the first
        // request for seconds before timing out. Disable the IMDS +
        // config-file loaders explicitly so anonymous mode is predictable.
        S3Credential::Anonymous => builder.allow_anonymous().disable_ec2_metadata().disable_config_load(),
        // Keys handed over are the first place the storage layer looks in,
        // and it looks no further once it has them. Left to find them in the
        // environment itself, it would go on to the files in `~/.aws` and to
        // the instance when one of the two is not there.
        S3Credential::Keys { id, secret, token } => {
            let keyed = builder.access_key_id(&id).secret_access_key(&secret).disable_ec2_metadata();
            match token {
                Some(token) => keyed.session_token(&token),
                None => keyed,
            }
        }
        S3Credential::Chain => {
            if let Some(k) = &cfg.access_key_id {
                builder = builder.access_key_id(k);
            }
            if let Some(k) = &cfg.secret_access_key {
                builder = builder.secret_access_key(k);
            }
            if let Some(t) = &cfg.session_token {
                builder = builder.session_token(t);
            }
            builder
        }
    };
    Ok(Operator::new(builder).map_err(opendal_err)?.finish())
}

/// What an S3 open signs its requests with.
#[derive(Debug, PartialEq, Eq)]
enum S3Credential {
    /// Nothing, as a public bucket is read.
    Anonymous,
    /// These keys, and nothing found elsewhere.
    Keys { id: String, secret: String, token: Option<String> },
    /// The keys of the options, and after them whatever is found in the
    /// places [`S3Options::credential_chain`] names.
    Chain,
}

/// Where the options and the environment, read through `env`, have an S3 open
/// take its credential from.
///
/// The keys of the options come first, then `AWS_ACCESS_KEY_ID`,
/// `AWS_SECRET_ACCESS_KEY` and `AWS_SESSION_TOKEN`. One that is empty counts
/// as not set, as a variable often is that a script fills from nothing.
/// Without an access key the open is anonymous.
///
/// # Errors
///
/// [`Error::InvalidOperation`] for an access key without its secret key.
/// Reading on without a signature would be refused by a private bucket for a
/// reason the answer does not give.
fn s3_credential(cfg: &S3Options, env: impl Fn(&str) -> Option<String>) -> Result<S3Credential> {
    if cfg.force_anonymous {
        return Ok(S3Credential::Anonymous);
    }
    if cfg.credential_chain {
        return Ok(S3Credential::Chain);
    }
    let given = |value: &Option<String>| value.clone().filter(|v| !v.is_empty());
    let named = |name: &str| env(name).filter(|v| !v.is_empty());
    let (id, secret, token, place) = match given(&cfg.access_key_id) {
        Some(id) => (id, given(&cfg.secret_access_key), given(&cfg.session_token), "the options have an S3 access key and no secret key"),
        None => match named("AWS_ACCESS_KEY_ID") {
            Some(id) => {
                (id, named("AWS_SECRET_ACCESS_KEY"), named("AWS_SESSION_TOKEN"), "AWS_ACCESS_KEY_ID is set and AWS_SECRET_ACCESS_KEY is not")
            }
            None => return Ok(S3Credential::Anonymous),
        },
    };
    match secret {
        Some(secret) => Ok(S3Credential::Keys { id, secret, token }),
        None => Err(Error::InvalidOperation {
            operation: "open",
            reason: format!(
                "{place}; give both, or neither to read a public bucket, or set `credential_chain` to look for a credential in the other places"
            ),
        }),
    }
}

fn build_gcs(url: &Url, root: Root, opts: &RemoteOptions) -> Result<Operator> {
    let bucket = url
        .host_str()
        .ok_or_else(|| Error::InvalidFormat(format!("GCS URL {} missing bucket", shown(url.as_str()))))?;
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
    *ON_GOOGLE_CLOUD.get_or_init(|| {
        // The storage layer asks for a credential at the host this variable
        // names, taken as it is, so the question goes to the same address.
        let host = std::env::var("GCE_METADATA_HOST").unwrap_or_else(|_| "metadata.google.internal".to_string());
        metadata_answers(&host, METADATA_WAIT)
    })
}

/// The answer [`on_google_cloud`] keeps for the process.
static ON_GOOGLE_CLOUD: PerProcess<bool> = PerProcess::new();

/// Whether Google's metadata service answers at `host` within `wait`.
///
/// The question goes through the client the storage layer asks for the
/// credential with, and so by the same route, which is through a proxy where
/// the environment names one that takes this host. An answer that came
/// another way would say nothing of whether the credential can be had.
fn metadata_answers(host: &str, wait: Duration) -> bool {
    // The variable is to name a host, with a port if need be. One that is
    // empty or has more in it, such as a scheme, makes an address of another
    // host or of none, where no credential would be had either.
    if host.is_empty() || host.contains(['/', '@', '?', '#']) {
        return false;
    }
    let Ok((client, _)) = clients() else { return false };
    // The request ends with the wait, or it would hold its connection for as
    // long as the system lets one go unanswered, and that is minutes.
    let request = client.get(format!("http://{host}/")).header("Metadata-Flavor", "Google").timeout(wait);
    let answer = Arc::new((Mutex::new(None), Condvar::new()));
    let asker = Arc::clone(&answer);
    shared_runtime().spawn(async move {
        let asked = request.send().await;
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
        waiting(|| told.wait_timeout_while(found, wait, |found| found.is_none())).unwrap_or_else(PoisonError::into_inner);
    found.unwrap_or(false)
}

/// The longest an open waits for Google's metadata service to answer. On a
/// machine that has it, it is a hop away.
const METADATA_WAIT: Duration = Duration::from_secs(3);

fn build_azure(url: &Url, root: Root, opts: &RemoteOptions) -> Result<Operator> {
    // `azure://account/container/key/path` - account is the host, the first
    // path segment is the container, and the rest is the key namespace the
    // operator roots inside.
    let account = url
        .host_str()
        .ok_or_else(|| Error::InvalidFormat(format!("Azure URL {} missing account", shown(url.as_str()))))?;
    let decoded = decoded_path(url);
    let path = decoded.trim_start_matches('/');
    let (container, rest) = match path.split_once('/') {
        Some((c, rest)) => (c, rest),
        None => (path, ""),
    };
    if container.is_empty() {
        return Err(Error::InvalidFormat(format!(
            "Azure URL {} missing container (azure://account/container/...)",
            shown(url.as_str())
        )));
    }
    // The first segment is the container, so a URL that ends with it names
    // no object in it.
    if root == Root::Parent && rest.is_empty() {
        return Err(Error::InvalidFormat(format!(
            "Azure URL {} names a container and no object in it (azure://account/container/object)",
            shown(url.as_str())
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
    use crate::testing::{Answer, Server, alone, wait_for};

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
        // The scheme of a URL is the same in either case. An S3 endpoint is
        // taken as it is only in lower case, and is encrypted otherwise.
        opts.s3.endpoint = Some("HTTP://127.0.0.1:9000".into());
        opts.azure.endpoint = Some("HTTP://127.0.0.1:10000".into());
        assert!(checks("s3://b/a.svs", &opts) && !checks("azure://a/c/a.svs", &opts));
        opts.azure.endpoint = Some("HTTPS://account.example".into());
        assert!(checks("azure://a/c/a.svs", &opts));
    }

    /// A process that cannot check certificates is sent on to an address
    /// that is not encrypted, and to no other.
    #[test]
    fn a_redirect_is_followed_where_the_process_may_go() {
        assert!(follows("http", false) && follows("https", false));
        assert!(follows("http", true));
        assert!(!follows("https", true) && !follows("ftp", true));
    }

    /// The name of a test of this module, for [`alone`].
    fn test(name: &str) -> String {
        format!("operator::tests::{name}")
    }

    /// Become what a forked child of this process would be, a process whose
    /// parent started the runtime. For a test that runs [`alone`].
    fn become_forked() {
        shared_runtime();
        RT.fork();
        assert!(RT.inherited() && RT.get().is_none());
    }

    /// An open that is refused for what the process is makes nothing first.
    #[test]
    #[cfg(target_os = "macos")]
    fn an_open_refused_in_a_forked_process_starts_no_runtime() {
        const CHILD: &str = "PETUNIA_REMOTE_TEST_REFUSED";
        if std::env::var_os(CHILD).is_none() {
            assert!(alone(&test("an_open_refused_in_a_forked_process_starts_no_runtime"), &[(CHILD, "1".into())]));
            return;
        }
        become_forked();
        for url in ["https://example.org/slides/a.svs", "s3://bucket/slides/a.svs", "gs://bucket/slides/a.svs"] {
            assert!(matches!(object_operator(url), Err(Error::InvalidOperation { .. })), "{url}");
            assert!(matches!(directory_operator(url), Err(Error::InvalidOperation { .. })), "{url}");
        }
        assert!(RT.get().is_none(), "a refused open started a runtime");
        assert!(object_operator("http://example.org/slides/a.svs").is_ok());
        assert!(RT.get().is_some(), "an open that goes ahead has one");
    }

    /// A server may answer an address that is not encrypted with one that
    /// is. A forked process on macOS does not go there, where it would be
    /// asked to check a certificate. Any other process does.
    #[test]
    fn a_forked_process_is_not_sent_on_to_an_encrypted_address() {
        const CHILD: &str = "PETUNIA_REMOTE_TEST_SENT_ON";
        if let Ok(url) = std::env::var(CHILD) {
            become_forked();
            let refused = crate::HttpRangeSource::open(&url).expect_err("nothing is served there").to_string();
            assert_eq!(refused.contains("forked"), cfg!(target_os = "macos"), "{refused}");
            return;
        }
        // Stands for the encrypted address, and counts who comes.
        let Some(encrypted) = Server::start(|_| Answer::status(404)) else { return };
        let to = format!("https://127.0.0.1:{}/slide.bin", encrypted.port);
        let Some(plain) = Server::start(move |_| Answer::status(302).with("location", to.clone())) else { return };
        let url = plain.url("/slide.bin");

        assert!(crate::HttpRangeSource::open(&url).is_err(), "nothing is served there");
        let came = encrypted.connections();
        assert!(came > 0, "a process that was not forked follows the server");

        assert!(alone(&test("a_forked_process_is_not_sent_on_to_an_encrypted_address"), &[(CHILD, url)]));
        assert_eq!(encrypted.connections() == came, cfg!(target_os = "macos"), "a forked process goes on only where it can");
    }

    /// An S3 open signs with both keys or with nothing, and looks nowhere
    /// else for a credential unless it is asked to.
    #[test]
    fn s3_keys_come_whole_or_not_at_all() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |name: &str| pairs.iter().find(|(n, _)| *n == name).map(|(_, v)| v.to_string())
        };
        let keys = |id: &str, secret: &str, token: Option<&str>| S3Credential::Keys {
            id: id.into(),
            secret: secret.into(),
            token: token.map(str::to_string),
        };
        let cfg = S3Options::default();
        let credential = |cfg: &S3Options, pairs| s3_credential(cfg, env(pairs));

        assert_eq!(credential(&cfg, &[]).unwrap(), S3Credential::Anonymous);
        // A variable set to nothing is one that is not set.
        assert_eq!(credential(&cfg, &[("AWS_ACCESS_KEY_ID", "")]).unwrap(), S3Credential::Anonymous);
        assert_eq!(
            credential(&cfg, &[("AWS_ACCESS_KEY_ID", ""), ("AWS_SECRET_ACCESS_KEY", "s")]).unwrap(),
            S3Credential::Anonymous
        );
        assert_eq!(credential(&cfg, &[("AWS_SECRET_ACCESS_KEY", "s")]).unwrap(), S3Credential::Anonymous);
        assert_eq!(
            credential(&cfg, &[("AWS_ACCESS_KEY_ID", "k"), ("AWS_SECRET_ACCESS_KEY", "s")]).unwrap(),
            keys("k", "s", None)
        );
        assert_eq!(
            credential(&cfg, &[("AWS_ACCESS_KEY_ID", "k"), ("AWS_SECRET_ACCESS_KEY", "s"), ("AWS_SESSION_TOKEN", "t")]).unwrap(),
            keys("k", "s", Some("t"))
        );
        assert_eq!(
            credential(&cfg, &[("AWS_ACCESS_KEY_ID", "k"), ("AWS_SECRET_ACCESS_KEY", "s"), ("AWS_SESSION_TOKEN", "")]).unwrap(),
            keys("k", "s", None)
        );
        // Half a pair is a mistake, and is not read around.
        for half in [&[("AWS_ACCESS_KEY_ID", "k")][..], &[("AWS_ACCESS_KEY_ID", "k"), ("AWS_SECRET_ACCESS_KEY", "")]] {
            let refused = credential(&cfg, half).expect_err("half a pair");
            assert!(matches!(refused, Error::InvalidOperation { .. }) && refused.to_string().contains("AWS_SECRET_ACCESS_KEY"), "{refused}");
        }

        // The options come before the environment, whole.
        let both = S3Options { access_key_id: Some("ok".into()), secret_access_key: Some("os".into()), ..Default::default() };
        assert_eq!(
            credential(&both, &[("AWS_ACCESS_KEY_ID", "k"), ("AWS_SECRET_ACCESS_KEY", "s"), ("AWS_SESSION_TOKEN", "t")]).unwrap(),
            keys("ok", "os", None)
        );
        let half = S3Options { access_key_id: Some("ok".into()), ..Default::default() };
        assert!(credential(&half, &[("AWS_ACCESS_KEY_ID", "k"), ("AWS_SECRET_ACCESS_KEY", "s")]).is_err());
        let empty = S3Options { access_key_id: Some(String::new()), secret_access_key: Some(String::new()), ..Default::default() };
        assert_eq!(credential(&empty, &[]).unwrap(), S3Credential::Anonymous);
        assert_eq!(
            credential(&empty, &[("AWS_ACCESS_KEY_ID", "k"), ("AWS_SECRET_ACCESS_KEY", "s")]).unwrap(),
            keys("k", "s", None)
        );

        // The two switches decide before any key is looked at.
        let anonymous = S3Options { force_anonymous: true, credential_chain: true, ..both.clone() };
        assert_eq!(credential(&anonymous, &[("AWS_ACCESS_KEY_ID", "k")]).unwrap(), S3Credential::Anonymous);
        let chain = S3Options { credential_chain: true, ..half.clone() };
        assert_eq!(credential(&chain, &[("AWS_ACCESS_KEY_ID", "")]).unwrap(), S3Credential::Chain);

        // And an operator is built, or not, as that says.
        assert!(object_operator_with("s3://bucket/slides/a.svs", &RemoteOptions { s3: both, ..Default::default() }).is_ok());
        let refused = object_operator_with("s3://bucket/slides/a.svs", &RemoteOptions { s3: half, ..Default::default() });
        assert!(matches!(refused, Err(Error::InvalidOperation { .. })));
    }

    /// What a URL may be read with is not what an error or a log shows.
    #[test]
    fn a_shown_url_keeps_its_secrets() {
        for (url, expected) in [
            ("ftp://ada:hunter2@example.org/slides/a.svs", "ftp://ada:<redacted>@example.org/slides/a.svs"),
            ("ftp://ada@example.org:2121/slides/a.svs", "ftp://ada@example.org:2121/slides/a.svs"),
            ("webdavs://ada:p%40ss@example.org/a.svs", "webdavs://ada:<redacted>@example.org/a.svs"),
            ("https://example.org:8443/slides/a.svs", "https://example.org:8443/slides/a.svs"),
            (
                "https://example.org/a.svs?X-Signature=abc123&X-Expires=600",
                "https://example.org/a.svs?X-Signature=<redacted>&X-Expires=<redacted>",
            ),
            ("https://example.org/a.svs?flag&sig=abc#part", "https://example.org/a.svs?flag&sig=<redacted>#part"),
            // An `@` and a `:` after the host are not a user's.
            ("https://example.org/a.svs?to=ada:x@example.net", "https://example.org/a.svs?to=<redacted>"),
            ("https://example.org?to=ada:x@example.net/a", "https://example.org?to=<redacted>"),
            ("s3://bucket/slides/a b.svs", "s3://bucket/slides/a b.svs"),
            ("not a url", "not a url"),
            // These do not parse, the first for a password that was not
            // escaped, and the password is no less one.
            ("ftp://ada:hun?ter2@example.org/a.svs", "ftp://ada:<redacted>@example.org/a.svs"),
            ("ftp://ada:hun#ter2@example.org:x/a.svs?k=v", "ftp://ada:<redacted>@example.org:x/a.svs?k=<redacted>"),
        ] {
            assert_eq!(shown(url), expected);
        }
    }

    /// No error of an open repeats a password or a signature.
    #[test]
    fn an_error_names_the_url_without_its_secrets() {
        for url in [
            "ftp://ada:hunter2@example.org/slides/",
            "ftp://ada:hunter2@example.org:x/slides/a.svs",
            "ftp://ada:hun?ter2@example.org/slides/a.svs",
            "sftp://ada:hunter2@example.org/slides/a.svs",
            "s3://bucket/slides/a.svs?sig=hunter2",
            "https://example.org/slides/?sig=hunter2",
            "azure://ada:hunter2@account/container",
        ] {
            for refused in [object_operator(url).map(drop), directory_operator(url).map(drop), crate::HttpRangeSource::open(url).map(drop)] {
                if let Err(refused) = refused {
                    let refused = refused.to_string();
                    assert!(!refused.contains("ter2"), "{refused}");
                }
            }
        }
        let refused = object_operator("ftp://ada:hunter2@example.org/slides/").expect_err("no object").to_string();
        assert!(refused.contains("ftp://ada:<redacted>@example.org/slides/"), "{refused}");
    }

    /// A URL that ends with the container names no object in it, though it
    /// does name a place to open keys under.
    #[test]
    fn an_azure_url_without_an_object_is_a_container() {
        for url in ["azure://account/container", "azure://account/container/"] {
            let refused = object_operator(url).expect_err("no object");
            assert!(matches!(refused, Error::InvalidFormat(_)), "{url}: {refused:?}");
            assert!(directory_operator(url).is_ok(), "{url}");
        }
        assert_eq!(object_operator("azure://account/container/a.svs").expect("an object").key, "a.svs");
        assert_eq!(object_operator("azure://account/container/slides/a.svs").expect("an object").key, "a.svs");
    }

    /// The query is sent where the URL is itself what a request asks for,
    /// and is an error where it would be dropped.
    #[test]
    fn a_query_is_kept_or_refused() {
        let with = WithQuery { client: HttpClient::with(reqwest::Client::new()), query: "sig=a%2Fb&x=1".into() };
        let asked = |plain: &str| with.asked(&plain.parse().unwrap()).unwrap().to_string();
        assert_eq!(asked("https://example.org/slides/a%20b.svs"), "https://example.org/slides/a%20b.svs?sig=a%2Fb&x=1");
        assert_eq!(asked("https://example.org/a.svs?part=2"), "https://example.org/a.svs?part=2&sig=a%2Fb&x=1");

        for url in ["https://example.org/a.svs?sig=k", "http://example.org/a.svs?sig=k", "webdavs://example.org/a.svs?sig=k"] {
            assert!(object_operator(url).is_ok(), "{url}");
            assert!(directory_operator(url).is_ok(), "{url}");
        }
        assert_eq!(object_operator("https://example.org/slides/a.svs?sig=k").unwrap().key, "a.svs");
        for url in [
            "s3://bucket/a.svs?versionId=3",
            "gs://bucket/a.svs?generation=3",
            "azure://account/container/a.svs?sig=k",
            "ftp://example.org/a.svs?x=1",
        ] {
            assert!(matches!(object_operator(url), Err(Error::InvalidFormat(_))), "{url}");
            assert!(matches!(directory_operator(url), Err(Error::InvalidFormat(_))), "{url}");
        }
        // An empty query is none.
        assert!(object_operator("s3://bucket/a.svs?").is_ok());
    }

    /// The object behind a link that only its query opens. The server
    /// answers a request with `query` and refuses one without, and when
    /// `reads_only` it refuses to be asked for the size, as for a link signed
    /// for reading.
    fn signed(object: &'static [u8], query: &'static str, reads_only: bool) -> Option<Server> {
        Server::start(move |asked| {
            if asked.query() != query || !asked.target.starts_with("/slides/a.svs?") {
                return Answer::status(404);
            }
            if reads_only && asked.method != "GET" {
                return Answer::status(403);
            }
            Answer::of(object, asked)
        })
    }

    /// A link with a signature or a token in its query opens and reads, also
    /// one that is signed for reading alone.
    #[test]
    fn a_signed_link_reads() {
        use petunia_core::Source;
        let object: &'static [u8] = b"the bytes of a slide behind a signed link";
        for reads_only in [false, true] {
            let Some(server) = signed(object, "X-Signature=a%2Fb&X-Expires=600", reads_only) else { return };
            let source = crate::HttpRangeSource::open(&server.url("/slides/a.svs?X-Signature=a%2Fb&X-Expires=600"))
                .expect("the link opens")
                .with_coalesce_block(0);
            assert_eq!(source.len(), object.len() as u64);
            assert_eq!(&*source.range(4, 5).expect("a range"), b"bytes");
            assert!(server.asked().iter().all(|asked| asked.query() == "X-Signature=a%2Fb&X-Expires=600"));

            // A container of keys behind one token reads the same way.
            let keys = directory_operator(&server.url("/slides?X-Signature=a%2Fb&X-Expires=600")).expect("a container");
            assert_eq!(keys.read("a.svs").expect("a key").to_vec(), object);
        }
    }

    /// An error for such a link names the address and not what opens it.
    #[test]
    fn an_error_for_a_signed_link_keeps_the_signature() {
        let Some(server) = signed(b"bytes", "sig=right", false) else { return };
        let refused = crate::HttpRangeSource::open(&server.url("/slides/a.svs?sig=hunter2")).expect_err("the wrong signature");
        let refused = refused.to_string();
        assert!(!refused.contains("hunter2"), "{refused}");
        assert!(refused.contains(&format!("127.0.0.1:{}/slides/a.svs", server.port)), "{refused}");

        // Nothing listens here, so the request itself fails.
        let Ok(free) = std::net::TcpListener::bind("127.0.0.1:0").and_then(|l| l.local_addr()) else { return };
        let refused = crate::HttpRangeSource::open(&format!("http://{free}/slides/a.svs?sig=hunter2")).expect_err("nobody there");
        let refused = refused.to_string();
        assert!(!refused.contains("hunter2"), "{refused}");
        assert!(refused.contains(&format!("{free}/slides/a.svs")), "{refused}");
    }

    /// The metadata service is known by the header it signs its answers
    /// with, and a host that says nothing is given up on, with the request
    /// that asked it.
    #[test]
    fn a_metadata_service_is_one_that_answers_as_one() {
        let Some(service) = Server::start(|_| Answer::status(200).with("metadata-flavor", "Google")) else { return };
        let Some(other) = Server::start(|_| Answer::status(200)) else { return };
        let Some(mute) = Server::start(|_| Answer::silent()) else { return };
        let wait = Duration::from_secs(10);
        assert!(metadata_answers(&format!("127.0.0.1:{}", service.port), wait));
        assert_eq!(service.asked()[0].header("metadata-flavor"), Some("Google"));
        assert!(!metadata_answers(&format!("127.0.0.1:{}", other.port), wait));
        // What is more than a host is not asked, though a service is there.
        let asked = service.asked().len();
        assert!(!metadata_answers(&format!("127.0.0.1:{}/", service.port), wait));
        assert!(!metadata_answers(&format!("ada@127.0.0.1:{}", service.port), wait));
        assert_eq!(service.asked().len(), asked);

        let wait = Duration::from_millis(300);
        let asked = std::time::Instant::now();
        assert!(!metadata_answers(&format!("127.0.0.1:{}", mute.port), wait));
        assert!(asked.elapsed() >= wait && asked.elapsed() < wait * 10, "{:?}", asked.elapsed());
        assert!(wait_for(wait * 10, || mute.let_go() == 1), "the request outlived the wait for its answer");
    }

    /// What is no host is not asked, as the storage layer would get no
    /// credential from the address it makes of it either.
    #[test]
    fn a_value_that_names_no_host_has_no_metadata_service() {
        for host in ["", "http://169.254.169.254", "metadata.google.internal/", "ada@metadata.google.internal"] {
            let asked = std::time::Instant::now();
            assert!(!metadata_answers(host, Duration::from_secs(30)), "{host}");
            assert!(asked.elapsed() < Duration::from_secs(10), "{host} was asked");
        }
    }

    /// The thread that waits for the service to answer says that it waits.
    #[test]
    fn a_thread_that_waits_for_the_metadata_service_says_so() {
        use crate::process::WAITS;
        // Made first, as a thread also says so when it waits for another
        // test to make one of these.
        clients().expect("a client");
        shared_runtime();
        let before = WAITS.with(std::cell::Cell::get);
        // A port that takes no address, so that no request is sent.
        assert!(!metadata_answers("127.0.0.1:0", Duration::from_secs(30)));
        assert_eq!(WAITS.with(std::cell::Cell::get) - before, 1);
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

    #[test]
    fn object_operator_splits_url_into_root_and_key() {
        let access = object_operator(&temp_file_url("a.svs")).expect("build");
        assert_eq!(access.key, "a.svs");
    }

    /// A folder of this test alone, new and empty.
    fn empty_folder(name: &str) -> std::path::PathBuf {
        let folder = std::env::temp_dir().join(format!("petunia-remote-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir(&folder).expect("the folder is new");
        folder
    }

    fn file_url(path: &std::path::Path) -> String {
        Url::from_file_path(path).expect("the path is absolute").to_string()
    }

    /// The path a missing file error names, once its kind has been checked.
    fn told_missing(error: Error) -> String {
        match error {
            Error::Io(e) if e.kind() == std::io::ErrorKind::NotFound => e.to_string(),
            e => panic!("not a missing file: {e:?}"),
        }
    }

    /// The storage layer makes the folder it is rooted at when there is none,
    /// and an open is a read.
    #[test]
    fn a_missing_folder_is_not_made_by_an_open() {
        let folder = empty_folder("missing");
        let slide = folder.join("a").join("b c").join("d.svs");
        let error = told_missing(object_operator(&file_url(&slide)).expect_err("no folder"));
        assert!(error.contains(slide.to_str().unwrap()), "{error}");
        for store in [folder.join("x.zarr"), folder.join("a").join("x.zarr")] {
            let error = told_missing(directory_operator(&file_url(&store)).expect_err("no folder"));
            assert!(error.contains(store.to_str().unwrap()), "{error}");
        }
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 0, "an open made a folder");
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// The folder is found under any name it may have, and what is written
    /// below it makes the folders it lies in.
    #[test]
    fn a_folder_that_is_there_opens_under_every_name() {
        let folder = empty_folder("there");
        let odd = folder.join("a (b) %41 \u{e9}");
        std::fs::create_dir(&odd).unwrap();
        std::fs::write(odd.join("s.svs"), b"slide").unwrap();
        let mut stores = vec![file_url(&odd), format!("{}/", file_url(&odd))];
        #[cfg(unix)]
        {
            let link = folder.join("link");
            std::os::unix::fs::symlink(&odd, &link).unwrap();
            stores.push(file_url(&link));
        }
        for url in &stores {
            let store = directory_operator(url).unwrap_or_else(|e| panic!("{url}: {e}"));
            assert_eq!(store.read("s.svs").unwrap().to_vec(), b"slide", "{url}");
            let object = object_operator(&format!("{}/s.svs", url.trim_end_matches('/'))).unwrap();
            assert_eq!(object.blocking.read(&object.key).unwrap().to_vec(), b"slide", "{url}");
            store.write("new/deep/chunk", "x").unwrap();
            assert_eq!(std::fs::read(odd.join("new").join("deep").join("chunk")).unwrap(), b"x");
            std::fs::remove_dir_all(odd.join("new")).unwrap();
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// A link to a folder that is gone leads nowhere, and the folder it led to
    /// stays gone.
    #[cfg(unix)]
    #[test]
    fn a_link_to_a_missing_folder_is_a_missing_folder() {
        let folder = empty_folder("dangling");
        let link = folder.join("link");
        std::os::unix::fs::symlink(folder.join("gone"), &link).unwrap();
        told_missing(directory_operator(&file_url(&link)).expect_err("a link to nothing"));
        told_missing(object_operator(&file_url(&link.join("a.svs"))).expect_err("a link to nothing"));
        assert!(!folder.join("gone").exists());
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// The parent of a file at the top of the file system is `/` itself.
    #[cfg(unix)]
    #[test]
    fn a_file_at_the_top_of_the_file_system_has_a_folder() {
        let access = object_operator("file:///no-such-slide.svs").expect("the folder is `/`");
        assert_eq!(access.key, "no-such-slide.svs");
        let error = access.blocking.stat(&access.key).expect_err("no such file");
        assert_eq!(error.kind(), opendal::ErrorKind::NotFound);
    }

    /// A folder whose name is not text cannot be handed to the storage layer,
    /// which would look for another one and make it.
    #[cfg(unix)]
    #[test]
    fn a_folder_whose_name_is_not_text_is_refused() {
        let folder = empty_folder("bytes");
        let url = format!("{}/%FF/a.svs", file_url(&folder));
        assert!(matches!(object_operator(&url), Err(Error::InvalidFormat(_))));
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 0, "an open made a folder");
        std::fs::remove_dir_all(&folder).unwrap();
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

    /// The name of a file on Windows ends the path at either separator, and a
    /// `\` in any other name is a character of it.
    #[test]
    fn an_object_name_is_the_last_part_of_the_path() {
        for (path, unix, windows) in [
            ("/C:/slides/a.svs", Some("a.svs"), Some("a.svs")),
            ("/C:/slides\\a.svs", Some("slides\\a.svs"), Some("a.svs")),
            ("/C:\\slides\\a.svs", Some("C:\\slides\\a.svs"), Some("a.svs")),
            ("/slides/a\\", Some("a\\"), None),
            ("/slides/", None, None),
            ("", None, None),
        ] {
            assert_eq!(object_name(path, false), unix, "{path}");
            assert_eq!(object_name(path, true), windows, "{path} on Windows");
        }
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

    #[test]
    fn an_ftps_url_keeps_its_scheme() {
        let endpoint = |u: &str| ftp_endpoint(&Url::parse(u).unwrap()).unwrap();
        assert_eq!(endpoint("ftps://user:pw@example.org/slides/a.svs"), "ftps://example.org");
        assert_eq!(endpoint("ftps://example.org:990/a.svs"), "ftps://example.org:990");
        assert_eq!(endpoint("ftp://example.org/a.svs"), "ftp://example.org");
    }

    /// Every scheme the error message advertises must build, or the message
    /// names a scheme the crate cannot open.
    ///
    /// `file` is covered elsewhere, and the rest need no network to construct
    /// an operator. `gs` would ask for a metadata service, so the test gives
    /// the answer itself.
    #[test]
    fn every_advertised_scheme_builds_an_operator() {
        ON_GOOGLE_CLOUD.get_or_init(|| false);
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
