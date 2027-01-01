// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Credentials and resilience for a remote open.
//!
//! Every setting here also has an environment-variable form the storage backend
//! honours, and the default [`RemoteOptions`] uses exactly those. But a process
//! opening two slides from two buckets cannot express that in environment
//! variables, and a library configurable only by mutating its process
//! environment cannot be called twice. So the options exist, default to the
//! ambient behaviour, and override it per open.
//!
//! Anonymous access is a first-class case. Public research buckets are a large
//! share of real remote slides, and signing a request to one fails. With no
//! credentials configured, S3 and GCS fall back to anonymous access. S3 then
//! asks no instance-metadata service, which on a host outside the cloud stalls
//! the first request for seconds before timing out, and GCS asks once in a
//! process whether there is one. Azure has no anonymous access here, so a
//! public container needs a SAS token too.
//!
//! # Where an S3 credential comes from
//!
//! From [`S3Options::access_key_id`] and the fields beside it, else from
//! `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and `AWS_SESSION_TOKEN`. Other
//! places, such as `~/.aws`, a profile named by `AWS_PROFILE` or the role of
//! the instance, are searched only when [`S3Options::credential_chain`] is set.
//! A public bucket is not read with a user's own credential that way, which the
//! bucket may refuse.
//!
//! A key that is empty counts as not given, here and in the environment. An
//! access key without its secret key is an error, and without an access key
//! the open is anonymous.

use std::time::Duration;

/// Credentials, endpoint overrides, and resilience settings for one remote
/// open.
///
/// `Default` is the ambient behaviour. Credentials come from the environment,
/// an open with none found falls back to anonymous, there is no retry and no
/// timeout, and at most [`DEFAULT_MAX_REQUESTS`] requests are in flight at
/// once.
///
/// A minor version may add a field, so end a literal with
/// `..Default::default()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteOptions {
    /// S3 / S3-compatible settings.
    ///
    /// Also used for MinIO, Ceph, R2, Wasabi.
    pub s3: S3Options,
    /// Google Cloud Storage settings.
    pub gcs: GcsOptions,
    /// Azure Blob Storage settings.
    pub azure: AzureOptions,
    /// Username / password for `ftp` / `webdav` endpoints that want them.
    pub basic_auth: Option<BasicAuth>,
    /// Retry policy for transient failures.
    ///
    /// `None` means no retry layer.
    pub retry: Option<RetryPolicy>,
    /// Per-request deadline. `None` means no timeout layer.
    pub timeout: Option<Timeouts>,
    /// The most requests this open keeps in flight at once, waiting for a
    /// slot past that. `None` means no limit.
    ///
    /// A read fans out across every decode thread, and many servers limit
    /// the requests one client may have open, answering past the limit with
    /// 503. An object store that takes more can be given more.
    pub max_requests: Option<usize>,
}

/// The default [`RemoteOptions::max_requests`].
///
/// A public slide server measured at 32 requests at once served them all and
/// refused some of 48, so 16 leaves room for anything else on the same
/// address while keeping a link busy.
pub const DEFAULT_MAX_REQUESTS: usize = 16;

impl Default for RemoteOptions {
    fn default() -> Self {
        RemoteOptions {
            s3: S3Options::default(),
            gcs: GcsOptions::default(),
            azure: AzureOptions::default(),
            basic_auth: None,
            retry: None,
            timeout: None,
            max_requests: Some(DEFAULT_MAX_REQUESTS),
        }
    }
}

impl RemoteOptions {
    /// Options that survive a flaky link, being bounded retry with jittered
    /// backoff plus a per-request timeout.
    ///
    /// A sensible default for anything long-running, because a slide read
    /// issues thousands of requests and a 0.1% transient failure rate is then a
    /// certainty rather than a possibility.
    pub fn resilient() -> Self {
        RemoteOptions {
            retry: Some(RetryPolicy::default()),
            timeout: Some(Timeouts::default()),
            ..Default::default()
        }
    }

    /// Whether any field departs from the ambient environment behaviour.
    ///
    /// Used to skip building layers when nothing was configured.
    pub fn is_default(&self) -> bool {
        *self == RemoteOptions::default()
    }
}

/// What `Debug` shows for a secret: whether one is set, never what it is.
/// Options are printed in errors and logs, and a derived `Debug` would put
/// the credential there.
fn redacted(secret: &Option<String>) -> &'static str {
    match secret {
        Some(_) => "<redacted>",
        None => "None",
    }
}

/// S3 and S3-compatible settings.
///
/// A minor version may add a field, so end a literal with
/// `..Default::default()`.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct S3Options {
    /// Access key. Without one here, the key, the secret key and the token
    /// are those of `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and
    /// `AWS_SESSION_TOKEN`.
    pub access_key_id: Option<String>,
    /// Secret key, which an access key here needs beside it.
    pub secret_access_key: Option<String>,
    /// STS session token, for temporary credentials.
    pub session_token: Option<String>,
    /// Region. Falls back to `AWS_REGION`, then `us-east-1`, which OpenDAL
    /// requires even for non-AWS endpoints that ignore it.
    pub region: Option<String>,
    /// Endpoint override, e.g. `http://localhost:9000` for MinIO.
    ///
    /// Falls back to `AWS_ENDPOINT_URL`.
    pub endpoint: Option<String>,
    /// Force anonymous access even when credentials are present in the
    /// environment, for reading a public bucket from a configured host.
    pub force_anonymous: bool,
    /// Look for a credential in every place AWS tools do, for a private
    /// bucket. After the keys above and the environment these are the files in
    /// `~/.aws` with the profile `AWS_PROFILE` names, single sign-on, web
    /// identity, and the role of the container or instance.
    ///
    /// Off by default, and an open that finds none then is an error rather
    /// than anonymous. The region is not taken from a profile. Has no effect
    /// with [`S3Options::force_anonymous`].
    pub credential_chain: bool,
}

/// Redacts the keys and the session token.
impl std::fmt::Debug for S3Options {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("S3Options")
            .field("access_key_id", &format_args!("{}", redacted(&self.access_key_id)))
            .field("secret_access_key", &format_args!("{}", redacted(&self.secret_access_key)))
            .field("session_token", &format_args!("{}", redacted(&self.session_token)))
            .field("region", &self.region)
            .field("endpoint", &self.endpoint)
            .field("force_anonymous", &self.force_anonymous)
            .field("credential_chain", &self.credential_chain)
            .finish()
    }
}

/// Google Cloud Storage settings.
///
/// A minor version may add a field, so end a literal with
/// `..Default::default()`.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct GcsOptions {
    /// Base64 service-account credential blob.
    pub credential: Option<String>,
    /// Path to a service-account JSON file.
    ///
    /// Falls back to Application Default Credentials, which are the file
    /// `GOOGLE_APPLICATION_CREDENTIALS` names, the one `gcloud` keeps, and the
    /// account of the Google Cloud machine this runs on. With none of these
    /// the access is anonymous.
    pub credential_path: Option<String>,
    /// Force anonymous access even when a credential is given or found.
    pub force_anonymous: bool,
}

/// Redacts the credential.
impl std::fmt::Debug for GcsOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GcsOptions")
            .field("credential", &format_args!("{}", redacted(&self.credential)))
            .field("credential_path", &self.credential_path)
            .field("force_anonymous", &self.force_anonymous)
            .finish()
    }
}

/// Azure Blob Storage settings.
///
/// With neither a key nor a token here, the credential comes from the
/// `AZURE_*` environment variables, the `az` command's login or the identity
/// of the Azure machine this runs on. An open that finds none is an error, as
/// anonymous access is not supported.
///
/// A minor version may add a field, so end a literal with
/// `..Default::default()`.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct AzureOptions {
    /// Shared-key account key.
    pub account_key: Option<String>,
    /// SAS token, for delegated access without the account key.
    pub sas_token: Option<String>,
    /// Blob-service endpoint override.
    ///
    /// Defaults to `https://{account}.blob.core.windows.net`, derived from the
    /// URL's host. Set this for a sovereign cloud (`.blob.core.chinacloudapi.cn`
    /// and friends) or a local Azurite emulator.
    pub endpoint: Option<String>,
}

/// Redacts the account key and the SAS token.
impl std::fmt::Debug for AzureOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AzureOptions")
            .field("account_key", &format_args!("{}", redacted(&self.account_key)))
            .field("sas_token", &format_args!("{}", redacted(&self.sas_token)))
            .field("endpoint", &self.endpoint)
            .finish()
    }
}

/// Username / password pair for endpoints that authenticate that way.
///
/// A minor version may add a field, so end a literal with
/// `..Default::default()`.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct BasicAuth {
    pub username: String,
    pub password: String,
}

/// Redacts the password.
///
/// A slide reader logs its source on error, and a derived `Debug` would put the
/// credential in the message.
impl std::fmt::Debug for BasicAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BasicAuth")
            .field("username", &self.username)
            .field("password", &"<redacted>")
            .finish()
    }
}

/// Bounded exponential backoff for transient failures.
///
/// A minor version may add a field, so end a literal with
/// `..Default::default()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryPolicy {
    /// Attempts *after* the first.
    ///
    /// `3` means up to four total.
    pub max_times: usize,
    /// Backoff floor.
    pub min_delay: Duration,
    /// Backoff ceiling.
    pub max_delay: Duration,
    /// Randomise the backoff.
    ///
    /// On by default, because without it a `par_tiles` fan-out that trips one
    /// server-side limit retries in lockstep and trips it again.
    pub jitter: bool,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        RetryPolicy {
            max_times: 3,
            min_delay: Duration::from_millis(100),
            max_delay: Duration::from_secs(5),
            jitter: true,
        }
    }
}

/// Per-request deadlines.
///
/// A minor version may add a field, so end a literal with
/// `..Default::default()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timeouts {
    /// Deadline for a whole non-streaming operation (`stat`, a short read).
    pub timeout: Duration,
    /// Deadline for *progress* on a streaming read, which catches a stalled
    /// body rather than a slow one.
    ///
    /// It must not be a whole-transfer deadline, or a large tile over a slow
    /// link would fail for being large.
    pub io_timeout: Duration,
}

impl Default for Timeouts {
    fn default() -> Self {
        Timeouts {
            timeout: Duration::from_secs(30),
            io_timeout: Duration::from_secs(30),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No secret an option holds appears when the options are printed, and
    /// what is not a secret still does.
    #[test]
    fn debug_shows_no_secret() {
        let opts = RemoteOptions {
            s3: S3Options {
                access_key_id: Some("AKIA-SECRET-1".into()),
                secret_access_key: Some("SECRET-2".into()),
                session_token: Some("SECRET-3".into()),
                region: Some("eu-west-1".into()),
                ..Default::default()
            },
            gcs: GcsOptions { credential: Some("SECRET-4".into()), ..Default::default() },
            azure: AzureOptions {
                account_key: Some("SECRET-5".into()),
                sas_token: Some("SECRET-6".into()),
                endpoint: Some("http://localhost:10000".into()),
            },
            basic_auth: Some(BasicAuth { username: "reader".into(), password: "SECRET-7".into() }),
            ..Default::default()
        };
        let shown = format!("{opts:?} {opts:#?}");
        assert!(!shown.contains("SECRET"), "{shown}");
        for kept in ["eu-west-1", "http://localhost:10000", "reader", "<redacted>"] {
            assert!(shown.contains(kept), "{kept} in {shown}");
        }
        // An unset secret reads as unset.
        assert!(format!("{:?}", S3Options::default()).contains("secret_access_key: None"));
    }

    #[test]
    fn default_options_are_the_ambient_environment_behaviour() {
        let opts = RemoteOptions::default();
        assert!(opts.is_default());
        assert!(opts.retry.is_none(), "retry must be opt-in, not silent");
        assert!(opts.timeout.is_none());
        assert!(!opts.s3.force_anonymous);
        assert_eq!(opts.max_requests, Some(DEFAULT_MAX_REQUESTS), "a fan-out is bounded unless asked not to be");
    }

    #[test]
    fn resilient_sets_retry_and_timeout_but_no_credentials() {
        let opts = RemoteOptions::resilient();
        assert!(!opts.is_default());
        assert_eq!(opts.retry.unwrap().max_times, 3);
        assert!(opts.retry.unwrap().jitter, "lockstep retry defeats backoff");
        assert!(opts.timeout.is_some());
        assert_eq!(opts.s3, S3Options::default());
    }

    /// A password must never reach a log line through `Debug`.
    #[test]
    fn basic_auth_debug_redacts_the_password() {
        let auth = BasicAuth {
            username: "reader".into(),
            password: "hunter2".into(),
        };
        let shown = format!("{auth:?}");
        assert!(shown.contains("reader"));
        assert!(
            !shown.contains("hunter2"),
            "password leaked into Debug: {shown}"
        );
    }

    /// `RemoteOptions` is embedded in the facade's open options, which are
    /// cloned per open; a stray `Rc` or non-`Send` field would break that.
    #[test]
    fn options_are_send_sync_and_clone() {
        fn assert_traits<T: Send + Sync + Clone>() {}
        assert_traits::<RemoteOptions>();
    }
}
