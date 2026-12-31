// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! `petunia ls <ome-zarr-or-ozx>`, which lists the keys inside an OME-Zarr,
//! `.zarr` or `.ozx` store. It is useful for inspecting converter output
//! without a Python session.
//!
//! A `.ozx` URL lists remotely too, because the archive's central directory
//! *is* the listing, so it costs a tail read and a couple of ranged reads
//! rather than a download. The directory-backed stores have no equivalent,
//! since enumerating one means listing the object store's keys, which plain
//! HTTP cannot do at all, so those are refused by name instead of
//! half-answered.

use std::path::{Path, PathBuf};

use crate::input::looks_like_url;

#[derive(clap::Args, Debug)]
pub struct LsArgs {
    /// A `.zarr`, `.ome.zarr` or `.ozx` path, or a `.ozx` URL.
    input: String,
}

pub fn run(args: LsArgs) -> Result<(), Box<dyn std::error::Error>> {
    let input = args.input.as_str();
    let is_url = looks_like_url(input);
    // Strip a query string / fragment only for a URL: `?` and `#` are ordinary
    // characters in a filename, so `my#slide.ozx` on disk must stay a `.ozx`.
    let named = if is_url {
        input.split(['?', '#']).next().unwrap_or(input)
    } else {
        input
    };
    let is_ozx = named.to_ascii_lowercase().ends_with(".ozx");

    if is_url {
        if !is_ozx {
            return Err(format!(
                "{input}: only .ozx can be listed remotely. A directory-backed \
                 store has no central directory to read - listing one means \
                 enumerating the object store's keys, which the reader never \
                 needs and plain HTTP cannot do."
            )
            .into());
        }
        let keys = remote_ozx_keys(input)?;
        print_keys(&keys);
        return Ok(());
    }

    let path = PathBuf::from(input);
    if is_ozx {
        let store =
            petunia::ome_zarr::ozx::OzxStore::open(&path).map_err(|e| format!("open ozx: {e}"))?;
        print_keys(&store.keys().map_err(|e| format!("list ozx: {e}"))?);
        return Ok(());
    }
    // A file that is not an archive holds no keys. Walking it would print its
    // path relative to itself, an empty line, and report success.
    if path.is_file() {
        return Err(format!(
            "{input}: not a Zarr store; `ls` lists a `.zarr` or `.ome.zarr` folder or a `.ozx` archive"
        )
        .into());
    }
    // Filesystem-backed Zarr / OME-Zarr: walk the directory.
    walk_dir(&path, &path)?;
    Ok(())
}

/// `keys()` drives the lazy central-directory walk to completion first.
///
/// A `jsonFirst` archive resolves only its metadata entries at open, so listing
/// without that would report a handful of keys as if they were the whole
/// archive.
#[cfg(feature = "remote")]
fn remote_ozx_keys(url: &str) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let store = petunia::ome_zarr::ozx::OzxStore::open_url_with(url, &remote_options())
        .map_err(|e| format!("open ozx {}: {e}", petunia::remote::operator::shown(url)))?;
    Ok(store.keys().map_err(|e| format!("list ozx {}: {e}", petunia::remote::operator::shown(url)))?)
}

/// The options `ls` reaches a URL with.
///
/// They are the retries and timeouts every other subcommand opens a URL with,
/// so a request the server sheds is asked again and one it never answers ends
/// in an error.
#[cfg(feature = "remote")]
fn remote_options() -> petunia::remote::options::RemoteOptions {
    petunia::OpenOptions::resilient().remote
}

#[cfg(not(feature = "remote"))]
fn remote_ozx_keys(url: &str) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    Err(format!(
        "{url}: this build has no remote support; rebuild the CLI with \
         `--features remote` to list a .ozx over a URL"
    )
    .into())
}

/// Keys to stdout, the count to stderr, so the listing pipes cleanly.
fn print_keys(keys: &[String]) {
    for k in keys {
        println!("{k}");
    }
    crate::report::status(&format!("Listed {} entries", keys.len()));
}

fn walk_dir(root: &Path, here: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let entries = match std::fs::read_dir(here) {
        Ok(e) => e,
        Err(e) => return Err(format!("read_dir {}: {e}", here.display()).into()),
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok()).map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        if p.is_dir() {
            walk_dir(root, &p)?;
        } else {
            let rel = p.strip_prefix(root).unwrap_or(&p);
            println!("{}", rel.display());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    /// An archive that cannot be opened is named without the password or
    /// the signature of its address. The address is one no request is made
    /// for: a query is not part of an `s3://` address.
    #[cfg(feature = "remote")]
    #[test]
    fn an_archive_that_does_not_open_is_named_without_its_secrets() {
        for url in ["s3://ada:hunter2@bucket/a.ozx?sig=hunter2", "s3://bucket/a.ozx?X-Amz-Signature=hunter2"] {
            let why = super::remote_ozx_keys(url).unwrap_err().to_string();
            assert!(why.contains("bucket/a.ozx"), "{why}");
            assert!(!why.contains("hunter2"), "{why}");
        }
    }

    use super::*;

    /// A file that is no archive holds no keys. An empty listing and a
    /// success would read as an empty store, so it is an error.
    #[test]
    fn a_file_that_is_not_an_archive_is_refused() {
        let file = std::env::temp_dir().join(format!("petunia-ls-test-{}.svs", std::process::id()));
        std::fs::write(&file, b"not a store").expect("write the file");
        let refused = run(LsArgs { input: file.to_string_lossy().into_owned() });
        let _ = std::fs::remove_file(&file);
        let message = refused.expect_err("a slide file is not a store").to_string();
        assert!(message.contains("not a Zarr store"), "{message}");
    }

    /// The listing of a remote archive is a handful of requests, each of which
    /// can be shed or left unanswered like any other.
    #[cfg(feature = "remote")]
    #[test]
    fn a_url_is_listed_with_retries_and_timeouts() {
        let options = remote_options();
        assert!(options.retry.is_some(), "a shed request must be asked again");
        assert!(options.timeout.is_some(), "an unanswered request must end");
        let ambient = petunia::OpenOptions::resilient().remote;
        assert_eq!((options.retry, options.timeout), (ambient.retry, ambient.timeout));
    }

    /// A folder is still walked, whatever it is named, and a path that does not
    /// exist is still an error.
    #[test]
    fn a_folder_is_listed_and_a_missing_path_is_an_error() {
        let dir = std::env::temp_dir().join(format!("petunia-ls-test-{}.zarr", std::process::id()));
        std::fs::create_dir_all(dir.join("0")).expect("create the store");
        std::fs::write(dir.join("zarr.json"), b"{}").expect("write a key");
        let listed = run(LsArgs { input: dir.to_string_lossy().into_owned() });
        let missing = run(LsArgs { input: dir.join("absent").to_string_lossy().into_owned() });
        let _ = std::fs::remove_dir_all(&dir);
        assert!(listed.is_ok(), "{listed:?}");
        assert!(missing.is_err());
    }
}
