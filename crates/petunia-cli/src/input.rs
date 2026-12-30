// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Input addressing shared by the subcommands.
//!
//! Every command that reads a slide takes its input as a plain string rather
//! than a `PathBuf`, because the same argument may name a local file or, when
//! built with `--features remote`, a URL. `open_input_scan` hands it to the
//! library's one opener.
//!
//! Without the `remote` feature a URL is still *recognised*; it just reports
//! how to get support rather than being mistaken for a relative path named
//! `https:` (which is what a bare `PathBuf` would produce).

pub use petunia::looks_like_url;

/// Open a slide named by a local path or a URL.
///
/// Every subcommand goes through this, and holds the returned `Scan` for as
/// long as it needs the slide. The library tells a URL from a path and opens
/// a URL with retries and timeouts. A build without `remote` refuses a URL
/// here, in the terms of the command's own build flag.
pub fn open_input_scan(input: &str) -> Result<petunia::Scan, Box<dyn std::error::Error>> {
    #[cfg(not(feature = "remote"))]
    if looks_like_url(input) {
        return Err(format!(
            "{input}: this build has no remote support; rebuild the CLI with \
             `--features remote` to read {} URLs",
            petunia::REMOTE_SCHEMES.join(" / ")
        )
        .into());
    }
    Ok(reported(petunia::open(input)?))
}

/// Say what the reader noticed while opening, once, at the one place every
/// subcommand opens through.
pub fn reported(scan: petunia::Scan) -> petunia::Scan {
    crate::report::notes(scan.notes());
    scan
}

#[cfg(test)]
mod tests {
    use super::looks_like_url;

    #[test]
    fn recognises_supported_schemes() {
        assert!(looks_like_url("https://example.org/a.svs"));
        assert!(looks_like_url("s3://bucket/a.svs"));
        assert!(looks_like_url("file:///tmp/a.svs"));
        assert!(looks_like_url("HTTPS://example.org/a.svs"));
    }

    #[test]
    fn leaves_paths_and_unknown_schemes_to_the_filesystem() {
        assert!(!looks_like_url("/data/a.svs"));
        assert!(!looks_like_url("a.svs"));
        assert!(!looks_like_url(r"C:\slides\a.svs"));
        assert!(!looks_like_url("ftp://example.org/a.svs"));
        // A scheme with nothing after it names no object.
        assert!(!looks_like_url("https://"));
    }
}
