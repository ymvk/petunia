// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The `petunia` command-line frontend over the `petunia` library, for
//! converting and inspecting whole-slide images.
//!
//! # Commands
//!
//! - `convert <in> <out>` in [`convert`] writes any supported input to
//!   `.zarr`, `.ome.zarr`, `.ozx` or `.ome.tiff`.
//! - `info <in>` in [`info`] prints dimensions, dtype, channels, axes, and the
//!   pyramid and property summary.
//! - `ls <store>` in [`ls`] lists keys inside an OME-Zarr, `.zarr` or `.ozx`
//!   store.
//! - `thumbnail <in> <out.png>` writes a whole-slide overview.
//! - `extract <in> <out.png>` writes one region at one level.
//! - `view [slides...]` opens the lean tile viewer, behind the off-by-default
//!   `viewer` feature.
//!
//! Each subcommand lives in its own module. `main` parses and dispatches, and
//! every interesting code path is in the library. Anything said on stderr goes
//! through [`report`], which gives it one shape and decides what `--quiet` and
//! `--verbose` let through.

mod convert;
mod extract;
mod info;
mod input;
mod ls;
mod report;
mod validate;

#[cfg(feature = "viewer")]
mod view;

use std::process::ExitCode;

use clap::{Parser, Subcommand};

#[derive(Parser, Debug)]
#[command(
    name = "petunia",
    version,
    about = "Whole-slide digital image conversion and inspection.",
    long_about = "Convert and inspect whole-slide histology / microscopy \
                  images via the petunia library. Reads every format petunia \
                  supports; writes to .zarr, .ome.zarr, .ozx, or .ome.tiff."
)]
struct Cli {
    /// Print errors only.
    #[arg(short, long, global = true, conflicts_with = "verbose")]
    quiet: bool,
    /// Also print notes that change nothing about the result, such as metadata
    /// that departs from a recommendation. `PETUNIA_VERBOSE=1` does the same.
    #[arg(short, long, global = true)]
    verbose: bool,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Convert any supported input to .zarr / .ome.zarr / .ozx / .ome.tiff.
    Convert(convert::ConvertArgs),
    /// Print summary metadata for an input slide.
    Info(info::InfoArgs),
    /// List keys inside an OME-Zarr / .zarr / .ozx store.
    Ls(ls::LsArgs),
    /// Write a whole-slide overview to an image file.
    Thumbnail(extract::ThumbnailArgs),
    /// Write one region, at one level, to an image file.
    Extract(extract::ExtractArgs),
    /// Check an OME-Zarr document or store against the specification.
    Validate(validate::ValidateArgs),
    /// Open a slide in the interactive viewer (requires `--features viewer`).
    #[cfg(feature = "viewer")]
    View(view::ViewArgs),
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    report::init(cli.quiet, cli.verbose);
    let (result, what) = match cli.cmd {
        Cmd::Convert(args) => (convert::run(args), "Convert"),
        Cmd::Info(args) => (info::run(args), "Info"),
        Cmd::Ls(args) => (ls::run(args), "Ls"),
        Cmd::Thumbnail(args) => (extract::run_thumbnail(args), "Thumbnail"),
        Cmd::Extract(args) => (extract::run_extract(args), "Extract"),
        // The verdict is the output, so an invalid store is not a failed run
        // and gets no error line; the exit status alone carries it.
        Cmd::Validate(args) => return validate::run(args),
        #[cfg(feature = "viewer")]
        Cmd::View(args) => (view::run(args), "View"),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        // The error text stays lower case, since errors chain into each other;
        // the capital this line needs comes from the subcommand name.
        Err(e) => {
            report::error(&format!("{what} failed: {e}"));
            ExitCode::FAILURE
        }
    }
}
