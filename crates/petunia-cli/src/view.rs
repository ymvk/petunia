// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The interactive inspection viewer behind `petunia view`.
//!
//! Compiled only under the `viewer` feature, so the GPU and windowing stack
//! stays out of the default install.
//!
//! It offers pan and zoom over every supported format, from brightfield through
//! 16-bit and N-channel fluorescence, plus Z-stack and T-series navigation and
//! a multi-file picker. The pixel pipeline composites and windows on the decode
//! workers into one RGBA8 tile per visible cell, so one render pipeline serves
//! every format.
//!
//! Redraw is on demand, so an idle window costs almost no GPU. GPU tile
//! textures sit in a bounded cache, decode runs on a prioritised pool, and
//! coarse-to-fine fallback keeps the view from ever going blank.

use std::path::PathBuf;

mod app;
mod camera;
mod decode;
mod render;
mod slide;
mod startup;
mod theme;
mod tiles;

#[derive(clap::Args, Debug)]
pub struct ViewArgs {
    /// One or more slides to open, each a path or a URL when built with
    /// `--features remote`.
    ///
    /// Any format the readers support.
    ///
    /// With none given, the viewer opens empty and the File menu's Open item
    /// picks files. With several, they load as switchable tabs.
    ///
    /// Taken as a string rather than a path, because a URL put through
    /// `PathBuf` degrades into a relative path called `https:`.
    inputs: Vec<String>,

    /// GPU tile-cache budget in MiB.
    ///
    /// Raise for large slides or plenty of VRAM; lower to leave more GPU memory
    /// for other work. Also adjustable live from the viewer's side panel.
    #[arg(long = "cache-mb", default_value_t = 256)]
    cache_mb: usize,

    /// Path to a `.ttf`/`.otf` font for the UI (falls back to the
    /// built-in font when omitted or unreadable).
    #[arg(long)]
    font: Option<PathBuf>,

    /// Path to an 8-bit PNG logo for the top bar (falls back to a
    /// built-in painted petunia mark when omitted).
    #[arg(long)]
    logo: Option<PathBuf>,
}

pub fn run(args: ViewArgs) -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(target_os = "macos")]
    shed_dyld_library_path();
    app::run(args.inputs, args.cache_mb, args.font, args.logo)
}

/// Marker so the re-exec below happens at most once.
#[cfg(target_os = "macos")]
const REEXEC_MARKER: &str = "PETUNIA_VIEW_DYLD_SHED";

/// Re-exec without `DYLD_LIBRARY_PATH`, because on macOS it makes the window
/// manager crash the process.
///
/// The failure is not guessable from the symptom. A shell profile that puts a
/// package manager's library directory on `DYLD_LIBRARY_PATH` makes ImageIO
/// resolve its own image-codec plugins to those libraries instead of the ones
/// inside its framework. Nothing goes wrong until AppKit asks ImageIO to decode
/// a cursor image, which it does whenever the pointer leaves the window near an
/// edge. The mismatched decoder then takes an unaligned access and the process
/// dies with a bus error, with no frame of this program anywhere in the report.
///
/// Re-exec rather than warn, because the dynamic loader reads the variable at
/// exec time and a process cannot unset it for itself. Dropping it costs
/// nothing here, because this binary links only system frameworks, so nothing
/// it needs was ever being found there.
///
/// Scoped to `view` alone, the only subcommand that opens a window, so a
/// pipeline invocation that relies on the variable keeps it. It is also silent,
/// because it works around an operating-system defect and changes nothing the
/// user asked for. Only a failed re-exec reports anything, since that is the
/// case a user can act on.
#[cfg(target_os = "macos")]
fn shed_dyld_library_path() {
    use std::os::unix::process::CommandExt as _;

    if std::env::var_os("DYLD_LIBRARY_PATH").is_none() || std::env::var_os(REEXEC_MARKER).is_some()
    {
        return;
    }
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    // `exec` replaces this process on success, so anything after it ran only
    // because the re-exec failed - in which case carrying on unprotected is
    // still better than refusing to open a viewer.
    let err = std::process::Command::new(exe)
        .args(std::env::args_os().skip(1))
        .env_remove("DYLD_LIBRARY_PATH")
        .env(REEXEC_MARKER, "1")
        .exec();
    crate::report::material(&format!(
        "Could not restart the viewer without DYLD_LIBRARY_PATH ({err}); continuing with it set"
    ));
}
