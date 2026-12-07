// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Everything `petunia` says on stderr, in one shape.
//!
//! Each line is `[petunia] ` and then one sentence opening with a capital
//! letter, with no trailing period. The prefix is added here and nowhere else,
//! which is what keeps the shape from drifting. Libraries hand back notes,
//! subcommands hand over status lines, and this module decides which of them
//! reach the terminal.
//!
//! stdout carries data, meaning the keys from `ls` and the JSON from
//! `info --json` and `validate`, and is never prefixed, so it still pipes.
//!
//! | | default | `--quiet` | `--verbose` |
//! | --- | --- | --- | --- |
//! | Errors | shown | shown | shown |
//! | Status lines and material notes | shown | hidden | shown |
//! | Minor notes | hidden | hidden | shown |
//!
//! `PETUNIA_VERBOSE=1` turns on `--verbose` where the command line is not yours
//! to edit, such as a CI job. `--quiet` wins over it.

use std::sync::OnceLock;

use petunia::{Impact, Note};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Verbosity {
    Quiet,
    Normal,
    Verbose,
}

static VERBOSITY: OnceLock<Verbosity> = OnceLock::new();

/// Fix how much is shown for the rest of the run.
pub fn init(quiet: bool, verbose: bool) {
    let level = if quiet {
        Verbosity::Quiet
    } else if verbose || verbose_from_env() {
        Verbosity::Verbose
    } else {
        Verbosity::Normal
    };
    let _ = VERBOSITY.set(level);
}

fn verbosity() -> Verbosity {
    VERBOSITY.get().copied().unwrap_or(Verbosity::Normal)
}

fn verbose_from_env() -> bool {
    std::env::var("PETUNIA_VERBOSE").is_ok_and(|v| switched_on(&v))
}

/// Anything but empty, `0`, `false` or `no`, so `PETUNIA_VERBOSE=0` reads as
/// off rather than as set.
fn switched_on(value: &str) -> bool {
    !matches!(value.trim().to_ascii_lowercase().as_str(), "" | "0" | "false" | "no")
}

/// The only stderr write in the binary.
///
/// The assertion is what holds every message to the shape. A note or status
/// line that opens in lower case fails the CLI tests, which run the debug
/// build, rather than reaching a user.
fn say(message: &str) {
    debug_assert!(
        well_formed(message),
        "a message must open with a capital letter, a digit, a quote or a backtick: \
         {message:?}"
    );
    eprintln!("[petunia] {message}");
}

/// A capital letter, or a digit or quoted token, which have no case to get
/// wrong.
fn well_formed(message: &str) -> bool {
    message
        .chars()
        .next()
        .is_some_and(|c| c.is_uppercase() || c.is_ascii_digit() || matches!(c, '`' | '"'))
}

/// A failure. Always shown.
pub fn error(message: &str) {
    say(message);
}

/// Output a flag asked for, such as `validate --explain`. Always shown, since
/// passing the flag is the opt-in.
pub fn explicit(message: &str) {
    say(message);
}

/// What a command is doing or has done. Hidden by `--quiet`.
pub fn status(message: &str) {
    if verbosity() >= Verbosity::Normal {
        say(message);
    }
}

/// Something the binary itself did instead of what was asked, such as falling
/// back to a built-in font. Shown like a material note.
///
/// Only the viewer has anything of the kind to say, so it is built with it.
#[cfg(feature = "viewer")]
pub fn material(message: &str) {
    note(&Note::material(message));
}

/// One note from a library. A material note is hidden only by `--quiet`, and a
/// minor one is shown only with `--verbose`.
pub fn note(note: &Note) {
    let shown = match note.impact {
        Impact::Material => verbosity() >= Verbosity::Normal,
        Impact::Minor => verbosity() >= Verbosity::Verbose,
    };
    if shown {
        say(&note.message);
    }
}

/// Every note in `notes`, in order.
pub fn notes(notes: &[Note]) {
    for n in notes {
        note(n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shape_accepts_what_the_style_allows() {
        for ok in [
            "Dropping 2 label groups",
            "104 entries",
            "`.ozx` is read-only here",
            "\"macro\" was skipped",
        ] {
            assert!(well_formed(ok), "{ok}");
        }
        for bad in ["dropping 2 label groups", "", " Leading space", "- dash"] {
            assert!(!well_formed(bad), "{bad:?}");
        }
    }

    /// The parse alone. The variable itself is process-wide state that the
    /// test harness shares between threads.
    #[test]
    fn a_zero_or_false_env_value_reads_as_off() {
        for off in ["", "0", "false", "No", " FALSE "] {
            assert!(!switched_on(off), "{off:?} should read as off");
        }
        for on in ["1", "true", "yes", "on"] {
            assert!(switched_on(on), "{on:?} should read as on");
        }
    }
}
