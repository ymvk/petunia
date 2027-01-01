// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! `petunia view` on a machine without a display.
//!
//! The command must end with an error status and a message that says what is
//! missing. It must not panic, print a backtrace or wait for a display that
//! never comes. A machine with a display opens a window instead, so the test
//! is skipped there. macOS and Windows are taken to have one.

use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

/// The longest one run may take. It ends within a second where no display is
/// reached, and the rest is for a machine that is busy.
const LIMIT: Duration = Duration::from_secs(30);

/// The variables a display is found through.
const DISPLAY_VARIABLES: [&str; 3] = ["WAYLAND_DISPLAY", "WAYLAND_SOCKET", "DISPLAY"];

/// Why this machine is taken to have a display, or `None` when it has none.
fn display() -> Option<String> {
    if cfg!(any(target_vendor = "apple", windows)) {
        return Some("this system is taken to have a display".to_owned());
    }
    DISPLAY_VARIABLES
        .into_iter()
        .find(|name| std::env::var_os(name).is_some_and(|value| !value.is_empty()))
        .map(|name| format!("{name} is set"))
}

/// Run `petunia view` on a file with only `vars` of the display's variables
/// set. Returns whether it reported success, and what it wrote to standard
/// error.
fn view(vars: &[(&str, &str)]) -> (bool, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_petunia"));
    command.args(["view", concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")]);
    command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
    for name in DISPLAY_VARIABLES {
        command.env_remove(name);
    }
    // A panic would then print where it came from as well.
    command.env("RUST_BACKTRACE", "1").envs(vars.iter().copied());

    let mut child = command.spawn().expect("start petunia");
    let mut stderr = child.stderr.take().expect("the child's standard error");
    let said = thread::spawn(move || {
        let mut said = Vec::new();
        stderr.read_to_end(&mut said).map(|_| String::from_utf8_lossy(&said).into_owned())
    });
    let end = Instant::now() + LIMIT;
    let status = loop {
        if let Some(status) = child.try_wait().expect("the child's status") {
            break status;
        }
        if Instant::now() > end {
            child.kill().expect("stop the child");
            child.wait().expect("the child's status");
            panic!("{vars:?}: still running after {LIMIT:?}");
        }
        thread::sleep(Duration::from_millis(5));
    };
    (status.success(), said.join().expect("the reading thread").expect("the child's standard error"))
}

#[test]
fn view_without_a_display_ends_with_a_message() {
    if let Some(why) = display() {
        // Written past the test harness, which hides what a passing test prints.
        let _ = writeln!(std::io::stderr(), "skipped view_without_a_display_ends_with_a_message: {why}");
        return;
    }
    // The X server's number is past those that forwarded connections take.
    let cases: [(&[(&str, &str)], &str); 6] = [
        (&[], "there is no display"),
        (&[("DISPLAY", ""), ("WAYLAND_DISPLAY", "")], "there is no display"),
        (&[("DISPLAY", ":6199")], "the display that DISPLAY names, \":6199\""),
        (&[("WAYLAND_DISPLAY", "no-such-display")], "the display that WAYLAND_DISPLAY names, \"no-such-display\""),
        (
            &[("DISPLAY", ":6199"), ("WAYLAND_DISPLAY", "no-such-display")],
            "the display that WAYLAND_DISPLAY names, \"no-such-display\"",
        ),
        // The windowing crate panics about this one.
        (&[("WAYLAND_SOCKET", "-1")], "the display that WAYLAND_SOCKET names, \"-1\""),
    ];
    for (vars, expected) in cases {
        let (success, said) = view(vars);
        // Shown with `--nocapture`.
        println!("{vars:?}: {}", said.trim_end());
        assert!(!success, "{vars:?}: reported success and said {said:?}");
        assert!(said.starts_with("[petunia] View failed: "), "{vars:?}: {said:?}");
        assert!(said.contains(expected), "{vars:?}: {said:?}");
        for unwanted in ["panicked at", "stack backtrace", "os error at"] {
            assert!(!said.contains(unwanted), "{vars:?}: {said:?} holds {unwanted:?}");
        }
        assert_eq!(said.trim_end().lines().count(), 1, "{vars:?}: more than the one message in {said:?}");
    }
}
