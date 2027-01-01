// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The failures of the viewer's start-up, as errors that say what is missing.
//!
//! A machine without a display, such as a server or a container, can run every
//! other command, so `petunia view` has to end there with a message and not
//! with a crash report. The windowing and GPU crates return an error for some
//! of what can be missing and panic for the rest, such as a keyboard library
//! that is not installed or an X server without an extension they need.
//! [`attempt`] makes one kind of failure of both.

use std::any::Any;
use std::fmt::Display;
use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;
use std::thread;

use winit::event_loop::EventLoop;

/// Whether the window system is found through the environment, as X11 and
/// Wayland are.
const DISPLAY_FROM_ENV: bool = cfg!(all(unix, not(target_vendor = "apple")));

/// The event loop, which is the viewer's connection to the display.
///
/// # Errors
///
/// A message that says there is no display, or which one could not be reached
/// and why.
pub fn event_loop() -> Result<EventLoop<()>, String> {
    attempt(EventLoop::new).map_err(|why| {
        if DISPLAY_FROM_ENV {
            no_display(named_display(|name| std::env::var(name).ok()), &why)
        } else {
            format!("could not connect to the display: {why}")
        }
    })
}

/// Run one step of the start-up, and give its error or its panic as a message.
///
/// A panic of this thread is not printed while `step` runs, because the message
/// is what the user is told. Other threads print theirs as before.
pub fn attempt<T, E: Display>(step: impl FnOnce() -> Result<T, E>) -> Result<T, String> {
    let here = thread::current().id();
    let hook = Arc::new(panic::take_hook());
    let others = Arc::clone(&hook);
    panic::set_hook(Box::new(move |info| {
        if thread::current().id() != here {
            others(info);
        }
    }));
    let done = panic::catch_unwind(AssertUnwindSafe(step));
    // The hook set above goes first, so that `hook` is the last to hold the
    // one that was there before.
    drop(panic::take_hook());
    if let Ok(hook) = Arc::try_unwrap(hook) {
        panic::set_hook(hook);
    }
    match done {
        Ok(result) => result.map_err(|e| reason(&e)),
        Err(panic) => Err(panic_message(&*panic).to_owned()),
    }
}

/// The message a panic was raised with.
fn panic_message(panic: &(dyn Any + Send)) -> &str {
    let said = match (panic.downcast_ref::<&str>(), panic.downcast_ref::<String>()) {
        (Some(said), _) => said,
        (_, Some(said)) => said.as_str(),
        _ => "it stopped without a message",
    };
    said.trim_end()
}

/// The message of an error of the windowing crate, without the source file and
/// line its system errors open with, such as `os error at linux/mod.rs:757`.
/// They name a file of the machine the program was built on.
pub fn reason(error: &impl Display) -> String {
    let message = error.to_string();
    let why = message.strip_prefix("os error at ").and_then(|rest| rest.split_once(": "));
    why.map_or(message.as_str(), |(_, why)| why).to_owned()
}

/// The variable that names the display, and its value, looked up in the order
/// the windowing crate does. An empty variable names none.
fn named_display(var: impl Fn(&str) -> Option<String>) -> Option<(&'static str, String)> {
    ["WAYLAND_DISPLAY", "WAYLAND_SOCKET", "DISPLAY"]
        .into_iter()
        .find_map(|name| var(name).filter(|value| !value.is_empty()).map(|value| (name, value)))
}

/// What to tell a user whose display could not be opened, `named` being the one
/// the environment names and `why` what the windowing crate said.
fn no_display(named: Option<(&str, String)>, why: &str) -> String {
    match named {
        None => "there is no display to open a window on, as neither DISPLAY nor WAYLAND_DISPLAY is set".to_owned(),
        Some((name, value)) => format!("could not open the display that {name} names, {value:?}: {why}"),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    fn named(vars: &[(&str, &str)]) -> Option<(&'static str, String)> {
        let vars: HashMap<_, _> = vars.iter().copied().collect();
        named_display(|name| vars.get(name).map(|&value| value.to_owned()))
    }

    #[test]
    fn a_missing_display_is_told_from_one_that_cannot_be_reached() {
        for unset in [named(&[]), named(&[("DISPLAY", ""), ("WAYLAND_DISPLAY", "")])] {
            let said = no_display(unset, "no variable is set.");
            assert!(said.contains("no display") && said.contains("neither DISPLAY nor WAYLAND_DISPLAY"), "{said}");
        }
        let said = no_display(named(&[("DISPLAY", ":99"), ("WAYLAND_DISPLAY", "")]), "the server did not answer");
        assert_eq!(said, "could not open the display that DISPLAY names, \":99\": the server did not answer");
        let both = named(&[("DISPLAY", ":0"), ("WAYLAND_DISPLAY", "wayland-9")]);
        assert_eq!(both, Some(("WAYLAND_DISPLAY", "wayland-9".to_owned())), "Wayland is tried first");
    }

    #[test]
    fn an_error_loses_its_source_location_and_no_more() {
        assert_eq!(reason(&"os error at /x/linux/mod.rs:757: no server: try again"), "no server: try again");
        assert_eq!(reason(&"Exit Failure: 1"), "Exit Failure: 1");
    }

    #[test]
    fn a_step_that_panics_fails_with_the_message_of_the_panic() {
        assert_eq!(attempt(|| Ok::<_, String>(7)), Ok(7));
        assert_eq!(attempt(|| Err::<(), _>("no adapter")), Err("no adapter".to_owned()));
        assert_eq!(attempt::<(), String>(|| panic!("no library")), Err("no library".to_owned()));
        assert_eq!(attempt::<(), String>(|| panic!("no {}\n", "surface")), Err("no surface".to_owned()));
        let silent = attempt::<(), String>(|| panic::panic_any(7u8));
        assert!(silent.is_err_and(|why| why.contains("without a message")));
    }

    /// The windowing crate panics when a thread other than the main one starts
    /// it, which stands for all it panics about.
    #[test]
    fn a_window_system_that_panics_is_an_error_of_the_run() {
        let run = thread::spawn(|| super::super::app::run(Vec::new(), 256, None, None).map_err(|e| e.to_string()));
        let said = run.join().expect("the run must return its error").expect_err("no window opens off the main thread");
        assert!(said.contains("main thread") || said.contains("no display"), "{said}");
        assert!(!said.contains("os error at"), "{said}");
    }
}
