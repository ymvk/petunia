// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! `petunia validate <path>`, which checks an OME-Zarr document or store
//! against the specification and says so in the shape the specification's own
//! conformance runner expects.
//!
//! # Why the output looks like this
//!
//! `ome/ngff-spec` ships a conformance runner that drives *other people's*
//! validators. It calls a program with a path as its final argument and reads
//! one JSON object from stdout.
//!
//! ```text
//! {"valid": true}
//! {"valid": false, "message": "error at /axes/1/name: duplicate `x`"}
//! ```
//!
//! It calls that program a "dingus". Matching the contract means petunia's
//! conformance can be checked by someone who does not trust petunia.
//!
//! ```sh
//! python3 ./conformance/ome_zarr_conformance.py attributes -- petunia validate --schema-only
//! python3 ./conformance/ome_zarr_conformance.py zarr       -- petunia validate --schema-only
//! ```
//!
//! The alternative (petunia asserting its own conformance in its own test
//! suite) is the thing a specification's test corpus exists to replace.
//!
//! # Sound by default, the schema's verdict on request
//!
//! The specification's own question is whether a document satisfies its
//! schema. JSON Schema cannot compare the length of a `scale` to the number of
//! axes beside it, or see that a `datasets[].path` names no array, so the
//! specification ships documents with both faults as **valid**. A store like
//! that cannot be read, and calling it valid would mislead anyone about to
//! rely on it.
//!
//! So by default `valid` is false for any finding that makes the document
//! unusable, whether the schema can express it or not. `--schema-only` narrows
//! the verdict to the schema's question, which is the one a conformance run
//! asks, because rejecting a document the specification calls valid is the
//! failure it counts. The other findings stay in the message either way.
//!
//! Input holding no OME-Zarr document petunia reads, such as a plain Zarr store
//! or an empty directory, is not valid by default. The exit status says the
//! same as `valid`, so a script can branch on it. `--schema-only` keeps both at
//! what the runner expects, which is `valid` true for a document of a kind
//! petunia does not model and an exit status of 0 every time.
//!
//! # A document, or a store
//!
//! A JSON file is one attributes document, judged alone, which is conformance
//! level 2. A directory or a `.ozx` archive is a *store*, and goes through
//! `petunia_ome_zarr::hierarchy`, which judges every group document in place
//! and then the cross-references one document cannot see, such as a
//! `datasets[].path` that resolves to no array. Those are all `Semantic`, so
//! the default verdict counts them and `--schema-only` does not. The
//! specification's own level-3 stores hold no arrays, so a conformance run
//! cannot exercise them and does not.
//!
//! # Two profiles, one of them not called `--strict`
//!
//! The specification uses "strict" for its `strict_*.schema` files, which are a
//! different schema rather than a different threshold. Each is
//! `allOf [<base schema>, <extra required fields>]`, so `--profile strict`
//! picks the schema and `--schema-only` picks which findings count. One word
//! for both would make a conformance run impossible to read.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use petunia::ome_zarr::hierarchy::{judge_document, judge_store, ome_block};
use petunia::ome_zarr::metadata::NgffVersion;
use petunia::ome_zarr::model::{Diagnostic, Profile, Report, Severity};
use serde_json::Value;

#[derive(clap::Args, Debug)]
pub struct ValidateArgs {
    /// A JSON attributes document, or an OME-Zarr store as a directory or a
    /// `.ozx` archive.
    ///
    /// A store is judged at conformance level 3, meaning every group document
    /// plus the cross-references a single document cannot see. A JSON file is
    /// level 2.
    input: PathBuf,

    /// Judge against the schema alone, as the specification's own verdict does.
    ///
    /// By default a finding the schema cannot express also makes the verdict
    /// false, such as a scale with the wrong number of entries or a dataset
    /// path naming no array. This flag leaves those in the message only, which
    /// is the answer the specification's conformance runner expects.
    #[arg(long)]
    schema_only: bool,

    /// Judge against this revision instead of the one the document declares.
    /// `--version` is the older name of the same flag.
    #[arg(long = "ngff-version", alias = "version", value_name = "0.4|0.5|0.6")]
    version: Option<String>,

    /// Which schema profile to judge against.
    ///
    /// `base` is `image.schema` and its siblings. `strict` is the
    /// `strict_*.schema` variants, which are `allOf [base, extra required
    /// fields]`: `colors` on a label, `name` on a plate and on each of its
    /// acquisitions, `name` / `type` / `metadata` on a multiscales object, and
    /// a fixed axis-type vocabulary.
    ///
    /// A profile is not a severity. `--schema-only` narrows which findings
    /// count; this picks a different schema.
    #[arg(long, value_enum, default_value = "base")]
    profile: CliProfile,

    /// Print every finding, one per line, to stderr.
    ///
    /// stdout stays a single JSON object whatever this is set to, because the
    /// conformance runner parses it.
    #[arg(long)]
    explain: bool,
}

/// Mirrors [`Profile`], which cannot derive clap's `ValueEnum` from another
/// crate.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum CliProfile {
    Base,
    Strict,
}

impl From<CliProfile> for Profile {
    fn from(p: CliProfile) -> Self {
        match p {
            CliProfile::Base => Profile::Base,
            CliProfile::Strict => Profile::Strict,
        }
    }
}

/// Print the verdict on stdout and give it as the exit status too.
///
/// By default the status is a failure whenever `valid` is false, so a script
/// can branch on it. Under `--schema-only` it is a success every time, because
/// the specification's conformance runner reads the verdict from stdout and
/// counts any non-zero exit as a crash.
pub fn run(args: ValidateArgs) -> ExitCode {
    let (valid, message) = match inspect(&args) {
        Ok(Outcome::Judged(report)) => {
            if args.explain {
                for d in &report.diagnostics {
                    crate::report::explicit(&explained(d));
                }
            }
            let ok = if args.schema_only { report.is_valid() } else { report.is_sound() };
            (ok, report.summary())
        }
        // Nothing here this build reads as OME-Zarr; see `Outcome::Unjudged`.
        Ok(Outcome::Unjudged(why)) => {
            if args.explain {
                crate::report::explicit(&why);
            }
            (args.schema_only, why)
        }
        // A file that cannot be read or parsed is a verdict, not a crash, so it
        // is reported in the same shape as any other rejection.
        Err(why) => (false, why),
    };
    emit(valid, &message);
    if valid || args.schema_only { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

/// One diagnostic as an `--explain` line, leading with its severity.
///
/// `Diagnostic`'s own `Display` stays lower case because it is chained into
/// error messages and into the JSON summary. The capital belongs to this line.
fn explained(d: &Diagnostic) -> String {
    let level = match d.severity {
        Severity::Error => "Error",
        Severity::Semantic => "Semantic",
        Severity::Warning => "Warning",
    };
    let at = if d.pointer.is_empty() { "the document root" } else { d.pointer.as_str() };
    format!("{level} at {at}: {} [{}]", d.message, d.rule)
}

/// What [`inspect`] found.
enum Outcome {
    Judged(Report),
    /// Nothing in the input is an OME-Zarr document this build reads, such as
    /// a plain Zarr store, a JSON file with no OME attributes, or a document of
    /// a kind petunia does not model.
    ///
    /// Not valid by default, since nothing was confirmed. Under
    /// `--schema-only` it is reported as valid, because a document of a kind
    /// petunia does not model may be perfectly good, and rejecting one is the
    /// failure a conformance run counts. The gap still shows up there, where
    /// every *invalid* document of an unmodelled kind counts as a failure.
    Unjudged(String),
}

/// One JSON object on stdout, and nothing else on it.
fn emit(valid: bool, message: &str) {
    let mut out = serde_json::Map::new();
    out.insert("valid".into(), Value::Bool(valid));
    if !message.is_empty() {
        out.insert("message".into(), Value::String(message.to_string()));
    }
    println!("{}", Value::Object(out));
}

/// Validate whatever `input` names, returning a human-readable reason when it
/// could not be read at all.
///
/// A directory or a `.ozx` is a *store*, so it goes through the level-3 walk,
/// which judges every group in place and then the cross-references a single
/// document cannot see. Anything else is one attributes document, judged alone
/// at level 2.
fn inspect(args: &ValidateArgs) -> Result<Outcome, String> {
    let profile = Profile::from(args.profile);
    let override_version = args.version.as_deref().map(NgffVersion::parse);

    let is_store = args.input.is_dir()
        || args.input.to_string_lossy().to_ascii_lowercase().ends_with(".ozx");
    if is_store {
        let judged = judge_store(&args.input, override_version, profile)
            .map_err(|e| e.to_string())?;
        if judged.kinds.is_empty() {
            return Ok(Outcome::Unjudged(format!(
                "Not judged: no OME-Zarr document found in {} group(s)",
                judged.groups
            )));
        }
        return Ok(Outcome::Judged(judged.report));
    }

    let root = as_attributes(read_json(&args.input)?);
    let version = override_version
        .unwrap_or_else(|| petunia::ome_zarr::metadata::detect_version(&root));
    // A file with no attributes object in it at all is not judged. Naming a
    // document kind is the library's job, and a block that names none is an
    // error it reports; an empty file is not a document to have an opinion
    // about.
    let Some(ome) = ome_block(&root) else {
        return Ok(Outcome::Unjudged(
            "Not judged: the file holds no OME attributes object".to_string(),
        ));
    };

    let mut report = Report::default();
    judge_document(&ome, &version, profile, "", &mut report);
    Ok(Outcome::Judged(report))
}

/// Comment lines are stripped before parsing.
///
/// The specification's example documents carry `//` lines so they can be
/// embedded in the rendered spec, and its own harness strips them line-wise
/// before parsing. Anything needing more than that has drifted past what
/// upstream's tooling itself reads.
fn read_json(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let stripped: String = text
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .map(|l| format!("{l}\n"))
        .collect();
    serde_json::from_str(&stripped).map_err(|e| format!("{}: {e}", path.display()))
}

/// Put a bare attributes object where the parser looks for one.
///
/// Three shapes arrive and the wrapping is not uniform. A whole `zarr.json`
/// already has `attributes`, and a bare 0.5 / 0.6 object (`{"ome": ...}`) is
/// the *contents* of one and needs wrapping. A bare 0.4 object
/// (`{"multiscales": ...}`) is a whole `.zattrs` and must not be wrapped,
/// which would bury its `multiscales` one level too deep.
fn as_attributes(doc: Value) -> Value {
    if doc.get("attributes").is_some() {
        return doc;
    }
    if doc.get("ome").is_some() {
        return serde_json::json!({ "attributes": doc });
    }
    doc
}
