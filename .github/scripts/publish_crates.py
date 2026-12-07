#!/usr/bin/env python3
"""Publish the workspace's crates to crates.io in dependency order.

Without --execute this only plans: it lists the crates in the order they would go up, says which
are already on crates.io at this version and which names are new, and estimates how long
crates.io's publish limits make the run. --cargo-dry-run then hands the crates that are not up
yet to `cargo publish --dry-run`, which packages and builds each one as crates.io would see it.

With --execute it publishes every crate that is not up yet, one at a time. A version that is
already there is skipped, so a run that stopped part way is resumed by starting it again. When
crates.io answers that too many crates went up too quickly, the run waits until the time the
answer names and tries again.

The order comes from `cargo metadata`: a crate goes up after every workspace crate it depends on,
dev-dependencies included when they carry a version, since crates.io must already know those.

Run it from the workspace root. It needs Python 3.8 or later and nothing outside the standard
library.
"""

import argparse
import email.utils
import http.client
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

INDEX = "https://index.crates.io"
USER_AGENT = "petunia-release (https://github.com/ymvk/petunia)"

# crates.io's publish limits, from its rate limiter's defaults: a burst of 5 new crate names,
# then one every 10 minutes; a burst of 30 new versions of existing crates, then one a minute.
NEW_BURST, NEW_EVERY = 5, 600
UPDATE_BURST, UPDATE_EVERY = 30, 60

# How long to wait for a rate limit when crates.io does not say, and the most to wait at once.
DEFAULT_WAIT, MAX_WAIT = 600, 3600


def cargo_metadata():
    out = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--no-deps", "--locked"],
        check=True,
        stdout=subprocess.PIPE,
    ).stdout
    return json.loads(out)


def publishable(package):
    """True unless the manifest says `publish = false` or names only other registries."""
    publish = package.get("publish")
    return publish is None or "crates-io" in publish


def publish_order(metadata):
    """The publishable workspace crates, each after every workspace crate it needs on crates.io."""
    members = set(metadata["workspace_members"])
    packages = {p["name"]: p for p in metadata["packages"] if p["id"] in members}
    crates = {name: p for name, p in packages.items() if publishable(p)}

    needs = {name: set() for name in crates}
    problems = []
    for name, package in crates.items():
        for dep in package["dependencies"]:
            if dep["name"] not in packages or dep.get("source") is not None:
                continue
            # A dev-dependency named only by path is dropped from the published manifest.
            if dep["kind"] == "dev" and dep["req"] == "*":
                continue
            if dep["name"] not in crates:
                problems.append(f"{name} depends on {dep['name']}, which is not published")
                continue
            if dep["name"] != name:
                needs[name].add(dep["name"])
    if problems:
        raise SystemExit("cannot publish:\n  " + "\n  ".join(problems))

    order, ready = [], sorted(n for n, d in needs.items() if not d)
    remaining = {n: set(d) for n, d in needs.items() if d}
    while ready:
        name = ready.pop(0)
        order.append(name)
        for other in sorted(remaining):
            remaining[other].discard(name)
            if not remaining[other]:
                del remaining[other]
                ready.append(other)
        ready.sort()
    if remaining:
        cycle = ", ".join(f"{n} (needs {', '.join(sorted(d))})" for n, d in sorted(remaining.items()))
        raise SystemExit(f"the workspace's dependencies form a cycle: {cycle}")
    return [crates[n] for n in order]


def index_path(name):
    name = name.lower()
    if len(name) <= 2:
        return f"{len(name)}/{name}"
    if len(name) == 3:
        return f"3/{name[0]}/{name}"
    return f"{name[:2]}/{name[2:4]}/{name}"


def published_versions(name):
    """The versions of `name` on crates.io, or None if the name is not taken."""
    url = f"{INDEX}/{index_path(name)}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                lines = response.read().decode().splitlines()
            return {json.loads(line)["vers"] for line in lines if line.strip()}
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if attempt == 3:
                raise
        except (http.client.HTTPException, OSError):
            if attempt == 3:
                raise
        time.sleep(2**attempt)
    return None


def plan(crates, version_override=None):
    rows = []
    for package in crates:
        version = version_override or package["version"]
        versions = published_versions(package["name"])
        if versions is None:
            state = "new"
        elif version in versions:
            state = "up"
        else:
            state = "update"
        rows.append((package["name"], version, state))
    return rows


def estimate(rows):
    """Seconds the publish limits add to a run that starts with full allowances."""
    new = sum(1 for _, _, s in rows if s == "new")
    updates = sum(1 for _, _, s in rows if s == "update")
    return max(0, new - NEW_BURST) * NEW_EVERY, max(0, updates - UPDATE_BURST) * UPDATE_EVERY


def show_plan(rows):
    width = max(len(name) for name, _, _ in rows)
    labels = {"new": "new name", "update": "new version", "up": "already on crates.io"}
    for i, (name, version, state) in enumerate(rows, 1):
        print(f"  {i:>2}  {name:<{width}}  {version:<10}  {labels[state]}")
    new = sum(1 for _, _, s in rows if s == "new")
    updates = sum(1 for _, _, s in rows if s == "update")
    up = sum(1 for _, _, s in rows if s == "up")
    print(f"to publish: {new} new crate names, {updates} new versions of existing crates; already up: {up}")
    wait_new, wait_updates = estimate(rows)
    wait = max(wait_new, wait_updates)
    if wait:
        print(
            f"crates.io's publish limits add about {wait // 3600} h {wait % 3600 // 60:02d} min "
            f"(after {NEW_BURST} new names, one every {NEW_EVERY // 60} min; after "
            f"{UPDATE_BURST} new versions, one every {UPDATE_EVERY // 60} min)"
        )


def run_streamed(cmd):
    """Run `cmd`, echoing its output as it comes, and return its exit code and output."""
    print("+ " + " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    captured = []
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        captured.append(line)
    return proc.wait(), "".join(captured)


def retry_after(output):
    """Seconds to wait before trying again, from crates.io's rate-limit message."""
    match = re.search(r"try again after (.+? (?:GMT|UTC))", output)
    if match:
        try:
            when = email.utils.parsedate_to_datetime(match.group(1))
            seconds = (when - datetime.now(timezone.utc)).total_seconds() + 15
            return int(min(max(seconds, 30), MAX_WAIT))
        except (TypeError, ValueError):
            pass
    return DEFAULT_WAIT


def rate_limited(output):
    """True when crates.io refused the upload for its publish limits, not for the crate."""
    text = output.lower()
    return "status 429" in text or "too many requests" in text or (
        "too many" in text and "short period of time" in text
    )


def already_up(output):
    text = output.lower()
    return "already exists" in text or "already uploaded" in text


def execute(rows, no_verify, max_attempts):
    pending = [(name, version) for name, version, state in rows if state != "up"]
    published = 0
    for i, (name, version) in enumerate(pending, 1):
        print(f"\n[{i}/{len(pending)}] {name} {version}", flush=True)
        cmd = ["cargo", "publish", "--locked", "-p", name]
        if no_verify:
            cmd.append("--no-verify")
        for attempt in range(1, max_attempts + 1):
            code, output = run_streamed(cmd)
            if code == 0:
                published += 1
                break
            if already_up(output):
                print(f"{name} {version} is already on crates.io; going on", flush=True)
                break
            if rate_limited(output):
                wait = retry_after(output)
                print(f"rate limited (attempt {attempt}); waiting {wait} s", flush=True)
                time.sleep(wait)
                continue
            raise SystemExit(f"publishing {name} {version} failed; start the run again to resume")
        else:
            raise SystemExit(f"{name} {version} was still rate limited after {max_attempts} tries")
    print(f"\ndone: {published} published, {len(pending) - published} found already up")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--execute", action="store_true", help="publish; without it, only plan")
    parser.add_argument(
        "--cargo-dry-run",
        action="store_true",
        help="after planning, run `cargo publish --dry-run` over the crates not up yet",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="with --execute, skip cargo's build of each package before upload",
    )
    parser.add_argument(
        "--as-version",
        metavar="VERSION",
        help="plan as if every crate had this version (planning only)",
    )
    parser.add_argument("--max-attempts", type=int, default=60, help="tries per crate (default 60)")
    args = parser.parse_args()
    if args.execute and args.as_version:
        parser.error("--as-version only plans; it cannot be used with --execute")

    crates = publish_order(cargo_metadata())
    versions = {p["version"] for p in crates}
    print(f"crates.io publish plan, {len(crates)} crates at {args.as_version or ', '.join(sorted(versions))}")
    rows = plan(crates, args.as_version)
    show_plan(rows)

    if args.cargo_dry_run:
        pending = [name for name, _, state in rows if state != "up"]
        if pending:
            cmd = ["cargo", "publish", "--dry-run", "--locked", "--workspace"]
            for name, _, state in rows:
                if state == "up":
                    cmd += ["--exclude", name]
            code, _ = run_streamed(cmd)
            if code != 0:
                raise SystemExit("cargo publish --dry-run failed")
        else:
            print("nothing to dry-run: every crate is already up")

    if not args.execute:
        print("plan only: nothing was published")
        return
    execute(rows, args.no_verify, args.max_attempts)


if __name__ == "__main__":
    main()
