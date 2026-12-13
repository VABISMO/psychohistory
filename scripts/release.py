#!/usr/bin/env python3
"""Bump the project version everywhere it is recorded, in one step.

The number lives in five places — the backend package, the frontend
package, the CLI's pyproject, the CLI's own package and the changelog —
and they must agree: a backend reporting 1.1.0 while the CLI reports 1.0.0
is the sort of drift a reader notices at once. Editing them by hand invites
exactly that mistake, so this rewrites all of them together and fails if
any one of them cannot be found.

Usage:
    python scripts/release.py patch              # 1.0.0 -> 1.0.1
    python scripts/release.py minor -m "Add the console client"
    python scripts/release.py 2.0.0              # explicit version
    python scripts/release.py patch --dry-run    # show what would change
    python scripts/release.py minor --test --commit --tag --push
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BACKEND_INIT = ROOT / "backend" / "psychohistory" / "__init__.py"
CLI_INIT = ROOT / "cli" / "src" / "psychohistory_cli" / "__init__.py"
CLI_PYPROJECT = ROOT / "cli" / "pyproject.toml"
PACKAGE_JSON = ROOT / "frontend" / "package.json"
PACKAGE_LOCK = ROOT / "frontend" / "package-lock.json"
PAPER_PAGE = ROOT / "frontend" / "src" / "app" / "paper" / "page.tsx"
CHANGELOG = ROOT / "CHANGELOG.md"

SEMVER = re.compile(r"^\d+\.\d+\.\d+$")


def current_version() -> str:
    """Read the version from the backend package, the single source of truth."""
    match = re.search(r'^__version__ = "([^"]+)"', BACKEND_INIT.read_text(), re.M)
    if not match:
        sys.exit(f"error: no __version__ found in {BACKEND_INIT.relative_to(ROOT)}")
    return match.group(1)


def resolve(current: str, spec: str) -> str:
    if SEMVER.fullmatch(spec):
        return spec
    if spec not in ("major", "minor", "patch"):
        sys.exit(f"error: {spec!r} is not a version or one of major, minor, patch")
    major, minor, patch = (int(part) for part in current.split("."))
    if spec == "major":
        return f"{major + 1}.0.0"
    if spec == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def replace_once(path: Path, pattern: str, replacement: str) -> str:
    """Substitute a single occurrence, refusing to continue if it is missing."""
    text = path.read_text()
    new, applied = re.subn(pattern, replacement, text, count=1, flags=re.M)
    if applied != 1:
        sys.exit(f"error: pattern not found in {path.relative_to(ROOT)}")
    return new


def bump_json(path: Path, version: str) -> str:
    """Rewrite a JSON document's own version, leaving dependency versions alone."""
    data = json.loads(path.read_text())
    data["version"] = version
    if isinstance(data.get("packages"), dict) and "" in data["packages"]:
        data["packages"][""]["version"] = version
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def build_changelog(version: str, bullets: list[str]) -> str:
    """Insert a new release section at the top of the changelog."""
    text = CHANGELOG.read_text()
    if f"## [{version}]" in text:
        return text  # already recorded
    entries = "\n".join(f"- {bullet}" for bullet in bullets)
    section = (
        f"## [{version}] - {date.today().isoformat()}\n\n"
        f"### Changed\n\n{entries}\n\n"
    )
    match = re.search(r"^## \[", text, re.M)
    if not match:
        sys.exit("error: no release heading found in CHANGELOG.md")
    return text[: match.start()] + section + text[match.start():]


def plan(version: str, bullets: list[str]) -> list[tuple[Path, str]]:
    """Return the new contents of every file that records the version."""
    return [
        (BACKEND_INIT, replace_once(BACKEND_INIT, r'^__version__ = "[^"]+"',
                                    f'__version__ = "{version}"')),
        (CLI_INIT, replace_once(CLI_INIT, r'^__version__ = "[^"]+"',
                                f'__version__ = "{version}"')),
        (CLI_PYPROJECT, replace_once(CLI_PYPROJECT, r'^version = "[^"]+"',
                                     f'version = "{version}"')),
        (PACKAGE_JSON, bump_json(PACKAGE_JSON, version)),
        (PACKAGE_LOCK, bump_json(PACKAGE_LOCK, version)),
        # The whitepaper only states major.minor, so it moves on minor bumps.
        (PAPER_PAGE, replace_once(PAPER_PAGE, r"Version \d+\.\d+",
                                  f"Version {'.'.join(version.split('.')[:2])}")),
        (CHANGELOG, build_changelog(version, bullets)),
    ]


def run_tests() -> bool:
    """Run the backend suite file by file and the CLI suite with pytest."""
    ok = True
    venv = ROOT / "backend" / "venv" / "bin" / "python"
    py = str(venv) if venv.exists() else sys.executable

    print("backend tests")
    for test in sorted((ROOT / "backend" / "tests").glob("test_*.py")):
        rel = test.relative_to(ROOT)
        print(f"  {rel}")
        if subprocess.run([py, str(test)], cwd=ROOT / "backend").returncode != 0:
            print(f"  FAILED {rel}")
            ok = False

    print("cli tests")
    if subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"],
                      cwd=ROOT / "cli").returncode != 0:
        ok = False
    return ok


def git(*args: str) -> None:
    subprocess.run(["git", *args], cwd=ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Bump the project version everywhere.")
    parser.add_argument("version", help="major, minor, patch or an explicit X.Y.Z")
    parser.add_argument("-m", "--message", action="append", default=[],
                        metavar="TEXT", help="changelog bullet (repeatable)")
    parser.add_argument("--dry-run", action="store_true",
                        help="show what would change without writing")
    parser.add_argument("--test", action="store_true", help="run the test suites")
    parser.add_argument("--commit", action="store_true", help="git commit the change")
    parser.add_argument("--tag", action="store_true", help="create the annotated tag")
    parser.add_argument("--push", action="store_true", help="push commit and tag")
    args = parser.parse_args()

    current = current_version()
    version = resolve(current, args.version)
    if version == current:
        sys.exit(f"error: already at {current}")

    bullets = args.message or ["Update the project version."]
    updates = plan(version, bullets)

    print(f"{current} -> {version}")
    for path, _ in updates:
        print(f"  {path.relative_to(ROOT)}")

    if args.dry_run:
        for path, new in updates:
            old = path.read_text()
            if new == old:
                continue
            print(f"\n--- {path.relative_to(ROOT)}")
            for line in difflib.unified_diff(old.splitlines(), new.splitlines(),
                                             lineterm="", n=0):
                if line.startswith(("+++", "---", "@@")):
                    continue
                print(line)
        return 0

    for path, new in updates:
        path.write_text(new)
    print("written")

    if args.test and not run_tests():
        sys.exit("error: tests failed; the bump is on disk but not committed")
    if args.commit:
        git("add", "-A")
        git("commit", "-m", f"release: v{version}")
    if args.tag:
        git("tag", "-a", f"v{version}", "-m", f"v{version}")
    if args.push:
        git("push")
        git("push", "--tags")

    print(f"v{version} ready"
          + (" — the publish workflow runs on the tag push" if args.tag else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
