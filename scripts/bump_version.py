"""Semantic Versioning check and automated bump tool (stdlib only).

Keeps three sources of truth synchronized:
  1. pyproject.toml -> [project].version
  2. src/autoloop/__init__.py -> __version__
  3. CHANGELOG.md -> latest released ## [X.Y.Z] heading
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
import tomllib
from pathlib import Path
from typing import Literal

SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
INIT_VERSION_RE = re.compile(r'^(__version__\s*=\s*")([^"]+)(")', re.MULTILINE)
PYPROJECT_VERSION_RE = re.compile(r'^(version\s*=\s*")([^"]+)(")', re.MULTILINE)
CHANGELOG_UNRELEASED_RE = re.compile(r"^## \[Unreleased\]\s*$", re.MULTILINE)
CHANGELOG_RELEASE_RE = re.compile(
    r"^## \[(\d+\.\d+\.\d+)\](?:\s*-\s*\d{4}-\d{2}-\d{2})?\s*$",
    re.MULTILINE,
)


def parse_semver(version: str) -> tuple[int, int, int]:
    """Parse strict MAJOR.MINOR.PATCH string into an integer tuple."""
    match = SEMVER_RE.match(version.strip())
    if not match:
        raise ValueError(f"Invalid SemVer string '{version}'. Expected MAJOR.MINOR.PATCH.")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def bump_semver(current: str, part: Literal["major", "minor", "patch"]) -> str:
    """Increment the requested SemVer component."""
    major, minor, patch = parse_semver(current)
    if part == "major":
        return f"{major + 1}.0.0"
    if part == "minor":
        return f"{major}.{minor + 1}.0"
    if part == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise ValueError(f"Unsupported bump part '{part}'. Expected major, minor, or patch.")


def read_pyproject_version(pyproject_path: Path) -> str:
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    version = data.get("project", {}).get("version")
    if not isinstance(version, str):
        raise ValueError(f"Missing [project].version in {pyproject_path}")
    parse_semver(version)
    return version


def read_init_version(init_path: Path) -> str:
    text = init_path.read_text(encoding="utf-8")
    match = INIT_VERSION_RE.search(text)
    if not match:
        raise ValueError(f"Missing __version__ assignment in {init_path}")
    version = match.group(2)
    parse_semver(version)
    return version


def read_latest_changelog_version(changelog_path: Path) -> str:
    text = changelog_path.read_text(encoding="utf-8")
    unreleased = CHANGELOG_UNRELEASED_RE.search(text)
    search_space = text[unreleased.end() :] if unreleased else text
    match = CHANGELOG_RELEASE_RE.search(search_space)
    if not match:
        raise ValueError(f"No released SemVer heading '## [X.Y.Z]' found in {changelog_path}")
    version = match.group(1)
    parse_semver(version)
    return version


def check_version_sync(root_dir: Path) -> tuple[bool, dict[str, str]]:
    """Check whether pyproject.toml, __init__.py, and CHANGELOG.md agree on version."""
    versions = {
        "pyproject.toml": read_pyproject_version(root_dir / "pyproject.toml"),
        "src/autoloop/__init__.py": read_init_version(root_dir / "src/autoloop/__init__.py"),
        "CHANGELOG.md": read_latest_changelog_version(root_dir / "CHANGELOG.md"),
    }
    synced = len(set(versions.values())) == 1
    return synced, versions


def promote_changelog(text: str, new_version: str, release_date: str) -> str:
    """Promote contents under ## [Unreleased] into a new ## [new_version] - release_date block."""
    parse_semver(new_version)
    if re.search(rf"^## \[{re.escape(new_version)}\]", text, re.MULTILINE):
        raise ValueError(f"Version [{new_version}] already exists in CHANGELOG.md")

    unreleased_match = CHANGELOG_UNRELEASED_RE.search(text)
    if not unreleased_match:
        raise ValueError("CHANGELOG.md is missing '## [Unreleased]' section")

    after_unreleased = text[unreleased_match.end() :]
    next_heading = CHANGELOG_RELEASE_RE.search(after_unreleased)
    if next_heading:
        unreleased_body = after_unreleased[: next_heading.start()].strip()
        remainder = after_unreleased[next_heading.start() :]
    else:
        unreleased_body = after_unreleased.strip()
        remainder = ""

    # Strip placeholder HTML comments when checking if real entries exist.
    cleaned_body = re.sub(r"<!--.*?-->", "", unreleased_body, flags=re.DOTALL).strip()
    release_body = cleaned_body if cleaned_body else f"- Release {new_version}."

    reset_comment = (
        "<!-- Add upcoming changes under Added / Changed / Deprecated / Removed / "
        "Fixed / Security -->"
    )
    prefix = text[: unreleased_match.start()]
    rebuilt = (
        f"{prefix}## [Unreleased]\n\n"
        f"{reset_comment}\n\n"
        f"## [{new_version}] - {release_date}\n\n"
        f"{release_body}\n\n"
        f"{remainder}"
    )
    return rebuilt.rstrip() + "\n"


def bump_project_version(
    root_dir: Path,
    part: Literal["major", "minor", "patch"],
    dry_run: bool = True,
    release_date: str | None = None,
) -> dict[str, str]:
    """Validate version sync, compute next SemVer, and optionally update all 3 files."""
    synced, versions = check_version_sync(root_dir)
    if not synced:
        raise ValueError(f"Versions are out of sync before bump: {versions}")

    current = versions["pyproject.toml"]
    new_version = bump_semver(current, part)
    date_str = release_date or dt.date.today().isoformat()

    pyproject_path = root_dir / "pyproject.toml"
    init_path = root_dir / "src/autoloop/__init__.py"
    changelog_path = root_dir / "CHANGELOG.md"

    new_pyproject, n_py = PYPROJECT_VERSION_RE.subn(
        rf"\g<1>{new_version}\g<3>",
        pyproject_path.read_text(encoding="utf-8"),
        count=1,
    )
    if n_py != 1:
        raise ValueError(f"Failed to update version in {pyproject_path}")

    new_init, n_init = INIT_VERSION_RE.subn(
        rf"\g<1>{new_version}\g<3>",
        init_path.read_text(encoding="utf-8"),
        count=1,
    )
    if n_init != 1:
        raise ValueError(f"Failed to update __version__ in {init_path}")

    new_changelog = promote_changelog(
        changelog_path.read_text(encoding="utf-8"),
        new_version=new_version,
        release_date=date_str,
    )

    if not dry_run:
        pyproject_path.write_text(new_pyproject, encoding="utf-8")
        init_path.write_text(new_init, encoding="utf-8")
        changelog_path.write_text(new_changelog, encoding="utf-8")

    return {
        "previous_version": current,
        "new_version": new_version,
        "release_date": date_str,
        "mode": "dry-run" if dry_run else "applied",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check or bump AutoLoop SemVer.")
    parser.add_argument(
        "part",
        nargs="?",
        choices=["major", "minor", "patch"],
        help="SemVer component to bump.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify pyproject.toml, __init__.py, and CHANGELOG.md match.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="Repository root directory.",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Release date (YYYY-MM-DD). Defaults to today.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run", action="store_true", help="Preview changes only (default)."
    )
    mode_group.add_argument("--apply", action="store_true", help="Write changes to disk.")

    args = parser.parse_args(argv)
    if args.check:
        synced, versions = check_version_sync(args.root)
        for src, ver in versions.items():
            print(f"{src}: {ver}")
        if synced:
            print("OK: All version sources are synchronized.")
            return 0
        print("ERROR: Version mismatch detected!", file=sys.stderr)
        return 1

    if args.part is None:
        parser.error("Provide --check or a bump part (major | minor | patch).")

    dry_run = not args.apply
    result = bump_project_version(
        root_dir=args.root,
        part=args.part,
        dry_run=dry_run,
        release_date=args.date,
    )
    print(
        f"[{result['mode'].upper()}] {result['previous_version']} -> "
        f"{result['new_version']} ({result['release_date']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
