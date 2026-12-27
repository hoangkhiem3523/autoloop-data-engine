"""Unit tests for SemVer sync tooling, changelog promotion, and CLI version output."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

import autoloop
from autoloop.cli import app

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "bump_version.py"


def _load_bump_module():
    spec = importlib.util.spec_from_file_location("bump_version", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_repo_version_sync() -> None:
    mod = _load_bump_module()
    synced, versions = mod.check_version_sync(Path("."))
    assert synced, f"Version mismatch: {versions}"
    assert set(versions.values()) == {autoloop.__version__}
    assert mod.parse_semver(autoloop.__version__) >= (0, 2, 0)


def test_bump_semver_rules() -> None:
    mod = _load_bump_module()
    assert mod.bump_semver("0.1.0", "patch") == "0.1.1"
    assert mod.bump_semver("0.1.5", "minor") == "0.2.0"
    assert mod.bump_semver("0.2.5", "major") == "1.0.0"

    with pytest.raises(ValueError, match="Invalid SemVer"):
        mod.parse_semver("v0.1.0")
    with pytest.raises(ValueError, match="Invalid SemVer"):
        mod.parse_semver("0.1")


def test_bump_project_version_dry_run_and_apply(tmp_path: Path) -> None:
    mod = _load_bump_module()
    current = autoloop.__version__
    expected_next = mod.bump_semver(current, "minor")
    # Mirror the 3 versioned files into tmp_path
    shutil.copy("pyproject.toml", tmp_path / "pyproject.toml")
    init_dst = tmp_path / "src" / "autoloop" / "__init__.py"
    init_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy("src/autoloop/__init__.py", init_dst)
    changelog_dst = tmp_path / "CHANGELOG.md"
    shutil.copy("CHANGELOG.md", changelog_dst)

    # Dry run leaves disk untouched
    dry = mod.bump_project_version(tmp_path, "minor", dry_run=True, release_date="2026-12-28")
    assert dry["mode"] == "dry-run"
    assert dry["new_version"] == expected_next
    synced_after_dry, versions_dry = mod.check_version_sync(tmp_path)
    assert synced_after_dry and versions_dry["pyproject.toml"] == current

    # Apply updates all 3 files cleanly and keeps Unreleased on top
    applied = mod.bump_project_version(tmp_path, "minor", dry_run=False, release_date="2026-12-28")
    assert applied["mode"] == "applied"
    synced_after, versions_after = mod.check_version_sync(tmp_path)
    assert synced_after
    assert set(versions_after.values()) == {expected_next}

    changelog_text = changelog_dst.read_text(encoding="utf-8")
    assert "## [Unreleased]" in changelog_text
    assert f"## [{expected_next}] - 2026-12-28" in changelog_text
    assert changelog_text.index("## [Unreleased]") < changelog_text.index(f"## [{expected_next}]")

    # Duplicate release heading must fail
    with pytest.raises(ValueError, match="already exists"):
        mod.promote_changelog(changelog_text, expected_next, "2026-12-29")


def test_cli_version_flags_and_subcommand() -> None:
    runner = CliRunner()

    res_long = runner.invoke(app, ["--version"])
    assert res_long.exit_code == 0, res_long.output
    assert f"v{autoloop.__version__}" in res_long.output

    res_short = runner.invoke(app, ["-V"])
    assert res_short.exit_code == 0, res_short.output
    assert f"v{autoloop.__version__}" in res_short.output

    res_cmd = runner.invoke(app, ["version"])
    assert res_cmd.exit_code == 0, res_cmd.output
    assert f"v{autoloop.__version__}" in res_cmd.output
    assert "git_sha:" in res_cmd.output

    res_json = runner.invoke(app, ["version", "--json"])
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.output)
    assert data["version"] == autoloop.__version__
    assert "git_sha" in data
    assert data["config_bundle_sha256"] and len(data["config_bundle_sha256"]) == 64
