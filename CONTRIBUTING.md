# Contributing Guide

Thank you for contributing to **AutoLoop Data Engine**. Please follow these conventions to keep
the repository reproducible, auditable, and clean.

## Branching Strategy
- `main` must always pass CI (lint, unit tests, version sync, and synthetic smoke test).
- Feature branches: `feat/<scope>` (e.g., `feat/vlm-critic`)
- Bug fixes: `fix/<scope>` (e.g., `fix/kitti-calib-parser`)
- Experiments: `exp/<id>` (e.g., `exp/al-round-2`)
- Documentation: `docs/<scope>` (e.g., `docs/stage1-results`)

## Commit Messages (Conventional Commits)
Use `<type>(<optional-scope>): <imperative summary>`:
- `feat:` new capability or pipeline stage
- `fix:` bug fix
- `perf:` latency, memory, or token/CU optimization
- `refactor:` internal restructuring without behavior change
- `test:` unit or integration tests
- `docs:` documentation, ADRs, or changelog updates
- `chore:` tooling, CI, dependencies, or releases (`chore(release): vX.Y.Z`)

## Pre-PR Verification Checklist
Run locally before opening a pull request:

```bash
uv run ruff check src tests scripts
uv run pytest -v
uv run python scripts/bump_version.py --check
uv run autoloop demo-synthetic
```

Also ensure:
- `CHANGELOG.md` is updated under `## [Unreleased]` for any user-facing change.
- `DECISIONS.md` records a new ADR for any architectural, threshold, or dataset change.
- `EXPERIMENTS.md` only contains verified numbers linked to a real `logs/manifests/<run_id>.json`.
- Zero-leak check passes: no proprietary data, datasets, weights, `.env`, or runtime logs staged.

## Semantic Versioning & Release Steps
This project uses [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html) and keeps
`pyproject.toml`, `src/autoloop/__init__.py`, and `CHANGELOG.md` synchronized via
`scripts/bump_version.py`.

1. Make sure all changes for the release are listed under `## [Unreleased]` in `CHANGELOG.md`.
2. Preview the version bump (dry-run is the default):
   ```bash
   uv run python scripts/bump_version.py minor --dry-run
   ```
3. Apply the bump (`patch` | `minor` | `major`):
   ```bash
   uv run python scripts/bump_version.py minor --apply
   ```
4. Verify sync and tests:
   ```bash
   uv run python scripts/bump_version.py --check
   uv run ruff check src tests scripts
   uv run pytest -v
   ```
5. Commit and create an annotated Git tag:
   ```bash
   git add pyproject.toml src/autoloop/__init__.py CHANGELOG.md
   git commit -m "chore(release): vX.Y.Z"
   git tag -a vX.Y.Z -m "Release vX.Y.Z"
   ```
