## Summary
<!-- Concise description of what changed and why. -->

## Type of Change
- [ ] `feat` (new feature)
- [ ] `fix` (bug fix)
- [ ] `perf` (performance / token / CU optimization)
- [ ] `refactor` (internal code improvement)
- [ ] `test` (tests only)
- [ ] `docs` / `chore`

## Verification Commands & Output
```text
uv run ruff check src tests scripts
uv run pytest -v
uv run python scripts/bump_version.py --check
```

## Reproducibility & Documentation
- [ ] Linked `RunManifest` ID(s) or `EXPERIMENTS.md` row(s) if metrics changed
- [ ] Added ADR in `DECISIONS.md` if architecture, dataset, or thresholds changed
- [ ] Updated `CHANGELOG.md` under `## [Unreleased]`

## Zero-Leak Checklist
- [ ] No proprietary data, internal URLs, secrets, or `.env` files included
- [ ] No datasets, model weights, or runtime logs (`logs/runs/`, `logs/manifests/`) staged
- [ ] Sequence-level split (`13 / 4 / 4`) remains strictly disjoint
