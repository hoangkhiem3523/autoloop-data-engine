# AutoLoop Data Engine — Workspace Rules

These rules apply to all work inside `d:\Dev\Playground\autoloop-data-engine`.

1. **Public Data Only & Zero-Leak Policy:** Only use public datasets (`KITTI Tracking`, `nuScenes v1.0-mini`, vetted public SEA motorbike datasets). Never commit datasets, images, `.bin`, `.onnx`, model weights, secrets, or `logs/` to Git. Never copy or reference proprietary company data or code.
2. **Locked Sequence Split Invariant:** Never modify `configs/dataset.yaml` `sequence_split` (`train_pool`, `val`, `golden_test`) after baseline evaluation starts. Never route `val` or `golden_test` sequences into active learning mining, Review Gate triage, Decision Agent auto-triage, or training replay.
3. **Decision Agent Protocol:** For architectural trade-offs, config/threshold tuning, QC calibration, or release-gate changes, activate the `autoloop-decider` skill (`.agents/skills/autoloop-decider/SKILL.md`) and run a Proposer (`tech-lead-decider`) vs. Adversarial Critic (`adversarial-critic`) check before applying changes. Record accepted decisions in `DECISIONS.md`.
4. **UI Visual Standard:** All Control Tower views in `src/autoloop/ui/` must strictly follow `DESIGN.md` (Industrial Technical Light: `#FAFAFA`, `#FFFFFF`, `1px solid #E4E4E0`, `#0F52BA` accent, `IBM Plex Mono`; `#09090B` reserved strictly for the camera/LiDAR canvas).
5. **Release & Verification Hygiene:** Keep version synchronized via `uv run python scripts/bump_version.py --check`. Before committing, verify `uv run ruff check src tests scripts`, `uv run pytest -v`, and inspect `git status --short`. Never `git push` unless explicitly requested by the user.
6. **New-Session Context Hygiene:** Before editing documentation, architecture, or roadmaps in a new chat session, inspect `README.md`, `EXPERIMENTS.md`, `DECISIONS.md`, `docs/logs/dev_log.md`, and `git log -n 5 --oneline` (plus Graphify `graph_stats` / `recall`) to avoid reverting or duplicating completed Stage 1 / 1.1 / 2 work.
