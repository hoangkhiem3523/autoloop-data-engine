# AutoLoop Data Engine — Workspace Rules

These rules apply to all work inside `d:\Dev\Playground\autoloop-data-engine`.

1. **Public Data Only & Zero-Leak Policy:** Only use public datasets (`KITTI Tracking`, `nuScenes v1.0-mini`, vetted public SEA motorbike datasets). Never commit datasets, images, `.bin`, `.onnx`, model weights, secrets, or `logs/` to Git. Never copy or reference proprietary company data or code.
2. **Locked Sequence Split Invariant:** Never modify `configs/dataset.yaml` `sequence_split` (`train_pool`, `val`, `golden_test`) after baseline evaluation starts. Never route `val` or `golden_test` sequences into active learning mining, Review Gate triage, Decision Agent auto-triage, or training replay.
3. **Decision Agent Protocol:** For architectural trade-offs, config/threshold tuning, QC calibration, or release-gate changes, activate the `autoloop-decider` skill (`.agents/skills/autoloop-decider/SKILL.md`) and run a Proposer (`tech-lead-decider`) vs. Adversarial Critic (`adversarial-critic`) check before applying changes. Record accepted decisions in `DECISIONS.md`.
4. **UI Visual Standard:** All Control Tower views in `src/autoloop/ui/` must strictly follow `DESIGN.md` (Industrial Technical Light: `#FAFAFA`, `#FFFFFF`, `1px solid #E4E4E0`, `#0F52BA` accent, `IBM Plex Mono`; `#09090B` reserved strictly for the camera/LiDAR canvas).
5. **Release & Verification Hygiene:** Keep version synchronized via `uv run python scripts/bump_version.py --check`. Before committing, verify `uv run ruff check src tests scripts`, `uv run pytest -v`, and inspect `git status --short`. Never `git push` unless explicitly requested by the user.
6. **New-Session Context Hygiene:** Before editing documentation, architecture, or roadmaps in a new chat session, inspect `README.md`, `EXPERIMENTS.md`, `DECISIONS.md`, `docs/logs/dev_log.md`, and `git log -n 5 --oneline` (plus Graphify `graph_stats` / `recall`) to avoid reverting or duplicating completed Stage 1 / 1.1 / 2 work.

## Scope Freeze & Scientific Rigor Guardrails (ADR-014 — Mandatory)

7. **Strictly Frozen Subsystems (DO NOT EXPAND OR REFACTOR):**
   - **Control Tower UI (`src/autoloop/ui/*`, `tool/`):** **FROZEN** at Views `01`–`09` (stdlib HTTP + HTML5 2D/BEV Canvas). Never build React/TypeScript/Three.js/WebGL frontends or add new UI views/features.
   - **4D Offboard Smoother (`src/autoloop/offboard/track4d.py`):** **FROZEN** (`21/21` sequences complete; single canonical jitter metric is track-weighted mean across `840` tracks: `0.0859 → 0.0067 m`, `-92.2%`).
   - **`Qwen2.5-VL-7B` Inference (`vlm_critic_7b.jsonl`):** **LOCKED**. Never re-run 7B VLM on GPU for the ~1.4% `1224×370` vs `1242×375` fallback dimension delta (`cli.py` is already fixed for future runs; document the 1.4% delta strictly under `Limitations`).
   - **Governance / Docs / Test Churn:** **FROZEN** until final `v1.0.0` sign-off (do not create administrative ADRs, SemVer bumps, `CHANGELOG`/`dev_log` churn, or coverage-padding unit tests).
8. **Single Canonical 2D Accuracy Metric (`slice_eval.py` / `ADR-007`):**
   - Every 2D PyTorch (`.pt`) and ONNX (`FP32`/`FP16`/`INT8`) model MUST be evaluated with `evaluate_predictions_by_slice()` (`ADR-007` `Person` IoU + `DontCare` IoA ignore masking) at its exact training resolution (`640px` for Stage 1 `YOLO11s`; `1280px` for Stage 1.1 `YOLO11l`). Never mix raw Ultralytics `.val()` mAP with `slice_eval.py` mAP in tables.
9. **Mandatory Unconfounded `1280px` Ablation Controls:**
   - Stage 1.1 claims MUST include all 4 unconfounded rungs under identical training hyperparameters (`YOLO11l`, `epochs=35, imgsz=1280, batch=4, patience=10, cos_lr=True, seed=42`): `seed10_11l_1280` (10%, `455` fr) → `r2_random_11l_1280` (20% random, `911` fr, no NR) vs `r2_vlm_only_11l_1280` (20% VLM-7B, `911` fr, no NR) → `r2_vlm_nr_11l_1280` (20% VLM-7B + Night/Rain, `1,458` fr).
10. **Stage 2 (`PointPillars`) Hard 30-Minute Go / No-Go Gate:**
    - Stage 2 on Colab L4 (`Python 3.13` + `CUDA 13.0`) is strictly time-boxed to a **30-minute wall-clock smoke test** (host `pip` → `micromamba py311 + cu124 + spconv-cu124` fallback). If `04_smoke_test_pointpillars.py` does not pass within 30 minutes, **STOP IMMEDIATELY**, classify Stage 2 as `Experimental (Blocked by Colab Python 3.13 / CUDA 13.0 ABI)`, and finalize `v1.0.0` on `2D + VLM-7B Ablation + Night/Rain OOD + 4D Offboard + ONNX`. Never burn hours debugging `spconv`/`OpenPCDet` C++ builds.
