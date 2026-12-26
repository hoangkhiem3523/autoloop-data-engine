# Development Log — AutoLoop Data Engine

## Milestone 0 · 2026-12-27 (Project Bootstrap & Core Foundation)
- **Goal:** Establish production-grade monorepo, frozen configs, structured logging, verified KITTI geometry, sequence-level splitting, synthetic offline fixture, Auto-QC rules, model adapters, CI, and unit tests.
- **Environment:** Windows, Python 3.11.18, `uv 0.13.15`, Node v22.24.0, RTX 3050 Laptop (4 GB VRAM), 16 GB RAM, `D:` 860 GB free.
- **Key Decisions:** Recorded in [`DECISIONS.md`](../../DECISIONS.md) (`ADR-001` through `ADR-006`).
- **Next Actions (Week 1 Day 1):**
  1. Run `uv run autoloop download-kitti --dry-run --probe-remote` to inspect exact KITTI Tracking archive sizes.
  2. Download lightweight metadata first (`calib,label_2,oxts`) with `--execute --extract`, then `image_2` and `velodyne`.
  3. Upload/run `training/colab/00_env_smoke_test.py` on Colab to verify GPU tier and PyTorch/Ultralytics/ONNX readiness.

---

## Milestone 0.1 · 2026-12-27 (Release Hygiene, Changelog & Governance)
- **Added:** `CHANGELOG.md` (Keep a Changelog 1.1.0), `scripts/bump_version.py` (SemVer sync & automated bump), `autoloop --version` / `autoloop version [--json]`, `LICENSE` (MIT), `CONTRIBUTING.md`, `SECURITY.md`, `.github/PULL_REQUEST_TEMPLATE.md`, CI version-sync check, and release unit tests.
- **Tag:** Annotated Git tag `v0.1.0`.

---

## Week 1 Execution · 2026-12-27 (Real KITTI Metadata, EDA, YOLO Exporter & Control Tower UI)
- **Added:** `src/autoloop/data/eda.py` (`autoloop eda`), `src/autoloop/data/yolo_export.py` (`autoloop export-yolo`), `training/colab/01_train_yolo11_seed.py`, `src/autoloop/ui/server.py` (`autoloop ui`), metadata-only QC fallback, and `tests/test_eda_and_yolo.py`.
- **Verified:** Official KITTI Tracking S3 sizes probed (`calib` 0.09 MB, `label_2` 2.15 MB, `oxts` 7.97 MB, `image_2` 14.7 GB, `velodyne` 34.3 GB).

---

## Week 2 Prep · 2026-12-27 (Two-Stage Mining & Resumable Qwen2.5-VL Critic)
- **Added:** `src/autoloop/mining/{stage1_filter,vlm_critic,acquisition}.py`, `training/colab/02_run_vlm_critic.py`, CLI `autoloop mine` / `autoloop mine-demo`, and `tests/test_mining.py`.
- **Architecture:** Zero-CU local gate (uncertainty + LiDAR depth/foreground anomalies) gates top 30% frames for `Qwen2.5-VL` (~70% CU/token savings); acquisition enforces sequence-level anti-leakage and `min_stride >= 5`.

---

## Session Log Template

### YYYY-MM-DD · Week X Day Y
- **Focus:**
- **Commands Run & Run IDs:**
- **Metrics / Observations:**
- **Blockers / Deviations:**
- **Next Step:**
