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

## Stage 1 Weeks 3–4 · 2026-12-27 (Review Gate, AL Round Builder, Slice Eval & ONNX Bench)
- **Added:** `src/autoloop/review/store.py`, `src/autoloop/data/round_builder.py`, `src/autoloop/eval/slice_eval.py`, `src/autoloop/eval/onnx_bench.py`, `training/colab/03_export_and_bench_onnx.py`, CLI commands (`build-round`, `evaluate`, `benchmark-onnx`), Control Tower views `06 Review Gate` & `07 Eval & Gate`, and unit tests (`test_review_and_rounds.py`, `test_eval_and_onnx.py`).

---

## Overnight `/goal` Push · 2026-12-27 (Full Data, 4D Offboard, nuScenes, SEA & Red-Team Audit)
- **Full KITTI Tracking EDA (`full_lidar_and_metadata`):** `21` sequences, `8,008` frames, `44,009` canonical objects (`train_pool`: `13` seqs / `4,554` fr / `56.87%` / `22,076` obj; `val`: `4` seqs / `1,729` fr / `21.59%` / `9,836` obj; `golden_test`: `4` seqs / `1,725` fr / `21.54%` / `12,097` obj), `840` unique tracks, `20,106` QC flags (`QC_DEPTH_NOISY: 20,007`, `QC_PROJ_3D_2D_MISMATCH: 47`, `QC_EMPTY_LIDAR_2D: 34`, `QC_DEGENERATE_2D: 18`), `balance_warnings: []`. Note: `val` is pedestrian-heavy (`6,240` ped) and `Person: 676` remains excluded pending taxonomy review.
- **YOLO Seed 10% Export (`data/processed/yolo_seed10`):** Refreshed with exact per-sequence PNG dims (`--with-images`), `selection_sha256: 76d68531de9104cf...`.
- **4D Offboard Auto-Labeling (OxTS ENU world-frame RTS, `±2` sweeps):**
  - `0000`: `15` tracks (`10` static / `5` dynamic), pos jitter `0.0714 -> 0.0012 m`, sparse rescue `1/1 (100.0%)`, density gain `3.81×`.
  - `0001`: `95` tracks (`84` static / `11` dynamic), pos jitter `0.0924 -> 0.0009 m`, sparse rescue `29/35 (82.86%)`, density gain `4.74×`.
  - `0013`: `53` tracks (`25` static / `28` dynamic), pos jitter `0.0633 -> 0.0004 m`, sparse rescue `1/1 (100.0%)`, density gain `3.25×`.
- **`nuScenes v1.0-mini` Full Download & Zero-Devkit EDA:** `10` scenes (`day: 7`, `night: 2`, `night_after_rain: 1`), `404` samples / `CAM_FRONT` keyframes, `14,688` mapped objects, `two_wheeler_share_pct: 4.86%`, `3,850` ignored objects.
- **SEA Dense-Motorbike Strategy & Chinese AD SOTA Research:** Documented in [`docs/research/chinese_sota_and_sea_data.md`](../research/chinese_sota_and_sea_data.md); verified public HuggingFace dataset `thirdeyelabs/indian-road-dataset`.
- **Adversarial Red-Team Audit & Remediation:** Independent `adversarial-critic` flagged `25` findings (`4` CRITICAL, `9` HIGH, `8` MEDIUM, `4` LOW). All `25/25` resolved and logged in [`docs/logs/red_team_audit.md`](red_team_audit.md) with `tests/test_red_team_fixes.py` (`59 passed`).
- **Graphify Index:** `hoangkhiem3523/autoloop-data-engine` indexed (`427` nodes, `ready`) on pushed `main`.

---

## Decision Agent & Calibration Push · 2026-12-27 (`ADR-007`..`ADR-010`, Round 2 Red-Team)
- **Proposer vs. Critic Deliberation:** `tech-lead-decider` proposed `ADR-007`..`ADR-010` from real repo metrics; `adversarial-critic` flagged critical design flaws (`lidar_anomaly >= 0.85` unreachable & semantically inverted, `vlm_status` gap, `Person`/`DontCare` eval FP penalty, release-gate provenance holes) — all reconciled before coding.
- **Persistent Workspace Customizations:** Created `.agents/skills/autoloop-decider/SKILL.md`, `references/decision_charter.md`, and `AGENTS.md`.
- **In-Repo Decision Engine:** Built `src/autoloop/decision/`, `configs/decision_policy.yaml`, CLI `autoloop decide`, and Control Tower View `08 Decision Agent`.
- **Real KITTI Calibrated EDA (`depth_core_crop_ratio: 0.50`, `Person` ignored):**
  - `QC_DEPTH_NOISY`: `20,007 -> 6,113` (**`-69.4%`**; `train_pool`: `14.6%`).
  - `QC_EMPTY_LIDAR_2D`: `34 -> 34` (invariant), `QC_DEGENERATE_2D`: `18 -> 18` (invariant), `QC_PROJ_3D_2D_MISMATCH`: `47 -> 29`.
  - Automated `ADR-010` skew warnings active (`val` ped `63.4%` vs `train_pool` `10.3%`, `6.16×`; `val` car `33.3%` vs `84.7%`; `golden_test` ped `24.4%` vs `10.3%`, `2.37×`).
- **Round 2 Red-Team Audit:** All `15/15` findings (`R2-01`..`R2-15`) resolved and logged in [`docs/logs/red_team_audit.md`](red_team_audit.md).

---

## Stage 1 Local RTX 3050 GPU Push · 2026-12-27 (Full AL Loop, ONNX, `nuScenes` OOD, 21-Seq 4D, SEA)
- **GPU Stack:** Installed `torch 2.6.0+cu124`, `ultralytics 8.4.261`, `onnx 1.24.0`, `onnxruntime-gpu 1.26.0` on local RTX 3050 Laptop (4 GB VRAM); `runs/` gitignored.
- **5 Controlled `YOLO11s` Runs (`imgsz=640, epochs=20, batch=8, seed=42, 0 CU`):**
  - `seed10` (10%, 455 fr): `val 0.5004` / `test 0.6303` (`easy 0.7587`, `cyc 0.4887`).
  - `r2_rand` (20%, 911 fr): `val 0.5313` / `test 0.6466` (`easy 0.7640`, `cyc 0.4772`).
  - **`r2_al` (20%, 911 fr — Champion):** `val 0.5257` / **`test 0.6479`** (`easy 0.7816`, `small 0.2555`, `far 0.2217`, `cyc 0.5015`).
  - `r3_rand` (30%, 1,366 fr): `val 0.4824` / `test 0.6269` (gate FAIL `-0.0181`).
  - `r3_al` (30%, 1,366 fr): **`val 0.5344`** (`cyc 0.2824` = `2.48×` random) / `test 0.5956` (gate FAIL `-0.0474` -> `ROLLBACK` caught cleanly!).
- **ONNX Benchmark (`r2_al`, `CPUExecutionProvider`):** FP32 `36.09 MB`, `mAP50=0.6432`, `50.77 ms` (`19.70 FPS`); Dynamic INT8 `9.33 MB` (`3.87×` smaller), `mAP50=0.6402`, `101.20 ms` (`9.88 FPS`).
- **`nuScenes v1.0-mini` OOD (`404` `CAM_FRONT` keyframes):** `r2_al` jumped `+0.0900` on Day (`0.3517` vs `seed10 0.2617`) but collapsed at Night (`0.0040`, `Δ=-0.3476`).
- **21/21 4D Offboard (`840` tracks):** `422` static / `418` dynamic, sparse rescue `207/346 (59.83%)`, density `4.01×`, jitter `0.0825 -> 0.0075 m (-90.9%)`.
- **SEA Audit:** `visaitech/vehicle-mixed-traffic-detection` (`293` label files, `0` malformed) = **`57.04%` two-wheeler** (~13× KITTI). (`thirdeyelabs/indian-road-dataset` verified HTTP 401 gated.)
- **Round 3 Red-Team Audit:** All `14` items (`R3-01`..`R3-14`, `0` CRITICAL) resolved/acknowledged in [`docs/logs/red_team_audit.md`](red_team_audit.md).

---

## Stage 1 Release `v0.2.0` · 2026-12-27 (Control Tower Views `01`–`09`, Release Hygiene & GitHub Push)
- **Backend (`src/autoloop/ui/server.py`):** Added `_load_stage1_summary()` to `/api/state` aggregating the 5 Stage 1 AL/Random eval runs + nested `decision_release_*` verdicts, `nuScenes` OOD + EDA summaries, compact 21-sequence `offboard_4d` metrics (stripped of `sample_tracks`), and `sea_visaitech_audit.json`.
- **Frontend (`src/autoloop/ui/dashboard.html`):** Fixed broken CSS classes in View `07` (`.telemetry-strip` / `.section-bar` / `.sheet`), added `07.1` AL vs Random benchmark table + inline SVG curve, ONNX `Golden mAP@50` / `Δ mAP` columns, `07.4` `nuScenes` OOD table, new View `09 4D & Domain`, and updated View `05 Playbook` (`STEP 01`–`STEP 06`). Strictly follows `DESIGN.md`.
- **Tests & Docs:** Added `tests/test_ui_stage1_views.py`, made `tests/test_release_and_version.py` version-dynamic, synced `README.md`, `CHANGELOG.md`, and bumped SemVer `0.1.0 -> 0.2.0` (annotated tag `v0.2.0`).

---

## Stage 1.1 & Stage 2 Foundation · 2026-12-28 (`ADR-011`, `ADR-012`)
- **Stage 1.1 (`ADR-011`):** Created `docs/qc_guideline.md`; upgraded `vlm_critic.py` (guideline prompt, `DontCare` IoA filter, `call_openai_compat_vlm`); upgraded Colab scripts `01` (early stopping/cosine LR) & `02` (`--backend`, `--label-root`); added pure `numpy`/`PIL` `domain_adapt.py` (`prepare-night-rain` + SEA `visaitech` remapper); upgraded View `06 Review Gate` with `[I]` dashed ignored overlay, quick note tags, and BEV 3D canvas.
- **Stage 2 (`ADR-012`):** Added pure-NumPy rotated BEV/3D evaluator `eval_3d.py`, 3D↔2D Cross-Modal Critic `critic_3d.py`, sequence-isolated `kitti3d_export.py`, swappable lazy `PointPillars` adapters (`OpenPCDet` / `MMDet3D`), Colab L4 scripts `04` & `05`, and CLI commands (`prepare-night-rain`, `export-kitti3d`, `evaluate-3d`, `mine-3d`).
- **L4 Notebook Tuning, Docs Sync & Graphify Check:** Switched both Colab notebooks (`01`, `02`) from A100 to cost-efficient `L4 (24 GB)` (`batch=4` at `1280px`, optional `GH_TOKEN` Colab Secret clone without printing token), fixed `golden_test` detection in `domain_adapt.py`, synced `README.md`, `AGENTS.md`, `eval/README.md`, `tool/README.md`, `data/README.md`, `docs/data_contract.md`, and `docs/master_plan.md`, and verified Graphify (`821` nodes, `ready` on `c02f367`).

---

## Stage 1.1 Live L4 Run & 12-Item Full-Repo Audit · 2027-01-01 (`ADR-013`, `68defa1`)
- **Stage 1.1 Colab L4 Seed Baseline (`logs/runs/stage1_1/`):** Verified `seed10_11l_1280` (`YOLO11l @ 1280px`, `epochs=35`, `batch=4`, `Python 3.13.18`, `torch 2.14.1+cu130`): raw Ultralytics `val=0.5076`, `golden_test=0.6430`; canonical `ADR-007` `golden_test`: `overall=0.6273`, `easy=0.7401`, `moderate=0.5102`, `hard=0.3436`, `occluded=0.4512`, `far=0.2382`, `small=0.2691`, `car=0.8143`, `pedestrian=0.6646`, `cyclist=0.4030`.
- **Night/Rain Domain Adapt Manifest:** `train_base=911`, `train_night=319`, `train_rain=228`, `train_total=1,458`, `val_untouched=1,729`, `test_untouched=1,725`. Cell 7 (`r2_vlm_nr_11l_1280`) pending resume on Drive.
- **12-Item Audit Fixes:**
  - `kitti3d_export.py`: KITTI Object colon-delimited `calib` conversion, `testing/` mirror for `test` split, and `--export-full-pool` (`ImageSets/train_pool.txt`).
  - `pointpillars.py` & Notebook 02: Added `convert_openpcdet_pkl_to_autoloop_json`, fixed 3-way `val`/`test`/`train_pool` split collision, added dynamic CUDA 12.x/13.0 `spconv` + `TORCH_CUDA_ARCH_LIST` setup.
  - `05_train_pointpillars.py`: Added `sync_openpcdet_artifacts()` copying `ckpt/*.pth`, `eval/**/result.pkl`, and logs to `--output-dir` in `finally`.
  - `eval_3d.py` & `critic_3d.py`: Added `ADR-007`/`ADR-011` `Person` & `DontCare` ignore masking and wired `label_02` ignore loading in `cli.py:mine-3d`.
  - `cli.py` & `02_run_vlm_critic.py`: Added `img_w`/`img_h` in `stage1_gate.json` (with `PIL.Image` fallback) and `--all-sequences` flag on `offboard-4d`.
  - `03_export_and_bench_onnx.py` & Notebook 01: Anchored `delta_mAP50_vs_fp32` strictly to `FP32`, backed up `preds_seed10_pool.json` & `stage1_gate_r2.json` in Cell 4, and aligned Cell 7 ONNX bench to `--imgsz 1280`.
  - Control Tower UI (`server.py`, `dashboard.html`): Fixed Playbook `STEP 03` / `STEP 06` flags, added ONNX `FAILED` badge, surfaced optional `stage1_1` runs/OOD, and reported both track-weighted & unweighted 4D jitter.
  - Cross-OS Hygiene: `.gitignore` updated to `.venv*/`, docs synced (`README.md`, `EXPERIMENTS.md`, `CHANGELOG.md`).

---

## Session Log Template

### YYYY-MM-DD · Week X Day Y
- **Focus:**
- **Commands Run & Run IDs:**
- **Metrics / Observations:**
- **Blockers / Deviations:**
- **Next Step:**
