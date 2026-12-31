# Changelog

All notable changes to **AutoLoop Data Engine** are documented in this file.

The format is based on [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Stage 1.1 — QC Guideline, Upgraded VLM Critic & Domain Adaptation (`ADR-011`):**
  - Added canonical `docs/qc_guideline.md` (3 canonical classes, 5 ignored classes, 8 edge cases, standardized tags).
  - Upgraded `src/autoloop/mining/vlm_critic.py` (`include_qc_guideline=True`, `DontCare` IoA suppression `vlm_ignored_in_dontcare`, stdlib `call_openai_compat_vlm()`).
  - Upgraded `training/colab/02_run_vlm_critic.py` (`--backend qwen|openai-compat`, `--label-root` ignore parsing) and `01_train_yolo11_seed.py` (`--patience`, `--cos-lr`, `--lr0`).
  - Added pure `numpy`/`PIL` `src/autoloop/data/domain_adapt.py` (`prepare-night-rain` CLI with strict `train_pool` allowlist + SEA `visaitech` 3-class remapper).
  - Upgraded View `06 Review Gate` with dashed `DontCare`/ignored overlay (`[I]`), 1-click note tag chips, and `#09090B` **BEV 3D Geometry Canvas**.
- **Stage 2 — Rotated 3D/BEV Eval, 3D↔2D Critic & PointPillars Adapters (`ADR-012`):**
  - Added pure-NumPy Sutherland-Hodgman `src/autoloop/eval/eval_3d.py` (`evaluate-3d` CLI) with exact rotated BEV/3D IoU and fail-closed regression gate.
  - Added `src/autoloop/mining/critic_3d.py` (`mine-3d` CLI) for 3D↔2D cross-modal disagreement, physical dimension priors, empty 3D box check, and leakage-free queue building.
  - Added sequence-isolated `src/autoloop/data/kitti3d_export.py` (`export-kitti3d` CLI), lazy-imported `src/autoloop/models/pointpillars.py` (`OpenPCDet` / `MMDet3D`), and Colab L4 scripts `04_smoke_test_pointpillars.py` / `05_train_pointpillars.py`.
  - Added `tests/test_stage11_domain_and_vlm.py` and `tests/test_stage2_3d_eval_and_critic.py`.
- **`ADR-013` Qwen2.5-VL Native Pixel Coordinate Mode & Drive Resume (`36bb65b`, `68defa1`):**
  - Added `resolve_vlm_coord_mode()` and lossless atomic `rescale_qwen25_vlm_jsonl()` recovery in `vlm_critic.py` plus `--rescale-existing` in `02_run_vlm_critic.py`.
  - Added Drive resume mode and immediate per-step backup to Colab Stage 1.1 notebook.
- **Full-Repository 12-Item Audit Fixes:**
  - Fixed `kitti3d_export.py` to convert Tracking `calib` headers (`R_rect`/`Tr_velo_cam`/`Tr_imu_velo`) into canonical colon-delimited KITTI Object format (`R0_rect:`/`Tr_velo_to_cam:`/`Tr_imu_to_velo:`), mirror `test` samples into `testing/`, and support `--export-full-pool` (`ImageSets/train_pool.txt`).
  - Added `convert_openpcdet_annos_to_autoloop()` and `convert_openpcdet_pkl_to_autoloop_json()` in `pointpillars.py` and fixed Notebook 02 Cell 5's `val`/`test`/`train_pool` split collision.
  - Added `ADR-007`/`ADR-011` `Person` & `DontCare` ignore masking to `eval_3d.py` and `critic_3d.py` (`mine-3d` wired to `label_02`).
  - Emitted `img_w`/`img_h` in `autoloop mine` (`stage1_gate.json`) with `PIL.Image` fallback in `02_run_vlm_critic.py`.
  - Added `autoloop offboard-4d --all-sequences` and fixed Control Tower Playbook `STEP 03` / `STEP 06` flags, ONNX `FAILED` badge, FP32-only delta anchor in `03_export_and_bench_onnx.py`, and Stage 1.1 summary visibility in `server.py` / `dashboard.html`.
  - Added OpenPCDet artifact sync (`ckpt/*.pth`, `eval/**/result.pkl`, `*.log`) to `05_train_pointpillars.py` and dynamic CUDA 12.x/13.0 `spconv` + `TORCH_CUDA_ARCH_LIST` setup in Notebook 02.
  - Updated `.gitignore` to `.venv*/` for cross-OS Windows/Ubuntu isolation.

<!-- Add upcoming changes under Added / Changed / Deprecated / Removed / Fixed / Security -->

## [0.2.0] - 2026-12-27

### Added
- **Real KITTI Tracking EDA & Balance Analyzer:** `src/autoloop/data/eda.py` and `autoloop eda`
  reporting per-sequence/per-split frame counts (via `oxts/`), class mix, difficulty slices,
  ignored classes, and automated split-balance warnings.
- **Metadata-Only Auto-QC Support:** `run_sequence_qc()` skips LiDAR-only checks cleanly when
  `velodyne/` is absent while keeping 2D/3D projection and temporal consistency rules active.
- **Ultralytics YOLO Exporter & Colab Seed Trainer:** `src/autoloop/data/yolo_export.py`,
  `autoloop export-yolo`, and `training/colab/01_train_yolo11_seed.py` with deterministic
  sequence-isolated splits and `selection_sha256` fingerprinting.
- **Local Web Control Tower:** Zero-dependency `src/autoloop/ui/server.py` (`autoloop ui`)
  serving live KITTI EDA, Auto-QC inspector, `RunManifest` / JSONL log viewer, and Week 1 playbook.
- **Updated KITTI Archive Verification:** Exact S3 sizes and `metadata_ready` status reporting in
  `download_kitti.py` and `autoloop doctor`.
- **Multi-Threaded & ABDM Downloader:** Added IDM-style concurrent HTTP Range downloading
  (`--backend python --connections 8`), native AB Download Manager CLI queuing (`--backend abdm`),
  and `--extract-only` post-download extraction.
- **Stage 1 Week 3 — Review-by-Exception & Active Learning Round Builder:** Added append-only
  review ledger (`src/autoloop/review/store.py`), 2D+LiDAR frame review bundle API, Active Learning
  round builder with replay mix and human overrides (`src/autoloop/data/round_builder.py`,
  `autoloop build-round`).
- **Stage 1 Week 4 — Slice Evaluation, Regression Gate & ONNX Benchmarking:** Added exact AP@50
  slice evaluator and regression gate (`src/autoloop/eval/slice_eval.py`, `autoloop evaluate`),
  ONNX Runtime benchmark helper (`src/autoloop/eval/onnx_bench.py`, `autoloop benchmark-onnx`), and
  Colab export script (`training/colab/03_export_and_bench_onnx.py`).
- **Control Tower Views `06` & `07`:** Added `06 Review Gate` (real KITTI image + 2D boxes +
  depth-colored LiDAR overlay canvas with keyboard triage shortcuts) and `07 Eval & Gate`
  following `DESIGN.md` Industrial Technical Light.
- **Week 2 Active Learning Mining & VLM Critic Stack:** Added `src/autoloop/mining/`
  (`stage1_filter.py`, `vlm_critic.py`, `acquisition.py`), resumable Colab runner
  `training/colab/02_run_vlm_critic.py`, CLI `autoloop mine` / `autoloop mine-demo`, and
  `tests/test_mining.py` (strict anti-leakage, ~70% VLM compute gating, temporal stride diversity).
- **4D Offboard Auto-Labeling (`offboard-4d`):** Added `src/autoloop/offboard/track4d.py` with
  OxTS SE(3) Mercator ENU world-frame RTS 6-state Kalman smoothing, circular yaw unwrap/smoothing,
  median `(h, w, l)` lock, Static vs. Dynamic separation, and Track-Local Multi-Sweep rescue
  (`tests/test_offboard_4d.py`).
- **Zero-Devkit `nuScenes v1.0-mini` Adapter:** Added `src/autoloop/data/nuscenes_adapter.py`
  (`autoloop download-nuscenes`, `autoloop eda-nuscenes`) with explicit `[w,x,y,z]->[x,y,z,w]`
  quaternion handling and hardened `safe_extract_tar_gz` (`tests/test_nuscenes_and_sea.py`).
- **SEA Dense-Motorbike Catalog & Taxonomy:** Added `src/autoloop/data/sea_motorbike.py`
  (`autoloop sea-catalog`), unified SEA class mapping, HuggingFace Hub API prober, and YOLO
  dataset directory auditor.
- **Chinese AD SOTA Research & Red-Team Audit:** Added
  `docs/research/chinese_sota_and_sea_data.md` (Huawei ADS, Li Auto DriveVLM, Horizon Sparse4D,
  UniAD/SparseDrive, Megvii CBGS), `docs/logs/red_team_audit.md` (`RT-01`..`RT-25`, `R2-01`..`R2-15`),
  and `tests/test_red_team_fixes.py`.
- **Dual-Layer Autonomous Decision Agent (`ADR-007`..`ADR-010`):**
  - Persistent Antigravity workspace skill `.agents/skills/autoloop-decider/SKILL.md` (with
    `references/decision_charter.md`) and `AGENTS.md` governance rules.
  - Deterministic, fail-closed in-repo Decision Engine `src/autoloop/decision/`
    (`models.py`, `ledger.py`, `engine.py`), `configs/decision_policy.yaml`, CLI
    `autoloop decide`, Control Tower View `08 Decision Agent` (`/api/decision/state`,
    `/api/decision/triage`), and `tests/test_decision_agent.py`.
  - Real-data calibration: explicit `"Person"` ignore + eval-time `DontCare` IoA / `Person` IoU
    ignore masking (`ADR-007`), `depth_core_crop_ratio: 0.50` cutting real KITTI `QC_DEPTH_NOISY`
    from `20,007` to `6,113` (`-69.4%`, `ADR-008`), and automated class-share skew warnings in
    `eda.py` (`ADR-010`).
- **Real Stage 1 GPU Benchmark, ONNX, `nuScenes` OOD & SEA Audit (`EXPERIMENTS.md`):**
  - Added batched YOLO/ONNX inference (`src/autoloop/eval/yolo_infer.py`, `autoloop predict-yolo`),
    zero-devkit `nuScenes` `CAM_FRONT` OOD evaluator (`src/autoloop/eval/nuscenes_ood.py`,
    `autoloop eval-nuscenes-ood`), HuggingFace SEA annotations auditor
    (`src/autoloop/data/sea_motorbike.py`), `source`/`round_id` provenance in `acquisition.py`,
    and `tests/test_stage1_pipeline_tools.py`.
  - Executed controlled 5-run `YOLO11s` Active Learning vs. Random benchmark on local RTX 3050
    (`0 CU`), FP32/INT8 ONNX benchmark, `nuScenes v1.0-mini` Day/Night/Rain OOD stress test,
    full 21-sequence 4D Offboard (`840` tracks), and ungated SEA mixed-traffic audit
    (`visaitech/vehicle-mixed-traffic-detection`: `57.04%` two-wheeler).
  - Round 3 Red-Team Audit (`R3-01`..`R3-14`) remediated and logged in `docs/logs/red_team_audit.md`.
- **Control Tower UI Stage 1 Completion (Views `01`–`09`):**
  - Added `_load_stage1_summary()` in `src/autoloop/ui/server.py` exposing `al_runs`,
    `nuscenes_ood`, `nuscenes_eda`, compact `offboard_4d` (without raw `sample_tracks`),
    and `sea_audit` under `/api/state`.
  - Extended View `07 Eval & Gate` with `07.1` AL vs Random benchmark table and inline SVG curve,
    `Golden mAP@50` / `Δ mAP` ONNX columns, and `07.4` `nuScenes` OOD Day/Night/Rain table.
  - Added View `09 4D & Domain` (21-sequence 4D Offboard telemetry + cross-domain two-wheeler gap
    audit) and refreshed View `05 Playbook` (`STEP 01`–`STEP 06`).
  - Added `tests/test_ui_stage1_views.py` covering backend aggregation, live HTTP endpoints,
    and `DESIGN.md` hygiene checks.

### Changed
- **Industrial Technical Light UI Redesign:** Added `DESIGN.md` (drafting-paper `#FAFAFA`, carbon
  ink `#111111`, hairline `1px` borders, anti-slop ban list), rebuilt `dashboard.html` with fixed
  Left Rail, unified Telemetry Strip, and new live `03 Mining Queue` view backed by `server.py`.

### Fixed
- Remediated all 25 findings (`RT-01`..`RT-25`) from the independent adversarial red-team audit:
  unbiased shared-frame slice AP50 (`ignore_by_key`), fail-closed regression gate checks,
  OxTS world-frame RTS compensation and parameter validation, gap-aware multi-sweep with LRU
  Velodyne cache, near-plane cuboid edge clipping, per-sequence real PNG dimension resolution,
  cumulative review ledger merging with rejected-replay purge, `raw_decode` VLM JSON extraction
  ignoring preamble footnotes, single-pass LiDAR projection in `stage1_filter.py`, connection-scoped
  parallel download segment names, duplicate `track_id` Auto-QC rule, and camera-frame depth culling.
- Fixed broken legacy CSS class names in Control Tower View `07 Eval & Gate`
  (`.telemetry-strip` -> `.telemetry`, `.section-bar` -> `.sec-head`, `.sheet` -> `.table-frame`).

### Security
- Hardened `safe_extract_tar_gz` against TarSlip, symlinks, hardlinks, device nodes, and prefix
  escapes (`RT-01`); added `Host`/`Origin`/`X-AutoLoop-Token` CSRF/`Content-Type` checks, strict
  `1..1_048_576` byte body cap, and `train_pool` allowlist locking on Review Gate endpoints
  (`RT-04`, `RT-05`, `RT-06`); validated HuggingFace `repo_id` and YOLO audit paths (`RT-21`).

## [0.1.0] - 2026-12-27

### Added
- **Project Bootstrap & Packaging:** PEP 621 `pyproject.toml` with `uv.lock`, optional dependency
  groups (`dev`, `train`, `api`), Ruff lint config, pytest config, and GitHub Actions CI.
- **Frozen Configurations & Fingerprinting:** Validated YAML configs (`configs/dataset.yaml`,
  `configs/active_learning.yaml`, `configs/logging.yaml`) with per-file and bundle SHA-256 digests.
- **Structured Logging & Audit Trail:** `JsonlFormatter`, `RunContext`, and `RunManifest` recording
  `git_sha`, `git_dirty`, `config_sha256`, platform, inputs, outputs, metrics, and errors.
- **KITTI Geometry Core:** Dual-format calibration parser (`Tracking` and `Object`), round-trip
  `velo <-> cam_rect <-> image` transforms, bottom-center `Box3D` corners (`+Y` down), rotated
  point-in-box filtering with adaptive ground cut, and LiDAR depth consistency analysis.
- **Sequence-Level Split & Diversity Sampling:** Disjoint `13 / 4 / 4` KITTI Tracking split lock
  (`train_pool` / `val` / `golden_test`) and stride-aware frame sampling.
- **Data Loader, Resumable Downloader & Synthetic Fixture:** Official KITTI Tracking HTTP Range
  downloader, layout verifier, label parser with ignored-class audit, slice tagger, and offline
  synthetic fixture with planted defects.
- **Auto-QC Rules:** 6 deterministic rules (`QC_DEGENERATE_2D`, `QC_EMPTY_LIDAR_2D`,
  `QC_DEPTH_NOISY`, `QC_PROJ_3D_2D_MISMATCH`, `QC_TEMPORAL_TELEPORT`, `QC_TEMPORAL_SIZE_JITTER`).
- **Model Adapters & CLI:** Abstract `BaseDetector2D`, `BaseDetector3D`, and `BaseVLMCritic`
  interfaces plus `autoloop` CLI (`doctor`, `split`, `demo-synthetic`, `qc`, `download-kitti`,
  `version`, `--version`).
- **Cloud Smoke Test & Docs:** `training/colab/00_env_smoke_test.py`, `README.md`, `DECISIONS.md`
  (`ADR-001`–`ADR-006`), `EXPERIMENTS.md`, `docs/master_plan.md`, `docs/data_contract.md`, and
  `docs/logs/dev_log.md`.
- **Governance & Release Tooling:** `LICENSE` (MIT), `CONTRIBUTING.md`, `SECURITY.md`, PR template,
  `scripts/bump_version.py` SemVer sync/bump utility, and CI version-sync check.
- **Automated Tests:** Pytest suite verifying geometry invariants, split leakage guards, Auto-QC
  defect detection, config hashing, JSONL/manifest logging, CLI commands, and SemVer sync.

### Security
- Enforced public-data-only policy (`KITTI Tracking`, `nuScenes v1.0-mini`) and strict zero-leak
  `.gitignore` blocking datasets, weights, secrets, and runtime logs.
