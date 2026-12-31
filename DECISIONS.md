# Architecture Decision Records (ADR)

Every structural, mathematical, and operational choice in **AutoLoop Data Engine** is recorded here for transparency and reproducibility.

---

## ADR-001: Strictly Disjoint Sequence-Level Split (Zero Data Leakage)
- **Status:** Accepted
- **Context:** `KITTI Tracking` consists of consecutive 10 Hz video frames. Splitting randomly by frame puts near-identical adjacent images in both train and test sets, artificially inflating mAP and invalidating Active Learning comparisons.
- **Decision:** Partition all 21 training sequences (`0000`–`0020`) strictly by sequence ID in `configs/dataset.yaml`: `train_pool` (13), `val` (4), and `golden_test` (4, permanently locked). Enforce disjointness with `validate_sequence_split()` and unit tests.
- **Consequences:** Metrics honestly reflect cross-scene generalization; `golden_test` can never leak into mining, human review, or training replay.

---

## ADR-002: Unified `KITTI Tracking` Dataset + `nuScenes v1.0-mini` OOD Stress Test
- **Status:** Accepted
- **Context:** We need a single public dataset supporting Stage 1 (2D + LiDAR depth + VLM) and Stage 2 (3D detection + temporal tracking + ego-motion) within local SSD/RAM limits and 200 Colab CU/month.
- **Decision:** Use **KITTI Tracking** (`image_02`, `velodyne`, `calib`, `oxts`, `label_02`) as the primary dataset and reuse **nuScenes v1.0-mini** night/after-rain scenes strictly as an out-of-distribution (OOD) stress test.
- **Consequences:** Seamless Stage 1 → Stage 2 upgrade without changing dataset loaders, while explicitly testing KITTI's daytime domain gap.

---

## ADR-003: Exact KITTI Bottom-Center Rectified Camera Convention & Dual Calib Parser
- **Status:** Accepted
- **Context:** The most common 3D bug in KITTI pipelines is confusing Velodyne coordinates (`+X` forward, `+Y` left, `+Z` up) with rectified camera coordinates (`+X` right, `+Y` down, `+Z` forward, `(x, y, z)` = **bottom-center**, roof at `y - h`), or crashing on slight calib key differences (`R_rect`/`Tr_velo_cam` in Tracking vs `R0_rect:`/`Tr_velo_to_cam:` in Object).
- **Decision:** Canonicalize all `Box3D` objects explicitly to KITTI rectified camera coordinates (bottom-center), normalize calib keys in `parse_kitti_calib()`, and lock round-trip + rotated-box math in `tests/test_geometry.py`.
- **Consequences:** Zero silent sign-flip bugs when chaining LiDAR filtering, 3D→2D projection QC, and Stage 2 detectors.

---

## ADR-004: Two-Stage Mining Gate Before VLM Critic (~70% Compute/Token Savings)
- **Status:** Accepted
- **Context:** Running a Vision-Language Model (`Qwen2.5-VL`) on 100% of unlabeled frames wastes Colab CU, GPU time, and latency on obvious easy scenes.
- **Decision:** Run a fast, zero-CU local Stage 1 filter (Student entropy + LiDAR depth consistency + Auto-QC) to drop the easiest 70% of frames, then invoke the VLM Critic only on the top `vlm_gate_top_fraction = 0.30` suspicious frames. Combine with `temporal_min_stride_frames = 5` to prevent adjacent-frame redundancy.
- **Consequences:** Cuts VLM compute/token cost by ~70% while focusing semantic critique on hard/occluded/cross-modal disagreements.

---

## ADR-005: `YOLO11s` Over `RT-DETR` for Stage 1 Active Learning & ONNX INT8
- **Status:** Accepted
- **Context:** Stage 1 executes 6+ training runs (3 Active Learning + 3 Random baseline) and benchmarks ONNX FP32/FP16/INT8 deployment on RTX 3050 4 GB and CPU i5-12500H.
- **Decision:** Select `YOLO11s` as the primary Stage 1 student model. Pure CNN layers converge faster across AL rounds and quantize more reliably to INT8 PTQ than Transformer-based `RT-DETR` attention blocks (which often degrade without QAT).
- **Consequences:** Faster iteration, lower CU spend, and predictable INT8 latency on local edge hardware.

---

## ADR-006: Structured JSONL Logging + `RunManifest` SHA-256 Reproducibility
- **Status:** Accepted
- **Context:** Portfolio experiments lose credibility without traceable provenance linking metrics back to exact git commits, config thresholds, and runtime environments.
- **Decision:** Wrap every CLI and pipeline execution in `RunContext`, emitting single-line UTF-8 JSONL event logs (`logs/runs/<run_id>.jsonl`) and immutable `RunManifest` JSON records (`logs/manifests/<run_id>.json`) containing `git_sha`, `git_dirty`, per-file + bundle `config_sha256`, platform, inputs, outputs, and metrics.
- **Consequences:** Full auditability, effortless experiment comparison, and safe Windows file-handle cleanup.

---

## ADR-007: Explicit `Person` Ignore Class & Eval-Time Ignore Masking
- **Status:** Accepted (after Proposer-vs-Critic review)
- **Risk Level:** low
- **Evidence:** `logs/runs/eda_summary.json` shows raw `Person = 676` (`train_pool = 0`, `val = 509` all in `seq 0019`, `golden_test = 167` all in `seq 0013`).
- **Decision:** Add `"Person"` explicitly to `ignore_classes` in `configs/dataset.yaml` (preserving train/eval parity) AND map `DontCare -> "*"` and `Person -> "pedestrian"` in `ignore_eval_map` inside `slice_eval.py` so valid detections overlapping ignored `Person`/`DontCare` regions are skipped as neither TP nor FP.
- **Alternatives Rejected:** Remapping `Person -> pedestrian` (mutates only `val`/`golden_test` with zero `train_pool` examples); dropping `Person` without eval-time ignore (penalizes real person detections as FPs).
- **Fail-Closed Guardrails & Rollback Trigger:** Parser audits all ignored counts; baseline `golden_test` canonical GT count remains `12,097`.

---

## ADR-008: Calibrate `QC_DEPTH_NOISY` via Central-Core Crop (`0.50`) with Full-Box Fallback
- **Status:** Accepted (calibrated on `train_pool` only)
- **Risk Level:** medium
- **Evidence:** Baseline real KITTI EDA (`full_lidar_and_metadata`) emitted `QC_DEPTH_NOISY = 20,007 / 44,009` (`45.46%` of objects, `99.51%` of all QC flags; `seq 0017` reached `710 / 883 = 80.41%`).
- **Decision:** Add `geometry.depth_core_crop_ratio: 0.50` (validated `0 < ratio <= 1.0`, default `1.0` for backward compatibility). Compute `is_empty` strictly on the **full** 2D box, and compute depth IQR/median inside the centered core box with fallback to full-box IQR when core contains `< min_lidar_pts_in_2d_box` (`3`) points. Wire explicitly in both `qc/rules.py` and `mining/stage1_filter.py`.
- **Alternatives Rejected:** Raising `max_depth_iqr_m` blindly globally (masks genuine mismatches); cropping `is_empty` (fabricates empty flags on far/small objects); disabling `QC_DEPTH_NOISY`.
- **Fail-Closed Guardrails & Rollback Trigger:** Preserve `QC_EMPTY_LIDAR_2D` (`34`), `QC_DEGENERATE_2D` (`18`), and `QC_PROJ_3D_2D_MISMATCH` (`47` baseline; `29` after RT-10 near-plane cuboid clipping). Revert to `1.0` if `QC_DEPTH_NOISY` drops `< 1%` or core fallback exceeds `50%`.
- **Verified Real KITTI A/B Result (`full_lidar_and_metadata`, `8,008` frames / `44,009` objects):**
  - `QC_DEPTH_NOISY`: **`20,007` (`45.46%`) → `6,113` (`13.89%`)** (**`-69.4%` false clutter reduction**); `train_pool` noisy ratio **`14.6%`** (inside `5%–20%` target band).
  - `QC_EMPTY_LIDAR_2D`: **`34 → 34`** (invariant). `QC_DEGENERATE_2D`: **`18 → 18`** (invariant).
  - `QC_PROJ_3D_2D_MISMATCH`: **`47 → 29`** (improved by RT-10 near-plane edge clipping).
  - Total QC flags: **`20,106 → 6,194`** (`train_pool`: `3,273`, `val`: `1,245`, `golden_test`: `1,676`).

---

## ADR-009: Deterministic Autonomous Decision Engine (`src/autoloop/decision/`)
- **Status:** Accepted (amended after Adversarial Critic review)
- **Risk Level:** high
- **Evidence:** `configs/active_learning.yaml` (`vlm_gate_top_fraction: 0.30`, `regression_gate.max_easy_map_drop: 0.005`), `logs/runs/eda_summary.json` (`65` hard QC errors vs `20,041` warnings, `qc_flags_truncated: true`), and `stage1_filter.py` (max `lidar_anomaly = 0.75` due to mutually exclusive `empty`/`noisy`).
- **Decision:** Build pure-Python, zero-CU `src/autoloop/decision/` governed by `configs/decision_policy.yaml` + single-source references to `active_learning.yaml`. Incorporate all Critic fixes:
  1. **Auto-Triage (`train_pool` only):** NEVER trigger `auto_reject` from student-vs-VLM/LiDAR disagreement (those are high-value hard AL frames, and `lidar_anomaly >= 0.85` was mathematically unreachable). Trigger `auto_reject` **only** on deterministic label corruption (`QC_DEGENERATE_2D` / invalid box). Track explicit `vlm_status` (`evaluated` | `not_gated` | `error`); route `not_gated` low-risk frames to `defer_stage1_only` (distinct from VLM-verified `auto_approve`). Add `actor: "human" | "auto_policy"` + `policy_sha256` to `ReviewDecision` so human decisions are never overwritten; dry-run by default; deterministic sort before `max_auto_apply_per_run`.
  2. **Pipeline Next-Action Orchestrator:** Deterministic dependency state machine including `RUN_STAGE1_AND_VLM_MINING`, `CALIBRATE_QC` (strictly `train_pool` stats only), `REVIEW_ESCALATED_FRAMES`, `BUILD_NEXT_AL_ROUND`, and `EVALUATE_RELEASE_GATE`.
  3. **Model Release Gate (`PROMOTE` / `HOLD_FOR_REVIEW` / `ROLLBACK`):** Reads `max_easy_map_drop` directly from `configs/active_learning.yaml` (zero drift); enforces `sequences` equality + `max_per_class_map_drop` floor + hardware-profile-scoped ONNX `p95_ms` ceilings (`cpu_640`, `gpu_640`, `default`). Reserves `golden_test` for final fingerprinted sign-off.
- **Fail-Closed Guardrails & Rollback Trigger:** Missing/NaN signals always resolve to `escalate_human` / `HOLD_FOR_REVIEW` / `ROLLBACK`. Never mutates locked splits or pushes to remote.

---

## ADR-010: Mitigate `val` Pedestrian Skew Without Mutating Frozen Splits
- **Status:** Accepted
- **Risk Level:** medium
- **Evidence:** `train_pool` is `car 84.7%` / `pedestrian 10.3%` / `cyclist 5.0%`, whereas `val` is `car 33.3%` / **`pedestrian 63.4%`** (`97.56%` from `seq 0019`) / `cyclist 3.3%` (`2.74×` more ped count, `6.16×` share!).
- **Decision:** Keep `sequence_split` frozen (`ADR-001`). Add automated class-share skew warnings in `eda.py` (`|p_split - p_train| > 0.15` or ratio `> 2.0×`). Focus strict rare-class triage escalation on `cyclist` (and non-trivial `pedestrian` with uncertainty/disagreement, avoiding flooding easy sidewalk pedestrians), clamp `effective_score <= 1.0`, and evaluate checkpoints using `mAP50` macro-average + per-class floors.
- **Alternatives Rejected:** Moving `seq 0019` out of `val` (violates `ADR-001`); blanket escalation of every pedestrian frame (blows past human review budget).
- **Fail-Closed Guardrails & Rollback Trigger:** Automated test confirms `sequence_split` unchanged and `val`/`golden_test` never enter triage or acquisition.

---

## ADR-011: Guideline-Backed VLM Critic (`DontCare` IoA Filter) & Night/Rain + SEA Domain Adaptation
- **Status:** Accepted
- **Risk Level:** low
- **Evidence:** Stage 1 `nuScenes v1.0-mini` OOD collapsed from Day `0.3517` to Night `0.0040` (`-98.9%`), KITTI `two_wheeler` share is `4.40%` vs `visaitech` `57.04%`, and unmasked VLM critics over-flag tiny distant cars in `DontCare` regions.
- **Decision:** Publish `docs/qc_guideline.md` as the shared human/VLM rubric; embed concise taxonomy rules into `build_vlm_critic_prompt()`; suppress unmatched VLM predictions overlapping `DontCare`/`ignore_classes` (`IoA >= 0.50`) from `vlm_only_misses`; add stdlib OpenAI-compatible VLM API support in `02_run_vlm_critic.py`; add early-stopping/cosine-LR flags (`--patience`, `--cos-lr`, `--lr0`) to `01_train_yolo11_seed.py`; and add pure `numpy`/`PIL` Night/Rain photometric augmentation strictly on `train_pool` plus `visaitech -> KITTI` 3-class mapping (`src/autoloop/data/domain_adapt.py`).
- **Fail-Closed Guardrails & Rollback Trigger:** Strict `train_pool` allowlist blocks any `val`/`golden_test` filename from augmentation. Per `ADR-009`, VLM disagreement never triggers `auto_reject`.

---

## ADR-012: Stage 2 Exact Rotated BEV/3D IoU, Cross-Modal 3D↔2D Critic & Swappable PointPillars Adapters
- **Status:** Accepted
- **Risk Level:** medium
- **Evidence:** Local Windows RTX 3050 (4 GB VRAM) cannot compile `spconv`/`OpenPCDet` cleanly; Stage 2 evaluation and mining must run deterministically at `0 CU` locally while keeping Colab L4 training swappable.
- **Decision:** Implement pure-NumPy Sutherland-Hodgman rotated BEV IoU and KITTI bottom-center (`+Y` down) 3D IoU in `src/autoloop/eval/eval_3d.py` with fail-closed regression gating; build `src/autoloop/mining/critic_3d.py` checking 3D↔2D projection IoU, ghost/missed 3D, class conflicts, empty 3D boxes, and physical dimension priors; add sequence-isolated KITTI Object 3D exporter (`src/autoloop/data/kitti3d_export.py`); and ship lazy-imported `OpenPCDet` (primary) / `MMDet3D` (Plan B) adapters with Colab L4 scripts `04_smoke_test_pointpillars.py` and `05_train_pointpillars.py`.
- **Fail-Closed Guardrails & Rollback Trigger:** CCW polygon winding normalization tested on identical/rotated boxes (`IoU == 1.0`); `build_stage2_mining_queue()` raises on any `val`/`golden_test` sequence.

---

## ADR-013: `Qwen2.5-VL` Native Pixel Coordinate Mode & Lossless JSONL Recovery
- **Status:** Accepted
- **Risk Level:** medium
- **Evidence:** Live Colab L4 run (`vlm_critic_7b.jsonl`, `989` rows): `774/989` frames had `matched_same_class == 0` (`mean_disagree = 0.8869`), with `vlm_y1/y2` median collapsed to `66.0 / 85.5 px`. Inverting row 0's box `[355.212, 57.75, 525.366, 96.375]` by `(1000/1242, 1000/375)` yielded exact integers `[286, 154, 423, 257]`, proving `Qwen2.5-VL-7B` emits native pixel coordinates while `coord_mode="auto"` mistook frames with `max_x <= 1000` on ultra-wide `1242×375` KITTI images for `[0..1000]` normalized outputs.
- **Decision:** Add `resolve_vlm_coord_mode()` (`"pixel"` for `Qwen2.5-VL`, `"qwen1000"` for `Qwen2-VL`), align `build_vlm_critic_prompt()` coordinate instructions, tighten `coord_mode="auto"` to require `max_y > img_h or max_x > img_w` before scaling from `1000`, and add `rescale_qwen25_vlm_jsonl()` (`02_run_vlm_critic.py --rescale-existing`) to losslessly recover already-computed JSONL outputs in ~2 seconds with zero wasted Colab CU.
- **Fail-Closed Guardrails & Rollback Trigger:** Recovery only transforms rows whose inverted coordinates match exact integers within `1e-2` and stay inside image bounds, leaving native pixel rows untouched. Atomic `.tmp` + `os.replace()` write prevents partial file corruption.

---

## ADR-014: Scope Freeze, Unconfounded 1280px Ablation Controls, Canonical ONNX Eval & Stage 2 30-Min Go/No-Go Gate
- **Status:** Accepted
- **Risk Level:** low
- **Evidence:** Stage 1 (`v0.2.0`), 4D Offboard (`21/21` seqs, `840` tracks), Control Tower (`Views 01–09`), and `101` pytest tests are complete; Stage 1.1's `r2_vlm_nr_11l_1280` confounded pool size (`10%→20%`), VLM selection, and Night/Rain augmentation; `03_export_and_bench_onnx.py` previously scored ONNX via raw `YOLO.val()` instead of `ADR-007` `slice_eval.py`; Colab L4 runs `Python 3.13.18` + `torch 2.14.1+cu130` which risks `spconv`/`OpenPCDet` ABI stalls.
- **Decision:**
  1. **Freeze non-experimental surfaces:** Control Tower UI (`src/autoloop/ui/*`, `tool/`), 4D Offboard (`track4d.py`, canonical metric = track-weighted `0.0859 → 0.0067 m`, `-92.2%`), locked `vlm_critic_7b.jsonl` (do NOT re-run 7B GPU for ~1.4% fallback dims), and governance/docs/test churn are frozen until `v1.0.0` sign-off.
  2. **Require 4-rung unconfounded `1280px` ablation:** `seed10_11l_1280` (10%) → `r2_random_11l_1280` (20% random, no NR) vs `r2_vlm_only_11l_1280` (20% VLM-7B, no NR) → `r2_vlm_nr_11l_1280` (20% VLM-7B + Night/Rain).
  3. **Single canonical 2D metric:** Score all `.pt` and `.onnx` models via `slice_eval.py` (`ADR-007` ignore masking) at matching training resolution (`640px` / `1280px`); use `onnxruntime` strictly for latency/FPS.
  4. **Hard 30-min Stage 2 Go/No-Go gate:** Time-box Colab L4 `spconv`/`OpenPCDet` smoke testing to 30 wall-clock minutes (including `micromamba py311 + cu124` fallback); if it fails, classify Stage 2 as `Experimental` and ship `v1.0.0` on `2D + VLM-7B Ablation + Night/Rain OOD + 4D Offboard + ONNX`.
- **Alternatives Rejected:** Re-running `Qwen2.5-VL-7B` on GPU for 1.4% dimension delta; building a React/Three.js WebGL UI; open-ended debugging of `spconv` on `Python 3.13 / CUDA 13.0`; reporting unmasked Ultralytics `.val()` alongside `ADR-007` mAP.
- **Fail-Closed Guardrails & Rollback Trigger:** Enforced via `AGENTS.md` Rules `7–10` and `EXPERIMENTS.md` Limitations. Reopen frozen modules only for reproducible data-leakage or metric-correctness bugs.
