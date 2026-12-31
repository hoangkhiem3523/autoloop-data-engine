# AutoLoop 8-Week Master Plan (2–3h/Evening)

> **Active Execution Policy (`ADR-014`):** UI (`Views 01–09`), 4D Offboard (`840` tracks), `vlm_critic_7b.jsonl`, and test suite (`101` tests) are **FROZEN**. Current work is strictly limited to completing the 4-rung `1280px` Stage 1.1 Ablation and the 30-minute Stage 2 Go/No-Go smoke test before `v1.0.0` table lock.

## Hardware & Budget Allocation
- **Local Machine (0 CU):** RTX 3050 Laptop (4 GB VRAM), 16 GB RAM, `D:` 860 GB free, Python 3.11 + `uv`, Node 22.
  - Handles: data parsing, coordinate math, Auto-QC, uncertainty/depth filtering, Review Web Tool, FastAPI, ONNX local benchmarking, unit tests.
- **Colab Pro (200 CU / month — L4-first cost efficiency):**
  - Default GPU: **`L4 (24 GB)`** (skip expensive A100 unless needed; let jobs run longer at lower CU burn).
  - Stage 1 (`0 CU` spent locally on RTX 3050 — **DONE, `v0.2.0`**).
  - Stage 1.1 (L4): `Qwen2.5-VL-7B` 4-bit critic + `YOLO11l @ 1280` (`batch=4`) Night/Rain + ONNX GPU (`notebooks/01_colab_stage1_1_heavy_vlm_and_night_rain.ipynb`).
  - Stage 2 (L4): `PointPillars` 3D runs (`notebooks/02_colab_stage2_pointpillars_3d.ipynb`).
  - Buffer (>120 CU): ablations, SEA `visaitech` fine-tuning, retries.

---

## Stage 1 (Weeks 1–4): Multimodal 2D + LiDAR-Depth + VLM Closed-Loop MVP — **DONE (`v0.2.0`)**

| Week | Deliverables | Exit Criteria |
| :---: | :--- | :--- |
| **1** | Milestone 0 scaffold, configs, JSONL/manifest logging, verified KITTI geometry, frozen sequence split, KITTI Tracking download, Seed `YOLO11s` (10% pool). | **Done** — `EXPERIMENTS.md` (`seed10` `0.6303`). |
| **2** | Stage 1 local filter (entropy + LiDAR depth anomaly + Auto-QC) → gated `Qwen2.5-VL` critic on top 30% frames → temporal diversity selector (`stride >= 5`). | **Done** (code + Stage 1 gate); real `Qwen2.5-VL-7B` queued in Stage 1.1 L4 notebook. |
| **3** | Review-by-Exception Control Tower (`Views 01–09`, `DontCare [I]`, BEV 3D canvas) + AL vs Random rounds (with replay). | **Done** (`r2_al` champ `0.6479`; R3 gate caught regression). |
| **4** | ONNX FP32/INT8 benchmark, Slice Regression Gate, `nuScenes` Night/Rain OOD test, `v0.2.0` release & docs. | **Done** (`v0.2.0` tagged & pushed). |

## Stage 1.1 (`ADR-011`, `ADR-013`, `ADR-014`) — **4-Rung Unconfounded `1280px` Ablation (Active on Colab L4)**
- **Frozen inputs:** `docs/qc_guideline.md`, `DontCare`-masked `vlm_critic.py`, locked `vlm_critic_7b.jsonl` (never re-run for ~1.4% fallback dims), `domain_adapt.py` (`train_pool` only).
- **Mandatory 4-rung ablation (`YOLO11l`, `epochs=35, imgsz=1280, batch=4, patience=10, cos_lr=True, seed=42`):**
  1. `seed10_11l_1280` (`455` fr, 10% seed) — Done (`golden_test` `0.6273`; pending `nuScenes` OOD `1280px`).
  2. `r2_random_11l_1280` (`911` fr, 20% random control, no Night/Rain) — Queued in Cell 8.
  3. `r2_vlm_only_11l_1280` (`911` fr, 20% VLM-7B control, no Night/Rain) — Queued in Cell 8.
  4. `r2_vlm_nr_11l_1280` (`1,458` fr = 20% VLM-7B + `319` night + `228` rain) — Running in Cell 7.
- **Canonical ONNX Benchmark:** `03_export_and_bench_onnx.py` measures latency/FPS in `onnxruntime` and accuracy strictly via `slice_eval.py` (`ADR-007` ignore masking) at `1280px`.

## Stage 2 (`ADR-012`, `ADR-014`) — **Conditional 30-Minute Go / No-Go Gate**

- **UI Upgrade Status:** React/TypeScript/Three.js WebGL scissor UI is **CUT** — permanently replaced by frozen Control Tower View `06` BEV 3D canvas.
- **Hard 30-Minute Gate (Colab L4, `Python 3.13 / CUDA 13.0`):**
  - Minutes `0–5`: Test Cell 1 of `notebooks/02_colab_stage2_pointpillars_3d.ipynb` on Colab host env.
  - Minutes `5–25`: If `cp313`/`cu130` lacks `spconv` wheels, test isolated `micromamba` (`python=3.11 + torch cu124 + spconv-cu124`) with `TORCH_CUDA_ARCH_LIST="8.9"`.
  - **If PASS in ≤30 min:** Run `PointPillars` Seed (10%) → 3D↔2D Cross-Modal Critic → AL vs Random 3D comparison (`evaluate-3d` with `Person`/`DontCare` ignore masking).
  - **If FAIL >30 min:** **STOP IMMEDIATELY**, classify Stage 2 as `Experimental (Blocked by Colab Python 3.13 / CUDA 13.0 ABI)`, and close **`v1.0.0`** on `2D + VLM-7B Ablation + Night/Rain OOD + 4D Offboard + ONNX`.

---

## Plan-Checker Invariants (6 Failure Modes Prevented)
1. **No video-frame leakage:** Sequence-level split locked and asserted in code/tests.
2. **No adjacent-frame duplication:** `temporal_min_stride_frames = 5` enforced during AL selection.
3. **No model collapse / forgetting:** Human Gate required before promotion + replay mix ratio `1.0`.
4. **No KITTI coordinate sign flip:** Bottom-center camera convention tested both ways (`velo ↔ cam ↔ img`).
5. **No wasted Colab CU:** Debug locally at 0 CU; run VLM only on top 30% suspicious frames.
6. **No `OpenPCDet` compile lock-in:** Day 1 15-min smoke test + swappable `BaseDetector3D` adapter.
