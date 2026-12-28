# AutoLoop 8-Week Master Plan (2–3h/Evening)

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

## Stage 1.1 (`ADR-011`) — **Code, Tests & Colab L4 Notebook Ready**
- `docs/qc_guideline.md`, `DontCare`-masked `vlm_critic.py`, `domain_adapt.py` (Night/Rain + SEA `visaitech`), View `06` `DontCare`/`BEV` upgrades, and `notebooks/01_colab_stage1_1_heavy_vlm_and_night_rain.ipynb` (L4 run pending).

## Stage 2 (Weeks 5–8): 3D LiDAR–Camera Closed-Loop & Multi-Frame Engine — **Foundation Ready**

| Week | Deliverables | Exit Criteria |
| :---: | :--- | :--- |
| **5** | Day 1 15-min Colab L4 smoke test (`spconv-cu124` + `OpenPCDet`) → 3D Seed `PointPillars` (10% pool). | 1-epoch smoke test passes (else switch to Plan B adapter); 3D baseline logged. |
| **6** | 3D↔2D Cross-Modal Critic + upgraded temporal Track Auto-QC (ID-switch, teleport, size jitter, M45-style density/L-shape checks). | High-precision disagreement flags verified on synthetic + real KITTI frames. |
| **7** | 3D Review Engine: Web Worker BEV spatial index + single WebGL scissor canvas + Track-Local Multi-Sweep (`±2`) + inline Confirm bar. | Chrome Performance Trace before/after benchmark (<50 ms ID switch target). |
| **8** | 3D Active Learning rounds vs Random 3D baseline + complete trade-offs & failures report. | Final `EXPERIMENTS.md`, charts, and release demo published. |

---

## Plan-Checker Invariants (6 Failure Modes Prevented)
1. **No video-frame leakage:** Sequence-level split locked and asserted in code/tests.
2. **No adjacent-frame duplication:** `temporal_min_stride_frames = 5` enforced during AL selection.
3. **No model collapse / forgetting:** Human Gate required before promotion + replay mix ratio `1.0`.
4. **No KITTI coordinate sign flip:** Bottom-center camera convention tested both ways (`velo ↔ cam ↔ img`).
5. **No wasted Colab CU:** Debug locally at 0 CU; run VLM only on top 30% suspicious frames.
6. **No `OpenPCDet` compile lock-in:** Day 1 15-min smoke test + swappable `BaseDetector3D` adapter.
