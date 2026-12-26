# AutoLoop 8-Week Master Plan (2–3h/Evening)

## Hardware & Budget Allocation
- **Local Machine (0 CU):** RTX 3050 Laptop (4 GB VRAM), 16 GB RAM, `D:` 860 GB free, Python 3.11 + `uv`, Node 22.
  - Handles: data parsing, coordinate math, Auto-QC, uncertainty/depth filtering, Review Web Tool, FastAPI, ONNX local benchmarking, unit tests.
- **Colab Pro (200 CU / month):**
  - Stage 1 (~13 CU): 6× `YOLO11s` runs on T4 + gated `Qwen2.5-VL` critic on L4.
  - Stage 2 (~25 CU): 6× `PointPillars` runs on L4.
  - Buffer (>150 CU): ablations, VLM LoRA experiments, retries.

---

## Stage 1 (Weeks 1–4): Multimodal 2D + LiDAR-Depth + VLM Closed-Loop MVP

| Week | Deliverables | Exit Criteria |
| :---: | :--- | :--- |
| **1** | Milestone 0 scaffold, configs, JSONL/manifest logging, verified KITTI geometry, frozen sequence split, KITTI Tracking download, Seed `YOLO11s` (10% pool). | `ruff` + `pytest` green; split manifest locked; Seed baseline logged in `EXPERIMENTS.md`. |
| **2** | Stage 1 local filter (entropy + LiDAR depth anomaly + Auto-QC) → gated `Qwen2.5-VL` critic on top 30% frames → temporal diversity selector (`stride >= 5`). | Acquisition scores computed; VLM runs on ≤30% frames; sample failure report inspected. |
| **3** | Review-by-Exception web tool (FastAPI + React/TS, LiDAR overlay, VLM hints, keyboard shortcuts) + 3 AL rounds vs 3 Random rounds (with replay). | AL curve beats or matches Random at lower label budget; all runs have `RunManifest`. |
| **4** | ONNX FP32/FP16/INT8 export & local RTX 3050 / CPU benchmark, Slice Regression Gate, `nuScenes` Night/Rain OOD test, README & live demo. | Automated gate checks `Easy` drop ≤ 0.5%; Stage 1 portfolio release tagged. |

## Stage 2 (Weeks 5–8): 3D LiDAR–Camera Closed-Loop & Multi-Frame Engine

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
