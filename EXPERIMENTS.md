# Experiment Tracker — Single Source of Truth

> Every metric recorded here must link to an actual `logs/manifests/<run_id>.json` produced by the repository code. Do not commit estimated or placeholder metrics.

## Frozen Config Baseline
- `configs/dataset.yaml` — Sequence Split: `13 train_pool / 4 val / 4 golden_test`
- `configs/active_learning.yaml` — Rounds: `[0.10, 0.20, 0.30]`, `temporal_min_stride_frames: 5`, `vlm_gate_top_fraction: 0.30`

---

## Stage 1 — 2D + LiDAR-Depth + VLM Closed-Loop

| Run ID | Method | Pool Fraction | Val mAP@50 | Golden Test mAP@50 | Hard/Occl mAP@50 | Easy mAP@50 | VLM Calls (%) | CU Spent | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| _TBD_ | Seed `YOLO11s` | 10% | — | — | — | — | 0% | — | Pending |
| _TBD_ | Random Baseline R2 | 20% | — | — | — | — | 0% | — | Pending |
| _TBD_ | Random Baseline R3 | 30% | — | — | — | — | 0% | — | Pending |
| _TBD_ | AutoLoop AL R2 | 20% | — | — | — | — | ≤30% | — | Pending |
| _TBD_ | AutoLoop AL R3 | 30% | — | — | — | — | ≤30% | — | Pending |

### Stage 1 — ONNX Deployment Benchmark (RTX 3050 Laptop 4 GB & i5-12500H)

| Run ID | Format | Precision | Golden Test mAP@50 | Δ mAP vs FP32 | Latency (ms/img) | FPS | Size (MB) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| _TBD_ | ONNX Runtime | FP32 | — | 0.000 | — | — | — | Pending |
| _TBD_ | ONNX Runtime | FP16 | — | — | — | — | — | Pending |
| _TBD_ | ONNX Runtime | INT8 (Calib) | — | — | — | — | — | Pending |

### Stage 1 — OOD Stress Test (`nuScenes v1.0-mini` Night / After-Rain)

| Run ID | Model | Day mAP@50 | Night mAP@50 | Night_AfterRain mAP@50 | Notes | Status |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| _TBD_ | Seed vs AL R3 | — | — | — | Evaluate domain-shift resilience | Pending |

---

## Stage 2 — 3D LiDAR–Camera Closed-Loop (`PointPillars`)

| Run ID | Method | Pool Fraction | 3D mAP (Mod) | 3D mAP (Hard) | BEV mAP (Mod) | Far `>=35m` Recall | CU Spent | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| _TBD_ | Seed `PointPillars` | 10% | — | — | — | — | — | Pending |
| _TBD_ | Random 3D R2/R3 | 20%/30% | — | — | — | — | — | Pending |
| _TBD_ | AutoLoop 3D AL R2/R3 | 20%/30% | — | — | — | — | — | Pending |

### Stage 2 — 3D Multi-Frame Viewer Performance Benchmark

| Scenario | Change ID (ms) | Toggle Multi-Frame (ms) | Sustained FPS | Peak JS/GPU Heap | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Full-Scene Unmount | — | — | — | — | Pending |
| ROI Scissor Keep-Alive + Web Worker | — | — | — | — | Pending |
