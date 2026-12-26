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
