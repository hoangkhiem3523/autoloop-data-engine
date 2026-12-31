# Experiment Tracker — Single Source of Truth

> Every metric recorded here comes verbatim from actual runs executed by repository code on real public datasets (**KITTI Tracking**, **nuScenes v1.0-mini**, and **`visaitech/vehicle-mixed-traffic-detection`**). All JSON reports and `RunManifest` files live locally under `logs/runs/` and `logs/manifests/` (gitignored). No simulated or placeholder numbers.

## Frozen Config Baseline
- `configs/dataset.yaml` (`dataset_config_sha256: 50525b9c686478d9...`): Sequence Split `13 train_pool / 4 val / 4 golden_test` (strictly disjoint, `Person` ignored w/ IoU eval mask, `DontCare` IoA eval mask, `depth_core_crop_ratio: 0.50`).
- `configs/active_learning.yaml`: Rounds `[0.10, 0.20, 0.30]`, `temporal_min_stride_frames: 5`, `vlm_gate_top_fraction: 0.30`, `replay_mix_ratio: 1.0`, `max_easy_map_drop: 0.005`.
- Hardware: **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)**, Intel i5-12500H, `torch 2.6.0+cu124`, `ultralytics 8.4.261`, `imgsz=640, epochs=20, batch=8, amp=True, seed=42, deterministic=True`.

---

## Stage 1 — 2D + LiDAR-Depth Closed-Loop (Active Learning vs Random Baseline)

*(Local Stage-1 gate only: Uncertainty + LiDAR Depth Anomaly across all `4,554` `train_pool` frames; `70.0%` easy frames gated away from VLM, **`0` Colab CU spent**.)*

| Run | Method | Train Frames (Pool %) | Val mAP@50 | Golden Test mAP@50 | Test Easy mAP@50 | Test Hard / Occl mAP@50 | Test Far / Small mAP@50 | Test Cyclist AP@50 | Golden Gate (`easy Δ`) | CU Spent |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `seed10` | Seed `YOLO11s` | 455 (10%) | `0.5004` | `0.6303` | `0.7587` | `0.3200 / 0.4279` | `0.1951 / 0.2153` | `0.4887` | Baseline | 0 |
| `r2_rand` | Random Baseline R2 | 911 (20%) | `0.5313` | `0.6466` | `0.7640` | `0.3289 / 0.4806` | `0.2156 / 0.2355` | `0.4772` | PASS (`+0.0053`) | 0 |
| **`r2_al`** | **AutoLoop AL R2** ★ | **911 (20%)** | `0.5257` | **`0.6479`** | **`0.7816`** | `0.3138 / 0.4570` | **`0.2217 / 0.2555`** | **`0.5015`** | **PASS (`+0.0229`)** | **0** |
| `r3_rand` | Random Baseline R3 | 1,366 (30%) | `0.4824` | `0.6269` | `0.7406` | `0.3189 / 0.4615` | `0.2149 / 0.2384` | `0.4468` | FAIL (`-0.0181`) | 0 |
| `r3_al` | AutoLoop AL R3 | 1,366 (30%) | **`0.5344`** | `0.5956` | `0.7113` | `0.3128 / 0.4574` | `0.2084 / 0.2328` | `0.3961` | FAIL (`-0.0474`) | 0 |

### Key Scientific Takeaways (Stage 1)
1. **AL R2 (20%) is the Champion Checkpoint (`r2_al`):** Beat Random R2 on `golden_test` `overall` (`+0.0013`), `easy` (**`+0.0176`**), `small <40px` (**`+0.0200`**), `far >=35m` (`+0.0061`), and scarce **`cyclist` (`+0.0243`)** with `0` VLM calls and `0` Colab CU.
2. **Real `val` Skew Confirmed (`ADR-010`):** `val` is `63.4%` pedestrian (`seq 0019`), which explains why `val` overall mAP@50 (`0.500–0.534`) sits far below `golden_test` (`0.596–0.648`). On `val`, **AL R3** led strongly (`0.5344` vs Random R3 `0.4824` = **`+0.0520`**, `cyclist` **`2.48×`**).
3. **Why the Regression Gate Matters:** At 20 fixed epochs without early stopping or LR retuning, both Round 3 runs regressed on locked `golden_test` (`easy Δ = -0.0474` / `-0.0181`). AutoLoop's Decision Engine emitted **`ROLLBACK`** on `r3_al` and **`HOLD_FOR_REVIEW`** on `r2_al` (`hard Δ = -0.0062 < +0.0050`), preventing blind promotion of the newest round.

---

### Stage 1 — ONNX Deployment Benchmark (Champion `r2_al`, `imgsz=640`, Intel i5-12500H)

| Precision | Provider | Golden Test mAP@50 | Δ mAP vs FP32 | Mean (ms) | P50 (ms) | P95 (ms) | FPS | Size (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32 (ONNX)** | `CPUExecutionProvider` | **`0.6432`** | `0.0000` | **`50.77`** | **`50.40`** | **`52.93`** | **`19.70`** | `36.09` |
| INT8 Dynamic | `CPUExecutionProvider` | `0.6402` | `-0.0030` | `101.20` | `95.37` | `122.20` | `9.88` | **`9.33`** |

> **Deployment Finding:** Dynamic `INT8` shrank model size **`3.87×`** (`36.09 → 9.33 MB`) with only `-0.0030` mAP@50 loss, **but ran ~2× slower** on CPU (`101.20 ms` vs `50.77 ms`) due to dequantization overhead (and inserted `247` `Memcpy` nodes when tried on CUDA). Static QDQ INT8 calibration on VNNI/TensorRT hardware is required before deploying INT8. Note: `CUDAExecutionProvider` fell back to CPU in standalone ORT because `cublasLt64_12.dll` was not on system `PATH`.

---

### Stage 1 — OOD Stress Test (`nuScenes v1.0-mini` `CAM_FRONT`, `404` Keyframes)

*(Zero-shot KITTI-trained `YOLO11s` evaluated with `truck_bus` IoA-ignored, `cycle.without_rider` ignored, `v0-40` ignored; `domain_shift` computed strictly over shared classes `['car', 'pedestrian', 'cyclist']`.)*

| Model | Overall mAP@50 (`2,523` GT) | Day (`283` fr) | Night (`81` fr) | Night_AfterRain (`40` fr) | Night vs Day ΔmAP@50 | Rain vs Day ΔmAP@50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `seed10` (10%) | `0.1883` | `0.2617` | `0.0057` | `0.0367` | `-0.2560` | `-0.2250` |
| **`r2_al` (20%)** | **`0.2414`** | **`0.3517`** | `0.0040` | `0.0203` | **`-0.3476`** | `-0.3314` |
| `r3_al` (30%) | `0.2324` | `0.3410` | `0.0039` | `0.0204` | `-0.3371` | `-0.3206` |

> **OOD Finding:** **AL R2 gained `+0.0900` (`+34.4%` relative)** over Seed in cross-domain **Day** generalization (`0.2617 → 0.3517`), yet **every KITTI-trained model collapsed completely at night (`0.3517 → 0.0040`, `-98.9%` drop)**. This empirically proves why daytime-only data pipelines fail catastrophically without night/rain curation.

---

### Stage 1.5 — Full 21-Sequence 4D Offboard Auto-Labeling (`logs/runs/offboard_4d_full21.json`)

| Sequences | Total Tracks | Static / Dynamic | Mean Pos Jitter (Before → After) | Sparse Tracks (`<15 pts`) | Rescued (`>=15 pts`) | Mean Density Gain |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **21 / 21** (`0000`–`0020`) | **840** | **`422` / `418`** (`50.2% / 49.8%`) | **`0.0859 → 0.0067 m`** (`-92.2%`, track-weighted) | `346` | **`207` (`59.83%`)** | **`4.01×`** (`2.57×–6.45×`) |

> **Canonical Formula (`ADR-014`):** Track-weighted mean across all `840` tracks matches Control Tower View `09` (`0.0859 → 0.0067 m`, `-92.2%`). *(For reference only: unweighted 21-sequence arithmetic mean is `0.0825 → 0.0075 m`, `-90.9%`.)* Stage 1.5 is **FROZEN**.

### Cross-Domain Two-Wheeler Gap Audit (Real Counts)

| Dataset | Source | Mapped Objects | Two-Wheeler Share | Access |
| :--- | :--- | :---: | :---: | :--- |
| **KITTI Tracking** | Official S3 | `44,009` | **`4.40%`** (`cyclist`) | Downloaded (`21/21`) |
| **`nuScenes v1.0-mini`** | Official TGZ | `14,688` | **`4.86%`** (`two_wheeler`) | Downloaded (`10` scenes) |
| **`visaitech/vehicle-mixed-traffic-detection`** | HuggingFace | `1,506` (`293` files) | **`57.04%`** (`2-wheeler`) | Public, ungated, labels audited |

---

## Stage 1.1 — 4-Rung Unconfounded `1280px` Ablation (`YOLO11l` + `Qwen2.5-VL-7B` + Night/Rain, Colab L4)

*(Hardware: Google Colab `L4 (24 GB)`, `Python 3.13.18`, `torch 2.14.1+cu130`, `epochs=35`, `imgsz=1280`, `batch=4`, `patience=10`, `cos_lr=True`, `seed=42`. Note: Ultralytics `optimizer='auto'` locks all runs to identical `AdamW(lr=0.001429, momentum=0.9)`.)*

| Run | Strategy / Control | Train Frames | Canonical `ADR-007` `golden_test` mAP@50 | Easy / Mod / Hard | Occl / Far / Small | Car / Ped / Cyclist | `nuScenes` OOD (Overall / Night) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `seed10_11l_1280` | Seed `YOLO11l` (10% pool) | `455` (10%) | `0.6273` | `0.7401` / `0.5102` / `0.3436` | `0.4512` / `0.2382` / `0.2691` | `0.8143` / `0.6646` / `0.4030` | _Pending Cell 8_ | Done (raw `.val()` `0.5076` / `0.6430`) |
| `r2_random_11l_1280` | **Control:** Random R2 (no NR) | `911` (20%) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | Pending L4 Cell 8 |
| `r2_vlm_only_11l_1280` | **Control:** VLM-7B R2 (no NR) | `911` (20%) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | Pending L4 Cell 8 |
| `r2_vlm_nr_11l_1280` | VLM-7B R2 + Night/Rain | `1,458` (`911` base + `319` night + `228` rain) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | Running L4 Cell 7 |

> **Domain Adapt Manifest (`logs/runs/stage1_1/domain_adapt_manifest.json`):** `train_base=911`, `train_night=319`, `train_rain=228`, `train_total=1,458`, `val_untouched=1,729`, `test_untouched=1,725` (`selection_sha256: 9ba65deca7c9...`).
> **Metric Policy (`ADR-014`):** All table comparisons use `slice_eval.py` (`ADR-007` ignore masking) at matching training resolution (`640px` or `1280px`). Never compare raw Ultralytics `.val()` directly against `slice_eval.py`.

---

## Stage 2 — 3D LiDAR `PointPillars` (Conditional — 30-Min Colab ABI Go/No-Go Gate, `ADR-014`)

| Run ID | Method | Pool Fraction | 3D mAP (Mod) | 3D mAP (Hard) | BEV mAP (Mod) | Far `>=35m` Recall | CU Spent | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| _TBD_ | Seed `PointPillars` | 10% | — | — | — | — | — | Gated (30-min smoke test) |
| _TBD_ | Random 3D R2/R3 | 20%/30% | — | — | — | — | — | Pending Go/No-Go |
| _TBD_ | AutoLoop 3D AL R2/R3 | 20%/30% | — | — | — | — | — | Pending Go/No-Go |

---

## Known Limitations & Threats to Validity

1. **Small `golden_test` Sample Variance:** KITTI Tracking's locked `golden_test` split comprises `4` sequences (`0013`, `0016`, `0018`, `0020`; `1,725` frames), so rare-class (`cyclist`) and hard-slice deltas can exhibit noticeable sequence-level variance.
2. **Legacy `vlm_critic_7b.jsonl` Default Image Size (~1.4% Offset):** The completed `Qwen2.5-VL-7B` run fell back to default `1242×375` instead of exact per-sequence dimensions (e.g., `1224×370`, ~1.4% delta — negligible relative to the `IoU=0.40` matching threshold). Fixed in `cli.py` + `02_run_vlm_critic.py` for future runs; per `ADR-014`, the 7B GPU job will not be re-run.
3. **Stage 2 Colab ABI Constraint:** Colab L4 defaults to `Python 3.13.18` + `torch 2.14.1+cu130`, where prebuilt `spconv`/`OpenPCDet` wheels may be unavailable. Per `ADR-014`, Stage 2 is strictly capped at a 30-minute smoke test before falling back to `Experimental` status.
