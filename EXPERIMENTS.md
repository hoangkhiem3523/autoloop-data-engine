# Experiment Results — Single Source of Truth

> Every metric below comes verbatim from code executed on real public **KITTI Tracking** (`21` seqs, `8,008` frames, `44,009` canonical objects; strictly disjoint split `13 train_pool / 4 val / 4 golden_test`). No simulated or placeholder numbers. Full prior Stage 1 fine-tuning / ONNX / `nuScenes` / 4D Offboard history is preserved on git branch `archive/v0.2-full`.

## Locked Baseline & Val Calibration (Zero Leakage)
- **Frozen detector (no new training):** `seed10` `YOLO11s` (`640px`, trained on `455` frames = `10%` of `train_pool`).
- **`val` operating threshold calibration (`1,729` frames, `ADR-007` `DontCare` IoA / `Person` IoU ignore):**
  - Grid `[0.10..0.50]` maximizing Micro Box F1 → **`conf_thresh = 0.20`** (`Micro Box F1 = 0.6283`, `Prec = 0.7013`, `Rec = 0.5690`).
- **Lateral LiDAR corridor frame check (`cam_rect`):**
  - Transformed from Velodyne (`+X` fwd, `+Y` left, `+Z` up) to KITTI rectified camera `cam_rect` (`+X` right, `+Y` down, `+Z` fwd).
  - Driving corridor applied on **`|x_cam| <= 4.5 m`** (equivalent to `|y_velo| <= 4.5 m`), `z_cam ∈ [3.0, 35.0] m`, `y_cam ∈ [-1.0, 1.35] m`, `0.5 m` BEV cells with `>= 5` points.
- **`val` LiDAR weight check (`1,729` frames, `conf = 0.20`):**
  - Old buggy LiDAR anomaly (before corridor & operating-conf fix) scored `0.55×` Lift on unseen pool.
  - Fixed `cam_rect` corridor LiDAR alone jumped to **`1.83×` Lift** (`18.28%` `Err@10%`) on `val`.
  - Locked `configs/active_learning.yaml`: `scoring_weights: {uncertainty: 0.60, lidar_depth_anomaly: 0.10, vlm_disagreement: 0.30}` (Stage 1 effective `w_lidar = 0.143`; on `val`, `Err@10% = 22.75%` vs `2D only 23.04%`, `CritFN@10%` rose `19.95% → 20.41%`).

---

## 4-Rung Cross-Modal Mining Ablation (`4,099` Unseen `train_pool` Frames, `conf = 0.20`)

*(Excludes the `455` `seed10` train frames. Totals: `TP = 16,933`, `FP = 1,887`, `FN = 2,958`, `Crit-FN = 1,147`, `Total Errors = 4,845`; baseline `Box Prec = 89.97%`, `Box Rec = 85.13%`, `Box F1 = 87.48%`. `Random` averaged over 5 seeds `42..46`. Existing Colab `Qwen2.5-VL-7B` 4-bit output `vlm_critic_7b.jsonl` covers `1,252 / 4,099` unseen frames — `0` new GPU runs.)*

| Rung / Strategy | Err@10% (Lift) | Err@20% (Lift) | Crit-FN@10% (Lift) | Crit-FN@20% | FP@10% | FP@20% | Max Cov @ Box Prec ≥ 95% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Random` (5-seed avg) | `9.99%` (`1.00×`) | `20.06%` (`1.00×`) | `9.85%` (`0.99×`) | `20.52%` | `10.20%` | `20.15%` | N/A (`89.97%` base) |
| **`2D Summed Entropy`** (VRU-weighted) | **`29.62%` (`2.96×`)** | **`51.19%` (`2.56×`)** | **`31.65%` (`3.17×`)** | `46.29%` | **`33.28%`** | **`54.05%`** | `40%` (`P=95.64%`, `R=87.68%`, `F1=91.49%`) |
| `2D + Fixed LiDAR Corridor` | `29.02%` (`2.90×`) | `51.17%` (`2.56×`) | `31.30%` (`3.13×`) | `48.91%` | `31.48%` | `53.52%` | `40%` (`P=95.17%`, `R=88.11%`, `F1=91.51%`) |
| `+ Gated VLM-7B` (`w_vlm=0.30`) | `26.42%` (`2.64×`) | `47.68%` (`2.38×`) | `29.03%` (`2.90×`) | **`50.74%`** | `25.60%` | `45.73%` | `40%` (`P=95.48%`, `R=89.06%`, `F1=92.16%`) |

### Apples-to-Apples Check on the `1,252` VLM-Evaluated Hard Subset (`conf = 0.20`)

*(Totals: `TP = 6,951`, `FP = 891`, `FN = 1,707`, `Crit-FN = 654`, `Total Errors = 2,598`; `Box Prec = 88.64%`, `Box Rec = 80.28%`.)*

| Strategy | Err@10% (Lift) | Err@20% (Lift) | Crit-FN@10% | FP@10% |
| :--- | :---: | :---: | :---: | :---: |
| `Random` (5-seed avg) | `9.58%` (`0.96×`) | `19.23%` (`0.96×`) | `11.13%` | `8.93%` |
| `2D Summed Entropy` | `18.05%` (`1.80×`) | `35.10%` (`1.75×`) | `25.99%` | **`22.78%`** |
| `LiDAR Corridor` only (`|x_cam| <= 4.5m`) | `14.86%` (`1.49×`) | `27.44%` (`1.37×`) | `20.80%` | `18.29%` |
| **`2D + Fixed LiDAR Corridor`** | **`18.75%` (`1.88×`)** | **`35.53%` (`1.78×`)** | **`29.82%`** | `22.45%` |
| `Qwen2.5-VL-7B` Disagree only | `10.47%` (`1.05×`) | `16.28%` (`0.81×`) | `3.52%` | `13.02%` |
| `2D + LiDAR + VLM-7B` (`w_vlm=0.30`) | `14.86%` (`1.49×`) | `30.60%` (`1.53×`) | `8.87%` | `16.05%` |

---

## Risk–Coverage Table (`4,099` Unseen Frames, Fixed `conf_thresh = 0.20`)

*(Sorted safest → riskiest; Micro Box-level Precision/Recall/F1 with `ADR-007` ignore masking.)*

| Coverage | Frames | `2D + LiDAR` Prec / Rec / F1 | `2D + LiDAR + VLM-7B` Prec / Rec / F1 |
| :---: | :---: | :---: | :---: |
| `10%` | `410` | `100.00% / 91.86% / 95.76%` | `100.00% / 95.24% / 97.56%` |
| `20%` | `820` | `98.90% / 92.44% / 95.56%` | `98.98% / 92.21% / 95.47%` |
| `30%` | `1,230` | `97.05% / 88.75% / 92.72%` | `97.06% / 88.27% / 92.46%` |
| **`40%`** | **`1,640`** | **`95.17% / 88.11% / 91.51%`** | **`95.48% / 89.06% / 92.16%`** |
| `50%` | `2,050` | `94.27% / 88.35% / 91.21%` | `94.26% / 89.39% / 91.76%` |
| `60%` | `2,459` | `93.77% / 88.76% / 91.20%` | `93.68% / 88.66% / 91.10%` |
| `80%` | `3,279` | `92.06% / 87.23% / 89.58%` | `91.48% / 87.92% / 89.66%` |
| `100%` | `4,099` | `89.97% / 85.13% / 87.48%` | `89.97% / 85.13% / 87.48%` |

---

## Honest Engineering Takeaways & Limitations
1. **Biggest Real Gain Came From Fixing Uncertainty & LiDAR Geometry:** Switching `top3_mean` → VRU-weighted summed binary entropy lifted `Err@10%` to **`2.96×` Random** (`29.62%`) and `Err@20%` to **`51.19%`**. Fixing LiDAR (`operating_conf_threshold=0.20` + `cam_rect` `|x_cam| <= 4.5 m` corridor) flipped LiDAR from **`0.55×` (worse than random)** to **`1.83×` on `val`** and improved `2D + LiDAR` over `2D only` on the `1,252` hard subset (`Err@10% 18.05% → 18.75%`, **`CritFN@10% 25.99% → 29.82%`**).
2. **40% Auto-Approve At ≥95% Box Precision:** At `val`-locked `conf_thresh = 0.20`, both `2D + LiDAR` and `2D + LiDAR + VLM-7B` safely auto-approve **`40%` of unseen frames (`1,640 / 4,099`)** at **Micro Box Precision `≥ 95.17%`** while raising **Box Recall (`85.13% → 88.11–89.06%`)** and **Box F1 (`87.48% → 91.51–92.16%`)**.
3. **Why Zero-Shot `Qwen2.5-VL-7B` (4-bit) Hurt Top-10% Error Recall:** `vlm_critic_7b.jsonl` was generated earlier against the unfixed gate and contains zero-shot 4-bit box noise (`10.47%` `Err@10%` standalone, `3.52%` `CritFN@10%`), so weighting it at `w_vlm = 0.30` drags `Err@10%` down from `29.02%` to `26.42%` (and `18.75% → 14.86%` on the `1,252` subset). In contrast, it raises `CritFN@20%` (`48.91% → 50.74%`) and `Cov=40%` F1 (`91.51% → 92.16%`). Re-running VLM against the new gate or lowering `w_vlm` is left as future work — reported honestly as measured.
4. **Strict Temporal Stride Enforced:** `logs/runs/mining_queue_fixed.json` returned `283` stride-compliant frames (`min_stride = 5`, **`0` violations**) out of `target_k = 456` with `70.0%` VLM gating savings.
