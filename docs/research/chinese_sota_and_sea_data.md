# Chinese Autonomous Driving SOTA & Multi-Domain SEA Data Strategy

> Research report synthesized for **AutoLoop Data Engine** (`autoloop-data-engine`), bridging
> production-grade **Chinese AD Closed-Loop Data Engines** with **Vietnamese / Southeast Asian**
> dense-motorbike and adverse-weather perception challenges.

---

## 1. What Chinese AD Leaders ("Pháp sư Trung Hoa") Actually Built

Between 2024 and 2026, top Chinese OEMs and Tier-1s decisively moved away from brute-force
"more frames + manual labeling" toward **semantic curation, 4D offboard auto-labeling, and
compressed closed-loop iteration cycles** (10–20 TB/day per test vehicle makes blind labeling
economically impossible).

| Organization | Signature Stack | Key Engineering Pattern | Direct Mapping to AutoLoop |
| :--- | :--- | :--- | :--- |
| **Huawei Qiankun ADS** | GOD (General Obstacle Detection) + WEWA cloud world model | Cross-brand data flywheel + unified cloud foundation model separating rare obstacles from common vehicles | Unified cross-domain taxonomy + **Open-vocab VLM Critic** (`Qwen2.5-VL`) catching classes outside fixed detectors |
| **Li Auto** | **DriveVLM** + AD Max dual-system + 200+ semantic triggers | Fast neural backbone (`<50ms`) paired with slow cognitive VLM only on ambiguous corner cases; natural-language log mining | **Two-Stage Mining Gate** (`stage1_filter.py`): 0-CU cheap gate filters 70% easy frames; VLM Critic runs only on top 30% |
| **Horizon Robotics** | **Sparse4D v1–v3** (IEEE TPAMI) | Sparse temporal 4D anchor propagation across frames instead of dense BEV grids → real-time 3D MOT at low compute | **Track-Local Multi-Sweep** (`offboard/track4d.py`): processes ~500–2,000 cropped points per track instead of 307k–1.5M global points |
| **OpenDriveLab** | **UniAD / VAD / SparseDrive** | Planning-oriented, end-to-end sparse perception + tight evaluation metrics across failure slices | **Slice-Based Evaluation & Regression Gate** (`eval/slice_eval.py`): refuses promotion if `Easy` drops > `0.5%` |
| **Megvii (CBGS)** | Class-Balanced Grouping and Sampling | Rebalances severe long-tail skew (cars vs cyclists/motorcycles) during sampling so rare VRU classes don't starve | Directly solves **KITTI's 4.4% cyclist vs VinFast's ~50% `two_wheeler` skew** during Active Learning |

---

## 2. The 4D Offboard Auto-Labeling Blueprint (`src/autoloop/offboard/track4d.py`)

Modern Chinese & Waymo offboard auto-labelers outperform online models because they can see
**past AND future frames** ($t - k \dots t + k$) for every track:

1. **Static vs. Dynamic Separation:** Estimate 3D speed per track via a 6-state Constant-Velocity
   Kalman Filter (`[x, y, z, vx, vy, vz]`). Tracks with `median_speed > 0.5 m/s` are tagged
   `dynamic`; parked vehicles and static infrastructure are tagged `static`.
2. **Bidirectional RTS Kalman Smoothing:** After the forward Kalman pass, run the exact
   **Rauch-Tung-Striebel (RTS)** backward pass:
   $$G_k = P_{k|k} F_k^T P_{k+1|k}^{-1}, \qquad \hat{x}_{k|N} = \hat{x}_{k|k} + G_k (\hat{x}_{k+1|N} - \hat{x}_{k+1|k})$$
   Combined with **circular yaw unwrapping** (`np.unwrap` → smooth → `arctan2(sin, cos)`) and
   **median `(h, w, l)` dimension locking**, this removes frame-to-frame box jitter and yaw flips.
3. **Track-Local Multi-Sweep Aggregation (Motion-Smear Free):**
   Instead of transforming 1.5M global LiDAR points across 5 frames via `ego_pose` (which still
   smears fast-moving cars!), AutoLoop transforms each neighbor scan $j \in [t-2, t+2]$ into **frame
   $j$'s canonical box-local frame** and crops tightly around `[l, w, h] + margin`.
   - **Cancels both ego-motion and rigid object motion automatically.**
   - **~500× fewer points** rendered/processed → runs smoothly in-browser (WebGL 60 FPS) and offline.

---

## 3. Solving KITTI's Two Blind Spots: 3-Pillar Multi-Domain Data Strategy

Real `autoloop eda` on **KITTI Tracking** (`21` seqs, `8,008` frames, `44,009` canonical objects)
exposed two huge domain gaps relative to **Vietnam / VinFast urban driving**:
- **Gap 1 — Adverse Lighting & Weather:** KITTI Tracking is nearly 100% daytime clear weather.
- **Gap 2 — Extreme Two-Wheeler Density:** In VinFast's Job 349, `two-wheels` accounted for
  **93 / 187 tracks (~50%)**. In KITTI Tracking, `cyclist` is only **1,938 / 44,009 (4.4%)**.

| Pillar | Dataset | Role in AutoLoop | Access / Status |
| :---: | :--- | :--- | :--- |
| **1** | **KITTI Tracking** (`21` seqs, `8,008` fr) | Primary Stage 1 (2D+LiDAR+VLM) & Stage 2 (3D `PointPillars` + 4D RTS Offboard) | **Downloaded & Extracted (`21/21` image_02, `21/21` velodyne)** |
| **2** | **`nuScenes v1.0-mini`** (`10` scenes, `404` samples) | **OOD Night / Night_AfterRain** stress test + 6-cam geometry + `motorcycle`/`bicycle` taxonomy check | Direct official URL (`https://www.nuscenes.org/data/v1.0-mini.tgz`, 3.88 GB, zero login) — handled by `autoloop download-nuscenes` & `eda-nuscenes` |
| **3** | **SEA / India / China Dense Motorbike Sets** | Domain adaptation & class-balanced sampling for chaotic scooter swarms | Cataloged & validated in `src/autoloop/data/sea_motorbike.py` (see table below) |

### Dense Motorbike Dataset Catalog (Verified Public Sources)

| Dataset | Source | Verified Two-Wheeler Share / Status |
| :--- | :--- | :--- |
| **`visaitech/vehicle-mixed-traffic-detection`** | HuggingFace (**public, ungated, zero login** — `802` files, YOLO format) | **Audited locally (`293` label files, `0` malformed):** `2-wheeler: 859` (**`57.04%`**!), `4-wheeler: 391`, `3-wheeler: 217`, `pedestrian: 39` (~**13×** higher than KITTI `4.4%` & nuScenes `4.86%`) |
| **`thirdeyelabs/indian-road-dataset`** | HuggingFace (listing public, **download HTTP 401 — gated/agreement required**) | Requires HuggingFace token & dataset agreement before fetching `annotations/detection.json` |
| **Da Nang Urban Traffic Dataset** | Academic (TechScience) | **23,000 images / 1.1M boxes** of dense Vietnamese urban motorbikes |
| **HCMC Traffic / Vietnamese Vehicles** | Kaggle (`~/.kaggle/kaggle.json`) | Ho Chi Minh City mixed traffic pre-formatted for YOLO |
| **Huawei ONCE** | OpenDataLab / `once-for-auto-driving.github.io` | Large-scale Chinese urban **3D LiDAR + multi-camera** (dense e-bikes, scooters, night/rain) |

### Full 21-Sequence Real KITTI 4D Offboard Result (`logs/runs/offboard_4d_full21.json`)
- **840 / 840 tracks** (OxTS ENU world-frame RTS + `±2` Track-Local Multi-Sweep):
  - **Static / Dynamic:** `422` static (`50.2%`) / `418` dynamic (`49.8%`)
  - **Sparse Rescue (`<15 pts → >=15 pts`):** **`207 / 346` (`59.83%`)**
  - **Mean Density Gain:** **`4.01×`** (range `2.57×` – `6.45×`)
  - **Mean Position Jitter:** **`0.0825 m → 0.0075 m`** (**`-90.9%`**)

### Unified Cross-Domain Taxonomy (`src/autoloop/data/sea_motorbike.py`)
```text
car         <- car, van, suv, taxi, vehicle.car
truck_bus   <- truck, bus, construction, trailer, auto_rickshaw
pedestrian  <- pedestrian, person, person_sitting, human.pedestrian.*
two_wheeler <- motorcycle, motorbike, scooter, moped, two-wheels, bicycle, cyclist, rider
```

---

## 4. Practical Takeaways for VinFast Tooling & Remote AI Interviews
1. **Never sell "just a labeler" — sell a Mini Closed-Loop Factory:** Every module here mirrors
   how Waymo/Huawei/Li Auto structure perception data infrastructure: **Auto-QC → Two-Stage
   Mining → Review-by-Exception → 4D RTS Offboard → Replay AL Fine-Tune → Slice Gate → ONNX**.
2. **One honest engineering tradeoff to mention in interviews:** `Track-Local Multi-Sweep` relies on
   preliminary box pose per frame — if a frame's heading (`yaw`) is flipped by 180°, points merge
   backwards. That is why **RTS yaw smoothing + `QC_TEMPORAL_TELEPORT` + human Review Gate** must
   run alongside it (never blindly trust unverified 4D pseudo-labels).
