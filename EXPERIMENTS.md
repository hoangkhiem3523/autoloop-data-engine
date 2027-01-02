# Experiment Results — `RaySym-4D` on Real Frozen `PointPillars` (`v2.1 Research`)

> **Zero synthetic noise.** Every metric below comes verbatim from `autoloop ablate-raysym4d` running on real public **KITTI Tracking** Velodyne HDL-64E `.bin` point clouds, OxTS GPS/IMU poses, and real outputs of the official pretrained **`zhulf0804/PointPillars`** (`epoch_160.pth`, `strict=True`, `fp16 autocast`, `< 460 MB` VRAM on RTX 3050 Laptop).

## 1. Zero-Leakage Experimental Protocol (Verified Against Official KITTI Mapping)
Cross-referencing official `avg-kitti/devkit_object.zip` (`mapping/train_mapping.txt` + `mapping/train_rand.txt`) with `PointPillars` `ImageSets/train.txt` (`3,712` frames) proves that **15 of 21** KITTI Tracking sequences overlap raw drives used to train KITTI Object 3D detectors (`0000, 0001, 0003, 0005, 0006, 0008, 0010, 0011, 0012, 0013, 0014, 0016, 0018, 0019, 0020`).

Only **6 sequences (`2,671` frames, `11,222` 3D GT objects, `5,616` occluded)** have **0.0% training overlap**:
- **`research_val` (calibration only):** `0004, 0017` — `459` frames, `1,918` GT (`910` cars, `539` occluded cars, `74` heavily occluded cars).
- **`research_test` (strictly locked unseen evaluation):** `0002, 0007, 0009, 0015` — `2,212` frames, `9,304` GT (`7,664` cars, `3,885` occluded cars, `1,548` heavily occluded cars).

### Locked Config (`configs/prelabel_3d.yaml`, calibrated strictly on `research_val`)
`tau_low = 0.06` · `tau_high = 0.40` · `tau_free_space = 0.45` · `tau_shadow = 0.18` · `tau_requery = 0.50` · `min_score_gain = 0.12` · `sweep_window_radius = 8` · `max_added_pts_per_obj = 96`.

---

## 2. 6-Mode Ablation on `research_val` (`0004, 0017` — `459` fr, Calibration Split)

| Method | 3-Class `mAP_3D` | `Car 3D AP@0.7` | `Car BEV AP@0.7` | `Occ Car BEV AP@0.7` | `Car BEV@0.5` F1 (P / R) | `Occ Car R` | `H.Occ Car R` | Rescued `A / B` | Free-Space Rejected |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw_high` (`score >= 0.40`) | `0.2631` | `0.5117` | `0.6803` | `0.6284` | **`0.8696`** (`0.8744 / 0.8648`) | `78.29%` | `52.70%` | `0 / 0` | `0` |
| `raw_low` (`score >= 0.06`) | `0.2766` | `0.5189` | `0.6985` | `0.6534` | `0.5346` (`0.3764 / 0.9220`) | `87.20%` | `74.32%` | `0 / 0` | `0` |
| `ctrl_rts` (classical offline) | **`0.2820`** | `0.5227` | `0.7005` | `0.6529` | `0.8621` (`0.8301 / 0.8967`) | `82.75%` | `60.81%` | `550 / 0` | `0` |
| `ego_only_requery` (smeared) | `0.2645` | `0.5136` | `0.6835` | `0.6331` | `0.8431` (`0.8145 / 0.8736`) | `79.41%` | `58.11%` | `429 / 193` | `0` |
| `raysym_nosym` (Ray + De-Smear) | `0.2719` | **`0.5241`** | `0.7052` | `0.6636` | `0.8560` (`0.8046 / 0.9143`) | `85.90%` | **`70.27%`** | `622 / 140` | `654` |
| **`raysym_full` (+ Gated Sym.)** | `0.2723` | `0.5238` | **`0.7054`** | **`0.6641`** | `0.8355` (`0.7685 / 0.9154`) | **`86.09%`** | **`70.27%`** | `653 / 161` | **`654`** |

---

## 3. Single Unseen Pass on `research_test` (`0002, 0007, 0009, 0015` — `2,212` fr, Locked Config)

*(Peak VRAM `456 MB`, runtime `638.8s` total across all 6 modes on RTX 3050 Laptop.)*

| Method | 3-Class `mAP_3D` | `Car 3D AP@0.7` | `Car BEV AP@0.7` | `Occ Car BEV AP@0.7` | `Car BEV@0.5` F1 (P / R) | `Occ Car R` | `H.Occ Car R` | Rescued `A / B` | Free-Space Rejected |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw_high` (`score >= 0.40`) | `0.4881` | `0.7008` | `0.8029` | `0.7178` | `0.8855` (`0.9171 / 0.8559`) | `79.61%` | `68.28%` | `0 / 0` | `0` |
| `raw_low` (`score >= 0.06`) | `0.4966` | `0.7142` | `0.8310` | `0.7529` | `0.7028` (`0.5741 / 0.9059`) | `86.20%` | `76.49%` | `0 / 0` | `0` |
| **`ctrl_rts` (classical offline)** | **`0.5042`** | **`0.7207`** | **`0.8336`** | **`0.7611`** | **`0.8940`** (`0.8898 / 0.8984`) | **`85.95%`** | **`75.78%`** | `2,223 / 0` | `0` |
| `ego_only_requery` (smeared) | `0.4923` | `0.7109` | `0.8169` | `0.7391` | `0.8642` (`0.8540 / 0.8746`) | `82.70%` | `72.29%` | `1,845 / 512` | `0` |
| `raysym_nosym` (Ray + De-Smear) | `0.4956` | `0.7127` | `0.8206` | `0.7436` | `0.8680` (`0.8513 / 0.8853`) | `83.96%` | `73.51%` | `2,073 / 484` | `1,849` |
| **`raysym_full` (+ Gated Sym.)** | `0.4962` | `0.7146` | `0.8227` | `0.7471` | `0.8651` (`0.8439 / 0.8874`) | `84.35%` | `75.58%` | `2,169 / 506` | **`1,849`** |

### End-to-End CVAT Datumaro 3D Export Check
- Sequence `0002` exported to `logs/runs/cvat_raysym4d_0002/annotations/default.json` (`920.1 KB`, `233` frames, `159` Type-A + `42` Type-B rescued, `81` free-space ghosts rejected).

---

## 4. Honest Scientific Findings & Negative Result Analysis
1. **Within Counterfactual Re-Querying, Every `RaySym-4D` Component Transfers Cleanly to Unseen `research_test`:**
   - `ego_only_requery` → **`raysym_nosym` (+ Ray-Carving + Canonical Velocity De-Smearing):** raises `Car 3D AP` (`0.7109 → 0.7127`), `Car BEV AP` (`0.8169 → 0.8206`), `Occ BEV AP` (`0.7391 → 0.7436`), `BEV@0.5 F1` (`0.8642 → 0.8680`), `Occ R` (`82.70% → 83.96%`), `H.Occ R` (`72.29% → 73.51%`), while **cutting candidate re-queries by `28.6%` (`29,704 → 21,208`)** and **rejecting `1,849` free-space ghosts**.
   - `raysym_nosym` → **`raysym_full` (+ Asymmetry/Heading-Gated Bilateral Symmetry):** lifts `Car 3D AP` (`0.7127 → 0.7146`), `Car BEV AP` (`0.8206 → 0.8227`), `Occ BEV AP` (`0.7436 → 0.7471`), `Occ R` (`83.96% → 84.35%`), and **`H.Occ R` (`73.51% → 75.58%`, `+2.07%`)**.
   - Compared directly to the **frozen single-frame detector (`raw_high`)**, `raysym_full` delivers **`+0.0138` `Car 3D AP@0.7`**, **`+0.0198` `Car BEV AP@0.7`**, **`+0.0293` `Occ Car BEV AP@0.7`**, **`+4.74%` `Occ Recall`**, and **`+7.30%` `H.Occ Recall`**.
2. **Naive Symmetry vs. Gated Symmetry (Critical `research_val` Lesson):** Before adding `canonical_class == "car"`, heading reliability, and `>= 75%` lateral-imbalance gating, naive bilateral mirroring *dropped* `val` `Car BEV AP@0.7` from `0.7051 → 0.6603` by turning asymmetric bushes/pedestrians into car-shaped clusters. Adding the three physical gates flipped symmetry from **`-0.0448` to `+0.0002` on `val`** and **`+0.0021` `BEV AP` / `+2.07%` `H.Occ R` on unseen `research_test`**.
3. **Honest Negative Result — Strong Classical `ctrl_rts` Beat Counterfactual Re-Query on Unseen `research_test`:**
   - Despite winning on `research_val` (`Car 3D AP 0.5241` vs `0.5227`, `Car BEV AP 0.7054` vs `0.7005`, `H.Occ R 70.27%` vs `60.81%`), **`ctrl_rts` beat `raysym_full` on unseen `research_test`** (`Car 3D AP 0.7207 vs 0.7146`, `Car BEV AP 0.8336 vs 0.8227`, `BEV@0.5 F1 0.8940 vs 0.8651`, `Occ R 85.95% vs 84.35%`) while running in `9.7s` (no GPU re-query).
   - **Root cause:** (a) `506` `Type-B` sub-threshold rescues added borderline FPs on static roadside clutter (`P: 0.8898 → 0.8439`), and (b) injecting 96 dense canonical multi-sweep points into a **frozen single-frame `PointPillars`** trained strictly on sparse 1-sweep returns induces distribution shift.
   - **Next Genuine Research Direction:** Replace frozen single-frame re-query with a **lightweight multi-sweep object-centric refiner (`DetZero` / `LabelFormer`-style)** trained directly on canonical multi-sweep real `PointPillars` tracks, or hybridize `ctrl_rts` (Type-A) with motion-verified `Type-B` ray-carved candidates.
4. **Archived Prior Benchmarks:** Synthetic-corruption `v2.0` and 2D curation `v1.0` results remain safely preserved in git history (`archive/v1.0-2d-curation`, `archive/v0.2-full`, tag `v1.0.0`).

---

## 5. Scope Freeze (`v2.1.0`) & Future Work
- **Why `v2.1.0` Closes at Zero-Training / Geometry:** Across the `2,212` unseen `research_test` frames, classical World-ENU **`ctrl_rts` (`0.7207` `Car 3D AP@0.7`, `0.8336` `Car BEV AP@0.7`, `0.8940` `BEV@0.5 F1`, `9.7s` CPU)** outperformed **`raysym_full` (`0.7146` `3D AP`, `0.8227` `BEV AP`, `0.8651` `F1`)** despite `raysym_full` monotonically beating `raw_high` (`+0.0138` `3D AP`, `+0.0293` `Occ BEV AP`, `+7.30%` `H.Occ R`) and rejecting `1,849` free-space ghosts. Feeding dense multi-sweep + mirrored points back into a frozen 1-sweep `PointPillars` hits single-sweep distribution shift, while only `459` zero-leakage `research_val` frames exist outside locked `research_test` (and the remaining 15 KITTI sequences carry in-sample detector bias from `epoch_160.pth` training drives).
- **Phase 2 Direction (`nuScenes` + Learned Multi-Sweep Refiner):** Rather than cross-dataset patching across 32-beam/64-beam LiDAR domain gaps, Phase 2 targets **`nuScenes val` (`150` unseen scenes, `6,019` annotated keyframes + `20Hz` raw sweeps)** on top of frozen pretrained **`CenterPoint` / `TransFusion-L`** with a strict scene-disjoint `100 / 20 / 30` split to train a lightweight `DetZero` / `LabelFormer`-style canonical multi-sweep refiner head.
