# AutoLoop QC Guideline (v1.0)

> **Single Source of Truth** for both human reviewers in **Control Tower View `06 Review Gate`** and automated **VLM Critics** (`src/autoloop/mining/vlm_critic.py`). Strictly aligned with [`configs/dataset.yaml`](../configs/dataset.yaml), [`docs/data_contract.md`](data_contract.md), and `ADR-007` / `ADR-008`.

---

## 1. Taxonomy (Stage 1 — KITTI Tracking)

### A. Canonical Classes (Must Be Labeled Accurately)
| Class ID | Label | Raw KITTI Types | Annotation Rule |
| :---: | :--- | :--- | :--- |
| `0` | **`car`** | `Car`, `Van` | Sedans, SUVs, MPVs, small vans, and pickup trucks. Box tightly covers the visible vehicle body. |
| `1` | **`pedestrian`** | `Pedestrian`, `Person_sitting` | Standing, walking, or seated people near the roadway. Box covers head to feet including close bags/backpacks. |
| `2` | **`cyclist`** | `Cyclist` | **Must have a rider actively on/operating the cycle.** Use **one combined box** enclosing both rider and bicycle/two-wheeler. |

### B. Ignored Classes (`ignore_classes` — Normal If Unboxed)
| Raw Type | Meaning | QC Treatment |
| :--- | :--- | :--- |
| **`DontCare`** | Distant horizon regions (`< 25 px`), severe occlusion, or unlabeled KITTI regions. | **Normal** — Eval applies IoA ignore masking (`ADR-007`). |
| **`Truck`** | Heavy box trucks, semis, trailers. | **Normal** — Outside Stage 1 3-class taxonomy. |
| **`Tram`** | Trams / streetcars. | **Normal** — Outside Stage 1 3-class taxonomy. |
| **`Misc`** | Unusual trailers or specialty vehicles. | **Normal** — Outside Stage 1 3-class taxonomy. |
| **`Person`** | Separate KITTI Tracking `Person` category (`ADR-007`). | **Normal** — Ignored in both train and eval. |

> **Important:** Parked bicycles/scooters **without a rider** are **not** `cyclist` and should remain unboxed. *(Stage 1.1 SEA `visaitech` / `nuScenes` adapters map expanded `two_wheeler` / `truck_bus` categories explicitly.)*

---

## 2. Eight Canonical Edge Cases

| # | Situation | Check | Verdict |
| :-: | :--- | :--- | :--- |
| 1 | Distant car on horizon with no box | Height `< ~25 px`, `0–2` LiDAR pts (`> 60 m`), typically inside `DontCare`. | **`Approve`** |
| 2 | Missed GT at near/mid range | Canonical class, height `>= 25–30 px`, clear LiDAR cluster (`< 50 m`), unboxed. | Single edge miss → **`Flag`** (`[missed_car]`/`[missed_ped]`/`[missed_cyc]`); clear foreground miss or `>= 2` misses → **`Reject`** |
| 3 | Class confusion | `cyclist` labeled as `pedestrian`, `Van` dropped, or `Truck` labeled as `car`. | Ambiguous/far → **`Flag`** (`[wrong_class]`); clear near/mid error → **`Reject`** |
| 4 | Split or clipped `cyclist` box | Only rider or only bicycle boxed, missing the combined extent. | **`Flag`** (`[wrong_class]`) or **`Reject`** if severe |
| 5 | Partial occlusion or image-edge truncation | Box tightly wraps the **visible** part with correct class. | **`Approve`** *(high-value Active Learning sample)* |
| 6 | Empty LiDAR (`QC_EMPTY_LIDAR_2D`, `< 3` pts) | Far (`>= 45 m`) / small (`< 35 px`) real object vs. near (`< 30 m`) empty ghost/reflection. | Real far object → **`Approve`**; ghost/reflection → **`Reject`** (`[ghost_box]`) |
| 7 | Loose/misaligned (`QC_PROJ_3D_2D_MISMATCH`, `QC_DEPTH_NOISY`) | Minor shift `< 10–15%` vs. box doubled/shifted off object or `< 4×4 px` (`QC_DEGENERATE_2D`). | Minor → **`Approve`**; medium → **`Flag`** (`[loose_box]`); severe/degenerate → **`Reject`** |
| 8 | Corrupted or severely blurred frame | Unusable motion blur or `>= 2` severe defects in the same frame. | **`Reject`** (`[bad_frame]`) |

---

## 3. Approve / Flag / Reject Decision Rules
- **`Approve [Enter]`:** Correct labels and boxes — **always approve hard but correctly labeled frames** (occluded, crowded, small, far).
- **`Flag [F]`:** Uncertain, minor defect, or single missed edge box. Never blindly reject when uncertain (rejecting removes the frame from replay permanently).
- **`Reject [X]`:** Clear label corruption, foreground missed GT, severe class error, ghost box, or unusable image.

### Standardized Note Tags
`[missed_car]` · `[missed_ped]` · `[missed_cyc]` · `[wrong_class]` · `[loose_box]` · `[ghost_box]` · `[heavy_occl]` · `[bad_frame]`

---

## 4. VLM Critic Alignment (`ADR-011`)
- VLM prompts embed the concise rules from Section 1 (`include_qc_guideline=True`).
- Unmatched VLM predictions overlapping KITTI `DontCare` / `ignore_classes` regions (`IoA >= 0.50`) are **suppressed from `vlm_only_misses`** and logged as `vlm_ignored_in_dontcare` so distant horizon cars do not inflate false disagreement scores.
- Per `ADR-009`, VLM disagreement **never triggers `auto_reject`** directly — it escalates suspicious frames to Review Gate or confirms clean `auto_approve` candidates.
