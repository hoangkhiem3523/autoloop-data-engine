# AutoLoop 3D Point-Cloud & CVAT Multi-Frame QC Guideline (`v2.1`)

> Practical quality specification for reviewing refined 3D prelabels, `REVIEW_TRACK` flags, and `MISSING_DRAFT` proposals inside **CVAT 3D** (`annotations/default.json` Datumaro 3D 1.0). Strictly aligned with [`configs/dataset.yaml`](../configs/dataset.yaml), [`configs/prelabel_3d.yaml`](../configs/prelabel_3d.yaml), and [`docs/data_contract.md`](data_contract.md).

---

## 1. Canonical 3D Taxonomy (KITTI Tracking)

### A. Labeled Classes
| Class ID | Label | Raw KITTI Types | 3D Cuboid Rule |
| :---: | :--- | :--- | :--- |
| `0` | **`car`** | `Car`, `Van` | Sedans, SUVs, MPVs, pickups, small vans. Cuboid tightly wraps visible + inferred full vehicle body with rigid constant `(l, w, h)` across the track. |
| `1` | **`pedestrian`** | `Pedestrian`, `Person_sitting` | Standing, walking, or seated people near the roadway. Cuboid bottom sits on ground surface, top tightly fits head/shoulders. |
| `2` | **`cyclist`** | `Cyclist` | **Must have an active rider.** Single combined 3D cuboid enclosing both rider and bicycle/two-wheeler. |

### B. Ignored Classes (`ignore_classes` — Leave Unboxed)
- **`DontCare`**: Distant horizon regions (`< 25 px`), severe unlabeled crowd areas.
- **`Truck` / `Tram` / `Misc` / `Person`**: Outside the 3-class canonical taxonomy (eval masks `DontCare` by 2D IoA and `Person` by 3D/2D IoU so valid objects are not penalized as FPs).
- **Parked bicycles/scooters without a rider** are **not** `cyclist` and should remain unboxed.

---

## 2. CVAT 3D Multi-Frame Review Workflow (`autoloop refine-3d`)

When importing `annotations/default.json` into CVAT 3D, each cuboid carries `track_id` plus `attributes.triage_status`:

1. **`REVIEW_TRACK` (Inspect First — Sorted Highest Risk First in `triage_report.json`):**
   - **`roof_gap_oversized`**: Empty air above the highest LiDAR point (`box.h - top_pt > 0.38 m`). Shrink `h`/`w`/`l` tightly onto the point cloud and re-lock across keyframes.
   - **`halo_point_spill`**: Real object points sit immediately outside the cuboid boundary (`spill > 0.45`). Shift `(x, y)` onto the L-shaped LiDAR corner facing the sensor.
   - **`bev_overlap`**: Two adjacent 3D boxes intersect physically (`BEV IoU > 0.25` for vehicles). Separate cuboids along the lane gap in BEV view.
   - **`near_sparse_lidar`**: Box at `< 35 m` with `< 5` LiDAR points inside. Delete if ghost/reflection; adjust if drifted off a real occluded vehicle.
   - **`teleport_jump` / `yaw_jump` / `dimension_outlier`**: Verify tracking continuity and heading arrow direction across the flagged `worst_frames`.
2. **`MISSING_DRAFT` (Track IDs `>= 900001` — Potential Missing IDs):**
   - Persistent unboxed 3D clusters (`>= 5` frames, filtered for overhead trees/poles and static small clutter).
   - Jump to `[frame_start..frame_end]` in CVAT BEV view: if it is a missed vehicle/cyclist/pedestrian, adjust box dimensions/heading and change status to confirmed; if it is a roadside bush, wall, or `Truck`/`Tram`, delete the draft track.
3. **`AUTO_OK` (Low-Risk Clean Tracks):**
   - Already rigid-body size-locked, RTS-smoothed in World ENU, heading-flip corrected, and passed all LiDAR physics checks (`≥ 97%` BEV@0.5 Precision on validation and unseen holdout benchmarks). Skim quickly rather than frame-by-frame tuning.

---

## 3. Dense-Traffic Edge Cases in Point Cloud View
- **Rear-view L-shape occlusion (Normal):** A car driving ahead only reflects LiDAR off its rear bumper and one side — **do not shrink length `l` to fit only the rear bumper**; maintain full rigid car length (`~4.0–4.6 m`) inferred from frames where the side is visible.
- **Brief full occlusion behind a front vehicle (`1–10` frames):** Keep a single continuous `track_id` (4D Refiner stitches and interpolates gaps automatically); mark occluded frames `occluded = true` instead of creating a duplicate ID.
- **Ground plane attachment:** Cuboid bottom face must sit on the local road surface (`z_ground`), never floating above the road or sunk below ground points.
