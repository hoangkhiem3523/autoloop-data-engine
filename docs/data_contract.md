# Data Contract & 3D Coordinate Conventions

## 1. Two Supported 3D Annotation Conventions

### A. KITTI Tracking 3D (`label_02/<seq>.txt`)
17 columns (18th optional `score` for prelabels/predictions):
```text
frame_id track_id type truncation occluded alpha x1 y1 x2 y2 h w l x y z rotation_y [score]
```
- **3D Box (`Box3D`):** `(h, w, l, x, y, z, rotation_y)` in **rectified left camera coordinates (`cam_rect`)**:
  - `+X` right · `+Y` down · `+Z` forward (optical axis).
  - `(x, y, z)` is the **bottom-center** of the box (roof lies at `y - h`).
  - `rotation_y` is yaw around the `+Y` axis in `[-π, π]`.

### B. CVAT Datumaro 3D 1.0 (`annotations/default.json`)
Native export/import format emitted by `autoloop refine-3d` (`src/autoloop/data/cvat_3d.py`):
- **Coordinate frame:** Velodyne / LiDAR right-handed frame (**`+X` forward, `+Y` left, `+Z` up**).
- **Cuboid (`type: "cuboid_3d"`):**
  - `position`: `[x, y, z]` — **geometric center** (NOT bottom-center).
  - `scale`: `[l, w, h]` — length, width, height in meters.
  - `rotation`: `[0.0, 0.0, yaw_z]` — yaw in radians around `+Z` up.
  - `track_id` (both top-level and inside `attributes.track_id`) preserves multi-frame CVAT tracks.
  - `attributes.triage_status`: `"AUTO_OK"` | `"REVIEW_TRACK"` | `"MISSING_DRAFT"`.
- **Point clouds:** Supports KITTI binary `.bin` (`float32` `N × 4`) and standard `.pcd` (`DATA ascii` and `DATA binary`). Pure-LiDAR workflows without camera calibration use `identity_velo_calib()`.

## 2. Canonical Calibration & Rigid Transforms (`src/autoloop/core/geometry.py`)
`parse_kitti_calib()` normalizes both Tracking (`R_rect`, `Tr_velo_cam`, `Tr_imu_velo`) and Object (`R0_rect:`, `Tr_velo_to_cam:`, `Tr_imu_to_velo:`) headers into:
- `P2`: `(3, 4)` cam2 projection matrix.
- `R_rect`: `(4, 4)` homogeneous rectification matrix.
- `Tr_velo_to_cam`: `(4, 4)` rigid transform Velodyne (`+X` fwd, `+Y` left, `+Z` up) → cam0.
- `Tr_imu_to_velo`: optional `(4, 4)` rigid transform IMU/OxTS → Velodyne (for World ENU ego-motion compensation).

Transform chain:
```text
X_cam_rect = R_rect @ Tr_velo_to_cam @ X_velo_hom
T_world_cam(t) = T_world_imu(t) @ inv(Tr_imu_to_velo) @ inv(R_rect @ Tr_velo_to_cam)
```
`box3d_cam_to_velo()` and `box3d_velo_to_cam()` provide exact invertible conversion between KITTI `cam_rect` bottom-center cuboids and CVAT Datumaro 3D geometric-center cuboids.

## 3. Deterministic Auto-QC Rule Catalog (`src/autoloop/qc/rules.py`)
| Rule ID | Severity | Trigger |
| :--- | :---: | :--- |
| `QC_DEGENERATE_2D` | `error` | Invalid 2D box or `width < min_box_width_px` / `height < min_box_height_px` |
| `QC_EMPTY_LIDAR_2D` | `warning` | Fewer than `min_lidar_pts_in_2d_box` valid LiDAR points inside 2D box |
| `QC_DEPTH_NOISY` | `warning` | Depth IQR inside centered core of 2D box exceeds `max_depth_iqr_m` |
| `QC_PROJ_3D_2D_MISMATCH` | `error` | IoU between projected 3D cuboid and annotated 2D box `< min_proj_2d_iou` |
| `QC_TEMPORAL_TELEPORT` | `error` | Short-gap (`1 <= dt <= 3` frames) 3D center jump `> max_frame_jump_m * dt` |
| `QC_TEMPORAL_SIZE_JITTER` | `warning` | Short-gap (`1 <= dt <= 3` frames) max relative `h/w/l` change `> max_size_jump_ratio` |
| `QC_DUPLICATE_TRACK_ID` | `error` | Duplicate non-negative `track_id` appearing multiple times in the same frame |

## 4. Zero-Leakage Research Split (`PointPillars` Anti-Overlap)
Cross-referencing `avg-kitti/devkit_object.zip` (`mapping/train_mapping.txt` + `mapping/train_rand.txt`) with `zhulf0804/PointPillars` `ImageSets/train.txt` (`3,712` frames) isolates **6 strictly non-overlapping KITTI Tracking sequences**:
- `research_val` (calibration): `0004, 0017` (`459` frames, `1,918` GT, `856` occluded).
- `research_test` (locked unseen eval): `0002, 0007, 0009, 0015` (`2,212` frames, `9,304` GT, `4,760` occluded).

The remaining 15 sequences share raw drives with `ImageSets/train.txt` and are excluded from pretrained-detector evaluation.

## 5. Audit & Provenance Artifacts
- **JSONL log:** `logs/runs/<run_id>.jsonl` — keys: `timestamp_utc`, `level`, `run_id`, `logger`, `message`, `extra`.
- **RunManifest:** `logs/manifests/<run_id>.json` — keys: `run_id`, `command`, `status`, `started_at_utc`, `finished_at_utc`, `duration_sec`, `git_sha`, `git_dirty`, `config_sha256`, `python_version`, `platform`, `log_file`, `inputs`, `outputs`, `metrics`, `error`.
