# Data Contract & Coordinate Conventions

## 1. KITTI Tracking Label Format (`label_02/<seq>.txt`)
17 columns (18th optional `score` for predictions):
```text
frame_id track_id type truncation occluded alpha x1 y1 x2 y2 h w l x y z rotation_y [score]
```
- **2D Box:** `(x1, y1, x2, y2)` in rectified left color camera (`image_02`) pixels.
- **3D Box:** `(h, w, l, x, y, z, rotation_y)` in **rectified left camera coordinates**:
  - `+X` right · `+Y` down · `+Z` forward (optical axis).
  - `(x, y, z)` is the **bottom-center** of the box (roof lies at `y - h`).
  - `rotation_y` is yaw around the `+Y` axis in `[-π, π]`.

## 2. Canonical Calibration Transforms
`parse_kitti_calib()` normalizes both Tracking (`R_rect`, `Tr_velo_cam`, `Tr_imu_velo`) and Object (`R0_rect:`, `Tr_velo_to_cam:`, `Tr_imu_to_velo:`) headers into:
- `P2`: `(3, 4)` cam2 projection matrix.
- `R_rect`: `(4, 4)` homogeneous rectification matrix.
- `Tr_velo_to_cam`: `(4, 4)` rigid transform Velodyne (`+X` fwd, `+Y` left, `+Z` up) → cam0.

Projection chain:
```text
X_cam_rect = R_rect @ Tr_velo_to_cam @ X_velo_hom
uv_hom     = P2 @ X_cam_rect_hom
(u, v)     = (uv_hom[0] / uv_hom[2], uv_hom[1] / uv_hom[2])
```

## 3. Auto-QC Rule Catalog (`src/autoloop/qc/rules.py`)
| Rule ID | Severity | Trigger |
| :--- | :---: | :--- |
| `QC_DEGENERATE_2D` | `error` | Invalid box or `width < min_box_width_px` / `height < min_box_height_px` |
| `QC_EMPTY_LIDAR_2D` | `warning` | Fewer than `min_lidar_pts_in_2d_box` valid LiDAR points inside 2D box |
| `QC_DEPTH_NOISY` | `warning` | Depth IQR inside 2D box exceeds `max_depth_iqr_m` (foreground/background mix) |
| `QC_PROJ_3D_2D_MISMATCH` | `error` | IoU between projected 3D cuboid and annotated 2D box `< min_proj_2d_iou` |
| `QC_TEMPORAL_TELEPORT` | `error` | Consecutive-frame (`dt == 1`) 3D center jump `> max_frame_jump_m` |
| `QC_TEMPORAL_SIZE_JITTER` | `warning` | Consecutive-frame (`dt == 1`) max relative `h/w/l` change `> max_size_jump_ratio` |
| `QC_DUPLICATE_TRACK_ID` | `error` | Duplicate non-negative `track_id` appearing multiple times in the same frame |

## 4. Audit & Provenance Artifacts
- **JSONL log:** `logs/runs/<run_id>.jsonl` — keys: `timestamp_utc`, `level`, `run_id`, `logger`, `message`, `extra`.
- **RunManifest:** `logs/manifests/<run_id>.json` — keys: `run_id`, `command`, `status`, `started_at_utc`, `finished_at_utc`, `duration_sec`, `git_sha`, `git_dirty`, `config_sha256`, `python_version`, `platform`, `log_file`, `inputs`, `outputs`, `metrics`, `error`.

## 5. Stage 2 3D Predictions Contract (`predictions_3d.json`)
JSON array consumed by `autoloop evaluate-3d` and `autoloop mine-3d` (produced via `serialize_predictions_3d()` in `src/autoloop/models/pointpillars.py` or Colab notebook `02_colab_stage2_pointpillars_3d.ipynb`):
```json
[
  {
    "seq_id": "0013",
    "frame_id": 0,
    "detections": [
      {
        "canonical_class": "car",
        "score": 0.91,
        "box3d": { "h": 1.52, "w": 1.78, "l": 4.21, "x": 1.4, "y": 1.68, "z": 18.2, "rotation_y": -0.05 }
      }
    ]
  }
]
```
