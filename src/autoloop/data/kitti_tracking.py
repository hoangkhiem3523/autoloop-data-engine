"""KITTI Tracking loader, slice tagger, and mathematically consistent synthetic fixture."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from autoloop.config import SliceConfig
from autoloop.core.geometry import cam_rect_to_velo, project_box3d_to_2d
from autoloop.core.schemas import Box2D, Box3D, Calibration, SliceTag, TrackObject


def load_velodyne_bin(bin_path: Path) -> np.ndarray:
    """Read a KITTI Velodyne ``.bin`` file as float32 array of shape (N, 4)."""
    if not bin_path.is_file():
        raise FileNotFoundError(f"Velodyne file not found: {bin_path}")
    raw = np.fromfile(bin_path, dtype=np.float32)
    if raw.size % 4 != 0:
        raise ValueError(
            f"Truncated Velodyne .bin ({raw.size} floats, not divisible by 4): {bin_path}"
        )
    return raw.reshape(-1, 4)


def parse_kitti_tracking_labels(
    label_path: Path,
    class_map: dict[str, str],
    ignore_classes: set[str],
) -> tuple[dict[int, list[TrackObject]], Counter[str]]:
    """Parse a KITTI Tracking ``label_02/<seq>.txt`` file.

    Returns:
        frames: mapping ``frame_id -> list[TrackObject]``.
        ignored_counts: counter of skipped raw class labels for full auditability.
    """
    frames: dict[int, list[TrackObject]] = {}
    ignored_counts: Counter[str] = Counter()

    for line in label_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 17:
            raise ValueError(f"Expected >=17 columns in {label_path}, got {len(parts)}: {stripped}")

        frame_id = int(parts[0])
        if frame_id < 0:
            raise ValueError(f"Negative frame_id {frame_id} in {label_path}: {stripped}")
        track_id = int(parts[1])
        raw_type = parts[2]
        if raw_type in ignore_classes or raw_type not in class_map:
            ignored_counts[raw_type] += 1
            continue

        obj = TrackObject(
            frame_id=frame_id,
            track_id=track_id,
            raw_type=raw_type,
            canonical_class=class_map[raw_type],
            truncation=float(parts[3]),
            occluded=int(parts[4]),
            alpha=float(parts[5]),
            box2d=Box2D(
                x1=float(parts[6]),
                y1=float(parts[7]),
                x2=float(parts[8]),
                y2=float(parts[9]),
            ),
            box3d=Box3D(
                h=float(parts[10]),
                w=float(parts[11]),
                l=float(parts[12]),
                x=float(parts[13]),
                y=float(parts[14]),
                z=float(parts[15]),
                rotation_y=float(parts[16]),
            ),
            score=float(parts[17]) if len(parts) >= 18 else None,
        )
        frames.setdefault(frame_id, []).append(obj)

    return frames, ignored_counts


def tag_object_slices(obj: TrackObject, slice_cfg: SliceConfig) -> SliceTag:
    """Assign KITTI difficulty tier and operational slices (occluded, truncated, far, small)."""
    h_px = obj.box2d.height
    occ = obj.occluded
    trunc = obj.truncation

    if (
        h_px >= slice_cfg.kitti_easy.min_height_px
        and occ <= slice_cfg.kitti_easy.max_occlusion
        and trunc <= slice_cfg.kitti_easy.max_truncation
    ):
        difficulty = "easy"
    elif (
        h_px >= slice_cfg.kitti_moderate.min_height_px
        and occ <= slice_cfg.kitti_moderate.max_occlusion
        and trunc <= slice_cfg.kitti_moderate.max_truncation
    ):
        difficulty = "moderate"
    elif (
        h_px >= slice_cfg.kitti_hard.min_height_px
        and occ <= slice_cfg.kitti_hard.max_occlusion
        and trunc <= slice_cfg.kitti_hard.max_truncation
    ):
        difficulty = "hard"
    else:
        difficulty = "unclassified"

    return SliceTag(
        difficulty=difficulty,
        is_occluded=occ >= 1,
        is_truncated=trunc > 0.15,
        is_far=obj.box3d.range_m >= slice_cfg.far_distance_m,
        is_small=h_px < slice_cfg.small_box_height_px,
    )


def _default_synthetic_calib() -> Calibration:
    """Realistic KITTI-like camera-LiDAR calibration matrices."""
    p2 = np.array(
        [
            [721.5377, 0.0, 609.5593, 44.85728],
            [0.0, 721.5377, 172.8540, 0.216379],
            [0.0, 0.0, 1.0, 0.002746],
        ],
        dtype=np.float64,
    )
    r_rect = np.eye(4, dtype=np.float64)
    # Standard Velodyne (X fwd, Y left, Z up) -> Cam0 (X right, Y down, Z fwd)
    tr_velo = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, -0.08],
            [1.0, 0.0, 0.0, -0.27],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    tr_imu = np.eye(4, dtype=np.float64)
    tr_imu[2, 3] = 0.93
    return Calibration(P2=p2, R_rect=r_rect, Tr_velo_to_cam=tr_velo, Tr_imu_to_velo=tr_imu)


def _write_calib_file(path: Path, calib: Calibration) -> None:
    def _fmt(arr: np.ndarray) -> str:
        return " ".join(f"{v:.6f}" for v in arr.reshape(-1))

    tr_imu = calib.Tr_imu_to_velo if calib.Tr_imu_to_velo is not None else np.eye(4)
    lines = [
        f"P0: {_fmt(calib.P2)}",
        f"P1: {_fmt(calib.P2)}",
        f"P2: {_fmt(calib.P2)}",
        f"P3: {_fmt(calib.P2)}",
        f"R_rect {_fmt(calib.R_rect[:3, :3])}",
        f"Tr_velo_cam {_fmt(calib.Tr_velo_to_cam[:3, :4])}",
        f"Tr_imu_velo {_fmt(tr_imu[:3, :4])}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sample_points_in_box_cam(box: Box3D, n_pts: int, rng: np.random.Generator) -> np.ndarray:
    """Sample points strictly inside a KITTI bottom-center Box3D in camera coordinates."""
    lx = rng.uniform(-box.l * 0.4, box.l * 0.4, size=n_pts)
    ly = rng.uniform(-box.h * 0.9, -box.h * 0.25, size=n_pts)
    lz = rng.uniform(-box.w * 0.4, box.w * 0.4, size=n_pts)
    c, s = np.cos(box.rotation_y), np.sin(box.rotation_y)
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    pts = (rot @ np.vstack([lx, ly, lz])).T + np.array([box.x, box.y, box.z])
    return pts


def _format_label_line(obj: TrackObject) -> str:
    return (
        f"{obj.frame_id} {obj.track_id} {obj.raw_type} "
        f"{obj.truncation:.2f} {obj.occluded} {obj.alpha:.2f} "
        f"{obj.box2d.x1:.2f} {obj.box2d.y1:.2f} {obj.box2d.x2:.2f} {obj.box2d.y2:.2f} "
        f"{obj.box3d.h:.2f} {obj.box3d.w:.2f} {obj.box3d.l:.2f} "
        f"{obj.box3d.x:.2f} {obj.box3d.y:.2f} {obj.box3d.z:.2f} {obj.box3d.rotation_y:.3f}"
    )


def create_synthetic_kitti_tracking(
    root_dir: Path,
    sequences: list[str] | None = None,
    num_frames: int = 6,
    seed: int = 42,
    inject_defects: bool = True,
) -> Path:
    """Create a lightweight synthetic KITTI Tracking directory for offline CI and demos.

    When ``inject_defects=True``, the first sequence plants 4 deterministic defects:
      - Frame 2, track 90 (empty LiDAR ghost box -> ``QC_EMPTY_LIDAR_2D``)
      - Frame 3, track 1 (sudden 12 m jump -> ``QC_TEMPORAL_TELEPORT``)
      - Frame 4, track 2 (sudden 60% size jump -> ``QC_TEMPORAL_SIZE_JITTER``)
      - Frame 2, track 3 (shifted 2D box -> ``QC_PROJ_3D_2D_MISMATCH``)
    """
    seqs = sequences or ["0000"]
    rng = np.random.default_rng(seed)
    calib = _default_synthetic_calib()
    image_size = (1242, 375)

    train_root = root_dir / "training"
    calib_dir = train_root / "calib"
    label_dir = train_root / "label_02"
    oxts_dir = train_root / "oxts"
    for d in (calib_dir, label_dir, oxts_dir):
        d.mkdir(parents=True, exist_ok=True)

    for seq_idx, seq_id in enumerate(seqs):
        _write_calib_file(calib_dir / f"{seq_id}.txt", calib)
        velo_seq_dir = train_root / "velodyne" / seq_id
        img_seq_dir = train_root / "image_02" / seq_id
        velo_seq_dir.mkdir(parents=True, exist_ok=True)
        img_seq_dir.mkdir(parents=True, exist_ok=True)

        label_lines: list[str] = []
        oxts_lines: list[str] = []
        plant_here = inject_defects and (seq_idx == 0)

        for frame_id in range(num_frames):
            cam_pts_list: list[np.ndarray] = []
            # Clean background shoulder points (|x/z| >= 0.68, outside track projection rays)
            gx_side = rng.choice(np.array([-1.0, 1.0]), size=60)
            gx = gx_side * rng.uniform(5.5, 12.0, size=60)
            gz = rng.uniform(4.0, 8.0, size=60)
            gy = np.full(60, 1.75)
            cam_pts_list.append(np.column_stack([gx, gy, gz]))

            # Track 1: Car moving smoothly forward (teleports at frame 3 if defect enabled)
            t1_z = 16.0 + frame_id * 0.8 + (12.0 if (plant_here and frame_id == 3) else 0.0)
            t1_box3d = Box3D(h=1.55, w=1.85, l=4.20, x=-1.8, y=1.70, z=t1_z, rotation_y=0.05)
            t1_box2d = project_box3d_to_2d(t1_box3d, calib, image_size)
            assert t1_box2d is not None
            cam_pts_list.append(_sample_points_in_box_cam(t1_box3d, 35, rng))
            label_lines.append(
                _format_label_line(
                    TrackObject(
                        frame_id, 1, "Car", "car", 0.0, 0, -0.1, t1_box2d, t1_box3d
                    )
                )
            )

            # Track 2: Pedestrian (sudden size jitter at frame 4 if defect enabled)
            t2_h = 1.72 * (1.65 if (plant_here and frame_id == 4) else 1.0)
            t2_box3d = Box3D(
                h=t2_h, w=0.65, l=0.70, x=2.6, y=1.70, z=14.0 + frame_id * 0.2, rotation_y=-0.2
            )
            t2_box2d = project_box3d_to_2d(t2_box3d, calib, image_size)
            assert t2_box2d is not None
            cam_pts_list.append(_sample_points_in_box_cam(t2_box3d, 20, rng))
            label_lines.append(
                _format_label_line(
                    TrackObject(
                        frame_id, 2, "Pedestrian", "pedestrian", 0.05, 0, 0.2, t2_box2d, t2_box3d
                    )
                )
            )

            # Track 3: Far Cyclist (2D box shifted at frame 2 if defect enabled)
            t3_box3d = Box3D(h=1.70, w=0.75, l=1.80, x=3.2, y=1.70, z=38.0, rotation_y=0.0)
            t3_box2d = project_box3d_to_2d(t3_box3d, calib, image_size)
            assert t3_box2d is not None
            if plant_here and frame_id == 2:
                t3_box2d = Box2D(
                    x1=max(0.0, t3_box2d.x1 - 140.0),
                    y1=t3_box2d.y1,
                    x2=max(20.0, t3_box2d.x2 - 140.0),
                    y2=t3_box2d.y2,
                )
            cam_pts_list.append(_sample_points_in_box_cam(t3_box3d, 15, rng))
            label_lines.append(
                _format_label_line(
                    TrackObject(
                        frame_id, 3, "Cyclist", "cyclist", 0.10, 1, 0.0, t3_box2d, t3_box3d
                    )
                )
            )

            # Track 90: Ghost box with zero LiDAR points inside (frame 2 only)
            if plant_here and frame_id == 2:
                ghost_3d = Box3D(h=1.50, w=1.80, l=4.00, x=-9.0, y=0.20, z=28.0, rotation_y=0.0)
                ghost_2d = Box2D(x1=120.0, y1=100.0, x2=180.0, y2=145.0)
                label_lines.append(
                    _format_label_line(
                        TrackObject(
                            frame_id, 90, "Car", "car", 0.0, 2, 0.0, ghost_2d, ghost_3d
                        )
                    )
                )

            # Ignored class sample for audit count verification
            if frame_id == 0:
                label_lines.append(
                    "0 -1 DontCare -1 -1 -10.00 500.00 150.00 550.00 180.00 "
                    "-1.00 -1.00 -1.00 -1000.00 -1000.00 -1000.00 -10.00"
                )

            # Convert camera points -> Velodyne float32 (N, 4)
            cam_pts = np.vstack(cam_pts_list)
            velo_xyz = cam_rect_to_velo(cam_pts, calib).astype(np.float32)
            intensity = rng.uniform(0.1, 0.9, size=(velo_xyz.shape[0], 1)).astype(np.float32)
            np.hstack([velo_xyz, intensity]).tofile(velo_seq_dir / f"{frame_id:06d}.bin")

            # Tiny valid PNG image so image-dimension checks work
            img = Image.new("RGB", (64, 32), color=(40, 48, 60))
            img.save(img_seq_dir / f"{frame_id:06d}.png")

            oxts_lines.append("49.01 8.43 112.0 0.0 0.0 0.0 " + " ".join(["0.0"] * 24))

        (label_dir / f"{seq_id}.txt").write_text("\n".join(label_lines) + "\n", encoding="utf-8")
        (oxts_dir / f"{seq_id}.txt").write_text("\n".join(oxts_lines) + "\n", encoding="utf-8")

    return root_dir
