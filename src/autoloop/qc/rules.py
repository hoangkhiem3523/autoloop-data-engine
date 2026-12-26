"""Deterministic 2D/3D geometry and temporal track consistency Auto-QC rules."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable

import numpy as np

from autoloop.config import DatasetConfig
from autoloop.core.geometry import (
    _ensure_xyz,
    cam_rect_to_image,
    compute_lidar_depth_consistency_from_uv,
    project_box3d_to_2d,
    velo_to_cam_rect,
)
from autoloop.core.schemas import Calibration, QCFlag, TrackObject


def _relative_size_diff(a: float, b: float) -> float:
    denom = max(abs(a), abs(b), 1e-6)
    return abs(a - b) / denom


def run_sequence_qc(
    seq_id: str,
    frames_objects: dict[int, list[TrackObject]],
    calib: Calibration,
    velodyne_loader: Callable[[int], np.ndarray | None] | None,
    dataset_cfg: DatasetConfig,
    image_size: tuple[int, int] | None = None,
) -> list[QCFlag]:
    """Run deterministic geometric and temporal Auto-QC rules on a sequence.

    Rules:
        1. ``QC_DEGENERATE_2D``: invalid or tiny 2D bounding box.
        2. ``QC_EMPTY_LIDAR_2D``: fewer than ``min_lidar_pts_in_2d_box`` points in 2D box
           (skipped when ``velodyne_loader`` is ``None`` or returns ``None``).
        3. ``QC_DEPTH_NOISY``: high LiDAR depth IQR inside 2D box (occlusion mixing;
           skipped when ``velodyne_loader`` is ``None`` or returns ``None``).
        4. ``QC_PROJ_3D_2D_MISMATCH``: low IoU between projected 3D cuboid and 2D box.
        5. ``QC_TEMPORAL_TELEPORT``: consecutive-frame jump > ``max_frame_jump_m`` on same track.
        6. ``QC_TEMPORAL_SIZE_JITTER``: consecutive dimension jump > ``max_size_jump_ratio``.
    """
    flags: list[QCFlag] = []
    geom = dataset_cfg.geometry
    qc = dataset_cfg.qc
    img_sz = image_size or dataset_cfg.image_size

    prev_by_track: dict[int, TrackObject] = {}
    img_w, img_h = img_sz
    for frame_id in sorted(frames_objects.keys()):
        objs = frames_objects[frame_id]
        pts_velo = velodyne_loader(frame_id) if velodyne_loader is not None else None
        frame_uv: np.ndarray | None = None
        frame_z: np.ndarray | None = None
        if pts_velo is not None:
            xyz = _ensure_xyz(pts_velo)
            if xyz.shape[0] > 0:
                pts_cam = velo_to_cam_rect(xyz, calib)
                pts_cam = pts_cam[pts_cam[:, 2] >= max(0.05, geom.min_depth_m * 0.5)]
                uv_all, z_all = cam_rect_to_image(pts_cam, calib)
                # Pre-filter strictly to image bounds & depth range ONCE per frame (~10x speedup)
                in_view = (
                    (z_all >= geom.min_depth_m)
                    & (z_all <= geom.max_depth_m)
                    & (uv_all[:, 0] >= 0.0)
                    & (uv_all[:, 0] <= img_w)
                    & (uv_all[:, 1] >= 0.0)
                    & (uv_all[:, 1] <= img_h)
                )
                frame_uv = uv_all[in_view]
                frame_z = z_all[in_view]
            else:
                frame_uv = np.empty((0, 2), dtype=np.float64)
                frame_z = np.empty((0,), dtype=np.float64)

        seen_track_ids: set[int] = set()
        for obj in objs:
            if obj.track_id >= 0:
                if obj.track_id in seen_track_ids:
                    flags.append(
                        QCFlag(
                            seq_id=seq_id,
                            frame_id=frame_id,
                            track_id=obj.track_id,
                            rule_id="QC_DUPLICATE_TRACK_ID",
                            severity="error",
                            message=f"Duplicate track_id #{obj.track_id} in frame {frame_id}",
                            details={"frame_id": frame_id},
                        )
                    )
                seen_track_ids.add(obj.track_id)
            # Rule 1: Degenerate 2D box
            if (
                not obj.box2d.is_valid
                or obj.box2d.width < qc.min_box_width_px
                or obj.box2d.height < qc.min_box_height_px
            ):
                flags.append(
                    QCFlag(
                        seq_id=seq_id,
                        frame_id=frame_id,
                        track_id=obj.track_id,
                        rule_id="QC_DEGENERATE_2D",
                        severity="error",
                        message=(
                            f"Degenerate 2D box ({obj.box2d.width:.1f}x{obj.box2d.height:.1f} px)"
                        ),
                        details={
                            "width_px": round(obj.box2d.width, 2),
                            "height_px": round(obj.box2d.height, 2),
                        },
                    )
                )
            else:
                # Rules 2 & 3: LiDAR depth consistency inside 2D box (optional if LiDAR present)
                if frame_uv is not None and frame_z is not None:
                    depth_stats = compute_lidar_depth_consistency_from_uv(
                        frame_uv,
                        frame_z,
                        obj.box2d,
                        min_depth_m=geom.min_depth_m,
                        max_depth_m=geom.max_depth_m,
                        min_pts=geom.min_lidar_pts_in_2d_box,
                        max_iqr_m=geom.max_depth_iqr_m,
                        core_crop_ratio=geom.depth_core_crop_ratio,
                    )
                    if depth_stats.is_empty:
                        flags.append(
                            QCFlag(
                                seq_id=seq_id,
                                frame_id=frame_id,
                                track_id=obj.track_id,
                                rule_id="QC_EMPTY_LIDAR_2D",
                                severity="warning",
                                message=(
                                    f"Only {depth_stats.num_points} LiDAR pts inside 2D box "
                                    f"(min={geom.min_lidar_pts_in_2d_box})"
                                ),
                                details={"num_points": depth_stats.num_points},
                            )
                        )
                    elif depth_stats.is_noisy:
                        flags.append(
                            QCFlag(
                                seq_id=seq_id,
                                frame_id=frame_id,
                                track_id=obj.track_id,
                                rule_id="QC_DEPTH_NOISY",
                                severity="warning",
                                message=(
                                    f"High depth spread IQR={depth_stats.iqr_depth_m:.2f}m "
                                    f"(max={geom.max_depth_iqr_m:.2f}m)"
                                ),
                                details={
                                    "num_points": depth_stats.num_points,
                                    "median_depth_m": round(depth_stats.median_depth_m or 0.0, 2),
                                    "iqr_depth_m": round(depth_stats.iqr_depth_m or 0.0, 2),
                                    "core_used": depth_stats.core_used,
                                    "core_num_points": depth_stats.core_num_points,
                                },
                            )
                        )

                # Rule 4: 3D -> 2D projection alignment check
                proj_2d = project_box3d_to_2d(obj.box3d, calib, img_sz)
                proj_iou = 0.0 if proj_2d is None else obj.box2d.iou(proj_2d)
                if proj_iou < qc.min_proj_2d_iou:
                    flags.append(
                        QCFlag(
                            seq_id=seq_id,
                            frame_id=frame_id,
                            track_id=obj.track_id,
                            rule_id="QC_PROJ_3D_2D_MISMATCH",
                            severity="error",
                            message=(
                                f"3D->2D projection IoU={proj_iou:.3f} "
                                f"(min={qc.min_proj_2d_iou:.2f})"
                            ),
                            details={"proj_iou": round(proj_iou, 4)},
                        )
                    )

            # Rules 5 & 6: Temporal continuity checks on consecutive or short-gap frames (dt <= 3)
            prev = prev_by_track.get(obj.track_id) if obj.track_id >= 0 else None
            dt_frames = (frame_id - prev.frame_id) if prev is not None else 0
            if prev is not None and 1 <= dt_frames <= 3:
                dx = obj.box3d.x - prev.box3d.x
                dy = obj.box3d.y - prev.box3d.y
                dz = obj.box3d.z - prev.box3d.z
                jump_m = float(np.sqrt(dx * dx + dy * dy + dz * dz))
                max_jump = qc.max_frame_jump_m * dt_frames
                if jump_m > max_jump:
                    flags.append(
                        QCFlag(
                            seq_id=seq_id,
                            frame_id=frame_id,
                            track_id=obj.track_id,
                            rule_id="QC_TEMPORAL_TELEPORT",
                            severity="error",
                            message=(
                                f"Track #{obj.track_id} jumped {jump_m:.2f}m in "
                                f"{dt_frames} frame(s) (max={max_jump:.2f}m)"
                            ),
                            details={
                                "jump_m": round(jump_m, 3),
                                "prev_frame": prev.frame_id,
                                "dt_frames": dt_frames,
                            },
                        )
                    )

                max_dim_diff = max(
                    _relative_size_diff(obj.box3d.h, prev.box3d.h),
                    _relative_size_diff(obj.box3d.w, prev.box3d.w),
                    _relative_size_diff(obj.box3d.l, prev.box3d.l),
                )
                if max_dim_diff > qc.max_size_jump_ratio:
                    flags.append(
                        QCFlag(
                            seq_id=seq_id,
                            frame_id=frame_id,
                            track_id=obj.track_id,
                            rule_id="QC_TEMPORAL_SIZE_JITTER",
                            severity="warning",
                            message=(
                                f"Track #{obj.track_id} size changed by {max_dim_diff:.1%} "
                                f"(max={qc.max_size_jump_ratio:.0%})"
                            ),
                            details={
                                "max_dim_diff_ratio": round(max_dim_diff, 4),
                                "prev_frame": prev.frame_id,
                            },
                        )
                    )

            if obj.track_id >= 0:
                prev_by_track[obj.track_id] = obj

    return flags


def summarize_qc_flags(flags: list[QCFlag]) -> dict[str, dict[str, int]]:
    """Aggregate QC flags by rule_id and severity."""
    by_rule = Counter(f.rule_id for f in flags)
    by_severity = Counter(f.severity for f in flags)
    return {
        "by_rule": dict(sorted(by_rule.items())),
        "by_severity": dict(sorted(by_severity.items())),
    }
