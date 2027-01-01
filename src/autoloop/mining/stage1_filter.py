"""Stage 1 zero-CU local mining gate: summed binary entropy + LiDAR corridor anomaly."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from autoloop.config import ActiveLearningConfig, GeometryConfig
from autoloop.core.geometry import (
    _ensure_xyz,
    cam_rect_to_image,
    compute_lidar_depth_consistency_from_uv,
    velo_to_cam_rect,
)
from autoloop.core.schemas import Calibration, Detection2D

_VRU_CLASSES = frozenset({"pedestrian", "cyclist"})


def compute_detection_uncertainty(det: Detection2D) -> float:
    """Compute per-detection uncertainty in [0, 1] using normalized binary Shannon entropy."""
    score = float(det.score)
    if not math.isfinite(score):
        score = 0.5
    p = min(1.0 - 1e-6, max(1e-6, score))
    u_conf = -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))
    if len(det.class_probs) >= 2:
        probs = [max(0.0, float(v)) for v in det.class_probs.values()]
        total = sum(probs)
        if total > 0.0:
            norm_probs = [v / total for v in probs if v > 0.0]
            entropy = -sum(v * math.log(v) for v in norm_probs)
            u_ent = min(1.0, max(0.0, entropy / math.log(len(det.class_probs))))
            return float(0.6 * u_conf + 0.4 * u_ent)
    return float(u_conf)


def compute_frame_uncertainty(
    detections: list[Detection2D],
    candidate_conf_threshold: float = 0.10,
    vru_class_weight: float = 1.5,
    decay_scale: float = 0.25,
) -> float:
    """Aggregate frame-level expected error via VRU-weighted summed detection entropy.

    Sums per-box binary entropy across candidate boxes (``score >= candidate_conf_threshold``)
    and maps into ``[0, 1)`` via ``1 - exp(-decay_scale * raw_sum)``.
    """
    raw_sum = 0.0
    for det in detections:
        score = float(det.score)
        if not math.isfinite(score) or score < candidate_conf_threshold:
            continue
        w_cls = vru_class_weight if det.canonical_class in _VRU_CLASSES else 1.0
        raw_sum += w_cls * compute_detection_uncertainty(det)
    if raw_sum <= 0.0:
        return 0.0
    return round(1.0 - math.exp(-decay_scale * raw_sum), 6)


def compute_frame_lidar_anomaly(
    detections: list[Detection2D],
    points_velo: np.ndarray | None,
    calib: Calibration | None,
    geom_cfg: GeometryConfig,
    image_size: tuple[int, int],
    operating_conf_threshold: float = 0.20,
    corridor_half_width_m: float = 4.5,
    corridor_z_range_m: tuple[float, float] = (3.0, 35.0),
    corridor_y_range_m: tuple[float, float] = (-1.0, 1.35),
    cell_size_m: float = 0.5,
    min_pts_per_cell: int = 5,
) -> dict[str, Any]:
    """Score cross-modal 2D-detection vs LiDAR geometry anomalies.

    Evaluates box-level LiDAR consistency strictly on operating detections
    (``score >= operating_conf_threshold``) and counts unexplained BEV cells inside the
    forward driving corridor in **KITTI rectified camera coordinates**:
      - ``+X`` right (lateral): ``|x_cam| <= corridor_half_width_m``
        (equivalent to ``|y_velo| <= corridor_half_width_m`` in Velodyne coords)
      - ``+Y`` down (vertical, road plane ~1.65-1.75m): ``y_min <= y_cam <= y_max``
      - ``+Z`` forward (depth): ``z_min <= z_cam <= z_max``
    """
    if points_velo is None or calib is None or points_velo.size == 0:
        return {
            "lidar_available": False,
            "anomaly_score": 0.0,
            "empty_box_count": 0,
            "noisy_box_count": 0,
            "empty_box_ratio": 0.0,
            "noisy_box_ratio": 0.0,
            "unexplained_corridor_cells": 0,
            "unexplained_lidar_ratio": 0.0,
            "corridor_frame": "cam_rect_x",
            "corridor_half_width_m": corridor_half_width_m,
        }

    xyz = _ensure_xyz(points_velo)
    if xyz.shape[0] == 0:
        return {
            "lidar_available": False,
            "anomaly_score": 0.0,
            "empty_box_count": 0,
            "noisy_box_count": 0,
            "empty_box_ratio": 0.0,
            "noisy_box_ratio": 0.0,
            "unexplained_corridor_cells": 0,
            "unexplained_lidar_ratio": 0.0,
            "corridor_frame": "cam_rect_x",
            "corridor_half_width_m": corridor_half_width_m,
        }

    op_dets = [
        d
        for d in detections
        if math.isfinite(float(d.score)) and d.score >= operating_conf_threshold
    ]

    # Project LiDAR ONCE per frame from Velodyne -> KITTI rectified camera frame (cam_rect)
    pts_cam = velo_to_cam_rect(xyz, calib)
    cull_cam = pts_cam[pts_cam[:, 2] >= max(0.05, geom_cfg.min_depth_m * 0.5)]
    img_w, img_h = image_size
    uv_all, depth_all = cam_rect_to_image(cull_cam, calib)
    in_bounds = (
        (depth_all >= geom_cfg.min_depth_m)
        & (depth_all <= geom_cfg.max_depth_m)
        & (uv_all[:, 0] >= 0.0)
        & (uv_all[:, 0] <= img_w)
        & (uv_all[:, 1] >= 0.0)
        & (uv_all[:, 1] <= img_h)
    )
    frame_uv = uv_all[in_bounds]
    frame_z = depth_all[in_bounds]

    empty_count = 0
    noisy_count = 0
    for det in op_dets:
        stats = compute_lidar_depth_consistency_from_uv(
            frame_uv,
            frame_z,
            det.box2d,
            min_depth_m=geom_cfg.min_depth_m,
            max_depth_m=geom_cfg.max_depth_m,
            min_pts=geom_cfg.min_lidar_pts_in_2d_box,
            max_iqr_m=geom_cfg.max_depth_iqr_m,
            core_crop_ratio=geom_cfg.depth_core_crop_ratio,
        )
        if stats.is_empty:
            empty_count += 1
        elif stats.is_noisy:
            noisy_count += 1

    n_det = len(op_dets)
    empty_ratio = (empty_count / n_det) if n_det > 0 else 0.0
    noisy_ratio = (noisy_count / n_det) if n_det > 0 else 0.0

    # Lateral driving corridor in KITTI cam_rect: |x_cam| <= corridor_half_width_m
    # (corresponds to |y_velo| <= corridor_half_width_m in Velodyne coords).
    z_min, z_max = corridor_z_range_m
    y_min, y_max = corridor_y_range_m
    corridor_mask = (
        (np.abs(cull_cam[:, 0]) <= corridor_half_width_m)
        & (cull_cam[:, 2] >= z_min)
        & (cull_cam[:, 2] <= z_max)
        & (cull_cam[:, 1] >= y_min)
        & (cull_cam[:, 1] <= y_max)
        & in_bounds
    )
    corr_uv = uv_all[corridor_mask]
    corr_cam = cull_cam[corridor_mask]
    unexplained_ratio = 0.0
    unexplained_cells = 0
    if corr_uv.shape[0] > 0:
        covered = np.zeros(corr_uv.shape[0], dtype=bool)
        for det in op_dets:
            b = det.box2d
            covered |= (
                (corr_uv[:, 0] >= b.x1)
                & (corr_uv[:, 0] <= b.x2)
                & (corr_uv[:, 1] >= b.y1)
                & (corr_uv[:, 1] <= b.y2)
            )
        unexplained_ratio = float(np.mean(~covered))
        unexp_cam = corr_cam[~covered]
        if unexp_cam.shape[0] > 0:
            gx = np.floor(unexp_cam[:, 0] / cell_size_m).astype(np.int32)
            gz = np.floor(unexp_cam[:, 2] / cell_size_m).astype(np.int32)
            _, counts = np.unique(gx * 10000 + gz, return_counts=True)
            unexplained_cells = int(np.sum(counts >= min_pts_per_cell))

    raw_penalty = 0.60 * empty_count + 0.35 * noisy_count + 0.08 * min(unexplained_cells, 12)
    score = (1.0 - math.exp(-raw_penalty)) if raw_penalty > 0.0 else 0.0
    return {
        "lidar_available": True,
        "anomaly_score": round(score, 4),
        "empty_box_count": empty_count,
        "noisy_box_count": noisy_count,
        "empty_box_ratio": round(empty_ratio, 4),
        "noisy_box_ratio": round(noisy_ratio, 4),
        "unexplained_corridor_cells": unexplained_cells,
        "unexplained_lidar_ratio": round(unexplained_ratio, 4),
        "corridor_frame": "cam_rect_x",
        "corridor_half_width_m": corridor_half_width_m,
    }


def run_stage1_gate(
    frame_records: list[dict[str, Any]],
    al_cfg: ActiveLearningConfig,
) -> dict[str, Any]:
    """Rank frames by cheap Stage 1 signals and gate top fraction for VLM Critic."""
    w_u = al_cfg.scoring_weights.uncertainty
    w_l = al_cfg.scoring_weights.lidar_depth_anomaly
    denom = max(1e-9, w_u + w_l)
    norm_u = w_u / denom
    norm_l = w_l / denom

    scored: list[dict[str, Any]] = []
    for rec in frame_records:
        u = float(rec.get("uncertainty_score", 0.0))
        lidar_s = float(rec.get("lidar_anomaly_score", 0.0))
        priority = round(norm_u * u + norm_l * lidar_s, 6)
        copied = dict(rec)
        copied["stage1_priority"] = priority
        copied["gated_for_vlm"] = False
        scored.append(copied)

    total = len(scored)
    gated_count = 0
    if total > 0:
        ranked_indices = sorted(
            range(total),
            key=lambda i: (
                -scored[i]["stage1_priority"],
                str(scored[i]["seq_id"]),
                int(scored[i]["frame_id"]),
            ),
        )
        gated_count = max(1, round(total * al_cfg.vlm_gate_top_fraction))
        gated_count = min(gated_count, total)
        for idx in ranked_indices[:gated_count]:
            scored[idx]["gated_for_vlm"] = True

    savings_pct = ((total - gated_count) / total * 100.0) if total > 0 else 0.0
    return {
        "total_frames": total,
        "gated_count": gated_count,
        "vlm_gate_top_fraction": al_cfg.vlm_gate_top_fraction,
        "estimated_vlm_savings_pct": round(savings_pct, 2),
        "records": scored,
    }
