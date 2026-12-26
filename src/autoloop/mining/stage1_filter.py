"""Stage 1 zero-CU local mining gate: prediction uncertainty + LiDAR depth anomaly."""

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
from autoloop.core.schemas import Calibration
from autoloop.models.base import Detection2D


def compute_detection_uncertainty(det: Detection2D) -> float:
    """Compute per-detection uncertainty in [0, 1], peaking near confidence = 0.5."""
    score = float(det.score)
    if not math.isfinite(score):
        score = 0.5
    score = min(1.0, max(0.0, score))
    u_conf = 1.0 - abs(2.0 * score - 1.0)
    if len(det.class_probs) >= 2:
        probs = [max(0.0, float(p)) for p in det.class_probs.values()]
        total = sum(probs)
        if total > 0.0:
            norm_probs = [p / total for p in probs if p > 0.0]
            entropy = -sum(p * math.log(p) for p in norm_probs)
            u_ent = min(1.0, max(0.0, entropy / math.log(len(det.class_probs))))
            return float(0.6 * u_conf + 0.4 * u_ent)
    return float(u_conf)


def compute_frame_uncertainty(detections: list[Detection2D]) -> float:
    """Aggregate frame-level uncertainty from student detections.

    Empty detection frames return 0.35 (neutral-elevated) so total misses are not buried
    at 0.0 when LiDAR detects unexplained foreground objects.
    """
    if not detections:
        return 0.35
    uncertainties = sorted((compute_detection_uncertainty(d) for d in detections), reverse=True)
    top3 = uncertainties[:3]
    top3_mean = sum(top3) / len(top3)
    borderline = sum(1 for d in detections if 0.15 <= d.score <= 0.55)
    borderline_ratio = borderline / len(detections)
    return float(min(1.0, max(0.0, 0.7 * top3_mean + 0.3 * borderline_ratio)))


def compute_frame_lidar_anomaly(
    detections: list[Detection2D],
    points_velo: np.ndarray | None,
    calib: Calibration | None,
    geom_cfg: GeometryConfig,
    image_size: tuple[int, int],
) -> dict[str, Any]:
    """Score cross-modal 2D-detection vs LiDAR geometry anomalies.

    Catches:
      - Ghost False Positives (2D boxes containing < min_lidar_pts_in_2d_box points)
      - Depth-noisy boxes (high IQR mixing foreground/background)
      - Missed foreground objects (elevated road-plane-filtered LiDAR points outside all 2D boxes)
    """
    if points_velo is None or calib is None or points_velo.size == 0:
        return {
            "lidar_available": False,
            "anomaly_score": 0.0,
            "empty_box_ratio": 0.0,
            "noisy_box_ratio": 0.0,
            "unexplained_lidar_ratio": 0.0,
        }

    # Project LiDAR ONCE per frame for both per-box consistency and foreground coverage (RT-16)
    xyz = _ensure_xyz(points_velo)
    if xyz.shape[0] == 0:
        return {
            "lidar_available": False,
            "anomaly_score": 0.0,
            "empty_box_ratio": 0.0,
            "noisy_box_ratio": 0.0,
            "unexplained_lidar_ratio": 0.0,
        }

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
    for det in detections:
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

    n_det = len(detections)
    empty_ratio = (empty_count / n_det) if n_det > 0 else 0.0
    noisy_ratio = (noisy_count / n_det) if n_det > 0 else 0.0

    # Foreground elevated LiDAR check (in rectified cam0: +Y down, road ~ y=1.65-1.75m)
    fg_mask = (
        (cull_cam[:, 2] >= 3.0)
        & (cull_cam[:, 2] <= 45.0)
        & (cull_cam[:, 1] >= -2.5)
        & (cull_cam[:, 1] <= 1.35)
        & in_bounds
    )
    uv_view = uv_all[fg_mask]
    unexplained_ratio = 0.0
    if uv_view.shape[0] > 0:
        covered = np.zeros(uv_view.shape[0], dtype=bool)
        for det in detections:
            b = det.box2d
            covered |= (
                (uv_view[:, 0] >= b.x1)
                & (uv_view[:, 0] <= b.x2)
                & (uv_view[:, 1] >= b.y1)
                & (uv_view[:, 1] <= b.y2)
            )
        unexplained_ratio = float(np.mean(~covered))

    score = min(1.0, max(0.0, 0.45 * empty_ratio + 0.25 * noisy_ratio + 0.30 * unexplained_ratio))
    return {
        "lidar_available": True,
        "anomaly_score": round(score, 4),
        "empty_box_ratio": round(empty_ratio, 4),
        "noisy_box_ratio": round(noisy_ratio, 4),
        "unexplained_lidar_ratio": round(unexplained_ratio, 4),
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
