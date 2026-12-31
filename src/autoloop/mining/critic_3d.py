"""Stage 2 3D <-> 2D Cross-Modal Critic and leakage-safe 3D active learning queue builder."""

from __future__ import annotations

from typing import Any

import numpy as np

from autoloop.config import ActiveLearningConfig, DatasetConfig, compute_dict_sha256
from autoloop.core.geometry import points_in_box3d_velo, project_box3d_to_2d
from autoloop.core.schemas import Box2D, Box3D, Calibration
from autoloop.core.splits import validate_sequence_split
from autoloop.models.base import Detection2D, Detection3D

CLASS_DIM_PRIORS_M: dict[str, dict[str, tuple[float, float]]] = {
    "car": {"h": (1.1, 2.8), "w": (1.3, 2.5), "l": (2.4, 6.5)},
    "pedestrian": {"h": (1.0, 2.3), "w": (0.25, 1.2), "l": (0.25, 1.4)},
    "cyclist": {"h": (1.1, 2.3), "w": (0.35, 1.3), "l": (1.0, 2.6)},
}


def is_dimension_outlier(canonical_class: str, box: Box3D) -> bool:
    """Return True if a predicted 3D box falls outside physical class dimension priors."""
    priors = CLASS_DIM_PRIORS_M.get(canonical_class)
    if priors is None:
        return False
    h_lo, h_hi = priors["h"]
    w_lo, w_hi = priors["w"]
    l_lo, l_hi = priors["l"]
    return not (h_lo <= box.h <= h_hi and w_lo <= box.w <= w_hi and l_lo <= box.l <= l_hi)


def compute_3d_2d_cross_modal_critic(
    seq_id: str,
    frame_id: int,
    dets_2d: list[Detection2D],
    dets_3d: list[Detection3D],
    calib: Calibration,
    image_size: tuple[int, int],
    pts_velo: np.ndarray | None = None,
    iou_threshold: float = 0.40,
    min_2d_conf: float = 0.40,
    min_lidar_pts: int = 3,
    ignore_boxes: list[Box2D] | None = None,
    ignore_ioa_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compare 3D detector outputs projected onto cam2 against 2D detections + LiDAR density."""
    # Filter high-confidence 2D detections for missed-3D checks
    proj_3d: list[tuple[int, Detection3D, Any]] = []
    empty_3d_box_count = 0
    dim_outlier_count = 0

    for idx, d3 in enumerate(dets_3d):
        if is_dimension_outlier(d3.canonical_class, d3.box3d):
            dim_outlier_count += 1
        if pts_velo is not None and pts_velo.size > 0:
            inside_mask = points_in_box3d_velo(pts_velo, d3.box3d, calib)
            if int(np.count_nonzero(inside_mask)) < min_lidar_pts:
                empty_3d_box_count += 1
        box2d = project_box3d_to_2d(d3.box3d, calib, image_size)
        if box2d is not None and box2d.is_valid:
            proj_3d.append((idx, d3, box2d))

    # Greedy 1-to-1 IoU matching between 2D dets and projected 3D dets
    pairs: list[tuple[float, int, int]] = []
    for i2, d2 in enumerate(dets_2d):
        for p_pos, (_, _, box3_2d) in enumerate(proj_3d):
            iou = d2.box2d.iou(box3_2d)
            if iou >= iou_threshold:
                pairs.append((iou, i2, p_pos))
    pairs.sort(key=lambda x: -x[0])

    matched_2d: set[int] = set()
    matched_3d: set[int] = set()
    matched_same_class = 0
    class_conflicts = 0

    for _, i2, p_pos in pairs:
        if i2 in matched_2d or p_pos in matched_3d:
            continue
        matched_2d.add(i2)
        matched_3d.add(p_pos)
        if dets_2d[i2].canonical_class == proj_3d[p_pos][1].canonical_class:
            matched_same_class += 1
        else:
            class_conflicts += 1

    ign = ignore_boxes or []
    ghost_3d_count = 0
    ghost_3d_ignored_in_dontcare = 0
    for p_pos, (_, _, box3_2d) in enumerate(proj_3d):
        if p_pos in matched_3d:
            continue
        if ign and any(box3_2d.ioa(ib) >= ignore_ioa_threshold for ib in ign):
            ghost_3d_ignored_in_dontcare += 1
        else:
            ghost_3d_count += 1

    missed_3d_count = 0
    missed_3d_ignored_in_dontcare = 0
    for i2, d2 in enumerate(dets_2d):
        if i2 in matched_2d or d2.score < min_2d_conf:
            continue
        if ign and any(d2.box2d.ioa(ib) >= ignore_ioa_threshold for ib in ign):
            missed_3d_ignored_in_dontcare += 1
        else:
            missed_3d_count += 1

    # Weighted cross-modal disagreement score bounded to [0.0, 1.0]
    raw_penalty = (
        0.30 * ghost_3d_count
        + 0.30 * missed_3d_count
        + 0.35 * class_conflicts
        + 0.25 * empty_3d_box_count
        + 0.20 * dim_outlier_count
    )
    eff_2d = len(dets_2d) - missed_3d_ignored_in_dontcare
    eff_3d = len(proj_3d) - ghost_3d_ignored_in_dontcare
    denom = max(1.0, float(max(eff_2d, eff_3d)))
    cross_modal_score = round(min(1.0, raw_penalty / denom), 4)

    reasons: list[str] = []
    if ghost_3d_count:
        reasons.append(f"{ghost_3d_count} ghost 3D")
    if missed_3d_count:
        reasons.append(f"{missed_3d_count} missed 3D")
    if class_conflicts:
        reasons.append(f"{class_conflicts} class conflict")
    if empty_3d_box_count:
        reasons.append(f"{empty_3d_box_count} empty 3D box")
    if dim_outlier_count:
        reasons.append(f"{dim_outlier_count} dim outlier")
    rationale = ", ".join(reasons) if reasons else "3D-2D agreement"

    return {
        "seq_id": seq_id,
        "frame_id": frame_id,
        "matched_same_class": matched_same_class,
        "class_conflicts": class_conflicts,
        "ghost_3d_count": ghost_3d_count,
        "ghost_3d_ignored_in_dontcare": ghost_3d_ignored_in_dontcare,
        "missed_3d_count": missed_3d_count,
        "missed_3d_ignored_in_dontcare": missed_3d_ignored_in_dontcare,
        "empty_3d_box_count": empty_3d_box_count,
        "dimension_outlier_count": dim_outlier_count,
        "cross_modal_score": cross_modal_score,
        "rationale": rationale,
    }


def build_stage2_mining_queue(
    frame_records: list[dict[str, Any]],
    dataset_cfg: DatasetConfig,
    al_cfg: ActiveLearningConfig,
    target_k: int,
) -> dict[str, Any]:
    """Build a deterministic, leakage-free Stage 2 3D mining queue with temporal stride."""
    if target_k <= 0:
        raise ValueError(f"target_k must be > 0, got {target_k}")
    validate_sequence_split(dataset_cfg.sequence_split)
    allowed_pool = set(dataset_cfg.sequence_split.train_pool)
    forbidden = set(dataset_cfg.sequence_split.val) | set(dataset_cfg.sequence_split.golden_test)
    min_stride = al_cfg.temporal_min_stride_frames

    for rec in frame_records:
        seq_id = str(rec["seq_id"])
        if seq_id in forbidden or seq_id not in allowed_pool:
            raise ValueError(
                f"DATA LEAKAGE BLOCKED in build_stage2_mining_queue: "
                f"sequence '{seq_id}' is outside train_pool."
            )

    ranked = sorted(
        frame_records,
        key=lambda r: (
            -float(r.get("cross_modal_score", 0.0)),
            str(r["seq_id"]),
            int(r["frame_id"]),
        ),
    )

    selected: list[dict[str, Any]] = []
    leftover: list[dict[str, Any]] = []
    selected_by_seq: dict[str, list[int]] = {}
    for rec in ranked:
        if len(selected) >= target_k:
            break
        seq_id = str(rec["seq_id"])
        fid = int(rec["frame_id"])
        existing = selected_by_seq.get(seq_id, [])
        if all(abs(fid - e) >= min_stride for e in existing):
            selected.append(rec)
            selected_by_seq.setdefault(seq_id, []).append(fid)
        else:
            leftover.append(rec)

    if len(selected) < target_k:
        for rec in leftover:
            if len(selected) >= target_k:
                break
            selected.append(rec)

    sel_keys = [(str(r["seq_id"]), int(r["frame_id"])) for r in selected]
    return {
        "stage": "stage2_3d_cross_modal",
        "total_candidates": len(frame_records),
        "target_k": target_k,
        "selected_count": len(selected),
        "temporal_min_stride_frames": min_stride,
        "selection_sha256": compute_dict_sha256({"selected": sel_keys, "stride": min_stride}),
        "queue": selected,
    }
