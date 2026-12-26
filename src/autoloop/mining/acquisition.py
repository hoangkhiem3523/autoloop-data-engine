"""Composite Active Learning acquisition ranker with strict anti-leakage and stride guards."""

from __future__ import annotations

from typing import Any

from autoloop.config import ActiveLearningConfig, DatasetConfig, compute_dict_sha256
from autoloop.models.base import CriticFeedback


def select_active_learning_batch(
    stage1_output: dict[str, Any],
    vlm_feedback: dict[tuple[str, int], CriticFeedback],
    al_cfg: ActiveLearningConfig,
    dataset_cfg: DatasetConfig,
    target_k: int,
    already_selected: set[tuple[str, int]] | None = None,
) -> dict[str, Any]:
    """Select top-K informative & temporally diverse frames strictly from train_pool.

    Raises ``ValueError`` if any record belongs to ``val`` or ``golden_test``.
    """
    allowed_pool = set(dataset_cfg.sequence_split.train_pool)
    excluded = already_selected or set()
    w = al_cfg.scoring_weights
    min_stride = al_cfg.temporal_min_stride_frames

    candidates: list[dict[str, Any]] = []
    for rec in stage1_output.get("records", []):
        seq_id = str(rec["seq_id"]).strip()
        frame_id = int(rec["frame_id"])
        if seq_id not in allowed_pool:
            raise ValueError(
                f"DATA LEAKAGE BLOCKED: sequence '{seq_id}' is not in train_pool "
                "and cannot enter Active Learning acquisition."
            )
        if (seq_id, frame_id) in excluded:
            continue

        u = float(rec.get("uncertainty_score", 0.0))
        lidar_s = float(rec.get("lidar_anomaly_score", 0.0))
        fb = vlm_feedback.get((seq_id, frame_id))
        gated = bool(rec.get("gated_for_vlm", False))
        if fb is not None:
            vlm_status = "evaluated"
            dis_score: float | None = round(float(fb.disagreement_score), 4)
            dis_for_composite = float(fb.disagreement_score)
            rationale = fb.rationale
        elif gated:
            vlm_status = "missing"
            dis_score = None
            dis_for_composite = 0.0
            rationale = "gated (awaiting VLM)"
        else:
            vlm_status = "not_gated"
            dis_score = None
            dis_for_composite = 0.0
            rationale = "stage1 only (not gated)"
        composite = round(
            w.uncertainty * u
            + w.lidar_depth_anomaly * lidar_s
            + w.vlm_disagreement * dis_for_composite,
            6,
        )
        candidates.append(
            {
                "seq_id": seq_id,
                "frame_id": frame_id,
                "composite_score": composite,
                "uncertainty_score": round(u, 4),
                "lidar_anomaly_score": round(lidar_s, 4),
                "vlm_disagreement_score": dis_score,
                "vlm_status": vlm_status,
                "gated_for_vlm": gated,
                "rationale": rationale,
            }
        )

    candidates.sort(key=lambda r: (-r["composite_score"], r["seq_id"], r["frame_id"]))

    chosen: list[dict[str, Any]] = []
    leftover: list[dict[str, Any]] = []
    chosen_by_seq: dict[str, list[int]] = {}
    # Seed stride spacing from already_selected so Round 2+ avoids adjacent frames (RT-14)
    for ex_seq, ex_fid in excluded:
        chosen_by_seq.setdefault(ex_seq, []).append(ex_fid)
    cap = max(0, min(target_k, len(candidates)))

    for cand in candidates:
        if len(chosen) >= cap:
            break
        seq_fids = chosen_by_seq.setdefault(cand["seq_id"], [])
        if all(abs(cand["frame_id"] - prev_fid) >= min_stride for prev_fid in seq_fids):
            chosen.append(cand)
            seq_fids.append(cand["frame_id"])
        else:
            leftover.append(cand)

    if len(chosen) < cap:
        for cand in leftover:
            if len(chosen) >= cap:
                break
            chosen.append(cand)

    selection_keys: dict[str, list[int]] = {}
    for item in chosen:
        selection_keys.setdefault(item["seq_id"], []).append(item["frame_id"])
    for seq_id in selection_keys:
        selection_keys[seq_id].sort()

    return {
        "total_candidates": len(candidates),
        "selected_count": len(chosen),
        "target_k": target_k,
        "temporal_min_stride_frames": min_stride,
        "vlm_savings_pct": stage1_output.get("estimated_vlm_savings_pct", 0.0),
        "selection_sha256": compute_dict_sha256(selection_keys),
        "selected_frames": selection_keys,
        "queue": chosen,
    }
