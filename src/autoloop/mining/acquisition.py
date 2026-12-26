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
    forbidden = set(dataset_cfg.sequence_split.val) | set(dataset_cfg.sequence_split.golden_test)
    excluded = already_selected or set()
    w = al_cfg.scoring_weights
    min_stride = al_cfg.temporal_min_stride_frames

    candidates: list[dict[str, Any]] = []
    for rec in stage1_output.get("records", []):
        seq_id = str(rec["seq_id"])
        frame_id = int(rec["frame_id"])
        if seq_id in forbidden:
            raise ValueError(
                f"DATA LEAKAGE BLOCKED: sequence '{seq_id}' belongs to val/golden_test "
                "and cannot enter Active Learning acquisition."
            )
        if (seq_id, frame_id) in excluded:
            continue

        u = float(rec.get("uncertainty_score", 0.0))
        lidar_s = float(rec.get("lidar_anomaly_score", 0.0))
        fb = vlm_feedback.get((seq_id, frame_id))
        dis = float(fb.disagreement_score) if fb is not None else 0.0
        rationale = fb.rationale if fb is not None else (
            "gated (awaiting VLM)" if rec.get("gated_for_vlm") else "stage1 only (not gated)"
        )
        composite = round(
            w.uncertainty * u + w.lidar_depth_anomaly * lidar_s + w.vlm_disagreement * dis,
            6,
        )
        candidates.append(
            {
                "seq_id": seq_id,
                "frame_id": frame_id,
                "composite_score": composite,
                "uncertainty_score": round(u, 4),
                "lidar_anomaly_score": round(lidar_s, 4),
                "vlm_disagreement_score": round(dis, 4),
                "gated_for_vlm": bool(rec.get("gated_for_vlm", False)),
                "rationale": rationale,
            }
        )

    candidates.sort(key=lambda r: (-r["composite_score"], r["seq_id"], r["frame_id"]))

    chosen: list[dict[str, Any]] = []
    leftover: list[dict[str, Any]] = []
    chosen_by_seq: dict[str, list[int]] = {}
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
