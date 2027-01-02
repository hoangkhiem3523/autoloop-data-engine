"""Exact pure-NumPy 3D/BEV slice evaluator, regression gate, and post-prelabel benchmark."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np

from autoloop.config import DatasetConfig, Prelabel3DConfig
from autoloop.core.geometry import (
    compute_3d_iou,
    compute_bev_iou,
    parse_kitti_calib,
    points_in_box3d_velo,
    project_box3d_to_2d,
)
from autoloop.core.schemas import (
    Box2D,
    Box3D,
    Calibration,
    Detection3D,
    MissingIdCandidate,
    TrackObject,
)
from autoloop.data.eda import count_sequence_frames, resolve_sequence_image_size
from autoloop.data.kitti_tracking import (
    load_velodyne_bin,
    parse_kitti_tracking_labels,
    tag_object_slices,
)
from autoloop.prelabel.refiner_4d import (
    parse_kitti_oxts_poses,
    refine_3d_prelabels_sequence,
    wrap_angle,
)
from autoloop.prelabel.triage_3d import detect_missing_id_candidates, triage_3d_tracks

DEFAULT_3D_IOU_THRESHOLDS: dict[str, float] = {
    "car": 0.70,
    "pedestrian": 0.50,
    "cyclist": 0.50,
}
_SLICE_NAMES_3D = ("easy", "moderate", "hard", "occluded", "far")


def _interpolated_ap(recalls: list[float], precisions: list[float]) -> float:
    """All-point continuous interpolated Average Precision (Pascal VOC 2010+ / COCO style)."""
    if not recalls:
        return 0.0
    mrec = [0.0, *recalls, 1.0]
    mpre = [0.0, *precisions, 0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = 0.0
    for i in range(1, len(mrec)):
        if mrec[i] != mrec[i - 1]:
            ap += (mrec[i] - mrec[i - 1]) * mpre[i]
    return float(ap)


def load_predictions_3d_json(path: Path) -> dict[tuple[str, int], list[Detection3D]]:
    """Load 3D predictions JSON into ``{(seq_id, frame_id): [Detection3D, ...]}``."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("3D predictions JSON must be a list of frame dicts")
    by_key: dict[tuple[str, int], list[Detection3D]] = {}
    for entry in raw:
        key = (str(entry["seq_id"]), int(entry["frame_id"]))
        dets: list[Detection3D] = []
        for d in entry.get("detections", []):
            b = d["box3d"]
            dets.append(
                Detection3D(
                    canonical_class=str(d["canonical_class"]),
                    score=float(d.get("score", 1.0)),
                    box3d=Box3D(
                        h=float(b["h"]),
                        w=float(b["w"]),
                        l=float(b["l"]),
                        x=float(b["x"]),
                        y=float(b["y"]),
                        z=float(b["z"]),
                        rotation_y=float(b["rotation_y"]),
                    ),
                    track_id=int(d.get("track_id", -1)),
                )
            )
        by_key[key] = dets
    return by_key


def _parse_eval_ignore_3d_and_2d(
    label_path: Path,
    ignore_eval_map: dict[str, str],
) -> tuple[
    dict[int, list[tuple[str, Box3D]]],
    dict[int, list[tuple[str, Box2D]]],
]:
    """Extract eval-time ignore boxes: 3D for Person/Truck/etc. and 2D IoA for DontCare."""
    ign_3d: dict[int, list[tuple[str, Box3D]]] = {}
    ign_2d: dict[int, list[tuple[str, Box2D]]] = {}
    if not ignore_eval_map or not label_path.is_file():
        return ign_3d, ign_2d
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 17:
            continue
        raw_type = parts[2]
        target = ignore_eval_map.get(raw_type)
        if target is None:
            continue
        fid = int(parts[0])
        b2 = Box2D(
            x1=float(parts[6]),
            y1=float(parts[7]),
            x2=float(parts[8]),
            y2=float(parts[9]),
        )
        if b2.is_valid:
            ign_2d.setdefault(fid, []).append((target, b2))
        h, w, length = float(parts[10]), float(parts[11]), float(parts[12])
        x, y, z, ry = float(parts[13]), float(parts[14]), float(parts[15]), float(parts[16])
        if h > 0.0 and w > 0.0 and length > 0.0 and z > 0.0:
            ign_3d.setdefault(fid, []).append(
                (target, Box3D(h=h, w=w, l=length, x=x, y=y, z=z, rotation_y=ry))
            )
    return ign_3d, ign_2d


def _compute_ap_for_mode(
    gt_by_key: dict[tuple[str, int], list[TrackObject]],
    ignore_by_key: dict[tuple[str, int], list[TrackObject]],
    preds_by_key: dict[tuple[str, int], list[Detection3D]],
    cls_name: str,
    iou_thresh: float,
    mode: Literal["3d", "bev"],
    *,
    raw_ignore_3d_by_key: dict[tuple[str, int], list[tuple[str, Box3D]]] | None = None,
    raw_ignore_2d_by_key: dict[tuple[str, int], list[tuple[str, Box2D]]] | None = None,
    calib_by_seq: dict[str, Calibration] | None = None,
    image_size_by_seq: dict[str, tuple[int, int]] | None = None,
) -> tuple[float, float, int]:
    iou_fn = compute_3d_iou if mode == "3d" else compute_bev_iou
    gt_cls: dict[tuple[str, int], list[Box3D]] = {}
    matched: dict[tuple[str, int], list[bool]] = {}
    total_gt = 0
    for key, objs in gt_by_key.items():
        boxes = [o.box3d for o in objs if o.canonical_class == cls_name]
        if boxes:
            gt_cls[key] = boxes
            matched[key] = [False] * len(boxes)
            total_gt += len(boxes)

    ign_cls: dict[tuple[str, int], list[Box3D]] = {}
    for key, objs in ignore_by_key.items():
        boxes = [o.box3d for o in objs if o.canonical_class == cls_name]
        if boxes:
            ign_cls[key] = boxes

    all_preds: list[tuple[float, tuple[str, int], Box3D]] = []
    for key, dets in preds_by_key.items():
        for d in dets:
            if d.canonical_class == cls_name:
                all_preds.append((d.score, key, d.box3d))
    all_preds.sort(key=lambda x: -x[0])

    if total_gt == 0:
        return 0.0, 0.0, 0

    tps: list[int] = []
    fps: list[int] = []
    for _, key, pbox in all_preds:
        g_boxes = gt_cls.get(key, [])
        best_iou = 0.0
        best_idx = -1
        for i, gbox in enumerate(g_boxes):
            if matched[key][i]:
                continue
            ov = iou_fn(pbox, gbox)
            if ov > best_iou:
                best_iou = ov
                best_idx = i
        if best_idx >= 0 and best_iou >= iou_thresh:
            matched[key][best_idx] = True
            tps.append(1)
            fps.append(0)
            continue

        # Ignore out-of-slice objects & eval ignore classes (DontCare/Person)
        is_ignored = any(iou_fn(pbox, ib) >= iou_thresh for ib in ign_cls.get(key, []))
        if not is_ignored and raw_ignore_3d_by_key:
            for tgt, ib3 in raw_ignore_3d_by_key.get(key, []):
                if tgt in ("*", cls_name) and iou_fn(pbox, ib3) >= iou_thresh:
                    is_ignored = True
                    break
        if not is_ignored and raw_ignore_2d_by_key and calib_by_seq:
            seq_id = key[0]
            cal = calib_by_seq.get(seq_id)
            img_sz = (image_size_by_seq or {}).get(seq_id, (1242, 375))
            if cal is not None:
                proj = project_box3d_to_2d(pbox, cal, img_sz)
                if proj is not None:
                    for tgt, ib2 in raw_ignore_2d_by_key.get(key, []):
                        if tgt == "*" and proj.ioa(ib2) >= 0.50:
                            is_ignored = True
                            break
                        if tgt == cls_name and proj.iou(ib2) >= 0.50:
                            is_ignored = True
                            break
        if not is_ignored:
            tps.append(0)
            fps.append(1)

    cum_tp = 0
    cum_fp = 0
    recalls: list[float] = []
    precisions: list[float] = []
    for t, f in zip(tps, fps, strict=True):
        cum_tp += t
        cum_fp += f
        recalls.append(cum_tp / total_gt)
        precisions.append(cum_tp / max(1, cum_tp + cum_fp))
    ap = _interpolated_ap(recalls, precisions)
    recall = cum_tp / total_gt
    return round(ap, 4), round(recall, 4), total_gt


def _evaluate_subset_3d(
    gt_by_key: dict[tuple[str, int], list[TrackObject]],
    ignore_by_key: dict[tuple[str, int], list[TrackObject]],
    preds_by_key: dict[tuple[str, int], list[Detection3D]],
    classes: list[str],
    thresholds: dict[str, float],
    **ignore_kwargs: Any,
) -> dict[str, Any]:
    per_class: dict[str, dict[str, Any]] = {}
    ap3d_vals: list[float] = []
    apbev_vals: list[float] = []
    rec3d_vals: list[float] = []
    gt_total = 0
    for cls_name in classes:
        thr = thresholds.get(cls_name, 0.50)
        ap3d, rec3d, cnt = _compute_ap_for_mode(
            gt_by_key, ignore_by_key, preds_by_key, cls_name, thr, "3d", **ignore_kwargs
        )
        apbev, recbev, _ = _compute_ap_for_mode(
            gt_by_key, ignore_by_key, preds_by_key, cls_name, thr, "bev", **ignore_kwargs
        )
        per_class[cls_name] = {
            "iou_threshold": thr,
            "gt_count": cnt,
            "ap_3d": ap3d,
            "recall_3d": rec3d,
            "ap_bev": apbev,
            "recall_bev": recbev,
        }
        gt_total += cnt
        if cnt > 0:
            ap3d_vals.append(ap3d)
            apbev_vals.append(apbev)
            rec3d_vals.append(rec3d)

    return {
        "gt_count": gt_total,
        "mAP_3d": round(sum(ap3d_vals) / len(ap3d_vals), 4) if ap3d_vals else 0.0,
        "mAP_bev": round(sum(apbev_vals) / len(apbev_vals), 4) if apbev_vals else 0.0,
        "recall_3d": round(sum(rec3d_vals) / len(rec3d_vals), 4) if rec3d_vals else 0.0,
        "per_class": per_class,
    }


def check_regression_gate_3d(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
    *,
    max_easy_map_drop: float = 0.005,
    max_per_class_map_drop: float = 0.030,
) -> dict[str, Any]:
    """Fail-closed 3D regression gate guarding easy mAP_3d and per-class 3D AP."""
    base_seqs = sorted(baseline_report.get("sequences", []))
    cand_seqs = sorted(candidate_report.get("sequences", []))
    if base_seqs and cand_seqs and base_seqs != cand_seqs:
        return {
            "passed": False,
            "max_easy_map_drop": max_easy_map_drop,
            "max_per_class_map_drop": max_per_class_map_drop,
            "easy_delta_3d": None,
            "per_class_deltas_3d": {},
            "reason": "FAIL (fail-closed): baseline sequences do not match candidate split",
        }

    base_easy = baseline_report.get("slices", {}).get("easy", {}).get("mAP_3d")
    cand_easy = candidate_report.get("slices", {}).get("easy", {}).get("mAP_3d")
    if not isinstance(base_easy, (int, float)) or not math.isfinite(float(base_easy)):
        return {
            "passed": False,
            "max_easy_map_drop": max_easy_map_drop,
            "max_per_class_map_drop": max_per_class_map_drop,
            "easy_delta_3d": None,
            "per_class_deltas_3d": {},
            "reason": "FAIL (fail-closed): baseline easy mAP_3d missing or invalid",
        }
    if not isinstance(cand_easy, (int, float)) or not math.isfinite(float(cand_easy)):
        return {
            "passed": False,
            "max_easy_map_drop": max_easy_map_drop,
            "max_per_class_map_drop": max_per_class_map_drop,
            "easy_delta_3d": None,
            "per_class_deltas_3d": {},
            "reason": "FAIL (fail-closed): candidate easy mAP_3d missing or invalid",
        }

    easy_delta = round(float(cand_easy) - float(base_easy), 4)
    failures: list[str] = []
    if easy_delta < -max_easy_map_drop:
        failures.append(f"easy ΔmAP_3d={easy_delta:+.4f} < {-max_easy_map_drop:.4f}")

    base_pc = baseline_report.get("overall", {}).get("per_class", {})
    cand_pc = candidate_report.get("overall", {}).get("per_class", {})
    per_class_deltas: dict[str, float] = {}
    for cls_name, b_info in base_pc.items():
        if b_info.get("gt_count", 0) <= 0:
            continue
        b_ap = b_info.get("ap_3d")
        c_ap = cand_pc.get(cls_name, {}).get("ap_3d")
        if not isinstance(b_ap, (int, float)) or not isinstance(c_ap, (int, float)):
            failures.append(f"class '{cls_name}' ap_3d missing")
            continue
        delta = round(float(c_ap) - float(b_ap), 4)
        per_class_deltas[cls_name] = delta
        if delta < -max_per_class_map_drop:
            failures.append(
                f"{cls_name} ΔAP_3d={delta:+.4f} < {-max_per_class_map_drop:.4f}"
            )

    passed = len(failures) == 0
    reason = (
        f"PASS: easy ΔmAP_3d={easy_delta:+.4f}, per-class floor OK"
        if passed
        else "FAIL: " + "; ".join(failures)
    )
    return {
        "passed": passed,
        "max_easy_map_drop": max_easy_map_drop,
        "max_per_class_map_drop": max_per_class_map_drop,
        "easy_delta_3d": easy_delta,
        "per_class_deltas_3d": per_class_deltas,
        "reason": reason,
    }


def evaluate_predictions_3d(
    root_dir: Path,
    predictions_by_key: dict[tuple[str, int], list[Detection3D]],
    dataset_cfg: DatasetConfig,
    split: Literal["val", "golden_test"] = "golden_test",
    iou_thresholds: dict[str, float] | None = None,
    baseline_report: dict[str, Any] | None = None,
    max_easy_map_drop: float = 0.005,
    max_per_class_map_drop: float = 0.030,
) -> dict[str, Any]:
    """Evaluate 3D detections for exact rotated 3D & BEV mAP across slices."""
    thresholds = dict(DEFAULT_3D_IOU_THRESHOLDS)
    if iou_thresholds:
        thresholds.update(iou_thresholds)

    seqs = (
        dataset_cfg.sequence_split.val
        if split == "val"
        else dataset_cfg.sequence_split.golden_test
    )
    ignore_set = set(dataset_cfg.ignore_classes)
    label_dir = root_dir / "training" / "label_02"

    all_gt: dict[tuple[str, int], list[TrackObject]] = {}
    slice_gt: dict[str, dict[tuple[str, int], list[TrackObject]]] = {
        s: {} for s in _SLICE_NAMES_3D
    }
    slice_ign: dict[str, dict[tuple[str, int], list[TrackObject]]] = {
        s: {} for s in _SLICE_NAMES_3D
    }
    raw_ign_3d_all: dict[tuple[str, int], list[tuple[str, Box3D]]] = {}
    raw_ign_2d_all: dict[tuple[str, int], list[tuple[str, Box2D]]] = {}
    calib_by_seq: dict[str, Calibration] = {}
    image_size_by_seq: dict[str, tuple[int, int]] = {}
    used_seqs: list[str] = []

    for seq_id in sorted(seqs):
        lbl_path = label_dir / f"{seq_id}.txt"
        if not lbl_path.is_file():
            continue
        used_seqs.append(seq_id)
        calib_path = root_dir / "training" / "calib" / f"{seq_id}.txt"
        if calib_path.is_file():
            calib_by_seq[seq_id] = parse_kitti_calib(calib_path)
            image_size_by_seq[seq_id] = resolve_sequence_image_size(
                root_dir, seq_id, dataset_cfg.image_size
            )
        seq_ign_3d, seq_ign_2d = _parse_eval_ignore_3d_and_2d(
            lbl_path, dataset_cfg.ignore_eval_map
        )
        for fid, entries in seq_ign_3d.items():
            raw_ign_3d_all[(seq_id, fid)] = entries
        for fid, entries in seq_ign_2d.items():
            raw_ign_2d_all[(seq_id, fid)] = entries

        frames, _ = parse_kitti_tracking_labels(lbl_path, dataset_cfg.class_map, ignore_set)
        for fid, objs in frames.items():
            key = (seq_id, fid)
            all_gt[key] = objs
            for obj in objs:
                tag = tag_object_slices(obj, dataset_cfg.slices)
                membership = {
                    "easy": tag.difficulty == "easy",
                    "moderate": tag.difficulty == "moderate",
                    "hard": tag.difficulty == "hard",
                    "occluded": tag.is_occluded,
                    "far": tag.is_far,
                }
                for s_name, is_member in membership.items():
                    if is_member:
                        slice_gt[s_name].setdefault(key, []).append(obj)
                    else:
                        slice_ign[s_name].setdefault(key, []).append(obj)

    used_seq_set = set(used_seqs)
    split_preds = {k: v for k, v in predictions_by_key.items() if k[0] in used_seq_set}

    overall = _evaluate_subset_3d(
        all_gt,
        {},
        split_preds,
        dataset_cfg.canonical_classes,
        thresholds,
        raw_ignore_3d_by_key=raw_ign_3d_all or None,
        raw_ignore_2d_by_key=raw_ign_2d_all or None,
        calib_by_seq=calib_by_seq or None,
        image_size_by_seq=image_size_by_seq or None,
    )
    slices_out: dict[str, Any] = {}
    for s_name in _SLICE_NAMES_3D:
        s_gt = slice_gt[s_name]
        s_preds = {k: v for k, v in split_preds.items() if k in s_gt}
        s_ign_3d = {k: v for k, v in raw_ign_3d_all.items() if k in s_gt}
        s_ign_2d = {k: v for k, v in raw_ign_2d_all.items() if k in s_gt}
        slices_out[s_name] = _evaluate_subset_3d(
            s_gt,
            slice_ign[s_name],
            s_preds,
            dataset_cfg.canonical_classes,
            thresholds,
            raw_ignore_3d_by_key=s_ign_3d or None,
            raw_ignore_2d_by_key=s_ign_2d or None,
            calib_by_seq=calib_by_seq or None,
            image_size_by_seq=image_size_by_seq or None,
        )

    report: dict[str, Any] = {
        "split": split,
        "sequences": used_seqs,
        "iou_thresholds": thresholds,
        "overall": overall,
        "slices": slices_out,
        "regression_gate": None,
    }
    if baseline_report is not None:
        report["regression_gate"] = check_regression_gate_3d(
            baseline_report,
            report,
            max_easy_map_drop=max_easy_map_drop,
            max_per_class_map_drop=max_per_class_map_drop,
        )
    return report


# ---------------------------------------------------------------------------
# Controlled Realistic 3D Prelabel Corruption Benchmark (Real KITTI Point Clouds)
# ---------------------------------------------------------------------------


def corrupt_gt_to_noisy_prelabels(
    gt_frames: dict[int, list[TrackObject]],
    *,
    seed: int = 42,
    missing_track_rate: float = 0.20,
    split_track_rate: float = 0.35,
    severe_defect_track_rate: float = 0.22,
    yaw_flip_frame_rate: float = 0.14,
    ghost_track_count: int = 4,
    calib: Calibration | None = None,
    velodyne_loader: Any | None = None,
) -> tuple[dict[int, list[TrackObject]], dict[str, Any]]:
    """Generate controlled realistic noisy 3D prelabels from real KITTI 3D GT tracks.

    Injects 6 real 3D prelabel defects:
      1. Missing full tracks (~20% of in-ROI tracks >= 5 frames, range <= 40m).
      2. Occlusion dropout (2-5 frames) + ID fragmentation (splits into a second track_id).
      3. Per-frame center jitter & rigid-body size jitter (h, w, l) + 180-deg yaw flips.
      4. Severe persistent defects on ~22% of tracks (persistent center drift, dim blowup,
         or BEV overlap shift) to benchmark Track Triage & Risk-Coverage honestly.
      5. Empty ghost tracks placed in corridor (zero/near-zero LiDAR support).
    """
    rng = np.random.default_rng(seed)
    by_track: dict[int, list[TrackObject]] = {}
    all_fids: list[int] = sorted(gt_frames.keys())
    for fid in all_fids:
        for obj in gt_frames[fid]:
            if obj.track_id >= 0:
                by_track.setdefault(obj.track_id, []).append(obj)

    tids = sorted(by_track.keys())
    next_tid = (max(tids) + 100) if tids else 100

    # 1. Select dropped full tracks (Missing IDs inside Velodyne ROI)
    eligible_drop: list[int] = []
    for tid in tids:
        objs = by_track[tid]
        if len(objs) < 5:
            continue
        med_z = float(np.median([o.box3d.z for o in objs]))
        med_abs_x = float(np.median([abs(o.box3d.x) for o in objs]))
        if 4.0 <= med_z <= 40.0 and med_abs_x <= 10.0:
            eligible_drop.append(tid)

    n_drop = max(1, int(round(len(eligible_drop) * missing_track_rate))) if eligible_drop else 0
    dropped_tids = (
        {
            int(v)
            for v in rng.choice(eligible_drop, size=min(n_drop, len(eligible_drop)), replace=False)
        }
        if n_drop > 0
        else set()
    )

    # 2. Corrupt surviving tracks
    noisy_frames: dict[int, list[TrackObject]] = {}
    planted_split_gt_tids: set[int] = set()
    planted_dropped_boxes: list[tuple[int, int, Box3D]] = []  # (fid, gt_tid, gt_box)
    planted_severe_tids: set[int] = set()
    planted_yaw_flips = 0

    for tid in tids:
        if tid in dropped_tids:
            continue
        objs = sorted(by_track[tid], key=lambda o: o.frame_id)
        n = len(objs)

        # Decide whether to plant a severe track-level defect (persists even after smoothing)
        severe_mode: str | None = None
        if n >= 3 and rng.random() < severe_defect_track_rate:
            severe_mode = str(rng.choice(["drift_offset", "dim_blowup", "teleport_spike"]))

        # Decide whether to plant occlusion gap + ID split
        split_idx: int | None = None
        gap_len = 0
        second_tid = tid
        if n >= 12 and severe_mode is None and rng.random() < split_track_rate:
            # Prefer splitting near an occluded middle frame if present
            mid_lo = max(3, n // 4)
            mid_hi = min(n - 6, (3 * n) // 4)
            if mid_hi > mid_lo:
                occ_cands = [i for i in range(mid_lo, mid_hi) if objs[i].occluded >= 1]
                split_idx = int(rng.choice(occ_cands)) if occ_cands else int(
                    rng.integers(mid_lo, mid_hi)
                )
                gap_len = int(rng.integers(2, 6))
                second_tid = next_tid
                next_tid += 1
                planted_split_gt_tids.add(tid)

        # Persistent offset for severe drift_offset track
        drift_dx = (
            float(rng.choice([-1.0, 1.0]) * rng.uniform(1.1, 1.7))
            if severe_mode == "drift_offset"
            else 0.0
        )
        drift_dz = (
            float(rng.choice([-1.0, 1.0]) * rng.uniform(1.1, 1.8))
            if severe_mode == "drift_offset"
            else 0.0
        )
        dim_scale = float(rng.uniform(1.48, 1.75)) if severe_mode == "dim_blowup" else 1.0
        spike_idx = int(n // 2) if severe_mode == "teleport_spike" else -1
        if severe_mode is not None:
            planted_severe_tids.add(tid)

        for idx, o in enumerate(objs):
            if split_idx is not None and split_idx <= idx < split_idx + gap_len:
                planted_dropped_boxes.append((o.frame_id, tid, o.box3d))
                continue

            cur_tid = second_tid if (split_idx is not None and idx >= split_idx + gap_len) else tid
            b = o.box3d
            # Baseline realistic single-frame 3D detector noise
            jx = float(rng.normal(0.0, 0.16)) + drift_dx
            jy = float(rng.normal(0.0, 0.05))
            jz = float(rng.normal(0.0, 0.18)) + drift_dz
            if idx == spike_idx:
                jz += 6.5
            jh = max(0.3, b.h * dim_scale + float(rng.normal(0.0, 0.09)))
            jw = max(0.3, b.w * dim_scale + float(rng.normal(0.0, 0.10)))
            jl = max(0.3, b.l * dim_scale + float(rng.normal(0.0, 0.22)))
            jry = b.rotation_y + float(rng.normal(0.0, 0.05))
            if rng.random() < yaw_flip_frame_rate:
                jry = float(wrap_angle(jry + math.pi))
                planted_yaw_flips += 1

            noisy_b3 = Box3D(
                h=jh,
                w=jw,
                l=jl,
                x=b.x + jx,
                y=b.y + jy,
                z=max(1.5, b.z + jz),
                rotation_y=float(wrap_angle(jry)),
            )
            noisy_frames.setdefault(o.frame_id, []).append(
                TrackObject(
                    frame_id=o.frame_id,
                    track_id=cur_tid,
                    raw_type=o.raw_type,
                    canonical_class=o.canonical_class,
                    truncation=o.truncation,
                    occluded=o.occluded,
                    alpha=o.alpha,
                    box2d=o.box2d,
                    box3d=noisy_b3,
                    score=float(np.clip(rng.normal(0.78, 0.12), 0.20, 0.99)),
                )
            )

    # 3. Plant empty ghost tracks in mid-range free space (verified empty if LiDAR provided)
    planted_ghost_tids: set[int] = set()
    if len(all_fids) >= 6:
        for _ in range(ghost_track_count):
            g_tid = next_tid
            next_tid += 1
            start_pos = int(rng.integers(0, max(1, len(all_fids) - 5)))
            g_len = int(rng.integers(3, 6))
            g_fids = all_fids[start_pos : start_pos + g_len]
            # Try candidate locations until finding an empty spot (0-1 LiDAR pts, no GT overlap)
            placed = False
            for _attempt in range(12):
                gx = float(rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 11.0))
                gz = float(rng.uniform(12.0, 32.0))
                gy = float(rng.uniform(0.2, 0.8))  # slightly floating / empty space
                gbox = Box3D(h=1.55, w=1.80, l=4.10, x=gx, y=gy, z=gz, rotation_y=0.0)
                if any(
                    compute_bev_iou(gbox, existing.box3d) > 0.05
                    for existing in gt_frames.get(g_fids[0], [])
                ):
                    continue
                if velodyne_loader is not None and calib is not None:
                    pts = velodyne_loader(g_fids[0])
                    if pts is not None and int(
                        np.count_nonzero(points_in_box3d_velo(pts, gbox, calib, 0.15, 0.15))
                    ) > 1:
                        continue
                for fid in g_fids:
                    noisy_frames.setdefault(fid, []).append(
                        TrackObject(
                            frame_id=fid,
                            track_id=g_tid,
                            raw_type="Car",
                            canonical_class="car",
                            truncation=0.0,
                            occluded=0,
                            alpha=0.0,
                            box2d=Box2D(0.0, 0.0, 10.0, 10.0),
                            box3d=gbox,
                            score=0.45,
                        )
                    )
                planted_ghost_tids.add(g_tid)
                placed = True
                break
            if not placed:
                continue

    meta = {
        "total_gt_tracks": len(tids),
        "dropped_gt_track_ids": sorted(dropped_tids),
        "planted_split_gt_track_ids": sorted(planted_split_gt_tids),
        "planted_dropped_boxes_count": len(planted_dropped_boxes),
        "planted_dropped_boxes": planted_dropped_boxes,
        "planted_severe_track_ids": sorted(planted_severe_tids),
        "planted_ghost_track_ids": sorted(planted_ghost_tids),
        "planted_yaw_flips": planted_yaw_flips,
    }
    return noisy_frames, meta


def _eval_prelabel_boxes_against_gt(
    gt_frames: dict[int, list[TrackObject]],
    pred_frames: dict[int, list[TrackObject]],
    *,
    slice_cfg: Any,
    bev_iou_thresh: float = 0.50,
    iou3d_thresh: float = 0.50,
) -> dict[str, Any]:
    """Match prelabel 3D boxes to GT per frame and compute IoU, F1, flips, and fragmentation."""
    tp_bev = 0
    fp_bev = 0
    fn_bev = 0
    tp_3d = 0
    bev_ious: list[float] = []
    iou3ds: list[float] = []
    occ_bev_ious: list[float] = []
    occ_3d_ious: list[float] = []
    far_bev_ious: list[float] = []
    yaw_flips = 0
    gt_to_pred_tids: dict[int, set[int]] = {}
    pred_track_stats: dict[int, dict[str, Any]] = {}

    all_fids = sorted(set(gt_frames.keys()) | set(pred_frames.keys()))
    for fid in all_fids:
        gts = gt_frames.get(fid, [])
        preds = pred_frames.get(fid, [])
        pairs: list[tuple[float, int, int]] = []
        for pi, po in enumerate(preds):
            for gi, go in enumerate(gts):
                if po.canonical_class != go.canonical_class:
                    continue
                ov = compute_bev_iou(po.box3d, go.box3d)
                if ov > 0.05:
                    pairs.append((ov, pi, gi))
        pairs.sort(key=lambda x: -x[0])

        m_p: set[int] = set()
        m_g: set[int] = set()
        for ov, pi, gi in pairs:
            if pi in m_p or gi in m_g:
                continue
            po, go = preds[pi], gts[gi]
            m_p.add(pi)
            m_g.add(gi)
            i3d = compute_3d_iou(po.box3d, go.box3d)
            st = pred_track_stats.setdefault(
                po.track_id, {"tp_bev": 0, "fp_bev": 0, "bev_ious": []}
            )
            st["bev_ious"].append(ov)
            if ov >= bev_iou_thresh:
                tp_bev += 1
                st["tp_bev"] += 1
                bev_ious.append(ov)
                iou3ds.append(i3d)
                if i3d >= iou3d_thresh:
                    tp_3d += 1
                tag = tag_object_slices(go, slice_cfg)
                if tag.is_occluded:
                    occ_bev_ious.append(ov)
                    occ_3d_ious.append(i3d)
                if tag.is_far:
                    far_bev_ious.append(ov)
                yaw_err = abs(float(wrap_angle(po.box3d.rotation_y - go.box3d.rotation_y)))
                if yaw_err >= math.radians(135.0):
                    yaw_flips += 1
                if go.track_id >= 0 and po.track_id >= 0:
                    gt_to_pred_tids.setdefault(go.track_id, set()).add(po.track_id)
            else:
                fp_bev += 1
                fn_bev += 1
                st["fp_bev"] += 1

        for pi, po in enumerate(preds):
            if pi not in m_p:
                fp_bev += 1
                st = pred_track_stats.setdefault(
                    po.track_id, {"tp_bev": 0, "fp_bev": 0, "bev_ious": []}
                )
                st["fp_bev"] += 1
                st["bev_ious"].append(0.0)
        for gi in range(len(gts)):
            if gi not in m_g:
                fn_bev += 1

    fragmented_gt = sum(1 for s in gt_to_pred_tids.values() if len(s) >= 2)
    return {
        "tp_bev": tp_bev,
        "fp_bev": fp_bev,
        "fn_bev": fn_bev,
        "tp_3d": tp_3d,
        "bev_ious": bev_ious,
        "iou3ds": iou3ds,
        "occ_bev_ious": occ_bev_ious,
        "occ_3d_ious": occ_3d_ious,
        "far_bev_ious": far_bev_ious,
        "yaw_flips": yaw_flips,
        "matched_gt_tracks": len(gt_to_pred_tids),
        "fragmented_gt_tracks": fragmented_gt,
        "pred_track_stats": pred_track_stats,
    }


def _evaluate_missing_candidates_seq(
    candidates: list[MissingIdCandidate],
    gt_frames: dict[int, list[TrackObject]],
    dropped_gt_tids: set[int],
    ignore_3d_by_fid: dict[int, list[tuple[str, Box3D]]],
) -> dict[str, Any]:
    """Evaluate 4D Missing-ID candidates against dropped GT tracks (with ignore masking)."""
    # Build dropped GT tracks by tid
    dropped_by_tid: dict[int, dict[int, Box3D]] = {}
    for fid, objs in gt_frames.items():
        for o in objs:
            if o.track_id in dropped_gt_tids:
                dropped_by_tid.setdefault(o.track_id, {})[fid] = o.box3d

    # Build all non-dropped GT boxes per frame (in case a cluster matches an existing track edge)
    matched_dropped: set[int] = set()
    tp_cands = 0
    ignored_cands = 0
    fp_cands = 0

    for cand in candidates:
        # Match against dropped GT tracks (>= 2 frames with dist <= 2.2m or IoU >= 0.2)
        best_gt_tid: int | None = None
        best_frames = 0
        for gtid, g_boxes in dropped_by_tid.items():
            common_fids = set(cand.boxes_by_frame.keys()) & set(g_boxes.keys())
            hits = 0
            for fid in common_fids:
                cb, gb = cand.boxes_by_frame[fid], g_boxes[fid]
                dist = math.hypot(cb.x - gb.x, cb.z - gb.z)
                if dist <= 2.2 or compute_bev_iou(cb, gb) >= 0.20:
                    hits += 1
            if hits >= 2 and hits > best_frames:
                best_frames = hits
                best_gt_tid = gtid

        if best_gt_tid is not None:
            matched_dropped.add(best_gt_tid)
            tp_cands += 1
            continue

        # Check if this unboxed cluster is actually a KITTI ignored vehicle (Truck/Tram/Misc/Person)
        ign_hits = 0
        for fid, cb in cand.boxes_by_frame.items():
            for _, ib3 in ignore_3d_by_fid.get(fid, []):
                if (
                    math.hypot(cb.x - ib3.x, cb.z - ib3.z) <= 2.5
                    or compute_bev_iou(cb, ib3) >= 0.15
                ):
                    ign_hits += 1
                    break
        if ign_hits >= 2:
            ignored_cands += 1
        else:
            fp_cands += 1

    return {
        "dropped_gt_tracks": len(dropped_by_tid),
        "recovered_missing_tracks": len(matched_dropped),
        "total_candidates": len(candidates),
        "tp_candidates": tp_cands,
        "ignored_class_candidates": ignored_cands,
        "fp_candidates": fp_cands,
    }


def evaluate_prelabel_pipeline(
    root_dir: Path,
    dataset_cfg: DatasetConfig,
    prelabel_cfg: Prelabel3DConfig,
    split: Literal["val", "golden_test", "train_pool"] = "val",
    *,
    sequences_override: list[str] | None = None,
    run_missing_id: bool = True,
) -> dict[str, Any]:
    """Run zero-leakage end-to-end 3D Post-Prelabel benchmark on real KITTI Tracking sequences.

    Evaluates:
      1. Raw vs 4D Refined Prelabel (3D/BEV IoU, F1, flips, splits, gap fill, ghosts).
      2. Track-Centric Auto-QC Triage (Track Error Recall@10%/20%, Lift vs Random, Risk-Coverage).
      3. 4D Multi-Frame Missing-ID Detector (Missing-Track Recall & FP/100fr).
    """
    if sequences_override:
        seqs = list(sequences_override)
    elif split == "val":
        seqs = list(dataset_cfg.sequence_split.val)
    elif split == "golden_test":
        seqs = list(dataset_cfg.sequence_split.golden_test)
    else:
        seqs = list(dataset_cfg.sequence_split.train_pool)

    ignore_set = set(dataset_cfg.ignore_classes)
    # Full ignore map for missing-ID eval (Truck/Tram/Misc/Person outside 3 canonical classes)
    full_ign_map = {c: "*" for c in dataset_cfg.ignore_classes}

    raw_agg = {
        "tp_bev": 0, "fp_bev": 0, "fn_bev": 0, "tp_3d": 0,
        "bev_ious": [], "iou3ds": [], "occ_bev_ious": [], "occ_3d_ious": [], "far_bev_ious": [],
        "yaw_flips": 0, "matched_gt_tracks": 0, "fragmented_gt_tracks": 0,
    }
    ref_agg = {
        "tp_bev": 0, "fp_bev": 0, "fn_bev": 0, "tp_3d": 0,
        "bev_ious": [], "iou3ds": [], "occ_bev_ious": [], "occ_3d_ious": [], "far_bev_ious": [],
        "yaw_flips": 0, "matched_gt_tracks": 0, "fragmented_gt_tracks": 0,
    }
    total_frames = 0
    total_planted_gaps = 0
    total_recovered_gaps = 0
    total_planted_ghosts = 0
    total_removed_ghosts = 0
    total_real_tracks_kept = 0
    total_real_tracks_in = 0
    total_stitched_merges = 0
    total_flips_fixed = 0

    triage_records_all: list[dict[str, Any]] = []
    miss_agg = {
        "dropped_gt_tracks": 0,
        "recovered_missing_tracks": 0,
        "total_candidates": 0,
        "tp_candidates": 0,
        "ignored_class_candidates": 0,
        "fp_candidates": 0,
    }

    for seq_idx, seq_id in enumerate(sorted(seqs)):
        lbl_path = root_dir / "training" / "label_02" / f"{seq_id}.txt"
        calib_path = root_dir / "training" / "calib" / f"{seq_id}.txt"
        oxts_path = root_dir / "training" / "oxts" / f"{seq_id}.txt"
        velo_dir = root_dir / "training" / "velodyne" / seq_id
        if not lbl_path.is_file() or not calib_path.is_file():
            continue

        calib = parse_kitti_calib(calib_path)
        oxts = parse_kitti_oxts_poses(oxts_path) if oxts_path.is_file() else {}
        gt_frames, _ = parse_kitti_tracking_labels(lbl_path, dataset_cfg.class_map, ignore_set)
        img_sz = resolve_sequence_image_size(root_dir, seq_id, dataset_cfg.image_size)
        n_seq_frames = count_sequence_frames(root_dir, seq_id, gt_frames)
        total_frames += n_seq_frames

        velo_cache: dict[int, np.ndarray | None] = {}

        def _cached_velo(fid: int, vd: Path = velo_dir, cache: dict = velo_cache):
            if fid not in cache:
                p = vd / f"{fid:06d}.bin"
                cache[fid] = load_velodyne_bin(p) if p.is_file() else None
            return cache[fid]

        velo_loader = _cached_velo if velo_dir.is_dir() else None

        noisy_frames, corrupt_meta = corrupt_gt_to_noisy_prelabels(
            gt_frames,
            seed=prelabel_cfg.seed + seq_idx * 97,
            calib=calib,
            velodyne_loader=velo_loader,
        )

        # Evaluate RAW noisy prelabels
        raw_res = _eval_prelabel_boxes_against_gt(
            gt_frames, noisy_frames, slice_cfg=dataset_cfg.slices
        )
        for k in raw_agg:
            raw_agg[k] += raw_res[k]

        # Run Module 1: 4D Prelabel Refiner
        refined_frames, ref_report = refine_3d_prelabels_sequence(
            seq_id=seq_id,
            frames_objects=noisy_frames,
            calib=calib,
            velodyne_loader=velo_loader,
            oxts_poses=oxts,
            refiner_cfg=prelabel_cfg.refiner,
            geom_cfg=dataset_cfg.geometry,
            image_size=img_sz,
        )
        ref_res = _eval_prelabel_boxes_against_gt(
            gt_frames, refined_frames, slice_cfg=dataset_cfg.slices
        )
        for k in ref_agg:
            ref_agg[k] += ref_res[k]

        total_stitched_merges += ref_report["stitched_merges"]
        total_flips_fixed += ref_report["heading_flips_fixed"]

        # Ghost removal & real track retention
        planted_ghosts = set(corrupt_meta["planted_ghost_track_ids"])
        removed_set = set(ref_report["ghost_track_ids"])
        total_planted_ghosts += len(planted_ghosts)
        total_removed_ghosts += len(planted_ghosts & removed_set)
        all_noisy_tids = {
            o.track_id for objs in noisy_frames.values() for o in objs if o.track_id >= 0
        }
        real_noisy_tids = all_noisy_tids - planted_ghosts
        total_real_tracks_in += len(real_noisy_tids)
        total_real_tracks_kept += len(real_noisy_tids - removed_set)

        # Occlusion gap recovery check
        for gap_fid, _gt_tid, gt_box in corrupt_meta["planted_dropped_boxes"]:
            total_planted_gaps += 1
            if any(
                compute_bev_iou(o.box3d, gt_box) >= 0.50
                for o in refined_frames.get(gap_fid, [])
            ):
                total_recovered_gaps += 1

        # Run Module 2A: Track Triage on REFINED prelabels
        triage_items, _ = triage_3d_tracks(
            seq_id=seq_id,
            frames_objects=refined_frames,
            calib=calib,
            velodyne_loader=velo_loader,
            triage_cfg=prelabel_cfg.triage,
            geom_cfg=dataset_cfg.geometry,
        )
        pts_map = ref_res["pred_track_stats"]
        for item in triage_items:
            st = pts_map.get(item.track_id, {"tp_bev": 0, "fp_bev": 0, "bev_ious": [0.0]})
            tot_boxes = st["tp_bev"] + st["fp_bev"]
            box_prec = (st["tp_bev"] / tot_boxes) if tot_boxes > 0 else 0.0
            mean_iou = float(np.mean(st["bev_ious"])) if st["bev_ious"] else 0.0
            # Ground-truth defective track: box precision < 0.75 or mean BEV IoU < 0.50
            is_defective = (box_prec < 0.75) or (mean_iou < 0.50)
            triage_records_all.append(
                {
                    "seq_id": seq_id,
                    "track_id": item.track_id,
                    "risk_score": item.risk_score,
                    "status": item.status,
                    "tp_bev": st["tp_bev"],
                    "fp_bev": st["fp_bev"],
                    "mean_bev_iou": mean_iou,
                    "is_defective": is_defective,
                }
            )

        # Run Module 2B: 4D Missing-ID Detector on REFINED prelabels + real Velodyne
        if run_missing_id and velo_loader is not None:
            ign_3d, _ = _parse_eval_ignore_3d_and_2d(lbl_path, full_ign_map)
            fids_seq = sorted(set(gt_frames.keys()) | set(refined_frames.keys()))
            cands = detect_missing_id_candidates(
                seq_id=seq_id,
                frames_objects=refined_frames,
                frame_ids=fids_seq,
                velodyne_loader=velo_loader,
                calib=calib,
                oxts_poses=oxts,
                missing_cfg=prelabel_cfg.missing_id,
            )
            m_res = _evaluate_missing_candidates_seq(
                cands, gt_frames, set(corrupt_meta["dropped_gt_track_ids"]), ign_3d
            )
            for k in miss_agg:
                miss_agg[k] += m_res[k]

    def _summarize_box_metrics(agg: dict[str, Any]) -> dict[str, Any]:
        tp = agg["tp_bev"]
        fp = agg["fp_bev"]
        fn = agg["fn_bev"]
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
        flip_rate = agg["yaw_flips"] / max(1, tp)
        frag_rate = agg["fragmented_gt_tracks"] / max(1, agg["matched_gt_tracks"])
        return {
            "tp_bev50": tp,
            "fp_bev50": fp,
            "fn_bev50": fn,
            "tp_3d50": agg["tp_3d"],
            "bev50_precision": round(prec, 4),
            "bev50_recall": round(rec, 4),
            "bev50_f1": round(f1, 4),
            "mean_bev_iou": round(float(np.mean(agg["bev_ious"])), 4) if agg["bev_ious"] else 0.0,
            "mean_3d_iou": round(float(np.mean(agg["iou3ds"])), 4) if agg["iou3ds"] else 0.0,
            "occluded_mean_bev_iou": (
                round(float(np.mean(agg["occ_bev_ious"])), 4) if agg["occ_bev_ious"] else 0.0
            ),
            "occluded_mean_3d_iou": (
                round(float(np.mean(agg["occ_3d_ious"])), 4) if agg["occ_3d_ious"] else 0.0
            ),
            "far_mean_bev_iou": (
                round(float(np.mean(agg["far_bev_ious"])), 4) if agg["far_bev_ious"] else 0.0
            ),
            "heading_flip_180_rate_pct": round(flip_rate * 100.0, 2),
            "heading_flip_180_count": agg["yaw_flips"],
            "fragmented_gt_tracks": agg["fragmented_gt_tracks"],
            "matched_gt_tracks": agg["matched_gt_tracks"],
            "id_fragmentation_rate_pct": round(frag_rate * 100.0, 2),
        }

    # Track Triage Lift & Risk-Coverage Curve
    n_tracks = len(triage_records_all)
    n_defective = sum(1 for r in triage_records_all if r["is_defective"])
    ranked_risk = sorted(
        triage_records_all, key=lambda r: (-r["risk_score"], r["seq_id"], r["track_id"])
    )
    k10 = max(1, int(round(0.10 * n_tracks))) if n_tracks else 0
    k20 = max(1, int(round(0.20 * n_tracks))) if n_tracks else 0
    err_at_10 = (
        sum(1 for r in ranked_risk[:k10] if r["is_defective"]) / max(1, n_defective)
        if n_tracks
        else 0.0
    )
    err_at_20 = (
        sum(1 for r in ranked_risk[:k20] if r["is_defective"]) / max(1, n_defective)
        if n_tracks
        else 0.0
    )

    # 5-seed Random baseline on tracks
    rand_10s: list[float] = []
    rand_20s: list[float] = []
    if n_tracks and n_defective:
        for r_seed in range(42, 47):
            perm = np.random.default_rng(r_seed).permutation(n_tracks)
            rand_10s.append(
                sum(1 for i in perm[:k10] if triage_records_all[int(i)]["is_defective"])
                / n_defective
            )
            rand_20s.append(
                sum(1 for i in perm[:k20] if triage_records_all[int(i)]["is_defective"])
                / n_defective
            )
    rand_10 = float(np.mean(rand_10s)) if rand_10s else 0.10
    rand_20 = float(np.mean(rand_20s)) if rand_20s else 0.20

    # Risk-Coverage (safest -> riskiest tracks)
    safest_first = list(reversed(ranked_risk))
    risk_cov: list[dict[str, Any]] = []
    best_cov_95: dict[str, Any] | None = None
    for pct in range(10, 101, 10):
        k_cov = max(1, int(round((pct / 100.0) * n_tracks))) if n_tracks else 0
        sub = safest_first[:k_cov]
        c_tp = sum(r["tp_bev"] for r in sub)
        c_fp = sum(r["fp_bev"] for r in sub)
        b_prec = c_tp / max(1, c_tp + c_fp)
        clean_track_prec = (
            sum(1 for r in sub if not r["is_defective"]) / max(1, len(sub)) if sub else 0.0
        )
        m_iou = float(np.mean([r["mean_bev_iou"] for r in sub])) if sub else 0.0
        entry = {
            "coverage_pct": float(pct),
            "tracks": len(sub),
            "micro_box_bev50_precision": round(b_prec, 4),
            "clean_track_precision": round(clean_track_prec, 4),
            "mean_bev_iou": round(m_iou, 4),
        }
        risk_cov.append(entry)
        if b_prec >= 0.95:
            best_cov_95 = entry

    # Operating threshold AUTO_OK metrics
    auto_ok_recs = [r for r in triage_records_all if r["status"] == "AUTO_OK"]
    ao_tp = sum(r["tp_bev"] for r in auto_ok_recs)
    ao_fp = sum(r["fp_bev"] for r in auto_ok_recs)

    miss_rec = miss_agg["recovered_missing_tracks"] / max(1, miss_agg["dropped_gt_tracks"])
    miss_prec = miss_agg["tp_candidates"] / max(
        1, miss_agg["tp_candidates"] + miss_agg["fp_candidates"]
    )
    fp_per_100 = miss_agg["fp_candidates"] / max(1.0, total_frames / 100.0)

    return {
        "split": split,
        "sequences": sorted(seqs),
        "total_frames": total_frames,
        "benchmark_note": (
            "Controlled realistic 3D prelabel corruption on real KITTI Tracking 3D GT, "
            "Velodyne LiDAR point clouds, and OxTS poses."
        ),
        "raw_prelabel": _summarize_box_metrics(raw_agg),
        "refined_4d": _summarize_box_metrics(ref_agg),
        "refinement_actions": {
            "stitched_merges": total_stitched_merges,
            "heading_flips_fixed": total_flips_fixed,
            "planted_gaps": total_planted_gaps,
            "recovered_gaps_bev50": total_recovered_gaps,
            "gap_recovery_rate_pct": round(
                total_recovered_gaps / max(1, total_planted_gaps) * 100.0, 2
            ),
            "planted_ghosts": total_planted_ghosts,
            "removed_ghosts": total_removed_ghosts,
            "ghost_rejection_rate_pct": round(
                total_removed_ghosts / max(1, total_planted_ghosts) * 100.0, 2
            ),
            "real_track_retention_pct": round(
                total_real_tracks_kept / max(1, total_real_tracks_in) * 100.0, 2
            ),
        },
        "track_triage": {
            "total_tracks": n_tracks,
            "defective_tracks": n_defective,
            "random_err_recall_at_10": round(rand_10, 4),
            "random_err_recall_at_20": round(rand_20, 4),
            "triage_err_recall_at_10": round(err_at_10, 4),
            "triage_lift_at_10": round(err_at_10 / max(1e-6, rand_10), 2),
            "triage_err_recall_at_20": round(err_at_20, 4),
            "triage_lift_at_20": round(err_at_20 / max(1e-6, rand_20), 2),
            "auto_ok_threshold": prelabel_cfg.triage.auto_ok_risk_threshold,
            "auto_ok_tracks": len(auto_ok_recs),
            "auto_ok_coverage_pct": round(len(auto_ok_recs) / max(1, n_tracks) * 100.0, 2),
            "auto_ok_box_bev50_precision": round(ao_tp / max(1, ao_tp + ao_fp), 4),
            "max_coverage_at_box_prec_95": best_cov_95,
            "risk_coverage": risk_cov,
        },
        "missing_id_4d": {
            "enabled": run_missing_id,
            **miss_agg,
            "missing_track_recall": round(miss_rec, 4),
            "candidate_precision_excl_ignore": round(miss_prec, 4),
            "fp_candidates_per_100_frames": round(fp_per_100, 2),
        },
    }


def evaluate_raysym4d_ablation(
    root_dir: Path,
    dataset_cfg: DatasetConfig,
    raw_preds_by_key: dict[tuple[str, int], list[Detection3D]],
    sequences: list[str],
    raysym_cfg: Any,
    *,
    detector: Any | None = None,
    modes: tuple[str, ...] = (
        "raw_high",
        "raw_low",
        "ctrl_rts",
        "ego_only_requery",
        "raysym_nosym",
        "raysym_full",
    ),
    iou_thresholds: dict[str, float] | None = None,
    operating_f1_iou_thr: float = 0.50,
    car_only_ap70: bool = True,
) -> dict[str, Any]:
    """Evaluate RaySym-4D 5-rung ablation on REAL frozen 3D detector outputs (zero synthetic noise).

    Reports exact rotated 3D & BEV AP + operating Recall/Precision/F1 across:
      - ``overall``
      - ``easy`` (regression guard)
      - ``occluded`` (``occ >= 1``)
      - ``heavily_occluded`` (``occ >= 2``)
      - ``hard`` (KITTI hard tier)
    """
    from autoloop.prelabel.raysym_4d import run_raysym4d_on_sequence

    thresholds = dict(DEFAULT_3D_IOU_THRESHOLDS)
    if iou_thresholds:
        thresholds.update(iou_thresholds)
    ignore_set = set(dataset_cfg.ignore_classes)
    slice_names = ("easy", "hard", "occluded", "heavily_occluded")

    # Pre-load GT, ignore boxes, calib, OxTS poses, and frame lists once per sequence
    seq_data: dict[str, dict[str, Any]] = {}
    all_gt: dict[tuple[str, int], list[TrackObject]] = {}
    slice_gt: dict[str, dict[tuple[str, int], list[TrackObject]]] = {s: {} for s in slice_names}
    slice_ign: dict[str, dict[tuple[str, int], list[TrackObject]]] = {s: {} for s in slice_names}
    raw_ign_3d: dict[tuple[str, int], list[tuple[str, Box3D]]] = {}
    raw_ign_2d: dict[tuple[str, int], list[tuple[str, Box2D]]] = {}
    calib_by_seq: dict[str, Calibration] = {}
    img_sz_by_seq: dict[str, tuple[int, int]] = {}
    total_frames = 0

    for seq_id in sorted(sequences):
        lbl_path = root_dir / "training" / "label_02" / f"{seq_id}.txt"
        cal_path = root_dir / "training" / "calib" / f"{seq_id}.txt"
        oxts_path = root_dir / "training" / "oxts" / f"{seq_id}.txt"
        velo_dir = root_dir / "training" / "velodyne" / seq_id
        if not lbl_path.is_file() or not cal_path.is_file():
            continue

        calib = parse_kitti_calib(cal_path)
        oxts = parse_kitti_oxts_poses(oxts_path) if oxts_path.is_file() else {}
        img_sz = resolve_sequence_image_size(root_dir, seq_id, dataset_cfg.image_size)
        gt_frames, _ = parse_kitti_tracking_labels(lbl_path, dataset_cfg.class_map, ignore_set)
        n_fr = count_sequence_frames(root_dir, seq_id, gt_frames)
        fids = sorted(
            {int(p.stem) for p in velo_dir.glob("*.bin")}
            if velo_dir.is_dir()
            else set(gt_frames.keys())
        )
        total_frames += max(n_fr, len(fids))

        calib_by_seq[seq_id] = calib
        img_sz_by_seq[seq_id] = img_sz
        s_ign3, s_ign2 = _parse_eval_ignore_3d_and_2d(lbl_path, dataset_cfg.ignore_eval_map)
        for fid, entries in s_ign3.items():
            raw_ign_3d[(seq_id, fid)] = entries
        for fid, entries in s_ign2.items():
            raw_ign_2d[(seq_id, fid)] = entries

        for fid, objs in gt_frames.items():
            key = (seq_id, fid)
            all_gt[key] = objs
            for obj in objs:
                tag = tag_object_slices(obj, dataset_cfg.slices)
                membership = {
                    "easy": tag.difficulty == "easy",
                    "hard": tag.difficulty == "hard",
                    "occluded": obj.occluded >= 1,
                    "heavily_occluded": obj.occluded >= 2,
                }
                for s_name, is_mem in membership.items():
                    if is_mem:
                        slice_gt[s_name].setdefault(key, []).append(obj)
                    else:
                        slice_ign[s_name].setdefault(key, []).append(obj)

        raw_seq = {fid: raw_preds_by_key.get((seq_id, fid), []) for fid in fids}
        seq_data[seq_id] = {
            "calib": calib,
            "oxts": oxts,
            "img_sz": img_sz,
            "fids": fids,
            "velo_dir": velo_dir,
            "raw_seq": raw_seq,
        }

    def _car_prf(
        gt_map: dict[tuple[str, int], list[TrackObject]],
        ign_map: dict[tuple[str, int], list[TrackObject]],
        pred_map: dict[tuple[str, int], list[Detection3D]],
        iou_thr: float = operating_f1_iou_thr,
        mode_geom: Literal["bev", "3d"] = "bev",
    ) -> dict[str, Any]:
        iou_fn = compute_bev_iou if mode_geom == "bev" else compute_3d_iou
        tp = fp = fn = 0
        for key in sorted(set(gt_map.keys()) | set(pred_map.keys())):
            gts = [o.box3d for o in gt_map.get(key, []) if o.canonical_class == "car"]
            igns = [o.box3d for o in ign_map.get(key, []) if o.canonical_class == "car"]
            preds = sorted(
                [d for d in pred_map.get(key, []) if d.canonical_class == "car"],
                key=lambda d: -d.score,
            )
            matched = [False] * len(gts)
            for d in preds:
                best_i = -1
                best_ov = 0.0
                for i, gb in enumerate(gts):
                    if matched[i]:
                        continue
                    ov = iou_fn(d.box3d, gb)
                    if ov > best_ov:
                        best_ov = ov
                        best_i = i
                if best_i >= 0 and best_ov >= iou_thr:
                    matched[best_i] = True
                    tp += 1
                    continue
                is_ign = any(iou_fn(d.box3d, ib) >= iou_thr for ib in igns)
                if not is_ign and key in raw_ign_3d:
                    for tgt, ib3 in raw_ign_3d[key]:
                        if tgt in ("*", "car") and iou_fn(d.box3d, ib3) >= iou_thr:
                            is_ign = True
                            break
                if not is_ign and key in raw_ign_2d and key[0] in calib_by_seq:
                    proj = project_box3d_to_2d(
                        d.box3d, calib_by_seq[key[0]], img_sz_by_seq[key[0]]
                    )
                    if proj is not None:
                        for tgt, ib2 in raw_ign_2d[key]:
                            if tgt == "*" and proj.ioa(ib2) >= 0.50:
                                is_ign = True
                                break
                            if tgt == "car" and proj.iou(ib2) >= 0.50:
                                is_ign = True
                                break
                if not is_ign:
                    fp += 1
            fn += sum(1 for m in matched if not m)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    results_by_mode: dict[str, Any] = {}
    for m_name in modes:
        combined_preds: dict[tuple[str, int], list[Detection3D]] = {}
        stats_agg = {
            "rescued_type_a": 0,
            "rescued_type_b": 0,
            "requeried_frames": 0,
            "total_candidates": 0,
            "free_space_rejected": 0,
        }
        for seq_id, sd in seq_data.items():
            vd: Path = sd["velo_dir"]

            def _loader(fid: int, _vd: Path = vd):
                p = _vd / f"{fid:06d}.bin"
                return load_velodyne_bin(p) if p.is_file() else None

            out_seq, st = run_raysym4d_on_sequence(
                seq_id=seq_id,
                raw_dets_by_frame=sd["raw_seq"],
                frame_ids=sd["fids"],
                calib=sd["calib"],
                oxts_poses=sd["oxts"],
                velodyne_loader=_loader,
                detector=detector,
                cfg=raysym_cfg,
                image_size=sd["img_sz"],
                mode=m_name,  # type: ignore[arg-type]
            )
            for k in stats_agg:
                stats_agg[k] += int(st.get(k, 0))
            for fid, dets in out_seq.items():
                combined_preds[(seq_id, fid)] = dets

        overall_eval = _evaluate_subset_3d(
            all_gt,
            {},
            combined_preds,
            dataset_cfg.canonical_classes,
            thresholds,
            raw_ignore_3d_by_key=raw_ign_3d or None,
            raw_ignore_2d_by_key=raw_ign_2d or None,
            calib_by_seq=calib_by_seq,
            image_size_by_seq=img_sz_by_seq,
        )
        car_overall_bev50 = _car_prf(all_gt, {}, combined_preds, iou_thr=0.50, mode_geom="bev")
        car_overall_3d50 = _car_prf(all_gt, {}, combined_preds, iou_thr=0.50, mode_geom="3d")

        slices_out: dict[str, Any] = {}
        for s_name in slice_names:
            s_gt = slice_gt[s_name]
            s_preds = {k: v for k, v in combined_preds.items() if k in s_gt}
            s_ign3 = {k: v for k, v in raw_ign_3d.items() if k in s_gt}
            s_ign2 = {k: v for k, v in raw_ign_2d.items() if k in s_gt}
            sub_ev = _evaluate_subset_3d(
                s_gt,
                slice_ign[s_name],
                s_preds,
                dataset_cfg.canonical_classes,
                thresholds,
                raw_ignore_3d_by_key=s_ign3 or None,
                raw_ignore_2d_by_key=s_ign2 or None,
                calib_by_seq=calib_by_seq,
                image_size_by_seq=img_sz_by_seq,
            )
            sub_ev["car_bev50_prf"] = _car_prf(
                s_gt, slice_ign[s_name], s_preds, iou_thr=0.50, mode_geom="bev"
            )
            sub_ev["car_3d50_prf"] = _car_prf(
                s_gt, slice_ign[s_name], s_preds, iou_thr=0.50, mode_geom="3d"
            )
            slices_out[s_name] = sub_ev

        results_by_mode[m_name] = {
            "actions": stats_agg,
            "overall": overall_eval,
            "car_overall_bev50_prf": car_overall_bev50,
            "car_overall_3d50_prf": car_overall_3d50,
            "slices": slices_out,
        }

    return {
        "sequences": sorted(seq_data.keys()),
        "total_frames": total_frames,
        "config": {
            "tau_low": raysym_cfg.tau_low,
            "tau_high": raysym_cfg.tau_high,
            "tau_free_space": raysym_cfg.tau_free_space,
            "tau_requery": raysym_cfg.tau_requery,
            "sweep_window_radius": raysym_cfg.sweep_window_radius,
            "max_added_pts_per_obj": raysym_cfg.max_added_pts_per_obj,
        },
        "modes": results_by_mode,
    }
