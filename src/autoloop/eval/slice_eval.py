"""Exact slice-based AP50 evaluation and automated release regression gate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from autoloop.config import DatasetConfig
from autoloop.core.schemas import Box2D, TrackObject
from autoloop.data.kitti_tracking import parse_kitti_tracking_labels, tag_object_slices
from autoloop.models.base import Detection2D

_SLICE_NAMES = ("easy", "moderate", "hard", "occluded", "truncated", "far", "small")


def load_predictions_json(path: Path) -> dict[tuple[str, int], list[Detection2D]]:
    """Load predictions JSON into ``{(seq_id, frame_id): [Detection2D, ...]}``."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON list in {path}, got {type(raw).__name__}")
    preds: dict[tuple[str, int], list[Detection2D]] = {}
    for entry in raw:
        seq_id = str(entry["seq_id"])
        frame_id = int(entry["frame_id"])
        dets: list[Detection2D] = []
        for d in entry.get("detections", []):
            x1, y1, x2, y2 = (float(v) for v in d["box2d"])
            dets.append(
                Detection2D(
                    canonical_class=str(d["canonical_class"]),
                    score=float(d["score"]),
                    box2d=Box2D(x1=x1, y1=y1, x2=x2, y2=y2),
                )
            )
        preds[(seq_id, frame_id)] = dets
    return preds


def _interpolated_ap(recalls: list[float], precisions: list[float]) -> float:
    """Compute all-point interpolated Average Precision (COCO/VOC-modern style)."""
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


def compute_ap50(
    gt_by_key: dict[tuple[str, int], list[Box2D]],
    preds_by_key: dict[tuple[str, int], list[tuple[float, Box2D]]],
    iou_threshold: float = 0.5,
    ignore_by_key: dict[tuple[str, int], list[Box2D]] | None = None,
    ioa_ignore_by_key: dict[tuple[str, int], list[Box2D]] | None = None,
) -> dict[str, float | int]:
    """Compute exact greedy-matched AP@IoU, precision, recall, and F1.

    Predictions matching ``ignore_by_key`` (IoU >= threshold, e.g., Person/non-slice GT) OR
    ``ioa_ignore_by_key`` (IoA >= threshold, e.g., KITTI DontCare crowd regions) are skipped
    as neither TP nor FP.
    """
    gt_count = sum(len(boxes) for boxes in gt_by_key.values())
    if gt_count == 0:
        fp_total = 0
        for key, items in preds_by_key.items():
            ig_boxes = (ignore_by_key or {}).get(key, [])
            dc_boxes = (ioa_ignore_by_key or {}).get(key, [])
            for _, pbox in items:
                if any(pbox.iou(ib) >= iou_threshold for ib in ig_boxes):
                    continue
                if any(pbox.ioa(db) >= iou_threshold for db in dc_boxes):
                    continue
                fp_total += 1
        return {
            "ap50": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "tp": 0,
            "fp": fp_total,
            "fn": 0,
            "gt_count": 0,
        }

    flat_preds: list[tuple[float, tuple[str, int], Box2D]] = []
    for key, items in preds_by_key.items():
        for score, box in items:
            flat_preds.append((score, key, box))
    flat_preds.sort(key=lambda x: -x[0])

    matched: dict[tuple[str, int], list[bool]] = {
        key: [False] * len(boxes) for key, boxes in gt_by_key.items()
    }
    tp_flags: list[int] = []
    fp_flags: list[int] = []

    for _, key, pbox in flat_preds:
        gt_boxes = gt_by_key.get(key, [])
        best_iou = 0.0
        best_idx = -1
        for idx, gbox in enumerate(gt_boxes):
            if matched[key][idx]:
                continue
            iou = pbox.iou(gbox)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0 and best_iou >= iou_threshold:
            matched[key][best_idx] = True
            tp_flags.append(1)
            fp_flags.append(0)
        else:
            ig_boxes = (ignore_by_key or {}).get(key, [])
            dc_boxes = (ioa_ignore_by_key or {}).get(key, [])
            if any(pbox.iou(ib) >= iou_threshold for ib in ig_boxes):
                continue
            if any(pbox.ioa(db) >= iou_threshold for db in dc_boxes):
                continue
            tp_flags.append(0)
            fp_flags.append(1)

    cum_tp = 0
    cum_fp = 0
    recalls: list[float] = []
    precisions: list[float] = []
    for tp_val, fp_val in zip(tp_flags, fp_flags, strict=False):
        cum_tp += tp_val
        cum_fp += fp_val
        recalls.append(cum_tp / gt_count)
        precisions.append(cum_tp / max(1, cum_tp + cum_fp))

    ap = _interpolated_ap(recalls, precisions)
    final_prec = cum_tp / max(1, cum_tp + cum_fp) if (cum_tp + cum_fp) > 0 else 0.0
    final_rec = cum_tp / gt_count
    f1 = (
        (2.0 * final_prec * final_rec) / (final_prec + final_rec)
        if (final_prec + final_rec) > 0.0
        else 0.0
    )
    return {
        "ap50": round(ap, 4),
        "precision": round(final_prec, 4),
        "recall": round(final_rec, 4),
        "f1": round(f1, 4),
        "tp": cum_tp,
        "fp": cum_fp,
        "fn": gt_count - cum_tp,
        "gt_count": gt_count,
    }


def _obj_matches_slice(obj: TrackObject, slice_name: str, dataset_cfg: DatasetConfig) -> bool:
    tag = tag_object_slices(obj, dataset_cfg.slices)
    if slice_name in ("easy", "moderate", "hard"):
        return tag.difficulty == slice_name
    if slice_name == "occluded":
        return tag.is_occluded
    if slice_name == "truncated":
        return tag.is_truncated
    if slice_name == "far":
        return tag.is_far
    if slice_name == "small":
        return tag.is_small
    return False


def _parse_eval_ignore_boxes(
    label_path: Path,
    ignore_eval_map: dict[str, str],
) -> dict[int, list[tuple[str, Box2D]]]:
    """Extract eval-time ignore regions (e.g. DontCare->'*', Person->'pedestrian') (ADR-007)."""
    if not ignore_eval_map:
        return {}
    out: dict[int, list[tuple[str, Box2D]]] = {}
    for line in label_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 10:
            continue
        raw_type = parts[2]
        target = ignore_eval_map.get(raw_type)
        if target is None:
            continue
        fid = int(parts[0])
        box = Box2D(
            x1=float(parts[6]),
            y1=float(parts[7]),
            x2=float(parts[8]),
            y2=float(parts[9]),
        )
        if box.is_valid:
            out.setdefault(fid, []).append((target, box))
    return out


def _eval_subset(
    gt_objs_by_key: dict[tuple[str, int], list[TrackObject]],
    predictions: dict[tuple[str, int], list[Detection2D]],
    classes: list[str],
    iou_threshold: float,
    ignore_objs_by_key: dict[tuple[str, int], list[TrackObject]] | None = None,
    raw_ignore_by_key: dict[tuple[str, int], list[tuple[str, Box2D]]] | None = None,
) -> dict[str, Any]:
    per_class: dict[str, dict[str, float | int]] = {}
    valid_aps: list[float] = []
    total_gt = 0
    total_tp = 0

    for cls_name in classes:
        gt_cls: dict[tuple[str, int], list[Box2D]] = {}
        for key, objs in gt_objs_by_key.items():
            boxes = [o.box2d for o in objs if o.canonical_class == cls_name]
            if boxes:
                gt_cls[key] = boxes
        ig_cls: dict[tuple[str, int], list[Box2D]] = {}
        dc_cls: dict[tuple[str, int], list[Box2D]] = {}
        if ignore_objs_by_key is not None:
            for key, objs in ignore_objs_by_key.items():
                boxes = [o.box2d for o in objs if o.canonical_class == cls_name]
                if boxes:
                    ig_cls.setdefault(key, []).extend(boxes)
        if raw_ignore_by_key is not None:
            for key, entries in raw_ignore_by_key.items():
                for tgt, b in entries:
                    if tgt == "*":
                        dc_cls.setdefault(key, []).append(b)
                    elif tgt == cls_name:
                        ig_cls.setdefault(key, []).append(b)
        pred_cls: dict[tuple[str, int], list[tuple[float, Box2D]]] = {}
        for key, dets in predictions.items():
            items = [(d.score, d.box2d) for d in dets if d.canonical_class == cls_name]
            if items:
                pred_cls[key] = items

        metrics = compute_ap50(
            gt_cls,
            pred_cls,
            iou_threshold=iou_threshold,
            ignore_by_key=ig_cls or None,
            ioa_ignore_by_key=dc_cls or None,
        )
        per_class[cls_name] = metrics
        if int(metrics["gt_count"]) > 0:
            valid_aps.append(float(metrics["ap50"]))
            total_gt += int(metrics["gt_count"])
            total_tp += int(metrics["tp"])

    map50 = (sum(valid_aps) / len(valid_aps)) if valid_aps else 0.0
    recall = (total_tp / total_gt) if total_gt > 0 else 0.0
    return {
        "mAP50": round(map50, 4),
        "recall": round(recall, 4),
        "gt_count": total_gt,
        "per_class": per_class,
    }


def evaluate_predictions_by_slice(
    root_dir: Path,
    predictions: dict[tuple[str, int], list[Detection2D]],
    dataset_cfg: DatasetConfig,
    split: Literal["val", "golden_test"] = "golden_test",
    iou_threshold: float = 0.5,
    dataset_config_sha256: str | None = None,
) -> dict[str, Any]:
    """Evaluate 2D predictions overall and across KITTI difficulty/operational slices."""
    seqs = (
        dataset_cfg.sequence_split.val
        if split == "val"
        else dataset_cfg.sequence_split.golden_test
    )
    label_dir = root_dir / "training" / "label_02"
    ignore_set = set(dataset_cfg.ignore_classes)

    gt_all: dict[tuple[str, int], list[TrackObject]] = {}
    raw_ignore_all: dict[tuple[str, int], list[tuple[str, Box2D]]] = {}
    used_seqs: list[str] = []
    for seq_id in sorted(seqs):
        lbl_path = label_dir / f"{seq_id}.txt"
        if not lbl_path.is_file():
            continue
        used_seqs.append(seq_id)
        frames, _ = parse_kitti_tracking_labels(lbl_path, dataset_cfg.class_map, ignore_set)
        for fid, objs in frames.items():
            gt_all[(seq_id, fid)] = objs
        seq_raw_ig = _parse_eval_ignore_boxes(lbl_path, dataset_cfg.ignore_eval_map)
        for fid, entries in seq_raw_ig.items():
            raw_ignore_all[(seq_id, fid)] = entries

    # Strictly exclude out-of-split predictions before computing overall mAP50 (RT-13)
    used_seq_set = set(used_seqs)
    split_preds = {k: v for k, v in predictions.items() if k[0] in used_seq_set}
    overall = _eval_subset(
        gt_all,
        split_preds,
        dataset_cfg.canonical_classes,
        iou_threshold,
        raw_ignore_by_key=raw_ignore_all or None,
    )

    slices: dict[str, Any] = {}
    for slice_name in _SLICE_NAMES:
        gt_slice: dict[tuple[str, int], list[TrackObject]] = {}
        ig_slice: dict[tuple[str, int], list[TrackObject]] = {}
        for key, objs in gt_all.items():
            in_slice = [o for o in objs if _obj_matches_slice(o, slice_name, dataset_cfg)]
            if in_slice:
                gt_slice[key] = in_slice
                out_slice = [o for o in objs if not _obj_matches_slice(o, slice_name, dataset_cfg)]
                if out_slice:
                    ig_slice[key] = out_slice
        slice_preds = {k: v for k, v in split_preds.items() if k in gt_slice}
        slice_raw_ig = {k: v for k, v in raw_ignore_all.items() if k in gt_slice}
        slices[slice_name] = _eval_subset(
            gt_slice,
            slice_preds,
            dataset_cfg.canonical_classes,
            iou_threshold,
            ignore_objs_by_key=ig_slice,
            raw_ignore_by_key=slice_raw_ig or None,
        )

    result: dict[str, Any] = {
        "split": split,
        "sequences": used_seqs,
        "iou_threshold": iou_threshold,
        "overall": overall,
        "slices": slices,
    }
    if dataset_config_sha256:
        result["dataset_config_sha256"] = dataset_config_sha256
    return result


def check_regression_gate(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
    max_easy_map_drop: float = 0.005,
) -> dict[str, Any]:
    """Compare candidate slice metrics against baseline and fail-closed on mismatches."""
    if baseline_report.get("split") != candidate_report.get("split"):
        return {
            "passed": False,
            "max_easy_map_drop": max_easy_map_drop,
            "easy_delta": 0.0,
            "deltas": {},
            "reason": (
                f"FAIL: split mismatch ({baseline_report.get('split')} != "
                f"{candidate_report.get('split')})"
            ),
        }
    if baseline_report.get("iou_threshold") != candidate_report.get("iou_threshold"):
        return {
            "passed": False,
            "max_easy_map_drop": max_easy_map_drop,
            "easy_delta": 0.0,
            "deltas": {},
            "reason": (
                f"FAIL: iou_threshold mismatch ({baseline_report.get('iou_threshold')} != "
                f"{candidate_report.get('iou_threshold')})"
            ),
        }

    if (
        "sequences" in baseline_report
        and "sequences" in candidate_report
        and sorted(baseline_report["sequences"]) != sorted(candidate_report["sequences"])
    ):
        return {
            "passed": False,
            "max_easy_map_drop": max_easy_map_drop,
            "easy_delta": 0.0,
            "deltas": {},
            "reason": "FAIL: sequences mismatch between baseline and candidate reports",
        }
    if (
        baseline_report.get("dataset_config_sha256")
        and candidate_report.get("dataset_config_sha256")
        and baseline_report["dataset_config_sha256"] != candidate_report["dataset_config_sha256"]
    ):
        return {
            "passed": False,
            "max_easy_map_drop": max_easy_map_drop,
            "easy_delta": 0.0,
            "deltas": {},
            "reason": "FAIL: dataset_config_sha256 mismatch between reports",
        }

    base_easy = baseline_report.get("slices", {}).get("easy", {})
    cand_easy = candidate_report.get("slices", {}).get("easy", {})
    if base_easy.get("gt_count", 0) == 0 or cand_easy.get("gt_count", 0) == 0:
        return {
            "passed": False,
            "max_easy_map_drop": max_easy_map_drop,
            "easy_delta": 0.0,
            "deltas": {},
            "reason": "FAIL: missing or empty 'easy' slice GT in baseline or candidate report",
        }

    base_overall = float(baseline_report.get("overall", {}).get("mAP50", 0.0))
    cand_overall = float(candidate_report.get("overall", {}).get("mAP50", 0.0))

    deltas: dict[str, float] = {"overall": round(cand_overall - base_overall, 4)}
    for slice_name in _SLICE_NAMES:
        b_val = float(baseline_report.get("slices", {}).get(slice_name, {}).get("mAP50", 0.0))
        c_val = float(candidate_report.get("slices", {}).get(slice_name, {}).get("mAP50", 0.0))
        deltas[slice_name] = round(c_val - b_val, 4)

    easy_delta = deltas["easy"]
    passed = easy_delta >= -max_easy_map_drop
    reason = (
        f"PASS: easy ΔmAP50={easy_delta:+.4f} >= -{max_easy_map_drop:.4f}"
        if passed
        else f"FAIL: easy ΔmAP50={easy_delta:+.4f} < -{max_easy_map_drop:.4f}"
    )
    return {
        "passed": passed,
        "max_easy_map_drop": max_easy_map_drop,
        "easy_delta": easy_delta,
        "deltas": deltas,
        "reason": reason,
    }
