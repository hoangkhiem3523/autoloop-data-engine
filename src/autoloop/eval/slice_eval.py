"""Exact slice-based AP50 evaluation and automated release regression gate."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Literal

from autoloop.config import DatasetConfig
from autoloop.core.schemas import Box2D, Detection2D, TrackObject
from autoloop.data.kitti_tracking import parse_kitti_tracking_labels, tag_object_slices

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
    max_per_class_map_drop: float = 0.030,
) -> dict[str, Any]:
    """Compare candidate slice metrics and per-class floor against baseline (fail-closed)."""
    if baseline_report.get("split") != candidate_report.get("split"):
        return {
            "passed": False,
            "max_easy_map_drop": max_easy_map_drop,
            "max_per_class_map_drop": max_per_class_map_drop,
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
            "max_per_class_map_drop": max_per_class_map_drop,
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
            "max_per_class_map_drop": max_per_class_map_drop,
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
            "max_per_class_map_drop": max_per_class_map_drop,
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
            "max_per_class_map_drop": max_per_class_map_drop,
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
    if easy_delta < -max_easy_map_drop:
        return {
            "passed": False,
            "max_easy_map_drop": max_easy_map_drop,
            "max_per_class_map_drop": max_per_class_map_drop,
            "easy_delta": easy_delta,
            "deltas": deltas,
            "reason": f"FAIL: easy ΔmAP50={easy_delta:+.4f} < -{max_easy_map_drop:.4f}",
        }

    # Per-class regression floor prevents car gains from masking cyclist/pedestrian collapse.
    base_pc = (baseline_report.get("overall") or {}).get("per_class") or {}
    cand_pc = (candidate_report.get("overall") or {}).get("per_class") or {}
    for cls_name, b_metrics in base_pc.items():
        if int(b_metrics.get("gt_count", 0)) == 0:
            continue
        if cls_name not in cand_pc:
            return {
                "passed": False,
                "max_easy_map_drop": max_easy_map_drop,
                "max_per_class_map_drop": max_per_class_map_drop,
                "easy_delta": easy_delta,
                "deltas": deltas,
                "reason": f"FAIL: baseline class '{cls_name}' missing from candidate per_class",
            }
        cls_delta = round(
            float(cand_pc[cls_name].get("ap50", 0.0)) - float(b_metrics.get("ap50", 0.0)), 4
        )
        deltas[f"class_{cls_name}"] = cls_delta
        if cls_delta < -max_per_class_map_drop:
            return {
                "passed": False,
                "max_easy_map_drop": max_easy_map_drop,
                "max_per_class_map_drop": max_per_class_map_drop,
                "easy_delta": easy_delta,
                "deltas": deltas,
                "reason": (
                    f"FAIL: per-class collapse on '{cls_name}': "
                    f"ΔAP50={cls_delta:+.4f} < -{max_per_class_map_drop:.4f}"
                ),
            }

    return {
        "passed": True,
        "max_easy_map_drop": max_easy_map_drop,
        "max_per_class_map_drop": max_per_class_map_drop,
        "easy_delta": easy_delta,
        "deltas": deltas,
        "reason": f"PASS: easy ΔmAP50={easy_delta:+.4f} >= -{max_easy_map_drop:.4f}",
    }


def _load_gt_and_ignore_for_seqs(
    root_dir: Path,
    seq_ids: list[str],
    dataset_cfg: DatasetConfig,
) -> tuple[
    dict[tuple[str, int], list[TrackObject]],
    dict[tuple[str, int], list[tuple[str, Box2D]]],
]:
    label_dir = root_dir / "training" / "label_02"
    ignore_set = set(dataset_cfg.ignore_classes)
    gt_map: dict[tuple[str, int], list[TrackObject]] = {}
    ign_map: dict[tuple[str, int], list[tuple[str, Box2D]]] = {}
    for seq_id in sorted(set(seq_ids)):
        lbl_path = label_dir / f"{seq_id}.txt"
        if not lbl_path.is_file():
            continue
        frames, _ = parse_kitti_tracking_labels(lbl_path, dataset_cfg.class_map, ignore_set)
        for fid, objs in frames.items():
            gt_map[(seq_id, fid)] = objs
        raw_ig = _parse_eval_ignore_boxes(lbl_path, dataset_cfg.ignore_eval_map)
        for fid, entries in raw_ig.items():
            ign_map[(seq_id, fid)] = entries
    return gt_map, ign_map


def _match_frame_boxes(
    gts: list[TrackObject],
    igs: list[tuple[str, Box2D]],
    dets: list[Detection2D],
    conf_thresh: float,
    iou_threshold: float,
    dataset_cfg: DatasetConfig,
) -> dict[str, int]:
    """Greedy class-aware 1-to-1 IoU matching on one frame with ADR-007 ignore masking."""
    op_dets = sorted(
        (d for d in dets if d.score >= conf_thresh),
        key=lambda d: -d.score,
    )
    matched_gt: set[int] = set()
    tp = 0
    fp = 0
    for d in op_dets:
        best_iou = 0.0
        best_idx = -1
        for j, g in enumerate(gts):
            if j in matched_gt or g.canonical_class != d.canonical_class:
                continue
            iou = d.box2d.iou(g.box2d)
            if iou > best_iou:
                best_iou = iou
                best_idx = j
        if best_idx >= 0 and best_iou >= iou_threshold:
            matched_gt.add(best_idx)
            tp += 1
        else:
            ignored = any(
                (tgt == "*" and d.box2d.ioa(ib) >= iou_threshold)
                or (tgt == d.canonical_class and d.box2d.iou(ib) >= iou_threshold)
                for tgt, ib in igs
            )
            if not ignored:
                fp += 1

    fn = len(gts) - len(matched_gt)
    crit_fn = 0
    for j, g in enumerate(gts):
        if j in matched_gt:
            continue
        sl = tag_object_slices(g, dataset_cfg.slices)
        if sl.difficulty in ("easy", "moderate") or g.canonical_class in ("pedestrian", "cyclist"):
            crit_fn += 1
    return {"tp": tp, "fp": fp, "fn": fn, "crit_fn": crit_fn, "err": fp + fn}


def calibrate_operating_conf_threshold(
    root_dir: Path,
    predictions: dict[tuple[str, int], list[Detection2D]],
    dataset_cfg: DatasetConfig,
    split: Literal["val", "golden_test"] = "val",
    grid: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50),
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Select operating confidence threshold maximizing Micro Box F1 on ``split``."""
    seqs = (
        dataset_cfg.sequence_split.val
        if split == "val"
        else dataset_cfg.sequence_split.golden_test
    )
    gt_map, ign_map = _load_gt_and_ignore_for_seqs(root_dir, seqs, dataset_cfg)
    seq_set = set(seqs)
    eval_keys = sorted(k for k in (set(gt_map.keys()) | set(predictions.keys())) if k[0] in seq_set)

    sweep: list[dict[str, Any]] = []
    best_thr = grid[0]
    best_f1 = -1.0
    for thr in grid:
        tot_tp = tot_fp = tot_fn = 0
        for key in eval_keys:
            counts = _match_frame_boxes(
                gt_map.get(key, []),
                ign_map.get(key, []),
                predictions.get(key, []),
                conf_thresh=thr,
                iou_threshold=iou_threshold,
                dataset_cfg=dataset_cfg,
            )
            tot_tp += counts["tp"]
            tot_fp += counts["fp"]
            tot_fn += counts["fn"]
        prec = tot_tp / max(1, tot_tp + tot_fp)
        rec = tot_tp / max(1, tot_tp + tot_fn)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        sweep.append(
            {
                "conf_thresh": thr,
                "micro_box_precision": round(prec, 4),
                "micro_box_recall": round(rec, 4),
                "micro_box_f1": round(f1, 4),
                "tp": tot_tp,
                "fp": tot_fp,
                "fn": tot_fn,
            }
        )
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr

    return {
        "split": split,
        "iou_threshold": iou_threshold,
        "frames": len(eval_keys),
        "best_conf_thresh": best_thr,
        "best_micro_box_f1": round(best_f1, 4),
        "sweep": sweep,
    }


def _summarize_ranked_errors(
    rows: list[dict[str, Any]],
    ordered_indices: list[int],
    tot_err: int,
    tot_crit_fn: int,
    tot_fp: int,
) -> dict[str, float]:
    n = len(rows)
    out: dict[str, float] = {}
    for frac, tag in ((0.10, "10"), (0.20, "20")):
        k = max(1, round(n * frac)) if n > 0 else 0
        top = [rows[i] for i in ordered_indices[:k]]
        r_err = sum(r["err"] for r in top) / max(1, tot_err)
        r_cfn = sum(r["crit_fn"] for r in top) / max(1, tot_crit_fn)
        r_fp = sum(r["fp"] for r in top) / max(1, tot_fp)
        out[f"error_recall_at_{tag}"] = round(r_err, 4)
        out[f"lift_at_{tag}"] = round(r_err / frac, 3)
        out[f"crit_fn_recall_at_{tag}"] = round(r_cfn, 4)
        out[f"crit_fn_lift_at_{tag}"] = round(r_cfn / frac, 3)
        out[f"fp_recall_at_{tag}"] = round(r_fp, 4)
    return out


def _compute_risk_coverage(
    rows: list[dict[str, Any]],
    safest_indices: list[int],
    coverages: tuple[float, ...],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    n = len(rows)
    curve: list[dict[str, Any]] = []
    best_95: dict[str, Any] | None = None
    for cov in coverages:
        k = max(1, round(n * cov)) if n > 0 else 0
        sub = [rows[i] for i in safest_indices[:k]]
        tp = sum(r["tp"] for r in sub)
        fp = sum(r["fp"] for r in sub)
        fn = sum(r["fn"] for r in sub)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        entry = {
            "coverage_pct": round(cov * 100.0, 1),
            "frames": k,
            "micro_box_precision": round(prec, 4),
            "micro_box_recall": round(rec, 4),
            "micro_box_f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
        curve.append(entry)
        if prec >= 0.95:
            best_95 = entry
    return curve, best_95


def evaluate_mining_ablation(
    root_dir: Path,
    dataset_cfg: DatasetConfig,
    frame_predictions: dict[tuple[str, int], list[Detection2D]],
    score_strategies: dict[str, dict[tuple[str, int], float]],
    conf_thresh: float,
    split_keys: list[tuple[str, int]],
    iou_threshold: float = 0.5,
    random_seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    coverages: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00),
) -> dict[str, Any]:
    """Benchmark mining strategies by Error Recall@10%/20%, Lift, and Box-level Risk-Coverage."""
    if not split_keys:
        raise ValueError("split_keys must not be empty")
    seqs = sorted({k[0] for k in split_keys})
    gt_map, ign_map = _load_gt_and_ignore_for_seqs(root_dir, seqs, dataset_cfg)

    rows: list[dict[str, Any]] = []
    for key in sorted(split_keys):
        counts = _match_frame_boxes(
            gt_map.get(key, []),
            ign_map.get(key, []),
            frame_predictions.get(key, []),
            conf_thresh=conf_thresh,
            iou_threshold=iou_threshold,
            dataset_cfg=dataset_cfg,
        )
        rows.append({"key": key, **counts})

    n = len(rows)
    tot_tp = sum(r["tp"] for r in rows)
    tot_fp = sum(r["fp"] for r in rows)
    tot_fn = sum(r["fn"] for r in rows)
    tot_crit_fn = sum(r["crit_fn"] for r in rows)
    tot_err = sum(r["err"] for r in rows)

    strategies_out: dict[str, Any] = {}

    # Multi-seed Random baseline
    rand_metrics_list: list[dict[str, float]] = []
    for seed in random_seeds:
        order = list(range(n))
        random.Random(seed).shuffle(order)
        rand_metrics_list.append(
            _summarize_ranked_errors(rows, order, tot_err, tot_crit_fn, tot_fp)
        )
    metric_keys = list(rand_metrics_list[0].keys())
    rand_avg = {
        mk: round(sum(m[mk] for m in rand_metrics_list) / len(rand_metrics_list), 4)
        for mk in metric_keys
    }
    strategies_out["random"] = {
        "seeds": list(random_seeds),
        **rand_avg,
    }

    for name, score_map in score_strategies.items():
        ranked_desc = sorted(
            range(n),
            key=lambda i: (-float(score_map.get(rows[i]["key"], 0.0)), rows[i]["key"]),
        )
        safest_asc = list(reversed(ranked_desc))
        metrics = _summarize_ranked_errors(rows, ranked_desc, tot_err, tot_crit_fn, tot_fp)
        curve, best_95 = _compute_risk_coverage(rows, safest_asc, coverages)
        strategies_out[name] = {
            **metrics,
            "max_coverage_at_box_prec_95": best_95,
            "risk_coverage": curve,
        }

    base_prec = tot_tp / max(1, tot_tp + tot_fp)
    base_rec = tot_tp / max(1, tot_tp + tot_fn)
    base_f1 = (
        (2.0 * base_prec * base_rec / (base_prec + base_rec))
        if (base_prec + base_rec)
        else 0.0
    )
    return {
        "conf_thresh": conf_thresh,
        "iou_threshold": iou_threshold,
        "frames": n,
        "totals": {
            "tp": tot_tp,
            "fp": tot_fp,
            "fn": tot_fn,
            "crit_fn": tot_crit_fn,
            "total_errors": tot_err,
            "micro_box_precision": round(base_prec, 4),
            "micro_box_recall": round(base_rec, 4),
            "micro_box_f1": round(base_f1, 4),
        },
        "strategies": strategies_out,
    }
