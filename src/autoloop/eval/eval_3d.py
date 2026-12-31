"""Exact pure-NumPy rotated BEV / 3D IoU and slice-based 3D AP evaluator."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

from autoloop.config import DatasetConfig
from autoloop.core.geometry import (
    box3d_to_corners_cam,
    parse_kitti_calib,
    project_box3d_to_2d,
)
from autoloop.core.schemas import Box2D, Box3D, Calibration, TrackObject
from autoloop.data.kitti_tracking import parse_kitti_tracking_labels, tag_object_slices
from autoloop.data.yolo_export import resolve_sequence_image_size
from autoloop.eval.slice_eval import _interpolated_ap
from autoloop.models.base import Detection3D

DEFAULT_3D_IOU_THRESHOLDS: dict[str, float] = {
    "car": 0.70,
    "pedestrian": 0.50,
    "cyclist": 0.50,
}
_SLICE_NAMES_3D = ("easy", "moderate", "hard", "occluded", "far")


def _polygon_signed_area(poly: list[tuple[float, float]]) -> float:
    if len(poly) < 3:
        return 0.0
    area = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def _polygon_area(poly: list[tuple[float, float]]) -> float:
    return abs(_polygon_signed_area(poly))


def _ensure_ccw(poly: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return list(reversed(poly)) if _polygon_signed_area(poly) < 0.0 else poly


def _box3d_bev_polygon(box: Box3D) -> list[tuple[float, float]]:
    """Extract bottom-face (x, z) footprint normalized strictly to CCW winding."""
    corners = box3d_to_corners_cam(box)
    pts = [(float(corners[i, 0]), float(corners[i, 2])) for i in range(4)]
    return _ensure_ccw(pts)


def _is_inside_left(
    p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
) -> bool:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12


def _line_intersection(
    s: tuple[float, float],
    e: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> tuple[float, float]:
    dcx, dcy = a[0] - b[0], a[1] - b[1]
    dpx, dpy = s[0] - e[0], s[1] - e[1]
    n1 = a[0] * b[1] - a[1] * b[0]
    n2 = s[0] * e[1] - s[1] * e[0]
    denom = dcx * dpy - dcy * dpx
    if abs(denom) < 1e-12:
        return e
    x = (n1 * dpx - n2 * dcx) / denom
    y = (n1 * dpy - n2 * dcy) / denom
    return (x, y)


def _clip_convex_polygon(
    subject: list[tuple[float, float]], clip: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Clip a CCW convex polygon against a CCW convex clipping polygon (Sutherland-Hodgman)."""
    output = list(subject)
    if not output or len(clip) < 3:
        return []
    cp1 = clip[-1]
    for cp2 in clip:
        input_list = output
        output = []
        if not input_list:
            break
        s = input_list[-1]
        for e in input_list:
            if _is_inside_left(e, cp1, cp2):
                if not _is_inside_left(s, cp1, cp2):
                    output.append(_line_intersection(s, e, cp1, cp2))
                output.append(e)
            elif _is_inside_left(s, cp1, cp2):
                output.append(_line_intersection(s, e, cp1, cp2))
            s = e
        cp1 = cp2
    return output


def compute_bev_iou(box_a: Box3D, box_b: Box3D) -> float:
    """Compute exact rotated Bird's-Eye-View IoU on the KITTI (x, z) ground plane."""
    area_a = max(0.0, float(box_a.l) * float(box_a.w))
    area_b = max(0.0, float(box_b.l) * float(box_b.w))
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0
    poly_a = _box3d_bev_polygon(box_a)
    poly_b = _box3d_bev_polygon(box_b)
    inter_poly = _clip_convex_polygon(poly_a, poly_b)
    inter_area = _polygon_area(inter_poly)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return float(min(1.0, max(0.0, inter_area / union)))


def compute_3d_iou(box_a: Box3D, box_b: Box3D) -> float:
    """Compute exact rotated 3D IoU using KITTI bottom-center (+Y down) vertical bounds."""
    vol_a = max(0.0, float(box_a.h) * float(box_a.w) * float(box_a.l))
    vol_b = max(0.0, float(box_b.h) * float(box_b.w) * float(box_b.l))
    if vol_a <= 0.0 or vol_b <= 0.0:
        return 0.0
    # KITTI rectified camera: floor = y, roof = y - h (+Y points down)
    y_bot = min(float(box_a.y), float(box_b.y))
    y_top = max(float(box_a.y - box_a.h), float(box_b.y - box_b.h))
    inter_h = max(0.0, y_bot - y_top)
    if inter_h <= 0.0:
        return 0.0

    inter_bev = _polygon_area(
        _clip_convex_polygon(_box3d_bev_polygon(box_a), _box3d_bev_polygon(box_b))
    )
    inter_vol = inter_bev * inter_h
    union = vol_a + vol_b - inter_vol
    if union <= 0.0:
        return 0.0
    return float(min(1.0, max(0.0, inter_vol / union)))


def load_predictions_3d_json(path: Path) -> dict[tuple[str, int], list[Detection3D]]:
    """Load 3D predictions JSON into ``{(seq_id, frame_id): [Detection3D, ...]}``."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON list in {path}, got {type(raw).__name__}")
    preds: dict[tuple[str, int], list[Detection3D]] = {}
    for entry in raw:
        seq_id = str(entry["seq_id"])
        frame_id = int(entry["frame_id"])
        dets: list[Detection3D] = []
        for d in entry.get("detections", []):
            b = d["box3d"]
            score = float(d["score"])
            if not math.isfinite(score):
                continue
            dets.append(
                Detection3D(
                    canonical_class=str(d["canonical_class"]),
                    score=score,
                    box3d=Box3D(
                        h=float(b["h"]),
                        w=float(b["w"]),
                        l=float(b["l"]),
                        x=float(b["x"]),
                        y=float(b["y"]),
                        z=float(b["z"]),
                        rotation_y=float(b["rotation_y"]),
                    ),
                )
            )
        preds[(seq_id, frame_id)] = dets
    return preds


def _parse_eval_ignore_3d_and_2d(
    label_path: Path,
    ignore_eval_map: dict[str, str],
) -> tuple[dict[int, list[tuple[str, Box3D]]], dict[int, list[tuple[str, Box2D]]]]:
    """Extract eval-time ignore boxes (ADR-007): 3D for Person, 2D IoA for DontCare/Person."""
    if not ignore_eval_map:
        return {}, {}
    ign_3d: dict[int, list[tuple[str, Box3D]]] = {}
    ign_2d: dict[int, list[tuple[str, Box2D]]] = {}
    for line in label_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 17:
            continue
        target = ignore_eval_map.get(parts[2])
        if target is None:
            continue
        fid = int(parts[0])
        box2d = Box2D(
            x1=float(parts[6]),
            y1=float(parts[7]),
            x2=float(parts[8]),
            y2=float(parts[9]),
        )
        if box2d.is_valid:
            ign_2d.setdefault(fid, []).append((target, box2d))
        h, w, length = float(parts[10]), float(parts[11]), float(parts[12])
        x, y, z, ry = float(parts[13]), float(parts[14]), float(parts[15]), float(parts[16])
        if h > 0.0 and w > 0.0 and length > 0.0 and z > 0.0:
            ign_3d.setdefault(fid, []).append(
                (target, Box3D(h=h, w=w, l=length, x=x, y=y, z=z, rotation_y=ry))
            )
    return ign_3d, ign_2d


def _compute_ap_for_mode(
    gt_by_key: dict[tuple[str, int], list[Box3D]],
    preds_by_key: dict[tuple[str, int], list[tuple[float, Box3D]]],
    iou_threshold: float,
    mode: Literal["3d", "bev"],
    ignore_by_key: dict[tuple[str, int], list[Box3D]] | None = None,
    ioa_ignore_2d_by_key: dict[tuple[str, int], list[Box2D]] | None = None,
    calib_by_seq: dict[str, Calibration] | None = None,
    image_size_by_seq: dict[str, tuple[int, int]] | None = None,
    ioa_threshold: float = 0.50,
) -> dict[str, float | int]:
    iou_fn = compute_3d_iou if mode == "3d" else compute_bev_iou
    gt_count = sum(len(boxes) for boxes in gt_by_key.values())
    if gt_count == 0:
        return {"ap": 0.0, "precision": 0.0, "recall": 0.0, "gt_count": 0, "tp": 0, "fp": 0}

    flat_preds: list[tuple[float, tuple[str, int], Box3D]] = []
    for key, items in preds_by_key.items():
        for score, box in items:
            flat_preds.append((score, key, box))
    flat_preds.sort(key=lambda x: -x[0])

    matched: dict[tuple[str, int], set[int]] = {k: set() for k in gt_by_key}
    tps: list[int] = []
    fps: list[int] = []
    tp_cum = 0
    fp_cum = 0
    recalls: list[float] = []
    precisions: list[float] = []

    for _, key, pbox in flat_preds:
        gts = gt_by_key.get(key, [])
        best_iou = 0.0
        best_idx = -1
        for idx, gbox in enumerate(gts):
            if idx in matched.get(key, set()):
                continue
            iou = iou_fn(pbox, gbox)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx

        if best_idx >= 0 and best_iou >= iou_threshold:
            matched[key].add(best_idx)
            tps.append(1)
            fps.append(0)
            tp_cum += 1
        else:
            if ignore_by_key is not None:
                ign_boxes = ignore_by_key.get(key, [])
                if any(iou_fn(pbox, ib) >= iou_threshold for ib in ign_boxes):
                    continue
            if (
                ioa_ignore_2d_by_key is not None
                and calib_by_seq is not None
                and image_size_by_seq is not None
            ):
                dc_boxes = ioa_ignore_2d_by_key.get(key, [])
                calib = calib_by_seq.get(key[0])
                img_sz = image_size_by_seq.get(key[0])
                if dc_boxes and calib is not None and img_sz is not None:
                    proj = project_box3d_to_2d(pbox, calib, img_sz)
                    if proj is not None and proj.is_valid and any(
                        proj.ioa(db) >= ioa_threshold for db in dc_boxes
                    ):
                        continue
            tps.append(0)
            fps.append(1)
            fp_cum += 1

        recalls.append(tp_cum / gt_count)
        precisions.append(tp_cum / max(1, tp_cum + fp_cum))

    ap = _interpolated_ap(recalls, precisions)
    recall = tp_cum / gt_count
    precision = tp_cum / max(1, tp_cum + fp_cum)
    return {
        "ap": round(ap, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "gt_count": gt_count,
        "tp": tp_cum,
        "fp": fp_cum,
    }


def _evaluate_subset_3d(
    gt_objs_by_key: dict[tuple[str, int], list[TrackObject]],
    ignore_objs_by_key: dict[tuple[str, int], list[TrackObject]],
    preds_by_key: dict[tuple[str, int], list[Detection3D]],
    classes: list[str],
    iou_thresholds: dict[str, float],
    raw_ignore_3d_by_key: dict[tuple[str, int], list[tuple[str, Box3D]]] | None = None,
    raw_ignore_2d_by_key: dict[tuple[str, int], list[tuple[str, Box2D]]] | None = None,
    calib_by_seq: dict[str, Calibration] | None = None,
    image_size_by_seq: dict[str, tuple[int, int]] | None = None,
) -> dict[str, Any]:
    per_class_3d: dict[str, dict[str, float | int]] = {}
    per_class_bev: dict[str, dict[str, float | int]] = {}
    aps_3d: list[float] = []
    aps_bev: list[float] = []
    total_gt = 0

    for cls_name in classes:
        thr = float(iou_thresholds.get(cls_name, 0.50))
        gt_cls: dict[tuple[str, int], list[Box3D]] = {}
        ign_cls: dict[tuple[str, int], list[Box3D]] = {}
        dc_cls: dict[tuple[str, int], list[Box2D]] = {}
        pred_cls: dict[tuple[str, int], list[tuple[float, Box3D]]] = {}
        for key, objs in gt_objs_by_key.items():
            boxes = [o.box3d for o in objs if o.canonical_class == cls_name]
            if boxes:
                gt_cls[key] = boxes
        for key, objs in ignore_objs_by_key.items():
            boxes = [o.box3d for o in objs if o.canonical_class == cls_name]
            if boxes:
                ign_cls.setdefault(key, []).extend(boxes)
        if raw_ignore_3d_by_key is not None:
            for key, entries in raw_ignore_3d_by_key.items():
                for tgt, b3 in entries:
                    if tgt == cls_name:
                        ign_cls.setdefault(key, []).append(b3)
        if raw_ignore_2d_by_key is not None:
            for key, entries in raw_ignore_2d_by_key.items():
                for tgt, b2 in entries:
                    if tgt == "*" or tgt == cls_name:
                        dc_cls.setdefault(key, []).append(b2)
        for key, dets in preds_by_key.items():
            items = [(d.score, d.box3d) for d in dets if d.canonical_class == cls_name]
            if items:
                pred_cls[key] = items

        res_3d = _compute_ap_for_mode(
            gt_cls,
            pred_cls,
            thr,
            "3d",
            ignore_by_key=ign_cls or None,
            ioa_ignore_2d_by_key=dc_cls or None,
            calib_by_seq=calib_by_seq,
            image_size_by_seq=image_size_by_seq,
        )
        res_bev = _compute_ap_for_mode(
            gt_cls,
            pred_cls,
            thr,
            "bev",
            ignore_by_key=ign_cls or None,
            ioa_ignore_2d_by_key=dc_cls or None,
            calib_by_seq=calib_by_seq,
            image_size_by_seq=image_size_by_seq,
        )
        per_class_3d[cls_name] = res_3d
        per_class_bev[cls_name] = res_bev
        if int(res_3d["gt_count"]) > 0:
            aps_3d.append(float(res_3d["ap"]))
            aps_bev.append(float(res_bev["ap"]))
            total_gt += int(res_3d["gt_count"])

    return {
        "gt_count": total_gt,
        "mAP_3d": round(sum(aps_3d) / len(aps_3d), 4) if aps_3d else 0.0,
        "mAP_bev": round(sum(aps_bev) / len(aps_bev), 4) if aps_bev else 0.0,
        "per_class_3d": per_class_3d,
        "per_class_bev": per_class_bev,
    }


def evaluate_predictions_3d(
    root_dir: Path,
    predictions_by_key: dict[tuple[str, int], list[Detection3D]],
    split: Literal["val", "golden_test"],
    dataset_cfg: DatasetConfig,
    iou_thresholds: dict[str, float] | None = None,
    baseline_report: dict[str, Any] | None = None,
    max_easy_map_drop: float = 0.005,
) -> dict[str, Any]:
    """Evaluate 3D detections for exact rotated 3D & BEV mAP across slices."""
    if split not in ("val", "golden_test"):
        raise ValueError(f"Invalid split '{split}'. Expected 'val' or 'golden_test'.")
    thresholds = dict(DEFAULT_3D_IOU_THRESHOLDS)
    if iou_thresholds:
        thresholds.update(iou_thresholds)

    seqs = (
        dataset_cfg.sequence_split.val
        if split == "val"
        else dataset_cfg.sequence_split.golden_test
    )
    label_dir = root_dir / "training" / "label_02"
    ignore_set = set(dataset_cfg.ignore_classes)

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
        base_easy = baseline_report.get("slices", {}).get("easy", {}).get("mAP_3d")
        cand_easy = slices_out["easy"]["mAP_3d"]
        if not isinstance(base_easy, (int, float)) or not math.isfinite(float(base_easy)):
            report["regression_gate"] = {
                "passed": False,
                "max_easy_map_drop": max_easy_map_drop,
                "easy_delta_3d": None,
                "reason": "FAIL (fail-closed): baseline easy mAP_3d missing or invalid",
            }
        elif baseline_report.get("sequences") and sorted(baseline_report["sequences"]) != sorted(
            seqs
        ):
            report["regression_gate"] = {
                "passed": False,
                "max_easy_map_drop": max_easy_map_drop,
                "easy_delta_3d": None,
                "reason": "FAIL (fail-closed): baseline sequences do not match candidate split",
            }
        else:
            delta = round(float(cand_easy) - float(base_easy), 4)
            passed = delta >= -max_easy_map_drop
            report["regression_gate"] = {
                "passed": passed,
                "max_easy_map_drop": max_easy_map_drop,
                "easy_delta_3d": delta,
                "reason": (
                    f"{'PASS' if passed else 'FAIL'}: "
                    f"easy ΔmAP_3d={delta:+.4f} "
                    f"{'>=' if passed else '<'} {-max_easy_map_drop:.4f}"
                ),
            }

    return report
